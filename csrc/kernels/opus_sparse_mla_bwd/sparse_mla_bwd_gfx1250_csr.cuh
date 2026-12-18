// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// CSR by transposition on gfx1250: the three kernels of sparse_mla_bwd_gfx950_csr.cuh with the
// same dest / row_ptr (the stable sort by row), more memory-level parallelism, which bound them:
//   - csr_count loads U indices a thread before their LDS atomics (one load per atomic before);
//   - csr_offsets splits a word's parts over CSR_OFF_GROUPS threads (one thread walked all P
//     parts, in 68 CTAs) and does each CTA's row prefix in one wave: CTAs of CSR_OFF_WORDS words;
//     a thread's CSR_OFF_PARTS loads all go out before the first is used (the compiler had waited
//     for each: one memory round trip a part);
//   - csr_scatter orders its tokens' LDS cursors by a barrier without a memory fence (a
//     __syncthreads also waited for the dest stores of every token) and addresses its loads and
//     stores from wave-uniform bases (64-bit VGPR addresses waited for each other); its part's
//     cursors come in by 8-byte loads all in flight before the LDS stores (a loop had waited for
//     every two words: 8-17 round trips).
#pragma once
#include "sparse_mla_bwd_gfx1250_common.cuh"
#include "sparse_mla_bwd_gfx950_csr.cuh"

namespace opus_sparse_mla_bwd::gfx1250 {

using gfx950::CSR_BLOCK_SIZE;
constexpr int CSR_OFFSETS_BLOCK_SIZE = 256, CSR_OFF_GROUPS = 8;
constexpr int CSR_OFF_WORDS = CSR_OFFSETS_BLOCK_SIZE / CSR_OFF_GROUPS, CSR_OFFSETS_ROWS = 4 * CSR_OFF_WORDS;
constexpr int CSR_OFF_PARTS = 256 / CSR_OFF_GROUPS;   // parts a thread (P <= 256)

__global__ __launch_bounds__(CSR_BLOCK_SIZE) void csr_count_kernel(const int* idx, int Tc, int topk,
                                                                   int TP, int num_kv,
                                                                   unsigned* hist) {
    constexpr int U = 16;
    extern __shared__ unsigned cnt[];
    const int nw = (num_kv + 3) / 4, p = opus::block_id_x(), tid = opus::thread_id_x();
    for (int i = tid; i < nw; i += CSR_BLOCK_SIZE) cnt[i] = 0;
    __syncthreads();
    const int* part = idx + (long)p * TP * topk;
    const int n = (min(Tc, (p + 1) * TP) - p * TP) * topk;
    for (int e = tid; e < n; e += U * CSR_BLOCK_SIZE) {
        int r[U];
#pragma unroll
        for (int k = 0; k < U; ++k) r[k] = part[(unsigned)min(e + k * CSR_BLOCK_SIZE, n - 1)];
#pragma unroll
        for (int k = 0; k < U; ++k)
            if (e + k * CSR_BLOCK_SIZE < n && r[k] >= 0 && r[k] < num_kv)
                atomicAdd(&cnt[r[k] >> 2], 1u << (8 * (r[k] & 3)));
    }
    __syncthreads();
    for (int i = tid; i < nw; i += CSR_BLOCK_SIZE) hist[(long)p * nw + i] = cnt[i];
}
// Thread (g, word w): the parts [g pp, (g + 1) pp) of w, pp = ceil(P / CSR_OFF_GROUPS).
__global__ __launch_bounds__(CSR_OFFSETS_BLOCK_SIZE) void csr_offsets_kernel(
    const unsigned* __restrict__ hist, int P, int nw, unsigned* __restrict__ off,
    int* __restrict__ local, int* __restrict__ blocksum) {
    __shared__ unsigned gs[CSR_OFF_GROUPS][4][CSR_OFF_WORDS];
    const int tid = opus::thread_id_x(), lw = tid % CSR_OFF_WORDS, g = tid / CSR_OFF_WORDS;
    const int w = opus::block_id_x() * CSR_OFF_WORDS + lw, wc = min(w, nw - 1);
    const int pp = (P + CSR_OFF_GROUPS - 1) / CSR_OFF_GROUPS, p0 = g * pp;
    unsigned h[CSR_OFF_PARTS], c[4] = {};
#pragma unroll
    for (int i = 0; i < CSR_OFF_PARTS; ++i) h[i] = hist[(long)min(p0 + i, P - 1) * nw + wc];
    __builtin_amdgcn_sched_barrier(0);   // every load in flight before the first is used
#pragma unroll
    for (int i = 0; i < CSR_OFF_PARTS; ++i) {
        if (i >= pp || p0 + i >= P) h[i] = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) c[k] += (h[i] >> (8 * k)) & 255u;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) gs[g][k][lw] = c[k];
    __syncthreads();
    // exclusive prefix over parts: the groups before g, then the group's parts in order
    unsigned b[4] = {};
    for (int u = 0; u < g; ++u)
#pragma unroll
        for (int k = 0; k < 4; ++k) b[k] += gs[u][k][lw];
    if (w < nw)
#pragma unroll
        for (int i = 0; i < CSR_OFF_PARTS; ++i) {
            if (i >= pp || p0 + i >= P) break;
            *reinterpret_cast<opus::u32x2_t*>(off + (long)(p0 + i) * 2 * nw + 2 * w) =
                opus::u32x2_t{b[0] | (b[1] << 16), b[2] | (b[3] << 16)};
#pragma unroll
            for (int k = 0; k < 4; ++k) b[k] += (h[i] >> (8 * k)) & 255u;
        }
    if (g != 0) return;
    // group 0 (one wave): exclusive prefix of the 4-row sums over the CTA's words (rows beyond
    // num_kv count 0)
    unsigned t[4] = {};
    for (int u = 0; u < CSR_OFF_GROUPS; ++u)
#pragma unroll
        for (int k = 0; k < 4; ++k) t[k] += gs[u][k][lw];
    const int sum = w < nw ? (int)(t[0] + t[1] + t[2] + t[3]) : 0;
    int incl = sum;
#pragma unroll
    for (int d = 1; d < CSR_OFF_WORDS; d <<= 1) {
        const int x = opus::shfl(incl, max(lw - d, 0), WAVE);
        if (lw >= d) incl += x;
    }
    const int ex = incl - sum;
    if (w < nw)
        *reinterpret_cast<i32x4_t*>(local + 4 * w) = i32x4_t{
            ex, ex + (int)t[0], ex + (int)(t[0] + t[1]), ex + (int)(t[0] + t[1] + t[2])};
    if (lw == CSR_OFF_WORDS - 1) blocksum[opus::block_id_x()] = incl;
}
// As gfx950's: tokens PF at a time, their indices and row_ptr entries loaded first (clamped), one
// explicit wait, then token by token the LDS cursor increments and dest stores, the cursors of a
// token done (wait_lds) before the barrier to the next.  topk <= 2 * CSR_BLOCK_SIZE.
__global__ __launch_bounds__(CSR_BLOCK_SIZE) void csr_scatter_kernel(
    const int* __restrict__ idx, int Tc, int topk, int TP, int num_kv,
    const unsigned* __restrict__ off, const int* __restrict__ local,
    const int* __restrict__ blocksum, int* __restrict__ row_ptr, int* __restrict__ dest) {
    // uint16 cursor per row, 2 per word; then blk[nblk + 1]
    extern __shared__ unsigned cur[];
    constexpr int PF = 16, EPT = 2;
    const int nw = (num_kv + 3) / 4, p = opus::block_id_x(), tid = opus::thread_id_x();
    const int nblk = (nw + CSR_OFF_WORDS - 1) / CSR_OFF_WORDS;   // <= CSR_BLOCK_SIZE
    int* blk = reinterpret_cast<int*>(cur + 2 * nw);
    {   // the part's cursors (2 nw words, as nw 8-byte pairs), every load in flight first
        constexpr int CW = ((gfx950::CSR_KV_MAX + 3) / 4 + CSR_BLOCK_SIZE - 1) / CSR_BLOCK_SIZE;
        const auto* src = reinterpret_cast<const opus::u32x2_t*>(off + (long)p * 2 * nw);
        opus::u32x2_t v[CW];
#pragma unroll
        for (int k = 0; k < CW; ++k) v[k] = src[min(tid + k * CSR_BLOCK_SIZE, nw - 1)];
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int k = 0; k < CW; ++k)
            if (tid + k * CSR_BLOCK_SIZE < nw)
                reinterpret_cast<opus::u32x2_t*>(cur)[tid + k * CSR_BLOCK_SIZE] = v[k];
    }
    // inclusive scan of the csr_offsets CTA totals -> blk[i + 1]; blk[0] = 0
    const int bs = tid < nblk ? blocksum[tid] : 0;
    if (tid <= nblk) blk[tid] = 0;
    __syncthreads();
    if (tid < nblk) blk[tid + 1] = bs;
    __syncthreads();
    for (int d = 1; d < nblk; d <<= 1) {
        const int x = (tid < nblk && tid >= d) ? blk[tid + 1 - d] : 0;
        __syncthreads();
        if (tid < nblk) blk[tid + 1] += x;
        __syncthreads();
    }
    // this CTA's slice of row_ptr (for dkv_reduce)
    {
        const int per = (num_kv + 1 + gridDim.x - 1) / gridDim.x, r0 = p * per,
                  r1 = min(num_kv + 1, r0 + per);
        for (int r = r0 + tid; r < r1; r += CSR_BLOCK_SIZE)
            row_ptr[r] = r < num_kv ? blk[r / CSR_OFFSETS_ROWS] + local[r] : blk[nblk];
    }
    const int t0 = p * TP, t1 = min(Tc, t0 + TP);
    for (int tb = t0; tb < t1; tb += PF) {
        int r[PF][EPT], base[PF][EPT];
#pragma unroll
        for (int k = 0; k < PF; ++k) {
            const int* it = idx + (long)min(tb + k, t1 - 1) * topk;
#pragma unroll
            for (int j = 0; j < EPT; ++j)
                r[k][j] = it[(unsigned)min(tid + j * CSR_BLOCK_SIZE, topk - 1)];
        }
#pragma unroll
        for (int k = 0; k < PF; ++k)
#pragma unroll
            for (int j = 0; j < EPT; ++j) {
                const unsigned rc = min(max(r[k][j], 0), num_kv - 1);
                base[k][j] = blk[rc / CSR_OFFSETS_ROWS] + local[rc];
            }
#if defined(__HIP_DEVICE_COMPILE__)
        opus::s_wait_loadcnt(0_I);
#endif
#pragma unroll
        for (int k = 0; k < PF; ++k) {
            if (tb + k >= t1) break;   // uniform across the CTA
            int* dt = dest + (long)(tb + k) * topk;
#pragma unroll
            for (int j = 0; j < EPT; ++j) {
                const int rr = r[k][j];
                const unsigned e = tid + j * CSR_BLOCK_SIZE;
                if (e < (unsigned)topk) {
                    int d = -1;
                    if (rr >= 0 && rr < num_kv) {
                        const unsigned sh = 16 * (rr & 1);
                        d = base[k][j] + ((atomicAdd(&cur[rr >> 1], 1u << sh) >> sh) & 0xffffu);
                    }
                    dt[e] = d;   // coalesced (entry order)
                }
            }
            wait_lds();
            lds_barrier();
        }
    }
}

}   // namespace opus_sparse_mla_bwd::gfx1250
