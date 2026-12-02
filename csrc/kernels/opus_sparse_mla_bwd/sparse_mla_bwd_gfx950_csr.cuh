// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// CSR of one chunk: per KV row, the (token, slot) pairs that use it.  csr_*_kernel (transposition,
// no sort) and the helpers of the rocPRIM radix-sort fallback (csr_row_ptr_kernel, csr_dest_kernel;
// sparse_mla_bwd.cu).
#pragma once
#include "sparse_mla_bwd_gfx950_common.cuh"

namespace opus_sparse_mla_bwd::gfx950 {

// CSR by transposition (no sort).  Tokens of the chunk are split into P parts of TP consecutive
// tokens (P <= 256, TP <= 255).  A token selects each KV row at most once (top-k indices are
// distinct), so:
//   - csr_count_kernel: per part, per row: count (uint8, packed 4 per word, LDS atomics),
//     hist[P][nw].
//   - csr_offsets_kernel: per row, per part: exclusive prefix over parts (uint16, packed 2 per
//     word), off[P][2 nw]; per CTA of 1024 rows: exclusive prefix of the row counts within the CTA
//     (local[r]) and the CTA total.
//   - csr_scatter_kernel: scans the <= 80 CTA totals in LDS, so row_ptr[r] = blk[r >> 10] +
//     local[r] (and writes its slice of row_ptr for dkv_reduce); then per part, token by token:
//     dest[t, slot] = row_ptr[r] + cursor[r]++ (LDS).
// Entries of a row end up in part order, then token order: exactly the stable sort by row,
// deterministic. dest (not its inverse) is produced: written in entry order it is coalesced, and
// dkv_partial uses it to write each slot's contribution straight into its CSR position, so
// dkv_reduce reads every KV row's contributions as one contiguous run. Indices < 0 or >= num_kv are
// skipped.  Needs num_kv <= CSR_KV_MAX (cursors in LDS) and chunk tokens <= CSR_TOKENS_MAX: parts
// of at most 255 tokens, so a row's 8-bit count in a part cannot overflow (a token selects a row
// once). csr_scatter LDS: 2 B per row + CTA offsets <= 160 KB
constexpr int CSR_BLOCK_SIZE = 1024, CSR_KV_MAX = 81600, CSR_TOKENS_MAX = 255 * 256;
// Sort key of the rocPRIM fallback: the KV row, or all ones (sorts last) for a slot outside [0,
// num_kv), so that the low bit_width(num_kv) bits the sort reads order every entry.
struct csr_sort_key {
    int num_kv;
    __host__ __device__ unsigned operator()(int r) const {
        return (unsigned)r < (unsigned)num_kv ? (unsigned)r : 0xffffffffu;
    }
};
__global__ __launch_bounds__(CSR_BLOCK_SIZE) void csr_count_kernel(const int* idx, int Tc, int topk,
                                                                   int TP, int num_kv,
                                                                   unsigned* hist) {
    extern __shared__ unsigned cnt[];
    const int nw = (num_kv + 3) / 4, p = opus::block_id_x();
    for (int i = opus::thread_id_x(); i < nw; i += CSR_BLOCK_SIZE) cnt[i] = 0;
    __syncthreads();
    const long e0 = (long)p * TP * topk, e1 = (long)min(Tc, (p + 1) * TP) * topk;
    for (long e = e0 + opus::thread_id_x(); e < e1; e += CSR_BLOCK_SIZE) {
        const int r = idx[e];
        if (r >= 0 && r < num_kv) atomicAdd(&cnt[r >> 2], 1u << (8 * (r & 3)));
    }
    __syncthreads();
    for (int i = opus::thread_id_x(); i < nw; i += CSR_BLOCK_SIZE) hist[(long)p * nw + i] = cnt[i];
}
// 1024 rows per csr_offsets CTA
constexpr int CSR_OFFSETS_BLOCK_SIZE = 256, CSR_OFFSETS_ROWS = 4 * CSR_OFFSETS_BLOCK_SIZE;
__global__ __launch_bounds__(CSR_OFFSETS_BLOCK_SIZE) void csr_offsets_kernel(
    const unsigned* __restrict__ hist, int P, int nw, unsigned* __restrict__ off,
    int* __restrict__ local, int* __restrict__ blocksum) {
    __shared__ int scan[CSR_OFFSETS_BLOCK_SIZE];
    const int tid = opus::thread_id_x(), w = opus::block_id_x() * CSR_OFFSETS_BLOCK_SIZE + tid;
    unsigned c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    if (w < nw) {
#pragma unroll 8
        for (int p = 0; p < P; ++p) {
            const unsigned c = hist[(long)p * nw + w];
            *reinterpret_cast<u32x2_t*>(off + (long)p * 2 * nw + 2 * w) =
                u32x2_t{c0 | (c1 << 16), c2 | (c3 << 16)};
            c0 += c & 255u;
            c1 += (c >> 8) & 255u;
            c2 += (c >> 16) & 255u;
            c3 += c >> 24;
        }
    }
    // exclusive prefix of the 4-row sums over the CTA (rows beyond num_kv count 0)
    const int sum = (int)(c0 + c1 + c2 + c3);
    scan[tid] = sum;
    __syncthreads();
    for (int d = 1; d < CSR_OFFSETS_BLOCK_SIZE; d <<= 1) {
        const int x = tid >= d ? scan[tid - d] : 0;
        __syncthreads();
        scan[tid] += x;
        __syncthreads();
    }
    const int ex = scan[tid] - sum;
    if (w < nw)
        *reinterpret_cast<i32x4_t*>(local + 4 * w) =
            i32x4_t{ex, ex + (int)c0, ex + (int)(c0 + c1), ex + (int)(c0 + c1 + c2)};
    if (tid == CSR_OFFSETS_BLOCK_SIZE - 1) blocksum[opus::block_id_x()] = scan[tid];
}
// Tokens are taken PF at a time: their indices and row_ptr entries are loaded first (unconditional,
// clamped loads), then one explicit vmcnt(0) -- seen by the waitcnt pass -- so the stores of the
// batch need no further waits (predicated loads would make the compiler wait for the previous
// token's stores before every store).  Then each token: LDS cursor increments + dest stores, a
// barrier between tokens.  topk <= 2 * CSR_BLOCK_SIZE.
__global__ __launch_bounds__(CSR_BLOCK_SIZE) void csr_scatter_kernel(
    const int* __restrict__ idx, int Tc, int topk, int TP, int num_kv,
    const unsigned* __restrict__ off, const int* __restrict__ local,
    const int* __restrict__ blocksum, int* __restrict__ row_ptr, int* __restrict__ dest) {
    // uint16 cursor per row, 2 per word; then blk[nblk + 1]
    extern __shared__ unsigned cur[];
    constexpr int PF = 16, EPT = 2;
    const int nw = (num_kv + 3) / 4, p = opus::block_id_x(), tid = opus::thread_id_x();
    const int nblk =
        (nw + CSR_OFFSETS_BLOCK_SIZE - 1) / CSR_OFFSETS_BLOCK_SIZE;   // <= CSR_BLOCK_SIZE
    int* blk = reinterpret_cast<int*>(cur + 2 * nw);
    for (int i = tid; i < 2 * nw; i += CSR_BLOCK_SIZE) cur[i] = off[(long)p * 2 * nw + i];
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
        for (int k = 0; k < PF; ++k)
#pragma unroll
            for (int j = 0; j < EPT; ++j) {
                const int e = min(tid + j * CSR_BLOCK_SIZE, topk - 1), t = min(tb + k, t1 - 1);
                r[k][j] = idx[(long)t * topk + e];
            }
#pragma unroll
        for (int k = 0; k < PF; ++k)
#pragma unroll
            for (int j = 0; j < EPT; ++j) {
                const int rc = min(max(r[k][j], 0), num_kv - 1);
                base[k][j] = blk[rc / CSR_OFFSETS_ROWS] + local[rc];
            }
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
        opus::s_wait_loadcnt(0_I);
#else
        opus::s_waitcnt_vmcnt(0_I);
#endif
#pragma unroll
        for (int k = 0; k < PF; ++k) {
            if (tb + k >= t1) break;   // uniform across the CTA
#pragma unroll
            for (int j = 0; j < EPT; ++j) {
                const int rr = r[k][j], e = tid + j * CSR_BLOCK_SIZE;
                if (e < topk) {
                    int d = -1;
                    if (rr >= 0 && rr < num_kv) {
                        const unsigned sh = 16 * (rr & 1);
                        d = base[k][j] + ((atomicAdd(&cur[rr >> 1], 1u << sh) >> sh) & 0xffffu);
                    }
                    dest[(long)(tb + k) * topk + e] = d;   // coalesced (entry order)
                }
            }
            // token tb + k's cursor updates before token tb + k + 1's (the workgroup fences add no
            // vmcnt wait, so the dest stores are not waited for; each atomic's result was already
            // waited for by its store)
            __syncthreads();
        }
    }
}

// CSR row pointers from the radix-sorted keys (valid keys < num_kv, invalid ones are 0xffffffff and
// sort last): row_ptr[r] = first position whose key >= r.  Thread i in [0, n] fills rows (key[i -
// 1], key[i]], so empty rows get the next non-empty row's start and row_ptr[num_kv] = number of
// valid entries.
__global__ void csr_dest_kernel(const int* inv, const int* row_ptr, int num_kv, int* dest) {
    const int i = opus::block_id_x() * opus::block_size_x() + opus::thread_id_x();
    if (i < row_ptr[num_kv]) dest[inv[i]] = i;
}
__global__ void csr_row_ptr_kernel(const unsigned* skeys, int n, int num_kv, int* row_ptr) {
    const int i = opus::block_id_x() * opus::block_size_x() + opus::thread_id_x();
    if (i > n) return;
    const int prev = i == 0 ? -1 : (int)min(skeys[i - 1], (unsigned)num_kv);
    const int cur = i == n ? num_kv : (int)min(skeys[i], (unsigned)num_kv);
    for (int r = prev + 1; r <= cur; ++r) row_ptr[r] = i;
}

}   // namespace opus_sparse_mla_bwd::gfx950
