// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Union items on gfx1250.  An item is g consecutive tokens (g H <= 64 rows); its list is the union
// of the tokens' top-k lists in KV row order, with the tokens that hold each entry as the bits of
// a byte.  dq runs an item as one token of g H heads (dq_union_args), and the CSR, dkv_partial and
// dkv_reduce take its list as `seg` tokens of topk / seg entries, so that an entry shared by the
// item's tokens (neighbouring tokens' lists overlap) gets one partial row instead of one per
// token.  One CTA per item marks the rows of the valid slots in an LDS byte map of the KV pool
// (bit i: token i), then stages the marked rows in order in LDS (row | bits << 24) and writes
// them out by 16-byte stores: the list ([items, lp], -1 past its length), the token bits (0 past
// the length, up to whole 64-key blocks) and the length.  A row a token holds k > 1 times counts
// k times (as in the token kernels): its other k - 1 slots follow the marked rows as entries of
// that token alone, sorted by (row, token).  A thread scans an odd count of map words (b32 reads
// without bank conflicts), so its marked rows stay in order.
#pragma once
#include "sparse_mla_bwd_gfx1250_common.cuh"

namespace opus_sparse_mla_bwd::gfx1250 {

constexpr int UNION_THREADS = 1024, UNION_KV_MAX = 81600, UNION_SLOTS = 8 * 2048;

__global__ __launch_bounds__(UNION_THREADS) void union_kernel(const int* idx, int g, int topk,
                                                              int num_tokens, int num_kv, int lp,
                                                              int* uidx, unsigned char* umask,
                                                              int* ulen) {
    // byte r % 4 of word r / 4: row r's tokens
    __shared__ __attribute__((aligned(16))) unsigned map[UNION_KV_MAX / 4];
    // the repeated slots (8 row + token) while they sort, then the list (row | token bits << 24)
    __shared__ __attribute__((aligned(16))) unsigned stage[UNION_SLOTS];
    __shared__ int wsum[UNION_THREADS / WAVE], ndup;
    // launch guards: a bad launch exits (the LDS arrays' bounds)
    if (num_kv < 1 || num_kv > UNION_KV_MAX || topk < 1 || g < 1 || g * topk > UNION_SLOTS ||
        lp < g * topk || lp % 64)
        return;
    const int item = opus::block_id_x(), tid = opus::thread_id_x();
    const int lane = tid % WAVE, w = tid / WAVE, nw = (num_kv + 3) / 4;
    // the thread's slots first, all loads in flight under the map's zeroing
    constexpr int SPT = UNION_SLOTS / UNION_THREADS;
    const int* ix = idx + (long)item * g * topk;
    const int ns = min(num_tokens - item * g, g) * topk;   // the slots of the item's tokens
    int rs[SPT];
#pragma unroll
    for (int k = 0; k < SPT; ++k) {
        const int e = tid + k * UNION_THREADS;
        rs[k] = e < ns ? ix[e] : -1;
    }
    for (int i = 4 * tid; i < nw; i += 4 * UNION_THREADS)
        *reinterpret_cast<uint4*>(map + i) = make_uint4(0, 0, 0, 0);
    if (tid == 0) ndup = 0;
    __syncthreads();
    // the slots' atomics 4 at a time in flight, then their repeats
#pragma unroll
    for (int k0 = 0; k0 < SPT; k0 += 4) {
        unsigned old[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = rs[k0 + k], i = (tid + (k0 + k) * UNION_THREADS) / topk;
            old[k] = (unsigned)r < (unsigned)num_kv
                         ? atomicOr(&map[r >> 2], (1u << i) << (8 * (r & 3)))
                         : 0u;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = rs[k0 + k], i = (tid + (k0 + k) * UNION_THREADS) / topk;
            if ((unsigned)r < (unsigned)num_kv && (old[k] & (1u << i) << (8 * (r & 3))))
                stage[atomicAdd(&ndup, 1)] = 8 * r + i;
        }
    }
    __syncthreads();
    // the repeated slots in (row, token) order: a bitonic sort, padded with ~0
    const int nd = ndup, np2 = nd > 1 ? 1 << (32 - __builtin_clz(nd - 1)) : nd;
    for (int i = nd + tid; i < np2; i += UNION_THREADS) stage[i] = ~0u;
    for (int k = 2; k <= np2; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            __syncthreads();
            for (int i = tid; i < np2; i += UNION_THREADS) {
                const int l = i ^ j;
                if (l > i && (stage[i] > stage[l]) == ((i & k) == 0)) {
                    const unsigned t = stage[i];
                    stage[i] = stage[l];
                    stage[l] = t;
                }
            }
        }
    __syncthreads();
    unsigned rep[SPT];   // the sorted repeats, held while the stage buffer takes the list
#pragma unroll
    for (int k = 0; k < SPT; ++k) {
        const int i = tid + k * UNION_THREADS;
        rep[k] = i < nd ? stage[i] : 0u;
    }
    // thread t stages the marked rows of words [t W, t W + W) from its exclusive prefix on, W odd;
    // a byte is nonzero iff its high bit or the carry of its low 7 bits plus 0x7f is set
    const int W = (nw + UNION_THREADS - 1) / UNION_THREADS | 1;
    const int w0 = min(tid * W, nw), w1 = min(w0 + W, nw);
    int cnt = 0;
    for (int i = w0; i < w1; ++i) {
        const unsigned v = map[i];
        cnt += __builtin_popcount((((v & 0x7f7f7f7fu) + 0x7f7f7f7fu) | v) & 0x80808080u);
    }
    int inc = cnt;
    for (int d = 1; d < WAVE; d <<= 1) {
        const int y = __shfl_up(inc, d, WAVE);
        if (lane >= d) inc += y;
    }
    if (lane == WAVE - 1) wsum[w] = inc;
    __syncthreads();   // also every thread's repeats read
    int base = 0, len = 0;
    for (int u = 0; u < UNION_THREADS / WAVE; ++u) {
        base += u < w ? wsum[u] : 0;
        len += wsum[u];
    }
    int pos = base + inc - cnt;
    for (int i = w0; i < w1; ++i) {
        const unsigned v = map[i];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const unsigned m = (v >> (8 * b)) & 0xffu;
            if (m) stage[pos++] = (unsigned)(4 * i + b) | m << 24;
        }
    }
#pragma unroll
    for (int k = 0; k < SPT; ++k) {
        const int i = tid + k * UNION_THREADS;
        if (i < nd) stage[len + i] = (rep[k] >> 3) | (1u << (rep[k] & 7)) << 24;
    }
    len += nd;
    __syncthreads();
    // 4 entries a thread at a time: -1 / 0 past the length, the bits up to whole 64-key blocks
    int* uo = uidx + (long)item * lp;
    unsigned char* mo = umask + (long)item * lp;
    const int mend = (len + 63) / 64 * 64;
    for (int e = 4 * tid; e < lp; e += 4 * UNION_THREADS) {
        unsigned s[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) s[c] = e + c < len ? stage[e + c] : ~0u;
        *reinterpret_cast<int4*>(uo + e) = make_int4(
            e < len ? (int)(s[0] & 0xffffffu) : -1, e + 1 < len ? (int)(s[1] & 0xffffffu) : -1,
            e + 2 < len ? (int)(s[2] & 0xffffffu) : -1, e + 3 < len ? (int)(s[3] & 0xffffffu) : -1);
        if (e < mend)
            *reinterpret_cast<uchar4*>(mo + e) =
                make_uchar4(e < len ? s[0] >> 24 : 0, e + 1 < len ? s[1] >> 24 : 0,
                            e + 2 < len ? s[2] >> 24 : 0, e + 3 < len ? s[3] >> 24 : 0);
    }
    if (tid == 0) ulen[item] = len;
}

}   // namespace opus_sparse_mla_bwd::gfx1250
