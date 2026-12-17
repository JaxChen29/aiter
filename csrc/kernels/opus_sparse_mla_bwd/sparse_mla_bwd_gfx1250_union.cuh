// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Union items on gfx1250.  An item is g consecutive tokens (g H <= 64 rows); its list is the union
// of the tokens' top-k lists in KV row order, with the tokens that hold each entry as the bits of
// a byte.  dq runs an item as one token of g H heads (dq_union_args), and the CSR, dkv_partial and
// dkv_reduce take its list as `seg` tokens of topk / seg entries, so that an entry shared by the
// item's tokens (neighbouring tokens' lists overlap) gets one partial row instead of one per
// token.  One CTA per item marks the rows of the valid slots in an LDS byte map of the KV pool
// (bit i: token i), then writes the marked rows in order: the list ([items, lp], -1 past its
// length), the token bits (0 past the length, up to whole 64-key blocks) and the length.  A row a
// token holds k > 1 times counts k times (as in the token kernels): its other k - 1 slots follow
// the marked rows as entries of that token alone, sorted by (row, token).
#pragma once
#include "sparse_mla_bwd_gfx1250_common.cuh"

namespace opus_sparse_mla_bwd::gfx1250 {

constexpr int UNION_THREADS = 1024, UNION_KV_MAX = 81600, UNION_SLOTS = 8 * 2048;

__global__ __launch_bounds__(UNION_THREADS) void union_kernel(const int* idx, int g, int topk,
                                                              int num_tokens, int num_kv, int lp,
                                                              int* uidx, unsigned char* umask,
                                                              int* ulen) {
    __shared__ unsigned map[UNION_KV_MAX / 4];   // byte r % 4 of word r / 4: row r's tokens
    __shared__ unsigned dup[UNION_SLOTS];        // repeated slots: 8 row + token
    __shared__ int wsum[UNION_THREADS / WAVE], ndup;
    const int item = opus::block_id_x(), tid = opus::thread_id_x();
    const int lane = tid % WAVE, w = tid / WAVE, nw = (num_kv + 3) / 4;
    // the thread's slots first, all loads in flight under the map's zeroing (a load per atomic
    // waited for each load)
    constexpr int SPT = UNION_SLOTS / UNION_THREADS;
    const int* ix = idx + (long)item * g * topk;
    const int ns = min(num_tokens - item * g, g) * topk;   // the slots of the item's tokens
    int rs[SPT];
#pragma unroll
    for (int k = 0; k < SPT; ++k) {
        const int e = tid + k * UNION_THREADS;
        rs[k] = e < ns ? ix[e] : -1;
    }
    for (int i = tid; i < nw; i += UNION_THREADS) map[i] = 0;
    if (tid == 0) ndup = 0;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < SPT; ++k) {
        const int e = tid + k * UNION_THREADS, r = rs[k], i = e / topk;
        const unsigned bit = (1u << i) << (8 * (r & 3));
        if ((unsigned)r < (unsigned)num_kv && (atomicOr(&map[r >> 2], bit) & bit))
            dup[atomicAdd(&ndup, 1)] = 8 * r + i;
    }
    __syncthreads();
    // the repeated slots in (row, token) order: a bitonic sort, padded with ~0
    const int nd = ndup, np2 = nd > 1 ? 1 << (32 - __builtin_clz(nd - 1)) : nd;
    for (int i = nd + tid; i < np2; i += UNION_THREADS) dup[i] = ~0u;
    for (int k = 2; k <= np2; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            __syncthreads();
            for (int i = tid; i < np2; i += UNION_THREADS) {
                const int l = i ^ j;
                if (l > i && (dup[i] > dup[l]) == ((i & k) == 0)) {
                    const unsigned t = dup[i];
                    dup[i] = dup[l];
                    dup[l] = t;
                }
            }
        }
    __syncthreads();
    // thread t writes the marked rows of words [t W, t W + W) from its exclusive prefix on
    const int W = (nw + UNION_THREADS - 1) / UNION_THREADS;
    const int w0 = min(tid * W, nw), w1 = min(w0 + W, nw);
    int cnt = 0;
    for (int i = w0; i < w1; ++i) {
        const unsigned v = map[i];
        cnt += ((v & 0xffu) != 0) + ((v & 0xff00u) != 0) + ((v & 0xff0000u) != 0) + (v >> 24 != 0);
    }
    int inc = cnt;
    for (int d = 1; d < WAVE; d <<= 1) {
        const int y = __shfl_up(inc, d, WAVE);
        if (lane >= d) inc += y;
    }
    if (lane == WAVE - 1) wsum[w] = inc;
    __syncthreads();
    int base = 0, len = 0;
    for (int u = 0; u < UNION_THREADS / WAVE; ++u) {
        base += u < w ? wsum[u] : 0;
        len += wsum[u];
    }
    int pos = base + inc - cnt;
    int* uo = uidx + (long)item * lp;
    unsigned char* mo = umask + (long)item * lp;
    for (int i = w0; i < w1; ++i) {
        const unsigned v = map[i];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const unsigned m = (v >> (8 * b)) & 0xffu;
            if (m) {
                uo[pos] = 4 * i + b;
                mo[pos++] = (unsigned char)m;
            }
        }
    }
    for (int i = tid; i < nd; i += UNION_THREADS) {
        uo[len + i] = (int)(dup[i] >> 3);
        mo[len + i] = (unsigned char)(1u << (dup[i] & 7));
    }
    len += nd;
    for (int e = len + tid; e < lp; e += UNION_THREADS) uo[e] = -1;
    for (int e = len + tid; e < (len + 63) / 64 * 64; e += UNION_THREADS) mo[e] = 0;
    if (tid == 0) ulen[item] = len;
}

}   // namespace opus_sparse_mla_bwd::gfx1250
