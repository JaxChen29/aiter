// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Union items on gfx1250.  An item is g consecutive tokens (g H <= 64 rows); its list is the union
// of the tokens' top-k lists in KV row order, with the tokens that hold each entry as the bits of
// a byte.  dq runs an item as one token of g H heads (dq_union_args), and the CSR, dkv_partial and
// dkv_reduce take its list as `seg` tokens of topk / seg entries, so that an entry shared by the
// item's tokens (neighbouring tokens' lists overlap) gets one partial row instead of one per
// token.  One CTA per item marks the rows of the valid slots in an LDS map of the KV pool (a field
// of B >= g bits a row, R = 32 / B rows a word; bit i: token i), then stages the marked rows in
// order in LDS (row | bits << 24) and writes them out by 16-byte stores: the list ([items, lp], -1
// past its length), the token bits (0 past the length, up to whole 64-key blocks) and the length.
// A row a token holds k > 1 times counts k times (as in the token kernels): its other k - 1 slots
// follow the marked rows as entries of that token alone, sorted by (row, token).  A thread scans
// an odd count of map words (b32 reads without bank conflicts), so its marked rows stay in order;
// its loops run per nonzero field, and the scans' sums are DPP wave sums.
#pragma once
#include "sparse_mla_bwd_gfx1250_common.cuh"

namespace opus_sparse_mla_bwd::gfx1250 {

constexpr int UNION_THREADS = 1024, UNION_KV_MAX = 81600, UNION_SLOTS = 8 * 2048;

// Inclusive sum over the lanes of a wave32: DPP row_shr 1, 2, 4, 8 within each row of 16 lanes,
// then the low row's sum into the high row
__device__ __forceinline__ int union_wave_sum(int x, int lane) {
    x += __builtin_amdgcn_update_dpp(0, x, 0x111, 0xF, 0xF, false);
    x += __builtin_amdgcn_update_dpp(0, x, 0x112, 0xF, 0xF, false);
    x += __builtin_amdgcn_update_dpp(0, x, 0x114, 0xF, 0xF, false);
    x += __builtin_amdgcn_update_dpp(0, x, 0x118, 0xF, 0xF, false);
    return x + (lane >= 16 ? __builtin_amdgcn_readlane(x, 15) : 0);
}

template <int B>
__global__ __launch_bounds__(UNION_THREADS) void union_kernel(const int* idx, int g, int topk,
                                                              int num_tokens, int num_kv, int lp,
                                                              int* uidx, unsigned char* umask,
                                                              int* ulen) {
    static_assert(UNION_THREADS / WAVE == WAVE, "the waves' sums are scanned a lane a wave");
    // a field is nonzero iff its high bit or the carry of its low bits plus LO is set
    constexpr int R = 32 / B;
    constexpr unsigned ONES = ~0u / ((1u << B) - 1), LO = ONES * ((1u << (B - 1)) - 1),
                       HI = ONES << (B - 1);
    // field r % R of word r / R: row r's tokens
    __shared__ __attribute__((aligned(16))) unsigned map[UNION_KV_MAX / 4];
    // the repeated slots (8 row + token) while they sort, then the list (row | token bits << 24)
    __shared__ __attribute__((aligned(16))) unsigned stage[UNION_SLOTS];
    __shared__ unsigned spare[WAVE];   // the invalid slots' atomics, a word a lane
    __shared__ int wsum[UNION_THREADS / WAVE], ndup;
    const int item = opus::block_id_x(), tid = opus::thread_id_x();
    // launch guards: a bad launch exits (the LDS arrays' bounds, the fields' width, an item past
    // the tokens)
    if (num_kv < 1 || num_kv > UNION_KV_MAX || topk < 1 || g < 1 || g > B ||
        g * topk > UNION_SLOTS || lp < g * topk || lp % 64 || num_tokens <= item * g)
        return;
    const int lane = tid % WAVE, w = tid / WAVE, nw = (num_kv + R - 1) / R;
    // the thread's slots tid + k UNION_THREADS first, all loads in flight under the map's zeroing
    constexpr int SPT = UNION_SLOTS / UNION_THREADS;
    const int* ix = idx + (long)item * g * topk;
    const int ns = min(num_tokens - item * g, g) * topk;   // the slots of the item's tokens
    int rs[SPT];
#pragma unroll
    for (int k = 0; k < SPT; ++k)
        rs[k] = k * UNION_THREADS < ns ? ix[min(tid + k * UNION_THREADS, ns - 1)] : -1;
    for (int i = 4 * tid; i < nw; i += 4 * UNION_THREADS)
        *reinterpret_cast<uint4*>(map + i) = make_uint4(0, 0, 0, 0);
    if (tid == 0) ndup = 0;
    __syncthreads();
    // the slots' atomics 4 at a time in flight (an invalid slot ORs 0 into its lane's spare word),
    // then their repeats; slot e's token e / topk = 2 e tdiv >> 32 (exact: e topk < 2^31)
    const unsigned tdiv = (0x80000000u + topk - 1) / topk;
#pragma unroll
    for (int k0 = 0; k0 < SPT && k0 * UNION_THREADS < ns; k0 += 4) {
        unsigned old[4], bit[4], key[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int e = tid + (k0 + k) * UNION_THREADS;
            const unsigned r = e < ns ? rs[k0 + k] : ~0u, i = __umulhi(2 * e, tdiv);
            const bool ok = r < (unsigned)num_kv;
            key[k] = 8 * r + i;
            bit[k] = ok ? 1u << (B * (r % R) + i) : 0u;
            old[k] = atomicOr(ok ? &map[r / R] : &spare[lane], bit[k]);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if (old[k] & bit[k]) stage[atomicAdd(&ndup, 1)] = key[k];
    }
    __syncthreads();
    // the repeated slots in (row, token) order: a bitonic sort, padded with ~0
    const int nd = ndup, np2 = nd > 1 ? 1 << (32 - __builtin_clz(nd - 1)) : nd;
    unsigned rep[SPT];   // the sorted repeats, held while the stage buffer takes the list
    if (nd) {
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
#pragma unroll
        for (int k = 0; k < SPT; ++k) {
            const int i = tid + k * UNION_THREADS;
            rep[k] = i < nd ? stage[i] : 0u;
        }
    }
    // thread t stages the marked rows of words [t W, t W + W) from its exclusive prefix on, W odd
    const int W = (nw + UNION_THREADS - 1) / UNION_THREADS | 1;
    const int w0 = min(tid * W, nw), w1 = min(w0 + W, nw);
    auto nonzero = [](unsigned v) { return ((v & LO) + LO | v) & HI; };   // the fields' high bits
    // f(i, word i) for the thread's words: 4 reads in flight at a time, then the rest one by one
    auto words = [&](auto&& f) {
        int i = w0;
        for (; i + 4 <= w1; i += 4) {
            unsigned v[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) v[c] = map[i + c];
#pragma unroll
            for (int c = 0; c < 4; ++c) f(i + c, v[c]);
        }
        for (; i < w1; ++i) f(i, map[i]);
    };
    int cnt = 0;
    words([&](int, unsigned v) { cnt += __builtin_popcount(nonzero(v)); });
    const int inc = union_wave_sum(cnt, lane);
    if (lane == WAVE - 1) wsum[w] = inc;
    __syncthreads();   // also every thread's repeats read
    // lane u: the entries of waves 0 .. u
    const int z = union_wave_sum(wsum[lane], lane);
    int len = __builtin_amdgcn_readlane(z, WAVE - 1);
    unsigned* out = stage + inc - cnt + (w ? __builtin_amdgcn_readlane(z, w - 1) : 0);
    // the marked rows, one a nonzero field
    words([&](int i, unsigned v) {
        for (unsigned nz = nonzero(v); nz; nz &= nz - 1) {
            const unsigned b = __builtin_ctz(nz);   // the field's high bit
            *out++ = (R * i + b / B) | (v >> (b + 1 - B) & ((1u << B) - 1)) << 24;
        }
    });
    if (nd) {
#pragma unroll
        for (int k = 0; k < SPT; ++k) {
            const int i = tid + k * UNION_THREADS;
            if (i < nd) stage[len + i] = (rep[k] >> 3) | (1u << (rep[k] & 7)) << 24;
        }
        len += nd;
    }
    // past the length up to whole 64-key blocks: row -1 (rows sign-extend from 24 bits), bits 0
    const int mend = (len + 63) / 64 * 64;
    if (len + tid < mend) stage[len + tid] = 0xffffffu;
    __syncthreads();
    // 4 entries a thread at a time up to mend, then the list's -1 pads
    int* uo = uidx + (long)item * lp;
    unsigned char* mo = umask + (long)item * lp;
    auto row = [](unsigned s) { return (int)(s << 8) >> 8; };
    for (int e = 4 * tid; e < mend; e += 4 * UNION_THREADS) {
        const uint4 s = *reinterpret_cast<const uint4*>(stage + e);
        *reinterpret_cast<int4*>(uo + e) = make_int4(row(s.x), row(s.y), row(s.z), row(s.w));
        *reinterpret_cast<uchar4*>(mo + e) =
            make_uchar4(s.x >> 24, s.y >> 24, s.z >> 24, s.w >> 24);
    }
    for (int q = mend / 4 + tid; q < lp / 4; q += UNION_THREADS)
        reinterpret_cast<int4*>(uo)[q] = make_int4(-1, -1, -1, -1);
    if (tid == 0) ulen[item] = len;
}

}   // namespace opus_sparse_mla_bwd::gfx1250
