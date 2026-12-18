// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// The pair builders of the v2 dkv_partial. pair_prepass (ported from the split path's
// sparse_mla_bwd_prepass.cu): pair p of items of IT tokens (items 2p and 2p + 1, tokens 2 IT p ..
// 2 IT p + 2 IT - 1) is sorted as one item of 2 IT tokens, one int32 entry per (row, occurrence): a
// key joins the previous key's entry when it is the same row of another token, so a row a token
// selects twice stays two entries. union_pairs: the same layout from OPUS's union lists of the two
// items (below). Outputs, in the group layout of sparse_mla_bwd_gfx1250_dkv_partial_v2.cuh:
// - uni: the union, a's own entries, the shared ones and b's own (rows), -1 past them;
// - rows1: kernel 1's two lists of list_stride + 64 slots, a's the union's first A + S entries and
//   b's its entries from block b0 = A / 64 with the slots before them masked, each row | the
//   item's token bits << 24, the other slots the pair's first shared row (else the list's first
//   row) with no bits;
// - lens1: the lists' lengths in whole 64-slot blocks (at least one), so that kernel 1 writes the
//   records (zeros past the entries) of every slot the dkv_partial reads and every token's dq;
// - meta: (a's blocks, 0, b0, b's blocks from b0).
//
// One workgroup per pair, 16 keys (row << 3 | t) per thread, N = 2^M keys padded with ~0: a
// bitonic network whose descending runs are complemented, so every exchange is a min and a max.
// Exchanges run in registers; between them an LDS relayout moves the next index bits into the
// registers. A block scan of the entry starts by class places the union in LDS, and 16-byte
// stores write the outputs from there.
#include <hip/hip_runtime.h>

#include <rocprim/block/block_scan.hpp>
#include <type_traits>

#include "sparse_mla_bwd.h"

namespace {

constexpr int kRowBits       = 24; // entry = row | token mask << 24
constexpr int kRowMask       = (1 << kRowBits) - 1;
constexpr int kTokBits       = 3; // key = row << 3 | token, so at most 8 tokens a pair
constexpr int kTokMask       = (1 << kTokBits) - 1;
constexpr int kMaxTopk       = 2048; // keys a pair: 2 IT kMaxTopk <= 2^13
constexpr unsigned int kNone = ~0u; // masked and padding slots, above every key
constexpr int kUnionKvMax    = 81600; // OPUS's UNION_KV_MAX: union lists' KV rows (LDS maps)

// A valid key starts an entry unless it is the previous key's row, of another token.
__device__ __forceinline__ bool starts_entry(unsigned int key, unsigned int prev)
{ return key != kNone && ((key >> kTokBits) != (prev >> kTokBits) || key == prev); }

__device__ __forceinline__ unsigned int token_bit(unsigned int key)
{ return key == kNone ? 0 : 1u << (key & kTokMask); }

// Index i lives at LDS slot i + i / 16: one pad dword per 16 keys keeps every relayout free of
// bank conflicts. With index bits r0 .. r0 + R - 1 (r0 = 0 or r0 >= 4) holding a thread's key
// number s and the others its id, key s sits at slot lds_base(tid, r0, R) + lds_off(s, r0).
__device__ __forceinline__ int lds_base(int tid, int r0, int R)
{
    const int hi = tid >> r0 << (r0 + R), lo = tid & ((1 << r0) - 1);
    return hi + (hi >> 4) + lo + (lo >> 4);
}
__device__ __forceinline__ int lds_off(int s, int r0)
{ return r0 ? s * ((1 << r0) + (1 << r0 >> 4)) : s + (s >> 4); }

// Ascending exchange of index bit r0 + q: the lower index keeps the min.
template <int KPT>
__device__ __forceinline__ void exchange(unsigned int (&k)[KPT], int q)
{
#pragma unroll
    for(int s = 0; s < KPT; ++s)
        if(!(s >> q & 1))
        {
            const unsigned int a = k[s], b = k[s | 1 << q];
            k[s]          = min(a, b);
            k[s | 1 << q] = max(a, b);
        }
}

// Sorts the workgroup's 2^M keys ascending, KPT per thread. Thread tid holds indices KPT tid ..
// KPT tid + KPT - 1 on entry and exit; returns the LDS buffer that is free afterwards.
// A relayout keeps its barrier only when keys change waves (r0 or the target layout above 5):
// the delivered pre-pass's sort (FEWBAR, R157), 24 barriers to 9 at M 13.
template <int M, int KPT>
__device__ __forceinline__ int
bitonic_sort(unsigned int (&k)[KPT], unsigned int (*lds)[(1 << M) + (1 << M) / 16], int tid)
{
    constexpr int R = KPT == 32 ? 5 : 4; // index bits within a thread's keys
    int r0 = 0, buf = 0;
    auto relayout = [&](int to) {
        unsigned int* const from_base = lds[buf] + lds_base(tid, r0, R);
        unsigned int* const to_base   = lds[buf] + lds_base(tid, to, R);
#pragma unroll
        for(int s = 0; s < KPT; ++s)
            from_base[lds_off(s, r0)] = k[s];
        // keys change waves only when a layout puts a wave-id bit (tid bit >= 5, wave32) below
        // index bit r0 + R; otherwise each wave reads back only its own stores, which its
        // in-order LDS ops order
        if(r0 > 5 || to > 5)
            __syncthreads();
        else
        {
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
            __builtin_amdgcn_wave_barrier();
        }
#pragma unroll
        for(int s = 0; s < KPT; ++s)
            k[s] = to_base[lds_off(s, to)];
        r0 = to;
        buf ^= 1;
    };
#pragma unroll
    for(int p = 1; p <= M; ++p)
    {
        // a run of 2^p keys with index bit p set is descending: complement its keys (from
        // p = R + 1 the mask depends on tid only)
#pragma unroll
        for(int s = 0; s < KPT; ++s)
        {
            const int i = KPT * tid + s;
            k[s] ^= 0u - ((static_cast<unsigned int>(p > 1 ? i >> (p - 1) : 0) ^
                           static_cast<unsigned int>(p < M ? i >> p : 0)) &
                          1u);
        }
        // index bits p - 1 .. R in groups of R, then bits R - 1 .. 0 in the thread's own keys;
        // constant trip counts let every loop unroll, so k[] is indexed by constants
#pragma unroll
        for(int done = 0; done < M - R; done += R)
        {
            const int top = p - 1 - done, lo = max(top - R + 1, R);
            if(top < R)
                continue;
            relayout(lo);
#pragma unroll
            for(int q = R - 1; q >= 0; --q)
                if(lo + q <= top)
                    exchange(k, q);
        }
        if(r0)
            relayout(0);
#pragma unroll
        for(int b = R - 1; b >= 0; --b)
            if(b < p)
                exchange(k, b);
    }
    __syncthreads(); // the caller reuses both buffers; the last relayouts kept no barrier
    return buf;
}

// KPT keys per thread. Fast: 16-byte aligned topk, topk_k % 128 == 0 and topk_stride % 4 == 0.
template <int M, int KPT, bool Fast, int IT>
__global__ __launch_bounds__((1 << M) / KPT) void pair_prepass_kernel(const int* __restrict__ topk,
                                                                      int topk_stride,
                                                                      int num_tokens,
                                                                      int topk_k,
                                                                      uint64_t div_k,
                                                                      int num_kv,
                                                                      int list_stride,
                                                                      int union_stride,
                                                                      int* __restrict__ rows1,
                                                                      int* __restrict__ lens1,
                                                                      int* __restrict__ uni,
                                                                      int4* __restrict__ meta)
{
    constexpr int N = 1 << M, BlockSize = N / KPT, G = 2 * IT;
    using scan_t = rocprim::block_scan<uint64_t, BlockSize>;
    __shared__ alignas(16) unsigned int lds[2][N + N / 16];
    __shared__ typename scan_t::storage_type storage;

    const int item = blockIdx.x, tid = threadIdx.x, token0 = item * G;
    if(token0 + G > num_tokens || G * topk_k > N) // launch guards: a bad launch exits
        return;
    const int* item_row = topk + static_cast<int64_t>(token0) * topk_stride;
    // keys 4 i .. 4 i + 3 of a thread are slots p .. p + 3 of the pair, p = 4 (i * BlockSize +
    // tid), so a wave reads 128 adjacent slots; any order works, the sort needs each key once.
    // Slots past the pair's tokens read its last token's row, so every load is in bounds.
    // Fast: all of a thread's loads go out before any key is formed (the delivered pre-pass's
    // fix: a short-circuit && in the key test had made each load wait for the one before).
    unsigned int key[KPT];
    int in_row[Fast ? KPT : 1], in_tok[Fast ? KPT / 4 : 1];
#pragma unroll
    for(int i = 0; i < KPT / 4; ++i)
    {
        const int p = 4 * (i * BlockSize + tid);
        int r[4], t[4];
        if constexpr(Fast) // a wave's 128 slots share a token: their rows at a scalar offset
        {
            const int pw = __builtin_amdgcn_readfirstlane(p - 4 * (tid % warpSize));
            in_tok[i]    = static_cast<int>(pw * div_k >> 32);
            const int4 v = *reinterpret_cast<const int4*>(
                item_row + (min(in_tok[i], G - 1) * topk_stride + pw - in_tok[i] * topk_k) +
                4 * (tid % warpSize));
            in_row[4 * i]     = v.x;
            in_row[4 * i + 1] = v.y;
            in_row[4 * i + 2] = v.z;
            in_row[4 * i + 3] = v.w;
            continue;
        }
        else
        {
#pragma unroll
            for(int j = 0; j < 4; ++j)
            {
                t[j] = static_cast<int>((p + j) * div_k >> 32);
                r[j] = item_row[min(t[j], G - 1) * topk_stride + p + j - t[j] * topk_k];
            }
        }
#pragma unroll
        for(int j = 0; j < 4; ++j)
            key[4 * i + j] =
                t[j] < G && static_cast<unsigned int>(r[j]) < static_cast<unsigned int>(num_kv)
                    ? static_cast<unsigned int>(r[j]) << kTokBits | t[j]
                    : kNone;
    }
    if constexpr(Fast) // & evaluates both sides: no branch waits on one row's load
#pragma unroll
        for(int s = 0; s < KPT; ++s)
            key[s] = ((in_tok[s / 4] < G) &
                      (static_cast<unsigned int>(in_row[s]) < static_cast<unsigned int>(num_kv)))
                         ? static_cast<unsigned int>(in_row[s]) << kTokBits | in_tok[s / 4]
                         : kNone;

    unsigned int* const scratch = lds[bitonic_sort<M, KPT>(key, lds, tid)];
    // A run of joining keys holds at most G <= 8 keys, so it crosses at most one thread boundary:
    // each thread publishes its first and last keys and the tokens of its leading run, and adds the
    // next thread's leading run to its own last entry.
    unsigned int lead = token_bit(key[0]);
    bool in_run       = true;
#pragma unroll
    for(int s = 1; s < (1 << kTokBits); ++s)
    {
        in_run = in_run && !starts_entry(key[s], key[s - 1]) && key[s] != kNone;
        lead |= in_run ? token_bit(key[s]) : 0;
    }
    scratch[tid]                 = key[0];
    scratch[BlockSize + tid]     = key[KPT - 1];
    scratch[2 * BlockSize + tid] = lead;
    __syncthreads();
    const unsigned int prev = tid ? scratch[BlockSize + tid - 1] : kNone;
    const unsigned int next = tid + 1 < BlockSize ? scratch[tid + 1] : kNone;
    unsigned int carry =
        next != kNone && !starts_entry(next, key[KPT - 1]) ? scratch[2 * BlockSize + tid + 1] : 0;

    // an entry's class: 1 a's own, 3 shared, 2 b's own (a's tokens are the low IT mask bits)
    auto cls = [](unsigned int m) { return (m & ((1u << IT) - 1) ? 1 : 0) | (m >> IT ? 2 : 0); };
    int n1 = 0, n3 = 0, n2 = 0; // the thread's entries of a's own, shared and b's own
    unsigned int c = carry;
#pragma unroll
    for(int s = KPT - 1; s >= 0; --s)
    {
        const bool start = starts_entry(key[s], s ? key[s - 1] : prev);
        c |= token_bit(key[s]);
        // & evaluates both sides: with && the compiler branched on each class test at IT 2,
        // which took 116 VGPRs (8 waves a SIMD) where IT 1 takes 64
        n1 += start & (cls(c) == 1);
        n3 += start & (cls(c) == 3);
        n2 += start & (cls(c) == 2);
        c = start ? 0 : c;
    }
    constexpr uint64_t kField = (1 << 21) - 1; // the counts at bits 0, 21 and 42
    uint64_t end, all;
    scan_t().inclusive_scan(n1 | uint64_t(n3) << 21 | uint64_t(n2) << 42, end, all, storage);
    const int A = all & kField, S = all >> 21 & kField, B = all >> 42;
    const int na = A + S, nb = S + B, ulen = na + B, b0 = A / 64, sh = A - 64 * b0;
    // the slots past the thread's entries of each class in the union; the scan's barriers have
    // ended every read of the sort's buffers, so the union is staged from lds[0], and keys that
    // place nothing store to the thread's slot at the end of LDS, past it
    int q1 = end & kField, q3 = (end >> 21 & kField) + A, q2 = (end >> 42) + na;
    unsigned int* const su    = lds[0];
    unsigned int* const spare = lds[0] + 2 * (N + N / 16) - BlockSize + tid;
#pragma unroll
    for(int s = KPT - 1; s >= 0; --s)
    {
        const bool start = starts_entry(key[s], s ? key[s - 1] : prev);
        carry |= token_bit(key[s]);
        const unsigned int m = start ? carry : 0;
        const int k          = m ? cls(m) : 0;
        q1 -= k == 1;
        q3 -= k == 3;
        q2 -= k == 2;
        *(k ? su + (k == 1 ? q1 : k == 3 ? q3 : q2) : spare) = key[s] >> kTokBits | m << kRowBits;
        carry = start ? 0 : carry;
    }
    __syncthreads();
    // dst[j .. j + 3]: f(src[i]) for i in [lo, hi), else pad
    auto out4 =
        [](int* dst, const unsigned int* src, int j, int lo, int hi, auto f, unsigned int pad) {
            const uint4 v = j < hi && j + 3 >= lo ? *reinterpret_cast<const uint4*>(src + j)
                                                  : make_uint4(0, 0, 0, 0);
            auto e        = [&](unsigned int x, int i) { return i >= lo && i < hi ? f(x) : pad; };
            *reinterpret_cast<uint4*>(dst + j) =
                make_uint4(e(v.x, j), e(v.y, j + 1), e(v.z, j + 2), e(v.w, j + 3));
        };
    // a staged union entry's row, and kernel 1's entries of it in a's and b's lists
    auto row  = [](unsigned int x) { return x & kRowMask; };
    auto in_a = [](unsigned int x) { return x & (kRowMask | ((1u << IT) - 1) << kRowBits); };
    auto in_b = [](unsigned int x) { return (x & kRowMask) | (x >> IT & ~kRowMask); };
    const int L1          = list_stride + 64;
    int* const up         = uni + static_cast<int64_t>(item) * union_stride;
    int* const la         = rows1 + static_cast<int64_t>(2 * item) * L1;
    const unsigned int fa = row(S ? su[A] : A ? su[0] : 0), fb = row(nb ? su[A] : 0);
    for(int j = 4 * tid; j < union_stride; j += 4 * BlockSize)
        out4(up, su, j, 0, ulen, row, kNone);
    for(int j = 4 * tid; j < L1; j += 4 * BlockSize)
    {
        out4(la, su, j, 0, na, in_a, fa);
        out4(la + L1, su + 64 * b0, j, sh, sh + nb, in_b, fb);
    }
    if(tid)
        return;
    const int blen = nb ? sh + nb : 0;
    lens1[2 * item]     = max((na + 63) & ~63, 64);
    lens1[2 * item + 1] = max((blen + 63) & ~63, 64);
    meta[item]          = make_int4((na + 63) / 64, 0, b0, (blen + 63) / 64);
}

// Inclusive sum over the lanes of a wave32: DPP row_shr 1, 2, 4, 8 within each row of 16 lanes (a
// lane whose source is outside its row adds old = 0), then the low row's sum into the high row
__device__ __forceinline__ int wave_sum_incl(int x, int lane)
{
    x += __builtin_amdgcn_update_dpp(0, x, 0x111, 0xF, 0xF, false);
    x += __builtin_amdgcn_update_dpp(0, x, 0x112, 0xF, 0xF, false);
    x += __builtin_amdgcn_update_dpp(0, x, 0x114, 0xF, 0xF, false);
    x += __builtin_amdgcn_update_dpp(0, x, 0x118, 0xF, 0xF, false);
    return x + (lane >= 16 ? __builtin_amdgcn_readlane(x, 15) : 0);
}

// Pairs of OPUS's union lists (items 2p and 2p + 1: their distinct rows in order with their
// tokens' bits, then the repeated slots with one bit each, -1 past ulen) in the same layout: a
// distinct row of both lists is a shared entry, every other entry (the repeats too) its list's own,
// each class in list order; the pads are the list's first row (b: else a's). One workgroup a pair,
// E slots of each list a thread, loaded once: the lists' distinct rows go to two LDS bitmaps over
// the KV rows, a lookup in the other list's map classes each entry, one block scan of the class
// counts places the entries in LDS and 16-byte stores write the outputs from there. A shared row's
// b bits come from b's own entry of it: the shared rows are in row order in both lists, so b's k-th
// is the union's entry A + k. Waves a SIMD: 2 workgroups of 1024 or 768 threads, 4 of 512 (1 at
// E 16: its LDS). The lists' rows are ld >= lp slots apart.
template <int BlockSize, int E>
__global__ __launch_bounds__(BlockSize)
    __attribute__((amdgpu_waves_per_eu(E == 16 ? 8 : BlockSize == 768 ? 12 : 16))) void
    union_pairs_kernel(const int* __restrict__ uidx,
                       const uint8_t* __restrict__ umask,
                       const int* __restrict__ ulen,
                       int n_items,
                       int lp,
                       int ld,
                       int num_kv,
                       int union_stride,
                       int* __restrict__ rows1,
                       int* __restrict__ lens1,
                       int* __restrict__ uni,
                       int4* __restrict__ meta)
{
    constexpr int N = E * BlockSize, NW = BlockSize / 32, MW = (kUnionKvMax / 32 + 3) & ~3;
    using mask_t = std::conditional_t<E == 4, unsigned, std::conditional_t<E == 8, uint2, uint4>>;
    static_assert(E == 4 || E == 8 || E == 16); // mask_t: a thread's E bits bytes
    // bit r % 32 of word r / 32: r is a distinct row of a (amap), of b with bits (bmap)
    __shared__ alignas(16) unsigned amap[MW], bmap[MW];
    // the union's entries from 0 (a's list's, then b's own) and b's list's slots [sh, sh + nb) from
    // 2N; then a slot a lane for the stores of no entry
    __shared__ alignas(16) unsigned stage[3 * N + 64 + 32];
    __shared__ int brk[2][NW];  // each wave's first slot whose row is not above the previous one
    __shared__ int wsum[2][NW]; // each wave's counts of a's and b's slots: own | shared << 16
    const int p = blockIdx.x, tid = threadIdx.x, lane = tid % 32, w = tid / 32, i0 = E * tid;
    if(2 * p + 1 >= n_items || num_kv < 1 || num_kv > kUnionKvMax || lp > N || lp % 64 || ld < lp)
        return; // launch guards: a bad launch exits
    const int* const ul[2]     = {uidx + static_cast<int64_t>(2 * p) * ld,
                                  uidx + static_cast<int64_t>(2 * p + 1) * ld};
    const uint8_t* const ml[2] = {umask + static_cast<int64_t>(2 * p) * ld,
                                  umask + static_cast<int64_t>(2 * p + 1) * ld};
    const int len[2] = {min(max(ulen[2 * p], 0), lp), min(max(ulen[2 * p + 1], 0), lp)};
    const int f0 = ul[0][0], f1 = ul[1][0]; // the lists' first rows: the pads
    // slots i0 .. i0 + E - 1 of list l (1: b), both lists' loads in flight at once; a thread past a
    // list reads its first slots (one cached line a wave), so that no load waits behind a branch
    int r[2][E], prev[2];
    mask_t m[2];
#pragma unroll
    for(int l = 0; l < 2; ++l)
    {
        const int s = i0 < len[l] ? i0 : 0;
#pragma unroll
        for(int q = 0; q < E / 4; ++q)
        {
            const int4 v    = *reinterpret_cast<const int4*>(ul[l] + s + 4 * q);
            r[l][4 * q]     = v.x;
            r[l][4 * q + 1] = v.y;
            r[l][4 * q + 2] = v.z;
            r[l][4 * q + 3] = v.w;
        }
        m[l]    = *reinterpret_cast<const mask_t*>(ml[l] + s);
        prev[l] = ul[l][max(s - 1, 0)];
    }
    // the maps cleared while the loads fly
    const int words = ((num_kv + 31) / 32 + 3) & ~3; // the maps' words, whole quads
    for(int i = 4 * tid; i < words; i += 4 * BlockSize)
    {
        *reinterpret_cast<uint4*>(amap + i) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(bmap + i) = make_uint4(0, 0, 0, 0);
    }
    // the slots as row | bits << 24, kNone past the list or for a row outside the pool; the
    // distinct rows end at the first slot whose row is not above the last
    unsigned x[2][E];
#pragma unroll
    for(int l = 0; l < 2; ++l)
    {
        int first = len[l];
#pragma unroll
        for(int k = E - 1; k >= 0; --k)
            first = ((i0 + k >= 1) & (i0 + k < len[l]) & (r[l][k] <= (k ? r[l][k - 1] : prev[l])))
                        ? i0 + k
                        : first;
        const uint64_t has = __ballot(first < len[l]);
        if(lane == 0)
            brk[l][w] = has ? __builtin_amdgcn_readlane(first, __builtin_ctzll(has)) : len[l];
        const unsigned* const mw = reinterpret_cast<const unsigned*>(&m[l]);
#pragma unroll
        for(int k = 0; k < E; ++k)
        {
            const unsigned row = static_cast<unsigned>(r[l][k]);
            x[l][k] = ((i0 + k < len[l]) & (row < static_cast<unsigned>(num_kv)))
                          ? row | (mw[k / 4] >> 8 * (k % 4) & 0xFF) << kRowBits
                          : kNone;
        }
    }
    __syncthreads();
    // a list's distinct rows end at its first wave's break (lane u: wave u's)
    const int bk[2] = {brk[0][lane % NW], brk[1][lane % NW]};
    int d[2];
#pragma unroll
    for(int l = 0; l < 2; ++l)
    {
        const uint64_t has = __ballot(lane < NW && bk[l] < len[l]);
        d[l] = has ? __builtin_amdgcn_readlane(bk[l], __builtin_ctzll(has)) : len[l];
    }
    const int da = d[0], db = d[1];
#pragma unroll
    for(int k = 0; k < E; ++k)
    {
        const unsigned va = x[0][k], vb = x[1][k];
        if((i0 + k < da) & (va != kNone))
            atomicOr(&amap[(va & kRowMask) >> 5], 1u << (va & 31));
        if((i0 + k < db) & (vb != kNone) & (vb >> kRowBits != 0))
            atomicOr(&bmap[(vb & kRowMask) >> 5], 1u << (vb & 31));
    }
    __syncthreads();
    // slot k of list l, bits 2k, 2k + 1 of cls[l]: 1 its own, 2 shared (b's: with bits), 0 none or
    // b's shared without bits; c[l]: the thread's own | shared << 16. Every slot looks its row up
    // (kNone: row 0), so that no lookup waits behind a branch.
    unsigned cls[2] = {0, 0};
    int c[2] = {0, 0};
#pragma unroll
    for(int l = 0; l < 2; ++l)
#pragma unroll
        for(int k = 0; k < E; ++k)
        {
            const unsigned v = x[l][k], r = v == kNone ? 0 : v & kRowMask, ok = v != kNone;
            const unsigned in =
                (i0 + k < (l ? db : da)) & ((l ? amap : bmap)[r >> 5] >> (r & 31)) & ok;
            const unsigned t = l ? (ok & ~in) | (in & (v >> kRowBits != 0)) << 1 : ok + in;
            cls[l] |= t << 2 * k;
            c[l] += (t & 1) + (t >> 1 << 16);
        }
    const int s0 = wave_sum_incl(c[0], lane), s1 = wave_sum_incl(c[1], lane);
    if(lane == 31)
    {
        wsum[0][w] = s0;
        wsum[1][w] = s1;
    }
    __syncthreads();
    // the waves' counts scanned over the lanes (lane u: wave u's): the totals, the earlier waves'
    const int y0 = wsum[0][lane % NW], y1 = wsum[1][lane % NW];
    const int z0 = wave_sum_incl(lane < NW ? y0 : 0, lane),
              z1 = wave_sum_incl(lane < NW ? y1 : 0, lane);
    const int t0 = __builtin_amdgcn_readlane(z0, 31), t1 = __builtin_amdgcn_readlane(z1, 31);
    const int o0 = s0 - c[0] + (w ? __builtin_amdgcn_readlane(z0, w - 1) : 0),
              o1 = s1 - c[1] + (w ? __builtin_amdgcn_readlane(z1, w - 1) : 0);
    const int A = t0 & 0xFFFF, S = t0 >> 16, B = t1 & 0xFFFF, na = A + S, nb = S + B, b0 = A / 64,
              sh = A - 64 * b0, L1 = lp + 64;
    // each class after the earlier threads': a's own from 0, the shared from A, b's own from na (in
    // the union and in b's list, which holds union entry q at sb[q])
    unsigned* const sb    = stage + 2 * N - 64 * b0;
    unsigned* const spare = stage + 3 * N + 64 + lane;
    int q1 = o0 & 0xFFFF, q3 = A + (o0 >> 16), q2 = na + (o1 & 0xFFFF), q4 = A + (o1 >> 16);
#pragma unroll
    for(int k = 0; k < E; ++k)
    {
        const unsigned ka = cls[0] >> 2 * k & 3, kb = cls[1] >> 2 * k & 3;
        *(ka == 1 ? stage + q1 : ka == 2 ? stage + q3 : spare) = x[0][k];
        *(kb == 1 ? stage + q2 : spare)                        = x[1][k];
        *(kb == 1 ? sb + q2 : kb == 2 ? sb + q4 : spare)       = x[1][k];
        q1 += ka == 1;
        q3 += ka == 2;
        q2 += kb == 1;
        q4 += kb == 2;
    }
    __syncthreads();
    // the outputs, quad j (entries 4j .. 4j + 3) at a time from LDS: the union (rows, -1 past
    // na + B), kernel 1's list a (its first row past na) and b (its first row out of [sh, sh + nb))
    const uint4* const qu = reinterpret_cast<const uint4*>(stage);
    const uint4* const qb = reinterpret_cast<const uint4*>(stage + 2 * N);
    auto e = [](unsigned y, int i, int lo, int hi, int pad) {
        return i >= lo && i < hi ? static_cast<int>(y) : pad;
    };
    int4* const up = reinterpret_cast<int4*>(uni + static_cast<int64_t>(p) * union_stride);
    for(int j = tid; j < union_stride / 4; j += BlockSize)
    {
        const uint4 v = qu[min(j, N / 2 - 1)];
        const int i   = 4 * j, n = na + B;
        up[j]         = make_int4(e(v.x & kRowMask, i, 0, n, -1),
                          e(v.y & kRowMask, i + 1, 0, n, -1),
                          e(v.z & kRowMask, i + 2, 0, n, -1),
                          e(v.w & kRowMask, i + 3, 0, n, -1));
    }
    int4* const pa = reinterpret_cast<int4*>(rows1 + static_cast<int64_t>(2 * p) * L1);
    const int fa = len[0] ? f0 : len[1] ? f1 : 0, fb = len[1] ? f1 : fa;
    for(int j = tid; j < L1 / 4; j += BlockSize)
    {
        const uint4 va = qu[j], vb = qb[j];
        const int i    = 4 * j;
        pa[j]          = make_int4(e(va.x, i, 0, na, fa),
                          e(va.y, i + 1, 0, na, fa),
                          e(va.z, i + 2, 0, na, fa),
                          e(va.w, i + 3, 0, na, fa));
        pa[L1 / 4 + j] = make_int4(e(vb.x, i, sh, sh + nb, fb),
                                   e(vb.y, i + 1, sh, sh + nb, fb),
                                   e(vb.z, i + 2, sh, sh + nb, fb),
                                   e(vb.w, i + 3, sh, sh + nb, fb));
    }
    if(tid)
        return;
    const int blen = nb ? sh + nb : 0;
    lens1[2 * p]     = max((na + 63) & ~63, 64);
    lens1[2 * p + 1] = max((blen + 63) & ~63, 64);
    meta[p]          = make_int4((na + 63) / 64, 0, b0, (blen + 63) / 64);
}

} // namespace

int sparse_mla_bwd_pair_prepass(int64_t topk,
                                int num_tokens,
                                int topk_k,
                                int topk_stride,
                                int num_kv,
                                int item_tokens,
                                int64_t rows1,
                                int64_t lens1,
                                int64_t uni,
                                int64_t meta,
                                int list_stride,
                                int union_stride,
                                int64_t stream)
{
    const int G = 2 * item_tokens;
    if((item_tokens != 1 && item_tokens != 2) || num_tokens < G || num_tokens % G || topk_k < 1 ||
       topk_k > kMaxTopk || topk_stride < topk_k || topk_stride > INT32_MAX / 8 ||
       num_kv < 1 || num_kv > (1 << kRowBits) ||
       list_stride != (item_tokens * topk_k + 31) / 32 * 32 || union_stride < 2 * list_stride ||
       union_stride % 4 || (rows1 | uni) % 16)
        return SPARSE_MLA_BWD_ERR_ARGS;
    const uint64_t div_k = 0xFFFFFFFFull / topk_k + 1; // p / topk_k = p * div_k >> 32 for p < 2^14
    const bool fast      = topk % 16 == 0 && topk_k % 128 == 0 && topk_stride % 4 == 0;
    auto run             = [&](auto kernel, int block_size) {
        hipLaunchKernelGGL(kernel,
                           dim3(num_tokens / G),
                           dim3(block_size),
                           0,
                           reinterpret_cast<hipStream_t>(static_cast<intptr_t>(stream)),
                           reinterpret_cast<const int*>(topk),
                           topk_stride,
                           num_tokens,
                           topk_k,
                           div_k,
                           num_kv,
                           list_stride,
                           union_stride,
                           reinterpret_cast<int*>(rows1),
                           reinterpret_cast<int*>(lens1),
                           reinterpret_cast<int*>(uni),
                           reinterpret_cast<int4*>(meta));
    };
    auto pick = [&](auto it) {
        constexpr int IT = decltype(it)::value;
        auto with = [&](auto m) {
            constexpr int M = decltype(m)::value;
            if(fast)
                run(pair_prepass_kernel<M, 16, true, IT>, (1 << M) / 16);
            else
                run(pair_prepass_kernel<M, 16, false, IT>, (1 << M) / 16);
        };
        const int n_keys = G * topk_k; // at most 2 IT kMaxTopk: M up to 12 + log2(IT)
        if(n_keys <= 512)
            with(std::integral_constant<int, 9>{});
        else if(n_keys <= 1024)
            with(std::integral_constant<int, 10>{});
        else if(n_keys <= 2048)
            with(std::integral_constant<int, 11>{});
        else if constexpr(IT == 1)
            with(std::integral_constant<int, 12>{});
        else if(n_keys <= 4096)
            with(std::integral_constant<int, 12>{});
        else
            with(std::integral_constant<int, 13>{});
    };
    if(item_tokens == 1)
        pick(std::integral_constant<int, 1>{});
    else
        pick(std::integral_constant<int, 2>{});
    return static_cast<int>(hipGetLastError());
}

int sparse_mla_bwd_union_pairs(int64_t uidx,
                               int64_t umask,
                               int64_t ulen,
                               int n_items,
                               int lp,
                               int ld,
                               int num_kv,
                               int64_t rows1,
                               int64_t lens1,
                               int64_t uni,
                               int64_t meta,
                               int union_stride,
                               int64_t stream)
{
    if(n_items < 2 || n_items % 2 || lp < 64 || lp % 64 || lp > 16384 || ld < lp || ld % 64 ||
       num_kv < 1 || num_kv > kUnionKvMax || union_stride < 2 * lp || union_stride % 4 ||
       (uidx | umask | rows1 | uni) % 16)
        return SPARSE_MLA_BWD_ERR_ARGS;
    auto run = [&](auto kernel, int block_size) {
        hipLaunchKernelGGL(kernel,
                           dim3(n_items / 2),
                           dim3(block_size),
                           0,
                           reinterpret_cast<hipStream_t>(static_cast<intptr_t>(stream)),
                           reinterpret_cast<const int*>(uidx),
                           reinterpret_cast<const uint8_t*>(umask),
                           reinterpret_cast<const int*>(ulen),
                           n_items,
                           lp,
                           ld,
                           num_kv,
                           union_stride,
                           reinterpret_cast<int*>(rows1),
                           reinterpret_cast<int*>(lens1),
                           reinterpret_cast<int*>(uni),
                           reinterpret_cast<int4*>(meta));
    };
    // E slots of each list a thread; at E 8, 64 VGPRs: 4 workgroups of 512 a WGP, 2 of 768 or 1024
    if(lp <= 4096)
        run(union_pairs_kernel<512, 8>, 512);
    else if(lp <= 6144)
        run(union_pairs_kernel<768, 8>, 768);
    else if(lp <= 8192)
        run(union_pairs_kernel<1024, 8>, 1024);
    else
        run(union_pairs_kernel<1024, 16>, 1024);
    return static_cast<int>(hipGetLastError());
}
