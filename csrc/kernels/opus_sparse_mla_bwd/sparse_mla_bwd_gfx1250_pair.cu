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
        __syncthreads();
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
    unsigned int key[KPT];
#pragma unroll
    for(int i = 0; i < KPT / 4; ++i)
    {
        const int p = 4 * (i * BlockSize + tid);
        int r[4], t[4];
        if constexpr(Fast) // the 4 slots share a token, as do a wave's 128
        {
            t[0] = t[1] = t[2] = t[3] = static_cast<int>(p * div_k >> 32);
            const int4 v              = *reinterpret_cast<const int4*>(
                item_row + min(t[0], G - 1) * topk_stride + p - t[0] * topk_k);
            r[0] = v.x;
            r[1] = v.y;
            r[2] = v.z;
            r[3] = v.w;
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
        n1 += start && cls(c) == 1;
        n3 += start && cls(c) == 3;
        n2 += start && cls(c) == 2;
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

// Pairs of OPUS's union lists (items 2p and 2p + 1: their distinct rows in order with their
// tokens' bits, then the repeated slots with one bit each, -1 past ulen) in the same layout: a
// distinct row of both lists is a shared entry, every other entry (the repeats too) its list's own,
// each class in list order; the pads are the list's first row (b: else a's). One workgroup a pair:
// b's distinct rows' bits go to an LDS byte map over the KV rows and a's distinct rows to a bitmap,
// a lookup classes each entry, a block reduction counts the classes and rounds of block scans place
// them.
template <int BlockSize>
__global__ __launch_bounds__(BlockSize) void union_pairs_kernel(const int* __restrict__ uidx,
                                                                 const uint8_t* __restrict__ umask,
                                                                 const int* __restrict__ ulen,
                                                                 int n_items,
                                                                 int lp,
                                                                 int num_kv,
                                                                 int union_stride,
                                                                 int* __restrict__ rows1,
                                                                 int* __restrict__ lens1,
                                                                 int* __restrict__ uni,
                                                                 int4* __restrict__ meta)
{
    using scan_t = rocprim::block_scan<uint64_t, BlockSize>;
    // byte r % 4 of bmap word r / 4: b's bits of distinct row r; bit r % 32 of amap word r / 32:
    // r is a distinct row of a
    __shared__ unsigned bmap[kUnionKvMax / 4];
    __shared__ unsigned amap[kUnionKvMax / 32];
    __shared__ typename scan_t::storage_type storage;
    __shared__ int dist[2], cnt[3];
    const int p = blockIdx.x, tid = threadIdx.x;
    if(2 * p + 1 >= n_items || num_kv > kUnionKvMax) // launch guards: a bad launch exits
        return;
    const int* ua        = uidx + static_cast<int64_t>(2 * p) * lp;
    const int* ub        = ua + lp;
    const uint8_t* ma    = umask + static_cast<int64_t>(2 * p) * lp;
    const uint8_t* mb    = ma + lp;
    const int la         = min(max(ulen[2 * p], 0), lp), lb = min(max(ulen[2 * p + 1], 0), lp);
    const uint8_t* bbits = reinterpret_cast<const uint8_t*>(bmap);
    if(tid == 0)
    {
        dist[0] = la;
        dist[1] = lb;
        cnt[0]  = cnt[1] = cnt[2] = 0;
    }
    for(int w = tid; w < (num_kv + 3) / 4; w += BlockSize)
        bmap[w] = 0;
    for(int w = tid; w < (num_kv + 31) / 32; w += BlockSize)
        amap[w] = 0;
    __syncthreads();
    // the distinct rows end where the rows stop increasing (a repeat is of a row already listed)
    for(int i = 1 + tid; i < la; i += BlockSize)
        if(ua[i] <= ua[i - 1])
            atomicMin(&dist[0], i);
    for(int j = 1 + tid; j < lb; j += BlockSize)
        if(ub[j] <= ub[j - 1])
            atomicMin(&dist[1], j);
    __syncthreads();
    const int da = dist[0], db = dist[1];
    for(int j = tid; j < db; j += BlockSize)
        if(static_cast<unsigned>(ub[j]) < static_cast<unsigned>(num_kv))
            reinterpret_cast<uint8_t*>(bmap)[ub[j]] = mb[j];
    for(int i = tid; i < da; i += BlockSize)
        if(static_cast<unsigned>(ua[i]) < static_cast<unsigned>(num_kv))
            atomicOr(&amap[ua[i] >> 5], 1u << (ua[i] & 31));
    __syncthreads();
    // entry c of the pair (a's la, then b's lb): its class (1 a's own, 3 shared, 2 b's own, 0 none:
    // a shared row's b entry, or a row outside the pool), row and kernel 1's entries in a's / b's
    // lists
    auto entry = [&](int c, int& r, unsigned& ea, unsigned& eb) {
        if(c < la)
        {
            r = ua[c];
            if(static_cast<unsigned>(r) >= static_cast<unsigned>(num_kv))
                return 0;
            const unsigned m = c < da ? bbits[r] : 0;
            ea               = static_cast<unsigned>(r) | static_cast<unsigned>(ma[c]) << kRowBits;
            eb               = static_cast<unsigned>(r) | m << kRowBits;
            return m ? 3 : 1;
        }
        const int j = c - la;
        r           = ub[j];
        if(static_cast<unsigned>(r) >= static_cast<unsigned>(num_kv) ||
           (j < db && amap[r >> 5] >> (r & 31) & 1))
            return 0;
        eb = static_cast<unsigned>(r) | static_cast<unsigned>(mb[j]) << kRowBits;
        return 2;
    };
    int n1 = 0, n3 = 0, n2 = 0;
    for(int c = tid; c < la + lb; c += BlockSize)
    {
        int r;
        unsigned ea, eb;
        const int k = entry(c, r, ea, eb);
        n1 += k == 1;
        n3 += k == 3;
        n2 += k == 2;
    }
    atomicAdd(&cnt[0], n1);
    atomicAdd(&cnt[1], n3);
    atomicAdd(&cnt[2], n2);
    __syncthreads();
    const int A = cnt[0], S = cnt[1], B = cnt[2], na = A + S, nb = S + B, b0 = A / 64,
              sh = A - 64 * b0, L1 = lp + 64;
    int* const up = uni + static_cast<int64_t>(p) * union_stride;
    int* const pa = rows1 + static_cast<int64_t>(2 * p) * L1;
    int* const pb = pa + L1;
    // rounds of BlockSize entries: each class's slots follow the previous rounds'
    constexpr uint64_t kField = (1 << 21) - 1; // the counts at bits 0, 21 and 42
    int o1 = 0, o3 = A, o2 = na;
    for(int c0 = 0; c0 < la + lb; c0 += BlockSize)
    {
        int r = 0;
        unsigned ea = 0, eb = 0;
        const int k = c0 + tid < la + lb ? entry(c0 + tid, r, ea, eb) : 0;
        uint64_t end, all;
        scan_t().inclusive_scan(uint64_t(k == 1) | uint64_t(k == 3) << 21 | uint64_t(k == 2) << 42,
                                end,
                                all,
                                storage);
        if(k)
        {
            const int q = k == 1   ? o1 + static_cast<int>(end & kField) - 1
                          : k == 3 ? o3 + static_cast<int>(end >> 21 & kField) - 1
                                   : o2 + static_cast<int>(end >> 42) - 1;
            up[q] = r;
            if(k != 2)
                pa[q] = static_cast<int>(ea);
            if(k != 1)
                pb[q - 64 * b0] = static_cast<int>(eb);
        }
        o1 += static_cast<int>(all & kField);
        o3 += static_cast<int>(all >> 21 & kField);
        o2 += static_cast<int>(all >> 42);
        __syncthreads(); // the scan's storage is reused
    }
    const int fa = la ? ua[0] : lb ? ub[0] : 0, fb = lb ? ub[0] : fa, blen = nb ? sh + nb : 0;
    for(int s = tid; s < L1; s += BlockSize)
    {
        if(s >= na)
            pa[s] = fa;
        if(s < sh || s >= sh + nb)
            pb[s] = fb;
    }
    for(int s = na + B + tid; s < union_stride; s += BlockSize)
        up[s] = -1;
    if(tid)
        return;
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
                               int num_kv,
                               int64_t rows1,
                               int64_t lens1,
                               int64_t uni,
                               int64_t meta,
                               int union_stride,
                               int64_t stream)
{
    if(n_items < 2 || n_items % 2 || lp < 64 || lp % 64 || num_kv < 1 || num_kv > kUnionKvMax ||
       union_stride < 2 * lp)
        return SPARSE_MLA_BWD_ERR_ARGS;
    hipLaunchKernelGGL(union_pairs_kernel<1024>,
                       dim3(n_items / 2),
                       dim3(1024),
                       0,
                       reinterpret_cast<hipStream_t>(static_cast<intptr_t>(stream)),
                       reinterpret_cast<const int*>(uidx),
                       reinterpret_cast<const uint8_t*>(umask),
                       reinterpret_cast<const int*>(ulen),
                       n_items,
                       lp,
                       num_kv,
                       union_stride,
                       reinterpret_cast<int*>(rows1),
                       reinterpret_cast<int*>(lens1),
                       reinterpret_cast<int*>(uni),
                       reinterpret_cast<int4*>(meta));
    return static_cast<int>(hipGetLastError());
}
