// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Row pre-pass of the sparse MLA backward: the g-token union lists its main kernel walks.
// Item i holds tokens g i .. g i + g - 1. Its list is the sorted union of their top-k rows, one
// int32 entry per (row, occurrence): row | mask << 24, mask bit t = token t of the item. Keys
// (row, t) of the valid slots are sorted by row, then t; a key joins the previous key's entry
// when it is the same row of another token, so a row a token selects twice stays two entries.
// Entries past the union up to lens[i], the entry count rounded up to 32, repeat the row of entry 0
// (row 0 for an empty item) with mask 0; at g >= 2 the list past lens[i] is left unset (the main
// kernels read no entry past it). counts[token] is the token's valid slots. With
// chunked, each chunk of 256 entries is then sorted stably by mask, masks ascending.
// The 96-or-64 choice without the host: a choose launch counts the distinct rows of every 64th item
// of two groupings and writes a mode word, which gates the list launches (and the main kernels).
// The pair pre-pass sorts pairs of tokens as items of 2 and writes both tokens' g = 1 lists, the
// split path's group layout and the choice between them, in one launch; at H = 32 and 16 another
// builds the layout of pairs of g = 2 and 4 items, as items of 4 (sorted) and 8 (from a row map),
// at H = 16 in WORD order; at H = 12 a third builds it for pairs of g = 5 items from their lists.
// A zero launch on few workgroups clears a call's dkv buffers while the list launches after it run.
// aiter/ops/sparse_mla_bwd_prepass.py has the torch references.
//
// One workgroup per item, 16 keys (row << 3 | t) per thread, N = 2^M keys padded with ~0: a
// bitonic network whose descending runs are complemented, so every exchange is a min and a max.
// Exchanges run in registers; between them an LDS relayout moves the next index bits into the
// registers. At g = 1 every valid key is an entry at its own position. Otherwise a block scan of
// the entry starts places the entries in LDS, each with the tokens of the keys that join it,
// and the list is written out whole. At g >= 2 over more than 2^11 keys and up to kMapRows rows,
// an LDS map of the item's rows builds the union instead (map_union), the sort kept for an item
// with a row a token selects twice.
#include "aiter_hip_common.h"

#include "aiter_ctypes_error.h"
#include <rocprim/block/block_scan.hpp>
#include <type_traits>

AITER_CTYPES_ERROR_DEF

namespace {

constexpr int kRowBits       = 24; // entry = row | token mask << 24
constexpr int kRowMask       = (1 << kRowBits) - 1;
constexpr int kTokBits       = 3; // key = row << 3 | token, so g <= 8
constexpr int kTokMask       = (1 << kTokBits) - 1;
constexpr int kMaxKeys       = 16384;
constexpr int kChooseKeys    = 20480; // the choose launch's third grouping: H = 12's pairs
constexpr unsigned int kNone = ~0u; // masked and padding slots, above every key
constexpr int kSample        = 64;  // the choose launch takes every 64th item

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
// A relayout keeps its barrier only when keys change waves (r0 or the target layout above 5).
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
        // keys change waves only when a layout puts a wave-id bit (tid bit >= 5, wave32) below index bit
        // r0 + R; otherwise each wave reads back only its own stores, which its in-order LDS ops order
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

constexpr int kPlus1 = 16; // Plus1: token 4's keys a thread, on threads 0-127 (2^11 keys)

// Plus1 (g = 5): merges token 4 (bkey on threads 0-127: bare rows, kNone past its nb valid ones) into the na entries
// of tokens 0-3 at A. Token 4 is sorted alone in scratch: each half of the workgroup runs the M = 11 network, the
// upper half on kNone keys, so every wave meets the same barriers. Then one merge-path pass over the na + nb keys,
// A first on equal rows: token 4's first key of a row A holds sets bit 4 of A's last entry of that row, every other
// key is a new entry with mask 1 << 4. The merged list goes to out (16-byte aligned); returns its length.
template <int BlockSize>
__device__ __forceinline__ int
merge_token4(const unsigned int* A,
             unsigned int* scratch,
             unsigned int* out,
             unsigned int (&bkey)[kPlus1],
             int nb,
             int na,
             int tid,
             typename rocprim::block_scan<int, BlockSize>::storage_type& storage)
{
    constexpr int kB = 1 << 11, kBuf = kB + kB / 16, kPer = 5 * kB / BlockSize;
    constexpr unsigned int kRow = (1u << kRowBits) - 1, kBit4 = 1u << (kRowBits + 4);
    using half_t = unsigned int (*)[kBuf];
    const int buf = bitonic_sort<11, kPlus1>(
        bkey, reinterpret_cast<half_t>(scratch + (tid < 128 ? 0 : 2 * kBuf)), tid & 127);
    unsigned int* const B = scratch + buf * kBuf;
    if(tid < 128)
#pragma unroll
        for(int s = 0; s < kPlus1; ++s)
            B[kPlus1 * tid + s] = bkey[s];
    __syncthreads();

    // thread tid takes merge positions d .. d + per - 1; the diagonal search finds A's keys among the first d
    const int n = na + nb, per = (n + BlockSize - 1) / BlockSize;
    const int d = min(tid * per, n), end = min(d + per, n);
    int lo = max(0, d - nb), hi = min(d, na);
    while(lo < hi)
    {
        const int mid = (lo + hi) / 2;
        if((A[mid] & kRow) <= B[d - 1 - mid])
            lo = mid + 1;
        else
            hi = mid;
    }
    int i = lo, j = d - lo;
    unsigned int v[kPer];
    uint64_t emit = 0; // the steps that write an entry
#pragma unroll
    for(int s = 0; s < kPer; ++s)
        if(d + s < end)
        {
            const unsigned int b = j < nb ? B[j] : kNone, a = i < na ? A[i] : 0, ar = a & kRow;
            if(i < na && (j == nb || ar <= b))
            {
                const bool last = i + 1 == na || (A[i + 1] & kRow) != ar;
                v[s]            = a | (last && b == ar ? kBit4 : 0);
                emit |= 1ull << s;
                ++i;
            }
            else
            {
                if(!((j == 0 || B[j - 1] != b) && i > 0 && (A[i - 1] & kRow) == b))
                {
                    v[s] = b | kBit4;
                    emit |= 1ull << s;
                }
                ++j;
            }
        }
    int base, total;
    rocprim::block_scan<int, BlockSize>().exclusive_scan(
        static_cast<int>(__popcll(emit)), base, 0, total, storage);
    // the scan's barrier has every thread past its merge reads, so out may overwrite A and B
#pragma unroll
    for(int s = 0; s < kPer; ++s)
        if(emit >> s & 1)
            out[base + __popcll(emit & ((1ull << s) - 1))] = v[s];
    __syncthreads();
    return total;
}

// Inclusive sum over the lanes of a wave32: DPP row_shr 1, 2, 4, 8 within each row of 16 lanes (a
// lane whose source is outside its row adds old = 0), then the low row's sum into the high row
__device__ __forceinline__ unsigned int wave_sum_incl(unsigned int x, int lane)
{
    x += __builtin_amdgcn_update_dpp(0u, x, 0x111, 0xF, 0xF, false);
    x += __builtin_amdgcn_update_dpp(0u, x, 0x112, 0xF, 0xF, false);
    x += __builtin_amdgcn_update_dpp(0u, x, 0x114, 0xF, 0xF, false);
    x += __builtin_amdgcn_update_dpp(0u, x, 0x118, 0xF, 0xF, false);
    return x + (lane >= 16 ? __builtin_amdgcn_readlane(x, 15) : 0u);
}

// One wave sorts the n <= kChunk entries at src (16-byte aligned) stably by their digit, (e >>
// shift) & (2 NJ - 1), digits ascending, into dst[0, n). Lane l takes entries 8 l .. 8 l + 7 (two
// 16-byte loads) and counts them by digit in 4-bit fields; the lanes' counts, two digits a register
// in 16-bit fields, are summed across the wave (wave_sum_incl), which gives each digit's start and
// each lane's entries of a digit before it; an entry goes to its digit's start + its digit's
// entries in the lanes before + in its lane before it. The lane loads its entries again to store
// them (8 registers fewer while the counts are scanned). Reads up to 7 entries past n (within the
// chunk's 16-byte groups); no cross-lane loads.
template <int NJ>
__device__ __forceinline__ void
sort_chunk(const unsigned int* src, unsigned int* dst, int n, int shift, int lane)
{
    constexpr unsigned int kDigit = 2 * NJ - 1;
    const int i0                  = 8 * lane;
    auto load                     = [&](unsigned int (&e)[8]) {
        if(i0 < n)
        {
            const uint4 a = *reinterpret_cast<const uint4*>(src + i0);
            const uint4 b = *reinterpret_cast<const uint4*>(src + i0 + 4);
            e[0] = a.x, e[1] = a.y, e[2] = a.z, e[3] = a.w;
            e[4] = b.x, e[5] = b.y, e[6] = b.z, e[7] = b.w;
        }
    };
    uint64_t h      = 0; // the lane's entries of each digit so far, 4 bits a digit
    unsigned int rk = 0; // entry k's rank among the lane's entries of its digit, 4 bits a k
    {
        unsigned int e[8] = {};
        load(e);
#pragma unroll
        for(int k = 0; k < 8; ++k)
        {
            const unsigned int d = e[k] >> shift & kDigit;
            rk |= static_cast<unsigned int>(h >> 4 * d & 15) << 4 * k;
            h += i0 + k < n ? 1ull << 4 * d : 0;
        }
    }
    // the place of the lane's first entry of digit d (below kChunk if it has one): bits 8 d of
    // tab[0] (d < 8) or 8 (d - 8) of tab[1]. The loop over the digit pairs is kept rolled:
    // unrolled, its scans ran side by side and held twice the registers
    uint64_t tab[2]  = {};
    unsigned int run = 0; // the entries of the digits before 2 j
#pragma unroll 1
    for(int j = 0; j < NJ; ++j)
    {
        const unsigned int c    = (h >> 8 * j & 15) | (h >> (8 * j + 4) & 15) << 16;
        const unsigned int incl = wave_sum_incl(c, lane), tot = __builtin_amdgcn_readlane(incl, 31);
        const unsigned int o = (run | (run + (tot & 0xFFFF)) << 16) + incl - c;
        const uint64_t pair  = (o & 0xFF) | (o >> 16 & 0xFF) << 8;
        if(j < 4)
            tab[0] |= pair << 16 * j;
        else
            tab[1] |= pair << 16 * (j - 4);
        run += (tot & 0xFFFF) + (tot >> 16);
    }
    unsigned int e[8] = {};
    load(e);
#pragma unroll
    for(int k = 0; k < 8; ++k)
    {
        const unsigned int d = e[k] >> shift & kDigit;
        const unsigned int t = (NJ > 4 && d >= 8 ? tab[1] >> 8 * (d - 8) : tab[0] >> 8 * d) & 0xFF;
        if(i0 + k < n)
            dst[t + (rk >> 4 * k & 15)] = e[k];
    }
}

// Sorts each chunk of kChunk entries of list[0, total) stably by token mask, masks ascending, one
// wave per chunk, between list and tmp (both 16-byte aligned). Returns the buffer that holds the
// result. At g <= 4 one pass of sort_chunk, the mask the digit. Otherwise an LSD radix sort on
// digits of 4 bits, two passes: a pass loads the chunk round by round (warpSize entries a round)
// and ballots each digit bit; an entry's rank among the round's entries of its digit comes from the
// lanes that match it on every bit, and lane d adds up digit d's entries of the rounds before. A
// scan of those counts over the lanes gives each digit's start, and every entry is stored once.
constexpr int kChunk = 256;
__device__ __forceinline__ unsigned int*
group_chunks(unsigned int* list, unsigned int* tmp, int total, int g, int tid)
{
    constexpr int R = kChunk / 32; // rounds of a wave32
    const int lane = tid % 32, step = blockDim.x / 32 * kChunk;
    if(g <= 4)
    {
        for(int base = tid / 32 * kChunk; base < total; base += step)
        {
            const int n = min(total - base, kChunk);
            if(g <= 2)
                sort_chunk<2>(list + base, tmp + base, n, kRowBits, lane);
            else if(g == 3)
                sort_chunk<4>(list + base, tmp + base, n, kRowBits, lane);
            else
                sort_chunk<8>(list + base, tmp + base, n, kRowBits, lane);
        }
        __syncthreads();
        return tmp;
    }
    for(int shift = 0; shift < g; shift += 4)
    {
        const int bits = min(g - shift, 4), digit = (1 << bits) - 1;
        for(int base = tid / 32 * kChunk; base < total; base += step)
        {
            // round r holds entries base + 32 r + lane, so the sort keeps their order
            unsigned int e[R];
#pragma unroll
            for(int r = 0; r < R; ++r)
                e[r] = base + 32 * r + lane < total ? list[base + 32 * r + lane] : 0;
            // pre: the entries of the lane's digit before it; count, lane d: digit d's so far
            int pre[R], count = 0;
#pragma unroll
            for(int r = 0; r < R; ++r)
            {
                const bool v      = base + 32 * r + lane < total;
                const int d       = e[r] >> kRowBits >> shift & digit;
                unsigned int same = __builtin_amdgcn_ballot_w32(v), mine = same; // of d, of lane
                for(int b = 0; b < bits; ++b)
                {
                    const unsigned int one = __builtin_amdgcn_ballot_w32(v && (d >> b & 1));
                    same &= d >> b & 1 ? one : ~one;
                    mine &= lane >> b & 1 ? one : ~one;
                }
                pre[r] = __shfl(count, d) + __builtin_amdgcn_mbcnt_lo(same, 0);
                count += __popc(mine);
            }
            // lanes 0 .. digit: each digit's start, a scan over their counts
            int start = count;
            for(int o = 1; o <= digit; o <<= 1)
            {
                const int x = __shfl_up(start, o);
                start += lane >= o ? x : 0;
            }
            start -= count;
#pragma unroll
            for(int r = 0; r < R; ++r)
            {
                const int at = __shfl(start, e[r] >> kRowBits >> shift & digit) + pre[r];
                if(base + 32 * r + lane < total)
                    tmp[base + at] = e[r];
            }
        }
        __syncthreads();
        unsigned int* const done = tmp;
        tmp                      = list;
        list                     = done;
    }
    return list;
}

// Gate: item i of a launch is built only if *mode == run_if or i >= always_from (mode null: all).
struct Gate
{
    const int* mode;
    int run_if;
    int always_from;
};

// Pair outputs (pair_layout) and the choice: acc [6], zeroed, gets the pairs' union tiles, the
// lists' tiles, the pairs and the mode word (wa * union tiles < wb * list tiles + bias); acc[4..5]
// is the blocks' counter. rec: kernel 1's P and dS records, or null.
struct PairOut
{
    uint4* rec[2];
    int* rows1;
    int* lens1;
    int* uni;
    int4* meta;
    int union_stride;
    int* acc;
    float wa, wb, bias;
};

// Keys per thread for 2^M keys: 32 (which needs M >= 10) runs fewer relayouts, 16 keeps twice the
// waves resident. On gfx1250, 32 was 5-14% faster at M = 13 and 14, on par at M = 12 and, for the
// single path's bare rows, 7-10% faster at M = 11.
constexpr int keys_per_thread(int M, bool single)
{ return M >= 12 || (single && M == 11) ? 32 : 16; }

// Entries base .. base + 3 (base % 4 == 0) of a row of list_stride entries. Fast rows are
// 16-byte aligned with list_stride % 4 == 0, so the 4 entries are all in the row or all past it.
template <bool Fast>
__device__ __forceinline__ void
store4(int* out, int base, const unsigned int (&e)[4], int list_stride)
{
    if constexpr(Fast)
    {
        if(base < list_stride)
            *reinterpret_cast<uint4*>(out + base) = make_uint4(e[0], e[1], e[2], e[3]);
    }
    else
    {
#pragma unroll
        for(int j = 0; j < 4; ++j)
            if(base + j < list_stride)
                out[base + j] = static_cast<int>(e[j]);
    }
}

// WORD in a pair's group layout (chunked): the entries of each class, a's own, the shared and b's
// own, in chunks of kChunk from the class's first, each chunk sorted stably by the token mask of
// the item whose list it starts in (a's IT bits in a's own and the shared entries, b's in b's own),
// masks ascending: sort_chunk, one wave a chunk, from su, where the classes are staged from 16-byte
// boundaries (a's own from 0, the shared from A4, b's own from A4 + S4, each rounded up to 4), to
// tmp, where they follow each other.
template <int IT>
__device__ __forceinline__ void
pair_chunks(const unsigned int* su, unsigned int* tmp, int A, int S, int B, int tid)
{
    const int A4 = (A + 3) & ~3, S4 = (S + 3) & ~3;
    const int ca = (A + kChunk - 1) / kChunk, cs = ca + (S + kChunk - 1) / kChunk;
    const int n = cs + (B + kChunk - 1) / kChunk;
    for(int c = tid / 32; c < n; c += blockDim.x / 32)
    {
        const int k    = c < ca ? c : c < cs ? c - ca : c - cs; // the chunk's place in its class
        const int from = c < ca ? 0 : c < cs ? A4 : A4 + S4, to = c < ca ? 0 : c < cs ? A : A + S;
        const int len = c < ca ? A : c < cs ? S : B;
        sort_chunk<(1 << IT) / 2>(su + from + kChunk * k,
                                  tmp + to + kChunk * k,
                                  min(len - kChunk * k, kChunk),
                                  kRowBits + (c < cs ? 0 : IT),
                                  tid % 32);
    }
    __syncthreads();
}

// A pair item's outputs from its union staged by class in LDS (A entries of a's own, S shared and B
// of b's own, rows ascending within each): items a and b of IT tokens each, a's the first IT mask
// bits of an entry and b's the next (IT = 1: masks 1 a only, 2 b only, 3 both). The split's group
// layout of the pair: the union rows of a's own entries, the shared ones and b's own, -1 past them;
// kernel 1's lists of list_stride + 64 slots, a's the union's first A + S entries, b's its entries
// from block b0 = A / 64 with the slots before them masked, each row | the item's mask bits << 24
// and the rest the pair's first shared row (else the list's entry 0 row) with mask 0; the lists'
// lengths and meta. At IT = 1 also the two tokens' g = 1 lists as the row pre-pass builds them (a
// token's entries are those with its bit, staged at stage and stage + L, the union from stage +
// 2 L), and the choice, which the last block makes. With chunked (IT >= 2) the union is in WORD
// order (pair_chunks, its classes staged from 16-byte boundaries, through tmp). 16-byte stores
// write the outputs.
template <int BlockSize, int IT>
__device__ __forceinline__ void pair_out(const unsigned int* stage,
                                         unsigned int* tmp,
                                         int chunked,
                                         int A,
                                         int S,
                                         int B,
                                         const int* valid,
                                         int item,
                                         int tid,
                                         int* rows,
                                         int list_stride,
                                         int* lens,
                                         int* counts,
                                         const PairOut& po)
{
    const int na = A + S, nb = S + B, ulen = na + B;
    const int L = list_stride, b0 = A / 64, sh = A - 64 * b0;
    const unsigned int* su = stage + (IT == 1 ? 2 * L : 0);
    if constexpr(IT > 1)
        if(chunked)
        {
            pair_chunks<IT>(su, tmp, A, S, B, tid);
            su = tmp;
        }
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
    auto row  = [](unsigned int x) { return IT == 1 ? x : x & kRowMask; };
    auto in_a = [](unsigned int x) {
        return IT == 1 ? x | 1u << kRowBits : x & (kRowMask | ((1u << IT) - 1) << kRowBits);
    };
    auto in_b = [](unsigned int x) {
        return IT == 1 ? x | 1u << kRowBits : (x & kRowMask) | (x >> IT & ~kRowMask);
    };
    const int L1          = L + 64;
    int* const up         = po.uni + static_cast<int64_t>(item) * po.union_stride;
    int* const la         = po.rows1 + static_cast<int64_t>(2 * item) * L1;
    const unsigned int fa = row(S ? su[A] : A ? su[0] : 0), fb = row(nb ? su[A] : 0);
    if constexpr(IT == 1)
    {
        const unsigned int *const sa = stage, *const sb = stage + L;
        int* const ga         = rows + static_cast<int64_t>(2 * item) * L;
        const unsigned int pa = na ? sa[0] & kRowMask : 0, pb = nb ? sb[0] & kRowMask : 0;
        auto same = [](unsigned int x) { return x; };
        for(int j = 4 * tid; j < L; j += 4 * BlockSize)
        {
            out4(ga, sa, j, 0, na, same, pa);
            out4(ga + L, sb, j, 0, nb, same, pb);
        }
    }
    for(int j = 4 * tid; j < po.union_stride; j += 4 * BlockSize)
        out4(up, su, j, 0, ulen, row, ~0u);
    for(int j = 4 * tid; j < L1; j += 4 * BlockSize)
    {
        out4(la, su, j, 0, na, in_a, fa);
        out4(la + L1, su + 64 * b0, j, sh, sh + nb, in_b, fb);
    }
    // kernel 2 reads the records in blocks of 64 slots, kernel 1 writes them in tiles of 32: the
    // tile past a list's last gets zeros where it would leave the last block half written
    const int blen = nb ? sh + nb : 0;
    for(int t = 0; po.rec[0] && t < 2; ++t)
    {
        const int tile = ((t ? blen : na) + 31) / 32;
        if(tile % 2)
            for(int j = tid; j < 512; j += BlockSize)
                po.rec[j / 256][(2 * item + t) * 8 * static_cast<int64_t>(L1) + 256 * tile +
                                j % 256] = make_uint4(0, 0, 0, 0);
    }
    if(tid)
        return;
    po.lens1[2 * item]     = na;
    po.lens1[2 * item + 1] = blen;
    po.meta[item]          = make_int4((na + 63) / 64, 0, b0, (blen + 63) / 64);
    if constexpr(IT == 1)
    {
        lens[2 * item]       = (na + 31) & ~31;
        lens[2 * item + 1]   = (nb + 31) & ~31;
        counts[2 * item]     = valid[0];
        counts[2 * item + 1] = valid[1];
        // the choice over every pair: bits 0-19 count blocks, 20-41 and 42-63 add the tiles
        const uint64_t add = 1 | static_cast<uint64_t>((ulen + 31) >> 5) << 20 |
                             static_cast<uint64_t>(((na + 31) >> 5) + ((nb + 31) >> 5)) << 42;
        const uint64_t sum =
            atomicAdd(reinterpret_cast<unsigned long long*>(po.acc + 4), add) + add;
        if((sum & 0xFFFFF) == gridDim.x)
        {
            const int ut = sum >> 20 & 0x3FFFFF, lt = sum >> 42;
            po.acc[0] = ut;
            po.acc[1] = lt;
            po.acc[2] = gridDim.x;
            po.acc[3] = __fmul_rn(po.wa, __int2float_rn(ut)) <
                        __fadd_rn(__fmul_rn(po.wb, __int2float_rn(lt)), po.bias);
        }
    }
}

// A pair item's outputs (pair_out) from its sorted keys: a block scan of the threads' entries by
// class places each in LDS, both of whose buffers are free once the scan has run: the g = 1 lists
// at [0, L) and [L, 2 L) and the union rows from 2 L (IT >= 2: the union entries from 0, for WORD
// each class from a 16-byte boundary, WORD's buffer from N + N / 16).
template <int KPT, int BlockSize, int IT>
__device__ __forceinline__ void pair_layout(const unsigned int (&key)[KPT],
                                            unsigned int prev,
                                            unsigned int carry,
                                            unsigned int* stage,
                                            const int* valid,
                                            int item,
                                            int tid,
                                            int* rows,
                                            int list_stride,
                                            int* lens,
                                            int* counts,
                                            int chunked,
                                            const PairOut& po)
{
    using scan_t = rocprim::block_scan<uint64_t, BlockSize>;
    __shared__ typename scan_t::storage_type storage;
    // an entry's class: 1 a's own, 3 shared, 2 b's own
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
    const int A = all & kField, S = all >> 21 & kField, B = all >> 42, L = list_stride;
    // the slots past the thread's entries: of the union's classes (from 16-byte boundaries for
    // WORD) and of a's and b's lists
    const int A4 = IT > 1 && chunked ? (A + 3) & ~3 : A, S4 = IT > 1 && chunked ? (S + 3) & ~3 : S;
    int q1 = end & kField, q3 = end >> 21 & kField, q2 = end >> 42;
    int qa = q1 + q3, qb = q3 + q2;
    q3 += A4;
    q2 += A4 + S4;
    unsigned int *const sa = stage, *const sb = stage + L,
                        *const su = stage + (IT == 1 ? 2 * L : 0);
    // keys that place nothing store to the thread's slot at the end of LDS, past every list
    constexpr int N           = KPT * BlockSize;
    unsigned int* const spare = stage + 2 * (N + N / 16) - BlockSize + tid;
#pragma unroll
    for(int s = KPT - 1; s >= 0; --s)
    {
        const bool start = starts_entry(key[s], s ? key[s - 1] : prev);
        carry |= token_bit(key[s]);
        const unsigned int m = start ? carry : 0, row = key[s] >> kTokBits, k = m ? cls(m) : 0;
        q1 -= k == 1;
        q3 -= k == 3;
        q2 -= k == 2;
        *(k ? su + (k == 1 ? q1 : k == 3 ? q3 : q2) : spare) = IT == 1 ? row : row | m << kRowBits;
        if constexpr(IT == 1)
        {
            const unsigned int v = row | 1u << kRowBits;
            qa -= m & 1;
            qb -= m >> 1;
            *(m & 1 ? sa + qa : spare) = v;
            *(m & 2 ? sb + qb : spare) = v;
        }
        carry = start ? 0 : carry;
    }
    __syncthreads();
    pair_out<BlockSize, IT>(stage,
                            stage + N + N / 16,
                            chunked,
                            A,
                            S,
                            B,
                            valid,
                            item,
                            tid,
                            rows,
                            list_stride,
                            lens,
                            counts,
                            po);
}

// The group layout of pairs of the row pre-pass's plain lists, at H = 12 (pairs of 5-token items,
// whose 10 tokens neither a key's token bits nor an entry's mask byte hold): lists a = 2p and
// b = 2p + 1 (empty past n_items), each with rows ascending and its real entries (nonzero masks)
// before its pads. a's k-th entry of a row is shared with b's k-th entry of that row if b has one;
// the others are a's or b's own. The outputs are pair_out's, kernel 1's entries keeping their own
// list's mask, but the union is written up to the end of its last 64-entry block (block 0 at
// least): all that kernel 2 reads. One workgroup a pair: both lists into LDS (a's from 0, b's from
// L + 64); the merge of their real entries (a's first on equal rows) in runs of up to KPT a thread
// (merge path); a block scan of the runs' classes; then, over the lists in LDS, a's own and shared
// entries with a's masks from 0 and b's shared and own entries with b's masks from L + 64 + sh, so
// that b's kernel 1 list and its union entries read 16 bytes at a time as a's do; the outputs in
// 16-byte stores. Masks of up to 6 bits (g <= 6).
template <int KPT, int BlockSize>
__global__ __launch_bounds__(BlockSize) void list_pair_kernel(const int* __restrict__ rows,
                                                              const int* __restrict__ lens,
                                                              int n_items,
                                                              int list_stride,
                                                              Gate gate,
                                                              PairOut po)
{
    using scan_t = rocprim::block_scan<uint64_t, BlockSize>;
    __shared__ typename scan_t::storage_type storage;
    __shared__ int real[2];
    extern __shared__ uint4 list_lds[];
    const int L = list_stride, L1 = L + 64, pair = blockIdx.x, tid = threadIdx.x;
    unsigned int* const sa = reinterpret_cast<unsigned int*>(list_lds);
    unsigned int* const sb = sa + L1;
    if(gate.mode && *gate.mode != gate.run_if)
        return;
    if(2 * pair >= n_items) // a bad launch: a pair past the lists
        return;
    const int64_t a = 2 * static_cast<int64_t>(pair);
    const int la = min(lens[a], L), lb = a + 1 < n_items ? min(lens[a + 1], L) : 0;
    if(tid < 2)
        real[tid] = tid ? lb : la;
    __syncthreads();
    // each list up to lens in whole 16-byte words (L % 4 == 0); its first pad ends its real entries
    auto load = [&](int t, unsigned int* dst, int n) {
        const int* const src = rows + (a + t) * L;
        for(int j = 4 * tid; j < n; j += 4 * BlockSize)
        {
            const uint4 v                      = *reinterpret_cast<const uint4*>(src + j);
            *reinterpret_cast<uint4*>(dst + j) = v;
            const unsigned int e[4]            = {v.x, v.y, v.z, v.w};
#pragma unroll
            for(int k = 0; k < 4; ++k)
                if(j + k < n && !(e[k] >> kRowBits))
                    atomicMin(&real[t], j + k);
        }
    };
    load(0, sa, la);
    load(1, sb, lb);
    __syncthreads();
    const int na = real[0], nb = real[1], n = na + nb;
    auto row = [](unsigned int e) { return e & kRowMask; };
    // the thread's run of the merge, [d0, d1): its first entry is a's i-th or b's j-th (i + j = d0)
    const int kpt = (n + BlockSize - 1) / BlockSize, d0 = min(tid * kpt, n), d1 = min(d0 + kpt, n);
    int i = max(0, d0 - nb), hi = min(d0, na);
    while(i < hi)
    {
        const int mid = (i + hi) / 2;
        if(row(sa[mid]) <= row(sb[d0 - mid - 1]))
            i = mid + 1;
        else
            hi = mid;
    }
    int j = d0 - i;
    // the run's entries and codes, a byte each: 1 a's own, 2 b's own, 3 | b's mask << 2 shared
    // (from a's entry), 0 a shared entry of b's or none
    unsigned int v[KPT], code[KPT / 4] = {};
    int n1 = 0, n3 = 0, n2 = 0;
#pragma unroll
    for(int k = 0; k < KPT; ++k)
    {
        if(d0 + k >= d1)
            continue;
        const bool from_a    = j >= nb || (i < na && row(sa[i]) <= row(sb[j]));
        const unsigned int e = from_a ? sa[i] : sb[j], r = row(e);
        // the entries of row r before this one in its list; from b, a's entries of r (all taken)
        int before = 0, in_a = 0;
        if(from_a)
        {
            while(before < i && row(sa[i - 1 - before]) == r)
                ++before;
            // b's entries of r start at j: its before-th one is this one's pair
            const bool shared = j + before < nb && row(sb[j + before]) == r;
            const unsigned int c =
                shared ? 3 | (static_cast<unsigned int>(sb[j + before]) >> kRowBits & 0x3F) << 2
                       : 1;
            code[k / 4] |= c << 8 * (k % 4);
            n1 += !shared;
            n3 += shared;
            ++i;
        }
        else
        {
            while(before < j && row(sb[j - 1 - before]) == r)
                ++before;
            while(in_a < i && row(sa[i - 1 - in_a]) == r)
                ++in_a;
            const bool own = before >= in_a;
            code[k / 4] |= (own ? 2u : 0u) << 8 * (k % 4);
            n2 += own;
            ++j;
        }
        v[k] = e;
    }
    constexpr uint64_t kField = (1 << 21) - 1; // the counts at bits 0, 21 and 42
    uint64_t end, all;
    scan_t().inclusive_scan(n1 | uint64_t(n3) << 21 | uint64_t(n2) << 42, end, all, storage);
    const int A = all & kField, S = all >> 21 & kField, B = all >> 42;
    int q1 = (end & kField) - n1, q3 = (end >> 21 & kField) - n3, q2 = (end >> 42) - n2;
    const int b0 = A / 64, sh = A - 64 * b0, nA = A + S, nB = S + B, ulen = nA + B;
    unsigned int* const ub = sb + sh; // b's view: its shared entries from 0, its own from S
    __syncthreads();                  // every list entry read
#pragma unroll
    for(int k = 0; k < KPT; ++k)
    {
        const unsigned int c = code[k / 4] >> 8 * (k % 4) & 0xFF;
        if(c == 1)
            sa[q1++] = v[k];
        else if(c == 2)
            ub[S + q2++] = v[k];
        else if(c)
        {
            sa[A + q3] = v[k];
            ub[q3++]   = row(v[k]) | (c >> 2) << kRowBits;
        }
    }
    __syncthreads();
    const int blen = nB ? sh + nB : 0, a_blk = (nA + 63) / 64, b_blk = (blen + 63) / 64;
    const unsigned int fa = row(S ? sa[A] : A ? sa[0] : 0), fb = row(nB ? ub[0] : 0);
    auto get4 = [](const unsigned int* p, bool use) {
        return use ? *reinterpret_cast<const uint4*>(p) : make_uint4(0, 0, 0, 0);
    };
    // the union: a's view below nA, b's own entries (from sb + x - 64 b0) up to ulen, then -1, to
    // the end of kernel 2's last block
    int* const up  = po.uni + static_cast<int64_t>(pair) * po.union_stride;
    const int uend = 64 * max(b_blk ? b0 + b_blk : a_blk, 1);
    for(int x = 4 * tid; x < uend; x += 4 * BlockSize)
    {
        const uint4 u = get4(sa + x, x < nA), w = get4(sb + x - 64 * b0, x + 3 >= nA && x < ulen);
        auto e = [&](unsigned int p, unsigned int q, int y) {
            return y < nA ? row(p) : y < ulen ? row(q) : ~0u;
        };
        *reinterpret_cast<uint4*>(up + x) =
            make_uint4(e(u.x, w.x, x), e(u.y, w.y, x + 1), e(u.z, w.z, x + 2), e(u.w, w.w, x + 3));
    }
    // kernel 1's lists: a's view up to nA, b's from sh up to sh + nB, the rest pads with mask 0
    int* const out = po.rows1 + a * L1;
    for(int x = 4 * tid; x < L1; x += 4 * BlockSize)
    {
        const uint4 u = get4(sa + x, x < nA), w = get4(sb + x, x + 3 >= sh && x < sh + nB);
        auto ea = [&](unsigned int p, int y) { return y < nA ? p : fa; };
        auto eb = [&](unsigned int q, int y) { return y >= sh && y < sh + nB ? q : fb; };
        *reinterpret_cast<uint4*>(out + x) =
            make_uint4(ea(u.x, x), ea(u.y, x + 1), ea(u.z, x + 2), ea(u.w, x + 3));
        *reinterpret_cast<uint4*>(out + L1 + x) =
            make_uint4(eb(w.x, x), eb(w.y, x + 1), eb(w.z, x + 2), eb(w.w, x + 3));
    }
    // the record tile past each list's last, where kernel 2 would read it half written (pair_out)
    for(int t = 0; po.rec[0] && t < 2; ++t)
    {
        const int tile = ((t ? blen : nA) + 31) / 32;
        if(tile % 2)
            for(int y = tid; y < 512; y += BlockSize)
                po.rec[y / 256][(a + t) * 8 * static_cast<int64_t>(L1) + 256 * tile + y % 256] =
                    make_uint4(0, 0, 0, 0);
    }
    if(tid)
        return;
    po.lens1[a]     = nA;
    po.lens1[a + 1] = blen;
    po.meta[pair]   = make_int4(a_blk, 0, b0, b_blk);
}

// The map path (map_union), for num_kv <= kMapRows: the union from an LDS map of the item's rows.
// Word w of the map holds rows R w .. R w + R - 1 (R = 32 / B) in fields of B >= g bits, bit t of a
// row's field set when token t selects the row. Thread i owns the W words from W i, W odd so that a
// wave's b32 reads hit 32 banks: a first pass counts their nonzero fields (entries) and set bits, a
// block scan gives each thread its first entry, and a second pass writes its entries in row order
// from there: to LDS (a chunked list, then group_chunks; a Fast plain one of at most N / 2 entries,
// then 16-byte stores) or straight to rows. A token that selects a row twice sets fewer bits than
// its valid slots: the item's keys, one a slot, are then sorted in place in LDS and joined as the
// sort path joins them. Dynamic LDS (map_lds_words): the map, later the keys, from word 0, then the
// LDS list.
constexpr int kMapRows = 73728; // GLM-5: 69,632 rows

// The map's words, whole 16-byte words
__host__ __device__ constexpr int map_words(int num_kv, int B)
{ return (num_kv * B + 127) / 128 * 4; }

__host__ __device__ constexpr int map_lds_words(int num_kv, int B, int n, bool chunked)
{
    const int map = map_words(num_kv, B);
    return chunked ? (map > n ? map : n) + n : (map + n / 2 > n ? map + n / 2 : n);
}

// The item's list from its KPT keys a thread (an OR into the cleared map each) into rows (out);
// returns its entry count. valid: the tokens' valid slots, counted.
template <int B, bool Chunked, int M, int KPT, bool Fast>
__device__ __forceinline__ int
map_union(const unsigned int (&key)[KPT],
          unsigned int* lds,
          const int* item_row,
          int topk_stride,
          int topk_k,
          uint64_t div_k,
          int g,
          int g_in,
          int num_kv,
          int* out,
          int list_stride,
          const int* valid,
          int tid,
          typename rocprim::block_scan<int, (1 << M) / KPT>::storage_type& storage)
{
    constexpr int N = 1 << M, BlockSize = N / KPT, R = 32 / B;
    constexpr unsigned int kOnes = ~0u / ((1u << B) - 1), kLo = kOnes * ((1u << (B - 1)) - 1),
                           kHi = kOnes << (B - 1), kField = (1u << B) - 1;
    using scan_t = rocprim::block_scan<int, BlockSize>;
    __shared__ unsigned int first; // entry 0's row: a plain list's pads
    const int map = map_words(num_kv, B), nw = (num_kv + R - 1) / R;
    const int W = (nw + BlockSize - 1) / BlockSize | 1, w0 = min(W * tid, nw), w1 = min(w0 + W, nw);
    unsigned int* const list = lds + (Chunked ? max(map, N) : map);
    auto nonzero = [](unsigned int x) { return ((x & kLo) + kLo | x) & kHi; }; // a field's top bit
#pragma unroll
    for(int s = 0; s < KPT; ++s)
        if(key[s] != kNone)
        {
            const unsigned int row = key[s] >> kTokBits;
            atomicOr(lds + row / R, 1u << (key[s] & kTokMask) << row % R * B);
        }
    __syncthreads();
    int n = 0, bits = 0, base, all, total; // the thread's entries and set bits
    for(int w = w0; w < w1; ++w)
    {
        const unsigned int x = lds[w];
        n += __popc(nonzero(x));
        bits += __popc(x);
    }
    scan_t().exclusive_scan(n | bits << 16, base, 0, all, storage);
    int n_valid = 0;
#pragma unroll
    for(int t = 0; t < 1 << kTokBits; ++t) // 0 past the item's tokens
        n_valid += valid[t];
    // entry e of the list into dst: rows (plain) or list
    auto put = [&](auto* dst, int e, unsigned int v) {
        dst[e] = v;
        if(e == 0)
            first = v & kRowMask;
    };
    bool staged = Chunked; // the list in LDS
    if(all >> 16 == n_valid)
    {
        total     = all & 0xFFFF;
        staged    = Chunked || (Fast && total <= N / 2);
        auto emit = [&](auto* dst, auto direct) {
            for(int w = w0, p = base & 0xFFFF; w < w1; w += 4) // 4 words read, then their entries
            {
                unsigned int x[4];
#pragma unroll
                for(int k = 0; k < 4; ++k)
                    x[k] = w + k < w1 ? lds[w + k] : 0;
#pragma unroll
                for(int k = 0; k < 4; ++k)
                    for(unsigned int nz = nonzero(x[k]); nz; nz &= nz - 1, ++p)
                    {
                        const int b          = __builtin_ctz(nz);
                        const unsigned int v = (w + k) * R + b / B | (x[k] >> (b + 1 - B) & kField)
                                                                         << kRowBits;
                        if constexpr(decltype(direct)::value)
                            put(dst, p, v);
                        else
                            dst[p] = v;
                    }
            }
        };
        if(staged)
            emit(list, std::false_type{});
        else
            emit(reinterpret_cast<unsigned int*>(out), std::true_type{});
    }
    else
    {
        // the scan has ended every read of the map: its words take the keys
        for(int p = tid; p < N; p += BlockSize)
        {
            const int t = static_cast<int>(p * div_k >> 32);
            const int r = t < g_in ? item_row[t * topk_stride + p - t * topk_k] : -1;
            lds[p]      = static_cast<unsigned int>(r) < static_cast<unsigned int>(num_kv)
                              ? static_cast<unsigned int>(r) << kTokBits | t
                              : kNone;
        }
        for(int k = 2; k <= N; k <<= 1)
            for(int j = k >> 1; j > 0; j >>= 1)
            {
                __syncthreads();
                for(int i = tid; i < N / 2; i += BlockSize)
                {
                    const int lo         = 2 * i - (i & (j - 1)); // index bit j clear
                    const unsigned int a = lds[lo], b = lds[lo + j];
                    if((a > b) == !(lo & k))
                    {
                        lds[lo]     = b;
                        lds[lo + j] = a;
                    }
                }
            }
        __syncthreads();
        // thread tid's keys KPT tid .. KPT tid + KPT - 1; a run of joining keys may go on past them
        const int k0 = KPT * tid;
        int count    = 0;
        for(int i = k0; i < k0 + KPT; ++i)
            count += starts_entry(lds[i], i ? lds[i - 1] : kNone);
        scan_t().exclusive_scan(count, base, 0, total, storage);
        auto join = [&](auto* dst) {
            for(int i = k0, e = base; i < k0 + KPT; ++i)
                if(starts_entry(lds[i], i ? lds[i - 1] : kNone))
                {
                    unsigned int m = token_bit(lds[i]);
                    for(int j = i + 1;
                        j < N && lds[j] != kNone && !starts_entry(lds[j], lds[j - 1]);
                        ++j)
                        m |= token_bit(lds[j]);
                    put(dst, e++, lds[i] >> kTokBits | m << kRowBits);
                }
        };
        if constexpr(Chunked)
            join(list);
        else
            join(reinterpret_cast<unsigned int*>(out));
    }
    __syncthreads();
    const int end = min((total + 31) & ~31, list_stride); // lens: kernel 1 reads no entry past it
    if(!staged) // the pads, 16-byte stores from the first whole quad (Fast)
    {
        const unsigned int pad = total ? first : 0;
        const int quads        = Fast ? min((total + 3) & ~3, end) : end;
        for(int j = total + tid; j < quads; j += BlockSize)
            out[j] = static_cast<int>(pad);
        for(int j = quads + 4 * tid; j < end; j += 4 * BlockSize)
            *reinterpret_cast<uint4*>(out + j) = make_uint4(pad, pad, pad, pad);
        return total;
    }
    // as the sort path writes a chunked list; LDS read below total only
    const unsigned int* const l = Chunked ? group_chunks(list, lds, total, g, tid) : list;
    const unsigned int pad      = total ? l[0] & kRowMask : 0;
#pragma unroll
    for(int i = 0; i < N / 4 / BlockSize; ++i)
    {
        const int b   = 4 * (i * BlockSize + tid);
        const uint4 v = b < total ? *reinterpret_cast<const uint4*>(l + b) : make_uint4(0, 0, 0, 0);
        const unsigned int e[4] = {b < total ? v.x : pad,
                                   b + 1 < total ? v.y : pad,
                                   b + 2 < total ? v.z : pad,
                                   b + 3 < total ? v.w : pad};
        store4<Fast>(out, b, e, end);
    }
    return total;
}

// Sorts the n keys at k (LDS) ascending in place, a compare-exchange a pair and step over the
// block's threads, as map_union's fallback: map_pair's fallback, which keeps the registers free.
template <int BlockSize>
__device__ __forceinline__ void lds_bitonic(unsigned int* k, int n, int tid)
{
    for(int s = 2; s <= n; s <<= 1)
        for(int j = s >> 1; j > 0; j >>= 1)
        {
            __syncthreads();
            for(int i = tid; i < n / 2; i += BlockSize)
            {
                const int lo         = 2 * i - (i & (j - 1)); // index bit j clear
                const unsigned int a = k[lo], b = k[lo + j];
                if((a > b) == !(lo & s))
                {
                    k[lo]     = b;
                    k[lo + j] = a;
                }
            }
        }
    __syncthreads();
}

// A map word's fields' flags, at each field's bit 0 (fields of B bits), packed into the low 32 / B
// bits, field f's at bit f: the gaps halved step by step.
template <int B>
__device__ __forceinline__ unsigned int pack_fields(unsigned int x)
{
    if constexpr(B == 2)
    {
        x = (x | x >> 1) & 0x33333333u;
        x = (x | x >> 2) & 0x0F0F0F0Fu;
        x = (x | x >> 4) & 0x00FF00FFu;
        return (x | x >> 8) & 0xFFFFu;
    }
    else if constexpr(B == 4)
    {
        x = (x | x >> 3) & 0x03030303u;
        x = (x | x >> 6) & 0x000F000Fu;
        return (x | x >> 12) & 0xFFu;
    }
    else
    {
        static_assert(B == 8, "fields of 2, 4 or 8 bits");
        x = (x | x >> 7) & 0x00030003u;
        return (x | x >> 14) & 0xFu;
    }
}

// The map path of a pair item (Pair = IT >= 2), for num_kv <= kMapRows: map_union's map at B = 2 IT
// bits a row, a's tokens the low IT bits of a field and b's the high IT. Thread i owns map_union's
// odd run of W words from W i: a first pass counts its entries of each class (a's own, shared, b's
// own) and its set bits and keeps its nonzero fields in a bitmap (pack_fields), a block scan gives
// each thread its first entry of each class, and a second pass, one step an entry of the bitmap,
// stages its entries by class in row order, as pair_layout stages the sorted keys; pair_out writes
// the outputs. A token that selects a row twice sets fewer bits than its valid slots: the keys are
// then sorted in place in LDS (lds_bitonic) and pair_layout stages them from there. Dynamic LDS
// (pair_lds_words): the map from word 0, the staged union from max(map, N) (its classes 16-byte
// aligned for WORD, which reads up to 7 entries past them), WORD's buffer from word 0 (or the
// sort's two buffers).
__host__ __device__ constexpr int pair_lds_words(int num_kv, int B, int n)
{
    const int map = map_words(num_kv, B), stage = (map > n ? map : n) + n + 16;
    return 2 * (n + n / 16) > stage ? 2 * (n + n / 16) : stage;
}

template <int IT, int KPT, int BlockSize>
__device__ __forceinline__ void map_pair(const unsigned int (&key)[KPT],
                                         unsigned int* lds,
                                         int num_kv,
                                         const int* valid,
                                         int item,
                                         int tid,
                                         int list_stride,
                                         int chunked,
                                         const PairOut& po)
{
    static_assert(IT >= 2, "the map path stages masked entries");
    constexpr int B = 2 * IT, R = 32 / B, N = KPT * BlockSize;
    constexpr unsigned int kLow = ~0u / ((1u << B) - 1), kField = (1u << B) - 1; // fields' bit 0
    using scan_t = rocprim::block_scan<uint64_t, BlockSize>;
    __shared__ typename scan_t::storage_type storage;
    const int map = map_words(num_kv, B), nw = (num_kv + R - 1) / R;
    const int W = (nw + BlockSize - 1) / BlockSize | 1, w0 = min(W * tid, nw), w1 = min(w0 + W, nw);
    // a word's fields of a's own (c1), shared (c3) and b's own (c2) entries, at the fields' bit 0:
    // a field's low (high) IT bits are nonzero if adding 2^IT - 1 to them carries into bit IT
    constexpr unsigned int kHalf = kLow * ((1u << IT) - 1);
    auto classes = [](unsigned int x, unsigned int& c1, unsigned int& c3, unsigned int& c2) {
        const unsigned int a = ((x & kHalf) + kHalf) >> IT & kLow;
        const unsigned int b = ((x >> IT & kHalf) + kHalf) >> IT & kLow;
        c1                   = a & ~b;
        c3                   = a & b;
        c2                   = b & ~a;
    };
#pragma unroll
    for(int s = 0; s < KPT; ++s)
        if(key[s] != kNone)
        {
            const unsigned int row = key[s] >> kTokBits;
            atomicOr(lds + row / R, 1u << (key[s] & kTokMask) << row % R * B);
        }
    __syncthreads();
    // the thread's entries of each class and its set bits, 16 bits each; at, bit R i + f: field f
    // of its word w0 + i holds an entry (as map_union's), so the staging loop runs once an entry
    constexpr int kWords = ((kMapRows / R + BlockSize - 1) / BlockSize) | 1,
                  kAt    = (kWords * R + 63) / 64;
    uint64_t n = 0, at[kAt] = {};
#pragma unroll
    for(int i = 0; i < kWords; ++i)
        if(w0 + i < w1)
        {
            const unsigned int x = lds[w0 + i];
            unsigned int c1, c3, c2;
            classes(x, c1, c3, c2);
            n += __popc(c1) | static_cast<uint64_t>(__popc(c3)) << 16 |
                 static_cast<uint64_t>(__popc(c2)) << 32 | static_cast<uint64_t>(__popc(x)) << 48;
            at[R * i / 64] |= static_cast<uint64_t>(pack_fields<B>(c1 | c3 | c2)) << R * i % 64;
        }
    uint64_t base, all;
    scan_t().exclusive_scan(n, base, uint64_t(0), all, storage);
    int n_valid = 0;
#pragma unroll
    for(int t = 0; t < 2 * IT; ++t)
        n_valid += valid[t];
    if(static_cast<int>(all >> 48) != n_valid)
    {
        // the scan has ended every read of the map: its words take the keys; sorted, thread tid's
        // are KPT tid .. KPT tid + KPT - 1, after the previous one's last and before the tokens of
        // the next one's joining run
#pragma unroll
        for(int s = 0; s < KPT; ++s)
            lds[KPT * tid + s] = key[s];
        lds_bitonic<BlockSize>(lds, N, tid);
        unsigned int k[KPT], carry = 0;
#pragma unroll
        for(int s = 0; s < KPT; ++s)
            k[s] = lds[KPT * tid + s];
        const unsigned int prev = tid ? lds[KPT * tid - 1] : kNone;
        for(int j = KPT * tid + KPT; j < N && lds[j] != kNone && !starts_entry(lds[j], lds[j - 1]);
            ++j)
            carry |= token_bit(lds[j]);
        __syncthreads();
        pair_layout<KPT, BlockSize, IT>(k,
                                        prev,
                                        carry,
                                        lds,
                                        valid,
                                        item,
                                        tid,
                                        nullptr,
                                        list_stride,
                                        nullptr,
                                        nullptr,
                                        chunked,
                                        po);
        return;
    }
    const int A = all & 0xFFFF, S = all >> 16 & 0xFFFF, B2 = all >> 32 & 0xFFFF;
    unsigned int* const su = lds + max(map, N);
    // the thread's next entry of each class, the classes from 16-byte boundaries for WORD
    const int A4 = chunked ? (A + 3) & ~3 : A, S4 = chunked ? (S + 3) & ~3 : S;
    int p1 = base & 0xFFFF, p3 = A4 + (base >> 16 & 0xFFFF), p2 = A4 + S4 + (base >> 32 & 0xFFFF);
#pragma unroll
    for(int c = 0; c < kAt; ++c)
        for(uint64_t m = at[c]; m; m &= m - 1)
        {
            const int i = 64 * c + __builtin_ctzll(m), w = w0 + i / R, f = i % R;
            const unsigned int fm = lds[w] >> f * B & kField; // the entry's tokens
            const bool a = fm & ((1u << IT) - 1), b = fm >> IT;
            su[a ? (b ? p3++ : p1++) : p2++] = w * R + f | fm << kRowBits;
        }
    __syncthreads();
    pair_out<BlockSize, IT>(
        su, lds, chunked, A, S, B2, valid, item, tid, nullptr, list_stride, nullptr, nullptr, po);
}

// KPT keys per thread. Fast: 16-byte aligned topk and rows, topk_k % 128 == 0, topk_stride % 4 == 0
// and list_stride % 4 == 0. Single: g == 1. Pair > 0: g == 2 Pair, items of a pair of Pair-token
// items, whose outputs pair_layout writes (Pair = 1: rows, lens and counts the two tokens' g = 1
// lists; chunked: WORD in the layout); a pair exits past the tokens or at a short list stride.
// Map > 0: the map path at Map bits a row (map_union, or map_pair at Map = 2 Pair), with dynamic
// LDS, for chunked lists if MapChunked.
template <int M,
          int KPT,
          bool Fast,
          bool Single,
          int Pair        = 0,
          bool Plus1      = false,
          int Map         = 0,
          bool MapChunked = false>
__global__ __launch_bounds__((1 << M) / KPT) void row_prepass_kernel(const int* __restrict__ topk,
                                                                     int topk_stride,
                                                                     int num_tokens,
                                                                     int topk_k,
                                                                     uint64_t div_k,
                                                                     int g,
                                                                     int num_kv,
                                                                     int* __restrict__ rows,
                                                                     int list_stride,
                                                                     int* __restrict__ lens,
                                                                     int* __restrict__ counts,
                                                                     int chunked,
                                                                     Gate gate,
                                                                     PairOut po)
{
    constexpr int N = 1 << M, BlockSize = N / KPT, kOut = Plus1 ? N + N / 4 : N;
    static_assert(!Plus1 || (M == 13 && KPT == 32), "Plus1 is g = 5 at topk_k = 2048");
    static_assert(!Map || (!Single && !Plus1 && (!Pair || Map == 2 * Pair)),
                  "the map path builds g >= 2 lists, a pair's at 2 Pair bits a row");
    using scan_t = rocprim::block_scan<int, BlockSize>;
    using buf_t  = unsigned int[N + N / 16];
    __shared__ alignas(16) unsigned int sort_lds[Map ? 1 : 2][Map ? 4 : N + N / 16];
    extern __shared__ uint4 map_lds[];
    buf_t* const lds = reinterpret_cast<buf_t*>(Map ? reinterpret_cast<unsigned int*>(map_lds)
                                                    : &sort_lds[0][0]);
    __shared__ typename scan_t::storage_type scan_storage;
    __shared__ int valid[1 << kTokBits];

    const int item = blockIdx.x, tid = threadIdx.x, token0 = item * g;
    if(gate.mode && *gate.mode != gate.run_if && item < gate.always_from)
        return;
    // the map path exits on a bad launch: an item past the tokens, a length past its keys or map
    if(Map && (token0 >= num_tokens || g < 2 || g > Map || topk_k < 1 || g * topk_k > N ||
               list_stride < (Pair ? Pair : g) * topk_k || num_kv > kMapRows ||
               (!Pair && !chunked != !MapChunked)))
        return;
    if(Pair && (g != 2 * Pair || token0 + g > num_tokens || list_stride < Pair * topk_k))
        return;
    const int g_in      = min(g, num_tokens - token0); // the last item may be short
    const int* item_row = topk + static_cast<int64_t>(token0) * topk_stride;
    if(!Single && tid < (1 << kTokBits))
        valid[tid] = 0;
    // keys 4 i .. 4 i + 3 of a thread are slots p .. p + 3 of the item, p = 4 (i * BlockSize +
    // tid), so a wave reads 128 adjacent slots; any order works, the sort needs each key once.
    // Rows past the item's tokens are clamped to its last token, so every load is in bounds.
    // Single keys are bare rows.
    // Fast: all of a thread's loads go out before any key is formed (the map zeroed meanwhile).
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
                item_row + (min(in_tok[i], g_in - 1) * topk_stride + pw - in_tok[i] * topk_k) +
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
                r[j] = item_row[min(t[j], g_in - 1) * topk_stride + p + j - t[j] * topk_k];
            }
        }
#pragma unroll
        for(int j = 0; j < 4; ++j)
            key[4 * i + j] =
                t[j] < g_in && static_cast<unsigned int>(r[j]) < static_cast<unsigned int>(num_kv)
                    ? (Single ? static_cast<unsigned int>(r[j])
                              : static_cast<unsigned int>(r[j]) << kTokBits | t[j])
                    : kNone;
    }
    if constexpr(Map) // the map's words zeroed before the barrier below
        for(int w = tid; w < map_words(num_kv, Map) / 4; w += BlockSize)
            map_lds[w] = make_uint4(0, 0, 0, 0);
    if constexpr(Fast) // & evaluates both sides: no branch waits on one row's load
#pragma unroll
        for(int s = 0; s < KPT; ++s)
            key[s] =
                ((in_tok[s / 4] < g_in) &
                 (static_cast<unsigned int>(in_row[s]) < static_cast<unsigned int>(num_kv)))
                    ? (Single ? static_cast<unsigned int>(in_row[s])
                              : static_cast<unsigned int>(in_row[s]) << kTokBits | in_tok[s / 4])
                    : kNone;
    // Plus1 (g = 5, topk_k = 2048): the launch sorts tokens 0-3 (N = 8192) and token 4 alone, threads 0-127 holding
    // its bare rows, kPlus1 a thread, and merges token 4 into the 4-token union (merge_token4)
    unsigned int bkey[Plus1 ? kPlus1 : 1];
    if constexpr(Plus1)
    {
#pragma unroll
        for(int q = 0; q < kPlus1 / 4; ++q)
        {
            const int4 v = *reinterpret_cast<const int4*>(item_row + min(4, g_in - 1) * topk_stride +
                                                          4 * (q * 128 + (tid & 127)));
            const int r[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for(int j = 0; j < 4; ++j)
                bkey[4 * q + j] = ((tid < 128 && g_in == 5) & (static_cast<unsigned int>(r[j]) <
                                                               static_cast<unsigned int>(num_kv)))
                                      ? static_cast<unsigned int>(r[j])
                                      : kNone;
        }
    }
    if constexpr(!Single) // each token's valid slots
    {
        __syncthreads();
        if constexpr(Plus1)
        {
            int n = 0;
#pragma unroll
            for(int s = 0; s < kPlus1; ++s)
                n += __popcll(__ballot(bkey[s] != kNone));
            if(tid % warpSize == 0 && n)
                atomicAdd(&valid[4], n);
        }
#pragma unroll
        for(int i = 0; i < KPT / 4; ++i)
        {
            if constexpr(Fast)
            {
                int n = 0;
#pragma unroll
                for(int j = 0; j < 4; ++j)
                    n += __popcll(__ballot(key[4 * i + j] != kNone));
                const int p0 = 4 * (i * BlockSize + (tid & -warpSize));
                if(tid % warpSize == 0 && n)
                    atomicAdd(&valid[p0 * div_k >> 32], n);
            }
            else
            {
#pragma unroll
                for(int j = 0; j < 4; ++j)
                    if(key[4 * i + j] != kNone)
                        atomicAdd(&valid[key[4 * i + j] & kTokMask], 1);
            }
        }
    }
    if constexpr(Map && Pair)
    {
        map_pair<Pair, KPT, BlockSize>(
            key, lds[0], num_kv, valid, item, tid, list_stride, chunked, po);
        return;
    }
    else if constexpr(Map)
    {
        const int total = map_union<Map, MapChunked, M, KPT, Fast>(
            key,
            lds[0],
            item_row,
            topk_stride,
            topk_k,
            div_k,
            g,
            g_in,
            num_kv,
            rows + static_cast<int64_t>(item) * list_stride,
            list_stride,
            valid,
            tid,
            scan_storage);
        if(tid == 0)
            lens[item] = (total + 31) & ~31;
        if(tid < g_in)
            counts[token0 + tid] = valid[tid];
        return;
    }

    unsigned int* const scratch = lds[bitonic_sort<M, KPT>(key, lds, tid)];
    int* const out              = rows + static_cast<int64_t>(item) * list_stride;
    int total, end = list_stride; // the single path's lists: the whole stride
    unsigned int pad;
    if constexpr(Single)
    {
        // every valid key is an entry and the valid keys come first, so the thread holding the
        // last of them knows the count
        scratch[tid] = key[0];
        __syncthreads();
        pad                     = scratch[0] == kNone ? 0 : scratch[0];
        const unsigned int next = tid + 1 < BlockSize ? scratch[tid + 1] : kNone;
        total                   = KPT * tid;
#pragma unroll
        for(int s = 0; s < KPT; ++s)
            total += key[s] != kNone;
        if((tid == 0 || key[0] != kNone) && next == kNone)
        {
            lens[item]     = (total + 31) & ~31;
            counts[token0] = total;
        }
#pragma unroll
        for(int q = 0; q < KPT / 4; ++q)
        {
            unsigned int e[4];
#pragma unroll
            for(int j = 0; j < 4; ++j)
                e[j] = key[4 * q + j] == kNone ? pad : key[4 * q + j] | 1u << kRowBits;
            store4<Fast>(out, KPT * tid + 4 * q, e, list_stride);
        }
    }
    else
    {
        // A run of joining keys holds at most g <= 8 keys, so it crosses at most one thread
        // boundary: each thread publishes its first and last keys and the tokens of its leading
        // run, and adds the next thread's leading run to its own last entry.
        unsigned int lead = token_bit(key[0]);
        bool in_run       = true;
#pragma unroll
        for(int s = 1; s < (1 << kTokBits); ++s) // a run holds at most g <= 8 keys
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
        unsigned int carry      = next != kNone && !starts_entry(next, key[KPT - 1])
                                      ? scratch[2 * BlockSize + tid + 1]
                                      : 0;
        if constexpr(Pair)
        {
            pair_layout<KPT, BlockSize, Pair>(key,
                                              prev,
                                              carry,
                                              lds[0],
                                              valid,
                                              item,
                                              tid,
                                              rows,
                                              list_stride,
                                              lens,
                                              counts,
                                              chunked,
                                              po);
            return;
        }

        int count = 0;
#pragma unroll
        for(int s = 0; s < KPT; ++s)
            count += starts_entry(key[s], s ? key[s - 1] : prev);
        int entry;
        scan_t().exclusive_scan(count, entry, 0, total, scan_storage);

        // entry values, last key first: a start takes the tokens of its run and the next free
        // slot from the end of the thread's entries; other keys go to the slot past the list
        unsigned int* list = lds[(scratch == lds[0]) ? 1 : 0];
#pragma unroll
        for(int s = KPT - 1; s >= 0; --s)
        {
            const bool start = starts_entry(key[s], s ? key[s - 1] : prev);
            carry |= token_bit(key[s]);
            count -= start;
            list[start ? entry + count : N] = key[s] >> kTokBits | carry << kRowBits;
            carry                           = start ? 0 : carry;
        }
        __syncthreads();
        if constexpr(Plus1)
        {
            total = merge_token4<BlockSize>(list, scratch, lds[0], bkey, valid[4], total, tid, scan_storage);
            list  = lds[0];
        }
        if(chunked)
            list = group_chunks(list, scratch, total, g, tid);
        pad = total ? list[0] & ((1u << kRowBits) - 1) : 0;
        end = min((total + 31) & ~31, list_stride); // lens
#pragma unroll
        for(int i = 0; i < kOut / 4 / BlockSize; ++i)
        {
            const int base          = 4 * (i * BlockSize + tid);
            const uint4 v           = *reinterpret_cast<const uint4*>(list + base);
            const unsigned int e[4] = {base < total ? v.x : pad,
                                       base + 1 < total ? v.y : pad,
                                       base + 2 < total ? v.z : pad,
                                       base + 3 < total ? v.w : pad};
            store4<Fast>(out, base, e, end);
        }
        if(tid == 0)
            lens[item] = (total + 31) & ~31;
        if(tid < g_in)
            counts[token0 + tid] = valid[tid];
    }
    for(int j = kOut + tid; j < end; j += BlockSize)
        out[j] = static_cast<int>(pad);
}

// Choose: block b < samples_a takes item kSample b of g-token items, block samples_a + b item
// kSample b of g_b-token items, block samples_ab + b item kSample b of g_c-token items, all over
// tokens [0, num_tokens), and counts the item's distinct rows: its list's entries when no token
// selects a row twice, as an indexer's top-k doesn't. Up to kBitmapRows KV rows the rows are bits
// of a cleared LDS bitmap (dynamic LDS), set by atomic ORs that wait for nothing and counted by
// popcount; past it they go into an LDS hash set of CAP slots. The blocks add 1
// and the g and g_b items' tiles of 32 to a zeroed 64-bit counter at acc[4] in one atomic, the g_c
// items their tiles to acc[6] before, so the last block finds every block's tiles: it writes the g
// and g_b layouts' tiles, the number of blocks and the mode word to acc[0..3], 1 if
// wa tiles_g < wb tiles_g_b + bias, else 0, and 2 instead if split test m of that word m holds:
// x tiles_g + z tiles_g_c < y tiles_g_b + w (fp32 without contraction).
struct Choose
{
    int* acc;
    int samples_a, samples_ab;
    int g_b, g_c;
    float wa, wb, bias;
    float split[2][4]; // (x, y, z, w)
};

constexpr int kBitmapRows = 1 << 19; // the choose launch's LDS bitmap: 64 KB

// Adds key to the set; returns whether it was new.
template <int CAP>
__device__ __forceinline__ int insert(unsigned int* set, unsigned int key)
{
    constexpr int B = __builtin_ctz(CAP);
    for(unsigned int h = key * 2654435761u >> (32 - B);; h = (h + 1) & (CAP - 1))
    {
        const unsigned int old = atomicCAS(&set[h], kNone, key);
        if(old == kNone || old == key)
            return old == kNone;
    }
}

// CAP = 0: the bitmap of num_kv <= kBitmapRows bits.
template <int CAP, int PER>
__global__ __launch_bounds__(256) void choose_kernel(const int* __restrict__ topk,
                                                     int topk_stride,
                                                     int num_tokens,
                                                     int topk_k,
                                                     uint64_t div_k,
                                                     int g,
                                                     int num_kv,
                                                     Choose c)
{
    extern __shared__ unsigned int bitmap[];
    __shared__ unsigned int set[CAP ? CAP : 1]; // PER slots a thread
    __shared__ int rows;
    const int tid = threadIdx.x, words = (num_kv + 31) >> 5;
    if constexpr(CAP)
        for(int i = tid; i < CAP; i += 256)
            set[i] = kNone;
    else
        for(int i = tid; i < words; i += 256)
            bitmap[i] = 0;
    if(tid == 0)
        rows = 0;
    __syncthreads();
    const int b      = blockIdx.x;
    const int kind   = (b >= c.samples_a) + (b >= c.samples_ab);
    const int gi     = kind == 0 ? g : kind == 1 ? c.g_b : c.g_c;
    const int base   = kind == 0 ? 0 : kind == 1 ? c.samples_a : c.samples_ab;
    const int token0 = kSample * (b - base) * gi;
    const int slots  = min(gi, num_tokens - token0) * topk_k;
    // all of a thread's loads first, then its inserts
    unsigned int r[PER];
#pragma unroll
    for(int i = 0; i < PER; ++i)
    {
        const int p = 256 * i + tid, t = static_cast<int>(p * div_k >> 32);
        r[i] = p < slots ? topk[static_cast<int64_t>(token0 + t) * topk_stride + p - t * topk_k]
                         : kNone;
    }
    int local = 0;
#pragma unroll
    for(int i = 0; i < PER; ++i)
        if(r[i] < static_cast<unsigned int>(num_kv))
        {
            if constexpr(CAP)
                local += insert<CAP>(set, r[i]);
            else
                atomicOr(bitmap + (r[i] >> 5), 1u << (r[i] & 31));
        }
    if constexpr(!CAP)
    {
        __syncthreads();
        for(int i = tid; i < words; i += 256)
            local += __popc(bitmap[i]);
    }
    atomicAdd(&rows, local);
    __syncthreads();
    if(tid)
        return;
    const int tiles = (rows + 31) >> 5;
    if(kind == 2)
    {
        atomicAdd(c.acc + 6, tiles);
        __threadfence();
    }
    // the counter's bits 0-19 count blocks, 20-41 and 42-63 add the g and g_b layouts' tiles
    const uint64_t add = 1 | (kind < 2 ? static_cast<uint64_t>(tiles) << (kind ? 42 : 20) : 0);
    const uint64_t sum = atomicAdd(reinterpret_cast<unsigned long long*>(c.acc + 4), add) + add;
    if((sum & 0xFFFFF) == gridDim.x)
    {
        __threadfence();
        const int a = sum >> 20 & 0x3FFFFF, bt = sum >> 42;
        const float fa = __int2float_rn(a), fb = __int2float_rn(bt),
                    fc = __int2float_rn(atomicAdd(c.acc + 6, 0));
        auto split     = [&](const float (&t)[4]) {
            return __fadd_rn(__fmul_rn(t[0], fa), __fmul_rn(t[2], fc)) <
                   __fadd_rn(__fmul_rn(t[1], fb), t[3]);
        };
        const bool m = __fmul_rn(c.wa, fa) < __fadd_rn(__fmul_rn(c.wb, fb), c.bias);
        c.acc[0]     = a;
        c.acc[1]     = bt;
        c.acc[2]     = gridDim.x;
        c.acc[3]     = (m ? split(c.split[1]) : split(c.split[0])) ? 2 : m;
    }
}

// Zero: n16 16-byte words from p on n_wg workgroups, word i on thread i % 256 of workgroup
// i / 256 % n_wg: about one workgroup a CU, so the any-order list launches after it get the CUs
// beside it.
__global__ __launch_bounds__(256) void zero_kernel(uint4* p, uint64_t n16, unsigned int n_wg)
{
    if(gridDim.x != n_wg) // a bad launch
        return;
    for(uint64_t i = blockIdx.x * 256ull + threadIdx.x; i < n16; i += 256ull * n_wg)
        p[i] = make_uint4(0, 0, 0, 0);
}

// bf16 bits of x, rounded to nearest even (NaN to 0x7FC0), as torch rounds
__device__ __forceinline__ unsigned int bf16_rne(float x)
{
    const unsigned int u = __float_as_uint(x);
    return (u & 0x7FFFFFFFu) > 0x7F800000u ? 0x7FC0u : (u + 0x7FFFu + (u >> 16 & 1u)) >> 16;
}

// Merge: out[i] = a[i] + b[i] in fp32, rounded once to bf16; word i (4 floats) on thread i.
__global__ __launch_bounds__(256) void merge_kernel(const float4* __restrict__ a,
                                                    const float4* __restrict__ b,
                                                    uint2* __restrict__ out,
                                                    uint64_t n4)
{
    const uint64_t i = blockIdx.x * 256ull + threadIdx.x;
    if(i >= n4)
        return;
    const float4 x = a[i], y = b[i];
    out[i] = make_uint2(bf16_rne(x.x + y.x) | bf16_rne(x.y + y.y) << 16,
                        bf16_rne(x.z + y.z) | bf16_rne(x.w + y.w) << 16);
}

// Checks the shapes of g-token items of topk.
void check(int64_t num_tokens, int64_t topk_k, int64_t topk_stride, int64_t g, int64_t num_kv)
{
    AITER_CHECK(
        g >= 1 && g <= (1 << kTokBits), "sparse_mla_bwd_row_prepass: g must be 1..8, got ", g);
    AITER_CHECK(num_kv >= 1 && num_kv <= (1 << kRowBits),
                "sparse_mla_bwd_row_prepass: num_kv must be 1..2^24, got ",
                num_kv);
    AITER_CHECK(num_tokens >= 1 && num_tokens <= INT32_MAX && topk_k >= 1,
                "sparse_mla_bwd_row_prepass: bad shape [",
                num_tokens,
                ", ",
                topk_k,
                "]");
    AITER_CHECK(g * topk_k <= kMaxKeys,
                "sparse_mla_bwd_row_prepass: g * topk must be at most ",
                kMaxKeys,
                ", got ",
                g * topk_k);
    // an item's g rows are addressed with int offsets from its first row
    AITER_CHECK(topk_stride >= topk_k && topk_stride <= INT32_MAX / 8,
                "sparse_mla_bwd_row_prepass: bad topk stride ",
                topk_stride);
}

} // namespace

// topk [num_tokens, topk_k] int32 with row stride topk_stride (elements); rows [ceil(num_tokens /
// g), list_stride] int32 with list_stride >= g * topk_k rounded up to 32; lens [ceil(num_tokens /
// g)] int32; counts [num_tokens] int32. A slot outside [0, num_kv) is masked. chunked: sort each
// chunk of 256 entries stably by mask, masks ascending. mode, if not 0: build item i only if
// *mode == run_if or i >= always_from. With any_order the launch may start before the stream's
// previous one ends.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(sparse_mla_bwd_row_prepass,
                                    (size_t topk,
                                     size_t rows,
                                     size_t lens,
                                     size_t counts,
                                     int64_t num_tokens,
                                     int64_t topk_k,
                                     int64_t topk_stride,
                                     int64_t g,
                                     int64_t num_kv,
                                     int64_t list_stride,
                                     int64_t chunked,
                                     size_t mode,
                                     int64_t run_if,
                                     int64_t always_from,
                                     int64_t any_order,
                                     hipStream_t stream),
                                    (topk,
                                     rows,
                                     lens,
                                     counts,
                                     num_tokens,
                                     topk_k,
                                     topk_stride,
                                     g,
                                     num_kv,
                                     list_stride,
                                     chunked,
                                     mode,
                                     run_if,
                                     always_from,
                                     any_order,
                                     stream))
{
    check(num_tokens, topk_k, topk_stride, g, num_kv);
    const int64_t n_keys = g * topk_k;
    AITER_CHECK(list_stride >= (n_keys + 31) / 32 * 32 && list_stride <= INT32_MAX,
                "sparse_mla_bwd_row_prepass: bad list stride ",
                list_stride);
    const Gate gate{reinterpret_cast<const int*>(mode),
                    static_cast<int>(run_if),
                    static_cast<int>(std::min<int64_t>(always_from, INT32_MAX))};
    // p / topk_k = p * div_k >> 32 exactly for p, topk_k <= 2^14
    const uint64_t div_k       = 0xFFFFFFFFull / topk_k + 1;
    const unsigned int n_items = (num_tokens + g - 1) / g;
    const bool fast            = topk % 16 == 0 && topk_k % 128 == 0 && topk_stride % 4 == 0 &&
                                 rows % 16 == 0 && list_stride % 4 == 0;
    auto run                   = [&](auto kernel, int block_size, int lds_bytes = 0) {
        hipExtLaunchKernelGGL(kernel,
                              dim3(n_items),
                              dim3(block_size),
                              lds_bytes,
                              stream,
                              nullptr,
                              nullptr,
                              any_order ? hipExtAnyOrderLaunch : 0,
                              reinterpret_cast<const int*>(topk),
                              topk_stride,
                              num_tokens,
                              topk_k,
                              div_k,
                              g,
                              num_kv,
                              reinterpret_cast<int*>(rows),
                              list_stride,
                              reinterpret_cast<int*>(lens),
                              reinterpret_cast<int*>(counts),
                              static_cast<int>(chunked),
                              gate,
                              PairOut{});
        HIP_CALL(hipGetLastError());
    };
    auto pick = [&](auto m) {
        constexpr int M = decltype(m)::value, kpt = keys_per_thread(M, false),
                      kpt1 = keys_per_thread(M, true);
        if(fast && g == 1)
            run(row_prepass_kernel<M, kpt1, true, true>, (1 << M) / kpt1);
        else if(fast)
            run(row_prepass_kernel<M, kpt, true, false>, (1 << M) / kpt);
        else if(g == 1)
            run(row_prepass_kernel<M, kpt1, false, true>, (1 << M) / kpt1);
        else
            run(row_prepass_kernel<M, kpt, false, false>, (1 << M) / kpt);
    };
    // the map path at B bits a row: 16 keys a thread up to M = 13, 32 at M = 14
    auto map = [&](auto m, auto b) {
        constexpr int M = decltype(m)::value, B = decltype(b)::value, kpt = M >= 14 ? 32 : 16,
                      block_size = (1 << M) / kpt;
        const auto kernel =
            fast ? (chunked ? row_prepass_kernel<M, kpt, true, false, 0, false, B, true>
                            : row_prepass_kernel<M, kpt, true, false, 0, false, B>)
                 : (chunked ? row_prepass_kernel<M, kpt, false, false, 0, false, B, true>
                            : row_prepass_kernel<M, kpt, false, false, 0, false, B>);
        static bool limit[4] = {}; // each kernel's dynamic LDS limit, set once
        if(!limit[2 * fast + !!chunked])
        {
            (void)hipFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                      hipFuncAttributeMaxDynamicSharedMemorySize,
                                      4 * map_lds_words(kMapRows, B, 1 << M, true));
            limit[2 * fast + !!chunked] = true;
        }
        run(kernel, block_size, 4 * map_lds_words(num_kv, B, 1 << M, chunked));
    };
    auto map_m = [&](auto b) {
        if(n_keys <= 4096)
            map(std::integral_constant<int, 12>{}, b);
        else if(n_keys <= 8192)
            map(std::integral_constant<int, 13>{}, b);
        else
            map(std::integral_constant<int, 14>{}, b);
    };
    // the map path for g >= 2 over more than 2^11 keys, its map at most twice the keys' words
    const int map_bits = g <= 2 ? 2 : g <= 4 ? 4 : 8;
    if(g >= 2 && n_keys > 2048 && num_kv <= kMapRows && num_kv * map_bits <= 64 * n_keys)
    {
        if(map_bits == 2)
            map_m(std::integral_constant<int, 2>{});
        else if(map_bits == 4)
            map_m(std::integral_constant<int, 4>{});
        else
            map_m(std::integral_constant<int, 8>{});
    }
    // 4 + 1 (past the map's rows): tokens 0-3 at M = 13, token 4 merged
    else if(fast && g == 5 && topk_k == 2048 && !chunked)
        run(row_prepass_kernel<13, 32, true, false, 0, true>, 256);
    else if(n_keys <= 512)
        pick(std::integral_constant<int, 9>{});
    else if(n_keys <= 1024)
        pick(std::integral_constant<int, 10>{});
    else if(n_keys <= 2048)
        pick(std::integral_constant<int, 11>{});
    else if(n_keys <= 4096)
        pick(std::integral_constant<int, 12>{});
    else if(n_keys <= 8192)
        pick(std::integral_constant<int, 13>{});
    else
        pick(std::integral_constant<int, 14>{});
}

// The choose launch over tokens [0, num_tokens) of topk: acc [8] int32, zeroed, gets the tiles of
// the distinct rows of every 64th item of g-token and g_b-token items in acc[0] and acc[1], the
// number of those items in acc[2], the mode word in acc[3] (Choose; split tests (sx0, sy0, sz0,
// sw0) and (sx1, ...)) and, with g_c > 0, the tiles of every 64th g_c-token item in acc[6];
// acc[4..5] is the blocks' counter.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(sparse_mla_bwd_choose,
                                    (size_t topk,
                                     size_t acc,
                                     int64_t num_tokens,
                                     int64_t topk_k,
                                     int64_t topk_stride,
                                     int64_t g,
                                     int64_t g_b,
                                     int64_t g_c,
                                     int64_t num_kv,
                                     float wa,
                                     float wb,
                                     float bias,
                                     float sx0,
                                     float sy0,
                                     float sz0,
                                     float sw0,
                                     float sx1,
                                     float sy1,
                                     float sz1,
                                     float sw1,
                                     hipStream_t stream),
                                    (topk,
                                     acc,
                                     num_tokens,
                                     topk_k,
                                     topk_stride,
                                     g,
                                     g_b,
                                     g_c,
                                     num_kv,
                                     wa,
                                     wb,
                                     bias,
                                     sx0,
                                     sy0,
                                     sz0,
                                     sw0,
                                     sx1,
                                     sy1,
                                     sz1,
                                     sw1,
                                     stream))
{
    const int64_t g_max = std::max({g, g_b, g_c});
    check(num_tokens, topk_k, topk_stride, std::max(g, g_b), num_kv);
    AITER_CHECK(g_c >= 0 && g_c * topk_k <= kChooseKeys,
                "sparse_mla_bwd_choose: g_c * topk must be at most ",
                kChooseKeys,
                ", got ",
                g_c * topk_k);
    auto samples = [&](int64_t gi) {
        return gi ? ((num_tokens + gi - 1) / gi + kSample - 1) / kSample : 0;
    };
    const int64_t samples_a = samples(g), samples_b = samples(g_b), samples_c = samples(g_c);
    AITER_CHECK(samples_a + samples_b + samples_c < (1 << 20) &&
                    std::max(samples_a * ((g * topk_k + 31) / 32),
                             samples_b * ((g_b * topk_k + 31) / 32)) < (1 << 22),
                "sparse_mla_bwd_choose: too many items for the counter, ",
                num_tokens,
                " tokens");
    const Choose c{reinterpret_cast<int*>(acc),
                   static_cast<int>(samples_a),
                   static_cast<int>(samples_a + samples_b),
                   static_cast<int>(g_b),
                   static_cast<int>(g_c),
                   wa,
                   wb,
                   bias,
                   {{sx0, sy0, sz0, sw0}, {sx1, sy1, sz1, sw1}}};
    const bool bits = num_kv <= kBitmapRows;
    auto run        = [&](auto cap, auto per) {
        const auto kernel = bits ? choose_kernel<0, decltype(per)::value>
                                 : choose_kernel<decltype(cap)::value, decltype(per)::value>;
        hipLaunchKernelGGL(kernel,
                           dim3(samples_a + samples_b + samples_c),
                           dim3(256),
                           bits ? 4 * ((num_kv + 31) >> 5) : 0,
                           stream,
                           reinterpret_cast<const int*>(topk),
                           static_cast<int>(topk_stride),
                           static_cast<int>(num_tokens),
                           static_cast<int>(topk_k),
                           0xFFFFFFFFull / topk_k + 1,
                           static_cast<int>(g),
                           static_cast<int>(num_kv),
                           c);
        HIP_CALL(hipGetLastError());
    };
    // two slots per key keep a set at most half full; H = 12's pairs (20,480 keys) at most 5/8
    const int64_t keys = g_max * topk_k;
    using std::integral_constant;
    if(keys <= 512)
        run(integral_constant<int, 1024>{}, integral_constant<int, 2>{});
    else if(keys <= 2048)
        run(integral_constant<int, 4096>{}, integral_constant<int, 8>{});
    else if(keys <= 8192)
        run(integral_constant<int, 16384>{}, integral_constant<int, 32>{});
    else if(keys <= 16384)
        run(integral_constant<int, 32768>{}, integral_constant<int, 64>{});
    else
        run(integral_constant<int, 32768>{}, integral_constant<int, kChooseKeys / 256>{});
}

// The pairs of topk [num_tokens, topk_k] (num_tokens even), sorted as items of 2: the tokens' g = 1
// lists rows [num_tokens, list_stride], lens and counts [num_tokens], as sparse_mla_bwd_row_prepass
// builds them at g = 1 (list_stride = topk_k rounded up to 32); the group layout, rows1
// [num_tokens, list_stride + 64], lens1 [num_tokens], uni [num_tokens / 2, union_stride]
// (union_stride >= 2 list_stride, a multiple of 4) and meta [num_tokens / 2] int4, with rows, rows1
// and uni 16-byte aligned; the choice in acc [6], zeroed (PairOut); and, unless rec_p is 0, the
// record tiles of kernel 1's P and dS records (rec_p, rec_ds [num_tokens, list_stride + 64, 64]
// bf16, 16-byte aligned, list_stride % 64 == 0) that kernel 2 reads and kernel 1 doesn't write,
// zeroed. With any_order the launch may start before the stream's previous one ends.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(sparse_mla_bwd_pair_row_prepass,
                                    (size_t topk,
                                     size_t rows,
                                     size_t lens,
                                     size_t counts,
                                     size_t rows1,
                                     size_t lens1,
                                     size_t uni,
                                     size_t meta,
                                     size_t acc,
                                     size_t rec_p,
                                     size_t rec_ds,
                                     int64_t num_tokens,
                                     int64_t topk_k,
                                     int64_t topk_stride,
                                     int64_t num_kv,
                                     int64_t list_stride,
                                     int64_t union_stride,
                                     float wa,
                                     float wb,
                                     float bias,
                                     int64_t any_order,
                                     hipStream_t stream),
                                    (topk,
                                     rows,
                                     lens,
                                     counts,
                                     rows1,
                                     lens1,
                                     uni,
                                     meta,
                                     acc,
                                     rec_p,
                                     rec_ds,
                                     num_tokens,
                                     topk_k,
                                     topk_stride,
                                     num_kv,
                                     list_stride,
                                     union_stride,
                                     wa,
                                     wb,
                                     bias,
                                     any_order,
                                     stream))
{
    check(num_tokens, topk_k, topk_stride, 2, num_kv);
    AITER_CHECK(num_tokens % 2 == 0,
                "sparse_mla_bwd_pair_row_prepass: needs an even number of tokens, got ",
                num_tokens);
    AITER_CHECK(list_stride == (topk_k + 31) / 32 * 32 && union_stride >= 2 * list_stride &&
                    union_stride % 4 == 0 && union_stride <= INT32_MAX &&
                    (rows | rows1 | uni | rec_p | rec_ds) % 16 == 0 &&
                    (!rec_p || list_stride % 64 == 0),
                "sparse_mla_bwd_pair_row_prepass: bad strides or unaligned outputs ",
                list_stride,
                ", ",
                union_stride);
    const int64_t pairs = num_tokens / 2;
    AITER_CHECK(pairs < (1 << 20) && pairs * ((2 * list_stride + 31) / 32) < (1 << 22),
                "sparse_mla_bwd_pair_row_prepass: too many pairs for the counter, ",
                pairs);
    const PairOut po{{reinterpret_cast<uint4*>(rec_p), reinterpret_cast<uint4*>(rec_ds)},
                     reinterpret_cast<int*>(rows1),
                     reinterpret_cast<int*>(lens1),
                     reinterpret_cast<int*>(uni),
                     reinterpret_cast<int4*>(meta),
                     static_cast<int>(union_stride),
                     reinterpret_cast<int*>(acc),
                     wa,
                     wb,
                     bias};
    const uint64_t div_k = 0xFFFFFFFFull / topk_k + 1;
    const bool fast      = topk % 16 == 0 && topk_k % 128 == 0 && topk_stride % 4 == 0;
    auto run             = [&](auto kernel, int block_size) {
        hipExtLaunchKernelGGL(kernel,
                              dim3(pairs),
                              dim3(block_size),
                              0,
                              stream,
                              nullptr,
                              nullptr,
                              any_order ? hipExtAnyOrderLaunch : 0,
                              reinterpret_cast<const int*>(topk),
                              static_cast<int>(topk_stride),
                              static_cast<int>(num_tokens),
                              static_cast<int>(topk_k),
                              div_k,
                              2,
                              static_cast<int>(num_kv),
                              reinterpret_cast<int*>(rows),
                              static_cast<int>(list_stride),
                              reinterpret_cast<int*>(lens),
                              reinterpret_cast<int*>(counts),
                              0,
                              Gate{},
                              po);
        HIP_CALL(hipGetLastError());
    };
    // 16 keys per thread: the layout's loops on twice the threads, 8% faster at M = 12 than 32
    auto pick = [&](auto m) {
        constexpr int M = decltype(m)::value, block_size = (1 << M) / 16;
        if(fast)
            run(row_prepass_kernel<M, 16, true, false, 1>, block_size);
        else
            run(row_prepass_kernel<M, 16, false, false, 1>, block_size);
    };
    const int64_t n_keys = 2 * topk_k;
    if(n_keys <= 512)
        pick(std::integral_constant<int, 9>{});
    else if(n_keys <= 1024)
        pick(std::integral_constant<int, 10>{});
    else if(n_keys <= 2048)
        pick(std::integral_constant<int, 11>{});
    else if(n_keys <= 4096)
        pick(std::integral_constant<int, 12>{});
    else if(n_keys <= 8192)
        pick(std::integral_constant<int, 13>{});
    else
        pick(std::integral_constant<int, 14>{});
}

// The split's group layout of pairs of items of it = 2 or 4 tokens, items 2p and 2p + 1 (tokens
// 2 it p .. 2 it p + 2 it - 1) of topk [num_tokens, topk_k] (num_tokens a multiple of 2 it), sorted
// as items of 2 it: rows1 [num_tokens / it, list_stride + 64] (list_stride = it topk_k rounded up
// to 32, kernel 1's entries row | the item's token mask << 24), lens1 [num_tokens / it], uni
// [num_tokens / (2 it), union_stride] (union_stride >= 2 list_stride, a multiple of 4) and meta
// [num_tokens / (2 it)] int4, rows1 and uni 16-byte aligned; and, unless rec_p is 0, the record
// tiles of kernel 1's P and dS records (rec_p, rec_ds [num_tokens / it, list_stride + 64, 64] bf16,
// 16-byte aligned, list_stride % 64 == 0) that kernel 2 reads and kernel 1 doesn't write, zeroed.
// chunked: WORD in the layout (pair_chunks). Only if mode[0] == run_if (mode 0: always). With
// any_order the launch may start before the stream's previous one ends. At it = 4 over more than
// 2^11 keys the union comes from the row map (map_pair) while num_kv <= 73,728 and the map takes
// at most twice the keys' words.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(sparse_mla_bwd_item_pair_prepass,
                                    (size_t topk,
                                     size_t rows1,
                                     size_t lens1,
                                     size_t uni,
                                     size_t meta,
                                     size_t rec_p,
                                     size_t rec_ds,
                                     size_t mode,
                                     int64_t run_if,
                                     int64_t num_tokens,
                                     int64_t topk_k,
                                     int64_t topk_stride,
                                     int64_t num_kv,
                                     int64_t list_stride,
                                     int64_t union_stride,
                                     int64_t it,
                                     int64_t chunked,
                                     int64_t any_order,
                                     hipStream_t stream),
                                    (topk,
                                     rows1,
                                     lens1,
                                     uni,
                                     meta,
                                     rec_p,
                                     rec_ds,
                                     mode,
                                     run_if,
                                     num_tokens,
                                     topk_k,
                                     topk_stride,
                                     num_kv,
                                     list_stride,
                                     union_stride,
                                     it,
                                     chunked,
                                     any_order,
                                     stream))
{
    AITER_CHECK(
        it == 2 || it == 4, "sparse_mla_bwd_item_pair_prepass: items of 2 or 4 tokens, got ", it);
    check(num_tokens, topk_k, topk_stride, 2 * it, num_kv);
    AITER_CHECK(num_tokens % (2 * it) == 0,
                "sparse_mla_bwd_item_pair_prepass: needs a multiple of ",
                2 * it,
                " tokens, got ",
                num_tokens);
    AITER_CHECK(list_stride == (it * topk_k + 31) / 32 * 32 && union_stride >= 2 * list_stride &&
                    union_stride % 4 == 0 && union_stride <= INT32_MAX &&
                    (rows1 | uni | rec_p | rec_ds) % 16 == 0 && (!rec_p || list_stride % 64 == 0),
                "sparse_mla_bwd_item_pair_prepass: bad strides or unaligned outputs ",
                list_stride,
                ", ",
                union_stride);
    const int64_t pairs = num_tokens / (2 * it);
    const PairOut po{{reinterpret_cast<uint4*>(rec_p), reinterpret_cast<uint4*>(rec_ds)},
                     reinterpret_cast<int*>(rows1),
                     reinterpret_cast<int*>(lens1),
                     reinterpret_cast<int*>(uni),
                     reinterpret_cast<int4*>(meta),
                     static_cast<int>(union_stride),
                     nullptr,
                     0,
                     0,
                     0};
    const Gate gate{
        reinterpret_cast<const int*>(mode), static_cast<int>(run_if), static_cast<int>(pairs)};
    const uint64_t div_k = 0xFFFFFFFFull / topk_k + 1;
    const bool fast      = topk % 16 == 0 && topk_k % 128 == 0 && topk_stride % 4 == 0;
    auto run             = [&](auto kernel, int block_size, int lds_bytes = 0) {
        hipExtLaunchKernelGGL(kernel,
                              dim3(pairs),
                              dim3(block_size),
                              lds_bytes,
                              stream,
                              nullptr,
                              nullptr,
                              any_order ? hipExtAnyOrderLaunch : 0,
                              reinterpret_cast<const int*>(topk),
                              static_cast<int>(topk_stride),
                              static_cast<int>(num_tokens),
                              static_cast<int>(topk_k),
                              div_k,
                              static_cast<int>(2 * it),
                              static_cast<int>(num_kv),
                              nullptr,
                              static_cast<int>(list_stride),
                              nullptr,
                              nullptr,
                              static_cast<int>(chunked),
                              gate,
                              po);
        HIP_CALL(hipGetLastError());
    };
    const int64_t n_keys = 2 * it * topk_k;
    // the map path at 8 bits a row, its map at most twice the keys' words
    const bool map = it == 4 && n_keys > 2048 && num_kv <= kMapRows && num_kv * 8 <= 64 * n_keys;
    auto pick      = [&](auto m, auto p) {
        constexpr int M = decltype(m)::value, IT = decltype(p)::value, block_size = (1 << M) / 16;
        if constexpr(IT == 4 && M >= 12)
            if(map)
            {
                const auto kernel    = fast ? row_prepass_kernel<M, 16, true, false, 4, false, 8>
                                            : row_prepass_kernel<M, 16, false, false, 4, false, 8>;
                static bool limit[2] = {}; // each kernel's dynamic LDS limit, set once
                if(!limit[fast])
                {
                    (void)hipFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                              hipFuncAttributeMaxDynamicSharedMemorySize,
                                              4 * pair_lds_words(kMapRows, 8, 1 << M));
                    limit[fast] = true;
                }
                run(kernel, block_size, 4 * pair_lds_words(num_kv, 8, 1 << M));
                return;
            }
        if(fast)
            run(row_prepass_kernel<M, 16, true, false, IT>, block_size);
        else
            run(row_prepass_kernel<M, 16, false, false, IT>, block_size);
    };
    auto pick_m = [&](auto p) {
        if(n_keys <= 512)
            pick(std::integral_constant<int, 9>{}, p);
        else if(n_keys <= 1024)
            pick(std::integral_constant<int, 10>{}, p);
        else if(n_keys <= 2048)
            pick(std::integral_constant<int, 11>{}, p);
        else if(n_keys <= 4096)
            pick(std::integral_constant<int, 12>{}, p);
        else if(n_keys <= 8192)
            pick(std::integral_constant<int, 13>{}, p);
        else
            pick(std::integral_constant<int, 14>{}, p);
    };
    if(it == 2)
        pick_m(std::integral_constant<int, 2>{});
    else
        pick_m(std::integral_constant<int, 4>{});
}

// The split's group layout of pairs of plain lists, lists 2p and 2p + 1 of rows [n_items,
// list_stride] and lens [n_items] as sparse_mla_bwd_row_prepass builds them unchunked (g <= 6; an
// empty list past n_items): rows1 [2 pairs, list_stride + 64], lens1 [2 pairs], uni [pairs,
// union_stride] (union_stride >= 2 list_stride, a multiple of 64; -1 past each union up to the end
// of its last 64-entry block, block 0 at least, unset past that) and meta [pairs] int4, pairs =
// ceil(n_items / 2), rows, rows1 and uni 16-byte aligned; and, unless rec_p is 0, the record tiles
// of kernel 1's P and dS records (rec_p, rec_ds [2 pairs, list_stride + 64, 64] bf16, 16-byte
// aligned, list_stride % 64 == 0) that kernel 2 reads and kernel 1 doesn't write, zeroed. Only if
// mode[0] == run_if (mode 0: always). In order: it reads the lists.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(sparse_mla_bwd_list_pair_prepass,
                                    (size_t rows,
                                     size_t lens,
                                     size_t rows1,
                                     size_t lens1,
                                     size_t uni,
                                     size_t meta,
                                     size_t rec_p,
                                     size_t rec_ds,
                                     size_t mode,
                                     int64_t run_if,
                                     int64_t n_items,
                                     int64_t list_stride,
                                     int64_t union_stride,
                                     hipStream_t stream),
                                    (rows,
                                     lens,
                                     rows1,
                                     lens1,
                                     uni,
                                     meta,
                                     rec_p,
                                     rec_ds,
                                     mode,
                                     run_if,
                                     n_items,
                                     list_stride,
                                     union_stride,
                                     stream))
{
    constexpr int KPT = 32, BlockSize = 1024;
    AITER_CHECK(n_items >= 1 && n_items <= INT32_MAX && list_stride >= 32 &&
                    list_stride % 32 == 0 && 2 * list_stride <= KPT * BlockSize &&
                    union_stride >= 2 * list_stride && union_stride % 64 == 0 &&
                    union_stride <= INT32_MAX && (rows | rows1 | uni | rec_p | rec_ds) % 16 == 0 &&
                    (!rec_p || list_stride % 64 == 0),
                "sparse_mla_bwd_list_pair_prepass: bad shape, strides or unaligned buffers, ",
                n_items,
                " lists of ",
                list_stride,
                ", union stride ",
                union_stride);
    const int64_t pairs = (n_items + 1) / 2;
    const PairOut po{{reinterpret_cast<uint4*>(rec_p), reinterpret_cast<uint4*>(rec_ds)},
                     reinterpret_cast<int*>(rows1),
                     reinterpret_cast<int*>(lens1),
                     reinterpret_cast<int*>(uni),
                     reinterpret_cast<int4*>(meta),
                     static_cast<int>(union_stride),
                     nullptr,
                     0,
                     0,
                     0};
    const auto kernel = list_pair_kernel<KPT, BlockSize>;
    static bool limit = false; // the dynamic LDS limit, set once
    if(!limit)
    {
        (void)hipFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                  hipFuncAttributeMaxDynamicSharedMemorySize,
                                  4 * (KPT * BlockSize + 256));
        limit = true;
    }
    hipLaunchKernelGGL(kernel,
                       dim3(pairs),
                       dim3(BlockSize),
                       4 * (2 * list_stride + 256),
                       stream,
                       reinterpret_cast<const int*>(rows),
                       reinterpret_cast<const int*>(lens),
                       static_cast<int>(n_items),
                       static_cast<int>(list_stride),
                       Gate{reinterpret_cast<const int*>(mode), static_cast<int>(run_if), 0},
                       po);
    HIP_CALL(hipGetLastError());
}

// Zeroes n_bytes (a multiple of 16) from p (16-byte aligned) on n_wg workgroups, in order: a call
// zeroes its dkv buffers so, and launches its list kernels after it with any_order, which run on
// the CUs beside it.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(sparse_mla_bwd_zero,
                                    (size_t p, int64_t n_bytes, int64_t n_wg, hipStream_t stream),
                                    (p, n_bytes, n_wg, stream))
{
    AITER_CHECK(p % 16 == 0 && n_bytes >= 0 && n_bytes % 16 == 0 && n_wg >= 1 && n_wg <= 65535,
                "sparse_mla_bwd_zero: bad buffer or grid, ",
                n_bytes,
                " bytes on ",
                n_wg,
                " workgroups");
    if(n_bytes == 0)
        return;
    hipLaunchKernelGGL(zero_kernel,
                       dim3(n_wg),
                       dim3(256),
                       0,
                       stream,
                       reinterpret_cast<uint4*>(p),
                       static_cast<uint64_t>(n_bytes / 16),
                       static_cast<unsigned int>(n_wg));
    HIP_CALL(hipGetLastError());
}

// out (bf16) = a + b (fp32), n elements (a multiple of 4; a and b 16-byte aligned, out 8-byte
// aligned), each sum rounded once: a call's dkv and its copy into dKV of kv's dtype.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(sparse_mla_bwd_merge,
                                    (size_t a, size_t b, size_t out, int64_t n, hipStream_t stream),
                                    (a, b, out, n, stream))
{
    AITER_CHECK(a % 16 == 0 && b % 16 == 0 && out % 8 == 0 && n >= 0 && n % 4 == 0 &&
                    n / 4 / 256 < INT32_MAX,
                "sparse_mla_bwd_merge: bad buffers, ",
                n,
                " elements");
    if(n == 0)
        return;
    const uint64_t n4 = n / 4;
    hipLaunchKernelGGL(merge_kernel,
                       dim3((n4 + 255) / 256),
                       dim3(256),
                       0,
                       stream,
                       reinterpret_cast<const float4*>(a),
                       reinterpret_cast<const float4*>(b),
                       reinterpret_cast<uint2*>(out),
                       n4);
    HIP_CALL(hipGetLastError());
}
