// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// gfx1250 device code shared by the sparse MLA backward kernels (wave32, WMMA, async global -> LDS
// copies): transposed LDS reads, the WMMA, barriers, the tail-block skip and the P / dS record
// layout of gfx1250.  Included by sparse_mla_bwd_gfx1250.cu; the host pass parses it too, so the
// gfx1250-only opus wrappers are used inside device-pass guards.
//
// WMMA v_wmma_f32_16x16x32_bf16, lane l, g = l / 16: A / B hold row (col) l % 16 and K slots 8 g ..
// 8 g + 7 (elements 0..7) and 16 + 8 g .. (elements 8..15); C / D hold col l % 16 of rows 8 g ..
// 8 g + 7.  A K slot may stand for any K index, as long as A and B agree.
#pragma once
#include "sparse_mla_bwd_common.cuh"

namespace opus_sparse_mla_bwd::gfx1250 {

using opus::bf16_t;
using opus::bf16x16_t;
using opus::bf16x8_t;
using opus::fp32_t;
using opus::fp32x4_t;
using opus::fp32x8_t;
using opus::i32x4_t;
using opus::number;
using opus::static_for;
using opus::operator""_I;

constexpr float LOG2E = 1.44269504088896340736f;
constexpr int WAVE = 32;
constexpr int OOB = 0x40000000;   // a buffer offset past every range: loads give 0, stores nothing

// One ds_load_tr16_b128: each 8-lane group transposes an 8 x 8 block of 16-bit elements.  With
// lanes 0-7 / 8-15 addressing rows 0-7 at columns c0 / c1 (8 elements each) and lanes 16-23 /
// 24-31 rows 8-15 at c0 / c1, lane l gets column l % 8 of block (l % 16 < 8 ? c0 : c1) for rows
// 8 (l / 16) .. 8 (l / 16) + 7: half of a WMMA A / B operand whose rows are the K index.
// (OPUS_LDS_ADDR is empty in the host pass, where the LDS builtins do not take the pointers.)
__device__ __forceinline__ bf16x8_t lds_tr_load(const OPUS_LDS_ADDR char* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(bf16x8_t,
                              __builtin_amdgcn_ds_load_tr16_b128_v8i16(
                                  reinterpret_cast<OPUS_LDS_ADDR opus::i16x8_t*>(
                                      const_cast<OPUS_LDS_ADDR char*>(p))));
#else
    (void)p;
    return bf16x8_t{};
#endif
}
__device__ __forceinline__ bf16x8_t lds_load16(const OPUS_LDS_ADDR char* p) {
    return *reinterpret_cast<const OPUS_LDS_ADDR bf16x8_t*>(p);
}
__device__ __forceinline__ bf16x16_t join(bf16x8_t lo, bf16x8_t hi) {
    return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
__device__ __forceinline__ fp32x8_t wmma(bf16x16_t a, bf16x16_t b, fp32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, a, false, b, (short)0, c, false, false);
}
__device__ __forceinline__ bf16x8_t to_bf16x8(fp32x8_t v) {
    bf16x8_t r;
#pragma unroll
    for (int j = 0; j < 8; ++j) r[j] = (bf16_t)v[j];
    return r;
}
// 16 B from global address g to LDS byte address lds (both per lane); IOFF moves both, CPOL is
// the cache policy (1: non-temporal, for data used once).  The LDS address is an integer, so the
// copy has no alias scope and the waitcnt pass does not make the scoped LDS reads wait for it:
// the kernels wait for it themselves (s_wait_asynccnt).
template<int IOFF = 0, int CPOL = 0>
__device__ __forceinline__ void async_copy16(const void* g, unsigned lds) {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_global_load_async_to_lds_b128(
        (__attribute__((address_space(1))) i32x4_t*)(g),
        (OPUS_LDS_ADDR i32x4_t*)(__UINTPTR_TYPE__)lds, IOFF, CPOL);
#else
    (void)g;
    (void)lds;
#endif
}
// 16 B from LDS byte address lds to global address g (both per lane); IOFF moves both, CPOL as
// for async_copy16.
template<int IOFF = 0, int CPOL = 0>
__device__ __forceinline__ void async_store16(void* g, unsigned lds) {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_global_store_async_from_lds_b128(
        (__attribute__((address_space(1))) i32x4_t*)(g),
        (OPUS_LDS_ADDR i32x4_t*)(__UINTPTR_TYPE__)lds, IOFF, CPOL);
#else
    (void)g;
    (void)lds;
#endif
}
__device__ __forceinline__ unsigned lds_addr(const void* p) {
    return (unsigned)(__UINTPTR_TYPE__)p;
}
template<int N>
__device__ __forceinline__ void wait_async() {
    __builtin_amdgcn_s_wait_asynccnt(N);
}
// the wave's TDM ops but the last N done
template<int N>
__device__ __forceinline__ void wait_tensor() {
#if defined(__HIP_DEVICE_COMPILE__)
    opus::s_wait_tensorcnt<N>();
#endif
}
// R101: a TDM op's first follower is a plain SALU.  tdm_issue<W, STORE>(d) issues the op and that
// SALU in one asm, so nothing comes between them.  The windows here are NT, scope CU (TH_*_NT).  No
// memory clobber: the LDS a TDM op reads or writes is ordered by the kernels' barriers and explicit
// waits (wait_tensor), which the compiler doesn't insert for these ops.
template<class Window, bool STORE>
__device__ __forceinline__ void tdm_issue(const typename Window::descriptor& d) {
    static_assert(Window::traits::cache_pol == 1, "tdm_issue spells th:TH_*_NT, scope CU");
    static_assert(Window::needs_groups23 == STORE, "the stores gather, the loads are tiles");
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (STORE)
        asm volatile("tensor_store_from_lds %0, %1, %2, %3 th:TH_STORE_NT\n\ts_mov_b32 null, 0"
                     :
                     : "s"(d.group0), "s"(d.group1), "s"(d.groups23.group2),
                       "s"(d.groups23.group3));
    else
        asm volatile("tensor_load_to_lds %0, %1 th:TH_LOAD_NT\n\ts_mov_b32 null, 0"
                     :
                     : "s"(d.group0), "s"(d.group1));
#else
    (void)d;
#endif
}
// s_wait_asynccnt STEP * min(k, MAXK) for a uniform k >= 0
template<int STEP, int MAXK>
__device__ __forceinline__ void wait_async_groups(int k) {
    static_for<MAXK>([&](auto i) {
        if (k == decltype(i)::value) wait_async<STEP * decltype(i)::value>();
    });
    if (k >= MAXK) wait_async<STEP * MAXK>();
}
__device__ __forceinline__ void wait_lds() {
#if defined(__HIP_DEVICE_COMPILE__)
    opus::s_wait_dscnt(0_I);
#endif
}
// s_barrier without a memory fence (a workgroup fence would also wait for the global stores):
// the caller waits for its own LDS and async ops first; the signal fences keep the compiler from
// moving LDS accesses across it.
__device__ __forceinline__ void lds_barrier() {
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    opus::sync_threads();
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
}
// the wave's async copies and LDS ops done, then the barrier
__device__ __forceinline__ void async_lds_barrier() {
    wait_async<0>();
    wait_lds();
    lds_barrier();
}

// dq CTA coordinates (token, first head), as on gfx950: TWO_CTAS (65..128 heads) runs 2 CTAs of
// 64 heads per token, the two halves of a token consecutive CTAs of one XCD.  Returns false for
// the padding CTAs (token >= T).
template<bool TWO_CTAS>
__device__ __forceinline__ bool dq_cta(int num_tokens, int& token, int& head0) {
    constexpr int XCDS = SPARSE_MLA_BWD_NUM_XCDS;
    if constexpr (!TWO_CTAS) {
        token = opus::block_id_x();
        head0 = 0;
        return true;
    } else {
        const int b = opus::block_id_x(), q = b / XCDS;
        token = (q >> 1) * XCDS + b % XCDS;
        head0 = 64 * (q & 1);
        return token < num_tokens;
    }
}

// Tail-block skip of a 128-thread CTA (4 waves), as on gfx950: blocks 0 .. num_blocks - 1 run,
// num_blocks = 1 + the last 64-key block holding a slot >= 0, at least 1.  Thread tid holds slot
// tid + 128 k (k < N) of the row, in block tid / 64 + 2 k.
template<int N>
__device__ __forceinline__ void tail_scan_put(const int (&slots)[N], int topk,
                                              OPUS_LDS_ADDR int* last_block) {
    const int tid = opus::thread_id_x();
    const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE);
    int last = -1;
#pragma unroll
    for (int k = 0; k < N; ++k)
        if (__builtin_amdgcn_ballot_w32(slots[k] >= 0 && tid + 128 * k < topk))
            last = wave / 2 + 2 * k;
    if (tid % WAVE == 0) last_block[wave] = last;
}
__device__ __forceinline__ int tail_scan_get(const OPUS_LDS_ADDR int* last_block) {
    const int m = max(max(last_block[0], last_block[1]), max(last_block[2], last_block[3]));
    return __builtin_amdgcn_readfirstlane(max(m + 1, 1));
}

// Union items (sparse_mla_bwd_gfx1250_union.cuh): dq of an item of tokens takes the item as one
// token of g H heads (row i H + h: head h of the item's token i) whose top-k is the union list;
// umask holds the item's tokens that hold each entry (bit i), ulen the list length.
struct dq_union_args {
    const unsigned char* ptr_umask;   // [items, topk]
    const int* ptr_ulen;              // [items]
    int tok_heads;                    // H; 0: not union items
};

// P / dS records of gfx1250 (written by dq, read by dkv_partial): per token and 64-key block, a
// record holds 8 keys (octet o = key % 64 / 8) of one head as bf16 (16 B), the C column of one dq
// lane.  Element offset of record (o, h) of block b of token t (the 16 heads 16 i .. 16 i + 15 of
// an octet are one aligned 256 B line):
//   (t * topk + 64 b) * Hr + (o * Hr + h) * 8,   Hr = record_heads(H).
__device__ __forceinline__ long record_offset(int t, int topk, int b, int o, int h, int rec_heads) {
    return ((long)t * topk + b * 64) * rec_heads + ((long)o * rec_heads + h) * 8;
}

}   // namespace opus_sparse_mla_bwd::gfx1250
