// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// gfx950 device code shared by the sparse MLA backward kernels: LDS / barrier helpers, the
// tail-block skip, the dq KV tile layout, named-register pinning and the dq register plan. Included
// by sparse_mla_bwd.cu (stock hipcc: csr, dkv_partial up to 64 heads, dkv_reduce, dsink) and by
// sparse_mla_bwd_gfx950_pin.cu (amdgpu-named-reg-pin-std LLVM, device only, -D__HIPCC_RTC__: the
// pinned dq and the pinned dkv_partial for records of 96 / 128 heads).
//
// Where an opus wrapper does something else than the code needs, the builtin stays:
//   - LDS reads / writes are address-space casts of the __shared__ arrays, not opus::make_smem:
//     smem launders its pointer through an integer, so its accesses lose the alias scope of their
//     array and the waitcnt pass makes them wait for every LDS DMA in flight (vmcnt(0)).
//   - transposed LDS reads use the builtin (lds_tr_load), not smem::tr_load: on gfx950 that is
//     inline asm, which the waitcnt pass cannot see.
//   - barriers: opus::sync_threads is a bare s_barrier; lds_barrier adds the compiler fences
//     around it and block_barrier is __syncthreads.
//   - readfirstlane, ballot, sched_barrier and exp2 have no opus wrapper.
#pragma once
#include <utility>

#include "sparse_mla_bwd_common.cuh"

namespace opus_sparse_mla_bwd::gfx950 {

using opus::bf16_t;
using opus::bf16x2_t;
using opus::bf16x4_t;
using opus::bf16x8_t;
using opus::bool_constant;
using opus::fp32_t;
using opus::fp32x2_t;
using opus::fp32x4_t;
using opus::i16x4_t;
using opus::i32x4_t;
using opus::number;
using opus::static_for;
using opus::u32x2_t;
using opus::u32x4_t;
using opus::operator""_I;

constexpr float LOG2E = 1.44269504088896340736f;

// One ds_read_b64_tr_b16: 4 bf16 of a 16 x 16 transposed tile.  (OPUS_LDS_ADDR is empty in the host
// pass, where the builtin does not take the pointer.)
__device__ __forceinline__ i16x4_t lds_tr_load(const OPUS_LDS_ADDR char* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_ds_read_tr16_b64_v4i16(
        reinterpret_cast<OPUS_LDS_ADDR i16x4_t*>(const_cast<OPUS_LDS_ADDR char*>(p)));
#else
    (void)p;
    return i16x4_t{};
#endif
}
// Two transposed reads as one MFMA operand.
__device__ __forceinline__ bf16x8_t join_tr(i16x4_t lo, i16x4_t hi) {
    return __builtin_bit_cast(bf16x8_t, opus::concat_vector(lo, hi));
}
// Empty asm that "redefines" a register: an anchor (later uses stay after a preceding wait; a value
// is computed where it is written, not sunk to its use).
template<class V>
__device__ __forceinline__ void tie_reg(V& x) {
    asm volatile("" : "+v"(x));
}
template<class V, class W>
__device__ __forceinline__ void tie_reg(V& x, W& y) {
    asm volatile("" : "+v"(x), "+v"(y));
}
// s_barrier for the pinned kernels' loops, without a fence (a workgroup fence would also wait for
// the LDS DMA in flight): the caller waits for its own LDS / DMA ops (opus::s_waitcnt) first.  The
// signal fences emit nothing; they only stop the compiler from moving LDS accesses across the
// barrier.
__device__ __forceinline__ void lds_barrier() {
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    opus::sync_threads();
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
}
// __syncthreads as HIP defines it (the pinned code object builds with __HIPCC_RTC__, without the
// HIP headers).
__device__ __forceinline__ void block_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    opus::sync_threads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

// Tail-block skip (dq, dkv_partial): a 64-key block whose slots are all -1 contributes nothing, and
// a top-k row usually holds its valid slots first, then -1.  So dq and dkv_partial run blocks 0 ..
// num_blocks - 1, num_blocks = 1 + the last block holding a slot >= 0, at least 1 (an all -1 row
// runs one masked block: the pipelines keep their shape). Exact for any slot order; only trailing
// empty blocks are skipped.  The count is per CTA (one token), so the loop bound stays a uniform
// scalar.  Thread tid holds slot tid + 256 k (k < N) of the row, in block tid / 64 + 4 k: a ballot
// per k gives the wave's last block, slot[wave] collects it (256-thread CTAs, 4 waves), and after
// the next barrier every wave takes the max.
template<int N>
__device__ __forceinline__ void tail_scan_put(const int (&slots)[N], int topk,
                                              OPUS_LDS_ADDR int* last_block) {
    const int tid = opus::thread_id_x();
    const int wave = __builtin_amdgcn_readfirstlane(tid / 64);
    int last = -1;
#pragma unroll
    for (int k = 0; k < N; ++k)
        if (__builtin_amdgcn_ballot_w64(slots[k] >= 0 && tid + 256 * k < topk)) last = wave + 4 * k;
    if (tid % 64 == 0) last_block[wave] = last;
}
__device__ __forceinline__ int tail_scan_get(const OPUS_LDS_ADDR int* last_block) {
    const int m = max(max(last_block[0], last_block[1]), max(last_block[2], last_block[3]));
    return __builtin_amdgcn_readfirstlane(max(m + 1, 1));
}

// LDS byte offset of 16 B chunk c (elements 8 c .. 8 c + 7) of key n (0..63) in a dq KV buffer (two
// 32-key tiles). Additive in c: kv_lds_offset(n, c + 8 L + q) = kv_lds_offset(n, c) + L *
// LINE_BYTES + 16 q while c % 8 + q < 8.
template<class T>
__device__ __forceinline__ int kv_lds_offset(int n, int c) {
    return (n / 32) * T::TILE_BYTES + (c / 8) * T::LINE_BYTES + (n % 4) * T::BRICK_BYTES +
           ((n % 32) / 4) * 128 + (c % 8) * 16;
}

// dq CTA coordinates (token, first head).  TWO_CTAS (65..128 heads): 2 CTAs of 64 heads per token,
// XCD-paired (SPARSE_MLA_BWD_NUM_XCDS).  Returns false for the padding CTAs (token >= T).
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

// Named-register pinning (amdgpu-named-reg-pin-std LLVM, build_co.sh).  pin_vgpr / pin_agpr put the
// value in v[R..] / a[R..] at this point; with a stock compiler they are no-ops (the pinned kernels
// static_assert that pinning is on).
#if defined(__HIP_DEVICE_COMPILE__) && __has_attribute(amdgpu_pin_vgpr) &&                         \
    __has_attribute(amdgpu_pin_agpr)
#define SPARSE_MLA_BWD_PIN 1
#else
#define SPARSE_MLA_BWD_PIN 0
#endif
template<int R, class V>
__device__ __forceinline__ V pin_vgpr(V v) {
#if SPARSE_MLA_BWD_PIN
    __attribute__((amdgpu_pin_vgpr(R))) V r = v;
    return r;
#else
    return v;
#endif
}
template<int R, class V>
__device__ __forceinline__ V pin_agpr(V v) {
#if SPARSE_MLA_BWD_PIN
    __attribute__((amdgpu_pin_agpr(R))) V r = v;
    return r;
#else
    return v;
#endif
}
// Read / write the pinned registers a[R..] / v[R..] directly: no SSA value lives across the loop,
// so the allocator never keeps a copy of a loop-carried pinned accumulator in other registers.
template<int R, class V>
__device__ __forceinline__ V read_agpr() {
#if SPARSE_MLA_BWD_PIN
    __attribute__((amdgpu_pin_agpr(R))) V r;
    return r;
#else
    return V{};
#endif
}
template<int R, class V>
__device__ __forceinline__ void write_agpr(V v) {
#if SPARSE_MLA_BWD_PIN
    __attribute__((amdgpu_pin_agpr(R))) V r = v;
    (void)r;
#endif
}
template<int R, class V>
__device__ __forceinline__ V read_vgpr() {
#if SPARSE_MLA_BWD_PIN
    __attribute__((amdgpu_pin_vgpr(R))) V r;
    return r;
#else
    return V{};
#endif
}
template<int R, class V>
__device__ __forceinline__ void write_vgpr(V v) {
#if SPARSE_MLA_BWD_PIN
    __attribute__((amdgpu_pin_vgpr(R))) V r = v;
    (void)r;
#endif
}

// dq register plan (wave w owns heads 16 w .. 16 w + 15 and all keys of a tile).  AGPR: Q steps
// 0..11 (a0..47), dO steps 0..15 (a48..111), dQ accumulators (a112..255).  VGPR: Q steps 12..
// (v232..255), S / dP accumulators (v200..), P / dS pairs (sparse_mla_bwd_gfx950_dq.cuh P_VGPR /
// DS_VGPR).  Other block-local values are left to the allocator.
struct dq_regs {
    static constexpr bool on = SPARSE_MLA_BWD_PIN;
    static constexpr int Q_STEPS_A = 12, Q_AGPR = 0, DO_AGPR = 48, ACC_AGPR = 112, Q_VGPR = 232;
    template<int KS>
    static __device__ __forceinline__ bf16x8_t pin_q(bf16x8_t v) {
        if constexpr (!on) return v;
        else if constexpr (KS < Q_STEPS_A) return pin_agpr<Q_AGPR + 4 * KS>(v);
        else return pin_vgpr<Q_VGPR + 4 * (KS - Q_STEPS_A)>(v);
    }
    template<int KS>
    static __device__ __forceinline__ bf16x8_t pin_do(bf16x8_t v) {
        if constexpr (!on) return v;
        else return pin_agpr<DO_AGPR + 4 * KS>(v);
    }
    // dQ accumulator N, read and written in place (only with on)
    template<int N>
    static __device__ __forceinline__ fp32x4_t read_acc() {
        return read_agpr<ACC_AGPR + 4 * N, fp32x4_t>();
    }
    template<int N>
    static __device__ __forceinline__ void write_acc(fp32x4_t v) {
        write_agpr<ACC_AGPR + 4 * N>(v);
    }
    // S / dP accumulators: parity P, DP (0 = S, 1 = dP), m-tile M, in v[SD_VGPR ..]; written by the
    // MFMA itself and read in place, so no pass can move the MFMA away from its slot.
    static constexpr int SD_VGPR = 200;
    template<int P, int DP, int M>
    static __device__ __forceinline__ fp32x4_t read_sd() {
        return read_vgpr<SD_VGPR + 16 * P + 8 * DP + 4 * M, fp32x4_t>();
    }
    template<int P, int DP, int M>
    static __device__ __forceinline__ void write_sd(fp32x4_t v) {
        write_vgpr<SD_VGPR + 16 * P + 8 * DP + 4 * M>(v);
    }
    template<int P, int DP, int M, int H>   // elements 2 H, 2 H + 1
    static __device__ __forceinline__ fp32x2_t read_sd2() {
        return read_vgpr<SD_VGPR + 16 * P + 8 * DP + 4 * M + 2 * H, fp32x2_t>();
    }
};

}   // namespace opus_sparse_mla_bwd::gfx950
