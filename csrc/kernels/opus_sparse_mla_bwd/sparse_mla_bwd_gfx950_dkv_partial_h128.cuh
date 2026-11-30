// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// dkv_partial (K2') for P / dS records of HR = 128 heads (97..128) or HR = 96 heads (65..96) with
// register pinning (sparse_mla_bwd_gfx950_pin.cu, amdgpu-named-reg-pin-std LLVM).  One CTA = one
// token, 4 waves, 1 CTA per CU; swap-AB: C'[d, key] = Q^T dS + dO^T P, the MFMA K dimension is the
// heads (NG = HR / 32 groups).  The A fragments (Q^T / dO^T of the wave's 8 column tiles x NG head
// groups: 256 / 192 registers) are pinned in a0..a255 and read in place by the MFMAs (read_agpr: no
// SSA value lives across the loop, so nothing is copied).  P / dS tiles come in by LDS DMA (one
// quad row per buffer_load ... lds), double-buffered one block ahead; the [64 keys x D_qk] output
// is staged in LDS halves and stored between the next half's MFMAs.  HR = 96 keeps the LDS tile
// layout of 128 heads (QS): its 768 B quad rows go to the first 768 B of each 1088 B LDS row
// (lanes 48..63 of the DMA are OOB, so they read nothing), and the B reads skip head group 3.  The
// pinned A fragments let the loop run without LDS round trips on its critical path:
//   - B (dS / P) fragments double-buffered by key tile: tile kt + 1's 16 transposed reads go out
//     at the start of tile kt (tile 0 of a block: right after the block barrier);
//   - the previous half's ROW_LINES store chunks (and its dest rows) are read at the start of the
//     half, waited once (lgkmcnt(0) at the first store), and stored one per column tile;
//   - two accumulator chains: the bf16 convert and LDS write of column tile n - 1 follow the 8
//     MFMAs of tile n, so the MFMA result is old enough (no s_nop, no AGPR read-back);
//   - the LDS pointers are address-space casts of the __shared__ arrays (not integer round trips),
//     so every LDS access keeps the alias scope of its array, and the P / dS DMA goes through an
//     integer pointer (opus async_load), so it has none.  The waitcnt pass then places the lgkmcnt
//     waits itself and does not make the tr reads wait for the DMA; the DMA's completion is waited
//     for by hand (opus::s_waitcnt_vmcnt) before the block barrier.
// Q/K 576: the rope column tile's Q fragments (16 registers) stay in VGPRs.
#pragma once
#include "sparse_mla_bwd_gfx950_common.cuh"

namespace opus_sparse_mla_bwd::gfx950 {

// LDS layout and register map of dkv_partial_h128_body.
template<class T>
struct dkv_partial_h128_layout {
    // LDS tile rows of 128 heads for both record widths
    static constexpr int HL = 128, QS = HL * 8 + 64, TILE = 16 * QS;
    static constexpr int QROW = T::QK_DIM * 2, DROW = T::V_DIM * 2, OROW = T::QK_DIM * 2,
                         HK = T::BLOCK_KEYS / 2;
    static constexpr int OUT = HK * OROW, NQW = T::QK_DIM / 64;
    static constexpr int STILE = 4 * TILE > 64 * QROW ? 4 * TILE : 64 * QROW;
    // a[] of Q^T fragment (group gr, tile n < 8)
    static constexpr int qa(int gr, int n) { return 4 * (8 * gr + n); }
    // a[] of dO^T fragment
    static constexpr int da(int gr, int n) { return 128 + 4 * (8 * gr + n); }
    // store slots of the previous half's ROW_LINES chunks: column tiles 1 .. NQW - 1 of the half's
    // first key tile, the rest from column tile 1 of the second
    static constexpr int NS0 = T::ROW_LINES < NQW - 1 ? T::ROW_LINES : NQW - 1;
};
// the 4 NG transposed reads of key tile KT's B fragments (dS: lo / hi [0, NG), P: [NG, 2 NG)) from
// tile buffer base tb
template<class T, int KT, int NG>
__device__ __forceinline__ void load_b_frags(const OPUS_LDS_ADDR char* tb, i16x4_t (&lo)[2 * NG],
                                             i16x4_t (&hi)[2 * NG]) {
    using L = dkv_partial_h128_layout<T>;
    constexpr int QS = L::QS, TILE = L::TILE;
    static_for<NG>([&](auto gc) {
        constexpr int gr = decltype(gc)::value, o = 4 * KT * QS + 32 * gr * 8;
        lo[gr] = lds_tr_load(tb + o);
        hi[gr] = lds_tr_load(tb + o + 128);
        lo[NG + gr] = lds_tr_load(tb + o + TILE);
        hi[NG + gr] = lds_tr_load(tb + o + TILE + 128);
    });
}
// ROW_LINES store chunks of a staged half (output buffer at offset SO from src)
template<class T, int SO>
__device__ __forceinline__ void read_store_chunks(const OPUS_LDS_ADDR char* src,
                                                  bf16x8_t (&store_chunks)[T::ROW_LINES]) {
    static_for<T::ROW_LINES>([&](auto kc) {
        store_chunks[decltype(kc)::value] =
            *reinterpret_cast<const OPUS_LDS_ADDR bf16x8_t*>(src + SO + 128 * decltype(kc)::value);
    });
}

template<class T, int HR>
__device__ __forceinline__ void
dkv_partial_h128_body(const sparse_mla_bwd_dkv_partial_kargs& kargs) {
    using L = dkv_partial_h128_layout<T>;
    constexpr int QS = L::QS, TILE = L::TILE, QROW = L::QROW, DROW = L::DROW, OROW = L::OROW,
                  HK = L::HK, OUT = L::OUT;
    constexpr int NQW = L::NQW, STILE = L::STILE, NS0 = L::NS0;
    static_assert(HR == 96 || HR == 128, "records of 96 or 128 heads");
    constexpr int NG = HR / 32;
    static_assert(HK * (T::QK_DIM / 8) == T::ROW_LINES * 256,
                  "store: ROW_LINES 16 B chunks per thread per half");
    static_assert(2 * OUT >= 64 * DROW, "prologue: 64 dO rows in out_smem");
    static_assert(T::ROW_LINES - NS0 <= NQW - 1, "store slots");
    __shared__ __attribute__((aligned(16))) char out_smem[2 * OUT];
    __shared__ __attribute__((aligned(16))) char tile_smem[STILE];
    __shared__ int dest_smem[2][T::BLOCK_KEYS];
    __shared__ int last_smem[4];
    // address-space casts, not integer round trips: the accesses keep the alias scope of their
    // array
    OPUS_LDS_ADDR char* s_out = (OPUS_LDS_ADDR char*)out_smem;
    OPUS_LDS_ADDR char* s_tile = (OPUS_LDS_ADDR char*)tile_smem;
    OPUS_LDS_ADDR int* s_dest = (OPUS_LDS_ADDR int*)&dest_smem[0][0];
    OPUS_LDS_ADDR int* s_last_block = (OPUS_LDS_ADDR int*)last_smem;

    const int token = opus::block_id_x(), lane = opus::thread_id_x() % 64;
    const int wave = __builtin_amdgcn_readfirstlane(opus::thread_id_x() / 64);
    const int lane_g = lane / 16, lane_m = lane % 16, tid = opus::thread_id_x();
    const int num_heads = kargs.num_heads, topk = kargs.topk;
    const int r0 = 4 * lane_g + lane_m / 4, r1 = r0 + 16;
    auto col = [&](int n) { return n < 8 ? 128 * wave + 16 * n : 512 + 16 * wave; };
    auto q_sw = [](int r, int byte) {
        return r * QROW + (((byte >> 5) ^ ((r >> 1) & 3)) << 5) + (byte & 31);
    };
    auto d_sw = [](int r, int byte) {
        return r * DROW + (((byte >> 5) ^ (r & 7)) << 5) + (byte & 31);
    };

    // ---- prologue: Q / dO rows by DMA in two rounds of 64 and HR - 64 heads (heads >= H: OOB,
    // zero rows), A fragments -> a[] ----
    constexpr int NCQ = T::QK_DIM / 8, NCD = T::V_DIM / 8;
    const int q_head_stride = kargs.q_head_stride, do_head_stride = kargs.do_head_stride;
    auto g_q = opus::make_gmem(kargs.ptr_q + (long)token * kargs.q_token_stride,
                               (unsigned)(((num_heads - 1) * q_head_stride + T::QK_DIM) * 2));
    auto g_do = opus::make_gmem(kargs.ptr_do + (long)token * kargs.do_token_stride,
                                (unsigned)(((num_heads - 1) * do_head_stride + T::V_DIM) * 2));
    constexpr int OOB = 0x40000000;
    auto dma_rows = [&](int h0, auto nrc) {   // rows h0 .. h0 + NR - 1 (NR = 64 or 32)
        constexpr int NR = decltype(nrc)::value;
        for (int i = wave; i < NCQ * NR / 64; i += 4) {
            const int p = 64 * i + lane, r = p / NCQ, ch = p % NCQ, h = h0 + r;
            const int c = (((ch >> 1) ^ ((r >> 1) & 3)) << 1) | (ch & 1);
            g_q.template async_load<8>(tile_smem + 1024 * i,
                                       h < num_heads ? h * q_head_stride + 8 * c : OOB);
        }
        for (int i = wave; i < NCD * NR / 64; i += 4) {
            const int p = 64 * i + lane, r = p / NCD, ch = p % NCD, h = h0 + r;
            const int c = (((ch >> 1) ^ (r & 7)) << 1) | (ch & 1);
            g_do.template async_load<8>(out_smem + 1024 * i,
                                        h < num_heads ? h * do_head_stride + 8 * c : OOB);
        }
    };
    bf16x8_t q_rope[NG];                      // rope column tile (Q/K 576)
    auto read_a = [&](auto g0c, auto nkc) {   // head groups g0 .. g0 + NK - 1 from the staged rows
        constexpr int g0 = decltype(g0c)::value;
        static_for<decltype(nkc)::value>([&](auto kc) {
            constexpr int k = decltype(kc)::value, gr = g0 + k;
            static_for<NQW>([&](auto nc) {
                constexpr int n = decltype(nc)::value;
                const int d = col(n) + 4 * (lane_m % 4);
                const bf16x8_t v = join_tr(lds_tr_load(s_tile + q_sw(32 * k + r0, d * 2)),
                                           lds_tr_load(s_tile + q_sw(32 * k + r1, d * 2)));
                if constexpr (n < 8) write_agpr<L::qa(gr, n)>(v);
                else q_rope[gr] = v;
            });
            static_for<8>([&](auto nc) {
                constexpr int n = decltype(nc)::value;
                const int d = col(n) + 4 * (lane_m % 4);
                write_agpr<L::da(gr, n)>(join_tr(lds_tr_load(s_out + d_sw(32 * k + r0, d * 2)),
                                                 lds_tr_load(s_out + d_sw(32 * k + r1, d * 2))));
            });
        });
    };
    dma_rows(0, number<64>{});
    {
        constexpr int NIDX = T::TOPK_MAX / 256;
        int dx[NIDX];
#pragma unroll
        for (int k = 0; k < NIDX; ++k)
            dx[k] = kargs.ptr_dest[(long)token * topk + min(tid + 256 * k, topk - 1)];
        tail_scan_put(dx, topk, s_last_block);
    }
    opus::s_waitcnt_vmcnt(0_I);   // the DMA (unscoped) is not waited for by the compiler
    block_barrier();
    read_a(number<0>{}, number<2>{});
    block_barrier();
    dma_rows(64, number<HR - 64>{});
    opus::s_waitcnt_vmcnt(0_I);
    block_barrier();
    read_a(number<2>{}, number<NG - 2>{});
    const int nblk = tail_scan_get(s_last_block);
    block_barrier();
    auto mma = opus::make_mfma<bf16_t, bf16_t, fp32_t>(16_I, 16_I, 32_I);

    // ---- main loop ----
    auto g_ds = opus::make_gmem(kargs.ptr_ds + (long)token * topk * HR, (unsigned)(topk * HR * 2));
    auto g_p = opus::make_gmem(kargs.ptr_p + (long)token * topk * HR, (unsigned)(topk * HR * 2));
    // lane l: 16 B piece l of a quad row (HR * 8 B: lanes 0 .. HR / 2 - 1; the rest OOB, zeros into
    // the LDS padding)
    const int lane_off = lane < HR / 2 ? lane * 8 : OOB;
    auto dma_tile = [&](int b, int x) {
        static_for<4>([&](auto jc) {
            const int q = 4 * wave + decltype(jc)::value;
            const int off = b * T::BLOCK_KEYS * HR + q * HR * 4 + lane_off;
            g_ds.template async_load<8>(tile_smem + (2 * x) * TILE + q * QS, off);
            g_p.template async_load<8>(tile_smem + (2 * x + 1) * TILE + q * QS, off);
        });
    };
    // + 2 x TILE for tile buffer 1
    const OPUS_LDS_ADDR char* tr_base = s_tile + (lane_m % 4) * QS + r0 * 8;
    // output write bases: column tile n of row lane_m (o_sw: 8 B unit u at u ^ (r & 15)); + 16 (kt
    // % 2) OROW + buffer OUT
    int out_off[NQW];
#pragma unroll
    for (int n = 0; n < NQW; ++n) {
        const int u = n < 8 ? 32 * wave + 4 * n + lane_g : 128 + 4 * wave + lane_g;
        out_off[n] = lane_m * OROW + ((u ^ lane_m) << 3);
    }
    // store lanes: lane group store_row = tid / 8 copies slot row store_row of a half
    // (dkv_partial_kernel store_half)
    const int store_row = tid / 8, store_chunk = tid % 8;
    const OPUS_LDS_ADDR char* store_src =
        s_out + store_row * OROW + ((store_chunk ^ ((store_row & 15) >> 1)) << 4);
    const bool store_swap = store_row & 1;
    const OPUS_LDS_ADDR int* store_dest = s_dest + store_row;   // + buf * BLOCK_KEYS + hh * HK
    const int* dest_tok = kargs.ptr_dest + (long)token * topk;

    i16x4_t lo[2][2 * NG], hi[2][2 * NG];   // B fragment reads, by key tile parity
    bf16x8_t store_chunks[T::ROW_LINES];    // store chunks of the previous half
    int store_dest_row = 0;                 // its dest row
    fp32x4_t acc[2];

    // key tile KT (0..3) of the block in tile buffer x into output buffer KT / 2; stores of the
    // previous half if ST
    auto tile = [&](auto ktc, int x, bool st, bool pref) {
        constexpr int KT = decltype(ktc)::value, P = KT & 1, HH = KT / 2, MM = KT % 2;
        constexpr int WOFF = HH * OUT + MM * 16 * OROW;
        const OPUS_LDS_ADDR char* tb = tr_base + 2 * x * TILE;
        if (pref) {   // next key tile's B (same block)
            if constexpr (KT < 3) load_b_frags<T, KT + 1, NG>(tb, lo[P ^ 1], hi[P ^ 1]);
        }
        bf16x8_t b_ds[NG], b_p[NG];
#pragma unroll
        for (int gr = 0; gr < NG; ++gr) {
            b_ds[gr] = join_tr(lo[P][gr], hi[P][gr]);
            b_p[gr] = join_tr(lo[P][NG + gr], hi[P][NG + gr]);
        }
        bf16x8_t* dst =
            reinterpret_cast<bf16x8_t*>(
                store_dest_row >= 0 ? (bf16_t*)kargs.ptr_partial + (long)store_dest_row * T::QK_DIM
                                    : (bf16_t*)kargs.ptr_trash + store_row * T::QK_DIM) +
            store_chunk;
        static_for<NQW>([&](auto nc) {
            constexpr int n = decltype(nc)::value;
            fp32x4_t& c = acc[n & 1];
            if constexpr (n < 8) {
                c = mma(read_agpr<L::qa(0, n), bf16x8_t>(), b_ds[0], fp32x4_t{0.f, 0.f, 0.f, 0.f});
                static_for<NG - 1>([&](auto gc) {
                    constexpr int gr = decltype(gc)::value + 1;
                    c = mma(read_agpr<L::qa(gr, n), bf16x8_t>(), b_ds[gr], c);
                });
                static_for<NG>([&](auto gc) {
                    constexpr int gr = decltype(gc)::value;
                    c = mma(read_agpr<L::da(gr, n), bf16x8_t>(), b_p[gr], c);
                });
            } else {
                c = mma(q_rope[0], b_ds[0], fp32x4_t{0.f, 0.f, 0.f, 0.f});
#pragma unroll
                for (int gr = 1; gr < NG; ++gr) c = mma(q_rope[gr], b_ds[gr], c);
            }
            // the MFMAs first: the convert below reads the other chain, 2 NG MFMAs old (without
            // this barrier the scheduler pulls it up behind the first MFMA and pads with s_nop)
            __builtin_amdgcn_sched_barrier(0);
            // the previous half's store chunk of this slot
            constexpr int sk = MM == 0 ? n - 1 : NS0 + n - 1;
            if constexpr (n >= 1 && ((MM == 0 && n - 1 < NS0) || (MM == 1 && sk < T::ROW_LINES))) {
                if (st) {
                    if constexpr (MM == 0 && n == 1) {   // the dest row read at the half's start
                        dst =
                            reinterpret_cast<bf16x8_t*>(
                                store_dest_row >= 0
                                    ? (bf16_t*)kargs.ptr_partial + (long)store_dest_row * T::QK_DIM
                                    : (bf16_t*)kargs.ptr_trash + store_row * T::QK_DIM) +
                            store_chunk;
                    }
                    const bf16x8_t v = store_chunks[sk];
                    __builtin_nontemporal_store(
                        store_swap ? __builtin_shufflevector(v, v, 4, 5, 6, 7, 0, 1, 2, 3) : v,
                        dst + 8 * sk);
                }
            }
            if constexpr (n >= 1) {   // column tile n - 1: convert and stage
                const fp32x4_t cp = acc[(n - 1) & 1];
                const bf16x4_t v = {(bf16_t)cp[0], (bf16_t)cp[1], (bf16_t)cp[2], (bf16_t)cp[3]};
                *reinterpret_cast<OPUS_LDS_ADDR bf16x4_t*>(s_out + out_off[n - 1] + WOFF) = v;
            }
            __builtin_amdgcn_sched_barrier(0);
        });
        {
            const fp32x4_t cp = acc[(NQW - 1) & 1];
            const bf16x4_t v = {(bf16_t)cp[0], (bf16_t)cp[1], (bf16_t)cp[2], (bf16_t)cp[3]};
            *reinterpret_cast<OPUS_LDS_ADDR bf16x4_t*>(s_out + out_off[NQW - 1] + WOFF) = v;
        }
    };
    // start of a half: the previous half's chunks + dest row (output buffer PH, dest buffer px)
    auto read_prev = [&](auto phc, int px) {
        constexpr int PH = decltype(phc)::value;
        read_store_chunks<T, PH * OUT>(store_src, store_chunks);
        store_dest_row = store_dest[px * T::BLOCK_KEYS + PH * HK];
    };
    auto bar = []() {   // the own LDS writes done, then the barrier (lds_barrier)
        __builtin_amdgcn_sched_barrier(0);
        opus::s_waitcnt_lgkmcnt(0_I);
        lds_barrier();
        __builtin_amdgcn_sched_barrier(0);
    };

    // block 0's tiles and dest
    dma_tile(0, 0);
    if (wave == 0) s_dest[lane] = dest_tok[lane];
    opus::s_waitcnt_vmcnt(0_I);
    bar();
    for (int b = 0; b < nblk; ++b) {
        const int x = b & 1;
        const bool more = b + 1 < nblk;
        if (more) dma_tile(b + 1, x ^ 1);
        const int dest_next = dest_tok[(more ? b + 1 : b) * T::BLOCK_KEYS + lane];
        __builtin_amdgcn_sched_barrier(0);
        // half 0: tile 0's B now (the buffer became valid at the barrier), tile 1's B and the
        // chunks behind it
        load_b_frags<T, 0, NG>(tr_base + 2 * x * TILE, lo[0], hi[0]);
        load_b_frags<T, 1, NG>(tr_base + 2 * x * TILE, lo[1], hi[1]);
        if (b) read_prev(number<1>{}, x ^ 1);
        tile(number<0>{}, x, b > 0, false);
        tile(number<1>{}, x, b > 0, true);   // also issues tile 2's B
        bar();
        // half 1: tile 2's B is in; tile 3's B and half 0's chunks
        load_b_frags<T, 3, NG>(tr_base + 2 * x * TILE, lo[1], hi[1]);
        read_prev(number<0>{}, x);
        tile(number<2>{}, x, true, false);
        tile(number<3>{}, x, true, false);
        if (more && wave == 0) s_dest[(x ^ 1) * T::BLOCK_KEYS + lane] = dest_next;
        // the next block's DMA landed (only this block's partial-row stores, issued after it, may
        // be in flight)
        if (b) opus::s_waitcnt_vmcnt(number<2 * T::ROW_LINES>{});
        else opus::s_waitcnt_vmcnt(number<T::ROW_LINES>{});
        bar();
    }
    // the last half
    read_prev(number<1>{}, (nblk - 1) & 1);
    bf16x8_t* dst =
        reinterpret_cast<bf16x8_t*>(
            store_dest_row >= 0 ? (bf16_t*)kargs.ptr_partial + (long)store_dest_row * T::QK_DIM
                                : (bf16_t*)kargs.ptr_trash + store_row * T::QK_DIM) +
        store_chunk;
#pragma unroll
    for (int k = 0; k < T::ROW_LINES; ++k)
        __builtin_nontemporal_store(
            store_swap
                ? __builtin_shufflevector(store_chunks[k], store_chunks[k], 4, 5, 6, 7, 0, 1, 2, 3)
                : store_chunks[k],
            dst + 8 * k);
}
}   // namespace opus_sparse_mla_bwd::gfx950
