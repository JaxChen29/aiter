// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// dkv_partial (K2') with the stock compiler; see dkv_partial_kernel.
#pragma once
#include "sparse_mla_bwd_gfx950_common.cuh"

namespace opus_sparse_mla_bwd::gfx950 {

// dkv_partial (K2') up to 64 heads, and with fp32 partial rows for any head count: one CTA = one
// token. swap-AB: C'[d, key] = Q^T dS + dO^T P, so a lane holds 4 consecutive d of one key; the
// MFMA K dimension is the heads, in NG groups of 32 (HP = H rounded up to 16 is a template
// parameter). The [64 keys x 576] block is staged in LDS and stored in two 32-key halves, each as 9
// x 1 KB contiguous stores per wave (bf16x4 stores straight from the MFMA fragments would write 32
// B pieces per key row).  The half-block output buffer (37 KB) doubles as the Q / dO staging area
// of the prologue (one head group at a time), so OCC CTAs share a CU: one computes while another's
// stores drain (with one CTA per CU the CU would idle through each 72 KB store burst).
// Columns: wave w owns the 8 non-rope 16-column tiles 8 w .. 8 w + 7 (d = 128 w ..) and rope tile
// 32 + w (d = 512 + 16 w), so every wave has 9 Q tiles and 8 dO tiles (68 VGPRs of A fragments per
// head group).
template<int HP>
struct dkv_partial_tile {
    static constexpr int NG = (HP + 31) / 32;   // 32-head groups (MFMA K steps)
    // LDS quad row of the P / dS tile; % 256 == 64
    static constexpr int QS = ((HP * 8 + 255) & ~255) + 64;
    static constexpr int TILE = 16 * QS;
    static constexpr int NJ = HP / 16;   // 16-head record lines per quad
};
// F32: partial rows in fp32 (2304 B; the full-fp32 dKV mode).  The staging buffer then holds 16 key
// rows, so a 64-key block is stored in four 16-key quarters (same 36,864 B bursts, twice the
// bytes).
template<class T, int HP, int OCC, bool F32 = false>
__global__ __launch_bounds__(256,
                             OCC) void dkv_partial_kernel(sparse_mla_bwd_dkv_partial_kargs kargs) {
    using C = dkv_partial_tile<HP>;
    constexpr int NG = C::NG, QS = C::QS, TILE = C::TILE, NJ = C::NJ;
    constexpr int QROW = T::QK_DIM * 2, DROW = T::V_DIM * 2;
    constexpr int HK = T::BLOCK_KEYS / 2;   // keys per store round
    // output row (1152 B), 8 B units swizzled (o_sw)
    constexpr int OROW = T::QK_DIM * 2;
    constexpr int OUT = HK * OROW;   // 36,864 B
    static_assert(32 * QROW <= OUT, "Q staging of one head group must fit in the output buffer");
    static_assert(HK * (T::QK_DIM / 8) == T::ROW_LINES * 256,
                  "store round: T::ROW_LINES chunks per thread");
    static_assert(HP % 16 == 0 && QS % 256 == 64, "P / dS tile layout");
    // + [buf][ds|p] tiles (record layout)
    __shared__ __attribute__((aligned(16))) char smem_[OUT + 4 * TILE];
    // dest of the block's 64 slots, per tile buffer
    __shared__ int dest_smem[2][T::BLOCK_KEYS];
    __shared__ int last_smem[4];   // tail_scan_put / get
    OPUS_LDS_ADDR char* s_base =
        reinterpret_cast<OPUS_LDS_ADDR char*>(reinterpret_cast<__UINTPTR_TYPE__>(smem_));
    OPUS_LDS_ADDR int* s_last_block =
        reinterpret_cast<OPUS_LDS_ADDR int*>(reinterpret_cast<__UINTPTR_TYPE__>(last_smem));
    // also the prologue staging area
    OPUS_LDS_ADDR char* s_out = s_base;
    OPUS_LDS_ADDR char* s_rec = s_base + OUT;

    const int token = opus::block_id_x(), lane = opus::thread_id_x() % 64;
    const int wave = __builtin_amdgcn_readfirstlane(opus::thread_id_x() / 64);
    const int lane_g = lane / 16, lane_m = lane % 16, tid = opus::thread_id_x();
    const int num_heads = kargs.num_heads, topk = kargs.topk;
    // head rows (within a group) of the transposed reads
    const int r0 = 4 * lane_g + lane_m / 4, r1 = r0 + 16;
    // Q column tiles per wave: 8 latent (+ 1 rope with Q/K 576)
    constexpr int NQW = T::QK_DIM / 64;
    // first d of tile n
    auto col = [&](int n) { return n < 8 ? 128 * wave + 16 * n : 512 + 16 * wave; };
    // tail-block skip (tail_scan_put): dest >= 0 exactly for the valid slots, so dkv_partial runs
    // the blocks dq wrote
    {
        constexpr int NIDX = T::TOPK_MAX / 256;
        int dx[NIDX];
#pragma unroll
        for (int k = 0; k < NIDX; ++k)
            dx[k] = kargs.ptr_dest[(long)token * topk + min(tid + 256 * k, topk - 1)];
        tail_scan_put(dx, topk, s_last_block);
    }

    // LDS swizzles (gfx950 bank rules): Q staging row r keeps 32 B
    // unit u at u ^ ((r >> 1) & 3), dO staging row r at u ^ (r & 7), the output rows 8 B unit u at
    // u ^ (r & 15).  This makes the staging writes (ds_write_b128: 16 consecutive lanes), the
    // transposed reads (heads 4 lane_g + lane_m / 4 (+ 16)), the output writes (ds_write_b64: 16
    // keys) and the output reads (ds_read_b128) conflict-free, for any 16-aligned d.
    auto q_sw = [](int r, int byte) {
        return r * QROW + (((byte >> 5) ^ ((r >> 1) & 3)) << 5) + (byte & 31);
    };
    auto d_sw = [](int r, int byte) {
        return r * DROW + (((byte >> 5) ^ (r & 7)) << 5) + (byte & 31);
    };
    auto o_sw = [](int r, int byte) {
        return r * OROW + (((byte >> 3) ^ (r & 15)) << 3) + (byte & 7);
    };
    // F32 output rows (2304 B = 9 x 256 B): 16 B unit u at u ^ (r & 15) within its 256 B window:
    // the fp32 writes (ds_write_b128, 16 lanes = 16 rows) and the row reads (16 lanes = one 256 B
    // window) are conflict-free.
    constexpr int OROWF = T::QK_DIM * 4;
    static_assert(16 * OROWF == OUT, "F32 quarter staging must fill the output buffer");
    auto of_sw = [](int r, int byte) {
        return r * OROWF + (((byte >> 4) ^ (r & 15)) << 4) + (byte & 15);
    };

    // A = Q^T / dO^T [16 d x 32 heads] per head group; heads >= H are zero rows.  Q, then dO, of
    // one group go through the staging area; 8 lanes load one 128 B segment of a row.
    bf16x8_t q_frag[NG][NQW], do_frag[NG][8];
    const bf16_t* q_token = kargs.ptr_q + (long)token * kargs.q_token_stride;
    const bf16_t* do_token = kargs.ptr_do + (long)token * kargs.do_token_stride;
#pragma unroll
    for (int gr = 0; gr < NG; ++gr) {
        if (gr) __syncthreads();
        {
            // Q: lane group r stages head h, segments 0 .. 8
            const int r = tid / 8, cl = tid % 8, h = 32 * gr + r;
#pragma unroll
            for (int k = 0; k < T::ROW_LINES; ++k) {
                const int c = 8 * k + cl;
                bf16x8_t v =
                    (h < num_heads)
                        ? reinterpret_cast<const bf16x8_t*>(q_token + h * kargs.q_head_stride)[c]
                        : bf16x8_t{};
                *reinterpret_cast<OPUS_LDS_ADDR bf16x8_t*>(s_out + q_sw(r, c * 16)) = v;
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < NQW; ++n) {
            const int d = col(n) + 4 * (lane_m % 4);
            q_frag[gr][n] =
                join_tr(lds_tr_load(s_out + q_sw(r0, d * 2)), lds_tr_load(s_out + q_sw(r1, d * 2)));
        }
        __syncthreads();
        {
            // dO: 16 lanes stage segments 2 j, 2 j + 1
            const int hg = tid / 16, hf = (tid % 16) / 8, cl = tid % 8;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = (k % 2) * 16 + hg, h = 32 * gr + r, c = 8 * (2 * (k / 2) + hf) + cl;
                bf16x8_t v =
                    (h < num_heads)
                        ? reinterpret_cast<const bf16x8_t*>(do_token + h * kargs.do_head_stride)[c]
                        : bf16x8_t{};
                *reinterpret_cast<OPUS_LDS_ADDR bf16x8_t*>(s_out + d_sw(r, c * 16)) = v;
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int d = col(n) + 4 * (lane_m % 4);
            do_frag[gr][n] =
                join_tr(lds_tr_load(s_out + d_sw(r0, d * 2)), lds_tr_load(s_out + d_sw(r1, d * 2)));
        }
    }
    // the staging barriers ordered tail_scan_put
    const int nblk = tail_scan_get(s_last_block);
    auto mma = opus::make_mfma<bf16_t, bf16_t, fp32_t>(16_I, 16_I, 32_I);

    // The dS and P records of the HP heads: thread tid copies, for both tensors, the NJ 16-head
    // lines of quad tid / 16 (record (q, 16 j + tid % 16)): 16 consecutive threads move one 128 B
    // line (global load and ds_write_b64).
    const int rec_quad = tid / 16, rec_head = tid % 16;
    // two register sets (separate variables, so that they stay in registers)
    bf16x4_t rec_a[2 * NJ], rec_b[2 * NJ];
    // dest of slot tid % 64 (every wave loads the same 256 B; wave 0 keeps it)
    int dest_a, dest_b;
    auto fetch_set = [&](bf16x4_t(&pf)[2 * NJ], int& pd, int b) {
        const long base = record_offset(token, topk, b, rec_quad, rec_head, HP);
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            pf[j] = *reinterpret_cast<const bf16x4_t*>(kargs.ptr_ds + base + 64 * j);
            pf[NJ + j] = *reinterpret_cast<const bf16x4_t*>(kargs.ptr_p + base + 64 * j);
        }
        pd = kargs.ptr_dest[(long)token * topk + b * T::BLOCK_KEYS + lane];   // unconditional
    };
    auto store_set = [&](const bf16x4_t(&pf)[2 * NJ], const int& pd, int buf) {
        OPUS_LDS_ADDR char* dst = s_rec + buf * 2 * TILE + rec_quad * QS + rec_head * 8;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            *reinterpret_cast<OPUS_LDS_ADDR bf16x4_t*>(dst + 128 * j) = pf[j];
            *reinterpret_cast<OPUS_LDS_ADDR bf16x4_t*>(dst + TILE + 128 * j) = pf[NJ + j];
        }
        if (wave == 0) dest_smem[buf][lane] = pd;
    };
    auto fetch_tile = [&](auto sc, int b) {   // tile b into register set S
        if constexpr (decltype(sc)::value == 0) fetch_set(rec_a, dest_a, b);
        else fetch_set(rec_b, dest_b, b);
    };
    auto store_tile = [&](auto sc) {   // register set S into LDS tile buffer S
        if constexpr (decltype(sc)::value == 0) store_set(rec_a, dest_a, 0);
        else store_set(rec_b, dest_b, 1);
    };
    // one half: C'[d = col(n) + 4 lane_g + j][key = 16 m + lane_m], m in {2h, 2h + 1} -> s_out row
    // 16 (m - 2h) + lane_m. B = dS / P [32 heads x 16 keys] of group gr: records (quad 4 m + lane_m
    // % 4, heads 32 gr + r0 / r1) -> transposed reads; heads >= HP read heads 32 gr + r0 again
    // (finite, and their Q / dO rows are zero).
    auto compute_tile = [&](int h, int mm, const OPUS_LDS_ADDR char* sds) {   // key tile 2 h + mm
        const OPUS_LDS_ADDR char* sp = sds + TILE;
        {
            const int qo = (4 * (2 * h + mm) + lane_m % 4) * QS;
            bf16x8_t b_ds[NG], b_p[NG];
#pragma unroll
            for (int gr = 0; gr < NG; ++gr) {
                const int h0 = 32 * gr + r0, h1 = 32 * gr + 16 < HP ? 32 * gr + r1 : h0;
                b_ds[gr] = join_tr(lds_tr_load(sds + qo + h0 * 8), lds_tr_load(sds + qo + h1 * 8));
                b_p[gr] = join_tr(lds_tr_load(sp + qo + h0 * 8), lds_tr_load(sp + qo + h1 * 8));
            }
#pragma unroll
            for (int n = 0; n < NQW; ++n) {
                fp32x4_t c = mma(q_frag[0][n], b_ds[0], fp32x4_t{0.f, 0.f, 0.f, 0.f});
#pragma unroll
                for (int gr = 1; gr < NG; ++gr) c = mma(q_frag[gr][n], b_ds[gr], c);
                if (n < 8) {
#pragma unroll
                    for (int gr = 0; gr < NG; ++gr) c = mma(do_frag[gr][n], b_p[gr], c);
                }
                if constexpr (F32) {
                    *reinterpret_cast<OPUS_LDS_ADDR fp32x4_t*>(
                        s_out + of_sw(lane_m, (col(n) + 4 * lane_g) * 4)) = c;
                } else {
                    const bf16x4_t v = {(bf16_t)c[0], (bf16_t)c[1], (bf16_t)c[2], (bf16_t)c[3]};
                    *reinterpret_cast<OPUS_LDS_ADDR bf16x4_t*>(
                        s_out + o_sw(16 * mm + lane_m, (col(n) + 4 * lane_g) * 2)) = v;
                }
            }
        }
    };
    auto compute_half = [&](int h, const OPUS_LDS_ADDR char* sds) {
        compute_tile(h, 0, sds);   // one key tile at a time: B of NG groups is 8 NG VGPRs
        compute_tile(h, 1, sds);
    };
    // F32: slot row r (16 per quarter) goes to fp32 partial row dest (2304 B); 16 threads copy one
    // row, 16 B each per k.
    auto store_quarter = [&](int b, int h, int mm) {
        const int r = tid / 16, cl = tid % 16;
        const int dr = dest_smem[b & 1][h * HK + 16 * mm + r];
        const OPUS_LDS_ADDR char* src = s_out + r * OROWF + ((cl ^ (r & 15)) << 4);
        fp32x4_t ov[T::QK_DIM / 64];
#pragma unroll
        for (int k = 0; k < T::QK_DIM / 64; ++k)
            ov[k] = *reinterpret_cast<const OPUS_LDS_ADDR fp32x4_t*>(src + 256 * k);
        fp32x4_t* dst =
            reinterpret_cast<fp32x4_t*>(dr >= 0 ? (float*)kargs.ptr_partial + (long)dr * T::QK_DIM
                                                : (float*)kargs.ptr_trash + r * T::QK_DIM) +
            cl;
#pragma unroll
        for (int k = 0; k < T::QK_DIM / 64; ++k) {
            __builtin_nontemporal_store(ov[k], dst + 16 * k);
        }
    };
    // slot row r of the half goes to partial row dest (1152 B).  Lane group r = tid / 8 copies row
    // r, one 128 B line per k: logical 16 B chunk 8 k + tid % 8 is physical chunk 8 k + ((tid % 8)
    // ^ ((r & 15) >> 1)) (o_sw), with its two 8 B halves swapped when r is odd.
    auto store_half = [&](int b, int h) {
        const int r = tid / 8, cl = tid % 8;
        const OPUS_LDS_ADDR char* src = s_out + r * OROW + ((cl ^ ((r & 15) >> 1)) << 4);
        const int dr = dest_smem[b & 1][h * HK + r];
        const bool swap = r & 1;
        bf16x8_t ov[T::ROW_LINES];
#pragma unroll
        for (int k = 0; k < T::ROW_LINES; ++k) {
            const bf16x8_t v = *reinterpret_cast<const OPUS_LDS_ADDR bf16x8_t*>(src + 128 * k);
            ov[k] = swap ? __builtin_shufflevector(v, v, 4, 5, 6, 7, 0, 1, 2, 3) : v;
        }
        // invalid slots go to a trash row: no branch, so the waitcnt pass counts the 9 stores
        // exactly
        {
            bf16x8_t* dst = reinterpret_cast<bf16x8_t*>(
                                dr >= 0 ? (bf16_t*)kargs.ptr_partial + (long)dr * T::QK_DIM
                                        : (bf16_t*)kargs.ptr_trash + r * T::QK_DIM) +
                            cl;
#pragma unroll
            for (int k = 0; k < T::ROW_LINES; ++k) {
                // non-temporal: the partial rows then do not sit dirty in the MALL, whose
                // write-backs would mix into dkv_reduce's reads
                __builtin_nontemporal_store(ov[k], dst + 8 * k);
            }
        }
    };

    // Tile x is loaded into register set x % 2 at the top of iteration x - 2, ahead of that
    // iteration's 18 partial-row stores, and copied to LDS buffer x % 2 in iteration x - 1: its
    // loads get ~1.5 iterations to land behind the store traffic.  The waits for them are static
    // (the stores are unconditional).  The loop is entered with nothing pending (opus::s_waitcnt,
    // which the waitcnt pass sees), otherwise the compiler merges in the entry path and falls back
    // to vmcnt(0).
    using I0 = number<0>;
    using I1 = number<1>;
    fetch_tile(I0{}, 0);
    store_tile(I0{});
    fetch_tile(I1{}, nblk > 1 ? 1 : 0);
    opus::s_waitcnt_vmcnt(0_I);
    auto iteration = [&](auto sc, int b) {   // S = b % 2
        constexpr int S = decltype(sc)::value;
        // tile b visible; s_out free; LDS buffer S ^ 1 free
        __syncthreads();
        fetch_tile(sc, b + 2 < nblk ? b + 2 : nblk - 1);   // set S held tile b, already in LDS
        const OPUS_LDS_ADDR char* sds = s_rec + S * 2 * TILE;
        if constexpr (F32) {   // four 16-key quarters
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                compute_tile(qq / 2, qq % 2, sds);
                // tile b + 1 (clamped) into buffer S ^ 1
                if (qq == 3) store_tile(number < S ^ 1 > {});
                // quarter complete (last: tile b + 1 visible)
                __syncthreads();
                store_quarter(b, qq / 2, qq % 2);
                if (qq < 3) __syncthreads();   // s_out free
            }
        } else {
            compute_half(0, sds);
            __syncthreads();   // half 0 complete
            store_half(b, 0);
            __syncthreads();   // s_out free
            compute_half(1, sds);
            store_tile(number < S ^ 1 > {});   // tile b + 1 (clamped) into LDS buffer S ^ 1
            // half 1 complete; tile b + 1 visible
            __syncthreads();
            store_half(b, 1);
        }
    };
    int b = 0;
    for (; b + 1 < nblk; b += 2) {
        iteration(I0{}, b);
        iteration(I1{}, b + 1);
    }
    if (b < nblk) iteration(I0{}, b);
}

}   // namespace opus_sparse_mla_bwd::gfx950
