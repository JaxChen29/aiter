// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// dq (K1: delta, S / P / dP / dS, dQ; P and dS records out) on gfx1250, the algorithm of the gfx950
// kernel (sparse_mla_bwd_gfx950_dq.cuh) on wave32 WMMA, compiled stock: gfx1250 has 1024 VGPRs a
// wave, so the Q / dO fragments and the dQ accumulators stay in registers without pinning.  One
// CTA = one token x 64 heads (the two halves of 65..128 heads are two CTAs, dq_cta<true>), 4 waves
// of 32; wave w owns heads 16 w .. 16 w + 15.  NGR: the 16-head groups of the CTA that hold heads
// < H; waves of groups >= NGR (all padding heads) skip their S / dP, and nobody computes dQ of
// their groups.  With NGR <= 2 two waves share a group, wave w running the S / dP of group w / 2
// for the 16-key half w % 2 of each tile, so that twice the waves split the S / dP.
//
// S^T = K Q^T and dP^T = V dO^T (keys on M, heads on N): a lane holds 8 keys of one head, so P / dS
// need only per-lane LSE / delta, and the lane's 8 keys are one 16 B P / dS record
// (record_offset).  The K slots of S / dP stand for the dims 16 g .. 16 g + 15 of a 32-dim step,
// so a lane's K / Q / dO piece of a step is 32 contiguous bytes.  dQ: wave w owns column tiles x =
// 4 i + w of all heads; the A operand of head group G (dS, 16 heads x 32 keys; the S^T C layout is
// the dQ A layout) is what group G's S / dP wrote to the LDS exchange, the B operand (32 keys x 16
// columns) two transposed reads of the KV tile.
//
// KV rows are gathered straight into LDS by async copies (16 B a lane, 4 rows x 128 B an
// instruction, the immediate offset stepping both addresses through the row's lines), in 32-key
// tiles of rows padded to 16 B mod 256 B: conflict-free S / dP reads, and conflict-free dQ B reads
// with column tiles made of two 8-column blocks 64 columns apart (the 64 rope columns use adjacent
// blocks).
// Pipeline, iteration it: gather of tile it + KV_BUFS - 1, S / dP and softmax of tile it + 1 (dS to
// the exchange, P / dS records out), dQ of tile it (its WMMAs in iteration it + 1, see
// iteration).  Tile t sits in KV buffer t % KV_BUFS, its dS
// in exchange buffer t % 2.  One barrier per iteration, at the top: gather(it + 1) landed, dS(it)
// of every wave is in the exchange, nobody reads buffer (it - 1) % KV_BUFS any more.  gfx950 runs 3
// buffers; the 320 KB LDS of gfx1250 takes 5, so a gather has 3 iterations to land (a tile's gather
// is 18 async copies a wave, and ASYNCcnt counts 63).  The tail-block skip of gfx950 bounds the
// tiles.  With one wave per SIMD nothing hides LDS latency, and the stock scheduler issues each
// operand read right before its WMMA: the dQ operands of tile it are read at the top of the
// iteration, ahead of the S / dP of tile it + 1, and the S / dP K fragments K_AHEAD fragments ahead
// through a register ring, the steps fenced by sched_barrier.
#pragma once
#include "sparse_mla_bwd_gfx1250_common.cuh"

namespace opus_sparse_mla_bwd::gfx1250 {

template<class T>
struct dq_layout {
    static constexpr int PITCH = T::QK_DIM * 2 + 16;   // KV row in LDS: 16 B mod 256 B
    static constexpr int TILE = 32 * PITCH;
    static constexpr int KV_BUFS = 5;
    static constexpr int XCH = 4096;   // a dS exchange buffer: 4 head groups x 1 KB
    static constexpr int AUX = T::TOPK_MAX * 8 + 2 * XCH + 16;   // masks, rows, exchange, tail
    static constexpr int K_AHEAD = 16;   // K fragments read ahead of their WMMAs
};

template<class T, bool TWO_CTAS, int NGR>
__device__ __forceinline__ void dq_impl(const sparse_mla_bwd_dq_kargs& kargs, int token,
                                        int head0, char* kv_smem, char* aux_smem) {
    using LY = dq_layout<T>;
    constexpr int D = T::QK_DIM, QKS = T::QK_STEPS, NI = D / 64, NL = T::ROW_LINES;
    constexpr int P = LY::PITCH, TILE = LY::TILE, XCH = LY::XCH, NB = LY::KV_BUFS;
    constexpr int NIDX = T::TOPK_MAX / 128;
    OPUS_LDS_ADDR char* s_kv = (OPUS_LDS_ADDR char*)kv_smem;
    // key masks (the bits of 0.f or -inf), gather byte offsets, dS exchange, tail slots
    OPUS_LDS_ADDR int* s_mask = (OPUS_LDS_ADDR int*)aux_smem;
    OPUS_LDS_ADDR unsigned* s_row = (OPUS_LDS_ADDR unsigned*)(s_mask + T::TOPK_MAX);
    OPUS_LDS_ADDR char* s_xch = (OPUS_LDS_ADDR char*)(s_row + T::TOPK_MAX);
    OPUS_LDS_ADDR int* s_last = (OPUS_LDS_ADDR int*)(s_xch + 2 * XCH);

    const int tid = opus::thread_id_x(), lane = tid % WAVE, g = lane / 16, lm = lane % 16;
    const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE);
    // S / dP of the wave: head group grp, 16-key halves kh .. kh + NM - 1 of a tile
    constexpr int NM = NGR <= 2 ? 1 : 2;
    const int grp = NM == 1 ? wave / 2 : wave, kh = NM == 1 ? wave % 2 : 0;
    const int num_heads = kargs.num_heads, topk = kargs.topk, num_kv = kargs.num_kv;
    const int head = head0 + 16 * grp + lm;
    const bool head_valid = head < num_heads;
    const int rec_heads = TWO_CTAS ? record_heads(num_heads) : ((num_heads + 15) & ~15);
    const int* indices = kargs.ptr_indices + (long)token * topk;

    // ---- gather: lane piece 16 B (lane % 8) of a 128 B line of key 8 (lane / 8) + 4 h + wave ----
    // A slot outside [0, num_kv) gathers row 0 (async copies have no range check); its -inf mask
    // discards it.
    auto row_off = [&](int r) {
        return (unsigned)r < (unsigned)num_kv ? (unsigned)r * (unsigned)(D * 2) : 0u;
    };
    const int gkey = 8 * (lane / 8) + wave;
    const char* kv_lane = reinterpret_cast<const char*>(kargs.ptr_kv) + 16 * (lane % 8);
    const unsigned g_lds = lds_addr(kv_smem) + gkey * P + 16 * (lane % 8);
    auto gather = [&](int buf, unsigned ro0, unsigned ro1) {
        static_for<NL>([&](auto kc) {
            constexpr int k = decltype(kc)::value;
            async_copy16<128 * k>(kv_lane + ro0, g_lds + buf);
            async_copy16<128 * k>(kv_lane + ro1, g_lds + buf + 4 * P);
        });
    };
    gather(0, row_off(indices[gkey]), row_off(indices[gkey + 4]));
    gather(TILE, row_off(indices[32 + gkey]), row_off(indices[32 + gkey + 4]));

    // ---- prologue: Q / dO / O / LSE, masks, delta ----
    // heads >= H load zeros (buffer range check), so their S / dP / P / dS are zero
    const int head_row = head_valid ? head : 0;
    auto g_q = opus::make_gmem(kargs.ptr_q + (long)token * kargs.q_token_stride,
                               (unsigned)(((num_heads - 1) * kargs.q_head_stride + D) * 2));
    auto g_do = opus::make_gmem(kargs.ptr_do + (long)token * kargs.do_token_stride,
                                (unsigned)(((num_heads - 1) * kargs.do_head_stride + 512) * 2));
    auto g_o = opus::make_gmem(kargs.ptr_o + (long)token * kargs.o_token_stride,
                               (unsigned)(((num_heads - 1) * kargs.o_head_stride + 512) * 2));
    const int q_os = head_valid ? head * kargs.q_head_stride + 16 * g : OOB;
    const int do_os = head_valid ? head * kargs.do_head_stride + 16 * g : OOB;
    const int o_os = head_valid ? head * kargs.o_head_stride + 16 * g : OOB;
    bf16x16_t q_frag[QKS], do_frag[16];
    float delta = 0.f;
    static_for<16>([&](auto c) {
        constexpr int ks = decltype(c)::value;
        do_frag[ks] = join(g_do.template load<8>(do_os + 32 * ks),
                           g_do.template load<8>(do_os + 32 * ks + 8));
        const bf16x16_t ov =
            join(g_o.template load<8>(o_os + 32 * ks), g_o.template load<8>(o_os + 32 * ks + 8));
#pragma unroll
        for (int j = 0; j < 16; ++j) delta += (float)ov[j] * (float)do_frag[ks][j];
    });
    static_for<QKS>([&](auto c) {
        constexpr int ks = decltype(c)::value;
        q_frag[ks] =
            join(g_q.template load<8>(q_os + 32 * ks), g_q.template load<8>(q_os + 32 * ks + 8));
    });
    delta += opus::shfl(delta, lane ^ 16, WAVE);
    const float lse = kargs.ptr_lse[(long)token * kargs.lse_token_stride +
                                    (long)head_row * kargs.lse_head_stride];
    if (kargs.ptr_delta && g == 0 && kh == 0 && head_valid)
        kargs.ptr_delta[(long)token * num_heads + head] = delta;
    fp32x8_t acc[NGR][NI];
    static_for<NGR * NI>(
        [&](auto c) { acc[decltype(c)::value / NI][decltype(c)::value % NI] = fp32x8_t{}; });
    {
        int slots[NIDX];
#pragma unroll
        for (int k = 0; k < NIDX; ++k) {
            slots[k] = indices[min(tid + 128 * k, topk - 1)];
            // a slot outside [0, num_kv) is masked, as -1 (the CSR skips it too)
            if ((unsigned)slots[k] >= (unsigned)num_kv) slots[k] = -1;
        }
#pragma unroll
        for (int k = 0; k < NIDX; ++k)
            if (tid + 128 * k < topk) {
                s_mask[tid + 128 * k] = slots[k] < 0 ? (int)0xff800000u : 0;
                s_row[tid + 128 * k] = row_off(slots[k]);
            }
        tail_scan_put(slots, topk, s_last);
    }
    // exp2(S * scale_log2 + neg_lse): S of a masked key is -inf (its mask is the C operand of the
    // first S WMMA); neg_lse is clamped to FLT_MAX, so that -inf + neg_lse stays -inf when lse =
    // -inf
    const float neg_lse = opus::min(
        head_valid ? -lse * LOG2E : -opus::numeric_limits<float>::infinity(), 3.40282347e38f);
    const float scale_log2 = kargs.softmax_scale * LOG2E, scale = kargs.softmax_scale;
    const fp32x8_t neg_delta = {-delta, -delta, -delta, -delta, -delta, -delta, -delta, -delta};
    auto g_p = opus::make_gmem(kargs.ptr_p + (long)token * topk * rec_heads,
                               (unsigned)(topk * rec_heads * 2));
    auto g_ds = opus::make_gmem(kargs.ptr_ds + (long)token * topk * rec_heads,
                                (unsigned)(topk * rec_heads * 2));
    // lane part of a record offset (head, octet + g): the uniform part goes to SOFFSET
    const int rec_lane = head < rec_heads ? (head + g * rec_heads) * 8 : OOB;
    wait_lds();
    lds_barrier();   // masks, rows and tail slots in LDS
    const int num_tiles_run = 2 * tail_scan_get(s_last);

    // ---- S / dP and softmax of tile t (KV buffer buf): exchange and records; `between` runs
    // after the first K fragment reads are issued ----
    // K fragment f = NM ks + m: key 16 (kh + m) + lane % 16, dims 32 ks + 16 g .. + 15
    const OPUS_LDS_ADDR char* k_lane = s_kv + (16 * kh + lm) * P + 32 * g;
    auto sd_softmax = [&](int buf, int t, auto&& between) {
        constexpr int NF = NM * QKS, KA = LY::K_AHEAD;
        const bool active = NGR == 4 || grp < NGR;
        bf16x8_t p8[NM] = {}, d8[NM] = {};
        fp32x8_t s[NM], dp[NM];
        bf16x16_t kf[KA + 1];
        auto load_k = [&](auto fc) {
            constexpr int f = decltype(fc)::value;
            const OPUS_LDS_ADDR char* kp = k_lane + buf + (f % NM) * 16 * P + 64 * (f / NM);
            return join(lds_load16(kp), lds_load16(kp + 16));
        };
        if (active) {
            static_for<NM>([&](auto mc) {
                constexpr int m = decltype(mc)::value;
                const OPUS_LDS_ADDR int* mk = s_mask + 32 * t + 16 * (kh + m) + 8 * g;
                const i32x4_t m0 = *reinterpret_cast<const OPUS_LDS_ADDR i32x4_t*>(mk);
                const i32x4_t m1 = *reinterpret_cast<const OPUS_LDS_ADDR i32x4_t*>(mk + 4);
                s[m] = __builtin_bit_cast(fp32x8_t,
                                          __builtin_shufflevector(m0, m1, 0, 1, 2, 3, 4, 5, 6, 7));
                dp[m] = neg_delta;
            });
            static_for<KA>([&](auto fc) { kf[decltype(fc)::value] = load_k(fc); });
        }
        __builtin_amdgcn_sched_barrier(0);
        between();
        __builtin_amdgcn_sched_barrier(0);
        if (active) {
            static_for<NF>([&](auto fc) {
                constexpr int f = decltype(fc)::value, ks = f / NM, m = f % NM;
                if constexpr (f + KA < NF) kf[(f + KA) % (KA + 1)] = load_k(number<f + KA>{});
                __builtin_amdgcn_sched_barrier(0);
                s[m] = wmma(kf[f % (KA + 1)], q_frag[ks], s[m]);
                if constexpr (ks < 16) dp[m] = wmma(kf[f % (KA + 1)], do_frag[ks], dp[m]);
                __builtin_amdgcn_sched_barrier(0);
            });
            static_for<NM>([&](auto mc) {
                constexpr int m = decltype(mc)::value;
                fp32x8_t pv, dv;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    pv[j] = __builtin_amdgcn_exp2f(__builtin_fmaf(s[m][j], scale_log2, neg_lse));
                    dv[j] = pv[j] * dp[m][j] * scale;
                }
                p8[m] = to_bf16x8(pv);
                d8[m] = to_bf16x8(dv);
            });
        }
        OPUS_LDS_ADDR char* xw = s_xch + (t & 1) * XCH + grp * 1024 + kh * 512 + lane * 16;
        // records of keys 32 t + 16 h + 8 g .. (h = kh + m): octet (t % 2) * 4 + 2 h + g of block
        // t / 2
        static_for<NM>([&](auto mc) {
            constexpr int m = decltype(mc)::value;
            *reinterpret_cast<OPUS_LDS_ADDR bf16x8_t*>(xw + 512 * m) = d8[m];
            const int os = ((t >> 1) * 64 + ((t & 1) * 4 + 2 * (kh + m)) * 8) * rec_heads;
            g_p.template store<8>(p8[m], rec_lane, os);
            g_ds.template store<8>(d8[m], rec_lane, os);
        });
    };

    // ---- dQ of tile t (KV buffer buf) ----
    // B lanes: key 8 g + lane % 8 (+ 16), column block X (lane % 16 < 8) or its partner; latent
    // tile i < 8 of wave w is blocks X = 16 (i / 2) + 4 (i % 2) + w and X + 8, rope tile 8 is X =
    // 64 + 2 w and X + 1
    const int tr_row = (8 * g + lane % 8) * P, tr_hi = (lane / 8) % 2;
    const OPUS_LDS_ADDR char* tr_lat = s_kv + tr_row + 128 * tr_hi + 16 * wave;
    const OPUS_LDS_ADDR char* tr_rope = s_kv + tr_row + 16 * tr_hi + 1024 + 32 * wave;
    struct dq_ops {
        bf16x16_t a[NGR], b[NI];
    };
    auto dq_load = [&](int buf, int t, dq_ops& op) {
        __builtin_amdgcn_sched_barrier(0);
        const OPUS_LDS_ADDR char* xr = s_xch + (t & 1) * XCH + lane * 16;
        static_for<NGR>([&](auto gc) {
            const OPUS_LDS_ADDR char* xp = xr + decltype(gc)::value * 1024;
            op.a[decltype(gc)::value] = join(lds_load16(xp), lds_load16(xp + 512));
        });
        static_for<NI>([&](auto ic) {
            constexpr int i = decltype(ic)::value;
            const OPUS_LDS_ADDR char* bp =
                (i < 8 ? tr_lat + 256 * (i / 2) + 64 * (i % 2) : tr_rope) + buf;
            op.b[i] = join(lds_tr_load(bp), lds_tr_load(bp + 16 * P));
        });
        __builtin_amdgcn_sched_barrier(0);
    };
    auto dq_mma = [&](const dq_ops& op) {
        static_for<NI * NGR>([&](auto c) {
            constexpr int i = decltype(c)::value / NGR, G = decltype(c)::value % NGR;
            acc[G][i] = wmma(op.a[G], op.b[i], acc[G][i]);
        });
    };

    // ---- the tiles ----
    // at most NB - 2 tiles' gathers in flight; wait_gathers(k): all but the last k issued landed
    const int n = num_tiles_run;   // even: whole 64-key blocks
    auto wait_gathers = [&](int k) { wait_async_groups<2 * NL, NB - 3>(k); };
    auto gather_tile = [&](int t) {
        gather((t % NB) * TILE, s_row[32 * t + gkey], s_row[32 * t + gkey + 4]);
    };
    for (int t = 2; t < NB - 2 && t < n; ++t) gather_tile(t);
    wait_gathers(min(NB - 3, n - 1));   // tile 0 landed
    lds_barrier();
    if (NB - 2 < n) gather_tile(NB - 2);
    sd_softmax(0, 0, [] {});
    // KV buffer byte offsets of tiles it and it + 1; gather offsets of the next gather's rows, read
    // an iteration ahead
    int buf_dq = 0, buf_sd = TILE;
    unsigned g_row0 = s_row[32 * (NB - 1) + gkey], g_row1 = s_row[32 * (NB - 1) + gkey + 4];
    // Iteration it runs the dQ of tile it - 1 from op (read in iteration it - 1), then reads the
    // operands of tile it into op: right after the barrier those WMMAs cover the latency of the
    // first K reads, and the operand reads have the S / dP to land.
    dq_ops op;
    auto iteration = [&](int it, auto mma) {
        wait_gathers(n - 2 - it);   // tile it + 1 landed
        wait_lds();
        lds_barrier();
        const int tg = it + NB - 1;
        if (tg < n) gather((tg % NB) * TILE, g_row0, g_row1);
        sd_softmax(buf_sd, it + 1, [&] {
            if constexpr (decltype(mma)::value) dq_mma(op);
            dq_load(buf_dq, it, op);
        });
        g_row0 = s_row[32 * (tg + 1) + gkey];
        g_row1 = s_row[32 * (tg + 1) + gkey + 4];
        buf_dq = buf_sd;
        buf_sd = buf_sd == (NB - 1) * TILE ? 0 : buf_sd + TILE;
    };
    iteration(0, opus::bool_constant<false>{});
    for (int it = 1; it + 1 < n; ++it) iteration(it, opus::bool_constant<true>{});
    wait_lds();
    lds_barrier();   // dS of the last tile in the exchange
    dq_mma(op);
    dq_load(buf_dq, n - 1, op);
    dq_mma(op);

    // dQ: head group G, rows 8 g + j of the C tile; column l % 16 of tile i
    auto g_dq = opus::make_gmem(kargs.ptr_dq + (long)token * num_heads * D,
                                (unsigned)(num_heads * D * 2));
    static_for<NI>([&](auto ic) {
        constexpr int i = decltype(ic)::value;
        const int col = i < 8 ? 8 * (16 * (i / 2) + 4 * (i % 2) + wave) + lm + (lm < 8 ? 0 : 56)
                              : 8 * (64 + 2 * wave) + lm;
        static_for<NGR>([&](auto gc) {
            constexpr int G = decltype(gc)::value;
            const int hb = head0 + 16 * G + 8 * g;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                g_dq.template store<1>((bf16_t)acc[G][i][j],
                                       hb + j < num_heads ? (hb + j) * D + col : OOB);
        });
    });
}

// NGR: the real head groups of a CTA of a token's last 64 heads; with TWO_CTAS the first 64 heads
// are all real.
template<class T, bool TWO_CTAS, int NGR>
__global__ __launch_bounds__(128, 1) void dq_kernel(sparse_mla_bwd_dq_kargs kargs) {
    using LY = dq_layout<T>;
    __shared__ __attribute__((aligned(16))) char kv_smem[LY::KV_BUFS * LY::TILE];
    __shared__ __attribute__((aligned(16))) char aux_smem[LY::AUX];
    int token, head0;
    if (!dq_cta<TWO_CTAS>(kargs.num_tokens, token, head0)) return;
    if (TWO_CTAS && NGR < 4 && head0 == 0)
        dq_impl<T, TWO_CTAS, 4>(kargs, token, head0, kv_smem, aux_smem);
    else dq_impl<T, TWO_CTAS, NGR>(kargs, token, head0, kv_smem, aux_smem);
}

}   // namespace opus_sparse_mla_bwd::gfx1250
