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
// tiles; the gathers past the last tile copy row 0 into buffers nobody reads, so that every
// iteration issues one and the gather wait is a constant.
// Issue order of an iteration, fixed by sched_barrier: one burst of reads (the masks, the first
// group of K fragments, the gather), the dQ WMMAs of tile it - 1, then the S / dP chains of tile
// it + 1 (16-key half 0 before half 1) in groups of KG K fragments, each group opened by a burst
// with the next group's K fragments and a share of the dQ operands of tile it; the softmax of half
// 0 runs between the WMMAs of half 1.  An LDS read or async copy issued right after a WMMA waits
// about 30 clk (ATT), reads after reads 2-4 clk: so the reads go in bursts, and a group's reads go
// to the K ring half that the previous group's WMMAs just read.
#pragma once
#include "sparse_mla_bwd_gfx1250_common.cuh"

namespace opus_sparse_mla_bwd::gfx1250 {

template<class T, bool UNION>
struct dq_layout {
    static constexpr int PITCH = T::QK_DIM * 2 + 16;   // KV row in LDS: 16 B mod 256 B
    static constexpr int TILE = 32 * PITCH;
    static constexpr int KV_BUFS = 5;
    static constexpr int XCH = 4096;   // a dS exchange buffer: 4 head groups x 1 KB
    // the top-k in LDS: a token's mask words and gather offsets, or a union list of up to CAP
    // entries as raw indices and token bits; then the exchange and the tail slots
    static constexpr int CAP = UNION ? 8 * T::TOPK_MAX : T::TOPK_MAX;
    static constexpr int AUX = CAP * (UNION ? 5 : 8) + 2 * XCH + 16;
    static constexpr int KG = 6;   // K fragments per group of the S / dP chains (QK_STEPS / 3)
};

template<class T, bool TWO_CTAS, int NGR, bool UNION>
__device__ __forceinline__ void dq_impl(const sparse_mla_bwd_dq_kargs& kargs,
                                        const dq_union_args& uargs, int token, int head0,
                                        char* kv_smem, char* aux_smem) {
    using LY = dq_layout<T, UNION>;
    constexpr int D = T::QK_DIM, QKS = T::QK_STEPS, NI = D / 64, NL = T::ROW_LINES;
    constexpr int P = LY::PITCH, TILE = LY::TILE, XCH = LY::XCH, NB = LY::KV_BUFS;
    constexpr int NIDX = T::TOPK_MAX / 128;
    OPUS_LDS_ADDR char* s_kv = (OPUS_LDS_ADDR char*)kv_smem;
    // key masks (the bits of 0.f or -inf) and gather byte offsets; union items: raw indices (in
    // s_mask) and token bits (s_um)
    OPUS_LDS_ADDR int* s_mask = (OPUS_LDS_ADDR int*)aux_smem;
    OPUS_LDS_ADDR unsigned* s_row = (OPUS_LDS_ADDR unsigned*)(s_mask + LY::CAP);
    const OPUS_LDS_ADDR unsigned char* s_um = (OPUS_LDS_ADDR unsigned char*)(s_mask + LY::CAP);
    OPUS_LDS_ADDR char* s_xch = (OPUS_LDS_ADDR char*)aux_smem + LY::CAP * (UNION ? 5 : 8);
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
    const int tok = UNION ? head / uargs.tok_heads : 0;   // the lane's token in a union item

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
    int num_tiles_run;
    if constexpr (UNION) {
        // the list (whole 64-key blocks, -1 and no token bits past its length) into LDS
        num_tiles_run = max(2, 2 * ((uargs.ptr_ulen[token] + 63) / 64));
        const char* gi = reinterpret_cast<const char*>(indices);
        const char* gm = reinterpret_cast<const char*>(uargs.ptr_umask + (long)token * topk);
        const unsigned li = lds_addr(aux_smem), lm8 = li + LY::CAP * 4;
        for (int b = 16 * tid; b < 128 * num_tiles_run; b += 2048) async_copy16(gi + b, li + b);
        for (int b = 16 * tid; b < 32 * num_tiles_run; b += 2048) async_copy16(gm + b, lm8 + b);
        wait_async<0>();
    } else {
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
    if constexpr (!UNION) num_tiles_run = 2 * tail_scan_get(s_last);

    // ---- operands ----
    // K fragment f of a tile (half m = f / QKS first, then k-step ks = f % QKS): key 16 (kh + m) +
    // lane % 16, dims 32 ks + 16 g .. + 15
    constexpr int NF = NM * QKS, KG = LY::KG, NKG = (NF + KG - 1) / KG;
    constexpr int NQ = NI * NGR, NPC = NGR + NI, NCP = 2 * NL;
    const OPUS_LDS_ADDR char* k_lane = s_kv + (16 * kh + lm) * P + 32 * g;
    auto load_k = [&](int buf, auto fc) {
        constexpr int f = decltype(fc)::value;
        const OPUS_LDS_ADDR char* kp = k_lane + buf + (f / QKS) * 16 * P + 64 * (f % QKS);
        return join(lds_load16(kp), lds_load16(kp + 16));
    };
    // dQ operands of tile t (KV buffer buf), piece c: c < NGR the A operand of head group c (the
    // exchange), else the B operand of column tile i = c - NGR.  B lanes: key 8 g + lane % 8
    // (+ 16), column block X (lane % 16 < 8) or its partner; latent tile i < 8 of wave w is blocks
    // X = 16 (i / 2) + 4 (i % 2) + w and X + 8, rope tile 8 is X = 64 + 2 w and X + 1
    const int tr_row = (8 * g + lane % 8) * P, tr_hi = (lane / 8) % 2;
    const OPUS_LDS_ADDR char* tr_lat = s_kv + tr_row + 128 * tr_hi + 16 * wave;
    const OPUS_LDS_ADDR char* tr_rope = s_kv + tr_row + 16 * tr_hi + 1024 + 32 * wave;
    struct dq_ops {
        bf16x16_t a[NGR], b[NI];
    };
    auto dq_piece = [&](int buf, int t, dq_ops& op, auto cc) {
        constexpr int c = decltype(cc)::value;
        if constexpr (c < NGR) {
            const OPUS_LDS_ADDR char* xp = s_xch + (t & 1) * XCH + lane * 16 + c * 1024;
            op.a[c] = join(lds_load16(xp), lds_load16(xp + 512));
        } else {
            constexpr int i = c - NGR;
            const OPUS_LDS_ADDR char* bp =
                (i < 8 ? tr_lat + 256 * (i / 2) + 64 * (i % 2) : tr_rope) + buf;
            op.b[i] = join(lds_tr_load(bp), lds_tr_load(bp + 16 * P));
        }
    };
    auto dq_wmma = [&](const dq_ops& op, auto cc) {
        constexpr int i = decltype(cc)::value / NGR, G = decltype(cc)::value % NGR;
        acc[G][i] = wmma(op.a[G], op.b[i], acc[G][i]);
    };
    // async copy c of a tile's gather into KV buffer buf: line c % NL of key gkey (c < NL, row
    // offset ro0) or gkey + 4 (ro1)
    auto gather_copy = [&](int buf, unsigned ro0, unsigned ro1, auto cc) {
        constexpr int c = decltype(cc)::value;
        async_copy16<128 * (c % NL)>(kv_lane + (c < NL ? ro0 : ro1),
                                     g_lds + buf + (c < NL ? 0 : 4 * P));
    };

    // ---- one tile's S / dP and softmax (tile t, KV buffer buf; exchange and records), the dQ
    // WMMAs of op before them (MMA), the dQ operands of tile tq read into op between them (LOADQ),
    // the gather into buffer bg between the dQ WMMAs (GATHER); ACT: the wave has S / dP ----
    auto tile_step = [&](auto act, auto mma, auto loadq, auto gat, int buf, int t, int bq, int tq,
                         dq_ops& op, int bg, unsigned ro0, unsigned ro1) {
        constexpr bool ACT = decltype(act)::value, MMA = decltype(mma)::value;
        constexpr bool LOADQ = decltype(loadq)::value, GATHER = decltype(gat)::value;
        bf16x8_t p8[NM] = {}, d8[NM] = {};
        fp32x8_t s[NM], dp[NM], pv0, dv0;
        bf16x16_t kf[2 * KG];   // K ring: group k in half k % 2
        auto load_group = [&](auto kc) {
            constexpr int k = decltype(kc)::value;
            static_for<KG>([&](auto ic) {
                constexpr int f = k * KG + decltype(ic)::value;
                if constexpr (f < NF) kf[f % (2 * KG)] = load_k(buf, number<f>{});
            });
        };
        // the burst before the dQ WMMAs: masks, K group 0, gather
        if constexpr (ACT) {
            static_for<NM>([&](auto mc) {
                constexpr int m = decltype(mc)::value;
                const int k0 = 32 * t + 16 * (kh + m) + 8 * g;
                if constexpr (UNION) {
                    // key k0 + j is masked for the lane's row unless bit tok of its byte is set
                    const unsigned u[2] = {
                        *reinterpret_cast<const OPUS_LDS_ADDR unsigned*>(s_um + k0),
                        *reinterpret_cast<const OPUS_LDS_ADDR unsigned*>(s_um + k0 + 4)};
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        s[m][j] = __builtin_bit_cast(
                            float, __builtin_amdgcn_ubfe(u[j / 4], 8 * (j % 4) + tok, 1)
                                       ? 0u
                                       : 0xff800000u);
                } else {
                    const OPUS_LDS_ADDR int* mk = s_mask + k0;
                    const i32x4_t m0 = *reinterpret_cast<const OPUS_LDS_ADDR i32x4_t*>(mk);
                    const i32x4_t m1 = *reinterpret_cast<const OPUS_LDS_ADDR i32x4_t*>(mk + 4);
                    s[m] = __builtin_bit_cast(
                        fp32x8_t, __builtin_shufflevector(m0, m1, 0, 1, 2, 3, 4, 5, 6, 7));
                }
                dp[m] = neg_delta;
            });
            load_group(number<0>{});
        }
        if constexpr (GATHER) static_for<NCP>([&](auto cc) { gather_copy(bg, ro0, ro1, cc); });
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (MMA) static_for<NQ>([&](auto c) { dq_wmma(op, c); });
        __builtin_amdgcn_sched_barrier(0);
        // the chains, fragment f; group k opens with a burst: K group k + 1 and the dQ operand
        // pieces c with c NKG / NPC = k; with NM = 2 the softmax of half 0 (element e before
        // fragment QKS + 1 + 2 e, packed before NF - 1)
        static_for<NF>([&](auto fc) {
            constexpr int f = decltype(fc)::value, m = f / QKS, ks = f % QKS, k = f / KG;
            constexpr int e = (f - QKS - 1) / 2;
            if constexpr (f % KG == 0) {
                if constexpr (ACT && k + 1 < NKG) load_group(number<k + 1>{});
                if constexpr (LOADQ)
                    static_for<NPC>([&](auto cc) {
                        if constexpr (decltype(cc)::value * NKG / NPC == k)
                            dq_piece(bq, tq, op, cc);
                    });
                __builtin_amdgcn_sched_barrier(0);
            }
            if constexpr (ACT && NM == 2 && f > QKS && (f - QKS - 1) % 2 == 0 && e < 8) {
                pv0[e] = __builtin_amdgcn_exp2f(__builtin_fmaf(s[0][e], scale_log2, neg_lse));
                dv0[e] = pv0[e] * dp[0][e] * scale;
            }
            if constexpr (ACT && NM == 2 && f == NF - 1) {
                p8[0] = to_bf16x8(pv0);
                d8[0] = to_bf16x8(dv0);
            }
            if constexpr (ACT) {
                s[m] = wmma(kf[f % (2 * KG)], q_frag[ks], s[m]);
                if constexpr (ks < 16) dp[m] = wmma(kf[f % (2 * KG)], do_frag[ks], dp[m]);
            }
            __builtin_amdgcn_sched_barrier(0);
        });
        if constexpr (ACT) {
            constexpr int m = NM - 1;
            fp32x8_t pv, dv;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                pv[j] = __builtin_amdgcn_exp2f(__builtin_fmaf(s[m][j], scale_log2, neg_lse));
                dv[j] = pv[j] * dp[m][j] * scale;
            }
            p8[m] = to_bf16x8(pv);
            d8[m] = to_bf16x8(dv);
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
    // ---- the tiles (ACT: the wave has S / dP; a branch per tile would join two register
    // assignments of op and acc, so each kind of wave runs its own loop) ----
    // NB - 2 tiles' gathers in flight: all but the last NB - 3 issued have landed
    const int n = num_tiles_run;   // even: whole 64-key blocks
    auto row_at = [&](int t, int k) {
        if constexpr (UNION) return t < n ? row_off(s_mask[32 * t + k]) : 0u;
        else return t < n ? s_row[32 * t + k] : 0u;
    };
    auto tiles = [&](auto act) {
        const opus::bool_constant<false> no;
        const opus::bool_constant<true> yes;
        for (int t = 2; t < NB - 2; ++t)
            gather((t % NB) * TILE, row_at(t, gkey), row_at(t, gkey + 4));
        wait_async<NCP * (NB - 3)>();   // tile 0 landed
        lds_barrier();
        gather((NB - 2) * TILE, row_at(NB - 2, gkey), row_at(NB - 2, gkey + 4));
        dq_ops op;
        tile_step(act, no, no, no, 0, 0, 0, 0, op, 0, 0u, 0u);
        // KV buffer byte offsets of tiles it and it + 1; row offsets of the next gather, read an
        // iteration ahead
        int buf_dq = 0, buf_sd = TILE;
        unsigned g_row0 = row_at(NB - 1, gkey), g_row1 = row_at(NB - 1, gkey + 4);
        // iteration it: the dQ WMMAs of tile it - 1 from op (read in iteration it - 1), S / dP of
        // tile it + 1, the operands of tile it into op
        auto iteration = [&](int it, auto mma) {
            wait_async<NCP * (NB - 3)>();   // tile it + 1 landed
            wait_lds();
            lds_barrier();
            const int tg = it + NB - 1;
            tile_step(act, mma, yes, yes, buf_sd, it + 1, buf_dq, it, op, (tg % NB) * TILE,
                      g_row0, g_row1);
            g_row0 = row_at(tg + 1, gkey);
            g_row1 = row_at(tg + 1, gkey + 4);
            buf_dq = buf_sd;
            buf_sd = buf_sd == (NB - 1) * TILE ? 0 : buf_sd + TILE;
        };
        iteration(0, no);
        for (int it = 1; it + 1 < n; ++it) iteration(it, yes);
        wait_async<0>();   // the gathers past the last tile
        wait_lds();
        lds_barrier();   // dS of the last tile in the exchange
        static_for<NQ>([&](auto c) { dq_wmma(op, c); });
        static_for<NPC>([&](auto c) { dq_piece(buf_dq, n - 1, op, c); });
        static_for<NQ>([&](auto c) { dq_wmma(op, c); });
    };
    if (NGR == 4 || grp < NGR) tiles(opus::bool_constant<true>{});
    else tiles(opus::bool_constant<false>{});

    // dQ: head group G, rows 8 g + j of the C tile; column l % 16 of tile i
    // A WMMA with B = I transposes a C tile (as A, lane l's 8 values are row l % 16, the tile
    // column, over the K slots of the heads 8 g ..): lane l gets the tile columns 8 g .. 8 g + 7 of
    // head 16 G + l % 16, 8 consecutive dims, stored as 16 B (exact: dQ is bf16 anyway).  A store
    // whose data or offset registers are rewritten behind it waits for it to read them
    // (s_wait_xcnt), which serialized the stores: so all the transposes come first, and the stores
    // take a lane offset per head group and tile kind, the tile's part an immediate.
    auto g_dq = opus::make_gmem(kargs.ptr_dq + (long)token * num_heads * D,
                                (unsigned)(num_heads * D * 2));
    bf16x16_t ident{};
#pragma unroll
    for (int j = 0; j < 8; ++j) ident[j] = (bf16_t)(8 * g + j == lm ? 1.f : 0.f);
    bf16x8_t dq[NI][NGR];
    static_for<NI * NGR>([&](auto c) {
        constexpr int i = decltype(c)::value / NGR, G = decltype(c)::value % NGR;
        bf16x16_t a{};
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = (bf16_t)acc[G][i][j];
        dq[i][G] = to_bf16x8(wmma(a, ident, fp32x8_t{}));
    });
    int os_lat[NGR], os_rope[NGR];
    static_for<NGR>([&](auto gc) {
        constexpr int G = decltype(gc)::value;
        const int h = head0 + 16 * G + lm;
        os_lat[G] = h < num_heads ? h * D + 64 * g + 8 * wave : OOB;
        os_rope[G] = h < num_heads ? h * D + 512 + 16 * wave + 8 * g : OOB;
    });
    __builtin_amdgcn_sched_barrier(0);
    static_for<NI * NGR>([&](auto c) {
        constexpr int i = decltype(c)::value / NGR, G = decltype(c)::value % NGR;
        if constexpr (i < 8)
            g_dq.template store<8>(dq[i][G], os_lat[G] + 8 * (16 * (i / 2) + 4 * (i % 2)));
        else g_dq.template store<8>(dq[i][G], os_rope[G]);
    });
}

// NGR: the real head groups of a CTA of a token's last 64 heads; with TWO_CTAS the first 64 heads
// are all real.  UNION: a CTA is a union item (uargs).
template<class T, bool TWO_CTAS, int NGR, bool UNION>
__global__ __launch_bounds__(128, 1) void dq_kernel(sparse_mla_bwd_dq_kargs kargs,
                                                    dq_union_args uargs) {
    using LY = dq_layout<T, UNION>;
    __shared__ __attribute__((aligned(16))) char kv_smem[LY::KV_BUFS * LY::TILE];
    __shared__ __attribute__((aligned(16))) char aux_smem[LY::AUX];
    int token, head0;
    if (!dq_cta<TWO_CTAS>(kargs.num_tokens, token, head0)) return;
    if (TWO_CTAS && NGR < 4 && head0 == 0)
        dq_impl<T, TWO_CTAS, 4, UNION>(kargs, uargs, token, head0, kv_smem, aux_smem);
    else dq_impl<T, TWO_CTAS, NGR, UNION>(kargs, uargs, token, head0, kv_smem, aux_smem);
}

}   // namespace opus_sparse_mla_bwd::gfx1250
