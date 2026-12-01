// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// dq (K1: delta, S / P / dP / dS, dQ; P and dS records out) with register pinning: built only into
// the code object (sparse_mla_bwd_gfx950_pin.cu, amdgpu-named-reg-pin-std LLVM).  One CTA = one
// token x 64 heads (all heads up to 64; the two halves of 65..128 heads are two CTAs,
// dq_cta<true>), 4 waves.  The instruction stream follows a constexpr slot plan
// (sparse_mla_bwd_gfx950_dq_plan.cuh): a slot is s_waitcnt, MFMA, DS ops, VMEM / SALU, VALU, sized
// to the gfx950 issue budget, and the address math of an iteration is done before its barrier, so
// the first MFMA follows the barrier directly.
//
// S^T = K Q^T and dP^T = V dO^T (swap-AB form: keys on M, heads on N), so the head is the C column
// and P / dS need only per-lane LSE / delta; delta = rowsum(O * dO) is computed in the prologue. KV
// rows are gathered straight into LDS (buffer_load ... lds) in 32-key tiles (sparse_mla_bwd_traits,
// kv_lds_offset): each gather instruction reads 8 rows x one 128 B line (coalesced), and the brick
// pad makes the S / dP ds_read_b128 and the dQ ds_read_b64_tr_b16 conflict-free.  P and dS (dS
// times softmax_scale) are written as bf16 records (record_offset): each lane's 4 keys of one head
// are one 8 B record, and 16 lanes write one 128 B line.
//
// Data per wave w (heads 16 w .. 16 w + 15 for S / dP / softmax):
//   S / dP of a 32-key tile: 68 MFMAs (576; 64 at 512), K fragments (ds_read_b128) shared by S and
//   dP. dQ: wave w owns column tiles x = 4 i + w (i = 0..8) of ALL 64 heads.  Relative head group r
//   = 0..3 is heads 16 ((w + r) % 4) ..; its A operand (dS, 16 heads x 32 keys) is this wave's own
//   dS for r = 0 (registers) and the dS that wave (w + r) % 4 wrote to the LDS exchange for r > 0.
//   So each wave reads only its 9 B tiles of the KV tile (18 tr reads instead of 72) plus 3
//   exchange reads.
// Pipeline, iteration it: S / dP of tile it + 1, softmax of tile it + 1 (dS to the exchange, P / dS
// records out), dQ of tile it, gather of tile it + 2.  Tile t sits in KV buffer t % 3.  One barrier
// per iteration, at the top: gather(it + 1) landed, dS(it) of every wave is in the exchange, nobody
// reads buffer (it + 2) % 3 any more. Slots: 6 dQ slots first (r = 0, B fragments read in the
// previous iteration: they hide the top), then the 68 S / dP MFMAs, m-tile 0 first, with 11 dQ
// spread in, then 19 dQ.  The softmax of m-tile m runs right after its chain. Every MFMA writes a
// pinned register, so no pass moves it out of its slot. LDS: the KV tiles and the rest (masks,
// exchange) are two __shared__ arrays, and the LDS pointers are address-space casts of them (not
// integer round trips), so the LDS accesses keep the alias scope of their array.  The LDS reads /
// writes are compiler-visible (builtin tr reads, plain loads / stores) and the slot plan's waits
// are opus::s_waitcnt: the waitcnt pass sees them and adds nothing where they suffice.  The gather
// DMAs are opus async_load: its LDS pointer goes through an integer (no alias scope, so the scoped
// LDS reads do not wait for it; the plan's vmcnt waits do), the compiler places M0; the row load is
// a plain opus buffer load. Padding waves (all 16 heads >= H) run a separate instance (PADW,
// dq_padw_body).
#pragma once
#include "sparse_mla_bwd_gfx950_common.cuh"
#include "sparse_mla_bwd_gfx950_dq_plan.cuh"

namespace opus_sparse_mla_bwd::gfx950 {

// PADW: this wave's 16 heads are all padding (head0 + 16 w >= H; dq_padw_body instantiates it for
// those waves only). It keeps the gather DMAs, the index / mask work, the barriers, its dQ column
// tiles of the other waves' heads and the exchange / record writes (zeros); it drops the Q / dO / O
// / LSE loads and delta, the S / dP MFMAs and their K reads, the softmax, and the dQ MFMAs of its
// own (padding) heads.
template<class T, bool TWO_CTAS = false, bool PADW = false>
__device__ __forceinline__ void dq_impl(const sparse_mla_bwd_dq_kargs& kargs, char* kv_smem,
                                        char* aux_smem) {
    using namespace dq_sched;
    using SL = dq_slots<T::QK_DIM>;
    constexpr int NI = SL::NI, NQP = SL::NQP, NDMA = SL::NDMA;
    static_assert(dq_plan<T::QK_DIM, true, PADW>{}.ok() && dq_plan<T::QK_DIM, false, PADW>{}.ok(),
                  "dq: slot plan");
    constexpr int XCH = 4096;   // a dS exchange buffer: 4 waves x 1 KB
    OPUS_LDS_ADDR char* s_kv = (OPUS_LDS_ADDR char*)kv_smem;     // 3 KV buffers
    OPUS_LDS_ADDR char* s_aux = (OPUS_LDS_ADDR char*)aux_smem;   // masks, exchange, tail slot
    OPUS_LDS_ADDR int* s_mask = (OPUS_LDS_ADDR int*)s_aux;
    OPUS_LDS_ADDR char* s_xch = s_aux + T::TOPK_MAX * 4;
    // tail_scan_put / get
    OPUS_LDS_ADDR int* s_last_block = (OPUS_LDS_ADDR int*)(s_xch + 2 * XCH);

    int token, head0;   // TWO_CTAS: two CTAs of 64 heads per token (dq_cta)
    if (!dq_cta<TWO_CTAS>(kargs.num_tokens, token, head0)) return;
    const int wave = __builtin_amdgcn_readfirstlane(opus::thread_id_x() / 64),
              lane = opus::thread_id_x() % 64, lane_g = lane / 16, lane_m = lane % 16;
    const int head = head0 + 16 * wave + lane_m;
    const bool head_valid = head < kargs.num_heads;
    // TWO_CTAS: records of 96 or 128 heads
    const int rec_heads = TWO_CTAS ? record_heads(kargs.num_heads) : ((kargs.num_heads + 15) & ~15);
    const int num_heads = kargs.num_heads, topk = kargs.topk, num_tiles = topk / T::TILE_KEYS;
    const float scale_log2 = kargs.softmax_scale * LOG2E;
    using regs = dq_regs;
    static_assert(regs::on, "dq_body needs register pinning (sparse_mla_bwd_gfx950_pin.cu)");
    auto mma = opus::make_mfma<bf16_t, bf16_t, fp32_t>(16_I, 16_I, 32_I);

    auto g_kv = opus::make_gmem(kargs.ptr_kv, (unsigned)((long)kargs.num_kv * T::QK_DIM * 2));
    // the same rows as bytes, for the loop's gather DMAs: their offsets are bytes (the OOB bit is
    // bit 30)
    auto g_kv_bytes = opus::make_gmem(reinterpret_cast<const opus::u8_t*>(kargs.ptr_kv),
                                      (unsigned)((long)kargs.num_kv * T::QK_DIM * 2));
    const int* indices = kargs.ptr_indices + (long)token * topk;
    const int gather_key = 4 * (lane / 8) + wave;
    constexpr int OOB = 0x40000000;
    auto gather_inst = [&](int buf, auto kc, int voff) {
        constexpr int k = decltype(kc)::value;
        g_kv.template async_load<8>(kv_smem + buf + k * T::LINE_BYTES + wave * T::BRICK_BYTES, voff,
                                    k * 64);
    };
    const int lane_elem = (lane % 8) * 8;
    const int lane_byte = (lane % 8) * 16;
    // byte offset of the lane's 16 B of row max(r, 0): full-rate 24-bit multiply.  The host keeps
    // the KV rows under 4 GiB (num_kv * QK_DIM * 2 < 2^32, so num_kv < 2^24); a masked slot's row
    // (>= num_kv, or wrapped by the mask) loads real rows or zeros, and its -inf mask discards them
    auto gather_voff_bytes = [&](int r) {
        const int rr = r >= 0 ? r : 0;   // the mask makes it v_mul_u32_u24
        return (int)((unsigned)(rr & 0xffffff) * (unsigned)(T::QK_DIM * 2) + (unsigned)lane_byte);
    };
    // the loop's row loads: OOB-safe buffer loads (0 past the token's indices)
    auto g_idx = opus::make_gmem(indices, (unsigned)(topk * 4));
    // max(r, 0) * QK_DIM + lane_elem with a full-rate 24-bit multiply
    auto gather_voff = [&](int r) {
        const int rr = r >= 0 ? r : 0;
        return (int)((unsigned)(rr & 0xffffff) * (unsigned)T::QK_DIM + (unsigned)lane_elem);
    };

    // ---- prologue: tile 0 gathered first, then Q / dO / O / LSE / indices ----
    const int gather_row1 =
        indices[T::TILE_KEYS + gather_key];   // gather row of tile 1 (iteration -1)
    {
        int voff0 = gather_voff(indices[gather_key]);
        // buffer 0; the tie per DMA keeps the DMAs in source order with the loads around them
        static_for<T::ROW_LINES>([&](auto kc) {
            tie_reg(voff0);
            gather_inst(0, kc, voff0);
        });
    }
    bf16x8_t q_frag[T::QK_STEPS], do_frag[16];
    float delta = 0.f;
    const int head_row = head_valid ? head : 0;
    // Q of heads >= H loads zeros (buffer OOB: no memory access), so every MFMA of a padding head
    // has a zero operand: less power, so a higher clock under the power cap.  Their P / dS are
    // forced to zero anyway.
    auto g_q = opus::make_gmem(kargs.ptr_q + (long)token * kargs.q_token_stride,
                               (unsigned)(((num_heads - 1) * kargs.q_head_stride + T::QK_DIM) * 2));
    const int q_os = head_valid ? head * kargs.q_head_stride + 8 * lane_g : 0x40000000;
    auto q_load = [&](int c) { return g_q.template load<8>(q_os + 8 * c); };
    // prologue order: mask idx, LSE, dO / O, Q loads; dQ zeroing while they fly; masks; delta
    float lse;
    {
        const bf16x8_t* dp =
            reinterpret_cast<const bf16x8_t*>(kargs.ptr_do + (long)token * kargs.do_token_stride +
                                              head_row * kargs.do_head_stride) +
            lane_g;
        const bf16x8_t* op =
            reinterpret_cast<const bf16x8_t*>(kargs.ptr_o + (long)token * kargs.o_token_stride +
                                              head_row * kargs.o_head_stride) +
            lane_g;
        bf16x8_t dv[16], ov[16];
        constexpr int NIDX = T::TOPK_MAX / 256;
        int slots[NIDX];
#pragma unroll
        for (int k = 0; k < NIDX; ++k)
            slots[k] = indices[min(opus::thread_id_x() + 256 * k, topk - 1)];
        if constexpr (!PADW) {
            lse = kargs.ptr_lse[(long)token * kargs.lse_token_stride +
                                (long)head_row * kargs.lse_head_stride];
            static_for<16>([&](auto c) {
                dv[decltype(c)::value] = dp[4 * decltype(c)::value];
                ov[decltype(c)::value] = op[4 * decltype(c)::value];
            });
            // dO / O issue before Q (VMEM completes in issue order), so that delta waits for them
            // only
            __builtin_amdgcn_sched_barrier(0);
            static_for<T::QK_STEPS>([&](auto c) {
                q_frag[decltype(c)::value] =
                    regs::template pin_q<decltype(c)::value>(q_load(4 * decltype(c)::value));
            });
        } else {
            lse = 0.f;
        }
        __builtin_amdgcn_sched_barrier(0);
        // in the shadow of the loads (VMEM completes in issue order): dQ accumulators, then the
        // masks (oldest loads)
        static_for<T::DQ_TILES>([&](auto c) {
            regs::template write_acc<decltype(c)::value>(fp32x4_t{0.f, 0.f, 0.f, 0.f});
        });
        __builtin_amdgcn_sched_barrier(0);
        // a slot outside [0, num_kv) is masked, as -1 (the CSR skips it too)
#pragma unroll
        for (int k = 0; k < NIDX; ++k)
            if ((unsigned)slots[k] >= (unsigned)kargs.num_kv) slots[k] = -1;
#pragma unroll
        for (int k = 0; k < NIDX; ++k)   // key mask: the bits of 0.f (valid) or -inf (masked)
            if (opus::thread_id_x() + 256 * k < topk)
                s_mask[opus::thread_id_x() + 256 * k] = slots[k] < 0 ? (int)0xff800000u : 0;
        tail_scan_put(slots, topk, s_last_block);
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (!PADW)
            static_for<16>([&](auto c) {   // delta in arrival order
                constexpr int ks = decltype(c)::value;
                const bf16x8_t dz = head_valid ? dv[ks] : bf16x8_t{};
#pragma unroll
                for (int j = 0; j < 8; ++j) delta += (float)ov[ks][j] * (float)dz[j];
                do_frag[ks] = regs::template pin_do<ks>(dz);
            });
    }
    delta += opus::shfl(delta, (int)opus::lane_id() ^ 16);
    delta += opus::shfl(delta, (int)opus::lane_id() ^ 32);
    // for d_sink (attention sink)
    if (kargs.ptr_delta && lane_g == 0 && head_valid)
        kargs.ptr_delta[(long)token * num_heads + head] = delta;
    const float lse_log2 = head_valid ? lse * LOG2E : 0.f;
    const fp32x4_t neg_delta = {-delta, -delta, -delta, -delta};
    auto g_p = opus::make_gmem(kargs.ptr_p + (long)token * topk * rec_heads,
                               (unsigned)(topk * rec_heads * 2));
    auto g_ds = opus::make_gmem(kargs.ptr_ds + (long)token * topk * rec_heads,
                                (unsigned)(topk * rec_heads * 2));
    const int rec_head_off = head < rec_heads ? head * 4 : OOB;
    const int rec_lane_off =
        lane_g * rec_heads * 4 + rec_head_off;   // lane part of a P / dS record offset
    // exp2(S * scale_log2 + neg_lse): S of a masked key is -inf (its mask is the C operand of the
    // first S MFMA).  neg_lse is clamped to FLT_MAX, so that -inf + neg_lse stays -inf when lse =
    // -inf (a row with only -1 slots).
    const float neg_lse = opus::min(
        head_valid ? -lse_log2 : -opus::numeric_limits<float>::infinity(), 3.40282347e38f);
    const float scale_log2_s = __builtin_bit_cast(
        float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, scale_log2)));
    const float scale_s = __builtin_bit_cast(
        float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, kargs.softmax_scale)));
    // per-lane LDS bases
    // K reads (S / dP)
    const int k_lds = kv_lds_offset<T>(lane_m, lane_g);
    // tr reads, tile x = 4 i + w
    const int tr_lds =
        kv_lds_offset<T>(4 * lane_g + lane_m / 4, (lane_m % 4) >> 1) + (lane_m & 1) * 8 + wave * 32;
    // own dS
    OPUS_LDS_ADDR char* xch_write = s_xch + wave * 1024 + lane * 16;
    const OPUS_LDS_ADDR char* xch_read[3] = {s_xch + ((wave + 1) & 3) * 1024 + lane * 16,
                                             s_xch + ((wave + 2) & 3) * 1024 + lane * 16,
                                             s_xch + ((wave + 3) & 3) * 1024 + lane * 16};

    // The exchange write of an iteration must be complete before the next barrier; the DS ops
    // issued after it may still be in flight.
    // ---- pipeline state (loop-carried) ----
    // P / dS pairs live in pinned VGPRs: P of pair pp in v[P_VGPR + pp], dS of tile parity p, pair
    // pp in v[DS_VGPR + 4 p + pp].  So a store's bf16x4_t and the own dS (bf16x8_t: A operand of r
    // = 0, exchange write) are register tuples already (no v_mov), and the dS of the previous tile
    // stays for the dQ of this iteration.
    constexpr int P_VGPR = 216, DS_VGPR = 220;
    // no softmax: the P / dS registers stay zero (zero records, zero dS in the exchange)
    if constexpr (PADW) {
        static_for<4>([&](auto pc) { write_vgpr<P_VGPR + decltype(pc)::value>(bf16x2_t{}); });
        static_for<8>([&](auto pc) { write_vgpr<DS_VGPR + decltype(pc)::value>(bf16x2_t{}); });
    }
    // (ts >> 1) * BLOCK_KEYS * rec_heads of the S / dP tile ts of the current iteration
    int rec_off = 0;
    i16x4_t tr_pf_lo[NQP], tr_pf_hi[NQP];   // B fragments i = 0..5 of the next dQ tile
    // KV buffer byte offsets (uniform) of iteration it: dQ tile it, S / dP tile it + 1, gather tile
    // it + 2; iteration -1 starts with (2, 0, 1) TILE_BYTES
    int buf_dq = __builtin_amdgcn_readfirstlane(2 * T::TILE_BYTES),
        buf_sd = __builtin_amdgcn_readfirstlane(0),
        buf_gather = __builtin_amdgcn_readfirstlane(T::TILE_BYTES);

    // LDS offsets (KV: from s_kv, masks: from s_aux) and gather offset of the next iteration,
    // computed in the previous one's MFMA shadow (iteration -1: here).  Offsets, not pointers, are
    // tied, so every access is a GEP of its array. OOB tiles: the offset gets the OOB bit (the row
    // itself is always a valid, clamped index).
    int k_off = buf_sd + k_lds;
    int tr_off = buf_dq + tr_lds;
    int tr_next_off = buf_sd + tr_lds;
    int mask_off = 16 * lane_g;
    int gather_voff_next = gather_voff_bytes(gather_row1) | (1 < num_tiles ? 0 : OOB);
    tie_reg(gather_voff_next);
    // byte offset of the gather row of tile it + 3 in the token's indices
    int row_off = gather_key * 4 + 2 * T::TILE_KEYS * 4;
    int oob_next = 0;   // OOB bit of the next iteration's gather offset
    block_barrier();    // masks in LDS
    // 32-key tiles of this token: blocks past the last valid slot are skipped (their gathers get
    // the OOB bit)
    const int num_tiles_run = 2 * tail_scan_get(s_last_block),
              run_end_bytes = num_tiles_run * T::TILE_KEYS * 4;

    // One iteration.  XP = (it + 1) % 2: parity of the S / dP / softmax tile it + 1; the dQ tile it
    // has parity XP ^ 1. bk: the barrier at the top of the iteration: 0 = after the prologue (tile
    // 0 landed: vmcnt(0)), 1 / 2 = first / second iteration of a loop trip (gather(it + 1) and the
    // row of tile it + 2 landed: vmcnt(4), only the 4 stores are younger; the exchange write done:
    // lgkmcnt(XW)).
    auto iteration = [&](auto xpc, auto dqc, int it, auto bkc) __attribute__((always_inline)) {
        constexpr int BKIND = decltype(bkc)::value;
        constexpr int XP = decltype(xpc)::value, QP = XP ^ 1;
        constexpr bool DQ = decltype(dqc)::value;
        constexpr dq_plan<T::QK_DIM, DQ, PADW> P{};
        // the previous iteration's exchange write must be done at the barrier; DS ops issued after
        // it may be in flight
        constexpr int XW0 = dq_plan<T::QK_DIM, false, PADW>{}.after_x,
                      XWQ = dq_plan<T::QK_DIM, true, PADW>{}.after_x;
        constexpr int XWB = BKIND == 1 ? (XW0 < XWQ ? XW0 : XWQ) : XWQ;
        constexpr int NS = P.NS;
        const int ts = it + 1, tg = it + 2;
        (void)tg;
        const OPUS_LDS_ADDR char* k_base = s_kv + k_off;
        const OPUS_LDS_ADDR char* tr_base = s_kv + tr_off;
        const OPUS_LDS_ADDR char* tr_next_base = s_kv + tr_next_off;
        const OPUS_LDS_ADDR char* mask_base = s_aux + mask_off;
        const int voff = gather_voff_next;
        // builtin waits (seen by the waitcnt pass; vmcnt(0) here also tells it the prologue's DMA
        // is done)
        if constexpr (BKIND == 0) opus::s_waitcnt_vmcnt(0_I);   // tile 0 landed, masks visible
        else opus::s_waitcnt(4_I, number<XWB>{});
        lds_barrier();
        int row_next = 0;
        i32x4_t mask[2];
        bf16x8_t k_frag[2 * T::QK_STEPS], ds_x[3];
        i16x4_t tr_lo[NI], tr_hi[NI], tr_next_lo[NQP], tr_next_hi[NQP];
        // ts = it + 1 even: a new 64-key block
        if constexpr (XP == 0 && BKIND != 0) rec_off += T::BLOCK_KEYS * rec_heads;
        fp32x2_t sm_x[4], sm_p[4], sm_ds[4];
        auto op = [&](auto bc) {
            constexpr int b = decltype(bc)::value, k = P.ok_[b], x = P.oi[b];
            if constexpr (k == RK) {
                constexpr int ks = x / 2, m = x % 2;
                k_frag[x] = *reinterpret_cast<const OPUS_LDS_ADDR bf16x8_t*>(
                    k_base + (ks / 2) * T::LINE_BYTES + (ks % 2) * 64 + m * 512);
            } else if constexpr (k == RM) {
                mask[x] = *reinterpret_cast<const OPUS_LDS_ADDR i32x4_t*>(mask_base + 64 * x);
            } else if constexpr (k == RTL || k == RTH || k == RPL || k == RPH) {
                constexpr int off = x * T::LINE_BYTES + ((k == RTH || k == RPH) ? 512 : 0);
                if constexpr (k == RTL) tr_lo[x] = lds_tr_load(tr_base + off);
                else if constexpr (k == RTH) tr_hi[x] = lds_tr_load(tr_base + off);
                else if constexpr (k == RPL) tr_next_lo[x] = lds_tr_load(tr_next_base + off);
                else tr_next_hi[x] = lds_tr_load(tr_next_base + off);
            } else if constexpr (k == RA) {
                ds_x[x] = *reinterpret_cast<const OPUS_LDS_ADDR bf16x8_t*>(xch_read[x] + QP * XCH);
            } else {   // WX: own dS of tile it + 1 to the exchange
                *reinterpret_cast<OPUS_LDS_ADDR bf16x8_t*>(xch_write + XP * XCH) =
                    read_vgpr<DS_VGPR + 4 * XP, bf16x8_t>();
            }
        };
        auto wait_for = [&](auto jc) {
            constexpr int N = (decltype(jc)::value == 0 && BKIND != 0 && XWB == 0)
                                  // the barrier's lgkmcnt(0) covered it
                                  ? -1
                                  : P.wait[decltype(jc)::value];
            if constexpr (N >= 0) opus::s_waitcnt_lgkmcnt(number<N>{});
        };
        auto mfma_at = [&](auto jc) {
            constexpr int j = decltype(jc)::value, x = P.idx[j];
            if constexpr (P.kind[j] == 0 && !PADW) {
                constexpr int ks = SL::sd_ks(x), m = SL::sd_m(x), f = 2 * ks + m;
                constexpr bool dp = SL::sd_dp(x);
                fp32x4_t c;
                if constexpr (ks != 0) c = regs::template read_sd<0, dp, m>();
                else if constexpr (dp) c = neg_delta;
                else c = __builtin_bit_cast(fp32x4_t, mask[m]);
                regs::template write_sd<0, dp, m>(mma(k_frag[f], dp ? do_frag[ks] : q_frag[ks], c));
                // PADW: r = 0 is its own padding heads
            } else if constexpr (P.kind[j] == 1 && !(PADW && SL::dq_r(x) == 0)) {
                constexpr int r = SL::dq_r(x), i = SL::dq_i(x), n = NI * r + i;
                bf16x8_t bK, aK;
                if constexpr (i < NQP) bK = join_tr(tr_pf_lo[i], tr_pf_hi[i]);
                else bK = join_tr(tr_lo[i], tr_hi[i]);
                if constexpr (r == 0) aK = read_vgpr<DS_VGPR + 4 * QP, bf16x8_t>();
                else aK = ds_x[r - 1];
                regs::template write_acc<n>(mma(aK, bK, regs::template read_acc<n>()));
            }
        };
        // softmax op o of m-tile m (pair pp = 2 m + o % 2, op k = o / 2), the slot plan's sm_cost
        auto sm_op = [&](auto mc, auto oc) {
            constexpr int m = decltype(mc)::value, o = decltype(oc)::value, pp = 2 * m + o % 2,
                          k = o / 2, hh = pp % 2;
            // Scalar fp32 ops (the .co is built without packed fp32, build_co.sh): a v_pk_fma /
            // v_pk_mul_f32 does not co-issue with an MFMA on gfx950.  The uniform operands
            // scale_log2_s / scale_s stay in SGPRs.
            if constexpr (PADW) {   // no softmax
            } else if constexpr (k == 0) {
                const fp32x2_t s2 = regs::template read_sd2<0, 0, m, hh>();
                sm_x[pp] = fp32x2_t{__builtin_fmaf(s2[0], scale_log2_s, neg_lse),
                                    __builtin_fmaf(s2[1], scale_log2_s, neg_lse)};
            } else if constexpr (k == 1) sm_p[pp][0] = __builtin_amdgcn_exp2f(sm_x[pp][0]);
            else if constexpr (k == 2) sm_p[pp][1] = __builtin_amdgcn_exp2f(sm_x[pp][1]);
            else if constexpr (k == 3)
                write_vgpr<P_VGPR + pp>(bf16x2_t{(bf16_t)sm_p[pp][0], (bf16_t)sm_p[pp][1]});
            else if constexpr (k == 4)
                sm_ds[pp] = sm_p[pp] * regs::template read_sd2<0, 1, m, hh>();
            else if constexpr (k == 5) sm_ds[pp] = sm_ds[pp] * scale_s;
            else
                write_vgpr<DS_VGPR + 4 * XP + pp>(
                    bf16x2_t{(bf16_t)sm_ds[pp][0], (bf16_t)sm_ds[pp][1]});
        };
        auto other = [&](auto jc) {
            constexpr int j = decltype(jc)::value;
            // VMEM first (a VMEM / DS op right after a VALU waits for it), then the address math,
            // then the softmax VALU
            static_for<4>([&](auto qc) {
                constexpr int q = decltype(qc)::value, m = q / 2;
                if constexpr (j == P.st[q]) {
                    // P / dS records of tile ts (keys 32 ts + 16 m + 4 g + jj = quad (ts % 2) * 8 +
                    // 4 m + g of block ts / 2)
                    const int os = rec_off + (XP * 8 + 4 * m) * rec_heads * 4;
                    // non-temporal stores (aux 2 = nt; dkv_partial reads the records later, from
                    // HBM)
                    if constexpr (q % 2 == 0)
                        g_p.template store<4>(read_vgpr<P_VGPR + 2 * m, bf16x4_t>(), rec_lane_off,
                                              os, 2_I);
                    else
                        g_ds.template store<4>(read_vgpr<DS_VGPR + 4 * XP + 2 * m, bf16x4_t>(),
                                               rec_lane_off, os, 2_I);
                }
            });
            // gather row of tile it + 3 (first VMEM op of the iteration; row_off: bytes)
            if constexpr (j == P.row) { row_next = g_idx.template _load<1>(row_off)[0]; }
            static_for<NDMA>([&](auto kc) {
                constexpr int k = decltype(kc)::value;
                // line k of the row: soffset k * 128 (an immediate offset would move the LDS
                // address too).  async_load takes the generic kv_smem pointer through an integer to
                // LDS: an LDS -> integer -> LDS round trip would be folded away, and the DMA would
                // get kv_smem's scope (then every K / tr read waits for it)
                if constexpr (j == P.dma[k])
                    g_kv_bytes.template async_load<16>(
                        kv_smem + buf_gather + wave * T::BRICK_BYTES + k * T::LINE_BYTES, voff,
                        k * 128);
            });
            // next gather offset (24-bit multiply, as gather_voff_bytes)
            if constexpr (j == P.vslot + 1) {
                const int rr = row_next >= 0 ? row_next : 0;
                gather_voff_next = (int)((unsigned)(rr & 0xffffff) * (unsigned)(T::QK_DIM * 2) +
                                         (unsigned)lane_byte) |
                                   oob_next;
                tie_reg(gather_voff_next);   // computed here, not sunk to the next iteration
            }
            // LDS bases of the next iteration (buffers rotate: S / dP <- gather, dQ <- S / dP)
            if constexpr (j == P.aslot) {
                k_off = buf_gather + k_lds;
                tr_next_off = buf_gather + tr_lds;
                tie_reg(k_off, tr_next_off);
            }
            if constexpr (j == P.aslot2) {
                tr_off = buf_sd + tr_lds;
                mask_off += T::TILE_KEYS * 4;   // past the last tile: masks of a discarded tile
                tie_reg(tr_off, mask_off);
            }
            // OOB bit (bit 30) if the row of tile it + 3 is past the indices: no VCC (hazard)
            if constexpr (j == P.oslot) {
                oob_next = ((run_end_bytes - 1 - row_off) >> 1) & OOB;
                row_off += T::TILE_KEYS * 4;
                tie_reg(oob_next, row_off);
            }
            static_for<2>([&](auto mc) {
                constexpr int m = decltype(mc)::value, o = j - P.endsd[m] - SMD;
                if constexpr (o >= 0 && o < 14) sm_op(mc, number<o>{});
            });
            // the prefetched B fragments landed (the exchange write may not have)
            if constexpr (DQ && j == NS - 1) {
                static_assert(P.after_pf <= 15, "lgkmcnt range");
                opus::s_waitcnt_lgkmcnt(number<P.after_pf>{});
            }
            // the row of tile it + 3 landed (only the DMAs / stores issued after it may not)
            if constexpr (j == P.vslot) {
                constexpr int younger =
                    NDMA + (P.st[0] <= j) + (P.st[1] <= j) + (P.st[2] <= j) + (P.st[3] <= j);
                opus::s_waitcnt_vmcnt(number<younger>{});
            }
        };
        static_assert(P.endsd[1] + SMD + 14 <= P.xslot, "own dS before its exchange write");
        // top ops (needed by MFMA 0); slot j: | wait for MFMA j | MFMA j | DS ops of slot j | VMEM
        // / SALU / VALU |
        static_for<P.ntop>([&](auto bc) { op(bc); });
        __builtin_amdgcn_sched_barrier(0);
        static_for<NS>([&](auto jc) {
            constexpr int j = decltype(jc)::value;
            wait_for(jc);
            __builtin_amdgcn_sched_barrier(0);
            mfma_at(jc);
            __builtin_amdgcn_sched_barrier(0);
            static_for<P.first[j + 1] - P.first[j]>(
                [&](auto bc) { op(number<P.first[j] + decltype(bc)::value>{}); });
            __builtin_amdgcn_sched_barrier(0);
            other(jc);
            __builtin_amdgcn_sched_barrier(0);
        });
        const int tq = buf_dq;
        buf_dq = buf_sd;
        buf_sd = buf_gather;
        buf_gather = tq;   // rotate the buffers
        static_for<NQP>([&](auto qc) {
            tr_pf_lo[decltype(qc)::value] = tr_next_lo[decltype(qc)::value];
            tr_pf_hi[decltype(qc)::value] = tr_next_hi[decltype(qc)::value];
        });
    };
    using I0 = number<0>;
    using I1 = number<1>;
    using F = bool_constant<false>;
    using Tr = bool_constant<true>;
    iteration(I0{}, F{}, -1, I0{});
    for (int it = 0; it < num_tiles_run; it += 2) {
        iteration(I1{}, Tr{}, it, I1{});
        iteration(I0{}, Tr{}, it + 1, number<2>{});
        // the prefetched B fragments (loop-carried) landed in the last slot (lgkmcnt there); the
        // exchange write is waited for by the next barrier
    }
    opus::s_waitcnt(0_I, 0_I);

    // dQ: relative head group r = heads 16 ((w + r) % 4) .., column tile x = 4 i + w.  Buffer
    // stores, the row offset per (r, j) in a VGPR (OOB for heads >= H), the column tile in the
    // immediate offset: no branch, no 64-bit math.
    auto g_dq = opus::make_gmem(kargs.ptr_dq + (long)token * num_heads * T::QK_DIM,
                                (unsigned)(num_heads * T::QK_DIM * 2));
    int vo[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int hr = head0 + 16 * ((wave + r) & 3) + 4 * lane_g + j;
            vo[r][j] = hr < num_heads ? hr * T::QK_DIM + 16 * wave + lane_m : OOB;
        }
    static_for<4>([&](auto rc) {
        constexpr int r = decltype(rc)::value;
        static_for<NI>([&](auto ic) {
            constexpr int i = decltype(ic)::value;
            const fp32x4_t v = regs::template read_acc<NI * r + i>();
#pragma unroll
            for (int j = 0; j < 4; ++j) g_dq.template store<1>((bf16_t)v[j], vo[r][j] + 64 * i);
        });
    });
}
// Two LDS arrays (KV tiles; masks / exchange / tail slot): the LDS lowering gives each its own
// alias scope.
template<class T, bool TWO_CTAS = false>
__device__ __forceinline__ void dq_body(const sparse_mla_bwd_dq_kargs& kargs) {
    __shared__ __attribute__((aligned(16))) char kv_smem[3 * T::TILE_BYTES];
    __shared__ __attribute__((aligned(16))) char aux_smem[T::TOPK_MAX * 4 + 2 * 4096 + 16];
    dq_impl<T, TWO_CTAS>(kargs, kv_smem, aux_smem);
}
// dq_body with a separate code path for padding waves (all 16 heads >= H): the launcher uses it
// whenever such a wave exists (up to 48 heads; the second CTA of the TWO_CTAS pair up to 112
// heads).  The branch is wave-uniform, once at the entry; each path is its own template instance.
template<class T, bool TWO_CTAS = false>
__device__ __forceinline__ void dq_padw_body(const sparse_mla_bwd_dq_kargs& kargs) {
    __shared__ __attribute__((aligned(16))) char kv_smem[3 * T::TILE_BYTES];
    __shared__ __attribute__((aligned(16))) char aux_smem[T::TOPK_MAX * 4 + 2 * 4096 + 16];
    int token, head0;
    if (!dq_cta<TWO_CTAS>(kargs.num_tokens, token, head0)) return;
    if (head0 + 16 * __builtin_amdgcn_readfirstlane(opus::thread_id_x() / 64) >= kargs.num_heads)
        dq_impl<T, TWO_CTAS, true>(kargs, kv_smem, aux_smem);
    else dq_impl<T, TWO_CTAS, false>(kargs, kv_smem, aux_smem);
}
}   // namespace opus_sparse_mla_bwd::gfx950
