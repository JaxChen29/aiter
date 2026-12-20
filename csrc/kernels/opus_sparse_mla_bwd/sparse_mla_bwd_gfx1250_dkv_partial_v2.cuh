// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// dkv_partial on pairs of the asm kernel 1's lists (bf16 partial rows), in the group layout: a
// pair's union is ordered by membership (list 0's own rows, the shared ones, list 1's own; packed),
// so list 0 holds union blocks 0 .. a_blk - 1 and list 1 blocks b0 .. b0 + b_blk - 1 (meta: a_blk,
// 0, b0, b_blk), and a list's record block r is its r-th union block.  One 8-wave CTA a pair.  Only
// the present lists' records (kernel 1's C layout) are copied, by TDM tile loads, into compact LDS
// slots; each key tile runs one pass per present list (its 2 head groups into all 5 column tiles'
// fp32 accumulators, the B fragments two passes ahead).  A tile's C' goes to LDS as bf16; a half
// (2 key tiles, 32 rows) goes out by TDM scatter stores (partial_row_stores) to the partial row of
// each slot (dest: the CSR position, -1 for a masked slot, whose row goes to a trash row past the
// slots).  Halves rotate through 4 buffers, so a block's stores run under the next block's WMMAs
// with no wait inside a block.  A block's code is specialized on the wave's half (which key tiles
// take the RoPE column tile), so a tile's WMMAs and staging have no branches.
#pragma once
#include "sparse_mla_bwd_gfx1250_dkv_partial.cuh"

namespace opus_sparse_mla_bwd::gfx1250 {

template<class T>
__global__ __launch_bounds__(256, 2) void dkv_partial_grp_kernel(
    sparse_mla_bwd_dkv_partial_kargs kargs, int seg, const int4* meta, int topk_tok, int b_row,
    int rows) {
    constexpr int HP = 128;
    using LY = dkv_partial_layout<T, HP, false>;
    constexpr int NG = LY::NG, QP = LY::QP, DP = LY::DP;
    constexpr int D = T::QK_DIM, NL = 4, NQW = NL + 1, OP = D * 2 + 16, OUT = 32 * OP;
    constexpr int NOB = 4, NRB = 2;   // output halves, record buffers
    constexpr int BP = 2;             // B fragments loaded this many passes ahead of their WMMAs
    constexpr int RT = 2 * 8192;   // a block's records of one tensor: 2 slots of 64 keys x 64 heads
    constexpr int OUT_SMEM = NOB * OUT > 32 * QP + 32 * DP ? NOB * OUT : 32 * QP + 32 * DP;
    // output halves (also the prologue staging) | [buf][ds | p] record slots
    __shared__ __attribute__((aligned(16))) char out_smem[OUT_SMEM];
    __shared__ __attribute__((aligned(16))) char rec_smem[NRB * 2 * RT];
    OPUS_LDS_ADDR char* s_out = (OPUS_LDS_ADDR char*)out_smem;
    OPUS_LDS_ADDR char* s_rec = (OPUS_LDS_ADDR char*)rec_smem;

    const int tid = opus::thread_id_x();
    const int lane = tid % WAVE, g = lane / 16, lm = lane % 16;
    const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE), half = wave / 4, w = wave % 4;
    const int num_heads = kargs.num_heads;
    // launch guards: a bad launch exits (no lengths from memory beyond these bounds)
    if (seg <= 0 || kargs.num_tokens <= 0 || kargs.topk <= 0 || topk_tok < 64 ||
        (long)kargs.num_tokens * kargs.topk > 0x7fffffff - PARTIAL_TRASH_ROWS)
        return;
    const int units = kargs.num_tokens / seg, qt = opus::block_id_x();
    if (qt >= units) return;   // the pair index against the pair count
    const int token = qt * seg;
    const int* dest_tok = kargs.ptr_dest + (long)token * kargs.topk;
    // meta clamped to the pair's union blocks (cap) and a list's record blocks (kcap)
    const int4 mraw = meta[qt];
    const int cap = kargs.topk * seg / 64, kcap = topk_tok / 64;
    int4 mt;
    mt.x = min(max(mraw.x, 0), min(cap, kcap));
    mt.y = 0;
    mt.z = min(max(mraw.z, 0), cap);
    mt.w = min(max(mraw.w, 0), min(cap - mt.z, kcap));
    const int nblk = __builtin_amdgcn_readfirstlane(mt.w ? mt.z + mt.w : mt.x);
    if (nblk == 0) return;
    auto mask = [&](int b) { return int(b < mt.x) | int(b >= mt.z && b - mt.z < mt.w) << 1; };

    // ---- records: block b's present lists into slots 0, 1 in list order (list t's next record
    // block rc[t]) by TDM tile loads.  A list's record block of one tensor is 64 rows of 64 heads
    // (8 KB, kernel 1's layout copied unchanged) at row t topk_tok + 64 rc[t] of the unit's
    // 2 topk_tok rows (rc[t] < topk_tok / 64: the tile lies in the tensor).  Wave 4 + 2 s + k loads
    // slot s's tensor k (dS, P); waves 4-7 store no rows: one TDM op in flight a wave at most ----
    using rec_window = opus::tdm<bf16_t, opus::seq<64, 64>,
                                 opus::tdm_traits::cache<opus::tdm_traits::make_cache_policy(
                                     opus::tdm_traits::load_temporal_hint::non_temporal,
                                     opus::tdm_traits::scope::cu)>>;
    const long ub = (long)2 * qt * topk_tok * 64;   // the unit's records, elements
    const unsigned rec_lds = lds_addr(rec_smem);
    int rc[2] = {};
    auto copy_block = [&](int x, int pm) {
        static_for<2>([&](auto tc) {
            constexpr int t = decltype(tc)::value;
            if (pm >> t & 1) {
                const int s = t && (pm & 1), k = wave & 1;
                if (wave >> 1 == 2 + s)
                    tdm_issue<rec_window, false>(
                        opus::make_tdm<rec_window>(rec_lds + x * 2 * RT + s * 8192 + k * RT,
                                                   (k ? kargs.ptr_p : kargs.ptr_ds) + ub, 64u,
                                                   unsigned(2 * topk_tok), 64ul, 0u,
                                                   unsigned(t * topk_tok + 64 * rc[t]))
                            .make_descriptor());
                ++rc[t];
            }
        });
    };
    copy_block(0, mask(0));

    // ---- A fragments: Q^T / dO^T [16 d x 32 heads] per head group, staged 32 heads at a time ----
    auto g_q = opus::make_gmem(kargs.ptr_q + (long)qt * kargs.q_token_stride,
                               unit_bytes(qt, kargs.q_token_stride, kargs.q_head_stride,
                                          num_heads, D, rows));
    auto g_do = opus::make_gmem(kargs.ptr_do + (long)qt * kargs.do_token_stride,
                                unit_bytes(qt, kargs.do_token_stride, kargs.do_head_stride,
                                           num_heads, 512, rows));
    OPUS_LDS_ADDR char* s_q = s_out;
    OPUS_LDS_ADDR char* s_do = s_out + 32 * QP;
    const int a_lane = (8 * g + lane % 8), a_hi = 16 * ((lane / 8) % 2);
    auto col = [&](int n) { return n < NL ? 256 * half + 64 * w + 16 * n : 512 + 16 * w; };
    bf16x16_t q_frag[NG][NQW], do_frag[NG][NL];
    // a group's staging values: 8 lanes stage a 128 B line of head row tid / 8, 16 B piece tid % 8
    struct stage_regs {
        bf16x8_t q[T::ROW_LINES], d[8];
    };
    auto stage_load = [&](auto gc) {
        constexpr int gr = decltype(gc)::value;
        stage_regs v;
        const int r = tid / 8, h = 32 * gr + r;
        const int hr = h < 64 ? h : b_row + h - 64;   // list 1's heads from row b_row
        const int qo = h < num_heads ? hr * kargs.q_head_stride : OOB;
        const int dO = h < num_heads ? hr * kargs.do_head_stride : OOB;
        static_for<T::ROW_LINES>([&](auto kc) {
            constexpr int kk = decltype(kc)::value;
            const int c = 8 * kk + tid % 8;
            v.q[kk] = g_q.template load<8>(qo + 8 * c);
            if constexpr (kk < 8) v.d[kk] = g_do.template load<8>(dO + 8 * c);
        });
        return v;
    };
    auto stage_store = [&](const stage_regs& v) {
        const int r = tid / 8;
        static_for<T::ROW_LINES>([&](auto kc) {
            constexpr int kk = decltype(kc)::value;
            const int c = 8 * kk + tid % 8;
            *reinterpret_cast<OPUS_LDS_ADDR bf16x8_t*>(s_q + r * QP + 16 * c) = v.q[kk];
            if constexpr (kk < 8)
                *reinterpret_cast<OPUS_LDS_ADDR bf16x8_t*>(s_do + r * DP + 16 * c) = v.d[kk];
        });
    };
    // group gr + 1's global loads go out before group gr's LDS staging and transposes
    stage_regs st = stage_load(opus::number<0>{});
    static_for<NG>([&](auto gc) {
        constexpr int gr = decltype(gc)::value;
        if constexpr (gr > 0) {
            wait_lds();
            lds_barrier();   // the previous group's reads done
        }
        stage_store(st);
        if constexpr (gr + 1 < NG) st = stage_load(opus::number<gr + 1>{});
        wait_lds();
        lds_barrier();
        static_for<NQW>([&](auto nc) {
            constexpr int n = decltype(nc)::value;
            const OPUS_LDS_ADDR char* p = s_q + a_lane * QP + 2 * col(n) + a_hi;
            q_frag[gr][n] = join(lds_tr_load(p), lds_tr_load(p + 16 * QP));
            if constexpr (n < NL) {
                const OPUS_LDS_ADDR char* pd = s_do + a_lane * DP + 2 * col(n) + a_hi;
                do_frag[gr][n] = join(lds_tr_load(pd), lds_tr_load(pd + 16 * DP));
            }
        });
    });
    // B of slot s, tile kt (RF): key 16 (kt % 2) + l % 16 of tile kt / 2, heads 8 (l / 16) .. of
    // head group hg
    struct b_ops {
        bf16x16_t ds[2], p[2];
    };
    const OPUS_LDS_ADDR char* rf_lane = s_rec + lm * 16 + g * 512;
    auto lds16 = [](const OPUS_LDS_ADDR char* p) {
        return *reinterpret_cast<const OPUS_LDS_ADDR bf16x8_t*>(p);
    };
    auto load_b = [&](int x, int kt, int s, b_ops& bo) {
        const OPUS_LDS_ADDR char* rr =
            rf_lane + x * 2 * RT + s * 8192 + kt / 2 * 4096 + kt % 2 * 256;
        static_for<2>([&](auto hc) {
            constexpr int hg = decltype(hc)::value;
            const OPUS_LDS_ADDR char* p = rr + hg * 2048;
            bo.ds[hg] = join(lds16(p), lds16(p + 1024));
            bo.p[hg] = join(lds16(p + RT), lds16(p + RT + 1024));
        });
    };
    // half (output buffer ob) to the partial rows; dest: lane l holds the half's slot l (of its 32)
    const partial_row_stores<D, OP> rows_out(kargs, lds_addr(out_smem), qt);
    auto store_half = [&](int ob, int dest) { rows_out.store(ob, dest, wave); };
    // A block whose passes are lists A... (pass s: slot s's records): tiles 0, 1 into half 0
    // (buffer ob0), barrier, half 0's stores, tiles 2, 3 into half 1 (ob1), barrier, half 1's
    // stores.  Block b's TDM ops are the record loads of block b + 1 (waves 4-7) and the stores of
    // half 0 and half 1 (waves 0-3).  Half h of block b uses buffer (2 b + h) % NOB, block b - 2's,
    // whose stores are done at the block's top.
    auto body = [&]<int H, int... A>(opus::number<H>, int x, std::integer_sequence<int, A...>,
                                     int ob0, int ob1, int dest0, int dest1) {
        constexpr int NP = sizeof...(A), AS[] = {A...};
        constexpr int NB = BP + 1;
        b_ops bo[NB];
        static_for<BP>([&](auto pc) {
            constexpr int n = decltype(pc)::value;
            if constexpr (n < 4 * NP) load_b(x, n / NP, n % NP, bo[n]);
        });
        static_for<4>([&](auto kc) {
            constexpr int kt = decltype(kc)::value;
            if constexpr (kt == 2) {
                wait_lds();
                lds_barrier();   // half 0 staged
                store_half(ob0, dest0);
            }
            constexpr bool rope = kt / 2 == H;   // the wave's half H takes the RoPE tile
            fp32x8_t c[NQW] = {};
            static_for<NP>([&](auto sc) {
                constexpr int s = decltype(sc)::value, n = kt * NP + s, a = 2 * AS[s];
                constexpr int nn = n + BP;
                if constexpr (nn < 4 * NP) load_b(x, nn / NP, nn % NP, bo[nn % NB]);
                const b_ops& cur = bo[n % NB];
                static_for<2 * NQW>([&](auto ic) {
                    constexpr int hg = decltype(ic)::value / NQW, j = decltype(ic)::value % NQW;
                    if constexpr (j < NL || rope)
                        c[j] = wmma(q_frag[a + hg][j], cur.ds[hg], c[j]);
                });
                static_for<2 * NL>([&](auto ic) {
                    constexpr int hg = decltype(ic)::value / NL, j = decltype(ic)::value % NL;
                    c[j] = wmma(do_frag[a + hg][j], cur.p[hg], c[j]);
                });
            });
            // C' column: key 16 (kt % 2) + l % 16, d = col(j) + 8 g .. + 7
            OPUS_LDS_ADDR char* orow = s_out + (kt < 2 ? ob0 : ob1) + (16 * (kt % 2) + lm) * OP;
            static_for<NQW>([&](auto jc) {
                constexpr int j = decltype(jc)::value;
                if constexpr (j < NL || rope)
                    *reinterpret_cast<OPUS_LDS_ADDR bf16x8_t*>(orow + 2 * (col(j) + 8 * g)) =
                        to_bf16x8(c[j]);
            });
        });
        wait_lds();
        lds_barrier();   // half 1 staged
        store_half(ob1, dest1);
    };

    int dn0 = dest_tok[lane], dn1 = dest_tok[32 + lane];
    for (int b = 0; b < nblk; ++b) {
        const int x = b % NRB, pm = mask(b);
        const bool next = b + 1 < nblk;
        const int pmn = next ? mask(b + 1) : 0;
        const int ob0 = 2 * b % NOB * OUT, ob1 = (2 * b + 1) % NOB * OUT;
        // waves 0-3: block b - 2's row stores (its output halves are this block's); 4-7: block b's
        // records
        if (wave < 4) wait_tensor<2>();
        else wait_tensor<0>();
        wait_lds();
        lds_barrier();   // block b's records visible; the next record and half-0 buffers free
        const int dest0 = dn0, dest1 = dn1;
        if (next) {
            copy_block(x ^ 1, pmn);
            dn0 = dest_tok[64 * (b + 1) + lane];
            dn1 = dest_tok[64 * (b + 1) + 32 + lane];
        }
        auto lists = [&](auto h) {
            if (pm == 1) body(h, x, std::integer_sequence<int, 0>{}, ob0, ob1, dest0, dest1);
            else if (pm == 2) body(h, x, std::integer_sequence<int, 1>{}, ob0, ob1, dest0, dest1);
            else body(h, x, std::integer_sequence<int, 0, 1>{}, ob0, ob1, dest0, dest1);
        };
        if (half) lists(opus::number<1>{});
        else lists(opus::number<0>{});
    }
    wait_tensor<0>();   // the last row stores read LDS
}

}   // namespace opus_sparse_mla_bwd::gfx1250
