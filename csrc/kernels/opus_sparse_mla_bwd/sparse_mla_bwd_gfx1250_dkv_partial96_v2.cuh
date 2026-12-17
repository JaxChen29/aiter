// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// dkv_partial on the M96 kernel 1's items (bf16 partial rows) in the group layout of
// sparse_mla_bwd_gfx1250_dkv_partial_v2.cuh: an item's two lists, 64 + 32 record heads (H 96
// tokens) or 48 + 48 (MIX: union items of 2 or 4 tokens), as 3 head groups, list 0 over union
// blocks 0 .. a_blk - 1 and list 1 over blocks b0 .. b0 + b_blk - 1 (meta: a_blk, 0, b0, b_blk).
// Only the present lists' used head quarters are copied, into compact LDS slots (an absent list's
// quarter of a MIX group reads zeros); the WMMAs run in 3 + 2 column tiles, and the bf16 output
// halves rotate through 4 buffers and go out by non-temporal async stores, as there.
#pragma once
#include "sparse_mla_bwd_gfx1250_dkv_partial.cuh"

namespace opus_sparse_mla_bwd::gfx1250 {

// quarter k of group gr: its token (0 = a) and record quarter; used: the group has rows of a used
// token
template<bool MIX>
struct grp96_groups {
    static constexpr int tok(int gr, int k) { return MIX ? (gr == 2 ? k : gr) : gr / 2; }
    static constexpr int quarter(int gr, int k) {
        return MIX ? (gr == 2 ? 2 : k) : 2 * (gr % 2) + k;
    }
    static constexpr bool used(int gr, bool ua, bool ub) {
        return ((tok(gr, 0) == 0 || tok(gr, 1) == 0) && ua) ||
               ((tok(gr, 0) == 1 || tok(gr, 1) == 1) && ub);
    }
};

template<class T, bool MIX>
__global__ __launch_bounds__(256, 2) void dkv_partial_grp96_kernel(
    sparse_mla_bwd_dkv_partial_kargs kargs, int seg, const int4* meta, int topk_tok, int b_row,
    int rows) {
    constexpr int HP = 128;
    using LY = dkv_partial_layout<T, HP, false>;
    // RT: a block's records of one tensor, 2 list slots of 8 KB (RF layout)
    constexpr int RT = LY::RT, QP = LY::QP, DP = LY::DP, OP = LY::OP;
    constexpr int NG = 3, D = T::QK_DIM, NL = 4, NQW = NL + 1, OUT = 32 * OP;
    constexpr int NOB = 4, NRB = 2;   // output halves, record buffers
    constexpr int OUT_SMEM = NOB * OUT > 32 * QP + 32 * DP ? NOB * OUT : 32 * QP + 32 * DP;
    using GP = grp96_groups<MIX>;
    __shared__ __attribute__((aligned(16))) char out_smem[OUT_SMEM];
    __shared__ __attribute__((aligned(16))) char rec_smem[NRB * 2 * RT];
    OPUS_LDS_ADDR char* s_out = (OPUS_LDS_ADDR char*)out_smem;
    OPUS_LDS_ADDR char* s_rec = (OPUS_LDS_ADDR char*)rec_smem;

    const int tid = opus::thread_id_x();
    const int lane = tid % WAVE, g = lane / 16, lm = lane % 16;
    const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE), half = wave / 4, w = wave % 4;
    const int num_heads = kargs.num_heads;
    // launch guards: a bad launch exits (no lengths from memory beyond these bounds)
    if (seg <= 0 || kargs.num_tokens <= 0 || kargs.topk <= 0 || topk_tok < 64) return;
    const int units = kargs.num_tokens / seg, qt = opus::block_id_x();
    if (qt >= units) return;   // the item index against the item count
    const int token = qt * seg;
    const int* dest_tok = kargs.ptr_dest + (long)token * kargs.topk;
    // meta clamped to the item's union blocks (cap) and a list's record blocks (kcap)
    const int4 mraw = meta[qt];
    const int cap = kargs.topk * seg / 64, kcap = topk_tok / 64;
    int4 mt;
    mt.x = min(max(mraw.x, 0), min(cap, kcap));
    mt.y = 0;
    mt.z = min(max(mraw.z, 0), cap);
    mt.w = min(max(mraw.w, 0), min(cap - mt.z, kcap));
    const int nblk = __builtin_amdgcn_readfirstlane(mt.w ? mt.z + mt.w : mt.x);
    if (nblk == 0) return;
    auto has_a = [&](int j) { return j < mt.x; };
    auto has_b = [&](int j) { return j >= mt.z && j - mt.z < mt.w; };

    // block j's present lists' records into slots 0, 1 in list order: a list's used quarters 0 ..
    // NQ - 1 of each key half (MIX lists of 48 heads: 3; else list 0's 64 heads 4, list 1's 32:
    // 2).  Async copies a wave: list 0 4 (MIX: 4 on waves 0-3, 2 on waves 4-7), list 1 2 (MIX: as
    // list 0).
    const long tb = (long)topk_tok * 128;
    const char* g_rds = reinterpret_cast<const char*>(kargs.ptr_ds) + 2 * qt * tb;
    const char* g_rp = reinterpret_cast<const char*>(kargs.ptr_p) + 2 * qt * tb;
    const unsigned rec_lds = lds_addr(rec_smem);
    auto copy_block = [&](int j, int x) {
        const bool ha = has_a(j), hb = has_b(j);
        static_for<2>([&](auto tc) {
            constexpr int t = decltype(tc)::value, NQ = MIX ? 3 : t ? 2 : 4;
            if (t ? hb : ha) {
                const long go = t ? tb + (long)(j - mt.z) * 8192 : (long)j * 8192;
                const unsigned l = rec_lds + x * 2 * RT + (t && ha) * 8192;
                static_for<(NQ + 1) / 2>([&](auto kc) {
                    const int i = tid + 256 * decltype(kc)::value;
                    const int c = i / (NQ * 64) * 4096 + i % (NQ * 64) * 16;
                    if (i < NQ * 128) {
                        async_copy16<0, 1>(g_rds + go + c, l + c);
                        async_copy16<0, 1>(g_rp + go + c, l + c + RT);
                    }
                });
            }
        });
    };
    copy_block(0, 0);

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
    // a group's staging values: row r = tid / 8 (quarter r / 16, head 16 quarter + r % 16 of its
    // token)
    struct stage_regs {
        bf16x8_t q[T::ROW_LINES], d[8];
    };
    auto stage_load = [&](auto gc) {
        constexpr int gr = decltype(gc)::value;
        stage_regs v;
        const int r = tid / 8, k = r / 16;
        const int hr = (k ? GP::tok(gr, 1) : GP::tok(gr, 0)) * b_row +
                       16 * (k ? GP::quarter(gr, 1) : GP::quarter(gr, 0)) + r % 16;
        const int qo = hr * kargs.q_head_stride, dO = hr * kargs.do_head_stride;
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
            lds_barrier();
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
    struct b_ops {
        bf16x16_t ds[NG], p[NG];
    };
    // key 16 (kt % 2) + l % 16 of tile kt / 2, heads 8 (l / 16) .. of each quarter, from its list's
    // slot
    const OPUS_LDS_ADDR char* rf_lane = s_rec + lm * 16 + g * 512;
    auto lds16 = [](const OPUS_LDS_ADDR char* p) {
        return *reinterpret_cast<const OPUS_LDS_ADDR bf16x8_t*>(p);
    };
    auto load_b = [&](int x, int kt, b_ops& bo, auto ua, auto ub) {
        constexpr bool UA = decltype(ua)::value, UB = decltype(ub)::value;
        const OPUS_LDS_ADDR char* rr = rf_lane + x * 2 * RT + kt / 2 * 4096 + kt % 2 * 256;
        static_for<NG>([&](auto gc) {
            constexpr int gr = decltype(gc)::value;
            if constexpr (GP::used(gr, UA, UB)) {
                bf16x8_t ds[2], p[2];
                static_for<2>([&](auto kc) {
                    constexpr int k = decltype(kc)::value, t = GP::tok(gr, k);
                    if constexpr (t ? UB : UA) {
                        const OPUS_LDS_ADDR char* rq =
                            rr + (t && UA) * 8192 + GP::quarter(gr, k) * 1024;
                        ds[k] = lds16(rq);
                        p[k] = lds16(rq + RT);
                    } else {
                        ds[k] = p[k] = bf16x8_t{};
                    }
                });
                bo.ds[gr] = join(ds[0], ds[1]);
                bo.p[gr] = join(p[0], p[1]);
            }
        });
    };
    constexpr int GN = 3;
    auto compute_tile = [&](int kt, int ob, const b_ops& bo, auto ua, auto ub) {
        constexpr bool UA = decltype(ua)::value, UB = decltype(ub)::value;
        const bool rope = kt / 2 == half;
        OPUS_LDS_ADDR char* orow = s_out + ob + (16 * (kt % 2) + lm) * OP;
        static_for<(NQW + GN - 1) / GN>([&](auto pc) {
            constexpr int n0 = GN * decltype(pc)::value, NN = n0 + GN < NQW ? GN : NQW - n0;
            fp32x8_t c[NN] = {};
            static_for<NG * NN>([&](auto ic) {
                constexpr int gr = decltype(ic)::value / NN, j = decltype(ic)::value % NN;
                if constexpr (GP::used(gr, UA, UB))
                    if (n0 + j < NL || rope) c[j] = wmma(q_frag[gr][n0 + j], bo.ds[gr], c[j]);
            });
            static_for<NG * NN>([&](auto ic) {
                constexpr int gr = decltype(ic)::value / NN, j = decltype(ic)::value % NN;
                if constexpr (n0 + j < NL && GP::used(gr, UA, UB))
                    c[j] = wmma(do_frag[gr][n0 + j], bo.p[gr], c[j]);
            });
            static_for<NN>([&](auto jc) {
                constexpr int j = decltype(jc)::value;
                if (n0 + j == NL && !rope) return;
                *reinterpret_cast<OPUS_LDS_ADDR bf16x8_t*>(orow + 2 * (col(n0 + j) + 8 * g)) =
                    to_bf16x8(c[j]);
            });
        });
    };
    constexpr int PIECES = D * 2 / 16, NPC = (PIECES + 31) / 32, SH = 4 * NPC;
    constexpr int ROW_BYTES = D * 2;
    const unsigned out_lds = lds_addr(out_smem) + 16 * lane;
    char* trash = reinterpret_cast<char*>(kargs.ptr_trash) + (qt % 64) * 32 * ROW_BYTES + 16 * lane;
    auto store_half = [&](int ob, int dest) {
        static_for<4>([&](auto rc) {
            const int row = 4 * wave + decltype(rc)::value;
            const int dr = __builtin_amdgcn_readlane(dest, row);
            char* dst = dr >= 0 ? reinterpret_cast<char*>(kargs.ptr_partial) +
                                      (long)dr * ROW_BYTES + 16 * lane
                                : trash + row * ROW_BYTES;
            static_for<NPC>([&](auto kc) {
                constexpr int k = decltype(kc)::value;
                if (32 * k + lane < PIECES) async_store16<512 * k, 1>(dst, out_lds + ob + row * OP);
            });
        });
    };

    // Async ops of block b, in order: the record copies of block b + 1, the stores of half 0 and of
    // half 1 (SH each); buffer reuse as in sparse_mla_bwd_gfx1250_dkv_partial_v2.cuh.
    int dn0 = dest_tok[lane], dn1 = dest_tok[32 + lane];
    for (int b = 0; b < nblk; ++b) {
        const int x = b % NRB;
        const bool next = b + 1 < nblk;
        const int ob0 = 2 * b % NOB * OUT, ob1 = (2 * b + 1) % NOB * OUT;
        if (b > 0) wait_async<2 * SH>();   // block b's records: all but block b - 1's stores done
        else wait_async<0>();
        wait_lds();
        lds_barrier();
        const int dest0 = dn0, dest1 = dn1;
        if (next) {
            copy_block(b + 1, x ^ 1);
            dn0 = dest_tok[64 * (b + 1) + lane];
            dn1 = dest_tok[64 * (b + 1) + 32 + lane];
        }
        auto body = [&](auto ua, auto ub) {
            b_ops bo[2];
            static_for<2>(
                [&](auto c) { load_b(x, decltype(c)::value, bo[decltype(c)::value], ua, ub); });
            auto tile = [&](int kt, int ob) {
                b_ops& cur = bo[kt % 2];
                compute_tile(kt, ob, cur, ua, ub);
                if (kt + 2 < 4) load_b(x, kt + 2, cur, ua, ub);
            };
            tile(0, ob0);
            tile(1, ob0);
            wait_lds();
            lds_barrier();
            store_half(ob0, dest0);
            tile(2, ob1);
            tile(3, ob1);
            wait_lds();
            lds_barrier();
            store_half(ob1, dest1);
        };
        using yes = std::true_type;
        using no = std::false_type;
        if (!has_b(b)) body(yes{}, no{});
        else if (!has_a(b)) body(no{}, yes{});
        else body(yes{}, yes{});
    }
    wait_async<0>();
}

}   // namespace opus_sparse_mla_bwd::gfx1250
