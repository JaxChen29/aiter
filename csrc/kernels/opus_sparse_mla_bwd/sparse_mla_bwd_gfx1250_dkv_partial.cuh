// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// dkv_partial (K2') on gfx1250, every record width (16 .. 128 heads), the algorithm of the gfx950
// kernels (sparse_mla_bwd_gfx950_dkv_partial*.cuh) on wave32 WMMA: one CTA = one token, 4 waves of
// 32; swap-AB C'[d, key] = Q^T dS + dO^T P, the WMMA K dimension is the heads, in NG = HP / 32
// groups (HP = the record heads).  Wave w owns the 8 latent 16-column tiles d = 128 w .. and rope
// tile d = 512 + 16 w; its A fragments (Q^T / dO^T, 136 NG VGPRs) stay in registers for the whole
// token (gfx1250 needs no pinning for them).  They come from the token's Q / dO rows, staged in LDS
// one head group at a time, by transposed reads.
// Per 64-key block: the P / dS records (sparse_mla_bwd_gfx1250_common.cuh record_offset) are
// copied into LDS a block ahead by async copies; a B operand (32 heads x 16 keys) is two transposed
// reads of them (8 lanes read 8 heads of one octet: 128 B), read one key tile ahead up to 64
// heads.  A lane's C'
// column is 8 consecutive d of one key: it is staged as 16 B (32 B with F32) in an LDS half (32
// keys, rows padded to 16 B mod 256 B), and each half is stored as whole partial rows (512 B an
// instruction), the rows of masked slots skipped.  F32: partial rows in fp32 (the full-fp32 dKV
// mode).  RF > 0: the records of the asm kernel 1 (C layout: 8 heads of one key in 16 B), lists
// of RF heads (64; the M96 kernel 1's two lists an item at 96 heads: 48 + 48, or 64 + 32),
// copied unchanged and read by plain 16 B loads.
#pragma once
#include "sparse_mla_bwd_gfx1250_common.cuh"

namespace opus_sparse_mla_bwd::gfx1250 {

// The bytes of a v2 unit's Q or dO rows (unit u at u * stride elements, rows rs apart, heads rows of
// d) below row `rows` of the chunk: the rows past a short last union item's tokens read as 0.
__device__ __forceinline__ unsigned unit_bytes(int u, int stride, int rs, int heads, int d,
                                               int rows) {
    const long end = (long)rows * rs - (long)u * stride, all = (long)(heads - 1) * rs + d;
    return (unsigned)(2 * (end < 0 ? 0 : end < all ? end : all));
}

// v2's partial-row stores (dkv_partial_grp / grp96): a half's 32 bf16 rows, staged in LDS at a
// pitch of OP = 2 D + 16 bytes, go to their partial rows by TDM scatter stores, waves 0-3 rows
// 8 w .. 8 w + 7 an op (tensor_store_from_lds with 8 row indices).  The tile is OP / 2 wide and the
// tensor D, so a row's pad is not written.  The tensor is the launch's num_tokens topk slot rows
// and PARTIAL_TRASH_ROWS rows past them, which the partial buffer holds too: a masked slot (dest
// -1), or a dest past the slots, goes to trash row 32 (unit % 64) + its row of the half, so every
// index lies in the tensor.  A wave keeps at most 3 ops in flight; the caller waits for all but
// its last 2 (wait_tensor<2>) before it reuses an output half, and for all at the end.
constexpr unsigned PARTIAL_TRASH_ROWS = 64 * 32;
template<int D, int OP>
struct partial_row_stores {
    using window = opus::tdm<bf16_t, opus::seq<OP / 2, 8>, opus::tdm_traits::gather<32>,
                             opus::tdm_traits::cache<opus::tdm_traits::make_cache_policy(
                                 opus::tdm_traits::store_temporal_hint::non_temporal,
                                 opus::tdm_traits::scope::cu)>>;
    unsigned slots, trash;
    window win;
    __device__ partial_row_stores(const sparse_mla_bwd_dkv_partial_kargs& k, unsigned lds, int unit)
        : slots(unsigned(k.num_tokens) * unsigned(k.topk)),
          trash(slots + unsigned(unit % 64) * 32),
          win(opus::make_tdm<window>(lds, k.ptr_partial, unsigned(D), slots + PARTIAL_TRASH_ROWS,
                                     (unsigned long)D)) {}
    // the half at LDS byte offset ob; dest: lane l holds the partial row of the half's slot l
    __device__ void store(int ob, int dest, int wave) const {
        if (wave >= 4) return;
        wait_tensor<2>();
        auto d = win.make_descriptor(unsigned(ob + 8 * wave * OP) / 2);
        unsigned ix[8];
        static_for<8>([&](auto ic) {
            constexpr int i = decltype(ic)::value;
            const unsigned dr = unsigned(__builtin_amdgcn_readlane(dest, 8 * wave + i));
            ix[i] = dr < slots ? dr : trash + unsigned(8 * wave + i);
        });
        d.set_tile_dim1(8);
        d.groups23.group2 = opus::impl::tdm_sgpr4{int(ix[0]), int(ix[1]), int(ix[2]), int(ix[3])};
        d.groups23.group3 = opus::impl::tdm_sgpr4{int(ix[4]), int(ix[5]), int(ix[6]), int(ix[7])};
        tdm_issue<window, true>(d);
    }
};

template<class T, int HP, bool F32>
struct dkv_partial_layout {
    static constexpr int NG = (HP + 31) / 32;
    static constexpr int QS = HP * 16 + 128;   // LDS octet row of a record tile: 128 B mod 256 B
    static constexpr int RT = 8 * QS;          // record tile (one tensor, one block)
    static constexpr int QP = T::QK_DIM * 2 + 16, DP = T::V_DIM * 2 + 16;   // staging rows
    static constexpr int OP = T::QK_DIM * (F32 ? 4 : 2) + 16;               // output row
    static constexpr int OUT = 32 * OP;                                     // a half block
    // output halves: 3 in rotation with async stores of bf16 rows at 48 / 64 record heads (two
    // halves' stores in flight; fp32 rows would put 80 stores past ASYNCcnt's 63, and at 16 / 32
    // heads the third half would keep a token-mode dq CTA (211 KB of LDS) off the WGP)
    static constexpr bool ROT = NG == 2 && !F32;
    static constexpr int NOB = ROT ? 3 : 2;
    static constexpr int STAGE = 32 * QP + 32 * DP;
    static constexpr int OUT_SMEM = NOB * OUT > STAGE ? NOB * OUT : STAGE;
    static constexpr int NQW = T::QK_DIM / 64;   // column tiles per wave
};

// seg: tokens per Q / dO row set (the segments of a union item, sparse_mla_bwd_gfx1250_union.cuh).
// Workgroup b runs token (b % items) seg + b / items (items = num_tokens / seg), segment-major:
// workgroups go to the XCDs round-robin, and with token order an item's segment s always went to
// XCD s, while only an item's first segments hold slots (3 of 8 XCDs busy at 8 segments).
template<class T, int HP, int OCC, bool F32, int RF = 0>
__global__ __launch_bounds__(128, OCC) void dkv_partial_kernel(
    sparse_mla_bwd_dkv_partial_kargs kargs, int seg) {
    static_assert(!RF || (HP == 64 && RF == 64) || (HP == 96 && (RF == 48 || RF == 64)),
                  "RF records: a list of 64 heads, or two lists of 48 or 64 + 32");
    using LY = dkv_partial_layout<T, HP, F32>;
    // RF: a block's records of one tensor are its lists' 8 KB blocks
    constexpr int NLIST = RF ? (HP + RF - 1) / RF : 1;
    constexpr int RT = RF && NLIST * 8192 > LY::RT ? NLIST * 8192 : LY::RT;
    constexpr int NG = LY::NG, QS = LY::QS, QP = LY::QP, DP = LY::DP, OP = LY::OP;
    constexpr int OUT = LY::OUT, NQW = LY::NQW, D = T::QK_DIM;
    // output halves (also the prologue staging) | [buf][ds | p] record tiles
    __shared__ __attribute__((aligned(16))) char out_smem[LY::OUT_SMEM];
    __shared__ __attribute__((aligned(16))) char rec_smem[4 * RT];
    __shared__ int last_smem[4];
    OPUS_LDS_ADDR char* s_out = (OPUS_LDS_ADDR char*)out_smem;
    OPUS_LDS_ADDR char* s_rec = (OPUS_LDS_ADDR char*)rec_smem;
    OPUS_LDS_ADDR int* s_last = (OPUS_LDS_ADDR int*)last_smem;

    const int items = kargs.num_tokens / seg, b = opus::block_id_x();
    const int qt = b % items, token = qt * seg + b / items, tid = opus::thread_id_x();
    const int lane = tid % WAVE, g = lane / 16, lm = lane % 16;
    const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE);
    const int num_heads = kargs.num_heads, topk = kargs.topk;
    const int* dest_tok = kargs.ptr_dest + (long)token * topk;
    // tail-block skip: dest >= 0 exactly for the valid slots, so the blocks dq wrote run
    {
        constexpr int NIDX = T::TOPK_MAX / 128;
        int dx[NIDX];
#pragma unroll
        for (int k = 0; k < NIDX; ++k) dx[k] = dest_tok[min(tid + 128 * k, topk - 1)];
        tail_scan_put(dx, topk, s_last);
    }
    wait_lds();
    lds_barrier();
    const int last = max(max(s_last[0], s_last[1]), max(s_last[2], s_last[3]));
    if (last < 0) return;   // no valid slot (the empty segments of union items)
    const int nblk = __builtin_amdgcn_readfirstlane(last + 1);

    // ---- record tiles: block b's dS and P into LDS buffer x (chunk c = octet * HP + head);
    // block 0's copies run under the A fragments' staging ----
    // RF: list l of segment s of item qt at ((NLIST qt + l) seg + s) topk 64 elements
    const long rec0 =
        RF ? ((long)NLIST * qt * seg + b / items) * topk * 64 : (long)token * topk * HP;
    const char* g_rds = reinterpret_cast<const char*>(kargs.ptr_ds + rec0);
    const char* g_rp = reinterpret_cast<const char*>(kargs.ptr_p + rec0);
    const unsigned rec_lds = lds_addr(rec_smem);
    constexpr int CPB = RF ? NLIST * 512 : 8 * HP;   // 16 B chunks of a block, one tensor
    auto copy_block = [&](int b, int x) {
        static_for<CPB / 128>([&](auto kc) {
            const int c = tid + 128 * decltype(kc)::value, o = c / HP, h = c % HP;
            const unsigned l = rec_lds + x * 2 * RT + (RF ? c * 16 : o * QS + h * 16);
            const long go = RF ? (long)(c / 512) * seg * topk * 128 + (long)b * 8192 + c % 512 * 16
                               : (long)b * 64 * HP * 2 + c * 16;
            async_copy16<0, 1>(g_rds + go, l);
            async_copy16<0, 1>(g_rp + go, l + RT);
        });
    };
    copy_block(0, 0);

    // ---- A fragments: Q^T / dO^T [16 d x 32 heads] per head group (heads >= H: zero rows) ----
    auto g_q = opus::make_gmem(kargs.ptr_q + (long)qt * kargs.q_token_stride,
                               (unsigned)(((num_heads - 1) * kargs.q_head_stride + D) * 2));
    auto g_do = opus::make_gmem(kargs.ptr_do + (long)qt * kargs.do_token_stride,
                                (unsigned)(((num_heads - 1) * kargs.do_head_stride + 512) * 2));
    OPUS_LDS_ADDR char* s_q = s_out;
    OPUS_LDS_ADDR char* s_do = s_out + 32 * QP;
    // transposed reads: head row 8 g + lane % 8 (+ 16), d block d0 (lane % 16 < 8) or d0 + 8
    const int a_lane = (8 * g + lane % 8), a_hi = 16 * ((lane / 8) % 2);
    auto col = [&](int n) { return n < 8 ? 128 * wave + 16 * n : 512 + 16 * wave; };
    bf16x16_t q_frag[NG][NQW], do_frag[NG][8];
    static_for<NG>([&](auto gc) {
        constexpr int gr = decltype(gc)::value;
        if constexpr (gr > 0) {
            wait_lds();
            lds_barrier();   // the previous group's reads done
        }
        // 8 lanes stage a 128 B line of a row: row tid / 8 (+ 16), 16 B piece tid % 8
#pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
            const int r = tid / 8 + 16 * rp, h = 32 * gr + r;
            const int qo = h < num_heads ? h * kargs.q_head_stride : OOB;
            const int dO = h < num_heads ? h * kargs.do_head_stride : OOB;
            static_for<T::ROW_LINES>([&](auto kc) {
                constexpr int k = decltype(kc)::value;
                const int c = 8 * k + tid % 8;
                *reinterpret_cast<OPUS_LDS_ADDR bf16x8_t*>(s_q + r * QP + 16 * c) =
                    g_q.template load<8>(qo + 8 * c);
                if constexpr (k < 8)
                    *reinterpret_cast<OPUS_LDS_ADDR bf16x8_t*>(s_do + r * DP + 16 * c) =
                        g_do.template load<8>(dO + 8 * c);
            });
        }
        wait_lds();
        lds_barrier();
        static_for<NQW>([&](auto nc) {
            constexpr int n = decltype(nc)::value;
            const OPUS_LDS_ADDR char* p = s_q + a_lane * QP + 2 * col(n) + a_hi;
            q_frag[gr][n] = join(lds_tr_load(p), lds_tr_load(p + 16 * QP));
            if constexpr (n < 8) {
                const OPUS_LDS_ADDR char* pd = s_do + a_lane * DP + 2 * col(n) + a_hi;
                do_frag[gr][n] = join(lds_tr_load(pd), lds_tr_load(pd + 16 * DP));
            }
        });
    });
    // B lanes: head row 8 g + lane % 8 (+ 16) of the group, octet 2 kt + (lane / 8) % 2.  Heads >=
    // HP of the last group read the group's first 16 again (finite; their A rows are zero).
    const OPUS_LDS_ADDR char* b_lane = s_rec + (8 * g + lane % 8) * 16 + ((lane / 8) % 2) * QS;
    // B operands (dS, P) of key tile kt (16 keys) of the block in record buffer x
    struct b_ops {
        bf16x16_t ds[NG], p[NG];
    };
    auto load_b = [&](int x, int kt, b_ops& bo) {
        if constexpr (RF) {
            // key k, head h of a list's block at 4096 (k / 32) + 1024 (h / 16) + 512 (h / 8 % 2) +
            // 256 (k / 16 % 2) + 16 (k % 16) + 2 (h % 8), list h / RF at 8192 (h / RF): lane l
            // reads key 16 kt + l % 16, heads 32 gr + 8 g .. (+ 16)
            const OPUS_LDS_ADDR char* rb =
                s_rec + x * 2 * RT + 4096 * (kt / 2) + 256 * (kt % 2) + 512 * g + 16 * lm;
            static_for<NG>([&](auto gc) {
                constexpr int gr = decltype(gc)::value, h0 = 32 * gr, h1 = h0 + 16;
                constexpr int o0 = h0 / RF * 8192 + h0 % RF / 16 * 1024;
                constexpr int o1 = h1 / RF * 8192 + h1 % RF / 16 * 1024;
                bo.ds[gr] = join(lds_load16(rb + o0), lds_load16(rb + o1));
                bo.p[gr] = join(lds_load16(rb + o0 + RT), lds_load16(rb + o1 + RT));
            });
            return;
        }
        const OPUS_LDS_ADDR char* rb = b_lane + x * 2 * RT + 2 * kt * QS;
        static_for<NG>([&](auto gc) {
            constexpr int gr = decltype(gc)::value;
            const OPUS_LDS_ADDR char* p = rb + 32 * gr * 16;
            const bf16x8_t dlo = lds_tr_load(p), plo = lds_tr_load(p + RT);
            if constexpr (32 * gr + 16 < HP) {
                bo.ds[gr] = join(dlo, lds_tr_load(p + 256));
                bo.p[gr] = join(plo, lds_tr_load(p + RT + 256));
            } else {
                bo.ds[gr] = join(dlo, dlo);
                bo.p[gr] = join(plo, plo);
            }
        });
    };
    // key tile kt into output half ob, row 16 (kt % 2) + l; the column tiles of a group interleave
    // their WMMA chains (the stock scheduler runs each chain back to back), then their C' columns
    // are staged: up to 64 record heads all NQW tiles are one group, as a staging write right
    // after a WMMA waits about 30 clk (ATT); with more heads (A in 408 / 544 VGPRs) pairs
    constexpr int GN = NG <= 2 ? NQW : 2;
    auto compute_tile = [&](int kt, int ob, const b_ops& bo) {
        OPUS_LDS_ADDR char* orow = s_out + ob + (16 * (kt % 2) + lm) * OP;
        static_for<(NQW + GN - 1) / GN>([&](auto pc) {
            constexpr int n0 = GN * decltype(pc)::value, NN = n0 + GN < NQW ? GN : NQW - n0;
            fp32x8_t c[NN] = {};
            static_for<NG * NN>([&](auto ic) {
                constexpr int gr = decltype(ic)::value / NN, j = decltype(ic)::value % NN;
                c[j] = wmma(q_frag[gr][n0 + j], bo.ds[gr], c[j]);
            });
            static_for<NG * NN>([&](auto ic) {
                constexpr int gr = decltype(ic)::value / NN, j = decltype(ic)::value % NN;
                if constexpr (n0 + j < 8) c[j] = wmma(do_frag[gr][n0 + j], bo.p[gr], c[j]);
            });
            // C' column: key 16 (kt % 2) + l % 16, d = col(n) + 8 g .. + 7
            static_for<NN>([&](auto jc) {
                constexpr int j = decltype(jc)::value;
                const int d = col(n0 + j) + 8 * g;
                if constexpr (F32) {
                    *reinterpret_cast<OPUS_LDS_ADDR fp32x4_t*>(orow + 4 * d) =
                        fp32x4_t{c[j][0], c[j][1], c[j][2], c[j][3]};
                    *reinterpret_cast<OPUS_LDS_ADDR fp32x4_t*>(orow + 4 * d + 16) =
                        fp32x4_t{c[j][4], c[j][5], c[j][6], c[j][7]};
                } else {
                    *reinterpret_cast<OPUS_LDS_ADDR bf16x8_t*>(orow + 2 * d) = to_bf16x8(c[j]);
                }
            });
        });
    };
    // Up to 64 record heads (2 waves a SIMD) B is double-buffered and the halves are stored by
    // async copies from LDS; with 96 / 128 heads (408 / 544 VGPRs of A) single B sets, and the
    // stores go through VGPRs in 4-row batches (the async copies' addresses would cost the second
    // wave a SIMD at 96 heads).
    constexpr int NBO = NG <= 2 ? 2 : 1;
    // half hh (output half ob) to the partial rows: wave w stores rows 8 w .. 8 w + 7, lane l the
    // 16 B pieces l + 32 k of a row.  dest: lane l holds the block's slots l and 32 + l.  Async
    // stores: a masked slot (dest < 0) stores its row to trash row `row` of set token % 64 (one set
    // for all tokens made the L2 lines of the 32 rows a hot spot), so that every half issues SH
    // async ops a wave; VGPR stores: masked slots store nothing, the row's last TAIL pieces go out
    // from all lanes (lanes l and l + TAIL store the same bytes), and the row is a scalar base:
    // writing EXEC or a store's address registers waits for the stores before (s_wait_xcnt).
    constexpr int PIECES = D * (F32 ? 4 : 2) / 16, NP = (PIECES + 31) / 32, SH = 8 * NP;
    constexpr int ROW_BYTES = D * (F32 ? 4 : 2), TAIL = PIECES % 32;
    auto piece = [&](auto kc) {
        constexpr int k = decltype(kc)::value;
        if constexpr (TAIL && k == NP - 1) return 512 * k + 16 * (lane % TAIL);
        else return 512 * k + 16 * lane;
    };
    const unsigned out_lds = lds_addr(out_smem) + 16 * lane;
    char* trash = reinterpret_cast<char*>(kargs.ptr_trash) + (token % 64) * 32 * ROW_BYTES;
    auto row_dst = [&](int dr) {
        return reinterpret_cast<char*>(kargs.ptr_partial) + (long)dr * ROW_BYTES + 16 * lane;
    };
    auto store_half = [&](int hh, int ob, int dest) {
        if constexpr (NG <= 2) {
            static_for<8>([&](auto rc) {
                const int row = 8 * wave + decltype(rc)::value;
                const int dr = __builtin_amdgcn_readlane(dest, row);
                char* dst = dr >= 0 ? row_dst(dr) : trash + row * ROW_BYTES + 16 * lane;
                static_for<NP>([&](auto kc) {
                    constexpr int k = decltype(kc)::value;
                    if (32 * k + lane < PIECES)
                        async_store16<512 * k, 1>(dst, out_lds + ob + row * OP);
                });
            });
        } else {
            static_for<2>([&](auto bc) {
                constexpr int r0 = 4 * decltype(bc)::value;
                fp32x4_t v[4][NP];
                static_for<4 * NP>([&](auto c) {
                    constexpr int rr = decltype(c)::value / NP, k = decltype(c)::value % NP;
                    v[rr][k] = *reinterpret_cast<const OPUS_LDS_ADDR fp32x4_t*>(
                        s_out + ob + (8 * wave + r0 + rr) * OP + piece(opus::number<k>{}));
                });
                static_for<4>([&](auto rc) {
                    constexpr int rr = decltype(rc)::value;
                    const int dr = __builtin_amdgcn_readlane(dest, 8 * wave + r0 + rr);
                    if (dr >= 0) {
                        char* row = reinterpret_cast<char*>(kargs.ptr_partial) + (long)dr * ROW_BYTES;
                        static_for<NP>([&](auto kc) {
                            __builtin_nontemporal_store(
                                v[rr][decltype(kc)::value],
                                reinterpret_cast<fp32x4_t*>(row + (unsigned)piece(kc)));
                        });
                    }
                });
            });
        }
    };

    // Async ops of block b, in order: the record copies of block b + 1 (CB a wave), the stores of
    // half 0 and of half 1 (SH each, async stores).  ROT: half h of block b goes to output buffer
    // (2 b + h) % 3; block b waits for its records at its top (the stores of block b - 1 may still
    // run), and before it writes its half 1 for the stores of half 0 of block b - 1 (that buffer's
    // last), so that a block's stores run under the next block's WMMAs.  Else (two buffers) block
    // b waits for its records and the stores of half 0 of block b - 1 at its top, and for those of
    // half 1 before it writes its half 1.  A block's dest values are read a block ahead.
    constexpr int CB = 2 * (8 * HP / 128);
    constexpr bool ROT = LY::ROT;
    int dn0 = dest_tok[lane], dn1 = dest_tok[32 + lane];
    for (int b = 0; b < nblk; ++b) {
        const int x = b & 1;
        const bool next = b + 1 < nblk;
        const int ob0 = ROT ? 2 * b % 3 * OUT : 0, ob1 = ROT ? (2 * b + 1) % 3 * OUT : OUT;
        if constexpr (ROT) {
            if (b > 0) wait_async<2 * SH>();
            else wait_async<0>();
        } else if (NG <= 2 && b > 0) {
            wait_async<SH>();
        } else {
            wait_async<0>();
        }
        wait_lds();
        lds_barrier();   // block b's records visible; buffer x ^ 1 and the half-0 buffer free
        const int dest0 = dn0, dest1 = dn1;
        if (next) {
            copy_block(b + 1, x ^ 1);
            dn0 = dest_tok[64 * (b + 1) + lane];
            dn1 = dest_tok[64 * (b + 1) + 32 + lane];
        }
        b_ops bo[NBO];
        static_for<NBO>([&](auto c) { load_b(x, decltype(c)::value, bo[decltype(c)::value]); });
        auto tile = [&](int kt, int ob) {
            b_ops& cur = bo[kt % NBO];
            if (NBO == 1 && kt > 0) load_b(x, kt, cur);
            compute_tile(kt, ob, cur);
            if (NBO == 2 && kt + 2 < 4) load_b(x, kt + 2, cur);
        };
        tile(0, ob0);
        tile(1, ob0);
        wait_lds();
        if (NG <= 2 && b > 0) {   // the half-1 buffer free: its last stores done
            if constexpr (ROT) {
                if (next) wait_async<SH + CB>();
                else wait_async<SH>();
            } else if (next) {
                wait_async<CB>();
            } else {
                wait_async<0>();
            }
        }
        lds_barrier();   // half 0 staged
        store_half(0, ob0, dest0);
        tile(2, ob1);
        tile(3, ob1);
        wait_lds();
        lds_barrier();   // half 1 staged
        store_half(1, ob1, dest1);
    }
    if constexpr (NG <= 2) wait_async<0>();   // the last copies read LDS
}

}   // namespace opus_sparse_mla_bwd::gfx1250
