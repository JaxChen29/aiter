// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Kernel 2 of the sparse MLA backward's split path on gfx1250 (Q/K 576, V/O 512): dKV of each pair
// of kernel 1's lists from kernel 1's P and dS records, by fp32 atomics into dkv (waves on the
// first AID) and dkv_copy (the second AID), which the caller adds to dkv afterwards. The kernel is
// poc_kl 099d95a8's mi400/mla_bwd/opus_pipe/grp_atom_dkv_partial.cuh (the harness's
// libopus_grp_atom_e.so) but for its entry gate, its q rows bounded per list and by the call's last
// row (H = 12: lists of 60 rows, the last pair short) and no dkv row added for an empty pair. The
// definitions it takes from the OPUS port's headers (aiter fork 5a02d2069, csrc/kernels/
// opus_sparse_mla_bwd/sparse_mla_bwd_{common,gfx1250_common,gfx1250_dkv_partial}.cuh) are copied
// below as they are.
#include "aiter_hip_common.h"

#include "aiter_ctypes_error.h"
#include "aiter_tensor.h"
#include <opus/opus.hpp>

AITER_CTYPES_ERROR_DEF

namespace {

// ---- sparse_mla_bwd_common.cuh ----

template <int QK_DIM_>
struct sparse_mla_bwd_traits
{
    static constexpr int QK_DIM    = QK_DIM_;
    static constexpr int V_DIM     = 512;
    static constexpr int ROW_LINES = QK_DIM / 64; // 128 B lines of a KV row: 9 / 8
};

struct sparse_mla_bwd_dkv_partial_kargs
{
    const opus::bf16_t* ptr_q;  // [T, H, D_qk]
    const opus::bf16_t* ptr_do; // [T, H, D_v]
    const opus::bf16_t* ptr_p;
    const opus::bf16_t* ptr_ds;
    // [T * topk]: partial row of (t, slot) in CSR (KV row, token) order; -1 = masked slot
    const int* ptr_dest;
    // [n_valid, D_qk] bf16 (fp32 with partial_f32), rows grouped by KV row
    void* ptr_partial;
    // 36,864 B: the rows of masked slots (never read), so the partial-row stores need no branch
    void* ptr_trash;
    int num_tokens;
    int num_heads;
    int topk;
    int q_token_stride;
    int q_head_stride;
    int do_token_stride;
    int do_head_stride;
};

// ---- sparse_mla_bwd_gfx1250_common.cuh ----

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

constexpr int WAVE = 32;
constexpr int OOB  = 0x40000000; // a buffer offset past every range: loads give 0, stores nothing

// One ds_load_tr16_b128: each 8-lane group transposes an 8 x 8 block of 16-bit elements.  With
// lanes 0-7 / 8-15 addressing rows 0-7 at columns c0 / c1 (8 elements each) and lanes 16-23 /
// 24-31 rows 8-15 at c0 / c1, lane l gets column l % 8 of block (l % 16 < 8 ? c0 : c1) for rows
// 8 (l / 16) .. 8 (l / 16) + 7: half of a WMMA A / B operand whose rows are the K index.
// (OPUS_LDS_ADDR is empty in the host pass, where the LDS builtins do not take the pointers.)
__device__ __forceinline__ bf16x8_t lds_tr_load(const OPUS_LDS_ADDR char* p)
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(
        bf16x8_t,
        __builtin_amdgcn_ds_load_tr16_b128_v8i16(
            reinterpret_cast<OPUS_LDS_ADDR opus::i16x8_t*>(const_cast<OPUS_LDS_ADDR char*>(p))));
#else
    (void)p;
    return bf16x8_t{};
#endif
}
__device__ __forceinline__ bf16x16_t join(bf16x8_t lo, bf16x8_t hi)
{ return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }
__device__ __forceinline__ fp32x8_t wmma(bf16x16_t a, bf16x16_t b, fp32x8_t c)
{ return __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, a, false, b, (short)0, c, false, false); }
// 16 B from global address g to LDS byte address lds (both per lane); IOFF moves both, CPOL is
// the cache policy (1: non-temporal, for data used once).  The LDS address is an integer, so the
// copy has no alias scope and the waitcnt pass does not make the scoped LDS reads wait for it:
// the kernels wait for it themselves (s_wait_asynccnt).
template <int IOFF = 0, int CPOL = 0>
__device__ __forceinline__ void async_copy16(const void* g, unsigned lds)
{
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_global_load_async_to_lds_b128((__attribute__((address_space(1))) i32x4_t*)(g),
                                                   (OPUS_LDS_ADDR i32x4_t*)(__UINTPTR_TYPE__)lds,
                                                   IOFF,
                                                   CPOL);
#else
    (void)g;
    (void)lds;
#endif
}
__device__ __forceinline__ unsigned lds_addr(const void* p)
{ return (unsigned)(__UINTPTR_TYPE__)p; }
template <int N>
__device__ __forceinline__ void wait_async()
{ __builtin_amdgcn_s_wait_asynccnt(N); }
__device__ __forceinline__ void wait_lds()
{
#if defined(__HIP_DEVICE_COMPILE__)
    opus::s_wait_dscnt(0_I);
#endif
}
// s_barrier without a memory fence (a workgroup fence would also wait for the global stores):
// the caller waits for its own LDS and async ops first; the signal fences keep the compiler from
// moving LDS accesses across it.
__device__ __forceinline__ void lds_barrier()
{
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    opus::sync_threads();
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
}

// ---- sparse_mla_bwd_gfx1250_dkv_partial.cuh ----

template <class T, int HP, bool F32>
struct dkv_partial_layout
{
    static constexpr int NG = (HP + 31) / 32;
    static constexpr int QP = T::QK_DIM * 2 + 16, DP = T::V_DIM * 2 + 16; // staging rows
};

// ---- grp_atom_dkv_partial.cuh ----

// dkv_partial of list pairs with fp32 dKV atomics in the group layout (the harness's grp=1 path):
// pair_tg_atom's kernel, one 8-wave CTA a pair, on the pair's union ordered by membership pattern
// (list 0's own rows, the shared ones, list 1's own; packed), so list 0 holds union blocks
// 0 .. a_blk - 1 and list 1 blocks b0 .. b0 + b_blk - 1 (pair_tg_atom's meta with no shared
// blocks: a_blk, 0, b0, b_blk) and a list's record block r is its r-th union block.  Only the
// present lists' records are copied, into compact LDS slots; each key tile runs one pass per
// present list (its 2 head groups into all 5 column tiles' fp32 accumulators), then the tile is
// staged and its rows go out by atomics as in pair_tg_atom.  Kernel 1's RF records.
// aiter: it runs only if *mode == run_if; list 0's q rows are its first b_row, list 1's the b_row
// after them, all below q_rows.
template <class T>
__global__
    __launch_bounds__(256,
                      2) void dkv_partial_grp_atom_kernel(sparse_mla_bwd_dkv_partial_kargs kargs,
                                                          int seg,
                                                          const int4* meta,
                                                          int topk_tok,
                                                          int b_row,
                                                          int q_rows,
                                                          const int* mode,
                                                          int run_if)
{
    if(*mode != run_if)
        return;
    constexpr int HP = 128;
    using LY         = dkv_partial_layout<T, HP, false>;
    constexpr int NG = LY::NG, QP = LY::QP, DP = LY::DP;
    constexpr int D = T::QK_DIM, NL = 4, NQW = NL + 1, OPA = D * 4 + 16, OUT = 32 * OPA;
    constexpr int RT = 2 * 8192; // a block's records of one tensor: 2 slots of 64 keys x 64 heads
    constexpr int OUT_SMEM = 2 * OUT > 32 * QP + 32 * DP ? 2 * OUT : 32 * QP + 32 * DP;
    // output halves (also the prologue staging) | [buf][ds | p] record slots
    __shared__ __attribute__((aligned(16))) char out_smem[OUT_SMEM];
    __shared__ __attribute__((aligned(16))) char rec_smem[4 * RT];
    OPUS_LDS_ADDR char* s_out = (OPUS_LDS_ADDR char*)out_smem;
    OPUS_LDS_ADDR char* s_rec = (OPUS_LDS_ADDR char*)rec_smem;

    const int qt = opus::block_id_x(), token = qt * seg;
    const int tid  = opus::thread_id_x();
    const int lane = tid % WAVE, g = lane / 16, lm = lane % 16;
    const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE), half = wave / 4, w = wave % 4;
    const int num_heads  = min(kargs.num_heads, q_rows - qt * kargs.num_heads); // the pair's rows
    const int* dest_tok  = kargs.ptr_dest + (long)token * kargs.topk;
    float* const dkv_aid = reinterpret_cast<float*>(
        __builtin_amdgcn_readfirstlane(__builtin_amdgcn_s_sendmsg_rtn(135) >> 18 & 1)
            ? kargs.ptr_trash
            : kargs.ptr_partial);
    const int4 mt  = meta[qt];
    const int nblk = __builtin_amdgcn_readfirstlane(mt.w ? mt.z + mt.w : mt.x);
    auto mask      = [&](int b) { return int(b < mt.x) | int(b >= mt.z && b - mt.z < mt.w) << 1; };

    // ---- records: block b's present lists into slots 0, 1 in list order (list t's next record
    // block rc[t]) ----
    const long tb          = (long)topk_tok * 128;
    const char* g_rds      = reinterpret_cast<const char*>(kargs.ptr_ds) + 2 * qt * tb;
    const char* g_rp       = reinterpret_cast<const char*>(kargs.ptr_p) + 2 * qt * tb;
    const unsigned rec_lds = lds_addr(rec_smem);
    int rc[2]              = {};
    auto copy_block        = [&](int x, int pm) {
        static_for<2>([&](auto tc) {
            constexpr int t = decltype(tc)::value;
            if(pm >> t & 1)
            {
                const int s   = t && (pm & 1);
                const long go = t * tb + (long)rc[t] * 8192;
                static_for<2>([&](auto kc) {
                    const int c      = (tid + 256 * decltype(kc)::value) * 16;
                    const unsigned l = rec_lds + x * 2 * RT + s * 8192 + c;
                    async_copy16<0, 1>(g_rds + go + c, l);
                    async_copy16<0, 1>(g_rp + go + c, l + RT);
                });
                ++rc[t];
            }
        });
    };
    copy_block(0, mask(0));

    // ---- A fragments: Q^T / dO^T [16 d x 32 heads] per head group, staged 32 heads at a time ----
    auto g_q  = opus::make_gmem(kargs.ptr_q + (long)qt * kargs.q_token_stride,
                                (unsigned)(((num_heads - 1) * kargs.q_head_stride + D) * 2));
    auto g_do = opus::make_gmem(kargs.ptr_do + (long)qt * kargs.do_token_stride,
                                (unsigned)(((num_heads - 1) * kargs.do_head_stride + 512) * 2));
    OPUS_LDS_ADDR char* s_q  = s_out;
    OPUS_LDS_ADDR char* s_do = s_out + 32 * QP;
    const int a_lane = (8 * g + lane % 8), a_hi = 16 * ((lane / 8) % 2);
    auto col = [&](int n) { return n < NL ? 256 * half + 64 * w + 16 * n : 512 + 16 * w; };
    bf16x16_t q_frag[NG][NQW], do_frag[NG][NL];
    // a group's staging values: 8 lanes stage a 128 B line of head row tid / 8, 16 B piece tid % 8
    struct stage_regs
    { bf16x8_t q[T::ROW_LINES], d[8]; };
    auto stage_load = [&](auto gc) {
        constexpr int gr = decltype(gc)::value;
        stage_regs v;
        const int r = tid / 8, h = 32 * gr + r, lh = h % 64;
        const int hr  = h < 64 ? h : b_row + lh; // list 1's heads from row b_row
        const bool in = lh < b_row && hr < num_heads;
        const int qo  = in ? hr * kargs.q_head_stride : OOB;
        const int dO  = in ? hr * kargs.do_head_stride : OOB;
        static_for<T::ROW_LINES>([&](auto kc) {
            constexpr int kk = decltype(kc)::value;
            const int c      = 8 * kk + tid % 8;
            v.q[kk]          = g_q.template load<8>(qo + 8 * c);
            if constexpr(kk < 8)
                v.d[kk] = g_do.template load<8>(dO + 8 * c);
        });
        return v;
    };
    auto stage_store = [&](const stage_regs& v) {
        const int r = tid / 8;
        static_for<T::ROW_LINES>([&](auto kc) {
            constexpr int kk                                                  = decltype(kc)::value;
            const int c                                                       = 8 * kk + tid % 8;
            *reinterpret_cast<OPUS_LDS_ADDR bf16x8_t*>(s_q + r * QP + 16 * c) = v.q[kk];
            if constexpr(kk < 8)
                *reinterpret_cast<OPUS_LDS_ADDR bf16x8_t*>(s_do + r * DP + 16 * c) = v.d[kk];
        });
    };
    // group gr + 1's global loads go out before group gr's LDS staging and transposes
    stage_regs st = stage_load(opus::number<0>{});
    static_for<NG>([&](auto gc) {
        constexpr int gr = decltype(gc)::value;
        if constexpr(gr > 0)
        {
            wait_lds();
            lds_barrier(); // the previous group's reads done
        }
        stage_store(st);
        if constexpr(gr + 1 < NG)
            st = stage_load(opus::number<gr + 1>{});
        wait_lds();
        lds_barrier();
        static_for<NQW>([&](auto nc) {
            constexpr int n             = decltype(nc)::value;
            const OPUS_LDS_ADDR char* p = s_q + a_lane * QP + 2 * col(n) + a_hi;
            q_frag[gr][n]               = join(lds_tr_load(p), lds_tr_load(p + 16 * QP));
            if constexpr(n < NL)
            {
                const OPUS_LDS_ADDR char* pd = s_do + a_lane * DP + 2 * col(n) + a_hi;
                do_frag[gr][n]               = join(lds_tr_load(pd), lds_tr_load(pd + 16 * DP));
            }
        });
    });
    // B of slot s, tile kt (RF): key 16 (kt % 2) + l % 16 of tile kt / 2, heads 8 (l / 16) .. of
    // head group hg
    struct b_ops
    { bf16x16_t ds[2], p[2]; };
    const OPUS_LDS_ADDR char* rf_lane = s_rec + lm * 16 + g * 512;
    auto lds16                        = [](const OPUS_LDS_ADDR char* p) {
        return *reinterpret_cast<const OPUS_LDS_ADDR bf16x8_t*>(p);
    };
    auto load_b = [&](int x, int kt, int s, b_ops& bo) {
        const OPUS_LDS_ADDR char* rr =
            rf_lane + x * 2 * RT + s * 8192 + kt / 2 * 4096 + kt % 2 * 256;
        static_for<2>([&](auto hc) {
            constexpr int hg            = decltype(hc)::value;
            const OPUS_LDS_ADDR char* p = rr + hg * 2048;
            bo.ds[hg]                   = join(lds16(p), lds16(p + 1024));
            bo.p[hg]                    = join(lds16(p + RT), lds16(p + RT + 1024));
        });
    };
    // row 4 wave + i of the half in output buffer ob, for dKV row dest (lane l holds the block's
    // slots l and 32 + l of the half's dest register): its values read from LDS (dr < 0: none)
    struct row_vals
    {
        int dr;
        float v[D / 32];
    };
    auto read_row = [&](int ob, int dest, int i) {
        row_vals r;
        const int row                = 4 * wave + i;
        r.dr                         = __builtin_amdgcn_readlane(dest, row);
        const OPUS_LDS_ADDR float* s = (const OPUS_LDS_ADDR float*)(s_out + ob + row * OPA) + lane;
        if(r.dr >= 0)
            static_for<D / 32>([&](auto kc) {
                constexpr int k = decltype(kc)::value;
                r.v[k]          = s[32 * k];
            });
        return r;
    };
    // buffer atomics: the row as scalar offset, lane l's float l + 32 k at voffset 4 l + 128 k;
    // device scope, not returning
    auto g_dkv        = opus::make_gmem(dkv_aid, 0xffffffffu);
    constexpr int AUX = opus::make_atomic_cpol(opus::atomic_scope::dev, false);
    auto add_row      = [&](const row_vals& r) {
        if(r.dr < 0)
            return;
        static_for<D / 32>([&](auto kc) {
            constexpr int k = decltype(kc)::value;
            g_dkv.template _atomic_add<1>(
                r.v[k], 4 * lane, r.dr * (D * 4), opus::number<128 * k>{}, opus::number<AUX>{});
        });
    };
    // A block whose passes are lists A... (pass s: slot s's records): tiles 0, 1 into buffer 0
    // while the rows of src (the previous block's half 1) add, barrier, tiles 2, 3 into buffer 1
    // while half 0's rows add.  Tile kt adds rows 2 (kt % 2), + 1, row q around pass q NP / 2
    // (before its WMMAs on half 1, after them on half 0: a SIMD's two waves alternate).
    auto body = [&]<int... A>(int x, std::integer_sequence<int, A...>, int src, int dest0) {
        constexpr int NP = sizeof...(A), AS[] = {A...};
        b_ops bo[2];
        load_b(x, 0, 0, bo[0]);
        static_for<4>([&](auto kc) {
            constexpr int kt = decltype(kc)::value;
            if constexpr(kt == 2)
            {
                wait_lds();
                lds_barrier(); // half 0 staged; buffer 1's atomics read
            }
            const bool rope = kt / 2 == half;
            row_vals r[2];
            fp32x8_t c[NQW] = {};
            static_for<NP>([&](auto sc) {
                constexpr int s = decltype(sc)::value, n = kt * NP + s, a = 2 * AS[s];
                if constexpr(n + 1 < 4 * NP)
                    load_b(x, (n + 1) / NP, (n + 1) % NP, bo[(n + 1) % 2]);
                static_for<2>([&](auto qc) {
                    constexpr int q = decltype(qc)::value;
                    if constexpr(q * NP / 2 == s)
                    {
                        r[q] = read_row(kt < 2 ? OUT : 0, kt < 2 ? src : dest0, 2 * (kt % 2) + q);
                        if(half)
                            add_row(r[q]);
                    }
                });
                const b_ops& cur = bo[n % 2];
                static_for<2 * NQW>([&](auto ic) {
                    constexpr int hg = decltype(ic)::value / NQW, j = decltype(ic)::value % NQW;
                    if(j < NL || rope)
                        c[j] = wmma(q_frag[a + hg][j], cur.ds[hg], c[j]);
                });
                static_for<2 * NL>([&](auto ic) {
                    constexpr int hg = decltype(ic)::value / NL, j = decltype(ic)::value % NL;
                    c[j] = wmma(do_frag[a + hg][j], cur.p[hg], c[j]);
                });
                static_for<2>([&](auto qc) {
                    constexpr int q = decltype(qc)::value;
                    if constexpr(q * NP / 2 == s)
                        if(!half)
                            add_row(r[q]);
                });
            });
            // C' column: key 16 (kt % 2) + l % 16, d = col(j) + 8 g .. + 7
            OPUS_LDS_ADDR char* orow = s_out + (kt < 2 ? 0 : OUT) + (16 * (kt % 2) + lm) * OPA;
            static_for<NQW>([&](auto jc) {
                constexpr int j = decltype(jc)::value;
                if(j == NL && !rope)
                    return;
                OPUS_LDS_ADDR char* o = orow + 4 * (col(j) + 8 * g);
                *reinterpret_cast<OPUS_LDS_ADDR fp32x4_t*>(o) =
                    fp32x4_t{c[j][0], c[j][1], c[j][2], c[j][3]};
                *reinterpret_cast<OPUS_LDS_ADDR fp32x4_t*>(o + 16) =
                    fp32x4_t{c[j][4], c[j][5], c[j][6], c[j][7]};
            });
        });
    };

    // Block b: wait for its records, barrier (buffer x ^ 1 free, block b - 1's half 1 staged and
    // its half 0's atomics read), block b + 1's copies, then the passes of its present lists.
    int dn0 = dest_tok[lane], dn1 = dest_tok[32 + lane], dprev = -1; // no rows: none added
    for(int b = 0; b < nblk; ++b)
    {
        const int x = b & 1, pm = mask(b);
        wait_async<0>();
        wait_lds();
        lds_barrier();
        const int dest0 = dn0, dest1 = dn1, src = b > 0 ? dprev : -1;
        if(b + 1 < nblk)
        {
            copy_block(x ^ 1, mask(b + 1));
            dn0 = dest_tok[64 * (b + 1) + lane];
            dn1 = dest_tok[64 * (b + 1) + 32 + lane];
        }
        if(pm == 1)
            body(x, std::integer_sequence<int, 0>{}, src, dest0);
        else if(pm == 2)
            body(x, std::integer_sequence<int, 1>{}, src, dest0);
        else
            body(x, std::integer_sequence<int, 0, 1>{}, src, dest0);
        dprev = dest1;
    }
    wait_lds();
    lds_barrier(); // the last half 1 staged
    static_for<4>([&](auto i) { add_row(read_row(OUT, dprev, decltype(i)::value)); });
}

} // namespace

// dKV of the pairs of kernel 1's lists, one 256-thread workgroup a pair, into dkv and dkv_copy
// (fp32, added into), if mode[0] == run_if: q [T, H, 576] and dO [T, H, 512] bf16, list l's q rows
// list_rows l .. list_rows (l + 1) - 1 of the [T H] rows (64, or 60 at H = 12, the last list's
// short or empty); p and ds kernel 1's records [2 pairs, slots, 64] bf16 (slots: kernel 1's list
// stride); uni the pairs' union rows [pairs, union stride], -1 past each union up to its last
// 64-entry block; meta [pairs] int4 (a_blk, 0, b0, b_blk). The layout is
// sparse_mla_bwd_pair_row_prepass's.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    sparse_mla_bwd_split_dkv,
    (aiter_tensor_t * q,
     aiter_tensor_t* dO,
     aiter_tensor_t* p,
     aiter_tensor_t* ds,
     aiter_tensor_t* uni,
     aiter_tensor_t* dkv,
     aiter_tensor_t* dkv_copy,
     aiter_tensor_t* meta,
     aiter_tensor_t* mode,
     int run_if,
     int list_rows,
     hipStream_t stream),
    (q, dO, p, ds, uni, dkv, dkv_copy, meta, mode, run_if, list_rows, stream))
{
    const int pairs = meta->size(0);
    if(pairs == 0)
        return;
    const int64_t q_rows = q->numel() / 576;
    AITER_CHECK(list_rows >= 1 && list_rows <= 64 && q_rows <= INT32_MAX &&
                    (pairs - 1) * 2 * static_cast<int64_t>(list_rows) < q_rows &&
                    q_rows <= 2 * static_cast<int64_t>(list_rows) * pairs,
                "sparse_mla_bwd_split_dkv: ",
                pairs,
                " pairs of ",
                list_rows,
                "-row lists for ",
                q_rows,
                " q rows");
    HipDeviceGuard device_guard{q->device_id};
    // a pair's 2 list_rows q rows from row 2 list_rows p, its second list's heads from row
    // list_rows; its union rows at seg * topk = union stride
    const sparse_mla_bwd_dkv_partial_kargs kargs{static_cast<const bf16_t*>(q->data_ptr()),
                                                 static_cast<const bf16_t*>(dO->data_ptr()),
                                                 static_cast<const bf16_t*>(p->data_ptr()),
                                                 static_cast<const bf16_t*>(ds->data_ptr()),
                                                 static_cast<const int*>(uni->data_ptr()),
                                                 dkv->data_ptr(),
                                                 dkv_copy->data_ptr(),
                                                 2 * pairs,
                                                 2 * list_rows,
                                                 static_cast<int>(uni->size(1)),
                                                 2 * list_rows * 576,
                                                 576,
                                                 2 * list_rows * 512,
                                                 512};
    hipLaunchKernelGGL(dkv_partial_grp_atom_kernel<sparse_mla_bwd_traits<576>>,
                       dim3(pairs),
                       dim3(256),
                       0,
                       stream,
                       kargs,
                       1,
                       static_cast<const int4*>(meta->data_ptr()),
                       static_cast<int>(p->size(1)),
                       list_rows,
                       static_cast<int>(q_rows),
                       static_cast<const int*>(mode->data_ptr()),
                       run_if);
    HIP_CALL(hipGetLastError());
}
