// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Host entry points of the sparse MLA training backward (sparse_mla_bwd.cu), plain C so that pybind
// and ctypes can both call them.  Device addresses and the HIP stream are passed as int64.  Every
// launch returns a hipError_t, or one of the negative codes below for a call the kernels do not
// take, 0 on success.  qk_dim: the Q/K width, 576 or 512; one module holds the kernels of both.
// Strides are in elements.  q / o / do: the last dimension is contiguous and a token's heads fit
// 32-bit buffer offsets, (H - 1) * head_stride + width <= 2^30; the other tensors are dense, except
// lse (any strides) and the fp32 dkv rows (dkv_stride >= qk_dim).
#pragma once
#include <cstdint>

enum {
    SPARSE_MLA_BWD_ERR_HEADS = -1,   // dkv_partial: no kernel for these record heads
    SPARSE_MLA_BWD_ERR_TOPK = -2,    // dq: top-k > 2048 or not a multiple of 64
    // H outside 1..128, T < 1, KV rows of 4 GiB or more, or a CSR shape the transposition does not
    // take
    SPARSE_MLA_BWD_ERR_SHAPE = -3,
    SPARSE_MLA_BWD_ERR_ARGS = -4,     // dkv_reduce: missing dkv / ws, dkv_stride < qk_dim
    SPARSE_MLA_BWD_ERR_QK_DIM = -5,   // qk_dim not 576 or 512
    SPARSE_MLA_BWD_ERR_NO_CO = -6,    // the code object is not loaded
};

extern "C" {

// The register-pinned code object (opus_sparse_mla_bwd_gfx950_pin.co): dq for every head count and
// dkv_partial for records of 96 / 128 heads, both Q/K widths.  Required: load it once before the
// launches.
int sparse_mla_bwd_load_co(const char* path);
int sparse_mla_bwd_co_loaded();

// Heads per P / dS record (the dq -> dkv_partial workspace layout,
// opus_sparse_mla_bwd::record_heads).
int sparse_mla_bwd_record_heads(int num_heads);

// dq (K1): dQ [T, H, qk_dim] (dense), and the P / dS records.  delta (optional, 0): rowsum(O *
// dO) [T, H] fp32 (dense), for d_sink.  num_kv * qk_dim * 2 < 2^32; slots outside [0, num_kv) are
// masked (the CSR skips them as well).
int sparse_mla_bwd_dq(int64_t q, int64_t kv, int64_t dout, int64_t o, int64_t lse, int64_t indices,
                      int64_t dq, int64_t p, int64_t ds, int64_t delta, int num_tokens,
                      int num_heads, int topk, int num_kv, int qk_dim, float softmax_scale,
                      int q_token_stride, int q_head_stride, int do_token_stride,
                      int do_head_stride, int o_token_stride, int o_head_stride,
                      int lse_token_stride, int lse_head_stride, int64_t stream);

// Union items (gfx1250; gfx950 returns SPARSE_MLA_BWD_ERR_ARGS): an item is g consecutive tokens,
// its list the union of their top-k lists.  union: the lists of num_items items (indices
// [num_tokens, topk]: the last item may hold fewer tokens) into uidx (int32, -1 past the length)
// and umask (the item's tokens per entry, bit i: token i) [num_items, lp], lengths into ulen
// [num_items]; num_kv <= 81600, lp a multiple of 64 >= g * topk, g * topk <= 16384; half > 0
// (g <= 4): the lists in the group layout of two lists, tokens [0, half) and [half, g), with bnd
// [num_items] int2 = (list b's first entry, list a's end) (sparse_mla_bwd_gfx1250_union.cuh).
// dq_union: dq of num_tokens items as tokens of num_heads = g * tok_heads <= 128 heads over the
// lists (topk = lp <= 16384); tok_heads 0 is dq.  dkv_partial_seg: dkv_partial whose token t takes
// the Q / dO rows of t / seg.
int sparse_mla_bwd_union(int64_t indices, int num_items, int g, int topk, int num_tokens,
                         int num_kv, int lp, int64_t uidx, int64_t umask, int64_t ulen, int half,
                         int64_t bnd, int64_t stream);
int sparse_mla_bwd_dq_union(int64_t q, int64_t kv, int64_t dout, int64_t o, int64_t lse,
                            int64_t indices, int64_t dq, int64_t p, int64_t ds, int64_t delta,
                            int num_tokens, int num_heads, int topk, int num_kv, int qk_dim,
                            float softmax_scale, int q_token_stride, int q_head_stride,
                            int do_token_stride, int do_head_stride, int o_token_stride,
                            int o_head_stride, int lse_token_stride, int lse_head_stride,
                            int64_t umask, int64_t ulen, int tok_heads, int64_t stream);
int sparse_mla_bwd_dkv_partial_seg(int64_t q, int64_t dout, int64_t p, int64_t ds, int64_t dest,
                                   int64_t partial, int64_t trash, int num_tokens, int num_heads,
                                   int topk, int qk_dim, int partial_f32, int q_token_stride,
                                   int q_head_stride, int do_token_stride, int do_head_stride,
                                   int seg, int64_t stream);

// gfx1250 (gfx950 returns SPARSE_MLA_BWD_ERR_ARGS): dkv_partial_rf is dkv_partial_seg (Q/K 576,
// <= 96 heads) on the records of the asm kernel 1 (its C layout, lists of list_heads: one of 64, or
// above 64 heads the M96 kernel 1's two, 48 + 48 or 64 + 32); asm_launch runs kernel `symbol` of
// code object `co` (loaded once) on grid workgroups of 128 threads with the kernarg_bytes of kernel
// arguments at host address kernarg.
int sparse_mla_bwd_dkv_partial_rf(int64_t q, int64_t dout, int64_t p, int64_t ds, int64_t dest,
                                  int64_t partial, int64_t trash, int num_tokens, int num_heads,
                                  int topk, int q_token_stride, int q_head_stride,
                                  int do_token_stride, int do_head_stride, int seg,
                                  int list_heads, int64_t stream);
int sparse_mla_bwd_asm_launch(const char* co, const char* symbol, int64_t kernarg,
                              int kernarg_bytes, int grid, int64_t stream);
// gfx1250 (gfx950 returns SPARSE_MLA_BWD_ERR_ARGS): the asm kernel 1's lists in the pre-pass format
// from the run's lists idx [n, width] int32 (rows ld >= width apart; top-k, or union lists with
// umask [n, width] uint8 at the same stride and their lens): rows [n, width] (a row outside [0,
// num_kv) becomes the list's first row, or 0, with no bits), unless 0 out [n, width] (the lists),
// meta [n] int4 (the M96 kernel 1's tiles) and, unless 0, vmeta [n] int4 (dkv_partial_v2's on the
// M96 items; with bnd, union's of half > 0, their group layout's); umask 0: tokens, lens [n] =
// width written. width and ld multiples of 4; idx, rows, out, meta and vmeta 16-byte aligned.
int sparse_mla_bwd_k1_lists(int64_t idx, int64_t umask, int n, int width, int ld, int num_kv,
                            int64_t rows, int64_t out, int64_t lens, int64_t meta, int64_t vmeta,
                            int64_t bnd, int64_t stream);
// gfx1250 (gfx950 returns SPARSE_MLA_BWD_ERR_ARGS), with AITER_OPUS_V2=1: dkv_partial_v2 is the
// dkv_partial of pairs of the asm kernel 1's lists over their unions in the group layout (meta
// (a_blk, 0, b0, b_blk) a pair; sparse_mla_bwd_gfx1250_dkv_partial_v2.cuh; mode 1 / 2: the M96
// kernel 1's items, sparse_mla_bwd_gfx1250_dkv_partial96_v2.cuh), and pair_prepass
// builds them (sparse_mla_bwd_gfx1250_pair.cu): pairs of items of item_tokens (1 or 2) tokens of
// topk [num_tokens, topk_k <= 2048] (row stride topk_stride; num_tokens a multiple of 2
// item_tokens) as rows1 [2 pairs, list_stride + 64] (list_stride = item_tokens topk_k rounded up
// to 32; kernel 1's lists), lens1 [2 pairs], uni [pairs, union_stride] (>= 2 list_stride, a
// multiple of 4) and meta [pairs] int4, rows1 and uni 16-byte aligned. A slot outside [0, num_kv)
// is masked.
int sparse_mla_bwd_dkv_partial_v2(int64_t q, int64_t dout, int64_t p, int64_t ds, int64_t dest,
                                  int64_t partial, int64_t trash, int num_tokens, int topk, int seg,
                                  int64_t meta, int topk_tok, int q_rows, int b_row, int mode,
                                  int rows, int64_t stream);
int sparse_mla_bwd_pair_prepass(int64_t topk, int num_tokens, int topk_k, int topk_stride,
                                int num_kv, int item_tokens, int64_t rows1, int64_t lens1,
                                int64_t uni, int64_t meta, int list_stride, int union_stride,
                                int64_t stream);
// union_pairs (gfx1250, sparse_mla_bwd_gfx1250_pair.cu): the same layout from OPUS's union lists
// of items 2p and 2p + 1 (sparse_mla_bwd_union's uidx / umask [n_items, lp], rows ld >= lp apart,
// ulen; n_items even, lp and ld multiples of 64, lp up to 16384, num_kv <= 81600): rows1 [n_items,
// lp + 64], lens1 [n_items], uni [n_items / 2, union_stride >= 2 lp, a multiple of 4] and meta
// [n_items / 2] int4; uidx, umask, rows1 and uni 16-byte aligned.
int sparse_mla_bwd_union_pairs(int64_t uidx, int64_t umask, int64_t ulen, int n_items, int lp,
                               int ld, int num_kv, int64_t rows1, int64_t lens1, int64_t uni,
                               int64_t meta, int union_stride, int64_t stream);

// CSR of one chunk: dest[t * topk + slot] (partial row, -1 for masked slots) and row_ptr[num_kv +
// 1].  The transposition (num_kv <= 81600, tokens <= 65280) needs csr_ws_bytes of workspace; the
// radix-sort fallback needs keys / inv [n] int32 and csr_temp_bytes of temporary storage.
int64_t sparse_mla_bwd_csr_ws_bytes(int num_kv);
int64_t sparse_mla_bwd_csr_temp_bytes(int n, int num_kv);
int sparse_mla_bwd_csr_transpose(int64_t indices, int num_tokens, int topk, int num_kv,
                                 int64_t dest, int64_t row_ptr, int64_t ws, int64_t stream);
int sparse_mla_bwd_csr_sort(int64_t indices, int n, int num_kv, int64_t keys, int64_t inv,
                            int64_t row_ptr, int64_t temp, int64_t temp_bytes, int64_t dest,
                            int64_t stream);

// dkv_partial (K2'): the dKV row of each (token, slot) to partial[dest] (bf16, or fp32 with
// partial_f32); trash: 4,718,592 B (64 sets of 32 rows of partial_f32).
int sparse_mla_bwd_dkv_partial(int64_t q, int64_t dout, int64_t p, int64_t ds, int64_t dest,
                               int64_t partial, int64_t trash, int num_tokens, int num_heads,
                               int topk, int qk_dim, int partial_f32, int q_token_stride,
                               int q_head_stride, int do_token_stride, int do_head_stride,
                               int64_t stream);

// dkv_reduce (K3): dKV rows = merge-path sums of each KV row's partial rows.  dkv_bf16 0: write (or
// with accumulate, add to) the fp32 dkv (row r at dkv + r * dkv_stride); set: write the bf16 sum
// there (dense; dkv is read only with accumulate and may be 0 without it). ws:
// dkv_reduce_ws_rows(n_entries, num_kv, qk_dim) rows of qk_dim fp32; n_entries: the capacity of
// partial in rows.
int64_t sparse_mla_bwd_dkv_reduce_ws_rows(int64_t n_entries, int num_kv, int qk_dim);
int sparse_mla_bwd_dkv_reduce(int64_t partial, int64_t row_ptr, int64_t dkv, int64_t dkv_bf16,
                              int num_kv, int qk_dim, int accumulate, int partial_f32, int64_t ws,
                              int64_t n_entries, int dkv_stride, int64_t stream);

// d_sink [H] fp32 = -sum_t exp(sink[h] - lse[t, h]) * delta[t, h] over all T tokens (delta from
// dq): one launch, deterministic; ws: dsink_ws_bytes(H) bytes, no initial value needed.
int64_t sparse_mla_bwd_dsink_ws_bytes(int num_heads);
int sparse_mla_bwd_dsink(int64_t sink, int64_t lse, int64_t delta, int num_tokens, int num_heads,
                         int64_t d_sink, int64_t ws, int lse_token_stride, int lse_head_stride,
                         int64_t stream);

}   // extern "C"
