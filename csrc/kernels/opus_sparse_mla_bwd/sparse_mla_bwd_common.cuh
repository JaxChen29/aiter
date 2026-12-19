// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// What the host launchers and every sparse MLA backward kernel share: the shape traits of a Q/K
// width, the kernel arguments and the layout of the P / dS records.  Host-safe.
//
// The pipeline of one chunk of tokens (with the stage labels K1 .. K3):
//   dq          (K1)  delta, S / P / dP / dS and dQ per token; writes P and dS as bf16 records
//   csr               per KV row, the (token, slot) pairs that use it (transposition or sort)
//   dkv_partial (K2') per (token, slot): its dKV row (dS^T Q + P^T dO) to the partial rows,
//                     grouped by KV row
//   dkv_reduce  (K3)  merge-path sums of each KV row's partial rows into dKV
//   dsink             once per call with an attention sink: d_sink = -sum_t exp(sink - lse) * delta
#pragma once
#include <opus/opus.hpp>

// Shapes of one Q/K width: 576 (512 latent + 64 rope: GLM-5.x, Kimi-K3.1) or 512 (DeepSeek-V4, K =
// V).
template<int QK_DIM_>
struct sparse_mla_bwd_traits {
    static_assert(QK_DIM_ == 576 || QK_DIM_ == 512, "Q/K width: 576 or 512");
    static constexpr int QK_DIM = QK_DIM_;
    static constexpr int V_DIM = 512;
    static constexpr int WAVE_SIZE = 64;
    // a P / dS record block, the dq and dkv_partial loop step
    static constexpr int BLOCK_KEYS = 64;
    static constexpr int TILE_KEYS = 32;    // a dq KV tile
    static constexpr int TOPK_MAX = 2048;   // dq keeps the token's whole index row in LDS

    using D_DATA = opus::bf16_t;
    using D_ACC = float;
    static constexpr int MMA_M = 16;
    static constexpr int MMA_N = 16;
    static constexpr int MMA_K = 32;

    static constexpr int ROW_CHUNKS = QK_DIM / 8;      // 16 B chunks of a KV row
    static constexpr int ROW_LINES = ROW_CHUNKS / 8;   // 128 B lines of a KV row: 9 / 8
    static constexpr int QK_STEPS = QK_DIM / MMA_K;    // MFMA K steps of S / dP: 18 / 16
    static constexpr int DQ_TILES = QK_DIM / MMA_N;    // 16-column dQ tiles: 36 / 32
    // dq KV tile in LDS: [128 B line (9 / 8)][brick (4)]; a brick is 8 rows x one 128 B line + 32
    // B, so that bricks start on other banks; key n sits in brick n % 4, row (n % 32) / 4.
    static constexpr int BRICK_BYTES = 8 * 128 + 32;
    static constexpr int LINE_BYTES = 4 * BRICK_BYTES;
    static constexpr int TILE_BYTES = ROW_LINES * LINE_BYTES;   // 38,016 / 33,792
};

// q / o / do are read with element strides per token and per head (the last dimension is
// contiguous); lse with strides per token and per head.  The host keeps a token's heads within
// 32-bit buffer offsets: (H - 1) * head_stride + width <= 2^30 elements.  The other tensors are
// dense.

// dq (K1).  Field order is the kernel argument ABI of the prebuilt code object.
struct sparse_mla_bwd_dq_kargs {
    const opus::bf16_t* ptr_q;    // [T, H, D_qk]
    const opus::bf16_t* ptr_kv;   // [num_kv, D_qk]
    const opus::bf16_t* ptr_do;   // [T, H, D_v]
    const opus::bf16_t* ptr_o;    // [T, H, D_v]
    const float* ptr_lse;         // [T, H], natural log, includes the sink
    const int* ptr_indices;       // [T, topk], -1 = masked slot
    opus::bf16_t* ptr_dq;         // [T, H, D_qk]
    opus::bf16_t* ptr_p;          // P records (opus_sparse_mla_bwd::record_offset)
    opus::bf16_t* ptr_ds;         // dS records, dS times softmax_scale
    int num_tokens;
    int num_heads;
    int topk;
    int num_kv;
    float softmax_scale;
    float* ptr_delta;   // optional [T, H]: delta = rowsum(O * dO), for d_sink
    int q_token_stride;
    int q_head_stride;
    int do_token_stride;
    int do_head_stride;
    int o_token_stride;
    int o_head_stride;
    int lse_token_stride;
    int lse_head_stride;
};

// dkv_partial (K2').
struct sparse_mla_bwd_dkv_partial_kargs {
    const opus::bf16_t* ptr_q;    // [T, H, D_qk]
    const opus::bf16_t* ptr_do;   // [T, H, D_v]
    const opus::bf16_t* ptr_p;
    const opus::bf16_t* ptr_ds;
    // [T * topk]: partial row of (t, slot) in CSR (KV row, token) order; -1 = masked slot
    const int* ptr_dest;
    // [n_valid, D_qk] bf16 (fp32 with partial_f32), rows grouped by KV row; gfx1250's
    // dkv_partial_v2 writes the rows of masked slots to trash rows past num_tokens topk rows
    void* ptr_partial;
    // 36,864 B: the rows of masked slots (never read) of the other dkv_partial kernels, so their
    // partial-row stores need no branch
    void* ptr_trash;
    int num_tokens;
    int num_heads;
    int topk;
    int q_token_stride;
    int q_head_stride;
    int do_token_stride;
    int do_head_stride;
};

// P / dS records (written by dq, read by dkv_partial): per token and 64-key block, a record holds 4
// keys (one quad, q = key % 64 / 4) of one head as bf16 (8 B).  Element offset of record (q, h) of
// block b of token t:
//   (t * topk + 64 b) * Hr + (q * Hr + h) * 4,   Hr = record_heads(H) (heads H .. Hr - 1 are zero).
// The 16 heads 16 i .. 16 i + 15 of a quad are one aligned 128 B line.
// Hr: H rounded up to 16 up to 64 heads; above 64, dq runs 2 CTAs of 64 heads per token and the
// records hold 96 heads (65..96) or 128 (97..128), read by the pinned dkv_partial kernel.
namespace opus_sparse_mla_bwd {
__host__ __device__ inline int record_heads(int num_heads) {
    return num_heads > 96 ? 128 : num_heads > 64 ? 96 : (num_heads + 15) & ~15;
}
__host__ __device__ inline long record_offset(int t, int topk, int b, int q, int h, int rec_heads) {
    return ((long)t * topk + b * 64) * rec_heads + ((long)q * rec_heads + h) * 4;
}
}   // namespace opus_sparse_mla_bwd

// dq of 65..128 heads: 2 CTAs of 64 heads per token, a 1D grid of ceil(T / NUM_XCDS) * 2 * NUM_XCDS
// CTAs. Workgroups go to the XCDs round-robin (CTA b on XCD b % NUM_XCDS), so the two halves of
// token t are the consecutive CTAs 2 k, 2 k + 1 of one XCD: they run together and the second gather
// of the token's KV rows hits that XCD's L2.
constexpr int SPARSE_MLA_BWD_NUM_XCDS = 8;
