// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// dkv_reduce (K3): dKV rows = merge-path sums of each KV row's partial rows (fp32, or bf16 on the
// last chunk).
#pragma once
#include "sparse_mla_bwd_gfx950_common.cuh"

namespace opus_sparse_mla_bwd::gfx950 {

// dkv_reduce (K3; merge path, below).  Partial rows [row_ptr[r], row_ptr[r + 1]) of KV row r are
// contiguous (dkv_partial wrote them in CSR order) and are summed in order (token order).
// accumulate: add the fp32 dkv of the earlier chunks.  out16: write the fp32 sum rounded to bf16
// there (the last chunk of a bf16 output) and leave dkv unwritten; else write the sum to dkv. A
// wave sums a row: its partial rows are read in groups of 8 rows (9216 B contiguous): for i < 8,
// lane L reads 16 B chunk L of row i (1 KB contiguous per instruction); the 9th instruction reads
// the 128 B tails (chunks 64 .. 71): lane L gets chunk 64 + L % 8 of row L / 8 (8 lanes per 128 B
// line).  Lane L sums chunk L over the rows in order; the tail chunks are summed per lane, then
// over the 8 lanes of a chunk.  The fp32 / bf16 output is written as 16 B (fp32) or 8 B (bf16) per
// lane in address order: lane L gets floats 4 L .. 4 L + 3 of the two 1 KB halves and the tail
// through ds_bpermute. Writes spread through the partial-row read stream cost far more than their
// bytes, so rows are written in staged bursts with sc1 stores (write-back MALL policy). ds_bpermute
// from lane src_lane (0..63).  Not opus::shfl: that re-adds the lane's wave base (one more VALU per
// call) and the compiler then no longer folds the + 32 lanes into the instruction's offset.
__device__ __forceinline__ float lane_permute(int src_lane, float v) {
    return __builtin_bit_cast(
        float, __builtin_amdgcn_ds_bpermute(src_lane << 2, __builtin_bit_cast(int, v)));
}
// non-temporal partial-row loads (no MALL allocation)
__device__ __forceinline__ bf16x8_t load_partial(const bf16x8_t* p) {
    return __builtin_nontemporal_load(p);
}
// Sum of one KV row's partial rows [e0, e1) in address order: lane L gets fa / fb = floats 4 L .. +
// 3 of the two 1 KB halves, and lanes 0 .. 15 ft = tail floats 512 + 4 L .. + 3.
template<class T>
__device__ __forceinline__ void reduce_row_sum(const bf16x8_t* src, int e0, int e1, int L,
                                               fp32x4_t& fa, fp32x4_t& fb, fp32x4_t& ft) {
    auto ld = [&](int row, int c) { return load_partial(src + (long)row * T::ROW_CHUNKS + c); };
    // rope tail chunks 64 .. 71 (Q/K 576)
    constexpr bool TAIL = T::QK_DIM > 512;
    float am[8], at[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) am[j] = at[j] = 0.f;
    // tail chunk and its row within the group
    const int tl = 64 + L % 8, tr = L / 8;
    int e = e0;
    for (; e + 8 <= e1; e += 8) {   // groups of 8 rows
        bf16x8_t v[9];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = ld(e + i, L);
        if constexpr (TAIL) v[8] = ld(e + tr, tl);
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) am[j] += (float)v[i][j];
        if constexpr (TAIL)
#pragma unroll
            for (int j = 0; j < 8; ++j) at[j] += (float)v[8][j];
    }
    const int rem = e1 - e;   // 0 .. 7 rows left
#pragma unroll
    for (int i = 0; i < 7; ++i)
        if (i < rem) {
            const bf16x8_t v = ld(e + i, L);
#pragma unroll
            for (int j = 0; j < 8; ++j) am[j] += (float)v[j];
        }
    if constexpr (TAIL) {
        if (tr < rem) {
            const bf16x8_t v = ld(e + tr, tl);
#pragma unroll
            for (int j = 0; j < 8; ++j) at[j] += (float)v[j];
        }
#pragma unroll
        // tail chunk 64 + L % 8: sum over L / 8 (every lane gets the total of its chunk)
        for (int j = 0; j < 8; ++j) {
            at[j] += opus::shfl(at[j], (int)opus::lane_id() ^ 8);
            at[j] += opus::shfl(at[j], (int)opus::lane_id() ^ 16);
            at[j] += opus::shfl(at[j], (int)opus::lane_id() ^ 32);
        }
    }
    // address order: lane L owns floats 4 L .. + 3 (chunk L / 2, half L % 2) of each 1 KB half, and
    // lanes 0 .. 15 the tail floats 512 + 4 L .. + 3 (tail chunk L / 2)
    const int hs = (L & 1) * 4;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float a0 = lane_permute(L / 2, am[k]), a1 = lane_permute(L / 2, am[4 + k]);
        const float b0 = lane_permute(32 + L / 2, am[k]), b1 = lane_permute(32 + L / 2, am[4 + k]);
        fa[k] = hs ? a1 : a0;
        fb[k] = hs ? b1 : b0;
        if constexpr (TAIL) {
            const float t0 = lane_permute(L / 2, at[k]), t1 = lane_permute(L / 2, at[4 + k]);
            ft[k] = hs ? t1 : t0;
        } else {
            ft[k] = 0.f;
        }
    }
}
// dkv store cache policy (gfx940+: 1 = sc0, 2 = nt, 16 = sc1)
constexpr int REDUCE_STORE_AUX = 16;
template<class T>
__device__ __forceinline__ void reduce_row_store(long o, int L, fp32x4_t fa, fp32x4_t fb,
                                                 fp32x4_t ft, float* dkv, bf16_t* out16,
                                                 int accumulate) {
    const bool tail_lane = T::QK_DIM > 512 && L < 16;   // rope tail floats 512 + 4 L (Q/K 576)
    if (accumulate) {
        const fp32x4_t* d = reinterpret_cast<const fp32x4_t*>(dkv + o);
        fa += d[L];
        fb += d[64 + L];
        if (tail_lane) ft += d[128 + L];
    }
    if (out16) {
        auto g_out = opus::make_gmem(out16 + o, T::QK_DIM * 2);
        const auto cv = [](fp32x4_t v) {
            return bf16x4_t{(bf16_t)v[0], (bf16_t)v[1], (bf16_t)v[2], (bf16_t)v[3]};
        };
        g_out.template store<4>(cv(fa), 4 * L, 0, number<REDUCE_STORE_AUX>{});
        g_out.template store<4>(cv(fb), 4 * (64 + L), 0, number<REDUCE_STORE_AUX>{});
        if (tail_lane)
            g_out.template store<4>(cv(ft), 4 * (128 + L), 0, number<REDUCE_STORE_AUX>{});
    } else {
        auto g_dkv = opus::make_gmem(dkv + o, T::QK_DIM * 4);
        g_dkv.template store<4>(fa, 4 * L, 0, number<REDUCE_STORE_AUX>{});
        g_dkv.template store<4>(fb, 4 * (64 + L), 0, number<REDUCE_STORE_AUX>{});
        if (tail_lane) g_dkv.template store<4>(ft, 4 * (128 + L), 0, number<REDUCE_STORE_AUX>{});
    }
}
// Full-fp32 mode: sum of one KV row's fp32 partial rows [e0, e1) in row order.  16 B chunk (row e,
// c) = src[NC e + c], NC = D_qk / 4.  Groups of 4 rows (9 KB contiguous for D_qk = 576): for i < 4,
// lane L reads chunks L and 64 + L of row i (1 KB each); the last instruction reads the tails
// (chunks 128 .. NC - 1): lane L gets chunk 128 + L % 16 of row L / 16.  Lane L's chunks L / 64 + L
// / 128 + L are exactly the output layout of reduce_row_store. The tails are summed per lane, then
// over the 4 lanes of a chunk (shfl_xor 16, 32): deterministic.
template<class T>
__device__ __forceinline__ void reduce_row_sum_f32(const fp32x4_t* src, int e0, int e1, int L,
                                                   fp32x4_t& fa, fp32x4_t& fb, fp32x4_t& ft) {
    // chunks per row, tail chunks (16 for D_qk = 576, 0 for 512)
    constexpr int NC = T::QK_DIM / 4, NT = NC - 128;
    static_assert(NT == 0 || NT == 16, "reduce_row_sum_f32<T>: T::QK_DIM 512 or 576");
    fa = fb = ft = fp32x4_t{0.f, 0.f, 0.f, 0.f};
    const int tc = 128 + L % 16, tr = L / 16;
    auto ld = [&](long i) { return __builtin_nontemporal_load(src + i); };
    int e = e0;
    for (; e + 4 <= e1; e += 4) {
        fp32x4_t v[9];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2 * i] = ld((long)(e + i) * NC + L);
            v[2 * i + 1] = ld((long)(e + i) * NC + 64 + L);
        }
        if constexpr (NT > 0) v[8] = ld((long)(e + tr) * NC + tc);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            fa += v[2 * i];
            fb += v[2 * i + 1];
        }
        if constexpr (NT > 0) ft += v[8];
    }
    const int rem = e1 - e;   // 0 .. 3 rows left
#pragma unroll
    for (int i = 0; i < 3; ++i)
        if (i < rem) {
            fa += ld((long)(e + i) * NC + L);
            fb += ld((long)(e + i) * NC + 64 + L);
        }
    if constexpr (NT > 0) {
        if (tr < rem) ft += ld((long)(e + tr) * NC + tc);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ft[j] += opus::shfl(ft[j], (int)opus::lane_id() ^ 16);
            ft[j] += opus::shfl(ft[j], (int)opus::lane_id() ^ 32);
        }
    }
}
// ---- merge path ----
// Balanced by construction: the merge of the R row ends with the N CSR entries (merge-based SpMV)
// is cut into equal slices of merge items.  A CTA takes REDUCE_WAVES *
// REDUCE_WAVE_ITEMS items, each wave REDUCE_WAVE_ITEMS (a wave finds its start with a 64-ary
// merge-path search).  A wave sums its row pieces in address order (reduce_row_sum).  A row inside
// one wave is complete; a row that crosses waves leaves pieces in LDS (wp[w][0]: the piece of a row
// begun in an earlier wave, wp[w][1]: a row begun in this wave that goes on), summed in wave order
// after a barrier.  Rows that begin and end in the CTA are staged (the first REDUCE_STAGE_ROWS of
// them) and written as one burst; rows that go past the CTA leave the CTA's first / last piece in
// global memory and dkv_reduce_fix_kernel sums them in CTA order.  Deterministic; the slicing does
// not depend on the GPU.
constexpr int REDUCE_WAVE_ITEMS = 256;   // merge items (row ends + entries) per wave
// rows staged per CTA for the burst write (more are written directly)
constexpr int REDUCE_STAGE_ROWS = 32;
// a slice boundary within this many entries of its row's start moves back to that start
constexpr int REDUCE_SNAP = 128;
constexpr int REDUCE_WAVES = 16, REDUCE_CTA_ITEMS = REDUCE_WAVES * REDUCE_WAVE_ITEMS;
static_assert(REDUCE_SNAP < REDUCE_WAVE_ITEMS, "REDUCE_SNAP: the boundaries must stay ordered");
// merge-path x of diagonal d (0 <= d <= R + N): the rows whose end item comes before d; the entry
// coordinate is d - x
__device__ __forceinline__ int merge_path_search(const int* row_ptr, int R, int N, int d, int L) {
    int lo = max(0, d - N), hi = min(d, R);   // first x with row_ptr[x + 1] > d - x - 1, or hi
    while (lo < hi) {
        const int step = (hi - lo + 63) / 64, p = lo + L * step;
        const bool t = p < hi && row_ptr[p + 1] <= d - p - 1;   // true for a prefix of the lanes
        const int k = __builtin_popcountll(__builtin_amdgcn_ballot_w64(t));
        if (k == 0) break;
        const int nhi = min(lo + k * step, hi);
        lo += (k - 1) * step + 1;
        hi = nhi;
    }
    return lo;
}
// The slice boundary of diagonal d: its merge-path point (x rows ended, y entries), moved back to
// the start of row x when that row began at most REDUCE_SNAP entries earlier (still a merge-path
// point: x rows ended, row x not begun).  So short rows stay whole in one wave and only longer rows
// are cut; a wave gets REDUCE_WAVE_ITEMS +- REDUCE_SNAP items.  Every wave and CTA computes its
// boundaries with this one function: consistent.
__device__ __forceinline__ void merge_path_point(const int* row_ptr, int R, int N, int d, int L,
                                                 int& x, int& y) {
    x = merge_path_search(row_ptr, R, N, d, L);
    y = d - x;
    if (x < R) {
        const int rb = row_ptr[x];
        if (y - rb <= REDUCE_SNAP) y = rb;
    }
}
template<class T>
__device__ __forceinline__ void reduce_piece_put(fp32x4_t* p, int L, fp32x4_t fa, fp32x4_t fb,
                                                 fp32x4_t ft) {
    p[L] = fa;
    p[64 + L] = fb;
    if (T::QK_DIM > 512 && L < 16) p[128 + L] = ft;
}
template<class T>
__device__ __forceinline__ void reduce_piece_add(const fp32x4_t* p, int L, fp32x4_t& fa,
                                                 fp32x4_t& fb, fp32x4_t& ft) {
    fa += p[L];
    fb += p[64 + L];
    if (T::QK_DIM > 512 && L < 16) ft += p[128 + L];
}
// piece[2 c] / piece[2 c + 1]: CTA c's first / last piece ([D_qk / 4] fp32x4_t each); meta[2 c] =
// row of the last piece or -1; meta[2 c + 1] = the first piece: 0 none, 1 the row goes on past the
// CTA, 2 the row ends in the CTA.
template<class T, bool F32 = false>
__global__ __launch_bounds__(64 * REDUCE_WAVES) void dkv_reduce_kernel(const void* partial,
                                                                       const int* row_ptr,
                                                                       float* dkv, bf16_t* out16,
                                                                       int accumulate, int R,
                                                                       fp32x4_t* piece, int* meta) {
    __shared__ fp32x4_t stage[REDUCE_STAGE_ROWS][T::QK_DIM / 4];
    __shared__ fp32x4_t wp[REDUCE_WAVES][2][T::QK_DIM / 4];
    __shared__ int sx[REDUCE_WAVES + 1], sy[REDUCE_WAVES + 1], sfl[REDUCE_WAVES];
    const int w = __builtin_amdgcn_readfirstlane(opus::thread_id_x() / 64),
              L = opus::thread_id_x() % 64, c = opus::block_id_x();
    const int N = row_ptr[R];
    const long tot = (long)R + N, d0 = (long)c * REDUCE_CTA_ITEMS;
    if (d0 >= tot) {   // past the end (the grid is sized for the capacity)
        if (opus::thread_id_x() == 0) {
            meta[2 * c] = -1;
            meta[2 * c + 1] = 0;
        }
        return;
    }
    {
        int xw, yw;
        merge_path_point(row_ptr, R, N, (int)min(d0 + (long)w * REDUCE_WAVE_ITEMS, tot), L, xw, yw);
        if (L == 0) {
            sx[w] = xw;
            sy[w] = yw;
        }
        if (w == REDUCE_WAVES - 1) {
            int xe, ye;
            merge_path_point(row_ptr, R, N, (int)min(d0 + REDUCE_CTA_ITEMS, tot), L, xe, ye);
            if (L == 0) {
                sx[REDUCE_WAVES] = xe;
                sy[REDUCE_WAVES] = ye;
            }
        }
    }
    __syncthreads();
    const int xs = sx[w], ys = sy[w], xe = sx[w + 1], ye = sy[w + 1];
    const int x0 = sx[0], y0 = sy[0], x1 = sx[REDUCE_WAVES], y1 = sy[REDUCE_WAVES];
    // the first row that begins in this CTA
    const int rs = (x0 < R && row_ptr[x0] < y0) ? x0 + 1 : x0;
    auto sum = [&](int e0, int e1, fp32x4_t& fa, fp32x4_t& fb, fp32x4_t& ft) {
        if constexpr (F32)
            reduce_row_sum_f32<T>(reinterpret_cast<const fp32x4_t*>(partial), e0, e1, L, fa, fb,
                                  ft);
        else reduce_row_sum<T>(reinterpret_cast<const bf16x8_t*>(partial), e0, e1, L, fa, fb, ft);
    };
    // a row that begins and ends in this CTA
    auto complete = [&](int r, fp32x4_t fa, fp32x4_t fb, fp32x4_t ft) {
        const int q = r - rs;
        if (q < REDUCE_STAGE_ROWS) reduce_piece_put<T>(stage[q], L, fa, fb, ft);
        else reduce_row_store<T>((long)r * T::QK_DIM, L, fa, fb, ft, dkv, out16, accumulate);
    };
    // phase A: the wave's row pieces.  Row r ends in the wave iff r < xe; it began before the wave
    // iff row_ptr[r] < ys. 1: wp[w][0] holds a piece of a row begun earlier (2: and the row ends
    // here); 4: wp[w][1] is set
    int fl = 0;
    for (int r = xs; r <= xe && r < R; ++r) {
        const int rb = row_ptr[r], ends = r < xe;
        const int e0 = max(rb, ys), e1 = ends ? row_ptr[r + 1] : ye;
        if (!ends && rb >= ye) break;   // the row at the wave's end point has not begun
        fp32x4_t fa, fb, ft;
        sum(e0, e1, fa, fb, ft);
        if (rb < ys) {
            reduce_piece_put<T>(wp[w][0], L, fa, fb, ft);
            fl = ends ? 3 : 1;
        } else if (ends) complete(r, fa, fb, ft);
        else {
            reduce_piece_put<T>(wp[w][1], L, fa, fb, ft);
            fl |= 4;
        }
    }
    if (L == 0) sfl[w] = fl;
    __syncthreads();
    // phase B: a row begun in wave w that goes on collects the next waves' first pieces (in wave
    // order)
    if (fl & 4) {
        fp32x4_t fa = wp[w][1][L], fb = wp[w][1][64 + L],
                 ft = T::QK_DIM > 512 && L < 16 ? wp[w][1][128 + L] : fp32x4_t{};
        int v = w + 1, ended = 0;
        for (; v < REDUCE_WAVES && !ended; ++v) {
            reduce_piece_add<T>(wp[v][0], L, fa, fb, ft);
            ended = sfl[v] & 2;
        }
        if (ended) complete(xe, fa, fb, ft);
        // goes past the CTA: the CTA's last piece
        else reduce_piece_put<T>(piece + (long)(2 * c + 1) * (T::QK_DIM / 4), L, fa, fb, ft);
    }
    if (w == 0) {   // the row begun before the CTA: its pieces in this CTA, summed in wave order
        // the CTA has a last piece iff row x1 (not ended here) begins inside the CTA
        if (L == 0) meta[2 * c] = (x1 < R && row_ptr[x1] >= y0 && row_ptr[x1] < y1) ? x1 : -1;
        int f = 0;
        if (sfl[0] & 1) {
            fp32x4_t fa = wp[0][0][L], fb = wp[0][0][64 + L],
                     ft = T::QK_DIM > 512 && L < 16 ? wp[0][0][128 + L] : fp32x4_t{};
            int ended = sfl[0] & 2;
            for (int v = 1; v < REDUCE_WAVES && !ended; ++v) {
                reduce_piece_add<T>(wp[v][0], L, fa, fb, ft);
                ended = sfl[v] & 2;
            }
            reduce_piece_put<T>(piece + (long)(2 * c) * (T::QK_DIM / 4), L, fa, fb, ft);
            f = ended ? 2 : 1;
        }
        if (L == 0) meta[2 * c + 1] = f;
    }
    __syncthreads();
    // phase C: the burst of the staged rows (rows rs .. rs + n - 1 are contiguous)
    const int n = min(max(x1 - rs, 0), REDUCE_STAGE_ROWS);
    for (int q = w; q < n; q += REDUCE_WAVES)
        reduce_row_store<T>((long)(rs + q) * T::QK_DIM, L, stage[q][L], stage[q][64 + L],
                            T::QK_DIM > 512 && L < 16 ? stage[q][128 + L] : fp32x4_t{}, dkv, out16,
                            accumulate);
}
// Rows that go past their first CTA: last piece of the CTA where the row begins + first pieces of
// the next CTAs until the one where it ends, in CTA order.  One wave per CTA.
template<class T>
__global__ __launch_bounds__(256) void dkv_reduce_fix_kernel(const int* meta, const fp32x4_t* piece,
                                                             int ncta, float* dkv, bf16_t* out16,
                                                             int accumulate) {
    const int c = opus::block_id_x() * 4 + __builtin_amdgcn_readfirstlane(opus::thread_id_x() / 64),
              L = opus::thread_id_x() % 64;
    if (c >= ncta) return;
    const int r = meta[2 * c];
    if (r < 0) return;
    const fp32x4_t* p = piece + (long)(2 * c + 1) * (T::QK_DIM / 4);
    fp32x4_t fa = p[L], fb = p[64 + L], ft = T::QK_DIM > 512 && L < 16 ? p[128 + L] : fp32x4_t{};
    for (int v = c + 1; v < ncta; ++v) {
        reduce_piece_add<T>(piece + (long)(2 * v) * (T::QK_DIM / 4), L, fa, fb, ft);
        if (meta[2 * v + 1] == 2) break;
    }
    reduce_row_store<T>((long)r * T::QK_DIM, L, fa, fb, ft, dkv, out16, accumulate);
}

}   // namespace opus_sparse_mla_bwd::gfx950
