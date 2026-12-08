// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// dkv_reduce (K3) on gfx1250: the merge-path sums of sparse_mla_bwd_gfx950_dkv_reduce.cuh (same
// slicing, so the host's workspace sizes are the same) with wave32 lanes.  A wave sums a KV row's
// partial rows in row order; lane L owns the fp32x4 entries 2 L, 2 L + 1, 64 + 2 L, 65 + 2 L of the
// row (floats 4 e .. 4 e + 3), and with Q/K 576 lanes 0..7 also 128 + 2 L, 129 + 2 L: for bf16
// partial rows, the 16 B chunks L, 32 + L and 64 + L.
#pragma once
#include "sparse_mla_bwd_gfx1250_common.cuh"

namespace opus_sparse_mla_bwd::gfx1250 {

constexpr int REDUCE_WAVE_ITEMS = 256;   // merge items (row ends + entries) per wave
constexpr int REDUCE_STAGE_ROWS = 8;     // rows staged per CTA for the burst write
constexpr int REDUCE_SNAP = 128;
// 4 waves a CTA (37 KB of LDS, 8 CTAs a WGP): a chunk of union items has a few million entries,
// and with 16-wave CTAs its CTAs all ran at once, so that the slowest one set the time
constexpr int REDUCE_WAVES = 4, REDUCE_CTA_ITEMS = REDUCE_WAVES * REDUCE_WAVE_ITEMS;
static_assert(REDUCE_SNAP < REDUCE_WAVE_ITEMS, "REDUCE_SNAP: the boundaries must stay ordered");

// the lane's entries of a row: a = 2 L, 2 L + 1; b = 64 + 2 L, 65 + 2 L; t = 128 + 2 L, 129 + 2 L
struct row_part {
    fp32x4_t a0, a1, b0, b1, t0, t1;
};
template<class T>
__device__ __forceinline__ bool tail_lane(int L) {
    return T::QK_DIM > 512 && L < 8;
}
__device__ __forceinline__ void add8(float (&s)[8], const bf16x8_t& v) {
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] += (float)v[j];
}
// Sum of one KV row's bf16 partial rows [e0, e1) in row order.  Groups of 8 rows: lane L reads
// chunks L and 32 + L of each row (512 B an instruction), and chunk 64 + L % 8 of rows L / 8 and
// 4 + L / 8; the tail chunks are summed per lane, then over the 4 lanes of a chunk.  A load is a
// wave-uniform row base plus the lane's fixed offset (the row and chunk parts immediates), and
// the next group's loads go out before a group is summed: a 64-bit address per load waited for
// the loads before it (s_wait_xcnt), and summing a group before loading the next left 18 loads a
// wave in flight.
template<class T>
__device__ __forceinline__ void reduce_row_sum(const bf16x8_t* src, int e0, int e1, int L,
                                               row_part& r) {
    constexpr bool TAIL = T::QK_DIM > 512;
    constexpr int RB = T::ROW_CHUNKS * 16;   // bytes of a partial row
    const char* s = reinterpret_cast<const char*>(src);
    const unsigned oa = 16 * L, ot = L / 8 * RB + 16 * (64 + L % 8);
    auto ld = [&](int row, unsigned off) {
        return __builtin_nontemporal_load(
            reinterpret_cast<const bf16x8_t*>(s + (long)row * RB + off));
    };
    struct group {
        bf16x8_t va[8], vb[8], vt[2];
    };
    auto load = [&](int e, group& g) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            g.va[i] = ld(e, i * RB + oa);
            g.vb[i] = ld(e, i * RB + 512 + oa);
        }
        if constexpr (TAIL) {
            g.vt[0] = ld(e, ot);
            g.vt[1] = ld(e, 4 * RB + ot);
        }
    };
    float a[8] = {}, b[8] = {}, t[8] = {};
    auto add = [&](const group& g) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            add8(a, g.va[i]);
            add8(b, g.vb[i]);
        }
        if constexpr (TAIL) {
            add8(t, g.vt[0]);
            add8(t, g.vt[1]);
        }
    };
    const int ng = (e1 - e0) / 8;
    int e = e0;
    group g0, g1;
    if (ng > 0) load(e, g0);
    for (int k = 0; k < ng; k += 2) {
        if (k + 1 < ng) load(e + 8, g1);
        add(g0);
        e += 8;
        if (k + 1 == ng) break;
        if (k + 2 < ng) load(e + 8, g0);
        add(g1);
        e += 8;
    }
    const int rem = e1 - e;   // 0 .. 7 rows left
#pragma unroll
    for (int i = 0; i < 7; ++i)
        if (i < rem) {
            add8(a, ld(e, i * RB + oa));
            add8(b, ld(e, i * RB + 512 + oa));
        }
    if constexpr (TAIL) {
        if (L / 8 < rem) add8(t, ld(e, ot));
        if (4 + L / 8 < rem) add8(t, ld(e, 4 * RB + ot));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            t[j] += opus::shfl(t[j], L ^ 8, WAVE);
            t[j] += opus::shfl(t[j], L ^ 16, WAVE);
        }
    }
    r.a0 = fp32x4_t{a[0], a[1], a[2], a[3]};
    r.a1 = fp32x4_t{a[4], a[5], a[6], a[7]};
    r.b0 = fp32x4_t{b[0], b[1], b[2], b[3]};
    r.b1 = fp32x4_t{b[4], b[5], b[6], b[7]};
    r.t0 = fp32x4_t{t[0], t[1], t[2], t[3]};
    r.t1 = fp32x4_t{t[4], t[5], t[6], t[7]};
}
// Full-fp32 mode: the same over fp32 partial rows (entry e of row i = src[NC i + e]).  Groups of 4
// rows; the tail entries 128 + 2 (L % 8), + 1 of row L / 8, summed over the 4 lanes of an entry.
template<class T>
__device__ __forceinline__ void reduce_row_sum_f32(const fp32x4_t* src, int e0, int e1, int L,
                                                   row_part& r) {
    constexpr int NC = T::QK_DIM / 4;
    constexpr bool TAIL = T::QK_DIM > 512;
    auto ld = [&](int row, int c) { return __builtin_nontemporal_load(src + (long)row * NC + c); };
    r = row_part{};
    const int tc = 128 + 2 * (L % 8), tr = L / 8;
    auto add_row = [&](int row) {
        r.a0 += ld(row, 2 * L);
        r.a1 += ld(row, 2 * L + 1);
        r.b0 += ld(row, 64 + 2 * L);
        r.b1 += ld(row, 65 + 2 * L);
    };
    int e = e0;
    for (; e + 4 <= e1; e += 4) {
#pragma unroll
        for (int i = 0; i < 4; ++i) add_row(e + i);
        if constexpr (TAIL) {
            r.t0 += ld(e + tr, tc);
            r.t1 += ld(e + tr, tc + 1);
        }
    }
    const int rem = e1 - e;   // 0 .. 3 rows left
#pragma unroll
    for (int i = 0; i < 3; ++i)
        if (i < rem) add_row(e + i);
    if constexpr (TAIL) {
        if (tr < rem) {
            r.t0 += ld(e + tr, tc);
            r.t1 += ld(e + tr, tc + 1);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r.t0[j] += opus::shfl(r.t0[j], L ^ 8, WAVE);
            r.t0[j] += opus::shfl(r.t0[j], L ^ 16, WAVE);
            r.t1[j] += opus::shfl(r.t1[j], L ^ 8, WAVE);
            r.t1[j] += opus::shfl(r.t1[j], L ^ 16, WAVE);
        }
    }
}
template<class T>
__device__ __forceinline__ void reduce_part_put(fp32x4_t* p, int L, const row_part& r) {
    p[2 * L] = r.a0;
    p[2 * L + 1] = r.a1;
    p[64 + 2 * L] = r.b0;
    p[65 + 2 * L] = r.b1;
    if (tail_lane<T>(L)) {
        p[128 + 2 * L] = r.t0;
        p[129 + 2 * L] = r.t1;
    }
}
template<class T>
__device__ __forceinline__ void reduce_part_add(const fp32x4_t* p, int L, row_part& r) {
    r.a0 += p[2 * L];
    r.a1 += p[2 * L + 1];
    r.b0 += p[64 + 2 * L];
    r.b1 += p[65 + 2 * L];
    if (tail_lane<T>(L)) {
        r.t0 += p[128 + 2 * L];
        r.t1 += p[129 + 2 * L];
    }
}
__device__ __forceinline__ bf16x8_t to_bf16x8(const fp32x4_t& x, const fp32x4_t& y) {
    return to_bf16x8(fp32x8_t{x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]});
}
// KV row r: dkv + r * dkv_stride (fp32), or out16 + r * QK_DIM (bf16, dense).
template<class T>
__device__ __forceinline__ void reduce_row_store(int r, int L, const row_part& v, float* dkv,
                                                 int dkv_stride, bf16_t* out16) {
    if (out16) {
        bf16x8_t* o = reinterpret_cast<bf16x8_t*>(out16 + (long)r * T::QK_DIM);
        o[L] = to_bf16x8(v.a0, v.a1);
        o[32 + L] = to_bf16x8(v.b0, v.b1);
        if (tail_lane<T>(L)) o[64 + L] = to_bf16x8(v.t0, v.t1);
    } else {
        reduce_part_put<T>(reinterpret_cast<fp32x4_t*>(dkv + (long)r * dkv_stride), L, v);
    }
}
// merge-path x of diagonal d (0 <= d <= R + N): the rows whose end item comes before d (32-ary
// search, one probe a lane)
__device__ __forceinline__ int merge_path_search(const int* row_ptr, int R, int N, int d, int L) {
    int lo = max(0, d - N), hi = min(d, R);
    while (lo < hi) {
        const int step = (hi - lo + 31) / 32, p = lo + L * step;
        const bool t = p < hi && row_ptr[p + 1] <= d - p - 1;   // true for a prefix of the lanes
        const int k = __builtin_popcount(__builtin_amdgcn_ballot_w32(t));
        if (k == 0) break;
        const int nhi = min(lo + k * step, hi);
        lo += (k - 1) * step + 1;
        hi = nhi;
    }
    return lo;
}
// as on gfx950: a slice boundary within REDUCE_SNAP entries of its row's start moves to that start
__device__ __forceinline__ void merge_path_point(const int* row_ptr, int R, int N, int d, int L,
                                                 int& x, int& y) {
    x = merge_path_search(row_ptr, R, N, d, L);
    y = d - x;
    if (x < R) {
        const int rb = row_ptr[x];
        if (y - rb <= REDUCE_SNAP) y = rb;
    }
}
// piece[2 c] / piece[2 c + 1]: CTA c's first / last piece; meta[2 c] = row of the last piece or
// -1; meta[2 c + 1] = the first piece: 0 none, 1 the row goes on past the CTA, 2 it ends in the
// CTA.
template<class T, bool F32>
__global__ __launch_bounds__(WAVE* REDUCE_WAVES) void dkv_reduce_kernel(
    const void* partial, const int* row_ptr, float* dkv, int dkv_stride, bf16_t* out16, int R,
    fp32x4_t* piece, int* meta) {
    constexpr int NE = T::QK_DIM / 4;
    __shared__ fp32x4_t stage[REDUCE_STAGE_ROWS][NE];
    __shared__ fp32x4_t wp[REDUCE_WAVES][2][NE];
    __shared__ int sx[REDUCE_WAVES + 1], sy[REDUCE_WAVES + 1], sfl[REDUCE_WAVES];
    const int w = __builtin_amdgcn_readfirstlane(opus::thread_id_x() / WAVE),
              L = opus::thread_id_x() % WAVE, c = opus::block_id_x();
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
    auto sum = [&](int e0, int e1, row_part& v) {
        if constexpr (F32)
            reduce_row_sum_f32<T>(reinterpret_cast<const fp32x4_t*>(partial), e0, e1, L, v);
        else reduce_row_sum<T>(reinterpret_cast<const bf16x8_t*>(partial), e0, e1, L, v);
    };
    auto store = [&](int r, const row_part& v) {
        reduce_row_store<T>(r, L, v, dkv, dkv_stride, out16);
    };
    // a row that begins and ends in this CTA
    auto complete = [&](int r, const row_part& v) {
        const int q = r - rs;
        if (q < REDUCE_STAGE_ROWS) reduce_part_put<T>(stage[q], L, v);
        else store(r, v);
    };
    // phase A: the wave's row pieces (flags as on gfx950: 1 / 2 wp[w][0], 4 wp[w][1])
    int fl = 0;
    for (int r = xs; r <= xe && r < R; ++r) {
        const int rb = row_ptr[r], ends = r < xe;
        const int e0 = max(rb, ys), e1 = ends ? row_ptr[r + 1] : ye;
        if (!ends && rb >= ye) break;   // the row at the wave's end point has not begun
        row_part v;
        sum(e0, e1, v);
        if (rb < ys) {
            reduce_part_put<T>(wp[w][0], L, v);
            fl = ends ? 3 : 1;
        } else if (ends) complete(r, v);
        else {
            reduce_part_put<T>(wp[w][1], L, v);
            fl |= 4;
        }
    }
    if (L == 0) sfl[w] = fl;
    __syncthreads();
    // phase B: a row begun in wave w that goes on collects the next waves' first pieces
    if (fl & 4) {
        row_part v = row_part{};
        reduce_part_add<T>(wp[w][1], L, v);
        int u = w + 1, ended = 0;
        for (; u < REDUCE_WAVES && !ended; ++u) {
            reduce_part_add<T>(wp[u][0], L, v);
            ended = sfl[u] & 2;
        }
        if (ended) complete(xe, v);
        else reduce_part_put<T>(piece + (long)(2 * c + 1) * NE, L, v);
    }
    if (w == 0) {   // the row begun before the CTA: its pieces in this CTA, in wave order
        if (L == 0) meta[2 * c] = (x1 < R && row_ptr[x1] >= y0 && row_ptr[x1] < y1) ? x1 : -1;
        int f = 0;
        if (sfl[0] & 1) {
            row_part v = row_part{};
            reduce_part_add<T>(wp[0][0], L, v);
            int ended = sfl[0] & 2;
            for (int u = 1; u < REDUCE_WAVES && !ended; ++u) {
                reduce_part_add<T>(wp[u][0], L, v);
                ended = sfl[u] & 2;
            }
            reduce_part_put<T>(piece + (long)(2 * c) * NE, L, v);
            f = ended ? 2 : 1;
        }
        if (L == 0) meta[2 * c + 1] = f;
    }
    __syncthreads();
    // phase C: the burst of the staged rows (rows rs .. rs + n - 1 are contiguous)
    const int n = min(max(x1 - rs, 0), REDUCE_STAGE_ROWS);
    for (int q = w; q < n; q += REDUCE_WAVES) {
        row_part v = row_part{};
        reduce_part_add<T>(stage[q], L, v);
        store(rs + q, v);
    }
}
// Rows that go past their first CTA: last piece of the CTA where the row begins + first pieces of
// the next CTAs until the one where it ends, in CTA order.  One wave per CTA.
template<class T>
__global__ __launch_bounds__(128) void dkv_reduce_fix_kernel(const int* meta, const fp32x4_t* piece,
                                                             int ncta, float* dkv, int dkv_stride,
                                                             bf16_t* out16) {
    constexpr int NE = T::QK_DIM / 4;
    const int c = opus::block_id_x() * 4 +
                  __builtin_amdgcn_readfirstlane(opus::thread_id_x() / WAVE),
              L = opus::thread_id_x() % WAVE;
    if (c >= ncta) return;
    const int r = meta[2 * c];
    if (r < 0) return;
    row_part v = row_part{};
    reduce_part_add<T>(piece + (long)(2 * c + 1) * NE, L, v);
    for (int u = c + 1; u < ncta; ++u) {
        reduce_part_add<T>(piece + (long)(2 * u) * NE, L, v);
        if (meta[2 * u + 1] == 2) break;
    }
    reduce_row_store<T>(r, L, v, dkv, dkv_stride, out16);
}
// Adding a chunk to fp32 dKV: dkv_reduce_kernel / dkv_reduce_fix_kernel store the chunk's row sums
// to `sums`, then this pass adds them, d + s, into dkv or to bf16 out16; without out16 a row
// without partial rows keeps its value.  (Adding in place, each wave read its rows' fp32 values
// as it stored them: a chunk took a fifth longer.)
template<class T>
__global__ __launch_bounds__(256) void dkv_reduce_add_kernel(const float* sums, const int* row_ptr,
                                                             int R, float* dkv, int dkv_stride,
                                                             bf16_t* out16) {
    constexpr int C = T::QK_DIM / 8;   // 8-float pieces of a row
    const long i = (long)opus::block_id_x() * 256 + opus::thread_id_x();
    if (i >= (long)R * C) return;
    const int r = (int)(i / C), k = (int)(i % C);
    if (!out16 && row_ptr[r] == row_ptr[r + 1]) return;
    const fp32x4_t* p = reinterpret_cast<const fp32x4_t*>(sums + (long)r * T::QK_DIM) + 2 * k;
    fp32x4_t* d = reinterpret_cast<fp32x4_t*>(dkv + (long)r * dkv_stride) + 2 * k;
    const fp32x4_t x = p[0] + d[0], y = p[1] + d[1];
    if (out16) {
        reinterpret_cast<bf16x8_t*>(out16 + (long)r * T::QK_DIM)[k] = to_bf16x8(x, y);
    } else {
        d[0] = x;
        d[1] = y;
    }
}

}   // namespace opus_sparse_mla_bwd::gfx1250
