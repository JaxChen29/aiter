// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// dkv_reduce (K3) on gfx1250: the merge-path sums of sparse_mla_bwd_gfx950_dkv_reduce.cuh with
// wave32 lanes.  A wave sums a KV row's partial rows in row order; lane L owns the fp32x4 entries
// 2 L, 2 L + 1, 64 + 2 L, 65 + 2 L of the row (floats 4 e .. 4 e + 3), and with Q/K 576 lanes 0..7
// also 128 + 2 L, 129 + 2 L: for bf16 partial rows, the 16 B chunks L, 32 + L and 64 + L.  The
// waves' slice points come from dkv_reduce_part_kernel, and the last slices go to quarter-size
// CTAs (reduce_point).
#pragma once
#include "sparse_mla_bwd_gfx1250_common.cuh"

namespace opus_sparse_mla_bwd::gfx1250 {

constexpr int REDUCE_WAVE_ITEMS = 256;   // merge items (row ends + entries) per wave
constexpr int REDUCE_STAGE_ROWS = 8;     // rows staged per CTA for the burst write
constexpr int REDUCE_SNAP = 128;
// 4 waves a CTA (37 KB of LDS, 8 CTAs a WGP; 148 KB, 2 CTAs, with the TDM rings of bf16 partial
// rows): a chunk of union items has a few million entries, and with 16-wave CTAs its CTAs all ran
// at once, so that the slowest one set the time
constexpr int REDUCE_WAVES = 4, REDUCE_CTA_ITEMS = REDUCE_WAVES * REDUCE_WAVE_ITEMS;
static_assert(REDUCE_SNAP < REDUCE_WAVE_ITEMS, "REDUCE_SNAP: the boundaries must stay ordered");
// The last items, up to REDUCE_TAIL_CTAS * REDUCE_TAIL_ITEMS, go to quarter-size CTAs, so that the
// grid's last round drains in a quarter of the time.
constexpr int REDUCE_TAIL_CTAS = 1024, REDUCE_TAIL_ITEMS = REDUCE_CTA_ITEMS / 4;

// The slices of T merge items: reduce_bulk(T) full CTAs, then quarter CTAs; reduce_ncta(T) CTAs.
__host__ __device__ inline long reduce_bulk(long T) {
    constexpr long TAIL = (long)REDUCE_TAIL_CTAS * REDUCE_TAIL_ITEMS;
    return (T - (T < TAIL ? T : TAIL)) / REDUCE_CTA_ITEMS;
}
__host__ __device__ inline long reduce_ncta(long T) {
    const long nb = reduce_bulk(T);
    return nb + (T - nb * REDUCE_CTA_ITEMS + REDUCE_TAIL_ITEMS - 1) / REDUCE_TAIL_ITEMS;
}
// slice point i: the start of wave i % REDUCE_WAVES of CTA i / REDUCE_WAVES (at most T)
__host__ __device__ inline long reduce_point(long i, long T) {
    const long c = i / REDUCE_WAVES, w = i % REDUCE_WAVES, nb = reduce_bulk(T);
    const long d = c < nb ? c * REDUCE_CTA_ITEMS + w * REDUCE_WAVE_ITEMS
                          : nb * REDUCE_CTA_ITEMS + (c - nb) * REDUCE_TAIL_ITEMS +
                                w * (REDUCE_TAIL_ITEMS / REDUCE_WAVES);
    return d < T ? d : T;
}

// the lane's entries of a row: a = 2 L, 2 L + 1; b = 64 + 2 L, 65 + 2 L; t = 128 + 2 L, 129 + 2 L
struct row_part {
    fp32x4_t a0, a1, b0, b1, t0, t1;
};
template<class T>
__device__ __forceinline__ bool tail_lane(int L) {
    return T::QK_DIM > 512 && L < 8;
}
// s[j] += v[j] with one v_fma_mix_f32_bf16 an element (v * 1.0 + s, rounded once as an add): one
// VALU op an element, where unpacking the pairs and adding took one and a half
__device__ __forceinline__ void add8(float (&s)[8], const bf16x8_t& v) {
    const i32x4_t u = __builtin_bit_cast(i32x4_t, v);   // element 2 i in the low half of dword i
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        asm("v_fma_mix_f32_bf16 %0, %1, 1.0, %0 op_sel_hi:[1,0,0]" : "+v"(s[2 * i]) : "v"(u[i]));
        asm("v_fma_mix_f32_bf16 %0, %1, 1.0, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]"
            : "+v"(s[2 * i + 1])
            : "v"(u[i]));
    }
}
// Full-fp32 mode: the sum of one KV row's fp32 partial rows [e0, e1) in row order (entry e of row
// i = src[NC i + e]).  Groups of 4 rows; the tail entries 128 + 2 (L % 8), + 1 of row L / 8,
// summed over the 4 lanes of an entry.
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
// as on gfx950: a slice boundary within snap entries of its row's start moves to that start
__device__ __forceinline__ void merge_path_point(const int* row_ptr, int R, int N, int d, int L,
                                                 int& x, int& y, int snap) {
    x = merge_path_search(row_ptr, R, N, d, L);
    y = d - x;
    if (x < R) {
        const int rb = min(max(row_ptr[x], 0), N);
        if (y - rb <= snap) y = rb;
    }
}
// The npts slice points (x, y) of the CSR's R + N merge items, N = row_ptr[R] clamped to cap (the
// partial rows' capacity), one wave a point; in quarter-size CTAs a boundary snaps within half a
// wave's items.
__global__ __launch_bounds__(128) void dkv_reduce_part_kernel(const int* row_ptr, int R, int cap,
                                                              int npts, int2* part) {
    const int i = opus::block_id_x() * 4 +
                  __builtin_amdgcn_readfirstlane(opus::thread_id_x() / WAVE),
              L = opus::thread_id_x() % WAVE;
    if (i >= npts) return;
    const int N = min(max(row_ptr[R], 0), cap);
    int x, y;
    const long T = (long)R + N;
    const bool tail = i / REDUCE_WAVES >= reduce_bulk(T);
    merge_path_point(row_ptr, R, N, (int)reduce_point(i, T), L, x, y,
                     tail ? REDUCE_TAIL_ITEMS / REDUCE_WAVES / 2 : REDUCE_SNAP);
    if (L == 0) part[i] = make_int2(x, y);
}
// CTA c of ncta sums the slices between points part[REDUCE_WAVES c] .. part[REDUCE_WAVES (c + 1)];
// N = row_ptr[R] is clamped to cap and the row_ptr values read to [0, N].
// piece[2 c] / piece[2 c + 1]: CTA c's first / last piece; meta[2 c] = row of the last piece or
// -1; meta[2 c + 1] = the first piece: 0 none, 1 the row goes on past the CTA, 2 it ends in the
// CTA.
template<class T, bool F32>
__global__ __launch_bounds__(WAVE* REDUCE_WAVES) void dkv_reduce_kernel(
    const void* partial, const int* row_ptr, float* dkv, int dkv_stride, bf16_t* out16, int R,
    fp32x4_t* piece, int* meta, int cap, const int2* part, int ncta) {
    constexpr int NE = T::QK_DIM / 4;
    __shared__ fp32x4_t stage[REDUCE_STAGE_ROWS][NE];
    __shared__ fp32x4_t wp[REDUCE_WAVES][2][NE];
    __shared__ int sx[REDUCE_WAVES + 1], sy[REDUCE_WAVES + 1], sfl[REDUCE_WAVES];
    const int w = __builtin_amdgcn_readfirstlane(opus::thread_id_x() / WAVE),
              L = opus::thread_id_x() % WAVE, c = opus::block_id_x();
    const int N = min(max(row_ptr[R], 0), cap);
    if (c >= ncta) return;   // past the points
    if (L == 0) {   // the wave's points, clamped like a search's
        static_for<2>([&](auto kc) {
            constexpr int k = decltype(kc)::value;
            if (k == 0 || w == REDUCE_WAVES - 1) {
                const int2 q = part[c * REDUCE_WAVES + w + k];
                sx[w + k] = min(max(q.x, 0), R);
                sy[w + k] = min(max(q.y, 0), N);
            }
        });
    }
    __syncthreads();
    const int xs = sx[w], ys = sy[w], xe = sx[w + 1], ye = sy[w + 1];
    const int x0 = sx[0], y0 = sy[0], x1 = sx[REDUCE_WAVES], y1 = sy[REDUCE_WAVES];
    // the first row that begins in this CTA
    const int rs = (x0 < R && row_ptr[x0] < y0) ? x0 + 1 : x0;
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
    // a row piece: rb the row's first entry, ends: the row ends in this wave
    auto piece_out = [&](int r, int rb, int ends, const row_part& v) {
        if (rb < ys) {
            reduce_part_put<T>(wp[w][0], L, v);
            fl = ends ? 3 : 1;
        } else if (ends) complete(r, v);
        else {
            reduce_part_put<T>(wp[w][1], L, v);
            fl |= 4;
        }
    };
    if constexpr (!F32) {
        // bf16 partial rows: the wave's slice is one stream of 8-row groups, each summed whatever
        // rows it holds; a row that ends inside a group is closed there and the next one opens, so
        // the loads don't wait at a row's start or end.  The TDM loads the groups into the wave's
        // LDS ring, RING groups ahead (at most RING ops in flight): 8-row tiles of the tensor of
        // rows [0, ye), so every tile lies in the partial rows, and a tile's rows past the slice
        // read as 0, not fetched.  From a group's slot lane L reads chunks L and 32 + L of each row
        // and chunk 64 + L % 8 of rows L / 8 and 4 + L / 8.  A row's entries are summed in order,
        // the tail chunks over 4 lanes by group position.
        constexpr int RB = T::ROW_CHUNKS * 16, RING = 3;   // bytes of a partial row; ring slots
        constexpr bool TAIL = T::QK_DIM > 512;
        __shared__ __attribute__((aligned(16))) char ring[REDUCE_WAVES * RING * 8 * RB];
        using window = opus::tdm<bf16_t, opus::seq<T::QK_DIM, 8>,
                                 opus::tdm_traits::cache<opus::tdm_traits::make_cache_policy(
                                     opus::tdm_traits::load_temporal_hint::non_temporal,
                                     opus::tdm_traits::scope::cu)>>;
        const int ring0 = w * RING * 8 * RB;   // the wave's ring
        auto win = opus::make_tdm<window>(lds_addr(ring) + unsigned(ring0), partial,
                                          unsigned(T::QK_DIM), unsigned(ye),
                                          (unsigned long)T::QK_DIM, 0u, unsigned(ys));
        auto issue = [&](int slot) {   // the next group into the slot
            tdm_issue<window, false>(win.make_descriptor(unsigned(slot * 8 * T::QK_DIM)));
            win.move(opus::number<0>{}, 8);
        };
        const unsigned oa = 16 * L, ot = L / 8 * RB + 16 * (64 + L % 8);
        struct group {
            bf16x8_t va[8], vb[8], vt[2];
        };
        auto load = [&](int slot, group& g) {
            const OPUS_LDS_ADDR char* gb = (const OPUS_LDS_ADDR char*)ring + ring0 + slot * 8 * RB;
            static_for<8>([&](auto ic) {
                constexpr int i = decltype(ic)::value;
                g.va[i] = lds_load16(gb + i * RB + oa);
                g.vb[i] = lds_load16(gb + i * RB + 512 + oa);
            });
            if constexpr (TAIL) {
                g.vt[0] = lds_load16(gb + ot);
                g.vt[1] = lds_load16(gb + 4 * RB + ot);
            }
        };
        float a[8] = {}, b[8] = {}, t[8] = {};
        auto close = [&](int r, int rb) {
            if constexpr (TAIL) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    t[j] += opus::shfl(t[j], L ^ 8, WAVE);
                    t[j] += opus::shfl(t[j], L ^ 16, WAVE);
                }
            }
            const row_part v{fp32x4_t{a[0], a[1], a[2], a[3]}, fp32x4_t{a[4], a[5], a[6], a[7]},
                             fp32x4_t{b[0], b[1], b[2], b[3]}, fp32x4_t{b[4], b[5], b[6], b[7]},
                             fp32x4_t{t[0], t[1], t[2], t[3]}, fp32x4_t{t[4], t[5], t[6], t[7]}};
            piece_out(r, rb, r < xe, v);
#pragma unroll
            for (int j = 0; j < 8; ++j) a[j] = b[j] = t[j] = 0.f;
        };
        // row ends from a window of 32 row_ptr values (lane l: row wb + l's end); the wave's last
        // row ends at ye
        int wb = xs, rpv = row_ptr[min(xs + 1 + L, R)];
        auto end_of = [&](int r) {
            if (r >= xe) return ye;
            if (r - wb >= 32) {
                wb = r;
                rpv = row_ptr[min(r + 1 + L, R)];
            }
            return min(max(__builtin_amdgcn_readlane(rpv, r - wb), 0), N);
        };
        if (xs < R) {
            int r = xs, rb = min(max(row_ptr[xs], 0), N), re = end_of(xs);
            auto consume = [&](const group& g, int e) {
                static_for<8>([&](auto ic) {
                    constexpr int i = decltype(ic)::value;
                    if (e + i < ye) {
                        while (e + i == re) {   // rows ending here (empty ones too)
                            close(r, rb);
                            ++r;
                            rb = re;
                            re = end_of(r);
                        }
                        add8(a, g.va[i]);
                        add8(b, g.vb[i]);
                        if constexpr (TAIL)
                            if (L / 8 == i % 4) add8(t, g.vt[i / 4]);
                    }
                });
            };
            group g;
            const int nt = ye > ys ? (ye - ys + 7) / 8 : 0;   // the slice's groups
            static_for<RING>([&](auto jc) {
                if (decltype(jc)::value < nt) issue(decltype(jc)::value);
            });
            for (int k = 0; k < nt; ++k) {
                // group k is in once only the groups issued after it may be in flight; the TDM
                // writes LDS out of the compiler's sight, hence the compiler barriers
                const int ahead = min(nt - 1 - k, RING - 1);
                if (ahead >= 2) wait_tensor<2>();
                else if (ahead == 1) wait_tensor<1>();
                else wait_tensor<0>();
                asm volatile("" ::: "memory");
                load(k % RING, g);
                if (k + RING < nt) {   // refill the slot once its reads are done
                    wait_lds();
                    asm volatile("" ::: "memory");
                    issue(k % RING);
                }
                consume(g, ys + 8 * k);
            }
            // the rows ending at ye, and the wave's end row if it began here
            for (; r < R && r <= xe; ++r) {
                if (r == xe && rb >= ye) break;
                close(r, rb);
                rb = re;
                re = end_of(r + 1);
            }
        }
    } else {
        for (int r = xs; r <= xe && r < R; ++r) {
            const int rb = min(max(row_ptr[r], 0), N), ends = r < xe;
            const int e0 = max(rb, ys), e1 = ends ? min(max(row_ptr[r + 1], e0), N) : ye;
            if (!ends && rb >= ye) break;   // the row at the wave's end point has not begun
            row_part v;
            reduce_row_sum_f32<T>(reinterpret_cast<const fp32x4_t*>(partial), e0, e1, L, v);
            piece_out(r, rb, ends, v);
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
                                                             bf16_t* out16, int R) {
    constexpr int NE = T::QK_DIM / 4;
    const int c = opus::block_id_x() * 4 +
                  __builtin_amdgcn_readfirstlane(opus::thread_id_x() / WAVE),
              L = opus::thread_id_x() % WAVE;
    if (c >= ncta) return;
    const int r = meta[2 * c];
    if (r < 0 || r >= R) return;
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
