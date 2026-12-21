// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Sparse MLA training backward on gfx1250 (MI450, bf16): the host entry points of
// sparse_mla_bwd.h and the kernels, all built stock into the JIT module but the asm kernel 1 (code
// objects, sparse_mla_bwd_asm_launch).
// The pipeline, the launch shapes and the workspaces are those of gfx950 (sparse_mla_bwd.cu); the
// P / dS records hold 8 keys instead of 4 (sparse_mla_bwd_gfx1250_common.cuh).  The transposition
// CSR has gfx1250 kernels (sparse_mla_bwd_gfx1250_csr.cuh); the sort fallback and d_sink kernels
// are arch-neutral and shared with gfx950.
#include <hip/hip_runtime.h>

#include <atomic>
#include <map>
#include <mutex>
#include <rocprim/rocprim.hpp>
#include <string>

#include "sparse_mla_bwd.h"
#include "sparse_mla_bwd_gfx1250_csr.cuh"
#include "sparse_mla_bwd_gfx950_dsink.cuh"
#include "sparse_mla_bwd_gfx1250_dkv_partial.cuh"
#include "sparse_mla_bwd_gfx1250_dkv_partial_v2.cuh"
#include "sparse_mla_bwd_gfx1250_dkv_partial96_v2.cuh"
#include "sparse_mla_bwd_gfx1250_dkv_reduce.cuh"
#include "sparse_mla_bwd_gfx1250_dq.cuh"
#include "sparse_mla_bwd_gfx1250_union.cuh"

#if defined(__HIP_DEVICE_COMPILE__) && !(defined(__gfx1250__) || defined(__gfx1250_strict__))
#error "sparse_mla_bwd_gfx1250.cu builds for gfx1250 only"
#endif

namespace {
using namespace opus_sparse_mla_bwd;
namespace g950 = opus_sparse_mla_bwd::gfx950;   // the shared CSR / d_sink kernels
namespace g1250 = opus_sparse_mla_bwd::gfx1250;
using d576_t = sparse_mla_bwd_traits<576>;
using d512_t = sparse_mla_bwd_traits<512>;
using bf16_t = opus::bf16_t;
using fp32x4_t = opus::fp32x4_t;

template<class P>
P* ptr_of(int64_t a) {
    return reinterpret_cast<P*>(static_cast<intptr_t>(a));
}

template<class T, bool TWO_CTAS, bool UNION>
void dq_launch_ngr(const sparse_mla_bwd_dq_kargs& kargs, const g1250::dq_union_args& u, dim3 grid,
                   int ngr, hipStream_t s) {
    const dim3 block(128);
    switch (ngr) {
    case 1:
        hipLaunchKernelGGL((g1250::dq_kernel<T, TWO_CTAS, 1, UNION>), grid, block, 0, s, kargs, u);
        break;
    case 2:
        hipLaunchKernelGGL((g1250::dq_kernel<T, TWO_CTAS, 2, UNION>), grid, block, 0, s, kargs, u);
        break;
    case 3:
        hipLaunchKernelGGL((g1250::dq_kernel<T, TWO_CTAS, 3, UNION>), grid, block, 0, s, kargs, u);
        break;
    default:
        hipLaunchKernelGGL((g1250::dq_kernel<T, TWO_CTAS, 4, UNION>), grid, block, 0, s, kargs, u);
    }
}

// dq: one CTA of 64 heads per token up to 64 heads, else 2 CTAs per token on an XCD-paired 1D grid
// (dq_cta); ngr: the 16-head groups of the (last) CTA that hold heads < H.  Union items
// (u.tok_heads > 0) are tokens of their rows.
template<class T, bool UNION>
void dq_launch_rows(const sparse_mla_bwd_dq_kargs& kargs, const g1250::dq_union_args& u,
                    hipStream_t s) {
    const int H = kargs.num_heads;
    if (H <= 64) {
        dq_launch_ngr<T, false, UNION>(kargs, u, dim3(kargs.num_tokens), (H + 15) / 16, s);
    } else {
        constexpr int XCDS = SPARSE_MLA_BWD_NUM_XCDS;
        const dim3 grid((kargs.num_tokens + XCDS - 1) / XCDS * 2 * XCDS);
        dq_launch_ngr<T, true, UNION>(kargs, u, grid, (H - 64 + 15) / 16, s);
    }
}
template<class T>
int dq_launch(const sparse_mla_bwd_dq_kargs& kargs, const g1250::dq_union_args& u,
              hipStream_t s) {
    if (u.tok_heads) dq_launch_rows<T, true>(kargs, u, s);
    else dq_launch_rows<T, false>(kargs, u, s);
    return (int)hipGetLastError();
}

template<class T, bool F32>
int dkv_partial_launch(const sparse_mla_bwd_dkv_partial_kargs& kargs, int seg, hipStream_t s) {
    const dim3 grid(kargs.num_tokens), block(128);
    switch (record_heads(kargs.num_heads)) {
    case 16:
        hipLaunchKernelGGL((g1250::dkv_partial_kernel<T, 16, 2, F32>), grid, block, 0, s, kargs,
                           seg);
        break;
    case 32:
        hipLaunchKernelGGL((g1250::dkv_partial_kernel<T, 32, 2, F32>), grid, block, 0, s, kargs,
                           seg);
        break;
    case 48:
        hipLaunchKernelGGL((g1250::dkv_partial_kernel<T, 48, 2, F32>), grid, block, 0, s, kargs,
                           seg);
        break;
    case 64:
        hipLaunchKernelGGL((g1250::dkv_partial_kernel<T, 64, 2, F32>), grid, block, 0, s, kargs,
                           seg);
        break;
    case 96:
        hipLaunchKernelGGL((g1250::dkv_partial_kernel<T, 96, 2, F32>), grid, block, 0, s, kargs,
                           seg);
        break;
    case 128:
        hipLaunchKernelGGL((g1250::dkv_partial_kernel<T, 128, 1, F32>), grid, block, 0, s, kargs,
                           seg);
        break;
    default: return SPARSE_MLA_BWD_ERR_HEADS;
    }
    return (int)hipGetLastError();
}

// The grid for up to n_entries partial rows: fewer rows can take up to 3 CTAs more (where a full
// CTA replaces four quarter-size ones, reduce_ncta drops by 3); the CTAs past the slices are empty.
int64_t reduce_ctas(int64_t n_entries, int num_kv) {
    return g1250::reduce_ncta(num_kv + n_entries) + 3;
}

// the slice points (int2, dkv_reduce_part_kernel) a reduce reads
int64_t reduce_points(int64_t n_entries, int num_kv) {
    return reduce_ctas(n_entries, num_kv) * g1250::REDUCE_WAVES + 1;
}

template<class T>
int dkv_reduce_launch(const void* partial, const int* row_ptr, float* dkv, int dkv_stride,
                      bf16_t* dkv_bf16, int num_kv, int accumulate, int partial_f32, float* ws,
                      int64_t n_entries, hipStream_t s) {
    const int ncta = (int)reduce_ctas(n_entries, num_kv);
    fp32x4_t* piece = reinterpret_cast<fp32x4_t*>(ws);
    int* meta = reinterpret_cast<int*>(ws + 2L * ncta * T::QK_DIM);
    // with accumulate the chunk's row sums go to the ws rows past the pieces and meta, and
    // dkv_reduce_add_kernel adds them
    float* sums = ws + (2L * ncta + (2L * ncta + T::QK_DIM - 1) / T::QK_DIM) * T::QK_DIM;
    float* out = accumulate ? sums : dkv;
    const int out_stride = accumulate ? T::QK_DIM : dkv_stride;
    bf16_t* out16 = accumulate ? nullptr : dkv_bf16;
    // the slice points after the row sums
    int2* part = reinterpret_cast<int2*>(sums + (long)num_kv * T::QK_DIM);
    const int npts = (int)reduce_points(n_entries, num_kv), cap = (int)n_entries;
    hipLaunchKernelGGL(g1250::dkv_reduce_part_kernel, dim3((npts + 3) / 4), dim3(128), 0, s,
                       row_ptr, num_kv, cap, npts, part);
    const dim3 block(g1250::WAVE * g1250::REDUCE_WAVES);
    if (partial_f32)
        hipLaunchKernelGGL((g1250::dkv_reduce_kernel<T, true>), dim3(ncta), block, 0, s, partial,
                           row_ptr, out, out_stride, out16, num_kv, piece, meta, cap,
                           (const int2*)part, ncta);
    else
        hipLaunchKernelGGL((g1250::dkv_reduce_kernel<T, false>), dim3(ncta), block, 0, s, partial,
                           row_ptr, out, out_stride, out16, num_kv, piece, meta, cap,
                           (const int2*)part, ncta);
    hipLaunchKernelGGL((g1250::dkv_reduce_fix_kernel<T>), dim3((ncta + 3) / 4), dim3(128), 0, s,
                       (const int*)meta, (const fp32x4_t*)piece, ncta, out, out_stride, out16,
                       num_kv);
    if (accumulate)
        hipLaunchKernelGGL((g1250::dkv_reduce_add_kernel<T>),
                           dim3((num_kv * (T::QK_DIM / 8) + 255) / 256), dim3(256), 0, s,
                           (const float*)sums, row_ptr, num_kv, dkv, dkv_stride, dkv_bf16);
    return (int)hipGetLastError();
}

// Fallback CSR (num_kv > CSR_KV_MAX): rocPRIM radix sort on the low bit_width(num_kv) bits.
int csr_bits(int num_kv) { return 32 - __builtin_clz((unsigned)num_kv); }
void csr_parts(int num_tokens, int& tokens_per_part, int& num_parts) {
    tokens_per_part = (num_tokens + 255) / 256;
    num_parts = (num_tokens + tokens_per_part - 1) / tokens_per_part;
}

// The code object's kernel, loaded once per (path, symbol).
hipFunction_t asm_kernel(const char* co, const char* symbol) {
    static std::mutex mu;
    static std::map<std::string, hipFunction_t> fns;
    const std::lock_guard<std::mutex> lock(mu);
    const std::string key = std::string(co) + ':' + symbol;
    auto it = fns.find(key);
    if (it != fns.end()) return it->second;
    hipModule_t m;
    hipFunction_t f;
    if (hipModuleLoad(&m, co) != hipSuccess) return nullptr;
    if (hipModuleGetFunction(&f, m, symbol) != hipSuccess) return nullptr;
    return fns[key] = f;
}

// The asm kernel 1's lists in the pre-pass format from the run's lists idx [n, len] (rows ld apart;
// top-k, or union lists with umask): an entry is row | bits << 24 for a row in [0, num_kv) (bits:
// umask's, 1 for a token), else the list's first row (0 if that one is unused), and with out the
// list itself at out [n, len]; meta = 2 ceil(lens / 64) in all four fields (the M96 kernel 1's tile
// meta) and, with vmeta, vmeta = (ceil(lens / 64), 0, 0, ceil(lens / 64)) (dkv_partial_v2's on the
// M96 items: both lists over all blocks); with bnd (MIX lists in the group layout, list b from
// entry bnd.x, list a up to bnd.y) the group layout's (a_blk, 0, b0, b_blk) as vmeta and in tiles
// as meta; tokens (no umask) get lens = len. One workgroup a list, 4 entries a thread at a time.
__global__ __launch_bounds__(256) void k1_lists_kernel(const int* __restrict__ idx,
                                                       const uint8_t* __restrict__ umask, int n,
                                                       int len, int ld, int num_kv,
                                                       int* __restrict__ rows,
                                                       int* __restrict__ out,
                                                       int* __restrict__ lens,
                                                       int4* __restrict__ meta,
                                                       int4* __restrict__ vmeta,
                                                       const int2* __restrict__ bnd) {
    const int i = blockIdx.x;
    if (i >= n || ld < len) return;
    const long src = (long)i * ld, base = (long)i * len;
    const int first = idx[src], pad = (unsigned)first < (unsigned)num_kv ? first : 0;
    auto entry = [&](int r, unsigned bits) {
        return (unsigned)r < (unsigned)num_kv ? (int)((unsigned)r | bits << 24) : pad;
    };
    for (int j = 4 * (int)threadIdx.x; j < len; j += 4 * 256) {
        const int4 r = *reinterpret_cast<const int4*>(idx + src + j);
        const uchar4 b = umask ? *reinterpret_cast<const uchar4*>(umask + src + j)
                               : make_uchar4(1, 1, 1, 1);
        *reinterpret_cast<int4*>(rows + base + j) =
            make_int4(entry(r.x, b.x), entry(r.y, b.y), entry(r.z, b.z), entry(r.w, b.w));
        if (out) *reinterpret_cast<int4*>(out + base + j) = r;
    }
    if (threadIdx.x) return;
    const int l = umask ? lens[i] : len, t = (l + 63) / 64 * 2;
    if (!umask) lens[i] = len;
    if (bnd) {
        const int2 b = bnd[i];
        const int a = (b.y + 63) / 64, b0 = b.x / 64, nb = l > b.x ? t / 2 - b0 : 0;
        meta[i] = make_int4(2 * a, 0, 2 * b0, 2 * nb);
        vmeta[i] = make_int4(a, 0, b0, nb);
        return;
    }
    meta[i] = make_int4(t, t, t, t);
    if (vmeta) vmeta[i] = make_int4(t / 2, 0, 0, t / 2);
}
}   // namespace

extern "C" {

// gfx1250 has no register-pinned code object to load (the asm kernel 1 loads at its first launch).
int sparse_mla_bwd_load_co(const char*) { return 0; }
int sparse_mla_bwd_co_loaded() { return 1; }

int sparse_mla_bwd_record_heads(int num_heads) { return record_heads(num_heads); }

int sparse_mla_bwd_dq(int64_t q, int64_t kv, int64_t dout, int64_t o, int64_t lse, int64_t indices,
                      int64_t dq, int64_t p, int64_t ds, int64_t delta, int num_tokens,
                      int num_heads, int topk, int num_kv, int qk_dim, float softmax_scale,
                      int q_token_stride, int q_head_stride, int do_token_stride,
                      int do_head_stride, int o_token_stride, int o_head_stride,
                      int lse_token_stride, int lse_head_stride, int64_t stream) {
    return sparse_mla_bwd_dq_union(q, kv, dout, o, lse, indices, dq, p, ds, delta, num_tokens,
                                   num_heads, topk, num_kv, qk_dim, softmax_scale, q_token_stride,
                                   q_head_stride, do_token_stride, do_head_stride, o_token_stride,
                                   o_head_stride, lse_token_stride, lse_head_stride, 0, 0, 0,
                                   stream);
}

// dq of union items (sparse_mla_bwd_gfx1250_union.cuh): num_tokens items of num_heads = g H <= 128
// rows, indices / umask the union lists of topk <= 8 * 2048 entries, ulen their lengths; with
// tok_heads = 0 the dq of tokens.
int sparse_mla_bwd_dq_union(int64_t q, int64_t kv, int64_t dout, int64_t o, int64_t lse,
                            int64_t indices, int64_t dq, int64_t p, int64_t ds, int64_t delta,
                            int num_tokens, int num_heads, int topk, int num_kv, int qk_dim,
                            float softmax_scale, int q_token_stride, int q_head_stride,
                            int do_token_stride, int do_head_stride, int o_token_stride,
                            int o_head_stride, int lse_token_stride, int lse_head_stride,
                            int64_t umask, int64_t ulen, int tok_heads, int64_t stream) {
    const g1250::dq_union_args u{ptr_of<const unsigned char>(umask), ptr_of<const int>(ulen),
                                 tok_heads};
    if (qk_dim != 576 && qk_dim != 512) return SPARSE_MLA_BWD_ERR_QK_DIM;
    if (topk > (tok_heads ? 8 : 1) * d576_t::TOPK_MAX || topk % d576_t::BLOCK_KEYS)
        return SPARSE_MLA_BWD_ERR_TOPK;
    if (num_heads < 1 || num_heads > 128) return SPARSE_MLA_BWD_ERR_SHAPE;
    if (tok_heads && (!umask || !ulen)) return SPARSE_MLA_BWD_ERR_ARGS;
    if (num_kv < 1 || (int64_t)num_kv * qk_dim * 2 >= (int64_t(1) << 32))
        return SPARSE_MLA_BWD_ERR_SHAPE;
    const sparse_mla_bwd_dq_kargs kargs{ptr_of<const bf16_t>(q),
                                        ptr_of<const bf16_t>(kv),
                                        ptr_of<const bf16_t>(dout),
                                        ptr_of<const bf16_t>(o),
                                        ptr_of<const float>(lse),
                                        ptr_of<const int>(indices),
                                        ptr_of<bf16_t>(dq),
                                        ptr_of<bf16_t>(p),
                                        ptr_of<bf16_t>(ds),
                                        num_tokens,
                                        num_heads,
                                        topk,
                                        num_kv,
                                        softmax_scale,
                                        ptr_of<float>(delta),
                                        q_token_stride,
                                        q_head_stride,
                                        do_token_stride,
                                        do_head_stride,
                                        o_token_stride,
                                        o_head_stride,
                                        lse_token_stride,
                                        lse_head_stride};
    const hipStream_t s = ptr_of<ihipStream_t>(stream);
    return qk_dim == 576 ? dq_launch<d576_t>(kargs, u, s) : dq_launch<d512_t>(kargs, u, s);
}

// The union lists of num_items items of g tokens (indices [num_tokens, topk]: the last item's
// tokens may end early) into uidx / umask [num_items, lp] and ulen [num_items].
int sparse_mla_bwd_union(int64_t indices, int num_items, int g, int topk, int num_tokens,
                         int num_kv, int lp, int64_t uidx, int64_t umask, int64_t ulen, int half,
                         int64_t bnd, int64_t stream) {
    if (g < 2 || g > 8 || num_kv > g1250::UNION_KV_MAX || lp % d576_t::BLOCK_KEYS ||
        lp < g * topk || g * topk > g1250::UNION_SLOTS)
        return SPARSE_MLA_BWD_ERR_SHAPE;
    if (num_items < 1 || num_tokens <= (num_items - 1) * g || num_tokens > num_items * g ||
        half < 0 || (half && (half >= g || g > 4 || !bnd || bnd % 8)))
        return SPARSE_MLA_BWD_ERR_ARGS;
    // the map's fields: 2 / 4 / 8 bits a row
    const auto k = half ? (g <= 2 ? g1250::union_kernel<2, true> : g1250::union_kernel<4, true>)
                   : g <= 2 ? g1250::union_kernel<2, false>
                   : g <= 4 ? g1250::union_kernel<4, false>
                            : g1250::union_kernel<8, false>;
    hipLaunchKernelGGL(k, dim3(num_items), dim3(g1250::UNION_THREADS), 0,
                       ptr_of<ihipStream_t>(stream), ptr_of<const int>(indices), g, topk,
                       num_tokens, num_kv, lp, ptr_of<int>(uidx), ptr_of<unsigned char>(umask),
                       ptr_of<int>(ulen), half, ptr_of<int2>(bnd));
    return (int)hipGetLastError();
}

int64_t sparse_mla_bwd_csr_ws_bytes(int num_kv) {
    const int64_t nw = (num_kv + 3) / 4;
    return 256 * nw * 4 + 256 * nw * 8 + nw * 16 + 4096;   // hist, off, local, blocksum
}

int64_t sparse_mla_bwd_csr_temp_bytes(int n, int num_kv) {
    size_t bytes = 0;
    (void)rocprim::radix_sort_pairs(
        nullptr, bytes,
        rocprim::make_transform_iterator((const int*)nullptr, g950::csr_sort_key{num_kv}),
        (unsigned*)nullptr, rocprim::counting_iterator<int>(0), (int*)nullptr, n, 0,
        csr_bits(num_kv));
    return (int64_t)bytes;
}

int sparse_mla_bwd_csr_transpose(int64_t indices, int num_tokens, int topk, int num_kv,
                                 int64_t dest, int64_t row_ptr, int64_t ws, int64_t stream) {
    if (num_kv > g950::CSR_KV_MAX || num_tokens > g950::CSR_TOKENS_MAX || num_tokens <= 0 ||
        topk > 2 * g950::CSR_BLOCK_SIZE)
        return SPARSE_MLA_BWD_ERR_SHAPE;
    const hipStream_t s = ptr_of<ihipStream_t>(stream);
    int tokens_per_part, num_parts;
    csr_parts(num_tokens, tokens_per_part, num_parts);
    const int nw = (num_kv + 3) / 4;
    unsigned* hist = ptr_of<unsigned>(ws);
    unsigned* off = hist + (size_t)256 * nw;
    int* local = (int*)(off + (size_t)256 * 2 * nw);
    int* blocksum = local + 4 * (size_t)nw;
    const int nblk = (nw + g1250::CSR_OFF_WORDS - 1) / g1250::CSR_OFF_WORDS;
    static bool attr = false;
    if (!attr) {
        (void)hipFuncSetAttribute((const void*)g1250::csr_count_kernel,
                                  hipFuncAttributeMaxDynamicSharedMemorySize, g950::CSR_KV_MAX);
        (void)hipFuncSetAttribute((const void*)g1250::csr_scatter_kernel,
                                  hipFuncAttributeMaxDynamicSharedMemorySize, 168 * 1024);
        attr = true;
    }
    hipLaunchKernelGGL(g1250::csr_count_kernel, dim3(num_parts), dim3(g950::CSR_BLOCK_SIZE),
                       nw * 4, s, ptr_of<const int>(indices), num_tokens, topk, tokens_per_part,
                       num_kv, hist);
    hipLaunchKernelGGL(g1250::csr_offsets_kernel, dim3(nblk), dim3(g1250::CSR_OFFSETS_BLOCK_SIZE),
                       0, s, hist, num_parts, nw, off, local, blocksum);
    hipLaunchKernelGGL(g1250::csr_scatter_kernel, dim3(num_parts), dim3(g950::CSR_BLOCK_SIZE),
                       nw * 8 + (nblk + 1) * 4, s, ptr_of<const int>(indices), num_tokens, topk,
                       tokens_per_part, num_kv, off, (const int*)local, (const int*)blocksum,
                       ptr_of<int>(row_ptr), ptr_of<int>(dest));
    return (int)hipGetLastError();
}

int sparse_mla_bwd_csr_sort(int64_t indices, int n, int num_kv, int64_t keys, int64_t inv,
                            int64_t row_ptr, int64_t temp, int64_t temp_bytes, int64_t dest,
                            int64_t stream) {
    const hipStream_t s = ptr_of<ihipStream_t>(stream);
    size_t bytes = (size_t)temp_bytes;
    hipError_t e = rocprim::radix_sort_pairs(
        ptr_of<void>(temp), bytes,
        rocprim::make_transform_iterator(ptr_of<const int>(indices), g950::csr_sort_key{num_kv}),
        ptr_of<unsigned>(keys), rocprim::counting_iterator<int>(0), ptr_of<int>(inv), n, 0,
        csr_bits(num_kv), s);
    if (e != hipSuccess) return (int)e;
    hipLaunchKernelGGL(g950::csr_row_ptr_kernel, dim3((n + 1 + 255) / 256), dim3(256), 0, s,
                       ptr_of<const unsigned>(keys), n, num_kv, ptr_of<int>(row_ptr));
    e = hipMemsetAsync(ptr_of<void>(dest), 0xff, (size_t)n * 4, s);
    if (e != hipSuccess) return (int)e;
    hipLaunchKernelGGL(g950::csr_dest_kernel, dim3((n + 255) / 256), dim3(256), 0, s,
                       ptr_of<const int>(inv), ptr_of<const int>(row_ptr), num_kv,
                       ptr_of<int>(dest));
    return (int)hipGetLastError();
}

int sparse_mla_bwd_dkv_partial(int64_t q, int64_t dout, int64_t p, int64_t ds, int64_t dest,
                               int64_t partial, int64_t trash, int num_tokens, int num_heads,
                               int topk, int qk_dim, int partial_f32, int q_token_stride,
                               int q_head_stride, int do_token_stride, int do_head_stride,
                               int64_t stream) {
    return sparse_mla_bwd_dkv_partial_seg(q, dout, p, ds, dest, partial, trash, num_tokens,
                                          num_heads, topk, qk_dim, partial_f32, q_token_stride,
                                          q_head_stride, do_token_stride, do_head_stride, 1,
                                          stream);
}

// dkv_partial with seg tokens per Q / dO row set: token t takes the rows of t / seg (the segments
// of a union item).
int sparse_mla_bwd_dkv_partial_seg(int64_t q, int64_t dout, int64_t p, int64_t ds, int64_t dest,
                                   int64_t partial, int64_t trash, int num_tokens, int num_heads,
                                   int topk, int qk_dim, int partial_f32, int q_token_stride,
                                   int q_head_stride, int do_token_stride, int do_head_stride,
                                   int seg, int64_t stream) {
    if (qk_dim != 576 && qk_dim != 512) return SPARSE_MLA_BWD_ERR_QK_DIM;
    if (seg < 1) return SPARSE_MLA_BWD_ERR_ARGS;
    const sparse_mla_bwd_dkv_partial_kargs kargs{ptr_of<const bf16_t>(q),
                                                 ptr_of<const bf16_t>(dout),
                                                 ptr_of<const bf16_t>(p),
                                                 ptr_of<const bf16_t>(ds),
                                                 ptr_of<const int>(dest),
                                                 ptr_of<void>(partial),
                                                 ptr_of<void>(trash),
                                                 num_tokens,
                                                 num_heads,
                                                 topk,
                                                 q_token_stride,
                                                 q_head_stride,
                                                 do_token_stride,
                                                 do_head_stride};
    const hipStream_t s = ptr_of<ihipStream_t>(stream);
    if (qk_dim == 576)
        return partial_f32 ? dkv_partial_launch<d576_t, true>(kargs, seg, s)
                           : dkv_partial_launch<d576_t, false>(kargs, seg, s);
    return partial_f32 ? dkv_partial_launch<d512_t, true>(kargs, seg, s)
                       : dkv_partial_launch<d512_t, false>(kargs, seg, s);
}

// dkv_partial_seg on the records of the asm kernel 1 (RF), Q/K 576: lists of list_heads record
// heads, one of 64 up to 64 heads, two for 65..96 heads (the M96 kernel 1: 48 + 48, or 64 + 32).
int sparse_mla_bwd_dkv_partial_rf(int64_t q, int64_t dout, int64_t p, int64_t ds, int64_t dest,
                                  int64_t partial, int64_t trash, int num_tokens, int num_heads,
                                  int topk, int q_token_stride, int q_head_stride,
                                  int do_token_stride, int do_head_stride, int seg,
                                  int list_heads, int64_t stream) {
    if (num_heads < 1 || num_heads > 96) return SPARSE_MLA_BWD_ERR_HEADS;
    if (list_heads != 64 && (list_heads != 48 || num_heads <= 64)) return SPARSE_MLA_BWD_ERR_ARGS;
    if (seg < 1) return SPARSE_MLA_BWD_ERR_ARGS;
    const sparse_mla_bwd_dkv_partial_kargs kargs{ptr_of<const bf16_t>(q),
                                                 ptr_of<const bf16_t>(dout),
                                                 ptr_of<const bf16_t>(p),
                                                 ptr_of<const bf16_t>(ds),
                                                 ptr_of<const int>(dest),
                                                 ptr_of<void>(partial),
                                                 ptr_of<void>(trash),
                                                 num_tokens,
                                                 num_heads,
                                                 topk,
                                                 q_token_stride,
                                                 q_head_stride,
                                                 do_token_stride,
                                                 do_head_stride};
    const hipStream_t s = ptr_of<ihipStream_t>(stream);
    if (num_heads <= 64)
        hipLaunchKernelGGL((g1250::dkv_partial_kernel<d576_t, 64, 2, false, 64>),
                           dim3(num_tokens), dim3(128), 0, s, kargs, seg);
    else if (list_heads == 48)
        hipLaunchKernelGGL((g1250::dkv_partial_kernel<d576_t, 96, 2, false, 48>),
                           dim3(num_tokens), dim3(128), 0, s, kargs, seg);
    else
        hipLaunchKernelGGL((g1250::dkv_partial_kernel<d576_t, 96, 2, false, 64>),
                           dim3(num_tokens), dim3(128), 0, s, kargs, seg);
    return (int)hipGetLastError();
}

int sparse_mla_bwd_k1_lists(int64_t idx, int64_t umask, int n, int width, int ld, int num_kv,
                            int64_t rows, int64_t out, int64_t lens, int64_t meta, int64_t vmeta,
                            int64_t bnd, int64_t stream) {
    if (n < 1 || width < 4 || width % 4 || ld < width || ld % 4 || num_kv < 1 ||
        (idx | rows | out | meta | vmeta) % 16 || umask % 4 || bnd % 8 ||
        (bnd && (!umask || !vmeta)))
        return SPARSE_MLA_BWD_ERR_ARGS;
    hipLaunchKernelGGL(k1_lists_kernel, dim3(n), dim3(256), 0, ptr_of<ihipStream_t>(stream),
                       ptr_of<const int>(idx), ptr_of<const uint8_t>(umask), n, width, ld,
                       num_kv, ptr_of<int>(rows), ptr_of<int>(out), ptr_of<int>(lens),
                       ptr_of<int4>(meta), ptr_of<int4>(vmeta), ptr_of<const int2>(bnd));
    return (int)hipGetLastError();
}

// v2's dkv_partial (Q/K 576, bf16 partial rows) on pairs of the asm kernel 1's lists in the group
// layout: unit u (num_tokens / seg of them) is a pair of lists over its union of seg x topk slots
// (dest from u seg topk; -1: a trash row; the partial buffer holds num_tokens topk rows and
// PARTIAL_TRASH_ROWS + 1 past them), meta[u] = (a_blk, 0, b0, b_blk); list t's RF records at
// (2 u + t) topk_tok 64 heads, its record block r is union block r (t = 0) or b0 + r; the unit's
// q / do rows from u q_rows, list 1's from row b_row, those from row `rows` on (past a short last
// union item's tokens) read as 0. mode 0: lists of 64 record heads (rows past 64 + b_row are not
// read), 1: the M96 kernel 1's 64 + 32 heads, 2: its 48 + 48 (MIX).
int sparse_mla_bwd_dkv_partial_v2(int64_t q, int64_t dout, int64_t p, int64_t ds, int64_t dest,
                                  int64_t partial, int64_t trash, int num_tokens, int topk, int seg,
                                  int64_t meta, int topk_tok, int q_rows, int b_row, int mode,
                                  int rows, int64_t stream) {
    if (seg < 1 || num_tokens < seg || num_tokens % seg || topk < 64 || topk % 64 ||
        topk_tok < 64 || topk_tok % 64 || b_row < 1 || b_row > 64 || q_rows < b_row || mode < 0 ||
        mode > 2 || rows < 1 || rows > num_tokens / seg * q_rows ||
        (int64_t)num_tokens * topk > 0x7fffffff - g1250::PARTIAL_TRASH_ROWS)
        return SPARSE_MLA_BWD_ERR_ARGS;
    const sparse_mla_bwd_dkv_partial_kargs kargs{ptr_of<const bf16_t>(q),
                                                 ptr_of<const bf16_t>(dout),
                                                 ptr_of<const bf16_t>(p),
                                                 ptr_of<const bf16_t>(ds),
                                                 ptr_of<const int>(dest),
                                                 ptr_of<void>(partial),
                                                 ptr_of<void>(trash),
                                                 num_tokens,
                                                 mode ? 128 : 64 + b_row,
                                                 topk,
                                                 q_rows * 576,
                                                 576,
                                                 q_rows * 512,
                                                 512};
    const hipStream_t s = ptr_of<ihipStream_t>(stream);
    const int4* m = ptr_of<const int4>(meta);
    const dim3 grid(num_tokens / seg);
    if (mode == 0)
        hipLaunchKernelGGL(g1250::dkv_partial_grp_kernel<d576_t>, grid, dim3(256), 0, s, kargs, seg,
                           m, topk_tok, b_row, rows);
    else if (mode == 1)
        hipLaunchKernelGGL((g1250::dkv_partial_grp96_kernel<d576_t, false>), grid, dim3(256), 0, s,
                           kargs, seg, m, topk_tok, b_row, rows);
    else
        hipLaunchKernelGGL((g1250::dkv_partial_grp96_kernel<d576_t, true>), grid, dim3(256), 0, s,
                           kargs, seg, m, topk_tok, b_row, rows);
    return (int)hipGetLastError();
}

// One launch of kernel `symbol` of code object `co` (loaded once): grid x 128 threads, kernarg
// the `kernarg_bytes` bytes at host address kernarg (copied by the launch).
int sparse_mla_bwd_asm_launch(const char* co, const char* symbol, int64_t kernarg,
                              int kernarg_bytes, int grid, int64_t stream) {
    const hipFunction_t f = asm_kernel(co, symbol);
    if (!f) return SPARSE_MLA_BWD_ERR_NO_CO;
    size_t bytes = kernarg_bytes;
    void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, ptr_of<void>(kernarg),
                      HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes, HIP_LAUNCH_PARAM_END};
    return (int)hipModuleLaunchKernel(f, grid, 1, 1, 128, 1, 1, 0, ptr_of<ihipStream_t>(stream),
                                      nullptr, config);
}

int64_t sparse_mla_bwd_dkv_reduce_ws_rows(int64_t n_entries, int num_kv, int qk_dim) {
    if (qk_dim != 576 && qk_dim != 512) return SPARSE_MLA_BWD_ERR_QK_DIM;
    const int64_t ncta = reduce_ctas(n_entries, num_kv);
    // pieces, meta, the row sums, the slice points
    return 2 * ncta + (2 * ncta + qk_dim - 1) / qk_dim + num_kv +
           (2 * reduce_points(n_entries, num_kv) + qk_dim - 1) / qk_dim;
}

int sparse_mla_bwd_dkv_reduce(int64_t partial, int64_t row_ptr, int64_t dkv, int64_t dkv_bf16,
                              int num_kv, int qk_dim, int accumulate, int partial_f32, int64_t ws,
                              int64_t n_entries, int dkv_stride, int64_t stream) {
    if (qk_dim != 576 && qk_dim != 512) return SPARSE_MLA_BWD_ERR_QK_DIM;
    if (!dkv && (accumulate || !dkv_bf16)) return SPARSE_MLA_BWD_ERR_ARGS;
    if (!ws || dkv_stride < qk_dim) return SPARSE_MLA_BWD_ERR_ARGS;
    const hipStream_t s = ptr_of<ihipStream_t>(stream);
    auto launch = [&](auto t) {
        using T = decltype(t);
        return dkv_reduce_launch<T>(ptr_of<const void>(partial), ptr_of<const int>(row_ptr),
                                    ptr_of<float>(dkv), dkv_stride, ptr_of<bf16_t>(dkv_bf16),
                                    num_kv, accumulate, partial_f32, ptr_of<float>(ws), n_entries,
                                    s);
    };
    return qk_dim == 576 ? launch(d576_t{}) : launch(d512_t{});
}

int64_t sparse_mla_bwd_dsink_ws_bytes(int num_heads) {
    return (int64_t)g950::DSINK_CTAS * ((num_heads + 3) & ~3) * 4;
}

// The launch takes ticket slot k % DSINK_SLOTS for its k-th call (dsink_kernel).
int sparse_mla_bwd_dsink(int64_t sink, int64_t lse, int64_t delta, int num_tokens, int num_heads,
                         int64_t d_sink, int64_t ws, int lse_token_stride, int lse_head_stride,
                         int64_t stream) {
    if (num_heads < 1 || num_heads > 128 || num_tokens < 1) return SPARSE_MLA_BWD_ERR_SHAPE;
    static std::atomic<unsigned> next{0};
    const int slot = (int)(next.fetch_add(1, std::memory_order_relaxed) % g950::DSINK_SLOTS);
    const int tpc = (num_tokens + g950::DSINK_CTAS - 1) / g950::DSINK_CTAS,
              ncta = (num_tokens + tpc - 1) / tpc;
    hipLaunchKernelGGL(g950::dsink_kernel, dim3(ncta), dim3(g950::DSINK_THREADS), 0,
                       ptr_of<ihipStream_t>(stream), ptr_of<const float>(sink),
                       ptr_of<const float>(lse), lse_token_stride, lse_head_stride,
                       ptr_of<const float>(delta), num_tokens, num_heads, tpc, ptr_of<float>(ws),
                       ptr_of<float>(d_sink), slot);
    return (int)hipGetLastError();
}

}   // extern "C"
