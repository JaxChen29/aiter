// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Sparse MLA training backward (Q/K 576 or 512, V/O 512, gfx950, bf16): the host entry points
// (sparse_mla_bwd.h) and the stock-compiled kernels.  Per chunk of tokens: dq (the register-pinned
// code object) -> csr -> dkv_partial (dkv_partial_kernel here, or the pinned one of the code object
// for records of 96 / 128 heads) -> dkv_reduce; dsink once per call with an attention sink.  See
// sparse_mla_bwd_common.cuh.
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <rocprim/rocprim.hpp>

#include "sparse_mla_bwd.h"
#include "sparse_mla_bwd_gfx950_csr.cuh"
#include "sparse_mla_bwd_gfx950_dsink.cuh"
#include "sparse_mla_bwd_gfx950_dkv_partial.cuh"
#include "sparse_mla_bwd_gfx950_dkv_reduce.cuh"

namespace {
using namespace opus_sparse_mla_bwd;
using namespace opus_sparse_mla_bwd::gfx950;
using d576_t = sparse_mla_bwd_traits<576>;
using d512_t = sparse_mla_bwd_traits<512>;

template<class P>
P* ptr_of(int64_t a) {
    return reinterpret_cast<P*>(static_cast<intptr_t>(a));
}

// The register-pinned kernels (sparse_mla_bwd_gfx950_pin.cu, built by build_co.sh): dq for every
// head count and dkv_partial for P / dS records of 96 / 128 heads.  They are required: without the
// code object those launches return SPARSE_MLA_BWD_ERR_NO_CO.
enum {
    CO_DQ_H64,
    CO_DQ_H64W,
    CO_DQ_H128,
    CO_DQ_H128W,
    CO_DKV_PARTIAL_H128,
    CO_DKV_PARTIAL_H96,
    CO_KERNELS
};
const char* const co_kernel_names[CO_KERNELS] = {
    "dq_d%d_h64",             // 49..64 heads
    "dq_d%d_h64w",            // up to 48 heads (padding waves)
    "dq_d%d_h128",            // 113..128 heads (2 CTAs of 64 per token)
    "dq_d%d_h128w",           // 65..112 heads (2 CTAs of 64 per token, padding waves)
    "dkv_partial_d%d_h128",   // records of 128 heads
    "dkv_partial_d%d_h96"};   // records of 96 heads
constexpr int CO_QK_DIMS[2] = {576, 512};
hipModule_t g_co = nullptr;
hipFunction_t g_co_kernels[2][CO_KERNELS] = {};   // [Q/K 576, 512][kernel]

int qk_dim_index(int qk_dim) { return qk_dim == 576 ? 0 : qk_dim == 512 ? 1 : -1; }

int launch_co(hipFunction_t f, unsigned grid, void* args, hipStream_t s) {
    void* kargs[] = {args};
    return (int)hipModuleLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, s, kargs, nullptr);
}

template<class T, bool F32>
int dkv_partial_launch(const sparse_mla_bwd_dkv_partial_kargs& kargs, hipStream_t s) {
    const dim3 grid(kargs.num_tokens), block(256);
    const int rec_heads = record_heads(kargs.num_heads);
    switch (rec_heads / 16) {
    case 1:
        hipLaunchKernelGGL((dkv_partial_kernel<T, 16, 2, F32>), grid, block, 0, s, kargs);
        break;
    case 2:
        hipLaunchKernelGGL((dkv_partial_kernel<T, 32, 2, F32>), grid, block, 0, s, kargs);
        break;
    case 3:
        hipLaunchKernelGGL((dkv_partial_kernel<T, 48, 2, F32>), grid, block, 0, s, kargs);
        break;
    case 4:
        hipLaunchKernelGGL((dkv_partial_kernel<T, 64, 2, F32>), grid, block, 0, s, kargs);
        break;
    // records of 96 / 128 heads: the pinned kernel; fp32 partial rows: dkv_partial_kernel (> 256
    // VGPRs: 1 CTA per CU)
    case 6:
    case 8:
        if constexpr (F32) {
            if (rec_heads == 96)
                hipLaunchKernelGGL((dkv_partial_kernel<T, 96, 1, true>), grid, block, 0, s, kargs);
            else
                hipLaunchKernelGGL((dkv_partial_kernel<T, 128, 1, true>), grid, block, 0, s, kargs);
        } else {
            if (!g_co) return SPARSE_MLA_BWD_ERR_NO_CO;
            sparse_mla_bwd_dkv_partial_kargs args = kargs;
            const hipFunction_t f =
                g_co_kernels[qk_dim_index(T::QK_DIM)]
                            [rec_heads == 96 ? CO_DKV_PARTIAL_H96 : CO_DKV_PARTIAL_H128];
            return launch_co(f, (unsigned)kargs.num_tokens, &args, s);
        }
        break;
    default: return SPARSE_MLA_BWD_ERR_HEADS;
    }
    return (int)hipGetLastError();
}

int64_t reduce_ctas(int64_t n_entries, int num_kv) {
    return ((int64_t)num_kv + n_entries + REDUCE_CTA_ITEMS - 1) / REDUCE_CTA_ITEMS;
}

template<class T>
int dkv_reduce_launch(const void* partial, const int* row_ptr, float* dkv, int dkv_stride,
                      bf16_t* dkv_bf16, int num_kv, int accumulate, int partial_f32, float* ws,
                      int64_t n_entries, hipStream_t s) {
    const int ncta = (int)reduce_ctas(n_entries, num_kv);
    fp32x4_t* piece = reinterpret_cast<fp32x4_t*>(ws);
    int* meta = reinterpret_cast<int*>(ws + 2L * ncta * T::QK_DIM);
    if (partial_f32)
        hipLaunchKernelGGL((dkv_reduce_kernel<T, true>), dim3(ncta), dim3(64 * REDUCE_WAVES), 0, s,
                           partial, row_ptr, dkv, dkv_stride, dkv_bf16, accumulate, num_kv, piece,
                           meta);
    else
        hipLaunchKernelGGL((dkv_reduce_kernel<T, false>), dim3(ncta), dim3(64 * REDUCE_WAVES), 0, s,
                           partial, row_ptr, dkv, dkv_stride, dkv_bf16, accumulate, num_kv, piece,
                           meta);
    hipLaunchKernelGGL((dkv_reduce_fix_kernel<T>), dim3((ncta + 3) / 4), dim3(256), 0, s,
                       (const int*)meta, (const fp32x4_t*)piece, ncta, dkv, dkv_stride, dkv_bf16,
                       accumulate);
    return (int)hipGetLastError();
}

// Fallback CSR (num_kv > CSR_KV_MAX): rocPRIM radix sort of csr_sort_key on the low
// bit_width(num_kv) bits only (2^bits > num_kv, so the all-ones key of a masked slot sorts last).
int csr_bits(int num_kv) { return 32 - __builtin_clz((unsigned)num_kv); }
// Transposition CSR: tokens of the chunk in num_parts parts of tokens_per_part consecutive tokens.
void csr_parts(int num_tokens, int& tokens_per_part, int& num_parts) {
    tokens_per_part = (num_tokens + 255) / 256;
    num_parts = (num_tokens + tokens_per_part - 1) / tokens_per_part;
}
}   // namespace

extern "C" {

// Loads the code object once.  Returns hipSuccess, or the error of the load or of a missing entry
// point.
int sparse_mla_bwd_load_co(const char* path) {
    if (g_co) return 0;
    hipModule_t m = nullptr;
    hipError_t e = hipModuleLoad(&m, path);
    for (int d = 0; d < 2; ++d)
        for (int k = 0; k < CO_KERNELS; ++k) {
            char kernel[64], name[96];
            snprintf(kernel, sizeof(kernel), co_kernel_names[k], CO_QK_DIMS[d]);
            snprintf(name, sizeof(name), "opus_sparse_mla_bwd_%s_kernel", kernel);
            if (e == hipSuccess) e = hipModuleGetFunction(&g_co_kernels[d][k], m, name);
        }
    if (e != hipSuccess) {
        for (auto& fs : g_co_kernels)
            for (auto& f : fs) f = nullptr;
        if (m) (void)hipModuleUnload(m);
        (void)hipGetLastError();   // do not leave the error for the caller's next check
        return (int)e;
    }
    g_co = m;
    return 0;
}

int sparse_mla_bwd_co_loaded() { return g_co != nullptr; }

int sparse_mla_bwd_record_heads(int num_heads) {
    return opus_sparse_mla_bwd::record_heads(num_heads);
}

int sparse_mla_bwd_dq(int64_t q, int64_t kv, int64_t dout, int64_t o, int64_t lse, int64_t indices,
                      int64_t dq, int64_t p, int64_t ds, int64_t delta, int num_tokens,
                      int num_heads, int topk, int num_kv, int qk_dim, float softmax_scale,
                      int q_token_stride, int q_head_stride, int do_token_stride,
                      int do_head_stride, int o_token_stride, int o_head_stride,
                      int lse_token_stride, int lse_head_stride, int64_t stream) {
    const int d = qk_dim_index(qk_dim);
    if (d < 0) return SPARSE_MLA_BWD_ERR_QK_DIM;
    if (topk > d576_t::TOPK_MAX || topk % d576_t::BLOCK_KEYS) return SPARSE_MLA_BWD_ERR_TOPK;
    if (num_heads < 1 || num_heads > 128) return SPARSE_MLA_BWD_ERR_SHAPE;
    // the KV gather uses 32-bit buffer offsets
    if (num_kv < 1 || (int64_t)num_kv * qk_dim * 2 >= (int64_t(1) << 32))
        return SPARSE_MLA_BWD_ERR_SHAPE;
    if (!g_co) return SPARSE_MLA_BWD_ERR_NO_CO;
    sparse_mla_bwd_dq_kargs kargs{ptr_of<const bf16_t>(q),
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
    if (num_heads <= 64)
        return launch_co(g_co_kernels[d][num_heads <= 48 ? CO_DQ_H64W : CO_DQ_H64],
                         (unsigned)num_tokens, &kargs, s);
    // 65..128 heads: 2 CTAs of 64 heads per token, XCD-paired 1D grid (dq_cta)
    constexpr int XCDS = SPARSE_MLA_BWD_NUM_XCDS;
    const unsigned grid = (unsigned)((num_tokens + XCDS - 1) / XCDS * 2 * XCDS);
    return launch_co(g_co_kernels[d][num_heads <= 112 ? CO_DQ_H128W : CO_DQ_H128], grid, &kargs, s);
}

int64_t sparse_mla_bwd_csr_ws_bytes(int num_kv) {
    const int64_t nw = (num_kv + 3) / 4;
    return 256 * nw * 4 + 256 * nw * 8 + nw * 16 + 4096;   // hist, off, local, blocksum
}

int64_t sparse_mla_bwd_csr_temp_bytes(int n, int num_kv) {
    size_t bytes = 0;
    (void)rocprim::radix_sort_pairs(
        nullptr, bytes, rocprim::make_transform_iterator((const int*)nullptr, csr_sort_key{num_kv}),
        (unsigned*)nullptr, rocprim::counting_iterator<int>(0), (int*)nullptr, n, 0,
        csr_bits(num_kv));
    return (int64_t)bytes;
}

// Transposition CSR (csr_count_kernel).  Workspace: hist P * nw * 4 B, off P * nw * 8 B, local nw *
// 16 B, blocksum, with nw = ceil(num_kv / 4) and P <= 256.  Returns SPARSE_MLA_BWD_ERR_SHAPE if the
// shape needs the rocPRIM path.
int sparse_mla_bwd_csr_transpose(int64_t indices, int num_tokens, int topk, int num_kv,
                                 int64_t dest, int64_t row_ptr, int64_t ws, int64_t stream) {
    if (num_kv > CSR_KV_MAX || num_tokens > CSR_TOKENS_MAX || num_tokens <= 0 ||
        topk > 2 * CSR_BLOCK_SIZE)
        return SPARSE_MLA_BWD_ERR_SHAPE;
    const hipStream_t s = ptr_of<ihipStream_t>(stream);
    int tokens_per_part, num_parts;
    csr_parts(num_tokens, tokens_per_part, num_parts);
    const int nw = (num_kv + 3) / 4;
    unsigned* hist = ptr_of<unsigned>(ws);
    unsigned* off = hist + (size_t)256 * nw;
    int* local = (int*)(off + (size_t)256 * 2 * nw);
    int* blocksum = local + 4 * (size_t)nw;
    const int nblk = (nw + CSR_OFFSETS_BLOCK_SIZE - 1) / CSR_OFFSETS_BLOCK_SIZE;
    static bool attr = false;
    if (!attr) {
        (void)hipFuncSetAttribute((const void*)csr_count_kernel,
                                  hipFuncAttributeMaxDynamicSharedMemorySize, CSR_KV_MAX);
        (void)hipFuncSetAttribute((const void*)csr_scatter_kernel,
                                  hipFuncAttributeMaxDynamicSharedMemorySize, 160 * 1024);
        attr = true;
    }
    hipLaunchKernelGGL(csr_count_kernel, dim3(num_parts), dim3(CSR_BLOCK_SIZE), nw * 4, s,
                       ptr_of<const int>(indices), num_tokens, topk, tokens_per_part, num_kv, hist);
    hipLaunchKernelGGL(csr_offsets_kernel, dim3(nblk), dim3(CSR_OFFSETS_BLOCK_SIZE), 0, s, hist,
                       num_parts, nw, off, local, blocksum);
    hipLaunchKernelGGL(csr_scatter_kernel, dim3(num_parts), dim3(CSR_BLOCK_SIZE),
                       nw * 8 + (nblk + 1) * 4, s, ptr_of<const int>(indices), num_tokens, topk,
                       tokens_per_part, num_kv, off, (const int*)local, (const int*)blocksum,
                       ptr_of<int>(row_ptr), ptr_of<int>(dest));
    return (int)hipGetLastError();
}

// Fallback CSR: inv[] = positions (t_local * topk + slot) stably sorted by KV row, then dest =
// inverse of inv (-1 for masked slots), row_ptr[num_kv + 1].
int sparse_mla_bwd_csr_sort(int64_t indices, int n, int num_kv, int64_t keys, int64_t inv,
                            int64_t row_ptr, int64_t temp, int64_t temp_bytes, int64_t dest,
                            int64_t stream) {
    const hipStream_t s = ptr_of<ihipStream_t>(stream);
    size_t bytes = (size_t)temp_bytes;
    hipError_t e = rocprim::radix_sort_pairs(
        ptr_of<void>(temp), bytes,
        rocprim::make_transform_iterator(ptr_of<const int>(indices), csr_sort_key{num_kv}),
        ptr_of<unsigned>(keys), rocprim::counting_iterator<int>(0), ptr_of<int>(inv), n, 0,
        csr_bits(num_kv), s);
    if (e != hipSuccess) return (int)e;
    hipLaunchKernelGGL(csr_row_ptr_kernel, dim3((n + 1 + 255) / 256), dim3(256), 0, s,
                       ptr_of<const unsigned>(keys), n, num_kv, ptr_of<int>(row_ptr));
    e = hipMemsetAsync(ptr_of<void>(dest), 0xff, (size_t)n * 4, s);
    if (e != hipSuccess) return (int)e;
    hipLaunchKernelGGL(csr_dest_kernel, dim3((n + 255) / 256), dim3(256), 0, s,
                       ptr_of<const int>(inv), ptr_of<const int>(row_ptr), num_kv,
                       ptr_of<int>(dest));
    return (int)hipGetLastError();
}

int sparse_mla_bwd_dkv_partial(int64_t q, int64_t dout, int64_t p, int64_t ds, int64_t dest,
                               int64_t partial, int64_t trash, int num_tokens, int num_heads,
                               int topk, int qk_dim, int partial_f32, int q_token_stride,
                               int q_head_stride, int do_token_stride, int do_head_stride,
                               int64_t stream) {
    if (qk_dim_index(qk_dim) < 0) return SPARSE_MLA_BWD_ERR_QK_DIM;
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
        return partial_f32 ? dkv_partial_launch<d576_t, true>(kargs, s)
                           : dkv_partial_launch<d576_t, false>(kargs, s);
    return partial_f32 ? dkv_partial_launch<d512_t, true>(kargs, s)
                       : dkv_partial_launch<d512_t, false>(kargs, s);
}

// dkv_reduce workspace: rows of qk_dim fp32 for the merge-path CTA pieces and their meta, for
// n_entries partial rows
int64_t sparse_mla_bwd_dkv_reduce_ws_rows(int64_t n_entries, int num_kv, int qk_dim) {
    if (qk_dim_index(qk_dim) < 0) return SPARSE_MLA_BWD_ERR_QK_DIM;
    const int64_t ncta = reduce_ctas(n_entries, num_kv);
    return 2 * ncta + (2 * ncta + qk_dim - 1) / qk_dim;
}

int sparse_mla_bwd_dkv_reduce(int64_t partial, int64_t row_ptr, int64_t dkv, int64_t dkv_bf16,
                              int num_kv, int qk_dim, int accumulate, int partial_f32, int64_t ws,
                              int64_t n_entries, int dkv_stride, int64_t stream) {
    if (qk_dim_index(qk_dim) < 0) return SPARSE_MLA_BWD_ERR_QK_DIM;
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
    return (int64_t)DSINK_CTAS * ((num_heads + 3) & ~3) * 4;
}

// The launch takes ticket slot k % DSINK_SLOTS for its k-th call (dsink_kernel).
int sparse_mla_bwd_dsink(int64_t sink, int64_t lse, int64_t delta, int num_tokens, int num_heads,
                         int64_t d_sink, int64_t ws, int lse_token_stride, int lse_head_stride,
                         int64_t stream) {
    if (num_heads < 1 || num_heads > 128 || num_tokens < 1) return SPARSE_MLA_BWD_ERR_SHAPE;
    static std::atomic<unsigned> next{0};
    const int slot = (int)(next.fetch_add(1, std::memory_order_relaxed) % DSINK_SLOTS);
    const int tpc = (num_tokens + DSINK_CTAS - 1) / DSINK_CTAS, ncta = (num_tokens + tpc - 1) / tpc;
    hipLaunchKernelGGL(dsink_kernel, dim3(ncta), dim3(DSINK_THREADS), 0,
                       ptr_of<ihipStream_t>(stream), ptr_of<const float>(sink),
                       ptr_of<const float>(lse), lse_token_stride, lse_head_stride,
                       ptr_of<const float>(delta), num_tokens, num_heads, tpc, ptr_of<float>(ws),
                       ptr_of<float>(d_sink), slot);
    return (int)hipGetLastError();
}

// Union items, the RF dkv_partial, the asm launches and kernel 1's lists, the v2 dkv_partial and
// its pair builders are gfx1250 only.
int sparse_mla_bwd_union(int64_t, int, int, int, int, int, int, int64_t, int64_t, int64_t, int,
                         int64_t, int64_t) {
    return SPARSE_MLA_BWD_ERR_ARGS;
}
int sparse_mla_bwd_dq_union(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                            int64_t, int64_t, int64_t, int, int, int, int, int, float, int, int,
                            int, int, int, int, int, int, int64_t, int64_t, int, int64_t) {
    return SPARSE_MLA_BWD_ERR_ARGS;
}
int sparse_mla_bwd_dkv_partial_seg(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                   int, int, int, int, int, int, int, int, int, int, int64_t) {
    return SPARSE_MLA_BWD_ERR_ARGS;
}
int sparse_mla_bwd_dkv_partial_rf(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                  int, int, int, int, int, int, int, int, int, int64_t) {
    return SPARSE_MLA_BWD_ERR_ARGS;
}
int sparse_mla_bwd_asm_launch(const char*, const char*, int64_t, int, int, int64_t) {
    return SPARSE_MLA_BWD_ERR_ARGS;
}
int sparse_mla_bwd_k1_lists(int64_t, int64_t, int, int, int, int, int64_t, int64_t, int64_t,
                            int64_t, int64_t, int64_t, int64_t) {
    return SPARSE_MLA_BWD_ERR_ARGS;
}
int sparse_mla_bwd_dkv_partial_v2(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                  int, int, int, int64_t, int, int, int, int, int, int64_t) {
    return SPARSE_MLA_BWD_ERR_ARGS;
}
int sparse_mla_bwd_pair_prepass(int64_t, int, int, int, int, int, int64_t, int64_t, int64_t,
                                int64_t, int, int, int64_t) {
    return SPARSE_MLA_BWD_ERR_ARGS;
}
int sparse_mla_bwd_union_pairs(int64_t, int64_t, int64_t, int, int, int, int, int64_t, int64_t,
                               int64_t, int64_t, int, int64_t) {
    return SPARSE_MLA_BWD_ERR_ARGS;
}

}   // extern "C"
