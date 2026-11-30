// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// The register-pinned kernels of the sparse MLA backward, as a code object that sparse_mla_bwd.cu
// loads (hipModuleLoad): dq for every head count and dkv_partial for P / dS records of 96 / 128
// heads, for Q/K 576 and 512. Device code only: build_co.sh compiles it with the
// amdgpu-named-reg-pin-std LLVM and -D__HIPCC_RTC__, because that LLVM does not compile ROCm's full
// HIP headers.  The kernel names are the ones sparse_mla_bwd.cu looks up.
#include <hip/hip_runtime.h>

#include "sparse_mla_bwd_gfx950_dq.cuh"
#include "sparse_mla_bwd_gfx950_dkv_partial_h128.cuh"

#if !__has_attribute(amdgpu_pin_vgpr) || !__has_attribute(amdgpu_pin_agpr)
#error "build with the amdgpu-named-reg-pin-std LLVM, see build_co.sh"
#endif

using namespace opus_sparse_mla_bwd::gfx950;
using d576_t = sparse_mla_bwd_traits<576>;
using d512_t = sparse_mla_bwd_traits<512>;

// dq, one CTA of 64 heads per token: 49..64 heads (h64), and with a separate path for padding
// waves (16 heads all >= H) up to 48 heads (h64w)
extern "C" __global__
__launch_bounds__(256,
                  1) void opus_sparse_mla_bwd_dq_d576_h64_kernel(sparse_mla_bwd_dq_kargs kargs) {
    dq_body<d576_t, false>(kargs);
}
extern "C" __global__
__launch_bounds__(256,
                  1) void opus_sparse_mla_bwd_dq_d576_h64w_kernel(sparse_mla_bwd_dq_kargs kargs) {
    dq_padw_body<d576_t, false>(kargs);
}
// dq, 2 CTAs of 64 heads per token, XCD-paired (dq_cta<true>): 113..128 heads (h128), and with the
// padding-wave path 65..112 heads (h128w)
extern "C" __global__
__launch_bounds__(256,
                  1) void opus_sparse_mla_bwd_dq_d576_h128_kernel(sparse_mla_bwd_dq_kargs kargs) {
    dq_body<d576_t, true>(kargs);
}
extern "C" __global__
__launch_bounds__(256,
                  1) void opus_sparse_mla_bwd_dq_d576_h128w_kernel(sparse_mla_bwd_dq_kargs kargs) {
    dq_padw_body<d576_t, true>(kargs);
}
// dkv_partial for P / dS records of 128 / 96 heads (bf16 partial rows)
extern "C" __global__
__launch_bounds__(256, 1) void opus_sparse_mla_bwd_dkv_partial_d576_h128_kernel(
    sparse_mla_bwd_dkv_partial_kargs kargs) {
    dkv_partial_h128_body<d576_t, 128>(kargs);
}
extern "C" __global__
__launch_bounds__(256, 1) void opus_sparse_mla_bwd_dkv_partial_d576_h96_kernel(
    sparse_mla_bwd_dkv_partial_kargs kargs) {
    dkv_partial_h128_body<d576_t, 96>(kargs);
}

// The same for Q/K 512.
extern "C" __global__
__launch_bounds__(256,
                  1) void opus_sparse_mla_bwd_dq_d512_h64_kernel(sparse_mla_bwd_dq_kargs kargs) {
    dq_body<d512_t, false>(kargs);
}
extern "C" __global__
__launch_bounds__(256,
                  1) void opus_sparse_mla_bwd_dq_d512_h64w_kernel(sparse_mla_bwd_dq_kargs kargs) {
    dq_padw_body<d512_t, false>(kargs);
}
extern "C" __global__
__launch_bounds__(256,
                  1) void opus_sparse_mla_bwd_dq_d512_h128_kernel(sparse_mla_bwd_dq_kargs kargs) {
    dq_body<d512_t, true>(kargs);
}
extern "C" __global__
__launch_bounds__(256,
                  1) void opus_sparse_mla_bwd_dq_d512_h128w_kernel(sparse_mla_bwd_dq_kargs kargs) {
    dq_padw_body<d512_t, true>(kargs);
}
extern "C" __global__
__launch_bounds__(256, 1) void opus_sparse_mla_bwd_dkv_partial_d512_h128_kernel(
    sparse_mla_bwd_dkv_partial_kargs kargs) {
    dkv_partial_h128_body<d512_t, 128>(kargs);
}
extern "C" __global__
__launch_bounds__(256, 1) void opus_sparse_mla_bwd_dkv_partial_d512_h96_kernel(
    sparse_mla_bwd_dkv_partial_kargs kargs) {
    dkv_partial_h128_body<d512_t, 96>(kargs);
}
