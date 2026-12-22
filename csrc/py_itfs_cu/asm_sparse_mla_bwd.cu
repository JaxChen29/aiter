// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Sparse MLA backward (Q/K 576, V/O 512) on gfx1250: launches the code objects of
// hsa/gfx1250/sparse_mla_bwd/ (see its README). aiter/ops/sparse_mla_bwd_asm.py allocates every
// buffer, builds the row lists and picks the main kernel's build.
#include "aiter_hip_common.h"

#include "aiter_ctypes_error.h"
#include "aiter_tensor.h"
#include <string>

AITER_CTYPES_ERROR_DEF

namespace {

// One 16-byte slot per field, except n_rows and n_items, which share one.
struct __attribute__((packed)) OdoArgs
{
    void* ptr_o;
    p2 _p0;
    void* ptr_do;
    p2 _p1;
    void* ptr_delta;
    p2 _p2;
    unsigned int n_rows;
    p3 _p3;
};
static_assert(sizeof(OdoArgs) == 64, "ODO-512 kernarg layout");

struct __attribute__((packed)) MainArgs
{
    void* ptr_dq;
    p2 _p0;
    void* ptr_dkv;
    p2 _p1;
    void* ptr_q;
    p2 _p2;
    void* ptr_kv;
    p2 _p3;
    void* ptr_do;
    p2 _p4;
    void* ptr_lse;
    p2 _p5;
    void* ptr_delta;
    p2 _p6;
    void* ptr_rows;
    p2 _p7;
    void* ptr_lens;
    p2 _p8;
    unsigned int n_rows;  // list stride, in entries
    unsigned int n_items; // the grid width: items run in XCD-affine order
    p2 _p9;
    unsigned int num_kv;
    p3 _p10;
    float softmax_scale;
    unsigned int q_rows; // T * H, the row bound of the H = 12, 24 and 48 builds
    unsigned int n_wg;   // persistent builds: the workgroups launched
    p1 _p11;
    void* ptr_dkv_copy; // waves on XCCs 4-7, the second AID, add into this copy of dkv
    p2 _p12;
};
static_assert(sizeof(MainArgs) == 208, "main kernel kernarg layout");

// The builds of the 96-or-64 choice run only if the word at ptr_mode equals run_if.
struct __attribute__((packed)) GatedArgs
{
    MainArgs main;
    const void* ptr_mode;
    unsigned int run_if;
    p1 _p13;
};
static_assert(sizeof(GatedArgs) == 224, "gated main kernel kernarg layout");

constexpr int kBlock = 128; // 4 wave32

// sparse_mla_bwd/<name>.co holds the kernel _ZN5aiter<len><name>E.
void launch(const std::string& name,
            void* args,
            size_t size,
            int grid,
            hipStream_t stream,
            unsigned int flags = 0)
{
    static SynchronizedCache<std::string, AiterAsmKernel> kernels;
    AiterAsmKernel& kernel = kernels.get_or_create(name, [&]() {
        const std::string symbol = "_ZN5aiter" + std::to_string(name.size()) + name + "E";
        return AiterAsmKernel(symbol.c_str(), ("sparse_mla_bwd/" + name + ".co").c_str());
    });
    AiterAsmKernelArgs kargs{args, &size, grid, 1, 1, kBlock, 1, 1, stream};
    kargs.flags = flags;
    kernel.launch_kernel(kargs);
}

} // namespace

// delta[r] = sum over d < 512 of o[r, d] * do[r, d], r < T * H. With any_order the launch may
// start before the stream's previous one ends.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(sparse_mla_bwd_odo512_asm,
                                    (aiter_tensor_t * o,
                                     aiter_tensor_t* dO,
                                     aiter_tensor_t* delta,
                                     int any_order,
                                     hipStream_t stream),
                                    (o, dO, delta, any_order, stream))
{
    const unsigned int n_rows = o->numel() / 512;
    if(n_rows == 0)
        return;
    HipDeviceGuard device_guard{o->device_id};
    OdoArgs args{};
    args.ptr_o     = o->data_ptr();
    args.ptr_do    = dO->data_ptr();
    args.ptr_delta = delta->data_ptr();
    args.n_rows    = n_rows;
    launch("sparse_mla_bwd_odo512",
           &args,
           sizeof(args),
           (n_rows + kBlock - 1) / kBlock,
           stream,
           any_order ? hipExtAnyOrderLaunch : 0);
}

// dq and dkv of the items of rows / lens, one workgroup per item: dq is written, dkv and
// dkv_copy (zeroed or holding partial sums) are added into. A gated build (run_if >= 0) runs only
// if mode[0] == run_if. With any_order the launch may start before the stream's previous one ends.
// A persistent build (n_wg > 0) runs on min(items, n_wg) workgroups.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(sparse_mla_bwd_d576_asm,
                                    (aiter_tensor_t * dq,
                                     aiter_tensor_t* dkv,
                                     aiter_tensor_t* dkv_copy,
                                     aiter_tensor_t* q,
                                     aiter_tensor_t* kv,
                                     aiter_tensor_t* dO,
                                     aiter_tensor_t* lse,
                                     aiter_tensor_t* delta,
                                     aiter_tensor_t* rows,
                                     aiter_tensor_t* lens,
                                     float softmax_scale,
                                     const char* kernel,
                                     aiter_tensor_t* mode,
                                     int run_if,
                                     int any_order,
                                     int n_wg,
                                     hipStream_t stream),
                                    (dq,
                                     dkv,
                                     dkv_copy,
                                     q,
                                     kv,
                                     dO,
                                     lse,
                                     delta,
                                     rows,
                                     lens,
                                     softmax_scale,
                                     kernel,
                                     mode,
                                     run_if,
                                     any_order,
                                     n_wg,
                                     stream))
{
    const unsigned int n_items = rows->size(0);
    if(n_items == 0)
        return;
    HipDeviceGuard device_guard{q->device_id};
    GatedArgs gated{};
    MainArgs& args     = gated.main;
    args.ptr_dq        = dq->data_ptr();
    args.ptr_dkv       = dkv->data_ptr();
    args.ptr_q         = q->data_ptr();
    args.ptr_kv        = kv->data_ptr();
    args.ptr_do        = dO->data_ptr();
    args.ptr_lse       = lse->data_ptr();
    args.ptr_delta     = delta->data_ptr();
    args.ptr_rows      = rows->data_ptr();
    args.ptr_lens      = lens->data_ptr();
    args.n_rows        = rows->size(1);
    args.n_items       = n_items;
    args.num_kv        = kv->size(0);
    args.softmax_scale = softmax_scale;
    args.q_rows        = q->numel() / 576;
    args.n_wg          = n_wg;
    args.ptr_dkv_copy  = dkv_copy->data_ptr();
    gated.ptr_mode     = mode->data_ptr();
    gated.run_if       = run_if;
    launch(kernel,
           &gated,
           run_if < 0 ? sizeof(args) : sizeof(gated),
           n_wg > 0 ? std::min<unsigned int>(n_items, n_wg) : n_items,
           stream,
           any_order ? hipExtAnyOrderLaunch : 0);
}
