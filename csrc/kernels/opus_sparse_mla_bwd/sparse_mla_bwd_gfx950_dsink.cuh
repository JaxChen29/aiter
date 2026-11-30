// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// dsink: the gradient of the attention sink, one deterministic launch per call.
#pragma once
#include "sparse_mla_bwd_gfx950_common.cuh"

namespace opus_sparse_mla_bwd::gfx950 {

// d_sink of the attention sink: d_sink[h] = -sum_t exp(sink[h] - lse[t, h]) * delta[t, h] over all
// T tokens of a call (delta [T, H] from dq; lse with element strides lse_st / lse_sh).  One launch
// with a fixed summation order, so the result is bitwise the same from run to run:
// - CTA c sums tokens [c tpc, (c + 1) tpc).  Thread (r, h) = (tid / H, tid % H) takes every R-th
//   token from r, with R = DSINK_THREADS / H: each step reads R whole rows of lse / delta, R H
//   consecutive floats.  The R row sums go to part[c][h] in r order (row stride HP4 = H rounded up
//   to 4; the pad heads are written as 0).
// - The CTA that finishes last sums part[0 .. ncta) the same way: thread (r, q) adds float4 q
//   (heads 4 q .. 4 q + 3) of every R2-th CTA row from r, then the R2 sums are added in r order.
// "Last" comes from a ticket (atomicInc wraps to 0 on the last CTA, so the ticket is ready for the
// next call).  The tickets are device globals (0 when the module loads); the host takes slot k %
// DSINK_SLOTS for its k-th launch, so launches in flight on different streams use different
// tickets.
constexpr int DSINK_THREADS = 256, DSINK_CTAS = 64, DSINK_SLOTS = 64;
__device__ unsigned dsink_ticket[DSINK_SLOTS];
__global__ __launch_bounds__(DSINK_THREADS) void dsink_kernel(const float* sink, const float* lse,
                                                              int lse_st, int lse_sh,
                                                              const float* delta, int T, int H,
                                                              int tpc, float* part, float* d_sink,
                                                              int slot) {
    __shared__ float sacc[DSINK_THREADS];
    __shared__ fp32x4_t sacc4[DSINK_THREADS];
    __shared__ int slast;
    const int tid = opus::thread_id_x(), ncta = gridDim.x, HP4 = (H + 3) & ~3;
    {
        const int R = DSINK_THREADS / H, r = tid / H, h = tid % H;
        const int t0 = opus::block_id_x() * tpc, t1 = min(T, t0 + tpc);
        float acc = 0.f;
        if (r < R) {
            const float s = sink[h];
#pragma unroll 4
            for (int t = t0 + r; t < t1; t += R)
                acc += expf(s - lse[(long)t * lse_st + (long)h * lse_sh]) * delta[(long)t * H + h];
        }
        sacc[tid] = acc;
        __syncthreads();
        if (tid < HP4) {
            float v = 0.f;
            if (tid < H)
                for (int k = 0; k < R; ++k) v += sacc[k * H + tid];
            part[(long)opus::block_id_x() * HP4 + tid] = v;
            __threadfence();   // release part (agent scope: other XCDs read it)
        }
    }
    __syncthreads();
    if (tid == 0) slast = atomicInc(&dsink_ticket[slot], ncta - 1) == (unsigned)(ncta - 1);
    __syncthreads();
    if (!slast) return;
    __threadfence();   // acquire the other CTAs' part rows
    const int NQ = HP4 / 4, R2 = DSINK_THREADS / NQ, r = tid / NQ, q = tid % NQ;
    fp32x4_t acc = {0.f, 0.f, 0.f, 0.f};
    if (r < R2) {
#pragma unroll 4
        for (int c = r; c < ncta; c += R2)
            acc += reinterpret_cast<const fp32x4_t*>(part + (long)c * HP4)[q];
    }
    sacc4[tid] = acc;
    __syncthreads();
    if (tid < NQ) {
        fp32x4_t v = {0.f, 0.f, 0.f, 0.f};
        for (int k = 0; k < R2; ++k) v += sacc4[k * NQ + tid];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (4 * tid + j < H) d_sink[4 * tid + j] = -v[j];
    }
}

}   // namespace opus_sparse_mla_bwd::gfx950
