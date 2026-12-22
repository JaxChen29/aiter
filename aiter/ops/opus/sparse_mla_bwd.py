# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sparse MLA training backward with a wide Q/K and a narrow V: OPUS (gfx950 and gfx1250) and sp3
(gfx1250).

The op is the absorbed MLA of DeepSeek-V3.2 / V4, GLM-5.x and Kimi-K3.1 DSA. All heads share one KV
row per token: ``kv = [latent | rope]``. K is the full row. V is the latent only. For GLM-5.3 and
Kimi-K3.1, Q/K are 576 wide and V/O are 512 wide; DeepSeek-V4 has Q/K 512 (K = V).

    S      = q @ kv^T * scale                                 D_qk = 576 or 512
    P      = exp(S - lse)
    O      = P @ kv[:, :D_v]                                  D_v  = 512
    delta  = rowsum(O * dO)
    dP     = dO @ kv[:, :D_v]^T
    dS     = P * (dP - delta) * scale
    dQ     = dS @ kv                                          [T, H, D_qk]
    dKV    = scatter_add over top-k of sum_h(dS*Q + [P*dO | 0])     [num_kv, D_qk]
    d_sink = -sum_t exp(sink - lse) * delta                   [H]

The forward is ``sparse_mla_fwd(..., return_lse=True)`` on a bf16 pool of D_qk-wide rows. Its LSE
uses the natural log and includes the sink. This backward uses the same convention. It accepts the
bf16 pool shapes of the forward.

``sparse_mla_bwd`` runs one of two backends, picked per call as FMHA forward picks its OPUS kernels
(an environment check in an eligibility predicate, falling through to the other backend):

- sp3 (``aiter.ops.sparse_mla_bwd_asm``): gfx1250 B0 code objects built from sp3 sources
  (``hsa/gfx1250/sparse_mla_bwd``), Q/K 576 only. A main kernel writes dq and adds dKV by fp32
  atomics in one pass over each work item's KV rows; at H 64 / 32 / 16 / 12 a cost model of the
  call's top-k, run on the device, can pick two kernels on pairs of items instead (never with
  ``AITER_SPARSE_MLA_BWD_SPLIT=0``). The default on gfx1250 for every call that it takes
  (``_can_impl_sparse_mla_bwd_asm``).
- OPUS (below): gfx950, and gfx1250 for the calls that sp3 does not take, or for every call with
  ``AITER_ENABLE_SPARSE_MLA_BWD_OPUS=1``.

OPUS kernels (``csrc/kernels/opus_sparse_mla_bwd``), per chunk of tokens (``num_chunks``):

    dq           delta, then S / P / dP / dS and dQ per token; writes P and dS (bf16 records)
    csr          per KV row, the (token, slot) pairs that use it (transposition, or a radix sort)
    dkv_partial  per (token, slot): its dKV row (dS^T Q + P^T dO) to a workspace of partial rows,
                 grouped by KV row
    dkv_reduce   merge-path sums of each KV row's partial rows into dKV (fp32, or bf16 on the last
                 chunk)

With ``attn_sink``, dq also writes delta and one reduction kernel (dsink) after the last chunk sums
d_sink.

Up to 64 heads run one CTA per token; 65..128 heads run two 64-head CTAs per token on one XCD. dq
and, for 65..128 heads, dkv_partial are register-pinned kernels from the prebuilt code object
``hsa/gfx950/sparse_mla_bwd/opus_sparse_mla_bwd_gfx950_pin.co``
(csrc/kernels/opus_sparse_mla_bwd/build_co.sh), which the op requires; csr, dkv_reduce, dsink and
dkv_partial for up to 64 heads are in the JIT module. Both hold the kernels of Q/K 576 and 512. The results are
bitwise the same from run to run.

On gfx1250 every kernel is in its own JIT module (``sparse_mla_bwd_gfx1250.cu``, wave32 WMMA, no code
object), with the same pipeline and workspaces. The asm kernel 1 of ``hsa/gfx1250/sparse_mla_bwd``
runs in place of dq (``K1_ASM``) unless ``AITER_OPUS_ASM_K1=0``.
"""

import ctypes
import functools
import itertools
import os
import struct
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from ...jit.core import AITER_ASM_DIR, compile_ops
from ...jit.utils.asm_guard import is_gfx1250_asm_supported
from ...jit.utils.build_targets import base_gfx_arch
from ...jit.utils.chip_info import get_gfx
from .. import sparse_mla_bwd_asm as sp3

_NAME = "sparse_mla_bwd"
_MODULES = {
    "gfx950": "module_sparse_mla_bwd_opus",
    "gfx1250": "module_sparse_mla_bwd_opus_gfx1250",
}
_CO_FILE = "opus_sparse_mla_bwd_gfx950_pin.co"
D_V = 512
TOPK_ALIGN = 64  # the kernels walk the top-k slots in blocks of 64; the op pads with -1
TOPK_MAX = 2048
H_MAX = 128
CSR_KV_MAX = 81600  # the transposition CSR keeps a uint16 cursor per KV row in LDS
UNION_KV_MAX = 81600  # the union pre-pass keeps a byte per KV row in LDS
# union items or tokens: decided on the union lists of this many evenly spaced items
UNION_SAMPLE = 512
# ... and counts rows in parts of <= 255 tokens (8-bit counts): at most 255 * 256 tokens per chunk
CSR_TOKENS_MAX = 255 * 256
# num_chunks=None with the compiled dq: the fewest chunks of at most this many (token, slot) entries (tokens x
# top-k padded to TOPK_ALIGN), so that the workspace bound does not depend on the top-k: 4352 tokens at top-k
# 2048, 17408 at 512; at most CSR_TOKENS_MAX tokens (the transposition CSR)
CHUNK_ENTRIES_DEFAULT = 4352 * 2048
# ... with the asm kernel 1: the fewest chunks whose workspace (_ws_bytes) stays within this, the bound that 4 GiB
# of P / dS records a chunk set on the pair path before (kernel 1 addresses an item's records from a 64-bit base)
WORKSPACE_MAX = 52 * 2**30
# The partial-row buffer's rows past a chunk's tc x top-k: dkv_partial_v2's TDM trash rows (its masked slots,
# 64 sets of 32) and a slack row
PARTIAL_EXTRA_ROWS = 64 * 32 + 1
STRIDE_MAX = 2**31 - 1  # the kernels take strides as int32
KV_BYTES_MAX = 2**32  # the KV gather uses 32-bit buffer offsets
HEAD_SPAN_MAX = (
    2**30
)  # elements: a token's heads of q / o / do within 32-bit buffer offsets
# The asm kernel 1 (gfx1250, Q/K 576, bf16 partial rows; AITER_OPUS_ASM_K1) in place of dq: H ->
# (code object in hsa/gfx1250/sparse_mla_bwd/, tokens per item). Its items are union items of g
# tokens (tokens at g = 1) on lists in the pre-pass format: 64 rows (60 at H = 12), whose P / dS
# records it writes in its C layout (64 record heads), or 96 rows (the M96 kernel 1: two lists of
# 48 rows, records a list); dkv_partial_rf reads them.
K1_ASM = {
    64: ("opus_k1_single", 1),
    32: ("opus_k1_g2", 2),
    16: ("opus_k1_g4", 4),
    8: ("opus_k1_g8", 8),
    12: ("opus_k1_h12", 5),
    96: ("opus_k1_m96", 1),
    48: ("opus_k1_m96_g2", 2),
    24: ("opus_k1_m96_g4", 4),
}
# kernel arguments (16-byte slots): dq, P, q, kv, do, lse, delta, rows, lens; n_rows, n_items;
# num_kv; softmax_scale, q_rows, n_wg; dS records. M96: softmax_scale, the lists' record stride
# (in q_rows), the items' tile meta; dS records; n_wg
_K1_ARGS = "<" + "Q8x" * 9 + "II8xI12xfII4xQ8x"
_K1_ARGS_M96 = "<" + "Q8x" * 9 + "II8xI12xfIQQ8xI12x"
_ODO = "sparse_mla_bwd_odo512"  # delta = rowsum(o * do): o, do, delta, rows
_ODO_ARGS = "<Q8xQ8xQ8xI12x"


# == JIT stubs: signatures must match SPARSE_MLA_BWD_PYBIND (csrc/include/rocm_ops.hpp) exactly ==================
# Device addresses and the stream go as ints, strides in elements; qk_dim picks the Q/K width (576 or
# 512) at run time.
def _make_ops(module):
    def op(fc_name):
        return compile_ops(module, fc_name=fc_name)

    @op("sparse_mla_bwd_load_co")
    def load_co(path: str) -> int: ...

    @op("sparse_mla_bwd_co_loaded")
    def co_loaded() -> int: ...

    @op("sparse_mla_bwd_record_heads")
    def record_heads(num_heads: int) -> int: ...

    @op("sparse_mla_bwd_dq")
    def dq(
        q: int,
        kv: int,
        dout: int,
        o: int,
        lse: int,
        indices: int,
        dq: int,
        p: int,
        ds: int,
        delta: int,
        num_tokens: int,
        num_heads: int,
        topk: int,
        num_kv: int,
        qk_dim: int,
        softmax_scale: float,
        q_token_stride: int,
        q_head_stride: int,
        do_token_stride: int,
        do_head_stride: int,
        o_token_stride: int,
        o_head_stride: int,
        lse_token_stride: int,
        lse_head_stride: int,
        stream: int,
    ) -> int: ...

    @op("sparse_mla_bwd_union")
    def union(
        indices: int,
        num_items: int,
        g: int,
        topk: int,
        num_tokens: int,
        num_kv: int,
        lp: int,
        uidx: int,
        umask: int,
        ulen: int,
        half: int,
        bnd: int,
        stream: int,
    ) -> int: ...

    @op("sparse_mla_bwd_dq_union")
    def dq_union(
        q: int,
        kv: int,
        dout: int,
        o: int,
        lse: int,
        indices: int,
        dq: int,
        p: int,
        ds: int,
        delta: int,
        num_tokens: int,
        num_heads: int,
        topk: int,
        num_kv: int,
        qk_dim: int,
        softmax_scale: float,
        q_token_stride: int,
        q_head_stride: int,
        do_token_stride: int,
        do_head_stride: int,
        o_token_stride: int,
        o_head_stride: int,
        lse_token_stride: int,
        lse_head_stride: int,
        umask: int,
        ulen: int,
        tok_heads: int,
        stream: int,
    ) -> int: ...

    @op("sparse_mla_bwd_csr_ws_bytes")
    def csr_ws_bytes(num_kv: int) -> int: ...

    @op("sparse_mla_bwd_csr_temp_bytes")
    def csr_temp_bytes(n: int, num_kv: int) -> int: ...

    @op("sparse_mla_bwd_csr_transpose")
    def csr_transpose(
        indices: int,
        num_tokens: int,
        topk: int,
        num_kv: int,
        dest: int,
        row_ptr: int,
        ws: int,
        stream: int,
    ) -> int: ...

    @op("sparse_mla_bwd_csr_sort")
    def csr_sort(
        indices: int,
        n: int,
        num_kv: int,
        keys: int,
        inv: int,
        row_ptr: int,
        temp: int,
        temp_bytes: int,
        dest: int,
        stream: int,
    ) -> int: ...

    @op("sparse_mla_bwd_dkv_partial")
    def dkv_partial(
        q: int,
        dout: int,
        p: int,
        ds: int,
        dest: int,
        partial: int,
        trash: int,
        num_tokens: int,
        num_heads: int,
        topk: int,
        qk_dim: int,
        partial_f32: int,
        q_token_stride: int,
        q_head_stride: int,
        do_token_stride: int,
        do_head_stride: int,
        stream: int,
    ) -> int: ...

    @op("sparse_mla_bwd_dkv_partial_seg")
    def dkv_partial_seg(
        q: int,
        dout: int,
        p: int,
        ds: int,
        dest: int,
        partial: int,
        trash: int,
        num_tokens: int,
        num_heads: int,
        topk: int,
        qk_dim: int,
        partial_f32: int,
        q_token_stride: int,
        q_head_stride: int,
        do_token_stride: int,
        do_head_stride: int,
        seg: int,
        stream: int,
    ) -> int: ...

    @op("sparse_mla_bwd_dkv_partial_rf")
    def dkv_partial_rf(
        q: int,
        dout: int,
        p: int,
        ds: int,
        dest: int,
        partial: int,
        trash: int,
        num_tokens: int,
        num_heads: int,
        topk: int,
        q_token_stride: int,
        q_head_stride: int,
        do_token_stride: int,
        do_head_stride: int,
        seg: int,
        list_heads: int,
        stream: int,
    ) -> int: ...

    @op("sparse_mla_bwd_asm_launch")
    def asm_launch(
        co: str, symbol: str, kernarg: int, kernarg_bytes: int, grid: int, stream: int
    ) -> int: ...

    @op("sparse_mla_bwd_k1_lists")
    def k1_lists(
        idx: int,
        umask: int,
        n: int,
        width: int,
        ld: int,
        num_kv: int,
        rows: int,
        out: int,
        lens: int,
        meta: int,
        vmeta: int,
        bnd: int,
        stream: int,
    ) -> int: ...

    @op("sparse_mla_bwd_dkv_partial_v2")
    def dkv_partial_v2(
        q: int,
        dout: int,
        p: int,
        ds: int,
        dest: int,
        partial: int,
        trash: int,
        num_tokens: int,
        topk: int,
        seg: int,
        meta: int,
        topk_tok: int,
        q_rows: int,
        b_row: int,
        mode: int,
        rows: int,
        stream: int,
    ) -> int: ...

    @op("sparse_mla_bwd_pair_prepass")
    def pair_prepass(
        topk: int,
        num_tokens: int,
        topk_k: int,
        topk_stride: int,
        num_kv: int,
        item_tokens: int,
        rows1: int,
        lens1: int,
        uni: int,
        meta: int,
        list_stride: int,
        union_stride: int,
        stream: int,
    ) -> int: ...

    @op("sparse_mla_bwd_union_pairs")
    def union_pairs(
        uidx: int,
        umask: int,
        ulen: int,
        n_items: int,
        lp: int,
        ld: int,
        num_kv: int,
        rows1: int,
        lens1: int,
        uni: int,
        meta: int,
        union_stride: int,
        stream: int,
    ) -> int: ...

    @op("sparse_mla_bwd_dkv_reduce_ws_rows")
    def dkv_reduce_ws_rows(n_entries: int, num_kv: int, qk_dim: int) -> int: ...

    @op("sparse_mla_bwd_dkv_reduce")
    def dkv_reduce(
        partial: int,
        row_ptr: int,
        dkv: int,
        dkv_bf16: int,
        num_kv: int,
        qk_dim: int,
        accumulate: int,
        partial_f32: int,
        ws: int,
        n_entries: int,
        dkv_stride: int,
        stream: int,
    ) -> int: ...

    @op("sparse_mla_bwd_dsink_ws_bytes")
    def dsink_ws_bytes(num_heads: int) -> int: ...

    @op("sparse_mla_bwd_dsink")
    def dsink(
        sink: int,
        lse: int,
        delta: int,
        num_tokens: int,
        num_heads: int,
        d_sink: int,
        ws: int,
        lse_token_stride: int,
        lse_head_stride: int,
        stream: int,
    ) -> int: ...

    fns = {
        "load_co": load_co,
        "co_loaded": co_loaded,
        "record_heads": record_heads,
        "dq": dq,
        "union": union,
        "dq_union": dq_union,
        "dkv_partial_seg": dkv_partial_seg,
        "dkv_partial_rf": dkv_partial_rf,
        "asm_launch": asm_launch,
        "k1_lists": k1_lists,
        "dkv_partial_v2": dkv_partial_v2,
        "pair_prepass": pair_prepass,
        "union_pairs": union_pairs,
        "csr_ws_bytes": csr_ws_bytes,
        "csr_temp_bytes": csr_temp_bytes,
        "csr_transpose": csr_transpose,
        "csr_sort": csr_sort,
        "dkv_partial": dkv_partial,
        "dkv_reduce_ws_rows": dkv_reduce_ws_rows,
        "dkv_reduce": dkv_reduce,
        "dsink_ws_bytes": dsink_ws_bytes,
        "dsink": dsink,
    }
    # the eager body: the launches take ints only, so skip the torch custom-op dispatch of each call;
    # the size queries are pure, so each runs once a size
    sizes = (
        "record_heads",
        "csr_ws_bytes",
        "csr_temp_bytes",
        "dkv_reduce_ws_rows",
        "dsink_ws_bytes",
    )
    ops = {k: getattr(f, "_eager_body", f) for k, f in fns.items()}
    ops.update({k: functools.lru_cache(maxsize=1024)(ops[k]) for k in sizes})
    return SimpleNamespace(**ops)


_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None) or (
    lambda device: torch.cuda.current_stream(device).cuda_stream
)


@functools.cache
def _side_stream(device):
    """The second stream of _run (the dkv stages), one per device."""
    return torch.cuda.Stream(device)


@functools.cache
def _ops():
    """The module of the GPU; on gfx950 with its code object (the register-pinned dq /
    dkv_partial) loaded once."""
    arch = base_gfx_arch(get_gfx())
    ops = _make_ops(_MODULES[arch])
    if arch == "gfx1250":
        return ops
    path = os.path.join(AITER_ASM_DIR, get_gfx(), "sparse_mla_bwd", _CO_FILE)
    if not os.path.exists(path):
        raise RuntimeError(f"{_NAME}: the code object {path} is missing")
    rc = ops.load_co(path)
    if rc != 0 or not ops.co_loaded():
        raise RuntimeError(f"{_NAME}: loading the code object {path} failed ({rc})")
    return ops


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{_NAME}: {what} failed ({rc})")


@functools.cache
def _n_wg(device):
    """The persistent asm kernel 1's workgroups: one a CU, a multiple of the 8 XCDs."""
    return torch.cuda.get_device_properties(device).multi_processor_count // 8 * 8


@functools.cache
def _co_path(co):
    return os.path.join(AITER_ASM_DIR, "gfx1250", "sparse_mla_bwd", co + ".co")


def _asm_launch(ops, co, symbol, fmt, args, grid, stream):
    """Kernel ``symbol`` of hsa/gfx1250/sparse_mla_bwd/<co>.co on grid workgroups of 128
    threads, its kernel arguments ``struct.pack(fmt, *args)``."""
    kernarg = struct.pack(fmt, *args)
    buf = ctypes.create_string_buffer(kernarg, len(kernarg))
    return ops.asm_launch(
        _co_path(co), symbol, ctypes.addressof(buf), len(kernarg), grid, stream
    )


def _check_inputs(
    q,
    kv,
    o,
    do,
    lse,
    topk_indices,
    kv_lora_rank,
    qk_rope_head_dim,
    attn_sink,
    dkv_out,
    dkv_full_fp32=False,
    num_chunks=None,
):
    """Check one call against the contract of ``sparse_mla_bwd``.

    Returns ``(T, H, D_qk, D_v, TOPK, num_kv)``.
    """
    if kv_lora_rank <= 0 or qk_rope_head_dim < 0:
        raise ValueError(
            f"{_NAME}: need kv_lora_rank > 0 and qk_rope_head_dim >= 0, got "
            f"{kv_lora_rank} / {qk_rope_head_dim}"
        )
    d_qk = kv_lora_rank + qk_rope_head_dim
    d_v = kv_lora_rank
    if kv_lora_rank != D_V or qk_rope_head_dim not in (0, 64):
        raise ValueError(
            f"{_NAME}: the kernels support kv_lora_rank 512 with qk_rope_head_dim 64 (Q/K 576) or 0 "
            f"(Q/K 512), got {kv_lora_rank} / {qk_rope_head_dim}"
        )
    if dkv_full_fp32 and dkv_out is None:
        raise ValueError(f"{_NAME}: dkv_full_fp32=True needs dkv_out (float32)")
    if num_chunks is not None and (
        isinstance(num_chunks, bool)
        or not isinstance(num_chunks, int)
        or num_chunks < 1
    ):
        raise ValueError(
            f"{_NAME}: num_chunks must be None or an int >= 1, got {num_chunks!r}"
        )

    tensors = [
        ("q", q),
        ("kv", kv),
        ("o", o),
        ("do", do),
        ("lse", lse),
        ("topk_indices", topk_indices),
    ]
    if attn_sink is not None:
        tensors.append(("attn_sink", attn_sink))
    if dkv_out is not None:
        tensors.append(("dkv_out", dkv_out))
    for name, t in tensors:
        if not t.is_cuda:
            raise ValueError(f"{_NAME}: {name} must be on the GPU, got {t.device}")

    for name, t in (("q", q), ("kv", kv), ("o", o), ("do", do)):
        if t.dtype != torch.bfloat16:
            raise ValueError(f"{_NAME}: {name} must be bf16, got {t.dtype}")
    if lse.dtype != torch.float32:
        raise ValueError(f"{_NAME}: lse must be float32, got {lse.dtype}")
    if topk_indices.dtype != torch.int32:
        raise ValueError(
            f"{_NAME}: topk_indices must be int32, got {topk_indices.dtype}"
        )

    if q.ndim != 3:
        raise ValueError(f"{_NAME}: q must be [T, H, D_qk], got {tuple(q.shape)}")
    T, H, _ = q.shape
    if H > H_MAX:
        raise ValueError(
            f"{_NAME}: the kernels support up to {H_MAX} heads per call, got {H}"
        )
    if q.shape[2] != d_qk:
        raise ValueError(
            f"{_NAME}: q width {q.shape[2]} != kv_lora_rank + qk_rope_head_dim = {d_qk}"
        )
    # The bf16 pool shapes of sparse_mla_fwd. Each one is a flat [num_kv, D_qk] pool.
    kv_shape_ok = kv.shape[-1:] == (d_qk,) and (
        kv.ndim in (2, 3) or (kv.ndim == 4 and kv.shape[1:3] == (1, 1))
    )
    if not kv_shape_ok:
        raise ValueError(
            f"{_NAME}: kv must be [num_kv, {d_qk}], [nb, block, {d_qk}] or "
            f"[num_kv, 1, 1, {d_qk}], got {tuple(kv.shape)}"
        )
    num_kv = kv.numel() // d_qk
    # The KV gather uses 32-bit buffer offsets: the bf16 rows must stay under 4 GiB.
    kv_max = (KV_BYTES_MAX - 1) // (2 * d_qk)
    if not 0 < num_kv <= kv_max:
        raise ValueError(
            f"{_NAME}: need 0 < num_kv <= {kv_max} for D_qk {d_qk} (the KV rows under 4 GiB), "
            f"got {num_kv}"
        )
    for name, t in (("o", o), ("do", do)):
        if tuple(t.shape) != (T, H, d_v):
            raise ValueError(
                f"{_NAME}: {name} must be [{T}, {H}, {d_v}] (V is the latent only), got "
                f"{tuple(t.shape)}"
            )
    if tuple(lse.shape) != (T, H):
        raise ValueError(f"{_NAME}: lse must be [{T}, {H}], got {tuple(lse.shape)}")
    # The grid size comes from q. A shorter index tensor would be read past its end.
    if topk_indices.ndim != 2 or topk_indices.shape[0] != T:
        raise ValueError(
            f"{_NAME}: topk_indices must be [T={T}, TOPK], got {tuple(topk_indices.shape)}"
        )
    TOPK = topk_indices.shape[1]
    if not 0 < TOPK <= TOPK_MAX:
        raise ValueError(f"{_NAME}: need 0 < TOPK <= {TOPK_MAX}, got {TOPK}")

    if attn_sink is not None and (
        tuple(attn_sink.shape) != (H,) or attn_sink.dtype != torch.float32
    ):
        raise ValueError(
            f"{_NAME}: attn_sink must be [{H}] float32, got {tuple(attn_sink.shape)} "
            f"{attn_sink.dtype}"
        )
    if dkv_out is not None and (
        dkv_out.shape != kv.shape or dkv_out.dtype != torch.float32
    ):
        raise ValueError(
            f"{_NAME}: dkv_out must be a float32 tensor with the shape of kv "
            f"{tuple(kv.shape)}, got {tuple(dkv_out.shape)} {dkv_out.dtype}"
        )

    # Strided views are taken (see _layouts), except a strided last dimension; lse takes any
    # strides.
    for name, t in tensors:
        if name != "lse" and t.shape[-1] > 1 and t.stride(-1) != 1:
            raise ValueError(
                f"{_NAME}: the last dimension of {name} must be contiguous (stride 1), got shape "
                f"{tuple(t.shape)} strides {t.stride()}"
            )
    if dkv_out is not None and _dkv_rows(dkv_out, num_kv, d_qk) is None:
        raise ValueError(
            f"{_NAME}: dkv_out must be viewable as [num_kv, {d_qk}] rows that do not overlap, "
            f"got shape {tuple(dkv_out.shape)} strides {dkv_out.stride()}"
        )
    return T, H, d_qk, d_v, TOPK, num_kv


def _dkv_rows(dkv_out, num_kv, d_qk):
    """dkv_out as [num_kv, D_qk] rows with one row stride (written in place), or None."""
    try:
        rows = dkv_out.view(num_kv, d_qk)
    except RuntimeError:
        return None
    if num_kv > 1 and not d_qk <= rows.stride(0) <= STRIDE_MAX:
        return None
    return rows


def _strides(t):
    """Element strides, 0 for dimensions of size 1."""
    return tuple(0 if n == 1 else st for n, st in zip(t.shape, t.stride()))


def _layouts(q, kv, o, do, lse, topk_indices, dkv_out, num_kv, d_qk):
    """The tensors as the kernels read them.

    q / o / do / lse stay strided views: the kernels take their token and head strides. A copy is
    made only when a stride exceeds int32 or a token's heads of q / o / do span more than
    HEAD_SPAN_MAX elements (for example a head-major [H, T, D] layout). kv is copied when it is not
    contiguous, topk_indices too, or padded with -1 to a multiple of TOPK_ALIGN slots (the kernels
    skip trailing masked blocks). dkv_out: _dkv_rows. attn_sink has a unit stride
    (_check_inputs).
    """

    def head_rows(t):
        st, sh, _ = _strides(t)
        span = (t.shape[1] - 1) * sh + t.shape[2]
        return t.contiguous() if st > STRIDE_MAX or span > HEAD_SPAN_MAX else t

    q, o, do = head_rows(q), head_rows(o), head_rows(do)
    if max(_strides(lse)) > STRIDE_MAX:
        lse = lse.contiguous()
    kv2 = kv.reshape(num_kv, d_qk).contiguous()
    topk = topk_indices.shape[1]
    if topk % TOPK_ALIGN:
        idx = F.pad(topk_indices, (0, TOPK_ALIGN - topk % TOPK_ALIGN), value=-1)
    else:
        idx = topk_indices.contiguous()
    dkv_out2 = None if dkv_out is None else _dkv_rows(dkv_out, num_kv, d_qk)
    return q, kv2, o, do, lse, idx, dkv_out2


def _chunk_bounds(T, topk, num_chunks, seg=1):
    """Token boundaries of the passes: ``num_chunks`` chunks (at most T) whose sizes differ by at
    most one; with None the fewest chunks of at most CHUNK_ENTRIES_DEFAULT (token, slot) entries
    and CSR_TOKENS_MAX CSR tokens (seg per token). topk: the padded top-k (a multiple of
    TOPK_ALIGN)."""
    if num_chunks is None:
        n = -(-T // min(CHUNK_ENTRIES_DEFAULT // topk, CSR_TOKENS_MAX // seg))
    else:
        n = min(num_chunks, T)
    return [T * i // n for i in range(n + 1)]


def _aligned(bounds, grid, cap):
    """Chunk bounds (0 .. T) moved to multiples of grid, the asm kernel 1's persistent workgroups,
    which take a chunk's items round-robin, so that every chunk but the last ends with all of them
    busy; only when each chunk keeps at least grid items and none gets more than cap (else the
    bounds as they are)."""
    T, n = bounds[-1], len(bounds) - 1
    if grid < 2 or n < 2 or T < n * grid:
        return bounds
    a = [grid * ((2 * T * i + n * grid) // (2 * n * grid)) for i in range(n)] + [T]
    return a if max(y - x for x, y in itertools.pairwise(a)) <= cap else bounds


def _fewest(k, last, bounds, fits):
    """bounds(k) of the fewest chunks, k at least (last at most), whose largest fits(size, k)."""
    while True:
        b = bounds(k)
        if k >= last or fits(max(y - x for x, y in itertools.pairwise(b)), k):
            return b
        k += 1


def _ws_bytes(ops, num_kv, tc, topk, rec, chunks):
    """The bytes of _alloc's buffers that grow with the chunks on the asm kernel 1's paths (Q/K
    576, bf16 partial rows): the P / dS records ``rec`` (two chunks' with more than one), the
    partial rows (and PARTIAL_EXTRA_ROWS past them), CSR and reduce buffers of chunks of at most
    tc CSR tokens of topk entries, and
    the fp32 dKV sum of more than one chunk."""
    n, d = tc * topk, 576
    if num_kv <= CSR_KV_MAX and tc <= CSR_TOKENS_MAX:
        csr = ops.csr_ws_bytes(num_kv)
    else:
        csr = 8 * n + ops.csr_temp_bytes(n, num_kv)
    records = 4 * min(chunks, 2) * rec[0] * rec[1] * rec[2]
    acc = 4 * d * num_kv if chunks > 1 else 0
    reduce = 4 * d * ops.dkv_reduce_ws_rows(n, num_kv, d)
    return records + (2 * d + 4) * n + 2 * d * PARTIAL_EXTRA_ROWS + reduce + csr + acc


@functools.lru_cache(maxsize=64)
def _ws(num_kv):
    """_ws_bytes at num_kv rows, one function a pool (a key of the cached planners)."""
    return functools.partial(_ws_bytes, _ops(), num_kv)


def _alloc(
    ops,
    T,
    H,
    d_qk,
    topk,
    num_kv,
    tc,
    passes,
    device,
    dkv_out,
    fp32_partial,
    sink,
    rec=None,
):
    """The per-call workspace: P / dS records (two chunks' with more than one: dq of a chunk writes
    while dkv_partial of the one before reads; a chunk's are ``rec``, by default [tc,
    record_heads(H), topk]), partial rows, csr and dkv_reduce buffers of one chunk of at most
    ``tc`` tokens (CSR tokens of ``topk`` entries; ``passes`` chunks in all). Returns dq's
    buffers and a function that adds the dkv stages' to them, which _run calls once the first dq
    is queued, so that its launch doesn't wait for them."""
    rec = rec or (tc, ops.record_heads(H), topk)
    nrec = min(passes, 2)
    buf = {
        "dq": torch.empty((T, H, d_qk), dtype=torch.bfloat16, device=device),
        "p": torch.empty((nrec, *rec), dtype=torch.bfloat16, device=device),
        "ds": torch.empty((nrec, *rec), dtype=torch.bfloat16, device=device),
        "delta": (
            torch.empty((T, H), dtype=torch.float32, device=device) if sink else None
        ),
        "dsink_ws": (
            torch.empty(ops.dsink_ws_bytes(H), dtype=torch.uint8, device=device)
            if sink
            else None
        ),
    }

    def dkv():
        buf["partial"] = torch.empty(
            (tc * topk + PARTIAL_EXTRA_ROWS, d_qk),
            dtype=torch.float32 if fp32_partial else torch.bfloat16,
            device=device,
        )
        buf["trash"] = torch.empty((64 * 32, 576), dtype=torch.float32, device=device)
        buf["dkv_acc"] = (
            torch.empty((num_kv, d_qk), dtype=torch.float32, device=device)
            if dkv_out is None and passes > 1
            else None
        )
        buf["csr_dest"] = torch.empty(tc * topk, dtype=torch.int32, device=device)
        buf["csr_row_ptr"] = torch.empty(num_kv + 1, dtype=torch.int32, device=device)
        buf["reduce_ws"] = torch.empty(
            (ops.dkv_reduce_ws_rows(tc * topk, num_kv, d_qk), d_qk),
            dtype=torch.float32,
            device=device,
        )
        if num_kv <= CSR_KV_MAX and tc <= CSR_TOKENS_MAX:
            buf["csr_ws"] = torch.empty(
                ops.csr_ws_bytes(num_kv), dtype=torch.uint8, device=device
            )
        else:
            n = tc * topk
            buf["csr_keys"] = torch.empty(n, dtype=torch.int32, device=device)
            buf["csr_inv"] = torch.empty(n, dtype=torch.int32, device=device)
            buf["csr_temp"] = torch.empty(
                ops.csr_temp_bytes(n, num_kv), dtype=torch.uint8, device=device
            )

    return buf, dkv


def _union_plan(H, topk, num_kv, g=None):
    """Union items (gfx1250): g consecutive tokens run as one item of g H rows over the union of
    their top-k lists, so that an entry shared by neighbouring tokens gets one partial row: g =
    64 // H up to 32 heads (one dq CTA), 96 // H up to 48 (two; at 128 rows dkv_partial costs
    more than the dropped rows save), none above. The CSR and dkv_partial take an item's list as
    seg tokens of at most seg_len <= TOPK_MAX entries. Returns (g, seg, seg_len), or None to run
    tokens. ``g``: that many tokens an item instead."""
    g = g or (64 // H if H <= 32 else 96 // H)
    if base_gfx_arch(get_gfx()) != "gfx1250" or g < 2 or num_kv > UNION_KV_MAX:
        return None
    # a list holds at most g * topk entries (repeats included)
    seg_len = min(g * topk, TOPK_MAX)
    return g, -(-g * topk // seg_len), seg_len


def _items(t, g, fill=0, pad=True):
    """t [T, ...] as items of g tokens [n, g t.shape[1], ...] (contiguous): n = ceil(T / g), the
    tokens past T fill (a copy of t); pad=False: the first T // g items, a view whose storage
    holds the short last item's tokens too (kernels read them up to a row bound)."""
    if t.shape[0] % g and pad:
        t = F.pad(t, (0, 0) * (t.ndim - 1) + (0, g - t.shape[0] % g), value=fill)
    t = t.contiguous()
    n = t.shape[0] // g
    return t[: n * g].view(n, g * t.shape[1], *t.shape[2:])


def _union_items(
    ops,
    q,
    o,
    do,
    lse,
    idx,
    num_kv,
    g,
    seg,
    seg_len,
    timers,
    force=False,
    delta=None,
    bnd=None,
):
    """q / o / do / lse as items [n, g H, ...] (_items: the tokens past T zero, lse +inf so that
    their P is 0) and the items' union lists (sparse_mla_bwd_union) cut to the longest one (a
    second host sync): the fewest seg segments of at most seg_len entries that hold it, each of
    whole TOPK_ALIGN blocks; with ``force`` as views of the union kernel's [n, seg * seg_len]
    output (the arguments' seg), which _k1_inputs' list builders read in place.
    Returns them and (umask, ulen, H, seg) for _run, or None when the lists of UNION_SAMPLE evenly
    spaced items (one host sync; all items' lists follow it) are less than a third shorter than
    their tokens' top-k lists: the g H rows of an item then cost dq more than the dropped partial
    rows save; ``force``: union items always (the asm kernel 1), with no sample, and a short last
    item unpadded (_items' pad=False: the caller pads it unless its kernels bound rows).
    ``delta`` [n, g H] (the asm kernel 1's): rowsum(o * do) by ODO-512, queued after the longest
    list's copy to pinned memory and before the host waits for it, so that it runs while the host
    waits and plans; the rows past the tokens' (a short last item's) 0, as ODO gives on 0 rows.
    ``bnd`` [n, 2]: the lists in the group layout of the M96 kernel 1's two lists, tokens [0, g / 2)
    and [g / 2, g), and bnd (list b's first entry, list a's end; sparse_mla_bwd_union).
    """
    T, H, _ = q.shape
    n = -(-T // g)
    lp = seg * seg_len
    uidx = torch.empty((n, lp), dtype=torch.int32, device=q.device)
    umask = torch.empty((n, lp), dtype=torch.uint8, device=q.device)
    ulen = torch.empty(n, dtype=torch.int32, device=q.device)
    topk, stream = idx.shape[1], _raw_stream(q.get_device())

    def union(ix, m, tokens, h=0):  # the lists of the m items of ix [tokens, topk]
        args = (ix.data_ptr(), m, g, topk, tokens, num_kv, lp)
        args += (uidx.data_ptr(), umask.data_ptr(), ulen.data_ptr(), h)
        args += (bnd.data_ptr() if h else 0, stream)
        _check(ops.union(*args), "union")

    e = (
        [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        if timers is not None
        else None
    )
    if e:
        e[0].record()
    use = force
    if not force:
        smp = _items(idx, g, -1)[:: max(n // UNION_SAMPLE, 1)].contiguous()
        m = smp.shape[0]
        union(smp, m, m * g)
        use = 3 * int(ulen[:m].sum()) <= 2 * m * g * topk
    if use:
        if force or m < n:
            union(idx, n, T, 0 if bnd is None else g // 2)
        top = torch.empty((), dtype=torch.int32, device="cpu", pin_memory=True)
        top.copy_(ulen.max(), non_blocking=True)
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(q.device))
        fills = ((q, 0), (o, 0), (do, 0), (lse, float("inf")))
        run = [_items(t, g, f, not force) for t, f in fills]
        if delta is not None:
            _odo(ops, run[1], run[2], delta, T * H)
            if T % g:
                delta.view(-1)[T * H :].zero_()
        ready.synchronize()
        longest = int(top)
        seg = max(1, -(-longest // seg_len))
        w = seg * max(TOPK_ALIGN, -(-longest // (TOPK_ALIGN * seg)) * TOPK_ALIGN)
        uidx, umask = uidx[:, :w], umask[:, :w]
        if not force:  # dq_union and the CSR read them at width w
            uidx, umask = uidx.contiguous(), umask.contiguous()
    if e:
        e[1].record()
        timers.setdefault("union", []).append(tuple(e))
    if not use:
        return None
    return *run, uidx, (umask, ulen, H, seg)


@functools.lru_cache(maxsize=256)
def _pairs(n, L, num_chunks, grid=1, ws=None):
    """The asm kernel 1's n lists of at most L entries as pairs 2p, 2p + 1, whose unions in the
    group layout (U entries a pair, seg CSR segments of at most TOPK_MAX) the CSR and
    dkv_partial_v2 take; num_chunks None: the fewest chunks within CSR_TOKENS_MAX CSR tokens and
    4 GiB of q rows (kernel 1's 32-bit offsets) whose workspace ws(CSR tokens, their entries,
    records, chunks) stays within WORKSPACE_MAX (no bound without ws), their bounds _aligned to
    grid lists. Returns (U, seg, bounds), the bounds in lists of chunks of whole pairs, or None:
    an odd n, or a chunk's q rows of 4 GiB or more."""
    if n % 2:
        return None
    seg = -(-2 * L // TOPK_MAX)
    U = -(-2 * L // (64 * seg)) * 64 * seg
    most = (2**32 - 1) // (64 * 1152)  # lists of 64 q rows
    cap = min(2 * (CSR_TOKENS_MAX // seg), most)

    def bounds(k):
        return _aligned([2 * b for b in _chunk_bounds(n // 2, U, k, seg)], grid, cap)

    def fits(t, k):  # t lists: their records and the U entries of t / 2 pairs
        w = ws(t // 2 * seg, U // seg, (t, L + 64, 64), k) if ws else 0
        return t <= cap and w <= WORKSPACE_MAX

    if num_chunks:
        b = bounds(num_chunks)
    else:
        b = _fewest(-(-n // cap), n // 2, bounds, fits)
    if max(y - x for x, y in itertools.pairwise(b)) > most:
        return None
    return U, seg, tuple(b)


@functools.lru_cache(maxsize=256)
def _pair_plan(T, H, topk, num_kv, num_chunks, grid=1, ws=None):
    """H 64 / 32: kernel 1's lists of g = 64 / H tokens as pairs (_pairs) from the tokens' top-k
    (pair_prepass, L = g topk). Returns ((g, L, U), seg, bounds), or None: other H, tokens that
    don't make whole pairs, or num_kv past the pre-pass's 2^24 rows."""
    g = {64: 1, 32: 2}.get(H)
    if not g or T % (2 * g) or num_kv > 1 << 24:
        return None
    # topk: a multiple of TOPK_ALIGN
    pairs = _pairs(T // g, g * topk, num_chunks, grid, ws)
    return pairs and ((g, g * topk, pairs[0]), *pairs[1:])


@functools.lru_cache(maxsize=256)
def _item_bounds(T, H, topk, seg, num_chunks, k1, grid, hr, ws):
    """Chunk bounds of the run's T tokens or items (H q rows each, their CSR seg tokens of topk
    entries): num_chunks chunks; with the asm kernel 1 (k1) _aligned to its grid, by default the
    fewest within its 32-bit q row offsets, the CSR tokens and WORKSPACE_MAX (ws, records of hr
    record heads, else record_heads(H))."""
    cap = min((2**32 - 1) // (H * 1152), CSR_TOKENS_MAX // seg)

    def chunks(k):
        b = _chunk_bounds(T, topk, k, seg)
        return _aligned(b, grid, cap) if k1 else b

    def fits(t, k):  # t items: their records and entries
        rec = (t, hr or _ops().record_heads(H), topk)
        return t <= cap and ws(t, topk, rec, k) <= WORKSPACE_MAX

    if k1 and num_chunks is None:
        return tuple(_fewest(-(-T // cap), T, chunks, fits))
    return tuple(chunks(num_chunks))


def _odo(ops, o, do, delta, rows):
    """delta = rowsum(o * do) by ODO-512 over the first rows rows of o / do (contiguous rows of
    512), on the current stream."""
    args = (o.data_ptr(), do.data_ptr(), delta.data_ptr(), rows)
    sym, stream = f"_ZN5aiter{len(_ODO)}{_ODO}E", _raw_stream(o.get_device())
    grid = -(-rows // 128)
    _check(_asm_launch(ops, _ODO, sym, _ODO_ARGS, args, grid, stream), "odo")


def _k1_inputs(
    ops,
    run,
    items,
    num_kv,
    timers,
    pair=None,
    token_rows=None,
    vmeta=False,
    delta=None,
    bnd=None,
):
    """The asm kernel 1's inputs: its lists in the pre-pass format (k1_lists: a used entry is row |
    token bits << 24, an unused one its list's first row with no bit), their lengths, delta =
    rowsum(o * do) (ODO-512) and the M96 kernel 1's tile meta (the item's two lists share every
    entry: 32-row tiles of list a, shared, list b's first, list b). Tokens keep their top-k order:
    every slot is walked, the unused ones masked (sorting cost more than it saved). Returns the
    run's tensors (contiguous) and (rows, lens, delta, meta, vmeta); vmeta: dkv_partial_v2's meta
    on the M96 kernel 1's items, (blocks, 0, 0, blocks) (k1_lists), else None.
    pair = (g, L, U): kernel 1's lists as pairs 2p, 2p + 1 in the group layout, of union items
    (union_pairs on their lists) or of g tokens (pair_prepass on the tokens' top-k; the run's
    tensors become the lists' [T / g, g H, ...]); the run's top-k becomes the pairs' unions [pairs,
    U] and the meta theirs, (a_blk, 0, b0, b_blk). token_rows: the o / do rows holding tokens
    (ODO's; a short last union item's rows past them are left to kernel 1's row bound), else all.
    Union lists (items) are read where _union_items left them (their rows lp apart); without
    pairs, k1_lists also copies them to the run's top-k [n, width]. delta: _union_items' (ODO
    queued beside the lists' host sync), else ODO runs here. bnd: _union_items' (MIX lists in the
    group layout): k1_lists writes that layout's meta and vmeta.
    """
    q, o, do, lse = (t.contiguous() for t in run[:4])
    idx = run[4] if items else run[4].contiguous()
    e = (
        [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        if timers is not None
        else None
    )
    if e:
        e[0].record()
    stream = _raw_stream(q.get_device())
    if pair:
        g, L, U = pair
        n = idx.shape[0] // (1 if items else g) // 2  # pairs
        i32 = {"dtype": torch.int32, "device": q.device}
        rows, lens = torch.empty((2 * n, L + 64), **i32), torch.empty(2 * n, **i32)
        uni, meta = torch.empty((n, U), **i32), torch.empty((n, 4), **i32)
        out = (rows.data_ptr(), lens.data_ptr(), uni.data_ptr(), meta.data_ptr())
        if items:
            umask, ulen = items[:2]
            args = (idx.data_ptr(), umask.data_ptr(), ulen.data_ptr(), 2 * n, L)
            args += (idx.stride(0), num_kv)
            _check(ops.union_pairs(*args, *out, U, stream), "union_pairs")
        else:
            T, K = idx.shape
            args = (idx.data_ptr(), T, K, K, num_kv, g, *out, L, U, stream)
            _check(ops.pair_prepass(*args), "pair_prepass")
            q, o, do = (t.view(2 * n, g * t.shape[1], t.shape[2]) for t in (q, o, do))
            lse = lse.view(2 * n, -1)
        idx, lists, vmeta = uni, 2 * n, None
    else:
        n = lists = idx.shape[0]
        umask, lens = items[:2] if items else (None, idx.new_empty(n))
        rows, meta = idx.new_empty(idx.shape), idx.new_empty((n, 4))
        cut = idx.new_empty(idx.shape) if items else None
        vmeta = idx.new_empty((n, 4)) if vmeta else None
        mask = 0 if umask is None else umask.data_ptr()
        args = (idx.data_ptr(), mask, n, idx.shape[1], idx.stride(0), num_kv)
        args += (rows.data_ptr(), 0 if cut is None else cut.data_ptr(), lens.data_ptr())
        args += (meta.data_ptr(), 0 if vmeta is None else vmeta.data_ptr())
        args += (0 if bnd is None else bnd.data_ptr(), stream)
        _check(ops.k1_lists(*args), "k1_lists")
        idx = idx if cut is None else cut
    if delta is None:
        delta = torch.empty((lists, q.shape[1]), dtype=torch.float32, device=q.device)
        _odo(ops, o, do, delta, token_rows or delta.numel())
    if e:
        e[1].record()
        timers.setdefault("k1_lists", []).append(tuple(e))
    return (q, o, do, lse, idx), (rows, lens, delta, meta, vmeta)


def _run(
    ops,
    q,
    kv2,
    o,
    do,
    lse,
    idx,
    scale,
    buf,
    alloc,
    bounds,
    dkv_out,
    dkv_bf16,
    timers=None,
    items=None,
    k1=None,
    v2=None,
    token_rows=None,
):
    """dq -> csr -> dkv_partial -> dkv_reduce per chunk [bounds[i], bounds[i + 1]). dKV goes to
    dkv_out (added, fp32, rows at its row stride) or to dkv_bf16 (via dkv_acc). The tensors come
    from _layouts, or with items = (umask, ulen, H, seg) from _union_items: the tokens are union
    items, and the CSR and dkv_partial take an item's list as seg tokens. buf, alloc: _alloc's
    (alloc runs once the first dq is queued).

    With more than one chunk dq runs on the caller's stream and the other stages on a second one,
    which the caller's stream joins at the end: dq of chunk i + 1 runs beside the dkv stages of
    chunk i (dq is bound by its issue and latency, they by HBM).

    timers: optional dict stage -> [(start, end)], stages "dq", "csr", "dkv_partial", "dkv_reduce".
    k1 = (code object, rows, lens, delta, meta) from _k1_inputs: the asm kernel 1 in dq's place,
    and dkv_partial_rf on its records. v2 = (meta, seg, per, q_rows, b_row, mode): dkv_partial_v2
    in its place on units of per items (q_rows rows, list b's from b_row), the CSR and it taking a
    unit's list as seg tokens, its (a_blk, 0, b0, b_blk) at meta: mode 0 on pairs of kernel 1's
    lists (_k1_inputs' pair: idx the pairs' unions, chunks of whole pairs), 1 / 2 on the M96 kernel
    1's items (tokens / union items). token_rows: the q / do / lse rows that hold tokens (else all);
    the asm kernel 1 at H 12 (q_rows) and dkv_partial_v2 read the rows past them (a short last
    union item's) as 0.
    """
    H, d_qk = q.shape[1:]
    num_kv, topk = kv2.shape[0], idx.shape[1]
    # seg: CSR tokens an item of the run, or with v2 a unit of per items
    seg, per = v2[1:3] if v2 else (items[3] if items else 1, 1)
    main = torch.cuda.current_stream(q.device)
    side = _side_stream(q.device) if len(bounds) > 2 else main
    q_st, q_sh, _ = _strides(q)
    do_st, do_sh, _ = _strides(do)

    def launch(stage, s, op, *args):
        if timers is None:
            _check(op(*args, s.cuda_stream), stage)
            return
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record(s)
        _check(op(*args, s.cuda_stream), stage)
        e1.record(s)
        timers.setdefault(stage, []).append((e0, e1))

    delta = buf["delta"]
    if side is not main:
        side.wait_stream(main)
    freed = [None, None]  # dkv_partial done with the records of buffer i % 2
    for i, (c0, c1) in enumerate(itertools.pairwise(bounds)):
        n = c1 - c0
        # the chunk's q rows that hold tokens
        qrows = min(c1 * H, token_rows or c1 * H) - c0 * H
        qc, doc, lc = q[c0:c1], do[c0:c1], lse[c0:c1]
        ic, nc = idx[c0 // per : c1 // per], n // per
        p, ds = buf["p"][i % 2], buf["ds"][i % 2]
        if freed[i % 2] is not None:
            main.wait_event(freed[i % 2])
        if k1:
            co, rows, lens, kdelta, meta = k1
            grid = min(n, _n_wg(q.device))
            k1_args = (buf["dq"][c0:c1].data_ptr(), p.data_ptr(), qc.data_ptr())
            k1_args += (kv2.data_ptr(), doc.data_ptr(), lc.data_ptr())
            k1_args += (kdelta[c0:c1].data_ptr(), rows[c0:c1].data_ptr())
            k1_args += (lens[c0:c1].data_ptr(), rows.shape[1], n, num_kv, scale)
            if H == 96:  # M96: the lists' record stride, the meta
                fmt = _K1_ARGS_M96
                k1_args += (rows.shape[1], meta[c0:c1].data_ptr(), ds.data_ptr(), grid)
            else:
                fmt = _K1_ARGS
                k1_args += (qrows, grid, ds.data_ptr())
            launch(
                "dq",
                main,
                functools.partial(_asm_launch, ops, co, "sparse_mla_bwd_d576"),
                fmt,
                k1_args,
                grid,
            )
        else:
            o_st, o_sh, _ = _strides(o)
            lse_st, lse_sh = _strides(lse)
            dq_args = (
                qc.data_ptr(),
                kv2.data_ptr(),
                doc.data_ptr(),
                o[c0:c1].data_ptr(),
                lc.data_ptr(),
                ic.data_ptr(),
                buf["dq"][c0:c1].data_ptr(),
                p.data_ptr(),
                ds.data_ptr(),
                0 if delta is None else delta[c0:c1].data_ptr(),
                n,
                H,
                topk,
                num_kv,
                d_qk,
                scale,
                q_st,
                q_sh,
                do_st,
                do_sh,
                o_st,
                o_sh,
                lse_st,
                lse_sh,
            )
            if items:
                umask, ulen, tok_heads, _ = items
                launch(
                    "dq",
                    main,
                    ops.dq_union,
                    *dq_args,
                    umask[c0:c1].data_ptr(),
                    ulen[c0:c1].data_ptr(),
                    tok_heads,
                )
            else:
                launch("dq", main, ops.dq, *dq_args)
        if i == 0:
            alloc()
            fp32_partial = int(buf["partial"].dtype == torch.float32)
        if "csr_ws" in buf:
            launch(
                "csr",
                side,
                ops.csr_transpose,
                ic.data_ptr(),
                nc * seg,
                topk // seg,
                num_kv,
                buf["csr_dest"].data_ptr(),
                buf["csr_row_ptr"].data_ptr(),
                buf["csr_ws"].data_ptr(),
            )
        else:
            launch(
                "csr",
                side,
                ops.csr_sort,
                ic.data_ptr(),
                nc * topk,
                num_kv,
                buf["csr_keys"].data_ptr(),
                buf["csr_inv"].data_ptr(),
                buf["csr_row_ptr"].data_ptr(),
                buf["csr_temp"].data_ptr(),
                buf["csr_temp"].numel(),
                buf["csr_dest"].data_ptr(),
            )
        if side is not main:
            side.wait_stream(main)  # this chunk's records
        partial_args = (
            qc.data_ptr(),
            doc.data_ptr(),
            p.data_ptr(),
            ds.data_ptr(),
            buf["csr_dest"].data_ptr(),
            buf["partial"].data_ptr(),
            buf["trash"].data_ptr(),
            n * seg,
            H,
            topk // seg,
            d_qk,
            fp32_partial,
            q_st,
            q_sh,
            do_st,
            do_sh,
        )
        if v2:
            v2_args = partial_args[:7] + (nc * seg, topk // seg, seg)
            v2_args += (v2[0][c0 // per :].data_ptr(), rows.shape[1], *v2[3:], qrows)
            launch("dkv_partial", side, ops.dkv_partial_v2, *v2_args)
        elif k1:
            # the M96 kernel 1's lists: 48 + 48 rows of two tokens, 64 + 32 of one
            heads = 48 if items and H == 96 else 64
            rf_args = partial_args[:10] + partial_args[12:] + (seg, heads)
            launch("dkv_partial", side, ops.dkv_partial_rf, *rf_args)
        elif items:
            launch("dkv_partial", side, ops.dkv_partial_seg, *partial_args, seg)
        else:
            launch("dkv_partial", side, ops.dkv_partial, *partial_args)
        freed[i % 2] = torch.cuda.Event()
        freed[i % 2].record(side)
        # dkv_reduce: with dkv_out every chunk adds to it; else the fp32 sum of the chunks lives
        # in dkv_acc (none with one chunk) and the last chunk writes bf16
        first, last = c0 == 0, c1 == bounds[-1]
        if dkv_out is not None:
            dst, out16, acc = dkv_out, None, True
        elif last:
            dst, out16, acc = buf["dkv_acc"], dkv_bf16, not first
        else:
            dst, out16, acc = buf["dkv_acc"], None, not first
        launch(
            "dkv_reduce",
            side,
            ops.dkv_reduce,
            buf["partial"].data_ptr(),
            buf["csr_row_ptr"].data_ptr(),
            0 if dst is None else dst.data_ptr(),
            0 if out16 is None else out16.data_ptr(),
            num_kv,
            d_qk,
            int(acc),
            fp32_partial,
            buf["reduce_ws"].data_ptr(),
            nc * topk,
            d_qk if dst is None or num_kv == 1 else dst.stride(0),
        )
    if side is not main:
        main.wait_stream(side)


def _sparse_mla_bwd_impl(
    q,
    kv,
    o,
    do,
    lse,
    topk_indices,
    softmax_scale,
    *,
    kv_lora_rank=512,
    qk_rope_head_dim=64,
    attn_sink=None,
    dkv_out=None,
    dkv_full_fp32=False,
    num_chunks=None,
    timers=None,
):
    """``sparse_mla_bwd`` with optional per-stage CUDA event timers (dict name -> [(start, end)])."""
    arch = get_gfx()
    if base_gfx_arch(arch) not in _MODULES:
        raise RuntimeError(f"{_NAME} requires gfx950 or gfx1250, got {arch}")
    T, H, d_qk, _, _, num_kv = _check_inputs(
        q,
        kv,
        o,
        do,
        lse,
        topk_indices,
        kv_lora_rank,
        qk_rope_head_dim,
        attn_sink,
        dkv_out,
        dkv_full_fp32,
        num_chunks,
    )
    ops = _ops()
    sink = attn_sink is not None
    if T == 0:
        dq = torch.empty((0, H, d_qk), dtype=torch.bfloat16, device=q.device)
        dkv = (
            dkv_out
            if dkv_out is not None
            else torch.zeros(kv.shape, dtype=kv.dtype, device=kv.device)
        )
        return dq, dkv, (torch.zeros_like(attn_sink) if sink else None)
    q, kv2, o, do, lse, idx, dkv_out2 = _layouts(
        q, kv, o, do, lse, topk_indices, dkv_out, num_kv, d_qk
    )
    # the tokens the kernels run: the call's, or union items
    run = (q, o, do, lse, idx, None)
    k1 = None
    if os.environ.get("AITER_OPUS_ASM_K1") != "0" and arch == "gfx1250":
        k1 = K1_ASM.get(H) if d_qk == 576 and not dkv_full_fp32 else None
    # AITER_OPUS_V2: dkv_partial_v2, on kernel 1's lists as pairs (H 64 / 32 from the tokens'
    # top-k, H 16 / 8 / 12 from the union items' lists) or on the M96 kernel 1's items
    # (H 96 / 48 / 24)
    v2_on = os.environ.get("AITER_OPUS_V2") != "0"
    grid = _n_wg(q.device) if k1 else 1  # the asm kernel 1's persistent workgroups
    ws = _ws(num_kv)  # its workspace for a chunking
    pair = k1 and v2_on and _pair_plan(T, H, idx.shape[1], num_kv, num_chunks, grid, ws)
    delta = None  # kernel 1's on union items, made beside their lists' sync
    bnd = None  # the M96 kernel 1's union items with v2: lists in the group layout
    if not pair:
        plan = _union_plan(H, idx.shape[1], num_kv, k1 and k1[1])
        if k1 and k1[1] != (plan[0] if plan else 1):  # its code object's items
            k1 = None
        if plan:
            shape = (-(-T // plan[0]), plan[0] * H)
            if k1:
                delta = torch.empty(shape, dtype=torch.float32, device=q.device)
            if k1 and v2_on and shape[1] == 96:
                bnd = torch.empty((shape[0], 2), dtype=torch.int32, device=q.device)
            run = (
                _union_items(
                    ops,
                    q,
                    o,
                    do,
                    lse,
                    idx,
                    num_kv,
                    *plan,
                    timers,
                    bool(k1),
                    delta,
                    bnd,
                )
                or run
            )
    *run, items = run
    Tr, Hr = run[4].shape[0], run[0].shape[1]  # tokens or union items, their q rows
    topk = run[4].shape[1]
    if k1 and v2_on and items and H in (16, 8, 12):  # lists of Hr // H tokens
        pair = _pairs(Tr, topk, num_chunks, grid, ws)
        pair = pair and ((Hr // H, topk, pair[0]), *pair[1:])
    # a short last union item: read up to its tokens' rows on the pair path at H 12, whose kernels
    # all bound their rows (opus_k1_h12 by q_rows, ODO, dkv_partial_v2), else padded
    token_rows = None
    if run[0].shape[0] < Tr:
        if pair and H == 12:
            token_rows = T * H
        else:
            fills = ((q, 0), (o, 0), (do, 0), (lse, float("inf")))
            run[:4] = (_items(t, Hr // H, f) for t, f in fills)
    if pair:  # records [lists, L + 64, 64]; the CSR takes a pair's union as pseg tokens
        (_, L, U), pseg, bounds = pair
        run, k1_in = _k1_inputs(
            ops, run, items, num_kv, timers, pair[0], token_rows, delta=delta
        )
        k1, items, topk = (k1[0], *k1_in[:4]), None, U // pseg
        Tr, Hr = bounds[-1], run[0].shape[1]
        tc = max(b - a for a, b in itertools.pairwise(bounds)) // 2 * pseg
        rec = (tc // pseg * 2, L + 64, 64)
        # mode 0, q rows: a pair's two lists of Hr, list b's from row Hr
        v2 = (k1[4], pseg, 2, 2 * Hr, Hr, 0)
    else:
        seg = items[3] if items else 1
        # the M96 kernel 1's records: two lists of 64 heads
        hr = 128 if k1 and Hr == 96 else None
        # the asm kernel 1 addresses a chunk's q / dq rows with 32-bit offsets (an item's records
        # from a 64-bit base)
        most = (2**32 - 1) // (Hr * 1152)
        bounds = _item_bounds(Tr, Hr, topk, seg, num_chunks, bool(k1), grid, hr, ws)
        tc = max(b - a for a, b in itertools.pairwise(bounds))
        if k1 and tc <= most:
            vm = bool(hr and v2_on)
            run, k1_in = _k1_inputs(
                ops, run, items, num_kv, timers, vmeta=vm, delta=delta, bnd=bnd
            )
            k1 = (k1[0], *k1_in[:4])
        else:
            k1 = None
            if items:  # dq_union and the CSR read the union lists at their width
                run[4], items = run[4].contiguous(), (items[0].contiguous(), *items[1:])
        rec = (tc, hr, topk) if k1 and hr else None
        v2 = None
        if k1 and hr and v2_on:  # grp96 (MIX on union items)
            mix = items is not None
            v2 = (k1_in[4], items[3] if mix else 1, 1, 96, 48 if mix else 64, 1 + mix)
    buf, alloc = _alloc(
        ops,
        Tr,
        Hr,
        d_qk,
        topk,
        num_kv,
        tc,
        len(bounds) - 1,
        q.device,
        dkv_out2,
        dkv_full_fp32,
        sink,
        rec,
    )
    dkv_bf16 = (
        None
        if dkv_out is not None
        else torch.empty(kv.shape, dtype=kv.dtype, device=kv.device)
    )
    if k1 and sink:
        buf["delta"] = k1[3]
    rq, ro, rdo, rlse, ridx = run
    _run(
        ops,
        rq,
        kv2,
        ro,
        rdo,
        rlse,
        ridx,
        float(softmax_scale),
        buf,
        alloc,
        bounds,
        dkv_out2,
        None if dkv_bf16 is None else dkv_bf16.view(num_kv, d_qk),
        timers,
        items,
        k1,
        v2,
        token_rows,
    )
    dkv = dkv_out if dkv_out is not None else dkv_bf16
    d_sink = None
    if sink:  # one deterministic reduction over all tokens (delta from dq)
        d_sink = torch.empty(H, dtype=torch.float32, device=q.device)
        _check(
            ops.dsink(
                attn_sink.data_ptr(),
                lse.data_ptr(),
                buf["delta"].data_ptr(),
                T,
                H,
                d_sink.data_ptr(),
                buf["dsink_ws"].data_ptr(),
                *_strides(lse),
                _raw_stream(q.get_device()),
            ),
            "d_sink",
        )
    return buf["dq"].view(-1, H, d_qk)[:T], dkv, d_sink


def _can_impl_sparse_mla_bwd_asm(
    q,
    kv,
    o,
    do,
    lse,
    topk_indices,
    kv_lora_rank,
    qk_rope_head_dim,
    attn_sink,
    dkv_out,
    dkv_full_fp32,
    num_chunks,
):
    """Whether a call runs sp3, as FMHA forward's ``can_impl`` predicates pick its OPUS kernels: on
    gfx1250 B0 unless AITER_ENABLE_SPARSE_MLA_BWD_OPUS is set, for the inputs that sp3 takes. It
    checks the inputs first (ValueError, as on OPUS). Every other call runs OPUS."""
    if int(os.environ.get("AITER_ENABLE_SPARSE_MLA_BWD_OPUS", "0")) != 0:
        return False
    if get_gfx() != "gfx1250" or not is_gfx1250_asm_supported():
        return False
    T, H, d_qk, _, TOPK, num_kv = _check_inputs(
        q,
        kv,
        o,
        do,
        lse,
        topk_indices,
        kv_lora_rank,
        qk_rope_head_dim,
        attn_sink,
        dkv_out,
        dkv_full_fp32,
        num_chunks,
    )
    # OPUS's options; sp3 adds dKV into dkv_out in place by its atomics, and its pre-pass reads the
    # top-k rows with a row stride of TOPK .. 2**28 - 1 (int offsets of 8 rows)
    if d_qk != 576 or dkv_full_fp32 or num_chunks is not None:
        return False
    if dkv_out is not None and not dkv_out.is_contiguous():
        return False
    if not TOPK <= topk_indices.stride(0) < 2**28:
        return False
    return sp3.supports(T, H, TOPK, num_kv)


def sparse_mla_bwd_prepass(
    topk_indices: torch.Tensor, num_heads: int, num_kv: int
) -> sp3.SparseMlaBwdPrepass:
    """The row lists that sp3 builds from ``topk_indices``, built once for the calls that share it.

    An interface option for frameworks whose layers share one indexer's top-k (GLM-5.2 and
    later share one list across 4 layers), or whose speculative-decode draft steps reuse the
    first step's top-k: build the lists once and pass the result as ``prepass=`` to each call,
    which then runs them instead of building its own. The lists, and the choice of the kernels
    that walk them, depend only on ``topk_indices``, the calls' head count ``num_heads`` and
    their ``num_kv = kv.shape[0]``, so a call gives the same results with or without it. Calls
    that run OPUS ignore it.

    The result holds ``topk_indices`` and the ``_version`` it had. A call raises
    ``ValueError`` when it gets the result with another top-k tensor, after ``topk_indices``
    changed in place, or with another H or num_kv. Writes that torch doesn't count, such as a
    kernel writing through ``data_ptr()``, go unnoticed. gfx1250 only.
    """
    arch = get_gfx()
    if arch != "gfx1250":
        raise NotImplementedError(f"{_NAME}: the pre-pass is gfx1250's, got {arch}")
    if (
        not topk_indices.is_cuda
        or topk_indices.dtype != torch.int32
        or topk_indices.ndim != 2
    ):
        raise ValueError(
            f"{_NAME}: topk_indices must be a [T, TOPK] int32 GPU tensor, got "
            f"{tuple(topk_indices.shape)} {topk_indices.dtype} on {topk_indices.device}"
        )
    return sp3.sparse_mla_bwd_prepass_asm(topk_indices, num_heads, num_kv)


def sparse_mla_bwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    lse: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    *,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    attn_sink: torch.Tensor | None = None,
    dkv_out: torch.Tensor | None = None,
    dkv_full_fp32: bool = False,
    num_chunks: int | None = None,
    prepass: sp3.SparseMlaBwdPrepass | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Backward of sparse (top-k gathered) MLA attention where V may be narrower than Q/K.

    The arguments after ``softmax_scale`` are keyword-only, as in ``sparse_mla_fwd``.

    Backends:
        On gfx1250 B0 a call runs sp3 if it takes the inputs: Q/K 576, H in {8, 12, 16, 24, 32,
        48, 64, 96}, T a multiple of 8, 4 and 2 tokens at H = 8, 16 and 32, q, dKV and the row
        lists under 4 GiB, ``dkv_out`` None or contiguous, no ``dkv_full_fp32`` and no
        ``num_chunks``; any other call runs OPUS. ``AITER_ENABLE_SPARSE_MLA_BWD_OPUS=1`` runs OPUS
        for every call. gfx950 runs OPUS. The two give the same outputs up to rounding (see
        Precision). ``AITER_SPARSE_MLA_BWD_SPLIT=0`` keeps sp3 on its one-kernel path;
        ``AITER_OPUS_ASM_K1=0`` and ``AITER_OPUS_V2=0`` turn off OPUS's asm kernel 1 and its v2
        dkv_partial on gfx1250.

    Args:
        q: [T, H, kv_lora_rank + qk_rope_head_dim] bf16. The queries of the forward.
        kv: bf16 pool of latent | rope rows, D_qk = kv_lora_rank + qk_rope_head_dim wide. All
            heads share them. K is the full row and V is the latent. The shapes are the bf16
            ones of ``sparse_mla_fwd``: [num_kv, D_qk], [nb, block, D_qk] (num_kv = nb * block)
            or [num_kv, 1, 1, D_qk]. ``topk_indices`` gives global row ids into ``kv``. With
            context parallelism, ``kv`` is the gathered (global) KV and ``q`` is the local
            slice.
        o: [T, H, kv_lora_rank] bf16. The output of the forward.
        do: [T, H, kv_lora_rank] bf16. The gradient of ``o``.
        lse: [T, H] float32. The natural-log LSE of the forward
            (``sparse_mla_fwd(..., return_lse=True)``). It includes the sink when
            ``attn_sink`` is set. A row with only -1 indices has -inf.
        topk_indices: [T, TOPK] int32, TOPK <= 2048. Global row ids into ``kv``. A slot outside
            [0, num_kv), for example -1, is masked. Each slot is a separate key, as in the
            forward. The kernels skip the 64-slot blocks after the last valid slot of a row, so
            valid slots first is fastest. A TOPK that is not a multiple of 64 is padded with -1.
        softmax_scale: The scale of the forward. It is required. For absorbed MLA it comes
            from the unabsorbed head width (for example ``1/sqrt(192 + 64)``, times a YaRN
            mscale if any), not from the 576-wide row.
        kv_lora_rank: The width of V, and of the first part of K. 512 for GLM-5.x,
            Kimi-K3.1 and DeepSeek-V4. The kernels support 512.
        qk_rope_head_dim: The width of the rope part of K: 64 (Q/K 576), or 0 (Q/K 512, K = V,
            as in DeepSeek-V4).
        attn_sink: Optional [H] float32 sink per head, as in the forward.
        dkv_out: Optional float32 accumulator with the shape of ``kv``. If set, dKV is added
            to it in float32, and it is returned as ``dkv``. Use it to sum chunk or
            context-parallel parts in fp32 before one cast.
        dkv_full_fp32: Keep the contribution of each (token, slot) to its KV row in float32
            as well (see Precision). It needs ``dkv_out``. It doubles the dKV workspace and
            its memory traffic: the backward takes about 1.6x the time. A call with it runs OPUS.
        num_chunks: Passes over the tokens. The op splits the T tokens into ``num_chunks``
            chunks of near-equal size (at most T chunks) and runs its kernels one chunk at a
            time. None (the default) takes, with the compiled dq, the fewest chunks of at most
            4352 * 2048 (token, slot) entries: 4352 tokens at TOPK 2048, 17408 at TOPK 512 (TOPK
            rounded up to a multiple of 64, at most 65280 tokens). The workspace is about
            ``ceil(T / num_chunks) * TOPK * (2 * D_qk + 4 * Hp)`` bytes, Hp = H rounded up to 16
            (96 for 65..96 heads, 128 above), with ``4 * D_qk`` instead of ``2 * D_qk`` for
            ``dkv_full_fp32``: at the default bound 10.6 GiB for D_qk 576 at H 32, 13.8 GiB at
            H 128. With the asm kernel 1 (on its tokens, union items or, unless
            AITER_OPUS_V2=0, pairs of its lists) it takes the fewest chunks whose workspace (P /
            dS records, partial rows, CSR and reduce buffers, the float32 dKV sum) stays within
            52 GiB, of at most 65280 CSR tokens and 4 GiB of q rows (kernel 1's 32-bit offsets):
            one chunk at 17408 tokens of H 32 (47.4 GiB), two at 69632 of H 8 (42.1 GiB with
            unions of up to 6144 entries). On the asm kernel 1's path the bounds move to
            multiples of its persistent grid (a workgroup a CU) where every chunk keeps one and
            the limits allow, so a chunk can hold up to one grid more. More chunks save memory;
            fewer are faster. The chunking changes the order of the dKV sums across chunks, so
            other counts give results that differ in the last bits. A call with it runs OPUS.
        prepass: Optional ``sparse_mla_bwd_prepass(topk_indices, H, num_kv)`` of this call's
            ``topk_indices``: sp3 runs its lists instead of building them, with the same
            results. OPUS ignores it.

    Returns:
        ``(dq, dkv, d_sink)``. ``dq`` is [T, H, D_qk] bf16. ``dkv`` has the shape and dtype
        (bf16) of ``kv``: the op sums dKV in float32 and rounds it once. With ``dkv_out``,
        ``dkv`` is ``dkv_out``. ``d_sink`` is [H] float32, or None without a sink.

    Precision:
        By default OPUS stores the contribution of each (token, slot) to its KV row as
        bf16. Then it adds these contributions in float32. With ``dkv_full_fp32`` the
        contributions stay float32, so dKV has no bf16 rounding before the output. Its results
        are bitwise the same from run to run. sp3 adds each contribution in float32 by atomics,
        in no fixed order: dKV differs from run to run in the last bits of its float32 sum (below
        1e-6 of its largest entry), so the bf16 dKV can differ by one unit in the last place. Its
        dq and d_sink are bitwise the same from run to run, and dq does not depend on the order
        of a token's top-k slots. In both backends P and dS are bf16 operands of the bf16 matrix
        instructions, as in other bf16 backwards.

    Layouts:
        Strided views are accepted. ``q``, ``o``, ``do`` and ``lse`` are read in place with
        their token and head strides, for example ``o`` as a slice of a wider forward output or
        ``lse`` as the transpose of an [H, T] tensor. They are copied only when a stride does
        not fit int32 or the heads of one token span more than 2**30 elements (a head-major
        layout of a long sequence). ``kv`` and ``topk_indices`` are copied when they are not
        contiguous. ``dkv_out`` is written in place: it must be viewable as [num_kv, D_qk] rows
        with one row stride, for example a column slice of a wider fp32 buffer. The last
        dimension of every tensor except ``lse`` must have stride 1, else ValueError. ``dq``
        and a bf16 ``dkv`` are new contiguous tensors. sp3 copies strided ``q``, ``o``, ``do``,
        ``lse`` and ``kv`` and reads ``topk_indices`` in place; a strided ``dkv_out`` runs OPUS.

    Limits:
        gfx950 and gfx1250. bf16 only. H <= 128 per call. The bf16 ``kv`` rows must stay under 4 GiB
        (num_kv * D_qk * 2 < 2**32: 3,728,270 rows at D_qk 576, 4,194,303 at 512). sp3's split path
        takes extra workspace for its records: T * (TOPK + 64) * 256 bytes at H = 64 with an even T
        (4.7 GB at T = 8,704 and TOPK = 2,048), T * (2 TOPK + 64) * 128 at H = 32 with T a
        multiple of 4 (9.3 GB at T = 17,408), T * (4 TOPK + 64) * 64 at H = 16 with T a multiple
        of 8 (18.4 GB at T = 34,816) and about T * (5 TOPK + 64) * 51.2 at H = 12 (17.3 GB at
        T = 32,768); ``AITER_SPARSE_MLA_BWD_SPLIT=0`` turns that path off.
    """
    if _can_impl_sparse_mla_bwd_asm(
        q,
        kv,
        o,
        do,
        lse,
        topk_indices,
        kv_lora_rank,
        qk_rope_head_dim,
        attn_sink,
        dkv_out,
        dkv_full_fp32,
        num_chunks,
    ):
        return sp3.sparse_mla_bwd_asm(
            q,
            kv,
            o,
            do,
            lse,
            topk_indices,
            float(softmax_scale),
            attn_sink=attn_sink,
            dkv_out=dkv_out,
            prepass=prepass,
        )
    return _sparse_mla_bwd_impl(
        q,
        kv,
        o,
        do,
        lse,
        topk_indices,
        softmax_scale,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        attn_sink=attn_sink,
        dkv_out=dkv_out,
        dkv_full_fp32=dkv_full_fp32,
        num_chunks=num_chunks,
    )
