# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sparse MLA training backward, Q/K 576 or 512 and V/O 512, through
``aiter.ops.opus.sparse_mla_bwd``: perf and correctness of its two backends, OPUS and sp3.

    python3 op_tests/test_sparse_mla_bwd_opus.py                                # every table
    python3 op_tests/test_sparse_mla_bwd_opus.py --modes perf -m glm53-tp2 dsv4-k512 --stages
    python3 op_tests/test_sparse_mla_bwd_opus.py --modes grads --cases glm53-tp2 k31-tp1
    AITER_ENABLE_SPARSE_MLA_BWD_OPUS=1 python3 op_tests/test_sparse_mla_bwd_opus.py   # OPUS only

On gfx1250 a call runs sp3 when it takes the inputs and OPUS otherwise; with
``AITER_ENABLE_SPARSE_MLA_BWD_OPUS=1`` every call runs OPUS, so run the test both ways there. gfx950
runs OPUS. The ``path`` column names each row's backend (the op's predicate). Where a check wants
bitwise equal results, sp3's dKV, summed by fp32 atomics in no fixed order, is compared within that
order's spread instead (``atomics_close``); its dQ and d_sink stay bitwise.

``perf`` (``-m``): per-GPU shapes of the training runs, uniform top-k (no -1): GLM-5.3 and
Kimi-K3.1 at CP x TP = 8 (Q/K 576, top-k 2048) and DeepSeek-V4 at 128 heads (Q/K 512). ``us`` is
``run_perftest``: the device time of every kernel of a call, averaged over ``--iters`` calls with
rotated input copies (cold caches). ``TFLOPS`` counts the GEMM work of every slot: dq 2 H (2 D_qk
+ D_v), dkv_partial 2 H (D_qk + D_v) per (token, slot). ``dq cos`` compares dQ of sampled tokens with
an fp32 per-token reference. ``--stages`` adds the time of each OPUS stage (dq / csr / dkv_partial /
dkv_reduce) from CUDA events around it (medians of 7 warm calls on one input set), in OPUS's rows.

``grads`` (``--cases``): small shapes with the head counts of the models (GLM-5.3 at TP1, TP2, TP4
and TP8, Kimi-K3.1 at TP1, TP2, TP4 and TP8, the last also with an even count of union items,
DeepSeek-V4), a rope-free case, an attention sink, padding heads, several chunks, a top-k that is
not a multiple of 64 and rows that are mostly -1; for sp3 also its item sizes at H 16 and 8 and
Kimi-K3.1 TP2 at T 64, a top-k of 2048 from more than 65,536 KV rows (``-long``), blank first tokens
(``-empty``), runs of tokens that select the same rows, each in its own order, which make gfx1250
run 96-row items at H 24, 32 and 48 (``-shared``; at H 32 the last 4 of 34 tokens on 64-row items),
and runs of 2, 4, 8 and 10 tokens on the same rows for sp3's split path at H 64, 32, 16 and 12
(``glm53-tp1-pairs``, ``-tp2-pairs``, ``-tp4-pairs`` and ``k31-tp8-pairs10``, which also blanks its
first 10 tokens and ends on a short pair). dQ, dKV and d_sink
against autograd through the fp32 reference, also the 64-column rope tail of dQ and dKV alone, so
that the latent cannot hide it; a second call must give the same results (bitwise, but sp3's dKV),
and on sp3 dQ must keep its bits when each token's top-k is permuted.

``checks`` (``--checks``):
  reference   ``sparse_mla_ref`` equals ``sparse_mla_dsv4_ref`` when V is as wide as K
  errors      the interface rejects the inputs that it cannot run (also a strided last
              dimension) and accepts the bf16 KV pool shapes of ``sparse_mla_fwd``
  layouts     strided views (q / o slices of wider rows, a head-major do, lse as an [H, T]
              transpose, kv / topk_indices slices, a padded-pitch kv pool, dkv_out a column
              slice) give bitwise the results of dense copies on OPUS (3 chunks), and on sp3
              where it runs (no chunks, a contiguous dkv_out)
  accumulate  ``dkv_out`` gets dKV added, and it is the returned dKV; also with
              ``dkv_full_fp32``
  chunks      the default chunk count bounds tokens x top-k (4352 x 2048 entries) and the
              tokens (65280), on the pair path (AITER_OPUS_V2) the CSR tokens, 4 GiB of
              kernel 1's q rows and 52 GiB of workspace; explicit counts give near-equal
              chunks
  indices     slots outside [0, num_kv) give bitwise the results of -1, on both CSR paths
  dispatch    the backend of each input variant: on gfx1250 sp3 for those it takes and OPUS for
              the others, OPUS for all with AITER_ENABLE_SPARSE_MLA_BWD_OPUS=1 and on gfx950
  reuse       sp3, the --cases it runs: four calls with their own q, kv and do on one top-k and
              its ``sparse_mla_bwd_prepass``, as layers that share an indexer run them, give the
              results of calls that build their own lists, a second build gives the same lists,
              and a prepass of another top-k, num_kv or version is refused
  split       sp3's split path at H = 64, 32, 16 and 12, the --cases it takes: grads as the
              pre-pass picks the path and with weights that force the split and the fused path,
              the mode word each picks, and reuse with the split forced

Each table is also printed as one JSON line, which benchmark drivers collect. gfx950 and gfx1250.
"""

import argparse
import functools
import itertools
import os
import re
from dataclasses import dataclass

import pandas as pd
import torch

import aiter
from aiter.benchmark_reporting import print_json_table
from aiter.jit.utils.asm_guard import is_gfx1250_asm_supported
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops import sparse_mla_bwd_asm as sp3
from aiter.ops.opus.sparse_mla_bwd import (
    TOPK_ALIGN,
    _aligned,
    _can_impl_sparse_mla_bwd_asm,
    _chunk_bounds,
    _ops,
    _pairs,
    _sparse_mla_bwd_impl,
    _ws_bytes,
    sparse_mla_bwd,
    sparse_mla_bwd_prepass,
)
from aiter.test_common import benchmark, run_perftest
from aiter.test_mha_common import sparse_mla_dsv4_ref, sparse_mla_ref

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950", "gfx1250"]
D_V = 512
COS_TOL = 0.999
# The absorbed MLA scale comes from the unabsorbed head: qk_nope 192 + qk_rope 64.
SCALE = 1.0 / (256**0.5)
SAMPLE_TOKENS = 32  # perf: tokens whose dQ is checked
ITERS = 101  # perf: run_perftest calls (--iters)
STAGES = False  # perf: also time each stage (--stages)
RUN_CASES = ()  # grads: the cases of --cases, which reuse and split take too


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(
        a.float().reshape(-1), b.float().reshape(-1), dim=0
    ).item()


def path(*args, **kw):
    """The backend that ``sparse_mla_bwd(*args, **kw)`` runs: "sp3" or "opus"."""
    kw.pop("prepass", None)
    kw = {
        "kv_lora_rank": D_V,
        "qk_rope_head_dim": 64,
        "attn_sink": None,
        "dkv_out": None,
        "dkv_full_fp32": False,
        "num_chunks": None,
        **kw,
    }
    return "sp3" if _can_impl_sparse_mla_bwd_asm(*args[:6], **kw) else "opus"


def atomics_close(a, b):
    """sp3's dKV against another call's on the same inputs: their float32 sums differ in the last
    bits (fp32 atomics in no fixed order), so bf16 ones by up to a unit in the last place.
    """
    tol = 2**-7 if a.dtype == torch.bfloat16 else 1e-5
    a, b = a.float(), b.float()
    return bool((a - b).abs().max() <= tol * b.abs().max())


# == perf ==========================================================================================
@dataclass(frozen=True)
class Shape:
    T: int
    H: int
    topk: int
    num_kv: int
    d_qk: int = 576


PERF_CASES = {
    "glm53-tp2": Shape(T=17408, H=32, topk=2048, num_kv=69632),
    "glm53-tp1": Shape(T=8704, H=64, topk=2048, num_kv=69632),
    "k31-tp2": Shape(T=8192, H=48, topk=2048, num_kv=32768),
    "k31-tp1": Shape(T=4096, H=96, topk=2048, num_kv=32768),
    "k31-tp1-long": Shape(T=8192, H=96, topk=2048, num_kv=65536),
    "dsv4-k512": Shape(T=4096, H=128, topk=512, num_kv=5120, d_qk=512),
    "dsv4-k2048": Shape(T=4096, H=128, topk=2048, num_kv=8192, d_qk=512),
}


def perf_inputs(s: Shape, seed=0):
    torch.manual_seed(seed)
    q = torch.randn((s.T, s.H, s.d_qk), dtype=torch.bfloat16)
    kv = torch.randn((s.num_kv, s.d_qk), dtype=torch.bfloat16)
    do = torch.randn((s.T, s.H, D_V), dtype=torch.bfloat16)
    o = torch.randn_like(do)
    lse = torch.full((s.T, s.H), 10.0, dtype=torch.float32)
    idx = torch.randint(0, s.num_kv, (s.T, s.topk), dtype=torch.int32)
    return q, kv, o, do, lse, idx


def dq_reference(q, kv, o, do, lse, idx, tokens):
    """fp32 dQ of the given tokens from the backward formulas, one token at a time."""
    out = []
    for t in tokens:
        rows = idx[t].long()
        k = kv[rows.clamp(min=0)].float()
        p = torch.exp(q[t].float() @ k.t() * SCALE - lse[t][:, None]) * (rows >= 0)
        dp = do[t].float() @ k[:, :D_V].t()
        delta = (o[t].float() * do[t].float()).sum(-1)
        out.append((p * (dp - delta[:, None]) * SCALE) @ k)
    return torch.stack(out)


def stage_times(inputs, kw):
    """Per-stage CUDA event medians (us) of 7 warm calls."""
    for _ in range(2):
        _sparse_mla_bwd_impl(*inputs, SCALE, **kw)
    stages = {}
    for _ in range(7):
        tm = {}
        _sparse_mla_bwd_impl(*inputs, SCALE, timers=tm, **kw)
        torch.cuda.synchronize()
        for k, v in tm.items():
            stages.setdefault(k, []).append(sum(a.elapsed_time(b) for a, b in v) * 1e3)
    return {k: sorted(v)[len(v) // 2] for k, v in stages.items()}


@benchmark()
def test_perf(model, num_chunks):
    s = PERF_CASES[model]
    inputs = perf_inputs(s)
    kw = {"qk_rope_head_dim": s.d_qk - D_V, "num_chunks": num_chunks}
    backend = path(*inputs, **kw)
    (dq, _, _), us = run_perftest(sparse_mla_bwd, *inputs, SCALE, num_iters=ITERS, **kw)
    tokens = torch.linspace(0, s.T - 1, SAMPLE_TOKENS).round().long().tolist()
    cos = _cos(dq[tokens], dq_reference(*inputs, tokens))
    if not cos > COS_TOL:
        aiter.logger.error("perf %s: dq cos %.6f <= %s", model, cos, COS_TOL)
    pairs = s.T * s.topk
    f_dq = 2 * s.H * (2 * s.d_qk + D_V) * pairs
    f_partial = 2 * s.H * (s.d_qk + D_V) * pairs
    ret = {
        "gfx": get_gfx(),
        "path": backend,
        "T": s.T,
        "H": s.H,
        "topk": s.topk,
        "num_kv": s.num_kv,
        "D_qk": s.d_qk,
        "chunks": (
            len(_chunk_bounds(s.T, -(-s.topk // TOPK_ALIGN) * TOPK_ALIGN, num_chunks))
            - 1
            if backend == "opus"
            else None
        ),
        "us": us,
        "TFLOPS": (f_dq + f_partial) / us / 1e6,
        "dq cos": cos,
    }
    if STAGES and backend == "opus":
        med = stage_times(inputs, kw)
        for k in ("dq", "csr", "dkv_partial", "dkv_reduce"):
            ret[f"{k} us"] = med[k]
        ret["dq TFLOPS"] = f_dq / med["dq"] / 1e6
        ret["dkv_partial TFLOPS"] = f_partial / med["dkv_partial"] / 1e6
    return ret


# == grads =========================================================================================
@dataclass(frozen=True)
class Case:
    T: int
    H: int
    topk: int
    npool: int = 0  # KV rows past T, as with context parallelism
    d_rope: int = 64
    has_sink: bool = False
    num_chunks: int | None = None
    invalid: float = 0.1  # fraction of -1 slots
    empty: int = 0  # leading tokens with every slot -1
    share: int = 1  # runs of tokens that select the same rows, each in its own order


GRAD_CASES = {
    "glm53-tp2": Case(T=128, H=32, topk=128),
    "glm53-tp1": Case(T=128, H=64, topk=256, npool=128),
    "k31-tp1": Case(T=64, H=96, topk=128),
    "k31-tp2": Case(T=96, H=48, topk=192, npool=64),
    "k31-tp4": Case(T=64, H=24, topk=128),
    "k31-tp8": Case(T=64, H=12, topk=128),
    "dsv4": Case(T=67, H=128, topk=256, npool=200, d_rope=0, has_sink=True),
    "rope-free": Case(T=64, H=32, topk=128, d_rope=0),
    "sink": Case(T=64, H=64, topk=128, has_sink=True),
    "pad-heads": Case(T=40, H=100, topk=128),
    "chunks": Case(T=150, H=64, topk=256, npool=100, num_chunks=4),
    "topk-tail": Case(T=64, H=32, topk=100),
    "mostly-masked": Case(T=64, H=96, topk=512, npool=512, invalid=0.95),
    # union items at H 16 / 8 / 12: even item counts with a short last item, so that the pair
    # path (AITER_OPUS_V2) pairs them, also in the last of 3 chunks
    "glm53-tp4": Case(T=126, H=16, topk=128),
    "glm53-tp8": Case(T=124, H=8, topk=256, npool=128),
    "k31-tp8-pairs": Case(T=68, H=12, topk=128),
    "k31-tp8-chunks": Case(T=98, H=12, topk=128, num_chunks=3),
    # sp3: whole items at H 16 / 8 (the cases above run OPUS there), long top-k, blank first
    # tokens, shared rows (96-row items at H 48 / 24 / 32) and pairs for its split path
    "glm53-tp4-t128": Case(T=128, H=16, topk=128),
    "glm53-tp8-t128": Case(T=128, H=8, topk=128),
    "k31-tp2-t64": Case(T=64, H=48, topk=128),
    "glm53-tp8-long": Case(T=64, H=8, topk=2048, npool=69568),
    "k31-tp1-long": Case(T=16, H=96, topk=2048, npool=65536),
    "glm53-tp2-empty": Case(T=64, H=32, topk=128, empty=3),
    "k31-tp1-empty": Case(T=32, H=96, topk=128, empty=3),
    "k31-tp4-empty": Case(T=63, H=24, topk=128, empty=3),
    "k31-tp2-shared": Case(T=32, H=48, topk=2048, npool=4096, share=4),
    "k31-tp4-shared": Case(T=32, H=24, topk=2048, npool=4096, share=4),
    "glm53-tp2-shared": Case(T=34, H=32, topk=2048, npool=65536, share=6),
    "glm53-tp1-pairs": Case(T=64, H=64, topk=2048, npool=65536, share=2),
    "glm53-tp2-pairs": Case(T=64, H=32, topk=2048, npool=65536, share=4),
    "glm53-tp4-pairs": Case(T=64, H=16, topk=2048, npool=65536, share=8),
    "k31-tp8-pairs10": Case(T=64, H=12, topk=2048, npool=65536, empty=10, share=10),
}


def make_inputs(c: Case, seed=0):
    torch.manual_seed(seed)
    d_qk = D_V + c.d_rope
    num_kv = c.T + c.npool
    q = torch.randn((c.T, c.H, d_qk), dtype=torch.bfloat16)
    kv = torch.randn((num_kv, d_qk), dtype=torch.bfloat16)
    do = torch.randn((c.T, c.H, D_V), dtype=torch.bfloat16)
    sink = torch.randn((c.H,), dtype=torch.float32) * 0.1 if c.has_sink else None
    idx = torch.randint(0, num_kv, (c.T, c.topk), dtype=torch.int32)
    invalid = torch.rand((c.T, c.topk), dtype=torch.float32) < c.invalid
    idx = torch.where(invalid, torch.full_like(idx, -1), idx).contiguous()
    if c.share > 1:
        idx = idx[torch.arange(c.T) // c.share * c.share]
        idx = idx.gather(1, torch.rand(idx.shape).argsort(dim=1))
    idx[: c.empty] = -1
    return q, kv, do, sink, idx


def run_reference(q, kv, do, sink, idx):
    """fp32 forward and autograd backward. Returns bf16 ``o``, ``lse`` and the grads."""
    qg = q.float().requires_grad_(True)
    kvg = kv.float().requires_grad_(True)
    sg = sink.clone().requires_grad_(True) if sink is not None else None
    o_ref, lse = sparse_mla_ref(qg, kvg, idx, SCALE, kv_lora_rank=D_V, attn_sink=sg)
    o_ref.backward(do.float())
    o = o_ref.detach().to(torch.bfloat16).contiguous()
    return o, lse, qg.grad, kvg.grad, (sg.grad if sg is not None else None)


def grads(c: Case):
    """dQ, dKV and d_sink of case c against autograd through the fp32 reference, and a second call:
    (row, problems)."""
    q, kv, do, sink, idx = make_inputs(c)
    o, lse, dq_ref, dkv_ref, dsink_ref = run_reference(q, kv, do, sink, idx)
    args = (q, kv, o, do, lse, idx, SCALE)
    kw = {
        "kv_lora_rank": D_V,
        "qk_rope_head_dim": c.d_rope,
        "attn_sink": sink,
        "num_chunks": c.num_chunks,
    }
    backend = path(*args, **kw)
    dq, dkv, d_sink = sparse_mla_bwd(*args, **kw)
    dq2, dkv2, d_sink2 = sparse_mla_bwd(*args, **kw)

    bad = []
    same_sink = d_sink is None or torch.equal(d_sink, d_sink2)
    same_dkv = torch.equal(dkv, dkv2) if backend == "opus" else atomics_close(dkv2, dkv)
    deterministic = torch.equal(dq, dq2) and same_dkv and same_sink
    if not deterministic:
        bad.append("two calls differ")
    if backend == "sp3":
        # sp3 walks each item's rows sorted, and dQ sums in that order
        perm = torch.rand(idx.shape).argsort(dim=1)
        dq_perm = sparse_mla_bwd(*args[:5], idx.gather(1, perm), SCALE, **kw)[0]
        if not torch.equal(dq_perm, dq):
            bad.append("dq changed with the top-k order")
    if dq.dtype != torch.bfloat16 or dkv.dtype != kv.dtype:
        bad.append(f"dtypes dq {dq.dtype}, dkv {dkv.dtype}")
    checks = [("dq", dq, dq_ref), ("dkv", dkv, dkv_ref)]
    if c.d_rope:
        checks += [
            ("dq rope", dq[..., D_V:], dq_ref[..., D_V:]),
            ("dkv rope", dkv[:, D_V:], dkv_ref[:, D_V:]),
        ]
    if c.has_sink:
        checks.append(("d_sink", d_sink, dsink_ref))
    elif d_sink is not None:
        bad.append("d_sink is not None without a sink")
    ret = {"path": backend, "T": c.T, "H": c.H, "topk": c.topk, "D_qk": D_V + c.d_rope}
    ret["num_chunks"] = "auto" if c.num_chunks is None else c.num_chunks
    ret.update(
        {f"{w} cos": None for w in ("dq", "dkv", "dq rope", "dkv rope", "d_sink")}
    )
    for what, got, want in checks:
        cos = _cos(got, want)
        ret[f"{what} cos"] = cos
        if not cos > COS_TOL:
            bad.append(f"{what} cos {cos:.6f} <= {COS_TOL}")
    ret["deterministic"] = deterministic
    return ret, bad


@benchmark()
def test_grads(case):
    ret, bad = grads(GRAD_CASES[case])
    for b in bad:
        aiter.logger.error("grads %s: %s", case, b)
    ret["result"] = "FAIL" if bad else "PASS"
    return ret


# == checks ========================================================================================
def check_reference():
    """With V as wide as K, ``sparse_mla_ref`` must equal ``sparse_mla_dsv4_ref``."""
    torch.manual_seed(0)
    T, H, topk, D = 32, 16, 64, 512
    q = torch.randn((T, H, D), dtype=torch.float32)
    kv = torch.randn((T, D), dtype=torch.float32)
    do = torch.randn((T, H, D), dtype=torch.float32)
    sink = torch.randn((H,), dtype=torch.float32) * 0.1
    idx = torch.randint(0, T, (T, topk), dtype=torch.int32)
    idx[:, ::7] = -1

    results = []
    for fn in (
        lambda q_, kv_, s_: sparse_mla_ref(q_, kv_, idx, 0.05, D, s_),
        lambda q_, kv_, s_: sparse_mla_dsv4_ref(q_, kv_, idx, s_, 0.05),
    ):
        qg, kvg, sg = (t.clone().requires_grad_(True) for t in (q, kv, sink))
        o, lse = fn(qg, kvg, sg)
        o.backward(do)
        results.append((o.detach(), lse, qg.grad, kvg.grad, sg.grad))
    failures = []
    for name, got, want in zip(("o", "lse", "dq", "dkv", "d_sink"), *results):
        try:
            torch.testing.assert_close(got, want)
        except AssertionError as e:
            failures.append(f"{name}: {str(e).splitlines()[0]}")
    return 5, failures


def check_errors():
    """Each bad input must raise ValueError with the expected message. The bf16 pool shapes of
    ``sparse_mla_fwd`` must pass, and dKV must come back in the shape of ``kv``."""
    q, kv, do, _, idx = make_inputs(Case(T=64, H=32, topk=64))
    o = torch.randn((64, 32, D_V), dtype=torch.bfloat16)
    lse = torch.randn((64, 32), dtype=torch.float32)
    good = {"q": q, "kv": kv, "o": o, "do": do, "lse": lse, "topk_indices": idx}
    d_qk = kv.shape[1]
    pages = kv.view(4, 16, d_qk)
    bad_dkv_out = torch.zeros((64, d_qk), dtype=torch.bfloat16)
    strided_q = torch.zeros((64, 32, 2 * d_qk), dtype=torch.bfloat16)[..., ::2]
    overlapping_rows = torch.zeros(64 * 8 + d_qk, dtype=torch.float32).as_strided(
        (64, d_qk), (8, 1)
    )
    cases = [
        ("q", q[..., :D_V].contiguous(), "q width"),
        ("o", torch.cat([o, o[..., :64]], -1), "V is the latent"),
        ("do", do[:, :16].contiguous(), "V is the latent"),
        ("lse", lse[:, :16].contiguous(), "lse must be"),
        ("topk_indices", idx[:32], "topk_indices must be"),
        ("topk_indices", idx.long(), "int32"),
        ("kv", kv.float(), "kv must be bf16"),
        ("kv", kv.view(32, 2, 1, d_qk), r"kv must be \["),
        ("kv", kv[:, :D_V].contiguous().view(4, 16, D_V), r"kv must be \["),
        ("dkv_out", bad_dkv_out, "dkv_out must be"),
        ("dkv_out", torch.zeros(pages.shape, dtype=torch.float32), "shape of kv"),
        # Strided views are taken, except a strided last dimension; dkv_out is written in place.
        ("q", strided_q, "last dimension of q must be contiguous"),
        ("dkv_out", overlapping_rows, "rows that do not overlap"),
        # [4, 16] pages of a 17-row pitch: no single row stride
        (
            "dkv_out",
            torch.zeros((4, 17, d_qk), dtype=torch.float32)[:, :16],
            "dkv_out must be viewable",
            {"kv": pages},
        ),
        ("num_chunks", 0, "num_chunks must be"),
        # 4 GiB of bf16 KV rows (a broadcast view: no memory)
        (
            "kv",
            torch.zeros((1, d_qk), dtype=torch.bfloat16).expand(
                2**32 // (2 * d_qk) + 1, d_qk
            ),
            "under 4 GiB",
        ),
    ]
    failures = []
    for field, value, match, *extra in cases:
        args = {**good, field: value, **(extra[0] if extra else {})}
        try:
            sparse_mla_bwd(**args, softmax_scale=SCALE)
        except ValueError as e:
            if not re.search(match, str(e)):
                failures.append(f"{field}: message {e!r} lacks {match!r}")
            continue
        failures.append(f"{field}: accepted a bad input ({match})")

    pools = 0
    for shape in (pages.shape, (64, 1, 1, d_qk)):
        kv_view = kv.view(shape)
        for dkv_out in (None, torch.zeros(shape, dtype=torch.float32)):
            pools += 1
            try:
                _, dkv, _ = sparse_mla_bwd(
                    **{**good, "kv": kv_view}, softmax_scale=SCALE, dkv_out=dkv_out
                )
            except ValueError as e:
                failures.append(f"kv {tuple(shape)}: rejected a forward pool: {e}")
                continue
            want_dtype = kv.dtype if dkv_out is None else torch.float32
            if dkv.shape != kv_view.shape or dkv.dtype != want_dtype:
                failures.append(
                    f"kv {tuple(shape)}: dkv {tuple(dkv.shape)} {dkv.dtype}, want the "
                    f"shape of kv and {want_dtype}"
                )
    return len(cases) + pools, failures


def check_accumulate():
    c = Case(T=96, H=32, topk=128)
    q, kv, do, sink, idx = make_inputs(c)
    o, lse, _, dkv_ref, _ = run_reference(q, kv, do, sink, idx)
    base = torch.randn((c.T, D_V + c.d_rope), dtype=torch.float32)
    runs = ((False, None), (False, 3), (True, 3))
    failures = []
    for full_fp32, num_chunks in runs:
        acc = base.clone()
        _, dkv, _ = sparse_mla_bwd(
            q,
            kv,
            o,
            do,
            lse,
            idx,
            SCALE,
            dkv_out=acc,
            dkv_full_fp32=full_fp32,
            num_chunks=num_chunks,
        )
        tag = f"fp32={full_fp32} num_chunks={num_chunks}"
        if dkv.data_ptr() != acc.data_ptr():
            failures.append(f"{tag}: the returned dkv is not dkv_out")
        cos = _cos(acc - base, dkv_ref)
        if not cos > COS_TOL:
            failures.append(f"{tag}: dkv cos {cos:.6f} <= {COS_TOL}")
    return len(runs), failures


def check_layouts():
    """Strided views of the inputs must give bitwise the results of dense copies: q and o slices of
    wider rows, a head-major do, lse as an [H, T] transpose, kv and topk_indices slices of wider
    rows, a kv pool with a padded page pitch, dkv_out a column slice of a wider fp32 buffer (also
    as a [nb, block, D] pool). The one-CTA and the two-CTA head counts, 3 chunks (OPUS). Then,
    where sp3 runs (no chunks, a contiguous dkv_out: the rows, the [nb, block, D] pool), the same
    views give its dQ and d_sink bitwise and its dKV within atomics_close."""

    def wider(t, extra):  # the values of t in rows `extra` elements wider
        w = torch.zeros((*t.shape[:-1], t.shape[-1] + extra), dtype=t.dtype)
        w[..., : t.shape[-1]] = t
        return w[..., : t.shape[-1]]

    runs, failures = 0, []
    for H, d_rope in ((32, 64), (96, 64), (128, 0)):
        c = Case(T=96, H=H, topk=100, npool=32, d_rope=d_rope, has_sink=True)
        q, kv, do, sink, idx = make_inputs(c)
        num_kv, d_qk = kv.shape
        # each row at most once in a token's top-k, as from an indexer: the CSR orders a row's
        # repeats within a token by its LDS atomics, so their fp32 sums vary from call to call
        rows = torch.rand((c.T, num_kv)).argsort(1)[:, : c.topk].int()
        idx = torch.where(idx < 0, idx, rows).contiguous()
        o = torch.randn((c.T, H, D_V), dtype=torch.bfloat16)
        lse = torch.rand((c.T, H), dtype=torch.float32) * 4 + 8
        base = torch.randn((num_kv, d_qk), dtype=torch.float32)

        kw = {"qk_rope_head_dim": d_rope, "attn_sink": sink, "num_chunks": 3}
        dense = (q, kv, o, do, lse, idx)
        want = sparse_mla_bwd(*dense, SCALE, **kw)
        want_acc = sparse_mla_bwd(*dense, SCALE, dkv_out=base.clone(), **kw)[1]
        views = (
            wider(q, 64),
            wider(kv, 64),
            wider(o, 64),
            do.transpose(0, 1).contiguous().transpose(0, 1),
            lse.t().contiguous().t(),
            wider(idx, 28),
        )
        pages = kv.view(num_kv // 16, 16, d_qk)
        padded_pool = torch.cat([pages, pages[:, :1]], 1)[:, :16]
        out_rows = wider(base, 32)
        out_pool = wider(base, 32).unflatten(0, (num_kv // 16, 16))
        for tag, kv_view, dkv_out in (
            ("views", views[1], out_rows),
            ("padded pool", padded_pool, out_pool),
        ):
            runs += 1
            args = (views[0], kv_view, *views[2:])
            got = sparse_mla_bwd(*args, SCALE, **kw)
            got_acc = sparse_mla_bwd(*args, SCALE, dkv_out=dkv_out, **kw)[1]
            same = {
                "dq": torch.equal(got[0], want[0]),
                "dkv": torch.equal(got[1].reshape(num_kv, d_qk), want[1]),
                "d_sink": torch.equal(got[2], want[2]),
                "dkv_out": torch.equal(got_acc.reshape(num_kv, d_qk), want_acc),
                "dkv_out pad": not dkv_out._base[..., d_qk:].any(),
            }
            for what, ok in same.items():
                if not ok:
                    failures.append(f"H={H} {tag}: {what} differs from the dense run")
        del kw["num_chunks"]
        if path(*dense, **kw) != "sp3":
            continue
        want = sparse_mla_bwd(*dense, SCALE, **kw)
        want_acc = sparse_mla_bwd(*dense, SCALE, dkv_out=base.clone(), **kw)[1]
        for tag, kv_view, dkv_out in (
            ("sp3 views", views[1], base.clone()),
            ("sp3 padded pool", padded_pool, base.clone().view(pages.shape)),
        ):
            runs += 1
            args = (views[0], kv_view, *views[2:])
            got = sparse_mla_bwd(*args, SCALE, **kw)
            got_acc = sparse_mla_bwd(*args, SCALE, dkv_out=dkv_out, **kw)[1]
            same = {
                "dq": torch.equal(got[0], want[0]),
                "dkv": atomics_close(got[1].reshape(num_kv, d_qk), want[1]),
                "d_sink": torch.equal(got[2], want[2]),
                "dkv_out": atomics_close(got_acc.reshape(num_kv, d_qk), want_acc),
            }
            for what, ok in same.items():
                if not ok:
                    failures.append(f"H={H} {tag}: {what} differs from the dense run")
    return runs, failures


def check_indices():
    """Slots outside [0, num_kv) (num_kv, past it, 2**24 + 7, 2**31 - 1, -2, -2**31) must give
    bitwise the results of -1 in the same slots: the transposition CSR (num_kv 4096) and the rocPRIM one
    (num_kv 90000 > 81600), one-CTA and two-CTA head counts."""
    runs, failures = 0, []
    for H, npool in ((32, 4032), (96, 4032), (32, 89936)):
        c = Case(T=64, H=H, topk=256, npool=npool, has_sink=True)
        q, kv, do, sink, idx = make_inputs(c)
        num_kv = kv.shape[0]
        o = torch.randn((c.T, H, D_V), dtype=torch.bfloat16)
        lse = torch.rand((c.T, H), dtype=torch.float32) * 4 + 8
        bad = torch.tensor(
            [num_kv, num_kv + 12345, 2**24 + 7, 2**31 - 1, -2, -(2**31)],
            dtype=torch.int32,
        )
        pick = torch.rand(idx.shape) < 0.2
        wild = torch.where(pick, bad[torch.randint(0, len(bad), idx.shape)], idx)
        masked = torch.where(pick, torch.full_like(idx, -1), idx)
        runs += 1
        want = sparse_mla_bwd(q, kv, o, do, lse, masked, SCALE, attn_sink=sink)
        got = sparse_mla_bwd(q, kv, o, do, lse, wild, SCALE, attn_sink=sink)
        on_sp3 = path(q, kv, o, do, lse, masked, attn_sink=sink) == "sp3"
        for what, x, y in zip(("dq", "dkv", "d_sink"), got, want):
            if not (
                atomics_close(x, y) if on_sp3 and what == "dkv" else torch.equal(x, y)
            ):
                failures.append(
                    f"H={H} num_kv={num_kv}: {what} differs from the -1 run"
                )
    return runs, failures


def check_chunks():
    """Chunk bounds: the default count for (T, padded top-k) and on the pair path for (lists,
    list entries), near-equal explicit chunks, and the asm kernel 1's bounds at multiples of its
    persistent grid."""
    want = {  # (T, topk): default chunks
        (17408, 2048): 4,
        (8705, 2048): 3,
        (8192, 512): 1,
        (17409, 512): 2,
        (4096, 1024): 1,
        (65280, 64): 1,
        (65281, 64): 2,
    }
    failures = []
    for (T, topk), n in want.items():
        got = len(_chunk_bounds(T, topk, None)) - 1
        if got != n:
            failures.append(f"T={T} topk={topk}: {got} default chunks, want {n}")
    # (lists, list entries, num_kv): GLM-5 CP8 / CP4 / CP1 and Kimi-M CP1 within 52 GiB of
    # workspace, a chunk's q rows within 4 GiB, one pair
    pairs = {
        (8704, 2048, 69632): 1,
        (8704, 4096, 69632): 1,
        (8704, 6144, 69632): 2,
        (6554, 4096, 32768): 1,
        (400000, 64, 69632): 7,
        (2, 64, 69632): 1,
    }
    for (lists, L, num_kv), n in pairs.items():
        plan = _pairs(lists, L, None, ws=functools.partial(_ws_bytes, _ops(), num_kv))
        got = plan and len(plan[2]) - 1
        if got != n:
            failures.append(f"{lists} lists of {L}: {got} pair chunks, want {n}")
    for T, n in ((100, 3), (5, 8)):
        b = _chunk_bounds(T, 64, n)
        sizes = [y - x for x, y in itertools.pairwise(b)]
        if (
            b[0] != 0
            or b[-1] != T
            or len(sizes) != min(n, T)
            or max(sizes) - min(sizes) > 1
        ):
            failures.append(f"T={T} num_chunks={n}: bounds {b}")
    # (items, chunks, cap): bounds on a grid of 256 (GLM-5 CP2's union items), kept where a chunk
    # would pass the cap or get less than a grid
    grid = {
        (8704, 4, 4096): [0, 2304, 4352, 6656, 8704],
        (8704, 4, 2200): [0, 2176, 4352, 6528, 8704],
        (600, 3, 4096): [0, 200, 400, 600],
    }
    for (T, n, cap), b in grid.items():
        got = _aligned(_chunk_bounds(T, 64, n), 256, cap)
        if got != b:
            failures.append(
                f"{T} items in {n} chunks, cap {cap}: bounds {got}, want {b}"
            )
    return len(want) + len(pairs) + len(grid) + 2, failures


def check_dispatch():
    """The backend of each input variant (the op's predicate; nothing runs): on gfx1250 B0 sp3 for
    those it takes and OPUS for the others, OPUS for every one with
    AITER_ENABLE_SPARSE_MLA_BWD_OPUS=1 and on gfx950."""

    def inputs(c):
        q, kv, do, _, idx = make_inputs(c)
        return q, kv, torch.randn_like(do), do, torch.randn(do.shape[:2]), idx

    base = inputs(Case(T=64, H=32, topk=64))
    q, kv, idx = base[0], base[1], base[5]
    acc = torch.zeros(kv.shape, dtype=torch.float32)
    wider = torch.zeros((64, kv.shape[1] + 64), dtype=torch.float32)[:, : kv.shape[1]]
    q_wider = torch.zeros((*q.shape[:2], q.shape[2] + 64), dtype=q.dtype)
    variants = (  # name, arguments, keyword arguments, whether sp3 takes them
        ("as is", base, {}, True),
        ("kv pool", (q, kv.view(4, 16, -1), *base[2:]), {}, True),
        ("strided q", (q_wider[..., : q.shape[2]], *base[1:]), {}, True),
        ("dkv_out", base, {"dkv_out": acc}, True),
        ("H 24, odd T", inputs(Case(T=63, H=24, topk=64)), {}, True),
        ("strided dkv_out", base, {"dkv_out": wider}, False),
        ("dkv_full_fp32", base, {"dkv_out": acc, "dkv_full_fp32": True}, False),
        ("num_chunks", base, {"num_chunks": 1}, False),
        ("broadcast top-k", (*base[:5], idx[:1].expand(64, -1)), {}, False),
        ("no tokens", inputs(Case(T=0, H=32, topk=64, npool=64)), {}, False),
        ("H 128", inputs(Case(T=64, H=128, topk=64)), {}, False),
        ("H 32, odd T", inputs(Case(T=63, H=32, topk=64)), {}, False),
        (
            "rope-free",
            inputs(Case(T=64, H=32, topk=64, d_rope=0)),
            {"qk_rope_head_dim": 0},
            False,
        ),
    )
    on = get_gfx() == "gfx1250" and is_gfx1250_asm_supported()
    env = "AITER_ENABLE_SPARSE_MLA_BWD_OPUS"
    old = os.environ.pop(env, None)
    failures = []
    try:
        for opus in (False, True):
            if opus:
                os.environ[env] = "1"
            for name, args, kw, takes in variants:
                want = "sp3" if takes and on and not opus else "opus"
                got = path(*args, **kw)
                if got != want:
                    failures.append(f"{name} ({env}={int(opus)}): {got}, want {want}")
    finally:
        os.environ.pop(env, None)
        if old is not None:
            os.environ[env] = old
    return 2 * len(variants), failures


def reuse(name, c: Case):
    """sp3 (nothing where case c runs OPUS): four calls with their own q, kv and do on one top-k
    and its prepass, as layers that share an indexer run them, give the dQ and d_sink bits and the
    float32 dKV sums (within atomics_close) of calls that build their own lists; a second build
    gives the same lists; a prepass of another top-k, num_kv or version is refused."""
    q, kv, do, sink, idx = make_inputs(c)
    kw = {
        "kv_lora_rank": D_V,
        "qk_rope_head_dim": c.d_rope,
        "attn_sink": sink,
        "num_chunks": c.num_chunks,
    }
    o, lse = torch.empty_like(do), torch.empty(do.shape[:2])  # their shapes only
    if path(q, kv, o, do, lse, idx, **kw) != "sp3":
        return 0, []
    num_kv = c.T + c.npool
    prepass = sparse_mla_bwd_prepass(idx, c.H, num_kv)
    failures = []
    for layer in range(1, 5):
        q, kv, do, _, _ = make_inputs(c, seed=layer)
        with torch.no_grad():
            o, lse = sparse_mla_ref(
                q.float(), kv.float(), idx, SCALE, kv_lora_rank=D_V, attn_sink=sink
            )
        args = (q, kv, o.bfloat16(), do, lse, idx, SCALE)
        acc, acc_r = (torch.zeros(kv.shape, dtype=torch.float32) for _ in range(2))
        dq, dkv, d_sink = sparse_mla_bwd(*args, **kw, dkv_out=acc)
        dq_r, dkv_r, d_sink_r = sparse_mla_bwd(
            *args, **kw, dkv_out=acc_r, prepass=prepass
        )
        if not torch.equal(dq_r, dq) or (
            sink is not None and not torch.equal(d_sink_r, d_sink)
        ):
            failures.append(f"{name}: layer {layer}: dq or d_sink differs")
        if not atomics_close(dkv_r, dkv):
            failures.append(f"{name}: layer {layer}: dkv differs")

    again = sparse_mla_bwd_prepass(idx, c.H, num_kv)

    def used(rows, lens):
        """A launch's lists up to their lens, all its kernel reads (past it a list is unset)."""
        return (
            rows[torch.arange(rows.shape[1], device=rows.device) < lens[:, None]],
            lens,
        )

    def used_union(union, meta):
        """The pairs' unions up to their last 64-entry block (block 0 at least), all kernel 2
        reads (past it an H = 12 union is unset)."""
        m = meta.long()
        blocks = torch.where(m[:, 3] > 0, m[:, 2] + m[:, 3], m[:, 0]).clamp(min=1)
        return union[
            torch.arange(union.shape[1], device=union.device) < 64 * blocks[:, None]
        ]

    def built(p):
        """The launches that run, their lists (up to lens) and the choice's counts: the lists of
        the other layout are not built."""
        run = [x for x in p.launches if x[4] in (None, int(p.mode[3]))]
        on = p.split is not None and p.mode[3] == sp3._SPLIT[p.num_heads][1]
        split = (*p.split[:2], used_union(*p.split[2:4]), p.split[3]) if on else ()
        return (
            [x[:2] for x in run],
            [t for x in run for t in used(*x[2:4])] + list(split),
            p.mode.cpu(),
        )

    (ka, la, ma), (kb, lb, mb) = built(again), built(prepass)
    if ka != kb or not torch.equal(ma, mb) or not all(map(torch.equal, la, lb)):
        failures.append(f"{name}: a second build gave other lists")

    def refused(p, topk, match):
        try:
            sparse_mla_bwd(*args[:5], topk, SCALE, **kw, prepass=p)
        except ValueError as e:
            return match in str(e)
        return False

    other = sparse_mla_bwd_prepass(idx, c.H, num_kv + 1)
    refusals = [
        refused(other, idx, "num_kv"),
        refused(prepass, idx.clone(), "another topk_indices"),
    ]
    idx.add_(0)  # in place: the values stay, the version moves on
    refusals.append(refused(prepass, idx, "changed in place"))
    if not all(refusals):
        failures.append(f"{name}: a mismatched prepass was accepted: {refusals}")
    return 1, failures


def check_reuse():
    """reuse() of each case of --cases that runs sp3."""
    runs, failures = 0, []
    for name in RUN_CASES:
        n, failed = reuse(name, GRAD_CASES[name])
        runs, failures = runs + n, failures + failed
    return runs, failures


# the split path's choice: as the pre-pass makes it, and with w that forces the split (1) or the
# fused path (0): weights (0, 0, w) at H = 64, split tests (0, 0, 0, w) at H = 32, 16 and 12
SPLIT_RUNS = {"as chosen": None, "forced split": 1.0, "forced fused": 0.0}


def check_split():
    """sp3's split path (AITER_SPARSE_MLA_BWD_SPLIT=1) at H = 64, 32, 16 and 12, the --cases it
    takes: the mode word as the pre-pass picks it and with forced weights, grads with each, and
    reuse with the split forced."""
    runs, failures = 0, []
    switch = "AITER_SPARSE_MLA_BWD_SPLIT"
    for name in RUN_CASES:
        c = GRAD_CASES[name]
        q, kv, do, _, idx = make_inputs(c)
        args = (q, kv, torch.empty_like(do), do, torch.empty(do.shape[:2]), idx)
        kw = {"qk_rope_head_dim": c.d_rope, "num_chunks": c.num_chunks}
        if path(*args, **kw) != "sp3" or not sp3._split(c.T, c.H, c.topk):
            continue
        num_kv = c.T + c.npool
        weights, tests = sp3._SPLIT_WEIGHTS, sp3._split_tests
        old = os.environ.get(switch)
        os.environ[switch] = "1"
        try:
            for how, w in SPLIT_RUNS.items():
                if w is not None:
                    sp3._SPLIT_WEIGHTS = (0.0, 0.0, w)
                    sp3._split_tests = lambda *_, w=w: ((0.0, 0.0, 0.0, w),) * 2
                p = sparse_mla_bwd_prepass(idx, c.H, num_kv)
                mode = int(p.mode[3]) if p.split is not None else None
                aiter.logger.info("split %s/%s: mode %s", how, name, mode)
                runs += 1
                if (
                    mode is None
                    or w is not None
                    and (mode == sp3._SPLIT[c.H][1]) != bool(w)
                ):
                    failures.append(f"{how}/{name}: mode {mode}")
                _, bad = grads(c)
                failures += [f"{how}/{name}: {b}" for b in bad]
                if how == "forced split":
                    failures += reuse(name, c)[1]
        finally:
            sp3._SPLIT_WEIGHTS, sp3._split_tests = weights, tests
            os.environ.pop(switch)
            if old is not None:
                os.environ[switch] = old
    return runs, failures


CHECKS = {
    "reference": check_reference,
    "errors": check_errors,
    "layouts": check_layouts,
    "accumulate": check_accumulate,
    "chunks": check_chunks,
    "indices": check_indices,
    "dispatch": check_dispatch,
    "reuse": check_reuse,
    "split": check_split,
}


@benchmark()
def test_check(check):
    cases, failed = CHECKS[check]()
    torch.cuda.synchronize()
    for f in failed:
        aiter.logger.error("checks %s: %s", check, f)
    return {
        "gfx": get_gfx(),
        "cases": cases,
        "failed": len(failed),
        "result": "FAIL" if failed else "PASS",
        "first failure": failed[0] if failed else "",
    }


# == main ==========================================================================================
def summarize(name, rows):
    df = pd.DataFrame(rows)
    aiter.logger.info("%s summary (markdown):\n%s", name, df.to_markdown(index=False))
    print_json_table(name, df)
    return df


def main():
    if get_gfx() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "sparse_mla_bwd: gfx950 and gfx1250 only, got %s; skipping", get_gfx()
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter, description=__doc__
    )
    parser.add_argument(
        "--modes",
        nargs="*",
        default=["checks", "grads", "perf"],
        choices=["checks", "grads", "perf"],
        help="which tables",
    )
    parser.add_argument(
        "-m",
        "--model",
        nargs="*",
        default=list(PERF_CASES),
        choices=list(PERF_CASES),
        help="perf: the training shapes",
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=list(GRAD_CASES),
        choices=list(GRAD_CASES),
        help="grads, reuse and split: the small shapes",
    )
    parser.add_argument(
        "--checks",
        nargs="*",
        default=list(CHECKS),
        choices=list(CHECKS),
        help="checks: which checks",
    )
    parser.add_argument(
        "--iters", type=int, default=101, help="perf: run_perftest calls"
    )
    parser.add_argument(
        "--num-chunks", type=int, default=None, help="perf: num_chunks (default: auto)"
    )
    parser.add_argument(
        "--stages", action="store_true", help="perf: also time each stage (CUDA events)"
    )
    args = parser.parse_args()
    globals().update(ITERS=args.iters, STAGES=args.stages, RUN_CASES=args.cases)

    failed = False
    if "checks" in args.modes:
        df = summarize(
            "sparse_mla_bwd checks", [test_check(check) for check in args.checks]
        )
        failed |= bool((df["result"] != "PASS").any())
    if "grads" in args.modes:
        df = summarize(
            "sparse_mla_bwd grads", [test_grads(case) for case in args.cases]
        )
        failed |= bool((df["result"] != "PASS").any())
    if "perf" in args.modes:
        df = summarize(
            "sparse_mla_bwd perf",
            [test_perf(m, args.num_chunks) for m in args.model],
        )
        failed |= bool((df["dq cos"] <= COS_TOL).any())
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
