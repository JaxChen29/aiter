# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 asm backend of ``aiter.ops.opus.sparse_mla_bwd``: Q/K 576, V/O 512.

A call runs three steps:

- ODO-512: delta = rowsum(o * do) in fp32.
- The row lists of ``sparse_mla_bwd_prepass``: item i is g tokens, and its list is the sorted
  union of their top-k rows. The 96-row items' lists and the 64-row items' at g = 2 and 4
  then group each chunk of 256 entries by token mask, which the kernels walk faster by more
  than the grouping costs; the 64-row lists at g = 5 and 8, where it cost more than it saved,
  stay plain. The list launches run beside the zero fill of the main kernel's dkv buffers, a
  launch on few workgroups.
- The main kernel: dq and dkv in one pass. A workgroup takes one item, the g * H query rows of
  its tokens in the flattened [T * H] view, and walks its list in tiles of 32 KV rows. Each
  tile's dkv goes out as fp32 atomics: from waves on the first AID's XCCs into dkv, from the
  second AID's into a second buffer. After the kernel the two are added: into ``dkv_out``, or into
  a new tensor of kv's dtype, each sum rounded once. dq stays in registers over the whole list, so
  it is deterministic and does not depend on the order of each token's top-k.

H = 24, 32 and 48 can also run 96-row items, of 4, 3 and 2 tokens, which are cheaper when
neighbouring tokens share most of their rows. The choice stays on the device. A choose launch of
the pre-pass prices both layouts by their items and tiles, the tiles counted on every 64th item,
and writes a mode word; the 96-row items need a 1% lead. The pre-pass then builds only the
chosen layout's lists, and both layouts' main kernels are launched, whose builds check the word
at entry: the other layout's workgroups exit there. So a call never waits for the host. The
96-row items end where a g-token item ends too, and the tokens after them (at most 4) run on
g-token items in a third launch, which overlaps the 96-row one.

H = 64 can also run as two kernels on pairs of tokens, cheaper when neighbouring tokens share
most of their rows. One pre-pass launch builds the fused path's lists, the pairs' layout and the
choice: kernel 1 writes dq and P and dS records for each token's list in the pair layout, and
kernel 2 adds each pair's dkv from the records into the same two buffers, so the merge stays.
Both paths' kernels are launched and gated on the choice's mode word. At H = 32 and 16 the pairs
are of 64-row items, and the choose launch prices them as a third layout, mode word 2 (at H = 16
against the g-token items alone); at H = 16 their layout, built from a row map, is in WORD order
as the fused path's lists. At H = 12 the pairs are of 5-token items (60 of 64 rows, the last pair
short), priced as at H = 16, and their layout comes from the 5-token lists, which the fused path
walks too. The records take T * (TOPK + 64) * 256 bytes at H = 64 (4.7 GB at T = 8,704 and
TOPK = 2,048), T * (2 TOPK + 64) * 128 at H = 32 (9.3 GB at T = 17,408), T * (4 TOPK + 64) * 64
at H = 16 (18.4 GB at T = 34,816) and about T * (5 TOPK + 64) * 51.2 at H = 12 (17.3 GB at
T = 32,768), whenever the shape qualifies.
``AITER_SPARSE_MLA_BWD_SPLIT=0`` turns the split path off.

The lists and the choice depend only on the top-k, H and num_kv. Calls that share a top-k can
build them once with ``sparse_mla_bwd_prepass_asm`` and pass them on.

d_sink comes from delta and lse in torch.
"""

import functools
import math
import os
from typing import NamedTuple

import torch

from ..jit.core import compile_ops
from ..jit.utils.asm_guard import require_gfx1250_asm
from .sparse_mla_bwd_prepass import (
    CHOOSE_KEYS,
    MAX_KEYS,
    SAMPLE,
    list_stride,
    sparse_mla_bwd_choose,
    sparse_mla_bwd_item_pair_prepass,
    sparse_mla_bwd_list_pair_prepass,
    sparse_mla_bwd_merge,
    sparse_mla_bwd_pair_row_prepass,
    sparse_mla_bwd_row_prepass,
    sparse_mla_bwd_zero,
)

_NAME = "sparse_mla_bwd"
# H: (code object in hsa/gfx1250/sparse_mla_bwd/, tokens per item g). An item holds g * H of its
# 64 rows: all of them at H = 8, 16, 32 and 64, 60 at H = 12, 48 at H = 24 and 48. H = 96 runs
# 96-row items.
_KERNELS = {
    8: ("sparse_mla_bwd_d576_g8", 8),
    16: ("sparse_mla_bwd_d576_g4", 4),
    32: ("sparse_mla_bwd_d576_g2", 2),
    64: ("sparse_mla_bwd_d576_single", 1),
    12: ("sparse_mla_bwd_d576_h12", 5),
    24: ("sparse_mla_bwd_d576_h24", 2),
    48: ("sparse_mla_bwd_d576_h48", 1),
    96: ("sparse_mla_bwd_d576_m96", 1),
}
# H: the 96-row items' code object and tokens per item
_M96 = {
    24: ("sparse_mla_bwd_d576_m96_g4", 4),
    32: ("sparse_mla_bwd_d576_m96_g3", 3),
    48: ("sparse_mla_bwd_d576_m96_g2", 2),
}
# H: (clk per 32-row tile, per item) of the 96-row and of the 64-row items. H = 32: fitted to the
# kernels' times on m96_rule.py's 12 sets (Dec 13), the 96-row tile cost refitted to the newer
# builds (Dec 16) and scaled by the M96 builds' kernel gains since (Dec 21): GLM-5 CP4 drift picks
# the 96-row items, also against the split. H = 24 and 48: fitted to whole calls with each mode
# word forced on 18 top-k sets of Kimi-M and Kimi-L each (drift 0.05-0.8, uniform, PIVOT-like,
# local windows, sink and hot rows; Dec 22), each word's time against its tiles as the choose
# launch counts them; at H = 48, whose single tokens hold 64 tiles each, the 64-row tile cost
# scaled as at H = 24 and the 96-row item cost fitted to it
_CLK = {
    24: ((3846, 30237), (3109, 28412)),
    32: ((4366, 37742), (3617, 28412)),
    48: ((3935, 31558), (3058, 28412)),
}
# The 96-row items need a 1% lead: their lists, the 64-row grid launched first and their tail
_KEEP = 1.01
# The builds that check the mode word at entry (hsa/gfx1250/sparse_mla_bwd/README.md)
_GATED = {_KERNELS[h][0] for h in _M96} | {m for m, _ in _M96.values()}
# The split path, H: kernel 1 and the mode word it runs on. At H = 64 the fused path runs the
# single build with the entry gate, and the pairs run split if their union tiles are below 0.69
# times their lists' tiles, where the split leads by 1% in whole calls with each mode word forced
# on 18 GLM-5 CP8 top-k sets (Dec 22).
_SPLIT = {
    64: ("sparse_mla_bwd_d576_single_split", 1),
    32: ("sparse_mla_bwd_d576_g2_split", 2),
    16: ("sparse_mla_bwd_d576_g4_split", 2),
    12: ("sparse_mla_bwd_d576_h12_split", 2),
}
# H: the fused path's build with the entry gate, where _KERNELS' has none
_SPLIT_FUSED = {
    64: "sparse_mla_bwd_d576_single_gated",
    16: "sparse_mla_bwd_d576_g4_gated",
    12: "sparse_mla_bwd_d576_h12_gated",
}
_SPLIT_WEIGHTS = (1.0, 0.69, 0.0)
# H: clk per tile of the 64-row lists (kernel 1), per tile of the pairs' unions (kernel 2) and per
# pair of the split, in _CLK's clk: at H = 32 fitted to back-to-back calls with each mode word
# forced on GLM-5 CP4 drift / PIVOT-like / uniform (Dec 14), the two kernels' shares from their
# times; at H = 16 kernel 1's from the kernels' times (Dec 18), kernel 2's and the pair's from
# whole calls with each mode word forced on 18 GLM-5 CP2 top-k sets (Dec 22); at H = 12 on Kimi-M
# CP1 drift / PIVOT-like / uniform (Dec 21); the split needs a 1% lead
_SPLIT_CLK = {
    32: (1591, 2309, 118083),
    16: (1449, 1982, 100817),
    12: (1517, 2477, 81592),
}
# H: the g-token items' (clk per tile, per item) where no 96-row items are priced (_CLK's 64-row
# ones elsewhere): at H = 16 the fused g4 path's tile cost fitted to whole calls on the 18 GLM-5
# CP2 sets (Dec 22), at H = 12 the fused h12 kernel's on Kimi-M CP1 drift / PIVOT-like / uniform
# (Dec 21), both at the 64-row item cost
_SPLIT_CLK64 = {16: (3202, 28412), 12: (3475, 28412)}
_SPLIT_KEEP = 1.01


class SparseMlaBwdPrepass(NamedTuple):
    """The row lists of one top-k and the main-kernel launches that walk them, for H heads and
    num_kv KV rows. ``launches`` are ``(first token, code object, rows, lens, run_if)``; a
    gated build runs only if ``mode[3]`` equals run_if (None: a build without the gate).
    ``split``: the split path's kernel 1 lists, their lengths, the pairs' union rows and meta
    and the records, which run if ``mode[3]`` is the split's word (``_SPLIT``), or None. It
    holds ``topk_indices``, so no other tensor can take its memory while the lists are in use,
    and the ``_version`` that the tensor had when they were built.
    """

    topk_indices: torch.Tensor
    version: int
    num_heads: int
    num_kv: int
    mode: torch.Tensor
    launches: tuple
    split: tuple | None


@compile_ops(
    "module_sparse_mla_bwd_asm",
    fc_name="sparse_mla_bwd_odo512_asm",
    ffi_type="ctypes",
)
def _odo512_asm(
    o: torch.Tensor, do: torch.Tensor, delta: torch.Tensor, any_order: int
) -> None: ...


@compile_ops(
    "module_sparse_mla_bwd_asm",
    fc_name="sparse_mla_bwd_d576_asm",
    ffi_type="ctypes",
)
def _d576_asm(
    dq: torch.Tensor,
    dkv: torch.Tensor,
    dkv_copy: torch.Tensor,
    q: torch.Tensor,
    kv: torch.Tensor,
    do: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    rows: torch.Tensor,
    lens: torch.Tensor,
    softmax_scale: float,
    kernel: str,
    mode: torch.Tensor,
    run_if: int,
    any_order: int,
    n_wg: int,
) -> None: ...


@compile_ops(
    "module_sparse_mla_bwd_split",
    fc_name="sparse_mla_bwd_split_dkv",
    ffi_type="ctypes",
)
def _split_dkv(
    q: torch.Tensor,
    do: torch.Tensor,
    p: torch.Tensor,
    ds: torch.Tensor,
    uni: torch.Tensor,
    dkv: torch.Tensor,
    dkv_copy: torch.Tensor,
    meta: torch.Tensor,
    mode: torch.Tensor,
    run_if: int,
    list_rows: int,
) -> None: ...


@functools.cache
def _n_wg(device):
    """Kernel 1's persistent workgroups: one a CU, a multiple of the 8 XCDs."""
    return torch.cuda.get_device_properties(device).multi_processor_count // 8 * 8


@functools.cache
def _no_choice(device):
    """The mode of calls without a choice: word 0, which their gated builds run on."""
    return torch.zeros(4, dtype=torch.int32, device=device)


def _weights(T, first, g, g96, H):
    """(wa, wb, bias) of the choose launch: the 96-row items run if _KEEP times their cost,
    items x clk per item + tiles x clk per tile, is below the g-token items' cost, that is if
    wa * tiles96 < wb * tiles64 + bias in the tiles of every 64th item."""
    (c96t, c96i), (c64t, c64i) = _CLK[H]
    items96, items64, tail = first // g96, first // g, -(-(T - first) // g)
    s96 = items96 / -(-items96 // SAMPLE)  # tiles per sampled tile
    s64 = items64 / -(-items64 // SAMPLE)
    st = s64 * tail / items64  # the tail's tiles per sampled 64-row tile
    wa = _KEEP * c96t * s96
    wb = c64t * (s64 + st - _KEEP * st)
    bias = c64i * (items64 + tail) - _KEEP * (c96i * items96 + c64i * tail)
    return wa, wb, bias


def _split_tests(T, first, g, g96, H):
    """The choose launch's split tests: the pairs of g-token items run split if _SPLIT_KEEP times
    their cost, list tiles x clk + union tiles x clk + pairs x clk, is below that of the layout
    picked (_weights): (x, y, z, w) of x tiles96 + z union tiles < y tiles64 + w against the
    64-row items, then against the 96-row ones (none at H = 16: g96 = 0, first = T)."""
    (c96t, c96i), (c64t, c64i) = _CLK[H] if g96 else ((0, 0), _SPLIT_CLK64[H])
    k1, k2, kp = _SPLIT_CLK[H]
    # whole items and pairs but at H = 12, whose last item and pair may be short
    items64, tail = -(-first // g), -(-(T - first) // g)
    items96 = first // g96 if g96 else 0
    pairs = -(-T // (2 * g))
    s96 = items96 / -(-items96 // SAMPLE) if g96 else 0.0
    s64 = items64 / -(-items64 // SAMPLE)
    st = s64 * tail / items64
    su = pairs / -(-first // (2 * g * SAMPLE))  # union tiles per sampled tile
    y, z, w = (
        _SPLIT_KEEP * k1 * (s64 + st),
        _SPLIT_KEEP * k2 * su,
        _SPLIT_KEEP * kp * pairs,
    )
    return (
        (0.0, c64t * (s64 + st) - y, z, c64i * (items64 + tail) - w),
        (-c96t * s96, c64t * st - y, z, c96i * items96 + c64i * tail - w),
    )


def _split(T, H, K):
    """Whether the call runs the split path: not switched off, kernel 1's lists of whole 64-row
    blocks, and at H = 64 an even T and records below 4 GiB, at H = 32 and 16 whole pairs of items
    of at most MAX_KEYS keys, at H = 12 pairs (the last one may be short) of at most CHOOSE_KEYS
    keys."""
    if os.environ.get("AITER_SPARSE_MLA_BWD_SPLIT") == "0" or H not in _SPLIT:
        return False
    g = _KERNELS[H][1]
    L1 = list_stride(g, K) + 64
    if H == 12:
        return L1 % 64 == 0 and 2 * g * K <= CHOOSE_KEYS
    fits = T * L1 * 128 < 1 << 32 if g == 1 else 2 * g * K <= MAX_KEYS
    return T % (2 * g) == 0 and L1 % 64 == 0 and fits


def _plan(topk_indices, H, g, num_kv, odo=None):
    """(mode, launches, split) of a SparseMlaBwdPrepass. A call that builds its own lists
    passes ``odo``, which launches ODO-512 (any-order if its argument is True) and then the
    zero fill of the call's dkv buffers, in order on few workgroups: the list launches after it
    are any-order, so they run beside the fill."""
    T, K = topk_indices.shape
    beside = odo is not None
    split = _split(T, H, K)
    if split and H == 64:
        # the choice's counter is zeroed first, and ODO overlaps that fill
        acc = torch.zeros(6, dtype=torch.int32, device=topk_indices.device)
        if odo:
            odo(True)
        records = torch.empty(
            (2, T, list_stride(1, K) + 64, 64),
            dtype=torch.bfloat16,
            device=topk_indices.device,
        )
        (rows, lens, _), lists, acc = sparse_mla_bwd_pair_row_prepass(
            topk_indices, num_kv, _SPLIT_WEIGHTS, records, acc, beside
        )
        return acc, ((0, _SPLIT_FUSED[H], rows, lens, 0),), (*lists, records)
    if split and H in (16, 12):
        # no 96-row items: the choose launch prices the pairs against the g-token items alone,
        # and the fused path runs the g-token build with the entry gate on mode word 0
        tests = (2 * g, *_split_tests(T, T, g, 0, H))
        mode = sparse_mla_bwd_choose(topk_indices, 0, g, num_kv, (0.0,) * 3, tests)
        if odo:  # overlaps the choose launch
            odo(True)
        if H == 12:
            # the split's layout comes from the g-token lists, which both paths take
            rows, lens, _ = sparse_mla_bwd_row_prepass(
                topk_indices, g, num_kv, any_order=beside
            )
            split = _split_lists(topk_indices, H, g, num_kv, mode, beside, (rows, lens))
            return mode, ((0, _SPLIT_FUSED[H], rows, lens, 0),), split
        # the split's pre-pass first: the g-token one, which then exits on every workgroup,
        # would hold back its start (an any-order launch starts once the one before it is
        # dispatched)
        split = _split_lists(topk_indices, H, g, num_kv, mode, beside)
        rows, lens, _ = sparse_mla_bwd_row_prepass(
            topk_indices, g, num_kv, True, (mode[3:], 0, T // g), beside
        )
        return mode, ((0, _SPLIT_FUSED[H], rows, lens, 0),), split
    kernel = _KERNELS[H][0]
    m96, g96 = _M96.get(H, (None, 1))
    # M96's whole items, up to a token where a 64-row item ends too
    first = T - T % math.lcm(g, g96) if m96 and g96 * K <= MAX_KEYS else 0
    chunked = g in (2, 4)
    if not first:
        if odo:
            odo(False)
        rows, lens, _ = sparse_mla_bwd_row_prepass(
            topk_indices, g, num_kv, chunked, any_order=beside
        )
        run_if = 0 if kernel in _GATED else None
        return _no_choice(topk_indices.device), ((0, kernel, rows, lens, run_if),), None
    head = topk_indices[:first]
    tests = (2 * g, *_split_tests(T, first, g, g96, H)) if split else None
    mode = sparse_mla_bwd_choose(
        head, g96, g, num_kv, _weights(T, first, g, g96, H), tests
    )
    if odo:  # overlaps the choose launch
        odo(True)
    n96, n64 = first // g96, first // g
    gate96 = (mode[3:], 1, n96)
    # the 96-row lists first where no tail follows them: the 64-row launch, which then exits
    # on every workgroup, would hold back their start (an any-order launch starts once the
    # one before it is dispatched); with a tail the 64-row launch builds it, and goes first.
    # The first launch after the choice is in order unless the zero fill (beside) is.
    if first == T:
        lists96 = sparse_mla_bwd_row_prepass(
            head, g96, num_kv, True, gate=gate96, any_order=beside
        )
    # the 64-row items past the 96-row ones are built either way: they are the tail
    rows, lens, _ = sparse_mla_bwd_row_prepass(
        topk_indices, g, num_kv, chunked, (mode[3:], 0, n64), beside
    )
    if first < T:
        lists96 = sparse_mla_bwd_row_prepass(
            head, g96, num_kv, True, gate=gate96, any_order=True
        )
    if split:
        split = _split_lists(topk_indices, H, g, num_kv, mode, beside)
    tail = [(first, kernel, rows[n64:], lens[n64:], 1)] if first < T else []
    launches = ((0, kernel, rows, lens, 0), *tail, (0, m96, *lists96[:2], 1))
    return mode, launches, split or None


def _split_lists(topk_indices, H, g, num_kv, mode, beside, lists=None):
    """The split's records and the layout of pairs of g-token items, built if the mode word is the
    split's: (rows1, lens1, union, meta, records). The item-pair pre-pass builds it, at H = 16 in
    WORD order, or, given the g-token ``lists`` (H = 12), the list pair pre-pass after them.
    """
    T, K = topk_indices.shape
    records = torch.empty(
        (2, 2 * -(-T // (2 * g)), list_stride(g, K) + 64, 64),
        dtype=torch.bfloat16,
        device=topk_indices.device,
    )
    gate = (mode[3:], _SPLIT[H][1])
    if lists is not None:
        out = sparse_mla_bwd_list_pair_prepass(*lists, records, gate)
    else:
        out = sparse_mla_bwd_item_pair_prepass(
            topk_indices, num_kv, records, gate, beside, it=g, chunked=H == 16
        )
    return (*out, records)


def supports(T, H, TOPK, num_kv):
    """Whether the kernels take T tokens of H heads, a top-k of TOPK and num_kv KV rows (Q/K 576,
    V/O 512; the op's checks bound TOPK at 2048, so g * TOPK <= MAX_KEYS): T > 0, H in _KERNELS, T a
    multiple of g at H = 8, 16 and 32 (the H = 12 and 24 kernels bound their rows at T * H; the
    union kernels read whole items), and q, dkv and the row lists below 4 GiB (the kernels address
    them with 32-bit offsets)."""
    if H not in _KERNELS:
        return False
    g = _KERNELS[H][1]
    return (
        T > 0
        and not (T % g and H in (8, 16, 32))
        and -(-T // g) * list_stride(g, TOPK) * 4 < 1 << 32
        and max(T * H * 1152, num_kv * 2304) < 1 << 32
    )


def _prepass(topk_indices, H, g, num_kv, odo=None):
    plan = _plan(topk_indices, H, g, num_kv, odo)
    return SparseMlaBwdPrepass(topk_indices, topk_indices._version, H, num_kv, *plan)


def sparse_mla_bwd_prepass_asm(topk_indices, num_heads, num_kv):
    """The ``SparseMlaBwdPrepass`` of calls with this top-k, H and num_kv, for inputs the
    checks of ``sparse_mla_bwd_prepass`` passed."""
    require_gfx1250_asm(_NAME)
    T, TOPK = topk_indices.shape
    if not supports(T, num_heads, TOPK, num_kv):
        raise NotImplementedError(
            f"{_NAME} on gfx1250: the kernels don't take T = {T}, H = {num_heads}, "
            f"TOPK = {TOPK} and num_kv = {num_kv}"
        )
    return _prepass(topk_indices, num_heads, _KERNELS[num_heads][1], num_kv)


def _fingerprint(t):
    return t.data_ptr(), t.shape, t.stride(), t.device


def _check_prepass(p, topk_indices, H, num_kv):
    """Raise unless ``p`` was built from this top-k, unchanged since, for H and num_kv."""
    if _fingerprint(p.topk_indices) != _fingerprint(topk_indices):
        raise ValueError(
            f"{_NAME}: prepass was built from another topk_indices; build one from this "
            "call's with sparse_mla_bwd_prepass"
        )
    if topk_indices._version != p.version:
        raise ValueError(
            f"{_NAME}: topk_indices changed in place after its prepass was built; build "
            "the prepass again"
        )
    if (p.num_heads, p.num_kv) != (H, num_kv):
        raise ValueError(
            f"{_NAME}: prepass is for H = {p.num_heads} and num_kv = {p.num_kv}, the call "
            f"has H = {H} and num_kv = {num_kv}"
        )


def sparse_mla_bwd_asm(
    q,
    kv,
    o,
    do,
    lse,
    topk_indices,
    softmax_scale,
    attn_sink=None,
    dkv_out=None,
    prepass=None,
):
    """``sparse_mla_bwd`` on gfx1250, for inputs its checks and ``supports`` passed: kv of
    num_kv rows of 576 in any of the op's pool shapes, dkv_out None or contiguous."""
    require_gfx1250_asm(_NAME)
    H, num_kv = q.shape[1], kv.numel() // 576
    if prepass is None:
        g = _KERNELS[H][1]
    else:
        _check_prepass(prepass, topk_indices, H, num_kv)

    q, o, do, lse = (t.contiguous() for t in (q, o, do, lse))
    kv2 = kv.reshape(num_kv, 576).contiguous()
    delta = torch.empty_like(lse)
    # Without dkv_out both buffers are the call's, zeroed in one fill, and their sum, rounded to
    # kv's dtype, goes to a new tensor: an in-place sum's plain stores into lines that the other
    # AID's atomics left dirty are slow.
    if dkv_out is None:
        zeroed = torch.empty((2, num_kv, 576), dtype=torch.float32, device=kv.device)
        dkv, dkv_copy = zeroed
    else:
        dkv = dkv_out.view(num_kv, 576)
        dkv_copy = zeroed = torch.empty_like(dkv)
    if prepass is None:

        def odo(any_order):
            _odo512_asm(o, do, delta, any_order)
            sparse_mla_bwd_zero(zeroed)

        prepass = _prepass(topk_indices, H, g, num_kv, odo)
    else:
        _odo512_asm(o, do, delta, False)
        zeroed.zero_()
    dq = torch.empty_like(q)

    def launch(first, kernel, rows, lens, run_if, any_order):
        dq_, q_, do_, lse_, delta_ = (t[first:] for t in (dq, q, do, lse, delta))
        _d576_asm(
            dq_,
            dkv,
            dkv_copy,
            q_,
            kv2,
            do_,
            lse_,
            delta_,
            rows,
            lens,
            softmax_scale,
            kernel,
            prepass.mode[3:],
            -1 if run_if is None else run_if,
            any_order,
            0,
        )

    # The launches after the first may start before the ones before them end: the tail's few
    # 64-row items overlap the 96-row ones, and the 96-row workgroups that exit at once fill the
    # 64-row items' last ones. The merge after them waits for all.
    for i, x in enumerate(prepass.launches):
        launch(*x, i > 0)
    if prepass.split is not None:
        rows1, lens1, union, meta, records = prepass.split
        kernel1, run_if = _SPLIT[H]
        mode = prepass.mode[3:]
        _d576_asm(
            dq,
            records[0],
            records[1],
            q,
            kv2,
            do,
            lse,
            delta,
            rows1,
            lens1,
            softmax_scale,
            kernel1,
            mode,
            run_if,
            1,
            _n_wg(q.device),
        )
        _split_dkv(
            q,
            do,
            records[0],
            records[1],
            union,
            dkv,
            dkv_copy,
            meta,
            mode,
            run_if,
            _KERNELS[H][1] * H,
        )
    if dkv_out is None:
        dkv_out = torch.empty(kv.shape, dtype=kv.dtype, device=kv.device)
        sparse_mla_bwd_merge(dkv, dkv_copy, dkv_out)
    else:
        dkv.add_(dkv_copy)
    d_sink = None
    if attn_sink is not None:
        d_sink = -(torch.exp(attn_sink - lse) * delta).sum(0)
    return dq, dkv_out, d_sink
