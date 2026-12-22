# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Row pre-pass of the sparse MLA backward: the g-token union lists its main kernel walks.

Item i holds tokens g*i .. g*i + g - 1 of ``topk_indices`` (the last item may be short), so a
main-kernel work item of 64 or 96 query rows covers g tokens of H heads. A slot is valid when it
holds a row in [0, num_kv); -1 and any other value are masked.

``rows`` [ceil(T / g), L] int32, L = g * TOPK rounded up to 32. Each entry is
``row | mask << 24``: the KV row in bits 0-23, and bit 24 + t set when token t of the item selects
the row. The (row, t) keys of the item's valid slots are sorted by row, then t; a key joins the
previous key's entry when it is the same row of another token, otherwise it starts a new entry.
So rows ascend, every real entry has a nonzero mask, and a row that a token selects twice stays
two entries. With ``chunked``, each chunk of 256 entries is then sorted stably by mask, masks
ascending, so the entries of a mask sit together and rows ascend within them. Entries past the
union up to ``lens`` are pads: the row of entry 0 (row 0 for an empty item) with mask 0.
``lens`` [ceil(T / g)] int32 is the entry count rounded up to 32, 0 for an empty item: the main
kernel stops item i after tile lens[i] / 32 - 1, its last valid tile, and reads no entry past it,
so at g >= 2 the list past lens[i] is left unset (at g = 1 pads fill it). ``counts`` [T]
int32 is each token's number of valid slots (at g = 1, lens[i] = counts[i] rounded up to 32).

``sparse_mla_bwd_choose`` prices two groupings on the device: it counts the distinct rows of every
64th item of each, in tiles of 32 (the item's list entries when no token selects a row twice), and
writes a mode word, which a gated pre-pass and the main kernels read, so the 96-or-64 choice needs
no copy to the host.

``sparse_mla_bwd_pair_row_prepass`` sorts tokens 2p (a) and 2p + 1 (b) as items of 2 and, in the
same launch, writes both tokens' g = 1 lists (a token's entries are its bit's), the split path's
group layout and the choice between them. The layout follows the union: a's own entries (mask 1),
the shared ones (mask 3) and b's own (mask 2), rows ascending within each; a's kernel 1 list holds
its union blocks of 64 rows from block 0, b's from block b0 = A // 64 (A: a's own entries) with its
slots before them masked. The slots past a list's entries repeat the pair's first shared row (else
the list's entry 0 row) with mask 0, and ``meta`` holds each pair's (a_blk, 0, b0, b_blk). Where no
token selects a row twice, this is the harness's layout, whose shared entries pair each row's k-th
slot in b with its k-th in a.

``sparse_mla_bwd_item_pair_prepass`` builds the same layout for pairs of items of it = 2 (H = 32)
or 4 (H = 16) tokens: items 2p (a, tokens 2 it p .. 2 it p + it - 1) and 2p + 1 (b) as items of
2 it, an entry a's own when only a's tokens hold it, b's when only b's, shared when both; kernel
1's entries carry their item's token mask. Their g = it lists come from the row pre-pass. With
``chunked`` the layout is in WORD order: each class's entries in chunks of 256 from its first,
sorted stably by the mask of the item whose list they start in (a's in a's own and the shared
entries, b's in b's own), masks ascending, as the row pre-pass chunks the fused path's lists.

``sparse_mla_bwd_list_pair_prepass`` builds it at H = 12, whose pairs of 5-token items hold more
tokens than a key or an entry's mask can, from the items' plain lists: lists 2p (a) and 2p + 1 (b,
empty past the last), a's k-th entry of a row shared with b's k-th entry of that row if b has one
(the harness's pairing, also where a token selects a row twice), kernel 1's entries keeping their
own item's mask. Its unions are written up to the end of their last 64-entry block, all kernel 2
reads.

``sparse_mla_bwd_zero`` zeroes a buffer on few workgroups, so that list launches after it with
``any_order`` run beside it: a call zeroes its dkv buffers so. ``sparse_mla_bwd_merge`` adds them
into a bf16 dKV at the call's end, each sum rounded once.
"""

import functools

import torch

from ..jit.core import compile_ops

ROW_BITS = 24
MAX_KEYS = 16384  # g * TOPK of one item
CHOOSE_KEYS = 20480  # g_c * TOPK of the choose launch's third grouping (H = 12's pairs)
SAMPLE = 64  # sparse_mla_bwd_choose takes every 64th item


@compile_ops(
    "module_sparse_mla_bwd_prepass",
    fc_name="sparse_mla_bwd_row_prepass",
    ffi_type="ctypes",
)
def _row_prepass(
    topk: int,
    rows: int,
    lens: int,
    counts: int,
    num_tokens: int,
    topk_k: int,
    topk_stride: int,
    g: int,
    num_kv: int,
    list_stride: int,
    chunked: int,
    mode: int,
    run_if: int,
    always_from: int,
    any_order: int,
) -> None: ...


@compile_ops(
    "module_sparse_mla_bwd_prepass",
    fc_name="sparse_mla_bwd_choose",
    ffi_type="ctypes",
)
def _choose(
    topk: int,
    acc: int,
    num_tokens: int,
    topk_k: int,
    topk_stride: int,
    g: int,
    g_b: int,
    g_c: int,
    num_kv: int,
    wa: float,
    wb: float,
    bias: float,
    sx0: float,
    sy0: float,
    sz0: float,
    sw0: float,
    sx1: float,
    sy1: float,
    sz1: float,
    sw1: float,
) -> None: ...


@compile_ops(
    "module_sparse_mla_bwd_prepass",
    fc_name="sparse_mla_bwd_pair_row_prepass",
    ffi_type="ctypes",
)
def _pair_row_prepass(
    topk: int,
    rows: int,
    lens: int,
    counts: int,
    rows1: int,
    lens1: int,
    uni: int,
    meta: int,
    acc: int,
    rec_p: int,
    rec_ds: int,
    num_tokens: int,
    topk_k: int,
    topk_stride: int,
    num_kv: int,
    list_stride: int,
    union_stride: int,
    wa: float,
    wb: float,
    bias: float,
    any_order: int,
) -> None: ...


@compile_ops(
    "module_sparse_mla_bwd_prepass",
    fc_name="sparse_mla_bwd_item_pair_prepass",
    ffi_type="ctypes",
)
def _item_pair_prepass(
    topk: int,
    rows1: int,
    lens1: int,
    uni: int,
    meta: int,
    rec_p: int,
    rec_ds: int,
    mode: int,
    run_if: int,
    num_tokens: int,
    topk_k: int,
    topk_stride: int,
    num_kv: int,
    list_stride: int,
    union_stride: int,
    it: int,
    chunked: int,
    any_order: int,
) -> None: ...


@compile_ops(
    "module_sparse_mla_bwd_prepass",
    fc_name="sparse_mla_bwd_list_pair_prepass",
    ffi_type="ctypes",
)
def _list_pair_prepass(
    rows: int,
    lens: int,
    rows1: int,
    lens1: int,
    uni: int,
    meta: int,
    rec_p: int,
    rec_ds: int,
    mode: int,
    run_if: int,
    n_items: int,
    list_stride: int,
    union_stride: int,
) -> None: ...


@compile_ops(
    "module_sparse_mla_bwd_prepass",
    fc_name="sparse_mla_bwd_zero",
    ffi_type="ctypes",
)
def _zero(p: int, n_bytes: int, n_wg: int) -> None: ...


@compile_ops(
    "module_sparse_mla_bwd_prepass",
    fc_name="sparse_mla_bwd_merge",
    ffi_type="ctypes",
)
def _merge(a: int, b: int, out: int, n: int) -> None: ...


def list_stride(g: int, topk: int) -> int:
    """Entries per item: g * topk rounded up to a whole 32-row tile."""
    return -(-(g * topk) // 32) * 32


def pair_union_stride(list_stride: int) -> int:
    """Union entries a pair: 2 * list_stride, a whole number of segments of 64 * seg rows,
    seg = ceil(2 * list_stride / 2048), as kernel 2 takes them."""
    seg = -(-2 * list_stride // 2048)
    return -(-2 * list_stride // (64 * seg)) * 64 * seg


def _check(topk_indices, g, num_kv):
    if topk_indices.dtype != torch.int32 or topk_indices.ndim != 2:
        raise ValueError(
            f"topk_indices must be [T, TOPK] int32, got {tuple(topk_indices.shape)} "
            f"{topk_indices.dtype}"
        )
    if topk_indices.shape[1] > 1 and topk_indices.stride(1) != 1:
        raise ValueError("topk_indices must have a contiguous last dimension")
    if not 1 <= g <= 8:
        raise ValueError(f"g must be 1..8, got {g}")
    if not 1 <= num_kv <= 1 << ROW_BITS:
        raise ValueError(f"num_kv must be 1..2**24, got {num_kv}")
    if g * topk_indices.shape[1] > MAX_KEYS:
        raise NotImplementedError(
            f"g * TOPK must be at most {MAX_KEYS}, got {g * topk_indices.shape[1]}"
        )


def sparse_mla_bwd_row_prepass(
    topk_indices, g, num_kv, chunked=False, gate=None, any_order=False
):
    """``(rows, lens, counts)`` of the module docstring, on the device of ``topk_indices``.
    With ``gate = (mode, run_if, always_from)``, item i is built only if ``mode[0] == run_if``
    or i >= always_from; the other items' rows, lens and counts are left unset. With
    ``any_order`` the launch may start before the stream's previous kernel ends."""
    _check(topk_indices, g, num_kv)
    T, K = topk_indices.shape
    n_items = -(-T // g)
    dev = topk_indices.device
    rows = torch.empty((n_items, list_stride(g, K)), dtype=torch.int32, device=dev)
    lens = torch.empty(n_items, dtype=torch.int32, device=dev)
    counts = torch.empty(T, dtype=torch.int32, device=dev)
    mode, run_if, always_from = gate or (None, 0, 0)
    if T:
        _row_prepass(
            topk_indices.data_ptr(),
            rows.data_ptr(),
            lens.data_ptr(),
            counts.data_ptr(),
            T,
            K,
            topk_indices.stride(0),
            g,
            num_kv,
            rows.shape[1],
            int(chunked),
            0 if mode is None else mode.data_ptr(),
            run_if,
            always_from,
            int(any_order),
        )
    return rows, lens, counts


@functools.cache
def _cus(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def sparse_mla_bwd_zero(t):
    """Zeroes ``t`` (contiguous, 16-byte aligned, a multiple of 16 bytes) on one workgroup a CU,
    in order: list launches after it with ``any_order`` run beside it."""
    _zero(t.data_ptr(), t.numel() * t.element_size(), _cus(t.device))


def sparse_mla_bwd_merge(a, b, out):
    """``out`` = a + b in fp32, rounded once to bf16, to nearest even: ``a`` and ``b`` contiguous
    fp32, ``out`` contiguous bf16, as many elements, a multiple of 4."""
    _merge(a.data_ptr(), b.data_ptr(), out.data_ptr(), a.numel())


def sparse_mla_bwd_pair_row_prepass(
    topk_indices, num_kv, weights, records=None, acc=None, any_order=False
):
    """The pairs of ``topk_indices`` (an even T): ``(rows, lens, counts)``, the tokens' g = 1 lists
    as ``sparse_mla_bwd_row_prepass`` builds them; ``(rows1, lens1, union, meta)``, the group
    layout of the module docstring, rows1 [T, L + 64] and union [T / 2, pair_union_stride(L)] (-1
    past each union); and ``acc`` [6], the pairs' union tiles of 32, the lists' tiles, the pairs,
    the mode word ``wa * union tiles < wb * list tiles + bias`` (fp32, ``weights = (wa, wb,
    bias)``), then the launch's counter: a new one, or ``acc`` if given (zeroed). ``records``
    [2, T, L + 64, 64] bf16, kernel 1's P and dS records, gets zeros in the tile past each list's
    last where kernel 2 would read it: the tile after an odd number of whole or partial 32-slot
    tiles. With ``any_order`` the launch may start before the stream's previous kernel ends.
    """
    _check(topk_indices, 2, num_kv)
    T, K = topk_indices.shape
    if T % 2:
        raise ValueError(f"the pair pre-pass needs an even number of tokens, got {T}")
    L = list_stride(1, K)
    i32 = {"dtype": torch.int32, "device": topk_indices.device}
    g1 = (torch.empty((T, L), **i32), torch.empty(T, **i32), torch.empty(T, **i32))
    union = torch.empty((T // 2, pair_union_stride(L)), **i32)
    lens1, meta = torch.empty(T, **i32), torch.empty((T // 2, 4), **i32)
    rows1 = torch.empty((T, L + 64), **i32)
    acc = torch.zeros(6, **i32) if acc is None else acc
    if T:
        _pair_row_prepass(
            topk_indices.data_ptr(),
            *(x.data_ptr() for x in (*g1, rows1, lens1, union, meta, acc)),
            *(
                (0, 0)
                if records is None
                else (records[0].data_ptr(), records[1].data_ptr())
            ),
            T,
            K,
            topk_indices.stride(0),
            num_kv,
            L,
            union.shape[1],
            *weights,
            int(any_order),
        )
    return g1, (rows1, lens1, union, meta), acc


def sparse_mla_bwd_item_pair_prepass(
    topk_indices, num_kv, records=None, gate=None, any_order=False, it=2, chunked=False
):
    """The group layout of pairs of items of ``it`` = 2 or 4 tokens, items 2p and 2p + 1 of
    ``topk_indices`` (T a multiple of 2 it), as for pairs of tokens: ``(rows1, lens1, union,
    meta)``, rows1 [T / it, L + 64] with kernel 1's entries row | the item's token mask << 24, L =
    it TOPK rounded up to 32, and union [T / (2 it), pair_union_stride(L)] (-1 past each union),
    in WORD order with ``chunked``. ``records`` [2, T / it, L + 64, 64] bf16 gets zeros as in
    ``sparse_mla_bwd_pair_row_prepass``. With ``gate = (mode, run_if)`` the pairs are built only
    if ``mode[0] == run_if`` (the outputs are unset otherwise). With ``any_order`` the launch may
    start before the stream's previous kernel ends.
    """
    if it not in (2, 4):
        raise ValueError(f"pairs of items of 2 or 4 tokens, got {it}")
    _check(topk_indices, 2 * it, num_kv)
    T, K = topk_indices.shape
    if T % (2 * it):
        raise ValueError(
            f"pairs of {it}-token items need a multiple of {2 * it} tokens, got {T}"
        )
    L = list_stride(it, K)
    i32 = {"dtype": torch.int32, "device": topk_indices.device}
    rows1, lens1 = torch.empty((T // it, L + 64), **i32), torch.empty(T // it, **i32)
    union = torch.empty((T // (2 * it), pair_union_stride(L)), **i32)
    meta = torch.empty((T // (2 * it), 4), **i32)
    mode, run_if = gate or (None, 0)
    if T:
        _item_pair_prepass(
            topk_indices.data_ptr(),
            *(x.data_ptr() for x in (rows1, lens1, union, meta)),
            *(
                (0, 0)
                if records is None
                else (records[0].data_ptr(), records[1].data_ptr())
            ),
            0 if mode is None else mode.data_ptr(),
            run_if,
            T,
            K,
            topk_indices.stride(0),
            num_kv,
            L,
            union.shape[1],
            it,
            int(chunked),
            int(any_order),
        )
    return rows1, lens1, union, meta


def sparse_mla_bwd_list_pair_prepass(rows, lens, records=None, gate=None):
    """The group layout of pairs of the plain lists ``rows`` [n, L] / ``lens`` [n] of
    ``sparse_mla_bwd_row_prepass`` (g <= 6, unchunked): lists 2p (a) and 2p + 1 (b, empty past n),
    a's k-th entry of a row shared with b's k-th entry of that row if b has one, as ``(rows1,
    lens1, union, meta)`` of ``sparse_mla_bwd_item_pair_prepass``, rows1 [2 P, L + 64] with
    kernel 1's entries row | their item's mask << 24 and union [P, pair_union_stride(L)], P =
    ceil(n / 2) pairs; each union is -1 past its entries up to the end of its last 64-entry block
    (block 0 at least), all kernel 2 reads, and unset past that. ``records`` [2, 2 P, L + 64, 64]
    bf16 gets zeros as in ``sparse_mla_bwd_pair_row_prepass``. With ``gate = (mode, run_if)`` the
    pairs are built only if ``mode[0] == run_if``. The launch runs in order: it reads the lists.
    """
    n, L = rows.shape
    if n == 0:
        raise ValueError("the list pair pre-pass needs one list or more")
    P = -(-n // 2)
    i32 = {"dtype": torch.int32, "device": rows.device}
    rows1, lens1 = torch.empty((2 * P, L + 64), **i32), torch.empty(2 * P, **i32)
    union = torch.empty((P, pair_union_stride(L)), **i32)
    meta = torch.empty((P, 4), **i32)
    mode, run_if = gate or (None, 0)
    _list_pair_prepass(
        rows.data_ptr(),
        lens.data_ptr(),
        *(x.data_ptr() for x in (rows1, lens1, union, meta)),
        *(
            (0, 0)
            if records is None
            else (records[0].data_ptr(), records[1].data_ptr())
        ),
        0 if mode is None else mode.data_ptr(),
        run_if,
        n,
        L,
        union.shape[1],
    )
    return rows1, lens1, union, meta


def _pair_layout_ref(unions, it, L, dev, chunked=False):
    """The group layout of each pair's union entries (row | mask << 24, non-negative; item a's
    tokens the mask's first ``it`` bits, b's the next), in WORD order with ``chunked``: kernel 1's
    lists, their lengths, the union rows, the meta, and the union and list tiles."""
    one, lo = 1 << ROW_BITS, (1 << it) - 1
    L1, U = L + 64, pair_union_stride(L)
    rows1, lens1, union, meta, tiles = [], [], [], [], [0, 0]
    for e in unions:
        m, r = e >> ROW_BITS, e & (one - 1)
        ma, mb = m & lo, m >> it
        cls = [(ma > 0) & (mb == 0), (ma > 0) & (mb > 0), (ma == 0) & (mb > 0)]
        at = torch.cat([c.nonzero().flatten() for c in cls])
        u, ua, ub = r[at], ma[at], mb[at]
        A, S, B = (int(c.sum()) for c in cls)
        if chunked:
            c = torch.cat(
                [torch.full((n,), k, device=u.device) for k, n in enumerate((A, S, B))]
            )
            i = torch.arange(len(u), device=u.device)
            i -= torch.tensor([0, A, A + S], device=u.device)[c]
            key = (c << 20 | i // 256) << it | torch.where(c < 2, ua, ub)
            at = key.sort(stable=True).indices
            u, ua, ub = u[at], ua[at], ub[at]
        b0, sh, na, nb = A // 64, A % 64, A + S, S + B
        blen = sh + nb if nb else 0
        la = torch.full((L1,), int(u[A] if S else u[0] if A else 0))
        lb = torch.full((L1,), int(u[A]) if nb else 0)
        la[:na], lb[sh : sh + nb] = u[:na] | ua[:na] * one, u[A:] | ub[A:] * one
        rows1 += [la, lb]
        lens1 += [na, blen]
        union.append(torch.cat([u, u.new_full((U - len(u),), -1)]))
        meta.append([-(-na // 64), 0, b0, -(-blen // 64)])
        tiles[0] += -(-len(u) // 32)
        tiles[1] += -(-na // 32) - (-nb // 32)
    grp = [
        torch.stack(rows1),
        torch.tensor(lens1),
        torch.stack(union),
        torch.tensor(meta),
    ]
    return tuple(x.to(torch.int32).to(dev) for x in grp), tiles


def sparse_mla_bwd_pair_row_prepass_ref(topk_indices, num_kv, weights):
    """Torch reference of ``sparse_mla_bwd_pair_row_prepass``, bit for bit (acc without its
    counter): the g = 1 lists, and the layout from each pair's union, the g = 2 lists.
    """
    T, K = topk_indices.shape
    dev = topk_indices.device
    g1 = sparse_mla_bwd_row_prepass_ref(topk_indices, 1, num_kv)
    unions = sparse_mla_bwd_row_prepass_ref(topk_indices, 2, num_kv)[0].long().cpu()
    grp, tiles = _pair_layout_ref(unions & 0xFFFFFFFF, 1, list_stride(1, K), dev)
    wa, wb, bias = torch.tensor(weights, dtype=torch.float32, device="cpu")
    a, b = torch.tensor(tiles, dtype=torch.float32, device="cpu")
    acc = [*tiles, T // 2, bool(wa * a < wb * b + bias)]
    return g1, grp, torch.tensor(acc, dtype=torch.int32, device=dev)


def sparse_mla_bwd_item_pair_prepass_ref(topk_indices, num_kv, it=2, chunked=False):
    """Torch reference of ``sparse_mla_bwd_item_pair_prepass``, bit for bit: the layout from each
    pair's union, the g = 2 it lists."""
    K = topk_indices.shape[1]
    unions = (
        sparse_mla_bwd_row_prepass_ref(topk_indices, 2 * it, num_kv)[0].long().cpu()
    )
    L = list_stride(it, K)
    return _pair_layout_ref(unions & 0xFFFFFFFF, it, L, topk_indices.device, chunked)[0]


def sparse_mla_bwd_list_pair_prepass_ref(rows, lens, g):
    """Torch reference of ``sparse_mla_bwd_list_pair_prepass`` on lists of g-token items, bit
    for bit but past each union's last 64-entry block (unset there), with the union -1 to its
    stride. Each pair's union as ``_pair_layout_ref`` takes it: a's own entries, the shared ones
    (a's mask | b's << g) and b's own (b's mask << g), each in its list's order."""
    n, L = rows.shape
    e = rows.long().cpu() & 0xFFFFFFFF
    real = [x[x >> ROW_BITS > 0] for x in (e[i, : int(lens[i])] for i in range(n))]
    real += [e.new_zeros(0)] * (n % 2)

    def key(r):
        """Each entry's row and its place among its list's entries of that row."""
        place = torch.arange(len(r), device=r.device) - torch.searchsorted(r, r)
        return r << 16 | place

    unions = []
    for a, b in zip(real[::2], real[1::2]):
        ra, rb = a & ((1 << ROW_BITS) - 1), b & ((1 << ROW_BITS) - 1)
        ka, kb = key(ra), key(rb)
        sa, sb = torch.isin(ka, kb), torch.isin(kb, ka)
        mb = (b >> ROW_BITS) << ROW_BITS + g
        unions.append(torch.cat([a[~sa], a[sa] | mb[sb], rb[~sb] | mb[~sb]]))
    return _pair_layout_ref(unions, g, L, rows.device)[0]


def sparse_mla_bwd_choose(topk_indices, g, g_b, num_kv, weights, split=None):
    """[8] int32 on the device of ``topk_indices``: the tiles of 32 distinct rows of every 64th
    item of g-token items and of g_b-token items, the number of those items, the mode word, the
    launch's counter and, with ``split = (g_c, test_0, test_1)``, the tiles of every 64th g_c-token
    item. The mode word is 1 if ``wa * tiles_g < wb * tiles_g_b + bias`` (fp32, ``weights =
    (wa, wb, bias)``), else 0, and 2 instead if that word m's test (x, y, z, w) holds:
    ``x * tiles_g + z * tiles_g_c < y * tiles_g_b + w``."""
    g_c, test_0, test_1 = split or (0, (0.0,) * 4, (0.0,) * 4)
    _check(topk_indices, max(g, g_b), num_kv)
    T, K = topk_indices.shape
    if g_c * K > CHOOSE_KEYS:
        raise NotImplementedError(
            f"g_c * TOPK must be at most {CHOOSE_KEYS}, got {g_c * K}"
        )
    acc = torch.zeros(8, dtype=torch.int32, device=topk_indices.device)
    if T:
        _choose(
            topk_indices.data_ptr(),
            acc.data_ptr(),
            T,
            K,
            topk_indices.stride(0),
            g,
            g_b,
            g_c,
            num_kv,
            *weights,
            *test_0,
            *test_1,
        )
    return acc


def sparse_mla_bwd_choose_ref(topk_indices, g, g_b, num_kv, weights, split=None):
    """Torch reference of ``sparse_mla_bwd_choose``'s acc[0..3] and acc[6], bit for bit."""
    T = topk_indices.shape[0]
    dev = topk_indices.device
    g_c, *tests = split or (0, (0.0,) * 4, (0.0,) * 4)
    acc = []
    for gi in (g, g_b, g_c):
        if not gi:
            acc += [0, 0]
            continue
        tokens = torch.arange(0, -(-T // gi), SAMPLE, device=dev)[:, None] * gi
        tokens = tokens + torch.arange(gi, device=dev)
        rows = topk_indices[tokens.clamp(max=T - 1)].long()
        ok = (tokens[..., None] < T) & (rows >= 0) & (rows < num_kv)
        rows = torch.where(ok, rows, -1).flatten(1).sort(1).values
        new = rows >= 0
        new[:, 1:] &= rows[:, 1:] != rows[:, :-1]
        acc += [int(((new.sum(1) + 31) // 32).sum()), len(tokens)]
    wa, wb, bias = torch.tensor(weights, dtype=torch.float32, device="cpu")
    a, b, c = torch.tensor(acc[::2], dtype=torch.float32, device="cpu")
    m = bool(wa * a < wb * b + bias)
    x, y, z, w = torch.tensor(tests[m], dtype=torch.float32, device="cpu")
    mode = 2 if x * a + z * c < y * b + w else int(m)
    out = [acc[0], acc[2], sum(acc[1::2]), mode, acc[4]]
    return torch.tensor(out, dtype=torch.int32, device=dev)


def sparse_mla_bwd_row_prepass_ref(topk_indices, g, num_kv, chunked=False):
    """Torch reference of ``sparse_mla_bwd_row_prepass``, bit for bit."""
    _check(topk_indices, g, num_kv)
    T, K = topk_indices.shape
    n_items, n = -(-T // g), g * K
    dev = topk_indices.device
    tk = topk_indices.to(torch.int64)
    counts = ((tk >= 0) & (tk < num_kv)).sum(1).to(torch.int32)
    if n_items * g > T:
        tk = torch.cat([tk, tk.new_full((n_items * g - T, K), -1)])
    tk = tk.view(n_items, n)
    tok = torch.arange(g, device=dev).repeat_interleave(K)
    big = 1 << 62
    keys = torch.where((tk >= 0) & (tk < num_kv), tk << 3 | tok, big)
    keys = keys.sort(dim=1).values
    ok = keys != big
    row, t = keys >> 3, keys & 7
    prev_row = torch.cat([row.new_full((n_items, 1), -1), row[:, :-1]], 1)
    prev_t = torch.cat([t.new_full((n_items, 1), -1), t[:, :-1]], 1)
    start = ok & ((row != prev_row) | (t == prev_t))
    eid = torch.where(ok, start.cumsum(1) - 1, n)
    # an entry's tokens strictly increase, so their bits are distinct and the sum is the OR
    mask = torch.zeros(n_items, n + 1, dtype=torch.int64, device=dev)
    mask.scatter_add_(1, eid, torch.where(ok, 1 << t, 0))
    erow = torch.zeros(n_items, n + 1, dtype=torch.int64, device=dev)
    erow.scatter_(1, torch.where(start, eid, n), row)
    count = start.sum(1)
    L = list_stride(g, K)
    erow = torch.cat([erow[:, :n], erow.new_zeros(n_items, L - n)], 1)
    mask = torch.cat([mask[:, :n], mask.new_zeros(n_items, L - n)], 1)
    pos = torch.arange(L, device=dev)
    real = pos < count[:, None]
    if chunked:
        key = torch.where(real, (pos // 256 << g) | mask, big)
        order = key.sort(dim=1, stable=True).indices
        erow, mask = erow.gather(1, order), mask.gather(1, order)
    pad = torch.where(count > 0, erow[:, 0], 0)[:, None]
    val = torch.where(real, erow | mask << ROW_BITS, pad)
    rows = torch.where(val >= 1 << 31, val - (1 << 32), val).to(torch.int32)
    return rows, ((count + 31) // 32 * 32).to(torch.int32), counts
