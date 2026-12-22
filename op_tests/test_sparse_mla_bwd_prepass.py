# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Row pre-pass of the sparse MLA backward: bit-exact against its torch reference, and timing.

    python3 op_tests/test_sparse_mla_bwd_prepass.py                  # both tables
    python3 op_tests/test_sparse_mla_bwd_prepass.py --modes exact

``exact``: every g from 1 to 8 on indices with repeats, -1, out-of-range values, empty tokens, a
short last item, a top-k that is not a multiple of 32 and a strided view, each also chunked, the
gated pre-pass (the items it builds), the map path's lists (tokens without repeated rows, one item
with a repeat, num_kv at and past its bound), the choose launch of g against 1, g / 2 and g - 1
tokens (also with a third grouping) and of H = 16's and H = 12's pairs against g = 4 and 5 alone,
the pair pre-pass (its g = 1 lists against the g = 1 pre-pass's) and the pair pre-pass of g = 2 and
4 items, plain and in WORD order, at g = 4 also on the row map (tokens without repeated rows, a pair
with a repeat, num_kv at and past its bound), and the list pair pre-pass of g = 5 items (H = 12),
also on rows a token selects twice, empty pairs and a short last pair, and of g = 2 and 4 items on
rows no token selects twice, equal to the item pair pre-pass's plain layout there, and the merge of
a call's two fp32 dkv buffers into bf16 against torch's add and cast. ``perf``: the
g-token lists of GLM-5.3 and Kimi-K3.1 at
CP x TP = 8 (TOPK 2048, random rows, none twice in a token, as an indexer's top-k), plain and
chunked, at g = 1 the pair pre-pass, which builds those lists too, and at g = 2 and 4 the pair
pre-pass of those items (at g = 4 in WORD order, as H = 16's split path builds it).
"""

import argparse

import pandas as pd
import torch

import aiter
from aiter.ops.sparse_mla_bwd_prepass import (
    sparse_mla_bwd_choose,
    sparse_mla_bwd_choose_ref,
    sparse_mla_bwd_item_pair_prepass,
    sparse_mla_bwd_item_pair_prepass_ref,
    sparse_mla_bwd_list_pair_prepass,
    sparse_mla_bwd_list_pair_prepass_ref,
    sparse_mla_bwd_merge,
    sparse_mla_bwd_pair_row_prepass,
    sparse_mla_bwd_pair_row_prepass_ref,
    sparse_mla_bwd_row_prepass,
    sparse_mla_bwd_row_prepass_ref,
)
from aiter.test_common import benchmark, run_perftest

torch.set_default_device("cuda")

TOPK = 2048
# name: (tokens per rank, num_kv, g)
PERF_CASES = {
    "glm-cp1-tp8": (69632, 69632, 8),
    "glm-cp2-tp4": (34816, 69632, 4),
    "glm-cp4-tp2": (17408, 69632, 2),
    "glm-cp8-tp1": (8704, 69632, 1),
    "kimi-cp1-tp8": (32768, 32768, 8),
    "kimi-cp2-tp4": (16384, 32768, 4),
    "kimi-cp4-tp2": (8192, 32768, 2),
    "kimi-cp8-tp1": (4096, 32768, 1),
    "kimi-long-cp2-tp4": (32768, 65536, 4),
    "kimi-long-cp4-tp2": (16384, 65536, 2),
    "kimi-long-cp8-tp1": (8192, 65536, 1),
}


def records(lists, lens1):
    """Kernel 1's records for lens1's lists of ``lists`` slots (whole 64-slot blocks): ones, and
    them with zeros in the tile kernel 2 reads past each list's last; (None, None) otherwise.
    """
    if lists % 64:
        return None, None
    rec = torch.ones(2, len(lens1), lists, 64, dtype=torch.bfloat16, device="cuda")
    want = rec.clone()
    for i, n in enumerate(((lens1 + 31) // 32).tolist()):
        if n % 2:
            want[:, i, 32 * n : 32 * n + 32] = 0
    return rec, want


def pair_layout_equal(got, want):
    """Pair layouts equal: kernel 1's lists, their lengths and the meta whole, the unions up to the
    end of their last 64-entry block (block 0 at least), all kernel 2 reads."""
    m = want[3].long()
    blocks = torch.where(m[:, 3] > 0, m[:, 2] + m[:, 3], m[:, 0]).clamp(min=1)
    used = torch.arange(want[2].shape[1], device=m.device) < 64 * blocks[:, None]
    same = all(torch.equal(got[i], want[i]) for i in (0, 1, 3))
    return same and torch.equal(got[2][used], want[2][used])


def lists_equal(got, want, k=0, g=1):
    """Row pre-pass outputs equal from item k (token g k) on: lens, counts and each list up to
    its lens, all the main kernels read (past it a g >= 2 list is unset)."""
    (rows, lens, counts), (want_rows, want_lens, want_counts) = got, want
    if not (
        torch.equal(lens[k:], want_lens[k:])
        and torch.equal(counts[g * k :], want_counts[g * k :])
    ):
        return False
    used = torch.arange(rows.shape[1], device=rows.device) < lens[k:, None]
    return torch.equal(rows[k:][used], want_rows[k:][used])


def random_topk(T, K, num_kv, gen):
    tk = torch.randint(0, num_kv, (T, K), generator=gen, device="cpu")
    junk = torch.tensor([-1, -2, num_kv, num_kv + 7, -(2**31)], device="cpu")
    pick = torch.randint(0, len(junk), (T, K), generator=gen, device="cpu")
    bad = torch.rand(T, K, generator=gen, device="cpu") < 0.1
    tk = torch.where(bad, junk[pick], tk)
    tk[torch.rand(T, generator=gen, device="cpu") < 0.1] = -1
    return tk.to(torch.int32).cuda()


def distinct_topk(T, K, num_kv, gen):
    """random_topk's junk on rows that no token selects twice (the map path's lists)."""
    rows = torch.stack(
        [torch.randperm(num_kv, generator=gen, device="cpu")[:K] for _ in range(T)]
    )
    tk = random_topk(T, K, num_kv, gen).cpu()
    return torch.where((tk >= 0) & (tk < num_kv), rows.to(torch.int32), tk).cuda()


def check_exact():
    gen = torch.Generator().manual_seed(0)
    shapes = (
        (1, 1, 1),
        (3, 7, 5),
        (17, 100, 50),
        (64, 512, 4096),
        (33, 2048, 69632),
        (103, 2048, 3000),
    )
    failures, cases = [], 0
    for g in range(1, 9):
        for T, K, num_kv in shapes + ((9, 16384 // g, 1 << 24),):
            tk = random_topk(T, K, num_kv, gen)
            wide = torch.full((T, K + 37), 5, dtype=torch.int32)
            wide[:, :K] = tk
            case = f"g={g} T={T} K={K} num_kv={num_kv}"
            for chunked in (False, True):
                want = sparse_mla_bwd_row_prepass_ref(tk, g, num_kv, chunked)
                for tag, x in (("dense", tk), ("strided", wide[:, :K])):
                    got = sparse_mla_bwd_row_prepass(x, g, num_kv, chunked)
                    cases += 1
                    if not lists_equal(got, want):
                        failures.append(f"{case} {tag} chunked={chunked}")
            # gated off below item k: those items stay unset, the others are built
            k = -(-T // g) // 2
            word = torch.ones(1, dtype=torch.int32)
            got = sparse_mla_bwd_row_prepass(tk, g, num_kv, True, (word, 0, k))
            cases += 1
            if not lists_equal(got, want, k, g):
                failures.append(f"{case} gated")
            for g_b in sorted({1, g // 2, g - 1} - {0}):
                weights = (1.0, 1.0 + 0.01 * g_b, -3.5)
                # a third grouping, priced against the two
                g_c = g % 8 + 1
                tests = (0.0, 1.0, 1.0, -0.5), (-1.0, 0.5, 1.0, 0.5)
                for split in [None] + [(g_c, *tests)] * (g_c * K <= 16384):
                    got = sparse_mla_bwd_choose(tk, g, g_b, num_kv, weights, split)
                    got = got[[0, 1, 2, 3, 6]]
                    cases += 1
                    want = sparse_mla_bwd_choose_ref(tk, g, g_b, num_kv, weights, split)
                    if not torch.equal(got, want):
                        failures.append(
                            f"{case} choose g_b={g_b} split={split is not None}: "
                            f"{got.tolist()} {want.tolist()}"
                        )
            # H = 16 and 12: the pairs of g-token items against those items alone
            if g in (4, 5) and 2 * g * K <= (16384 if g == 4 else 20480):
                split = (2 * g, (0.0, 1.0, 1.0, -0.5), (0.0,) * 4)
                got = sparse_mla_bwd_choose(tk, 0, g, num_kv, (0.0,) * 3, split)
                got = got[[0, 1, 2, 3, 6]]
                cases += 1
                want = sparse_mla_bwd_choose_ref(tk, 0, g, num_kv, (0.0,) * 3, split)
                if not torch.equal(got, want):
                    failures.append(
                        f"{case} choose of pairs alone: {got.tolist()} {want.tolist()}"
                    )
    # the map path: g >= 2 over more than 2048 keys while num_kv <= 73,728 (73,729: the sort);
    # item 1 repeats a row (the sort's lists in the map launch); shared: an item's tokens on its
    # first token's rows, at most N / 2 entries (a plain list staged in LDS)
    for g in range(2, 9):
        for T, K, num_kv, shared in (
            (2 * g + 3, 2048, 69632, False),
            (3 * g, 2048, 32768, False),
            (2 * g, 2048, 73728, False),
            (g + 1, 2048, 73729, False),
            (g + 2, 16384 // g, 9000, False),
            (2 * g, 2048, 69632, True),
        ):
            tk = distinct_topk(T, K, num_kv, gen)
            if shared:
                keep = torch.rand(T, K, generator=gen, device="cpu").cuda() < 0.9
                tk = torch.where(keep, tk[::g].repeat_interleave(g, 0), -1)
            if T >= 2 * g:
                tk[g, 7] = tk[g, 3]
            wide = torch.full((T, K + 37), 5, dtype=torch.int32)
            wide[:, :K] = tk
            case = f"map g={g} T={T} K={K} num_kv={num_kv}" + " shared" * shared
            for chunked in (False, True):
                want = sparse_mla_bwd_row_prepass_ref(tk, g, num_kv, chunked)
                for tag, x in (("dense", tk), ("strided", wide[:, :K])):
                    got = sparse_mla_bwd_row_prepass(x, g, num_kv, chunked)
                    cases += 1
                    if not lists_equal(got, want):
                        failures.append(f"{case} {tag} chunked={chunked}")
            k = -(-T // g) // 2
            word = torch.ones(1, dtype=torch.int32)
            got = sparse_mla_bwd_row_prepass(tk, g, num_kv, True, (word, 0, k))
            cases += 1
            if not lists_equal(got, want, k, g):
                failures.append(f"{case} gated")
    # the pair pre-pass: the g = 1 kernel's lists, the layout and the choice against the reference;
    # "near": each odd token keeps 80% of its predecessor's rows
    pair_shapes = (
        (2, 1, 1),
        (6, 7, 5),
        (34, 100, 50),
        (64, 512, 600),
        (18, 2048, 3000),
    )
    for (T, K, num_kv), near in [(s, False) for s in pair_shapes] + [
        ((32, 2048, 69632), True),
        ((8, 8192, 1 << 24), False),
    ]:
        tk = random_topk(T, K, num_kv, gen)
        if near:
            keep = torch.rand(T // 2, K, generator=gen, device="cpu").cuda() < 0.8
            tk[1::2] = torch.where(keep, tk[::2], tk[1::2])
        _, want, want_acc = sparse_mla_bwd_pair_row_prepass_ref(
            tk, num_kv, (1.0, 0.625, 0.5)
        )
        rec, want_rec = records(want[0].shape[1], want[1])
        g1, grp, acc = sparse_mla_bwd_pair_row_prepass(
            tk, num_kv, (1.0, 0.625, 0.5), rec
        )
        cases += 1
        if not (
            all(map(torch.equal, g1, sparse_mla_bwd_row_prepass(tk, 1, num_kv)))
            and all(map(torch.equal, grp, want))
            and torch.equal(acc[:4], want_acc)
            and (rec is None or torch.equal(rec, want_rec))
        ):
            failures.append(f"pair T={T} K={K} num_kv={num_kv} near={near}")
    # the pair pre-pass of g = 2 and 4 items: the layout against the reference, plain and in WORD
    # order; "near": the odd items' tokens keep 80% of the even items' rows, "same": all of them
    # (in reverse order); at it = 4 "map": rows no token selects twice, over num_kv up to 73,728
    # (the row map; 73,729: the sort), with a repeat in the second pair (the map launch's sort)
    for it in (2, 4):
        n = 2 * it
        runs = [
            ((n, 1, 1), ""),
            ((2 * n, 7, 5), ""),
            ((9 * n, 100, 50), ""),
            ((64, 512, 600), ""),
            ((5 * n, 2048, 3000), ""),
            ((32, 2048, 69632), "near"),
            ((2 * n, 16384 // n, 1 << 24), ""),
        ]
        if it == 4:
            runs += [
                ((3 * n, 2048, 69632), "map"),
                ((2 * n, 2048, 73728), "map"),
                ((n, 2048, 73729), "map"),
                ((2 * n, 1024, 9000), "map"),
                ((2 * n, 512, 4000), "map"),
                ((4 * n, 2048, 69632), "map same"),
            ]
        for (T, K, num_kv), how in runs:
            draw = distinct_topk if "map" in how else random_topk
            tk = draw(T, K, num_kv, gen)
            items = tk.view(T // n, 2, it, K)
            if "near" in how:
                keep = torch.rand(T // n, it, K, generator=gen, device="cpu").cuda()
                items[:, 1] = torch.where(keep < 0.8, items[:, 0], items[:, 1])
            if "same" in how:
                items[:, 1] = items[:, 0].flip(-1)
            if how == "map" and T >= 2 * n:
                tk[n, 7] = tk[n, 3]
            for chunked in (False, True):
                want = sparse_mla_bwd_item_pair_prepass_ref(tk, num_kv, it, chunked)
                rec, want_rec = records(want[0].shape[1], want[1])
                got = sparse_mla_bwd_item_pair_prepass(
                    tk, num_kv, rec, it=it, chunked=chunked
                )
                cases += 1
                if not (
                    all(map(torch.equal, got, want))
                    and (rec is None or torch.equal(rec, want_rec))
                ):
                    failures.append(
                        f"item pair it={it} T={T} K={K} num_kv={num_kv} {how} "
                        f"chunked={chunked}"
                    )
    # the list pair pre-pass of g = 5 items (H = 12): the layout against the reference from the
    # pre-pass's lists; T past whole pairs (a short last pair, its b list empty at an odd number of
    # items), "near" and "same" as above, "empty": the first 10 tokens all -1 (an empty pair),
    # "repeat": few rows, which tokens select twice; at g = 2 and 4 on rows no token selects twice,
    # the item pair pre-pass's plain layout too
    for g, (T, K, num_kv), how in [
        (5, (1, 1, 1), ""),
        (5, (7, 7, 5), ""),
        (5, (23, 100, 50), "repeat"),
        (5, (40, 128, 64), "repeat"),
        (5, (64, 512, 600), "near"),
        (5, (35, 2048, 3000), "repeat"),
        (5, (48, 2048, 32768), "near"),
        (5, (50, 2048, 32768), "same"),
        (5, (33, 2048, 69632), "empty"),
        (5, (20, 2048, 1 << 24), ""),
        (2, (36, 2048, 69632), "distinct"),
        (4, (40, 2048, 69632), "distinct near"),
    ]:
        draw = distinct_topk if "distinct" in how else random_topk
        tk = draw(T, K, num_kv, gen)
        n = T - T % (2 * g)
        items = tk[:n].view(n // (2 * g), 2, g, K)
        if "near" in how:
            keep = torch.rand(n // (2 * g), g, K, generator=gen, device="cpu").cuda()
            items[:, 1] = torch.where(keep < 0.8, items[:, 0], items[:, 1])
        if "same" in how:
            items[:, 1] = items[:, 0].flip(-1)
        if "empty" in how:
            tk[: 2 * g] = -1
        rows, lens, _ = sparse_mla_bwd_row_prepass(tk, g, num_kv)
        want = sparse_mla_bwd_list_pair_prepass_ref(rows, lens, g)
        rec, want_rec = records(want[0].shape[1], want[1])
        for gate in (None, (torch.full((1,), 2, dtype=torch.int32), 2)):
            got = sparse_mla_bwd_list_pair_prepass(rows, lens, rec, gate)
            cases += 1
            ok = pair_layout_equal(got, want)
            if "distinct" in how:
                item_pair = sparse_mla_bwd_item_pair_prepass_ref(tk, num_kv, g)
                ok &= pair_layout_equal(got, item_pair)
            if not (ok and (rec is None or torch.equal(rec, want_rec))):
                failures.append(
                    f"list pair g={g} T={T} K={K} num_kv={num_kv} {how} gate={gate is not None}"
                )
        # gated off: no record tile zeroed
        if rec is not None:
            rec.fill_(1)
            word = torch.zeros(1, dtype=torch.int32)
            sparse_mla_bwd_list_pair_prepass(rows, lens, rec, (word, 2))
            cases += 1
            if not bool((rec == 1).all()):
                failures.append(f"list pair g={g} T={T} K={K} {how}: gated off wrote")
    # the merge: one fp32 add, rounded to nearest even as torch rounds; NaN, infinities, a sum past
    # the largest float, one that rounds up to bf16's infinity and rounding ties (no denormals: the
    # kernel's adds flush them), and a last workgroup in part
    special = [(float("nan"), 1.0), (float("inf"), 1.0), (float("inf"), -float("inf"))]
    special += [(3.4e38, 3.4e38), (3.4e38, 0.0), (1 + 2**-8, 0.0), (1 + 3 * 2**-8, 0.0)]
    special += [(-1 - 2**-8, 0.0)]
    for n in (8, 1200, 64 * 576):
        a, b = (torch.randn(n, generator=gen, device="cpu") * x for x in (1e3, 1.0))
        a[:8], b[:8] = torch.tensor(special).t()
        a, b = a.cuda(), b.cuda()
        out = torch.empty(n, dtype=torch.bfloat16)
        sparse_mla_bwd_merge(a, b, out)
        cases += 1
        if not torch.equal(out.view(torch.int16), (a + b).bfloat16().view(torch.int16)):
            failures.append(f"merge n={n}")
    return cases, failures


@benchmark()
def test_perf(case):
    T, num_kv, g = PERF_CASES[case]
    gen = torch.Generator(device="cuda").manual_seed(0)
    # TOPK consecutive rows of a permutation from a random start: none twice in a token
    perm = torch.randperm(num_kv, generator=gen, device="cuda")
    start = torch.randint(0, num_kv, (T, 1), generator=gen, device="cuda")
    tk = perm[(start + torch.arange(TOPK, device="cuda")) % num_kv].int()
    row = {"T": T, "num_kv": num_kv, "g": g, "exact": True}
    for chunked in (False, True):
        got, us = run_perftest(
            sparse_mla_bwd_row_prepass, tk, g, num_kv, chunked=chunked
        )
        want = sparse_mla_bwd_row_prepass_ref(tk, g, num_kv, chunked=chunked)
        row["chunked us" if chunked else "us"] = us
        row["exact"] &= lists_equal(got, want)
    if g == 1:
        pair = sparse_mla_bwd_pair_row_prepass
        row["pair us"] = run_perftest(pair, tk, num_kv, (1.0, 1.0, 0.0))[1]
    if g in (2, 4):
        pair = sparse_mla_bwd_item_pair_prepass
        row["item pair us"] = run_perftest(pair, tk, num_kv, it=g, chunked=g == 4)[1]
    if not row["exact"]:
        aiter.logger.error("perf %s: differs from the torch reference", case)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--modes", nargs="*", default=["exact", "perf"], choices=["exact", "perf"]
    )
    args = parser.parse_args()
    failed = False
    if "exact" in args.modes:
        cases, failures = check_exact()
        for f in failures:
            aiter.logger.error("exact: %s", f)
        aiter.logger.info("exact: %d of %d cases equal", cases - len(failures), cases)
        failed |= bool(failures)
    if "perf" in args.modes:
        df = pd.DataFrame([test_perf(case) for case in PERF_CASES])
        aiter.logger.info("perf (markdown):\n%s", df.to_markdown(index=False))
        failed |= not bool(df["exact"].all())
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
