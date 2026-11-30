// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Slot plan of the dq kernel (sparse_mla_bwd_gfx950_dq.cuh): plain constexpr C++ (no opus, no HIP),
// so dq_plan_dump.cpp can print it on the host.
//
// gfx950 issue rules it follows (one wave per SIMD, cycles per v_mfma_f32_16x16x32_bf16 slot):
//   - an MFMA leaves ~8 issue cycles for other work: 1 ds_read (4) + 1 VALU (4), or 2 VALU, or
//     1 v_exp (8), or one LDS DMA (fills it); SALU and satisfied s_waitcnt are ~free; a 3rd VALU
//     costs +4.
//   - a DS instruction right after a VALU costs +8.5 (SALU / s_nop in between do not help); DS
//     right after the MFMA and VALU after the DS are free.  So a slot is: s_waitcnt, MFMA, DS ops,
//     VMEM / SALU, VALU.
//   - packed fp32 VALU does not co-issue with MFMA (+16 per op): scalar ops only between MFMAs.
//   - ds_write_b128 costs ~13 cycles alone (the dS exchange write gets a slot of its own).
// A wave's lgkm ops complete in issue order; a wait before MFMA j counts the ops issued in slots
// < j.
#pragma once

namespace opus_sparse_mla_bwd::gfx950 {
// Plan constants that do not depend on the Q/K width.
namespace dq_sched {
// a DS read may be issued up to LOOK slots before the MFMA that needs it
constexpr int LOOK = 16;
constexpr int G = 4;   // one lgkmcnt wait per G MFMAs at most
// slots from the last S MFMA of an m-tile to its first softmax op (MFMA -> VALU latency)
constexpr int SMD = 6;
constexpr int CAP = 8;   // issue budget of a slot (cycles)
// DS reads per slot at most (two b128 / tr in one slot stall under 4-wave LDS contention)
constexpr int MAXDS = 1;
// lookahead of the dQ B-tile tr reads and the next iteration's prefetch (buffers stay valid)
constexpr int LOOKT = 40;
// gather DMA k goes in slot ~1 + DSTEP k, a slot of its own
constexpr int DSTEP = 4;
// a wait also covers the next G MFMAs' ops only if issued at least AGE slots before it
constexpr int AGE = 3;
// issue costs (cycles)
constexpr int C_DS = 4, C_TR = 4, C_VALU = 4, C_EXP = 8, C_DMA = 8, C_ST = 4, C_ROW = 8, C_WX = 4,
              C_ADDR = 4, C_WAIT = 4;
static_assert(G >= 1 && G <= LOOK - 1, "a wait group's reads are issued before its wait");
// DS ops (reads, plus the exchange write)
constexpr int RK = 0, RM = 1, RTL = 2, RTH = 3, RPL = 4, RPH = 5, RA = 6, WX = 7;
constexpr int NSMAX = 128, NOPMAX = 96;
// softmax op o (0..13) of an m-tile: pair o % 2, step k = o / 2: 0 fma x2, 1 / 2 exp, 3 cvt P, 4 /
// 5 mul x2, 6 cvt dS
constexpr int sm_cost(int o) {
    return (o / 2 == 1 || o / 2 == 2) ? C_EXP : (o / 2 == 3 || o / 2 == 6) ? C_VALU : 2 * C_VALU;
}
constexpr int op_cost(int k) {
    return (k == RTL || k == RTH || k == RPL || k == RPH) ? C_TR : k == WX ? C_WX : C_DS;
}
}   // namespace dq_sched

// The S / dP and dQ MFMA sequence of one Q/K width.
template<int QK_DIM>
struct dq_slots {
    // slot of the last S / dP MFMA of a DQ iteration (512: the softmax must end within the 96
    // slots)
    static constexpr int LSD = QK_DIM == 576 ? 78 : 72;
    // per m-tile: S0 dP0 .. S15 dP15 (the 512 latent / V columns), then S16 S17 (rope, Q/K 576
    // only)
    static constexpr int SDM = 2 * 16 + (QK_DIM / 32 - 16);   // S / dP MFMAs per m-tile: 34 / 32
    // 68 / 64, 9 / 8, 36 / 32
    static constexpr int NSD = 2 * SDM, NI = QK_DIM / 64, NQ = 4 * NI, NQP = 6;
    // gather DMAs per 32-key tile: one per 128 B line of the row
    static constexpr int NDMA = QK_DIM / 64;
    // S / dP entry s, m-tile major: per m, S0 dP0 S1 dP1 .. S15 dP15 (S16 S17)
    static constexpr int sd_m(int s) { return s / SDM; }
    static constexpr int sd_ks(int s) { return s % SDM < 32 ? (s % SDM) / 2 : 16 + (s % SDM - 32); }
    static constexpr bool sd_dp(int s) { return s % SDM < 32 && (s % SDM) % 2 == 1; }
    // dQ entry q -> (r, i): r = 0, i = 0..5 (prefetched B); then i = 0..5 x r = 1..3; then i = 6..8
    // x r = 0..3
    static constexpr int dq_r(int q) {
        return q < NQP ? 0 : q < NQP + 3 * NQP ? 1 + (q - NQP) % 3 : (q - 4 * NQP) % 4;
    }
    static constexpr int dq_i(int q) {
        return q < NQP ? q : q < NQP + 3 * NQP ? (q - NQP) / 3 : NQP + (q - 4 * NQP) / 4;
    }
};

// PADW: the plan of a padding wave (all 16 heads >= H, dq_impl<.., true>): the same slots, but no S
// / dP MFMAs and so no K / mask reads; the waits are recomputed for the remaining DS ops.
template<int QK_DIM, bool DQ, bool PADW = false>
struct dq_plan : dq_slots<QK_DIM> {
    using S = dq_slots<QK_DIM>;
    using S::LSD, S::NSD, S::NI, S::NQ, S::NQP, S::NDMA, S::sd_m, S::sd_ks, S::sd_dp, S::dq_r,
        S::dq_i;
    int NS;   // slots
    // 0 = S / dP (idx = s), 1 = dQ (idx = q), 2 = no MFMA
    int kind[dq_sched::NSMAX], idx[dq_sched::NSMAX];
    int nop;   // DS ops in issue order
    // kind, index, slot that needs it (-1: none), slot issued
    int ok_[dq_sched::NOPMAX], oi[dq_sched::NOPMAX], need[dq_sched::NOPMAX], at[dq_sched::NOPMAX];
    int ntop;   // ops issued before MFMA 0 (needed by it): [0, ntop)
    // ops of slot j (issued right after MFMA j): [first[j], first[j + 1])
    int first[dq_sched::NSMAX + 1];
    int wait[dq_sched::NSMAX];   // lgkmcnt right before MFMA j (-1: none)
    int endsd[2];                // slot of the last S / dP MFMA of m-tile m
    int st[4];                   // P m0, dS m0, P m1, dS m1 store slots
    // gather DMA slots, gather-row load slot (first: vslot waits for it alone)
    int dma[NDMA], row;
    // row landed (vmcnt, end of slot) / next gather offset (vslot + 1), next LDS bases (2 slots),
    // OOB bit of the next gather offset
    int vslot, aslot, aslot2, oslot;
    // exchange write slot; DS ops issued after it in this iteration
    int xslot, after_x;
    // DS ops issued after the last prefetch read (B fragments of the next tile)
    int after_pf;
    int use[dq_sched::NSMAX];   // issue budget used per slot (cycles)
    int late;                   // DS reads issued less than 4 slots before their need
    constexpr dq_plan()
        : NS(), kind(), idx(), nop(), ok_(), oi(), need(), at(), ntop(), first(), wait(), endsd(),
          st(), dma(), row(), vslot(), aslot(), aslot2(), oslot(), xslot(), after_x(), after_pf(),
          use(), late() {
        using namespace dq_sched;
        // ---- slots ----
        int s = 0, q = 0, j = 0;
        if (DQ) {
            for (; q < NQP; ++q, ++j) {
                kind[j] = 1;
                idx[j] = q;
            }
            const int len = LSD - NQP + 1, nmid = len - NSD;
            int pos[NQ] = {};
            for (int k = 0; k < nmid; ++k) pos[k] = NQP + (k + 1) * len / (nmid + 1);
            int k = 0;
            for (; j <= LSD; ++j) {
                if (k < nmid && j == pos[k]) {
                    kind[j] = 1;
                    idx[j] = q++;
                    ++k;
                } else {
                    kind[j] = 0;
                    idx[j] = s++;
                }
            }
            for (; q < NQ; ++q, ++j) {
                kind[j] = 1;
                idx[j] = q;
            }
        } else {
            for (; s < NSD; ++s, ++j) {
                kind[j] = 0;
                idx[j] = s;
            }
        }
        for (int jj = 0; jj < j; ++jj)
            if (kind[jj] == 0) endsd[sd_m(idx[jj])] = jj;
        NS = endsd[1] + SMD + 17 > j ? endsd[1] + SMD + 17 : j;
        for (int jj = j; jj < NS; ++jj) {
            kind[jj] = 2;
            idx[jj] = 0;
        }
        // ---- fixed work: softmax, exchange write, stores ----
        for (int m = 0; m < 2; ++m)
            for (int o = 0; o < 14; ++o) use[endsd[m] + SMD + o] += sm_cost(o);
        xslot = endsd[1] + SMD + 14;   // the last dS pair is converted in slot endsd[1] + SMD + 13
        use[xslot] += 2 * C_WX;
        st[0] = endsd[0] + SMD + 8;
        st[1] = endsd[0] + SMD + 14;
        st[2] = endsd[1] + SMD + 8;
        st[3] = endsd[1] + SMD + 16;
        // ---- VMEM order: the row load, the 9 DMAs, then the 4 stores (the top's vmcnt(4) counts
        // on it) ----
        {
            int c = 0;
            while (c < NS && use[c] + C_ROW > CAP) ++c;
            row = c;
            use[c] += C_ROW;
            int p = row;
            for (int k = 0; k < NDMA; ++k) {
                c = p + 1 > 1 + DSTEP * k ? p + 1 : 1 + DSTEP * k;
                if (k && c < p + 3) c = p + 3;
                while (c < NS && (use[c] != 0 || kind[c] == 2)) ++c;
                dma[k] = c;
                use[c] += C_DMA;
                p = c;
            }
            // earliest: 1 slot after the last cvt of the records; then the first with room
            for (int k = 0; k < 4; ++k) {
                const int lo = (k == 0 ? p : st[k - 1]) + 1;
                int c2 = st[k] < lo ? lo : st[k];
                while (c2 < NS - 1 && (use[c2] + C_ST > CAP || c2 == xslot)) ++c2;
                st[k] = c2;
                use[c2] += C_ST;
            }
            // next LDS bases (3 VALU) and the next gather offset (vmcnt for the row, 3 VALU): late
            // slots with room
            c = NS - 12;   // 3 VALU: an empty slot (1 VALU over budget)
            while (c < NS - 2 && use[c + 1] != 0) ++c;
            vslot = c;
            use[c + 1] += 3 * C_ADDR;
            int* as[3] = {&aslot, &aslot2, &oslot};
            c = dma[NDMA - 1];
            for (int k = 0; k < 3; ++k) {
                ++c;
                while (c < NS - 1 && (k == 2 ? use[c] != 0 : use[c] + 2 * C_ADDR > CAP)) ++c;
                *as[k] = c;
                use[c] += (k == 2 ? 3 : 2) * C_ADDR;
            }
        }
        // ---- DS reads with the slot that needs them ----
        int n = 0;
        for (int jj = 0; jj < NS; ++jj) {
            if (kind[jj] == 0 && !PADW) {
                const int e = idx[jj];
                if (!sd_dp(e)) {
                    if (sd_ks(e) == 0) {
                        ok_[n] = RM;
                        oi[n] = sd_m(e);
                        need[n++] = jj;
                    }
                    ok_[n] = RK;
                    oi[n] = 2 * sd_ks(e) + sd_m(e);
                    need[n++] = jj;
                }
            } else if (kind[jj] == 1) {
                const int qq = idx[jj], r = dq_r(qq), i = dq_i(qq);
                bool firstr = r > 0, firsti = i >= NQP;
                for (int b = 0; b < jj; ++b)
                    if (kind[b] == 1) {
                        if (dq_r(idx[b]) == r) firstr = false;
                        if (dq_i(idx[b]) == i) firsti = false;
                    }
                if (firstr) {
                    ok_[n] = RA;
                    oi[n] = r - 1;
                    need[n++] = jj;
                }
                if (firsti) {
                    ok_[n] = RTL;
                    oi[n] = i;
                    need[n++] = jj;
                    ok_[n] = RTH;
                    oi[n] = i;
                    need[n++] = jj;
                }
            }
        }
        for (int i = 0; i < NQP; ++i) {   // B fragments of the next iteration's first dQ slots
            ok_[n] = RPL;
            oi[n] = i;
            need[n++] = NS + i;
            ok_[n] = RPH;
            oi[n] = i;
            need[n++] = NS + i;
        }
        for (int a = 1; a < n; ++a)   // stable sort by need
            for (int b = a; b > 0 && need[b - 1] > need[b]; --b) {
                int t;
                t = ok_[b];
                ok_[b] = ok_[b - 1];
                ok_[b - 1] = t;
                t = oi[b];
                oi[b] = oi[b - 1];
                oi[b - 1] = t;
                t = need[b];
                need[b] = need[b - 1];
                need[b - 1] = t;
            }
        // ---- issue slots: each slot takes pending reads in need order while its budget allows (at
        // most MAXDS), each read at most LOOK slots (LOOKT for tr reads) before its need; a read
        // needed by the next MFMA is forced; reads needed by MFMA 0 go before it.  Then the ops are
        // sorted by issue slot (lgkm ops complete in issue order). ----
        bool placed[NOPMAX] = {};
        int left = n;
        for (int b = 0; b < n; ++b)
            if (need[b] <= 0) {
                at[b] = -1;
                placed[b] = true;
                --left;
            }
        for (int jj = 0; jj < NS && left; ++jj) {
            if (jj == xslot) continue;
            int c = 0;
            for (int b = 0; b < n; ++b) {
                if (placed[b]) continue;
                const bool tr = ok_[b] == RTL || ok_[b] == RTH || ok_[b] == RPL || ok_[b] == RPH;
                const bool must = need[b] <= jj + 1 || jj == NS - 1;
                const bool fits = c < MAXDS && use[jj] + op_cost(ok_[b]) <= CAP &&
                                  need[b] <= jj + (tr ? LOOKT : LOOK);
                if (!(must || fits)) continue;
                at[b] = jj;
                use[jj] += op_cost(ok_[b]);
                ++c;
                placed[b] = true;
                --left;
                if (need[b] - jj < 4) ++late;
            }
        }
        for (int a2 = 1; a2 < n; ++a2)   // stable sort by issue slot
            for (int b = a2; b > 0 && at[b - 1] > at[b]; --b) {
                int t;
                t = ok_[b];
                ok_[b] = ok_[b - 1];
                ok_[b - 1] = t;
                t = oi[b];
                oi[b] = oi[b - 1];
                oi[b - 1] = t;
                t = need[b];
                need[b] = need[b - 1];
                need[b - 1] = t;
                t = at[b];
                at[b] = at[b - 1];
                at[b - 1] = t;
            }
        // ---- the exchange write of the own dS (b128): the only DS op of its slot ----
        {
            int ins = 0;
            while (ins < n && at[ins] <= xslot) ++ins;
            for (int b = n; b > ins; --b) {
                ok_[b] = ok_[b - 1];
                oi[b] = oi[b - 1];
                need[b] = need[b - 1];
                at[b] = at[b - 1];
            }
            ok_[ins] = WX;
            oi[ins] = 2;
            need[ins] = -1;
            at[ins] = xslot;
            ++n;
            after_x = n - 1 - ins;
        }
        nop = n;
        int f = 0;
        while (f < nop && at[f] < 0) ++f;
        ntop = f;
        for (int jj = 0; jj < NS; ++jj) {
            first[jj] = f;
            while (f < nop && at[f] == jj) ++f;
        }
        first[NS] = f;
        for (int b = 0; b < nop; ++b)
            if (ok_[b] == RPL || ok_[b] == RPH) after_pf = nop - 1 - b;
        // ---- waits, right before MFMA jj when it needs an op no earlier wait covers (MFMA 0
        // always: it also drains the previous iteration); a wait covers every op issued before it
        // that MFMAs jj .. jj + G - 1 need ----
        int done = 0;
        for (int jj = 0; jj < NS; ++jj) {
            wait[jj] = -1;
            const int issued = jj == 0 ? ntop : first[jj];
            int req = 0, tgt = 0;
            for (int b = 0; b < issued; ++b) {
                if (need[b] == jj) req = b + 1;
                if (need[b] >= jj && need[b] < jj + G && at[b] <= jj - 1 - AGE) tgt = b + 1;
            }
            if (jj > 0 && req <= done) continue;
            tgt = tgt > req ? tgt : req;
            int w = issued - tgt;
            w = w > 15 ? 15 : w;
            wait[jj] = w;
            done = issued - w > done ? issued - w : done;
        }
        // ---- move a wait (emitted after slot jj - 1's work) off the end of a DMA slot or a full
        // slot: before MFMA jj - 1, if every op it must cover was issued before slot jj - 1 and no
        // wait is there already ----
        for (int jj = NS - 1; jj > 1; --jj) {
            if (wait[jj] < 0) continue;
            bool heavy = jj - 1 == xslot;
            for (int k = 0; k < NDMA; ++k) heavy |= dma[k] == jj - 1;
            if (!(heavy || use[jj - 1] + C_WAIT > CAP) || wait[jj - 1] >= 0) continue;
            const int tgt = first[jj] - wait[jj];   // ops [0, tgt) complete
            if (tgt > first[jj - 1] || (tgt > 0 && at[tgt - 1] > jj - 2 - AGE)) continue;
            wait[jj - 1] = first[jj - 1] - tgt;
            wait[jj] = -1;
        }
    }
    constexpr int nwait() const {
        int c = 0;
        for (int jj = 0; jj < NS; ++jj) c += wait[jj] >= 0;
        return c;
    }
    constexpr int why() const {   // 0 = ok, else the failed check
        using namespace dq_sched;
        // every op is issued in a slot before the one that needs it, and a wait at or before that
        // slot covers it
        int done = 0;
        for (int jj = 0; jj < NS; ++jj) {
            if (wait[jj] >= 0) {
                const int issued = jj == 0 ? ntop : first[jj];
                if (issued - wait[jj] > done) done = issued - wait[jj];
            }
            for (int b = 0; b < nop; ++b)
                if (need[b] == jj && (b + 1 > done || at[b] >= jj)) return 1000 + b;
        }
        if (wait[0] < 0) return 1;
        if (DQ && NS != NSD + NQ) return 2;
        for (int k = 0; k < NDMA; ++k)
            if (dma[k] <= row || (k && dma[k] <= dma[k - 1])) return 3;
        if (st[0] <= dma[NDMA - 1] || st[3] >= NS || vslot <= dma[NDMA - 1] || aslot >= NS)
            return 4;
        if (xslot < endsd[1] + SMD + 14) return 6;
        if (oslot >= vslot || vslot + 1 >= NS) return 7;
        if (!(first[NS] == nop && after_x <= 15 && xslot < NS && nop <= NOPMAX && NS <= NSMAX))
            return 5;
        return 0;
    }
    constexpr bool ok() const { return why() == 0; }
};

}   // namespace opus_sparse_mla_bwd::gfx950
