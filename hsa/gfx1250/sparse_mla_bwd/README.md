# Sparse MLA backward, Q/K 576 and V/O 512 (gfx1250 B0)

`aiter.ops.opus.sparse_mla_bwd` runs these kernels on gfx1250 (its sp3 backend, the default for
the calls that it takes; `AITER_ENABLE_SPARSE_MLA_BWD_OPUS=1` runs OPUS instead) through
`aiter/ops/sparse_mla_bwd_asm.py` and `csrc/py_itfs_cu/asm_sparse_mla_bwd.cu`, whose argument
structs give each kernel's argument layout. The `opus_k1_*.co` objects beside them are the OPUS
backend's asm kernel 1 (`K1_ASM` in `aiter/ops/opus/sparse_mla_bwd.py`).

| Code object | Computes | Runs at | Work item of one workgroup |
|---|---|---|---|
| `sparse_mla_bwd_odo512.co` | delta = rowsum(o * do), fp32 | every call | 128 rows of [T * H] |
| `sparse_mla_bwd_d576_single.co` | dq and dkv | H = 64 | 1 token: 64 rows |
| `sparse_mla_bwd_d576_g2.co`, `_g4.co`, `_g8.co` | dq and dkv | H = 32, 16, 8 | 2, 4, 8 tokens: 64 rows |
| `sparse_mla_bwd_d576_h12.co`, `_h24.co`, `_h48.co` | dq and dkv | H = 12, 24, 48 | 5, 2, 1 tokens: 60, 48, 48 of 64 rows |
| `sparse_mla_bwd_d576_m96.co` | dq and dkv | H = 96 | 1 token: 96 rows |
| `sparse_mla_bwd_d576_m96_g2.co`, `_m96_g3.co`, `_m96_g4.co` | dq and dkv | H = 48, 32, 24, when they cost less | 2, 3, 4 tokens: 96 rows |
| `sparse_mla_bwd_d576_single_split.co` | dq, and the P and dS records of the split path's kernel 2 | H = 64 with the split path on, when it costs less | 1 token: 64 rows |
| `sparse_mla_bwd_d576_single_gated.co` | dq and dkv | H = 64 with the split path on, when the fused path costs less | 1 token: 64 rows |
| `sparse_mla_bwd_d576_g4_split.co` | dq, and the P and dS records of the split path's kernel 2 | H = 16 with the split path on, when it costs less | 4 tokens: 64 rows |
| `sparse_mla_bwd_d576_g4_gated.co` | dq and dkv | H = 16 with the split path on, when the fused path costs less | 4 tokens: 64 rows |
| `sparse_mla_bwd_d576_h12_split.co` | dq, and the P and dS records of the split path's kernel 2 | H = 12 with the split path on, when it costs less | 5 tokens: 60 of 64 rows |
| `sparse_mla_bwd_d576_h12_gated.co` | dq and dkv | H = 12 with the split path on, when the fused path costs less | 5 tokens: 60 of 64 rows |

The main kernels take one workgroup of 4 wave32 per item, 1,024 VGPRs and 327,680 B of LDS. Item
i holds g tokens, rows [i g H, (i + 1) g H) of the flattened [T * H] view (the last item of the
H = 12 and 24 kernels may be short), and walks list i of `aiter/ops/sparse_mla_bwd_prepass.py` in
tiles of 32 KV rows. Waves on XCCs 4-7, the second AID, add their dkv into a second fp32 buffer,
which the caller adds to dkv after the kernel, so each buffer's atomics stay in one AID's L2. The
H = 24 and 48 builds leave out the work of their unused fourth 16-row M-tile (`IDLEQ`). The H = 12
and 48 builds keep each KV tile's two latent halves and its RoPE part in separate 64-KB LDS
segments, a segment serving one CU at a time, and order their waves' reads so that the WGP's two
CUs use different segments at once (`SEG`). All the 64-row builds but `_h24` take each tile's first
44 dkv atomics in return form, which count on the load counter, a second queue, instead of the
store counter (`RETA` = 44). The M96 builds and the 64-row single, G2, G4, G8, H12 and H24 builds load
G2's first B fragment under the exchange barrier's wait (`G2B0`), and the M96 builds load the gather
indices of tile t + 2 at tile t's head (`IDXE`). The M96 builds keep 26 of G3's and G4's B fragments,
item rows of Q and dO that G3 and G4 would otherwise read from LDS every tile, in registers for the
whole item (`RB` = 26). They make room for them by keeping the packed dS and P in G2's A registers
(`PDA`), lse and delta in 1 KB of LDS after the exchange, reloaded each tile for the softmax (`LSL`),
by computing the dq store and lse / delta load addresses where they're used (`VA`), and by putting 16
of the fragments on the C operands' VGPR bank instead of padding them onto their own, keeping the
scratch registers of an item's start and end in the B-fragment pool and stepping the ring addresses
by the slot change instead of rebuilding them from base registers (`RBX` = 3). The 6 B fragments after the resident
ones load during G2 into the S and dP registers, free from the softmax to the next tile (`PF`), and the next tile's
dkv row offsets are converted in G4's last WMMA slots instead of after the swaps (`TSL` = 3), as are
the half swaps of dkv lines 0-2, each two fragments after the line's last WMMA (`SWE`). The 4 B fragments
after PF's, with which the B-fragment pool resumes, load early in the resident run into the pool's registers,
idle then, instead of 4 fragments before their use (`PRS` = 14). From then on
the pool loads 8 fragments ahead instead of 4, its first 6 into PF's registers once PF has read them, and the RoPE
line's first 4 G3 fragments with it; the other 2 load at RoPE G3's start (`PFP` = 2). The dkv atomics of a tile,
which the next tile issues between its WMMAs, also take slots where no WMMA runs: one per 4 VALU instructions
of the softmax, one at each exchange store and one per 2 of G2's DS loads before its first WMMA, so that fewer
of them wait for room in the queue, and G3 always waits for them to have read a C tile before it overwrites it
(`ASP4GV`). The two kv halves of a ring slot (rows 0-15 and 16-31) sit in
different LDS segments: each wave gathers its rows by two TDM ops, the 1,024 latent bytes and the 128 RoPE bytes of a
row, each padded once a row, which leaves room for half 0 at the ends of segments 3 and 1, with half 1, the exchange
and lse / delta in segment 4 (`RSP`). At each item's start
their TDM ops alternate two descriptor register sets, so that no op rewrites the descriptor of the op
issued just before it and none waits on XCNT (`XD`). The 64-row single, G2, G4, G8 and H24 builds
alternate two descriptor sets too, at the item start and in tiles 0 and 1 (`XD`), and check their
launch: an item at or past `n_items`, or whose first row is at or past `q_rows`, ends at once, and
each list's length is clamped to `n_rows` (`GRD`). They gather each wave's 8 KV rows of a tile by two TDM ops too,
the 1,024 latent bytes and the 128 RoPE bytes of a row, each padded once a row, into a 9,600-byte block of the
wave whose rows keep the bank pattern of the old 1,296-byte rows (`KVS`). All the builds write dq through LDS (the M96 builds in the ring slot no tile reads after the last), so
that each store writes two whole 256-byte pieces of dq rows (`DQR` = 2) instead of 2-byte pieces.
The 64-row builds but `_h48` also load the RoPE part's four G3 fragments in the B-fragment stream,
ahead of their WMMAs, instead of loading and draining them first (`RLA`), and run the tiles with
t + 4 < n through a tile body without the tail's checks (`STL`). The M96 builds do both too: their
RoPE G3 fragments stream with G4's pool (`RLA`), and tiles with t + 2 < n run the check-free body (`STL`). They also check their launch
like the 64-row `GRD` builds: an item at or past `n_items`, or whose first row is at or past `q_rows`,
ends at once, and each list's length is clamped to `n_rows` (`LG`).

At H = 24, 32 and 48 the choice between the 64-row and the 96-row items stays on the device. A
choose launch of the pre-pass counts the tiles of every 64th item of both layouts, over the tokens
up to the last whole 96-row item that also ends a 64-row item, prices each layout by its items and
tiles, and writes a mode word; the 96-row items need a 1% lead. The pre-pass builds the chosen
layout's lists, and the call launches both layouts' kernels, whose builds check the word at entry
(see Build): the other layout's workgroups exit there. The tokens past the 96-row items (at most
4 at H = 32) run on 64-row items in a third launch, which shares dkv and its copy with the others
and writes its own dq rows. Their lists are the last items of the 64-row lists, which are built
either way. ODO-512 overlaps the choose launch, and the launches after the first of the list
step and of the main step are any-order launches (`hipExtAnyOrderLaunch`): the tail overlaps the
96-row items, and the 96-row workgroups that exit fill the CUs the 64-row items' last workgroups
leave free.

## Build

Each `.co` is poc_kl's committed `.s` below with its kernel symbol renamed to
`_ZN5aiter<length><name>E` (`name` is the file's stem), assembled with
`amdclang++ -g -x assembler -target amdgcn--amdhsa --offload-arch=gfx1250`. The main kernels are
`XSPLIT` builds: a wave picks the dkv buffer by the XCC it runs on (`s_sendmsg_rtn_b32`
`MSG_RTN_GET_SE_AID_ID`, XCC >= 4), not by its workgroup id, which the dispatcher does not map to
XCCs in a fixed order. The 64-row `G2B0` builds also declare a 4-byte `n_wg` at offset 184, within
the 208 bytes, which they don't read and the launcher leaves 0. The M96 listings declare theirs at
offset 208, read only by the kernel's persistent builds; it is dropped from their metadata, so their
kernel arguments stay 208 bytes before the gate.

The split path at H = 64 (even T) runs the backward as two kernels
on pairs of tokens. `_single_split`, kernel 1, writes dq (as row stores, `DQR` = 2) and the P and dS
records at `ptr_dkv` and `ptr_dkv_copy` (`SPLIT` = 3, non-temporal record stores `RTH` = 1) for the
lists the pair pre-pass builds, its tile t + 1's entries loaded right after the head barrier
(`HDR`), its tiles before the last 4 run without the tail checks (`STL`) and do the next tiles'
set-up in G2's WMMA slots (`ADV`), G2's first B fragments and each wave's own dS block read before
the exchange's barrier (`G2S` = 4), tile t + 1's first G0/G1 fragments read in G2, the exchange's
barrier certifying their gather (`HPF`), all of G2's ring reads before the exchange, so that the
exchange's barrier releases the ring slot and tile t + 3's gather goes out in G2 without a head
barrier, G2 running the wave's own dS block first and its B fragments 4-8 read in G0/G1's last
fragment slots (`HBX` = 3), tiles 0-1's entries loaded at the item's setup and their gathers sent right after
the item's last Q / dO / lse / delta load, under its wait (`PGE`), Q's rows by one TDM tile op into idle LDS and
back into registers after those gathers, so that dO / lse / delta alone are the item's VMEM loads (`QTD`; not
`_h12_split`), with the fused builds' `XD` and `GRD`;
it is persistent: the
launcher runs it on `n_wg` workgroups and passes `n_wg` at offset 184, workgroup g runs items g + k
· n_wg, and a workgroup ends at entry if `n_wg` is 0 or its id is at or past it. Kernel 2,
`csrc/kernels/sparse_mla_bwd_split.cu`, adds each pair's dkv from the records into dkv and its copy
by fp32 atomics. The pre-pass picks the split or the fused path on the device and writes a mode
word: with the split path on, the fused path runs `_single_gated`, the single build with the entry
gate, and the other path's workgroups exit at entry. At H = 32 (T a multiple of 4) the pairs are of
2-token items: `_g2_split`, the same kernel 1 for them, walks the lists of the item-pair pre-pass,
kernel 2 is unchanged, and the choose launch prices the pairs as a third layout, mode word 2.
At H = 16 (T a multiple of 8) the pairs are of 4-token items: `_g4_split`, the same kernel 1 for
them, walks the lists of the item-pair pre-pass at 4 tokens an item, whose layout comes from a
map of the pair's rows and is in WORD order (each class's entries in chunks of 256 grouped by the
token mask of the item whose list they start in), kernel 2 is unchanged, the fused path runs
`_g4_gated`, the g4 build with the entry gate, and the choose launch prices the pairs against the
4-token items alone, mode word 2. At H = 12 the pairs are of 5-token items, 60 rows each, the last
pair short when T is not a multiple of 10: `_h12_split`, the same kernel 1 for them (with `SMO`, its
row masks in runs), walks the lists of the list pair pre-pass, which pairs the fused path's 5-token
lists, built in either mode; kernel 2 bounds its q rows by the lists' 60 and the call's last row; the
fused path runs `_h12_gated`, the h12 build with the entry gate, and the choose launch prices the
pairs against the 5-token items alone, mode word 2. `AITER_SPARSE_MLA_BWD_SPLIT=0` turns the split
path off.

The thirteen builds of the choices, `_g2`, `_h24`, `_h48`, `_m96_g2`, `_m96_g3`, `_m96_g4`,
`_single_split`, `_g2_split`, `_g4_split`, `_h12_split`, `_single_gated`, `_g4_gated` and
`_h12_gated`, also get an entry gate in their `.s` before assembly. Two kernel arguments follow the other 208 bytes: `ptr_mode` (offset 208) and `run_if`
(216). The prologue loads them into s[100:102] with its first kernel arguments, then loads the word
at `ptr_mode` into s103 after its first `s_wait_kmcnt 0x0`, and after its second `s_cmp_eq_u32
s103, s102` and `s_cbranch_scc1` skip an `s_endpgm`. The kernels don't touch s100-s103 before that.
The listings encode branches as raw words, so no branch may cross the gate: `_g2`, `_h24`,
`_single_gated` and `_g4_gated`, whose `GRD` entry check branches from before that place to the
kernel's end, and `_single_split`, `_g2_split`, `_g4_split` and `_h12_split`, whose item loops
branch back into their prologues, take the whole gate (the loads, two waits, the compare) right
after their third dword. With padding the gate is
256 bytes, so the code after it keeps its alignment, and the rest of each `.text` is byte-identical
to the build without it.

| Code object | poc_kl commit | `mi400/mla_bwd/shaders/` |
|---|---|---|
| `sparse_mla_bwd_odo512.co` | `4f6a5073` | `SPARSE_MLA_BWD_DV512_ODO.s` |
| `sparse_mla_bwd_d576_single.co` | `748bcbcb` | `SPARSE_MLA_BWD_D576_SINGLE_AOV_SKIP_GIP_CFS_FMT_SPR_SM2_SB_TSA_G2E_B7_RPL_XS_CP_G2B_DQR2_RLA_STL_GRD_XD_KVS.s` |
| `sparse_mla_bwd_d576_g2.co` | `748bcbcb` | `SPARSE_MLA_BWD_D576_G2_AOV_SKIP_GIP_CFS_FMT_SPR_SM2_SB_TSA_G2E_B7_RPL_XS_CP_G2B_DQR2_RLA_STL_GRD_XD_KVS.s` |
| `sparse_mla_bwd_d576_g4.co` | `748bcbcb` | `SPARSE_MLA_BWD_D576_G4_AOV_SKIP_GIP_CFS_FMT_SPR_SM2_SB_TSA_G2E_B7_RPL_XS_CP_G2B_DQR2_RLA_STL_GRD_XD_KVS.s` |
| `sparse_mla_bwd_d576_g8.co` | `748bcbcb` | `SPARSE_MLA_BWD_D576_G8_AOV_SKIP_GIP_CFS_FMT_SPR_SM2_SB_TSA_G2E_B7_RPL_XS_CP_G2B_DQR2_RLA_STL_GRD_XD_KVS.s` |
| `sparse_mla_bwd_d576_h12.co` | `4834b893` | `SPARSE_MLA_BWD_D576_H12_AOV_SKIP_GIP_CFS_FMT_SPR_SM2_SB_TSA_G2E_B7_RPL_XS_CP_G2B_DQR2_RLA_STL.s` |
| `sparse_mla_bwd_d576_h24.co` | `748bcbcb` | `SPARSE_MLA_BWD_D576_H24_AOV_SKIP_GIP_CFS_FMT_SPR_SM2_SB_TSA_G2E_B7_RPL_XS_IQ_CP_G2B_DQR2_RLA_STL_GRD_XD_KVS.s` |
| `sparse_mla_bwd_d576_h48.co` | `5b3c4b10` | `SPARSE_MLA_BWD_D576_H48_AOV_SKIP_GIP_CFS_FMT_SPR_SM2_SB_TSA_G2E_B7_RPL_XS_IQ_CP_DQR2.s` |
| `sparse_mla_bwd_d576_m96.co` | `64373bc5` | `SPARSE_MLA_BWD_D576_M96_SPR2_SM2_LA_PRE_SB_TSA_G2E_G2B0_IDXE_XD_LG_PDA_LSL2_VA_RB26F13_PF6_RES0_XS_CP_RLA_STL_TSL3_SWE_RBX3_PRS14_PFP2_ASP4GV_RSP_DQR2.s` |
| `sparse_mla_bwd_d576_m96_g2.co` | `64373bc5` | `SPARSE_MLA_BWD_D576_M96_G2_SPR2_SM2_LA_PRE_SB_TSA_G2E_G2B0_IDXE_XD_LG_PDA_LSL2_VA_RB26F13_PF6_RES0_XS_CP_RLA_STL_TSL3_SWE_RBX3_PRS14_PFP2_ASP4GV_RSP_DQR2.s` |
| `sparse_mla_bwd_d576_m96_g3.co` | `64373bc5` | `SPARSE_MLA_BWD_D576_M96_G3_SPR2_SM2_LA_PRE_SB_TSA_G2E_G2B0_IDXE_XD_LG_PDA_LSL2_VA_RB26F13_PF6_RES0_XS_CP_RLA_STL_TSL3_SWE_RBX3_PRS14_PFP2_ASP4GV_RSP_DQR2.s` |
| `sparse_mla_bwd_d576_m96_g4.co` | `64373bc5` | `SPARSE_MLA_BWD_D576_M96_G4_SPR2_SM2_LA_PRE_SB_TSA_G2E_G2B0_IDXE_XD_LG_PDA_LSL2_VA_RB26F13_PF6_RES0_XS_CP_RLA_STL_TSL3_SWE_RBX3_PRS14_PFP2_ASP4GV_RSP_DQR2.s` |
| `sparse_mla_bwd_d576_single_split.co` | `5a263206` | `SPARSE_MLA_BWD_D576_SINGLE_AOV_SKIP_GIP_CFS_FMT_SPR_SM2_SB_TSA_G2E_B9_RPL_XS_SP3_RF_SEG_PRE_G2S4_PERS_TH1_DQR2_HDR_STL_GRD_XD_ADV_HPF_HBX3_PGE1_QTD.s` |
| `sparse_mla_bwd_d576_g2_split.co` | `5a263206` | `SPARSE_MLA_BWD_D576_G2_AOV_SKIP_GIP_CFS_FMT_SPR_SM2_SB_TSA_G2E_B9_RPL_XS_SP3_RF_SEG_PRE_G2S4_PERS_TH1_DQR2_HDR_STL_GRD_XD_ADV_HPF_HBX3_PGE1_QTD.s` |
| `sparse_mla_bwd_d576_single_gated.co` | `748bcbcb` | `SPARSE_MLA_BWD_D576_SINGLE_AOV_SKIP_GIP_CFS_FMT_SPR_SM2_SB_TSA_G2E_B7_RPL_XS_CP_G2B_DQR2_RLA_STL_GRD_XD_KVS.s` |
| `sparse_mla_bwd_d576_g4_split.co` | `5a263206` | `SPARSE_MLA_BWD_D576_G4_AOV_SKIP_GIP_CFS_FMT_SPR_SM2_SB_TSA_G2E_B9_RPL_XS_SP3_RF_SEG_PRE_G2S4_PERS_TH1_DQR2_HDR_STL_GRD_XD_ADV_HPF_HBX3_PGE1_QTD.s` |
| `sparse_mla_bwd_d576_g4_gated.co` | `748bcbcb` | `SPARSE_MLA_BWD_D576_G4_AOV_SKIP_GIP_CFS_FMT_SPR_SM2_SB_TSA_G2E_B7_RPL_XS_CP_G2B_DQR2_RLA_STL_GRD_XD_KVS.s` |
| `sparse_mla_bwd_d576_h12_split.co` | `9daf65e4` | `SPARSE_MLA_BWD_D576_H12_AOV_SKIP_GIP_CFS_FMT_SPR_SM2_SB_TSA_G2E_B9_RPL_XS_SP3_RF_SEG_PRE_G2S4_PERS_TH1_DQR2_HDR_STL_GRD_XD_ADV_HPF_HBX3_SMO_PGE1.s` |
| `sparse_mla_bwd_d576_h12_gated.co` | `4834b893` | `SPARSE_MLA_BWD_D576_H12_AOV_SKIP_GIP_CFS_FMT_SPR_SM2_SB_TSA_G2E_B7_RPL_XS_CP_G2B_DQR2_RLA_STL.s` |

poc_kl `4f6a5073`, `4834b893`, `5b3c4b10`, `748bcbcb`, `9daf65e4` and `5a263206` are on branch
`jingchao/dev/mi400_mla_bwd_d576`, `64373bc5` on `jingchao/dev/mi400_mla_bwd_d576_m96`; the main
kernels' `.sp3` sources, poc_kl_sim `083c658` (`IDLEQ`), `46ba2a0` (`SEG` and `RETA`), `962dd88`
(`PERS`), `564da60` (`RTH`), `668fe93` (the 64-row `G2B0`), `5ea2bac` (the 64-row `DQR`), `63b3b86`
(`HDR`), `8f9ec9e` (`STL`), `a24d5a4` (`RLA`), `aa31fb8` (the 64-row `XD`), `3f8a630` (`GRD`), `4819524` (`KVS`),
`2d3721b` (`ADV`), `10e5dae` and `1e58d4a` (`G2S`), `63ad288` (`HPF`), `0924973` and `3cd45b4` (`HBX`;
`0924973` also h12's `SMO`), `6b0020f` (`PGE`), `21d977d` (`QTD`),
`20464c1` (M96's
`G2B0`, `IDXE`,
`PDA`, `LSL`
and `RB`), `88b6213` (M96's `XD`), `bf47bd9` (M96's `STL` and `RLA`), `fc1b1aa` (M96's `LG`),
`c9ebc78` (M96's `VA`), `ae3fa2f` (M96's `PF`), `e80bcd4` (M96's wait for G4's A fragments), `457e3c8` (M96's `TSL`), `7ff95b0` (M96's `SWE`), `15eb246` (M96's `RBX`), `1b06c1d` (M96's `PRS`), `78bdf09` (M96's `PFP`), `767eb31` (M96's `ASP`), `eea929c` (M96's `RSP`) and `f1c555d` (M96's `DQR`), are on the same
branches of poc_kl_sim.
