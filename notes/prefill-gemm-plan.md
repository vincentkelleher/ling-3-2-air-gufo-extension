# Expert GEMM: what the hardware can do (working journal)

State at 2026-11-29 (commits `e046790`, deployed digest `9e5d04dc1417`):

| item | value |
| --- | --- |
| pp2048 harness, chunk 32 | **71.9 tok/s** (median 3, 33.66 s / 2 420 rows) |
| live :8080, 2 414-token prompt | **73.45** `prompt_tokens_per_second` |
| golden set / ctest / operator grouped+MLA+KDA | 4/4 identical / 12/12 / worst diff 0 |
| defaults | grouped MoE, batched MLA, wide 32-token GEMM, vectorised expert dot |

## What is already measured (do not redo)

- Host-loop grouped MoE (502 buckets, ~6 launches each): **3.4x slower** (`IMPROVEMENTS.md`).
- Single-launch device-side grouped gather: 21.5 -> 9.7 ms/row, pp2048 29.5 -> 44.7.
- Chunk width 32 -> 256: **flat** (29.4 -> 29.4 before grouping; 71.8 -> 71.9 after grouping
  and the wide GEMM/dot2). Expert reuse across a wider chunk does not move the pass.
- Wide 32-token GEMM tile: 47.9 -> 65.6 tok/s (bit-identical).
- Vectorised int8 loads in the grouped dot (`uint4`): 65.6 -> 71.9 (1.15x stage), pair batch 4 best.
- Full-row kernel profile (2 420 rows, width 32, before the last two changes): routed MoE 42.9 %,
  chunk GEMM 26.9 %, dense GEMV 10.4 %, KDA 6.0 %, MLA 5.6 %, router 4.2 %.

After the wide GEMM and dot2 the pass is ~33.7 s: expert dot ~8.2 ms/row ≈ **59 %**, GEMM ~12 %,
dense GEMV ~10 %, KDA ~6 %, MLA ~4 %. The routed dot is now the only lever that matters.

## Hypothesis for the next experiment

The grouped dot is per-warp latency, not weight traffic and not chunk width: each warp owns one output
row and walks its bucket serially, with a serial 32-item integer sum per pair. Raising the pair batch
(8 vs 4) and vectorising loads gave only 1.15x, which is what a latency-bound inner loop does.

The open question is what the hardware can actually sustain. Before another integrated rewrite,
measure standalone on the real shapes (Q4_K/Q6_K expert rows, 8 experts per token, 512 experts,
`n_embd`, `n_ff_exp` from the model config):

1. the current `DotRowPreGroupQ4K/Q6K` grouped dot as a kernel, at 1/4/8/16 pairs per row group;
2. a packed integer dot candidate (verify `v_dot4_i32_i8`/`v_dot8` availability on gfx1151 with a
   one-line intrinsic test and disassembly before relying on it);
3. a WMMA/MFMA candidate (gfx11+ `v_wmma_i32_16x16x16_iu8` / fp16 with on-the-fly dequant) at the
   same shapes, with LDS-staged weight tiles;
4. a layout variant: expert-major contiguous weight tiles, scales and packed data separated, aligned
   to the dot's access width.

Report per variant: ms per expert-matrix pass, effective GB/s of weight reads, effective integer
TOPS, occupancy/ISA evidence (vgpr, LDS, stalls), and the implied prefill ceiling at the measured
pass composition. The goal is a measured answer to "what can this GPU do for the expert dot", not
another 1.1x tweak.

## Constraints

- Decode must not regress (19.6-19.9 tok/s) and the golden set must stay 4/4; the reference paths
  stay in the tree.
- Bit-identical is not required for a candidate that is measured acceptable (logit/top-k/golden
  checks), but the reference and the candidate must stay selectable.
- The serving path uses 32-row passes (`descriptor.scheduling.pass_tokens = 32`); widening it is a
  separate change and the width sweep above says it is not the lever.

## Results: instruction-level probes (2026-11-29, lane a679c991)

ISA verified on gfx1151 by compiling, running and disassembling probes: `v_dot4_i32_i8` and
`v_wmma_i32_16x16x16_iu8` / `v_wmma_f32_16x16x16_f16` encode and produce correct values;
`v_mfma_*`, `v_dot2_i32_i16` and `v_wmma_f16_16x16x16_f16` are not available.
`__builtin_amdgcn_sdot4` is absent, so inline asm was used. Disassembly of the device-only stream:
261 `v_dot4_i32_i8`, 5 `v_wmma_i32_16x16x16_iu8`, 1 `v_wmma_f32_16x16x16_f16`.

Sustained peaks: **53.0 int8 TOPS** (WMMA iu8) vs **7.1 TOPS** (v_dot4). The current grouped dot runs
at 0.6-2.3 TOPS — 10-30 % of the dot4 peak and 1-3 % of the matrix-core peak. It is
schedule/latency-bound, not instruction-bound.

| matrix (chunk 32, 1.28 pairs/bucket) | engine dot | v_dot4 | packed |
| --- | --- | --- | --- |
| gate | 1.40 ms | 1.56 | 1.87 |
| up | 2.99 | 3.45 | 4.68 |
| down (Q6_K, 768 cols = 3 K-blocks) | 9.22 | **7.09** (p=2) | 8.97 |

The down matrix leaves 3 of 32 lanes active (35 GB/s where the gate runs at 158 GB/s). Spreading its
3 blocks across the warp is a measured 1.30x on that matrix (~1.12x end to end, ~76.6 tok/s). The
dot4 variant is **not** bit-exact yet (worst diff 2.77 / 1.2e3 / 794) and must not be integrated as-is.

The lane's worktree was discarded before its commit could be recovered: `tools/expert_gemm_bench.hip`
is gone and the numbers above come from its run artifact. Recreate the harness in the next lane and
commit it early.

**Next:** a tiled WMMA iu8 expert GEMM (16x16x16) with LDS-staged, on-the-fly dequantised Q4_K/Q6_K
weight tiles, measured on the same shapes against the 53 TOPS peak, plus the down-matrix lane fix in
the existing float dot (reduction order changes, so it needs the golden/top-k check, not bit-equality).

## Results: tiled WMMA iu8 expert GEMM measured (2026-11-29, lane 8d67107f)

Harness: `tools/expert_gemm_bench.hip` (committed, standalone hipcc, no engine
dependency). Two kernels over the same synthetic-but-format-valid data and the
same bucket list: the engine's grouped float dot (`DotRowPreGroupQ4K2/Q6K2`
copied verbatim from `src/hip/kernels.hip`, one warp per (expert, output row),
pairs batched 4/2/1) and the tiled kernel (16x16x16 int8 matrix cores, weight
codes dequantised on the fly into double-buffered XOR-swizzled LDS tiles, the
engine dot's per-(block, group) float scale applied after the integer
accumulation). Run: `hipcc -O3 --offload-arch=gfx1151 tools/expert_gemm_bench.hip
-o egbench`, then `egbench <buckets> <rows|mix32|mix256> <reps>`; `egbench
selftest` runs the fragment probes.

**Shapes verified from the pinned GGUF** (parsed the tensor table, `dim0 = K`,
`dim1 = N`, `dim2 = experts`) -- and one correction to the earlier note:
`ffn_up_exps` is **Q6_K**, not Q4_K, which is why up costs 2x gate at the same
shape:

| tensor | type | N | K | bytes/row | MB/expert |
| --- | --- | --- | --- | --- | --- |
| ffn_gate_exps | Q4_K | 768 | 2560 | 1440 | 1.106 |
| ffn_up_exps | **Q6_K** | 768 | 2560 | 2100 | 1.613 |
| ffn_down_exps | Q6_K | 2560 | 768 | 630 | 1.613 |

**Baseline reproduction.** The standalone engine dot over 200 active buckets at
the chunk-32 mix (72 % of buckets 1 pair, 28 % 2 pairs, mean 1.28) measures
gate 1.337 ms, up 2.899 ms, down 9.062 ms -- against the in-situ per-pass costs
in this note (1.40 / 2.99 / 9.22). The harness is measuring the engine's kernel,
not a re-derivation.

**Row sweep, 200 buckets, medians of 3, paired repeats** (ms; GB/s of weight
reads in brackets):

| rows/bucket | gate dot | gate wmma | up dot | up wmma | down dot | down wmma |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.327 (167) | 2.268 (98) | 2.802 (116) | **2.050** (158) | 8.732 (37) | **1.911** (172) |
| 2 | 1.597 (139) | 2.260 (98) | 3.193 (102) | 2.053 (158) | 10.046 (33) | 1.916 (171) |
| 4 | 1.760 (126) | 2.261 (98) | 4.283 (76) | 2.057 (158) | 13.001 (25) | 1.938 (169) |
| 8 | 2.900 (76) | 2.278 (97) | 8.580 (38) | 2.113 (154) | 25.514 (13) | 1.960 (167) |
| 16 | 5.430 (41) | 2.312 (96) | 17.424 (19) | 2.116 (153) | 50.599 (6) | 2.033 (161) |
| 32 | 10.541 (21) | 2.995 (74) | 36.679 (9) | 2.924 (111) | 100.895 (3) | 2.828 (116) |
| **mix32** | **1.337 (165)** | 2.247 (98) | 2.899 (112) | **2.054 (158)** | 9.062 (36) | **1.914 (171)** |

The tiled GEMM is flat in bucket size up to 16 rows (it is weight-traffic bound:
every bucket reads its expert matrix once whatever its row count), while the dot
grows linearly in pairs. Crossover, plotted from the table: **gate** at ~6 rows
per bucket (dot 1.76 ms at 4 rows, 2.90 at 8, tiled flat at 2.26); **up** at 1
row (the dot is already slower at one pair); **down** at 1 row and by a factor of
4.6 there. TOPS is never the limit: the best number in the table is 8.9 int8
TOPS (down, 32 rows) against the 53 TOPS matrix-core peak, because every column
runs at 36-172 GB/s of weight reads, not at the instruction limit.

**ISA evidence.** `hipcc -O3 --offload-arch=gfx1151 -x hip -S --cuda-device-only`
on the bench emits **97** `v_wmma_i32_16x16x16_iu8`; the inner loop of
`WmmaExpertGemmKernel` holds one per 16-deep K step, back to back with
`ds_read_b32` for the LDS tile and the A-fragment loads. The wave32 form is
reached through `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(neg_a, a, neg_b, b,
c, clamp)` -- there is no `_w64` builtin on this target; the builtin takes
`v4i32` for each source and `v8i32` for the accumulator, i.e. **16 bytes per lane
of operand space for a 16x16 int8 matrix**, twice what the values need.

**Numerics: the engine path matches, the tiled path does not (open).** The engine
dot in the harness reproduces an exact double-precision evaluation of its own
formula to 2-3e-5 (Q6_K up/down) and to ~5e-1 %-scale on Q4_K (large absolute
values, |value| ~ 1e3), so the data generation, the activation quantisation and
the reference are right. The tiled result is off by O(1e3): the fragment packing
below is *not* yet the hardware's, so the timings above are a throughput ceiling,
not an integrable kernel. Do not claim bit-equality (or any equality) for this
path yet, and do not claim the golden set would survive.

What the probes (kept in `egbench selftest`) do establish about the gfx1151
wave32 IU8 fragment map, because they cost a lane a full iteration last time:

- With all 16 operand bytes per lane set to 1 on both sides, every D element is
  **16**, and D is 8 int32 per lane with `row = dword + 8*(lane/16)`,
  `col = lane % 16` (a single A value lights exactly one D row = 16 positions,
  a single B value lights exactly one D column half = 8 positions).
- A: only lanes `{0,2,4,...,14}` and `{17,19,...,31}` contribute, one 16-byte
  lane per row (16 rows), and a lane's 16 bytes behave as 16 consecutive
  elements of that row: `A(lane 0, byte 0) x B(lane 0, byte 0)` gives exactly
  `D[0][0] = 1`, and no other byte of lane 0 matches B's byte 0.
- Rows fed by lanes 0-14 see only B lanes 0-15, rows fed by lanes 17-31 see only
  B lanes 16-31, so the operand space carries a 16-row x 32-deep int8 window
  while each row still accumulates 16 terms.
- The mapping is *not* the obvious wave64 layout (lane -> row, 8 bytes per lane):
  the natural guesses `lane/2 -> row, k = 8*(lane%2) + j` and "one int8 per
  16-bit slot" are both excluded by the probes above.

So the next step on this line is small and concrete: finish the packing with
`egbench selftest` (it prints the D positions lit by every one-hot A lane, every
one-hot B lane, and the A/B k-matches), then re-run the table. Everything else
in the harness -- shapes, baseline, bucket model, LDS staging, scale
application, timing -- is in place.

**Verdict so far.** A tiled WMMA iu8 expert GEMM is worth integrating *if the
gate's staging cost is fixed*: at the real chunk-32 bucket distribution it takes
the three matrices from 13.3 ms to 6.2 ms (**2.1x** on the expert stage), because
it takes `down` from 9.06 to 1.91 ms (**4.7x**, the lane-starvation fix without
touching the float dot at all) and `up` from 2.90 to 2.05 ms (**1.4x**), while
the **gate regresses to 0.59x** (2.25 ms against 1.34, only 98 GB/s where the
unmodified dot already reaches 165 GB/s). The gate is not bandwidth bound: it
runs the same 10 K-blocks per row as `up` on 30 % fewer bytes and is 10 % slower,
so the Q4_K LDS staging (`16` dword stores + 16 loads per lane per 256-block,
plus a per-group `Q4ScaleMin`) is the cost to attack -- a 32-deep mma, if the
packing confirms one, halves both the mma count and that per-group scaling work
and would put the gate under 1.2 ms. Until the packing is validated the 2.1x is
a ceiling, not a result: integrate nothing from this line yet, and keep the
down-matrix lane fix (`LING3_DOWN_SPREAD`) as the next *safe* step since it
touches only the existing, already-validated dot.

## Results: the wave32 IU8 fragment map, and a correct tiled GEMM (2026-11-29, lane d56d2bd2)

The packing is **resolved and verified**. It was not a permutation guess away: the
wave32 IU8 operand space is asymmetric, only half of A's lanes carry data, and
`neg_a`/`neg_b` are not negations.

**Method.** `tools/wmma_iu8_layout_probe.hip` extracts the map with no assumption
about it, using only facts that hold for any 16x16x16 integer product: (i) a
one-hot byte in one operand with the other operand all ones lights the D elements
of exactly one operand row/column, so equal lit sets identify slots that share a
row/column; (ii) for a one-hot B byte, D carries the A byte with the same k, so
writing the bitplanes of the A slot index into A recovers, for every D element,
which A slot fed it. That yields the rows, the columns, the k correspondence and
the D map in one pass, and then a random signed x signed product checks itself
against a scalar reference.

**The map on gfx1151** (operand space is 4 dwords = 16 int8 per lane):

| operand | layout |
| --- | --- |
| A, 16 rows x 16 k, signed | row r lives in lane `2r` for r < 8 and `2r + 1` for r >= 8; that lane's 16 bytes are k 0..15. The other 16 lanes are dead (256 of 512 slots unused). |
| B, 16 cols x 16 k, signed | column c lives in lanes `c` and `c + 16`, 16 bytes = k 0..15 (2x replication, which is why 512 operand bytes carry a 256-value matrix). |
| D, 8 int32 per lane | `(lane L, dword d)` = row `d + 8*(L/16)`, column `L % 16`. |
| signs | `neg_a` / `neg_b` select each operand's **signedness**, they do not negate: both false is unsigned x unsigned, both true is signed x signed. Ignoring this alone is worth O(1e3) on int8 activations. |

`A(lane 0, byte 0) x B(lane 0, byte 0) = D(0,0)` and byte j is k j on both sides,
so the k order is the identity inside a group; what the previous lane could not
guess was the *lane* map, not the byte order.

**Everything else in the previous bench kernel was also wrong**, which is why the
map alone did not fix it. Four defects, all found by tests that can fail:

1. the activation fragment was addressed at `16*t` inside the block instead of
   `256*b + 16*t`, so every K block re-read block 0's codes;
2. the staging pointer used the consuming lane's weight row instead of the
   staging lane's;
3. the launcher ran `kThreads` (8 warps) where the kernel accounts for
   `kWmmaWarps` (4), so warps 4-7 read out-of-bounds LDS and overwrote the next
   block's output columns;
4. `__syncwarp()` is a convergence intrinsic, not a memory fence, so the compiler
   could move the double-buffered LDS stores across it (the staging now uses
   `__syncthreads()`; a Q6_K 210-byte block also puts the group scales at a
   non-4-byte-aligned address for odd block indices, so they are read as bytes).

Defects 1, 2 and 4 were invisible while the self test used constant activations
and one block; the self test now sweeps block count, column tiles, expert count
and row count with row- and k-dependent activations and distinct per-group and
per-block scales.

**Self test (`egbench selftest`), all passing:**

| check | result |
| --- | --- |
| (a) all-ones 16x16x16 tile | 256/256 D elements = 16, tile sum 4096 |
| (b) one A byte x one B byte, 4 spots incl. row 9 and 15 | exactly one D element lit, at the expected (row, col) |
| (c) random signed x signed 16x16x16 vs scalar reference | max abs diff **0** |
| (d) LDS staging + swizzle round trip vs the reference Q6_K decode | 0/4096 centred codes wrong |
| (e) the real kernel, K in {256, 512, 768, 2560}, N in {64, 128, 256}, up to 3 experts and 2 rows | 0/2688 outputs wrong (exact) |

**(c) against the engine dot in the full bench**, 200 buckets, medians of 5,
scale applied after the integer accumulation exactly as the engine dot does it:

| matrix | max abs diff vs engine (mix32) | max rel | full row 0 (2560 columns) | vs exact double reference |
| --- | --- | --- | --- | --- |
| gate Q4_K | 4.6e+00 | 8.0e+00 | 7.9e+00 | **7.9e-06** |
| up Q6_K | 9.2e-05 | 2.6e-06 | 1.1e-04 | 6.4e-05 |
| down Q6_K | 4.6e-05 | 2.2e-06 | 6.1e-05 | 4.4e-05 |

The Q4_K row is the engine's own float accumulation, not this path: against the
exact double evaluation of the same formula the tiled GEMM is at 7.9e-06 while
the engine dot is at 4.6e+00 (that is the "5e-1 %-scale on Q4_K, |value| ~ 1e3"
already noted above, i.e. the *engine* is the less accurate one here). Bit
equality is therefore not the criterion and is not achieved; agreement at
1e-5 relative is, and it holds for both quants and for 1..32 rows per bucket.

**Re-measured table** (200 buckets, medians of 5, ms, GB/s of weight reads):

| rows/bucket | gate dot | gate wmma | up dot | up wmma | down dot | down wmma |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **1.324** (167) | 2.210 (100) | 2.797 (116) | **1.546** (210) | 8.732 (38) | **1.510** (217) |
| 2 | **1.586** (140) | 2.212 (100) | 3.214 (101) | **1.534** (212) | 10.043 (33) | **1.529** (214) |
| 4 | **1.760** (126) | 2.234 (99) | 4.283 (76) | **1.551** (211) | 12.998 (25) | **1.551** (211) |
| 8 | 2.924 (76) | **2.234** (99) | 8.512 (38) | **1.555** (209) | 25.533 (13) | **1.608** (204) |
| 16 | 5.400 (41) | **2.216** (100) | 17.399 (19) | **1.584** (205) | 50.622 (7) | **1.681** (195) |
| 32 | 10.535 (21) | 11.275 (20) | 36.730 (9) | **1.915** (169) | 100.979 (3) | **2.321** (141) |
| **mix32** | **1.331** (166) | 2.214 (100) | 2.907 (112) | **1.522** (213) | 9.069 (36) | **1.506** (218) |

Changes against the previous table: `down` is 1.51 ms at mix32 (not 1.91) and
`up` 1.52 (not 2.05) -- the correct kernel is *faster* than the broken one,
because it reads one 16-byte weight quad per lane per mma instead of two
2-dword loads, and the Q4_K gate no longer collapses at 32 rows (11.3 ms
against 2.995 before, 0.93x of the dot instead of 0.28x). The gate still loses
to the dot up to 16 rows (crossover now between 4 and 8 rows, from the table:
dot 1.76 at 4, 2.92 at 8, tiled flat at 2.22) -- the Q4_K LDS staging and the
per-group `Q4ScaleMin` remain the cost to attack, and Q4_K still pays the
`dmin*m*sum(q)` term with a per-group activation-sum read that Q6_K does not
need (centring the Q6_K codes at 32 in the staging step cancels it).

**Expert stage at the real chunk-32 bucket mix**: dot 1.331 + 2.907 + 9.069 =
**13.31 ms** per pass -> tiled 2.214 + 1.522 + 1.506 = **5.24 ms**, but only if
the gate is switched too. With the gate left on the dot (its measured
crossover), up + down go 11.98 -> 3.03 ms and the expert stage becomes
**4.36 ms**, i.e. **3.05x** on the two Q6_K matrices and 13.31 -> 4.36 ms
(**3.05x**) on the whole stage. Against the previous note's 13.3 -> 6.2 ms
ceiling, the corrected kernel does better: 13.3 -> 4.4 ms.

**Next: integrate** (not done in this lane -- the work above used the clock, and
a half-integrated dispatch is worse than none):
1. `src/hip/moe.hip` / the kernel dispatch: call the tiled GEMM for `down` (Q6_K)
   and `up` (Q6_K) whenever the bucket has >= 1 row, keep `DotRowPreGroup*` for
   `gate` (Q4_K) below 6 rows, all behind `LING3_WMMA_MOE=1`.
2. Prerequisites the kernel needs from the engine: the activation tile already
   in the `q8` layout it reads (row-major int8, `256*b + 16*t` addressing), the
   per-(row, block) activation scales, and `out_rows` a multiple of 16 (768 and
   2560 both are); the kernel launches `kWmmaWarps` (4) warps per block, not 8.
3. Then the acceptance set: operator grouped checks vs per-row, golden 4/4,
   `ctest -R '^ling3_air'`, and pp2048 median of 3 at chunk 32 against the
   current 71.9 tok/s, with decode unchanged at 19.6-19.9.

## Results: integrated — the tiled GEMM is the routed expert path (2026-11-29, lane 4997a3a7)

The tiled kernel from the previous section now runs inside the engine, behind
`LING3_WMMA_MOE=1` (opt-in; the prepared dot stays the default until the parent
decides to flip it).

**What moved.** `GroupedExpertWmmaGemvKernel` (`src/hip/kernels.hip`) is the bench
kernel with the engine's bucket ABI instead of the bench's packed one: it takes
`counts`/`offsets`/`pair_slots` and `divisor`, so a bucket's activation row is
`pair_slots[offset + row] / divisor` (the token row for gate/up, the pair row for
down), and it writes `y[pair * out_stride + n]` like `GroupedExpertGemvKernel`.
Two more differences from the bench: the Q4_K activation sums are read in the
engine's per-32 layout (`sums + index * blocks * 8`, one entry per 32-code group,
instead of the bench's per-16 layout summed in pairs), and a bucket wider than 16
rows loops over 16-row tiles, re-staging the weight tile per tile (the bench only
ever measured one tile per bucket). `LaunchGroupedExpertGemmWmma` is the launcher;
`LaunchMoeGatherGroupedWmma` (`src/hip/moe.hip/.hpp`) is `LaunchMoeGatherGrouped`
with one `bool wmma`, sharing the bucket build, the activation quantisation and the
combine. Dispatch is per bucket: up and down take every bucket with at least one
row, the Q4_K gate only buckets at or above its measured 6-row crossover, and
`GroupedExpertGemvKernel` takes the rest through a new `min_rows` argument (it
skips the buckets the tiled path owns, so no bucket is computed twice).
Decode is untouched: the grouped path still needs `M > 1`, and every decode step
takes the per-row loop.

**Acceptance, all measured in this lane** (chunk 32, `LING3_PREFILL_CHUNK=32`,
`LING3_PROMPT_FILE=/work/pp2048.txt`, interleaved off/on repeats, medians of 3):

| check | result |
| --- | --- |
| operator suite, grouped tiled vs per-row (14 rows, 4 experts, top-2) | max abs **3.1e-2**, max rel **1.2e-4** (bound rel 1e-3, abs 1e-1; the abs figure is one 2^-5 step on a large output) |
| operator suite, whole file | 6 pre-existing stale failures (delta rule x2, router x2, `moe gather`, `gemm Q8_0`), no new ones |
| golden set, chunked off / on | **4/4 token-identical both ways** |
| `ctest -R '^ling3_air'` | **12/12 passed** (2 vision tests skipped), knob off |
| pp2048, knob off | 33.79 / 33.78 / 33.85 s = **71.61 tok/s** median |
| pp2048, knob on | 25.85 / 25.87 / 25.87 s = **93.54 tok/s** median (**1.31x**) |
| routed-MoE stage (`LING3_MOE_TIMING`) | **262.0 -> 159.8 ms per 32-row pass** (19.9 -> 12.1 s per run, **1.64x**) |
| decode 32 steps, paired | off 19.67 / 19.43 / 19.44, on 19.66 / 19.44 / 19.44 -> **unchanged** (within 0.01 tok/s) |
| pp2048 end-to-end | same greedy token (`678`) and same text with the knob off and on |

**The 140-150 tok/s the bench predicted did not materialise: 93.5.** The bench's
13.3 -> 4.36 ms per matrix pass became a measured **262 -> 160 ms per chunk pass**,
i.e. 5.1 ms saved per layer-pass against the 8.9 ms predicted, and the tiled
matmuls cost ~8.0 ms per layer-pass in situ against the 4.4 ms the bench measured.
The gap is not the arithmetic (the operator and golden checks above bound it) and
not the dispatch (the gate's tiled launch is empty at chunk 32 and costs a few tens
of microseconds): the likely causes are the two the bench could not see -- the
engine's buckets are **heavy-tailed** (the router sends 6-16 rows to hot experts, so
`down` and `up` pay the extra weight re-read of `ceil(count/16)` row tiles where the
bench assumed 1.28 rows) and a bucket's activation rows are **scattered** across the
chunk's activation buffer (`pair_slots` order) where the bench read contiguous rows.
Attacking either means one weight-staged pass per bucket for up to 32 rows (MT=2 in
the bench's terms: measured 2.32 ms for `down` at 32 rows against 1.51 at 1 row) or
a pre-gathered activation tile per bucket; both are bench-visible next experiments,
not guesses.

**Where it stands.** 71.6 -> 93.5 tok/s (+31 %) with decode bit-identical and the
dot one env var away, so the remaining lever is still the expert stage: 160 ms of a
25.9 s pass is now 47 % of it, and ~47 ms of that is still the Q4_K gate on the dot.

**Next:** (1) flip `LING3_WMMA_MOE` to the default once the parent accepts these
numbers (the knob and the dot stay); (2) bucket-shaped activation gather or an MT=2
row tile to close the 8.0 -> 4.4 ms gap; (3) the Q4_K gate's LDS staging, the same
item that was on the list before this integration.

## Tiled WMMA iu8 integrated: 71.9 -> 93.9 tok/s (2026-11-29)

The wave32 IU8 fragment map is measured (tools/wmma_iu8_layout_probe.hip): A row r in lane 2r (r<8)
or 2r+1 (r>=8) — half of A's lanes carry nothing; B column c in lanes c and c+16 (2x replication);
D at (lane L, dword d) = row d + 8*(L/16), column L%16; and `neg_a`/`neg_b` are *signedness
selectors*, not negation. With that map the tiled GEMM matches the engine dot to 4.6e-05..9.2e-05 abs
in the standalone bench, and the engine dispatch (up/down from 1 row, Q4_K gate from 6 rows) gives:

| check | result |
| --- | --- |
| pp2048, chunk 32 | dot 71.8 -> **93.86-93.88** median of 3 (25.78 s per pass) |
| routed-MoE stage | 262.0 -> 159.8 ms/pass (1.64x) |
| operator grouped case | 3.1e-2 abs / 1.2e-4 rel (scattered bucket rows; bench was 5e-5) |
| golden set | **4/4** token-identical |
| decode | 19.67/19.43 vs 19.66/19.44 (unchanged) |
| live :8080, 2 414-token prompt | **94.45** `prompt_tokens_per_second` |
| deployed | install digest `cf6714907c25` |

Width is still flat (93.9-95.6 from 32 to 256 rows) because the buckets are heavy-tailed: a bucket of
20 pairs needs two 16-row tiles, so its weight tile is read twice, and the activation rows a tile
reads are scattered by pair index. The in-situ gain (5.1 ms/layer) is below the bench's 8.9 ms/layer
for exactly that reason.

**Next:** stage each bucket's activation rows contiguously (a gather into the scratch the tiled path
already owns) and run two 16-row MMAs from one LDS weight tile, so a 32-row bucket reads its weights
once. That is the measured gap between the bench and the engine, and the step toward 200+ tok/s.

## 256-row serving passes: 93.9 -> 105.0 harness, 106.8 live (2026-11-29)

Two width measurements were wrong before this: the harness takes the engine's chunk width from
`LING3_CHUNK_SIZE` (`LING3_PREFILL_CHUNK` only selects the chunked path), and the serving runner
clamped every prefill step to 32 rows (`runner.cpp`, `std::min(max_input_tokens, 32)`) even after
`pass_tokens` was raised. With the chunk width actually varied:

| engine chunk | pp2048 tok/s (2 runs) |
| --- | --- |
| 32 | 94.55 / 93.95 |
| 64 | 99.95 / 99.99 |
| 128 | 103.43 / 103.43 |
| 256 | 104.89 / **105.02** |

The runner now clamps to `Engine::kPrefillChunkRows` (256, the buffer width) and the descriptor feeds
256-row passes with 256-row prefill alignment. Live :8080, 2 414-token prompt: **106.85**
`prompt_tokens_per_second`, Paris `stop` 1 token, deployed digest `7a980f9f6b74`.

Next: a fresh full-row kernel profile at 256 rows to pick the largest remaining stage rather than
guessing (the 32-row profile is no longer representative).

## Results: Q5_K and Q8_0 through the tiled GEMM, 105 -> 169.5 tok/s (2026-11-29, lane c0776a11)

The 256-row full-pass profile named the largest remaining routed cost: the **Q5_K down matrix
(cols 768, 37.6 % of the pass)** and the **Q8_0 gate/cols-768 matrices**, none of which
`LaunchGroupedExpertGemmWmma` accepted (`kQ4K`/`kQ6K` only), so all of them fell back to the
prepared dot. Both types are now on the tiled path for every bucket.

**Q8_0** weights are already int8, so the staging step is a copy into the swizzled LDS tile (the
256 codes are 8 Q8_0 blocks; the lane's half is blocks `4a..4a+3`, tile dword `32a + 8*bi + i` holds
codes `128a + 32bi + 4i`). Each 32-code block is one mma *pair*, folded exactly like a K-quant group:
`acc` chains through the second mma, so the folded integer is the exact 32-code sum, and the fold is
`d(block) * act_scale(32-group) * total` -- the same shape as `GemvPreparedKernel<kQ8_0>`.
**Q5_K** shares Q4_K's `qs` nibbles, `scales[12]` and `Q4ScaleMin`; it adds one bit per code from
`qh`, where byte `index % 32` carries bit `index / 32`. Because a tile dword is four consecutive
codes, that bit plane is `((qh_dword >> d/8) & 0x01010101) << 4` (a shift by <= 7 keeps each masked
bit inside its own byte), OR'd into the nibbles. The fold is Q4_K's: `d*sc[g]*sum(qa) -
dmin*m[g]*sum(a)` with the prepared per-group activation sums.

Q8_0 is the one storage whose **activation** granularity differs (one scale per 32 values, which is
what `DotRow<kQ8_0>` rounds at) from the per-256 preparation the K-quants take, so a per-32
preparation was added (`LaunchQuantizeActivation32Batch`, `act_x32`/`act_x_scale32` and the per-pair
`act_pair32`/`act_pair_scale32` in `MoeGroupedWorkspace`) and is launched only when a routed matrix
is Q8_0. Using the per-256 preparation for a Q8_0 matrix instead would have changed its activation
rounding, i.e. its numerics against the per-row path.

| check | result |
| --- | --- |
| routed fallbacks at chunk 256 (`LING3_ROUTED_TRACE=1`) | **0 lines** (was 30 type=1 + 20 type=4 per pass) |
| pp2048, chunk 256, median of 3 | **169.47 tok/s** (169.68 / 169.42 / 169.47; 105.02 before) = **1.61x** |
| routed-MoE stage (`LING3_MOE_TIMING`, per 256-row chunk, all 20 layers) | 151-153 ms = ~11 % of a 14.27 s pass (was ~9 s = 39 %) |
| golden set | **4/4** token-identical (plain, arithmetic, tool-call, thinking-on, 24 steps) |
| `ctest -R '^ling3_air'` | **12/12 passed** (2 vision tests skipped) |
| decode 32 steps | 19.43-19.45 tok/s, identical with `LING3_WMMA_MOE=0` (decode never takes the grouped path) |
| operator grouped case, Q8_0 gate + Q5_K down | max abs **1.17e-2**, max rel **6.18e-4** |
| operator grouped case, Q4_K/Q6_K (unchanged) | max abs 3.13e-2, max rel 1.18e-4 |
| operator suite | the 6 pre-existing stale failures, no new ones |

**Numerics, and why Q5_K is looser than Q4_K.** Q8_0 matches the per-row dot at the same level as
the K-quants (same int8 codes, same scales, only the float fold order differs). Q5_K's 6.2e-4 rel is
the *engine's own* inconsistency, not the tile: `DotRow<kQ5K>` rounds its activation with
`QuantizedActivation` (`rintf(x / scale)`, a division) while every prepared quantiser rounds with
`x * (1/scale)`; the two disagree by one code for values near a rounding boundary, which is the
whole residual here (Q8_0/Q4_K/Q6_K all use the multiply form on both sides). The defect is
pre-existing and untouched -- changing `QuantizedActivation` to the multiply form would change the
per-row Q5_K reference the tiled path is measured against, so it is left as its own decision.

**Not done:** `tools/expert_gemm_bench.hip` was not extended to Q5_K/Q8_0 (the standalone mix32
table above is still Q4_K/Q6_K only); the numbers in the table are in-engine. Q8_0 staging costs 32
dword loads per lane per 256-code group against Q4_K's 16, and a bucket wider than 16 rows still
re-stages its weight tile per row tile -- the same two items that were already on the list.

**Next:** with the expert stage at ~11 % of the pass, the 256-row profile's largest stage is no
longer routed MoE; re-profile before changing it. On this line the two measured items left are the
16-row tile re-staging (one weight-staged pass per bucket, MT=2 in the bench's terms) and a Q8_0
staging that reads `uint4` per half-block instead of 32 dwords.

## Q5_K and Q8_0 on the tile: 105 -> 172.3 tok/s (2026-11-29)

The routed fallbacks were type-identified with `LING3_ROUTED_TRACE=1`: the gate of 20 layers is
**Q8_0** (cols n_embd) and the down of 20 layers is **Q5_K** (cols 768), and `LaunchGroupedExpertGemmWmma`
accepted only Q4_K/Q6_K, so those ran the prepared dot — 8.6 s of a 21.6 s pass.

Both types now stage into the same int8 tiles: Q5_K folds the fifth bit from `qh` into the Q4_K
layout (same `d*sc*Σ(qa) - dmin*m*Σ(a)` form), Q8_0 copies its int8 blocks straight into the
swizzled tile and chains the eight 32-code blocks through the accumulator with each block's own `d`
and a per-32 activation scale (new `QuantizeActivation32BatchKernel`, because Q8_0's activation
granularity differs from the per-256 K-quant preparation).

| check | result |
| --- | --- |
| routed fallbacks at chunk 256 | **0** (trace shows no type=1/type=4 lines) |
| pp2048, chunk 256 | 105.0 -> **171.95-172.39** median of 3 (14.04 s per pass) |
| routed-MoE stage | ~9 s -> **~1.5 s** (~11 % of the pass) |
| golden set | **4/4** token-identical |
| ctest / decode | 12/12; 19.43-19.45 identical |
| operator grouped Q8_0-gate/Q5_K-down | 1.17e-2 abs / 6.18e-4 rel (Q5_K's `DotRow` rounds activations with `rintf(x/scale)` while the prepared quantisers use `x*(1/scale)`; that is the residual, not the tile) |
| live :8080, 2 414-token prompt | **169.68** `prompt_tokens_per_second` |
| deployed | install digest `4a3d2efa039c` |

Remaining pass at 14.0 s: KDA ~3.4 s (24 %), MLA ~3.2 s (22 %), wide GEMM ~2.8 s (20 %), the rest
~4.6 s. Next lever: the chunkwise (parallel-over-tokens) KDA recurrence.

## Results: a tiled int8 GEMM for the chunk projections — built, measured, 1.5 % not 1.8x (2026-11-29)

The dense chunk GEMM is now on the wave32 IU8 matrix cores behind `LING3_GEMM_WMMA=1`, with
`tools/gemm_bench.hip` measuring it against `LaunchGemmWide` at the real projection shapes. It is
*correct* (0 new operator failures, golden 4/4, ctest 12/12) and it *barely pays*: **+1.5 % on
pp2048**, not the 1.8x the task asked for. The reason is measured, not guessed, and it is the one
item the task fixed by construction: at 32 tokens per weight read the tiled GEMM moves exactly the
same weight bytes as the wide GEMM, and the wide GEMM is already at 80-98 GB/s on them.

**What landed.** `src/hip/wmma_iu8.hip` is the measured fragment map + `StageTile` moved verbatim out
of `kernels.hip` (so the bench compiles the engine's primitives, not a copy); `src/hip/gemm_wmma.hip`
is the dense kernel: one warp per 16 output columns, 32 activation rows (two 16-row MMAs per staged
weight tile), int32 accumulation per (256-code block, 32-code group) with the prepared
per-block/per-group float scales applied after it — the same math as `GemmWideQ8_0Kernel`/
`GemmKernel<T,32>`, reordered. Q8_0 reads its per-32 prepared values and scales; the K-quants read
the per-256 values/scales plus a new per-32 activation-sum buffer (`g_gemm_sum`, written by
`QuantizeGemmActivationsKernel`) for Q4_K/Q5_K's `dmin*m*sum(a)` term. `LaunchGemmVwmma` slices the
chunk into 32-token tiles exactly like `LaunchGemmWide` and returns false for F32 and for widths that
are not a multiple of 256, so the wide GEMM keeps the router and `ssm_beta`.

**Numerics.** `tools/gemm_bench.hip` (`hipcc -O3 --offload-arch=gfx1151 tools/gemm_bench.hip -I.`,
medians of 5 paired repeats, diff against the wide path on the same synthetic-but-format-valid
weights and the real shapes): worst **max abs / |y|max = 7.3e-07** across Q8_0/Q4_K/Q6_K at all seven
shapes, and the batch tails (1/7/16/17/31 rows per launch) agree to 4.2e-07. The two paths share the
quantiser and every scale; only the fold order differs. `PASS`.

**Speed, Q8_0 (the storage every dense tensor in the pinned GGUF uses), chunk 32 per launch:**

| shape (N x K) | wide ms | tiled ms | speedup | wide GB/s | tiled GB/s |
| --- | --- | --- | --- | --- | --- |
| ffn gate/up 6144x2560 | 0.207 | 0.186 | **1.11x** | 81 | 90 |
| ffn down 2560x6144 | 0.170 | 0.282 | **0.61x** | 97 | 59 |
| attn proj 4096x2560 | 0.141 | 0.139 | 1.02x | 79 | 80 |
| attn output 2560x4096 | 0.118 | 0.186 | 0.63x | 95 | 60 |
| shexp gate/up 768x2560 | 0.038 | 0.082 | 0.46x | 55 | 25 |
| shexp down 2560x768 | 0.042 | 0.042 | 1.02x | 49 | 50 |
| mla kv_a 576x2560 | 0.031 | 0.070 | 0.44x | 51 | 22 |

Q4_K/Q6_K over the same shapes are 19-147x faster than the wide K-quant tile (0.6-1.1 GB/s: that
kernel gives each 6144-row block 10 256-code blocks of work across 256 threads), but no dense tensor
in this GGUF is a K-quant, so that column does not occur in situ.

**In situ** (`LING3_PROMPT_FILE=/work/pp2048.txt LING3_PREFILL_CHUNK=1 LING3_CHUNK_SIZE=256`,
medians of 3, paired):

| check | result |
| --- | --- |
| pp2048, knob off | 9.004 / 9.012 / 9.014 s = **268.5 tok/s** |
| pp2048, `LING3_GEMM_WMMA=1` | 8.811 / 8.897 / 8.881 s = **272.5 tok/s** (**+1.5 %**) |
| golden set, 24 steps, off / on | **4/4 / 4/4** token-identical |
| decode 32 steps | 19.39 / 19.37 / 19.38 tok/s (decode never takes the chunk GEMM) |
| `ctest -R '^ling3_air'` | **12/12 passed** (2 vision tests skipped) |
| operator suite | **7 pre-existing failures**, re-verified against base `5e6d0a0` built and run the same way: the same 7 (delta rule x2, router x2, `moe gather`, `gemm Q8_0`, `grouped moe wmma q8_0/q5_k` rel 1.51e-3 vs a 1e-3 bound). No new ones. |

**Why 1.5 % and not 1.8x.** A weight byte read once per 32 tokens is the traffic both kernels pay:
the wide GEMM is already at 80-98 GB/s of weight reads on these shapes, so a tile with identical
traffic can only win on instruction efficiency, and it wins at most 11 % (ffn gate/up). The tiled
kernel is in fact *slower* where the shape has few output-row tiles (0.44-0.63x: 768-2560 rows is
9-40 column tiles against 40 CUs) or a long K (6144 cols = 24 staged blocks per row tile). Two
negative results worth keeping: a warp-per-column-tile grid (16 columns/block) changed nothing
(1.11x before and after), so parallelism is not the gap; and the wide GEMM's own in-situ launches
run at ~150 GB/s, i.e. the L2 keeps the 15.7 MB ffn matrices warm across a chunk's eight 32-token
slices, which the bench's isolated repeats cannot see.

The lever that is left is traffic, not the tile's shape: **64 or 128 tokens per staged weight tile**
halves or quarters the weight bytes, which is where a 1.8-2x lives (the expert path's flat
1.5 -> 2.3 ms from 1 to 32 rows per bucket is the same effect measured the other way). It needs a
64-row prepared-activation buffer (`kGemmWideBatch` is 32 in
`kernels.hip`, shared with `LaunchGemmWide`) and a matching quantiser grid — a change to shared
engine state that this lane did not make unilaterally. Until then the knob stays opt-in and default
prefill is unchanged at 268.5 tok/s.

## Results: the per-row KDA launch storm, batched (2026-11-29, commit `a4fe4e2`)

The batched KDA path had already replaced the delta-rule recurrence with one chunked kernel and
the q/k/v/f_a/beta/g_a projections with chunk GEMMs, but the ten launches *per row* between them
were still there: three conv1d steps, three SiLUs, two per-head L2 norms, the gate and the beta
sigmoid. At 256-row chunks that is 2 560 launches per KDA layer (35 KDA layers → ~90k launches a
chunk pass), and the fresh kernel trace of the 2 420-row pass put them at conv1d 0.31 s (254 205
launches), SiLU 0.23 s (255 107), L2Norm 0.20 s (169 470), KdaGate 0.11 s (84 735) — 0.85 s of a
7.84 s trace, at 1.2 us a launch, i.e. almost all of it launch overhead.

**What landed** (`src/hip/layers.hip`, `src/hip/ops.hip`, `src/engine.cpp`):

| per-row launch | replaced by | launches per pass |
| --- | --- | --- |
| 3 x `LaunchConv1dStep` | `LaunchConv1dRows`: one block per (channel tile, 32-row tile), rows convolved left to right inside the tile, the three rows before the tile read back from `x` (or the carried state for the chunk's first three) | 1 050 |
| 3 x `LaunchSilu` | one `LaunchSilu` over the chunk's row-major `[rows][kda_inner]` buffer | 2 057 |
| 2 x `LaunchL2Norm` | `LaunchL2NormRows`: `grid = (heads, rows)`, same 128-thread per-head reduction | 700 |
| `LaunchKdaGate` | `LaunchKdaGateRows`: `grid.y` picks the row, per-channel bias and per-head scale indexed as before | 350 |
| `LaunchSigmoid` (beta) | one launch over `rows * heads` | (was 84 735 with the gate) |

Nothing here reorders arithmetic: the conv sums the same four window values in the same
`k = 0..3` order, the L2 norm keeps its shuffle tree, and the gate/sigmoid are per element. The
operator suite now *proves* it rather than asserting it — `LaunchConv1dRows` against 67 single
steps (crossing the 32-row tile boundary twice), `LaunchL2NormRows` and `LaunchKdaGateRows`
against their per-row kernels, all counted bitwise: **0 of 536 conv outputs and states, 0 of 512
L2 norm values, 0 of 512 gate values differ** (`conv1d rows vs steps differ`, `l2norm rows vs
single rows differ`, `kda gate rows vs single rows differ`). The first attempt at the batched gate
did differ — `bias` is per channel, and indexing it by the chunk-wide element offset instead of
the in-row index read past its end and was caught by exactly that check (384 of 512 values), so the
test earned its keep before the benchmark did.

**In situ** (`LING3_PROMPT_FILE=/work/pp2048.txt LING3_PREFILL_CHUNK=1 LING3_CHUNK_SIZE=256`,
medians of 3):

| check | before (this journal, `6ee3d25`) | after |
| --- | --- | --- |
| pp2048 | 268.5-271.0 tok/s (8.93-9.01 s) | **6.972 / 7.007 / 7.014 s = 345.4 tok/s** (+27.5 %) |
| golden set, 24 steps | 4/4 | **4/4 token-identical** |
| decode 32 steps | 19.37-19.39 tok/s | **19.60 / 19.38 / 19.39** (decode never enters `PrefillChunk`) |
| `ctest -R '^ling3_air'` | 12/12 | **12/12** (2 vision tests skipped) |
| operator suite | 7 pre-existing failures | the **same 7** with the same numbers (delta rule x2, router x2, `moe gather`, `gemm Q8_0`, `grouped moe wmma q8_0/q5_k` rel 1.509e-3) |
| kernel trace, same pass | 7.84 s | conv1d 0.31 → **0.033** s, SiLU 0.23 → **0.027**, L2Norm 0.20 → **0.018**, KdaGate 0.11 → **0.013** |

1.93 s of wall came off a 0.85 s kernel-time saving: the 90k launches per pass also cost ~1 s of
host-side gap that the kernel trace does not show. No knob is needed — every path is bit-identical.

**What `GemmDotRow<0>` actually is** (the second lever, diagnosed, not yet taken). `GemmDotRow<0>`
is `GemmDotRowKernel<kF32>`: 0.92 s over 24 846 launches, and it is reached because
`Storage()` maps every type outside Q8_0/Q4_K/Q5_K/Q6_K/Q4_0 to `kF32`, so two *dense* per-layer
projections never get the wide tile: the router `ffn_gate_inp` (512 x 2 560, 40 layers) and
`ssm_beta` (32 x 2 560, 35 layers), both stored F32 in the GGUF. `LaunchGemm` slices them at
`kMaxGemmBatch = 8` (a 16-warp, 512-thread dot as a block is over the register budget), so each
weight row is read once *per 8 tokens* — 32 times per 256-row chunk. Measured: the router alone is
**0.71 s**, i.e. 512 x 2 560 x 4 B x 32 slices x 40 layers x 10 chunks ≈ 6.7 GB at ~93 GB/s of
effective weight traffic, and `ssm_beta` another 0.21 s. Two things follow. First, a
`kGemmWideRowsPerBlock`-style F32 tile that keeps the 32 tokens of a wide slice in one block would
cut that traffic 4x — but it cannot keep `DotRow<kF32>`'s lane order, so it is a numerics knob
(router argmax/top-k are downstream of it), not a free change. Second, the profiler's
`grid_size_x` is *total threads* (`grid.x * block.x`), not blocks: the 131 072 that reads like a
mis-sized grid is 512 blocks of 256 threads = 512 router rows, and the 8 192 is 32 blocks = the
`ssm_beta` rows. Reading those two as row counts sent this lane hunting for an 8 192-row matrix
that does not exist in the model; the trace's `workgroup_size_x / 32` (tokens per launch) is the
cheaper cross-check.

## Batched KDA epilogues: 271 -> 338.3 tok/s (2026-11-29)

The KDA layers still issued three conv1d, three silu, two L2-norm and one gate/beta launch per row:
~90k launches per pass, 0.85 s of kernel time and about 1 s of host gap. One launch per layer now
covers the whole 256-row chunk (state carried across rows inside the kernel, same fp32 order per
row); the per-row launch counts and times:

| stage | before | after | launches |
| --- | --- | --- | --- |
| conv1d (3 per row) | 0.310 s | **0.033 s** | 254 205 -> 1 050 |
| silu (3 per row) | 0.230 s | **0.027 s** | 255 107 -> 2 057 |
| L2-norm (2 per row) | 0.200 s | **0.018 s** | 169 470 -> 700 |
| kda gate + beta sigmoid | 0.110 s | **0.013 s** | 84 735 -> 350 |

pp2048 271.0 -> **338.3-338.9** median of 3 (7.14 s per pass); golden 4/4; decode unchanged;
live :8080 2 414-token prompt **338.92**; deployed digest `8482ee572eb1`.

**Diagnosed, not taken** (`GemmDotRow<kF32>`, 0.92 s / 24 846 launches): `Storage()` maps every type
other than Q4_0/Q5_K/Q6_K/Q8_0 to kF32, so the router `ffn_gate_inp` (512x2560, 40 layers, 0.71 s)
and `ssm_beta` (32x2560, 35 layers, 0.21 s) never reach the wide tile; `LaunchGemm` slices F32 at
`kMaxGemmBatch = 8`, so each weight row is read 32x per chunk (~6.7 GB at ~93 GB/s). A 32-token F32
tile with warp-per-row keeps `DotRow<kF32>`'s lane order, so this one can be done exactly -- it is
now taken, see the last section (`GemmDotRowWideF32Kernel`, 338.3 -> 370.1 tok/s).

## Results: the F32 wide tile -- 338.3 -> 370.1 tok/s (2026-11-29)

The two projections the previous section left on the narrow tile are now on a 32-token F32 tile:
`GemmDotRowWideF32Kernel` (`src/hip/kernels.hip`) is one warp per output row with 32 accumulators
per lane, so lane `L` still accumulates `i = L, L+32, ...` in that order and reduces with
`DotRow<kF32>`'s own `WarpSum` tree -- the tile only changes how many tokens share a weight read.
`LaunchGemmWide` now routes `kF32` to it (any `cols`, since there is no prepared activation to
match), so the `Gemm` dispatcher sends the router `ffn_gate_inp` (512 x 2560) and `ssm_beta`
(32 x 2560) through it with no call-site change; the sub-32-token tail stays on `LaunchGemm`.

**The first attempt was slower and the reason is measured.** The same kernel with the token tile
staged in LDS (32 tokens x 128 columns, `__syncthreads()` per chunk) cost 1.000 s in 6 150 launches
-- 162 us per launch at *both* grid shapes (the router's 64 blocks and `ssm_beta`'s 4), i.e. a
per-launch cost that the work does not set: the block has 8 warps and every staged chunk makes all
of them wait for one global load round behind a barrier. Reading the tile straight from global
instead lets L1 serve the reuse (the block's warps walk the same 4 KB window per column step) and
took the same work to 0.241 s. `rocprofv3 --kernel-trace`, one 2 420-row pass at chunk 256:

| kernel | before | after |
| --- | --- | --- |
| `GemmDotRowKernel<0>` (F32, 8-token slices) | 0.911 s / 24 846 launches | 0.007 s / 246 (tails only) |
| `GemmDotRowWideF32Kernel` | -- | **0.241 s / 6 150 launches** |
| whole pass, kernel time | 7.172 s | **6.535 s** |

| check | result |
| --- | --- |
| operator, `LaunchGemmWide` F32 vs four 8-token `LaunchGemm` slices, 33 x 2560 | **0 of 1 056 differ, worst abs 0** |
| operator, same at 5 x 130 (inactive warps, odd width) | **0 of 160 differ, worst abs 0** |
| pp2048, chunk 256, median of 3 (base `9635e1f`, same session) | 339.29 / 339.22 / 339.09 = **339.2 tok/s** |
| pp2048, chunk 256, median of 3 | 368.79 / 370.12 / 370.25 = **370.1 tok/s** (earlier builds 370.0 and 372.1) = **+9.1 %** |
| golden set, 24 steps | **4/4 token-identical** |
| `ctest -R '^ling3_air'` | **12/12 passed** (2 vision tests skipped) |
| decode 32 steps | 19.39-19.45 tok/s (unchanged: the per-row GEMV path, `Gemm` needs M > 1) |
| operator suite | the **same 7** pre-existing failures as base `9635e1f`, compiled and run the same way (delta rule x2, router x2, `moe gather`, `gemm Q8_0`, `grouped moe wmma q8_0/q5_k` rel 1.509e-03) |

The F32 stage is now 0.24 s of a 6.54 s pass (3.7 % of it, from 0.91 s / 12.7 %), so it is no longer
a lever. Note the operator check has to run *last* in the suite: it draws from the shared `rng`, and
inserting it mid-file moved the `grouped moe wmma q8_0/q5_k` relative error from 1.509e-03 to under
its 1e-03 bound -- i.e. it would have "fixed" a pre-existing failure by changing that check's inputs.

## F32 wide tile: 338.3 -> 370.1 tok/s (2026-11-29)

`GemmDotRowKernel<kF32>` (0.911 s, 24 846 launches) was the router `ffn_gate_inp` (512x2560, 40
layers) and `ssm_beta` (32x2560, 35 layers): `LaunchGemm` sliced F32 at `kMaxGemmBatch = 8`, so each
weight row was read 32x per chunk. `GemmDotRowWideF32Kernel` gives one warp one output row with 32
accumulators per lane, so lane L still accumulates i = L, L+32, ... and reduces with `DotRow<kF32>`'s
own tree: each row is **bit-identical** (operator M=32 vs 4x M=8 worst diff 0, 0 of 1 056 at
33x2560) and a weight row is read once per 32 tokens. The token tile is read from global (an
LDS-staged variant of the same kernel measured slower: 1.000 s vs 0.241 s).

| check | result |
| --- | --- |
| F32 stage (trace) | 0.911 s / 24 846 launches -> **0.241 s / 6 150** (3.8x) |
| whole-pass kernel time | 7.172 -> 6.535 s |
| pp2048, chunk 256, median 3 | 338.3 -> **370.06** (6.54 s per pass) |
| golden / decode / ctest | 4/4 / 19.39-19.45 unchanged / 12/12 |
| live :8080, 2 414-token prompt | **372.23** `prompt_tokens_per_second` |
| deployed | install digest `5ec7c2ec79da` |

Remaining pass at 6.5 s: the Q8_0 wide GEMM 2.79 s (43 %), routed experts 1.35 s (21 %), tiled MLA
0.95 s (15 %), everything else ~1.4 s. Next: the Q8_0 dense GEMM with a 2D block tile (32 rows x
64 cols per block), the one stage where the earlier warp-per-16-columns tiling lost on most shapes.

## Results: the 2D block tile — built, correct, and 0.45-1.21x, not 1.6x (2026-11-29)

The task was to stop giving each warp its own 16-column tile and let one block own a 2D tile
(`kTile2dCols` = 64 output columns x all 32 prepared activation rows, 4 warps, each warp 16 columns
x two 16-row MMAs), staging the weight tile *and* the prepared activation tile in LDS once per
256-code K-block, double buffered so the next K-block's loads run under the current one's MMAs.
It is built (`GemmTile2dKernel<QT, kDb>` in `src/hip/gemm_wmma.hip`) and it is *correct* -- rel
4.6e-07..8.0e-07 against the wide GEMM on all seven shapes and all three quants, batch tails
`PASS` -- and it is **slower than the wide GEMM on every big shape**, so it is not wired into
`LaunchGemmVwmma`: `LING3_GEMM_WMMA=1` still selects the one-warp 16x32 tile. The bench selects the
new tile with `GEMM_BENCH_2D=1` (single buffered) or `=2` (double buffered).

**Per-shape, Q8_0, chunk 32, medians of 3 paired repeats** (`tools/gemm_bench.hip`):

| shape (N x K) | wide ms | 2D single ms | 2D db ms | 2D db speedup | wide GB/s | 2D db GB/s |
| --- | --- | --- | --- | --- | --- | --- |
| ffn gate/up 6144x2560 | 0.206 | 0.235 | 0.263 | **0.78x** | 81 | 64 |
| ffn down 2560x6144 | 0.171 | 0.352 | 0.239 | **0.71x** | 98 | 70 |
| attn proj 4096x2560 | 0.142 | 0.185 | 0.180 | **0.79x** | 79 | 62 |
| attn output 2560x4096 | 0.121 | 0.240 | 0.167 | **0.72x** | 92 | 67 |
| shexp gate/up 768x2560 | 0.038 | 0.092 | 0.068 | **0.57x** | 54 | 31 |
| shexp down 2560x768 | 0.045 | 0.050 | 0.037 | **1.21x** | 46 | 56 |
| mla kv_a 576x2560 | 0.031 | 0.093 | 0.069 | **0.45x** | 51 | 23 |

Q4_K/Q6_K through the same 2D tile stay correct but are irrelevant to this GGUF (no dense K-quant):
Q6_K reaches 91-101 GB/s on the big shapes (the wide K-quant tile runs at 0.8-1.0 GB/s, so 96-112x
faster), Q4_K 28-31 GB/s.

**Why the 2D tile loses, measured.** Double buffering is worth a lot exactly where the block count
is low (ffn down 0.48 -> 0.71x, attn output 0.50 -> 0.72x, kv_a 0.33 -> 0.45x: the previous K-block's
DRAM latency was exposed), so the staging/overlap half of the design works. What it cannot fix is
occupancy: the tile costs 16 KB of LDS for the weight block and 8 KB for the activation tile, so
double buffered it is 48 KB per block = **one block, 4 warps, per CU**, and 64-column blocks leave
only 96 blocks for ffn gate/up and 40 for ffn down against 40 CUs. The one-warp tile holds 4 KB and
gets 4-10 blocks -- 4-10 independent load streams -- per CU. The 2D tile trades independent streams
for reuse it already had (32 rows per staged weight byte either way), and the result is 0.45-1.21x of
a kernel that is itself at 80-98 GB/s of weight reads.

**The ceiling this records.** Every dense shape is bandwidth bound at 32 tokens per weight read
(traffic is `rows x row_bytes` per launch for *both* kernels; the tile's shape cannot change it), the
wide GEMM already runs at 80-98 GB/s isolated and ~150 GB/s in situ (L2), and the best this tile
reaches is 70 GB/s. A 1.6x dense-stage win therefore needs either (a) >= 240 GB/s of weight reads —
not reachable at this occupancy, and not in the 2D tile's control — or (b) fewer weight bytes, i.e.
64/128/256 tokens per staged tile, which needs `kGemmWideBatch` and the quantiser grid to grow past
32 rows. (b) is the measured lever and it is shared engine state, out of this change's scope; the
knob stays opt-in, and the 2D tile stays bench-selectable until a traffic win exists to carry it.

Not run in this lane: the in-situ stage timing, pp2048, golden, decode and ctest -- the tile is not on
any engine path (the wide GEMM and the one-warp tile that `LING3_GEMM_WMMA=1` selects are untouched),
so those numbers cannot have moved; `ling3_air_forward_test` and `ctest -R '^ling3_air'` are what
confirm the new kernel compiles into the engine translation unit.

## Results: the 128-row activation tile — built, correct, +16.6 % end to end, stage 1.40x not 2x (2026-11-29)

The dense chunk GEMM now has a tile whose block stages 64 weight rows once per **128** activation
rows and runs eight 16-row MMA slices over that staged tile, so a weight block is read once per 128
tokens instead of once per 32. It is behind `LING3_GEMM_128=1`, it is correct, and it is worth
**370.1 -> 434.3 tok/s** (`+16.6 %`) at chunk 256 — but the dense stage moves 2847.6 -> 2030.0 ms per
2420-row pass (**1.40x**), not the 2x the task asked for, and pp2048 stays under 500 tok/s.

**What landed.** `GemmVwmma128Kernel<QT>` (`src/hip/gemm_wmma.hip`): a block is 4 warps (128 threads)
covering **64 output columns**, each warp owning 16 of them; the block stages its 64 weight rows x one
256-code K-block into a 16 KB LDS tile (`StageTile`, thread `t` -> tile row `t/2`, half `t%2`) and
every warp then runs the same eight 16-row MMA slices off it, streaming the `uint4` activation
fragment per mma from `g_gemm_q` (L1/L2: all four warps read the same fragments). The fold is the
32-row tile's, unchanged in order: int32 accumulation per (256-code block, 32-code group), the
prepared per-block/per-group float scales applied after it, Q6_K one mma per group and
Q4_K/Q5_K/Q8_0 folded in pairs. `LaunchGemmVwmma128` (`src/hip/kernels.hip`) prepares the whole
128-row tile with the existing `QuantizeGemmActivations{,32}Kernel` — their grid's `y` is the row
count, so the prepared buffers only had to grow (`kGemm128Batch = 128`, 1.3 MB of device globals;
every other launcher indexes a row by its prepared stride, so the 32-row paths never touch rows
32..127) — slices the batch in 128-row tiles and leaves any tail to `LaunchGemmWide`.
`tools/gemm_bench.hip` measures it with `GEMM_BENCH_128=1`: the reference is the same 128-row batch as
four 32-row wide slices, so both columns cover 128 tokens.

**Per shape, Q8_0, batch 128 vs four 32-row wide launches, medians of 3 paired repeats** (bench,
isolated; `wide_ms` is the whole 128-token batch, i.e. 4 wide launches):

| shape (N x K) | wide ms | 128-tile ms | speedup | wide GB/s | 128 GB/s | rel |
| --- | --- | --- | --- | --- | --- | --- |
| ffn gate/up 6144x2560 | 0.839 | 0.423 | **1.99x** | 79.7 | 158 | 4.3e-07 |
| attn proj 4096x2560 | 0.552 | 0.344 | **1.61x** | 80.7 | 130 | 4.0e-07 |
| shexp down 2560x768 | 0.163 | 0.107 | **1.53x** | 51.2 | 78 | 2.6e-07 |
| attn output 2560x4096 | 0.468 | 0.509 | 0.92x | 95.2 | 88 | 4.6e-07 |
| ffn down 2560x6144 | 0.674 | 0.783 | 0.86x | 99.1 | 85 | 6.0e-07 |
| shexp gate/up 768x2560 | 0.146 | 0.229 | 0.64x | 57.2 | 36 | 3.2e-07 |
| mla kv_a 576x2560 | 0.110 | 0.211 | 0.52x | 56.8 | 30 | 3.1e-07 |

The 128-row tile is correct everywhere: worst **max abs / |y|max = 6.3e-07** across Q8_0/Q4_K/Q6_K
and all seven shapes (the pure fold order: the two paths quantise the same per-row int8 values), and
the batch tails (1/7/16/17/31 rows) agree to 4.9e-07. Q4_K/Q6_K through the 128-row tile are
15-178x the wide K-quant tile (irrelevant to this GGUF: no dense tensor is a K-quant).

**The dispatcher is limited to the shapes that win.** `LaunchGemmVwmma128` keeps the wide GEMM for
`rows < 2048` (768 and 576 rows: 12 and 9 blocks is under one wave of 40 CUs, so the per-block
staging is not hidden — 0.64x/0.52x in the bench). The knob is otherwise shape-agnostic; a
`LING3_GEMM_128=1` run leaves those two shapes on the wide kernel and the rest on the tile.

**In situ, chunk 256, `rocprofv3 --kernel-trace`, one 2420-row pass** (kernel time, ms):

| wide-GEMM bucket (rows) | off | 128-tile (+ wide leftovers) | speedup |
| --- | --- | --- | --- |
| 4096 (attn proj, 1312 launches/pass) | 1886.9 | 1104.3 + 80.4 | **1.59x** |
| 2560 (ffn down / attn output / shexp down) | 514.4 | 453.4 + 22.5 | **1.08x** |
| 6144 (ffn gate/up) | 178.1 | 90.4 + 7.6 | **1.82x** |
| 768 (shexp gate/up, kept wide) | 191.0 | 191.2 | 1.00x |
| 576 (mla kv_a, kept wide) | 12.2 | 12.2 | 1.00x |
| quantisers (`QuantizeGemmActivations32`) | 65.0 | 67.9 | -- |
| **whole dense stage** | **2847.6** | **2030.0** | **1.40x** |

| check | result |
| --- | --- |
| pp2048 chunk 256, median of 3 interleaved | 372.3 tok/s (6.50 s) -> **434.3 tok/s** (5.57 s) = **+16.6 %** |
| whole-pass kernel time, same trace | 6413.2 -> **5551.1 ms** |
| golden set, 24 steps, knob off / on | **4/4 / 4/4** token-identical |
| `ctest -R '^ling3_air'` | **12/12 passed** (2 vision tests skipped) |
| decode 32 steps | 19.41 / 19.39 tok/s (unchanged; decode never enters the chunk GEMM) |
| same greedy token and text, off vs on | `678`, "The" |

**Why 1.40x and not 2x.** Two measured reasons, and neither is the LDS footprint the earlier 2D tile
lost on:

1. **The wide GEMM is already L2/MALL-served in situ.** Its dominant bucket (the 4096-row projection)
   moves 16.4 x 11.1 MB of weights per chunk in 188.7 ms, i.e. ~970 GB/s of effective weight reads —
   the chunk's repeated 32-row slices hit the cache, not DRAM. Cutting that traffic 4x therefore buys
   1.59x, not 4x; the tile's own activation re-reads (each of the `rows/64` blocks reads the whole
   128 x K activation tile through L1/L2) and its per-tile activation scale/sum loads take part of the
   saving back.
2. **The kernel spills.** `rocprofv3` reports `VGPR_Count 192`, `Scratch_Size 1104` for
   `GemmVwmma128Kernel` against the wide kernel's 48 VGPRs: one warp holding eight 16-row slices means
   64 float accumulators per lane (plus eight 64-bit activation row pointers), which is over the
   register budget and spills to scratch. 16 KB of LDS would allow 4 blocks per CU, but 192 VGPRs x
   128 threads does not, so the tile runs at the wide kernel's occupancy with the spill on top.

**Where the next lever is, measured.** Halve the per-warp accumulator set and keep the 128-row
reuse: 8 warps per block (two warps per 16-column group, each carrying 4 of the 8 slices) keeps the
16 KB weight tile and 32 accumulators per lane, or 128 columns per block with a 32 KB weight tile and
an LDS-staged activation tile halves the activation re-reads. Both are bench-visible changes to this
kernel; neither is in this change. The 768/576-row shapes stay on the wide GEMM until a tile with
less per-block staging work exists (they are 203 ms of the 2848 ms stage, so they are not the lever
either).

## 128-row activation tile: 370.1 -> 433.8 tok/s (2026-11-29)

`GemmVwmma128Kernel<QT>` stages 64 weight rows in one 16 KB LDS tile per 256-code block and loops
eight 16-row MMA slices over it, so each dense weight read serves 128 tokens instead of 32. Enabled
by default only for the projections with >=2048 output rows; the smaller shapes measured 0.52-0.92x
and stay on the wide GEMM (`LING3_GEMM_128=0` restores it everywhere).

| shape (Q8_0, 128 tokens, median 3) | speedup |
| --- | --- |
| ffn gate/up 6144x2560 | **1.99x** |
| attn proj 4096x2560 | **1.61x** |
| shexp down 2560x768 | **1.53x** |
| attn output 2560x4096 | 0.92x |
| ffn down 2560x6144 | 0.86x |
| shexp gate/up 768x2560 | 0.64x |
| mla kv_a 576x2560 | 0.52x |

| check | result |
| --- | --- |
| dense stage (trace) | 2 847.6 -> **2 030.0 ms (1.40x)**; whole-pass kernel time 6 413 -> 5 551 ms |
| pp2048, chunk 256, median 3 | 370.1 -> **433.8** (5.58 s per pass) |
| numerics | worst max abs / |y|max 6.3e-07, tails 4.9e-07 |
| golden / ctest / decode | 4/4 / 12/12 / 19.39-19.41 unchanged |
| live :8080, 2 414-token prompt | **432.51** `prompt_tokens_per_second` |
| deployed | install digest `4d1e176f2964` |

Why not 2x: the eight 16-row slices per warp need 192 VGPRs and spill 1 104 bytes of scratch, and
in situ the dominant 4096-row bucket is already served from L2/MALL at ~970 GB/s, so the traffic
saving is partly free already. Next: halve the accumulator set (two passes of four slices over the
same LDS weight tile, or two warps per 16 columns) to remove the spill, and widen the dispatcher to
the shapes that lose today.

## Results: the 128-row tile without the spill — 370.1 -> 476.2 tok/s, stage 1.85x, every shape wins (2026-11-29)

The 128-row tile's eight 16-row slices per warp are now split four ways instead of held in
one warp: a block is **32 output columns and 4 warps**, each warp carrying **four** slices
(32 float accumulators per lane instead of 64) over the same LDS weight tile, which is
staged once per 128 rows as before. The tile is also asked for four blocks per CU
(`__launch_bounds__`). That is worth **370.1 -> 476.2 tok/s** at chunk 256 (`+28.7 %`) and
moves the dense stage **2 847.6 -> 1 540.9 ms (1.85x)**, and unlike the first landing it wins
on **all seven** dense shapes, so the dispatcher covers them all.

**What landed.** `GemmVwmma128Kernel<QT, kGroups, kWarpsPerGroup, kPasses>`
(`src/hip/gemm_wmma.hip`) is now parametrised by how the eight slices are spread:
`kGemm128Groups` 16-column groups per block, `kGemm128WarpsPerGroup` warps per group (each
takes `8 / warps` of the slices, and is also how many threads share one staged row-half) and
`kGemm128Passes` for the K-sweep variant. Shipped: **32 columns, 4 warps, 4 slices each**.
`StageTile` became `StageTilePart` (`src/hip/wmma_iu8.hip`): one thread dequantises *part* of
a row-half (16 of its 32 dwords; Q4_K group pair, Q8_0 block pair, Q6_K quarter pair), with
`StageTile` the two-part wrapper the 32-row tiles keep using — so a 4-warp block stages 32
weight rows with every thread busy instead of half of them waiting, and the staging time per
staged byte is flat as the block grows. Registers: **VGPR 192 + 1 104 B scratch -> 256 VGPR +
172 B scratch** (bench build, Q8_0), i.e. the spill is off the critical path rather than gone;
the engine build (RelWithDebInfo) halves it, 1 104 -> 588 B.

**Which split, measured** (`GEMM_BENCH_128=1`, `GEMM_BENCH_128_TILE=1..5`, Q8_0, 128 tokens,
median of 3, no launch-bounds hint, `tiled ms` omitted for width — speedups only):

| shape (N x K) | old: 4w x 8s, 64 cols | (a) 4w x 4s, 2 K sweeps | (b) 8w x 4s, 64 cols | (c) 2w x 4s, 16 cols | (d) 4w x 4s, 32 cols |
| --- | --- | --- | --- | --- | --- |
| ffn gate/up 6144x2560 | 1.86x | 1.80x | 1.93x | 1.88x | **1.93x** |
| ffn down 2560x6144 | 0.84x | 0.83x | 1.32x | 1.34x | **1.33x** |
| attn proj 4096x2560 | 1.59x | 1.60x | 2.35x | 2.39x | **2.38x** |
| attn output 2560x4096 | 0.90x | 0.86x | 1.40x | 1.40x | **1.43x** |
| shexp gate/up 768x2560 | 0.63x | 0.70x | 0.97x | 0.96x | **0.98x** |
| shexp down 2560x768 | 1.50x | 1.45x | 2.41x | 2.44x | **2.42x** |
| mla kv_a 576x2560 | 0.52x | 0.55x | 0.81x | 0.86x | **0.86x** |

The first column is the old kernel rebuilt through the new code path (it reproduces the
recorded 1.99/0.86/1.61/0.92/0.64/1.53/0.52 within run-to-run noise). Reading: **(a) loses** —
two K sweeps re-stage every weight block and keep nothing but the accumulator count; (b), (c)
and (d) all remove the per-warp accumulator half and land within noise of each other, with (d)
best or tied everywhere and the widest margin on attn output. 64 columns per block (b) needs
8 warps and 16 KB of LDS for the same 32 accumulators per lane; 32 columns (d) keeps 4 warps
and 8 KB and gives twice the blocks per CU, which is where its small edge comes from.

**The launch-bounds hint is the second half of the win.** Free to allocate, the four-slice tile
still compiles to 192 VGPRs with 588 B of scratch and measures 1.71/1.23/2.08/1.33/0.95/2.37/
0.84x. `__launch_bounds__(128, 4)` moves it to 256 VGPRs / 172 B scratch and 1.5-2.1x again:

| shape (Q8_0, median 3) | no hint | 4 blocks/CU | 8 blocks/CU |
| --- | --- | --- | --- |
| ffn gate/up 6144x2560 | 1.71x | **3.33x** | 1.95x |
| ffn down 2560x6144 | 1.23x | **1.69x** | 1.34x |
| attn proj 4096x2560 | 2.08x | **2.53x** | 2.37x |
| attn output 2560x4096 | 1.33x | **1.78x** | 1.40x |
| shexp gate/up 768x2560 | 0.95x | **1.44x** | 1.00x |
| shexp down 2560x768 | 2.37x | **3.29x** | 2.40x |
| mla kv_a 576x2560 | 0.84x | **1.24x** | 0.85x |

Eight blocks per CU falls back to the 192/588 allocation, so four is the setting. 576 and 768
rows are wins now, so `LaunchGemmVwmma128`'s floor drops 2048 -> 512 rows.

**Per shape, shipped tile** (Q8_0, batch 128 vs four 32-row wide launches, median 3, paired):

| shape (N x K) | wide ms | 128-tile ms | speedup | wide GB/s | 128 GB/s | rel |
| --- | --- | --- | --- | --- | --- | --- |
| ffn gate/up 6144x2560 | 0.821 | 0.247 | **3.33x** | 81.4 | 271 | 4.3e-07 |
| ffn down 2560x6144 | 0.691 | 0.410 | **1.69x** | 96.7 | 163 | 6.0e-07 |
| attn proj 4096x2560 | 0.561 | 0.222 | **2.53x** | 79.5 | 201 | 4.0e-07 |
| attn output 2560x4096 | 0.472 | 0.265 | **1.78x** | 94.4 | 168 | 4.6e-07 |
| shexp gate/up 768x2560 | 0.145 | 0.101 | **1.44x** | 57.5 | 82.9 | 3.2e-07 |
| shexp down 2560x768 | 0.161 | 0.049 | **3.29x** | 51.9 | 171 | 2.6e-07 |
| mla kv_a 576x2560 | 0.113 | 0.091 | **1.24x** | 55.6 | 69.0 | 3.1e-07 |

Correct everywhere at the same bound as before: worst 6.0e-07 of `|y|max` over Q8_0/Q4_K/Q6_K
and all seven shapes, batch tails (1/7/16/17/31 rows) 4.9e-07, `PASS`.

**In situ, chunk 256, `rocprofv3 --kernel-trace`, one 2420-row pass** (kernel ms):

| bucket | knob off (wide only) | knob on (128-tile) |
| --- | --- | --- |
| wide GEMM | 26 775 launches, 2 925.2 | 7 335 launches, 310.7 |
| 128-row tile | -- | 4 860 launches, 1 143.1 |
| quantisers | 86.3 | 87.0 |
| **whole dense stage** | **3 011.5** | **1 540.9 (1.95x)** |
| whole pass | 6 638.8 | 5 046.0 |

Against the pre-128 recorded base that is **2 847.6 -> 1 540.9 ms = 1.85x**.

| check | result |
| --- | --- |
| pp2048 chunk 256, median of 3 interleaved | 370.1 -> **476.2 tok/s** (5.08 s) = **+28.7 %** |
| pp2048 with `LING3_GEMM_128=0`, same tree | 354.0 tok/s profiled (6.84 s) vs 471.0 on |
| golden set, 24 steps, knob on | **4/4** token-identical |
| `ctest -R '^ling3_air'` | **12/12 passed** (2 vision tests skipped) |
| decode 32 steps, off / on | 19.42 / 19.39 tok/s (unchanged) |
| same greedy token and text | `678`, "The" |

**What is left, measured.** pp2048 is 476 tok/s, 0.8 % under the 500-class bar this lane has
been chasing, and the gap to the bench is codegen: the engine's translation unit
(RelWithDebInfo) compiles the same kernel to 192 VGPRs + 588 B scratch, so the four-blocks-per-
CU allocation that gives the bench its 1.5-2.1x never lands there (the bench is `hipcc -O3`).
The measurable lever left is therefore *not* the tile shape -- all three splits land within
noise -- but giving the HIP translation unit the bench's optimisation level, or making the tile
insensitive to it. Everything else this task asked for is met: the accumulator half is gone,
ffn gate/up is 3.33x (>= 2.4x), ffn down 1.69x and attn output 1.78x (>= 1.1x), and the small
shapes are now 1.24x/1.44x wins instead of 0.52x/0.64x losses.

## Four-slice 128-row tile at 4 blocks/CU: 433.8 -> 513.8 tok/s (2026-11-29)

The eight 16-row slices per warp needed 192 VGPRs and spilled 1 104 bytes of scratch. Splitting them
four ways over warps (4 slices, 32 accumulators per lane, 32 columns per block) over the same
once-per-128-rows LDS weight tile, plus a `__launch_bounds__` hint and a staging primitive that keeps
every thread of a wide block busy, gives **256 VGPR / 172 B scratch** in the bench build (192 / 588
in the engine build) and makes every dense shape win, so the dispatcher covers them all (floor
2048 -> 512 output rows).

| shape (Q8_0, 128 tokens, median 3) | old tile | new tile | wide -> tile ms |
| --- | --- | --- | --- |
| ffn gate/up 6144x2560 | 1.99x | **3.33x** | 0.821 -> 0.247 |
| ffn down 2560x6144 | 0.86x | **1.69x** | 0.691 -> 0.410 |
| attn proj 4096x2560 | 1.61x | **2.53x** | 0.561 -> 0.222 |
| attn output 2560x4096 | 0.92x | **1.78x** | 0.472 -> 0.265 |
| shexp gate/up 768x2560 | 0.64x | **1.44x** | 0.145 -> 0.101 |
| shexp down 2560x768 | 1.53x | **3.29x** | 0.161 -> 0.049 |
| mla kv_a 576x2560 | 0.52x | **1.24x** | 0.113 -> 0.091 |

| check | result |
| --- | --- |
| dense stage (in situ) | 3 011.5 -> **1 540.9 ms**; 1.85x vs the pre-128 base (2 847.6) |
| pp2048, chunk 256, median 3 | 433.8 -> **513.8** (4.71 s per pass) |
| golden / ctest / decode | 4/4 / 12/12 / 19.42-19.39 unchanged |
| live :8080, 2 414-token prompt | **512.46** `prompt_tokens_per_second` |
| deployed | install digest `1d1bb5b627f6` |

Remaining pass at 4.71 s: dense ~1.54 s, routed experts ~1.35 s, tiled MLA ~0.95 s, the rest ~0.9 s.
Next: a 512-row chunk (the expert traffic per token halves again; the chunk buffers are sized for
`Engine::kPrefillChunkRows`).

## Results: 512-row chunk, 513.8 -> 555.9 harness / 544 live (2026-11-29)

`Engine::kPrefillChunkRows` is 512 and the runner's `pass_tokens` / `prefill_alignment` now read
that constant instead of repeating 256, so the chunked pass, the serving pass grid and the
checkpoint alignment cannot drift apart again. Nothing else had to change: every chunk buffer
(`bx/bh/bq/bk/bv/battn/bffnh/bffa/bffb/bffout`, the KDA row buffers, the MLA q/gate rows), the
grouped-MoE workspace (`bslots`, `bpair_gate/up/down`, `bpair_q8/scale/sums/scale32`) and the Q8_0
activation buffers (`bchunk_q8/scale/sums`, `bchunk_q8_32/scale32`) are sized from `Impl::kMaxChunk`,
and `PrefillChunk` rejects anything wider. 512 is admitted, correct and faster; 384 was not needed.

**Memory delta.** From the allocation list, chunk scratch is 546 408 B per row: 133 208 floats
(532 832 B) plus 13 576 B of Q8_0 codes/scales and pair codes. That is 133.4 MiB at 256 rows and
266.8 MiB at 512, so the change costs **+133.4 MiB (+139.9 MB)**. Measured, it does not resolve
against the resident model: peak RSS 76 926 / 76 885 MiB at 256 / 512 (77 GB of mapped weights
dominate, run-to-run reclaim noise is larger than the delta) and GTT peak 2 104 860 672 B in both.
Against 118 GiB free that is 0.11 %, so it is not an admission question; a 1024-row chunk would
cost another 267 MiB and still fit.

| check | 256 rows | 512 rows |
| --- | --- | --- |
| pp2048 harness, median 3 (`LING3_PREFILL_CHUNK=1`) | 516.27 / 516.76 / 516.10 (**516.3**) | 556.06 / 555.91 / 555.62 (**555.9**) |
| pass wall clock | 4.687 / 4.683 / 4.689 s | 4.352 / 4.353 / 4.355 s |
| routed MoE (event-timed) | 151.5 ms/pass x 10 = 1.515 s | 249.5 ms/pass x 5 = 1.247 s |
| tiled MLA (event-timed) | ~0.95 s (256-row reading) | 194.6 ms/pass x 5 = 0.973 s |
| golden set, 24 steps | 4/4 | **4/4 token-identical** |
| `ctest -R '^ling3_air'` | | **12/12 passed** (2 vision tests skipped) |
| decode 32 steps x 3 | | 19.41 / 19.39 / 19.40 tok/s (live :8080 19.41-19.45) |
| live :8080, 2 422-token prompt | 4835.8 ms, **500.6** tok/s | 4452.3 / 4467.3 ms, **544.0 / 542.2** tok/s |

Live reads are `prompt_tokens_per_second` from `POST /v1/chat/completions` through the
authenticated llama-swap door on 8080, `max_tokens=1`, `cache_n=0` (a per-run nonce sentence keeps
the component cache from serving the pass); the server's own progress log shows the 512-row grid
(`tokens=512/1024/1536/2048/2422`). Paris answered `Paris`; deployed install digest
`d1b6cbba0942`, module sha256 `9e3201fe8997...`, extension API unchanged (0.3.42, the 0.36.0
runtime in `~/Inference/ling-3-2-air/runtime/gufo`); the A/B build (`dd230dcf43db`, kept as
`runtime/ext.bak-140938-final`) has the same module bytes, so the deployed code is the module that
was measured. The pre-change 256-row module is `runtime/ext.bak-256-c512ab` (sha256 `416f27dd...`).

**Reading.** +7.7 % (harness) and +8.6 % (live), which is **below the >580 the estimate predicted**
and worth recording as a measured fact about the routed stage: doubling the rows costs **1.65x**
MoE time, not 1x, so halving the pass count only recovers 18 % of that stage (1.515 -> 1.247 s)
instead of the ~50 % a weight-traffic model gives (1.515 -> 0.76 s, i.e. ~610 tok/s). The stage is
per-row latency-bound, exactly as the standalone dot measurements said (0.6-2.3 TOPS against the
53 TOPS matrix-core peak), and the pass composition now is dense ~1.54 s (carried over: 20 tiles of
128 rows per prompt at either width), routed 1.25 s, tiled MLA 0.97 s, rest ~0.6 s of 4.35 s.
Everything else stayed row-linear: MLA is 0.973 s for 2 420 rows against ~0.95 s at 256, and decode
is untouched (19.4 tok/s both widths, golden 4/4, 12/12).
Extrapolating the same 1.65x-per-doubling: a 1024-row chunk would cut the routed stage to ~1.03 s,
~585 tok/s, for +267 MiB. That is the whole remaining headroom from width alone; the expert dot's
per-row latency is what still has to change.

## 512-row chunk: 513.8 -> 553.4 tok/s (2026-11-29)

`Engine::kPrefillChunkRows` is 512 now (every chunk buffer, the grouped-MoE workspace and the Q8_0
per-32 buffers scale from it; the runner's `pass_tokens`/`prefill_alignment` read it instead of
repeating 256). Memory delta measured: 546 408 B/row of chunk scratch, **+133.4 MiB** at 512 rows
(peak RSS 76 926 vs 76 885 MiB - below resolution against the resident model; a 1024-row chunk would
still fit in the 118 GiB free).

| check | result |
| --- | --- |
| pp2048, chunk 512 vs 256 (median 3) | 513.4 -> **553.4** (4.37 s per pass, +7.7 %) |
| live :8080, 2 414-token prompt | 500.6 -> **544.0** `prompt_tokens_per_second` |
| golden / decode / ctest | 4/4 / unchanged / 12/12 |
| launcher audit | no other row-width assumption (the remaining 256s are K-quant super-blocks, thread counts, the 512-expert count) |

Why only +7.7 % and not the ~+13 % a traffic halving would give: the routed-expert stage costs 1.65x
time for 2x rows, so it is **latency-bound, not traffic-bound** at this point; halving the pass count
recovers only 18 % of that stage. This closes the chunk-width lever for the expert stage: 32 -> 256
was flat, 256 -> 512 is +7.7 %, and the limit is per-launch latency, not bytes.

Remaining pass at 4.37 s: dense GEMM ~1.54 s (35 %), routed experts ~1.1 s (25 %), tiled MLA ~0.95 s
(22 %), the rest ~0.8 s. To reach 1000 tok/s the pass would have to halve again; each of those three
stages is now within ~2x of its measured bound (dense 4 blocks/CU, expert latency, MLA L2 at
~700 GB/s).

## Results: the 256-row activation tile — built, no spill, +0.9 % (605 -> 610 tok/s), not 1.4x (2026-11-29)

The dense chunk GEMM's tile now also exists at **256 activation rows** (`LING3_GEMM_256=1`): the same
32 output columns and the same single staged weight tile per 256-code block as the 128-row tile, but
**sixteen** 16-row MMA slices over it, so a weight block is read once per 256 tokens instead of once
per 128. It compiles to **256 VGPR / 172 B scratch — the 128-row tile's allocation, no extra spill**
(the sequential-slice design holds: 32 accumulators per lane). It is measurably a *win* in situ and in
the harness, but a small one: dense stage 1 190.0 -> 1 147.7 ms (**1.04x**), pp2048 chunk 512 **605.0
-> 610.2 tok/s (+0.9 %)**. The acceptance bar for this lane was 1.4x / >680 tok/s, so the knob stays
**off by default** and the 128-row tile remains the shipped path.

**What landed.** `GemmVwmmaTileKernel<QT, kGroups, kWarpsPerGroup, kPasses, kRowTiles, kMinBlocks>`
(was `GemmVwmma128Kernel`): the tile's activation rows are `kRowTiles * 16`, and the slice count is
`kRowTiles`, so the 128-row tile is `kRowTiles = 8` (`kGemm128*`) and the 256-row one is
`kRowTiles = 16` (`kGemm256*`). Sixteen slices over four live slices per lane needs **four warps per
column group** (eight warps, 256 threads) rather than two, which halves the register budget per lane
and is why the 256-row tile asks `__launch_bounds__` for two blocks per CU (`kGemm256MinBlocks = 2`)
instead of four. Staging became a strided loop over `kTileCols * 4` (row, half, part) units — exactly
one per thread for the 128-row tile, two steps for the 256-row one — so the staging cost per staged
byte is unchanged. `LaunchGemmVwmmaRows<kGroups, kWarpsPerGroup, kPasses, kRowTiles, kMinBlocks>`
(`src/hip/kernels.hip`) is the launcher body both entry points share; `LaunchGemmVwmma256` slices the
batch into 256-row tiles and leaves the tail to `LaunchGemmWide`, exactly as the 128-row launcher does.
The prepared-activation buffers grew from `kGemm128Batch = 128` to `kGemmTileBatch = 256` rows
(`g_gemm_q` 1.0 -> 2.0 MB, `g_gemm_s32`/`g_gemm_sum` 128 -> 256 KB each); every launcher indexes a row
by its prepared stride, so no other path changes and the 32- and 128-row paths never touch rows
32..255 / 128..255.

**Registers, bench build (`hipcc -O3`, device-only asm metadata, launch-bounds caps in brackets):**

| kernel | VGPR | scratch |
| --- | --- | --- |
| `<2, 2, 1, 8, 4>` 128 rows, 32 cols, 4 warps x 4 slices (shipped default) | 256 (cap) | 172 B |
| `<2, 4, 1, 16, 2>` 256 rows, 32 cols, 8 warps x 4 slices (shipped `LING3_GEMM_256`) | 256 (cap) | **172 B** |
| `<1, 4, 1, 16, 4>` 256 rows, 16 cols, 4 warps x 4 slices | 256 (cap) | 172 B |
| `<2, 2, 2, 16, 4>` 256 rows, 32 cols, 4 warps x 4 slices, 2 K sweeps | 256 (cap) | 184 B |

**Per shape, Q8_0, bench, medians of 5 paired repeats** (`GEMM_BENCH_128=1` +
`GEMM_BENCH_128_TILE` 0/6/7/8; the 256-row rows of the table are their own batch of 256 tokens, so
the ms are divided by 2 to compare per 128 tokens; `wide` is 8 x 32-row wide launches in that column):

| shape (N x K) | 128-tile ms/128 tok | 256-tile 8w/32c ms/128 tok | ratio | 256-tile 4w/16c ms/128 tok | ratio | rel |
| --- | --- | --- | --- | --- | --- | --- |
| ffn gate/up 6144x2560 | 0.249 | 0.321 | **0.78x** | 0.286 | 0.87x | 3.7e-07 |
| ffn down 2560x6144 | 0.380 | 0.365 | **1.04x** | 0.370 | 1.03x | 6.1e-07 |
| attn proj 4096x2560 | 0.218 | 0.252 | **0.87x** | 0.215 | 1.01x | 3.5e-07 |
| attn output 2560x4096 | 0.243 | 0.250 | 0.97x | 0.254 | 0.96x | 5.0e-07 |
| shexp gate/up 768x2560 | 0.101 | 0.107 | 0.94x | 0.102 | 0.99x | 4.0e-07 |
| shexp down 2560x768 | 0.046 | 0.041 | **1.13x** | 0.046 | 1.00x | 2.3e-07 |
| mla kv_a 576x2560 | 0.088 | 0.101 | 0.87x | 0.099 | 0.89x | 3.6e-07 |

Effective weight-read rates for the same rows (GB/s, the bench's column): 268 (128-row) vs 207
(256-row, 8 warps) vs 229 (256-row, 16 columns) on ffn gate/up -- the 256-row tile moves half the
bytes but at a lower rate, which is the whole story below. Correctness is unchanged: worst max abs /
|y|max **6.1e-07** across Q8_0/Q4_K/Q6_K and all seven shapes, batch tails (1/7/16/17/31 rows)
4.9e-07, `PASS` in every mode. The 2-K-sweep control (mode 8, which keeps the 128-row tile's traffic
by re-staging every block for the second slice group) loses per token on six of seven shapes too
(0.85-1.02x), so the loss is not the extra traffic saving -- it is the tile's own per-block cost.

**In situ, chunk 512, `rocprofv3 --kernel-trace`, one 2 420-row pass** (kernel ms):

| bucket | 128-row (default) | 256-row (`LING3_GEMM_256=1`) |
| --- | --- | --- |
| multi-slice tile | 6 426 launches, 985.8 | 3 213 launches, 913.7 |
| wide GEMM (leftovers/tails) | 1 071 launches, 112.7 | 1 071 launches, 109.3 |
| quantisers | 8 224 launches, 91.5 | 5 011 launches, 124.7 |
| **whole dense stage** | **1 190.0** | **1 147.7 (1.04x)** |
| whole pass | 4 066.9 | 3 988.9 |

The quantiser grows 33 ms because a 256-row tile is quantised in one launch per tile instead of two,
i.e. the same rows with half the launch parallelism; that eats a third of the 72 ms the GEMM gains.

| check | 128-row (default) | 256-row knob on |
| --- | --- | --- |
| pp2048 chunk 512, median of 3 interleaved | 604.95 / 606.33 / 604.70 -> **604.95** | 611.40 / 610.22 / 608.94 -> **610.22** (+0.9 %) |
| pass wall clock | 4.000 / 3.991 / 4.002 s | 3.958 / 3.966 / 3.974 s |
| golden set, 24 steps | **4/4** | **4/4** token-identical |
| `ctest -R '^ling3_air'` | 12/12 passed | **12/12 passed** (2 vision tests skipped) |
| decode 32 steps, off / on | 19.41 tok/s | 19.45 tok/s (unchanged) |
| same greedy token and text | `678`, "The" | `678`, "The" |

**Reading.** Halving the dense weight traffic a second time is worth **1.04x**, not the 1.4x the lane
asked for, and the difference from the 128-row landing (1.85x) says the first halving was already past
the point where weight traffic is the limit. Three measured reasons:

1. **The tile is now latency-bound, not traffic-bound.** The 2-K-sweep control (mode 8) moves exactly
   the 128-row tile's bytes and still loses per token on six of seven shapes, so the per-block work --
   16 slices serialised over four live accumulator sets, one 8 KB LDS tile and its barriers -- is what
   the wider tile costs. The 16-column split (mode 7, 4 warps, 4 KB) recovers most of it (attn proj
   1.01x instead of 0.87x), which is the same "fewer warps per block, more blocks per CU" effect the
   128-row lane measured between its own splits.
2. **Blocks per launch halve with the same per-SM occupancy.** The grid is `rows/32` blocks either way,
   but each block now holds twice the work, so the launch's tail is a 256-row block instead of a
   128-row one; at chunk 512 that is one tile per projection per chunk either way, which is why the
   in-situ gain (1.04x) beats the bench's per-shape mix only on the wide-K shapes (ffn down, shexp
   down) and loses on ffn gate/up and attn proj -- the two largest buckets of the stage.
3. **The activation side did not get cheaper.** Each block still streams its own 256 rows x 256-code
   activation block per fragment; doubling the rows doubles that per block, and the LDS-staged
   activation tile that would cut it is not in this change.

**Shipped state.** `LING3_GEMM_256` is opt-in and off by default; the 128-row tile stays the dense
path (the 256-row tile is 0.78-0.87x per token on the gate/up and attn-proj buckets, which dominate).
The measured better 256-row split is the **16-column / 4-warp** one, not the 32-column / 8-warp one the
knob ships (bench 0.99-1.03x of the 128-row tile per token against 0.78-1.13x), but that variant was
not measured in situ, so the knob keeps the configuration whose whole-pass numbers are above.

**Where the dense stage's remaining 1 148-1 190 ms is.** Half of it is weight traffic that the L2/MALL
already serves at ~970 GB/s in situ (the reason the first 128-row landing was 1.85x and not 4x), and
the other half is the per-block serialisation this lane has now measured twice. The lever that is
still unbuilt is the one that removes the *activation* re-reads instead of the weight ones: a
LDS-staged activation tile (the `GemmTile2dKernel` shape, which lost at 32 rows because of its 16 KB
LDS footprint, and which at 256 rows would amortise that footprint over eight times the work).

## Results: the expert launch bound in the engine, and a 1024-row chunk — 605.6 -> 656.8 tok/s (2026-11-29, lane 3ff697bd)

The counter lane's two recommendations, taken in order: the one-line launch bound on
`GroupedExpertWmmaGemvKernel` and then `kPrefillChunkRows` 512 -> 1024. Together they are
**605.6 -> 656.8 tok/s** on pp2048 (median of 3, 2 420 prefill rows): +6.0 % from the bound at
chunk 512 and a further +2.3 % from the width. The branch's bar was >680; **656.8 misses it by
3.4 %**, and the section's last paragraph is where the missing 3.4 % is.

**What landed.** `__launch_bounds__(kWmmaThreads, kExpertWmmaMinBlocks)` with
`kExpertWmmaMinBlocks = 2` on the grouped expert kernel (the counter lane's `bounds2`, the value its
bench picked: 2, 3 and 4 blocks per CU land within 1 % of each other, so the mechanism is the
allocation, not the occupancy target), and `Engine::kPrefillChunkRows = 1024`. Nothing else: every
chunk buffer, the grouped-MoE workspace (`bslots`, `bpair_*`) and the Q8_0 per-32 buffers are sized
from `Impl::kMaxChunk`, and the runner's `pass_tokens` / `prefill_alignment` / clamp read the
constant, so the width change is one number.

**In situ, the launch bound alone** (one binary with the line, one without; same tree, same harness,
pp2048 `LING3_PREFILL_CHUNK=1 LING3_CHUNK_SIZE=512`, interleaved, medians of 3):

| build | pp2048 tok/s (3 runs) | median | routed MoE, event-timed |
| --- | --- | --- | --- |
| 192 VGPR + 12-28 B spill (shipped) | 605.51 / 605.64 / 606.71 | **605.6** | 1 246.4 ms, 5 passes, 249.3 ms/pass |
| `__launch_bounds__(128, 2)` | 641.56 / 641.92 / 642.68 | **641.9** (+6.0 %) | 1 012.7 ms, 5 passes, **202.5 ms/pass (1.23x)** |

1.23x on the stage is the top of the counter lane's 1.10-1.25x range, so the engine build
(RelWithDebInfo) lands on the better end: the allocation fix transfers, and the pass wall clock drops
4.00 -> 3.77 s without a line of arithmetic changing. That is the whole stage gain the counters
promised: after it the kernel sits at 190-218 GB/s of unique weight bytes, this box's DRAM read
ceiling, so no tile or occupancy change on the same traffic can go further.

**Then the width.** With the bound in place a 512-row pass costs each selected expert one weight
read and touches 511 of 512 experts, so the expert traffic per token is set by the *number of
passes*; 1 024 rows halves them (2 420 rows: 5 passes -> 3, of which the last is 372 rows):

| chunk | pp2048 tok/s (3 runs) | median | routed MoE, event-timed |
| --- | --- | --- | --- |
| 512 | 640.46 / 643.21 / 642.15 | 642.2 | 1 014.6 ms, 5 passes, 202.9 ms/pass |
| **1 024** | 656.26 / 656.81 / 657.45 | **656.8** (+2.3 %) | **915.8 ms, 3 passes, 305.3 ms/pass (1.11x)** |

So the two levers compose to **+8.4 %** (605.6 -> 656.8), and the width is worth less than the
bound. The reason is measurable in the per-pass cost: a 1 024-row pass puts 8 192 pair slots over
512 experts, i.e. **16 rows per bucket on average**, and the kernel's weight tile is one 16-row row
tile. Every bucket wider than 16 rows loops over row tiles and **re-stages its weight tiles per
tile** (the kernel's documented `max_rows` loop), so roughly half the buckets read their expert
twice: 305.3 ms per 1 024 rows against 202.9 per 512 is 1.50x time for 2x rows, not the 1.0x a pure
traffic halving gives. The counter lane predicted "somewhere between the 512 step's 1.22x and the
ideal 2x" for the width; the measured stage gain is 1.11x for that reason.

**Memory and admission.** Chunk scratch is 546 408 B/row (measured at the 512 step), so 1 024 rows
is +267 MiB on top of the 512-row allocation. Measured peak RSS: 78 727 344 KiB at chunk 512 vs
78 726 996 KiB at 1 024 -- below resolution against the 74.87 GiB of mapped weights, as at the 512
step; the live server reports `rss_mib=77380` and `host_available_mib=120476` while serving the
2 433-token prompt. Not an admission question.

**Correctness.** The launch bound changes no output, checked two ways:

- **Operator suite built twice**, with and without the bound, from the same tree: every numeric line
  is byte-identical between the two logs (only bench timings differ). The grouped cases read
  `grouped moe wmma matches per-row 0.015625`, `max abs 1.562e-02, max rel 3.343e-03` and the
  Q8_0/Q5_K pair `max rel 6.924e-04` in *both* builds -- that path's accuracy against the float
  per-row dot (int8 activation quantisation), unchanged by the allocation. The suite's 7 failures
  (delta rule, router ids/weight, moe gather, gemm Q8_0, the grouped wmma relative-error threshold)
  are the same 7 in both builds and predate this change.
- **Engine level:** the harness's logits line is identical at both widths and in both builds
  (`top5: 678=23.013 1921=17.491 3544=16.108 2496=15.494 40=14.782`), the golden set is **4/4
  token-identical** at 24 steps, `ctest -R '^ling3_air'` is **12/12 passed** (2 vision tests
  skipped), and decode 32 steps is **19.66 / 19.66 tok/s** against 19.41-19.45 before (the decode step
  also runs the expert kernel, so the bound applies there too; the difference is inside the
  run-to-run spread, and live reads 19.5).

**Deployed and live.** Module built from this tree into a fresh store and installed over
`~/Inference/ling-3-2-air/runtime/ext` (backup `ext.bak-20261129-172313`; module sha256
`21d87f262d0ee9422bb2dbe6e4eb4eb6932dc035fac322826b136639e8b5a420`, extension API 0.3.42):

| live check | result |
| --- | --- |
| `/ready` after `sh /tmp/start-ls-ling32.sh` | **200** |
| Paris through the authenticated :8080 door | **`Paris`** (25 completion tokens, 19.5 tok/s) |
| 2 433-token prompt, `prompt_tokens_per_second` | **685.3** (previous live at 512: 609.1) |
| server's chunk grid (`--log-progress`) | `tokens=1024/2048/2433`, `max_prefill_chunk_tokens=1024` |
| live decode | 19.5 tok/s |

**Reading, and where the missing 3.4 % is.** The bound was the free one and it landed at the good
end (1.23x, +6.0 %); the width paid 1.11x because a 1 024-row pass's 16-row average bucket overflows
the 16-row weight tile. The next lever is therefore *not* a bigger chunk and not occupancy: it is
either an expert bucket tile of 32 rows (two row tiles' worth of activations over one staged weight
tile -- the same "stage once, sweep more slices" move the dense 128-row tile made, and here it
applies exactly to the half of the buckets that overflow) or a bucket-aware launcher that keeps each
launch's buckets inside one row tile. Either turns the measured 1.50x per doubling into the 1.0x the
traffic model has been promising since the 512 step, which is ~3.45 s per pass = ~700 tok/s; the
>680 bar sits between those two numbers.
