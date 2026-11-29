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
