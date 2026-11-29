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
