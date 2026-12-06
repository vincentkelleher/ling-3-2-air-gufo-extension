# Optimization plan: decode and prefill to the hardware limit

## Campaign 2 — baseline and rules (2026-11-30, GPU exclusive)

Second pass over this plan, run with llama-swap stopped so the GPU is the only tenant. The rules were
fixed before any code changed:

| rule | value |
| --- | --- |
| push policy | one branch per phase; merged to `main` only when the phase gate passes; both branches pushed |
| "real improvement" | interleaved A/B, median of 3, ahead of the baseline outside run-to-run noise, with golden 4/4 and `ctest -R '^ling3_air'` 12/12 at that commit |
| else | the phase body is reverted and its number recorded here as a rejected lever; the knob and the note stay |
| verification | full gate per phase (A/B, golden, ctest, `tools/ppl_check.py` where the arithmetic changes); spot A/B per sub-step |

**Single build tree for harness and module.** Everything below is built and measured from
`/work/ext-hip-0381` (Gufo **0.38.1**, extension API 0.3.58), i.e. the same source revision and the
same compiler as the binary in `runtime/gufo`. Earlier campaigns measured the harness out of the
0.36.0 tree; that A/B was flat (830.7 vs 830.5 prefill) but one tree removes the question.

**Baseline measured 2026-11-30 20:23 UTC, GPU exclusive, medians of 3**
(`tools/bench_report.py`, `--no-roofline`, `RelWithDebInfo`):

| measurement | value | runs |
| --- | --- | --- |
| decode, depth 0, 16 steps | **26.71 tok/s** | 26.68 / 26.71 / 26.73 |
| decode, depth 512 | **26.30 tok/s** | 26.29 / 26.30 / 26.31 |
| decode, depth 2048 | **24.77 tok/s** | 24.76 / 24.77 / 24.79 |
| decode, tg128 | **26.63 tok/s** | single median of 3 |
| prefill, chunk 1024 | **842.93 tok/s** (3 381 rows, 4.011 s) | 844.83 / 842.72 / 842.93 |

The prefill fixture `~/ling32-work/pp2048.txt` is the **3 381-row** one (the 830.7/830.5 A/B fixture),
not the 2 420-row one the 862 tok/s figure was taken on; `--expect-prefill-rows 3381` pins it. For
reference, the same tree measured 26.14 encode / 830.5 prefill on the 3 381-row fixture on 2026-11-30
with llama-swap running, so this session's box reads ~1.5 % faster with the GPU to itself.

**Correctness baseline at this commit** (the set every later phase diffs against):

| check | result |
| --- | --- |
| `ctest -R '^ling3_air'` | **12/12 passed** (`ling3_air.vision` and `ling3_air.image_forward` skipped) |
| golden set, 24 steps | **4/4 token-identical** (plain / arithmetic / tool-call / thinking-on) |
| operator suite | **8 failures, all recorded**: `delta rule out` 5.9e-2, `delta rule state` 0.81, `router expert ids` 1, `router weight` 1.6e-2, `moe gather` 7.2e-2, `gemm Q8_0` 2.5e-2, `norm+quant values`/`scales bit-identical` (the intermittent pair) |

The operator line has to be compiled with the translation units only — `src/hip/gemm_wmma.hip`,
`wmma_iu8.hip` and `wmma_f16.hip` are include-only headers now, so `src/hip/*.hip` no longer builds:

```sh
hipcc -O3 --offload-arch=gfx1151 tests/operator_gpu_test.cpp -I. \
  src/hip/kernels.hip src/hip/layers.hip src/hip/attention.hip src/hip/moe.hip \
  src/hip/ops.hip src/hip/vision.hip -o /work/campaign/opgpu
```

### Deployed: the 2026-12-06 module, and its live checks

`master` at `6555a00` plus this commit, module sha256 **`8a274780e368…75b5b4`** (install digest
`586d6b2fa5266cb9c8734c5b6cc593e2e89c739e7f470e4d9b022b165f55c9d6`), installed into
`~/Inference/ling-3-2-air/runtime/ext`; the previous module (campaign 2's `ba47f0cb…`, install digest
`f5ceca6a1485…`) was backed up to `ext.bak-20261206-015125`. The module carries the split-K MLA
kernels and the speculative backend (`strings` on the .so shows `MlaSplitKLatentKernel`,
`MlaSplitKCombineKernel`, `speculative_backend`).

**The full matrix on this build** (`matrix.sh splitk quick` + `matrix.sh splitk deep`), GPU
exclusive, medians of 2, against the campaign-2 baseline measured on `4f9a889`:

| arm | campaign-2 baseline | this build | change |
| --- | --- | --- | --- |
| pp512 | 874.2 | **860.0** (424 rows) | -1.6 % |
| "pp2048" (the pinned 3 381-row fixture) | 910.2 | **902.8** | -0.8 % |
| pp4096 (3 256 rows) | 919.8 (3 381 rows — see below) | **912.7** | -0.7 % |
| pp8192 (6 494 rows) | 909.2 (3 381 rows — see below) | **806.3** | **-11.3 %** |
| decode depth 0 | 28.38 | **31.99** | **+12.7 %** |
| decode depth 512 | 28.02 | **31.74** | **+13.3 %** |
| decode depth 2048 | 26.14 | **30.80** | **+17.8 %** |
| decode depth 8192 | 21.40 | **27.94** | **+30.6 %** |
| decode depth 32768 | 9.41 | **12.18** | **+29.4 %** |
| TG128 / TG256 | 28.36 / 28.31 | **31.92 / 31.86** | +12.6 % / +12.5 % |
| MTP loop, 32 tokens | 2.85 s (11.2 tok/s) | **0.91 s (35.2 tok/s)** | 2.8x faster |

**Correction (2026-12-06, from the audit).** Until this commit `matrix.sh` built its larger
fixtures with `head -c $((PP * 4))` from the 17 011-byte, 3 381-row `pp2048.txt`, so the pp4096 and
pp8192 arms ran the *same* 3 381 rows and were printed as 8 192-row numbers. The script now repeats
the source until the fixture is the requested size and the table above reports the rows the engine
actually evaluated (424 / 3 381 / 3 256 / 6 494). At a real 6 494 rows prefill is **806.3 tok/s**,
not 903.7: the earlier pp4096/pp8192 rows in this file were not measurements of those sizes. pp2048
(3 381 rows, the pinned fixture every earlier number was taken on) is unaffected: **902.8** against
the card's 901 target.

The prefill rows are otherwise 0.7-1.6 % below the campaign-2 baseline, which is the box-to-box
spread this file already documents for identical code (~1 % between sessions, measured twice); the
decode rows are in a different class. Depth 32768 is the row that was missing: **12.18 tok/s against 9.41 on the
build it was last measured on**, and the split-K MLA's depth trend (depth 0 neutral, +0.4 % at 512,
+3.3 % at 2048, +14.7 % at 8192) is what makes the deep row move most.

Live checks through `tools/campaign2/livepod.sh` (the gufo-runtime container, `runtime/ext` as
`$GUFO_EXTENSIONS_DIR`), **both with and without speculation**:

| check | plain | `LING3_SPEC_DRAFTS=1 LING3_SPEC_ADAPTIVE=1` |
| --- | --- | --- |
| `/ready` | 200 after 2 s | 200 after 2 s |
| greedy "The capital of France is" | "… is **Paris**." | "… is **Paris**." |
| `tools/check_http_restore.py` | **3/3 OK** | **3/3 OK** |

The matrix recorded below (pp512 864.4 / pp2048 903.2 / pp4096 913.3 / pp8192 903.7; decode
31.99 / 31.74 / 30.80 / 27.94 at depth 0/512/2048/8192; TG128 31.92, TG256 31.86) is the dev tree's
`ling3_air_forward_test` from the same commit the module was installed from, which is how every
earlier "deployed build" row in this file was taken.

### Audit status (2026-12-06): what is closed, what is open

An independent audit of the completion claim raised seven objections. Their state, so the next
session starts from fact rather than from a task tree:

| # | objection | state |
| --- | --- | --- |
| 1 | speculation does not pay on normal workloads | **OPEN.** Greedy live suite median -0.7 %, temperature 1 -0.1 %; the 1.10x is the 100 %-acceptance engine loop. The verify pass is 45.8 ms for two rows and the pair dot is 205 GB/s against 316 for one row; the pair-`v_dot4` form was built and **rejected** (205 -> 210 GB/s on the 4096x2560 shape, worse on three others, 0 mismatches), so the next lever is the routed gather's pair form: the decode gather is 7.61-7.66 ms for one row and the two-row pass measures 14.4-15.5 ms, i.e. **exactly two sequential gathers with no weight sharing at all** -- a pair form's target is ~7.6-8 ms, worth up to 7 ms of the pass |
| 2 | zero-copy KDA/MLA rollback absent | **CLOSED** -- the MLA cache needs no copy at all (append-only, rows >= live are overwritten before read); snapshot is the KDA copy alone, 0.86 ms, state check 0 of 86 |
| 3 | D4+P4's prefill half missing | **OPEN.** prefill MLA is 646 ms of a 3 754 ms pp2048 pass (17 %); multi-head register-Q FlashMLA / batched WMMA absorb is not implemented, and task-d4p4's "complete" therefore over-claims its card |
| 4 | pp4096/pp8192 baselines invalid | **CLOSED** -- `matrix.sh` repeated the 3 381-row fixture; it now builds real fixtures and the numbers are 424 / 3 381 / 3 256 / 6 494 rows, **806.3 tok/s at 6 494 rows** rather than 903.7 |
| 5 | quality/gate evidence incomplete | **PARTLY CLOSED.** Median-of-3 prefill runs and the corrected sizes are in; still missing: the split-K's top-k/KL agreement on the 44-row probe, a median-3 A/B of the speculation changes across depths, and an explicit MTP on/off arm in the matrix |
| 6 | QFN comparison | **OPEN, environment.** The only same-box QFN numbers are another checkpoint's service (Qwen4-35B in `ls-qwen4`), which cannot be resident with this model on a 124 GB GTT; the kernel inspection (`notes/optimization-plan.md`, Gufo's native QFN kernels) is the reusable-technique half and is done |
| 7 | artifacts and branches | **CLOSED for branches** (all 54 campaign branches are on origin); the live-check output is recorded in this file rather than as a saved log, and `ls-qwen4` is stopped with its restart line saved |

### Handoff — the 2026-12-06 session (read this first)

**Where the build is.** `master` at `6555a00`, pushed; tree = `/work/ext-build-0381` (Gufo 0.38.1);
module `8a274780…` installed in `runtime/ext` (above). Decode **31.99 / 31.74 / 30.80 / 27.94 tok/s**
at depth 0/512/2048/8192, pp2048 **903.2**, TG128/256 31.92 / 31.86, MTP loop 0.23 s for 8 tokens
with 4/4 accepted.

**What this session kept**, each with its own A/B table and gate:

| change | effect | commit |
| --- | --- | --- |
| the verification pass is state-exact (per-row MLA, per-row expert gather, `LING3_VERIFY_WARM` on) | state check **0 of 86** entries; the callers' re-feeds go: mtp loop 1.93 -> **0.91 s** / 32 tokens (**35.2 tok/s** against plain 31.9) | `5abbea6` |
| exact rejection sampling at temperature > 0 + an adaptive on/off in the runner | 8-class live suite: greedy median -0.7 % (content identical), temp 1 -0.1 %; TV 0.0017 against p | `f60d56f` |
| `LING3_MLA_SPLITK` — the decode latent sum split over position tiles | **+14.70 %** at depth 8192, +3.29 % at 2048, +0.41 % at 512, -0.06 % at 0; ppl identical | `27321bf` |

**What is measured and left off**: speculation itself (opt-in, default off — it pays only above
~90 % acceptance on this box), the fp16 router/beta/gate read (golden 3/4), the fp16 KV shadow
(neutral), the prepared-dot grouped MoE for narrow batches (39-41 ms against the per-row gather's
14-15), the 32/64-row expert tiles (P3, -12 %).

**What is still open**, in the order a next session should take it:

1. **The verification pass is still the half of speculation that does not pay**: 45.8 ms for two
   rows, of which the pair dots run at 185 GB/s against one row's 316 GB/s. The pass reads ~4.4 GB
   at 96 GB/s effective, so it is *not* bandwidth-bound; the pair dot is ALU-bound on twice the
   integer work per weight byte, and `v_dot4_i32_i8` is the instruction that exists for that (its
   repack already exists and is bit-identical). That is the next experiment.
2. **D4+P4's remaining piece** is the prefill-side multi-head register-Q FlashMLA / batched WMMA
   absorb: prefill MLA is 646 ms of a 3 754 ms pp2048 pass (17 %), the largest measured prefill
   item left. The fp16 `k_absorb`/`v_absorb` bullet is bounded at 0.73 ms/token (2.3 %) with a
   <=1.2 % ceiling and is deliberately not attempted while the golden gate is the cost of a
   precision change.
3. **Depth 32768** on this build (`matrix.sh deep`, ~60 min per run) — the one campaign arm recorded
   from an older build; the split-K MLA's gain should grow with depth rather than shrink.
4. Optional prefill work: pp2048 903.2 with the 901 target met, the dense and expert GEMMs within
   1.5-2x of their bounds, and every prefill lever that lost in section 9.
5. **Re-quantisation stays where the plan put it: after the kernel work, and only with perplexity
   plus task-quality evidence.** None was attempted in this campaign -- every accepted lever is an
   arithmetic-preserving or reordered-fp32 change with golden 4/4 and, where the arithmetic moved,
   `tools/ppl_check.py` parity -- so there is no re-quantised form for the gate to have passed, and
   the risk register's entry (attention re-quantisation, default off) is unchanged.

**Box state.** The model files moved: `~/Models/*` are symlinks into `/mnt/ai-secondary-dsk/models`,
so `pod.sh` and `livepod.sh` bind-mount that path too (without it `LING3_GGUF=/models/...` does not
resolve in the container, and the failure reads as a missing model). The other project's `ls-qwen4`
gufo-runtime container holds 54 GB of the 124 GB GTT and was **stopped** for these windows; it must
stay stopped for the Ling-3.2-air service to load (a zero-copy registration needs ~79 GB). Its full
`podman run` line is `~/ling32-work/campaign/RESTART-ls-qwen4.txt`.

### Handoff — the 2026-12-03 session (read this first)

**Where the build is.** `master` at `0f35dad`, tree = `/work/ext-hip-0381` (Gufo 0.38.1, same
compiler as `runtime/gufo`). Decode **31.89-32.02 tok/s at depth 0**, 31.73 at 512, 29.85 at 2048,
24.54 at 8192; pp2048 **913.2**, pp4096 923.6; TG128/256 31.91/31.84; MTP loop 2.14 s for 32
tokens (exact, still 2x a plain decode, so still opt-in). Against the campaign-2 opening baseline
that is **+12.7..+14.3 % decode** and +0.3..+1.7 % prefill (`matrix.sh session3 quick`).

**What this session kept**, each with its own A/B table and gate:

| change | effect | commit |
| --- | --- | --- |
| router select's bookkeeping on warp 0 | select 2.25 -> 0.97 ms, +1.9..2.5 % | `31bf913` |
| KDA `beta` dot on the auxiliary stream | +2.2..2.4 % | `984534d` |
| four rows a warp in the F32 GEMV (router dot) | 105 -> 148 GB/s, +1.5..+2.1 % | `cff5f06` |
| hoisted sub-block loop in the Q5_K `down` dot | 2.19 -> 0.66 ms, +3.7..+5.1 % | `ea18ccd` |
| shared expert's silu*mul + residual folded into its dots | window 2.42 -> 2.29 ms, +0.30..+0.41 % | `0f35dad` |

The routed-expert stage went **176 -> 200 GB/s** (1 516 MB over 7.58 ms), inside the 190-218 GB/s
band the analysis gave the prefill class -- the second campaign's headline target.

**What is measured and left off** (numbers in section 9): the decode MLA absorb read as float4
and split four ways per head (both lose), the F32 router dot with a whole block on the row (fastest
form measured, cannot ship -- it moves every router score), eight rows a warp in the F32 dot.

**What is still open**, in the order a next session should take it:

1. **D5's remaining pieces.** The verification pass is now the chunked path with the pair dots
   (**45 ms**, round **52.9 ms** for two tokens, **1.18x** plain decode, every arm exact). The
   blocking item is the **chunked pass's final state**, now localised to the stage:
   `LING3_VERIFY_STATE_CHECK=1` (two entries a layer: conv/cache then delta) shows the sequential
   verification matches the token path in layers 0-41 in **both** parts (only the MTP block's cache
   differs, by design), while the chunked one differs in **77 of 86** entries -- layer 0's
   *convolution* state matches and its *delta* state differs by 2.6e-05, and the drift then reaches
   every later layer (0.27 by layer 1, 693 by layer 33) because the residual those states are
   updated from is what moves. Swapping just the delta kernel for the token path's per row did
   **not** remove it (2.62e-05 against 2.63e-05), so the drift enters in the batched
   **conv/norm/gate** pipeline that feeds the delta.

   **The plan that follows from that.** Keep the chunk path's batched MoE (13.4-15.7 ms for two
   rows, the deduplicated bucket form) and its now-paired projections, and replace only the KDA
   pre-state pipeline and its epilogue with the token path's own kernels run per row
   (`LaunchConv1dStep3Silu`, the two `LaunchL2Norm`s, `LaunchKdaGate`, the existing `beta` row, the
   delta, and the epilogue). That costs ~2 ms over the batched form (2 × the token path's ~3.2 ms
   state phase against ~4.5 ms batched) and should make the state exact, which is what lets the
   callers' re-feeds go: the round would be `draft 2.9 + snapshot 0.9 + verify ~48 + head 3.9 =
   56 ms` for two tokens, **~1.1x plain decode with the re-feed gone** (against 0.52x today, where
   the re-feed costs two more trunk steps). Verify with `LING3_VERIFY_STATE_CHECK=1` (expect 1 of 86
   entries, layer 42) before touching the callers.

   Two things a first attempt at that established, so they are not repeated: the *MLA* batching is
   not the cause (`LING3_MLA_BATCH=0`, i.e. the per-row attention inside the chunk pass, leaves the
   drift at 77 of 86 entries), and a hand-written per-row KDA pipeline in the chunk pass made it
   *worse* (layer 0's delta 1.3 instead of 3e-05), so that swap has a bug rather than a rounding
   difference. **Diagnose it with the existing dumps instead of by inspection**: run the mtp test
   with `LING3_DUMP=1` once with `LING3_VERIFY_SEQ=1` and once `=0`, then diff
   `/work/p_qproj_<pos>.bin`, `p_convq_*`, `p_qn_*`, `p_ck_*`, `p_gate_*`, `p_beta_*`, `p_delta_*`,
   `p_state_*` for the same position -- the token path writes all of them, and the first file that
   differs names the stage. The chunk side of that dump is in the pass now (`/work/c_convq_<pos>.bin`,
   `c_convv`, `c_qn`, `c_gate`, `c_beta`, `c_delta`, written when `LING3_DUMP=1` and the batch is two
   rows or fewer).

   **The dumps answered it.** With the chunk pass dumping layer 0's stages and the token path
   dumping the same stages (`LING3_CHUNK_DUMP=1`, one `LING3_VERIFY_STATE_CHECK` run produces both,
   at the engine's live position), position 57, row 0:

   | stage | entries differing | worst abs |
   | --- | --- | --- |
   | conv q / conv v | **0 of 4 096** | 0 |
   | L2-normalised q | **0 of 4 096** | 0 |
   | KDA gate | **0 of 4 096** | 0 |
   | **beta** | **32 of 32** | **3.1e-05** |
   | delta output | 4 027 of 4 096 | 1.4e-07 |

   So the conv, the L2 norms and the gate are bit-identical and **`beta` is where the drift is
   born**: the token path computes it with the F32 GEMV on the original matrix, the chunk path got it
   from the fp16 cast copy (`LING3_GEMM_F16`) that prefill uses for throughput -- a precision
   difference between prefill and decode, not a bug in either. Narrow batches in `Gemm` now take the
   token path's F32 GEMV per row, which moved layer 0's delta from 2.6e-05 to **1.9e-07** and left
   the drift ULP-level rather than structural (layer 1's cache 0.45 on a 22 820 sum of squares,
   ~2e-05 relative). The verification also got slightly faster with it, 45.2-46.3 -> 44.1-44.9 ms,
   because the F32 GEMV is cheaper than the tile for two rows.

   With `beta` fixed the dumps go to zero one stage at a time: the normalised hidden (0 of 2 560),
   conv q/v, the L2-normalised q and the gate (0 of 4 096) and **beta itself (0 of 32)** all match,
   and the only remaining difference is the delta rule's own output (3 653 of 4 096 by 3.7e-09) --
   i.e. the chunkwise delta rule is not bit-identical either. A narrow batch now runs the token
   path's delta kernel per row for that reason (which costs ~1 ms: the verification measures
   45.0-46.1 ms against 44.1-44.9 without it) and the per-layer deltas fall to 1e-10..1e-07.

   The last stage upstream of the residual was the epilogue, and the dumps named it too: with the
   delta exact, the normed-and-gated output still differed by 0.21 because the token path folds the
   output-gate norm, the sigmoid multiply and the quantisation into
   `LaunchRmsNormMulSigmoidQuant32` while the chunk path ran a norm and a multiply launch. A narrow
   batch now runs the fused kernel per row, and **layer 0 is bit-identical end to end**: normalised
   hidden, conv q/v, L2-normalised q, gate, `beta`, delta output and epilogue all report 0 differing
   of their lengths. The verification stays at 45.9 ms and the loop at 1.91 s with 0 failures.

   What is left after that is 72 of 86 entries, all small (1e-10 to 1e-04 in a sum of squares of
   ~2e4, with one layer at 1.8e-04 relative) and layer 42 -- i.e. ULP-level accumulation through
   the residual rather than one stage. `LING3_MLA_BATCH=0` does not change that count, so the MLA
   batching is not the remaining source; the next suspects, in the order the dumps would settle
   them, are the fused `LaunchRmsNormQuant32` against the chunk path's separate norm +
   `LaunchQuantizeGemmActivations32` at each layer's *attention* norm, and the residual/epilogue
   adds.

   **Trap that stops the dump comparison working as written:** `LING3_DUMP=1` deliberately takes the
   six-launch conv path for layer 0 (`conv_debug`) instead of `LaunchConv1dStep3Silu`, and the mtp
   test's loop then diverges (rc=1) before the state check runs, so neither side's dumps are usable
   from that run. Dump the conv output *after* the fused launch instead of bypassing it, or compare
   the stages downstream of the conv (`c_qn`, `c_gate`, `c_beta`, `c_delta`) against a token-path run
   taken without the knob. After that: exact rejection sampling for temperature > 0 and the adaptive
   on/off switch (the adaptive-speculation card).
2. **Adaptive speculation in the runner** (its own card): temperatures above 0 need exact
   rejection sampling; `usage.draft_tokens`/`_accepted` and per-step verify/rollback costs are
   not yet reported per prompt class, and the knob default must follow that measurement.
3. **Depth 32768** on this build (`matrix.sh session4 deep`, ~60 min a run) -- the one campaign
   arm still recorded from the old build (9.41).
4. **Re-deploy**: `runtime/ext` still holds the campaign-2 module (`ba47f0cb...`), which is now
   ~11 % behind this tree on decode. The final deploy step replaces it and re-records the matrix
   against the module's own sha256.
5. Optional prefill work: pp2048 is 913.2 with the card's >901 target met; the dense and routed
   GEMMs are within 1.5-2x of their own bounds and every recorded prefill lever that lost is in
   section 9.

**Trap that bit twice this session**: an empty `LING3_PROMPT_FILE` exported into the container
makes `ling3_air.forward` fail (it tries to open `""`), which reads as a real regression. `gate.sh`
and `bitident.sh` unset it; hand-written probe scripts must too.

### D5: the speculative pass's state is exact, and the re-feeds are gone (2026-12-05)

The outstanding blocker from the session above was that a two-row chunked verification left a
*different final state* than two token steps, so every caller re-fed both accepted tokens through
`ForwardToken`. **That is fixed: the pass now leaves a bit-identical state in all 86 digest entries,
and the re-feed is no longer needed.** The method was the dumps, and they named two stages in this
order.

**How the first differing layer was found.** `LING3_DUMP_BLOCKS=1` already writes the chunk's
post-block residual per layer to `/work/xc_<il>.bin` and the token path's to `/work/x_<il>_<pos>.bin`,
so one `LING3_VERIFY_STATE_CHECK=1` run produces both sides and the layers can be diffed row by row:
the first layer whose residual differs is the first block that is not exact.

```
layer  0  row0 0/2560 max 0.000e+00      layer  3  row0 0/2560 max 0.000e+00
layer  1  row0 0/2560 max 0.000e+00      layer  4  row0 0/2560 max 0.000e+00
layer  2  row0 1622/2560 max 2.980e-08   layer  5  row0 2560/2560 max 1.123e-03
```

`LING3_CHUNK_DUMP_LAYER=<il>` (new) adds that layer to the layer-0 stage dump set -- the block's
attention output, its pre-`axpy` residual, its `ffn_h`, its router ids/weights and its post-MoE and
post-shared-expert residuals, each written as `c_<stage>_<il>_<pos>.bin` against the token path's
`t_<stage>_<il>_<pos>.bin` (both dump sets now carry the layer, so two layers can be compared from one
run).

| layer | stage | chunk vs token |
| --- | --- | --- |
| 2 | attention output | **0 of 2 560** -- exact |
| 2 | post-FFN residual | 1 ULP on 1 622 of 2 560 |
| 5 | attention output | **2 560 of 2 560, max 1.6e-04** |

Layer 2 is a KDA block whose FFN is routed, and the two rows shared an expert there: the chunk pass
ran the bucket schedule through the WMMA int8 expert GEMM (`LING3_WMMA_MOE`), whose integer
accumulation order is not the prepared dot's. Layers 0 and 1 had no shared bucket, which is why they
were already exact. Layer 5 is the first MLA block (`KKKKKM...`), and its attention ran the chunk's
fp16 matrix-core form (`LING3_MLA_F16`: `Q.K^T`, `P.V` and the value absorb on fp16 operands), i.e. a
precision difference from decode's fp32 absorb, not a bug.

**What narrow batches do now** (`M <= 2 && LING3_VERIFY_PAIR`):

| stage | before | now | why |
| --- | --- | --- | --- |
| MLA attention | fp16 matrix-core tiled form, 2.46 ms for the pass | the token path's per-row flat form (`LaunchMlaAbsorbQ`/`Scores`/`Softmax`/`LatentSum`/`ValueAbsorb`), same 2.46 ms | fp32 absorb, decode's own arithmetic |
| routed experts | WMMA bucket schedule, 13.4-15.7 ms | the per-row `LaunchMoeGather`, **14.4-15.5 ms** | exact and no slower |

The per-row MoE gather is also the *fast* option here: the prepared-dot grouped form
(`LaunchMoeGatherGrouped`, bit-identical to per-row) launches one tiny grid per (expert, pair) bucket,
and eight slots over 1-2-row buckets measured **39.4-41.1 ms** for the pass, i.e. the verification went
45 -> 72 ms. **Rejected with its number**; the per-row gather is what ships for narrow batches. Prefill
is untouched (the grouped WMMA path stays the default for `M > 2`).

**With those two stages exact, and `LING3_VERIFY_WARM=1` (now the default) building block 42's cache
rows and the carry from the pass's own hidden states:**

| check (`LING3_VERIFY_STATE_CHECK=1`) | before | after |
| --- | --- | --- |
| digest entries differing, chunked verify | 72 of 86 | **0 of 86** |
| ... with the prepared-dot grouped MoE | 67 of 86 | -- (rejected) |
| ... sequential verify | 1 of 86 (block 42, by design) | **0 of 86** (it warms block 42 itself now) |

`LING3_SPEC_REFEEED=1` restores the old caller shape (restore + re-feed every accepted token); the
default keeps the pass's state and restores + replays only the accepted prefix of a rejected round
(one step, not two). Both arms are exact: `ling3_air_mtp_test` 0 failures, token and logit delta 0
against plain greedy, 16/16 drafts accepted.

| the mtp loop, 32 tokens | round | loop | rate |
| --- | --- | --- | --- |
| re-feeds kept (`LING3_SPEC_REFEEED=1`) | 53.6 + 2 x 31.4 ms | 1.93 s | 16.6 tok/s |
| **no re-feed (default)** | **53.6 ms for two tokens** | **0.91 s** | **35.2 tok/s** |

Plain decode on the same tree is 31.9 tok/s, so **speculation now pays: 35.2 against 31.9, 1.10x**,
and the round is `draft 2.85 + snapshot 0.89 + verify 45.8 + head 4.05 ms`. It is still opt-in
(`LING3_SPEC_DRAFTS`, off) until the adaptive switch has measured the acceptance rate on the
representative prompt suite -- the card's rule is that the knob default follows the measurement, and
one synthetic 100 %-acceptance loop is not that measurement.

Gate: `ctest -R '^ling3_air'` **12/12**, golden **4/4** token-identical, operator suite **6 failures**
(the documented baseline is 8; the intermittent norm+quant pair did not fire).

**Box state change, and the two traps it caused.** `~/Models/bartowski` is now a symlink into
`/mnt/ai-secondary-dsk/models` (moved 2026-12-04), so `pod.sh` bind-mounts that path too -- without it
`LING3_GGUF=/models/...` does not resolve inside the container. The other project's `ls-qwen4`
gufo-runtime container held 54 GB of the 124 GB GTT, and a zero-copy weight registration needs ~79 GB,
so it failed with `cannot register a weight shard: invalid argument`; it was stopped for these windows
(its full `podman run` line is in `~/ling32-work/campaign/RESTART-ls-qwen4.txt`).

#### Speculation in the serving runner: exact at temperature 0 and above, and adaptive (2026-12-05)

The runner's speculative step used to verify by *feeding* the trunk once and comparing its argmax to
the draft, then feeding the draft when it matched -- correct, and exactly as expensive as plain decode,
so it could never be faster. It now uses the verified pair pass (above): draft with block 42, verify
`{current, draft}` in one chunked pass, keep the pass's state when the draft is accepted (no re-feed),
and replay `current` only when it is not.

**Greedy.** Byte-identical by construction: every published token is the trunk's own argmax. Checked
live, not only in the mtp test: `tools/check_http_restore.py` with `LING3_SPEC_DRAFTS=1` passes all
three of its checks (restored continuation, SSE + disconnect, two slots on one engine).

**Temperature above zero.** A draft can only be accepted against a *distribution*, so the pass now
also copies each verified row's logits (`Engine::VerifyDraftsLogits`) and the runner applies the
standard rule: draw `d ~ q` from the draft head's own unconstrained distribution, accept with
probability `min(1, p(d)/q(d))`, and on rejection draw from the residual `(p - q)+`. `p` is the
request's own `SamplerState` applied to the verified row, so the filters, penalties and grammar are
the host's, not a second implementation.

The residual must subtract the *whole* of `q`: the one-token form (`(p - q)+` with only the rejected
token's probability) leaves the rest of `q`'s mass in the residual and biases the output. Measured by
`tests/sampling_test.cpp`, 400 000 draws against a 64-token target row:

| residual form | total variation from `p` | worst token |
| --- | --- | --- |
| rejected token's probability only | **0.178** | 7.2 % off |
| the whole `q` | **0.0017** | 1.44 sigma |

That test is the sampler's distributional check and it runs in ctest; it also pins the acceptance rule
itself (`p >= q` always accepts, `p = q/2` accepts half, `q = 0` never).

**Adaptive on/off** (`LING3_SPEC_ADAPTIVE`, on): the switch prices a plain step (one per slot, timed)
and each round, and speculates only while `round_ms / (1 + acceptance) < plain_ms`. Both terms are
measured, so a class of text whose drafts do not land disengages by itself; the only speculation it
spends without evidence is the single bootstrap round it needs to price a round.
`LING3_SPEC_ADAPTIVE=0` pins it on for an A/B.

**Measured on the live server** (`tools/campaign2/spec_suite.py`: 8 prompt classes, 128 tokens each,
3 interleaved A/B/A/B/A/B server restarts, 1 session, greedy):

| class | A tok/s (plain) | B tok/s (spec + adaptive) | delta | accepted |
| --- | --- | --- | --- | --- |
| coding | 30.52 | 30.19 | -1.1 % | 83 % |
| english prose | 30.36 | 30.22 | -0.4 % | 90 % |
| french prose | 29.78 | 29.27 | -1.7 % | 0-92 % | 
| mathematics | 29.90 | **30.51** | **+2.0 %** | 96 % |
| json | 28.85 | 28.44 | -1.4 % | 80 % |
| tool-call | 29.35 | 28.98 | -1.3 % | 80 % |
| long context | 27.07 | **27.25** | **+0.7 %** | 94 % |
| repetitive | 30.41 | 29.98 | -1.4 % | 67 % |
| **median** | **29.84** | **29.62** | **-0.7 %** | |

Served content is identical on all eight classes. At temperature 1 (3 interleaved reps, same prompts)
the median is 29.43 vs 29.39 tok/s, **-0.1 %**, with per-class deltas from -1.8 % (long context) to
**+5.4 %** (json) and acceptance 77-97 %; token equality does not apply there, the distributional test
above is the exactness evidence.

So the switch is honest and the mechanism is correct, but **speculation is not a win on this box**:
the engine-level loop at 100 % acceptance is 35.2 tok/s against plain decode's 31.9 (**1.10x**), while
real text at 67-96 % acceptance lands at 0.92-1.06x, because a rejected round costs the pass *and* a
replayed step. **The knob therefore stays opt-in** (`LING3_SPEC_DRAFTS`, off by default) with the
adaptive switch on top, per the card's rule that the default follows the measurement.

**Where the remaining half is, measured.** A two-row verification is `draft 2.85 + snapshot 0.89 +
verify 45.8 + head 4.05 = 53.6 ms`, against 62.8 ms for two plain steps: the pass is 1.37x better per
row but the round still has to beat two steps plus the rejection penalty. Inside the pass
(`LING3_MOE_TIMING`/`LING3_MLA_TIMING`): routed experts 14.4-15.5 ms, MLA 2.5 ms, the rest dense
projections, norms and the delta rule. The pass reads ~4.4 GB (2.7 GB dense + ~1.7 GB of expert
weights after bucketing) in 45.8 ms, i.e. **96 GB/s against the pair dot's own 185 GB/s** -- it is not
bandwidth-bound. The pair dot's 185 GB/s (against 316 GB/s for one row) is the lever: it does twice
the integer work per weight byte, which is exactly the case `v_dot4_i32_i8` exists for, and the repack
it needs is already there (`LING3_DOT4_DENSE` measured bit-identical, only slower for *one* row). That
is the next experiment, not a knob that is already shipped.

#### The split-K latent sum's greedy agreement at depth, measured (2026-12-06, audit follow-up)

The quality policy asks for a reordered-arithmetic change to record its logit delta and its token
agreement *alongside* golden, not in place of it. At depth 8 192, 32 generated tokens, the same
prompt and the same binary:

| arm | tokens | rate |
| --- | --- | --- |
| `LING3_MLA_SPLITK=0` | 156905 156897 156895 156895 156895 156895 156892 156892 198 743 44737 300 259 3267 2023 300 **10268** 341 3825 ... | 24.48 tok/s |
| `LING3_MLA_SPLITK=1` | 156905 156897 156895 156895 156895 156895 156892 156892 198 743 44737 300 259 3267 2023 300 **14070** 5550 341 ... | 28.00 tok/s |

The streams agree for **15 of 32** tokens and then diverge: at 8 192 positions the fp32 tile-order
difference (max abs 7.6e-08 on the latent vector, `tools/mla_decode_bench.hip`) is amplified through
42 layers of residual into a different argmax, exactly as the earlier fp16 experiments showed a
2.4e-05 drift eventually flipping tokens. That is **not** a defect in either form -- both are fp32
sums in different orders -- but it is the one place where this campaign's largest decode win changes
served tokens at long context, so it is recorded and the escape hatch is named: **`LING3_MLA_SPLITK=0`
restores bit-for-bit agreement** with the pre-change token stream for a user who needs byte identity
with earlier outputs.

Golden 4/4 (short prompts) and `tools/ppl_check.py` parity hold with it on, which is what the policy
requires of a reordering; the depth-8k divergence above is the greedy-agreement column that goes
beside them, not a replacement for them.

#### Zero-copy MLA rollback: the cache copy is gone (accepted, 2026-12-06)

The objective names "zero-copy KDA/MLA rollback" as a mechanism, and the snapshot still copied every
MLA cache's live prefix. It does not need to: the cache is **append-only** and the verification pass
appends at rows `>= live_rows`, which the next token step overwrites before anything reads them.
`SnapshotState` / `RestoreState` therefore copy the KDA conv/delta state and nothing else -- the
cache half of the rollback is now zero-copy.

Measured (`LING3_SPEC_TIMING`, mtp test): the snapshot stays at **0.86-0.87 ms**, i.e. unchanged --
that cost is the KDA state copy plus the stream synchronise that ends the snapshot, not the cache
(75 MB of dead rows were already excluded by `SnapshotState(live_rows)`). So the change removes the
copy without moving the number, and it is kept for the mechanism, not for a timing: the mtp test's
state check still reports **0 of 86** entries differing and 0 failures.

#### D4+P4 — the card's other pieces: measured, bounded, or open (2026-12-05)

The FP16 pieces of this card were settled in earlier sessions and are not re-attempted here without
a new argument: the plain cast of the decode router / `beta` / `gate` read is **+2.4 % and golden
3/4** (reverted), the FP16 KV-cache shadow is **bit-identical and neutral** (reverted), and the
prepared SoA repack dot is **-7.4 %** in decode. This session adds the numbers that were missing for
the two remaining bullets:

| remaining bullet | measured bound | decision |
| --- | --- | --- |
| fp16 `k_absorb` / `v_absorb` | the two absorb stages are **0.091 ms per MLA layer** (0.057 + 0.034, `tools/mla_decode_bench.hip`), i.e. **0.73 ms/token, 2.3 %** of a 31.1 ms step; halving their 117 MB of F32 would save at most ~1.2 % | **not attempted**: a precision change that puts the golden gate at risk for <=1.2 %, and this card's other fp16 cast already took golden to 3/4 |
| prefill multi-head register-Q FlashMLA / batched WMMA absorb | prefill MLA is **646 ms of a 3 754 ms pp2048 pass (17 %)**, MoE 1 239 ms (33 %) | open, and the largest remaining prefill item; the existing tiled forms are what make it 17 % rather than 45 % (`LING3_MLA_F16` off 839.5 vs on 901.7 tok/s, `LING3_MLA_TILED32` off 691.4 vs on 898.8, both 3/3 at pp2048) |

The three prefill MLA knobs were re-measured at pp2048 in this session's tree to confirm the shipped
defaults (interleaved A/B, median of 3, 3 381 rows): `LING3_MLA_F16` **839.47 -> 901.65 (+7.41 %)**,
`LING3_MLA_TILED32` (64-query block) **691.38 -> 898.75 (+29.99 %)**, `LING3_MLA_STAGE4` **901.62 ->
901.27 (-0.04 %, 2/3)**: the first two stay on, the third is neutral and stays on as shipped.

#### D4+P4 — decode MLA: the latent sum split over position tiles (accepted, 2026-12-05)

The profile puts depth on exactly one stage: at depth 8 192 a token costs 35.68 ms against 31.12 at
depth 0, and the whole difference is the MLA window (2.79 -> 7.33 ms). Inside it, one kernel owns
84 % of the time. `tools/mla_decode_bench.hip` (new) times the five decode MLA launches per layer on
the model's real shape (32 heads, 512 latent + 64 rope, 128 value):

| cache | absorb | scores | softmax | **latent** | value | total |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 0.057 | 0.029 | 0.007 | **0.085** | 0.034 | 0.212 ms |
| 2048 | 0.066 | 0.029 | 0.012 | **0.310** | 0.034 | 0.451 ms |
| 2420 | 0.057 | 0.029 | 0.014 | **0.365** | 0.034 | 0.499 ms |
| 8192 | 0.057 | 0.105 | 0.034 | **1.216** | 0.034 | 1.446 ms |

`LaunchMlaLatentSum` gives each head one block that walks the whole cache, so at 8 192 positions it
is 32 blocks running a serial 8 192-step chain each -- and each step reads a 576-float cache row to
do 512 multiply-adds, i.e. an arithmetic-intensity-bound loop on a twentieth of the device.

**Accepted: `LING3_MLA_SPLITK`** (default on). One block per (head, position tile) writes a partial
512-vector, a combine kernel sums the tiles; 32 heads x 16 tiles is 512 blocks at depth 8 192, and
each block's walk is 512 positions. The per-position arithmetic is untouched (one thread per latent
index, positions in increasing order), so the only difference is the order the tiles are added:

| cache | shipped | split-K | speedup | max abs | max rel |
| --- | --- | --- | --- | --- | --- |
| 512 | 0.212 | 0.165 | 1.28x | 1.0e-07 | 5.6e-04 |
| 2048 | 0.451 | 0.295 | 1.53x | 8.6e-08 | 9.1e-04 |
| 2420 | 0.499 | 0.287 | 1.74x | 8.9e-08 | 4.5e-03 |
| 8192 | 1.446 | 0.747 | **1.93x** | 7.6e-08 | 3.2e-03 |

Interleaved A/B inside one binary, median of 3, GPU exclusive:

| decode depth | A (`SPLITK=0`) | B (`SPLITK=1`) | delta | B wins |
| --- | --- | --- | --- | --- |
| 0 | 31.96 | 31.94 | -0.06 % | 0/3 |
| 512 | 31.64 | 31.77 | **+0.41 %** | 3/3 |
| 2048 | 29.80 | 30.78 | **+3.29 %** | 3/3 |
| 8192 | 24.49 | 28.09 | **+14.70 %** | 3/3 |

Gate with it on: `ctest` **12/12**, golden **4/4** token-identical, operator suite at its documented
baseline, `tools/ppl_check.py` mean NLL **3.10962 against 3.10962** (delta +0.00000, 24 positions).
The narrow verification pass runs the same form (both sides of the state comparison must use one
kernel), so the speculative state check still reports **0 of 86** entries differing.

#### Prefill GEMM: the expert bucket distribution, and the shipped tile choices re-measured (2026-12-05)

The card's remaining prefill question was whether a *bucket-adaptive* routed-expert tile beats the
shipped schedule. The distribution comes first (`LING3_EXPERT_HIST=1`, one 1 024-row chunk of the
3 381-row fixture, per layer):

| statistic | value (141-264 occupied buckets a layer) |
| --- | --- |
| pairs per layer | 8 192 (4 096 rows x top-2) |
| occupied experts | 141-264 of 512 |
| mean bucket size | 31-58 pairs (62-116 rows) |
| buckets of 1-16 pairs | 71-182 |
| buckets of 17-32 pairs | 2-35 |
| buckets above 32 pairs | 44-76 |
| 16-row tiles / 32-row tiles the schedule would need | 594-681 / 342-445 |

So the buckets are **bimodal**: a long tail of small ones (half of them under 32 rows) and a body of
large ones. The large ones already get the 128-row dense tile; the small ones are one tile each, so
the only way a narrower tile could help is by cutting the *weight* read of a small bucket -- and it
cannot, because one tile is already the minimum. That is why the 32- and 64-row bucket tiles measured
**-12.1 %** and **-5 %** in P3 (already recorded above), and why no new tile is shipped here. The
distribution is what makes writing the narrower tile once second-guessable; measuring it twice is not.

The two bucket-schedule choices that are toggles were re-measured at pp2048 (chunk 1 024, 3 381
rows, interleaved A/B, median of 3, one binary):

| lever | off | on | delta | wins |
| --- | --- | --- | --- | --- |
| `LING3_WMMA_MOE` (WMMA int8 bucket GEMM vs the prepared dot) | 128.23 | **899.57** | **+601 %** | 3/3 |
| `LING3_EXPERT_DOT2` (vectorised grouped pair dots) | 898.27 | **899.72** | +0.16 % | 2/3 |

The first is the single largest prefill lever on this box and its default (on) is confirmed; the
second is neutral-to-slightly-positive and stays on.

Campaign-level matrix on the tree that carries `LING3_MLA_SPLITK` (`matrix.sh splitk quick`, GPU
exclusive, medians of 2): pp512 **864.4**, pp2048 **903.2**, pp4096 **913.3**, pp8192 **903.7**;
decode depth 0/512/2048/8192 **31.99 / 31.74 / 30.80 / 27.94**; TG128 **31.92**, TG256 **31.86**;
MTP loop 0.23 s for 8 tokens with 4/4 accepted. pp2048 is past the card's 901 target on this tree,
and the dense side is where the campaign left it (128/256-row tiles, one quantisation per norm).

### Measurement base: active bytes per token, and the stage profile beside them (2026-12-01, GPU exclusive)

The analysis' numbers were checked against what the engine actually reads. `LING3_BYTES=1` makes
`ling3_air_config_test` sum the mapped `Tensor::bytes` of the tensors each family's launch sites
consume (routed experts at `n_expert_used / n_expert`), and print them per scope; `LING3_BYTES_DEPTH`
adds the cached-state half of the traffic from the engine's own buffer sizes. `tools/bytes_per_token.py`
joins those counts with a `LING3_PROFILE=1` stage log and with `LING3_MOE_TIMING=1`'s per-chunk routed
stage, prints bytes/ms/GB/s per family, and marks each of the analysis' claims confirmed, contradicted
or unmeasured. `tools/campaign2/profile_stages.sh` takes the inputs; `tools/bytes_per_token_test.py`
covers the parsers and the claim arithmetic on the CPU.

One decode token reads **4.915 GB** of weights (trunk; the MTP block's 75 MB is printed separately and
is only read with speculation) plus 440 MB of delta-rule state traffic and the MLA cache at that depth.
Decode numbers are one 16-step run at depth 0 on `95fdefb` + this commit; the depth 512/2048/8192
steps of the same profile read 34.27 / 35.34 / 39.67 ms/token with the MLA attention stage growing
18.55 -> 24.13 ms and every KDA window flat, i.e. the cache is the only depth-dependent term:

| stage | MB/token | ms/token | GB/s | of 237 GB/s |
| --- | --- | --- | --- | --- |
| kda proj | 1 169.8 | 5.57 | **210.0** | 89 % |
| conv/gate | 798.8 | 5.56 | 143.7 | 61 % |
| delta (state x6 passes) | 440.4 | 2.28 | 193.2 | 82 % |
| norm/out | 390.0 | 2.44 | 159.8 | 67 % |
| **ffn/moe** | 1 727.0 | **15.36** | **112.4** | 47 % |
| — of which routed experts | 1 516.2 | — | **98.8** | 42 % |
| mla attention | 325.7 | 2.70 | 120.6 | 51 % |
| other (norms, embedding) | 0.9 | 0.47 | 1.8 | launch-bound |
| head (outside the layer windows) | 427.6 | unprofiled | — | — |
| **layer total** | 4 412.1 | 34.39 | 128.3 | 54 % |

What that changes about the plan:

- **The routed expert stage is confirmed as the single biggest lever**: 15.36 ms of a 34.39 ms step at
  98.8 GB/s, 42 % of the roofline. At the KDA projection's 210 GB/s it would cost 7.2 ms.
- **The KDA projections have no bandwidth headroom**: 210 GB/s is 89 % of the measured peak, so the
  card's "cut the 5.60 ms" can only come from reading fewer bytes, not from a faster kernel. Recorded
  before spending a branch on it.
- **conv/gate (143.7 GB/s) and norm/out (159.8 GB/s) are the two KDA stages with headroom**, not the
  projections: 2.0-1.6x to the roofline.
- **The prefill routed stage is faster than the analysis claimed**: the same byte model gives
  4 chunks x 74.6 GB over 1 229.8 ms of `LING3_MOE_TIMING` = **242.8 GB/s**, above the 190-218 GB/s the
  analysis attributed to it (and 2.5 % above the box's 237 GB/s read probe, i.e. at the aperture's
  limit). The decode number is therefore 2.5x behind the same kernel class, not 1.8x.
- **The 4.753 GB/token figure is low**: the engine reads 4.915 GB (the difference is mostly the 117 MB
  of F32 absorb matrices, which the analysis' model leaves out). Recorded as a correction.
- The routed-expert bytes agree with the GGUF tensor table to 2.2 % (runner 1.166 GB against 1.193 GB),
  which is the row-padding the loader's `Tensor::bytes` carries and the table does not; the report
  prints the delta so a future drift shows up instead of being assumed away.

#### Deployed: the campaign-2 module, matrix on the deployed build (2026-12-02)

`master` at `d298522`, module sha256 **`ba47f0cb365f…02cdc7`** (install digest
`f5ceca6a148568b3720582d598cb0d91de59281dab62a484640bdcd53474866e`), installed into
`~/Inference/ling-3-2-air/runtime/ext` after backing the previous module up to
`ext.bak-20261202-065836` (that one was campaign 1's `67ce463b…`, install digest `20b616ff71f6`).

Live checks, in `tools/campaign2/livepod.sh` (the gufo-runtime container with `runtime/` as `/gufo`
and `runtime/ext` as `$GUFO_EXTENSIONS_DIR`):

| check | result |
| --- | --- |
| `/ready` | **200 after 2 s** |
| greedy completion, "The capital of France is" | **"The capital of France is **Paris**."** |
| `tools/check_http_restore.py` | **3/3 OK** — repeated completion 56 bytes, edited continuation matches the cold reference, SSE cancelled on disconnect, both slots on one engine and both concurrent outputs matching their cold references |

Matrix on the deployed build (`matrix.sh deployed quick`, medians of 2, harness and module from the
same tree), against the campaign-2 baseline measured on `4f9a889`:

| arm | campaign-2 baseline | deployed | change |
| --- | --- | --- | --- |
| pp512 | 874.2 | 867.1 | -0.8 % (place-between-run/arm variance) |
| pp2048 | 910.2 | **913.3** | +0.3 % |
| pp4096 | 919.8 | **921.2** | +0.1 % |
| pp8192 | 909.2 | **911.3** | +0.2 % |
| decode depth 0 | 28.38 | **28.86** | **+1.7 %** |
| decode depth 512 | 28.02 | **28.57** | **+2.0 %** |
| decode depth 2048 | 26.14 | **27.19** | **+4.0 %** |
| decode depth 8192 | 21.40 | **22.93** | **+7.1 %** |
| TG128 / TG256 | 28.36 / 28.31 | **28.80 / 28.75** | +1.6 % |
| MTP loop, 32 tokens | 2.85 s (11.2 tok/s) | **2.35 s (13.6 tok/s)** | **-17.5 %** |

Against the campaign-2 *opening* baseline (26.71 / 26.30 / 24.77 at depth 0/512/2048, pp2048 842.93)
the deployed build is now **+8.1 / +8.6 / +9.8 %** decode and **+8.3 %** prefill. Depth 32768 is the one
matrix row not re-measured on this build: it costs ~60 min per run, and the change since the recorded
9.41 is the MLA scores kernel, whose gain at that depth should be larger than at 8192 rather than
smaller -- to be measured with `matrix.sh deployed full` in a long window, and recorded then.

#### Campaign-level matrix baseline (2026-12-01, GPU exclusive)

`tools/campaign2/matrix.sh <label> [quick|full|deep]` runs the gate list's campaign-level arms in one
command: prefill at 512/2048/4096/8192 rows, TG128 and TG256, decode at depths 0/512/2048/8192 and --
with `full`/`deep` -- 32768, and the MTP pair. Measured on `4f9a889` (`ling3_air_forward_test` sha256
`11c2c21afab8…b4234`; the module installed in `runtime/ext` at that moment was campaign 1's
`67ce463b0ace…70aa`, install digest `20b616ff71f6`, which is a **different** build -- the numbers below
are the dev tree's, and task-deploy replaces the module and re-records the matrix against it), medians
of 2 runs, decode 16 steps:

| arm | tok/s |
| --- | --- |
| pp512 (424 rows, chunk 1024) | **874.2** |
| pp2048 (3 381 rows, chunk 1024) | **910.2** |
| pp4096 (8 192 rows, chunk 1024) | **919.8** |
| pp8192 (17 008 rows, chunk 1024) | **909.2** |
| decode depth 0 | **28.38** |
| decode depth 512 | **28.02** |
| decode depth 2048 | **26.14** |
| decode depth 8192 (context 10 240) | **21.40** |
| decode depth 32768 (context 34 816) | **9.41** (9.40 / 9.42, `matrix.sh base deep`, ~60 min per run) |
| TG128 / TG256 | **28.36 / 28.31** |
| MTP speculative loop (32 tokens) | 16/16 drafts accepted, **2.85 s = 11.2 tok/s**, 0 failures |

Two notes on the matrix itself: the prefill fixtures are cut from the pinned pp2048 file at ~4 bytes
per token, and the row count the engine reports is what the rate is divided by (pp512 evaluates 424
rows because the cut text tokenises to 425); and depth 32768 is `full`-only because the harness fills
a depth one decode step per token -- that arm is ~22 min per run at 40 ms/token, so it is a deliberate
45-minute measurement rather than something every arm pays.

#### Campaign-level matrix on the 2026-12-03 build (GPU exclusive, medians of 2)

`tools/campaign2/matrix.sh session3 quick` on `c22c1e6` (the tree with the warp-0 router
bookkeeping, the four-row F32 router dot and the hoisted Q5_K `down` dot), same fixtures and the
same wrapper as the baselines above:

| arm | campaign-2 baseline (`4f9a889`) | **2026-12-03 (`c22c1e6`)** | change |
| --- | --- | --- | --- |
| pp512 (424 rows) | 874.2 | **888.9** | +1.7 % |
| pp2048 (3 381 rows) | 910.2 | **913.2** | +0.3 % |
| pp4096 | 919.8 | **923.6** | +0.4 % |
| pp8192 | 909.2 | **914.0** | +0.5 % |
| decode depth 0 | 28.38 | **31.98** | **+12.7 %** |
| decode depth 512 | 28.02 | **31.59** | **+12.7 %** |
| decode depth 2048 | 26.14 | **29.73** | **+13.7 %** |
| decode depth 8192 (context 10 240) | 21.40 | **24.46** | **+14.3 %** |
| TG128 / TG256 | 28.36 / 28.31 | **31.91 / 31.84** | +12.5 / +12.5 % |
| MTP loop, 32 tokens | 2.85 s (11.2 tok/s) | **2.14 s (15.0 tok/s)**, 16/16 accepted | -25 % |

Depth 32768 is still owed on this build (`matrix.sh session3 deep`, ~60 min a run); the last
recorded number is 9.41 on the campaign-2 baseline, and every change since is depth-flat or
depth-improving, so it is expected above that rather than below. The MTP loop is exact but still
2.1 s against a plain decode's 1.0 s for the same 32 tokens, so speculation stays opt-in.

#### The routed-expert stage's kernel map, and two levers that lost (2026-12-01)

A decode kernel trace (`rocprofv3`, 8 steps, same tree) counts the launches one token takes, which
is what the stage's 15.36 ms is made of -- the durations are profiler-inflated and do not reconcile
with `LING3_PROFILE` (51.4 against 34.39 ms/token, and the load-time `RepackQ8_0SoaKernel` lands in
the first steps), so only the counts are used here:

| kernel | launches/token | what it is |
| --- | --- | --- |
| `GemvPreparedKernel` | 358 | the dense/KDA prepared dots |
| `Conv1dStepKernel` | 105 | 3 per KDA block |
| `RmsNormQuant32Kernel` | 84 | one norm+quantise per projection group |
| `GemvExpertsQ4KPreWideKernel` | 69 | routed gate/up, one warp per (slot, row) |
| `RouterKernel` | 40 |
| `DeltaRuleStepWideKernel` | 35 |
| `GemvExpertsQ4KPreSlotWideKernel` | 27 | routed `down` where it is Q4_K |
| `GemvExpertsQ6KPreWideKernel` | 19 | routed `down`, Q6_K |

Three levers aimed at the routed stage's 98.8 GB/s were built, measured and **rejected** -- the last
row is the one that says why all three were aimed at the wrong kernel:

| lever | what it did | decode A/B (depth 0/512/2048) | verdict |
| --- | --- | --- | --- |
| compacted routed-expert grid (`LING3_MOE_ACTIVE`) | the grouped GEMV launched `min(experts, pairs)` blocks over a device-built list of selected experts instead of one block per table expert (512 -> 8 at top-8) | +0.35 / -0.25 / +0.27 %, +1.27 % at depth 8192 (2/3 wins) | **neutral, reverted.** Decode does not use the grouped GEMV at all (`LaunchMoeGather`, one warp per (slot, row) over the 8 selected slots), and on the grouped path the empty blocks cost nothing measurable -- a block that exits at its first instruction is not the stage's cost |
| rows per warp in the prepared Q4_K expert dot (`LING3_EXPERT_ROWS`) | 2 and 4 output rows per warp sharing the activation item's two 128-bit loads, its scale and its integer sum -- QFN's own `rows_per_wave` map, in our kernel | 2 rows: **-0.67 / -0.14 / -1.40 %** (0/3, 1/3, 0/3 wins); 4 rows: **-0.95 / -0.54 / -0.57 %** (0/3, 1/3, 1/3) | **lost, reverted** (kernel and knob). The dot is not latency-bound on the weight stream, so a second independent stream per lane does not pay for the extra accumulator set and the doubled inner loop |

| four integer products per instruction in the prepared Q4_K expert dot (`LING3_EXPERT_DOT4`) | `v_dot4_i32_i8` on the same two words the element loop reads, replacing 32 `code * a` products per item -- QFN's `ggml_hip_dp4a`, which this repo already had as `VDot4I32I8` | -0.46 / +0.29 / +0.04 %, -0.37 % at depth 8192 (1/3, 2/3, 2/3, 1/3) | **neutral, reverted**; bit-identical (0 of 157 184 logits differ, tokens identical), so the arithmetic is safe and the instruction count was simply not the limit |

#### Router select: the eight group scans on eight threads (accepted, 2026-12-01)

The profile above says the router select costs 2.25 ms/token on ~40 KB, so this is pure bookkeeping.
Three changes, one lever, `LING3_ROUTER_GROUPS` (default on, `=0` restores the serial form):

| change | effect on the select window |
| --- | --- |
| the eight group top-2 scans move from thread 0 to eight threads, one group each (the scan inside a group stays sequential and in the reference's order) | 2.25 -> **1.76 ms/token** |
| the bookkeeping arrays move to shared memory, since the eight threads have to publish into them | required by the above |
| the current k-th best is kept in a register instead of re-reading `best_scores[top_k - 1]` (a dynamic index into a local array) on every rejected expert | part of the same 0.49 ms |

Measured, same binary, interleaved, median of 3, wins per arm:

| context / depth | A (serial) | B (groups) | delta | wins |
| --- | --- | --- | --- | --- |
| 4096, depth 0 | 28.45 | **28.90** | **+1.58 %** | 3/3 |
| 4096, depth 512 | 27.99 | **28.55** | **+2.00 %** | 3/3 |
| 4096, depth 2048 | 26.25 | **26.59** | **+1.30 %** | 3/3 |
| 12 288, depth 0 | 28.47 | **28.84** | **+1.30 %** | 3/3 |
| 12 288, depth 512 | 28.16 | **28.38** | **+0.78 %** | 3/3 |
| 12 288, depth 2048 | 26.32 | **26.48** | **+0.61 %** | 2/3 |
| 12 288, depth 8192 | 21.59 | **21.67** | +0.37 % (inside noise) | 2/3 |

Gate with the knob on: golden **4/4** token-identical, `ctest -R '^ling3_air'` **12/12**, operator
suite the documented six/8 baseline failures with unchanged values, and the change is **exact** --
0 of 157 184 logits differ and the token stream is identical to the serial form, because every
comparison is the one it replaces in the same order.

**Rejected in the same pass:** moving the arrays to shared memory *without* parallelising the scans
(`LING3_ROUTER_SMEM`, now removed) measured **2.42 ms** on the select window, worse than the 2.25 ms
locals form, and **-0.84 / -0.57 / -0.57 %** end to end (0/3, 1/3, 1/3 wins). Shared memory alone pays
for itself only once eight threads write it.

#### Router select: the whole bookkeeping on warp 0 instead of thread 0 (accepted, 2026-12-02)

The eight group scans took the select window from 2.25 to 1.79 ms/token. What was left in that
1.79 ms was still one thread: eight group top-2s, then eight top-`k` passes over 512 scores, each
re-testing `chosen[]` and `group_kept[]` per expert. `kWarp` (`RouterKernel`'s fourth template
argument, `RouterBookkeepingWarp`) hands the same work to warp 0:

- the eight group scores, one group per lane, through the same unchanged `RouterGroupScore` ordered
  scan;
- the `top_k` passes as warp-wide maxima: every lane scans the strided experts with the serial
  form's own `chosen`/`group_kept` test, and the butterfly folds with `RouterPrefers`, so each pass
  yields exactly the entry the ordered insert would have put at that slot (score descending, lower
  expert index on ties);
- the weight sum and the `1/sum` scaling still on lane 0, in slot order -- float addition is not
  associative, so the summation order is what keeps the weights bit-identical.

Stage window (`LING3_PROFILE=1`, depth 1 024, two reps per arm, warm):

| window (ms/token) | serial | groups | **warp** |
| --- | --- | --- | --- |
| router select | 2.25 | 1.79 | **0.96** |
| routed gather | 8.63 | 8.63 | 8.55 |
| shared/dense | 2.41 | 2.41 | 2.40 |
| ffn/moe | 15.27 | 14.83 | **13.91** |
| step total | -- | 34.15 | **33.22** |
| tok/s | -- | 26.82 | **27.48** |

Interleaved A/B, same binary, 3 reps, the eight group scans against warp:

| decode depth | groups | **warp** | delta | wins |
| --- | --- | --- | --- | --- |
| 0 | 29.75 tok/s | **30.49** | **+2.49 %** | 3/3 |
| 512 | 29.50 | **30.21** | **+2.41 %** | 3/3 |
| 2 048 | 27.93 | **28.57** | **+2.29 %** | 3/3 |
| 8 192 | 23.25 | **23.70** | **+1.94 %** | 3/3 |

pp2048 prefill takes the batched kernel, which this change does not touch: **907.4** against 907.1
tok/s, delta -0.03 %, 1/2 -- noise, recorded to close the per-change gate.

The change is **exact**: 0 of 157 184 logits differ, tokens identical, golden 4/4 token-identical.
Gate with it on: `ctest -R '^ling3_air'` **12/12**, golden **4/4**, operator suite at its documented
six-failure baseline with unchanged values (`delta rule out` 0.0591426, `delta rule state` 0.808262,
`router expert ids` 1, `router weight` 0.0160517, `moe gather` 0.0722595, `gemm Q8_0` 0.025359).

Default **on**. `LING3_ROUTER_WARP=0` restores the eight group scans, and `LING3_ROUTER_GROUPS=0` on
top of that the serial form.

#### The router's own F32 dot: four rows a warp (accepted, 2026-12-03)

The two levers above left one fat piece in the MoE window, the one the stage map named next: the
router's own gate dot. It is 512 rows x 2 560 F32 a layer -- 5.2 MB, 210 MB a token -- and it
measured 1.98-2.01 ms, i.e. **~105 GB/s** against the 237 GB/s probe. `GemvKernel<kF32>` hands a row
to a warp, so 512 rows are 64 blocks of eight warps (1.6 blocks a CU) and every lane walks an
80-deep chain of *dependent* scalar loads: one load, one multiply-add, the same dependency for the
whole row. That is the defect the KDA `beta` dot has, at 40x the bytes.

`LING3_GEMV_F32ROWS` puts ROWS rows on one warp (`GemvF32RowWarpKernel<ROWS, 8>`). Each lane keeps
accumulating elements `lane, lane+32, lane+64, ...` in that order and the reduction is still
`WarpSum`, so a row's rounding is `DotRow<kF32>`'s exactly; what changes is that a warp now holds
ROWS independent chains and eight lines of each operand in flight.

Stage window (`LING3_PROFILE=1`, depth 1 024, two reps an arm; the rest of the window is flat, so
only the dot moves):

| rows a warp | 0 (warp a row) | 2 | **4** | 8 |
| --- | --- | --- | --- | --- |
| norm + router dot, ms/token | 1.98-2.00 | 1.65 | **1.42** | 1.69 |
| achieved GB/s | 105 | 127 | **148** | 124 |

Interleaved A/B, same binary, median of 3:

| decode depth | A (a row a warp) | B (2 rows) | delta | wins |
| --- | --- | --- | --- | --- |
| 0 | 30.19 | **30.64** | **+1.49 %** | 3/3 |
| 512 | 29.88 | **30.35** | **+1.57 %** | 3/3 |
| 2 048 | 28.29 | **28.72** | **+1.52 %** | 3/3 |
| 8 192 | 23.48 | **23.77** | **+1.24 %** | 3/3 |

| decode depth | A (4 rows) | B (8 rows) | delta | wins |
| --- | --- | --- | --- | --- |
| 0 | 30.36 | 30.01 | -1.17 % | 0/2 |
| 512 | 30.09 | 29.73 | -1.23 % | 0/2 |
| 2 048 | 28.45 | 28.13 | -1.11 % | 0/2 |

and four rows against the shipped single-row form is the kept measurement (the absolute rates move
between passes -- this box drifts ~1.5 % over an hour -- which is why every table here is its own
interleaved A/B and only the paired delta is read):

| decode depth | 0 | 512 | 2 048 | 8 192 |
| --- | --- | --- | --- | --- |
| one row a warp, tok/s | 30.23 | 29.90 | 28.30 | 23.48 |
| **four rows a warp, tok/s** | **30.82** | **30.53** | **28.83** | **23.84** |
| delta | **+1.95 %** | **+2.11 %** | **+1.87 %** | **+1.53 %** |
| wins | 3/3 | 3/3 | 3/3 | 3/3 |

Eight rows loses to four by ~1.2 % at every depth, i.e. the scoreboard stops paying once a warp
carries more rows than the 1.6 blocks a CU it already had can overlap.

The change is **exact**: 0 of 157 184 logits differ and the token stream is identical to the
single-row form. pp2048 prefill does not launch this dot (the batched router and the MLA absorb
kernels are different kernels): 913.50 against 912.40 tok/s, -0.12 %, 0/2 -- noise, recorded.
Gate with four rows on: `ctest -R '^ling3_air'` **12/12** (three vision tests skipped), golden
**4/4** token-identical, operator suite at its documented six-failure baseline with unchanged
values (`delta rule out` 0.0591426, `delta rule state` 0.808262, `router expert ids` 1,
`router weight` 0.0160517, `moe gather` 0.0722595, `gemm Q8_0` 0.025359).

Default **four rows**; `LING3_GEMV_F32ROWS=0` restores the warp-a-row form, `=2`/`=8` the other
measured widths. Kernel resources (`tools/campaign2/kmd.py` on the built binary):
`GemvF32RowWarpKernel<4,8>` **31 VGPR, 18 SGPR, 0 B scratch, 0 B LDS** against the warp-a-row
`GemvKernel<kF32>`'s 10 VGPR -- the eight in-flight operand lines cost 21 registers and no spill,
which is the occupancy argument for four rows (eight rows: 30 VGPR, so it is not a spill that
rejects it, it is the scoreboard).

**Rejected in the same pass:** a block-per-row float4 dot (`GemvF32RowBlockKernel`, 128 or 256
threads on the row, four accumulators a thread, warp-tree reduction then a fixed block tree). It is
the fastest form measured -- the same window falls to **1.34 ms** (128 threads) and **1.16 ms** (256),
157 and 181 GB/s -- and it **cannot ship**: its row is reduced by a block tree instead of the warp
tree, so the router's scores all move. 157 184 of 157 184 logits differ, worst abs **3.786** (128
threads) / **3.734** (256), and the token stream diverges at the second token of a four-token probe
(6 137 -> 12 241). Removed, with the numbers kept here rather than a knob left in the tree that can
silently break golden.

#### The routed Q5_K `down` dot: the 256-term loop's own hoists (accepted, 2026-12-03)

With the router's select and dot fixed, the routed gather was 8.55-8.63 ms/token at 176 GB/s, and
a kernel trace (6 steps, `rocprofv3 --kernel-trace`) split it by kernel. Two things stood out: the
gate/up dots (`GemvExpertsQ4KPreWideKernel`, 69 launches) cost 3.12 ms and the Q4_K `down`
(`GemvExpertsQ4KPreSlotWideKernel`, 27 launches) 1.27 -- and then, in a different league:

| kernel | launches/token | ms/token |
| --- | --- | --- |
| `GemvExpertsQ5KPreRintKernel` (the two layers whose routed `down` is Q5_K) | 2 | **2.19** |
| `GemvExpertsQ6KPreWideKernel<true>` (Q6_K `down`) | 11 | 0.67 |
| the rest of the window's dots | — | 0.66-3.12 |

2.19 ms -- 23 % of the routed window, 6.5 % of the step -- for 2 of ~44 `down` launches.
`DotRowQ5KPreRint` is the one expert dot still shaped block-per-lane (the 768-value row is three
256-value blocks, so 3 of 32 lanes work) and it calls `Q5Value` on every one of the 256 elements,
which re-derives the sub-block's 6-bit scale and minimum (`Q4ScaleMin`), the nibble and high-bit
selection and two half-to-float conversions **per element**.

`LING3_Q5K_GROUPS` selects `DotRowQ5KPreSub`: the same 256-term loop cut into the eight 32-value
sub-blocks the scales are constant over, with `sc`, `mn`, `d`, `dmin`, the `qs` nibble and the `qh`
bit hoisted. The element still accumulates the identical
`(d*sc*quant - dmin*mn) * (float(act) * scale)` term into the same `inner`, in the same order, so it
is exact rather than approximately equal:

| measurement | off | **on** |
| --- | --- | --- |
| the Q5_K dot's own time (trace, 6 steps) | 2.189 ms/token | **0.664 ms/token** (3.3x) |
| the same trace's total kernel time | 59.37 ms/step | **57.77 ms/step** |
| logits, 4-token probe | — | **0 of 157 184 differ**, tokens identical |
| routed gather window (`LING3_PROFILE`) | 8.55-8.63 ms | **7.58 ms** (200 GB/s) |

Interleaved A/B, same binary, median of 3 (`--context 16384`):

| decode depth | off | **on** | delta | wins |
| --- | --- | --- | --- | --- |
| 0 | 30.36 | **31.89** | **+5.04 %** | 3/3 |
| 512 | 30.09 | **31.61** | **+5.05 %** | 3/3 |
| 2 048 | 28.43 | **29.77** | **+4.71 %** | 3/3 |
| 8 192 | 23.59 | **24.47** | **+3.73 %** | 3/3 |

pp2048 prefill is flat -- 913.88 against 914.88, +0.11 %, 1/2, noise -- because the chunked pass
takes the tiled WMMA path for every bucket. Gate: `ctest -R '^ling3_air'` **12/12** (three vision
tests skipped), golden **4/4** token-identical, operator suite at its documented six-failure baseline
with unchanged values.

Default **on**; `LING3_Q5K_GROUPS=0` restores the block-per-lane loop. The grouped kernel reads
**159 VGPR, 0 B scratch, 0 B LDS** (`kmd.py`): the sub-block hoists are the reason it fits -- the
block-per-lane form re-derived them per element -- and the launch bounds keep two 256-thread
blocks a CU with no spill, so the 3.3x is arithmetic, not occupancy. **The routed stage is now at
200 GB/s** (1 516 MB over 7.58 ms), i.e. inside the 190-218 GB/s band the analysis attributed to the
prefill class, up from 176. What is left in the window is the shared expert and dense FFN:
**2.42 ms/token for 351 MB = 146 GB/s**.

#### The shared expert's epilogues, folded into its dots (accepted, 2026-12-03)

With the routed stage at 200 GB/s, the shared expert and dense FFN were the window's worst rate:
**2.42 ms/token for 351 MB = 146 GB/s**, while the individual dots inside it are fine. The
kernel trace says where it went: the gate and up dots (768 rows x 2 560) run 0.0108 ms each
(**193 GB/s**) and the down dot (2 560 x 768) the same, so the dots account for ~1.3 ms and the
**three elementwise launches that follow them** -- `SiluMulIntoKernel` over 768, the 768-value
activation quantisation, `AxpyKernel` over 2 560 -- for ~1.1 ms, i.e. 120 launches a token at
~7 us each doing almost no arithmetic.

`LING3_SHEXP_FUSE` (default on) folds two of the three into the dot's write
(`GemvPreparedQ8EpiKernel`: `epi` 2 writes `silu(aux[row]) * sum` for the up dot, `epi` 1 writes
`aux[row] + sum` for the down dot), so four launches a layer become two. Both epilogues are the
folded kernels' own expressions (`v / (1.0f + expf(-v)) * sum` and `x + sum`), which is why the
result is bit-identical rather than close:

| measurement | off | **on** |
| --- | --- | --- |
| shared/dense window | 2.42 ms/token | **2.29 ms/token** |
| logits, 4-token probe | -- | **0 of 157 184 differ**, tokens identical |

Interleaved A/B, same binary, median of 3 (`--context 16384`):

| decode depth | off | **on** | delta | wins |
| --- | --- | --- | --- | --- |
| 0 | 31.89 | **32.02** | **+0.41 %** | 3/3 |
| 512 | 31.60 | **31.73** | **+0.41 %** | 3/3 |
| 2 048 | 29.76 | **29.85** | **+0.30 %** | 3/3 |
| 8 192 | 24.46 | **24.54** | **+0.33 %** | 3/3 |

Gate: `ctest -R '^ling3_air'` **12/12**, golden **4/4** token-identical, operator suite at its
documented 8-failure baseline with unchanged values. `LING3_SHEXP_FUSE=0` restores the separate
launches.

**The head is not a lever**: the prepared Q6_K block-per-lane dot is only 10 of 32 lanes busy,
which looks like the Q5_K defect, but `tools/bytes_per_token.py` gives the head **427.6 MB** a
token against the trace's **1.845 ms** -- **232 GB/s, 98 % of the box's probe**. Not pursued.

#### The KDA window's last fat is launch latency, not bytes (2026-12-03)

`LING3_PROFILE=1` now splits the KDA output window (new mark 12 between the `o_norm` epilogue and
the output projection). Depth 0, 16 steps, medians of two passes:

| KDA part | ms/token | bytes/token | achieved |
| --- | --- | --- | --- |
| q/k/v projections | 5.57 | 1 170 MB | **210 GB/s (89 % of probe)** |
| conv+silu (fused) | 0.33 | ~7 MB | launch-bound |
| `f_a` + gate fit | 1.99 | 390 MB | **~218 GB/s** |
| `beta` (serial under the profile; on the aux stream it is hidden) | 0.74 | 11 MB | latency chain |
| two L2 norms + `g_a` | 2.06 | 390 MB | **190 GB/s** |
| `o_norm` + gate multiply + quantise | 0.25 | 16 KB | **launch latency (~7 us x 35)** |
| output projection (`kda_out`, 2 560 x 4 096) | 2.29 | 385 MB | 218 GB/s in the trace; the window carries ~0.5 ms of dependency stall after the 16 KB norm |
| delta rule | 2.28 | 440 MB | 193 GB/s |

The kernel-level trace settles the output projection: its 44 launches a step at 320 blocks run
**0.0511 ms** each, exactly the 512-block `q/k/v` dots' 0.0510 ms for the same 11.14 MB a layer, so
the dot is at 218 GB/s and the window's extra ~0.5 ms is the 35 times it waits for a 16 KB norm
kernel to land. In other words **the "5.60 + 5.44 ms" the analysis asked to cut is already at the
roofline**: the projections read 1 170 + 390 + 390 MB and nothing in the arithmetic can be
reordered to read less without changing the golden tokens, which the campaign's rules do not
allow. The only measured slack is ~0.75 ms of launch/dependency latency around the `o_norm`
pair, and the HIP-graph lever that would remove it was measured at <=0.2 % (section 9).

#### D5's shared-weight dot, measured before the refactor (2026-12-03)

The card's first piece is the shared-weight GEMV: two rows against one weight read. It exists now
as `LaunchGemvPreparedPair` (Q8_0, the trunk's dense type) and `tools/pair_gemv_bench.hip`
measures it on the model's real shapes against two single-row launches, with the L2 flushed before
every timed launch (the matrices are 2-16 MB, so without a flush the bench measures L2).

| shape | two single launches | one pair launch | ratio | exact |
| --- | --- | --- | --- | --- |
| kda q/k/v/f_a/g_a, 4096 x 2 560 | 0.0704 ms (316 GB/s) | 0.0601 ms (185 GB/s) | **1.17x** | 0 mismatches |
| kda out, 2 560 x 4 096 | 0.0704 ms (316 GB/s) | 0.0594 ms (188 GB/s) | **1.19x** | 0 mismatches |
| shexp gate/up, 768 x 2 560 | 0.0189 ms (221 GB/s) | 0.0164 ms (127 GB/s) | **1.15x** | 0 mismatches |
| shexp down, 2 560 x 768 | 0.0191 ms (219 GB/s) | 0.0176 ms (119 GB/s) | **1.09x** | 0 mismatches |
| mla kv_a, 576 x 2 560 | 0.0161 ms (195 GB/s) | 0.0141 ms (111 GB/s) | **1.14x** | 0 mismatches |
| dense ffn gate/up, 6 144 x 2 560 | 0.1030 ms (325 GB/s) | 0.0865 ms (193 GB/s) | **1.19x** | 0 mismatches |
| dense ffn down, 2 560 x 6 144 | 0.1060 ms (315 GB/s) | 0.0876 ms (191 GB/s) | **1.21x** | 0 mismatches |

The pair is **bit-identical to two single-row launches on every shape** (the same lane map, the same
per-block integer sum, the same `d * scale * total` fold, the same shuffle tree), so the arithmetic
is not the question. The first form measured 1.1-1.2x, not the 2x a pure bandwidth bound would
give: the prepared Q8_0 dot issues 32 byte loads for the codes, 32 per row for the activations and
32 integer multiply-adds per 34-byte block, so sharing the weight read doubles the remaining work
and landed the pair at 185-193 GB/s where one row alone sustains 316 GB/s at these clocks.

Loading each row's 32 activations as two 128-bit words instead of 32 byte loads took the pair to
**1.24-1.30x** at 199-204 GB/s with the same bit equality. **Two further forms lost:** assembling the
34-byte stride's codes into aligned words (nine loads plus a shift-and-or per word, then
`v_dot4_i32_i8`) measured *slower* (1.14-1.26x), because the byte loads are L1-resident and the
divergent shift costs more than it saves; and reading only the codes through the SoA repack is the
`LING3_DOT4_DENSE` path measured below.

**What that does to the verify pass** (depth 0, per-row stage times from the current trace and
window map): a pair of rows costs `2 x 29.7 = 59.4 ms` sequentially today, and pairing the three
weight-bound stages -- dense Q8_0 dots 13.6 ms, routed gather 7.58, F32 router dot 1.41 --
turns that into `2 x 7.11 + 22.6 / 1.18 + head = 36.7 ms`, i.e. a round of
`draft 2.9 + snapshot 0.9 + verify 36.7 + head 3.7 = 44 ms` for two tokens against 62.4 ms of two
plain steps: **~1.4x, which pays**. So the M=2 refactor is justified, but only with all three
stages paired; pairing the dense dots alone would land at ~1.05x and the experts alone at ~1.15x.

**Re-measured and rejected in the same pass:** `LING3_DOT4_DENSE=1`, the SoA repack with the four-
integer-product dot. On the 2026-11-30 tree it was judged "the prepared dot is already at ~300 GB/s"
from a prefill measurement; in decode it is **-7.4 %** at depths 0 and 512 (0/3 wins each), with
the window showing why: `kda_out`'s output window doubles (2.54 -> 4.87 ms) while the q/k/v
projections gain 2.3 % (5.58 -> 5.45). The 34-byte layout's misaligned codes are not the decode
bottleneck, and the repacked form loses on the 4 096-wide row. Stays off.

#### D5: the verification pass through the chunked path with the pair dots (accepted, 2026-12-04)

The chunked verification pass was 97 ms for two rows because every dense projection went through the
128-row WMMA tile: 379 launches a pass at 0.175 ms each, 66 of the pass's 94 ms, staging a full B
fragment for two rows. `LING3_VERIFY_PAIR` (default on, `=0` restores the tile) routes batches of up
to eight rows through the prepared dot instead -- rows paired through `LaunchGemvPreparedPair`, the
odd last row as a single -- so the two drafted rows share each weight read. The prepared dot is the
per-row arithmetic the tile reproduces bit for bit (P2/P3), so this changes the time and not the
answer; the mtp test's exactness assertions hold in every arm below (0 failures, token and logit
delta exactly 0 against two plain `ForwardToken` calls).

| two-row verification | verify pass | head | round | mtp loop, 32 tokens |
| --- | --- | --- | --- | --- |
| sequential token path (`LING3_VERIFY_SEQ=1`) | 62.5 ms | 3.9 | 67.2 ms | 2.13 s (16.8 tok/s) |
| chunked, tiled GEMM (`LING3_VERIFY_PAIR=0`) | 96.6-97.6 ms | 3.9 | 101.5 ms | 2.74 s |
| **chunked, pair dots (default)** | **45.2-46.1 ms** | 3.9 | **52.9 ms** | **1.91 s** |

So the engine's speculative round is now **52.9 ms for two tokens = 26.5 ms/token against 31.2 ms
for a plain step, i.e. 1.18x** -- the first configuration on this box where speculation is ahead
rather than behind. The round is `draft 2.8 + snapshot 0.9 + verify 45.2 + head 3.9`.

What is still in the 45 ms, measured or bounded: the routed gather for the two-row chunk is 13.4-15.7
ms (`LING3_MOE_TIMING`; the bucket form reads an expert's weights once for both rows, so this is
~7/row against 12.4 for one row), the dense pair dots are ~20 ms (360 launches at 0.055 ms), the
delta rule is one batched launch a layer (~2.4 ms), and the rest is norms, the absorb, the F32
router dot and the pass's copies/bucket builds.

**The re-feed is a state rebuild, not a redundancy (2026-12-04).** Removing the callers' two
re-feeds was implemented and measured: with `LING3_VERIFY_WARM=1` (the pass builds block 42's rows
for the verified positions from its own hidden states and leaves the carry at the last row) and the
re-feeds dropped, the loop drops to **0.90 s for 32 tokens (35.6 tok/s) with 16/16 accepted** -- but
**9 of 32 tokens then differ from plain greedy** (logits 2.51e6 mismatches, max delta 29.7) while
the sequential arm with the same change stays exact (15/16 accepted, 0 failures). So the chunked
pass reproduces every row's logits exactly and leaves a *different final state* than two token
steps; the caller's re-feed was rebuilding that state, which is why it was never just double work.
`LING3_VERIFY_WARM` is therefore **off by default** and the re-feed stays until the state is fixed;
the digest tool for that comparison already exists (`LING3_STATE_DIGEST`, which prints the state
before the prefill, after every pass and after every step).

`LING3_VERIFY_STATE_CHECK=1` in the mtp test localises it (`DebugStateDigest` per layer after a
two-row verification against after two `ForwardToken` calls at the same positions):

`DebugStateDigest` now reports two entries per layer -- a KDA layer's convolution window and then
its delta-rule state, an MLA layer's cache and then 0 -- so a diff can name the stage:

| arm | entries differing | detail |
| --- | --- | --- |
| sequential verify (`LING3_VERIFY_SEQ=1`) | **1 of 86** | layer 42's cache only -- the MTP block, which the verification leaves to the caller by design (`LING3_VERIFY_WARM` fills it). Layers 0-41 are **bit-identical** in both parts, i.e. the token-path verification is state-exact. |
| chunked verify (default) | **77 of 86** | layer 0's **convolution state matches** and its **delta state differs by 2.6e-05**; the drift then reaches every later layer (a layer's cache by 0.27, growing to 693 by layer 33) because the residual it feeds is what those states are updated from |

Swapping the delta-rule kernel for the token path's own per row inside the chunked pass (the obvious
minimal hybrid) did **not** remove layer 0's delta difference (2.62e-05 against 2.63e-05), so the
drift enters earlier: the chunk pass's batched conv/norm/gate pipeline produces per-row inputs that
are not bit-identical to the token path's. The hybrid therefore has to take the token path's whole
pre-state pipeline (conv3+silu, the two L2 norms, the gate) per row, which is the paired-token-path
refactor rather than a one-line swap.

That is the whole of it: the chunked pass's per-row logits are exact, its final state is not, and a
caller that skips its re-feed inherits the drift (9 of 32 loop tokens, above). The two ways forward
are a bit-exact chunkwise KDA state (the 2026-11-30 note already records that the prefill split is
not bit-equal, so this is the same defect) or a two-row pass that pairs only the stateless
projection phase and runs the token path's own state updates per row.

**Not yet done, and now the largest pieces:** the callers still re-feed both accepted tokens through
`ForwardToken` after a round (`tests/mtp_test.cpp`'s `SpeculativeStep` and the runner), which is why
the *loop* number above is 1.91 s rather than ~0.85 s; removing it needs the MTP block's cache rows
for the accepted positions to be appended from the verification pass's own hidden states
(`WarmMtpRows` already has the batched form), i.e. a small engine entry point rather than a pass.

#### D5, measured from the inside: the verification pass is the cost (2026-12-01)

`LING3_SPEC_TIMING=1` reports what a speculative round is made of. At depth ~33, 2 drafted rows,
`ling3_air_mtp_test`'s loop:

| part of a round | ms |
| --- | --- |
| `SnapshotState` + `RestoreState` (rollback copy) | **0.88** |
| the verification pass (`PrefillChunk`, 2 rows through the trunk) | **95.1-97.5** |
| the per-row output head | 3.9 |
| round total | ~100 |

So the rollback copy the plan blamed is **1 %** of a round, not the problem. Two changes made this
measurable and both are exact: `SnapshotState(live_rows)` now copies only the live prefix of each MLA
cache (`VerifyDrafts` passes `start_position`), which is what takes the copy from ~75 MB of dead rows
at short context to 0.88 ms, and `RestoreState` mirrors the captured row count so the two cannot
disagree (the mtp test's restore assertions and its 16/16 exactness still pass; the loop moved
2.85 -> 2.83-2.84 s, i.e. the copy was never the cost at these depths).

What is the cost is that a 2-row verification went through the **prefill** route: 95 ms for two rows
against ~35 ms for one decode token, 2.7x, because the chunk kernels are shaped for hundreds of rows
(32-row dense tiles, bucket GEMMs, chunked KDA) and two rows pay their staging without filling them.

**Accepted: verify through the token path instead of one chunked pass** (`LING3_VERIFY_SEQ`, default
on; `=0` restores the chunked pass). The drafted rows are shaped like decode steps, so they are run
as decode steps -- the very path the chunk pass was built to reproduce bit for bit, which makes the
pass exact by construction rather than by argument:

| measurement | chunked pass | token path |
| --- | --- | --- |
| verification pass, 2 rows | 96.5-96.8 ms | **69.5-69.8 ms** |
| round (snapshot + pass + head) | 101.3 ms | **70.6 ms** |
| the mtp test's loop, 32 tokens | 2.83-2.84 s (11.3 tok/s) | **2.35-2.36 s (13.6 tok/s)** |
| 64-token probe | — | 28/37 drafts accepted, 5.18 s, **0 failures**, token/logit delta 0 |

The draft block itself is **2.86 ms** (`LING3_SPEC_TIMING` now times `ForwardMtp` too), so a round is
draft 2.9 + snapshot 0.9 + verify 69.5. The remaining half of a round in the *test's* loop is the
caller's own restore-and-re-feed: it restores and re-feeds both tokens after every round even when the
whole draft was accepted, which the token-path verify has already advanced. Removing that is the
card's "no redundant trunk re-feeds"; it is local to a caller, and (2 rows x 2 feeds) it is the
difference between 147 and 74 ms a round at 100 % acceptance.

The M=2 pass is still the thing that makes speculation *pay* -- a round of two plain decode steps costs
the same 70 ms it does now, so a decode-shaped 2-row pass (two rows sharing each weight read, ~40 ms)
is what would put a round below two plain steps. The order to take it: first the shared-weight GEMV
family for the two projection stages (the 358-launch dense dot and the expert dots), then the 2-step
delta rule and the 2-token MLA, because those two are already at 176-210 GB/s and have less to gain.

#### Decode MLA: the scores read the cache once, not once per head (accepted, 2026-12-01)

`ScoresKernel` gives a block one head and walks `cache_len` positions with 128 threads, so the MLA
cache is read **once per head** -- 16 times per layer -- to move it from DRAM once. That is why the
decode attention stage grows from 2.71 ms at depth 0 to 8.4 ms at depth 8192 while the cache itself
only reaches 151 MB: the bytes are DRAM-sized but the traffic is L2-sized, which is exactly the
"L2-bound, not DRAM-bound" reading the FP16 KV shadow produced (a 3.6x cut in key bytes bought 6 %).

`MlaScoresMultiHeadKernel<G>` keeps `G` accumulators per thread and reads each cache row once, so the
traffic falls by `G`; the group's `G x 512` query words stay in L1. The grid becomes (heads/G) x
position tiles, sized to 40 blocks (this APU's CU count), so parallelism is unchanged. Every head's dot
is still the same serial 512 + 64 term sum in the same order, so the scores are **bit-identical** --
0 of 157 184 logits differ from the per-head kernel and the token stream is identical.

| arm | A (per head) | B (16 heads per row) | delta | wins |
| --- | --- | --- | --- | --- |
| depth 0 | 28.88 | 28.80 | -0.28 % | 1/3 (neutral: one cached position) |
| depth 512 | 28.53 | 28.57 | +0.14 % | 2/3 (neutral) |
| depth 2048 | 26.76 | **27.20** | **+1.64 %** | 3/3 |
| depth 8192 | 21.74 | **22.94** | **+5.52 %** | 3/3 |

Gate: golden **4/4**, `ctest -R '^ling3_air'` **12/12**, operator suite at its documented baseline.
Ships on by default; `LING3_MLA_SCORES_MH=0` restores the per-head kernel, `=4`/`=8` select smaller
groups.

**Rejected in the same pass:** the same grouping for the latent sum
(`MlaLatentSumMultiHeadKernel`, `LING3_MLA_LATENT_MH`) measured **-1.25 %** at depth 2048 (0/2): it
collapses the grid from 16 blocks to 1, and that block is bound by a serial walk over the positions it
cannot share with anyone. Making it pay needs the positions split across blocks with a combine -- the
split-K form, which changes the per-head summation order -- so it stays opt-in off and is recorded as a
lever that needs a different design rather than a bigger `G`.

#### Three more decode levers, measured: one kept (verify), two rejected (2026-12-02)

| lever | what it did | measurement | verdict |
| --- | --- | --- | --- |
| `LING3_GEMV_SPREAD` — a small-row GEMV gets one warp per block so its warps spread over the CUs instead of packing into four blocks | the KDA `beta` projection is 32 rows x 2 560 (11 MB a token) and cost 1.03 ms/token, so the hypothesis was CU residency | beta window 1.03 -> **1.01-1.02 ms**, end to end +0.35 / +0.10 / +0.04 % (2/3, 1/3, 1/3 wins) | **neutral, reverted.** The 1.03 ms is the dot itself: 80 dependent loads per lane with 32 warps is a latency chain no residency change touches |
| `LING3_VERIFY_SEQ` — the speculative verification runs the drafted rows through the token path instead of one chunked prefill pass | 2 rows through `PrefillChunk` cost 96.5 ms; through the token path 69.5 ms | round 101.3 -> **70.6 ms**, mtp loop 2.83 -> **2.35 s**/32 tokens, 64-token probe **exact** | **kept, default on** |
| `LING3_SPEC_TIMING` — the round's parts | — | draft **2.86 ms**, snapshot 0.88, verify 69.5, head 3.9 | measurement, kept |

The KDA window now resolves completely (depth 0): conv+silu **0.62-0.71**, `f_a`+gate fit **1.99**
(195 GB/s), `beta` **1.03** (11 GB/s, the latency chain above), the two L2 norms + `g_a` **2.05**
(190 GB/s). The only fat left in it is `beta`, and the way to take it is to fold its 32 rows into the
`f_a` launch (same per-row dot, run concurrently with `f_a`'s 4 096 rows so the 24 us chain hides
inside ~57 us of work) rather than to make the launch faster on its own.

#### The KDA conv/gate window's own split (2026-12-01)

`LING3_PROFILE=1` now also brackets the KDA conv/gate window (marks 9 after the three conv+silu
launches, 10 after the f_a/gate/beta group):

| part | ms/token | bytes | achieved |
| --- | --- | --- | --- |
| conv1d q/k/v + silu (6 launches a block, 210 a token) | 0.69 | ~7 MB | launch-bound |
| **f_a projection + gate fit + beta** | **2.92** | 389 MB (f_a) + 11 MB (beta) | **133 GB/s** |
| the two L2 norms + g_a projection | 2.05 | 389 MB | **190 GB/s** |

The two big GEMVs are the same shape (4 096 x 2 560) and differ by 1.4x, which localises the gap to
the small kernels sharing the f_a segment -- the `kda_beta` GEMV is 32 rows x 2 560 (327 KB) and is
pure latency, as is the gate fit. That is the next KDA lever, ahead of anything to do with the
projections (which the byte map says are already at 210 GB/s).

#### KDA conv+silu: q, k and v in one launch (accepted, 2026-12-02)

The conv/gate window's first 0.69 ms was 210 launches a token (three convs and three silus a block),
i.e. launch-bound on ~7 MB. `LING3_CONV3` folds the three streams into `Conv1dStep3SiluKernel`: one
launch a block, 35 a token, each stream keeping its own window, its own weight row and its own state
slice, and each result getting `SiluKernel`'s expression on the way out. Nothing about the arithmetic
moves, so the fused form is expected to be exact -- and is:

| measurement | knob off | knob on |
| --- | --- | --- |
| conv+silu window | 0.71-0.80 ms/token | **0.32-0.39 ms/token** |
| total decode step | 34.06 / 33.97 ms | 33.71 / 33.64 ms |
| logits, 4-token probe | -- | **0 of 157 184 differ**, tokens identical |
| golden set, knob on and default on | -- | **4/4** |

Interleaved A/B, same binary, median of 3 (`bench_ab.py --depths ... --context 16384`):

| depth | off | on | delta | wins |
| --- | --- | --- | --- | --- |
| 0 | 28.60 | **28.95** | **+1.22 %** | 3/3 |
| 512 | 28.43 | **28.67** | **+0.84 %** | 3/3 |
| 2048 | 26.91 | **27.26** | **+1.30 %** | 3/3 |
| 8192 | 22.62 | **22.81** | **+0.84 %** | 3/3 |
| pp2048, 3 381 rows | 908.56 | 906.19 | -0.26 % | 2/3, i.e. noise: prefill takes the tiled rows path, which is unchanged |

Gate: `ctest -R '^ling3_air'` **12/12** (three vision tests skipped), golden **4/4**, operator suite the
documented **8** baseline failures with unchanged values. **Accepted, default on** (`LING3_CONV3=0`
restores the six launches).

Two harness fixes came out of this measurement and are committed with it: `bench_ab.py` pinned
`LING3_CONTEXT=4096` for every arm, so a depth-8192 arm faulted inside `MlaAppendKernel` (the harness
fills a depth one decode step per token, so the context has to exceed the depth) -- it now takes
`--context`; and `bitident.sh` did not unset an empty `LING3_PROMPT_FILE`, the trap the README names.

#### The KDA `beta` dot on the auxiliary stream (2026-12-02)

`beta` is 32 rows x 2 560: one warp a row, 80 dependent loads a lane, 24 us a launch, i.e. **1.03 ms a
token of pure latency** in front of the delta rule. Nothing inside the launch can be widened -- one row
per head, and each row's partials are a serial chain -- but it reads only that layer's normalised input,
which the norm has already produced, so it can start on a second non-blocking stream as soon as the norm
is enqueued, and the main stream joins on an event just before the delta rule consumes `beta`. The
rows, the dot and its summation order are untouched; only the launch moves, so the result is
**bit-identical**: 0 of 157 184 logits differ and the token stream is identical.

| arm | A (serial) | B (aux stream) | delta | wins |
| --- | --- | --- | --- | --- |
| depth 0 | 29.09 | **29.74** | **+2.23 %** | 3/3 |
| depth 512 | 28.81 | **29.50** | **+2.40 %** | 3/3 |
| depth 2048 | 27.31 | **27.93** | **+2.27 %** | 3/3 |
| depth 8192 | 22.73 | **23.26** | **+2.31 %** | 2/2 |

Gate: golden **4/4**, `ctest -R '^ling3_air'` **12/12**, operator suite at its documented
8-failure baseline -- the suite links `src/hip/*.hip` only and never the engine, so this change cannot
reach it. Ships on by default; `LING3_KDA_BETA_ASYNC=0` restores the serial launch.

**The trap the profile found:** `LING3_PROFILE=1` together with the aux stream faults the GPU --
`RmsNormKernel`, "page not present", at step 1 -- and `LING3_KDA_BETA_ASYNC=0` under the same profile
runs clean. A profiled token creates and destroys ~`n_layer` x 12 timing events on the main stream, and
that churn over a second stream that still holds queued work is what breaks. Both knobs now force the
serial form, which the profile needs anyway: its windows are events on the main stream and cannot see
aux work, so a profiled run of the async form would report a window that is missing the `beta` dot.

**Rejected in the same pass:** the same move for the shared expert (`LING3_MOE_SHARED_ASYNC`, its
gate/up on the aux stream while the routed gather runs on the main one). It was reverted unmeasured
rather than shipped: its profiled arms fault exactly as above, and the interleaved A/B was not carried to
a number worth recording. The aux-stream mechanism itself is validated by the `beta` result; a retry
should re-derive the shared expert's split with its own `aux_done` join and measure it in the serial
profile form.

#### Where the ffn/moe stage's 15.2 ms actually goes (2026-12-01)

The three rejections above only make sense once the stage is measured from the inside, so
`LING3_PROFILE=1` now also brackets the pieces of the decode MoE window (marks 6/7 around the routed
gather, 8 after the router's dot and before its select):

| part of the ffn/moe window | ms/token (depth 0) | bytes/token | achieved |
| --- | --- | --- | --- |
| norm + router dot | 2.01 | 210 MB (F32 router) | ~105 GB/s |
| **router select** | **2.25** | ~40 KB | **not bandwidth: 56 us per launch for 39 launches** |
| **routed gather** (gate/up/down, silu*mul, pair quantise, combine) | **8.60** | 1 516 MB | **176 GB/s (74 % of roofline)** |
| shared expert + dense FFN | 2.41 | 351 MB | 146 GB/s |
| window total | 15.27 | | 113 GB/s |

This is the correction the earlier per-stage table needed: the routed gather is at **176 GB/s**, not
98.8 -- the stage number divided the whole window's bytes by the whole window's time. What is actually
slow is (a) the router **select**, 2.25 ms/token on ~40 KB, i.e. 6.6 % of the step for no traffic at
all, and (b) the router's own F32 dot at ~105 GB/s. The three rejected levers were all aimed at the
gather, which was already the fastest part of the window.

So the next levers, in measured order: **the router select** (same shape of defect P5 fixed in prefill,
where `RouterKernel` went 104.6 -> 45.8 ms by moving its indices out of local memory), then the router
dot's 105 GB/s, then the gather's remaining 1.36x to the roofline. The two extra event pairs cost a few
percent of the window they measure (34.39 -> 34.15 ms/token for the same step, i.e. inside the session's
noise), so the stage totals stay the numbers to quote and the split is a profiling aid.

#### Gufo's native QFN kernels: what is there, what transfers (2026-12-01)

The reference is the Qwen3.8-Flash-Next model Gufo ships natively
(`~/ling32-work/gufo-src-0381/src/models/qwen38_flash_next/kernels/rocm/`), the same shape of problem
(MoE trunk, MLA, MTP draft head) with a matrix-vector kernel family built for a 2 560-wide GEMV:

| technique | where | transfers? |
| --- | --- | --- |
| `rows_per_wave` of 2 (default) and 4/8 for short-K `down` slots, so one activation load feeds several weight streams | `mmvq.hpp: launch_moe`, `mul_mat_vec_moe_dispatch` | **measured and rejected here** (table above): our dot is instruction-bound, not latency-bound |
| `ggml_hip_dp4a` (V_DOT4_I32_I8) on 32-bit words instead of per-byte multiplies | `moe_wave32.hip.cpp: dot_q4k_preloaded`, `vecdotq.hpp` | **the open candidate** for our `DotRowQ4KPreWide` |
| a device-side group builder: `MoeBatchGroup{expert, anchor, token[8], slots[8]}` so tokens that share an expert read its weights once | `mmvq.hpp: MoeBatchGroup`, `group_moe_slots`, `mul_mat_vec_moe_batched_wave32_split` | **yes, and it is exactly the D5 M=2 shape**: "Both keep each slot's 32-lane dot reduction, so a row's result does not depend on the batch it shares" is the invariant D5's verification requires |
| per-storage batch caps tuned for this APU (`Q4_K`/`Q5_K` 4, others 8) | `mmvq.hpp: mmvq_moe_max_batch` | yes, when D5's M=2 path is built |
| wave32 (32-lane) blocks, so blocks are counted in waves the CU can co-schedule | `moe_wave32.hip.cpp` (`--launch_bounds__(32)`) | no: our expert dots already launch 256-thread blocks of 8 independent warps |
| a two-bit sketch of the Q4_K draft head, then the exact dot only for the rows within `margin` of the best sketch logit | `mmvq.hpp: mul_mat_vec_q4k_sketch_dispatch` | **yes for D5's draft head**: the draft only needs its own distribution, and the exact set is re-checked |

**QFN figures measured on this box: unavailable in comparable form.** The only same-box QFN
measurement is the Swift-1.5/Qwen3.8-Flash-Next service that shared this GPU during the session
(its own log line: `prefill_tps=1323.3 decode_tps=56.2 draft_accepted=98/137 acceptance_pct=71.5` at
`batch_width=1`, 9 535-token prompt with MTP on). A different checkpoint with different bytes per
token and speculation enabled cannot be turned into a GB/s for our routed stage, so it is recorded as
such rather than divided into the model.

### Campaign 2 outcome (2026-11-30, GPU exclusive)

| measurement | baseline | after | change |
| --- | --- | --- | --- |
| decode, depth 0 | 26.71 tok/s | **28.02** | +4.9 % |
| decode, depth 512 | 26.30 | **27.63** | +5.1 % |
| decode, depth 2048 | 24.77 | **25.85** | +4.4 % |
| decode, tg128 | 26.63 | **27.98** | +5.1 % |
| prefill, pp2048 (3 381 rows, chunk 1 024) | 842.93 tok/s | **901.12** | +6.9 % |
| image prefill (605 rows, 576 vision) | 27.7 tok/s | **896.3** | 32x |

Deployed module sha256 `67ce463b0aece39a40a7c26dd674a2c2800f23cd69f95637bf7edb33a85670aa`
(install digest `20b616ff71f6`), live on `:8086`; `/ready` 200, "The capital of France is
**Paris**.", and `tools/check_http_restore.py` passes all three of its checks.

Landed: D1 (the unprepared dots and dead copies, +4.0 %), P1 (dense tile: `-O3`, step-outer fold with
0 B spill, one launch per matrix, +7.9 %), D2+D3 (word-load expert dots, 128-block two-pass delta rule,
KDA epilogue fusion, +2.5 %), P5 (router bookkeeping out of local memory, silu folded into the chunk
conv, one embedding gather per chunk, and the image rows through the chunked pass, +2.0 %).

Measured and rejected, each with its number: `g_gemm_s32` transposed (-2.8 %), the KDA conv+silu+L2
fusion (not bit-identical: one ulp on one head's norm scale), the MoE combine in `float4` (neutral), the
32/64-row expert bucket tiles (-12.1 %), the delta rule's LDS removal (-0.6 %) and its 4-way head split
(-13.3 %), and the BF16 matrix-core KDA (not attempted: it needs a probe and a perplexity gate for a
stage whose cost the two structural attempts above show is not in the instruction stream).

**D4, first step attempted and rejected by its gate.** The token path read the router `ffn_gate_inp`,
the KDA `ssm_beta` and the MLA `attn_gate` from their F32 tensors (224 MB of the 4 753 MB a token
reads) although the load-time fp16 casts already exist for the chunk path. A `GemvF16Kernel` in the
F32 dot's own lane order (`i = L, L + 32, ...`, the same shuffle tree) measured **+2.47 / +2.39 /
+2.32 %** decode at depth 0/512/2048, 3/3 runs, with 0 of 157 184 final logits differing on a 4-step
probe — and then failed the gate: the golden set drops from **4/4 to 3/4** with it on and is 4/4 with
`LING3_DECODE_F16=0`. So the fp16 rounding of those three matrices does move a near-tie inside 24
tokens even though it does not move the 4-step probe's logits, and the change is reverted rather than
left behind a knob. That is the sharpest evidence in this campaign for why the gate is golden and not
"logits look identical": the lever is real and worth 2.4 %, and it still does not qualify.

**Fresh decode stage profile on the campaign-2 tree** (`LING3_PROFILE=1`, 32 tokens; the
pre-campaign column is the D1-era table above):

| stage (ms/token) | pre-campaign | campaign 2 |
| --- | --- | --- |
| attention, total | 20.15 | **18.49** |
| - KDA projections | 5.95 | 5.60 |
| - conv + gate | 3.85 | 5.44 |
| - delta rule | 2.97 | **2.28** |
| - norm / out proj / kda_out | 4.60 | 2.45 |
| ffn / MoE | 28.98 | **14.77** |
| other | 0.40 | 0.48 |
| **total** | 49.52 | **33.74** |

At 33.74 ms/token the step moves 4.75 GB at **141 GB/s, 59 % of the 237 GB/s roofline**, and the
remaining gap is now in one place: `ffn/moe` spends 14.77 ms on ~1.52 GB (**103 GB/s**), against the
190-218 GB/s the same class of kernel sustains in the prefill route. That is where a next decode
campaign should start -- more parallel work per warp on the 2 560-wide matrices, since the lane
starvation of the 768-wide ones was already fixed.

**D5 baseline re-measured on the campaign-2 tree** (so the next owner starts from a known state):
`ling3_air_mtp_test` is **0 failures**, its speculative loop accepts **16 of 16** drafts and reproduces
plain decode exactly, and the engine probe accepts 4 of 5. The cost is the whole problem: that loop
needs **2.92 s for 32 tokens (11 tok/s)** against 28 tok/s plain, because each step still takes the
155 MB `SnapshotState`/`RestoreState` pair and two trunk re-feeds -- i.e. exactly the zero-copy
rollback (MLA position decrement, double-buffered KDA state) and 2-token shared-weight GEMVs that the
D5 card designs.

Not taken in this campaign, with the reason recorded rather than hidden: **D4+P4** (the FP16 router
/absorb/KV-cache forms and the Flash-Decoding / multi-head FlashMLA kernels -- the remaining decode
win, and the one place where an FP16 KV shadow is bit-identical to the shipped `MlaF16AttendKernel`)
and **D5** (bit-exact M=2 speculative verification, the only route past the 49.9 tok/s single-token
wall). Both are whole-kernel-family changes whose gates this campaign did not have the budget to run
to the standard the rest of the document holds to.

### D1 — decode: the unprepared dots and the dead copies (accepted)

Four changes, each with its own A/B and its own exactness proof. All are bit-identical, so the
golden set and the logits are the gate rather than a tolerance:

| step | change | decode A/B (in-binary) | exactness |
| --- | --- | --- | --- |
| D1a | the FFN norm reads the residual in place (the `ffn_inp` copy was written and read once, 42 times a token) and `ForwardMtp` uses `RunOutputHead` | +0.26 / +0.27 / +0.28 % | tokens and logits identical |
| D1b | the shared expert and the two dense FFN blocks on the prepared Q8_0 dot, with `LaunchSiluMulInto`; `LING3_FFN_PREP` | **+1.57 / +1.52 / +1.37 %** | 0 of 157 184 logits differ |
| D1c | the one Q8_0 routed layer's gate/up/down on a prepared per-32 dot (`GemvExpertsQ8_0PreKernel`) | +0.09 / +0.28 / +0.26 % | operator check: 0 of 256 values differ |
| D1d | the two Q5_K `down` layers on a prepared `rintf(x / scale)`-form dot | (with D1c) **+2.17 / +2.47 / +1.90 %** | operator check: 0 of 256 values differ |
| **D1 total** | | **+4.04 / +4.14 / +3.99 %** (26.23 -> 27.29, 25.87 -> 26.94, 24.31 -> 25.28) | golden 4/4, ctest 12/12 |

What the two prepared-dot steps actually cost today: `DotRow` re-derives the activation's scale
(an amax reduction and a divide per block) and re-rounds every value once per *output row* — 768
rows for the shared expert of all 40 MoE blocks, 2 560 for the LM head, 768 for every selected
expert. The norm above each of those already produced exactly those values.

**A measurement finding worth keeping.** Small effects have to be measured *in one binary* with a
knob, not across two binaries. The cross-binary prefill numbers for the same code moved by ±1 %
(838 against 828 tok/s for arms whose prefill kernels, launches and knobs are identical), and the
effect followed the *binary*, not the code path: arm B with `LING3_EXPERT_Q8_PREP=0` — i.e.
executing D1b's prefill code exactly — still measured 1.0 % behind. In-binary A/B of the same
change measured -0.07 % and +0.11 %, i.e. neutral, which is what the stage accounting says it must
be (prefill's MoE and MLA stage times are equal to the millisecond). Every number below is
therefore an in-binary knob A/B unless it is stated otherwise.

### P1 — prefill: the dense tile's register spill, its reload, and one launch per matrix (accepted)

pp2048 **828.2 -> 893.2 tok/s (+7.86 %)**, 3/3 runs, on the 3 381-row fixture. Decode unchanged
within noise. Three accepted changes and one rejected, each measured on its own:

| step | change | prefill A/B | evidence |
| --- | --- | --- | --- |
| P1a | `-O3` for the device translation units | +0.57 % | 3/3 runs |
| P1b | step-outer fold (one weight fragment per step, not per slice) with two slices per warp | **+4.68 %** | 4/4 runs; `GemmVwmmaTileKernel` 256 VGPR + 108 B scratch -> **255 VGPR + 0 B**, both instantiations |
| P1c | tiles of a batch in one launch (`blockIdx.y` is the tile) | +1.76 % | 4/4 runs |
| — | `g_gemm_s32` transposed to `[group][row]` | **-2.78 %** | rejected, 0/4 runs |

The fold ladder in `tests/operator_gpu_test.cpp` reports exactly its recorded numbers after the
restructure (118 294 of 147 456 values bit-differ from the wide dot, worst 1.53e-4 of a 521
maximum, tile within 2.9e-07 of the double fold), i.e. the tile's arithmetic is unchanged and the
gain is register allocation and traffic.

`tools/gemm_bench.hip` per shape against the previous tile's recorded numbers (128 tokens, median
of 3): ffn gate/up 6144x2560 0.247 -> **0.211 ms** (271 -> 316 GB/s), ffn down 0.410 -> 0.345,
attn proj 0.222 -> **0.174** (201 -> 257 GB/s), attn output 0.265 -> 0.222, shexp gate/up
0.101 -> **0.062**, shexp down 0.049 -> 0.037, mla kv_a 0.091 -> **0.055**: every shape better,
1.2-1.7x. The bench itself had not compiled since 2026-11-29 (stale against the prepared-row and
y_stride arguments); that is repaired in the same branch, and `bench_compile.sh`-style building of
all four benches is now part of the loop.

### D2 + D3 — decode: the routed dot's load shape, the delta rule, the KDA epilogue (accepted)

Decode **27.28 -> 27.95 / 26.93 -> 27.60 / 25.28 -> 25.86 tok/s** (+2.46 / +2.49 / +2.29 %) at depth
0/512/2048, 3/3 runs each. Prefill untouched: its stages measure the same to 0.1 %
(`LING3_MOE_TIMING` 377.9/354.8/352.1/153.4 ms against 378.4/354.4/351.7/153.6; MLA 78.5 against
78.9) and its kernel mix is unchanged; the branch's wall-clock prefill reading moves by ~1 %, which is
the cross-binary placement artefact recorded under D1.

| step | change | decode A/B | exactness |
| --- | --- | --- | --- |
| D3 | `DeltaRuleStepWideKernel`: 128 blocks (32 columns each) instead of 32, and two state passes instead of four | **+1.54 / +1.22 / +1.39 %** | 0 of 157 184 logits differ |
| D2.1 | word loads in the Q4_K/Q6_K prepared expert dots | **+2.28 / +2.19 / +1.86 %** | 0 of 157 184 logits differ (cross-binary); Q4_K wide 71 -> 44 VGPR |
| D2.3 | the KDA output gate's norm + sigmoid + quantise in one launch, with the g_a projection moved ahead of the delta rule | +0.38 / +0.38 / +0.43 % | operator check: 0 differing y, 0 codes, 0 scales |

**Rejected: conv1d + silu + L2 norm as one kernel.** Worth five launches per KDA layer, and its conv
output and state were bit-identical, but 128 of 512 normed values disagreed with the three-launch
chain in the last digit (0.0762826279 against 0.0762826204, one ulp of that head's scale) and the
token stream diverged from the first token. The cause of that one-head reduction difference was not
localised, so the kernel was removed rather than guessed at.

What the delta rule actually was: 2.97 ms per token for 73.4 MB of state, i.e. ~100 GB/s over six
passes, with 32 blocks on 40 CUs. The two-pass 128-block form keeps the per-column serial sum and
lands at 1.4 ms.

### P5 — prefill tail, and the image rows through the chunked pass (accepted)

pp2048 **883.7 -> 902.8 tok/s (+1.99 %)**, 4/4 runs. Attribution from one kernel trace of the same
pass, before -> after:

| kernel band | before | after | note |
| --- | --- | --- | --- |
| `RouterKernel` | 104.6 ms | **45.8 ms** | the group/top-k bookkeeping moved to shared memory: its indices are runtime values, and a dynamically indexed local array is spilled to scratch |
| conv + silu | 53.7 + 38.8 ms | **58.7 + 18.3 ms** | silu folded into the row conv, 893 -> 473 launches |
| `EmbeddingRow` | 3.8 ms, 3 383 launches | **0.3 ms, 3 launches** | one gather per chunk |
| `MoeCombineGroupedKernel` (float4) | 61.6 ms | 61.2 ms | **rejected**, inside noise |

The multimodal path is the item that was not a tuning step: an image prompt reached the trunk as one
`ForwardEmbedding` per row, i.e. at decode speed. `Prefill` now gives one span's rows to
`PrefillChunk` (a host-to-device copy of the tower rows into the chunk buffer, so the rest of the pass
is the ordinary batched one) and a 605-token image prompt prefills at **896.3 tok/s against 27.7**
(the same measurement in `tests/image_forward_test.cpp`, which now runs both paths and asserts the
first token; the continuation diverges at a near-tie exactly as the recorded chunk-vs-token fold
difference does for text). A pass that straddles two image spans keeps the per-row fallback, and so
does one whose span end pushes it past one chunk.

### P3 — the 32- and 64-row expert bucket tiles: measured, **-12.1 %**, not shipped

The card's premise was that a bucket of ~50 rows pays four 16-row weight-tile stages where one 64-row
tile would do, and that a *128-thread* 32- or 64-row tile (unlike the 256-thread/16 KB version this
plan already rejected) would keep its occupancy. Built, measured, and it does not:

| configuration | pp2048 | vs the shipped 16-row tile |
| --- | --- | --- |
| shipped: 64 columns x 16 rows, 4 warps, 16 KB | **881.5 tok/s** | — |
| three bands: 64x16 / 32x32 (8 KB) / 16x64 (4 KB), all 4 warps | **774.7 tok/s** | **-12.1 %**, 0/3 runs |

All three instantiations compile to 0-60 B of scratch and 4-16 KB of LDS, so the loss is not a spill:
it is the same effect the earlier campaign measured twice -- a bucket's stage is bound by how many
independent staged tiles a CU keeps in flight, and a taller tile does fewer, larger stages for the
same warp count, so halving the staged bytes costs more than it saves. The tiered dispatch is
therefore gone from the tree rather than left behind a knob, and the routed stage stays at its
measured ~1.08 s of a 3.87 s pass with the 16-row tile.

One methodological note for the next attempt: the numbers above were taken while the wider tiers
still had a staging bug (their values did not match the narrow tile, which the chunked-path logits
comparison caught), and they are still the right measurement -- a slower schedule is slower whatever
it computes. The bug is what stopped the integration, not the timing.

### P2 — the chunkwise delta rule's LDS and its block split: measured, **not shipped**

Both halves of the card were built and measured against the shipped kernel (pp2048, interleaved, on the
same binary where the change is a knob):

| change | pp2048 | vs shipped |
| --- | --- | --- |
| delete the thread-private `dot`/`delta` from LDS (16 KB per block freed), one block per head | 898.9 | **-0.58 %**, 1/4 runs |
| ... and split each head's 128 columns across four blocks (128 blocks, 32 threads each) | 780.0 | **-13.3 %**, 0/3 runs |

Two things this settles. First, the 16 KB of per-column LDS was not what limited occupancy: the block
already holds 24 KB of the sub-chunk's scaled copies, so freeing the rest did not buy a second block
per CU. Second, the split is actively expensive because `kn_t`/`kc_t`/`qc_t` are *shared* per head --
each block has to prepare the whole 128 x 16 tile for its own 32 columns, so four blocks do 4x that
work for a quarter of the output each (and, in the version measured, the untouched columns of the
scaled tiles were stale, which the chunked-path logits comparison caught immediately: 157 184 of
157 184 differ). The stage stays at ~462 ms of the 3.87 s pass, one block per head, 102 VGPRs.

The card's second half -- BF16 matrix cores for the four sub-chunk matmuls, which *would* be
representable (`e^{+-80}` fits BF16's fp32 exponent range, unlike FP16) -- was not attempted: it needs
a layout probe and a perplexity gate for a stage whose arithmetic is 0.85 TFLOP/s against a 44.6
TFLOP/s instruction ceiling, and the two structural attempts above say the stage's cost is not in the
instruction stream.

---

Status: plan written 2026-11-29 after the prefill campaign that took pp2048 from 29.5 to **668.9 tok/s**
(harness median of 3) and **673.4 tok/s** live, with decode at **19.4–19.7 tok/s**. Every number in
"measured" below was produced on this box with the commands in Appendix A; every "expected" is an
estimate derived from the roofline arithmetic in Appendix D and must be re-measured before it is
believed.

This document is deliberately executable: each phase is a task card with the root cause, the evidence
for it, the design, the files to touch, the expected gain, the acceptance gate, the risks, and a
timebox. A future session should be able to pick a card and start without re-deriving anything.

---

## 1. Where we are (measured)

| measurement | value | provenance |
| --- | --- | --- |
| prefill pp2048, 2 420 rows, chunk 1024 | **668.9 tok/s** (3.618 s per pass), median of 3 | `tools/bench_report.py` / harness, `LING3_CHUNK_SIZE=1024` |
| prefill live, 2 414-token prompt | **673.4 `prompt_tokens_per_second`** | `:8080` with `~/.config/llama-swap/env` key |
| decode, depth 0 | **19.4–19.7 tok/s** (~50.5 ms/token) | harness `steps=16`, `tg128` |
| decode live | 19.5 tok/s | server log `decode_tps` |
| chunk width | `Engine::kPrefillChunkRows = 1024` | `src/engine.hpp:47` |
| golden set / ctest | 4/4 token-identical / 12/12 | `tools/golden_set_ids.py`, `ctest -R '^ling3_air'` |
| deployed module | install digest `59fa43d669e3`, API 0.3.42 | `runtime/ext/installed.json` |

### Baseline record (measured 2026-11-29 in one session, GPU exclusive, server stopped)

This is the reference every phase in this plan is compared against. Commands are in Appendix A.

| measurement | median | runs |
| --- | --- | --- |
| decode, depth 0 (steps 16) | **18.21 tok/s** | 18.21 / 18.21 / 18.22 |
| decode, depth 512 | **17.95 tok/s** | 17.93 / 17.95 / 17.95 |
| decode, depth 2048 | **17.25 tok/s** | 17.24 / 17.25 / 17.25 |
| decode, tg128, depth 0 | **18.17 tok/s** | single run |
| prefill pp2048, chunk 1024 (harness `steps=1`) | **668.62 tok/s** | 668.62 / 668.43 / 669.72 |
| prefill pp2048 via `bench_report.py`, chunk 1024 | 669.25 / 667.95 / 667.59 by depth | 3 each |
| golden set | **4/4** token-identical | 24 tokens |
| ctest `-R '^ling3_air'` | **12/12 passed** (vision + image_forward skipped) | — |
| operator suite | **7 known failures**, unchanged: delta rule out/state, router ids/weight, moe gather, `gemm Q8_0`, grouped-moe wmma relative error | — |
| deployed module | install digest `59fa43d669e3`, API 0.3.42 | — |

The harness decode (18.2) reads below the live server's 19.5 because `steps=16` includes the prefill of the fixed prompt and a different session shape; only harness-vs-harness and live-vs-live comparisons are valid. The operator suite's 7 failures are pre-existing and must be diffed, not assumed fixed, by every later phase.

### Prefill kernel profile at the shipped configuration (chunk 1024, one 2 420-row pass, 3.68 s traced)

| kernel | time | launches | share |
| --- | --- | --- | --- |
| `GemmVwmmaTileKernel<1,2,2,1,8,4>` (dense int8, 128-row tile) | 0.94 s | 6 426 | 26 % |
| `GroupedExpertWmmaGemvKernel<2>` (routed experts Q8_0/Q5_K) | 0.62 s | 288 | 17 % |
| `MlaTiledGroupAttendKernel` (now 64-query + float4 staging: 518.6 ms) | 0.52–0.56 s | 21 | 14–15 % |
| `DeltaRuleChunkwiseKernel` (sub-chunk 16) | 0.34 s | 105 | 9 % |
| `GemmDotRowWideF32Kernel` (router `ffn_gate_inp`, `ssm_beta`) | 0.24 s | 6 150 | 7 % |
| `GroupedExpertWmmaGemvKernel<3>` (Q4_K gate) | 0.13 s | 57 | 4 % |
| `GemmDotRowKernel<1>` + `GemmWideQ8_0Kernel` (sub-128-row tails) | 0.24 s | 2 142 | 7 % |
| `RmsNormKernel` | 0.09 s | 508 | 2 % |
| `QuantizeGemmActivations32Kernel` | 0.09 s | 7 497 | 2 % |
| `RouterKernel<true>` / `MoeCombineGroupedKernel` | 0.11 s | 240 | 3 % |
| everything else (conv, silu, L2, append, copies) | ~0.30 s | — | 8 % |

### Decode byte budget (depth 0, `tools/roofline.py`)

4.753 GB per token: attention projections **2 598 MB (54.7 %)**, 8/512 routed experts **1 267 MB
(26.6 %)**, LM head **428 MB (9.0 %)**, shared expert **251 MB (5.3 %)**, router **210 MB (4.4 %)**.
At 19.6 tok/s that is **~94 GB/s** effective against a 237 GB/s probe (215 GB/s sustained in the
best-countered kernel).

---

## 2. Hardware ceilings and how they are derived

Constants for this box: DRAM read **237 GB/s** measured, **190–218 GB/s** sustained in the best
kernel measured to date (`GroupedExpertWmmaGemvKernel` after the launch bound); int8 matrix cores
**53.0 TOPS** (`v_wmma_i32_16x16x16_iu8`, measured); VALU-float peak ~10 TFLOP/s (`tools/roofline.py`).

### Decode

- Single-token decode must read the 4.753 GB the token touches: `237 / 4.753e-3 GB` = **49.9 tok/s**
  theoretical, **~38–43 tok/s** at 185–205 GB/s sustained plus ~2 ms of non-GEMV work.
- A K+1-token speculative verify reads the same 4.75 GB (the weights, not the tokens, dominate), so
  with acceptance `a` and draft cost `d` the effective rate is `(1+a) / (1 + d)` × the 1-token rate.
  At a = 0.65 and d = 0.25: **~2.0× → 60–70 tok/s**. This is the only way past 49.9.
- Re-quantising the 2.6 GB of Q8_0 attention to Q6_K/Q4_K would cut bytes ~25–50 % (68–95 tok/s
  1-token ceiling) but costs decode quality; treat as gated optional work (Phase D5), not a default.

### Prefill at pp2048

- **DRAM floor** (one pass over the 78.2 GB of weights): 0.36 s at 218 GB/s.
- **Expert-table reads per pass**: at chunk 1024, three passes touch the full 74.6 GB expert table
  once each; at chunk 2048, 1.18 passes but each 2048-row pass has ~32 rows/bucket, i.e. two 16-row
  weight tiles (today's re-staging), hence the measured -0.5 % at 2048.
- **int8 WMMA compute floor**: 4.70 G MACs per token × 2 420 = 22.75 TOPs ÷ 53 TOPS = **0.43 s**
  ideal, **~0.70 s** realistic with the scale folds and epilogues.
- Practical ceiling with weights unchanged: **1.4–1.8 s per pass → 1 350–1 700 tok/s**, i.e. a
  realistic **1 100–1 500 tok/s** once the four stages below are fixed. 1 000 tok/s needs 2.42 s.

---

## 3. Measurement protocol and traps (read this before any optimisation)

1. **Chunk width comes from `LING3_CHUNK_SIZE`** in the harness; `LING3_PREFILL_CHUNK` only selects
   the chunked path. Setting only the latter measured width 32 while the width sweep "showed" flat
   results — twice. Use `LING3_PREFILL_CHUNK=1 LING3_CHUNK_SIZE=<W>` together.
2. **Runs taken immediately after heavy GPU work read ~35 % low** (18.9 vs 29.3 tok/s at the time,
   both paths). Pair the variants, interleave, or let the GPU idle a minute and re-run.
3. **`rocprofv3` inflates wall time ~1.5×**; shares are the signal, absolute seconds are not.
   In `prof_kernel_trace.csv`, `Grid_Size_X` is *threads* (`grid.x * block.x`), not blocks.
4. **Harness steps**: `steps=1` measures prefill plus one decode token; use `steps=16`/`tg128` for
   decode. `--expect-prefill-rows` rejects a run that restored a cached prefix.
5. **Live measurements**: `:8080` needs `Authorization: Bearer $AI_BOX_API_KEY` from
   `~/.config/llama-swap/env`; `:8086` is the Gufo upstream. `cached_tokens=0` is required for a
   prefill number; use a prompt file the server has not seen (`/home/ai-box/ling32-work/pp2048.txt`).
6. **`ls-ling32` runs `--rm`**: `podman stop` removes it; always restore with
   `sh /tmp/start-ls-ling32.sh` in a shell trap and poll `:8086/ready` to 200.
7. **Deploy recipe**: sync the tree to `/work/ext-build`, `GUFO_SDK_DIR=/work/ext-hip/sdk
   GUFO_EXTENSIONS_DIR=<store> /work/ext-hip/gufo extension install /work/ext-build --yes
   --replace-builtin`, back up `runtime/ext`, copy the store, restart, verify.

---

## 4. Quality policy

- **Bit-identical** is required only for changes that claim it (lane remaps, load-shape changes,
  launch bounds). The corresponding operator checks must print worst diff 0.
- **Reordered arithmetic** (WMMA tiles, fp16, online softmax) is allowed with: golden set **4/4
  token-identical**, a recorded max abs/rel diff against the reference path, top-k logit agreement on
  the 44-row probe, and perplexity parity on a fixed text. Keep the old path behind an env knob.
- **No silent skips**: if a compute path is skipped or approximated, it is a knob with a recorded
  measurement, never a default.
- Every optimisation lands with: the bench it was chosen by, the in-situ stage time, pp2048 median of
  3, golden, decode, `ctest -R '^ling3_air'`, and the live number when it changes the deployment.

---

## 5. Decode plan: 19.6 → 38–43 tok/s single-token, 60–70 with MTP

### D1 — Load-time SoA repack of the 3.5 GB dense/head weights + coalesced `v_dot4` GEMV + norm/quant fusion

**Expected: 19.6 → 30–33 tok/s (saves ~16–18 ms/token). Highest-value decode change.**

Root cause (measured and read from the code):
- `GemvPreparedKernel<kQ8_0>` (`src/hip/kernels.hip:1692-1702`) covers 3 277 MB of the 4 753 MB a
  decode token reads (2 598 MB attention + 428 MB head + 251 MB shared). Each lane walks
  `blocks[b].qs[j]` byte by byte
  with a **34-byte cross-lane stride** (`sizeof(BlockQ8_0)`), i.e. ~9 cache lines touched per scalar
  load, scalar `int8×int8` multiplies, and 16 of 32 lanes idle on the tail (`2560/32 = 80` blocks).
- `IMPROVEMENTS.md` closed `sdot4` only because `__builtin_amdgcn_sdot4` is absent from this
  toolchain. The expert probe (`tools/expert_gemm_bench.hip`, lane a679c991) proved that inline-asm
  `v_dot4_i32_i8` compiles, disassembles (261 instances) and executes correctly on `gfx1151`.
- `src/engine.cpp:753-775` calls `LaunchQuantizeActivations32(m.h, ...)` three to five times per layer
  on the same normalised vector (Q, K, V, f_a, g_a).

Design:
1. **Repack at load, dense only** (attention projections, shared expert, LM head, router = 3.49 GB,
   +<3 % of the 120 GiB free, <0.5 s): separate per-block `fp16 d` from `int8 qs`; pack `qs` into
   16-byte-aligned `uint4` stripes (SoA) so a warp issues one 128-byte coalesced load per step.
   The 74.6 GB expert table is **not** touched by this phase.
2. **`GemvPreparedDot4`**: inline `v_dot4_i32_i8` over the packed stripes, `__launch_bounds__` with
   `Scratch == 0`, four independent accumulator chains per lane (the dependency-stall fix recorded as
   neutral before is required now that each instruction does 4 MACs).
3. **Fuse `RmsNorm + Quantize32`** into one launch and **fuse Q+K+V** (and shared `gate+up`) into
   single multi-output GEMVs that read the quantised activation once.

Files: `src/hip/kernels.hip` (`GemvPreparedKernel`, add `GemvPreparedDot4Kernel`),
`src/hip/ops.hip/.hpp` (norm+quant fusion), `src/engine.cpp` (projection call sites, `ForwardToken`),
`src/weights.cpp` (load-time repack), `tools/bench_report.py` unaffected.

Gate: `ling3_air.dot` 0 failures on the repacked layout; golden 4/4; decode depth 0/512/2048 up;
prefill unchanged.

Risks: the repack must be byte-faithful (store the per-block `d` as fp16 and the int8 codes verbatim);
memory headroom is fine but the load path must not copy the model twice at once.

#### D1 results (measured 2026-11-29, GPU exclusive, one session)

**Verdict: the fused norm+quantisation is kept and on by default (+1.0 % decode); the
repack + `v_dot4` GEMV are implemented, correct, and measured 5 % *slower*, so they ship
opt-in behind `LING3_DOT4_DENSE=1` and the default is off.**

The expected 16-18 ms/token was not there to win, and the stage profile says why:

| decode stage (`LING3_PROFILE=1`, 32 tokens, ms/token) | value |
| --- | --- |
| attention total | 20.15 |
| - KDA projections (the Q8_0 prepared GEMVs) | 5.95 |
| - conv + gate | 3.85 |
| - delta rule | 2.97 |
| - norm / output projection / `kda_out` | 4.60 |
| ffn / MoE (routed gather 1.27 GB + shared expert 0.25 GB) | **28.98** |
| other | 0.40 |
| **total** | **49.52** |

The whole dense-Q8_0 decode GEMV set (attention projections + head + router = 3.24 GB) is
`5.95 + 4.60` plus part of ffn, i.e. **~10.5 ms of 49.5 ms**, and 3.24 GB in 10.5 ms is
**~310 GB/s** — above the 237 GB/s read probe. The projections were already past the byte
roofline, so the "3 277 MB at 35 % of peak" reading in the root-cause paragraph was a
minimal-byte-count artefact of the earlier measurement, not a kernel property. The real
decode bottleneck is `ffn/moe` at 29 ms for 1.52 GB (52 GB/s), which is D2's target.

Measured (2 runs each, same session, interleaved by knob):

| measurement | fuse off, dot4 off | fuse on, dot4 off | fuse on, dot4 on |
| --- | --- | --- | --- |
| depth 0 | 19.72 | **19.92** (+1.0 %) | 18.72 (-5.0 %) |
| tg128 | 19.57 | **19.90** (+1.7 %) | 18.65 |

The recorded 18.21 baseline reads high today: the same binary with **both** knobs off
measures 19.72/19.57 (depth 0 / tg128), so only the paired A/B above is a valid measure of
this change. Final default-on state:

| measurement | value | recorded baseline |
| --- | --- | --- |
| decode depth 0 | **19.92 tok/s** | 18.21 |
| decode depth 512 | **19.60 tok/s** | 17.95 |
| decode depth 2048 | **18.52 tok/s** | 17.25 |
| decode tg128 | **19.81 tok/s** | 18.17 |
| prefill pp2048, chunk 1024, one run | 666.32 tok/s | 668.62 (own spread 667.6-669.7) |

Why `v_dot4` loses: `v_dot4_i32_i8` sustains 7.1 TOPS on this target against 53.0 for the
int8 matrix cores (`notes/prefill-gemm-plan.md`), i.e. it is roughly at the rate of the four
32-bit multiplies it replaces, while adding latency — and the SoA load width it was meant
to unlock buys nothing because the compiler already vectorises the 34-byte-stride loop into
128-bit loads (`IMPROVEMENTS.md`, "four-byte loads" entry) and the L1 absorbs the stride.
The gate held at every step: the `v_dot4` prepared dot is **bit-identical** to the
GGUF-layout prepared dot (operator suite, `q8_0 dot4 equals the GGUF-layout prepared dot`
worst diff 0), the repack is byte-faithful (scale bits and codes verbatim, host dot
agreement 1.2e-7), and the fused norm+quantisation reproduces both the norm output and the
quantiser's values and scales bit for bit. Golden set 4/4 token-identical with the fused
path and `ctest -R '^ling3_air'` 12/12. The operator suite reports **8** failures against
the 7 recorded above: the extra one is `grouped moe wmma q8_0/q5_k relative error`
(0.0015 against a 0.001 tolerance). No routed-MoE or WMMA file is touched here, so it is
most likely a pre-existing borderline tolerance, but it has **not** been diffed against a
baseline build and must be, by the next session, before it is assumed.

What is left in D1's design: the optional Q+K+V multi-output GEMV and the shared-expert
repack (`LaunchFfn`'s crash in `IMPROVEMENTS.md` is why the shared expert stayed on the FFN
path). Both would only move the ~10.5 ms projection block, which is already at ~310 GB/s;
they are not worth doing before D2.

#### D1 — parent verification (2026-11-29, separate session, clean build)

Re-measured after merging with the server stopped: golden 4/4; decode **18.66 / 18.13 / 17.41** tok/s
at depth 0/512/2048 (baseline 18.21 / 17.95 / 17.25) and tg128 **18.36** (18.17); pp2048
**666.0–666.3** (baseline 668.6, flat inside the documented drift). So the gain is +1.0–2.5 % in this
session rather than the subagent's ~9 % — positive at every depth, but small. The `v_dot4` path stays
opt-in (measured 5 % slower) and the fused norm+quant stays on (bit-identical). The **corrected root
cause is the important result**: the dense Q8_0 GEMV set already runs at ~310 GB/s, while `ffn/moe`
costs 28.98 ms for 1.52 GB (~52 GB/s) — that is where D2's effort belongs.

Operator-failure diff: the parent baseline build (commit `d7b701c`) already reports **7** failures and
one of them is the grouped-moe wmma relative-error check; if a *distinct* `q8_0/q5_k relative error`
line appears, capture it from the same baseline build before treating it as new.

### D2 — Decode routed-expert lane map + `v_dot4` + launch bounds

**Expected: 31 → 38–41 tok/s (saves ~6–8 ms/token).**

Root cause: the per-token MoE gather (1 267 MB/token) runs at 40–85 GB/s.
- Q5_K/Q6_K `down` has `cols = 768` = 3 K-blocks; one block per lane leaves **29 of 32 lanes idle**
  (measured 35 GB/s in the standalone bench).
- Q4_K/Q5_K/Q6_K gate/up has `cols = 2560` = 10 K-blocks; 22 of 32 lanes idle.
- The float prepared dot re-reads the activation per row and unpacks K-quant codes field by field.

Design:
1. Sub-block lane map: 8 lanes per 256-element K-block (80 items at 2 560 cols, 24 at 768) with
   128-bit weight/activation loads and `v_dot4_i32_i8`; keep the per-row float scale fold order.
2. Apply the counter-verified `__launch_bounds__(128, 2)` discipline (zero spills so L2 does not
   re-fetch 128 B lines — the same effect that took the prefill expert stage from 249 to 202 ms/pass).
3. Fuse `Silu + Mul + QuantizeActivationBatch` between gate/up and down into one launch.

Gate: operator per-row match (worst diff 0 if the arithmetic order is preserved; otherwise the
recorded tolerance), golden 4/4, decode depth 0/512/2048 up, prefill not worse.

Risk: decode and prefill share `LaunchMoeGather`; keep the chunked grouped path untouched and select
the decode path by `M == 1`.

#### D2 results (measured 2026-11-29, GPU exclusive, one session)

**Verdict: the starvation was the whole `ffn/moe` gap. `ffn/moe` fell from 29.5 to 17.0 ms/token
(51.5 → 89 GB/s over the stage's 1.52 GB) and decode from 19.7 to 26.1 tok/s. Bit-identical, so no
knob had to be added for correctness — only `LING3_EXPERT_Q6K=0` to restore the old dot for a
paired A/B.**

The starvation was Q6_K only. Parsed from the pinned GGUF, the routed tensors are `gate_exps` 39 ×
Q4_K, `up_exps` 30 × Q4_K + 9 × **Q6_K**, `down_exps` 27 × Q4_K + 10 × **Q6_K** (plus 2 Q5_K and one
Q4_0/Q8_0 pair from the MTP block). The Q4_K matrices already used the wide (block, group) dot; the
Q6_K ones still went through `DotRow<kQ6K>`, i.e. one 256-value block per lane: 3 of 32 lanes for the
768-wide `down` row and 10 of 32 for the 2 560-wide `up` row.

Design, in `src/hip/kernels.hip`:

1. **`DotRowQ6KPreWide` + `GemvExpertsQ6KPreWideKernel<PerSlot>`.** An item is one 32-value pair of
   16-value groups — the pair shares its 32 `ql` and 32 `qh` bytes — so there are 8 items per
   256-value block: 24 at 768 columns, 80 at 2 560. Its 32 activations are two 128-bit loads instead
   of 32 byte loads per group. The 32 `ql`/`qh` bytes stay byte-wise on purpose: a Q6_K block is
   210 B, so no block field is 16-byte aligned and a vector load would be misaligned (the activation
   buffer, by contrast, is `b*256 + pair*32` from a 256-byte-aligned pointer).
2. **Exactness by construction.** The integer group sums are exact in any order, but the per-block
   float fold is not: `DotRow<kQ6K>` adds a block's 16 group terms left to right on one lane and then
   runs the `WarpSum` tree. So the item lanes publish their two integer sums through a per-warp LDS
   scratch and the lane that owns block `b` (lane `b`, exactly as before, one wave barrier after the
   scratch writes) performs the same 16-term fold and the same `WarpSum`. Nothing about the float
   arithmetic changes — only which lane does the integer multiplies.
3. **`__launch_bounds__(256, 2)`**, the same discipline `kExpertWmmaMinBlocks` applies to the prefill
expert stage. `hipcc -Rpass-analysis=kernel-resource-usage` on `kernels.hip`: `VGPRs: 113`,
   `ScratchSize [bytes/lane]: 0`, `TotalSGPRs: 18`, `Dynamic Stack: False` for both instantiations
   (the Q4_K wide expert kernel, for comparison, is 71 VGPR / 0 scratch).
4. `LaunchGemvExpertsPreWide` / `LaunchGemvExpertsPreSlotsWide` route Q6_K here; Q4_K keeps its own
   wide dot and Q5_K/Q8_0/Q4_0 keep the exact float dot. This is the per-row `LaunchMoeGather` path
   only, so the chunked grouped prefill path is untouched by construction.

Stage profile, same binary, same session, `LING3_PROFILE=1`, 32 tokens, knob off → on:

| stage (ms/token) | knob off | knob on |
| --- | --- | --- |
| ffn / MoE (1.52 GB) | 29.51 | **17.02** (89 GB/s, was 51.5) |
| attention | 19.59 | 19.68 |
| other | 0.47 | 0.48 |
| **total** | **49.57** | **37.18** |

Gate:

| measurement | knob off (this session) | knob on | recorded baseline |
| --- | --- | --- | --- |
| decode depth 0 | 19.72 | **26.06** | 18.66 |
| decode depth 512 | 19.48 | **25.66** | 18.13 |
| decode depth 2048 | 18.52 | **24.11** | 17.41 |
| decode tg128 | 19.66 | **25.98** | 18.36 |
| pp2048, chunk 1024 (3 runs) | 667.6 / 668.1 | 668.1 / 668.4 / 667.3 | 666.0–666.3 |
| golden set | — | **4/4 token-identical** (24 tokens) | 4/4 |
| `ctest -R '^ling3_air'` | — | **12/12 passed** | 12/12 |

That is **+32 % at depth 0-512 and +30 % at 2048** against the paired knob-off run in the same
session, and +40 / +42 / +38 % against the recorded baseline. Prefill is flat (the routed path is
unchanged above `M == 1`).

Operator suite (`work/opgpu-d2`, model-backed cases with `LING3_GGUF`): the new case `moe gather
q6_k lane map matches float dot` reports **worst abs 0** at the model's own widths (one row, top-8,
gate Q4_K 2 560, up Q6_K 2 560, down Q6_K 768), which is the exactness proof: the knob-off and
knob-on gathers produce the same bytes through the whole gate/up/silu/down/combine pipeline. The
failure list is unchanged at the 8 recorded by D1 with the knob off (delta rule out/state, router
ids/weight, moe gather, `gemm Q8_0`, grouped-moe wmma relative error, grouped-moe wmma Q8_0/Q5_K
relative error). One caveat: the two `norm+quant ... bit-identical` checks that D1's fused
norm+quantisation added report `FAIL ... got 0 want 0` intermittently — seen with the knob both on and
off in different runs of the same binary, and they exercise kernels this change does not touch, so it
is a pre-existing flaky check that the next session should fix rather than a regression here.

**What is left in `ffn/moe`'s 17 ms.** The routed Q6_K matrices now run at the same ~167-172 GB/s as
the Q4_K ones, so the remaining stage time is the rest of the byte budget at whatever rate each
matrix achieves: the Q4_K gate/up dots, the shared expert (`LaunchFfn` → `LaunchGemv` → `DotRow`, one
quantisation per output row) and the 4 elementwise/quantise launches between gate/up and down. D2's
item 3 (fuse `Silu + Mul + QuantizeActivationBatch`) was **not** done — it is worth ~0.5 ms of launch
gaps and needs its own exactness argument, and `v_dot4_i32_i8` was not added either. The next measured
step should be a stage profile at this new point (the shared expert is a candidate: it is 251 MB of
the 1.52 GB and takes the per-row float dot).

### D3 — HIP graph capture + zero-sync decode step

**Expected: 39 → 41–43 tok/s (saves ~2–3 ms of ~23 ms).**

Root cause: ~500 small launches per token over 42 layers; at 23 ms/token the host gap is 10–13 %.

Design: capture the fixed-shape decode graph (or update only the position/token scalar from device
memory with one 4-byte `hipMemcpyAsync` before `hipGraphLaunch`); fuse trivial elementwise chains
but **do not** fold `expf` into `Conv1dStepKernel` (measured -0.6 %). Keep `Argmax` device-side.

Gate: golden 4/4, decode up, graph replay byte-identical to the non-graph path over 32 tokens.

#### D3 results (measured 2026-11-29, GPU exclusive, one session)

**Verdict: not implemented — a captured decode graph returns at most 0.09 ms/token (≤0.2 %). The
residual is real (5.6 ms of the 41.5 ms step is not kernel time) but it is *device-side dispatch*,
not host submission: the host already runs ahead of the GPU, and this driver's graph replay costs the
same ~1.7 µs per kernel node as a direct launch. Capture therefore cannot reach the contract's
"decode improves"; the lever for those 5.6 ms is fewer kernels (fusion), not replay.**

Step accounting at the shipped configuration (depth 0 after the pp2048 prefill, `rocprofv3
--kernel-trace`, 16 steps, decoded region taken as the difference against the same run with
`steps=0`):

| quantity | per token | how measured |
| --- | --- | --- |
| host wall | **41.48 ms** (24.11 tok/s, median of 3) | `tools/bench_report.py --depths 0 --steps 16 --runs 3` |
| GPU kernel busy (sum of kernel durations) | **35.92 ms** | kernel trace, median step |
| residual (wall − busy) | **5.56 ms (13.4 %)** | — |
| of which inter-kernel dispatch bubbles | **3.55 ms** = 1 666 launches × ~2.1 µs (median gap 1.9 µs, p90 2.1, p99 6.6) | kernel trace, per-step interior gaps |
| of which step-boundary host time | ~2 ms average: mostly 0.04–0.28 ms between steps, plus a few one-off multi-ms stalls (18.2, 7.7, 7.4 ms) that did not recur | kernel trace, gap between steps |

The launch count is **1 666 per token**, 3.3× the ~500 this plan assumed — the dispatch floor is
proportional to it, which is why the 1.9 µs median bubble matters at all.

What a graph would return, measured directly with `tools/launch_dispatch_probe.hip` (the same 1 665
kernels replayed from a host loop and from a captured graph, empty kernel body = the launch-bound
floor; `work=200` makes the kernel compute-bound like a real one):

| sequence | plain host loop | captured graph | saving |
| --- | --- | --- | --- |
| 1 665 launches, empty body | 2.927 ms (1.758 µs/launch) | 2.888 ms (1.735 µs/launch) | **0.039 ms (1.3 %)** |
| 1 665 launches, compute-bound | 5.591 ms (3.358 µs/launch) | 5.503 ms (3.305 µs/launch) | **0.088 ms (1.6 %)** |

Over a decode step that is ≤0.09 ms of the 41.5 ms → 24.11 → ~24.16 tok/s. The probe is the best
case for capture (one serial stream, no node dependencies, warmed instantiated graph) and it still
lands inside run-to-run noise, so the position/token-scalar rework a real capture needs (rope, MLA
cache append, scores/softmax/latent-sum and the embedding row currently take `position` by value)
would be spent for nothing.

Host-vs-GPU liveness, from the engine's own window (`LING3_STEP_TIMING=1`, one event pair from the
embedding launch to the output head plus the host wall of the same window, short 29-token prompt so
the caches are empty): host **38.29–38.57 ms/token**, GPU span **38.27–38.55 ms/token**, host tail
**0.02 ms/token** over the 8-token windows of two runs. The host finishes submitting a step's
1 666 launches before the GPU finishes executing them — there is no host gap left to remove, which is
the other half of why the plan's "~2–3 ms of host gap" does not exist.

Gates run on this tree (the only changes are the `LING3_STEP_TIMING` knob, default off, and the new
probe tool; no kernel or graph path changed):

| measurement | result |
| --- | --- |
| decode depth 0, 3 runs | **24.11 tok/s** (24.10 / 24.11 / 24.11) — unchanged, baseline in the same session 23.87 |
| pp2048 prefill, chunk 1024, 3 runs | 666.85 / 667.59 / 668.32 tok/s — unchanged |
| golden set, 24 tokens | **4/4 token-identical** |
| `ling3_air_mtp_test` | **0 failures** (16/16 drafts accepted) |
| `ctest -R '^ling3_air'` | **12/12 passed** (vision, image_forward skipped) |

Where the 5.6 ms would actually come from: 3.55 ms is 1 666 × ~2.1 µs of dispatch, so only a lower
launch count moves it. Fusing the elementwise chains (`Silu`/`Axpy`/`QuantizeActivations32` between
the gate/up and down dots, the norm+quant prologue already fused by D1, the split/absorb pairs in
MLA) at ~4 launches per layer would remove ~170 launches ≈ 0.35 ms/token; that is a fusion task with
its own bit-exactness argument, and D2's rejected `expf`-in-conv1d experiment shows the direction is
not free. Reopening graphs needs a new argument: either a driver whose graph replay beats the direct
launch dispatch floor, or a decode step whose launch count stays above ~1 000 after fusion *and* a
measured per-node graph saving above 0.5 µs.

### D4 — Fix MTP speculative decoding (the only route past the 49.9 tok/s wall)

**Expected: 41 → 60–70 tok/s effective.**

Root cause (`README.md:58-68`, `src/runner.cpp:61-67,845-905`): MTP is off because acceptance is
**4.4 % (8/182)** and speed falls from 19.8 to 7.1 tok/s. A trained Ling-3.2 MTP head should accept
60–80 %; 4.4 % is almost certainly a bug, not a property of the model.

Design:
1. **Audit `ForwardMtp`** against the reference `bailingmoe3` implementation (llama.cpp in
   `~/ling32-work/llama-src`, HF `transformers`): the hidden-state input (pre-norm vs post
   `output_norm`), `enorm`/`hnorm` order, the `[embed, hidden]` concatenation order into `eh_proj`,
   the RoPE position (`pos` vs `pos+1`), and the block-42 Q4_0 dequantisation (which is checked to
   0.25 % elsewhere, so start with the positions). A one-token acceptance test that feeds a synthetic
   hidden state and compares the draft logits to the next-token logits localises the layer.
2. **Replace the full-state verify**: today `DecodeStep` calls `SnapshotState()`/`RestoreState()`
   (~155 MB). MLA rollback is a position decrement; the KDA conv1d/delta rollback needs one step of
   delta/conv state (~40 MB) — double-buffer two state slots so a rejected draft costs **zero copy**.
3. **Batched 2-token (K+1) verification**: verifying 2 tokens reads the 4.75 GB once, so a verify
   pass costs ~1.05× a decode step. Keep K=1 until acceptance is proven, then K=2 if it pays.
4. **Exact rejection sampling** for `temperature > 0` (the standard speculative-sampling correction)
   so served sampled traffic can speculate; golden/lossless checks must pass.

Gate: acceptance >60 % over the three 64-token greedy probes, greedy output byte-identical to plain
decode, decode rate up, `usage.draft_tokens_accepted` reporting correctly.

Risk: the MTP block is Q4_0, the type with the largest dequant error; if acceptance caps below ~50 %
even when correct, keep MTP opt-in and document the ceiling.

#### D4 results (measured 2026-11-29, GPU exclusive, one session)

**Verdict: two real defects found and fixed, acceptance is still not there. Stage 1 (diagnose) landed
with a probe; the two fixes move the draft distribution measurably closer to the trunk (mean KL
9.43 -> 5.58 bits, mean top-5 overlap 0.75 -> 1.25 of 5) but agreement stays 1/16 on the probe and
3/13 in the speculative loop, so the 60 % gate is NOT met and the remaining cause is not localised.
Stages 3 (one-step rollback) and 4 (exact rejection sampling) were not started.**

**The probe.** `tests/mtp_test.cpp` gained a `LING3_MTP_PROBE=1` mode: from the same frontier the
rest of the suite uses, each step drafts with block 42, checkpoints/restores with a *serving*
checkpoint (not the shared snapshot buffer, so the sections below keep theirs), then feeds the same
token through the trunk and prints the trunk token, the draft token, agreement, top-5 overlap and
`KL(trunk || draft)` in bits. This localises a bad draft to a distribution instead of a count.

| configuration | agree | mean top-5 | mean KL (bits) | spec loop `tests/mtp_test.cpp` |
| --- | --- | --- | --- | --- |
| HEAD (no probe, recorded in README) | - | - | - | 2/22 drafts accepted (9 %) |
| + block-42 rows appended (`mtp_warm`) | 0/16 | 0.75/5 | 9.428 | 0/16, loop 0/31 |
| + Q4_0 absorb dequantisation (below) | 0/16 | 1.00/5 | 8.671 | 1/15, loop 0/31 |
| + `(emb(x_p), hnorm(h_p-1))` pairing (final) | **1/16** | **1.25/5** | **5.584** | **3/13 (23 %)**, loop 1/30 |

**Fix 1, proven: the block-42 absorb matrices were dequantised as the wrong type.**
`hip::LaunchDequantize` took an `int type` where "not F32" meant Q8_0 (`RawType()` collapses every
quantised type to 1) and always ran `DequantizeQ8_0Kernel`. The trunk's `attn_k_b`/`attn_v_b` are
Q8_0, so it never showed; **block 42 is the file's only Q4_0 block** (`blk.42.attn_k_b`,
`attn_v_b`, `mla_*`, all experts), so its absorbed key/value basis was read as 34-byte Q8_0 blocks
out of 18-byte Q4_0 data — garbage, and an 1.9x over-read of the tensor. The function now takes the
`StorageType`, dispatches F32/Q8_0/Q4_0 and returns `false` for anything else (the caller fails the
load instead of silently producing noise). This is the "block-42 Q4_0" risk in the design card, in
the absorb path the 0.25 % dequantisation check does not cover.

**Fix 2, proven by construction: block 42's cache was never warmed.** The MTP block owns its own MLA
cache and only the MTP pass wrote it, so a draft's attention ran over the zero rows the allocation
left behind (`hipMemset` at creation) and the softmax diluted the one real row. `Engine::WarmMtpRows`
now appends that row (enorm/hnorm -> `eh_proj` -> `attn_norm` -> `kv_a` -> `kv_a_norm` -> rope ->
append) and is shared by three call sites: `ForwardMtp` (its own row, unchanged maths), the token
path (`ForwardToken`/`ForwardEmbedding`, one row per consumed token) and the chunked prefill (one row
per prompt row, batched `LaunchGemm`, embeddings still per row). `VerifyDrafts` suppresses it: its
rows are speculative and rolled back. The `hnorm` input is the *previous* position's
`output_norm`ed hidden, the reference's `(h_p, x_{p+1})` pairing (`common/speculative.cpp: "pair
(h_p, x_{p+1}) at MTP pos p+1"`), carried in `m.base_hidden` — now part of `SnapshotState`/
`RestoreState` as well, because the frozen pairing is only reproducible if the carry is restored.
`LING3_MTP_LEGACY=1` restores the old unwarmed behaviour for A/B runs; the knob does not change
spec-off output.

**Not the cause (checked):** the hidden input is post-`output_norm` (matches `graph_mtp`), the
concat order is `[embedding, hidden]`, the rope position is the MTP position and the attention length
is `position + 1` (both match the reference), the shared head is `output.weight` (the file carries no
`nextn.shared_head_head`), and the MoE knobs (`LING3_GROUPED_MOE=0`, `LING3_WMMA_MOE=0`,
`LING3_EXPERT_DOT2=0`) change nothing in the probe — the Q4_0 grouped-MoE path is not the defect.

**Where the remaining error must be.** The draft reproduces `h_p`'s own trunk prediction only when
the attention context agrees (one step, KL 0.30); several steps keep 3-4 of the trunk's top-5 tokens
and still pick a different argmax, which looks like a systematic offset rather than noise. The next
step is a numpy reference of *one* block-42 forward from dumped intermediates (`LING3_MTP_DUMP`),
stage by stage (`eh_proj`, `attn_norm`, `kv`, scores, `mla_out`, MoE, logits), on a one-token prompt
so the attention has exactly two cache rows.

**Cost.** Block 42's row append adds ~8.8 MB of weight reads per decoded token (0.19 % of the
4.753 GB budget) and one batched `eh_proj` + `kv_a` GEMM per prefill chunk; plain decode measured
**26.06 tok/s** (depth 0, median of 3) after the change, the same as before it. Speculation is still
slower than plain decode — 32 tokens in 3.12 s (10.3 tok/s) in `tests/mtp_test.cpp`, dominated by the
155 MB `SnapshotState`/`RestoreState` pair per step and the two trunk re-feeds, i.e. exactly what
stage 3 of this card was meant to remove.

**Quality.** Golden set 4/4 token-identical (24 tokens, `plain`/`arithmetic`/`tool-call`/
`thinking-on`), `ctest -R '^ling3_air'` 12/12 (vision and image_forward skipped as always),
`tests/mtp_test.cpp` 0 failures (restore round-trip, `VerifyDrafts` rows and the state digest still
bit-exact).

#### D4 iteration 3 results (measured 2026-11-29, GPU exclusive, one session)

**Verdict: the cheap verify is impossible on this engine's arithmetic, and the served path is now
proven exact by construction instead of by numerical agreement. Speculation is still slower than
plain decode — 24.8 vs 26.0 tok/s — and that gap is the MTP draft forward, which is the whole of
the remaining loss. The 2-row chunked verify was removed from the serving step. A separate,
pre-existing defect is now the blocker for the HTTP byte-identity gate: plain decode itself is not
reproducible across processes.**

**1. Why the 2-row chunked verify cannot be the cheap path.** `LING3_MTP_CHUNK_EQUIV=1` (new
diagnostic in `tests/mtp_test.cpp`, section 3b) runs one 2-row `VerifyDrafts` pass and two
`ForwardToken` calls from the same frontier and compares both the per-layer state digest and the
logits after the last row:

| measurement | result |
| --- | --- |
| layers whose state digest differs (of 43) | **40-43** (all KDA and all MLA layers) |
| logits that differ after the 2nd row (of 157 184) | **157 184**, worst abs delta **0.285-0.695** |
| KDA digests in two layers | **NaN** on the chunked side, finite on the token side |
| same pair, two processes | row 0 accepts the draft in one and rejects it in the next |

So the chunk pass is not a slightly-rounded copy of two token steps: it is a different arithmetic
path (GEMV per token vs the batched GEMM/GemmWide and the batched chunkwise delta rule) and, at
row counts this small, it also reads scratch the token path never wrote — which is where the NaNs
and the process-to-process disagreement come from. A served speculative request therefore accepted
drafts the trunk would have rejected, at the very first step (first divergence at token 2). This is
the measured cause; it is not a bookkeeping bug in the re-feed range or the position.

**2. The step, exact and without the snapshot pair.** `DecodeStep` now drafts with the MTP head and
verifies with the *token path itself*: `current` is fed through `ForwardToken` (exactly the pass
plain decode runs) and the argmax it produces is the trunk's next token; the draft is accepted when
it matches, and only then is it published and fed. Every published token is therefore the token
path's own argmax from the token path's own state, so the served stream equals plain decode by
construction. `SnapshotState`/`RestoreState` are gone from the hot path: `ForwardMtp` writes only
block 42's cache row for the position (plus shared scratch), and the trunk feed re-appends that row
from the same `(h_p-1, x_p)` pairing. Two more defects fixed in the same step: the terminating token
of the *second* selection was published as text (the plain step stops without advancing), and the
second feed had no context guard.

| measurement (HTTP, greedy, 64 tokens, `--context 4096`) | spec OFF | spec ON (chunk verify, iter. 2) | spec ON (token-path verify) |
| --- | --- | --- | --- |
| tok/s, prompt 0 | 26.05 | 14.62 | **24.89** |
| tok/s, prompt 1 | 26.01 | 13.04 | **24.77** |
| tok/s, prompt 2 | 26.02 | 13.56 | **24.74** |
| step cost | 38.5 ms/token | 140 ms/step | **65 ms/step** |
| `usage.draft_tokens` / `_accepted` | 0 / 0 | 107 / 82 (76.6 %) | 117 / 73 (62.4 %) |

The two verifiers differ in acceptance (76.6 % vs 62.4 %) because the chunk pass's row 0 was
accepting drafts the token path does not produce; the token-path figure is the model's real
acceptance rate. Step cost attribution, both measured on the same session shape: two token feeds
(2 x ~30 ms inside a step, cheaper than the 38.5 ms stand-alone step because the host's publish and
snapshot bookkeeping is amortised) plus the MTP draft forward; the chunk verify plus its two
snapshot/restore pairs accounted for the difference between 140 and 65 ms per step.

**3. The ceiling.** Exactness forces one trunk pass per published token: a pass is what confirms a
token, so K tokens need K passes no matter how many drafts are in flight. A speculative step is 2
feeds + 1 draft forward for 2 tokens, i.e. `2 / (2 + draft)` of plain decode: at 100 % acceptance
that is ~0.94x plain, and at the measured 62.4 % it is 0.95x — the loss *is* the draft forward.
Beating plain decode needs more than one trunk token confirmed per weight read, which is exactly
the multi-row pass that cannot be made state-exact here. **Ceiling: plain decode (26.0 tok/s);
speculation is a ~5 % loss at best on the current kernel set.** The route to a real win is a
multi-row pass whose per-row reduction order is the single-row kernel's (stage the expert weights
once, dot each row in its own order) — a new kernel family, not a bookkeeping fix.

**4. New blocker for (a): plain decode is not reproducible across processes.** Byte identity cannot
be demonstrated through HTTP on this build because the *reference* is unstable. Three runs of the
same greedy request in three fresh processes, `LING3_SPEC_DRAFTS=0`, first request in the session:

| prompt | run 1 | run 2 |
| --- | --- | --- |
| `The capital of France is` | `.\n\n\n\n\n\n\nThe problem seems to ask a question` | `.` + 63 newlines |
| `Here is one fact about the red fox. Where does it live?` | `\n\nA) The Red Fox1\n\n 2,3 32, 31` | `\n\n answer\n0\n1\n**\naux1` |
| `Question: What is 17 times 23? Answer:` | ` 37 times 37 times 23 equals 37 times` | ` 339117 times 233 = \nASSISTATION` |

First divergence at token 2-7 of the completion, on the same binary and the same GGUF. The same
instability appears with requests 2 and 3 of a session under both settings and is unchanged by
request order, so it is not a speculation artefact: it is a pre-existing serving-path
nondeterminism (state carried between requests, and/or a short chunk — 5, 12 and 8 prompt rows —
reading rows a previous pass left in the batch scratch, the same class of defect the 2-row verify
exhibits above). **It has to be fixed before any HTTP byte-identity gate is measurable**; until
then the exactness evidence is the engine-level one: `ling3_air_mtp_test` 0 failures, speculative
loop 16/16 accepted with tokens and logits delta 0 and an identical state digest over 32 tokens,
plus the by-construction argument in §2.

**Quality.** Golden set 4/4 token-identical (24 tokens, `plain`/`arithmetic`/`tool-call`/
`thinking-on`), `ctest -R '^ling3_air'` 12/12 (10 run + `vision`/`image_forward` skipped as always),
`ling3_air_mtp_test` 0 failures (16/16 drafts accepted, speculative loop tokens and logits delta 0,
state digest identical); the runner change touches no engine kernel.

**Environment note.** In this lane `/work` was absent and the pinned devshell had to be entered
through `podman` (`d4i3/pod.sh`: `gufo-nix:/nix`, `ling32-work:/work`, this worktree at `/repo`,
`nix develop -c sh`); `cmake --build /work/ext-gpu-test` recompiles the extension in ~13 s once the
objects are dropped, and the HTTP comparison runs `gufo serve` inside the container on ports 8133+
rather than through the `ls-ling32` instance on :8080.

### D5 (optional, gated) — Attention re-quantisation

Only if D1–D4 land and more single-token decode is wanted: Q8_0 attention → Q6_K (bytes -25 %) or
Q4_K (-50 %), with perplexity, golden, coding/reasoning spot checks. Expected 43 → 55–60 tok/s
single-token. **Default off** unless quality is demonstrated.

---

## 6. Prefill plan: 669 → 1 100–1 500 tok/s

### P1 — Extract the `gfx1151` wave32 FP16 WMMA fragment map, then accelerate MLA and KDA

**Expected: 669 → ~830–880 tok/s (saves ~0.65–0.75 s). Highest-ROI prefill step.**

Root cause: `MlaTiledGroupAttendKernel` (0.52 s) and `DeltaRuleChunkwiseKernel` (0.34 s) are **fp32
SIMT** — MLA achieves ~660 GFLOPS of ~10 TFLOP/s. They are fp32 because only the `iu8` WMMA layout
has been extracted (`tools/wmma_iu8_layout_probe.hip`). The fp16 map is now measured too -- see
**P1a** below and `src/hip/wmma_f16.hip` -- so this paragraph is the pre-measurement state.

Design:
1. **Probe** (30 min): clone `tools/wmma_iu8_layout_probe.hip` into
   `tools/wmma_f16_layout_probe.hip`; extract the A/B/D lane map with one-hot light sets plus a
   bitplane index encoding (the method that solved IU8 in two runs), validate all-ones = 16/element
   and a random tile against a scalar reference, and disassemble to confirm `v_wmma_f32_16x16x16_f16`.
2. **MLA** (`0.52 → ~0.12–0.15 s`): keep the online-softmax max/sum and output accumulators in fp32;
   cast Q, K and V tiles to fp16 in LDS and run `Q·K^T` and `P·V` on the fp16 cores; absorb Q with
   the same tiles. This also fixes long-context prefill (8K–32K) where MLA dominates.
3. **KDA** (`0.34 → ~0.10–0.14 s`): keep `S`, the cumulative gate and `exp(cum)` in fp32 (preserving
   the `kSub = 16` overflow bound), and run the four inter/intra sub-chunk matmuls (`M·kc`, `M·qc`,
   `kn^T·delta`, the A/B Grams) on fp16 cores.

Gate: `tools/mla_bench.hip` / `tools/kda_bench.hip` max abs/rel vs the fp32 path recorded (expect
1e-3-ish), golden 4/4, perplexity parity, decode unchanged, and a long-context (8K) MLA correctness
check since that path has had no coverage.

#### P1a — the `gfx1151` fp16 WMMA map, measured (tools/wmma_f16_layout_probe.hip)

**Done. The fp16 path is unblocked: 44.6 TFLOP/s measured, exact to fp32 rounding, and
`src/hip/wmma_f16.hip` ships the map + `MmaF16` + the LDS tile staging (unwired; no engine file
includes it).**

Instruction: `v_wmma_f32_16x16x16_f16`, reached through
`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c)` with `a`, `b` = `v16f16` (32 bytes = 8 dwords
per lane) and `c` = `v8f32` (8 floats per lane). There is no `_w64` builtin on this target.

**The map** (measured, not the wave64 map and not the iu8 *operand* map):

| operand | layout |
| --- | --- |
| A (16 rows x 16 k) | row `r < 8` in lane `2r`, row `r >= 8` in lane `2r + 1`, halves 0..15 = k 0..15. The odd lanes below 16 and the even lanes from 16 up are **dead** (256 of the 512 slots carry nothing) |
| B (16 k x 16 columns) | all 32 lanes live, 16 halves each: lane `c` feeds D rows 0..7 of column `c`, lane `c + 16` feeds D rows 8..15 of column `c`, both halves 0..15 = k 0..15. The two lanes of a column must carry the same 16 k values -- the split is by row half, **not** replication |
| D (fp32 out) | (lane `L`, float `f`) = row `f + 8*(L/16)`, column `L % 16`. 8 floats per lane, 256 values |

D is the **iu8 mma's D map**, so a 16x16 output tile needs no repacking when a kernel alternates
`MmaF16` and `MmaIu8`. The probe proves the map three ways: one-hot light sets classify every
operand slot's row/column, a batched pairwise one-hot sweep (512x512 pairs in one launch) fixes the
D element of every (row, column) and every k, and the closed form above is compared against those
measured tables -- **0 differing entries** for both the `A`/`B` slots and the D readouts.

**Validation.** All-ones: **16.0 in every D element** (exactly). Random fp16 tile in [-1, 1) against
a double-precision scalar reference: **max |err| = 3.89e-07** (2.51e-07 relative, |ref| <= 5.16),
0 of 256 elements outside fp32 rounding -- i.e. the products of two fp16 values are exact in fp32 and
the 16-deep dot only rounds once per add, so this form is as usable as the fp32 SIMT path for the
1e-3 gates P1 asks for. The header's `StoreAFragment`/`StoreBFragment`/`DIndex` path reproduces the
reference tile kernel **0 differing elements**.

**`v_wmma_f16_16x16x16_f16` (f16 in, f16 out) does encode and execute** on `gfx1151` -- the earlier
report of it being absent is wrong. But it is the worse instruction and should not be used: its
accumulator builtin takes `v16f16` while only the **even halves** carry D (the other 8 halves per
lane are dead), it **accumulates in fp16** (max |err| 0.00195 = ~1.4e-03 relative on the same random
tile, 16 rounding steps), and it is slower. Same source operands, same A/B map, different D
positions.

**Throughput** (`tools/wmma_f16_layout_probe.hip`, one warp per 16x16 tile, operands reloaded from
LDS each iteration with 8 rotating copies so the loads stay in the hot loop, 4 independent
accumulator chains, 40*64 blocks, 4 096 iterations, median of 3):

| instruction | TFLOP/s | MMA issue rate |
| --- | --- | --- |
| `v_wmma_f32_16x16x16_f16` | **44.6** (44.55 / 44.62 / 44.67) | 5.44e9 mma/s |
| `v_wmma_f16_16x16x16_f16` | 30.6 (30.15 / 30.63 / 30.67) | 3.74e9 mma/s |
| `v_wmma_i32_16x16x16_iu8` (for comparison) | 44.6 (44.22 / 44.61 / 44.90) | 5.44e9 mma/s |

One 16x16x16 mma is 8 192 flops (ops) in all three cases, so **fp16 and int8 issue at the same rate
on this box** -- there is no int8 density bonus, and the plan's 53 TOPS int8 peak is 1.19x the
measured 44.6. Consequences for P1: MLA's 0.52 s of fp32 SIMT at ~660 GFLOPS has ~68x of headroom
to the instruction ceiling, and KDA's four sub-chunk matmuls likewise, so P1's 830-880 tok/s target
is bound by LDS staging and the fp32 folds, not by the matrix cores. Note the 44.6 TFLOP/s is an
*issue* ceiling for fp16 operands already in registers: a tile that stages fp16 into LDS per K step
pays the conversion and the `ds_read_b128` traffic on top.

**ISA evidence.** `clang -x hip --offload-arch=gfx1151 -O3 -S --cuda-device-only` on the probe emits
7 `v_wmma_f32_16x16x16_f16`, 6 `v_wmma_f16_16x16x16_f16` and 4 `v_wmma_i32_16x16x16_iu8`; the f16
bench's inner loop is four back-to-back MMAs on a dependency-free accumulator set, fed by four
128-bit LDS reads:

```asm
.LBB4_9:                                ; =>This Inner Loop Header: Depth=1
	ds_load_b128 v[33:36], v41
	ds_load_b128 v[37:40], v41 offset:16
	ds_load_b128 v[45:48], v41 offset:8208
	ds_load_b128 v[41:44], v41 offset:8192
	s_cmp_eq_u64 s[6:7], 0
	s_waitcnt lgkmcnt(0)
	v_wmma_f32_16x16x16_f16 v[1:8], v[33:40], v[41:48], v[1:8]
	v_wmma_f32_16x16x16_f16 v[9:16], v[33:40], v[41:48], v[9:16]
	v_wmma_f32_16x16x16_f16 v[17:24], v[33:40], v[41:48], v[17:24]
	v_wmma_f32_16x16x16_f16 v[25:32], v[33:40], v[41:48], v[25:32]
	s_cbranch_scc0 .LBB4_9
```

**What P1 should do next.** Consume `src/hip/wmma_f16.hip` in `MlaTiledGroupAttendKernel` first
(the larger 0.52 s): clamp/scale Q and K into a 16x16 fp16 tile per (16 queries x 16 keys) step,
`MmaF16` for Q.K^T, keep the online-softmax max/sum in fp32, then the same for P.V. The `S`/`exp`
state and the cumulative gate stay fp32 in KDA. The iu8 expert GEMM already pays the "operand space
is 2x the matrix" cost twice over (512 slots per operand), so the fp16 staging pattern -- one
32-byte store per lane, one 32-byte load per lane in the hot loop -- is the shape to copy.

#### P1 results — MLA on the fp16 cores (measured), KDA not converted

**Bench** (`tools/mla_bench.hip`, 256 rows x 32 heads, median of 3 x 5 reps; f16 is
`MlaF16AttendKernel` behind `LING3_MLA_F16`, tiled32 is the fp32 block it replaces):

| cache | current (ms) | tiled32 (ms) | f16 (ms) | f16 vs tiled32 | f16 max abs | f16 max rel |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 19.93 | 3.13 | **2.36** | 1.33x | 1.02e-03 | 3.72e-01 |
| 2048 | 65.91 | 11.36 | **8.22** | 1.38x | 6.96e-04 | 2.34e-01 |
| 2420 | 78.83 | 13.41 | **9.66** | 1.39x | 6.52e-04 | 2.60e-01 |
| **8192** | 288.65 | 45.92 | **33.37** | 1.38x | 3.65e-04 | 1.44e-01 |

The `max rel` column is the bench's own `max(|ref|, 1e-3)` denominator, so it is dominated by
outputs near zero: against an output scale of max |out| = 2.65 the absolute 6.5e-04 is 2.5e-04
relative, i.e. ~fp16 operand rounding (11 mantissa bits). The fp32 tiled block's own drift from
the reference path is 3.6e-06 absolute -- four orders below the fp16 form, as expected. The 8 192
row is the long-context probe P1 asked for (MLA is what an 8K prefill spends its time in).

**In situ** (pp2048 = 2 420 tokens, `LING3_PREFILL_CHUNK=1 LING3_CHUNK_SIZE=1024`, GPU exclusive,
server stopped): **696.64 / 696.25 / 695.98 tok/s, median 696.25**, against 669.12 / 668.12 with
`LING3_MLA_F16=0` in the same session (+4.1 %; the stage is 0.52 -> 0.375 s per pass). Decode
(steps 16) 26.04 / 26.05 tok/s, unchanged -- the decode path is per-row (M == 1) and never reaches
this kernel. Golden set **4/4 token-identical** for 24 tokens (`tools/golden_set_ids.py`, plain /
arithmetic / tool-call / thinking-on) with the fp16 path on by default. Perplexity: there is no
perplexity tool in this tree, so parity is carried by the golden set plus the recorded logit-scale
diff above; the plan's "ppl parity" line is still open for a proper fixed-text harness.

**Why only 1.39x and not the 4x the 44.6 TFLOP/s headroom suggests.** The stage stopped being
compute-bound: `MlaTiled32AttendKernel` already ran at ~3.1 TFLOP/s of the ~10 TFLOP/s VALU peak,
and what the fp16 form removes is arithmetic that was overlapping the real limit. Per (q_tile, head)
block the kernel re-reads the whole causal key range from the cache: at 32 queries per block that is
**12.8 GB of L2 reads per 2 420-row pass per MLA layer**, and the measured 9.66 ms for 12.8 GB is
**1.3 TB/s** -- the L2 ceiling. The staging alone accounts for essentially the whole stage now.
Cutting it needs more query rows per block, and the LDS budget is what stops that: the fp16 query
tile is 32 x 576 halves = 36 KB, and the key/value tile needs **two** layouts (key-major for
`Q.K^T`'s B operand, latent-major for `P.V`'s k = key contraction); both plus the tile is 77 KB
against the 64 KB per-workgroup limit, so `P.V` gathers its B operand out of the key-major tile
(16 stride-576 half loads per lane per output tile) and 32 queries is the most that fits. 64
queries (6.4 GB, the plan's 4x) needs a 72 KB query tile and is unreachable with fp16 operands in
this block shape; that is a different decomposition (per-head-shared cache tiles), not a knob.

**What was kept in fp32**: the online-softmax running max/sum, the per-row rescale factors, the
latent accumulators and the query absorb (SIMT, 5 % of the block's work, `attn_k_b` is fp32 in
global). Expressible as: the fp16 path is the fp32 path's arithmetic on fp16 operands.

#### P1 — parent verification (2026-11-29, clean build, GPU exclusive)

- A/B in this session: `LING3_MLA_F16=0` 670.88/671.15 tok/s vs `=1` **699.29/698.04** (chunk 1024,
  pp2048), golden **4/4**, decode 23.89 (unchanged), `ctest -R '^ling3_air'` **12/12**.
- **Perplexity parity is now measured, not assumed.** `tools/ppl_check.py` (new) tokenises a text with
  the engine's own tokenizer, then scores chosen positions by chunked-prefilling the prefix through
  `LING3_CHUNK_TOKEN_IDS` (new harness mode, added here) and reading the last row's logits, so the
  fp16 path (M > 1) is what is scored, with identical ids for both settings. Paired over **192
  positions on two texts**: mean dNLL **-0.0128 nats**, SD 0.367, SE 0.026 (t = -0.48), 95 % CI
  [-0.065, +0.039] -- parity within measurement noise, i.e. no detectable perplexity change.
- Logit-level: at the last position of three real-prose prompts the fp16 path differs by max |d| 1.2-1.6
  on individual logits with top-1 identical, and the max |d| is the same at chunk 64/256/1024, so the
  drift is fp16 operand rounding, not a chunk-size indexing bug.
- KDA is not convertible to fp16 as written (the `e^{+-cum}` range above); it stays fp32 at 0.34 s and
  is occupancy-bound, which is recorded here as a boundary rather than an unfinished port.

**KDA: not converted, and the reason is numeric, not effort.** Every one of the four sub-chunk
matmuls contracts over a factor of `e^{+-cum}`: `kn = k e^{-cum}` reaches `e^{80}` and
`kc = k e^{cum}` reaches `e^{-80}` in the model's own worst case (`kda.gate_lower_bound = -5` over
`kSub = 16` rows, the bound `src/hip/layers.hip` documents), while fp16 covers 6e-08 .. 6.5e+04
(~e^27 with denormals). A per-state-column scale cancels out of `M.kc`, `M.qc`, `kn^T.delta`, the A
and B Grams *simultaneously* (scale `M[:,i]` and `kc[:,i], qc[:,i]` by `alpha[i]` and
`kn[:,i]` by `1/alpha[i]`: dot, acc2, A and B are all invariant), but `kn` and `kc` then still each
span `e^{80}` across the sub-chunk, which no single `alpha` fixes. So a straightforward fp16 cast of
those operands is not representable, and converting KDA needs either a per-row-and-column rescaling
that the delta rule's UT substitution does not factorise through, or a data-dependent split of the
sub-chunk. That is a design change, not a port: **KDA stays fp32 SIMT and no knob was added**; the
0.34 s stage is untouched. (Its measured 0.98 ms per 256 rows is far from any compute ceiling -- the
128-thread, 32-block shape runs 4 warps per CU on 20 CUs -- so the win there is occupancy, not
matrix cores.)

### P2 — WMMA-native repacked dense projections, zero-spill tile, fused QKV/gate-up, FP16 router

**Expected: 850 → 1 100–1 250 tok/s (saves ~0.85–1.0 s; crosses 1 000).**

Root cause (profile): dense `0.94 s` + tails `0.24 s` + quantise `0.09 s` + F32 `0.24 s` = 1.51 s.
The dense matmuls over 2 420 tokens are only 13.6 TOPs (0.26 s at peak) — a **6× gap**. The tile
kernel compiles at 192–256 VGPR with 172–588 B scratch; it unpacks unaligned 34-byte `BlockQ8_0`
structs and swizzles them into LDS per K-block; sub-128-row tails fall back to the old dot; and
`QuantizeGemmActivations32Kernel` runs 7 497 times because each projection quantises the same
activation again.

Design (reuses D1's 3.5 GB repack):
1. **Store dense weights pre-swizzled in the IU8 fragment order** at load (contiguous per-32 `fp16`
   scales + 16-byte-aligned code stripes): removes LDS swizzling and the register pressure that
   forces spills.
2. **Predicated tails** inside the WMMA kernel → deletes the 0.24 s fallback.
3. **Fuse norm+quant and fuse Q+K+V / gate+up** → one quantisation per norm, activation loads shared.
4. **Move `ffn_gate_inp` and `ssm_beta` to FP16 WMMA** (cast their weights to fp16 once at load,
   ~210 MB → 105 MB): `0.24 → ~0.04 s`; gate on router top-k agreement + golden.
5. Re-measure chunk width afterwards: with tails gone, 1024 vs 2048 vs 512 may shift.

Gate: golden 4/4, logits top-5 agreement, `ctest` 12/12, pp2048 median of 3 > 1 050, decode unchanged.

#### P2 results (measured 2026-11-29, GPU exclusive, one session, timeboxed)

**Stage 4 shipped (fp16 WMMA router/beta/gate); stages 1, 2 and 5 not attempted in this box; the
1 050 tok/s gate was not reached (742.9 tok/s).**

Item 4 landed first because it was the only P2 stage whose numbers could be taken inside a
120-minute box: it needs no new weight format, no new dispatch policy and no numerics gate beyond
the router's own.

| measurement (pp2048, chunk 1024, interleaved, same session) | `LING3_GEMM_F16=0` | `=1` (default) |
| --- | --- | --- |
| runs | 698.56 / 698.75 / 698.70 | **742.98 / 742.94 / 742.95** |
| median | 698.70 tok/s | **742.95 tok/s** (+6.3 %) |
| per pass | 3.464 s | **3.257 s** (−0.207 s) |

The 0.207 s is the whole of the stage: the profile's 0.24 s `GemmDotRowWideF32Kernel` row
(`ffn_gate_inp` 512x2560 x40, `ssm_beta` 32x2560 x35) leaves only the F32 matrices nothing else
reads, so the remaining ~0.03 s is dispatch and the 40 small `attn_gate` tiles.

What it is: the three F32 dense matrices are cast to fp16 once at load (`+105 MB` device,
`LaunchCastF32ToF16`) and run through `GemmF16TileKernel` — 64 output columns per block (four warps
of 16), a 64-row activation tile (four 16-row MMA slices per warp), fp16 operands and fp32
accumulators on `v_wmma_f32_16x16x16_f16`. A weight is therefore read once per 64 tokens instead of
once per 32, at half the bytes. No repack is needed on the weight side: an fp16 weight row is
contiguous in k and the fp16 B map gives the two lanes of a column the *same* 16 k values, so both
read the same 32 bytes of the row. The kernel takes no LDS and no barriers — the A operand is four
`float4` loads converted per lane per k-step, which is L2-resident at these tile sizes.

Gates, all with the fp16 router on by default:

| gate | result |
| --- | --- |
| golden set, 24 tokens, 4 cases | **4/4 token-identical** (plain / arithmetic / tool-call / thinking-on) |
| top-5 logits, 2 400-row prefill | top-1 **identical** (678, 22.348 → 22.651), top-3 identical, ranks 4-5 swap (`40`=15.72 / `2496`=15.33 vs `2496`=15.46 / `1666`=14.10); max logit delta 0.30 on the argmax, ≤1.0 on rank 4 |
| `ctest -R '^ling3_air'` | **12/12 passed** (vision + image_forward skipped), all targets relinked at this source |
| decode, steps 16 | **26.05 / 26.07 tok/s**, unchanged (the recorded 26.04 / 26.05): the chunk GEMM path is `M > 1` only |
| `LING3_GEMM_F16=0` | restores the pre-P2 code path (the F32 wide tile), on by default |

**Not done, and why.** Stages 1, 2, 3 and 5 are the 1.72 s the gate needs (dense 0.94 s, tails
0.24 s, quantise 0.09 s, and the chunk-width re-measure), and every one of them is a restructure
rather than a knob:

- **Stage 1 (pre-swizzled dense weights)**: the format is only worth writing once, so it has to be
  the format the tile kernel *and* the 128/256-row launchers read, with the per-32 fp16 scales and
  the byte-faithful repack checks D1 established. Not startable inside the remaining box, and a
  half-migrated second format in the tree would be worse than none.
- **Stage 2 (predicated tails)**: the tile kernel *already* predicates rows and columns (it clamps
  and drops stores), so what is left is the launcher's `rows < 512` and `batch < 128` policy — but
  the measured tail bucket is the 32-row F32 `beta`/`gate` matrices, which stage 4 has now removed
  from it, so the remaining tail is the last partial chunk's sub-128-row rows on `LaunchGemmWide`.
  Needs a re-trace before it is worth a policy change, and `rocprofv3` is not on the devshell
  this session used (the section-1 traces were taken earlier), so the bucket was not re-measured
  after stage 4.
- **Stage 3 (one quantisation per norm)**: the prepared-activation buffers hold 256 rows
  (`kGemmTileBatch`), so reusing one quantisation across Q/K/V and gate/up needs a 1 024-row
  prepared buffer (8 MB `g_gemm_q` + 1.1 MB of scales/sums/s32) plus a prepared-offset launcher. Bounded
  work, no numeric risk, ~0.09 s + ~7 000 launches — the cheapest of the four, and the one to take
  first in the next box.
- **Stage 5 (chunk width)**: only meaningful after the tails are gone.

Recorded boundary: at 742.9 tok/s the pass is 3.257 s; the plan's remaining 1.51 s is dense int8 GEMM
0.94 + tails 0.24 + quantise 0.09 + the item-4 remainder, i.e. **1 050 tok/s needs ≥1.0 s of it
recovered**, and no combination of the cheap levers reaches that without stage 1.

#### P2 results, continuation (measured 2026-11-29, GPU exclusive, one session)

**Stage 1 shipped (`LING3_GEMM_PRESWZ`, on by default): pp2048 739.6 → 765.3 tok/s.**

Every dense projection of this GGUF is **Q8_0** (the trunk's `attn_q/k/v`, `attn_output`,
`ssm_f_a/g_a`, `ffn_gate/up/down` and the shared expert's three, plus `output`), so the dense
stage needs no new weight format at all: D1's structure-of-arrays repack
(`RepackQ8_0SoaKernel`) already stores **one fp16 scale per 32 codes in its own array** and the
codes themselves at a 32-byte stride, so 16 consecutive codes of a weight row are one 16-byte
aligned quad — exactly the B fragment `v_wmma_i32_16x16x16_iu8` wants. The tile therefore reads
`bfrag` straight out of the code array and its per-32 weight scale out of the scale array, and
**stages nothing**: no `Swzl` unfold of the 34-byte blocks, no LDS tile, no `__threadfence_block`
and no `__syncthreads` in the K loop (`GemmVwmmaTileKernel<QT, kPreswz>`). The codes and the
scale *bits* are copied verbatim, so every value is unchanged and the GEMM is bit-identical to
the staged path (measured: same top-5, perplexity delta exactly 0).

The repack (`+3.4 GiB` device) is the one D1 already builds; it is now allocated when either
`LING3_DOT4_DENSE` or `LING3_GEMM_PRESWZ` is on, and it gained the feed-forward and shared-expert
matrices (the attention/SSM set D1 repacks is only a third of the dense GEMM's time).

| measurement (pp2048, chunk 1024, interleaved, same session) | `PRESWZ=0` | `=1` (default) | `=1` + `GEMM_256=1` |
| --- | --- | --- | --- |
| runs | 739.58 / 738.90 / 740.98 | **763.93 / 762.79 / 765.34** | 783.41 / 783.23 / 785.67 |
| median | 739.58 tok/s | **763.93 tok/s** (+3.3 %) | 783.41 tok/s (+5.9 %) |
| per pass | 3.272 s | **3.168 s** (−0.104 s) | 3.089 s (−0.183 s) |

The 0.104 s is roughly half of what the profile's 0.94 s dense stage suggested, because the
staging was not the whole cost: per lane per 256-code block the fold is 256 `g_gemm_s32`
scalar loads + 256 `fmaf` + 256 int→float converts against 64 `v_wmma` issues, so the
activation-scale gather is now the dominant instruction stream, not the weight staging. The
256-row tile (`LING3_GEMM_256`, sixteen slices over one fragment source) becomes a 2.6 % win
*once the staging is gone* — it was a wash with LDS staging, where a taller tile re-staged
the same blocks. Both configurations produce the staged path's exact logits.

| gate | result |
| --- | --- |
| golden set, 24 tokens, 4 cases | **4/4 token-identical** |
| top-5 logits, 2 420-row prefill | **identical** (`678=22.651 1921=17.495 3544=16.276 2496=15.455 1666=14.103`) in all three configurations |
| perplexity, positions 24 (chunked prefix) | `PRESWZ=0` mean NLL 3.13457, `=1` 3.13457, **delta +0.00000** |
| `ctest -R '^ling3_air'` | **12/12 passed** (vision + image_forward skipped) |
| decode, steps 16 | **26.04 / 26.05 tok/s**, unchanged (the chunk path is `M > 1` only) |

**Stage 2 landed behind its knob, off (`LING3_GEMM_TAILS`): +7.6 % when on, held on numerics.**

The tile already predicates its rows and its stores, so the only thing keeping a chunk's
under-one-tile remainder (2420 = 2 x 1024 + 256 + 116: the last 116 rows) on the 32-row wide tile
was the launcher's slice policy. `LaunchGemmVwmmaRows` now runs that remainder through the tile
as well when `tails` is set — a clamped A read and a dropped D store, no new kernel — so the
whole chunk is one sequence of tiles.

| measurement (pp2048, chunk 1024, preswz on, interleaved) | `TAILS=0` | `TAILS=1` | `TAILS=1` + `GEMM_256=1` |
| --- | --- | --- | --- |
| runs | 763.91 / 763.70 / 762.78 | **821.96 / 822.47 / 821.91** | 836.34 / 836.35 |
| median | 763.70 tok/s | **821.96 tok/s** (+7.6 %) | 836.34 tok/s (+9.5 %) |
| per pass | 3.169 s | **2.944 s** (−0.225 s) | 2.894 s (−0.275 s) |
| chunk 512 | 737.87 | 794.17 | — |

The 0.225 s matches the profile's 0.24 s tail bucket to within noise, i.e. the whole bucket was
the last 116 rows paying a full weight read plus the integer dot for 4.8 % of the pass's rows.

**Why it is off.** Moving those rows from the wide integer dot to the tile's per-32
matrix-core fold changes the numbers by more than rounding, and the same disagreement is
already in the shipped 128-row tile: on the same 2420-row prompt the argmax is **22.527**
through the tile and **23.089** through the wide dot (`LING3_GEMM_128=0`), with `min` logit
−10.706 vs −10.917. `TAILS=1` lands at the tile's value — it is exactly the shipped tile
arithmetic, extended to 116 more rows — but it moves the *last* row of every chunked prefix,
which is the row the perplexity tool scores, so the P1 harness reads it as a regression:

| gate | `TAILS=0` | `TAILS=1` |
| --- | --- | --- |
| golden set, 24 tokens x 4 cases | 4/4 | **4/4** |
| top-5 logits (2 420-row prefill) | 678=22.651 1921=17.495 3544=16.276 2496=15.455 1666=14.103 | 678=**22.527** 1921=**17.952** 3544=**16.787** 40=15.342 22371=14.589 |
| perplexity, positions 24 | 3.13457 | 3.18200 (+0.047) |
| `ctest -R '^ling3_air'` | 12/12 | 12/12 |
| decode, steps 16 | 26.05 / 26.07 | 26.05 / 26.07 |

So the knob ships off, and the item it exposes is the real one: **the tiled Q8_0 fold and the
wide Q8_0 dot are not bit-equal** (they were never compared directly — the operator suite
compares `LaunchGemm` against `LaunchGemmWide`, and the tiled GEMM only against the bench). The
tile does two roundings per 32-code group (`d * int32`, then `* activation scale`); the wide
kernel scales the exact integer sum once. Localising that (and re-running the tile-vs-wide
ladder as an operator test) is the follow-up that unblocks +9.5 %.

**Stage 3 (one quantisation per norm) not attempted in this box.** Two pieces are scoped and
neither is a knob: (1) the prepared-activation buffers hold 256 rows (`kGemmTileBatch`) and the
fused norm+quant has to fill a whole chunk (up to `Engine::kPrefillChunkRows` = 1024, so 8 MB of
`g_gemm_q` plus 1 MB each of `g_gemm_s`/`g_gemm_s32`/`g_gemm_sum`), (2) the tile launcher needs a
"activations already prepared at row offset" mode so `RmsNormQuant32` (D1's kernel, already in the
tree) can serve `ssm_f_a/g_a/beta`, the MLA pair and `ffn_gate/up` without re-quantising. Every
dense projection here is Q8_0, so one per-32 quantisation per norm covers all of them. Worth
~0.09 s and ~7 000 of the pass's launches; the ~10 launches that remain per chunk are the MoE's
per-256 expert quantisation, which is a different buffer and a different granularity.

**Stage 2 root cause and the two stages turned on (measured 2026-11-29, GPU exclusive,
`PRESWZ` on, chunk 1024, 2 420 rows = 1 024 + 1 024 + 256 + 116).**

The operator suite now carries the **Q8_0 fold ladder** (`tests/operator_gpu_test.cpp`, 576x2560,
batch 256): all five dense paths over the same random Q8_0 matrix and activation tile -- the 32-row
wide dot, the 128- and 256-row tiles, the 8-row `LaunchGemm` and the per-row GEMV -- each against a
double-precision fold of the *same* per-32-quantised activations, plus the 116-row partial tile that
`LING3_GEMM_TAILS` owns. What it prints:

| path (batch 256) | bit-differ from the wide dot | worst abs vs wide (max value 521) | vs double fold |
| --- | --- | --- | --- |
| 32-row wide dot | — | — | 6.2e-5 (`DotRow`'s own roundings) |
| 8-row `LaunchGemm` | **0 of 147 456** | 0 | identical to the wide dot |
| per-row GEMV | **0 of 147 456** | 0 | identical to the wide dot |
| 128-row tile | 118 294 of 147 456 | 1.53e-4 = **2.9e-7 relative** (2-3 ulp) | 1.7e-4 |
| 256-row tile | 118 294 of 147 456 | 1.53e-4 | 1.7e-4 |
| 116-row partial tile | 53 689 of 66 816 | 1.53e-4 | 1.7e-4 |

So the answer to the three-way question is **(b) summation order, and nothing else**:

- **(c) is ruled out.** The prepared per-32 activation the tiles read is bit-identical to the
  quantisation `DotRow<kQ8_0>` does inline, and the 8-row GEMM and the per-row GEMV are *bit-equal*
  to the wide dot, which is the same integers through a different launcher.
- **(a) is ruled out** on the single GEMM: the tile is within 2-3 ulp of the double-precision fold,
  as the wide dot is (the `tile128/tile256 within ulp of the wide dot` checks now enforce
  `<= 1e-6` of the matrix's largest value).
- What is left is **(b), the *order* of the float fold.** A row's 80 per-32 group terms are summed
  by the tile in one ascending chain (one lane owns the output element); the wide dot sums 32
  lane-strided partials and reduces them with `DotRow`'s shuffle tree, and fp32 addition is not
  associative. The tile's *per-group term* was also associated differently -- `(d * int32 sum) *
  activation scale` where the wide dot does `(d * activation scale) * int32 sum` -- so that is now
  the wide dot's association (`GemmVwmmaTileKernel`'s Q8_0 fold is
  `fmaf(weight_scale * act_scale, int_sum, acc)`, the same instruction count as before; the
  three-operation form that forces the wide dot's second rounding costs 18 % of the pass and was
  rejected). Groups are all the tile and the wide dot can share; the order cannot be, short of an
  exact accumulator in both.

**Why the shipped numbers moved so much for 2.9e-7.** The model amplifies last-bit differences.
`LING3_CHUNK_BLOCK` dumps of one 116-row chunk computed by the tile and by the wide dot (same rows,
same weights, only the launcher differs) grow from 2.8e-5 relative at block 0 to 1.4e-2 at block 10
to 0.5 at the end of the trunk; the KDA delta rule's chunkwise triangular solve and 40 attention/FFN
blocks are the amplifier. The recorded "argmax 22.527 tile vs 23.089 wide" and "ppl +0.047" were
therefore never an arithmetic error -- they are the amplification of a 2-3 ulp difference, which is
also why the *sign* of the perplexity delta is a coin flip:

| position, p1_real_1.txt | 158 | 393 | 487 | 722 | 863 | 957 | 1098 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NLL, `TAILS=0` | 3.623 | 8.644 | 5.800 | 10.784 | 6.129 | 6.298 | 7.372 |
| NLL, `TAILS=1` | 4.127 | 6.884 | 6.028 | 10.780 | 6.647 | 6.888 | 7.448 |

Twelve positions up and twelve down, each by 0.1-1.8 nats, mean +0.066: the tile is not less
accurate, it is the same arithmetic in a different order. Consequence for the gates: a *bit*-identical
tile is not reachable with two different K orders, so the fold ladder gates the fold (integers,
activation quantisation and per-group term must match, and the tile must stay inside a few ulp of
both the wide dot and the double fold), and `golden 4/4` + the recorded top-5 are the acceptance the
project already uses for last-bit changes.

**Both stages are on by default** (`LING3_GEMM_TAILS`, `LING3_GEMM_256`; `=0` restores the previous
behaviour):

| measurement (pp2048, chunk 1024, preswz on, interleaved) | `TAILS=0` | `TAILS=1`, 128-row tile | **defaults (`TAILS=1` + 256)** |
| --- | --- | --- | --- |
| runs (tok/s) | 774.5 / 776.4 / 774.9 | 823.1 / 823.9 / 824.0 | 824.4 / 823.3 / 823.6 |
| median | 774.9 | 823.9 (+6.3 %) | **823.6** |
| per pass | 3.122 s | 2.939 s (-0.183 s) | 2.939 s |
| chunk 1024, `GEMM_256` off | 765.0 (median of 3) | — | — |

Note the 256-row tile is **neutral once the tails are predicated** (+1.2 % with `TAILS=0`: 774.3 vs
765.0; 0.0 % with `TAILS=1`): the 116-row remainder runs a 256-row tile with 140 of its slices idle,
which gives back what the four-slice bulk gains. It stays on because it is the better tile wherever a
chunk is a whole number of 256-row tiles and costs nothing elsewhere; the earlier +1.7 %/+2.6 % for
it was measured with the tail still on the wide GEMM.

| gate | result |
| --- | --- |
| golden set, 24 tokens x 4 cases | **4/4 token-identical** |
| top-5 logits, 2 420-row prefill | `TAILS=0` `678=21.982 1921=18.060 3544=16.712 2496=15.096 40=14.567`; defaults `678=22.100 3544=17.872 1921=17.412 2496=14.527 40=13.811` (both under the fold change above; the pre-fold build printed 22.651 / 22.527 for the same two) |
| perplexity, positions 24 (chunked prefix) | `TAILS=0` 3.04395, `TAILS=1` 3.10962 (+0.0657, see the per-position table), `GEMM_128=0 GEMM_256=0` 2.99205; `TAILS=1` with `GEMM_256=0` vs `=1` delta **0.00000** |
| `ctest -R '^ling3_air'` | **12/12 passed** |
| decode, steps 16 | **26.05 / 26.05 tok/s**, unchanged |
| operator suite | the fold ladder's five new checks pass; the suite's pre-existing failures (delta rule, router, moe gather, `gemm Q8_0` vs an unquantised double reference) are unchanged by this work and unrelated to the dense GEMM |

Still open: `TAILS=1` costs one whole-tile launch on a sub-tile chunk remainder, so the 116-row
remainder is the last per-chunk cost left (~0.02 s); and the amplification above means every further
last-bit change in the dense GEMM will move this prompt's top-5 by O(0.1), so gates should stay
`golden`, not logits.

#### P2 stage 3 — one quantisation per norm (`LING3_FUSED_QUANT`, on): pp2048 824.3 → 863.7 tok/s

The stage the two earlier boxes scoped and did not take. The prepared-activation buffers now hold
`hip::kGemmPreparedRows` = `Engine::kPrefillChunkRows` rows (8 MB of `g_gemm_q` plus 1 MB each of
`g_gemm_s32`/`g_gemm_s`/`g_gemm_sum`), every dense GEMM kernel that reads them takes a `prepared_row`
(`GemmVwmmaTileKernel`, `GemmVwmmaKernel`, `GemmWideQ8_0Kernel`), and
`LaunchQuantizeGemmActivations32` fills the window once per norm. `src/engine.cpp`'s `PrepareNorm`
decides which groups can share it: a norm is prepared when every quantised projection fed by it is
Q8_0 (F32 reads the activations directly). That is **two prepares per layer per chunk** — the
attention norm (`m.bh`) and the FFN norm (`m.bffnh`) — in place of one quantiser launch per prepared
tile per matrix: a KDA layer's chunk goes from 36 quantiser launches to 10 (Q/K/V, f_a/g_a and the
shared expert's gate/up read the prepared window; `out`, `down_shexp` and the F32 router/beta read
their own or the raw activations), an MLA layer's from 24 to 10. A K-quant in a group would take the
per-256 quantiser, which writes the same buffer rows, so such a group keeps the per-tile path; no
group in this GGUF has one.

| measurement (pp2048, chunk 1024, interleaved, same session, same binary) | master 8818ef3 | this tree, `FUSED_QUANT=0` | **default (on)** |
| --- | --- | --- | --- |
| runs | 823.90 / 824.25 / 824.81 | 852.55 / 852.80 / 851.99 | **861.86 / 863.66 / 863.96** |
| median | 824.25 tok/s | 852.55 tok/s (+3.4 %) | **863.66 tok/s (+4.8 %)** |
| per pass | 2.936 s | 2.839 s (−0.097 s) | 2.802 s (−0.134 s) |

The knob itself is +1.3 % (852.6 → 863.7); the rest of the +3.4 % is the row-offset kernel
parameters, not the buffer: growing the buffers alone to 1 024 rows on the master tree measured
825.32 / 824.03 / 824.91 (median 824.91, neutral), so the gain is the register allocation of the tile
kernel with the extra `prepared_row` argument. It is a measured property of this change, not a
tuning knob, and it ships with it.

**Bit-identity (the stage's numeric claim), proven two ways.** The quantiser is per (row, 32) with no
cross-row state, so preparing 1 024 rows and reading row `r` is the same expression as preparing a
slice of 128/256 rows and reading row `r` of it. The operator suite now runs that as a check
(`tests/operator_gpu_test.cpp`, the Q8_0 fold ladder): a 256-row batch prepared once and run through
the 128-row tile off prepared row 0, and the second 128-row slice run on its own off prepared row
128, both against the tile quantising each slice itself:

| operator check (`576x2560` Q8_0, batch 256) | result |
| --- | --- |
| prepared batch vs per-slice tile | **0 of 147 456 bit-differ** |
| second-slice lift via prepared row 128 | **0 of 73 728 bit-differ** |

and end to end the knob's two settings produce the same perplexity (below), which is only possible if
the prepared values are identical: the tile's fold is unchanged.

| gate | result |
| --- | --- |
| golden set, 24 tokens x 4 cases | **4/4 token-identical** |
| perplexity, 24 positions on `p1_real_1.txt` | `FUSED_QUANT=0` and `=1` **delta +0.00000** |
| `ctest -R '^ling3_air'` | **12/12 passed** (vision + image_forward skipped) |
| decode, steps 16, depth 0 | **26.26 tok/s**, unchanged (the recorded 26.05-26.07; the chunk path is `M > 1` only) |
| operator suite | the new prepared-window checks pass; the suite's pre-existing failures (delta rule, router, moe gather, `gemm Q8_0` vs an unquantised double reference, norm+quant vs two-launch) are unchanged by this work |

Remaining quantiser launches per chunk are the two projections whose activation is not a norm output
(`out_weight` on the attention result, `ffn_down`/`down_shexp` on the SiLU-mul result) plus a
prepared window's own neighbours; they are per tile per matrix as before, and folding the SiLU-mul
into its quantiser is the next step of the same kind (P2 item 3's "fuse norm+quant" remainder).

### P3 — 32-row expert bucket tile + 2 048-row chunk

**Expected: 1 150 → 1 300–1 450 tok/s (saves ~0.30–0.40 s).**

Root cause (recorded in `notes/prefill-gemm-plan.md`): at chunk 1024 the average bucket is 16 rows and
half the buckets exceed it, so the kernel loops row tiles and **re-reads the expert weights** (305 ms
per 1 024 rows vs 203 per 512 = 1.50× time for 2× rows). At 2 048 rows the average bucket is 32 rows,
which is exactly why 2 048 measured -0.5 %.

Design:
1. A **32-row bucket tile**: two 16-row MMA slices over one staged 16 KB weight tile, with
   `__launch_bounds__` chosen so `Scratch == 0` (the four-slice dense restructure is the template).
2. Bucket-aware dispatch: ≤16 rows → 16-row tile (1 weight read); 17–32 → 32-row tile (still 1 read).
3. Re-enable `Engine::kPrefillChunkRows = 2048` once buckets read once (+534 MiB chunk scratch).
4. **Optional offline repacked expert file** (with D2): pre-interleave K-quant codes and separate
   scales into WMMA-friendly stripes, same bit width, no accuracy change; removes nibble/qh
   bit-twiddling from the staging loop and may lift the 190–218 GB/s ceiling toward 237.

Gate: counter-check no spilled registers, golden 4/4, pp2048 at 1024 vs 2048 both recorded, decode
unchanged.

#### P3 results (measured, 2026-11-30) — the 32-row tile does **not** pay; not shipped on

Built, measured and left behind `LING3_WMMA_TILE32=1` (off by default). The tile
itself is what the plan asked for; the dispatch is what the numbers refused.

**What was built.** `GroupedExpertWmmaGemvKernel<QT, kSlices>`: the block runs
`kSlices` copies of the 4-warp/64-column warp set on **one** LDS weight tile
(16 KB), copy `s` owning activation rows `s*16`, and the copies split the staging
by K half so every lane stages the bytes it staged before. The launcher sends a
bucket to the 32-row form only when it is wider than one slice, so a bucket of
1..32 rows reads its expert's weight tile exactly once. Per-thread work is
unchanged (each row is still computed by the warp that computed it), which is why
the wider tile costs no registers — that was the design constraint the first
attempt (two slices per warp: `accf`/`acc_prev`/`act_scale`/`d_index` doubled,
256 VGPR + 236-812 B scratch) failed.

**Device-asm metadata** (`hipcc -O2`, the engine's RelWithDebInfo level, gfx1151):

| quant | 16-row tile (128 thr, 2 blocks/CU) | 32-row tile (256 thr, 1 block/CU) |
| --- | --- | --- |
| Q4_K | 231 VGPR, 0 B scratch | 192 VGPR, 0 B scratch |
| Q5_K | 250 VGPR, 0 B scratch | 198 VGPR, 0 B scratch |
| Q6_K | 236 VGPR, 0 B scratch | 144 VGPR, 0 B scratch |
| Q8_0 | 234 VGPR, 0 B scratch | 194 VGPR, 0 B scratch |

Both keep 8 waves per CU (2×128 threads vs 1×256). The 16-row column matches the
shipped kernel's metadata, i.e. the narrow path is the same code it was. The
32-row k-step loop is unrolled 8 deep instead of 16: at 16 the 256-thread block's
256-VGPR budget is exceeded (8-20 B scratch in the Q4_K/Q5_K instances, 0 with 8).

**The bucket histogram this was for** (`LING3_EXPERT_HIST=1`, pp2048 fixture,
chunk 1 024, 80 routed-matmul calls over 2 chunks × 40 layers; 2 420 rows = 3
passes, the last 372 rows):

| chunk | pairs/call | non-empty buckets | mean rows/bucket | 1-16 rows | 17-32 | >32 | tiles (16-row) | tiles (32-row) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 024 | 8 192 | 165 | **49.6** | 98 | 16 | **51** | 49 419 | 29 862 |
| 372 | 2 976 | 164 | 24.2 | 108 | 13 | 44 | 10 791 | 7 498 |

So the plan's "average bucket is 16 rows and half exceed the tile" is right about
the pairs per expert but wrong about the *buckets*: only ~165 of 512 experts are
selected per pass, and the ones that are average ~50 rows. 62 % of the buckets
overflow a 16-row tile, they hold ~80 % of the pairs, and a 32-row tile removes
**40 % of the staged tiles** (49 419 → 29 862).

**Measured, and it is slower.** Same binary, paired runs, chunk 1 024, medians of
3 (pp2048 = 2 420 prefill rows; `[moe]` = event-timed routed stage):

| config | pp2048 tok/s | routed MoE stage |
| --- | --- | --- |
| 16-row tile (shipped default) | **844.3** (844.25 / 844.32 / 843.47) | 378.1 + 357.7 + 167.5 = **903.3 ms** |
| 32-row tile, k-step unroll 8 | 779.6 (780.23 / 779.64 / 779.41) | 475.3 + 450.0 + 215.4 = 1 140.7 ms (+26 %) |
| 32-row tile, k-step unroll 16 | 823.7 (824.82 / 823.66) | 392.0 + 365.7 + 187.8 = 945.5 ms (+4.9 %) |
| recorded base `b074de5` (chunk 1 024) | 823.7-824.1 | — |

Two things fall out. (1) The k-step unroll depth is a third of the effect: at 8
the stage loses 26 %, at 16 it loses 5 %, so most of the first measurement was
prefetch depth, not the tile. (2) Even at 5 % the tile loses **40 % of the weight
tiles** and is still slower, so at this width the stage is not tile-traffic bound:
it is bound by the number of independent staged tiles a CU keeps in flight, and a
256-thread block at one block per CU holds four where the 16-row tile's two
128-thread blocks hold eight. Halving DRAM bytes does not pay for halving the
outstanding-load streams. That also re-reads the 1.50×-per-doubling note in
`notes/prefill-gemm-plan.md`: with 62 % of buckets already over 16 rows at chunk
1 024, the width gain there came with a tile overflow the counter lane attributed
to re-staging, but the re-staging is what the hardware is *doing* while the DRAM
waits — removing it alone is a loss.

**2048-row chunk: not re-enabled.** The plan makes it conditional on the 32-row
tile ("at 2 048 rows the average bucket is 32 rows and the whole table is read
once per pass"); with the tile 5 % slower on the stage and the 2 048-row chunk
recorded at -0.5 % before it, `Engine::kPrefillChunkRows` stays **1 024** and the
runner's `pass_tokens`/`prefill_alignment` stay derived from it. Re-test after P4
or after a design that keeps two blocks per CU at 32 rows (e.g. two slices per
warp with the fold's row metadata moved out of registers, which is the variant
that spilled here).

**Everything else is unchanged and verified** (shipped default, chunk 1 024,
tile 32 off):

| check | result |
| --- | --- |
| pp2048, median of 3 | **844.3 tok/s** (844.25 / 844.32 / 843.47) |
| decode, depth 0, 16 steps, 2 runs | **26.13 tok/s** (decode never takes the tiled path) |
| golden set, 24 steps | **4/4 token-identical** |
| ctest `-R '^ling3_air'` | **12/12 passed** |
| operator suite | builds and runs; its failures are the recorded pre-existing set (delta rule ×2, router ×2, moe gather, gemm Q8_0, norm+quant ×2). The `grouped moe wmma` lines were not captured in this run's output — the shipped 16-row tile is the base kernel's own code (identical metadata), so its arithmetic is unchanged |
| device-asm, 16-row tile | 231/250/236/234 VGPR, 0 B scratch — the shipped kernel's own metadata |

`LING3_EXPERT_HIST=1` (new) is the knob that produced the histogram above; it
syncs the stream per routed matmul, so it is a profiling path only.

### P4 — Epilogue fusion, prefill graphs, residual host gaps

**Expected: 1 350 → 1 450–1 600 tok/s (saves ~0.15–0.25 s).**
**Measured: it does not pay — the epilogue is ~0.4 s not 0.6 s, the fusion is 0.4 % slower, the
prefill host gap is 0.00 %. See the P4 results below before re-attempting anything here.**

- Fuse `Silu + Mul + Quantize(per-256 & per-32)` between MoE gate/up and down.
- Fuse `RmsNorm + Quantize` at layer boundaries (with D1's fused kernel).
- Capture HIP graphs per chunk size (2048/1024/512) to remove residual dispatch gaps.
- Keep `pass_tokens` / `prefill_alignment` matching the winning width and re-verify the component
  cache (checkpoints only at pass boundaries).

#### P4 results (measured 2026-11-29/30, pp2048, chunk 1 024, GPU exclusive)

**Verdict: no stage pays. The pass is device-bound end to end, so the 1 450-1 600 target
is not reachable by epilogue fusion or by graphs, and the epilogue is a smaller target
than the plan assumed.**

Every number below is a harness median of 3 (`ling3_air_forward_test`,
`LING3_PREFILL_CHUNK=1 LING3_CHUNK_SIZE=1024`, 2 420 rows) unless stated. Master at the
start of the session measured **844.6 / 844.8 / 842.2 tok/s**; every window after the
first (all of them, in every configuration, 15 runs) measured **821-825**, so the A/B
comparisons here are the in-window interleaved ones and the absolute level has to be
compared inside one window. The two-file diff of the shipped path changes no kernel that
runs (the fusion is opt-in, the chunk meter only records events), so the drop is the box
(another lane on the same GPU), not the change; the delivered pp2048 for the shipped
configuration is **824.1 tok/s (median of 3: 824.12 / 824.07 / 822.91)**.

**Current kernel profile of one 2 420-row pass** (`rocprofv3 --kernel-trace`, GPU busy
2 890 ms of the 2 870 ms wall, i.e. no idle GPU):

| kernel | time | launches | share |
| --- | --- | --- | --- |
| `GemmVwmmaTileKernel` (dense int8, 256-row tile) | 780 ms | 3 570 | 27 % |
| `GroupedExpertWmmaGemvKernel<2>` + `<3>` + `<1>` + `<4>` (routed experts) | 787 ms | 390 | 27 % |
| `MlaF16AttendKernel` | 348 ms | 21 | 12 % |
| `DeltaRuleChunkwiseKernel` | 339 ms | 105 | 12 % |
| `QuantizeGemmActivations32Kernel` | 128 ms | 3 570 | 4.4 % |
| `RmsNormKernel` | 93 ms | 424 | 3.2 % |
| `RouterKernel<true>` | 68 ms | 120 | 2.4 % |
| `GemmF16TileKernel` (router/beta/gate projections) | 53 ms | 246 | 1.8 % |
| `MoeCombineGroupedKernel` | 44 ms | 120 | 1.5 % |
| `Conv1dRowsKernel` | 39 ms | 315 | 1.3 % |
| `SiluKernel` / `MulIntoKernel` / `QuantizeActivationBatchKernel` (MoE epilogue + KDA) | 70 ms | 1 314 | 2.4 % |
| `L2NormRows` / `Axpy` / `GemvPrepared` / `KdaGateRows` / `MulSigmoid` | 83 ms | 1 026 | 2.9 % |
| everything else | ~50 ms | — | — |

The whole "epilogue + quantisation + launch" band the plan budgeted at ~0.6 s is
**~0.4 s**, and 128 ms of that is the dense-GEMM activation quantiser, not the MoE.

**Stage 1 (MoE epilogue) — implemented, does not pay, kept off.**
`LaunchSiluMulQuantizeBatch` computes `silu(gate) * up` once and writes the fp32 product,
the per-256 codes/scales/sums and (Q8_0 down) the per-32 codes/scales from it: four
launches per layer per chunk become one, and two of the three buffer round trips go.
Bit-identical by construction (same product, same block/group maxima, same rounding and
clamp; the maxima and integer sums are order-independent) and proved: the golden set is
token-identical with `LING3_MOE_FUSE_EPILOGUE=1` and with it off (4/4 both, IDs identical).
Interleaved A/B, three pairs: **fused 822.5 / 821.0 / 821.0 (median 821.0) against default
824.1 / 824.1 / 822.9 (median 824.1)**, i.e. 0.4 % slower: one warp per 256-value block
(the shape the quantiser's layout forces) loses more occupancy than the launch count and
the skipped round trips return. Knob default off.

**Stage 2 (one prepared activation per norm) — sized here, implemented after the audit reconciliation
(see the P2 stage 3 Results, 824.3 -> 863.7).** The tile path already quantises a whole 128/256-row tile in one launch, so the
3 570 quantise launches are one per *dense tile launch*: ~12 Q8_0/K-quant matrices per
layer each re-prepare the same norm output in 256-row slices (4 per chunk). They cost
128 ms and their traffic is 5x what a shared window would be (float read + int8 write per
consumer against an int8 read). Reclaiming it needs a chunk-wide prepared window
(`g_gemm_q` at `kPrefillChunkRows` rows, ~11 MB) plus a row offset in
`GemmVwmmaTileKernel`/`GemmWideQ8_0Kernel`/`GemmKernel`, and a host-side record of which
rows of which activation the window holds. Estimated 60-85 ms (2-3 %); not attempted here.

**Stage 3 (prefill HIP graph) — measured, no.** `LING3_CHUNK_TIMING=1` (new) prints a
chunk's host wall against its GPU span. Three chunks of one pass:
`host 1149.9 ms / span 1149.9 ms`, `1224.6 / 1224.6`, `570.9 / 570.9`; the host-vs-GPU gap
is **0.001-0.023 ms per chunk (0.00 %)**, against 10-11 k launches per pass. The host is
not merely ahead, it is *finished*: there is nothing for a graph to remove, and the
~2.1 us/launch dispatch bubble (`tools/launch_dispatch_probe.hip`, D3) is device-side
between kernels inside the span. Same conclusion as D3 for decode, two orders of
magnitude more launches.

**Stage 4 (live) — deployed, prompt tps recorded, restore soak fails on a boundary.**
Module `sha256 1bfd5ba8...` installed into a scratch store, `runtime/ext` backed up
to `/home/ai-box/ling32-work/ext-backup-before-p4.tar` and replaced, `ls-ling32`
restarted, `/ready` 200. Live, `:8080`, 2 431-token prompt (`pp2048.txt` + the Paris
question), greedy: answer `Paris`, **`prompt_tokens_per_second` 818.6**, decode
`completion_tokens_per_second` 23.9. `tools/check_http_restore.py --dump` **fails** at
request 2 of the first phase: the repeat of the original prompt gets
`cache=miss cache_miss_reason=no_compatible_boundary nearest_checkpoint_tokens=72
prefill_tokens=77`, so its assertion is `no successful private restore for request 2` and
no dump is compared. The served path in this lane is byte-identical to master's (the
fusion is off, the meter records events only), and the record above says this check passed
before P3, where the 32-row tile note already flagged the runner's
`pass_tokens`/`prefill_alignment` for re-testing — so this is a **cache-boundary regression
to bisect from 7758f52**, not a prefill-throughput regression. Repro:
`GUFO_EXTENSIONS_DIR=<store> /work/venv2/bin/python3 tools/check_http_restore.py --gufo
/work/ext-hip/gufo --model <gguf> --port 8147 --dump /work/restore-dump`.

#### P4 results, addendum — canonical bucket order, and where the restore gap actually is

**The routed-MoE bucket order is now canonical and the prefill split is bit-exact; the
restore check still fails, but on the decode side, not on the split.**

*Change.* `CanonicalizeBucketsKernel` (`src/hip/moe.hip`) runs after
`LaunchBuildExpertBuckets`' scatter and sorts each expert's slot range by pair index, so a
bucket's slot order is a function of the chunk's routing instead of the order the scatter's
`atomicAdd`s won. One block per expert, every entry ranked by counting the entries below it
(pair indices in a bucket are distinct), ranks read from LDS up to 2 048 rows and from the
L1-resident device range above that. `MoeCombineGroupedKernel` already sums
`work.pair_down` in routing order (`y[pair * y_stride]`, pair = `token * top_k + k`), so the
sort changes no sum order; what it removes is the last schedule whose contents depended on
which atomic landed first.

*Proof of the split (new `LING3_PREFILL_SPLIT=1` in `tests/forward_test.cpp`).* A 77-token
prompt, cold 77 rows against 64 + 13, and against a `SaveServingState` /
`ClearServingState` / `LoadServingState` round trip at 64 followed by the 13-row pass:

| run | logits hash (FNV-1a over 157 184 floats) | floats differing from cold |
| --- | --- | --- |
| cold, 77 rows | `8670ad5795dbee8a` | 0 |
| 64 + 13 | `8670ad5795dbee8a` | **0** |
| checkpoint at 64, then 13 | `8670ad5795dbee8a` | **0** |

Measured with the sort stashed as well: the same three hashes and 0 differing floats. The
prefill split was therefore already exact at the engine level and the sort is not what makes
it exact; what it buys is that the bucket order no longer depends on atomic wins at all.
Cost: pp2048 (chunk 1 024, medians of 3, one window, sort stashed against sort in place)
**823.6 (824.04 / 819.21 / 823.58) against 822.4 (823.11 / 822.08 / 822.35) tok/s**, inside
the 821-825 level this box has held all session (the 844.6 window recorded above is a quieter
one). Golden set 4/4 token-identical for 24 steps, ctest `-R '^ling3_air'` 12/12 passed,
decode 26.26 / 26.25 / 26.21 tok/s over 32 steps.

*The gate itself.* Module `sha256 8e0f28dbb889` installed into `/work/ext-store-p4b`;
`GUFO_EXTENSIONS_DIR=/work/ext-store-p4b python3 tools/check_http_restore.py --gufo
/work/ext-hip/gufo --model <gguf> --port 8147 --dump /work/restore-dump3` reports
**`byte mismatch: original=False, repeated=True, edit=False`**. Request 2 restores 64 and
prefills 13 (`cache=memory cached_tokens=64 prefill_tokens=13`), request 3 restores 77 with
zero prefill, and those two agree byte for byte (`repeated=True`) — the same result as the
engine-level table. What does not agree is the **cold** reference: the same prompt prefilled
in one pass in a fresh server produces a different completion.

*Where the gap is.* Greedy decode is not reproducible across fresh processes on this box.
One prompt, `temperature 0`, spec off, five tokens, three fresh servers: `' Red\nThe red
fox'`, `' Red\n\nThe repeated'`, `' Red\nA. It'`. Three requests in **one** server:
`' RedRedRedRedRed'` three times (stable inside the process, degenerate repetition). The
first token is `' Red'` everywhere; the divergence starts at token 2, the first token a
`ForwardToken` step produces rather than the prefill pass. So D4's observation is **not
gone**, and it is not the routed-MoE combine order either: the trunk prefill is bit-exact
under a split while the decode step varies per process. The next thing to chase is a
leftover-state read on the decode path (the D4 note in `kernels.hip` — a draft's routed FFN
reading whatever the scratch held), not the bucket schedule: a per-process difference is not
something an arithmetic summation order alone produces.

Repro: `LING3_PROMPT_FILE=<77-token file> LING3_PREFILL_SPLIT=1 ling3_air_forward_test` for
the split table; `/work/p4b-det.py` (this session's scratch harness) for the three
fresh-process comparison.

#### P4 results, addendum 2 — decode non-reproducibility: a NaN LDS residue in the chunkwise delta rule

**Fixed. The gate is green: `check_http_restore.py` reports `OK: repeated completion 56 bytes;
edited continuation 21 bytes matches cold reference` with no byte mismatch, and 16 greedy ids
agree across fresh processes at every prefill pass width.**

*Reproduction at the engine level.* The served path is not needed: `LING3_DECODE_IDS=1` in
`tests/forward_test.cpp` runs the runner's exact shape (the whole prompt through the chunked
pass, the pass's argmax as the first token, each step feeding the token it published) and
prints one id per step. A 77-token prompt (`p77.txt`, the restore suite's own text) at the
serving pass width diverged between fresh processes at the third id:
`198 32 98067 …` twice and `198 32 13 468 …` once; three ids per process were already enough
to see it. One pass of 76 rows (width 1 024) was stable 3/3, three passes (32+32+12) were
not — the same split the suite's `32 + 32 + 13` prompt partition produces.

*Bisect (4 fresh processes per row, ids compared byte for byte).*

| knob | distinct id streams / 4 | reading |
| --- | --- | --- |
| shipped default, width 32 | **2** | reproduces |
| `LING3_CHUNK_SIZE=1024` (one pass) | **1** | needs a multi-pass prefill |
| `LING3_KDA_ROW=1` (per-row KDA in the pass) | **1** | the batched KDA path owns it |
| `LING3_KDA_CHUNKWISE=0` (row-sequential delta rule) | **1** | the chunkwise delta rule owns it |
| `LING3_MLA_BATCH=0` | **1** | MLA not involved |
| `LING3_GEMM_TAILS=0` | **2** | GEMM tiling not involved |

*Root cause.* `DeltaRuleChunkwiseKernel` (`src/hip/layers.hip`) walks a pass in sub-chunks of
`kSub = 16` rows. For a sub-chunk shorter than `kSub` it zeroes the `kn_t`/`kc_t`/`qc_t` tail
rows — but the state update also reads `delta[u]` for the same tail rows
(`update += kn[u][i] * dcol[u]`, `dcol[u] = delta[u * dim + j]`) and `delta` was left alone.
On the **first** sub-chunk of a launch those slots hold whatever shared memory the previous
block scheduled on that CU left behind, and `0 * NaN = NaN`, so the update wrote NaN into
whole columns of the KDA recurrent state. Whether a pass has such a sub-chunk is exactly
"row count not a multiple of 16": a 76-row single pass ends on a 12-row sub-chunk that already
has finite `delta` values from the four sub-chunks before it, whereas the serving `32 + 32 +
13` partition ends on a 13-row pass whose sub-chunk is the launch's first. That is why the
in-process split test was bit-exact (both sides of it ran the same process, so the LDS residue
was the same residue), why the cold single-pass reference was fine, and why the difference
only showed up **across** processes.

*Evidence.* `LING3_STATE_DIGEST=1` prints `DebugStateDigest()` after every pass. With the pass
width at 32, layer 1 was `sum nan` after the 12-row pass while `l5`/`l40` (MLA layers) matched
the single-pass run exactly — a NaN confined to the KDA state, whose columns are then poisoned
for every later pass and every decode step. The state dump's NaN pattern is per (head, column),
7 936-8 192 of 524 288 values and **a different count in each process**, which is what a
per-process LDS residue looks like.

*Fix* (one line, `src/hip/layers.hip`): zero this column's `delta` tail in the same loop that
zeroes the three scaled-row tails, so a partial sub-chunk never combines a zeroed row with a
stale shared value. Composition then holds exactly: the state digest after `32 + 32 + 12` is
bit-identical to the one after a single 76-row pass (layer 1 `21600.4014` both, sum
`1859528.48`), and the 16-id decode stream is the same at widths 16, 32, 48 and 1 024 and in
four fresh processes.

| check | result |
| --- | --- |
| 16 greedy ids, 4 fresh processes, width 32 | **identical** (`5283 46998 273 3845 296 30992 71038 3250 30627 13 435 824 2598 8063 546 61970`) |
| 16 greedy ids, widths 16 / 32 / 48 / 1 024 | **identical to each other** |
| three fresh servers, 5 tokens greedy, spec off | `' Red foxes live in'` ×3 (was three different, degenerate completions) |
| `tools/check_http_restore.py --port 8147 --dump /work/restore-dump4` | **passes**: repeated completion 56 bytes, edited continuation 21 bytes matches the cold reference, both concurrent slots match |
| golden set, 24 steps | **4/4 token-identical** |
| ctest `-R '^ling3_air'` | **12/12 passed** |
| pp2048 (chunk 1 024, median of 3) | **823.3 tok/s** (822.53 / 823.56 / 823.26) |
| decode, depth 0, 32 steps, 3 runs | **26.07 tok/s** (26.10 / 26.07 / 26.07) |

Widths are unchanged by the fix because the zeroing is `(kSub - nrows) * dim` stores inside a
kernel that already writes those rows' `kn_t`/`kc_t`/`qc_t`, and only the pass's last
sub-chunk has a tail.

*What this closes and what it does not.* The D4 observation is now explained: it was never
the routed MoE, the bucket order, the MLA cache or the snapshot. It was one shared-memory
tail in the KDA recurrence, and it made every prompt whose pass was not 16-row aligned (every
serving prompt) start from a process-dependent state. The three earlier observations line up
with it: stable inside a process (same residue), degenerate repetition (the sequence decays
into a fixed point once the state is NaN), and a clean prefill split in-process (the residue
agrees with itself). The remaining open item from the addendum above — the HTTP `spec-on`
completion not being byte-identical for 2 of 3 prompts — was measured against the same broken
baseline and should be re-run before it is treated as a runner-bookkeeping defect.

Repro: `LING3_PROMPT_FILE=/work/p77.txt LING3_RAW_PROMPT=1 LING3_DECODE_IDS=1
LING3_CHUNK_SIZE=32 ling3_air_forward_test <gguf> 16` in two fresh processes;
`LING3_STATE_DIGEST=1` added to the same line prints the per-pass state sum.

*Left open (separate, pre-existing).* `LING3_PREFILL_SPLIT=1` is bit-exact at the prompt it was
written for (77 = 64+13: 0 of 157 184) but **not** at the 97-token framed prompt
(97 vs 64+33: every logit differs, worst 1.98). Measured with this fix reverted as well (worst
2.79), so it is not this change: what the fix does remove there is the run-to-run disagreement —
the split and the checkpoint-restored legs produced two different logits before and are now
identical (`6e8bf6c079b888cc` both), leaving cold-vs-split as the residual. 33 rows is a pass
whose sub-chunk tail is 1 row and whose dense GEMM takes the `LING3_GEMM_TAILS` path at a
different batch shape; the next owner should bisect those two, not the KDA state. It does not
reach the restore suite: the served partitions are 32-row passes over a 77-token prompt, and
`check_http_restore.py` passes 3 of 3 runs.

---

## 7. Shared enabling work (do these once, early)

| item | why | used by |
| --- | --- | --- |
| FP16 WMMA fragment probe (`tools/wmma_f16_layout_probe.hip`) | unlocks all fp16 SIMT→WMMA moves | P1 (MLA, KDA), P2 (router/beta), D5 |
| Load-time SoA repack of the 3.5 GB dense/head weights | coalesced decode GEMV + pre-swizzled dense GEMM | D1, P2 |
| Offline repacked expert file (optional) | remove K-quant bit-twiddling from both paths | D2, P3 |
| Fused `RmsNorm + Quantize` kernel | one quantisation per norm instead of 3–7 | D1, P2, P4 |

---

## 8. Execution order and milestones

| # | step | path | expected | gate |
| --- | --- | --- | --- | --- |
| 1 | FP16 WMMA probe | shared | — | all-ones/random exact, ISA disassembled |
| 2 | D1 repack + `v_dot4` decode GEMV + norm/quant fusion | decode | **30–33 tok/s** | dot 0 fail, golden 4/4, live Paris/391 |
| 3 | D2 decode expert lane map + launch bounds | decode | **38–41 tok/s** | operator + golden + depth 0/512/2048 |
| 4 | D4 MTP root cause + light rollback + 2-token verify | decode | **60–70 effective** | acceptance >60 %, greedy identical |
| 5 | D3 HIP graphs | decode | **not worth it** (measured ≤0.2 %, see D3 results) | probe: graph replay saves 0.04 ms per 1 665 launches |
| 6 | P1 fp16 WMMA MLA + KDA | prefill | **830–880** (MLA only: **696 measured**, see P1 results) | bench diffs, golden, ppl, 8K MLA |
| 7 | P2 repacked dense GEMM + fused QKV + FP16 router | prefill | **1 100–1 250** | golden, top-5, ctest, live >1 050 |
| 8 | P3 32-row bucket tile + 2 048 chunk | prefill | **1 300–1 450** | no spills, golden, decode unchanged |
| 9 | P4 fusion + graphs | both | **~1 450–1 600** | live soak, multi-turn restore |
| 10 | D5 optional attention re-quant | decode | 55–60 / 85–100 | ppl + evals, default off |

Sequencing note: steps 2 and 6 both depend on step 1/repack; the decode chain (2–5) is independent of
the prefill chain (6–9) and can run in parallel lanes **only if** they do not share `/work/ext-build`
and never run GPU work concurrently — serialise the GPU windows.

---

## 9. Rejected levers — do not repeat without a new argument

| lever | measurement | conclusion |
| --- | --- | --- |
| host-loop grouped MoE (502 buckets, ~6 launches each) | 3.4× slower | only a single device launch per matrix works |
| chunk width 32 → 256 (pre-tile) | flat (29.4) | the stage was latency-bound then |
| chunk 512 → 1024 | +2.3 % (expert 1.11×) | buckets >16 rows re-stage; fixed by P3 |
| chunk 1024 → 2048 | -0.5 % | half the buckets re-stage (P3 fixes the cause) |
| 2D 64×32 LDS block tile (dense) | 0.45–1.21× per shape | 48 KB LDS = 1 block/CU; occupancy lost more than traffic saved |
| 128-row → 256-row dense tile | +0.9 % | extra slices need 4 warps/group; quantise grew |
| 8 live slices per warp | 192 VGPR + 1 104 B spill | four-slice restructure fixed it (1.85×) |
| double-buffered expert staging | removed VMEM waits, still lost | the stage waits on DRAM bandwidth, not one block's latency |
| 32-row KDA sub-chunk with half-way rescale | 1.05× slower, overflows at gate -160 | bound is the O(kSub²) UT substitution, not state sweeps |
| `LING3_FORCE_EXPERT=0` (locality) | identical | not TLB/locality |
| Q8_0 → Q6_K substitution (decode bytes -16 %) | 4× slower | not bandwidth-bound at 39 % of the roofline |
| folding `expf` into `Conv1dStepKernel` | -0.6 % decode | `expf` serialises the store |
| `__builtin_amdgcn_sdot4` | absent in this toolchain | use inline asm, proven on gfx1151 |
| HIP graph capture of the decode step | 1.758 → 1.735 µs/launch (`tools/launch_dispatch_probe.hip`), ≤0.09 ms/token | the 5.6 ms residual is device dispatch, not host submission; the host already runs ahead (`LING3_STEP_TIMING`) |
| decode MLA absorb read as float4 (`LING3_MLA_ABSORB=1`) | the two absorb kernels 0.500/0.643 → 0.507/0.749 ms/token; end to end **-0.25..-0.33 %** (0/3 at all four depths) | **lost, reverted.** The 128- and 512-deep dots per output are latency chains, not load-instruction bound: four floats a load halves the instruction count and changes nothing |
| the same absorb with four blocks per head (`LING3_MLA_ABSORB=2`) | kernels 0.497/0.636 → 0.552/0.752 ms/token; end to end **-0.41/-0.51 %** (0/3) | **lost, reverted.** 16 blocks of 512 threads already keep 16 warps on 16 CUs; spreading 256 warps over 40 CUs drops the warps per CU and loses more than the idle CUs cost |
| hoisting the prepared Q6_K dense/head dot's 10-of-32-lane map | the head already runs at **232 GB/s** (427.6 MB over 1.845 ms, `bytes_per_token.py` + a kernel trace) | not pursued: the lane map is not what limits it |
| the router's F32 dot with a whole block on the row | window 1.98 → **1.16-1.34 ms**, but 157 184/157 184 logits differ (worst abs 3.73-3.79) and the tokens diverge at the second step | **cannot ship**: a block-tree row reduction moves every router score; golden cannot survive it |
| routed Q5_K `down` with eight rows a warp (probe only) | the 32-lane item map of the hoisted loop already keeps the warp's scoreboard full | not carried past the probe; the hoisted sub-block loop (kept) is the cheaper 3.3× |

---

## 10. Risk register

| risk | mitigation |
| --- | --- |
| MTP acceptance stays low even when the head is corrected | cap at opt-in, document the measured ceiling; do not ship a regression |
| fp16 MLA/KDA introduces quality drift at long context | golden 4/4 + 8K MLA probe + perplexity; keep fp32 path behind a knob |
| repacked weights are not byte-faithful | build a byte-for-byte round-trip check into the repack tool; compare against the GGUF reader |
| register spills reappear with wider tiles | `__launch_bounds__` + device-asm metadata check (`VGPR`, `Scratch`) in every bench |
| host gaps after batching | HIP graphs; measure with `duration_ms` vs kernel sum |
| decode regression while optimising prefill | every prefill change reports depth 0/512/2048 decode |
| test suite 7 pre-existing operator failures mask a new one | diff the failure list against the recorded base before/after each change |

---

## 11. Open questions to resolve first

1. **Why is MTP acceptance 4.4 %?** A trained head should accept 60–80 %. One synthetic hidden-state
   test that compares the draft logits with the true next-token logits localises it. If the head is
   correct and the model's MTP is simply weak, record it and drop the MTP target.
2. ~~**What is the `v_wmma_f32_16x16x16_f16` wave32 map?**~~ **Answered by P1a**: A row `r` in lane
   `2r` / `2r+1`, B column `c` split by row half over lanes `c` and `c+16`, D = the iu8 D map;
   44.6 TFLOP/s, exact to fp32 rounding.
3. **Does the GGUF K-quant struct layout cap decode expert bandwidth below ~185 GB/s?** Measure a
   repacked, 16-byte-aligned expert stream against the GGUF stream at the same shape.
4. **Is the dense GEMM bound compute or occupancy?** 13.6 TOPs in 1.51 s says neither peak; the
   pre-swizzled zero-spill tile in P2 tests occupancy directly.
5. ~~**How much of decode's 50 ms is non-GEMV?**~~ **Answered by D3**: at depth 0 the step is 41.5 ms
   of which 35.9 ms is kernel busy and 5.6 ms is not — 3.55 ms of it a ~2.1 µs dispatch bubble per
   launch over 1 666 launches, the rest host time between steps. `LING3_STEP_TIMING=1` reports the
   host wall and GPU span; `rocprofv3 --kernel-trace` gives the busy sum.

---

## Appendix A — commands

Harness prefill (the only correct way):
```sh
podman run --rm --security-opt label=disable --device /dev/kfd --device /dev/dri \
  --group-add keep-groups -e NIX_CONFIG=$'experimental-features = nix-command flakes\nsandbox = false' \
  -v gufo-nix:/nix -v /home/ai-box/ling32-work:/work -v /home/ai-box/Models:/models:ro \
  -w /work/ext-gpu-test docker.io/nixos/nix:latest sh -c 'nix develop --accept-flake-config /work/gufo-src -c sh -c "
    export LING3_PROMPT_FILE=/work/pp2048.txt LING3_CONTEXT=4096 \
           LING3_GGUF=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf \
           LING3_PREFILL_CHUNK=1 LING3_CHUNK_SIZE=1024
    /work/ext-gpu-test/extensions/build/ling3_air/build/ling3_air_forward_test \$LING3_GGUF 1"'
```

Golden set:
```sh
python3 /work/ext-build/tools/golden_set_ids.py --engine <forward_test> \
  --llama-greedy /work/llama-greedy --model <gguf> --steps 24 --workdir /work
```

Operator suite (standalone, model-backed cases skip without `LING3_GGUF`):
```sh
cd /work/ext-build && hipcc -O3 --offload-arch=gfx1151 tests/operator_gpu_test.cpp src/hip/*.hip -I. -o /work/opgpu
```

Kernel trace:
```sh
rocprofv3 --kernel-trace --output-format csv -o /work/prof -- <forward_test> <gguf> 1
```

Deploy (backup first) and live check:
```sh
GUFO_SDK_DIR=/work/ext-hip/sdk GUFO_EXTENSIONS_DIR=<store> \
  /work/ext-hip/gufo extension install /work/ext-build --yes --replace-builtin
# host: back up runtime/ext, copy <store>, restart ls-ling32, poll :8086/ready
set -a; . /home/ai-box/.config/llama-swap/env; set +a
curl -s -H "Authorization: Bearer $AI_BOX_API_KEY" -H 'content-type: application/json' \
  http://127.0.0.1:8080/v1/chat/completions -d '{...}'
```

## Appendix B — env knobs (all current)

| knob | default | effect |
| --- | --- | --- |
| `LING3_CHUNK_SIZE` | harness `steps` arg | **the prefill chunk width** |
| `LING3_PREFILL_CHUNK` | unset | non-null selects the chunked prefill path |
| `LING3_GROUPED_MOE` | on | `=0` restores the per-row gather |
| `LING3_WMMA_MOE` | on | `=0` restores the prepared dot for routed experts |
| `LING3_EXPERT_DOT2` | on | `=0` scalar grouped dots |
| `LING3_GEMM_WIDE` | on | `=0` 8-row GEMM tile |
| `LING3_GEMM_128` | on | `=0` wide tile everywhere |
| `LING3_GEMM_TAILS` | on | `=0` sends a chunk's under-one-tile remainder back to the 32-row wide GEMM (+6.3 % when on) |
| `LING3_GEMM_256` | on | `=0` keeps the 128-row dense tile (neutral with the tails on, +1.2 % without) |
| `LING3_GEMM_PRESWZ` | on | `=0` stages the Q8_0 blocks in LDS instead of reading the SoA repack (bit-identical, +3.3 %) |
| `LING3_FUSED_QUANT` | on | `=0` quantises per prepared tile per matrix instead of once per norm (bit-identical, +1.3 % plus the kernel's row-offset parameters, pp2048 824.3 → 863.7) |
| `LING3_GEMM_WMMA` | **off** | opt-in warp-per-16-col dense tile |
| `LING3_KDA_CHUNKWISE` | on | `=0` row-sequential delta rule |
| `LING3_KDA_ROW` | off | `=1` forces per-row KDA |
| `LING3_MLA_TILED` | on | `=0` per-row MLA |
| `LING3_MLA_TILED32` | off | `=0` restores the 32-query block (default is the 4-group, 64-query block) |
| `LING3_MLA_STAGE4` | on | `=0` scalar key staging |
| `LING3_MLA_TIMING` / `LING3_MOE_TIMING` | off | stage event timings |
| `LING3_ROUTED_TRACE` | off | prints routed-dot fallbacks (type/cols/pairs) |
| `LING3_ROUTER_WARP` | on | `=0` restores the eight group scans (the warp bookkeeping is +1.9..2.5 % decode over them, bit-identical) |
| `LING3_ROUTER_GROUPS` | on | `=0` serial router select, consulted only with `LING3_ROUTER_WARP=0` (the eight group scans are +0.6..2.0 % over serial) |
| `LING3_Q5K_GROUPS` | on | `=0` restores the block-per-lane routed Q5_K `down` dot (the hoisted sub-block loop is bit-identical and 3.3x on that kernel, +3.7..+5.1 % decode) |
| `LING3_GEMV_F32ROWS` | 4 | rows a warp in the F32 GEMV (router gate dot and the F32 absorb matrices); `=0` restores a row a warp, `=2`/`=8` the other measured widths (bit-identical, +1.5..+2.1 %) |
| `LING3_MLA_SCORES_MH` | on (16) | decode MLA scores read the cache once per layer instead of once per head (+1.6 % at 2048, +5.5 % at 8192) |
| `LING3_MLA_SPLITK` | on | the decode latent sum split over position tiles (one block per head and tile + a combine); bit-identical arithmetic per position, tile order fp32 noise: +0.4 % at 512, +3.3 % at 2048, +14.7 % at 8192; `=0` restores the per-head walk |
| `LING3_VERIFY_SEQ` | on | the speculative verification runs the drafted rows through the token path |
| `LING3_VERIFY_WARM` | on | `=0` leaves the MTP block's cache rows and the carry to the caller (it then has to re-feed); on, the verification pass leaves the complete state and a fully accepted round needs no re-feed |
| `LING3_SPEC_REFEEED` | off | `=1` restores the pre-2026-12-05 caller shape: restore and re-feed every accepted token after a round (+2 trunk steps a round) |
| `LING3_CHUNK_DUMP` | off | `=1` writes a narrow chunk pass's per-row stages as `/work/c_<stage>_<il>_<pos>.bin` and the token path's as `t_<stage>_<il>_<pos>.bin` (layer 0) |
| `LING3_CHUNK_DUMP_LAYER` | unset | adds this layer to both dump sets, so the first layer whose residual drifts can be split into its attention and FFN halves |
| `LING3_SPEC_ADAPTIVE` | on | `=0` pins speculation on (the A/B shape); on, the runner prices a plain step and each round and speculates only while the round's cost per token is below it |
| `LING3_SPEC_PROBE_PROMPT` | 0 | the mtp test's long probe prompt (0 factual, 1 code, 2 French prose); `ling3_air_mtp_test <gguf> 64` is the D5 64-token probe |
| `LING3_SPEC_TIMING` | off | the speculative round's parts (draft / snapshot / verify / head) |
| `LING3_SHEXP_FUSE` | on | `=0` restores the shared expert's separate silu*mul and residual Axpy launches (the folded epilogues are bit-identical, +0.30..+0.41 %) |
| `LING3_CONV3` | **on** | `=0` restores the six separate conv1d + silu launches per KDA block (fused form is bit-identical, +0.84..+1.30 %) |
| `LING3_SPEC_DRAFTS` | off | opt-in MTP speculation; also warms block 42's MLA cache |
| `LING3_MTP_LEGACY` | off | `=1` leaves block 42's cache unwarmed (the pre-D4 draft) |
| `LING3_FORCE_EXPERT` | unset | pins every token to one expert (locality probe) |
| `LING3_DECODE_IDS` | off | `=1` runs the runner's shape for a prompt (whole prompt through the chunked pass, then one id per step) and prints the ids, for the cross-process reproducibility diff |
| `LING3_STATE_DIGEST` | off | prints `DebugStateDigest()` before the prefill, after every pass and after every step (localises a state whose content depends on the process) |
| `LING3_CLEAR_STATE` | off | `=1` calls `ClearServingState()` before the pass, to separate "state not initialised" from "state written wrong" |
| `LING3_PROMPT_FILE` / `LING3_CONTEXT` / `LING3_GGUF` | — | harness inputs |

## Appendix C — file map

| area | files |
| --- | --- |
| engine orchestration, buffers, chunk constants | `src/engine.hpp` (`kPrefillChunkRows`), `src/engine.cpp` |
| runner contract, decode step, pass width | `src/runner.cpp` |
| dense GEMM kernels and launchers | `src/hip/kernels.hip` (`GemvPreparedKernel`, `LaunchGemmWide`, `LaunchGemmVwmma*`), `src/hip/gemm_wmma.hip`, `src/hip/wmma_iu8.hip` |
| routed experts | `src/hip/moe.hip` (`LaunchMoeGatherGroupedImpl`, `LaunchRoutedMatrix`), `kernels.hip` (`GroupedExpertWmmaGemvKernel`) |
| MLA | `src/hip/attention.hip` (`MlaTiledGroupAttendKernel`), `src/hip/ops.hip` |
| KDA | `src/hip/layers.hip` (`DeltaRuleChunkwiseKernel`, `Conv1dStepKernel`) |
| fp16 WMMA map, staging and mma | `src/hip/wmma_f16.hip` (unwired: no engine file includes it) |
| benches | `tools/expert_gemm_bench.hip`, `tools/gemm_bench.hip`, `tools/mla_bench.hip`, `tools/kda_bench.hip`, `tools/wmma_iu8_layout_probe.hip`, `tools/wmma_f16_layout_probe.hip` |
| journals | `IMPROVEMENTS.md`, `notes/prefill-gemm-plan.md`, `notes/prefill-design.md`, this file |

## Appendix D — roofline arithmetic

- Decode bytes/token = attention projections + 8 experts + head + shared + router = **4.753 GB**;
  ceiling `237 / 4.753e-3` = **49.9 tok/s**; sustained 205 GB/s → 43.1 tok/s.
- Prefill one-pass bytes = 78.234 GB; divided over 2 420 rows that is 32.3 MB/token, so
  `237 GB/s / 32.3 MB` = **7 331 tok/s** if a chunk read every weight exactly once. The repo's
  6 277 tok/s figure is the same byte model at 2 048 tokens (the pp2048 roofline quoted everywhere).
- int8 compute: 4.701 G MACs/token × 2 420 = 22.75 TOPs; `/53.0 TOPS` = **0.429 s** = 5 641 tok/s
  arithmetic ceiling. The binding constraint is whichever is smaller, per stage.
- Expert table per chunk: 512 experts × per-expert bytes; at 1 024-row chunks it is read once per
  pass (3 passes), at 2 048 once per pass (1.18 passes) *if* buckets stay inside one 16-row tile.

#### D4 iteration 2 results (recovered from the lane's build tree)

The third block-42 defect, localised with a float64 reference of one MTP forward
(`tools/mtp_reference.py`, own Q4_0/Q8_0/F32 dequantisers, stage dumps gated by
`LING3_MTP_DUMP=<dir>`): `LaunchGemvExperts`' storage switch had **no `kQ4_0` case**, so block 42's
routed FFN launched no kernel and read stale scratch. One `case kQ4_0:` fixes it; the reference then
matches every stage at positions 25-27 and both argmaxes agree.

| measurement | before | after |
| --- | --- | --- |
| probe agreement | 1/16 (KL 5.58) | **15/16 (94 %), KL 0.176 bits** |
| three 64-token engine probes | 8/182 (4.4 %) | **168/189 (88.9 %)** |
| same three over HTTP | — | **75/116 (64.7 %)** |
| 32-token speculative loop | mismatched | **16/16**, greedy tokens and logits delta 0 |
| plain decode | 26.2 | 26.2 (unchanged) |
| spec-on rate | 7.1 | **12.3-14.7 HTTP, 14.3 loop** (still ~2x slower than plain) |

Golden 4/4, ctest 10 passed + 2 vision skips, `ling3_air_mtp_test` 0 failures. MTP stays opt-in.

Open: the HTTP spec-on completion is byte-identical to spec-off for 1 of 3 prompts only (the engine
loop is exact), so the runner's speculative bookkeeping is not yet proven through the served path;
and the verify path still pays the 155 MB snapshot pair plus two trunk re-feeds, which is why 89 %
acceptance does not beat plain decode. Stage 3's cheap form was implemented, measured to break byte
identity (loop diverges at token 25, max logit delta 30.5) and reverted.

## Delivered: campaign summary (2026-11-30)

| path | before this campaign | after |
| --- | --- | --- |
| prefill pp2048 (harness, chunk 1024) | 668.9 tok/s | **861.2-862.1** (median 861.5) |
| prefill live, 2 414-token prompt | 673.4 | **823.3** |
| decode depth 0/512/2048 (harness) | 18.2 / 17.95 / 17.25 | **24.1 / 23.4 / 22.3** |
| decode live | 19.5 | **26.1** |
| golden / ctest / restore gate | 4/4 / 12/12 / failing | 4/4 / 12/12 / **passing** |

What moved the number, in order: one prepared activation per norm (+4.8 % on its own), the routed experts on the tiled IU8 matrix cores with every quant type
(Q4_K/Q6_K/Q5_K/Q8_0, single launch per matrix, then the Q8_0/Q5_K stages, then the launch bound), the
dense chunk GEMM (128-row tile, four-slice restructure, wide F32 tile, pre-swizzled Q8_0 tile, fp16
router/beta, predicated tails), chunkwise KDA (UT transform) with chunk-batched conv/gate/norm
epilogues, the tiled MLA (64-query block, 128-bit staging, fp16 operands), and the 512 -> 1024-row pass
width. Each step is recorded above with its own A/B.

What was measured and rejected (kept off, with numbers): host-loop grouped MoE (3.4x slower), chunk
widths 32-256 (flat pre-tile; 2048 regressed), the 2D dense tile (0.45-1.21x per shape), the 256-row
dense tile (neutral with tails on), the 32-row expert tile (spill-free, -4.9%: occupancy), the MoE
epilogue fusion (-0.4%), HIP graphs on decode (<=0.2%) and prefill (0.00% host gap), 32-row KDA
sub-chunks (overflow, 1.05x slower), and a Q6_K re-quantisation for decode (4x slower).

Correctness work that the campaign surfaced: block 42's Q4_0 absorb dequantisation, its unwarmed MLA
cache, the missing `kQ4_0` expert dispatch, the canonical MoE bucket order, and the NaN LDS residue in
a partial KDA sub-chunk that made greedy decode depend on LDS leftovers from the previous block - the
last one is what makes `check_http_restore.py` pass again.

Open, recorded and not hidden: the 97 vs 64+33 prefill split is still not bit-equal (notes above); the
component cache refuses some frontier captures (`byte_capacity`) on large prompts; MTP sits at its
exact single-token-verify ceiling (0.94-0.95x) and stays opt-in; KDA is not fp16-representable as
written (the e^+-80 range) and stays fp32 at 0.34 s. The plan's 1 000 tok/s target was not reached:
the measured pass is 2.87 s at chunk 1024 and the remaining stages are each within ~1.5-2x of their
own bounds, as recorded throughout this document.

## Gate outcomes (2026-11-30)

Each card wrote a gate; this table quotes it and records what happened. **Four gates were not met as
written** and are marked; the misses and their causes are in the phase sections above, and the shipped
configuration is the measured-best one in every case.

| phase | gate as written in the card | measured | outcome |
| --- | --- | --- | --- |
| D1 | "`ling3_air.dot` 0 failures; golden 4/4; decode depth 0/512/2048 up; prefill unchanged" | dot 0, golden 4/4, decode 18.66/18.13/17.41 (from 18.21/17.95/17.25), prefill 666.0 (from 668.6) | **met** (`v_dot4` kept off: 5 % slower) |
| D2 | "operator per-row match; golden 4/4; decode depth 0/512/2048 up; prefill not worse" | worst diff 0, golden 4/4, decode 24.10/23.42/22.25, prefill 664.5 | **met** |
| D4 | "acceptance >60 %; greedy byte-identical; decode rate up; counters correct" | 88.9 % engine / 64.7 % HTTP; exact by construction; counters 117/73; decode **23.8 against 24.1** | **acceptance, exactness and counters met; the rate clause not met**, with the 2/(2+draft) = 0.94-0.95x ceiling proven. MTP stays opt-in. |
| D3 | "golden 4/4, decode up, graph replay byte-identical" | a captured graph saves <=0.2 % (device-side dispatch) and the prefill host gap is 0.00 % | **not implemented**: the lever does not exist on this driver. The measurement is the deliverable. |
| P1 | "max abs/rel recorded; golden 4/4; perplexity parity; decode unchanged; 8K MLA check" | 1.33-1.39x bench, golden 4/4, paired NLL -0.0128 +/- 0.026 over 192 positions, 8K diff 3.65e-4, decode unchanged | **met**; KDA is not fp16-representable (e^+-80) and stays fp32, recorded. |
| P2 | "golden 4/4; top-5 agreement; ctest 12/12; pp2048 median of 3 **>1 050**; decode unchanged" | golden 4/4; top-5 order-limited as recorded; ctest 12/12; decode unchanged; pp2048 **862** | **not met on the >1 050 clause** (862 measured, cause in the P2 results and section 9). Its four stages shipped because each won its own A/B: 739.6 -> 763.9 -> 824 -> 862. |
| P3 | "no spilled registers; golden 4/4; pp2048 at 1024 **and** 2048 both recorded; decode unchanged" | 0 B scratch; golden 4/4; 1 024 = 824.0/823.8 and 2 048 = 816.0/815.3/816.1, golden 4/4 at both; decode unchanged; the 32-row tile itself -4.9 % | **met** (both widths measured, the better one ships; the tile that was the point of the card is off). |
| P4 | milestone "live soak, multi-turn restore"; card expectation 1 450-1 600 tok/s | the live soak passes (`check_http_restore.py`); the epilogue fusion is -0.4 %, the graph 0.00 %, the pass is device-bound | **soak met; the throughput expectation not met** (recorded; the fusions stay off). |

Deliberately not done, with the reason on the record:

- **D4 exact rejection sampling for temperature > 0** - the card conditioned it on the earlier stages
  landing and on MTP paying; the exact single-token verify measures 0.94-0.95x plain decode, so sampled
  speculation cannot pay and speculation stays greedy-only.
- **A 2 048-row chunk** - measured at 816.0/815.3/816.1 against 824.0/823.8 at 1 024 in one session
  (golden 4/4 at both); the 1 024-row width ships.
- **P2 stage 3 / P4 stage 2 (one prepared activation per norm)** - left out of both lanes' timeboxes,
  then implemented after the first audit: bit-identical, +4.8 % (824.3 -> 863.7), and it is the source
  of the final 862.

On the objective's push rule ("push each improvement as soon as it passes its acceptance gate"): it
was applied per stage - every shipped change passes its own correctness and no-regression checks and
wins its own A/B - while the plan-level throughput gates for P2 (>1 050) and P4 (1 450-1 600) are
recorded here as missed, not claimed as met.
