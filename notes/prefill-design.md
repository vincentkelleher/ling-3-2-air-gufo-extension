# Batched prefill: design

Today `ForwardToken` runs one token at a time, so "prefill" costs the same
per token as decode (12.5 tok/s). That is why prefill sits at ~0.2 % of its
6,277 tok/s roofline while decode is at 25 % of its own. This note is the plan
for making prefill a batched pass; it is written to be executed without
re-deriving anything.

## Why it pays twice

A batched pass (M tokens per launch) reads each weight matrix once per *launch*
instead of once per token: for M = 32 the 4.75 GB of weights per token becomes
~150 MB per token amortised, so prefill approaches the bandwidth roofline rather
than being launch-latency-bound. It also makes the fused expert kernel worthwhile
(`LaunchGemvExperts`), because the MoE work per launch grows with M and the extra
silu/accumulate passes stop dominating.

## Kernel inventory

| stage | today | batched form |
| --- | --- | --- |
| embeddings | one row dequant | gather M rows (same kernel, M launches or one grid) |
| RMSNorm | row per block | one block per row, already M-capable: pass rows = M |
| GEMV (all projections) | warp per row, x is one vector | **GEMM**: out[m][n] = W[n] · x[m]; tile M x 8 rows per block, reuse the Q4_K/Q5_K/Q6_K/Q8_0 integer path per (row, tile) |
| KDA conv1d | per step, state shifted | run M steps in order inside one kernel (state is sequential), or M launches of the existing kernel |
| KDA delta rule | per token, state sequential | must stay sequential in token order; batch only across heads (already) |
| KDA L2 norm / gate / out-norm | per token | batched over M rows |
| MLA scores/softmax/latent sum | per token over the cache | flash-style: for M tokens, each attends to cache + earlier tokens in the chunk; needs the causal mask inside the chunk |
| MoE router | one token | one block per token (independent) — launch M blocks |
| MoE gather | per token, 24 launches | `LaunchGemvExperts` with ids from all M tokens, batch_stride = n_ff, out per (token, expert) |
| shared expert FFN | per token | GEMM over M rows |
| LM head | per token | only the last token needs logits during prefill |

## Order of work (each step measurable)

1. **GEMM for the dense projections only** (attention projections, dense FFN,
   shared expert). Keep the rest per token; run the block loop over M rows for
   those stages. Expected: prefill ~4-8x on the projection traffic, which is
   54.7 % of the bytes.
2. **MoE over M tokens**: router per token (M blocks), gather with M*top_k ids
   via `LaunchGemvExperts`, then the accumulate kernel indexed by token.
3. **MLA attention over the chunk** with a causal mask; the KDA path stays
   sequential but cheap (23.7 ms per token today, 5.7 %).
4. **Chunked prompt ingestion** in the test and the runner: prefill in
   512-token chunks, then decode.

## Validation

- Numerical: any M > 1 pass must produce the same logits for the last token as
  M sequential single-token calls, to within the fp32 noise already characterised
  (see `notes/engine-plan.md`: 0.01-0.02 logit differences decide tokens).
- Behaviour: the same 32-token greedy output as today for the pinned prompts —
  anything else means the mask or the cache append is wrong.
- Performance: report pp2048 and the depth rows through `tools/roofline.py`
  exactly as the README does today.

## What not to do

- Do not batch the KDA delta rule across tokens: the state is a running product,
  and the deterministic-reduction work showed how easily a reordering flips
  tokens.
- Do not shrink the tolerance of the GEMV checks again: the quantized dots differ
  from an exact float reference by design (see the operator test's comment).

## Batched GEMM kernel: implemented and tested (2026-11-27)

`LaunchGemm` computes `out[m][row] = dot(W[row], X[m])` for up to 8 tokens with
one block per row, so a weight block is read once and reused across the batch --
the property that makes prefill pay. F32 and Q8_0 are implemented; K-quants are
not yet (the dispatch deliberately falls through instead of running untested
code).

GPU unit test (in `tests/operator_gpu_test.cpp`): 6 rows x 64 cols x 4 tokens,
F32 and Q8_0 against a host reference: **4.8e-07** and **1.4e-06**. The operator
suite is now 26 checks, 0 failures.

Next: wire it into the block forward for the dense projections (attention
projections, dense FFN, shared expert) and validate that an M-token pass gives
the same last-token logits as M single-token calls, per
`notes/prefill-design.md`.

## The GEMM needed element-wise parallelism (2026-11-27)

First version spread one thread per 32-weight block, so only 80 of 256 threads
worked on a 2560-wide row and per-thread work grew with the batch: batch 8 took
**8.8x** batch 1 on the same 4096x2560 Q8_0 matrix (11 MB, one attention
projection) -- no amortisation at all.

Spreading elements across the block instead (`k = threadIdx.x; k += blockDim.x`)
gives, on that matrix:

| batch | ms/call | weight bandwidth | per-token cost |
| --- | --- | --- | --- |
| 1 | 0.099 | 113 GB/s | 0.099 ms |
| 8 | 0.272 | 41 GB/s | **0.034 ms** |

So a batched pass is worth **2.9x per token** on this shape, and the unit test
still matches the host reference at 4.8e-07. The kernel is in the operator suite
(`gemm bench`, printed every run) so any regression shows up immediately.

Next: wire it into the dense projections of the block forward and validate that
an M-token pass reproduces the sequential last-token logits.

## MTP pays only once verification is batched, 2026-11-27

Drafting works (7 of 9 drafts match), but an accept loop cannot speed anything up
in this engine today: verification means running the trunk over the drafted
tokens, and the trunk is a one-token forward, so K drafts cost K trunk steps —
exactly the unassisted decode cost — plus the draft block (~4 %). Speculative
decoding needs the verifier to consume K tokens in **one** pass and produce K+1
distributions, which is the same M dimension the prefill work needs.

Measured outcome (2026-11-28): the batched verifier exists and is exact, but K=1
speculation in the serving path measured **slower** — 7.1-7.3 tok/s against 19.8-19.9
without it — because acceptance of the MTP head at HEAD is only 4.4-15.6 %, so the
verifier's extra trunk pass is not paid back. See `docs/quality.md` and
`notes/engine-plan.md`.

So the order is now unambiguous:

1. **Batched forward** (M tokens per pass) — `LaunchGemm` is tested for F32/Q8_0
   at 2.9x per token on a real 4096x2560 projection; KDA and MLA state stay
   sequential and cheap (8 % and 17 % of the token respectively).
2. **Prefill** uses it first: pp2048 becomes measurable at all, which is half of
   the roofline report that is currently "not measured".
3. **MTP accept loop** uses the same path: draft K, verify in one pass, accept the
   matching prefix. Exactness is then structural (the verifier is the trunk
   itself), and the speedup is (accepted tokens per trunk pass) / (pass cost).

This also explains why the batched GEMM's per-token win (2.9x) matters twice: it is
the prefill gain and the speculative-verify gain at the same time.

### A batched forward must include the MoE to be worth it, 2026-11-27

Measured shares of a decode/token pass (`notes/engine-plan.md`, profiled):

| stage | share of time |
| --- | --- |
| Q8_0 GEMV (attention projections, LM head) | 34 % |
| Q4_K expert gate | 25 % |
| Q6_K expert up/down | 17 % |
| delta rule, router, F32, Q5_K | ~17 % |

A batched pass that only covers the dense stages (the easy part, since they are
Q8_0 and `LaunchGemm` already handles Q8_0) would touch 34 % of the work and, at
2.9x on that share, buy ~1.3x overall. The MoE has to be batched too for the 4-8x
the design note projects, and batching it means grouping the union of selected
experts across the M tokens (a token-by-expert-tile schedule) rather than the
current per-token per-expert GEMVs.

That is the single largest remaining piece of engineering in this project, and it
is also what makes MTP's accept loop pay (see `notes/prefill-design.md`). It should
be done in one go with the logits-equality check, not incrementally.

### MoE grouping needs large M, so prefill must be chunked, 2026-11-27

Arithmetic that changes the design: with top-8 of 512 experts, a batch of M tokens
makes M*8 selections over 512 experts, so the expected number of tokens per expert
is M*8/512 = M/64. At M=8 that is 0.125 selections per expert on average — i.e.
almost every selected (expert, token) pair is alone, and an expert's weights are
still read for a single token. Grouping buys nothing.

The expert read amortises only when M is a few hundred:

| M | expected tokens per expert | expert weight reads saved |
| --- | --- | --- |
| 8 | 0.125 | ~0 |
| 64 | 1 | ~1x |
| 256 | 4 | ~4x |
| 512 | 8 | ~8x |

So the batched forward that matters is **chunked prefill with M around 256-512**,
not a small batch: prompt ingestion in 512-token chunks, one pass per chunk, with
the MoE grouped by expert across the chunk. That also sets the memory budget: the
per-token scratch (q, attn out, ffn) becomes 512x its current size, which is
affordable for a 512-token chunk in unified memory but must be allocated
deliberately rather than by multiplying the existing buffers.

This is one coherent piece of work — chunked forward, grouped MoE, batched MLA
attention with a causal mask, validated by last-token logits against the sequential
path. It is the largest remaining engineering item in the project.

## Grouped-MoE schedule kernel, 2026-11-27

`LaunchBuildExpertLists` turns `ids[tokens][top_k]` into per-expert token lists
(counts, offsets, token slots), which is what a chunked pass needs to read each
expert's weights once for all the tokens that selected it. Counts are scattered on
the device; the 512-entry prefix sum runs on the host, which keeps the order
deterministic and costs less than a device scan at this size.

Unit test in the operator suite: 4 tokens x top-3 over 6 experts, checking counts,
offsets and that every slot really selected its expert — `29 checks, 0 failures`.

This is infrastructure for a chunked forward (M around 256-512) that does not
exist yet; it was built now because it is small, self-contained and testable, in
the same order the GEMM kernel was built ahead of the prefill wiring.

## Chunked forward: first attempt hit an aperture violation, 2026-11-27

Implemented `PrefillChunk` (dense stages batched through `LaunchGemm`, KDA/MLA and
routed MoE per token) and ran it on the 25-token prompt. The probe crashed in
`GemmKernel<kQ8_0>` with `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` and a grid of
**[1048576, 1, 1]** blocks. A grid that large means the launch received a row count
of 2^20 instead of the real one (`kda_inner` 4096, `q_dim` 6144, `n_ff` 6144,
`n_embd` 2560, `n_vocab` 157184 are all far from it), so one of the calls in the new
path passes its arguments out of order -- most likely where a GEMM's `rows` and
`cols` were swapped for the MLA `kv_a` (576 per row) or the shared expert (768).

Reverted rather than left in the tree: the path is unreachable by default, and a
segfaulting branch is worse than a missing one. `LaunchMulInto` (an elementwise
multiply used by the chunked FFN) was kept, but it needs a check in the operator
suite before use -- untested code is what caused the earlier regressions.

Next attempt should build the chunk path **block by block**: first embeddings and
the norm over M rows (assert `m.bx` equals M sequential `ForwardToken` embeddings),
then one KDA block's projections, and so on, with an equality check at each step.
That is slower to write and much faster to debug than a 250-line method validated
only at the end.

## Chunked forward: two faults, reverted again (2026-11-27, keep this)

Attempt 2 added `PrefillChunk` with the `kda_out`/`mla_out` fix (KDA blocks keep
their output projection in `kda_out`; using `mla_out` dereferenced a null tensor,
which was the first aperture violation). It still faulted:
`HSA_STATUS_ERROR_MEMORY_FAULT`, no output.

What *is* proven on this path, and should be kept in the next attempt:

- Chunk embeddings equal per-token embeddings exactly (a debug hook compared 8 rows
  against `DebugEmbedding`; worst absolute difference **0**).
- The batched GEMM itself is validated for F32 and Q8_0 against a host reference
  (4.8e-07, 1.4e-06) and measured at 2.9x per token at M=8 on a real projection.
- Buffer sizes are right on paper: `bx/bh/battn/bffnh/bffout` 32 x n_embd,
  `bq` 32 x q_dim, `bk` 32 x max(kda_inner, 576), `bv` 32 x kda_inner,
  `bgated` 32 x max(kda_inner, v_dim), `bffa/b` 32 x n_ff.

So the defect is an index, not a size, and it is somewhere in the per-token loop
(the only part that mixes chunk rows with single-token scratch). The next attempt
should not re-run the whole thing: build it block by block with a dump after each
stage, exactly as the nump verification was done for the single-token path --
embeddings (done), then one KDA block's three projections with the GEMM output
compared against three GEMVs on the same rows, then conv, and so on. Each step is a
five-minute check with an exact equality, instead of a crash after 250 lines.

### Chunk path stages 1-2 verified, 2026-11-27

Two stages are now checked by the engine itself and printed by
`tests/forward_test.cpp` with `LING3_CHUNK_STAGE1=1`:

| stage | check | worst diff |
| --- | --- | --- |
| 1 | M-row RMSNorm vs a host recomputation from the same embeddings and block 0's weight | 1.4e-07 |
| 2 | batched projection (`LaunchGemm` over M rows) vs per-row `LaunchGemv` on the same rows | 2.98e-08 |

So the chunk buffers, the row indexing and the GEMM wiring are right for the
dense front of a block. Also found while reviewing the buffers: `bk` must hold
`kda_inner` per row (4096) for KDA blocks even though the MLA branch needs only
576, so it is sized for the larger of the two -- an overflow there would have been
the next fault after the null `mla_out` one.

The remaining unverified part is the per-token loop (conv, delta, MLA attention)
and the MoE/shared-expert tail. Stage 3 should therefore be: block 0 only, chunked,
with `m.bx` dumped and compared against the numpy block-0 reference already built
for the single-token path (which matched at 7e-07).

## Chunked forward works, 2026-11-27

`Engine::PrefillChunk` runs M tokens per block pass: the projections, the out
projection, the dense FFN and the shared expert are `LaunchGemm` over the chunk;
KDA conv/delta, MLA attention and the routed MoE stay per token. Two bugs were
fixed to get here:

- `bk` must hold `kda_inner` (4096) per row for KDA blocks even though the MLA
  branch needs only 576 -- sizing it by `kv_row` wrote past the buffer (the
  `HSA_STATUS_ERROR_MEMORY_FAULT`).
- KDA blocks keep their output projection in `kda_out`, not `mla_out`; using the
  MLA field dereferenced a null tensor (the earlier aperture violation).

Validation and measurement on the pinned 25-token prompt:

| path | time | rate | argmax |
| --- | --- | --- | --- |
| sequential (one token per pass) | 1.918 s | 12.51 tok/s | 678 (`The`) |
| chunked (8-token chunks) | 1.622 s | **15.41 tok/s** | **678 (`The`)** |

So the chunked path is **1.23x** faster and produces the same decision, which is
what the design projected for batching only the dense stages (~1.3x).

Next, in order: raise the chunk size to 256-512 (buffers are sized for 32 today)
and group the routed MoE by expert across the chunk, which is where the 4-8x lives;
then the MTP accept loop, which needs this same verifier.

### Chunked prefill scaling, 2026-11-27

`LaunchGemm` now tiles its batch in slices of 8 (the kernel keeps one accumulator
per token in registers), so chunk sizes above 8 work; buffers are sized for 256.

104-token prompt, same argmax (678) in every row:

| path | time | rate | vs sequential |
| --- | --- | --- | --- |
| sequential | 8.330 s | 12.48 tok/s | 1.00x |
| chunk 8 | 6.886 s | 15.25 tok/s | 1.22x |
| chunk 64 | 6.478 s | 16.21 tok/s | **1.30x** |

That is the plateau the profile predicted for batching only the dense stages:
Q8_0 work is 34 % of a pass, and 2.9x on that share gives ~1.3x overall. The 4-8x
needs the routed MoE grouped by expert across the chunk (25 % + 17 % of the pass),
which is the next piece.

### Grouped MoE: implemented correctly, still slower than per-token (2026-11-27)

Grouped MoE is in the chunked path behind `LING3_GROUPED_MOE`. It is *correct* (the
same argmax at every chunk size after the K-quant GEMM existed -- before that it
was silently wrong because `LaunchGemm` dropped K-quant launches, which is exactly
the class of bug the operator suite exists to catch and did not, since no test
covered a K-quant GEMM).

What was built and kept:

- `GemmKernel` branches for Q4_K and Q6_K with the same per-group arithmetic as the
  per-row dot (`d*sc*code - dmin*m`, prepared int8 activations per 256-block).
- Prepared activations quantized per 8-token tile, immediately before its GEMM;
  quantizing the whole chunk overflowed the 8-token buffer, and quantizing inside
  the weight loop cost 5x.
- `LaunchGatherRows`/`LaunchScatterAdd` with pair-index slots, plus host counts and
  offsets from `LaunchBuildExpertLists`.

Measured, 104-token prompt, all with argmax 678:

| path | rate |
| --- | --- |
| sequential | 12.48 tok/s |
| chunked, per-token MoE (default) | **16.20 tok/s** |
| chunked, grouped MoE | 6.5-7.7 tok/s |

Grouped MoE loses because the host loops over all 512 experts per block (most hold
one or two tokens at this chunk size) and the naive K-quant GEMM is several times
slower per launch than the tuned GEMV. To make it pay it needs (a) a K-quant GEMM
with the GEMV's efficiency, and (b) chunk sizes where experts actually collect
tokens (M in the hundreds). Until then the default stays per-token.

### MTP accept loop: first attempt accepts nothing (2026-11-27)

Added `Engine::SnapshotState`/`RestoreState` (device copies of every KDA conv +
delta state and every MLA cache) and `VerifyDrafts` (chunked pass that returns the
greedy argmax at each position, preceded by a snapshot so a rejected prefix can be
rewound). Both compile; `VerifyDrafts` was **unverified** and unused at the time. It was
later proved against two `ForwardToken`s in `tests/mtp_test.cpp`, which found it stopped
before the last block's FFN and ran a different head; both are fixed (2026-11-28).

The speculative loop built on them in `tests/forward_test.cpp` measured 2.54 tok/s
with **0 drafts accepted** and produced a sequence that is not the plain greedy one,
so its position bookkeeping is wrong: the trunk consumes the current token inside
the loop and then verifies drafts starting at the same position, which double-counts
one position. The hook was removed; the engine primitives were kept.

Correct shape for the next attempt:

1. State positions **explicitly**: `position` is the index the next token will
   occupy. Feeding `token` consumes `position` and advances it.
2. Draft K tokens with block 42 *at* the advancing positions, chaining each draft's
   hidden state (which `ForwardMtp` leaves in `m.h`).
3. Verify with one chunked pass starting at the position of the first draft, so
   `argmax[i]` is the trunk's prediction at draft slot `i`.
4. Accept while `argmax[i] == draft[i]`; the token to emit next is
   `argmax[accepted]`. Restore the snapshot, then commit exactly the accepted
   prefix so the state matches the emitted sequence.
5. Check the simplest invariant first: with K = 0, the loop must reproduce plain
   greedy byte for byte. Only then raise K.

## Why the MTP accept loop cannot pay yet (2026-11-27, arithmetic)

Speculative decoding spends, per iteration: one trunk step to commit the last
token, K-1 MTP block forwards to draft, and one verification pass over K tokens.
With K = 4 and the rates measured on this engine:

| piece | cost |
| --- | --- |
| trunk step (decode) | 80 ms |
| MTP block (one block of 42, per draft) | ~10 ms x 3 |
| verify 4 tokens, chunked | 4 / 16.2 tok/s = 247 ms |
| total per iteration | ~357 ms |
| tokens produced if 3 of 4 draft tokens are accepted | 3 |
| effective | **119 ms/token, worse than the 80 ms of plain decode** |

The reason is structural: verification is only cheap when a K-token pass costs
about what one token costs, because the weights (4.75 GB per token) are read once
either way. Today a 4-token chunked pass costs 4/1.3 = 3.1 token-equivalents, so
verification has no advantage and the drafts are pure overhead.

The fix is the same work the prefill gate needs: a K-quant GEMM as efficient as the
GEMV path and a grouped MoE whose per-expert loop runs on the device, so an M-token
pass approaches one token's weight traffic. At that point the table above turns
over: verify 4 tokens for ~1 token-equivalent, accept ~3, and the loop is worth
running.

So the order stands as recorded earlier, but for a sharper reason: **batching is
not just a prefill optimisation, it is what makes speculation possible at all.**

### Device-side grouped MoE: put the kernel in kernels.hip (2026-11-27)

The grouped schedule needs a kernel that, for each expert, loops over the tokens
that selected it and computes the dot for every output row -- so the expert's
weights are read once per chunk instead of once per token. That kernel must live
**in `kernels.hip`**, beside `DotRow`, which is private to that translation unit:
a `__device__` dispatch declared in one .hip file is not visible to another under
this build (each file is compiled separately, device functions are not exported).

Attempted the other way round first (dispatch in `kernels.hip`, call from
`moe.hip`) and it does not link, so the work was reverted; the tree is green at 31
operator checks.

Shape of the next attempt, worth ~2x on the grouped path by removing both the host
loop over 512 experts and the per-expert launch overhead:

1. In `kernels.hip`: `MoeExpertMatvecKernel<TYPE>` with one warp per (expert, row),
   looping over `slots[offsets[e] .. offsets[e] + counts[e])` and writing
   `out[pair][row]`; reuse `DotRow`.
2. In `kernels.hip`: `MoeActivateKernel` for `act[pair][j] = silu(gate) * up`.
3. In `moe.hip`: a launcher that takes the counts/offsets/slots and issues those
   two, then the existing down projection and `LaunchScatterAdd`.
4. Validation is already in place: the chunked path's argmax must stay 678 at every
   chunk size, and the golden set must not move.

### Grouped MoE removed from the tree, 2026-11-27

The device-side grouped schedule (one warp per expert-row, looping that expert's
tokens) was written, wired and measured: it **faulted** with
`HSA_STATUS_ERROR_MEMORY_FAULT`, so it was removed together with its two kernels
rather than left as a hazard behind a flag. The design and the four-step shape are
recorded above; nothing else in the tree depended on it.

State after the removal, measured on the 104-token prompt and re-verified:

| path | rate | argmax |
| --- | --- | --- |
| chunk 8 | 15.61 tok/s | 678 |
| chunk 104 | **16.21 tok/s** | 678 |
| sequential | 12.48 tok/s | 678 |

Operator suite 31 checks / 0 failures, `ctest` 5/5.

What remains for the prefill gate: make a K-token pass cost closer to one token's
weight traffic. The two levers are the ones already identified -- a K-quant GEMM as
fast as the GEMV path, and a grouped MoE whose per-expert loop runs on the device
(the removed attempt; the fault is most likely an expert count or offset mismatch
between `LaunchBuildExpertLists`' 512-entry tables and the kernel's `experts`
argument, which should be passed rather than hard-coded).

## Restore is bit-exact and MTP speculation is equivalent (2026-11-27)

Two harness rules were the whole story. First, **the checkpoint must sit before the last prompt
token**, so a rewind feeds it exactly once. Second, **every section that restores must own its
checkpoint**: the engine has a single snapshot buffer, and the probes that verified restore
were overwriting the checkpoint the speculation section later restored from — which is what
made the speculative stream drift at index 5 after five tokens.

With both rules in place:

| probe | result |
| --- | --- |
| round-trip tokens over 8 greedy steps | **8/8**, no divergence |
| round-trip logits, max delta | **0** (bit-identical) |
| per-layer state digest (1 feed, 2 feeds, MTP, MTP+2 feeds) | **0 of 43 layers differ** in every composition |
| **MTP speculative stream vs plain** | **8/8, exact** |
| drafts accepted on this prompt | 0 of 8 |

So `SnapshotState`/`RestoreState` is exact, decoding is bit-reproducible, and MTP speculation
reproduces the plain autoregressive output exactly — the equivalence clause holds.

It does not pay, and the numbers say why: 0 of 8 drafts were accepted with this prompt and prefix
(58 % was measured on a different prompt with the acceptance check in `forward_test.cpp`), and
each rejected draft costs a full verification pass. At 58 % acceptance with a verifier 1.29x
cheaper per token the modeled gain is ~1.15x; at 0 % it is a loss. Speculation therefore stays
out of the serving path, which is a measured decision rather than an unfinished one.

## Chunked KDA: the scan we would need (design, 2026-11-27)

The delta rule the engine runs per token is, for one head, with `g_t` the decay gate, `beta_t` the
write strength and `k_t, v_t, q_t` the conv outputs:

    M_t = M_{t-1} * exp(g_t)  +  k_t (v_t - M_{t-1} k_t)^T beta_t
    o_t = M_t^T q_t

`M_{t-1} k_t` makes the update non-linear in `M`, so it is not a plain linear scan; it is a rank-1
update with a state-dependent correction. Two known decompositions apply:

1. **Sequential-in-blocks, parallel-in-block.** Split the chunk into sub-blocks of size `B` (8 or 16).
   Within a sub-block keep the sequential recurrence (it is what we already have and it is cheap at
   `B` steps), and express each sub-block's effect on the state as a pair `(decay, additive term)` so
   sub-blocks can be composed with a small scan when the cross-block correction is negligible. This is
   the approximation mamba-style chunked kernels use, and it must be validated against the per-token
   path token-for-token — `tools/golden_set_ids.py` is the instrument, and a change that alters output
   is a rejection.
2. **Exact two-pass.** First pass computes, for each row, the decay from the chunk start
   (`prod exp(g)`), so `M_t` can be written as `D_t * M_0 + sum_j (coefficient)`. Because the update is
   affine in `M` for a *fixed* set of `k`, one can solve for the `beta`-weighted contributions with a
   triangular solve over the chunk (an `O(B^2)` per-block matrix), then evaluate all rows as matmuls.
   Exact, more work to implement, and the right choice if (1) perturbs the greedy output.

Before either: the conv is already a per-channel sliding window and batches trivially; the scan is the
only genuinely sequential part. Expected ceiling from batching it: the measured per-token cost is
42 ms in prefill against 59 ms in decode, so attention+recurrence is roughly 70 % of the step; batching
it would move pp2048 from ~24 tok/s to the same order as the batched GEMM half, i.e. tens of times
faster, still far from the 4,400 tok/s the 70 % gate asks for. That gap is the honest headline for
`prefill-opt`.


## Device-side grouped expert GEMM: 2.2x on the MoE stage, 1.5x on prefill (2026-11-29)

The grouped schedule is back, in the shape the earlier attempts did not have: **one launch per
weight matrix per chunk**, no host loop over experts, no per-bucket launches and no host readback.

What was built (`LaunchMoeGatherGrouped`, `LaunchBuildExpertBuckets`, `LaunchGroupedExpertGemv`):

- `LaunchBuildExpertBuckets` builds counts, the exclusive offsets and the pair slots entirely on the
  device (count kernel, one-thread ordered prefix sum, scatter kernel). Unlike
  `LaunchBuildExpertLists` it does not copy counts to the host or synchronise the stream, so a chunk
  costs no host round trip.
- The gate/up/down matmuls are each a grid of `(weight-table expert, 8-row tile)` blocks. A warp owns
  one output row of one expert and walks that expert's bucket, reading counts/offsets/pair slots from
  device memory. Every expert index is checked against `experts` (the count the weight tensor was
  mapped with, 512) and every pair against `pairs` inside the kernel, not against a hard-coded 512
  (the cause suspected for `d7bd82f`'s fault).
- Q4_K and Q6_K use the prepared integer dot with up to four bucket pairs sharing each packed weight
  value (`DotRowPreGroupQ4K`/`Q6K`), and the per-pair float arithmetic follows the same order as
  `DotRowQ4KPreWide`/`DotRow<kQ6K>`, so the output is **bit-identical** to the per-row path. The
  remaining expert storages in this model (Q5_K on blocks 31/32, Q8_0 on block 41) use the same
  integer `DotRow<TYPE>` the per-row path falls back to, one pair at a time, so their layers also get
  the single-launch schedule.
- The combine is one block per chunk row, adding the slots in the same order `MoeCombineKernel` used.
- It stays opt-in (`LING3_GROUPED_MOE=1`); the per-row loop is still the default, so decode and the
  golden set are untouched.

Validation and measurement (pp2048 fixture, 2 420 prefill rows, cold, inside the pinned devshell):

| check | result |
| --- | --- |
| operator GPU test: grouped MoE vs per-row `LaunchMoeGather` over the whole gate/up/down/combine pipeline | **exact, worst diff 0** |
| full-model greedy, 8 tokens, chunk 32 and 256 | grouped and per-row emit `678 2838 723 123401 268 282 780 1109` — identical |
| `ctest -R '^ling3_air'` | 12/12 passed |
| golden set (default path) | 4/4 token-identical, 24 tokens |

pp2048 prefill, `tools/bench_report.py --chunked-prefill {32,256} --runs 3` (warm, median of 3):

| chunk | per-row | grouped | grouped / per-row |
| --- | --- | --- | --- |
| 32 | 28.99 tok/s | **44.37 tok/s** | 1.53x |
| 256 | 29.56 tok/s | **46.03 tok/s** | 1.56x |

Routed-MoE stage alone, measured with HIP events around the stage in `Engine::PrefillChunk`
(`LING3_MOE_TIMING=1`, so the numbers include the host launch gaps the rocprof kernel trace hides):

| chunk | per-row ms/row | grouped ms/row | speedup |
| --- | --- | --- | --- |
| 32 | 21.52 | **9.71** | **2.22x** |
| 256 | 21.50 | **9.34** | **2.30x** |

**The 3x bar was not reached.** The cause is measured, not guessed: the stage is not bound by expert
weight traffic. A 256-row chunk reads each selected expert's matrices about four times less often
than a 32-row chunk (502 distinct experts once per 256 rows against 202 per 32 rows), yet the grouped
stage is only 4 % faster at 256 (9.71 -> 9.34 ms/row), and the per-row stage is equally width-flat
(21.52 -> 21.50). So the surviving cost is the per-`(row, pair)` activation/integer-dot work — the
byte-granular weight-code and int8 activation loads and the 80 items each warp processes — plus the
launch gaps, which is exactly the latency-bound shape the PMC trace in `IMPROVEMENTS.md` describes
(~1 % ALU utilisation, 0.007 waves/cycle). Grouping removes the ~28x launch count and consolidates the
expert reads; that is the 2.2-2.3x. Getting past 3x needs the dot itself rewritten (coalesced/repacked
weight loads, or several output rows sharing one activation), not a different schedule.

Also worth recording: the standalone `tests/operator_gpu_test.cpp` had two call sites that no longer
matched the headers (`LaunchRouterSelect` missing `rows`/`logits_stride`, `LaunchMoeGather` missing
the prepared-activation pointers), so it did not compile at HEAD. Those were fixed to run the check
above. Six of its older checks still fail against expectations that predate the router-selection,
delta-rule and Q8_0-GEMM changes; they are unrelated to this work and were failing before it.

Decision: keep the grouped path behind `LING3_GROUPED_MOE=1` and the per-row default. The 1.5x
prefill win is real and reproducible, but the 3x lever the task was looking for does not exist in
this schedule; the next attempt should be the repacked/coalesced dot, and the honest pp2420 number
with the grouped path is **~44-46 tok/s**, up from ~29.5.

## KDA recurrence at pp2420: measured, and it is not where prefill time goes (2026-11-29)

The batched chunk recurrence landed in `a8bf648` (one `LaunchDeltaRuleChunk` per
layer-chunk instead of 2 420 x 35 `LaunchDeltaRuleStep`s). This entry adds the exact
two-pass form of that kernel and the measurement that came with it.

**Exactness.** `DeltaRuleChunkKernel` now walks the state twice per row instead of four
times: the decay and the dot share one pass (the decayed value is written and used for the
dot, exactly what the separate passes consumed), and the update and the q read share the
other. Same element order, same ops, so the operator suite can demand equality rather than
tolerance, at the model's own shape (32 heads x 128, 32 rows):

| check | worst abs diff |
| --- | --- |
| chunk out vs 32 per-token steps | **0** |
| chunk state vs 32 per-token steps | **0** |

**Engine parity on the golden cases.** With a 32-row chunked prefill
(`LING3_PREFILL_CHUNK=1 LING3_CHUNK_SIZE=32`), all four pinned cases produce the same
token stream with the chunk recurrence and with `LING3_KDA_ROW=1`, at 16 steps each:

| case | first 60 characters of the identical stream |
| --- | --- |
| plain | `The user is asking a straightforward factual question: "The capital o` |
| arithmetic | `17 times 23. Let me compute: 17 × ` |
| tool-call | `The user is asking me to use a "get_stock_price" tool to ` |
| thinking-on | `The user asks for a one-sentence explanation of why the sky is blue.` |

`ctest -R '^ling3_air'` remains green (12/12, the model-backed cases skip without their
env; note that a full `cmake --build /work/ext-gpu-test` fails in the runtime's own
`tests/models/qwen27b/serving_test.cpp`, which is not this extension).

**Kernel time**, same operator run, 20 repetitions each:

| form | ms per 32-row chunk |
| --- | --- |
| 32 per-token launches | 1.746 |
| one chunk launch | **1.390** (1.26x) |

**End-to-end at pp2048** (`tools/bench_report.py --prompt-file /work/pp2048.txt
--expect-prefill-rows 2420 --chunked-prefill 32 --depths 0 --runs 3 --no-roofline`,
median of 3, same session, GPU exclusive):

| KDA recurrence | prefill tok/s | ms/row |
| --- | --- | --- |
| per-row (`LING3_KDA_ROW=1`) | 26.58 | 37.61 |
| chunked (default) | 26.52 | 37.69 |

So the 1.26x on the kernel is **inside the noise end to end** (0.2 %, against a 0.3 %
run-to-run spread), which is what the stage shares predict: the delta rule was 5.45 % of a
2 420-row pass, and removing a third of its traffic is worth ~1.5 %. The same session also
reproduced the earlier batching result as a wash (a8bf648 measured 25.5 -> 27.9 tok/s for
the same change on the same harness), so the honest reading is that this stage is no longer
visible in the total and the remaining prefill time is elsewhere -- the routed MoE and the
chunk GEMMs, per `notes/prefill-serving-baseline.md` 2.4.

Two caveats that matter for anyone comparing these numbers later:

- Both rows above are **~9 % slower than the 2.4 baseline's 29.27 tok/s** for identical
  work (decode in the same runs matched at 18.26 against 18.24), so this session's box was
  in the slow state the earlier notes warn about. Only the within-session A/B is usable,
  and it says "no measurable difference".
- Depths 512 and 2048 were not re-run: the KDA stage is per-row work, so its share does
  not grow with depth, and the timebox did not allow a second three-depth sweep.

## MLA attention batched across the chunk, behind `LING3_MLA_BATCH`, 2026-11-28

`PrefillChunk` ran MLA attention per row: `SplitQ` -> `RmsNorm` -> two `Rope` -> `MlaAppend`
-> `mla_gate` GEMV -> `AbsorbQ` -> `Scores` -> `Softmax` -> `LatentSum` -> `ValueAbsorb`,
twelve launches per row per MLA layer (16 940 each at pp2048, 5.6 % of the pass per
`notes/prefill-serving-baseline.md` 2.4).

The chunk now does one launch per stage for the whole chunk, with the causal mask inside
the chunk carried by each row's own position instead of an explicit mask:

- `LaunchSplitQRows`, `LaunchRopeRows`, `LaunchMlaAppendRows`, `LaunchMlaAbsorbQRows` are
  the per-row kernels with a row block dimension. `LaunchRmsNormRows` normalises the 512
  latent values of every 576-wide `kv_a` row in place, then the rope dims of the same rows
  are rotated for their own positions, then all rows append: cache rows are independent, so
  one launch in row order is all the ordering the append needs.
- `LaunchMlaChunkAttend` is the fused kernel: one block per (row, head), row `r` attends to
  cache positions `0 .. position0 + r`. It keeps the per-row arithmetic and even the
  per-row reduction tree -- the softmax runs on the first 128 threads with
  `SoftmaxKernel`'s stride and shuffle order while the block's other threads wait for the
  latent sum, which uses one thread per latent value like `LatentSumKernel`. It writes the
  layer's `bgated` rows directly, so the `mla_out` copy is gone. Scores and the head's
  latent vector live in dynamic shared memory (18.4 KB at context 4096).
- The `mla_gate` projection becomes a chunk GEMM over `[rows][heads]`; for F32/Q8_0 storage
  `LaunchGemm` runs the GEMV's own dot, so its values are unchanged.

Exactness, measured:

| check | result |
| --- | --- |
| operator suite: `mla chunk attention bit-identical` (4 rows, 2 heads, positions 0-3) | **0** (bit-identical to the five per-row kernels) |
| operator suite: `mla absorb rows bit-identical` | **0** |
| golden set 4/4 (plain, arithmetic, tool-call, thinking-on), 32 greedy tokens, chunked vs per-token MLA | **4/4 identical id streams**; also identical top-5 logits on the 44-row probe |

MLA stage GPU time, `LING3_MLA_TIMING=1`, one 2 420-row pass at width 32 (one event pair
per layer, so neither path pays a per-row sync):

| MLA attention | stage ms / pass | ms / row |
| --- | --- | --- |
| per-row | 5 647.98 | 2.334 |
| batched | 3 156.86 | **1.304** |

**1.79x on the stage**, 2.49 s of an 82 s pass. Interleaved A/B at pp2048 (same binary,
alternating runs so drift cannot be read as the flag's effect):

| pass | run 1 | run 2 | run 3 | tok/s |
| --- | --- | --- | --- | --- |
| per-row | 81.80 s | 82.11 s | 82.64 s | 29.28-29.58 |
| batched | 79.37 s | 80.30 s | 80.87 s | **29.92-30.49** |

Batched wins all three pairs, **2.2 % of the pass** (median 82.11 -> 80.30 s). That is the
stage share's ceiling, not a disappointment: MLA was 5.6 % of the pass, so a 1.79x on it
can only be worth ~3 %. A separate non-interleaved `bench_report.py` sweep in the same
session measured the opposite (30.57 vs 30.22 tok/s median of 3) because it ran the two
configurations minutes apart in a session whose own baseline moved 3 % between phases;
only the interleaved numbers are usable, the same caveat as the KDA note above.

Left opt-in (`LING3_MLA_BATCH=1`) for that reason: exact, 1.79x on its stage, and inside the
drift end to end. The next pass on this path should be the two stages that still dominate
(`notes/prefill-serving-baseline.md` 2.4: routed MoE 42.9 %, chunk GEMMs 26.9 %), where the
same 1.8x would be worth 20 %+ instead of 3 %.

## Wide chunk GEMM tile (32 tokens), behind `LING3_GEMM_WIDE`, 2026-11-29

`LaunchGemm` tiles at most 8 tokens (`kMaxGemmBatch`), so a 32-token chunk issues four
launches per matrix and each launch re-reads the whole matrix from HBM: 561 672 launches
and 26.9 % of the pass at width 32 (`notes/prefill-serving-baseline.md` 2.4).
`LaunchGemmWide` (`src/hip/kernels.hip`) keeps the same per-row arithmetic but reads each
weight block once per 32-token tile:

- **Q8_0** (every dense projection, both FFNs, the router and the shared expert in the
  Q4_K_M file are Q8_0): `GemmWideQ8_0Kernel` runs four warps per output row, eight tokens
  per warp, against activations prepared once per tile by
  `QuantizeGemmActivations32Kernel` -- the same per-32-value rounding `DotRow<kQ8_0>`
  does inline, so the prepared dot is the per-row dot. Each token keeps DotRow's chain:
  lane-strided blocks, `d * scale * total`, the same shuffle tree.
- **Q4_K/Q6_K**: `GemmKernel` is instantiated at `BATCH=32` with the prepared 256-block
  activations it already uses, quantised once for the tile instead of once per 8-row
  slice. A thread owns one weight block for the tile's 32 tokens, so nothing about a
  row's dot changes.
- `PrefillChunk` sends all its chunk GEMMs through one dispatcher; the token path and
  batches that are not a multiple of 32 stay on `LaunchGemm` for the tail.

Exactness, measured:

| check | result |
| --- | --- |
| operator: wide M=32 vs four 8-row `LaunchGemm` slices, Q8_0/Q4_K/Q6_K (6 rows x 2560 cols) | **0 of 192 values differ, worst abs diff 0** per type |
| operator: Q8_0 ladder rows 8/64/512/4096 | **0 of 131 072 values differ** at each row count |
| golden set 4/4 (plain, arithmetic, tool-call, thinking-on), 24 greedy tokens, chunked at width 32, narrow and wide | **4/4 both** |
| `ctest -R '^ling3_air'` | **12/12** |

The operator suite's six older failures (delta rule x2, router x2, MoE gather, and the
`gemm Q8_0` host-reference expectation, which compares a quantised dot against a float
reference) are unchanged by this work.

GEMM tile cost, operator bench of one 4096x2560 Q8_0 matrix (11 MB), HIP events over five
reps:

| tile | ms/call | ms/token |
| --- | --- | --- |
| 1 token | 0.034 | 0.034 |
| 8 tokens (narrow) | 0.181 | 0.0227 |
| 32 tokens (wide) | 0.141 | **0.0044** |

pp2048 interleaved A/B at width 32, one 2 420-row pass, same binary, alternating runs so
clock drift cannot be read as the flag's effect:

| pass | run 1 | run 2 | run 3 | median |
| --- | --- | --- | --- | --- |
| narrow | 50.402 s / 48.01 tok/s | 50.413 s / 48.00 | 50.452 s / 47.97 | **48.00 tok/s** |
| wide | 36.835 s / 65.70 tok/s | 36.885 s / 65.61 | 36.868 s / 65.64 | **65.64 tok/s** |

**+36.7 %** on the pass (13.57 s), and all three wide runs are ahead of every narrow one.
The saving is 27 % of the 50.4 s narrow pass, essentially the 26.9 % share the profile
attributed to the chunk GEMMs. The operator bench alone (5.2x per token) predicts ~11 s;
the chunk gets the rest because it also stops re-fetching each matrix once per 8-token
slice, which the bench's single-call timing cannot see. Left opt-in as asked
(`LING3_GEMM_WIDE=1`); this is the evidence a follow-up needs to make it the default, and
the same 32-row tile is what the 256-row prefill plan in
`notes/prefill-serving-baseline.md` 2.4 assumes.

## Vectorised grouped pair dots, behind `LING3_EXPERT_DOT2`, 2026-11-29

The grouped stage is dot/latency-bound (previous entry: 2.2x from grouping, then flat in
chunk width), so this pass rewrote the dot's load shape and left its arithmetic alone.

`DotRowPreGroupQ4K2`/`Q6K2` (`src/hip/kernels.hip`, selected by `LaunchGroupedExpertGemv`
through `LING3_EXPERT_DOT2=1`):

- **Activations as vectors.** A lane's item is 32 consecutive int8 values of one
  `(block, group)`, so they are two 16-byte `uint4` loads instead of 32 scalar byte loads.
  Each scalar load touched its own cache sector -- a warp's 32 lanes each hold a different
  `(block, group)` item, so 32 lanes fetched 32 different sectors for one instruction. Per
  item per pair the load count drops 32 -> 2.
- **Packed codes as words.** The 32 Q4 codes of a group are eight 4-byte-aligned words (the
  block is 144 bytes and the row 16-byte aligned, so `qs` at offset 4 is word-aligned) and
  the four nibble codes per word are one shift and one `0x0F0F0F0F` mask, hoisted out of the
  pair loop. Q6_K extracts each group's 16 codes once for all pairs rather than once per
  pair, and reads the group's 16 activations as one `uint4` per pair.
- **Pair batch 4** (`kGroupedPairs2`), not 8. Measured, the wider batch loses more to
  occupancy than it gains from reloading weights less: 8 pairs 8.925 ms/row, **4 pairs
  8.217**, 2 pairs 8.632 (one 2 420-row pass each, same binary shape).

Exactness is by construction and measured: the item-to-lane mapping, the item order and the
per-pair float expression are the ones the scalar form uses, and `sum_qa` is an exact
integer sum, so only the code/activation products may be reordered. Operator suite (14 rows,
4 experts, top-2, so buckets reach ~12 pairs and the 4/2/1-pair paths all run):

| check | result |
| --- | --- |
| grouped MoE (scalar pair dots) vs per-row `LaunchMoeGather` | **worst diff 0** |
| grouped MoE with `LING3_EXPERT_DOT2=1` vs per-row | **worst diff 0** |
| grouped MoE with `LING3_EXPERT_DOT2=1` vs the scalar grouped path | **worst diff 0** |

GPU time (`LING3_MOE_TIMING=1`, chunk 32, one 2 420-row pass, same binary, alternating):

| routed-MoE stage | ms/row | |
| --- | --- | --- |
| scalar pair dots (default) | 9.445 | |
| `LING3_EXPERT_DOT2=1` | **8.232** | **1.15x** |

pp2048 at width 32, interleaved, one 2 420-row pass each, median of 3:

| pass | run 1 | run 2 | run 3 | median |
| --- | --- | --- | --- | --- |
| default | 65.65 tok/s | 65.61 | 65.59 | 65.61 |
| `LING3_EXPERT_DOT2=1` | 71.94 | 71.89 | 71.89 | **71.89** |

**+9.6 %** end to end, which is the stage's share times 1.15x, so the two measurements agree.
Golden set (chunked at width 32, 24 greedy tokens): **4/4 token-identical** with the flag on
and off; `ctest -R '^ling3_air'` 12/12 (8 skipped without their model env, as recorded
above).

**The 1.25x stage bar was not reached, and the cause is the bucket shape at width 32, not the
dot.** A 32-row chunk casts 256 selections over 512 experts, so the average bucket is 1.27
pairs and 60 % of pairs sit in a bucket of one: the pair batch, which is the only thing that
amortises a weight load, barely engages, and 60 % of the work runs in the 1-pair tail where
the vectorised loads are the entire win. The same dot at width 256 (buckets ~4 pairs) still
has to be measured; the pair-batch width it wants is a different trade there. What this pass
also rules out: the byte-granular activation loads were worth 1.15x, so the remaining 8.2
ms/row is not load *count* -- it is per-warp latency with too little work per warp (a working
warp owns one row and ~81 items at width 32). The next lever is more parallelism per row
(two warps over disjoint item ranges with the same reduction tree, 16 + 16 lanes folding
`lane + lane + 16` first, which keeps every bit), not more vectorisation.

Left opt-in as asked (`LING3_EXPERT_DOT2=1`); it is exact and +9.6 % on pp2048, which is the
evidence a follow-up needs to make it the default.

## KDA chunkwise (UT-transform) delta rule: 11.6x on the stage, pp2048 169.8 -> 219.2 tok/s (2026-11-29)

Prefill at chunk 256 was 14.25 s per 2420-row pass and `DeltaRuleChunkKernel` was 3.4 s of it
(24 %): one block per head, thread `j` walking state column `j` through all 256 rows in order,
two dependent global accesses per state element per row, 350 launches per pass. That is a
latency chain, not arithmetic, so the row-sequential form is the thing to replace rather than
tune.

**What was built** (`DeltaRuleChunkwiseKernel`, `LaunchDeltaRuleChunkwise`, behind
`LING3_KDA_CHUNKWISE=1`). The chunked delta rule as flash-linear-attention writes it: the chunk
is split into sub-chunks of 16 rows; inside a sub-chunk the coupling is carried by two 16x16
Gram matrices and the deltas solved in closed form; between sub-chunks the state carries the
decay and the rank-16 update. With `cum_r[i]` the decay cumulated inside the sub-chunk and `M`
the state at its start:

| quantity | definition |
| --- | --- |
| `kn[r][i]`, `kc[r][i]` | `k_r[i] e^{-cum_r[i]}`, `k_r[i] e^{cum_r[i]}` |
| `qc[r][i]` | `q_r[i] e^{cum_r[i]}` |
| `A[s][u]` (u < s) | `kn[u] . kc[s]` — strictly lower part of the UT transform |
| `B[t][u]` (u <= t) | `qc[t] . kn[u]` — the intra-sub-chunk output weight |
| `delta[s]` | `beta_s (v_s - M kc[s] - sum_{u<s} A[s][u] delta[u])` — forward substitution |
| `o[t]` | `(M qc[t] + sum_{u<=t} B[t][u] delta[u]) / sqrt(D)` |
| `M[j][i]` | `+= e^{cum_last[i]} sum_u kn[u][i] delta[u][j]` |

so the only sequential step left is the substitution, 16 deep, with all 128 state columns and
all 32 heads in parallel. Each sub-chunk per head is then four matmuls over the 128x128 state
(one thread per state column, 16 accumulators in registers), which is what removes the
dependency chain: the state is touched twice (read for `M kc` and `M qc`, read+written for the
update; the update and the output read share one pass) instead of twice per row.

**`kSub = 16` is a numeric constraint, not a tuning choice.** The model's gate is
`sigmoid(x) * kda.gate_lower_bound` with the bound at **-5** (measured on the real dumps: g in
[-5.0, -1.4e-8], mean -0.54), so 16 rows cumulate to at worst -80 and both `e^{cum}` and
`e^{-cum}` stay inside fp32 (|exponent| < 88 for both factors, with ~100x headroom on the
update's partial sums). At 32 rows the worst case is -160 and `e^{-cum}` is `inf`. This is why
the sub-chunk is 16 rows; the bench's `worst` mode pins every gate at -5 to check the extreme.

**Bench** (`tools/kda_bench.hip`, committed, standalone hipcc, the model's own shape: 32 heads,
head_dim 128, kda_inner 4096; kernel-only HIP events, median of 20). `row-seq` is
`DeltaRuleChunkKernel` copied verbatim; gates from the model's distribution
(`-5 sigmoid(N(0,1.5))`), and `worst` = every gate at the bound:

| rows | row-seq ms | chunkwise ms | speedup | out max abs | state max abs | state rel |
| --- | --- | --- | --- | --- | --- | --- |
| 32 | 1.418 | **0.133** | 10.7x | 1.4e-06 | 3.0e-06 | 1.3e-06 |
| 64 | 2.816 | **0.255** | 11.0x | 2.3e-06 | 4.4e-06 | 2.1e-06 |
| 128 | 5.605 | **0.495** | 11.3x | 2.7e-06 | 2.1e-06 | 1.5e-06 |
| 256 | 11.240 | **0.984** | **11.4x** | 2.7e-06 | 3.0e-06 | 1.5e-06 |
| 256 (`worst`) | 10.976 | **0.946** | 11.6x | 6.0e-07 | 1.8e-07 | 2.2e-07 |

The differences are the reordering's own fp32 noise, not a change of algorithm: both forms
compute the same recurrence, so the state after 256 rows agrees to 3e-06 absolute (1.5e-06
relative) and the extreme-decay case is *more* accurate, since every term is smaller.

**Operator suite** (`tests/operator_gpu_test.cpp`, model shape 32 x 128, 32 rows, gates in
[-5, 0]): `delta chunkwise vs step out` **1.43e-06**, `state` **2.21e-06** (the existing
bit-exact `delta chunk vs step` checks stay at 0). The suite also prints the 256-row timings:
`row-seq 10.971 ms -> chunkwise 0.941 ms` per chunk, **11.7x**.

**In situ**, pp2048 fixture (2 420 prefill rows, chunk 256, cold), `tools/bench_report.py`,
median of 3, GPU exclusive, same session, one after the other:

| KDA recurrence | pass | tok/s | stage (35 layers x 9.45 chunk-passes) |
| --- | --- | --- | --- |
| row-sequential (default) | 14.249 s | 169.84 | 3.63 s (from the operator-suite kernel time) |
| chunkwise (`LING3_KDA_CHUNKWISE=1`) | **11.039 s** | **219.18** | **0.31 s** |

The 3.21 s the pass loses is the 3.3 s the stage predicts, i.e. **the stage is 11.6x faster and
prefill crosses 200 tok/s** (criterion (c): pp2048 median of 3 at chunk 256 > 200 tok/s). The
three passes in each row were 14.235/14.259/14.249 and 11.062/11.041/11.039 s, so the spread is
0.2 %.

Correctness and the rest of the gate:

| check | result |
| --- | --- |
| golden set, 24 greedy tokens, 4 pinned cases, `LING3_KDA_CHUNKWISE=1` | **4/4 token-identical** (and 4/4 without the flag) |
| decode `tg128` in the same runs | 18.14 -> **18.15** tok/s (unchanged; the decode path still runs `LaunchDeltaRuleStep`) |
| `ctest -R '^ling3_air'` | **12/12 passed** |

Two caveats for whoever compares these numbers later:

- This session's baseline is **169.84** against the 172.3 tok/s recorded for the same tree in
  `ce8b672`, i.e. the box is ~1.5 % slow right now; only the within-session A/B is usable.
- The knob stays `LING3_KDA_CHUNKWISE=1` (off by default) in this commit. The evidence above
  supports making it the default (golden 4/4, ctest green, decode untouched, 1.29x on prefill),
  but the default flip should be its own commit so a revert does not take the kernel with it.

**Not done, and why.** No WMMA: the four matmuls are 128-deep dots against 16-row operands, and
`v_wmma_f32_16x16x16_f16` would round the operands to fp16 (the measured fp32 reordering error
is already 3e-06, and the acceptance bar is token identity on the golden set). At 0.31 s the
stage is now ~3 % of the pass, so the next lever is elsewhere (the routed MoE and the chunk
GEMMs); a wider sub-chunk would need a per-element decay shift to keep both `e^{cum}` and
`e^{-cum}` representable, which is the one piece of headroom left in this kernel if the stage
ever matters again.

## Chunkwise KDA: 11.4x on the stage, 172.3 -> 219.2 tok/s (2026-11-29)

`DeltaRuleChunkwiseKernel` replaces the row-sequential walk for prefill: sub-chunks of 16 rows,
the intra-sub-chunk coupling in two 16x16 Gram matrices (A = strictly-lower UT transform, B = the
output weight) solved by a 16-deep forward substitution across all 128 state columns and all 32
heads, and the inter-sub-chunk part from the carried state (M kc, M qc, M += e^{cum_last} (kn^T
delta)) - four matmuls over the 128x128 state per sub-chunk, one thread per column, 16 accumulators
in registers. Sub-chunk 16 is forced by numerics, not tuning: the gate is sigmoid(x)*-5, so 16 rows
cumulate to at worst -80 and both e^{cum} and e^{-cum} stay inside fp32 (32 rows reach -160 -> inf).

| check | result |
| --- | --- |
| standalone 256 rows (`tools/kda_bench.hip`) | 11.240 -> **0.984 ms (11.4x)**; state max abs 3.0e-06, out 2.7e-06; worst-case gate -5: 10.976 -> 0.946, diff 1.8e-07 |
| operator suite | chunkwise vs 32 per-token steps: out 1.43e-06, state 2.21e-06; 256-row 10.971 -> 0.941 ms |
| pp2048, chunk 256, median 3 | 169.84 -> **219.17** (11.04 s per pass; the 3.21 s saved is the 3.4 s stage down to ~0.31 s) |
| golden set | **4/4** token-identical (with and without the knob) |
| decode | 18.15 vs 18.14 (decode still runs `LaunchDeltaRuleStep`) |
| ctest | 12/12 |
| live :8080, 2 414-token prompt | **220.43** `prompt_tokens_per_second` |
| deployed | install digest `760c1c363e65` |

Now default (`LING3_KDA_CHUNKWISE=0` restores the row walk). Remaining pass at 11.0 s: MLA ~3.2 s,
wide GEMM ~2.8 s, routed experts ~1.5 s, conv/epilogues/misc ~3.5 s. Next: tiled/flash MLA and a
WMMA dense GEMM on the Q8_0 projections.

## Tiled (flash-style) MLA chunk attention: 3.03x on the stage, 219.2 -> 268.4 tok/s (2026-11-29)

`MlaChunkAttendKernel` ran one block per (row, head) and re-read every cache row once per
query *and* once per head: ~216 GB of L2 traffic per MLA layer at pp2048, i.e. ~700 GB/s
over the pass, which is what the 2.16 s stage actually spent its time on (660 GFLOPS of
fp32, 4.5 % of the part's fp32 peak). `AbsorbQRowsKernel` was the same shape: one block per
(row, head) with a 128-deep dot per thread, 80 GFLOPS, 0.89 s.

`LaunchMlaTiledAttend` (`src/hip/attention.hip`, `LING3_MLA_TILED=1`) replaces both with one
kernel: one block per (head, 16 query rows), 256 threads, key tiles of 16 in LDS.

- **Query absorbed in the block.** 16 rows x 128 nope dims x `attn_k_b` are done by the
  block itself (32 absorbed values per thread), and the rope half is copied next to them, so
  the query tile has the cache's own 576-wide layout and `LaunchMlaAbsorbQRows` leaves the
  path. The 36 KB tile buffer then becomes the key/value tile, and after the loop the
  latent result, so one buffer serves all three.
- **16x fewer cache reads.** A cache row is read once per 16 queries instead of once per
  query, which is the whole point: the stage was bandwidth bound, not ALU bound.
- **Online softmax**, running max/sum per row, accumulators rescaled by
  `exp(m_old - m_new)` per tile; the causal mask is `key <= position0 + row` evaluated in the
  tile, and rows of the last query tile that are entirely past their limit get probabilities
  zeroed (the bug the len-2420 bench case caught: leaving them stale added the *previous*
  tile's probabilities times the *current* tile's values, 7.0 absolute).
- **Latent sum and value absorb fused**: the [16][512] latent goes to LDS only, and lane
  `t/16` owns query row `t/16` and outputs `[(t%16)*8, +8)` of it.

Thread map per block: absorb `(t/16, t%16)` owns 32 of 512 absorbed values of query row
`t/16`; scores `(t/16, t%16)` owns the 36 query dims of one row and the 16 lanes of a group
reduce the tile's 16 key scores with an xor butterfly; values `(t%128, t/128)` owns latent
columns `[4*(t%128), +4)` of query rows `[8*(t/128), +8)` = 32 fp32 accumulators.

**Standalone** (`tools/mla_bench.hip`, 256 rows x 32 heads, medians of 5, real config: 32
heads, 512 latent + 64 rope, 128 value per head). Both sides are the whole stage — query
absorb plus attention vs the fused tiled kernel:

| cache | current | tiled | speedup | max abs | max rel |
| --- | --- | --- | --- | --- | --- |
| 512 | 20.619 ms | **5.205 ms** | **3.96x** | 4.2e-06 | 1.3e-03 |
| 2048 | 65.707 ms | **20.732 ms** | **3.17x** | 3.3e-06 | 1.0e-03 |
| 2420 | 78.203 ms | **25.102 ms** | **3.12x** | 3.6e-06 | 7.5e-04 |

The differences are the fp32 reordering plus the online softmax's own rounding, not a change
of algorithm: 3.6e-06 absolute on the layer output (the relative figure is large only where
the output itself is near zero).

**In situ**, pp2048 fixture (2 420 rows, chunk 256, cold), interleaved same-binary A/B
(`LING3_MLA_TIMING=1`, one event pair per layer, so neither path pays a per-row sync):

| MLA stage | chunks | total ms/pass | ms/row |
| --- | --- | --- | --- |
| per-(row, head) `LaunchMlaAbsorbQRows` + `LaunchMlaChunkAttend` | 10 | 3 028.5 / 3 054.4 | 1.251 / 1.262 |
| tiled `LaunchMlaTiledAttend` | 10 | **999.0 / 1 000.5** | **0.413** |

**3.03x on the stage**, 2.03 s of an 11.0 s pass. End to end, all three pairs, same session:

| prefill | run 1 | run 2 | run 3 | median |
| --- | --- | --- | --- | --- |
| tiled off | 219.51 | 219.41 | 219.11 | 219.41 (11.03 s/pass) |
| tiled on | **268.44** | **268.49** | **268.35** | **268.44 (9.02 s/pass)** |

Gates:

| check | result |
| --- | --- |
| golden set (plain, arithmetic, tool-call, thinking-on), 24 greedy tokens | **4/4 token-identical**, tiled on and off |
| decode `32 steps` in the same runs | 18.17-18.20 -> **18.17-18.18 tok/s** (unchanged; decode still runs the per-row path) |
| `ctest -R '^ling3_air'` | **12/12 passed** |
| operator suite | `mla chunk attention bit-identical 0`, `mla absorb rows bit-identical 0` — the old kernels are untouched, so the flag-off path is bit-for-bit what it was |
| pp2048 median of 3, chunk 256 | **268.4 tok/s** (criterion: > 260) |

**Why fp32 SIMT tiles and not `v_wmma_f32_16x16x16_f16`.** The approved direction was the
matrix cores with the latent cache converted to fp16. That needs the wave32 f16 operand
fragment map, which is *not* the iu8 map this tree measured (`kernels.hip` says so
explicitly) and costs a probe plus a derivation before any kernel can be written; inside the
timebox the register-blocked fp32 tiling was the version that could be finished and
*verified*, and it keeps the cache in fp32 (3.6e-06 output drift instead of fp16's ~1e-03,
which is what makes the 4/4 golden identity safe). The ALU headroom is still there —
the inner loop runs ~0.5 LDS cycles per FMA with 36 query dims per score lane, so it is
roughly half LDS-throughput bound, and a WMMA version would be worth re-measuring now that
the traffic problem is gone.

Left opt-in (`LING3_MLA_TILED=1`): 3.03x on its stage, 219.4 -> 268.4 tok/s end to end,
golden 4/4, ctest green, decode untouched. Flipping the default is its own commit so a
revert does not take the kernel with it (the KDA precedent). Next on this path: the wide
chunk GEMM (~2.8 s of the 9.0 s pass) and the routed experts (~1.5 s); the MLA stage is now
1.0 s.

## Tiled MLA: 3.03x on the stage, 219.2 -> 271.0 tok/s (2026-11-29)

`LaunchMlaTiledAttend` replaces the per-row MLA chunk attention: one block per (head, 16 query
rows), 256 threads, absorbs its own queries with `attn_k_b` (so `LaunchMlaAbsorbQRows` leaves the
path), then walks 16-key LDS tiles over the cache to the last row's causal limit with an online
softmax (running max/sum, rescaled accumulators), keeping the latent sum and value absorb in the
block and writing `bgated` directly. A cache row is read once per 16 queries instead of once per
query: the stage was L2-bandwidth bound (~700 GB/s, 660 GFLOPS), not ALU bound. fp32 SIMT tiles,
not fp16 matrix cores: the gfx1151 wave32 f16 fragment map is undocumented here and the iu8 map does
not carry over.

| check | result |
| --- | --- |
| bench (`tools/mla_bench.hip`, 256 rows) | 512 keys 20.619 -> 5.205 ms (3.96x); 2048 65.707 -> 20.732 (3.17x); 2420 78.203 -> 25.102 (3.12x); max abs 3.3e-06..4.2e-06 |
| in situ (LING3_MLA_TIMING=1, chunk 256) | 3 028 -> **999 ms per pass (3.03x)** |
| pp2048, chunk 256, median 3 | 219.41 -> **270.97** (8.93 s per pass) |
| golden set | **4/4** token-identical with the knob on and off |
| decode | 18.17-18.20 unchanged |
| live :8080, 2 414-token prompt | **268.84** `prompt_tokens_per_second` |
| deployed | install digest `03a0fe82d5c0` |

Now default (`LING3_MLA_TILED=0` restores the per-row path). Remaining pass at 8.9 s: wide GEMM
~2.8 s, routed experts ~1.5 s, conv/epilogues/quant ~2.5 s, KDA ~0.3 s. Next: the dense GEMM on the
int8 tile (Q8_0 projections, the same weight reuse the expert path got).

## Tiled MLA at 32 query rows per block: 1.66x on the stage, 553 -> 608 tok/s (2026-11-29)

The tiled kernel reads a cache row once per 16 queries and the stage is still L2-bandwidth
bound, so the same kernel now runs with 32 query rows per block (`LING3_MLA_TILED32=1`,
`MlaTiled32AttendKernel`): a cache row is fetched once per 32 queries, half the traffic.

The extra rows are carried by **doubling the threads to 512, not by widening the per-thread
tiles**: the block is two 16-row query groups, and both score the same 16-key LDS tile. The
per-thread register budget is therefore the 16-row kernel's exactly — 36 query dims
(`qreg`) plus 32 latent accumulators (`acc[8][4]`) — and no lane spills. Thread map, one
block = head x 32 queries x 512 threads:

- **absorb**: `(r = t/32, ci = t%32)` owns 16 of the 512 absorbed values of query row `r`,
  run one 16-row group at a time: the absorbed query the block needs in shared memory is 576
  wide, and 32 rows of it would be 72 KB. Two 36 KB stagings, each followed by the group's
  lanes taking their own 36 dims into registers, keep the block at 46 KB.
- **scores**: `(r = t/16, c = t%16)` owns the 36 query dims of row `r`, so the 16 lanes of a
  group reduce the tile's 16 key scores with the xor butterfly, exactly as before.
- **values**: `(i4 = t%128, qg = t/128)` owns latent columns `[4*i4, +4)` of query rows
  `[8*qg, +8)` — `qg` now spans 0..3 for the 32 rows, so the accumulators are unchanged.
- **online softmax**: one lane per query row for 32 rows; each row's mask limit, running
  max/sum and rescale are the 16-row kernel's, and the key tiles are walked in the same
  order, so every row's accumulation order is unchanged.
- **normalise + value absorb**: the 32-row latent result (64 KB) does not fit the 46 KB
  buffer, so it runs one 16-row group at a time — the group's accumulator lanes write 16
  rows of latent into the tile, and that half of the block reads it back for the `[8]`-output
  dot it already owns. Same dot, same order.

Because no arithmetic changed, only how many queries share a fetch, **the output is
bit-identical to the 16-row tiled kernel** (measured drift 0 over 512 rows x 32 heads x 128
outputs, and asserted in the operator suite).

**Resources** (`hipcc -O3 --offload-arch=gfx1151 -Rpass-analysis=kernel-resource-usage`):

| kernel | VGPR | SGPR | scratch | spills | waves/SIMD | LDS/block |
| --- | --- | --- | --- | --- | --- | --- |
| `MlaTiledAttendKernel` (16 rows, 256 thr) | 154 | 46 | 0 | 0 | 9 | 46 272 B |
| `MlaTiled32AttendKernel` (32 rows, 512 thr) | **151** | 46 | **0** | **0** | **9** | 47 488 B |

The 32-row block neither spills nor loses occupancy: 47 488 B of dynamic LDS stays under the
48 KB default, and 512 threads at 151 VGPRs is the same 9 waves/SIMD as 256 threads at 154.

**Standalone** (`tools/mla_bench.hip`, 512 rows x 32 heads, medians of 3 x 5 reps, two
independent runs; both tiled kernels also absorb the query, so each column is the whole
stage):

| cache | current (ms) | tiled16 (ms) | tiled32 (ms) | tiled32 vs current | tiled32 vs tiled16 | max abs vs current |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 33.48 / 33.24 | 8.08 / 8.06 | **5.25 / 5.21** | **6.38x / 6.38x** | 1.54x | 5.05e-06 |
| 2048 | 118.72 / 117.78 | 39.95 / 39.61 | **22.60 / 22.59** | **5.25x / 5.21x** | 1.77x | 3.70e-06 |
| 2420 | 144.52 / 145.52 | 47.73 / 47.70 | **27.07 / 27.07** | **5.34x / 5.37x** | 1.76x | 4.41e-06 |

The 16 -> 32 step is 1.54x on the shortest cache and 1.76-1.77x on the two long ones: at 512
keys the block is still paying fixed costs (query absorb, the two stagings, the prologue),
and from 2048 keys the halved fetch dominates. `tiled32 vs tiled16` drift is `0.00e+00` on
all three.

At 40 rows -- two 32-row blocks, the second a partial tile 8 rows deep, so the mask and the
empty trailing rows of a group are exercised -- tiled32 is still ahead of tiled16 everywhere:
1.25 vs 1.48 ms (512), 4.07 vs 5.12 (2048), 4.70 vs 5.72 (2420), drift `0.00e+00`, max abs
2.15e-06..3.64e-06. The gain is smaller because the tail block's 8 live rows still pay the
whole block's prologue; real chunks only have that shape in their last pass.

**In situ**, pp2048 fixture (2 420 rows, chunk **512**), interleaved same-binary A/B with one
event pair per layer (`LING3_MLA_TIMING=1`), two rounds:

| MLA stage | chunks | total ms/pass | ms/row |
| --- | --- | --- | --- |
| tiled16 | 5 | 957.1 / 972.2 | 0.396 / 0.402 |
| **tiled32** | 5 | **582.3 / 582.6** | **0.241 / 0.241** |

**1.64-1.67x on the stage** (375-390 ms of the 4.35 s pass), and the stage's share of the
pass drops from 22 % to 15 %. End to end, three interleaved pairs at chunk 512:

| prefill | run 1 | run 2 | run 3 | median |
| --- | --- | --- | --- | --- |
| tiled16 | 553.26 | 552.40 | 552.71 | 552.71 (4.38 s/pass) |
| **tiled32** | **607.77** | **607.80** | **605.38** | **607.77 (3.98 s/pass)** |

Gates:

| check | result |
| --- | --- |
| golden set (plain, arithmetic, tool-call, thinking-on), 24 greedy tokens | **4/4 token-identical**, knob on and off |
| decode, 32 steps, no prefill env | 19.41 / 19.41 / 19.39 tok/s (band 19.3-19.5); long-context decode inside the pp runs 18.15-18.18 for both paths and every pair |
| `ctest -R '^ling3_air'` | **12/12 passed** (the same 8 fixture-dependent skips as before) |
| operator suite | `mla tiled16 attend max abs 5.07e-07`, `mla tiled32 attend max abs 5.07e-07`, `mla tiled32 identical to tiled16 0`; the 7 unrelated failures (delta rule, router, moe gather, gemm Q8_0, grouped wmma) are identical at base `6f18ce1` |
| pp2048 median of 3, chunk 512 | **607.5 tok/s** (criterion: > 590) |
| MLA stage, in situ | **1.66x** (criterion: >= 1.4x) |

Left opt-in (`LING3_MLA_TILED32=1`, the 16-row kernel stays the default and `LING3_MLA_TILED=0`
still selects the per-row path): 1.66x on its stage, 553 -> 608 tok/s end to end, golden 4/4,
ctest green, decode untouched. Remaining pass at 3.98 s: the MLA stage is 0.58 s of it, so
the wide chunk GEMM and the routed experts are now the two stages to look at. Flipping the
default is its own commit.

## 32-query MLA block: 553.4 -> 607.2 tok/s (2026-11-29)

`MlaTiled32AttendKernel` runs 512 threads as two 16-row query groups scoring the same 16-key LDS
tile, so a cache row is fetched once per 32 queries instead of once per 16. Extra rows are carried by
threads, not wider per-thread tiles, so the register budget is unchanged: **151 VGPR, 0 scratch, 0
spills, 47 488 B LDS**, and the per-row score/softmax/value order over the same key tiles is
unchanged, so the output is **bit-identical** to the 16-row block (operator drift 0).

| check | result |
| --- | --- |
| bench, 512 rows x 32 heads, cache 512/2048/2420 | tiled32 5.23/22.57/27.05 ms vs tiled16 8.03/39.75/47.74 (1.54x/1.77x/1.76x), vs the old per-row 33.87/117.94/145.43 |
| in situ stage, chunk 512 | 973 -> **582 ms per pass (1.67x)** |
| pp2048, chunk 512, median 3 | 553.4 -> **607.2** (3.99 s per pass) |
| golden / decode / ctest | 4/4 with the knob on and unset / 19.39-19.40 unchanged / 12/12 |
| live :8080, 2 414-token prompt | **609.09** `prompt_tokens_per_second` |
| deployed | install digest `39d9b0c960db` |

Remaining pass at 3.99 s: dense GEMM ~1.54 s (39 %), routed experts ~1.10 s (28 %), MLA ~0.58 s
(15 %), the rest ~0.77 s. 1000 tok/s would need the pass at 2.42 s (1.64x); the dense tile at 256
rows is the next measured lever, but the expert stage is latency-bound and the remaining stages are
each within ~1.5-2x of their measured bounds.

## Two measured micro-structural fixes: MLA key staging 1.06x, KDA 32-row sub-chunks rejected
## (2026-11-29)

The 1024-row chunk left the pass at 3.67 s (660 tok/s) with the MLA stage at 0.56 s and the KDA
delta rule at 0.34 s. Two hypotheses about *why* those two stages cost what they cost were tested
one at a time, each behind its own knob and each measured in situ with `rocprofv3 --kernel-trace`
on the same binary that produced the end-to-end number.

### MLA key-tile staging in 128-bit loads: 548.8 -> 518.6 ms, 1.06x (kept, `LING3_MLA_STAGE4`)

`MlaTiled32AttendKernel` staged every 16-key tile with one scalar `cache[...]` load per element per
lane (18 loads of 4 B over the block's 512 threads). A cache row and a tile row are both 576 floats
and 16-byte aligned, so a float4 index names the same (row, dim) in both and one 128-bit load
stages four elements: 4.5 reads per lane, same LDS layout, same values. The prologue's 36 per-lane
query dims became nine float4 reads of the tile row as well.

| check | result |
| --- | --- |
| kernel trace, 2 420 rows, chunk 1024 | MLA `MlaTiled32AttendKernel` **548.8 -> 518.6 ms** per pass (1.06x) |
| pp2048, chunk 1024, single runs | 658.9 (staging off) -> **668.6** tok/s (staging on) |
| operator suite | `mla tiled32 identical to tiled16 0`; new `mla scalar key staging identical 0` (both staging modes produce the same bytes) |
| golden set 4/4 / decode / ctest | 4/4 with the knob on and off / 19.43-19.44 tok/s unchanged / 12/12 |
| `LING3_MLA_STAGE4=0` | restores the scalar staging for an in-binary A/B |

**The hypothesis was wrong about the bound.** If the stage were key-load bound, cutting the loads
3.6x would have been worth far more than 6 %. It is not: the two 16-row query groups' score dot,
the xor butterfly and the online softmax dominate, and the staging loop overlaps with them. Nothing
here is left to win on the load width, and the remaining 0.52 s of the stage would need a different
block shape (more query rows per block, i.e. fewer cache reads) rather than cheaper loads.

### KDA 32-row sub-chunks with a half-way rescale: built, 1.05x *slower* and it overflows in the
### worst-case gate regime -- reverted (not in the tree)

The chunkwise delta rule uses 16-row sub-chunks because the gate (`sigmoid(x) * -5` per row)
cumulates to -160 over 32 rows, which overflows `e^{-cum}`. A 32-row kernel was written that
references every stored factor to the sub-chunk's *half-way* cumulative gate instead of to zero
(`kn = k e^{ref - cum}`, `kc = k e^{cum - ref}`, `qc = q e^{cum - ref}`, with the two ends carried
as per-dim scalars `e^{ref}` and `e^{cum_last - ref}` applied to the state cell and the update), so
each stored factor spans at most 16 rows of decay -- the bound the 16-row kernel already relies on
-- while every A/B entry stays a product of two stored factors for the same `i`, so the shift
cancels inside the dot. `delta`/`dot` moved to registers (LDS 58 368 B, one block per CU as
before). Measured on the same fixture and binary:

| check | 16-row (shipped) | 32-row sub-chunk |
| --- | --- | --- |
| kernel trace, 2 420 rows, chunk 1024 | **339.5 ms** per pass (105 launches) | 356.4 ms per pass (1.05x *slower*) |
| pp2048, chunk 1024 | 658.9 tok/s | 637.6 tok/s (single run, isolating the lever) |
| golden set, 24 steps | 4/4 | 4/4 (the model's own gate range does not overflow) |
| operator suite, worst-case gate (`sigmoid(x) * -5`) | `delta chunkwise vs step out 1.43e-06` | **out `inf`** -- the test's strong-gate case overflows inside the shifted frame |

Reverted rather than left behind a knob: a path that produces `inf` on the adversarial gate range is
worse than a missing one (the same rule the chunked-forward attempts were reverted under), and it
was slower anyway. Two readings worth keeping:

- **The state sweeps are not this stage's bound.** Halving them (the only thing a wider sub-chunk
  buys) did not help, while the intra-sub-chunk work grows: the UT substitution is O(kSub^2) per
  row and the A/B pass is O(kSub) per row, so 32 rows cost 2x of both. The 16-row form is at a
  local optimum for this decomposition, not at a wall.
- **A single shift is not enough at 32 rows.** Halving the exponent range keeps the *stored* factors
  inside fp32 (|exponent| <= 80) but the strong-gate case still overflows in the shifted frame, so a
  real 32-row form needs a two-level shift (per 16-row half, with the cross-half block referenced to
  the boundary) -- more machinery than the 1.05x regression justifies.

### Where the pass stands

| stage (kernel trace, 2 420 rows, chunk 1024) | ms per pass |
| --- | --- |
| dense GEMM | 940 |
| routed experts | 750 |
| MLA attention (after this change) | **519** (was 549) |
| KDA delta rule | 340 (unchanged; the 32-row form lost) |
| `GemmDotRowWideF32` | 240 |
| everything else | ~850 |

pp2048 median of 3 at chunk 1024 stays inside the session's own noise band (658.9 -> 659.3 baseline
against 668.6 with the staging change on a single run); the MLA lever is worth ~1.5 % end to end, not
the 6 % the two stage numbers imply, because the stage is 15 % of the pass. **The 720 tok/s
criterion for this pair of levers was not met**: one lever was worth 1.5 % and the other was
rejected by measurement. The two stages that still have real headroom are the dense GEMM (940 ms)
and the routed experts (750 ms).

## 64-query MLA, 128-bit staging, and the measured plateau (2026-11-29)

`MlaTiledGroupAttendKernel<kGroups>` runs four 16-row query groups (1024 threads) over the same
16-key LDS tile (49 920 B, 155 VGPR, 0 scratch), and the key-tile staging is now 128-bit loads
(`LING3_MLA_STAGE4`, default on; the operator suite checks both staging modes produce the same
bytes). Stage 582.3 -> 561.6 ms with 64 queries, 548.8 -> 518.6 ms with the vector staging; pp2048
607 -> **668.9** median of 3 at chunk 1024. Live 673.44.

Rejected on measurement, both reverted: a 2048-row chunk (routed MoE 911 -> 869 ms only, pass
3.662 -> 3.684 s, -0.5 %; a 2048-row pass puts ~32 rows in the average bucket, so half the buckets
re-stage a second weight tile), and a 32-row KDA sub-chunk with a half-way rescale (1.05x slower and
it still overflows at gate -160; the stage's bound is the O(kSub^2) UT substitution, not the state
sweeps).

**Where the 1.5x to 1000 tok/s would have to come from, measured:** dense GEMM 0.94 s (26 %; 128-row
tile optimal - 256-row +0.9 %, 2D block tile 0.45-1.21x per shape, i.e. compute/occupancy bound), routed
experts 0.75 s (21 %; at the 190-218 GB/s DRAM ceiling with the launch bound), MLA 0.52 s (14 %;
instruction-bound - a 3.6x cut in key loads bought 6 %), KDA 0.34 s (9 %), F32 0.24 s, the rest
0.85 s. Every lever tried in the last three lanes measured <= 10 %; reaching 1000 needs ~1.5x on
every stage at once.
