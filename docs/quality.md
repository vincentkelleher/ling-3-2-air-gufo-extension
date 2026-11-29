# Quality report: Ling 3.2 Air on this engine

What is proven, what is measured, and what is known to be wrong. Every number here
was produced by a committed script or test; the methods are in
[`notes/benchmarks.md`](../notes/benchmarks.md) and the verification log in
[`notes/engine-plan.md`](../notes/engine-plan.md).

Reference implementation: **llama.cpp**, `src/models/bailingmoe3.cpp` (checkout
`e95426f`), CPU build, same GGUF, greedy, same prompt framing.

## 1. Weight handling

| check | result |
| --- | --- |
| tensor map | all **938** tensors (74.87 GiB) mapped and shape-validated; an unexpected or missing tensor is an error |
| storage types | F32, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K — the per-tensor layout of this file; anything else is refused at load |
| dequantization vs Gufo's reference (`quant::Dot`) | **14/14 rows** across the types, including `blk.31.ffn_down_exps` which is Q5_K |
| token embedding row | **bit-exact** against the same reference |
| Q4_0 (the MTP block) | matches an independent `gguf.quants` reference on real block-42 rows to **0.25 %** |

## 2. Tokenizer and chat framing

| check | result |
| --- | --- |
| tokenizer vs the checkpoint's `tokenizer.json` | byte-exact on **184 cases / 9,807 tokens**, including NFC, contractions, CJK, emoji, whitespace edge cases and special tokens |
| chat template vs the model's own Jinja template | byte-identical on **18 cases**: plain, system, thinking on/off, preserved thinking, tool calls, tool responses, images with and without ids, other roles |
| reasoning markers | the vocabulary's token is the 7-byte `<think` + `>` (`156903`), **not** the Qwen-family `<think` + `ing>`; the renderer and prompt builder both use the 7-byte form, and `tests/chat_template_test.cpp` asserts that form present (with the `detailed thinking on` preamble) and `<think` + `ing>` absent, so the absence check cannot pass vacuously |
| tool-call dialect | a rendered call is `<tool_call>` + name + `<arg_key>`/`<arg_value>` pairs, read back into the same name and arguments by `tests/chat_template_test.cpp`; several calls in one turn and the `<tool_response>` framing they answer with are asserted too |
| sampling defaults | temperature 1.0, top_k 20, top_p 0.95, parsed from `general.sampling.*` and asserted |
| token selection | unmodified greedy requests keep the device argmax; everything else is decided by the host's `SamplerState` over the full logit row (`tests/sampling_test.cpp`, GPU-free) |

## 3. Forward pass

Every stage was compared against a numpy reference computed from the same GGUF
(`gguf.quants`), at position 0 unless stated:

| stage | worst difference |
| --- | --- |
| Q8_0 projection GEMV | 1.4e-06 |
| conv1d + SiLU (`[kernel,1,channels]` layout) | 6e-08 |
| L2 norm per head | 1.2e-07 |
| KDA delta rule (state zero) | 3.3e-10 |
| KDA per-head RMSNorm | 3.7e-09 |
| KDA attention output projection | 1.5e-08 |
| residual + `ffn_norm` wiring | 7e-07 |
| MLA q split / kv latent norm | 0 / 1.2e-07 |
| MLA q absorb (`attn_k_b`) | 1.1e-06 |
| MLA scores | 1e-07 |
| MLA value absorb + gate (`attn_v_b`) | 4.2e-07 |
| router ids / weights | exact (against a numpy reference that repeated the old logit-offset bias; re-derived against the reference's own `ffn_moe_logits` — see §4.1) |
| MoE shared expert increment | 1.2e-07 |
| delta-rule state write | 1.9e-09 |
| in-kernel decay vs `exp(gate)` | 6e-08 |
| batched projection vs per-row GEMV (chunk path) | 2.98e-08 |

## 4. Against llama.cpp

Golden set, greedy, identical framing, one id list fed to both sides
(`tools/golden_set_ids.py`):

| case | 24 tokens | first divergence at 64 tokens | at 128 tokens |
| --- | --- | --- | --- |
| arithmetic (`What is 17 times 23?`) | **identical** | **identical** | token 67 |
| plain (`The capital of France is`) | **identical** | token 62 | token 62 |
| tool-call (AAPL with a schema) | **identical** | token 59 | token 59 |
| thinking-on (`Explain why the sky is blue`) | **identical** | token 47 | token 47 |

**All four cases are token-identical for the 24 generated tokens the golden set
asks for** (2026-11-28). Before the router fix below the same harness reported
1/4 with first divergences at tokens 19, —, 16 and 2, so every divergence moved
out of the golden window and 44-62 tokens further out: the residual is now small
enough that only a near-tie 47-62 tokens deep can flip it.

That is still a residual, and it is measurable. The logit row the greedy step
reads differs from llama.cpp's by rms **0.170** (5.2 % of the row rms) on the
thinking-on prompt at 52 tokens; at the position where that prompt used to
diverge the engine's top-2 margin is 0.016 against llama.cpp's 0.051, so token
agreement there is agreement at a near-tie, not identical arithmetic. Longer
runs therefore diverge at the first near-tie after ~50 tokens. §4.1 localizes
that residual. The engine's own runs are deterministic: eight consecutive
12-step runs hash identically after the `atomicAdd` reduction order was removed.

**Verdict**: token-for-token equality holds over the documented 24-token golden
window and does not hold beyond it; the deviation is recorded with its index, its
margin, and the stage that produces it.

### 4.1 The router took the expert bias as a logit offset (fixed, `2026-11-28`)

The routed MoE selects with `sigmoid(logit) + bias` and weights with the
*unbiased* `sigmoid(logit)` (`src/llama-graph.cpp` in the reference:
`probs = sigmoid(logits); selection_probs = probs + exp_probs_b; weights =
probs[selected]`). `RouterKernel` folded the bias into the sigmoid instead, so
the selection score was `sigmoid(logit + bias)` and the same value was used as
the weight. The bias lives in probability space and is small in absolute terms
(this checkpoint's is -0.0082..+0.0016), which makes the difference large in
relative terms: on logits near -5 the sigmoid is ~0.007, so a 0.008 bias is
*more* than the score. Measured over all 40 routed layers of one bare-BOS
forward, feeding the reference's own `ffn_moe_logits` row to both formulas side by
side: **2.6 of the 8 selected experts differ on average**, and only 6 of the 40
layers keep the identical set. That is what moved the goldens: each routed layer
injected ~1 % of relative error and the golden set sat inside 20 tokens of it.

After the fix the engine's selection **equals the reference formula applied to the
engine's own logits on all 40 layers** (ids identical, weights identical), so the
remaining difference is the logit row itself, not the router. The reference
formula is implemented in `src/hip/moe.hip` and stated in `src/hip/moe.hpp`. The
measurement is a cb dump of the reference's `ffn_moe_logits` / `ffn_moe_topk` /
`ffn_moe_weights_norm` per layer (the pattern `tools/llama_bos_logits.cpp` uses)
plus a host model of both formulas applied to the same row.

### Where the decode gate actually stands

`tools/scatter_probe.hip` reads 1.4 MB windows out of a registered 4 GiB mapping, the pattern the
routed MoE uses. Its first run used one block per window (2 048 threads, too few) and reported
30-52 GB/s; with 32 blocks the same pattern reaches **100 GB/s**, and window size does not matter.

The MoE itself runs at ~40-47 GB/s while moving ~1.2-1.5 GB per token, so it is about **2.5x
below what the pattern supports** — a kernel-efficiency gap, not a hardware limit. At 100 GB/s the
expert path would take ~13 ms instead of 32 and decode would be ~24 tok/s (48 % of the 49.9 roofline)
rather than 32-34 %. The arithmetic is not the gap: removing the 4-bit unpack and the multiply from the expert dot
leaves the rate unchanged (16.75 vs 16.93 tok/s), so the path is read-bound. The read pattern is
the difference — each warp's 32 lanes touch addresses 144 bytes apart, so one load instruction
spans 32 cache lines, while the probe's threads read adjacent words and reach 100 GB/s. A coalesced variant was then written and measured (one warp per row, lanes reading adjacent bytes
per group) and is **neutral** (16.91 vs 16.93 tok/s), and the probe shows concurrency is not the
limit either: 1 024 blocks over 24 windows reaches 464 GB/s. Nine variants and three probe shapes
later the gap is real (the pattern supports 90-460 GB/s, the kernel sustains ~39 GB/s) and its
cause is unidentified without a profiler, which this environment does not provide.

### Snapshot restore is exact under the per-probe checkpoint rule

`SnapshotState`/`RestoreState` round-trip the trunk state (KDA conv + delta, the MLA
caches) exactly. The engine owns one snapshot buffer, so each probe must take its
checkpoint immediately before use and, when the checkpoint sits before the last prompt
token, feed that token again after restoring because the snapshot does not carry the
logits. Under that rule a per-layer digest shows **0 of 43 layers differ** across
snapshot → token → restore, an 8-token greedy run after a rewind reproduces the
reference **token for token with logits delta 0**, and the speculative step shape
reproduces plain greedy over 32 tokens with logits delta 0 (`tests/mtp_test.cpp`). The
earlier "diverges at token 5" observation was probes sharing that one buffer; it was a
harness defect, not an inexact restore.

The 8/8 equivalence (`9196682`, 2026-11-27) predates the chunked-router fixes
(`063801c`, `7215325`) but is decode-side and unaffected by them: the proof feeds the
prompt one token at a time and verifies sequentially, so it never enters the `rows > 1`
chunk path those fixes changed. `VerifyDrafts` itself was unproven until it was checked
against two `ForwardToken`s; that check found it stopped after the last block's
attention (so its rows came from a hidden state the token path never produces) and ran
the head through a different GEMV than the token path. Both are fixed by running the
full pass and sharing one output-head implementation, and its per-row argmaxes now match
the token path exactly.

### Single-token forward and first-token agreement

**Bare BOS does not pass.** Feeding explicit ids to both sides (no tokenizer, no chat framing), on
the pinned Q4_K_M against llama.cpp CPU `e95426f`:

| context | llama.cpp argmax | extension argmax | relative logit error |
| --- | --- | --- | --- |
| `[156891]` | 90827 | 128206 | 5.9e-01 |
| `[156891, 156891]` | 2496 | 2496 | 1.6e-01 |
| `[156891, 156891, 156891]` | 2496 | 678 | 1.9e-01 |

The single-token case (all 157,184 logits finite) differs by RMS **1.066604** and maximum
**7.655423** (re-measured after the router fix; the router moves it by 0.3 %). Because the error
stays near 1.6e-01 even where the argmax agrees, it is systematic rather than the rounding order
that explains the near-ties on longer prompts, and it is now localized by per-stage dumps of the
same single forward (`LING3_DUMP_BLOCKS=1`, reference side via a `cb_eval` dump of the same
tensors):

| layer | stage | relative difference |
| --- | --- | --- |
| 0 | `attn_norm` (embedding + RMSNorm) | **0 — bit-identical** |
| 0 | `kda_out` (attention contribution) | 4.6e-04 |
| 0 | `l_out` (block output) | 2.6e-03 |
| 1-9 | `l_out` | 4.8e-03 → 6.2e-03 (plateau) |
| 39 | `l_out` | 3.9e-02 |
| 40 | `l_out` | **1.20** (rms 4.24, max 96) |
| 41 | `l_out` | 1.06 |

So the drift starts at the first matvec and then saturates at a fixed ~6e-03 for thirty layers
before layer 40 explodes. Layer 40 is where this model's massive activation channel (405) appears:
the reference goes to -80.6 there, the engine to -176.4, and the same two expert sets are
selected. That layer's MoE turns a **4 % difference in its input into a 157 % difference in its
output** (measured: the reference's own `ffn_norm` input reconstructed from the dumped residual and
attention, against the engine's `ffn_h`), because the expert gate pre-activations sit in the
exponential tail of the SiLU where a 1 % input error is a ~10 % output error, and the int8
activation quantisation that both sides apply then steps. Everything downstream of layer 40 —
including the BOS argmax — inherits that factor.

The first matvec is where to look for the origin, and it can be measured exactly: layer 0's KDA
`ssm_f_a` GEMV (Q8_0, 4096 x 2560) consumes a **bit-identical** activation, so any difference is
the kernel, not the input. Emulating the documented Q8_0 quantisation of that activation and summing
the integer block dots in double precision reproduces llama.cpp's `kda_gate` to 7.97e-05 and the
engine's to 6.98e-05 — the two implementations are **1.1e-04 apart, and each ~7e-05 from the exact
evaluation of the same formula**. Nine variants were tried on the same block (fp16-rounded vs fp32
block scale, codes rounded with `1/d` vs `127/amax`, fp16-cast weights, fp16-cast activations,
fp16 scale products, no activation quantisation, three accumulation orders): none reproduces the
reference to better than 8e-05, and the exact value is 1.8e-03 away with no quantisation at all. The
reference build's own Q8_0 GEMV therefore carries ~1e-04 of implementation-specific rounding that
the documented formula does not describe, and that is the floor this engine's matvecs inherit. Bare
BOS therefore still does not meet `engine-assembly`: agreement over chat-prompt prefixes, which is
what the golden set measures, does not establish agreement here.

Reproduce using a matching llama.cpp source checkout (`$LLAMA`) and CPU build (`$LIB` points
to its `bin` directory). Run the forward test with no prompt environment overrides:

```sh
c++ -O2 tools/llama_bos_logits.cpp -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
  -L"$LIB" -Wl,-rpath,"$LIB" -lllama -o /tmp/llama-bos
/tmp/llama-bos "$MODEL" cpu.f32
LING3_FINAL_LOGITS_F32=gpu.f32 "$FORWARD_TEST" "$MODEL" 1
```

Both files contain one native FP32 row in vocabulary order. RMS is `sqrt(mean((cpu-gpu)^2))`
computed in double precision.

## 5. Where the engine is genuinely different from the reference

- The GPU and CPU use different reduction orders, and the engine quantises activations to int8 for
  its quantised matvecs exactly as llama.cpp does. This was measured the hard way: two of this
  engine's own implementations of the same block math (batched prefill and per-token decode) agreed on
  the *post-norm hidden input* to 1e-7 at every row and still disagreed on the outputs by 1e-4 from
  the second row onward — a last-bit difference in the activation flips one quantised code near a
  rounding boundary, which is about 1/127 = 0.8 % on that element, and then compounds with depth.
  Aligning the batched Q8_0 dot and the F32 router reduction to the per-token order fixed exactly
  that: the two paths are now **byte-identical** (966 of 966 residual rows and 42 final-position
  attention contributions, verified independently), so the remaining reference gap is the engine's
  own arithmetic versus llama.cpp's, not an internal inconsistency.

  That mechanism is not the whole story, and it was not an excuse to stop looking: the router's expert
  bias was a genuine defect in this engine, expressed as a wrong formula rather than a rounding order
  (§4.1), and fixing it moved every golden-set divergence by 30-45 tokens. What remains is a floor of
  ~1e-04 per quantised matvec that neither side reproduces from the documented formula (§4), so
  token-for-token equality is claimed only across the window this report measures (24 tokens, 4/4) and
  the longer-horizon first-divergence indices are stated rather than glossed over.
- Chunked prefill sums the same products in a different order again, so it perturbs
  greedy output at these margins; the sequential and chunked paths therefore have
  to be reported separately.
- Both are expected of any independent implementation, and both are why this report
  states a margin rather than a claim of bit equality.

### MTP speculation is wired but opt-in (2026-11-28)

`DecodeStep` returns two selections when all of these hold: the server was started with
`LING3_SPEC_DRAFTS=1`, the request is an unmodified argmax (temperature 0, no penalty,
constraint or reasoning budget), the token budget is at least two, and the trunk's final
hidden is valid. It drafts one token with block 42, verifies `{current, draft}` in one
chunked trunk pass, restores, and re-feeds exactly the accepted prefix with
`ForwardToken`, so the retained state comes only from the token path.
`draft_tokens`, `draft_tokens_accepted`, `draft_rounds` and `acceptance_pct` come from the
host's normal generation metrics; the runner adds `[runner] spec step ...` under
`LING3_RUNNER_TRACE`. Speculation is off by default because it measured slower.

Measured (Q4_K_M, greedy, one request at a time, 2026-11-28):

| prompt (`max_tokens` 64) | drafts | accepted | acceptance | decode |
| --- | --- | --- | --- | --- |
| `The capital of France is` | 61 | 3 | 4.9 % | 7.17 tok/s |
| `Here is one fact about the red fox. Where does it live?` | 62 | 1 | 1.6 % | 7.10 tok/s |
| `Question: What is 17 times 23?` | 59 | 4 | 6.8 % | 7.33 tok/s |
| speculation off (engine path, x3) | — | — | — | 19.84-19.85 tok/s |

The engine-level `LING3_MTP=1` probe, which lets block 42's cache accumulate across steps
instead of restoring it with the trunk, measures 0-2 matches in 23-30 on the same prompts,
so the low acceptance is the MTP head at HEAD, not the per-step rollback. At K=1 the
verifier costs about one extra trunk pass per accepted token, so the design's ~1.8x
modeled loss is the floor, not the estimate. The older **58 % (18/31)** row does not
reproduce at HEAD and the 1.15x model built on it is void.

Enable with `LING3_SPEC_DRAFTS=1` in the server environment; leave it unset (or 0) for
plain decode. `tools/check_http_restore.py --dump DIR` writes every completion by prompt
hash plus each server log, which is how spec-off/spec-on byte identity is checked.

## 6. Token selection is the host's sampler (2026-11-28)

`SelectNext` asks `src/sampling_policy.hpp` which of two paths a step takes. A request that
`SamplingConfig::can_use_unmodified_argmax` accepts (`src/core/sampling.hpp`: temperature 0,
no penalties, no constraint, no reasoning budget) takes the engine's device argmax and never
copies the logit row, so greedy output is byte-identical to the runner before sampling existed:
`tools/check_http_restore.py` (which pins temperature 0) still prints all three OK lines,
including the byte-for-byte match against a cold server. Anything that can move the argmax or
needs a draw — temperature above zero (and then whatever top-k/top-p/min-p the request sets),
repeat/frequency/presence penalties, a JSON/tool grammar, a reasoning budget — copies the full
row (`Engine::ReadLogits`, `VocabSize()` floats) and calls `SamplerState::Sample`, so penalties,
temperature, top-k, top-p, min-p and the constraint mask run in the host's fixed order rather
than in a second implementation here. `TakesArgmax` also
asks `SamplerState::CanSelectArgmax` for the two host states that already fix the answer (a
forced reasoning-budget token, or a grammar that admits the argmax), mirroring what Gufo's own
Qwen runner does. The host calls `SamplerState::Accept` on the returned token after `SelectNext`,
so the policy never accepts.

`tests/sampling_test.cpp` drives the policy with synthetic rows and real `SamplerState`s: greedy
takes the argmax without a row fetch, temperature 1 samples the row's best token even when the
passed argmax is a different token, top-k 1 samples rather than short-circuiting, a repeat
penalty at temperature 0 goes through the sampler, and equal seeds with equal history reproduce
the same token stream. Live on the served model, the same prompt returns the greedy completion at
temperature 0 and two different completions at temperature 0.9 with seeds 1234 and 99, all
HTTP 200.

Limits, both host-contract shaped. Token logprobs are not collected: the runner never calls
`sampling::CollectLogprobs`, so `logprobs` stays null in a `TextDecodeSelection` and a request
asking for them receives none. MTP speculation stays gated on `can_use_unmodified_argmax`, so a
sampled request never speculates — the verifier's speculative path assumes a plain argmax target
(`src/core/speculative/speculative_verifier.cpp`).

## 7. Known gaps

| gap | status |
| --- | --- |
| HTTP serving, cache, streaming | **works** — `gufo serve llm` answers, streams, and acts on cancellation (`tools/check_http_restore.py`, which also requires a successful private restore in the log so a cold fallback cannot pass). Continuation restores a prefix from the component cache and resumes on the pass grid a cold prefill uses: the runner declares `prefill_alignment` 32 and the adapter retains the aligned checkpoint below a prompt whose length is not a pass multiple, so the continued suffix runs the same chunk widths as a fresh server. The restored continuation then matches a fresh server byte for byte and `tools/check_http_restore.py` prints all three OK lines on five consecutive runs (2026-11-28). Getting there also needed two chunked-router fixes in `RouterKernel`: the weights were *read* through the batch base pointer (every row after the first was weighted with the chunk's first row's experts) and *written* through it as well (every row's weights went into the first row's slots, so rows 1..N-1 were combined with zero weights and the first slot held whichever block ran last). With both fixed the chunked prefill is bit-reproducible: three identical passes give one logits hash (`LING3_PREFILL_REPEAT=1` in tests/mtp_test.cpp) and the serving suite passed five consecutive runs (see notes/correctness-investigation.md). One private checkpoint is 154,697,732 bytes at context 4096. Session isolation is verified with two concurrent requests on `--sessions 2`: traces show two resident banks on a single shared engine, both matching their own cold runs, with engine operations serialized (an isolation result, not a throughput claim). An earlier build reported a 502 MB capture and a one-session limit; both are superseded |
| MTP speculative decoding | **wired, opt-in behind `LING3_SPEC_DRAFTS=1` (default off); slower than plain decode, acceptance still below the 60 % gate** — 2026-11-29 fixed two draft defects (block 42's `attn_k_b`/`attn_v_b` are Q4_0 and were dequantised as Q8_0; block 42's own MLA cache was never warmed, so drafts attended over zero rows) and added the `LING3_MTP_PROBE=1` draft-vs-trunk table: mean KL 9.43 -> 5.58 bits, mean top-5 0.75 -> 1.25 of 5, agreement 1/16, loop 3/13. Output correctness unchanged (golden 4/4, ctest 12/12, `tests/mtp_test.cpp` 0 failures); see `notes/optimization-plan.md` D4 results. Earlier record: — K=1, greedy only. `VerifyDrafts` matches two `ForwardToken`s row for row, and the serving step reproduces plain greedy over 32 tokens with logits delta 0 (`tests/mtp_test.cpp`). Measured at HEAD: 8/182 drafts accepted (4.4 %) over three 64-token greedy requests (3/61, 1/62, 4/59), decode **7.10-7.33 tok/s** against 19.84-19.85 with speculation off (~2.7x slower); the restore suite's shorter 12-token prompts accepted 12/77 (15.6 %, per request 0-42.9 %). Spec-off and spec-on completions are byte-identical through restore, a two-turn continuation and two concurrent banks (`tools/check_http_restore.py --dump`, empty diffs). The older **58 % (18/31)** figure does not reproduce at HEAD: `LING3_MTP=1` in `tests/forward_test.cpp` measures 0-2 of 23-30 on the same prompts, so the 1.15x model is void and the measured cost is at least the modeled ~1.8x. |
| Vision (mmproj) | **implemented and verified** at the engine level (numpy reference 3.2e-06, llama.cpp parity 0.04 %) and through `gufo prompt --image`: on the red-circle/blue-square/"ling" test image the CLI answers "A large red circle is centered on a light background with a smaller blue square inside it" (`--think off`), and names the "ling" text with thinking on. The first CLI run exposed a stride bug — `GenerateWithImages` walked the 2560-wide projected rows by the 576-row count, so the conditioning was lost — now fixed in `src/drivers.cpp` and guarded by a rows/markers/width check |
| Token-for-token equality | **met over the golden window, not beyond it** — 4/4 cases identical for 24 tokens after the router fix; first divergence at tokens 47-62 over 64-128-token runs, with the residual localized to a ~1e-04 per-matvec rounding difference and its layer-40 amplification (§4, §4.1) |
| Sampling | **implemented per the host contract** — greedy keeps the device argmax (byte-identical through `tools/check_http_restore.py`); temperature>0, top-k/top-p/min-p, penalties, grammar and reasoning budget are the host's `SamplerState` over the full row (`tests/sampling_test.cpp`). **Token logprobs are not collected** (`logprobs` stays null), and speculation is greedy-only, so a sampled request never speculates |
| Roofline gates | decode **39.8-39.9 %** of 49.9 tok/s (19.63-19.87 tok/s at depth 0, measured 2026-11-28 after the router fixes); prefill **0.47 %** of 6,277 tok/s (**29.3-29.7 tok/s** at pp2420, median 29.5, re-baselined at HEAD `882c363`). Prefill is **flat in the pass width** (32/64/128/256-token chunks: 29.47/29.65/29.30/29.43, medians of 3); a re-wired grouped MoE is **3.4x slower** even at 256 rows (8.67 against 29.70 tok/s, the 4-rows-per-expert case), and the per-row MLA term is ~5 % over 7.6x the sequence — so both batching levers are measured-not-paying (`IMPROVEMENTS.md`). The older depth-2048 reading was 15.72 tok/s (31.5 %, superseded session numbers) — both gates still far off |
