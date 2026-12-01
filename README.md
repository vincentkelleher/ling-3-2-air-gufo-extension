# ling32-air-gufo

A Gufo extension for **Ling 3.2 Air** — a 128B-parameter hybrid MoE
(`bailing_moe_v3_vl`) served from the `bartowski/Ling-3.2-air-GGUF` Q4_K_M
quantization on AMD Strix Halo.

Status: **experimental — the text engine runs and serves HTTP, and is not
token-identical to llama.cpp.** Details and numbers below; the honest summary is
at the bottom.

## What works

- **Module build for Gufo 0.38.1** (extension API 0.3.x): `gufo extension
  install ./ling32-air-gufo --yes`, then `gufo diagnose --section extensions`
  lists the provider `ling3-air`.
- **Pinned weights**: `models.lock.json` pins the revision, sizes and SHA-256 of
  the three Q4_K_M shards and the BF16 multimodal projector; `gufo model
  install ling-3.2-air` fetches them and `gufo model verify` checks them.
- **Config and tensor map**: every bailingmoe3 hyperparameter is parsed and
  checked; all 938 tensors (74.87 GiB) are mapped and shape-validated, including
  the per-tensor quantization of this file (Q8_0 attention, Q4_K/Q5_K/Q6_K
  experts, Q4_0 MTP block).
- **Tokenizer and chat framing**: byte-level BPE from the GGUF with this model's
  pre-tokenizer regex and NFC normalization — byte-exact against the reference
  tokenizer on 184 cases (9,807 tokens) — and a chat renderer byte-identical to
  the model's own Jinja template on 18 cases.
- **Text engine on the GPU**: all 43 blocks (35 KDA + 7 MLA + the MTP block, used
  only for opt-in speculation), MoE routing and expert gather, LM head, and token
  selection: the device argmax for a greedy request, Gufo's own sampler otherwise.
  Weights are registered zero-copy from the reader's mapping, so an 80 GiB model
  loads in ~2 s warm.
- **Usable from the CLI and over HTTP**: `gufo prompt`, `gufo chat` and `gufo bench`
  run the model (chunked prefill is the default; throughput is in the performance
  table below), and `gufo serve llm` serves it through Gufo's component cache,
  continuation and streaming path (`f6b37a5`, `6379e58`, `f14bc17`).
  `tools/check_http_restore.py` prints all three OK lines on five consecutive runs
  (2026-11-28): a restored continuation matches a cold server byte for byte, a closed
  SSE stream is recorded as cancelled, and two concurrent sessions on `--sessions 2`
  stay isolated on one engine.
- **Coherent output**: `The capital of France is` continues with the same
  sentence as llama.cpp; after the router fix of 2026-11-28 all 4 pinned cases are
  token-identical over the 24 greedy tokens the golden set measures (first
  divergence is 47-62 tokens out), and the single bare-BOS forward still differs
  (docs/quality.md §4).
- **Sampling through the host's sampler**: a request that
  `SamplingConfig::can_use_unmodified_argmax` accepts (temperature 0, no penalty,
  constraint or reasoning budget) takes the device argmax and never copies the
  logit row, so greedy output is unchanged — `tools/check_http_restore.py`, which
  pins temperature 0, still matches a cold server byte for byte. Anything else
  (temperature above zero, top-k/top-p/min-p, repeat/frequency/presence
  penalties, a grammar, a reasoning budget) is decided by Gufo's `SamplerState`
  over the full logit row (`src/sampling_policy.hpp`), so the filters are the
  host's, not a second implementation (`tests/sampling_test.cpp`). Live: one
  prompt returns the greedy completion at temperature 0, and two different ones
  at temperature 0.9 with seeds 1234 and 99, all HTTP 200. Token logprobs are
  not collected, and speculation stays greedy-only, so a sampled request never
  speculates.
- **MTP speculative decoding in the serving path, opt-in**: block 42 drafts one
  token from the base model's final hidden state, the step then feeds `current`
  through the ordinary token path and accepts the draft iff that pass's argmax
  equals it. No checkpoint, restore or re-feed happens in the step: the 2-row
  chunked verify was removed because it is not state-equivalent to two token
  passes, so every served token is plain decode's argmax by construction. Output is
  unchanged: spec-off and spec-on completions are byte-identical through cache
  restore, a two-turn continuation and two concurrent banks
  (`tools/check_http_restore.py --dump`), and a 32-step speculative loop reproduces
  plain greedy token for token with logits delta 0 (`tests/mtp_test.cpp`). It is
  **off unless the server starts with `LING3_SPEC_DRAFTS=1`** because exactness forces
  one trunk pass per confirmed token: acceptance is 168/189 drafts (88.9 %) on the three
  engine probes and 75/116 (64.7 %) over HTTP, and spec-on measures **23.8 tok/s against
  24.1** without it - the 2/(2+draft) ceiling of a single-token verify, not a defect.
  Three defects behind the old 4.4 % are fixed: block 42's absorb matrices were
  dequantised as Q8_0 although the file's only Q4_0 block is block 42, the block's own MLA
  cache was never warmed so a draft attended over zero rows, and the expert GEMV switch
  had no `kQ4_0` case so block 42's routed FFN launched nothing and read stale scratch. A
  float64 reference of one block-42 forward matches every stage
  (`tools/mtp_reference.py`, `LING3_MTP_DUMP`), and the speculative step verifies through
  the token path so every served token is plain decode's argmax by construction
  (`notes/optimization-plan.md` D4). Greedy only (temperature 0, no penalty,
  constraint or reasoning budget), K=1. `usage.draft_tokens` / `usage.draft_tokens_accepted` report the work
  and the server log carries `acceptance_pct`. See [docs/quality.md](docs/quality.md).
- **Image input works at the engine level and through `gufo prompt --image`**: the
  mmproj tower (27 ViT blocks, vision M-RoPE, 2x2 merge, projector) encodes a 768x768
  image into 576 rows of 2560, and `Engine::ForwardEmbedding` feeds those rows into the
  trunk at the chat template's image markers. Verified two ways: against a numpy
  reference from the same weights (final embedding 3.2e-06) and against llama.cpp's own
  encoder (embedding sum agrees to 0.04 %, block-0 stages to four decimals). On a test
  image the engine answers "there's a large red circle, and inside it, centered, is a
  blue square. In the upper-left corner, there's small text". The CLI flag reaches the
  same path: `gufo prompt --image test_image.png --prompt "Describe this image in one
  sentence." --max-tokens 60 --temperature 0 --think off` answers "A large red circle
  is centered on a light background with a smaller blue square inside it", and with
  thinking on it also names the "ling" text in the upper-left corner. The first working
  install exposed a stride bug (projected rows are 2560 wide; the driver walked them by
  the 576-row count), fixed and guarded in `GenerateWithImages`.

## Measured performance (campaign of 2026-11-29/30; the 2026-11-27 baseline is in `IMPROVEMENTS.md`)

| case | engine | reference |
| --- | --- | --- |
| decode, short context | **28.0 tok/s** (median of 3 from `tools/bench_report.py`, GPU exclusive; 2.24x the reference, 56.1 % of the 49.9 tok/s roofline) | llama.cpp CPU: 12.52 tok/s |
| decode, depth 512 / 2048 | **27.6 / 25.9 tok/s** | llama.cpp CPU: 12.52 tok/s |
| decode, tg128 | **28.0 tok/s** (56.1 % of roofline, same bench run) | llama.cpp CPU: 12.52 tok/s |
| prefill, 104-token prompt | 12.52 tok/s sequential, **16.13 tok/s chunked (1.29x)** | llama.cpp CPU prompt eval: 24.20 tok/s |
| prefill, pp2048 | **901 tok/s** (median of 3, 3 381 prefill rows, 1 024-row passes; **14.4 %** of the 6,277 tok/s roofline; the 2 420-row fixture the earlier 862 was taken on reads higher) |
| prefill, image prompt | **896 tok/s** (605 tokens, 576 of them vision rows, against 27.7 before the image rows went through the chunked pass) |
| prefill, pp2048 as shipped before the 2026-11-30 campaign | 862 tok/s (median of 3, 2 420 prefill rows, 1024-row passes; routed experts on the tiled 16x16x16 int8 matrix cores for Q4_K/Q6_K/Q5_K/Q8_0 with a canonical bucket order, chunkwise (UT-transform) KDA with chunk-batched conv/gate/norm epilogues, 64-query fp16 MLA with 128-bit key staging, pre-swizzled dense int8 tile and fp16 router/beta on by default, **13.7 %** of the 6,277 tok/s roofline; live serving reports 823.3 on a 2 414-token prompt; the step-by-step campaign is in `notes/optimization-plan.md` and `IMPROVEMENTS.md`) | llama.cpp prompt eval: 24.20 tok/s |
| weight load | 2.1 s warm, 35.9 s cold | llama.cpp mmap: 1.58 s |

`docs/performance.md` is the readable account behind these rows: how the two rooflines are derived,
where the time goes by kernel, and the hypotheses that were closed by measurement (locality, dot4,
tiling, load width, occupancy, and fewer bytes per token).

Machine ceilings measured in-repo (`tools/bandwidth_probe.hip`,
`tools/roofline.py`): **237 GB/s** read bandwidth, one decode step reads
**4,753 MB**, so the roofline is **49.9 tok/s** decode and ~**6,277 tok/s**
prefill at 2,048 tokens. The engine is at **56.1 %** of the decode roofline
(28.0 tok/s) and **14.4 %** of the prefill roofline (**901 tok/s** at pp2048,
1 024-row passes), ahead of llama.cpp's CPU path on the same machine (12.52 tok/s decode,
24.20 tok/s prompt eval). Reproduce decode with the committed harness (medians of 3 runs):

    tools/bench_report.py --engine <forward_test> --model <first shard> \
                          --chunked-prefill 32 \
        --depths 0 512 --steps 8 --runs 3

The 2026-11-27/28 sessions this README grew from measured decode 16.2-19.9 and prefill
29.3-29.7 tok/s; those figures stay in `IMPROVEMENTS.md` as the history of each step. The
campaign that closed the gap is `notes/optimization-plan.md`: 30+ measured changes, each with
an A/B, including the ones that did not pay. Medians of three runs move by up to ~5 % between
invocations on this box, so the numbers are quoted as ranges rather than single samples.

The deployed runtime moved from Gufo 0.36.0 to **0.38.1** (extension API 0.3.58) on 2026-11-30.
The extension compiles unchanged against it and a paired A/B on the same fixture measures the
same speed - prefill 830.7 against 830.5 tok/s, decode 26.14 against 26.15 at depth 0 and
25.74 against 25.77 at depth 512 (3 381 prefill rows, chunk 1024, medians of 3-6, GPU
exclusive, interleaved); `ctest -R '^ling3_air'` is 12/12 on both. Details in `notes/build.md`.

## What does not work yet

- **Decode is single-request**: `DecodeBatch` is the host's per-request loop and
  every engine operation takes one lock, so the runner does not batch decode steps
  across requests. Two sessions isolate state but not throughput — an isolation
  result, not a throughput claim (`docs/quality.md` §7).
- **Prefill pays now; the ~29.5 tok/s record is superseded.** The pre-campaign conclusion
  was that the routed expert gather (57 % of the pass, one warp per 2,560-element row, ~1 %
  ALU utilisation) could not be batched: the host-loop grouped MoE measured 3.4x slower, and
  chunk widths 32-256 were flat. The campaign's device-side single-launch grouped GEMM on the
  tiled IU8 matrix cores (then the Q6_K lane map, the pre-swizzled dense tile, the 1024-row
  passes, the chunkwise KDA and the tiled MLA) took pp2048 from 668.9 at the start of the
  campaign (29.5 historical) to **862 tok/s**, 13.7 % of the 6,277 tok/s roofline, and to
  **901 tok/s** after the 2026-11-30 campaign (the dense tile's spill and reload, the
  unprepared dots, the delta rule, the prefill tail).
  `notes/optimization-plan.md` records every step and every rejected variant with its number.
- **Token-for-token over the measured window, not beyond it.** Measured with
  `tools/golden_set_ids.py` (24 greedy tokens per case, one id list fed to both
  sides): after the router fix of 2026-11-28 **4 of 4 cases are token-identical**,
  where the same harness previously reported 1 of 4 with divergences at tokens 2-19.
  Longer runs keep agreeing until the first near-tie 47-62 tokens deep, because the
  logit row still differs by rms 0.17 (5.2 %); the single bare-BOS forward differs by
  rms 1.07 and its residual is localized in `docs/quality.md` §4.
- **Sampling is the host sampler on the full row, and nothing more**: token
  logprobs are not collected (`logprobs` is null even when a request asks), and
  MTP speculation is gated to unmodified argmax requests, so temperature above
  zero never speculates. The reasoning markers are the 7-byte `<think` + `>` /
  `</think` + `>` (not the Qwen-family `<think` + `ing>`), and tool calls render
  as `<tool_call>` / `<arg_key>` / `<arg_value>`; `tests/chat_template_test.cpp`
  asserts both, including that a rendered call reads back as the call it was
  given.

## Quality

[docs/quality.md](docs/quality.md) is the quality report: what is proven against
Gufo's reference and llama.cpp, the per-stage numerical differences, the golden-set
result (4 of 4 cases token-identical for 24 greedy tokens, with the first divergence
47-62 tokens out and the remaining stage named), the verified vision tower with its parity numbers and the `gufo prompt
--image` run, the opt-in MTP speculation (88.9 % acceptance on the engine probes and 64.7 %
over HTTP, at 0.94-0.95x plain decode - its exact-single-token-verify ceiling), how token
selection follows the host's sampler
with greedy unchanged, and the known gaps. `ctest -R '^ling3_air'` covers it: 12
tests, all passing (2026-11-30).

## Layout

```text
extension.json       manifest: provider, keys, pinned model files
extension.cmake      host library, HIP runner library, tests
src/config.cpp       bailingmoe3 hyperparameters, validated
src/weights.cpp      the 938-tensor map, validated
src/engine.cpp       one-token forward: KDA, MLA, MoE, LM head
src/hip/*.hip        GEMV (F32/Q8_0/Q4_K/Q5_K/Q6_K), conv1d, delta rule,
                     MLA absorb attention, router, gather, norms, RoPE
src/text/*           tokenizer, pre-tokenizer, chat template
tests/               probe, config, tokenizer, chat, dot-vs-gufo, GPU operators
tools/               bandwidth probe, roofline model, reference fixtures
docs/quality.md      quality report: what is proven, what is measured, what is broken
notes/               engine-plan (status + verification log), benchmarks, prefill and
                     runner plans, vision plan, build notes
```

## Building and testing

See [notes/build.md](notes/build.md) for the exact commands (Nix devshell in a container
with the GPU, a Gufo 0.38.1 checkout, the module build, install and `diagnose`).

`ctest -R '^ling3_air'` runs 12 tests and all pass: probe, config/weights mapping,
tokenizer, chat template, dequantization/dot against Gufo's reference, image
preprocessing, the vision encoder against a numpy reference, end-to-end image
conditioning, the end-to-end forward, MTP (state restore plus the speculative step
shape) and the sampling policy. Tests that need the model (`LING3_GGUF`), the
projector, or a fixture (`LING3_MMPROJ`, `LING3_VISION_FIXTURE`,
`LING3_PREPROCESS_FIXTURE`) skip themselves by returning 77 when those are unset; the
sampling policy and the chat-template assertions need no model and always run. The GPU
operator suite (`tests/operator_gpu_test.cpp`, 31 checks) runs outside ctest.

Measurements come from committed scripts rather than pasted numbers:
`tools/bench_report.py` (bandwidth, both rooflines, % of roofline, medians of N),
`tools/golden_set.py` (the llama.cpp comparison) and `tools/roofline.py`. Two records sit
beside this file: [docs/conformance.md](docs/conformance.md) maps Gufo's conformance
checklist to evidence, and [docs/parity.md](docs/parity.md) is the side-by-side against
llama.cpp with the commands behind every row.

## Honest summary

The extension loads Ling 3.2 Air and generates coherent text on the GPU, with
every operator checked against a reference and every stage of the forward checked
against numpy. It serves HTTP through Gufo's component cache, continuation and
streaming path, and runs 1.93x llama.cpp's CPU path on the same machine at 48.5 % of the
memory-bandwidth roofline (28.0 tok/s decode; 901 tok/s pp2048 prefill, 14.4 % of the prefill
roofline). It is still not token-identical to llama.cpp beyond the golden window of 24 tokens,
and MTP speculation stays opt-in because an exact single-token verify cannot beat plain decode
(23.8 against 24.1 tok/s).

## Licenses

Code: MIT ([LICENSE](LICENSE)). Weights: the publisher's terms, see
[THIRD_PARTY.md](THIRD_PARTY.md). No weights are distributed here.
