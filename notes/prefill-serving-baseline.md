# Serving prefill baseline, 2026-11-28

This is a **serving baseline, not a kernel profile**. The number is one whole prefill
pass as the deployed service performs it, measured over HTTP: rows evaluated and the
engine's own prefill milliseconds. There is no per-kernel split here and nothing was
profiled; the 120-row rocprofv3 shares in `notes/prefill-baseline.md` 2.3 still have to
be re-measured at the full row count.

It was taken on the live service because the cold `tests/forward_test.cpp` harness needs
the GPU to itself and the production model is resident. The host cannot give the harness
exclusive access without stopping the serving model or loading a second copy of the
weights, and neither was done. So this baseline measures what actually ships, on the
deployed build, during idle time.

## Build ID

| | |
| --- | --- |
| runtime | Gufo 0.36.0, extension API 0.3.42; `/props` reports `build_info=development (unknown)` |
| extension | `ling3_air` 0.1.0; module file sha256 `c2fade49d0ad61d3ed9a845b49ed7e71e4ebb600f9e358d304e4e281c1db7d16` |
| install digest | sha256 `052a5945c7e051b75cd2411579fdc0fc0cfedfb3e2b4ce176ddd4939984a7c7d` |
| extension source | byte-identical to git `400cb13` ("docs: sampling follows the host contract, greedy unchanged"), verified file by file against the installed source tree |
| model | Ling-3.2-air Q4_K_M, three shards, HF revision `2073edb5da4296cb37b334584b858aa6141e352f`, served as `ling-3.2-air` |
| serving config | context 4096, one session, one resident model, serving pass grid |
| container | `nixos/nix@sha256:746280551ddc1c72177d1a597c05eacac86dfaa18d5d649bf86411278bcd5470`, runtime and module read-only |
| host | Framework Desktop: Ryzen AI Max+ 395 / Radeon 8060S, 32 threads, 125 GiB unified memory, kernel 7.2.9-2-cachyos |

The measured tree is **10 commits behind HEAD `67c52fc`**. Of those, `8824370` changes
MoE expert selection and `3a93688` adds a debug dump that is off unless requested; the
rest are docs and tools. A later cold-harness run at HEAD is therefore not the same
binary as this baseline, and the 8824370 selection change is the one that could move the
routed-expert stage.

## Method

- Endpoint: `POST /v1/chat/completions` on the llama-swap upstream, host port 8086. No
  credential is involved; the authenticated llama-swap front door on 8080 was not used.
- Three distinct plain-prose prompts (Raft, tide mills, sourdough), 1 743-1 756 words
  each, built from distinct sentences so no two share a prefix. The service renders the
  model's chat template; `max_tokens=1`, `temperature=0`, non-streaming.
- Serial, during idle time. `llamacpp:requests_processing` was 0 before each request,
  the service log shows only these three requests in the window, `queue_ms` was 3.6 /
  5.4 / 5.6 ms, `resident_at_admission` was 1, and `gpu_busy_percent` read 1 at idle.
- Freshness, verified per run three ways: `usage.prompt_tokens_details.cached_tokens=0`
  and `timings.cache_n=0`; the service log line reports `cache=miss`,
  `cache_reuse=none`, `cache_restore_ms=0`, `shared_prefix_wait_ms=0`, `prefill_tokens`
  equal to `prompt_tokens`; the 4 common prefix tokens are the template's opening
  special tokens (`nearest_checkpoint_tokens=0`), not a restored prefix.
- Time: `timings.prompt_ms` from the HTTP JSON, rows: `timings.prompt_n` /
  `usage.prompt_tokens`, both equal to the log's `prefill_tokens`.
- Cross-check: `llamacpp:prompt_tokens_total` rose by 6 178 and `prompt_seconds_total` by
  209.5028 s across the three runs, exactly the summed rows and `prompt_ms`.

Prompt size was tuned to the target by word count, not run to run: this prose tokenizes
at ~1.17 tokens/word, so ~1 740 words lands at roughly 2 050 rows.

## Results

Window 2026-11-28 17:32:17-17:35:47 +01:00.

| prompt | words | prefill rows | prefill time | ms/row | rows/s |
| --- | --- | --- | --- | --- | --- |
| Raft | 1 745 | 2 043 | 69.391 s | 33.965 | 29.44 |
| tide mills | 1 743 | 2 058 | 69.695 s | 33.865 | 29.53 |
| sourdough | 1 756 | 2 077 | 70.417 s | 33.903 | 29.50 |
| **median** (per column) | 1 745 | **2 058** | **69.695 s** | **33.903** | **29.50** |

Aggregate: 6 178 rows in 209.503 s = **29.49 rows/s**, **33.911 ms/row**. The run-to-run
spread in ms/row is 0.29 % (33.865-33.965). Scaled to 2 048 rows at the median rate, one
pass is 69.43 s.

Three pilot runs at 1 805 / 1 922 / 2 021 rows (discarded only because they were short of
the target length) measured 33.765-33.841 ms/row, uncached in the same way. All
six uncached runs sit in 33.765-33.965 ms/row, so per-row cost is flat over 1 800-2 080
rows at this measurement resolution.

## Reading

- 33.90 ms/row is **34x the 1 ms/token target** and **72x the 0.471 ms/token arithmetic
  floor** in `notes/prefill-baseline.md` 2.1.
- It agrees with the recorded cold-harness figure at 2 420 rows: 29.47 tok/s median =
  33.9 ms/token at HEAD `882c363` (`notes/prefill-baseline.md` 2.3). Same per-token cost on
  a different path (live serving, ~2 050 rows) and a different deployment tree. That
  agreement is the useful part: the deployed service is not paying a serving-path
  surcharge over the harness at these lengths.
- This is the per-row dispatch path (no grouped expert read), consistent with the
  bandwidth conclusion in 2.2: at a 32-row pass grid the traffic alone caps the pass at
  233 rows/s, and 29.5 rows/s is 13 % of that cap. The gap is still kernel efficiency of
  the expert gather.

## Caveats

- Not a kernel profile: no stage split, no counters, no clock capture. `rocm-smi` is not
  installed on this host; only `gpu_busy_percent` (1 at idle) was read. The three runs are
  tight, but any later comparison should record clocks and power, which the sysfs hwmon
  node exposes (`freq1_input`, `power1_input`).
- The deployed module is 10 commits behind HEAD and predates the 8824370 router/expert
  selection change. This baseline describes the deployment, not HEAD.
- The service does cache work around the pass: a capture attempt follows prefill and
  costs ~49-50 ms (`cache_snapshot_ms`), outside `prompt_ms`. `prompt_ms` is prefill only,
  but wall time per request was ~112-114 ms longer than the prefill time (queue, one
  decode step, and the capture).
- One token was decoded per request (`max_tokens=1`), so the 18.2 tok/s decode in the log
  is not a decode measurement.
- The prompts are synthetic prose, not the 2 421-token chat fixture the cold harness uses.
  Rows are recorded per run and the comparison above is per row, not per pass.

## Reproduce

One prompt file per run: ~1 740 words of plain prose, distinct opening sentences, and no
shared prefix between the three files. Then, with the service idle
(`llamacpp:requests_processing 0` at `/metrics`):

```sh
python3 - <<'PY'
import json, urllib.request
prompt = open('prompt.txt').read()
body = {'model': 'ling-3.2-air',
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': 1, 'temperature': 0}
req = urllib.request.Request('http://127.0.0.1:8086/v1/chat/completions',
                             data=json.dumps(body).encode(),
                             headers={'Content-Type': 'application/json'})
with urllib.request.urlopen(req, timeout=900) as r:
    d = json.load(r)
print(d['usage']['prompt_tokens'], d['usage']['cached_tokens'],
      d['timings']['prompt_n'], d['timings']['prompt_ms'])
PY
```

Accept a run only if `cached_tokens` is 0, `prompt_n` equals `prompt_tokens`, and the
service log line for that request says `cache=miss cached_tokens=0 prefill_tokens=<rows>`.
Cross-check the totals against `llamacpp:prompt_tokens_total` and
`llamacpp:prompt_seconds_total` at `/metrics`.

## 2.4 Cold harness baseline and full-row stage profile (2026-11-28, tree `d685191`)

The serving container was stopped for this window (it was recreated afterwards), so the
harness had the GPU to itself. Command shape, inside the Nix devshell container:

```sh
python3 tools/bench_report.py --engine /work/engine_wrap.sh \
  --model /models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf \
  --prompt-file /work/pp2048.txt --expect-prefill-rows 2420 --chunked-prefill 32 \
  --runs 3 --no-roofline
```

Three depths, three runs each, 2 420 prefill rows of a 2 421-token prompt, cold and
chunked at width 32:

| depth | prefill tok/s (runs) | median | decode tok/s |
| --- | --- | --- | --- |
| 0 | 29.28 / 29.26 / 29.27 | **29.27** | 18.24 |
| 512 | 29.27 / 29.25 / 28.90 | 29.25 | 17.96 |
| 2 048 | 28.57 / 28.67 / 28.56 | 28.57 | 17.27 |

This reproduces the documented ~29.5 tok/s (33.9 ms/row) on the current tree, and confirms
that per-row cost rises a few percent by depth 2 048. Width 32 is the shipped default.

**Stage profile**, `rocprofv3 --kernel-trace` around one 2 420-row pass at width 32 (one
decode step included). Profiling inflates wall time (121.04 s of kernel time against 82.65 s
unprofiled, 1.46x), so the shares are the content and the scaled milliseconds are indicative:

| stage | kernels | share | scaled s / pass | ms / row |
| --- | --- | --- | --- | --- |
| routed MoE gather | `GemvExperts*` (all variants) + `MoeCombine` | **42.9 %** | 35.4 | 14.6 |
| chunk GEMMs (dense + shared) | `GemvPreparedKernel<1>` | **26.9 %** | 22.3 | 9.2 |
| dense/shared GEMV | `GemvKernel<0>`, `GemvKernel<1>` | 10.4 % | 8.6 | 3.6 |
| KDA recurrence | `DeltaRule`, `Conv1dStep`, `KdaGate` | 6.0 % | 4.9 | 2.0 |
| MLA attention | `Scores`, `Softmax`, `LatentSum`, `ValueAbsorb`, `AbsorbQ`, `MlaAppend`, `SplitQ`, `Rope` | 5.6 % | 4.6 | 1.9 |
| router | `RouterKernel<false>` | 4.2 % | 3.5 | 1.4 |
| epilogue + quantize | `Quantize*`, `Silu`, `Axpy`, `Mul*`, `Sigmoid` | 2.4 % | 2.0 | 0.8 |
| norms | `RmsNorm`, `L2Norm` | 1.3 % | 1.1 | 0.4 |
| argmax + other | `Argmax`, copies, embedding | 0.3 % | 0.2 | 0.1 |

The shares sum to 100 %. The MoE gather still dominates, now with the dense/shared GEMM
path second: at width 32 the chunked GEMM is 561 672 launches (one block per row-tile),
so it amortises each weight read over at most 8 rows.

**Budget to 1 ms/token** (`tools/prefill_budget.py --rows 2420 --target-ms 1.0`): the
modelled floor is 0.471 ms/token = 2 124 tok/s; the 1 ms target is 2.12x it. Per-token
budgets sum to 1 000 µs: attention 516, experts 401, shared 50, dense 20, router 11,
head 1.6, norms/embedding ~0. The measured pass is 34.15 ms/row, so every stage is far
outside its budget — the routed gather alone is 14.6 ms/row against a 401 µs budget.

The bandwidth table is the binding constraint: at 237 GB/s, 1 ms/token allows 237 MB read
per evaluated token. Distinct-expert reuse gives

| chunk width | MB/token | cap tok/s |
| --- | --- | --- |
| 32 (shipped) | 1 017.4 | 233 |
| 64 | 787.2 | 301 |
| 128 | 529.2 | 448 |
| 256 (engine buffer) | 298.8 | **793** |
| one full pass | 32.3 | 7 331 |

So **the combination that reaches ≥1 000 tok/s is: a chunk of at least 327 rows (the
engine buffers 256 today), one device-side grouped expert gather that reads each selected
expert once per chunk without a host loop, the dense/shared GEMM widened to that chunk,
and the KDA/MLA stages inside their 1 ms shares.** At 256 rows the bandwidth bound alone
caps the pass at 793 tok/s, so widening the buffer is a prerequisite, not an optimisation.
This agrees with the earlier finding that the host-side grouped attempt (502 buckets,
~6 launches each) lost 3.4x: the win requires the grouping to be one launch per matrix
on the device, not a host loop over experts.
