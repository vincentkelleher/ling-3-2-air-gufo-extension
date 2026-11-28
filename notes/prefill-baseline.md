# Prefill baseline: the procedure, and a per-stage budget for 1 ms/token

This note is the preparation for the prefill baseline, not a baseline. No model, GPU
benchmark or profile was run to write it: it fixes the *measurement* (what a prefill
number may be taken from, and what must be rejected), and it derives the per-stage
budget the milestone is aiming at from the GGUF tensor table and the measurements
already recorded on this box. Every measured number below is historical: it carries the
prompt length it was taken at and the tree it was taken on. **No fresh baseline and no
speedup is claimed here.**

## 1. The measurement

### What is measured

A prefill pass over the 2 048-token fixture the recorded runs use (`pp2048.txt`, made by
repeating `"The quick brown fox jumps over the lazy dog and keeps running through the
field. "` 210 times). The harness frames the text with the model's chat template before
tokenizing, so the fixture is **2 421 prompt tokens**, and the prefill path feeds
`prompt tokens - 1` rows: **2 420 prefill rows**. The last prompt token is handed to the
first decode step, which is why a cold pass evaluates one row fewer than the prompt has.

The run is `tests/forward_test.cpp` with `LING3_PREFILL_CHUNK=1` and a 32-row chunk
(the serving pass grid) and one decode step. Each invocation loads the model and builds a
fresh engine, so "cold" is structural: a process cannot inherit a KV cache it did not
fill. That is also why the recorded runs are described as "full model load per run".

### What is rejected

`tools/bench_report.py` now takes its prefill figure from the row and second columns of
the engine's own line (`prefill: N tokens in T s = X tok/s`) and rejects three things:

| rejection | rule | why |
| --- | --- | --- |
| cache reuse on the live path | `prefill rows == prompt tokens - 1` | the serving path can restore a saved trunk state (`LoadServingState`) and resume at the boundary it was saved at (`valid_rows` in `src/runner.cpp`), after which a pass evaluates only the rows past it. Such a run is divided by work the engine skipped, so it is rejected instead of reported |
| a fixture that changed mid-measurement | every run in a depth reports the same row count | a different row count means a different prompt, so the runs are not repeats |
| a line that does not add up | `rows / seconds` must reproduce the printed rate to 1 % | the two columns are only usable if they are the same measurement |

`--expect-prefill-rows 2420` additionally pins the fixture, so a framing or tokenizer
change cannot quietly move the denominator. The prefill roofline is evaluated at the
*measured* row count, not at a `--prefill-tokens` default: the percentage was previously
taken against 2 048 rows while the fixture contributes 2 420, which overstated the share
of the roofline by 18 %.

### The command

```sh
# 0. Build on the GPU host with the device free. The marker check is what stops a stale
#    binary from being measured (see tools/build-and-test.sh).
tools/build-and-test.sh

# 1. Recreate the fixture if it is missing (this is how the recorded one was made).
python3 -c 'print("The quick brown fox jumps over the lazy dog and keeps running through the field. " * 210)' > pp2048.txt

# 2. Cold prefill: 3 runs, 32-row chunks, one decode step, rows pinned.
python3 tools/bench_report.py \
  --engine <binary, or the wrapper that runs it in a container> \
  --model <first shard, at the path the engine sees> \
  --prompt-file <path to pp2048.txt> \
  --depths 0 --steps 1 --runs 3 --chunked-prefill 32 \
  --expect-prefill-rows 2420 \
  --roofline-model <first shard, at the path this host sees>
#    (--no-roofline instead, when the host cannot read the engine's GGUF path)

# 3. The same, on the sequential path (default), for the like-for-like pair.
python3 tools/bench_report.py ... --depths 0 --steps 1 --runs 3 --expect-prefill-rows 2420
```

The report prints, per depth, the decode min/median, then for prefill: the row count and
prompt token count, every run's rows/seconds/rate, and the min/median of the rates. Record
the revision (`git rev-parse HEAD`), the load time each run reports, the chunk width, and
whether the run was chunked or sequential — the chunked path sums the same products in a
different order and perturbs greedy output at near-ties (`notes/benchmarks.md`), so a
token comparison has to name the path. Runs are serial: one engine at a time, machine
otherwise idle.

## 2. The per-stage budget for 1 ms/token

`tools/prefill_budget.py` turns the GGUF tensor table into a budget. A chunk reads each
weight matrix once for all of its rows, so in the one-chunk case a stage's bytes per token
are its one-pass bytes divided by the row count; a prefill row still does one token's
arithmetic, so its MACs per token are one token's (one MAC per weight element it
multiplies). The routed experts differ on both sides (a 2 420-row pass selects all 512 of
them, a single row multiplies 8); the LM head runs for the last row only; the embedding is
a per-row gather. Memory time is bytes ÷ 237 GB/s, arithmetic time is MACs ÷ the device
peak, and a stage is charged the larger of the two. The target is shared out in proportion
to those costs. Section 2.2 prices the same reads per chunk width, which is what decides
the memory side in practice.

```sh
tools/prefill_budget.py --rows 2420            # the pp2048 fixture's row count
```

### 2.1 Theoretical budget (GGUF tensor table, no device needed)

2 420 rows, 237.0 GB/s read, 10 TOP/s ALU peak (the order `docs/performance.md` records;
`IMPROVEMENTS.md` measures the expert gather at 101 G ops/s, about 1 % of it):

| stage | MB/token | mem µs | G MAC/token | ALU µs | floor µs | share | budget µs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| attention projections (KDA + MLA) | 1.074 | 4.5 | 2.431 | **243.1** | 243.1 | 51.6 % | **516** |
| routed experts (+ dense FFN, separately: 0.041 MB, 0.094 G) | 30.843 | 130.1 | 1.887 | **188.7** | 188.7 | 40.1 % | **401** |
| shared expert | 0.104 | 0.4 | 0.236 | 23.6 | 23.6 | 5.0 % | 50 |
| dense FFN (blocks 0-1) | 0.041 | 0.2 | 0.094 | 9.4 | 9.4 | 2.0 % | 20 |
| router | 0.087 | 0.4 | 0.052 | 5.2 | 5.2 | 1.1 % | 11 |
| LM head (once per pass) | 0.177 | 0.7 | 0.0002 | 0.0 | 0.7 | 0.2 % | 1.6 |
| norms | 0.0004 | 0.0 | 0.00002 | 0.0 | 0.0 | 0.0 % | 0.0 |
| embedding (one row per row) | 0.003 | 0.0 | 0 | 0.0 | 0.0 | 0.0 % | 0.0 |
| **total** | 32.328 | 136.2 | 4.701 | 470.1 | **470.8** | 100 % | **1 000** |

Read off the table:

- **The floor is 0.471 ms/token = 2 124 tok/s**, 2.12x faster than the 1 ms/token target.
  It is an *arithmetic* floor: once the recorded ALU peak is charged, the arithmetic binds
  and costs 3.4x the memory (0.136 ms/token, 7 353 tok/s, for the bytes in this table).
  The published 6 277 tok/s "prefill roofline" is the memory-only variant of the same
  one-pass model at 2 048 rows. Neither is a feasibility proof: 2.2 shows the memory side
  is far tighter than these per-pass numbers suggest once the chunk width is accounted for.
- **The attention projections are the largest arithmetic term, not the MoE**: 2.431 G
  MAC/token against the routed experts' 1.887 G, because each of the 36 KDA blocks runs six
  2 560-wide projections per token (q, k, v, f_a, g_a, output) while the router selects
  8 of 512 experts of width 768.
- **Every ALU-bound stage needs 4.71 T MAC/s to fit its budget** — 47 % of the recorded
  peak, the same number for all of them, because the budget is proportional to each
  stage's arithmetic. The memory side is not tight *in the one-chunk case*: there the
  routed experts may take 77 GB/s of the 237 available. 2.2 applies the chunk width the
  engine actually runs, which changes that conclusion.
- **The arithmetic column is proportional to the assumed peak.** The crossover is
  4.7 TOP/s: at that peak the floor is 1 ms/token, below it the target is unreachable at
  any kernel efficiency. The recorded "order 10 TOP/s" is an order of magnitude, not a
  probe result, so pinning that number is worth a probe of its own.
- Two caveats on the arithmetic column: a Q4_K/Q6_K weight element costs more than one
  ALU op (unpacking), so the column is optimistic for the quantised dots; and the
  activation-bound work (MLA scores over the cache, the KDA delta rule, norms, epilogues)
  is not in the model at all — it is the profile's business, not the tensor table's.

### 2.2 The bandwidth bound is width-dependent, and it is the harder one

At 237 GB/s, 1 000 tok/s allows **237 MB of reads per evaluated token** — every weight
byte that token's share of the pass touches, expert weights included. Because a chunk
reads each matrix once for all of its rows, the bytes one token costs are a property of
the *chunk width*, not of the model alone, and the expert table is 74.64 GB against a
serving pass width of 32 rows.

The tool prices that with the number of distinct experts a chunk selects,
`D(w) = 512 x (1 - (1 - 1/512)^(8w))`. That is an **analytical estimate, not a
measurement**: it treats each row's 8 selections as independent uniform draws from 512
experts. A trained router is not uniform, and skew lowers the distinct count, so the
estimate is conservative for this bound. The one observation on this box is the
grouped-MoE run, which touched ~502 of 512 experts at width 256 — `D(256) = 502.7` — so
the model is anchored at that width and an estimate at every other; no capture of the
selected ids for a 2 420-row pass exists, so the capture is on the list in 2.4.

| chunk width | distinct experts/chunk | MB/token | bandwidth cap | vs the 237 MB bound |
| --- | --- | --- | --- | --- |
| 32 (the serving pass width) | 201.6 | 1 017 | 233 tok/s | 4.3x over |
| 64 | 323.8 | 787 | 301 tok/s | 3.3x |
| 128 | 442.8 | 529 | 448 tok/s | 2.2x |
| 256 (the engine's buffer limit) | 502.7 | 299 | 793 tok/s | 1.3x |
| one 2 420-row pass | 512.0 | 32.3 | 7 331 tok/s | 0.14x |
| per-row dispatch (what ships) | no sharing | 1 166 | 203 tok/s | 4.9x |

Three consequences, and they are harder than the arithmetic budget:

1. **The 6 277 tok/s roofline is the one-chunk case.** It is what the model costs when a
   single pass reads every weight once. Nothing runs that way — the pass grid is 32 rows
   and the buffers hold 256 — so the bandwidth caps that apply to this engine's shapes are
   233-793 tok/s. The 1 ms/token target needs the traffic per token under 237 MB, which
   needs a chunk of **at least ~327 rows** (analytical) even with a perfectly deduplicating
   expert schedule, i.e. 27 % wider than the engine's buffers hold today.
2. **The shipped per-row expert dispatch cannot reach the bound at any width.** It reads
   each row's 8 experts per row, so its expert traffic is 8/512 of the table per token
   (1 166 MB) however the rows are grouped — 4.9x the bound, cap 203 tok/s. An expert's
   rows have to share one read before chunk width matters at all.
3. **So the arithmetic floor is not a feasibility proof.** 0.471 ms/token is what the
   tensors and the recorded ALU peak allow *if* a token's traffic is 32 MB, which takes the
   wide grouped chunk. Both budgets must hold at once, and at every width the engine can
   run today the memory bound is the binding one.

### 2.3 Historical measurements (what this box has actually done)

Every number here was measured earlier; none of it was re-measured for this note.

| measurement | prompt length | value | source |
| --- | --- | --- | --- |
| pp2420, 32-row chunks | 2 421 tokens / 2 420 rows | 29.47 tok/s median (29.45, 29.47, 29.49) = **33.9 ms/token**, 82 s per pass | `IMPROVEMENTS.md`, HEAD `882c363` |
| pp2420, chunk width 64 / 128 / 256 | 2 420 rows | 29.65 / 29.30 / 29.43 tok/s medians | same |
| pp2420, grouped MoE | 2 420 rows | 8.67 tok/s at width 256 (0.29x the per-row path) | same |
| per-token prefill cost vs length | 321 / 621 / 1 221 / 2 421 tokens | 32.7 / 32.8 / 33.1 / 34.0-34.8 ms/token | same |
| kernel shares (rocprofv3, one run) | **120 tokens** | 4.76 s kernel time = 39.7 ms/token: routed-expert GEMV 15.7 ms (40 %), chunk GEMMs 8.2 ms (21 %), routed GEMV variants 6.7 ms (17 %), router 2.5 ms (6 %), batched KDA delta 2.3 ms (6 %), everything else 4.0 ms (10 %) | `docs/performance.md` |
| documented pp2048 range across sessions | 2 420 rows | 29.3-30.7 tok/s; ~5 % ambient drift between sessions | `README.md`, `docs/quality.md` |

Against the budget: the measured 33.9 ms/token is **72x** the 0.471 ms/token floor and
34x the 1 ms/token target. If the 120-row profile's shares held at 2 420 rows, the
routed-expert stage would be ~19 ms/token against a 401 µs budget — a ~47x gap in that
stage alone — and the projection GEMMs ~8 ms/token against 516 µs. The per-row MoE
schedule is the structural reason on the expert side: it dispatches each row's 8 experts
and reads those matrices per row, so the pass reads the whole expert table
2 420 × 8/512 ≈ 38 times instead of once. For scale, the same pass at its own 32-row
width has a bandwidth cap of 233 tok/s (2.2), so the measured 29.5 tok/s is 13 % of what
its traffic alone allows — the gap is kernel efficiency of the expert gather before it is
traffic, and the traffic is still 4.3x the target's allowance.

The one-pass budget above is only reachable by a schedule that reuses an expert's rows
(every grouped attempt so far is 3.4x slower because the host loop and the small GEMMs
cost more than the reuse saves), so the expert budget is a *grouped-kernel* budget.

### 2.4 What needs a fresh profile at pp2048

The existing profile is a **120-token** prompt on an older tree. At 120 rows the pass is
dominated by per-launch overhead — that is why "chunk GEMMs" is 21 % there — and the
O(position) MLA score term is ~20x smaller than at 2 420 rows. To turn the budget into a
plan the following has to be measured at HEAD, on `pp2048.txt`, serially:

1. per-kernel wall time for one 2 420-row pass at width 32 (rocprofv3, one run), mapped
   onto the stages above: attention projections, routed expert gather, shared expert,
   dense FFN, router, KDA delta rule, MLA scores, norms/epilogues;
2. PMC counters on the same pass for the two ALU-bound stages (waves retired per CU and
   ALU utilisation for the projection GEMMs and the expert gather), which is what the
   101 G ops/s figure was: the *expert* gather only, on the older tree;
3. the projection GEMM's achieved MAC/s as a function of the pass width (32/64/128/256),
   since the budget charges them as one pass over the matrices;
4. the KDA delta rule and MLA score time separately, at 321/621/1 221/2 421 rows, to size
   the activation-bound part the budget leaves out;
5. the router at 2 420 rows (the row-indexed router kernel), whose 6 % share at 120 rows
   does not transfer;
6. **the selected expert ids for one 2 420-row pass at widths 32 and 256**, which is the
   one number in 2.2 that is an analytical estimate rather than an observation: with the
   ids, the distinct-expert count per chunk and the expert bytes per token become measured
   rather than uniform-draw assumptions.

Until (1)-(6) exist, the honest statement is the one in `IMPROVEMENTS.md`: prefill is
measured-not-paying at ~29.5 tok/s for this design. The 1 ms/token budget is a target
whose largest arithmetic item (516 µs of attention projections) has never been profiled at
the row count it is quoted for, and whose bandwidth bound needs a chunk wider than the
engine buffers plus a grouped expert read that no attempt has made pay yet.
