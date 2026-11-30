# Performance: what is measured, what it means, and what is closed

All figures are medians of three runs on an idle machine, release build, greedy decoding, produced by
`tools/bench_report.py` (which needs only the Python standard library). The full attempt log, including
every rejected variant with its number, is in `IMPROVEMENTS.md`; this page is the summary a reader
needs to judge the numbers.

## Current numbers

| measurement | value | reference on the same box |
| --- | --- | --- |
| decode, short context | **24.2 tok/s** (48.5 % of the memory roofline; live 26.1) | llama.cpp CPU: 12.52 tok/s (1.93x) |
| decode, tg128 | **24.1 tok/s** (48.4 %) | 12.52 tok/s |
| prefill, pp2048, chunked, 1024-row passes | **824 tok/s** (13.1 % of the one-pass roofline; live 788.6) | llama.cpp prompt eval: 24.20 tok/s |
| load | ~1.2 s for 74.87 GiB (zero-copy mapping) | — |

The two references measure different ceilings, so both are quoted: decode is bounded by **memory
bandwidth**, and prefill's quoted ceiling applies the same byte model to one pass over all rows.

## How the rooflines are derived

- Decode must read every weight the token touches: `tools/bytes_per_token.py` computes **4.753 GB** per
  token from the GGUF layout and the routing (8 of 512 experts), and the bandwidth probe measures
  **237 GB/s**, so the ceiling is **49.9 tok/s**. The engine is at 48.4-48.5 % of it.
- Prefill reads each weight once per pass, so the byte model gives **6,277 tok/s** at 2 048 rows
  (0.159 ms/token). That is a memory ceiling: at the device's recorded ALU peak the arithmetic binds
  instead and costs 3.4x the memory, and the per-stage budget for a 1 ms/token pass is in
  `notes/prefill-baseline.md`. The engine is at 13.1 %.

## Where the time goes

`rocprofv3 --kernel-trace` over one 2 420-row pass at the shipped configuration (chunk 1024; 2 890 ms
of GPU busy time against 2 870 ms wall, so the host leaves no gap):

| kernel | time | share |
| --- | --- | --- |
| dense int8 tile (`GemmVwmmaTileKernel` + pre-swizzled variant) | 780 ms | 27 % |
| routed experts (`GroupedExpertWmmaGemvKernel`, all quant types) | 787 ms | 27 % |
| tiled MLA (`MlaTiledGroupAttendKernel` / fp16 variant) | 348 ms | 12 % |
| chunkwise KDA (`DeltaRuleChunkwiseKernel` + conv/gate) | 339 ms | 12 % |
| dense quantiser (`QuantizeGemmActivations32Kernel`) | 128 ms | 4 % |
| norms, router, fp16 router tiles, combine, silu/quant, misc | ~510 ms | 18 % |

The pre-campaign profile (below, kept as history) put 57 % of the pass in the per-row routed-expert
GEMV at ~1 % ALU utilisation; that stage is now the single-launch grouped GEMM on the matrix cores and
is DRAM-bound at 190-218 GB/s, which is why further work targets the dense tile and the tail stages.

## Closed by measurement

Each of these was tried and produced a number, not an opinion; the detail is in `IMPROVEMENTS.md`.
This table predates the 2026-11-29/30 campaign and is kept as history; the campaign's own rejected
levers are in the second table.

| hypothesis | experiment | result |
| --- | --- | --- |
| locality / TLB across the 4 GB expert table | `LING3_FORCE_EXPERT=0` | identical (29.78 vs 29.78 tok/s) |
| dot4 int8 instructions | `__builtin_amdgcn_sdot4` | unavailable for `gfx1151` in this toolchain (probe) |
| four output rows per warp | tiled prepared dot | identical |
| wider loads | 32-bit loads in the wide dot | +0.7 %, inside noise |
| lane occupancy | narrow vs wide work split | identical |
| accumulate-chain latency | four independent integer chains | slightly worse |
| fewer bytes per token | Q8_0 -> Q6_K substitution (-16 % bytes) | **4x slower** (4.93 vs 19.63 tok/s) |

The last one is the most informative: at 39 % of the roofline the engine was *not* bandwidth-bound, so
re-quantising could not help, and Q6_K's unpacking costs compute in an already latency-exposed path.

Campaign levers measured and rejected (all recorded with numbers in `notes/optimization-plan.md`):

| lever | result |
| --- | --- |
| host-loop grouped MoE (~500 buckets, ~6 launches each) | 3.4x slower than the per-row path |
| 2D 64x32 dense tile | 0.45-1.21x per shape (48 KB LDS = one block/CU) |
| 256-row dense tile with tails on | neutral (+0.9 % without tails) |
| 32-row routed-expert bucket tile | spill-free, removes 40 % of weight tiles, **4.9 % slower** (occupancy) |
| MoE gate/up epilogue fusion | bit-identical, **0.4 % slower** (kept off) |
| HIP graph, decode step | <=0.2 % (1 666 launches are device-side dispatch, not host gap) |
| HIP graph, prefill chunk | 0.00 % host gap (host already finishes first) |
| 32-row KDA sub-chunk with rescaling | 1.05x slower and overflows at gate -160 |
| `v_dot4_i32_i8` dense GEMV | bit-identical but 5 % slower (7.1 TOPS against 53 for the matrix cores) |
| Q6_K decode re-quantisation | 4x slower (no headroom at 48 % of the roofline) |

## What was adopted

Prepared Q8_0 activation path across projections, head and router, chunk-batched KDA delta rule, chunk
GEMMs for the gate/beta/output-gate projections, batched output-gate normalisation and sigmoid, and a
row-indexed router kernel: decode 16.9 -> 19.6, prefill 25.5 -> 30.7 in that first session.

The 2026-11-29/30 campaign then added: routed experts on the tiled IU8 matrix cores for every quant
type (Q4_K/Q6_K/Q5_K/Q8_0, one launch per matrix, Q6_K sub-block lane map, `__launch_bounds__`),
the wide/128-row/256-row dense tiles with a pre-swizzled Q8_0 layout, fp16 router/beta tiles,
chunkwise KDA with chunk-batched epilogues, the 64-query fp16 MLA, 512 -> 1024-row passes, and the
canonical MoE bucket order. Net: **prefill 668.9 -> 824 tok/s** (pp2048, chunk 1024) and **decode
18.2/17.95/17.25 -> 24.1/23.4/22.3 tok/s** at depth 0/512/2048, 48.5 % and 13.1 % of their rooflines.
The campaign also fixed three block-42 MTP defects, a missing `kQ4_0` expert dispatch and a NaN LDS
residue in a partial KDA sub-chunk; the last one is what made served greedy decode reproducible and
`tools/check_http_restore.py` pass again.

## What remains, and why it is not a tuning step

The campaign's measured bounds, in the plan's own terms: the dense tile is optimal at 128 rows (the
256-row tile is neutral and the 2D tile loses), the routed expert stage is DRAM-bound at 190-218 GB/s
after the launch bound (and the 32-row bucket tile loses on occupancy), MLA is L2-bound (a 3.6x cut in
key loads bought 6 %), and the KDA chunkwise form is bound by its O(kSub^2) UT substitution. Those four
account for ~70 % of the pass; the rest is the dense quantiser, norms, the router and launch overhead.

So the honest statement is: **824 tok/s pp2048 and 24.2 tok/s decode are what this implementation
reaches on this box**, and the remaining gap to 1 000 tok/s prefill is ~1.2x spread over stages that
are each within ~1.5-2x of their measured bound. `notes/optimization-plan.md` names the next
structural levers (a weight-stationary dense tile, a per-head-shared MLA cache tile, a wider chunk
with bucket-aware expert tiles) and the measurements that bound them; no further increment should be
claimed without such a measurement.
