# Campaign 2 — handoff

State when the campaign stopped: `master` at `f339a4e`, six phase branches pushed, module
`67ce463b…` (install digest `20b616ff71f6`) deployed to `runtime/ext` with its backup
`ext.bak-20261201-033249`, live checks green, llama-swap left stopped.

| measurement | before | after |
| --- | --- | --- |
| decode depth 0 / 512 / 2048 | 26.71 / 26.30 / 24.77 tok/s | **28.02 / 27.63 / 25.85** |
| decode tg128 | 26.63 | **27.98** |
| prefill pp2048 (3 381 rows, chunk 1 024) | 842.93 tok/s | **901.12** |
| image prefill (605 rows, 576 vision) | 27.7 tok/s | **896.3** |

Closed: D1, P1, D2+D3, P5, plus P2 and P3 closed **by measurement** (their levers were built and lost:
see the Campaign 2 records). Open: **D4+P4** and **D5**.

## Session of 2026-12-01 (second campaign, measurement base first)

`master` at `dc8a506`, pushed. Three commits on top of `95fdefb`:

- **`4f9a889`** — the bytes report: `LING3_BYTES=1 ling3_air_config_test` sums the mapped
  `Tensor::bytes` each tensor family reads (`LING3_BYTES_DEPTH` adds the KDA state and MLA cache),
  `tools/bytes_per_token.py` joins that with `LING3_PROFILE`/`LING3_MOE_TIMING` into bytes/ms/GB/s per
  family and marks the analysis' claims confirmed/contradicted, `tools/campaign2/profile_stages.sh`
  takes the inputs, `tools/bytes_per_token_test.py` covers the parsers on the CPU.
- **`cf5aeca`** — `tools/campaign2/matrix.sh` (the campaign-level arms in one command; depth 32768
  behind `full` because the harness fills a depth one decode step per token, ~22 min per run),
  `engine_wrap.sh` (honours `LING3_CONTEXT`, so depths above 4096 are not capped). Baseline below.
- **`dc8a506`** — `LING3_PROFILE=1` also splits the decode ffn/moe window, and the three rejected
  levers are recorded with their numbers.

**The decode stage map changed the picture.** One token: 34.4 ms, 4.915 GB of weights (the analysis'
4 753 MB is low; the difference is mostly the 117 MB of F32 absorb matrices).

| part | ms/token | bytes | achieved |
| --- | --- | --- | --- |
| kda proj | 5.57 | 1 170 MB | **210 GB/s, 89 % — no headroom left** |
| conv/gate | 5.50 | 799 MB | 144 GB/s |
| delta rule | 2.22 | state x6 | 193 GB/s |
| norm/out | 2.44 | 390 MB | 160 GB/s |
| ffn/moe | 15.27 | | 113 GB/s |
| — norm + router dot | 2.01 | 210 MB | ~105 GB/s |
| — **router select** | **2.25** | ~40 KB | **no traffic at all: 56 us x 39 launches** |
| — routed gather | 8.60 | 1 516 MB | **176 GB/s, 74 %** |
| — shared expert + dense FFN | 2.41 | 351 MB | 146 GB/s |
| mla attention | 2.70 | 326 MB | 121 GB/s |

So the routed gather was never at 98.8 GB/s — that number divided the whole window's bytes by the
whole window's time. The three levers aimed at it (compacted expert grid, rows per warp, `v_dot4_i32_i8`)
all measured neutral-to-negative and are reverted with their numbers in `notes/optimization-plan.md`.
**The next levers, in measured order: the router select (2.25 ms for no traffic — the same defect P5
fixed in prefill), the router dot (105 GB/s), then the gather's remaining 1.36x.**

Matrix baseline on `dc8a506`'s parent tree (`4f9a889`, forward_test sha256 `11c2c21a…`), GPU exclusive:
pp512 874.2, pp2048 910.2, pp4096 919.8, pp8192 909.2 tok/s; decode 28.38 / 28.02 / 26.14 / 21.40 at
depth 0/512/2048/8192; TG128 28.36, TG256 28.31; MTP 16/16 drafts accepted, 2.85 s per 32 tokens.

**Pending here:** depth 32768 in the matrix (`matrix.sh base full`, ~45 min) and the prefill-side
QFN comparison (recorded as unavailable in comparable form: the only same-box QFN numbers are the
Swift-1.5/Qwen3.8 service that shares this GPU, on a different checkpoint).

**Box state:** llama-swap's router is up on :8080 (pid 179947; it reloads its model on the next
request — I stopped its container for the exclusive window and `podman stop`ped it, which llama-swap
restarts on demand). The GPU is free: GTT 10 GB of 124 GB used. `llama-swap.service` is not a unit in
this user's systemd scope, so `systemctl` cannot manage it; the process is the handle.

## What to do first

1. Rebuild the loop: `tools/campaign2/README.md` lists every wrapper and the paths it assumes. The two
   traps that cost time: an empty `LING3_PROMPT_FILE` is not an unset one, and the operator suite must
   compile the translation units, not `src/hip/*.hip`.
2. Take **D5's rollback** before anything else. Its baseline is green on this tree
   (`ling3_air_mtp_test` 0 failures, 16/16 drafts accepted, loop reproduces plain decode), and its cost
   is isolated: 2.92 s for 32 tokens (11 tok/s) against 28 tok/s plain, of which the
   `SnapshotState`/`RestoreState` pair (145-155 MB per step) and two trunk re-feeds are the parts D5
   replaces. The card's ceiling is already proven (a single-token verify caps at 0.94-0.95x plain), so
   the win has to come from a *multi-row pass whose per-row reduction order is the single-row
   kernel's* -- that is the thing to build, not a bookkeeping fix.
3. Then **D4+P4**, but resolve the fp16 question first: the plain cast of the router / beta / gate is
   **+2.4 % decode** and takes golden from 4/4 to 3/4, so the next attempt needs a numerics argument
   (fp16 only where the tensor is already at or below fp16 resolution, or a compensated rounding),
   not a wider cast. The FP16 `k_absorb`/`v_absorb` and KV-cache shadow are the bit-identical parts of
   that card and are the ones to do first.
4. The remaining decode headroom, measured: `ffn/moe` is 14.77 ms of the 33.74 ms step for ~1.52 GB
   (**103 GB/s**, against 190-218 GB/s the same kernel class sustains in the prefill route). That is
   where a decode-only campaign should start.

## The two open cards, as measured here

**D4 — the FP16 KV cache shadow**: built, *bit-identical* (0 of 157 184 logits on a chunked 3 381-row
pass) and **neutral**: prefill 910.5 -> 909.6 tok/s (-0.10 %, 1/4 runs), decode -0.05 % at depth 0 and
-0.14 % at 2048. Halving the MLA cache bytes buys nothing at these depths because that stage is
L2-bound, not DRAM-bound -- the same conclusion the earlier campaign reached when a 3.6x cut in key
loads bought 6 %. Reverted.

**D4 — the FP16 router / beta / gate read**: +2.4 % decode and golden 3/4. Reverted; it needs a
numerics answer, not a wider cast.

**D5** — baseline green, cost isolated (see above). Its remaining work is a kernel family (2-token
shared-weight GEMVs, 2-token MLA, deduplicated 16-slot gather, an M=2 pass whose per-row reduction
order is the single-row kernel's), which is why it is the last card.

## Discipline that produced these numbers

Interleaved A/B with a median of 3, a knob inside **one** binary for anything under ~2 % (cross-binary
prefill readings move by ~1 % on this box for identical code -- measured twice), golden 4/4 and
`ctest -R '^ling3_air'` 12/12 at every accepted commit, `tools/ppl_check.py` for any arithmetic change,
and `tools/check_http_restore.py` before a deployment. Every rejected lever keeps its number in
`notes/optimization-plan.md`.
