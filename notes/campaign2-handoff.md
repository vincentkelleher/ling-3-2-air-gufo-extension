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
