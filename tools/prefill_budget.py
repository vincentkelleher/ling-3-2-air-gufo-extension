#!/usr/bin/env python3
"""Per-stage budget for a prefill target, from the GGUF tensor table.

Answers "if a prefill token may cost 1 ms, how many microseconds may each stage
have?" by giving every stage the share of the target that its own roofline cost
implies. It needs no GPU and no model run: `tools/roofline.py` parses the tensor
table, and this script turns its per-stage bytes and weight elements into time.

    tools/prefill_budget.py --rows 2420 --target-ms 1.0

Per stage:

- one prefill pass over `rows` rows reads each weight matrix once, so a stage's
  bytes per token are its one-pass bytes divided by the row count;
- a prefill row still performs one token's arithmetic, so its MACs per token are
  one token's (one multiply-accumulate per weight element it multiplies);
- the routed experts differ on both sides: a 2 420-row pass selects all 512
  experts (8 per row) so the pass reads the whole expert table, while one row
  multiplies 8 of them;
- the LM head runs for the last row only (the logits the next decode step needs),
  and the embedding is a per-row gather rather than a matrix the pass reuses;
- memory ms/token = bytes/token / bandwidth, arithmetic ms/token = MACs/token /
  ALU peak, and the stage's cost is the larger of the two.

The model charges *weight* traffic and arithmetic only. The activation-bound
stages (MLA scores over the cache, the KDA delta rule, norms and epilogues) are
not derivable from the tensor table, so their budget is whatever the profile
says they take; see notes/prefill-baseline.md.

A second table answers the same question from the memory side alone, because the
roofline above is *not* a feasibility proof: how many bytes one evaluated token
costs depends on how many rows share a chunk, since a chunk reads each weight
matrix once for all of its rows. The expert table is 74.6 GB, so a chunk that
only amortises it over 32 rows spends ~1 GB per token whatever the arithmetic
budget says.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import roofline

DEFAULT_ROWS = 2420  # pp2048 fixture: 2421 prompt tokens, so 2420 prefill rows
# tests/forward_test.cpp: "the engine's buffers hold 256 rows", so a wider chunk is not a
# flag away even where the arithmetic wants one.
ENGINE_CHUNK_ROWS = 256
# docs/performance.md records the device's vector-ALU peak as "of order 10 TOP/s"
# (IMPROVEMENTS.md measures the expert gather at 101 G ops/s, ~1 % of it). It is an
# order of magnitude, not a probe result, and the arithmetic column is proportional
# to it: at 3.7 TOP/s every arithmetic time below triples.
DEFAULT_PEAK_OPS = 10e12
DEFAULT_TARGET_MS = 1.0


def stage_costs(tensors, shape, rows, bandwidth_gbs, peak_ops, depth=0):
    """Bytes and MACs one prefill token costs in each stage, as ms of each bound."""
    bytes_by_stage, macs_by_stage = roofline.stage_totals(
        tensors, shape, shape["top_k"], depth, dense_ffn_stage="dense")
    expert_scale = shape["n_expert"] / shape["top_k"]
    costs = {}
    for stage, n_bytes in bytes_by_stage.items():
        macs = macs_by_stage[stage]
        if stage == "experts":
            pass_bytes = int(n_bytes * expert_scale)
        elif stage == "embedding":
            # One row's weights per row: the pass gathers `rows` rows, not one matrix.
            pass_bytes = n_bytes * rows
        else:
            pass_bytes = n_bytes
        if stage == "head":
            macs = macs / rows  # the head runs for the last row only
        bytes_per_token = pass_bytes / rows
        memory_ms = bytes_per_token / (bandwidth_gbs * 1e9) * 1e3
        arithmetic_ms = macs / peak_ops * 1e3
        costs[stage] = {
            "pass_bytes": pass_bytes,
            "bytes_per_token": bytes_per_token,
            "memory_ms": memory_ms,
            "macs_per_token": macs,
            "arithmetic_ms": arithmetic_ms,
            "bound_ms": max(memory_ms, arithmetic_ms),
        }
    return costs


def budget(costs, target_ms):
    """Share the target out in proportion to each stage's own roofline cost."""
    total = sum(cost["bound_ms"] for cost in costs.values())
    for cost in costs.values():
        cost["share"] = cost["bound_ms"] / total if total else 0.0
        cost["budget_ms"] = target_ms * cost["share"]
    return total


def distinct_experts(width, n_expert, top_k):
    """Expected distinct experts a `width`-row chunk selects.

    Analytical, not measured: it treats every row's `top_k` selections as independent
    uniform draws from `n_expert` experts. A trained router is not uniform, and skew
    would lower the distinct count (fewer bytes than this), so the estimate is
    conservative for the bandwidth bound. The one observation on this box is the
    grouped-MoE run, which touched ~502 of 512 experts at width 256 — this returns
    502.7 there, so the model is calibrated at that width and an estimate elsewhere.
    """
    selections = width * top_k
    return n_expert * (1.0 - (1.0 - 1.0 / n_expert) ** selections)


def chunk_bytes_per_token(costs, shape, width, rows):
    """Bytes one evaluated token costs when a `width`-row chunk shares the weight reads.

    A chunk reads each projection, shared-expert and router matrix once for all of its
    rows, and each distinct routed expert's matrices once; the head runs once per pass.
    """
    if not 0 < width <= rows:
        raise ValueError(f"chunk width {width} is outside 1..{rows}")
    expert_table_bytes = costs["experts"]["pass_bytes"]  # a full pass reads all of it
    per_chunk_bytes = sum(costs[stage]["pass_bytes"] for stage in
                          ("attention", "shared", "router", "dense", "norms"))
    distinct = distinct_experts(width, shape["n_expert"], shape["top_k"])
    per_token = (expert_table_bytes * distinct / shape["n_expert"]
                 + per_chunk_bytes) / width
    return per_token + costs["head"]["bytes_per_token"] \
        + costs["embedding"]["bytes_per_token"]


def width_for_bytes(costs, shape, rows, bytes_per_token, top_k=None):
    """The narrowest chunk whose bytes/token fit the budget, or None if none does."""
    for width in range(1, rows + 1):
        if chunk_bytes_per_token(costs, shape, width, rows) <= bytes_per_token:
            return width
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", default=roofline.DEFAULT_GGUF)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS,
                        help="prefill rows in one pass (default: the pp2048 fixture's "
                             "2 420)")
    parser.add_argument("--bandwidth", type=float, default=roofline.DEFAULT_BANDWIDTH,
                        help="measured read bandwidth in GB/s")
    parser.add_argument("--peak-ops", type=float, default=DEFAULT_PEAK_OPS,
                        help="device MAC/s used for the arithmetic bound (default 10e12, "
                             "the order docs/performance.md records)")
    parser.add_argument("--target-ms", type=float, default=DEFAULT_TARGET_MS,
                        help="per-token target the budget is spread over, in ms")
    parser.add_argument("--depth", type=int, default=0,
                        help="context already in the cache, in tokens")
    parser.add_argument("--chunk-widths", type=int, nargs="+", default=[32, 64, 128, 256],
                        help="chunk widths for the bandwidth table")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.gguf):
        sys.exit(f"missing {args.gguf}")
    if args.rows <= 0:
        sys.exit("--rows must be positive")
    tensors, fields = roofline.load_all_shards(args.gguf)
    shape = roofline.model_shape(fields)
    costs = stage_costs(tensors, shape, args.rows, args.bandwidth, args.peak_ops,
                        args.depth)
    total_bound = budget(costs, args.target_ms)
    ordered = sorted(costs.items(), key=lambda item: -item[1]["bound_ms"])
    token_budget_bytes = args.bandwidth * 1e9 * args.target_ms / 1e3
    widths = [width for width in args.chunk_widths if 0 < width <= args.rows]
    bandwidth_rows = [{
        "width": width,
        "distinct_experts": distinct_experts(width, shape["n_expert"], shape["top_k"]),
        "bytes_per_token": chunk_bytes_per_token(costs, shape, width, args.rows),
    } for width in widths + ([args.rows] if args.rows not in widths else [])]
    for row in bandwidth_rows:
        row["cap_tok_s"] = args.bandwidth * 1e9 / row["bytes_per_token"]

    if args.json:
        print(json.dumps({
            "rows": args.rows,
            "bandwidth_gbs": args.bandwidth,
            "peak_ops": args.peak_ops,
            "target_ms": args.target_ms,
            "stages": {stage: cost for stage, cost in costs.items()},
            "total_bound_ms": total_bound,
            "implied_tok_s": 1000.0 / total_bound,
            "pass_bytes": sum(cost["pass_bytes"] for cost in costs.values()),
            "bandwidth_budget_bytes_per_token": token_budget_bytes,
            "chunk_widths": bandwidth_rows,
            "width_for_bandwidth_budget": width_for_bytes(costs, shape, args.rows,
                                                          token_budget_bytes),
        }, indent=1))
        return

    print(f"{args.rows} prefill rows, {args.bandwidth:.1f} GB/s read, "
          f"{args.peak_ops / 1e12:.2f} TOP/s ALU peak, target {args.target_ms:.3f} ms/token")
    print(f"{'stage':<10} {'MB/pass':>10} {'MB/tok':>8} {'mem ms':>8} "
          f"{'G MAC/tok':>10} {'alu ms':>8} {'bound ms':>9} {'budget us':>10}")
    for stage, cost in ordered:
        if cost["bound_ms"] <= 0.0:
            continue
        print(f"{stage:<10} {cost['pass_bytes'] / 1e6:>10.1f} "
              f"{cost['bytes_per_token'] / 1e6:>8.3f} {cost['memory_ms']:>8.3f} "
              f"{cost['macs_per_token'] / 1e9:>10.3f} {cost['arithmetic_ms']:>8.3f} "
              f"{cost['bound_ms']:>9.3f} {cost['budget_ms'] * 1e3:>10.1f}")
    print(f"{'total':<10} "
          f"{sum(c['pass_bytes'] for c in costs.values()) / 1e6:>10.1f} "
          f"{sum(c['bytes_per_token'] for c in costs.values()) / 1e6:>8.3f} "
          f"{sum(c['memory_ms'] for c in costs.values()):>8.3f} "
          f"{sum(c['macs_per_token'] for c in costs.values()) / 1e9:>10.3f} "
          f"{sum(c['arithmetic_ms'] for c in costs.values()):>8.3f} "
          f"{total_bound:>9.3f} {args.target_ms * 1e3:>10.1f}")
    print(f"modelled floor {total_bound:.3f} ms/token = {1000.0 / total_bound:.0f} tok/s "
          f"at {args.rows} rows; the target {args.target_ms:.3f} ms/token is "
          f"{args.target_ms / total_bound:.2f}x it")
    print("not modelled: MLA scores over the cache, the KDA delta rule, norms and "
          "epilogues (activation-bound; sized by a profile)")

    # The memory side on its own, per chunk width: the arithmetic floor above does not
    # prove the target is reachable, because a narrow chunk cannot amortise the reads.
    print(f"\nbandwidth bound: {args.target_ms:.3f} ms/token at {args.bandwidth:.1f} GB/s "
          f"allows {token_budget_bytes / 1e6:.1f} MB read per evaluated token")
    print(f"{'chunk':>7} {'distinct':>9} {'MB/token':>9} {'cap tok/s':>10} "
          f"{'vs bound':>9}")
    for row in bandwidth_rows:
        label = "one pass" if row["width"] == args.rows else str(row["width"])
        print(f"{label:>7} {row['distinct_experts']:>9.1f} "
              f"{row['bytes_per_token'] / 1e6:>9.1f} {row['cap_tok_s']:>10.0f} "
              f"{row['bytes_per_token'] / token_budget_bytes:>8.2f}x")
    # The schedule the engine ships reads each row's 8 experts per row, so its expert
    # traffic is top_k/n_expert of the table per token at any chunk width.
    no_reuse = (costs["experts"]["pass_bytes"] * shape["top_k"] / shape["n_expert"]
                + costs["head"]["bytes_per_token"] + costs["embedding"]["bytes_per_token"])
    print(f"{'per row':>7} {'':>9} {no_reuse / 1e6:>9.1f} "
          f"{args.bandwidth * 1e9 / no_reuse:>10.0f} "
          f"{no_reuse / token_budget_bytes:>8.2f}x   (no expert reuse: the schedule "
          f"shipped today)")
    needed = width_for_bytes(costs, shape, args.rows, token_budget_bytes)
    if needed is None:
        print(f"no chunk width up to {args.rows} rows fits the bound")
    else:
        print(f"the bound needs a chunk of at least {needed} rows (analytical distinct-expert "
              f"count; the engine buffers {ENGINE_CHUNK_ROWS} rows) and no per-row expert "
              f"re-reads")


if __name__ == "__main__":
    main()
