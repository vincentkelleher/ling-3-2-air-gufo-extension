#!/usr/bin/env python3
"""Active bytes per token and achieved bandwidth per tensor family, for campaign 2.

Two inputs, both produced by the engine itself:

  * the byte counts. `LING3_BYTES=1 ling3_air_config_test` prints one
    `active-bytes` line per scope (one decode token, one prefill pass) and one
    `cache-bytes` line per context depth, summed over the mapped `Tensor::bytes`
    the launch sites hand to the kernels -- not over a second model of the
    checkpoint. That is what makes this a report of what the runner reads rather
    than of what the plan assumes it reads.
  * the timings. `LING3_PROFILE=1` prints the decode stage split every eight
    tokens (`profile: ... attention 18.49 (kda proj 5.60, conv/gate 5.44, delta
    2.28, norm/out 2.45), ffn/moe 14.77, other 0.48, total 33.74 ms/token`), and
    `LING3_MOE_TIMING=1` prints the routed-expert stage's GPU time per prefill
    chunk.

The tool joins the two into bytes/second per family, checks the campaign-2
analysis against the result, and cross-checks the routed-expert bytes against the
GGUF tensor table when a model is given.

    # host-side (no GPU): the counts
    LING3_BYTES=1 ling3_air_config_test | tee counts.txt

    # in the pod: one profile log per depth
    python3 tools/bench_report.py --engine ... --depths 0 512 --steps 16 --runs 1 \
        --run-env LING3_PROFILE=1 > prof-0.log

    python3 tools/bytes_per_token.py --counts counts.txt --depth 2048 \
        --profile-log prof-0.log --moe-stage-log moe.log --prefill-rows 3381 \
        --chunk 1024

`--json` prints the same table for a notes appendix. Claims are marked confirmed
or contradicted, never silently dropped; a stage with no timing is reported as
unmeasured rather than assumed.
"""

import argparse
import glob
import json
import os
import re
import struct
import sys

DEFAULT_GGUF = (
    "~/Models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/"
    "Ling-3.2-air-Q4_K_M-0000*-of-00003.gguf")

# ggml block layouts: (bytes per block, elements per block), keyed by ggml type id, for the
# storage types this checkpoint uses. Only needed by the independent GGUF cross-check.
GGML_BLOCK = {
    0: (4, 1), 1: (2, 1), 2: (18, 32), 3: (20, 32), 6: (22, 32), 7: (24, 32),
    8: (34, 32), 10: (84, 256), 11: (110, 256), 12: (144, 256), 13: (176, 256),
    14: (210, 256), 30: (2, 1),
}

# Stage -> the families its kernels read, with the source of "which bytes" noted so a reader can
# check the mapping against `src/engine.cpp` rather than trust it:
#   proj window (marks 0->3)     : the q/k/v projections (per KDA block)
#   conv/gate window (3->4)      : conv1d q/k/v, silu, L2 norm, f_a/beta/a/dt/g_a (g_a runs here
#                                  when the fused epilogue is on -- see `m.kda_epi_fuse`)
#   delta window (4->5)          : the delta rule, which walks the state `kDeltaRulePasses` times
#   out window (5->1)            : the norm+gate epilogue and the output projection
#   ffn/moe window (1->2)        : router, shared expert, dense FFN (lead blocks) and routed experts
#   MLA attention (0->1 on MLA blocks): projections, the F32 absorb reads and the cache
STAGE_FAMILIES = (
    ("kda proj", ("kda_proj",), ()),
    ("conv/gate", ("kda_conv", "kda_gate"), ()),
    ("delta", (), ("delta_rule",)),
    ("norm/out", ("kda_out",), ()),
    ("ffn/moe", ("moe_routed", "shared_expert", "dense_ffn", "router"), ()),
)

# The campaign-2 analysis' claims, with the sentence each one is taken from. A claim is reported
# confirmed, contradicted or unmeasured; nothing is quietly corrected.
CLAIMS = (
    {
        "id": "moe-bytes",
        "claim": "the ffn/moe stage reads ~1.52 GB per token",
        "quote": "notes/optimization-plan.md: `ffn/moe` spends 14.77 ms on ~1.52 GB",
        "stage": "ffn/moe",
        "measure": "bytes_without_router",
        "expect": 1.52e9,
        "tolerance": 0.03,
    },
    {
        "id": "moe-bw",
        "claim": "routed-expert decode runs at 103 GB/s",
        "quote": "notes/optimization-plan.md: ~1.52 GB (103 GB/s)",
        "stage": "ffn/moe",
        "measure": "gb_s_without_router",
        "expect": 103.0,
        "tolerance": 0.05,
    },
    {
        "id": "moe-ms",
        "claim": "the ffn/moe stage costs 14.77 ms per token",
        "quote": "notes/optimization-plan.md: ffn / MoE | 28.98 | 14.77 ms/token",
        "stage": "ffn/moe",
        "measure": "ms",
        "expect": 14.77,
        "tolerance": 0.10,
    },
    {
        "id": "token-bytes",
        "claim": "one decode token moves 4.753 GB of weights",
        "quote": "notes/optimization-plan.md appendix D: Decode bytes/token = ... = 4.753 GB",
        "stage": None,
        "measure": "total_bytes",
        "expect": 4.753e9,
        "tolerance": 0.02,
    },
    {
        "id": "kda-proj-ms",
        "claim": "the KDA projections cost 5.60 ms per token",
        "quote": "notes/optimization-plan.md: - KDA projections | 5.95 | 5.60",
        "stage": "kda proj",
        "measure": "ms",
        "expect": 5.60,
        "tolerance": 0.10,
    },
    {
        "id": "kda-conv-ms",
        "claim": "KDA conv+gate costs 5.44 ms per token",
        "quote": "notes/optimization-plan.md: - conv + gate | 3.85 | 5.44",
        "stage": "conv/gate",
        "measure": "ms",
        "expect": 5.44,
        "tolerance": 0.10,
    },
    {
        "id": "prefill-moe-bw",
        "claim": "the same kernel class sustains 190-218 GB/s in the prefill route",
        "quote": "notes/optimization-plan.md: against 190-218 GB/s the same kernel class sustains",
        "stage": "prefill moe",
        "measure": "gb_s",
        "expect": (190.0, 218.0),
        "tolerance": 0.05,
    },
)

PROFILE_RE = re.compile(
    r"^profile: (?P<tokens>\d+) tokens, attention (?P<attention>[0-9.]+) "
    r"\(kda proj (?P<proj>[0-9.]+), conv/gate (?P<conv>[0-9.]+), "
    r"delta (?P<delta>[0-9.]+), norm/out (?P<out>[0-9.]+)\), "
    r"ffn/moe (?P<ffn>[0-9.]+), other (?P<other>[0-9.]+), total (?P<total>[0-9.]+)")

# `LING3_MOE_TIMING` prints one line per prefill chunk: `[moe] rows 1024 moe_ms 377.900`. The event
# pair brackets the routed gather only (not the router, not the shared expert), which is exactly the
# window the "same kernel class in prefill" claim is about.
MOE_TIMING_RE = re.compile(r"^\[moe\] rows (?P<rows>\d+) moe_ms (?P<ms>[0-9.]+)")


def parse_counts(text):
    """Parse the engine's `active-bytes`/`cache-bytes` lines.

    Returns {'token': {...}, 'pass': {...}, 'rows': n, 'depth': {d: {...}}} with integer byte values
    under their family names, plus the pass row count.
    """
    token = None
    pas = None
    depths = {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("active-bytes "):
            fields = dict(item.split("=", 1) for item in line.split()[1:])
            scope = fields.pop("scope")
            values = {key: int(value) for key, value in fields.items()
                      if key not in ("rows", "n_expert", "n_expert_used")}
            values["n_expert"] = int(fields.get("n_expert", 0))
            values["n_expert_used"] = int(fields.get("n_expert_used", 0))
            if scope == "token":
                token = values
            elif scope == "pass":
                pas = values
                pas["rows"] = int(fields.get("rows", 0))
            else:
                raise ValueError(f"unknown scope in {line!r}")
        elif line.startswith("cache-bytes "):
            fields = dict(item.split("=", 1) for item in line.split()[1:])
            depth = int(fields.pop("depth"))
            depths[depth] = {key: int(value) for key, value in fields.items()}
    if token is None:
        raise ValueError("no `active-bytes scope=token` line: run with LING3_BYTES=1")
    return {"token": token, "pass": pas, "depth": depths}


def parse_profile(text):
    """Last `LING3_PROFILE` line in a log, as stage milliseconds per token."""
    found = None
    for line in text.splitlines():
        match = PROFILE_RE.match(line.strip())
        if match:
            found = {key: float(value) for key, value in match.groupdict().items()}
    if found is None:
        return None
    found["tokens"] = int(found["tokens"])
    # The attention window is the whole KDA mark 0->1 span, so the MLA part is what is left after
    # subtracting the KDA windows the same line reports.
    found["mla"] = (found["attention"] - found["proj"] - found["conv"] - found["delta"]
                    - found["out"])
    return found


def parse_moe_stage(text):
    """`LING3_MOE_TIMING` chunk lines -> (rows, ms) pairs."""
    pairs = []
    for line in text.splitlines():
        match = MOE_TIMING_RE.match(line.strip())
        if match:
            pairs.append((int(match.group("rows")), float(match.group("ms"))))
    return pairs


def mla_cache_bytes(counts, depth):
    entry = counts["depth"].get(depth)
    if entry is None:
        raise KeyError(f"no cache-bytes line for depth {depth}: "
                       f"have {sorted(counts['depth'])}")
    return entry


def stage_bytes(counts, depth):
    """Bytes per stage for one decode token, including cached-state traffic."""
    token = counts["token"]
    cache = mla_cache_bytes(counts, depth)
    rows = []
    for stage, families, extra in STAGE_FAMILIES:
        total = sum(token.get(family, 0) for family in families)
        total += sum(cache.get(name, 0) for name in extra)
        rows.append((stage, total))
    # MLA attention is the remainder of the attention window; the head and the norms are read in the
    # `other` window (space between one layer's FFN and the next layer's attention mark).
    mla = token.get("mla_proj", 0) + token.get("mla_absorb", 0) + cache.get("mla_cache", 0)
    # The output head is read once per token *after* the last layer's mark, so it is outside every
    # window `LING3_PROFILE` sums; counting its bytes against the layer windows would invent
    # bandwidth. It gets its own unmeasured row.
    other = token.get("norms", 0) + token.get("embd", 0)
    rows.append(("mla attention", mla))
    rows.append(("other", other))
    return rows


def join(counts, profile, depth):
    """Bytes and milliseconds per stage -> a table of GB/s."""
    stage = dict(stage_bytes(counts, depth))
    ms = {}
    if profile is not None:
        ms = {
            "kda proj": profile["proj"],
            "conv/gate": profile["conv"],
            "delta": profile["delta"],
            "norm/out": profile["out"],
            "ffn/moe": profile["ffn"],
            "mla attention": max(profile["mla"], 0.0),
            "other": profile["other"],
        }
    table = []
    for name, _, _ in STAGE_FAMILIES:
        table.append(make_row(stage[name], ms.get(name), label=name))
    for name in ("mla attention", "other"):
        table.append(make_row(stage[name], ms.get(name), label=name))
    token = counts["token"]
    table.append(make_row(token.get("head", 0), None, label="head (unprofiled)"))
    # The layer windows the profile covers: everything a token reads except the draft block (only
    # used with speculation) and the head.
    layer_bytes = token.get("total", 0) - token.get("head", 0) - token.get("mtp", 0)
    total_ms = profile["total"] if profile is not None else None
    table.append(make_row(layer_bytes, total_ms, label="layer total"))
    return table


def make_row(byte_count, milliseconds, label=None):
    row = {
        "stage": label or "",
        "bytes": int(byte_count),
        "mb": byte_count / 1e6,
        "ms": milliseconds,
        "gb_s": None,
    }
    if milliseconds:
        row["gb_s"] = byte_count / (milliseconds / 1e3) / 1e9
    return row


def prefill_moe_bytes(counts, rows, chunk):
    """Routed-expert bytes one prefill pass of `rows` rows reads at chunk width `chunk`.

    A chunk loads an expert's weights once and reuses them for every row of the chunk that selected
    it, so the table share is `min(chunk * n_expert_used, n_expert) / n_expert` per layer.
    """
    pas = counts["pass"]
    if pas is None:
        raise ValueError("no `active-bytes scope=pass` line")
    used = pas.get("n_expert_used") or 0
    total = pas.get("n_expert") or 0
    if not used or not total:
        raise ValueError("counts line has no n_expert/n_expert_used")
    full = pas["moe_routed"]  # a pass wide enough to touch every expert
    chunks = (rows + chunk - 1) // chunk
    share = min(chunk * used, total) / total
    # The last chunk may be narrower; be honest about it instead of assuming full chunks.
    tail = rows - (chunks - 1) * chunk
    tail_share = min(tail * used, total) / total
    per_chunk = full * share
    return per_chunk * (chunks - 1) + full * tail_share, chunks


def read_gguf_tensors(pattern):
    """{name: (bytes, type, dims)} from one or more GGUF shards (standard library only)."""
    tensors = {}

    def skip_value(f, kind):
        size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if kind == 8:  # string
            f.read(struct.unpack("<Q", f.read(8))[0])
        elif kind == 9:  # array
            element = struct.unpack("<I", f.read(4))[0]
            count = struct.unpack("<Q", f.read(8))[0]
            for _ in range(count):
                skip_value(f, element)
        else:
            f.read(size[kind])

    for path in sorted(glob.glob(os.path.expanduser(pattern))):
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"{path}: not a GGUF file")
            f.read(4)  # version
            n_tensors = struct.unpack("<Q", f.read(8))[0]
            n_kv = struct.unpack("<Q", f.read(8))[0]

            def read_string():
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", "replace")

            for _ in range(n_kv):
                read_string()
                skip_value(f, struct.unpack("<I", f.read(4))[0])
            for _ in range(n_tensors):
                name = read_string()
                ndims = struct.unpack("<I", f.read(4))[0]
                dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(ndims)]
                kind = struct.unpack("<I", f.read(4))[0]
                f.read(8)  # offset
                elements = 1
                for dim in dims:
                    elements *= dim
                block_bytes, block_elements = GGML_BLOCK.get(kind, (4, 1))
                size = elements // block_elements * block_bytes
                tensors[name] = (size, kind, dims)
    return tensors


def gguf_moe_bytes(tensors, used):
    """Routed-expert bytes per decode token from the GGUF table, for the cross-check."""
    total = 0
    for name, (size, _kind, dims) in tensors.items():
        if "exps" not in name or len(dims) < 3:
            continue
        total += size * used // dims[2]
    return total


def check_claims(table, counts, prefill=None):
    rows = {row["stage"]: row for row in table}
    verdicts = []
    for claim in CLAIMS:
        row = rows.get(claim["stage"]) if claim["stage"] else None
        stage = claim["measure"].replace("_without_router", "")
        value = None
        note = ""
        if claim["measure"] == "total_bytes":
            value = counts["token"].get("total", 0)
        elif row is not None and claim["measure"].startswith("bytes"):
            value = row["bytes"]
            if claim["measure"].endswith("without_router"):
                value -= counts["token"].get("router", 0)
        elif row is not None and claim["measure"].startswith("gb_s"):
            if row["gb_s"] is not None:
                value = row["gb_s"]
                if claim["measure"].endswith("without_router"):
                    router = counts["token"].get("router", 0)
                    value = (row["bytes"] - router) / (row["ms"] / 1e3) / 1e9
        elif row is not None and claim["measure"] == "ms":
            value = row["ms"]
        elif claim["stage"] == "prefill moe":
            if prefill is None:
                note = "no --moe-stage-log/--prefill-rows"
            else:
                value = prefill["gb_s"]
        expect = claim["expect"]
        if value is None:
            verdict = "unmeasured"
        else:
            if isinstance(expect, (tuple, list)):
                low, high = expect
                inside = low * (1 - claim["tolerance"]) <= value <= high * (1 + claim["tolerance"])
                verdict = "confirmed" if inside else "contradicted"
            else:
                delta = abs(value - expect) / expect
                verdict = "confirmed" if delta <= claim["tolerance"] else "contradicted"
        verdicts.append({**claim, "value": value, "verdict": verdict, "note": note})
    return verdicts


def format_table(rows, depth):
    out = [f"decode stage traffic at depth {depth} (engine counts x LING3_PROFILE)",
           f"{'stage':<16}{'MB/token':>11}{'ms/token':>10}{'GB/s':>9}"]
    for row in rows:
        ms = f"{row['ms']:.2f}" if row["ms"] is not None else "-"
        gb = f"{row['gb_s']:.1f}" if row["gb_s"] is not None else "-"
        out.append(f"{row['stage']:<16}{row['mb']:>11.1f}{ms:>10}{gb:>9}")
    return "\n".join(out)


def format_claims(verdicts, bandwidth):
    out = ["campaign-2 analysis, checked against this measurement:"]
    for verdict in verdicts:
        value = verdict["value"]
        if value is None:
            shown = "unmeasured" + (f" ({verdict['note']})" if verdict["note"] else "")
        elif verdict["measure"].endswith("bytes") or verdict["measure"] == "total_bytes":
            shown = f"{value / 1e9:.3f} GB"
        elif verdict["measure"].startswith("gb_s"):
            shown = f"{value:.1f} GB/s"
        else:
            shown = f"{value:.2f} ms"
        expect = verdict["expect"]
        if isinstance(expect, (tuple, list)):
            wanted = f"{expect[0]:.0f}-{expect[1]:.0f}"
        elif verdict["measure"].endswith("bytes") or verdict["measure"] == "total_bytes":
            wanted = f"{expect / 1e9:.3f} GB"
        elif verdict["measure"].startswith("gb_s"):
            wanted = f"{expect:.1f} GB/s"
        else:
            wanted = f"{expect:.2f} ms"
        out.append(f"  {verdict['verdict']:<13} {verdict['claim']}: claimed {wanted}, "
                   f"measured {shown}")
    out.append(f"  (bandwidth probe for this box: {bandwidth:.0f} GB/s)")
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--counts", required=True,
                        help="file with the `LING3_BYTES=1` active-bytes/cache-bytes lines")
    parser.add_argument("--profile-log", action="append", default=[],
                        help="log with an LING3_PROFILE line (repeatable; last line wins)")
    parser.add_argument("--moe-stage-log", help="log with LING3_MOE_TIMING chunk lines")
    parser.add_argument("--depth", type=int, default=0, help="decode depth for the MLA cache term")
    parser.add_argument("--prefill-rows", type=int, help="rows one prefill pass evaluated")
    parser.add_argument("--chunk", type=int, default=1024, help="prefill chunk width")
    parser.add_argument("--bandwidth", type=float, default=237.0,
                        help="measured read bandwidth of the box (tools/bandwidth_probe.hip)")
    parser.add_argument("--gguf", default=DEFAULT_GGUF,
                        help="GGUF shard glob for the routed-expert cross-check")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    counts = parse_counts(open(args.counts).read())
    profile = None
    for path in args.profile_log:
        profile = parse_profile(open(path).read()) or profile

    prefill = None
    if args.moe_stage_log and args.prefill_rows:
        pairs = parse_moe_stage(open(args.moe_stage_log).read())
        if pairs:
            measured_rows = sum(rows for rows, _ in pairs)
            ms = sum(ms for _, ms in pairs)
            byte_count, chunks = prefill_moe_bytes(counts, args.prefill_rows, args.chunk)
            prefill = {
                "rows": measured_rows,
                "chunks": chunks,
                "bytes": byte_count,
                "ms": ms,
                "gb_s": byte_count / (ms / 1e3) / 1e9,
            }

    table = join(counts, profile, args.depth)
    verdicts = check_claims(table, counts, prefill)

    cross = None
    try:
        tensors = read_gguf_tensors(args.gguf)
    except (OSError, ValueError):
        tensors = {}
    if tensors:
        used = counts["token"].get("n_expert_used", 0)
        gguf = gguf_moe_bytes(tensors, used)
        runner = counts["token"].get("moe_routed", 0)
        cross = {
            "gguf_moe_bytes": gguf,
            "runner_moe_bytes": runner,
            "delta": (runner - gguf) / gguf if gguf else None,
        }

    if args.json:
        print(json.dumps({
            "depth": args.depth,
            "table": table,
            "prefill_moe": prefill,
            "claims": verdicts,
            "cross_check": cross,
        }, indent=2))
        return 0

    print(format_table(table, args.depth))
    if prefill is not None:
        print(f"\nprefill routed experts: {prefill['rows']} rows in {prefill['chunks']} chunks, "
              f"{prefill['bytes'] / 1e9:.1f} GB over {prefill['ms']:.1f} ms = "
              f"{prefill['gb_s']:.1f} GB/s")
    print()
    print(format_claims(verdicts, args.bandwidth))
    if cross is not None:
        print(f"\nrouted-expert cross-check: runner {cross['runner_moe_bytes'] / 1e9:.3f} GB, "
              f"GGUF table {cross['gguf_moe_bytes'] / 1e9:.3f} GB, "
              f"delta {100 * cross['delta']:+.2f} %")
    return 0


if __name__ == "__main__":
    sys.exit(main())
