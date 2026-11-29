#!/usr/bin/env python3
"""Mean next-token NLL of a fixed text through the chunked prefill path.

Why this exists: the golden set compares 24 greedy tokens per case, which is the
right gate for an ordering change but too coarse for a tolerance change such as
casting MLA inputs to fp16. This tool measures the drift directly: it tokenises a
text once with the engine's own tokenizer, then for each chosen position runs one
chunked prefill of the prefix (`LING3_CHUNK_TOKEN_IDS`) and reads the last row's
logits (`LING3_FINAL_LOGITS_F32`), so the position is scored by the batched
kernels (M > 1) under whatever knob setting is being compared. The ids come from
the engine, not from a second tokenizer, so both settings score the same tokens.

    tools/ppl_check.py --engine <ling3_air_forward_test> \
        --model /models/.../Ling-3.2-air-Q4_K_M-00001-of-00003.gguf \
        --text notes/design.md --positions 24 --start 64 \
        --knob LING3_MLA_F16=0 --knob LING3_MLA_F16=1

`--knob` is repeatable; each value produces one column. Positions are spread
evenly over `[start, tokens)` and each prefix is capped at the engine's chunk
width (1024 rows). Standard library only.
"""

import argparse
import array
import math
import os
import re
import subprocess
import sys
import tempfile

VOCAB = None


def engine_ids(engine, model, text, timeout):
    env = dict(os.environ)
    env.pop("LING3_CHUNK_TOKEN_IDS", None)
    env.pop("LING3_FINAL_LOGITS_F32", None)
    env["LING3_PROMPT_FILE"] = text
    env["LING3_PRINT_PROMPT_IDS"] = "1"
    out = subprocess.run([engine, model, "0"], env=env, capture_output=True,
                         text=True, timeout=timeout)
    for line in out.stdout.splitlines():
        if line.startswith("prompt ids:"):
            return [int(v) for v in line.split(":", 1)[1].split()]
    sys.stderr.write(out.stdout[-2000:] + out.stderr[-2000:])
    raise SystemExit("no 'prompt ids:' line from the engine")


def prefix_nll(engine, model, ids, position, extra_env, timeout):
    with tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as handle:
        path = handle.name
    try:
        env = dict(os.environ)
        env.update(extra_env)
        env["LING3_CHUNK_TOKEN_IDS"] = ",".join(str(i) for i in ids[:position])
        env["LING3_FINAL_LOGITS_F32"] = path
        out = subprocess.run([engine, model, "0"], env=env, capture_output=True,
                             text=True, timeout=timeout)
        if out.returncode != 0:
            sys.stderr.write(out.stdout[-1000:] + out.stderr[-1000:])
            raise SystemExit(f"engine failed at position {position}")
        logits = array.array("f")
        with open(path, "rb") as handle:
            logits.fromfile(handle, os.path.getsize(path) // 4)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    peak = max(logits)
    total = math.fsum(math.exp(v - peak) for v in logits)
    log_z = peak + math.log(total)
    return log_z - logits[ids[position]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--positions", type=int, default=24)
    parser.add_argument("--start", type=int, default=64)
    parser.add_argument("--knob", action="append", default=[],
                        help="NAME=VALUE, repeatable; one column per value")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--dump", action="store_true",
                        help="also print one line per position and setting")
    args = parser.parse_args()

    ids = engine_ids(args.engine, args.model, args.text, args.timeout)
    first = min(args.start, len(ids) - 2)
    last = len(ids) - 1
    if last <= first:
        raise SystemExit(f"{args.text}: only {len(ids)} tokens, nothing to score")
    step = max(1, (last - first) // max(1, args.positions))
    positions = list(range(first, last, step))[:args.positions]
    print(f"{args.text}: {len(ids)} tokens, {len(positions)} positions "
          f"{positions[0]}..{positions[-1]}")

    baseline = None
    for spec in args.knob or ["NOOP=1"]:
        name, _, value = spec.partition("=")
        values = [float("nan")] * len(positions)
        for index, position in enumerate(positions):
            values[index] = prefix_nll(args.engine, args.model, ids, position,
                                       {name: value}, args.timeout)
        mean = math.fsum(values) / len(values)
        label = "baseline" if baseline is None else spec
        if args.dump:
            for position, value in zip(positions, values):
                print(f"POS {position} {value:.6f} {label}")
        if baseline is None:
            baseline = mean
            print(f"  {label:>24}  mean NLL {mean:8.5f}")
        else:
            print(f"  {label:>24}  mean NLL {mean:8.5f}  delta {mean - baseline:+8.5f}")


if __name__ == "__main__":
    main()
