#!/usr/bin/env python3
"""Interleaved A/B of two forward_test binaries: decode at three depths and pp2048 prefill.

Alternates the two arms at every repetition so clock drift cannot be read as a difference,
and reports the median of each arm plus the paired delta (per-repetition sign, so a win that
depends on one lucky run is visible).
"""
import argparse
import os
import re
import statistics
import subprocess
import sys

MODEL = ("/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/"
         "Ling-3.2-air-Q4_K_M-00001-of-00003.gguf")
DECODE_RE = re.compile(r"([0-9.]+) tok/s over [0-9]+ steps")
PREFILL_RE = re.compile(r"prefill: (\d+) tokens in ([0-9.]+) s = ([0-9.]+) tok/s")


def run(binary, steps, depth, prefill=False, prompt_file=None, extra=None,
        context="4096"):
    env = dict(os.environ)
    env.pop("LING3_PROMPT_FILE", None)
    env["LING3_GGUF"] = MODEL
    env["LING3_DEPTH"] = str(depth)
    env["LING3_CONTEXT"] = str(context)
    if extra:
        env.update(extra)
    if prefill:
        env["LING3_PREFILL_CHUNK"] = "1"
        env["LING3_CHUNK_SIZE"] = "1024"
        env["LING3_PROMPT_FILE"] = prompt_file
    out = subprocess.run([binary, MODEL, str(steps)], env=env, capture_output=True,
                         text=True, timeout=3600)
    text = out.stdout + out.stderr
    if prefill:
        match = PREFILL_RE.search(text)
        if not match:
            raise SystemExit(f"no prefill line from {binary}\n{text[-2000:]}")
        return float(match.group(3)), int(match.group(1))
    rates = DECODE_RE.findall(text)
    if not rates:
        raise SystemExit(f"no decode line from {binary}\n{text[-2000:]}")
    return float(rates[-1]), 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True, help="baseline binary")
    parser.add_argument("--b", required=True, help="candidate binary")
    parser.add_argument("--label", default="ab")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--depths", type=int, nargs="+", default=[0, 512, 2048])
    parser.add_argument("--prefill", action="store_true")
    parser.add_argument("--prompt-file", default="/work/pp2048.txt")
    parser.add_argument("--expect-rows", type=int, default=3381)
    parser.add_argument("--context", default="4096",
                        help="LING3_CONTEXT for every arm; must exceed the deepest depth "
                             "(the harness fills a depth one decode step per token, so a "
                             "depth above the context faults in the MLA append)")
    parser.add_argument("--env-a", action="append", default=[], metavar="K=V",
                        help="env for arm A (default: arm B's env minus the knob)")
    parser.add_argument("--env-b", action="append", default=[], metavar="K=V",
                        help="env for arm B")
    args = parser.parse_args()

    def parse(pairs):
        out = {}
        for pair in pairs:
            key, _, value = pair.partition("=")
            out[key] = value
        return out

    env_a = parse(args.env_a)
    env_b = parse(args.env_b)
    print(f"=== interleaved A/B {args.label}: A=baseline B=candidate, {args.reps} reps")
    print(f"    A env {env_a or '-'}   B env {env_b or '-'}\n")
    for depth in args.depths:
        a, b = [], []
        for _ in range(args.reps):
            a.append(run(args.a, 16, depth, extra=env_a, context=args.context)[0])
            b.append(run(args.b, 16, depth, extra=env_b, context=args.context)[0])
        ma, mb = statistics.median(a), statistics.median(b)
        wins = sum(1 for x, y in zip(a, b) if y > x)
        print(f"decode depth {depth:>5}: A {ma:7.2f}  B {mb:7.2f}  "
              f"delta {100.0 * (mb - ma) / ma:+6.2f}%   B wins {wins}/{args.reps}")
        print(f"    A runs: {' '.join(f'{v:.2f}' for v in a)}")
        print(f"    B runs: {' '.join(f'{v:.2f}' for v in b)}")

    if args.prefill:
        a, b = [], []
        for rep in range(args.reps):
            # Alternate which arm runs first: the arm that runs second inherits a warm cache
            # and a settled clock, which is worth ~0.1 % on this box.
            if rep % 2 == 1:
                rbf, rows_b = run(args.b, 1, 0, prefill=True,
                                  prompt_file=args.prompt_file, extra=env_b,
                                  context=args.context)
                raf, rows_a = run(args.a, 1, 0, prefill=True,
                                  prompt_file=args.prompt_file, extra=env_a,
                                  context=args.context)
                a.append(raf)
                b.append(rbf)
                rows_a = rows_a
                continue
            ra, rows_a = run(args.a, 1, 0, prefill=True, prompt_file=args.prompt_file,
                             extra=env_a, context=args.context)
            rb, rows_b = run(args.b, 1, 0, prefill=True, prompt_file=args.prompt_file,
                             extra=env_b, context=args.context)
            a.append(ra)
            b.append(rb)
        if rows_a != args.expect_rows or rows_b != args.expect_rows:
            raise SystemExit(f"rows differ from the pinned fixture: {rows_a} / {rows_b} "
                             f"vs {args.expect_rows}")
        ma, mb = statistics.median(a), statistics.median(b)
        wins = sum(1 for x, y in zip(a, b) if y > x)
        print(f"prefill {rows_a} rows : A {ma:7.2f}  B {mb:7.2f}  "
              f"delta {100.0 * (mb - ma) / ma:+6.2f}%   B wins {wins}/{args.reps}")
        print(f"    A runs: {' '.join(f'{v:.2f}' for v in a)}")
        print(f"    B runs: {' '.join(f'{v:.2f}' for v in b)}")


if __name__ == "__main__":
    main()
