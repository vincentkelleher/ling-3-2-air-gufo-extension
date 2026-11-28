#!/usr/bin/env python3
"""Run the engine and report measured speed as a percentage of the roofline.

Wraps `tests/forward_test.cpp` (built by the extension) at several depths and
feeds the numbers through the same model as `tools/roofline.py`, so the table in
the README is reproducible with one command.

    tools/bench_report.py --engine build/ling3_air_forward_test \
                          --model /models/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf \
                          --depths 0 512 2048 --steps 16 --runs 3

`--engine` is whatever the harness calls to run one measurement: the binary
itself, or a wrapper script when the engine runs inside a container. In this
setup the wrapper is `~/ling32-work/engine_wrap.sh`, and `--model` uses the
container path while `--roofline-model` uses the host path (the roofline model is
computed on the host from the GGUF).

Prefill is reported from the rows the engine says it evaluated, not from the
token count of the prompt: `--prompt-file` feeds the fixture through
`LING3_PROMPT_FILE` (the pp2048 fixture is 2 421 prompt tokens and therefore
2 420 prefill rows), and every run is checked to have evaluated exactly
`prompt tokens - 1` rows. A run that reports fewer rows reused a cached prefix
(the serving path can resume a restored continuation), so it is rejected instead
of being divided by work the engine skipped. `--expect-prefill-rows` pins the
fixture's row count as well. The reported prefill rate is `rows / seconds` from
the engine's own line, and the prefill roofline is evaluated at those rows, so a
fixture whose framing shifts cannot silently change the percentage.

The bandwidth default is the measured read bandwidth of this box; pass
`--bandwidth` to use another. `tools/roofline.py` parses the GGUF tensor table
itself (standard library only); `--no-roofline` measures without it.
"""

import argparse
import os
import re
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_BANDWIDTH = 237.0  # GB/s, tools/bandwidth_probe.hip, medians of 3

# The engine prints "prefill: N tokens in T s = X tok/s" before "X tok/s over M
# steps". Matching the first "tok/s" in the output reported the prefill rate as
# the decode rate, so each rate is matched on its own line.
DECODE_RE = re.compile(r"([0-9.]+) tok/s over [0-9]+ steps")
PREFILL_RE = re.compile(r"prefill: (\d+) tokens in ([0-9.]+) s = ([0-9.]+) tok/s")
PROMPT_RE = re.compile(r"prompt: (\d+) tokens")


def measure(engine, model, prompt, steps, depth, context, chunked_prefill,
            prompt_file=None):
    """One engine invocation: its decode rate and the prefill rows/time it reported."""
    env = dict(os.environ, LING3_DEPTH=str(depth), LING3_CONTEXT=str(context))
    # An inherited prompt file would override the prompt this call names.
    env.pop("LING3_PROMPT_FILE", None)
    if chunked_prefill:
        env["LING3_PREFILL_CHUNK"] = "1"
        env["LING3_CHUNK_SIZE"] = str(chunked_prefill)
    if prompt_file is not None:
        env["LING3_PROMPT_FILE"] = os.path.abspath(prompt_file)
        command = [engine, model, str(steps)]
    else:
        command = [engine, model, str(steps), prompt]
    output = subprocess.run(command, env=env, capture_output=True, text=True)
    if output.returncode != 0:
        raise SystemExit(f"{' '.join(command)} failed:\n{output.stderr[-800:]}")
    match = DECODE_RE.search(output.stdout)
    if match is None:
        raise SystemExit(f"no decode rate in the engine output:\n{output.stdout[-400:]}")
    run = {"decode_tok_s": float(match.group(1)), "prompt_tokens": 0,
           "prefill_rows": 0, "prefill_seconds": 0.0, "prefill_tok_s": 0.0,
           "text": ""}
    prompt_match = PROMPT_RE.search(output.stdout)
    if prompt_match is not None:
        run["prompt_tokens"] = int(prompt_match.group(1))
    prefill_match = PREFILL_RE.search(output.stdout)
    if prefill_match is not None:
        rows = int(prefill_match.group(1))
        seconds = float(prefill_match.group(2))
        printed = float(prefill_match.group(3))
        # Trust the row and second columns, but only after they reproduce the
        # rate the engine printed: a mislabelled line must not become a row.
        if seconds <= 0.0 or abs(rows / seconds - printed) > 0.01 * max(printed, 1.0):
            raise SystemExit(f"the prefill line does not add up, so its row and time "
                             f"columns cannot be trusted:\n{prefill_match.group(0)}")
        run["prefill_rows"] = rows
        run["prefill_seconds"] = seconds
        run["prefill_tok_s"] = rows / seconds
    for line in output.stdout.splitlines():
        if line.startswith("text:"):
            run["text"] = line[len("text:"):].strip()
    return run


def cold_prefill_rows(run, expect_rows=None):
    """The rows this run evaluated, rejecting one that reused a cached prefix.

    A cold prefill evaluates every prompt row: the harness feeds `prompt tokens - 1`
    rows through the prefill path and keeps the last one for the first decode step.
    Fewer rows means the engine continued from a KV cache it did not build in this
    invocation (the serving path resumes restored continuations that way), and the
    rate would then be divided by work the engine skipped. Returns 0 when the run
    measured no prefill.
    """
    rows = run["prefill_rows"]
    if rows == 0:
        return 0
    if rows != run["prompt_tokens"] - 1:
        raise SystemExit(
            f"rejected: {rows} prefill rows for a {run['prompt_tokens']}-token prompt. "
            f"A cold prefill evaluates {run['prompt_tokens'] - 1} rows; a smaller count "
            f"means the prefix cache was reused, so the rate is not a prefill rate.")
    if expect_rows is not None and rows != expect_rows:
        raise SystemExit(f"rejected: {rows} prefill rows, expected {expect_rows} "
                         f"(--expect-prefill-rows)")
    return rows


def roofline(model, bandwidth, depth, prefill_tokens):
    """Decode and prefill rooflines from the GGUF tensor table (tools/roofline.py).

    The prefill roofline is the whole weight set read once, spread over the batch:
    bytes/bandwidth gives steps/s, times the token count.
    """
    import json
    import subprocess as sp

    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, "roofline.py")
    output = sp.run([sys.executable, script, "--gguf", model, "--bandwidth",
                     str(bandwidth), "--depth", str(depth),
                     "--prefill-tokens", str(prefill_tokens), "--json"],
                    capture_output=True, text=True)
    if output.returncode != 0:
        raise SystemExit(f"roofline.py failed:\n{output.stderr[-800:]}")
    return json.loads(output.stdout)


def report_prefill(runs, rows, chunked_prefill, prefill_roofline):
    """Per-run rows and seconds, then min/median, and the share of the roofline."""
    mode = (f"chunked, {chunked_prefill}-token chunks" if chunked_prefill
            else "token by token")
    print(f"       prefill {rows} rows of {runs[0]['prompt_tokens']} prompt tokens "
          f"({mode}, cold)")
    for index, run in enumerate(runs):
        print(f"         run {index + 1}: {run['prefill_rows']} rows in "
              f"{run['prefill_seconds']:.3f} s = {run['prefill_tok_s']:.2f} tok/s")
    rates = [run["prefill_tok_s"] for run in runs]
    summary = (f"       prefill min {min(rates):.2f} / median "
               f"{statistics.median(rates):.2f} / max {max(rates):.2f} tok/s")
    if prefill_roofline:
        summary += (f" = {100.0 * statistics.median(rates) / prefill_roofline:.2f}% "
                    f"of the {prefill_roofline:,.0f} tok/s prefill roofline at "
                    f"{rows} rows")
    print(summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True,
                        help="path to ling3_air_forward_test")
    parser.add_argument("--model", required=True,
                        help="first shard of the Q4_K_M GGUF")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--prompt-file", default=None,
                        help="read the prompt from this file (LING3_PROMPT_FILE), so a "
                             "fixture with chat markers survives without shell quoting")
    parser.add_argument("--depths", type=int, nargs="+", default=[0, 512, 2048])
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--roofline-model", default=None,
                        help="host path to the GGUF for the roofline model "
                             "(defaults to --model, which may be a container path)")
    parser.add_argument("--bandwidth", type=float, default=DEFAULT_BANDWIDTH)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--prefill-tokens", type=int, default=2048,
                        help="token count for the prefill roofline when no prefill is "
                             "measured; a measured prefill uses its own row count")
    parser.add_argument("--chunked-prefill", type=int, default=0,
                        help="ingest the prompt through PrefillChunk with this "
                             "chunk size (0 keeps the sequential path)")
    parser.add_argument("--expect-prefill-rows", type=int, default=None,
                        help="reject a run that evaluated a different number of prefill "
                             "rows (pins the fixture, e.g. 2420 for pp2048)")
    parser.add_argument("--no-roofline", action="store_true",
                        help="measure only; do not parse the GGUF for a roofline")
    args = parser.parse_args()
    if args.prompt_file is not None and not os.path.exists(args.prompt_file):
        raise SystemExit(f"missing prompt file {args.prompt_file}")

    print(f"bandwidth {args.bandwidth:.1f} GB/s (measured), "
          f"{args.runs} runs x {args.steps} steps, medians")
    print(f"{'depth':>6} {'tok/s':>8} {'roofline':>9} {'% of roof':>10}  text")
    prefill_seen = False
    for depth in args.depths:
        runs = []
        for _ in range(args.runs):
            run = measure(args.engine, args.model, args.prompt, args.steps, depth,
                          args.context, args.chunked_prefill, args.prompt_file)
            rows = cold_prefill_rows(run, args.expect_prefill_rows)
            if runs and rows != runs[0]["prefill_rows"]:
                raise SystemExit(
                    f"rejected: prefill rows differ between runs "
                    f"({runs[0]['prefill_rows']} then {rows}); the prompt or the "
                    f"prefill path changed mid-measurement")
            runs.append(run)
        rates = [run["decode_tok_s"] for run in runs]
        median = statistics.median(rates)
        text = runs[-1]["text"]
        rows = runs[0]["prefill_rows"]
        model_roofline = None
        if not args.no_roofline:
            model_roofline = roofline(args.roofline_model or args.model,
                                      args.bandwidth, depth,
                                      rows or args.prefill_tokens)
        if model_roofline is None:
            decode_roofline = "n/a"
            share = "-"
        else:
            decode_roofline = f"{model_roofline['roofline_tok_s']:.1f}"
            share = f"{100.0 * median / model_roofline['roofline_tok_s']:.1f}%"
        print(f"{depth:>6} {median:>8.2f} {decode_roofline:>9} {share:>10}  {text[:40]}")
        print(f"       decode min {min(rates):.2f} / median {median:.2f} / "
              f"max {max(rates):.2f} tok/s over {args.runs} runs")
        if rows:
            prefill_seen = True
            report_prefill(runs, rows, args.chunked_prefill,
                           model_roofline["prefill_roofline_tok_s"]
                           if model_roofline else None)
    if not prefill_seen:
        print("prefill not measured: pass a prompt (or --prompt-file) that has more "
              "than one token")
    # tg128: the decode figure the contract names, measured separately from the
    # short-context rows above.
    tg_rates = []
    tg_rows = 0
    for _ in range(args.runs):
        run = measure(args.engine, args.model, args.prompt, 128, 0, args.context,
                      args.chunked_prefill, args.prompt_file)
        rows = cold_prefill_rows(run, args.expect_prefill_rows)
        if rows and tg_rows and rows != tg_rows:
            raise SystemExit("rejected: prefill rows differ between tg128 runs")
        tg_rows = rows or tg_rows
        tg_rates.append(run["decode_tok_s"])
    tg = statistics.median(tg_rates)
    if args.no_roofline:
        print(f"tg128  {tg:>8.2f} {'n/a':>9} {'-':>10}  128 generated tokens, depth 0")
    else:
        tg_roofline = roofline(args.roofline_model or args.model, args.bandwidth, 0,
                               args.prefill_tokens)["roofline_tok_s"]
        print(f"tg128  {tg:>8.2f} {tg_roofline:>9.1f} "
              f"{100.0 * tg / tg_roofline:>9.1f}%  128 generated tokens, depth 0")
    # Batch: the runner serialises requests (one engine, one token at a time), so a
    # batched measurement would report a queueing time rather than a batch rate.
    print("batch  not reported: this runner serialises requests, so a batch size above "
          "one measures queueing, not throughput")
    print("reference on the same box: llama.cpp CPU decode 12.52 tok/s, "
          "prompt eval 24.20 tok/s")


if __name__ == "__main__":
    main()
