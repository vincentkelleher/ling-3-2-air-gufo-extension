#!/usr/bin/env python3
"""CPU-only checks for tools/bench_report.py.

The engine is replaced by a stub that prints the lines `tests/forward_test.cpp`
prints, so the parsing, the cold-prefill row check and the min/median report are
exercised without a GPU or a model. Run it with `python3 tools/bench_report_test.py`.
"""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bench_report

# Prints what the harness prints, with the row count, seconds and rate taken from the
# environment so a test can make runs differ. A counter file picks the value for the
# Nth invocation when a *_SEQUENCE is set.
STUB = textwrap.dedent('''\
    #!/usr/bin/env python3
    import os

    counter = os.environ.get("STUB_COUNTER")
    index = 0
    if counter:
        try:
            with open(counter) as handle:
                index = int(handle.read().strip() or 0)
        except FileNotFoundError:
            index = 0
        with open(counter, "w") as handle:
            handle.write(str(index + 1))

    def pick(name, default):
        sequence = os.environ.get(name + "_SEQUENCE", "")
        if sequence:
            values = sequence.split(",")
            return values[index] if index < len(values) else values[-1]
        return os.environ.get(name, default)

    rows = int(pick("STUB_ROWS", "2420"))
    prompt_tokens = int(pick("STUB_PROMPT_TOKENS", str(rows + 1)))
    seconds = float(pick("STUB_SECONDS", "82.0"))
    rate = float(pick("STUB_RATE", "%.2f" % (rows / seconds)))

    print("loaded 74.87 GiB of weights in 1.2 s (vocab 157184)")
    print("prompt: %d tokens" % prompt_tokens)
    if rows:
        print("prefill: %d tokens in %.3f s = %.2f tok/s" % (rows, seconds, rate))
    print("12.34 tok/s over 2 steps")
    print("text: Paris")
''')


class StubMixin(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.engine = os.path.join(self.directory.name, "stub_engine")
        with open(self.engine, "w") as handle:
            handle.write(STUB)
        os.chmod(self.engine, 0o755)

    def tearDown(self):
        self.directory.cleanup()

    def measure(self, **env):
        env.setdefault("STUB_COUNTER", os.path.join(self.directory.name, "counter"))
        os.environ.update(env)
        try:
            return bench_report.measure(self.engine, "model.gguf", "The capital", 2, 0,
                                        4096, 32)
        finally:
            for name in env:
                del os.environ[name]

    def report(self, *arguments, **env):
        command = [sys.executable, os.path.join(HERE, "bench_report.py"),
                   "--engine", self.engine, "--model", "model.gguf",
                   "--no-roofline", "--steps", "2"] + list(arguments)
        env.setdefault("STUB_COUNTER", os.path.join(self.directory.name, "counter"))
        os.environ.update(env)
        try:
            return subprocess.run(command, capture_output=True, text=True)
        finally:
            for name in env:
                del os.environ[name]


class MeasureTest(StubMixin):
    def test_reads_rows_seconds_and_prompt_tokens(self):
        run = self.measure()
        self.assertEqual(run["prompt_tokens"], 2421)
        self.assertEqual(run["prefill_rows"], 2420)
        self.assertAlmostEqual(run["prefill_seconds"], 82.0)
        self.assertAlmostEqual(run["prefill_tok_s"], 2420 / 82.0, places=4)
        self.assertEqual(run["decode_tok_s"], 12.34)
        self.assertEqual(run["text"], "Paris")

    def test_rejects_a_prefill_line_whose_rate_does_not_match(self):
        with self.assertRaises(SystemExit) as raised:
            self.measure(STUB_RATE="99.00")
        self.assertIn("does not add up", str(raised.exception))

    def test_rejects_rows_that_are_not_the_whole_prompt(self):
        # 1200 rows for 2421 prompt tokens: the engine continued from a cache.
        with self.assertRaises(SystemExit) as raised:
            bench_report.cold_prefill_rows(
                self.measure(STUB_ROWS="1200", STUB_PROMPT_TOKENS="2421"))
        self.assertIn("prefix cache was reused", str(raised.exception))

    def test_rejects_rows_other_than_the_pinned_fixture(self):
        run = self.measure(STUB_ROWS="2419")
        self.assertEqual(bench_report.cold_prefill_rows(run), 2419)
        with self.assertRaises(SystemExit) as raised:
            bench_report.cold_prefill_rows(run, expect_rows=2420)
        self.assertIn("--expect-prefill-rows", str(raised.exception))


class ReportTest(StubMixin):
    def test_reports_each_run_with_min_and_median(self):
        output = self.report("--depths", "0", "--runs", "3", "--chunked-prefill", "32",
                             STUB_SECONDS_SEQUENCE="84.0,82.0,80.0")
        self.assertEqual(output.returncode, 0, output.stderr)
        self.assertIn("prefill 2420 rows of 2421 prompt tokens "
                      "(chunked, 32-token chunks, cold)", output.stdout)
        self.assertIn("run 1: 2420 rows in 84.000 s = 28.81 tok/s", output.stdout)
        self.assertIn("run 2: 2420 rows in 82.000 s = 29.51 tok/s", output.stdout)
        self.assertIn("run 3: 2420 rows in 80.000 s = 30.25 tok/s", output.stdout)
        self.assertIn("prefill min 28.81 / median 29.51 / max 30.25 tok/s", output.stdout)
        self.assertIn("decode min 12.34 / median 12.34 / max 12.34 tok/s over 3 runs",
                      output.stdout)

    def test_rejects_a_run_that_reused_a_cached_prefix(self):
        output = self.report("--depths", "0", "--runs", "3",
                             STUB_ROWS_SEQUENCE="2420,1200,2420",
                             STUB_PROMPT_TOKENS="2421")
        self.assertEqual(output.returncode, 1)
        self.assertIn("rejected", output.stderr)
        self.assertIn("prefix cache was reused", output.stderr)

    def test_rejects_rows_that_change_between_runs(self):
        # Each run is cold for its own prompt, but the prompt changed mid-measurement:
        # 2420 rows then 2419 rows.
        output = self.report("--depths", "0", "--runs", "2",
                             STUB_ROWS_SEQUENCE="2420,2419",
                             STUB_PROMPT_TOKENS_SEQUENCE="2421,2420")
        self.assertEqual(output.returncode, 1)
        self.assertIn("prefill rows differ between runs", output.stderr)

    def test_pinned_row_count_is_accepted(self):
        output = self.report("--depths", "0", "--runs", "2",
                             "--expect-prefill-rows", "2420")
        self.assertEqual(output.returncode, 0, output.stderr)
        self.assertIn("prefill 2420 rows", output.stdout)


if __name__ == "__main__":
    unittest.main()
