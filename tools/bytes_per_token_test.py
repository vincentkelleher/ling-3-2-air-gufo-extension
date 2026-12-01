#!/usr/bin/env python3
"""CPU-only checks for tools/bytes_per_token.py.

The engine is replaced by the exact lines `LING3_BYTES=1` / `LING3_PROFILE=1` / `LING3_MOE_TIMING=1`
print (copied from a real run, byte values shortened), so the parsers, the stage join, the claim
verdicts and the prefill expert-share model are exercised without a GPU or a model.
Run it with `python3 tools/bytes_per_token_test.py`.
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bytes_per_token as bpt

COUNTS = """\
config: 42 trunk blocks (35 KDA, 7 MLA) + MTP
tensors: 464, 33.9 GiB
active-bytes scope=token rows=1 n_expert=512 n_expert_used=8 kda_proj=1169817600 kda_conv=6881280 \
kda_gate=791925120 kda_out=389957120 dense_ffn=100270080 router=209797120 norms=860160 nextn=0 \
moe_routed=1166254080 shared_expert=250675200 mla_proj=208244736 mla_absorb=117440512 \
head=427550720 embd=2720 mtp=74929152 total=4914605600
active-bytes scope=pass rows=2420 n_expert=512 n_expert_used=8 kda_proj=1169817600 kda_conv=6881280 \
kda_gate=791925120 kda_out=389957120 dense_ffn=100270080 router=209797120 norms=860160 nextn=0 \
moe_routed=74640261120 shared_expert=250675200 mla_proj=208244736 mla_absorb=117440512 \
head=427550720 embd=6582400 mtp=1747080192 total=80067343360
cache-bytes depth=0 kda_delta_state=73400320 kda_conv_state=5160960 mla_cache_per_position=18432 \
mla_cache=0 delta_rule=440401920
cache-bytes depth=2048 kda_delta_state=73400320 kda_conv_state=5160960 mla_cache_per_position=18432 \
mla_cache=37748736 delta_rule=440401920
cache-bytes depth=8192 kda_delta_state=73400320 kda_conv_state=5160960 mla_cache_per_position=18432 \
mla_cache=150994944 delta_rule=440401920
"""

PROFILE = """\
step-timing: 16 tokens, host 36.10 ms/token, gpu span 34.00 ms/token, host tail 2.10 ms/token
profile: 8 tokens, attention 18.40 (kda proj 5.60, conv/gate 5.44, delta 2.28, norm/out 2.45), \
ffn/moe 14.77, other 0.48, total 33.65 ms/token
profile: 16 tokens, attention 18.49 (kda proj 5.60, conv/gate 5.44, delta 2.28, norm/out 2.45), \
ffn/moe 14.77, other 0.48, total 33.74 ms/token
"""

MOE = """\
[moe] rows 1024 moe_ms 377.900
[moe] rows 1024 moe_ms 354.800
[moe] rows 1024 moe_ms 352.100
[moe] rows 309 moe_ms 153.400
prefill: 3381 rows in 3.75 s, 901.2 tok/s
"""


class ParseCounts(unittest.TestCase):
    def test_token_and_pass(self):
        counts = bpt.parse_counts(COUNTS)
        self.assertEqual(counts["token"]["total"], 4914605600)
        self.assertEqual(counts["token"]["n_expert_used"], 8)
        self.assertEqual(counts["pass"]["rows"], 2420)
        self.assertEqual(counts["pass"]["moe_routed"], 74640261120)

    def test_missing_line_is_an_error(self):
        with self.assertRaises(ValueError):
            bpt.parse_counts("nothing here\n")

    def test_cache_depths(self):
        counts = bpt.parse_counts(COUNTS)
        self.assertEqual(counts["depth"][2048]["mla_cache"], 37748736)
        self.assertIn("delta_rule", counts["depth"][8192])


class ParseProfile(unittest.TestCase):
    def test_last_line_wins_and_mla_is_derived(self):
        profile = bpt.parse_profile(PROFILE)
        self.assertEqual(profile["total"], 33.74)
        # The attention window is the whole KDA 0->1 span; the MLA part is the remainder.
        self.assertAlmostEqual(profile["mla"], 18.49 - (5.60 + 5.44 + 2.28 + 2.45), places=6)

    def test_absent_profile_is_none(self):
        self.assertIsNone(bpt.parse_profile("no profile here\n"))


class ParseMoeStage(unittest.TestCase):
    def test_chunk_lines(self):
        pairs = bpt.parse_moe_stage(MOE)
        self.assertEqual(pairs, [(1024, 377.9), (1024, 354.8), (1024, 352.1), (309, 153.4)])


class StageBytes(unittest.TestCase):
    def setUp(self):
        self.counts = bpt.parse_counts(COUNTS)

    def test_families_and_cache(self):
        stage = dict(bpt.stage_bytes(self.counts, 2048))
        # ffn/moe is the four families the layer's FFN window reads.
        self.assertEqual(stage["ffn/moe"],
                         1166254080 + 250675200 + 100270080 + 209797120)
        # The delta stage's traffic is the state walked kDeltaRulePasses times.
        self.assertEqual(stage["delta"], 440401920)
        # MLA attention includes this depth's cache.
        self.assertEqual(stage["mla attention"],
                         208244736 + 117440512 + 37748736)
        # The head is not in any profile window, so it is not in `other`.
        self.assertEqual(stage["other"], 860160 + 2720)

    def test_cache_grows_with_depth(self):
        shallow = dict(bpt.stage_bytes(self.counts, 0))["mla attention"]
        deep = dict(bpt.stage_bytes(self.counts, 8192))["mla attention"]
        self.assertEqual(deep - shallow, 150994944)

    def test_missing_depth_is_an_error(self):
        with self.assertRaises(KeyError):
            bpt.stage_bytes(self.counts, 4096)


class Join(unittest.TestCase):
    def setUp(self):
        self.counts = bpt.parse_counts(COUNTS)
        self.profile = bpt.parse_profile(PROFILE)

    def test_gb_s_matches_bytes_over_ms(self):
        rows = {row["stage"]: row for row in bpt.join(self.counts, self.profile, 2048)}
        moe = rows["ffn/moe"]
        self.assertAlmostEqual(moe["gb_s"], moe["bytes"] / (14.77 / 1e3) / 1e9, places=6)

    def test_no_profile_means_no_bandwidth(self):
        rows = {row["stage"]: row for row in bpt.join(self.counts, None, 2048)}
        self.assertIsNone(rows["ffn/moe"]["gb_s"])
        self.assertEqual(rows["layer total"]["bytes"], 4914605600 - 427550720 - 74929152)


class Claims(unittest.TestCase):
    def setUp(self):
        self.counts = bpt.parse_counts(COUNTS)
        self.profile = bpt.parse_profile(PROFILE)
        self.table = bpt.join(self.counts, self.profile, 2048)

    def verdict(self, verdicts, name):
        return next(item for item in verdicts if item["id"] == name)

    def test_103_gb_s_claim(self):
        # 1.517 GB over 14.77 ms is 102.7 GB/s once the router's 210 MB is excluded.
        verdicts = bpt.check_claims(self.table, self.counts)
        self.assertEqual(self.verdict(verdicts, "moe-bw")["verdict"], "confirmed")
        # The 1.52 GB claim is the same subset.
        self.assertEqual(self.verdict(verdicts, "moe-bytes")["verdict"], "confirmed")

    def test_token_total_is_contradicted_when_it_moves(self):
        counts = bpt.parse_counts(COUNTS)
        counts["token"]["total"] = int(5.5e9)
        verdicts = bpt.check_claims(bpt.join(counts, self.profile, 2048), counts)
        # 5.5 GB against the analysis' 4.753 GB is outside 2 %.
        self.assertEqual(self.verdict(verdicts, "token-bytes")["verdict"], "contradicted")

    def test_prefill_claim_is_unmeasured_without_a_stage_log(self):
        verdicts = bpt.check_claims(self.table, self.counts, None)
        self.assertEqual(self.verdict(verdicts, "prefill-moe-bw")["verdict"], "unmeasured")


class PrefillShare(unittest.TestCase):
    def setUp(self):
        self.counts = bpt.parse_counts(COUNTS)

    def test_full_table_per_wide_chunk(self):
        # A 1024-row chunk selects 8192 (row, expert) slots, so it touches all 512 experts: the same
        # 74.6 GB per layer-sum as the 2420-row pass line.
        byte_count, chunks = bpt.prefill_moe_bytes(self.counts, 3381, 1024)
        self.assertEqual(chunks, 4)
        self.assertAlmostEqual(byte_count / 1e9, 4 * 74640261120 / 1e9, places=6)

    def test_narrow_chunks_read_less_of_the_table(self):
        byte_count, chunks = bpt.prefill_moe_bytes(self.counts, 32, 32)
        self.assertEqual(chunks, 1)
        # 32 rows x 8 experts = 256 of 512 experts.
        self.assertAlmostEqual(byte_count / 74640261120, 0.5, places=6)


class GgufCrossCheck(unittest.TestCase):
    def test_expert_share(self):
        tensors = {
            "blk.3.ffn_gate_exps.weight": (512 * 1000, 12, [2560, 256, 512]),
            "blk.3.ffn_up_exps.weight": (512 * 1000, 12, [2560, 256, 512]),
            "blk.3.ffn_down_exps.weight": (512 * 1000, 12, [2560, 256, 512]),
            "blk.3.ffn_gate_inp.weight": (999, 0, [2560, 512]),
        }
        # 8 of 512 experts of three tables.
        self.assertEqual(bpt.gguf_moe_bytes(tensors, 8), 3 * 512 * 1000 * 8 // 512)


class Format(unittest.TestCase):
    def test_table_and_claims_render(self):
        counts = bpt.parse_counts(COUNTS)
        profile = bpt.parse_profile(PROFILE)
        table = bpt.join(counts, profile, 2048)
        text = bpt.format_table(table, 2048)
        self.assertIn("ffn/moe", text)
        self.assertIn("116.9", text)  # 1.727 GB over 14.77 ms
        self.assertIn("head (unprofiled)", text)
        claims = bpt.format_claims(bpt.check_claims(table, counts), 237.0)
        self.assertIn("confirmed", claims)


if __name__ == "__main__":
    unittest.main(verbosity=2)
