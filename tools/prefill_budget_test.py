#!/usr/bin/env python3
"""CPU-only checks for tools/prefill_budget.py and the roofline model it reads.

The tensor table of a two-block stand-in model is enough to pin the two places the
budget can lie: which stage the dense FFN is charged to, and how the routed experts,
the LM head and the embedding are scaled from one pass to one token. Run it with
`python3 tools/prefill_budget_test.py`.
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import prefill_budget
import roofline

SHAPE = {"n_layer": 3, "n_trunk": 2, "n_embd": 4, "n_expert": 8, "top_k": 2,
         "kv_lora": 2, "n_rot": 1, "n_dense": 1, "is_kda": [True, False, False]}

KDA_TENSORS = ("attn_norm.weight", "ffn_norm.weight", "attn_q.weight", "attn_k.weight",
               "attn_v.weight", "ssm_f_a.weight", "ssm_g_a.weight", "attn_output.weight",
               "ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight",
               "ssm_beta.weight", "ssm_a", "ssm_dt.bias", "ssm_norm.weight")
MLA_TENSORS = ("attn_norm.weight", "ffn_norm.weight", "attn_q.weight",
               "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight", "attn_k_b.weight",
               "attn_v_b.weight", "attn_gate.weight", "attn_output.weight")


def synthetic_tensors():
    """{name: (bytes, elements, type)} for one KDA-dense and one MLA-MoE block."""
    def dense(elements):
        return (elements * 4, elements, "0")

    tensors = {}
    for name in KDA_TENSORS:
        tensors["blk.0." + name] = dense(4)
    for name in ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"):
        tensors["blk.0." + name] = dense(6)
    for name in MLA_TENSORS:
        tensors["blk.1." + name] = dense(4)
    for name in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"):
        tensors["blk.1." + name] = (8 * 12, 8 * 12, "8")  # 8 experts x 12 weights
    for name in ("ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"):
        tensors["blk.1." + name] = dense(4)
    for name in ("ffn_gate_inp.weight", "exp_probs_b.bias"):
        tensors["blk.1." + name] = dense(8)
    tensors["output.weight"] = dense(4)
    tensors["output_norm.weight"] = dense(4)
    return tensors


class StageTotalsTest(unittest.TestCase):
    def test_dense_ffn_sits_in_experts_unless_split_out(self):
        tensors = synthetic_tensors()
        merged, macs = roofline.stage_totals(tensors, SHAPE, 2, 0)
        # 3 routed matrices at 8 of 512-style scaling (24 bytes) + 3 dense (24 bytes).
        self.assertEqual(merged["experts"], 144)
        self.assertEqual(macs["experts"], 72 + 18)
        split, split_macs = roofline.stage_totals(tensors, SHAPE, 2, 0,
                                                  dense_ffn_stage="dense")
        self.assertEqual(split["experts"], 72)
        self.assertEqual(split["dense"], 72)
        self.assertEqual(split_macs["dense"], 18)

    def test_model_shape_reads_the_routing_and_block_types(self):
        fields = {key: roofline.Field(value) for key, value in {
            "bailingmoe3.block_count": 3,
            "bailingmoe3.nextn_predict_layers": 1,
            "bailingmoe3.embedding_length": 4,
            "bailingmoe3.expert_count": 8,
            "bailingmoe3.expert_used_count": 2,
            "bailingmoe3.attention.kv_lora_rank": 2,
            "bailingmoe3.rope.dimension_count": 1,
            "bailingmoe3.leading_dense_block_count": 1,
            "bailingmoe3.attention.head_count_kv": [0, 1, 1],
        }.items()}
        shape = roofline.model_shape(fields)
        self.assertEqual(shape["n_trunk"], 2)
        self.assertEqual(shape["is_kda"], [True, False, False])


class StageCostsTest(unittest.TestCase):
    def setUp(self):
        self.tensors = synthetic_tensors()

    def costs(self, rows=2, bandwidth_gbs=1.0, peak_ops=1e3):
        return prefill_budget.stage_costs(self.tensors, SHAPE, rows, bandwidth_gbs,
                                          peak_ops)

    def test_routed_experts_read_one_table_per_pass_and_scale_one_row_of_macs(self):
        experts = self.costs()["experts"]
        # 72 bytes of the table at 2 of 8 experts, times 8/2 to read all of it once.
        self.assertEqual(experts["pass_bytes"], 288)
        self.assertEqual(experts["bytes_per_token"], 144)
        self.assertEqual(experts["macs_per_token"], 72)

    def test_lm_head_runs_once_per_pass_and_embedding_once_per_row(self):
        costs = self.costs(rows=2)
        self.assertEqual(costs["head"]["pass_bytes"], 16)
        self.assertEqual(costs["head"]["bytes_per_token"], 8)
        self.assertEqual(costs["head"]["macs_per_token"], 2)  # 4 elements, one row
        self.assertEqual(costs["embedding"]["bytes_per_token"], 4 * 1.0625)
        self.assertEqual(costs["embedding"]["macs_per_token"], 0)

    def test_dense_and_shared_are_per_token(self):
        costs = self.costs(rows=2)
        self.assertEqual(costs["dense"]["bytes_per_token"], 36)
        self.assertEqual(costs["dense"]["macs_per_token"], 18)
        self.assertEqual(costs["shared"]["macs_per_token"], 12)

    def test_each_stage_is_bound_by_the_slower_of_memory_and_arithmetic(self):
        for cost in self.costs().values():
            self.assertEqual(cost["bound_ms"],
                             max(cost["memory_ms"], cost["arithmetic_ms"]))
        # 1 GB/s and a 1 000 MAC/s peak: arithmetic decides, and it is proportional.
        self.assertAlmostEqual(self.costs()["dense"]["bound_ms"], 18.0)
        # A bandwidth of essentially zero makes memory decide.
        starved = self.costs(bandwidth_gbs=1e-9)
        self.assertAlmostEqual(starved["dense"]["bound_ms"],
                               starved["dense"]["memory_ms"])


class BandwidthBoundTest(unittest.TestCase):
    def test_distinct_experts_matches_the_one_observation_on_this_box(self):
        # The grouped-MoE run touched ~502 of 512 experts at width 256; the uniform-draw
        # estimate has to land on the same number for the other widths to mean anything.
        self.assertAlmostEqual(prefill_budget.distinct_experts(256, 512, 8), 502.7, places=1)
        # 8 draws from 512 are distinct nearly always, but not always.
        self.assertAlmostEqual(prefill_budget.distinct_experts(1, 512, 8), 7.9455, places=3)

    def test_a_wide_chunk_reconciles_with_the_one_pass_model(self):
        rows = 40  # 80 selections over 8 experts: every expert is touched
        costs = prefill_budget.stage_costs(synthetic_tensors(), SHAPE, rows, 1.0, 1e3)
        one_pass = sum(cost["bytes_per_token"] for cost in costs.values())
        wide = prefill_budget.chunk_bytes_per_token(costs, SHAPE, rows, rows)
        self.assertAlmostEqual(wide, one_pass, places=3)

    def test_a_narrow_chunk_costs_more_per_token(self):
        costs = prefill_budget.stage_costs(synthetic_tensors(), SHAPE, 40, 1.0, 1e3)
        narrow = prefill_budget.chunk_bytes_per_token(costs, SHAPE, 2, 40)
        wide = prefill_budget.chunk_bytes_per_token(costs, SHAPE, 40, 40)
        self.assertGreater(narrow, wide)

    def test_width_for_bytes_returns_the_crossover(self):
        rows = 400
        costs = prefill_budget.stage_costs(synthetic_tensors(), SHAPE, rows, 1.0, 1e3)
        budget = prefill_budget.chunk_bytes_per_token(costs, SHAPE, 100, rows)
        width = prefill_budget.width_for_bytes(costs, SHAPE, rows, budget)
        self.assertLessEqual(prefill_budget.chunk_bytes_per_token(costs, SHAPE, width, rows),
                             budget)
        self.assertGreater(
            prefill_budget.chunk_bytes_per_token(costs, SHAPE, width - 1, rows), budget)


class BudgetTest(unittest.TestCase):
    def test_the_target_is_shared_out_in_proportion_to_each_bound(self):
        costs = prefill_budget.stage_costs(synthetic_tensors(), SHAPE, 2, 1.0, 1e3)
        total = prefill_budget.budget(costs, 0.5)
        self.assertAlmostEqual(sum(cost["budget_ms"] for cost in costs.values()), 0.5)
        self.assertAlmostEqual(sum(cost["share"] for cost in costs.values()), 1.0)
        self.assertAlmostEqual(total, sum(cost["bound_ms"] for cost in costs.values()))
        # The arithmetic-bound dense stage takes its cost's share of the target.
        self.assertAlmostEqual(costs["dense"]["budget_ms"],
                               0.5 * costs["dense"]["bound_ms"] / total)


if __name__ == "__main__":
    unittest.main()
