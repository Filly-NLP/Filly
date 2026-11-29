"""Focused tests for the runtime-only one-operation selectors and A replay."""
from __future__ import annotations

import ast
import importlib.util
import inspect
import unittest
from pathlib import Path
from types import SimpleNamespace

import polars as pl

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("one_shot_candidates", HERE / "generate_candidates.py")
module = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(module)


class FakeNormalizer:
    """Small deterministic normalizer fixture exposing two automatic edits."""

    def __init__(self, curated=False):
        self.diagnostic_callback = None
        self.curated = curated

    def _normalize_automatic(self, word):
        confidence = {"best_dld": 1 if word == "xzz" else 2,
                      "runner_up_dld": 4 if word == "xzz" else 4,
                      "dld_margin": 3 if word == "xzz" else 2,
                      "candidate_count": 2,
                      "ranked_candidates": [{"candidate": "one", "dld": 1, "rule_weight": 0.9}],
                      "eligible": True}
        if self.diagnostic_callback:
            self.diagnostic_callback(confidence)
        return ("one" if word == "xzz" else "two"), confidence["best_dld"]

    def normalize_text(self, text):
        operations = [
            SimpleNamespace(strategy="ngram_dld", word="xzz", suggestion="one", start=0, end=3),
            SimpleNamespace(strategy="ngram_dld", word="qwv", suggestion="two", start=4, end=7),
        ]
        if self.curated:
            operations.append(SimpleNamespace(strategy="curated_rule", word="lht", suggestion="lahat", start=8, end=11))
        return text, operations


class CandidateBudgetTests(unittest.TestCase):
    def test_b_keeps_at_most_one_automatic_and_all_curated_operations(self):
        text = "xzz qwv lht"
        output, selected, opportunities = module.select_runtime_operations(text, FakeNormalizer(curated=True), "automatic_only")
        self.assertEqual(sum(item["kind"] == "automatic" for item in selected), 1)
        self.assertEqual(sum(item["kind"] == "curated" for item in selected), 1)
        self.assertEqual(sum(item["kind"] == "automatic" for item in opportunities), 2)
        self.assertEqual(output.count("lahat"), 1)
        self.assertEqual(output.count("one"), 1)
        self.assertNotIn("two", output)

    def test_d_keeps_at_most_one_total_and_exact_curated_beats_automatic(self):
        text = "xzz qwv lht"
        output, selected, opportunities = module.select_runtime_operations(text, FakeNormalizer(curated=True), "total")
        self.assertEqual(len(opportunities), 3)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["kind"], "curated")
        self.assertEqual(output, "xzz qwv lahat")

    def test_automatic_confidence_and_stable_offset_tie_break(self):
        ops = [
            {"kind": "automatic", "source": "far", "suggestion": "far2", "start": 8, "end": 11,
             "confidence": {"best_dld": 1, "margin": 2, "candidate_count": 2, "best_rule_weight": 0.5}},
            {"kind": "automatic", "source": "near", "suggestion": "near2", "start": 0, "end": 4,
             "confidence": {"best_dld": 1, "margin": 2, "candidate_count": 2, "best_rule_weight": 0.5}},
        ]
        self.assertEqual(sorted(ops, key=module.confidence_key)[0]["source"], "near")

    def test_selector_api_and_source_do_not_accept_or_read_gold_fields(self):
        self.assertEqual(tuple(inspect.signature(module.select_runtime_operations).parameters),
                         ("text", "normalizer", "budget_kind"))
        source = "\n".join(inspect.getsource(getattr(module, name)) for name in (
            "select_runtime_operations", "enumerate_operations", "confidence_key",
            "total_confidence_key", "apply_operations",
        ))
        tree = ast.parse(source)
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        forbidden = {"normalized_reference", "grammar_target", "expected_gec_tags_json", "gold_gec_edits_json",
                     "gold_normalization_edits_json", "injected_noise_index", "target_edit_metadata"}
        self.assertTrue(names.isdisjoint(forbidden))

    def test_candidate_a_exactly_reproduces_frozen_reviewed_curated_output(self):
        source_rows = pl.read_parquet(module.PREPARED).to_dicts()
        prior_rows = pl.read_parquet(module.PRIOR_A_SOURCE).filter(
            pl.col("candidate_name") == "candidate_strong_plus_both_curated"
        ).to_dicts()
        prior = {str(row["sample_id"]): row["candidate_normalizer_output"] for row in prior_rows}
        normalizer, _ = module.make_normalizer(module.load_mappings(module.REVIEWED_MAPPING_SET), "reviewed_curated")
        mismatches = []
        for row in source_rows:
            output, _ops = normalizer.normalize_text(row["non_normalized_input"])
            if output != prior.get(str(row["sample_id"])):
                mismatches.append(str(row["sample_id"]))
        self.assertEqual(len(source_rows), module.EXPECTED_ROWS)
        self.assertEqual(len(prior), module.EXPECTED_ROWS)
        self.assertEqual(mismatches, [])

    def test_frozen_candidate_rows_and_budget_invariants(self):
        candidates = pl.read_parquet(HERE / "candidate_normalizer_inputs.parquet").to_dicts()
        source = pl.read_parquet(module.PREPARED).to_dicts()
        module.validate_rows(candidates, source)
        self.assertEqual(len(candidates), 4 * module.EXPECTED_ROWS)
        for row in candidates:
            if row["candidate_name"] == "candidate_B_strong_one_auto_per_sentence":
                self.assertLessEqual(row["candidate_automatic_operation_count"], 1)
            if row["candidate_name"] == "candidate_D_maximal_curated_one_total_per_sentence":
                self.assertLessEqual(row["candidate_normalization_operation_count"], 1)

    def test_operation_trace_counts_changed_source_tokens_for_multiword_rule(self):
        operations = [{"source": "di ba", "suggestion": "diba", "kind": "curated"}]
        self.assertEqual(module.changed_source_token_count(operations), 2)


if __name__ == "__main__":
    unittest.main()

