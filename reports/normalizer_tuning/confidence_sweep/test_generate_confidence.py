from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import generate_confidence as confidence


class ConfidenceGeneratorTests(unittest.TestCase):
    def test_candidate_definitions_are_small_ordered_and_explicit(self):
        candidates = confidence.candidate_definitions((1, 2, 3))
        self.assertEqual(
            [item["candidate_name"] for item in candidates],
            ["candidate_anchor_short_lt5_ed1", "candidate_confidence_weak",
             "candidate_confidence_moderate", "candidate_confidence_strong"],
        )
        self.assertEqual([item["candidate_complexity"] for item in candidates], [0, 1, 2, 3])
        self.assertEqual([item["configuration"]["confidence_min_dld_margin"] for item in candidates], [None, 1, 2, 3])
        self.assertTrue(all(item["configuration"]["minimum_token_length_for_dld2"] == 5 for item in candidates))
        self.assertEqual(confidence.anchor_diagnostic_definition(), candidates[0])

    def test_candidate_thresholds_reject_unordered_or_duplicate_values(self):
        for values in ((2, 1, 3), (1, 1, 3), (0, 1, 2), (1, 2)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                confidence.candidate_definitions(values)

    def test_long_form_validation_checks_ids_and_common_source_fields(self):
        source = [
            {"sample_id": "s1", "canonical_test_row_id": "c1", "primary_noise_type": "SLANG",
             "non_normalized_input": "raw1", "grammar_target": "target1"},
            {"sample_id": "s2", "canonical_test_row_id": "c2", "primary_noise_type": "ABBREVIATION",
             "non_normalized_input": "raw2", "grammar_target": "target2"},
        ]
        definitions = [confidence.anchor_diagnostic_definition()]
        rows = [{**row, "candidate_name": definitions[0]["candidate_name"], "candidate_normalizer_output": "out"}
                for row in source]
        with patch.object(confidence, "EXPECTED_ROWS", 2):
            confidence.validate_long_form(rows, source, definitions)
            with self.assertRaisesRegex(ValueError, "grammar_target changed"):
                confidence.validate_long_form([{**rows[0], "grammar_target": "bad"}, rows[1]], source, definitions)
            with self.assertRaisesRegex(ValueError, "Missing normalizer output"):
                confidence.validate_long_form([{**rows[0], "candidate_normalizer_output": None}, rows[1]], source, definitions)

    def test_parquet_writer_verifies_byte_deterministic_regeneration(self):
        rows = [
            {"sample_id": "s1", "candidate_name": "anchor", "candidate_normalizer_output": "one"},
            {"sample_id": "s2", "candidate_name": "anchor", "candidate_normalizer_output": "two"},
        ]
        with tempfile.TemporaryDirectory() as temp:
            digest = confidence.write_deterministic_parquet(rows, Path(temp) / "first.parquet")
        self.assertEqual(len(digest), 64)

    def test_event_rows_keep_only_best_runner_up_evidence(self):
        event = {
            "sample_id": "s1", "ranked_candidates": [{"candidate": "a", "dld": 1}],
            "best_rule_weight": 0.4, "runner_up_rule_weight": 0.2,
            "top_two_candidates_json": "[]",
        }
        serialized = confidence.event_csv_rows([event])[0]
        self.assertNotIn("ranked_candidates", serialized)
        self.assertEqual(serialized["best_rule_weight"], 0.4)

    def test_downstream_association_is_labeled_sentence_level(self):
        rows = [{
            "sample_id": "s1", "candidate_name": "anchor", "dld_margin": 0,
            "downstream_sentence_outcome": "improved",
        }]
        result = confidence.downstream_event_associations(rows)
        self.assertEqual(result[0]["improved"], 1)
        self.assertIn("no token-level causality", result[0]["interpretation"])

    def test_margin_buckets_separate_no_candidate_single_and_ties(self):
        self.assertEqual(confidence._margin_bucket({"best_candidate": None, "candidate_count": 0}), "no_best_candidate")
        self.assertEqual(confidence._margin_bucket({"best_candidate": "a", "runner_up_candidate": None}), "single_candidate")
        self.assertEqual(confidence._margin_bucket({"best_candidate": "a", "runner_up_candidate": "b", "dld_margin": 0}), "0")


if __name__ == "__main__":
    unittest.main()
