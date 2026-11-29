from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_source_pipeline_audit as audit


def fixture_rows():
    rows = []
    categories = ("SLANG", "ABBREVIATION", "SPELLING_VARIATION")
    for index, (source, normalized, target, raw) in enumerate((
        ("a b", "a c", "a c", "a d"),
        ("m n", "m o", "m o", "m p"),
        ("x y", "x z", "x z", "x q"),
    )):
        rows.append({
            "sample_id": f"s{index}",
            "primary_noise_type": categories[index],
            "non_normalized_input": source,
            "normalizer_output": normalized,
            "normalized_gec_input": normalized,
            "non_normalized_gec_input": source,
            "grammar_target": target,
        })
        rows[-1]["_inference"] = {
            "sample_id": f"s{index}", "non_normalized_input": source,
            "grammar_target": target, "inference_failed": False,
            "normalized_gec_output": normalized,
            "non_normalized_gec_output": raw,
            "normalized_gec_error": None, "non_normalized_gec_error": None,
        }
    prepared = [{key: value for key, value in row.items() if key != "_inference"} for row in rows]
    inference = [row["_inference"] for row in rows]
    return prepared, inference


class CommonSourceAuditTests(unittest.TestCase):
    def setUp(self):
        prepared, inference = fixture_rows()
        self.rows = audit.prepare_scored_rows(prepared, inference, expected_rows=len(prepared))

    def test_both_branches_use_same_original_source_and_target(self):
        prepared, inference = fixture_rows()
        captured = []
        scorer = audit.final_output_edit_counts

        def capture(source, target, prediction):
            captured.append((source, target, prediction))
            return scorer(source, target, prediction)

        with patch.object(audit, "final_output_edit_counts", side_effect=capture):
            audit.prepare_scored_rows(prepared, inference, expected_rows=len(prepared))
        for row in self.rows:
            self.assertIn(row["source"], ("a b", "m n", "x y"))
            self.assertEqual(row["source_field"], "non_normalized_input")
            self.assertEqual(row["target_field"], "grammar_target")
        for index in range(0, len(captured), 2):
            first, second = captured[index:index + 2]
            self.assertEqual(first[:2], second[:2])
            self.assertNotEqual(first[2], second[2])
        for row in self.rows:
            self.assertNotEqual(
                row["predictions"]["Normalizer→GEC"]["prediction_field"],
                row["predictions"]["GEC-only"]["prediction_field"],
            )
        self.assertEqual(self.rows[0]["source"], "a b")
        self.assertEqual(self.rows[0]["target"], "a c")

    def test_common_e_before_and_branch_edit_counts(self):
        norm = audit.aggregate(self.rows, "Normalizer→GEC")
        raw = audit.aggregate(self.rows, "GEC-only")
        self.assertEqual(norm["e_before"], 3)
        self.assertEqual(raw["e_before"], 3)
        self.assertEqual(norm["e_after"], 0)
        self.assertEqual(raw["e_after"], 3)
        self.assertEqual((norm["tp"], norm["fp"], norm["fn"]), (3, 0, 0))
        self.assertEqual((raw["tp"], raw["fp"], raw["fn"]), (0, 3, 3))
        self.assertEqual(norm["err"], 100.0)
        self.assertEqual(raw["err"], 0.0)

    def test_f05_uses_canonical_beta_half_formula(self):
        result = audit.metric_values(tp=4, fp=2, fn=6, before=12, after=7)
        precision = 4 / 6
        recall = 4 / 10
        expected = (1 + 0.5**2) * precision * recall / (0.5**2 * precision + recall)
        self.assertAlmostEqual(result["precision"], precision)
        self.assertAlmostEqual(result["recall"], recall)
        self.assertAlmostEqual(result["f0_5"], expected)

    def test_exact_contingency_uses_paired_same_target_outcomes(self):
        result = audit.contingency(self.rows)
        self.assertEqual(result, {
            "normalized_only_exact": 3, "gec_only_exact": 0,
            "both_exact": 0, "neither_exact": 0,
        })
        self.assertAlmostEqual(float(audit.exact_mcnemar_p(3, 0)), 0.25)

    def test_noise_filter_keeps_shared_source_target_and_counts(self):
        slang = [row for row in self.rows if row["primary_noise_type"] == "SLANG"]
        result = audit.aggregate(slang, "Normalizer→GEC")
        self.assertEqual(result["support"], 1)
        self.assertEqual(result["e_before"], 1)
        self.assertTrue(all(row["source_field"] == "non_normalized_input" for row in slang))
        self.assertTrue(all(row["target_field"] == "grammar_target" for row in slang))

    def test_mismatched_normalizer_input_is_rejected(self):
        prepared, inference = fixture_rows()
        prepared[0]["normalized_gec_input"] = "wrong input"
        with self.assertRaisesRegex(ValueError, "normalized condition input mismatch"):
            audit.prepare_scored_rows(prepared, inference, expected_rows=len(prepared))

    def test_bootstrap_rejects_unexpected_noise_categories(self):
        rows = [dict(row) for row in self.rows]
        rows[0]["primary_noise_type"] = "OTHER"
        with self.assertRaisesRegex(ValueError, "unexpected primary noise categories"):
            audit.bootstrap_deltas(rows, reps=100, seed=1)

    def test_render_keeps_err_interval_in_percentage_points(self):
        base = {"support": 3, "precision": 0.5, "recall": 0.4, "f0_5": 0.48,
                "err": 10.0, "sentence_exact_rate": 0.2,
                "sentence_exact_count": 1, "tp": 1, "fp": 1, "fn": 2,
                "e_before": 3, "e_after": 2}
        metrics = {"GEC-only": dict(base), "Normalizer→GEC": dict(base, err=4.0)}
        intervals = {"precision": {"low": -0.1, "high": 0.1},
                     "recall": {"low": -0.1, "high": 0.1},
                     "f0_5": {"low": -0.1, "high": 0.1},
                     "err": {"low": -7.2, "high": -4.8},
                     "replicates": 2000, "seed": 42}
        output = audit.render_markdown(metrics,
            {"normalized_only_exact": 1, "gec_only_exact": 0, "both_exact": 0,
             "neither_exact": 2, "exact_mcnemar_p_two_sided": "0.5"}, intervals)
        self.assertIn("[-7.20, -4.80] pp", output)
        self.assertNotIn("[-720.00, -480.00] pp", output)


if __name__ == "__main__":
    unittest.main()
