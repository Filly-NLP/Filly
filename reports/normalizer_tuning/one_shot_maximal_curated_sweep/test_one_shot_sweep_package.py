import sys
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "reports/normalizer_tuning/challenge_8199_tuning/bundle_contents"))

import one_shot_sweep_scorer as scorer
import one_shot_sweep_runner as runner
import package_one_shot_sweep as package


def metric_row(tp=1, fp=0, fn=0, before=1, after=0, exact=True):
    return {"tp": tp, "fp": fp, "fn": fn, "e_before": before, "e_after": after, "exact": exact,
            "primary_noise_type": "SLANG"}


class OneShotPackageTests(unittest.TestCase):
    def test_prediction_reuse_requires_exact_full_normalized_input(self):
        old = [{"normalized_gec_input": "Full sentence.", "normalized_gec_output": "Prediction.",
                "non_normalized_gec_input": "Raw.", "non_normalized_gec_output": "Raw prediction."}]
        cache, ambiguous = runner.base.build_historical_prediction_cache(old)
        reusable = runner.base.historical_reuse_for_candidates([
            {"candidate_name": "A", "sample_id": "one", "candidate_normalizer_output": "Full sentence."},
            {"candidate_name": "A", "sample_id": "two", "candidate_normalizer_output": "Full sentence"},
        ], cache)
        self.assertEqual(ambiguous, 0)
        self.assertEqual(set(reusable), {("A", "one")})

    def test_full_reuse_projection_reports_candidate_a_instead_of_stale_anchor(self):
        candidate_path = HERE / "candidate_normalizer_inputs.parquet"
        manifest_path = HERE / "candidate_normalizer_manifest.json"
        projection = package._project_reuse(candidate_path, manifest_path)
        self.assertEqual(projection["candidate_rows"], 32796)
        self.assertEqual(sum(projection["reusable_rows_by_candidate"].values()), projection["reusable_rows"])
        self.assertEqual(sum(projection["unresolved_rows_by_candidate"].values()), projection["unresolved_rows"])
        self.assertGreater(projection["candidate_A_reusable_rows"], 0)
        self.assertGreaterEqual(projection["candidate_A_unresolved_rows"], 0)
        self.assertNotIn("anchor_reusable_rows", projection)

    def test_common_source_edit_scoring_uses_final_candidate_output(self):
        result = scorer._score_one("foo bar", "foo baz", "foo baz")
        self.assertEqual((result["tp"], result["fp"], result["fn"], result["e_before"], result["e_after"], result["exact"]),
                         (1, 0, 0, 1, 0, True))

    def test_rank_uses_total_runtime_operation_count_after_metric_ties(self):
        tied = {name: {"f0_5": 0.5, "precision": 0.5, "err": 0.1,
                       "recall": 0.5, "sentence_exact_rate": 0.5}
                for name in scorer.PRIMARY}
        operation_rows = {
            name: {"row": {"candidate_normalization_operation_count": count, "candidate_complexity": 0}}
            for name, count in zip(scorer.PRIMARY, (3, 2, 1, 0))
        }
        ordered, totals, _complexities = scorer._rank(tied, operation_rows)
        self.assertEqual(ordered[0], scorer.PRIMARY[3])
        self.assertEqual(totals[scorer.PRIMARY[0]], 3)
        self.assertEqual(totals[scorer.PRIMARY[3]], 0)

    def test_rank_fails_closed_when_operation_count_is_missing(self):
        tied = {name: {"f0_5": 0.5, "precision": 0.5, "err": 0.1,
                       "recall": 0.5, "sentence_exact_rate": 0.5}
                for name in scorer.PRIMARY}
        rows = {name: {"row": {"candidate_complexity": 0}} for name in scorer.PRIMARY}
        with self.assertRaises(KeyError):
            scorer._rank(tied, rows)

    def test_noise_type_grouping_keeps_branch_and_category(self):
        branches = {"A": {
            "s1": metric_row(),
            "s2": {**metric_row(tp=0, fp=1, fn=0, before=1, after=2, exact=False),
                   "primary_noise_type": "ABBREVIATION"},
        }}
        records = scorer.group_noise_type_metrics(branches)
        indexed = {(row["branch"], row["noise_type"]): row for row in records}
        self.assertEqual(indexed[("A", "SLANG")]["support"], 1)
        self.assertEqual(indexed[("A", "ABBREVIATION")]["fp"], 1)
        self.assertNotIn(("A", "SPELLING_VARIATION"), indexed)

    def test_operation_invariants_fail_closed(self):
        def row(name, sample_id="id"):
            return {"candidate_name": name, "sample_id": sample_id, "canonical_test_row_id": "row-id",
                    "primary_noise_type": "SLANG", "non_normalized_input": "source", "grammar_target": "target",
                    "candidate_normalizer_output": "candidate", "candidate_complexity": 0,
                    "candidate_normalization_operation_count": 0, "candidate_curated_operation_count": 0,
                    "candidate_automatic_operation_count": 0}
        names = list(scorer.PRIMARY)
        prepared = [{"sample_id": "id", "canonical_test_row_id": "row-id", "primary_noise_type": "SLANG",
                     "non_normalized_input": "source", "grammar_target": "target"}]
        candidates = [row(name) for name in names]
        outputs = [{**row(name), "candidate_gec_output": "prediction", "candidate_gec_error": None}
                   for name in names]
        with patch.object(scorer, "ROWS", 1):
            scorer._validate_candidate_output(candidates, outputs, prepared)
            candidates[1]["candidate_normalization_operation_count"] = 2
            candidates[1]["candidate_automatic_operation_count"] = 2
            with self.assertRaisesRegex(ValueError, "candidate B automatic-operation budget exceeded"):
                scorer._validate_candidate_output(candidates, outputs, prepared)
            candidates[1] = row(names[1])
            candidates[3]["candidate_normalization_operation_count"] = 2
            candidates[3]["candidate_curated_operation_count"] = 2
            with self.assertRaisesRegex(ValueError, "candidate D total-operation budget exceeded"):
                scorer._validate_candidate_output(candidates, outputs, prepared)


if __name__ == "__main__":
    unittest.main()
