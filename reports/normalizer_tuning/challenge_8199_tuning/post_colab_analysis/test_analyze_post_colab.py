import csv
import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("analyze_post_colab.py")
SPEC = importlib.util.spec_from_file_location("post_colab_analysis", SCRIPT)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


class PostColabAnalysisTests(unittest.TestCase):
    def test_common_source_scoring_uses_raw_source(self):
        # If the source were already normalized, the required normalization edit disappears.
        result = analysis.scorer._score_one("d ako", "di ako", "d ako")
        self.assertEqual(result["e_before"], 1)
        self.assertEqual(result["fn"], 1)
        self.assertEqual(result["tp"], 0)

    def test_candidate_ranking_uses_frozen_primary_metric(self):
        metrics = {
            "first": {"f0_5": 0.62, "precision": 0.61, "err": 30, "recall": 0.7, "sentence_exact_rate": 0.2},
            "winner": {"f0_5": 0.67, "precision": 0.67, "err": 40, "recall": 0.66, "sentence_exact_rate": 0.28},
        }
        configs = {name: {"candidate_config_json": '{"x":1}'} for name in metrics}
        ranked = analysis.scorer.rank_candidates(metrics, configs, {"first": 1, "winner": 99})
        self.assertEqual(ranked, ["winner", "first"])

    def test_noise_grouping_splits_primary_category(self):
        branches = {
            "x": {
                "a": {"primary_noise_type": "SLANG", "tp": 1, "fp": 0, "fn": 1, "e_before": 2, "e_after": 1, "exact": True},
                "b": {"primary_noise_type": "ABBREVIATION", "tp": 0, "fp": 1, "fn": 2, "e_before": 2, "e_after": 3, "exact": False},
            }
        }
        grouped = analysis.scorer.group_noise_type_metrics(branches)
        supports = {row["noise_type"]: row["support"] for row in grouped}
        self.assertEqual(supports, {"SLANG": 1, "ABBREVIATION": 1})

    def test_gold_tag_incidence_support_overlaps_for_multitag_rows(self):
        tag_field = analysis.tag_tools.TAG_FIELD
        examples = [
            {"sample_id": "one", tag_field: '["tag_a", "tag_b"]', "grammar_target": "ok"},
            {"sample_id": "two", tag_field: '["tag_b"]', "grammar_target": "ok"},
        ]
        predictions = {
            "one": {"normalized_gec_output": "ok", "non_normalized_gec_output": "bad"},
            "two": {"normalized_gec_output": "bad", "non_normalized_gec_output": "ok"},
        }
        groups = analysis.tag_tools._groups(examples, predictions, tag_field)
        self.assertEqual(len(groups["tag_a"]), 1)
        self.assertEqual(len(groups["tag_b"]), 2)
        self.assertEqual(sum(len(group) for group in groups.values()), 3)

    def test_mcnemar_and_holm_match_established_method(self):
        self.assertEqual(analysis.tag_tools._exact_pvalue(3, 0), 0.25)
        adjusted = analysis.tag_tools._holm([0.01, 0.04, 0.03])
        self.assertAlmostEqual(adjusted[0], 0.03)
        self.assertAlmostEqual(adjusted[1], 0.06)
        self.assertAlmostEqual(adjusted[2], 0.06)

    def test_paired_mcnemar_uses_only_discordant_sentence_pairs(self):
        sample_ids = [f"s{i}" for i in range(30)]
        exact = {
            "GEC-only": {sid: False for sid in sample_ids},
            "Old Norm": {sid: False for sid in sample_ids},
            "candidate_current": {sid: True for sid in sample_ids},
            "candidate_short_lt3_ed1": {sid: False for sid in sample_ids},
            "candidate_short_gate": {sid: False for sid in sample_ids},
            "candidate_short_lt5_ed1": {sid: False for sid in sample_ids},
        }
        stats = analysis.paired_tag_stats({"tag_a": sample_ids}, exact)
        result = next(row for row in stats if row["comparison"] == "candidate_current" and row["reference"] == "GEC-only")
        self.assertEqual(result["candidate_only_exact"], 30)
        self.assertEqual(result["reference_only_exact"], 0)
        self.assertEqual(result["ties_excluded"], 0)
        self.assertAlmostEqual(result["raw_p_value"], 2 / (2 ** 30))

    def test_per_tag_outputs_do_not_claim_token_level_prf(self):
        output = SCRIPT.parent
        with (output / "per_tag_exact_comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
            fields = next(csv.reader(stream))
        forbidden = {"precision", "recall", "f0_5", "token_precision", "token_recall", "token_f0_5"}
        self.assertFalse(forbidden.intersection(field.lower() for field in fields))
        text = (output / "per_tag_exact_comparison.md").read_text(encoding="utf-8")
        self.assertIn("does not claim token-level per-tag precision, recall, or F0.5", text)

    def test_generated_markdown_uses_ascii_safe_symbols(self):
        output = SCRIPT.parent
        for name in ("candidate_comparison.md", "noise_type_comparison.md", "per_tag_exact_comparison.md"):
            self.assertTrue((output / name).read_text(encoding="utf-8").isascii(), name)


if __name__ == "__main__":
    unittest.main()
