import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts/evaluation/analyze_mock_defense_per_tag.py"
SPEC = importlib.util.spec_from_file_location("mock_defense_tag_analysis", MODULE_PATH)
analysis = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(analysis)


class PerTagAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prepared_path = ROOT / "reports/mock_defense_colab_eval_20261119/input/normalizer_outputs.parquet"
        cls.rows, cls.input_hash, cls.validation = analysis.validate_file(cls.prepared_path)

    def test_frozen_8199_row_data_and_tag_support_validate(self):
        self.assertEqual(self.validation["rows"], 8199)
        self.assertEqual(self.validation["category_counts"], analysis.CATEGORY_COUNTS)
        self.assertEqual(self.validation["unique_sample_ids"], 8199)
        self.assertEqual(self.validation["unique_canonical_parents"], 8199)
        self.assertEqual(self.validation["unique_exact_gold_tags"], 590)
        self.assertEqual(self.validation["multi_tag_rows"], 42)
        self.assertFalse(self.validation["true_per_tag_edit_precision_recall_f05_supported"])

    def test_pairing_and_exact_gold_tag_incidence_support(self):
        examples = [
            {"sample_id": "a", "primary_noise_type": "SLANG", analysis.TAG_FIELD: '["$A", "$B"]', "grammar_target": "ok"},
            {"sample_id": "b", "primary_noise_type": "SLANG", analysis.TAG_FIELD: '["$A"]', "grammar_target": "ok"},
        ]
        outputs = {"a": {"normalized_gec_output": "ok", "non_normalized_gec_output": "bad"},
                   "b": {"normalized_gec_output": "bad", "non_normalized_gec_output": "ok"}}
        tags, stats = analysis.score_groups(examples, outputs, analysis.TAG_FIELD)
        by_tag = {row["tag_or_category"]: row for row in tags}
        self.assertEqual(by_tag["$A"]["examples_support"], 2)
        self.assertEqual(by_tag["$B"]["examples_support"], 1)
        self.assertEqual(by_tag["$A"]["delta_normalized_minus_non_normalized_percentage_points"], 0)
        self.assertEqual(stats, [])  # both supports below the test threshold

    def test_category_condition_direction_and_ties(self):
        examples = [{"sample_id": "a", "primary_noise_type": "SLANG", "grammar_target": "ok"},
                    {"sample_id": "b", "primary_noise_type": "SLANG", "grammar_target": "ok"},
                    {"sample_id": "c", "primary_noise_type": "SLANG", "grammar_target": "ok"}]
        outputs = {"a": {"normalized_gec_output": "ok", "non_normalized_gec_output": "bad"},
                   "b": {"normalized_gec_output": "bad", "non_normalized_gec_output": "ok"},
                   "c": {"normalized_gec_output": "ok", "non_normalized_gec_output": "ok"}}
        categories, stats = analysis.score_groups(examples, outputs, "primary_noise_type")
        self.assertEqual(categories[0]["normalized_gec_exact_count"], 2)
        self.assertEqual(categories[0]["non_normalized_gec_exact_count"], 2)
        self.assertEqual(categories[0]["paired_tied"], 1)
        self.assertEqual(stats, [])

    def test_zero_discordance_and_exact_mcnemar(self):
        self.assertEqual(analysis._exact_pvalue(0, 0), 1.0)
        self.assertEqual(analysis._exact_pvalue(5, 0), 0.0625)
        self.assertEqual(analysis._exact_pvalue(6, 0), 0.03125)
        self.assertEqual(analysis._holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_duplicate_id_rejected(self):
        rows = [dict(row) for row in self.rows]
        rows[1]["sample_id"] = rows[0]["sample_id"]
        with self.assertRaisesRegex(ValueError, "sample_id"):
            analysis.validate_challenge_rows(rows, analysis.PREPARED_SHA256)

    def test_missing_gold_tag_rejected(self):
        rows = [dict(row) for row in self.rows]
        rows[0][analysis.TAG_FIELD] = "[]"
        with self.assertRaisesRegex(ValueError, "no expected_gec_tags_json tag"):
            analysis.validate_challenge_rows(rows, analysis.PREPARED_SHA256)

    def test_wrong_model_manifest_rejected_before_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inference.parquet"
            path.write_bytes(b"synthetic-test-bytes")
            manifest = {"selected_run_id": "old-provisional"}
            with self.assertRaisesRegex(ValueError, "does not attest"):
                analysis._verify_manifest(manifest, path, [], self.input_hash)

    def test_missing_output_and_bad_row_pair_rejected(self):
        outputs = []
        for row in self.rows:
            outputs.append({**row, "normalized_gec_output": row["grammar_target"],
                            "non_normalized_gec_output": row["grammar_target"],
                            "normalized_gec_error": None, "non_normalized_gec_error": None,
                            "condition_pairing": ["NORMALIZED_GEC", "NON_NORMALIZED_GEC"],
                            "checkpoint_sha256": analysis.MODEL["checkpoint_sha256"],
                            "input_sha256": self.input_hash})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inference.parquet"
            path.write_bytes(b"manifest hash target")
            manifest = {
                "evaluation_label": "PRELIMINARY_SYNTHETIC_ONLY", "selected_run_id": analysis.MODEL["run_id"],
                "selected_epoch": 2, "checkpoint_sha256": analysis.MODEL["checkpoint_sha256"],
                "label_vocab_size": 1916, "label_vocab_sha256": analysis.MODEL["label_vocab_sha256"],
                "model_revision": analysis.MODEL["model_revision"], "source_dataset_sha256": analysis.CHALLENGE_SHA256,
                "prepared_input_sha256": self.input_hash, "rows": 8199, "output_rows": 8199,
                "output_sha256": analysis.sha256_file(path), "status": "INFERENCE_COMPLETE", "failed_sentence_forms": 0,
            }
            outputs[0]["normalized_gec_output"] = None
            with self.assertRaisesRegex(ValueError, "missing normalized_gec_output"):
                analysis.validate_inference_rows(self.rows, outputs, manifest, path, self.input_hash)
            outputs[0]["normalized_gec_output"] = self.rows[0]["grammar_target"]
            outputs[0]["condition_pairing"] = ["NORMALIZED_GEC"]
            with self.assertRaisesRegex(ValueError, "condition pairing"):
                analysis.validate_inference_rows(self.rows, outputs, manifest, path, self.input_hash)
            outputs[0]["condition_pairing"] = ["NORMALIZED_GEC", "NON_NORMALIZED_GEC"]
            outputs[1]["sample_id"] = outputs[0]["sample_id"]
            with self.assertRaisesRegex(ValueError, "duplicate sample_id"):
                analysis.validate_inference_rows(self.rows, outputs, manifest, path, self.input_hash)

    def test_end_to_end_scoring_writes_overall_category_and_tag_artifacts(self):
        outputs = []
        for row in self.rows:
            outputs.append({**row, "normalized_gec_output": row["grammar_target"],
                            "non_normalized_gec_output": row["grammar_target"],
                            "normalized_gec_error": None, "non_normalized_gec_error": None,
                            "condition_pairing": ["NORMALIZED_GEC", "NON_NORMALIZED_GEC"],
                            "checkpoint_sha256": analysis.MODEL["checkpoint_sha256"],
                            "input_sha256": self.input_hash})
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "inference.parquet"
            pq.write_table(pa.Table.from_pylist(outputs), path)
            manifest = {
                "evaluation_label": "PRELIMINARY_SYNTHETIC_ONLY", "selected_run_id": analysis.MODEL["run_id"],
                "selected_epoch": 2, "checkpoint_sha256": analysis.MODEL["checkpoint_sha256"],
                "label_vocab_size": 1916, "label_vocab_sha256": analysis.MODEL["label_vocab_sha256"],
                "model_revision": analysis.MODEL["model_revision"], "source_dataset_sha256": analysis.CHALLENGE_SHA256,
                "prepared_input_sha256": self.input_hash, "rows": 8199, "output_rows": 8199,
                "output_sha256": analysis.sha256_file(path), "status": "INFERENCE_COMPLETE", "failed_sentence_forms": 0,
            }
            manifest_path = directory / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            result = analysis.score(self.rows, self.input_hash, path, manifest_path, directory / "out")
            self.assertEqual(result["challenge_rows"], 8199)
            self.assertEqual(result["overall_paired_result"]["paired_tied"], 8199)
            self.assertEqual(result["scored_tag_groups"], 590)
            self.assertTrue((directory / "out/mock_defense_per_tag_paired_stats.csv").is_file())
            summary = (directory / "out/mock_defense_per_tag_summary.md").read_text(encoding="utf-8")
            self.assertIn("Overall paired result", summary)
            self.assertIn("Low-support exact-tag groups", summary)


if __name__ == "__main__":
    unittest.main()
