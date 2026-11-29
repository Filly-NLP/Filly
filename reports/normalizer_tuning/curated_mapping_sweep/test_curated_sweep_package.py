import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


runner = load("curated_sweep_runner_test", HERE / "curated_sweep_runner.py")
scorer = load("curated_sweep_scorer_test", HERE / "curated_common_source_scorer.py")
packager = load("curated_sweep_packager_test", HERE / "package_curated_sweep_bundle.py")
analysis = load("curated_sweep_analysis_test", HERE / "curated_sweep_analysis.py")
generator = load("curated_sweep_generator_package_test", HERE / "generate_curated_sweep.py")


class CuratedSweepPackageTests(unittest.TestCase):
    def test_common_source_tp_fp_fn_and_f05_semantics(self):
        rows = [
            scorer._score_one("red", "blue", "blue"),  # one true positive
            scorer._score_one("red", "red", "blue"),   # one false positive
            scorer._score_one("red", "blue", "red"),   # one false negative
        ]
        metrics = scorer._metric_counts(rows)
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (1, 1, 1))
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f0_5"], 0.5)
        self.assertEqual(metrics["sentence_exact_count"], 1)
        self.assertEqual(metrics["support"], 3)

    def test_noise_grouping_uses_frozen_primary_category_labels(self):
        labels = ("SLANG", "ABBREVIATION", "SPELLING_VARIATION")
        prepared = {
            f"s{i}": {"sample_id": f"s{i}", "primary_noise_type": label,
                      "non_normalized_input": "red", "grammar_target": "blue"}
            for i, label in enumerate(labels)
        }
        old = {
            key: {"non_normalized_gec_output": "red", "normalized_gec_output": "red"}
            for key in prepared
        }
        candidate_rows = {}
        for name in ("candidate_strong_anchor", "candidate_strong_plus_abbreviation_curated",
                     "candidate_strong_plus_spelling_curated", "candidate_strong_plus_both_curated"):
            candidate_rows[name] = {}
            for index, sample_id in enumerate(prepared):
                # A correct prediction in each branch makes the category support
                # and grouping independently visible without token alignment.
                candidate_rows[name][sample_id] = {"candidate_gec_output": "blue" if index == 2 else "red"}
        grouped = analysis._metric_groups(prepared, candidate_rows, old)
        metrics = grouped["candidate_strong_anchor"]
        self.assertEqual(set(metrics), set(labels))
        self.assertEqual(metrics["SLANG"]["support"], 1)
        self.assertEqual(metrics["SLANG"]["fn"], 1)
        self.assertEqual(metrics["ABBREVIATION"]["fn"], 1)
        self.assertEqual(metrics["SPELLING_VARIATION"]["tp"], 1)

    def test_colab_runner_contains_no_normalizer_import_and_uses_gpu_gate(self):
        source = (HERE / "curated_sweep_runner.py").read_text(encoding="utf-8")
        base = (runner.base.ROOT / "inference_runner.py").read_text(encoding="utf-8")
        self.assertNotIn("from app.services.normalizer", source + base)
        self.assertIn("CUDA GPU is required", base)
        self.assertIn("confidence_cache_root", source)

    def test_prior_cache_union_validates_each_source_and_merges_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for filename in runner.CONFIDENCE_CACHE.values():
                if isinstance(filename, str):
                    (root / filename).write_text("fixture", encoding="utf-8")
            old_validator = runner._base_validate_prior
            old_constants = {key: getattr(runner.base, key) for key in runner._base_prior_constants}
            seen = []

            def fake_validator(outputs, output_manifest, candidates, candidate_manifest, prepared_path, prepared):
                seen.append(Path(candidate_manifest).name)
                return [{"source": Path(candidate_manifest).name}]

            runner._base_validate_prior = fake_validator
            runner._ACTIVE_ARGS = SimpleNamespace(confidence_cache_root=str(root))
            try:
                result = runner._combined_prior_predictions(
                    root / "short-out", root / "short-out-manifest", root / "short-input", root / "short-input-manifest",
                    root / "prepared", [],
                )
            finally:
                runner._base_validate_prior = old_validator
                runner._ACTIVE_ARGS = None
                for key, value in old_constants.items():
                    setattr(runner.base, key, value)
            self.assertEqual(len(result), 2)
            self.assertEqual(len(seen), 2)
            self.assertEqual(runner._source_counts["validated_prior_prediction_rows_total"], 2)

    def test_combined_prediction_cache_excludes_conflicts_and_requires_exact_full_text(self):
        cache, ambiguous = runner.base.build_historical_prediction_cache(
            [{"normalized_gec_input": "same full string", "normalized_gec_output": "same output",
              "non_normalized_gec_input": "raw", "non_normalized_gec_output": "raw output"}],
            [
                {"candidate_normalizer_output": "same full string", "candidate_gec_output": "same output"},
                {"candidate_normalizer_output": "conflicting full string", "candidate_gec_output": "one"},
                {"candidate_normalizer_output": "conflicting full string", "candidate_gec_output": "two"},
            ],
        )
        self.assertEqual(ambiguous, 1)
        self.assertIn("same full string", cache)
        self.assertNotIn("conflicting full string", cache)
        reuse = runner.base.historical_reuse_for_candidates([
            {"candidate_name": "candidate", "sample_id": "1", "candidate_normalizer_output": "same full string"},
            {"candidate_name": "candidate", "sample_id": "2", "candidate_normalizer_output": "same full string "},
        ], cache)
        self.assertEqual(set(reuse), {("candidate", "1")})

    def test_deterministic_candidate_parquet_writer_repeats_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [{"candidate_name": "a", "sample_id": "1", "candidate_normalizer_output": "frozen"}]
            first = generator._write_parquet_deterministic(rows, root / "first.parquet")
            second = generator._write_parquet_deterministic(rows, root / "second.parquet")
            self.assertEqual(first, second)

    def test_candidate_ranking_uses_mapping_count_after_exact_metric_ties(self):
        metrics = {
            "more": {"f0_5": .7, "precision": .8, "err": 20, "recall": .6, "sentence_exact_rate": .2},
            "fewer": {"f0_5": .7, "precision": .8, "err": 20, "recall": .6, "sentence_exact_rate": .2},
        }
        rows = {"more": {"candidate_complexity": 1}, "fewer": {"candidate_complexity": 1}}
        self.assertEqual(scorer.rank_candidates(metrics, rows, {"more": 8, "fewer": 2})[0], "fewer")

    def test_candidate_ranking_uses_simpler_config_after_mapping_count_tie(self):
        metrics = {
            "complex": {"f0_5": .7, "precision": .8, "err": 20, "recall": .6, "sentence_exact_rate": .2},
            "simple": {"f0_5": .7, "precision": .8, "err": 20, "recall": .6, "sentence_exact_rate": .2},
        }
        rows = {"complex": {"candidate_complexity": 2}, "simple": {"candidate_complexity": 1}}
        self.assertEqual(scorer.rank_candidates(metrics, rows, {"complex": 3, "simple": 3})[0], "simple")

    def test_companion_notebook_is_gpu_only_and_does_not_run_normalizer(self):
        manifest = {
            "candidate_artifact_sha256": "b" * 64,
            "reuse_projection": {"expected_stage3_forward_sentence_inputs": 10},
        }
        notebook = packager._notebook("a" * 64, manifest)
        source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
        self.assertIn("torch.cuda.is_available()", source)
        self.assertIn("EXPECTED_STAGE3_FORWARD_SENTENCE_INPUTS = 10", source)
        self.assertIn("curated_sweep_runner.py", source)
        self.assertNotIn("app.services.normalizer", source)
        self.assertIn("/content/drive/MyDrive/FILLY_GEC/curated_mapping_sweep_8199", source)

    def test_overfit_audit_uses_hash_bound_mapping_review_evidence(self):
        rows = analysis._overfit_audit(
            {"abbreviation": [{"noisy_form": "lht", "canonical_form": "lahat"}]},
            [{"category": "ABBREVIATION", "noisy_form": "lht", "direct_reference_support": "29/29",
              "unique_contexts": 29, "conflicting_reference_targets": 0,
              "ambiguity_assessment": "No ambiguity found.", "runtime_vocabulary_collision": False,
              "existing_curated_mapping_collision": False}],
            "c" * 64,
        )
        self.assertEqual(rows[0]["support"], 29)
        self.assertEqual(rows[0]["unique_contexts"], 29)
        self.assertTrue(rows[0]["repeated_across_multiple_sentences"])
        self.assertEqual(rows[0]["mapping_set_sha256"], "c" * 64)
        self.assertEqual(rows[0]["risk_flag"], "no automatic flag")


if __name__ == "__main__":
    unittest.main()
