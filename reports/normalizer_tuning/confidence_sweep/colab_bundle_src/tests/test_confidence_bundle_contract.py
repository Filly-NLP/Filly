import importlib.util
import json
import hashlib
import sys
import unittest
from pathlib import Path
import tempfile
import zipfile


SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import inference_runner  # noqa: E402
import common_source_scorer  # noqa: E402
import confidence_outcome_analysis  # noqa: E402

_package_path = SRC.parent / "package_confidence_sweep_bundle.py"
_package_spec = importlib.util.spec_from_file_location("confidence_bundle_package", _package_path)
confidence_bundle_package = importlib.util.module_from_spec(_package_spec)
_package_spec.loader.exec_module(confidence_bundle_package)


class ConfidenceBundleContractTests(unittest.TestCase):
    def test_colab_runner_never_imports_or_runs_the_normalizer(self):
        source = (SRC / "inference_runner.py").read_text(encoding="utf-8")
        self.assertNotIn("from app.services.normalizer", source)
        self.assertNotIn("import app.services.normalizer", source)
        self.assertIn("CUDA GPU is required", source)
        self.assertIn("PRIOR_CANDIDATE_OUTPUT_SHA256", source)

    def test_historical_and_prior_cache_union_excludes_any_conflict(self):
        historical = [{
            "normalized_gec_input": "exact full text",
            "normalized_gec_output": "corrected",
            "non_normalized_gec_input": "raw",
            "non_normalized_gec_output": "raw corrected",
        }]
        prior = [
            {"candidate_normalizer_output": "exact full text", "candidate_gec_output": "corrected"},
            {"candidate_normalizer_output": "conflict", "candidate_gec_output": "first"},
            {"candidate_normalizer_output": "conflict", "candidate_gec_output": "second"},
        ]
        cache, ambiguous = inference_runner.build_historical_prediction_cache(historical, prior)
        self.assertEqual(ambiguous, 1)
        self.assertEqual(cache["exact full text"], {
            "output": "corrected",
            "conditions": ("NORMALIZED_GEC", "PRIOR_CANDIDATE_INFERENCE"),
        })
        self.assertNotIn("conflict", cache)

    def test_reuse_requires_exact_full_input_string(self):
        cache = {"same full sentence": {"output": "prediction", "conditions": ("PRIOR_CANDIDATE_INFERENCE",)}}
        rows = [
            {"candidate_name": "a", "sample_id": "1", "candidate_normalizer_output": "same full sentence"},
            {"candidate_name": "a", "sample_id": "2", "candidate_normalizer_output": "same full sentence "},
        ]
        reuse = inference_runner.historical_reuse_for_candidates(rows, cache)
        self.assertEqual(set(reuse), {("a", "1")})

    def test_candidate_complexity_breaks_only_later_ties(self):
        metrics = {
            "candidate_anchor_short_lt5_ed1": {"f0_5": 0.7, "precision": 0.7, "err": 40, "recall": 0.7, "sentence_exact_rate": 0.3},
            "simple": {"f0_5": 0.7, "precision": 0.7, "err": 40, "recall": 0.7, "sentence_exact_rate": 0.3},
        }
        rows = {
            "candidate_anchor_short_lt5_ed1": {"candidate_complexity": 0, "candidate_config_json": "{}"},
            "simple": {"candidate_complexity": 1, "candidate_config_json": "{\"margin\":1}"},
        }
        self.assertEqual(
            common_source_scorer.rank_candidates(metrics, rows, {"candidate_anchor_short_lt5_ed1": 5, "simple": 5}),
            ["candidate_anchor_short_lt5_ed1", "simple"],
        )

    def test_tradeoff_report_includes_aggregate_and_noise_metrics(self):
        anchor = {"tp": 10, "fp": 8, "fn": 4, "precision": .55, "recall": .71, "f0_5": .57, "err": 20, "sentence_exact_rate": .3}
        candidate = {"tp": 9, "fp": 5, "fn": 5, "precision": .64, "recall": .64, "f0_5": .64, "err": 25, "sentence_exact_rate": .31}
        aggregate = {"candidate_anchor_short_lt5_ed1": anchor, "candidate_confidence_weak": candidate,
                     "GEC-only": anchor, "Old Norm": anchor}
        noise = []
        for branch, stats in (("candidate_anchor_short_lt5_ed1", anchor), ("candidate_confidence_weak", candidate)):
            for category in common_source_scorer.CATEGORIES:
                noise.append({"branch": branch, "noise_type": category, **stats})
        overall, grouped = common_source_scorer.confidence_tradeoffs_vs_anchor(aggregate, noise)
        self.assertEqual(overall[0]["fp_removed"], 3)
        self.assertEqual(overall[0]["tp_lost"], 1)
        self.assertEqual(overall[0]["fn_added"], 1)
        self.assertEqual(len(grouped), 3)

    def test_clean_start_notebook_uses_unique_workspace_and_is_deterministic(self):
        digest = "a" * 64
        first = confidence_bundle_package.companion_notebook(digest)
        second = confidence_bundle_package.companion_notebook(digest)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        code = "\n".join("".join(cell.get("source", [])) for cell in first["cells"])
        self.assertIn("tempfile.mkdtemp", code)
        self.assertNotIn("WORK.mkdir(parents=True, exist_ok=True)", code)
        self.assertIn("--prior-candidate-output-manifest", code)
        self.assertIn("torch.cuda.is_available()", code)
        self.assertNotIn("app.services.normalizer", code)

    def test_notebook_setup_extracts_into_a_fresh_mocked_workspace(self):
        with tempfile.TemporaryDirectory(prefix="confidence_clean_start_test_") as temporary:
            root = Path(temporary)
            drive_root = root / "drive"
            drive_root.mkdir()
            payload = b"frozen bundle member"
            member = {"path": "payload.txt", "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            manifest = {"bundle_files": [member], "candidate_artifact_sha256": "b" * 64}
            bundle = drive_root / "test_bundle.zip"
            with zipfile.ZipFile(bundle, "w") as archive:
                archive.writestr("payload.txt", payload)
                archive.writestr("bundle_file_manifest.json", json.dumps(manifest))
            bundle_sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
            checkpoint = root / "epoch_002.pt"
            checkpoint.write_bytes(b"test checkpoint")
            checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            notebook = confidence_bundle_package.companion_notebook("a" * 64)
            source = "".join(notebook["cells"][2]["source"])
            source = source.replace("from google.colab import drive\n", "")
            source = source.replace("drive.mount('/content/drive')\n", "")
            source = source.replace("from packaging.version import Version\n", "")
            source = source.replace("import torch, transformers, pyarrow, numpy\n", "")
            source = "\n".join(
                line for line in source.splitlines()
                if not any(token in line for token in (
                    "assert torch.cuda", "assert Version(", "assert transformers.",
                    "assert pyarrow.", "assert numpy.", "print('GPU:'",
                ))
            )
            source = source.split("from huggingface_hub import snapshot_download", 1)[0]
            source = source.replace("DRIVE_ROOT = Path('/content/drive/MyDrive/FILLY_GEC/normalizer_confidence_sweep_8199')",
                                    f"DRIVE_ROOT = Path({str(drive_root)!r})")
            source = source.replace("BUNDLE_ZIP = DRIVE_ROOT / 'filly_normalizer_confidence_sweep_8199_aaaaaaaaaaaa_bundle.zip'",
                                    f"BUNDLE_ZIP = Path({str(bundle)!r})")
            source = source.replace("EXPECTED_BUNDLE_SHA256 = '" + "a" * 64 + "'",
                                    f"EXPECTED_BUNDLE_SHA256 = {bundle_sha!r}")
            source = source.replace("EXPECTED_CHECKPOINT_SHA256 = '" + "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449" + "'",
                                    f"EXPECTED_CHECKPOINT_SHA256 = {checkpoint_sha!r}")
            source = source.replace("CHECKPOINT = Path('/content/drive/MyDrive/FILLY_GEC/runs/stage3_train_v2/stage3_train_v2_20261123T054508Z_6c3a645b/training/stage3_train_v2_20261123T054508Z_6c3a645b/epoch_002.pt')",
                                    f"CHECKPOINT = Path({str(checkpoint)!r})")
            namespace = {}
            exec(compile(source, "mocked-confidence-notebook-setup", "exec"), namespace)
            work = namespace["WORK"]
            self.assertTrue(work.is_dir())
            self.assertTrue((work / "payload.txt").is_file())
            self.assertFalse((work / "stale_marker").exists())
            self.assertFalse((drive_root / "results" / ("b" * 12)).exists())

    def test_sentence_outcome_join_is_candidate_sample_exact_and_cautious(self):
        events = [{
            "candidate_name": "candidate_confidence_weak", "sample_id": "s1",
            "primary_noise_type": "SLANG", "dld_margin": "1",
            "decision_reason": "confidence_margin", "candidate_count": "2",
        }]
        predictions = {
            ("candidate_confidence_weak", "s1"): {
                "non_normalized_input": "same", "grammar_target": "same",
                "candidate_gec_output": "same", "primary_noise_type": "SLANG",
            }
        }
        result = confidence_outcome_analysis.analyze(events, predictions)
        self.assertEqual(result[0]["dld_margin_bucket"], "1")
        self.assertEqual(result[0]["selected_action"], "keep")
        self.assertEqual(result[0]["decision_reason"], "confidence_margin")
        self.assertEqual(result[0]["candidate_availability"], "multiple")
        self.assertEqual(result[0]["unchanged"], 1)
        self.assertIn("Sentence-level association only", result[0]["interpretation"])
        with self.assertRaisesRegex(ValueError, "No candidate prediction"):
            confidence_outcome_analysis.analyze(events, {})
        self.assertEqual(confidence_outcome_analysis.margin_bucket({"candidate_count": "0"}), "no_candidate")
        self.assertEqual(confidence_outcome_analysis.margin_bucket({"candidate_count": "1"}), "single_candidate")

    def test_deterministic_zip_writer_repeats_identical_bundle_bytes(self):
        import tempfile

        package = confidence_bundle_package
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            hashes = []
            for index in (1, 2):
                stage = root / f"stage-{index}"
                stage.mkdir()
                (stage / "payload.txt").write_text("frozen", encoding="utf-8")
                zip_path = root / f"bundle-{index}.zip"
                package._write_deterministic_zip(zip_path, stage, {"bundle_files": []})
                hashes.append(package.sha256(zip_path))
            self.assertEqual(hashes[0], hashes[1])


if __name__ == "__main__":
    unittest.main()
