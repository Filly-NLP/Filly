import hashlib
import ast
import builtins
import json
import tempfile
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import inference_runner
import common_source_scorer as scorer
from bundle_integrity import verify_bundle_sha


def fixture_rows():
    prepared, candidate_rows = [], []
    for i in range(8199):
        sample_id = f"sample-{i:04d}"
        category = ("SLANG", "ABBREVIATION", "SPELLING_VARIATION")[i // 2733]
        prepared.append({
            "sample_id": sample_id, "canonical_test_row_id": f"parent-{i:04d}",
            "primary_noise_type": category, "non_normalized_input": "teh", "grammar_target": "the",
        })
        candidate_rows.append({
            "sample_id": sample_id, "canonical_test_row_id": f"parent-{i:04d}",
            "primary_noise_type": category, "non_normalized_input": "teh", "grammar_target": "the",
            "candidate_name": "candidate_demo", "candidate_config_json": '{"max_edit_distance": 2}',
            "candidate_normalizer_output": "teh",
        })
    return prepared, candidate_rows


class TuningWorkflowTests(unittest.TestCase):
    def test_candidate_loader_preserves_ids_sources_targets_and_order(self):
        prepared, candidates = fixture_rows()
        order_hash = hashlib.sha256("".join(row["sample_id"] + "\n" for row in prepared).encode()).hexdigest()
        manifest = {
            "input_prepared_challenge_sha256": inference_runner.CHALLENGE_INPUT_SHA256,
            "sample_id_order_sha256": order_hash, "candidate_order": ["candidate_demo"],
            "candidate_count": 1, "rows_per_candidate": 8199,
        }
        self.assertTrue(inference_runner.validate_candidate_rows(
            prepared, candidates, manifest, "candidate-sha", inference_runner.CHALLENGE_INPUT_SHA256
        ))
        broken = [dict(row) for row in candidates]
        broken[0]["grammar_target"] = "tampered"
        with self.assertRaisesRegex(ValueError, "grammar_target"):
            inference_runner.validate_candidate_rows(
                prepared, broken, manifest, "candidate-sha", inference_runner.CHALLENGE_INPUT_SHA256
            )

    def test_all_branches_score_from_original_source_and_share_e_before(self):
        prepared, candidates = fixture_rows()
        old = [{
            "sample_id": row["sample_id"], "non_normalized_input": row["non_normalized_input"],
            "grammar_target": row["grammar_target"], "primary_noise_type": row["primary_noise_type"],
            "non_normalized_gec_output": "the", "normalized_gec_output": "the",
        } for row in prepared]
        outputs = [{**row, "candidate_gec_output": "the", "candidate_gec_error": None} for row in candidates]
        _, _, by_candidate = scorer._validate_rows(prepared, old, outputs)
        branches = scorer._branch_rows(
            {row["sample_id"]: row for row in prepared},
            {row["sample_id"]: row for row in old}, by_candidate,
        )
        e_before = {branch: {row["e_before"] for row in rows.values()} for branch, rows in branches.items()}
        self.assertEqual(e_before, {"GEC-only": {1}, "Old Norm": {1}, "candidate_demo": {1}})
        self.assertEqual(branches["candidate_demo"]["sample-0000"]["prediction"], "the")

    def test_canonical_scorer_hash_and_baseline_contract_are_frozen(self):
        scorer_path = SRC / "filly_gec" / "evaluation" / "edit_metrics.py"
        digest = hashlib.sha256(scorer_path.read_bytes()).hexdigest()
        self.assertEqual(digest, scorer.CANONICAL_SCORER_SHA256)
        self.assertEqual(scorer.OLD_INFERENCE_SHA256, "1db04d7a21a4b745dcb19a94944d2a4efd91b64562347088cf08326f98be0c54")

    def test_mcnemar_and_bootstrap_are_paired_and_deterministic(self):
        first = [{"exact": True}, {"exact": False}]
        second = [{"exact": False}, {"exact": True}]
        result = scorer.exact_mcnemar(first, second)
        self.assertEqual(result["first_only_exact"], 1)
        self.assertEqual(result["second_only_exact"], 1)
        self.assertEqual(result["exact_mcnemar_p_two_sided"], "1.00000000E+00")
        rows = []
        for i in range(8199):
            rows.append({"primary_noise_type": ("SLANG", "ABBREVIATION", "SPELLING_VARIATION")[i // 2733],
                         "tp": 1, "fp": 0, "fn": 0, "e_before": 1, "e_after": 0, "exact": True})
        bootstrap_a = scorer.paired_bootstrap(rows, rows, reps=100, seed=42)
        bootstrap_b = scorer.paired_bootstrap(rows, rows, reps=100, seed=42)
        self.assertEqual(bootstrap_a, bootstrap_b)
        self.assertEqual(bootstrap_a["f0_5"], {"low": 0.0, "high": 0.0})

    def test_colab_runner_has_no_normalizer_execution_import(self):
        source = (SRC / "inference_runner.py").read_text(encoding="utf-8")
        self.assertNotIn("from app.services.normalizer", source)
        self.assertNotIn("import app.services.normalizer", source)
        self.assertIn('candidate["candidate_normalizer_output"]', source)
        self.assertIn('"normalizer_invoked": False', source)

    def test_deduplicated_prediction_maps_back_to_each_candidate_identity(self):
        key = "shared-sentence-hash"
        candidates = [
            {"candidate_name": "candidate_a", "sample_id": "sample-1", "candidate_normalizer_output": "same", "grammar_target": "normalized"},
            {"candidate_name": "candidate_b", "sample_id": "sample-1", "candidate_normalizer_output": "same", "grammar_target": "normalized"},
        ]
        sentence = SimpleNamespace(text="same")
        layout = SimpleNamespace(sentences=[sentence], gaps=[""])
        layouts = {(row["candidate_name"], row["sample_id"]): layout for row in candidates}
        row_sentences = {(row["candidate_name"], row["sample_id"]): [key] for row in candidates}
        restored = inference_runner.reconstruct_candidate_predictions(
            candidates, layouts, row_sentences, {key: {"output": "normalized", "error": None}},
            lambda texts, _gaps: " ".join(texts),
        )
        self.assertEqual([(row["candidate_name"], row["sample_id"]) for row in restored],
                         [("candidate_a", "sample-1"), ("candidate_b", "sample-1")])
        self.assertEqual([row["candidate_gec_output"] for row in restored], ["normalized", "normalized"])

    def test_historical_cache_reuses_only_unambiguous_exact_full_inputs(self):
        old_rows = [
            {"normalized_gec_input": "same", "normalized_gec_output": "out",
             "non_normalized_gec_input": "raw", "non_normalized_gec_output": "raw out"},
            {"normalized_gec_input": "same", "normalized_gec_output": "out",
             "non_normalized_gec_input": "other raw", "non_normalized_gec_output": "other out"},
            {"normalized_gec_input": "conflict", "normalized_gec_output": "one",
             "non_normalized_gec_input": "conflict", "non_normalized_gec_output": "two"},
        ]
        cache, ambiguous = inference_runner.build_historical_prediction_cache(old_rows)
        self.assertEqual(ambiguous, 1)
        self.assertEqual(cache["same"], {"output": "out", "conditions": ("NORMALIZED_GEC",)})
        self.assertNotIn("conflict", cache)
        candidates = [
            {"candidate_name": "a", "sample_id": "1", "candidate_normalizer_output": "same"},
            {"candidate_name": "a", "sample_id": "2", "candidate_normalizer_output": "conflict"},
            {"candidate_name": "a", "sample_id": "3", "candidate_normalizer_output": "unknown"},
        ]
        reused = inference_runner.historical_reuse_for_candidates(candidates, cache)
        self.assertEqual(set(reused), {("a", "1")})

    def test_row_output_keeps_gold_tags_parent_metadata_and_exactness(self):
        candidate = {
            "sample_id": "s1", "canonical_test_row_id": "p1", "candidate_name": "demo",
            "primary_noise_type": "SLANG", "non_normalized_input": "raw", "grammar_target": "gold",
            "candidate_normalizer_output": "norm", "candidate_gec_output": "gold",
            "candidate_gec_error": None, "candidate_gec_reused_historically": True,
            "candidate_gec_reuse_condition": "NORMALIZED_GEC", "sentence_exact": True,
            "expected_gec_tags_json": '["VERB:TENSE"]', "gold_gec_edits_json": '[{}]',
            "gec_edit_spans_json": '[]', "gec_edit_count": 1,
            "gold_normalization_edits_json": '[{"kind":"norm"}]',
        }
        prepared = {
            "parent_geg_tag": "VERB:TENSE", "parent_geg_tags_json": '["VERB:TENSE"]',
            "parent_correction_tags_json": '["VERB:TENSE"]',
            "parent_error_families_json": '["VERB"]',
        }
        output = inference_runner.candidate_output_record(candidate, {"checkpoint_sha256": "abc"}, prepared)
        for key in ("expected_gec_tags_json", "gold_gec_edits_json", "gec_edit_spans_json",
                    "gec_edit_count", "gold_normalization_edits_json", "parent_geg_tag",
                    "parent_geg_tags_json", "parent_correction_tags_json", "parent_error_families_json"):
            self.assertIn(key, output)
        self.assertEqual(output["expected_gec_tags_json"], '["VERB:TENSE"]')
        self.assertEqual(output["parent_geg_tag"], "VERB:TENSE")
        self.assertTrue(output["sentence_exact"])
        self.assertFalse(output["aligned_tag_analysis_supported"])
        self.assertIn("unsupported", output["tag_analysis_note"])

    def test_frozen_artifacts_reuse_exact_historical_candidate_inputs(self):
        bundle_root = SRC
        candidates_path = bundle_root / "candidate_normalizer_inputs.parquet"
        prepared_path = bundle_root / "prepared_challenge.parquet"
        old_path = bundle_root / "old_inference_outputs.parquet"
        candidate_manifest_path = bundle_root / "candidate_normalizer_manifest.json"
        old_manifest_path = bundle_root / "old_inference_manifest.json"
        if not all(path.is_file() for path in (candidates_path, prepared_path, old_path,
                                                candidate_manifest_path, old_manifest_path)):
            self.skipTest("frozen Parquet fixtures are available in the built bundle, not the source tree")
        prepared, candidates, _, _, _ = inference_runner._candidate_rows(
            candidates_path, candidate_manifest_path, prepared_path
        )
        old_rows = inference_runner._validate_old_inference(old_path, old_manifest_path, prepared)
        history_cache, ambiguous = inference_runner.build_historical_prediction_cache(old_rows)
        reused = inference_runner.historical_reuse_for_candidates(candidates, history_cache)
        self.assertEqual(ambiguous, 0)
        self.assertEqual(len(reused), 30161)
        self.assertEqual(Counter(key[0] for key in reused), {
            "candidate_current": 8199, "candidate_short_lt3_ed1": 8002,
            "candidate_short_gate": 7405, "candidate_short_lt5_ed1": 6555,
        })
        active = [row for row in candidates if (row["candidate_name"], row["sample_id"]) not in reused]
        self.assertEqual(len({row["candidate_normalizer_output"] for row in candidates}), 10935)
        self.assertEqual(len({row["candidate_normalizer_output"] for row in active}), 1930)
        output = inference_runner.candidate_output_record(
            {**candidates[0], "candidate_gec_output": "x", "candidate_gec_error": None,
             "candidate_gec_reused_historically": True, "candidate_gec_reuse_condition": "NORMALIZED_GEC",
             "sentence_exact": False}, {}, prepared[0]
        )
        for tag_field in ("expected_gec_tags_json", "gold_gec_edits_json", "gec_edit_spans_json",
                          "gec_edit_count", "gold_normalization_edits_json", "parent_geg_tags_json",
                          "parent_correction_tags_json", "parent_error_families_json"):
            self.assertIn(tag_field, output)

    def test_bundle_hash_prompt_and_companion_pin_modes(self):
        expected = "a" * 64
        self.assertEqual(verify_bundle_sha(expected, None, prompt=lambda _text: expected), expected)
        self.assertEqual(verify_bundle_sha(expected, expected), expected)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify_bundle_sha(expected, "b" * 64)
        with self.assertRaisesRegex(ValueError, "64 hexadecimal"):
            verify_bundle_sha(expected, "short")

    def test_candidate_selection_obeys_primary_and_tie_breaker_order(self):
        def metric(f05=.8, precision=.8, err=.5, recall=.9, exact=.9):
            return {"f0_5": f05, "precision": precision, "err": err,
                    "recall": recall, "sentence_exact_rate": exact}
        metrics = {
            "primary": metric(f05=.9, precision=.1, err=.1, recall=.1, exact=.1),
            "prec_low": metric(precision=.7, err=.9),
            "prec_high": metric(precision=.9, err=.1),
            "err_low": metric(err=.2, recall=1.0, exact=1.0),
            "err_high": metric(err=.5, recall=.1, exact=.1),
            "recall_low": metric(err=.5, recall=.8, exact=1.0),
            "recall_high": metric(err=.5, recall=.9, exact=.1),
            "exact_high": metric(err=.5, recall=.9, exact=.9),
            "few_transform": metric(err=.5, recall=.9, exact=.9),
            "config_many": metric(err=.5, recall=.9, exact=.9),
            "config_simple": metric(err=.5, recall=.9, exact=.9),
            "name_b": metric(err=.5, recall=.9, exact=.9),
            "name_a": metric(err=.5, recall=.9, exact=.9),
        }
        configs = {name: {"candidate_config_json": '{"a":1,"b":2,"c":3}'} for name in metrics}
        configs["config_many"] = {"candidate_config_json": '{"a":1,"b":2}'}
        configs["config_simple"] = {"candidate_config_json": '{"a":1}'}
        configs["name_a"] = configs["name_b"] = {"candidate_config_json": '{"a":1}'}
        changes = {name: 5 for name in metrics}
        changes["few_transform"] = 0
        changes["config_many"] = changes["config_simple"] = 1
        changes["name_a"] = changes["name_b"] = 1
        ordered = scorer.rank_candidates(metrics, configs, changes)
        self.assertEqual(ordered, ["primary", "prec_high", "few_transform", "config_simple", "name_a", "name_b",
                                   "config_many", "exact_high", "recall_high", "recall_low", "err_high",
                                   "err_low", "prec_low"])

    def test_noise_type_grouping_keeps_each_primary_category_separate(self):
        counts = [
            ("SLANG", 1, 0, 0, 1, 0, True),
            ("ABBREVIATION", 0, 1, 1, 1, 2, False),
            ("SPELLING_VARIATION", 1, 1, 0, 2, 1, True),
        ]
        branches = {"candidate_demo": {f"sample-{i}": {
            "primary_noise_type": category, "tp": tp, "fp": fp, "fn": fn,
            "e_before": before, "e_after": after, "exact": exact,
        } for i, (category, tp, fp, fn, before, after, exact) in enumerate(counts)}}
        grouped = scorer.group_noise_type_metrics(branches)
        self.assertEqual([row["noise_type"] for row in grouped], ["SLANG", "ABBREVIATION", "SPELLING_VARIATION"])
        self.assertEqual([row["support"] for row in grouped], [1, 1, 1])
        self.assertEqual((grouped[0]["tp"], grouped[0]["fp"], grouped[0]["fn"]), (1, 0, 0))
        self.assertEqual((grouped[1]["tp"], grouped[1]["fp"], grouped[1]["fn"]), (0, 1, 1))
        self.assertEqual((grouped[2]["tp"], grouped[2]["fp"], grouped[2]["fn"]), (1, 1, 0))

    def test_both_notebook_hash_modes_are_runnable(self):
        embedded = SRC / "FILLY_NORMALIZER_8199_TUNING.ipynb"
        companion = SRC.parent / "FILLY_NORMALIZER_8199_TUNING.ipynb"
        if not embedded.is_file() or not companion.is_file():
            self.skipTest("generated bundle notebooks are not present in the source-only test tree")
        embedded_nb = json.loads(embedded.read_text(encoding="utf-8"))
        companion_nb = json.loads(companion.read_text(encoding="utf-8"))
        embedded_code = "".join(embedded_nb["cells"][2]["source"])
        companion_code = "".join(companion_nb["cells"][2]["source"])
        self.assertIn("EXPECTED_BUNDLE_SHA256 = None", embedded_code)
        self.assertIn("input('Paste the published bundle ZIP SHA-256", embedded_code)
        digest_line = (SRC.parent / "filly_normalizer_8199_gec_only_colab_bundle.zip.sha256").read_text(encoding="ascii")
        expected_digest = digest_line.split()[0]
        self.assertIn(repr(expected_digest), companion_code)
        tree = ast.parse(embedded_code)
        checker = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "verify_bundle_sha")
        mocked_builtins = dict(vars(builtins))
        mocked_builtins["input"] = lambda _prompt: expected_digest
        namespace = {"__builtins__": mocked_builtins}
        exec(compile(ast.Module(body=[checker], type_ignores=[]), "notebook-hash-check", "exec"), namespace)
        verify = namespace["verify_bundle_sha"]
        self.assertEqual(verify(expected_digest, None), expected_digest)
        self.assertEqual(verify(expected_digest, expected_digest), expected_digest)

    def test_embedded_notebook_clean_start_with_mocked_drive_and_checkpoint(self):
        notebook_path = SRC / "FILLY_NORMALIZER_8199_TUNING.ipynb"
        bundle_path = SRC.parent / "filly_normalizer_8199_gec_only_colab_bundle.zip"
        if not notebook_path.is_file() or not bundle_path.is_file():
            self.skipTest("generated notebook and adjacent ZIP are unavailable in the source-only test tree")
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        source = "".join(notebook["cells"][2]["source"])
        source = source.replace("from google.colab import drive\n", "")
        source = source.replace("drive.mount('/content/drive')\n", "")
        source = source.split("import torch, transformers, pyarrow, numpy\n", 1)[0]
        with tempfile.TemporaryDirectory(prefix="filly_mock_colab_") as temp:
            temp_path = Path(temp)
            work_path = temp_path / "mock_colab_work"
            work_path.mkdir()
            (work_path / "stale_marker").write_text("stale", encoding="utf-8")
            checkpoint = temp_path / "fake_epoch_002.pt"
            checkpoint.write_bytes(b"small test checkpoint")
            checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            source = source.replace("DRIVE_ROOT = Path('/content/drive/MyDrive/FILLY_GEC/normalizer_tuning_8199')",
                                    f"DRIVE_ROOT = Path({str(bundle_path.parent)!r})")
            source = source.replace("CHECKPOINT = Path('/content/drive/MyDrive/FILLY_GEC/runs/stage3_train_v2/stage3_train_v2_20261123T054508Z_6c3a645b/training/stage3_train_v2_20261123T054508Z_6c3a645b/epoch_002.pt')",
                                    f"CHECKPOINT = Path({str(checkpoint)!r})")
            source = source.replace("WORK = Path('/content/filly_normalizer_tuning')", f"WORK = Path({str(work_path)!r})")
            source = source.replace("EXPECTED_CHECKPOINT_SHA256 = '90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449'",
                                    f"EXPECTED_CHECKPOINT_SHA256 = {checkpoint_sha!r}")
            source = source.replace("assert WORK.resolve().parent == Path('/content').resolve() and WORK.name == 'filly_normalizer_tuning', 'unexpected work directory; refusing stale extraction cleanup'",
                                    "assert WORK == Path(" + repr(str(work_path)) + "), 'unexpected mocked work directory'")
            isolated_builtins = dict(vars(builtins))
            isolated_builtins["input"] = lambda _prompt: hashlib.sha256(bundle_path.read_bytes()).hexdigest()
            namespace = {"__builtins__": isolated_builtins}
            exec(compile(source, "mocked-colab-setup", "exec"), namespace)
            self.assertFalse((work_path / "stale_marker").exists())
            self.assertTrue((work_path / "candidate_normalizer_inputs.parquet").is_file())
            self.assertTrue((work_path / "bundle_file_manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
