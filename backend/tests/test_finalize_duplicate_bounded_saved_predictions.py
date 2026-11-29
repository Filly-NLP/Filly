from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
import sys

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))
from scripts import finalize_duplicate_bounded_saved_predictions as finalizer


def _signature(checkpoint_sha: str) -> dict:
    return {
        "sha256": checkpoint_sha,
        "stage": "stage3",
        "selected_best": True,
        "model_id": "jcblaise/roberta-tagalog-large",
        "model_revision": "acb6b204dfb1afdd7476eae5da234cbcf8899846",
        "label_vocab_size": 1913,
        "label_vocab_sha256": "f9f585732da3bf7a9a8206ebf0a7edfde48068cef3364967795692ca99cf7664",
        "vocabulary_support_scope": "fixture",
        "transformers_version": "5.16.1",
        "decoder": {"iterations": 5, "additional_keep_confidence": 0.2, "minimum_error_probability": 0.5},
    }


def test_signature_pair_checks_both_pinned_checkpoint_hashes_and_contract() -> None:
    signatures = {
        "parent": _signature(finalizer.focused.EXPECTED_PARENT_SHA256),
        "candidate": _signature(finalizer.focused.EXPECTED_CANDIDATE_SHA256),
    }
    parent, candidate = finalizer.validate_signatures(signatures)
    assert parent["sha256"] == finalizer.focused.EXPECTED_PARENT_SHA256
    assert candidate["sha256"] == finalizer.focused.EXPECTED_CANDIDATE_SHA256

    signatures["candidate"]["decoder"] = {"iterations": 4}
    with pytest.raises(ValueError, match="differ for decoder"):
        finalizer.validate_signatures(signatures)


def test_saved_trace_reader_requires_five_passes_and_expected_sha(tmp_path: Path) -> None:
    path = tmp_path / "saved.jsonl"
    rows = [
        {
            "checkpoint_sha256": finalizer.focused.EXPECTED_PARENT_SHA256,
            "case_id": str(index),
            "passes": [{"output_text": "same"} for _ in range(5)],
        }
        for index in range(120)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    loaded = finalizer._read_prediction_trace(path, finalizer.focused.EXPECTED_PARENT_SHA256)
    assert len(loaded) == 120
    assert all(len(row["passes"]) == 5 for row in loaded)
    assert "checkpoint_sha256" not in loaded[0]

    rows[3]["checkpoint_sha256"] = "0" * 64
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected checkpoint SHA"):
        finalizer._read_prediction_trace(path, finalizer.focused.EXPECTED_PARENT_SHA256)


def test_saved_trace_finalizer_builds_report_without_model_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parent_sha = finalizer.focused.EXPECTED_PARENT_SHA256
    candidate_sha = finalizer.focused.EXPECTED_CANDIDATE_SHA256
    cases: list[dict] = []
    for index in range(100):
        token = "ang" if index < 50 else "qaw"
        stratum = (
            "interior_function", "interior_content", "initial_function",
            "initial_content", "punctuation_function", "final_content",
        )[index % 6]
        target_class = "function" if index % 2 == 0 else "content"
        source, target = f"{token} {token} bahay.", f"{token} bahay."
        cases.append({
            "case_id": f"positive-{index}", "case_type": "new_duplicate_corruption",
            "source_text": source, "target_text": target,
            "duplicate_source_span": {"text": token}, "target_class": target_class,
            "stratum": stratum, "length_bucket": "short", "sentence_token_count": 3,
            "punctuation_context": "none",
        })
    for index in range(10):
        text = "sa sa bahay." if index < 10 else "ito ay bahay."
        cases.append({
            "case_id": f"identity-repeat-{index}", "case_type": "identity_repeat",
            "source_text": text, "target_text": text, "target_class": "control",
            "stratum": "identity_repeat", "length_bucket": "short", "sentence_token_count": 3,
            "punctuation_context": "none",
        })
    # Replace the second ten controls with the frozen plain-identity label.
    cases.extend({
        "case_id": f"identity-plain-{index}", "case_type": "identity_plain",
        "source_text": "ito ay bahay.", "target_text": "ito ay bahay.", "target_class": "control",
        "stratum": "identity_plain", "length_bucket": "short", "sentence_token_count": 3,
        "punctuation_context": "none",
    } for index in range(10))

    parent_trace = []
    for case in cases:
        positive = case["case_type"] == "new_duplicate_corruption"
        output = case["target_text"]
        record = {
            "case_id": case["case_id"], "source_text": case["source_text"],
            "target_text": case["target_text"],
            "passes": [{"output_text": output} for _ in range(5)],
            "topk_focus": ([{"subword_piece_count": 1}, {"subword_piece_count": 1}] if positive else []),
        }
        parent_trace.append(record)

    out_dir = tmp_path / "results"
    out_dir.mkdir()
    snapshot_file = out_dir / "runner_source_snapshot_at_process_start.py"
    snapshot_file.write_text("# runner source fixture\n", encoding="utf-8")
    snapshot_manifest = {
        "snapshot_path": str(snapshot_file),
        "sha256": finalizer.focused._sha256(snapshot_file),
        "parent_checkpoint_sha256": parent_sha,
        "candidate_checkpoint_sha256": candidate_sha,
    }
    (out_dir / "runner_source_snapshot_at_process_start.json").write_text(
        json.dumps(snapshot_manifest), encoding="utf-8",
    )

    original_sha = finalizer.focused._sha256
    suite_file = tmp_path / "suite.jsonl"
    suite_file.write_text("fixture\n", encoding="utf-8")
    monkeypatch.setattr(finalizer.paired, "load_stress_cases", lambda *_args: cases)
    monkeypatch.setattr(finalizer.paired, "load_training_duplicate_counts", lambda *_args: Counter({"ang": 3}))
    monkeypatch.setattr(
        finalizer.focused, "_sha256",
        lambda path: finalizer.focused.EXPECTED_STRESS_SHA256
        if Path(path).resolve() == suite_file.resolve() else original_sha(path),
    )
    monkeypatch.setattr(finalizer.focused, "_historical_parent_comparison", lambda *_args: {
        "historical_trace_sha256": "0" * 64,
        "historical_checkpoint_sha256": parent_sha,
        "all_pass_outputs_identical": True,
        "by_pass": {str(i): {"matched_cases": 120, "total_cases": 120} for i in range(1, 6)},
        "difference_count": 0,
        "differences": [],
    })
    monkeypatch.setattr(finalizer.paired, "evaluator_code_fingerprint", lambda: {"fixture": {"sha256": "f" * 64}})
    monkeypatch.setattr(finalizer.focused, "_git_commit", lambda _path: "test-commit")

    parent_path = tmp_path / "parent.jsonl"
    candidate_path = tmp_path / "candidate.jsonl"
    parent_path.write_text("".join(json.dumps({"checkpoint_sha256": parent_sha, **row}) + "\n" for row in parent_trace), encoding="utf-8")
    candidate_path.write_text("".join(json.dumps({"checkpoint_sha256": candidate_sha, **row}) + "\n" for row in parent_trace), encoding="utf-8")
    signatures_path = tmp_path / "signatures.json"
    signatures_path.write_text(json.dumps({
        "parent": _signature(parent_sha), "candidate": _signature(candidate_sha),
    }), encoding="utf-8")
    adapter_path = Path(__file__).resolve()
    runtime_path = tmp_path / "runtime.json"
    runtime = {
        "device": "cpu", "cases_per_checkpoint": 8,
        "benchmark_strata": ["interior_function", "interior_content", "initial_function", "initial_content", "punctuation_function", "final_content", "identity_repeat", "identity_plain"],
        "candidate_load_seconds": 1.0, "candidate_benchmark_seconds": 0.8,
        "candidate_mean_case_seconds": 0.1, "candidate_full_inference_seconds": 12.0,
        "projected_total_seconds_including_loads": 100.0,
        "candidate_forward_calls": 600,
        "candidate_eval_verified": True, "candidate_inference_mode_verified": True,
        "candidate_checkpoint_loaded_once": True,
        "adapter_provenance": {
            "name": "temporary fixture adapter", "path": str(adapter_path),
            "sha256": original_sha(adapter_path),
        },
    }
    runtime_path.write_text(json.dumps(runtime), encoding="utf-8")
    (out_dir / "parent_run_timing.json").write_text(json.dumps({
        "parent_checkpoint_sha256": parent_sha,
        "candidate_checkpoint_sha256": candidate_sha,
        "benchmark_case_count": 8,
        "benchmark_seconds_rounded": 11.9,
        "parent_inference_seconds_approx_from_prediction_file_window": 203.0,
        "process_start_to_last_write_seconds_approx": 243.0,
        "timing_basis": "fixture rounded process window",
    }), encoding="utf-8")

    result = finalizer.finalize_saved_predictions(
        parent_predictions_path=parent_path,
        candidate_predictions_path=candidate_path,
        signatures_path=signatures_path,
        runtime_path=runtime_path,
        output_dir=out_dir,
        report_path=tmp_path / "report.md",
        stress_cases_path=suite_file,
        stress_manifest_path=tmp_path / "manifest.json",
        training_distribution_path=tmp_path / "training.csv",
        historical_parent_predictions_path=tmp_path / "history.jsonl",
        historical_parent_facts_path=tmp_path / "history.json",
    )

    report_text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert result["inference_settings"]["device"] == "cpu"
    assert result["runtime_source_provenance"]["parent_loaded_runner_snapshot"]["sha256"] == snapshot_manifest["sha256"]
    assert result["runtime_source_provenance"]["candidate_adapter"]["sha256"] == original_sha(adapter_path)
    assert "device `cpu`" in report_text
    assert "temporary fixture adapter" in json.dumps(result["evaluator_code_fingerprint"])
    assert result["parent_metrics"]["by_pass"]["1"]["duplicate_corruptions"]["exact_matches"] == 100
    comparison_rows = list(csv.DictReader((out_dir / "duplicate_parent_candidate_comparison.csv").open(encoding="utf-8-sig", newline="")))
    assert len(comparison_rows) == 100
    improvement_rows = list(csv.DictReader((out_dir / "duplicate_improvements.csv").open(encoding="utf-8-sig", newline="")))
    assert improvement_rows == []
    assert "classification" in (out_dir / "duplicate_improvements.csv").read_text(encoding="utf-8-sig").splitlines()[0]
    assert "Representative Pass-5 regressions" in report_text
    assert "Representative candidate failures remaining after Pass 5" in report_text
