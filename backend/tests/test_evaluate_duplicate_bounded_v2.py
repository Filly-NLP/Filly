from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts import evaluate_duplicate_bounded_focused as focused
from scripts import evaluate_duplicate_bounded_v2 as v2
from scripts import evaluate_duplicate_candidate_adapter as adapter


def _write_json(path: Path, value: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_checkpoint_preflight_checks_both_size_and_sha(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = tmp_path / "candidate.pt"
    checkpoint.write_bytes(b"bounded candidate")
    monkeypatch.setattr(v2, "V2_SHA256", hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    monkeypatch.setattr(v2, "V2_SIZE_BYTES", checkpoint.stat().st_size)
    assert v2._checkpoint_preflight(checkpoint)["verified"] is True
    monkeypatch.setattr(v2, "V2_SIZE_BYTES", checkpoint.stat().st_size + 1)
    with pytest.raises(v2.V2EvaluationError, match="identity mismatch"):
        v2._checkpoint_preflight(checkpoint)


def test_candidate_envelope_normalizes_and_binds_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "envelope.json"
    schema = {f"weight.{index}": {"shape": [2, 3], "dtype": "FloatStorage"} for index in range(395)}
    record = {
        "checkpoint_role": "v2_candidate",
        "checkpoint_sha256": v2.V2_SHA256,
        "sha256_verified_before_metadata_read": True,
        "format_version": 1,
        "config": {}, "metadata": {}, "hashes": {}, "label_vocab": {"$KEEP": 0},
        "model_state_shapes": schema,
    }
    bundle = {"schema_version": 1, "v2_candidate": record, "safety": {
        "full_weight_load": False, "checkpoint_modified": False,
        "training_performed": False, "final_test_opened": False,
    }}
    _write_json(path, bundle)
    monkeypatch.setattr(v2, "_sha256", lambda _path: v2.V2_METADATA_ENVELOPE_SHA256)
    candidate, digest = v2._candidate_envelope(path)
    assert digest == v2.V2_METADATA_ENVELOPE_SHA256
    assert candidate["checkpoint_sha256"] == v2.V2_SHA256
    assert candidate["model_state_schema"] == schema
    record["checkpoint_sha256"] = "0" * 64
    _write_json(path, bundle)
    with pytest.raises(v2.V2EvaluationError, match="not bound"):
        v2._candidate_envelope(path)


def test_run_provenance_requires_completed_update_and_mix_counts(tmp_path: Path) -> None:
    root = tmp_path / "metadata"
    _write_json(root / "training_manifest.json", {
        "experiment_id": v2.V2_EXPERIMENT_ID, "candidate_checkpoint_sha256": v2.V2_SHA256,
        "parent_checkpoint_sha256": focused.EXPECTED_PARENT_SHA256, "status": "completed",
        "optimizer_updates": 100, "optimizer_updates_known": True, "optimizer_update_cap": 100,
    })
    _write_json(root / "training_progress.json", {
        "status": "completed", "optimizer_updates": 100, "optimizer_update_attempts": 100,
        "skipped_optimizer_steps": 0, "examples_processed": 3200,
        "micro_batches_processed": 400, "last_attempt_succeeded": True,
    })
    _write_json(root / "checkpoints/candidate/run_manifest.json", {
        "experiment_id": v2.V2_EXPERIMENT_ID, "candidate_checkpoint_sha256": v2.V2_SHA256,
        "parent_checkpoint_sha256": focused.EXPECTED_PARENT_SHA256, "status": "completed",
        "optimizer_updates": 100, "optimizer_update_attempts": 100,
        "skipped_optimizer_steps": 0, "examples_processed": 3200, "train_rows": 3200,
        "max_updates_hard_cap": 100, "synthetic_test_opened": False,
        "production_checkpoint_modified": False,
        "candidate_checkpoint": f"drive/{v2.V2_RUN_ID}/candidate.pt",
    })
    _write_json(root / "candidate_hashes.json", {"checkpoints/candidate/candidate_stage3_v2_25_75_update100.pt": {
        "bytes": v2.V2_SIZE_BYTES, "sha256": v2.V2_SHA256,
    }})
    _write_json(root / "preparation_manifest.json", {
        "input_verification": {"status": "verified", "synthetic_test_opened": False,
                               "mix_counts": {"duplicate_rows": 800, "ordinary_replay_rows": 2400, "total_rows": 3200}},
    })
    _write_json(root / "metadata_repair.json", {
        "status": "metadata_repaired", "training_rerun": False, "candidate_checkpoint_sha256": v2.V2_SHA256,
    })
    provenance = v2._run_provenance(root)
    assert provenance["run_id"] == v2.V2_RUN_ID
    assert provenance["optimizer_updates"] == provenance["optimizer_update_attempts"] == 100
    assert provenance["duplicate_examples"] == 800 and provenance["ordinary_examples"] == 2400
    assert provenance["metadata_repair_training_rerun"] is False


def test_evaluator_fingerprint_must_match_frozen_core(monkeypatch: pytest.MonkeyPatch) -> None:
    current = {"comparison_command": {"path": "fixed.py", "sha256": "a" * 64}}
    monkeypatch.setattr(v2.paired, "evaluator_code_fingerprint", lambda: current)
    adapter_path = Path(adapter.__file__).resolve()
    focused_path = Path(focused.__file__).resolve()
    historical = {
        "comparison_command": current["comparison_command"],
        "candidate_adapter": {"path": str(adapter_path), "sha256": v2._sha256(adapter_path)},
        "focused_report_helper": {"path": str(focused_path), "sha256": v2._sha256(focused_path)},
    }
    assert v2._current_evaluator_fingerprint({"evaluator_code_fingerprint": historical}) == current
    historical["comparison_command"] = {"path": "fixed.py", "sha256": "b" * 64}
    with pytest.raises(v2.V2EvaluationError, match="differs from frozen V1"):
        v2._current_evaluator_fingerprint({"evaluator_code_fingerprint": historical})


def test_frozen_diagnostic_suite_identity_and_groups() -> None:
    cases = v2.paired.load_stress_cases(focused.DEFAULT_STRESS_CASES, focused.DEFAULT_STRESS_MANIFEST)
    assert v2._sha256(focused.DEFAULT_STRESS_CASES) == v2.STRESS_SHA256
    assert len(cases) == 120
    assert sum(case.get("case_type") == "new_duplicate_corruption" for case in cases) == 100
    assert sum(case.get("case_type") == "identity_repeat" for case in cases) == 10
    assert sum(case.get("case_type") == "identity_plain" for case in cases) == 10
    assert {case.get("target_class") for case in cases if case.get("case_type") == "new_duplicate_corruption"} == {
        "function", "content",
    }
    assert all("case_id" in case and "source_text" in case and "target_text" in case for case in cases)


def test_prediction_runner_emits_only_the_frozen_five_pass_trace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    cases = [{"case_id": f"case-{index}", "source_text": "source", "target_text": "gold"} for index in range(120)]
    service = type("Service", (), {"model": torch.nn.Linear(1, 1)})()
    service.model.eval()

    def prediction(_service, case, *, include_focus):
        assert include_focus is True
        with torch.inference_mode():
            for _ in range(5):
                _service.model(torch.ones(1, 1))
        return {"case_id": case["case_id"], "source_text": case["source_text"], "target_text": case["target_text"],
                "passes": [{"output_text": "gold"} for _ in range(5)], "topk_focus": []}

    monkeypatch.setattr(v2.paired, "_prediction_record", prediction)
    path = tmp_path / "predictions.jsonl"
    timing = v2._run_cases(service, cases, v2.V2_SHA256, path)
    rows = focused._read_jsonl(path)
    assert len(rows) == 120 and {row["checkpoint_sha256"] for row in rows} == {v2.V2_SHA256}
    assert timing["forward_calls"] == 600
    assert timing["all_observed_eval_mode"] is True
    assert timing["all_observed_inference_mode"] is True
    assert all(len(row["passes"]) == 5 for row in rows)
