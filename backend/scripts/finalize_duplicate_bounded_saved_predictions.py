"""Score paired saved duplicate traces and write the focused report.

This is a report-only stage. It reads two JSONL prediction traces and signature
and timing JSON files; it never loads a checkpoint or invokes a model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

BACKEND_ROOT = Path(__file__).resolve().parents[1]
FILLY_ROOT = BACKEND_ROOT.parent
WORKSPACE_ROOT = FILLY_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts import compare_duplicate_candidate as paired  # noqa: E402
from scripts import evaluate_duplicate_bounded_focused as focused  # noqa: E402
from scripts import summarize_duplicate_diagnostics as diagnostic_summary  # noqa: E402


DEFAULT_RESULTS = focused.DEFAULT_OUTPUT_DIR
DEFAULT_REPORT = focused.DEFAULT_REPORT_PATH


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def _read_prediction_trace(path: Path, expected_sha256: str) -> list[dict[str, Any]]:
    rows = focused._read_jsonl(path)
    if len(rows) != 120:
        raise ValueError(f"expected 120 saved prediction rows in {path}; got {len(rows)}")
    for row in rows:
        if row.get("checkpoint_sha256") != expected_sha256:
            raise ValueError(f"prediction row {row.get('case_id')} has an unexpected checkpoint SHA")
        if len(row.get("passes", [])) != 5 or row.get("error"):
            raise ValueError(f"incomplete five-pass output for {row.get('case_id')}")
    return [{key: value for key, value in row.items() if key != "checkpoint_sha256"} for row in rows]


def validate_signatures(signatures: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    parent = dict(signatures.get("parent", {}))
    candidate = dict(signatures.get("candidate", {}))
    required = (
        "sha256", "stage", "selected_best", "model_id", "model_revision",
        "label_vocab_size", "label_vocab_sha256", "vocabulary_support_scope",
        "transformers_version", "decoder",
    )
    for name, signature, expected_sha in (
        ("parent", parent, focused.EXPECTED_PARENT_SHA256),
        ("candidate", candidate, focused.EXPECTED_CANDIDATE_SHA256),
    ):
        missing = [field for field in required if field not in signature]
        if missing:
            raise ValueError(f"{name} checkpoint signature is missing fields: {', '.join(missing)}")
        if signature["sha256"] != expected_sha:
            raise ValueError(f"{name} checkpoint signature has an unexpected SHA-256")
        if signature["stage"] != "stage3" or signature["selected_best"] is not True:
            raise ValueError(f"{name} signature is not a selected Stage-3 checkpoint")
    for field in required[3:]:
        if parent.get(field) != candidate.get(field):
            raise ValueError(f"saved model signatures differ for {field}")
    return parent, candidate


def _representative_examples(rows: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for predicate in (
        lambda row: row["seen_unseen"] == "unseen",
        lambda row: row["function_content"] == "content",
        lambda row: row["position_group"] == "sentence-initial",
        lambda row: row["tokenization_group"] == "multi-subword",
    ):
        example = next((row for row in rows if predicate(row) and row not in selected), None)
        if example is not None:
            selected.append(example)
    for row in rows:
        if len(selected) >= limit:
            break
        if row not in selected:
            selected.append(row)
    return selected[:limit]


def _write_csv_with_headers(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    if rows:
        focused._write_csv(path, rows)
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore").writeheader()


def finalize_saved_predictions(
    *,
    parent_predictions_path: Path,
    candidate_predictions_path: Path,
    signatures_path: Path,
    runtime_path: Path,
    output_dir: Path,
    report_path: Path,
    stress_cases_path: Path = focused.DEFAULT_STRESS_CASES,
    stress_manifest_path: Path = focused.DEFAULT_STRESS_MANIFEST,
    training_distribution_path: Path = focused.DEFAULT_TRAIN_DISTRIBUTION,
    historical_parent_predictions_path: Path = focused.DEFAULT_HISTORICAL_PREDICTIONS,
    historical_parent_facts_path: Path = focused.DEFAULT_HISTORICAL_FACTS,
) -> dict[str, Any]:
    signatures = _read_json(signatures_path)
    parent_signature, candidate_signature = validate_signatures(signatures)
    parent_predictions = _read_prediction_trace(parent_predictions_path, parent_signature["sha256"])
    candidate_predictions = _read_prediction_trace(candidate_predictions_path, candidate_signature["sha256"])
    cases = paired.load_stress_cases(stress_cases_path.resolve(), stress_manifest_path.resolve())
    if len(cases) != 120 or focused._sha256(stress_cases_path.resolve()) != focused.EXPECTED_STRESS_SHA256:
        raise ValueError("saved traces must correspond to the exact frozen duplicate suite")
    train_counts = paired.load_training_duplicate_counts(training_distribution_path.resolve())

    parent_facts, _parent_records = diagnostic_summary.summarize(cases, parent_predictions, train_counts)
    candidate_facts, _candidate_records = diagnostic_summary.summarize(cases, candidate_predictions, train_counts)
    parent_metrics = focused._metric_file(parent_facts, "parent", parent_signature)
    candidate_metrics = focused._metric_file(candidate_facts, "candidate", candidate_signature)
    parent_metrics["checkpoint_sha256"] = parent_signature["sha256"]
    candidate_metrics["checkpoint_sha256"] = candidate_signature["sha256"]
    comparison_rows = focused._paired_rows(
        cases, parent_predictions, candidate_predictions, train_counts,
        parent_signature["sha256"], candidate_signature["sha256"],
    )
    historical = focused._historical_parent_comparison(
        historical_parent_predictions_path.resolve(), historical_parent_facts_path.resolve(),
        cases, parent_predictions,
    )
    if historical["difference_count"]:
        raise RuntimeError(
            "saved parent predictions differ from the preserved 600-output parent reference; "
            "paired candidate deltas/report are withheld"
        )

    identity = focused._identity_comparison(
        comparison_rows, parent_predictions, candidate_predictions,
        parent_metrics, candidate_metrics,
        parent_signature["sha256"], candidate_signature["sha256"],
    )
    improvements = [row for row in comparison_rows
                    if row["case_type"] == "new_duplicate_corruption" and row["classification"] == "improvement"]
    regressions = [row for row in comparison_rows
                   if row["case_type"] == "new_duplicate_corruption" and row["classification"] == "regression"]
    remaining = [row for row in comparison_rows
                 if row["case_type"] == "new_duplicate_corruption" and not row["candidate_correct_pass5"]]
    candidate_pass1_losses = [row for row in comparison_rows
                               if row["case_type"] == "new_duplicate_corruption"
                               and row["candidate_pass1_correct"] and not row["candidate_correct_pass5"]]
    candidate_pass1_recoveries = [row for row in comparison_rows
                                  if row["case_type"] == "new_duplicate_corruption"
                                  and not row["candidate_pass1_correct"] and row["candidate_correct_pass5"]]
    positive_comparison_rows = [row for row in comparison_rows if row["case_type"] == "new_duplicate_corruption"]
    aggregate_decision, aggregate_reason = focused._focused_decision(
        parent_metrics, {**candidate_metrics, "case_comparison_rows": comparison_rows}, identity,
    )
    pass5_controls = identity["by_pass"]["5"]["all_identity_controls"]
    identity_collateral_delta = (
        pass5_controls["candidate_collateral_edit_operations"]
        - pass5_controls["parent_collateral_edit_operations"]
    )
    identity_deletion_delta = (
        pass5_controls["candidate_false_deletion_operations"]
        - pass5_controls["parent_false_deletion_operations"]
    )
    unseen_gain = (
        candidate_metrics["by_pass"]["5"]["unseen"]["exact_matches"]
        - parent_metrics["by_pass"]["5"]["unseen"]["exact_matches"]
    )
    content_gain = (
        candidate_metrics["by_pass"]["5"]["content"]["exact_matches"]
        - parent_metrics["by_pass"]["5"]["content"]["exact_matches"]
    )
    decision = aggregate_decision
    reason = aggregate_reason
    if unseen_gain > 0 and content_gain > 0 and (regressions or identity_collateral_delta > 0):
        decision = "DUPLICATE IMPROVEMENT PROMISING BUT MIXED"
        reason = (
            f"Pass-5 duplicate gains are clear (unseen +{unseen_gain}, content +{content_gain}), "
            "and the predefined aggregate checks pass. Case-level and identity review remains mixed: "
            f"{len(regressions)} parent-relative Pass-5 regressions, {len(candidate_pass1_losses)} candidate outputs correct at Pass 1 but incorrect at Pass 5, "
            f"and identity-control exact preservation {pass5_controls['parent_exact_preserved']}/{pass5_controls['n']} to "
            f"{pass5_controls['candidate_exact_preserved']}/{pass5_controls['n']} with collateral-edit operation change {identity_collateral_delta} "
            f"(false-deletion operation change {identity_deletion_delta}). The detailed failure pattern was reviewed; run the full Stage-3 DEV regression before adoption."
        )
    next_step = (
        "Run the full Stage-3 DEV regression evaluation on Colab GPU next to quantify collateral regressions; do not retrain or promote before that evaluation."
        if decision in {"DUPLICATE IMPROVEMENT CONFIRMED", "DUPLICATE IMPROVEMENT PROMISING BUT MIXED"}
        else "Revise the bounded duplicate experiment before spending compute on full DEV."
    )
    runtime = _read_json(runtime_path)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    parent_timing_path = output_dir / "parent_run_timing.json"
    parent_timing = _read_json(parent_timing_path)
    if (parent_timing.get("parent_checkpoint_sha256") != parent_signature["sha256"]
            or parent_timing.get("candidate_checkpoint_sha256") != candidate_signature["sha256"]):
        raise ValueError("saved parent timing record is not bound to this checkpoint pair")
    parent_inference_approx = float(parent_timing["parent_inference_seconds_approx_from_prediction_file_window"])
    parent_wall_approx = float(parent_timing["process_start_to_last_write_seconds_approx"])
    if parent_inference_approx <= 0 or parent_wall_approx < parent_inference_approx:
        raise ValueError("saved parent timing record cannot support a paired runtime estimate")
    parent_overhead_approx = parent_wall_approx - parent_inference_approx
    candidate_full_inference = float(runtime["candidate_full_inference_seconds"])
    candidate_load = float(runtime["candidate_load_seconds"])
    candidate_benchmark = float(runtime["candidate_benchmark_seconds"])
    candidate_mean = float(runtime["candidate_mean_case_seconds"])
    projected_pair_seconds = float(runtime["projected_total_seconds_including_loads"])
    benchmark = {
        **runtime,
        "cases_per_checkpoint": int(runtime.get("cases_per_checkpoint", focused.BENCHMARK_CASES)),
        "strata": runtime.get("benchmark_strata", []),
        "parent_benchmark_seconds_rounded": float(parent_timing["benchmark_seconds_rounded"]),
        "parent_mean_case_seconds_approx_from_rounded_benchmark": (
            float(parent_timing["benchmark_seconds_rounded"])
            / max(1, int(parent_timing["benchmark_case_count"]))
        ),
        "parent_inference_seconds_approx": parent_inference_approx,
        "parent_process_window_seconds_approx": parent_wall_approx,
        "parent_pre_inference_overhead_seconds_approx": parent_overhead_approx,
        "parent_load_seconds": None,
        "parent_load_seconds_note": "Not isolated in the interrupted parent run; the ~40s process-window remainder combines startup/load and other overhead.",
        "candidate_load_seconds": candidate_load,
        "candidate_benchmark_seconds": candidate_benchmark,
        "candidate_mean_case_seconds": candidate_mean,
        "projected_total_seconds": projected_pair_seconds,
        "projected_total_minutes": projected_pair_seconds / 60.0,
        "focused_inference_seconds": parent_inference_approx + candidate_full_inference,
        "completed_pair_runtime_estimate_seconds": parent_wall_approx + candidate_load + candidate_full_inference,
        "completed_pair_runtime_estimate_minutes": (parent_wall_approx + candidate_load + candidate_full_inference) / 60.0,
        "parent_eval_verified": None,
        "parent_inference_mode_verified": None,
        "parent_forward_observations_persisted": False,
        "candidate_eval_verified": runtime.get("candidate_eval_verified"),
        "candidate_inference_mode_verified": runtime.get("candidate_inference_mode_verified"),
        "candidate_forward_calls": runtime.get("candidate_forward_calls"),
        "parent_runtime_timing_source": str(parent_timing_path),
        "parent_timing_basis": parent_timing.get("timing_basis"),
    }
    report_path = report_path.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    loaded_snapshot_manifest_path = output_dir / "runner_source_snapshot_at_process_start.json"
    loaded_snapshot = _read_json(loaded_snapshot_manifest_path) if loaded_snapshot_manifest_path.is_file() else {}
    if loaded_snapshot.get("parent_checkpoint_sha256") != parent_signature["sha256"]:
        raise ValueError("parent runner snapshot is missing or bound to another parent checkpoint")
    loaded_source_path = Path(str(loaded_snapshot.get("snapshot_path", "")))
    if not loaded_source_path.is_file() or focused._sha256(loaded_source_path) != loaded_snapshot.get("sha256"):
        raise ValueError("reconstructed parent runner source snapshot is missing or has a hash mismatch")
    adapter_provenance = (
        runtime.get("candidate_adapter_provenance")
        or runtime.get("adapter_provenance")
        or runtime.get("candidate_adapter")
        or {}
    )
    if not isinstance(adapter_provenance, Mapping):
        raise ValueError("runtime adapter provenance must be a JSON object")
    adapter_provenance = dict(adapter_provenance)
    adapter_path = (
        adapter_provenance.get("path")
        or adapter_provenance.get("script_path")
        or runtime.get("candidate_runner_source_path")
    )
    adapter_sha = (
        adapter_provenance.get("sha256")
        or adapter_provenance.get("script_sha256")
        or runtime.get("candidate_runner_source_sha256")
    )
    if adapter_path and not adapter_sha:
        adapter_path_obj = Path(adapter_path).resolve()
        if adapter_path_obj.is_file():
            adapter_sha = focused._sha256(adapter_path_obj)
    if adapter_path:
        adapter_provenance.setdefault("path", str(Path(adapter_path).resolve()))
    if adapter_sha:
        adapter_provenance.setdefault("sha256", str(adapter_sha))
    else:
        raise ValueError("runtime must include a SHA-256 for the approved candidate inference adapter")
    if adapter_path and Path(adapter_path).is_file():
        observed_adapter_sha = focused._sha256(Path(adapter_path).resolve())
        if observed_adapter_sha.casefold() != str(adapter_sha).casefold():
            raise ValueError("candidate inference adapter source hash differs from runtime provenance")
    if not runtime.get("device"):
        raise ValueError("runtime metadata must record the inference device")
    report_helper_path = Path(focused.__file__).resolve()
    fingerprint = paired.evaluator_code_fingerprint()
    fingerprint["parent_loaded_runner_snapshot"] = {
        "path": loaded_snapshot.get("snapshot_path"),
        "sha256": loaded_snapshot.get("sha256"),
    }
    fingerprint["candidate_adapter"] = adapter_provenance
    fingerprint["focused_report_helper"] = {
        "path": str(report_helper_path),
        "sha256": focused._sha256(report_helper_path),
    }
    fingerprint["saved_prediction_finalizer"] = {
        "path": str(Path(__file__).resolve()),
        "sha256": focused._sha256(Path(__file__).resolve()),
    }
    fingerprint_sha = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    created_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

    summary: dict[str, Any] = {
        "schema_version": 1,
        "status": "PAIRED_SAVED_PREDICTIONS_FINALIZED",
        "created_utc": created_utc,
        "candidate_run_id": focused.EXPECTED_CANDIDATE_RUN_ID,
        "candidate_experiment": focused.EXPECTED_CANDIDATE_EXPERIMENT,
        "candidate_training_provenance": {
            "training_examples": 3_200,
            "diversified_duplicate_cases": 1_280,
            "ordinary_stage3_replay_cases": 1_920,
            "micro_batches": 400,
            "optimizer_updates": 100,
            "epochs": 1,
            "metadata_repair_artifact": "bookkeeping repair after successful training; no retraining performed",
        },
        "parent_checkpoint": parent_signature,
        "candidate_checkpoint": candidate_signature,
        "stress_suite": {
            "path": str(stress_cases_path.resolve()), "rows": len(cases),
            "sha256": focused._sha256(stress_cases_path.resolve()),
            "positives": 100, "identity_controls": 20,
        },
        "historical_parent_trace": historical,
        "evaluator_commits": {
            "filly": focused._git_commit(FILLY_ROOT),
            "gec": focused._git_commit(WORKSPACE_ROOT / "Grammar-Error-Correction"),
        },
        "evaluator_code_fingerprint": fingerprint,
        "evaluator_code_fingerprint_sha256": fingerprint_sha,
        "inference_settings": {
            "device": runtime.get("device", "unknown"),
            "passes": 5,
            "sentence_handling": "native GECService sequential passes; fixed initial sentence slots",
            "decoder": parent_signature["decoder"],
            "same_tokenizer_vocab_config_preprocessing": True,
        },
        "benchmark": benchmark,
        "runtime_source_provenance": {
            "parent_loaded_runner_snapshot": loaded_snapshot,
            "candidate_adapter": adapter_provenance,
            "candidate_runner_source_path": adapter_provenance.get("path"),
            "candidate_runner_source_sha256": adapter_provenance.get("sha256"),
            "focused_report_helper_path": str(report_helper_path),
            "focused_report_helper_sha256": focused._sha256(report_helper_path),
            "report_only_finalizer_path": str(Path(__file__).resolve()),
            "report_only_finalizer_sha256": focused._sha256(Path(__file__).resolve()),
            "note": "The parent trace used the saved process-start runner snapshot. This finalizer only scores saved traces and does not load a model.",
        },
        "candidate_adapter_authorization": (
            "The user explicitly authorized the candidate metadata adapter after native validation rejected the bounded checkpoint's missing KEEP-ID field. "
            "The adapter validated original candidate metadata and full tensor schema against pinned envelopes, passed candidate weights through the verified parent validation contract, "
            "then used the unchanged native model loader, strict full-state load, and five-pass GECService inference."
        ),
        "duplicate_group_interpretation": {
            "unseen_definition": "Absent from the original 15-form Stage-3 TRAIN inventory used for frozen grouping.",
            "candidate_training_exposure_caveat": "This does not establish absence from the diversified candidate TRAIN examples.",
        },
        "parent_metrics": parent_metrics,
        "candidate_metrics": candidate_metrics,
        "identity_comparison": identity,
        "improvement_count": len(improvements),
        "improvement_category_counts_overlapping": {
            "unseen": sum(row["seen_unseen"] == "unseen" for row in improvements),
            "content": sum(row["function_content"] == "content" for row in improvements),
            "sentence_initial": sum(row["position_group"] == "sentence-initial" for row in improvements),
            "multi_subword": sum(row["tokenization_group"] == "multi-subword" for row in improvements),
        },
        "regression_count": len(regressions),
        "regression_analysis": focused._regression_analysis(comparison_rows),
        "regression_examples": _representative_examples(regressions),
        "candidate_pass1_correct_lost_by_pass5_count": len(candidate_pass1_losses),
        "candidate_pass1_correct_lost_by_pass5_examples": _representative_examples(candidate_pass1_losses),
        "candidate_pass1_to_pass5_recovered_count": len(candidate_pass1_recoveries),
        "remaining_failure_count": len(remaining),
        "remaining_failure_examples": _representative_examples(remaining),
        "improvement_examples": focused._representative_improvements(comparison_rows),
        "focused_decision": decision,
        "decision_reason": reason,
        "decision_review": {
            "predefined_aggregate_gate_decision": aggregate_decision,
            "predefined_aggregate_gate_reason": aggregate_reason,
            "predefined_aggregate_gate_passed": aggregate_decision == "DUPLICATE IMPROVEMENT CONFIRMED",
            "final_review_decision": decision,
            "label_basis": "User-defined mixed interpretation: clear unseen/content gains alongside reviewed case-level or identity-control concerns.",
            "reviewed_case_level_regressions": len(regressions),
            "candidate_pass1_correct_lost_by_pass5": len(candidate_pass1_losses),
            "identity_collateral_edit_operation_change": identity_collateral_delta,
            "identity_false_deletion_operation_change": identity_deletion_delta,
        },
        "interpretation": (
            f"Pass 5 changed unseen corrections from {parent_metrics['by_pass']['5']['unseen']['exact_matches']}/64 to "
            f"{candidate_metrics['by_pass']['5']['unseen']['exact_matches']}/64; content corrections from "
            f"{parent_metrics['by_pass']['5']['content']['exact_matches']}/50 to "
            f"{candidate_metrics['by_pass']['5']['content']['exact_matches']}/50."
        ),
        "recommended_next_step": next_step,
        "full_50_400_row_stage3_dev_run": False,
        "final_test_opened": False,
        "production_best_pt_modified": False,
        "training_or_optimizer_step_run": False,
        "candidate_promoted": False,
        "artifact_directory": str(output_dir),
        "report_path": str(report_path),
        "saved_parent_predictions_path": str(parent_predictions_path.resolve()),
        "saved_candidate_predictions_path": str(candidate_predictions_path.resolve()),
    }

    # Write a complete finalizer package. All outputs include both checkpoint
    # identities either directly or through the nested summary/signatures.
    for name, payload in (
        ("duplicate_parent_pass_metrics.json", parent_metrics),
        ("duplicate_candidate_pass_metrics.json", candidate_metrics),
        ("duplicate_identity_comparison.json", identity),
        ("duplicate_focused_summary.json", summary),
        ("parent_duplicate_stress_summary.json", {"checkpoint_sha256": parent_signature["sha256"], **parent_facts}),
        ("candidate_duplicate_stress_summary.json", {"checkpoint_sha256": candidate_signature["sha256"], **candidate_facts}),
    ):
        (output_dir / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    comparison_fields = list(positive_comparison_rows[0]) if positive_comparison_rows else []
    for filename, rows in (
        ("duplicate_parent_candidate_comparison.csv", positive_comparison_rows),
        ("duplicate_improvements.csv", improvements),
        ("duplicate_regressions.csv", regressions),
        ("duplicate_remaining_failures.csv", remaining),
    ):
        _write_csv_with_headers(output_dir / filename, rows, comparison_fields)
    report_path.write_text(focused._render_report(summary), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-predictions", type=Path, required=True)
    parser.add_argument("--candidate-predictions", type=Path, required=True)
    parser.add_argument("--signatures-json", type=Path, required=True)
    parser.add_argument("--runtime-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--stress-cases", type=Path, default=focused.DEFAULT_STRESS_CASES)
    parser.add_argument("--stress-manifest", type=Path, default=focused.DEFAULT_STRESS_MANIFEST)
    parser.add_argument("--training-distribution", type=Path, default=focused.DEFAULT_TRAIN_DISTRIBUTION)
    parser.add_argument("--historical-parent-predictions", type=Path, default=focused.DEFAULT_HISTORICAL_PREDICTIONS)
    parser.add_argument("--historical-parent-facts", type=Path, default=focused.DEFAULT_HISTORICAL_FACTS)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = finalize_saved_predictions(
        parent_predictions_path=args.parent_predictions,
        candidate_predictions_path=args.candidate_predictions,
        signatures_path=args.signatures_json,
        runtime_path=args.runtime_json,
        output_dir=args.output_dir,
        report_path=args.report_path,
        stress_cases_path=args.stress_cases,
        stress_manifest_path=args.stress_manifest,
        training_distribution_path=args.training_distribution,
        historical_parent_predictions_path=args.historical_parent_predictions,
        historical_parent_facts_path=args.historical_parent_facts,
    )
    print(json.dumps({
        "status": result["status"],
        "decision": result["focused_decision"],
        "improvements": result["improvement_count"],
        "regressions": result["regression_count"],
        "report": result["report_path"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
