"""Aggregate an already-streamed parent stress trace without loading a model."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[1]
FILLY_ROOT = BACKEND_ROOT.parent
WORKSPACE_ROOT = FILLY_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts import compare_duplicate_candidate as paired  # noqa: E402
from scripts import evaluate_duplicate_bounded_focused as focused  # noqa: E402
from scripts import summarize_duplicate_diagnostics as diagnostic_summary  # noqa: E402


EXPECTED_PARENT_SHA256 = focused.EXPECTED_PARENT_SHA256
EXPECTED_CANDIDATE_SHA256 = focused.EXPECTED_CANDIDATE_SHA256
DEFAULT_RESULTS = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "FILLY" / "evaluations" / "duplicate-bounded-focused-20261029" / "results"


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _identity_by_pass(records: list[dict[str, Any]], parent_sha: str) -> dict[str, Any]:
    identity = [row for row in records if row["case_type"].startswith("identity_")]
    output = {}
    for number in range(1, 6):
        grouped = {}
        for name, subset in (
            ("all_identity_controls", identity),
            ("identity_repeat", [r for r in identity if r["case_type"] == "identity_repeat"]),
            ("identity_plain", [r for r in identity if r["case_type"] == "identity_plain"]),
        ):
            rows = [r for r in subset if r["pass"] == number]
            grouped[name] = {
                "n": len(rows),
                "exact_preserved": sum(bool(r["exact"]) for r in rows),
                "false_deletion_operations": sum(int(r["delete_fp"]) for r in rows),
                "false_deletion_cases": sum(int(r["delete_fp"]) > 0 for r in rows),
                "collateral_edit_operations": sum(int(r["fp"]) for r in rows),
                "changed_outputs": sum(not bool(r["exact"]) for r in rows),
                "checkpoint_sha256": parent_sha,
            }
        output[str(number)] = grouped
    return {"checkpoint_sha256": parent_sha, "case_count": len(identity) // 5, "by_pass": output}


def _parent_report(result: dict[str, Any]) -> str:
    metrics = result["parent_metrics"]["by_pass"]
    lines = [
        "# Bounded duplicate evaluation: parent-only baseline",
        "",
        "The paired experiment stopped before candidate inference because native FILLY checkpoint validation rejected the candidate metadata. This file records the completed parent baseline; candidate results and a focused decision are unavailable.",
        "",
        f"- Parent SHA-256: `{result['parent_checkpoint']['sha256']}` (verified before inference; loaded once).",
        f"- Candidate SHA-256: `{result['candidate_checkpoint_sha256_preflight_verified']}` (preflight verified); candidate inference status: {result['candidate_inference_status']}.",
        f"- Candidate error: `{result['candidate_error']}`.",
        f"- Frozen suite: 100 positive cases + 20 identity controls; SHA-256 `{result['stress_suite']['sha256']}`.",
        f"- Recomputed parent outputs matched the archived reference for all 600 pass-case outputs: **{result['historical_parent_trace_comparison']['all_pass_outputs_identical']}**; differing outputs: {result['historical_parent_trace_comparison']['difference_count']}.",
        "- Five dependent native FILLY passes were evaluated. Model eval mode and `torch.inference_mode()` were verified during the streamed parent run.",
        "",
        "## Parent metrics",
        "",
        "| Pass | TP | FP | FN | Precision | Recall | F0.5 | Exact / 100 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for number in range(1, 6):
        row = metrics[str(number)]["duplicate_corruptions"]
        lines.append(
            f"| {number} | {row['tp']} | {row['fp']} | {row['fn']} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['f0_5']:.4f} | {row['exact_matches']}/100 |"
        )
    lines.extend(["", "## Diagnostic groups", "", "| Pass | Seen | Unseen | Function | Content | Initial | Interior | Final | Punctuation-adjacent | One-subword | Multi-subword |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for number in (1, 5):
        row = metrics[str(number)]
        cell = lambda key: f"{row[key]['exact_matches']}/{row[key]['n']}"
        lines.append(
            f"| {number} | {cell('seen')} | {cell('unseen')} | {cell('function')} | {cell('content')} | "
            f"{cell('sentence_initial')} | {cell('interior')} | {cell('sentence_final')} | "
            f"{cell('punctuation_adjacent')} | {cell('one_subword')} | {cell('multi_subword')} |"
        )
    lines.extend(["", "## Identity controls", "", "| Pass | Parent exact preserved | False deletions | Collateral edit operations |", "|---:|---:|---:|---:|"])
    for number in range(1, 6):
        row = result["identity_controls"]["by_pass"][str(number)]["all_identity_controls"]
        lines.append(f"| {number} | {row['exact_preserved']}/{row['n']} | {row['false_deletion_operations']} | {row['collateral_edit_operations']} |")
    timing = result["timing"]
    lines.extend([
        "",
        "## Runtime",
        "",
        f"The 8-case benchmark took about {timing.get('benchmark_seconds_rounded', 'unknown')} seconds and projected about {timing.get('paired_projection_seconds_rounded_including_loads', 'unknown')} seconds for paired 240-case inference including checkpoint loads. Parent inference took approximately {timing.get('parent_inference_seconds_approx_from_prediction_file_window', 'unknown')} seconds based on prediction-file timestamps; exact inference seconds were not persisted. Process start to last parent trace write was approximately {timing.get('process_start_to_last_write_seconds_approx', 'unknown')} seconds.",
        "",
        "## Status",
        "",
        "No duplicate-improvement decision is assigned because the candidate was not evaluated. Do not interpret missing candidate metrics as zero.",
        "",
        "Full 50,400-row Stage 3 DEV regression evaluation was NOT run. `final_test_opened = false`. Production `best.pt` was not modified; no training, optimizer step, or promotion occurred.",
    ])
    return "\n".join(lines) + "\n"


def summarize(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = args.results_dir.resolve()
    cases_path = args.stress_cases.resolve()
    manifest_path = args.stress_manifest.resolve()
    distribution_path = args.historical_train_distribution.resolve()
    prediction_path = (out_dir / "parent_duplicate_stress_predictions.jsonl").resolve()
    facts_path = args.historical_facts.resolve()
    history_path = args.historical_predictions.resolve()

    cases = paired.load_stress_cases(cases_path, manifest_path)
    if len(cases) != 120 or focused._sha256(cases_path) != focused.EXPECTED_STRESS_SHA256:
        raise ValueError("parent aggregation requires the exact frozen 100+20 stress suite")
    raw_predictions = focused._read_jsonl(prediction_path)
    if len(raw_predictions) != 120:
        raise ValueError(f"expected 120 streamed parent rows, found {len(raw_predictions)}")
    if any(row.get("checkpoint_sha256") != EXPECTED_PARENT_SHA256 for row in raw_predictions):
        raise ValueError("streamed predictions contain an unexpected parent checkpoint SHA")
    predictions = [{key: value for key, value in row.items() if key != "checkpoint_sha256"}
                   for row in raw_predictions]
    if set(row.get("case_id") for row in predictions) != set(row["case_id"] for row in cases):
        raise ValueError("streamed parent case IDs differ from the frozen suite")
    train_counts = paired.load_training_duplicate_counts(distribution_path)
    facts, records = diagnostic_summary.summarize(cases, predictions, train_counts)
    checkpoint = {
        "path": str(args.parent_checkpoint.resolve()),
        "sha256": EXPECTED_PARENT_SHA256,
        "verified_before_inference": True,
        "loaded_once": True,
    }
    metrics = focused._metric_file(facts, "parent", checkpoint)
    metrics["checkpoint_sha256"] = EXPECTED_PARENT_SHA256
    history = focused._historical_parent_comparison(history_path, facts_path, cases, predictions)
    history["parent_checkpoint_sha256"] = EXPECTED_PARENT_SHA256
    history["candidate_checkpoint_sha256"] = EXPECTED_CANDIDATE_SHA256
    if history["differences"]:
        focused._write_csv(out_dir / "historical_parent_trace_differences.csv", [
            {**row, "parent_checkpoint_sha256": EXPECTED_PARENT_SHA256,
             "candidate_checkpoint_sha256": EXPECTED_CANDIDATE_SHA256}
            for row in history["differences"]
        ])
    identity = _identity_by_pass(records, EXPECTED_PARENT_SHA256)

    result = {
        "schema_version": 1,
        "status": "PARENT_BASELINE_AGGREGATED_CANDIDATE_CONFIG_REJECTED",
        "scope": "parent-only score from already-streamed frozen stress predictions; no model loaded",
        "parent_checkpoint": checkpoint,
        "candidate_checkpoint_sha256_preflight_verified": EXPECTED_CANDIDATE_SHA256,
        "candidate_inference_status": "not run; native GECService rejected candidate metadata before weight loading",
        "candidate_error": "checkpoint KEEP label id differs from inference contract",
        "stress_suite": {
            "path": str(cases_path), "sha256": focused._sha256(cases_path),
            "rows": len(cases), "positives": 100, "identity_controls": 20,
        },
        "training_distribution": {
            "path": str(distribution_path), "sha256": focused._sha256(distribution_path),
            "seen_form_count": len(train_counts),
        },
        "historical_parent_trace_comparison": history,
        "parent_metrics": metrics,
        "identity_controls": identity,
        "timing": json.loads(args.timing_json_file.read_text(encoding="utf-8-sig")) if args.timing_json_file else {
            "available": False,
            "note": "timing not embedded in streamed JSONL; consult parent process log",
        },
        "full_50_400_row_stage3_dev_run": False,
        "final_test_opened": False,
        "production_best_pt_modified": False,
        "training_or_optimizer_step_run": False,
        "candidate_promoted": False,
        "artifacts": {"results_directory": str(out_dir)},
    }

    facts["checkpoint_sha256"] = EXPECTED_PARENT_SHA256
    facts["scope"] = "parent-only stress metrics reconstructed from existing trace; no inference in this aggregation"
    _write_json(out_dir / "parent_duplicate_stress_summary.json", facts)
    _write_json(out_dir / "duplicate_parent_pass_metrics.json", metrics)
    _write_json(out_dir / "duplicate_parent_identity_comparison.json", identity)
    _write_json(out_dir / "parent_only_summary.json", result)
    (out_dir / "parent_only_report.md").write_text(_parent_report(result), encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--parent-checkpoint", type=Path, default=FILLY_ROOT / "best.pt")
    parser.add_argument("--stress-cases", type=Path, default=BACKEND_ROOT / "reports" / "duplicate_inference_stress_cases.jsonl")
    parser.add_argument("--stress-manifest", type=Path, default=BACKEND_ROOT / "reports" / "duplicate_inference_stress_manifest.json")
    parser.add_argument("--historical-train-distribution", type=Path, default=BACKEND_ROOT / "reports" / "duplicate_data_duplicate_token_distribution.csv")
    parser.add_argument("--historical-predictions", type=Path, default=BACKEND_ROOT / "reports" / "duplicate_inference_predictions.jsonl")
    parser.add_argument("--historical-facts", type=Path, default=BACKEND_ROOT / "reports" / "duplicate_inference_facts.json")
    parser.add_argument("--timing-json-file", type=Path)
    return parser


def main() -> int:
    result = summarize(build_parser().parse_args())
    print(json.dumps({
        "status": result["status"],
        "p1": result["parent_metrics"]["by_pass"]["1"]["duplicate_corruptions"],
        "p5": result["parent_metrics"]["by_pass"]["5"]["duplicate_corruptions"],
        "historical_match": result["historical_parent_trace_comparison"]["all_pass_outputs_identical"],
        "output": result["artifacts"]["results_directory"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
