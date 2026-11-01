"""Paired focused CPU evaluation for the bounded duplicate-word checkpoint.

This runner deliberately uses only the already-frozen 100-case duplicate
stress suite and its 20 identity controls. It reuses FILLY's native paired
comparator and decoder, and never loads official DEV rows.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


BACKEND_ROOT = Path(__file__).resolve().parents[1]
FILLY_ROOT = BACKEND_ROOT.parent
WORKSPACE_ROOT = FILLY_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts import compare_duplicate_candidate as paired  # noqa: E402
from scripts import summarize_duplicate_diagnostics as diagnostic_summary  # noqa: E402


EXPECTED_PARENT_SHA256 = "4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09"
EXPECTED_PARENT_SIZE = 4_031_071_803
EXPECTED_CANDIDATE_SHA256 = "65d5ad2dc2703d527587e0e6ab860d36d4e85ef9f790c1ebc36d7299b4ff23f1"
EXPECTED_CANDIDATE_SIZE = 4_031_101_039
EXPECTED_CANDIDATE_RUN_ID = "run-20261021T120153Z-e7cc212d"
EXPECTED_CANDIDATE_EXPERIMENT = "duplicate-bounded-mixed-v1-seed42"
EXPECTED_STRESS_SHA256 = "ae6680ea78851303ac1d9c3fd0ac158d5c89408f734d549e3aac48dafb50be16"
EXPECTED_HISTORICAL_PARENT_TRACE_SHA256 = "da7838a9011481ff96930aa5be30318d56a6ea70b9417cb10a4d0753e9591519"
MAX_PROJECTED_SECONDS = 3_600
BENCHMARK_CASES = 8

DEFAULT_STRESS_CASES = BACKEND_ROOT / "reports" / "duplicate_inference_stress_cases.jsonl"
DEFAULT_STRESS_MANIFEST = BACKEND_ROOT / "reports" / "duplicate_inference_stress_manifest.json"
DEFAULT_TRAIN_DISTRIBUTION = BACKEND_ROOT / "reports" / "duplicate_data_duplicate_token_distribution.csv"
DEFAULT_HISTORICAL_PREDICTIONS = BACKEND_ROOT / "reports" / "duplicate_inference_predictions.jsonl"
DEFAULT_HISTORICAL_FACTS = BACKEND_ROOT / "reports" / "duplicate_inference_facts.json"
DEFAULT_OUTPUT_DIR = (
    WORKSPACE_ROOT / "Grammar-Error-Correction" / "outputs" / "duplicate_bounded_focused_v1"
)
DEFAULT_REPORT_PATH = BACKEND_ROOT / "reports" / "duplicate_bounded_focused_evaluation.md"


class RuntimeBudgetExceeded(RuntimeError):
    """Raised when a measured CPU projection exceeds the one-hour gate."""

    def __init__(self, message: str, projection: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.projection = dict(projection or {})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(path: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number} is not a JSON object")
                rows.append(value)
    return rows


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _checkpoint_preflight(path: Path, expected_sha: str, expected_size: int, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} checkpoint not found: {path}")
    size = path.stat().st_size
    sha = _sha256(path)
    if size != expected_size or sha != expected_sha:
        raise ValueError(
            f"{label} checkpoint identity mismatch: expected {expected_size} bytes/{expected_sha}, "
            f"got {size} bytes/{sha}"
        )
    return {"path": str(path.resolve()), "size_bytes": size, "sha256": sha, "verified": True}


def _benchmark_indices(cases: list[dict[str, Any]], count: int = BENCHMARK_CASES) -> list[int]:
    """Pick representative strata/control rows without changing suite labels."""
    wanted = (
        "interior_function", "interior_content", "initial_function", "initial_content",
        "punctuation_function", "final_content", "identity_repeat", "identity_plain",
    )
    selected: list[int] = []
    for group in wanted:
        index = next((i for i, case in enumerate(cases) if case.get("stratum") == group
                      or case.get("case_type") == group), None)
        if index is not None and index not in selected:
            selected.append(index)
        if len(selected) >= count:
            break
    while len(selected) < min(count, len(cases)):
        remaining = [i for i in range(len(cases)) if i not in selected]
        if not remaining:
            break
        # Spread any top-up rows across the suite instead of clustering them.
        selected.append(max(
            remaining,
            key=lambda i: min(abs(i - old) for old in selected) if selected else -i,
        ))
    return sorted(selected[:count])


def _new_service(
    label: str,
    checkpoint_path: Path,
    *,
    expected_sha256: str,
    device: str,
    expected_baseline_signature: Mapping[str, Any] | None = None,
    expected_baseline_vocab: Mapping[str, int] | None = None,
) -> tuple[Any, dict[str, Any], dict[str, int], float, dict[str, Any], Any]:
    os.environ.setdefault("GECTOR_LOCAL_FILES_ONLY", "true")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from app.services.gec import GECService
    import torch

    started = time.perf_counter()
    service = GECService(checkpoint_path=checkpoint_path, device=device)
    load_seconds = time.perf_counter() - started
    signature = paired._signature(service, checkpoint_path)
    if signature["sha256"] != expected_sha256:
        raise ValueError(f"{label} checkpoint changed between preflight and native loading")
    if signature.get("stage") != "stage3" or signature.get("selected_best") is not True:
        raise ValueError(f"{label} checkpoint is not a selected Stage-3 checkpoint")
    if expected_baseline_signature is not None:
        paired._require_candidate_compatibility(
            expected_baseline_signature, signature,
            expected_baseline_vocab or {}, service.label_vocab,
        )
    if service.iterations < 1:
        raise ValueError("GECService reports an invalid active iteration setting")

    observed: dict[str, Any] = {
        "forward_calls": 0,
        "all_observed_eval_mode": True,
        "all_observed_inference_mode": True,
    }

    def inspect_forward(_module: Any, _inputs: Any, _output: Any) -> None:
        observed["forward_calls"] += 1
        observed["all_observed_eval_mode"] &= not service.model.training
        observed["all_observed_inference_mode"] &= torch.is_inference_mode_enabled()

    hook = service.model.register_forward_hook(inspect_forward)
    return service, signature, dict(service.label_vocab), load_seconds, observed, hook


def _run_cases(
    service: Any,
    cases: list[dict[str, Any]],
    *,
    benchmark_indices: list[int],
    label: str,
    observed: dict[str, Any],
    checkpoint_sha256: str,
    prediction_path: Path,
    project_pair_seconds: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    predictions_by_index: dict[int, dict[str, Any]] = {}
    durations: dict[int, float] = {}
    started = time.perf_counter()
    completed = 0
    prediction_path.parent.mkdir(parents=True, exist_ok=True)

    def write_prediction(record: dict[str, Any]) -> None:
        with prediction_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps({"checkpoint_sha256": checkpoint_sha256, **record}, ensure_ascii=False, sort_keys=True) + "\n")

    for index in benchmark_indices:
        case_started = time.perf_counter()
        predictions_by_index[index] = paired._prediction_record(service, cases[index], include_focus=True)
        durations[index] = time.perf_counter() - case_started
        completed += 1
        write_prediction(predictions_by_index[index])
    benchmark_elapsed = sum(durations.values())
    mean_case = benchmark_elapsed / max(1, len(benchmark_indices))
    preliminary_pair_projection = float(project_pair_seconds(mean_case))
    print(
        f"{label} benchmark {len(benchmark_indices)} cases: {benchmark_elapsed:.1f}s; "
        f"projected paired 240-case runtime incl. loads: {preliminary_pair_projection:.1f}s",
        file=sys.stderr, flush=True,
    )

    # Fail closed before evaluating the rest of either model if the measured
    # paired projection exceeds the user's one-hour CPU budget.
    if preliminary_pair_projection > MAX_PROJECTED_SECONDS:
        raise RuntimeBudgetExceeded(
            f"{label} {len(benchmark_indices)}-case benchmark projects {preliminary_pair_projection:.1f}s "
            "for paired 240-case inference, above the 3600s gate",
            {
                "label": label,
                "benchmark_case_count": len(benchmark_indices),
                "benchmark_mean_seconds_per_case": mean_case,
                "projected_total_seconds": preliminary_pair_projection,
                "benchmark_case_ids": [cases[i]["case_id"] for i in benchmark_indices],
            },
        )

    benchmark_set = set(benchmark_indices)
    for index, case in enumerate(cases):
        if index in benchmark_set:
            continue
        case_started = time.perf_counter()
        predictions_by_index[index] = paired._prediction_record(service, case, include_focus=True)
        durations[index] = time.perf_counter() - case_started
        completed += 1
        write_prediction(predictions_by_index[index])
        if completed % 10 == 0 or completed == len(cases):
            print(f"{label} duplicate diagnostics {completed}/{len(cases)}", file=sys.stderr, flush=True)

    elapsed = time.perf_counter() - started
    predictions = [predictions_by_index[index] for index in range(len(cases))]
    summary = {
        "benchmark_case_count": len(benchmark_indices),
        "benchmark_case_ids": [cases[i]["case_id"] for i in benchmark_indices],
        "benchmark_strata": [cases[i].get("stratum") or cases[i].get("case_type") for i in benchmark_indices],
        "benchmark_inference_seconds": benchmark_elapsed,
        "benchmark_mean_seconds_per_case": mean_case,
        "projected_total_seconds": preliminary_pair_projection,
        "full_inference_seconds": elapsed,
        "mean_seconds_per_case_all": elapsed / max(1, len(cases)),
        "forward_calls": observed["forward_calls"],
        "model_eval_mode_verified": observed["all_observed_eval_mode"],
        "torch_inference_mode_verified": observed["all_observed_inference_mode"],
    }
    return predictions, summary


def _case_position_group(case: Mapping[str, Any]) -> str:
    stratum = str(case.get("stratum") or "")
    if stratum.startswith("initial_"):
        return "sentence-initial"
    if stratum.startswith("final_"):
        return "sentence-final"
    if stratum.startswith("interior_"):
        return "interior"
    if stratum == "punctuation_function":
        return "punctuation-adjacent"
    return "control"


def _pass_rows(summary: Mapping[str, Any], pass_number: int | str) -> Mapping[str, Any]:
    return summary["by_pass"][str(pass_number)]


def _group_metrics(summary: Mapping[str, Any], pass_number: int | str, group: str) -> dict[str, Any]:
    values = dict(_pass_rows(summary, pass_number).get(group, {}))
    if not values:
        return {"n": 0, "exact_matches": 0, "tp": 0, "fp": 0, "fn": 0,
                "precision": 0.0, "recall": 0.0, "f0_5": 0.0}
    values["exact_matches"] = int(values.get("exact_matches", values.get("exact_count", 0)))
    return values


def _paired_rows(
    cases: list[dict[str, Any]],
    parent_predictions: list[dict[str, Any]],
    candidate_predictions: list[dict[str, Any]],
    train_counts: Counter[str],
    parent_sha: str,
    candidate_sha: str,
) -> list[dict[str, Any]]:
    parent_by_id = {row["case_id"]: row for row in parent_predictions}
    candidate_by_id = {row["case_id"]: row for row in candidate_predictions}
    if len(parent_by_id) != len(parent_predictions) or len(candidate_by_id) != len(candidate_predictions):
        raise ValueError("duplicate prediction case IDs")
    if set(parent_by_id) != set(candidate_by_id) or set(parent_by_id) != {c["case_id"] for c in cases}:
        raise ValueError("paired predictions do not match the frozen suite case IDs")

    rows = []
    for case in cases:
        case_id = case["case_id"]
        old, new = parent_by_id[case_id], candidate_by_id[case_id]
        if old["source_text"] != case["source_text"] or new["source_text"] != case["source_text"]:
            raise ValueError(f"source mismatch for {case_id}")
        if old["target_text"] != case["target_text"] or new["target_text"] != case["target_text"]:
            raise ValueError(f"target mismatch for {case_id}")
        if len(old.get("passes", [])) != 5 or len(new.get("passes", [])) != 5:
            raise ValueError(f"incomplete five-pass output for {case_id}")
        positive = case.get("case_type") == "new_duplicate_corruption"
        duplicate = str(case.get("duplicate_source_span", {}).get("text") or "") if positive else ""
        seen = "seen" if positive and duplicate.casefold() in train_counts else "unseen" if positive else "control"
        pieces = [int(x.get("subword_piece_count", 0)) for x in new.get("topk_focus", [])]
        max_pieces = max(pieces, default=0)
        tokenization = "one-subword" if max_pieces == 1 else "multi-subword" if max_pieces > 1 else "unobserved"
        old_p1 = old["passes"][0]["output_text"]
        new_p1 = new["passes"][0]["output_text"]
        old_intermediate = [old["passes"][i]["output_text"] == case["target_text"] for i in range(1, 4)]
        new_intermediate = [new["passes"][i]["output_text"] == case["target_text"] for i in range(1, 4)]
        old_p5 = old["passes"][4]["output_text"]
        new_p5 = new["passes"][4]["output_text"]
        old_correct, new_correct = old_p5 == case["target_text"], new_p5 == case["target_text"]
        old_statuses = [old_p1 == case["target_text"], *old_intermediate, old_correct]
        new_statuses = [new_p1 == case["target_text"], *new_intermediate, new_correct]
        first_regression_pass = next(
            (number for number, (before, after) in enumerate(zip(old_statuses, new_statuses), 1)
             if before and not after),
            None,
        )
        classification = (
            "unchanged_correct" if old_correct and new_correct else
            "unchanged_failure" if not old_correct and not new_correct else
            "improvement" if new_correct else "regression"
        )
        row = {
            "case_id": case_id,
            "case_type": case.get("case_type", ""),
            "source_sentence": case["source_text"],
            "gold_corrected_sentence": case["target_text"],
            "duplicated_word_form": duplicate,
            "seen_unseen": seen,
            "function_content": case.get("target_class", "control"),
            "position_group": _case_position_group(case),
            "stratum": case.get("stratum", ""),
            "tokenization_group": tokenization,
            "parent_pass1_output": old_p1,
            "candidate_pass1_output": new_p1,
            "parent_pass5_output": old_p5,
            "candidate_pass5_output": new_p5,
            "parent_pass1_correct": old_p1 == case["target_text"],
            "candidate_pass1_correct": new_p1 == case["target_text"],
            "parent_pass2_correct": old_intermediate[0],
            "candidate_pass2_correct": new_intermediate[0],
            "parent_pass3_correct": old_intermediate[1],
            "candidate_pass3_correct": new_intermediate[1],
            "parent_pass4_correct": old_intermediate[2],
            "candidate_pass4_correct": new_intermediate[2],
            "parent_correct_pass5": old_correct,
            "candidate_correct_pass5": new_correct,
            "regression_timing": (
                f"Pass {first_regression_pass}" if first_regression_pass is not None else ""
            ) if classification == "regression" else "",
            "classification": classification,
            "parent_checkpoint_sha256": parent_sha,
            "candidate_checkpoint_sha256": candidate_sha,
        }
        rows.append(row)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _metric_file(summary: Mapping[str, Any], label: str, checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    passes: dict[str, Any] = {}
    for number in range(1, 6):
        groups = _pass_rows(summary, number)
        positives = _group_metrics(summary, number, "duplicate_corruptions")
        seen = _group_metrics(summary, number, "duplicate_token_coverage=seen")
        unseen = _group_metrics(summary, number, "duplicate_token_coverage=unseen")
        function = _group_metrics(summary, number, "target_class=function")
        content = _group_metrics(summary, number, "target_class=content")
        initial = [r for key, r in groups.items() if key == "stratum=initial_function" or key == "stratum=initial_content"]
        interior = [r for key, r in groups.items() if key.startswith("stratum=interior_")]
        punctuation = [_group_metrics(summary, number, "stratum=punctuation_function")]
        final = [r for key, r in groups.items() if key == "stratum=final_content"]
        one = _group_metrics(summary, number, "subword_bucket=1")
        two = _group_metrics(summary, number, "subword_bucket=2")
        three = _group_metrics(summary, number, "subword_bucket=3+")
        multi = _combine_metric_counts([two, three])
        controls = _group_metrics(summary, number, "identity_controls")
        passes[str(number)] = {
            "duplicate_corruptions": positives,
            "seen": seen,
            "unseen": unseen,
            "function": function,
            "content": content,
            "sentence_initial": _combine_metric_counts(initial),
            "interior": _combine_metric_counts(interior),
            "punctuation_adjacent": _combine_metric_counts(punctuation),
            "sentence_final": _combine_metric_counts(final),
            "one_subword": one,
            "multi_subword": multi,
            "identity_controls": controls,
        }
    return {"checkpoint": checkpoint, "model": label, "by_pass": passes}


def _combine_metric_counts(groups: list[Mapping[str, Any]]) -> dict[str, Any]:
    if not groups:
        return {"n": 0, "exact_matches": 0, "tp": 0, "fp": 0, "fn": 0,
                "precision": 0.0, "recall": 0.0, "f0_5": 0.0}
    merged = {key: sum(float(group.get(key, 0) or 0) for group in groups)
              for key in ("n", "tp", "fp", "fn", "gold_edit_count", "predicted_edit_count", "residual_edits")}
    merged["exact_matches"] = sum(
        float(group.get("exact_matches", group.get("exact_count", 0)) or 0) for group in groups
    )
    tp, fp, fn = merged["tp"], merged["fp"], merged["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    merged["precision"] = precision
    merged["recall"] = recall
    merged["f0_5"] = 1.25 * precision * recall / (0.25 * precision + recall) if 0.25 * precision + recall else 0.0
    return merged


def _identity_comparison(
    rows: list[dict[str, Any]],
    parent_records: list[dict[str, Any]],
    candidate_records: list[dict[str, Any]],
    parent_metrics: Mapping[str, Any],
    candidate_metrics: Mapping[str, Any],
    parent_sha: str,
    candidate_sha: str,
) -> dict[str, Any]:
    identities = [row for row in rows if row["case_type"].startswith("identity_")]
    parent_by_id = {row["case_id"]: row for row in parent_records}
    candidate_by_id = {row["case_id"]: row for row in candidate_records}
    by_pass = {}
    for number in range(1, 6):
        detail = {}
        for kind in ("identity_repeat", "identity_plain", "all_identity_controls"):
            selected = identities if kind == "all_identity_controls" else [r for r in identities if r["case_type"] == kind]
            old_records, new_records = [], []
            for row in selected:
                old = parent_by_id[row["case_id"]]
                new = candidate_by_id[row["case_id"]]
                old_output = old["passes"][number - 1]["output_text"]
                new_output = new["passes"][number - 1]["output_text"]
                old_counts = paired._score_one(row["source_sentence"], row["gold_corrected_sentence"], old_output)
                new_counts = paired._score_one(row["source_sentence"], row["gold_corrected_sentence"], new_output)
                old_records.append((old_output == row["gold_corrected_sentence"], old_counts))
                new_records.append((new_output == row["gold_corrected_sentence"], new_counts))
            detail[kind] = {
                "n": len(selected),
                "parent_exact_preserved": sum(x[0] for x in old_records),
                "candidate_exact_preserved": sum(x[0] for x in new_records),
                "parent_false_deletion_operations": sum(x[1]["delete_fp"] for x in old_records),
                "candidate_false_deletion_operations": sum(x[1]["delete_fp"] for x in new_records),
                "parent_false_deletion_cases": sum(x[1]["delete_fp"] > 0 for x in old_records),
                "candidate_false_deletion_cases": sum(x[1]["delete_fp"] > 0 for x in new_records),
                "parent_collateral_edit_operations": sum(x[1]["fp"] for x in old_records),
                "candidate_collateral_edit_operations": sum(x[1]["fp"] for x in new_records),
                "parent_changed_output_cases": sum(not x[0] for x in old_records),
                "candidate_changed_output_cases": sum(not x[0] for x in new_records),
            }
        by_pass[str(number)] = detail
    detail_rows = []
    for row in identities:
        case_id = row["case_id"]
        old, new = parent_by_id[case_id], candidate_by_id[case_id]
        detail_rows.append({
            "case_id": case_id,
            "case_type": row["case_type"],
            "source_sentence": row["source_sentence"],
            "parent_outputs": [p["output_text"] for p in old["passes"]],
            "candidate_outputs": [p["output_text"] for p in new["passes"]],
            "parent_checkpoint_sha256": parent_sha,
            "candidate_checkpoint_sha256": candidate_sha,
        })
    return {
        "parent_checkpoint_sha256": parent_sha,
        "candidate_checkpoint_sha256": candidate_sha,
        "case_count": len(identities),
        "by_pass": by_pass,
        "cases": detail_rows,
    }


def _regression_analysis(rows: list[dict[str, Any]]) -> dict[str, Any]:
    regressions = [
        row for row in rows
        if row["case_type"] == "new_duplicate_corruption" and row["classification"] == "regression"
    ]
    categories = {
        "seen": sum(row["seen_unseen"] == "seen" for row in regressions),
        "unseen": sum(row["seen_unseen"] == "unseen" for row in regressions),
        "function": sum(row["function_content"] == "function" for row in regressions),
        "content": sum(row["function_content"] == "content" for row in regressions),
        "sentence_initial": sum(row["position_group"] == "sentence-initial" for row in regressions),
        "interior": sum(row["position_group"] == "interior" for row in regressions),
        "sentence_final": sum(row["position_group"] == "sentence-final" for row in regressions),
        "punctuation_adjacent": sum(row["position_group"] == "punctuation-adjacent" for row in regressions),
        "one_subword": sum(row["tokenization_group"] == "one-subword" for row in regressions),
        "multi_subword": sum(row["tokenization_group"] == "multi-subword" for row in regressions),
    }
    return {
        "total": len(regressions),
        "already_present_at_pass1": sum(row["regression_timing"] == "Pass 1" for row in regressions),
        "appeared_only_during_passes2_to5": sum(row["regression_timing"] != "Pass 1" for row in regressions),
        "old_seen_function_word_regressions": sum(
            row["seen_unseen"] == "seen" and row["function_content"] == "function" for row in regressions
        ),
        "category_counts_overlapping": categories,
    }


def _representative_improvements(rows: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
    positives = [
        row for row in rows
        if row["case_type"] == "new_duplicate_corruption" and row["classification"] == "improvement"
    ]
    selected: list[dict[str, Any]] = []
    for predicate in (
        lambda r: r["seen_unseen"] == "unseen",
        lambda r: r["function_content"] == "content",
        lambda r: r["position_group"] == "sentence-initial",
        lambda r: r["tokenization_group"] == "multi-subword",
    ):
        match = next((row for row in positives if predicate(row) and row not in selected), None)
        if match is not None:
            selected.append(match)
    for row in positives:
        if len(selected) >= limit:
            break
        if row not in selected:
            selected.append(row)
    return selected[:limit]


def _historical_parent_comparison(
    path: Path,
    facts_path: Path,
    cases: list[dict[str, Any]],
    parent_predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    facts_checkpoint = facts.get("checkpoint", {})
    if facts_checkpoint.get("sha256") != EXPECTED_PARENT_SHA256:
        raise ValueError("historical parent run does not identify the expected Stage-3 checkpoint")
    if facts.get("cases_sha256") != EXPECTED_STRESS_SHA256 or facts.get("case_count") != 120:
        raise ValueError("historical parent facts do not identify the frozen 120-case suite")
    if facts.get("predictions_sha256") != EXPECTED_HISTORICAL_PARENT_TRACE_SHA256:
        raise ValueError("historical parent prediction trace SHA differs from the recorded report")
    if _sha256(path) != EXPECTED_HISTORICAL_PARENT_TRACE_SHA256:
        raise ValueError("historical parent trace file hash differs from the recorded report")
    prior = _read_jsonl(path)
    current_by_id = {row["case_id"]: row for row in parent_predictions}
    prior_by_id = {row["case_id"]: row for row in prior}
    if set(prior_by_id) != set(current_by_id) or set(current_by_id) != {case["case_id"] for case in cases}:
        raise ValueError("historical parent trace case IDs differ from current frozen suite")
    differences = []
    by_pass = {}
    for pass_index in range(5):
        matched = 0
        for case in cases:
            case_id = case["case_id"]
            old_outputs = prior_by_id[case_id].get("passes", [])
            now_outputs = current_by_id[case_id].get("passes", [])
            if len(old_outputs) != 5 or len(now_outputs) != 5:
                raise ValueError(f"incomplete historical/current parent trace for {case_id}")
            same = old_outputs[pass_index]["output_text"] == now_outputs[pass_index]["output_text"]
            matched += int(same)
            if not same:
                differences.append({
                    "case_id": case_id,
                    "pass": pass_index + 1,
                    "historical_output": old_outputs[pass_index]["output_text"],
                    "recomputed_output": now_outputs[pass_index]["output_text"],
                    "parent_checkpoint_sha256": EXPECTED_PARENT_SHA256,
                })
        by_pass[str(pass_index + 1)] = {"matched_cases": matched, "total_cases": len(cases)}
    return {
        "historical_trace_sha256": _sha256(path),
        "historical_checkpoint_sha256": facts_checkpoint["sha256"],
        "all_pass_outputs_identical": not differences,
        "by_pass": by_pass,
        "difference_count": len(differences),
        "differences": differences,
    }


def _validate_historical_parent_artifacts(path: Path, facts_path: Path, cases: list[dict[str, Any]]) -> None:
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    if facts.get("checkpoint", {}).get("sha256") != EXPECTED_PARENT_SHA256:
        raise ValueError("historical parent facts do not identify the expected Stage-3 checkpoint")
    if facts.get("cases_sha256") != EXPECTED_STRESS_SHA256 or facts.get("case_count") != len(cases):
        raise ValueError("historical parent facts do not identify the frozen 120-case stress suite")
    if facts.get("predictions_sha256") != EXPECTED_HISTORICAL_PARENT_TRACE_SHA256:
        raise ValueError("historical parent facts contain an unexpected prediction trace hash")
    if _sha256(path) != EXPECTED_HISTORICAL_PARENT_TRACE_SHA256:
        raise ValueError("historical parent prediction trace SHA differs from its recorded identity")
    historical_ids = [row.get("case_id") for row in _read_jsonl(path)]
    expected_ids = [row.get("case_id") for row in cases]
    if set(historical_ids) != set(expected_ids) or len(historical_ids) != len(expected_ids):
        raise ValueError("historical parent trace case IDs differ from the frozen suite")


def _focused_decision(parent: Mapping[str, Any], candidate: Mapping[str, Any], identity: Mapping[str, Any]) -> tuple[str, str]:
    p1_old, p1_new = parent["by_pass"]["1"], candidate["by_pass"]["1"]
    p5_old, p5_new = parent["by_pass"]["5"], candidate["by_pass"]["5"]
    unseen_gain = p5_new["unseen"]["exact_matches"] - p5_old["unseen"]["exact_matches"]
    content_gain = p5_new["content"]["exact_matches"] - p5_old["content"]["exact_matches"]
    total_gain = p5_new["duplicate_corruptions"]["exact_matches"] - p5_old["duplicate_corruptions"]["exact_matches"]
    seen_losses = p5_old["seen"]["exact_matches"] - p5_new["seen"]["exact_matches"]
    id5 = identity["by_pass"]["5"]["all_identity_controls"]
    identity_delete_increase = (
        id5["candidate_false_deletion_operations"] - id5["parent_false_deletion_operations"]
    )
    identity_safe = identity_delete_increase <= 2 and id5["candidate_exact_preserved"] >= id5["parent_exact_preserved"] - 2
    old_seen_safe = seen_losses <= 5
    meaningful_gain = unseen_gain >= 3 or content_gain >= 3 or total_gain >= 5
    any_gain = unseen_gain > 0 or content_gain > 0 or total_gain > 0
    precision_ok = p5_new["duplicate_corruptions"]["precision"] >= p5_old["duplicate_corruptions"]["precision"] - 0.05
    if meaningful_gain and identity_safe and old_seen_safe and precision_ok:
        return (
            "DUPLICATE IMPROVEMENT CONFIRMED",
            "Pass-5 unseen/content/overall gains meet the focused materiality gate; identity controls, seen forms, and precision remain within the stated bounds.",
        )
    if any_gain:
        return (
            "DUPLICATE IMPROVEMENT PROMISING BUT MIXED",
            f"Some duplicate gains appeared, while one or more materiality/safety checks remain mixed (seen losses={seen_losses}, identity false-deletion change={identity_delete_increase}, precision gate={precision_ok}).",
        )
    return (
        "DUPLICATE IMPROVEMENT NOT CONFIRMED",
        "Unseen/content gains and overall Pass-5 exact recovery did not meet the focused evidence gate; defer the full DEV regression run and revise the bounded experiment.",
    )


def _render_report(summary: Mapping[str, Any]) -> str:
    parent = summary["parent_metrics"]
    candidate = summary["candidate_metrics"]
    lines = [
        "# Focused evaluation of bounded duplicate correction",
        "",
        f"Generated: {summary['created_utc']}",
        "",
        "## Experiment identity",
        "",
        f"- Parent checkpoint SHA-256: `{summary['parent_checkpoint']['sha256']}`",
        f"- Candidate checkpoint SHA-256: `{summary['candidate_checkpoint']['sha256']}`",
        f"- Candidate run: `{summary['candidate_run_id']}`; experiment `{summary['candidate_experiment']}`; 3,200 examples (1,280 diversified duplicate + 1,920 replay), 400 micro-batches, 100 optimizer updates, one bounded epoch.",
        f"- Frozen stress suite: `{summary['stress_suite']['rows']}` rows, SHA-256 `{summary['stress_suite']['sha256']}`; 100 positive corruptions and 20 identity controls.",
        f"- Evaluator commit: FILLY `{summary['evaluator_commits'].get('filly')}`, Grammar-Error-Correction `{summary['evaluator_commits'].get('gec')}`. Code fingerprint: `{summary['evaluator_code_fingerprint_sha256']}`.",
        f"- Parent run source snapshot SHA-256: `{summary.get('runtime_source_provenance', {}).get('parent_loaded_runner_snapshot', {}).get('sha256')}`. Candidate adapter: `{summary.get('runtime_source_provenance', {}).get('candidate_adapter', {}).get('path')}` SHA-256 `{summary.get('runtime_source_provenance', {}).get('candidate_adapter', {}).get('sha256')}`. Current report helper SHA-256: `{summary.get('runtime_source_provenance', {}).get('focused_report_helper_sha256')}`.",
        f"- Inference: device `{summary['inference_settings']['device']}`, five dependent native FILLY passes, unchanged checkpoint decoder thresholds, preprocessing, sentence handling and tokenizer.",
        "- Candidate validator adapter was explicitly user-authorized. It validated candidate provenance and tensor schema against pinned envelopes; native candidate loading still performed a strict full-state load and native five-pass inference.",
        "- `final_test_opened = false`.",
        "",
        "## CPU benchmark",
        "",
        f"The first {summary['benchmark']['cases_per_checkpoint']} cases per checkpoint covered {', '.join(summary['benchmark']['strata'])}. Each checkpoint was loaded once. Parent benchmark was {summary['benchmark']['parent_benchmark_seconds_rounded']:.1f}s rounded (~{summary['benchmark']['parent_mean_case_seconds_approx_from_rounded_benchmark']:.2f}s/case); candidate load was {summary['benchmark']['candidate_load_seconds']:.1f}s and its benchmark was {summary['benchmark']['candidate_benchmark_seconds']:.2f}s ({summary['benchmark']['candidate_mean_case_seconds']:.2f}s/case). Parent 120-case inference is approximately {summary['benchmark']['parent_inference_seconds_approx']:.0f}s based on the saved trace window; the process-window remainder is approximately {summary['benchmark']['parent_pre_inference_overhead_seconds_approx']:.0f}s and combines startup/load with other overhead (parent model-load time was not isolated). Candidate 120-case inference measured {summary['benchmark']['candidate_full_inference_seconds']:.1f}s. The paired 240-case projection including estimated loads/overhead was {summary['benchmark']['projected_total_seconds']:.1f}s ({summary['benchmark']['projected_total_minutes']:.1f} min); the completed paired runtime estimate was {summary['benchmark']['completed_pair_runtime_estimate_seconds']:.1f}s ({summary['benchmark']['completed_pair_runtime_estimate_minutes']:.2f} min). Combined inference-only time was approximately {summary['benchmark']['focused_inference_seconds']:.1f}s.",
        f"Candidate forward hooks observed {summary['benchmark']['candidate_forward_calls']} forwards; eval mode and `torch.inference_mode()` were true for every candidate forward. The interrupted parent run did not persist its forward-hook observations. Its 120-by-5 saved outputs match the preserved historical trace at every pass.",
        "",
        "## Pass-by-pass duplicate comparison",
        "",
        "| Pass | Model | TP | FP | FN | Precision | Recall | F0.5 | Exact / 100 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for number in range(1, 6):
        for label, metrics in (("Parent", parent), ("Candidate", candidate)):
            values = metrics["by_pass"][str(number)]["duplicate_corruptions"]
            lines.append(
                f"| {number} | {label} | {values.get('tp', 0)} | {values.get('fp', 0)} | {values.get('fn', 0)} | "
                f"{values.get('precision', 0):.4f} | {values.get('recall', 0):.4f} | {values.get('f0_5', 0):.4f} | "
                f"{values.get('exact_matches', 0)}/100 |"
            )
    lines.extend([
        "", "## Seen/unseen, function/content, position, and subword groups", "",
        "Here, **unseen** means the duplicate form was absent from the original 15-form Stage-3 TRAIN inventory used for this frozen grouping. It does not establish that the form was absent from the diversified candidate TRAIN examples.", "",
    ])
    for number in (1, 5):
        lines.append(f"### Pass {number}")
        lines.append("")
        lines.append("| Group | Parent | Candidate |")
        lines.append("|---|---:|---:|")
        for key, label in (("seen", "Seen duplicate forms"), ("unseen", "Unseen duplicate forms"),
                           ("function", "Function words"), ("content", "Content words"),
                           ("sentence_initial", "Sentence-initial"), ("interior", "Interior"),
                           ("sentence_final", "Sentence-final"), ("punctuation_adjacent", "Punctuation-adjacent"),
                           ("one_subword", "One subword"),
                           ("multi_subword", "Multiple subwords")):
            a, b = parent["by_pass"][str(number)][key], candidate["by_pass"][str(number)][key]
            lines.append(f"| {label} | {a.get('exact_matches', 0)}/{a.get('n', 0)} | {b.get('exact_matches', 0)}/{b.get('n', 0)} |")
        lines.append("")
    improvements = summary["improvement_count"]
    regressions = summary["regression_count"]
    regression_analysis = summary["regression_analysis"]
    lines.extend([
        "## Improvements and regressions",
        "",
        f"Pass-5 exact improvements (parent failed, candidate succeeded): **{improvements}**. Regressions (parent succeeded, candidate failed): **{regressions}**. Full per-case rows and separate lists are in the machine-readable CSVs.",
        "Improvement counts by focus group (overlapping): " + ", ".join(
            f"{name.replace('_', ' ')} {count}"
            for name, count in summary["improvement_category_counts_overlapping"].items()
        ) + ".",
        f"Of the regressions, **{regression_analysis['already_present_at_pass1']}** were already present at Pass 1 and **{regression_analysis['appeared_only_during_passes2_to5']}** first appeared during later passes. Old seen function-word regressions: **{regression_analysis['old_seen_function_word_regressions']}**.",
        f"Candidate Pass 1 exact cases: {candidate['by_pass']['1']['duplicate_corruptions'].get('exact_matches', 0)}/100; Pass 5 exact cases: {candidate['by_pass']['5']['duplicate_corruptions'].get('exact_matches', 0)}/100. Of the Pass-1 exact cases, **{summary.get('candidate_pass1_correct_lost_by_pass5_count', 0)}** were incorrect by Pass 5; {summary.get('candidate_pass1_to_pass5_recovered_count', 0)} cases recovered from incorrect at Pass 1 to correct at Pass 5.",
        "Regression category counts (groups can overlap): " + ", ".join(
            f"{name.replace('_', ' ')} {count}" for name, count in regression_analysis["category_counts_overlapping"].items()
        ) + ".",
        "",
        "Representative Pass-5 exact improvements:",
        "",
        "| Case | Group | Source → gold | Parent P1 → P5 | Candidate P1 → P5 |",
        "|---|---|---|---|---|",
    ])
    if summary["improvement_examples"]:
        for row in summary["improvement_examples"][:8]:
            group = ", ".join(x for x in (row["seen_unseen"], row["function_content"], row["position_group"], row["tokenization_group"]) if x not in {"control", "unobserved"})
            lines.append(
                f"| {row['case_id']} | {group} | {row['source_sentence']} → {row['gold_corrected_sentence']} | "
                f"{row['parent_pass1_output']} → {row['parent_pass5_output']} | "
                f"{row['candidate_pass1_output']} → {row['candidate_pass5_output']} |"
            )
    else:
        lines.append("| — | No exact improvements | — | — | — |")
    lines.extend([
        "",
        f"Representative Pass-5 regressions (parent correct, candidate failed; total {summary['regression_count']}):",
        "",
        "| Case | Group | Source to gold | Parent P1 to P5 | Candidate P1 to P5 |",
        "|---|---|---|---|---|",
    ])
    regression_examples = summary.get("regression_examples", [])
    if regression_examples:
        for row in regression_examples[:5]:
            group = ", ".join(x for x in (row["seen_unseen"], row["function_content"], row["position_group"], row["tokenization_group"]) if x not in {"control", "unobserved"})
            lines.append(
                f"| {row['case_id']} | {group} | {row['source_sentence']} to {row['gold_corrected_sentence']} | "
                f"{row['parent_pass1_output']} to {row['parent_pass5_output']} | "
                f"{row['candidate_pass1_output']} to {row['candidate_pass5_output']} |"
            )
    else:
        lines.append("| — | No Pass-5 regressions | — | — | — |")
    lines.extend([
        "",
        f"Candidate-correct-at-Pass-1 cases lost by Pass 5 (total {summary.get('candidate_pass1_correct_lost_by_pass5_count', 0)}):",
        "",
        "| Case | Group | Source to gold | Candidate P1 to P5 |",
        "|---|---|---|---|",
    ])
    p1_loss_examples = summary.get("candidate_pass1_correct_lost_by_pass5_examples", [])
    if p1_loss_examples:
        for row in p1_loss_examples[:5]:
            group = ", ".join(x for x in (row["seen_unseen"], row["function_content"], row["position_group"], row["tokenization_group"]) if x not in {"control", "unobserved"})
            lines.append(
                f"| {row['case_id']} | {group} | {row['source_sentence']} to {row['gold_corrected_sentence']} | "
                f"{row['candidate_pass1_output']} to {row['candidate_pass5_output']} |"
            )
    else:
        lines.append("| — | None | — | — |")
    lines.extend([
        "",
        f"Representative candidate failures remaining after Pass 5 (total {summary['remaining_failure_count']} of 100):",
        "",
        "| Case | Group | Source to gold | Parent P5 | Candidate P1 to P5 |",
        "|---|---|---|---|---|",
    ])
    remaining_examples = summary.get("remaining_failure_examples", [])
    if remaining_examples:
        for row in remaining_examples[:5]:
            group = ", ".join(x for x in (row["seen_unseen"], row["function_content"], row["position_group"], row["tokenization_group"]) if x not in {"control", "unobserved"})
            lines.append(
                f"| {row['case_id']} | {group} | {row['source_sentence']} to {row['gold_corrected_sentence']} | "
                f"{row['parent_pass5_output']} | {row['candidate_pass1_output']} to {row['candidate_pass5_output']} |"
            )
    else:
        lines.append("| — | No remaining failures | — | — | — |")
    lines.extend([
        "",
        f"The recomputed parent trace matched the preserved historical trace at every pass: **{summary['historical_parent_trace']['all_pass_outputs_identical']}** ({summary['historical_parent_trace']['difference_count']} differing case-pass outputs).",
        "",
        "## Identity controls",
        "",
        "| Pass | Control group | Parent exact | Candidate exact | Parent false deletions | Candidate false deletions | Parent collateral edits | Candidate collateral edits |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for number in range(1, 6):
        for kind, label in (("all_identity_controls", "All"), ("identity_repeat", "Natural repeats"), ("identity_plain", "Plain identities")):
            v = summary["identity_comparison"]["by_pass"][str(number)][kind]
            lines.append(
                f"| {number} | {label} | {v['parent_exact_preserved']}/{v['n']} | {v['candidate_exact_preserved']}/{v['n']} | "
                f"{v['parent_false_deletion_operations']} | {v['candidate_false_deletion_operations']} | "
                f"{v['parent_collateral_edit_operations']} | {v['candidate_collateral_edit_operations']} |"
            )
    lines.extend([
        "",
        "## Interpretation and focused decision",
        "",
        "**Did bounded fine-tuning generalize duplicate correction beyond its previous narrow lexical coverage?** "
        + summary["interpretation"],
        "",
        f"**{summary['focused_decision']}**",
        "",
        summary["decision_reason"],
        "",
        f"Predefined aggregate gate checks: **{'passed' if summary.get('decision_review', {}).get('predefined_aggregate_gate_passed') else 'not fully passed'}**. The final label also reflects the reviewed case-level regression pattern and identity-control edits. Identity-control false-deletion operations changed by {summary.get('decision_review', {}).get('identity_false_deletion_operation_change', 'unknown')}; collateral edit operations changed by {summary.get('decision_review', {}).get('identity_collateral_edit_operation_change', 'unknown')}.",
        "",
        f"Next step: **{summary['recommended_next_step']}**",
        "",
        "The optional historical 75-row diagnostic was skipped because that saved sample is synthetic-TEST-derived and final TEST remains sealed. The metadata-repair artifact after the bounded run is recorded as bookkeeping; training was not repeated.",
        "",
        "Full 50,400-row Stage 3 DEV regression evaluation was NOT run.",
        "",
        "Production `best.pt` was not modified or promoted. No training or optimizer step was executed.",
        "",
        "## Output files",
        "",
        f"Machine-readable artifacts: `{summary['artifact_directory']}`. This report: `{summary['report_path']}`.",
    ])
    return "\n".join(lines) + "\n"


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if sys.version_info[:2] not in {(3, 11), (3, 14)}:
        raise RuntimeError(f"use the validated local Python 3.11 or explicitly validated 3.14 environment; found {platform.python_version()}")
    parent = _checkpoint_preflight(args.baseline_checkpoint.resolve(), EXPECTED_PARENT_SHA256, EXPECTED_PARENT_SIZE, "parent")
    candidate = _checkpoint_preflight(args.candidate_checkpoint.resolve(), EXPECTED_CANDIDATE_SHA256, EXPECTED_CANDIDATE_SIZE, "candidate")
    cases = paired.load_stress_cases(args.stress_cases.resolve(), args.stress_manifest.resolve())
    actual_suite_sha = _sha256(args.stress_cases.resolve())
    if actual_suite_sha != EXPECTED_STRESS_SHA256:
        raise ValueError("frozen duplicate stress suite SHA differs from the expected preserved artifact")
    train_counts = paired.load_training_duplicate_counts(args.historical_train_distribution.resolve())
    if len([case for case in cases if case.get("case_type") == "new_duplicate_corruption"]) != 100:
        raise ValueError("the frozen stress suite must contain 100 positive corruptions")
    if len([case for case in cases if str(case.get("case_type", "")).startswith("identity_")]) != 20:
        raise ValueError("the frozen stress suite must contain 20 identity controls")
    _validate_historical_parent_artifacts(
        args.historical_predictions.resolve(), args.historical_facts.resolve(), cases,
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"focused evaluation output directory is not empty: {output_dir}")
    args.report_path.parent.mkdir(parents=True, exist_ok=True)

    benchmark_indices = _benchmark_indices(cases)
    parent_service, parent_signature, parent_vocab, parent_load, parent_observed, parent_hook = _new_service(
        "parent", args.baseline_checkpoint.resolve(), expected_sha256=EXPECTED_PARENT_SHA256,
        device=args.device,
    )
    try:
        parent_predictions, parent_timing = _run_cases(
            parent_service, cases, benchmark_indices=benchmark_indices,
            label="parent", observed=parent_observed,
            checkpoint_sha256=parent["sha256"],
            prediction_path=output_dir / "parent_duplicate_stress_predictions.jsonl",
            project_pair_seconds=lambda mean: mean * len(cases) * 2 + parent_load * 2,
        )
    except RuntimeBudgetExceeded as exc:
        _write_json(output_dir / "preflight_projection.json", {
            "status": "STOPPED_OVER_ONE_HOUR_GATE",
            "message": str(exc),
            **exc.projection,
            "parent_checkpoint_sha256": parent["sha256"],
            "candidate_checkpoint_sha256": candidate["sha256"],
            "benchmark_case_ids": [cases[i]["case_id"] for i in benchmark_indices],
            "parent_load_seconds": parent_load,
            "final_test_opened": False,
            "full_dev_run": False,
        })
        raise
    finally:
        parent_hook.remove()
    parent_signature["model_load_seconds"] = parent_load
    del parent_service
    gc.collect()

    historical = _historical_parent_comparison(
        args.historical_predictions.resolve(), args.historical_facts.resolve(), cases, parent_predictions,
    )
    if historical["difference_count"]:
        difference_rows = [
            {**row, "parent_checkpoint_sha256": parent["sha256"], "candidate_checkpoint_sha256": candidate["sha256"]}
            for row in historical["differences"]
        ]
        _write_csv(output_dir / "historical_parent_trace_differences.csv", difference_rows)
        _write_json(output_dir / "parent_trace_mismatch.json", {
            "status": "STOPPED_BEFORE_CANDIDATE_INFERENCE",
            "parent_checkpoint_sha256": parent["sha256"],
            "candidate_checkpoint_sha256": candidate["sha256"],
            "historical_parent_trace": historical,
            "explanation": "The recomputed parent differs from the preserved parent report. Candidate deltas are withheld until this discrepancy is investigated.",
            "final_test_opened": False,
            "full_dev_run": False,
        })
        raise RuntimeError(
            f"recomputed parent differs from the historical trace in {historical['difference_count']} case-pass outputs; "
            "candidate inference was withheld"
        )

    # The first estimate includes two full 120-case inferences and two model
    # loads; a candidate-specific benchmark refines it after its single load.
    preliminary_projection = parent_timing["projected_total_seconds"]
    if preliminary_projection > MAX_PROJECTED_SECONDS:
        projection = {
            "status": "STOPPED_OVER_ONE_HOUR_GATE",
            "projected_total_seconds": preliminary_projection,
            "parent_checkpoint_sha256": parent["sha256"],
            "candidate_checkpoint_sha256": candidate["sha256"],
            "parent_benchmark": parent_timing,
            "final_test_opened": False,
            "full_dev_run": False,
        }
        _write_json(output_dir / "preflight_projection.json", projection)
        raise RuntimeBudgetExceeded(f"paired 240-case projection {preliminary_projection:.1f}s exceeds 3600s")

    candidate_service, candidate_signature, candidate_vocab, candidate_load, candidate_observed, candidate_hook = _new_service(
        "candidate", args.candidate_checkpoint.resolve(), expected_sha256=EXPECTED_CANDIDATE_SHA256,
        device=args.device,
        expected_baseline_signature=parent_signature,
        expected_baseline_vocab=parent_vocab,
    )
    try:
        candidate_predictions, candidate_timing = _run_cases(
            candidate_service, cases, benchmark_indices=benchmark_indices,
            label="candidate", observed=candidate_observed,
            checkpoint_sha256=candidate["sha256"],
            prediction_path=output_dir / "candidate_duplicate_stress_predictions.jsonl",
            project_pair_seconds=lambda mean: (
                parent_load + parent_timing["full_inference_seconds"]
                + candidate_load + mean * len(cases)
            ),
        )
    except RuntimeBudgetExceeded as exc:
        _write_json(output_dir / "preflight_projection.json", {
            "status": "STOPPED_OVER_ONE_HOUR_GATE",
            "message": str(exc),
            **exc.projection,
            "parent_checkpoint_sha256": parent["sha256"],
            "candidate_checkpoint_sha256": candidate["sha256"],
            "parent_benchmark": parent_timing,
            "candidate_benchmark": candidate_timing if "candidate_timing" in locals() else None,
            "candidate_load_seconds": candidate_load,
            "final_test_opened": False,
            "full_dev_run": False,
        })
        raise
    finally:
        candidate_hook.remove()
    candidate_signature["model_load_seconds"] = candidate_load
    paired._require_candidate_compatibility(parent_signature, candidate_signature, parent_vocab, candidate_vocab)
    del candidate_service
    gc.collect()

    elapsed_inference = parent_timing["full_inference_seconds"] + candidate_timing["full_inference_seconds"]
    projected_total = candidate_timing["projected_total_seconds"]
    if projected_total > MAX_PROJECTED_SECONDS:
        _write_json(output_dir / "preflight_projection.json", {
            "status": "STOPPED_OVER_ONE_HOUR_GATE",
            "projected_total_seconds": projected_total,
            "parent_checkpoint_sha256": parent["sha256"],
            "candidate_checkpoint_sha256": candidate["sha256"],
            "parent_benchmark": parent_timing,
            "candidate_benchmark": candidate_timing,
            "final_test_opened": False,
            "full_dev_run": False,
        })
        raise RuntimeBudgetExceeded(f"paired measured projection {projected_total:.1f}s exceeds 3600s")

    parent_facts, parent_records = diagnostic_summary.summarize(cases, parent_predictions, train_counts)
    candidate_facts, candidate_records = diagnostic_summary.summarize(cases, candidate_predictions, train_counts)
    parent_metric_file = _metric_file(parent_facts, "parent", parent_signature)
    candidate_metric_file = _metric_file(candidate_facts, "candidate", candidate_signature)
    row_comparison = _paired_rows(
        cases, parent_predictions, candidate_predictions, train_counts,
        parent["sha256"], candidate["sha256"],
    )
    identity = _identity_comparison(
        row_comparison, parent_predictions, candidate_predictions,
        parent_metric_file, candidate_metric_file, parent["sha256"], candidate["sha256"],
    )
    improvements = [r for r in row_comparison if r["case_type"] == "new_duplicate_corruption" and r["classification"] == "improvement"]
    regressions = [r for r in row_comparison if r["case_type"] == "new_duplicate_corruption" and r["classification"] == "regression"]
    remaining = [r for r in row_comparison if r["case_type"] == "new_duplicate_corruption" and not r["candidate_correct_pass5"]]

    # The operational gate requires at least a three-case unseen/content gain,
    # or five extra exact repairs overall, while keeping identity and legacy
    # seen-form behavior within two/five cases respectively.
    parent_metric_file["checkpoint_sha256"] = parent["sha256"]
    candidate_metric_file["checkpoint_sha256"] = candidate["sha256"]
    decision, reason = _focused_decision(
        parent_metric_file,
        {**candidate_metric_file, "case_comparison_rows": row_comparison},
        identity,
    )
    if historical["difference_count"]:
        reason += " The recomputed parent differs from the preserved historical trace; inspect historical_parent_trace_differences.csv before interpreting candidate deltas."
    recommendation = (
        "Run full Stage 3 DEV regression evaluation on Colab GPU next."
        if decision == "DUPLICATE IMPROVEMENT CONFIRMED" else
        "Examine the exact failure pattern and decide whether to run the full DEV regression or another bounded experiment."
        if decision == "DUPLICATE IMPROVEMENT PROMISING BUT MIXED" else
        "Revise the bounded duplicate experiment before spending compute on full DEV."
    )
    fingerprint = paired.evaluator_code_fingerprint()
    runner_fingerprint = {"path": str(Path(__file__).resolve()), "sha256": _sha256(Path(__file__).resolve())}
    fingerprint["focused_runner"] = runner_fingerprint
    fingerprint_sha = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    created_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    summary: dict[str, Any] = {
        "schema_version": 1,
        "created_utc": created_utc,
        "candidate_run_id": EXPECTED_CANDIDATE_RUN_ID,
        "candidate_experiment": EXPECTED_CANDIDATE_EXPERIMENT,
        "candidate_training_provenance": {
            "training_examples": 3_200,
            "diversified_duplicate_cases": 1_280,
            "ordinary_stage3_replay_cases": 1_920,
            "micro_batches": 400,
            "optimizer_updates": 100,
            "epochs": 1,
            "metadata_repair_artifact": "present; outer bookkeeping repair after successful training, no retraining performed",
        },
        "parent_checkpoint": parent_signature,
        "candidate_checkpoint": candidate_signature,
        "stress_suite": {"path": str(args.stress_cases.resolve()), "rows": len(cases), "sha256": actual_suite_sha,
                         "positives": 100, "identity_controls": 20},
        "historical_training_duplicate_distribution": {
            "path": str(args.historical_train_distribution.resolve()),
            "sha256": _sha256(args.historical_train_distribution.resolve()),
            "unique_seen_forms": len(train_counts),
        },
        "historical_parent_trace": historical,
        "evaluator_commits": {"filly": _git_commit(FILLY_ROOT), "gec": _git_commit(WORKSPACE_ROOT / "Grammar-Error-Correction")},
        "evaluator_code_fingerprint": fingerprint,
        "evaluator_code_fingerprint_sha256": fingerprint_sha,
        "inference_settings": {
            "device": args.device,
            "passes": 5,
            "sentence_handling": "native GECService sequential passes; fixed initial sentence slots",
            "decoder": parent_signature["decoder"],
            "same_tokenizer_vocab_config_preprocessing": True,
            "torch_inference_mode": True,
        },
        "benchmark": {
            "cases_per_checkpoint": BENCHMARK_CASES,
            "strata": parent_timing["benchmark_strata"],
            "parent_load_seconds": parent_load,
            "candidate_load_seconds": candidate_load,
            "parent_mean_case_seconds": parent_timing["benchmark_mean_seconds_per_case"],
            "candidate_mean_case_seconds": candidate_timing["benchmark_mean_seconds_per_case"],
            "parent_full_inference_seconds": parent_timing["full_inference_seconds"],
            "candidate_full_inference_seconds": candidate_timing["full_inference_seconds"],
            "focused_inference_seconds": elapsed_inference,
            "projected_total_seconds": projected_total,
            "projected_total_minutes": projected_total / 60,
            "parent_eval_verified": parent_timing["model_eval_mode_verified"],
            "candidate_eval_verified": candidate_timing["model_eval_mode_verified"],
            "parent_inference_mode_verified": parent_timing["torch_inference_mode_verified"],
            "candidate_inference_mode_verified": candidate_timing["torch_inference_mode_verified"],
            "parent_forward_calls": parent_timing["forward_calls"],
            "candidate_forward_calls": candidate_timing["forward_calls"],
            "checkpoint_loaded_once_per_model": True,
        },
        "parent_metrics": parent_metric_file,
        "candidate_metrics": candidate_metric_file,
        "identity_comparison": identity,
        "improvement_count": len(improvements),
        "improvement_category_counts_overlapping": {
            "unseen": sum(r["seen_unseen"] == "unseen" for r in improvements),
            "content": sum(r["function_content"] == "content" for r in improvements),
            "sentence_initial": sum(r["position_group"] == "sentence-initial" for r in improvements),
            "multi_subword": sum(r["tokenization_group"] == "multi-subword" for r in improvements),
        },
        "regression_count": len(regressions),
        "regression_analysis": _regression_analysis(row_comparison),
        "remaining_failure_count": len(remaining),
        "improvement_examples": _representative_improvements(row_comparison),
        "unseen_improvements": [r for r in improvements if r["seen_unseen"] == "unseen"],
        "content_improvements": [r for r in improvements if r["function_content"] == "content"],
        "sentence_initial_improvements": [r for r in improvements if r["position_group"] == "sentence-initial"],
        "multi_subword_improvements": [r for r in improvements if r["tokenization_group"] == "multi-subword"],
        "focused_decision": decision,
        "decision_reason": reason,
        "interpretation": (
            f"Pass 5 changed unseen corrections from {parent_metric_file['by_pass']['5']['unseen']['exact_matches']}/"
            f"{parent_metric_file['by_pass']['5']['unseen']['n']} to {candidate_metric_file['by_pass']['5']['unseen']['exact_matches']}/"
            f"{candidate_metric_file['by_pass']['5']['unseen']['n']}; content corrections from "
            f"{parent_metric_file['by_pass']['5']['content']['exact_matches']}/50 to "
            f"{candidate_metric_file['by_pass']['5']['content']['exact_matches']}/50."
        ),
        "recommended_next_step": recommendation,
        "full_50_400_row_stage3_dev_run": False,
        "final_test_opened": False,
        "production_best_pt_modified": False,
        "training_or_optimizer_step_run": False,
        "optional_historical_75_row_diagnostic": "skipped: saved sample is synthetic-TEST-derived; final TEST remains sealed",
        "metadata_repair_interpretation": "bookkeeping repair after successful bounded training; no retraining performed",
        "artifact_directory": str(output_dir),
        "report_path": str(args.report_path.resolve()),
    }

    _write_json(output_dir / "duplicate_parent_pass_metrics.json", parent_metric_file)
    _write_json(output_dir / "duplicate_candidate_pass_metrics.json", candidate_metric_file)
    _write_csv(output_dir / "duplicate_parent_candidate_comparison.csv", row_comparison)
    _write_csv(output_dir / "duplicate_improvements.csv", improvements)
    _write_csv(output_dir / "duplicate_regressions.csv", regressions)
    _write_csv(output_dir / "duplicate_remaining_failures.csv", remaining)
    _write_json(output_dir / "duplicate_identity_comparison.json", identity)
    _write_json(output_dir / "duplicate_focused_summary.json", summary)
    _write_json(output_dir / "parent_duplicate_stress_summary.json", parent_facts)
    _write_json(output_dir / "candidate_duplicate_stress_summary.json", candidate_facts)
    difference_rows = [
        {**row, "parent_checkpoint_sha256": parent["sha256"], "candidate_checkpoint_sha256": candidate["sha256"]}
        for row in historical["differences"]
    ]
    _write_csv(output_dir / "historical_parent_trace_differences.csv", difference_rows)
    # Persist complete traces so every metric and classification can be audited.
    args.report_path.write_text(_render_report(summary), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--candidate-checkpoint", type=Path, required=True)
    parser.add_argument("--stress-cases", type=Path, default=DEFAULT_STRESS_CASES)
    parser.add_argument("--stress-manifest", type=Path, default=DEFAULT_STRESS_MANIFEST)
    parser.add_argument("--historical-train-distribution", type=Path, default=DEFAULT_TRAIN_DISTRIBUTION)
    parser.add_argument("--historical-predictions", type=Path, default=DEFAULT_HISTORICAL_PREDICTIONS)
    parser.add_argument("--historical-facts", type=Path, default=DEFAULT_HISTORICAL_FACTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = evaluate(args)
    except RuntimeBudgetExceeded as exc:
        print(str(exc), file=sys.stderr)
        return 3
    print(json.dumps({
        "decision": summary["focused_decision"],
        "candidate_pass1": summary["candidate_metrics"]["by_pass"]["1"]["duplicate_corruptions"]["exact_matches"],
        "candidate_pass5": summary["candidate_metrics"]["by_pass"]["5"]["duplicate_corruptions"]["exact_matches"],
        "output_dir": summary["artifact_directory"],
        "report": summary["report_path"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
