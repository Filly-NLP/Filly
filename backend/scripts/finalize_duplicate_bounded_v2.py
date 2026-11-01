"""Score and report the focused V2 duplicate-word evaluation.

This report finalizer consumes the frozen Parent/V1 traces and a separately
verified V2 inference trace. It does not load a model or touch DEV/TEST rows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import sys
from collections import Counter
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


EXPECTED_PARENT_SHA256 = "4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09"
EXPECTED_V1_SHA256 = "65d5ad2dc2703d527587e0e6ab860d36d4e85ef9f790c1ebc36d7299b4ff23f1"
EXPECTED_V2_SHA256 = "ce6f135122615917d44abcf8e9b8c3d6da0c1fe861fd6ca2b1415d6c1ba438b6"
EXPECTED_V2_RUN_ID = "run-20261101T045710Z-4ebc5d2f"
EXPECTED_V2_EXPERIMENT = "duplicate-bounded-mixed-v2-25dup75ordinary-seed42"
EXPECTED_STRESS_SHA256 = "ae6680ea78851303ac1d9c3fd0ac158d5c89408f734d549e3aac48dafb50be16"
EXPECTED_PARENT_TRACE_SHA256 = "65caa9007a613392603623304f4297d339bc89435cfc57f90bd102ee3f93591b"
EXPECTED_V1_TRACE_SHA256 = "ae402ddf9ee00051eefccc4f1b8783f82918a0f3a30e40c23e33eb8de8e4164b"
DEFAULT_FROZEN_RESULTS = Path.home() / "AppData" / "Local" / "FILLY" / "evaluations" / "duplicate-bounded-focused-20261029" / "results"
DEFAULT_V2_RESULTS = Path.home() / "AppData" / "Local" / "FILLY" / "evaluations" / "duplicate-bounded-focused-v2-20261101" / "results"
DEFAULT_STRESS_CASES = FILLY_ROOT / "backend" / "reports" / "duplicate_inference_stress_cases.jsonl"
DEFAULT_STRESS_MANIFEST = FILLY_ROOT / "backend" / "reports" / "duplicate_inference_stress_manifest.json"
DEFAULT_TRAIN_DISTRIBUTION = FILLY_ROOT / "backend" / "reports" / "duplicate_data_duplicate_token_distribution.csv"
DEFAULT_REPORT = FILLY_ROOT / "backend" / "reports" / "duplicate_bounded_v2_focused_evaluation.md"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object at {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else [
            "case_id", "case_type", "source", "gold", "parent_correct", "v1_correct", "v2_correct",
            "classification", "parent_checkpoint_sha256", "v1_checkpoint_sha256", "v2_checkpoint_sha256",
        ]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _validate_predictions(
    cases: list[dict[str, Any]], predictions: list[dict[str, Any]], sha: str, label: str,
) -> None:
    expected = {case["case_id"]: case for case in cases}
    actual_ids = [row.get("case_id") for row in predictions]
    if len(actual_ids) != len(expected) or len(set(actual_ids)) != len(actual_ids) or set(actual_ids) != set(expected):
        raise ValueError(f"{label} prediction IDs do not match the preserved diagnostic suite")
    for row in predictions:
        case = expected[row["case_id"]]
        if row.get("checkpoint_sha256") != sha:
            raise ValueError(f"{label} prediction {case['case_id']} has the wrong checkpoint SHA")
        if row.get("source_text") != case["source_text"] or row.get("target_text") != case["target_text"]:
            raise ValueError(f"{label} prediction source/target differs for {case['case_id']}")
        if len(row.get("passes", [])) != 5 or any(not isinstance(p.get("output_text"), str) for p in row["passes"]):
            raise ValueError(f"{label} prediction {case['case_id']} does not contain five text outputs")


def _p1_metrics(facts: Mapping[str, Any]) -> dict[str, Any]:
    return facts["by_pass"]["1"]


def _metric(facts: Mapping[str, Any], group: str, pass_number: int = 1) -> dict[str, Any]:
    value = dict(facts["by_pass"][str(pass_number)].get(group, {}))
    if not value:
        return {"n": 0, "exact_count": 0, "tp": 0, "fp": 0, "fn": 0,
                "precision": 0.0, "recall": 0.0, "f0_5": 0.0}
    value["exact_count"] = int(value.get("exact_count", value.get("exact_matches", 0)))
    return value


def _combined(facts: Mapping[str, Any], groups: tuple[str, ...]) -> dict[str, Any]:
    return focused._combine_metric_counts([_metric(facts, name) for name in groups])


def _validate_frozen_metric_file(path: Path, facts: Mapping[str, Any], label: str, sha: str) -> None:
    frozen = _read_json(path)
    if frozen.get("checkpoint", {}).get("sha256") != sha:
        raise ValueError(f"frozen {label} metrics identify an unexpected checkpoint")
    expected = frozen.get("by_pass", {}).get("1", {}).get("duplicate_corruptions", {})
    actual = _metric(facts, "duplicate_corruptions")
    for key in ("n", "tp", "fp", "fn", "exact_count"):
        if int(expected.get(key, -1)) != int(actual.get(key, -2)):
            raise ValueError(f"recomputed {label} Pass-1 {key} differs from its frozen metric file")
    for key in ("precision", "recall", "f0_5"):
        if abs(float(expected.get(key, -1)) - float(actual.get(key, -2))) > 1e-12:
            raise ValueError(f"recomputed {label} Pass-1 {key} differs from its frozen metric file")


def _position(case: Mapping[str, Any]) -> str:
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


def _tokenization_group(prediction: Mapping[str, Any]) -> str:
    pieces = [int(row.get("subword_piece_count", 0)) for row in prediction.get("topk_focus", [])]
    maximum = max(pieces, default=0)
    return "one-subword" if maximum == 1 else "multi-subword" if maximum > 1 else "unobserved"


def _classify(parent: bool, v1: bool, v2: bool) -> str:
    if parent and v1 and v2:
        return "all_correct"
    if not parent and not v1 and not v2:
        return "all_failed"
    if not parent and v1 and v2:
        return "v2_preserved_v1_gain"
    if not parent and v1 and not v2:
        return "v2_lost_v1_gain"
    if not parent and not v1 and v2:
        return "v2_new_improvement"
    if parent and not v1 and v2:
        return "v2_fixed_v1_regression"
    if parent and v1 and not v2:
        return "v2_regressed_from_both"
    return "parent_only_correct"


def _comparison_rows(
    cases: list[dict[str, Any]],
    parent_predictions: list[dict[str, Any]],
    v1_predictions: list[dict[str, Any]],
    v2_predictions: list[dict[str, Any]],
    train_counts: Counter[str],
) -> list[dict[str, Any]]:
    by_model = [
        {row["case_id"]: row for row in model}
        for model in (parent_predictions, v1_predictions, v2_predictions)
    ]
    rows: list[dict[str, Any]] = []
    for case in cases:
        case_id = case["case_id"]
        p, one, two = (model[case_id] for model in by_model)
        outputs = [model["passes"][0]["output_text"] for model in (p, one, two)]
        gold = case["target_text"]
        correct = [output == gold for output in outputs]
        is_positive = case.get("case_type") == "new_duplicate_corruption"
        duplicate = str(case.get("duplicate_source_span", {}).get("text") or "") if is_positive else ""
        seen = "seen" if is_positive and duplicate.casefold() in train_counts else "unseen" if is_positive else "control"
        category_source = one
        # The pinned encoder/tokenizer revision is shared by all three models.
        # Fail closed if V2 reports a different piece mapping for these same spans.
        if category_source.get("topk_focus") != two.get("topk_focus"):
            raise ValueError(f"V2 tokenizer focus-piece mapping differs from frozen V1 for {case_id}")
        classification = _classify(*correct)
        row = {
            "case_id": case_id,
            "case_type": case.get("case_type", ""),
            "source": case["source_text"],
            "gold": gold,
            "duplicate_word": duplicate,
            "seen_unseen": seen,
            "function_content": case.get("target_class", "control"),
            "position": _position(case),
            "tokenization_group": _tokenization_group(category_source) if is_positive else "control",
            "stratum": case.get("stratum", ""),
            "expected_operation": case.get("expected_operation", ""),
            "parent_output": outputs[0],
            "v1_output": outputs[1],
            "v2_output": outputs[2],
            "parent_output_pass5": p["passes"][4]["output_text"],
            "v1_output_pass5": one["passes"][4]["output_text"],
            "v2_output_pass5": two["passes"][4]["output_text"],
            "parent_correct": correct[0],
            "v1_correct": correct[1],
            "v2_correct": correct[2],
            "parent_correct_pass5": p["passes"][4]["output_text"] == gold,
            "v1_correct_pass5": one["passes"][4]["output_text"] == gold,
            "v2_correct_pass5": two["passes"][4]["output_text"] == gold,
            "classification": classification,
            "parent_checkpoint_sha256": EXPECTED_PARENT_SHA256,
            "v1_checkpoint_sha256": EXPECTED_V1_SHA256,
            "v2_checkpoint_sha256": EXPECTED_V2_SHA256,
        }
        rows.append(row)
    return rows


def _identity_summary(
    rows: list[dict[str, Any]], predictions: tuple[list[dict[str, Any]], ...],
) -> dict[str, Any]:
    identities = [row for row in rows if str(row["case_type"]).startswith("identity_")]
    lookup = [{row["case_id"]: row for row in model} for model in predictions]
    edit_counter_fn, _ = diagnostic_summary._load_edit_metrics()
    scorer_module = importlib.import_module(edit_counter_fn.__module__)
    edit_sets = scorer_module._final_output_edit_sets
    groups = {
        "all_identity_controls": identities,
        "identity_repeat": [row for row in identities if row["case_type"] == "identity_repeat"],
        "identity_plain": [row for row in identities if row["case_type"] == "identity_plain"],
    }
    labels = ("parent", "v1", "v2")
    by_group: dict[str, Any] = {}
    case_rows: list[dict[str, Any]] = []
    for group, selected in groups.items():
        model_stats: dict[str, Any] = {}
        for label, model in zip(labels, lookup):
            exact = false_delete_ops = false_delete_cases = collateral = substitutions = insertions = 0
            for row in selected:
                record = model[row["case_id"]]
                output = record["passes"][0]["output_text"]
                operations = edit_sets(row["source"], output)
                counts: Counter[str] = Counter()
                for key, value in operations.items():
                    counts[key[1]] += value
                delete_ops = counts["delete"]
                false_delete_ops += delete_ops
                false_delete_cases += int(delete_ops > 0)
                collateral += sum(operations.values())
                substitutions += counts["replace"]
                insertions += counts["insert"]
                exact += int(output == row["gold"])
            model_stats[label] = {
                "n": len(selected),
                "exact_identity_preserved": exact,
                "false_deletion_operations": false_delete_ops,
                "false_deletion_cases": false_delete_cases,
                "collateral_edit_operations": collateral,
                "unnecessary_substitution_operations": substitutions,
                "unnecessary_insertion_operations": insertions,
            }
        by_group[group] = model_stats
    for row in identities:
        values: dict[str, Any] = {
            "case_id": row["case_id"], "case_type": row["case_type"],
            "source": row["source"], "gold": row["gold"],
            "parent_checkpoint_sha256": EXPECTED_PARENT_SHA256,
            "v1_checkpoint_sha256": EXPECTED_V1_SHA256,
            "v2_checkpoint_sha256": EXPECTED_V2_SHA256,
        }
        for label, model in zip(labels, lookup):
            output = model[row["case_id"]]["passes"][0]["output_text"]
            operations = edit_sets(row["source"], output)
            counts: Counter[str] = Counter()
            for key, value in operations.items():
                counts[key[1]] += value
            values[f"{label}_output"] = output
            values[f"{label}_exact_preserved"] = output == row["gold"]
            values[f"{label}_false_deletion_operations"] = counts["delete"]
            values[f"{label}_collateral_edit_operations"] = sum(operations.values())
            values[f"{label}_unnecessary_substitution_operations"] = counts["replace"]
        case_rows.append(values)
    return {
        "pass": 1,
        "parent_checkpoint_sha256": EXPECTED_PARENT_SHA256,
        "v1_checkpoint_sha256": EXPECTED_V1_SHA256,
        "v2_checkpoint_sha256": EXPECTED_V2_SHA256,
        "case_count": len(identities),
        "by_group": by_group,
        "cases": case_rows,
    }


def _gain_sets(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    positives = [row for row in rows if row["case_type"] == "new_duplicate_corruption"]
    retained = [row for row in positives if not row["parent_correct"] and row["v1_correct"] and row["v2_correct"]]
    lost = [row for row in positives if not row["parent_correct"] and row["v1_correct"] and not row["v2_correct"]]
    new = [row for row in positives if not row["parent_correct"] and not row["v1_correct"] and row["v2_correct"]]
    v1_gains = [row for row in positives if not row["parent_correct"] and row["v1_correct"]]
    all_v1_correct = [row for row in positives if row["v1_correct"]]
    return {
        "retained": retained,
        "lost": lost,
        "new": new,
        "v1_gains": v1_gains,
        "all_v1_correct": all_v1_correct,
        "v2_fixed_v1_regression": [row for row in positives if row["parent_correct"] and not row["v1_correct"] and row["v2_correct"]],
        "all_correct": [row for row in positives if row["parent_correct"] and row["v1_correct"] and row["v2_correct"]],
        "all_failed": [row for row in positives if not row["parent_correct"] and not row["v1_correct"] and not row["v2_correct"]],
    }


def _tradeoff(gains: Mapping[str, list[dict[str, Any]]]) -> dict[str, Any]:
    all_v1_losses = [row for row in gains["all_v1_correct"] if not row["v2_correct"]]
    return {
        "v1_correct_cases": len(gains["all_v1_correct"]),
        "v1_correct_cases_retained_by_v2": sum(row["v2_correct"] for row in gains["all_v1_correct"]),
        "v1_correct_case_retention_denominator": len(gains["all_v1_correct"]),
        "v1_gains_over_parent": len(gains["v1_gains"]),
        "v1_gains_retained_by_v2": len(gains["retained"]),
        "v1_gains_lost_by_v2": len(gains["lost"]),
        "v1_gain_retention_denominator": len(gains["v1_gains"]),
        "v1_correct_cases_lost_by_v2": len(all_v1_losses),
        "new_v2_gains_over_v1_and_parent": len(gains["new"]),
        "v2_fixed_v1_regressions": len(gains["v2_fixed_v1_regression"]),
        "all_three_correct": len(gains["all_correct"]),
        "all_three_failed": len(gains["all_failed"]),
    }


def _validate_identity_against_frozen(identity: Mapping[str, Any], path: Path) -> None:
    frozen = _read_json(path)
    if frozen.get("parent_checkpoint_sha256") != EXPECTED_PARENT_SHA256 or frozen.get("candidate_checkpoint_sha256") != EXPECTED_V1_SHA256:
        raise ValueError("frozen identity comparison identifies the wrong Parent or V1 checkpoint")
    frozen_p1 = frozen.get("by_pass", {}).get("1", {})
    for group, frozen_group in (("all_identity_controls", "all_identity_controls"),
                                ("identity_repeat", "identity_repeat"),
                                ("identity_plain", "identity_plain")):
        for model, prefix in (("parent", "parent"), ("v1", "candidate")):
            actual = identity["by_group"][group][model]
            old = frozen_p1[frozen_group]
            for actual_key, old_key in (
                ("exact_identity_preserved", f"{prefix}_exact_preserved"),
                ("false_deletion_operations", f"{prefix}_false_deletion_operations"),
                ("false_deletion_cases", f"{prefix}_false_deletion_cases"),
                ("collateral_edit_operations", f"{prefix}_collateral_edit_operations"),
            ):
                if actual[actual_key] != old[old_key]:
                    raise ValueError(f"recomputed frozen identity {group}/{model}/{actual_key} differs")


def _validate_v2_manifest(
    manifest: Mapping[str, Any], signature: Mapping[str, Any], predictions_path: Path,
    frozen_summary: Mapping[str, Any],
) -> dict[str, Any]:
    if manifest.get("status") != "completed":
        raise ValueError("V2 inference manifest is not marked completed")
    checkpoint = manifest.get("candidate_checkpoint", {})
    suite = manifest.get("stress_suite", {})
    trace = manifest.get("v2_predictions", {})
    run_provenance = manifest.get("run_provenance", {})
    run_id, experiment_id = manifest.get("run_id"), manifest.get("experiment_id")
    if checkpoint.get("sha256") != EXPECTED_V2_SHA256 or checkpoint.get("size_bytes") != 4_031_115_213:
        raise ValueError("V2 inference manifest checkpoint identity mismatch")
    if run_id != EXPECTED_V2_RUN_ID or experiment_id != EXPECTED_V2_EXPERIMENT:
        raise ValueError("V2 inference manifest run or experiment identity mismatch")
    if suite.get("sha256") != EXPECTED_STRESS_SHA256 or suite.get("rows") != 120:
        raise ValueError("V2 inference manifest does not identify the exact frozen diagnostic suite")
    expected_run_facts = {
        "status": "completed", "examples_processed": 3200, "optimizer_updates": 100,
        "optimizer_update_attempts": 100, "skipped_optimizer_steps": 0,
        "micro_batches_processed": 400, "duplicate_examples": 800, "ordinary_examples": 2400,
    }
    for key, expected_value in expected_run_facts.items():
        if run_provenance.get(key) != expected_value:
            raise ValueError(f"V2 training provenance does not verify {key}={expected_value}")
    if trace.get("sha256") != _sha256(predictions_path) or trace.get("rows") != 120 or trace.get("passes_per_row") != 5:
        raise ValueError("V2 prediction trace identity/count differs from its inference manifest")
    for field in ("full_stage3_dev_run", "final_test_opened", "training_executed", "optimizer_step_executed", "production_best_pt_modified"):
        if manifest.get(field) is not False:
            raise ValueError(f"V2 inference manifest does not confirm {field}=false")
    signature_checkpoint = signature.get("v2_checkpoint", {})
    if signature_checkpoint.get("sha256") != EXPECTED_V2_SHA256:
        raise ValueError("V2 checkpoint signature file does not match the run manifest")
    if signature.get("parent_checkpoint", {}).get("sha256") != EXPECTED_PARENT_SHA256:
        raise ValueError("V2 signature envelope does not identify the expected Stage-3 parent")
    inference = manifest.get("inference_settings", {})
    frozen_core = frozen_summary.get("evaluator_code_fingerprint", {})
    core = paired.evaluator_code_fingerprint()
    if not isinstance(frozen_core, Mapping):
        raise ValueError("frozen V1 evaluator fingerprint is missing")
    for name, item in core.items():
        if frozen_core.get(name) != item:
            raise ValueError(f"current V2 inference core differs from frozen V1 for {name}")
    expected_core_sha = hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()
    if manifest.get("evaluator_core_fingerprint_sha256") != expected_core_sha:
        raise ValueError("V2 evaluator core fingerprint differs from the actual current inference code")
    if manifest.get("evaluator_code_fingerprint_sha256") != expected_core_sha:
        raise ValueError("V2 overall inference fingerprint does not match its recorded core fingerprint")
    if inference.get("passes") != 5 or inference.get("same_native_decoder_and_thresholds_as_v1") is not True:
        raise ValueError("V2 inference settings do not confirm the frozen five-pass decoder contract")
    if inference.get("pass1_is_first_output_in_same_sequential_trace") is not True:
        raise ValueError("V2 manifest does not confirm Pass 1 uses the first output of the standard sequential trace")
    if inference.get("sentence_handling") != frozen_summary.get("inference_settings", {}).get("sentence_handling"):
        raise ValueError("V2 sentence handling differs from the frozen Parent/V1 evaluator")
    if inference.get("device") != frozen_summary.get("inference_settings", {}).get("device"):
        raise ValueError("V2 device differs from the frozen Parent/V1 inference runtime")
    v2 = signature_checkpoint
    parent = frozen_summary.get("parent_checkpoint", {})
    v1 = frozen_summary.get("candidate_checkpoint", {})
    for field in ("model_revision", "label_vocab_sha256", "decoder"):
        expected_value = parent.get(field)
        if v1.get(field) != expected_value or v2.get(field) != expected_value:
            raise ValueError(f"V2 {field} differs from the frozen Parent/V1 inference identity")
        observed_value = inference.get("model_revision") if field == "model_revision" else (
            inference.get("label_vocab_sha256") if field == "label_vocab_sha256" else inference.get("decoder")
        )
        if observed_value != expected_value:
            raise ValueError(f"V2 inference manifest {field} differs from Parent/V1")
    return {
        "run_id": run_id,
        "experiment_id": experiment_id,
        "evaluator_core_fingerprint_sha256": expected_core_sha,
        "evaluator_code_fingerprint_sha256": manifest.get("evaluator_code_fingerprint_sha256"),
        "model_revision": inference.get("model_revision"),
        "label_vocab_sha256": inference.get("label_vocab_sha256"),
        "decoder": inference.get("decoder"),
        "environment": manifest.get("runtime_environment", {}),
        "device": inference.get("device"),
        "run_provenance": run_provenance,
    }


def _summary_metric_payload(facts: Mapping[str, Any], sha: str, label: str) -> dict[str, Any]:
    return {
        "model": label,
        "checkpoint_sha256": sha,
        "pass_1_primary": _p1_metrics(facts),
        "pass_5_diagnostic": facts["by_pass"]["5"],
        "all_passes": facts["by_pass"],
    }


def _display_metric(m: Mapping[str, Any]) -> str:
    return (
        f"{int(m.get('exact_count', m.get('exact_matches', 0)))}/{int(m.get('n', 0))}; "
        f"TP {int(m.get('tp', 0))}, FP {int(m.get('fp', 0))}, FN {int(m.get('fn', 0))}; "
        f"P/R/F0.5 {float(m.get('precision', 0)):.4f}/{float(m.get('recall', 0)):.4f}/{float(m.get('f0_5', 0)):.4f}"
    )


def _render_report(
    *, summary: Mapping[str, Any], metrics: Mapping[str, Mapping[str, Any]],
    identity: Mapping[str, Any], rows: list[dict[str, Any]], gains: Mapping[str, list[dict[str, Any]]],
    decision: str, interpretation: str,
) -> str:
    category_groups = {
        "Seen /36": ("duplicate_token_coverage=seen",),
        "Unseen /64": ("duplicate_token_coverage=unseen",),
        "Function /50": ("target_class=function",),
        "Content /50": ("target_class=content",),
        "Sentence-initial /30": ("stratum=initial_function", "stratum=initial_content"),
        "Interior /40": ("stratum=interior_function", "stratum=interior_content"),
        "Sentence-final /15": ("stratum=final_content",),
        "Punctuation-adjacent /15": ("stratum=punctuation_function",),
        "One-subword /87": ("subword_bucket=1",),
        "Multi-subword /13": ("subword_bucket=2", "subword_bucket=3+"),
    }
    def group_value(model: str, groups: tuple[str, ...]) -> str:
        facts = summary[f"{model}_facts"]
        value = _combined(facts, groups) if len(groups) > 1 else _metric(facts, groups[0])
        exact = value.get("exact_count", value.get("exact_matches", 0))
        return f"{int(exact)}/{int(value['n'])}"

    lines = [
        "# Focused V2 duplicate correction evaluation",
        "",
        f"Decision: **{decision}**",
        "",
        "## Experiment identity",
        "",
        f"- Parent checkpoint SHA-256: `{EXPECTED_PARENT_SHA256}`",
        f"- V1 checkpoint SHA-256: `{EXPECTED_V1_SHA256}` (40/60; `duplicate-bounded-mixed-v1-seed42`).",
        f"- V2 checkpoint SHA-256: `{EXPECTED_V2_SHA256}`; run `{summary['v2_run_id']}`; experiment `{summary['v2_experiment_id']}`.",
        f"- Frozen diagnostic suite: {summary['suite_rows']} rows ({summary['positive_count']} positive duplicates, {summary['identity_count']} identity controls), SHA-256 `{EXPECTED_STRESS_SHA256}`.",
        f"- Evaluator core fingerprint (same source hashes as the frozen V1 core): `{summary['evaluator_core_fingerprint_sha256']}`; V2 core fingerprint SHA-256 `{summary['evaluator_code_fingerprint_sha256']}`; V1 full-run fingerprint SHA-256 `{summary['v1_evaluator_full_fingerprint_sha256']}`.",
        f"- Model/tokenizer revision: `{summary['model_revision']}`; label vocabulary SHA-256 `{summary['label_vocab_sha256']}`.",
        f"- V2 run evidence: {summary['v2_training_provenance']['optimizer_updates']} updates / {summary['v2_training_provenance']['optimizer_update_attempts']} attempts, {summary['v2_training_provenance']['skipped_optimizer_steps']} skipped, {summary['v2_training_provenance']['examples_processed']} examples, {summary['v2_training_provenance']['micro_batches_processed']} micro-batches (800 duplicate / 2,400 ordinary).",
        f"- Inference environment: {summary['environment']}; device `{summary['device']}`.",
        f"- Pass 1 is primary. The same native sequential five-pass call also supplies optional Pass-5 diagnostics.",
        "- Seen/unseen labels use the original 15-form Stage-3 TRAIN inventory; `unseen` does not prove absence from bounded V1/V2 TRAIN.",
        "",
        "## Parent vs V1 vs V2 Pass-1",
        "",
        "| Metric | Parent | V1 | V2 |",
        "|---|---:|---:|---:|",
        f"| Duplicate exact /100 | {_display_metric(_metric(summary['parent_facts'], 'duplicate_corruptions'))} | {_display_metric(_metric(summary['v1_facts'], 'duplicate_corruptions'))} | {_display_metric(_metric(summary['v2_facts'], 'duplicate_corruptions'))} |",
        f"| Optional Pass-5 duplicate exact /100 | {_metric(summary['parent_facts'], 'duplicate_corruptions', 5).get('exact_count', 0)} | {_metric(summary['v1_facts'], 'duplicate_corruptions', 5).get('exact_count', 0)} | {_metric(summary['v2_facts'], 'duplicate_corruptions', 5).get('exact_count', 0)} |",
        "",
        "## Seen/unseen, function/content, position, and subword groups",
        "",
        "| Pass-1 group | Parent | V1 | V2 |",
        "|---|---:|---:|---:|",
    ]
    for label, groups in category_groups.items():
        lines.append(f"| {label} | {group_value('parent', groups)} | {group_value('v1', groups)} | {group_value('v2', groups)} |")
    lines.extend(["", "## Identity and negative controls (Pass 1)", "", "| Control group | Model | Exact preserved | False deletion ops / cases | Collateral edits | Unnecessary substitutions | Unnecessary insertions |", "|---|---|---:|---:|---:|---:|---:|"])
    for group in ("all_identity_controls", "identity_repeat", "identity_plain"):
        for label in ("parent", "v1", "v2"):
            stat = identity["by_group"][group][label]
            lines.append(
                f"| {group} | {label} | {stat['exact_identity_preserved']}/{stat['n']} | "
                f"{stat['false_deletion_operations']} / {stat['false_deletion_cases']} | "
                f"{stat['collateral_edit_operations']} | {stat['unnecessary_substitution_operations']} | {stat['unnecessary_insertion_operations']} |"
            )
    tradeoff = summary["v1_v2_tradeoff"]
    lines.extend([
        "",
        "## V1 to V2 retained gains",
        "",
        f"V1 corrected {tradeoff['v1_gains_over_parent']} cases that Parent missed at Pass 1. V2 retained **{tradeoff['v1_gains_retained_by_v2']}/{tradeoff['v1_gain_retention_denominator']}** of those Parent-relative V1 gains. Across all V1-correct positive cases, V2 kept {tradeoff['v1_correct_cases_retained_by_v2']}/{tradeoff['v1_correct_case_retention_denominator']} correct.",
        "",
        "## V1 to V2 lost gains",
        "",
        f"V1 Parent-relative gains lost by V2: **{tradeoff['v1_gains_lost_by_v2']}** of {tradeoff['v1_gain_retention_denominator']} gains. Across every V1-correct positive case, V2 lost {tradeoff['v1_correct_cases_lost_by_v2']} of {tradeoff['v1_correct_case_retention_denominator']}; those rows are in `v2_lost_v1_correct.csv`.",
        "",
        "## V2 new gains",
        "",
        f"V2 corrected **{tradeoff['new_v2_gains_over_v1_and_parent']}** duplicate cases missed by both Parent and V1, and recovered {tradeoff['v2_fixed_v1_regressions']} cases Parent corrected but V1 missed.",
        f"On the 20 identity controls, V2 restored exact unchanged outputs for {summary['v1_identity_errors_fixed_by_v2']} V1-changed cases; it eliminated false deletion behavior in {summary['v1_false_deletion_cases_fixed_by_v2']} V1 false-deletion cases.",
        "",
        "## Representative cases",
        "",
        "| Classification | Case | Duplicate | Group | Parent Pass 1 | V1 Pass 1 | V2 Pass 1 |",
        "|---|---|---|---|---|---|---|",
    ])
    selected: list[dict[str, Any]] = []
    for classification in ("v2_preserved_v1_gain", "v2_lost_v1_gain", "v2_new_improvement", "v2_fixed_v1_regression"):
        case = next((row for row in rows if row["case_type"] == "new_duplicate_corruption" and row["classification"] == classification), None)
        if case:
            selected.append(case)
    for row in selected:
        group = ", ".join([row["seen_unseen"], row["function_content"], row["position"], row["tokenization_group"]])
        lines.append(f"| {row['classification']} | {row['case_id']} | {row['duplicate_word']} | {group} | {row['parent_output']} | {row['v1_output']} | {row['v2_output']} |")
    if not selected:
        lines.append("| No cases in the sampled classifications | — | — | — | — | — | — |")
    lines.extend([
        "",
        "## Interpretation",
        "",
        interpretation,
        "",
        "## Decision",
        "",
        f"**{decision}**",
        "",
        f"Recommendation: {summary['recommendation']}",
        "",
        "## Safety and outputs",
        "",
        "- `full_stage3_dev_run = false` (the 50,400-row DEV run was not run).",
        "- `training_executed = false`; no optimizer path was invoked.",
        "- `production_best_pt_modified = false`.",
        "- `final_test_opened = false`.",
        f"- Machine-readable outputs: `{summary['artifact_directory']}`.",
        "- Frozen Parent/V1 metrics and traces were reused from the V1 focused result directory; they were not copied into this output folder.",
        "",
    ])
    return "\n".join(lines)


def finalize(args: argparse.Namespace) -> dict[str, Any]:
    cases_path = args.stress_cases.resolve()
    if _sha256(cases_path) != EXPECTED_STRESS_SHA256:
        raise ValueError("frozen diagnostic suite SHA differs from the preserved suite")
    cases = paired.load_stress_cases(cases_path, args.stress_manifest.resolve())
    if len(cases) != 120 or sum(case.get("case_type") == "new_duplicate_corruption" for case in cases) != 100:
        raise ValueError("expected the preserved 100-positive, 20-control diagnostic suite")
    if sum(str(case.get("case_type", "")).startswith("identity_") for case in cases) != 20:
        raise ValueError("expected exactly 20 frozen identity controls")
    frozen_dir = args.frozen_results.resolve()
    frozen_summary = _read_json(frozen_dir / "duplicate_focused_summary.json")
    v2_meta = _read_json(args.v2_metadata.resolve())
    checkpoint_signature = _read_json(args.v2_checkpoint_signature.resolve())
    v2_identity = _validate_v2_manifest(v2_meta, checkpoint_signature, args.v2_predictions.resolve(), frozen_summary)
    if _sha256(frozen_dir / "parent_duplicate_stress_predictions.jsonl") != EXPECTED_PARENT_TRACE_SHA256:
        raise ValueError("frozen Parent trace SHA differs from the validated V1 evaluation")
    if _sha256(frozen_dir / "candidate_duplicate_stress_predictions.jsonl") != EXPECTED_V1_TRACE_SHA256:
        raise ValueError("frozen V1 trace SHA differs from the validated V1 evaluation")
    parent_predictions = _read_jsonl(frozen_dir / "parent_duplicate_stress_predictions.jsonl")
    v1_predictions = _read_jsonl(frozen_dir / "candidate_duplicate_stress_predictions.jsonl")
    v2_predictions = _read_jsonl(args.v2_predictions.resolve())
    _validate_predictions(cases, parent_predictions, EXPECTED_PARENT_SHA256, "Parent")
    _validate_predictions(cases, v1_predictions, EXPECTED_V1_SHA256, "V1")
    _validate_predictions(cases, v2_predictions, EXPECTED_V2_SHA256, "V2")

    # All focused result passes use the same frozen, casefolded Stage-3 TRAIN inventory.
    train_counts = paired.load_training_duplicate_counts(args.historical_train_distribution.resolve())
    parent_facts, _ = diagnostic_summary.summarize(cases, parent_predictions, train_counts)
    v1_facts, _ = diagnostic_summary.summarize(cases, v1_predictions, train_counts)
    v2_facts, _ = diagnostic_summary.summarize(cases, v2_predictions, train_counts)
    _validate_frozen_metric_file(frozen_dir / "duplicate_parent_pass_metrics.json", parent_facts, "Parent", EXPECTED_PARENT_SHA256)
    _validate_frozen_metric_file(frozen_dir / "duplicate_candidate_pass_metrics.json", v1_facts, "V1", EXPECTED_V1_SHA256)

    rows = _comparison_rows(cases, parent_predictions, v1_predictions, v2_predictions, train_counts)
    identity = _identity_summary(rows, (parent_predictions, v1_predictions, v2_predictions))
    _validate_identity_against_frozen(identity, frozen_dir / "duplicate_identity_comparison.json")
    gains = _gain_sets(rows)
    tradeoff = _tradeoff(gains)
    v1_identity_errors_fixed = sum(
        not row["v1_exact_preserved"] and row["v2_exact_preserved"] for row in identity["cases"]
    )
    v1_false_deletion_cases_fixed = sum(
        int(row["v1_false_deletion_operations"] > 0 and row["v2_false_deletion_operations"] == 0)
        for row in identity["cases"]
    )
    classification_counts = Counter(
        row["classification"] for row in rows if row["case_type"] == "new_duplicate_corruption"
    )
    if args.decision == "V2_FOCUSED_GATE_PASS":
        recommendation = "RUN V2 PASS-1 STAGE 3 DEV REGRESSION"
    elif args.decision == "V2_FOCUSED_GATE_MIXED":
        recommendation = args.recommendation or "Review whether a full DEV pass remains informative; do not start another experiment automatically."
    else:
        recommendation = "Do not run full DEV; reassess the bounded V2 recipe."
    metrics = {
        "parent": _summary_metric_payload(parent_facts, EXPECTED_PARENT_SHA256, "parent"),
        "v1": _summary_metric_payload(v1_facts, EXPECTED_V1_SHA256, "v1"),
        "v2": _summary_metric_payload(v2_facts, EXPECTED_V2_SHA256, "v2"),
    }
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_path.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "schema_version": 1,
        "parent_checkpoint_sha256": EXPECTED_PARENT_SHA256,
        "v1_checkpoint_sha256": EXPECTED_V1_SHA256,
        "v2_checkpoint_sha256": EXPECTED_V2_SHA256,
        "v2_run_id": EXPECTED_V2_RUN_ID,
        "v2_experiment_id": EXPECTED_V2_EXPERIMENT,
        "suite_path": str(cases_path),
        "suite_sha256": EXPECTED_STRESS_SHA256,
        "suite_rows": len(cases),
        "positive_count": 100,
        "identity_count": 20,
        "v1_evaluator_full_fingerprint_sha256": frozen_summary.get("evaluator_code_fingerprint_sha256"),
        **v2_identity,
        "v2_training_provenance": v2_identity["run_provenance"],
        "parent_frozen_trace_sha256": _sha256(frozen_dir / "parent_duplicate_stress_predictions.jsonl"),
        "v1_frozen_trace_sha256": _sha256(frozen_dir / "candidate_duplicate_stress_predictions.jsonl"),
        "v2_trace_sha256": _sha256(args.v2_predictions.resolve()),
        "v1_v2_tradeoff": tradeoff,
        "v1_identity_errors_fixed_by_v2": v1_identity_errors_fixed,
        "v1_false_deletion_cases_fixed_by_v2": v1_false_deletion_cases_fixed,
        "duplicate_case_classifications": dict(sorted(classification_counts.items())),
        "v2_decision": args.decision,
        "recommendation": recommendation,
        "full_stage3_dev_run": False,
        "training_executed": False,
        "optimizer_step_run": False,
        "production_best_pt_modified": False,
        "final_test_opened": False,
        "artifact_directory": str(output_dir),
        "report_path": str(report_path),
        "reused_frozen_parent_v1_results": str(frozen_dir),
    }
    _write_json(output_dir / "v2_focused_metrics.json", metrics["v2"])
    _write_json(output_dir / "v2_identity_comparison.json", identity)
    _write_csv(output_dir / "parent_v1_v2_comparison.csv", rows)
    row_fields = list(rows[0]) if rows else None
    _write_csv(output_dir / "v2_retained_v1_gains.csv", gains["retained"], row_fields)
    _write_csv(output_dir / "v2_lost_v1_gains.csv", gains["lost"], row_fields)
    _write_csv(output_dir / "v2_new_gains.csv", gains["new"], row_fields)
    lost_v1_correct = [row for row in rows if row["case_type"] == "new_duplicate_corruption" and row["v1_correct"] and not row["v2_correct"]]
    _write_csv(output_dir / "v2_lost_v1_correct.csv", lost_v1_correct, row_fields)
    _write_json(output_dir / "v2_focused_summary.json", summary)
    report_path.write_text(_render_report(
        summary={**summary, "parent_facts": parent_facts, "v1_facts": v1_facts, "v2_facts": v2_facts},
        metrics={name: facts["pass_1_primary"]["duplicate_corruptions"] for name, facts in metrics.items()},
        identity=identity, rows=rows, gains=gains, decision=args.decision,
        interpretation=args.interpretation,
    ), encoding="utf-8")
    output_files = [
        output_dir / "v2_focused_metrics.json",
        output_dir / "v2_identity_comparison.json",
        output_dir / "parent_v1_v2_comparison.csv",
        output_dir / "v2_retained_v1_gains.csv",
        output_dir / "v2_lost_v1_gains.csv",
        output_dir / "v2_new_gains.csv",
        output_dir / "v2_lost_v1_correct.csv",
        output_dir / "v2_focused_summary.json",
        report_path,
    ]
    manifest = {
        "schema_version": 1,
        "checkpoint_sha256": {
            "parent": EXPECTED_PARENT_SHA256,
            "v1": EXPECTED_V1_SHA256,
            "v2": EXPECTED_V2_SHA256,
        },
        "suite_sha256": EXPECTED_STRESS_SHA256,
        "outputs": [{"path": str(path), "sha256": _sha256(path), "size_bytes": path.stat().st_size} for path in output_files],
    }
    _write_json(output_dir / "output_manifest.json", manifest)
    return {**summary, "output_manifest": str(output_dir / "output_manifest.json"), "tradeoff": tradeoff}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-predictions", type=Path, default=DEFAULT_V2_RESULTS / "v2_duplicate_stress_predictions.jsonl")
    parser.add_argument("--v2-metadata", type=Path, default=DEFAULT_V2_RESULTS / "v2_inference_manifest.json")
    parser.add_argument("--v2-checkpoint-signature", type=Path, default=DEFAULT_V2_RESULTS / "v2_checkpoint_signature.json")
    parser.add_argument("--frozen-results", type=Path, default=DEFAULT_FROZEN_RESULTS)
    parser.add_argument("--stress-cases", type=Path, default=DEFAULT_STRESS_CASES)
    parser.add_argument("--stress-manifest", type=Path, default=DEFAULT_STRESS_MANIFEST)
    parser.add_argument("--historical-train-distribution", type=Path, default=DEFAULT_TRAIN_DISTRIBUTION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_V2_RESULTS)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--decision", required=True, choices=("V2_FOCUSED_GATE_PASS", "V2_FOCUSED_GATE_MIXED", "V2_FOCUSED_GATE_FAIL"))
    parser.add_argument("--interpretation", required=True)
    parser.add_argument("--recommendation", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = finalize(args)
    print(json.dumps({
        "decision": result["v2_decision"],
        "output_manifest": result["output_manifest"],
        "tradeoff": result["tradeoff"],
        "report": result["report_path"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by CLI in production use
    raise SystemExit(main())
