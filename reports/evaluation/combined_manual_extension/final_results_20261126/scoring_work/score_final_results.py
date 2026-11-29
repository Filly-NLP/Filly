"""Local post-Colab scorer for the frozen FILLY combined evaluation.

This script is intentionally local. It joins inference outputs to a separate
gold parquet by inference_id, derives final-output aligned edits with the
canonical Stage 3 aligner, and writes auditable row and aggregate artifacts.
It never runs the normalizer or the GEC model.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
EVAL_DIR = HERE.parent
WORKSPACE = EVAL_DIR.parents[4]
ADAPTER_V3_DIR = EVAL_DIR.parent / "adapter_v3"
ADAPTER_V4_DIR = EVAL_DIR.parent / "adapter_v4"
GATE_PATH = EVAL_DIR / "provenance_gate.json"
GEC_SRC = WORKSPACE / "Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119/src"
ALIGNER = GEC_SRC / "filly_gec/tagging/align.py"
REGISTRY = GEC_SRC / "filly_gec/tagging/balarila_registry.py"
ALIGNER_SHA = "b9fb083ac25a5fc02aab280fdcf8f1366dfdce2220c6a5baa18afdb3dd21bf25"
REGISTRY_SHA = "ed74685cfaa1f9dc52a111ca125e547c37edbb164c9812034138a80d1c414bcf"
EDIT_METRICS = GEC_SRC / "filly_gec/evaluation/edit_metrics.py"
EDIT_METRICS_SHA = "0359adb921904a355795702d9a2c74d8d7a1ca00582e644cd3bdb3982e46e8e4"
TOKENIZER = GEC_SRC / "filly_gec/tagging/tokenizer.py"
TOKENIZER_SHA = "97780941048728aa165a0b2f28f6bb50405000503238ff044d6ff170f88e146e"
EXPECTED_CONDITIONS = {"NORM", "RAW"}
EXPECTED_CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
EXPECTED_MODEL_REVISION = "acb6b204dfb1afdd7476eae5da234cbcf8899846"
EXPECTED_ENCODER_MANIFEST_SHA256 = "880430de8db2a00b899ddb569370b5792834684f64d41987428a0b09c82f3bde"
DEFAULT_GOLD = ADAPTER_V3_DIR / "local_evaluation_gold.parquet"
DEFAULT_INFERENCE_INPUTS = ADAPTER_V4_DIR / "gec_inference_inputs.parquet"
DEFAULT_PREDICTIONS = Path.home() / "Downloads/stage3_predictions.parquet"
DEFAULT_PREDICTION_MANIFEST = Path.home() / "Downloads/gec_inference_manifest.json"
DEFAULT_OUTPUT_DIR = EVAL_DIR / "score_outputs"
SOURCE_NAME_MAP = {
    "ng_nang": "Wrong use of nang vs. ng",
    "enclitic": "Wrong use of enclitics",
    "hyphen": "Wrong use of hyphens",
    "space": "Wrong use of spaces",
    "duplicate_word": "Duplicate words",
    "morphology": "Morphological errors",
    "punctuation": "Wrong use of punctuation marks",
    "casing": "Improper word casing",
    "missing_word": "Missing words",
    "pronoun": "Wrong use of ang/ng pronouns",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _normalized_path(value: str | Path) -> str:
    return str(Path(value).resolve()).casefold()


def unique_index(rows: list[dict[str, Any]], field: str, context: str) -> dict[str, dict[str, Any]]:
    values = [row.get(field) for row in rows]
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"{context} contains an invalid {field}")
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate {field} values in {context}")
    return {value: row for value, row in zip(values, rows)}


def prediction_output_text(row: dict[str, Any]) -> str:
    value = row.get("final_output")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"prediction final_output must be a non-empty string: {row.get('inference_id')}")
    return value


def parse_prediction_traces(row: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    inference_id = row.get("inference_id")
    native = json.loads(row["model_native_tags_json"])
    applied = json.loads(row["applied_tags_json"])
    iteration_trace = json.loads(row["iteration_trace_json"])
    if not all(isinstance(value, list) for value in (native, applied, iteration_trace)):
        raise ValueError(f"prediction trace fields must be JSON arrays: {inference_id}")
    if not all(isinstance(item, dict) and isinstance(item.get("model_native_tag"), str) for item in native):
        raise ValueError(f"invalid native tag trace items: {inference_id}")
    if not all(isinstance(item, dict) and isinstance(item.get("tag"), str) for item in applied):
        raise ValueError(f"invalid applied tag trace items: {inference_id}")
    if not all(isinstance(item, dict) for item in iteration_trace):
        raise ValueError(f"invalid iteration trace items: {inference_id}")
    trace_native = [token.get("model_native_tag") for iteration in iteration_trace
                    for sentence in iteration.get("sentences", [])
                    for token in sentence.get("token_trace", [])]
    trace_applied = [token.get("applied_tag") for iteration in iteration_trace
                     for sentence in iteration.get("sentences", [])
                     for token in sentence.get("token_trace", [])]
    if trace_native != [item["model_native_tag"] for item in native]:
        raise ValueError(f"native trace serialization disagrees across fields: {inference_id}")
    if trace_applied != [item["tag"] for item in applied]:
        raise ValueError(f"applied trace serialization disagrees across fields: {inference_id}")
    iteration_count = row.get("iteration_count")
    if type(iteration_count) is not int or iteration_count != len(iteration_trace):
        raise ValueError(f"iteration_count disagrees with iteration trace: {inference_id}")
    return native, applied, iteration_trace


def validate_provenance_gate(gate_path: Path, gold_path: Path, inference_path: Path,
                             predictions_path: Path, prediction_manifest_path: Path) -> dict[str, Any]:
    """Fail closed unless the parent gate binds these exact immutable inputs."""
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("status") != "VALIDATED":
        raise ValueError(f"provenance gate status is not VALIDATED: {gate.get('status')!r}")
    expected_paths = {"gold": gold_path, "input": inference_path,
                      "prediction": predictions_path, "manifest": prediction_manifest_path}
    for key, path in expected_paths.items():
        bound = gate.get("artifact_paths", {}).get(key)
        if not isinstance(bound, str) or _normalized_path(bound) != _normalized_path(path):
            raise ValueError(f"provenance gate path mismatch for {key}: {bound!r} vs {path}")
    expected_hashes = {"gold": gold_path, "input": inference_path,
                       "prediction": predictions_path, "manifest": prediction_manifest_path}
    actual = {key: sha256(path) for key, path in expected_hashes.items()}
    for key, digest in actual.items():
        if gate.get("sha256", {}).get(key) != digest or gate.get("pins", {}).get(key) != digest:
            raise ValueError(f"provenance gate hash/pin mismatch for {key}")
    pins = gate.get("pins", {})
    for name, expected in (("checkpoint", EXPECTED_CHECKPOINT_SHA256),
                           ("revision", EXPECTED_MODEL_REVISION),
                           ("encoder", EXPECTED_ENCODER_MANIFEST_SHA256)):
        if pins.get(name) != expected:
            raise ValueError(f"provenance gate Stage 3 pin mismatch for {name}")
    if pins.get("prediction") != actual["prediction"] or pins.get("manifest") != actual["manifest"]:
        raise ValueError("provenance gate prediction or manifest pin mismatch")
    manifest = json.loads(prediction_manifest_path.read_text(encoding="utf-8"))
    manifest_expectations = {
        "status": "INFERENCE_COMPLETE", "failed_rows": 0,
        "input_sha256": actual["input"], "output_sha256": actual["prediction"],
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "model_revision": EXPECTED_MODEL_REVISION,
        "encoder_asset_manifest_sha256": EXPECTED_ENCODER_MANIFEST_SHA256,
        "stage3_run_id": "stage3_train_v2_20261123T054508Z_6c3a645b",
        "stage3_epoch": 2, "precision_mode": "float32",
    }
    for key, expected in manifest_expectations.items():
        if manifest.get(key) != expected:
            raise ValueError(f"prediction manifest mismatch for {key}: {manifest.get(key)!r}")
    if manifest.get("output_row_count") != gate.get("prediction_rows"):
        raise ValueError("prediction output row count differs from provenance gate")
    if manifest.get("input_row_count") != gate.get("prediction_rows"):
        raise ValueError("inference input row count differs from provenance gate")
    return {"gate": gate, "gate_sha256": sha256(gate_path), "manifest": manifest,
            "manifest_sha256": actual["manifest"], "artifact_sha256": actual}


def load_aligner() -> tuple[Callable[..., Any], dict[str, str]]:
    if sha256(ALIGNER) != ALIGNER_SHA or sha256(REGISTRY) != REGISTRY_SHA:
        raise ValueError("canonical Stage 3 aligner or tag registry hash mismatch")
    sys.path.insert(0, str(GEC_SRC))
    from filly_gec.tagging.align import align_pair
    from filly_gec.tagging.balarila_registry import TAG_TO_FAMILY
    return align_pair, dict(TAG_TO_FAMILY)


def load_edit_scorer() -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Load the project's existing source-relative edit scorer and operation counter."""
    if sha256(EDIT_METRICS) != EDIT_METRICS_SHA or sha256(TOKENIZER) != TOKENIZER_SHA:
        raise ValueError("canonical Stage 3 final-output edit scorer or tokenizer hash mismatch")
    sys.path.insert(0, str(GEC_SRC))
    from filly_gec.evaluation.edit_metrics import final_output_edit_counts, _final_output_edit_sets
    return final_output_edit_counts, _final_output_edit_sets


def canonical_tag(label: str) -> str:
    if label in {"$KEEP", "KEEP"}:
        return label
    return label.split("@", 1)[0]


def align_edits(source: str, target: str, align_pair: Callable[..., Any],
                tag_to_family: dict[str, str]) -> dict[str, Any]:
    """Return stable token/span/tag edit keys and the canonical audit evidence."""
    try:
        result = align_pair(source, target)
    except Exception as exc:  # preserve failure as a reported unresolved row
        return {"status": "UNRESOLVED", "error": f"{type(exc).__name__}: {exc}", "edits": [], "evidence": None}
    edits: list[dict[str, Any]] = []
    for index, label in enumerate(result.labels):
        tag = canonical_tag(label)
        if tag == "$KEEP":
            continue
        if index >= len(result.source_spans) or index >= len(result.source_tokens):
            return {"status": "UNRESOLVED", "error": "aligner returned incomplete source spans", "edits": [], "evidence": None}
        start, end = result.source_spans[index]
        edits.append({
            "source_index": index,
            "source_start": start,
            "source_end": end,
            "source_token": result.source_tokens[index],
            "full_label": label,
            "tag": tag,
            "family": tag_to_family.get(tag),
            "family_bucket": tag_to_family.get(tag, "OUTSIDE_GEC_ONTOLOGY"),
            "tag_status": ("REGISTERED_CANONICAL" if tag in tag_to_family else
                           "DETERMINISTIC_CONCRETE_FALLBACK" if index < len(result.decision_audit) and result.decision_audit[index].get("precedence") == "concrete_fallback" else
                           "UNREGISTERED_LABEL"),
            "decision": result.decision_audit[index] if index < len(result.decision_audit) else {},
        })
    if result.reconstructed_text != target:
        return {"status": "UNRESOLVED", "error": "canonical aligner failed target replay", "edits": edits, "evidence": None}
    return {
        "status": "ALIGNED",
        "error": None,
        "edits": edits,
        "evidence": {
            "source_tokens": list(result.source_tokens),
            "target_tokens": list(result.target_tokens),
            "labels": list(result.labels),
            "source_spans": [list(x) for x in result.source_spans],
            "target_spans": [list(x) for x in result.target_spans],
            "decision_audit": list(result.decision_audit),
            "reconstructed_text": result.reconstructed_text,
        },
    }


def edit_key(edit: dict[str, Any], field: str = "tag") -> tuple[Any, ...]:
    return (int(edit["source_index"]), int(edit["source_start"]), int(edit["source_end"]), edit[field])


def counts_for(gold: list[dict[str, Any]], pred: list[dict[str, Any]], key_field: str = "tag") -> dict[str, int]:
    g = Counter(edit_key(x, key_field) for x in gold)
    p = Counter(edit_key(x, key_field) for x in pred)
    return {"tp": sum((g & p).values()), "fp": sum((p - g).values()), "fn": sum((g - p).values()),
            "gold_edit_count": sum(g.values()), "predicted_edit_count": sum(p.values())}


def rates(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    pden, rden = tp + fp, tp + fn
    precision = tp / pden if pden else None
    recall = tp / rden if rden else None
    fden = 1.25 * tp + 0.25 * fn + fp
    f05 = 1.25 * tp / fden if fden else None
    return {"precision": precision, "recall": recall, "f0_5": f05}


def row_metrics(source: str, target: str, prediction: str,
                align_pair: Callable[..., Any], tag_to_family: dict[str, str],
                final_output_edit_counts: Callable[..., Any],
                final_output_edit_sets: Callable[..., Any]) -> dict[str, Any]:
    gold = align_edits(source, target, align_pair, tag_to_family)
    pred = align_edits(source, prediction, align_pair, tag_to_family)
    after = align_edits(prediction, target, align_pair, tag_to_family)
    # Primary corpus edit metrics use the existing Stage 3 token-operation
    # scorer, which is independent of the narrower ontology tag alignment.
    # Thus every successfully tokenizable row contributes to overall/noise
    # performance, even when a transformation tag is unresolved.
    counts = final_output_edit_counts(source, target, prediction)
    e_before = int(counts["gold_edit_count"])
    e_after = int(sum(final_output_edit_sets(prediction, target).values()))
    return {
        "status": "SCORED", "gold_alignment_status": gold["status"],
        "prediction_alignment_status": pred["status"], "after_alignment_status": after["status"],
        "tp": int(counts["tp"]), "fp": int(counts["fp"]), "fn": int(counts["fn"]),
        "gold_edit_count": e_before, "predicted_edit_count": int(counts["predicted_edit_count"]),
        "e_before": e_before, "e_after": e_after,
        **rates(counts["tp"], counts["fp"], counts["fn"]),
        "err": 100.0 * (e_before - e_after) / e_before if e_before else None,
        "sentence_exact": prediction == target,
        "gold_edits": gold["edits"] if gold["status"] == "ALIGNED" else [],
        "predicted_edits": pred["edits"] if pred["status"] == "ALIGNED" else [],
        "gold_alignment_error": gold["error"], "prediction_alignment_error": pred["error"],
        "after_alignment_error": after["error"],
        "gold_alignment_evidence": gold["evidence"],
        "prediction_alignment_evidence": pred["evidence"],
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in rows if r["status"] == "SCORED"]
    sums = {name: sum(int(r[name]) for r in valid) for name in ("tp", "fp", "fn", "e_before", "e_after", "gold_edit_count", "predicted_edit_count")}
    metric = rates(sums["tp"], sums["fp"], sums["fn"])
    sums.update(metric)
    sums["err"] = 100 * (sums["e_before"] - sums["e_after"]) / sums["e_before"] if sums["e_before"] else None
    sums["support"] = len(rows)
    sums["edit_scored_support"] = len(valid)
    sums["metric_population"] = "ALL_TOKENIZABLE_ROWS_USING_PROJECT_OPERATION_SCORER"
    sums["canonical_tag_alignment_resolved_support"] = sum(
        r.get("gold_alignment_status") == "ALIGNED" and r.get("prediction_alignment_status") == "ALIGNED" for r in valid)
    sums["canonical_tag_alignment_unresolved_support"] = len(valid) - sums["canonical_tag_alignment_resolved_support"]
    sums["unresolved_support"] = sums["canonical_tag_alignment_unresolved_support"]
    sums["score_status"] = "FULL_OPERATION_SCORE_WITH_TAG_ALIGNMENT_GAPS" if sums["unresolved_support"] else "FULL_OPERATION_AND_TAG_ALIGNMENT"
    sums["sentence_exact_count"] = sum(bool(r["sentence_exact"]) for r in rows)
    sums["sentence_exact_rate"] = sums["sentence_exact_count"] / len(rows) if rows else None
    sums["zero_gold_edit_support"] = sum(r.get("e_before") == 0 for r in valid)
    sums["undefined_row_precision"] = sum(r.get("precision") is None for r in valid)
    sums["undefined_row_recall"] = sum(r.get("recall") is None for r in valid)
    sums["undefined_row_f0_5"] = sum(r.get("f0_5") is None for r in valid)
    sums["undefined_row_err"] = sum(r.get("err") is None for r in valid)
    return sums


def grouped(rows: list[dict[str, Any]], keys: tuple[str, ...], metric_key: str = "metrics") -> list[dict[str, Any]]:
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[tuple(row.get(key) for key in keys)].append(row)
    output = []
    for key_values, bucket in sorted(buckets.items(), key=lambda item: tuple(str(x) for x in item[0])):
        out = dict(zip(keys, key_values))
        out.update(aggregate([row[metric_key] for row in bucket]))
        output.append(out)
    return output


def edit_group_metrics(rows: list[dict[str, Any]], group_key: str, condition_key: str,
                       dimension: str, key_field: str,
                       known_labels: set[str] | None = None) -> list[dict[str, Any]]:
    """Grouped exact-edit metrics; unresolved gold alignments never enter denominators."""
    group_items: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["gold_alignment_status"] != "ALIGNED" or row["prediction_alignment_status"] != "ALIGNED":
            continue
        for edit in row["gold_edits"]:
            value = edit.get("family_bucket") if dimension == "family" else edit.get(dimension)
            if dimension == "family" and value == "OUTSIDE_GEC_ONTOLOGY":
                continue
            if dimension == "tag" and known_labels is not None and value not in known_labels:
                continue
            group_items[(row.get(group_key), row.get(condition_key), value)].append({"row": row, "edit": edit, "side": "gold"})
        for edit in row["predicted_edits"]:
            value = edit.get("family_bucket") if dimension == "family" else edit.get(dimension)
            if dimension == "family" and value == "OUTSIDE_GEC_ONTOLOGY":
                continue
            if dimension == "tag" and known_labels is not None and value not in known_labels:
                continue
            group_items[(row.get(group_key), row.get(condition_key), value)].append({"row": row, "edit": edit, "side": "predicted"})
    # Count sets separately within each sample to prevent cross-sentence matches.
    all_groups = set(group_items)
    if dimension == "family":
        all_groups.update((None, condition, family)
                          for condition in {row.get(condition_key) for row in rows}
                          for family in set(SOURCE_NAME_MAP))
        group_conditions = {(row.get(group_key), row.get(condition_key)) for row in rows}
        all_groups.update((group, condition, family)
                          for group, condition in group_conditions
                          for family in set(SOURCE_NAME_MAP))
    if known_labels:
        group_conditions = {(row.get(group_key), row.get(condition_key)) for row in rows}
        all_groups.update((group, condition, label)
                          for group, condition in group_conditions for label in known_labels)
        all_groups.update((None, condition, label)
                          for condition in {row.get(condition_key) for row in rows}
                          for label in known_labels)
    output = []
    # Input is already row-level with gold/pred edit arrays; recompute robustly by group.
    for group, condition, label in sorted(all_groups, key=lambda t: tuple(str(x) for x in t)):
        tp = fp = fn = support = pred_count = unresolved = 0
        for row in rows:
            if (group is not None and row.get(group_key) != group) or (condition is not None and row.get(condition_key) != condition):
                continue
            if row["gold_alignment_status"] != "ALIGNED" or row["prediction_alignment_status"] != "ALIGNED":
                unresolved += 1
                continue
            gold = [e for e in row["gold_edits"] if (e.get("family_bucket") if dimension == "family" else e.get(dimension)) == label]
            pred = [e for e in row["predicted_edits"] if (e.get("family_bucket") if dimension == "family" else e.get(dimension)) == label]
            gc = Counter(edit_key(e, key_field) for e in gold)
            pc = Counter(edit_key(e, key_field) for e in pred)
            tp += sum((gc & pc).values()); fp += sum((pc - gc).values()); fn += sum((gc - pc).values())
            support += sum(gc.values()); pred_count += sum(pc.values())
        r = rates(tp, fp, fn)
        output.append({"group": group if group is not None else "POOLED_COMBINED", "condition": condition, "dimension": dimension,
                       "label": label, "gold_support": support, "predicted_count": pred_count,
                       "tp": tp, "fp": fp, "fn": fn, **r,
                       "gold_alignment_unresolved_rows": unresolved,
                       "denominator_note": ("support counts successful canonical registry tags only; unregistered fallback edits are excluded and reported in per_tag_coverage.csv" if dimension == "tag" else "support counts aligned gold edits only; unresolved gold rows are listed and excluded")})
    return output


def outside_ontology_edit_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve unregistered aligner edits for separate exact-label diagnostics."""
    return [{**row,
             "gold_edits": [e for e in row.get("gold_edits", []) if e.get("family") is None],
             "predicted_edits": [e for e in row.get("predicted_edits", []) if e.get("family") is None]}
            for row in rows]


def tag_coverage(rows: list[dict[str, Any]], group_key: str) -> list[dict[str, Any]]:
    """Summarize canonical-tag coverage while preserving overall row support."""
    combos = {(row.get(group_key), row.get("condition")) for row in rows}
    combos.update((None, condition) for condition in {row.get("condition") for row in rows})
    output=[]
    for group,condition in sorted(combos,key=lambda x:tuple(str(y) for y in x)):
        selected=[r for r in rows if (group is None or r.get(group_key)==group) and r.get("condition")==condition]
        aligned=[r for r in selected if r.get("gold_alignment_status")=="ALIGNED" and r.get("prediction_alignment_status")=="ALIGNED"]
        gold_edits=[e for r in aligned for e in r.get("gold_edits",[])]
        predicted_edits=[e for r in aligned for e in r.get("predicted_edits",[])]
        valid=[e for e in gold_edits if e.get("family") is not None]
        valid_predicted=[e for e in predicted_edits if e.get("family") is not None]
        gold_fallback=sum(e.get("tag_status")=="DETERMINISTIC_CONCRETE_FALLBACK" for e in gold_edits)
        pred_fallback=sum(e.get("tag_status")=="DETERMINISTIC_CONCRETE_FALLBACK" for e in predicted_edits)
        gold_unregistered=sum(e.get("tag_status")=="UNREGISTERED_LABEL" for e in gold_edits)
        pred_unregistered=sum(e.get("tag_status")=="UNREGISTERED_LABEL" for e in predicted_edits)
        unresolved=len(selected)-len(aligned)
        output.append({"group_dimension":group_key,"group":group if group is not None else "POOLED_COMBINED",
                       "condition":condition,"sample_support":len(selected),"aligned_sample_support":len(aligned),
                       "unresolved_alignment_rows":unresolved,"aligned_gold_edit_support":len(gold_edits),
                       "canonical_registry_tag_support":len(valid),"unregistered_gold_fallback_support":len(gold_edits)-len(valid),
                       "aligned_predicted_edit_count":len(predicted_edits),"canonical_registry_predicted_tag_count":len(valid_predicted),
                       "unregistered_predicted_fallback_count":len(predicted_edits)-len(valid_predicted),
                       "deterministic_concrete_fallback_gold_count":gold_fallback,
                       "deterministic_concrete_fallback_predicted_count":pred_fallback,
                       "unregistered_nonfallback_gold_count":gold_unregistered,
                       "unregistered_nonfallback_predicted_count":pred_unregistered,
                       "canonical_tag_edit_coverage":len(valid)/len(gold_edits) if gold_edits else None,
                       "source_adapter_unresolved_status_rows":sum(str(r.get("source_adapter_tag_status", "")).upper()=="UNRESOLVED" for r in selected),
                       "source_adapter_ambiguous_status_rows":sum(str(r.get("source_adapter_tag_status", "")).upper()=="AMBIGUOUS" for r in selected),
                       "source_adapter_multiple_edit_rows":sum("MULTIPLE" in str(r.get("source_adapter_reference_alignment_interpretation", "")).upper() or "MULTI_EDIT" in str(r.get("source_adapter_reference_alignment_interpretation", "")).upper() for r in selected),
                       "source_adapter_identity_conflict_rows":sum("IDENTITY_CONFLICT" in str(r.get("source_adapter_tag_status", "")).upper() for r in selected),
                       "source_adapter_fallback_reference_rows":sum("FALLBACK" in str(r.get("source_adapter_reference_alignment_interpretation", "")).upper() for r in selected),
                       "runtime_ambiguity_note":"The aligner emits one deterministic label path and a decision audit; it does not expose calibrated alignment ambiguity. Adapter statuses, multi-edit rows, fallback labels, and identity conflicts are disclosed separately and do not gate runtime scoring.",
                       "note":"Per-tag scores use registered canonical aligner labels only. Deterministic fallback text labels and failed alignments remain visible here; no rows are removed from sentence/noise scoring."})
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def load_tag_reassessment(path: Path, gold_rows: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Load the independent 900-row reference-alignment reassessment by stable ID."""
    manual_ids={str(r["sample_id"]) for r in gold_rows if r.get("source_type")=="manual_excel"}
    if not manual_ids:
        return {}, {}
    if not path.is_file():
        raise FileNotFoundError(f"manual rows require the corrected tag reassessment sidecar: {path}")
    rows=list(csv.DictReader(path.open(encoding="utf-8-sig",newline="")))
    by_id={str(r.get("sample_id")):r for r in rows}
    if len(by_id)!=len(rows) or set(by_id)!=manual_ids:
        raise ValueError("tag reassessment sample IDs do not match manual local gold rows")
    required=("corrected_tag_status","reference_alignment_interpretation","exact_text_replay",
              "registered_edit_tags_json","unregistered_fallback_tags_json","edit_trace_json")
    for sample_id,row in by_id.items():
        if any(key not in row for key in required):
            raise ValueError(f"tag reassessment schema missing a required field at {sample_id}")
        if row["exact_text_replay"] != "True":
            raise ValueError(f"tag reassessment failed exact replay at {sample_id}")
    return by_id, dict(Counter(str(r["corrected_tag_status"]) for r in rows))


def run(gold_path: Path, inference_path: Path, predictions_path: Path,
        prediction_manifest_path: Path, gate_path: Path, output_dir: Path) -> None:
    expected_outputs = ("row_level_condition_scores.parquet", "paired_row_metrics.parquet", "aggregate_metrics.csv",
                       "normalization_only_metrics.csv", "gec_stage_local_metrics.csv", "common_source_metrics.csv",
                       "per_tag_metrics.csv", "per_tag_coverage.csv", "per_full_label_metrics.csv", "outside_ontology_label_metrics.csv", "per_family_metrics.csv", "support_cross_tabs.csv", "inference_trace_diagnostics.csv", "evaluation_manifest.json")
    conflicts = [name for name in expected_outputs if (output_dir / name).exists()]
    if conflicts:
        raise FileExistsError(f"refusing to overwrite score artifacts: {conflicts}")
    if not all(p.is_file() for p in (gold_path, inference_path, predictions_path, prediction_manifest_path, gate_path)):
        raise FileNotFoundError("gold, inference input, prediction, prediction manifest, and provenance gate are required")
    provenance = validate_provenance_gate(gate_path, gold_path, inference_path, predictions_path, prediction_manifest_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    gold_rows = pq.read_table(gold_path).to_pylist()
    inference_table = pq.read_table(inference_path)
    if inference_table.schema.names != ["inference_id", "sample_id", "condition", "model_input"]:
        raise ValueError("inference input has unexpected or gold-bearing columns")
    inference_rows = inference_table.to_pylist()
    prediction_rows = pq.read_table(predictions_path).to_pylist()
    reassessment_path=ADAPTER_V3_DIR / "manual_extension_tag_alignment_reassessment_v2.csv"
    reassessment_by_id, reassessment_counts=load_tag_reassessment(reassessment_path,gold_rows)
    reassessment_interpretations=Counter(str(r.get("reference_alignment_interpretation", "UNKNOWN"))
                                          for r in reassessment_by_id.values())
    align_pair, tag_to_family = load_aligner()
    final_output_edit_counts, final_output_edit_sets = load_edit_scorer()
    gate = provenance["gate"]
    if len(gold_rows) != gate.get("samples") or len(inference_rows) != gate.get("prediction_rows") or len(prediction_rows) != gate.get("prediction_rows"):
        raise ValueError("scoring input row counts differ from validated provenance gate")
    for row in gold_rows:
        if not isinstance(row.get("sample_id"), str) or not row["sample_id"]:
            raise ValueError("local gold contains an invalid sample_id")
        for field in ("primary_noise_type", "non_normalized_input", "normalized_reference", "system_normalized_input", "grammar_target"):
            if not isinstance(row.get(field), str):
                raise ValueError(f"local gold field must be a string: {field} at {row['sample_id']}")
    for row in inference_rows:
        if any(not isinstance(row.get(field), str) or not row[field] for field in ("inference_id", "sample_id", "condition")):
            raise ValueError("inference input contains an invalid ID or condition")
        if not isinstance(row.get("model_input"), str):
            raise ValueError(f"inference model_input must be a string: {row.get('inference_id')}")
    for row in prediction_rows:
        if any(not isinstance(row.get(field), str) or not row[field] for field in ("inference_id", "sample_id", "condition")):
            raise ValueError("prediction contains an invalid ID or condition")
        if not isinstance(row.get("model_input"), str):
            raise ValueError(f"prediction model_input must be a string: {row.get('inference_id')}")
        prediction_output_text(row)
        if row.get("inference_status") != "SUCCESS":
            raise ValueError(f"prediction status is not SUCCESS: {row.get('inference_id')}")
    native_tag_counts: Counter[tuple[str, str]] = Counter()
    applied_tag_counts: Counter[tuple[str, str]] = Counter()
    trace_summary: Counter[str] = Counter()
    gold_by_id = unique_index(gold_rows, "sample_id", "local gold")
    expected_by_inference = unique_index(inference_rows, "inference_id", "inference input")
    pred_by_inference = unique_index(prediction_rows, "inference_id", "prediction output")
    if set(expected_by_inference) != set(pred_by_inference):
        raise ValueError("prediction inference_id set differs from frozen inference inputs")
    if len(gold_rows) * 2 != len(inference_rows):
        raise ValueError("must have exactly two inference rows per gold sample")
    paired: dict[tuple[str, str], dict[str, Any]] = {}
    all_output = []
    for inference_id, expected in expected_by_inference.items():
        prediction = pred_by_inference[inference_id]
        sample_id = str(expected["sample_id"])
        if sample_id not in gold_by_id:
            raise ValueError(f"inference row has no local gold sample: {sample_id}")
        gold = gold_by_id[sample_id]
        reassessment=reassessment_by_id.get(sample_id,{})
        if any(prediction.get(field) != expected.get(field) for field in ("sample_id", "condition", "model_input")):
            raise ValueError(f"prediction/input mapping mismatch at {inference_id}")
        native, applied, iteration_trace = parse_prediction_traces(prediction)
        for item in native:
            native_tag_counts[(str(expected["condition"]), item["model_native_tag"])] += 1
        for item in applied:
            applied_tag_counts[(str(expected["condition"]), item["tag"])] += 1
        trace_summary[f"{expected['condition']}:samples"] += 1
        trace_summary[f"{expected['condition']}:iteration_records"] += len(iteration_trace)
        trace_summary[f"{expected['condition']}:native_token_records"] += len(native)
        trace_summary[f"{expected['condition']}:applied_token_records"] += len(applied)
        condition = str(expected["condition"])
        if condition not in EXPECTED_CONDITIONS:
            raise ValueError(f"unexpected inference condition: {condition}")
        local_source = str(expected["model_input"])
        expected_source = str(gold["system_normalized_input"] if condition == "NORM" else gold["non_normalized_input"])
        if local_source != expected_source:
            raise ValueError(f"frozen model input differs from gold branch source at {inference_id}")
        final = prediction_output_text(prediction)
        target = str(gold["grammar_target"])
        runtime = row_metrics(local_source, target, final, align_pair, tag_to_family,
                              final_output_edit_counts, final_output_edit_sets)
        common_source = row_metrics(str(gold["non_normalized_input"]), target, final, align_pair, tag_to_family,
                                    final_output_edit_counts, final_output_edit_sets)
        common_source["gold_alignment_status"] = common_source.get("gold_alignment_status")
        record = {
            "sample_id": sample_id,
            "inference_id": inference_id,
            "condition": condition,
            "source_dataset_label": gold.get("source_dataset_label"),
            "provenance_class": gold.get("provenance_class"),
            "source_adapter_tag_status": reassessment.get("corrected_tag_status", gold.get("tag_status")),
            "source_adapter_reference_alignment_interpretation": reassessment.get("reference_alignment_interpretation"),
            "source_adapter_registered_edit_tags_json": reassessment.get("registered_edit_tags_json"),
            "source_adapter_fallback_edit_tags_json": reassessment.get("unregistered_fallback_tags_json"),
            "primary_noise_type": gold.get("primary_noise_type"),
            "non_normalized_input": gold.get("non_normalized_input"),
            "system_normalized_input": gold.get("system_normalized_input"),
            "normalized_reference": gold.get("normalized_reference"),
            "grammar_target": target,
            "model_input": local_source,
            "final_output": final,
            "model_native_tags_json": prediction.get("model_native_tags_json"),
            "applied_tags_json": prediction.get("applied_tags_json"),
            "iteration_trace_json": prediction.get("iteration_trace_json"),
            "runtime_metrics_json": json.dumps(runtime, ensure_ascii=False, separators=(",", ":")),
            "common_source_metrics_json": json.dumps(common_source, ensure_ascii=False, separators=(",", ":")),
        }
        key = (sample_id, condition)
        if key in paired:
            raise ValueError(f"duplicate sample/condition pair: {key}")
        paired[key] = record
        all_output.append(record)
    if set(condition for _, condition in paired) != EXPECTED_CONDITIONS:
        raise ValueError("both NORM and RAW condition branches are required")
    for sample_id in gold_by_id:
        if any((sample_id, condition) not in paired for condition in EXPECTED_CONDITIONS):
            raise ValueError(f"incomplete two-branch pairing for {sample_id}")

    normalization_rows = []
    stage_rows = []
    common_rows = []
    for sample_id, gold in gold_by_id.items():
        raw = str(gold["non_normalized_input"]); target_norm = str(gold["normalized_reference"])
        sys_norm = str(gold["system_normalized_input"])
        norm_metric = row_metrics(raw, target_norm, sys_norm, align_pair, tag_to_family,
                                  final_output_edit_counts, final_output_edit_sets)
        normalization_rows.append({"sample_id": sample_id, "source_dataset_label": gold.get("source_dataset_label"),
                                   "provenance_class": gold.get("provenance_class"), "primary_noise_type": gold.get("primary_noise_type"),
                                   "metrics": norm_metric})
        for cond in ("NORM", "RAW"):
            record = paired[(sample_id, cond)]
            stage_rows.append({"sample_id": sample_id, "condition": cond,
                               "source_dataset_label": gold.get("source_dataset_label"),
                               "provenance_class": gold.get("provenance_class"), "primary_noise_type": gold.get("primary_noise_type"),
                               "metrics": json.loads(record["runtime_metrics_json"])})
            common_rows.append({"sample_id": sample_id, "condition": cond,
                                "source_dataset_label": gold.get("source_dataset_label"),
                                "provenance_class": gold.get("provenance_class"), "primary_noise_type": gold.get("primary_noise_type"),
                                "metrics": json.loads(record["common_source_metrics_json"])})

    aggregate_rows: list[dict[str, Any]] = []
    for name, rows in (("NORMALIZATION_ONLY", normalization_rows), ("GEC_STAGE_LOCAL", stage_rows), ("COMMON_SOURCE_END_TO_END", common_rows)):
        for keys in (("condition",), ("primary_noise_type",), ("source_dataset_label",), ("source_dataset_label", "primary_noise_type"), ("condition", "primary_noise_type"), ("condition", "source_dataset_label"), ("condition", "source_dataset_label", "primary_noise_type")):
            if name == "NORMALIZATION_ONLY" and "condition" in keys:
                continue
            if name != "NORMALIZATION_ONLY" and "condition" not in keys:
                # Retain source/noise summaries pooled across conditions only for normalization-only.
                continue
            for item in grouped(rows, keys):
                aggregate_rows.append({"metric_scope": name, **item})

    # Add a pooled combined row and source strata for each scope/condition.
    for name, rows in (("NORMALIZATION_ONLY", normalization_rows), ("GEC_STAGE_LOCAL", stage_rows), ("COMMON_SOURCE_END_TO_END", common_rows)):
        conditions = [None] if name == "NORMALIZATION_ONLY" else ["NORM", "RAW"]
        for cond in conditions:
            bucket = [r for r in rows if cond is None or r.get("condition") == cond]
            aggregate_rows.append({"metric_scope": name, "stratum": "POOLED_COMBINED", "condition": cond, **aggregate([r["metrics"] for r in bucket])})

    edit_metric_rows = []
    for row in all_output:
        runtime = json.loads(row["runtime_metrics_json"])
        edit_metric_rows.append({"sample_id": row["sample_id"], "condition": row["condition"],
                                 "source_dataset_label": row["source_dataset_label"],
                                 "primary_noise_type": row["primary_noise_type"],
                                 "source_adapter_tag_status": row.get("source_adapter_tag_status"),
                                 "source_adapter_reference_alignment_interpretation": row.get("source_adapter_reference_alignment_interpretation"),
                                 "gold_alignment_status": runtime["gold_alignment_status"],
                                 "prediction_alignment_status": runtime["prediction_alignment_status"],
                                 "gold_edits": runtime.get("gold_edits", []),
                                 "predicted_edits": runtime.get("predicted_edits", [])})
    tag_rows = edit_group_metrics(edit_metric_rows, "primary_noise_type", "condition", "tag", "tag", set(tag_to_family))
    tag_rows += edit_group_metrics(edit_metric_rows, "source_dataset_label", "condition", "tag", "tag", set(tag_to_family))
    tag_rows += edit_group_metrics(edit_metric_rows, "__all_rows", "condition", "tag", "tag", set(tag_to_family))
    family_rows = edit_group_metrics(edit_metric_rows, "primary_noise_type", "condition", "family", "family_bucket")
    family_rows += edit_group_metrics(edit_metric_rows, "source_dataset_label", "condition", "family", "family_bucket")
    family_rows += edit_group_metrics(edit_metric_rows, "__all_rows", "condition", "family", "family_bucket")
    all_full_labels = {str(edit.get("full_label")) for row in edit_metric_rows
                       for edit in row.get("gold_edits", []) + row.get("predicted_edits", [])}
    full_label_rows = edit_group_metrics(edit_metric_rows, "primary_noise_type", "condition", "full_label", "full_label", all_full_labels)
    full_label_rows += edit_group_metrics(edit_metric_rows, "source_dataset_label", "condition", "full_label", "full_label", all_full_labels)
    full_label_rows += edit_group_metrics(edit_metric_rows, "__all_rows", "condition", "full_label", "full_label", all_full_labels)
    outside_rows = outside_ontology_edit_rows(edit_metric_rows)
    outside_labels = {str(edit.get("full_label")) for row in outside_rows
                      for edit in row.get("gold_edits", []) + row.get("predicted_edits", [])}
    outside_label_metrics = edit_group_metrics(outside_rows, "primary_noise_type", "condition", "full_label", "full_label", outside_labels)
    outside_label_metrics += edit_group_metrics(outside_rows, "source_dataset_label", "condition", "full_label", "full_label", outside_labels)
    outside_label_metrics += edit_group_metrics(outside_rows, "__all_rows", "condition", "full_label", "full_label", outside_labels)
    coverage_rows = tag_coverage(edit_metric_rows, "primary_noise_type")
    coverage_rows += tag_coverage(edit_metric_rows, "source_dataset_label")
    cross_rows: list[dict[str, Any]] = []
    for dimension_rows, dimension in ((tag_rows, "tag"), (family_rows, "family")):
        for item in dimension_rows:
            if item.get("group") == "POOLED_COMBINED":
                continue
            cross_rows.append({"cross_tab": f"noise_type_x_{dimension}" if item.get("group") in {"SLANG", "ABBREVIATION", "SPELLING_VARIATION"} else f"source_dataset_x_{dimension}", **item})
    for item in grouped(common_rows, ("condition", "source_dataset_label", "primary_noise_type")):
        cross_rows.append({"cross_tab": "source_dataset_x_noise_type", **item})

    trace_diagnostic_rows = []
    for condition in sorted(EXPECTED_CONDITIONS):
        for (cond, tag), count in sorted(native_tag_counts.items()):
            if cond == condition:
                trace_diagnostic_rows.append({"condition": condition, "trace_kind": "MODEL_NATIVE_TAG", "tag": tag, "count": count})
        for (cond, tag), count in sorted(applied_tag_counts.items()):
            if cond == condition:
                trace_diagnostic_rows.append({"condition": condition, "trace_kind": "APPLIED_TAG", "tag": tag, "count": count})
        for key in ("samples", "iteration_records", "native_token_records", "applied_token_records"):
            trace_diagnostic_rows.append({"condition": condition, "trace_kind": "TRACE_SUMMARY", "tag": key,
                                          "count": trace_summary[f"{condition}:{key}"]})

    # Combined manual source-vs-alignment coverage; preserves 30 NONE and SLG-0060 disclosures.
    declared_tag_rows = reassessment_counts or Counter(str(r.get("tag_status", "UNKNOWN")) for r in gold_rows if r.get("source_type") == "manual_excel")

    # Write row-level paired data with one sample row and explicit per-condition metrics.
    row_level = []
    for sample_id, gold in gold_by_id.items():
        n = paired[(sample_id, "NORM")]; r = paired[(sample_id, "RAW")]
        row_level.append({
            "sample_id": sample_id, "source_dataset_label": gold.get("source_dataset_label"),
            "provenance_class": gold.get("provenance_class"), "primary_noise_type": gold.get("primary_noise_type"),
            "norm_tp": n["common_source_metrics"].get("tp"), "norm_fp": n["common_source_metrics"].get("fp"),
            "norm_fn": n["common_source_metrics"].get("fn"), "norm_e_before": n["common_source_metrics"].get("e_before"),
            "norm_e_after": n["common_source_metrics"].get("e_after"), "norm_precision": n["common_source_metrics"].get("precision"),
            "norm_recall": n["common_source_metrics"].get("recall"), "norm_f0_5": n["common_source_metrics"].get("f0_5"),
            "norm_err": n["common_source_metrics"].get("err"), "norm_sentence_exact": n["common_source_metrics"].get("sentence_exact"),
            "raw_tp": r["common_source_metrics"].get("tp"), "raw_fp": r["common_source_metrics"].get("fp"),
            "raw_fn": r["common_source_metrics"].get("fn"), "raw_e_before": r["common_source_metrics"].get("e_before"),
            "raw_e_after": r["common_source_metrics"].get("e_after"), "raw_precision": r["common_source_metrics"].get("precision"),
            "raw_recall": r["common_source_metrics"].get("recall"), "raw_f0_5": r["common_source_metrics"].get("f0_5"),
            "raw_err": r["common_source_metrics"].get("err"), "raw_sentence_exact": r["common_source_metrics"].get("sentence_exact"),
            "norm_alignment_status": n["common_source_metrics"].get("status"),
            "raw_alignment_status": r["common_source_metrics"].get("status"),
        })

    pq.write_table(pa.Table.from_pylist(all_output), output_dir / "row_level_condition_scores.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(row_level), output_dir / "paired_row_metrics.parquet", compression="zstd")
    write_csv(output_dir / "aggregate_metrics.csv", aggregate_rows)
    write_csv(output_dir / "normalization_only_metrics.csv", [r for r in aggregate_rows if r["metric_scope"] == "NORMALIZATION_ONLY"])
    write_csv(output_dir / "gec_stage_local_metrics.csv", [r for r in aggregate_rows if r["metric_scope"] == "GEC_STAGE_LOCAL"])
    write_csv(output_dir / "common_source_metrics.csv", [r for r in aggregate_rows if r["metric_scope"] == "COMMON_SOURCE_END_TO_END"])
    write_csv(output_dir / "per_tag_metrics.csv", tag_rows)
    write_csv(output_dir / "per_tag_coverage.csv", coverage_rows)
    write_csv(output_dir / "per_family_metrics.csv", family_rows)
    write_csv(output_dir / "per_full_label_metrics.csv", full_label_rows)
    write_csv(output_dir / "outside_ontology_label_metrics.csv", outside_label_metrics or [{
        "group": "NO_OUTSIDE_ONTOLOGY_LABELS", "condition": None, "dimension": "full_label", "label": None,
        "gold_support": 0, "predicted_count": 0, "tp": 0, "fp": 0, "fn": 0,
        "denominator_note": "No unregistered aligner labels were present."
    }])
    write_csv(output_dir / "support_cross_tabs.csv", cross_rows)
    write_csv(output_dir / "inference_trace_diagnostics.csv", trace_diagnostic_rows)
    manifest = {
        "status": "POST_COLAB_SCORED",
        "candidate_name": "candidate_D_maximal_curated_one_total_per_sentence",
        "scorer_path": str(Path(__file__).resolve()),
        "scorer_sha256": sha256(Path(__file__).resolve()),
        "aligner_sha256": sha256(ALIGNER), "tag_registry_sha256": sha256(REGISTRY),
        "overall_edit_scorer_sha256": sha256(EDIT_METRICS), "scoring_tokenizer_sha256": sha256(TOKENIZER),
        "inputs": {"local_gold": {"path": str(gold_path), "sha256": sha256(gold_path), "rows": len(gold_rows)},
                   "inference_inputs": {"path": str(inference_path), "sha256": sha256(inference_path), "rows": len(inference_rows)},
                   "predictions": {"path": str(predictions_path), "sha256": sha256(predictions_path), "rows": len(prediction_rows)},
                   "prediction_manifest": {"path": str(prediction_manifest_path), "sha256": sha256(prediction_manifest_path)},
                   "provenance_gate": {"path": str(gate_path), "sha256": provenance["gate_sha256"], "status": gate.get("status"), "pins": gate.get("pins")},
                   "manual_tag_reassessment": ({"path":str(reassessment_path),"sha256":sha256(reassessment_path),"rows":sum(reassessment_counts.values())} if reassessment_counts else None)},
        "inference_trace_summary": {"by_condition": {condition: {key: trace_summary[f"{condition}:{key}"] for key in ("samples", "iteration_records", "native_token_records", "applied_token_records")} for condition in sorted(EXPECTED_CONDITIONS)},
                                    "native_tag_vocabulary_size": len({tag for (_condition, tag) in native_tag_counts}),
                                    "applied_tag_vocabulary_size": len({tag for (_condition, tag) in applied_tag_counts})},
        "output_hashes": {},
        "manual_adapter_tag_status_counts": dict(declared_tag_rows),
        "manual_adapter_reference_interpretation_counts": dict(reassessment_interpretations),
        "metric_semantics": {
            "edit_identity": "same sample, source token index, source character span, and canonical aligned transformation label",
            "overall_edit_identity": "the frozen Stage 3 project's final_output_edit_counts operation multiset (same source-relative token position, operation type, before token, and after token); it applies to every tokenizable row independently of tag registry coverage",
            "canonical_tag_taxonomy": "per_tag_metrics.csv groups on the registered base label before @; per_full_label_metrics.csv preserves and scores the complete aligner label including any @ suffix, with token index and source span",
            "canonical_tag_resolution": "only labels in the frozen registry enter canonical per-tag denominators. Other labels remain in full-label metrics, outside_ontology_label_metrics.csv, and per_tag_coverage.csv. Unregistered labels are excluded from methodology-family P/R/F0.5 to prevent unrelated fallback labels from becoming family true positives. Runtime alignment is branch-specific and governed by actual source-to-target and source-to-output alignments. The project aligner reports a deterministic label path and target replay, not a calibrated ambiguity probability. The v2 adapter reassessment separates deterministic multi-edit, fallback, and identity-conflict cases; multiple edits are not treated as ambiguity",
            "F0.5": "1.25*TP/(1.25*TP+0.25*FN+FP)",
            "ERR": "100*(E_before-E_after)/E_before; null when E_before=0",
            "micro_zero_denominator": "precision/recall/F0.5 are null when their corpus denominator is zero",
            "row_zero_denominator": "undefined row metrics are null and reported in aggregate undefined counts; paired tests use complete pairs only",
            "per_tag_family_denominator": "only rows with successful canonical input-to-target and input-to-final alignments contribute; alignment failures are separately counted",
            "unknown_tag_family": "tag labels absent from the frozen canonical registry are retained in OUTSIDE_GEC_ONTOLOGY and not forced into a methodology family",
            "normalization_reference": "used only as local normalization metric target; not supplied to model inference",
            "paired_common_source": "non_normalized_input is the source for both NORM and RAW end-to-end branches",
        },
        "files": ["row_level_condition_scores.parquet", "paired_row_metrics.parquet", "aggregate_metrics.csv", "normalization_only_metrics.csv", "gec_stage_local_metrics.csv", "common_source_metrics.csv", "per_tag_metrics.csv", "per_tag_coverage.csv", "per_full_label_metrics.csv", "outside_ontology_label_metrics.csv", "per_family_metrics.csv", "support_cross_tabs.csv", "inference_trace_diagnostics.csv"],
    }
    for name in manifest["files"]:
        path = output_dir / name
        manifest["output_hashes"][name] = sha256(path)
    (output_dir / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "samples": len(gold_rows), "condition_rows": len(all_output),
                      "outputs": manifest["output_hashes"]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--inference-inputs", type=Path, default=DEFAULT_INFERENCE_INPUTS)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--prediction-manifest", type=Path, default=DEFAULT_PREDICTION_MANIFEST)
    parser.add_argument("--gate", type=Path, default=GATE_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    run(args.gold, args.inference_inputs, args.predictions,
        args.prediction_manifest, args.gate, args.output_dir)


if __name__ == "__main__":
    main()
