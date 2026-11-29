"""Compare frozen Candidate D with the isolated UnifiedNormalizer POC.

Run from the FILLY repository root:
    python reports/curated_ngram_investigation/behavior_equivalence/compare_candidate_d_unified.py

This is normalization-only. It reads only raw text, IDs/source type, frozen D
output/operation trace, and frozen eligibility counts from the pooled artifact.
It never reads GEC targets, references, tags, predictions, or sealed TEST_v2.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow.parquet as pq


def find_repo() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "backend/app/services/normalizer.py").is_file():
            return parent
    raise RuntimeError("could not locate FILLY repository root")


REPO = find_repo()
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO))

from reports.curated_ngram_investigation.unified_normalizer import (  # noqa: E402
    UnifiedNormalizer,
    make_candidate_d_normalizer,
)


INVESTIGATION = REPO / "reports/curated_ngram_investigation"
OUT_DIR = INVESTIGATION / "behavior_equivalence_final"
NORMALIZER_PATH = REPO / "backend/app/services/normalizer.py"
GENERATOR_PATH = REPO / "reports/normalizer_tuning/one_shot_maximal_curated_sweep/generate_candidates.py"
MAXIMAL_MAPPING_PATH = REPO / "reports/normalizer_tuning/one_shot_maximal_curated_sweep/maximal_mapping_set.json"
MAXIMAL_MANIFEST_PATH = MAXIMAL_MAPPING_PATH.with_name("maximal_mapping_manifest.json")
SYNTHETIC_INPUT_PATH = REPO / "reports/mock_defense_colab_eval_20261119/input/normalizer_outputs.parquet"
FROZEN_D_CANDIDATES_PATH = REPO / "reports/normalizer_tuning/one_shot_maximal_curated_sweep/candidate_normalizer_inputs.parquet"
POOLED_D_PATH = REPO / "reports/evaluation/combined_manual_extension/normalization_work/candidate_d_normalized_inputs.parquet"
NORMALIZATION_MANIFEST_PATH = POOLED_D_PATH.with_name("normalization_manifest.json")
MANUAL_ADAPTED_INPUT_PATH = REPO / "reports/evaluation/combined_manual_extension/filly_manual_gec_positive_adapted.parquet"
NORMALIZER_RESOURCE_DIR = REPO / "backend/artifacts/normalizer"
NORMALIZER_RESOURCE_FILES = {
    "rules": "rules.json",
    "vocabulary": "vocabulary.txt",
    "curated_mappings": "curated_mappings.json",
}

EXPECTED = {
    "normalizer_source": "2c73a835e151eb7d62d8fc9ce562f57e0ed17ce24ec44eb6f91500d3c2e3a402",
    "candidate_generator": "b607f70916de4ea2e1c21c746100f6014036d1465d33160ba91c33eb2635be47",
    "maximal_mapping_file": "5db2bfce7e1afc1836b7a27be26bdc89b5da921522e5484ddbf3ccec3df9f014",
    "candidate_artifact": "26e84969817e16cb4bd71b95a9b21a8823ce2c0f66ad0f80b8f8e2ffbfb53bda",
    "synthetic_inputs": "29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f",
    "pooled_d": "f8ae8ee27f72c51ebf304bb436e039426b53afbe798296e04c74c4dc0aebb3f7",
    "synthetic_source_dataset": "c9b984f0e986907a6dc0c993a75bc28a2f63238a18d2fcae68416ffc8330ce91",
    "adapted_manual_dataset": "48b4151500abba377dccd628675608f4d43cf4a351ed45c70aa18e8611448401",
}
ROWS_OUT = OUT_DIR / "curated_integration_equivalence_rows.parquet"
SUMMARY_OUT = OUT_DIR / "curated_integration_equivalence_summary.json"
BENCHMARK_OUT = OUT_DIR / "curated_integration_performance_benchmark.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _load_original_generator():
    name = "filly_candidate_d_generator_for_equivalence"
    spec = importlib.util.spec_from_file_location(name, GENERATOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load frozen Candidate D generator: {GENERATOR_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _verify_frozen_resources() -> dict[str, Any]:
    actual = {
        "normalizer_source": sha256(NORMALIZER_PATH),
        "candidate_generator": sha256(GENERATOR_PATH),
        "maximal_mapping_file": sha256(MAXIMAL_MAPPING_PATH),
        "candidate_artifact": sha256(FROZEN_D_CANDIDATES_PATH),
        "synthetic_inputs": sha256(SYNTHETIC_INPUT_PATH),
        "pooled_d": sha256(POOLED_D_PATH),
        "adapted_manual_dataset": sha256(MANUAL_ADAPTED_INPUT_PATH),
        **{
            f"normalizer_{name}": sha256(NORMALIZER_RESOURCE_DIR / filename)
            for name, filename in NORMALIZER_RESOURCE_FILES.items()
        },
    }
    for key, expected in EXPECTED.items():
        if key in actual and actual[key] != expected:
            raise ValueError(f"frozen {key} SHA-256 mismatch: {actual[key]} != {expected}")
    manifest = json.loads(NORMALIZATION_MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("status") != "CANDIDATE_D_NORMALIZATION_COMPLETE":
        raise ValueError("pooled normalization manifest is not complete")
    if manifest.get("normalizer_outputs_equal_frozen_candidate_d_artifact") is not True:
        raise ValueError("pooled manifest does not certify replay to frozen Candidate D")
    if manifest.get("output", {}).get("sha256") != actual["pooled_d"]:
        raise ValueError("pooled artifact checksum differs from normalization manifest")
    if manifest.get("inputs", {}).get("existing_dataset_sha256") != EXPECTED["synthetic_source_dataset"]:
        raise ValueError("synthetic input dataset hash differs from frozen source manifest")
    if manifest.get("inputs", {}).get("adapted_manual_dataset_sha256") != EXPECTED["adapted_manual_dataset"]:
        raise ValueError("adapted manual input hash differs from the expected frozen source")
    for name in NORMALIZER_RESOURCE_FILES:
        if manifest.get("hashes", {}).get(name) != actual[f"normalizer_{name}"]:
            raise ValueError(f"current normalizer {name} resource differs from frozen manifest")
    if manifest.get("existing_rows") != 8199 or manifest.get("manual_rows_normalized") != 900:
        raise ValueError("pooled source counts differ from the frozen 8,199 + 900 design")
    return {"actual_hashes": actual, "manifest": manifest}


def _load_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # Explicitly request only normalization inputs and baseline outputs. Gold/GEC
    # columns are not read into this process or passed to either normalizer.
    safe_columns = [
        "sample_id",
        "source_type",
        "non_normalized_input",
        "system_normalized_input",
        "candidate_d_operation_trace_json",
        "candidate_d_eligible_operation_count",
    ]
    rows = pq.read_table(POOLED_D_PATH, columns=safe_columns).to_pylist()
    ids = [str(row["sample_id"]) for row in rows]
    if len(rows) != 9099 or len(set(ids)) != 9099:
        raise ValueError("expected 9,099 unique pooled rows")
    groups = Counter(row["source_type"] for row in rows)
    if groups != Counter({"synthetic": 8199, "manual_excel": 900}):
        raise ValueError(f"unexpected pooled source partition: {dict(groups)}")

    # Cross-check all synthetic raw inputs against the frozen 8,199 challenge.
    challenge = pq.read_table(
        SYNTHETIC_INPUT_PATH, columns=["sample_id", "non_normalized_input"]
    ).to_pylist()
    challenge_by_id = {str(row["sample_id"]): row["non_normalized_input"] for row in challenge}
    synthetic = [row for row in rows if row["source_type"] == "synthetic"]
    manual_rows = [row for row in rows if row["source_type"] == "manual_excel"]
    if len(challenge_by_id) != 8199 or len(synthetic) != 8199:
        raise ValueError("synthetic frozen input row count mismatch")
    if any(challenge_by_id.get(str(row["sample_id"])) != row["non_normalized_input"] for row in synthetic):
        raise ValueError("pooled synthetic raw inputs differ from frozen challenge")

    # Independently bind manual raw text to its frozen adapted source. Only IDs
    # and input text are read; no GEC references, gold, targets, tags, or scores.
    manual_source = pq.read_table(
        MANUAL_ADAPTED_INPUT_PATH, columns=["sample_id", "non_normalized_input"]
    ).to_pylist()
    manual_by_id = {str(row["sample_id"]): row["non_normalized_input"] for row in manual_source}
    pooled_manual_by_id = {str(row["sample_id"]): row["non_normalized_input"] for row in manual_rows}
    if len(manual_source) != 900 or len(manual_by_id) != 900 or len(pooled_manual_by_id) != 900:
        raise ValueError("manual adapted source and pooled rows must each have 900 unique IDs")
    if set(manual_by_id) != set(pooled_manual_by_id) or any(
        manual_by_id[sample_id] != pooled_manual_by_id[sample_id] for sample_id in manual_by_id
    ):
        raise ValueError("pooled manual raw inputs differ from frozen adapted manual source")


    # Verify that the 8,199-row frozen Candidate D source artifact agrees with
    # the pooled record's normalization and selected operation trace.
    candidate_table = pl.read_parquet(
        FROZEN_D_CANDIDATES_PATH,
        columns=[
            "candidate_name",
            "sample_id",
            "non_normalized_input",
            "candidate_normalizer_output",
            "candidate_operation_trace_json",
        ],
    ).filter(pl.col("candidate_name") == "candidate_D_maximal_curated_one_total_per_sentence")
    candidate_rows = candidate_table.to_dicts()
    candidate_by_id = {str(row["sample_id"]): row for row in candidate_rows}
    if len(candidate_by_id) != 8199 or set(candidate_by_id) != {str(row["sample_id"]) for row in synthetic}:
        raise ValueError("frozen Candidate D rows do not align to synthetic inputs")
    for row in synthetic:
        frozen = candidate_by_id[str(row["sample_id"])]
        if frozen["non_normalized_input"] != row["non_normalized_input"]:
            raise ValueError(f"frozen input text changed for {row['sample_id']}")
        if frozen["candidate_normalizer_output"] != row["system_normalized_input"]:
            raise ValueError(f"frozen output artifacts differ for {row['sample_id']}")
        if json.loads(frozen["candidate_operation_trace_json"]) != json.loads(row["candidate_d_operation_trace_json"]):
            raise ValueError(f"frozen operation traces differ for {row['sample_id']}")
    return rows, {
        "source_counts": dict(groups),
        "candidate_d_synthetic_rows_verified": len(candidate_rows),
        "adapted_manual_input_rows_verified": len(manual_source),
    }


def _operation_view(op: dict[str, Any]) -> dict[str, Any]:
    kind = str(op.get("kind", "")).casefold()
    if kind in {"curated", "curated_rule"}:
        kind = "CURATED"
    elif kind in {"automatic", "ngram_dld", "auto_ngram"}:
        kind = "AUTO_NGRAM"
    confidence = op.get("confidence")
    if isinstance(confidence, dict):
        confidence = {
            "best_dld": confidence.get("best_dld"),
            "margin": confidence.get("margin"),
            "candidate_count": confidence.get("candidate_count"),
            "best_rule_weight": confidence.get("best_rule_weight"),
        }
    else:
        confidence = None
    return {
        "kind": kind,
        "start": int(op["start"]),
        "end": int(op["end"]),
        "source": str(op.get("source", op.get("word", ""))),
        "replacement": str(op.get("replacement", op.get("suggestion", ""))),
        "confidence": confidence,
        "provenance": op.get("provenance"),
        "rule_id": op.get("rule_id", op.get("source_id")),
        "source_ids": list(op.get("source_ids", [])),
        "rule_category": op.get("rule_category", op.get("category")),
    }


def _expected_trace_view(raw_trace: str | None) -> list[dict[str, Any]]:
    payload = json.loads(raw_trace or "[]")
    return [_operation_view(item) for item in payload]


def _signature(op: dict[str, Any] | None, *, with_confidence: bool = False) -> tuple[Any, ...] | None:
    if op is None:
        return None
    core = (op["kind"], op["start"], op["end"], op["source"], op["replacement"])
    return core + ((stable_json(op.get("confidence")),) if with_confidence else ())


def _attach_current_provenance(op: dict[str, Any] | None, normalizer: Any) -> dict[str, Any] | None:
    if op is None:
        return None
    result = dict(op)
    if op["kind"] == "CURATED":
        from app.services import normalizer as native

        mapping = normalizer.curated_mappings.get(native._curated_form_key(op["source"])) or {}
        category_value = mapping.get("category")
        category = str(category_value).casefold() if category_value else None
        if category and category.endswith("_curated"):
            category = category[:-8]
        result.update({
            "provenance": f"CURATED_{category.upper().replace(' ', '_')}" if category else "CURATED_UNCLASSIFIED",
            "rule_id": mapping.get("source_id"),
            "source_ids": list(mapping.get("source_ids", [])),
            "rule_category": category,
        })
    else:
        result.update({"provenance": "AUTO_NGRAM", "rule_id": None, "source_ids": [], "rule_category": None})
    return result


def _provenance_signature(op: dict[str, Any] | None) -> tuple[Any, ...] | None:
    if op is None:
        return None
    return (op.get("provenance"), op.get("rule_category"), op.get("rule_id"), stable_json(op.get("source_ids", [])))


def _proposed_rank_key(op: dict[str, Any]) -> tuple[Any, ...]:
    if op["kind"] == "CURATED":
        return (0, op["start"], op["end"], op["source"].casefold(), op["replacement"].casefold())
    confidence = op.get("confidence") or {}
    margin = confidence.get("margin")
    margin_rank = float("inf") if margin is None else float(margin)
    return (
        1, int(confidence.get("best_dld") or 0), -margin_rank,
        int(confidence.get("candidate_count") or 0),
        -float(confidence.get("best_rule_weight") or 0.0),
        op["start"], op["end"], op["source"].casefold(), op["replacement"].casefold(),
    )


def _candidate_view(candidate: dict[str, Any]) -> dict[str, Any]:
    return _operation_view(candidate)


def _norm_result(result: Any) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    trace = result.to_dict()
    selected = _candidate_view(trace["selected_operation"]) if trace.get("selected_operation") else None
    candidates = trace.get("candidates", [])
    return str(trace["normalized_text"]), trace, candidates


def _make_current_normalizer(generator):
    accepted = generator.load_mappings(MAXIMAL_MAPPING_PATH)
    return generator.make_normalizer(accepted, "maximal_curated")[0]


def _setup_engines(generator) -> tuple[Any, Any, Any, dict[str, float]]:
    started = time.perf_counter()
    current = _make_current_normalizer(generator)
    current_load_s = time.perf_counter() - started
    started = time.perf_counter()
    proposed_native = make_candidate_d_normalizer(
        mapping_set_path=MAXIMAL_MAPPING_PATH,
        mapping_manifest_path=MAXIMAL_MANIFEST_PATH,
    )
    proposed_load_s = time.perf_counter() - started
    proposed = UnifiedNormalizer(proposed_native)
    return current, proposed_native, proposed, {
        "current_candidate_d_normalizer_resource_load_and_mapping_injection_seconds": current_load_s,
        "proposed_candidate_d_normalizer_resource_load_and_mapping_compilation_seconds": proposed_load_s,
    }


def _curated_matches(text: str, normalizer: Any) -> list[dict[str, Any]]:
    pattern = normalizer._curated_pattern if normalizer.use_curated_mappings else None
    if pattern is None:
        return []
    from app.services import normalizer as native

    protected = native._protected_spans(text)
    matches = []
    for match in pattern.finditer(text):
        start, end = match.span()
        if any(start < protected_end and end > protected_start for protected_start, protected_end in protected):
            continue
        source = match.group()
        key = native._curated_form_key(source)
        mapping = normalizer.curated_mappings.get(key)
        if mapping is None:
            continue
        replacement = native._apply_case(source, str(mapping["normalized"]))
        matches.append({
            "start": start,
            "end": end,
            "source": source,
            "replacement": replacement,
            "no_op": replacement == source,
            "rule_id": mapping.get("source_id"),
            "source_ids": list(mapping.get("source_ids", [])),
            "rule_category": mapping.get("category"),
        })
    return matches


def _counterfactual_masked_auto(text: str, normalizer: Any, matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Record automatic edits that current curated-span masking would hide."""
    from app.services import normalizer as native

    protected = native._protected_spans(text)
    match_spans = [(item["start"], item["end"]) for item in matches]
    found: list[dict[str, Any]] = []
    index = 0
    while index < len(text):
        if not text[index].isalpha():
            index += 1
            continue
        start = index
        index += 1
        while index < len(text) and native._is_word_letter(text[index]):
            index += 1
        end = index
        if not any(start < right and end > left for left, right in match_spans):
            continue
        if (start > 0 and (text[start - 1].isdigit() or text[start - 1] == "_")) or (
            end < len(text) and (text[end].isdigit() or text[end] == "_")
        ):
            continue
        if any(start < right and end > left for left, right in protected):
            continue
        source = text[start:end]
        events: list[dict[str, Any]] = []
        prior = normalizer.diagnostic_callback
        normalizer.diagnostic_callback = events.append
        try:
            suggestion, distance = normalizer._normalize_automatic(source)
        finally:
            normalizer.diagnostic_callback = prior
        event = events[-1] if events else {}
        changed = bool(event.get("eligible")) and suggestion != source
        replacement = native._apply_case(source, suggestion) if changed else source
        confidence = {
            "best_dld": event.get("best_dld"),
            "margin": event.get("dld_margin"),
            "candidate_count": event.get("candidate_count"),
            "best_rule_weight": (
                (event.get("ranked_candidates") or [{}])[0].get("rule_weight")
                if event.get("ranked_candidates") else None
            ),
        } if event.get("best_dld") is not None else None
        found.append({
            "kind": "AUTO_NGRAM",
            "start": start,
            "end": end,
            "source": source,
            "replacement": replacement,
            "confidence": confidence,
            "decision_reason": event.get("decision_reason"),
            "eligible_if_unmasked": changed,
            "suppression_reason": "curated_no_op_mask" if any(
                item["no_op"] and start < item["end"] and end > item["start"] for item in matches
            ) else "curated_span_mask",
        })
    return found


def _candidate_ops_from_trace(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    eligible = []
    for item in candidates:
        if item.get("kind") not in {"CURATED", "AUTO_NGRAM"}:
            continue
        if item.get("eligible") and not item.get("no_op") and item.get("status") in {
            "SELECTED", "OPERATION_BUDGET_SUPPRESSED", "ELIGIBLE"
        }:
            eligible.append(_candidate_view(item))
    return eligible


def _suppressed_sets(current_ops: list[dict[str, Any]], current_selected: list[dict[str, Any]],
                     current_masked: list[dict[str, Any]], proposed_candidates: list[dict[str, Any]]) -> dict[str, Any]:
    selected_sig = {_signature(op) for op in current_selected}
    current_budget = [op for op in current_ops if _signature(op) not in selected_sig]
    proposed_budget = [
        _candidate_view(item) for item in proposed_candidates
        if item.get("status") == "OPERATION_BUDGET_SUPPRESSED"
    ]
    current_overlap = [item for item in current_masked if item.get("eligible_if_unmasked")]
    proposed_overlap = [
        _candidate_view(item) for item in proposed_candidates
        if item.get("status") == "OVERLAP_SUPPRESSED" and item.get("suppression_reason") == "overlaps_curated_match"
    ]
    return {
        "current_budget_suppressed": current_budget,
        "proposed_budget_suppressed": proposed_budget,
        "budget_suppression_agrees": sorted(_signature(x) for x in current_budget) == sorted(_signature(x) for x in proposed_budget),
        "current_curated_masked_eligible_auto": current_overlap,
        "proposed_curated_masked_auto": proposed_overlap,
        "eligible_overlap_suppression_agrees": sorted(_signature(x) for x in current_overlap) == sorted(_signature(x) for x in proposed_overlap),
    }


def _classify_diff(current_selected: dict[str, Any] | None, proposed_selected: dict[str, Any] | None,
                   output_agrees: bool, budget_agrees: bool, overlap_agrees: bool,
                   eligible_agrees: bool, confidence_agrees: bool) -> list[str]:
    classes: list[str] = []
    if output_agrees and _signature(current_selected) == _signature(proposed_selected):
        if not confidence_agrees:
            classes.append("CONFIDENCE_SEMANTICS")
        if not eligible_agrees:
            classes.append("ELIGIBLE_CANDIDATE_SET")
        if not budget_agrees:
            classes.append("OPERATION_BUDGET")
        if not overlap_agrees:
            classes.append("CURATED_OVERLAP_SUPPRESSION")
        if not classes and current_selected != proposed_selected:
            classes.append("REPRESENTATION_ONLY")
        elif not classes:
            classes.append("NO_DIFFERENCE")
        return classes
    if (current_selected is None) != (proposed_selected is None):
        classes.append("OPERATION_BUDGET" if budget_agrees is False else "BUG_IN_PROPOSED_PATH")
    elif current_selected and proposed_selected:
        if current_selected["start"] != proposed_selected["start"] or current_selected["end"] != proposed_selected["end"]:
            classes.append("SPAN_MATCHING")
        elif current_selected["replacement"] != proposed_selected["replacement"]:
            classes.append("COLLISION_ORDER")
        elif current_selected["kind"] != proposed_selected["kind"]:
            classes.append("COLLISION_ORDER")
        elif not confidence_agrees:
            classes.append("CONFIDENCE_SEMANTICS")
        else:
            classes.append("TIE_BREAK_DIFFERENCE")
    if not budget_agrees:
        classes.append("OPERATION_BUDGET")
    if not overlap_agrees:
        classes.append("CURATED_OVERLAP_SUPPRESSION")
    if not eligible_agrees and not classes:
        classes.append("TOKENIZATION")
    if not output_agrees and not classes:
        classes.append("BUG_IN_PROPOSED_PATH")
    return sorted(set(classes))


def _timed_method(instance: Any, name: str, totals: dict[str, float], label: str) -> None:
    original = getattr(instance, name)

    def wrapped(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            totals[label] += time.perf_counter() - started

    setattr(instance, name, wrapped)


def _run_primary(rows: list[dict[str, Any]], current: Any, proposed: Any, generator: Any, *, progress: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], list[str]]:
    performance: dict[str, Any] = {
        "current_candidate_generation_seconds": 0.0,
        "current_candidate_d_confidence_replay_seconds": 0.0,
        "proposed_candidate_generation_seconds": 0.0,
        "proposed_overlap_resolution_seconds": 0.0,
        "proposed_selection_seconds": 0.0,
    }
    _timed_method(current, "normalize_text", performance, "current_candidate_generation_seconds")
    original_auto_confidence = generator._automatic_confidence

    def timed_auto_confidence(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original_auto_confidence(*args, **kwargs)
        finally:
            performance["current_candidate_d_confidence_replay_seconds"] += time.perf_counter() - started

    generator._automatic_confidence = timed_auto_confidence
    _timed_method(proposed, "generate_candidates", performance, "proposed_candidate_generation_seconds")
    _timed_method(proposed, "resolve_overlaps", performance, "proposed_overlap_resolution_seconds")
    _timed_method(proposed, "select_candidate", performance, "proposed_selection_seconds")

    output_rows: list[dict[str, Any]] = []
    current_total_s = 0.0
    proposed_total_s = 0.0
    agreement = Counter()
    group_metrics: dict[str, Counter] = {"synthetic": Counter(), "manual": Counter(), "pooled": Counter()}
    deterministic_trace_digests: list[str] = []

    tracemalloc.start()
    loop_started = time.perf_counter()
    for idx, row in enumerate(rows, 1):
        text = str(row["non_normalized_input"])

        start = time.perf_counter()
        current_text, current_selected_raw, current_ops_raw = generator.select_runtime_operations(text, current, "total")
        current_total_s += time.perf_counter() - start
        current_ops = [_operation_view(item) for item in current_ops_raw]
        current_selected_unenriched = [_operation_view(item) for item in current_selected_raw]
        current_selected = [_attach_current_provenance(item, current) for item in current_selected_unenriched]
        current_selected_view = current_selected[0] if current_selected else None

        current_curated = _curated_matches(text, current)
        current_masked = _counterfactual_masked_auto(text, current, current_curated)
        if len(current_selected) > 1:
            raise AssertionError("current Candidate D violated its one-operation-per-input-text budget")

        start = time.perf_counter()
        proposed_result = proposed.normalize(text)
        proposed_total_s += time.perf_counter() - start
        proposed_text, proposed_trace, proposed_candidates = _norm_result(proposed_result)
        proposed_selected = _candidate_view(proposed_trace["selected_operation"]) if proposed_trace.get("selected_operation") else None
        if int(proposed_trace["operation_count"]) > 1:
            raise AssertionError("UnifiedNormalizer violated its one-operation-per-input-text budget")

        expected_ops = _expected_trace_view(row.get("candidate_d_operation_trace_json"))
        expected_selected = expected_ops[0] if expected_ops else None
        if current_text != row["system_normalized_input"]:
            agreement["current_vs_frozen_output_mismatch_rows"] += 1
        if current_selected_unenriched != expected_ops:
            agreement["current_vs_frozen_operation_mismatch_rows"] += 1
        if len(current_ops) != int(row["candidate_d_eligible_operation_count"] or 0):
            agreement["current_vs_frozen_eligible_count_mismatch_rows"] += 1

        output_agrees = current_text == proposed_text
        selected_agrees = _signature(current_selected_view) == _signature(proposed_selected)
        selected_confidence_agrees = _signature(current_selected_view, with_confidence=True) == _signature(proposed_selected, with_confidence=True)
        eligible_ops_proposed = _candidate_ops_from_trace(proposed_candidates)
        eligible_agrees = sorted(_signature(item, with_confidence=True) for item in current_ops) == sorted(
            _signature(item, with_confidence=True) for item in eligible_ops_proposed
        )
        suppression = _suppressed_sets(current_ops, current_selected, current_masked, proposed_candidates)
        budget_agrees = suppression["budget_suppression_agrees"]
        overlap_agrees = suppression["eligible_overlap_suppression_agrees"]
        proposed_curated = [item for item in proposed_candidates if item.get("kind") == "CURATED"]
        curated_core_current = [
            (item["start"], item["end"], item["source"], item["replacement"], item["no_op"])
            for item in current_curated
        ]
        curated_core_proposed = [
            (item["start"], item["end"], item["source"], item["replacement"], bool(item.get("no_op")))
            for item in proposed_curated
        ]
        curated_matches_agree = sorted(curated_core_current) == sorted(curated_core_proposed)
        if not curated_matches_agree:
            agreement["curated_match_set_mismatch_rows"] += 1

        operation_zero_agrees = (current_selected_view is None) == (proposed_selected is None)
        if operation_zero_agrees:
            agreement["zero_one_operation_count_agreement_rows"] += 1
        if current_selected_view is None and proposed_selected is None:
            agreement["zero_operation_agreement_rows"] += 1
        elif current_selected_view is not None and proposed_selected is not None and selected_agrees:
            agreement["selected_operation_agreement_rows"] += 1
        else:
            agreement["selected_operation_difference_rows"] += 1
        if output_agrees:
            agreement["exact_output_agreement_rows"] += 1
        else:
            agreement["exact_output_difference_rows"] += 1
        if budget_agrees and overlap_agrees and eligible_agrees:
            agreement["candidate_and_suppression_agreement_rows"] += 1
        if not budget_agrees:
            agreement["budget_suppression_difference_rows"] += 1
        if not overlap_agrees:
            agreement["curated_overlap_suppression_difference_rows"] += 1
        if not eligible_agrees:
            agreement["eligible_candidate_set_difference_rows"] += 1

        span_diff = bool(current_selected_view and proposed_selected) and (
            current_selected_view["start"], current_selected_view["end"]
        ) != (proposed_selected["start"], proposed_selected["end"])
        replacement_diff = bool(current_selected_view and proposed_selected) and (
            current_selected_view["replacement"] != proposed_selected["replacement"]
        )
        source_diff = bool(current_selected_view and proposed_selected) and (
            current_selected_view["kind"] != proposed_selected["kind"] or
            current_selected_view["source"] != proposed_selected["source"]
        )
        confidence_diff = bool(current_selected_view and proposed_selected) and not selected_confidence_agrees
        if span_diff:
            agreement["differing_selected_span_rows"] += 1
        if replacement_diff:
            agreement["differing_selected_replacement_rows"] += 1
        if source_diff:
            agreement["differing_selected_source_rows"] += 1
        if confidence_diff:
            agreement["differing_selected_confidence_or_ranking_rows"] += 1
        if len(current_ops) > 1:
            agreement["current_rows_with_budget_suppression"] += 1
        if len(suppression["proposed_budget_suppressed"]):
            agreement["proposed_rows_with_budget_suppression"] += 1
        if any(item["no_op"] for item in current_curated):
            agreement["rows_with_curated_identity_blocker"] += 1
        if any(item["eligible_if_unmasked"] for item in current_masked):
            agreement["rows_where_identity_or_curated_match_masks_auto_edit"] += 1
        if any(item.get("status") == "IDENTITY_BLOCKER" for item in proposed_candidates):
            agreement["proposed_rows_with_identity_blocker"] += 1

        classification = _classify_diff(
            current_selected_view,
            proposed_selected,
            output_agrees,
            budget_agrees,
            overlap_agrees,
            eligible_agrees,
            selected_confidence_agrees,
        )
        has_selected_operation = current_selected_view is not None or proposed_selected is not None
        selected_provenance_agrees = _provenance_signature(current_selected_view) == _provenance_signature(proposed_selected)
        if has_selected_operation:
            agreement["selected_provenance_comparison_rows"] += 1
            if selected_provenance_agrees:
                agreement["selected_provenance_agreement_rows"] += 1
            else:
                agreement["selected_provenance_difference_rows"] += 1

        current_ranked = [_operation_view(item) for item in sorted(current_ops_raw, key=generator.total_confidence_key)]
        proposed_ranked = sorted(eligible_ops_proposed, key=_proposed_rank_key)
        ranking_agrees = [_signature(item, with_confidence=True) for item in current_ranked] == [
            _signature(item, with_confidence=True) for item in proposed_ranked
        ]
        has_eligible_candidates = bool(current_ops or eligible_ops_proposed)
        if has_eligible_candidates:
            agreement["eligible_candidate_ranking_comparison_rows"] += 1
            if ranking_agrees:
                agreement["eligible_candidate_ranking_agreement_rows"] += 1
            else:
                agreement["differing_eligible_candidate_ranking_rows"] += 1

        cohort = "synthetic" if row["source_type"] == "synthetic" else "manual"
        for group in (cohort, "pooled"):
            gm = group_metrics[group]
            gm["N"] += 1
            gm["exact_output_agreement_rows"] += int(output_agrees)
            gm["selected_operation_comparison_rows"] += int(has_selected_operation)
            gm["selected_operation_agreement_rows"] += int(has_selected_operation and selected_agrees)
            gm["operation_decision_agreement_rows"] += int(selected_agrees)
            gm["operation_count_agreement_rows"] += int(operation_zero_agrees)
            gm["current_zero_operation_rows"] += int(current_selected_view is None)
            gm["proposed_zero_operation_rows"] += int(proposed_selected is None)
            gm["eligible_candidate_set_agreement_rows"] += int(eligible_agrees)
            gm["budget_suppression_agreement_rows"] += int(budget_agrees)
            gm["overlap_suppression_agreement_rows"] += int(overlap_agrees)
            gm["selected_provenance_comparison_rows"] += int(has_selected_operation)
            gm["selected_provenance_agreement_rows"] += int(has_selected_operation and selected_provenance_agrees)
            gm["eligible_candidate_ranking_comparison_rows"] += int(has_eligible_candidates)
            gm["eligible_candidate_ranking_agreement_rows"] += int(has_eligible_candidates and ranking_agrees)

        proposed_trace_string = stable_json(proposed_trace)
        deterministic_trace_digests.append(hashlib.sha256(proposed_trace_string.encode("utf-8")).hexdigest())
        output_rows.append({
            "sample_id": str(row["sample_id"]),
            "cohort": cohort,
            "source_type": row["source_type"],
            "raw_input": text,
            "frozen_candidate_d_output": row["system_normalized_input"],
            "current_candidate_d_output": current_text,
            "proposed_unified_output": proposed_text,
            "current_matches_frozen_output": current_text == row["system_normalized_input"],
            "proposed_matches_frozen_output": proposed_text == row["system_normalized_input"],
            "current_vs_proposed_output_agrees": output_agrees,
            "current_vs_frozen_selected_operation_agrees": current_selected_unenriched == expected_ops,
            "current_vs_proposed_selected_operation_agrees": selected_agrees,
            "zero_one_operation_count_agrees": operation_zero_agrees,
            "current_eligible_operation_count": len(current_ops),
            "frozen_eligible_operation_count": int(row["candidate_d_eligible_operation_count"] or 0),
            "current_operation_budget_outcome": (
                "NO_ELIGIBLE_OPERATION" if not current_ops else
                "ONE_SELECTED_OTHERS_SUPPRESSED" if len(current_ops) > 1 else "ONE_SELECTED_NO_BUDGET_SUPPRESSION"
            ),
            "proposed_operation_budget_outcome": proposed_trace["operation_budget_outcome"],
            "current_selected_operation_json": stable_json(current_selected_view) if current_selected_view else None,
            "current_selected_provenance_json": stable_json({key: current_selected_view.get(key) for key in ("provenance", "rule_category", "rule_id", "source_ids")}) if current_selected_view else None,
            "frozen_selected_operation_json": stable_json(expected_selected) if expected_selected else None,
            "proposed_selected_operation_json": stable_json(proposed_selected) if proposed_selected else None,
            "proposed_selected_provenance_json": stable_json({key: proposed_selected.get(key) for key in ("provenance", "rule_category", "rule_id", "source_ids")}) if proposed_selected else None,
            "selected_provenance_agrees": selected_provenance_agrees,
            "current_eligible_candidates_json": stable_json([_attach_current_provenance(item, current) for item in current_ops]),
            "proposed_candidates_json": stable_json(proposed_candidates),
            "current_candidate_ranking_json": stable_json(current_ranked),
            "proposed_candidate_ranking_json": stable_json(proposed_ranked),
            "eligible_candidate_ranking_agrees": ranking_agrees,
            "current_curated_matches_and_blockers_json": stable_json(current_curated),
            "proposed_curated_matches_json": stable_json(proposed_curated),
            "current_masked_automatic_counterfactuals_json": stable_json(current_masked),
            "current_budget_suppressed_alternatives_json": stable_json(suppression["current_budget_suppressed"]),
            "proposed_suppressed_alternatives_json": stable_json(proposed_trace["suppressed_alternatives"]),
            "proposed_budget_suppressed_alternatives_json": stable_json(suppression["proposed_budget_suppressed"]),
            "proposed_overlap_suppressed_alternatives_json": stable_json(suppression["proposed_curated_masked_auto"]),
            "eligible_candidate_set_agrees": eligible_agrees,
            "budget_suppression_agrees": budget_agrees,
            "eligible_overlap_suppression_agrees": overlap_agrees,
            "curated_match_set_agrees": curated_matches_agree,
            "differing_selected_span": span_diff,
            "differing_selected_replacement": replacement_diff,
            "differing_selected_source": source_diff,
            "differing_selected_confidence_or_ranking": confidence_diff,
            "difference_classifications_json": stable_json(classification),
            "proposed_trace_sha256": deterministic_trace_digests[-1],
            "proposed_full_trace_json": proposed_trace_string,
        })
        if progress and idx % 1000 == 0:
            print(f"Replayed {idx}/{len(rows)} rows", flush=True)
    loop_elapsed = time.perf_counter() - loop_started
    _current, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    generator._automatic_confidence = original_auto_confidence

    denominator = max(1, len(rows))
    performance.update({
        "current_candidate_d_total_seconds": current_total_s,
        "proposed_unified_total_seconds": proposed_total_s,
        "current_candidate_d_rows_per_second": len(rows) / max(current_total_s, 1e-12),
        "proposed_unified_rows_per_second": len(rows) / max(proposed_total_s, 1e-12),
        "current_loop_wall_seconds_including_trace_comparison": loop_elapsed,
        "combined_python_tracemalloc_peak_bytes_including_rows_and_traces": peak_memory,
        "candidate_generation_seconds_per_row": {
            "current_normalizer_text_generation": performance["current_candidate_generation_seconds"] / denominator,
            "current_candidate_d_confidence_replay": performance["current_candidate_d_confidence_replay_seconds"] / denominator,
            "proposed_source_candidate_generation": performance["proposed_candidate_generation_seconds"] / denominator,
            "proposed_overlap_resolution": performance["proposed_overlap_resolution_seconds"] / denominator,
            "proposed_shared_selection": performance["proposed_selection_seconds"] / denominator,
        },
    })

    metrics = dict(agreement)
    metrics["rows"] = len(rows)
    for name, group in group_metrics.items():
        n = group["N"]
        selected_n = group["selected_operation_comparison_rows"]
        provenance_n = group["selected_provenance_comparison_rows"]
        ranking_n = group["eligible_candidate_ranking_comparison_rows"]
        group["exact_normalized_output_agreement_rate"] = group["exact_output_agreement_rows"] / n if n else None
        group["exact_selected_operation_agreement_rate"] = group["selected_operation_agreement_rows"] / selected_n if selected_n else None
        group["selected_operation_comparison_rows"] = selected_n
        group["operation_decision_agreement_rate_including_zero_operation_rows"] = group["operation_decision_agreement_rows"] / n if n else None
        group["zero_vs_one_operation_count_agreement_rate"] = group["operation_count_agreement_rows"] / n if n else None
        group["eligible_candidate_set_agreement_rate"] = group["eligible_candidate_set_agreement_rows"] / n if n else None
        group["budget_suppression_agreement_rate"] = group["budget_suppression_agreement_rows"] / n if n else None
        group["overlap_suppression_agreement_rate"] = group["overlap_suppression_agreement_rows"] / n if n else None
        group["selected_provenance_agreement_rate"] = group["selected_provenance_agreement_rows"] / provenance_n if provenance_n else None
        group["selected_provenance_comparison_rows"] = provenance_n
        group["eligible_candidate_ranking_agreement_rate"] = group["eligible_candidate_ranking_agreement_rows"] / ranking_n if ranking_n else None
        group["eligible_candidate_ranking_comparison_rows"] = ranking_n
        group_metrics[name] = dict(group)
    if metrics.get("current_vs_frozen_output_mismatch_rows", 0) != 0:
        raise ValueError("current Candidate D replay no longer matches the frozen D output")
    if metrics.get("current_vs_frozen_operation_mismatch_rows", 0) != 0:
        raise ValueError("current Candidate D replay no longer matches frozen selected operations")
    return output_rows, metrics, {"by_cohort": group_metrics}, performance


def _determinism_replay(rows: list[dict[str, Any]], proposed: Any, expected_digests: list[str]) -> dict[str, Any]:
    started = time.perf_counter()
    mismatches = 0
    mismatch_ids: list[str] = []
    actual_digests = []
    for idx, row in enumerate(rows):
        trace = proposed.normalize(str(row["non_normalized_input"])).to_dict()
        digest = hashlib.sha256(stable_json(trace).encode("utf-8")).hexdigest()
        actual_digests.append(digest)
        if digest != expected_digests[idx]:
            mismatches += 1
            if len(mismatch_ids) < 20:
                mismatch_ids.append(str(row["sample_id"]))
    elapsed = time.perf_counter() - started
    return {
        "replayed_rows": len(rows),
        "trace_hash_mismatch_rows": mismatches,
        "mismatch_sample_ids_first_20": mismatch_ids,
        "deterministic_trace_sha256": hashlib.sha256("\n".join(actual_digests).encode("utf-8")).hexdigest(),
        "elapsed_seconds": elapsed,
        "rows_per_second": len(rows) / max(elapsed, 1e-12),
    }


def run(*, limit: int | None = None, dry_run: bool = False) -> None:
    harness_source_sha256 = sha256(Path(__file__).resolve())
    if not dry_run:
        existing = [path for path in (ROWS_OUT, SUMMARY_OUT, BENCHMARK_OUT) if path.exists()]
        if existing:
            raise FileExistsError(f"refusing to overwrite prior harness outputs: {existing}")
    resource_audit = _verify_frozen_resources()
    rows, row_audit = _load_rows()
    generator = _load_original_generator()
    if limit is not None:
        rows_to_run = rows[:limit]
    else:
        rows_to_run = rows
    current, proposed_native, proposed, load_times = _setup_engines(generator)
    print(json.dumps({
        "status": "REPLAY_STARTING",
        "rows": len(rows_to_run),
        "cohorts": row_audit["source_counts"],
        "current_resource_counts": {"automatic_rule_sources": len(current.rules), "curated_rule_sources": len(current.curated_mappings)},
        "proposed_resource_counts": {"automatic_rule_sources": len(proposed_native.rules), "curated_rule_sources": len(proposed_native.curated_mappings)},
        "load_times": load_times,
    }, indent=2), flush=True)

    output_rows, metrics, cohort_metrics, performance = _run_primary(rows_to_run, current, proposed, generator, progress=not dry_run)
    phase_keys = (
        "current_candidate_generation_seconds",
        "current_candidate_d_confidence_replay_seconds",
        "proposed_candidate_generation_seconds",
        "proposed_overlap_resolution_seconds",
        "proposed_selection_seconds",
    )
    primary_phase_times = {key: performance[key] for key in phase_keys}
    deterministic = _determinism_replay(rows_to_run, proposed, [row["proposed_trace_sha256"] for row in output_rows])
    # The benchmark phase totals describe the primary comparison pass only;
    # the independent determinism replay has its own elapsed-time record.
    performance.update(primary_phase_times)
    group_metrics = cohort_metrics["by_cohort"]
    by_name = {
        "synthetic": group_metrics["synthetic"],
        "manual": group_metrics["manual"],
        "pooled": group_metrics["pooled"],
    }
    p_hash = sha256(INVESTIGATION / "unified_normalizer.py")
    summary = {
        "status": "EQUIVALENCE_REPLAY_COMPLETE" if not dry_run else "DRY_RUN_COMPLETE",
        "normalization_only": True,
        "gec_model_invoked": False,
        "gec_gold_or_tag_columns_loaded": False,
        "manual_input_audit_columns_loaded": ["sample_id", "non_normalized_input"],
        "sealed_test_v2_accessed": False,
        "production_defaults_changed": False,
        "candidate_d_code_or_configuration_changed": False,
        "thresholds_or_mappings_tuned": False,
        "input_rows": len(rows_to_run),
        "input_cohorts": row_audit["source_counts"],
        "frozen_artifacts": {
            "verified_hashes": resource_audit["actual_hashes"],
            "synthetic_source_hash": EXPECTED["synthetic_source_dataset"],
            "adapted_manual_input_hash": EXPECTED["adapted_manual_dataset"],
            "candidate_d_normalization_manifest_status": resource_audit["manifest"]["status"],
            "candidate_d_source_rows_independently_verified": row_audit["candidate_d_synthetic_rows_verified"],
            "manual_source_rows_independently_verified": row_audit["adapted_manual_input_rows_verified"],
        },
        "configuration": {
            "candidate_name": "candidate_D_maximal_curated_one_total_per_sentence",
            "mapping_set": "maximal frozen mapping set",
            "max_edit_distance": 2,
            "minimum_token_length_for_dld2": 5,
            "confidence_min_dld_margin": 3,
            "operation_budget": 1,
            "operation_budget_unit": "one operation per full input text/row; no sentence segmentation",
        },
        "current_replay_control": {
            "current_vs_frozen_output_mismatch_rows": metrics.get("current_vs_frozen_output_mismatch_rows", 0),
            "current_vs_frozen_selected_operation_mismatch_rows": metrics.get("current_vs_frozen_operation_mismatch_rows", 0),
            "current_vs_frozen_eligible_count_mismatch_rows": metrics.get("current_vs_frozen_eligible_count_mismatch_rows", 0),
        },
        "metrics": metrics,
        "by_cohort": by_name,
        "determinism_replay": deterministic,
        "performance": {**load_times, **performance},
        "poc_module_sha256": p_hash,
        "harness_source_sha256_at_launch": harness_source_sha256,
        "harness_source_path": str(Path(__file__).resolve()),
        "row_level_parquet_path": str(ROWS_OUT if not dry_run else "not_written_dry_run"),
        "command": "python reports/curated_ngram_investigation/behavior_equivalence_final/compare_candidate_d_unified_final.py",
    }

    if dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    pl.DataFrame(output_rows).write_parquet(ROWS_OUT, compression="zstd")
    summary["row_level_parquet_sha256"] = sha256(ROWS_OUT)
    summary["row_level_parquet_rows"] = len(output_rows)
    SUMMARY_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    benchmark = {
        "status": summary["status"],
        "input_rows": len(rows_to_run),
        "verified_frozen_inputs": resource_audit["actual_hashes"],
        "current_and_proposed_resource_load_seconds": load_times,
        "current_and_proposed_throughput_and_generation": performance,
        "python_memory_note": "tracemalloc includes comparison row/trace objects and excludes native allocator memory; no OS peak RSS claim",
        "poc_module_sha256": p_hash,
        "harness_source_sha256_at_launch": harness_source_sha256,
        "row_level_parquet_sha256": summary["row_level_parquet_sha256"],
        "determinism_replay": deterministic,
    }
    BENCHMARK_OUT.write_text(json.dumps(benchmark, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": summary["status"],
        "row_level_parquet": str(ROWS_OUT),
        "summary": str(SUMMARY_OUT),
        "benchmark": str(BENCHMARK_OUT),
        "exact_output_agreement_rate": by_name["pooled"]["exact_normalized_output_agreement_rate"],
        "selected_operation_agreement_rate": by_name["pooled"]["exact_selected_operation_agreement_rate"],
        "determinism_mismatches": deterministic["trace_hash_mismatch_rows"],
        "poc_module_sha256": p_hash,
    }, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="run only the first N rows (for a no-write smoke run)")
    parser.add_argument("--dry-run", action="store_true", help="do not write artifacts")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.limit is not None and not args.dry_run:
        parser.error("--limit requires --dry-run; full outputs require all frozen rows")
    run(limit=args.limit, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
