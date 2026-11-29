"""Independent production replay against the immutable Candidate D outputs.

This review runner deliberately does not import the historical Candidate D
generator or the isolated POC harness. It reads only raw text, IDs/source
labels, frozen normalized outputs, selected-operation traces, and frozen
eligible-operation counts. GEC references, tags, predictions, and TEST_v2 are
not loaded. Outputs are confined to this new production-integration folder.

Run from the FILLY repository root with the backend environment active:

    python reports/production_unified_integration/review_production_candidate_d_parity.py
"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def find_repo() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "backend/app/services/normalizer.py").is_file():
            return parent
    raise RuntimeError("could not locate FILLY repository root")


REPO = find_repo()
sys.path.insert(0, str(REPO / "backend"))

from app.services.unified_normalizer import build_candidate_d_normalizer  # noqa: E402


OUT_DIR = Path(__file__).resolve().parent
SYNTHETIC_INPUT = REPO / "reports/mock_defense_colab_eval_20261119/input/normalizer_outputs.parquet"
CANDIDATE_D_SOURCE = REPO / "reports/normalizer_tuning/one_shot_maximal_curated_sweep/candidate_normalizer_inputs.parquet"
MAPPING_SET = REPO / "reports/normalizer_tuning/one_shot_maximal_curated_sweep/maximal_mapping_set.json"
MAPPING_MANIFEST = MAPPING_SET.with_name("maximal_mapping_manifest.json")
POOLED_D = REPO / "reports/evaluation/combined_manual_extension/normalization_work/candidate_d_normalized_inputs.parquet"
POOLED_MANIFEST = POOLED_D.with_name("normalization_manifest.json")
MANUAL_INPUT = REPO / "reports/evaluation/combined_manual_extension/filly_manual_gec_positive_adapted.parquet"
RESOURCE_DIR = REPO / "backend/artifacts/normalizer"
NORMALIZER_MODULE = REPO / "backend/app/services/normalizer.py"
UNIFIED_MODULE = REPO / "backend/app/services/unified_normalizer.py"

EXPECTED_FILE_SHA256 = {
    "candidate_d_source": "26e84969817e16cb4bd71b95a9b21a8823ce2c0f66ad0f80b8f8e2ffbfb53bda",
    "synthetic_input": "29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f",
    "pooled_candidate_d": "f8ae8ee27f72c51ebf304bb436e039426b53afbe798296e04c74c4dc0aebb3f7",
    "manual_adapted_input": "48b4151500abba377dccd628675608f4d43cf4a351ed45c70aa18e8611448401",
    "mapping_set_file": "5db2bfce7e1afc1836b7a27be26bdc89b5da921522e5484ddbf3ccec3df9f014",
    "normalizer_rules": "90a255b552f86a5a12d5f1651213d85e903573d3b32147a9a987adabd3f26138",
    "normalizer_vocabulary": "31a2d2af1e0bff834778bffbdd297ad416ee6770056c1a992dc942b57f31b58c",
    "normalizer_curated_mappings": "e93b86277d628765b4a3afd55220cf9535bdbb5cca9a87b145b2593d54bd608f",
}
CANONICAL_MAPPING_SET_SHA256 = "90ca10d6420aa7d4dc0d155d70f6f25339b3c9691f4b9629765c84f3ba357bdb"

POOLED_COLUMNS = [
    "sample_id",
    "source_type",
    "non_normalized_input",
    "system_normalized_input",
    "candidate_d_operation_trace_json",
    "candidate_d_eligible_operation_count",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def operation_view(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    raw_kind = str(value.get("kind", "")).casefold()
    if raw_kind in {"curated", "curated_rule"}:
        kind = "CURATED"
    elif raw_kind in {"automatic", "ngram_dld", "auto_ngram"}:
        kind = "AUTO_NGRAM"
    else:
        kind = str(value.get("kind", ""))
    confidence = value.get("confidence")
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
        "start": int(value["start"]),
        "end": int(value["end"]),
        "source": str(value.get("source", value.get("word", ""))),
        "replacement": str(value.get("replacement", value.get("suggestion", ""))),
        "confidence": confidence,
    }


def selected_operations(raw_trace: str | None) -> list[dict[str, Any]]:
    decoded = json.loads(raw_trace or "[]")
    if not isinstance(decoded, list):
        raise ValueError("frozen Candidate D operation trace must be a JSON list")
    return [operation_view(item) for item in decoded]


def verify_frozen_files() -> dict[str, str]:
    paths = {
        "candidate_d_source": CANDIDATE_D_SOURCE,
        "synthetic_input": SYNTHETIC_INPUT,
        "pooled_candidate_d": POOLED_D,
        "manual_adapted_input": MANUAL_INPUT,
        "mapping_set_file": MAPPING_SET,
        "normalizer_rules": RESOURCE_DIR / "rules.json",
        "normalizer_vocabulary": RESOURCE_DIR / "vocabulary.txt",
        "normalizer_curated_mappings": RESOURCE_DIR / "curated_mappings.json",
    }
    actual = {name: sha256(path) for name, path in paths.items()}
    for name, expected in EXPECTED_FILE_SHA256.items():
        if actual[name] != expected:
            raise ValueError(f"frozen {name} SHA-256 mismatch: {actual[name]} != {expected}")
    manifest = json.loads(POOLED_MANIFEST.read_text(encoding="utf-8"))
    if (manifest.get("status") != "CANDIDATE_D_NORMALIZATION_COMPLETE"
            or manifest.get("normalizer_outputs_equal_frozen_candidate_d_artifact") is not True
            or manifest.get("output", {}).get("sha256") != actual["pooled_candidate_d"]
            or manifest.get("existing_rows") != 8199
            or manifest.get("manual_rows_normalized") != 900):
        raise ValueError("pooled normalization manifest does not certify the frozen 8,199 + 900 baseline")
    mapping_payload = json.loads(MAPPING_SET.read_text(encoding="utf-8"))
    canonical_mapping_hash = hashlib.sha256(stable_json(mapping_payload).encode("utf-8")).hexdigest()
    mapping_manifest = json.loads(MAPPING_MANIFEST.read_text(encoding="utf-8"))
    if (canonical_mapping_hash != CANONICAL_MAPPING_SET_SHA256
            or mapping_manifest.get("mapping_set_sha256") != canonical_mapping_hash
            or mapping_manifest.get("frozen_before_stage3") is not True
            or mapping_manifest.get("mapping_set_mutable_after_freeze") is not False):
        raise ValueError("maximal Candidate D mapping payload or frozen manifest identity mismatch")
    return actual


def load_frozen_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # These explicit projections exclude all target, reference, tag, score,
    # prediction, and TEST_v2 fields from the review process.
    rows = pq.read_table(POOLED_D, columns=POOLED_COLUMNS).to_pylist()
    if len(rows) != 9099 or len({str(row["sample_id"]) for row in rows}) != 9099:
        raise ValueError("expected 9,099 uniquely identified frozen rows")
    cohort_counts = Counter(str(row["source_type"]) for row in rows)
    if cohort_counts != Counter({"synthetic": 8199, "manual_excel": 900}):
        raise ValueError(f"unexpected frozen row cohorts: {dict(cohort_counts)}")

    synthetic = pq.read_table(
        SYNTHETIC_INPUT, columns=["sample_id", "non_normalized_input"]
    ).to_pylist()
    synthetic_by_id = {str(row["sample_id"]): row["non_normalized_input"] for row in synthetic}
    manual = pq.read_table(
        MANUAL_INPUT, columns=["sample_id", "non_normalized_input"]
    ).to_pylist()
    manual_by_id = {str(row["sample_id"]): row["non_normalized_input"] for row in manual}
    pooled_by_id = {str(row["sample_id"]): row for row in rows}
    if len(synthetic_by_id) != 8199 or len(manual_by_id) != 900:
        raise ValueError("frozen raw-source cohorts do not have the required unique counts")
    for sample_id, text in synthetic_by_id.items():
        row = pooled_by_id.get(sample_id)
        if row is None or row["source_type"] != "synthetic" or row["non_normalized_input"] != text:
            raise ValueError(f"frozen synthetic raw input mismatch for {sample_id}")
    for sample_id, text in manual_by_id.items():
        row = pooled_by_id.get(sample_id)
        if row is None or row["source_type"] != "manual_excel" or row["non_normalized_input"] != text:
            raise ValueError(f"frozen manual raw input mismatch for {sample_id}")

    # Cross-check every synthetic normalized output and operation trace against
    # the original Candidate D candidate artifact; this artifact is never
    # regenerated by the production implementation under review.
    candidate_columns = [
        "candidate_name", "sample_id", "non_normalized_input",
        "candidate_normalizer_output", "candidate_operation_trace_json",
    ]
    candidate_rows = pq.read_table(CANDIDATE_D_SOURCE, columns=candidate_columns).to_pylist()
    candidate_rows = [
        row for row in candidate_rows
        if row["candidate_name"] == "candidate_D_maximal_curated_one_total_per_sentence"
    ]
    candidate_by_id = {str(row["sample_id"]): row for row in candidate_rows}
    if len(candidate_by_id) != 8199 or set(candidate_by_id) != set(synthetic_by_id):
        raise ValueError("frozen Candidate D source artifact does not align to synthetic IDs")
    for sample_id, frozen in candidate_by_id.items():
        pooled = pooled_by_id[sample_id]
        if (frozen["non_normalized_input"] != pooled["non_normalized_input"]
                or frozen["candidate_normalizer_output"] != pooled["system_normalized_input"]
                or json.loads(frozen["candidate_operation_trace_json"] or "[]")
                != json.loads(pooled["candidate_d_operation_trace_json"] or "[]")):
            raise ValueError(f"synthetic Candidate D frozen output/trace mismatch for {sample_id}")

    return rows, {
        "source_rows": len(rows),
        "cohort_counts": dict(cohort_counts),
        "synthetic_source_rows_verified": len(synthetic_by_id),
        "manual_source_rows_verified": len(manual_by_id),
        "synthetic_candidate_artifact_rows_verified": len(candidate_by_id),
        "columns_read_from_pooled_artifact": POOLED_COLUMNS,
        "gec_or_test_columns_loaded": False,
    }


def current_trace(result: Any) -> dict[str, Any]:
    if hasattr(result, "to_dict"):
        return result.to_dict()
    raise TypeError("production normalize_with_trace() result must expose to_dict()")


def selected_from_trace(trace: dict[str, Any]) -> dict[str, Any] | None:
    selected = trace.get("selected_operation")
    return operation_view(selected) if isinstance(selected, dict) else None


def provenance_is_valid(trace: dict[str, Any], normalizer: Any) -> bool:
    selected = trace.get("selected_operation")
    if selected is None:
        return True
    if not isinstance(selected, dict):
        return False
    kind = str(selected.get("kind", "")).upper()
    provenance = selected.get("provenance")
    source_ids = selected.get("source_ids") or []
    if kind == "CURATED":
        source_key = " ".join(str(selected.get("source", "")).strip().split()).casefold()
        mapping = normalizer.normalizer.curated_mappings.get(source_key)
        if not isinstance(mapping, dict):
            return False
        category_value = mapping.get("category")
        category = str(category_value).casefold() if category_value else ""
        if category.endswith("_curated"):
            category = category[:-8]
        expected_provenance = f"CURATED_{category.upper().replace(' ', '_')}" if category else "CURATED_UNCLASSIFIED"
        rule_value = mapping.get("source_id")
        expected_rule_id = str(rule_value) if rule_value is not None else None
        raw_source_ids = mapping.get("source_ids", [expected_rule_id])
        expected_source_ids = [str(value) for value in raw_source_ids if value is not None]
        return (
            provenance == expected_provenance
            and selected.get("rule_id") == expected_rule_id
            and source_ids == expected_source_ids
            and selected.get("rule_category") == (category or None)
            and selected.get("confidence") is None
        )
    if kind == "AUTO_NGRAM":
        confidence = selected.get("confidence")
        return (
            provenance == "AUTO_NGRAM"
            and selected.get("rule_id") is None
            and source_ids == []
            and isinstance(confidence, dict)
            and confidence.get("best_dld") is not None
            and confidence.get("candidate_count") is not None
        )
    return False


def eligible_count_from_trace(trace: dict[str, Any]) -> int:
    candidates = trace.get("candidates", [])
    return sum(
        bool(item.get("eligible"))
        and not bool(item.get("no_op"))
        and item.get("status") in {"SELECTED", "OPERATION_BUDGET_SUPPRESSED", "ELIGIBLE"}
        for item in candidates
    )


def hash_sources() -> dict[str, str]:
    paths = {"normalizer": NORMALIZER_MODULE, "unified_normalizer": UNIFIED_MODULE}
    return {key: sha256(value) for key, value in paths.items()}


def run_replay(rows: list[dict[str, Any]], normalizer: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    latency_seconds: list[float] = []
    counts: Counter[str] = Counter()
    cohort_metrics: dict[str, Counter[str]] = {
        "synthetic": Counter(),
        "manual_excel": Counter(),
        "pooled": Counter(),
    }
    trace_hash = hashlib.sha256()
    second_trace_hash = hashlib.sha256()
    primary_started = time.perf_counter()
    deterministic_mismatches = 0
    max_operations_observed = 0

    for index, row in enumerate(rows, start=1):
        text = str(row["non_normalized_input"])
        started = time.perf_counter()
        first = current_trace(normalizer.normalize_with_trace(text))
        latency_seconds.append(time.perf_counter() - started)
        second = current_trace(normalizer.normalize_with_trace(text))

        first_json = stable_json(first)
        second_json = stable_json(second)
        first_digest = hashlib.sha256(first_json.encode("utf-8")).hexdigest()
        second_digest = hashlib.sha256(second_json.encode("utf-8")).hexdigest()
        trace_hash.update(first_digest.encode("ascii"))
        second_trace_hash.update(second_digest.encode("ascii"))
        deterministic = first_digest == second_digest
        deterministic_mismatches += int(not deterministic)

        expected_ops = selected_operations(row.get("candidate_d_operation_trace_json"))
        if len(expected_ops) > 1:
            raise ValueError("frozen Candidate D baseline exceeds the one-operation-per-text budget")
        expected_selected = expected_ops[0] if expected_ops else None
        actual_selected = selected_from_trace(first)
        output = str(first["normalized_text"])
        expected_output = str(row["system_normalized_input"])
        frozen_eligible_count = int(row.get("candidate_d_eligible_operation_count") or 0)
        actual_eligible_count = eligible_count_from_trace(first)
        output_match = output == expected_output
        operation_match = actual_selected == expected_selected
        zero_one_match = (actual_selected is None) == (expected_selected is None)
        eligible_count_match = actual_eligible_count == frozen_eligible_count
        provenance_valid = provenance_is_valid(first, normalizer)
        operation_count = int(first.get("operation_count") or 0)
        max_operations_observed = max(max_operations_observed, operation_count)

        row_metrics = {
            "rows": 1,
            "output_matches": int(output_match),
            "selected_operation_matches": int(operation_match and expected_selected is not None),
            "zero_operation_matches": int(zero_one_match and expected_selected is None),
            "zero_one_operation_decisions_match": int(zero_one_match),
            "eligible_operation_count_matches": int(eligible_count_match),
            "selected_provenance_valid": int(provenance_valid),
            "rows_with_selected_provenance": int(actual_selected is not None),
            "rows_with_frozen_operation": int(expected_selected is not None),
            "rows_without_frozen_operation": int(expected_selected is None),
            "differing_rows": int(not (output_match and operation_match and eligible_count_match and provenance_valid)),
            "selected_operation_differences": int(not operation_match),
            "output_differences": int(not output_match),
            "eligible_count_differences": int(not eligible_count_match),
            "trace_determinism_mismatches": int(not deterministic),
        }
        source_type = str(row["source_type"])
        if source_type not in {"synthetic", "manual_excel"}:
            raise ValueError(f"unrecognized frozen source_type: {source_type}")
        for key, value in row_metrics.items():
            counts[key] += value
            cohort_metrics[source_type][key] += value
            cohort_metrics["pooled"][key] += value

        output_rows.append({
            "sample_id": str(row["sample_id"]),
            "source_type": str(row["source_type"]),
            "normalized_output_matches_frozen": output_match,
            "selected_operation_matches_frozen": operation_match,
            "zero_one_decision_matches_frozen": zero_one_match,
            "eligible_operation_count_matches_frozen": eligible_count_match,
            "production_selected_provenance_valid": provenance_valid,
            "frozen_eligible_operation_count": frozen_eligible_count,
            "production_eligible_operation_count": actual_eligible_count,
            "frozen_selected_operation": expected_selected,
            "production_selected_operation": actual_selected,
            "production_normalized_text": output,
            "deterministic_trace": deterministic,
            "production_trace_sha256": first_digest,
        })

        if index % 500 == 0:
            print(f"Reviewed {index}/{len(rows)} frozen rows", flush=True)

    elapsed = time.perf_counter() - primary_started
    latencies_ms = sorted(value * 1000 for value in latency_seconds)
    p95_index = max(0, min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)) - 1))
    return output_rows, {
        "counts": dict(counts),
        "by_cohort": {name: dict(values) for name, values in cohort_metrics.items()},
        "trace_determinism": {
            "rows_replayed_twice": len(rows),
            "mismatch_rows": deterministic_mismatches,
            "first_replay_combined_trace_sha256": trace_hash.hexdigest(),
            "second_replay_combined_trace_sha256": second_trace_hash.hexdigest(),
        },
        "performance": {
            "primary_replay_elapsed_seconds": elapsed,
            "primary_rows_per_second": len(rows) / elapsed if elapsed else None,
            "normalization_latency_ms_p50": statistics.median(latencies_ms) if latencies_ms else None,
            "normalization_latency_ms_p95": latencies_ms[p95_index] if latencies_ms else None,
            "normalization_latency_ms_max": max(latencies_ms) if latencies_ms else None,
            "note": "Each row is normalized twice for trace determinism; primary throughput measures only the first call.",
        },
        "maximum_operations_observed_per_input": max_operations_observed,
    }


def main() -> int:
    started = time.perf_counter()
    frozen_hashes = verify_frozen_files()
    rows, input_audit = load_frozen_rows()
    normalizer = build_candidate_d_normalizer()
    source_hashes_before = hash_sources()
    output_rows, result = run_replay(rows, normalizer)
    source_hashes_after = hash_sources()
    if source_hashes_before != source_hashes_after:
        raise RuntimeError("production normalizer source changed during reviewer replay")

    result_counts = result["counts"]
    cohort_expectations = {
        "synthetic": {"rows": 8199, "output_matches": 8199, "selected_operation_matches": 7032,
                      "zero_operation_matches": 1167},
        "manual_excel": {"rows": 900, "output_matches": 900, "selected_operation_matches": 460,
                          "zero_operation_matches": 440},
        "pooled": {"rows": 9099, "output_matches": 9099, "selected_operation_matches": 7492,
                   "zero_operation_matches": 1607},
    }
    by_cohort = result["by_cohort"]
    cohort_pass = all(
        all(by_cohort[cohort].get(key) == expected for key, expected in checks.items())
        and by_cohort[cohort].get("zero_one_operation_decisions_match") == by_cohort[cohort].get("rows")
        and by_cohort[cohort].get("eligible_operation_count_matches") == by_cohort[cohort].get("rows")
        and by_cohort[cohort].get("selected_provenance_valid") == by_cohort[cohort].get("rows")
        and by_cohort[cohort].get("differing_rows") == 0
        and by_cohort[cohort].get("trace_determinism_mismatches") == 0
        for cohort, checks in cohort_expectations.items()
    )
    verdict = (
        cohort_pass
        and result_counts.get("differing_rows") == 0
        and result["trace_determinism"]["mismatch_rows"] == 0
        and result["maximum_operations_observed_per_input"] <= 1
    )
    summary = {
        "status": "PRODUCTION_NORMALIZER_PARITY_VALID" if verdict else "PRODUCTION_NORMALIZER_PARITY_INVALID",
        "baseline": "original frozen Candidate D output and selected-operation artifacts; no baseline regenerated",
        "normalization_only": True,
        "gec_invoked": False,
        "sealed_TEST_v2_accessed": False,
        "frozen_hashes": frozen_hashes,
        "production_source_sha256": source_hashes_before,
        "input_audit": input_audit,
        **result,
        "total_elapsed_seconds_including_validation_and_determinism_replay": time.perf_counter() - started,
        "comparison_limits": [
            "The frozen pooled trace stores the selected operation and an eligible-operation count, not every historical candidate and suppression record.",
            "This run independently compares normalized output, selected operation/evidence, zero-versus-one decision, eligible-operation count, and deterministic production traces.",
            "The Candidate D artifacts define parity; parity does not establish normalization quality improvement.",
        ],
    }
    rows_path = OUT_DIR / "production_candidate_d_parity_rows.parquet"
    summary_path = OUT_DIR / "production_candidate_d_parity_summary.json"
    report_path = OUT_DIR / "PRODUCTION_NORMALIZER_PARITY_REVIEW.md"
    import pyarrow as pa

    pq.write_table(pa.Table.from_pylist(output_rows), rows_path, compression="zstd")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = f"""# Production normalizer parity review

Verdict: `{summary['status']}`

This independent replay compares the production Candidate D normalizer with the original frozen Candidate D normalized outputs and operation traces. It does not regenerate the baseline, invoke GEC, or load TEST_v2. It reads only raw input text, row IDs/source labels, normalized outputs, selected-operation traces, and frozen eligible-operation counts.

| Check | Result |
|---|---:|
| Synthetic output matches | {by_cohort['synthetic'].get('output_matches', 0)} / 8,199 |
| Manual output matches | {by_cohort['manual_excel'].get('output_matches', 0)} / 900 |
| Pooled output matches | {by_cohort['pooled'].get('output_matches', 0)} / 9,099 |
| Synthetic selected operations | {by_cohort['synthetic'].get('selected_operation_matches', 0)} / 7,032 |
| Manual selected operations | {by_cohort['manual_excel'].get('selected_operation_matches', 0)} / 460 |
| Pooled selected operations | {by_cohort['pooled'].get('selected_operation_matches', 0)} / 7,492 |
| Synthetic zero-operation decisions | {by_cohort['synthetic'].get('zero_operation_matches', 0)} / 1,167 |
| Manual zero-operation decisions | {by_cohort['manual_excel'].get('zero_operation_matches', 0)} / 440 |
| Pooled zero-operation decisions | {by_cohort['pooled'].get('zero_operation_matches', 0)} / 1,607 |
| Pooled eligible-operation counts match | {by_cohort['pooled'].get('eligible_operation_count_matches', 0)} / 9,099 |
| Selected-operation provenance/resource consistency | {by_cohort['pooled'].get('selected_provenance_valid', 0)} / 9,099 rows |
| Differing rows | {result_counts.get('differing_rows', 0)} |
| Deterministic trace mismatches | {result['trace_determinism']['mismatch_rows']} |
| Maximum operations observed per input | {result['maximum_operations_observed_per_input']} |

The cohort counts, frozen source hashes, production source hashes, and latency distribution are in `production_candidate_d_parity_summary.json`. Row-level outcomes are in `production_candidate_d_parity_rows.parquet`.

Scope limit: the frozen pooled trace records only the selected operation and total eligible-operation count, not every historical candidate or suppression record. This replay compares all frozen fields available and checks production trace determinism. It does not claim that parity improves normalization quality.
"""
    report_path.write_text(report, encoding="utf-8")
    print(json.dumps({
        "status": summary["status"],
        "counts": result_counts,
        "trace_determinism_mismatches": result["trace_determinism"]["mismatch_rows"],
        "output_rows": str(rows_path),
        "summary": str(summary_path),
        "report": str(report_path),
    }, ensure_ascii=False, indent=2))
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
