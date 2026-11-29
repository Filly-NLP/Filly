#!/usr/bin/env python3
"""Validate and summarize a completed FILLY v5 human-validation workbook.

The workbook is accepted only when its 1,000 displayed rows match the private
audit sidecar, in order, across Raw Sentence, Target Sentence, Error Type,
Noise Type, and Output. Only Reasonable? and Notes may be edited by validators.

Dependencies: openpyxl, pyarrow. This script reads the workbook and audit
sidecar and writes aggregate summaries; it never edits either input file. At
the command line, provide --expected-audit-sha256 from the sampling manifest
so the scorer rejects an unpinned or changed sidecar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq
from openpyxl import load_workbook

# Any Wilson intervals below are unweighted descriptive intervals. The
# stratified, coverage-repaired sample is not a simple random sample.


EXPECTED_N = 1000
SHEET_NAME = "FILLY System Validation"
INSTRUCTIONS_SHEET = "Instructions"
HEADERS = [
    "Raw Sentence",
    "Target Sentence",
    "Error Type",
    "Noise Type",
    "Output",
    "Reasonable?",
    "Notes",
]
FIXED_FIELDS = [
    ("Raw Sentence", "raw_sentence"),
    ("Target Sentence", "target_sentence"),
    ("Error Type", "error_type"),
    ("Noise Type", "noise_type"),
    ("Output", "output"),
]
REQUIRED_AUDIT_COLUMNS = {
    "validation_row_id",
    "sample_id",
    "raw_sentence",
    "target_sentence",
    "output",
    "noise_type",
    "error_type",
    "registered_tags_json",
    "source_stratum",
}
NOISE_ORDER = ["Slang", "Abbreviation", "Spelling Variation"]


class ValidationError(RuntimeError):
    """Raised when a workbook fails integrity or response-value checks."""


def _same_text(cell_value: Any, expected: Any) -> bool:
    """Compare exact cell content; don't silently normalize spaces or types."""
    if expected is None:
        return cell_value is None or cell_value == ""
    return isinstance(cell_value, str) and cell_value == expected


def _decode_tags(value: Any, row_id: str) -> list[str]:
    if value is None or value == "":
        return []
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Invalid registered_tags_json for {row_id}: {exc}") from exc
    if not isinstance(parsed, list):
        raise ValidationError(f"registered_tags_json must be an array for {row_id}")
    tags: list[str] = []
    for item in parsed:
        tag = item if isinstance(item, str) else item.get("tag") if isinstance(item, dict) else None
        if not isinstance(tag, str) or not tag:
            raise ValidationError(f"Malformed registered tag for {row_id}: {item!r}")
        if tag not in tags:
            tags.append(tag)
    return tags


def _wilson95(yes: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    z = 1.959963984540054
    p = yes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) / n) + (z * z / (4 * n * n))) / denom
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _group_summary(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    yes = sum(r["response"] == "Yes" for r in rows)
    no = sum(r["response"] == "No" for r in rows)
    validated = yes + no
    return {
        "support": len(rows),
        "validated": validated,
        "Yes": yes,
        "No": no,
        "missing": len(rows) - validated,
        "reasonable_rate": round(yes / validated, 6) if validated else None,
        "wilson_95_ci": _wilson95(yes, validated),
    }


def _bucket_summaries(
    rows: list[dict[str, Any]], values_for: Any, ordered_keys: Iterable[str] | None = None
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for key in values_for(row):
            buckets[key].append(row)
    keys = list(ordered_keys or [])
    keys.extend(sorted(k for k in buckets if k not in keys))
    return {key: _group_summary(buckets[key]) for key in keys}


def validate_and_score(
    workbook_path: Path, audit_path: Path, expected_audit_sha256: str | None = None
) -> dict[str, Any]:
    audit_sha256 = _sha256(audit_path)
    if expected_audit_sha256 and audit_sha256.lower() != expected_audit_sha256.lower():
        raise ValidationError(
            f"Audit SHA-256 does not match the pinned sampling manifest: "
            f"expected {expected_audit_sha256.lower()}, found {audit_sha256}"
        )
    table = pq.read_table(audit_path)
    missing_columns = REQUIRED_AUDIT_COLUMNS - set(table.column_names)
    if missing_columns:
        raise ValidationError(f"Audit sidecar lacks required columns: {sorted(missing_columns)}")
    audit_rows = table.to_pylist()
    if len(audit_rows) != EXPECTED_N:
        raise ValidationError(f"Expected exactly {EXPECTED_N} audit rows, found {len(audit_rows)}")

    row_ids = [r["validation_row_id"] for r in audit_rows]
    if any(v is None or str(v) == "" for v in row_ids) or len(set(map(str, row_ids))) != EXPECTED_N:
        raise ValidationError("Audit validation_row_id values must be non-empty and unique")
    if len({str(r["sample_id"]) for r in audit_rows}) != EXPECTED_N:
        raise ValidationError("Audit sample_id values must be unique")

    wb = load_workbook(workbook_path, read_only=False, data_only=False)
    expected_sheets = {SHEET_NAME, INSTRUCTIONS_SHEET}
    if set(wb.sheetnames) != expected_sheets:
        raise ValidationError(f"Workbook sheets must be exactly {sorted(expected_sheets)}; found {wb.sheetnames}")
    if any(wb[name].sheet_state != "visible" for name in expected_sheets):
        raise ValidationError("Both validator and Instructions sheets must be visible")
    ws = wb[SHEET_NAME]
    if ws.sheet_state != "visible":
        raise ValidationError(f"Validator sheet must be visible; state={ws.sheet_state}")
    if ws.max_column != len(HEADERS):
        raise ValidationError(f"Validator sheet must have exactly seven columns; found {ws.max_column}")
    if ws.max_row != EXPECTED_N + 1:
        raise ValidationError(f"Expected header plus {EXPECTED_N} data rows; found {ws.max_row} total rows")
    hidden_columns = [
        col for col in "ABCDEFG" if ws.column_dimensions[col].hidden
    ]
    if hidden_columns:
        raise ValidationError(f"Validator sheet contains hidden columns: {hidden_columns}")
    hidden_rows = [r for r in range(1, EXPECTED_N + 2) if ws.row_dimensions[r].hidden]
    if hidden_rows:
        raise ValidationError(f"Validator sheet contains hidden rows: {hidden_rows[:10]}")
    headers = [ws.cell(1, c).value for c in range(1, len(HEADERS) + 1)]
    if headers != HEADERS:
        raise ValidationError(f"Validator headers/order mismatch: {headers!r}")

    rows: list[dict[str, Any]] = []
    for index, audit in enumerate(audit_rows, start=2):
        row_id = str(audit["validation_row_id"])
        for col, (header, field) in enumerate(FIXED_FIELDS, start=1):
            value = ws.cell(index, col).value
            if not _same_text(value, audit[field]):
                raise ValidationError(
                    f"Workbook row {index} ({row_id}) changed fixed field {header!r}; "
                    f"expected {audit[field]!r}, found {value!r}"
                )
        response = ws.cell(index, 6).value
        if response not in (None, "", "Yes", "No"):
            raise ValidationError(
                f"Workbook row {index} ({row_id}) has invalid Reasonable? value {response!r}; "
                "allowed values are Yes, No, or blank"
            )
        if response == "":
            response = None
        notes = ws.cell(index, 7).value
        if notes is not None and not isinstance(notes, str):
            raise ValidationError(f"Workbook row {index} ({row_id}) Notes must be text or blank")
        noise = audit["noise_type"]
        if noise not in NOISE_ORDER:
            raise ValidationError(f"Audit row {row_id} has unexpected noise label {noise!r}")
        tags = _decode_tags(audit["registered_tags_json"], row_id)
        error_types = [x.strip() for x in str(audit["error_type"] or "").split(";") if x.strip()]
        rows.append(
            {
                "validation_row_id": row_id,
                "sample_id": str(audit["sample_id"]),
                "noise_type": noise,
                "families": error_types,
                "tags": tags,
                "source_stratum": str(audit["source_stratum"]),
                "response": response,
            }
        )
    wb.close()

    yes = sum(r["response"] == "Yes" for r in rows)
    no = sum(r["response"] == "No" for r in rows)
    validated = yes + no
    family_summaries = _bucket_summaries(rows, lambda r: r["families"])
    tag_summaries = _bucket_summaries(rows, lambda r: r["tags"])
    return {
        "schema_version": 1,
        "workbook": str(workbook_path.resolve()),
        "workbook_sha256": _sha256(workbook_path),
        "audit_sidecar": str(audit_path.resolve()),
        "audit_sidecar_sha256": audit_sha256,
        "audit_sha256_pinned": expected_audit_sha256 is not None,
        "sample_size": len(rows),
        "overall": {
            "validated": validated,
            "Yes": yes,
            "No": no,
            "missing": len(rows) - validated,
            "reasonable_rate": round(yes / validated, 6) if validated else None,
            "wilson_95_ci": _wilson95(yes, validated),
        },
        "by_noise_type": _bucket_summaries(rows, lambda r: [r["noise_type"]], NOISE_ORDER),
        "by_error_family": family_summaries,
        "by_registered_gec_tag": tag_summaries,
        "by_source_stratum": _bucket_summaries(rows, lambda r: [r["source_stratum"]]),
        "interpretation": {
            "tag_and_family_groups_overlap": True,
            "overlap_note": "Rows with multiple gold tags or error families appear in every applicable group; per-group counts must not be summed to recover total N.",
            "tag_rates_are_descriptive": True,
            "tag_rate_note": "Human ratings by tag describe overlapping sentence groups and are not automated precision, recall, or F0.5 metrics.",
            "reasonable_definition": "A human judgment of linguistic acceptability that does not require exact equality to Target Sentence.",
            "wilson_interval_note": "Wilson intervals are unweighted descriptive intervals only. The stratified, coverage-repaired design is not a simple random sample; use design-aware methods for population inference.",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", required=True, type=Path, help="Completed validator workbook")
    parser.add_argument("--audit", required=True, type=Path, help="Private audit Parquet in workbook display order")
    parser.add_argument("--output", required=True, type=Path, help="Path for aggregate JSON summary")
    parser.add_argument(
        "--expected-audit-sha256",
        required=True,
        help="Expected audit sidecar SHA-256 copied from the sampling manifest",
    )
    args = parser.parse_args()
    result = validate_and_score(args.workbook, args.audit, args.expected_audit_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "VALIDATION_WORKBOOK_ACCEPTED", "output": str(args.output), "overall": result["overall"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValidationError as exc:
        raise SystemExit(f"VALIDATION_WORKBOOK_REJECTED: {exc}")
