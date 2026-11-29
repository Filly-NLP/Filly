#!/usr/bin/env python
"""Publish combined local gold and strict four-column GEC input files."""
from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import polars as pl


HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
NORMALIZED = HERE / "candidate_d_normalized_inputs.parquet"
NORMALIZATION_MANIFEST = HERE / "normalization_manifest.json"
COMBINED = EVAL / "combined_evaluation_dataset.parquet"
CANDIDATE_INPUTS = EVAL / "candidate_d_normalized_inputs.parquet"
LOCAL_GOLD = EVAL / "local_evaluation_gold.parquet"
INFERENCE = EVAL / "gec_inference_inputs.parquet"
MANIFEST = EVAL / "local_dataset_and_inference_inputs_manifest.json"
INFERENCE_COLUMNS = ["inference_id", "sample_id", "condition", "model_input"]


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def ensure_new(paths: list[Path]) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing evaluation files: {existing}")


def validate_inference_rows(rows: list[dict[str, Any]]) -> dict[str, int]:
    ids: set[str] = set()
    paired: dict[str, Counter[str]] = {}
    for index, row in enumerate(rows):
        if list(row) != INFERENCE_COLUMNS:
            raise ValueError(f"inference row {index} has an invalid schema")
        if set(row) != set(INFERENCE_COLUMNS):
            raise ValueError(f"inference row {index} contains gold/routing columns")
        if not row["inference_id"] or row["inference_id"] in ids:
            raise ValueError(f"empty or duplicate inference_id at row {index}")
        ids.add(row["inference_id"])
        if row["condition"] not in ("NORM", "RAW"):
            raise ValueError(f"invalid inference condition {row['condition']!r}")
        if not isinstance(row["model_input"], str):
            raise ValueError(f"model_input is not a string at row {index}")
        paired.setdefault(row["sample_id"], Counter())[row["condition"]] += 1
    if any(counts != Counter({"NORM": 1, "RAW": 1}) for counts in paired.values()):
        raise ValueError("each sample must have exactly one NORM and one RAW inference row")
    if len(paired) * 2 != len(rows):
        raise ValueError("inference row count is not exactly two rows per sample")
    unique_inputs = len({row["model_input"] for row in rows})
    return {
        "samples": len(paired),
        "branch_rows": len(rows),
        "unique_model_inputs": unique_inputs,
        "deduplication_savings": len(rows) - unique_inputs,
    }


def main() -> None:
    paths = [COMBINED, CANDIDATE_INPUTS, LOCAL_GOLD, INFERENCE, MANIFEST]
    ensure_new(paths)
    if not NORMALIZED.is_file() or not NORMALIZATION_MANIFEST.is_file():
        raise FileNotFoundError("run Candidate D normalization first")
    norm_manifest = json.loads(NORMALIZATION_MANIFEST.read_text(encoding="utf-8"))
    if norm_manifest.get("status") != "CANDIDATE_D_NORMALIZATION_COMPLETE":
        raise ValueError("Candidate D normalization manifest is incomplete")
    normalized_hash = sha256(NORMALIZED)
    if normalized_hash != norm_manifest.get("output", {}).get("sha256"):
        raise ValueError("Candidate D normalized inputs do not match their manifest hash")
    frame = pl.read_parquet(NORMALIZED)
    required_gold = {
        "sample_id", "primary_noise_type", "source_dataset_label", "provenance_class",
        "non_normalized_input", "normalized_reference", "system_normalized_input",
        "grammar_target", "candidate_d_operation_trace_json",
    }
    missing = sorted(required_gold - set(frame.columns))
    if missing:
        raise ValueError(f"Candidate D dataset is missing required local gold fields: {missing}")
    if frame.height != 9099 or frame.select(pl.col("sample_id").n_unique()).item() != frame.height:
        raise ValueError("combined dataset must contain 9,099 unique sample IDs")
    source_counts = {
        row["source_dataset_label"]: row["len"]
        for row in frame.group_by("source_dataset_label").len().to_dicts()
    }
    if source_counts != {
        "PRELIMINARY_SYNTHETIC_TUNING": 8199,
        "FILLY_MANUAL_GEC_POSITIVE_EXTENSION": 900,
    }:
        raise ValueError(f"combined dataset source counts changed: {source_counts}")

    # All three local files retain the complete input schema and row order.
    shutil.copy2(NORMALIZED, COMBINED)
    shutil.copy2(NORMALIZED, CANDIDATE_INPUTS)
    shutil.copy2(NORMALIZED, LOCAL_GOLD)

    inference_rows: list[dict[str, Any]] = []
    for row in frame.select(["sample_id", "non_normalized_input", "system_normalized_input"]).to_dicts():
        sample_id = str(row["sample_id"])
        inference_rows.append({
            "inference_id": f"{sample_id}::NORM",
            "sample_id": sample_id,
            "condition": "NORM",
            "model_input": row["system_normalized_input"],
        })
        inference_rows.append({
            "inference_id": f"{sample_id}::RAW",
            "sample_id": sample_id,
            "condition": "RAW",
            "model_input": row["non_normalized_input"],
        })
    branch = validate_inference_rows(inference_rows)
    pl.DataFrame(inference_rows, schema=INFERENCE_COLUMNS, orient="row").write_parquet(INFERENCE, compression="zstd")
    if set(pl.read_parquet(INFERENCE).columns) != set(INFERENCE_COLUMNS):
        raise ValueError("saved inference file unexpectedly includes columns outside the four-column contract")
    # Require the requested exact column order after Parquet round trip as well.
    if pl.read_parquet(INFERENCE).columns != INFERENCE_COLUMNS:
        raise ValueError("saved inference file column order changed")

    manifest = {
        "status": "LOCAL_GOLD_AND_INFERENCE_INPUTS_READY",
        "candidate_d_normalization_manifest_sha256": sha256(NORMALIZATION_MANIFEST),
        "candidate_d_normalized_input_sha256": normalized_hash,
        "combined_rows": frame.height,
        "unique_sample_ids": frame.select(pl.col("sample_id").n_unique()).item(),
        "source_counts": source_counts,
        "source_dataset_label": {
            "existing": "PRELIMINARY_SYNTHETIC_TUNING",
            "manual": "FILLY_MANUAL_GEC_POSITIVE_EXTENSION",
        },
        "normalization_condition_input": "system_normalized_input",
        "raw_condition_input": "non_normalized_input",
        "normalized_reference_or_grammar_target_in_inference_input": False,
        "inference_columns": INFERENCE_COLUMNS,
        "inference": {
            **branch,
            "condition_counts": {"NORM": branch["samples"], "RAW": branch["samples"]},
            "sha256": sha256(INFERENCE),
        },
        "outputs": {
            str(path.name): {"sha256": sha256(path), "bytes": path.stat().st_size}
            for path in (COMBINED, CANDIDATE_INPUTS, LOCAL_GOLD, INFERENCE)
        },
        "gold_separation": {
            "local_gold_contains": ["normalized_reference", "grammar_target", "GEC declared and derived tags", "source provenance"],
            "model_facing_inference_contains_only": INFERENCE_COLUMNS,
            "model_facing_gold_accessible": False,
        },
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "combined_rows": frame.height,
                      "inference_rows": branch["branch_rows"], "unique_model_inputs": branch["unique_model_inputs"],
                      "inference_sha256": manifest["inference"]["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
