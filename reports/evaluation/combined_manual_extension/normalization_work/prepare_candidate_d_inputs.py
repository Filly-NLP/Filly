#!/usr/bin/env python
"""Freeze Candidate D normalization for the combined FILLY evaluation.

This script replays the frozen Candidate D selector on the existing challenge
and manual extension. It checks all recorded source hashes, reproduces every
existing Candidate D output before accepting it, and writes only local gold
data. No reference or target field is passed to the normalizer.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import polars as pl


WORKSPACE = Path(__file__).resolve().parents[5]
FILLY = WORKSPACE / "Filly"
if str(FILLY) not in sys.path:
    sys.path.insert(0, str(FILLY))
OUT_DIR = Path(__file__).resolve().parent
ADAPTED = FILLY / "reports/evaluation/combined_manual_extension/filly_manual_gec_positive_adapted.parquet"
EXISTING = FILLY / "reports/informal_challenge_v1_20261119/synthetic_challenge_8199.parquet"
CANDIDATE_DIR = FILLY / "reports/normalizer_tuning/one_shot_maximal_curated_sweep"
CANDIDATE_ARTIFACT = CANDIDATE_DIR / "candidate_normalizer_inputs.parquet"
CANDIDATE_MANIFEST = CANDIDATE_DIR / "candidate_normalizer_manifest.json"
OUTPUT = OUT_DIR / "candidate_d_normalized_inputs.parquet"
MANIFEST = OUT_DIR / "normalization_manifest.json"

EXPECTED = {
    "existing_dataset": "c9b984f0e986907a6dc0c993a75bc28a2f63238a18d2fcae68416ffc8330ce91",
    "candidate_artifact": "26e84969817e16cb4bd71b95a9b21a8823ce2c0f66ad0f80b8f8e2ffbfb53bda",
    "normalizer_source": "2c73a835e151eb7d62d8fc9ce562f57e0ed17ce24ec44eb6f91500d3c2e3a402",
    "candidate_generator": "b607f70916de4ea2e1c21c746100f6014036d1465d33160ba91c33eb2635be47",
    "maximal_mapping_file": "5db2bfce7e1afc1836b7a27be26bdc89b5da921522e5484ddbf3ccec3df9f014",
    "rules": "90a255b552f86a5a12d5f1651213d85e903573d3b32147a9a987adabd3f26138",
    "vocabulary": "31a2d2af1e0bff834778bffbdd297ad416ee6770056c1a992dc942b57f31b58c",
    "curated_mappings": "e93b86277d628765b4a3afd55220cf9535bdbb5cca9a87b145b2593d54bd608f",
}
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load_generator():
    script = CANDIDATE_DIR / "generate_candidates.py"
    spec = importlib.util.spec_from_file_location("frozen_candidate_d_generator", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load frozen Candidate D generator: {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_hashes() -> dict[str, str]:
    manifest = json.loads(CANDIDATE_MANIFEST.read_text(encoding="utf-8"))
    paths = {
        "existing_dataset": EXISTING,
        "candidate_artifact": CANDIDATE_ARTIFACT,
        "normalizer_source": FILLY / "backend/app/services/normalizer.py",
        "candidate_generator": CANDIDATE_DIR / "generate_candidates.py",
        "maximal_mapping_file": CANDIDATE_DIR / "maximal_mapping_set.json",
        "rules": FILLY / "backend/artifacts/normalizer/rules.json",
        "vocabulary": FILLY / "backend/artifacts/normalizer/vocabulary.txt",
        "curated_mappings": FILLY / "backend/artifacts/normalizer/curated_mappings.json",
    }
    actual = {name: sha256(path) for name, path in paths.items()}
    for name, expected in EXPECTED.items():
        if actual[name] != expected:
            raise ValueError(f"frozen {name} hash changed: {actual[name]} != {expected}")
    for field, name in (
        ("normalizer_source_sha256", "normalizer_source"),
        ("generator_script_sha256", "candidate_generator"),
    ):
        if manifest.get(field) != actual[name]:
            raise ValueError(f"Candidate D manifest {field} disagrees with on-disk source")
    if manifest.get("candidate_artifact_sha256") != actual["candidate_artifact"]:
        raise ValueError("Candidate D manifest does not bind the candidate artifact hash")
    if manifest.get("maximal_mapping_set_sha256") != "90ca10d6420aa7d4dc0d155d70f6f25339b3c9691f4b9629765c84f3ba357bdb":
        raise ValueError("Candidate D maximal mapping payload digest mismatch")
    if manifest.get("selection_algorithm", {}).get("D") != "enumerate eligible curated and automatic Strong corrections; exact curated mapping first, then automatic confidence order defined for B, then stable source position; keep one total operation":
        raise ValueError("Candidate D selection algorithm differs from frozen manifest")
    return {**actual, "maximal_mapping_payload_sha256": manifest["maximal_mapping_set_sha256"]}


def require_text(row: dict[str, Any], field: str, sample_id: str) -> str:
    value = row.get(field)
    if not isinstance(value, str):
        raise ValueError(f"{sample_id}: required {field} is not text")
    return value


def normalize_one(text: str, normalizer, generator) -> tuple[str, str, int]:
    output, selected, eligible = generator.select_runtime_operations(text, normalizer, "total")
    if len(selected) > 1:
        raise AssertionError("Candidate D violated its one-total-operation budget")
    return output, stable_json(selected), len(eligible)


def main() -> None:
    if OUTPUT.exists() or MANIFEST.exists():
        raise FileExistsError("refusing to overwrite an existing normalization artifact")
    if not ADAPTED.is_file():
        raise FileNotFoundError(f"manual adapted dataset is not ready: {ADAPTED}")
    hashes = validate_hashes()
    generator = load_generator()

    existing_rows = pl.read_parquet(EXISTING).to_dicts()
    if len(existing_rows) != 8199:
        raise ValueError(f"expected 8,199 canonical rows, found {len(existing_rows)}")
    candidate_d = (
        pl.read_parquet(CANDIDATE_ARTIFACT)
        .filter(pl.col("candidate_name") == "candidate_D_maximal_curated_one_total_per_sentence")
        .to_dicts()
    )
    if len(candidate_d) != len(existing_rows):
        raise ValueError("frozen Candidate D outputs do not cover every canonical row")
    candidate_by_id = {str(row["sample_id"]): row for row in candidate_d}
    if len(candidate_by_id) != len(candidate_d) or set(candidate_by_id) != {str(r["sample_id"]) for r in existing_rows}:
        raise ValueError("frozen Candidate D output IDs do not match the canonical source")

    adapted_rows = pl.read_parquet(ADAPTED).to_dicts()
    if len(adapted_rows) != 900:
        raise ValueError(f"expected all 900 count-positive manual rows, found {len(adapted_rows)}")
    by_noise: dict[str, int] = {}
    for row in adapted_rows:
        noise = str(row.get("primary_noise_type", ""))
        by_noise[noise] = by_noise.get(noise, 0) + 1
        if row.get("source_gec_error_count") != 1:
            raise ValueError(f"manual row {row.get('sample_id')} is not a source GEC-positive")
        for source_field, canonical_field in (
            ("source_raw", "non_normalized_input"),
            ("source_normalized", "normalized_reference"),
            ("source_gec_corrected", "grammar_target"),
        ):
            source_value = row.get(source_field)
            if source_value is not None and source_value != row.get(canonical_field):
                raise ValueError(f"source preservation mismatch at {row.get('sample_id')}.{source_field}")
    if by_noise != {"SLANG": 300, "ABBREVIATION": 300, "SPELLING_VARIATION": 300}:
        raise ValueError(f"manual positive support differs from the expected 300/300/300 split: {by_noise}")
    manual_ids = [str(row.get("sample_id", "")) for row in adapted_rows]
    if any(not value for value in manual_ids) or len(set(manual_ids)) != len(manual_ids):
        raise ValueError("manual sample IDs must be complete and unique")
    existing_ids = set(candidate_by_id)
    if existing_ids.intersection(manual_ids):
        raise ValueError("manual sample ID collides with existing evaluation IDs")

    mapping = generator.load_mappings(generator.MAXIMAL_MAPPING_SET)
    normalizer, _ = generator.make_normalizer(mapping, "maximal_curated")
    replayed = []
    mismatches = []
    trace_mismatches = []
    # Replay every existing raw input with the exact frozen runtime selector.
    # This catches implementation/resource drift before historical outputs are reused.
    for row in existing_rows:
        sample_id = str(row["sample_id"])
        source = require_text(row, "non_normalized_input", sample_id)
        output, trace, eligible_count = normalize_one(source, normalizer, generator)
        frozen = candidate_by_id[sample_id]
        if output != frozen["candidate_normalizer_output"]:
            mismatches.append(sample_id)
            if len(mismatches) >= 10:
                break
        if trace != frozen["candidate_operation_trace_json"]:
            trace_mismatches.append(sample_id)
            if len(trace_mismatches) >= 10:
                break
        replayed.append((sample_id, output, trace, eligible_count))
    if mismatches or trace_mismatches or len(replayed) != len(existing_rows):
        raise ValueError(f"existing Candidate D exact replay failed; output mismatches: {mismatches}; trace mismatches: {trace_mismatches}")
    replay_by_id = {sample_id: (trace, eligible) for sample_id, _output, trace, eligible in replayed}

    rows: list[dict[str, Any]] = []
    for row in existing_rows:
        sample_id = str(row["sample_id"])
        frozen = candidate_by_id[sample_id]
        # Assert canonical source text/target are identical to the frozen artifact.
        for field in ("non_normalized_input", "grammar_target", "primary_noise_type"):
            if row.get(field) != frozen.get(field):
                raise ValueError(f"frozen Candidate D source mismatch at {sample_id}.{field}")
        replay_trace, eligible_count = replay_by_id[sample_id]
        rows.append({
            **row,
            "source_dataset_label": "PRELIMINARY_SYNTHETIC_TUNING",
            "provenance_class": "EXISTING_SYNTHETIC_CHALLENGE",
            "system_normalized_input": frozen["candidate_normalizer_output"],
            "candidate_d_operation_trace_json": replay_trace,
            "candidate_d_eligible_operation_count": eligible_count,
            "candidate_d_normalization_source": "FROZEN_CANDIDATE_ARTIFACT_REPLAY_VERIFIED",
        })

    manual_trace = []
    for row in adapted_rows:
        sample_id = str(row["sample_id"])
        raw = require_text(row, "non_normalized_input", sample_id)
        output, trace, eligible_count = normalize_one(raw, normalizer, generator)
        manual_trace.append({"sample_id": sample_id, "output": output, "trace": trace, "eligible": eligible_count})
    manual_by_id = {item["sample_id"]: item for item in manual_trace}
    for row in adapted_rows:
        sample_id = str(row["sample_id"])
        trace = manual_by_id[sample_id]
        rows.append({
            **row,
            "source_dataset_label": "FILLY_MANUAL_GEC_POSITIVE_EXTENSION",
            "provenance_class": "MANUAL_EXCEL_GEC_COUNT_POSITIVE",
            "system_normalized_input": trace["output"],
            "candidate_d_operation_trace_json": trace["trace"],
            "candidate_d_eligible_operation_count": trace["eligible"],
            "candidate_d_normalization_source": "LOCAL_FROZEN_CANDIDATE_D_REPLAY",
        })

    if len({str(row["sample_id"]) for row in rows}) != len(rows):
        raise ValueError("combined normalized rows have duplicate IDs")
    # The gold reference and grammar target are preserved in this local artifact,
    # but only non_normalized_input is ever passed to normalize_one().
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(OUTPUT, compression="zstd")
    manifest = {
        "status": "CANDIDATE_D_NORMALIZATION_COMPLETE",
        "candidate_name": "candidate_D_maximal_curated_one_total_per_sentence",
        "configuration": {
            "budget": "total_one",
            "confidence_min_dld_margin": 3,
            "curated_mapping_set": "maximal",
            "selection_order": "exact_curated_then_automatic_confidence_then_start_offset",
        },
        "evaluation_label_existing": "PRELIMINARY_SYNTHETIC_TUNING",
        "evaluation_label_manual": "FILLY_MANUAL_GEC_POSITIVE_EXTENSION",
        "existing_rows": len(existing_rows),
        "existing_rows_replayed_and_verified": len(replayed),
        "manual_rows_normalized": len(adapted_rows),
        "combined_rows": len(rows),
        "normalization_source_field": "non_normalized_input",
        "normalization_reference_used_as_input": False,
        "grammar_target_used_as_input": False,
        "normalizer_outputs_equal_frozen_candidate_d_artifact": True,
        "manual_normalization_completed_locally": True,
        "hashes": hashes,
        "inputs": {
            "existing_dataset_sha256": sha256(EXISTING),
            "adapted_manual_dataset_sha256": sha256(ADAPTED),
            "frozen_candidate_artifact_sha256": sha256(CANDIDATE_ARTIFACT),
        },
        "output": {
            "path": str(OUTPUT),
            "sha256": sha256(OUTPUT),
            "rows": len(rows),
        },
        "manual_operation_count_distribution": {
            str(count): sum(item["eligible"] == count for item in manual_trace)
            for count in sorted({item["eligible"] for item in manual_trace})
        },
        "notes": [
            "Candidate D source code, generator, mapping set, base normalizer resources, and existing dataset were validated against frozen hashes.",
            "All 8,199 existing inputs were replayed through the frozen Candidate D selector and matched the frozen D output row-by-row.",
            "Exactly one selected normalization operation maximum per sentence is enforced by the frozen Candidate D selector.",
            "normalized_reference and grammar_target were retained for local evaluation only and never passed to Candidate D.",
            "The existing 8,199 rows were used in Candidate D tuning and remain labeled PRELIMINARY_SYNTHETIC_TUNING.",
        ],
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "existing_rows": len(existing_rows), "manual_rows": len(adapted_rows), "combined_rows": len(rows), "output_sha256": manifest["output"]["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
