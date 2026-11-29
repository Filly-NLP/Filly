"""Freeze the four reviewed curated-mapping candidates for the 8,199-row tuning set.

This local script runs only the frozen Strong normalizer and reviewed whole-form
mappings. It does not run Stage 3. A separate mapping review JSON must certify the
exact mapping-set hash before generation is allowed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import polars as pl

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
GENERATOR_PATH = REPO / "reports/normalizer_tuning/confidence_sweep/generate_confidence.py"
_spec = importlib.util.spec_from_file_location("filly_confidence_generator", GENERATOR_PATH)
gc = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(gc)

PREPARED = gc.PREPARED
EXPECTED_CHALLENGE_SHA256 = gc.EXPECTED_INPUT_SHA256
EXPECTED_SOURCE_DATASET_SHA256 = gc.EXPECTED_SOURCE_DATASET_SHA256
EXPECTED_ROWS = gc.EXPECTED_ROWS
STRONG_SOURCE = REPO / "reports/normalizer_tuning/confidence_sweep/candidate_run_03/candidate_normalizer_inputs.parquet"
STRONG_SOURCE_SHA256 = "b4e272fc43553f8d2e8588f5979ad9919a66cf3bbf72c30b653ea626dea44ccb"
STRONG_NAME = "candidate_confidence_strong"
STRONG_MARGIN = 3
NORMALIZER_MODULE = REPO / "backend/app/services/normalizer.py"

CANDIDATE_SPECS = (
    ("candidate_strong_anchor", (), 0),
    ("candidate_strong_plus_abbreviation_curated", ("abbreviation",), 1),
    ("candidate_strong_plus_spelling_curated", ("spelling_variation",), 1),
    ("candidate_strong_plus_both_curated", ("abbreviation", "spelling_variation"), 2),
)
CATEGORY_ALIASES = {
    "abbreviation": "abbreviation",
    "spelling": "spelling_variation",
    "spelling_variation": "spelling_variation",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _accepted_payload(payload: dict[str, Any]) -> dict[str, Any]:
    accepted = payload.get("accepted", payload.get("accepted_mappings"))
    if accepted is None:
        accepted = {key: payload.get(key) for key in CATEGORY_ALIASES if key in payload}
    if not isinstance(accepted, dict):
        raise ValueError("mapping set must contain an accepted object")
    return accepted


def _records_for_category(value: Any, category: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, dict):
        records = []
        for noisy, target in value.items():
            if isinstance(target, dict):
                records.append({"noisy_form": noisy, **target})
            else:
                records.append({"noisy_form": noisy, "canonical_form": target})
        return records
    if isinstance(value, list) and all(isinstance(item, dict) for item in value):
        return value
    raise ValueError(f"accepted {category} mappings must be a list or object")


def parse_accepted_mappings(payload: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Normalize accepted mappings while retaining the reviewer's evidence fields."""
    accepted = _accepted_payload(payload)
    result: dict[str, list[dict[str, Any]]] = {"abbreviation": [], "spelling_variation": []}
    seen: dict[str, tuple[str, str]] = {}
    for raw_category, raw_value in accepted.items():
        category = CATEGORY_ALIASES.get(str(raw_category).casefold())
        if category is None:
            if raw_value in (None, [], {}):
                continue
            raise ValueError(f"unsupported accepted mapping category: {raw_category}")
        for raw in _records_for_category(raw_value, category):
            noisy = raw.get("noisy_form", raw.get("noisy", raw.get("source")))
            canonical = raw.get("canonical_form", raw.get("canonical", raw.get("normalized", raw.get("target"))))
            if not isinstance(noisy, str) or not noisy.strip() or not isinstance(canonical, str) or not canonical.strip():
                raise ValueError(f"mapping needs nonempty noisy_form and canonical_form: {raw!r}")
            key = gc._curated_form_key(noisy)
            if not key or key != noisy.casefold().strip() and "  " not in noisy:
                # Preserve surface whitespace in the recorded source, but reject
                # malformed entries that normalize to an unexpected blank key.
                if not key:
                    raise ValueError("mapping source form normalizes to an empty key")
            prior = seen.get(key)
            if prior is not None:
                raise ValueError(f"duplicate or cross-category mapping source {noisy!r}: {prior} vs {(category, canonical)}")
            seen[key] = (category, canonical)
            result[category].append({**raw, "noisy_form": noisy, "canonical_form": canonical, "category": category, "key": key})
    for category in result:
        result[category].sort(key=lambda item: item["key"])
    return result


def validate_review(mapping_path: Path, review_path: Path, accepted: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    review = read_json(review_path)
    verdict = review.get("verdict", review.get("status"))
    if verdict != "CURATED_MAPPING_SET_VALID":
        raise ValueError(f"mapping review verdict is not CURATED_MAPPING_SET_VALID: {verdict!r}")
    actual_hash = sha256(mapping_path)
    mapping_payload = read_json(mapping_path)
    canonical_bytes = json.dumps(mapping_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    canonical_hash = hashlib.sha256(canonical_bytes).hexdigest()
    bound_hash = review.get("mapping_set_sha256", review.get("reviewed_mapping_set_sha256"))
    if bound_hash != canonical_hash:
        raise ValueError("mapping reviewer did not certify the canonical mapping-set SHA-256")
    file_hash = review.get("mapping_set_payload_file_sha256")
    if file_hash is not None and file_hash != actual_hash:
        raise ValueError("mapping-set file bytes differ from the reviewed payload file hash")
    reviewer = review.get("reviewer", review.get("independent_reviewer", review.get("review_scope")))
    if not isinstance(reviewer, str) or not reviewer.strip() or "independent" not in reviewer.casefold():
        raise ValueError("mapping review must identify an independent reviewer or independent review scope")
    if not any(accepted.values()):
        raise ValueError("reviewed mapping set contains no accepted mappings")
    return {"verdict": verdict, "mapping_set_sha256": canonical_hash,
            "mapping_set_file_sha256": actual_hash, "reviewer": reviewer,
            "review_sha256": sha256(review_path)}


def mapping_id(item: dict[str, Any]) -> str:
    text = f"{item['category']}\0{item['key']}\0{item['canonical_form']}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def build_mapping_payload(base: dict[str, dict[str, Any]], accepted: dict[str, list[dict[str, Any]]], include: tuple[str, ...]):
    mappings = {key: dict(value) for key, value in base.items()}
    included: dict[str, dict[str, Any]] = {}
    for category in include:
        for item in accepted[category]:
            key = item["key"]
            if key in mappings:
                raise ValueError(f"new curated mapping collides with an existing curated mapping: {item['noisy_form']!r}")
            value = {
                "normalized": item["canonical_form"].strip(),
                "source_id": f"curated_sweep:{category}:{mapping_id(item)}",
                "source_ids": [f"curated_sweep:{category}:{mapping_id(item)}"],
                "category": f"{category}_curated",
            }
            mappings[key] = value
            included[key] = {**item, "mapping_id": mapping_id(item)}
    return mappings, included


def _normalizer(config: dict[str, Any], diagnostic_callback):
    normalizer = gc._make_normalizer(config, diagnostic_callback)
    return normalizer


def _matched_curated_forms(text: str, normalizer) -> list[tuple[str, str, str]]:
    from app.services.normalizer import _protected_spans

    pattern = normalizer._curated_pattern
    if pattern is None:
        return []
    protected = _protected_spans(text)
    result = []
    for match in pattern.finditer(text):
        start, end = match.span()
        if any(start < b and end > a for a, b in protected):
            continue
        key = gc._curated_form_key(match.group())
        entry = normalizer.curated_mappings.get(key)
        if entry is not None:
            result.append((key, str(entry.get("category", "unknown")), match.group()))
    return result


def _run_candidate(source_rows: list[dict[str, Any]], name: str, complexity: int,
                   accepted: dict[str, list[dict[str, Any]]], include: tuple[str, ...],
                   mapping_set_sha: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    config = {**gc.BASE_CONFIG, "confidence_min_dld_margin": STRONG_MARGIN}
    events: list[dict[str, Any]] = []
    current: dict[str, Any] = {}

    def callback(payload):
        events.append({**payload, "sample_id": str(current["sample_id"]),
                       "candidate_name": name, "primary_noise_type": current["primary_noise_type"]})

    normalizer = _normalizer(config, callback)
    normalizer.curated_mappings, included = build_mapping_payload(normalizer.curated_mappings, accepted, include)
    if set(included) != {item["key"] for category in include for item in accepted[category]}:
        raise ValueError("curated mapping injection did not include exactly the frozen mapping set")
    normalizer._curated_pattern = normalizer._compile_curated_pattern(normalizer.curated_mappings)
    rows = []
    for source in source_rows:
        current = source
        raw = source["non_normalized_input"]
        normalized, changes = normalizer.normalize_text(raw)
        hits = _matched_curated_forms(raw, normalizer)
        new_hits = [hit for hit in hits if hit[0] in included]
        categories = sorted({category for _, category, _ in hits})
        changed_categories = sorted({
            category for key, category, _surface in hits
            if any(getattr(change, "strategy", "") == "curated_rule" and
                   gc._curated_form_key(getattr(change, "word", "")) == key for change in changes)
        })
        automatic_changed = any(getattr(change, "strategy", "") == "ngram_dld" for change in changes)
        paths = [f"curated:{category}" for category in categories]
        if automatic_changed:
            paths.append("automatic_strong")
        record = {
            "sample_id": source["sample_id"],
            "canonical_test_row_id": source["canonical_test_row_id"],
            "primary_noise_type": source["primary_noise_type"],
            "non_normalized_input": raw,
            "grammar_target": source["grammar_target"],
            "candidate_name": name,
            "candidate_complexity": complexity,
            "candidate_config_json": stable_json(config),
            "candidate_normalizer_output": normalized,
            "candidate_curated_categories_json": stable_json(categories),
            "candidate_curated_changed_categories_json": stable_json(changed_categories),
            "candidate_applied_curated_mappings_json": stable_json(sorted({key for key, _category, _surface in new_hits})),
            "candidate_normalization_paths_json": stable_json(paths),
            "candidate_added_mapping_count": len(included),
            "candidate_mapping_set_sha256": mapping_set_sha,
        }
        for key in gc.OUTPUT_METADATA_COLUMNS:
            if key in source:
                record[key] = source[key]
        rows.append(record)
    return rows, events


def validate_candidate_rows(rows: list[dict[str, Any]], source_rows: list[dict[str, Any]], specs=CANDIDATE_SPECS):
    if len(rows) != len(source_rows) * len(specs):
        raise ValueError("candidate output does not contain exactly four complete row blocks")
    source_ids = [str(row["sample_id"]) for row in source_rows]
    seen = set()
    for index, (name, _include, _complexity) in enumerate(specs):
        block = rows[index * len(source_rows):(index + 1) * len(source_rows)]
        if [str(row.get("candidate_name")) for row in block] != [name] * len(source_rows):
            raise ValueError(f"candidate order mismatch at {name}")
        if [str(row.get("sample_id")) for row in block] != source_ids:
            raise ValueError(f"sample-ID order mismatch at {name}")
        for source, item in zip(source_rows, block):
            key = (name, str(item["sample_id"]))
            if key in seen:
                raise ValueError(f"duplicate candidate/sample key: {key}")
            seen.add(key)
            for field in ("canonical_test_row_id", "primary_noise_type", "non_normalized_input", "grammar_target"):
                if item.get(field) != source.get(field):
                    raise ValueError(f"source provenance changed at {name}/{item['sample_id']}: {field}")
            if not isinstance(item.get("candidate_normalizer_output"), str):
                raise ValueError(f"missing normalized output at {name}/{item['sample_id']}")
    return True


def _write_parquet_deterministic(rows: list[dict[str, Any]], path: Path) -> str:
    frame = pl.DataFrame(rows, infer_schema_length=None)
    frame.write_parquet(path, compression="zstd", statistics=True, row_group_size=8192)
    digest = sha256(path)
    with tempfile.TemporaryDirectory(prefix="curated_sweep_parquet_") as temporary:
        repeated = Path(temporary) / "repeat.parquet"
        frame.write_parquet(repeated, compression="zstd", statistics=True, row_group_size=8192)
        if sha256(repeated) != digest:
            raise ValueError("Parquet serialization is not deterministic")
    return digest


def _write_csv(path: Path, rows: list[dict[str, Any]]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: stable_json(value) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def _mapping_diagnostics(rows: list[dict[str, Any]], accepted, mapping_set_sha: str):
    by_candidate = defaultdict(dict)
    for row in rows:
        by_candidate[row["candidate_name"]][row["sample_id"]] = row
    anchor = by_candidate["candidate_strong_anchor"]
    mapping_rows = []
    coverage = {}
    candidate_categories = {
        "candidate_strong_plus_abbreviation_curated": ("abbreviation",),
        "candidate_strong_plus_spelling_curated": ("spelling_variation",),
        "candidate_strong_plus_both_curated": ("abbreviation", "spelling_variation"),
    }
    category_rowsets: dict[str, set[str]] = {key: set() for key in ("abbreviation", "spelling_variation", "slang")}
    per_candidate_rowsets: dict[str, set[str]] = {}
    for candidate, categories in candidate_categories.items():
        changed = set()
        for sample_id, row in by_candidate[candidate].items():
            active = set(json.loads(row["candidate_applied_curated_mappings_json"]))
            if active:
                per_candidate_rowsets.setdefault(candidate, set()).add(sample_id)
            if row["candidate_normalizer_output"] != anchor[sample_id]["candidate_normalizer_output"]:
                changed.add(sample_id)
            if "slang" in json.loads(row["candidate_curated_categories_json"]):
                category_rowsets["slang"].add(sample_id)
            if "abbreviation" in categories and any(key in active for key in {item["key"] for item in accepted["abbreviation"]}):
                category_rowsets["abbreviation"].add(sample_id)
            if "spelling_variation" in categories and any(key in active for key in {item["key"] for item in accepted["spelling_variation"]}):
                category_rowsets["spelling_variation"].add(sample_id)
        coverage[candidate] = {"rows_affected_by_new_mappings": len(per_candidate_rowsets.get(candidate, set())),
                              "rows_where_output_differs_from_strong": len(changed)}
    for candidate, categories in candidate_categories.items():
        active_mappings = {item["key"]: item for category in categories for item in accepted[category]}
        for key, item in sorted(active_mappings.items()):
            hit_ids = []
            changed_ids = []
            restored_ids = []
            for sample_id, row in by_candidate[candidate].items():
                if key not in set(json.loads(row["candidate_applied_curated_mappings_json"])):
                    continue
                hit_ids.append(sample_id)
                if row["candidate_normalizer_output"] != anchor[sample_id]["candidate_normalizer_output"]:
                    changed_ids.append(sample_id)
                if (row.get("normalized_reference") is not None
                        and row["candidate_normalizer_output"] == row["normalized_reference"]
                        and anchor[sample_id]["candidate_normalizer_output"] != row["normalized_reference"]):
                    restored_ids.append(sample_id)
            mapping_rows.append({
                "candidate_name": candidate, "category": item["category"],
                "noisy_form": item["noisy_form"], "canonical_form": item["canonical_form"],
                "mapping_id": mapping_id(item), "mapping_set_sha256": mapping_set_sha,
                "rows_hit": len(hit_ids), "unique_rows_hit": len(set(hit_ids)),
                "rows_where_output_differs_from_strong": len(changed_ids),
                "rows_restored_to_normalization_reference": len(restored_ids),
            })
    overlap = {
        "abbreviation_rows": len(category_rowsets["abbreviation"]),
        "spelling_variation_rows": len(category_rowsets["spelling_variation"]),
        "abbreviation_spelling_overlap_rows": len(category_rowsets["abbreviation"] & category_rowsets["spelling_variation"]),
        "abbreviation_existing_slang_overlap_rows": len(category_rowsets["abbreviation"] & category_rowsets["slang"]),
        "spelling_existing_slang_overlap_rows": len(category_rowsets["spelling_variation"] & category_rowsets["slang"]),
        "combined_candidate_rows_where_output_differs_from_strong": coverage["candidate_strong_plus_both_curated"]["rows_where_output_differs_from_strong"],
    }
    return mapping_rows, {"status": "PRE_STAGE3_MAPPING_HITS_FROZEN", "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
                          "mapping_set_sha256": mapping_set_sha, "coverage_by_candidate": coverage,
                          "overlap": overlap, "mapping_level_stage3_causality_claimed": False}


def generate(mapping_set_path: Path, review_path: Path, output_dir: Path) -> dict[str, Any]:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    if sha256(PREPARED) != EXPECTED_CHALLENGE_SHA256:
        raise ValueError("frozen 8,199-row challenge SHA-256 mismatch")
    if sha256(STRONG_SOURCE) != STRONG_SOURCE_SHA256:
        raise ValueError("validated Strong candidate source artifact SHA-256 mismatch")
    mapping_payload = read_json(mapping_set_path)
    accepted = parse_accepted_mappings(mapping_payload)
    review = validate_review(mapping_set_path, review_path, accepted)
    source_frame = pl.read_parquet(PREPARED)
    source_rows = source_frame.to_dicts()
    gc.validate_source_rows(source_rows)
    strong_source = pl.read_parquet(STRONG_SOURCE).filter(pl.col("candidate_name") == STRONG_NAME)
    strong_outputs = {row["sample_id"]: row["candidate_normalizer_output"] for row in strong_source.to_dicts()}
    if len(strong_outputs) != EXPECTED_ROWS or set(strong_outputs) != {row["sample_id"] for row in source_rows}:
        raise ValueError("validated Strong source is incomplete or misaligned with frozen challenge")

    all_rows = []
    all_events = []
    for name, include, complexity in CANDIDATE_SPECS:
        rows, events = _run_candidate(source_rows, name, complexity, accepted, include, review["mapping_set_sha256"])
        all_rows.extend(rows)
        all_events.extend(events)
    validate_candidate_rows(all_rows, source_rows)
    anchor_rows = all_rows[:EXPECTED_ROWS]
    mismatches = [row["sample_id"] for row in anchor_rows if strong_outputs.get(row["sample_id"]) != row["candidate_normalizer_output"]]
    if mismatches:
        raise ValueError(f"Strong anchor reproduction failed: {len(mismatches)} mismatches")
    parquet_path = output_dir / "candidate_normalizer_inputs.parquet"
    parquet_hash = _write_parquet_deterministic(all_rows, parquet_path)
    mapping_hits, mapping_coverage = _mapping_diagnostics(all_rows, accepted, review["mapping_set_sha256"])
    mapping_hits_path = output_dir / "mapping_hit_diagnostics.csv"
    _write_csv(mapping_hits_path, mapping_hits)
    coverage_path = output_dir / "mapping_coverage_diagnostics.json"
    coverage_path.write_text(json.dumps(mapping_coverage, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    attempt_path = output_dir / "confidence_attempt_diagnostics.csv"
    if all_events:
        _write_csv(attempt_path, [{k: v for k, v in event.items() if k != "ranked_candidates"} for event in all_events])
    else:
        _write_csv(attempt_path, [])
    spec_by_name = {name: (include, complexity) for name, include, complexity in CANDIDATE_SPECS}
    mapping_counts = {name: sum(len(accepted[category]) for category in spec_by_name[name][0]) for name in spec_by_name}
    output_files = {}
    for path in (parquet_path, mapping_hits_path, coverage_path, attempt_path):
        output_files[path.name] = {"sha256": sha256(path), "rows": pl.read_parquet(path).height if path.suffix == ".parquet" else None}
    manifest = {
        "status": "LOCAL_CANDIDATE_INPUTS_FROZEN",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
        "experiment": "curated_mapping_sweep",
        "source_dataset_sha256": EXPECTED_SOURCE_DATASET_SHA256,
        "input_prepared_challenge_sha256": EXPECTED_CHALLENGE_SHA256,
        "candidate_artifact_path": parquet_path.name,
        "candidate_output_sha256": parquet_hash,
        "candidate_artifact_sha256": parquet_hash,
        "candidate_artifact_rows": len(all_rows),
        "rows_per_candidate": EXPECTED_ROWS,
        "candidate_count": len(CANDIDATE_SPECS),
        "candidate_order": [name for name, _include, _complexity in CANDIDATE_SPECS],
        "candidate_names": [name for name, _include, _complexity in CANDIDATE_SPECS],
        "candidate_complexity_column": "candidate_complexity",
        "candidate_complexity_values": {name: complexity for name, _include, complexity in CANDIDATE_SPECS},
        "candidates": [
            {"name": name, "configuration": {**gc.BASE_CONFIG, "confidence_min_dld_margin": STRONG_MARGIN,
                                               "new_curated_categories": list(include),
                                               "new_curated_mapping_count": mapping_counts[name]},
             "candidate_complexity": complexity, "candidate_input_rows": EXPECTED_ROWS,
             "new_curated_mapping_count": mapping_counts[name]}
            for name, include, complexity in CANDIDATE_SPECS
        ],
        "candidate_model_input_field": "candidate_normalizer_output",
        "candidate_targets_are_model_input": False,
        "gec_inference_performed_locally": False,
        "normalized_reference_is_scoring_only": True,
        "scoring_source_field": "non_normalized_input",
        "scoring_target_field": "grammar_target",
        "checkpoint_sha256": gc.EXPECTED_CHECKPOINT_SHA256,
        "normalizer_source_sha256": {"normalizer.py": sha256(NORMALIZER_MODULE),
                                     "generate_curated_sweep.py": sha256(Path(__file__).resolve())},
        "generator_script_sha256": sha256(Path(__file__).resolve()),
        "mapping_set_sha256": review["mapping_set_sha256"],
        "mapping_set_file_sha256": review["mapping_set_file_sha256"],
        "mapping_review_sha256": review["review_sha256"],
        "mapping_review_verdict": review["verdict"],
        "mapping_reviewer": review["reviewer"],
        "mapping_review_evidence": json.loads(review_path.read_text(encoding="utf-8")).get("accepted_mapping_audit", []),
        "accepted_mapping_counts": {key: len(value) for key, value in accepted.items()},
        "accepted_mappings": accepted,
        "anchor_name": "candidate_strong_anchor",
        "anchor_source_candidate": STRONG_NAME,
        "candidate_anchor_reproduction_rows": EXPECTED_ROWS,
        "candidate_anchor_reproduction_mismatches": 0,
        "candidate_parquet_serialization_repeat_verified": True,
        "candidate_full_regeneration_verified": False,
        "sample_id_order_sha256": gc.sample_id_hash([str(row["sample_id"]) for row in source_rows]),
        "long_form_layout": "candidate-major blocks; each block preserves frozen challenge sample_id order",
        "normalizer_invoked_in_colab": False,
        "test_v2_accessed": False,
        "mapping_hit_diagnostics_frozen_before_stage3": True,
        "mapping_level_stage3_causality_claimed": False,
        "output_files": output_files,
    }
    manifest_path = output_dir / "candidate_normalizer_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "status": "LOCAL_CANDIDATE_INPUTS_FROZEN",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
        "rows_per_candidate": EXPECTED_ROWS,
        "candidate_count": len(CANDIDATE_SPECS),
        "candidate_rows": len(all_rows),
        "candidate_artifact": str(parquet_path),
        "candidate_artifact_sha256": parquet_hash,
        "mapping_hit_diagnostics": str(mapping_hits_path),
        "mapping_hit_diagnostics_sha256": sha256(mapping_hits_path),
        "mapping_coverage_diagnostics": str(coverage_path),
        "mapping_review_verdict": review["verdict"],
        "strong_anchor_reproduction": {"rows": EXPECTED_ROWS, "mismatches": 0},
        "candidate_full_regeneration_verified": False,
        "test_v2_accessed": False,
    }
    (output_dir / "candidate_generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping-set", type=Path, required=True)
    parser.add_argument("--mapping-review", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(generate(args.mapping_set, args.mapping_review, args.output_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
