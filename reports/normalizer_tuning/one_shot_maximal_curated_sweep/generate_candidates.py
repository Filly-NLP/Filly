"""Generate the frozen A/B/C/D one-shot tuning candidates locally.

Candidate ranking is fixed before Stage 3 scoring. The selector receives only raw
runtime sentence text, the configured normalizer, and the requested budget class.
It never receives a challenge row or any reference/target annotations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import polars as pl

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CURATED_DIR = REPO / "reports/normalizer_tuning/curated_mapping_sweep"
CURATED_GENERATOR = CURATED_DIR / "generate_curated_sweep.py"
_spec = importlib.util.spec_from_file_location("filly_curated_sweep_generator", CURATED_GENERATOR)
cg = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(cg)

PREPARED = cg.PREPARED
PREPARED_SHA256 = cg.EXPECTED_CHALLENGE_SHA256
EXPECTED_ROWS = cg.EXPECTED_ROWS
STRONG_SOURCE = cg.STRONG_SOURCE
STRONG_SOURCE_SHA256 = cg.STRONG_SOURCE_SHA256
REVIEWED_MAPPING_SET = CURATED_DIR / "mapping_set_payload.json"
REVIEWED_MAPPING_SHA256 = "ac43aa38b11b9f9ca9aae52b088d22eed77f59b0652e798b1f37e20873813361"
PRIOR_A_SOURCE = CURATED_DIR / "candidate_run_01/candidate_normalizer_inputs.parquet"
PRIOR_A_SHA256 = "16a7bdd6bd4115d9301fafb30ff824fc1dad9ee3faddde6c1c764805cda7ba24"
MAXIMAL_MAPPING_SET = HERE / "maximal_mapping_set.json"
MAXIMAL_MAPPING_MANIFEST = HERE / "maximal_mapping_manifest.json"
CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
STRONG_MARGIN = 3
NORMALIZER = REPO / "backend/app/services/normalizer.py"
REVIEWED_SAFE = {("lht", "lahat"), ("ksma", "kasama"), ("nmen", "namin")}

CANDIDATES = (
    ("candidate_A_reviewed_curated_strong", "reviewed", 0),
    ("candidate_B_strong_one_auto_per_sentence", "reviewed_auto_budget", 1),
    ("candidate_C_strong_maximal_curated", "maximal", 2),
    ("candidate_D_maximal_curated_one_total_per_sentence", "maximal_total_budget", 3),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load_mappings(path: Path) -> dict[str, list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return cg.parse_accepted_mappings(payload)


def mapping_payload_sha(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    canonical = stable_json(payload).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def inject_mappings(normalizer, accepted: dict[str, list[dict[str, Any]]], source: str):
    mappings = {key: dict(value) for key, value in normalizer.curated_mappings.items()}
    for category, values in accepted.items():
        for item in values:
            key = item["key"]
            if key in mappings:
                prior_target = str(mappings[key].get("normalized", "")).casefold()
                target = item["canonical_form"].strip()
                if prior_target != target.casefold():
                    raise ValueError(f"curated collision at {item['noisy_form']!r}: {prior_target!r} vs {target!r}")
                continue
            identifier = hashlib.sha256(f"{source}\0{category}\0{key}\0{item['canonical_form']}".encode()).hexdigest()[:16]
            mappings[key] = {
                "normalized": item["canonical_form"].strip(),
                "source_id": f"{source}:{category}:{identifier}",
                "source_ids": [f"{source}:{category}:{identifier}"],
                "category": f"{category}_curated",
            }
    normalizer.curated_mappings = mappings
    normalizer._curated_pattern = normalizer._compile_curated_pattern(mappings)
    return {item["key"] for values in accepted.values() for item in values}


def make_normalizer(accepted: dict[str, list[dict[str, Any]]], source: str):
    normalizer = cg.gc._make_normalizer({**cg.gc.BASE_CONFIG, "confidence_min_dld_margin": STRONG_MARGIN}, None)
    injected = inject_mappings(normalizer, accepted, source)
    return normalizer, injected


def make_existing_curated_normalizer():
    """Strong normalizer with only mappings already shipped in its artifact."""
    return cg.gc._make_normalizer({**cg.gc.BASE_CONFIG, "confidence_min_dld_margin": STRONG_MARGIN}, None)


def changed_source_token_count(operations: list[dict[str, Any]]) -> int:
    """Count changed letter-token spans using the normalizer's letter categories."""
    count = 0
    for operation in operations:
        in_word = False
        for character in operation["source"]:
            category = unicodedata.category(character)
            is_letter = category.startswith("L") or category.startswith("M")
            if is_letter and not in_word:
                count += 1
            in_word = is_letter
    return count


def _automatic_confidence(normalizer, word: str) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    old_callback = normalizer.diagnostic_callback
    normalizer.diagnostic_callback = events.append
    try:
        suggestion, distance = normalizer._normalize_automatic(word)
    finally:
        normalizer.diagnostic_callback = old_callback
    if not events or not events[-1].get("eligible") or suggestion == word:
        raise ValueError(f"automatic normalization no longer reproduces eligible change for {word!r}")
    event = events[-1]
    ranked = event.get("ranked_candidates") or []
    weight = ranked[0].get("rule_weight") if ranked else None
    margin = event.get("dld_margin")
    return {
        "best_dld": int(event["best_dld"] if event.get("best_dld") is not None else distance),
        "margin": None if margin is None else int(margin),
        "candidate_count": int(event.get("candidate_count") or 0),
        "best_rule_weight": float(weight) if weight is not None else 0.0,
    }


def enumerate_operations(text: str, normalizer) -> list[dict[str, Any]]:
    """Enumerate changes made by the unbudgeted configured normalizer."""
    _output, changes = normalizer.normalize_text(text)
    ops: list[dict[str, Any]] = []
    for change in changes:
        strategy = str(getattr(change, "strategy", ""))
        kind = "curated" if strategy == "curated_rule" else "automatic" if strategy == "ngram_dld" else None
        if kind is None:
            raise ValueError(f"unknown normalization strategy: {strategy!r}")
        item = {
            "kind": kind,
            "source": str(change.word),
            "suggestion": str(change.suggestion),
            "start": int(change.start),
            "end": int(change.end),
        }
        if kind == "automatic":
            item["confidence"] = _automatic_confidence(normalizer, item["source"])
        else:
            item["confidence"] = None
        ops.append(item)
    return sorted(ops, key=lambda op: (op["start"], op["end"], op["source"]))


def confidence_key(op: dict[str, Any]) -> tuple[Any, ...]:
    """Higher-ranked automatic signal first, followed by stable source position.

    Lower best DLD is stronger. No viable runner-up is treated as unambiguous;
    otherwise a larger runner-up margin is stronger. Candidate count and rule
    weight break confidence ties, then earliest span/surface makes the choice stable.
    """
    confidence = op["confidence"]
    margin = confidence["margin"]
    margin_rank = float("inf") if margin is None else margin
    return (
        confidence["best_dld"],
        -margin_rank,
        confidence["candidate_count"],
        -confidence["best_rule_weight"],
        op["start"],
        op["end"],
        op["source"].casefold(),
        op["suggestion"].casefold(),
    )


def total_confidence_key(op: dict[str, Any]) -> tuple[Any, ...]:
    """Exact curated match ranks first, then automatic Strong confidence."""
    if op["kind"] == "automatic":
        return (1, *confidence_key(op))
    return (0, op["start"], op["end"], op["source"].casefold(), op["suggestion"].casefold())


def apply_operations(text: str, operations: list[dict[str, Any]]) -> str:
    selected = sorted(operations, key=lambda op: (op["start"], op["end"]))
    for left, right in zip(selected, selected[1:]):
        if left["end"] > right["start"]:
            raise ValueError("normalization operations overlap")
    output = text
    for op in reversed(selected):
        if text[op["start"]:op["end"]] != op["source"]:
            raise ValueError("normalization span does not match raw runtime text")
        output = output[:op["start"]] + op["suggestion"] + output[op["end"]:]
    return output


def select_runtime_operations(text: str, normalizer, budget_kind: str) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Runtime-only B/D selector. Arguments contain no dataset row or gold fields."""
    operations = enumerate_operations(text, normalizer)
    if budget_kind == "automatic_only":
        automatic = [op for op in operations if op["kind"] == "automatic"]
        selected = sorted(automatic, key=confidence_key)[:1]
        kept = [op for op in operations if op["kind"] == "curated"] + selected
    elif budget_kind == "total":
        selected = sorted(operations, key=total_confidence_key)[:1]
        kept = selected
    else:
        raise ValueError(f"unknown budget kind: {budget_kind}")
    kept = sorted(kept, key=lambda op: (op["start"], op["end"]))
    return apply_operations(text, kept), kept, operations


def _source_row(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        key: raw[key]
        for key in ("sample_id", "canonical_test_row_id", "primary_noise_type", "non_normalized_input", "grammar_target")
    }


def check_source_alignment(rows: list[dict[str, Any]]) -> None:
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS} tuning rows, found {len(rows)}")
    for field in ("sample_id", "canonical_test_row_id"):
        values = [str(row[field]) for row in rows]
        if len(set(values)) != EXPECTED_ROWS or any(not value for value in values):
            raise ValueError(f"{field} must be complete and unique")
    for field in ("non_normalized_input", "grammar_target", "primary_noise_type"):
        if any(not isinstance(row.get(field), str) for row in rows):
            raise ValueError(f"{field} must be a present string in all tuning rows")


def generate(output_dir: Path, maximal_path: Path = MAXIMAL_MAPPING_SET) -> dict[str, Any]:
    if output_dir.resolve() != HERE.resolve():
        raise ValueError("outputs must be written in this experiment's isolated directory")
    generated_names = (
        "candidate_normalizer_inputs.parquet", "candidate_normalizer_manifest.json",
        "candidate_generation_summary.json", "normalizer_only_diagnostics.json",
        "operation_count_diagnostics.csv",
    )
    existing = [name for name in generated_names if (HERE / name).exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite generated artifacts: {existing}")
    if not PREPARED.is_file() or sha256(PREPARED) != PREPARED_SHA256:
        raise ValueError("frozen 8,199-row tuning challenge SHA-256 mismatch")
    if not STRONG_SOURCE.is_file() or sha256(STRONG_SOURCE) != STRONG_SOURCE_SHA256:
        raise ValueError("frozen Strong source candidate SHA-256 mismatch")
    if not PRIOR_A_SOURCE.is_file() or sha256(PRIOR_A_SOURCE) != PRIOR_A_SHA256:
        raise ValueError("frozen reviewed-curated candidate source SHA-256 mismatch")
    if not REVIEWED_MAPPING_SET.is_file() or sha256(REVIEWED_MAPPING_SET) != REVIEWED_MAPPING_SHA256:
        raise ValueError("frozen reviewed mapping-set SHA-256 mismatch")
    if not maximal_path.is_file() or not MAXIMAL_MAPPING_MANIFEST.is_file():
        raise FileNotFoundError("frozen maximal mapping set and manifest are required")
    maximal_manifest = json.loads(MAXIMAL_MAPPING_MANIFEST.read_text(encoding="utf-8"))
    maximal_sha = mapping_payload_sha(maximal_path)
    if maximal_manifest.get("mapping_set_sha256") != maximal_sha:
        raise ValueError("maximal mapping-set hash does not match its freeze manifest")
    if maximal_manifest.get("frozen_before_stage3") is not True:
        raise ValueError("maximal mapping set is not certified frozen before Stage 3")

    source_rows = pl.read_parquet(PREPARED).to_dicts()
    check_source_alignment(source_rows)
    strong_rows = pl.read_parquet(STRONG_SOURCE).filter(pl.col("candidate_name") == cg.STRONG_NAME).to_dicts()
    strong = {str(row["sample_id"]): row["candidate_normalizer_output"] for row in strong_rows}
    if len(strong) != EXPECTED_ROWS or set(strong) != {str(row["sample_id"]) for row in source_rows}:
        raise ValueError("Strong source is incomplete or misaligned")

    prior = pl.read_parquet(PRIOR_A_SOURCE).filter(pl.col("candidate_name") == "candidate_strong_plus_both_curated").to_dicts()
    prior_by_id = {str(row["sample_id"]): row["candidate_normalizer_output"] for row in prior}
    if len(prior_by_id) != EXPECTED_ROWS or set(prior_by_id) != set(strong):
        raise ValueError("previous reviewed-curated candidate rows are incomplete or misaligned")

    reviewed = load_mappings(REVIEWED_MAPPING_SET)
    maximal = load_mappings(maximal_path)
    normalizer_a, _ = make_normalizer(reviewed, "reviewed_curated")

    # Reproduce all A outputs first. Stop immediately on any mismatch.
    outputs_a = []
    a_mismatches = []
    for row in source_rows:
        raw = row["non_normalized_input"]
        reproduced, operations = normalizer_a.normalize_text(raw)
        if reproduced != prior_by_id[str(row["sample_id"])]:
            a_mismatches.append(str(row["sample_id"]))
            if len(a_mismatches) >= 10:
                break
        outputs_a.append((reproduced, operations))
    if a_mismatches or len(outputs_a) != EXPECTED_ROWS:
        raise ValueError(f"Candidate A exact reproduction failed: {len(a_mismatches)} mismatches; stopped before B/C/D")

    normalizer_b = make_existing_curated_normalizer()
    normalizer_c, maximal_keys = make_normalizer(maximal, "maximal_curated")
    normalizer_d, _ = make_normalizer(maximal, "maximal_curated")
    # Avoid clobbering any artifact from an earlier run.
    output_path = output_dir / "candidate_normalizer_inputs.parquet"

    all_candidate_rows: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {}
    maximal_by_key = {item["key"]: item for values in maximal.values() for item in values}
    prior_reviewed_safe_keys = {key for category, values in reviewed.items() for item in values
                                for key in [item["key"]] if (item["key"], item["canonical_form"]) in REVIEWED_SAFE}
    risky_keys = set(maximal_by_key) - prior_reviewed_safe_keys

    for candidate_name, mode, complexity in CANDIDATES:
        normalizer = {"reviewed": normalizer_a, "reviewed_auto_budget": normalizer_b,
                      "maximal": normalizer_c, "maximal_total_budget": normalizer_d}[mode]
        candidate_rows = []
        eligible_by_row = {}
        for index, row in enumerate(source_rows):
            source = _source_row(row)
            raw = source["non_normalized_input"]
            if mode == "reviewed":
                output, operations = outputs_a[index]
                all_operations = operations
            elif mode == "reviewed_auto_budget":
                output, operations, all_operations = select_runtime_operations(raw, normalizer, "automatic_only")
            elif mode == "maximal":
                output, operations = normalizer.normalize_text(raw)
                all_operations = operations
            else:
                output, operations, all_operations = select_runtime_operations(raw, normalizer, "total")

            op_dicts = [op if isinstance(op, dict) else {
                "kind": "curated" if getattr(op, "strategy", "") == "curated_rule" else "automatic",
                "source": str(op.word), "suggestion": str(op.suggestion),
                "start": int(op.start), "end": int(op.end), "confidence": None,
            } for op in operations]
            eligible_dicts = [op if isinstance(op, dict) else {
                "kind": "curated" if getattr(op, "strategy", "") == "curated_rule" else "automatic",
                "source": str(op.word), "suggestion": str(op.suggestion),
                "start": int(op.start), "end": int(op.end), "confidence": None,
            } for op in all_operations]
            automatic_count = sum(op["kind"] == "automatic" for op in op_dicts)
            curated_count = sum(op["kind"] == "curated" for op in op_dicts)
            total_eligible = len(eligible_dicts)
            eligible_auto = sum(op["kind"] == "automatic" for op in eligible_dicts)
            eligible_by_row[str(source["sample_id"])] = {
                "eligible_total": total_eligible,
                "eligible_automatic": eligible_auto,
                "selected": op_dicts,
                "all": eligible_dicts,
            }
            hit_mapping_keys = []
            for op in eligible_dicts:
                if op["kind"] == "curated":
                    key = cg.gc._curated_form_key(op["source"])
                    if key in maximal_keys:
                        hit_mapping_keys.append(key)
            candidate_rows.append({
                **source,
                "candidate_name": candidate_name,
                "candidate_complexity": complexity,
                "candidate_config_json": stable_json({
                    "confidence_min_dld_margin": STRONG_MARGIN,
                    "curated_mapping_set": "reviewed" if mode == "reviewed" else "existing_only" if mode == "reviewed_auto_budget" else "maximal",
                    "budget": "automatic_only_one" if mode == "reviewed_auto_budget" else "total_one" if mode == "maximal_total_budget" else "unbudgeted",
                    "selection_order": "exact_curated_then_automatic_confidence_then_start_offset" if mode == "maximal_total_budget" else "automatic_confidence_then_start_offset" if mode == "reviewed_auto_budget" else "none",
                }),
                "candidate_normalizer_output": output,
                "candidate_normalization_operation_count": len(op_dicts),
                "candidate_curated_operation_count": curated_count,
                "candidate_automatic_operation_count": automatic_count,
                "candidate_changed_token_count": changed_source_token_count(op_dicts),
                "candidate_operation_trace_json": stable_json(op_dicts),
                "candidate_maximal_mapping_set_sha256": maximal_sha if mode in ("maximal", "maximal_total_budget") else None,
            })
            eligible_by_row[str(source["sample_id"])]["maximal_mapping_keys"] = hit_mapping_keys
        if len(candidate_rows) != EXPECTED_ROWS:
            raise ValueError(f"{candidate_name} generated {len(candidate_rows)} rows")
        if candidate_name == CANDIDATES[0][0] and any(
            item["candidate_normalizer_output"] != prior_by_id[str(item["sample_id"])]
            for item in candidate_rows
        ):
            raise ValueError("Candidate A changed after successful initial reproduction")
        all_candidate_rows.extend(candidate_rows)
        diagnostics[candidate_name] = eligible_by_row

    if len(all_candidate_rows) != EXPECTED_ROWS * 4:
        raise ValueError("candidate artifact row total must be exactly 32,796")
    validate_rows(all_candidate_rows, source_rows)
    frame = pl.DataFrame(all_candidate_rows, infer_schema_length=None)
    frame.write_parquet(output_path, compression="zstd", statistics=True, row_group_size=8192)
    artifact_sha = sha256(output_path)
    with tempfile.TemporaryDirectory(prefix="one_shot_candidates_") as tmp:
        repeat = Path(tmp) / output_path.name
        frame.write_parquet(repeat, compression="zstd", statistics=True, row_group_size=8192)
        if sha256(repeat) != artifact_sha:
            raise ValueError("candidate Parquet serialization is not deterministic")

    diagnostic_report = build_diagnostics(all_candidate_rows, diagnostics, maximal_by_key, risky_keys)
    diag_path = HERE / "normalizer_only_diagnostics.json"
    diag_path.write_text(json.dumps(diagnostic_report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    operation_csv = HERE / "operation_count_diagnostics.csv"
    write_operation_csv(diagnostic_report["operation_count_distribution"], operation_csv)

    sample_ids = [str(row["sample_id"]) for row in source_rows]
    order_hash = hashlib.sha256("".join(value + "\n" for value in sample_ids).encode()).hexdigest()
    manifest = {
        "status": "LOCAL_CANDIDATE_INPUTS_FROZEN",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
        "candidate_order": [name for name, _mode, _complexity in CANDIDATES],
        "candidate_names": [name for name, _mode, _complexity in CANDIDATES],
        "candidate_count": 4,
        "rows_per_candidate": EXPECTED_ROWS,
        "candidate_artifact_rows": len(all_candidate_rows),
        "candidate_artifact_path": str(output_path.resolve()),
        "candidate_output_sha256": artifact_sha,
        "candidate_artifact_sha256": artifact_sha,
        "sample_id_order_sha256": order_hash,
        "input_challenge_sha256": PREPARED_SHA256,
        "input_prepared_challenge_sha256": PREPARED_SHA256,
        "source_dataset_sha256": cg.EXPECTED_SOURCE_DATASET_SHA256,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "candidate_model_input_field": "candidate_normalizer_output",
        "candidate_targets_are_model_input": False,
        "normalized_reference_is_scoring_only": True,
        "gec_inference_performed_locally": False,
        "normalizer_invoked_in_colab": False,
        "normalizer_source_sha256": sha256(NORMALIZER),
        "generator_script_sha256": sha256(Path(__file__).resolve()),
        "reviewed_mapping_set_sha256": mapping_payload_sha(REVIEWED_MAPPING_SET),
        "maximal_mapping_set_sha256": maximal_sha,
        "maximal_mapping_label": "MAXIMAL_CURATED_TUNING_UPPER_BOUND",
        "budget_candidate_label": "CHALLENGE_STRUCTURE_AWARE_TUNING",
        "candidate_complexities": {name: complexity for name, _mode, complexity in CANDIDATES},
        "candidate_a_exact_reproduction": {"rows": EXPECTED_ROWS, "mismatches": 0, "reference_artifact_sha256": PRIOR_A_SHA256},
        "selection_algorithm_frozen_before_stage3": True,
        "selection_algorithm": {
            "B": "enumerate eligible automatic Strong corrections only; rank by best DLD ascending, no runner-up first then DLD margin descending, candidate count ascending, best rule weight descending, start/end offsets ascending, case-folded source/suggestion; keep one; curated mappings continue normally",
            "D": "enumerate eligible curated and automatic Strong corrections; exact curated mapping first, then automatic confidence order defined for B, then stable source position; keep one total operation",
            "runtime_selector_parameters": ["raw_sentence_text", "normalizer_resources", "budget_kind"],
            "gold_inputs_to_selector": [],
        },
        "test_v2_accessed": False,
        "output_files": {
            output_path.name: {"sha256": artifact_sha, "rows": len(all_candidate_rows)},
            diag_path.name: {"sha256": sha256(diag_path), "rows": None},
            operation_csv.name: {"sha256": sha256(operation_csv), "rows": diagnostic_report["operation_count_distribution_rows"]},
        },
    }
    manifest_path = HERE / "candidate_normalizer_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "status": manifest["status"], "candidate_rows": len(all_candidate_rows),
        "candidate_artifact_path": str(output_path.resolve()), "candidate_artifact_sha256": artifact_sha,
        "candidate_a_exact_reproduction": manifest["candidate_a_exact_reproduction"],
        "maximal_mapping_set_sha256": maximal_sha,
    }
    (HERE / "candidate_generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def validate_rows(rows: list[dict[str, Any]], source_rows: list[dict[str, Any]]) -> None:
    expected_names = [name for name, _mode, _complexity in CANDIDATES]
    if len(rows) != len(expected_names) * EXPECTED_ROWS:
        raise ValueError("candidate output row total mismatch")
    seen = set()
    for index, name in enumerate(expected_names):
        block = rows[index * EXPECTED_ROWS:(index + 1) * EXPECTED_ROWS]
        if len(block) != EXPECTED_ROWS:
            raise ValueError(f"candidate row count mismatch for {name}")
        if [row["candidate_name"] for row in block] != [name] * EXPECTED_ROWS:
            raise ValueError(f"candidate block order mismatch for {name}")
        for source, output in zip(source_rows, block):
            key = (name, str(output["sample_id"]))
            if key in seen:
                raise ValueError(f"duplicate candidate/sample key: {key}")
            seen.add(key)
            for field in ("sample_id", "canonical_test_row_id", "primary_noise_type", "non_normalized_input", "grammar_target"):
                if str(output.get(field)) != str(source.get(field)):
                    raise ValueError(f"{field} differs for {name}/{output.get('sample_id')}")
            if not isinstance(output.get("candidate_normalizer_output"), str):
                raise ValueError(f"missing normalized output for {name}/{output.get('sample_id')}")
            if name == CANDIDATES[1][0] and output["candidate_automatic_operation_count"] > 1:
                raise ValueError(f"B exceeded one automatic operation for {output['sample_id']}")
            if name == CANDIDATES[3][0] and output["candidate_normalization_operation_count"] > 1:
                raise ValueError(f"D exceeded one total operation for {output['sample_id']}")


def build_diagnostics(rows, candidate_detail, maximal_by_key, risky_keys):
    by_candidate = defaultdict(list)
    for row in rows:
        by_candidate[row["candidate_name"]].append(row)
    op_distribution = []
    summaries = {}
    for candidate, _mode, _complexity in CANDIDATES:
        group = by_candidate[candidate]
        counts = Counter(int(row["candidate_normalization_operation_count"]) for row in group)
        curated_ops = sum(int(row["candidate_curated_operation_count"]) for row in group)
        automatic_ops = sum(int(row["candidate_automatic_operation_count"]) for row in group)
        by_noise = {}
        for noise_type in sorted({row["primary_noise_type"] for row in group}):
            subset = [row for row in group if row["primary_noise_type"] == noise_type]
            by_noise[noise_type] = {
                "rows": len(subset),
                "operations": sum(int(row["candidate_normalization_operation_count"]) for row in subset),
                "curated_operations": sum(int(row["candidate_curated_operation_count"]) for row in subset),
                "automatic_operations": sum(int(row["candidate_automatic_operation_count"]) for row in subset),
            }
        op_distribution.extend({"candidate_name": candidate, "operation_count": count, "sentences": n}
                               for count, n in sorted(counts.items()))
        summaries[candidate] = {
            "rows": len(group),
            "zero_operations": counts.get(0, 0),
            "exactly_one_operation": counts.get(1, 0),
            "more_than_one_operation": sum(n for count, n in counts.items() if count > 1),
            "curated_operations": curated_ops,
            "automatic_operations": automatic_ops,
            "changed_sentences": sum(row["candidate_normalizer_output"] != row["non_normalized_input"] for row in group),
            "changed_tokens": sum(int(row["candidate_changed_token_count"]) for row in group),
            "operation_count_distribution": dict(sorted(counts.items())),
            "by_noise_type": by_noise,
        }
    bdetail = candidate_detail[CANDIDATES[1][0]]
    b_multi = [entry for entry in bdetail.values() if entry["eligible_automatic"] > 1]
    b_selected = [op["confidence"] for entry in bdetail.values() for op in entry["selected"] if op["kind"] == "automatic"]
    ddetail = candidate_detail[CANDIDATES[3][0]]
    d_multi = [entry for entry in ddetail.values() if entry["eligible_total"] > 1]
    curated_beat = automatic_beat = 0
    d_selected = []
    for entry in ddetail.values():
        selected = entry["selected"]
        eligible = entry["all"]
        if selected:
            d_selected.extend(op["confidence"] for op in selected if op["kind"] == "automatic")
            if selected[0]["kind"] == "curated" and any(op["kind"] == "automatic" for op in eligible):
                curated_beat += 1
            elif selected[0]["kind"] == "automatic" and any(op["kind"] == "curated" for op in eligible):
                automatic_beat += 1
    chits = Counter(key for entry in candidate_detail[CANDIDATES[2][0]].values() for key in entry["maximal_mapping_keys"])
    reviewed_hits = sum(count for key, count in chits.items() if key in prior_reviewed_safe_keys_from_manifest())
    risky_hits = sum(count for key, count in chits.items() if key in risky_keys)
    return {
        "scope": "normalizer_only_pre_stage3",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
        "candidate_summaries": summaries,
        "operation_count_distribution": op_distribution,
        "operation_count_distribution_rows": len(op_distribution),
        "B": {
            "sentences_with_more_than_one_eligible_automatic": len(b_multi),
            "suppressed_automatic_corrections": sum(entry["eligible_automatic"] for entry in bdetail.values()) - len(b_selected),
            "selected_automatic_confidence_distribution": confidence_distribution(b_selected),
        },
        "D": {
            "sentences_with_more_than_one_total_eligible_operation": len(d_multi),
            "curated_beat_automatic": curated_beat,
            "automatic_beat_curated": automatic_beat,
            "suppressed_total_operations": sum(entry["eligible_total"] for entry in ddetail.values()) - sum(bool(entry["selected"]) for entry in ddetail.values()),
            "selected_automatic_confidence_distribution": confidence_distribution(d_selected),
        },
        "C": {
            "maximal_mapping_hits": sum(chits.values()),
            "hits_from_previously_reviewed_safe_mappings": reviewed_hits,
            "hits_from_previously_rejected_or_risky_mappings": risky_hits,
            "mapping_hit_counts": dict(sorted(chits.items())),
        },
    }


def prior_reviewed_safe_keys_from_manifest():
    reviewed = load_mappings(REVIEWED_MAPPING_SET)
    return {item["key"] for values in reviewed.values() for item in values
            if (item["key"], item["canonical_form"]) in REVIEWED_SAFE}


def confidence_distribution(values):
    bins = Counter(f"dld={item['best_dld']};margin={'none' if item['margin'] is None else item['margin']}" for item in values)
    return dict(sorted(bins.items()))


def write_operation_csv(rows, path: Path):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["candidate_name", "operation_count", "sentences"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--maximal-mapping-set", type=Path, default=MAXIMAL_MAPPING_SET)
    args = parser.parse_args()
    print(json.dumps(generate(args.output_dir, args.maximal_mapping_set), indent=2))


if __name__ == "__main__":
    main()
