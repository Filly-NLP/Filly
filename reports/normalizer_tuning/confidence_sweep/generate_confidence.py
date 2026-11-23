"""Diagnose and freeze deterministic confidence/abstention candidates.

This tool only runs the local normalizer. It never runs Stage 3. The 8,199
synthetic rows are a tuning set and every output is labeled accordingly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import polars as pl

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BACKEND = REPO / "backend"
GEC_SOURCE = REPO.parent / "Grammar-Error-Correction" / "src"
for _path in (BACKEND, GEC_SOURCE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from app.services.normalizer import FilipinoNormalizer, _curated_form_key, _protected_spans
from filly_gec.evaluation.edit_metrics import _final_output_edit_sets, _prf, final_output_edit_counts

PREPARED = REPO / "reports/mock_defense_colab_eval_20261119/input/normalizer_outputs.parquet"
EXPECTED_INPUT_SHA256 = "29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f"
EXPECTED_SOURCE_DATASET_SHA256 = "c9b984f0e986907a6dc0c993a75bc28a2f63238a18d2fcae68416ffc8330ce91"
EXPECTED_ROWS = 8199
CHECKPOINT = Path(r"C:\Users\admin\Downloads\epoch_002.pt")
EXPECTED_CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
OLD_CANDIDATES = HERE.parent / "challenge_8199_tuning/candidate_normalizer_inputs.parquet"
OLD_CANDIDATE_MANIFEST = HERE.parent / "challenge_8199_tuning/candidate_normalizer_manifest.json"
EXPECTED_OLD_CANDIDATE_SHA256 = "99a92c4a1199ed496cda7559c0e5f9adaaf2ac460cd576a9cf17d1bc26b147db"
EXPECTED_OLD_MANIFEST_SHA256 = "e7772ba61032f5f29f4796b33672284afef00ac2e184f615c7e2861e9d090ca5"
OLD_GEC_OUTPUTS = HERE.parent / "challenge_8199_tuning/colab_results_analysis/results/candidate_gec_outputs.parquet"
OLD_GEC_MANIFEST = HERE.parent / "challenge_8199_tuning/colab_results_analysis/results/candidate_gec_inference_manifest.json"
EXPECTED_OLD_GEC_OUTPUT_SHA256 = "1ffbf51096560a36c79609bea65eac04bef8ed0719bd91b3421be438085bd42b"
EXPECTED_NORMALIZER_ARTIFACTS = {
    "rules.json": "90a255b552f86a5a12d5f1651213d85e903573d3b32147a9a987adabd3f26138",
    "vocabulary.txt": "31a2d2af1e0bff834778bffbdd297ad416ee6770056c1a992dc942b57f31b58c",
    "metadata.json": "b4deb23d50755ca5fd11bb9972414e4d9812b5ee36cff4a16668502c30aa4b71",
    "curated_mappings.json": "e93b86277d628765b4a3afd55220cf9535bdbb5cca9a87b145b2593d54bd608f",
}
BASE_CONFIG = {
    "max_edit_distance": 2,
    "minimum_token_length_for_dld2": 5,
    "use_curated_mappings": True,
}
# Each integer is an observed minimum DLD separation, never a probability.
DEFAULT_MARGIN_THRESHOLDS = (1, 2, 3)
NOISE_TYPES = ("SLANG", "ABBREVIATION", "SPELLING_VARIATION")
TOKEN_LENGTH_BINS = ((1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 4, "4"), (5, 10**9, "5+"))
REQUIRED_INPUT_COLUMNS = {
    "sample_id", "canonical_test_row_id", "primary_noise_type", "non_normalized_input",
    "grammar_target", "normalized_reference", "normalizer_output",
}
OUTPUT_METADATA_COLUMNS = (
    "normalized_reference", "expected_gec_tags_json", "gold_gec_edits_json",
    "gold_normalization_edits_json", "gec_edit_spans_json", "gec_edit_count",
    "gec_tag_derivation", "parent_geg_tag", "parent_geg_tags_json",
    "parent_correction_tags_json", "parent_error_families_json",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sample_id_hash(sample_ids: list[str]) -> str:
    return hashlib.sha256("".join(f"{value}\n" for value in sample_ids).encode("utf-8")).hexdigest()


def validate_source_rows(rows: list[dict[str, Any]]) -> None:
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} prepared rows, found {len(rows)}")
    if not rows:
        raise ValueError("Prepared challenge is empty")
    missing = REQUIRED_INPUT_COLUMNS - set(rows[0])
    if missing:
        raise ValueError(f"Prepared challenge is missing fields: {sorted(missing)}")
    ids = [str(row["sample_id"]) for row in rows]
    canonical = [str(row["canonical_test_row_id"]) for row in rows]
    if any(not value for value in ids + canonical) or len(set(ids)) != len(rows) or len(set(canonical)) != len(rows):
        raise ValueError("sample_id and canonical_test_row_id must each be nonempty and unique")
    for key in ("primary_noise_type", "non_normalized_input", "grammar_target", "normalized_reference"):
        if any(not isinstance(row.get(key), str) for row in rows):
            raise ValueError(f"Prepared field {key} must be a non-missing string")


def candidate_definitions(margins: tuple[int, ...] = DEFAULT_MARGIN_THRESHOLDS) -> list[dict[str, Any]]:
    if len(margins) != 3 or any(type(value) is not int or value < 1 for value in margins):
        raise ValueError("Provide exactly three positive integer margin thresholds")
    if tuple(sorted(set(margins))) != margins:
        raise ValueError("Margin thresholds must be strictly increasing")
    names = ("candidate_confidence_weak", "candidate_confidence_moderate", "candidate_confidence_strong")
    definitions = [{
        "candidate_name": "candidate_anchor_short_lt5_ed1",
        "candidate_complexity": 0,
        "configuration": {**BASE_CONFIG, "confidence_min_dld_margin": None},
    }]
    for complexity, (name, margin) in enumerate(zip(names, margins), start=1):
        definitions.append({
            "candidate_name": name,
            "candidate_complexity": complexity,
            "configuration": {**BASE_CONFIG, "confidence_min_dld_margin": margin},
        })
    return definitions


def anchor_diagnostic_definition() -> dict[str, Any]:
    return {
        "candidate_name": "candidate_anchor_short_lt5_ed1",
        "candidate_complexity": 0,
        "configuration": {**BASE_CONFIG, "confidence_min_dld_margin": None},
    }


def curated_hit_count(text: str, normalizer: FilipinoNormalizer) -> int:
    pattern = normalizer._curated_pattern
    if pattern is None or not normalizer.use_curated_mappings:
        return 0
    protected = _protected_spans(text)
    hits = 0
    for match in pattern.finditer(text):
        start, end = match.span()
        if any(start < b and end > a for a, b in protected):
            continue
        if _curated_form_key(match.group()) in normalizer.curated_mappings:
            hits += 1
    return hits


def old_anchor_outputs() -> dict[str, str]:
    if sha256_file(OLD_CANDIDATES) != EXPECTED_OLD_CANDIDATE_SHA256:
        raise ValueError("Existing four-candidate artifact SHA-256 mismatch")
    df = pl.read_parquet(OLD_CANDIDATES).filter(pl.col("candidate_name") == "candidate_short_lt5_ed1")
    if df.height != EXPECTED_ROWS or df["sample_id"].n_unique() != EXPECTED_ROWS:
        raise ValueError("Existing anchor candidate is missing rows or has duplicate sample IDs")
    return {str(row["sample_id"]): str(row["candidate_normalizer_output"]) for row in df.select("sample_id", "candidate_normalizer_output").to_dicts()}


def attach_downstream_outcomes(events: list[dict[str, Any]], source_rows: list[dict[str, Any]]) -> None:
    """Attach sentence-level anchor outcomes to diagnostic events; this is association only."""
    if sha256_file(OLD_GEC_OUTPUTS) != EXPECTED_OLD_GEC_OUTPUT_SHA256:
        raise ValueError("Existing Stage 3 output SHA-256 mismatch")
    manifest = json.loads(OLD_GEC_MANIFEST.read_text(encoding="utf-8"))
    if (manifest.get("status") != "CANDIDATE_INFERENCE_COMPLETE"
            or manifest.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256
            or manifest.get("candidate_artifact_sha256") != EXPECTED_OLD_CANDIDATE_SHA256
            or manifest.get("challenge_sha256") != EXPECTED_INPUT_SHA256
            or manifest.get("normalizer_invoked") is not False):
        raise ValueError("Existing Stage 3 output manifest provenance mismatch")
    prediction_rows = pl.read_parquet(OLD_GEC_OUTPUTS).filter(pl.col("candidate_name") == "candidate_short_lt5_ed1").to_dicts()
    predictions = {str(row["sample_id"]): row for row in prediction_rows}
    if len(predictions) != EXPECTED_ROWS or any(not row.get("candidate_gec_output") for row in predictions.values()):
        raise ValueError("Historical anchor predictions are incomplete or ambiguous")
    frozen_anchor = old_anchor_outputs()
    outcomes = {}
    for source in source_rows:
        prediction = predictions[str(source["sample_id"])]
        if prediction.get("candidate_normalizer_output") != frozen_anchor[str(source["sample_id"])]:
            raise ValueError("Historical Stage 3 prediction is attached to a different normalized input")
        if prediction.get("candidate_gec_error"):
            raise ValueError("Historical anchor prediction contains an error")
        counts = final_output_edit_counts(source["non_normalized_input"], source["grammar_target"], prediction["candidate_gec_output"])
        before = counts["gold_edit_count"]
        after = sum(_final_output_edit_sets(prediction["candidate_gec_output"], source["grammar_target"]).values())
        outcome = "improved" if after < before else "deteriorated" if after > before else "unchanged"
        outcomes[str(source["sample_id"])] = (outcome, before, after)
    for event in events:
        outcome, before, after = outcomes[event["sample_id"]]
        event["downstream_sentence_outcome"] = outcome
        event["downstream_e_before"] = before
        event["downstream_e_after"] = after


def _make_normalizer(config: dict[str, Any], diagnostic_callback: Callable[[dict[str, object]], None]):
    return FilipinoNormalizer(**config, diagnostic_callback=diagnostic_callback)


def run_candidate(
    source_rows: list[dict[str, Any]],
    definition: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    candidate = definition["candidate_name"]
    complexity = int(definition["candidate_complexity"])
    config = definition["configuration"]
    events: list[dict[str, Any]] = []
    current_sample: dict[str, Any] = {}

    def callback(payload: dict[str, object]) -> None:
        ranked = payload.get("ranked_candidates", [])
        top = ranked[:2] if isinstance(ranked, list) else []
        events.append({
            **{key: value for key, value in payload.items() if key != "ranked_candidates"},
            "best_rule_weight": top[0].get("rule_weight") if top else None,
            "runner_up_rule_weight": top[1].get("rule_weight") if len(top) > 1 else None,
            "top_two_candidates_json": stable_json(top),
            "sample_id": str(current_sample["sample_id"]),
            "primary_noise_type": current_sample["primary_noise_type"],
            "candidate_name": candidate,
            "candidate_complexity": complexity,
        })

    normalizer = _make_normalizer(config, callback)
    output_rows: list[dict[str, Any]] = []
    curated_hits = curated_changed = changed_sentences = changed_tokens = 0
    for source in source_rows:
        current_sample = source
        raw = source["non_normalized_input"]
        normalized, changes = normalizer.normalize_text(raw)
        curated_hits += curated_hit_count(raw, normalizer)
        curated_changed += sum(getattr(change, "strategy", "") == "curated_rule" for change in changes)
        automatic_changed = sum(getattr(change, "strategy", "") == "ngram_dld" for change in changes)
        changed_tokens += automatic_changed + sum(getattr(change, "strategy", "") == "curated_rule" for change in changes)
        changed_sentences += normalized != raw
        record = {
            "sample_id": source["sample_id"],
            "canonical_test_row_id": source["canonical_test_row_id"],
            "primary_noise_type": source["primary_noise_type"],
            "non_normalized_input": raw,
            "grammar_target": source["grammar_target"],
            "candidate_name": candidate,
            "candidate_complexity": complexity,
            "candidate_config_json": stable_json(config),
            "candidate_normalizer_output": normalized,
        }
        for key in OUTPUT_METADATA_COLUMNS:
            if key in source:
                record[key] = source[key]
        output_rows.append(record)
    counts = {
        "automatic_attempts": len(events),
        "accepted_automatic_corrections": sum(bool(event["eligible"]) for event in events),
        "confidence_abstentions": sum(event["decision_reason"] == "confidence_margin" for event in events),
        "anchor_gate_abstentions": sum(event["decision_reason"] == "short_lt5_ed1" for event in events),
        "tied_candidate_abstentions": sum(event["decision_reason"] == "confidence_margin" and event["best_tied"] for event in events),
        "single_candidate_cases": sum(event["candidate_count"] == 1 for event in events),
        "no_viable_candidate_cases": sum(event["decision_reason"] == "no_viable_candidates" for event in events),
        "no_best_candidate_cases": sum(event.get("best_candidate") is None for event in events),
        "curated_mapping_hits": curated_hits,
        "changed_curated_mapping_hits": curated_changed,
        "changed_tokens": changed_tokens,
        "changed_sentences": changed_sentences,
    }
    return output_rows, events, counts


def validate_long_form(rows: list[dict[str, Any]], source_rows: list[dict[str, Any]], definitions: list[dict[str, Any]]) -> None:
    expected_ids = [str(row["sample_id"]) for row in source_rows]
    if len(rows) != EXPECTED_ROWS * len(definitions):
        raise ValueError("Frozen output has the wrong row count")
    seen: set[tuple[str, str]] = set()
    for i, definition in enumerate(definitions):
        candidate = definition["candidate_name"]
        block = rows[i * EXPECTED_ROWS:(i + 1) * EXPECTED_ROWS]
        if [str(row["candidate_name"]) for row in block] != [candidate] * EXPECTED_ROWS:
            raise ValueError(f"Candidate block order changed for {candidate}")
        if [str(row["sample_id"]) for row in block] != expected_ids:
            raise ValueError(f"Sample IDs changed for {candidate}")
        for source, item in zip(source_rows, block):
            key = (candidate, str(item["sample_id"]))
            if key in seen:
                raise ValueError(f"Duplicate candidate/sample key: {key}")
            seen.add(key)
            for field in ("canonical_test_row_id", "primary_noise_type", "non_normalized_input", "grammar_target"):
                if item[field] != source[field]:
                    raise ValueError(f"{field} changed for {candidate}/{item['sample_id']}")
            if not isinstance(item.get("candidate_normalizer_output"), str):
                raise ValueError(f"Missing normalizer output for {candidate}/{item['sample_id']}")


def _length_bin(length: int) -> str:
    for low, high, label in TOKEN_LENGTH_BINS:
        if low <= length <= high:
            return label
    return "other"


def _margin_bucket(event: dict[str, Any]) -> str:
    if event.get("best_candidate") is None:
        return "no_best_candidate"
    if event.get("runner_up_candidate") is None:
        return "single_candidate"
    margin = event.get("dld_margin")
    if margin is None:
        return "missing_margin"
    return "0" if margin == 0 else "1" if margin == 1 else "2" if margin == 2 else "3+"


def summarize_events(events: list[dict[str, Any]], source_rows: list[dict[str, Any]], definitions: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    summary: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    margin_groups: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    by_candidate = {item["candidate_name"]: [] for item in definitions}
    for event in events:
        candidate = str(event["candidate_name"])
        by_candidate[candidate].append(event)
        grouped[(candidate, "noise_type", str(event["primary_noise_type"]))]["attempts"] += 1
        grouped[(candidate, "token_length", _length_bin(int(event["token_length"])))]["attempts"] += 1
        if event["eligible"]:
            grouped[(candidate, "noise_type", str(event["primary_noise_type"]))]["accepted_automatic_corrections"] += 1
            grouped[(candidate, "token_length", _length_bin(int(event["token_length"])))]["accepted_automatic_corrections"] += 1
        if event["decision_reason"] == "confidence_margin":
            grouped[(candidate, "noise_type", str(event["primary_noise_type"]))]["confidence_abstentions"] += 1
            grouped[(candidate, "token_length", _length_bin(int(event["token_length"])))]["confidence_abstentions"] += 1
            if event["best_tied"]:
                grouped[(candidate, "noise_type", str(event["primary_noise_type"]))]["tied_confidence_abstentions"] += 1
                grouped[(candidate, "token_length", _length_bin(int(event["token_length"])))]["tied_confidence_abstentions"] += 1
        margin_label = _margin_bucket(event)
        margin_groups[(candidate, margin_label)]["attempts"] += 1
        if event["eligible"]:
            margin_groups[(candidate, margin_label)]["accepted_automatic_corrections"] += 1
        if event.get("downstream_sentence_outcome"):
            margin_groups[(candidate, margin_label)][f"sentence_{event['downstream_sentence_outcome']}"] += 1
    for definition in definitions:
        name = definition["candidate_name"]
        values = by_candidate[name]
        best = [int(item["best_dld"]) for item in values if item.get("best_dld") is not None]
        runner = [int(item["runner_up_dld"]) for item in values if item.get("runner_up_dld") is not None]
        margins = [int(item["dld_margin"]) for item in values if item.get("dld_margin") is not None]
        summary.append({
            "candidate_name": name,
            "candidate_complexity": definition["candidate_complexity"],
            "automatic_attempts": len(values),
            "accepted_automatic_corrections": sum(bool(item["eligible"]) for item in values),
            "confidence_abstentions": sum(item["decision_reason"] == "confidence_margin" for item in values),
            "tied_best_attempts": sum(bool(item["best_tied"]) for item in values),
            "single_candidate_cases": sum(item["candidate_count"] == 1 for item in values),
            "no_best_candidate_attempts": sum(item.get("best_candidate") is None for item in values),
            "candidate_count_distribution_json": stable_json(dict(sorted(Counter(int(item["candidate_count"]) for item in values).items()))),
            "best_dld_distribution_json": stable_json(dict(sorted(Counter(best).items()))),
            "runner_up_dld_distribution_json": stable_json(dict(sorted(Counter(runner).items()))),
            "dld_margin_distribution_json": stable_json(dict(sorted(Counter(margins).items()))),
            "best_dld_mean": statistics.mean(best) if best else None,
            "best_dld_median": statistics.median(best) if best else None,
            "margin_mean_when_available": statistics.mean(margins) if margins else None,
        })
    group_rows = [
        {"candidate_name": key[0], "group_type": key[1], "group_value": key[2], **dict(counts)}
        for key, counts in sorted(grouped.items())
    ]
    margin_rows = [
        {"candidate_name": key[0], "dld_margin_bucket": key[1], **dict(counts)}
        for key, counts in sorted(margin_groups.items())
    ]
    return summary, group_rows, margin_rows


def downstream_event_associations(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for event in events:
        if not event.get("downstream_sentence_outcome"):
            continue
        bucket = _margin_bucket(event)
        key = (str(event["candidate_name"]), bucket)
        counts[key]["diagnostic_token_attempts_cooccurring_with_sentence_outcome"] += 1
        counts[key][str(event["downstream_sentence_outcome"])] += 1
    return [
        {"candidate_name": key[0], "dld_margin_bucket": key[1], **dict(value),
         "interpretation": "sentence-level association only; no token-level causality inferred"}
        for key, value in sorted(counts.items())
    ]


def normalizer_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        result = final_output_edit_counts(row["non_normalized_input"], row["normalized_reference"], row["candidate_normalizer_output"])
        before = result["gold_edit_count"]
        after = sum(_final_output_edit_sets(row["candidate_normalizer_output"], row["normalized_reference"]).values())
        grouped["OVERALL"].append({**result, "e_before": before, "e_after": after, "exact": row["candidate_normalizer_output"] == row["normalized_reference"]})
        grouped[str(row["primary_noise_type"])].append({**result, "e_before": before, "e_after": after, "exact": row["candidate_normalizer_output"] == row["normalized_reference"]})
    output = []
    for noise, values in sorted(grouped.items()):
        tp, fp, fn = (sum(item[key] for item in values) for key in ("tp", "fp", "fn"))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f05 = float(_prf(tp, fp, fn, beta=0.5)["f0_5"])
        before, after = sum(item["e_before"] for item in values), sum(item["e_after"] for item in values)
        output.append({
            "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING_NORMALIZER_ONLY",
            "candidate_name": rows[0]["candidate_name"],
            "noise_type": noise, "support": len(values), "TP": tp, "FP": fp, "FN": fn,
            "Precision": p, "Recall": r, "F0.5": f05,
            "E_before": before, "E_after": after,
            "ERR_percent": (before - after) / before * 100 if before else None,
            "sentence_exact_count": sum(item["exact"] for item in values),
            "sentence_exact_rate": sum(item["exact"] for item in values) / len(values),
            "source_field": "non_normalized_input", "target_field": "normalized_reference",
        })
    return output


def verify_upstream() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    if sha256_file(PREPARED) != EXPECTED_INPUT_SHA256:
        raise ValueError("Prepared 8,199-row challenge SHA-256 mismatch")
    if sha256_file(OLD_CANDIDATES) != EXPECTED_OLD_CANDIDATE_SHA256:
        raise ValueError("Historical four-candidate artifact SHA-256 mismatch")
    if sha256_file(OLD_CANDIDATE_MANIFEST) != EXPECTED_OLD_MANIFEST_SHA256:
        raise ValueError("Historical candidate manifest SHA-256 mismatch")
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Definitive Stage 3 checkpoint SHA-256 mismatch")
    old_manifest = json.loads(OLD_CANDIDATE_MANIFEST.read_text(encoding="utf-8"))
    if old_manifest.get("source_dataset_sha256") != EXPECTED_SOURCE_DATASET_SHA256:
        raise ValueError("Historical challenge source dataset hash differs from the recorded source")
    if old_manifest.get("input_prepared_challenge_sha256") != EXPECTED_INPUT_SHA256:
        raise ValueError("Historical manifest points to a different prepared challenge")
    artifact_dir = BACKEND / "artifacts/normalizer"
    artifact_hashes = {name: sha256_file(artifact_dir / name) for name in EXPECTED_NORMALIZER_ARTIFACTS}
    if artifact_hashes != EXPECTED_NORMALIZER_ARTIFACTS:
        raise ValueError("Normalizer artifact hashes differ from the validated anchor provenance")
    frame = pl.read_parquet(PREPARED)
    missing = REQUIRED_INPUT_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Prepared challenge lacks required columns: {sorted(missing)}")
    rows = frame.to_dicts()
    validate_source_rows(rows)
    return rows, old_manifest, artifact_hashes


def create_output_dir(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=False)
    return resolved


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: stable_json(value) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def write_deterministic_parquet(rows: list[dict[str, Any]], destination: Path) -> str:
    frame = pl.DataFrame(rows, infer_schema_length=None)
    frame.write_parquet(destination, compression="zstd", statistics=True, row_group_size=8192)
    first_hash = sha256_file(destination)
    with tempfile.TemporaryDirectory(prefix="filly_confidence_determinism_") as temp:
        second = Path(temp) / "repeat.parquet"
        frame.write_parquet(second, compression="zstd", statistics=True, row_group_size=8192)
        repeat_hash = sha256_file(second)
    if first_hash != repeat_hash:
        raise ValueError(f"Parquet regeneration is nondeterministic: {first_hash} != {repeat_hash}")
    return first_hash


def event_csv_rows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for event in events:
        result.append({key: value for key, value in event.items() if key != "ranked_candidates"})
    return result


def write_diagnostics(
    output_dir: Path,
    rows: list[dict[str, Any]],
    events: list[dict[str, Any]],
    counts: dict[str, int],
    *,
    input_sha: str,
    artifact_hashes: dict[str, str],
) -> dict[str, Any]:
    definition = anchor_diagnostic_definition()
    old = old_anchor_outputs()
    anchor = {str(row["sample_id"]): str(row["candidate_normalizer_output"]) for row in rows}
    mismatch_ids = [sample for sample, output in anchor.items() if old.get(sample) != output]
    if len(anchor) != EXPECTED_ROWS or mismatch_ids:
        raise ValueError(f"Anchor reproduction failed: rows={len(anchor)}, mismatches={len(mismatch_ids)}")
    attach_downstream_outcomes(events, pl.read_parquet(PREPARED).to_dicts())
    summary, groups, margins = summarize_events(events, pl.read_parquet(PREPARED).to_dicts(), [definition])
    eligible = [event for event in events if event["eligible"]]
    projections = []
    for threshold in DEFAULT_MARGIN_THRESHOLDS:
        abstain = sum(event.get("runner_up_dld") is not None and int(event["dld_margin"]) < threshold for event in eligible)
        projections.append({
            "minimum_dld_margin": threshold,
            "anchor_eligible_attempts": len(eligible),
            "projected_confidence_abstentions": abstain,
            "projected_retained_anchor_changes": len(eligible) - abstain,
        })
    parquet_path = output_dir / "anchor_diagnostic_outputs.parquet"
    parquet_hash = write_deterministic_parquet(rows, parquet_path)
    events_path = output_dir / "anchor_attempt_diagnostics.csv"
    groups_path = output_dir / "anchor_diagnostic_groups.csv"
    margins_path = output_dir / "anchor_margin_distribution.csv"
    write_csv(events_path, event_csv_rows(events))
    write_csv(groups_path, groups)
    write_csv(margins_path, margins)
    downstream = downstream_event_associations(events)
    downstream_path = output_dir / "downstream_sentence_associations.csv"
    write_csv(downstream_path, downstream)
    source_hashes = {
        "normalizer.py": sha256_file(BACKEND / "app/services/normalizer.py"),
        "generate_confidence.py": sha256_file(Path(__file__).resolve()),
    }
    manifest = {
        "status": "CONFIDENCE_DIAGNOSTICS_COMPLETE",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
        "challenge_name": "mock_defense_synthetic_challenge_8199",
        "source_dataset_sha256": EXPECTED_SOURCE_DATASET_SHA256,
        "input_prepared_challenge_sha256": input_sha,
        "rows": EXPECTED_ROWS,
        "candidate": definition,
        "candidate_output_sha256": parquet_hash,
        "candidate_artifact_rows": len(rows),
        "anchor_exact_reproduction_rows": EXPECTED_ROWS,
        "anchor_exact_reproduction_mismatches": len(mismatch_ids),
        "sample_id_order_sha256": sample_id_hash([str(row["sample_id"]) for row in pl.read_parquet(PREPARED).to_dicts()]),
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "normalizer_artifact_sha256": artifact_hashes,
        "normalizer_source_sha256": source_hashes,
        "metric_scope": "normalizer feature distributions and sentence-level association only",
        "threshold_projection": projections,
        "counts": counts,
        "output_files": {
            parquet_path.name: {"sha256": parquet_hash, "rows": len(rows)},
            events_path.name: {"sha256": sha256_file(events_path), "rows": len(events)},
            groups_path.name: {"sha256": sha256_file(groups_path), "rows": len(groups)},
            margins_path.name: {"sha256": sha256_file(margins_path), "rows": len(margins)},
            downstream_path.name: {"sha256": sha256_file(downstream_path), "rows": len(downstream)},
        },
    }
    manifest_path = output_dir / "diagnostic_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    report = [
        "# Confidence feature diagnostic",
        "",
        "`PRELIMINARY_SYNTHETIC_TUNING`. This is a tuning-set diagnostic, not independent validation.",
        "Candidate distances describe separation among surviving vocabulary-valid candidates; they are not calibrated probabilities or KEEP scores.",
        "Stage 3 associations below are sentence-level co-occurrences and do not establish token-level causality.",
        "",
        f"Prepared challenge SHA-256: `{input_sha}`.",
        f"Anchor replay: {EXPECTED_ROWS}/{EXPECTED_ROWS}; mismatches: {len(mismatch_ids)}.",
        "",
        "## Observed anchor distribution",
        "",
        "| Item | Count |",
        "|---|---:|",
        f"| Automatic token attempts | {counts['automatic_attempts']} |",
        f"| Anchor accepted automatic corrections | {counts['accepted_automatic_corrections']} |",
        f"| Tied best candidates | {sum(bool(item['best_tied']) for item in events)} |",
        f"| Single candidate | {sum(int(item['candidate_count']) == 1 for item in events)} |",
        f"| No-best / zero-candidate attempts | {sum(item.get('best_candidate') is None for item in events)} |",
        f"| No vocabulary-valid candidate | {counts['no_viable_candidate_cases']} |",
        f"| Curated mapping matches, including identity outputs | {counts['curated_mapping_hits']} |",
        "",
        "### Margin thresholds projected from currently accepted anchor corrections",
        "",
        "| Minimum DLD margin | Additional abstentions | Retained corrections |",
        "|---:|---:|---:|",
    ]
    report += [f"| {item['minimum_dld_margin']} | {item['projected_confidence_abstentions']} | {item['projected_retained_anchor_changes']} |" for item in projections]
    report += ["", "Full per-token features and sentence-level associations are recorded in the CSV outputs.", ""]
    report_path = output_dir / "confidence_diagnostic_report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    return manifest


def run_diagnose(output_dir: Path) -> dict[str, Any]:
    output_dir = create_output_dir(output_dir)
    generator_sha = sha256_file(Path(__file__).resolve())
    normalizer_sha = sha256_file(BACKEND / "app/services/normalizer.py")
    source_rows, _old_manifest, artifact_hashes = verify_upstream()
    rows, events, counts = run_candidate(source_rows, anchor_diagnostic_definition())
    if generator_sha != sha256_file(Path(__file__).resolve()) or normalizer_sha != sha256_file(BACKEND / "app/services/normalizer.py"):
        raise ValueError("Generator or normalizer source changed during the diagnostic pass")
    manifest = write_diagnostics(
        output_dir, rows, events, counts,
        input_sha=sha256_file(PREPARED), artifact_hashes=artifact_hashes,
    )
    return {"status": manifest["status"], "output_dir": str(output_dir), "rows": manifest["candidate_artifact_rows"],
            "attempts": counts["automatic_attempts"], "accepted": counts["accepted_automatic_corrections"],
            "anchor_mismatches": manifest["anchor_exact_reproduction_mismatches"],
            "candidate_artifact_sha256": manifest["candidate_output_sha256"]}


def _validate_diagnostic_baseline(path: Path) -> dict[str, Any]:
    manifest_path = path / "diagnostic_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing prior diagnostic manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "CONFIDENCE_DIAGNOSTICS_COMPLETE" or manifest.get("anchor_exact_reproduction_mismatches") != 0:
        raise ValueError("Prior anchor diagnostic is incomplete or failed anchor reproduction")
    source_rows, _old_manifest, artifact_hashes = verify_upstream()
    if manifest.get("input_prepared_challenge_sha256") != EXPECTED_INPUT_SHA256:
        raise ValueError("Diagnostic used a different prepared tuning challenge")
    if manifest.get("source_dataset_sha256") != EXPECTED_SOURCE_DATASET_SHA256:
        raise ValueError("Diagnostic source dataset provenance differs from the validated manifest")
    if manifest.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Diagnostic checkpoint provenance differs from the definitive Stage 3 checkpoint")
    if manifest.get("normalizer_artifact_sha256") != artifact_hashes:
        raise ValueError("Diagnostic used a different normalizer artifact set")
    current_normalizer_sha = sha256_file(BACKEND / "app/services/normalizer.py")
    current_generator_sha = sha256_file(Path(__file__).resolve())
    if manifest.get("normalizer_source_sha256", {}).get("normalizer.py") != current_normalizer_sha:
        raise ValueError("Diagnostic was generated from a different normalizer implementation")
    if manifest.get("normalizer_source_sha256", {}).get("generate_confidence.py") != current_generator_sha:
        raise ValueError("Diagnostic was generated from an earlier confidence-generator version")
    for name, record in manifest.get("output_files", {}).items():
        output_path = path / name
        if not output_path.is_file() or sha256_file(output_path) != record.get("sha256"):
            raise ValueError(f"Diagnostic output is missing or has a changed hash: {name}")
        if output_path.suffix == ".parquet":
            row_count = pl.read_parquet(output_path).height
        elif output_path.suffix == ".csv":
            with output_path.open("r", encoding="utf-8", newline="") as stream:
                row_count = sum(1 for _ in csv.reader(stream)) - 1
        else:
            row_count = record.get("rows")
        if row_count != record.get("rows"):
            raise ValueError(f"Diagnostic output row count mismatch: {name}")
    anchor_output = pl.read_parquet(path / "anchor_diagnostic_outputs.parquet")
    if anchor_output.height != EXPECTED_ROWS:
        raise ValueError("Diagnostic anchor Parquet has the wrong support")
    current_anchor = {str(row["sample_id"]): row["candidate_normalizer_output"] for row in anchor_output.to_dicts()}
    if current_anchor != old_anchor_outputs():
        raise ValueError("Diagnostic anchor Parquet no longer reproduces the validated anchor")
    if manifest.get("sample_id_order_sha256") != sample_id_hash([str(row["sample_id"]) for row in source_rows]):
        raise ValueError("Diagnostic sample order hash differs from the prepared tuning challenge")
    for threshold in DEFAULT_MARGIN_THRESHOLDS:
        if threshold not in {row["minimum_dld_margin"] for row in manifest.get("threshold_projection", [])}:
            raise ValueError("Candidate thresholds are not represented in the observed diagnostic distribution")
    return manifest


def run_freeze(
    output_dir: Path,
    diagnostic_dir: Path,
    margins: tuple[int, ...],
    verify_against: Path | None = None,
) -> dict[str, Any]:
    output_dir = create_output_dir(output_dir)
    generator_sha = sha256_file(Path(__file__).resolve())
    normalizer_sha = sha256_file(BACKEND / "app/services/normalizer.py")
    diagnostic_manifest = _validate_diagnostic_baseline(diagnostic_dir)
    definitions = candidate_definitions(margins)
    source_rows, _old_manifest, artifact_hashes = verify_upstream()
    all_rows: list[dict[str, Any]] = []
    all_events: list[dict[str, Any]] = []
    counts_by_candidate: dict[str, dict[str, int]] = {}
    for definition in definitions:
        rows, events, counts = run_candidate(source_rows, definition)
        all_rows.extend(rows)
        all_events.extend(events)
        counts_by_candidate[definition["candidate_name"]] = counts
    if generator_sha != sha256_file(Path(__file__).resolve()) or normalizer_sha != sha256_file(BACKEND / "app/services/normalizer.py"):
        raise ValueError("Generator or normalizer source changed during candidate freezing")
    validate_long_form(all_rows, source_rows, definitions)
    previous_anchor = old_anchor_outputs()
    anchor_rows = all_rows[:EXPECTED_ROWS]
    mismatches = sum(previous_anchor[str(row["sample_id"])] != row["candidate_normalizer_output"] for row in anchor_rows)
    if mismatches:
        raise ValueError(f"Anchor mismatch against validated outputs: {mismatches} rows")
    attach_downstream_outcomes(all_events, source_rows)
    summary, groups, margins_summary = summarize_events(all_events, source_rows, definitions)
    normalizer_scores: list[dict[str, Any]] = []
    for definition in definitions:
        candidate_rows = [row for row in all_rows if row["candidate_name"] == definition["candidate_name"]]
        normalizer_scores.extend(normalizer_metrics(candidate_rows))
    parquet_path = output_dir / "candidate_normalizer_inputs.parquet"
    parquet_hash = write_deterministic_parquet(all_rows, parquet_path)
    events_path = output_dir / "confidence_attempt_diagnostics.csv"
    summary_path = output_dir / "confidence_candidate_diagnostics.csv"
    groups_path = output_dir / "confidence_noise_length_diagnostics.csv"
    margins_path = output_dir / "confidence_margin_diagnostics.csv"
    metrics_path = output_dir / "confidence_normalizer_only_metrics.csv"
    write_csv(events_path, event_csv_rows(all_events))
    write_csv(summary_path, summary)
    write_csv(groups_path, groups)
    write_csv(margins_path, margins_summary)
    write_csv(metrics_path, normalizer_scores)
    downstream = downstream_event_associations(all_events)
    downstream_path = output_dir / "confidence_downstream_sentence_associations.csv"
    write_csv(downstream_path, downstream)
    source_hashes = {
        "normalizer.py": sha256_file(BACKEND / "app/services/normalizer.py"),
        "generate_confidence.py": sha256_file(Path(__file__).resolve()),
    }
    output_files = {
        path.name: {"sha256": sha256_file(path), "rows": pl.read_parquet(path).height if path.suffix == ".parquet" else sum(1 for _ in path.open("r", encoding="utf-8")) - 1 if path.suffix == ".csv" else None}
        for path in (parquet_path, events_path, summary_path, groups_path, margins_path, metrics_path, downstream_path)
    }
    manifest = {
        "status": "LOCAL_CANDIDATE_INPUTS_FROZEN",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
        "challenge_name": "mock_defense_synthetic_challenge_8199",
        "source_dataset_sha256": EXPECTED_SOURCE_DATASET_SHA256,
        "input_prepared_challenge_path": "reports/mock_defense_colab_eval_20261119/input/normalizer_outputs.parquet",
        "input_prepared_challenge_sha256": EXPECTED_INPUT_SHA256,
        "expected_input_prepared_challenge_sha256": EXPECTED_INPUT_SHA256,
        "candidate_artifact_path": parquet_path.name,
        "candidate_output_sha256": parquet_hash,
        "candidate_artifact_sha256": parquet_hash,
        "candidate_artifact_rows": len(all_rows),
        "rows_per_candidate": EXPECTED_ROWS,
        "candidate_count": len(definitions),
        "candidate_order": [item["candidate_name"] for item in definitions],
        "candidates": [
            {"name": item["candidate_name"], "configuration": item["configuration"],
             "candidate_complexity": item["candidate_complexity"], "candidate_input_rows": EXPECTED_ROWS}
            for item in definitions
        ],
        "candidate_complexity_column": "candidate_complexity",
        "candidate_complexity_values": {item["candidate_name"]: item["candidate_complexity"] for item in definitions},
        "normalizer_source_sha256": source_hashes,
        "candidate_generation_script_sha256": source_hashes["generate_confidence.py"],
        "normalizer_artifact_sha256": artifact_hashes,
        "checkpoint_path": "epoch_002.pt",
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "sample_id_order_sha256": sample_id_hash([str(row["sample_id"]) for row in source_rows]),
        "sample_id_order_hash_algorithm": "SHA256(UTF-8(sample_id + LF) for each row in order)",
        "long_form_layout": "candidate-major blocks; each block preserves frozen challenge sample_id order",
        "scoring_source_field": "non_normalized_input",
        "candidate_model_input_field": "candidate_normalizer_output",
        "candidate_targets_are_model_input": False,
        "normalized_reference_is_scoring_only": True,
        "gec_inference_performed_locally": False,
        "confidence_feature": "runner_up_dld - best_dld among surviving vocabulary-valid candidates",
        "confidence_is_calibrated_probability": False,
        "no_runner_up_behavior": "accept if all existing DLD and short-token gates pass",
        "curated_mapping_precedence": "curated whole-form mappings bypass the automatic confidence gate",
        "threshold_selection_basis": "observed anchor margin distribution in prior diagnostic manifest",
        "diagnostic_manifest_sha256": sha256_file(diagnostic_dir / "diagnostic_manifest.json"),
        "diagnostic_anchor_eligible_attempts": diagnostic_manifest["counts"]["accepted_automatic_corrections"],
        "candidate_parquet_serialization_repeat_verified": True,
        "candidate_full_regeneration_verified": False,
        "candidate_anchor_reproduction_rows": EXPECTED_ROWS,
        "candidate_anchor_reproduction_mismatches": 0,
        "output_files": output_files,
    }
    manifest_path = output_dir / "candidate_normalizer_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    report = [
        "# Frozen confidence candidate inputs",
        "",
        "Status: `LOCAL_CANDIDATE_INPUTS_FROZEN`.",
        "All measurements use the 8,199-row `PRELIMINARY_SYNTHETIC_TUNING` set. No Stage 3 inference ran locally.",
        "The margin is candidate-distance separation, not a calibrated probability or explicit estimate of KEEP utility.",
        "Curated whole-form mappings bypass the automatic confidence gate. No new spelling or abbreviation mappings were added.",
        "",
        f"Candidate artifact: `{parquet_path.name}`, {len(all_rows)} rows, SHA-256 `{parquet_hash}`.",
        f"Anchor reproduction: {EXPECTED_ROWS}/{EXPECTED_ROWS}, zero mismatches.",
        "",
        "| Candidate | Minimum margin | Complexity | Accepted auto corrections | Confidence abstentions | Changed sentences | Changed tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in definitions:
        candidate = item["candidate_name"]
        threshold = item["configuration"]["confidence_min_dld_margin"]
        counts = counts_by_candidate[candidate]
        report.append(f"| `{candidate}` | {threshold if threshold is not None else 'anchor'} | {item['candidate_complexity']} | {counts['accepted_automatic_corrections']} | {counts['confidence_abstentions']} | {counts['changed_sentences']} | {counts['changed_tokens']} |")
    report += [
        "",
        "Confidence logic: curated mapping first; then the validated short-token/DLD gate; then abstain only when a runner-up exists and `runner_up_dld - best_dld < minimum_margin`. A single surviving candidate has no runner-up and is retained if prior gates allow it. DLD ties are abstained at margin >= 1.",
        "The confidence threshold sweep was prefigured from the observed anchor-margin buckets in `diagnostic_manifest.json`; it remains tuning-set analysis.",
        "",
    ]
    (output_dir / "confidence_candidate_generation_summary.md").write_text("\n".join(report), encoding="utf-8")
    if verify_against is not None:
        reference_dir = verify_against.expanduser().resolve()
        reference_manifest_path = reference_dir / "candidate_normalizer_manifest.json"
        if not reference_manifest_path.is_file():
            raise FileNotFoundError(f"Missing prior full-generation manifest: {reference_manifest_path}")
        reference = json.loads(reference_manifest_path.read_text(encoding="utf-8"))
        if (reference.get("status") != "LOCAL_CANDIDATE_INPUTS_FROZEN"
                or reference.get("candidate_output_sha256") != parquet_hash
                or reference.get("candidate_artifact_rows") != len(all_rows)
                or reference.get("candidate_order") != manifest["candidate_order"]
                or reference.get("candidates") != manifest["candidates"]
                or reference.get("input_prepared_challenge_sha256") != manifest["input_prepared_challenge_sha256"]
                or reference.get("checkpoint_sha256") != manifest["checkpoint_sha256"]
                or reference.get("normalizer_source_sha256") != manifest["normalizer_source_sha256"]
                or reference.get("normalizer_artifact_sha256") != manifest["normalizer_artifact_sha256"]
                or reference.get("candidate_generation_script_sha256") != manifest["candidate_generation_script_sha256"]):
            raise ValueError("Full regeneration differs from the reference frozen candidate run")
        reference_outputs = reference.get("output_files", {})
        actual_outputs = manifest["output_files"]
        output_hash_differences = {
            name: {"reference": reference_outputs.get(name, {}).get("sha256"),
                   "regenerated": actual_outputs.get(name, {}).get("sha256")}
            for name in set(reference_outputs) | set(actual_outputs)
            if reference_outputs.get(name, {}).get("sha256") != actual_outputs.get(name, {}).get("sha256")
        }
        if output_hash_differences:
            raise ValueError(f"Full deterministic regeneration output differences: {output_hash_differences}")
        manifest["candidate_full_regeneration_verified"] = True
        manifest["full_regeneration_reference_artifact_sha256"] = reference["candidate_output_sha256"]
        manifest["full_regeneration_all_output_hashes_match"] = True
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        verification = {
            "status": "FULL_CANDIDATE_REGENERATION_MATCHED",
            "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
            "reference_run_dir": str(reference_dir),
            "regenerated_run_dir": str(output_dir),
            "candidate_artifact_sha256_reference": reference["candidate_output_sha256"],
            "candidate_artifact_sha256_regenerated": parquet_hash,
            "candidate_artifact_rows": len(all_rows),
            "all_recorded_output_file_sha256_values_match": True,
            "verified_output_count": len(actual_outputs),
        }
        (output_dir / "full_regeneration_verification.json").write_text(
            json.dumps(verification, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return {"status": manifest["status"], "output_dir": str(output_dir), "rows": len(all_rows),
            "candidate_count": len(definitions), "candidate_artifact_sha256": parquet_hash,
            "anchor_mismatches": 0, "parquet_repeat_serialization_deterministic": True,
            "full_regeneration_verified": manifest["candidate_full_regeneration_verified"]}


def parse_thresholds(value: str) -> tuple[int, int, int]:
    try:
        result = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("thresholds must be comma-separated integers") from exc
    try:
        candidate_definitions(result)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return result  # type: ignore[return-value]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("diagnose", "freeze"))
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; must not already exist")
    parser.add_argument("--diagnostic-dir", type=Path, help="Completed anchor diagnostic directory required by freeze")
    parser.add_argument("--verify-against", type=Path, help="Completed prior freeze directory; verifies full rerun outputs")
    parser.add_argument("--margins", type=parse_thresholds, default=DEFAULT_MARGIN_THRESHOLDS,
                        help="Three observed positive DLD margin thresholds, e.g. 1,2,3")
    args = parser.parse_args()
    if args.mode == "diagnose":
        result = run_diagnose(args.output_dir)
    else:
        if args.diagnostic_dir is None:
            parser.error("freeze requires --diagnostic-dir from a completed diagnose run")
        result = run_freeze(args.output_dir, args.diagnostic_dir, args.margins, args.verify_against)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
