"""Read-only duplicate, split-leakage, label, and lexical audit for FILLY data.

The script audits the four Stage 2/Stage 3 TRAIN and DEV Parquets recovered
under Grammar-Error-Correction/defense_prereqs/gec_cpu/production-data. It
does not open any synthetic-test artifact. The production contract manifest
and checkpoint evidence provide the test counts and hashes as metadata only.

Run with the GEC environment (PyArrow required):

    python Filly/backend/scripts/audit_duplicate_data.py

All generated files are written to Filly/backend/reports/duplicate_data*.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[3]
GEC_ROOT = ROOT / "Grammar-Error-Correction"
GEG_ROOT = ROOT / "Grammar-Error-Generator"
PRODUCTION_DATA = GEC_ROOT / "defense_prereqs" / "gec_cpu" / "production-data"
CONTRACT_MANIFEST = (
    GEC_ROOT / "defense_prereqs" / "gec_cpu" / "production-contract-20261006" / "manifest.json"
)
COMPATIBILITY_MANIFEST = (
    GEC_ROOT / "defense_prereqs" / "gec_cpu" / "manifest-compatibility-20261006" / "manifest.json"
)
CHECKPOINT_EVIDENCE = ROOT / "Filly" / ".stage3-remediation" / "checkpoint-evidence.json"
VALIDATION_CSV = GEG_ROOT / "validation" / "geg_human_validation_1000.csv"
VALIDATION_METADATA = GEG_ROOT / "validation" / "geg_human_validation_1000_metadata.csv"
PHASE10_REPORT = GEG_ROOT / "reports" / "PHASE10_PRODUCTION_FINAL_DATASET_R3_20260928.md"
DATA_QUALITY_REPORT = GEG_ROOT / "reports" / "GEG_PREPRODUCTION_DATA_QUALITY_AUDIT.md"
TOKEN_LANGUAGE_REPORT = GEG_ROOT / "reports" / "GEG_FINAL_TOKEN_LANGUAGE_AUDIT.md"
ENGLISH_GATE_REPORT = GEG_ROOT / "reports" / "GEG_FINAL_ENGLISH_DOMINANCE_AUDIT.md"
GENERATOR_PATH = GEG_ROOT / "src" / "geg" / "generators.py"
TAG_REGISTRY_PATH = GEG_ROOT / "resources" / "balarila_tags.yaml"

AUDIT_SEED = "filly-dataset-audit-20261021-v1"
STRESS_SAMPLE_SIZE = 120
STRESS_ERRORFUL_COUNT = 100
STRESS_IDENTITY_COUNT = STRESS_SAMPLE_SIZE - STRESS_ERRORFUL_COUNT
TRAIN_EXAMPLE_COUNT = 20

VIEW_FILES = {
    "train_stage2": PRODUCTION_DATA / "train" / "dataset1_stage2.parquet",
    "train_stage3": PRODUCTION_DATA / "train" / "dataset2_stage3.parquet",
    "dev_stage2": PRODUCTION_DATA / "dev" / "dataset1_stage2.parquet",
    "dev_stage3": PRODUCTION_DATA / "dev" / "dataset2_stage3.parquet",
}
EXPECTED_ROWS = {
    "train_stage2": 464800,
    "train_stage3": 235200,
    "dev_stage2": 99600,
    "dev_stage3": 50400,
}

KEY_FIELDS = (
    "pair_id",
    "clean_id",
    "source_doc_id",
    "source_text_norm",
    "target_text_norm",
    "pair_text_norm",
)
TOKEN_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)
GEG_TOKEN_RE = re.compile(r"\S+")
PARQUET_COLUMNS = [
    "pair_id", "clean_id", "source_text", "target_text", "is_errorful",
    "correction_tags", "error_families", "num_errors", "generation_operation",
    "source_spans", "target_spans", "split", "dataset_stage", "source_doc_id",
    "source_corpus", "publisher", "sqlite_table", "sqlite_rowid", "seed",
    "generator_version", "candidate_builder_version", "dataset_builder_version",
    "config_hash", "alignment_success", "quality_flags", "confidence",
    "morphology_source_state", "morphology_target_state", "morphology_lemma",
    "morphology_resource_version", "source_token_index", "target_token_index",
]


class ClosingTemporaryDirectory(tempfile.TemporaryDirectory):
    """Close the SQLite handle before removing its temporary directory."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.connection: sqlite3.Connection | None = None
        super().__init__(*args, **kwargs)

    def __enter__(self) -> "ClosingTemporaryDirectory":
        return self

    def cleanup(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        super().cleanup()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


def canonical_text(value: Any) -> str:
    text = unicodedata.normalize("NFC", str(value or ""))
    return " ".join(text.split()).casefold()


def lexical_tokens(value: Any) -> list[str]:
    text = unicodedata.normalize("NFC", str(value or "")).casefold()
    return TOKEN_RE.findall(text)


def parse_json_field(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, json.JSONDecodeError):
            return default
    return default


def _import_pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow.parquet as pq
    except ImportError as error:  # pragma: no cover - environment-specific
        raise SystemExit("This audit needs PyArrow; run it with Grammar-Error-Correction/.venv.") from error
    return pq, None


def _load_replay_validator() -> Any:
    original_paths = list(sys.path)
    sys.path.insert(0, str(GEG_ROOT))
    try:
        from src.geg.alignment import validate_replay
    except ImportError as error:  # pragma: no cover - environment-specific
        raise SystemExit(f"Could not import GEG's replay validator: {error}") from error
    finally:
        sys.path[:] = original_paths
    return validate_replay


def _load_gec_aligner() -> Any:
    source_dir = GEC_ROOT / "src"
    if not source_dir.is_dir():
        raise SystemExit(f"Could not locate canonical GEC source: {source_dir}")
    original_paths = list(sys.path)
    sys.path.insert(0, str(source_dir))
    try:
        from filly_gec.tagging.align import align_pair
    except ImportError as error:  # pragma: no cover - environment-specific
        raise SystemExit(f"Could not import canonical GEC align_pair: {error}") from error
    finally:
        sys.path[:] = original_paths
    return align_pair


def _load_registry() -> dict[str, str]:
    try:
        import yaml
    except ImportError as error:  # pragma: no cover - environment-specific
        raise SystemExit("PyYAML is required to verify GEG tag/family labels.") from error
    payload = yaml.safe_load(TAG_REGISTRY_PATH.read_text(encoding="utf-8"))
    entries = payload.get("tags", []) if isinstance(payload, dict) else []
    return {str(item["id"]): str(item["family"]) for item in entries}


def _split_view(view: str) -> tuple[str, str]:
    split, stage = view.split("_", maxsplit=1)
    return split, stage


def _scope_key(view: str) -> str:
    return view


def add_keys(view: str, row: dict[str, Any]) -> list[tuple[str, str, str, bytes]]:
    split, _stage = _split_view(view)
    source_norm = canonical_text(row.get("source_text"))
    target_norm = canonical_text(row.get("target_text"))
    keys = [
        ("pair_id", row.get("pair_id")),
        ("clean_id", row.get("clean_id")),
        ("source_doc_id", row.get("source_doc_id")),
        ("source_text_norm", source_norm),
        ("target_text_norm", target_norm),
        ("pair_text_norm", source_norm + "\0" + target_norm),
    ]
    insertions = []
    for field, value in keys:
        if value is None or str(value) == "":
            continue
        digest = sha256_text(str(value))
        insertions.append((field, _scope_key(view), split, digest))
    return insertions


def duplicate_token_metadata(row: dict[str, Any]) -> dict[str, Any]:
    operation = parse_json_field(row.get("generation_operation"), {})
    operation = operation if isinstance(operation, dict) else {}
    target = str(row.get("target_text") or "")
    source = str(row.get("source_text") or "")
    start = int(operation.get("target_start", -1))
    end = int(operation.get("target_end", -1))
    correct = str(operation.get("correct") or "")
    surface = str(operation.get("target_surface") or "")
    dup_start = int(operation.get("source_remove_start", -1))
    dup_end = int(operation.get("source_remove_end", -1))
    duplicate_surface = str(operation.get("source_duplicate_surface") or "")
    normalized_target = unicodedata.normalize("NFC", target)
    token_matches = list(GEG_TOKEN_RE.finditer(normalized_target))
    target_tokens = [match.group(0) for match in token_matches]
    token_index = sum(1 for match in token_matches if match.end() <= start)
    containing_token = next((index for index, match in enumerate(token_matches) if match.start() <= start < match.end()), None)
    if containing_token is not None:
        token_index = containing_token
    previous_token = target_tokens[token_index - 1] if token_index > 0 else ""
    original_surface = target[start:end] if 0 <= start <= end <= len(target) else surface
    replayed_duplicate_surface = source[dup_start:dup_end] if 0 <= dup_start <= dup_end <= len(source) else ""
    next_token = target_tokens[token_index + 1] if token_index + 1 < len(target_tokens) else ""
    left_char = target[start - 1] if 0 < start <= len(target) else ""
    right_char = target[end] if 0 <= end < len(target) else ""
    stripped_target = target.rstrip()
    terminal_punctuation = stripped_target[-1] if stripped_target and stripped_target[-1] in ".!?" else "<none>"
    bigram = " ".join((original_surface, replayed_duplicate_surface.strip())).casefold()
    return {
        "token": correct,
        "token_casefold": correct.casefold(),
        "target_surface": original_surface,
        "duplicate_surface": replayed_duplicate_surface,
        "duplicate_surface_word": replayed_duplicate_surface.strip(),
        "target_surface_matches_correct": original_surface.casefold() == correct.casefold(),
        "word_index": token_index,
        "target_token_count": len(target_tokens),
        "target_alpha_word_count": len(TOKEN_RE.findall(normalized_target)),
        "words_from_start": token_index,
        "words_from_end": max(0, len(target_tokens) - token_index - 1),
        "position": "initial" if token_index == 0 else "final" if token_index >= len(target_tokens) - 1 else "interior",
        "previous_token": previous_token,
        "previous_token_casefold": previous_token.casefold(),
        "next_token": next_token,
        "left_char": left_char,
        "right_char": right_char,
        "left_char_is_punctuation": bool(left_char and unicodedata.category(left_char).startswith("P")),
        "right_char_is_punctuation": bool(right_char and unicodedata.category(right_char).startswith("P")),
        "terminal_punctuation": terminal_punctuation,
        "adjacent_duplicate_bigram": bigram,
        "operation_surface_matches": replayed_duplicate_surface == duplicate_surface,
        "duplicate_surface_equals_space_target": replayed_duplicate_surface == " " + original_surface,
    }


def _stable_rank(row: dict[str, Any], purpose: str) -> str:
    return hashlib.sha256(
        f"{AUDIT_SEED}|{purpose}|{row.get('pair_id')}".encode("utf-8")
    ).hexdigest()


def keep_lowest_ranked(pool: list[tuple[str, dict[str, Any]]], row: dict[str, Any], purpose: str, limit: int) -> None:
    ranked = (_stable_rank(row, purpose), row)
    bisect.insort(pool, ranked, key=lambda item: item[0])
    if len(pool) > limit:
        pool.pop()


def get_duplicate_examples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = []
    for row in rows:
        tags = parse_json_field(row.get("correction_tags"), [])
        operation = parse_json_field(row.get("generation_operation"), {})
        if row.get("is_errorful") is True and tags == ["$DELETE"] and isinstance(operation, dict) and operation.get("type") == "duplicate":
            candidates.append(row)
    return sorted(candidates, key=lambda row: _stable_rank(row, "train-delete-example"))[:TRAIN_EXAMPLE_COUNT]


def duplicate_example_csv_row(row: dict[str, Any], ordinal: int, replay_validator: Any, align_pair: Any) -> dict[str, Any]:
    operation = parse_json_field(row.get("generation_operation"), {})
    metadata = duplicate_token_metadata(row)
    replay = replay_validator(str(row.get("source_text") or ""), str(row.get("target_text") or ""), operation)
    tags = parse_json_field(row.get("correction_tags"), [])
    families = parse_json_field(row.get("error_families"), [])
    aligned = align_pair(
        str(row.get("source_text") or ""),
        str(row.get("target_text") or ""),
        correction_tags=tuple(str(tag) for tag in tags),
        error_families=tuple(str(family) for family in families),
        metadata={**row, "generation_operation": operation},
    )
    return {
        "sample_rank": ordinal,
        "selection_seed": AUDIT_SEED,
        "pair_id": row.get("pair_id"),
        "clean_id": row.get("clean_id"),
        "source_doc_id": row.get("source_doc_id"),
        "split": row.get("split"),
        "dataset_stage": row.get("dataset_stage"),
        "correction_tags": json.dumps(parse_json_field(row.get("correction_tags"), []), ensure_ascii=False),
        "error_families": json.dumps(parse_json_field(row.get("error_families"), []), ensure_ascii=False),
        "source_text": row.get("source_text"),
        "target_text": row.get("target_text"),
        "generation_operation": json.dumps(operation, ensure_ascii=False, sort_keys=True),
        "source_spans": json.dumps(row.get("source_spans") or [], ensure_ascii=False),
        "target_spans": json.dumps(row.get("target_spans") or [], ensure_ascii=False),
        "replayed_target": replay.replayed_target,
        "replay_success": replay.success,
        "source_spans_match_replay": list(replay.source_spans) == row.get("source_spans"),
        "target_spans_match_replay": list(replay.target_spans) == row.get("target_spans"),
        "gec_aligner": "filly_gec.tagging.align.align_pair",
        "gec_source_tokens": json.dumps(aligned.source_tokens, ensure_ascii=False),
        "gec_gold_token_labels": json.dumps(aligned.labels, ensure_ascii=False),
        "gec_reconstructed_target": aligned.reconstructed_text,
        "gec_alignment_exact_reconstruction": aligned.reconstructed_text == row.get("target_text"),
        "gec_gold_delete_token_count": sum(label == "$DELETE" for label in aligned.labels),
        **metadata,
    }


def _sentence_length_bucket(count: int) -> str:
    if count <= 5:
        return "1-5"
    if count <= 10:
        return "6-10"
    if count <= 20:
        return "11-20"
    if count <= 40:
        return "21-40"
    return "41+"


def _relative_position_bucket(index: int, token_count: int) -> str:
    if token_count <= 0:
        return "unknown"
    fraction = index / token_count
    if fraction < 1 / 3:
        return "first_third"
    if fraction < 2 / 3:
        return "middle_third"
    return "last_third"


def add_duplicate_observation(view: str, row: dict[str, Any], stats: dict[str, Any]) -> None:
    metadata = duplicate_token_metadata(row)
    stats[view]["delete_rows"] += 1
    stats[view]["token_forms"][metadata["target_surface"].casefold()] += 1
    stats[view]["operation_correct_forms"][metadata["token_casefold"]] += 1
    stats[view]["adjacent_bigrams"][metadata["adjacent_duplicate_bigram"]] += 1
    stats[view]["word_positions"][metadata["position"]] += 1
    stats[view]["relative_positions"][_relative_position_bucket(metadata["word_index"], metadata["target_token_count"])] += 1
    stats[view]["sentence_length_buckets"][_sentence_length_bucket(metadata["target_token_count"])] += 1
    stats[view]["previous_tokens"][metadata["previous_token_casefold"] or "<SENTENCE_START>"] += 1
    stats[view]["next_tokens"][metadata["next_token"].casefold() or "<SENTENCE_END>"] += 1
    punctuation_context = (
        f"left_punct={int(metadata['left_char_is_punctuation'])};"
        f"right_punct={int(metadata['right_char_is_punctuation'])};"
        f"terminal={metadata['terminal_punctuation']}"
    )
    stats[view]["punctuation_contexts"][punctuation_context] += 1
    stats[view]["target_token_lengths"].append(metadata["target_token_count"])
    stats[view]["word_indices"].append(metadata["word_index"])
    if metadata["operation_surface_matches"]:
        stats[view]["source_surface_match_rows"] += 1
    if metadata["target_surface_matches_correct"]:
        stats[view]["target_surface_match_rows"] += 1
    if metadata["duplicate_surface_equals_space_target"]:
        stats[view]["duplicate_surface_match_rows"] += 1
    operation = parse_json_field(row.get("generation_operation"), {})
    if isinstance(operation, dict) and operation.get("type") == "duplicate":
        stats[view]["duplicate_operation_rows"] += 1


def _duplicate_coverage(train_views: list[str], dev_views: list[str], stats: dict[str, Any]) -> dict[str, Any]:
    train_forms = Counter()
    dev_forms = Counter()
    train_bigrams = Counter()
    dev_bigrams = Counter()
    for view in train_views:
        train_forms.update(stats[view]["token_forms"])
        train_bigrams.update(stats[view]["adjacent_bigrams"])
    for view in dev_views:
        dev_forms.update(stats[view]["token_forms"])
        dev_bigrams.update(stats[view]["adjacent_bigrams"])

    def measure(train: Counter[str], dev: Counter[str]) -> dict[str, Any]:
        shared = set(train) & set(dev)
        covered_occurrences = sum(count for item, count in dev.items() if item in train)
        total_occurrences = sum(dev.values())
        return {
            "train_unique_types": len(train),
            "dev_unique_types": len(dev),
            "shared_types": len(shared),
            "dev_type_coverage_percent": round(100 * len(shared) / max(1, len(dev)), 4),
            "dev_occurrences": total_occurrences,
            "dev_seen_occurrences": covered_occurrences,
            "dev_unseen_occurrences": total_occurrences - covered_occurrences,
            "dev_occurrence_coverage_percent": round(100 * covered_occurrences / max(1, total_occurrences), 4),
        }
    return {"duplicate_word_forms": measure(train_forms, dev_forms), "duplicate_adjacent_bigrams": measure(train_bigrams, dev_bigrams)}


def get_stress_examples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    identities: list[dict[str, Any]] = []
    for row in rows:
        if row.get("is_errorful") is True:
            tags = row.get("correction_tags") or []
            key = str(tags[0]) if len(tags) == 1 else "__invalid_label__"
            grouped[key].append(row)
        else:
            identities.append(row)
    ranked: dict[str, list[dict[str, Any]]] = {}
    for tag, entries in grouped.items():
        ranked[tag] = sorted(
            entries,
            key=lambda item: hashlib.sha256(
                f"{AUDIT_SEED}|dev-stress|{item.get('pair_id')}".encode("utf-8")
            ).hexdigest(),
        )
    selected_errorful: list[dict[str, Any]] = []
    depth = 0
    while len(selected_errorful) < STRESS_ERRORFUL_COUNT:
        any_added = False
        for tag in sorted(ranked):
            if depth < len(ranked[tag]):
                selected_errorful.append(ranked[tag][depth])
                any_added = True
                if len(selected_errorful) >= STRESS_ERRORFUL_COUNT:
                    break
        if not any_added:
            break
        depth += 1
    identities.sort(
        key=lambda item: hashlib.sha256(
            f"{AUDIT_SEED}|dev-identity|{item.get('pair_id')}".encode("utf-8")
        ).hexdigest()
    )
    return selected_errorful + identities[:STRESS_IDENTITY_COUNT]


def sample_csv_row(row: dict[str, Any], sample_kind: str, ordinal: int) -> dict[str, Any]:
    tags = row.get("correction_tags") or []
    families = row.get("error_families") or []
    return {
        "sample_kind": sample_kind,
        "sample_rank": ordinal,
        "selection_seed": AUDIT_SEED,
        "pair_id": row.get("pair_id"),
        "clean_id": row.get("clean_id"),
        "split": row.get("split"),
        "dataset_stage": row.get("dataset_stage"),
        "source_doc_id": row.get("source_doc_id"),
        "is_errorful": row.get("is_errorful"),
        "correction_tags": json.dumps(tags, ensure_ascii=False),
        "error_families": json.dumps(families, ensure_ascii=False),
        "num_errors": row.get("num_errors"),
        "source_text": row.get("source_text"),
        "target_text": row.get("target_text"),
        "generation_operation": row.get("generation_operation"),
        "source_spans": json.dumps(row.get("source_spans") or [], ensure_ascii=False),
        "target_spans": json.dumps(row.get("target_spans") or [], ensure_ascii=False),
        "alignment_success": row.get("alignment_success"),
        "confidence": row.get("confidence"),
        "seed": row.get("seed"),
        "config_hash": row.get("config_hash"),
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def audit_final_review_sample() -> dict[str, Any]:
    rows = _read_csv(VALIDATION_CSV)
    metadata = _read_csv(VALIDATION_METADATA)
    metadata_by_id = {row.get("Sample ID"): row for row in metadata}
    sample_tag_counts: Counter[str] = Counter()
    sample_family_counts: Counter[str] = Counter()
    blank_response_counts: Counter[str] = Counter()
    seen_pairs: Counter[str] = Counter()
    for row in rows:
        meta = metadata_by_id.get(row.get("Sample ID"), {})
        sample_tag_counts[meta.get("tag", "")] += 1
        sample_family_counts[meta.get("error_family", "")] += 1
        for field in (
            "Original Sentence Acceptable?", "Error Introduced?", "Correct Error Type?",
            "Realistic Error?", "Meaning Preserved?", "Notes",
        ):
            if not str(row.get(field, "")).strip():
                blank_response_counts[field] += 1
        seen_pairs[str(meta.get("pair_id", ""))] += 1

    by_family: dict[str, list[tuple[dict[str, str], dict[str, str]]]] = defaultdict(list)
    for row in rows:
        meta = metadata_by_id.get(row.get("Sample ID"), {})
        by_family[str(meta.get("error_family", "unknown"))].append((row, meta))
    examples = []
    for family in sorted(by_family):
        ranked = sorted(
            by_family[family],
            key=lambda pair: hashlib.sha256(
                f"{AUDIT_SEED}|final-sample|{pair[0].get('Sample ID')}".encode("utf-8")
            ).hexdigest(),
        )
        examples.extend(ranked[:2])
    final_examples = []
    for rank, (row, meta) in enumerate(examples[:20], start=1):
        final_examples.append({
            "sample_kind": "final_train_review_sample",
            "sample_rank": rank,
            "selection_seed": AUDIT_SEED,
            "sample_id": row.get("Sample ID"),
            "pair_id": meta.get("pair_id"),
            "clean_id": meta.get("clean_id"),
            "split": meta.get("split"),
            "error_family": meta.get("error_family"),
            "correction_tag": meta.get("tag"),
            "generated_error_type": row.get("Generated Error Type"),
            "source_text_generated_wrong": row.get("GEG Output"),
            "target_text_original_reference": row.get("Original Sentence"),
            "human_error_introduced": row.get("Error Introduced?"),
            "human_correct_error_type": row.get("Correct Error Type?"),
            "human_realistic": row.get("Realistic Error?"),
            "human_meaning_preserved": row.get("Meaning Preserved?"),
            "operation_in_validation_export": False,
        })
    return {
        "path": str(VALIDATION_CSV.relative_to(ROOT)),
        "sha256": sha256_file(VALIDATION_CSV),
        "metadata_path": str(VALIDATION_METADATA.relative_to(ROOT)),
        "metadata_sha256": sha256_file(VALIDATION_METADATA),
        "rows": len(rows),
        "unique_pair_ids": len(seen_pairs),
        "duplicate_pair_id_rows": sum(count - 1 for count in seen_pairs.values() if count > 1),
        "split_counts": dict(sorted(Counter(row.get("split", "") for row in metadata).items())),
        "tag_counts": dict(sorted(sample_tag_counts.items())),
        "family_counts": dict(sorted(sample_family_counts.items())),
        "blank_human_fields": dict(sorted(blank_response_counts.items())),
        "selected_examples": final_examples,
        "sampling_note": "Existing category-covering, purposive final-train sample; not a probability sample or completed SME validation.",
    }


def _repo_state(repo: Path, ignored_paths: Iterable[str]) -> dict[str, Any]:
    def run(args: list[str]) -> str:
        result = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True,
            encoding="utf-8", errors="replace", check=False,
        )
        return (result.stdout + result.stderr).strip()

    head = run(["rev-parse", "HEAD"])
    branch = run(["branch", "--show-current"])
    status = run(["status", "--short", "--untracked-files=normal"])
    ignored = tuple(ignored_paths)
    lines = [line for line in status.splitlines() if not any(path in line for path in ignored)]
    tracked = run(["status", "--short", "--untracked-files=no"])
    return {
        "path": str(repo.relative_to(ROOT)),
        "head": head,
        "branch": branch,
        "status_short_excluding_audit_outputs": lines,
        "tracked_status_excluding_audit_outputs": tracked.splitlines(),
        "status_warning_or_error": status if status.startswith("fatal:") else None,
    }


def _read_report_sources() -> dict[str, Any]:
    reports: dict[str, Any] = {}
    for name, path in (
        ("phase10_production", PHASE10_REPORT),
        ("preproduction_quality", DATA_QUALITY_REPORT),
        ("token_language", TOKEN_LANGUAGE_REPORT),
        ("english_gate", ENGLISH_GATE_REPORT),
    ):
        if path.is_file():
            reports[name] = {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256_file(path),
                "read_for_documentary_context": True,
            }
    return reports


def _reported_findings() -> dict[str, Any]:
    return {
        "phase10_previous_integrity_audit": {
            "source_report": str(PHASE10_REPORT.relative_to(ROOT)),
            "claims": {
                "full_final_rows": 1000000,
                "errorful_rows": 830000,
                "identity_rows": 170000,
                "train_rows": 700000,
                "dev_rows": 150000,
                "synthetic_test_rows": 150000,
                "duplicate_pair_ids": 0,
                "duplicate_exact_source_target_pairs": 0,
                "clean_id_cross_split_overlap": 0,
                "source_doc_id_cross_split_overlap": 0,
                "test_accessed_by_checkpoint_training": False,
            },
            "status": "existing_report_claim_not_recomputed_on_test_in_this_audit",
        },
        "preproduction_quality_audit": {
            "source_report": str(DATA_QUALITY_REPORT.relative_to(ROOT)),
            "claims": {
                "manual_spot_check_rows": 120,
                "clearly_unsuitable_targets": 12,
                "questionable_targets": 20,
                "target_space_before_terminal_punctuation_rows": 14824,
                "identity_rows_with_that_issue": 3135,
                "errorful_source_rows_with_trailing_space": 1495,
                "known_morphology_context_error": "TARGET lalaki -> SOURCE nagpapalaki under a verb-state tag",
                "human_validation_sheet_complete": False,
            },
            "status": "existing_report_claim_not_recomputed_on_locked_test",
        },
        "token_language_audit": {
            "source_report": str(TOKEN_LANGUAGE_REPORT.relative_to(ROOT)),
            "claims": {
                "final_unique_target_strings": 361661,
                "clear_english_dominant_unique_targets": 997,
                "manual_review_required_unique_targets": 217038,
                "unresolved_rate_percent": 60.011,
                "clear_english_dominant_final_rows": 1638,
                "manual_review_required_final_rows": 527142,
                "manual_review_sheet_responses_blank": True,
            },
            "limitation": "Resource-limited deterministic labels; not Filipino lexical coverage gold labels or a prevalence estimate.",
        },
        "english_gate_audit": {
            "source_report": str(ENGLISH_GATE_REPORT.relative_to(ROOT)),
            "claims": {
                "target_gate_flags": 0,
                "source_gate_flags": 1,
                "filipino_word_share_filter_implemented": False,
                "independent_actual_english_dominance_computable": False,
            },
        },
    }


def _load_checkpoint_provenance() -> dict[str, Any]:
    payload = json.loads(CHECKPOINT_EVIDENCE.read_text(encoding="utf-8"))
    config = payload.get("config", {})
    repro = config.get("reproducibility_metadata", {})
    counts = repro.get("stage3_count_provenance", {})
    hashes = payload.get("hashes", {})
    expected = config.get("expected_hashes", {})
    return {
        "path": str(CHECKPOINT_EVIDENCE.relative_to(ROOT)),
        "sha256": sha256_file(CHECKPOINT_EVIDENCE),
        "checkpoint_path_in_evidence": payload.get("checkpoint", {}).get("path"),
        "stage": config.get("stage"),
        "run_id": config.get("run_id"),
        "phase10_manifest_sha256": expected.get("phase10_manifest"),
        "source_stage3_train_sha256": repro.get("stage3_train_artifact_sha256"),
        "source_stage3_dev_sha256": repro.get("stage3_dev_artifact_sha256"),
        "source_train_rows_consumed": counts.get("training_consumed_row_count"),
        "source_train_manifest_rows": counts.get("training_source_manifest_row_count"),
        "source_dev_rows_consumed": counts.get("dev_actual_consumed_row_count"),
        "source_dev_manifest_rows": counts.get("dev_source_manifest_row_count"),
        "source_errorful_stage3_train_rows": counts.get("errorful_row_count"),
        "source_identity_stage3_train_rows": counts.get("identity_row_count"),
        "synthetic_test_accessed": repro.get("synthetic_test_accessed"),
        "training_ids_sha256": hashes.get("training_ids"),
        "dev_ids_sha256": hashes.get("dev_ids"),
        "vocabulary_scope": repro.get("vocabulary_support_scope"),
        "label_vocab_sha256": expected.get("label_vocab"),
        "label_vocab_size": len(payload.get("label_vocab", {})),
        "selection_metric": config.get("selection_metric"),
    }


def audit(output_dir: Path) -> dict[str, Any]:
    pq, _ = _import_pyarrow()
    replay_validator = _load_replay_validator()
    gec_aligner = _load_gec_aligner()
    registry = _load_registry()
    output_dir.mkdir(parents=True, exist_ok=True)

    contract = json.loads(CONTRACT_MANIFEST.read_text(encoding="utf-8"))
    compatibility = json.loads(COMPATIBILITY_MANIFEST.read_text(encoding="utf-8"))
    contract_artifacts = {
        (entry["split"], entry["stage"]): entry
        for entry in compatibility.get("artifacts", [])
    }
    checkpoint = _load_checkpoint_provenance()

    validation_sample = audit_final_review_sample()
    validation_sample_examples = validation_sample.pop("selected_examples")

    view_results: dict[str, Any] = {}
    tag_counts: dict[str, Counter[str]] = defaultdict(Counter)
    family_counts: dict[str, Counter[str]] = defaultdict(Counter)
    errorful_counts: Counter[str] = Counter()
    identity_counts: Counter[str] = Counter()
    operation_counts: dict[str, Counter[str]] = defaultdict(Counter)
    invariants: dict[str, Counter[str]] = defaultdict(Counter)
    token_counts: dict[str, Counter[str]] = defaultdict(Counter)
    duplicate_stats: dict[str, Any] = {
        view: {
            "delete_rows": 0,
            "duplicate_operation_rows": 0,
            "source_surface_match_rows": 0,
            "target_surface_match_rows": 0,
            "duplicate_surface_match_rows": 0,
            "token_forms": Counter(),
            "operation_correct_forms": Counter(),
            "adjacent_bigrams": Counter(),
            "word_positions": Counter(),
            "relative_positions": Counter(),
            "sentence_length_buckets": Counter(),
            "previous_tokens": Counter(),
            "next_tokens": Counter(),
            "punctuation_contexts": Counter(),
            "gec_token_labels": Counter(),
            "gec_aligned_rows": 0,
            "target_token_lengths": [],
            "word_indices": [],
        }
        for view in VIEW_FILES
    }
    duplicate_candidate_pool: list[tuple[str, dict[str, Any]]] = []
    dev_stress_by_tag: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    dev_stress_identities: list[tuple[str, dict[str, Any]]] = []
    stress_rows: list[dict[str, Any]] = []
    source_paths: dict[str, Any] = {}

    with ClosingTemporaryDirectory(prefix="filly-duplicate-audit-") as temp_dir:
        db_path = Path(temp_dir.name) / "keys.sqlite3"
        connection = sqlite3.connect(db_path)
        temp_dir.connection = connection
        cursor = connection.cursor()
        cursor.execute(
            "CREATE TABLE audit_keys (field TEXT NOT NULL, scope TEXT NOT NULL, split TEXT NOT NULL, value BLOB NOT NULL, PRIMARY KEY(field, scope, value)) WITHOUT ROWID"
        )
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=MEMORY")

        for view, path in VIEW_FILES.items():
            if not path.is_file():
                raise FileNotFoundError(f"Required production copy is missing or unreadable: {path}")
            print(f"[{view}] verifying manifest hash and row count", file=sys.stderr, flush=True)
            split, stage = _split_view(view)
            descriptor = contract_artifacts.get((split, stage))
            if descriptor is None:
                raise ValueError(f"Production contract has no descriptor for {split}/{stage}")
            actual_hash = sha256_file(path)
            expected_hash = str(descriptor.get("sha256", ""))
            if actual_hash != expected_hash:
                raise ValueError(
                    f"Production data copy hash mismatch for {view}: expected {expected_hash}, got {actual_hash}"
                )
            file = pq.ParquetFile(path)
            actual_rows = int(file.metadata.num_rows)
            expected_rows = int(descriptor.get("row_count", -1))
            if actual_rows != expected_rows or actual_rows != EXPECTED_ROWS[view]:
                raise ValueError(f"Production row count mismatch for {view}: {actual_rows}")

            stat = {
                "path": str(path.relative_to(ROOT)),
                "sha256": actual_hash,
                "row_count": actual_rows,
                "expected_sha256": expected_hash,
                "expected_row_count": expected_rows,
                "hash_matches_manifest": actual_hash == expected_hash,
                "schema_columns": file.schema_arrow.names,
            }
            source_paths[view] = stat
            raw_totals = Counter()
            tags_for_view: Counter[str] = Counter()
            families_for_view: Counter[str] = Counter()
            operations_for_view: Counter[str] = Counter()
            local_invariants: Counter[str] = Counter()
            source_token_counts: Counter[str] = Counter()
            target_token_counts: Counter[str] = Counter()
            last_progress = 0
            if actual_rows != EXPECTED_ROWS[view]:
                raise ValueError(f"Unexpected row count for {view}: {actual_rows}")
            print(f"[{view}] scanning {actual_rows:,} rows", file=sys.stderr, flush=True)

            for batch in file.iter_batches(batch_size=4096, columns=[
                column for column in PARQUET_COLUMNS if column in file.schema_arrow.names
            ]):
                records = batch.to_pylist()
                key_insertions: list[tuple[str, str, str, bytes]] = []
                for row in records:
                    raw_totals["rows"] += 1
                    row_split = str(row.get("split") or "")
                    row_stage = str(row.get("dataset_stage") or "")
                    if row_split != split:
                        local_invariants["wrong_split_field"] += 1
                    if row.get("is_errorful") is True:
                        raw_totals["errorful"] += 1
                        errorful_counts[view] += 1
                        tags = parse_json_field(row.get("correction_tags"), [])
                        families = parse_json_field(row.get("error_families"), [])
                        if not isinstance(tags, list):
                            tags = []
                        if not isinstance(families, list):
                            families = []
                        if len(tags) != 1:
                            local_invariants["errorful_wrong_tag_cardinality"] += 1
                        if len(families) != 1:
                            local_invariants["errorful_wrong_family_cardinality"] += 1
                        if tags:
                            tag = str(tags[0])
                            tags_for_view[tag] += 1
                            tag_counts[view][tag] += 1
                            if tag not in registry:
                                local_invariants["unregistered_tag"] += 1
                            elif len(families) == 1 and str(families[0]) != registry[tag]:
                                local_invariants["tag_family_mismatch"] += 1
                        if families:
                            family = str(families[0])
                            families_for_view[family] += 1
                            family_counts[view][family] += 1
                        if int(row.get("num_errors") or 0) != 1:
                            local_invariants["errorful_num_errors_not_one"] += 1
                        if row.get("source_text") == row.get("target_text"):
                            local_invariants["errorful_source_equals_target"] += 1
                        if row.get("alignment_success") is not True:
                            local_invariants["errorful_alignment_flag_false"] += 1
                        operation = parse_json_field(row.get("generation_operation"), {})
                        if not isinstance(operation, dict):
                            local_invariants["operation_not_object"] += 1
                            operation = {}
                        operation_type = str(operation.get("type") or "")
                        operations_for_view[operation_type] += 1
                        operation_counts[view][operation_type] += 1
                        if tags and str(tags[0]) == "$DELETE":
                            add_duplicate_observation(view, row, duplicate_stats)
                            if operation_type != "duplicate":
                                local_invariants["delete_operation_not_duplicate"] += 1
                            replay = replay_validator(
                                str(row.get("source_text") or ""),
                                str(row.get("target_text") or ""),
                                operation,
                            )
                            if replay.success is not True:
                                local_invariants["delete_replay_failed"] += 1
                            else:
                                if list(replay.source_spans) != row.get("source_spans"):
                                    local_invariants["delete_source_spans_mismatch"] += 1
                                if list(replay.target_spans) != row.get("target_spans"):
                                    local_invariants["delete_target_spans_mismatch"] += 1
                            try:
                                gec_aligned = gec_aligner(
                                    str(row.get("source_text") or ""),
                                    str(row.get("target_text") or ""),
                                    correction_tags=tuple(str(value) for value in tags),
                                    error_families=tuple(str(value) for value in families),
                                    metadata={**row, "generation_operation": operation},
                                )
                                if gec_aligned.reconstructed_text != str(row.get("target_text") or ""):
                                    local_invariants["delete_gec_alignment_mismatch"] += 1
                                else:
                                    duplicate_stats[view]["gec_aligned_rows"] += 1
                                    duplicate_stats[view]["gec_token_labels"].update(gec_aligned.labels)
                            except (ValueError, TypeError, KeyError):
                                local_invariants["delete_gec_alignment_failed"] += 1
                            if view == "train_stage3" and operation_type == "duplicate":
                                keep_lowest_ranked(duplicate_candidate_pool, row, "train-delete-example", TRAIN_EXAMPLE_COUNT)
                        if view == "dev_stage3" and len(tags) == 1:
                            keep_lowest_ranked(dev_stress_by_tag[str(tags[0])], row, "dev-stress", STRESS_ERRORFUL_COUNT)
                    else:
                        raw_totals["identity"] += 1
                        identity_counts[view] += 1
                        tags = parse_json_field(row.get("correction_tags"), [])
                        families = parse_json_field(row.get("error_families"), [])
                        if row.get("source_text") != row.get("target_text"):
                            local_invariants["identity_source_differs_from_target"] += 1
                        if tags not in ([], None) or families not in ([], None):
                            local_invariants["identity_has_error_labels"] += 1
                        if int(row.get("num_errors") or 0) != 0:
                            local_invariants["identity_num_errors_not_zero"] += 1
                        if row.get("alignment_success") is not True:
                            local_invariants["identity_alignment_flag_false"] += 1
                        if view == "dev_stage3":
                            keep_lowest_ranked(dev_stress_identities, row, "dev-identity", STRESS_IDENTITY_COUNT)
                    if not row.get("pair_id"):
                        local_invariants["missing_pair_id"] += 1
                    if not row.get("clean_id"):
                        local_invariants["missing_clean_id"] += 1
                    source_text = str(row.get("source_text") or "")
                    target_text = str(row.get("target_text") or "")
                    source_token_counts.update(lexical_tokens(source_text))
                    target_token_counts.update(lexical_tokens(target_text))
                    key_insertions.extend(add_keys(view, row))
                if batch.num_rows:
                    cursor.executemany(
                        "INSERT OR IGNORE INTO audit_keys(field, scope, split, value) VALUES (?, ?, ?, ?)",
                        key_insertions,
                    )
                    connection.commit()
                while raw_totals["rows"] >= last_progress + 10000:
                    last_progress += 10000
                    print(f"[{view}] scanned {min(last_progress, actual_rows):,}/{actual_rows:,}", file=sys.stderr, flush=True)
            token_counts[view + ":source"] = source_token_counts
            token_counts[view + ":target"] = target_token_counts
            invariants[view].update(local_invariants)
            view_results[view] = {
                **stat,
                "errorful_rows": raw_totals["errorful"],
                "identity_rows": raw_totals["identity"],
                "row_split_values": {split: actual_rows},
                "tag_counts": dict(sorted(tags_for_view.items())),
                "family_counts": dict(sorted(families_for_view.items())),
                "operation_type_counts": dict(sorted(operations_for_view.items())),
                "invariant_failures": dict(sorted(local_invariants.items())),
                "invariant_failure_count": sum(local_invariants.values()),
            }
            print(f"[{view}] complete: {actual_rows:,} rows", file=sys.stderr, flush=True)

        duplicate_example_rows = [row for _rank, row in duplicate_candidate_pool]
        stress_candidate_rows = [row for pool in dev_stress_by_tag.values() for _rank, row in pool]
        stress_candidate_rows.extend(row for _rank, row in dev_stress_identities)
        stress_rows = get_stress_examples(stress_candidate_rows)

        connection.commit()

        duplicate_metrics: dict[str, Any] = {}
        for view in VIEW_FILES:
            field_counts = {}
            for field in KEY_FIELDS:
                cursor.execute("SELECT COUNT(*) FROM audit_keys WHERE field=? AND scope=?", (field, view))
                unique_count = int(cursor.fetchone()[0])
                raw_count = int(view_results[view]["row_count"])
                field_counts[field] = {
                    "unique_values": unique_count,
                    "duplicate_rows": raw_count - unique_count,
                }
            duplicate_metrics[view] = field_counts

        split_overlap: dict[str, Any] = {}
        for field in KEY_FIELDS:
            cursor.execute(
                "SELECT COUNT(*) FROM (SELECT value FROM audit_keys WHERE field=? AND split='train' GROUP BY value) t "
                "JOIN (SELECT value FROM audit_keys WHERE field=? AND split='dev' GROUP BY value) d USING(value)",
                (field, field),
            )
            overlap = int(cursor.fetchone()[0])
            cursor.execute(
                "SELECT COUNT(*) FROM (SELECT value FROM audit_keys WHERE field=? AND split='train' GROUP BY value)",
                (field,),
            )
            train_unique = int(cursor.fetchone()[0])
            cursor.execute(
                "SELECT COUNT(*) FROM (SELECT value FROM audit_keys WHERE field=? AND split='dev' GROUP BY value)",
                (field,),
            )
            dev_unique = int(cursor.fetchone()[0])
            split_overlap[field] = {
                "train_unique_values": train_unique,
                "dev_unique_values": dev_unique,
                "train_dev_shared_values": overlap,
            }

        stage_pair_overlap: dict[str, Any] = {}
        for split in ("train", "dev"):
            stage_pair_overlap[split] = {}
            for field in KEY_FIELDS:
                cursor.execute(
                    "SELECT COUNT(*) FROM audit_keys a JOIN audit_keys b USING(field, value) "
                    "WHERE a.field=? AND a.scope=? AND b.scope=?",
                    (field, f"{split}_stage2", f"{split}_stage3"),
                )
                stage_pair_overlap[split][field] = int(cursor.fetchone()[0])

        view_results["duplicate_metrics"] = duplicate_metrics
        view_results["train_dev_overlap"] = split_overlap
        view_results["same_split_stage2_stage3_overlap"] = stage_pair_overlap
        connection.close()

    duplicate_coverage = {
        "stage3_model_view": _duplicate_coverage(["train_stage3"], ["dev_stage3"], duplicate_stats),
        "all_production_train_views": _duplicate_coverage(["train_stage2", "train_stage3"], ["dev_stage2", "dev_stage3"], duplicate_stats),
    }
    duplicate_summary: dict[str, Any] = {}
    for view, metrics in duplicate_stats.items():
        lengths = sorted(metrics["target_token_lengths"])
        indices = metrics["word_indices"]
        delete_rows = metrics["delete_rows"]
        duplicate_summary[view] = {
            "delete_label_rows": delete_rows,
            "duplicate_operation_rows": metrics["duplicate_operation_rows"],
            "unique_duplicate_token_forms": len(metrics["token_forms"]),
            "unique_adjacent_duplicate_bigrams": len(metrics["adjacent_bigrams"]),
            "source_duplicate_surface_matches_operation_rows": metrics["source_surface_match_rows"],
            "target_surface_matches_correct_operation_rows": metrics["target_surface_match_rows"],
            "duplicate_surface_equals_space_target_rows": metrics["duplicate_surface_match_rows"],
            "gec_align_pair_success_rows": metrics["gec_aligned_rows"],
            "gec_token_label_counts_for_delete_rows": dict(sorted(metrics["gec_token_labels"].items())),
            "mean_target_word_tokens": round(sum(lengths) / max(1, len(lengths)), 4),
            "median_target_word_tokens": lengths[len(lengths) // 2] if lengths else 0,
            "min_target_word_tokens": lengths[0] if lengths else 0,
            "max_target_word_tokens": lengths[-1] if lengths else 0,
            "mean_duplicate_word_index_zero_based": round(sum(indices) / max(1, len(indices)), 4),
            "word_position_counts": dict(sorted(metrics["word_positions"].items())),
            "relative_position_counts": dict(sorted(metrics["relative_positions"].items())),
            "sentence_length_bucket_counts": dict(sorted(metrics["sentence_length_buckets"].items())),
            "top_duplicate_token_forms": metrics["token_forms"].most_common(20),
            "top_adjacent_duplicate_bigrams": metrics["adjacent_bigrams"].most_common(20),
            "top_previous_context_tokens": metrics["previous_tokens"].most_common(15),
            "top_next_context_tokens": metrics["next_tokens"].most_common(15),
            "punctuation_context_counts": dict(sorted(metrics["punctuation_contexts"].items())),
        }

    lexical_coverage: dict[str, Any] = {}
    for stage in ("stage2", "stage3"):
        for text_kind in ("source", "target"):
            train_counter = token_counts[f"train_{stage}:{text_kind}"]
            dev_counter = token_counts[f"dev_{stage}:{text_kind}"]
            train_vocab = set(train_counter)
            dev_vocab = set(dev_counter)
            overlap_vocab = train_vocab & dev_vocab
            dev_total = sum(dev_counter.values())
            dev_oov = sum(count for token, count in dev_counter.items() if token not in train_vocab)
            lexical_coverage[f"{stage}_{text_kind}"] = {
                "train_unique_alpha_tokens": len(train_vocab),
                "dev_unique_alpha_tokens": len(dev_vocab),
                "shared_unique_alpha_tokens": len(overlap_vocab),
                "dev_unique_token_coverage_percent": round(100.0 * len(overlap_vocab) / max(1, len(dev_vocab)), 4),
                "dev_token_occurrences": dev_total,
                "dev_oov_token_occurrences": dev_oov,
                "dev_oov_occurrence_rate_percent": round(100.0 * dev_oov / max(1, dev_total), 4),
                "metric_note": "Unicode alphabetic word types after NFC and casefold; this is lexical overlap, not subword tokenizer coverage or language ID.",
            }

    synthetic_test_metadata = []
    for entry in compatibility.get("artifacts", []):
        if entry.get("split") == "synthetic_test":
            synthetic_test_metadata.append({
                "split": entry.get("split"),
                "stage": entry.get("stage"),
                "row_count": entry.get("row_count"),
                "sha256": entry.get("sha256"),
                "access_state": "locked_not_read",
            })

    artifact_files = []
    for view in VIEW_FILES:
        split, stage = _split_view(view)
        entry = contract_artifacts[(split, stage)]
        artifact_files.append({
            "view": view,
            "path": view_results[view]["path"],
            "rows": view_results[view]["row_count"],
            "sha256": view_results[view]["sha256"],
        })

    generator_text = GENERATOR_PATH.read_text(encoding="utf-8")
    match = re.search(r"PROVISIONAL_FUNCTION_CONTEXTS\s*=\s*frozenset\(\{(.*?)\}\)", generator_text, re.S)
    provisional_contexts = []
    if match:
        provisional_contexts = re.findall(r"['\"]([^'\"]+)['\"]", match.group(1))
    generator_duplicate_scope = {
        "source_path": str(GENERATOR_PATH.relative_to(ROOT)),
        "provisional_context_word_count": len(provisional_contexts),
        "provisional_context_words": provisional_contexts,
        "structural_limitations": [
            "_duplicate only duplicates exact unprefixed/unaffixed PROVISIONAL_FUNCTION_CONTEXTS tokens.",
            "_duplicate rejects tokens at sentence index 0 and at the final token index.",
            "Therefore the generated $DELETE/duplicate_word label is narrow and excludes open-class words and boundary contexts by design.",
        ],
        "production_delete_counts_by_view": {
            view: view_results[view]["tag_counts"].get("$DELETE", 0)
            for view in VIEW_FILES
        },
    }

    report = {
        "audit_name": "FILLY duplicate, split leakage, labels and lexical overlap audit",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_seed": AUDIT_SEED,
        "scope": {
            "actual_hpo_consumed_views": ["train_stage3", "dev_stage3"],
            "additional_production_views_audited": ["train_stage2", "dev_stage2"],
            "synthetic_test_rows_read": False,
            "test_access_rule_source": str((GEC_ROOT / "defense_prereqs" / "gec_cpu" / "MISSING_DRIVE_ARTIFACTS.md").relative_to(ROOT)),
            "test_rule": "Synthetic test must not be accessed; only manifest counts/hashes and prior published full-scan reports are cited.",
        },
        "checkpoint_provenance": checkpoint,
        "production_contract": {
            "path": str(CONTRACT_MANIFEST.relative_to(ROOT)),
            "sha256": sha256_file(CONTRACT_MANIFEST),
            "builder_version": contract.get("builder_version"),
            "target_total_pairs": contract.get("target_total_pairs"),
            "split_counts": contract.get("split_counts"),
            "split_errorful_counts": contract.get("split_errorful_counts"),
            "split_identity_counts": contract.get("split_identity_counts"),
            "stage_counts": contract.get("stage_counts"),
            "stage1_errorful_by_split": contract.get("stage1_errorful_by_split"),
            "synthetic_test_views_metadata_only": synthetic_test_metadata,
        },
        "six_view_compatibility_manifest": {
            "path": str(COMPATIBILITY_MANIFEST.relative_to(ROOT)),
            "sha256": sha256_file(COMPATIBILITY_MANIFEST),
            "artifact_descriptor_count": len(compatibility.get("artifacts", [])),
            "synthetic_test_descriptors": synthetic_test_metadata,
        },
        "artifact_files": artifact_files,
        "views": {view: view_results[view] for view in VIEW_FILES},
        "duplicates": view_results["duplicate_metrics"],
        "train_dev_overlap": view_results["train_dev_overlap"],
        "stage2_stage3_overlap_within_split": view_results["same_split_stage2_stage3_overlap"],
        "lexical_coverage": lexical_coverage,
        "duplicate_word_data": {
            "by_view": duplicate_summary,
            "train_dev_seen_token_coverage": duplicate_coverage,
            "coverage_definition": "Casefolded duplicate token surface and immediate repeated-word bigram types/occurrences in each DEV view compared with corresponding TRAIN view(s).",
            "scope_note": "Counts are computed only from rows labeled $DELETE with operation type duplicate; they do not infer untagged naturally occurring repetitions.",
        },
        "label_distribution": {
            view: {
                "tags": dict(sorted(tag_counts[view].items())),
                "families": dict(sorted(family_counts[view].items())),
            }
            for view in VIEW_FILES
        },
        "label_construction": {
            "row_level_label_distribution_semantics": "correction_tags/error_families counts are GEG row-level labels from production Parquet; they are not GEC per-source-token label frequencies.",
            "global_gec_token_label_frequency_status": "not recomputed; all tagged-cache rows were not aligned in this audit.",
            "duplicate_row_gec_token_label_scope": "canonical align_pair labels were derived for every row tagged $DELETE; per-view token label counts are included under duplicate_word_data.by_view.",
            "tag_registry_path": str(TAG_REGISTRY_PATH.relative_to(ROOT)),
            "registered_tag_count": len(registry),
            "registered_tag_ids": sorted(registry),
            "family_map": dict(sorted(registry.items())),
            "row_contract_checks": {view: dict(sorted(invariants[view].items())) for view in VIEW_FILES},
            "operation_type_counts": {view: dict(sorted(operation_counts[view].items())) for view in VIEW_FILES},
        },
        "duplicate_word_generator_scope": generator_duplicate_scope,
        "final_train_human_review_sample": validation_sample,
        "previous_audits_documentary_only": _reported_findings(),
        "source_report_hashes": _read_report_sources(),
        "repository_state": {
            "Filly": _repo_state(ROOT / "Filly", [
                "backend/scripts/audit_duplicate_data.py", "backend/reports/duplicate_data_"
            ]),
            "Grammar-Error-Generator": _repo_state(GEG_ROOT, []),
            "Grammar-Error-Correction": _repo_state(GEC_ROOT, []),
        },
        "samples": {
            "train_stage3_delete_examples": len(duplicate_example_rows),
            "dev_stage3_stress_examples": len(stress_rows),
            "train_stage3_delete_example_selection": {
                "scope": "Stage 3 TRAIN rows labeled $DELETE with generation_operation.type=duplicate",
                "selection_seed": AUDIT_SEED,
                "selection_rule": "Ascending SHA-256 rank of seed, purpose, and pair_id; first 20 rows.",
                "end_to_end_replay_check": True,
            },
            "dev_stress_selection": {
                "scope": "Stage 3 DEV only; 100 errorful selected round-robin across tags plus 20 identity rows",
                "seed": AUDIT_SEED,
                "errorful_count": sum(1 for row in stress_rows if row.get("is_errorful") is True),
                "identity_count": sum(1 for row in stress_rows if row.get("is_errorful") is not True),
                "tag_counts": dict(sorted(Counter(
                    str((row.get("correction_tags") or ["__none__"])[0])
                    for row in stress_rows if row.get("is_errorful") is True
                ).items())),
            },
        },
        "limitations": [
            "The four staged production views were independently hashed and audited; locked synthetic-test rows were not read.",
            "The prior Phase 10 report's test-side duplicate and split-isolation statements are documentary claims, not recomputed here.",
            "Lexical coverage is exact word-form overlap, not tokenizer subword coverage, grammaticality, or Filipino-language certification.",
            "The final 1,000-row human-review export is purposive and its six reviewer fields remain blank; it is not expert validation.",
            "Near-duplicate paraphrase and semantic leakage checks are not included; source document and clean ID grouping are the audited split units.",
        ],
    }

    duplicate_example_rows = sorted(duplicate_example_rows, key=lambda row: _stable_rank(row, "train-delete-example"))
    example_headers = list(duplicate_example_csv_row(duplicate_example_rows[0], 1, replay_validator, gec_aligner).keys()) if duplicate_example_rows else []
    with (output_dir / "duplicate_data_duplicate_examples.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=example_headers)
        writer.writeheader()
        for rank, row in enumerate(duplicate_example_rows, start=1):
            writer.writerow(duplicate_example_csv_row(row, rank, replay_validator, gec_aligner))

    stress_headers = list(sample_csv_row(stress_rows[0], "dev_stage3_stress", 1).keys()) if stress_rows else []
    with (output_dir / "duplicate_data_dev_stress.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=stress_headers)
        writer.writeheader()
        for rank, row in enumerate(stress_rows, start=1):
            writer.writerow(sample_csv_row(row, "dev_stage3_stress", rank))

    review_headers = list(validation_sample_examples[0].keys()) if validation_sample_examples else []
    with (output_dir / "duplicate_data_final_train_examples.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=review_headers)
        writer.writeheader()
        writer.writerows(validation_sample_examples)

    tag_rows = []
    for view, counts in sorted(tag_counts.items()):
        total_errorful = max(1, sum(counts.values()))
        for tag, count in sorted(counts.items()):
            tag_rows.append({
                "view": view,
                "tag": tag,
                "family": registry.get(tag, "UNREGISTERED"),
                "count": count,
                "share_of_errorful_rows_percent": round(100.0 * count / total_errorful, 6),
            })
    with (output_dir / "duplicate_data_tag_distribution.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["view", "tag", "family", "count", "share_of_errorful_rows_percent"])
        writer.writeheader()
        writer.writerows(tag_rows)

    duplicate_distribution_rows = []
    distribution_fields = (
        ("token_form", "token_forms"),
        ("operation_correct_form", "operation_correct_forms"),
        ("adjacent_duplicate_bigram", "adjacent_bigrams"),
        ("position", "word_positions"),
        ("relative_position", "relative_positions"),
        ("sentence_length_bucket", "sentence_length_buckets"),
        ("previous_context_token", "previous_tokens"),
        ("next_context_token", "next_tokens"),
        ("punctuation_context", "punctuation_contexts"),
    )
    for view, metrics in duplicate_stats.items():
        total_delete = max(1, metrics["delete_rows"])
        for statistic, counter_name in distribution_fields:
            for value, count in sorted(metrics[counter_name].items(), key=lambda pair: (-pair[1], pair[0])):
                duplicate_distribution_rows.append({
                    "view": view,
                    "statistic": statistic,
                    "value": value,
                    "count": count,
                    "share_of_delete_rows_percent": round(100.0 * count / total_delete, 6),
                })
    with (output_dir / "duplicate_data_duplicate_token_distribution.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["view", "statistic", "value", "count", "share_of_delete_rows_percent"])
        writer.writeheader()
        writer.writerows(duplicate_distribution_rows)

    report_json_path = output_dir / "duplicate_data_report.json"
    report_json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_md_path = output_dir / "duplicate_data_report.md"
    report_md_path.write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    views = report["views"]
    checkpoint = report["checkpoint_provenance"]
    duplicate = report["duplicate_word_data"]
    lines = [
        "# FILLY duplicate-data audit",
        "",
        f"Generated {report['generated_at_utc']}. This read-only audit hashes and scans the recovered production TRAIN/DEV Parquets.",
        "",
        f"Checkpoint evidence binds Stage 3 TRAIN to {checkpoint['source_train_rows_consumed']:,} rows ({checkpoint['source_errorful_stage3_train_rows']:,} errorful; {checkpoint['source_identity_stage3_train_rows']:,} identity) and DEV to {checkpoint['source_dev_rows_consumed']:,}. Its phase manifest SHA-256 is `{checkpoint['phase10_manifest_sha256']}`. The evidence records `synthetic_test_accessed=false`.",
        "",
        "All four available Stage 2/Stage 3 TRAIN/DEV copies match their compatibility-manifest hashes. Synthetic-test rows were not opened; test counts and hashes are metadata only. Stage 3 TRAIN/DEV are the checkpoint inputs; Stage 2 views are included to assess broader support and coverage.",
        "",
        "## Duplicate-generator finding",
        "",
        f"The GEG `$DELETE` path is labeled `duplicate_word` and is implemented by `_duplicate` in `{report['duplicate_word_generator_scope']['source_path']}`. It only duplicates exact, unprefixed/unaffixed members of its {report['duplicate_word_generator_scope']['provisional_context_word_count']}-word context set; it rejects the first and last word positions. The observed task therefore has no open-class or sentence-boundary duplicate labels by construction. This is a data-support limitation; the audit does not attribute model errors to it without prediction-linked evidence.",
        "",
        "| View | Rows | `$DELETE` rows | % all rows | % errorful | Unique token forms | Unique adjacent duplicate bigrams |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for view in VIEW_FILES:
        item = views[view]
        metrics = duplicate["by_view"][view]
        count = metrics["delete_label_rows"]
        lines.append(f"| {view} | {item['row_count']:,} | {count:,} | {100 * count / max(1, item['row_count']):.4f}% | {100 * count / max(1, item['errorful_rows']):.4f}% | {metrics['unique_duplicate_token_forms']:,} | {metrics['unique_adjacent_duplicate_bigrams']:,} |")
    lines.extend([
        "",
        "Duplicate-token frequency, position, neighboring context, punctuation context, and target sentence-length counts are in `duplicate_data_duplicate_token_distribution.csv`. Top forms and bigrams are in JSON. The operation surface and source-to-target replay are checked against each row.",
        "",
        "### Train-to-DEV duplicate-token coverage",
        "",
        "| Audited views | Measure | TRAIN types | DEV types | Shared | DEV type coverage | DEV occurrences seen in TRAIN | DEV occurrence coverage |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for scope, label in (("stage3_model_view", "Stage 3 TRAIN → Stage 3 DEV"), ("all_production_train_views", "Stage 2+3 TRAIN → Stage 2+3 DEV")):
        for metric, metric_label in (("duplicate_word_forms", "duplicate token forms"), ("duplicate_adjacent_bigrams", "immediate duplicate bigrams")):
            value = duplicate["train_dev_seen_token_coverage"][scope][metric]
            lines.append(f"| {label} | {metric_label} | {value['train_unique_types']:,} | {value['dev_unique_types']:,} | {value['shared_types']:,} | {value['dev_type_coverage_percent']:.4f}% | {value['dev_seen_occurrences']:,}/{value['dev_occurrences']:,} | {value['dev_occurrence_coverage_percent']:.4f}% |")
    lines.extend([
        "",
        "Coverage counts casefolded duplicate token forms and immediate doubled-word bigrams only among labeled `$DELETE` rows. It does not measure tokenizer subword coverage or detect untagged natural repetitions.",
        "",
        "### End-to-end examples",
        "",
        f"`duplicate_data_duplicate_examples.csv` contains {report['samples']['train_stage3_delete_examples']} deterministic Stage 3 TRAIN `$DELETE` examples, SHA-256-ranked by pair ID. Each includes source, target, operation, spans, duplicated surface, context/position, replayed target, and replay/span checks.",
        "",
        "### Exact duplicates and split isolation",
        "",
        "Text keys are NFC-normalized, whitespace-collapsed, casefolded, then hashed. Pair IDs, clean IDs, source-document IDs, source text, target text, and exact source/target pairs are compared across TRAIN and DEV.",
        "",
        "| Key | TRAIN unique | DEV unique | Shared TRAIN/DEV |",
        "|---|---:|---:|---:|",
    ])
    for key, value in report["train_dev_overlap"].items():
        lines.append(f"| {key} | {value['train_unique_values']:,} | {value['dev_unique_values']:,} | {value['train_dev_shared_values']:,} |")
    lines.extend([
        "",
        "Within-view repeat counts and Stage 2/Stage 3 overlap are in JSON. Repeated clean IDs or source-document IDs inside a split can represent multiple generated examples from the same clean source; they are not equivalent to duplicate training pairs.",
        "",
        "### Labels and row verification",
        "",
        f"The tag registry has {report['label_construction']['registered_tag_count']} tags. All errorful rows were checked for tag/family cardinality, tag-to-family mapping, one-error count, and row contract. Every `$DELETE` row also gets GEG replay/span verification and canonical GEC `align_pair` labels. Row-level GEG tag counts are in `duplicate_data_tag_distribution.csv`; duplicate-row GEC token-label counts are in JSON. Global KEEP/all-token label frequencies were not recomputed.",
        "",
        "General alphabetic word-form overlap remains under `lexical_coverage` in JSON. It is separate from the duplicate-token coverage above.",
        "",
        "### Provenance and limits",
        "",
        "Production manifest and checkpoint hashes are recorded in JSON. Synthetic-test descriptors are metadata-only; no test rows were read. The previous Phase 10 full-data report is documentary evidence only and was not used to infer duplicate-token findings.",
        "",
        f"`duplicate_data_dev_stress.csv` contains {report['samples']['dev_stage3_stress_examples']} deterministic Stage 3 DEV examples (100 errorful rows across labels plus 20 identity rows), supplied for the separate inference audit.",
        "",
        "This audit characterizes tagged data support and integrity. It does not establish that generator restrictions caused a model prediction error. Exact normalized equality checks do not detect paraphrase-level leakage; synthetic-test duplicate rates were not recomputed.",
        "",
    ])
    return "\n".join(lines)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "Filly" / "backend" / "reports",
        help="Output directory for duplicate_data* artifacts.",
    )
    args = parser.parse_args(argv)
    report = audit(args.output_dir.resolve())
    print(json.dumps({
        "status": "complete",
        "output_dir": str(args.output_dir.resolve()),
        "views": {name: item["row_count"] for name, item in report["views"].items()},
        "train_dev_overlap": {
            key: value["train_dev_shared_values"]
            for key, value in report["train_dev_overlap"].items()
        },
        "dev_stress_examples": report["samples"]["dev_stage3_stress_examples"],
        "synthetic_test_rows_read": report["scope"]["synthetic_test_rows_read"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
