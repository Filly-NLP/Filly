"""Generate frozen local normalizer candidates for the 8,199-row tuning set.

This script intentionally performs no GEC inference. It reads the already
prepared synthetic challenge, applies a small fixed set of runtime normalizer
configurations to ``non_normalized_input``, and writes one long-form Parquet.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_INPUT = REPO / "reports" / "mock_defense_colab_eval_20261119" / "input" / "normalizer_outputs.parquet"
EXPECTED_INPUT_SHA256 = "29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f"
EXPECTED_SOURCE_DATASET_SHA256 = "c9b984f0e986907a6dc0c993a75bc28a2f63238a18d2fcae68416ffc8330ce91"
EXPECTED_ROWS = 8199
EXPECTED_CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
CHECKPOINT_PATH = Path(r"C:\Users\admin\Downloads\epoch_002.pt")
OUTPUT_DIR = HERE

BACKEND = REPO / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
GEC_SCORER_SOURCE = REPO.parent / "Grammar-Error-Correction" / "src"
if str(GEC_SCORER_SOURCE) not in sys.path:
    sys.path.insert(0, str(GEC_SCORER_SOURCE))

from filly_gec.evaluation.edit_metrics import _final_output_edit_sets, _prf, final_output_edit_counts

CANDIDATES: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "candidate_current",
        {
            "max_edit_distance": 2,
            "minimum_token_length_for_dld2": None,
            "use_curated_mappings": True,
        },
    ),
    (
        "candidate_short_lt3_ed1",
        {
            "max_edit_distance": 2,
            "minimum_token_length_for_dld2": 3,
            "use_curated_mappings": True,
        },
    ),
    (
        "candidate_short_gate",
        {
            "max_edit_distance": 2,
            "minimum_token_length_for_dld2": 4,
            "use_curated_mappings": True,
        },
    ),
    (
        "candidate_short_lt5_ed1",
        {
            "max_edit_distance": 2,
            "minimum_token_length_for_dld2": 5,
            "use_curated_mappings": True,
        },
    ),
)

TOKEN_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)
DIAGNOSTIC_LENGTH_BINS = ((1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 4, "4"), (5, 10**9, "5+"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sample_id_hash(sample_ids: list[str]) -> str:
    return hashlib.sha256("".join(f"{sample_id}\n" for sample_id in sample_ids).encode("utf-8")).hexdigest()


def length_bin(length: int) -> str:
    for low, high, name in DIAGNOSTIC_LENGTH_BINS:
        if low <= length <= high:
            return name
    return "other"


def token_values(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def token_edit_count(left: str, right: str) -> int:
    a = token_values(left)
    b = token_values(right)
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    edits = 0
    for operation, a0, a1, b0, b1 in matcher.get_opcodes():
        if operation == "replace":
            edits += max(a1 - a0, b1 - b0)
        elif operation == "delete":
            edits += a1 - a0
        elif operation == "insert":
            edits += b1 - b0
    return edits


def load_runtime_normalizer(repo: Path):
    backend = repo / "backend"
    if str(backend) not in sys.path:
        sys.path.insert(0, str(backend))
    from app.services.normalizer import FilipinoNormalizer

    return FilipinoNormalizer


def make_normalizers(repo: Path):
    normalizer_class = load_runtime_normalizer(repo)
    return {
        name: normalizer_class(**config)
        for name, config in CANDIDATES
    }


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < span_end and end > span_start for span_start, span_end in spans)


def automatic_attempts(text: str, normalizer: Any) -> list[tuple[str, int]]:
    """Mirror normalize_text eligibility and return attempted auto tokens."""
    protected_spans = normalizer_module_protected_spans(text)
    curated_spans: list[tuple[int, int]] = []
    if normalizer.use_curated_mappings and normalizer._curated_pattern is not None:
        for match in normalizer._curated_pattern.finditer(text):
            start, end = match.span()
            if not _overlaps(start, end, protected_spans):
                key = " ".join(match.group().strip().split()).casefold()
                if key in normalizer.curated_mappings:
                    curated_spans.append((start, end))

    result: list[tuple[str, int]] = []
    index = 0
    while index < len(text):
        if not text[index].isalpha():
            index += 1
            continue
        start = index
        index += 1
        while index < len(text) and normalizer_module_is_word_letter(text[index]):
            index += 1
        end = index
        if _overlaps(start, end, curated_spans):
            continue
        if (start > 0 and (text[start - 1].isdigit() or text[start - 1] == "_")) or (
            end < len(text) and (text[end].isdigit() or text[end] == "_")
        ):
            continue
        if _overlaps(start, end, protected_spans):
            continue
        word = text[start:end]
        lowered = word.lower()
        if 2 <= len(lowered) <= 128 and lowered not in normalizer.vocabulary:
            result.append((word, len(word)))
    return result


def _normalizer_helpers():
    from app.services.normalizer import _is_word_letter, _protected_spans

    return _is_word_letter, _protected_spans


normalizer_module_is_word_letter, normalizer_module_protected_spans = _normalizer_helpers()


def write_csv(path: Path, records: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def write_candidate_parquet(rows: list[dict[str, Any]], path: Path) -> None:
    """Write a deterministic Zstandard Parquet for a row sequence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(
        path, compression="zstd", statistics=True, row_group_size=8192
    )


def validate_candidate_rows(
    candidate_rows: list[dict[str, Any]],
    source_rows: list[dict[str, Any]],
    candidates: tuple[tuple[str, dict[str, Any]], ...] = CANDIDATES,
) -> None:
    """Check candidate-major order and common-source invariants."""
    expected_ids = [row["sample_id"] for row in source_rows]
    expected_count = len(source_rows) * len(candidates)
    if len(candidate_rows) != expected_count:
        raise ValueError(f"Expected {expected_count} long-form rows, got {len(candidate_rows)}")
    for index, (candidate, _config) in enumerate(candidates):
        block = candidate_rows[index * len(source_rows) : (index + 1) * len(source_rows)]
        if [row.get("candidate_name") for row in block] != [candidate] * len(source_rows):
            raise ValueError(f"Candidate block {candidate} is out of order")
        if [row.get("sample_id") for row in block] != expected_ids:
            raise ValueError(f"Sample ID order changed in {candidate}")
        for column in ("non_normalized_input", "grammar_target", "primary_noise_type"):
            if [row.get(column) for row in block] != [row.get(column) for row in source_rows]:
                raise ValueError(f"{column} changed in {candidate}")
        if any(row.get("candidate_normalizer_output") is None for row in block):
            raise ValueError(f"Candidate output is missing in {candidate}")


def collect_diagnostics(
    source_rows: list[dict[str, Any]],
    output_rows: list[dict[str, Any]],
    normalizers: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    counts: list[dict[str, Any]] = []
    token_summary: list[dict[str, Any]] = []
    blocked_examples: list[dict[str, Any]] = []
    row_lookup = {row["sample_id"]: row for row in source_rows}
    overall: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    token_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    blocked_example_counts: Counter[tuple[str, str]] = Counter()

    current_normalizer = normalizers["candidate_current"]
    for item in output_rows:
        candidate = item["candidate_name"]
        src = row_lookup[item["sample_id"]]
        source = item["non_normalized_input"] or ""
        output = item["candidate_normalizer_output"] or ""
        delta_base = src.get("normalizer_output") or ""
        changes = item["_changes"]
        changed_sentence = output != source
        runtime_diff_sentence = output != delta_base
        runtime_token_delta = token_edit_count(output, delta_base)
        row_noise = item["primary_noise_type"]

        def add(group_type: str, group_value: str, *, changed_tokens: int, sentence_changed: bool) -> None:
            counter = overall[(candidate, group_type, group_value)]
            counter["changed_tokens"] += changed_tokens
            counter["changed_sentences"] += int(sentence_changed)

        add("overall", "ALL", changed_tokens=sum(len(token_values(change.word)) for change in changes), sentence_changed=changed_sentence)
        add("noise_type", row_noise, changed_tokens=sum(len(token_values(change.word)) for change in changes), sentence_changed=changed_sentence)
        add("runtime_baseline_delta", "ALL", changed_tokens=runtime_token_delta, sentence_changed=runtime_diff_sentence)

        changed_tokens = sum(len(token_values(change.word)) for change in changes)
        automatic = [change for change in changes if getattr(change, "strategy", "") == "ngram_dld"]
        curated = [change for change in changes if getattr(change, "strategy", "") == "curated_rule"]
        for strategy_name, strategy_changes in (("automatic", automatic), ("curated", curated)):
            add(
                "strategy",
                strategy_name,
                changed_tokens=sum(len(token_values(change.word)) for change in strategy_changes),
                sentence_changed=bool(strategy_changes),
            )
        changed_tokens_by_bin: Counter[str] = Counter()
        for change in changes:
            words = token_values(change.word)
            for word in words:
                changed_tokens_by_bin[length_bin(len(word))] += 1
        for bin_name, bin_count in changed_tokens_by_bin.items():
            add("token_length", bin_name, changed_tokens=bin_count, sentence_changed=changed_sentence)
        for change in automatic:
            for word in token_values(change.word):
                token_counts[(candidate, length_bin(len(word)))]["accepted_automatic_normalizations"] += 1
        for change in curated:
            for word in token_values(change.word):
                token_counts[(candidate, length_bin(len(word)))]["curated_mapping_tokens"] += 1

        attempts = automatic_attempts(source, normalizers[candidate])
        for word, length in attempts:
            token_counts[(candidate, length_bin(length))]["normalization_attempts"] += 1
        for original, length in automatic_attempts(source, current_normalizer):
            current_output, distance = current_normalizer._normalize_automatic(original)
            candidate_output, _candidate_distance = normalizers[candidate]._normalize_automatic(original)
            if current_output != original and candidate_output == original:
                bin_name = length_bin(length)
                token_counts[(candidate, bin_name)]["blocked_automatic_normalizations"] += 1
                example_key = (candidate, bin_name)
                if blocked_example_counts[example_key] < 100:
                    blocked_examples.append(
                        {
                            "candidate_name": candidate,
                            "sample_id": item["sample_id"],
                            "primary_noise_type": row_noise,
                            "token_length": length,
                            "source_token": original,
                            "current_automatic_suggestion": current_output,
                            "edit_distance": distance,
                            "non_normalized_input": source,
                            "grammar_target": item["grammar_target"],
                            "reason": "short_token_dld2_gate",
                        }
                    )
                    blocked_example_counts[example_key] += 1

    for (candidate, group_type, group_value), stats in sorted(overall.items()):
        counts.append(
            {
                "candidate_name": candidate,
                "group_type": group_type,
                "group_value": group_value,
                "changed_tokens": stats["changed_tokens"],
                "changed_sentences": stats["changed_sentences"],
            }
        )

    for candidate, _config in CANDIDATES:
        for _low, _high, bin_name in DIAGNOSTIC_LENGTH_BINS:
            stats = token_counts[(candidate, bin_name)]
            token_summary.append(
                {
                    "candidate_name": candidate,
                    "token_length_bin": bin_name,
                    "normalization_attempts": stats["normalization_attempts"],
                    "accepted_automatic_normalizations": stats["accepted_automatic_normalizations"],
                    "blocked_automatic_normalizations": stats["blocked_automatic_normalizations"],
                    "abstentions_introduced": stats["blocked_automatic_normalizations"],
                    "curated_mappings": stats["curated_mapping_tokens"],
                }
            )
    return counts, token_summary, blocked_examples


def collect_normalizer_only_metrics(
    source_rows: list[dict[str, Any]],
    output_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Use canonical edit scoring against normalized_reference, never grammar_target."""
    source_lookup = {row["sample_id"]: row for row in source_rows}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in output_rows:
        source_row = source_lookup[item["sample_id"]]
        reference = source_row.get("normalized_reference")
        if not isinstance(reference, str):
            raise ValueError(f"Missing normalized_reference label for {item['sample_id']}")
        raw_source = item["non_normalized_input"]
        prediction = item["candidate_normalizer_output"]
        edits = final_output_edit_counts(raw_source, reference, prediction)
        errors_after = sum(_final_output_edit_sets(prediction, reference).values())
        grouped[(item["candidate_name"], item["primary_noise_type"])].append(
            {
                **edits,
                "errors_before": edits["gold_edit_count"],
                "errors_after": errors_after,
                "exact": prediction == reference,
            }
        )

    result: list[dict[str, Any]] = []
    candidate_names = [name for name, _config in CANDIDATES]
    noise_types = sorted({row["primary_noise_type"] for row in source_rows})
    for candidate in candidate_names:
        for noise_type in noise_types + ["OVERALL"]:
            rows = (
                [score for (name, group), scores in grouped.items() if name == candidate for score in scores]
                if noise_type == "OVERALL"
                else grouped[(candidate, noise_type)]
            )
            tp = sum(row["tp"] for row in rows)
            fp = sum(row["fp"] for row in rows)
            fn = sum(row["fn"] for row in rows)
            before = sum(row["errors_before"] for row in rows)
            after = sum(row["errors_after"] for row in rows)
            precision = tp / (tp + fp) if tp + fp else None
            recall = tp / (tp + fn) if tp + fn else None
            f05 = float(_prf(tp, fp, fn, beta=0.5)["f0_5"]) if precision is not None and recall is not None else None
            result.append(
                {
                    "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING_NORMALIZER_ONLY",
                    "metric_scope": "normalizer_only_source_to_normalized_reference",
                    "candidate_name": candidate,
                    "noise_type": noise_type,
                    "rows": len(rows),
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                    "Precision": precision,
                    "Recall": recall,
                    "F0.5": f05,
                    "E_before": before,
                    "E_after": after,
                    "ERR_percent": (before - after) / before * 100 if before else None,
                    "sentence_exact_count": sum(row["exact"] for row in rows),
                    "sentence_exact_rate": sum(row["exact"] for row in rows) / len(rows) if rows else None,
                    "source_field": "non_normalized_input",
                    "target_field": "normalized_reference",
                    "prediction_field": "candidate_normalizer_output",
                }
            )
    return result


def generate(input_path: Path, output_dir: Path) -> dict[str, Any]:
    actual_input_sha = sha256_file(input_path)
    if actual_input_sha != EXPECTED_INPUT_SHA256:
        raise ValueError(f"Prepared challenge SHA-256 mismatch: {actual_input_sha}")
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Required Stage 3 checkpoint is missing: {CHECKPOINT_PATH}")
    checkpoint_sha = sha256_file(CHECKPOINT_PATH)
    if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(f"Stage 3 checkpoint SHA-256 mismatch: {checkpoint_sha}")

    df = pl.read_parquet(input_path)
    rows = df.to_dicts()
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} frozen challenge rows, found {len(rows)}")
    required = {
        "sample_id", "canonical_test_row_id", "primary_noise_type",
        "non_normalized_input", "grammar_target", "normalizer_output", "normalized_reference",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Prepared challenge is missing columns: {sorted(missing)}")
    sample_ids = [str(row["sample_id"]) for row in rows]
    if any(not value for value in sample_ids) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Challenge sample IDs must be nonempty and unique")
    if len({row["canonical_test_row_id"] for row in rows}) != EXPECTED_ROWS:
        raise ValueError("Canonical test row IDs must be present and unique")
    for column in ("non_normalized_input", "grammar_target", "primary_noise_type"):
        if any(row.get(column) is None for row in rows):
            raise ValueError(f"Challenge field {column} contains missing values")

    normalizers = make_normalizers(REPO)
    # Validate that the current candidate reproduces the already frozen runtime
    # normalizer output before using it as the comparison baseline.
    generated: list[dict[str, Any]] = []
    cache_by_candidate: dict[str, dict[str, tuple[str, list[Any]]]] = {name: {} for name, _ in CANDIDATES}
    candidate_replay: dict[str, int] = {name: 0 for name, _ in CANDIDATES}
    for candidate, config in CANDIDATES:
        config_json = stable_json(config)
        for row in rows:
            source = row["non_normalized_input"]
            cached = cache_by_candidate[candidate].get(source)
            if cached is None:
                cached = normalizers[candidate].normalize_text(source)
                cache_by_candidate[candidate][source] = cached
            output, changes = cached
            candidate_replay[candidate] += int(output == (row.get("normalizer_output") or ""))
            record = {
                "sample_id": row["sample_id"],
                "canonical_test_row_id": row["canonical_test_row_id"],
                "primary_noise_type": row["primary_noise_type"],
                "non_normalized_input": source,
                "grammar_target": row["grammar_target"],
                "candidate_name": candidate,
                "candidate_config_json": config_json,
                "candidate_normalizer_output": output,
                "normalized_reference": row.get("normalized_reference"),
                "expected_gec_tags_json": row.get("expected_gec_tags_json"),
                "gold_gec_edits_json": row.get("gold_gec_edits_json"),
                "gold_normalization_edits_json": row.get("gold_normalization_edits_json"),
                "gec_edit_spans_json": row.get("gec_edit_spans_json"),
                "gec_edit_count": row.get("gec_edit_count"),
                "historical_normalizer_output": row.get("normalizer_output"),
                "_changes": changes,
            }
            generated.append(record)

    if candidate_replay["candidate_current"] != EXPECTED_ROWS:
        raise ValueError(
            "candidate_current did not replay the frozen historical normalizer output "
            f"({candidate_replay['candidate_current']}/{EXPECTED_ROWS} rows match)"
        )

    counts, token_summary, blocked_examples = collect_diagnostics(rows, generated, normalizers)
    normalizer_only_metrics = collect_normalizer_only_metrics(rows, generated)
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / "candidate_normalizer_inputs.parquet"
    artifact_rows = [{key: value for key, value in record.items() if key != "_changes"} for record in generated]
    write_candidate_parquet(artifact_rows, parquet_path)

    # Re-read and validate the canonical output, including candidate order and
    # every common-source field, before recording the artifact digest.
    frozen = pl.read_parquet(parquet_path)
    if frozen.height != EXPECTED_ROWS * len(CANDIDATES):
        raise ValueError(f"Candidate artifact has {frozen.height} rows")
    frozen_rows = frozen.to_dicts()
    validate_candidate_rows(frozen_rows, rows)

    counts_path = output_dir / "candidate_normalizer_change_counts.csv"
    token_path = output_dir / "candidate_token_length_summary.csv"
    examples_path = output_dir / "candidate_normalizer_change_examples.csv"
    metrics_path = output_dir / "candidate_normalizer_only_metrics.csv"
    write_csv(counts_path, counts, ["candidate_name", "group_type", "group_value", "changed_tokens", "changed_sentences"])
    write_csv(token_path, token_summary, ["candidate_name", "token_length_bin", "normalization_attempts", "accepted_automatic_normalizations", "blocked_automatic_normalizations", "abstentions_introduced", "curated_mappings"])
    write_csv(examples_path, blocked_examples, ["candidate_name", "sample_id", "primary_noise_type", "token_length", "source_token", "current_automatic_suggestion", "edit_distance", "non_normalized_input", "grammar_target", "reason"])
    write_csv(metrics_path, normalizer_only_metrics, list(normalizer_only_metrics[0]))

    normalizer_source = REPO / "backend" / "app" / "services" / "normalizer.py"
    generator_source = Path(__file__).resolve()
    artifact_dir = REPO / "backend" / "artifacts" / "normalizer"
    source_hashes = {"normalizer.py": sha256_file(normalizer_source)}
    artifact_hashes = {
        name: sha256_file(artifact_dir / name)
        for name in ("rules.json", "vocabulary.txt", "metadata.json", "curated_mappings.json")
    }
    artifact_hash = sha256_file(parquet_path)
    run_timestamp = datetime.now(timezone.utc).isoformat()
    manifest = {
        "status": "LOCAL_CANDIDATE_INPUTS_FROZEN",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
        "challenge_name": "mock_defense_synthetic_challenge_8199",
        "source_dataset_sha256": EXPECTED_SOURCE_DATASET_SHA256,
        "input_prepared_challenge_path": str(input_path.resolve()),
        "input_prepared_challenge_sha256": actual_input_sha,
        "expected_input_prepared_challenge_sha256": EXPECTED_INPUT_SHA256,
        "candidate_artifact_path": str(parquet_path.resolve()),
        "candidate_output_sha256": artifact_hash,
        "candidate_artifact_rows": frozen.height,
        "rows_per_candidate": EXPECTED_ROWS,
        "candidate_count": len(CANDIDATES),
        "candidate_order": [name for name, _config in CANDIDATES],
        "candidates": [
            {
                "name": name,
                "configuration": config,
                "candidate_input_rows": EXPECTED_ROWS,
                "candidate_current_replay_matches": candidate_replay[name],
            }
            for name, config in CANDIDATES
        ],
        "normalizer_source_sha256": source_hashes,
        "candidate_generation_script_sha256": sha256_file(generator_source),
        "normalizer_artifact_sha256": artifact_hashes,
        "checkpoint_path": str(CHECKPOINT_PATH),
        "checkpoint_sha256": checkpoint_sha,
        "sample_id_order_sha256": sample_id_hash(sample_ids),
        "sample_id_order_hash_algorithm": "SHA256(UTF-8(sample_id + LF) for each row in order)",
        "long_form_layout": "candidate-major blocks; each block preserves the frozen challenge sample_id order",
        "scoring_source_field": "non_normalized_input",
        "candidate_model_input_field": "candidate_normalizer_output",
        "candidate_targets_are_model_input": False,
        "normalized_reference_is_scoring_only": True,
        "gec_inference_performed_locally": False,
        "generated_at_utc": run_timestamp,
        "output_files": {
            parquet_path.name: {"sha256": artifact_hash, "rows": frozen.height},
            counts_path.name: {"sha256": sha256_file(counts_path), "rows": len(counts)},
            token_path.name: {"sha256": sha256_file(token_path), "rows": len(token_summary)},
            examples_path.name: {"sha256": sha256_file(examples_path), "rows": len(blocked_examples)},
            metrics_path.name: {"sha256": sha256_file(metrics_path), "rows": len(normalizer_only_metrics)},
        },
    }
    manifest_path = output_dir / "candidate_normalizer_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    changed_by_candidate = {
        candidate: next(
            row for row in counts
            if row["candidate_name"] == candidate and row["group_type"] == "overall" and row["group_value"] == "ALL"
        )
        for candidate, _config in CANDIDATES
    }
    baseline_diffs = {
        candidate: next(
            row for row in counts
            if row["candidate_name"] == candidate and row["group_type"] == "runtime_baseline_delta" and row["group_value"] == "ALL"
        )
        for candidate, _config in CANDIDATES
    }
    report = [
        "# Local candidate generation summary",
        "",
        "Status: `LOCAL_CANDIDATE_INPUTS_FROZEN`.",
        "Metrics in this report describe normalizer-only behavior. No GEC inference or pipeline F0.5 was run locally.",
        "The 8,199-row synthetic challenge is a tuning set; any later model metrics must be labeled `PRELIMINARY_SYNTHETIC_TUNING`.",
        "",
        f"Prepared input SHA-256: `{actual_input_sha}` (expected `{EXPECTED_INPUT_SHA256}`).",
        f"Challenge source SHA-256 recorded from its existing manifest: `{EXPECTED_SOURCE_DATASET_SHA256}`.",
        f"Definitive Stage 3 checkpoint verified: `{checkpoint_sha}`.",
        f"Candidate artifact: `{parquet_path.name}`, {frozen.height:,} long-form rows, {len(CANDIDATES)} candidates, SHA-256 `{artifact_hash}`.",
        f"Sample ID order hash: `{sample_id_hash(sample_ids)}`.",
        "",
        "## Candidates and local diagnostics",
        "",
        "| Candidate | Configuration | Changed sentences | Changed tokens | Runtime normalizer sentence deltas | Runtime normalizer token deltas |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for candidate, config in CANDIDATES:
        changed = changed_by_candidate[candidate]
        delta = baseline_diffs[candidate]
        report.append(
            f"| `{candidate}` | `{stable_json(config)}` | {changed['changed_sentences']} | {changed['changed_tokens']} | {delta['changed_sentences']} | {delta['changed_tokens']} |"
        )
    report.extend(["", "## Short-token diagnosis", "", "| Candidate | Length | Automatic normalization attempts | Accepted automatic changes | Blocked automatic changes / abstentions | Curated mapping tokens |", "|---|---:|---:|---:|---:|---:|"])
    for row in token_summary:
        report.append(
            f"| `{row['candidate_name']}` | {row['token_length_bin']} | {row['normalization_attempts']} | {row['accepted_automatic_normalizations']} | {row['blocked_automatic_normalizations']} | {row['curated_mappings']} |"
        )
    report.extend(
        [
            "",
            "## Normalizer-only scoring",
            "",
            "These are normalizer-only edit metrics, scored with FILLY's canonical final-output scorer from `non_normalized_input` to the reference-only `normalized_reference`. They do not use `grammar_target` and are not pipeline GEC metrics.",
            "",
            "| Candidate | Noise type | TP | FP | FN | Precision | Recall | F0.5 | ERR (%) | Exact rate |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in normalizer_only_metrics:
        if row["noise_type"] != "OVERALL":
            continue
        report.append(
            f"| `{row['candidate_name']}` | Overall | {row['TP']} | {row['FP']} | {row['FN']} | {row['Precision']:.4f} | {row['Recall']:.4f} | {row['F0.5']:.4f} | {row['ERR_percent']:.2f} | {row['sentence_exact_rate']:.4f} |"
        )
    report.extend(
        [
            "",
            f"Blocked automatic transformation examples are in `{examples_path.name}` ({len(blocked_examples)} rows; capped at 100 per candidate and token-length bin).",
            "Curated whole-form mappings remain enabled for every candidate. The short-token gate applies only to automatic N-gram/DLD corrections.",
            "`normalized_reference`, expected GEC tags, and gold edits are retained for analysis only. The candidate model input is `candidate_normalizer_output`; scoring source remains `non_normalized_input`.",
            "",
            "## Output files",
            "",
            f"- `{parquet_path.name}` — long-form frozen candidate inputs.",
            f"- `{manifest_path.name}` — candidate configurations, source and artifact hashes, row-order hash, and output hashes.",
            f"- `{counts_path.name}` — changes by candidate, noise type, and token length, including deltas against the historical runtime normalizer output.",
            f"- `{token_path.name}` — attempts, accepted automatic changes, blocked changes, and curated changes for lengths 1, 2, 3, 4, and 5+.",
            f"- `{examples_path.name}` — examples where a short-token candidate blocked an automatic transformation.",
            f"- `{metrics_path.name}` — normalizer-only common-source metrics against `normalized_reference`; not a GEC pipeline score.",
        ]
    )
    (output_dir / "candidate_normalizer_generation_summary.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    manifest["output_files"]["candidate_normalizer_generation_summary.md"] = {
        "sha256": sha256_file(output_dir / "candidate_normalizer_generation_summary.md"),
        "rows": None,
    }
    manifest["output_files"][metrics_path.name] = {"sha256": sha256_file(metrics_path), "rows": len(normalizer_only_metrics)}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "status": manifest["status"],
        "artifact_path": str(parquet_path.resolve()),
        "artifact_sha256": artifact_hash,
        "rows": frozen.height,
        "candidate_count": len(CANDIDATES),
        "sample_id_order_sha256": sample_id_hash(sample_ids),
        "candidate_replay_matches": candidate_replay,
        "blocked_examples": len(blocked_examples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    print(json.dumps(generate(args.input, args.output_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
