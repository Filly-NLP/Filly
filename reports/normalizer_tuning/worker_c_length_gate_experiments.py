"""Evaluate short-token conservatism on the normalizer's DEV split only.

This research helper changes no production files and runs no GEC inference. It
uses the archive-backed deterministic validation split, excludes training
source overlaps, and scores the separate valid-word set. The gate keeps the
current DLD <= 2 policy for tokens whose length is at least the selected
minimum; shorter tokens may only use DLD <= 1. Curated whole-form rules keep
their current direct-match behavior.

Run from the FILLY repository root:
    python reports/normalizer_tuning/worker_c_length_gate_experiments.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = Path(__file__).resolve().with_name("worker_c_length_gate_results.csv")
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import evaluate_normalizer as evaluator  # noqa: E402
from app.services.normalizer import (  # noqa: E402
    _apply_case,
    _is_word_letter,
    _protected_spans,
    damerau_levenshtein_distance,
    FilipinoNormalizer,
)


def curated_key(word: str) -> str:
    return " ".join(word.strip().split()).casefold()


def normalize_automatic_with_gate(normalizer: Any, word: str, minimum_length: int) -> str:
    """Apply the automatic path, requiring DLD 1 for shorter tokens."""
    lowered = word.lower()
    if len(lowered) < 2 or len(lowered) > 128 or lowered in normalizer.vocabulary:
        return word

    generated = normalizer._collect_candidates(
        lowered,
        normalizer.rules,
        normalizer.max_ngram,
        normalizer.candidate_cutoff,
    )
    candidates = [
        candidate
        for candidate in generated
        if candidate.strip()
        and all(part.lower() in normalizer.vocabulary for part in candidate.strip().split())
    ]
    if not candidates:
        return word

    # Distance plus original candidate order reproduces the runtime's stable
    # nearest-candidate choice. The gate only changes the allowed distance.
    ranked = sorted(
        (damerau_levenshtein_distance(lowered, candidate), index, candidate)
        for index, candidate in enumerate(candidates)
    )
    distance, _order, best = ranked[0]
    allowed_distance = 2 if len(lowered) >= minimum_length else 1
    if best == lowered or distance > allowed_distance:
        return word
    return _apply_case(word, best.strip())


def normalize_word_with_gate(normalizer: Any, word: str, minimum_length: int) -> str:
    """Word API simulation, including the direct curated whole-form path."""
    key = curated_key(word)
    if key in normalizer.curated_mappings:
        return normalizer.normalize_word(word)
    return normalize_automatic_with_gate(normalizer, word, minimum_length)


def normalize_text_with_gate(normalizer: Any, text: str, minimum_length: int) -> str:
    """Mirror production normalize_text tokenization and span handling."""
    if not text:
        return text

    protected = _protected_spans(text)
    changes: list[tuple[int, int, str]] = []
    curated_spans: list[tuple[int, int]] = []
    if normalizer.use_curated_mappings and normalizer._curated_pattern is not None:
        for match in normalizer._curated_pattern.finditer(text):
            start, end = match.span()
            if any(start < right and end > left for left, right in protected):
                continue
            original = match.group()
            mapping = normalizer.curated_mappings.get(curated_key(original))
            if mapping is None:
                continue
            curated_spans.append((start, end))
            suggestion = _apply_case(original, str(mapping["normalized"]))
            if suggestion != original:
                changes.append((start, end, suggestion))

    index = 0
    while index < len(text):
        if not text[index].isalpha():
            index += 1
            continue
        start = index
        index += 1
        while index < len(text) and _is_word_letter(text[index]):
            index += 1
        end = index

        if any(start < right and end > left for left, right in curated_spans):
            continue
        if (start > 0 and (text[start - 1].isdigit() or text[start - 1] == "_")) or (
            end < len(text) and (text[end].isdigit() or text[end] == "_")
        ):
            continue
        if any(start < right and end > left for left, right in protected):
            continue

        original = text[start:end]
        suggestion = normalize_automatic_with_gate(normalizer, original, minimum_length)
        if suggestion != original:
            changes.append((start, end, suggestion))

    output = text
    changes.sort(key=lambda change: (change[0], change[1]))
    for start, end, suggestion in reversed(changes):
        output = output[:start] + suggestion + output[end:]
    return output


def score(pairs: list[Any], predictions: list[str]) -> dict[str, Any]:
    metrics = evaluator.compute_pair_metrics(pairs, predictions)
    tp = int(metrics["correct_changes"])
    fp = int(metrics["changed_predictions"]) - tp
    fn = int(metrics["normalization_needed"]) - tp
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f05 = (
        1.25 * precision * recall / (0.25 * precision + recall)
        if precision is not None and recall is not None and 0.25 * precision + recall
        else None
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f0_5": f05,
        "exact_correct": metrics["exact_match"]["correct"],
        "exact_n": metrics["pair_count"],
        "pair_metrics": metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--minimum-lengths",
        nargs="+",
        type=int,
        default=[2, 3, 4, 5, 6, 7],
        help="Minimum code-point length for allowing DLD 2 (default: 2 3 4 5 6 7)",
    )
    parser.add_argument("--output", type=Path, default=REPORT_PATH)
    args = parser.parse_args()
    if not args.minimum_lengths or any(value < 2 for value in args.minimum_lengths):
        parser.error("--minimum-lengths must contain integers of at least 2")

    archive_hash = hashlib.sha256(evaluator.SOURCE_ARCHIVE.read_bytes()).hexdigest()
    if archive_hash != evaluator.SOURCE_ARCHIVE_SHA256:
        raise ValueError("Normalizer source archive hash does not match the pinned evaluator value")

    training_pairs = evaluator.load_training_pairs()
    all_pairs = evaluator.load_archive_gold()
    nonoverlap_pairs, _excluded, overlap_counts = evaluator.filter_training_overlaps(
        all_pairs,
        training_pairs,
        exclude_source_overlaps=True,
    )
    validation_pairs, _reserved_pairs, partition = evaluator.deterministic_validation_test_split(
        nonoverlap_pairs
    )
    training_sources = {pair.source.lower() for pair in training_pairs}
    valid_words = evaluator.load_valid_words()

    # Disable the object's distance cap so each gate can apply its own
    # threshold after using exactly the same generated candidates.
    normalizer = evaluator._load_normalizer(
        evaluator.DEFAULT_ARTIFACT_DIR,
        max_edit_distance=None,
        use_curated_mappings=True,
    )
    baseline_normalizer = evaluator._load_normalizer(
        evaluator.DEFAULT_ARTIFACT_DIR,
        max_edit_distance=2,
        use_curated_mappings=True,
    )
    baseline_word_predictions = [baseline_normalizer.normalize_word(pair.source) for pair in validation_pairs]
    baseline_word_valid_predictions = [baseline_normalizer.normalize_word(word) for word in valid_words]
    baseline_text_predictions = [baseline_normalizer.normalize_text(pair.source)[0] for pair in validation_pairs]
    baseline_text_valid_predictions = [baseline_normalizer.normalize_text(word)[0] for word in valid_words]
    baseline_path_disagreements = sum(
        word_output != text_output
        for word_output, text_output in zip(baseline_word_predictions, baseline_text_predictions)
    )
    rows: list[dict[str, Any]] = []

    for minimum_length in args.minimum_lengths:
        configured_normalizer = FilipinoNormalizer(
            artifact_dir=evaluator.DEFAULT_ARTIFACT_DIR,
            max_edit_distance=2,
            minimum_token_length_for_dld2=minimum_length,
        )
        word_predictions = [
            configured_normalizer.normalize_word(pair.source)
            for pair in validation_pairs
        ]
        word_valid_predictions = [
            configured_normalizer.normalize_word(word)
            for word in valid_words
        ]
        text_predictions = [
            configured_normalizer.normalize_text(pair.source)[0]
            for pair in validation_pairs
        ]
        text_valid_predictions = [
            configured_normalizer.normalize_text(word)[0]
            for word in valid_words
        ]
        simulated_text_predictions = [
            normalize_text_with_gate(normalizer, pair.source, minimum_length)
            for pair in validation_pairs
        ]
        simulated_valid_predictions = [
            normalize_text_with_gate(normalizer, word, minimum_length)
            for word in valid_words
        ]
        if text_predictions != simulated_text_predictions:
            raise AssertionError("configured production text path differs from the independent gate replay")
        if text_valid_predictions != simulated_valid_predictions:
            raise AssertionError("configured valid-word text path differs from the independent gate replay")

        if minimum_length == 2 and word_predictions != baseline_word_predictions:
            raise AssertionError("min-length 2 gate did not reproduce the current word API predictions")
        if minimum_length == 2 and word_valid_predictions != baseline_word_valid_predictions:
            raise AssertionError("min-length 2 gate did not reproduce the current word API valid-word predictions")
        if minimum_length == 2 and text_predictions != baseline_text_predictions:
            raise AssertionError("min-length 2 gate did not reproduce production normalize_text predictions")
        if minimum_length == 2 and text_valid_predictions != baseline_text_valid_predictions:
            raise AssertionError("min-length 2 gate did not reproduce production normalize_text valid-word predictions")

        word_score = score(validation_pairs, word_predictions)
        text_score = score(validation_pairs, text_predictions)
        word_valid_score = evaluator.evaluate_valid_words(
            valid_words,
            word_valid_predictions,
            training_sources=training_sources,
        )
        text_valid_score = evaluator.evaluate_valid_words(
            valid_words,
            text_valid_predictions,
            training_sources=training_sources,
        )
        changed_curated = sum(
            output != word and curated_key(word) in normalizer.curated_mappings
            for word, output in zip(valid_words, text_valid_predictions)
            if word.lower() not in training_sources
        )
        blocked_tp = sum(
            baseline == pair.expected
            and baseline != pair.source
            and output == pair.source
            for pair, baseline, output in zip(validation_pairs, baseline_text_predictions, text_predictions)
        )
        blocked_fp = sum(
            baseline != pair.expected
            and baseline != pair.source
            and output == pair.source
            for pair, baseline, output in zip(validation_pairs, baseline_text_predictions, text_predictions)
        )
        rows.append(
            {
                "gate": "dld2_long_tokens_dld1_short_tokens",
                "minimum_length_for_dld2": minimum_length,
                "validation_pairs": len(validation_pairs),
                "text_tp": text_score["tp"],
                "text_fp": text_score["fp"],
                "text_fn": text_score["fn"],
                "text_precision": text_score["precision"],
                "text_recall": text_score["recall"],
                "text_f0_5": text_score["f0_5"],
                "text_exact_correct": text_score["exact_correct"],
                "text_exact_n": text_score["exact_n"],
                "word_api_tp": word_score["tp"],
                "word_api_fp": word_score["fp"],
                "word_api_fn": word_score["fn"],
                "word_api_precision": word_score["precision"],
                "word_api_recall": word_score["recall"],
                "word_api_f0_5": word_score["f0_5"],
                "word_api_exact_correct": word_score["exact_correct"],
                "word_api_exact_n": word_score["exact_n"],
                "blocked_baseline_tp": blocked_tp,
                "blocked_baseline_wrong_edits": blocked_fp,
                "text_valid_words_changed": text_valid_score["changed_valid_words"],
                "text_valid_words_evaluated": text_valid_score["evaluated_word_count"],
                "text_valid_word_change_rate": text_valid_score["false_positive_rate"]["rate"],
                "word_api_valid_words_changed": word_valid_score["changed_valid_words"],
                "word_api_valid_word_change_rate": word_valid_score["false_positive_rate"]["rate"],
                "valid_curated_changes": changed_curated,
                "word_text_path_disagreements": sum(
                    word_output != text_output
                    for word_output, text_output in zip(word_predictions, text_predictions)
                ),
            }
        )

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(
        json.dumps(
            {
                "status": "DEV_LENGTH_GATE_COMPLETE",
                "archive_sha256": archive_hash,
                "validation_pairs": len(validation_pairs),
                "partition_seed": partition["seed"],
                "nonoverlap_pair_count": len(nonoverlap_pairs),
                "overlap_counts": overlap_counts,
                "baseline_word_text_path_disagreements": baseline_path_disagreements,
                "valid_word_count": len(valid_words),
                "valid_word_source_overlaps_excluded": text_valid_score["train_source_overlaps_excluded"],
                "rows": rows,
                "output": str(output),
                "gec_inference": False,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
