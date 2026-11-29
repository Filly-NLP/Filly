"""Audit the morphology lexicon and score deterministic KEEP gates on DEV only.

This helper does not alter production code and does not invoke GEC. It validates
the base morphology resource against the generated runtime vocabulary, scores
four lexicon policies on the deterministic normalizer validation split using
the production ``normalize_text`` token boundaries, and compares the existing
length-four gate. No challenge data or hand-picked targets are read.

Run from the FILLY repository root:
    python reports/normalizer_tuning/worker_c_lexicon_gate_experiments.py
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = OUT_DIR / "worker_c_lexicon_gate_results.csv"
AUDIT_PATH = OUT_DIR / "worker_c_lexicon_resource_audit.json"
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


BASE_VOCAB_PATH = PROJECT_ROOT / "backend" / "normalization" / "data" / "base_vocabulary.txt"
METADATA_PATH = PROJECT_ROOT / "backend" / "artifacts" / "normalizer" / "metadata.json"


def read_morphology_records() -> tuple[bytes, list[dict[str, Any]]]:
    raw = BASE_VOCAB_PATH.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        # The upstream Tagalog stemmer resource is Latin-1 encoded.
        text = raw.decode("latin-1")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        record = ast.literal_eval(line)
        if not isinstance(record, dict) or not isinstance(record.get("word"), str):
            raise ValueError(f"Malformed morphology row at line {line_number}")
        records.append(record)
    return raw, records


def known_target(value: str, clean_lexicon: set[str]) -> bool:
    parts = value.strip().split()
    return bool(parts) and all(part.casefold() in clean_lexicon for part in parts)


def automatic_candidate(
    normalizer: FilipinoNormalizer, word: str
) -> tuple[str, int | None, bool]:
    """Return the current nearest automatic candidate and its ambiguity status."""
    lowered = word.lower()
    if len(lowered) < 2 or len(lowered) > 128 or lowered in normalizer.vocabulary:
        return word, None, False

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
        return word, None, False

    ranked = sorted(
        (damerau_levenshtein_distance(lowered, candidate), index, candidate)
        for index, candidate in enumerate(candidates)
    )
    distance, _index, best = ranked[0]
    unique_best = not any(
        other_distance == distance and other != best
        for other_distance, _other_index, other in ranked[1:]
    )
    if best == lowered or distance > (normalizer.max_edit_distance or 0):
        return word, distance, unique_best
    return _apply_case(word, best.strip()), distance, unique_best


def apply_policy_to_text(
    normalizer: FilipinoNormalizer,
    text: str,
    clean_lexicon: set[str],
    clean_surface_pattern: Any,
    policy: str,
) -> str:
    """Replay normalize_text with a deterministic lexicon decision policy."""
    if policy == "current":
        return normalizer.normalize_text(text)[0]
    if not text:
        return text

    protected = _protected_spans(text)
    changes: list[tuple[int, int, str]] = []
    curated_spans: list[tuple[int, int]] = []
    clean_spans: list[tuple[int, int]] = []

    # Protect attested punctuated surface forms before splitting tokens. This
    # matters for hyphenated dictionary words that normalize_text would split.
    if clean_surface_pattern is not None:
        for match in clean_surface_pattern.finditer(text):
            start, end = match.span()
            if any(start < right and end > left for left, right in protected):
                continue
            clean_spans.append((start, end))

    if normalizer.use_curated_mappings and normalizer._curated_pattern is not None:
        for match in normalizer._curated_pattern.finditer(text):
            start, end = match.span()
            if any(start < right and end > left for left, right in protected):
                continue
            original = match.group()
            key = " ".join(original.strip().split()).casefold()
            mapping = normalizer.curated_mappings.get(key)
            if mapping is None:
                continue
            curated_spans.append((start, end))

            # Exact-source KEEP has priority for every lexicon-backed variant.
            if key in clean_lexicon:
                continue
            candidate = str(mapping["normalized"])
            if policy in {"candidate_validation", "strong_evidence"} and not known_target(
                candidate, clean_lexicon
            ):
                continue
            suggestion = _apply_case(original, candidate)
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
        if any(start < right and end > left for left, right in clean_spans):
            continue
        if (start > 0 and (text[start - 1].isdigit() or text[start - 1] == "_")) or (
            end < len(text) and (text[end].isdigit() or text[end] == "_")
        ):
            continue
        if any(start < right and end > left for left, right in protected):
            continue

        original = text[start:end]
        lowered = original.lower()
        if lowered in clean_lexicon:
            # The automatic path already does this because the base lexicon is
            # part of normalizer.vocabulary; keep the explicit gate visible.
            continue

        if policy == "strong_evidence":
            candidate, distance, unique_best = automatic_candidate(normalizer, original)
            if candidate == original or distance is None or distance > 1 or not unique_best:
                continue
        else:
            candidate, _distance = normalizer._normalize_automatic(original)
            if candidate == original:
                continue

        if policy in {"candidate_validation", "strong_evidence"} and not known_target(
            candidate, clean_lexicon
        ):
            continue
        suggestion = _apply_case(original, candidate)
        if suggestion != original:
            changes.append((start, end, suggestion))

    output = text
    changes.sort(key=lambda item: (item[0], item[1]))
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
    errors_before = sum(pair.source != pair.expected for pair in pairs)
    errors_after = sum(output != pair.expected for pair, output in zip(pairs, predictions))
    exact = sum(output == pair.expected for pair, output in zip(pairs, predictions))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f0_5": f05,
        "exact_correct": exact,
        "exact_n": len(pairs),
        "normalizer_only_exact_err": (
            (errors_before - errors_after) / errors_before if errors_before else None
        ),
        "unnecessary_identity_changes": metrics["false_positive_changes"],
        "identity_rows": metrics["identity_rows"],
    }


def morphology_audit(
    records: list[dict[str, Any]],
    raw: bytes,
    normalizer: FilipinoNormalizer,
    validation_pairs: list[Any],
) -> dict[str, Any]:
    surfaces = [str(record["word"]).strip() for record in records]
    lower_surfaces = [surface.lower() for surface in surfaces]
    clean_lexicon = set(lower_surfaces)
    exact_counts = Counter(surfaces)
    lower_counts = Counter(lower_surfaces)
    roots = [str(record.get("root", "")).strip() for record in records]
    fields = ("prefix", "repeat", "infix", "root", "suffix", "dup#1", "dup#2")
    field_counts = {key: sum(bool(record.get(key)) for record in records) for key in fields}
    marked = sum(
        any(record.get(key) for key in ("prefix", "repeat", "infix", "suffix", "dup#1", "dup#2"))
        for record in records
    )
    punctuation_forms = sorted(
        {
            surface
            for surface in clean_lexicon
            if any(not _is_word_letter(character) for character in surface)
            and not any(character.isspace() for character in surface)
        },
        key=lambda value: (-len(value), value),
    )
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    expected_base_hash = metadata["base_vocabulary"]["sha256"]
    base_hash = hashlib.sha256(raw).hexdigest()
    if base_hash != expected_base_hash:
        raise ValueError("Base morphology resource hash does not match normalizer metadata")

    source_hits = [pair for pair in validation_pairs if pair.source.lower() in clean_lexicon]
    nonidentity_source_hits = [pair for pair in source_hits if pair.source != pair.expected]
    target_tokens = [token for pair in validation_pairs for token in pair.expected.split()]
    target_hits = [token for token in target_tokens if token.lower() in clean_lexicon]
    complete_target_rows = sum(
        all(token.lower() in clean_lexicon for token in pair.expected.split())
        for pair in validation_pairs
    )
    return {
        "resource_path": str(BASE_VOCAB_PATH),
        "encoding": "Latin-1 fallback after UTF-8-SIG decode failure",
        "sha256": base_hash,
        "row_count": len(records),
        "unique_surface_exact_count": len(exact_counts),
        "unique_surface_casefold_count": len({surface.casefold() for surface in surfaces}),
        "unique_surface_lower_count": len(clean_lexicon),
        "duplicate_rows_exact": len(records) - len(exact_counts),
        "duplicate_rows_case_insensitive": len(records) - len(clean_lexicon),
        "duplicate_case_insensitive_groups": sum(count > 1 for count in lower_counts.values()),
        "rows_with_nonlowercase_surface": sum(surface != surface.lower() for surface in surfaces),
        "rows_with_punctuation": sum(
            any(unicodedata.category(character).startswith("P") for character in surface)
            for surface in surfaces
        ),
        "unique_punctuated_surface_forms": len(punctuation_forms),
        "multiword_surface_rows": sum(any(character.isspace() for character in surface) for surface in surfaces),
        "nonempty_morphology_fields_by_row": field_counts,
        "rows_with_any_affix_or_reduplication": marked,
        "unique_root_count": len({root.casefold() for root in roots if root}),
        "rows_where_surface_differs_from_root": sum(
            bool(root) and surface.casefold() != root.casefold()
            for surface, root in zip(surfaces, roots)
        ),
        "rows_where_root_is_in_surface_lexicon": sum(
            bool(root) and root.lower() in clean_lexicon for root in roots
        ),
        "runtime_vocabulary_count": len(normalizer.vocabulary),
        "lexicon_runtime_overlap": len(clean_lexicon & normalizer.vocabulary),
        "lexicon_not_in_runtime": len(clean_lexicon - normalizer.vocabulary),
        "runtime_not_in_lexicon": len(normalizer.vocabulary - clean_lexicon),
        "dev_validation_pair_count": len(validation_pairs),
        "dev_noisy_source_forms_in_lexicon": len(source_hits),
        "dev_noisy_source_forms_in_lexicon_examples": [
            {"source": pair.source, "target": pair.expected} for pair in source_hits
        ],
        "dev_nonidentity_sources_in_lexicon": len(nonidentity_source_hits),
        "dev_nonidentity_source_count": sum(pair.source != pair.expected for pair in validation_pairs),
        "dev_gold_target_tokens_covered": len(target_hits),
        "dev_gold_target_token_count": len(target_tokens),
        "dev_gold_target_token_coverage": len(target_hits) / len(target_tokens) if target_tokens else None,
        "dev_gold_target_rows_fully_covered": complete_target_rows,
        "dev_gold_target_row_count": len(validation_pairs),
        "clean_punctuated_forms": punctuation_forms,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    parser.add_argument("--audit", type=Path, default=AUDIT_PATH)
    args = parser.parse_args()

    training_pairs = evaluator.load_training_pairs()
    all_pairs = evaluator.load_archive_gold()
    nonoverlap_pairs, excluded, overlap_counts = evaluator.filter_training_overlaps(
        all_pairs, training_pairs, exclude_source_overlaps=True
    )
    validation_pairs, _reserved, partition = evaluator.deterministic_validation_test_split(
        nonoverlap_pairs
    )
    raw, records = read_morphology_records()
    normalizer = evaluator._load_normalizer(
        evaluator.DEFAULT_ARTIFACT_DIR,
        max_edit_distance=2,
        use_curated_mappings=True,
    )
    clean_lexicon = {str(record["word"]).strip().lower() for record in records}
    audit = morphology_audit(records, raw, normalizer, validation_pairs)
    punctuation_forms = audit.pop("clean_punctuated_forms")
    clean_surface_pattern = normalizer._compile_curated_pattern(
        {surface: {} for surface in punctuation_forms}
    )
    valid_words = evaluator.load_valid_words()
    training_sources = {pair.source.lower() for pair in training_pairs}

    policy_names = (
        "current",
        "lexicon_keep",
        "candidate_validation",
        "strong_evidence",
        "length_gate_min4",
    )
    output_rows: list[dict[str, Any]] = []
    for policy in policy_names:
        if policy == "length_gate_min4":
            length_gated_normalizer = FilipinoNormalizer(
                artifact_dir=evaluator.DEFAULT_ARTIFACT_DIR,
                max_edit_distance=2,
                minimum_token_length_for_dld2=4,
            )
            predictions = [
                length_gated_normalizer.normalize_text(pair.source)[0]
                for pair in validation_pairs
            ]
            valid_predictions = [
                length_gated_normalizer.normalize_text(word)[0]
                for word in valid_words
            ]
        else:
            predictions = [
                apply_policy_to_text(
                    normalizer,
                    pair.source,
                    clean_lexicon,
                    clean_surface_pattern,
                    policy,
                )
                for pair in validation_pairs
            ]
            valid_predictions = [
                apply_policy_to_text(
                    normalizer,
                    word,
                    clean_lexicon,
                    clean_surface_pattern,
                    policy,
                )
                for word in valid_words
            ]

        if policy == "current":
            baseline_predictions = predictions
            baseline_valid_predictions = valid_predictions
        pair_metrics = score(validation_pairs, predictions)
        valid_metrics = evaluator.evaluate_valid_words(
            valid_words,
            valid_predictions,
            training_sources=training_sources,
        )
        output_rows.append(
            {
                "variant": policy,
                "dev_pairs": len(validation_pairs),
                "tp": pair_metrics["tp"],
                "fp": pair_metrics["fp"],
                "fn": pair_metrics["fn"],
                "precision": pair_metrics["precision"],
                "recall": pair_metrics["recall"],
                "f0_5": pair_metrics["f0_5"],
                "exact_correct": pair_metrics["exact_correct"],
                "exact_n": pair_metrics["exact_n"],
                "normalizer_only_exact_err": pair_metrics["normalizer_only_exact_err"],
                "unnecessary_identity_changes": pair_metrics["unnecessary_identity_changes"],
                "identity_rows": pair_metrics["identity_rows"],
                "valid_words_changed": valid_metrics["changed_valid_words"],
                "valid_words_evaluated": valid_metrics["evaluated_word_count"],
                "unchanged_valid_word_preservation_rate": 1.0 - valid_metrics["false_positive_rate"]["rate"],
                "valid_words_excluded_for_train_source_overlap": valid_metrics["train_source_overlaps_excluded"],
                "validation_outputs_changed_from_current": (
                    sum(a != b for a, b in zip(predictions, baseline_predictions))
                    if policy != "current"
                    else 0
                ),
                "valid_outputs_changed_from_current": (
                    sum(a != b for a, b in zip(valid_predictions, baseline_valid_predictions))
                    if policy != "current"
                    else 0
                ),
                "err_and_gec_sentence_exact": "not measured; no GEC inference",
            }
        )

    audit["partition"] = {
        "method": partition["method"],
        "seed": partition["seed"],
        "raw_pair_count": len(all_pairs),
        "nonoverlap_pair_count": len(nonoverlap_pairs),
        "validation_pair_count": len(validation_pairs),
        "train_overlap_counts": overlap_counts,
        "excluded_train_source_pairs": len(excluded),
        "reserved_test_split_evaluated": False,
    }
    audit["policy_method"] = {
        "current": "production normalize_text()",
        "lexicon_keep": "exact known surface forms are protected before curated/automatic edits; normal automatic path is already protected by runtime vocabulary",
        "candidate_validation": "KEEP known input; otherwise require every candidate output token to occur in base lexicon; curated direct targets use same target validation",
        "strong_evidence": "candidate validation plus unique nearest automatic candidate at DLD <= 1; accepted unique curated mappings remain direct when target is lexically attested",
        "length_gate_min4": "max DLD 1 for automatic tokens shorter than four code points, DLD 2 otherwise; curated mappings unchanged",
        "surface_gate": "protect exact case-insensitive lexicon forms containing punctuation before production token splitting",
    }
    audit["variant_results"] = output_rows
    audit["curated_mapping_overlap"] = {
        "source_forms_in_lexicon": sum(key in clean_lexicon for key in normalizer.curated_mappings),
        "accepted_mapping_count": len(normalizer.curated_mappings),
        "source_forms_in_lexicon_examples": [
            key for key in normalizer.curated_mappings if key in clean_lexicon
        ][:20],
        "targets_fully_in_lexicon": sum(
            known_target(str(value["normalized"]), clean_lexicon)
            for value in normalizer.curated_mappings.values()
        ),
    }
    audit["validation_current_outputs"] = [
        {
            "source": pair.source,
            "target": pair.expected,
            "normalize_word": normalizer.normalize_word(pair.source),
            "normalize_text": normalizer.normalize_text(pair.source)[0],
        }
        for pair in validation_pairs
        if normalizer.normalize_word(pair.source) != normalizer.normalize_text(pair.source)[0]
    ]

    results_path = args.results.expanduser().resolve()
    audit_path = args.audit.expanduser().resolve()
    results_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "DEV_LEXICON_GATE_AUDIT_COMPLETE",
                "resource": str(BASE_VOCAB_PATH),
                "dev_split": len(validation_pairs),
                "variants": output_rows,
                "lexicon_stats": {
                    key: value
                    for key, value in audit.items()
                    if key not in {"clean_punctuated_forms", "partition", "policy_method", "variant_results", "curated_mapping_overlap", "validation_current_outputs"}
                },
                "results": str(results_path),
                "audit": str(audit_path),
                "gec_inference": False,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
