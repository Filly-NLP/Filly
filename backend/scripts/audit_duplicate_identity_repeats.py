"""Fast projection of repeated words in Stage 3 identity KEEP rows.

This is a bounded read-only scan of the four verified TRAIN/DEV production
Parquets. It does not run token-label alignment, open synthetic test data, or
perform the SQLite split-leakage audit in ``audit_duplicate_data.py``.

Run from the workspace root with Grammar-Error-Correction/.venv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import audit_duplicate_data as base


_original_import_paths = list(sys.path)
sys.path.insert(0, str(base.GEG_ROOT))
try:
    from src.geg.generators import PROVISIONAL_FUNCTION_CONTEXTS, tokens as geg_tokens
except ImportError as error:  # pragma: no cover - environment-specific
    raise SystemExit(f"Could not import GEG tokenizer/context set: {error}") from error
finally:
    sys.path[:] = _original_import_paths


SEED = "filly-identity-repetition-projection-20261021-v1"
EXAMPLE_LIMIT = 100


def _hash(text: str) -> bytes:
    normalized = base.canonical_text(text)
    return hashlib.sha256(normalized.encode("utf-8")).digest()


def _identity_repeat_loci(text: str) -> list[dict[str, Any]]:
    word_tokens = geg_tokens(text)
    loci = []
    for index, (left, right) in enumerate(zip(word_tokens, word_tokens[1:])):
        left_core = left.core.casefold()
        right_core = right.core.casefold()
        if not left_core or left_core != right_core:
            continue
        repeated_form = left_core
        eligible_positions = [
            member_index
            for member_index in (index, index + 1)
            if (
                word_tokens[member_index].core.lower() in PROVISIONAL_FUNCTION_CONTEXTS
                and not word_tokens[member_index].prefix
                and not word_tokens[member_index].suffix
                and member_index > 0
                and member_index < len(word_tokens) - 1
            )
        ]
        loci.append({
            "pair_index": index,
            "form": repeated_form,
            "left_surface": left.text,
            "right_surface": right.text,
            "literal_surface_match_casefold": left.text.casefold() == right.text.casefold(),
            "in_provisional_15_context_set": repeated_form in PROVISIONAL_FUNCTION_CONTEXTS,
            "generator_eligible_member_positions": eligible_positions,
            "generator_eligible_pair": bool(eligible_positions),
        })
    return loci


def _new_duplicate_stats() -> dict[str, Any]:
    return {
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


def audit(output_dir: Path) -> dict[str, Any]:
    try:
        import pyarrow.parquet as pq
    except ImportError as error:  # pragma: no cover - environment-specific
        raise SystemExit("PyArrow is required; use Grammar-Error-Correction/.venv.") from error

    manifest = json.loads(base.COMPATIBILITY_MANIFEST.read_text(encoding="utf-8"))
    descriptors = {
        (item["split"], item["stage"]): item
        for item in manifest.get("artifacts", [])
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    per_view: dict[str, Any] = {}
    duplicate_stats = {view: _new_duplicate_stats() for view in base.VIEW_FILES}
    identity_repeat_forms: dict[str, Counter[str]] = {view: Counter() for view in base.VIEW_FILES}
    identity_repeat_pair_counts: Counter[str] = Counter()
    identity_literal_pair_counts: Counter[str] = Counter()
    identity_eligible_pair_counts: Counter[str] = Counter()
    identity_repeat_rows = Counter()
    identity_literal_rows = Counter()
    identity_eligible_rows = Counter()
    identity_repeat_sentence_hashes: dict[str, set[bytes]] = {view: set() for view in base.VIEW_FILES}
    delete_source_hashes: dict[str, set[bytes]] = {view: set() for view in base.VIEW_FILES}
    delete_target_hashes: dict[str, set[bytes]] = {view: set() for view in base.VIEW_FILES}
    clean_identities_by_hash: dict[str, dict[bytes, list[dict[str, Any]]]] = {view: defaultdict(list) for view in base.VIEW_FILES}
    delete_targets_by_hash: dict[str, dict[bytes, list[dict[str, Any]]]] = {view: defaultdict(list) for view in base.VIEW_FILES}
    selected_examples: list[tuple[str, dict[str, Any]]] = []
    input_artifacts = {}

    for view, path in base.VIEW_FILES.items():
        split, stage = base._split_view(view)
        descriptor = descriptors.get((split, stage))
        if descriptor is None:
            raise ValueError(f"Compatibility manifest has no {split}/{stage} descriptor")
        actual_sha = base.sha256_file(path)
        if actual_sha != descriptor.get("sha256"):
            raise ValueError(f"Hash mismatch for {view}: expected {descriptor.get('sha256')}, got {actual_sha}")
        parquet = pq.ParquetFile(path)
        expected_rows = int(descriptor.get("row_count", -1))
        if int(parquet.metadata.num_rows) != expected_rows:
            raise ValueError(f"Row count mismatch for {view}")
        input_artifacts[view] = {
            "path": str(path.relative_to(base.ROOT)),
            "sha256": actual_sha,
            "row_count": expected_rows,
        }

        counts = Counter()
        unique_gold_targets: set[bytes] = set()
        unique_error_sources: set[bytes] = set()
        unique_identity_sentences: set[bytes] = set()
        unique_delete_sources: set[bytes] = set()
        unique_delete_targets: set[bytes] = set()
        unique_delete_pairs: set[bytes] = set()
        view_examples: list[dict[str, Any]] = []

        columns = [
            "pair_id", "clean_id", "source_text", "target_text", "is_errorful",
            "correction_tags", "generation_operation",
        ]
        for batch in parquet.iter_batches(batch_size=8192, columns=columns):
            for row in batch.to_pylist():
                source = str(row.get("source_text") or "")
                target = str(row.get("target_text") or "")
                source_hash = _hash(source)
                target_hash = _hash(target)
                unique_gold_targets.add(target_hash)
                is_errorful = row.get("is_errorful") is True
                if is_errorful:
                    counts["errorful_rows"] += 1
                    unique_error_sources.add(source_hash)
                else:
                    counts["identity_rows"] += 1
                    unique_identity_sentences.add(target_hash)
                    loci = _identity_repeat_loci(target)
                    if loci:
                        identity_repeat_rows[view] += 1
                        identity_repeat_sentence_hashes[view].add(target_hash)
                        clean_identities_by_hash[view][target_hash].append({
                            "pair_id": row.get("pair_id"),
                            "clean_id": row.get("clean_id"),
                            "target_text": target,
                        })
                        counts["identity_rows_with_adjacent_repeat"] += 1
                        counts["identity_adjacent_repeat_pair_occurrences"] += len(loci)
                        eligible_loci = [locus for locus in loci if locus["in_provisional_15_context_set"] and locus["generator_eligible_pair"]]
                        literal_loci = [locus for locus in loci if locus["literal_surface_match_casefold"]]
                        if literal_loci:
                            identity_literal_rows[view] += 1
                            counts["identity_rows_with_literal_adjacent_repeat"] += 1
                        if eligible_loci:
                            identity_eligible_rows[view] += 1
                            counts["identity_rows_with_eligible_15_context_repeat"] += 1
                        for locus in loci:
                            form = locus["form"]
                            identity_repeat_forms[view][form] += 1
                            identity_repeat_pair_counts[form] += 1
                            if locus["literal_surface_match_casefold"]:
                                identity_literal_pair_counts[form] += 1
                            if locus["in_provisional_15_context_set"] and locus["generator_eligible_pair"]:
                                identity_eligible_pair_counts[form] += 1
                                counts["eligible_15_context_repeat_pair_occurrences"] += 1
                        for locus in loci:
                            row_example = {
                                "view": view,
                                "pair_id": row.get("pair_id"),
                                "clean_id": row.get("clean_id"),
                                "identity_labels": [],
                                "source_equals_target": source == target,
                                "pair_index_zero_based": locus["pair_index"],
                                "repeated_form_casefold": locus["form"],
                                "left_surface": locus["left_surface"],
                                "right_surface": locus["right_surface"],
                                "literal_surface_match_casefold": locus["literal_surface_match_casefold"],
                                "in_provisional_15_context_set": locus["in_provisional_15_context_set"],
                                "generator_eligible_member_positions": locus["generator_eligible_member_positions"],
                                "generator_eligible_pair": locus["generator_eligible_pair"],
                                "target_text": target,
                            }
                            rank = hashlib.sha256(
                                f"{SEED}|{view}|{row.get('pair_id')}|{locus['pair_index']}|{locus['form']}".encode("utf-8")
                            ).hexdigest()
                            view_examples.append({"_rank": rank, **row_example})
                tags = base.parse_json_field(row.get("correction_tags"), [])
                if is_errorful and tags == ["$DELETE"]:
                    counts["delete_label_rows"] += 1
                    unique_delete_sources.add(source_hash)
                    unique_delete_targets.add(target_hash)
                    unique_delete_pairs.add(hashlib.sha256((base.canonical_text(source) + "\0" + base.canonical_text(target)).encode("utf-8")).digest())
                    delete_source_hashes[view].add(source_hash)
                    delete_target_hashes[view].add(target_hash)
                    delete_targets_by_hash[view][target_hash].append({
                        "pair_id": row.get("pair_id"),
                        "clean_id": row.get("clean_id"),
                        "source_text": source,
                        "target_text": target,
                    })
                    base.add_duplicate_observation(view, row, duplicate_stats)

        def unique_result(number_rows: int, values: set[bytes]) -> dict[str, int]:
            return {"rows": number_rows, "unique_normalized_texts": len(values), "repeated_rows_after_first": number_rows - len(values)}

        per_view[view] = {
            "artifact_sha256": actual_sha,
            "row_counts": dict(counts),
            "unique_gold_target_sentences_all_rows": unique_result(expected_rows, unique_gold_targets),
            "unique_errorful_source_sentences": unique_result(counts["errorful_rows"], unique_error_sources),
            "unique_identity_keep_sentences": unique_result(counts["identity_rows"], unique_identity_sentences),
            "unique_delete_error_sources": unique_result(counts["delete_label_rows"], unique_delete_sources),
            "unique_delete_gold_targets": unique_result(counts["delete_label_rows"], unique_delete_targets),
            "unique_delete_source_target_pairs": unique_result(counts["delete_label_rows"], unique_delete_pairs),
            "identity_adjacent_repeat_form_counts": dict(sorted(identity_repeat_forms[view].items(), key=lambda item: (-item[1], item[0]))),
            "identity_rows_with_adjacent_repeat": identity_repeat_rows[view],
            "identity_rows_with_literal_adjacent_repeat": identity_literal_rows[view],
            "identity_rows_with_eligible_15_context_repeat": identity_eligible_rows[view],
            "identity_repeat_examples_selected": min(EXAMPLE_LIMIT, len(view_examples)),
        }
        for example in sorted(view_examples, key=lambda item: item["_rank"])[:EXAMPLE_LIMIT]:
            rank = example.pop("_rank")
            selected_examples.append((rank, example))

    def set_union(views: tuple[str, ...], mapping: dict[str, set[bytes]]) -> set[bytes]:
        result: set[bytes] = set()
        for view in views:
            result.update(mapping[view])
        return result

    train_views = ("train_stage2", "train_stage3")
    dev_views = ("dev_stage2", "dev_stage3")
    identity_delete_gold_matches = {}
    for view in ("train_stage3", "dev_stage3"):
        shared = identity_repeat_sentence_hashes[view] & delete_target_hashes[view]
        examples = []
        for value in sorted(shared):
            examples.extend({"identity": identity, "delete_target": delete}
                            for identity in clean_identities_by_hash[view][value]
                            for delete in delete_targets_by_hash[view][value])
        identity_delete_gold_matches[view] = {
            "shared_unique_gold_sentence_texts": len(shared),
            "identity_repeat_sentence_rows_in_shared_texts": sum(len(clean_identities_by_hash[view][value]) for value in shared),
            "delete_rows_with_same_gold_target_text": sum(len(delete_targets_by_hash[view][value]) for value in shared),
            "examples": examples[:20],
            "interpretation": "Exact shared target text shows a repeated gold sentence is also used as an identity KEEP input and as the gold target for a generated duplicate error; it does not determine whether that repetition is linguistically acceptable.",
        }

    duplicate_summary = {}
    for view, values in duplicate_stats.items():
        lengths = sorted(values["target_token_lengths"])
        duplicate_summary[view] = {
            "delete_label_rows": values["delete_rows"],
            "unique_duplicate_token_forms": len(values["token_forms"]),
            "unique_adjacent_duplicate_bigrams": len(values["adjacent_bigrams"]),
            "generator_whitespace_token_position_counts": dict(sorted(values["word_positions"].items())),
            "generator_relative_position_counts": dict(sorted(values["relative_positions"].items())),
            "generator_sentence_length_bucket_counts": dict(sorted(values["sentence_length_buckets"].items())),
            "mean_generator_whitespace_token_index_zero_based": round(sum(values["word_indices"]) / max(1, len(values["word_indices"])), 4),
            "generator_whitespace_token_count_min": lengths[0] if lengths else 0,
            "generator_whitespace_token_count_median": lengths[len(lengths) // 2] if lengths else 0,
            "generator_whitespace_token_count_mean": round(sum(lengths) / max(1, len(lengths)), 4),
            "generator_whitespace_token_count_max": lengths[-1] if lengths else 0,
            "top_duplicate_token_forms": values["token_forms"].most_common(15),
            "top_adjacent_duplicate_bigrams": values["adjacent_bigrams"].most_common(15),
        }

    stage3_train = per_view["train_stage3"]
    stage3_dev = per_view["dev_stage3"]
    report = {
        "audit_name": "FILLY duplicate identity repetition and sentence uniqueness projection",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_seed": SEED,
        "source_manifest": {
            "path": str(base.COMPATIBILITY_MANIFEST.relative_to(base.ROOT)),
            "sha256": base.sha256_file(base.COMPATIBILITY_MANIFEST),
            "checkpoint_evidence_path": str(base.CHECKPOINT_EVIDENCE.relative_to(base.ROOT)),
            "checkpoint_evidence_sha256": base.sha256_file(base.CHECKPOINT_EVIDENCE),
            "checkpoint_stage3_train_rows": 235200,
            "checkpoint_stage3_dev_rows": 50400,
            "synthetic_test_rows_read": False,
            "artifacts": input_artifacts,
        },
        "generator_definition": {
            "source_path": str(base.GENERATOR_PATH.relative_to(base.ROOT)),
            "tokenizer": "GEG whitespace tokenizer (r'\\S+')",
            "eligible_duplicate_contexts": sorted(PROVISIONAL_FUNCTION_CONTEXTS),
            "eligible_context_count": len(PROVISIONAL_FUNCTION_CONTEXTS),
            "position_rule": "The GEG _duplicate generator rejects token indexes 0 and len(tokens)-1, and rejects prefix/suffix punctuation on the selected token.",
        },
        "per_view_unique_sentences": per_view,
        "identity_keep_repetitions": {
            "definition": "Adjacent GEG whitespace tokens whose punctuation-stripped Token.core values match case-insensitively. Literal surface matches are separately counted. Eligible supported-context repeats must use one of the 15 provisional contexts and have at least one repeated token position that _duplicate would accept.",
            "by_view": {
                view: {
                    "identity_rows": per_view[view]["row_counts"].get("identity_rows", 0),
                    "rows_with_adjacent_identical_cores": identity_repeat_rows[view],
                    "rows_with_literal_casefold_identical_tokens": identity_literal_rows[view],
                    "rows_with_eligible_provisional_context_repeat": identity_eligible_rows[view],
                    "adjacent_repeat_form_counts": dict(sorted(identity_repeat_forms[view].items(), key=lambda item: (-item[1], item[0]))),
                }
                for view in base.VIEW_FILES
            },
            "all_identity_adjacent_repeat_forms": dict(sorted(identity_repeat_pair_counts.items(), key=lambda item: (-item[1], item[0]))),
            "literal_surface_repeat_forms": dict(sorted(identity_literal_pair_counts.items(), key=lambda item: (-item[1], item[0]))),
            "eligible_15_context_repeat_forms": dict(sorted(identity_eligible_pair_counts.items(), key=lambda item: (-item[1], item[0]))),
            "same_view_identity_repeat_sentence_and_delete_gold_overlap": identity_delete_gold_matches,
            "interpretation": "These are identity rows whose GEC target labels are KEEP. Shared repeat forms establish overlapping KEEP and DELETE training signals at the token-pattern level; they do not certify whether any individual repeated phrase is an error or acceptable Filipino usage.",
        },
        "duplicate_token_positions_recomputed_with_geg_tokenizer": duplicate_summary,
        "duplicate_sentence_overlap": {
            "stage3_train_to_dev_unique_delete_source_texts_shared": len(delete_source_hashes["train_stage3"] & delete_source_hashes["dev_stage3"]),
            "stage3_train_to_dev_unique_delete_gold_targets_shared": len(delete_target_hashes["train_stage3"] & delete_target_hashes["dev_stage3"]),
            "all_train_to_dev_unique_delete_source_texts_shared": len(set_union(train_views, delete_source_hashes) & set_union(dev_views, delete_source_hashes)),
            "all_train_to_dev_unique_delete_gold_targets_shared": len(set_union(train_views, delete_target_hashes) & set_union(dev_views, delete_target_hashes)),
        },
        "example_count": min(EXAMPLE_LIMIT, len(selected_examples)),
        "limitations": [
            "This quick projection does not run GEC align_pair and does not inspect synthetic-test rows.",
            "Adjacent repeats are candidate supervision conflicts only; human review is needed to judge legitimacy or reference quality.",
            "Sentence uniqueness is exact after NFC normalization, whitespace collapse, and casefolding; paraphrase-level duplication is not measured.",
        ],
    }
    report_path = output_dir / "duplicate_data_identity_repeats.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    distribution_rows = []
    distribution_fields = (
        ("token_form", "token_forms"),
        ("operation_correct_form", "operation_correct_forms"),
        ("adjacent_duplicate_bigram", "adjacent_bigrams"),
        ("geg_whitespace_position", "word_positions"),
        ("relative_position", "relative_positions"),
        ("sentence_length_bucket", "sentence_length_buckets"),
        ("previous_context_token", "previous_tokens"),
        ("next_context_token", "next_tokens"),
        ("punctuation_context", "punctuation_contexts"),
    )
    for view, metrics in duplicate_stats.items():
        denominator = max(1, metrics["delete_rows"])
        for statistic, counter_name in distribution_fields:
            for value, count in sorted(metrics[counter_name].items(), key=lambda item: (-item[1], item[0])):
                distribution_rows.append({
                    "view": view,
                    "statistic": statistic,
                    "value": value,
                    "count": count,
                    "share_of_delete_rows_percent": round(100 * count / denominator, 6),
                })
    with (output_dir / "duplicate_data_geg_duplicate_token_distribution.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["view", "statistic", "value", "count", "share_of_delete_rows_percent"])
        writer.writeheader()
        writer.writerows(distribution_rows)
    with (output_dir / "duplicate_data_duplicate_token_distribution.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["view", "statistic", "value", "count", "share_of_delete_rows_percent"])
        writer.writeheader()
        writer.writerows([
            {
                **row,
                "statistic": row["statistic"].replace("geg_whitespace_position", "position"),
            }
            for row in distribution_rows
        ])

    examples_csv = output_dir / "duplicate_data_duplicate_examples.csv"
    if examples_csv.is_file():
        with examples_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            example_rows = list(csv.DictReader(handle))
        metadata_fields = (
            "token", "token_casefold", "target_surface", "duplicate_surface", "duplicate_surface_word",
            "target_surface_matches_correct", "word_index", "target_token_count", "target_alpha_word_count",
            "words_from_start", "words_from_end", "position", "previous_token", "previous_token_casefold",
            "next_token", "left_char", "right_char", "left_char_is_punctuation", "right_char_is_punctuation",
            "terminal_punctuation", "adjacent_duplicate_bigram", "operation_surface_matches",
            "duplicate_surface_equals_space_target",
        )
        for row in example_rows:
            row.update(base.duplicate_token_metadata({
                "source_text": row.get("source_text"),
                "target_text": row.get("target_text"),
                "generation_operation": row.get("generation_operation"),
            }))
        example_headers = list(example_rows[0].keys()) if example_rows else []
        for field in metadata_fields:
            if field not in example_headers:
                example_headers.append(field)
        with examples_csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=example_headers)
            writer.writeheader()
            writer.writerows(example_rows)
    examples = [example for _digest, example in sorted(selected_examples, key=lambda item: item[0])[:EXAMPLE_LIMIT]]
    (output_dir / "duplicate_data_identity_repeat_examples.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if examples:
        with (output_dir / "duplicate_data_identity_repeat_examples.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(examples[0].keys()))
            writer.writeheader()
            writer.writerows(examples)
    markdown = render_markdown(report, examples)
    (output_dir / "duplicate_data_identity_repeats.md").write_text(markdown, encoding="utf-8")
    main_json = output_dir / "duplicate_data_report.json"
    main_md = output_dir / "duplicate_data_report.md"
    if main_json.is_file():
        main_report = json.loads(main_json.read_text(encoding="utf-8"))
        for view, metrics in duplicate_stats.items():
            summary = main_report["duplicate_word_data"]["by_view"][view]
            summary["alphabetic_word_position_counts_first_pass"] = summary.get("word_position_counts", {})
            summary["position_count_tokenizer"] = "GEG whitespace tokens (r'\\S+'); punctuation may remain attached"
            summary["word_position_counts"] = dict(sorted(metrics["word_positions"].items()))
            summary["relative_position_counts"] = dict(sorted(metrics["relative_positions"].items()))
            summary["sentence_length_bucket_counts"] = dict(sorted(metrics["sentence_length_buckets"].items()))
            summary["mean_target_word_tokens"] = round(sum(metrics["target_token_lengths"]) / max(1, len(metrics["target_token_lengths"])), 4)
            ordered_lengths = sorted(metrics["target_token_lengths"])
            summary["median_target_word_tokens"] = ordered_lengths[len(ordered_lengths) // 2] if ordered_lengths else 0
            summary["min_target_word_tokens"] = ordered_lengths[0] if ordered_lengths else 0
            summary["max_target_word_tokens"] = ordered_lengths[-1] if ordered_lengths else 0
            summary["mean_duplicate_word_index_zero_based"] = round(sum(metrics["word_indices"]) / max(1, len(metrics["word_indices"])), 4)
            summary["top_previous_context_tokens"] = metrics["previous_tokens"].most_common(15)
            summary["top_next_context_tokens"] = metrics["next_tokens"].most_common(15)
            summary["punctuation_context_counts"] = dict(sorted(metrics["punctuation_contexts"].items()))
        main_report["supplemental_identity_repeat_projection"] = {
            "report_path": str((output_dir / "duplicate_data_identity_repeats.md").relative_to(base.ROOT)),
            "report_sha256": base.sha256_file(output_dir / "duplicate_data_identity_repeats.md"),
            "json_path": str(report_path.relative_to(base.ROOT)),
            "json_sha256": base.sha256_file(report_path),
            "stage3_train_identity_rows_with_adjacent_repeat": identity_repeat_rows["train_stage3"],
            "stage3_dev_identity_rows_with_adjacent_repeat": identity_repeat_rows["dev_stage3"],
            "stage3_train_identity_rows_with_eligible_15_context_repeat": identity_eligible_rows["train_stage3"],
            "stage3_dev_identity_rows_with_eligible_15_context_repeat": identity_eligible_rows["dev_stage3"],
            "stage3_train_exact_identity_repeat_sentence_and_delete_gold_overlap": identity_delete_gold_matches["train_stage3"]["shared_unique_gold_sentence_texts"],
            "stage3_dev_exact_identity_repeat_sentence_and_delete_gold_overlap": identity_delete_gold_matches["dev_stage3"]["shared_unique_gold_sentence_texts"],
        }
        main_report["repository_state_context"] = {
            "task_entry_heads": {
                repo: item["head"] for repo, item in main_report.get("repository_state", {}).items()
            },
            "task_entry_worktrees_were_already_dirty": True,
            "status_capture_note": "Repository HEAD/status was captured during the audit. All three worktrees had pre-existing modifications or untracked defense artifacts at task entry; this status snapshot is not a clean-baseline diff.",
            "datasets_splits_and_production_code_modified_by_this_audit": False,
        }
        main_json.write_text(json.dumps(main_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if main_md.is_file():
            addition = (
                "\n## Identity repetition follow-up\n\n"
                f"The companion [identity-repeat projection](duplicate_data_identity_repeats.md) finds adjacent repeated cores in {identity_repeat_rows['train_stage3']:,}/{stage3_train['row_counts']['identity_rows']:,} Stage 3 TRAIN identity rows and {identity_repeat_rows['dev_stage3']:,}/{stage3_dev['row_counts']['identity_rows']:,} DEV identity rows. Of these, {identity_eligible_rows['train_stage3']:,} TRAIN and {identity_eligible_rows['dev_stage3']:,} DEV rows repeat one of the 15 provisional contexts at a generator-eligible position. It finds {identity_delete_gold_matches['train_stage3']['shared_unique_gold_sentence_texts']} TRAIN and {identity_delete_gold_matches['dev_stage3']['shared_unique_gold_sentence_texts']} exact repeated identity sentence texts also used as `$DELETE` gold targets. This is overlapping KEEP/DELETE pattern supervision, not a judgment that the repeat is incorrect.\n\n"
                "The companion pass supersedes the first run's alphabetic-span position counters. The saved JSON and distribution CSV now use GEG's whitespace-token positions, matching the generator's first/last-token rule.\n"
            )
            existing_md = main_md.read_text(encoding="utf-8")
            if "## Identity repetition follow-up" not in existing_md:
                main_md.write_text(existing_md.rstrip() + "\n" + addition, encoding="utf-8")
            elif "first audit's positional distribution used alphabetic token spans" in existing_md:
                existing_md = existing_md.replace(
                    "The companion report recomputes duplicate positions with GEG's whitespace tokenizer; the first audit's positional distribution used alphabetic token spans. Use the companion GEG-token position counts when interpreting the generator's first/last-token rule.",
                    "The companion pass supersedes the first run's alphabetic-span position counters. The saved JSON and distribution CSV now use GEG's whitespace-token positions, matching the generator's first/last-token rule.",
                )
                main_md.write_text(existing_md, encoding="utf-8")
            existing_md = main_md.read_text(encoding="utf-8")
            if "## Repository state" not in existing_md:
                heads = main_report["repository_state_context"]["task_entry_heads"]
                status_section = (
                    "\n## Repository state\n\n"
                    f"HEADs at task entry were Filly `{heads.get('Filly')}`, Grammar-Error-Generator `{heads.get('Grammar-Error-Generator')}`, and Grammar-Error-Correction `{heads.get('Grammar-Error-Correction')}`. All three worktrees already had modifications or untracked defense artifacts. The JSON records the audit-time status snapshot; it is not a clean-baseline diff. This audit did not modify datasets, splits, or production code.\n"
                )
                main_md.write_text(existing_md.rstrip() + "\n" + status_section, encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any], examples: list[dict[str, Any]]) -> str:
    lines = [
        "# Duplicate identity-repeat projection",
        "",
        "This companion projection reads only the hash-verified production TRAIN/DEV Parquets. It does not align every row, open synthetic test, or alter data/splits.",
        "",
        f"Checkpoint Stage 3 views contain {report['source_manifest']['checkpoint_stage3_train_rows']:,} TRAIN and {report['source_manifest']['checkpoint_stage3_dev_rows']:,} DEV rows. Synthetic-test rows read: no.",
        "",
        "## Unique sentence counts",
        "",
        "| View | Rows | Unique gold targets | Unique errorful sources | Identity KEEP rows | Unique identity sentences | `$DELETE` rows | Unique `$DELETE` sources | Unique `$DELETE` gold targets |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for view, item in report["per_view_unique_sentences"].items():
        lines.append(
            f"| {view} | {item['row_counts'].get('errorful_rows', 0) + item['row_counts'].get('identity_rows', 0):,} | {item['unique_gold_target_sentences_all_rows']['unique_normalized_texts']:,} | {item['unique_errorful_source_sentences']['unique_normalized_texts']:,} | {item['row_counts'].get('identity_rows', 0):,} | {item['unique_identity_keep_sentences']['unique_normalized_texts']:,} | {item['row_counts'].get('delete_label_rows', 0):,} | {item['unique_delete_error_sources']['unique_normalized_texts']:,} | {item['unique_delete_gold_targets']['unique_normalized_texts']:,} |"
        )
    lines.extend([
        "",
        "Unique sentence keys use NFC normalization, collapsed whitespace, and casefolding. `$DELETE` counts are GEG row-level tags; unique GEC labels are a separate token-level concept.",
        "",
        "## Identity KEEP rows with adjacent repeats",
        "",
        "An adjacent repeat is two neighboring GEG whitespace tokens with equal punctuation-stripped cores after casefolding. The eligible subset has a repeated form in the 15 provisional GEG contexts and at least one interior, unprefixed/unaffixed token that `_duplicate` could select.",
        "",
        "| View | Identity rows | Rows with adjacent equal cores | Core-repeat pair occurrences | Rows with literal equal token surfaces | Rows with eligible 15-context repeat | Eligible repeat pair occurrences |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for view, item in report["identity_keep_repetitions"]["by_view"].items():
        rows = report["per_view_unique_sentences"][view]["row_counts"].get("identity_rows", 0)
        eligible_pair_occurrences = report["per_view_unique_sentences"][view]["row_counts"].get("eligible_15_context_repeat_pair_occurrences", 0)
        core_pair_occurrences = report["per_view_unique_sentences"][view]["row_counts"].get("identity_adjacent_repeat_pair_occurrences", 0)
        lines.append(
            f"| {view} | {rows:,} | {item['rows_with_adjacent_identical_cores']:,} ({100 * item['rows_with_adjacent_identical_cores'] / max(1, rows):.3f}%) | {core_pair_occurrences:,} | {item['rows_with_literal_casefold_identical_tokens']:,} | {item['rows_with_eligible_provisional_context_repeat']:,} ({100 * item['rows_with_eligible_provisional_context_repeat'] / max(1, rows):.3f}%) | {eligible_pair_occurrences:,} |"
        )
    lines.extend([
        "",
        "Eligible repeated forms across identity rows: " + ", ".join(
            f"`{form}` {count:,}" for form, count in report["identity_keep_repetitions"]["eligible_15_context_repeat_forms"].items()
        ),
        "",
        "The separate overlap table in JSON gives exact identity sentence texts also used as `$DELETE` gold targets. These records have identity KEEP supervision and a duplicate-error target at the sentence level. This is token-pattern evidence only; it does not establish that the identity repetition is wrong or that a model deletion is a false positive. Review the selected examples before making a linguistic claim.",
        "",
        "## GEG boundary positions",
        "",
        "The main report's older position counters were based on alphabetic word spans. GEG `_duplicate` indexes whitespace-delimited tokens, including punctuation attached to tokens. The corrected counts below use GEG's `r'\\S+'` tokenization and should be used when assessing the first/last-token exclusion.",
        "",
        "| View | `$DELETE` rows | GEG initial | GEG interior | GEG final |",
        "|---|---:|---:|---:|---:|",
    ])
    for view, item in report["duplicate_token_positions_recomputed_with_geg_tokenizer"].items():
        positions = item["generator_whitespace_token_position_counts"]
        lines.append(f"| {view} | {item['delete_label_rows']:,} | {positions.get('initial', 0):,} | {positions.get('interior', 0):,} | {positions.get('final', 0):,} |")
    lines.extend([
        "",
        "## Sampled review rows",
        "",
        f"`duplicate_data_identity_repeat_examples.csv` and `.json` contain {len(examples)} deterministic repeated-pair loci, including source IDs, the identity sentence, repeated form, literal surface match, and whether `_duplicate` has an eligible member position.",
        "",
        "The model may face overlapping KEEP/DELETE signals for the same repeated form in different sentence contexts. The identity sentence and annotated correction need Filipino expert review before interpreting deletion behavior.",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=base.ROOT / "Filly" / "backend" / "reports")
    args = parser.parse_args(argv)
    report = audit(args.output_dir.resolve())
    print(json.dumps({
        "status": "complete",
        "output_dir": str(args.output_dir.resolve()),
        "identity_repeat_rows": {
            view: values["rows_with_adjacent_identical_cores"]
            for view, values in report["identity_keep_repetitions"]["by_view"].items()
        },
        "eligible_repeat_rows": {
            view: values["rows_with_eligible_provisional_context_repeat"]
            for view, values in report["identity_keep_repetitions"]["by_view"].items()
        },
        "synthetic_test_rows_read": report["source_manifest"]["synthetic_test_rows_read"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
