"""Focused checks for duplicate-data audit behavior and GEG replay evidence."""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from collections import Counter
from pathlib import Path


FILLY_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = FILLY_ROOT / "backend" / "scripts" / "audit_duplicate_data.py"
GEG_ROOT = FILLY_ROOT.parent / "Grammar-Error-Generator"
_original_import_paths = list(sys.path)
sys.path.insert(0, str(GEG_ROOT))
sys.path.insert(0, str(GEG_ROOT.parent / "Grammar-Error-Correction" / "src"))
sys.path.insert(0, str(SCRIPT_PATH.parent))

spec = importlib.util.spec_from_file_location("duplicate_data_audit", SCRIPT_PATH)
audit = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(audit)

from src.geg.alignment import validate_replay  # noqa: E402
from filly_gec.tagging.align import align_pair  # noqa: E402
import audit_duplicate_identity_repeats as identity_projection  # noqa: E402

# GEG has its own regular `scripts` package. Do not shadow the backend's
# namespace package when pytest later collects the existing normalizer suites.
sys.path[:] = _original_import_paths


def duplicate_row(pair_id: str = "p1") -> dict:
    target = "Kumain siya ng saging."
    source = "Kumain siya ng ng saging."
    operation = {
        "type": "duplicate",
        "correct": "ng",
        "generated_wrong": "ng",
        "target_start": 12,
        "target_end": 14,
        "target_surface": "ng",
        "source_remove_start": 14,
        "source_remove_end": 17,
        "source_duplicate_surface": " ng",
    }
    replay = validate_replay(source, target, operation)
    return {
        "pair_id": pair_id,
        "clean_id": "clean-1",
        "source_doc_id": "doc-1",
        "split": "train",
        "dataset_stage": "stage3",
        "is_errorful": True,
        "correction_tags": ["$DELETE"],
        "error_families": ["duplicate_word"],
        "num_errors": 1,
        "source_text": source,
        "target_text": target,
        "generation_operation": operation,
        "source_spans": list(replay.source_spans),
        "target_spans": list(replay.target_spans),
    }


class DuplicateDataAuditTests(unittest.TestCase):
    def test_audit_import_helpers_do_not_shadow_backend_scripts(self):
        import importlib

        original_paths = list(sys.path)
        audit._load_replay_validator()
        audit._load_gec_aligner()
        self.assertEqual(sys.path, original_paths)
        module = importlib.import_module("scripts.evaluate_normalizer")
        self.assertEqual(Path(module.__file__).resolve().parent, SCRIPT_PATH.parent.resolve())

    def test_identity_projection_marks_only_generator_eligible_supported_repeats(self):
        supported = identity_projection._identity_repeat_loci("Ang na na bahay.")
        unsupported = identity_projection._identity_repeat_loci("Ai Ai")
        boundary_only = identity_projection._identity_repeat_loci("na na.")

        self.assertEqual(len(supported), 1)
        self.assertTrue(supported[0]["in_provisional_15_context_set"])
        self.assertTrue(supported[0]["generator_eligible_pair"])
        self.assertEqual(supported[0]["generator_eligible_member_positions"], [1, 2])
        self.assertFalse(unsupported[0]["in_provisional_15_context_set"])
        self.assertFalse(boundary_only[0]["generator_eligible_pair"])

    def test_duplicate_metadata_follows_operation_spans_and_context(self):
        row = duplicate_row()
        metadata = audit.duplicate_token_metadata(row)

        self.assertEqual(metadata["target_surface"], "ng")
        self.assertEqual(metadata["duplicate_surface"], " ng")
        self.assertTrue(metadata["duplicate_surface_equals_space_target"])
        self.assertEqual(metadata["adjacent_duplicate_bigram"], "ng ng")
        self.assertEqual(metadata["previous_token_casefold"], "siya")
        self.assertEqual(metadata["next_token"], "saging.")
        self.assertEqual(metadata["position"], "interior")
        self.assertTrue(metadata["operation_surface_matches"])


    def test_duplicate_example_selection_is_stable_and_requires_delete_operation(self):
        rows = [duplicate_row(f"pair-{i:02d}") for i in range(25)]
        rows.append({**duplicate_row("wrong-tag"), "correction_tags": ["$REPLACE_ng"]})
        rows.append({**duplicate_row("wrong-op"), "generation_operation": {"type": "replace"}})

        selected = audit.get_duplicate_examples(rows)
        selected_again = audit.get_duplicate_examples(list(reversed(rows)))

        self.assertEqual(len(selected), audit.TRAIN_EXAMPLE_COUNT)
        self.assertEqual([row["pair_id"] for row in selected], [row["pair_id"] for row in selected_again])
        self.assertTrue(all(row["correction_tags"] == ["$DELETE"] for row in selected))
        self.assertTrue(all(row["generation_operation"]["type"] == "duplicate" for row in selected))


    def test_duplicate_coverage_counts_seen_token_and_bigram_occurrences(self):
        stats = {
            "train": {"token_forms": Counter({"ng": 3, "sa": 1}), "adjacent_bigrams": Counter({"ng ng": 2})},
            "dev": {"token_forms": Counter({"ng": 4, "nang": 1}), "adjacent_bigrams": Counter({"ng ng": 2, "sa sa": 3})},
        }

        result = audit._duplicate_coverage(["train"], ["dev"], stats)

        self.assertEqual(result["duplicate_word_forms"]["shared_types"], 1)
        self.assertEqual(result["duplicate_word_forms"]["dev_seen_occurrences"], 4)
        self.assertEqual(result["duplicate_word_forms"]["dev_occurrence_coverage_percent"], 80.0)
        self.assertEqual(result["duplicate_adjacent_bigrams"]["shared_types"], 1)
        self.assertEqual(result["duplicate_adjacent_bigrams"]["dev_seen_occurrences"], 2)


    def test_duplicate_statistics_and_csv_example_replay_end_to_end(self):
        row = duplicate_row()
        stats = {
            "train_stage3": {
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
        }

        audit.add_duplicate_observation("train_stage3", row, stats)
        exported = audit.duplicate_example_csv_row(row, 1, validate_replay, align_pair)

        self.assertEqual(stats["train_stage3"]["delete_rows"], 1)
        self.assertEqual(stats["train_stage3"]["token_forms"], {"ng": 1})
        self.assertEqual(stats["train_stage3"]["adjacent_bigrams"], {"ng ng": 1})
        self.assertEqual(exported["replayed_target"], row["target_text"])
        self.assertTrue(exported["replay_success"])
        self.assertTrue(exported["source_spans_match_replay"])
        self.assertTrue(exported["target_spans_match_replay"])
        self.assertEqual(exported["gec_reconstructed_target"], row["target_text"])
        self.assertTrue(exported["gec_alignment_exact_reconstruction"])
        self.assertEqual(json.loads(exported["gec_gold_token_labels"]).count("$DELETE"), 1)
