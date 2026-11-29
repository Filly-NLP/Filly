"""Focused source and alignment checks for the manual extension adapter."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import pyarrow.parquet as pq

import build_manual_extension as adapter


OUT = Path(__file__).resolve().parent
WORKBOOK = Path.home() / "Downloads" / "Filly Dataset.xlsx"
PARQUET = OUT / "adapter_v3" / "filly_manual_gec_positive_adapted.parquet"
EVALUATION = adapter.DEFAULT_EVALUATION


class ManualExtensionAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.all_source, cls.positive, cls.audit = adapter.read_source(WORKBOOK)
        cls.rows = pq.read_table(PARQUET).to_pylist()
        cls.by_case = {row["source_case_id"]: row for row in cls.rows}

    def test_workbook_sheets_headers_and_source_counts(self):
        self.assertEqual(set(self.audit["sheet_audit"]), set(adapter.SHEETS))
        self.assertEqual(len(self.all_source), 1800)
        self.assertEqual([self.audit["sheet_audit"][s]["data_rows"] for s in adapter.SHEETS], [600, 600, 600])
        self.assertTrue(all(self.audit["sheet_audit"][s]["headers"] == adapter.HEADERS for s in adapter.SHEETS))

    def test_positive_filter_excludes_all_controls(self):
        self.assertEqual(len(self.positive), 900)
        self.assertEqual(len(self.rows), 900)
        self.assertTrue(all(r["source_gec_error_count"] == 1 for r in self.rows))
        self.assertEqual(
            {noise: sum(r["primary_noise_type"] == noise for r in self.rows)
             for noise in ("SLANG", "ABBREVIATION", "SPELLING_VARIATION")},
            {"SLANG": 300, "ABBREVIATION": 300, "SPELLING_VARIATION": 300},
        )

    def test_stable_ids_are_prefixed_and_collision_free(self):
        ids = [r["sample_id"] for r in self.rows]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(x.startswith("MANUAL_FILLY_") for x in ids))
        existing = {r["sample_id"] for r in pq.read_table(EVALUATION, columns=["sample_id"]).to_pylist()}
        self.assertFalse(existing.intersection(ids))

    def test_text_columns_are_preserved_exactly(self):
        self.assertTrue(all(r["source_raw"] == r["non_normalized_input"] for r in self.rows))
        self.assertTrue(all(r["source_normalized"] == r["normalized_reference"] for r in self.rows))
        self.assertTrue(all(r["source_gec_corrected"] == r["grammar_target"] for r in self.rows))

    def test_slang_allocation_group_is_not_used_as_selector(self):
        self.assertTrue(all(r["source_allocation_group"] == "GEC CLEAN" for r in self.rows if r["source_sheet"] == "Slang_600"))
        self.assertEqual(sum(r["source_gec_error_count"] == 1 for r in self.rows), 900)

    def test_slang_none_morphology_tags_are_unresolved_or_ambiguous(self):
        none_rows = [r for r in self.rows if r["source_case_id"].startswith("SLG-")
                     and r["source_gec_error_family"] == "Morphological errors"
                     and r["source_gec_transformation_tag"] == "NONE"]
        self.assertEqual(len(none_rows), 30)
        self.assertTrue(all(r["tag_status"] in {"UNRESOLVED", "AMBIGUOUS"} for r in none_rows))
        self.assertTrue(all(r["source_gec_transformation_tag"] == "NONE" for r in none_rows))

    def test_slg_0060_source_annotation_is_preserved_and_conflict_flagged(self):
        row = self.by_case["SLG-0060"]
        self.assertEqual(row["source_gec_error_family"], "Wrong use of hyphens")
        self.assertEqual(row["source_gec_transformation_tag"], "$REPLACE_riyan")
        self.assertIn("SOURCE_FAMILY_TAG_CONFLICT", json.loads(row["semantic_issue_flags"]))
        self.assertEqual(row["source_vs_derived_classification"], "FAMILY_AND_TAG_MISMATCH")

    def test_equal_reference_and_target_row_is_retained_and_flagged(self):
        row = self.by_case["SLG-0016"]
        self.assertEqual(row["normalized_reference"], row["grammar_target"])
        self.assertEqual(row["reference_alignment_status"], "IDENTITY")
        self.assertIn("NORMALIZED_EQUALS_GEC_TARGET", json.loads(row["semantic_issue_flags"]))
        self.assertEqual(row["tag_status"], "UNRESOLVED")

    def test_metadata_shift_fields_are_detected_without_affecting_text(self):
        shifted = [r for r in self.rows if json.loads(r["metadata_shift_flag"])]
        self.assertEqual(len(shifted), 24)
        self.assertTrue(all(
            any(adapter.looks_like_sentence(r.get(field)) for field in
                ("source_annotated_by", "source_reviewed_by", "source_annotation_status", "source_review_status"))
            for r in shifted
        ))
        self.assertTrue(all(r["source_raw"] == r["non_normalized_input"] for r in shifted))

    def test_canonical_aligner_derives_fixed_ng_replacement(self):
        aligner, tag_to_family = adapter.load_canonical_aligner()
        aligned = adapter.derive_alignment(
            "Puyat ako kagabi dahil nag-aral ako nang math.",
            "Puyat ako kagabi dahil nag-aral ako ng math.", aligner, tag_to_family,
        )
        self.assertEqual(aligned["status"], "EXACT_CANONICAL_TAG")
        self.assertEqual(aligned["tags"], ["$REPLACE_ng"])
        self.assertEqual(aligned["families"], ["ng_nang"])


if __name__ == "__main__":
    unittest.main()
