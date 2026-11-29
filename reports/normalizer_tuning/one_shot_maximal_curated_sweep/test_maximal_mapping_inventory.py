import csv
import hashlib
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_maximal_mapping_inventory as builder
MAPPING_PATH = HERE / "maximal_mapping_set.json"
MANIFEST_PATH = HERE / "maximal_mapping_manifest.json"


def stable_hash(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class MaximalMappingInventoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        cls.inventory = read_csv(HERE / "maximal_mapping_inventory.csv")
        cls.conflicts = read_csv(HERE / "conflict_report.csv")
        cls.risks = read_csv(HERE / "risk_report.csv")

    def test_maximal_mapping_load_and_frozen_hash(self):
        self.assertEqual(set(self.mapping), {"accepted"})
        accepted = self.mapping["accepted"]
        self.assertEqual(set(accepted), {"abbreviation", "spelling_variation"})
        self.assertEqual(len(accepted["abbreviation"]), 120)
        self.assertEqual(len(accepted["spelling_variation"]), 87)
        for category, records in accepted.items():
            sources = [record["noisy_form"].casefold() for record in records]
            self.assertEqual(len(sources), len(set(sources)), category)
            self.assertTrue(all(record["canonical_form"] for record in records))
        self.assertEqual(stable_hash(self.mapping), self.manifest["mapping_set_sha256"])
        self.assertTrue(self.manifest["frozen_before_new_stage3_scoring"])
        self.assertFalse(self.manifest["stage3_results_accessed"])

    def test_conflicted_casefolded_sources_are_excluded(self):
        accepted_sources = {
            record["noisy_form"].casefold()
            for records in self.mapping["accepted"].values()
            for record in records
        }
        conflicting = [row for row in self.conflicts if "multiple_normalization_reference_targets" in row["exclusion_reasons"]]
        self.assertTrue(conflicting)
        self.assertTrue(all(row["case_insensitive_key"] == row["noisy_surface"].casefold() for row in self.conflicts))
        self.assertTrue(all(row["case_insensitive_key"] not in accepted_sources for row in conflicting))
        self.assertNotIn("di", accepted_sources)

    def test_prior_risky_mappings_keep_risk_metadata(self):
        by_surface = {row["noisy_surface"]: row for row in self.inventory}
        for surface in ("cia", "nmn", "xia", "cla", "ksma"):
            self.assertIn(surface, by_surface)
            row = by_surface[surface]
            self.assertEqual(row["mapping_status"], "INCLUDED_MAXIMAL")
            self.assertEqual(row["case_insensitive_collision_exists"], "True")
            self.assertTrue(json.loads(row["risk_flags"]))
            expected_status = "PREVIOUSLY_REVIEWED_SAFE" if surface == "ksma" else "PREVIOUSLY_REJECTED"
            self.assertEqual(row["prior_review_status"], expected_status)
            if surface != "ksma":
                self.assertTrue(row["prior_rejection_reason"])
            else:
                self.assertIn("call-sign", row["prior_review_records"])
        nmn = by_surface["nmn"]
        self.assertIn("acronym", nmn["prior_rejection_reason"].lower())
        self.assertTrue(any(row["noisy_surface"] == "cia" for row in self.risks))

    def test_existing_curated_keys_are_detected_case_insensitively(self):
        for row in self.inventory:
            self.assertEqual(row["case_insensitive_key"], row["noisy_surface"].casefold())
        item = {
            "annotation_targets": Counter({"target": 1}),
            "reference_targets": Counter({"target": 1}),
            "categories": {"ABBREVIATION"},
            "reference_unaligned": 0,
            "occurrences": 1,
            "contexts": {"context"},
            "full_contexts": {"full context"},
            "sample_ids": {"sample"},
            "raw_surface_variants": Counter({"FORM": 1}),
        }
        entry, conflict = builder.classify_surface("FORM", item, [], set(), {"FORM": {"normalized": "TARGET"}})
        self.assertIsNotNone(conflict)
        self.assertEqual(entry["noisy_surface"], "form")
        self.assertEqual(entry["existing_curated_target"], "target")
        self.assertTrue(entry["existing_curated_key_collision_exists_case_insensitive"])
        self.assertIn("already_covered_by_existing_curated_mapping_same_target", entry["exclusion_reasons"])

    def test_no_slang_category_is_added(self):
        accepted = self.mapping["accepted"]
        self.assertEqual(set(accepted), {"abbreviation", "spelling_variation"})


if __name__ == "__main__":
    unittest.main()
