from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))

import generate_candidate_inputs as generation


class CandidateGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.normalizers = generation.make_normalizers(REPO)

    def test_candidate_configuration_serialization_is_stable(self):
        by_name = dict(generation.CANDIDATES)
        self.assertEqual(
            generation.stable_json(by_name["candidate_short_gate"]),
            '{"max_edit_distance":2,"minimum_token_length_for_dld2":4,"use_curated_mappings":true}',
        )
        self.assertIsNone(by_name["candidate_current"]["minimum_token_length_for_dld2"])

    def test_short_gate_blocks_dld2_only_below_boundary(self):
        current = self.normalizers["candidate_current"]
        short_gate = self.normalizers["candidate_short_gate"]
        with patch.object(current, "_collect_candidates", return_value={"ang": 1.0}), patch.object(
            short_gate, "_collect_candidates", return_value={"ang": 1.0}
        ):
            self.assertEqual(current._normalize_automatic("xnd")[0], "ang")
            self.assertEqual(short_gate._normalize_automatic("xnd")[0], "xnd")
        with patch.object(current, "_collect_candidates", return_value={"tayo": 1.0}), patch.object(
            short_gate, "_collect_candidates", return_value={"tayo": 1.0}
        ):
            self.assertEqual(current._normalize_automatic("taxy")[0], "tayo")
            self.assertEqual(short_gate._normalize_automatic("taxy")[0], "tayo")

    def test_curated_mapping_bypasses_short_token_gate(self):
        outputs = []
        for candidate in ("candidate_current", "candidate_short_gate"):
            normalizer = self.normalizers[candidate]
            original_mappings = normalizer.curated_mappings
            original_pattern = normalizer._curated_pattern
            try:
                normalizer.curated_mappings = {"po": {"normalized": "poe", "source_id": "test"}}
                normalizer._curated_pattern = normalizer._compile_curated_pattern(normalizer.curated_mappings)
                outputs.append(normalizer.normalize_text("po")[0])
            finally:
                normalizer.curated_mappings = original_mappings
                normalizer._curated_pattern = original_pattern
        self.assertEqual(outputs, ["poe", "poe"])

    def test_runtime_default_matches_explicit_current_configuration(self):
        normalizer_class = generation.load_runtime_normalizer(REPO)
        default = normalizer_class()
        explicit = normalizer_class(
            max_edit_distance=2,
            minimum_token_length_for_dld2=None,
            use_curated_mappings=True,
        )
        fixture = "Hnd ko pa alam kung tama ito."
        self.assertEqual(default.normalize_text(fixture)[0], explicit.normalize_text(fixture)[0])

    def test_very_long_tokens_remain_unchanged(self):
        text = "x" * 129
        output, changes = self.normalizers["candidate_current"].normalize_text(text)
        self.assertEqual(output, text)
        self.assertEqual(changes, [])

    def test_normalizer_only_score_uses_normalized_reference(self):
        source = [
            {
                "sample_id": "s1",
                "non_normalized_input": "aq",
                "normalized_reference": "ako",
                "primary_noise_type": "SPELLING_VARIATION",
                "grammar_target": "other target",
            }
        ]
        outputs = [
            {
                "sample_id": "s1",
                "candidate_name": name,
                "non_normalized_input": "aq",
                "candidate_normalizer_output": "ako",
                "primary_noise_type": "SPELLING_VARIATION",
            }
            for name, _config in generation.CANDIDATES
        ]
        scores = generation.collect_normalizer_only_metrics(source, outputs)
        overall = [row for row in scores if row["noise_type"] == "OVERALL"]
        self.assertEqual(len(overall), len(generation.CANDIDATES))
        self.assertTrue(all(row["TP"] == 1 and row["FP"] == 0 and row["FN"] == 0 for row in overall))
        self.assertTrue(all(row["target_field"] == "normalized_reference" for row in overall))
        self.assertTrue(all(row["evaluation_label"] == "PRELIMINARY_SYNTHETIC_TUNING_NORMALIZER_ONLY" for row in overall))

    def test_candidate_row_validation_preserves_ids_and_common_source(self):
        source = [
            {"sample_id": "s1", "non_normalized_input": "raw 1", "grammar_target": "target 1", "primary_noise_type": "SLANG"},
            {"sample_id": "s2", "non_normalized_input": "raw 2", "grammar_target": "target 2", "primary_noise_type": "ABBREVIATION"},
        ]
        candidates = (("a", {}), ("b", {}))
        valid = [
            {**row, "candidate_name": name, "candidate_normalizer_output": f"norm {row['sample_id']}"}
            for name, _config in candidates
            for row in source
        ]
        generation.validate_candidate_rows(valid, source, candidates)
        with self.assertRaisesRegex(ValueError, "Sample ID order"):
            generation.validate_candidate_rows(valid[1:2] + valid[:1] + valid[2:], source, candidates)
        with self.assertRaisesRegex(ValueError, "grammar_target changed"):
            changed = [dict(row) for row in valid]
            changed[0]["grammar_target"] = "other"
            generation.validate_candidate_rows(changed, source, candidates)

    def test_parquet_sha_is_stable_for_identical_ordered_rows(self):
        rows = [
            {"sample_id": "one", "candidate_name": "candidate_current", "candidate_normalizer_output": "ang bata"},
            {"sample_id": "two", "candidate_name": "candidate_current", "candidate_normalizer_output": "kumusta"},
        ]
        with tempfile.TemporaryDirectory() as temp:
            first = Path(temp) / "first.parquet"
            second = Path(temp) / "second.parquet"
            generation.write_candidate_parquet(rows, first)
            generation.write_candidate_parquet(rows, second)
            first_sha = hashlib.sha256(first.read_bytes()).hexdigest()
            second_sha = hashlib.sha256(second.read_bytes()).hexdigest()
        self.assertEqual(first_sha, second_sha)


if __name__ == "__main__":
    unittest.main()
