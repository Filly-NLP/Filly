import importlib.util
import json
import hashlib
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("generate_curated_sweep.py")
SPEC = importlib.util.spec_from_file_location("curated_sweep_generator_test", SCRIPT)
generator = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(generator)


class CuratedSweepGeneratorTests(unittest.TestCase):
    def test_four_candidate_definitions_are_fixed_and_share_strong_margin(self):
        self.assertEqual(
            [name for name, _, _ in generator.CANDIDATE_SPECS],
            [
                "candidate_strong_anchor",
                "candidate_strong_plus_abbreviation_curated",
                "candidate_strong_plus_spelling_curated",
                "candidate_strong_plus_both_curated",
            ],
        )
        config = {**generator.gc.BASE_CONFIG, "confidence_min_dld_margin": generator.STRONG_MARGIN}
        self.assertEqual(config["confidence_min_dld_margin"], 3)
        self.assertEqual(config["minimum_token_length_for_dld2"], 5)

    def test_accepted_mapping_parser_preserves_evidence_and_normalizes_category(self):
        parsed = generator.parse_accepted_mappings({
            "accepted": {
                "abbreviation": [{"noisy_form": "  Nmn ", "canonical_form": "naman", "support": 5}],
                "spelling_variation": {"kci": {"canonical_form": "kasi", "support": 4}},
            }
        })
        self.assertEqual(parsed["abbreviation"][0]["key"], "nmn")
        self.assertEqual(parsed["abbreviation"][0]["support"], 5)
        self.assertEqual(parsed["spelling_variation"][0]["canonical_form"], "kasi")

    def test_rejects_duplicate_or_cross_category_source_forms(self):
        with self.assertRaisesRegex(ValueError, "duplicate or cross-category"):
            generator.parse_accepted_mappings({
                "accepted": {
                    "abbreviation": [{"noisy_form": "nmn", "canonical_form": "naman"}],
                    "spelling_variation": [{"noisy_form": "NMN", "canonical_form": "namin"}],
                }
            })

    def test_experiment_local_mapping_keeps_source_category_and_deterministic_id(self):
        accepted = generator.parse_accepted_mappings({
            "accepted": {"abbreviation": [{"noisy_form": "nmn", "canonical_form": "naman"}]}
        })
        base = {"slang": {"normalized": "slang", "category": "slang"}}
        merged, included = generator.build_mapping_payload(base, accepted, ("abbreviation",))
        key = generator.gc._curated_form_key("nmn")
        self.assertEqual(merged[key]["normalized"], "naman")
        self.assertEqual(merged[key]["category"], "abbreviation_curated")
        self.assertEqual(merged["slang"]["category"], "slang")
        self.assertEqual(included[key]["mapping_id"], generator.mapping_id(accepted["abbreviation"][0]))

    def test_existing_curated_collision_is_rejected(self):
        accepted = generator.parse_accepted_mappings({
            "accepted": {"abbreviation": [{"noisy_form": "nmn", "canonical_form": "naman"}]}
        })
        with self.assertRaisesRegex(ValueError, "collides with an existing curated mapping"):
            generator.build_mapping_payload({"nmn": {"normalized": "naman"}}, accepted, ("abbreviation",))

    def test_review_must_bind_exact_mapping_bytes_and_valid_verdict(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mapping_path = root / "mapping.json"
            mapping_path.write_text('{"accepted":{"abbreviation":{"nmn":"naman"}}}', encoding="utf-8")
            mapping_payload = json.loads(mapping_path.read_text(encoding="utf-8"))
            file_digest = generator.sha256(mapping_path)
            canonical_digest = hashlib.sha256(json.dumps(mapping_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            accepted = generator.parse_accepted_mappings(mapping_payload)
            review_path = root / "review.json"
            review_path.write_text(json.dumps({
                "verdict": "CURATED_MAPPING_SET_VALID", "reviewer": "independent-reviewer",
                "mapping_set_sha256": canonical_digest, "mapping_set_payload_file_sha256": file_digest,
            }), encoding="utf-8")
            self.assertEqual(generator.validate_review(mapping_path, review_path, accepted)["verdict"], "CURATED_MAPPING_SET_VALID")
            review_path.write_text(json.dumps({
                "verdict": "CURATED_MAPPING_SET_INVALID", "reviewer": "independent-reviewer",
                "mapping_set_sha256": canonical_digest, "mapping_set_payload_file_sha256": file_digest,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "verdict is not"):
                generator.validate_review(mapping_path, review_path, accepted)


if __name__ == "__main__":
    unittest.main()
