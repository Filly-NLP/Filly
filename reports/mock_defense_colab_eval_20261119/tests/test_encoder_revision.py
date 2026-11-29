import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import importlib.util

BUNDLE = Path(__file__).resolve().parents[1]
sys_path = str(BUNDLE / "native")
import sys
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)
from app.services import gec

ASSET_SOURCE = BUNDLE / "tokenizer_reference"
ASSET_MANIFEST = ASSET_SOURCE / "asset_sha256.json"


def make_snapshot(root, revision=gec.MODEL_REVISION):
    snapshot = (
        Path(root)
        / "models--jcblaise--roberta-tagalog-large"
        / "snapshots"
        / revision
    )
    snapshot.mkdir(parents=True)
    for filename in gec.ENCODER_ASSET_FILES:
        shutil.copyfile(ASSET_SOURCE / filename, snapshot / filename)
    return snapshot


class EncoderRevisionTests(unittest.TestCase):
    def test_correct_pinned_snapshot_and_six_assets_are_accepted(self):
        with tempfile.TemporaryDirectory() as temp:
            snapshot = make_snapshot(temp)
            proof = gec._verify_encoder_snapshot(snapshot, ASSET_MANIFEST)
        self.assertTrue(proof["encoder_assets_verified"])
        self.assertEqual(proof["encoder_snapshot_revision"], gec.MODEL_REVISION)
        self.assertEqual(proof["encoder_asset_manifest_sha256"], gec.ENCODER_ASSET_MANIFEST_SHA256)
        self.assertEqual(proof["encoder_asset_hashes"], gec.ENCODER_ASSET_SHA256)

    def test_wrong_snapshot_revision_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            snapshot = make_snapshot(temp, revision="0" * 40)
            with self.assertRaisesRegex(gec.GECCheckpointError, "pinned Hugging Face commit"):
                gec._verify_encoder_snapshot(snapshot, ASSET_MANIFEST)

    def test_tampered_config_and_tokenizer_assets_are_rejected(self):
        for filename in ("config.json", "tokenizer.json"):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as temp:
                snapshot = make_snapshot(temp)
                with (snapshot / filename).open("ab") as handle:
                    handle.write(b"tampered")
                with self.assertRaisesRegex(gec.GECCheckpointError, "asset SHA-256 mismatch"):
                    gec._verify_encoder_snapshot(snapshot, ASSET_MANIFEST)

    def test_missing_asset_and_unexpected_asset_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            snapshot = make_snapshot(temp)
            (snapshot / "merges.txt").unlink()
            with self.assertRaisesRegex(gec.GECCheckpointError, "exactly the six"):
                gec._verify_encoder_snapshot(snapshot, ASSET_MANIFEST)

        with tempfile.TemporaryDirectory() as temp:
            snapshot = make_snapshot(temp)
            (snapshot / "pytorch_model.bin").write_bytes(b"unverified optional weight")
            with self.assertRaisesRegex(gec.GECCheckpointError, "exactly the six"):
                gec._verify_encoder_snapshot(snapshot, ASSET_MANIFEST)

    def test_tampered_asset_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            snapshot = make_snapshot(temp)
            bad_manifest = Path(temp) / "asset_sha256.json"
            shutil.copyfile(ASSET_MANIFEST, bad_manifest)
            with bad_manifest.open("ab") as handle:
                handle.write(b" ")
            with self.assertRaisesRegex(gec.GECCheckpointError, "manifest SHA-256 mismatch"):
                gec._verify_encoder_snapshot(snapshot, bad_manifest)

    def test_missing_local_commit_hash_is_accepted_only_after_asset_proof(self):
        with tempfile.TemporaryDirectory() as temp:
            snapshot = make_snapshot(temp)
            proof = gec._verify_encoder_snapshot(snapshot, ASSET_MANIFEST)
            self.assertIsNone(gec._validate_encoder_config_revision(
                SimpleNamespace(_commit_hash=None),
                verified_revision=proof["encoder_snapshot_revision"],
            ))
            with self.assertRaisesRegex(gec.GECCheckpointError, "not backed by the pinned snapshot"):
                gec._validate_encoder_config_revision(
                    SimpleNamespace(_commit_hash=None),
                    verified_revision="0" * 40,
                )

    def test_fake_commit_hash_does_not_bypass_asset_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            snapshot = make_snapshot(temp)
            with (snapshot / "config.json").open("ab") as handle:
                handle.write(b"tampered")
            fake_config = SimpleNamespace(_commit_hash=gec.MODEL_REVISION)
            with self.assertRaisesRegex(gec.GECCheckpointError, "asset SHA-256 mismatch"):
                proof = gec._verify_encoder_snapshot(snapshot, ASSET_MANIFEST)
                gec._validate_encoder_config_revision(
                    fake_config,
                    verified_revision=proof["encoder_snapshot_revision"],
                )

    def test_conflicting_config_commit_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            proof = gec._verify_encoder_snapshot(make_snapshot(temp), ASSET_MANIFEST)
            with self.assertRaisesRegex(gec.GECCheckpointError, "conflicting model revision"):
                gec._validate_encoder_config_revision(
                    SimpleNamespace(_commit_hash="0" * 40),
                    verified_revision=proof["encoder_snapshot_revision"],
                )

    def test_snapshot_tokenizer_file_paths_prove_the_pinned_revision(self):
        with tempfile.TemporaryDirectory() as temp:
            snapshot = make_snapshot(temp)
            tokenizer = SimpleNamespace(init_kwargs={
                "tokenizer_file": str(snapshot / "tokenizer.json"),
                "vocab_file": str(snapshot / "vocab.json"),
                "merges_file": str(snapshot / "merges.txt"),
            })
            self.assertEqual(gec._snapshot_revision_from_tokenizer(tokenizer), gec.MODEL_REVISION)

    def test_transformers_5221_local_snapshot_loader_behavior(self):
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers is not installed in this test environment")
        import transformers
        if transformers.__version__ != gec.TRANSFORMERS_VERSION:
            self.skipTest(f"requires transformers=={gec.TRANSFORMERS_VERSION}")
        from transformers import AutoConfig, AutoTokenizer

        with tempfile.TemporaryDirectory() as temp:
            snapshot = make_snapshot(temp)
            config = AutoConfig.from_pretrained(str(snapshot), local_files_only=True)
            self.assertIsNone(getattr(config, "_commit_hash", None))
            tokenizer = AutoTokenizer.from_pretrained(
                str(snapshot),
                local_files_only=True,
                use_fast=True,
                add_prefix_space=True,
            )
            self.assertEqual(gec._snapshot_revision_from_tokenizer(tokenizer), gec.MODEL_REVISION)


if __name__ == "__main__":
    unittest.main()
