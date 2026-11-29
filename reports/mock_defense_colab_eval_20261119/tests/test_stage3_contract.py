import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE))
sys.path.insert(0, str(BUNDLE / "native"))
import runner
from app.services import gec


def _write_json(directory, filename, document):
    raw = json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    (directory / filename).write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def valid_payload():
    vocab = {"$KEEP": 0}
    for index in range(1, 1913):
        vocab[f"$TRANSFORM_INSERT_HYPHEN@{index + 10}"] = index
    for index, label in enumerate(gec.STAGE3_APPENDED_LABELS, 1913):
        vocab[label] = index
    vocab_sha = gec._vocabulary_sha256(vocab)
    stage3_source_sha = "a" * 64
    parent = {
        "checkpoint_sha256": gec.STAGE2_PARENT_CHECKPOINT_SHA256,
        "label_vocab_sha256": vocab_sha,
        "model_id": gec.MODEL_ID,
        "model_revision": gec.MODEL_REVISION,
        "model_state_loaded_strictly": True,
        "run_id": gec.STAGE2_PARENT_RUN_ID,
        "selected_epoch": 1,
        "selection_dev_v2_sha256": gec.STAGE2_SELECTION_DEV_V2_SHA256,
        "selection_result_path": "/downloaded/stage2_dev_v2_selection_results.json",
        "selection_result_sha256": gec.STAGE2_SELECTION_RESULT_SHA256,
        "source_manifest_sha256": gec.STAGE2_PARENT_SOURCE_MANIFEST_SHA256,
        "stage3_dev_sha256": "f" * 64,
        "stage3_train_sha256": "c" * 64,
    }
    hashes = {
        "label_vocab": vocab_sha,
        "phase10_manifest": stage3_source_sha,
        "resolved_config": gec.STAGE3_RESOLVED_CONFIG_SHA256,
        "stage3_dev": parent["stage3_dev_sha256"],
        "stage3_train": parent["stage3_train_sha256"],
    }
    config = {
        "stage": "stage3",
        "run_id": gec.STAGE3_RUN_ID,
        "model_id": gec.MODEL_ID,
        "model_revision": gec.MODEL_REVISION,
        "keep_label_id": 0,
        "vocabulary_support_scope": "train_stage2_and_stage3_union",
        "expected_hashes": hashes.copy(),
        "stage3_parent_provenance": parent.copy(),
        "reproducibility_metadata": {
            "manifest_kind": "stage3_train_v2_handoff",
            "resolved_config_sha256": gec.STAGE3_RESOLVED_CONFIG_SHA256,
            "stage2_parent_checkpoint_sha256": gec.STAGE2_PARENT_CHECKPOINT_SHA256,
            "stage2_parent_source_manifest_sha256": gec.STAGE2_PARENT_SOURCE_MANIFEST_SHA256,
            "stage2_selection_result_sha256": gec.STAGE2_SELECTION_RESULT_SHA256,
            "stage3_dev_sha256": parent["stage3_dev_sha256"],
            "stage3_train_sha256": parent["stage3_train_sha256"],
            "test_used": False,
        },
    }
    metadata = {
        "stage": "stage3",
        "run_id": gec.STAGE3_RUN_ID,
        "model_id": gec.MODEL_ID,
        "model_revision": gec.MODEL_REVISION,
        "selected_best": False,
        "vocabulary_support_scope": "train_stage2_and_stage3_union",
        "label_vocab_hash": vocab_sha,
        "source_manifest_hash": stage3_source_sha,
        "stage3_parent": parent.copy(),
    }
    state = {
        "correction_head.weight": SimpleNamespace(shape=(1916, 1024)),
        "correction_head.bias": SimpleNamespace(shape=(1916,)),
        "detection_head.weight": SimpleNamespace(shape=(2, 1024)),
        "detection_head.bias": SimpleNamespace(shape=(2,)),
    }
    payload = {
        "format_version": 1,
        "config": config,
        "metadata": metadata,
        "hashes": hashes.copy(),
        "label_vocab": vocab,
        "model_state": state,
        "training_state": {"epoch": 2, "best_epoch": 2},
    }
    return payload


def write_lineage(
    directory,
    payload,
    *,
    parent_selection_result_sha256=None,
    selection_run_id=None,
):
    directory.mkdir(parents=True, exist_ok=True)
    config = payload["config"]
    parent = config["stage3_parent_provenance"]
    hashes = payload["hashes"]
    vocab_sha = hashes["label_vocab"]
    selection = {
        "status": "STAGE2_DEV_V2_SELECTION_COMPLETE",
        "run_id": selection_run_id or gec.STAGE2_PARENT_RUN_ID,
        "selected_epoch": 1,
        "selected_checkpoint": "/selected/epoch_001.pt",
        "selected_checkpoint_sha256": gec.STAGE2_PARENT_CHECKPOINT_SHA256,
        "label_vocab_size": gec.STAGE3_LABEL_VOCAB_SIZE,
        "label_vocab_sha256": vocab_sha,
        "dev_v2_sha256": gec.STAGE2_SELECTION_DEV_V2_SHA256,
        "epochs": {
            str(epoch): {
                "epoch": epoch,
                "checkpoint_path": f"/selected/epoch_{epoch:03d}.pt",
                "checkpoint_sha256": (
                    gec.STAGE2_PARENT_CHECKPOINT_SHA256 if epoch == 1 else f"{epoch}" * 64
                ),
            }
            for epoch in range(1, 6)
        },
    }
    selection_sha = _write_json(directory, "stage2_selection_results.json", selection)
    _write_json(directory, "stage2_dev_v2_selection_results.json", selection)
    recorded_selection_sha = parent_selection_result_sha256 or selection_sha
    parent["selection_result_sha256"] = recorded_selection_sha
    payload["metadata"]["stage3_parent"]["selection_result_sha256"] = recorded_selection_sha
    config["reproducibility_metadata"]["stage2_selection_result_sha256"] = recorded_selection_sha

    resolved_config = {
        "stage": "stage3",
        "model_id": gec.MODEL_ID,
        "model_revision": gec.MODEL_REVISION,
        "sha256": gec.STAGE3_RESOLVED_CONFIG_SHA256,
        "handoff_manifest_sha256": hashes["phase10_manifest"],
        "stage2_parent": {
            key: parent[key]
            for key in ("run_id", "selected_epoch", "checkpoint_sha256", "selection_result_sha256",
                        "source_manifest_sha256", "label_vocab_sha256")
        },
        "stage3_train_sha256": hashes["stage3_train"],
        "stage3_dev_sha256": hashes["stage3_dev"],
    }
    _write_json(directory, "resolved_config.json", resolved_config)
    run_manifest = {
        "run_id": gec.STAGE3_RUN_ID,
        "stage": "stage3",
        "status": "completed",
        "best_epoch": 2,
        "model_id": gec.MODEL_ID,
        "model_revision": gec.MODEL_REVISION,
        "epoch_checkpoint_sha256": {"2": gec.STAGE3_CHECKPOINT_SHA256},
        "stage3_parent": parent.copy(),
        "config": config.copy(),
        "hashes": hashes.copy(),
    }
    manifest_sha = _write_json(directory, "run_manifest.json", run_manifest)
    return {
        "run_manifest.json": manifest_sha,
        "resolved_config.json": hashlib.sha256((directory / "resolved_config.json").read_bytes()).hexdigest(),
        "stage2_selection_results.json": selection_sha,
        "stage2_dev_v2_selection_results.json": selection_sha,
    }


class Stage3ContractTests(unittest.TestCase):
    def validate(self, payload, directory, pinned_hashes, checkpoint_sha=None):
        actual_vocab_sha = gec._vocabulary_sha256(payload["label_vocab"])
        with patch.object(gec, "STAGE3_LABEL_VOCAB_SHA256", actual_vocab_sha), patch.object(
            gec, "STAGE3_LINEAGE_FILE_SHA256", pinned_hashes
        ), patch.object(gec, "STAGE2_SELECTION_RESULT_SHA256", pinned_hashes["stage2_selection_results.json"]):
            return gec._validate_checkpoint(
                payload,
                checkpoint_sha256=checkpoint_sha or gec.STAGE3_CHECKPOINT_SHA256,
                lineage_dir=directory,
            )

    def test_real_observed_epoch_checkpoint_lineage_layout_is_accepted(self):
        payload = valid_payload()
        self.assertIn("stage3_parent_provenance", payload["config"])
        self.assertNotIn("stage2_parent_checkpoint", payload["config"]["expected_hashes"])
        self.assertNotIn("stage2_parent_checkpoint", payload["hashes"])
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            pinned = write_lineage(directory, payload)
            vocab, metadata = self.validate(payload, directory, pinned)
        self.assertEqual(len(vocab), 1916)
        self.assertEqual(metadata["run_id"], gec.STAGE3_RUN_ID)
        self.assertEqual(metadata["selected_epoch"], 2)
        self.assertTrue(metadata["parent_lineage_verified"])
        self.assertEqual(metadata["stage2_parent"]["selected_epoch"], 1)
        self.assertEqual(metadata["stage2_parent"]["checkpoint_sha256"], gec.STAGE2_PARENT_CHECKPOINT_SHA256)
        self.assertEqual(metadata["stage2_selection_result_sha256"], pinned["stage2_selection_results.json"])
        self.assertEqual([vocab[x] for x in gec.STAGE3_APPENDED_LABELS], [1913, 1914, 1915])

    def test_checkpoint_hash_run_epoch_model_vocab_and_heads_fail_closed(self):
        payload = valid_payload()
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            pinned = write_lineage(directory, payload)
            with self.assertRaisesRegex(gec.GECCheckpointError, "checkpoint SHA-256"):
                self.validate(payload, directory, pinned, checkpoint_sha="0" * 64)
            for name, mutate, message in (
                ("run id", lambda p: p["metadata"].update(run_id="wrong-run"), "run ID"),
                ("revision", lambda p: p["metadata"].update(model_revision="0" * 40), "model ID or revision"),
                ("head", lambda p: p["model_state"].update({"correction_head.weight": SimpleNamespace(shape=(1913, 1024))}), "model heads"),
                ("detection head", lambda p: p["model_state"].update({"detection_head.weight": SimpleNamespace(shape=(3, 1024))}), "model heads"),
            ):
                candidate = valid_payload()
                mutate(candidate)
                with self.subTest(name=name), self.assertRaisesRegex(gec.GECCheckpointError, message):
                    self.validate(candidate, directory, pinned)

            wrong_epoch = valid_payload()
            wrong_epoch["training_state"]["epoch"] = 3
            with self.assertRaisesRegex(gec.GECCheckpointError, "epoch 2"):
                self.validate(wrong_epoch, directory, pinned)

            wrong_vocab = valid_payload()
            wrong_vocab["hashes"]["label_vocab"] = "0" * 64
            wrong_vocab["config"]["expected_hashes"]["label_vocab"] = "0" * 64
            with self.assertRaisesRegex(gec.GECCheckpointError, "vocabulary hash"):
                self.validate(wrong_vocab, directory, pinned)

            wrong_count = valid_payload()
            wrong_count["label_vocab"]["$TRANSFORM_INSERT_HYPHEN@9999"] = 1916
            wrong_count["model_state"]["correction_head.weight"] = SimpleNamespace(shape=(1917, 1024))
            with self.assertRaisesRegex(gec.GECCheckpointError, "must contain 1916 labels"):
                self.validate(wrong_count, directory, pinned)

    def test_parent_hash_epoch_selection_identity_and_missing_receipt_are_rejected(self):
        cases = (
            ("parent run id", lambda p: p["config"]["stage3_parent_provenance"].update(run_id="wrong-parent-run"),
             lambda p: p["metadata"]["stage3_parent"].update(run_id="wrong-parent-run")),
            ("parent SHA", lambda p: p["config"]["stage3_parent_provenance"].update(checkpoint_sha256="0" * 64),
             lambda p: p["metadata"]["stage3_parent"].update(checkpoint_sha256="0" * 64)),
            ("parent epoch", lambda p: p["config"]["stage3_parent_provenance"].update(selected_epoch=2),
             lambda p: p["metadata"]["stage3_parent"].update(selected_epoch=2)),
        )
        for label, mutate_config, mutate_metadata in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                candidate = valid_payload()
                mutate_config(candidate)
                mutate_metadata(candidate)
                pinned = write_lineage(directory, candidate)
                with self.assertRaisesRegex(gec.GECCheckpointError, "parent lineage"):
                    self.validate(candidate, directory, pinned)

        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            wrong_receipt_run = valid_payload()
            pinned = write_lineage(directory, wrong_receipt_run, selection_run_id="wrong-parent-run")
            with self.assertRaisesRegex(gec.GECCheckpointError, "parent lineage"):
                self.validate(wrong_receipt_run, directory, pinned)

        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            wrong_selection_identity = valid_payload()
            pinned = write_lineage(
                directory, wrong_selection_identity,
                parent_selection_result_sha256="0" * 64,
            )
            with self.assertRaisesRegex(gec.GECCheckpointError, "parent lineage"):
                self.validate(wrong_selection_identity, directory, pinned)

        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            baseline = valid_payload()
            pinned = write_lineage(directory, baseline)
            (directory / "stage2_dev_v2_selection_results.json").unlink()
            with self.assertRaisesRegex(gec.GECCheckpointError, "lineage evidence is missing"):
                self.validate(baseline, directory, pinned)

    def test_tampered_stage2_copy_or_stage3_receipt_is_rejected(self):
        for filename in ("stage2_selection_results.json", "run_manifest.json"):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                payload = valid_payload()
                pinned = write_lineage(directory, payload)
                with (directory / filename).open("ab") as handle:
                    handle.write(b" ")
                with self.assertRaisesRegex(gec.GECCheckpointError, "SHA-256 mismatch"):
                    self.validate(payload, directory, pinned)

    def test_provisional_checkpoint_layout_is_rejected(self):
        payload = valid_payload()
        payload["config"]["reproducibility_metadata"]["manifest_kind"] = "gate4_provisional"
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            pinned = write_lineage(directory, payload)
            with self.assertRaisesRegex(gec.GECCheckpointError, "reproducibility metadata"):
                self.validate(payload, directory, pinned)

    def test_runner_accepts_only_definitive_checkpoint_hash_and_filename(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "epoch_002.pt"
            checkpoint.write_bytes(b"checkpoint")
            with patch.object(runner, "sha256", return_value=runner.CHECKPOINT_SHA256):
                self.assertEqual(runner.verify_checkpoint(checkpoint), runner.CHECKPOINT_SHA256)
            with patch.object(runner, "sha256", return_value="0" * 64):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    runner.verify_checkpoint(checkpoint)
            other_name = Path(temp) / "best.pt"
            other_name.write_bytes(b"checkpoint")
            with patch.object(runner, "sha256", return_value=runner.CHECKPOINT_SHA256):
                with self.assertRaisesRegex(ValueError, "must be named epoch_002.pt"):
                    runner.verify_checkpoint(other_name)

    def test_runner_output_preserves_all_ids_model_and_pairing(self):
        rows = [{"sample_id": str(i)} for i in range(8199)]
        outputs = [{"sample_id": str(i), "checkpoint_sha256": "a" * 64,
                    "input_sha256": "b" * 64,
                    "condition_pairing": ["NORMALIZED_GEC", "NON_NORMALIZED_GEC"]}
                   for i in range(8199)]
        runner.validate_output_rows(rows, outputs, "a" * 64, "b" * 64)
        with self.assertRaisesRegex(ValueError, "row count"):
            runner.validate_output_rows(rows, outputs[:-1], "a" * 64, "b" * 64)
        outputs[1]["sample_id"] = outputs[0]["sample_id"]
        with self.assertRaisesRegex(ValueError, "IDs or input ordering"):
            runner.validate_output_rows(rows, outputs, "a" * 64, "b" * 64)
        outputs[1]["sample_id"] = "1"
        outputs[0]["checkpoint_sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "model SHA"):
            runner.validate_output_rows(rows, outputs, "a" * 64, "b" * 64)


if __name__ == "__main__":
    unittest.main()
