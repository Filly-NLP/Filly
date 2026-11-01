from __future__ import annotations

import copy
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import pytest
import torch

from app.services import gec as native_gec
from scripts import evaluate_duplicate_bounded_focused as focused
from scripts import evaluate_duplicate_candidate_adapter as adapter


def _contract_envelopes() -> tuple[dict, dict, dict, dict]:
    vocabulary = {"$KEEP": 0, "$DELETE": 1}
    vocabulary_hash = native_gec._vocabulary_sha256(vocabulary)
    parent_source = "1" * 64
    stage2_parent = "2" * 64
    candidate_manifest = "3" * 64
    parent_hashes = {
        "label_vocab": vocabulary_hash,
        "phase10_manifest": parent_source,
        "stage2_parent_checkpoint": stage2_parent,
    }
    parent_provenance = {
        "run_id": "stage2-run",
        "checkpoint_sha256": stage2_parent,
        "label_vocab_sha256": vocabulary_hash,
        "source_manifest_sha256": parent_source,
        "model_id": native_gec.MODEL_ID,
        "model_revision": native_gec.MODEL_REVISION,
    }
    parent_config = {
        "stage": "stage3",
        "model_id": native_gec.MODEL_ID,
        "model_revision": native_gec.MODEL_REVISION,
        "keep_label_id": 0,
        "run_id": "stage3-parent",
        "dropout": 0.1,
        "detection_loss_weight": 1.0,
        "source_manifest_sha256": parent_source,
        "vocabulary_support_scope": "train_stage2_and_stage3_union",
        "expected_hashes": {
            "label_vocab": vocabulary_hash,
            "phase10_manifest": parent_source,
            "stage2_parent_checkpoint": stage2_parent,
        },
    }
    parent_metadata = {
        "stage": "stage3",
        "selected_best": True,
        "run_id": "stage3-parent",
        "model_id": native_gec.MODEL_ID,
        "model_revision": native_gec.MODEL_REVISION,
        "source_manifest_hash": parent_source,
        "label_vocab_hash": vocabulary_hash,
        "vocabulary_support_scope": "train_stage2_and_stage3_union",
        "stage3_parent": parent_provenance,
    }
    model_state = {
        "correction_head.weight": torch.zeros(2, 1024),
        "correction_head.bias": torch.zeros(2),
        "detection_head.weight": torch.zeros(2, 1024),
        "detection_head.bias": torch.zeros(2),
    }
    schema = adapter._actual_model_state_schema(model_state)
    parent_envelope = {
        "schema_version": 1,
        "checkpoint_role": "parent",
        "checkpoint_sha256": focused.EXPECTED_PARENT_SHA256,
        "sha256_verified_before_metadata_read": True,
        "format_version": 1,
        "config": parent_config,
        "metadata": parent_metadata,
        "hashes": parent_hashes,
        "label_vocab": vocabulary,
        "model_state_schema": schema,
    }

    candidate_config = {
        "stage": "stage3",
        "model_id": native_gec.MODEL_ID,
        "model_revision": native_gec.MODEL_REVISION,
        "dropout": 0.1,
        "detection_loss_weight": 1.0,
        "source_manifest_sha256": parent_source,
        "phase10_manifest_sha256": candidate_manifest,
        "parent_checkpoint_sha256": focused.EXPECTED_PARENT_SHA256,
    }
    candidate_metadata = {
        "stage": "stage3",
        "selected_best": True,
        "run_id": focused.EXPECTED_CANDIDATE_EXPERIMENT,
        "model_id": native_gec.MODEL_ID,
        "model_revision": native_gec.MODEL_REVISION,
        "source_manifest_hash": candidate_manifest,
        "label_vocab_hash": vocabulary_hash,
        "vocabulary_support_scope": "train_stage2_and_stage3_union",
        "stage3_parent": copy.deepcopy(parent_provenance),
        "stage3_warm_start_parent": {"checkpoint_sha256": focused.EXPECTED_PARENT_SHA256},
        "optimizer_updates": 100,
        "optimizer_update_attempts": 100,
        "skipped_optimizer_steps": 0,
        "synthetic_test_opened": False,
    }
    candidate_hashes = {
        "label_vocab": vocabulary_hash,
        "phase10_manifest": candidate_manifest,
        "resolved_config": "4" * 64,
    }
    candidate_envelope = {
        "schema_version": 1,
        "checkpoint_role": "candidate",
        "checkpoint_sha256": focused.EXPECTED_CANDIDATE_SHA256,
        "sha256_verified_before_metadata_read": True,
        "format_version": 1,
        "config": candidate_config,
        "metadata": candidate_metadata,
        "hashes": candidate_hashes,
        "label_vocab": vocabulary,
        "model_state_schema": schema,
    }
    payload = {
        "format_version": 1,
        "config": copy.deepcopy(candidate_config),
        "metadata": copy.deepcopy(candidate_metadata),
        "hashes": copy.deepcopy(candidate_hashes),
        "label_vocab": copy.deepcopy(vocabulary),
        "model_state": model_state,
    }
    run_provenance = {
        "run_id": focused.EXPECTED_CANDIDATE_RUN_ID,
        "experiment_id": focused.EXPECTED_CANDIDATE_EXPERIMENT,
    }
    return parent_envelope, candidate_envelope, payload, run_provenance


def test_transient_envelope_validates_candidate_weights_with_native_contract() -> None:
    parent, candidate, payload, provenance = _contract_envelopes()
    validation_payload = adapter._require_candidate_contract(payload, parent, candidate, provenance)

    assert validation_payload["model_state"] is payload["model_state"]
    assert validation_payload["metadata"]["run_id"] == "stage3-parent"
    assert validation_payload["metadata"]["source_manifest_hash"] == parent["hashes"]["phase10_manifest"]
    assert validation_payload["config"]["keep_label_id"] == 0
    assert validation_payload["config"]["expected_hashes"]["phase10_manifest"] == parent["hashes"]["phase10_manifest"]
    assert payload["config"].get("keep_label_id") is None

    vocabulary, metadata = native_gec._validate_checkpoint(validation_payload)
    assert vocabulary == payload["label_vocab"]
    assert metadata["run_id"] == "stage3-parent"
    assert metadata["source_manifest_hash"] == parent["hashes"]["phase10_manifest"]
    assert metadata["label_vocab_sha256"] == payload["hashes"]["label_vocab"]

    with adapter.candidate_native_validator_scope(parent, candidate, provenance) as state:
        _, candidate_metadata = native_gec._validate_checkpoint(payload)
        assert candidate_metadata["run_id"] == focused.EXPECTED_CANDIDATE_EXPERIMENT
        assert candidate_metadata["source_manifest_hash"] == payload["hashes"]["phase10_manifest"]
        assert state["candidate_metadata"]["stage3_parent"] == payload["metadata"]["stage3_parent"]


def test_scoped_validator_restores_native_function_and_preserves_payload() -> None:
    parent, candidate, payload, provenance = _contract_envelopes()
    before = copy.deepcopy({key: value for key, value in payload.items() if key != "model_state"})
    original = native_gec._validate_checkpoint

    with adapter.candidate_native_validator_scope(parent, candidate, provenance) as state:
        vocabulary, metadata = native_gec._validate_checkpoint(payload)
        assert vocabulary == payload["label_vocab"]
        assert metadata["run_id"] == focused.EXPECTED_CANDIDATE_EXPERIMENT
        assert state["calls"] == 1
        assert len(state["transient_envelope_sha256"]) == 64

    assert native_gec._validate_checkpoint is original
    assert {key: value for key, value in payload.items() if key != "model_state"} == before


def test_scoped_validator_fails_closed_on_vocab_mismatch_and_restores() -> None:
    parent, candidate, payload, provenance = _contract_envelopes()
    candidate["label_vocab"] = {"$KEEP": 1, "$DELETE": 0}
    payload["label_vocab"] = copy.deepcopy(candidate["label_vocab"])
    original = native_gec._validate_checkpoint

    with pytest.raises(adapter.AdapterValidationError, match="mapping differs"):
        with adapter.candidate_native_validator_scope(parent, candidate, provenance):
            native_gec._validate_checkpoint(payload)

    assert native_gec._validate_checkpoint is original


def test_candidate_payload_rejects_conflicting_runtime_settings() -> None:
    parent, candidate, payload, provenance = _contract_envelopes()
    candidate["config"]["dropout"] = 0.3
    payload["config"]["dropout"] = 0.3

    with pytest.raises(adapter.AdapterValidationError, match="construction settings differ"):
        adapter._require_candidate_contract(payload, parent, candidate, provenance)


def test_metadata_envelope_preflight_uses_meta_tensors_and_native_validator() -> None:
    parent, candidate, _, provenance = _contract_envelopes()

    result = adapter.validate_envelope_contract(parent, candidate, provenance)

    assert result["native_parent_contract_validated"] is True
    assert result["candidate_vocab_entries"] == len(candidate["label_vocab"])
    assert result["candidate_model_state_tensor_count"] == len(candidate["model_state_schema"])
    assert result["tensor_storage_payloads_read"] is False


def test_candidate_metadata_tuple_matches_json_array_without_value_coercion() -> None:
    parent, candidate, payload, provenance = _contract_envelopes()
    candidate["config"]["head_tensor_shapes"] = {
        "correction_head.weight": [1913, 1024],
        "correction_head.bias": [1913],
        "detection_head.weight": [2, 1024],
        "detection_head.bias": [2],
    }
    payload["config"]["head_tensor_shapes"] = {
        "correction_head.weight": (1913, 1024),
        "correction_head.bias": (1913,),
        "detection_head.weight": (2, 1024),
        "detection_head.bias": (2,),
    }

    adapter._require_candidate_contract(payload, parent, candidate, provenance)


def test_candidate_metadata_tuple_value_mismatch_is_rejected() -> None:
    parent, candidate, payload, provenance = _contract_envelopes()
    candidate["config"]["head_tensor_shapes"] = {"correction_head.weight": [2, 1024]}
    payload["config"]["head_tensor_shapes"] = {"correction_head.weight": (2, 1025)}

    with pytest.raises(adapter.AdapterValidationError, match="config differs"):
        adapter._require_candidate_contract(payload, parent, candidate, provenance)
