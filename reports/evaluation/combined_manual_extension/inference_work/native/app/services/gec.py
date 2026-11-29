"""Checkpoint-backed FILLY GEC inference.

The supplied checkpoint is the custom two-head Stage-3 model from the
Grammar-Error-Correction training repository. This service deliberately fails
closed when that checkpoint or its pinned tokenizer is unavailable; there is
no rule-based or randomly initialized fallback.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from app.services.gec_checkpoint.tokenizer import tokenize_with_offsets
from app.services.gec_checkpoint.transforms import (
    KEEP,
    UnsupportedEditLabel,
    _raw_text_patches,
    apply_labels_to_text,
    validate_label_form,
)
from app.services.gec_checkpoint.segmentation import (
    reassemble_sentences,
    segment_sentences,
)

logger = logging.getLogger(__name__)

MODEL_ID = "jcblaise/roberta-tagalog-large"
MODEL_REVISION = "acb6b204dfb1afdd7476eae5da234cbcf8899846"
TRANSFORMERS_VERSION = "5.22.1"
ENCODER_ASSET_MANIFEST_SHA256 = "880430de8db2a00b899ddb569370b5792834684f64d41987428a0b09c82f3bde"
ENCODER_ASSET_SHA256 = {
    "config.json": "a42c8a4bb706380fbedcf43011ec251b7a58c8813a253b82519ddc1dba2ca9c8",
    "merges.txt": "59c36608e829462775c973a147031e06fa114e7e770d13aec29b5e5bd9d24941",
    "special_tokens_map.json": "c611b1f7d416eb001ee4f293d903ea8c88e703463f1d403f1866a0352743fd00",
    "tokenizer.json": "cabd3923e6ea36f893a795cb969cf8b5ea46a8dde52f3a18732353fb88c22b73",
    "tokenizer_config.json": "ce9d55aa41f019c341fa67a0135192816078cea8c1559e80d6037095bf9f3cad",
    "vocab.json": "1f0873d47572ac985178c802762781b0f602e55e66a5dfd32e852d8599a3438a",
}
ENCODER_ASSET_FILES = frozenset(ENCODER_ASSET_SHA256)
STAGE3_RUN_ID = "stage3_train_v2_20261123T054508Z_6c3a645b"
STAGE3_EPOCH = 2
STAGE3_CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
STAGE3_LABEL_VOCAB_SIZE = 1916
STAGE3_LABEL_VOCAB_SHA256 = "bdd25157621dbefc05b1f312c297222f0a5291bf913f5139927b74e466f7e747"
STAGE3_RESOLVED_CONFIG_SHA256 = "eaaaab6dd29ee2954775a8caad4f2566af1d78e48a8ea40da521bad4b3b5a1b3"
STAGE2_PARENT_RUN_ID = "stage2_train_v2_20261119T034227Z_8562c670"
STAGE2_PARENT_CHECKPOINT_SHA256 = "231d66eea531228bc7888689cd883ae692597c6c00aac70579e87368ea3e35fc"
STAGE2_PARENT_SOURCE_MANIFEST_SHA256 = "cece9c03cb0b0067cbba1c7e9e0c6c4b723a4e8c4bf7bfb7a77f8c83d42be75e"
STAGE2_SELECTION_RESULT_SHA256 = "64cc845cc219baa476f42597fbf976d6eb22a9bd54ba4d7fd0470f237e8e6e25"
STAGE2_SELECTION_DEV_V2_SHA256 = "882f4749c4245a85392e6e63700692325e6a1e7496d58229217f31687b681746"
STAGE3_LINEAGE_FILE_SHA256 = {
    "run_manifest.json": "40f8f95918196c7eed4edfac149c9e67c0de8a850935a8afeed88624bd25b439",
    "resolved_config.json": "6fc8a8e0719e076284d0b494485680ff607805c028176aebc4e3bcc9ab3e843c",
    "stage2_selection_results.json": STAGE2_SELECTION_RESULT_SHA256,
    "stage2_dev_v2_selection_results.json": STAGE2_SELECTION_RESULT_SHA256,
}
STAGE3_APPENDED_LABELS = (
    "$TRANSFORM_INSERT_HYPHEN@3",
    "$TRANSFORM_INSERT_HYPHEN@5",
    "$TRANSFORM_INSERT_HYPHEN@6",
)
ADDITIONAL_KEEP_CONFIDENCE = 0.2
MIN_ERROR_PROBABILITY = 0.5
DEFAULT_ITERATIONS = 1

if TYPE_CHECKING:
    from app.schemas.schemas import GrammarCorrectionItem


class GECCheckpointError(RuntimeError):
    """The selected checkpoint or one of its required assets is invalid."""


class GECInputTooLong(ValueError):
    """The tokenizer output exceeds the selected encoder's position limit."""


@dataclass(frozen=True, slots=True)
class GECChange:
    """One exact label replay edit, with offsets relative to its pass input."""

    original: str
    correction: str
    start: int
    end: int
    label: str
    confidence: float
    iteration: int


@dataclass(frozen=True, slots=True)
class GECRejectedPrediction:
    """One rejected prediction; token_index addresses pass.input_tokens globally."""

    token_index: int
    source_token: str
    predicted_label: str
    effective_label: str
    reason: str


@dataclass(frozen=True, slots=True)
class GECIteration:
    """Inputs, labels, and exact output for one model pass."""

    iteration: int
    input_text: str
    output_text: str
    input_tokens: tuple[str, ...]
    output_tokens: tuple[str, ...]
    labels: tuple[str, ...]
    changes: tuple[GECChange, ...]
    model_invoked: bool = True
    rejected_predictions: tuple[GECRejectedPrediction, ...] = ()


@dataclass(frozen=True, slots=True)
class GECResult:
    """Five-pass inference result and the provenance of the loaded model."""

    original_text: str
    corrected_text: str
    iterations: int
    iteration_outputs: tuple[str, ...]
    passes: tuple[GECIteration, ...]
    changes: tuple[GECChange, ...]
    metadata: Mapping[str, Any]


def _default_checkpoint_path() -> Path:
    configured = os.environ.get("GECTOR_MODEL_PATH")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[3] / "best.pt"


def _numpy_checkpoint_allowlist() -> list[Any]:
    """Allow the NumPy RNG tuple saved by the canonical training checkpoint."""
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - torch normally depends on numpy
        raise GECCheckpointError("checkpoint loading requires NumPy for safe metadata decoding") from exc

    multiarray = getattr(np, "_core", None) or getattr(np, "core", None)
    reconstruct = getattr(getattr(multiarray, "multiarray", None), "_reconstruct", None)
    if reconstruct is None:
        raise GECCheckpointError("this NumPy version cannot safely decode the checkpoint RNG metadata")
    return [np.ndarray, reconstruct, np.dtype, type(np.dtype("uint32"))]


def _read_checkpoint(path: Path) -> dict[str, Any]:
    """Read the checkpoint with mmap and PyTorch's restricted unpickler."""
    if not path.is_file():
        raise FileNotFoundError(f"GEC checkpoint does not exist: {path}")
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on runtime install
        raise GECCheckpointError("GEC inference requires PyTorch; install backend requirements") from exc
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    if safe_globals is None:
        raise GECCheckpointError(
            "safe checkpoint loading requires PyTorch 2.6 or newer; refusing unrestricted pickle loading"
        )
    try:
        with safe_globals(_numpy_checkpoint_allowlist()):
            payload = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
    except Exception as exc:
        raise GECCheckpointError(f"could not safely load GEC checkpoint {path}: {exc}") from exc
    if (not isinstance(payload, dict) or type(payload.get("format_version")) is not int
            or payload.get("format_version") != 1):
        raise GECCheckpointError("unsupported GEC checkpoint format; expected format_version=1")
    return payload


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_encoder_snapshot(
    snapshot_path: str | Path,
    asset_manifest_path: str | Path,
) -> dict[str, Any]:
    """Verify the clean local encoder/tokenizer snapshot against pinned asset bytes."""
    snapshot = Path(snapshot_path).expanduser().resolve()
    manifest_path = Path(asset_manifest_path).expanduser().resolve()
    if (not snapshot.is_dir()
            or snapshot.name != MODEL_REVISION
            or snapshot.parent.name != "snapshots"
            or snapshot.parent.parent.name != "models--jcblaise--roberta-tagalog-large"):
        raise GECCheckpointError("encoder snapshot path does not identify the pinned Hugging Face commit")
    try:
        children = list(snapshot.iterdir())
    except OSError as exc:
        raise GECCheckpointError(f"could not inspect encoder snapshot directory: {exc}") from exc
    if {path.name for path in children} != ENCODER_ASSET_FILES:
        raise GECCheckpointError("encoder snapshot must contain exactly the six pinned config/tokenizer assets")
    if any(path.is_symlink() or not path.is_file() for path in children):
        raise GECCheckpointError("encoder snapshot contains a non-regular or unverified optional asset")

    if not manifest_path.is_file():
        raise GECCheckpointError("pinned encoder asset SHA-256 manifest is missing")
    try:
        manifest_raw = manifest_path.read_bytes()
    except OSError as exc:
        raise GECCheckpointError(f"could not read pinned encoder asset manifest: {exc}") from exc
    manifest_sha256 = hashlib.sha256(manifest_raw).hexdigest()
    if manifest_sha256 != ENCODER_ASSET_MANIFEST_SHA256:
        raise GECCheckpointError("pinned encoder asset manifest SHA-256 mismatch")
    try:
        manifest = json.loads(manifest_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GECCheckpointError("pinned encoder asset manifest is not valid UTF-8 JSON") from exc
    if (not isinstance(manifest, Mapping)
            or set(manifest) != {"model_id", "revision", "assets_sha256"}
            or manifest.get("model_id") != MODEL_ID
            or manifest.get("revision") != MODEL_REVISION
            or manifest.get("assets_sha256") != ENCODER_ASSET_SHA256):
        raise GECCheckpointError("pinned encoder asset manifest contents do not match the selected revision")

    actual_assets = {name: _sha256_file(snapshot / name) for name in sorted(ENCODER_ASSET_FILES)}
    if actual_assets != ENCODER_ASSET_SHA256:
        mismatched = sorted(
            name for name in ENCODER_ASSET_FILES
            if actual_assets.get(name) != ENCODER_ASSET_SHA256.get(name)
        )
        raise GECCheckpointError("pinned encoder/tokenizer asset SHA-256 mismatch: " + ", ".join(mismatched))
    return {
        "encoder_assets_verified": True,
        "encoder_snapshot_revision": MODEL_REVISION,
        "encoder_asset_manifest_sha256": manifest_sha256,
        "encoder_asset_hashes": actual_assets,
    }


def _validate_encoder_config_revision(config: Any, *, verified_revision: str) -> str | None:
    """Accept absent local `_commit_hash` only after deterministic asset verification."""
    if verified_revision != MODEL_REVISION:
        raise GECCheckpointError("encoder config is not backed by the pinned snapshot revision")
    commit_hash = getattr(config, "_commit_hash", None)
    if commit_hash not in (None, MODEL_REVISION):
        raise GECCheckpointError("loaded encoder config reports a conflicting model revision")
    return commit_hash


def _read_pinned_lineage_json(directory: Path, filename: str) -> tuple[dict[str, Any], bytes]:
    """Read one downloaded provenance file only when it matches its pinned bytes."""
    path = directory / filename
    if not path.is_file():
        raise GECCheckpointError(f"authoritative Stage 3 lineage evidence is missing: {filename}")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise GECCheckpointError(f"could not read Stage 3 lineage evidence {filename}: {exc}") from exc
    expected_sha256 = STAGE3_LINEAGE_FILE_SHA256.get(filename)
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    if not isinstance(expected_sha256, str) or actual_sha256 != expected_sha256:
        raise GECCheckpointError(f"Stage 3 lineage evidence SHA-256 mismatch: {filename}")
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GECCheckpointError(f"Stage 3 lineage evidence is not valid UTF-8 JSON: {filename}") from exc
    if not isinstance(document, dict):
        raise GECCheckpointError(f"Stage 3 lineage evidence must be a JSON object: {filename}")
    return document, raw


def _validate_stage3_lineage(
    payload: Mapping[str, Any],
    *,
    checkpoint_sha256: str,
    lineage_dir: Path,
    expected_vocab_sha256: str,
    source_manifest_sha256: str,
) -> dict[str, Any]:
    """Prove the selected Stage 3 artifact descends from the selected Stage 2 checkpoint.

    The portable Stage 3 writer stores parent identity in
    ``config.stage3_parent_provenance`` and ``metadata.stage3_parent``. It does
    not duplicate the parent hash in ``config.expected_hashes`` or top-level
    ``hashes``. The copied and original selector receipts, resolved config, and
    selected Stage 3 run manifest are pinned independently and cross-checked.
    """
    if checkpoint_sha256 != STAGE3_CHECKPOINT_SHA256:
        raise GECCheckpointError("Stage 3 checkpoint SHA-256 differs from the selected epoch_002 artifact")
    if not isinstance(lineage_dir, Path) or not lineage_dir.is_dir():
        raise GECCheckpointError("authoritative Stage 3 lineage directory is missing")

    run_manifest, _run_manifest_bytes = _read_pinned_lineage_json(lineage_dir, "run_manifest.json")
    resolved_config, _resolved_config_bytes = _read_pinned_lineage_json(lineage_dir, "resolved_config.json")
    copied_selection, copied_selection_bytes = _read_pinned_lineage_json(
        lineage_dir, "stage2_selection_results.json"
    )
    original_selection, original_selection_bytes = _read_pinned_lineage_json(
        lineage_dir, "stage2_dev_v2_selection_results.json"
    )

    config = payload["config"]
    metadata = payload["metadata"]
    hashes = payload["hashes"]
    training_state = payload["training_state"]
    parent_config = config.get("stage3_parent_provenance")
    parent_metadata = metadata.get("stage3_parent")
    if not isinstance(parent_config, Mapping) or not isinstance(parent_metadata, Mapping):
        raise GECCheckpointError("Stage 3 checkpoint lacks its serialized parent lineage")
    if dict(parent_config) != dict(parent_metadata):
        raise GECCheckpointError("Stage 3 config and metadata parent lineage disagree")
    parent = dict(parent_config)

    if (metadata.get("run_id") != STAGE3_RUN_ID
            or config.get("run_id") != STAGE3_RUN_ID
            or run_manifest.get("run_id") != STAGE3_RUN_ID
            or run_manifest.get("stage") != "stage3"
            or run_manifest.get("status") != "completed"
            or type(run_manifest.get("best_epoch")) is not int
            or run_manifest.get("best_epoch") != STAGE3_EPOCH
            or type(training_state.get("epoch")) is not int
            or training_state.get("epoch") != STAGE3_EPOCH
            or type(training_state.get("best_epoch")) is not int
            or training_state.get("best_epoch") != STAGE3_EPOCH
            or metadata.get("selected_best") is not False
            or (run_manifest.get("epoch_checkpoint_sha256") or {}).get(str(STAGE3_EPOCH)) != checkpoint_sha256):
        raise GECCheckpointError("Stage 3 run manifest does not select the pinned epoch_002 checkpoint")

    expected_hashes = config.get("expected_hashes")
    if not isinstance(expected_hashes, Mapping):
        raise GECCheckpointError("Stage 3 config expected hashes are missing")
    if (dict(run_manifest.get("config") or {}) != dict(config)
            or dict(run_manifest.get("hashes") or {}) != dict(hashes)
            or dict(expected_hashes) != dict(hashes)):
        raise GECCheckpointError("Stage 3 run manifest does not match the checkpoint config and hashes")
    for key, expected in (("label_vocab", expected_vocab_sha256),
                          ("phase10_manifest", source_manifest_sha256),
                          ("resolved_config", STAGE3_RESOLVED_CONFIG_SHA256)):
        if expected_hashes.get(key) != expected:
            raise GECCheckpointError(f"Stage 3 config hash does not match its pinned {key} identity")
    if (expected_hashes.get("stage3_train") != resolved_config.get("stage3_train_sha256")
            or expected_hashes.get("stage3_dev") != resolved_config.get("stage3_dev_sha256")):
        raise GECCheckpointError("Stage 3 config hashes differ from the resolved training config")
    reproducibility = config.get("reproducibility_metadata")
    if (not isinstance(reproducibility, Mapping)
            or reproducibility.get("manifest_kind") != "stage3_train_v2_handoff"
            or reproducibility.get("stage2_parent_checkpoint_sha256") != STAGE2_PARENT_CHECKPOINT_SHA256
            or reproducibility.get("stage2_parent_source_manifest_sha256") != STAGE2_PARENT_SOURCE_MANIFEST_SHA256
            or reproducibility.get("stage2_selection_result_sha256") != STAGE2_SELECTION_RESULT_SHA256
            or reproducibility.get("resolved_config_sha256") != STAGE3_RESOLVED_CONFIG_SHA256
            or reproducibility.get("stage3_train_sha256") != expected_hashes.get("stage3_train")
            or reproducibility.get("stage3_dev_sha256") != expected_hashes.get("stage3_dev")
            or reproducibility.get("test_used") is not False):
        raise GECCheckpointError("Stage 3 reproducibility metadata does not bind the selected parent lineage")

    if (resolved_config.get("stage") != "stage3"
            or resolved_config.get("model_id") != MODEL_ID
            or resolved_config.get("model_revision") != MODEL_REVISION
            or resolved_config.get("sha256") != STAGE3_RESOLVED_CONFIG_SHA256
            or resolved_config.get("handoff_manifest_sha256") != source_manifest_sha256):
        raise GECCheckpointError("resolved Stage 3 config does not match the pinned model and run")

    if copied_selection_bytes != original_selection_bytes:
        raise GECCheckpointError("Stage 3 copied Stage 2 selection receipt differs from the original receipt")
    selection_sha256 = hashlib.sha256(copied_selection_bytes).hexdigest()
    selected_parent_epoch = parent.get("selected_epoch")
    selected_parent_sha256 = parent.get("checkpoint_sha256")
    selected_parent_run_id = parent.get("run_id")
    epoch_record = (copied_selection.get("epochs") or {}).get(str(selected_parent_epoch))
    if not isinstance(epoch_record, Mapping):
        raise GECCheckpointError("Stage 2 selection receipt lacks its selected epoch record")
    selected_checkpoint = str(copied_selection.get("selected_checkpoint") or "").replace("\\", "/")
    epoch_checkpoint = str(epoch_record.get("checkpoint_path") or "").replace("\\", "/")
    if (copied_selection.get("status") != "STAGE2_DEV_V2_SELECTION_COMPLETE"
            or copied_selection.get("run_id") != STAGE2_PARENT_RUN_ID
            or selected_parent_run_id != STAGE2_PARENT_RUN_ID
            or type(selected_parent_epoch) is not int
            or selected_parent_epoch != 1
            or type(copied_selection.get("selected_epoch")) is not int
            or copied_selection.get("selected_epoch") != selected_parent_epoch
            or copied_selection.get("selected_checkpoint_sha256") != STAGE2_PARENT_CHECKPOINT_SHA256
            or selected_parent_sha256 != STAGE2_PARENT_CHECKPOINT_SHA256
            or Path(selected_checkpoint).name != "epoch_001.pt"
            or copied_selection.get("label_vocab_size") != STAGE3_LABEL_VOCAB_SIZE
            or copied_selection.get("label_vocab_sha256") != expected_vocab_sha256
            or copied_selection.get("dev_v2_sha256") != STAGE2_SELECTION_DEV_V2_SHA256
            or type(epoch_record.get("epoch")) is not int
            or epoch_record.get("epoch") != selected_parent_epoch
            or epoch_record.get("checkpoint_sha256") != selected_parent_sha256
            or Path(epoch_checkpoint).name != "epoch_001.pt"
            or parent.get("selection_result_sha256") != selection_sha256
            or parent.get("selection_result_sha256") != STAGE2_SELECTION_RESULT_SHA256
            or parent.get("selection_dev_v2_sha256") != STAGE2_SELECTION_DEV_V2_SHA256
            or parent.get("source_manifest_sha256") != STAGE2_PARENT_SOURCE_MANIFEST_SHA256
            or parent.get("label_vocab_sha256") != expected_vocab_sha256
            or parent.get("model_id") != MODEL_ID
            or parent.get("model_revision") != MODEL_REVISION
            or parent.get("model_state_loaded_strictly") is not True):
        raise GECCheckpointError("Stage 3 parent lineage does not match the definitive Stage 2 selection")

    resolved_parent = resolved_config.get("stage2_parent")
    if not isinstance(resolved_parent, Mapping):
        raise GECCheckpointError("resolved Stage 3 config lacks Stage 2 parent identity")
    for key in ("run_id", "selected_epoch", "checkpoint_sha256", "selection_result_sha256",
                "source_manifest_sha256", "label_vocab_sha256"):
        if resolved_parent.get(key) != parent.get(key):
            raise GECCheckpointError("resolved Stage 3 config and checkpoint parent identity disagree")

    manifest_parent = run_manifest.get("stage3_parent")
    if not isinstance(manifest_parent, Mapping) or dict(manifest_parent) != parent:
        raise GECCheckpointError("Stage 3 run manifest and checkpoint parent identity disagree")

    return {
        "parent_lineage_verified": True,
        "stage3_manifest_sha256": STAGE3_LINEAGE_FILE_SHA256["run_manifest.json"],
        "stage2_selection_result_sha256": selection_sha256,
        "stage2_parent": {
            key: parent[key]
            for key in ("run_id", "selected_epoch", "checkpoint_sha256", "selection_result_sha256",
                        "source_manifest_sha256", "label_vocab_sha256", "model_id",
                        "model_revision", "model_state_loaded_strictly")
        },
    }


def _vocabulary_sha256(label_vocab: Mapping[str, int]) -> str:
    labels = [label for label, _index in sorted(label_vocab.items(), key=lambda item: item[1])]
    canonical = json.dumps(
        {"schema_version": 1, "labels": labels},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_checkpoint(
    payload: Mapping[str, Any],
    *,
    checkpoint_sha256: str,
    lineage_dir: str | Path,
) -> tuple[dict[str, int], dict[str, Any]]:
    if not isinstance(payload, Mapping):
        raise GECCheckpointError("checkpoint payload is malformed")
    if type(payload.get("format_version")) is not int or payload.get("format_version") != 1:
        raise GECCheckpointError("unsupported GEC checkpoint format; expected format_version=1")
    config = payload.get("config")
    metadata = payload.get("metadata")
    hashes = payload.get("hashes")
    vocab = payload.get("label_vocab")
    state = payload.get("model_state")
    if not all(isinstance(value, Mapping) for value in (config, metadata, hashes, vocab, state)):
        raise GECCheckpointError("checkpoint is missing config, metadata, hashes, vocabulary, or model_state")
    if any(
        not isinstance(name, str)
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(char not in "0123456789abcdef" for char in digest)
        for name, digest in hashes.items()
    ):
        raise GECCheckpointError("checkpoint contains a malformed SHA-256 hash entry")

    if (config.get("model_id") != MODEL_ID
            or metadata.get("model_id") != MODEL_ID
            or config.get("model_revision") != MODEL_REVISION
            or metadata.get("model_revision") != MODEL_REVISION):
        raise GECCheckpointError("checkpoint model ID or revision differs from the pinned Stage 3 model")
    stage = config.get("stage")
    if (stage != "stage3" or metadata.get("stage") != stage):
        raise GECCheckpointError("checkpoint must be the definitive Stage 3 run")
    configured_run_id = config.get("run_id")
    if (metadata.get("run_id") != STAGE3_RUN_ID
            or (configured_run_id is not None and configured_run_id != STAGE3_RUN_ID)):
        raise GECCheckpointError("checkpoint run ID differs from the selected Stage 3 run")
    training_state = payload.get("training_state")
    if (not isinstance(training_state, Mapping)
            or type(training_state.get("epoch")) is not int
            or training_state.get("epoch") != STAGE3_EPOCH
            or type(training_state.get("best_epoch")) is not int
            or training_state.get("best_epoch") != STAGE3_EPOCH
            or metadata.get("selected_best") is not False):
        raise GECCheckpointError(
            "canonical epoch_002 checkpoint must be epoch 2, best epoch 2, and retain writer selected_best=false"
        )
    configured_run_id = config.get("run_id")
    if configured_run_id is not None and configured_run_id != metadata.get("run_id"):
        raise GECCheckpointError("checkpoint run identity differs between its config and metadata")
    if config.get("keep_label_id") != 0:
        raise GECCheckpointError("checkpoint KEEP label id differs from the inference contract")
    configured_scope = config.get("vocabulary_support_scope")
    allowed_scopes = {"train_only", "train_stage2_and_stage3_union"}
    if not isinstance(configured_scope, str) or configured_scope not in allowed_scopes:
        raise GECCheckpointError("checkpoint declares an unknown label vocabulary support scope")
    metadata_scope = metadata.get("vocabulary_support_scope")
    if metadata_scope is not None and metadata_scope != configured_scope:
        raise GECCheckpointError("checkpoint vocabulary support scope differs between config and metadata")
    if configured_scope != "train_stage2_and_stage3_union" or metadata_scope != configured_scope:
        raise GECCheckpointError("Stage 3 checkpoint must declare the stage2/stage3 union vocabulary scope")

    label_vocab = dict(vocab)
    if (not label_vocab or any(not isinstance(label, str) or type(index) is not int
                               for label, index in label_vocab.items())):
        raise GECCheckpointError("checkpoint label vocabulary is malformed")
    try:
        for label in label_vocab:
            validate_label_form(label)
    except (TypeError, ValueError) as exc:
        raise GECCheckpointError(f"checkpoint label vocabulary contains an invalid edit class: {exc}") from exc
    indexes = sorted(label_vocab.values())
    if indexes != list(range(len(label_vocab))) or label_vocab.get(KEEP) != 0:
        raise GECCheckpointError("checkpoint label ids must be contiguous with $KEEP at id zero")
    if len(label_vocab) != STAGE3_LABEL_VOCAB_SIZE:
        raise GECCheckpointError(
            f"Stage 3 checkpoint must contain {STAGE3_LABEL_VOCAB_SIZE} labels; found {len(label_vocab)}"
        )
    labels_by_id = [label for label, _index in sorted(label_vocab.items(), key=lambda item: item[1])]
    if tuple(labels_by_id[-len(STAGE3_APPENDED_LABELS):]) != STAGE3_APPENDED_LABELS:
        raise GECCheckpointError("Stage 3 checkpoint appended hyphen labels are missing or reordered")
    actual_vocab_hash = _vocabulary_sha256(label_vocab)
    expected_vocab_hash = hashes.get("label_vocab")
    if (not isinstance(expected_vocab_hash, str)
            or actual_vocab_hash != expected_vocab_hash
            or metadata.get("label_vocab_hash") != expected_vocab_hash
            or expected_vocab_hash != STAGE3_LABEL_VOCAB_SHA256):
        raise GECCheckpointError("checkpoint label vocabulary hash is missing or inconsistent")
    source_manifest_hash = hashes.get("phase10_manifest")
    if (not isinstance(source_manifest_hash, str)
            or len(source_manifest_hash) != 64
            or any(char not in "0123456789abcdef" for char in source_manifest_hash)
            or metadata.get("source_manifest_hash") != source_manifest_hash):
        raise GECCheckpointError("checkpoint source manifest hash is missing or inconsistent")
    config_hashes = config.get("expected_hashes")
    if config_hashes is not None and not isinstance(config_hashes, Mapping):
        raise GECCheckpointError("checkpoint config hashes are malformed")
    config_hashes = config_hashes or {}
    if (config_hashes.get("label_vocab") not in (None, expected_vocab_hash)
            or config_hashes.get("phase10_manifest") not in (None, source_manifest_hash)):
        raise GECCheckpointError("checkpoint config hashes differ from its selected vocabulary or source")

    if not isinstance(state, Mapping):
        raise GECCheckpointError("checkpoint model_state is malformed")
    expected_shapes = {
        "correction_head.weight": (len(label_vocab), 1024),
        "correction_head.bias": (len(label_vocab),),
        "detection_head.weight": (2, 1024),
        "detection_head.bias": (2,),
    }
    for name, expected_shape in expected_shapes.items():
        value = state.get(name)
        shape = getattr(value, "shape", None)
        try:
            actual_shape = tuple(int(dimension) for dimension in shape)
        except (TypeError, ValueError):
            actual_shape = None
        if actual_shape != expected_shape:
            raise GECCheckpointError("checkpoint model heads do not match its label vocabulary and encoder")

    if stage == "stage3":
        lineage_summary = _validate_stage3_lineage(
            payload,
            checkpoint_sha256=checkpoint_sha256,
            lineage_dir=Path(lineage_dir).expanduser().resolve(),
            expected_vocab_sha256=expected_vocab_hash,
            source_manifest_sha256=source_manifest_hash,
        )
        for declared_parent_hash in (
            config_hashes.get("stage2_parent_checkpoint"),
            hashes.get("stage2_parent_checkpoint"),
        ):
            if (declared_parent_hash is not None
                    and declared_parent_hash != STAGE2_PARENT_CHECKPOINT_SHA256):
                raise GECCheckpointError("Stage 3 parent hash conflicts with the authoritative selection receipt")
    elif metadata.get("stage3_parent") is not None or hashes.get("stage2_parent_checkpoint") is not None:
        raise GECCheckpointError("Stage 2 checkpoint unexpectedly declares Stage 3 parent provenance")
    else:
        lineage_summary = {}

    reproducibility = config.get("reproducibility_metadata")
    if reproducibility is None:
        reproducibility = {}
    elif not isinstance(reproducibility, Mapping):
        raise GECCheckpointError("checkpoint reproducibility metadata is malformed")
    dataset_status = reproducibility.get("dataset_status", "UNKNOWN")
    research_status = reproducibility.get("research_performance_status", "UNKNOWN")
    is_provisional = dataset_status == "PROVISIONAL" or research_status == "NOT_THESIS_PERFORMANCE"
    readiness = (
        "PROVISIONAL / NON_PRODUCTION / NOT_THESIS_PERFORMANCE"
        if is_provisional else "UNASSESSED"
    )
    safe_metadata = {
        "checkpoint_path": None,
        "checkpoint_format_version": payload.get("format_version"),
        "stage": metadata.get("stage"),
        "selected_best": metadata.get("selected_best"),
        "run_id": metadata.get("run_id"),
        "selected_epoch": training_state.get("best_epoch"),
        "model_id": metadata.get("model_id"),
        "model_revision": metadata.get("model_revision"),
        "label_vocab_size": len(label_vocab),
        "label_vocab_sha256": expected_vocab_hash,
        "vocabulary_support_scope": configured_scope,
        "source_manifest_hash": metadata.get("source_manifest_hash"),
        "provisional_preparation_manifest_sha256": hashes.get("provisional_preparation_manifest"),
        "dataset_status": dataset_status,
        "research_performance_status": research_status,
        "readiness_status": readiness,
        "transformers_version": TRANSFORMERS_VERSION,
    }
    safe_metadata.update(lineage_summary)
    return label_vocab, safe_metadata


def _snapshot_revision_from_tokenizer(tokenizer: Any) -> str:
    """Require tokenizer file provenance from the exact Hugging Face snapshot."""
    init_kwargs = getattr(tokenizer, "init_kwargs", None) or {}
    revisions: set[str] = set()
    for key, value in init_kwargs.items():
        if not (key.endswith("_file") or key == "tokenizer_file") or value in (None, ""):
            continue
        if not isinstance(value, (str, os.PathLike)):
            raise GECCheckpointError("pinned tokenizer declares a malformed asset path")
        parts = Path(value).parts
        if "snapshots" not in parts:
            raise GECCheckpointError("pinned tokenizer asset has no verifiable Hugging Face snapshot")
        if parts.count("snapshots") != 1:
            raise GECCheckpointError("pinned tokenizer asset has an ambiguous snapshot path")
        index = parts.index("snapshots")
        if index + 2 >= len(parts) or len(parts[index + 1]) != 40:
            raise GECCheckpointError("pinned tokenizer asset has a malformed snapshot revision")
        if parts[index - 1] != "models--jcblaise--roberta-tagalog-large":
            raise GECCheckpointError("pinned tokenizer asset belongs to a different model repository")
        revisions.add(parts[index + 1].lower())
    if revisions != {MODEL_REVISION}:
        raise GECCheckpointError(
            f"tokenizer assets do not prove the pinned model revision {MODEL_REVISION}"
        )
    return next(iter(revisions))


def _select_device(device: str | None) -> Any:
    """Resolve auto mode or validate an explicitly requested CPU/CUDA device."""
    import torch

    if device is None or (isinstance(device, str) and device.strip().lower() == "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        selected_device = torch.device(device)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise GECCheckpointError(f"invalid GEC inference device {device!r}") from exc
    if selected_device.type not in {"cpu", "cuda"}:
        raise GECCheckpointError(
            f"unsupported GEC inference device {device!r}; choose 'cpu', 'cuda', or 'auto'"
        )
    if selected_device.type == "cuda":
        if not torch.cuda.is_available():
            raise GECCheckpointError("CUDA was requested for GEC inference but is unavailable")
        if selected_device.index is not None and selected_device.index >= torch.cuda.device_count():
            raise GECCheckpointError(
                f"CUDA device index {selected_device.index} was requested, but only "
                f"{torch.cuda.device_count()} CUDA device(s) are available"
            )
    return selected_device


def _load_runtime(
    checkpoint_path: Path,
    *,
    device: str | None,
    lineage_dir: Path,
    encoder_snapshot_path: Path,
    encoder_asset_manifest_path: Path,
) -> tuple[Any, Any, dict[str, int], dict[str, Any], Any]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"GEC checkpoint does not exist: {checkpoint_path}")
    import torch
    import transformers
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise GECCheckpointError(
            f"checkpoint was trained with transformers=={TRANSFORMERS_VERSION}; "
            f"found {transformers.__version__}"
        )
    if checkpoint_path.name != "epoch_002.pt":
        raise GECCheckpointError("canonical Stage 3 checkpoint must be named epoch_002.pt")
    checkpoint_sha256 = _sha256_file(checkpoint_path)
    if checkpoint_sha256 != STAGE3_CHECKPOINT_SHA256:
        raise GECCheckpointError("Stage 3 checkpoint SHA-256 differs from the selected epoch_002 artifact")
    payload = _read_checkpoint(checkpoint_path)
    label_vocab, metadata = _validate_checkpoint(
        payload,
        checkpoint_sha256=checkpoint_sha256,
        lineage_dir=lineage_dir,
    )
    metadata["checkpoint_path"] = str(checkpoint_path)
    metadata["checkpoint_sha256"] = checkpoint_sha256
    encoder_provenance = _verify_encoder_snapshot(
        encoder_snapshot_path,
        encoder_asset_manifest_path,
    )
    validated_snapshot_path = Path(encoder_snapshot_path).expanduser().resolve()

    config = AutoConfig.from_pretrained(
        str(validated_snapshot_path),
        local_files_only=True,
    )
    encoder_config_commit_hash = _validate_encoder_config_revision(
        config,
        verified_revision=encoder_provenance["encoder_snapshot_revision"],
    )
    if (getattr(config, "hidden_size", None) != 1024
            or getattr(config, "num_hidden_layers", None) != 24
            or getattr(config, "vocab_size", None) != 30000
            or getattr(config, "max_position_embeddings", None) != 514):
        raise GECCheckpointError("loaded encoder config does not match checkpoint tensor dimensions")

    tokenizer = AutoTokenizer.from_pretrained(
        str(validated_snapshot_path),
        local_files_only=True,
        use_fast=True,
        add_prefix_space=True,
    )
    if not getattr(tokenizer, "is_fast", False) or getattr(tokenizer, "add_prefix_space", None) is not True:
        raise GECCheckpointError("checkpoint inference requires the pinned fast prefix-space tokenizer")
    _snapshot_revision_from_tokenizer(tokenizer)
    metadata.update(encoder_provenance)
    metadata["encoder_config_commit_hash"] = encoder_config_commit_hash

    selected_device = _select_device(device)

    from app.services.gec_checkpoint.model import GECToRTagalogLarge

    # Build the exact architecture with Transformers' normal positional
    # buffers, then assign the memory-mapped checkpoint weights. Strict load
    # prevents these temporary initial values from ever reaching inference.
    encoder = AutoModel.from_config(config)
    model = GECToRTagalogLarge(
        encoder,
        len(label_vocab),
        dropout=float(payload["config"].get("dropout", 0.1)),
        detection_loss_weight=float(payload["config"].get("detection_loss_weight", 1.0)),
        gradient_checkpointing=False,
        keep_label_id=label_vocab[KEEP],
    )
    try:
        model.load_state_dict(payload["model_state"], strict=True, assign=True)
    except Exception as exc:
        raise GECCheckpointError(f"checkpoint weights do not match the reconstructed model: {exc}") from exc
    del payload
    model.to(selected_device)
    model.eval()
    metadata["device"] = str(selected_device)
    return model, tokenizer, label_vocab, metadata, config


def _change_records(
    text: str,
    labels: tuple[str, ...],
    error_probabilities: tuple[float, ...],
    *,
    iteration: int,
) -> tuple[GECChange, ...]:
    _tokenized, patches = _raw_text_patches(text, labels)
    changes: list[GECChange] = []
    for start, end, replacement, start_token, end_token, label in patches:
        confidence = max(error_probabilities[start_token:end_token], default=0.0)
        changes.append(GECChange(
            original=text[start:end],
            correction=replacement,
            start=start,
            end=end,
            label=label,
            confidence=confidence,
            iteration=iteration,
        ))
    return tuple(changes)


def _merge_width(label: str) -> int | None:
    """Read a concrete merge width without changing strict transform behavior."""
    if not (label.startswith("$MERGE_HYPHEN@") or label.startswith("$MERGE_SPACE@")):
        return None
    if label.count("@") != 1:
        return None
    value = label.rsplit("@", 1)[1]
    if re.fullmatch(r"-?(?:0|[1-9][0-9]*)", value) is None:
        return None
    return int(value)


def _prediction_operation_groups(
    source_tokens: tuple[str, ...], labels: tuple[str, ...]
) -> tuple[tuple[int, ...], ...]:
    """Group model slots that strict replay consumes as one logical operation."""
    count = len(source_tokens)
    structurally_valid_merges: dict[int, tuple[int, ...]] = {}
    for index, label in enumerate(labels):
        width = _merge_width(label)
        if width is None or width < 2 or index + width > count:
            continue
        consumed = tuple(range(index + 1, index + width))
        if all(labels[slot] == "$DELETE" for slot in consumed):
            structurally_valid_merges[index] = consumed
    reserved_deletions = {
        slot for consumed in structurally_valid_merges.values() for slot in consumed
    }

    groups: list[tuple[int, ...]] = []
    assigned: set[int] = set()
    for index, label in enumerate(labels):
        if label == KEEP or index in assigned:
            continue

        width = _merge_width(label)
        if width is not None and not (label.startswith("$MERGE_HYPHEN@") and width == 0):
            if index in structurally_valid_merges:
                deletions = structurally_valid_merges[index]
            else:
                # A malformed/out-of-range merge still owns its available
                # predicted DELETE neighbors. Other labels in its intended span
                # remain intact, as do DELETEs owned by a valid nested merge.
                stop = min(count, index + max(width, 1)) if width > 0 else index + 1
                deletions = tuple(
                    slot for slot in range(index + 1, stop)
                    if labels[slot] == "$DELETE" and slot not in reserved_deletions
                )
            group = (index, *deletions)
        elif label.startswith("$MERGE_HYPHEN@") and width == 0:
            group = (index,)
        elif (
            (label.startswith("$ADD_PUNC_") and "@gap:" in label)
            or (index == 0 and label.startswith("$REPLACE_") and "@gaps:" in label)
        ):
            end = index + 1
            while end < count and labels[end] == "$DELETE":
                end += 1
            group = tuple(range(index, end))
        else:
            group = (index,)

        group = tuple(slot for slot in group if labels[slot] != KEEP and slot not in assigned)
        if group:
            groups.append(group)
            assigned.update(group)

    return tuple(groups)


def _labels_for_operations(
    raw_labels: tuple[str, ...], groups: tuple[tuple[int, ...], ...]
) -> tuple[str, ...]:
    labels = [KEEP] * len(raw_labels)
    for group in groups:
        for index in group:
            labels[index] = raw_labels[index]
    return tuple(labels)


def _failing_operation_subset(
    text: str,
    raw_labels: tuple[str, ...],
    groups: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    """Find a deterministic minimal set behind a raw-patch interaction failure."""
    current = list(groups)

    def failure(operations: list[tuple[int, ...]]) -> UnsupportedEditLabel | None:
        try:
            apply_labels_to_text(text, _labels_for_operations(raw_labels, tuple(operations)))
        except UnsupportedEditLabel as exc:
            return exc
        return None

    partitions = 2
    while len(current) > 1:
        chunk_count = min(partitions, len(current))
        chunks = [current[i::chunk_count] for i in range(chunk_count)]
        reduced = False
        for chunk in chunks:
            if failure(chunk) is not None:
                current = chunk
                partitions = max(chunk_count - 1, 2)
                reduced = True
                break
        if reduced:
            continue
        for omitted in range(chunk_count):
            complement = [
                operation
                for chunk_index, chunk in enumerate(chunks)
                if chunk_index != omitted
                for operation in chunk
            ]
            if complement and failure(complement) is not None:
                current = complement
                partitions = max(chunk_count - 1, 2)
                reduced = True
                break
        if not reduced:
            if chunk_count == len(current):
                break
            partitions = min(len(current), chunk_count * 2)
    return tuple(current)


def _sanitize_predicted_labels(
    text: str, predicted_labels: tuple[str, ...]
) -> tuple[tuple[str, ...], str, tuple[GECRejectedPrediction, ...]]:
    """Replay predictions strictly, retrying only after rejecting invalid ops."""
    try:
        output = apply_labels_to_text(text, predicted_labels)
        return predicted_labels, output, ()
    except UnsupportedEditLabel:
        pass

    tokens = tokenize_with_offsets(text).tokens
    if len(tokens) != len(predicted_labels):
        # Length mismatches are contract/programming errors, not edit recovery.
        raise ValueError(
            f"expected one label per source token, got {len(tokens)} tokens and "
            f"{len(predicted_labels)} labels"
        )

    groups = _prediction_operation_groups(tokens, predicted_labels)
    effective = list(predicted_labels)
    rejected_reasons: dict[int, str] = {}

    for group in groups:
        isolated = _labels_for_operations(predicted_labels, (group,))
        try:
            apply_labels_to_text(text, isolated)
        except UnsupportedEditLabel as exc:
            for index in group:
                effective[index] = KEEP
                rejected_reasons[index] = str(exc)

    remaining_groups = tuple(
        tuple(index for index in group if effective[index] != KEEP)
        for group in groups
    )
    remaining_groups = tuple(group for group in remaining_groups if group)

    while True:
        current = tuple(effective)
        try:
            output = apply_labels_to_text(text, current)
            break
        except UnsupportedEditLabel as exc:
            if not remaining_groups:
                raise
            failing = _failing_operation_subset(text, predicted_labels, remaining_groups)
            if not failing:
                raise exc
            # When several individually executable operations conflict, retain
            # the earlier source operations and reject one deterministic group.
            # Retrying can reveal a second independent conflict without losing
            # every edit in the first minimal failing set.
            rejected_groups = (max(failing, key=lambda group: group[0]),)
            failing_indexes = {index for group in rejected_groups for index in group}
            for index in failing_indexes:
                effective[index] = KEEP
                rejected_reasons[index] = str(exc)
            remaining_groups = tuple(
                group for group in remaining_groups
                if group not in rejected_groups
            )

    rejected = tuple(
        GECRejectedPrediction(
            token_index=index,
            source_token=tokens[index],
            predicted_label=predicted_labels[index],
            effective_label=KEEP,
            reason=rejected_reasons[index],
        )
        for index in sorted(rejected_reasons)
    )
    return tuple(effective), output, rejected


class GECService:
    """Load the selected checkpoint once and run its exact label decoder."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        lineage_dir: str | Path | None = None,
        encoder_snapshot_path: str | Path | None = None,
        encoder_asset_manifest_path: str | Path | None = None,
        device: str | None = None,
        model: Any | None = None,
        tokenizer: Any | None = None,
        label_vocab: Mapping[str, int] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve() if checkpoint_path else _default_checkpoint_path()
        self.lineage_dir = (
            Path(lineage_dir).expanduser().resolve() if lineage_dir is not None
            else self.checkpoint_path.parent
        )
        self.encoder_snapshot_path = (
            Path(encoder_snapshot_path).expanduser().resolve()
            if encoder_snapshot_path is not None else None
        )
        self.encoder_asset_manifest_path = (
            Path(encoder_asset_manifest_path).expanduser().resolve()
            if encoder_asset_manifest_path is not None else None
        )
        self.iterations = int(os.environ.get("GECTOR_ITERATIONS", DEFAULT_ITERATIONS))
        if self.iterations < 1:
            raise ValueError("GECTOR_ITERATIONS must be at least one")

        injected = (model is not None, tokenizer is not None, label_vocab is not None)
        if any(injected) and not all(injected):
            raise ValueError("model, tokenizer, and label_vocab must be injected together")
        if all(injected):
            self.device = _select_device(device)
            self.model = model.to(self.device)
            self.tokenizer = tokenizer
            self.label_vocab = dict(label_vocab or {})
            if self.label_vocab.get(KEEP) != 0:
                raise ValueError("injected label vocabulary must include $KEEP at id zero")
            self.metadata = dict(metadata or {"readiness_status": "TEST_FIXTURE"})
            max_subword_tokens = None
        else:
            if self.encoder_snapshot_path is None or self.encoder_asset_manifest_path is None:
                raise GECCheckpointError(
                    "a verified local encoder snapshot and pinned asset manifest are required"
                )
            (self.model, self.tokenizer, self.label_vocab,
             self.metadata, encoder_config) = _load_runtime(
                self.checkpoint_path,
                device=device,
                lineage_dir=self.lineage_dir,
                encoder_snapshot_path=self.encoder_snapshot_path,
                encoder_asset_manifest_path=self.encoder_asset_manifest_path,
            )
            import torch

            self.device = next(self.model.parameters()).device
            max_subword_tokens = int(encoder_config.max_position_embeddings)

        from app.services.gec_checkpoint.predictor import TokenLabelPredictor

        inverse_vocab = {index: label for label, index in self.label_vocab.items()}
        self.predictor = TokenLabelPredictor(
            self.model,
            self.tokenizer,
            inverse_vocab,
            keep_label=KEEP,
            keep_label_id=self.label_vocab[KEEP],
            additional_confidence=ADDITIONAL_KEEP_CONFIDENCE,
            min_error_probability=MIN_ERROR_PROBABILITY,
            max_subword_tokens=max_subword_tokens,
        )
        self.model.eval()

    def _correct_sentence_parts(
        self,
        text: str,
        sentence_texts: tuple[str, ...],
        gaps: tuple[str, ...],
        *,
        iteration: int,
    ) -> tuple[GECIteration, tuple[str, ...]]:
        """Correct fixed sentence slots as a batch and map edits to paragraph offsets."""
        if len(gaps) != len(sentence_texts) + 1:
            raise ValueError("sentence layouts require exactly one more gap than sentence")

        sentence_offsets: list[int] = []
        cursor = len(gaps[0])
        for index, sentence in enumerate(sentence_texts):
            sentence_offsets.append(cursor)
            cursor += len(sentence) + len(gaps[index + 1])

        tokenized_sentences = [
            (index, tokenize_with_offsets(sentence))
            for index, sentence in enumerate(sentence_texts)
        ]
        model_inputs = [
            (index, tokenized.tokens)
            for index, tokenized in tokenized_sentences
            if tokenized.tokens
        ]
        input_tokens = tokenize_with_offsets(text).tokens
        flattened_model_tokens = tuple(
            token for _index, tokens in model_inputs for token in tokens
        )
        if flattened_model_tokens != input_tokens:
            raise RuntimeError("sentence segmentation changed the paragraph token sequence")

        if not model_inputs:
            iteration_result = GECIteration(
                iteration,
                text,
                text,
                (),
                (),
                (),
                (),
                model_invoked=False,
            )
            return iteration_result, sentence_texts

        try:
            predictions = self.predictor.predict(
                [tokens for _index, tokens in model_inputs],
                batch_size=32,
            )
        except ValueError as exc:
            if "input exceeds max_subword_tokens" in str(exc):
                raise GECInputTooLong(
                    "Text exceeds the GEC model's token limit. Shorten or split the text and try again."
                ) from exc
            raise
        if len(predictions) != len(model_inputs):
            raise RuntimeError("GEC predictor did not return one result per sentence")

        output_sentences = list(sentence_texts)
        labels: list[str] = []
        changes: list[GECChange] = []
        rejected_predictions: list[GECRejectedPrediction] = []
        for (sentence_index, tokens), prediction in zip(model_inputs, predictions):
            sentence = sentence_texts[sentence_index]
            effective_labels, corrected_sentence, local_rejections = _sanitize_predicted_labels(
                sentence, prediction.labels
            )
            output_sentences[sentence_index] = corrected_sentence
            label_offset = len(labels)
            labels.extend(effective_labels)
            rejected_predictions.extend(
                replace(rejection, token_index=label_offset + rejection.token_index)
                for rejection in local_rejections
            )
            local_changes = _change_records(
                sentence,
                effective_labels,
                prediction.detection_error_probabilities,
                iteration=iteration,
            )
            sentence_offset = sentence_offsets[sentence_index]
            changes.extend(
                replace(
                    change,
                    start=sentence_offset + change.start,
                    end=sentence_offset + change.end,
                )
                for change in local_changes
            )

        output_text = reassemble_sentences(output_sentences, gaps)
        output_tokens = tokenize_with_offsets(output_text).tokens
        iteration_result = GECIteration(
            iteration=iteration,
            input_text=text,
            output_text=output_text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            labels=tuple(labels),
            changes=tuple(changes),
            model_invoked=True,
            rejected_predictions=tuple(rejected_predictions),
        )
        return iteration_result, tuple(output_sentences)

    def _correct_once(self, text: str, *, iteration: int) -> GECIteration:
        layout = segment_sentences(text)
        sentence_texts = tuple(sentence.text for sentence in layout.sentences)
        result, _output_sentences = self._correct_sentence_parts(
            text,
            sentence_texts,
            layout.gaps,
            iteration=iteration,
        )
        return result

    def correct_once(self, text: str) -> GECIteration:
        """Run one inference pass and return its exact replay trace."""
        if not isinstance(text, str):
            raise TypeError("GEC input must be a string")
        return self._correct_once(text, iteration=1)

    def correct_iteratively(self, text: str, iterations: int | None = None) -> GECResult:
        """Run sequential passes, feeding each pass output into the next."""
        if not isinstance(text, str):
            raise TypeError("GEC input must be a string")
        pass_count = self.iterations if iterations is None else iterations
        if type(pass_count) is not int or pass_count < 1:
            raise ValueError("iterations must be a positive integer")

        layout = segment_sentences(text)
        sentence_texts = tuple(sentence.text for sentence in layout.sentences)
        gaps = layout.gaps
        current = text
        passes: list[GECIteration] = []
        rejected_predictions: list[dict[str, Any]] = []
        # Empty input has no inference stages. Once nonempty text is accepted,
        # every scheduled stage is recorded, including identity stages after a deletion.
        if not text:
            return GECResult(
                original_text=text,
                corrected_text=text,
                iterations=0,
                iteration_outputs=(),
                passes=(),
                changes=(),
                metadata=dict(self.metadata),
            )
        for iteration in range(1, pass_count + 1):
            result, sentence_texts = self._correct_sentence_parts(
                current,
                sentence_texts,
                gaps,
                iteration=iteration,
            )
            passes.append(result)
            current = result.output_text
            rejected_predictions.extend(
                {
                    "iteration": iteration,
                    "token_index": rejection.token_index,
                    "source_token": rejection.source_token,
                    "predicted_label": rejection.predicted_label,
                    "effective_label": rejection.effective_label,
                    "reason": rejection.reason,
                }
                for rejection in result.rejected_predictions
            )

        result_metadata = dict(self.metadata)
        if rejected_predictions:
            result_metadata["rejected_predictions"] = rejected_predictions
        return GECResult(
            original_text=text,
            corrected_text=current,
            iterations=len(passes),
            iteration_outputs=tuple(result.output_text for result in passes),
            passes=tuple(passes),
            changes=tuple(change for result in passes for change in result.changes),
            metadata=result_metadata,
        )

    def check(self, text: str) -> list[GrammarCorrectionItem]:
        """Return first-pass suggestion items for the existing API surface."""
        from app.schemas.schemas import GrammarCorrectionItem

        result = self.correct_once(text)
        return [
            GrammarCorrectionItem(
                original=change.original,
                correction=change.correction,
                start=change.start,
                end=change.end,
                type="grammar",
                rule=change.label,
                message="",
            )
            for change in result.changes
        ]


_gec_service: GECService | None = None
_gec_service_lock = threading.Lock()


def get_gec_service(device: str | None = None) -> GECService:
    """Return the process-wide model service, initializing it at most once."""
    global _gec_service
    if _gec_service is None:
        with _gec_service_lock:
            if _gec_service is None:
                _gec_service = GECService(device=device)
                logger.info("Loaded GEC checkpoint from %s", _gec_service.checkpoint_path)
    if device is not None:
        requested_device = _select_device(device)
        if _gec_service.device != requested_device:
            raise GECCheckpointError(
                f"GEC service is already loaded on {_gec_service.device}; "
                f"cannot honor requested device {requested_device} without reloading"
            )
    return _gec_service
