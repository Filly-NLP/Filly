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
TRANSFORMERS_VERSION = "5.16.1"
ADDITIONAL_KEEP_CONFIDENCE = 0.2
MIN_ERROR_PROBABILITY = 0.5
DEFAULT_ITERATIONS = 5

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


def _vocabulary_sha256(label_vocab: Mapping[str, int]) -> str:
    labels = [label for label, _index in sorted(label_vocab.items(), key=lambda item: item[1])]
    canonical = json.dumps(
        {"schema_version": 1, "labels": labels},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_checkpoint(payload: Mapping[str, Any]) -> tuple[dict[str, int], dict[str, Any]]:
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

    if (metadata.get("selected_best") is not True
            or config.get("model_id") != MODEL_ID
            or metadata.get("model_id") != MODEL_ID
            or config.get("model_revision") != MODEL_REVISION
            or metadata.get("model_revision") != MODEL_REVISION):
        raise GECCheckpointError("checkpoint is not the selected model at its pinned encoder revision")
    stage = config.get("stage")
    if (not isinstance(stage, str) or stage not in {"stage2", "stage3"}
            or metadata.get("stage") != stage):
        raise GECCheckpointError("checkpoint stage differs between its config and metadata")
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
    if stage == "stage3":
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
    actual_vocab_hash = _vocabulary_sha256(label_vocab)
    expected_vocab_hash = hashes.get("label_vocab")
    if (not isinstance(expected_vocab_hash, str)
            or actual_vocab_hash != expected_vocab_hash
            or metadata.get("label_vocab_hash") != expected_vocab_hash):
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
        parent = metadata.get("stage3_parent")
        parent_hash = hashes.get("stage2_parent_checkpoint")
        required_config_hashes = {"label_vocab", "phase10_manifest", "stage2_parent_checkpoint"}
        if not isinstance(parent, Mapping):
            raise GECCheckpointError("Stage 3 checkpoint lacks Stage 2 parent provenance")
        if not required_config_hashes.issubset(config_hashes):
            raise GECCheckpointError("Stage 3 checkpoint config lacks its parent identity hashes")
        parent_sha = parent.get("checkpoint_sha256")
        parent_run_id = parent.get("run_id")
        if (not isinstance(parent_sha, str) or len(parent_sha) != 64
                or any(char not in "0123456789abcdef" for char in parent_sha)
                or parent_sha != parent_hash
                or not isinstance(parent_run_id, str) or not parent_run_id.strip()
                or parent.get("model_id") != MODEL_ID
                or parent.get("model_revision") != MODEL_REVISION
                or parent.get("label_vocab_sha256") != expected_vocab_hash
                or parent.get("source_manifest_sha256") != source_manifest_hash
                or not isinstance(metadata.get("run_id"), str)
                or not metadata.get("run_id", "").strip()):
            raise GECCheckpointError("Stage 3 parent provenance does not match the selected checkpoint")
        if (config_hashes["stage2_parent_checkpoint"] != parent_sha
                or config_hashes["label_vocab"] != expected_vocab_hash
                or config_hashes["phase10_manifest"] != source_manifest_hash):
            raise GECCheckpointError("Stage 3 parent identity differs from the checkpoint config hashes")
    elif metadata.get("stage3_parent") is not None or hashes.get("stage2_parent_checkpoint") is not None:
        raise GECCheckpointError("Stage 2 checkpoint unexpectedly declares Stage 3 parent provenance")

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
    cache_dir: str | None,
    local_files_only: bool,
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
    payload = _read_checkpoint(checkpoint_path)
    label_vocab, metadata = _validate_checkpoint(payload)
    metadata["checkpoint_path"] = str(checkpoint_path)

    config = AutoConfig.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    if getattr(config, "_commit_hash", None) != MODEL_REVISION:
        raise GECCheckpointError("loaded encoder config does not prove the checkpoint's pinned revision")
    if (getattr(config, "hidden_size", None) != 1024
            or getattr(config, "num_hidden_layers", None) != 24
            or getattr(config, "vocab_size", None) != 30000
            or getattr(config, "max_position_embeddings", None) != 514):
        raise GECCheckpointError("loaded encoder config does not match checkpoint tensor dimensions")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        use_fast=True,
        add_prefix_space=True,
    )
    if not getattr(tokenizer, "is_fast", False) or getattr(tokenizer, "add_prefix_space", None) is not True:
        raise GECCheckpointError("checkpoint inference requires the pinned fast prefix-space tokenizer")
    _snapshot_revision_from_tokenizer(tokenizer)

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
        device: str | None = None,
        model: Any | None = None,
        tokenizer: Any | None = None,
        label_vocab: Mapping[str, int] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve() if checkpoint_path else _default_checkpoint_path()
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
            cache_dir = os.environ.get("GECTOR_CACHE_DIR") or None
            local_files_only = os.environ.get("GECTOR_LOCAL_FILES_ONLY", "false").lower() in {"1", "true", "yes"}
            (self.model, self.tokenizer, self.label_vocab,
             self.metadata, encoder_config) = _load_runtime(
                self.checkpoint_path,
                device=device,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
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
