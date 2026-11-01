"""Evaluate the bounded candidate with FILLY's unchanged native GEC runtime.

The bounded exporter omits several redundant native-checkpoint metadata fields.
This adapter validates the candidate's audited provenance, vocabulary and full
state schema, then asks the native validator to check the candidate weights in
the verified parent runtime envelope. The candidate checkpoint itself remains
read-only; native ``_load_runtime`` still constructs the tokenizer/model and
performs a strict full-state load, and native ``GECService`` performs inference.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Mapping

BACKEND_ROOT = Path(__file__).resolve().parents[1]
FILLY_ROOT = BACKEND_ROOT.parent
WORKSPACE_ROOT = FILLY_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts import compare_duplicate_candidate as paired  # noqa: E402
from scripts import evaluate_duplicate_bounded_focused as focused  # noqa: E402


EXPECTED_PARENT_ENVELOPE_SHA256 = "09f7cc6c5f0e673b330451fb3772b4da5cb6dd4eb5532ae1b431e5017bb51d9d"
EXPECTED_CANDIDATE_ENVELOPE_SHA256 = "43ecaee5d21c96832f45cb9c738e971c82c80729b74b74689da04e0168368353"
EXPECTED_RUN_MANIFEST = {
    "experiment_id": focused.EXPECTED_CANDIDATE_EXPERIMENT,
    "candidate_checkpoint_sha256": focused.EXPECTED_CANDIDATE_SHA256,
    "parent_checkpoint_sha256": focused.EXPECTED_PARENT_SHA256,
    "status": "completed",
    "examples_processed": 3200,
    "train_rows": 3200,
    "optimizer_updates": 100,
    "optimizer_update_attempts": 100,
    "skipped_optimizer_steps": 0,
    "production_checkpoint_modified": False,
    "synthetic_test_opened": False,
}

EVALUATION_ROOT = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "FILLY" / "evaluations" / "duplicate-bounded-focused-20261029"
DEFAULT_RUN_ROOT = (
    Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
    / "FILLY" / "evaluations" / focused.EXPECTED_CANDIDATE_EXPERIMENT
    / focused.EXPECTED_CANDIDATE_RUN_ID
)
DEFAULT_RESULTS = EVALUATION_ROOT / "results"
DEFAULT_PARENT_ENVELOPE = EVALUATION_ROOT / "parent_checkpoint_metadata_envelope.json"
DEFAULT_CANDIDATE_ENVELOPE = EVALUATION_ROOT / "candidate_checkpoint_metadata_envelope.json"
DEFAULT_PARENT_SUMMARY = DEFAULT_RESULTS / "parent_only_summary.json"
DEFAULT_PARENT_PREDICTIONS = DEFAULT_RESULTS / "parent_duplicate_stress_predictions.jsonl"
DEFAULT_PARENT_TIMING = DEFAULT_RESULTS / "parent_run_timing.json"


class AdapterValidationError(ValueError):
    """Raised when the candidate cannot be bound to the frozen runtime contract."""


def _normalize_json_sequences(value: Any) -> Any:
    """Normalize Python tuples to JSON arrays while preserving every value."""
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise AdapterValidationError("checkpoint metadata contains a non-string object key")
        return {key: _normalize_json_sequences(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_json_sequences(item) for item in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise AdapterValidationError(f"checkpoint metadata contains a non-JSON value: {type(value).__name__}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise AdapterValidationError(f"expected a JSON object in {path}")
    return value


def _verified_envelope(path: Path, role: str, expected_sha256: str, checkpoint_sha256: str) -> dict[str, Any]:
    if not path.is_file() or _sha256(path) != expected_sha256:
        raise AdapterValidationError(f"{role} metadata envelope is missing or has an unexpected SHA-256")
    envelope = _read_json(path)
    if (envelope.get("schema_version") != 1
            or envelope.get("checkpoint_role") != role
            or envelope.get("checkpoint_sha256") != checkpoint_sha256
            or envelope.get("sha256_verified_before_metadata_read") is not True
            or envelope.get("format_version") != 1):
        raise AdapterValidationError(f"{role} metadata envelope is not bound to the expected checkpoint")
    required = ("config", "metadata", "hashes", "label_vocab", "model_state_schema")
    if not all(isinstance(envelope.get(key), Mapping) for key in required):
        raise AdapterValidationError(f"{role} metadata envelope is incomplete")
    return envelope


def _expected_run_provenance(run_manifest_path: Path, candidate_hashes_path: Path) -> dict[str, Any]:
    run_manifest = _read_json(run_manifest_path)
    for key, expected in EXPECTED_RUN_MANIFEST.items():
        if run_manifest.get(key) != expected:
            raise AdapterValidationError(f"candidate run manifest mismatch for {key}")
    if (run_manifest.get("max_updates_hard_cap") != 100
            or run_manifest.get("candidate_checkpoint_sha256") != focused.EXPECTED_CANDIDATE_SHA256):
        raise AdapterValidationError("candidate run manifest does not describe the bounded 100-update candidate")
    hashes_report = _read_json(candidate_hashes_path)
    checkpoint_record = hashes_report.get("checkpoints/candidate/candidate_stage3_update100.pt")
    if not isinstance(checkpoint_record, Mapping):
        raise AdapterValidationError("candidate hash report is missing the named bounded checkpoint")
    if (checkpoint_record.get("bytes") != focused.EXPECTED_CANDIDATE_SIZE
            or checkpoint_record.get("sha256") != focused.EXPECTED_CANDIDATE_SHA256):
        raise AdapterValidationError("candidate hash report does not match the pinned checkpoint")
    return {
        "run_id": focused.EXPECTED_CANDIDATE_RUN_ID,
        "experiment_id": run_manifest["experiment_id"],
        "run_manifest_path": str(run_manifest_path.resolve()),
        "run_manifest_sha256": _sha256(run_manifest_path),
        "candidate_hash_report_path": str(candidate_hashes_path.resolve()),
        "candidate_hash_report_sha256": _sha256(candidate_hashes_path),
        "candidate_checkpoint_sha256": focused.EXPECTED_CANDIDATE_SHA256,
        "parent_checkpoint_sha256": focused.EXPECTED_PARENT_SHA256,
        "examples_processed": run_manifest["examples_processed"],
        "train_rows": run_manifest["train_rows"],
        "optimizer_updates": run_manifest["optimizer_updates"],
        "optimizer_update_attempts": run_manifest["optimizer_update_attempts"],
        "skipped_optimizer_steps": run_manifest["skipped_optimizer_steps"],
        "status": run_manifest["status"],
        "production_checkpoint_modified": run_manifest["production_checkpoint_modified"],
        "synthetic_test_opened": run_manifest["synthetic_test_opened"],
    }


def _torch_storage_dtype_name(value: Any) -> str:
    import torch

    if not isinstance(value, torch.Tensor):
        raise AdapterValidationError("candidate model_state contains a non-tensor value")
    names = {
        torch.float32: "FloatStorage", torch.float64: "DoubleStorage",
        torch.float16: "HalfStorage", torch.bfloat16: "BFloat16Storage",
        torch.int64: "LongStorage", torch.int32: "IntStorage",
        torch.int16: "ShortStorage", torch.int8: "CharStorage",
        torch.uint8: "ByteStorage", torch.bool: "BoolStorage",
    }
    try:
        return names[value.dtype]
    except KeyError as exc:
        raise AdapterValidationError(f"unsupported candidate tensor dtype: {value.dtype}") from exc


def _actual_model_state_schema(model_state: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    if not isinstance(model_state, Mapping) or not model_state:
        raise AdapterValidationError("candidate model_state is empty or malformed")
    schema: dict[str, dict[str, Any]] = {}
    for key, value in model_state.items():
        if not isinstance(key, str):
            raise AdapterValidationError("candidate model_state contains a non-string key")
        schema[key] = {
            "shape": [int(dim) for dim in value.shape],
            "dtype": _torch_storage_dtype_name(value),
        }
    return schema


def _require_candidate_contract(
    payload: Mapping[str, Any],
    parent_envelope: Mapping[str, Any],
    candidate_envelope: Mapping[str, Any],
    run_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Check the real candidate payload, then construct a transient native contract envelope."""
    if payload.get("format_version") != candidate_envelope.get("format_version"):
        raise AdapterValidationError("candidate checkpoint format differs from its audited envelope")
    for field in ("config", "metadata", "hashes", "label_vocab"):
        if _normalize_json_sequences(payload.get(field)) != _normalize_json_sequences(candidate_envelope.get(field)):
            raise AdapterValidationError(f"candidate checkpoint {field} differs from the audited envelope")

    parent_config = parent_envelope["config"]
    parent_metadata = parent_envelope["metadata"]
    parent_hashes = parent_envelope["hashes"]
    candidate_config = payload["config"]
    candidate_metadata = payload["metadata"]
    candidate_hashes = payload["hashes"]
    parent_vocab = dict(parent_envelope["label_vocab"])
    candidate_vocab = dict(payload["label_vocab"])

    if candidate_vocab != parent_vocab:
        raise AdapterValidationError("candidate label-to-ID mapping differs from the selected parent")
    if (parent_metadata.get("label_vocab_hash") != candidate_metadata.get("label_vocab_hash")
            or candidate_hashes.get("label_vocab") != parent_hashes.get("label_vocab")):
        raise AdapterValidationError("candidate label vocabulary hash differs from the selected parent")
    if candidate_vocab.get("$KEEP") != 0:
        raise AdapterValidationError("candidate vocabulary does not place $KEEP at ID zero")

    actual_schema = _actual_model_state_schema(payload.get("model_state", {}))
    parent_schema = dict(parent_envelope["model_state_schema"])
    candidate_schema = dict(candidate_envelope["model_state_schema"])
    if parent_schema != candidate_schema or actual_schema != candidate_schema:
        raise AdapterValidationError("candidate model-state names, shapes, or dtypes differ from the audited parent")

    if (candidate_config.get("stage") != "stage3"
            or candidate_metadata.get("stage") != "stage3"
            or candidate_metadata.get("selected_best") is not True
            or candidate_config.get("model_id") != parent_config.get("model_id")
            or candidate_metadata.get("model_id") != parent_metadata.get("model_id")
            or candidate_config.get("model_revision") != parent_config.get("model_revision")
            or candidate_metadata.get("model_revision") != parent_metadata.get("model_revision")):
        raise AdapterValidationError("candidate stage/model/revision does not match the parent runtime")
    if (candidate_config.get("dropout", 0.1) != parent_config.get("dropout", 0.1)
            or candidate_config.get("detection_loss_weight", 1.0) != parent_config.get("detection_loss_weight", 1.0)):
        raise AdapterValidationError("candidate model construction settings differ from the parent")
    if candidate_config.get("keep_label_id") not in (None, 0):
        raise AdapterValidationError("candidate has a conflicting KEEP label ID")
    if candidate_config.get("source_manifest_sha256") != parent_config.get("expected_hashes", {}).get("phase10_manifest"):
        raise AdapterValidationError("candidate inherited source manifest differs from the parent")
    if (candidate_config.get("phase10_manifest_sha256") != candidate_hashes.get("phase10_manifest")
            or candidate_metadata.get("source_manifest_hash") != candidate_hashes.get("phase10_manifest")):
        raise AdapterValidationError("candidate bounded manifest provenance is inconsistent")
    if candidate_metadata.get("vocabulary_support_scope") != parent_config.get("vocabulary_support_scope"):
        raise AdapterValidationError("candidate vocabulary support scope differs from the parent")
    if candidate_metadata.get("run_id") != run_provenance.get("experiment_id"):
        raise AdapterValidationError("candidate checkpoint run ID differs from the downloaded run manifest")
    if (candidate_metadata.get("optimizer_updates") != 100
            or candidate_metadata.get("optimizer_update_attempts") != 100
            or candidate_metadata.get("skipped_optimizer_steps") != 0
            or candidate_metadata.get("synthetic_test_opened") is not False):
        raise AdapterValidationError("candidate training provenance does not match the bounded run")
    parent_sha = focused.EXPECTED_PARENT_SHA256
    warm_start = candidate_metadata.get("stage3_warm_start_parent", {})
    if (candidate_config.get("parent_checkpoint_sha256") != parent_sha
            or warm_start.get("checkpoint_sha256") != parent_sha):
        raise AdapterValidationError("candidate warm-start provenance does not identify the verified Stage-3 parent")
    if candidate_metadata.get("stage3_parent") != parent_metadata.get("stage3_parent"):
        raise AdapterValidationError("candidate inherited Stage-3 parent provenance differs from the selected parent")

    # Validate candidate weights using the complete, hash-pinned parent
    # contract. The bounded checkpoint retains its own separately checked
    # manifest/run provenance; this transient object is never written.
    return {
        "format_version": parent_envelope["format_version"],
        "config": copy.deepcopy(dict(parent_config)),
        "metadata": copy.deepcopy(dict(parent_metadata)),
        "hashes": copy.deepcopy(dict(parent_hashes)),
        "label_vocab": parent_vocab,
        "model_state": payload["model_state"],
    }


def validate_envelope_contract(
    parent_envelope: Mapping[str, Any],
    candidate_envelope: Mapping[str, Any],
    run_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the native validator against candidate tensor metadata without reading weights."""
    import torch
    from app.services import gec as native_gec

    storage_dtypes = {
        "FloatStorage": torch.float32,
        "DoubleStorage": torch.float64,
        "HalfStorage": torch.float16,
        "BFloat16Storage": torch.bfloat16,
        "LongStorage": torch.int64,
        "IntStorage": torch.int32,
        "ShortStorage": torch.int16,
        "CharStorage": torch.int8,
        "ByteStorage": torch.uint8,
        "BoolStorage": torch.bool,
    }
    model_state = {}
    for name, record in candidate_envelope["model_state_schema"].items():
        dtype = storage_dtypes.get(record.get("dtype"))
        shape = record.get("shape")
        if dtype is None or not isinstance(shape, list) or not all(type(x) is int and x >= 0 for x in shape):
            raise AdapterValidationError(f"candidate metadata envelope has invalid tensor schema for {name}")
        model_state[name] = torch.empty(tuple(shape), dtype=dtype, device="meta")
    payload = {
        "format_version": candidate_envelope["format_version"],
        "config": copy.deepcopy(candidate_envelope["config"]),
        "metadata": copy.deepcopy(candidate_envelope["metadata"]),
        "hashes": copy.deepcopy(candidate_envelope["hashes"]),
        "label_vocab": copy.deepcopy(candidate_envelope["label_vocab"]),
        "model_state": model_state,
    }
    transient = _require_candidate_contract(payload, parent_envelope, candidate_envelope, run_provenance)
    vocab, metadata = native_gec._validate_checkpoint(transient)
    if vocab != dict(parent_envelope["label_vocab"]):
        raise AdapterValidationError("native metadata-envelope validation returned a different label mapping")
    return {
        "native_parent_contract_validated": True,
        "candidate_vocab_entries": len(vocab),
        "candidate_model_state_tensor_count": len(model_state),
        "candidate_model_state_names_shapes_dtypes_match_parent": True,
        "parent_contract_source_manifest_sha256": metadata["source_manifest_hash"],
        "candidate_run_id": candidate_envelope["metadata"]["run_id"],
        "candidate_manifest_sha256": candidate_envelope["hashes"]["phase10_manifest"],
        "tensor_storage_payloads_read": False,
    }


@contextlib.contextmanager
def candidate_native_validator_scope(
    parent_envelope: Mapping[str, Any],
    candidate_envelope: Mapping[str, Any],
    run_provenance: Mapping[str, Any],
) -> Iterator[dict[str, Any]]:
    """Temporarily adapt only the candidate metadata validation call."""
    from app.services import gec as native_gec

    original = native_gec._validate_checkpoint
    state: dict[str, Any] = {"calls": 0, "candidate_metadata": None}

    def validate_one_candidate(payload: Mapping[str, Any]) -> tuple[dict[str, int], dict[str, Any]]:
        if state["calls"]:
            raise AdapterValidationError("candidate validator scope received an unexpected second call")
        state["calls"] += 1
        transient = _require_candidate_contract(payload, parent_envelope, candidate_envelope, run_provenance)
        vocab, parent_contract_metadata = original(transient)
        candidate_metadata = payload["metadata"]
        safe_metadata = dict(parent_contract_metadata)
        for key in (
            "stage", "selected_best", "run_id", "model_id", "model_revision",
            "source_manifest_hash", "label_vocab_hash", "vocabulary_support_scope",
            "stage3_parent", "stage3_warm_start_parent", "selection_method",
            "optimizer_updates", "optimizer_update_attempts", "skipped_optimizer_steps",
            "synthetic_test_opened",
        ):
            if key in candidate_metadata:
                safe_metadata[key] = copy.deepcopy(candidate_metadata[key])
        safe_metadata["label_vocab_size"] = len(payload["label_vocab"])
        safe_metadata["label_vocab_sha256"] = candidate_metadata["label_vocab_hash"]
        state["candidate_metadata"] = dict(safe_metadata)
        state["parent_contract_metadata"] = dict(parent_contract_metadata)
        state["transient_envelope_sha256"] = hashlib.sha256(
            json.dumps({k: v for k, v in transient.items() if k != "model_state"}, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return vocab, safe_metadata

    native_gec._validate_checkpoint = validate_one_candidate
    try:
        yield state
        if state["calls"] != 1:
            raise AdapterValidationError(f"expected exactly one candidate validation call, got {state['calls']}")
    finally:
        native_gec._validate_checkpoint = original


def _parent_signature(parent_envelope: Mapping[str, Any]) -> dict[str, Any]:
    from app.services.gec import ADDITIONAL_KEEP_CONFIDENCE, MIN_ERROR_PROBABILITY, TRANSFORMERS_VERSION

    config, metadata, vocab, hashes = (
        parent_envelope["config"], parent_envelope["metadata"],
        parent_envelope["label_vocab"], parent_envelope["hashes"],
    )
    if (metadata.get("stage") != "stage3" or metadata.get("selected_best") is not True
            or config.get("keep_label_id") != 0 or vocab.get("$KEEP") != 0):
        raise AdapterValidationError("parent metadata envelope does not satisfy the native inference contract")
    return {
        "path": str(FILLY_ROOT / "best.pt"),
        "sha256": focused.EXPECTED_PARENT_SHA256,
        "stage": metadata["stage"],
        "selected_best": metadata["selected_best"],
        "run_id": metadata["run_id"],
        "model_id": metadata["model_id"],
        "model_revision": metadata["model_revision"],
        "label_vocab_size": len(vocab),
        "label_vocab_sha256": hashes["label_vocab"],
        "vocabulary_support_scope": config["vocabulary_support_scope"],
        "transformers_version": TRANSFORMERS_VERSION,
        "decoder": {
            "iterations": 5,
            "additional_keep_confidence": ADDITIONAL_KEEP_CONFIDENCE,
            "minimum_error_probability": MIN_ERROR_PROBABILITY,
        },
    }


def _validate_saved_parent(
    parent_summary_path: Path,
    parent_predictions_path: Path,
    parent_signature: Mapping[str, Any],
    cases: list[dict[str, Any]],
) -> tuple[dict[str, Any], float]:
    summary = _read_json(parent_summary_path)
    if (summary.get("parent_checkpoint", {}).get("sha256") != focused.EXPECTED_PARENT_SHA256
            or summary.get("parent_checkpoint", {}).get("loaded_once") is not True
            or summary.get("historical_parent_trace_comparison", {}).get("all_pass_outputs_identical") is not True
            or summary.get("historical_parent_trace_comparison", {}).get("difference_count") != 0
            or summary.get("stress_suite", {}).get("sha256") != focused.EXPECTED_STRESS_SHA256):
        raise AdapterValidationError("saved parent run is incomplete or not bound to the frozen suite")
    raw_rows = focused._read_jsonl(parent_predictions_path)
    if len(raw_rows) != len(cases):
        raise AdapterValidationError("saved parent prediction trace has the wrong number of cases")
    expected_ids = {case["case_id"] for case in cases}
    by_id = {row.get("case_id"): row for row in raw_rows}
    if len(by_id) != len(raw_rows) or set(by_id) != expected_ids:
        raise AdapterValidationError("saved parent prediction trace case IDs differ from frozen suite")
    case_by_id = {case["case_id"]: case for case in cases}
    predictions = []
    for case_id, row in by_id.items():
        if row.get("checkpoint_sha256") != focused.EXPECTED_PARENT_SHA256:
            raise AdapterValidationError(f"saved parent row {case_id} has wrong checkpoint SHA")
        case = case_by_id[case_id]
        if (row.get("source_text") != case["source_text"]
                or row.get("target_text") != case["target_text"]
                or len(row.get("passes", [])) != 5):
            raise AdapterValidationError(f"saved parent row {case_id} is incomplete or mismatched")
        predictions.append({key: value for key, value in row.items() if key != "checkpoint_sha256"})
    metrics = summary.get("parent_metrics", {})
    if metrics.get("checkpoint", {}).get("sha256") != focused.EXPECTED_PARENT_SHA256:
        raise AdapterValidationError("saved parent metric signature does not match the verified checkpoint")
    if not all(str(number) in metrics.get("by_pass", {}) for number in range(1, 6)):
        raise AdapterValidationError("saved parent metrics do not contain all five passes")
    timing = summary.get("timing", {})
    parent_inference_seconds = timing.get("parent_inference_seconds_approx_from_prediction_file_window")
    if not isinstance(parent_inference_seconds, (int, float)) or parent_inference_seconds <= 0:
        raise AdapterValidationError("saved parent run lacks a usable focused-runtime estimate")
    signature = dict(parent_signature)
    return {"summary": summary, "predictions": predictions, "signature": signature}, float(parent_inference_seconds)


def _candidate_model_service(
    candidate_path: Path,
    parent_envelope: Mapping[str, Any],
    candidate_envelope: Mapping[str, Any],
    run_provenance: Mapping[str, Any],
    *,
    device: str,
) -> tuple[Any, dict[str, Any], dict[str, int], float, dict[str, Any], Any, dict[str, Any]]:
    import torch
    from app.services.gec import GECService

    parent_vocab = dict(parent_envelope["label_vocab"])
    observed: dict[str, Any] = {
        "forward_calls": 0,
        "all_observed_eval_mode": True,
        "all_observed_inference_mode": True,
    }
    started = time.perf_counter()
    with candidate_native_validator_scope(parent_envelope, candidate_envelope, run_provenance) as adapter_facts:
        service = GECService(checkpoint_path=candidate_path, device=device)
    load_seconds = time.perf_counter() - started
    if service.label_vocab != parent_vocab:
        raise AdapterValidationError("native candidate runtime vocabulary differs from the exact parent mapping")
    if service.metadata.get("run_id") != run_provenance.get("experiment_id"):
        raise AdapterValidationError("native runtime metadata did not retain the candidate run identity")
    if service.iterations < 1:
        raise AdapterValidationError("native GECService reports an invalid iteration count")

    def inspect_forward(_module: Any, _inputs: Any, _output: Any) -> None:
        observed["forward_calls"] += 1
        observed["all_observed_eval_mode"] &= not service.model.training
        observed["all_observed_inference_mode"] &= torch.is_inference_mode_enabled()

    hook = service.model.register_forward_hook(inspect_forward)
    signature = paired._signature(service, candidate_path)
    if signature["sha256"] != focused.EXPECTED_CANDIDATE_SHA256:
        hook.remove()
        raise AdapterValidationError("candidate checkpoint hash changed during native loading")
    paired._require_candidate_compatibility(
        _parent_signature(parent_envelope), signature,
        parent_vocab, dict(service.label_vocab),
    )
    return service, signature, dict(service.label_vocab), load_seconds, observed, hook, adapter_facts


def run_candidate(args: argparse.Namespace) -> dict[str, Any]:
    if sys.version_info[:2] not in {(3, 11), (3, 14)}:
        raise RuntimeError(f"use validated Python 3.11 or 3.14; found {sys.version.split()[0]}")
    candidate = focused._checkpoint_preflight(
        args.candidate_checkpoint.resolve(), focused.EXPECTED_CANDIDATE_SHA256,
        focused.EXPECTED_CANDIDATE_SIZE, "candidate",
    )
    parent_envelope = _verified_envelope(
        args.parent_envelope.resolve(), "parent", EXPECTED_PARENT_ENVELOPE_SHA256,
        focused.EXPECTED_PARENT_SHA256,
    )
    candidate_envelope = _verified_envelope(
        args.candidate_envelope.resolve(), "candidate", EXPECTED_CANDIDATE_ENVELOPE_SHA256,
        focused.EXPECTED_CANDIDATE_SHA256,
    )
    run_provenance = _expected_run_provenance(
        args.candidate_run_manifest.resolve(), args.candidate_hash_report.resolve(),
    )
    envelope_validation = validate_envelope_contract(
        parent_envelope, candidate_envelope, run_provenance,
    )
    parent_signature = _parent_signature(parent_envelope)
    cases = paired.load_stress_cases(args.stress_cases.resolve(), args.stress_manifest.resolve())
    if (len(cases) != 120 or focused._sha256(args.stress_cases.resolve()) != focused.EXPECTED_STRESS_SHA256
            or sum(case.get("case_type") == "new_duplicate_corruption" for case in cases) != 100
            or sum(str(case.get("case_type", "")).startswith("identity_") for case in cases) != 20):
        raise AdapterValidationError("input is not the exact frozen 100+20 duplicate diagnostic suite")
    parent_data, parent_seconds = _validate_saved_parent(
        args.parent_summary.resolve(), args.parent_predictions.resolve(), parent_signature, cases,
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_trace_path = output_dir / "candidate_duplicate_stress_predictions.jsonl"
    if candidate_trace_path.exists():
        raise FileExistsError(f"candidate prediction trace already exists: {candidate_trace_path}")

    os.environ.setdefault("GECTOR_LOCAL_FILES_ONLY", "true")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    if args.device == "cpu" and torch.cuda.is_available():
        raise RuntimeError("CPU was requested while a configured CUDA device is available; select --device cuda explicitly")

    service, signature, vocab, load_seconds, observed, hook, validator_facts = _candidate_model_service(
        args.candidate_checkpoint.resolve(), parent_envelope, candidate_envelope,
        run_provenance, device=args.device,
    )
    try:
        benchmark_indices = focused._benchmark_indices(cases)
        timing_start = time.perf_counter()
        parent_timing = _read_json(args.parent_timing.resolve())
        if (parent_timing.get("parent_checkpoint_sha256") != focused.EXPECTED_PARENT_SHA256
                or parent_timing.get("candidate_checkpoint_sha256") != focused.EXPECTED_CANDIDATE_SHA256):
            raise AdapterValidationError("saved parent timing record is not bound to the verified checkpoint pair")
        parent_wall_seconds = float(parent_timing.get("process_start_to_last_write_seconds_approx", 0))
        if parent_wall_seconds <= 0 or parent_wall_seconds < parent_seconds:
            raise AdapterValidationError("saved parent benchmark does not support a runtime projection")
        parent_load_estimate = max(20.0, parent_wall_seconds - parent_seconds)
        runtime_notes: dict[str, Any] = {
            "parent_runtime_source": str(args.parent_timing.resolve()),
            "parent_inference_seconds_approx": parent_seconds,
            "parent_pre_inference_overhead_seconds_approx": parent_load_estimate,
            "parent_timing_note": "Parent 120-case inference is reused from its saved trace; this runtime allowance is derived from the prior process window minus measured inference time. Parent weights are not reloaded.",
        }
        predictions, timing = focused._run_cases(
            service, cases,
            benchmark_indices=benchmark_indices,
            label="candidate",
            observed=observed,
            checkpoint_sha256=focused.EXPECTED_CANDIDATE_SHA256,
            prediction_path=candidate_trace_path,
            project_pair_seconds=lambda mean: (
                parent_seconds + parent_load_estimate + load_seconds + mean * len(cases)
            ),
        )
    except focused.RuntimeBudgetExceeded as exc:
        focused._write_json(output_dir / "candidate_preflight_projection.json", {
            "status": "STOPPED_OVER_ONE_HOUR_GATE",
            "message": str(exc),
            **exc.projection,
            "parent_checkpoint_sha256": focused.EXPECTED_PARENT_SHA256,
            "candidate_checkpoint_sha256": focused.EXPECTED_CANDIDATE_SHA256,
            "final_test_opened": False,
            "full_dev_run": False,
        })
        raise
    finally:
        hook.remove()

    if not observed["all_observed_eval_mode"] or not observed["all_observed_inference_mode"]:
        raise AdapterValidationError("native model.eval()/torch.inference_mode() was not observed on every forward")
    if _sha256(args.candidate_checkpoint.resolve()) != focused.EXPECTED_CANDIDATE_SHA256:
        raise AdapterValidationError("candidate checkpoint SHA changed during evaluation")

    runner_path = Path(__file__).resolve()
    signature_file = {
        "parent": parent_signature,
        "candidate": signature,
        "adapter_provenance": {
            "path": str(runner_path),
            "sha256": _sha256(runner_path),
            "parent_metadata_envelope_sha256": EXPECTED_PARENT_ENVELOPE_SHA256,
            "candidate_metadata_envelope_sha256": EXPECTED_CANDIDATE_ENVELOPE_SHA256,
            "candidate_transient_validation_envelope_sha256": validator_facts["transient_envelope_sha256"],
            "metadata_envelope_contract_validation": envelope_validation,
            "native_validator_calls": validator_facts["calls"],
            "candidate_run_id": run_provenance["run_id"],
            "candidate_experiment_id": run_provenance["experiment_id"],
            "candidate_checkpoint_sha256": candidate["sha256"],
            "candidate_checkpoint_size_bytes": candidate["size_bytes"],
            "checkpoint_modified": False,
            "candidate_model_state_loaded_by_native_runtime": True,
            "strict_state_dict_load": True,
            "native_loader_path": "app.services.gec._load_runtime -> GECToRTagalogLarge.load_state_dict(strict=True, assign=True)",
            "inference_path": "app.services.gec.GECService.correct_iteratively",
            "native_validation_contract": "verified parent config/metadata/hashes/vocabulary plus actual candidate model_state",
            "candidate_original_metadata_preserved": True,
        },
    }
    focused._write_json(output_dir / "checkpoint_signatures.json", signature_file)
    focused._write_json(output_dir / "candidate_signature.json", signature)
    runtime = {
        "device": args.device,
        "cases_per_checkpoint": focused.BENCHMARK_CASES,
        "benchmark_case_count": timing["benchmark_case_count"],
        "benchmark_case_ids": timing["benchmark_case_ids"],
        "benchmark_strata": timing["benchmark_strata"],
        "candidate_load_seconds": load_seconds,
        "candidate_benchmark_seconds": timing["benchmark_inference_seconds"],
        "candidate_mean_case_seconds": timing["benchmark_mean_seconds_per_case"],
        "candidate_full_inference_seconds": timing["full_inference_seconds"],
        "parent_inference_seconds_approx": parent_seconds,
        "parent_pre_inference_overhead_seconds_approx": parent_load_estimate,
        "projected_total_seconds_including_loads": timing["projected_total_seconds"],
        "projected_total_minutes_including_loads": timing["projected_total_seconds"] / 60,
        "focused_inference_seconds": parent_seconds + timing["full_inference_seconds"],
        "candidate_forward_calls": timing["forward_calls"],
        "candidate_eval_verified": timing["model_eval_mode_verified"],
        "candidate_inference_mode_verified": timing["torch_inference_mode_verified"],
        "candidate_checkpoint_loaded_once": True,
        "parent_checkpoint_loaded_once_in_prior_run": True,
        "candidate_adapter_provenance": signature_file["adapter_provenance"],
        "candidate_runner_source_path": str(runner_path),
        "candidate_runner_source_sha256": _sha256(runner_path),
        **runtime_notes,
    }
    focused._write_json(output_dir / "candidate_run_timing.json", runtime)
    return {
        "candidate": candidate,
        "candidate_signature": signature,
        "runtime": runtime,
        "prediction_count": len(predictions),
        "prediction_sha256": _sha256(candidate_trace_path),
        "candidate_trace_path": str(candidate_trace_path),
        "signatures_path": str(output_dir / "checkpoint_signatures.json"),
        "timing_path": str(output_dir / "candidate_run_timing.json"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-checkpoint", type=Path, required=True)
    parser.add_argument("--candidate-run-manifest", type=Path, default=DEFAULT_RUN_ROOT / "checkpoints" / "candidate" / "run_manifest.json")
    parser.add_argument("--candidate-hash-report", type=Path, default=DEFAULT_RUN_ROOT / "candidate_hashes.json")
    parser.add_argument("--parent-envelope", type=Path, default=DEFAULT_PARENT_ENVELOPE)
    parser.add_argument("--candidate-envelope", type=Path, default=DEFAULT_CANDIDATE_ENVELOPE)
    parser.add_argument("--parent-summary", type=Path, default=DEFAULT_PARENT_SUMMARY)
    parser.add_argument("--parent-predictions", type=Path, default=DEFAULT_PARENT_PREDICTIONS)
    parser.add_argument("--parent-timing", type=Path, default=DEFAULT_PARENT_TIMING)
    parser.add_argument("--stress-cases", type=Path, default=focused.DEFAULT_STRESS_CASES)
    parser.add_argument("--stress-manifest", type=Path, default=focused.DEFAULT_STRESS_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    result = run_candidate(build_parser().parse_args(argv))
    print(json.dumps({
        "candidate_checkpoint_sha256": result["candidate"]["sha256"],
        "candidate_predictions": result["prediction_count"],
        "runtime": result["runtime"],
        "trace": result["candidate_trace_path"],
        "signatures": result["signatures_path"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
