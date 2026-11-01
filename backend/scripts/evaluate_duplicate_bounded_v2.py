"""Run Pass-1-compatible focused inference for the bounded V2 candidate.

The frozen parent and V1 predictions are reused. This runner loads only the
hash-pinned V2 checkpoint and the preserved 120-case diagnostic suite; it
never opens DEV rows, trains, or modifies a checkpoint.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

BACKEND_ROOT = Path(__file__).resolve().parents[1]
FILLY_ROOT = BACKEND_ROOT.parent
WORKSPACE_ROOT = FILLY_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts import compare_duplicate_candidate as paired  # noqa: E402
from scripts import evaluate_duplicate_bounded_focused as focused  # noqa: E402
from scripts import evaluate_duplicate_candidate_adapter as adapter  # noqa: E402

V2_SHA256 = "ce6f135122615917d44abcf8e9b8c3d6da0c1fe861fd6ca2b1415d6c1ba438b6"
V2_SIZE_BYTES = 4_031_115_213
V2_RUN_ID = "run-20261101T045710Z-4ebc5d2f"
V2_EXPERIMENT_ID = "duplicate-bounded-mixed-v2-25dup75ordinary-seed42"
V2_METADATA_ENVELOPE_SHA256 = "822fcac0c8cf24e98977c75da9b93d2985f7faa0dbff5099123b10bebf6b1b06"
V1_TRACE_SHA256 = "ae402ddf9ee00051eefccc4f1b8783f82918a0f3a30e40c23e33eb8de8e4164b"
PARENT_TRACE_SHA256 = "65caa9007a613392603623304f4297d339bc89435cfc57f90bd102ee3f93591b"
STRESS_SHA256 = "ae6680ea78851303ac1d9c3fd0ac158d5c89408f734d549e3aac48dafb50be16"
EXPECTED_V1_SHA256 = focused.EXPECTED_CANDIDATE_SHA256

LOCAL_ROOT = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "FILLY" / "evaluations"
V2_EVALUATION_ROOT = LOCAL_ROOT / "duplicate-bounded-v2-25-75-seed42"
V2_RUN_METADATA_ROOT = V2_EVALUATION_ROOT / "source_run_metadata"
V1_EVALUATION_ROOT = LOCAL_ROOT / "duplicate-bounded-focused-20261029"
V1_RESULTS = V1_EVALUATION_ROOT / "results"
DEFAULT_OUTPUT_DIR = LOCAL_ROOT / "duplicate-bounded-focused-v2-20261101" / "results"
DEFAULT_CANDIDATE = Path.home() / "Downloads" / "candidate_stage3_v2_25_75_update100-003.pt"
DEFAULT_CANDIDATE_ENVELOPE = V2_EVALUATION_ROOT / "v2_checkpoint_metadata_envelopes.json"


class V2EvaluationError(ValueError):
    """Raised when V2 identity, frozen inputs, or inference contract is invalid."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return adapter._read_json(path)


def _checkpoint_preflight(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"V2 checkpoint not found: {path}")
    size, sha = path.stat().st_size, _sha256(path)
    if size != V2_SIZE_BYTES or sha != V2_SHA256:
        raise V2EvaluationError(
            f"V2 checkpoint identity mismatch: expected {V2_SIZE_BYTES} bytes/{V2_SHA256}, got {size} bytes/{sha}"
        )
    return {"path": str(path.resolve()), "size_bytes": size, "sha256": sha, "verified": True}


def _candidate_envelope(path: Path) -> tuple[dict[str, Any], str]:
    envelope_sha = _sha256(path)
    if envelope_sha != V2_METADATA_ENVELOPE_SHA256:
        raise V2EvaluationError("V2 restricted metadata envelope SHA-256 is unexpected")
    bundle = _read_json(path)
    if bundle.get("schema_version") != 1 or bundle.get("safety") != {
        "full_weight_load": False,
        "checkpoint_modified": False,
        "training_performed": False,
        "final_test_opened": False,
    }:
        raise V2EvaluationError("V2 metadata envelope does not carry the expected safe-read evidence")
    raw = bundle.get("v2_candidate")
    if not isinstance(raw, Mapping):
        raise V2EvaluationError("V2 metadata envelope lacks the candidate record")
    if (raw.get("checkpoint_role") != "v2_candidate" or raw.get("checkpoint_sha256") != V2_SHA256
            or raw.get("sha256_verified_before_metadata_read") is not True
            or raw.get("format_version") != 1):
        raise V2EvaluationError("V2 metadata envelope is not bound to the verified checkpoint")
    shapes = raw.get("model_state_shapes")
    if not isinstance(shapes, Mapping) or len(shapes) != 395:
        raise V2EvaluationError("V2 metadata envelope lacks the complete 395-tensor state schema")
    schema: dict[str, dict[str, Any]] = {}
    for name, record in shapes.items():
        if (not isinstance(name, str) or not isinstance(record, Mapping)
                or not isinstance(record.get("shape"), list)
                or not all(type(dim) is int and dim >= 0 for dim in record["shape"])
                or not isinstance(record.get("dtype"), str)):
            raise V2EvaluationError("V2 metadata envelope contains an invalid tensor schema")
        schema[name] = {"shape": list(record["shape"]), "dtype": record["dtype"]}
    candidate = {
        "schema_version": 1,
        "checkpoint_role": "candidate",
        "checkpoint_sha256": V2_SHA256,
        "sha256_verified_before_metadata_read": True,
        "format_version": raw["format_version"],
        "config": raw.get("config"),
        "metadata": raw.get("metadata"),
        "hashes": raw.get("hashes"),
        "label_vocab": raw.get("label_vocab"),
        "model_state_schema": schema,
    }
    if not all(isinstance(candidate[key], Mapping) for key in ("config", "metadata", "hashes", "label_vocab")):
        raise V2EvaluationError("V2 metadata envelope is missing runtime contract fields")
    return candidate, envelope_sha


def _run_provenance(metadata_root: Path) -> dict[str, Any]:
    training = _read_json(metadata_root / "training_manifest.json")
    progress = _read_json(metadata_root / "training_progress.json")
    candidate_manifest_path = metadata_root / "checkpoints" / "candidate" / "run_manifest.json"
    candidate_manifest = _read_json(candidate_manifest_path)
    hashes_path = metadata_root / "candidate_hashes.json"
    hashes = _read_json(hashes_path)
    preparation_path = metadata_root / "preparation_manifest.json"
    preparation = _read_json(preparation_path)
    repair_path = metadata_root / "metadata_repair.json"
    repair = _read_json(repair_path)

    expected_base = {
        "experiment_id": V2_EXPERIMENT_ID,
        "candidate_checkpoint_sha256": V2_SHA256,
        "parent_checkpoint_sha256": focused.EXPECTED_PARENT_SHA256,
    }
    for name, record in (("training manifest", training), ("candidate manifest", candidate_manifest)):
        for key, expected in expected_base.items():
            if record.get(key) != expected:
                raise V2EvaluationError(f"V2 {name} mismatch for {key}")
    if (training.get("status") != "completed" or training.get("optimizer_updates") != 100
            or training.get("optimizer_updates_known") is not True or training.get("optimizer_update_cap") != 100):
        raise V2EvaluationError("V2 training manifest does not verify a completed 100-update run")
    for name, record in (("progress", progress), ("candidate manifest", candidate_manifest)):
        if (record.get("status") != "completed" or record.get("optimizer_updates") != 100
                or record.get("optimizer_update_attempts") != 100 or record.get("skipped_optimizer_steps") != 0
                or record.get("examples_processed") != 3200):
            raise V2EvaluationError(f"V2 {name} update/example counts differ from the completed bounded run")
    if progress.get("micro_batches_processed") != 400 or progress.get("last_attempt_succeeded") is not True:
        raise V2EvaluationError("V2 progress manifest does not verify 400 successful micro-batches")
    if (candidate_manifest.get("max_updates_hard_cap") != 100 or candidate_manifest.get("train_rows") != 3200
            or candidate_manifest.get("synthetic_test_opened") is not False
            or candidate_manifest.get("production_checkpoint_modified") is not False):
        raise V2EvaluationError("V2 candidate manifest violates its bounded-run or safety contract")
    input_verification = preparation.get("input_verification", {})
    mix = input_verification.get("mix_counts", {})
    if (input_verification.get("status") != "verified" or mix.get("duplicate_rows") != 800
            or mix.get("ordinary_replay_rows") != 2400 or mix.get("total_rows") != 3200
            or input_verification.get("synthetic_test_opened") is not False):
        raise V2EvaluationError("V2 preparation manifest does not verify the expected 800/2400 mix")
    if (repair.get("status") != "metadata_repaired" or repair.get("training_rerun") is not False
            or repair.get("candidate_checkpoint_sha256") != V2_SHA256):
        raise V2EvaluationError("V2 metadata repair evidence is missing or implies retraining")
    checkpoint_record = hashes.get("checkpoints/candidate/candidate_stage3_v2_25_75_update100.pt")
    if (not isinstance(checkpoint_record, Mapping) or checkpoint_record.get("bytes") != V2_SIZE_BYTES
            or checkpoint_record.get("sha256") != V2_SHA256):
        raise V2EvaluationError("V2 run hash report does not identify the downloaded candidate")
    checkpoint_path = str(candidate_manifest.get("candidate_checkpoint", ""))
    if V2_RUN_ID not in checkpoint_path:
        raise V2EvaluationError("V2 candidate run manifest does not identify the expected Colab run")
    paths = {
        "training_manifest": metadata_root / "training_manifest.json",
        "training_progress": metadata_root / "training_progress.json",
        "candidate_run_manifest": candidate_manifest_path,
        "candidate_hash_report": hashes_path,
        "preparation_manifest": preparation_path,
        "metadata_repair": repair_path,
    }
    return {
        "run_id": V2_RUN_ID,
        "experiment_id": V2_EXPERIMENT_ID,
        "run_manifest_path": str(candidate_manifest_path.resolve()),
        "run_manifest_sha256": _sha256(candidate_manifest_path),
        "candidate_hash_report_path": str(hashes_path.resolve()),
        "candidate_hash_report_sha256": _sha256(hashes_path),
        "candidate_checkpoint_sha256": V2_SHA256,
        "parent_checkpoint_sha256": focused.EXPECTED_PARENT_SHA256,
        "examples_processed": 3200,
        "train_rows": 3200,
        "duplicate_examples": 800,
        "ordinary_examples": 2400,
        "micro_batches_processed": 400,
        "optimizer_updates": 100,
        "optimizer_update_attempts": 100,
        "skipped_optimizer_steps": 0,
        "status": "completed",
        "production_checkpoint_modified": False,
        "synthetic_test_opened": False,
        "metadata_sources": {key: {"path": str(value.resolve()), "sha256": _sha256(value)} for key, value in paths.items()},
        "metadata_repair_training_rerun": False,
    }


def _current_evaluator_fingerprint(v1_summary: Mapping[str, Any]) -> dict[str, Any]:
    historical = v1_summary.get("evaluator_code_fingerprint")
    if not isinstance(historical, Mapping):
        raise V2EvaluationError("frozen V1 summary has no evaluator code fingerprint")
    current = paired.evaluator_code_fingerprint()
    for name, value in current.items():
        if historical.get(name) != value:
            raise V2EvaluationError(f"V2 inference core differs from frozen V1 evaluator source: {name}")
    adapter_path = Path(adapter.__file__).resolve()
    adapter_identity = {"path": str(adapter_path), "sha256": _sha256(adapter_path)}
    if historical.get("candidate_adapter", {}).get("path") != adapter_identity["path"] or historical.get(
        "candidate_adapter", {}
    ).get("sha256") != adapter_identity["sha256"]:
        raise V2EvaluationError("V2 metadata validation adapter differs from the frozen V1 adapter")
    focused_path = Path(focused.__file__).resolve()
    if historical.get("focused_report_helper", {}).get("path") != str(focused_path) or historical.get(
        "focused_report_helper", {}
    ).get("sha256") != _sha256(focused_path):
        raise V2EvaluationError("V2 focused evaluator helper differs from the frozen V1 helper")
    return dict(current)


def _validate_frozen_trace(path: Path, expected_sha: str, checkpoint_sha: str, cases: list[dict[str, Any]]) -> None:
    if _sha256(path) != expected_sha:
        raise V2EvaluationError(f"frozen prediction trace SHA mismatch: {path.name}")
    rows = focused._read_jsonl(path)
    expected = {case["case_id"]: case for case in cases}
    by_id = {row.get("case_id"): row for row in rows}
    if len(rows) != 120 or len(by_id) != len(rows) or set(by_id) != set(expected):
        raise V2EvaluationError(f"frozen prediction trace case IDs/count mismatch: {path.name}")
    for case_id, row in by_id.items():
        case = expected[case_id]
        if (row.get("checkpoint_sha256") != checkpoint_sha or row.get("source_text") != case["source_text"]
                or row.get("target_text") != case["target_text"] or len(row.get("passes", [])) != 5):
            raise V2EvaluationError(f"frozen prediction row mismatch: {path.name}/{case_id}")


def _load_service(
    checkpoint: Path,
    parent_envelope: Mapping[str, Any],
    candidate_envelope: Mapping[str, Any],
    run_provenance: Mapping[str, Any],
    *,
    device: str,
) -> tuple[Any, dict[str, Any], dict[str, int], float, dict[str, Any]]:
    from app.services.gec import GECService

    start = time.perf_counter()
    with adapter.candidate_native_validator_scope(parent_envelope, candidate_envelope, run_provenance) as validator_facts:
        service = GECService(checkpoint_path=checkpoint, device=device)
    load_seconds = time.perf_counter() - start
    parent_vocab = dict(parent_envelope["label_vocab"])
    if service.label_vocab != parent_vocab or service.metadata.get("run_id") != V2_EXPERIMENT_ID:
        raise V2EvaluationError("native V2 load returned a different vocabulary or experiment identity")
    if service.iterations < 1:
        raise V2EvaluationError("native GECService reports an invalid iteration setting")
    signature = paired._signature(service, checkpoint)
    if signature.get("sha256") != V2_SHA256:
        raise V2EvaluationError("V2 checkpoint identity changed during native loading")
    parent_signature = adapter._parent_signature(parent_envelope)
    paired._require_candidate_compatibility(parent_signature, signature, parent_vocab, service.label_vocab)
    return service, signature, dict(service.label_vocab), load_seconds, validator_facts


def _run_cases(service: Any, cases: list[dict[str, Any]], checkpoint_sha: str, output_path: Path) -> dict[str, Any]:
    import torch

    observed = {"forward_calls": 0, "all_observed_eval_mode": True, "all_observed_inference_mode": True}
    def inspect_forward(_module: Any, _inputs: Any, _output: Any) -> None:
        observed["forward_calls"] += 1
        observed["all_observed_eval_mode"] &= not service.model.training
        observed["all_observed_inference_mode"] &= torch.is_inference_mode_enabled()
    hook = service.model.register_forward_hook(inspect_forward)
    benchmark = focused._benchmark_indices(cases)
    durations: dict[int, float] = {}
    records: dict[int, dict[str, Any]] = {}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    try:
        with output_path.open("x", encoding="utf-8", newline="\n") as stream:
            for index in benchmark:
                tick = time.perf_counter()
                record = paired._prediction_record(service, cases[index], include_focus=True)
                durations[index] = time.perf_counter() - tick
                records[index] = record
                stream.write(json.dumps({"checkpoint_sha256": checkpoint_sha, **record}, ensure_ascii=False, sort_keys=True) + "\n")
            mean = sum(durations.values()) / max(1, len(durations))
            projection = mean * len(cases)
            if projection > 3600:
                raise V2EvaluationError(f"V2 diagnostic runtime projects over one hour: {projection:.1f}s")
            benchmark_set = set(benchmark)
            for index, case in enumerate(cases):
                if index in benchmark_set:
                    continue
                record = paired._prediction_record(service, case, include_focus=True)
                records[index] = record
                stream.write(json.dumps({"checkpoint_sha256": checkpoint_sha, **record}, ensure_ascii=False, sort_keys=True) + "\n")
                if (len(records) % 10 == 0) or len(records) == len(cases):
                    stream.flush()
                    print(f"V2 duplicate diagnostics {len(records)}/{len(cases)}", file=sys.stderr, flush=True)
    finally:
        hook.remove()
    if (not observed["all_observed_eval_mode"] or not observed["all_observed_inference_mode"]
            or observed["forward_calls"] != 600):
        raise V2EvaluationError("V2 inference did not make 600 forwards in eval/inference mode")
    rows = [records[index] for index in range(len(cases))]
    for case, row in zip(cases, rows, strict=True):
        if row.get("case_id") != case["case_id"] or len(row.get("passes", [])) != 5:
            raise V2EvaluationError("V2 prediction output differs from frozen case order or pass count")
    return {
        "rows": len(rows),
        "prediction_sha256": _sha256(output_path),
        "benchmark_indices": benchmark,
        "benchmark_case_ids": [cases[index]["case_id"] for index in benchmark],
        "benchmark_seconds": sum(durations.values()),
        "benchmark_mean_case_seconds": sum(durations.values()) / max(1, len(durations)),
        "projected_120_case_seconds": (sum(durations.values()) / max(1, len(durations))) * len(cases),
        "inference_seconds": time.perf_counter() - start,
        **observed,
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if sys.version_info[:2] not in {(3, 11), (3, 14)}:
        raise V2EvaluationError(f"use validated Python 3.11 or 3.14; found {platform.python_version()}")
    checkpoint = args.candidate_checkpoint.resolve()
    checkpoint_identity = _checkpoint_preflight(checkpoint)
    candidate_envelope, envelope_sha = _candidate_envelope(args.candidate_envelope.resolve())
    run_provenance = _run_provenance(args.run_metadata_root.resolve())
    if candidate_envelope["metadata"].get("run_id") != V2_EXPERIMENT_ID:
        raise V2EvaluationError("V2 checkpoint metadata run ID differs from its archived experiment")
    parent_envelope = adapter._verified_envelope(
        args.parent_envelope.resolve(), "parent", adapter.EXPECTED_PARENT_ENVELOPE_SHA256,
        focused.EXPECTED_PARENT_SHA256,
    )
    envelope_validation = adapter.validate_envelope_contract(parent_envelope, candidate_envelope, run_provenance)
    cases = paired.load_stress_cases(args.stress_cases.resolve(), args.stress_manifest.resolve())
    if (_sha256(args.stress_cases.resolve()) != STRESS_SHA256 or len(cases) != 120
            or sum(case.get("case_type") == "new_duplicate_corruption" for case in cases) != 100
            or sum(str(case.get("case_type", "")).startswith("identity_") for case in cases) != 20):
        raise V2EvaluationError("V2 inference input is not the exact frozen 100+20 diagnostic suite")
    v1_summary_path = V1_RESULTS / "duplicate_focused_summary.json"
    v1_summary = _read_json(v1_summary_path)
    fingerprint = _current_evaluator_fingerprint(v1_summary)
    _validate_frozen_trace(V1_RESULTS / "parent_duplicate_stress_predictions.jsonl", PARENT_TRACE_SHA256,
                           focused.EXPECTED_PARENT_SHA256, cases)
    _validate_frozen_trace(V1_RESULTS / "candidate_duplicate_stress_predictions.jsonl", V1_TRACE_SHA256,
                           EXPECTED_V1_SHA256, cases)
    if (v1_summary.get("candidate_checkpoint", {}).get("sha256") != EXPECTED_V1_SHA256
            or v1_summary.get("stress_suite", {}).get("sha256") != STRESS_SHA256
            or v1_summary.get("full_50_400_row_stage3_dev_run") is not False
            or v1_summary.get("final_test_opened") is not False):
        raise V2EvaluationError("frozen V1 results do not bind the expected candidate/suite/safety status")
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"V2 focused output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "v2_duplicate_stress_predictions.jsonl"
    os.environ.setdefault("GECTOR_LOCAL_FILES_ONLY", "true")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    if args.device == "cpu" and torch.cuda.is_available():
        raise V2EvaluationError("CPU was requested while a configured CUDA device is available")
    service, signature, vocab, load_seconds, validator_facts = _load_service(
        checkpoint, parent_envelope, candidate_envelope, run_provenance, device=args.device,
    )
    timing = _run_cases(service, cases, V2_SHA256, predictions_path)
    if _sha256(checkpoint) != V2_SHA256:
        raise V2EvaluationError("V2 checkpoint SHA changed during inference")
    signature["model_load_seconds"] = load_seconds
    signature_path = output_dir / "v2_checkpoint_signature.json"
    manifest_path = output_dir / "v2_inference_manifest.json"
    evaluator_code_fingerprint_sha256 = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    signature_record = {
        "parent_checkpoint": adapter._parent_signature(parent_envelope),
        "v2_checkpoint": signature,
        "candidate_vocab_entries": len(vocab),
        "candidate_vocab_sha256": signature.get("label_vocab_sha256"),
        "metadata_envelope_path": str(args.candidate_envelope.resolve()),
        "metadata_envelope_sha256": envelope_sha,
        "metadata_envelope_validation": envelope_validation,
        "native_candidate_validation": {
            "transient_contract_sha256": validator_facts["transient_envelope_sha256"],
            "native_validator_calls": validator_facts["calls"],
            "candidate_metadata_preserved": validator_facts.get("candidate_metadata") is not None,
            "strict_native_state_load": True,
        },
    }
    manifest = {
        "schema_version": 1,
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "candidate_checkpoint": checkpoint_identity,
        "run_id": V2_RUN_ID,
        "experiment_id": V2_EXPERIMENT_ID,
        "run_provenance": run_provenance,
        "stress_suite": {"path": str(args.stress_cases.resolve()), "sha256": STRESS_SHA256,
                         "rows": 120, "positive_duplicate_cases": 100, "identity_controls": 20},
        "frozen_parent_trace": {"path": str((V1_RESULTS / "parent_duplicate_stress_predictions.jsonl").resolve()),
                                "sha256": PARENT_TRACE_SHA256, "reused": True},
        "frozen_v1_trace": {"path": str((V1_RESULTS / "candidate_duplicate_stress_predictions.jsonl").resolve()),
                            "sha256": V1_TRACE_SHA256, "checkpoint_sha256": EXPECTED_V1_SHA256, "reused": True},
        "v2_predictions": {"path": str(predictions_path.resolve()), "sha256": timing["prediction_sha256"],
                           "rows": timing["rows"], "passes_per_row": 5},
        "evaluator_code_fingerprint": fingerprint,
        "evaluator_code_fingerprint_sha256": evaluator_code_fingerprint_sha256,
        "evaluator_core_fingerprint_sha256": evaluator_code_fingerprint_sha256,
        "inference_settings": {
            "device": args.device, "passes": 5,
            "sentence_handling": "native GECService sequential passes; fixed initial sentence slots",
            "tokenizer_revision": signature.get("model_revision"), "model_revision": signature.get("model_revision"),
            "label_vocab_sha256": signature.get("label_vocab_sha256"),
            "decoder": signature.get("decoder"), "same_native_decoder_and_thresholds_as_v1": True,
            "prediction_function": "compare_duplicate_candidate._prediction_record(include_focus=True)",
            "pass1_is_first_output_in_same_sequential_trace": True,
            "model_eval_verified": timing["all_observed_eval_mode"],
            "torch_inference_mode_verified": timing["all_observed_inference_mode"],
            "forward_calls": timing["forward_calls"],
            "checkpoint_loaded_once": True,
        },
        "timing": {"checkpoint_load_seconds": load_seconds, **timing},
        "full_stage3_dev_run": False,
        "final_test_opened": False,
        "training_executed": False,
        "optimizer_step_executed": False,
        "production_best_pt_modified": False,
        "checkpoint_promoted": False,
    }
    focused._write_json(signature_path, signature_record)
    focused._write_json(manifest_path, manifest)
    return {"predictions_path": str(predictions_path), "manifest_path": str(manifest_path),
            "signature_path": str(signature_path), "manifest": manifest}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-checkpoint", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--candidate-envelope", type=Path, default=DEFAULT_CANDIDATE_ENVELOPE)
    parser.add_argument("--run-metadata-root", type=Path, default=V2_RUN_METADATA_ROOT)
    parser.add_argument("--parent-envelope", type=Path, default=adapter.DEFAULT_PARENT_ENVELOPE)
    parser.add_argument("--stress-cases", type=Path, default=focused.DEFAULT_STRESS_CASES)
    parser.add_argument("--stress-manifest", type=Path, default=focused.DEFAULT_STRESS_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = evaluate(args)
    except (V2EvaluationError, adapter.AdapterValidationError, focused.RuntimeBudgetExceeded) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps({key: value for key, value in result.items() if key != "manifest"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
