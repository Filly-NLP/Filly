"""GEC inference only for the frozen FILLY combined evaluation input.

The input contract contains exactly inference_id, sample_id, condition, and
model_input. This runner has no path to the evaluation references or targets.
It uses the same Stage 3 service, decoder, segmentation, and label sanitizer as
the released FILLY runtime, while recording the predictions those components
already produce.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "native"))

INPUT_COLUMNS = ("inference_id", "sample_id", "condition", "model_input")
CONDITIONS = frozenset(("NORM", "RAW"))
MODEL_ID = "jcblaise/roberta-tagalog-large"
MODEL_REVISION = "acb6b204dfb1afdd7476eae5da234cbcf8899846"
TRANSFORMERS_VERSION = "5.22.1"
STAGE3_RUN_ID = "stage3_train_v2_20261123T054508Z_6c3a645b"
STAGE3_EPOCH = 2
CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
LABEL_VOCAB_SIZE = 1916
LABEL_VOCAB_SHA256 = "bdd25157621dbefc05b1f312c297222f0a5291bf913f5139927b74e466f7e747"
ENCODER_ASSET_MANIFEST_SHA256 = "880430de8db2a00b899ddb569370b5792834684f64d41987428a0b09c82f3bde"
ENCODER_ASSET_SHA256 = {
    "config.json": "a42c8a4bb706380fbedcf43011ec251b7a58c8813a253b82519ddc1dba2ca9c8",
    "merges.txt": "59c36608e829462775c973a147031e06fa114e7e770d13aec29b5e5bd9d24941",
    "special_tokens_map.json": "c611b1f7d416eb001ee4f293d903ea8c88e703463f1d403f1866a0352743fd00",
    "tokenizer.json": "cabd3923e6ea36f893a795cb969cf8b5ea46a8dde52f3a18732353fb88c22b73",
    "tokenizer_config.json": "ce9d55aa41f019c341fa67a0135192816078cea8c1559e80d6037095bf9f3cad",
    "vocab.json": "1f0873d47572ac985178c802762781b0f602e55e66a5dfd32e852d8599a3438a",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def resolve_precision(requested: str) -> tuple[str, None]:
    """Match the native GECService path, which performs float32 forwards."""
    if requested != "float32":
        raise ValueError("the frozen Stage 3 inference contract requires float32")
    return "float32", None


def validate_rows(rows: list[dict[str, Any]], columns: Iterable[str]) -> None:
    """Validate the strict inference-only dataframe contract."""
    if tuple(columns) != INPUT_COLUMNS:
        raise ValueError(f"inference input must contain exactly these columns in order: {INPUT_COLUMNS}")
    if not rows:
        raise ValueError("inference input is empty")
    inference_ids: set[str] = set()
    pair_conditions: dict[str, list[str]] = defaultdict(list)
    for index, row in enumerate(rows):
        if set(row) != set(INPUT_COLUMNS):
            raise ValueError(f"row {index} has fields outside the inference-only contract")
        for key in ("inference_id", "sample_id"):
            value = row.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"row {index} has an empty or non-string {key}")
        inference_id = row["inference_id"]
        if inference_id in inference_ids:
            raise ValueError(f"duplicate inference_id: {inference_id}")
        inference_ids.add(inference_id)
        if row.get("condition") not in CONDITIONS:
            raise ValueError(f"row {index} has unsupported condition: {row.get('condition')!r}")
        if not isinstance(row.get("model_input"), str):
            raise ValueError(f"row {index} model_input must be a string")
        pair_conditions[row["sample_id"]].append(row["condition"])
    for sample_id, conditions in pair_conditions.items():
        if len(conditions) != 2 or Counter(conditions) != Counter(("NORM", "RAW")):
            raise ValueError(f"sample {sample_id} must have exactly one NORM and one RAW input")


def unique_model_inputs(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group only byte-for-byte identical model_input strings."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["model_input"], []).append(row)
    return grouped


def build_token_trace(tokens: tuple[str, ...], native_labels: tuple[str, ...],
                      error_probabilities: tuple[float, ...], applied_labels: tuple[str, ...],
                      rejected_predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Join native and applied labels on the runtime token sequence."""
    if not (len(tokens) == len(native_labels) == len(error_probabilities) == len(applied_labels)):
        raise ValueError("token and label traces do not align")
    rejected_by_index = {int(item["token_index"]): item for item in rejected_predictions}
    return [
        {
            "token_index": index,
            "token": token,
            "model_native_tag": native_labels[index],
            "detection_error_probability": float(error_probabilities[index]),
            "applied_tag": applied_labels[index],
            "rejected_prediction": rejected_by_index.get(index),
        }
        for index, token in enumerate(tokens)
    ]


def _is_oom(exc: BaseException, torch: Any) -> bool:
    return isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", RuntimeError)) or (
        "out of memory" in str(exc).lower() and ("cuda" in str(exc).lower() or isinstance(exc, RuntimeError))
    )


def _stage_encoder_assets(source: Path) -> tuple[tempfile.TemporaryDirectory, Path, str]:
    from app.services.gec import _sha256_file, _verify_encoder_snapshot

    source = source.resolve()
    manifest_path = source / "asset_sha256.json"
    if not manifest_path.is_file() or _sha256_file(manifest_path) != ENCODER_ASSET_MANIFEST_SHA256:
        raise ValueError("pinned encoder asset manifest is absent or has a SHA-256 mismatch")
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))
    if expected != {"model_id": MODEL_ID, "revision": MODEL_REVISION, "assets_sha256": ENCODER_ASSET_SHA256}:
        raise ValueError("pinned encoder asset manifest contents differ from the frozen runtime contract")
    if {path.name for path in source.iterdir() if path.is_file()} != set(ENCODER_ASSET_SHA256) | {"asset_sha256.json"}:
        raise ValueError("tokenizer reference directory contains missing or unexpected files")
    temporary = tempfile.TemporaryDirectory(prefix="filly_gec_encoder_")
    staged = Path(temporary.name) / "models--jcblaise--roberta-tagalog-large" / "snapshots" / MODEL_REVISION
    staged.mkdir(parents=True, exist_ok=False)
    for name, expected_hash in ENCODER_ASSET_SHA256.items():
        source_path = source / name
        if _sha256_file(source_path) != expected_hash:
            temporary.cleanup()
            raise ValueError(f"pinned encoder asset SHA-256 mismatch: {name}")
        shutil.copyfile(source_path, staged / name)
    verified = _verify_encoder_snapshot(staged, manifest_path)
    return temporary, staged, verified["encoder_asset_manifest_sha256"]


def _read_input(path: Path) -> tuple[list[dict[str, Any]], str]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    columns = tuple(table.column_names)
    rows = table.to_pylist()
    validate_rows(rows, columns)
    return rows, sha256_file(path)


def _load_service(args: argparse.Namespace, torch: Any) -> tuple[Any, tempfile.TemporaryDirectory, str]:
    from app.services.gec import GECService

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    actual = sha256_file(checkpoint)
    if checkpoint.name != "epoch_002.pt" or actual != CHECKPOINT_SHA256:
        raise ValueError(f"Stage 3 checkpoint mismatch: expected epoch_002.pt SHA-256 {CHECKPOINT_SHA256}, found {actual}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this inference bundle")
    if torch.__version__ is None:
        raise RuntimeError("PyTorch did not report a version")
    import transformers
    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(f"requires transformers=={TRANSFORMERS_VERSION}; found {transformers.__version__}")

    encoder_temporary, encoder_snapshot, encoder_manifest_hash = _stage_encoder_assets(
        Path(args.tokenizer_assets)
    )
    service = GECService(
        checkpoint_path=checkpoint,
        device="cuda",
        lineage_dir=Path(args.lineage).resolve(),
        encoder_snapshot_path=encoder_snapshot,
        encoder_asset_manifest_path=Path(args.tokenizer_assets).resolve() / "asset_sha256.json",
    )
    metadata = service.metadata
    if (metadata.get("run_id") != STAGE3_RUN_ID or metadata.get("stage") != "stage3"
            or metadata.get("selected_epoch") != STAGE3_EPOCH
            or metadata.get("parent_lineage_verified") is not True
            or metadata.get("encoder_assets_verified") is not True
            or metadata.get("encoder_snapshot_revision") != MODEL_REVISION
            or metadata.get("encoder_asset_manifest_sha256") != encoder_manifest_hash
            or metadata.get("label_vocab_size") != LABEL_VOCAB_SIZE
            or metadata.get("label_vocab_sha256") != LABEL_VOCAB_SHA256):
        encoder_temporary.cleanup()
        raise RuntimeError("loaded Stage 3 assets differ from the frozen run/checkpoint contract")
    parent = metadata.get("stage2_parent") or {}
    if (parent.get("run_id") != "stage2_train_v2_20261119T034227Z_8562c670"
            or parent.get("selected_epoch") != 1
            or parent.get("checkpoint_sha256") != "231d66eea531228bc7888689cd883ae692597c6c00aac70579e87368ea3e35fc"):
        encoder_temporary.cleanup()
        raise RuntimeError("loaded Stage 3 checkpoint has unexpected Stage 2 parent provenance")
    if next(service.model.parameters()).dtype != torch.float32:
        encoder_temporary.cleanup()
        raise RuntimeError("selected checkpoint must load with float32 weights")
    service.model.eval()
    return service, encoder_temporary, encoder_manifest_hash


def infer(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import pyarrow as pa
    import pyarrow.parquet as pq

    from app.services.gec import (
        _change_records,
        _sanitize_predicted_labels,
        reassemble_sentences,
        segment_sentences,
        tokenize_with_offsets,
    )

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    manifest_path = Path(args.manifest).resolve()
    rows, input_hash = _read_input(input_path)
    checkpoint_path = Path(args.checkpoint).resolve()
    if sha256_file(checkpoint_path) != CHECKPOINT_SHA256:
        raise ValueError("definitive Stage 3 checkpoint hash mismatch; aborting before inference")

    torch.manual_seed(20261119)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    # GECService.correct_once invokes the predictor without autocast. Keep the
    # same float32 forward path across GPUs so device BF16 support cannot
    # silently change predictions or thresholds.
    precision, amp_dtype = resolve_precision(args.precision)

    service, encoder_temporary, encoder_manifest_hash = _load_service(args, torch)
    forward_attempts = 0

    def count_forward(_module: Any, _inputs: Any) -> None:
        nonlocal forward_attempts
        forward_attempts += 1

    hook = service.model.register_forward_pre_hook(count_forward)
    unique_inputs = unique_model_inputs(rows)
    input_layouts: dict[str, tuple[Any, list[str]]] = {}
    sentence_forms: dict[str, tuple[str, tuple[str, ...]]] = {}
    for model_input in unique_inputs:
        layout = segment_sentences(model_input)
        keys: list[str] = []
        for sentence in layout.sentences:
            sentence_text = sentence.text
            tokenized = tokenize_with_offsets(sentence_text)
            key = sha256_text(sentence_text)
            prior = sentence_forms.get(key)
            if prior is not None and prior[0] != sentence_text:
                raise RuntimeError("SHA-256 collision in sentence deduplication key")
            sentence_forms[key] = (sentence_text, tuple(tokenized.tokens))
            keys.append(key)
        input_layouts[model_input] = (layout, keys)

    predictions: dict[str, dict[str, Any]] = {}
    oom_retries = 0
    effective_batch_sizes: list[int] = []
    start_time = time.perf_counter()
    sentence_items = [
        (key, sentence_text, tokens)
        for key, (sentence_text, tokens) in sentence_forms.items()
        if tokens
    ]
    for item in sentence_forms.items():
        key, (sentence_text, tokens) = item
        if not tokens:
            predictions[key] = {"output_text": sentence_text, "tokens": [], "native_labels": [],
                                "error_probabilities": [], "applied_labels": [], "rejected": [],
                                "changes": [], "status": "NO_TOKENS", "oom_retries": 0}

    def process_batch(batch: list[tuple[str, str, tuple[str, ...]]], requested_size: int) -> None:
        nonlocal oom_retries
        if not batch:
            return
        try:
            context = torch.autocast(device_type="cuda", dtype=amp_dtype) if amp_dtype else nullcontext()
            with context:
                values = service.predictor.predict([tokens for _key, _text, tokens in batch], batch_size=requested_size)
            if len(values) != len(batch):
                raise RuntimeError("Stage 3 predictor returned a different number of traces than inputs")
            effective_batch_sizes.append(requested_size)
            for (key, sentence_text, tokens), prediction in zip(batch, values):
                try:
                    applied, output_text, rejected = _sanitize_predicted_labels(sentence_text, prediction.labels)
                    if tuple(tokens) != tuple(tokenize_with_offsets(sentence_text).tokens):
                        raise RuntimeError("tokenizer output changed while preserving inference trace")
                    rejected_rows = [
                        {"token_index": r.token_index, "source_token": r.source_token,
                         "predicted_label": r.predicted_label, "effective_label": r.effective_label,
                         "reason": r.reason}
                        for r in rejected
                    ]
                    trace = build_token_trace(
                        tuple(tokens), tuple(prediction.labels),
                        tuple(prediction.detection_error_probabilities), tuple(applied), rejected_rows,
                    )
                    changes = [
                        {
                            "original": c.original, "correction": c.correction,
                            "start": c.start, "end": c.end, "label": c.label,
                            "confidence": c.confidence, "iteration": 1,
                        }
                        for c in _change_records(sentence_text, tuple(applied),
                                                 tuple(prediction.detection_error_probabilities), iteration=1)
                    ]
                    predictions[key] = {
                        "output_text": output_text, "tokens": list(tokens), "token_trace": trace,
                        "native_labels": list(prediction.labels),
                        "error_probabilities": list(prediction.detection_error_probabilities),
                        "applied_labels": list(applied), "rejected": rejected_rows,
                        "changes": changes, "status": "SUCCESS", "oom_retries": 0,
                    }
                except Exception as exc:
                    predictions[key] = {"output_text": None, "tokens": list(tokens),
                                        "token_trace": [], "native_labels": list(prediction.labels),
                                        "error_probabilities": list(prediction.detection_error_probabilities),
                                        "applied_labels": [], "rejected": [], "changes": [],
                                        "status": "ERROR", "error": f"{type(exc).__name__}: {exc}",
                                        "oom_retries": 0}
        except Exception as exc:
            if _is_oom(exc, torch):
                oom_retries += 1
                torch.cuda.empty_cache()
            if len(batch) > 1:
                midpoint = len(batch) // 2
                smaller = max(1, min(requested_size // 2 if _is_oom(exc, torch) else requested_size,
                                      midpoint))
                process_batch(batch[:midpoint], smaller)
                process_batch(batch[midpoint:], smaller)
                return
            key, sentence_text, tokens = batch[0]
            predictions[key] = {"output_text": None, "tokens": list(tokens), "token_trace": [],
                                "native_labels": [], "error_probabilities": [], "applied_labels": [],
                                "rejected": [], "changes": [], "status": "ERROR",
                                "error": f"{type(exc).__name__}: {exc}", "oom_retries": 0}

    for offset in range(0, len(sentence_items), args.batch_size):
        process_batch(sentence_items[offset:offset + args.batch_size], args.batch_size)

    output_rows: list[dict[str, Any]] = []
    for row in rows:
        model_input = row["model_input"]
        layout, keys = input_layouts[model_input]
        parts: list[str] = []
        sentence_trace: list[dict[str, Any]] = []
        errors: list[str] = []
        for index, (sentence, key) in enumerate(zip(layout.sentences, keys)):
            record = predictions[key]
            if record["status"] == "ERROR":
                errors.append(record.get("error", "sentence inference failed"))
                parts.append(sentence.text)
            else:
                parts.append(record["output_text"])
            sentence_trace.append({
                "sentence_index": index,
                "input_text": sentence.text,
                "tokens": record["tokens"],
                "model_native_tags": record["native_labels"],
                "detection_error_probabilities": record["error_probabilities"],
                "applied_tags": record["applied_labels"],
                "token_trace": record.get("token_trace", []),
                "changes": record["changes"],
                "rejected_predictions": record["rejected"],
                "output_text": record["output_text"],
                "inference_status": record["status"],
                "error": record.get("error"),
            })
        final_output = None if errors else reassemble_sentences(parts, layout.gaps)
        native_flat = [item for sentence in sentence_trace for item in sentence["token_trace"]]
        applied_flat = [
            {"sentence_index": sentence["sentence_index"], "token_index": token["token_index"],
             "token": token["token"], "tag": token["applied_tag"]}
            for sentence in sentence_trace for token in sentence["token_trace"]
        ]
        status = "FAILED" if errors else "SUCCESS"
        if not layout.sentences:
            status = "SUCCESS_NO_SENTENCES"
            final_output = model_input
        output_rows.append({
            "inference_id": row["inference_id"],
            "sample_id": row["sample_id"],
            "condition": row["condition"],
            "model_input": model_input,
            "final_output": final_output,
            "iteration_count": 1 if layout.sentences else 0,
            "model_native_tags_json": json.dumps(native_flat, ensure_ascii=False, separators=(",", ":")),
            "applied_tags_json": json.dumps(applied_flat, ensure_ascii=False, separators=(",", ":")),
            "iteration_trace_json": json.dumps([{
                "iteration": 1,
                "input_text": model_input,
                "output_text": final_output,
                "sentences": sentence_trace,
                "stopping_reason": "inference_error" if errors else (
                    "no_changes" if all(tag == "$KEEP" for item in applied_flat for tag in [item["tag"]])
                    else "single_pass_complete"
                ),
            }] if layout.sentences else [], ensure_ascii=False, separators=(",", ":")),
            "inference_status": status if not errors else "FAILED: " + "; ".join(errors),
        })

    hook.remove()
    if len(output_rows) != len(rows) or [r["inference_id"] for r in output_rows] != [r["inference_id"] for r in rows]:
        encoder_temporary.cleanup()
        raise RuntimeError("prediction output does not preserve one-to-one inference ID ordering")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_table = pa.Table.from_pylist(output_rows)
    pq.write_table(output_table, output_path, compression="zstd")
    runtime_seconds = time.perf_counter() - start_time
    error_rows = sum(row["inference_status"].startswith("FAILED") for row in output_rows)
    manifest = {
        "status": "INFERENCE_COMPLETE" if error_rows == 0 else "INFERENCE_COMPLETE_WITH_ERRORS",
        "input_sha256": input_hash,
        "input_row_count": len(rows),
        "branch_row_count": len(rows),
        "unique_model_input_count": len(unique_inputs),
        "unique_sentence_form_count": len(sentence_forms),
        "deduplication_savings_rows": len(rows) - len(unique_inputs),
        "deduplication_mapping_integrity": len(output_rows) == len(rows) and len({r['inference_id'] for r in output_rows}) == len(rows),
        "forward_attempts": forward_attempts,
        "initial_batch_size": args.batch_size,
        "smallest_successful_batch_size": min(effective_batch_sizes) if effective_batch_sizes else 0,
        "oom_retries": oom_retries,
        "failed_rows": error_rows,
        "checkpoint_path_name": checkpoint_path.name,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "stage3_run_id": STAGE3_RUN_ID,
        "stage3_epoch": STAGE3_EPOCH,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "label_vocab_size": LABEL_VOCAB_SIZE,
        "label_vocab_sha256": LABEL_VOCAB_SHA256,
        "encoder_asset_manifest_sha256": encoder_manifest_hash,
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "gpu": torch.cuda.get_device_name(service.device),
        "precision_mode": precision,
        "gec_iterations": 1,
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
        "output_row_count": len(output_rows),
        "runtime_seconds": runtime_seconds,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    encoder_temporary.cleanup()
    return manifest


def validate(args: argparse.Namespace) -> dict[str, Any]:
    rows, digest = _read_input(Path(args.input).resolve())
    distinct = len(unique_model_inputs(rows))
    result = {"status": "INPUT_VALID", "input_sha256": digest, "branch_row_count": len(rows),
              "unique_model_input_count": distinct, "deduplication_savings_rows": len(rows) - distinct}
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen Stage 3 GEC inference only")
    subparsers = parser.add_subparsers(dest="command", required=True)
    check = subparsers.add_parser("validate")
    check.add_argument("--input", required=True)
    check.set_defaults(func=validate)
    run = subparsers.add_parser("infer")
    run.add_argument("--input", required=True)
    run.add_argument("--checkpoint", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--manifest", required=True)
    run.add_argument("--lineage", default=str(ROOT / "lineage"))
    run.add_argument("--tokenizer-assets", default=str(ROOT / "tokenizer_reference"))
    run.add_argument("--batch-size", type=int, default=32)
    run.add_argument("--precision", choices=("float32",), default="float32")
    run.set_defaults(func=infer)
    args = parser.parse_args()
    if getattr(args, "batch_size", 1) < 1:
        parser.error("--batch-size must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
