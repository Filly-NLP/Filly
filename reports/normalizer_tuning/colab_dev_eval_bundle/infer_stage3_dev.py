from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
NATIVE = ROOT / "runtime" / "native"
LINEAGE = ROOT / "runtime" / "lineage"
ASSETS = ROOT / "runtime" / "tokenizer_reference"
DEFAULT_INPUT = ROOT / "work" / "prepared_dev_v2.parquet"
DEFAULT_OUTPUT = ROOT / "work" / "stage3_dev_predictions.parquet"
DEFAULT_PROGRESS = ROOT / "work" / "sentence_predictions.jsonl"
CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
MODEL_REVISION = "acb6b204dfb1afdd7476eae5da234cbcf8899846"
ENCODER_ASSET_MANIFEST_SHA256 = "880430de8db2a00b899ddb569370b5792834684f64d41987428a0b09c82f3bde"
ASSET_ALLOWLIST = (
    "config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sentence_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stage_encoder_snapshot() -> tuple[tempfile.TemporaryDirectory, Path, str]:
    manifest_sha = sha256_file(ASSETS / "asset_sha256.json")
    if manifest_sha != ENCODER_ASSET_MANIFEST_SHA256:
        raise ValueError(f"pinned encoder asset manifest SHA mismatch: {manifest_sha}")
    manifest = json.loads((ASSETS / "asset_sha256.json").read_text(encoding="utf-8"))
    if manifest.get("revision") != MODEL_REVISION or set(manifest.get("assets_sha256", {})) != set(ASSET_ALLOWLIST):
        raise ValueError("pinned encoder asset manifest has a different revision or file set")
    for name in ASSET_ALLOWLIST:
        if sha256_file(ASSETS / name) != manifest["assets_sha256"][name]:
            raise ValueError(f"pinned encoder asset SHA mismatch: {name}")

    temporary = tempfile.TemporaryDirectory(prefix="filly_stage3_dev_encoder_")
    snapshot = (
        Path(temporary.name)
        / "models--jcblaise--roberta-tagalog-large"
        / "snapshots"
        / MODEL_REVISION
    )
    snapshot.mkdir(parents=True, exist_ok=False)
    for name in ASSET_ALLOWLIST:
        shutil.copyfile(ASSETS / name, snapshot / name)
        if sha256_file(snapshot / name) != manifest["assets_sha256"][name]:
            temporary.cleanup()
            raise ValueError(f"staged encoder asset SHA mismatch: {name}")
    return temporary, snapshot, manifest_sha


def read_progress(path: Path, expected_header: dict) -> dict[str, dict]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            stream.write(json.dumps({"record_type": "run_manifest", **expected_header}, ensure_ascii=False) + "\n")
            stream.flush()
        return {}
    with path.open("r", encoding="utf-8") as stream:
        lines = [line for line in stream if line.strip()]
    if not lines:
        raise ValueError("progress file is empty")
    header = json.loads(lines[0])
    if header != {"record_type": "run_manifest", **expected_header}:
        raise ValueError("progress file belongs to a different DEV input, checkpoint, precision, or software runtime")
    completed: dict[str, dict] = {}
    for line in lines[1:]:
        record = json.loads(line)
        key = record.get("sentence_sha256")
        text = record.get("sentence_text")
        if not isinstance(key, str) or not isinstance(text, str) or sentence_hash(text) != key:
            raise ValueError("progress file contains an invalid sentence identity")
        if key in completed and completed[key].get("sentence_text") != text:
            raise ValueError("progress file contains a sentence hash collision")
        completed[key] = record
    return completed


def append_progress(path: Path, records: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the pinned Stage3 model on raw and normalized DEV_v2 forms.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--progress", type=Path, default=DEFAULT_PROGRESS)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--precision", choices=("auto", "float32", "bfloat16"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="Deterministic prefix for harness smoke checks only.")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("batch-size and optional limit must be positive")

    input_path = args.input.resolve()
    output_path = args.output.resolve()
    progress_path = args.progress.resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    prepared_manifest_path = input_path.with_suffix(".manifest.json")
    if not prepared_manifest_path.is_file():
        raise FileNotFoundError(f"prepared input manifest is missing: {prepared_manifest_path}")
    prepared_manifest_sha = sha256_file(prepared_manifest_path)
    prepared_manifest = json.loads(prepared_manifest_path.read_text(encoding="utf-8"))
    if prepared_manifest.get("dataset_sha256") != "f35e1a8bbcd5f6c83975ce522a641925f7b56b17b0461806a76043752326449a":
        raise ValueError("prepared input manifest does not bind the frozen Stage3 DEV_v2 dataset")
    if args.limit is None and prepared_manifest.get("full_dev_evaluation") is not True:
        raise ValueError("full inference requires full, untruncated Stage3 DEV_v2 prepared inputs")

    input_sha = sha256_file(input_path)
    if prepared_manifest.get("prepared_output_sha256") != input_sha:
        raise ValueError("prepared input bytes differ from the SHA recorded in its manifest")
    table = pq.read_table(
        input_path,
        columns=["pair_id", "source_text", "baseline_normalized", "candidate_normalized"],
    )
    rows = table.to_pylist()
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("prepared DEV input is empty")
    if len({row["pair_id"] for row in rows}) != len(rows):
        raise ValueError("prepared DEV pair_id values are missing or duplicated")

    sys.path.insert(0, str(NATIVE))
    from app.services.gec import GECService, _sanitize_predicted_labels
    from app.services.gec_checkpoint.segmentation import reassemble_sentences, segment_sentences
    from app.services.gec_checkpoint.tokenizer import tokenize_with_offsets
    import torch
    import transformers

    if transformers.__version__ != "5.22.1":
        raise RuntimeError(f"expected Transformers 5.22.1, found {transformers.__version__}")
    actual_device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    )
    if actual_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if checkpoint_path.name != "epoch_002.pt":
        raise ValueError("verified Stage3 checkpoint must be named epoch_002.pt")

    seed = 20261123
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    precision = args.precision
    if precision == "auto":
        precision = "bfloat16" if actual_device == "cuda" and torch.cuda.is_bf16_supported() else "float32"
    if precision == "bfloat16" and (actual_device != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("bfloat16 requires a CUDA device that supports BF16")

    asset_temp, encoder_snapshot, asset_manifest_sha = stage_encoder_snapshot()
    started = time.perf_counter()
    service = GECService(
        checkpoint_path=checkpoint_path,
        device=actual_device,
        lineage_dir=LINEAGE,
        encoder_snapshot_path=encoder_snapshot,
        encoder_asset_manifest_path=ASSETS / "asset_sha256.json",
    )
    if service.metadata.get("checkpoint_sha256") != CHECKPOINT_SHA256:
        raise ValueError("loaded Stage3 checkpoint hash differs from the frozen identity")
    if service.metadata.get("parent_lineage_verified") is not True:
        raise ValueError("Stage3 parent lineage was not verified")
    if service.metadata.get("run_id") != "stage3_train_v2_20261123T054508Z_6c3a645b" or service.metadata.get("selected_epoch") != 2:
        raise ValueError("loaded checkpoint has the wrong Stage3 run or epoch")

    unique_sentences: dict[str, tuple[str, ...]] = {}
    sentence_text_by_hash: dict[str, str] = {}
    row_layouts: dict[str, dict[str, tuple[list[str], list[str]]]] = {}
    fields = ("source_text", "baseline_normalized", "candidate_normalized")
    for row in rows:
        layouts = {}
        for field in fields:
            value = row[field]
            layout = segment_sentences(value)
            sentence_texts = [sentence.text for sentence in layout.sentences]
            layouts[field] = (sentence_texts, list(layout.gaps))
            for sentence_text in sentence_texts:
                if sentence_text not in unique_sentences:
                    unique_sentences[sentence_text] = tokenize_with_offsets(sentence_text).tokens
                    sentence_text_by_hash[sentence_hash(sentence_text)] = sentence_text
        row_layouts[row["pair_id"]] = layouts

    header = {
        "prepared_input_sha256": input_sha,
        "prepared_manifest_sha256": prepared_manifest_sha,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "model_revision": MODEL_REVISION,
        "device": actual_device,
        "precision": precision,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "seed": seed,
    }
    completed = read_progress(progress_path, header)
    for key, record in completed.items():
        expected_text = sentence_text_by_hash.get(key)
        if expected_text is None or expected_text != record["sentence_text"]:
            raise ValueError("progress file has a sentence absent from the current DEV inputs")

    remaining = [
        (sentence_hash(text), text, tokens)
        for text, tokens in unique_sentences.items()
        if tokens and sentence_hash(text) not in completed
    ]
    remaining.sort(key=lambda record: record[0])
    precision_dtype = torch.bfloat16 if precision == "bfloat16" else None
    chosen_batch_size = args.batch_size
    offset = 0
    while offset < len(remaining):
        batch_size = min(chosen_batch_size, len(remaining) - offset)
        batch = remaining[offset : offset + batch_size]
        try:
            context = (
                torch.autocast(device_type="cuda", dtype=precision_dtype)
                if actual_device == "cuda" and precision_dtype is not None
                else nullcontext()
            )
            with context:
                predictions = service.predictor.predict([tokens for _key, _text, tokens in batch], batch_size=batch_size)
            if len(predictions) != len(batch):
                raise RuntimeError("Stage3 predictor returned an unexpected result count")
            records = []
            for (key, text, _tokens), prediction in zip(batch, predictions):
                _labels, output, _rejected = _sanitize_predicted_labels(text, prediction.labels)
                records.append(
                    {
                        "sentence_sha256": key,
                        "sentence_text": text,
                        "output": output,
                        "error": None,
                    }
                )
            append_progress(progress_path, records)
            completed.update({record["sentence_sha256"]: record for record in records})
            offset += len(batch)
        except Exception as exc:
            is_oom = isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", RuntimeError)) or "out of memory" in str(exc).lower()
            if actual_device == "cuda" and is_oom and batch_size > 1:
                torch.cuda.empty_cache()
                chosen_batch_size = max(1, batch_size // 2)
                continue
            raise
        if offset % max(chosen_batch_size * 128, 1) == 0 or offset == len(remaining):
            print(f"Stage3 DEV unique sentences: {offset}/{len(remaining)}", flush=True)

    output_rows = []
    for row in rows:
        values = {"pair_id": row["pair_id"]}
        for field in fields:
            sentence_texts, gaps = row_layouts[row["pair_id"]][field]
            corrected = [
                completed[sentence_hash(sentence_text)]["output"]
                if tokenize_with_offsets(sentence_text).tokens
                else sentence_text
                for sentence_text in sentence_texts
            ]
            values[
                {
                    "source_text": "gec_only_output",
                    "baseline_normalized": "baseline_pipeline_output",
                    "candidate_normalized": "candidate_pipeline_output",
                }[field]
            ] = reassemble_sentences(corrected, tuple(gaps))
        output_rows.append(values)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(output_rows), output_path, compression="zstd")
    manifest = {
        "status": "STAGE3_DEV_INFERENCE_COMPLETE",
        "dataset_sha256": prepared_manifest["dataset_sha256"],
        "prepared_input_sha256": input_sha,
        "prepared_manifest_sha256": prepared_manifest_sha,
        "checkpoint_sha256": service.metadata["checkpoint_sha256"],
        "stage3_run_id": service.metadata["run_id"],
        "stage3_epoch": service.metadata["selected_epoch"],
        "parent_lineage_verified": service.metadata["parent_lineage_verified"],
        "model_revision": MODEL_REVISION,
        "encoder_asset_manifest_sha256": asset_manifest_sha,
        "rows": len(rows),
        "full_dev_evaluation": args.limit is None and prepared_manifest.get("full_dev_evaluation") is True,
        "target_text_loaded_by_inference": False,
        "unique_sentence_forms": len(unique_sentences),
        "modeled_sentence_forms": sum(bool(tokens) for tokens in unique_sentences.values()),
        "device": actual_device,
        "precision": precision,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "requested_batch_size": args.batch_size,
        "effective_batch_size": chosen_batch_size,
        "elapsed_seconds_including_load": round(time.perf_counter() - started, 3),
        "progress_path": str(progress_path),
        "predictions_path": str(output_path),
        "predictions_sha256": sha256_file(output_path),
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    asset_temp.cleanup()


if __name__ == "__main__":
    main()
