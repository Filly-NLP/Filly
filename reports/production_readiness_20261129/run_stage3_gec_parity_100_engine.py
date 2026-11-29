"""Run one real GEC engine over the deterministic 100-row DEV_v2 sample."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FILLY_ROOT = HERE.parents[1]
CHECKPOINT = Path.home() / "Downloads" / "epoch_002.pt"
EXPECTED_CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
EXPECTED_LABEL_VOCAB_SHA256 = "bdd25157621dbefc05b1f312c297222f0a5291bf913f5139927b74e466f7e747"
EXPECTED_MODEL_REVISION = "acb6b204dfb1afdd7476eae5da234cbcf8899846"
EXPECTED_RUN_ID = "stage3_train_v2_20261123T054508Z_6c3a645b"
OVERLAY = Path(os.environ.get("TEMP", str(Path.home() / "AppData/Local/Temp"))) / "filly_transformers_5_22_1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pass_record(item: object) -> dict[str, object]:
    return {
        "iteration": item.iteration,
        "input_text": item.input_text,
        "output_text": item.output_text,
        "input_tokens": list(item.input_tokens),
        "output_tokens": list(item.output_tokens),
        "labels": list(item.labels),
        "model_invoked": item.model_invoked,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("production", "canonical"), required=True)
    parser.add_argument("--input", type=Path, default=HERE / "stage3_dev_gec_parity_100_inputs.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(OVERLAY))
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    if payload.get("status") != "SOURCE_ONLY_STAGE3_DEV_PARITY_100_PREPARED" or payload.get("test_v2_accessed") is not False:
        raise ValueError("Input receipt is not the authorized source-only DEV_v2 sample")
    examples = payload.get("examples")
    if not isinstance(examples, list) or len(examples) != 100:
        raise ValueError("Expected exactly 100 source inputs")
    actual_sha = sha256(CHECKPOINT)
    if actual_sha != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(f"Canonical checkpoint SHA mismatch: {actual_sha}")

    if args.engine == "production":
        sys.path.insert(0, str(FILLY_ROOT / "backend"))
        from app.services.gec import GECService
        service = GECService(checkpoint_path=CHECKPOINT, device="cpu", checkpoint_profile="stage3_epoch2")
    else:
        native = FILLY_ROOT / "reports/mock_defense_colab_eval_20261119/native"
        sys.path.insert(0, str(native))
        from app.services.gec import GECService
        snapshot = Path.home() / ".cache/huggingface/hub/models--jcblaise--roberta-tagalog-large/snapshots" / EXPECTED_MODEL_REVISION
        asset_manifest = FILLY_ROOT / "reports/mock_defense_colab_eval_20261119/tokenizer_reference/asset_sha256.json"
        lineage = FILLY_ROOT / "reports/mock_defense_colab_eval_20261119/lineage"
        service = GECService(checkpoint_path=CHECKPOINT, lineage_dir=lineage, encoder_snapshot_path=snapshot,
                             encoder_asset_manifest_path=asset_manifest, device="cpu")

    metadata = dict(service.metadata)
    checks = {
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "run_id": EXPECTED_RUN_ID,
        "label_vocab_sha256": EXPECTED_LABEL_VOCAB_SHA256,
        "model_revision": EXPECTED_MODEL_REVISION,
    }
    for key, expected in checks.items():
        if metadata.get(key) != expected:
            raise ValueError(f"Loaded service {key} mismatch: {metadata.get(key)!r}")
    if len(service.label_vocab) != 1916:
        raise ValueError(f"Expected 1,916 labels, found {len(service.label_vocab)}")

    results = []
    for i, example in enumerate(examples, start=1):
        text = str(example["raw_text"])
        result = service.correct_iteratively(text, iterations=1)
        results.append({
            "pair_id": example["pair_id"],
            "source_is_errorful": example["source_is_errorful"],
            "input_text": text,
            "corrected_text": result.corrected_text,
            "iterations": result.iterations,
            "passes": [pass_record(item) for item in result.passes],
        })
        if i % 10 == 0:
            print(f"{args.engine}: inferred {i}/100", flush=True)

    output = {
        "status": "REAL_STAGE3_GEC_PARITY_100_ENGINE_COMPLETE",
        "engine": args.engine,
        "iteration_policy": "fixed one pass per nonempty input; no convergence stop",
        "checkpoint_path": str(CHECKPOINT),
        "checkpoint_sha256": actual_sha,
        "loaded_metadata": metadata,
        "loaded_label_count": len(service.label_vocab),
        "transformers_version": __import__("transformers").__version__,
        "torch_version": __import__("torch").__version__,
        "device": str(service.device),
        "source_dataset_sha256": payload["source_dataset_sha256"],
        "source_columns_read": payload["source_columns_read"],
        "test_v2_accessed": False,
        "examples": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": output["status"], "engine": args.engine, "rows": len(results), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
