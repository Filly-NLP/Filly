"""Run one real GEC implementation for a bounded DEV_v2 parity comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


FILLY_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = FILLY_ROOT.parent
CHECKPOINT = Path.home() / "Downloads" / "epoch_002.pt"
EXPECTED_CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
EXPECTED_LABEL_VOCAB_SHA256 = "bdd25157621dbefc05b1f312c297222f0a5291bf913f5139927b74e466f7e747"
EXPECTED_MODEL_REVISION = "acb6b204dfb1afdd7476eae5da234cbcf8899846"
EXPECTED_RUN_ID = "stage3_train_v2_20261123T054508Z_6c3a645b"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pass_record(item: object) -> dict[str, object]:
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
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    input_payload = json.loads(args.input.read_text(encoding="utf-8"))
    if input_payload.get("status") != "SOURCE_ONLY_STAGE3_DEV_PARITY_INPUTS_PREPARED":
        raise ValueError("input manifest is not the prepared source-only DEV_v2 subset")
    examples = input_payload.get("examples")
    if not isinstance(examples, list) or len(examples) != 10:
        raise ValueError("expected exactly ten bounded DEV_v2 source inputs")
    actual_checkpoint_sha = sha256(CHECKPOINT)
    if actual_checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(f"canonical checkpoint SHA mismatch: {actual_checkpoint_sha}")

    if args.engine == "production":
        sys.path.insert(0, str(FILLY_ROOT / "backend"))
        from app.services.gec import GECService

        service = GECService(
            checkpoint_path=CHECKPOINT,
            device="cpu",
            checkpoint_profile="stage3_epoch2",
        )
    else:
        native_bundle = FILLY_ROOT / "reports/mock_defense_colab_eval_20261119/native"
        if str(native_bundle) not in sys.path:
            sys.path.insert(0, str(native_bundle))
        from app.services.gec import GECService

        model_revision = EXPECTED_MODEL_REVISION
        snapshot = (
            Path.home()
            / ".cache/huggingface/hub/models--jcblaise--roberta-tagalog-large/snapshots"
            / model_revision
        )
        asset_manifest = FILLY_ROOT / "reports/mock_defense_colab_eval_20261119/tokenizer_reference/asset_sha256.json"
        lineage = FILLY_ROOT / "reports/mock_defense_colab_eval_20261119/lineage"
        service = GECService(
            checkpoint_path=CHECKPOINT,
            lineage_dir=lineage,
            encoder_snapshot_path=snapshot,
            encoder_asset_manifest_path=asset_manifest,
            device="cpu",
        )

    metadata = dict(service.metadata)
    if metadata.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("loaded service metadata does not identify the canonical epoch_002.pt SHA")
    if metadata.get("run_id") != EXPECTED_RUN_ID:
        raise ValueError("loaded service metadata does not identify the canonical Stage 3 run")
    if metadata.get("label_vocab_sha256") != EXPECTED_LABEL_VOCAB_SHA256:
        raise ValueError("loaded service metadata has a different label vocabulary hash")
    if metadata.get("model_revision") != EXPECTED_MODEL_REVISION:
        raise ValueError("loaded service metadata has a different encoder revision")
    if len(service.label_vocab) != 1916:
        raise ValueError(f"expected 1,916 loaded labels, found {len(service.label_vocab)}")

    outputs = []
    for example in examples:
        text = str(example["normalized_text"])
        single = service.correct_iteratively(text, iterations=1)
        five = service.correct_iteratively(text, iterations=5)
        outputs.append({
            "pair_id": example["pair_id"],
            "source_is_errorful": example["is_errorful_source_stratum"],
            "normalized_input": text,
            "one_pass": {
                "corrected_text": single.corrected_text,
                "passes": [_pass_record(item) for item in single.passes],
            },
            "five_pass": {
                "corrected_text": five.corrected_text,
                "passes": [_pass_record(item) for item in five.passes],
            },
        })
    result = {
        "status": "REAL_STAGE3_GEC_PARITY_ENGINE_COMPLETE",
        "engine": args.engine,
        "checkpoint_path": str(CHECKPOINT),
        "checkpoint_sha256": actual_checkpoint_sha,
        "loaded_metadata": metadata,
        "loaded_label_count": len(service.label_vocab),
        "transformers_version": __import__("transformers").__version__,
        "torch_version": __import__("torch").__version__,
        "device": str(service.device),
        "source_dataset_sha256": input_payload["source_dataset_sha256"],
        "source_columns_read_for_sample": input_payload["source_columns_read"],
        "test_v2_accessed": False,
        "examples": outputs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": result["status"],
        "engine": args.engine,
        "examples": len(outputs),
        "device": result["device"],
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
