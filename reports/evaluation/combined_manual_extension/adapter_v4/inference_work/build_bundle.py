"""Build the model-facing Colab ZIP and detached, hash-pinned notebook."""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVALUATION_DIR = HERE.parent
INPUT_PATH = EVALUATION_DIR / "gec_inference_inputs.parquet"
ZIP_PATH = EVALUATION_DIR / "filly_gec_inference_only_bundle.zip"
NOTEBOOK_PATH = EVALUATION_DIR / "FILLY_GEC_INFERENCE_ONLY_v4.ipynb"
HASH_PATH = EVALUATION_DIR / "FILLY_GEC_INFERENCE_ONLY_v4.sha256"
CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
CHECKPOINT_DRIVE_PATH = (
    "MyDrive/FILLY_GEC/runs/stage3_train_v2/"
    "stage3_train_v2_20261123T054508Z_6c3a645b/training/"
    "stage3_train_v2_20261123T054508Z_6c3a645b/epoch_002.pt"
)
DRIVE_DIR = "MyDrive/FILLY_GEC/evaluation/combined_manual_extension/adapter_v4"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def file_manifest(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "bundle_file_manifest.json"
        and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }


def notebook(bundle_sha256: str, input_sha256: str) -> dict:
    cells = [
        {
            "cell_type": "markdown", "metadata": {},
            "source": [
                "# FILLY Stage 3 GEC Inference (adapter v3)\n",
                "\n",
                "This notebook verifies a frozen inference bundle and runs the pinned Stage 3 model on its four-column input. "
                "It writes only row-level predictions and an inference manifest.\n",
            ],
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": [
                "from google.colab import drive\n",
                "drive.mount('/content/drive')\n",
                "from pathlib import Path\n",
                "import hashlib, json, shutil, subprocess, sys, zipfile\n",
                f"DRIVE_DIR = Path('/content/drive/{DRIVE_DIR}')\n",
                "BUNDLE_ZIP = DRIVE_DIR / 'filly_gec_inference_only_bundle.zip'\n",
                "WORK = Path('/content/filly_gec_inference_only')\n",
                f"EXPECTED_BUNDLE_SHA256 = '{bundle_sha256}'\n",
                f"EXPECTED_INPUT_SHA256 = '{input_sha256}'\n",
                f"EXPECTED_CHECKPOINT_SHA256 = '{CHECKPOINT_SHA256}'\n",
                f"CHECKPOINT = Path('/content/drive/{CHECKPOINT_DRIVE_PATH}')\n",
                "OUTPUT = DRIVE_DIR / 'stage3_predictions.parquet'\n",
                "PREDICTION_MANIFEST = DRIVE_DIR / 'gec_inference_manifest.json'\n",
                "",
                "def sha256(path):\n",
                "    h = hashlib.sha256()\n",
                "    with path.open('rb') as f:\n",
                "        for block in iter(lambda: f.read(1024 * 1024), b''):\n",
                "            h.update(block)\n",
                "    return h.hexdigest()\n",
                "",
                "assert BUNDLE_ZIP.is_file(), f'Missing bundle: {BUNDLE_ZIP}'\n",
                "assert sha256(BUNDLE_ZIP) == EXPECTED_BUNDLE_SHA256, 'Bundle SHA-256 mismatch'\n",
                "if WORK.exists(): shutil.rmtree(WORK)\n",
                "WORK.mkdir(parents=True)\n",
                "with zipfile.ZipFile(BUNDLE_ZIP) as zf: zf.extractall(WORK)\n",
                "bundle_manifest = json.loads((WORK / 'bundle_file_manifest.json').read_text(encoding='utf-8'))\n",
                "assert bundle_manifest['checkpoint_sha256'] == EXPECTED_CHECKPOINT_SHA256\n",
                "for name, expected in bundle_manifest['files'].items():\n",
                "    path = WORK / name\n",
                "    assert path.is_file() and sha256(path) == expected, f'Bundle file mismatch: {name}'\n",
                "input_path = WORK / 'gec_inference_inputs.parquet'\n",
                "assert sha256(input_path) == EXPECTED_INPUT_SHA256, 'Inference input hash mismatch'\n",
                "assert CHECKPOINT.is_file() and sha256(CHECKPOINT) == EXPECTED_CHECKPOINT_SHA256, 'Stage 3 checkpoint mismatch'\n",
                "print('Bundle, input, and selected checkpoint hashes verified.')\n",
            ],
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": [
                "# Keep the Colab CUDA PyTorch runtime. Install only the remaining pinned dependencies.\n",
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', '-r', str(WORK / 'requirements.txt')])\n",
                "import torch\n",
                "assert torch.cuda.is_available(), 'A CUDA GPU runtime is required.'\n",
                "print('GPU:', torch.cuda.get_device_name(0))\n",
            ],
        },
        {
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": [
                "input_path = WORK / 'gec_inference_inputs.parquet'\n",
                "runner = WORK / 'runner.py'\n",
                "subprocess.check_call([sys.executable, str(runner), 'validate', '--input', str(input_path)])\n",
                "subprocess.check_call([\n",
                "    sys.executable, str(runner), 'infer',\n",
                "    '--input', str(input_path), '--checkpoint', str(CHECKPOINT),\n",
                "    '--output', str(OUTPUT), '--manifest', str(PREDICTION_MANIFEST),\n",
                "    '--lineage', str(WORK / 'lineage'),\n",
                "    '--tokenizer-assets', str(WORK / 'tokenizer_reference'),\n",
                "    '--batch-size', '32', '--precision', 'float32',\n",
                "])\n",
                "assert OUTPUT.is_file() and PREDICTION_MANIFEST.is_file()\n",
                "print('Predictions:', OUTPUT)\n",
                "print('Manifest:', PREDICTION_MANIFEST)\n",
            ],
        },
    ]
    return {
        "cells": cells,
        "metadata": {
            "colab": {"name": "FILLY_GEC_INFERENCE_ONLY_v4.ipynb", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Run after adaptation creates the inference input: {INPUT_PATH}")
    with tempfile.TemporaryDirectory(prefix="filly_gec_bundle_") as temp:
        stage = Path(temp)
        for name in ("runner.py", "requirements.txt", "README.md"):
            shutil.copy2(HERE / name, stage / name)
        shutil.copy2(INPUT_PATH, stage / INPUT_PATH.name)
        for name in ("native", "lineage", "tokenizer_reference"):
            shutil.copytree(HERE / name, stage / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        files = file_manifest(stage)
        manifest = {
            "schema_version": "filly-gec-inference-bundle-v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "stage3_run_id": "stage3_train_v2_20261123T054508Z_6c3a645b",
            "stage3_epoch": 2,
            "model_revision": "acb6b204dfb1afdd7476eae5da234cbcf8899846",
            "inference_input_file": INPUT_PATH.name,
            "inference_input_sha256": digest(INPUT_PATH),
            "inference_input_rows": None,
            "files": files,
        }
        try:
            import pyarrow.parquet as pq
            manifest["inference_input_rows"] = pq.read_table(INPUT_PATH).num_rows
        except ImportError:
            pass
        (stage / "bundle_file_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        if ZIP_PATH.exists():
            raise FileExistsError(f"Refusing to overwrite existing package: {ZIP_PATH}")
        with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(stage).as_posix())
    bundle_hash = digest(ZIP_PATH)
    if NOTEBOOK_PATH.exists() or HASH_PATH.exists():
        raise FileExistsError("Refusing to overwrite an existing detached notebook or hash file")
    NOTEBOOK_PATH.write_text(json.dumps(notebook(bundle_hash, digest(INPUT_PATH)), ensure_ascii=False, indent=2), encoding="utf-8")
    HASH_PATH.write_text(f"{bundle_hash}  {ZIP_PATH.name}\n", encoding="ascii")
    print(json.dumps({"bundle": str(ZIP_PATH), "bundle_sha256": bundle_hash,
                      "notebook": str(NOTEBOOK_PATH), "input_sha256": digest(INPUT_PATH),
                      "input_rows": manifest["inference_input_rows"]}, indent=2))


if __name__ == "__main__":
    main()
