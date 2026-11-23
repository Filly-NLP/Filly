"""Package the frozen candidate outputs with Stage 3 Colab-only inference."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE = HERE / "colab_bundle_src"
OUT = REPO / "reports" / "normalizer_tuning" / "challenge_8199_tuning"
OLD_BUNDLE = REPO / "reports" / "mock_defense_colab_eval_20261119"
OLD_INFERENCE = Path(r"C:\Users\admin\Downloads\mock_defense_inference_outputs_8199.parquet")
OLD_MANIFEST = Path(r"C:\Users\admin\Downloads\inference_manifest.json")
PREPARED = OLD_BUNDLE / "input" / "normalizer_outputs.parquet"
CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
OLD_INFERENCE_SHA256 = "1db04d7a21a4b745dcb19a94944d2a4efd91b64562347088cf08326f98be0c54"
OLD_MANIFEST_SHA256 = "f37812a04c513d08d28b91d828018ad400a304a7051c03e8e5d41a708dc6cfe4"
CHALLENGE_SHA256 = "29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def notebook(expected_bundle_sha: str | None):
    expected = "None" if expected_bundle_sha is None else repr(expected_bundle_sha)
    template_notice = ("This bundled copy prompts for the published ZIP SHA from the `.sha256` sidecar. The detached companion notebook pins that digest automatically.\n" if expected_bundle_sha is None else "This companion notebook pins the full bundle ZIP SHA and verifies the archive before use.\n")
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# FILLY 8,199-row local-normalizer tuning\n", "\n",
            "**PRELIMINARY_SYNTHETIC_TUNING.** This synthetic challenge is used for candidate selection; these metrics are not untouched held-out results. Final sealed TEST_v2 remains untouched.\n", "\n",
            template_notice, "\n",
            "## REQUIRED\n", "\n", "1. `filly_normalizer_8199_gec_only_colab_bundle.zip`\n", "2. `epoch_002.pt` (SHA-256 `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`)\n", "\n",
            "Place the bundle at `MyDrive/FILLY_GEC/normalizer_tuning_8199/filly_normalizer_8199_gec_only_colab_bundle.zip`. Keep `epoch_002.pt` at its canonical Stage 3 run path under `MyDrive/FILLY_GEC/runs/stage3_train_v2/`.\n", "\n",
            "All candidate normalized inputs are already frozen in the bundle. This notebook does not run the normalizer. It only runs Stage 3 GEC, scores from the original noisy source, compares candidates, and saves outputs to Drive.\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "# Keep Colab's CUDA-enabled torch wheel; install only the pinned runtime dependencies.\n",
            "%pip install -q 'transformers==5.22.1' 'huggingface_hub==1.31.0' 'pyarrow==26.0.1' 'numpy==2.2.6'\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "from google.colab import drive\n", "drive.mount('/content/drive')\n", "\n",
            "from pathlib import Path, PurePosixPath\n", "import hashlib, json, shutil, subprocess, sys, zipfile\n", "\n",
            "DRIVE_ROOT = Path('/content/drive/MyDrive/FILLY_GEC/normalizer_tuning_8199')\n",
            "BUNDLE_ZIP = DRIVE_ROOT / 'filly_normalizer_8199_gec_only_colab_bundle.zip'\n",
            "CHECKPOINT = Path('/content/drive/MyDrive/FILLY_GEC/runs/stage3_train_v2/stage3_train_v2_20261123T054508Z_6c3a645b/training/stage3_train_v2_20261123T054508Z_6c3a645b/epoch_002.pt')\n",
            "OUTPUT_DRIVE = DRIVE_ROOT / 'results'\n", "WORK = Path('/content/filly_normalizer_tuning')\n",
            f"EXPECTED_BUNDLE_SHA256 = {expected}\n",
            "EXPECTED_CHECKPOINT_SHA256 = '90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449'\n",
            "EXPECTED_CANDIDATE_SHA256 = None  # verified against the bundled candidate manifest\n",
            "def file_sha(path):\n",
            "    h = hashlib.sha256()\n",
            "    with open(path, 'rb') as stream:\n",
            "        for block in iter(lambda: stream.read(1024*1024), b''):\n",
            "            h.update(block)\n",
            "    return h.hexdigest()\n",
            "assert BUNDLE_ZIP.is_file(), f'Missing required bundle: {BUNDLE_ZIP}'\n",
            "assert CHECKPOINT.is_file(), f'Missing required checkpoint: {CHECKPOINT}'\n",
            "actual_bundle_sha = file_sha(BUNDLE_ZIP)\n",
            "print('Bundle ZIP SHA-256:', actual_bundle_sha)\n",
            "def verify_bundle_sha(actual_sha256, expected_sha256):\n",
            "    import hmac, re\n",
            "    expected = expected_sha256\n",
            "    if expected is None:\n        expected = input('Paste the published bundle ZIP SHA-256 from its .sha256 sidecar: ')\n",
            "    if not isinstance(expected, str) or re.fullmatch(r'[0-9a-fA-F]{64}', expected.strip()) is None:\n        raise ValueError('bundle SHA-256 must be exactly 64 hexadecimal characters')\n",
            "    expected = expected.strip().lower()\n",
            "    if not hmac.compare_digest(actual_sha256.lower(), expected):\n        raise ValueError(f'bundle SHA-256 mismatch: expected {expected}, found {actual_sha256}')\n",
            "    return expected\n",
            "verified_bundle_sha = verify_bundle_sha(actual_bundle_sha, EXPECTED_BUNDLE_SHA256)\n",
            "assert file_sha(CHECKPOINT) == EXPECTED_CHECKPOINT_SHA256, 'Stage 3 checkpoint SHA-256 mismatch'\n",
            "with zipfile.ZipFile(BUNDLE_ZIP) as archive:\n",
            "    assert archive.testzip() is None, 'ZIP CRC check failed'\n",
            "    names = archive.namelist()\n",
            "    assert all(not PurePosixPath(name).is_absolute() and '..' not in PurePosixPath(name).parts for name in names), 'unsafe ZIP member path'\n",
            "    bundle_manifest = json.loads(archive.read('bundle_file_manifest.json'))\n",
            "    listed = {item['path'] for item in bundle_manifest['bundle_files']}\n",
            "    assert set(names) == listed | {'bundle_file_manifest.json'}, 'ZIP members differ from bundle manifest'\n",
            "    for item in bundle_manifest['bundle_files']:\n",
            "        member_bytes = archive.read(item['path'])\n",
            "        assert len(member_bytes) == item['bytes'], f\"Bundle member size mismatch: {item['path']}\"\n",
            "        assert hashlib.sha256(member_bytes).hexdigest() == item['sha256'], f\"Bundle member SHA mismatch: {item['path']}\"\n",
            "    assert bundle_manifest['candidate_artifact_sha256'] == hashlib.sha256(archive.read('candidate_normalizer_inputs.parquet')).hexdigest()\n",
            "    if EXPECTED_CANDIDATE_SHA256 is not None:\n        assert hashlib.sha256(archive.read('candidate_normalizer_inputs.parquet')).hexdigest() == EXPECTED_CANDIDATE_SHA256\n",
            "    assert hashlib.sha256(archive.read('prepared_challenge.parquet')).hexdigest() == '29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f'\n",
            "    assert hashlib.sha256(archive.read('old_inference_outputs.parquet')).hexdigest() == '1db04d7a21a4b745dcb19a94944d2a4efd91b64562347088cf08326f98be0c54'\n",
            "    assert hashlib.sha256(archive.read('old_inference_manifest.json')).hexdigest() == 'f37812a04c513d08d28b91d828018ad400a304a7051c03e8e5d41a708dc6cfe4'\n",
            "print('Candidate, challenge, historical inference, and bundle member hashes verified.')\n", "\n",
            "assert WORK.resolve().parent == Path('/content').resolve() and WORK.name == 'filly_normalizer_tuning', 'unexpected work directory; refusing stale extraction cleanup'\n",
            "if WORK.exists():\n    shutil.rmtree(WORK)\n",
            "WORK.mkdir(parents=True, exist_ok=True)\n",
            "with zipfile.ZipFile(BUNDLE_ZIP) as archive:\n    archive.extractall(WORK)\n",
            "import torch, transformers, pyarrow, numpy\n",
            "print('torch:', torch.__version__)\nprint('transformers:', transformers.__version__)\nprint('pyarrow:', pyarrow.__version__)\nprint('numpy:', numpy.__version__)\n",
            "print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')\n",
            "print('bf16 support:', torch.cuda.is_available() and torch.cuda.is_bf16_supported())\n",
            "from packaging.version import Version\n",
            "assert Version(torch.__version__.split('+')[0]) >= Version('2.6'), 'Stage 3 checkpoint loading requires Colab torch >=2.6'\n",
            "assert transformers.__version__ == '5.22.1'\n",
            "assert pyarrow.__version__ == '26.0.1'\n",
            "assert numpy.__version__ == '2.2.6'\n",
            "assert torch.cuda.is_available(), 'Select a Colab GPU runtime before inference'\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "# Fetch the encoder assets at the pinned revision; the runner verifies every asset hash.\n",
            "from huggingface_hub import snapshot_download\n",
            "MODEL_REVISION = 'acb6b204dfb1afdd7476eae5da234cbcf8899846'\n",
            "snapshot = snapshot_download(repo_id='jcblaise/roberta-tagalog-large', revision=MODEL_REVISION, allow_patterns=['config.json','tokenizer_config.json','special_tokens_map.json','tokenizer.json','vocab.json','merges.txt'])\n",
            "print('Pinned encoder snapshot:', snapshot)\n", "\n",
            "prepared = WORK / 'prepared_challenge.parquet'\n",
            "candidates = WORK / 'candidate_normalizer_inputs.parquet'\n",
            "candidate_manifest = WORK / 'candidate_normalizer_manifest.json'\n",
            "old_inference = WORK / 'old_inference_outputs.parquet'\n",
            "old_manifest = WORK / 'old_inference_manifest.json'\n",
            "runner = WORK / 'inference_runner.py'\n",
            "common = [sys.executable, str(runner), 'validate', '--candidates', str(candidates), '--candidate-manifest', str(candidate_manifest), '--prepared', str(prepared), '--old-inference', str(old_inference), '--old-manifest', str(old_manifest)]\n",
            "subprocess.run(common, check=True)\n",
            "print('Candidate loader validated. No normalizer code was imported.')\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "# Load Stage 3 once. Inference consumes candidate_normalizer_output directly.\n",
            "candidate_outputs = OUTPUT_DRIVE / 'candidate_gec_outputs.parquet'\n",
            "inference_manifest = OUTPUT_DRIVE / 'candidate_gec_inference_manifest.json'\n",
            "progress = OUTPUT_DRIVE / 'candidate_gec_progress.jsonl'\n",
            "OUTPUT_DRIVE.mkdir(parents=True, exist_ok=True)\n",
            "snapshot_args = ['--encoder-snapshot-path', snapshot, '--encoder-asset-manifest-path', str(WORK / 'tokenizer_reference' / 'asset_sha256.json')]\n",
            "infer_cmd = [sys.executable, str(runner), 'infer', '--candidates', str(candidates), '--candidate-manifest', str(candidate_manifest), '--prepared', str(prepared), '--old-inference', str(old_inference), '--old-manifest', str(old_manifest), '--checkpoint', str(CHECKPOINT), *snapshot_args, '--output', str(candidate_outputs), '--progress', str(progress), '--manifest', str(inference_manifest), '--batch-size', '64', '--precision', 'auto']\n",
            "subprocess.run(infer_cmd, check=True)\n",
            "infer_manifest = json.loads(inference_manifest.read_text(encoding='utf-8'))\n",
            "print('unique candidate strings:', infer_manifest['unique_normalized_input_strings'])\n",
            "print('exact historical prediction reuse rows:', infer_manifest['historically_reused_candidate_rows'])\n",
            "print('candidate rows requiring Stage 3:', infer_manifest['candidate_rows_requiring_stage3'])\n",
            "print('deduplication savings:', infer_manifest['deduplication_savings_candidate_input_strings'])\n",
            "print('Stage 3 forward sentence inputs:', infer_manifest['stage3_forward_sentence_inputs'])\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "# Score every final candidate output from the original noisy source.\n",
            "scorer_path = WORK / 'filly_gec' / 'evaluation' / 'edit_metrics.py'\n",
            "scorer_sha = file_sha(scorer_path)\n",
            "score_cmd = [sys.executable, str(WORK / 'common_source_scorer.py'), '--prepared', str(prepared), '--old-inference', str(old_inference), '--old-manifest', str(old_manifest), '--candidate-outputs', str(candidate_outputs), '--expected-candidate-outputs-sha256', infer_manifest['output_sha256'], '--scorer-sha256', scorer_sha, '--checkpoint-sha256', EXPECTED_CHECKPOINT_SHA256, '--output-dir', str(OUTPUT_DRIVE), '--bootstrap-reps', '2000', '--seed', '20261123']\n",
            "subprocess.run(score_cmd, check=True)\n",
            "summary = json.loads((OUTPUT_DRIVE / 'normalizer_8199_tuning_summary.json').read_text(encoding='utf-8'))\n",
            "print('Winner:', summary['selection_rule']['winner'])\n",
            "print('Metrics:', json.dumps(summary['winner_metrics'], indent=2))\n",
            "print('TUNING-SET DIAGNOSTICS written to:', OUTPUT_DRIVE)\n",
            "print('PRELIMINARY_SYNTHETIC_TUNING')\n",
            "print('Predicted aligned-tag analysis supported:', infer_manifest['aligned_tag_analysis_supported'])\n",
            "print('Tag analysis note:', infer_manifest['tag_analysis_note'])\n",
            "print('The notebook does NOT run the normalizer. Candidate normalized inputs were generated locally and frozen before bundling.')\n",
            "print('Colab performed Stage 3 GEC inference and common-source scoring only.')\n"]},
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
             "language_info": {"name": "python", "version": "3.10"}}, "nbformat": 4, "nbformat_minor": 5}


def write_notebook(path: Path, expected: str | None):
    path.write_text(json.dumps(notebook(expected), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def copy_tree_contents(source: Path, stage: Path, relative: str):
    target = stage / relative
    shutil.copytree(source, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def build(candidate_path: Path, candidate_manifest_path: Path):
    if not candidate_path.is_file() or not candidate_manifest_path.is_file():
        raise FileNotFoundError("local frozen candidate Parquet and manifest must exist before packaging")
    if sha256(PREPARED) != CHALLENGE_SHA256:
        raise ValueError("prepared challenge SHA-256 does not match known frozen input")
    if sha256(OLD_INFERENCE) != OLD_INFERENCE_SHA256 or sha256(OLD_MANIFEST) != OLD_MANIFEST_SHA256:
        raise ValueError("historical inference artifact or manifest SHA-256 mismatch")
    candidate_manifest = json.loads(candidate_manifest_path.read_text(encoding="utf-8"))
    if candidate_manifest.get("candidate_output_sha256", candidate_manifest.get("candidate_artifact_sha256")) != sha256(candidate_path):
        raise ValueError("candidate Parquet SHA does not match its local manifest")

    OUT.mkdir(parents=True, exist_ok=True)
    stage = OUT / "bundle_contents"
    if stage.exists():
        # The target is a task-owned output directory inside challenge_8199_tuning.
        resolved = stage.resolve()
        if OUT.resolve() not in resolved.parents:
            raise ValueError("refusing to replace a staging path outside the tuning bundle output")
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    shutil.copy2(candidate_path, stage / "candidate_normalizer_inputs.parquet")
    shutil.copy2(candidate_manifest_path, stage / "candidate_normalizer_manifest.json")
    shutil.copy2(PREPARED, stage / "prepared_challenge.parquet")
    shutil.copy2(OLD_INFERENCE, stage / "old_inference_outputs.parquet")
    shutil.copy2(OLD_MANIFEST, stage / "old_inference_manifest.json")
    for name in ("inference_runner.py", "common_source_scorer.py", "bundle_integrity.py", "requirements.txt", "README.md"):
        shutil.copy2(SOURCE / name, stage / name)
    shutil.copytree(SOURCE / "tests", stage / "tests", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    diagnostics = OUT / "local_diagnostics"
    diagnostics.mkdir(exist_ok=True)
    for filename in ("candidate_normalizer_change_counts.csv", "candidate_token_length_summary.csv", "candidate_normalizer_generation_summary.md"):
        source_diagnostic = OUT / filename
        if source_diagnostic.is_file():
            shutil.copy2(source_diagnostic, diagnostics / filename)
    copy_tree_contents(OLD_BUNDLE / "native", stage, "native")
    copy_tree_contents(OLD_BUNDLE / "tokenizer_reference", stage, "tokenizer_reference")
    copy_tree_contents(OLD_BUNDLE / "lineage", stage, "lineage")
    scorer_source = REPO.parent / "Grammar-Error-Correction" / "src" / "filly_gec"
    for rel in ("__init__.py", "evaluation/edit_metrics.py", "tagging/tokenizer.py"):
        destination = stage / "filly_gec" / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(scorer_source / rel, destination)
    for rel in ("evaluation", "tagging"):
        (stage / "filly_gec" / rel / "__init__.py").write_text('"""Minimal canonical scorer package."""\n', encoding="utf-8")
    (stage / "filly_gec" / "__init__.py").write_text('"""FILLY scorer namespace."""\n', encoding="utf-8")
    write_notebook(stage / "FILLY_NORMALIZER_8199_TUNING.ipynb", None)

    provenance = {
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
        "candidate_artifact_sha256": sha256(stage / "candidate_normalizer_inputs.parquet"),
        "candidate_manifest_sha256": sha256(stage / "candidate_normalizer_manifest.json"),
        "prepared_challenge_sha256": CHALLENGE_SHA256,
        "historical_inference_sha256": OLD_INFERENCE_SHA256,
        "historical_inference_manifest_sha256": OLD_MANIFEST_SHA256,
        "checkpoint_sha256_expected": CHECKPOINT_SHA256,
        "checkpoint_run_id": "stage3_train_v2_20261123T054508Z_6c3a645b",
        "checkpoint_epoch": 2,
        "canonical_scorer_sha256": sha256(stage / "filly_gec" / "evaluation" / "edit_metrics.py"),
        "canonical_tokenizer_sha256": sha256(stage / "filly_gec" / "tagging" / "tokenizer.py"),
        "encoder_asset_manifest_sha256": sha256(stage / "tokenizer_reference" / "asset_sha256.json"),
        "colab_normalizer_invocation": False,
        "colab_uses_candidate_normalizer_output_directly": True,
        "common_source_field": "non_normalized_input",
        "common_target_field": "grammar_target",
        "test_v2_accessed": False,
    }
    (stage / "provenance_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    files = []
    for path in sorted(p for p in stage.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"):
        rel = path.relative_to(stage).as_posix()
        files.append({"path": rel, "bytes": path.stat().st_size, "sha256": sha256(path)})
    manifest = {
        "bundle_status": "PREPARED_FOR_COLAB_CANDIDATE_INFERENCE",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
        "normalizer_generation_location": "local only; no normalizer code or execution path in Colab",
        "candidate_artifact": "candidate_normalizer_inputs.parquet",
        "candidate_artifact_sha256": sha256(stage / "candidate_normalizer_inputs.parquet"),
        "candidate_manifest_sha256": sha256(stage / "candidate_normalizer_manifest.json"),
        "candidate_rows_long_form": True, "prepared_challenge_sha256": CHALLENGE_SHA256,
        "old_inference_sha256": OLD_INFERENCE_SHA256, "old_inference_manifest_sha256": OLD_MANIFEST_SHA256,
        "checkpoint_sha256_expected": CHECKPOINT_SHA256,
        "scorer_sha256": sha256(stage / "filly_gec" / "evaluation" / "edit_metrics.py"),
        "bundle_files": files,
    }
    (stage / "bundle_file_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    archive = OUT / "filly_normalizer_8199_gec_only_colab_bundle.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as output_zip:
        for path in sorted(p for p in stage.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"):
            rel = path.relative_to(stage).as_posix()
            info = zipfile.ZipInfo(rel, date_time=(2026, 11, 23, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            output_zip.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    archive_sha = sha256(archive)
    sidecar = OUT / "filly_normalizer_8199_gec_only_colab_bundle.zip.sha256"
    sidecar.write_text(f"{archive_sha}  {archive.name}\n", encoding="ascii")
    # The runnable companion notebook pins the exact completed ZIP SHA. The ZIP
    # contains a self-contained notebook template that validates every member.
    companion = OUT / "FILLY_NORMALIZER_8199_TUNING.ipynb"
    write_notebook(companion, archive_sha)
    result = {"status": "BUNDLE_BUILT", "archive": str(archive), "archive_sha256": archive_sha,
              "archive_bytes": archive.stat().st_size, "notebook": str(companion),
              "notebook_sha256": sha256(companion), "candidate_artifact_sha256": sha256(candidate_path),
              "file_count": len(files) + 1, "checkpoint_sha256_required": CHECKPOINT_SHA256,
              "candidate_manifest": str(candidate_manifest_path)}
    (OUT / "bundle_build_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=OUT / "candidate_normalizer_inputs.parquet")
    parser.add_argument("--candidate-manifest", type=Path, default=OUT / "candidate_normalizer_manifest.json")
    args = parser.parse_args()
    print(json.dumps(build(args.candidates, args.candidate_manifest), indent=2))


if __name__ == "__main__":
    main()
