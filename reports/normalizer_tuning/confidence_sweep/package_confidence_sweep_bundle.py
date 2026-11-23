"""Build a deterministic GPU-only Colab bundle for frozen confidence candidates."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SOURCE = HERE / "colab_bundle_src"
PREPARED = REPO / "reports/mock_defense_colab_eval_20261119/input/normalizer_outputs.parquet"
OLD = REPO / "reports/normalizer_tuning/challenge_8199_tuning/bundle_contents"
PREVIOUS = REPO / "reports/normalizer_tuning/challenge_8199_tuning/colab_results_analysis/results"
PREVIOUS_CANDIDATES = REPO / "reports/normalizer_tuning/challenge_8199_tuning"
CHECKPOINT = Path(r"C:\Users\admin\Downloads\epoch_002.pt")
CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
CHALLENGE_SHA256 = "29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f"
PRIOR_OUTPUT_SHA256 = "1ffbf51096560a36c79609bea65eac04bef8ed0719bd91b3421be438085bd42b"
PRIOR_OUTPUT_MANIFEST_SHA256 = "8228cec38c9314574f56b4a9ae4df4523a4b9fa2165caa19a0f7a67091bf4ac7"
PRIOR_CANDIDATE_SHA256 = "99a92c4a1199ed496cda7559c0e5f9adaaf2ac460cd576a9cf17d1bc26b147db"
PRIOR_CANDIDATE_MANIFEST_SHA256 = "e7772ba61032f5f29f4796b33672284afef00ac2e184f615c7e2861e9d090ca5"
MODEL_REVISION = "acb6b204dfb1afdd7476eae5da234cbcf8899846"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_json(value) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def companion_notebook(bundle_sha256: str):
    bundle_name = f"filly_normalizer_confidence_sweep_8199_{bundle_sha256[:12]}_bundle.zip"
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# FILLY confidence and abstention sweep\n", "\n",
            "**PRELIMINARY_SYNTHETIC_TUNING.** This 8,199-row synthetic challenge is used for tuning and candidate selection. It is not confirmatory evaluation.\n", "\n",
            "Upload this ZIP and the definitive `epoch_002.pt` checkpoint. The ZIP contains frozen normalized strings and a GPU-only Stage 3 runner; it does not contain or execute the normalizer. The runner validates and reuses exact prior predictions, then deduplicates unresolved sentence inputs.\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "%pip install -q 'transformers==5.22.1' 'huggingface_hub==1.31.0' 'pyarrow==26.0.1' 'numpy==2.2.6'\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "from google.colab import drive\n", "drive.mount('/content/drive')\n", "\n",
            "from pathlib import Path, PurePosixPath\n", "import hashlib, json, shutil, subprocess, sys, tempfile, zipfile\n", "from packaging.version import Version\n", "import torch, transformers, pyarrow, numpy\n", "\n",
            "DRIVE_ROOT = Path('/content/drive/MyDrive/FILLY_GEC/normalizer_confidence_sweep_8199')\n",
            f"BUNDLE_ZIP = DRIVE_ROOT / {bundle_name!r}\n",
            "CHECKPOINT = Path('/content/drive/MyDrive/FILLY_GEC/runs/stage3_train_v2/stage3_train_v2_20261123T054508Z_6c3a645b/training/stage3_train_v2_20261123T054508Z_6c3a645b/epoch_002.pt')\n",
            "OUTPUT_DRIVE_ROOT = DRIVE_ROOT / 'results'\n", "WORK = Path(tempfile.mkdtemp(prefix='filly_normalizer_confidence_sweep_8199_'))\n",
            f"EXPECTED_BUNDLE_SHA256 = {bundle_sha256!r}\n",
            f"EXPECTED_CHECKPOINT_SHA256 = {CHECKPOINT_SHA256!r}\n",
            "def file_sha(path):\n",
            "    h = hashlib.sha256()\n",
            "    with open(path, 'rb') as stream:\n",
            "        for block in iter(lambda: stream.read(1024 * 1024), b''):\n",
            "            h.update(block)\n",
            "    return h.hexdigest()\n",
            "assert torch.cuda.is_available(), 'Select a Colab GPU runtime before continuing'\n",
            "assert torch.cuda.is_bf16_supported(), 'The validated reusable predictions require a BF16 capable Colab GPU'\n",
            "assert Version(torch.__version__.split('+')[0]) >= Version('2.6'), 'Stage 3 checkpoint loading requires torch >= 2.6'\n",
            "assert transformers.__version__ == '5.22.1'\n",
            "assert pyarrow.__version__ == '26.0.1'\n",
            "assert numpy.__version__ == '2.2.6'\n",
            "assert BUNDLE_ZIP.is_file(), f'Missing bundle ZIP: {BUNDLE_ZIP}'\n",
            "assert CHECKPOINT.is_file(), f'Missing checkpoint: {CHECKPOINT}'\n",
            "assert file_sha(BUNDLE_ZIP) == EXPECTED_BUNDLE_SHA256, 'Bundle ZIP SHA-256 mismatch'\n",
            "assert file_sha(CHECKPOINT) == EXPECTED_CHECKPOINT_SHA256, 'Stage 3 checkpoint SHA-256 mismatch'\n",
            "with zipfile.ZipFile(BUNDLE_ZIP) as archive:\n",
            "    assert archive.testzip() is None, 'ZIP CRC check failed'\n",
            "    names = archive.namelist()\n",
            "    assert all(not PurePosixPath(name).is_absolute() and '..' not in PurePosixPath(name).parts for name in names), 'unsafe ZIP member path'\n",
            "    manifest = json.loads(archive.read('bundle_file_manifest.json'))\n",
            "    listed = {item['path'] for item in manifest['bundle_files']}\n",
            "    assert set(names) == listed | {'bundle_file_manifest.json'}, 'ZIP members differ from manifest'\n",
            "    for item in manifest['bundle_files']:\n",
            "        blob = archive.read(item['path'])\n",
            "        assert len(blob) == item['bytes'] and hashlib.sha256(blob).hexdigest() == item['sha256'], f\"Bundle member mismatch: {item['path']}\"\n",
            "    archive.extractall(WORK)\n",
            "OUTPUT_DRIVE = OUTPUT_DRIVE_ROOT / manifest['candidate_artifact_sha256'][:12]\n",
            "assert not OUTPUT_DRIVE.exists(), f'Result folder already exists; choose a fresh result suffix: {OUTPUT_DRIVE}'\n",
            "from huggingface_hub import snapshot_download\n",
            f"MODEL_REVISION = {MODEL_REVISION!r}\n",
            "snapshot = snapshot_download(repo_id='jcblaise/roberta-tagalog-large', revision=MODEL_REVISION, allow_patterns=['config.json','tokenizer_config.json','special_tokens_map.json','tokenizer.json','vocab.json','merges.txt'])\n",
            "print('GPU:', torch.cuda.get_device_name(0), 'BF16:', torch.cuda.is_bf16_supported())\n",
        ]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "runner = WORK / 'inference_runner.py'\n",
            "common = [sys.executable, str(runner), 'validate', '--candidates', str(WORK / 'candidate_normalizer_inputs.parquet'), '--candidate-manifest', str(WORK / 'candidate_normalizer_manifest.json'), '--prepared', str(WORK / 'prepared_challenge.parquet'), '--old-inference', str(WORK / 'old_inference_outputs.parquet'), '--old-manifest', str(WORK / 'old_inference_manifest.json'), '--prior-candidate-outputs', str(WORK / 'prior_candidate_gec_outputs.parquet'), '--prior-candidate-output-manifest', str(WORK / 'prior_candidate_gec_inference_manifest.json'), '--prior-candidates', str(WORK / 'prior_candidate_normalizer_inputs.parquet'), '--prior-candidate-manifest', str(WORK / 'prior_candidate_normalizer_manifest.json')]\n",
            "subprocess.run(common, check=True)\n",
            "print('Frozen inputs and every reuse source validated. No normalizer code was imported.')\n",
        ]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "from huggingface_hub import snapshot_download\n",
            "encoder_manifest = WORK / 'tokenizer_reference' / 'asset_sha256.json'\n",
            "OUTPUT_DRIVE.mkdir(parents=True, exist_ok=False)\n",
            "candidate_outputs = OUTPUT_DRIVE / 'candidate_gec_outputs.parquet'\n",
            "inference_manifest = OUTPUT_DRIVE / 'candidate_gec_inference_manifest.json'\n",
            "infer_cmd = [sys.executable, str(runner), 'infer', '--candidates', str(WORK / 'candidate_normalizer_inputs.parquet'), '--candidate-manifest', str(WORK / 'candidate_normalizer_manifest.json'), '--prepared', str(WORK / 'prepared_challenge.parquet'), '--old-inference', str(WORK / 'old_inference_outputs.parquet'), '--old-manifest', str(WORK / 'old_inference_manifest.json'), '--prior-candidate-outputs', str(WORK / 'prior_candidate_gec_outputs.parquet'), '--prior-candidate-output-manifest', str(WORK / 'prior_candidate_gec_inference_manifest.json'), '--prior-candidates', str(WORK / 'prior_candidate_normalizer_inputs.parquet'), '--prior-candidate-manifest', str(WORK / 'prior_candidate_normalizer_manifest.json'), '--checkpoint', str(CHECKPOINT), '--encoder-snapshot-path', snapshot, '--encoder-asset-manifest-path', str(encoder_manifest), '--output', str(candidate_outputs), '--progress', str(OUTPUT_DRIVE / 'candidate_gec_progress.jsonl'), '--manifest', str(inference_manifest), '--batch-size', '64', '--precision', 'bfloat16']\n",
            "subprocess.run(infer_cmd, check=True)\n",
            "inference = json.loads(inference_manifest.read_text(encoding='utf-8'))\n",
            "assert inference['stage3_forward_sentence_inputs'] == manifest['expected_stage3_forward_sentence_inputs'], 'Actual sentence-level Stage 3 inputs differ from frozen pre-Colab projection'\n",
            "print('Reused candidate rows:', inference['historically_reused_candidate_rows'])\n",
            "print('Unresolved unique full strings:', inference['unique_candidate_strings_requiring_stage3'])\n",
            "print('Unique Stage 3 sentence inputs:', inference['stage3_forward_sentence_inputs'])\n",
            "print('Stage 3 forward attempts:', inference['stage3_forward_sentence_input_attempts'])\n",
        ]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "scorer = WORK / 'common_source_scorer.py'\n",
            "scorer_sha = file_sha(WORK / 'filly_gec' / 'evaluation' / 'edit_metrics.py')\n",
            "score_cmd = [sys.executable, str(scorer), '--prepared', str(WORK / 'prepared_challenge.parquet'), '--old-inference', str(WORK / 'old_inference_outputs.parquet'), '--old-manifest', str(WORK / 'old_inference_manifest.json'), '--candidate-outputs', str(candidate_outputs), '--expected-candidate-outputs-sha256', inference['output_sha256'], '--scorer-sha256', scorer_sha, '--checkpoint-sha256', EXPECTED_CHECKPOINT_SHA256, '--output-dir', str(OUTPUT_DRIVE), '--bootstrap-reps', '2000', '--seed', '20261124']\n",
            "subprocess.run(score_cmd, check=True)\n",
            "association_cmd = [sys.executable, str(WORK / 'confidence_outcome_analysis.py'), '--diagnostics', str(WORK / 'confidence_attempt_diagnostics.csv'), '--candidate-outputs', str(candidate_outputs), '--candidate-manifest', str(WORK / 'candidate_normalizer_manifest.json'), '--inference-manifest', str(inference_manifest), '--output-dir', str(OUTPUT_DRIVE)]\n",
            "subprocess.run(association_cmd, check=True)\n",
            "summary = json.loads((OUTPUT_DRIVE / 'normalizer_8199_tuning_summary.json').read_text(encoding='utf-8'))\n",
            "print('Winner:', summary['selection_rule']['winner'])\n",
            "print('PRELIMINARY_SYNTHETIC_TUNING')\n",
            "print('Results saved to:', OUTPUT_DRIVE)\n",
            "print('The notebook does not generate or alter normalized inputs; it runs Stage 3 over frozen inputs and scores from non_normalized_input against grammar_target.')\n",
        ]},
    ]
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.10"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(path: Path, bundle_sha256: str) -> None:
    path.write_bytes(stable_json(companion_notebook(bundle_sha256)))


def collect_bundle_files(candidate_path: Path, candidate_manifest_path: Path, diagnostics_path: Path) -> dict[str, Path]:
    files = {
        "candidate_normalizer_inputs.parquet": candidate_path,
        "candidate_normalizer_manifest.json": candidate_manifest_path,
        "prepared_challenge.parquet": PREPARED,
        "old_inference_outputs.parquet": OLD / "old_inference_outputs.parquet",
        "old_inference_manifest.json": OLD / "old_inference_manifest.json",
        "prior_candidate_normalizer_inputs.parquet": PREVIOUS_CANDIDATES / "candidate_normalizer_inputs.parquet",
        "prior_candidate_normalizer_manifest.json": PREVIOUS_CANDIDATES / "candidate_normalizer_manifest.json",
        "prior_candidate_gec_outputs.parquet": PREVIOUS / "candidate_gec_outputs.parquet",
        "prior_candidate_gec_inference_manifest.json": PREVIOUS / "candidate_gec_inference_manifest.json",
        "inference_runner.py": SOURCE / "inference_runner.py",
        "common_source_scorer.py": SOURCE / "common_source_scorer.py",
        "bundle_integrity.py": SOURCE / "bundle_integrity.py",
        "confidence_outcome_analysis.py": SOURCE / "confidence_outcome_analysis.py",
        "requirements.txt": SOURCE / "requirements.txt",
        "confidence_attempt_diagnostics.csv": diagnostics_path,
    }
    for base_name, source in (("native", OLD / "native"), ("lineage", OLD / "lineage"),
                              ("tokenizer_reference", OLD / "tokenizer_reference"),
                              ("filly_gec", SOURCE / "filly_gec"), ("tests", SOURCE / "tests")):
        for path in source.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                files[f"{base_name}/{path.relative_to(source).as_posix()}"] = path
    files["README.md"] = SOURCE / "README.md"
    return files


def _write_deterministic_zip(zip_path: Path, stage: Path, manifest: dict) -> str:
    manifest_bytes = stable_json(manifest)
    (stage / "bundle_file_manifest.json").write_bytes(manifest_bytes)
    with zipfile.ZipFile(zip_path, "w") as archive:
        names = sorted(path.relative_to(stage).as_posix() for path in stage.rglob("*") if path.is_file())
        for name in names:
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 24, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (stage / Path(*PurePosixPath(name).parts)).read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return sha256(zip_path)


def build(candidate_path: Path, candidate_manifest_path: Path, *, dry_run: bool = False) -> dict:
    if sha256(PREPARED) != CHALLENGE_SHA256:
        raise ValueError("frozen challenge SHA-256 mismatch")
    if sha256(CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError("definitive Stage 3 checkpoint SHA-256 mismatch")
    sys.path.insert(0, str(SOURCE))
    import inference_runner
    source_native = str(SOURCE / "native")
    if source_native in sys.path:
        sys.path.remove(source_native)
    sys.path.insert(0, str(OLD / "native"))
    inference_runner.ROOT = OLD
    prepared, candidates, manifest, candidate_digest, _ = inference_runner._candidate_rows(
        candidate_path, candidate_manifest_path, PREPARED
    )
    if manifest.get("candidate_anchor_reproduction_rows") != 8199 or manifest.get("candidate_anchor_reproduction_mismatches") != 0:
        raise ValueError("candidate manifest does not certify exact anchor reproduction")
    if manifest.get("candidate_parquet_serialization_repeat_verified") is not True:
        raise ValueError("candidate manifest does not certify deterministic artifact serialization")
    if not dry_run and manifest.get("candidate_full_regeneration_verified") is not True:
        raise ValueError("final packaging requires a fresh full candidate regeneration verification")
    event_file = candidate_manifest_path.parent / "confidence_attempt_diagnostics.csv"
    expected_event_hash = manifest.get("output_files", {}).get(event_file.name, {}).get("sha256")
    if not expected_event_hash or sha256(event_file) != expected_event_hash:
        raise ValueError("per-token confidence diagnostics file is missing or differs from the candidate manifest")
    historical = inference_runner._validate_old_inference(
        OLD / "old_inference_outputs.parquet", OLD / "old_inference_manifest.json", prepared
    )
    prior = inference_runner._validate_prior_candidate_predictions(
        PREVIOUS / "candidate_gec_outputs.parquet",
        PREVIOUS / "candidate_gec_inference_manifest.json",
        PREVIOUS_CANDIDATES / "candidate_normalizer_inputs.parquet",
        PREVIOUS_CANDIDATES / "candidate_normalizer_manifest.json",
        PREPARED,
        prepared,
    )
    cache, ambiguous = inference_runner.build_historical_prediction_cache(historical, prior)
    reusable = inference_runner.historical_reuse_for_candidates(candidates, cache)
    unresolved_rows = [row for row in candidates if (row["candidate_name"], row["sample_id"]) not in reusable]
    unresolved_full_strings = {row["candidate_normalizer_output"] for row in unresolved_rows}
    _layouts, projected_sentence_tokens, _row_sentences = inference_runner.make_layouts(unresolved_rows)
    expected_forward_sentence_inputs = sum(bool(tokens) for _text, tokens in projected_sentence_tokens.values())
    if "candidate_anchor_short_lt5_ed1" in {row["candidate_name"] for row in candidates}:
        anchor = [row for row in candidates if row["candidate_name"] == "candidate_anchor_short_lt5_ed1"]
        anchor_reuse = sum((row["candidate_name"], row["sample_id"]) in reusable for row in anchor)
        if anchor_reuse != 8199:
            raise ValueError(f"anchor is expected to require zero new Stage 3 rows; reusable {anchor_reuse}/8199")

    mapping = collect_bundle_files(candidate_path, candidate_manifest_path, event_file)
    for name, path in mapping.items():
        if not path.is_file():
            raise FileNotFoundError(f"required bundle member is missing: {name} ({path})")
    manifest_files = [
        {"path": name, "bytes": path.stat().st_size, "sha256": sha256(path)}
        for name, path in sorted(mapping.items())
    ]
    bundle_manifest = {
        "status": "CONFIDENCE_SWEEP_COLAB_BUNDLE_FROZEN",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
        "bundle_files": manifest_files,
        "candidate_artifact_sha256": candidate_digest,
        "candidate_rows": len(candidates),
        "candidate_count": len({row["candidate_name"] for row in candidates}),
        "rows_per_candidate": 8199,
        "challenge_sha256": CHALLENGE_SHA256,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "model_revision": MODEL_REVISION,
        "previous_candidate_output_sha256": PRIOR_OUTPUT_SHA256,
        "previous_candidate_output_manifest_sha256": PRIOR_OUTPUT_MANIFEST_SHA256,
        "confidence_attempt_diagnostics_sha256": expected_event_hash,
        "candidate_full_regeneration_verified": manifest.get("candidate_full_regeneration_verified") is True,
        "validated_historical_cache_strings": len(cache),
        "ambiguous_or_conflicting_cache_strings_excluded": ambiguous,
        "candidate_rows_reused_before_stage3": len(reusable),
        "candidate_rows_unresolved_for_stage3": len(candidates) - len(reusable),
        "unique_unresolved_full_strings": len(unresolved_full_strings),
        "expected_unique_unresolved_sentence_forms": len(projected_sentence_tokens),
        "expected_stage3_forward_sentence_inputs": expected_forward_sentence_inputs,
        "normalizer_included": False,
        "test_v2_accessed": False,
    }
    if dry_run:
        with tempfile.TemporaryDirectory(prefix="confidence_bundle_dryrun_", dir=HERE) as temporary:
            temp_root = Path(temporary)
            stage = temp_root / "stage"
            stage.mkdir()
            for name, path in mapping.items():
                target = stage / Path(*PurePosixPath(name).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            (stage / "bundle_file_manifest.json").write_bytes(stable_json(bundle_manifest))
            temp_zip = temp_root / "bundle.zip"
            bundle_sha = _write_deterministic_zip(temp_zip, stage, bundle_manifest)
            with zipfile.ZipFile(temp_zip) as archive:
                if archive.testzip() is not None:
                    raise ValueError("dry-run bundle ZIP CRC validation failed")
                parsed = json.loads(archive.read("bundle_file_manifest.json"))
                if parsed.get("candidate_artifact_sha256") != candidate_digest:
                    raise ValueError("dry-run bundle lost the frozen candidate digest")
            temp_notebook = temp_root / "companion.ipynb"
            write_notebook(temp_notebook, bundle_sha)
            dry_notebook_sha = sha256(temp_notebook)
            notebook_json = json.loads(temp_notebook.read_text(encoding="utf-8"))
            if notebook_json.get("nbformat") != 4 or len(notebook_json.get("cells", [])) != 6:
                raise ValueError("dry-run companion notebook did not pass clean-start structural validation")
        return {
            "status": "CONFIDENCE_SWEEP_COLAB_BUNDLE_DRY_RUN_ONLY",
            "colab_ready": False,
            "dry_run_bundle_sha256": bundle_sha,
            "dry_run_notebook_sha256": dry_notebook_sha,
            "candidate_artifact_sha256": candidate_digest,
            "candidate_rows": len(candidates), "candidate_count": len({row["candidate_name"] for row in candidates}),
            "historical_and_prior_cache_strings": len(cache),
            "cache_ambiguous_strings_excluded": ambiguous,
            "candidate_rows_reusable_before_stage3": len(reusable),
            "candidate_rows_unresolved_before_stage3": len(candidates) - len(reusable),
            "unique_unresolved_full_strings": len(unresolved_full_strings),
            "expected_unique_unresolved_sentence_forms": len(projected_sentence_tokens),
            "expected_stage3_forward_sentence_inputs": expected_forward_sentence_inputs,
            "candidate_full_regeneration_verified": manifest.get("candidate_full_regeneration_verified") is True,
            "test_v2_accessed": False,
        }
    with tempfile.TemporaryDirectory(prefix="confidence_bundle_", dir=HERE) as temporary:
        temp_root = Path(temporary)
        stage = temp_root / "stage"
        stage.mkdir()
        for name, path in mapping.items():
            target = stage / Path(*PurePosixPath(name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        (stage / "bundle_file_manifest.json").write_bytes(stable_json(bundle_manifest))
        temp_zip = temp_root / "bundle.zip"
        bundle_sha = _write_deterministic_zip(temp_zip, stage, bundle_manifest)
        # The notebook pins the bundle's own SHA-256 and embeds the ZIP basename
        # from that digest. Keep all published basenames consistent with it.
        short_hash = bundle_sha[:12]
        zip_path = HERE / f"filly_normalizer_confidence_sweep_8199_{short_hash}_bundle.zip"
        notebook_path = HERE / f"FILLY_NORMALIZER_CONFIDENCE_SWEEP_8199_{short_hash}.ipynb"
        build_manifest_path = HERE / f"bundle_build_manifest_{short_hash}.json"
        destinations = (zip_path, notebook_path, build_manifest_path)
        if any(path.exists() for path in destinations):
            raise FileExistsError(
                "refusing to overwrite an existing confidence bundle, companion notebook, or build manifest"
            )

        temp_notebook = temp_root / "companion.ipynb"
        write_notebook(temp_notebook, bundle_sha)
        if zip_path.name not in temp_notebook.read_text(encoding="utf-8"):
            raise ValueError("companion notebook does not reference the bundle's SHA-prefixed basename")
        result = {
            "status": "CONFIDENCE_SWEEP_COLAB_BUNDLE_FROZEN",
            "bundle_zip": str(zip_path), "bundle_sha256": bundle_sha,
            "companion_notebook": str(notebook_path), "companion_notebook_sha256": sha256(temp_notebook),
            "candidate_artifact_sha256": candidate_digest,
            "candidate_rows": len(candidates), "candidate_count": len({row["candidate_name"] for row in candidates}),
            "rows_per_candidate": 8199,
            "historical_and_prior_cache_strings": len(cache),
            "cache_ambiguous_strings_excluded": ambiguous,
            "candidate_rows_reusable_before_stage3": len(reusable),
            "candidate_rows_unresolved_before_stage3": len(candidates) - len(reusable),
            "unique_unresolved_full_strings": len(unresolved_full_strings),
            "expected_unique_unresolved_sentence_forms": len(projected_sentence_tokens),
            "expected_stage3_forward_sentence_inputs": expected_forward_sentence_inputs,
            "test_v2_accessed": False,
        }
        temp_build_manifest = temp_root / "build_manifest.json"
        temp_build_manifest.write_bytes(stable_json(result))

        # Exclusive creation prevents an accidental overwrite if another build
        # publishes one of these hash-addressed outputs concurrently.
        for source, destination in zip((temp_zip, temp_notebook, temp_build_manifest), destinations):
            with source.open("rb") as input_file, destination.open("xb") as output_file:
                shutil.copyfileobj(input_file, output_file)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Validate package wiring without leaving bundle files; never Colab-ready")
    args = parser.parse_args()
    print(json.dumps(build(args.candidates, args.candidate_manifest, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
