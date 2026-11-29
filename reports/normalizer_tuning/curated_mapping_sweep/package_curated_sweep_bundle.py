"""Freeze the reviewed curated sweep into a hash-verified GPU-only Colab bundle."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONFIDENCE = REPO / "reports/normalizer_tuning/confidence_sweep"
SOURCE = CONFIDENCE / "colab_bundle_src"
OLD = REPO / "reports/normalizer_tuning/challenge_8199_tuning/bundle_contents"
SHORT = REPO / "reports/normalizer_tuning/challenge_8199_tuning"
SHORT_RESULTS = SHORT / "colab_results_analysis/results"
STRONG = CONFIDENCE / "candidate_run_03"
STRONG_RESULTS = CONFIDENCE / "post_colab_analysis/source_results/b4e272fc4355"
PREPARED = REPO / "reports/mock_defense_colab_eval_20261119/input/normalizer_outputs.parquet"
CHECKPOINT = Path(r"C:\Users\admin\Downloads\epoch_002.pt")
CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
MODEL_REVISION = "acb6b204dfb1afdd7476eae5da234cbcf8899846"
SHORT_HASHES = {
    "candidates": "99a92c4a1199ed496cda7559c0e5f9adaaf2ac460cd576a9cf17d1bc26b147db",
    "candidate_manifest": "e7772ba61032f5f29f4796b33672284afef00ac2e184f615c7e2861e9d090ca5",
    "outputs": "1ffbf51096560a36c79609bea65eac04bef8ed0719bd91b3421be438085bd42b",
    "output_manifest": "8228cec38c9314574f56b4a9ae4df4523a4b9fa2165caa19a0f7a67091bf4ac7",
}
CONFIDENCE_HASHES = {
    "candidates": "b4e272fc43553f8d2e8588f5979ad9919a66cf3bbf72c30b653ea626dea44ccb",
    "candidate_manifest": "86fb15055f4fca6464e01b9b8f3472ddc94ef5d74ffe42466e2f41ffe7241789",
    "outputs": "9884d7ba9fd21f293cd8dcb5eb1dcd82351a472ddd92937c8ca61de5c4dc27cd",
    "output_manifest": "0176bb69d54d988417a95d7254afce4bb7188487b266acdc7d2682ff9c1ce886",
}
OLD_HASHES = {
    "prepared": "29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f",
    "old_inference": "1db04d7a21a4b745dcb19a94944d2a4efd91b64562347088cf08326f98be0c54",
    "old_manifest": "f37812a04c513d08d28b91d828018ad400a304a7051c03e8e5d41a708dc6cfe4",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_json(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def _verify_full_regeneration(candidate_dir: Path, mapping_set: Path, mapping_review: Path):
    generator = _module("filly_curated_sweep_generator_for_package", HERE / "generate_curated_sweep.py")
    with tempfile.TemporaryDirectory(prefix="curated_sweep_full_regeneration_") as temporary:
        repeated_dir = Path(temporary) / "repeat"
        generated = generator.generate(mapping_set, mapping_review, repeated_dir)
        manifest_path = candidate_dir / "candidate_normalizer_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        repeated_manifest = json.loads((repeated_dir / "candidate_normalizer_manifest.json").read_text(encoding="utf-8"))
        if generated["candidate_artifact_sha256"] != manifest.get("candidate_artifact_sha256"):
            raise ValueError("second full candidate generation has a different Parquet SHA-256")
        for filename in ("mapping_hit_diagnostics.csv", "mapping_coverage_diagnostics.json", "confidence_attempt_diagnostics.csv"):
            if sha256(candidate_dir / filename) != sha256(repeated_dir / filename):
                raise ValueError(f"full regeneration differs for {filename}")
        manifest["candidate_full_regeneration_verified"] = True
        manifest["full_regeneration_all_output_hashes_match"] = True
        manifest["full_regeneration_reference_candidate_artifact_sha256"] = generated["candidate_artifact_sha256"]
        manifest["full_regeneration_reference_mapping_hits_sha256"] = sha256(repeated_dir / "mapping_hit_diagnostics.csv")
        for key in ("generator_script_sha256", "normalizer_source_sha256", "accepted_mappings",
                    "mapping_review_evidence", "mapping_set_sha256", "mapping_set_file_sha256",
                    "mapping_review_sha256", "mapping_review_verdict", "mapping_reviewer"):
            manifest[key] = repeated_manifest[key]
        manifest_path.write_bytes(stable_json(manifest))
        result = {"status": "FULL_CANDIDATE_REGENERATION_MATCHED", "rows": generated["candidate_rows"],
                  "candidate_artifact_sha256": generated["candidate_artifact_sha256"],
                  "all_frozen_generation_diagnostics_match": True}
        verification_path = candidate_dir / "full_regeneration_verification.json"
        verification_path.write_bytes(stable_json(result))
        summary_path = candidate_dir / "candidate_generation_summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["candidate_full_regeneration_verified"] = True
            summary["full_regeneration_verification"] = str(verification_path.name)
            summary_path.write_bytes(stable_json(summary))
    return json.loads(manifest_path.read_text(encoding="utf-8")), result


def _validate_reviewed_inputs(candidate_dir: Path, mapping_set: Path, mapping_review: Path):
    candidate_path = candidate_dir / "candidate_normalizer_inputs.parquet"
    manifest_path = candidate_dir / "candidate_normalizer_manifest.json"
    mapping_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    generator = _module("filly_curated_sweep_generator_for_package_validation", HERE / "generate_curated_sweep.py")
    accepted = generator.parse_accepted_mappings(json.loads(mapping_set.read_text(encoding="utf-8")))
    review = generator.validate_review(mapping_set, mapping_review, accepted)
    if mapping_manifest.get("mapping_set_sha256") != review["mapping_set_sha256"] or mapping_manifest.get("mapping_review_sha256") != review["review_sha256"]:
        raise ValueError("candidate manifest does not bind to the independently reviewed mapping set and verdict")
    if mapping_manifest.get("mapping_review_verdict") != "CURATED_MAPPING_SET_VALID":
        raise ValueError("candidate manifest has no valid pre-generation mapping review")
    if mapping_manifest.get("candidate_artifact_sha256") != sha256(candidate_path):
        raise ValueError("candidate artifact hash does not match candidate manifest")
    if mapping_manifest.get("candidate_anchor_reproduction_rows") != 8199 or mapping_manifest.get("candidate_anchor_reproduction_mismatches") != 0:
        raise ValueError("Strong anchor reproduction is not certified")
    if mapping_manifest.get("candidate_parquet_serialization_repeat_verified") is not True:
        raise ValueError("candidate Parquet serialization repeat check is not certified")
    if sha256(PREPARED) != OLD_HASHES["prepared"] or sha256(CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError("frozen challenge or definitive Stage 3 checkpoint hash mismatch")
    return candidate_path, manifest_path, mapping_manifest


def _runner_project(candidate_path: Path, candidate_manifest: Path):
    sys.path.insert(0, str(SOURCE))
    sys.path.insert(0, str(HERE))
    runner = _module("filly_curated_sweep_runner_for_package", HERE / "curated_sweep_runner.py")
    result = runner.project_inputs(
        candidate_path, candidate_manifest, PREPARED,
        OLD / "old_inference_outputs.parquet", OLD / "old_inference_manifest.json",
        SHORT_RESULTS / "candidate_gec_outputs.parquet", SHORT_RESULTS / "candidate_gec_inference_manifest.json",
        SHORT / "candidate_normalizer_inputs.parquet", SHORT / "candidate_normalizer_manifest.json",
        STRONG_RESULTS,
    )
    if result["candidate_rows"] != 4 * 8199 or result["candidate_count"] != 4:
        raise ValueError("projection did not validate four complete candidate blocks")
    if result.get("validated_short_token_prediction_rows") != 4 * 8199:
        raise ValueError("short-token candidate prediction cache was not fully validated")
    if result.get("validated_confidence_prediction_rows") != 4 * 8199:
        raise ValueError("confidence-sweep prediction cache was not fully validated")
    if result.get("anchor_reusable_rows") != 8199:
        raise ValueError(f"Strong anchor must require zero new Stage 3 inference; reusable rows={result.get('anchor_reusable_rows')}")
    return result


def _files(candidate_path: Path, candidate_manifest: Path, mapping_set: Path, mapping_review: Path):
    mapping_hits = candidate_path.parent / "mapping_hit_diagnostics.csv"
    coverage = candidate_path.parent / "mapping_coverage_diagnostics.json"
    file_map = {
        "candidate_normalizer_inputs.parquet": candidate_path,
        "candidate_normalizer_manifest.json": candidate_manifest,
        "frozen_mapping_set.json": mapping_set,
        "mapping_review.json": mapping_review,
        "mapping_hit_diagnostics.csv": mapping_hits,
        "mapping_coverage_diagnostics.json": coverage,
        "prepared_challenge.parquet": PREPARED,
        "old_inference_outputs.parquet": OLD / "old_inference_outputs.parquet",
        "old_inference_manifest.json": OLD / "old_inference_manifest.json",
        "prior_candidate_normalizer_inputs.parquet": SHORT / "candidate_normalizer_inputs.parquet",
        "prior_candidate_normalizer_manifest.json": SHORT / "candidate_normalizer_manifest.json",
        "prior_candidate_gec_outputs.parquet": SHORT_RESULTS / "candidate_gec_outputs.parquet",
        "prior_candidate_gec_inference_manifest.json": SHORT_RESULTS / "candidate_gec_inference_manifest.json",
        "confidence_prior_candidate_normalizer_inputs.parquet": STRONG / "candidate_normalizer_inputs.parquet",
        "confidence_prior_candidate_normalizer_manifest.json": STRONG / "candidate_normalizer_manifest.json",
        "confidence_prior_candidate_gec_outputs.parquet": STRONG_RESULTS / "candidate_gec_outputs.parquet",
        "confidence_prior_candidate_gec_inference_manifest.json": STRONG_RESULTS / "candidate_gec_inference_manifest.json",
        "inference_runner.py": SOURCE / "inference_runner.py",
        "curated_sweep_runner.py": HERE / "curated_sweep_runner.py",
        "common_source_scorer.py": SOURCE / "common_source_scorer.py",
        "curated_common_source_scorer.py": HERE / "curated_common_source_scorer.py",
        "curated_sweep_analysis.py": HERE / "curated_sweep_analysis.py",
        "requirements.txt": SOURCE / "requirements.txt",
        "README.md": HERE / "README.md",
    }
    for base_name, source in (("native", OLD / "native"), ("lineage", OLD / "lineage"),
                              ("tokenizer_reference", OLD / "tokenizer_reference"),
                              ("filly_gec", SOURCE / "filly_gec")):
        for path in source.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                file_map[f"{base_name}/{path.relative_to(source).as_posix()}"] = path
    return file_map


def _notebook(bundle_sha: str, bundle_manifest: dict):
    name = f"filly_curated_mapping_sweep_8199_{bundle_sha[:12]}_bundle.zip"
    candidate_sha = bundle_manifest["candidate_artifact_sha256"]
    projected = bundle_manifest["reuse_projection"]
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# FILLY curated abbreviation and spelling sweep\n", "\n",
            "**PRELIMINARY_SYNTHETIC_TUNING.** The 8,199-row challenge is a tuning set. Candidate mappings were frozen and independently reviewed before Stage 3 scoring.\n", "\n",
            "The ZIP contains frozen candidate-normalizer outputs, prior prediction caches, and GPU-only Stage 3 scoring code. It does not include or run the normalizer.\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "%pip install -q 'transformers==5.22.1' 'huggingface_hub==1.31.0' 'pyarrow==26.0.1' 'numpy==2.2.6'\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "from google.colab import drive\n", "drive.mount('/content/drive')\n", "\n",
            "from pathlib import Path, PurePosixPath\n", "import hashlib, json, shutil, subprocess, sys, tempfile, zipfile\n",
            "from packaging.version import Version\n", "import torch, transformers, pyarrow, numpy\n", "\n",
            "DRIVE_ROOT = Path('/content/drive/MyDrive/FILLY_GEC/curated_mapping_sweep_8199')\n",
            f"BUNDLE_ZIP = DRIVE_ROOT / {name!r}\n",
            "CHECKPOINT = Path('/content/drive/MyDrive/FILLY_GEC/runs/stage3_train_v2/stage3_train_v2_20261123T054508Z_6c3a645b/training/stage3_train_v2_20261123T054508Z_6c3a645b/epoch_002.pt')\n",
            "OUTPUT_DRIVE_ROOT = DRIVE_ROOT / 'results'\n",
            "WORK = Path(tempfile.mkdtemp(prefix='filly_curated_mapping_sweep_8199_'))\n",
            f"EXPECTED_BUNDLE_SHA256 = {bundle_sha!r}\n",
            f"EXPECTED_CHECKPOINT_SHA256 = {CHECKPOINT_SHA256!r}\n",
            f"EXPECTED_CANDIDATE_SHA256 = {candidate_sha!r}\n",
            f"EXPECTED_STAGE3_FORWARD_SENTENCE_INPUTS = {projected['expected_stage3_forward_sentence_inputs']}\n",
            "def file_sha(path):\n",
            "    h = hashlib.sha256()\n",
            "    with open(path, 'rb') as stream:\n",
            "        for block in iter(lambda: stream.read(1024 * 1024), b''):\n",
            "            h.update(block)\n",
            "    return h.hexdigest()\n",
            "assert torch.cuda.is_available(), 'Select a Colab GPU runtime before continuing'\n",
            "assert torch.cuda.is_bf16_supported(), 'The validated prediction caches require a BF16-capable GPU'\n",
            "assert Version(torch.__version__.split('+')[0]) >= Version('2.6')\n",
            "assert transformers.__version__ == '5.22.1' and pyarrow.__version__ == '26.0.1' and numpy.__version__ == '2.2.6'\n",
            "assert BUNDLE_ZIP.is_file() and CHECKPOINT.is_file()\n",
            "assert file_sha(BUNDLE_ZIP) == EXPECTED_BUNDLE_SHA256\n",
            "assert file_sha(CHECKPOINT) == EXPECTED_CHECKPOINT_SHA256\n",
            "with zipfile.ZipFile(BUNDLE_ZIP) as archive:\n",
            "    assert archive.testzip() is None\n",
            "    names = archive.namelist()\n",
            "    assert all(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts for n in names)\n",
            "    bundle = json.loads(archive.read('bundle_file_manifest.json'))\n",
            "    listed = {item['path'] for item in bundle['bundle_files']}\n",
            "    assert set(names) == listed | {'bundle_file_manifest.json'}\n",
            "    for item in bundle['bundle_files']:\n",
            "        data = archive.read(item['path'])\n",
            "        assert len(data) == item['bytes'] and hashlib.sha256(data).hexdigest() == item['sha256'], item['path']\n",
            "    archive.extractall(WORK)\n",
            "assert bundle['candidate_artifact_sha256'] == EXPECTED_CANDIDATE_SHA256\n",
            "assert bundle['mapping_review_verdict'] == 'CURATED_MAPPING_SET_VALID'\n",
            "assert bundle['normalizer_included'] is False\n",
            "OUTPUT_DRIVE = OUTPUT_DRIVE_ROOT / EXPECTED_CANDIDATE_SHA256[:12]\n",
            "assert not OUTPUT_DRIVE.exists(), f'Result folder already exists: {OUTPUT_DRIVE}'\n",
            "from huggingface_hub import snapshot_download\n",
            f"MODEL_REVISION = {MODEL_REVISION!r}\n",
            "snapshot = snapshot_download(repo_id='jcblaise/roberta-tagalog-large', revision=MODEL_REVISION, allow_patterns=['config.json','tokenizer_config.json','special_tokens_map.json','tokenizer.json','vocab.json','merges.txt'])\n",
            "OUTPUT_DRIVE.mkdir(parents=True, exist_ok=False)\n",
            "print('GPU:', torch.cuda.get_device_name(0), 'BF16:', torch.cuda.is_bf16_supported())\n",
        ]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "runner = WORK / 'curated_sweep_runner.py'\n",
            "args = ['--candidates', str(WORK / 'candidate_normalizer_inputs.parquet'), '--candidate-manifest', str(WORK / 'candidate_normalizer_manifest.json'), '--prepared', str(WORK / 'prepared_challenge.parquet'), '--old-inference', str(WORK / 'old_inference_outputs.parquet'), '--old-manifest', str(WORK / 'old_inference_manifest.json'), '--prior-candidate-outputs', str(WORK / 'prior_candidate_gec_outputs.parquet'), '--prior-candidate-output-manifest', str(WORK / 'prior_candidate_gec_inference_manifest.json'), '--prior-candidates', str(WORK / 'prior_candidate_normalizer_inputs.parquet'), '--prior-candidate-manifest', str(WORK / 'prior_candidate_normalizer_manifest.json'), '--confidence-cache-root', str(WORK)]\n",
            "subprocess.run([sys.executable, str(runner), 'validate', *args], check=True)\n",
            "print('Validated frozen candidate rows, historical GEC-only/old-normalizer results, short-token results, and confidence/Strong results.')\n",
        ]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "from huggingface_hub import snapshot_download\n",
            "encoder_manifest = WORK / 'tokenizer_reference' / 'asset_sha256.json'\n",
            "candidate_outputs = OUTPUT_DRIVE / 'candidate_gec_outputs.parquet'\n",
            "inference_manifest = OUTPUT_DRIVE / 'candidate_gec_inference_manifest.json'\n",
            "infer_cmd = [sys.executable, str(runner), 'infer', *args, '--checkpoint', str(CHECKPOINT), '--encoder-snapshot-path', snapshot, '--encoder-asset-manifest-path', str(encoder_manifest), '--output', str(candidate_outputs), '--progress', str(OUTPUT_DRIVE / 'candidate_gec_progress.jsonl'), '--manifest', str(inference_manifest), '--batch-size', '64', '--precision', 'bfloat16']\n",
            "subprocess.run(infer_cmd, check=True)\n",
            "inference = json.loads(inference_manifest.read_text(encoding='utf-8'))\n",
            "assert inference['stage3_forward_sentence_inputs'] == EXPECTED_STAGE3_FORWARD_SENTENCE_INPUTS\n",
            "print('Reusable rows:', inference['historically_reused_candidate_rows'])\n",
            "print('Unresolved unique full strings:', inference['unique_candidate_strings_requiring_stage3'])\n",
            "print('Stage 3 sentence inputs:', inference['stage3_forward_sentence_inputs'])\n",
        ]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "scorer = WORK / 'curated_common_source_scorer.py'\n",
            "scoring_dir = OUTPUT_DRIVE / 'scoring'\n",
            "score_cmd = [sys.executable, str(scorer), '--prepared', str(WORK / 'prepared_challenge.parquet'), '--old-inference', str(WORK / 'old_inference_outputs.parquet'), '--old-manifest', str(WORK / 'old_inference_manifest.json'), '--candidates', str(WORK / 'candidate_normalizer_inputs.parquet'), '--candidate-manifest', str(WORK / 'candidate_normalizer_manifest.json'), '--candidate-outputs', str(candidate_outputs), '--inference-manifest', str(inference_manifest), '--expected-candidate-sha256', EXPECTED_CANDIDATE_SHA256, '--expected-output-sha256', inference['output_sha256'], '--expected-old-inference-sha256', bundle['old_inference_sha256'], '--expected-old-manifest-sha256', bundle['old_inference_manifest_sha256'], '--output-dir', str(scoring_dir)]\n",
            "subprocess.run(score_cmd, check=True)\n",
            "analysis_dir = OUTPUT_DRIVE / 'mapping_analysis'\n",
            "analysis_cmd = [sys.executable, str(WORK / 'curated_sweep_analysis.py'), '--prepared', str(WORK / 'prepared_challenge.parquet'), '--old-inference', str(WORK / 'old_inference_outputs.parquet'), '--candidates', str(WORK / 'candidate_normalizer_inputs.parquet'), '--candidate-manifest', str(WORK / 'candidate_normalizer_manifest.json'), '--candidate-outputs', str(candidate_outputs), '--inference-manifest', str(inference_manifest), '--expected-output-sha256', inference['output_sha256'], '--mapping-hits', str(WORK / 'mapping_hit_diagnostics.csv'), '--output-dir', str(analysis_dir)]\n",
            "subprocess.run(analysis_cmd, check=True)\n",
            "summary = json.loads((scoring_dir / 'curated_sweep_scoring_summary.json').read_text(encoding='utf-8'))\n",
            "print('Candidate rank:', summary['selection']['ranking'])\n",
            "print('Result files:', OUTPUT_DRIVE)\n",
            "print('PRELIMINARY_SYNTHETIC_TUNING; TEST_v2 was not accessed.')\n",
        ]},
    ]
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python", "version": "3.10"}},
            "nbformat": 4, "nbformat_minor": 5}


def _write_zip(path: Path, stage: Path, manifest: dict):
    (stage / "bundle_file_manifest.json").write_bytes(stable_json(manifest))
    with zipfile.ZipFile(path, "w") as archive:
        names = sorted(item.relative_to(stage).as_posix() for item in stage.rglob("*") if item.is_file())
        for name in names:
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 24, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (stage / Path(*PurePosixPath(name).parts)).read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return sha256(path)


def build(candidate_dir: Path, mapping_set: Path, mapping_review: Path, *, output_dir: Path | None = None, dry_run=False):
    candidate_dir = candidate_dir.expanduser().resolve()
    output_dir = (output_dir or HERE).expanduser().resolve()
    candidate_path, candidate_manifest_path, candidate_manifest = _validate_reviewed_inputs(candidate_dir, mapping_set, mapping_review)
    candidate_manifest, regeneration = _verify_full_regeneration(candidate_dir, mapping_set, mapping_review)
    projection = _runner_project(candidate_path, candidate_manifest_path)
    if projection.get("candidate_artifact_sha256") != candidate_manifest["candidate_artifact_sha256"]:
        raise ValueError("Stage 3 reuse projection validated a different candidate artifact")
    if projection.get("anchor_reusable_rows") != 8199:
        raise ValueError("Strong anchor did not reuse all 8,199 exact predictions")

    mapping_set = mapping_set.expanduser().resolve()
    mapping_review = mapping_review.expanduser().resolve()
    mapping_manifest = json.loads(mapping_review.read_text(encoding="utf-8"))
    review_verdict = mapping_manifest.get("verdict", mapping_manifest.get("status"))
    file_map = _files(candidate_path, candidate_manifest_path, mapping_set, mapping_review)
    for name, path in file_map.items():
        if not path.is_file():
            raise FileNotFoundError(f"required bundle input missing: {name}: {path}")
    # The bundled runtime contains Stage 3 only. Keep a hard guard against
    # accidentally copying any normalizer implementation into the Colab ZIP.
    runtime_source = "\n".join(path.read_text(encoding="utf-8", errors="ignore")
                                for name, path in file_map.items() if name.endswith(".py"))
    if "from app.services.normalizer" in runtime_source or "import app.services.normalizer" in runtime_source:
        raise ValueError("normalizer code or imports found in the Stage 3 bundle")
    if any(name.startswith(("backend/", "normalizer/")) for name in file_map):
        raise ValueError("normalizer implementation path found in bundle members")
    bundle_manifest = {
        "status": "CURATED_MAPPING_SWEEP_COLAB_BUNDLE_FROZEN",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
        "candidate_artifact_sha256": candidate_manifest["candidate_artifact_sha256"],
        "candidate_rows": candidate_manifest["candidate_artifact_rows"],
        "candidate_count": candidate_manifest["candidate_count"],
        "rows_per_candidate": candidate_manifest["rows_per_candidate"],
        "mapping_set_sha256": candidate_manifest["mapping_set_sha256"],
        "mapping_review_sha256": candidate_manifest["mapping_review_sha256"],
        "mapping_review_verdict": review_verdict,
        "mapping_reviewer": candidate_manifest["mapping_reviewer"],
        "mapping_hit_diagnostics_sha256": sha256(candidate_dir / "mapping_hit_diagnostics.csv"),
        "mapping_coverage_diagnostics_sha256": sha256(candidate_dir / "mapping_coverage_diagnostics.json"),
        "challenge_sha256": OLD_HASHES["prepared"],
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "model_revision": MODEL_REVISION,
        "old_inference_sha256": OLD_HASHES["old_inference"],
        "old_inference_manifest_sha256": OLD_HASHES["old_manifest"],
        "short_token_prior_hashes": SHORT_HASHES,
        "confidence_prior_hashes": CONFIDENCE_HASHES,
        "reuse_projection": projection,
        "candidate_full_regeneration_verified": candidate_manifest.get("candidate_full_regeneration_verified") is True,
        "normalizer_included": False,
        "colab_derives_or_regenerates_normalized_text": False,
        "test_v2_accessed": False,
        "bundle_files": [{"path": name, "bytes": path.stat().st_size, "sha256": sha256(path)} for name, path in sorted(file_map.items())],
    }
    if review_verdict != "CURATED_MAPPING_SET_VALID" or bundle_manifest["candidate_full_regeneration_verified"] is not True:
        raise ValueError("package requires a valid mapping review and deterministic full candidate regeneration")
    if dry_run:
        with tempfile.TemporaryDirectory(prefix="curated_sweep_bundle_dryrun_", dir=output_dir) as temporary:
            temp_root = Path(temporary)
            stage, bundle_path, notebook_path = temp_root / "stage", temp_root / "bundle.zip", temp_root / "companion.ipynb"
            stage.mkdir()
            for name, path in file_map.items():
                target = stage / Path(*PurePosixPath(name).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            bundle_sha = _write_zip(bundle_path, stage, bundle_manifest)
            notebook_path.write_bytes(stable_json(_notebook(bundle_sha, bundle_manifest)))
            with zipfile.ZipFile(bundle_path) as archive:
                if archive.testzip() is not None:
                    raise ValueError("dry-run bundle ZIP integrity failed")
                listed = json.loads(archive.read("bundle_file_manifest.json"))["bundle_files"]
                if {row["path"] for row in listed} | {"bundle_file_manifest.json"} != set(archive.namelist()):
                    raise ValueError("dry-run bundle members do not match file manifest")
            notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
            code = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
            if "app.services.normalizer" in code or "cuda.is_available" not in code:
                raise ValueError("dry-run Colab notebook failed GPU-only/no-normalizer contract")
        return {"status": "CURATED_MAPPING_SWEEP_BUNDLE_DRY_RUN_ONLY", "colab_ready": False,
                "bundle_sha256": bundle_sha, "candidate_artifact_sha256": candidate_manifest["candidate_artifact_sha256"],
                "reuse_projection": projection, "test_v2_accessed": False}

    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="curated_sweep_bundle_", dir=output_dir) as temporary:
        temp_root = Path(temporary)
        stage, bundle_path, notebook_path = temp_root / "stage", temp_root / "bundle.zip", temp_root / "companion.ipynb"
        stage.mkdir()
        for name, path in file_map.items():
            target = stage / Path(*PurePosixPath(name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        bundle_sha = _write_zip(bundle_path, stage, bundle_manifest)
        notebook_path.write_bytes(stable_json(_notebook(bundle_sha, bundle_manifest)))
        short_hash = bundle_sha[:12]
        zip_destination = output_dir / f"filly_curated_mapping_sweep_8199_{short_hash}_bundle.zip"
        notebook_destination = output_dir / f"FILLY_CURATED_MAPPING_SWEEP_8199_{short_hash}.ipynb"
        manifest_destination = output_dir / f"bundle_build_manifest_{short_hash}.json"
        sha_destination = output_dir / f"filly_curated_mapping_sweep_8199_{short_hash}_bundle.zip.sha256"
        if any(path.exists() for path in (zip_destination, notebook_destination, manifest_destination, sha_destination)):
            raise FileExistsError("refusing to overwrite hash-addressed curated sweep package files")
        result = {
            "status": "CURATED_MAPPING_SWEEP_COLAB_BUNDLE_FROZEN",
            "candidate_artifact": str(candidate_path), "candidate_artifact_sha256": candidate_manifest["candidate_artifact_sha256"],
            "bundle_zip": str(zip_destination), "bundle_sha256": bundle_sha,
            "companion_notebook": str(notebook_destination), "companion_notebook_sha256": sha256(notebook_path),
            "bundle_manifest": str(manifest_destination), "mapping_review_verdict": review_verdict,
            "reuse_projection": projection, "full_regeneration": regeneration,
            "drive_destination": "/content/drive/MyDrive/FILLY_GEC/curated_mapping_sweep_8199",
            "checkpoint_drive_path": "/content/drive/MyDrive/FILLY_GEC/runs/stage3_train_v2/stage3_train_v2_20261123T054508Z_6c3a645b/training/stage3_train_v2_20261123T054508Z_6c3a645b/epoch_002.pt",
            "expected_result_subfolder": f"results/{candidate_manifest['candidate_artifact_sha256'][:12]}",
            "test_v2_accessed": False,
        }
        temp_manifest = temp_root / "build_manifest.json"
        temp_manifest.write_bytes(stable_json(result))
        temp_sha = temp_root / "bundle.sha256"
        temp_sha.write_text(f"{bundle_sha}  {zip_destination.name}\n", encoding="ascii")
        for source, destination in ((bundle_path, zip_destination), (notebook_path, notebook_destination),
                                    (temp_manifest, manifest_destination), (temp_sha, sha_destination)):
            with source.open("rb") as input_file, destination.open("xb") as output_file:
                shutil.copyfileobj(input_file, output_file)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--mapping-set", type=Path, required=True)
    parser.add_argument("--mapping-review", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.candidate_dir, args.mapping_set, args.mapping_review,
                           output_dir=args.output_dir, dry_run=args.dry_run), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
