"""Build the hash-verified GPU-only Colab package for frozen FILLY candidates."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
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
CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
MODEL_REVISION = "acb6b204dfb1afdd7476eae5da234cbcf8899846"
CHALLENGE_SHA256 = "29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f"
OLD_INFERENCE_SHA256 = "1db04d7a21a4b745dcb19a94944d2a4efd91b64562347088cf08326f98be0c54"
OLD_MANIFEST_SHA256 = "f37812a04c513d08d28b91d828018ad400a304a7051c03e8e5d41a708dc6cfe4"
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
REVIEWED_CURATED = {
    "available_locally": False,
    "expected_drive_path": "MyDrive/FILLY_GEC/curated_mapping_sweep_8199/results/16a7bdd6bd41/candidate_gec_outputs.parquet",
    "expected_output_sha256": "bc317937bd48b8df4bc79d4dbab3b069c388fc87483760d39b509f70ea72ec3f",
    "reconstructed_or_substituted": False,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_json(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _candidate_paths(candidate_dir: Path):
    return candidate_dir / "candidate_normalizer_inputs.parquet", candidate_dir / "candidate_normalizer_manifest.json"


def _project_reuse(candidate_path, candidate_manifest):
    runner = _module("one_shot_runner_for_package", HERE / "one_shot_sweep_runner.py")
    result = runner.project_inputs(
        candidate_path, candidate_manifest, PREPARED,
        OLD / "old_inference_outputs.parquet", OLD / "old_inference_manifest.json",
        SHORT_RESULTS / "candidate_gec_outputs.parquet", SHORT_RESULTS / "candidate_gec_inference_manifest.json",
        SHORT / "candidate_normalizer_inputs.parquet", SHORT / "candidate_normalizer_manifest.json",
        STRONG_RESULTS,
    )
    if result.get("candidate_rows") != 4 * 8199 or result.get("candidate_count") != 4:
        raise ValueError("candidate reuse projection did not validate 32,796 rows across four candidates")
    if result.get("validated_short_token_prediction_rows") != 4 * 8199:
        raise ValueError("short-token prediction cache was not fully validated")
    if result.get("validated_confidence_prediction_rows") != 4 * 8199:
        raise ValueError("confidence/Strong prediction cache was not fully validated")
    return result


def _file_map(candidate_dir):
    candidate_path, manifest = _candidate_paths(candidate_dir)
    files = {
        "candidate_normalizer_inputs.parquet": candidate_path,
        "candidate_normalizer_manifest.json": manifest,
        "maximal_mapping_set.json": HERE / "maximal_mapping_set.json",
        "maximal_mapping_manifest.json": HERE / "maximal_mapping_manifest.json",
        "maximal_mapping_inventory.csv": HERE / "maximal_mapping_inventory.csv",
        "maximal_mapping_inventory_report.md": HERE / "maximal_mapping_inventory_report.md",
        "conflict_report.csv": HERE / "conflict_report.csv",
        "conflict_report.json": HERE / "conflict_report.json",
        "risk_report.csv": HERE / "risk_report.csv",
        "risk_report.json": HERE / "risk_report.json",
        "normalizer_only_diagnostics.json": candidate_dir / "normalizer_only_diagnostics.json",
        "operation_count_diagnostics.csv": candidate_dir / "operation_count_diagnostics.csv",
        "prepared_challenge.parquet": PREPARED,
        "old_inference_outputs.parquet": OLD / "old_inference_outputs.parquet",
        "old_inference_manifest.json": OLD / "old_inference_manifest.json",
        "prior_short_candidate_normalizer_inputs.parquet": SHORT / "candidate_normalizer_inputs.parquet",
        "prior_short_candidate_normalizer_manifest.json": SHORT / "candidate_normalizer_manifest.json",
        "prior_candidate_gec_outputs.parquet": SHORT_RESULTS / "candidate_gec_outputs.parquet",
        "prior_candidate_gec_inference_manifest.json": SHORT_RESULTS / "candidate_gec_inference_manifest.json",
        "confidence_prior_candidate_normalizer_inputs.parquet": STRONG / "candidate_normalizer_inputs.parquet",
        "confidence_prior_candidate_normalizer_manifest.json": STRONG / "candidate_normalizer_manifest.json",
        "confidence_prior_candidate_gec_outputs.parquet": STRONG_RESULTS / "candidate_gec_outputs.parquet",
        "confidence_prior_candidate_gec_inference_manifest.json": STRONG_RESULTS / "candidate_gec_inference_manifest.json",
        "inference_runner.py": SOURCE / "inference_runner.py",
        "one_shot_sweep_runner.py": HERE / "one_shot_sweep_runner.py",
        "one_shot_sweep_scorer.py": HERE / "one_shot_sweep_scorer.py",
        "common_source_scorer.py": SOURCE / "common_source_scorer.py",
        "requirements.txt": SOURCE / "requirements.txt",
        "README.md": HERE / "COLAB_README.md",
    }
    for base_name, source in (("native", OLD / "native"), ("lineage", OLD / "lineage"),
                              ("tokenizer_reference", OLD / "tokenizer_reference"),
                              ("filly_gec", SOURCE / "filly_gec")):
        for path in source.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".pyo"):
                files[f"{base_name}/{path.relative_to(source).as_posix()}"] = path
    return files


def _notebook(bundle_sha, bundle_manifest):
    bundle_name = f"filly_one_shot_maximal_curated_sweep_8199_{bundle_sha[:12]}_bundle.zip"
    candidate_sha = bundle_manifest["candidate_artifact_sha256"]
    mapping_sha = bundle_manifest["maximal_mapping_sha256"]
    expected_inputs = bundle_manifest["reuse_projection"]["expected_stage3_forward_sentence_inputs"]
    notebook_cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# FILLY one-shot maximal-curated sweep\n", "\n",
            "**PRELIMINARY_SYNTHETIC_TUNING.** The 8,199-row challenge is a tuning set. Candidates were generated and frozen locally before Stage 3 scoring.\n", "\n",
            "B and D are labeled `CHALLENGE_STRUCTURE_AWARE_TUNING`; C and D use `MAXIMAL_CURATED_TUNING_UPPER_BOUND`. These labels describe the experiment, not a production recommendation.\n", "\n",
            "This package contains only frozen candidate outputs and Stage 3 evaluation code. The Colab runner does not import normalizer code, generate mappings, or apply sentence budgets.\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "%pip install -q 'transformers==5.22.1' 'huggingface_hub==1.31.0' 'pyarrow==26.0.1' 'numpy==2.2.6'\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "from google.colab import drive\n", "drive.mount('/content/drive')\n", "\n",
            "from pathlib import Path, PurePosixPath\n", "import hashlib, json, shutil, subprocess, sys, tempfile, zipfile\n",
            "from packaging.version import Version\n", "import torch, transformers, pyarrow, numpy\n",
            "DRIVE_ROOT = Path('/content/drive/MyDrive/FILLY_GEC/one_shot_maximal_curated_sweep_8199')\n",
            f"BUNDLE_ZIP = DRIVE_ROOT / {bundle_name!r}\n",
            "CHECKPOINT = Path('/content/drive/MyDrive/FILLY_GEC/runs/stage3_train_v2/stage3_train_v2_20261123T054508Z_6c3a645b/training/stage3_train_v2_20261123T054508Z_6c3a645b/epoch_002.pt')\n",
            "OUTPUT_DRIVE_ROOT = DRIVE_ROOT / 'results'\n",
            "WORK = Path(tempfile.mkdtemp(prefix='filly_one_shot_sweep_8199_'))\n",
            f"EXPECTED_BUNDLE_SHA256 = {bundle_sha!r}\n",
            f"EXPECTED_CANDIDATE_SHA256 = {candidate_sha!r}\n",
            f"EXPECTED_MAXIMAL_MAPPING_SHA256 = {mapping_sha!r}\n",
            f"EXPECTED_STAGE3_FORWARD_SENTENCE_INPUTS = {expected_inputs}\n",
            f"EXPECTED_CHECKPOINT_SHA256 = {CHECKPOINT_SHA256!r}\n",
            f"EXPECTED_ENCODER_REVISION = {MODEL_REVISION!r}\n",
            "def file_sha(path):\n",
            "    h = hashlib.sha256()\n",
            "    with open(path, 'rb') as stream:\n",
            "        for block in iter(lambda: stream.read(1024 * 1024), b''):\n",
            "            h.update(block)\n",
            "    return h.hexdigest()\n",
            "assert torch.cuda.is_available(), 'Select a Colab GPU runtime before continuing'\n",
            "assert torch.cuda.is_bf16_supported(), 'Validated prediction caches require a BF16-capable GPU'\n",
            "assert Version(torch.__version__.split('+')[0]) >= Version('2.6')\n",
            "assert transformers.__version__ == '5.22.1' and pyarrow.__version__ == '26.0.1' and numpy.__version__ == '2.2.6'\n",
            "assert BUNDLE_ZIP.is_file() and CHECKPOINT.is_file()\n",
            "assert file_sha(BUNDLE_ZIP) == EXPECTED_BUNDLE_SHA256\n",
            "assert file_sha(CHECKPOINT) == EXPECTED_CHECKPOINT_SHA256\n",
            "with zipfile.ZipFile(BUNDLE_ZIP) as archive:\n",
            "    assert archive.testzip() is None\n",
            "    members = archive.namelist()\n",
            "    assert all(not PurePosixPath(name).is_absolute() and '..' not in PurePosixPath(name).parts for name in members)\n",
            "    bundle = json.loads(archive.read('bundle_file_manifest.json'))\n",
            "    expected = {item['path'] for item in bundle['bundle_files']} | {'bundle_file_manifest.json'}\n",
            "    assert set(members) == expected\n",
            "    for item in bundle['bundle_files']:\n",
            "        payload = archive.read(item['path'])\n",
            "        assert len(payload) == item['bytes'] and hashlib.sha256(payload).hexdigest() == item['sha256'], item['path']\n",
            "    assert bundle['candidate_artifact_sha256'] == EXPECTED_CANDIDATE_SHA256\n",
            "    assert bundle['maximal_mapping_sha256'] == EXPECTED_MAXIMAL_MAPPING_SHA256\n",
            "    assert bundle['normalizer_included'] is False and bundle['normalizer_invoked'] is False\n",
            "    archive.extractall(WORK)\n",
            "assert not (WORK / 'backend/app/services/normalizer.py').exists()\n",
            "OUTPUT_DRIVE = OUTPUT_DRIVE_ROOT / EXPECTED_CANDIDATE_SHA256[:12]\n",
            "assert not OUTPUT_DRIVE.exists(), f'Result folder already exists: {OUTPUT_DRIVE}'\n",
            "from huggingface_hub import snapshot_download\n",
            "snapshot = snapshot_download(repo_id='jcblaise/roberta-tagalog-large', revision=EXPECTED_ENCODER_REVISION, allow_patterns=['config.json','tokenizer_config.json','special_tokens_map.json','tokenizer.json','vocab.json','merges.txt'])\n",
            "OUTPUT_DRIVE.mkdir(parents=True, exist_ok=False)\n",
            "print('GPU:', torch.cuda.get_device_name(0), 'BF16:', torch.cuda.is_bf16_supported())\n",
        ]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "runner = WORK / 'one_shot_sweep_runner.py'\n",
            "args = ['--candidates', str(WORK / 'candidate_normalizer_inputs.parquet'), '--candidate-manifest', str(WORK / 'candidate_normalizer_manifest.json'), '--prepared', str(WORK / 'prepared_challenge.parquet'), '--old-inference', str(WORK / 'old_inference_outputs.parquet'), '--old-manifest', str(WORK / 'old_inference_manifest.json'), '--prior-candidate-outputs', str(WORK / 'prior_candidate_gec_outputs.parquet'), '--prior-candidate-output-manifest', str(WORK / 'prior_candidate_gec_inference_manifest.json'), '--prior-candidates', str(WORK / 'prior_short_candidate_normalizer_inputs.parquet'), '--prior-candidate-manifest', str(WORK / 'prior_short_candidate_normalizer_manifest.json'), '--confidence-cache-root', str(WORK)]\n",
            "subprocess.run([sys.executable, str(runner), 'validate', *args], check=True)\n",
            "print('Validated four frozen candidates, challenge rows, and local provenance-checked history/cache inputs.')\n",
            "print('Candidate A reuse projection:', bundle['reuse_projection']['candidate_A_reusable_rows'], 'reused;', bundle['reuse_projection']['candidate_A_unresolved_rows'], 'need inference.')\n",
        ]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "from huggingface_hub import snapshot_download\n",
            "candidate_outputs = OUTPUT_DRIVE / 'candidate_gec_outputs.parquet'\n",
            "inference_manifest = OUTPUT_DRIVE / 'candidate_gec_inference_manifest.json'\n",
            "infer_cmd = [sys.executable, str(runner), 'infer', *args, '--checkpoint', str(CHECKPOINT), '--encoder-snapshot-path', snapshot, '--encoder-asset-manifest-path', str(WORK / 'tokenizer_reference' / 'asset_sha256.json'), '--output', str(candidate_outputs), '--progress', str(OUTPUT_DRIVE / 'candidate_gec_progress.jsonl'), '--manifest', str(inference_manifest), '--batch-size', '64', '--precision', 'bfloat16']\n",
            "subprocess.run(infer_cmd, check=True)\n",
            "inference = json.loads(inference_manifest.read_text(encoding='utf-8'))\n",
            "assert inference['stage3_forward_sentence_inputs'] == EXPECTED_STAGE3_FORWARD_SENTENCE_INPUTS\n",
            "print('Reusable candidate rows:', inference['historically_reused_candidate_rows'])\n",
            "print('Reusable rows by candidate:', inference.get('historically_reused_rows_by_candidate', {}))\n",
            "print('Unresolved unique full strings:', inference['unique_candidate_strings_requiring_stage3'])\n",
            "print('Stage 3 sentence inputs:', inference['stage3_forward_sentence_inputs'])\n",
        ]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "scorer = WORK / 'one_shot_sweep_scorer.py'\n",
            "scoring_dir = OUTPUT_DRIVE / 'scoring'\n",
            "score_cmd = [sys.executable, str(scorer), '--prepared', str(WORK / 'prepared_challenge.parquet'), '--old-inference', str(WORK / 'old_inference_outputs.parquet'), '--old-manifest', str(WORK / 'old_inference_manifest.json'), '--candidates', str(WORK / 'candidate_normalizer_inputs.parquet'), '--candidate-manifest', str(WORK / 'candidate_normalizer_manifest.json'), '--candidate-outputs', str(candidate_outputs), '--inference-manifest', str(inference_manifest), '--confidence-candidates', str(WORK / 'confidence_prior_candidate_normalizer_inputs.parquet'), '--confidence-output', str(WORK / 'confidence_prior_candidate_gec_outputs.parquet'), '--confidence-manifest', str(WORK / 'confidence_prior_candidate_gec_inference_manifest.json'), '--expected-candidates-sha256', EXPECTED_CANDIDATE_SHA256, '--expected-candidate-outputs-sha256', inference['output_sha256'], '--expected-confidence-candidates-sha256', bundle['confidence_prior_hashes']['candidates'], '--expected-confidence-output-sha256', bundle['confidence_prior_hashes']['outputs'], '--expected-old-inference-sha256', bundle['old_inference_sha256'], '--expected-old-manifest-sha256', bundle['old_inference_manifest_sha256'], '--checkpoint-sha256', EXPECTED_CHECKPOINT_SHA256, '--encoder-revision', EXPECTED_ENCODER_REVISION, '--output-dir', str(scoring_dir)]\n",
            "subprocess.run(score_cmd, check=True)\n",
            "summary = json.loads((scoring_dir / 'scoring_summary.json').read_text(encoding='utf-8'))\n",
            "print('Candidate rank:', summary['selection']['ranking'])\n",
            "print('Complete results:', OUTPUT_DRIVE)\n",
            "print('PRELIMINARY_SYNTHETIC_TUNING; TEST_v2 was not accessed.')\n",
        ]},
    ]
    return {"cells": notebook_cells,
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


def build(candidate_dir: Path, output_dir: Path | None = None, *, dry_run=False):
    candidate_dir = candidate_dir.expanduser().resolve()
    output_dir = (output_dir or HERE).expanduser().resolve()
    candidate_path, candidate_manifest_path = _candidate_paths(candidate_dir)
    if not candidate_path.is_file() or not candidate_manifest_path.is_file():
        raise FileNotFoundError("frozen candidate Parquet and manifest are required")
    candidate_manifest = json.loads(candidate_manifest_path.read_text(encoding="utf-8"))
    mapping_manifest = json.loads((HERE / "maximal_mapping_manifest.json").read_text(encoding="utf-8"))
    if candidate_manifest.get("status") != "LOCAL_CANDIDATE_INPUTS_FROZEN":
        raise ValueError("candidate inputs must be frozen before package creation")
    if candidate_manifest.get("candidate_count") != 4 or candidate_manifest.get("rows_per_candidate") != 8199:
        raise ValueError("candidate manifest does not bind four complete candidate blocks")
    if sha256(candidate_path) != candidate_manifest.get("candidate_artifact_sha256"):
        raise ValueError("candidate artifact hash differs from frozen manifest")
    if candidate_manifest.get("maximal_mapping_set_sha256") != mapping_manifest.get("mapping_set_sha256"):
        raise ValueError("candidate manifest does not bind to the frozen maximal mapping hash")
    if mapping_manifest.get("frozen_before_new_stage3_scoring") is not True or mapping_manifest.get("mapping_set_mutable_after_freeze") is not False:
        raise ValueError("maximal mapping inventory is not frozen before Stage 3")
    if sha256(PREPARED) != CHALLENGE_SHA256:
        raise ValueError("frozen challenge hash mismatch")
    if candidate_manifest.get("checkpoint_sha256") != CHECKPOINT_SHA256:
        raise ValueError("candidate manifest checkpoint is not the definitive Stage 3 checkpoint")
    projection = _project_reuse(candidate_path, candidate_manifest_path)
    file_map = _file_map(candidate_dir)
    for name, path in file_map.items():
        if not path.is_file():
            raise FileNotFoundError(f"required package input missing: {name}: {path}")
    if sha256(file_map["maximal_mapping_set.json"]) != mapping_manifest["artifact_sha256"]["maximal_mapping_set.json"]:
        raise ValueError("maximal mapping source hash changed after freeze")
    if sha256(file_map["old_inference_outputs.parquet"]) != OLD_INFERENCE_SHA256 or sha256(file_map["old_inference_manifest.json"]) != OLD_MANIFEST_SHA256:
        raise ValueError("historical baseline artifacts differ from their frozen hashes")
    python_text = "\n".join(path.read_text(encoding="utf-8", errors="ignore") for name, path in file_map.items() if name.endswith(".py"))
    if "from app.services.normalizer" in python_text or "import app.services.normalizer" in python_text:
        raise ValueError("normalizer import found in Stage 3 bundle source")
    if any(name.startswith(("backend/", "normalizer/")) for name in file_map):
        raise ValueError("normalizer implementation path found in package members")
    bundle_manifest = {
        "status": "ONE_SHOT_MAXIMAL_CURATED_SWEEP_COLAB_BUNDLE_FROZEN",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
        "candidate_artifact_sha256": candidate_manifest["candidate_artifact_sha256"],
        "candidate_rows": candidate_manifest.get("candidate_artifact_rows", 4 * 8199),
        "candidate_count": candidate_manifest["candidate_count"],
        "rows_per_candidate": candidate_manifest["rows_per_candidate"],
        "candidate_names": candidate_manifest.get("candidate_order"),
        "maximal_mapping_sha256": mapping_manifest["mapping_set_sha256"],
        "maximal_mapping_artifact_sha256": sha256(file_map["maximal_mapping_set.json"]),
        "maximal_mapping_counts": mapping_manifest["counts"],
        "mapping_branch_label": "MAXIMAL_CURATED_TUNING_UPPER_BOUND",
        "challenge_budget_label": "CHALLENGE_STRUCTURE_AWARE_TUNING",
        "challenge_sha256": CHALLENGE_SHA256,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "encoder_revision": MODEL_REVISION,
        "old_inference_sha256": OLD_INFERENCE_SHA256,
        "old_inference_manifest_sha256": OLD_MANIFEST_SHA256,
        "short_token_prior_hashes": SHORT_HASHES,
        "confidence_prior_hashes": CONFIDENCE_HASHES,
        "reviewed_curated_prediction_reuse": REVIEWED_CURATED,
        "reuse_projection": projection,
        "normalizer_included": False,
        "normalizer_invoked": False,
        "candidate_mapping_or_budget_regenerated_in_colab": False,
        "scoring_source": "non_normalized_input",
        "scoring_target": "grammar_target",
        "selection_rule_frozen_before_stage3": candidate_manifest.get("selection_algorithm_frozen_before_stage3") is True,
        "test_v2_accessed": False,
        "bundle_files": [{"path": name, "bytes": path.stat().st_size, "sha256": sha256(path)} for name, path in sorted(file_map.items())],
    }
    if bundle_manifest["selection_rule_frozen_before_stage3"] is not True:
        raise ValueError("candidate manifest does not certify frozen pre-Stage3 candidate ordering")
    if projection.get("candidate_rows") != 32796:
        raise ValueError("reuse projection row total is not 32,796")
    if dry_run:
        with tempfile.TemporaryDirectory(prefix="one_shot_sweep_package_dryrun_", dir=output_dir) as temporary:
            temp = Path(temporary)
            stage, archive_path, notebook_path = temp / "stage", temp / "bundle.zip", temp / "companion.ipynb"
            stage.mkdir()
            for name, path in file_map.items():
                target = stage / Path(*PurePosixPath(name).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            bundle_sha = _write_zip(archive_path, stage, bundle_manifest)
            notebook_path.write_bytes(stable_json(_notebook(bundle_sha, bundle_manifest)))
            with zipfile.ZipFile(archive_path) as archive:
                if archive.testzip() is not None:
                    raise ValueError("package ZIP integrity check failed")
                members = set(archive.namelist())
                if members != {row["path"] for row in bundle_manifest["bundle_files"]} | {"bundle_file_manifest.json"}:
                    raise ValueError("ZIP members differ from bundle manifest")
                for row in bundle_manifest["bundle_files"]:
                    data = archive.read(row["path"])
                    if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
                        raise ValueError(f"ZIP file hash mismatch: {row['path']}")
            notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
            code = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
            if "app.services.normalizer" in code or "cuda.is_available" not in code:
                raise ValueError("notebook violates GPU-only/no-normalizer contract")
        return {"status": "ONE_SHOT_MAXIMAL_CURATED_SWEEP_PACKAGE_DRY_RUN_VALID", "bundle_sha256": bundle_sha,
                "candidate_artifact_sha256": candidate_manifest["candidate_artifact_sha256"],
                "maximal_mapping_sha256": mapping_manifest["mapping_set_sha256"], "reuse_projection": projection}

    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="one_shot_sweep_package_", dir=output_dir) as temporary:
        temp = Path(temporary)
        stage, archive_path, notebook_path = temp / "stage", temp / "bundle.zip", temp / "companion.ipynb"
        stage.mkdir()
        for name, path in file_map.items():
            target = stage / Path(*PurePosixPath(name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        bundle_sha = _write_zip(archive_path, stage, bundle_manifest)
        notebook_path.write_bytes(stable_json(_notebook(bundle_sha, bundle_manifest)))
        short_hash = bundle_sha[:12]
        bundle_dest = output_dir / f"filly_one_shot_maximal_curated_sweep_8199_{short_hash}_bundle.zip"
        notebook_dest = output_dir / f"FILLY_ONE_SHOT_MAXIMAL_CURATED_SWEEP_8199_{short_hash}.ipynb"
        manifest_dest = output_dir / f"bundle_build_manifest_{short_hash}.json"
        sha_dest = output_dir / f"filly_one_shot_maximal_curated_sweep_8199_{short_hash}_bundle.zip.sha256"
        if any(path.exists() for path in (bundle_dest, notebook_dest, manifest_dest, sha_dest)):
            raise FileExistsError("refusing to overwrite hash-addressed one-shot package artifacts")
        result = {
            "status": "ONE_SHOT_MAXIMAL_CURATED_SWEEP_COLAB_BUNDLE_FROZEN",
            "candidate_artifact": str(candidate_path), "candidate_artifact_sha256": sha256(candidate_path),
            "maximal_mapping_artifact": str(HERE / "maximal_mapping_set.json"),
            "maximal_mapping_sha256": mapping_manifest["mapping_set_sha256"],
            "bundle_zip": str(bundle_dest), "bundle_sha256": bundle_sha,
            "companion_notebook": str(notebook_dest), "companion_notebook_sha256": sha256(notebook_path),
            "bundle_manifest": str(manifest_dest), "reuse_projection": projection,
            "reviewed_curated_prediction_reuse": REVIEWED_CURATED,
            "drive_destination": "/content/drive/MyDrive/FILLY_GEC/one_shot_maximal_curated_sweep_8199",
            "checkpoint_drive_path": "/content/drive/MyDrive/FILLY_GEC/runs/stage3_train_v2/stage3_train_v2_20261123T054508Z_6c3a645b/training/stage3_train_v2_20261123T054508Z_6c3a645b/epoch_002.pt",
            "expected_result_subfolder": f"results/{candidate_manifest['candidate_artifact_sha256'][:12]}",
            "test_v2_accessed": False,
        }
        manifest_path = temp / "build_manifest.json"
        manifest_path.write_bytes(stable_json(result))
        sha_path = temp / "bundle.sha256"
        sha_path.write_text(f"{bundle_sha}  {bundle_dest.name}\n", encoding="ascii")
        for source, destination in ((archive_path, bundle_dest), (notebook_path, notebook_dest),
                                    (manifest_path, manifest_dest), (sha_path, sha_dest)):
            with source.open("rb") as input_file, destination.open("xb") as output_file:
                shutil.copyfileobj(input_file, output_file)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.candidate_dir, args.output_dir, dry_run=args.dry_run), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
