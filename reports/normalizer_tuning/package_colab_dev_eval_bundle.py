from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "colab_dev_eval_bundle"
ARCHIVE = HERE / "colab_dev_eval_bundle.zip"
SIDE_CAR = HERE / "colab_dev_eval_bundle.zip.sha256"
MANIFEST_NAME = "bundle_manifest.json"
EXPECTED_DEV_SHA256 = "f35e1a8bbcd5f6c83975ce522a641925f7b56b17b0461806a76043752326449a"
EXPECTED_DEV_ROWS = 50_400
EXPECTED_CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
EXPECTED_CHECKPOINT_BYTES = 4_031_115_873
EXPECTED_RUN = "stage3_train_v2_20261123T054508Z_6c3a645b"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def excluded(path: Path) -> bool:
    if MANIFEST_NAME == path.name:
        return True
    if any(part in {"work", "__pycache__"} for part in path.parts):
        return True
    return path.suffix.lower() in {".pyc", ".pyo", ".tmp", ".log"}


def file_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(BUNDLE.rglob("*")):
        if not path.is_file() or excluded(path.relative_to(BUNDLE)):
            continue
        if path.is_symlink():
            raise ValueError(f"Symlinks are not allowed in the bundle: {path}")
        relative = path.relative_to(BUNDLE).as_posix()
        lowered = relative.lower()
        if any(marker in lowered for marker in ("challenge", "test_v2")):
            raise ValueError(f"Forbidden challenge/test path in bundle: {relative}")
        if path.suffix.lower() in {".pt", ".pth", ".safetensors"}:
            raise ValueError(f"Model checkpoint must remain external: {relative}")
        rows.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows


def validate_bundle() -> dict[str, object]:
    input_path = BUNDLE / "input" / "stage3_dev_v2.parquet"
    actual_dev_hash = sha256_file(input_path)
    if actual_dev_hash != EXPECTED_DEV_SHA256:
        raise ValueError(f"DEV input hash mismatch: {actual_dev_hash}")
    row_count = pq.ParquetFile(input_path).metadata.num_rows
    if row_count != EXPECTED_DEV_ROWS:
        raise ValueError(f"Expected {EXPECTED_DEV_ROWS} DEV rows, got {row_count}")

    config_path = BUNDLE / "candidate_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if config.get("enabled") is not True:
        raise ValueError("Selected candidate configuration must be enabled")
    if config.get("name") != "short-token-dld1-below-length-4":
        raise ValueError(f"Unexpected selected candidate: {config.get('name')}")
    if config.get("init_kwargs", {}).get("minimum_token_length_for_dld2") != 4:
        raise ValueError("Selected candidate must bind minimum_token_length_for_dld2=4")
    candidate_path = (BUNDLE / config["code_path"]).resolve()
    if BUNDLE.resolve() not in candidate_path.parents:
        raise ValueError("Candidate code path resolves outside the bundle")
    if not candidate_path.is_file():
        raise FileNotFoundError(candidate_path)

    files = file_rows()
    listed_paths = {str(row["path"]) for row in files}
    required = {
        "input/stage3_dev_v2.parquet",
        "candidate_config.json",
        "candidate_config.baseline_control.json",
        "prepare_dev_inputs.py",
        "infer_stage3_dev.py",
        "score_dev_pipeline.py",
        config["code_path"],
    }
    missing = sorted(required - listed_paths)
    if missing:
        raise ValueError(f"Required bundle files are missing or excluded: {missing}")

    return {
        "schema": "filly.normalizer_dev_eval_bundle_manifest.v1",
        "purpose": "Reproducible paired Stage3 DEV_v2 normalizer comparison",
        "dataset": {
            "name": "Stage3 DEV_v2",
            "path": "input/stage3_dev_v2.parquet",
            "sha256": actual_dev_hash,
            "rows": row_count,
            "disclosure": "Checkpoint-selection development set; not an independent final test.",
        },
        "checkpoint": {
            "external_filename": "epoch_002.pt",
            "sha256": EXPECTED_CHECKPOINT_SHA256,
            "bytes": EXPECTED_CHECKPOINT_BYTES,
            "run_id": EXPECTED_RUN,
            "epoch": 2,
            "included_in_archive": False,
        },
        "selected_candidate": {
            "name": config["name"],
            "enabled": True,
            "code_path": config["code_path"],
            "code_sha256": sha256_file(candidate_path),
            "config_path": "candidate_config.json",
            "config_sha256": sha256_file(config_path),
            "artifact_path": config["artifact_dir"],
            "minimum_token_length_for_dld2": 4,
            "curated_mappings_unchanged": True,
            "selection_scope": "Provisional selection using the separate 78-pair normalizer DEV; end-to-end DEV_v2 comparison remains required.",
        },
        "baseline_control": {
            "config_path": "candidate_config.baseline_control.json",
            "config_sha256": sha256_file(BUNDLE / "candidate_config.baseline_control.json"),
        },
        "canonical_scorer": {
            "path": "scorer/src/filly_gec/evaluation/edit_metrics.py",
            "sha256": sha256_file(BUNDLE / "scorer/src/filly_gec/evaluation/edit_metrics.py"),
        },
        "excluded_from_archive": [
            "external Stage3 checkpoint",
            "smoke and work/ outputs",
            "__pycache__ and Python bytecode",
            "TEST_v2 and challenge data",
        ],
        "files": files,
    }


def build_zip() -> str:
    manifest = validate_bundle()
    manifest_path = BUNDLE / MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        paths = [p for p in BUNDLE.rglob("*") if p.is_file() and not excluded(p.relative_to(BUNDLE))]
        paths.append(manifest_path)
        for path in sorted(paths, key=lambda item: item.relative_to(BUNDLE).as_posix()):
            relative = path.relative_to(BUNDLE).as_posix()
            info = zipfile.ZipInfo(relative, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes())

    archive_hash = sha256_file(ARCHIVE)
    SIDE_CAR.write_text(f"{archive_hash}  {ARCHIVE.name}\n", encoding="ascii")
    verify_zip()
    return archive_hash


def verify_zip() -> None:
    with zipfile.ZipFile(ARCHIVE, "r") as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("ZIP contains duplicate paths")
        if any("work/" in name or "__pycache__/" in name or name.endswith(".pyc") for name in names):
            raise ValueError("Generated work/cache files leaked into ZIP")
        if any("challenge" in name.lower() or "test_v2" in name.lower() for name in names):
            raise ValueError("Challenge or TEST_v2 path leaked into ZIP")
        if any(Path(name).suffix.lower() in {".pt", ".pth", ".safetensors"} for name in names):
            raise ValueError("Model checkpoint leaked into ZIP")
        manifest = json.loads(archive.read(MANIFEST_NAME))
        expected = {row["path"]: row["sha256"] for row in manifest["files"]}
        actual = set(names) - {MANIFEST_NAME}
        if actual != set(expected):
            raise ValueError("ZIP contents do not match bundle manifest paths")
        for path, digest in expected.items():
            if hashlib.sha256(archive.read(path)).hexdigest() != digest:
                raise ValueError(f"ZIP hash mismatch for {path}")
        if hashlib.sha256(archive.read("input/stage3_dev_v2.parquet")).hexdigest() != EXPECTED_DEV_SHA256:
            raise ValueError("Packaged DEV input hash mismatch")


if __name__ == "__main__":
    print(json.dumps({"archive": str(ARCHIVE), "sha256": build_zip()}, indent=2))
