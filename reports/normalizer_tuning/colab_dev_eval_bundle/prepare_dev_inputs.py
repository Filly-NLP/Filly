from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "input" / "stage3_dev_v2.parquet"
DATA_SHA256 = "f35e1a8bbcd5f6c83975ce522a641925f7b56b17b0461806a76043752326449a"
EXPECTED_ROWS = 50_400


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(path_value: str, *, base: Path = ROOT) -> Path:
    path = Path(path_value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def load_normalizer_class(path: Path, class_name: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load normalizer module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    cls = getattr(module, class_name, None)
    if cls is None:
        raise RuntimeError(f"{path} has no class named {class_name}")
    return cls


def instantiate_normalizer(config: dict, *, code_path: Path, module_name: str):
    artifact_dir = resolve(config["artifact_dir"])
    kwargs = dict(config.get("init_kwargs", {}))
    kwargs["artifact_dir"] = str(artifact_dir)
    cls = load_normalizer_class(code_path, config.get("class_name", "FilipinoNormalizer"), module_name)
    instance = cls(**kwargs)
    if not callable(getattr(instance, "normalize_text", None)):
        raise TypeError("normalizer must expose normalize_text(text) -> (text, changes)")
    return instance


def resource_hashes(path: Path) -> dict[str, str]:
    if path.is_file():
        return {path.name: sha256_file(path)}
    if not path.is_dir():
        raise FileNotFoundError(path)
    return {
        str(item.relative_to(path)).replace("\\", "/"): sha256_file(item)
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare raw and normalized Stage3 DEV_v2 inputs.")
    parser.add_argument("--candidate-config", type=Path, default=ROOT / "candidate_config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "work" / "prepared_dev_v2.parquet")
    parser.add_argument("--limit", type=int, help="Deterministic prefix for harness smoke checks only.")
    args = parser.parse_args()

    actual_data_hash = sha256_file(DATA)
    if actual_data_hash != DATA_SHA256:
        raise ValueError(f"DEV_v2 SHA-256 mismatch: {actual_data_hash}")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")

    candidate_config_path = resolve(str(args.candidate_config))
    candidate_config = json.loads(candidate_config_path.read_text(encoding="utf-8-sig"))
    if candidate_config.get("enabled") is not True:
        candidate_config["enabled"] = False

    support_root = ROOT / "normalizer_support"
    sys.path.insert(0, str(support_root))
    baseline_code = ROOT / "baseline" / "backend" / "app" / "services" / "normalizer.py"
    baseline_config = {
        "artifact_dir": "baseline/backend/artifacts/normalizer",
        "class_name": "FilipinoNormalizer",
        "init_kwargs": {"max_edit_distance": 2, "use_curated_mappings": True},
    }
    baseline = instantiate_normalizer(
        baseline_config, code_path=baseline_code, module_name="filly_baseline_normalizer"
    )

    candidate = None
    candidate_code: Path | None = None
    candidate_artifacts: Path | None = None
    candidate_code_dependencies: dict[str, str] | None = None
    candidate_extra_resources: dict[str, dict[str, str]] | None = None
    if candidate_config["enabled"]:
        candidate_code = resolve(candidate_config["code_path"])
        candidate_artifacts = resolve(candidate_config["artifact_dir"])
        candidate_code_dependencies = {
            value: sha256_file(resolve(value))
            for value in candidate_config.get("code_paths", [])
        }
        candidate_extra_resources = {
            value: resource_hashes(resolve(value))
            for value in candidate_config.get("resource_paths", [])
        }
        candidate = instantiate_normalizer(
            candidate_config,
            code_path=candidate_code,
            module_name="filly_selected_candidate_normalizer",
        )

    table = pq.read_table(
        DATA, columns=["pair_id", "source_text", "target_text", "is_errorful"]
    )
    if table.num_rows != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} DEV_v2 rows, got {table.num_rows}")
    rows = table.to_pylist()
    if args.limit is not None:
        rows = rows[: args.limit]
    pair_ids = [row["pair_id"] for row in rows]
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError("DEV_v2 pair_id values are missing or duplicated")

    baseline_changed = candidate_changed = 0
    prepared_rows = []
    for row in rows:
        source = row["source_text"]
        baseline_text, _ = baseline.normalize_text(source)
        if candidate is None:
            candidate_text = baseline_text
        else:
            candidate_text, _ = candidate.normalize_text(source)
        baseline_changed += int(baseline_text != source)
        candidate_changed += int(candidate_text != source)
        prepared_rows.append(
            {
                "pair_id": row["pair_id"],
                "source_text": source,
                "target_text": row["target_text"],
                "is_errorful": bool(row["is_errorful"]),
                "baseline_normalized": baseline_text,
                "candidate_normalized": candidate_text,
            }
        )

    output_path = resolve(str(args.output))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prepared_table = pa.Table.from_pylist(prepared_rows)
    pq.write_table(prepared_table, output_path, compression="zstd")

    manifest = {
        "status": "DEV_INPUTS_PREPARED",
        "dataset": "Stage3 DEV_v2; full set unless smoke_limit is non-null",
        "dataset_sha256": actual_data_hash,
        "dataset_rows": EXPECTED_ROWS,
        "prepared_rows": len(prepared_rows),
        "smoke_limit": args.limit,
        "full_dev_evaluation": args.limit is None,
        "target_text_passed_to_normalizer": False,
        "normalizer_input_field": "source_text",
        "normalizer_output_fields": ["baseline_normalized", "candidate_normalized"],
        "baseline_code_sha256": sha256_file(baseline_code),
        "baseline_artifact_sha256": resource_hashes(ROOT / "baseline" / "backend" / "artifacts" / "normalizer"),
        "baseline_auxiliary_resource_sha256": resource_hashes(ROOT / "baseline" / "backend" / "normalization" / "data"),
        "baseline_init_kwargs": baseline_config["init_kwargs"],
        "candidate_enabled": candidate is not None,
        "candidate_name": candidate_config.get("name", "unselected"),
        "candidate_config": candidate_config,
        "candidate_config_sha256": sha256_file(candidate_config_path),
        "candidate_code_sha256": sha256_file(candidate_code) if candidate_code else None,
        "candidate_code_dependencies_sha256": candidate_code_dependencies,
        "candidate_artifact_sha256": resource_hashes(candidate_artifacts) if candidate_artifacts else None,
        "candidate_extra_resource_sha256": candidate_extra_resources,
        "rows_changed_by_normalizer": {
            "baseline": baseline_changed,
            "candidate": candidate_changed,
        },
        "prepared_output": str(output_path),
        "prepared_output_sha256": sha256_file(output_path),
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
