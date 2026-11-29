"""Prepare a source-only bounded Stage 3 DEV_v2 GEC parity input set."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq


FILLY_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = FILLY_ROOT.parent
BACKEND_ROOT = FILLY_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

DEV_PATH = (
    WORKSPACE_ROOT
    / "Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119/data/dev/dataset2_stage3_dev_v2.parquet"
)
DEV_SHA256 = "f35e1a8bbcd5f6c83975ce522a641925f7b56b17b0461806a76043752326449a"
OUTPUT_PATH = Path(__file__).with_name("stage3_dev_bounded_gec_parity_inputs.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    actual = sha256(DEV_PATH)
    if actual != DEV_SHA256:
        raise ValueError(f"Stage 3 DEV_v2 source SHA-256 mismatch: {actual}")
    # Deliberately request source-only columns. Gold text and annotation/tag
    # fields are not read by this bounded inference comparison.
    columns = ["pair_id", "source_text", "is_errorful"]
    rows = pq.read_table(DEV_PATH, columns=columns).to_pylist()
    if len(rows) != 50400:
        raise ValueError(f"expected 50,400 Stage 3 DEV_v2 rows, found {len(rows)}")

    selected: list[dict[str, object]] = []
    for is_errorful in (True, False):
        eligible = [
            row for row in rows
            if bool(row["is_errorful"]) is is_errorful
            and isinstance(row["source_text"], str)
            and len(row["source_text"]) <= 250
        ]
        eligible.sort(
            key=lambda row: hashlib.sha256(str(row["pair_id"]).encode("utf-8")).hexdigest()
        )
        selected.extend(eligible[:5])
    if len(selected) != 10 or len({row["pair_id"] for row in selected}) != 10:
        raise ValueError("bounded DEV_v2 selection did not yield 10 unique source rows")

    from app.services.unified_normalizer import build_candidate_d_normalizer

    normalizer = build_candidate_d_normalizer()
    records = []
    for row in selected:
        raw = str(row["source_text"])
        result = normalizer.normalize_with_trace(raw)
        records.append({
            "pair_id": str(row["pair_id"]),
            "is_errorful_source_stratum": bool(row["is_errorful"]),
            "raw_text": raw,
            "normalized_text": result.text,
            "normalization_operation": (
                result.selected.to_dict() if result.selected is not None else None
            ),
        })
    output = {
        "status": "SOURCE_ONLY_STAGE3_DEV_PARITY_INPUTS_PREPARED",
        "source_dataset_path": str(DEV_PATH),
        "source_dataset_sha256": actual,
        "source_rows": len(rows),
        "source_columns_read": columns,
        "test_v2_accessed": False,
        "selection": "five SHA-256-ranked pair_id rows per is_errorful source stratum, raw text <=250 characters",
        "normalizer": "production UnifiedFilipinoNormalizer Candidate D opt-in factory",
        "examples": records,
    }
    OUTPUT_PATH.write_text(
        json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": output["status"],
        "rows": len(records),
        "normalized_changed_rows": sum(row["raw_text"] != row["normalized_text"] for row in records),
        "output_path": str(OUTPUT_PATH),
    }, indent=2))


if __name__ == "__main__":
    main()
