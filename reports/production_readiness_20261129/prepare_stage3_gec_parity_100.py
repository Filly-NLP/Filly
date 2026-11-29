"""Select a deterministic 100-row source-only DEV_v2 parity cohort."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

FILLY_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = FILLY_ROOT.parent
DEV_PATH = WORKSPACE_ROOT / "Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119/data/dev/dataset2_stage3_dev_v2.parquet"
EXPECTED_SHA256 = "f35e1a8bbcd5f6c83975ce522a641925f7b56b17b0461806a76043752326449a"
OUTPUT = Path(__file__).with_name("stage3_dev_gec_parity_100_inputs.json")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    actual_sha = digest(DEV_PATH)
    if actual_sha != EXPECTED_SHA256:
        raise ValueError(f"DEV_v2 SHA-256 mismatch: {actual_sha}")
    columns = ["pair_id", "source_text", "is_errorful"]
    rows = pq.read_table(DEV_PATH, columns=columns).to_pylist()
    if len(rows) != 50400:
        raise ValueError(f"Expected 50,400 DEV_v2 rows, found {len(rows)}")

    chosen = []
    for stratum in (True, False):
        eligible = [
            row for row in rows
            if bool(row["is_errorful"]) is stratum
            and isinstance(row["source_text"], str)
            and 0 < len(row["source_text"]) <= 300
        ]
        eligible.sort(key=lambda row: hashlib.sha256(str(row["pair_id"]).encode()).hexdigest())
        if len(eligible) < 50:
            raise ValueError(f"Insufficient eligible rows in stratum {stratum}: {len(eligible)}")
        chosen.extend(eligible[:50])
    if len({str(row["pair_id"]) for row in chosen}) != 100:
        raise ValueError("Selected pair IDs are not unique")

    inputs = [{
        "pair_id": str(row["pair_id"]),
        "source_is_errorful": bool(row["is_errorful"]),
        "raw_text": row["source_text"],
    } for row in chosen]
    result = {
        "status": "SOURCE_ONLY_STAGE3_DEV_PARITY_100_PREPARED",
        "source_dataset": str(DEV_PATH),
        "source_dataset_sha256": actual_sha,
        "source_rows": len(rows),
        "source_columns_read": columns,
        "test_v2_accessed": False,
        "selection": "50 SHA-256-ranked pair_id values per is_errorful stratum; nonempty source text <=300 characters",
        "stratum_counts": {"errorful": 50, "identity": 50},
        "examples": inputs,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "rows": len(inputs), "output": str(OUTPUT)}, indent=2))


if __name__ == "__main__":
    main()
