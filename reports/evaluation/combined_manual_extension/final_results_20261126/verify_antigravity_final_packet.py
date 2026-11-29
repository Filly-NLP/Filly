"""Read-only verification of the final Antigravity expected-hash inventory."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[5]
INVENTORY = HERE / "ANTIGRAVITY_FINAL_EVALUATION_EXPECTED_HASHES.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    data = json.loads(INVENTORY.read_text(encoding="utf-8-sig"))
    failures: list[str] = []
    entries = data.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("inventory contains no entries")
    if data.get("authoritative_file_count") != 52:
        failures.append("authoritative entry count is not 52")
    if data.get("verdict") != "FILLY_FINAL_EVALUATION_VALID":
        failures.append("final adversarial verdict mismatch")
    for entry in entries:
        stored = Path(entry["path"])
        path = stored if stored.is_absolute() else REPO / stored
        if not path.is_file():
            failures.append(f"MISSING {entry['path']}")
            continue
        actual_sha = sha256(path)
        actual_size = path.stat().st_size
        if actual_sha != entry.get("sha256"):
            failures.append(f"SHA256 {entry['path']} {actual_sha} != {entry.get('sha256')}")
        if actual_size != entry.get("bytes"):
            failures.append(f"SIZE {entry['path']} {actual_size} != {entry.get('bytes')}")
    if failures:
        print("FILLY_ANTIGRAVITY_HASHES_INVALID")
        print("\n".join(failures))
        return 1
    print(f"FILLY_ANTIGRAVITY_HASHES_VALID entries={len(entries)} authoritative={data['authoritative_file_count']} supplemental={data['supplemental_authoritative_file_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
