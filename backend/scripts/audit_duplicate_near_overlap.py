"""Read-only near-overlap check of duplicate TRAIN/DEV rows; never opens test."""

import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "Grammar-Error-Correction/defense_prereqs/gec_cpu/production-data"
REPORTS = ROOT / "Filly/backend/reports"


def shingles(text):
    words = re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold())
    # For fewer than three tokens use the complete word sequence as one key.
    return set(zip(words, words[1:], words[2:])) if len(words) >= 3 else {tuple(words)}


def near_matches(train, dev, threshold=.9):
    """Exact all-candidate Jaccard search; no sampling or candidate truncation."""
    indexed = [(text, shingles(text)) for text in train]
    inverted = defaultdict(list)
    for index, (_, grams) in enumerate(indexed):
        for gram in grams:
            inverted[gram].append(index)
    for text in sorted(dev):
        grams = shingles(text)
        candidates = Counter(index for gram in grams for index in inverted.get(gram, ()))
        for index, intersection in sorted(candidates.items()):
            train_text, train_grams = indexed[index]
            required = math.ceil(threshold * (len(grams) + len(train_grams)) / (1 + threshold) - 1e-10)
            if intersection < required:
                continue
            similarity = intersection / len(grams | train_grams)
            if similarity >= threshold:
                yield {"train_target": train_text, "dev_target": text, "jaccard": similarity,
                       "train_shingles": len(train_grams), "dev_shingles": len(grams),
                       "exact_text": train_text == text}


def main():
    import pyarrow.parquet as pq
    texts = {"train": set(), "dev": set()}
    artifacts = {}
    for split in ("train", "dev"):
        for name in ("dataset1_stage2.parquet", "dataset2_stage3.parquet"):
            path = DATA / split / name
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            artifacts[str(path.relative_to(ROOT))] = digest
            for batch in pq.ParquetFile(path).iter_batches(columns=["source_text", "target_text", "correction_tags"]):
                for row in batch.to_pylist():
                    tags = row["correction_tags"]
                    if isinstance(tags, str):
                        tags = json.loads(tags)
                    if tags == ["$DELETE"]:
                        texts[split].add(row["target_text"])
    train = sorted(texts["train"])
    found = list(near_matches(train, texts["dev"]))
    nonexact = [row for row in found if not row["exact_text"]]
    result = {
        "scope": "TRAIN union vs DEV union, only generation-tag DELETE rows; no test rows opened",
        "definition": "NFC+casefold Unicode word 3-gram SET Jaccard >= 0.90; complete exact candidate search",
        "train_unique_duplicate_targets": len(train),
        "dev_unique_duplicate_targets": len(texts["dev"]),
        "matching_pairs_including_exact": len(found),
        "nonidentical_near_pairs": len(nonexact),
        "dev_targets_with_nonidentical_near_train_target": len({row["dev_target"] for row in nonexact}),
        "exact_target_text_overlap": len(texts["train"] & texts["dev"]),
        "source_sha256": artifacts,
        "limitations": [
            "Surface similarity, not semantic paraphrase detection or proof of source leakage.",
            "Set shingles ignore repetition multiplicity and word ordering beyond three-token windows.",
            "Only duplicate-category targets are compared; full-corpus and test near-overlap remain unaudited.",
        ],
    }
    (REPORTS / "duplicate_near_overlap.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (REPORTS / "duplicate_near_overlap.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["train_target", "dev_target", "jaccard", "train_shingles", "dev_shingles", "exact_text"])
        writer.writeheader()
        writer.writerows(found)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
