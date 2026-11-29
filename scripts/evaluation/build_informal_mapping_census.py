"""Build a compact inventory of the current FILLY normalizer resources."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "backend" / "normalization" / "data"
ARTIFACTS = ROOT / "backend" / "artifacts" / "normalizer"
REPORTS = ROOT / "reports" / "informal_challenge_v1_20261119"
MAPPING_OUTPUTS = [
    ROOT / "resources" / "evaluation" / "informal_noise_mappings_v1.csv",
    REPORTS / "normalized_mapping_table.csv",
]


def key(value: str) -> str:
    return " ".join(value.strip().split()).casefold()


def read_pairs(path: Path) -> set[tuple[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {(key(a), key(b)) for a, b in csv.reader(handle) if key(a) and key(b)}


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    curated_path = DATA / "curated_colloquial_source.csv"
    train_path = DATA / "train_pairs.csv"
    with curated_path.open(encoding="utf-8-sig", newline="") as handle:
        curated_rows = list(csv.DictReader(handle))
    train_pairs = read_pairs(train_path)
    runtime_payload = json.loads((ARTIFACTS / "curated_mappings.json").read_text(encoding="utf-8"))
    runtime_pairs = {
        (key(source), key(str(record["normalized"])))
        for source, record in runtime_payload["mappings"].items()
    }

    category_aliases = {
        "slang": "SLANG",
        "abbreviation": "ABBREVIATION",
        "spelling variation": "SPELLING_VARIATION",
    }
    sources: dict[tuple[str, str], dict[str, object]] = defaultdict(
        lambda: {"categories": set(), "ids": [], "paths": set(), "informal_display": "", "normalized_display": ""}
    )
    for row in curated_rows:
        informal, normalized = str(row.get("Informal", "")).strip(), str(row.get("Normalized", "")).strip()
        if not key(informal) or not key(normalized):
            continue
        pair = (key(informal), key(normalized))
        item = sources[pair]
        item["informal_display"] = item["informal_display"] or informal
        item["normalized_display"] = item["normalized_display"] or normalized
        item["categories"].add(category_aliases.get(str(row.get("Category", "")).strip().casefold(), "MIXED_AMBIGUOUS"))
        if str(row.get("ID", "")).strip():
            item["ids"].append(str(row["ID"]).strip())
        item["paths"].add("backend/normalization/data/curated_colloquial_source.csv")

    with train_path.open(encoding="utf-8-sig", newline="") as handle:
        train_source_rows = list(csv.reader(handle))
    for informal, normalized in train_source_rows:
        pair = (key(informal), key(normalized))
        item = sources[pair]
        item["informal_display"] = item["informal_display"] or informal.strip()
        item["normalized_display"] = item["normalized_display"] or normalized.strip()
        item["paths"].add("backend/normalization/data/train_pairs.csv")

    informal_targets: dict[str, set[str]] = defaultdict(set)
    for informal, normalized in sources:
        informal_targets[informal].add(normalized)

    mapping_rows: list[dict[str, str]] = []
    for i, ((informal_key, normalized_key), item) in enumerate(sorted(sources.items()), start=1):
        categories = item["categories"]
        category = next(iter(categories)) if len(categories) == 1 else "MIXED_AMBIGUOUS"
        conflicting_target = len(informal_targets[informal_key]) > 1
        if conflicting_target:
            category = "MIXED_AMBIGUOUS"
        in_training = (informal_key, normalized_key) in train_pairs
        at_runtime = (informal_key, normalized_key) in runtime_pairs
        seen_status = "SEEN" if in_training or at_runtime else "UNSEEN"
        mapping_paths = sorted(item["paths"])
        source_type = ";".join(
            name for name, path in (
                ("CURATED_SOURCE", "backend/normalization/data/curated_colloquial_source.csv"),
                ("TRAINING_PAIR", "backend/normalization/data/train_pairs.csv"),
            ) if path in item["paths"]
        )
        mapping_rows.append({
            "mapping_id": f"INFORMAL_MAP_{i:04d}",
            "informal": item["informal_display"],
            "normalized": item["normalized_display"],
            "primary_noise_type": category,
            "source_type": source_type,
            "source_path_or_url": ";".join(mapping_paths),
            "expert_verified": "TRUE" if "CURATED_SOURCE" in source_type and category != "MIXED_AMBIGUOUS" else "FALSE",
            "seen_status": seen_status,
            "used_in_training": str(in_training).upper(),
            "used_at_runtime": str(at_runtime).upper(),
            "generation_rule": "curated_whole_form" if at_runtime else ("training_pair" if in_training else ""),
            "mapping_ambiguous": str(conflicting_target).upper(),
            "source_ids": ";".join(sorted(set(item["ids"]))),
            "notes": "Exact mapping pair membership; unlabelled training-only pairs are conservatively MIXED_AMBIGUOUS." if "TRAINING_PAIR" in source_type and "CURATED_SOURCE" not in source_type else ("Informal form maps to multiple normalized forms; exclude from controlled pool." if conflicting_target else ""),
        })

    mapping_fields = list(mapping_rows[0]) if mapping_rows else []
    for path in MAPPING_OUTPUTS:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=mapping_fields)
            writer.writeheader()
            writer.writerows(mapping_rows)

    metadata = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))
    rules = json.loads((ARTIFACTS / "rules.json").read_text(encoding="utf-8"))
    curated_categories: dict[str, set[tuple[str, str]]] = defaultdict(set)
    valid_curated = 0
    for row in curated_rows:
        pair = (key(str(row.get("Informal", ""))), key(str(row.get("Normalized", ""))))
        if not all(pair):
            continue
        valid_curated += 1
        label = category_aliases.get(str(row.get("Category", "")).strip().casefold(), "MIXED_AMBIGUOUS")
        curated_categories[label].add(pair)
    base_entries = int(metadata["base_vocabulary"]["entry_count"])
    runtime_vocab_count = len((ARTIFACTS / "vocabulary.txt").read_text(encoding="utf-8").splitlines())

    inventory = [
        {"resource_path": "backend/normalization/data/train_pairs.csv", "role": "Paired normalization training examples used to induce automatic character n-gram rules.", "mapping_count": len(train_pairs), "used_for_training": "TRUE", "used_at_runtime": "FALSE", "notes": "Exact pair membership is part of the SEEN census; raw pairs are not loaded directly by the runtime normalizer."},
        {"resource_path": "backend/normalization/data/curated_colloquial_source.csv", "role": "Extracted curated whole-form mapping source; builder selects rows labelled slang for direct runtime rules.", "mapping_count": valid_curated, "used_for_training": "FALSE", "used_at_runtime": "TRUE (via generated curated_mappings.json)", "notes": f"1,000 rows total; {len(curated_rows)-valid_curated} blank rows; category distinct-pair counts: " + ", ".join(f"{name}={len(pairs)}" for name, pairs in sorted(curated_categories.items())) + f"; artifact accepts {len(runtime_payload['mappings'])} direct mappings and excludes {len(runtime_payload['ambiguous'])} ambiguous inputs."},
        {"resource_path": "backend/normalization/data/base_vocabulary.txt", "role": "Base lexical vocabulary used when building the runtime candidate vocabulary.", "mapping_count": 0, "used_for_training": "FALSE", "used_at_runtime": "TRUE (via generated vocabulary.txt)", "notes": f"{base_entries} source entries; supporting lexical filter, not exact normalization mappings."},
        {"resource_path": "backend/artifacts/normalizer/rules.json", "role": "Generated automatic character n-gram replacement lookup table.", "mapping_count": sum(len(v) for v in rules["rules"].values()), "used_for_training": "FALSE", "used_at_runtime": "TRUE", "notes": f"{len(rules['rules'])} source n-gram keys; generated from train_pairs.csv and used with DLD ranking."},
        {"resource_path": "backend/artifacts/normalizer/vocabulary.txt", "role": "Generated candidate word vocabulary.", "mapping_count": 0, "used_for_training": "FALSE", "used_at_runtime": "TRUE", "notes": f"{runtime_vocab_count} entries; union of base vocabulary and training targets."},
        {"resource_path": "backend/artifacts/normalizer/curated_mappings.json", "role": "Generated exact whole-form lookup and ambiguity table.", "mapping_count": len(runtime_payload["mappings"]), "used_for_training": "FALSE", "used_at_runtime": "TRUE", "notes": f"{len(runtime_payload['mappings'])} accepted exact mappings; {len(runtime_payload['ambiguous'])} ambiguous input forms are excluded from direct lookup."},
        {"resource_path": "backend/artifacts/normalizer/metadata.json", "role": "Artifact schema and input/output metadata with runtime checksum verification.", "mapping_count": 0, "used_for_training": "FALSE", "used_at_runtime": "TRUE", "notes": "Runtime validates hashes for rules, vocabulary, and curated mapping artifacts."},
    ]
    for path in (REPORTS / "resource_inventory.csv", ROOT / "resources" / "evaluation" / "normalization_resource_inventory.csv"):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(inventory[0]))
            writer.writeheader()
            writer.writerows(inventory)

    summary = {
        "curated_rows_total": len(curated_rows),
        "curated_valid_mapping_rows": valid_curated,
        "curated_distinct_mapping_pairs": len({(key(r['Informal']), key(r['Normalized'])) for r in curated_rows if key(r['Informal']) and key(r['Normalized'])}),
        "training_distinct_pairs": len(train_pairs),
        "training_curated_pair_overlap": len(train_pairs & {(key(r['Informal']), key(r['Normalized'])) for r in curated_rows if key(r['Informal']) and key(r['Normalized'])}),
        "runtime_accepted_exact_mappings": len(runtime_payload["mappings"]),
        "runtime_ambiguous_inputs": len(runtime_payload["ambiguous"]),
        "mapping_table_rows": len(mapping_rows),
        "mapping_counts_by_category_and_seen_status": {},
    }
    for row in mapping_rows:
        key_name = f"{row['primary_noise_type']}|{row['seen_status']}"
        summary["mapping_counts_by_category_and_seen_status"][key_name] = summary["mapping_counts_by_category_and_seen_status"].get(key_name, 0) + 1
    (REPORTS / "normalization_census_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
