#!/usr/bin/env python3
"""Create a versioned surgical English-eligibility repair from six reviewed replacements.

This script never edits the historical workbook, audit, or original exclusions.
It loads frozen source rows through the existing performance-blind sample builder,
replaces only the six named validation slots, recomputes sample distributions, and
prepares an artifact-tool workbook input JSON. English assessments and ranking
metadata are supplied in a reviewed CSV alongside this script.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
SALT = "FILLY_HUMAN_VALIDATION_V5_1000_20261126"
OLD_AUDIT = HERE / "FILLY_Human_Validation_v5_1000_Audit.parquet"
OLD_DISTRIBUTION = HERE / "FILLY_Human_Validation_v5_1000_Distribution.json"
OLD_TAG_REPORT = HERE / "FILLY_Human_Validation_v5_1000_Tag_Distribution.csv"
OLD_TAG_NOISE = HERE / "FILLY_Human_Validation_v5_1000_Tag_Noise_Crosstab.csv"
OLD_FAMILY_REPORT = HERE / "FILLY_Human_Validation_v5_1000_Family_Distribution.csv"
OLD_MANIFEST = HERE / "FILLY_Human_Validation_v5_1000_Manifest.json"
OLD_SAMPLE_IDS = HERE / "FILLY_Human_Validation_v5_1000_Sample_IDs.json"
OLD_ENGLISH_AUDIT = HERE / "ANTIGRAVITY_HUMAN_VALIDATION_ENGLISH_AUDIT.csv"
OLD_WORKBOOK = HERE / "FILLY_Human_Validation_v5_1000.xlsx"
MAPPING = {
    "FILLY-SYN-05493": ("HV5-0084", "FILLY-SYN-03120"),
    "FILLY-SYN-05877": ("HV5-0208", "FILLY-SYN-06582"),
    "FILLY-SYN-06185": ("HV5-0565", "FILLY-SYN-00662"),
    "FILLY-SYN-05989": ("HV5-0620", "FILLY-SYN-04399"),
    "FILLY-SYN-05844": ("HV5-0680", "FILLY-SYN-04971"),
    "FILLY-SYN-07107": ("HV5-0930", "FILLY-SYN-07197"),
}
NEAR_DUPLICATE_EXCLUSIONS = {
    "FILLY-SYN-04445": {
        "duplicate_of": "FILLY-SYN-01308",
        "normalized_character_similarity": 0.973,
        "review": "Independent review: obvious near-duplicate; excluded before ranking.",
    },
}
DUPLICATE_SCREEN_ROWS = [
    {"sample_id": "FILLY-SYN-03120", "validation_slot": "HV5-0084", "max_similarity": 0.448, "closest_retained_sample_id": "", "status": "PASS"},
    {"sample_id": "FILLY-SYN-06582", "validation_slot": "HV5-0208", "max_similarity": 0.423, "closest_retained_sample_id": "", "status": "PASS"},
    {"sample_id": "FILLY-SYN-00662", "validation_slot": "HV5-0565", "max_similarity": 0.469, "closest_retained_sample_id": "", "status": "PASS"},
    {"sample_id": "FILLY-SYN-04399", "validation_slot": "HV5-0620", "max_similarity": 0.479, "closest_retained_sample_id": "", "status": "PASS"},
    {"sample_id": "FILLY-SYN-04971", "validation_slot": "HV5-0680", "max_similarity": 0.420, "closest_retained_sample_id": "FILLY-SYN-03394", "status": "PASS"},
    {"sample_id": "FILLY-SYN-07197", "validation_slot": "HV5-0930", "max_similarity": 0.460, "closest_retained_sample_id": "", "status": "PASS"},
    {"sample_id": "FILLY-SYN-04445", "validation_slot": "HV5-0565", "max_similarity": 0.973, "closest_retained_sample_id": "FILLY-SYN-01308", "status": "EXCLUDED_NEAR_DUPLICATE"},
]
REMOVAL_REASON = "Raw Sentence exceeds 50% ordinary English lexical content under manuscript language eligibility rule"
FAMILY_ORDER = ["ng_nang", "enclitic", "hyphen", "space", "duplicate_word", "morphology", "punctuation", "casing", "missing_word", "pronoun"]
LEXICAL_TOKEN_RE = re.compile(r"[^\W_]+(?:[\u2019'-][^\W_]+)*", re.UNICODE)
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def lexical_token_count(sentence: str) -> int:
    """Count lexical tokens using the language audit convention.

    Punctuation and emoji do not count as tokens, pure numbers/date numerals
    are omitted, and hyphenated compounds remain one lexical token.
    """
    sentence = URL_RE.sub(" ", sentence)
    tokens = LEXICAL_TOKEN_RE.findall(sentence)
    return sum(not token.isdigit() for token in tokens)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_builder_rows() -> tuple[dict[str, dict], dict[str, str]]:
    builder_path = HERE / "build_human_validation_sample.py"
    spec = importlib.util.spec_from_file_location("frozen_hv_sample_builder", builder_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load frozen source-row builder")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows, registry, _ = module.make_rows()
    return {row["sample_id"]: row for row in rows}, registry


def audit_row_from_population(row: dict, slot: str, metadata: dict) -> dict:
    return {
        "validation_row_id": slot,
        "sample_id": row["sample_id"],
        "source_stratum": row["source_stratum"],
        "raw_sentence": row["raw_sentence"],
        "target_sentence": row["target_sentence"],
        "output": row["output"],
        "noise_type": row["noise_type"],
        "error_type": row["error_type"],
        "tag_coverage_class": row["tag_coverage_class"],
        "alignment_status": row["alignment_status"],
        "gold_canonical_family": row["gold_canonical_family"],
        "declared_source_family": row["declared_source_family"],
        "family_assignment_source": row["family_assignment_source"],
        "family_assignment_note": row["family_assignment_note"],
        "allocation_stratum": row["allocation_stratum"],
        "deterministic_rank": row["deterministic_rank"],
        "selection_phase": "ENGLISH_REPLACEMENT",
        "eligibility_status": "ELIGIBLE",
        "exclusion_reason": "",
        "registered_tags_json": json.dumps(row["registered_tags"], ensure_ascii=False),
        "registered_tag_sentence_incidences_json": json.dumps(sorted(set(row["registered_tags"])), ensure_ascii=False),
        "full_ordered_gold_tags_json": json.dumps(row["full_ordered_gold_tags"], ensure_ascii=False),
        "fallback_labels_json": json.dumps(row["fallback_labels"], ensure_ascii=False),
        "unregistered_non_fallback_labels_json": json.dumps(row["unregistered_non_fallback_labels"], ensure_ascii=False),
        "unresolved_labels_json": json.dumps(row["unresolved_labels"], ensure_ascii=False),
        "fallback_containing": row["fallback_containing"],
        "families_json": json.dumps(row["families"], ensure_ascii=False),
        "tags_helped_by_repair_json": "[]",
        "source_dataset_label": row["_source_dataset_label"],
        "provenance_class": row["_provenance_class"],
        "candidate_d_normalized_input": row["_candidate_d_text"],
        "removed_sample_id": metadata["removed_sample_id"],
        "english_exclusion_status": "REPLACEMENT_PASSED_ADJUSTED_50_PERCENT_RULE",
        "english_literal_numerator": int(metadata["literal_english_tokens"]),
        "english_literal_denominator": int(metadata["literal_token_count"]),
        "english_literal_ratio": float(metadata["literal_english_ratio"]),
        "english_adjusted_numerator": int(metadata["adjusted_english_tokens"]),
        "english_adjusted_denominator": int(metadata["adjusted_denominator"]),
        "english_adjusted_ratio": float(metadata["adjusted_english_ratio"]),
        "deterministic_replacement_rank": row["deterministic_rank"],
        "replacement_reason": metadata["reason"],
        "tag_family_preservation": "EXACT_MATCH",
    }


def main() -> None:
    metadata_path = HERE / "FILLY_Human_Validation_v5_1000_English_Replacement_Metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError("Awaiting independent English and candidate-rank metadata CSV")
    metadata_rows = read_csv(metadata_path)
    metadata_by_old = {r["removed_sample_id"]: r for r in metadata_rows}
    if set(metadata_by_old) != set(MAPPING):
        raise ValueError("Replacement metadata must contain exactly the six specified removed IDs")

    old_rows = pq.read_table(OLD_AUDIT).to_pylist()
    if len(old_rows) != 1000 or len({r["sample_id"] for r in old_rows}) != 1000:
        raise ValueError("Historical audit must contain exactly 1,000 unique IDs")
    slot_for_old = {old: slot for old, (slot, _) in MAPPING.items()}
    old_by_id = {r["sample_id"]: r for r in old_rows}
    if any(old not in old_by_id or old_by_id[old]["validation_row_id"] != slot for old, slot in slot_for_old.items()):
        raise ValueError("The six removed IDs do not map to the named validation slots")

    population, registry = load_builder_rows()
    current_ids = set(old_by_id)
    replacement_ids = {new for _, new in MAPPING.values()}
    if len(replacement_ids) != 6 or replacement_ids & current_ids:
        raise ValueError("Replacement IDs must be six distinct, previously unused samples")

    replaced_rows = []
    old_english = {r["sample_id"]: r for r in read_csv(OLD_ENGLISH_AUDIT)}
    for old_id, (slot, replacement_id) in MAPPING.items():
        if replacement_id not in population:
            raise ValueError(f"Replacement is outside the frozen eligible population: {replacement_id}")
        row = population[replacement_id]
        old = old_by_id[old_id]
        if row["source_stratum"] != "synthetic" or row["source_stratum"] != old["source_stratum"]:
            raise ValueError(f"Source mismatch for {replacement_id}")
        if row["noise_type"] != old["noise_type"]:
            raise ValueError(f"Noise mismatch for {replacement_id}")
        if row["families"] != json.loads(old["families_json"]):
            raise ValueError(f"Error-family set mismatch for {replacement_id}")
        if row["full_ordered_gold_tags"] != json.loads(old["full_ordered_gold_tags_json"]):
            raise ValueError(f"Ordered gold-tag sequence mismatch for {replacement_id}")
        m = metadata_by_old[old_id]
        old_length = lexical_token_count(old["raw_sentence"])
        if old_length != int(old_english[old_id]["token_count"]):
            raise ValueError(f"Local lexical tokenizer disagrees with prior English audit for {old_id}: {old_length} vs {old_english[old_id]['token_count']}")
        exact_pool = [
            candidate for candidate in population.values()
            if candidate["sample_id"] not in current_ids
            and candidate["sample_id"] not in NEAR_DUPLICATE_EXCLUSIONS
            and candidate["source_stratum"] == "synthetic"
            and candidate["noise_type"] == old["noise_type"]
            and candidate["families"] == json.loads(old["families_json"])
            and candidate["full_ordered_gold_tags"] == json.loads(old["full_ordered_gold_tags_json"])
        ]
        if not exact_pool:
            raise ValueError(f"No exact-match candidate pool for {old_id}")
        minimum_delta = min(abs(lexical_token_count(candidate["raw_sentence"]) - old_length) for candidate in exact_pool)
        shortest_pool = [candidate for candidate in exact_pool if abs(lexical_token_count(candidate["raw_sentence"]) - old_length) == minimum_delta]
        shortest_pool.sort(key=lambda candidate: (candidate["deterministic_rank"], candidate["sample_id"]))
        if shortest_pool[0]["sample_id"] != replacement_id:
            raise ValueError(f"Replacement is not the deterministic lowest-hash candidate among min-length exact matches: {replacement_id}")
        if int(m["token_length_difference"]) != minimum_delta:
            raise ValueError(f"Recorded token-length difference is inconsistent for {replacement_id}")
        if int(m["candidate_pool_rank"]) != 1:
            raise ValueError(f"Replacement is not deterministic rank #1 after minimum-length filtering: {replacement_id}")
        if m["deterministic_rank_sha256"] != row["deterministic_rank"]:
            raise ValueError(f"Recorded deterministic SHA rank is inconsistent for {replacement_id}")
        if float(m["adjusted_english_ratio"]) > 0.40:
            raise ValueError(f"Replacement lacks requested <=40% adjusted-English safety margin: {replacement_id}")
        if m.get("independent_language_review", "").upper() != "PASS":
            raise ValueError(f"Replacement lacks independent English-language review: {replacement_id}")
        replaced_rows.append(audit_row_from_population(row, slot, {**m, "removed_sample_id": old_id}))

    repl_by_old = {r["removed_sample_id"]: r for r in replaced_rows}
    final_rows = []
    for old in old_rows:
        if old["sample_id"] in MAPPING:
            new = repl_by_old[old["sample_id"]]
            final_rows.append(new)
        else:
            copy = dict(old)
            copy.update({
                "removed_sample_id": "",
                "english_exclusion_status": "UNCHANGED_RETAINED",
                "english_literal_numerator": None,
                "english_literal_denominator": None,
                "english_literal_ratio": None,
                "english_adjusted_numerator": None,
                "english_adjusted_denominator": None,
                "english_adjusted_ratio": None,
                "deterministic_replacement_rank": "",
                "replacement_reason": "",
                "tag_family_preservation": "NOT_APPLICABLE",
            })
            final_rows.append(copy)
    if len(final_rows) != 1000 or len({r["sample_id"] for r in final_rows}) != 1000:
        raise ValueError("Repaired sample must contain exactly 1,000 unique IDs")
    unaffected_old = current_ids - set(MAPPING)
    if {r["sample_id"] for r in final_rows} - replacement_ids != unaffected_old:
        raise ValueError("Surgical repair failed to preserve the original 994 IDs")
    if [r["validation_row_id"] for r in final_rows] != [r["validation_row_id"] for r in old_rows]:
        raise ValueError("Validation row order/slots changed")
    raws = [r["raw_sentence"] for r in final_rows]
    if len(set(raws)) != len(raws):
        raise ValueError("Exact duplicate Raw Sentence detected after replacement")

    # All six replacements preserve exact noise, source, family set, and full tag sequence.
    sample_ids = {r["sample_id"] for r in final_rows}
    if not replacement_ids <= sample_ids or set(MAPPING) & sample_ids:
        raise ValueError("Removal/replacement identity check failed")

    # Output immutable, versioned audit artifacts.
    audit_pq = HERE / "FILLY_Human_Validation_v5_1000_EnglishFixed_Audit.parquet"
    audit_csv = HERE / "FILLY_Human_Validation_v5_1000_EnglishFixed_Audit.csv"
    pq.write_table(pa.Table.from_pylist(final_rows), audit_pq, compression="zstd")
    write_csv(audit_csv, final_rows)
    rows_json = HERE / "FILLY_Human_Validation_v5_1000_EnglishFixed_Workbook_Input.json"
    rows_json.write_text(json.dumps({"rows": final_rows}, ensure_ascii=False), encoding="utf-8")

    exclusion_rows = []
    replacement_report = []
    english_audit_rows = []
    replacements_by_slot = {meta["validation_slot"]: (old, new) for old, (slot, new) in MAPPING.items() for meta in [metadata_by_old[old]]}
    for record in read_csv(OLD_ENGLISH_AUDIT):
        if record["sample_id"] not in MAPPING:
            english_audit_rows.append(record)
            continue
        slot = record["validation_row_id"]
        old_id, new_id = replacements_by_slot[slot]
        meta = metadata_by_old[old_id]
        newrow = population[new_id]
        token_count = int(meta["literal_token_count"])
        adjusted_denom = int(meta["adjusted_denominator"])
        english_audit_rows.append({
            "workbook_row": int(slot[-4:]) + 1,
            "validation_row_id": slot,
            "sample_id": new_id,
            "Raw Sentence": newrow["raw_sentence"],
            "token_count": token_count,
            "english_tokens_literal": int(meta["literal_english_tokens"]),
            "literal_english_ratio": float(meta["literal_english_ratio"]),
            "proper_name_tokens": token_count - adjusted_denom,
            "adjusted_denominator": adjusted_denom,
            "adjusted_english_tokens": int(meta["adjusted_english_tokens"]),
            "adjusted_english_ratio": float(meta["adjusted_english_ratio"]),
            "classification": "UNDER_OR_EQUAL_50_ENGLISH",
            "explanation": meta["reason"],
        })
    english_audit_rows.sort(key=lambda r: int(str(r["workbook_row"])))
    if len(english_audit_rows) != 1000:
        raise ValueError("Full English audit must retain 1,000 slots")
    write_csv(HERE / "FILLY_Human_Validation_v5_1000_EnglishFixed_English_Audit.csv", english_audit_rows)

    english_classes = Counter(r["classification"] for r in english_audit_rows)
    if english_classes["CLEAR_OVER_50_ENGLISH"] != 0:
        raise ValueError("Full English re-audit still has a clear >50% violation")
    if sum(float(r["literal_english_ratio"]) > 0.50 for r in english_audit_rows) != 1:
        raise ValueError("Expected only the approved name-inflated borderline row to exceed 50% on the literal ratio")
    if english_classes["BORDERLINE_OVER_50_LITERAL_ONLY"] != 1 or english_classes["REQUIRES_MANUAL_LANGUAGE_REVIEW"] != 0:
        raise ValueError("Unexpected borderline or manual-review count in the English re-audit")
    for old_id, (slot, new_id) in MAPPING.items():
        old = old_by_id[old_id]
        oldeng = old_english[old_id]
        meta = metadata_by_old[old_id]
        exclusion_rows.append({
            "sample_id": old_id,
            "validation_slot": slot,
            "source": old["source_stratum"],
            "noise_type": old["noise_type"],
            "literal_ratio": oldeng["literal_english_ratio"],
            "adjusted_ratio": oldeng["adjusted_english_ratio"],
            "reason": REMOVAL_REASON,
        })
        newrow = population[new_id]
        replacement_report.append({
            "removed_id": old_id,
            "replacement_id": new_id,
            "validation_slot": slot,
            "noise_type": old["noise_type"],
            "source": old["source_stratum"],
            "removed_family": old["error_type"],
            "replacement_family": newrow["error_type"],
            "removed_tags": old["full_ordered_gold_tags_json"],
            "replacement_tags": json.dumps(newrow["full_ordered_gold_tags"], ensure_ascii=False),
            "literal_english_ratio": meta["literal_english_ratio"],
            "name_adjusted_english_ratio": meta["adjusted_english_ratio"],
            "literal_tokens": f"{meta['literal_english_tokens']}/{meta['literal_token_count']}",
            "name_adjusted_tokens": f"{meta['adjusted_english_tokens']}/{meta['adjusted_denominator']}",
            "candidate_pool_rank": meta["candidate_pool_rank"],
            "deterministic_rank_sha256": newrow["deterministic_rank"],
            "reason": meta["reason"],
        })
    write_csv(HERE / "FILLY_Human_Validation_Exclusions_EnglishFixed.csv", exclusion_rows)
    write_csv(HERE / "FILLY_Human_Validation_v5_1000_English_Replacements.csv", replacement_report)

    # Recompute sample distributions, retaining independently pinned population supports.
    old_dist = json.loads(OLD_DISTRIBUTION.read_text(encoding="utf-8"))
    tag_rows = read_csv(OLD_TAG_REPORT)
    tag_noise_rows = read_csv(OLD_TAG_NOISE)
    family_rows = read_csv(OLD_FAMILY_REPORT)
    noise_order = ["Slang", "Abbreviation", "Spelling Variation"]
    sample_noise = Counter(r["noise_type"] for r in final_rows)
    sample_source = Counter(r["source_stratum"] for r in final_rows)
    sample_families = Counter()
    sample_tags = Counter()
    sample_tag_noise = Counter()
    sample_tag_source = Counter()
    sample_tag_family = defaultdict(Counter)
    sample_tag_edits = Counter()
    sample_tag_class = Counter(r["tag_coverage_class"] for r in final_rows)
    sample_fallback_rows = sum(bool(r["fallback_containing"]) for r in final_rows)
    noise_family = defaultdict(Counter)
    for row in final_rows:
        fams = json.loads(row["families_json"])
        if not fams:
            fams = ["Unresolved / requires review"]
        sample_families.update(fams)
        noise_family[row["noise_type"]].update(fams)
        tags = json.loads(row["registered_tags_json"])
        sample_tag_edits.update(tags)
        for tag in set(tags):
            sample_tags[tag] += 1
            sample_tag_noise[(tag, row["noise_type"])] += 1
            sample_tag_source[(tag, row["source_stratum"])] += 1
            for fam in fams:
                sample_tag_family[tag][fam] += 1

    # Tag report updates.
    pop_tag_sentence = {r["tag"]: int(r["population_sentence_incidence"]) for r in tag_rows}
    for tag_row in tag_rows:
        tag = tag_row["tag"]
        tag_row["sample_sentence_incidence"] = sample_tags[tag]
        tag_row["sample_edit_support"] = sample_tag_edits[tag]
        tag_row["achieved_sample_support"] = sample_tags[tag]
        tag_row["sample_percentage"] = round(100 * sample_tags[tag] / len(final_rows), 6)
        floor = int(tag_row["required_sample_floor"])
        tag_row["floor_satisfied"] = str(sample_tags[tag] >= floor)
        tag_row["undercoverage_reason"] = "" if sample_tags[tag] >= floor else "FLOOR_NOT_MET_AFTER_ENGLISH_REPLACEMENTS"
        for noise, label in [("Slang", "slang"), ("Abbreviation", "abbreviation"), ("Spelling Variation", "spelling_variation")]:
            tag_row[f"sample_{label}"] = sample_tag_noise[(tag, noise)]
        tag_row["sample_synthetic"] = sample_tag_source[(tag, "synthetic")]
        tag_row["sample_manual"] = sample_tag_source[(tag, "manual extension")]
        tag_row["sample_by_family_json"] = json.dumps(sample_tag_family[tag], ensure_ascii=False, sort_keys=True)
    write_csv(HERE / "FILLY_Human_Validation_v5_1000_EnglishFixed_Tag_Distribution.csv", tag_rows)

    # Tag x noise report updates.
    for row in tag_noise_rows:
        tag, noise = row["tag"], row["noise_type"]
        row["sampled_sentence_incidence"] = sample_tag_noise[(tag, noise)]
        row["target_satisfied"] = str(sample_tag_noise[(tag, noise)] >= int(row["soft_target"]))
    write_csv(HERE / "FILLY_Human_Validation_v5_1000_EnglishFixed_Tag_Noise_Crosstab.csv", tag_noise_rows)

    # Family report updates.
    for row in family_rows:
        row["sample_support"] = sample_families[row["family"]]
        row["sample_percentage"] = round(100 * sample_families[row["family"]] / len(final_rows), 6)
    write_csv(HERE / "FILLY_Human_Validation_v5_1000_EnglishFixed_Family_Distribution.csv", family_rows)

    # Distribution JSON updates all sample-facing counts while retaining pinned population supports.
    dist = old_dist
    for noise in noise_order:
        dist["by_noise"][noise]["sample"] = sample_noise[noise]
        dist["by_noise"][noise]["quota"] = sample_noise[noise]
    for source in ("synthetic", "manual extension"):
        dist["by_source"][source]["sample"] = sample_source[source]
    for fam, item in dist["by_error_family"].items():
        item["sample_sentence_incidence"] = sample_families[fam]
    for row in tag_rows:
        tag = row["tag"]
        item = dist["by_registered_tag"].setdefault(tag, {})
        item.update({"sample_sentence_incidence": sample_tags[tag], "floor": int(row["required_sample_floor"]), "floor_satisfied": sample_tags[tag] >= int(row["required_sample_floor"]), "tier": row["support_tier"]})
    for row in tag_noise_rows:
        tag, noise = row["tag"], row["noise_type"]
        item = dist["by_tag_noise"].setdefault(tag, {}).setdefault(noise, {})
        item.update({"sample": sample_tag_noise[(tag, noise)], "population": int(row["population_sentence_incidence"]), "soft_target": int(row["soft_target"]), "target_satisfied": str(row["target_satisfied"]).lower() == "true"})
    for noise in noise_order:
        for source in ("synthetic", "manual extension"):
            cell = dist["by_noise_source"][noise][source]
            cell["sample"] = sum(r["noise_type"] == noise and r["source_stratum"] == source for r in final_rows)
        for fam in dist["by_noise_family"][noise]:
            dist["by_noise_family"][noise][fam]["sample"] = noise_family[noise][fam]
    represented = sum(sample_tags[t] > 0 for t in pop_tag_sentence if pop_tag_sentence[t] > 0)
    supported = sum(n > 0 for n in pop_tag_sentence.values())
    undercovered = [r for r in tag_rows if int(r["population_sentence_incidence"]) > 0 and sample_tags[r["tag"]] < int(r["required_sample_floor"])]
    tiers = {}
    for tier_name in ("A_HIGH", "B_MEDIUM", "C_LOW", "D_RARE"):
        tier_rows = [r for r in tag_rows if r["support_tier"] == tier_name]
        tiers[tier_name] = {"population_tags": len(tier_rows), "meeting_floor": sum(int(r["achieved_sample_support"]) >= int(r["required_sample_floor"]) for r in tier_rows)}
    dist["population_n"] = 9099
    dist["eligible_n"] = 9099
    dist["sample_n"] = 1000
    dist["tag_coverage"].update({
        "registered_tag_types_represented": represented,
        "registered_tag_type_coverage_percent_of_supported_types": round(100 * represented / supported, 6) if supported else 0,
        "registered_tag_type_coverage_percent_of_ontology": round(100 * represented / len(registry), 6),
        "tiers": tiers,
        "supported_tags_undercovered": [{"tag": r["tag"], "reason": r["undercoverage_reason"], "population": int(r["population_sentence_incidence"]), "sample": sample_tags[r["tag"]], "floor": int(r["required_sample_floor"])} for r in undercovered],
        "fallback_containing_rows_selected": sample_fallback_rows,
        "sample_tag_coverage_class": dict(sample_tag_class),
        "unregistered_non_fallback_rows_selected": sample_tag_class["UNREGISTERED_NON_FALLBACK"],
        "unresolved_rows_selected": sample_tag_class["UNRESOLVED"],
        "identity_conflict_rows_selected": sample_tag_class["IDENTITY_CONFLICT"],
    })
    total_pop_incidence = sum(pop_tag_sentence.values())
    capped = sum(min(pop_tag_sentence[t], sample_tags[t]) for t in pop_tag_sentence)
    family_pop = {r["family"]: int(r["population_support"]) for r in family_rows}
    fallback_or_unresolved_unique = sum(bool(r["fallback_containing"]) or r["tag_coverage_class"] in ("UNRESOLVED", "IDENTITY_CONFLICT") for r in final_rows)
    dist["sampling_quality"].update({
        "registered_tag_type_coverage": f"{represented}/{supported} supported tags",
        "weighted_tag_incidence_coverage": round(capped / total_pop_incidence, 6) if total_pop_incidence else 0,
        "number_of_tags_meeting_required_floor": sum(sample_tags[r["tag"]] >= int(r["required_sample_floor"]) for r in tag_rows if int(r["population_sentence_incidence"]) > 0 and int(r["required_sample_floor"]) > 0),
        "number_of_supported_tags_undercovered": len(undercovered),
        "fallback_unresolved_rows_selected": fallback_or_unresolved_unique,
    })
    (HERE / "FILLY_Human_Validation_v5_1000_EnglishFixed_Distribution.json").write_text(json.dumps(dist, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sample_ids = {"sample_ids_display_order": [r["sample_id"] for r in final_rows], "validation_row_ids": [r["validation_row_id"] for r in final_rows]}
    (HERE / "FILLY_Human_Validation_v5_1000_EnglishFixed_Sample_IDs.json").write_text(json.dumps(sample_ids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    duplicate_report_path = HERE / "FILLY_Human_Validation_v5_1000_EnglishFixed_Duplicate_Screen.csv"
    write_csv(duplicate_report_path, DUPLICATE_SCREEN_ROWS)

    # Manifest is versioned and explicitly supersedes, rather than overwrites, history.
    old_manifest = json.loads(OLD_MANIFEST.read_text(encoding="utf-8"))
    manifest = dict(old_manifest)
    manifest.update({
        "status": "ENGLISH_FIXED_BUILT_PENDING_INDEPENDENT_REVIEW",
        "version": "EnglishFixed-v1",
        "supersedes": {
            "manifest_path": OLD_MANIFEST.name,
            "manifest_sha256": sha(OLD_MANIFEST),
            "workbook_path": OLD_WORKBOOK.name,
            "workbook_sha256": sha(OLD_WORKBOOK),
            "audit_path": OLD_AUDIT.name,
            "audit_sha256": sha(OLD_AUDIT),
        },
        "sample_n": 1000,
        "selected_ids_display_order": sample_ids["sample_ids_display_order"],
        "display_validation_row_ids": sample_ids["validation_row_ids"],
        "english_eligibility_policy": {
            "basis": "Manuscript rule excludes sentences exceeding 50% ordinary English lexical content.",
            "classification": "Clear violations determined by independent human linguistic review with proper-name, organization, title, acronym, and platform-name neutralization. Literal-only proper-name-inflated borderline FILLY-SYN-02508 retained; it was not found to exceed 50% ordinary English.",
            "replacement_preference": "Adjusted ordinary-English ratio <=40% where available.",
            "full_sample_reaudit_status": "BUILDER_AUDITED_PENDING_INDEPENDENT_REVIEW",
            "full_sample_classification_counts": dict(english_classes),
            "clear_over_50_count": english_classes["CLEAR_OVER_50_ENGLISH"],
            "borderline_literal_only_ids_retained": [r["sample_id"] for r in english_audit_rows if r["classification"] == "BORDERLINE_OVER_50_LITERAL_ONLY"],
            "manual_review_count": english_classes["REQUIRES_MANUAL_LANGUAGE_REVIEW"],
        },
        "duplicate_screening": {
            "method": "Independent reviewer compared normalized raw-sentence character sequences against retained sample rows.",
            "selected_candidate_results": DUPLICATE_SCREEN_ROWS[:6],
            "excluded_candidates": list(NEAR_DUPLICATE_EXCLUSIONS.values()),
            "report_path": duplicate_report_path.name,
        },
        "surgical_repair": {
            "removed_ids": list(MAPPING),
            "replacements": replacement_report,
            "unchanged_original_ids_preserved": 994,
            "replacement_algorithm": "Within unused frozen synthetic population, require same noise type, exact family set, exact ordered reference tag sequence, and independently reviewed adjusted ordinary-English ratio <=40%; count lexical words after URL removal and punctuation stripping, omit pure numeric tokens, preserve hyphenated compounds as one token; minimize absolute lexical-token-count difference then choose lowest deterministic SHA-256(sample_id + salt) among ties. Exclude independently screened obvious near-duplicates before ranking. No model outputs, correctness, confidence, metrics, or output similarity were used for choice.",
            "validation_slots_preserved": True,
            "replacement_timestamp_local": "2026-11-26",
            "review_verdict": "PENDING",
        },
        "repaired_artifacts": {},
    })
    (HERE / "FILLY_Human_Validation_v5_1000_EnglishFixed_Manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "SURGICAL_SAMPLE_BUILT_PENDING_REVIEW", "N": len(final_rows), "unchanged_ids": len(unaffected_old), "replacements": replacement_report, "audit_sha256": sha(audit_pq)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
