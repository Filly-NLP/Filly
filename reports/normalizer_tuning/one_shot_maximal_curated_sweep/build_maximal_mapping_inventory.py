from __future__ import annotations

import csv
import difflib
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "reports" / "normalizer_tuning"
CHALLENGE = BASE / "challenge_8199_tuning" / "bundle_contents" / "prepared_challenge.parquet"
PRIOR_INVENTORY = BASE / "curated_mapping_sweep" / "mapping_candidate_inventory.csv"
PRIOR_REVIEW = BASE / "curated_mapping_sweep" / "independent_mapping_review.json"
VOCAB = ROOT / "backend" / "artifacts" / "normalizer" / "vocabulary.txt"
CURATED = ROOT / "backend" / "artifacts" / "normalizer" / "curated_mappings.json"
OUT = HERE

TOKEN = re.compile(r"(?u)\b[^\W_]+(?:-[^\W_]+)*\b")
SINGLE_TOKEN = re.compile(r"(?u)[^\W_]+(?:-[^\W_]+)*\Z")
CATEGORIES = {"ABBREVIATION": "abbreviation", "SPELLING_VARIATION": "spelling_variation"}
EVALUATION_LABEL = "PRELIMINARY_SYNTHETIC_TUNING"
BRANCH_LABEL = "MAXIMAL_CURATED_TUNING_UPPER_BOUND"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def stable_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def tokens(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in TOKEN.finditer(text or "")]


def align_reference(source: str, target: str) -> tuple[list[tuple[str, int, int]], dict[int, str | None]]:
    src_tokens, target_tokens = tokens(source), tokens(target)
    matcher = difflib.SequenceMatcher(
        a=[token[0].casefold() for token in src_tokens],
        b=[token[0].casefold() for token in target_tokens],
        autojunk=False,
    )
    mapped: dict[int, str | None] = {}
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        for index in range(i1, i2):
            if op == "equal":
                mapped[index] = target_tokens[j1 + index - i1][0].casefold()
            elif i2 - i1 == 1 and j2 - j1 == 1:
                mapped[index] = target_tokens[j1][0].casefold()
            else:
                mapped[index] = None
    return src_tokens, mapped


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def collect_evidence(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    evidence: dict[str, dict[str, Any]] = {}
    for row in rows:
        category = str(row.get("primary_noise_type", "")).upper()
        if category not in CATEGORIES:
            continue
        source_text = row.get("non_normalized_input") or ""
        reference = row.get("normalized_reference") or ""
        source_tokens, ref_map = align_reference(source_text, reference)
        try:
            edits = json.loads(row.get("gold_normalization_edits_json") or "[]")
        except (TypeError, json.JSONDecodeError):
            edits = []
        for edit in edits:
            start, end = edit.get("start"), edit.get("end")
            if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end <= start:
                continue
            raw_surface = source_text[start:end]
            surface = raw_surface.casefold()
            if not SINGLE_TOKEN.fullmatch(surface):
                continue
            target = str(edit.get("normalized") or "").strip().casefold()
            if not target:
                continue
            key = surface
            item = evidence.setdefault(key, {
                "surface": surface,
                "raw_surface_variants": Counter(),
                "categories": set(),
                "annotation_targets": Counter(),
                "reference_targets": Counter(),
                "reference_unaligned": 0,
                "contexts": set(),
                "full_contexts": set(),
                "sample_ids": set(),
                "occurrences": 0,
            })
            item["categories"].add(category)
            item["raw_surface_variants"][raw_surface] += 1
            item["annotation_targets"][target] += 1
            item["sample_ids"].add(row.get("sample_id", ""))
            item["full_contexts"].add(source_text.casefold())
            item["occurrences"] += 1

            token_index = next((i for i, (_, left, right) in enumerate(source_tokens) if left < end and right > start), None)
            ref_target = ref_map.get(token_index) if token_index is not None else None
            if ref_target is None:
                item["reference_unaligned"] += 1
            else:
                item["reference_targets"][ref_target] += 1
            if token_index is None:
                item["contexts"].add("<unaligned>")
            else:
                words = [token[0].casefold() for token in source_tokens]
                item["contexts"].add(" ".join(words[max(0, token_index - 3):token_index] + words[token_index + 1:token_index + 4]))
    return evidence


def index_prior_inventory(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    indexed: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row.get("category", "").upper() not in CATEGORIES:
            continue
        indexed[row.get("noisy_form", "").casefold()].append(row)
    return indexed


def classify_surface(surface: str, item: dict[str, Any], prior_rows: list[dict[str, str]], vocabulary: set[str], existing: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    surface = surface.casefold()
    existing = {str(key).casefold(): value for key, value in existing.items()}
    annotation_targets = item["annotation_targets"]
    reference_targets = item["reference_targets"]
    target_set = set(reference_targets)
    annotated_target_set = set(annotation_targets)
    categories = sorted(item["categories"])
    existing_rule = existing.get(surface)
    existing_target = str(existing_rule.get("normalized", "")).casefold() if isinstance(existing_rule, dict) else ""

    reasons: list[str] = []
    if len(target_set) != 1:
        reasons.append("multiple_normalization_reference_targets" if target_set else "no_reference_aligned_target")
    if len(annotated_target_set) != 1:
        reasons.append("multiple_annotation_targets")
    elif len(target_set) == 1 and annotated_target_set != target_set:
        reasons.append("annotation_target_disagrees_with_reference")
    if item["reference_unaligned"]:
        reasons.append("reference_alignment_missing_for_occurrence")
    if existing_rule and existing_target and target_set == {existing_target}:
        reasons.append("already_covered_by_existing_curated_mapping_same_target")
    elif existing_rule and existing_target and target_set != {existing_target}:
        reasons.append("existing_curated_mapping_target_collision")

    prior_for_source = [row for row in prior_rows if row.get("noisy_form", "").casefold() == surface]
    prior_review_status = "PREVIOUSLY_REJECTED" if prior_for_source else "NOT_IN_PRIOR_INVENTORY"
    if any(row.get("review_disposition") == "PROPOSED_ACCEPTED" for row in prior_for_source):
        prior_review_status = "PREVIOUSLY_REVIEWED_SAFE"
    prior_rejection_reasons = sorted({row.get("disposition_reason", "") for row in prior_for_source if row.get("review_disposition") != "PROPOSED_ACCEPTED" and row.get("disposition_reason")})
    prior_review_records = [
        {
            "category": row.get("category", ""),
            "canonical_form": row.get("proposed_canonical_form", ""),
            "status": row.get("review_disposition", ""),
            "reason": row.get("disposition_reason", ""),
        }
        for row in prior_for_source
    ]
    vocabulary_collision = surface in vocabulary
    lexical_possible = any(row.get("could_be_english_or_common_lexical_item", "").lower() == "true" for row in prior_for_source)
    name_acronym_possible = any(row.get("could_be_proper_noun_or_acronym", "").lower() == "true" for row in prior_for_source)
    risk_flags = []
    if vocabulary_collision:
        risk_flags.append("source_in_runtime_vocabulary")
    if lexical_possible:
        risk_flags.append("possible_valid_lexical_or_english_item")
    if name_acronym_possible:
        risk_flags.append("possible_personal_name_or_acronym")
    if existing_rule:
        risk_flags.append("source_already_has_runtime_curated_rule")
    case_insensitive_collision = bool(vocabulary_collision or lexical_possible or name_acronym_possible)
    if case_insensitive_collision:
        risk_flags.append("case_insensitive_match_may_rewrite_valid_source")

    entry = {
        "noisy_surface": surface,
        "case_insensitive_key": surface.casefold(),
        "canonical_form": next(iter(target_set)) if len(target_set) == 1 else "",
        "category": ";".join(CATEGORIES[category] for category in categories),
        "categories": [CATEGORIES[category] for category in categories],
        "support": int(item["occurrences"]),
        "annotation_support": dict(sorted(annotation_targets.items())),
        "reference_aligned_support": int(sum(reference_targets.values())),
        "reference_consistency": "CONSISTENT" if not reasons else "INCONSISTENT_OR_DUPLICATE",
        "reference_targets": dict(sorted(reference_targets.items())),
        "case_insensitive_reference_target_set": sorted(target_set),
        "reference_unaligned_support": int(item["reference_unaligned"]),
        "unique_contexts": len(item["contexts"]),
        "unique_full_sentence_contexts": len(item["full_contexts"]),
        "prior_review_status": prior_review_status,
        "prior_rejection_reason": " | ".join(prior_rejection_reasons),
        "prior_review_records": prior_review_records,
        "risk_flags": risk_flags,
        "case_insensitive_collision_exists": case_insensitive_collision,
        "source_in_runtime_vocabulary": vocabulary_collision,
        "source_may_be_valid_lexical_item": lexical_possible or vocabulary_collision,
        "source_may_be_personal_name_or_acronym": name_acronym_possible,
        "raw_surface_variants": dict(sorted(item["raw_surface_variants"].items())),
        "already_covered_by_existing_curated_mapping": bool(existing_rule),
        "existing_curated_key_collision_exists_case_insensitive": bool(existing_rule),
        "existing_curated_target": existing_target,
        "mapping_status": "INCLUDED_MAXIMAL" if not reasons else "EXCLUDED",
        "exclusion_reasons": reasons,
        "evaluation_label": EVALUATION_LABEL,
        "branch_label": BRANCH_LABEL,
    }
    conflict = None
    if reasons:
        conflict = {
            "noisy_surface": surface,
            "case_insensitive_key": surface.casefold(),
            "categories": entry["categories"],
            "annotation_targets": dict(sorted(annotation_targets.items())),
            "reference_targets": dict(sorted(reference_targets.items())),
            "case_insensitive_reference_target_set": sorted(target_set),
            "reference_unaligned_support": int(item["reference_unaligned"]),
            "support": int(item["occurrences"]),
            "unique_contexts": len(item["contexts"]),
            "exclusion_reasons": reasons,
            "prior_review_status": prior_review_status,
            "prior_rejection_reason": " | ".join(prior_rejection_reasons),
            "risk_flags": risk_flags,
        }
    return entry, conflict


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def build() -> dict[str, Any]:
    rows = pq.read_table(CHALLENGE).to_pylist()
    prior_inventory = _read_csv(PRIOR_INVENTORY)
    prior_index = index_prior_inventory(prior_inventory)
    vocab = {word.strip().casefold() for word in VOCAB.read_text(encoding="utf-8").splitlines() if word.strip()}
    curated_payload = json.loads(CURATED.read_text(encoding="utf-8"))
    existing = {key.casefold(): value for key, value in curated_payload.get("mappings", {}).items()}
    evidence = collect_evidence(rows)

    inventory: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, str]]] = {name: [] for name in CATEGORIES.values()}
    for surface in sorted(evidence):
        item = evidence[surface]
        entry, conflict = classify_surface(surface, item, prior_index.get(surface, []), vocab, existing)
        inventory.append(entry)
        if conflict:
            conflicts.append(conflict)
        else:
            for category in entry["categories"]:
                by_category[category].append({"noisy_form": surface, "canonical_form": entry["canonical_form"]})

    mapping_set = {"accepted": by_category}
    mapping_bytes = stable_json(mapping_set)
    mapping_hash = sha256_bytes(mapping_bytes)
    mapping_path = OUT / "maximal_mapping_set.json"
    mapping_path.write_text(json.dumps(mapping_set, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    inventory_columns = [
        "noisy_surface", "case_insensitive_key", "canonical_form", "category", "categories", "support", "annotation_support",
        "reference_aligned_support", "reference_consistency", "reference_targets", "reference_unaligned_support",
        "case_insensitive_reference_target_set",
        "unique_contexts", "unique_full_sentence_contexts", "prior_review_status", "prior_rejection_reason",
        "prior_review_records", "risk_flags", "case_insensitive_collision_exists", "source_in_runtime_vocabulary",
        "source_may_be_valid_lexical_item", "source_may_be_personal_name_or_acronym", "raw_surface_variants",
        "already_covered_by_existing_curated_mapping", "existing_curated_key_collision_exists_case_insensitive", "existing_curated_target", "mapping_status", "exclusion_reasons",
        "evaluation_label", "branch_label",
    ]
    _write_csv(OUT / "maximal_mapping_inventory.csv", inventory, inventory_columns)
    conflict_columns = [
        "noisy_surface", "case_insensitive_key", "categories", "annotation_targets", "reference_targets", "case_insensitive_reference_target_set", "reference_unaligned_support",
        "support", "unique_contexts", "exclusion_reasons", "prior_review_status", "prior_rejection_reason", "risk_flags",
    ]
    _write_csv(OUT / "conflict_report.csv", conflicts, conflict_columns)

    risk_rows = [entry for entry in inventory if entry["risk_flags"]]
    risk_columns = ["noisy_surface", "canonical_form", "category", "support", "risk_flags", "case_insensitive_collision_exists", "prior_review_status", "prior_rejection_reason", "mapping_status", "exclusion_reasons"]
    _write_csv(OUT / "risk_report.csv", risk_rows, risk_columns)

    review = json.loads(PRIOR_REVIEW.read_text(encoding="utf-8"))
    source_hashes = {str(path.relative_to(ROOT)).replace("\\", "/"): sha256_file(path) for path in [CHALLENGE, PRIOR_INVENTORY, PRIOR_REVIEW, VOCAB, CURATED]}
    counts = {
        "challenge_rows": len(rows),
        "inventory_surface_count": len(inventory),
        "included_unique_surface_count": sum(entry["mapping_status"] == "INCLUDED_MAXIMAL" for entry in inventory),
        "included_abbreviation_mapping_count": len(by_category["abbreviation"]),
        "included_spelling_variation_mapping_count": len(by_category["spelling_variation"]),
        "excluded_ambiguous_or_conflicting_surface_count": len(conflicts),
        "risky_surface_count": sum(bool(entry["risk_flags"]) for entry in inventory),
        "included_previously_reviewed_safe_count": sum(entry["mapping_status"] == "INCLUDED_MAXIMAL" and entry["prior_review_status"] == "PREVIOUSLY_REVIEWED_SAFE" for entry in inventory),
        "included_previously_rejected_count": sum(entry["mapping_status"] == "INCLUDED_MAXIMAL" and entry["prior_review_status"] == "PREVIOUSLY_REJECTED" for entry in inventory),
        "included_with_case_insensitive_collision_count": sum(entry["mapping_status"] == "INCLUDED_MAXIMAL" and entry["case_insensitive_collision_exists"] for entry in inventory),
    }
    summary = {
        "status": "MAXIMAL_MAPPING_SET_FROZEN_PRE_STAGE3",
        "evaluation_label": EVALUATION_LABEL,
        "branch_label": BRANCH_LABEL,
        "mapping_set_path": mapping_path.name,
        "mapping_set_sha256": mapping_hash,
        "mapping_set_sha256_definition": "SHA-256 of compact, key-sorted UTF-8 JSON for the full maximal_mapping_set.json object.",
        "counts": counts,
        "source_hashes": source_hashes,
        "prior_mapping_review_verdict": review.get("verdict"),
        "selection_method": "Direct normalization annotations were located by source offsets, then each occurrence was independently aligned to the frozen normalized_reference with deterministic token SequenceMatcher alignment. A surface is included only when every occurrence is reference-aligned, reference and annotation targets agree, and the casefolded surface has one target. Slang rows are omitted. Existing curated mappings with the same target are not duplicated; target collisions are excluded.",
        "stage3_results_accessed": False,
        "test_v2_accessed": False,
        "mapping_set_mutable_after_freeze": False,
    }
    (OUT / "mapping_inventory_report.json").write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (OUT / "conflict_report.json").write_text(json.dumps({"excluded_surface_count": len(conflicts), "excluded_surfaces": conflicts, "report_scope": "Ambiguous, inconsistent, unaligned, or already-covered source forms; no target was selected by majority vote."}, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (OUT / "risk_report.json").write_text(json.dumps({"risk_surface_count": len(risk_rows), "risk_surfaces": risk_rows, "note": "Risk flags are retained from the prior inventory and runtime vocabulary evidence. The branch is a tuning upper bound and is not production-safe by default."}, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    report_md = [
        "# Maximal curated inventory report",
        "",
        f"Branch: `{BRANCH_LABEL}`. Evaluation label: `{EVALUATION_LABEL}`.",
        "",
        f"Frozen mapping SHA-256: `{mapping_hash}`.",
        "",
        "| Measure | Count |",
        "|---|---:|",
    ]
    report_md.extend(f"| {key.replace('_', ' ')} | {value} |" for key, value in counts.items())
    report_md.extend([
        "",
        "Mapping candidates are grouped by casefolded surface before ambiguity checks, matching the normalizer's case-insensitive lookup key. Any surface with multiple reference targets, annotation/reference disagreement, or missing reference alignment is excluded. Existing curated keys are also compared after casefolding; same-target mappings are left to the existing rule, and different-target collisions are excluded.",
        "",
        "The inventory includes only abbreviation and spelling-variation categories. It excludes slang. Prior rejection status and reason, runtime vocabulary evidence, lexical/name/acronym risk cues, and case-insensitive collision flags remain visible in the CSV. This branch estimates a tuning-set upper bound and is not a production-safe mapping recommendation.",
        "",
        "See `maximal_mapping_inventory.csv`, `conflict_report.csv` / `.json`, and `risk_report.csv` / `.json` for row-level details.",
        "",
    ])
    (OUT / "maximal_mapping_inventory_report.md").write_text("\n".join(report_md), encoding="utf-8")

    artifacts = [mapping_path, OUT / "maximal_mapping_inventory.csv", OUT / "conflict_report.csv", OUT / "conflict_report.json", OUT / "risk_report.csv", OUT / "risk_report.json", OUT / "mapping_inventory_report.json", OUT / "maximal_mapping_inventory_report.md"]
    manifest = {
        **summary,
        "artifact_sha256": {path.name: sha256_file(path) for path in artifacts},
        "frozen_before_stage3": True,
        "frozen_before_new_stage3_scoring": True,
    }
    (OUT / "maximal_mapping_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, sort_keys=True, indent=2))
