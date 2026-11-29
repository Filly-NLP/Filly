"""Reproducibly adapt count-positive rows from Filly Dataset.xlsx.

The workbook is treated as immutable source evidence. GEC_Error_Count is the
only row-selection field; tags are derived from the canonical Stage 3 aligner
without supplying source tag/family hints. All source fields are retained.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import openpyxl
import pyarrow as pa
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
FILLY_ROOT = HERE.parents[2]
WORKSPACE_ROOT = FILLY_ROOT.parent
DEFAULT_WORKBOOK = Path.home() / "Downloads" / "Filly Dataset.xlsx"
DEFAULT_EVALUATION = FILLY_ROOT / "reports/informal_challenge_v1_20261119/synthetic_challenge_8199.parquet"
GEC_BUNDLE = WORKSPACE_ROOT / "Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119"
ALIGNER_SHA256 = "b9fb083ac25a5fc02aab280fdcf8f1366dfdce2220c6a5baa18afdb3dd21bf25"
REGISTRY_SHA256 = "ed74685cfaa1f9dc52a111ca125e547c37edbb164c9812034138a80d1c414bcf"

SHEETS = {
    "Slang_600": "SLANG",
    "Abbreviation_600": "ABBREVIATION",
    "SpellingVariation_600": "SPELLING_VARIATION",
}
HEADERS = [
    "Case_ID", "Dominant_Informal_Type", "Allocation_Group", "GEC_Error_Count",
    "GEC_Error_Family", "GEC_Transformation_Tag", "GEC_Tag_Subtype", "Raw",
    "Normalized", "GEC corrected", "Annotated_By", "Reviewed_By",
    "Annotation_Status", "Review_Status", "Annotation_Notes",
]
REQUIRED_TEXT = ("Case_ID", "Raw", "Normalized", "GEC corrected")
FAMILY_MAP = {
    "Wrong use of nang vs. ng": "ng_nang",
    "Wrong use of enclitics": "enclitic",
    "Wrong use of hyphens": "hyphen",
    "Wrong use of spaces": "space",
    "Duplicate words": "duplicate_word",
    "Morphological errors": "morphology",
    "Wrong use of punctuation marks": "punctuation",
    "Improper word casing": "casing",
    "Missing words": "missing_word",
    "Wrong use of ang/ng pronouns": "pronoun",
}
CANONICAL_SCHEMA = [
    "sample_id", "source_type", "primary_noise_type", "secondary_noise_types",
    "seen_status", "mapping_id", "mapping_source", "noise_rule", "normalized_surface",
    "informal_surface", "noise_start", "noise_end", "gold_normalization_edits_json",
    "canonical_test_row_id", "source_stage", "parent_geg_tag", "parent_geg_tags_json",
    "parent_generation_operation_json", "parent_correction_tags_json",
    "parent_error_families_json", "expected_gec_tags_json", "gec_tag_derivation",
    "gold_gec_edits_json", "gec_edit_spans_json", "gec_edit_count",
    "canonical_errorful_input", "non_normalized_input", "normalized_reference",
    "grammar_target", "noise_overlaps_gec_edit", "oracle_replay_pass", "synthetic_seed",
    "candidate_rank", "manual_validation_status",
]
SOURCE_FIELDS = {
    "Case_ID": "source_case_id",
    "Dominant_Informal_Type": "source_dominant_informal_type",
    "Allocation_Group": "source_allocation_group",
    "GEC_Error_Count": "source_gec_error_count",
    "GEC_Error_Family": "source_gec_error_family",
    "GEC_Transformation_Tag": "source_gec_transformation_tag",
    "GEC_Tag_Subtype": "source_gec_tag_subtype",
    "Raw": "source_raw",
    "Normalized": "source_normalized",
    "GEC corrected": "source_gec_corrected",
    "Annotated_By": "source_annotated_by",
    "Reviewed_By": "source_reviewed_by",
    "Annotation_Status": "source_annotation_status",
    "Review_Status": "source_review_status",
    "Annotation_Notes": "source_annotation_notes",
}
SOURCE_EXTRA_FIELDS = [
    "source_workbook", "source_sheet", "source_dataset_label", "provenance_class",
    "canonical_gec_error_family", "source_tag_valid", "derived_gec_tags_json",
    "derived_gec_families_json", "reference_alignment_status",
    "reference_alignment_audit_json", "tag_status", "family_tag_consistency",
    "source_vs_derived_classification", "integration_status", "semantic_issue_flags",
    "metadata_shift_flag", "leakage_status",
]
OUTPUTS = [
    "Filly_Dataset_GEC_Positive_Adapted.xlsx",
    "filly_manual_gec_positive_adapted.parquet",
    "manual_extension_schema_mapping.json",
    "manual_extension_data_quality_audit.json",
    "manual_extension_tag_audit.csv",
    "manual_extension_leakage_audit.csv",
    "manual_extension_exclusions.csv",
    "tag_coverage_report.json",
    "noise_distribution_report.json",
    "gec_family_distribution_report.json",
    "build_manual_extension.py",
    "test_manual_extension_adapter.py",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def text_or_none(value: Any) -> str | None:
    if value is None:
        return None
    value = str(value)
    return value if value.strip() else None


def normalize_noise_name(value: Any) -> str | None:
    text = str(value or "").strip().casefold()
    aliases = {
        "slang": "SLANG",
        "abbreviation": "ABBREVIATION",
        "spelling variation": "SPELLING_VARIATION",
    }
    return aliases.get(text)


def normalize_family(value: Any) -> str | None:
    return FAMILY_MAP.get(str(value or "").strip())


def normalized_fingerprint(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).split()).casefold()


def looks_like_sentence(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    words = text.split()
    # The observed workbook defect copies sentence text into annotator/status
    # columns. A sentence-ending mark plus five words is enough to separate the
    # affected entries from ordinary short names/status labels in this source.
    return len(text) >= 25 and len(words) >= 5 and bool(re.search(r"[.!?][\"'’)]?$", text))


def read_source(workbook_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    wb = openpyxl.load_workbook(workbook_path, read_only=False, data_only=True)
    all_rows: list[dict[str, Any]] = []
    positive: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    sheet_audit: dict[str, Any] = {}
    expected_sheets = ["README", "Sample_Size", "Methodology_Tags", *SHEETS]
    if wb.sheetnames != expected_sheets:
        raise ValueError(f"unexpected workbook sheet list: {wb.sheetnames!r}")
    for sheet_name, noise_type in SHEETS.items():
        sheet = wb[sheet_name]
        header_rows = [i for i in range(1, min(10, sheet.max_row) + 1)
                       if sheet.cell(i, 1).value == "Case_ID"]
        if header_rows != [4]:
            raise ValueError(f"expected one header row at row 4 in {sheet_name}; found {header_rows}")
        headers = [sheet.cell(4, i).value for i in range(1, len(HEADERS) + 1)]
        if headers != HEADERS:
            raise ValueError(f"source headers mismatch in {sheet_name}: {headers!r}")
        rows: list[dict[str, Any]] = []
        for row_number in range(5, sheet.max_row + 1):
            values = [sheet.cell(row_number, i).value for i in range(1, len(HEADERS) + 1)]
            if values[0] is None:
                continue
            item = dict(zip(HEADERS, values))
            item["source_sheet"] = sheet_name
            item["_source_row_number"] = row_number
            item["_noise_type"] = noise_type
            rows.append(item)
            all_rows.append(item)
            try:
                count = int(item["GEC_Error_Count"])
            except (TypeError, ValueError):
                count = None
            missing = [k for k in REQUIRED_TEXT if text_or_none(item.get(k)) is None]
            if count == 1:
                if missing:
                    exclusions.append({
                        "source_case_id": item.get("Case_ID"), "source_sheet": sheet_name,
                        "source_row_number": row_number, "source_gec_error_count": item.get("GEC_Error_Count"),
                        "exclusion_reason": "MISSING_REQUIRED_TEXT:" + ";".join(missing),
                    })
                elif normalize_noise_name(item.get("Dominant_Informal_Type")) != noise_type:
                    exclusions.append({
                        "source_case_id": item.get("Case_ID"), "source_sheet": sheet_name,
                        "source_row_number": row_number, "source_gec_error_count": item.get("GEC_Error_Count"),
                        "exclusion_reason": "INVALID_DOMINANT_INFORMAL_TYPE",
                    })
                else:
                    positive.append(item)
            else:
                exclusions.append({
                    "source_case_id": item.get("Case_ID"), "source_sheet": sheet_name,
                    "source_row_number": row_number, "source_gec_error_count": item.get("GEC_Error_Count"),
                    "exclusion_reason": "GEC_CLEAN_CONTROL" if count == 0 else "INVALID_GEC_ERROR_COUNT",
                })
        sheet_audit[sheet_name] = {
            "header_row": 4,
            "headers": headers,
            "data_rows": len(rows),
            "positive_count": sum(int(row["GEC_Error_Count"]) == 1 for row in rows),
            "control_count": sum(int(row["GEC_Error_Count"]) == 0 for row in rows),
            "allocation_group_counts": dict(Counter(str(row["Allocation_Group"]) for row in rows)),
            "positive_equal_normalized_target_count": sum(
                int(row["GEC_Error_Count"]) == 1 and row["Normalized"] == row["GEC corrected"]
                for row in rows
            ),
            "positive_morphology_none_count": sum(
                int(row["GEC_Error_Count"]) == 1
                and row["GEC_Error_Family"] == "Morphological errors"
                and str(row["GEC_Transformation_Tag"]).strip().upper() == "NONE"
                and str(row["GEC_Tag_Subtype"]).strip().upper() == "NONE"
                for row in rows
            ),
            "sheet_a1_value": sheet["A1"].value,
        }
    return all_rows, positive, {"sheet_audit": sheet_audit, "exclusions": exclusions}


def load_canonical_aligner() -> tuple[Any, dict[str, str]]:
    aligner_path = GEC_BUNDLE / "src/filly_gec/tagging/align.py"
    registry_path = GEC_BUNDLE / "src/filly_gec/tagging/balarila_registry.py"
    if sha256(aligner_path) != ALIGNER_SHA256 or sha256(registry_path) != REGISTRY_SHA256:
        raise ValueError("canonical Stage 3 alignment code hash mismatch")
    sys.path.insert(0, str(GEC_BUNDLE / "src"))
    from filly_gec.tagging.align import align_pair
    from filly_gec.tagging.balarila_registry import TAG_TO_FAMILY
    return align_pair, TAG_TO_FAMILY


def derive_alignment(source: str, target: str, align_pair: Any, tag_to_family: dict[str, str]) -> dict[str, Any]:
    # Deliberately do not pass workbook family/tag metadata to the aligner.
    try:
        aligned = align_pair(source, target)
    except Exception as exc:
        return {
            "status": "ALIGNMENT_UNRESOLVED", "tags": [], "families": [],
            "edits": [], "spans": [], "audit": [], "error": f"{type(exc).__name__}: {exc}",
        }
    tags: list[str] = []
    edits: list[dict[str, Any]] = []
    spans: list[dict[str, Any]] = []
    for index, full_label in enumerate(aligned.labels):
        if full_label in {"$KEEP", "KEEP"}:
            continue
        base = full_label.split("@", 1)[0]
        canonical = base if base.startswith("$") else f"${base}"
        tags.append(canonical)
        start, end = aligned.source_spans[index]
        token = aligned.source_tokens[index]
        audit = aligned.decision_audit[index] if index < len(aligned.decision_audit) else {}
        edit = {
            "source_index": index,
            "source_start": start,
            "source_end": end,
            "source_token": token,
            "label": full_label,
            "canonical_tag": canonical,
            "family": tag_to_family.get(canonical),
            "decision": audit,
        }
        edits.append(edit)
        spans.append({"start": start, "end": end, "source_index": index})
    unique_families = list(dict.fromkeys(tag_to_family[tag] for tag in tags if tag in tag_to_family))
    if not tags:
        status = "IDENTITY"
    elif len(tags) == 1 and tags[0] in tag_to_family:
        status = "EXACT_CANONICAL_TAG"
    elif len(tags) > 1:
        status = "MULTIPLE_ALIGNED_TAGS"
    else:
        status = "NONCANONICAL_OR_UNREGISTERED_TAG"
    return {
        "status": status,
        "tags": tags,
        "families": unique_families,
        "edits": edits,
        "spans": spans,
        "audit": list(aligned.decision_audit),
        "error": None,
        "reconstructed_text": aligned.reconstructed_text,
        "source_tokens": list(aligned.source_tokens),
        "target_tokens": list(aligned.target_tokens),
        "source_spans": [list(x) for x in aligned.source_spans],
        "target_spans": [list(x) for x in aligned.target_spans],
    }


def stable_id(row: dict[str, Any], existing_ids: set[str]) -> str:
    prefix = {"SLANG": "SLG", "ABBREVIATION": "ABB", "SPELLING_VARIATION": "SPV"}[row["_noise_type"]]
    source_id = str(row["Case_ID"])
    match = re.search(r"(\d+)$", source_id)
    if not match:
        raise ValueError(f"Case_ID lacks numeric suffix: {source_id}")
    candidate = f"MANUAL_FILLY_{prefix}-{int(match.group(1)):04d}"
    if candidate in existing_ids:
        raise ValueError(f"canonical sample ID collision: {candidate}")
    existing_ids.add(candidate)
    return candidate


def classify_tag(row: dict[str, Any], alignment: dict[str, Any], tag_to_family: dict[str, str]) -> tuple[str, str, str]:
    source_tag = text_or_none(row.get("GEC_Transformation_Tag"))
    if source_tag and source_tag.strip().upper() == "NONE":
        source_tag = None
    source_family = normalize_family(row.get("GEC_Error_Family"))
    derived_tags = alignment["tags"]
    derived_valid = alignment["status"] == "EXACT_CANONICAL_TAG"
    if len(derived_tags) == 1:
        derived_tag = derived_tags[0]
        derived_family = tag_to_family.get(derived_tag)
    else:
        derived_tag = None
        derived_family = None
    if source_tag is None:
        if derived_valid:
            return "DERIVED_VALID", "SOURCE_TAG_MISSING_DERIVED_VALID", "HIGH_TEXT_ALIGNMENT"
        if alignment["status"] == "MULTIPLE_ALIGNED_TAGS":
            return "AMBIGUOUS", "AMBIGUOUS", "LOW_MULTIPLE_EDITS"
        return "UNRESOLVED", "UNRESOLVED", "UNRESOLVED"
    if source_tag not in tag_to_family:
        return "UNRESOLVED", "UNRESOLVED", "SOURCE_TAG_UNREGISTERED"
    if not derived_valid:
        if alignment["status"] == "MULTIPLE_ALIGNED_TAGS":
            return "AMBIGUOUS", "AMBIGUOUS", "LOW_MULTIPLE_EDITS"
        return "UNRESOLVED", "UNRESOLVED", "SOURCE_TAG_CONFLICTS_WITH_ALIGNMENT"
    tag_match = source_tag == derived_tag
    family_match = source_family == derived_family
    if tag_match and family_match:
        return "RESOLVED", "MATCH", "HIGH_TEXT_ALIGNMENT"
    if family_match:
        return "RESOLVED", "FAMILY_MATCH_TAG_MISMATCH", "HIGH_TEXT_ALIGNMENT"
    if tag_match:
        return "RESOLVED", "TAG_MATCH_FAMILY_MISMATCH", "HIGH_TEXT_ALIGNMENT"
    return "RESOLVED", "FAMILY_AND_TAG_MISMATCH", "HIGH_TEXT_ALIGNMENT"


def detect_metadata_shift(row: dict[str, Any]) -> tuple[bool, list[str]]:
    fields = [name for name in ("Annotated_By", "Reviewed_By", "Annotation_Status", "Review_Status")
              if looks_like_sentence(row.get(name))]
    return bool(fields), fields


def make_leakage_audit(rows: list[dict[str, Any]], evaluation_path: Path) -> list[dict[str, Any]]:
    existing = pq.read_table(evaluation_path).to_pylist()
    result: list[dict[str, Any]] = []
    eval_fields = {
        "Raw": ("non_normalized_input", "sample_id"),
        "Normalized": ("normalized_reference", "sample_id"),
        "GEC corrected": ("grammar_target", "sample_id"),
    }
    indexes: dict[str, tuple[dict[str, list[str]], dict[str, list[str]]]] = {}
    for source_field, (eval_field, id_field) in eval_fields.items():
        exact: dict[str, list[str]] = defaultdict(list)
        fingerprints: dict[str, list[str]] = defaultdict(list)
        for existing_row in existing:
            other = existing_row.get(eval_field)
            if isinstance(other, str):
                identifier = str(existing_row.get(id_field, ""))
                exact[other].append(identifier)
                fingerprints[normalized_fingerprint(other)].append(identifier)
        indexes[source_field] = (exact, fingerprints)
    for row in rows:
        canonical_id = row.get("_canonical_id")
        for source_field, (eval_field, id_field) in eval_fields.items():
            value = str(row[source_field])
            fp = normalized_fingerprint(value)
            exact, fingerprints = indexes[source_field]
            match_ids = exact.get(value)
            if match_ids:
                match_type = f"EXACT_{source_field.upper().replace(' ', '_')}"
            else:
                match_ids = fingerprints.get(fp, [])
                match_type = f"WHITESPACE_CASEFOLD_{source_field.upper().replace(' ', '_')}" if match_ids else ""
            for matched_id in match_ids:
                result.append({
                    "row_id": canonical_id,
                    "source_case_id": row["Case_ID"],
                    "comparison_source": str(evaluation_path),
                    "match_type": match_type,
                    "matched_id": matched_id,
                    "decision": "RETAIN_AND_FLAG",
                    "rationale": "Overlap is disclosed; the manual row is preserved for source-stratified audit.",
                })
    return result


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    if not columns:
        columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_records(positive: list[dict[str, Any]], evaluation_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    align_pair, tag_to_family = load_canonical_aligner()
    existing_ids = {str(r["sample_id"]) for r in pq.read_table(evaluation_path, columns=["sample_id"]).to_pylist()}
    output: list[dict[str, Any]] = []
    tag_audit: list[dict[str, Any]] = []
    for row in positive:
        sample_id = stable_id(row, existing_ids)
        row["_canonical_id"] = sample_id
        noise_type = row["_noise_type"]
        alignment = derive_alignment(str(row["Normalized"]), str(row["GEC corrected"]), align_pair, tag_to_family)
        tag_status, classification, confidence = classify_tag(row, alignment, tag_to_family)
        metadata_shift, metadata_fields = detect_metadata_shift(row)
        source_tag = text_or_none(row.get("GEC_Transformation_Tag"))
        if source_tag and source_tag.strip().upper() == "NONE":
            source_tag = None
        source_family = normalize_family(row.get("GEC_Error_Family"))
        source_tag_valid = bool(source_tag and source_tag in tag_to_family)
        semantic_issues: list[str] = []
        if row["Normalized"] == row["GEC corrected"]:
            semantic_issues.append("NORMALIZED_EQUALS_GEC_TARGET")
        if source_tag and not source_tag_valid:
            semantic_issues.append("SOURCE_TAG_UNREGISTERED")
        if source_tag_valid and source_family != tag_to_family[source_tag]:
            semantic_issues.append("SOURCE_FAMILY_TAG_CONFLICT")
        if classification in {"FAMILY_MATCH_TAG_MISMATCH", "TAG_MATCH_FAMILY_MISMATCH", "FAMILY_AND_TAG_MISMATCH"}:
            semantic_issues.append("SOURCE_VS_DERIVED_TAG_FAMILY_MISMATCH")
        if tag_status in {"UNRESOLVED", "AMBIGUOUS"}:
            semantic_issues.append(tag_status)
        if metadata_shift:
            semantic_issues.append("ANNOTATOR_METADATA_SHIFT_SUSPECTED")
        integration_status = "ACCEPTED_WITH_ISSUES" if semantic_issues else "ACCEPTED"
        source_values = {SOURCE_FIELDS[k]: row.get(k) for k in HEADERS}
        source_values["source_gec_error_count"] = int(row["GEC_Error_Count"])
        raw_tags = [source_tag] if source_tag else []
        source_families = [source_family] if source_family else []
        canonical: dict[str, Any] = {
            "sample_id": sample_id,
            "source_type": "manual_excel",
            "primary_noise_type": noise_type,
            "secondary_noise_types": "[]",
            "seen_status": "MANUAL_SOURCE",
            "mapping_id": None,
            "mapping_source": None,
            "noise_rule": None,
            "normalized_surface": None,
            "informal_surface": None,
            "noise_start": None,
            "noise_end": None,
            "gold_normalization_edits_json": None,
            "canonical_test_row_id": sample_id,
            "source_stage": "manual_excel",
            "parent_geg_tag": source_tag,
            "parent_geg_tags_json": stable_json(raw_tags),
            "parent_generation_operation_json": None,
            "parent_correction_tags_json": stable_json(raw_tags),
            "parent_error_families_json": stable_json(source_families),
            "expected_gec_tags_json": stable_json(raw_tags),
            "gec_tag_derivation": "project_gec_alignment_text_only",
            "gold_gec_edits_json": stable_json(alignment["edits"]),
            "gec_edit_spans_json": stable_json(alignment["spans"]),
            "gec_edit_count": len(alignment["edits"]),
            "canonical_errorful_input": row["Normalized"],
            "non_normalized_input": row["Raw"],
            "normalized_reference": row["Normalized"],
            "grammar_target": row["GEC corrected"],
            "noise_overlaps_gec_edit": None,
            "oracle_replay_pass": alignment.get("reconstructed_text") == row["GEC corrected"],
            "synthetic_seed": None,
            "candidate_rank": None,
            "manual_validation_status": None,
            **source_values,
            "source_workbook": str(DEFAULT_WORKBOOK),
            "source_sheet": row["source_sheet"],
            "source_dataset_label": "FILLY_MANUAL_GEC_POSITIVE_EXTENSION",
            "provenance_class": "MANUAL_GEC_POSITIVE_EXTENSION",
            "canonical_gec_error_family": source_family,
            "source_tag_valid": source_tag_valid,
            "derived_gec_tags_json": stable_json(alignment["tags"]),
            "derived_gec_families_json": stable_json(alignment["families"]),
            "reference_alignment_status": alignment["status"],
            "reference_alignment_audit_json": stable_json({
                "decision_audit": alignment["audit"],
                "source_tokens": alignment.get("source_tokens", []),
                "target_tokens": alignment.get("target_tokens", []),
                "source_spans": alignment.get("source_spans", []),
                "target_spans": alignment.get("target_spans", []),
                "error": alignment.get("error"),
            }),
            "tag_status": tag_status,
            "family_tag_consistency": "CONSISTENT" if source_tag_valid and source_family == tag_to_family[source_tag] else "CONFLICT_OR_MISSING",
            "source_vs_derived_classification": classification,
            "integration_status": integration_status,
            "semantic_issue_flags": stable_json(semantic_issues),
            "metadata_shift_flag": stable_json(metadata_fields),
            "leakage_status": "PENDING_EXACT_AUDIT",
        }
        output.append(canonical)
        tag_audit.append({
            "sample_id": sample_id,
            "source_case_id": row["Case_ID"],
            "source_sheet": row["source_sheet"],
            "primary_noise_type": noise_type,
            "source_gec_error_family": row["GEC_Error_Family"],
            "canonical_source_family": source_family,
            "source_gec_transformation_tag": row["GEC_Transformation_Tag"],
            "canonical_source_tag": source_tag,
            "source_tag_valid": source_tag_valid,
            "derived_alignment_tags_json": stable_json(alignment["tags"]),
            "derived_alignment_families_json": stable_json(alignment["families"]),
            "alignment_status": alignment["status"],
            "tag_status": tag_status,
            "family_tag_consistency": "CONSISTENT" if source_tag_valid and source_family == tag_to_family[source_tag] else "CONFLICT_OR_MISSING",
            "source_vs_derived_classification": classification,
            "derivation_confidence": confidence,
            "normalized_reference": row["Normalized"],
            "grammar_target": row["GEC corrected"],
            "alignment_evidence_json": stable_json(alignment["edits"]),
            "issue_flags_json": stable_json(semantic_issues),
            "adjudication_rationale": (
                "Preserve the declared workbook values. Derived tags use text-only project alignment; "
                "no family/tag hint was passed to the aligner. Identity alignment leaves the declared "
                "positive annotation unresolved for exact-tag scoring."
                if row["Normalized"] == row["GEC corrected"] else
                "Preserve declared workbook values; text-only canonical alignment is recorded separately."
            ),
        })
    return output, tag_audit, {"tag_to_family": tag_to_family}


def make_schema_mapping() -> dict[str, Any]:
    mapping = {
        "Case_ID": "sample_id; canonical_test_row_id; source_case_id",
        "Dominant_Informal_Type": "primary_noise_type",
        "Raw": "non_normalized_input",
        "Normalized": "normalized_reference; canonical_errorful_input",
        "GEC corrected": "grammar_target",
        "GEC_Error_Family": "canonical_gec_error_family; parent_error_families_json preserves mapped source declaration",
        "GEC_Transformation_Tag": "expected_gec_tags_json preserves source declaration; derived_gec_tags_json is text-only alignment result",
        "GEC_Tag_Subtype": "source_gec_tag_subtype",
        "GEC_Error_Count": "source_gec_error_count; inclusion filter equals numeric 1",
    }
    for source_name, canonical_name in SOURCE_FIELDS.items():
        existing = mapping.get(source_name)
        mapping[source_name] = f"{existing}; {canonical_name}" if existing else canonical_name
    return {
        "schema_version": "filly-manual-extension-mapping-v1",
        "existing_evaluation_schema_source": str(DEFAULT_EVALUATION),
        "canonical_columns": CANONICAL_SCHEMA,
        "source_columns": list(SOURCE_FIELDS.values()),
        "mapping": mapping,
        "normalization_reference_is_gold_only": True,
        "gec_inference_input_fields": ["inference_id", "sample_id", "condition", "model_input"],
        "tag_derivation": {
            "aligner": str(GEC_BUNDLE / "src/filly_gec/tagging/align.py"),
            "aligner_sha256": ALIGNER_SHA256,
            "registry_sha256": REGISTRY_SHA256,
            "metadata_passed_to_aligner": False,
            "source_pair": "Normalized -> GEC corrected",
        },
    }


def write_xlsx(path: Path, rows: list[dict[str, Any]], tag_audit: list[dict[str, Any]],
               mapping: dict[str, Any], quality: dict[str, Any], exclusions: list[dict[str, Any]],
               distributions: dict[str, Any]) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    wb = openpyxl.Workbook()
    data_ws = wb.active
    data_ws.title = "Adapted_Positive_Rows"
    display_cols = CANONICAL_SCHEMA + list(SOURCE_FIELDS.values()) + SOURCE_EXTRA_FIELDS
    # Source compatibility columns appear first; source rows remain readable.
    display_cols = ["sample_id", "source_case_id", "source_sheet", "primary_noise_type",
                    "source_gec_error_count", "non_normalized_input", "normalized_reference",
                    "grammar_target", "source_gec_error_family", "source_gec_transformation_tag",
                    "derived_gec_tags_json", "reference_alignment_status", "tag_status",
                    "source_vs_derived_classification", "integration_status", "semantic_issue_flags"] + [
                    c for c in CANONICAL_SCHEMA + list(SOURCE_FIELDS.values()) + SOURCE_EXTRA_FIELDS
                    if c not in {"sample_id", "source_case_id", "source_sheet", "primary_noise_type",
                                 "source_gec_error_count", "non_normalized_input", "normalized_reference",
                                 "grammar_target", "source_gec_error_family", "source_gec_transformation_tag",
                                 "derived_gec_tags_json", "reference_alignment_status", "tag_status",
                                 "source_vs_derived_classification", "integration_status", "semantic_issue_flags"}]
    data_ws.append(display_cols)
    for row in rows:
        data_ws.append([row.get(col) for col in display_cols])
    table_audit = [("Audit item", "Result")]
    for key, value in quality.items():
        if isinstance(value, (dict, list)):
            value = stable_json(value)
        table_audit.append((key, value))
    audit_ws = wb.create_sheet("Data_Quality_Audit")
    for row in table_audit:
        audit_ws.append(list(row))
    mapping_ws = wb.create_sheet("Schema_Mapping")
    mapping_ws.append(["Source field", "Canonical or audit field"])
    for key, value in mapping["mapping"].items():
        mapping_ws.append([key, value])
    tag_ws = wb.create_sheet("Tag_Audit")
    tag_cols = list(tag_audit[0]) if tag_audit else []
    tag_ws.append(tag_cols)
    for row in tag_audit:
        tag_ws.append([row.get(c) for c in tag_cols])
    dist_ws = wb.create_sheet("Distribution_Summary")
    dist_ws.append(["Distribution", "Value", "Count"])
    for group_name, group in distributions.items():
        for key, count in group.items():
            dist_ws.append([group_name, key, count])
    for ws in wb.worksheets:
        ws.sheet_view.showGridLines = False
        ws.freeze_panes = "B2" if ws.max_column > 2 else "A2"
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.fill = PatternFill("solid", fgColor="1F4E78")
            cell.font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.row_dimensions[1].height = 36
        for col_idx in range(1, ws.max_column + 1):
            header = str(ws.cell(1, col_idx).value or "")
            sample_values = [str(ws.cell(i, col_idx).value or "") for i in range(2, min(ws.max_row, 30) + 1)]
            width = min(56, max(12, len(header) + 2, min(52, max((len(x) for x in sample_values), default=10))))
            ws.column_dimensions[get_column_letter(col_idx)].width = width
        for row_cells in ws.iter_rows(min_row=2):
            for cell in row_cells:
                cell.font = Font(name="Arial", size=10, color="1F2937")
                cell.alignment = Alignment(vertical="top", wrap_text=False)
        if ws.max_row > 1 and ws.max_column > 0:
            ws.row_dimensions[1].height = 40
    # Keep the discrepancy visible in the working view.
    issue_col = display_cols.index("semantic_issue_flags") + 1
    data_ws.column_dimensions[get_column_letter(issue_col)].width = 42
    wb.save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, default=DEFAULT_WORKBOOK)
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    workbook_path = args.workbook.resolve()
    evaluation_path = args.evaluation.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    to_write = [name for name in OUTPUTS if name != "build_manual_extension.py" and name != "test_manual_extension_adapter.py"]
    existing = [name for name in to_write if (out / name).exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing artifacts: {existing}")
    if not workbook_path.is_file() or not evaluation_path.is_file():
        raise FileNotFoundError("workbook or canonical evaluation dataset not found")
    workbook_hash = sha256(workbook_path)
    evaluation_hash = sha256(evaluation_path)
    existing_table = pq.read_table(evaluation_path)
    existing_schema = [(field.name, str(field.type)) for field in existing_table.schema]
    original_rows, positives, read_audit = read_source(workbook_path)
    all_input_count = len(original_rows)
    exclusions = read_audit["exclusions"]
    if all_input_count != 1800:
        raise ValueError(f"expected 1,800 source records; found {all_input_count}")
    if sum(int(row["GEC_Error_Count"]) == 1 for row in original_rows) != 900:
        raise ValueError("count-positive source support must be 900 before validation exclusions")
    if len(positives) != 900:
        raise ValueError(f"accepted positive rows must be 900 absent actual critical-field exclusions; found {len(positives)}")
    if len(existing_table.schema) != len(CANONICAL_SCHEMA) or [f.name for f in existing_table.schema] != CANONICAL_SCHEMA:
        raise ValueError("canonical evaluation schema changed; inspect mapping before proceeding")
    adapted, tag_audit, aligner_meta = build_records(positives, evaluation_path)
    # Preserve row-level source count and all exact source text values.
    if any(row["source_gec_error_count"] != 1 for row in adapted):
        raise ValueError("a GEC-clean or invalid row entered the positive dataset")
    if len({row["sample_id"] for row in adapted}) != len(adapted):
        raise ValueError("canonical ID collision")
    leakage = make_leakage_audit(positives, evaluation_path)
    leakage_by_row = Counter(record["row_id"] for record in leakage)
    for row in adapted:
        row["leakage_status"] = "EXACT_OR_FINGERPRINT_OVERLAP" if leakage_by_row[row["sample_id"]] else "NO_EVAL_OVERLAP_FOUND"
    # Added source/audit columns have explicit types; canonical 35-column schema stays in order.
    canonical_schema = existing_table.schema
    source_schema = [
        pa.field("source_case_id", pa.string()), pa.field("source_dominant_informal_type", pa.string()),
        pa.field("source_allocation_group", pa.string()), pa.field("source_gec_error_count", pa.int64()),
        pa.field("source_gec_error_family", pa.string()), pa.field("source_gec_transformation_tag", pa.string()),
        pa.field("source_gec_tag_subtype", pa.string()), pa.field("source_raw", pa.string()),
        pa.field("source_normalized", pa.string()), pa.field("source_gec_corrected", pa.string()),
        pa.field("source_annotated_by", pa.string()), pa.field("source_reviewed_by", pa.string()),
        pa.field("source_annotation_status", pa.string()), pa.field("source_review_status", pa.string()),
        pa.field("source_annotation_notes", pa.string()),
    ]
    extra_schema = [pa.field(name, pa.bool_() if name == "source_tag_valid" else pa.string()) for name in SOURCE_EXTRA_FIELDS]
    schema = pa.schema(list(canonical_schema) + source_schema + extra_schema)
    table = pa.Table.from_pylist(adapted, schema=schema)
    parquet_path = out / "filly_manual_gec_positive_adapted.parquet"
    pq.write_table(table, parquet_path, compression="zstd", version="2.6", row_group_size=512)
    # Write a second time to a temporary sibling and compare bytes for deterministic serialization.
    temp_path = out / ".manual_extension_determinism_check.parquet"
    pq.write_table(table, temp_path, compression="zstd", version="2.6", row_group_size=512)
    if sha256(parquet_path) != sha256(temp_path):
        temp_path.unlink(missing_ok=True)
        raise ValueError("Parquet output is not byte deterministic")
    temp_path.unlink()

    raw_aligner_label_counts = Counter(tag for row in tag_audit for tag in json.loads(row["derived_alignment_tags_json"]))
    tag_counts = Counter(
        tag for row in tag_audit
        if row["alignment_status"] == "EXACT_CANONICAL_TAG"
        for tag in json.loads(row["derived_alignment_tags_json"])
    )
    family_counts = Counter(str(row["canonical_source_family"] or "UNMAPPED") for row in tag_audit)
    derived_family_counts = Counter(
        family for row in tag_audit
        if row["alignment_status"] == "EXACT_CANONICAL_TAG"
        for family in json.loads(row["derived_alignment_families_json"])
    )
    noise_counts = Counter(row["primary_noise_type"] for row in tag_audit)
    tag_status_counts = Counter(row["tag_status"] for row in tag_audit)
    mismatch_count = sum(row["source_vs_derived_classification"] in {
        "FAMILY_MATCH_TAG_MISMATCH", "TAG_MATCH_FAMILY_MISMATCH", "FAMILY_AND_TAG_MISMATCH"
    } for row in tag_audit)
    source_valid = sum(row["source_tag_valid"] for row in tag_audit)
    derived_valid = sum(row["alignment_status"] == "EXACT_CANONICAL_TAG" for row in tag_audit)
    exact_tag_coverage = derived_valid / len(tag_audit) if tag_audit else 0
    metadata_field_counts = Counter(
        field for row in tag_audit for field in json.loads(row["issue_flags_json"])
        if field == "ANNOTATOR_METADATA_SHIFT_SUSPECTED"
    )
    by_tag_audit_status = Counter(row["source_vs_derived_classification"] for row in tag_audit)
    tag_coverage = {
        "source_rows": all_input_count,
        "positive_rows_selected": len(positives),
        "accepted_rows": len(adapted),
        "source_tag_valid_rows": source_valid,
        "source_tag_valid_percentage": 100 * source_valid / len(adapted) if adapted else None,
        "derived_exact_canonical_tag_rows": derived_valid,
        "derived_exact_tag_coverage_percentage": 100 * exact_tag_coverage,
        "derived_exact_tag_coverage_proportion": exact_tag_coverage,
        "unresolved_tag_rows": tag_status_counts.get("UNRESOLVED", 0),
        "ambiguous_tag_rows": tag_status_counts.get("AMBIGUOUS", 0),
        "source_vs_derived_mismatch_rows": mismatch_count,
        "unresolved_or_ambiguous_rows_not_counted_as_mismatches": tag_status_counts.get("UNRESOLVED", 0) + tag_status_counts.get("AMBIGUOUS", 0),
        "source_vs_derived_classification_counts": dict(by_tag_audit_status),
        "tag_status_counts": dict(tag_status_counts),
        "derived_tag_counts": dict(tag_counts),
        "raw_aligner_label_counts_including_unregistered_fallbacks": [
            {"label": label, "count": count} for label, count in sorted(raw_aligner_label_counts.items())
        ],
        "source_family_counts": dict(family_counts),
        "derived_registered_family_counts": dict(derived_family_counts),
        "noise_type_counts": dict(noise_counts),
        "known_slang_morphology_none_count": read_audit["sheet_audit"]["Slang_600"]["positive_morphology_none_count"],
        "warning": "Rows with unresolved text alignment remain in the adaptation but are excluded from exact-tag denominators.",
    }
    quality = {
        "status": "SOURCE_AUDITED_WITH_SEMANTIC_ISSUE",
        "source_workbook": str(workbook_path),
        "source_workbook_sha256": workbook_hash,
        "source_dataset_records": all_input_count,
        "expected_sheet_names": ["README", "Sample_Size", "Methodology_Tags", *SHEETS],
        "sheet_audit": read_audit["sheet_audit"],
        "positive_rows_before_quarantine": sum(int(row["GEC_Error_Count"]) == 1 for row in original_rows),
        "accepted_positive_rows": len(adapted),
        "accepted_by_noise_type": dict(noise_counts),
        "controls_excluded": sum(1 for row in exclusions if row["exclusion_reason"] == "GEC_CLEAN_CONTROL"),
        "positive_rows_quarantined": sum(1 for row in exclusions if row["exclusion_reason"] != "GEC_CLEAN_CONTROL"),
        "quarantine_reasons": dict(Counter(row["exclusion_reason"] for row in exclusions if row["exclusion_reason"] != "GEC_CLEAN_CONTROL")),
        "normalized_equals_gec_target_rows": [row["Case_ID"] for row in positives if row["Normalized"] == row["GEC corrected"]],
        "normalized_equals_gec_target_policy": "Preserved in adapted rows and flagged; no source value or gold target is repaired.",
        "allocation_group_is_selection_authority": False,
        "positive_row_selector": "numeric GEC_Error_Count == 1, then critical-field and dominant-noise validation",
        "slang_allocation_group_issue": "All Slang rows say GEC CLEAN; authoritative count field was used.",
        "metadata_shift_suspect_count": sum(bool(json.loads(r["metadata_shift_flag"])) for r in adapted),
        "metadata_shift_suspect_ids": [r["source_case_id"] for r in adapted if json.loads(r["metadata_shift_flag"])],
        "slg_0060": next(({
            "source_case_id": r["source_case_id"], "source_family": r["source_gec_error_family"],
            "source_tag": r["source_gec_transformation_tag"],
            "derived_tags": json.loads(r["derived_gec_tags_json"]),
            "classification": r["source_vs_derived_classification"],
            "rationale": "Source family/tag are preserved. Any mismatch is reported, never silently corrected.",
        } for r in adapted if r["source_case_id"] == "SLG-0060"), None),
        "existing_evaluation_dataset": str(evaluation_path),
        "existing_evaluation_sha256": evaluation_hash,
        "existing_evaluation_rows": existing_table.num_rows,
        "existing_evaluation_schema": existing_schema,
        "tag_coverage": tag_coverage,
        "leakage_match_rows": len(leakage),
        "leakage_matched_sample_count": len(leakage_by_row),
        "text_preservation_check": "Exact source values copied into source_raw/source_normalized/source_gec_corrected; canonical raw/reference/target fields equal these values.",
        "unsearched_leakage_sources": ["GEC TRAIN/DEV and previous diagnostic suites are not included in this first-stage adapter audit."],
        "candidate_d_status": "Frozen externally; no normalizer was invoked by this adapter.",
    }
    distributions = {
        "noise_type": dict(noise_counts),
        "source_tag": dict(Counter(str(row["source_gec_transformation_tag"]) for row in tag_audit)),
        "derived_tag": dict(tag_counts),
        "source_gec_family": dict(family_counts),
        "derived_registered_gec_family": dict(derived_family_counts),
        "tag_status": dict(tag_status_counts),
    }
    family_distribution = {
        "source_family_counts": dict(family_counts),
        "derived_registered_family_counts": dict(derived_family_counts),
        "source_family_by_noise_type": {
            noise: dict(Counter(str(r["canonical_source_family"] or "UNMAPPED") for r in tag_audit
                                if r["primary_noise_type"] == noise))
            for noise in sorted(noise_counts)
        },
        "source_row_support": len(tag_audit),
        "derived_exact_alignment_support": derived_valid,
    }
    schema_mapping = make_schema_mapping()
    schema_mapping["source_workbook"] = str(workbook_path)
    schema_mapping["source_workbook_sha256"] = workbook_hash
    schema_mapping["existing_evaluation_sha256"] = evaluation_hash
    schema_mapping["existing_evaluation_rows"] = existing_table.num_rows
    schema_mapping["candidate_d"] = "Candidate D is applied by the separate frozen-normalization step, after adapter creation."

    write_csv(out / "manual_extension_tag_audit.csv", tag_audit)
    write_csv(out / "manual_extension_leakage_audit.csv", leakage,
              ["row_id", "source_case_id", "comparison_source", "match_type", "matched_id", "decision", "rationale"])
    write_csv(out / "manual_extension_exclusions.csv", exclusions)
    (out / "manual_extension_schema_mapping.json").write_text(json.dumps(schema_mapping, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "manual_extension_data_quality_audit.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "tag_coverage_report.json").write_text(json.dumps(tag_coverage, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "noise_distribution_report.json").write_text(json.dumps(distributions, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "gec_family_distribution_report.json").write_text(json.dumps(family_distribution, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_xlsx(out / "Filly_Dataset_GEC_Positive_Adapted.xlsx", adapted, tag_audit, schema_mapping, quality, exclusions, distributions)
    print(json.dumps({
        "status": quality["status"], "source_rows": all_input_count, "accepted_positive_rows": len(adapted),
        "excluded_controls": quality["controls_excluded"], "equality_rows": quality["normalized_equals_gec_target_rows"],
        "unresolved_tag_rows": tag_coverage["unresolved_tag_rows"], "exact_tag_coverage": exact_tag_coverage,
        "parquet_sha256": sha256(parquet_path), "workbook_sha256": sha256(out / "Filly_Dataset_GEC_Positive_Adapted.xlsx"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
