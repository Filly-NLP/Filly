"""Reassess multi-edit rows without modifying the frozen adapter artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
INPUT = HERE / "adapter_v3/filly_manual_gec_positive_adapted.parquet"
OUT = HERE / "adapter_v3"
EXPECTED_INPUT_SHA256 = "88997b7a8aff7ad58f9d207164f2cf55738478cbc862d6f79259741484aaa48b"
GEC_SRC = HERE.parents[3] / "Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119/src"
ALIGNER_SHA256 = "b9fb083ac25a5fc02aab280fdcf8f1366dfdce2220c6a5baa18afdb3dd21bf25"
REGISTRY_SHA256 = "ed74685cfaa1f9dc52a111ca125e547c37edbb164c9812034138a80d1c414bcf"
CSV_OUTPUT = OUT / "manual_extension_tag_alignment_reassessment_v2.csv"
JSON_OUTPUT = OUT / "tag_coverage_reassessment_v2.json"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def j(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def main() -> None:
    if CSV_OUTPUT.exists() or JSON_OUTPUT.exists():
        raise FileExistsError("refusing to overwrite a prior reassessment")
    if digest(INPUT) != EXPECTED_INPUT_SHA256:
        raise ValueError("input adapted Parquet hash differs from the v3 artifact")
    aligner_path = GEC_SRC / "filly_gec/tagging/align.py"
    registry_path = GEC_SRC / "filly_gec/tagging/balarila_registry.py"
    if digest(aligner_path) != ALIGNER_SHA256 or digest(registry_path) != REGISTRY_SHA256:
        raise ValueError("canonical aligner or registry hash mismatch")
    sys.path.insert(0, str(GEC_SRC))
    from filly_gec.tagging.align import align_pair
    from filly_gec.tagging.balarila_registry import TAG_TO_FAMILY

    rows = pq.read_table(INPUT).to_pylist()
    if len(rows) != 900:
        raise ValueError(f"expected 900 source rows, found {len(rows)}")
    audits = []
    all_edit_tag_counts = Counter()
    all_edit_family_counts = Counter()
    full_row_tag_counts = Counter()
    full_row_family_counts = Counter()
    class_counts = Counter()
    status_counts = Counter()
    exact_single = exact_multi = mixed_multi = fallback_multi = fallback_single = identity = align_errors = 0
    for row in rows:
        try:
            aligned = align_pair(row["normalized_reference"], row["grammar_target"])
            replay = aligned.reconstructed_text == row["grammar_target"]
            edits = []
            for idx, label in enumerate(aligned.labels):
                if label in {"$KEEP", "KEEP"}:
                    continue
                tag = label.split("@", 1)[0]
                if not tag.startswith("$"):
                    tag = "$" + tag
                start, end = aligned.source_spans[idx]
                decision = aligned.decision_audit[idx] if idx < len(aligned.decision_audit) else {}
                edits.append({
                    "source_index": idx,
                    "source_start": start,
                    "source_end": end,
                    "source_token": aligned.source_tokens[idx],
                    "label": label,
                    "canonical_tag": tag,
                    "family": TAG_TO_FAMILY.get(tag),
                    "registered": tag in TAG_TO_FAMILY,
                    "decision": decision,
                })
        except Exception as exc:
            replay = False
            edits = []
            align_errors += 1
            error = f"{type(exc).__name__}: {exc}"
        else:
            error = None
        tags = [e["canonical_tag"] for e in edits]
        registered = [e["canonical_tag"] for e in edits if e["registered"]]
        fallback = [e["canonical_tag"] for e in edits if not e["registered"]]
        source_tag = row["source_gec_transformation_tag"]
        if isinstance(source_tag, str) and source_tag.strip().upper() == "NONE":
            source_tag = None
        source_family = row["canonical_gec_error_family"]
        if not edits and replay:
            interpretation = "IDENTITY_ALIGNMENT_NO_GOLD_EDIT"
            identity += 1
        elif replay and len(edits) == 1 and len(registered) == 1:
            interpretation = "EXACT_SINGLE_REGISTERED_TAG"
            exact_single += 1
        elif replay and len(edits) > 1 and len(registered) == len(edits):
            interpretation = "EXACT_MULTIPLE_REGISTERED_TAGS_DETERMINISTIC"
            exact_multi += 1
        elif replay and len(edits) > 1 and registered and fallback:
            interpretation = "EXACT_MULTI_EDIT_MIXED_REGISTERED_AND_FALLBACK"
            mixed_multi += 1
        elif replay and len(edits) > 1 and fallback and not registered:
            interpretation = "EXACT_MULTI_EDIT_UNREGISTERED_FALLBACK_ONLY"
            fallback_multi += 1
        elif replay and len(edits) == 1 and fallback:
            interpretation = "EXACT_SINGLE_UNREGISTERED_FALLBACK"
            fallback_single += 1
        else:
            interpretation = "ALIGNMENT_ERROR_OR_UNCLASSIFIED"
        status_counts[interpretation] += 1
        for edit in edits:
            if edit["registered"]:
                all_edit_tag_counts[edit["canonical_tag"]] += 1
                all_edit_family_counts[edit["family"]] += 1
        if interpretation in {"EXACT_SINGLE_REGISTERED_TAG", "EXACT_MULTIPLE_REGISTERED_TAGS_DETERMINISTIC"}:
            full_row_tag_counts.update(registered)
            full_row_family_counts.update([e["family"] for e in edits if e["registered"]])
        if interpretation == "EXACT_SINGLE_REGISTERED_TAG":
            corrected_tag_status = "RESOLVED_SINGLE_REGISTERED"
            correction_reason = "One deterministic edit with a registered canonical tag and exact target replay."
        elif interpretation == "EXACT_MULTIPLE_REGISTERED_TAGS_DETERMINISTIC":
            corrected_tag_status = "RESOLVED_MULTIPLE_REGISTERED"
            correction_reason = "Multiple deterministic registered edits with exact target replay; v3 AMBIGUOUS label was caused only by edit count."
        elif interpretation == "EXACT_MULTI_EDIT_MIXED_REGISTERED_AND_FALLBACK":
            corrected_tag_status = "PARTIAL_REGISTERED_WITH_FALLBACK"
            correction_reason = "Registered edit spans are deterministic, but the full row includes unregistered lexical fallback labels."
        elif interpretation in {"EXACT_SINGLE_UNREGISTERED_FALLBACK", "EXACT_MULTI_EDIT_UNREGISTERED_FALLBACK_ONLY"}:
            corrected_tag_status = "UNRESOLVED_UNREGISTERED_FALLBACK"
            correction_reason = "Text alignment replays exactly, but the aligned edit label is outside the canonical registered tag ontology."
        elif interpretation == "IDENTITY_ALIGNMENT_NO_GOLD_EDIT":
            corrected_tag_status = "UNRESOLVED_IDENTITY_CONFLICT"
            correction_reason = "Source declares one GEC error, but Normalized equals GEC corrected and text-only alignment yields no edit."
        else:
            corrected_tag_status = "UNRESOLVED_ALIGNMENT_ERROR"
            correction_reason = "Canonical aligner did not produce a classifiable exact replay."

        if not source_tag:
            if registered:
                source_relation = "SOURCE_TAG_MISSING_DERIVED_VALID"
            else:
                source_relation = "SOURCE_TAG_MISSING_NO_REGISTERED_TAG"
        elif source_tag in tags and source_tag in TAG_TO_FAMILY and source_family == TAG_TO_FAMILY[source_tag]:
            source_relation = "DECLARED_TAG_AND_FAMILY_MATCH_DERIVED_EDIT"
        elif source_tag in tags and source_tag in TAG_TO_FAMILY:
            source_relation = "DECLARED_TAG_MATCHES_BUT_SOURCE_FAMILY_CONFLICTS"
        elif any(tag in TAG_TO_FAMILY and TAG_TO_FAMILY[tag] == source_family for tag in registered):
            source_relation = "DERIVED_FAMILY_MATCHES_BUT_TAG_DIFFERS"
        else:
            source_relation = "DECLARED_TAG_NOT_PRESENT_IN_DERIVED_ALIGNMENT"
        class_counts[source_relation] += 1
        source_edit_count = int(row["source_gec_error_count"] or 0)
        count_relation = (
            "COUNT_MATCHES_LABEL_COUNT" if source_edit_count == len(edits)
            else "COUNT_ONE_BUT_MULTIPLE_ALIGNED_TOKEN_LABELS" if source_edit_count == 1 and len(edits) > 1
            else "COUNT_ONE_BUT_IDENTITY_ALIGNMENT" if source_edit_count == 1 and len(edits) == 0
            else "COUNT_DIFFERS_FROM_ALIGNED_LABELS"
        )
        audits.append({
            "sample_id": row["sample_id"],
            "source_case_id": row["source_case_id"],
            "source_sheet": row["source_sheet"],
            "primary_noise_type": row["primary_noise_type"],
            "source_gec_error_count": source_edit_count,
            "aligned_label_count": len(edits),
            "count_relation": count_relation,
            "v3_tag_status": row["tag_status"],
            "corrected_tag_status": corrected_tag_status,
            "tag_status_correction_reason": correction_reason,
            "reference_alignment_interpretation": interpretation,
            "exact_text_replay": replay,
            "deterministic_edit_tags_json": j(tags),
            "registered_edit_tags_json": j(registered),
            "unregistered_fallback_tags_json": j(fallback),
            "registered_edit_families_json": j([e["family"] for e in edits if e["registered"]]),
            "declared_source_tag": row["source_gec_transformation_tag"],
            "declared_source_family": row["source_gec_error_family"],
            "source_tag_alignment_relation": source_relation,
            "edit_trace_json": j(edits),
            "alignment_error": error,
        })

    columns = list(audits[0]) if audits else []
    with CSV_OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(audits)
    canonical_full_rows = exact_single + exact_multi
    report = {
        "status": "DETERMINISTIC_MULTI_EDIT_REASSESSMENT_COMPLETE",
        "input_path": str(INPUT),
        "input_sha256": EXPECTED_INPUT_SHA256,
        "canonical_aligner_path": str(aligner_path),
        "canonical_aligner_sha256": ALIGNER_SHA256,
        "canonical_tag_registry_sha256": REGISTRY_SHA256,
        "selection_and_gold_values_changed": False,
        "adapted_parquet_changed": False,
        "row_level_sidecar_path": str(CSV_OUTPUT),
        "row_level_sidecar_join_key": "sample_id",
        "scorer_and_review_packet_requirement": "Join this sidecar by sample_id and use corrected_tag_status/reference_alignment_interpretation. Do not treat v3 tag_status=AMBIGUOUS as unresolved when corrected_tag_status is RESOLVED_MULTIPLE_REGISTERED.",
        "total_manual_positive_rows": len(rows),
        "exact_text_replay_rows": sum(bool(r["exact_text_replay"]) for r in audits),
        "alignment_errors": align_errors,
        "old_report_registered_singleton_rows": exact_single,
        "deterministic_multi_edit_all_registered_rows": exact_multi,
        "mixed_registered_and_unregistered_multi_edit_rows": mixed_multi,
        "multi_edit_unregistered_fallback_only_rows": fallback_multi,
        "single_unregistered_fallback_rows": fallback_single,
        "identity_alignment_rows": identity,
        "registered_singleton_coverage_percent": 100 * exact_single / len(rows),
        "registered_full_row_tag_sequence_coverage_rows": canonical_full_rows,
        "registered_full_row_tag_sequence_coverage_percent": 100 * canonical_full_rows / len(rows),
        "multi_edit_count_conflict_rows": sum(r["count_relation"] == "COUNT_ONE_BUT_MULTIPLE_ALIGNED_TOKEN_LABELS" for r in audits),
        "count_one_identity_conflict_rows": sum(r["count_relation"] == "COUNT_ONE_BUT_IDENTITY_ALIGNMENT" for r in audits),
        "classification_counts": dict(status_counts),
        "source_tag_relation_counts": dict(class_counts),
        "registered_edit_tag_counts_in_full_row_resolved_set": dict(full_row_tag_counts),
        "registered_edit_family_counts_in_full_row_resolved_set": dict(full_row_family_counts),
        "registered_edit_tag_counts_all_rows_including_mixed_rows": dict(all_edit_tag_counts),
        "registered_edit_family_counts_all_rows_including_mixed_rows": dict(all_edit_family_counts),
        "slg_0016": {
            "case_id": "SLG-0016",
            "source_error_count": 1,
            "source_tag": next(r["declared_source_tag"] for r in audits if r["source_case_id"] == "SLG-0016"),
            "normalized_reference_equals_grammar_target": True,
            "aligned_edit_count": next(r["aligned_label_count"] for r in audits if r["source_case_id"] == "SLG-0016"),
            "interpretation": "The source declares a positive GEC row and `$REPLACE_ng`, but Normalized and GEC corrected are identical. Preserve it for overall/noise reporting; it contributes no Normalized-reference aligned GEC gold edit and must not enter an exact-tag gold denominator on that basis. Recheck the runtime Candidate D input-to-target alignment separately.",
        },
        "multi_edit_interpretation": "118 exact deterministic alignments have multiple token labels. They are not intrinsically ambiguous. The source reports GEC_Error_Count=1, which is recorded as a count-versus-aligned-label discrepancy for review. 101 rows contain only registered labels; 11 mix registered labels with unregistered lexical fallback labels; 6 contain only unregistered fallback labels.",
        "denominator_guidance": "599/900 is registered singleton coverage. Full-row exact tag-sequence coverage is 700/900 when the 101 deterministic multi-edit rows with all registered labels are included. The 11 mixed rows are partial at row-sequence level; 6 multi-edit rows and 182 single-edit rows contain only unregistered fallback labels. Individual registered edit traces are preserved separately for mixed rows.",
    }
    JSON_OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "exact_replay": report["exact_text_replay_rows"],
        "registered_singleton": exact_single,
        "deterministic_multi_registered": exact_multi,
        "multi_mixed_fallback": mixed_multi,
        "multi_fallback_only": fallback_multi,
        "unregistered_single": fallback_single,
        "identity": identity,
        "full_row_coverage": report["registered_full_row_tag_sequence_coverage_percent"],
        "csv_sha256": digest(CSV_OUTPUT),
        "json_sha256": digest(JSON_OUTPUT),
    }, indent=2))


if __name__ == "__main__":
    main()
