"""Post-Stage-3 category and mapping-efficiency analysis for the frozen sweep."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
if str(ROOT.parent / "confidence_sweep/colab_bundle_src") not in sys.path:
    sys.path.insert(0, str(ROOT.parent / "confidence_sweep/colab_bundle_src"))
from common_source_scorer import _metric_counts, _score_one, sha256

ROWS = 8199
CATEGORIES = ("SLANG", "ABBREVIATION", "SPELLING_VARIATION")
ANCHOR = "candidate_strong_anchor"
CANDIDATE_BY_MAP_CATEGORY = {
    "abbreviation": "candidate_strong_plus_abbreviation_curated",
    "spelling_variation": "candidate_strong_plus_spelling_curated",
}


def _read_parquet(path: Path):
    return pq.read_table(path).to_pylist()


def _write_csv(path: Path, records):
    if not records:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def _by_candidate(rows, output=False):
    result = defaultdict(dict)
    for row in rows:
        result[row["candidate_name"]][row["sample_id"]] = row
    if any(len(items) != ROWS for items in result.values()):
        raise ValueError("candidate artifact is missing or duplicating 8,199 sample rows")
    return result


def _metric_groups(prepared_by_id, candidate_rows, old_by_id):
    result = {}
    for branch, rows in candidate_rows.items():
        grouped = {category: [] for category in CATEGORIES}
        for sample_id, row in rows.items():
            challenge = prepared_by_id[sample_id]
            grouped[challenge["primary_noise_type"]].append(
                _score_one(challenge["non_normalized_input"], challenge["grammar_target"], row["candidate_gec_output"])
            )
        result[branch] = {category: _metric_counts(scores) for category, scores in grouped.items() if scores}
    for branch, field in (("GEC-only", "non_normalized_gec_output"), ("Old Norm", "normalized_gec_output")):
        grouped = {category: [] for category in CATEGORIES}
        for sample_id, challenge in prepared_by_id.items():
            grouped[challenge["primary_noise_type"]].append(
                _score_one(challenge["non_normalized_input"], challenge["grammar_target"], old_by_id[sample_id][field])
            )
        result[branch] = {category: _metric_counts(scores) for category, scores in grouped.items() if scores}
    return result


def _mapping_associations(mapping_hits, candidates, outputs, prepared_by_id, anchor_outputs):
    details = []
    output_by_name = _by_candidate(outputs)
    for hit in mapping_hits:
        candidate = hit["candidate_name"]
        key = hit["noisy_form"].strip().casefold()
        matching_ids = []
        for sample_id, row in candidates[candidate].items():
            active = set(json.loads(row.get("candidate_applied_curated_mappings_json", "[]")))
            if key in active:
                matching_ids.append(sample_id)
        improved = deteriorated = unchanged = 0
        tp_delta = fp_delta = fn_delta = 0
        for sample_id in matching_ids:
            new = output_by_name[candidate][sample_id]
            old = anchor_outputs[sample_id]
            target = prepared_by_id[sample_id]["grammar_target"]
            source = prepared_by_id[sample_id]["non_normalized_input"]
            a = _score_one(source, target, old["candidate_gec_output"])
            b = _score_one(source, target, new["candidate_gec_output"])
            tp_delta += b["tp"] - a["tp"]
            fp_delta += b["fp"] - a["fp"]
            fn_delta += b["fn"] - a["fn"]
            a_edits = a["e_after"]
            b_edits = b["e_after"]
            if b_edits < a_edits:
                improved += 1
            elif b_edits > a_edits:
                deteriorated += 1
            else:
                unchanged += 1
        details.append({
            **hit,
            "rows_hit_recomputed": len(matching_ids),
            "sentence_level_improved_vs_strong": improved,
            "sentence_level_deteriorated_vs_strong": deteriorated,
            "sentence_level_unchanged_vs_strong": unchanged,
            "sentence_level_tp_delta_association": tp_delta,
            "sentence_level_fp_delta_association": fp_delta,
            "sentence_level_fn_delta_association": fn_delta,
            "interpretation": "sentence-level association only; no token-level GEC causality inferred",
        })
    return details


def _overfit_audit(accepted, review_evidence, mapping_set_sha256):
    rows = []
    evidence = {
        (str(item.get("category", "")).casefold(), str(item.get("noisy_form", "")).strip().casefold()): item
        for item in review_evidence if isinstance(item, dict)
    }
    for category, items in accepted.items():
        for item in items:
            reviewed = evidence.get((category.casefold(), str(item["noisy_form"]).strip().casefold()), {})
            support_text = reviewed.get("direct_reference_support")
            support = item.get("support_count", item.get("support"))
            if support is None and isinstance(support_text, str):
                try:
                    support = int(support_text.split("/", 1)[0])
                except ValueError:
                    support = None
            contexts = reviewed.get("unique_contexts", item.get("unique_context_count", item.get("unique_contexts")))
            ambiguity = reviewed.get("ambiguity_assessment", item.get("ambiguity_notes", item.get("ambiguity")))
            rows.append({
                "category": category, "noisy_form": item["noisy_form"], "canonical_form": item["canonical_form"],
                "support": support, "unique_contexts": contexts,
                "repeated_across_multiple_sentences": (contexts >= 2 if isinstance(contexts, int) else None),
                "direct_reference_support": support_text,
                "conflicting_reference_targets": reviewed.get("conflicting_reference_targets"),
                "reviewed_ambiguity_notes": ambiguity,
                "lexical_generalization_note": ambiguity,
                "runtime_vocabulary_collision": reviewed.get("runtime_vocabulary_collision"),
                "existing_curated_mapping_collision": reviewed.get("existing_curated_mapping_collision"),
                "mapping_set_sha256": mapping_set_sha256,
                "risk_flag": "low support or narrow context count" if support is None or contexts is None or support < 3 or contexts < 2 else (
                    "residual lexical or proper-name risk documented" if any(term in str(ambiguity).casefold() for term in ("risk", "collision", "proper-name")) else "no automatic flag"),
            })
    return rows


def analyze(args):
    prepared_path, old_path, candidate_path, manifest_path, output_path = map(Path, (
        args.prepared, args.old_inference, args.candidates, args.candidate_manifest, args.candidate_outputs))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256(candidate_path) != manifest.get("candidate_artifact_sha256"):
        raise ValueError("candidate input hash differs from frozen manifest")
    if sha256(output_path) != args.expected_output_sha256:
        raise ValueError("Stage 3 output SHA-256 mismatch")
    inference = json.loads(Path(args.inference_manifest).read_text(encoding="utf-8"))
    if inference.get("output_sha256") != sha256(output_path) or inference.get("candidate_artifact_sha256") != sha256(candidate_path):
        raise ValueError("Stage 3 output manifest does not bind to exact frozen candidate inputs")
    prepared = _read_parquet(prepared_path)
    old_rows = _read_parquet(old_path)
    candidate_inputs = _by_candidate(_read_parquet(candidate_path))
    output_rows = _by_candidate(_read_parquet(output_path))
    if candidate_inputs.keys() != output_rows.keys() or len(candidate_inputs) != 4:
        raise ValueError("candidate inputs and predictions do not contain the same four candidates")
    prepared_by_id = {row["sample_id"]: row for row in prepared}
    old_by_id = {row["sample_id"]: row for row in old_rows}
    if len(prepared_by_id) != ROWS or prepared_by_id.keys() != old_by_id.keys():
        raise ValueError("prepared challenge and old inference IDs do not align")
    for name in candidate_inputs:
        if candidate_inputs[name].keys() != prepared_by_id.keys() or output_rows[name].keys() != prepared_by_id.keys():
            raise ValueError(f"candidate {name} is missing or has extra challenge rows")
        for sample_id, row in candidate_inputs[name].items():
            prediction = output_rows[name][sample_id]
            if prediction.get("candidate_normalizer_output") != row.get("candidate_normalizer_output"):
                raise ValueError(f"normalized full-string provenance mismatch at {name}/{sample_id}")
    grouped = _metric_groups(prepared_by_id, output_rows, old_by_id)
    category_metrics = []
    for branch, by_cat in grouped.items():
        for category, metrics in by_cat.items():
            category_metrics.append({"branch": branch, "noise_type": category, **metrics})
    anchor = grouped[ANCHOR]
    efficiency = []
    category_gains = {}
    candidate_input_rows = candidate_inputs
    for category, candidate in CANDIDATE_BY_MAP_CATEGORY.items():
        candidate_metrics = grouped[candidate]
        mappings = [item for item in manifest["accepted_mappings"].get(category, [])]
        affected = {sample_id for sample_id, row in candidate_input_rows[candidate].items()
                    if json.loads(row.get("candidate_applied_curated_mappings_json", "[]"))}
        overall_new = _metric_counts([_score_one(prepared_by_id[sample_id]["non_normalized_input"],
                                                prepared_by_id[sample_id]["grammar_target"],
                                                output_rows[candidate][sample_id]["candidate_gec_output"])
                                     for sample_id in prepared_by_id])
        overall_anchor = _metric_counts([_score_one(prepared_by_id[sample_id]["non_normalized_input"],
                                                   prepared_by_id[sample_id]["grammar_target"],
                                                   output_rows[ANCHOR][sample_id]["candidate_gec_output"])
                                        for sample_id in prepared_by_id])
        eff = {
            "mapping_category": category,
            "candidate_name": candidate,
            "mappings_added": len(mappings),
            "unique_rows_affected": len(affected),
            "tp_gained": overall_new["tp"] - overall_anchor["tp"],
            "fp_added_removed": overall_new["fp"] - overall_anchor["fp"],
            "fn_removed": overall_anchor["fn"] - overall_new["fn"],
            "f0_5_delta": overall_new["f0_5"] - overall_anchor["f0_5"],
            "err_delta": overall_new["err"] - overall_anchor["err"],
            "sentence_exact_delta": overall_new["sentence_exact_rate"] - overall_anchor["sentence_exact_rate"],
            "tp_gained_per_mapping": (overall_new["tp"] - overall_anchor["tp"]) / len(mappings) if mappings else None,
            "fp_added_removed_per_mapping": (overall_new["fp"] - overall_anchor["fp"]) / len(mappings) if mappings else None,
            "f0_5_delta_per_100_affected_rows": ((overall_new["f0_5"] - overall_anchor["f0_5"]) * 100 / len(affected)) if affected else None,
            "interpretation": "aggregate candidate-vs-Strong association; not token-aligned mapping causation",
        }
        eff.update({f"{field}_{category}": candidate_metrics[category][field] - anchor[category][field]
                    for field in ("f0_5", "precision", "recall", "err", "sentence_exact_rate")})
        category_gains[category] = candidate_metrics[category]["f0_5"] - anchor[category]["f0_5"]
        efficiency.append(eff)
    both = grouped["candidate_strong_plus_both_curated"]
    slang_gain = both["SLANG"]["f0_5"] - anchor["SLANG"]["f0_5"]
    category_gains["additional_slang"] = slang_gain
    values = [category_gains["abbreviation"], category_gains["spelling_variation"], slang_gain]
    ordered = values[0] > values[1] > values[2]
    conditions_met = int(values[0] > values[1]) + int(values[1] > values[2])
    hypothesis = "supports" if ordered else "partially supports" if conditions_met == 1 else "contradicts"
    core = {
        "overall_curated_delta_metrics": efficiency,
        "category_f0_5_gain_from_corresponding_mapping_sweep": category_gains,
        "hypothesis_assessment": {
            "result": hypothesis,
            "expected_order": ["abbreviation", "spelling_variation", "additional_slang"],
            "observed_gains_percentage_points": {key: value * 100 for key, value in category_gains.items()},
            "definition": "Abbreviation-only gain on abbreviation rows; spelling-only gain on spelling rows; combined candidate gain on slang rows versus Strong.",
        },
        "questions": {
            "abbreviation_f0_5_improvement_over_strong": category_gains["abbreviation"] > 0,
            "spelling_f0_5_improvement_over_strong": category_gains["spelling_variation"] > 0,
            "combined_retains_strong_slang_advantage": both["SLANG"]["f0_5"] >= anchor["SLANG"]["f0_5"],
            "abbreviation_positive_vs_gec_only": grouped["candidate_strong_plus_abbreviation_curated"]["ABBREVIATION"]["f0_5"] > grouped["GEC-only"]["ABBREVIATION"]["f0_5"],
            "spelling_positive_vs_gec_only": grouped["candidate_strong_plus_spelling_curated"]["SPELLING_VARIATION"]["f0_5"] > grouped["GEC-only"]["SPELLING_VARIATION"]["f0_5"],
        },
        "mapping_level_causality_claimed": False,
        "test_v2_accessed": False,
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    _write_csv(out / "curated_category_metrics.csv", category_metrics)
    mapping_hit_path = Path(args.mapping_hits)
    with mapping_hit_path.open("r", encoding="utf-8-sig", newline="") as stream:
        mapping_hits = list(csv.DictReader(stream))
    mapping_associations = _mapping_associations(mapping_hits, candidate_inputs, output_rows, prepared_by_id, output_rows[ANCHOR])
    _write_csv(out / "curated_mapping_sentence_associations.csv", mapping_associations)
    _write_csv(out / "curated_mapping_efficiency.csv", efficiency)
    overfit = _overfit_audit(manifest.get("accepted_mappings", {}),
                             manifest.get("mapping_review_evidence", []),
                             manifest.get("mapping_set_sha256"))
    _write_csv(out / "curated_mapping_overfit_audit.csv", overfit)
    (out / "curated_mapping_sweep_analysis.json").write_text(json.dumps(core, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# PRELIMINARY_SYNTHETIC_TUNING", "", "These analyses use only the 8,199-row tuning set.",
             f"Observed curated-benefit ordering: **{hypothesis}** the proposed abbreviation > spelling variation > additional slang ordering.",
             "", "| Gain | F0.5 change |", "|---|---:|"]
    for name, value in category_gains.items():
        lines.append(f"| {name} | {100*value:+.3f} pp |")
    lines += ["", "## Main questions", ""]
    for key, value in core["questions"].items():
        lines.append(f"- {key.replace('_', ' ')}: **{'YES' if value else 'NO'}**")
    lines += ["", "## Attribution limits", "", "Per-mapping outcomes describe sentence-level association for rows containing that form. They do not establish token-level GEC causation. Combined rows may contain multiple mapped forms.", "", "TEST_v2 was not accessed."]
    (out / "curated_mapping_sweep_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return core


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("prepared", "old-inference", "candidates", "candidate-manifest", "candidate-outputs", "inference-manifest", "expected-output-sha256", "mapping-hits", "output-dir"):
        parser.add_argument("--" + option, required=True)
    print(json.dumps(analyze(parser.parse_args()), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
