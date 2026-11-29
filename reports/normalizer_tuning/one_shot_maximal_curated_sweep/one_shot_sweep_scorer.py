"""Common-source scoring for the frozen one-shot A/B/C/D sweep.

The normalizer runs locally before packaging. This scorer consumes frozen rows
and Stage 3 predictions only; it does not import any FILLY normalizer module.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

try:
    from common_source_scorer import _metric_counts, _score_one
except ImportError:
    from reports.normalizer_tuning.confidence_sweep.colab_bundle_src.common_source_scorer import _metric_counts, _score_one

ROWS = 8199
CATEGORIES = ("SLANG", "ABBREVIATION", "SPELLING_VARIATION")
PRIMARY = (
    "candidate_A_reviewed_curated_strong",
    "candidate_B_strong_one_auto_per_sentence",
    "candidate_C_strong_maximal_curated",
    "candidate_D_maximal_curated_one_total_per_sentence",
)
SOURCE_FIELD = "non_normalized_input"
TARGET_FIELD = "grammar_target"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path):
    return pq.read_table(path).to_pylist()


def write_csv(path: Path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _index_unique(rows, key_fields, label):
    result = {}
    for row in rows:
        key = tuple(row.get(field) for field in key_fields)
        if key in result:
            raise ValueError(f"duplicate {label} key: {key}")
        result[key] = row
    return result


def _validate_candidate_output(candidate_rows, output_rows, prepared):
    prep_by_id = {row["sample_id"]: row for row in prepared}
    if len(prep_by_id) != ROWS or len(prepared) != ROWS:
        raise ValueError("prepared challenge must contain 8,199 unique rows")
    candidates = _index_unique(candidate_rows, ("candidate_name", "sample_id"), "candidate input")
    outputs = _index_unique(output_rows, ("candidate_name", "sample_id"), "candidate output")
    if candidates.keys() != outputs.keys() or len(candidates) != 4 * ROWS:
        raise ValueError("candidate input/output key sets must align for exactly four 8,199-row branches")
    if {key[0] for key in candidates} != set(PRIMARY):
        raise ValueError("candidate artifact does not contain exactly the required A/B/C/D candidates")
    for key, frozen in candidates.items():
        output = outputs[key]
        source = prep_by_id.get(frozen.get("sample_id"))
        if source is None:
            raise ValueError(f"candidate references unknown sample ID {key[1]}")
        for field in ("canonical_test_row_id", "primary_noise_type", SOURCE_FIELD, TARGET_FIELD):
            if frozen.get(field) != source.get(field) or output.get(field) != source.get(field):
                raise ValueError(f"common-source field {field} changed at {key}")
        for field in ("candidate_normalizer_output",):
            if frozen.get(field) != output.get(field):
                raise ValueError(f"frozen candidate input differs from Stage 3 output provenance at {key}")
        for field in ("candidate_normalization_operation_count", "candidate_curated_operation_count",
                      "candidate_automatic_operation_count"):
            value = frozen.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"missing or invalid {field} at {key}")
        if frozen["candidate_normalization_operation_count"] != (
                frozen["candidate_curated_operation_count"] + frozen["candidate_automatic_operation_count"]):
            raise ValueError(f"operation-count components do not sum to total at {key}")
        if key[0] == "candidate_B_strong_one_auto_per_sentence" and frozen["candidate_automatic_operation_count"] > 1:
            raise ValueError(f"candidate B automatic-operation budget exceeded at {key}")
        if key[0] == "candidate_D_maximal_curated_one_total_per_sentence" and frozen["candidate_normalization_operation_count"] > 1:
            raise ValueError(f"candidate D total-operation budget exceeded at {key}")
        if output.get("candidate_gec_error") or not isinstance(output.get("candidate_gec_output"), str):
            raise ValueError(f"missing or failed Stage 3 output for {key}")
    by_name = defaultdict(dict)
    for key, frozen in candidates.items():
        by_name[key[0]][key[1]] = frozen
    for name, group in by_name.items():
        if len(group) != ROWS or group.keys() != prep_by_id.keys():
            raise ValueError(f"candidate {name} does not have exactly the prepared sample IDs")
    return prep_by_id, candidates, outputs


def _branches(prepared, old_rows, candidate_rows, candidate_outputs,
              confidence_candidates, confidence_outputs):
    prep_by_id = {row["sample_id"]: row for row in prepared}
    old_by_id = {row["sample_id"]: row for row in old_rows}
    if len(old_by_id) != ROWS or old_by_id.keys() != prep_by_id.keys():
        raise ValueError("historical GEC-only/Old Norm rows do not align with prepared challenge")
    branches = {"GEC-only": {}, "Old Norm": {}, "Strong structural anchor": {}}
    for name in PRIMARY:
        branches[name] = {}
    for sample_id, challenge in prep_by_id.items():
        old = old_by_id[sample_id]
        for field in (SOURCE_FIELD, TARGET_FIELD, "primary_noise_type"):
            if old.get(field) != challenge.get(field):
                raise ValueError(f"historical inference changed common field {field} at {sample_id}")
        for branch, field in (("GEC-only", "non_normalized_gec_output"),
                              ("Old Norm", "normalized_gec_output")):
            prediction = old.get(field)
            if not isinstance(prediction, str):
                raise ValueError(f"historical inference is missing {field} at {sample_id}")
            branches[branch][sample_id] = {
                **_score_one(challenge[SOURCE_FIELD], challenge[TARGET_FIELD], prediction),
                "prediction": prediction, "primary_noise_type": challenge["primary_noise_type"],
            }
        for name in PRIMARY:
            prediction = candidate_outputs[(name, sample_id)]["candidate_gec_output"]
            branches[name][sample_id] = {
                **_score_one(challenge[SOURCE_FIELD], challenge[TARGET_FIELD], prediction),
                "prediction": prediction, "primary_noise_type": challenge["primary_noise_type"],
            }

    conf_by_key = _index_unique(confidence_candidates, ("candidate_name", "sample_id"), "confidence candidate")
    conf_out_by_key = _index_unique(confidence_outputs, ("candidate_name", "sample_id"), "confidence output")
    anchor_name_candidates = [name for name in {key[0] for key in conf_by_key} if "strong" in name.lower()]
    if len(anchor_name_candidates) != 1:
        raise ValueError(f"expected one Strong structural anchor in confidence cache; found {anchor_name_candidates}")
    anchor_name = anchor_name_candidates[0]
    for sample_id, challenge in prep_by_id.items():
        key = (anchor_name, sample_id)
        frozen = conf_by_key.get(key)
        output = conf_out_by_key.get(key)
        if frozen is None or output is None or frozen.get("candidate_normalizer_output") != output.get("candidate_normalizer_output"):
            raise ValueError(f"Strong structural anchor cache is incomplete or misaligned at {sample_id}")
        prediction = output.get("candidate_gec_output")
        if output.get("candidate_gec_error") or not isinstance(prediction, str):
            raise ValueError(f"Strong structural anchor Stage 3 prediction failed at {sample_id}")
        branches["Strong structural anchor"][sample_id] = {
            **_score_one(challenge[SOURCE_FIELD], challenge[TARGET_FIELD], prediction),
            "prediction": prediction, "primary_noise_type": challenge["primary_noise_type"],
        }
    return branches


def _rank(metrics, primary_rows):
    operation_totals = {
        name: sum(int(row["candidate_normalization_operation_count"]) for row in primary_rows[name].values())
        for name in PRIMARY
    }
    complexity = {name: int(next(iter(primary_rows[name].values())).get("candidate_complexity", 0)) for name in PRIMARY}
    def key(name):
        row = metrics[name]
        return (-row["f0_5"], -row["precision"],
                -(row["err"] if row["err"] is not None else -math.inf),
                -row["recall"], -row["sentence_exact_rate"], operation_totals[name], complexity[name], name)
    return sorted(PRIMARY, key=key), operation_totals, complexity


def group_noise_type_metrics(branches):
    """Compute category metrics on the same common source used for totals."""
    records = []
    for branch, rows in branches.items():
        for category in CATEGORIES:
            selected = [row for row in rows.values() if row["primary_noise_type"] == category]
            if selected:
                records.append({"branch": branch, "noise_type": category, **_metric_counts(selected)})
    return records


def score(args):
    paths = {key: Path(value) for key, value in vars(args).items()
             if key in ("prepared", "old_inference", "old_manifest", "candidates", "candidate_manifest",
                        "candidate_outputs", "inference_manifest", "confidence_candidates",
                        "confidence_output", "confidence_manifest")}
    for key in ("candidates", "candidate_outputs", "confidence_candidates", "confidence_output"):
        if sha256(paths[key]) != getattr(args, f"expected_{key}_sha256"):
            raise ValueError(f"SHA-256 mismatch for {paths[key].name}")
    candidate_manifest = json.loads(paths["candidate_manifest"].read_text(encoding="utf-8"))
    inference_manifest = json.loads(paths["inference_manifest"].read_text(encoding="utf-8"))
    confidence_manifest = json.loads(paths["confidence_manifest"].read_text(encoding="utf-8"))
    old_manifest = json.loads(paths["old_manifest"].read_text(encoding="utf-8"))
    if candidate_manifest.get("candidate_artifact_sha256") != sha256(paths["candidates"]):
        raise ValueError("candidate artifact does not match frozen candidate manifest")
    if inference_manifest.get("candidate_artifact_sha256") != sha256(paths["candidates"]):
        raise ValueError("Stage 3 output does not bind to candidate artifact")
    if inference_manifest.get("output_sha256") != sha256(paths["candidate_outputs"]):
        raise ValueError("Stage 3 output hash differs from inference manifest")
    if inference_manifest.get("normalizer_invoked") is not False:
        raise ValueError("Colab inference manifest reports normalizer execution")
    if candidate_manifest.get("checkpoint_sha256") != args.checkpoint_sha256 or inference_manifest.get("checkpoint_sha256") != args.checkpoint_sha256:
        raise ValueError("candidate/Stage 3 checkpoint provenance mismatch")
    if confidence_manifest.get("checkpoint_sha256") != args.checkpoint_sha256:
        raise ValueError("Strong anchor checkpoint provenance mismatch")
    if sha256(paths["old_inference"]) != args.expected_old_inference_sha256 or sha256(paths["old_manifest"]) != args.expected_old_manifest_sha256:
        raise ValueError("historical inference hash mismatch")
    if old_manifest.get("checkpoint_sha256") != args.checkpoint_sha256:
        raise ValueError("historical inference checkpoint provenance mismatch")
    prepared = read_rows(paths["prepared"])
    old = read_rows(paths["old_inference"])
    candidate_rows = read_rows(paths["candidates"])
    candidate_outputs = read_rows(paths["candidate_outputs"])
    confidence_candidates = read_rows(paths["confidence_candidates"])
    confidence_outputs = read_rows(paths["confidence_output"])
    prep_by_id, candidate_index, output_index = _validate_candidate_output(candidate_rows, candidate_outputs, prepared)
    branches = _branches(prepared, old, candidate_index, output_index, confidence_candidates, confidence_outputs)
    aggregate = {name: _metric_counts(list(rows.values())) for name, rows in branches.items()}
    primary_rows = {name: {key[1]: row for key, row in candidate_index.items() if key[0] == name} for name in PRIMARY}
    ranking, operation_totals, complexity = _rank(aggregate, primary_rows)
    noise_records = group_noise_type_metrics(branches)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    metrics_rows = [{"branch": name, **values} for name, values in aggregate.items()]
    write_csv(out_dir / "common_source_metrics.csv", metrics_rows)
    write_csv(out_dir / "noise_type_metrics.csv", noise_records)
    ranking_rows = [{"rank": index, "candidate_name": name, **aggregate[name],
                     "total_runtime_normalization_operations": operation_totals[name],
                     "candidate_complexity": complexity[name]}
                    for index, name in enumerate(ranking, 1)]
    write_csv(out_dir / "candidate_ranking.csv", ranking_rows)
    selection = {"winner": ranking[0], "ranking": ranking_rows,
                 "selection_rule_frozen_before_results": True,
                 "tie_breakers": ["F0.5", "Precision", "ERR", "Recall", "Sentence Exact",
                                  "fewer runtime normalization operations", "simpler architecture"],
                 "primary_candidates": list(PRIMARY)}
    (out_dir / "candidate_selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    summary = {
        "status": "PRELIMINARY_SYNTHETIC_TUNING_SCORED",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
        "candidate_labels": {
            "candidate_A_reviewed_curated_strong": "FROZEN_REVIEWED_CURATED_STRONG_REFERENCE",
            "candidate_B_strong_one_auto_per_sentence": "CHALLENGE_STRUCTURE_AWARE_TUNING",
            "candidate_C_strong_maximal_curated": "MAXIMAL_CURATED_TUNING_UPPER_BOUND",
            "candidate_D_maximal_curated_one_total_per_sentence": [
                "CHALLENGE_STRUCTURE_AWARE_TUNING", "MAXIMAL_CURATED_TUNING_UPPER_BOUND"],
        },
        "reviewed_curated_prediction_reuse": {
            "available_locally": False,
            "expected_drive_path": "MyDrive/FILLY_GEC/curated_mapping_sweep_8199/results/16a7bdd6bd41/candidate_gec_outputs.parquet",
            "expected_output_sha256": "bc317937bd48b8df4bc79d4dbab3b069c388fc87483760d39b509f70ea72ec3f",
            "reconstructed_or_substituted": False,
        },
        "source_field": SOURCE_FIELD, "target_field": TARGET_FIELD,
        "metrics": aggregate, "noise_type_metrics": noise_records, "selection": selection,
        "candidate_artifact_sha256": sha256(paths["candidates"]),
        "candidate_outputs_sha256": sha256(paths["candidate_outputs"]),
        "maximal_mapping_sha256": candidate_manifest.get("maximal_mapping_set_sha256"),
        "reuse_counts": {key: inference_manifest.get(key) for key in (
            "historically_reused_candidate_rows", "candidate_rows_requiring_stage3",
            "historically_reused_rows_by_candidate", "unique_candidate_strings_requiring_stage3",
            "stage3_forward_sentence_inputs")},
        "checkpoint_sha256": args.checkpoint_sha256,
        "encoder_revision": args.encoder_revision,
        "test_v2_accessed": False,
    }
    (out_dir / "scoring_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# PRELIMINARY_SYNTHETIC_TUNING", "",
             "All branches use `non_normalized_input` as the common source and `grammar_target` as the target.",
             "B and D use `CHALLENGE_STRUCTURE_AWARE_TUNING`; C and D use `MAXIMAL_CURATED_TUNING_UPPER_BOUND` for their maximal-curation component.",
             "The one-operation budgets exploit the synthetic one-noise-per-sentence design and are not presumed suitable for arbitrary text.", "",
             "| Branch | TP | FP | FN | Precision | Recall | F0.5 | ERR | Sentence exact |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    display_order = [*PRIMARY, "Strong structural anchor", "GEC-only", "Old Norm"]
    for name in display_order:
        metric = aggregate[name]
        lines.append(f"| {name} | {metric['tp']} | {metric['fp']} | {metric['fn']} | {metric['precision']:.4f} | {metric['recall']:.4f} | {metric['f0_5']:.4f} | {metric['err']:.2f}% | {metric['sentence_exact_count']}/{metric['support']} |")
    lines.extend(["", f"Frozen ranking winner: `{ranking[0]}`.",
                  "Reviewed-curated Stage 3 predictions were not present in the local workspace. Existing, provenance-checked local caches were used; no missing predictions were reconstructed.",
                  "", "See `noise_type_metrics.csv` for Slang, Abbreviation, and Spelling variation results.", "", "TEST_v2 was not accessed."])
    (out_dir / "scoring_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "old-inference", "old-manifest", "candidates", "candidate-manifest",
                 "candidate-outputs", "inference-manifest", "confidence-candidates", "confidence-output",
                 "confidence-manifest", "output-dir"):
        parser.add_argument("--" + name, required=True)
    for name in ("candidates", "candidate-outputs", "confidence-candidates", "confidence-output",
                 "old-inference", "old-manifest"):
        parser.add_argument("--expected-" + name + "-sha256", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--encoder-revision", required=True)
    args = parser.parse_args()
    args = argparse.Namespace(**{key.replace("-", "_"): value for key, value in vars(args).items()})
    print(json.dumps(score(args), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
