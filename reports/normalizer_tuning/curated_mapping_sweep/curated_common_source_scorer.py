"""Common-source Stage 3 scoring for the frozen four-candidate curated sweep."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
import sys
if str(ROOT.parent / "confidence_sweep/colab_bundle_src") not in sys.path:
    sys.path.insert(0, str(ROOT.parent / "confidence_sweep/colab_bundle_src"))
from common_source_scorer import _metric_counts, _score_one, sha256 as _common_sha256

ROWS = 8199
CATEGORIES = ("SLANG", "ABBREVIATION", "SPELLING_VARIATION")
CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
SOURCE_FIELD = "non_normalized_input"
TARGET_FIELD = "grammar_target"


def sha256(path: Path) -> str:
    return _common_sha256(path)


def read_parquet(path: Path):
    return pq.read_table(path).to_pylist()


def write_csv(path: Path, records):
    if not records:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def _branches(prepared, old_rows, outputs):
    prepared_by_id = {row["sample_id"]: row for row in prepared}
    old_by_id = {row["sample_id"]: row for row in old_rows}
    if len(prepared_by_id) != ROWS or len(old_by_id) != ROWS or prepared_by_id.keys() != old_by_id.keys():
        raise ValueError("prepared challenge and historical inference IDs do not align")
    candidates = defaultdict(dict)
    for row in outputs:
        name, sample_id = row.get("candidate_name"), row.get("sample_id")
        if not isinstance(name, str) or sample_id not in prepared_by_id:
            raise ValueError("candidate inference has an unknown candidate or sample ID")
        if row.get("candidate_gec_error") or not isinstance(row.get("candidate_gec_output"), str):
            raise ValueError(f"candidate inference failed at {name}/{sample_id}")
        source = prepared_by_id[sample_id]
        for field in (SOURCE_FIELD, TARGET_FIELD, "primary_noise_type"):
            if row.get(field) != source.get(field):
                raise ValueError(f"common-source field {field} changed at {name}/{sample_id}")
        candidates[name][sample_id] = row
    names = set(candidates)
    if len(names) != 4 or any(len(group) != ROWS or group.keys() != prepared_by_id.keys() for group in candidates.values()):
        raise ValueError("all four primary candidates must have exactly 8,199 unique outputs")

    branches = {"GEC-only": {}, "Old Norm": {}}
    for name in names:
        branches[name] = {}
    for sample_id, challenge in prepared_by_id.items():
        old = old_by_id[sample_id]
        for field in ("non_normalized_input", "grammar_target", "primary_noise_type"):
            if old.get(field) != challenge.get(field):
                raise ValueError(f"historical output changed common field {field} at {sample_id}")
        for branch, field in (("GEC-only", "non_normalized_gec_output"), ("Old Norm", "normalized_gec_output")):
            prediction = old.get(field)
            if not isinstance(prediction, str):
                raise ValueError(f"historical output missing {field} at {sample_id}")
            branches[branch][sample_id] = {
                **_score_one(challenge[SOURCE_FIELD], challenge[TARGET_FIELD], prediction),
                "prediction": prediction, "primary_noise_type": challenge["primary_noise_type"],
            }
        for name, group in candidates.items():
            prediction = group[sample_id]["candidate_gec_output"]
            branches[name][sample_id] = {
                **_score_one(challenge[SOURCE_FIELD], challenge[TARGET_FIELD], prediction),
                "prediction": prediction, "primary_noise_type": challenge["primary_noise_type"],
            }
    return branches, candidates


def rank_candidates(metrics, candidate_rows, mapping_counts):
    """Frozen order: F0.5, precision, ERR, recall, exact, fewer new mappings, simpler config."""
    def key(name):
        score = metrics[name]
        row = candidate_rows[name]
        return (
            -score["f0_5"], -score["precision"], -(score["err"] if score["err"] is not None else -math.inf),
            -score["recall"], -score["sentence_exact_rate"], mapping_counts[name],
            int(row.get("candidate_complexity", 0)), name,
        )
    return sorted(metrics, key=key)


def score(args):
    prepared_path, old_path, old_manifest_path = map(Path, (args.prepared, args.old_inference, args.old_manifest))
    candidate_path, candidate_manifest_path = map(Path, (args.candidates, args.candidate_manifest))
    output_path, inference_manifest_path = map(Path, (args.candidate_outputs, args.inference_manifest))
    for path, expected in ((candidate_path, args.expected_candidate_sha256), (output_path, args.expected_output_sha256)):
        if sha256(path) != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
    manifest = json.loads(candidate_manifest_path.read_text(encoding="utf-8"))
    inference = json.loads(inference_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("candidate_artifact_sha256") != sha256(candidate_path):
        raise ValueError("candidate artifact does not match its frozen manifest")
    if manifest.get("mapping_review_verdict") != "CURATED_MAPPING_SET_VALID":
        raise ValueError("candidate manifest lacks a valid independent mapping review")
    if manifest.get("checkpoint_sha256") != CHECKPOINT_SHA256 or inference.get("checkpoint_sha256") != CHECKPOINT_SHA256:
        raise ValueError("Stage 3 checkpoint provenance mismatch")
    if inference.get("candidate_artifact_sha256") != sha256(candidate_path) or inference.get("output_sha256") != sha256(output_path):
        raise ValueError("Stage 3 output provenance does not bind to frozen candidate artifact")
    if inference.get("normalizer_invoked") is not False:
        raise ValueError("Stage 3 output indicates normalizer execution")
    if _common_sha256(old_path) != args.expected_old_inference_sha256 or _common_sha256(old_manifest_path) != args.expected_old_manifest_sha256:
        raise ValueError("historical inference provenance mismatch")
    old_manifest = json.loads(old_manifest_path.read_text(encoding="utf-8"))
    if old_manifest.get("output_sha256") != args.expected_old_inference_sha256 or old_manifest.get("checkpoint_sha256") != CHECKPOINT_SHA256:
        raise ValueError("historical inference manifest mismatch")
    prepared = read_parquet(prepared_path)
    old_rows = read_parquet(old_path)
    candidate_inputs = read_parquet(candidate_path)
    output_rows = read_parquet(output_path)
    if len(candidate_inputs) != 4 * ROWS or len(output_rows) != 4 * ROWS:
        raise ValueError("candidate input and output artifacts must each have 32,796 rows")
    input_index = {(row["candidate_name"], row["sample_id"]): row for row in candidate_inputs}
    output_index = {(row["candidate_name"], row["sample_id"]): row for row in output_rows}
    if len(input_index) != len(candidate_inputs) or input_index.keys() != output_index.keys():
        raise ValueError("candidate prediction keys differ from frozen candidate inputs")
    for key, frozen in input_index.items():
        predicted = output_index[key]
        if predicted.get("candidate_normalizer_output") != frozen.get("candidate_normalizer_output"):
            raise ValueError(f"prediction normalized-input provenance mismatch at {key}")
    branches, candidates = _branches(prepared, old_rows, output_rows)
    aggregate = {name: _metric_counts(list(rows.values())) for name, rows in branches.items()}
    noise_records = []
    for branch, branch_rows in branches.items():
        for category in CATEGORIES:
            selected = [row for row in branch_rows.values() if row["primary_noise_type"] == category]
            if selected:
                noise_records.append({"branch": branch, "noise_type": category, **_metric_counts(selected)})
    candidate_manifest = {item["name"]: item for item in manifest["candidates"]}
    mapping_counts = {name: int(candidate_manifest[name]["new_curated_mapping_count"]) for name in candidates}
    candidate_config_rows = {name: candidates[name][next(iter(candidates[name]))] for name in candidates}
    rank = rank_candidates({name: aggregate[name] for name in candidates}, candidate_config_rows, mapping_counts)
    anchor = "candidate_strong_anchor"
    if anchor not in aggregate:
        raise ValueError("required candidate_strong_anchor is missing")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    pipeline = [{"branch": name, **metrics} for name, metrics in aggregate.items()]
    write_csv(output_dir / "candidate_pipeline_metrics.csv", pipeline)
    write_csv(output_dir / "candidate_noise_type_metrics.csv", noise_records)
    tradeoffs = []
    for name, metrics in aggregate.items():
        if name in ("GEC-only", "Old Norm", anchor):
            continue
        baseline = aggregate[anchor]
        tradeoffs.append({"candidate_name": name, "anchor_name": anchor,
                          "tp_delta": metrics["tp"] - baseline["tp"],
                          "fp_delta": metrics["fp"] - baseline["fp"],
                          "fn_delta": metrics["fn"] - baseline["fn"],
                          "precision_delta": metrics["precision"] - baseline["precision"],
                          "recall_delta": metrics["recall"] - baseline["recall"],
                          "f0_5_delta": metrics["f0_5"] - baseline["f0_5"],
                          "err_delta": metrics["err"] - baseline["err"],
                          "sentence_exact_delta": metrics["sentence_exact_rate"] - baseline["sentence_exact_rate"]})
    write_csv(output_dir / "candidate_tradeoffs_vs_strong.csv", tradeoffs)
    selection_rows = []
    for rank_index, name in enumerate(rank, start=1):
        selection_rows.append({"rank": rank_index, "candidate_name": name,
                               "f0_5": aggregate[name]["f0_5"], "precision": aggregate[name]["precision"],
                               "err": aggregate[name]["err"], "recall": aggregate[name]["recall"],
                               "sentence_exact_rate": aggregate[name]["sentence_exact_rate"],
                               "new_curated_mappings": mapping_counts[name],
                               "candidate_complexity": int(candidate_config_rows[name].get("candidate_complexity", 0))})
    write_csv(output_dir / "candidate_selection.csv", selection_rows)
    selection = {"winner": rank[0], "ranking": selection_rows,
                 "selection_rule_frozen_before_results": True,
                 "tie_breakers": ["F0.5", "Precision", "ERR", "Recall", "Sentence Exact", "fewer newly curated mappings", "simpler configuration"],
                 "anchor": anchor}
    (output_dir / "candidate_selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    summary = {
        "status": "PRELIMINARY_SYNTHETIC_TUNING_SCORED",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
        "tuning_disclosure": "The 8,199-row synthetic challenge is a tuning set. These candidate-selection results are not confirmatory held-out results.",
        "rows": ROWS, "candidate_names": list(candidates), "candidate_count": len(candidates),
        "source_field": SOURCE_FIELD, "target_field": TARGET_FIELD,
        "metrics": aggregate, "noise_type_metrics": noise_records, "selection": selection,
        "candidate_artifact_sha256": sha256(candidate_path), "candidate_outputs_sha256": sha256(output_path),
        "mapping_set_sha256": manifest["mapping_set_sha256"], "mapping_review_sha256": manifest["mapping_review_sha256"],
        "mapping_review_verdict": manifest["mapping_review_verdict"],
        "checkpoint_sha256": CHECKPOINT_SHA256, "test_v2_accessed": False,
        "mapping_level_causality_claimed": False,
    }
    (output_dir / "curated_sweep_scoring_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# PRELIMINARY_SYNTHETIC_TUNING", "", summary["tuning_disclosure"],
             "All branches use `non_normalized_input` as the common source and `grammar_target` as the target.", "",
             "| Candidate | TP | FP | FN | Precision | Recall | F0.5 | ERR | Exact |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in list(candidates) + ["GEC-only", "Old Norm"]:
        m = aggregate[name]
        lines.append(f"| {name} | {m['tp']} | {m['fp']} | {m['fn']} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f0_5']:.4f} | {m['err']:.2f}% | {m['sentence_exact_count']}/{m['support']} |")
    lines += ["", f"Selection order: `{rank[0]}` (ranked by the frozen rule).", "",
              "## Noise-category metrics", "", "See `candidate_noise_type_metrics.csv` for the three primary categories across every branch.",
              "", "Mapping-level attribution is not claimed. Mapping associations are sentence-level and are analyzed separately.",
              "", "TEST_v2 was not accessed."]
    (output_dir / "curated_sweep_scoring_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("prepared", "old-inference", "old-manifest", "candidates", "candidate-manifest", "candidate-outputs", "inference-manifest", "expected-candidate-sha256", "expected-output-sha256", "expected-old-inference-sha256", "expected-old-manifest-sha256", "output-dir"):
        parser.add_argument("--" + option, required=True)
    args = parser.parse_args()
    print(json.dumps(score(args), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
