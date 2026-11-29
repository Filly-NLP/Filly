from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
DEFAULT_PREPARED = ROOT / "work" / "prepared_dev_v2.parquet"
DEFAULT_PREDICTIONS = ROOT / "work" / "stage3_dev_predictions.parquet"
DEFAULT_OUTPUT = ROOT / "work" / "stage3_dev_metrics.json"
BRANCH_FIELDS = {
    "GEC-only": "gec_only_output",
    "Baseline normalizer→GEC": "baseline_pipeline_output",
    "Candidate normalizer→GEC": "candidate_pipeline_output",
}
EXPECTED_DEV_SHA256 = "f35e1a8bbcd5f6c83975ce522a641925f7b56b17b0461806a76043752326449a"
EXPECTED_CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
EXPECTED_STAGE3_RUN_ID = "stage3_train_v2_20261123T054508Z_6c3a645b"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metric_values(tp: int, fp: int, fn: int, before: int, after: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    beta2 = 0.25
    f0_5 = ((1 + beta2) * precision * recall / (beta2 * precision + recall)
            if beta2 * precision + recall else 0.0)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f0_5": f0_5,
        "e_before": before,
        "e_after": after,
        "err_percent": 100.0 * (before - after) / before if before else None,
    }


def aggregate(rows: list[dict], branch_name: str) -> dict:
    totals = {key: 0 for key in ("tp", "fp", "fn", "e_before", "e_after")}
    exact = 0
    for row in rows:
        result = row["branches"][branch_name]
        for key in totals:
            totals[key] += int(result[key])
        exact += int(result["exact"])
    result = metric_values(
        totals["tp"], totals["fp"], totals["fn"], totals["e_before"], totals["e_after"]
    )
    result["support"] = len(rows)
    result["sentence_exact_count"] = exact
    result["sentence_exact_rate"] = exact / len(rows) if rows else 0.0
    return result


def exact_mcnemar_p(left_only: int, right_only: int) -> float:
    discordant = left_only + right_only
    if discordant == 0:
        return 1.0
    tail = min(left_only, right_only)
    return min(1.0, 2.0 * binomtest(tail, discordant, 0.5, alternative="less").pvalue)


def bootstrap_deltas(scored_rows: list[dict], *, replicates: int, seed: int) -> dict:
    if replicates < 100:
        raise ValueError("at least 100 paired bootstrap replicates are required")
    branch_names = tuple(BRANCH_FIELDS)
    count_keys = ("tp", "fp", "fn", "e_before", "e_after")
    strata: dict[bool, list[int]] = {False: [], True: []}
    for index, row in enumerate(scored_rows):
        strata[bool(row["is_errorful"])].append(index)
    if not all(strata.values()):
        raise ValueError("DEV_v2 must include both identity and errorful strata")

    matrices = {
        branch: np.asarray(
            [[int(row["branches"][branch][key]) for key in count_keys] for row in scored_rows],
            dtype=np.int64,
        )
        for branch in branch_names
    }
    samples: dict[str, dict[str, list[float]]] = {
        "candidate_minus_gec_only": {name: [] for name in ("precision", "recall", "f0_5", "err_percent")},
        "candidate_minus_baseline_normalizer": {name: [] for name in ("precision", "recall", "f0_5", "err_percent")},
    }
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        sampled = np.concatenate(
            [rng.choice(indices, size=len(indices), replace=True) for indices in strata.values()]
        )
        metrics = {}
        for branch in branch_names:
            totals = matrices[branch][sampled].sum(axis=0)
            metrics[branch] = metric_values(*(int(value) for value in totals))
        for comparison, left, right in (
            ("candidate_minus_gec_only", "Candidate normalizer→GEC", "GEC-only"),
            ("candidate_minus_baseline_normalizer", "Candidate normalizer→GEC", "Baseline normalizer→GEC"),
        ):
            for name in samples[comparison]:
                samples[comparison][name].append(metrics[left][name] - metrics[right][name])
    return {
        comparison: {
            metric: {
                "low": float(np.percentile(values, 2.5)),
                "high": float(np.percentile(values, 97.5)),
            }
            for metric, values in metrics.items()
        }
        for comparison, metrics in samples.items()
    } | {
        "method": "paired percentile bootstrap; resample pair_id within fixed identity/errorful DEV_v2 strata",
        "replicates": replicates,
        "seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score full Stage3 DEV_v2 from a common raw source and target.")
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261123)
    args = parser.parse_args()

    prepared = args.prepared.resolve()
    predictions = args.predictions.resolve()
    prepared_manifest_path = prepared.with_suffix(".manifest.json")
    prediction_manifest_path = predictions.with_suffix(".manifest.json")
    if not prepared_manifest_path.is_file() or not prediction_manifest_path.is_file():
        raise FileNotFoundError("prepared input or inference manifest is missing")
    prepared_manifest = json.loads(prepared_manifest_path.read_text(encoding="utf-8"))
    prediction_manifest = json.loads(prediction_manifest_path.read_text(encoding="utf-8"))
    if prepared_manifest.get("full_dev_evaluation") is not True or prediction_manifest.get("full_dev_evaluation") is not True:
        raise ValueError("official DEV metrics require the complete 50,400-row DEV_v2 split")
    if prepared_manifest.get("candidate_enabled") is not True:
        raise ValueError("full comparison requires an explicitly enabled candidate or baseline-control config")
    if prepared_manifest.get("dataset_sha256") != EXPECTED_DEV_SHA256:
        raise ValueError("prepared inputs are not bound to the frozen Stage3 DEV_v2 dataset")
    if prediction_manifest.get("dataset_sha256") != EXPECTED_DEV_SHA256:
        raise ValueError("Stage3 inference used a different DEV_v2 dataset")
    if prediction_manifest.get("status") != "STAGE3_DEV_INFERENCE_COMPLETE":
        raise ValueError("Stage3 inference manifest is not complete")
    if prediction_manifest.get("rows") != 50_400:
        raise ValueError("Stage3 inference manifest does not declare all 50,400 DEV_v2 rows")
    if prediction_manifest.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Stage3 inference used a different checkpoint")
    if (prediction_manifest.get("stage3_run_id") != EXPECTED_STAGE3_RUN_ID
            or prediction_manifest.get("stage3_epoch") != 2
            or prediction_manifest.get("parent_lineage_verified") is not True):
        raise ValueError("Stage3 inference did not verify the selected run, epoch, and parent lineage")
    if prediction_manifest.get("prepared_input_sha256") != sha256_file(prepared):
        raise ValueError("Stage3 predictions do not bind the prepared input artifact")
    if prediction_manifest.get("prepared_manifest_sha256") != sha256_file(prepared_manifest_path):
        raise ValueError("Stage3 predictions do not bind the prepared normalizer configuration")
    if prepared_manifest.get("prepared_output_sha256") != sha256_file(prepared):
        raise ValueError("prepared input bytes differ from the SHA recorded in its manifest")
    if prediction_manifest.get("predictions_sha256") != sha256_file(predictions):
        raise ValueError("prediction bytes differ from the SHA recorded in the inference manifest")

    sources = pq.read_table(prepared, columns=["pair_id", "source_text", "target_text", "is_errorful"]).to_pylist()
    outputs = pq.read_table(predictions).to_pylist()
    if len(sources) != 50_400 or len(outputs) != len(sources):
        raise ValueError("expected 50,400 prepared and predicted DEV_v2 rows")
    expected_ids = [row["pair_id"] for row in sources]
    actual_ids = [row.get("pair_id") for row in outputs]
    if len(set(expected_ids)) != len(expected_ids) or actual_ids != expected_ids:
        raise ValueError("prepared and predicted DEV_v2 pair_id order differs or contains duplicates")

    sys.path.insert(0, str(ROOT / "scorer" / "src"))
    from filly_gec.evaluation.edit_metrics import _final_output_edit_sets, final_output_edit_counts

    scored_rows = []
    for source_row, prediction_row in zip(sources, outputs):
        source = source_row["source_text"]
        target = source_row["target_text"]
        before = sum(_final_output_edit_sets(source, target).values())
        branches = {}
        for branch, field in BRANCH_FIELDS.items():
            prediction = prediction_row.get(field)
            if not isinstance(prediction, str):
                raise ValueError(f"missing {field} for {source_row['pair_id']}")
            counts = final_output_edit_counts(source, target, prediction)
            after = sum(_final_output_edit_sets(prediction, target).values())
            if counts["gold_edit_count"] != before:
                raise AssertionError("common-source gold-edit count changed between branches")
            branches[branch] = {
                "tp": counts["tp"],
                "fp": counts["fp"],
                "fn": counts["fn"],
                "e_before": before,
                "e_after": after,
                "exact": prediction == target,
            }
        scored_rows.append(
            {"pair_id": source_row["pair_id"], "is_errorful": source_row["is_errorful"], "branches": branches}
        )

    overall = {branch: aggregate(scored_rows, branch) for branch in BRANCH_FIELDS}
    exact_tests = {}
    for other in ("GEC-only", "Baseline normalizer→GEC"):
        left_only = sum(
            row["branches"]["Candidate normalizer→GEC"]["exact"]
            and not row["branches"][other]["exact"]
            for row in scored_rows
        )
        right_only = sum(
            row["branches"][other]["exact"]
            and not row["branches"]["Candidate normalizer→GEC"]["exact"]
            for row in scored_rows
        )
        exact_tests[f"candidate_vs_{other}"] = {
            "candidate_only_exact": left_only,
            "comparison_only_exact": right_only,
            "discordant_pairs": left_only + right_only,
            "mcnemar_exact_two_sided_p": exact_mcnemar_p(left_only, right_only),
        }

    result = {
        "status": "DEV_PIPELINE_SCORING_COMPLETE",
        "comparison_scope": "common-source: all branch outputs scored against the same source_text and target_text",
        "scorer": "FILLY canonical source-relative token edit multiset; exact code copied from filly_gec.evaluation.edit_metrics.py",
        "dev_dataset_sha256": prepared_manifest["dataset_sha256"],
        "prepared_input_sha256": sha256_file(prepared),
        "prepared_manifest_sha256": sha256_file(prepared_manifest_path),
        "inference_manifest_sha256": sha256_file(prediction_manifest_path),
        "checkpoint_sha256": prediction_manifest["checkpoint_sha256"],
        "support": len(scored_rows),
        "strata": {
            "identity_rows": sum(not row["is_errorful"] for row in scored_rows),
            "errorful_rows": sum(bool(row["is_errorful"]) for row in scored_rows),
        },
        "branches": overall,
        "paired_exact_tests": exact_tests,
        "paired_bootstrap": bootstrap_deltas(
            scored_rows, replicates=args.bootstrap_replicates, seed=args.seed
        ),
        "limitations": [
            "Stage3 DEV_v2 is provisional development data; it is not final thesis/test evaluation.",
            "Noise-family groups are identity/errorful strata and do not identify slang, abbreviations, or spelling variation.",
        ],
    }
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    csv_path = output_path.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("branch", "support", "tp", "fp", "fn", "precision", "recall", "f0_5", "err_percent", "sentence_exact_count", "sentence_exact_rate"),
        )
        writer.writeheader()
        for branch, metrics in overall.items():
            writer.writerow({"branch": branch, **metrics})
    print(json.dumps({"status": result["status"], "support": len(scored_rows), "metrics": overall, "output": str(output_path)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
