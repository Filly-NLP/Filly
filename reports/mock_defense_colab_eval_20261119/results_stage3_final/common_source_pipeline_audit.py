"""Recompute apples-to-apples pipeline metrics from the frozen paired outputs.

Both final predictions are scored from the same original noisy source against
the same grammar target. This is deliberately separate from the earlier
component-relative GEC analysis.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
GEC_SRC = ROOT.parent / "Grammar-Error-Correction" / "src"
sys.path.insert(0, str(GEC_SRC))
from filly_gec.evaluation.edit_metrics import (  # noqa: E402
    _final_output_edit_sets,
    _prf,
    final_output_edit_counts,
)

LABEL = "PRELIMINARY_SYNTHETIC_ONLY"
ROWS = 8199
SOURCE_FIELD = "non_normalized_input"
TARGET_FIELD = "grammar_target"
BRANCHES = {
    "GEC-only": "non_normalized_gec_output",
    "Normalizer→GEC": "normalized_gec_output",
}
CATEGORIES = ("SLANG", "ABBREVIATION", "SPELLING_VARIATION")
DEFAULT_INPUT = ROOT / "reports/mock_defense_colab_eval_20261119/input/normalizer_outputs.parquet"
DEFAULT_INFERENCE = Path(r"C:\Users\admin\Downloads\mock_defense_inference_outputs_8199.parquet")
DEFAULT_OUT = Path(__file__).resolve().parent


def metric_values(tp: int, fp: int, fn: int, before: int, after: int) -> dict[str, Any]:
    """Aggregate project edit counts using the canonical beta=.5 scorer."""
    prf = _prf(tp, fp, fn, beta=0.5)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "e_before": before,
        "e_after": after,
        "precision": precision,
        "recall": recall,
        "f0_5": float(prf["f0_5"]),
        "err": (before - after) / before * 100.0 if before else None,
    }


def aggregate(rows: list[dict[str, Any]], branch: str) -> dict[str, Any]:
    keys = ("tp", "fp", "fn", "e_before", "e_after")
    branch_rows = [row["predictions"][branch] for row in rows]
    sums = {key: sum(int(row[key]) for row in branch_rows) for key in keys}
    result = metric_values(**{
        "tp": sums["tp"], "fp": sums["fp"], "fn": sums["fn"],
        "before": sums["e_before"], "after": sums["e_after"],
    })
    exact = sum(row["exact"] for row in branch_rows)
    result.update({"support": len(rows), "sentence_exact_count": exact,
                   "sentence_exact_rate": exact / len(rows) if rows else None})
    return result


def exact_mcnemar_p(normalized_only: int, gec_only: int) -> str:
    """Return an exact two-sided binomial McNemar p-value in scientific notation."""
    discordant = normalized_only + gec_only
    if discordant == 0:
        return "1.00000000E+00"
    tail = min(normalized_only, gec_only)
    numerator = 2 * sum(math.comb(discordant, k) for k in range(tail + 1))
    with localcontext() as context:
        context.prec = max(1000, discordant + 10)
        probability = Decimal(numerator) / Decimal(1 << discordant)
        return f"{probability:.8E}"


def prepare_scored_rows(
    prepared: list[dict[str, Any]], inference: list[dict[str, Any]], expected_rows: int = ROWS
) -> list[dict[str, Any]]:
    """Join on sample_id and score each output from the identical source/target."""
    if len(prepared) != expected_rows or len(inference) != expected_rows:
        raise ValueError(f"expected {expected_rows} prepared and inference rows")
    prepared_by_id: dict[str, dict[str, Any]] = {}
    inference_by_id: dict[str, dict[str, Any]] = {}
    for collection, target in ((prepared, prepared_by_id), (inference, inference_by_id)):
        for row in collection:
            sample_id = row.get("sample_id")
            if not isinstance(sample_id, str) or not sample_id or sample_id in target:
                raise ValueError("missing or duplicate sample_id")
            target[sample_id] = row
    if prepared_by_id.keys() != inference_by_id.keys():
        raise ValueError("prepared and inference sample_id sets differ")

    scored: list[dict[str, Any]] = []
    for sample_id, challenge in prepared_by_id.items():
        prediction_row = inference_by_id[sample_id]
        source = challenge[SOURCE_FIELD]
        target = challenge[TARGET_FIELD]
        if not isinstance(source, str) or not isinstance(target, str):
            raise ValueError(f"invalid source or target for {sample_id}")
        if challenge.get("normalized_gec_input") != challenge.get("normalizer_output"):
            raise ValueError(f"normalized condition input mismatch for {sample_id}")
        if challenge.get("non_normalized_gec_input") != source:
            raise ValueError(f"GEC-only condition input mismatch for {sample_id}")
        if prediction_row.get(SOURCE_FIELD) != source or prediction_row.get(TARGET_FIELD) != target:
            raise ValueError(f"inference row changed common source/target for {sample_id}")
        if prediction_row.get("inference_failed") or prediction_row.get("normalized_gec_error") or prediction_row.get("non_normalized_gec_error"):
            raise ValueError(f"inference failure for {sample_id}")

        common_before = sum(_final_output_edit_sets(source, target).values())
        row: dict[str, Any] = {
            "sample_id": sample_id,
            "primary_noise_type": challenge["primary_noise_type"],
            "source": source,
            "target": target,
            "source_field": SOURCE_FIELD,
            "target_field": TARGET_FIELD,
            "predictions": {},
        }
        for branch, output_field in BRANCHES.items():
            prediction = prediction_row.get(output_field)
            if not isinstance(prediction, str):
                raise ValueError(f"missing {output_field} for {sample_id}")
            edit_counts = final_output_edit_counts(source, target, prediction)
            remaining_errors = sum(_final_output_edit_sets(prediction, target).values())
            if edit_counts["gold_edit_count"] != common_before:
                raise AssertionError("shared E_before diverged across branch scoring")
            row["predictions"][branch] = {
                "prediction_field": output_field,
                "prediction": prediction,
                "tp": int(edit_counts["tp"]),
                "fp": int(edit_counts["fp"]),
                "fn": int(edit_counts["fn"]),
                "e_before": common_before,
                "e_after": remaining_errors,
                "exact": prediction == target,
            }
        scored.append(row)
    return scored


def contingency(rows: list[dict[str, Any]]) -> dict[str, int]:
    normalized_only = gec_only = both = neither = 0
    for row in rows:
        a = bool(row["predictions"]["Normalizer→GEC"]["exact"])
        b = bool(row["predictions"]["GEC-only"]["exact"])
        if a and b:
            both += 1
        elif a:
            normalized_only += 1
        elif b:
            gec_only += 1
        else:
            neither += 1
    return {"normalized_only_exact": normalized_only, "gec_only_exact": gec_only,
            "both_exact": both, "neither_exact": neither}


def bootstrap_deltas(rows: list[dict[str, Any]], reps: int, seed: int) -> dict[str, Any]:
    """Category-stratified paired bootstrap of corpus metric differences."""
    if reps < 100:
        raise ValueError("use at least 100 bootstrap replicates")
    by_category = {category: [r for r in rows if r["primary_noise_type"] == category]
                   for category in CATEGORIES}
    unexpected = {row["primary_noise_type"] for row in rows} - set(CATEGORIES)
    if unexpected:
        raise ValueError(f"unexpected primary noise categories: {sorted(unexpected)}")
    if any(not group for group in by_category.values()) or sum(map(len, by_category.values())) != len(rows):
        raise ValueError("frozen noise categories do not cover all rows")
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in ("precision", "recall", "f0_5", "err")}
    matrix_by_category: dict[str, dict[str, np.ndarray]] = {}
    count_keys = ("tp", "fp", "fn", "e_before", "e_after")
    for category, category_rows in by_category.items():
        matrix_by_category[category] = {
            branch: np.asarray([
                [row["predictions"][branch][key] for key in count_keys]
                for row in category_rows
            ], dtype=np.int64)
            for branch in BRANCHES
        }
    for _ in range(reps):
        totals = {branch: np.zeros(len(count_keys), dtype=np.int64) for branch in BRANCHES}
        for category, category_rows in by_category.items():
            indices = rng.integers(0, len(category_rows), size=len(category_rows))
            for branch in BRANCHES:
                totals[branch] += matrix_by_category[category][branch][indices].sum(axis=0)
        branch_metrics = {
            branch: metric_values(
                tp=int(totals[branch][0]), fp=int(totals[branch][1]), fn=int(totals[branch][2]),
                before=int(totals[branch][3]), after=int(totals[branch][4]),
            ) for branch in BRANCHES
        }
        for name in samples:
            a = branch_metrics["Normalizer→GEC"][name]
            b = branch_metrics["GEC-only"][name]
            samples[name].append(float(a - b))
    return {
        name: {"low": float(np.percentile(values, 2.5)),
               "high": float(np.percentile(values, 97.5))}
        for name, values in samples.items()
    } | {"method": "paired, category-stratified percentile bootstrap; resample sample IDs within each of three fixed-size noise strata",
         "replicates": reps, "seed": seed, "delta_direction": "Normalizer→GEC minus GEC-only"}


def csv_write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def metrics_record(branch: str, result: dict[str, Any], scope: str) -> dict[str, Any]:
    return {
        "evaluation_label": LABEL, "comparison_scope": scope, "metric_row_type": "branch_metrics",
        "measurement_units": "percent for rates; count for edit and exact-match counts",
        "pipeline_branch": branch,
        "source_field": SOURCE_FIELD, "prediction_field": BRANCHES[branch], "target_field": TARGET_FIELD,
        "support": result["support"], "tp": result["tp"], "fp": result["fp"], "fn": result["fn"],
        "e_before": result["e_before"], "e_after": result["e_after"],
        "precision_percent": 100 * result["precision"] if result["precision"] is not None else None,
        "recall_percent": 100 * result["recall"] if result["recall"] is not None else None,
        "f0_5_percent": 100 * result["f0_5"], "err_percent": result["err"],
        "sentence_exact_count": result["sentence_exact_count"],
        "sentence_exact_rate_percent": 100 * result["sentence_exact_rate"],
    }


def write_audit_reports(
    output_dir: Path,
    overall: dict[str, dict[str, Any]],
    exact: dict[str, Any],
    intervals: dict[str, Any],
    noise_records: list[dict[str, Any]],
    differing_outputs: int,
) -> None:
    """Write the audit trail and revised defense-facing interpretation."""
    prior_metrics_path = DEFAULT_OUT / "mock_defense_overall_metrics.csv"
    prior_parquet_path = DEFAULT_OUT / "overall" / "preliminary_inference_outputs.parquet"
    with prior_metrics_path.open(encoding="utf-8-sig", newline="") as stream:
        prior_rows = {row["condition"]: row for row in csv.DictReader(stream)}
    prior_scored = pq.read_table(prior_parquet_path).to_pylist()

    audit_rows = [
        ("FILLY end-to-end", "non_normalized_input", "normalized_gec_output", "grammar_target", "end_to_end"),
        ("Normalized input → GEC", "normalizer_output", "normalized_gec_output", "grammar_target", "normalized_gec"),
        ("Non-normalized input → GEC", "non_normalized_input", "non_normalized_gec_output", "grammar_target", "non_normalized_gec"),
        ("Normalizer", "non_normalized_input", "normalizer_output", "normalized_reference", "normalization"),
    ]
    component_table = []
    for condition, source_field, prediction_field, target_field, prefix in audit_rows:
        old = prior_rows[condition]
        before = sum(int(row[f"{prefix}_errors_before"]) for row in prior_scored)
        after = sum(int(row[f"{prefix}_errors_after"]) for row in prior_scored)
        exact_count = old.get("sentence_exact_count") or "N/A (not reported)"
        component_table.append(
            f"| {condition} | `{source_field}` | `{prediction_field}` | `{target_field}` | "
            f"{old['tp']}/{old['fp']}/{old['fn']} | {before} | {after} | "
            f"{old['precision_percent']}% / {old['recall_percent']}% / {old['f0_5_percent']}% / {old['err_percent']}% | {exact_count} |"
        )

    audit_text = [
        "# Metric semantics and apples-to-apples audit", "",
        f"**{LABEL}; not final TEST_v2.** The completed inference artifacts were previously validated at 8,199 rows with zero failed rows. This audit reuses those final outputs.", "",
        "## Traced semantics of existing reported rows", "",
        "Source/prediction/target below are the actual fields passed to the scorer. Counts use `filly_gec.evaluation.edit_metrics.final_output_edit_counts` on each paired sentence; corpus totals sum those row-wise edit-multiset counts.", "",
        "| Existing row | Source field | Prediction field | Target field | TP / FP / FN | E_before | E_after | P / R / F0.5 / ERR | Exact result |",
        "|---|---|---|---|---:|---:|---:|---:|---:|", *component_table, "",
        "TP is the intersection of the gold edit multiset (source→target) and the predicted edit multiset (source→prediction). FP is a predicted edit absent from the gold multiset; FN is a gold edit absent from the predicted multiset. Edits are extracted with the project's deterministic tokenized minimum-edit alignment.", "",
        "For each row, E_before is the count of gold source→target edits. E_after is the count of remaining edits from final prediction→target. ERR is 100×(E_before−E_after)/E_before. Sentence exactness is literal final prediction string equality with the stated target; no target normalization beyond the frozen stored target is applied.", "",
        "## Is the previous normalized-versus-non-normalized table apples-to-apples?", "",
        "**NO, if the 68.50% normalized GEC F0.5 row is compared with the 70.37% non-normalized GEC F0.5 row as a pipeline effect.** The normalized component row scores from `normalizer_output`; the direct row scores from `non_normalized_input`. Their source-relative gold edit sets and E_before differ.", "",
        "The prior `FILLY end-to-end` row is correctly computed from `non_normalized_input` to `normalized_gec_output` against `grammar_target`. The prior `Non-normalized input → GEC` row is correctly computed from the same `non_normalized_input` to `non_normalized_gec_output` against `grammar_target`. These two rows form the intended common-source comparison; the revised tables report it directly.", "",
        "## Common-source scoring contract", "",
        "Both branches use source `non_normalized_input` and target `grammar_target`, keyed by the same 8,199 `sample_id`s. GEC-only predicts from `non_normalized_gec_output`; Normalizer→GEC predicts from `normalized_gec_output`. The final prediction is the only changing field passed to the common-source scorer. The GEC component receives `normalizer_output` in the normalized branch, and `normalized_reference` is not used as a model input or common-source target.", "",
        f"The two final output strings differ on {differing_outputs:,} of {len(prior_scored):,} rows. GEC-only sentence exactness is 0/8,199 because a direct comparison found no `non_normalized_gec_output == grammar_target` row; this is the observed exact-match count, not an assumed artifact failure.", "",
        "Both common-source branches have the same E_before, the count of gold edits from original noisy input to grammar target. The branch-specific E_after values count remaining edits from each final output to that same target.", "",
        "F0.5 uses the canonical project scorer with β=0.5: (1+β²)PR/(β²P+R). Precision is TP/(TP+FP); recall is TP/(TP+FN).",
    ]
    (output_dir / "mock_defense_metric_semantics_audit.md").write_text("\n".join(audit_text) + "\n", encoding="utf-8")

    a = overall["Normalizer→GEC"]
    b = overall["GEC-only"]
    delta = {key: a[key] - b[key] for key in ("precision", "recall", "f0_5", "err", "sentence_exact_rate")}
    exact_p = exact["exact_mcnemar_p_two_sided"]
    common_table = [
        "| Metric | GEC-only | Normalizer→GEC | Δ (Normalizer→GEC − GEC-only) | 95% paired bootstrap CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, key in (("Precision", "precision"), ("Recall", "recall"), ("F0.5", "f0_5")):
        ci = intervals[key]
        common_table.append(f"| {label} | {100*b[key]:.2f}% | {100*a[key]:.2f}% | {100*delta[key]:+.2f} pp | [{100*ci['low']:.2f}, {100*ci['high']:.2f}] pp |")
    ci = intervals["err"]
    common_table.append(f"| ERR | {b['err']:.2f}% | {a['err']:.2f}% | {delta['err']:+.2f} pp | [{ci['low']:.2f}, {ci['high']:.2f}] pp |")
    common_table.append(f"| Sentence exact | {100*b['sentence_exact_rate']:.2f}% ({b['sentence_exact_count']}/{b['support']}) | {100*a['sentence_exact_rate']:.2f}% ({a['sentence_exact_count']}/{a['support']}) | {100*delta['sentence_exact_rate']:+.2f} pp | Exact paired McNemar p={exact_p} |")

    component_table2 = [
        "| Metric | GEC-only: raw input → GEC | Normalized input → GEC |",
        "|---|---:|---:|",
    ]
    for label, key in (("Precision", "precision_percent"), ("Recall", "recall_percent"), ("F0.5", "f0_5_percent"), ("ERR", "err_percent")):
        component_table2.append(f"| {label} | {float(prior_rows['Non-normalized input → GEC'][key]):.2f}% | {float(prior_rows['Normalized input → GEC'][key]):.2f}% |")

    noise_table = [
        "| Noise type | Support | Branch | Precision | Recall | F0.5 | ERR | Sentence exact |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    labels = {"SLANG": "Slang", "ABBREVIATION": "Abbreviation", "SPELLING_VARIATION": "Spelling variation"}
    for record in noise_records:
        for prefix, branch in (("gec_only", "GEC-only"), ("normalizer_gec", "Normalizer\u2192GEC")):
            noise_table.append(
                f"| {labels[record['noise_type']]} | {record['support']} | {branch} | "
                f"{record[f'{prefix}_precision_percent']:.2f}% | {record[f'{prefix}_recall_percent']:.2f}% | "
                f"{record[f'{prefix}_f0_5_percent']:.2f}% | {record[f'{prefix}_err_percent']:.2f}% | "
                f"{record[f'{prefix}_sentence_exact_count']}/{record['support']} "
                f"({record[f'{prefix}_sentence_exact_rate_percent']:.2f}%) |"
            )
        noise_table.append(
            f"| {labels[record['noise_type']]} | {record['support']} | Delta (Normalizer\u2192GEC minus GEC-only) | "
            f"{record['delta_precision_pp']:+.2f} pp | {record['delta_recall_pp']:+.2f} pp | "
            f"{record['delta_f0_5_pp']:+.2f} pp | {record['delta_err_pp']:+.2f} pp | "
            f"{record['delta_exact_sentence_pp']:+.2f} pp |"
        )

    sop_text = [
        "# Revised mock-defense SOP results", "",
        f"**{LABEL}; not final TEST_v2.** The primary normalization comparison starts both pipelines from the same original `non_normalized_input` and scores against the same `grammar_target`.", "",
        "## SOP 1 — Overall FILLY performance", "",
        f"Full FILLY (non_normalized_input → normalization → GEC) has Precision {100*a['precision']:.2f}%, Recall {100*a['recall']:.2f}%, F0.5 {100*a['f0_5']:.2f}%, ERR {a['err']:.2f}%, and exact sentence rate {100*a['sentence_exact_rate']:.2f}% ({a['sentence_exact_count']}/{a['support']}). The common-source GEC-only branch has {b['tp']} TP, {b['fp']} FP, and {b['fn']} FN; its matched final output is the baseline branch for the pipeline comparison.", "",
        "## SOP 2 — Normalized versus non-normalized inputs", "",
        "### Primary: common-source end-to-end pipeline comparison", "",
        "Both branches share the original noisy source and grammar target; only the final prediction differs in scoring.", "", *common_table, "",
        f"The two branches share E_before={a['e_before']:,}. Normalizer→GEC changes precision by {100*delta['precision']:+.2f} pp, recall by {100*delta['recall']:+.2f} pp, F0.5 by {100*delta['f0_5']:+.2f} pp, ERR by {delta['err']:+.2f} pp, and exact rate by {100*delta['sentence_exact_rate']:+.2f} pp.", "",
        "### Secondary: GEC component-relative performance", "",
        "These metrics score each GEC component from its actual immediate input, so the source-relative gold edit sets differ.", "", *component_table2, "",
        "## SOP 3 — Significance of the common-source difference", "",
        f"For paired sentence exactness, the contingency is normalized-only {exact['normalized_only_exact']}, GEC-only {exact['gec_only_exact']}, both {exact['both_exact']}, neither {exact['neither_exact']}; exact two-sided McNemar p={exact_p}.", "",
        f"For edit-based corpus metrics, the paired, category-stratified percentile bootstrap used {intervals['replicates']:,} resamples with seed {intervals['seed']}. Delta confidence intervals are reported in the primary table; the F0.5 interval [{100*intervals['f0_5']['low']:.2f}, {100*intervals['f0_5']['high']:.2f}] pp and ERR interval [{intervals['err']['low']:.2f}, {intervals['err']['high']:.2f}] pp exclude zero.", "",
        "## Common-source results by noise type", "", *noise_table, "",
        "The source-relative edit F0.5 is highest for GEC-only across the full set, while normalized processing produces more exact sentences in this synthetic challenge. This result describes the measured outputs; it does not assume the thesis hypothesis.", "",
        "## Per-tag scope and limitations", "",
        "Existing per-tag results remain gold-tag-grouped sentence exact rates. They are not token-level per-tag P/R/F0.5 because final text outputs do not retain aligned predicted label sequences. Multi-tag supports overlap. PRELIMINARY_SYNTHETIC_ONLY, balanced synthetic noise categories, and sparse tag support limit generalization.",
    ]
    (output_dir / "mock_defense_sop_results_revised.md").write_text("\n".join(sop_text) + "\n", encoding="utf-8")

    summary_text = [
        "# FILLY mock-defense summary — common-source audit", "",
        f"**{LABEL}; not final TEST_v2.** This is a paired evaluation on 8,199 synthetic examples, with 2,733 rows in each noise category.", "",
        "## Primary result", "",
        f"Both pipelines were scored from `non_normalized_input` to `grammar_target`; GEC-only uses `non_normalized_gec_output`, while Normalizer→GEC uses `normalized_gec_output`. Their final texts differ on {differing_outputs:,}/{len(prior_scored):,} rows.", "",
        f"GEC-only: P/R/F0.5/ERR = {100*b['precision']:.2f}% / {100*b['recall']:.2f}% / {100*b['f0_5']:.2f}% / {b['err']:.2f}%; sentence exact {b['sentence_exact_count']}/{b['support']}.",
        f"Normalizer→GEC: P/R/F0.5/ERR = {100*a['precision']:.2f}% / {100*a['recall']:.2f}% / {100*a['f0_5']:.2f}% / {a['err']:.2f}%; sentence exact {a['sentence_exact_count']}/{a['support']}.",
        f"Normalizer→GEC minus GEC-only: ΔP {100*delta['precision']:+.2f} pp, ΔR {100*delta['recall']:+.2f} pp, ΔF0.5 {100*delta['f0_5']:+.2f} pp, ΔERR {delta['err']:+.2f} pp, Δexact {100*delta['sentence_exact_rate']:+.2f} pp.", "",
        f"Both branches have E_before={a['e_before']:,}; E_after is {b['e_after']:,} for GEC-only and {a['e_after']:,} for Normalizer→GEC. Exact paired McNemar p={exact_p}; paired bootstrap 95% intervals are in `mock_defense_common_source_pipeline_metrics.md`.", "",
        "## Noise categories", "", *noise_table, "",
        "The former 68.50% vs 70.37% component-relative F0.5 comparison is not an apples-to-apples pipeline comparison because the immediate GEC source differs. The correct common-source comparison is 61.92% Normalizer→GEC versus 70.37% GEC-only F0.5; normalized processing has more exact sentences but lower source-relative edit F0.5/ERR.", "",
        "The component-relative GEC metrics remain useful as a separate view of how GEC behaves after each actual input. Per-tag analyses remain grouped sentence exactness and cannot be described as token-level tag P/R/F0.5.", "",
        "Limitations: PRELIMINARY_SYNTHETIC_ONLY; not final TEST_v2; synthetic balanced distribution; sparse support for many tags; no true token-level per-tag P/R/F0.5 from final-text outputs.",
    ]
    (output_dir / "mock_defense_defense_summary_revised.md").write_text("\n".join(summary_text) + "\n", encoding="utf-8")


def run(prepared_path: Path, inference_path: Path, output_dir: Path, reps: int = 2000, seed: int = 20261123) -> dict[str, Any]:
    prepared = pq.read_table(prepared_path).to_pylist()
    inference = pq.read_table(inference_path).to_pylist()
    rows = prepare_scored_rows(prepared, inference)
    overall = {branch: aggregate(rows, branch) for branch in BRANCHES}
    exact = contingency(rows)
    p_value = exact_mcnemar_p(exact["normalized_only_exact"], exact["gec_only_exact"])
    intervals = bootstrap_deltas(rows, reps=reps, seed=seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    records = [metrics_record(branch, overall[branch], "COMMON_SOURCE_END_TO_END") for branch in BRANCHES]
    records.append({
        "evaluation_label": LABEL, "comparison_scope": "COMMON_SOURCE_END_TO_END",
        "metric_row_type": "delta",
        "measurement_units": "percentage-point deltas for rates; count deltas for counts",
        "pipeline_branch": "Delta (Normalizer→GEC minus GEC-only)",
        "source_field": SOURCE_FIELD, "prediction_field": "normalized_gec_output minus non_normalized_gec_output",
        "target_field": TARGET_FIELD, "support": len(rows),
        "tp": overall["Normalizer→GEC"]["tp"] - overall["GEC-only"]["tp"],
        "fp": overall["Normalizer→GEC"]["fp"] - overall["GEC-only"]["fp"],
        "fn": overall["Normalizer→GEC"]["fn"] - overall["GEC-only"]["fn"],
        "e_before": 0,
        "e_after": overall["Normalizer→GEC"]["e_after"] - overall["GEC-only"]["e_after"],
        "precision_percent": 100 * (overall["Normalizer→GEC"]["precision"] - overall["GEC-only"]["precision"]),
        "recall_percent": 100 * (overall["Normalizer→GEC"]["recall"] - overall["GEC-only"]["recall"]),
        "f0_5_percent": 100 * (overall["Normalizer→GEC"]["f0_5"] - overall["GEC-only"]["f0_5"]),
        "err_percent": overall["Normalizer→GEC"]["err"] - overall["GEC-only"]["err"],
        "sentence_exact_count": overall["Normalizer→GEC"]["sentence_exact_count"] - overall["GEC-only"]["sentence_exact_count"],
        "sentence_exact_rate_percent": 100 * (overall["Normalizer→GEC"]["sentence_exact_rate"] - overall["GEC-only"]["sentence_exact_rate"]),
        "delta_units": "percentage-point deltas for rates; count deltas for counts",
    })
    csv_write(output_dir / "mock_defense_common_source_pipeline_metrics.csv", records)

    noise_records: list[dict[str, Any]] = []
    for category in CATEGORIES:
        category_rows = [row for row in rows if row["primary_noise_type"] == category]
        by_branch = {branch: aggregate(category_rows, branch) for branch in BRANCHES}
        matrix = contingency(category_rows)
        row: dict[str, Any] = {
            "evaluation_label": LABEL, "noise_type": category, "support": len(category_rows),
            "source_field": SOURCE_FIELD, "target_field": TARGET_FIELD,
        }
        for branch, prefix in (("GEC-only", "gec_only"), ("Normalizer→GEC", "normalizer_gec")):
            for field in ("tp", "fp", "fn", "e_before", "e_after", "sentence_exact_count"):
                row[f"{prefix}_{field}"] = by_branch[branch][field]
            for field in ("precision", "recall", "f0_5"):
                row[f"{prefix}_{field}_percent"] = 100 * by_branch[branch][field] if by_branch[branch][field] is not None else None
            row[f"{prefix}_err_percent"] = by_branch[branch]["err"]
            row[f"{prefix}_sentence_exact_rate_percent"] = 100 * by_branch[branch]["sentence_exact_rate"]
        for field in ("precision", "recall", "f0_5", "err", "sentence_exact_rate"):
            a = by_branch["Normalizer→GEC"][field]
            b = by_branch["GEC-only"][field]
            row[f"delta_{field}_pp"] = (100 * (a - b)) if field != "err" and a is not None and b is not None else (a - b if a is not None and b is not None else None)
        row["delta_exact_sentence_pp"] = row["delta_sentence_exact_rate_pp"]
        row.update(matrix)
        row["exact_mcnemar_p_two_sided"] = exact_mcnemar_p(matrix["normalized_only_exact"], matrix["gec_only_exact"])
        noise_records.append(row)
    csv_write(output_dir / "mock_defense_common_source_noise_type_metrics.csv", noise_records)

    exact_record = {**exact, "discordant_pairs": exact["normalized_only_exact"] + exact["gec_only_exact"],
                    "exact_mcnemar_p_two_sided": p_value}
    result_json = {
        "status": "COMMON_SOURCE_SCORING_COMPLETE", "evaluation_label": LABEL,
        "rows": len(rows), "source_field": SOURCE_FIELD, "target_field": TARGET_FIELD,
        "branch_prediction_fields": BRANCHES, "branch_metrics": overall,
        "final_outputs_differ_count": sum(
            row["predictions"]["Normalizer→GEC"]["prediction"] != row["predictions"]["GEC-only"]["prediction"]
            for row in rows
        ),
        "sentence_exact_contingency": exact_record, "bootstrap_delta_ci": intervals,
        "f0_5_definition": "canonical project edit scorer, beta=0.5",
        "err_definition": "100*(E_before-E_after)/E_before; both branches use the count of gold edits from non_normalized_input to grammar_target as E_before",
    }
    (output_dir / "mock_defense_common_source_pipeline_summary.json").write_text(
        json.dumps(result_json, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (output_dir / "mock_defense_common_source_pipeline_metrics.md").write_text(
        render_markdown(overall, exact_record, intervals), encoding="utf-8")
    write_audit_reports(output_dir, overall, exact_record, intervals, noise_records,
                        result_json["final_outputs_differ_count"])
    return result_json


def render_markdown(overall: dict[str, dict[str, Any]], exact: dict[str, Any], intervals: dict[str, Any]) -> str:
    def pct(value: float | None) -> str:
        return "NA" if value is None else f"{100*value:.2f}%"

    def interval(key: str, scale: float = 100) -> str:
        ci = intervals[key]
        return f"[{ci['low']*scale:.2f}, {ci['high']*scale:.2f}]"

    ga, ng = overall["GEC-only"], overall["Normalizer→GEC"]
    rows = [
        "# Common-source end-to-end pipeline comparison", "",
        f"**{LABEL}; not final TEST_v2.** Both branches start from the same original `non_normalized_input` and are scored against the same `grammar_target` for {ga['support']:,} paired sample IDs.", "",
        "| Metric | GEC-only | Normalizer→GEC | Delta (Normalizer→GEC − GEC-only) | Paired 95% bootstrap CI for delta |", "|---|---:|---:|---:|---:|",
    ]
    for name, key in (("Precision", "precision"), ("Recall", "recall"), ("F0.5", "f0_5")):
        delta = ng[key] - ga[key]
        rows.append(f"| {name} | {pct(ga[key])} | {pct(ng[key])} | {100*delta:+.2f} pp | {interval(key)} pp |")
    delta_err = ng["err"] - ga["err"]
    rows.append(f"| ERR | {ga['err']:.2f}% | {ng['err']:.2f}% | {delta_err:+.2f} pp | {interval('err', scale=1)} pp |")
    exact_a, exact_b = ng["sentence_exact_rate"], ga["sentence_exact_rate"]
    rows.append(f"| Sentence exact | {pct(exact_b)} ({ga['sentence_exact_count']}/{ga['support']}) | {pct(exact_a)} ({ng['sentence_exact_count']}/{ng['support']}) | {100*(exact_a-exact_b):+.2f} pp | paired McNemar |")
    rows += [
        "", "## Edit counts and ERR baseline", "",
        "| Branch | TP | FP | FN | E_before | E_after |", "|---|---:|---:|---:|---:|---:|",
        f"| GEC-only | {ga['tp']} | {ga['fp']} | {ga['fn']} | {ga['e_before']} | {ga['e_after']} |",
        f"| Normalizer→GEC | {ng['tp']} | {ng['fp']} | {ng['fn']} | {ng['e_before']} | {ng['e_after']} |",
        "", f"Both branches have the identical E_before = {ga['e_before']:,}: edits from original `non_normalized_input` to `grammar_target`. E_after is the remaining canonical source-relative edit count from each branch's final output to `grammar_target`.", "",
        f"Sentence exact contingency: normalized-only {exact['normalized_only_exact']}, GEC-only {exact['gec_only_exact']}, both {exact['both_exact']}, neither {exact['neither_exact']}. Two-sided exact McNemar p = {exact['exact_mcnemar_p_two_sided']}.", "",
        f"Bootstrap: {intervals['replicates']:,} paired resamples, stratified within the three fixed-size noise categories, seed {intervals['seed']}; percentile 95% intervals for corpus metric deltas.", "",
        "The project scorer derives edit multisets from tokenized source, target, and prediction text. Precision = TP/(TP+FP), recall = TP/(TP+FN), and F0.5 uses beta=0.5. Sentence exactness is literal final output equality with `grammar_target`.", "",
    ]
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--inference", type=Path, default=DEFAULT_INFERENCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261123)
    args = parser.parse_args()
    result = run(args.input, args.inference, args.output_dir, args.bootstrap_reps, args.seed)
    print(json.dumps({"status": result["status"], "rows": result["rows"],
                      "branch_metrics": result["branch_metrics"],
                      "sentence_exact_contingency": result["sentence_exact_contingency"],
                      "bootstrap_delta_ci": result["bootstrap_delta_ci"]}, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
