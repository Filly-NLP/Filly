"""Stratified row-level statistics and Experiment Paper Tables 1–10.

This program is gated on the independently validated provenance_gate.json.
It consumes already scored row-level data and aggregates; it does not run GEC,
normalization, or canonical edit alignment.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import warnings
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from scipy import stats

ALPHA = 0.05
METRICS = ("precision", "recall", "f0_5", "err")
ANOVA_METRICS = ("precision", "recall", "f0_5")
NOISES = ("SLANG", "ABBREVIATION", "SPELLING_VARIATION")
STRATA = ("PRELIMINARY_SYNTHETIC_TUNING", "FILLY_MANUAL_GEC_POSITIVE_EXTENSION", "POOLED_COMBINED")
EXPECTED_INPUT_SHA = "0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35"
EXPECTED_CHECKPOINT_SHA = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
EXPECTED_MODEL_REVISION = "acb6b204dfb1afdd7476eae5da234cbcf8899846"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def check_gate(path: Path, scored_dir: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"validated provenance gate is required before statistics: {path}")
    gate = json.loads(path.read_text(encoding="utf-8"))
    if gate.get("status") != "VALIDATED":
        raise ValueError(f"provenance gate has not passed: {gate.get('status')!r}")
    sha_block, pins = gate.get("sha256", {}), gate.get("pins", {})
    prediction_sha = sha_block.get("prediction")
    input_sha = sha_block.get("input")
    checkpoint_sha = pins.get("checkpoint")
    model_revision = pins.get("revision")
    if (not isinstance(prediction_sha, str) or len(prediction_sha) != 64
            or any(ch not in "0123456789abcdef" for ch in prediction_sha.lower())
            or input_sha != EXPECTED_INPUT_SHA or checkpoint_sha != EXPECTED_CHECKPOINT_SHA
            or model_revision != EXPECTED_MODEL_REVISION):
        raise ValueError("provenance gate does not bind the expected prediction/input/checkpoint/model")
    prediction_sha = prediction_sha.lower()
    artifact_paths = gate.get("artifact_paths", {})
    pred_value, input_value = artifact_paths.get("prediction"), artifact_paths.get("input")
    if not isinstance(pred_value, str) or not isinstance(input_value, str):
        raise ValueError("provenance gate is missing artifact_paths.prediction/input")
    pred_path, input_path = Path(pred_value), Path(input_value)
    if not pred_path.is_file() or sha256(pred_path) != prediction_sha:
        raise ValueError("prediction hash differs from validated provenance gate")
    if not input_path.is_file() or sha256(input_path) != input_sha:
        raise ValueError("inference input hash differs from validated provenance gate")
    if pins.get("input") != input_sha or pins.get("prediction") != prediction_sha:
        raise ValueError("provenance gate input/prediction pins disagree with sha256 values")
    gold_sha = sha_block.get("gold")
    if not isinstance(gold_sha, str) or pins.get("gold") != gold_sha:
        raise ValueError("provenance gate does not bind the evaluation gold hash")
    if gate.get("all_id_joins_and_inputs_match") is not True or gate.get("trace_json_parse") != "PASS":
        raise ValueError("provenance gate ID/input joins or trace parsing did not pass")
    if gate.get("samples") != 9099 or gate.get("prediction_rows") != 18198:
        raise ValueError("provenance gate row counts do not match the pinned combined evaluation")
    if gate.get("conditions") != {"NORM": 9099, "RAW": 9099}:
        raise ValueError("provenance gate condition counts do not match the paired combined evaluation")
    for filename in ("paired_row_metrics.parquet", "aggregate_metrics.csv", "evaluation_manifest.json"):
        if not (scored_dir / filename).is_file():
            raise FileNotFoundError(f"scorer output missing: {scored_dir / filename}")
    score_manifest = scored_dir / "evaluation_manifest.json"
    manifest = json.loads(score_manifest.read_text(encoding="utf-8"))
    if manifest.get("status") != "POST_COLAB_SCORED":
        raise ValueError("scorer manifest does not report completed post-Colab scoring")
    if manifest.get("candidate_name") != "candidate_D_maximal_curated_one_total_per_sentence":
        raise ValueError("scorer manifest does not identify the pinned Candidate D normalization")
    inputs = manifest.get("inputs", {})
    if inputs.get("predictions", {}).get("sha256") != prediction_sha:
        raise ValueError("scorer manifest prediction hash differs from provenance gate")
    if inputs.get("inference_inputs", {}).get("sha256") != input_sha:
        raise ValueError("scorer manifest inference-input hash differs from provenance gate")
    if inputs.get("local_gold", {}).get("sha256") != gold_sha:
        raise ValueError("scorer manifest local-gold hash differs from provenance gate")
    if (inputs.get("predictions", {}).get("rows") != 18198
            or inputs.get("inference_inputs", {}).get("rows") != 18198
            or inputs.get("local_gold", {}).get("rows") != 9099):
        raise ValueError("scorer manifest row counts differ from the pinned combined evaluation")
    gate_record = inputs.get("provenance_gate", {})
    if gate_record.get("sha256") != sha256(path) or gate_record.get("status") != "VALIDATED":
        raise ValueError("scorer manifest does not bind this validated provenance gate")
    output_hashes = manifest.get("output_hashes", {})
    for filename in ("paired_row_metrics.parquet", "aggregate_metrics.csv"):
        expected = output_hashes.get(filename)
        if not isinstance(expected, str) or sha256(scored_dir / filename) != expected:
            raise ValueError(f"scorer manifest output hash mismatch: {filename}")
    return gate


def normality(values: list[float]) -> dict[str, Any]:
    n = len(values)
    out: dict[str, Any] = {"n": n, "normality_test": None, "normality_statistic": None, "normality_p_value": None}
    if n < 3:
        out["normality_test_status"] = "NOT_TESTABLE_N_LT_3"
    elif len(set(values)) == 1:
        out["normality_test_status"] = "UNDEFINED_CONSTANT_VALUES"
    elif n <= 5000:
        result = stats.shapiro(values)
        statistic, p_value = finite_float(result.statistic), finite_float(result.pvalue)
        out.update(normality_test="Shapiro-Wilk", normality_statistic=statistic,
                   normality_p_value=p_value,
                   normality_test_status="COMPUTED" if statistic is not None and p_value is not None else "UNDEFINED_NONFINITE_RESULT")
    else:
        result = stats.normaltest(values)
        statistic, p_value = finite_float(result.statistic), finite_float(result.pvalue)
        out.update(normality_test="D'Agostino-Pearson K-squared", normality_statistic=statistic,
                   normality_p_value=p_value,
                   normality_test_status="COMPUTED" if statistic is not None and p_value is not None else "UNDEFINED_NONFINITE_RESULT")
    return out


def distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "sd_sample": None, "median": None, "minimum": None,
                "maximum": None, "skew": None, "iqr_outlier_count": 0, "normality_test_status": "NOT_TESTABLE"}
    n = len(values)
    q1, q3 = (float(x) for x in __import__("numpy").percentile(values, [25, 75]))
    iqr = q3 - q1
    skew = finite_float(stats.skew(values, bias=False)) if n > 2 and len(set(values)) > 1 else None
    result = {"n": n, "mean": statistics.fmean(values),
              "sd_sample": statistics.stdev(values) if n > 1 else None,
              "median": statistics.median(values), "minimum": min(values), "maximum": max(values),
              "skew": skew,
              "q1": q1, "q3": q3,
              "iqr_outlier_count": sum(x < q1 - 1.5 * iqr or x > q3 + 1.5 * iqr for x in values)}
    result.update(normality(values))
    return result


def p_display(p: float | None) -> str | None:
    if p is None or not math.isfinite(p):
        return None
    return "<0.001" if p < .001 else f"{p:.3f}"


def paired_statistics(rows: list[dict[str, Any]], metric: str, stratum: str) -> tuple[dict[str, Any], dict[str, Any]]:
    field_n, field_r = f"norm_{metric}", f"raw_{metric}"
    pairs: list[tuple[float, float]] = []
    missing_norm = missing_raw = 0
    for row in rows:
        n, r = number(row.get(field_n)), number(row.get(field_r))
        if n is None:
            missing_norm += 1
        if r is None:
            missing_raw += 1
        if n is not None and r is not None:
            pairs.append((n, r))
    norm = [x for x, _ in pairs]
    raw = [y for _, y in pairs]
    diffs = [x - y for x, y in pairs]
    n = len(pairs)
    base = {"stratum": stratum, "metric": metric, "total_rows": len(rows), "n_complete_pairs": n,
            "undefined_normalized_n": missing_norm, "undefined_raw_n": missing_raw,
            "complete_pair_policy": "pairwise complete; undefined source metric remains null, never converted to zero",
            "undefined_reasons": {"precision": "TP+FP=0", "recall": "TP+FN=0",
                                  "f0_5": "1.25*TP+0.25*FN+FP=0", "err": "E_before=0"}}
    desc = {**base, "normalized_distribution": distribution(norm), "raw_distribution": distribution(raw),
            "paired_difference_distribution": distribution(diffs)}
    if n < 2:
        infer = {**base, "normalized_mean": statistics.fmean(norm) if norm else None,
                 "raw_mean": statistics.fmean(raw) if raw else None, "mean_difference": statistics.fmean(diffs) if diffs else None,
                 "sd_paired_differences": None, "t_statistic": None, "degrees_of_freedom": max(n - 1, 0),
                 "p_value": None, "p_display": None, "alpha": ALPHA,
                 "decision": "NOT_TESTABLE_INSUFFICIENT_COMPLETE_PAIRS", "cohens_dz": None,
                 "wilcoxon_statistic": None, "wilcoxon_p_value": None, "wilcoxon_status": "NOT_TESTABLE"}
        return infer, desc
    diff_sd = statistics.stdev(diffs)
    if all(d == 0 for d in diffs):
        w_stat, w_p, w_status = 0.0, 1.0, "ALL_PAIRED_DIFFERENCES_ZERO"
    else:
        try:
            w_result = stats.wilcoxon(norm, raw, alternative="two-sided", zero_method="wilcox", method="auto")
            w_stat, w_p, w_status = float(w_result.statistic), float(w_result.pvalue), "COMPUTED"
        except ValueError as exc:
            w_stat, w_p, w_status = None, None, f"NOT_TESTABLE:{exc}"
    mean_diff = statistics.fmean(diffs)
    if diff_sd == 0:
        infer = {**base, "normalized_mean": statistics.fmean(norm), "raw_mean": statistics.fmean(raw),
                 "mean_difference": mean_diff, "sd_paired_differences": diff_sd,
                 "t_statistic": None, "degrees_of_freedom": n - 1,
                 "p_value": None, "p_display": None, "alpha": ALPHA,
                 "decision": "NOT_TESTABLE_ZERO_PAIRED_DIFFERENCE_VARIANCE",
                 "effect_direction": "NORM_HIGHER" if mean_diff > 0 else "RAW_HIGHER" if mean_diff < 0 else "EQUAL_MEANS",
                 "cohens_dz": None, "cohens_dz_status": "UNDEFINED_ZERO_DIFFERENCE_VARIANCE",
                 "t_test_status": "UNDEFINED_ZERO_PAIRED_DIFFERENCE_VARIANCE",
                 "wilcoxon_statistic": w_stat, "wilcoxon_p_value": w_p, "wilcoxon_p_display": p_display(w_p),
                 "wilcoxon_status": w_status}
        return infer, desc
    t_result = stats.ttest_rel(norm, raw)
    t_stat, p = float(t_result.statistic), float(t_result.pvalue)
    if not math.isfinite(t_stat) or not math.isfinite(p):
        t_stat, p = None, None
        decision, test_status = "NOT_TESTABLE_NONFINITE_T_RESULT", "UNDEFINED_NONFINITE_T_RESULT"
    else:
        decision = "REJECT_H0_SIGNIFICANT_DIFFERENCE" if p <= ALPHA else "FAIL_TO_REJECT_H0"
        test_status = "COMPUTED"
    infer = {**base, "normalized_mean": statistics.fmean(norm), "raw_mean": statistics.fmean(raw),
             "mean_difference": mean_diff, "sd_paired_differences": diff_sd,
             "t_statistic": t_stat, "degrees_of_freedom": n - 1,
             "p_value": p, "p_display": p_display(p), "alpha": ALPHA,
             "decision": decision, "t_test_status": test_status,
             "effect_direction": "NORM_HIGHER" if mean_diff > 0 else "RAW_HIGHER" if mean_diff < 0 else "EQUAL_MEANS",
             "cohens_dz": mean_diff / diff_sd, "cohens_dz_status": "COMPUTED",
             "wilcoxon_statistic": w_stat, "wilcoxon_p_value": w_p, "wilcoxon_p_display": p_display(w_p),
             "wilcoxon_status": w_status}
    return infer, desc


def anova_statistics(rows: list[dict[str, Any]], metric: str, stratum: str, condition: str) -> tuple[dict[str, Any], dict[str, Any]]:
    prefix = "norm_" if condition == "NORM" else "raw_"
    groups = {noise: [number(r.get(prefix + metric)) for r in rows if r.get("primary_noise_type") == noise]
              for noise in NOISES}
    groups = {name: [x for x in values if x is not None] for name, values in groups.items()}
    nonempty = [v for v in groups.values() if v]
    n_total = sum(map(len, groups.values()))
    names_with_n2 = [name for name, vals in groups.items() if len(vals) >= 2]
    base = {"stratum": stratum, "condition": condition, "metric": metric,
            "slang_n": len(groups[NOISES[0]]), "abbreviation_n": len(groups[NOISES[1]]),
            "spelling_variation_n": len(groups[NOISES[2]]), "n_defined": n_total,
            "undefined_rows_omitted": len(rows) - n_total, "alpha": ALPHA}
    diag = {**base, "group_distributions": {k: distribution(v) for k, v in groups.items()}}
    if len(names_with_n2) != 3:
        return ({**base, "f_statistic": None, "degrees_of_freedom_between": None,
                 "degrees_of_freedom_within": None, "p_value": None, "decision": "NOT_TESTABLE_NEED_N_GE_2_EACH_GROUP",
                 "classic_status": "NOT_TESTABLE_NEED_N_GE_2_EACH_GROUP",
                 "welch_status": "NOT_TESTABLE_NEED_N_GE_2_EACH_GROUP",
                 "levene_status": "NOT_TESTABLE_NEED_N_GE_2_EACH_GROUP",
                 "kruskal_status": "NOT_TESTABLE_NEED_N_GE_2_EACH_GROUP"}, diag)
    samples = [groups[name] for name in NOISES]
    variances = [statistics.variance(x) for x in samples]
    # Brown-Forsythe / median-centered Levene test for homogeneity.
    if all(v == 0 for v in variances):
        lev_stat = lev_p = None
        lev_status = "UNDEFINED_ZERO_WITHIN_GROUP_VARIANCE"
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lev = stats.levene(*samples, center="median")
        lev_stat, lev_p = float(lev.statistic), float(lev.pvalue)
        if not math.isfinite(lev_stat) or not math.isfinite(lev_p):
            lev_stat = lev_p = None
            lev_status = "UNDEFINED_NONFINITE_RESULT"
        else:
            lev_status = "COMPUTED"
    if all(v == 0 for v in variances):
        f_classic = p_classic = None
        classic_status = "UNDEFINED_ZERO_WITHIN_GROUP_VARIANCE"
    else:
        classic = stats.f_oneway(*samples)
        f_classic, p_classic = float(classic.statistic), float(classic.pvalue)
        if not math.isfinite(f_classic) or not math.isfinite(p_classic):
            f_classic = p_classic = None
            classic_status = "UNDEFINED_NONFINITE_RESULT"
        else:
            classic_status = "COMPUTED"
    # Welch one-way ANOVA. Formula follows inverse-variance weighted group means.
    ns = [len(x) for x in samples]
    if any(v == 0 for v in variances):
        welch_f = welch_df2 = welch_p = None
        welch_status = "NOT_TESTABLE_ZERO_WITHIN_GROUP_VARIANCE"
    else:
        weights = [n / v for n, v in zip(ns, variances)]
        weight_sum = sum(weights)
        means = [statistics.fmean(x) for x in samples]
        weighted_mean = sum(w * m for w, m in zip(weights, means)) / weight_sum
        k = len(samples)
        s_term = sum((1 - w / weight_sum) ** 2 / (n - 1) for w, n in zip(weights, ns))
        correction = 1 + (2 * (k - 2) / (k * k - 1)) * s_term
        welch_f = (sum(w * (m - weighted_mean) ** 2 for w, m in zip(weights, means)) / (k - 1)) / correction
        welch_df2 = (k * k - 1) / (3 * s_term) if s_term else None
        welch_p = float(stats.f.sf(welch_f, k - 1, welch_df2)) if welch_df2 else None
        welch_status = "COMPUTED"
    if len(set(value for sample in samples for value in sample)) == 1:
        kw_stat, kw_p, kw_status = None, None, "UNDEFINED_ALL_VALUES_IDENTICAL"
    else:
        try:
            kw = stats.kruskal(*samples, nan_policy="raise")
            kw_stat, kw_p = float(kw.statistic), float(kw.pvalue)
            if not math.isfinite(kw_stat) or not math.isfinite(kw_p):
                kw_stat, kw_p, kw_status = None, None, "UNDEFINED_NONFINITE_RESULT"
            else:
                kw_status = "COMPUTED"
        except ValueError as exc:
            kw_stat, kw_p, kw_status = None, None, f"NOT_TESTABLE:{exc}"
    if classic_status != "COMPUTED":
        classic_decision = "NOT_TESTABLE_" + classic_status
    else:
        classic_decision = "REJECT_H0_GROUP_MEANS_DIFFER" if p_classic <= ALPHA else "FAIL_TO_REJECT_H0"
    welch_decision = ("REJECT_H0_GROUP_MEANS_DIFFER" if welch_p <= ALPHA else "FAIL_TO_REJECT_H0") if welch_p is not None else "NOT_TESTABLE_" + welch_status
    kruskal_decision = ("REJECT_H0_GROUP_DISTRIBUTIONS_EQUAL" if kw_p <= ALPHA else "FAIL_TO_REJECT_H0") if kw_p is not None else "NOT_TESTABLE_" + kw_status
    levene_decision = ("REJECT_H0_EQUAL_VARIANCES" if lev_p <= ALPHA else "FAIL_TO_REJECT_H0") if lev_p is not None else "NOT_TESTABLE_" + lev_status
    result = {**base, "f_statistic": f_classic, "degrees_of_freedom_between": 2,
              "degrees_of_freedom_within": n_total - 3, "p_value": p_classic, "p_display": p_display(p_classic),
              "decision": classic_decision, "classic_status": classic_status,
              "levene_brown_forsythe_statistic": lev_stat, "levene_p_value": lev_p,
              "levene_p_display": p_display(lev_p), "levene_decision": levene_decision,
              "levene_status": lev_status,
              "welch_f_statistic": welch_f, "welch_df_between": 2, "welch_df_within": welch_df2,
              "welch_p_value": welch_p, "welch_p_display": p_display(welch_p),
              "welch_decision": welch_decision, "welch_status": welch_status,
              "kruskal_statistic": kw_stat, "kruskal_degrees_of_freedom": 2,
              "kruskal_p_value": kw_p, "kruskal_p_display": p_display(kw_p),
              "kruskal_decision": kruskal_decision, "kruskal_status": kw_status,
              "group_variances": {name: var for name, var in zip(NOISES, variances)},
              "variance_ratio_max_min": max(variances) / min(variances) if min(variances) else None,
              "variance_ratio_status": "COMPUTED" if min(variances) else "UNDEFINED_ZERO_MIN_GROUP_VARIANCE"}
    return result, diag


def load_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    if not fields:
        fields = ["status"]
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False, allow_nan=False) if isinstance(value, (dict, list)) else value
                          for key, value in row.items()} for row in rows)


def aggregate_lookup(aggregates: list[dict[str, Any]], scope: str, stratum: str, condition: str | None,
                     noise: str | None) -> dict[str, Any] | None:
    for row in aggregates:
        if row.get("metric_scope") != scope:
            continue
        rstratum = row.get("stratum") or row.get("source_dataset_label") or "POOLED_COMBINED"
        if rstratum != stratum:
            continue
        if (row.get("condition") or None) != condition:
            continue
        if (row.get("primary_noise_type") or None) != noise:
            continue
        return row
    return None


def table_metrics(row: dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {"support": None, "tp": None, "fp": None, "fn": None, "e_before": None, "e_after": None,
                "precision": None, "recall": None, "f0_5": None, "err": None,
                "sentence_exact_count": None, "sentence_exact_rate": None, "status": "MISSING_AGGREGATE_ROW"}
    result = {key: number(row.get(key)) if key not in {"support", "tp", "fp", "fn", "e_before", "e_after", "sentence_exact_count"} else row.get(key)
              for key in ("support", "tp", "fp", "fn", "e_before", "e_after", "precision", "recall", "f0_5", "err", "sentence_exact_count", "sentence_exact_rate")}
    undefined = [metric for metric in ("precision", "recall", "f0_5", "err") if result[metric] is None]
    result["undefined_metrics"] = undefined
    result["status"] = "COMPUTED_WITH_UNDEFINED_METRICS" if undefined else "COMPUTED"
    return result


def build_tables(aggregates: list[dict[str, Any]], stats_doc: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    all_strata = ("PRELIMINARY_SYNTHETIC_TUNING", "FILLY_MANUAL_GEC_POSITIVE_EXTENSION", "POOLED_COMBINED")
    # Table 1 and 2 carry all provenance strata; the pooled rows are the thesis headline.
    t1, t2 = [], []
    for stratum in all_strata:
        for noise in (*NOISES, None):
            label = noise or "Overall"
            r = aggregate_lookup(aggregates, "NORMALIZATION_ONLY", stratum, None, noise)
            t1.append({"table": "Table 1", "source_stratum": stratum, "input_type": label, **table_metrics(r)})
            r = aggregate_lookup(aggregates, "GEC_STAGE_LOCAL", stratum, "NORM", noise)
            t2.append({"table": "Table 2", "source_stratum": stratum, "input_type": label, **table_metrics(r)})
    # Table 3 is exactly three distinct metric layers per provenance stratum.
    t3 = []
    layers = (("Text Normalization", "NORMALIZATION_ONLY", None),
              ("GECToR after Normalization", "GEC_STAGE_LOCAL", "NORM"),
              ("FILLY End-to-End Pipeline", "COMMON_SOURCE_END_TO_END", "NORM"))
    for stratum in all_strata:
        for label, scope, condition in layers:
            r = aggregate_lookup(aggregates, scope, stratum, condition, None)
            m = table_metrics(r)
            t3.append({"table": "Table 3", "source_stratum": stratum, "system_layer": label,
                       **{k: m[k] for k in ("precision", "recall", "f0_5", "err", "undefined_metrics", "support", "status")}})
    # Table 4: counts on the same raw source for both branches.
    t4 = []
    for stratum in all_strata:
        for condition in ("NORM", "RAW"):
            r = aggregate_lookup(aggregates, "COMMON_SOURCE_END_TO_END", stratum, condition, None)
            m = table_metrics(r)
            t4.append({"table": "Table 4", "source_stratum": stratum,
                       "input_condition": "Normalized → GECToR" if condition == "NORM" else "Non-normalized → GECToR",
                       **{k: m[k] for k in ("support", "tp", "fp", "fn", "e_before", "e_after", "status")}})
    # Table 5 uses full precision aggregates and includes explicit delta.
    t5 = []
    for stratum in all_strata:
        norm = aggregate_lookup(aggregates, "COMMON_SOURCE_END_TO_END", stratum, "NORM", None)
        raw = aggregate_lookup(aggregates, "COMMON_SOURCE_END_TO_END", stratum, "RAW", None)
        for metric in METRICS:
            nv, rv = number(norm.get(metric)) if norm else None, number(raw.get(metric)) if raw else None
            if norm is None or raw is None:
                status = "MISSING_AGGREGATE_ROW"
            elif nv is None or rv is None:
                status = "UNDEFINED_METRIC"
            else:
                status = "COMPUTED"
            t5.append({"table": "Table 5", "source_stratum": stratum, "metric": metric,
                       "normalized": nv, "non_normalized": rv,
                       "difference_norm_minus_raw": nv - rv if nv is not None and rv is not None else None,
                       "difference_units": "percentage_points" if metric in {"precision", "recall", "f0_5", "err"} else "native",
                       "status": status})
    t6 = []
    for stratum in all_strata:
        for condition in ("NORM", "RAW"):
            for noise in NOISES:
                m = table_metrics(aggregate_lookup(aggregates, "COMMON_SOURCE_END_TO_END", stratum, condition, noise))
                t6.append({"table": "Table 6", "source_stratum": stratum, "condition": condition,
                           "noise_type": noise, **{k: m[k] for k in ("support", "precision", "recall", "f0_5", "err", "undefined_metrics", "status")}})
    paired = stats_doc["paired_sample_t_tests"]
    t7 = [{"table": "Table 7", **{k: row.get(k) for k in ("stratum", "metric", "n_complete_pairs", "normalized_mean", "raw_mean", "mean_difference", "t_statistic", "degrees_of_freedom", "p_value", "p_display", "alpha", "decision", "t_test_status")}}
          for row in paired]
    t8 = []
    for row in paired:
        decision = row.get("decision")
        if decision == "REJECT_H0_SIGNIFICANT_DIFFERENCE":
            interp = f"Reject H0; the paired mean difference is statistically significant, direction {row.get('effect_direction')}."
        elif decision == "FAIL_TO_REJECT_H0":
            interp = "Fail to reject H0; the paired test does not show a statistically significant mean difference."
        else:
            interp = "No testable conclusion from available complete pairs."
        metric = row.get("metric")
        t8.append({"table": "Table 8", "stratum": row.get("stratum"), "metric": metric,
                   "null_hypothesis": f"H0: the mean paired NORM minus RAW {metric} difference equals zero (inferred from the manuscript's stated alternative).",
                   "alternative_hypothesis": f"H1: the mean paired NORM minus RAW {metric} difference is not zero.",
                   "alpha": row.get("alpha"), "p_value": row.get("p_value"), "decision": decision,
                   "effect_direction": row.get("effect_direction"), "test_status": row.get("t_test_status"),
                   "interpretation": interp})
    # Table 9 is NORM row-level macro descriptive P/R/F0.5, by the three noise groups.
    t9 = []
    for metric in ANOVA_METRICS:
        row = {"table": "Table 9", "condition": "Candidate D normalized → GECToR", "metric": metric}
        for noise in NOISES:
            vals = [number(r.get("norm_" + metric)) for r in rows if r.get("primary_noise_type") == noise]
            vals = [x for x in vals if x is not None]
            row[noise.lower() + "_n"] = len(vals)
            row[noise.lower() + "_mean"] = statistics.fmean(vals) if vals else None
            row[noise.lower() + "_sd"] = statistics.stdev(vals) if len(vals) > 1 else None
            row[noise.lower() + "_status"] = "COMPUTED" if vals else "UNDEFINED_NO_VALID_ROWS"
        t9.append(row)
    anovas = stats_doc["one_way_anova_by_noise_type"]
    t10 = [{"table": "Table 10", **{k: row.get(k) for k in ("stratum", "condition", "metric", "slang_n", "abbreviation_n", "spelling_variation_n", "f_statistic", "degrees_of_freedom_between", "degrees_of_freedom_within", "p_value", "p_display", "alpha", "decision", "classic_status")}}
           for row in anovas if row.get("condition") == "NORM"]
    return {f"table_{i:02d}": x for i, x in enumerate((t1,t2,t3,t4,t5,t6,t7,t8,t9,t10), 1)}


def run(gate_path: Path, scored_dir: Path, output_dir: Path) -> dict[str, Any]:
    gate = check_gate(gate_path, scored_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output directory: {output_dir}")
    row_path, aggregate_path = scored_dir / "paired_row_metrics.parquet", scored_dir / "aggregate_metrics.csv"
    rows = pq.read_table(row_path).to_pylist()
    if not rows:
        raise ValueError("paired row metrics are empty")
    required_columns = {"sample_id", "source_dataset_label", "primary_noise_type"} | {
        f"{prefix}_{metric}" for prefix in ("norm", "raw") for metric in METRICS
    }
    missing_columns = required_columns - set(rows[0])
    if missing_columns:
        raise ValueError(f"paired row metrics are missing columns: {sorted(missing_columns)}")
    ids = [r.get("sample_id") for r in rows]
    if any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("paired row metrics must have unique nonempty sample IDs")
    expected_noise = set(NOISES)
    if {r.get("primary_noise_type") for r in rows} != expected_noise:
        raise ValueError("paired row metrics noise categories do not match the three registered groups")
    strata_rows = {
        "PRELIMINARY_SYNTHETIC_TUNING": [r for r in rows if r.get("source_dataset_label") == "PRELIMINARY_SYNTHETIC_TUNING"],
        "FILLY_MANUAL_GEC_POSITIVE_EXTENSION": [r for r in rows if r.get("source_dataset_label") == "FILLY_MANUAL_GEC_POSITIVE_EXTENSION"],
        "POOLED_COMBINED": rows,
    }
    expected_supports = {"PRELIMINARY_SYNTHETIC_TUNING":8199,"FILLY_MANUAL_GEC_POSITIVE_EXTENSION":900,"POOLED_COMBINED":9099}
    for key, expected in expected_supports.items():
        if len(strata_rows[key]) != expected:
            raise ValueError(f"unexpected stratum support {key}: {len(strata_rows[key])} != {expected}")
    paired_results, paired_diagnostics = [], []
    anova_results, anova_diagnostics = [], []
    for stratum, data in strata_rows.items():
        for metric in METRICS:
            result, diagnostic = paired_statistics(data, metric, stratum)
            paired_results.append(result); paired_diagnostics.append(diagnostic)
        for condition in ("NORM", "RAW"):
            for metric in ANOVA_METRICS:
                result, diagnostic = anova_statistics(data, metric, stratum, condition)
                anova_results.append(result); anova_diagnostics.append(diagnostic)
    stats_doc = {"status":"STATISTICS_COMPUTED", "alpha":ALPHA, "source_gate":str(gate_path),
                 "source_gate_sha256":sha256(gate_path), "scored_row_metrics_sha256":sha256(row_path),
                 "aggregate_metrics_sha256":sha256(aggregate_path), "row_count":len(rows),
                 "strata_support":{k:len(v) for k,v in strata_rows.items()},
                 "zero_denominator_policy":{"precision":"undefined/null when TP+FP=0", "recall":"undefined/null when TP+FN=0",
                   "f0_5":"undefined/null when 1.25TP+0.25FN+FP=0", "err":"undefined/null when E_before=0",
                   "paired_tests":"pairwise complete rows for the named metric only; report n and undefined counts separately; never impute zero"},
                 "paired_sample_t_tests":paired_results, "paired_difference_diagnostics":paired_diagnostics,
                 "one_way_anova_by_noise_type":anova_results, "anova_group_diagnostics":anova_diagnostics,
                 "limitations":["The synthetic stratum reflects a distribution used during Candidate D tuning, not independent confirmation.",
                  "Manual rows have source annotation and tag-coverage caveats documented in the source packet.",
                  "Paired t-tests estimate differences in row-level metric means; they do not test the difference of pooled micro metrics."]}
    aggregates = load_csv(aggregate_path)
    tables = build_tables(aggregates, stats_doc, rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "statistical_analysis.json").write_text(json.dumps(stats_doc, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    for name, contents in tables.items():
        write_csv(output_dir / f"{name}.csv", contents)
    write_csv(output_dir / "paired_sample_statistics.csv", paired_results)
    write_csv(output_dir / "paired_robustness_statistics.csv", paired_diagnostics)
    write_csv(output_dir / "anova_results.csv", anova_results)
    write_csv(output_dir / "anova_robustness_results.csv", anova_diagnostics)
    provenance = {"status":"STATISTICS_AND_TABLES_COMPLETE", "input_row_count":len(rows),
                  "scored_rows_sha256":sha256(row_path), "aggregate_metrics_sha256":sha256(aggregate_path),
                  "prediction_sha256":gate["sha256"]["prediction"],
                  "inference_input_sha256":gate["sha256"]["input"],
                  "checkpoint_sha256":gate["pins"]["checkpoint"], "model_revision":gate["pins"]["revision"],
                  "tables":{f"table_{i:02d}":f"table_{i:02d}.csv" for i in range(1,11)}}
    (output_dir / "statistics_provenance.json").write_text(json.dumps(provenance,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return {"status":"STATISTICS_AND_TABLES_COMPLETE", "rows":len(rows), "output_dir":str(output_dir)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provenance-gate", type=Path, required=True)
    parser.add_argument("--scored-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.provenance_gate, args.scored_dir, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
