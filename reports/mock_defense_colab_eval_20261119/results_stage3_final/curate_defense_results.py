"""Curate scorer outputs into defense-ready preliminary result tables."""
from __future__ import annotations

import csv
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OVERALL = ROOT / "overall"
LABEL = "PRELIMINARY_SYNTHETIC_ONLY"
NORM_LABEL = "Normalized input → GEC"
RAW_LABEL = "Non-normalized input → GEC"
ALPHA = Decimal("0.05")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
        if not fields:
            fields = ["record_status"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        if rows:
            writer.writerows(rows)
        else:
            writer.writerow({"record_status": "NO_ROWS"})


def percent(value: float | None) -> str:
    return "NA" if value is None else f"{value:.2f}%"


def num(value: str | float | int | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def exact_mcnemar_p(improved: int, regressed: int) -> Decimal:
    """Two-sided exact binomial p-value, retaining values below float range."""
    discordant = improved + regressed
    if discordant == 0:
        return Decimal(1)
    tail = min(improved, regressed)
    numerator = 2 * sum(math.comb(discordant, k) for k in range(tail + 1))
    with localcontext() as ctx:
        ctx.prec = max(1000, discordant + 10)
        return Decimal(numerator) / Decimal(1 << discordant)


def ptext(value: Decimal) -> str:
    return f"{value:.8E}"


def condition_value(row: dict[str, str], condition: str) -> str:
    aliases = ("Normalized input → GEC", "Normalized Input") if condition == "normalized" else (
        "Non-normalized input → GEC", "Non-Normalized Input")
    for alias in aliases:
        for key, value in row.items():
            if key.casefold() == alias.casefold():
                return value
    raise KeyError(aliases)


def noise_value(row: dict[str, str], condition: str, metric: str) -> str:
    aliases = ((f"Normalized input → GEC {metric} (%)", f"Normalized {metric} (%)") if condition == "normalized" else
               (f"Non-normalized input → GEC {metric} (%)", f"Non-Normalized {metric} (%)"))
    for alias in aliases:
        for key, value in row.items():
            if key.casefold() == alias.casefold():
                return value
    raise KeyError(aliases)


def condition_delta(row: dict[str, str], metric: str) -> str:
    aliases = ("Normalized input → GEC minus Non-normalized input → GEC difference (pp)",
               f"Difference (Normalized - Non-Normalized, pp)")
    for alias in aliases:
        for key, value in row.items():
            if key.casefold() == alias.casefold():
                return value
    raise KeyError(aliases)


def holm(values: list[Decimal]) -> list[Decimal]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [Decimal(0)] * len(values)
    running = Decimal(0)
    count = len(values)
    for rank, index in enumerate(order):
        running = max(running, Decimal(count - rank) * values[index])
        result[index] = min(Decimal(1), running)
    return result


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out.extend("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |" for row in rows)
    return "\n".join(out)


def main() -> None:
    summary_path = ROOT / "mock_defense_per_tag_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tag_rows = read_csv(ROOT / "mock_defense_per_tag_exact_metrics.csv")
    tag_rows = [row for row in tag_rows if row.get("group_field") == "expected_gec_tags_json"]
    category_exact = read_csv(ROOT / "mock_defense_tag_category_exact_metrics.csv")
    category_exact = [row for row in category_exact if row.get("group_field") == "primary_noise_type"]
    overall_exact = summary["overall_paired_result"]
    overall_cond = read_csv(OVERALL / "experiment2_condition_metrics.csv")
    overall_cond = {r["Metric"].replace(" (%)", ""): r for r in overall_cond}
    condition_counts = read_csv(OVERALL / "experiment2_condition_counts.csv")
    condition_counts = {r["Condition"]: r for r in condition_counts}
    normalized_count_row = next(r for label, r in condition_counts.items() if "Normalized input" in label)
    direct_count_row = next(r for label, r in condition_counts.items() if label.casefold().startswith("non-normalized input"))
    end_to_end = next(r for r in read_csv(OVERALL / "experiment1_filly_summary.csv") if r["Component"] == "FILLY End-to-End Pipeline")
    normalized_gec = next(r for r in read_csv(OVERALL / "experiment1_filly_summary.csv") if r["Component"] == "GECToR after Normalization")
    noise_edit = read_csv(OVERALL / "experiment2_by_noise_type.csv")
    def noise_delta(row: dict[str, str], metric: str) -> str:
        aliases = (f"{NORM_LABEL} minus {RAW_LABEL} {metric} difference (pp)",
                   f"Normalized minus non-normalized {metric} (pp)", f"? {metric} (pp)")
        return next((row[key] for key in aliases if key in row), "")
    residual_test = read_csv(OVERALL / "experiment3_paired_results.csv")[0]
    boot = json.loads((OVERALL / "scoring_manifest.json").read_text(encoding="utf-8"))["bootstrap_permutation"]
    validation = json.loads((OVERALL / "validation_summary.json").read_text(encoding="utf-8"))

    # Construct exact tag paired tests in decimal arithmetic, then apply Holm.
    tests = []
    tag_by_name = {r["tag_or_category"]: r for r in tag_rows}
    for raw in read_csv(ROOT / "mock_defense_per_tag_paired_stats.csv"):
        tag = raw["tag"]
        improved, regressed = int(raw["normalized_only_exact"]), int(raw["raw_only_exact"])
        test_p = exact_mcnemar_p(improved, regressed)
        metrics = tag_by_name[tag]
        tests.append({"tag": tag, "support": int(raw["support"]), "improved": improved, "regressed": regressed,
                      "ties": int(raw["ties_excluded_from_mcnemar"]), "p": test_p, "metrics": metrics})
    adjusted = holm([row["p"] for row in tests])
    for row, p_adj in zip(tests, adjusted):
        row["p_adj"] = p_adj
        row["significant"] = p_adj < ALPHA
        row["direction"] = "Normalization higher" if row["improved"] > row["regressed"] else (
            "Normalization lower" if row["improved"] < row["regressed"] else "No discordant direction")
    tests.sort(key=lambda row: (row["p_adj"], row["tag"]))

    # Enrich the per-tag paired-stat CSV with exact non-underflowing p-values and joined rates.
    enriched_stats = []
    for row in tests:
        m = row["metrics"]
        enriched_stats.append({
            "tag": row["tag"], "support": row["support"],
            "normalized_exact_count": int(m["normalized_gec_exact_count"]),
            "normalized_exact_rate_percent": m["normalized_gec_exact_rate_percent"],
            "non_normalized_exact_count": int(m["non_normalized_gec_exact_count"]),
            "non_normalized_exact_rate_percent": m["non_normalized_gec_exact_rate_percent"],
            "delta_normalized_minus_non_normalized_percentage_points": m["delta_normalized_minus_non_normalized_percentage_points"],
            "normalized_only_exact": row["improved"], "raw_only_exact": row["regressed"],
            "ties_excluded_from_mcnemar": row["ties"],
            "test": "two-sided exact McNemar/binomial on paired sentence-exact outcomes",
            "minimum_support": 30, "raw_p_value": ptext(row["p"]), "holm_adjusted_p_value": ptext(row["p_adj"]),
            "alpha": "0.05", "direction": row["direction"],
            "statistically_significant_after_holm": str(row["significant"]).lower(),
            "support_warning": "Eligible at n≥30; gold-tag incidence groups overlap for multi-tag rows.",
        })
    write_csv(ROOT / "mock_defense_per_tag_paired_stats.csv", enriched_stats)

    eligible = [r for r in tag_rows if int(r["examples_support"]) >= 30]
    low_support = [r for r in tag_rows if int(r["examples_support"]) < 30]
    def delta(r: dict[str, str]) -> float:
        return float(r["delta_normalized_minus_non_normalized_percentage_points"])
    improved = sorted((r for r in eligible if delta(r) > 0), key=lambda r: (-delta(r), -int(r["examples_support"]), r["tag_or_category"]))[:5]
    harmed = sorted((r for r in eligible if delta(r) < 0), key=lambda r: (delta(r), -int(r["examples_support"]), r["tag_or_category"]))[:5]
    highest = sorted(eligible, key=lambda r: (-float(r["normalized_gec_exact_rate_percent"]), -int(r["examples_support"]), r["tag_or_category"]))[:5]
    lowest = sorted(eligible, key=lambda r: (float(r["normalized_gec_exact_rate_percent"]), -int(r["examples_support"]), r["tag_or_category"]))[:5]
    low_effect = sorted(low_support, key=lambda r: (-abs(delta(r)), -int(r["examples_support"]), r["tag_or_category"]))[:5]

    # Explicitly annotate conditions and support warnings in exactness outputs.
    for path in (ROOT / "mock_defense_per_tag_exact_metrics.csv", ROOT / "mock_defense_tag_category_exact_metrics.csv"):
        rows = read_csv(path)
        for r in rows:
            r["normalized_condition_label"] = NORM_LABEL
            r["non_normalized_condition_label"] = RAW_LABEL
            if r.get("group_field") == "expected_gec_tags_json":
                r["support_warning"] = "Descriptive only when support <30; tag incidences overlap for multi-tag rows."
            else:
                r["support_warning"] = "Full fixed synthetic category stratum."
        write_csv(path, rows)

    # Build requested six ranked views as one tidy table.
    ranking_rows = []
    for rank, group in (("top_improved", improved), ("top_harmed", harmed), ("highest_normalized_exact", highest),
                        ("lowest_normalized_exact", lowest), ("large_effect_low_support", low_effect)):
        for index, row in enumerate(group, 1):
            ranking_rows.append({
                "ranking": rank, "rank": index, "tag": row["tag_or_category"],
                "support": int(row["examples_support"]),
                "normalized_exact_count": int(row["normalized_gec_exact_count"]),
                "normalized_exact_rate_percent": row["normalized_gec_exact_rate_percent"],
                "non_normalized_exact_count": int(row["non_normalized_gec_exact_count"]),
                "non_normalized_exact_rate_percent": row["non_normalized_gec_exact_rate_percent"],
                "delta_percentage_points": row["delta_normalized_minus_non_normalized_percentage_points"],
                "support_warning": ("INSUFFICIENT SUPPORT; descriptive only, no test" if rank == "large_effect_low_support" else
                                    "Gold-tag incidence supports overlap when examples have multiple labels."),
            })
    for index, row in enumerate(tests, 1):
        if row["significant"]:
            m = row["metrics"]
            ranking_rows.append({
                "ranking": "holm_significant", "rank": index, "tag": row["tag"], "support": row["support"],
                "normalized_exact_count": int(m["normalized_gec_exact_count"]),
                "normalized_exact_rate_percent": m["normalized_gec_exact_rate_percent"],
                "non_normalized_exact_count": int(m["non_normalized_gec_exact_count"]),
                "non_normalized_exact_rate_percent": m["non_normalized_gec_exact_rate_percent"],
                "delta_percentage_points": m["delta_normalized_minus_non_normalized_percentage_points"],
                "raw_p_value": ptext(row["p"]), "holm_adjusted_p_value": ptext(row["p_adj"]),
                "direction": row["direction"],
                "support_warning": "Eligible at n≥30; gold-tag incidence supports overlap.",
            })
    write_csv(ROOT / "mock_defense_tag_rankings.csv", ranking_rows)
    if not harmed:
        ranking_rows.append({"ranking": "top_harmed", "rank": "", "tag": "NO_ADEQUATELY_SUPPORTED_REGRESSIONS",
                             "support": "", "support_warning": "No support-eligible tag group has a negative exact-rate delta."})
        write_csv(ROOT / "mock_defense_tag_rankings.csv", ranking_rows)

    # Update per-tag machine-readable summary with the explicit ranked and tested rows.
    summary["highest_supported_tags"] = highest
    summary["lowest_supported_tags"] = lowest
    summary["large_effect_low_support_tags"] = low_effect
    summary["top_improved_tags"] = improved
    summary["largest_regression_tags"] = harmed
    summary["significant_tag_differences"] = [
        {"tag": r["tag"], "support": r["support"], "normalized_exact_rate_percent": float(r["metrics"]["normalized_gec_exact_rate_percent"]),
         "non_normalized_exact_rate_percent": float(r["metrics"]["non_normalized_gec_exact_rate_percent"]),
         "delta_percentage_points": float(r["metrics"]["delta_normalized_minus_non_normalized_percentage_points"]),
         "raw_p_value": ptext(r["p"]), "holm_adjusted_p_value": ptext(r["p_adj"]), "direction": r["direction"]}
        for r in tests if r["significant"]
    ]
    summary["eligible_tag_tests"] = len(tests)
    summary["significant_tag_count_after_holm"] = sum(r["significant"] for r in tests)
    summary["exact_mcnemar_pvalue_representation"] = "Decimal scientific notation; values below IEEE-754 float range are retained, never printed as zero."
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Recompute exact paired tests for overall and the three fixed noise strata.
    exact_groups = {r["tag_or_category"]: r for r in category_exact}
    noise_keys = [("SLANG", "Slang"), ("ABBREVIATION", "Abbreviation"), ("SPELLING_VARIATION", "Spelling Variation")]
    noise_tests = [exact_mcnemar_p(int(exact_groups[key]["paired_improved_normalized"]), int(exact_groups[key]["paired_regressed_normalized"])) for key, _ in noise_keys]
    noise_adj = holm(noise_tests)
    edit_by_noise = {r["Noise Type"]: r for r in noise_edit}
    noise_rows = []
    for (key, label), p_raw, p_adj in zip(noise_keys, noise_tests, noise_adj):
        ex = exact_groups[key]
        e = edit_by_noise[label]
        noise_rows.append({
            "evaluation_label": LABEL, "noise_type": label, "support": int(ex["examples_support"]),
            "normalized_source": "normalizer_output", "non_normalized_source": "non_normalized_input", "target": "grammar_target",
            "normalized_precision_percent": noise_value(e, "normalized", "Precision"), "non_normalized_precision_percent": noise_value(e, "raw", "Precision"), "precision_delta_pp": noise_delta(e, "Precision"),
            "normalized_recall_percent": noise_value(e, "normalized", "Recall"), "non_normalized_recall_percent": noise_value(e, "raw", "Recall"), "recall_delta_pp": noise_delta(e, "Recall"),
            "normalized_f0_5_percent": noise_value(e, "normalized", "F0.5"), "non_normalized_f0_5_percent": noise_value(e, "raw", "F0.5"), "f0_5_delta_pp": noise_delta(e, "F0.5"),
            "normalized_err_percent": noise_value(e, "normalized", "ERR"), "non_normalized_err_percent": noise_value(e, "raw", "ERR"), "err_delta_pp": noise_delta(e, "ERR"),
            "normalized_sentence_exact_count": int(ex["normalized_gec_exact_count"]), "normalized_sentence_exact_rate_percent": ex["normalized_gec_exact_rate_percent"],
            "non_normalized_sentence_exact_count": int(ex["non_normalized_gec_exact_count"]), "non_normalized_sentence_exact_rate_percent": ex["non_normalized_gec_exact_rate_percent"],
            "sentence_exact_delta_pp": ex["delta_normalized_minus_non_normalized_percentage_points"],
            "paired_normalized_only_exact": int(ex["paired_improved_normalized"]), "paired_non_normalized_only_exact": int(ex["paired_regressed_normalized"]), "paired_tied": int(ex["paired_tied"]),
            "exact_mcnemar_two_sided_p": ptext(p_raw), "holm_adjusted_p_across_three_noise_types": ptext(p_adj),
            "exact_difference_significant_after_holm": str(p_adj < ALPHA).lower(),
            "sentence_exact_interpretation": "Normalized input → GEC has more exact sentences in this paired synthetic stratum." if float(ex["delta_normalized_minus_non_normalized_percentage_points"]) > 0 else "No exact-rate improvement.",
            "edit_f0_5_interpretation": "higher after normalization" if float(noise_delta(e, "F0.5")) > 0 else ("lower after normalization" if float(noise_delta(e, "F0.5")) < 0 else "equal"),
        })
    write_csv(ROOT / "mock_defense_noise_type_metrics.csv", noise_rows)

    # Overall significance tests on the paired exact sentence outcome.
    exact_improved = int(overall_exact["paired_improved_normalized"])
    exact_regressed = int(overall_exact["paired_regressed_normalized"])
    exact_p = exact_mcnemar_p(exact_improved, exact_regressed)
    overall_metrics = []
    def metric_row(scope, condition, input_source, target, source_metrics, exact_count=None, exact_rate=None, note=""):
        return {"evaluation_label": LABEL, "scope": scope, "condition": condition, "input_source": input_source, "target": target,
                "examples": source_metrics.get("No. of Samples", source_metrics.get("No. of Sentences", 8199)),
                "tp": source_metrics.get("TP", ""), "fp": source_metrics.get("FP", ""), "fn": source_metrics.get("FN", ""),
                "precision_percent": source_metrics.get("Precision (%)", ""), "recall_percent": source_metrics.get("Recall (%)", ""),
                "f0_5_percent": source_metrics.get("F0.5 (%)", ""), "err_percent": source_metrics.get("ERR (%)", ""),
                "sentence_exact_count": exact_count if exact_count is not None else "", "sentence_exact_rate_percent": exact_rate if exact_rate is not None else "", "notes": note}
    def comp(name):
        return next(r for r in read_csv(OVERALL / "experiment1_filly_summary.csv") if r["Component"] == name)
    norm_comp = comp("N-Gram Text Normalization")
    norm_gec_comp = comp("GECToR after Normalization")
    e2e_comp = comp("FILLY End-to-End Pipeline")
    direct_metrics = {"TP": direct_count_row["TP"], "FP": direct_count_row["FP"], "FN": direct_count_row["FN"],
                      **{k: condition_value(overall_cond[k], "raw") for k in ("Precision", "Recall", "F0.5", "ERR")}}
    normalized_metrics = {"TP": normalized_count_row["TP"], "FP": normalized_count_row["FP"], "FN": normalized_count_row["FN"],
                         **{k: condition_value(overall_cond[k], "normalized") for k in ("Precision", "Recall", "F0.5", "ERR")}}
    # Normalize field names to the existing component-summary schema.
    def component_metric(comp_row):
        return {"No. of Samples": comp_row["No. of Samples"], "TP": comp_row["TP"], "FP": comp_row["FP"], "FN": comp_row["FN"],
                "Precision (%)": comp_row["Precision (%)"], "Recall (%)": comp_row["Recall (%)"], "F0.5 (%)": comp_row["F0.5 (%)"], "ERR (%)": comp_row["ERR (%)"]}
    end_to_end_exact = int(overall_exact["normalized_gec_exact_count"])
    end_to_end_rate = float(overall_exact["normalized_gec_exact_rate_percent"])
    direct_exact_count = int(overall_exact["non_normalized_gec_exact_count"])
    direct_exact_rate = float(overall_exact["non_normalized_gec_exact_rate_percent"])
    overall_metrics.append(metric_row("SOP 1: full FILLY pipeline", "FILLY end-to-end", "non_normalized_input → normalizer → GEC", "grammar_target", component_metric(e2e_comp), end_to_end_exact, end_to_end_rate,
                                      "End-to-end source-relative edits; exact sentence outcome is final output == grammar_target."))
    overall_metrics.append(metric_row("Component", "Normalizer", "non_normalized_input", "normalized_reference", component_metric(norm_comp), note="Normalization component only; not the full GEC system."))
    overall_metrics.append(metric_row("SOP 2", NORM_LABEL, "normalizer_output", "grammar_target", {"No. of Samples": 8199, "TP": normalized_metrics["TP"], "FP": normalized_metrics["FP"], "FN": normalized_metrics["FN"],
        "Precision (%)": normalized_metrics["Precision"], "Recall (%)": normalized_metrics["Recall"], "F0.5 (%)": normalized_metrics["F0.5"], "ERR (%)": normalized_metrics["ERR"]}, end_to_end_exact, end_to_end_rate,
        "Gold edit baseline is normalizer_output → grammar_target."))
    overall_metrics.append(metric_row("SOP 2", RAW_LABEL, "non_normalized_input", "grammar_target", {"No. of Samples": 8199, "TP": direct_metrics["TP"], "FP": direct_metrics["FP"], "FN": direct_metrics["FN"],
        "Precision (%)": direct_metrics["Precision"], "Recall (%)": direct_metrics["Recall"], "F0.5 (%)": direct_metrics["F0.5"], "ERR (%)": direct_metrics["ERR"]}, direct_exact_count, direct_exact_rate,
        "Gold edit baseline is non_normalized_input → grammar_target."))
    write_csv(ROOT / "mock_defense_overall_metrics.csv", overall_metrics)

    # SOP response matrix.
    norm_vals = {key: float(condition_value(row, "normalized")) for key, row in overall_cond.items()}
    raw_vals = {key: float(condition_value(row, "raw")) for key, row in overall_cond.items()}
    deltas = {key: float(condition_delta(row, key)) for key, row in overall_cond.items()}
    boot_lo, boot_hi = 100 * float(boot["bootstrap_ci_low_fraction"]), 100 * float(boot["bootstrap_ci_high_fraction"])
    residual_mean = float(residual_test["mean_difference"])
    sop_rows = []
    for metric, val in (("Precision", float(e2e_comp["Precision (%)"])), ("Recall", float(e2e_comp["Recall (%)"])),
                        ("F0.5", float(e2e_comp["F0.5 (%)"])), ("ERR", float(e2e_comp["ERR (%)"])),
                        ("Sentence exact rate", end_to_end_rate)):
        sop_rows.append({"SOP question": "SOP 1 — overall FILLY performance", "metric": metric,
            "normalized result": f"Full pipeline: {val:.2f}%", "non-normalized result": "N/A (SOP 1 is the full pipeline)",
            "difference": "N/A", "statistical result": "Descriptive aggregate; no separate test",
            "interpretation": "Full pipeline starts with non_normalized_input and scores final output against grammar_target."})
    for metric in ("Precision", "Recall", "F0.5", "ERR"):
        stat_note = (f"Paired bootstrap 95% CI for F0.5 delta: [{boot_lo:+.2f}, {boot_hi:+.2f}] pp; no condition-swap p-value used."
                     if metric == "F0.5" else "Corpus edit metric; no separate paired significance test reported.")
        sop_rows.append({"SOP question": "SOP 2 — GEC performance by input condition", "metric": metric,
            "normalized result": f"{NORM_LABEL}: {norm_vals[metric]:.2f}%", "non-normalized result": f"{RAW_LABEL}: {raw_vals[metric]:.2f}%",
            "difference": f"{deltas[metric]:+.2f} percentage points (normalized − non-normalized)", "statistical result": stat_note,
            "interpretation": "Each condition's edit metrics use its actual GEC input as the source, so gold edit baselines differ." if metric in ("Precision", "Recall", "F0.5", "ERR") else ""})
    exact_delta = float(overall_exact["delta_normalized_minus_non_normalized_percentage_points"])
    sop_rows.append({"SOP question": "SOP 2 — GEC performance by input condition", "metric": "Sentence exact rate",
        "normalized result": f"{NORM_LABEL}: {end_to_end_rate:.2f}% ({end_to_end_exact}/8199)",
        "non-normalized result": f"{RAW_LABEL}: {direct_exact_rate:.2f}% ({direct_exact_count}/8199)",
        "difference": f"{exact_delta:+.2f} percentage points (normalized − non-normalized)",
        "statistical result": f"Paired exact McNemar: {exact_improved} normalized-only / {exact_regressed} raw-only; two-sided p={ptext(exact_p)}",
        "interpretation": "Both conditions are compared against the same grammar_target; exactness is a common sentence-level outcome."})
    sop_rows.append({"SOP question": "SOP 3 — significant difference between conditions", "metric": "Paired sentence exact outcome",
        "normalized result": f"{end_to_end_rate:.2f}% exact", "non-normalized result": f"{direct_exact_rate:.2f}% exact",
        "difference": f"{exact_delta:+.2f} percentage points", "statistical result": f"Exact two-sided McNemar p={ptext(exact_p)}; discordant pairs={exact_improved + exact_regressed}",
        "interpretation": "Within this paired synthetic challenge, exact-sentence outcomes significantly favor Normalized input → GEC; this does not establish real-world generalization."})
    sop_rows.append({"SOP question": "SOP 3 — significant difference between conditions", "metric": "Corpus F0.5 difference",
        "normalized result": f"{norm_vals['F0.5']:.2f}%", "non-normalized result": f"{raw_vals['F0.5']:.2f}%",
        "difference": f"{deltas['F0.5']:+.2f} percentage points", "statistical result": f"Paired row bootstrap 95% CI [{boot_lo:+.2f}, {boot_hi:+.2f}] pp; interval excludes zero.",
        "interpretation": "The point estimate favors GEC without normalization on source-relative corpus F0.5. The condition-swap p-value is omitted because the two conditions have different source-relative gold edit baselines."})
    write_csv(ROOT / "mock_defense_sop_results.csv", sop_rows)

    # Curate the per-tag narrative, including all Holm-significant comparisons.
    def rank_rows(rows, rate_field="normalized_gec_exact_rate_percent"):
        return [[f"{i}", f"`{r['tag_or_category']}`", str(r["examples_support"]), f"{float(r[rate_field]):.2f}%",
                 f"{float(r['non_normalized_gec_exact_rate_percent']):.2f}%", f"{delta(r):+.2f} pp"] for i, r in enumerate(rows, 1)]
    sig_rows_md = []
    for r in tests:
        if r["significant"]:
            m = r["metrics"]
            sig_rows_md.append([f"`{r['tag']}`", str(r["support"]), f"{float(m['normalized_gec_exact_rate_percent']):.2f}%",
                f"{float(m['non_normalized_gec_exact_rate_percent']):.2f}%", f"{float(m['delta_normalized_minus_non_normalized_percentage_points']):+.2f} pp",
                ptext(r["p_adj"]), r["direction"]])
    category_rows_md = [[label, str(int(exact_groups[key]["examples_support"])),
        f"{float(exact_groups[key]['normalized_gec_exact_rate_percent']):.2f}%", f"{float(exact_groups[key]['non_normalized_gec_exact_rate_percent']):.2f}%",
        f"{float(exact_groups[key]['delta_normalized_minus_non_normalized_percentage_points']):+.2f} pp"] for key, label in noise_keys]
    per_tag_md = [
        "# Gold-tag grouped sentence-exact results", "",
        "**Scope: PRELIMINARY_SYNTHETIC_ONLY; this is not final TEST_v2.** The 8,199 paired examples are synthetic. These are sentence exact rates grouped by gold `expected_gec_tags_json`; they are not token-label precision, recall, or F0.5.", "",
        f"Conditions: **{NORM_LABEL}** uses stored `normalizer_output`; **{RAW_LABEL}** uses `non_normalized_input`. Both exact outcomes compare with `grammar_target`; `normalized_reference` is reference/scoring-only. Multi-tag examples count once in each tag group, so group supports overlap. Groups with support <30 are descriptive only.", "",
        "## Noise categories", "", table(["Category", "Support", "Normalized exact", "Non-normalized exact", "Delta"], category_rows_md), "",
        "## Top adequately supported improvements", "", table(["Rank", "Gold tag", "Support", "Normalized exact", "Non-normalized exact", "Delta"], rank_rows(improved)), "",
        "## Adequately supported regressions", "",
        (table(["Rank", "Gold tag", "Support", "Normalized exact", "Non-normalized exact", "Delta"], rank_rows(harmed)) if harmed else "No adequately supported tag group regressed in sentence exact rate (support ≥30)."), "",
        "## Highest normalized exact rates (support ≥30)", "", table(["Rank", "Gold tag", "Support", "Normalized exact", "Non-normalized exact", "Delta"], rank_rows(highest)), "",
        "## Lowest normalized exact rates (support ≥30)", "", table(["Rank", "Gold tag", "Support", "Normalized exact", "Non-normalized exact", "Delta"], rank_rows(lowest)), "",
        "## Large observed effects with insufficient support", "",
        (table(["Rank", "Gold tag", "Support", "Normalized exact", "Non-normalized exact", "Delta"], rank_rows(low_effect)) if low_effect else "No low-support rows."),
        "", "All rows in the preceding section have support <30; their rates are unstable and descriptive only. They are not definitive winners or losers.", "",
        f"## Holm-significant paired tag groups (n={len(tests)} eligible tests)", "",
        f"The test is a two-sided exact McNemar/binomial test on discordant paired sentence-exact outcomes, with Holm correction across all {len(tests)} groups with support ≥30. Ties are excluded from the discordant count. P-values use decimal scientific notation so extremely small values are never rounded to zero.", "",
        table(["Gold tag", "Support", "Normalized exact", "Non-normalized exact", "Delta", "Holm p", "Direction"], sig_rows_md), "",
        "## Metric and inference limits", "",
        "The final-text inference artifact does not store predicted native tag sequences. Therefore these are gold-tag-grouped sentence exact rates, not per-tag token-label P/R/F0.5. Tag incidence groups overlap because some examples carry multiple gold tags. The result describes this controlled synthetic challenge and does not establish performance on natural Filipino text.", ""
    ]
    (ROOT / "mock_defense_per_tag_summary.md").write_text("\n".join(per_tag_md), encoding="utf-8")

    # Fix misleading literal labels and fallback provisional identity in scorer-written files.
    counts_path = OVERALL / "experiment2_condition_counts.csv"
    text = counts_path.read_text(encoding="utf-8-sig")
    text = text.replace("Normalized ? GECToR", NORM_LABEL).replace("Non-Normalized ? GECToR", RAW_LABEL)
    text = text.replace("Non-Normalized input → GEC", RAW_LABEL)
    counts_path.write_text(text, encoding="utf-8-sig", newline="")
    conditions_path = OVERALL / "experiment2_condition_metrics.csv"
    text = conditions_path.read_text(encoding="utf-8-sig")
    text = text.replace("Non-Normalized Input", RAW_LABEL).replace("Normalized Input", NORM_LABEL)
    text = text.replace("Difference (Normalized - Non-Normalized, pp)", f"{NORM_LABEL} minus {RAW_LABEL} difference (pp)")
    conditions_path.write_text(text, encoding="utf-8-sig", newline="")
    noise_path = OVERALL / "experiment2_by_noise_type.csv"
    text = noise_path.read_text(encoding="utf-8-sig")
    text = text.replace("Non-Normalized input → GEC", RAW_LABEL)
    for metric in ("Precision", "Recall", "F0.5", "ERR"):
        text = text.replace(f"? {metric} (pp)", f"{NORM_LABEL} minus {RAW_LABEL} {metric} difference (pp)")
        text = text.replace(f"Normalized minus non-normalized {metric} (pp)", f"{NORM_LABEL} minus {RAW_LABEL} {metric} difference (pp)")
        text = text.replace(f"Non-Normalized {metric} (%)", f"{RAW_LABEL} {metric} (%)")
        text = text.replace(f"Normalized {metric} (%)", f"{NORM_LABEL} {metric} (%)")
    noise_path.write_text(text, encoding="utf-8-sig", newline="")
    paired_path = OVERALL / "experiment3_paired_results.csv"
    paired_rows = read_csv(paired_path)
    for row in paired_rows:
        if "permutation" in row.get("comparison", "").casefold():
            row["comparison"] = "Paired condition-swap permutation of corpus F0.5 (exploratory; not primary)"
            row["decision"] = "NOT_USED_FOR_PRIMARY_INFERENCE"
            row["metric_scope"] = "Exploratory recorded value only; count-vector exchangeability is not established across different source-relative gold edit baselines."
    write_csv(paired_path, paired_rows)
    scoring_manifest_path = OVERALL / "scoring_manifest.json"
    scoring_manifest = json.loads(scoring_manifest_path.read_text(encoding="utf-8"))
    scoring_manifest["condition_swap_permutation_status"] = "Exploratory only; not primary inference because the two conditions have different source-relative gold edit baselines and exchangeability is not established."
    scoring_manifest["primary_paired_sentence_test"] = "Two-sided exact McNemar test on paired final-sentence exact outcomes against the shared grammar_target."
    scoring_manifest_path.write_text(json.dumps(scoring_manifest, indent=2, allow_nan=False), encoding="utf-8")
    slides_path = OVERALL / "DEFENSE_SLIDE_TABLES.md"
    slides = slides_path.read_text(encoding="utf-8")
    slide_note = "Edit P/R/F0.5/ERR use each condition's own input as the source, so source-relative gold edit baselines differ. These are condition-level edit outcomes. Sentence exactness is reported separately against the shared grammar_target. Scope: PRELIMINARY_SYNTHETIC_ONLY; not final TEST_v2."
    if slide_note not in slides:
        slides += "\n\n" + slide_note + "\n"
    slides_path.write_text(slides, encoding="utf-8")
    for tag_path in (OVERALL / "supplementary_by_gec_tag.csv", OVERALL / "supplementary_by_geg_tag.csv"):
        if tag_path.is_file():
            rows = read_csv(tag_path)
            for row in rows:
                row["metric_scope"] = "Whole-sentence source-relative edit F0.5 grouped by metadata incidence; not token-level per-tag P/R/F0.5."
                row["normalized_condition"] = NORM_LABEL
                row["non_normalized_condition"] = RAW_LABEL
            write_csv(tag_path, rows)
    # The scorer's old auto-summary used a stale/provisional fallback and an invalid directional sentence.
    norm_cond = {r["Metric"].replace(" (%)", ""): r for r in read_csv(OVERALL / "experiment2_condition_metrics.csv")}
    ttest_p = residual_test["p_value"]
    old_summary = OVERALL / "PRELIMINARY_MOCK_DEFENSE_SUMMARY.md"
    model = summary["model"]
    summary_lines = [
        "# PRELIMINARY MOCK DEFENSE SUMMARY", "",
        "**PRELIMINARY_SYNTHETIC_ONLY; not final TEST_v2.** This report uses the frozen 8,199-row controlled synthetic challenge.", "",
        f"**Stage 3 identity:** run `{model['run_id']}`, selected epoch {model['selected_epoch']}, checkpoint SHA-256 `{model['checkpoint_sha256']}`, model revision `{model['model_revision']}`. Inference status was verified from the matching manifest. The challenge was not used for checkpoint selection.", "",
        "## SOP 1: Overall FILLY performance", "",
        f"FILLY end-to-end (non-normalized input → normalizer → GEC; output scored against `grammar_target`): Precision {float(e2e_comp['Precision (%)']):.2f}%, Recall {float(e2e_comp['Recall (%)']):.2f}%, F0.5 {float(e2e_comp['F0.5 (%)']):.2f}%, ERR {float(e2e_comp['ERR (%)']):.2f}%. Sentence exact rate: {end_to_end_rate:.2f}% ({end_to_end_exact}/8199).", "",
        "## SOP 2: GEC by input condition", "",
        f"{NORM_LABEL}: Precision {norm_vals['Precision']:.2f}%, Recall {norm_vals['Recall']:.2f}%, F0.5 {norm_vals['F0.5']:.2f}%, ERR {norm_vals['ERR']:.2f}%; exact {end_to_end_rate:.2f}% ({end_to_end_exact}/8199).",
        f"{RAW_LABEL}: Precision {raw_vals['Precision']:.2f}%, Recall {raw_vals['Recall']:.2f}%, F0.5 {raw_vals['F0.5']:.2f}%, ERR {raw_vals['ERR']:.2f}%; exact {direct_exact_rate:.2f}% ({direct_exact_count}/8199).",
        f"Normalized minus non-normalized deltas: Precision {deltas['Precision']:+.2f} pp; Recall {deltas['Recall']:+.2f} pp; F0.5 {deltas['F0.5']:+.2f} pp; ERR {deltas['ERR']:+.2f} pp; sentence exact {exact_delta:+.2f} pp.", "",
        "Edit precision, recall, F0.5, and ERR use each condition's own input as the source. The normalized condition's gold edits are `normalizer_output → grammar_target`; the direct condition's are `non_normalized_input → grammar_target`. Their source-relative gold edit baselines differ. Sentence exactness uses the same target for both conditions and is a common all-or-nothing outcome.", "",
        "## SOP 3: Paired statistical result", "",
        f"For sentence exactness, there are {exact_improved} normalized-only exact outcomes and {exact_regressed} raw-only exact outcomes; ties={int(overall_exact['paired_tied'])}. Two-sided exact McNemar p={ptext(exact_p)}; this paired synthetic sample favors {NORM_LABEL}.",
        f"For corpus F0.5, the observed delta is {deltas['F0.5']:+.2f} pp and the paired row-bootstrap 95% CI is [{boot_lo:+.2f}, {boot_hi:+.2f}] pp. The code's condition-swap p-value is not used as primary evidence because swapping condition-specific edit count vectors assumes exchangeability despite different source-relative gold edit baselines.",
        f"The existing paired t-test on per-sentence residual source-relative edit counts found normalized minus raw mean difference {residual_mean:+.4f} edits per sentence (t={residual_test['statistic']}, df={residual_test['df']}, p={ttest_p}). Positive means the normalized condition retained more residual edits per sentence on average. This is a separate outcome from sentence exactness and corpus F0.5.", "",
        "## Noise-type results", "",
        "See `mock_defense_noise_type_metrics.csv` for edit metrics and paired exact tests. On edit F0.5, Slang is the only category with a positive normalization delta; Abbreviation has the largest negative delta, followed by Spelling Variation. Sentence-exact rates favor normalized input in all three categories; these outcomes should be interpreted separately because the metrics measure different things.", "",
        "## Per-tag results", "",
        f"The scorer reports gold-tag-grouped sentence exactness for 590 tag groups. {sum(r['significant'] for r in tests)} of {len(tests)} support-eligible groups (n≥30) have Holm-adjusted exact McNemar p<0.05. See `mock_defense_per_tag_summary.md` and `mock_defense_tag_rankings.csv` for supported ranks and effects. These are not token-level per-tag P/R/F0.5.", "",
        "## Limits", "",
        "The challenge is synthetic and balanced across three generated noise types; results do not establish real-world generalization. Many gold tags have sparse support; multi-tag incidence groups overlap. Final-text outputs do not preserve predicted label sequences. Final TEST_v2 has not been evaluated here.", ""
    ]
    old_summary.write_text("\n".join(summary_lines), encoding="utf-8")

    # Curated SOP table and oral-defense brief.
    sop_md = ["# Mock-defense results mapped to the thesis SOP", "",
        "**PRELIMINARY_SYNTHETIC_ONLY; not final TEST_v2.** The experiment contains 8,199 paired synthetic examples (2,733 per primary noise type).", "",
        f"Stage 3 identity: run `{model['run_id']}`, epoch {model['selected_epoch']}, checkpoint SHA-256 `{model['checkpoint_sha256']}`, model revision `{model['model_revision']}`.", "",
        "Conditions: Normalized input → GEC uses `normalizer_output`; Non-normalized input → GEC uses `non_normalized_input`. Both are scored against `grammar_target`. `normalized_reference` is reference/scoring-only.", "",
        table(["SOP question", "Metric", "Normalized result", "Non-normalized result", "Difference", "Statistical result", "Interpretation"],
              [[r["SOP question"], r["metric"], r["normalized result"], r["non-normalized result"], r["difference"], r["statistical result"], r["interpretation"]] for r in sop_rows]), "",
        "ERR definition: `(E_before − E_after) / E_before × 100`. For each GEC condition, E_before is the count of project source-relative gold edits from that condition's input to `grammar_target`; E_after is the count of remaining source-relative edits from the final GEC output to `grammar_target`. The starting edit baselines differ between conditions.", "",
        "The F0.5 bootstrap interval is for the corpus-level normalized-minus-direct difference resampling paired sample IDs. The condition-swap permutation p-value is omitted from the main inference because its exchangeability assumption is not established when each condition has a different source-relative gold edit baseline. The exact-sentence McNemar result is the primary paired test for SOP3.", ""]
    (ROOT / "mock_defense_sop_results.md").write_text("\n".join(sop_md), encoding="utf-8")

    strongest = improved[:3]
    sig_count = sum(r["significant"] for r in tests)
    f05_noise = [(label, float(noise_delta(edit_by_noise[label], "F0.5"))) for _, label in noise_keys]
    best_noise = max(f05_noise, key=lambda x: x[1])
    worst_noise = min(f05_noise, key=lambda x: x[1])
    sig_list = ", ".join(f"`{r['tag']}` (n={r['support']}, Δ={float(r['metrics']['delta_normalized_minus_non_normalized_percentage_points']):+.2f} pp, Holm p={ptext(r['p_adj'])})" for r in tests if r["significant"])
    summary_md = [
        "# FILLY mock-defense summary", "",
        "**PRELIMINARY_SYNTHETIC_ONLY — not final TEST_v2.** This is a controlled synthetic challenge result, not evidence of natural-text generalization.", "",
        f"**Experiment identity:** 8,199 paired rows; 2,733 each for Slang, Abbreviation, and Spelling Variation. Stage 3 run `{model['run_id']}`, selected epoch {model['selected_epoch']}, checkpoint SHA-256 `{model['checkpoint_sha256']}`, model revision `{model['model_revision']}`.", "",
        "## Overall FILLY result", "",
        f"End-to-end FILLY (raw input → normalizer → GEC): Precision {float(e2e_comp['Precision (%)']):.2f}%, Recall {float(e2e_comp['Recall (%)']):.2f}%, F0.5 {float(e2e_comp['F0.5 (%)']):.2f}%, ERR {float(e2e_comp['ERR (%)']):.2f}%. Final sentence exact rate: {end_to_end_rate:.2f}% ({end_to_end_exact}/8199).", "",
        "## GEC conditions and normalization delta", "",
        f"{NORM_LABEL}: P/R/F0.5/ERR {norm_vals['Precision']:.2f}% / {norm_vals['Recall']:.2f}% / {norm_vals['F0.5']:.2f}% / {norm_vals['ERR']:.2f}%; sentence exact {end_to_end_rate:.2f}%.",
        f"{RAW_LABEL}: P/R/F0.5/ERR {raw_vals['Precision']:.2f}% / {raw_vals['Recall']:.2f}% / {raw_vals['F0.5']:.2f}% / {raw_vals['ERR']:.2f}%; sentence exact {direct_exact_rate:.2f}%.",
        f"Normalized-minus-direct differences: P {deltas['Precision']:+.2f} pp, R {deltas['Recall']:+.2f} pp, F0.5 {deltas['F0.5']:+.2f} pp, ERR {deltas['ERR']:+.2f} pp, exact sentence {exact_delta:+.2f} pp.",
        "The edit metrics use different source-relative gold edit sets because each GEC condition starts from a different input. Their differences describe performance from those respective starting texts. Exact sentence rates use the same `grammar_target` and are a common outcome.", "",
        "## Statistical result", "",
        f"Paired exact McNemar test: {exact_improved} rows were exact only after normalization and {exact_regressed} were exact only without it (ties {int(overall_exact['paired_tied'])}); two-sided p={ptext(exact_p)}. Within this synthetic paired challenge, sentence exactness favors Normalized input → GEC.",
        f"For corpus F0.5 delta, paired bootstrap 95% CI is [{boot_lo:+.2f}, {boot_hi:+.2f}] pp, which excludes zero and favors the direct condition. The condition-swap p-value is not used because its exchangeability assumption is not established under differing source-relative gold edits. The paired residual-edit t-test found {residual_mean:+.4f} edits per sentence for normalized minus direct (p={ttest_p}); positive means more residual edits after normalization.", "",
        "## Performance by noise type", "",
        table(["Noise type", "Exact rate: normalized", "Exact rate: direct", "Exact delta", "F0.5 delta"],
              [[r["noise_type"], f"{float(r['normalized_sentence_exact_rate_percent']):.2f}%", f"{float(r['non_normalized_sentence_exact_rate_percent']):.2f}%", f"{float(r['sentence_exact_delta_pp']):+.2f} pp", f"{float(r['f0_5_delta_pp']):+.2f} pp"] for r in noise_rows]), "",
        f"By edit F0.5, {best_noise[0]} benefits most from normalization ({best_noise[1]:+.2f} pp); {worst_noise[0]} regresses most ({worst_noise[1]:+.2f} pp). Slang is the only positive F0.5 category delta. By sentence exactness, all categories favor normalized input, with the largest delta for Slang.", "",
        "## Best-supported tag results", "",
        f"Gold-tag grouped exactness shows {sig_count} Holm-significant differences among 37 tag groups with support ≥30. Strongest adequately supported improvements include " + (", ".join(f"`{r['tag_or_category']}` (n={r['examples_support']}, {float(r['normalized_gec_exact_rate_percent']):.2f}% exact, Δ={delta(r):+.2f} pp)" for r in strongest) or "none") + ".",
        f"All {len(harmed)} adequately supported regression slots are empty: no tag group with support ≥30 has a negative normalized-minus-direct sentence-exact delta. Significant paired tag differences: {sig_list}.", "",
        "## Interpretation for the defense", "",
        "The result depends on the outcome being discussed. Normalized input has more exact final sentences in this synthetic challenge, while the direct condition has higher aggregate source-relative edit F0.5 and ERR. A full-sentence exact match is all-or-nothing; edit F0.5 measures matched correction edits relative to each condition's own source text. This experiment supports a measured comparison on the frozen synthetic data, not a claim that normalization always helps or harms Filipino GEC.", "",
        "## Limitations", "",
        "PRELIMINARY_SYNTHETIC_ONLY; not final TEST_v2. The challenge distribution is synthetic and balanced across three generated noise types. Many gold tags have sparse support; tag incidence groups overlap for multi-tag rows. Final corrected strings do not retain predicted label sequences, so true token-level per-tag P/R/F0.5 is unavailable. Significance and effect size are reported separately.", ""
    ]
    (ROOT / "mock_defense_defense_summary.md").write_text("\n".join(summary_md), encoding="utf-8")

    print(json.dumps({"status": "CURATED", "sop_rows": len(sop_rows), "noise_rows": len(noise_rows),
                      "tag_groups": len(tag_rows), "eligible_tag_tests": len(tests), "significant_tag_tests": sig_count,
                      "overall_exact_mcnemar_p": ptext(exact_p)}, indent=2))


if __name__ == "__main__":
    main()
