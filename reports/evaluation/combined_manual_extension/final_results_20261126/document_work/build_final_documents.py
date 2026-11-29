"""Build final thesis-aligned Markdown/JSON from immutable scored artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = Path(__file__).resolve().parent
SCORED = ROOT / "score_outputs"
STATS = ROOT / "statistics_work" / "final"
STRATA = ["PRELIMINARY_SYNTHETIC_TUNING", "FILLY_MANUAL_GEC_POSITIVE_EXTENSION", "POOLED_COMBINED"]
STRATUM_N = {STRATA[0]: 8199, STRATA[1]: 900, STRATA[2]: 9099}
METRICS = ["precision", "recall", "f0_5", "err"]
METRIC_NAMES = {"precision": "Precision", "recall": "Recall", "f0_5": "F₀.₅", "err": "ERR"}
NOISES = ["SLANG", "ABBREVIATION", "SPELLING_VARIATION"]
NOISE_NAMES = {"SLANG": "Slang", "ABBREVIATION": "Abbreviations", "SPELLING_VARIATION": "Spelling variations"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def n(x) -> float | None:
    return None if x in (None, "", "null") else float(x)


def pct(x, *, pp=False, is_err=False) -> str:
    v = n(x)
    if v is None:
        return "NA"
    if pp:
        return f"{v:+.2f} pp"
    if is_err:
        return f"{v:.2f}%"
    return f"{v * 100:.2f}%"


def count(x) -> str:
    return "NA" if x in (None, "", "null") else f"{int(float(x)):,}"


def pvalue(row: dict) -> str:
    if row.get("p_display"):
        return row["p_display"]
    v = n(row.get("p_value"))
    if v is None:
        return "NA"
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def decision(s: str) -> str:
    return {"REJECT_H0_SIGNIFICANT_DIFFERENCE": "Reject H₀",
            "FAIL_TO_REJECT_H0": "Fail to reject H₀",
            "REJECT_H0_GROUP_MEANS_DIFFER": "Reject H₀; at least one category mean differs"}.get(s, s.replace("_", " ").title())


def mdtable(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(str(x).replace("|", "\\|").replace("\n", " ") for x in r) + " |" for r in rows)
    return "\n".join(lines)


def only(rows: list[dict], key: str, value: str) -> list[dict]:
    return [r for r in rows if r.get(key) == value]


def build() -> None:
    score = load_json(SCORED / "evaluation_manifest.json")
    gate = load_json(ROOT / "provenance_gate.json")
    sp = load_json(STATS / "statistics_provenance.json")
    analysis = load_json(STATS / "statistical_analysis.json")
    tag_v1_manifest = load_json(ROOT / "corrected_tag_coverage_manifest.json")
    tag_manifest = load_json(ROOT / "corrected_tag_coverage_v2_manifest.json")
    incidence_manifest = load_json(ROOT / "tag_incidence_manifest.json")
    dedup_manifest = load_json(ROOT / "deduplicated_metrics_manifest.json")
    table5_manifest = load_json(ROOT / "table_05_correction_manifest.json")
    assert score["status"] == "POST_COLAB_SCORED" and gate["status"] == "VALIDATED"
    assert sp["status"] == "STATISTICS_AND_TABLES_COMPLETE"
    assert sp["input_row_count"] == 9099
    assert sp["inference_input_sha256"] == score["inputs"]["inference_inputs"]["sha256"]
    assert sp["prediction_sha256"] == score["inputs"]["predictions"]["sha256"]
    assert sp["checkpoint_sha256"] == gate["pins"]["checkpoint"]
    assert sp["scored_rows_sha256"] == score["output_hashes"]["paired_row_metrics.parquet"]
    assert sp["aggregate_metrics_sha256"] == score["output_hashes"]["aggregate_metrics.csv"]
    assert sha(STATS / "statistical_analysis.json") == "310bc6c7931745ad9af0fc736824a69b8e0a7d3675bea829c54f092b6cdaf328"
    assert tag_manifest["source_sha256"] == tag_v1_manifest["output_sha256"]
    assert sha(ROOT / "corrected_tag_coverage_v2.csv") == tag_manifest["output_sha256"]
    assert tag_manifest["manual_unresolved"] == 189
    assert sha(ROOT / "registered_tag_metrics_with_incidence.csv") == incidence_manifest["output_sha256"]
    assert incidence_manifest["rows"] == 624
    dedup_files = {x["output"]: x for x in dedup_manifest["files"]}
    for name, expected_rows in [("registered_tag_metrics_final.csv", 468), ("gec_family_metrics_final.csv", 120)]:
        assert sha(ROOT / name) == dedup_files[name]["output_sha256"]
        assert len(read_csv(ROOT / name)) == expected_rows
    assert table5_manifest["source_sha256"] == sha(STATS / "table_05.csv")
    assert sha(ROOT / "table_05_corrected.csv") == table5_manifest["output_sha256"]
    assert table5_manifest["rows"] == 12

    tables = {i: read_csv(STATS / f"table_{i:02d}.csv") for i in range(1, 11)}
    tables[5] = read_csv(ROOT / "table_05_corrected.csv")
    expected = {1: 12, 2: 12, 3: 9, 4: 6, 5: 12, 6: 18, 7: 12, 8: 12, 9: 3, 10: 9}
    assert {i: len(t) for i, t in tables.items()} == expected
    (DOCS / "experiment_paper_tables.json").write_text(json.dumps({
        "status": "FINALIZED_PROVENANCE_VALIDATED",
        "units": {"precision_recall_f0_5": "proportion in source CSV; percentage in Markdown", "err": "percent", "table_05_difference": "percentage_points"},
        "strata": [{"name": s, "n": STRATUM_N[s]} for s in STRATA],
        "table_05_correction": {"file": str(ROOT / "table_05_corrected.csv"), "sha256": sha(ROOT / "table_05_corrected.csv"), "manifest": table5_manifest},
        "corrected_tag_coverage": {"file": str(ROOT / "corrected_tag_coverage_v2.csv"), "sha256": sha(ROOT / "corrected_tag_coverage_v2.csv"), "manifest": tag_manifest, "review_status": "INDEPENDENTLY_REVIEWED_VALID"},
        "registered_tag_incidence": {"file": str(ROOT / "registered_tag_metrics_with_incidence.csv"), "sha256": sha(ROOT / "registered_tag_metrics_with_incidence.csv"), "manifest": incidence_manifest, "review_status": "INDEPENDENTLY_REVIEWED_VALID"},
        "deduplicated_tag_and_family_metrics": {"manifest": dedup_manifest, "registered_tag_sha256": sha(ROOT / "registered_tag_metrics_final.csv"), "registered_tag_rows": 468, "family_sha256": sha(ROOT / "gec_family_metrics_final.csv"), "family_rows": 120, "rule": "Identical pooled duplicate records were removed; do not sum pooled and component strata."},
        "registered_tag_metrics": read_csv(ROOT / "registered_tag_metrics_final.csv"),
        "gec_family_metrics": read_csv(ROOT / "gec_family_metrics_final.csv"),
        "source_statistics_tables": {f"table_{i:02d}": str(STATS / f"table_{i:02d}.csv") for i in range(1, 11) if i != 5},
        "tables": {f"table_{i:02d}": tables[i] for i in range(1, 11)},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Build readable result tables from the machine-readable source rows.
    out = ["# FILLY Experiment Paper No. 1–3: finalized tables", "",
           "Rates are percentages; Table 5 differences are percentage points. The three source strata are retained separately, with pooled results as the combined headline. NORM applies Candidate D normalization before GECToR; RAW bypasses normalization.", ""]
    for i, title in [(1, "Performance of the N-Gram Rule-Based Text Normalization Module"),
                     (2, "Performance of GECToR After Text Normalization"),
                     (3, "Overall FILLY Performance Summary")]:
        out += [f"## Table {i}. {title}", ""]
        for s in STRATA:
            out += [f"### {s} (n={STRATUM_N[s]:,})", ""]
            rows = only(tables[i], "source_stratum", s)
            if i < 3:
                rows.sort(key=lambda r: (3 if r["input_type"] == "Overall" else NOISES.index(r["input_type"]) if r["input_type"] in NOISES else 9))
                body = [[NOISE_NAMES.get(r["input_type"], r["input_type"]), count(r["support"]), count(r["tp"]), count(r["fp"]), count(r["fn"]), count(r["e_before"]), count(r["e_after"]), pct(r["precision"]), pct(r["recall"]), pct(r["f0_5"]), pct(r["err"], is_err=True)] for r in rows]
                out.append(mdtable(["Input type", "N", "TP", "FP", "FN", "Errors before", "Errors after", "Precision", "Recall", "F₀.₅", "ERR"], body))
            else:
                body = [[r["system_layer"], count(r["support"]), pct(r["precision"]), pct(r["recall"]), pct(r["f0_5"]), pct(r["err"], is_err=True)] for r in rows]
                out.append(mdtable(["System layer", "N", "Precision", "Recall", "F₀.₅", "ERR"], body))
            out.append("")
    out += ["Table 1 compares raw input to normalization references. Table 2 compares Candidate D normalized input to grammar references. Their edit counts and ERR denominators are stage-local. Table 3 distinguishes them from common-source end-to-end evaluation.", "", "## Experiment Paper No. 2", ""]
    for i, title in [(4, "Edit-Level Counts by Input Condition"), (5, "GECToR Performance Under Different Input Conditions"), (6, "Performance by Informal Input Type")]:
        out += [f"## Table {i}. {title}", ""]
        for s in STRATA:
            out += [f"### {s} (n={STRATUM_N[s]:,})", ""]
            rows = only(tables[i], "source_stratum", s)
            if i == 4:
                body = [[r["input_condition"], count(r["support"]), count(r["tp"]), count(r["fp"]), count(r["fn"]), count(r["e_before"]), count(r["e_after"])] for r in rows]
                out.append(mdtable(["Condition", "N", "TP", "FP", "FN", "Errors before", "Errors after"], body))
            elif i == 5:
                body = [[METRIC_NAMES[r["metric"]], pct(r["normalized"], is_err=r["metric"] == "err"), pct(r["non_normalized"], is_err=r["metric"] == "err"), pct(r["difference_norm_minus_raw"], pp=True)] for r in sorted(rows, key=lambda r: METRICS.index(r["metric"]))]
                out.append(mdtable(["Metric", "Normalized input", "Non-normalized input", "Difference (NORM − RAW)"], body))
            else:
                rows.sort(key=lambda r: (NOISES.index(r["noise_type"]), 0 if r["condition"] == "NORM" else 1))
                body = [[NOISE_NAMES[r["noise_type"]], "Normalized" if r["condition"] == "NORM" else "Non-normalized", count(r["support"]), pct(r["precision"]), pct(r["recall"]), pct(r["f0_5"]), pct(r["err"], is_err=True)] for r in rows]
                out.append(mdtable(["Input type", "Condition", "N", "Precision", "Recall", "F₀.₅", "ERR"], body))
            out.append("")
    out += ["Both end-to-end branches start from the same original source and grammar target. NORM applies Candidate D then GECToR; RAW applies GECToR directly. Table 5 corrected the difference units: P/R/F₀.₅ values are percentage-point differences, and ERR differences were already in percentage points. Markdown rounds displayed values to two decimals; `experiment_paper_tables.json` preserves full precision. These are micro-score differences, unlike the row-level means tested below.", "", "## Experiment Paper No. 3", ""]
    paired = analysis["paired_sample_t_tests"]
    for i, title in [(7, "Paired-Sample t-Test Results"), (8, "Interpretation of Hypothesis Test")]:
        out += [f"## Table {i}. {title}", ""]
        for s in STRATA:
            out += [f"### {s}", ""]
            rows = sorted(only(tables[i], "stratum", s), key=lambda r: METRICS.index(r["metric"]))
            if i == 7:
                body = []
                for r in rows:
                    m = r["metric"]
                    d = pct(float(r["mean_difference"]) * 100 if m != "err" else r["mean_difference"], pp=True)
                    body.append([METRIC_NAMES[m], count(r["n_complete_pairs"]), pct(r["normalized_mean"]) if m != "err" else pct(r["normalized_mean"], is_err=True), pct(r["raw_mean"]) if m != "err" else pct(r["raw_mean"], is_err=True), d, f"{float(r['t_statistic']):.3f}", count(r["degrees_of_freedom"]), pvalue(r), ".05", decision(r["decision"])])
                out.append(mdtable(["Metric", "n", "NORM mean", "RAW mean", "Mean difference", "t", "df", "p", "α", "Decision"], body))
            else:
                body = [[METRIC_NAMES[r["metric"]], pvalue(r), r.get("effect_direction", "NA"), decision(r["decision"]), r["interpretation"]] for r in rows]
                out.append(mdtable(["Metric", "p", "Direction", "Decision", "Interpretation"], body))
            out.append("")
    out += ["Tests are two-sided paired t tests over per-item metrics matched by sample ID. Undefined values remain null; each metric uses complete pairs. Markdown p-values below .001 display as `<0.001`, not 0.000; the machine-readable JSON preserves numeric p-values. H₀ (zero mean paired difference) is inferred from the manuscript’s stated H₁; it is not an explicitly printed source hypothesis.", "",
            "## Table 9. Descriptive Performance by Informal Input Type", "", "Pooled NORM per-item performance; mean ± sample SD, 0–1 scale; n is shown.", ""]
    body = []
    for r in tables[9]:
        cells = [f"{float(r[k+'_mean']):.4f} ± {float(r[k+'_sd']):.4f} (n={int(r[k+'_n']):,})" for k in ("slang", "abbreviation", "spelling_variation")]
        body.append([METRIC_NAMES[r["metric"]], *cells])
    out.append(mdtable(["Metric", "Slang mean ± SD", "Abbreviation mean ± SD", "Spelling variation mean ± SD"], body))
    out += ["", "## Table 10. One-Way ANOVA Results", ""]
    for s in STRATA:
        out += [f"### {s} — NORM condition", ""]
        rows = sorted(only(tables[10], "stratum", s), key=lambda r: METRICS.index(r["metric"]))
        body = [[METRIC_NAMES[r["metric"]], f"{float(r['f_statistic']):.3f}", count(r["degrees_of_freedom_between"]), count(r["degrees_of_freedom_within"]), pvalue(r), ".05", decision(r["decision"])] for r in rows]
        out.append(mdtable(["Metric", "F", "df between", "df within", "p", "α", "Decision"], body)); out.append("")
    out += ["The omnibus ANOVA identifies a difference among at least one category mean but does not identify category pairs; no post-hoc tests were conducted. Welch ANOVA and Kruskal–Wallis also reject for all nine NORM stratum/metric comparisons. Per-item measures are bounded and strongly non-normal; Brown–Forsythe/Levene rejects equal variances for eight of nine NORM comparisons (manual Recall p=.052), so classical ANOVA assumptions warrant caution. See `statistical_analysis.json` for diagnostics.", ""]
    (DOCS / "FILLY_EXPERIMENT_PAPER_RESULTS.md").write_text("\n".join(out), encoding="utf-8")

    # Exact pooled micro and paired values in a stable, machine-readable SOP response.
    agg = read_csv(SCORED / "aggregate_metrics.csv")
    def aggrow(scope: str, condition: str | None = None) -> dict:
        matches = [r for r in agg if r["metric_scope"] == scope and r["stratum"] == "POOLED_COMBINED" and r["condition"] == (condition or "") and not r["primary_noise_type"]]
        assert len(matches) == 1, (scope, condition, len(matches))
        return matches[0]
    norm_only, gec_norm = aggrow("NORMALIZATION_ONLY"), aggrow("GEC_STAGE_LOCAL", "NORM")
    e2e_norm, e2e_raw = aggrow("COMMON_SOURCE_END_TO_END", "NORM"), aggrow("COMMON_SOURCE_END_TO_END", "RAW")
    metrics = {}
    for label, row in [("normalization_only", norm_only), ("gec_stage_local_after_candidate_d", gec_norm), ("common_source_norm", e2e_norm), ("common_source_raw", e2e_raw)]:
        metrics[label] = {m: (n(row[m]) if m != "err" else n(row[m])) for m in METRICS} | {"support": int(row["support"]), "tp": int(row["tp"]), "fp": int(row["fp"]), "fn": int(row["fn"]), "errors_before": int(row["e_before"]), "errors_after": int(row["e_after"])}
    differences = {m: (float(e2e_norm[m]) - float(e2e_raw[m])) * (100 if m != "err" else 1) for m in METRICS}
    answers = {
        "status": "FINALIZED_PROVENANCE_VALIDATED",
        "source_sop_verbatim": [
            "What is the accuracy of N-Gram Rule-Based Text Normalization and GECToR-based Grammatical Error Correction in terms of: Precision; Recall; F0.5 Score; Error Reduction Rate",
            "What is the performance of GECToR-based Grammatical Error Correction across different input conditions namely: Normalized Text Input and Non-normalized Text Input, in terms of: Precision; Recall; F0.5 Score; Error Reduction Rate",
            "Is there a significant difference between normalized and non-normalized inputs in the performance of the GECToR-based Grammatical Error Correction in terms of: Precision; Recall; F0.5 Score; Error Reduction Rate"],
        "source_pages": {"sop": "Manuscript printed pp. 8–9", "explicit_h1": "Manuscript printed p. 10"},
        "candidate": "Candidate D",
        "pooled_n": 9099,
        "metrics": metrics,
        "normalized_minus_raw_micro_differences": differences,
        "difference_units": {m: "percentage_points" for m in METRICS},
        "paired_tests": paired,
        "category_anova_normalized": [r for r in analysis["one_way_anova_by_noise_type"] if r["condition"] == "NORM"],
        "hypothesis": {"H1_verbatim": "There is a significant difference between normalized and non-normalized inputs in the performance of the GECToR based Grammar Error Correction in terms of precision, recall, F₀.₅ score, and error reduction rate", "H0": "Mean paired NORM minus RAW difference is zero for the metric tested; inferred conventional test null, not stated verbatim in the manuscript."},
        "caveats": ["Manual extension human linguistic validation remains pending.", "PRELIMINARY_SYNTHETIC_TUNING was used during Candidate D tuning and is not independent confirmation.", "Paired t tests are row-level mean tests; they do not test pooled micro-score differences.", "Undefined metrics remain missing and paired tests use complete pairs only.", "Category omnibus tests do not identify pairwise category differences; no post-hoc tests were run."],
        "tag_diagnostics": {"corrected_coverage_sha256": tag_manifest["output_sha256"], "corrected_coverage_independent_review": "VALID", "corrected_incidence_file": str(ROOT / "registered_tag_metrics_with_incidence.csv"), "corrected_incidence_sha256": incidence_manifest["output_sha256"], "incidence_rows": incidence_manifest["rows"], "incidence_independent_review": "VALID", "coverage_note": "V1 corrected one unregistered non-fallback NORM gold edit counted as fallback; V2 corrects the sidecar source-status counter. The 189 manual UNRESOLVED source-reference statuses differ from runtime aligner failures (38 NORM, 2 RAW). No aggregate TP/FP/FN or input data changed.", "manual_unresolved_source_reference_count": 189, "manual_runtime_unresolved_alignment_rows": {"NORM": 38, "RAW": 2}, "v2_independent_review": "VALID"},
        "provenance": {"inference_input_sha256": score["inputs"]["inference_inputs"]["sha256"], "gold_sha256": score["inputs"]["local_gold"]["sha256"], "prediction_sha256": score["inputs"]["predictions"]["sha256"], "checkpoint_sha256": gate["pins"]["checkpoint"], "model_revision": gate["pins"]["revision"], "statistics_json_sha256": sha(STATS / "statistical_analysis.json")}
    }
    (DOCS / "sop_answers.json").write_text(json.dumps(answers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sop = ["# FILLY SOP answers", "", "Scores below use the 9,099-item pooled combined set unless otherwise stated. Rates are percentages. Full stratified tables and test outputs are in `FILLY_EXPERIMENT_PAPER_RESULTS.md` and `experiment_paper_tables.json`.", ""]
    source_questions = answers["source_sop_verbatim"]
    sop += ["## SOP 1 — pipeline accuracy", "", f"> {source_questions[0]}", ""]
    sop += [f"Normalization-only: Precision {pct(norm_only['precision'])}, Recall {pct(norm_only['recall'])}, F₀.₅ {pct(norm_only['f0_5'])}, ERR {pct(norm_only['err'], is_err=True)}. GECToR after Candidate D normalization (stage-local): {pct(gec_norm['precision'])}, {pct(gec_norm['recall'])}, {pct(gec_norm['f0_5'])}, {pct(gec_norm['err'], is_err=True)}. Common-source end-to-end NORM: {pct(e2e_norm['precision'])}, {pct(e2e_norm['recall'])}, {pct(e2e_norm['f0_5'])}, {pct(e2e_norm['err'], is_err=True)}. These stages use distinct reference/source alignments and ERR denominators. See Tables 1–3.", "", "## SOP 2 — normalized vs. raw input", "", f"> {source_questions[1]}", ""]
    sop += [f"For identical sources, NORM achieved Precision {pct(e2e_norm['precision'])}, Recall {pct(e2e_norm['recall'])}, F₀.₅ {pct(e2e_norm['f0_5'])}, ERR {pct(e2e_norm['err'], is_err=True)}. RAW achieved {pct(e2e_raw['precision'])}, {pct(e2e_raw['recall'])}, {pct(e2e_raw['f0_5'])}, {pct(e2e_raw['err'], is_err=True)}. NORM−RAW micro differences: {', '.join(f'{METRIC_NAMES[m]} {pct(differences[m], pp=True)}' for m in METRICS)}. These are descriptive micro differences; see SOP 3 for row-level inference.", "", "## SOP 3 — significance", "", f"> {source_questions[2]}", ""]
    for r in only(paired, "stratum", "POOLED_COMBINED"):
        diff = float(r["mean_difference"])
        dtext = pct(diff * 100, pp=True) if r["metric"] != "err" else pct(diff, pp=True)
        sop.append(f"{METRIC_NAMES[r['metric']]}: n={int(r['n_complete_pairs']):,}, mean NORM−RAW difference {dtext}, t({int(r['degrees_of_freedom']):,})={float(r['t_statistic']):.3f}, p {pvalue(r)}; {decision(r['decision'])} (NORM {'higher' if diff > 0 else 'lower'}).")
    sop += ["", "The pooled paired t tests reject the conventional zero-mean-difference null for all four metrics. In the manual-extension stratum, precision is not significant (n=448, t(447)=−1.012, p=.312; RAW mean higher 1.19 pp); this is not evidence of equivalence. The synthetic stratum rejects all four nulls but is not independent confirmation because it informed Candidate D tuning.", "", "### Hypothesis wording", "", f"> H₁: “{answers['hypothesis']['H1_verbatim']}” (Manuscript printed p. 10).", "", "The manuscript does not state H₀ separately; tables use the conventional zero mean paired-difference null, clearly marked as inferred.", "", "### Category analysis", "", "Pooled normalized-input ANOVAs reject equal means for Precision, Recall, and F₀.₅ (all p<.001). Abbreviations have the lowest pooled NORM descriptive means in Table 9. Omnibus tests do not identify which category pairs differ; no post-hoc comparisons were conducted. Human validation remains pending.", ""]
    (DOCS / "FILLY_SOP_ANSWERS.md").write_text("\n".join(sop), encoding="utf-8")

    # Report and discussion, including correction caveats.
    pooled_tag = {r["condition"]: r for r in read_csv(ROOT / "corrected_tag_coverage_v2.csv") if r["group_dimension"] == "source_dataset_label" and r["group"] == "POOLED_COMBINED"}
    report = f'''# FILLY combined evaluation report

**Quantitative results:** Final scored artifacts and stratified statistical outputs are provenance-validated. **Human linguistic validation remains pending.** These metrics measure edit agreement against supplied reference annotations; they do not establish expert-confirmed linguistic validity.

## Data and provenance

The evaluation contains 8,199 `PRELIMINARY_SYNTHETIC_TUNING` rows and 900 `FILLY_MANUAL_GEC_POSITIVE_EXTENSION` rows (9,099 pooled items), with matched NORM and RAW inference per item (18,198 rows). NORM applies Candidate D before GECToR; RAW bypasses normalization.

- Candidate: `{score['candidate_name']}`.
- Inference input SHA-256: `{score['inputs']['inference_inputs']['sha256']}`.
- Local gold SHA-256: `{score['inputs']['local_gold']['sha256']}`.
- Prediction artifact SHA-256: `{score['inputs']['predictions']['sha256']}` ({score['inputs']['predictions']['rows']:,} rows).
- Prediction manifest SHA-256: `{score['inputs']['prediction_manifest']['sha256']}`.
- Stage 3 checkpoint SHA-256: `{gate['pins']['checkpoint']}`; revision `{gate['pins']['revision']}`; float32.
- Scorer SHA-256: `{score['scorer_sha256']}`; aggregate CSV SHA-256: `{score['output_hashes']['aggregate_metrics.csv']}`; paired-row Parquet SHA-256: `{score['output_hashes']['paired_row_metrics.parquet']}`.
- Statistics JSON: `{STATS / 'statistical_analysis.json'}`; SHA-256 `{sha(STATS / 'statistical_analysis.json')}`. Its provenance binds the same inference input, prediction, and checkpoint hashes.

## Pooled combined results

Normalization-only achieved **{pct(norm_only['precision'])} Precision**, **{pct(norm_only['recall'])} Recall**, **{pct(norm_only['f0_5'])} F₀.₅**, and **{pct(norm_only['err'], is_err=True)} ERR** against the normalization references. GECToR after Candidate D normalization achieved stage-local **{pct(gec_norm['precision'])}**, **{pct(gec_norm['recall'])}**, **{pct(gec_norm['f0_5'])}**, and **{pct(gec_norm['err'], is_err=True)}**. The common-source end-to-end NORM branch achieved **{pct(e2e_norm['precision'])} Precision**, **{pct(e2e_norm['recall'])} Recall**, **{pct(e2e_norm['f0_5'])} F₀.₅**, and **{pct(e2e_norm['err'], is_err=True)} ERR**. The RAW GEC-only branch achieved **{pct(e2e_raw['precision'])}**, **{pct(e2e_raw['recall'])}**, **{pct(e2e_raw['f0_5'])}**, and **{pct(e2e_raw['err'], is_err=True)}**. Corrected NORM−RAW micro differences are **{pct(differences['precision'], pp=True)} Precision**, **{pct(differences['recall'], pp=True)} Recall**, **{pct(differences['f0_5'], pp=True)} F₀.₅**, and **{pct(differences['err'], pp=True)} ERR**. The revised Table 5 multiplies the P/R/F₀.₅ proportion deltas by 100 so all deltas truly use percentage-point units.

Two-sided paired row-level tests on pooled data found NORM−RAW mean differences for Precision (n=7,513, t(7,512)=7.561, p<.001, +1.94 pp), Recall (n=9,099, t(9,098)=149.206, p<.001, +38.02 pp), F₀.₅ (n=9,099, t(9,098)=69.691, p<.001, +21.48 pp), and ERR (n=9,099, t(9,098)=103.072, p<.001, +34.63 pp). Precision uses complete pairs only. In the manual extension, paired Precision was not significant (n=448, difference −1.19 pp, t(447)=−1.012, p=.312), even though the pooled micro Precision difference is +2.25 pp under the corrected Table 5. These are different estimands and samples; non-significance does not establish equivalence.

The pooled normalized-condition ANOVAs found category mean differences for Precision, F(2, 8,749)=18.117; Recall, F(2, 9,096)=64.537; and F₀.₅, F(2, 9,096)=46.053 (all p<.001). Welch ANOVA and Kruskal–Wallis sensitivity tests also reject for all three. Per-item measures are bounded and strongly non-normal; Levene/Brown–Forsythe rejected equal variances in eight of nine normalized stratum-metric comparisons (exception: manual-extension Recall, p=.052). Interpret classical ANOVA with caution. Omnibus tests do not identify which categories differ; no post-hoc tests were run.

## Metric scopes

Precision/Recall/F₀.₅ use the frozen project edit scorer; F₀.₅ = 1.25TP/(1.25TP + 0.25FN + FP). ERR = 100 × (E_before − E_after) / E_before; zero-denominator metrics remain null. Table 1 compares raw input with normalization references; Table 2 compares normalized input with the grammar target; common-source end-to-end rows compare NORM and RAW predictions against the same grammar reference and raw source. Keep stage-local counts and ERR denominators distinct. Tables 4–6 report micro counts/metrics; Tables 7–8 report row-level tests.

## Human validation and tag-coverage correction

Experiment Paper No. 4 is a set of forms, and the supplied reviewer decision/notes fields are blank. Although the manuscript describes manual validation in its planned method (printed pp. 51, 55–56), the available forms do not demonstrate completed review. Human validation is therefore pending.

Corrected v2 additive coverage file: `{ROOT / 'corrected_tag_coverage_v2.csv'}` (SHA-256 `{tag_manifest['output_sha256']}`). Independent review validated both corrections. The original coverage CSV incorrectly included one unregistered but non-fallback NORM gold edit in a fallback count; v1 separated it as `unregistered_nonfallback_gold_count=1`. V2 also joins the frozen manual-reference sidecar and counts statuses beginning `UNRESOLVED`: **189 unresolved source-reference labels** in the 900-item manual extension and pooled set. These source annotation statuses include fallback and identity-conflict cases; they differ from runtime aligner failures: **38 NORM and 2 RAW unresolved runtime alignment rows** in the manual extension. Neither correction changed inputs, predictions, or TP/FP/FN. Corrected pooled canonical tag-edit coverage is **{pct(pooled_tag['NORM']['canonical_tag_edit_coverage'])} NORM** and **{pct(pooled_tag['RAW']['canonical_tag_edit_coverage'])} RAW**. The independently reviewed incidence file is `{ROOT / 'registered_tag_metrics_with_incidence.csv'}` (SHA-256 `{incidence_manifest['output_sha256']}`, {incidence_manifest['rows']} rows); it adds distinct-sentence incidence support. These diagnostics are separate from sentence/noise metrics. The independently reviewed deduplicated registered-tag/family metrics are `{ROOT / 'registered_tag_metrics_final.csv'}` ({dedup_files['registered_tag_metrics_final.csv']['output_rows']} rows; SHA-256 `{dedup_files['registered_tag_metrics_final.csv']['output_sha256']}`) and `{ROOT / 'gec_family_metrics_final.csv'}` ({dedup_files['gec_family_metrics_final.csv']['output_rows']} rows; SHA-256 `{dedup_files['gec_family_metrics_final.csv']['output_sha256']}`). Identical repeated pooled rows were removed; do not sum pooled rows with component strata.

## Limitations

The synthetic stratum reflects the distribution used during Candidate D tuning, not independent confirmation. The 900-item manual-source extension retains source annotation/tag-coverage caveats (including 189 unresolved source-reference labels) and pending human validation. Results apply to the supplied data and references; they do not establish broader population generalization. Retain the manuscript scope (informal written Filipino categories, the stated 250-word request limit and exclusions, and dependence on data/rule/model coverage; printed p. 10).
'''
    (DOCS / "FILLY_FINAL_EVALUATION_REPORT.md").write_text(report, encoding="utf-8")

    discussion = f'''# FILLY results and discussion draft

For the pooled combined set, Candidate D normalization-only scored {pct(norm_only['precision'])} Precision, {pct(norm_only['recall'])} Recall, {pct(norm_only['f0_5'])} F₀.₅, and {pct(norm_only['err'], is_err=True)} ERR. GECToR after normalization scored {pct(gec_norm['precision'])}, {pct(gec_norm['recall'])}, {pct(gec_norm['f0_5'])}, and {pct(gec_norm['err'], is_err=True)} on stage-local alignments. Common-source end-to-end NORM scored {pct(e2e_norm['precision'])} Precision, {pct(e2e_norm['recall'])} Recall, {pct(e2e_norm['f0_5'])} F₀.₅, and {pct(e2e_norm['err'], is_err=True)} ERR, compared with RAW values of {pct(e2e_raw['precision'])}, {pct(e2e_raw['recall'])}, {pct(e2e_raw['f0_5'])}, and {pct(e2e_raw['err'], is_err=True)}. Corrected micro differences favor NORM by {pct(differences['precision'], pp=True)} Precision, {pct(differences['recall'], pp=True)} Recall, {pct(differences['f0_5'], pp=True)} F₀.₅, and {pct(differences['err'], pp=True)} ERR. Recall has the largest descriptive change.

The pooled row-level paired tests found significant condition differences for all four metrics. The paired precision mean change is modest (+1.94 pp; Cohen’s dz≈0.087) and is estimated on 7,513 complete pairs. The manual-extension paired precision test is non-significant (−1.19 pp, p=.312; n=448), while pooled micro Precision favors NORM by +2.25 pp. The micro ratio and paired mean use different aggregation and denominators; this is not evidence that one invalidates the other, and the non-significant test does not imply equivalence.

Category analyses on normalized-input row metrics show omnibus differences for Precision, Recall, and F₀.₅ in each source stratum and pooled set. Abbreviations have the lowest descriptive pooled NORM category means across the three metrics. Welch and Kruskal–Wallis sensitivity results agree with the omnibus significance. The measures are bounded and strongly non-normal, with unequal variances in most groups; interpret classic ANOVA cautiously. These omnibus results do not identify pairwise category differences; no post-hoc tests were performed.

Interpret ERR only within its named stage and before/after comparison. Undefined metrics remain missing. The synthetic tuning data is not independent confirmation. The manual-source extension remains unreviewed by human validators; quantitative agreement cannot establish expert-verified Filipino correctness. Independent review validated the additive corrected tag coverage and 624-row incidence outputs; those diagnostics do not change aggregate edit scores. Generalization remains bounded by the manuscript’s dataset, language, request-length, and task scope.
'''
    (DOCS / "FILLY_RESULTS_AND_DISCUSSION_DRAFT.md").write_text(discussion, encoding="utf-8")

    insert = f'''# Manuscript results insertion map

Use printed manuscript pagination (supplied PDF page = printed page + 4).

| Destination | Source location | Insert | Controls |
|---|---|---|---|
| Chapter IV pipeline performance | SOP 1, printed pp. 8–9; metrics pp. 62–63 | Tables 1–3 | Separate normalization-only, GEC stage-local, and common-source end-to-end denominators. Show all strata and pooled headline. |
| Chapter IV normalized/raw comparison | SOP 2, printed p. 9 | Tables 4–6 | Both conditions use same items; use corrected Table 5 percentage-point deltas. |
| Chapter IV significance | SOP 3 and H₁, printed pp. 9–10; statistical rules pp. 63–64 | Tables 7–8 | Paired row-level tests and complete-pair n; say H₀ is inferred. Report manual precision exception. |
| Chapter IV category analysis | Statistical treatment p. 63; Experiment Paper No. 3 | Tables 9–10 | Table 9 pooled NORM per-item means; Table 10 stratified and pooled NORM ANOVA. No post-hoc pairwise claim. |
| Chapter V discussion | Architecture pp. 43–46; metrics pp. 62–64 | `FILLY_RESULTS_AND_DISCUSSION_DRAFT.md` | Disclose synthetic tuning status, manual validation gap, and assumption diagnostics. |
| Limitations / appendix | Scope p. 10; validation plan pp. 51, 55–56; EP No. 4 | Report caveats and completed validation records only | Human validation pending; v2 coverage and incidence received independent review. Distinguish 189 unresolved source-reference labels from runtime alignment failures. |

The manuscript states H₁ on printed p. 10 but does not print H₀ separately. Tables use the conventional zero mean paired-difference null, marked as inferred. ERR is 100 × (E_before − E_after) / E_before. `corrected_tag_coverage_v2.csv` SHA-256 `{tag_manifest['output_sha256']}` corrects the fallback classification and source-reference unresolved-status counter; source-reference unresolved labels differ from runtime aligner failures. Coverage and incidence are independently reviewed. Table 5 SHA-256 `{sha(ROOT / 'table_05_corrected.csv')}` uses corrected pp units.
'''
    (DOCS / "FILLY_MANUSCRIPT_RESULTS_INSERTION_MAP.md").write_text(insert, encoding="utf-8")

    readme = f'''# Final evaluation document packet

Final Markdown and machine-readable result tables are built from the validated scorer and stratified statistics outputs. No inference/scoring was rerun by this document generator. Human validation is pending.

- Input SHA-256: `{score['inputs']['inference_inputs']['sha256']}`
- Prediction SHA-256: `{score['inputs']['predictions']['sha256']}`
- Checkpoint SHA-256: `{gate['pins']['checkpoint']}`
- Statistics JSON SHA-256: `{sha(STATS / 'statistical_analysis.json')}`
- Corrected Table 5 SHA-256: `{sha(ROOT / 'table_05_corrected.csv')}`
- Corrected v2 tag coverage SHA-256: `{tag_manifest['output_sha256']}` (independently reviewed)
- Corrected registered tag incidence SHA-256: `{incidence_manifest['output_sha256']}` ({incidence_manifest['rows']} rows; independently reviewed)
- Deduplicated registered-tag/family outputs: `{dedup_files['registered_tag_metrics_final.csv']['output_sha256']}` (468 rows) and `{dedup_files['gec_family_metrics_final.csv']['output_sha256']}` (120 rows); do not sum pooled and component strata

Files: `FILLY_FINAL_EVALUATION_REPORT.md`, `FILLY_EXPERIMENT_PAPER_RESULTS.md`, `FILLY_SOP_ANSWERS.md`, `FILLY_RESULTS_AND_DISCUSSION_DRAFT.md`, `FILLY_MANUSCRIPT_RESULTS_INSERTION_MAP.md`, `experiment_paper_tables.json`, and `sop_answers.json`.
'''
    (DOCS / "README.md").write_text(readme, encoding="utf-8")
    print("FINAL_DOCUMENTS_VALIDATED")
    for p in sorted(DOCS.iterdir()):
        if p.is_file(): print(p.name, p.stat().st_size, sha(p))


if __name__ == "__main__":
    build()
