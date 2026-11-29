# Statistical analysis and Experiment Paper Tables

`analyze_results.py` consumes the final post-Colab scorer output. It refuses to run until `provenance_gate.json` is `VALIDATED`, checks the pinned inference-input, prediction, checkpoint, revision, and gold hashes, and validates the scorer manifest and output hashes. It writes only to a new or empty output directory.

Run it after the final scorer finishes:

```powershell
python analyze_results.py `
  --provenance-gate ..\provenance_gate.json `
  --scored-dir ..\score_outputs `
  --output-dir ..\statistics_work\final
```

The row-level paired input must contain one row per sample, with `sample_id`, `source_dataset_label`, `primary_noise_type`, and `norm_`/`raw_` precision, recall, F0.5, and ERR fields. The script requires the pinned 8,199 synthetic tuning rows, 900 manual extension rows, and 9,099 combined rows. It does not rerun Candidate D, inference, or scoring.

## Statistics

- Paired normalized-versus-raw t tests use complete pairs independently for each metric. Undefined row metrics stay null; no zero imputation is used. The output gives per-condition undefined counts and pairwise complete `n`.
- The script also reports Wilcoxon signed-rank tests, paired difference distributions, Cohen's `dz`, and distribution diagnostics (mean, sample SD, median, skew, IQR outlier count, and Shapiro-Wilk or D'Agostino-Pearson normality test when testable).
- By source stratum and combined, NORM and RAW conditions each receive one-way ANOVA by the three registered noise groups, Welch ANOVA, Kruskal-Wallis, and median-centered Levene/Brown-Forsythe diagnostics. Group supports, variances, normality, and distribution summaries are retained.
- Significance uses `p <= .05` to reject the relevant null hypothesis. Degenerate or insufficient samples have null inferential values and an explicit status; JSON disallows non-standard NaN/Infinity values.

## Tables

The output contains `table_01.csv` through `table_10.csv`, plus `statistical_analysis.json`, `paired_sample_statistics.csv`, `paired_robustness_statistics.csv`, `anova_results.csv`, `anova_robustness_results.csv`, and `statistics_provenance.json`. Tables 1–6 show both component metrics and source-stratified / pooled summaries. Tables 7, 8, and 10 carry source-stratified and pooled inference results. Table 8 labels H0 as inferred from the manuscript's stated H1. Table 9 reports row-level descriptive metrics for **Candidate D normalized → GECToR (NORM)**, since the manuscript does not specify a condition there. Table 10 includes the within-groups degrees of freedom.

The source stratum `PRELIMINARY_SYNTHETIC_TUNING` is not an independent test set. Results for `FILLY_MANUAL_GEC_POSITIVE_EXTENSION` retain the source packet's annotation/tag-coverage caveats. Paired row-level tests do not test differences between pooled micro metrics.

Run the focused synthetic tests from this directory with:

```powershell
python -m unittest -v test_analysis
```
