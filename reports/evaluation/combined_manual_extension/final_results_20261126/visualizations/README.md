# FILLY defense figures

Five reproducible, static figures for the Candidate D combined evaluation are generated from the existing scored CSV outputs. The script does not rerun inference, scoring, statistics, or normalization.

## Rebuild

From the repository root, run:

```powershell
python Filly/reports/evaluation/combined_manual_extension/final_results_20261126/visualizations/make_plots.py
```

The script checks the inference-input SHA-256 against the evaluation manifest, checks the source score-file hashes against that manifest, asserts expected supports, and writes five 300 dpi PNGs, one combined PDF, and `plot_manifest.json` with output hashes.

## Figures

1. `figure_01_normalized_vs_raw.png` — pooled common-source end-to-end Precision, Recall, F0.5, and ERR.
2. `figure_02_f05_by_noise.png` — pooled end-to-end F0.5 for abbreviation, slang, and spelling-variation rows.
3. `figure_03_data_strata.png` — end-to-end Precision, Recall, and F0.5 for pooled combined, manual-extension, and synthetic-tuning rows.
4. `figure_04_gec_family_f05.png` — NORM-selected, higher-support GEC-stage methodology-family F0.5 with separate NORM/RAW aligned-gold supports.
5. `figure_05_registered_tag_f05.png` — top higher-support registered tag classes by NORM support, with separate NORM/RAW aligned-gold supports.

## Interpretation limits

- The 9,099-row pooled set is the union of 8,199 synthetic tuning rows and 900 manual-extension rows. It is not an independent held-out test set, and the synthetic examples were used in Candidate D tuning.
- NORM and RAW are scored separately against the same reference targets. Their GEC-stage edit sets and supports can differ.
- The family and tag charts show GEC-stage input-to-target operation alignment, not end-to-end metrics. Alignment failures are excluded from those category denominators and are reported in the source score tables.
- The registered-tag chart excludes unregistered fallback labels and groups registered tags by base label (collapsing any `@` suffix as the scorer does). It is a high-support descriptive slice, not a claim about sparse tags or the whole ontology.
- The figures are descriptive; they do not make causal claims or replace the paired statistical analysis.

See `plot_manifest.json` for SHA-256 values, metric definitions, software versions, and support assertions.
