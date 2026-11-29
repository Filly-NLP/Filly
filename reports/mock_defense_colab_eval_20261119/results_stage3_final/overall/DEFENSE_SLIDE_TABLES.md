# PRELIMINARY SYNTHETIC-ONLY mock defense tables

| Measure | Raw Noisy → GEC | Normalized → GEC | Difference (pp) |
|---|---:|---:|---:|
| Precision | 88.48 | 87.85 | -0.62 |
| Recall | 38.70 | 36.41 | -2.29 |
| F0.5 | 70.37 | 68.50 | -1.87 |
| ERR | 37.95% | 35.76% | -2.19 |

| Noise Type | Raw F0.5 (%) | Normalized F0.5 (%) | Δ F0.5 (pp) |
|---|---:|---:|---:|
| Slang | 69.75 | 72.07 | 2.33 |
| Abbreviation | 70.69 | 65.80 | -4.89 |
| Spelling Variation | 70.68 | 67.95 | -2.73 |


Edit P/R/F0.5/ERR use each condition's own input as the source, so source-relative gold edit baselines differ. These are condition-level edit outcomes. Sentence exactness is reported separately against the shared grammar_target. Scope: PRELIMINARY_SYNTHETIC_ONLY; not final TEST_v2.
