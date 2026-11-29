# FILLY Experiment Paper No. 1–3: finalized tables

Rates are percentages; Table 5 differences are percentage points. The three source strata are retained separately, with pooled results as the combined headline. NORM applies Candidate D normalization before GECToR; RAW bypasses normalization.

## Table 1. Performance of the N-Gram Rule-Based Text Normalization Module

### PRELIMINARY_SYNTHETIC_TUNING (n=8,199)

| Input type | N | TP | FP | FN | Errors before | Errors after | Precision | Recall | F₀.₅ | ERR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Slang | 2,733 | 2,255 | 149 | 478 | 2,733 | 627 | 93.80% | 82.51% | 91.30% | 77.06% |
| Abbreviations | 2,733 | 1,861 | 248 | 872 | 2,733 | 1,119 | 88.24% | 68.09% | 83.31% | 59.06% |
| Spelling variations | 2,733 | 2,383 | 156 | 350 | 2,733 | 506 | 93.86% | 87.19% | 92.44% | 81.49% |
| Overall | 8,199 | 6,499 | 553 | 1,700 | 8,199 | 2,252 | 92.16% | 79.27% | 89.25% | 72.53% |

### FILLY_MANUAL_GEC_POSITIVE_EXTENSION (n=900)

| Input type | N | TP | FP | FN | Errors before | Errors after | Precision | Recall | F₀.₅ | ERR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Slang | 300 | 237 | 11 | 168 | 405 | 172 | 95.56% | 58.52% | 84.82% | 57.53% |
| Abbreviations | 300 | 71 | 27 | 380 | 451 | 398 | 72.45% | 15.74% | 42.11% | 11.75% |
| Spelling variations | 300 | 60 | 62 | 240 | 300 | 294 | 49.18% | 20.00% | 38.07% | 2.00% |
| Overall | 900 | 368 | 100 | 788 | 1,156 | 864 | 78.63% | 31.83% | 60.77% | 25.26% |

### POOLED_COMBINED (n=9,099)

| Input type | N | TP | FP | FN | Errors before | Errors after | Precision | Recall | F₀.₅ | ERR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Slang | 3,033 | 2,492 | 160 | 646 | 3,138 | 799 | 93.97% | 79.41% | 90.64% | 74.54% |
| Abbreviations | 3,033 | 1,932 | 275 | 1,252 | 3,184 | 1,517 | 87.54% | 60.68% | 80.42% | 52.36% |
| Spelling variations | 3,033 | 2,443 | 218 | 590 | 3,033 | 800 | 91.81% | 80.55% | 89.31% | 73.62% |
| Overall | 9,099 | 6,867 | 653 | 2,488 | 9,355 | 3,116 | 91.32% | 73.40% | 87.07% | 66.69% |

## Table 2. Performance of GECToR After Text Normalization

### PRELIMINARY_SYNTHETIC_TUNING (n=8,199)

| Input type | N | TP | FP | FN | Errors before | Errors after | Precision | Recall | F₀.₅ | ERR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Slang | 2,733 | 2,161 | 268 | 1,236 | 3,397 | 1,282 | 88.97% | 63.61% | 82.40% | 62.26% |
| Abbreviations | 2,733 | 2,199 | 266 | 1,692 | 3,891 | 1,737 | 89.21% | 56.52% | 79.96% | 55.36% |
| Spelling variations | 2,733 | 2,202 | 258 | 1,085 | 3,287 | 1,140 | 89.51% | 66.99% | 83.87% | 65.32% |
| Overall | 8,199 | 6,562 | 792 | 4,013 | 10,575 | 4,159 | 89.23% | 62.05% | 82.04% | 60.67% |

### FILLY_MANUAL_GEC_POSITIVE_EXTENSION (n=900)

| Input type | N | TP | FP | FN | Errors before | Errors after | Precision | Recall | F₀.₅ | ERR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Slang | 300 | 112 | 17 | 436 | 548 | 434 | 86.82% | 20.44% | 52.63% | 20.80% |
| Abbreviations | 300 | 182 | 132 | 543 | 725 | 622 | 57.96% | 25.10% | 45.94% | 14.21% |
| Spelling variations | 300 | 141 | 5 | 505 | 646 | 503 | 96.58% | 21.83% | 57.32% | 22.14% |
| Overall | 900 | 435 | 154 | 1,484 | 1,919 | 1,559 | 73.85% | 22.67% | 50.88% | 18.76% |

### POOLED_COMBINED (n=9,099)

| Input type | N | TP | FP | FN | Errors before | Errors after | Precision | Recall | F₀.₅ | ERR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Slang | 3,033 | 2,273 | 285 | 1,672 | 3,945 | 1,716 | 88.86% | 57.62% | 80.17% | 56.50% |
| Abbreviations | 3,033 | 2,381 | 398 | 2,235 | 4,616 | 2,359 | 85.68% | 51.58% | 75.67% | 48.90% |
| Spelling variations | 3,033 | 2,343 | 263 | 1,590 | 3,933 | 1,643 | 89.91% | 59.57% | 81.60% | 58.23% |
| Overall | 9,099 | 6,997 | 946 | 5,497 | 12,494 | 5,718 | 88.09% | 56.00% | 79.03% | 54.23% |

## Table 3. Overall FILLY Performance Summary

### PRELIMINARY_SYNTHETIC_TUNING (n=8,199)

| System layer | N | Precision | Recall | F₀.₅ | ERR |
| --- | --- | --- | --- | --- | --- |
| Text Normalization | 8,199 | 92.16% | 79.27% | 89.25% | 72.53% |
| GECToR after Normalization | 8,199 | 89.23% | 62.05% | 82.04% | 60.67% |
| FILLY End-to-End Pipeline | 8,199 | 90.63% | 78.94% | 88.02% | 74.81% |

### FILLY_MANUAL_GEC_POSITIVE_EXTENSION (n=900)

| System layer | N | Precision | Recall | F₀.₅ | ERR |
| --- | --- | --- | --- | --- | --- |
| Text Normalization | 900 | 78.63% | 31.83% | 60.77% | 25.26% |
| GECToR after Normalization | 900 | 73.85% | 22.67% | 50.88% | 18.76% |
| FILLY End-to-End Pipeline | 900 | 74.51% | 34.22% | 60.31% | 29.81% |

### POOLED_COMBINED (n=9,099)

| System layer | N | Precision | Recall | F₀.₅ | ERR |
| --- | --- | --- | --- | --- | --- |
| Text Normalization | 9,099 | 91.32% | 73.40% | 87.07% | 66.69% |
| GECToR after Normalization | 9,099 | 88.09% | 56.00% | 79.03% | 54.23% |
| FILLY End-to-End Pipeline | 9,099 | 89.56% | 73.64% | 85.85% | 69.47% |

Table 1 compares raw input to normalization references. Table 2 compares Candidate D normalized input to grammar references. Their edit counts and ERR denominators are stage-local. Table 3 distinguishes them from common-source end-to-end evaluation.

## Experiment Paper No. 2

## Table 4. Edit-Level Counts by Input Condition

### PRELIMINARY_SYNTHETIC_TUNING (n=8,199)

| Condition | N | TP | FP | FN | Errors before | Errors after |
| --- | --- | --- | --- | --- | --- | --- |
| Normalized → GECToR | 8,199 | 13,033 | 1,348 | 3,476 | 16,509 | 4,159 |
| Non-normalized → GECToR | 8,199 | 6,391 | 832 | 10,118 | 16,509 | 10,241 |

### FILLY_MANUAL_GEC_POSITIVE_EXTENSION (n=900)

| Condition | N | TP | FP | FN | Errors before | Errors after |
| --- | --- | --- | --- | --- | --- | --- |
| Normalized → GECToR | 900 | 760 | 260 | 1,461 | 2,221 | 1,559 |
| Non-normalized → GECToR | 900 | 414 | 157 | 1,807 | 2,221 | 1,839 |

### POOLED_COMBINED (n=9,099)

| Condition | N | TP | FP | FN | Errors before | Errors after |
| --- | --- | --- | --- | --- | --- | --- |
| Normalized → GECToR | 9,099 | 13,793 | 1,608 | 4,937 | 18,730 | 5,718 |
| Non-normalized → GECToR | 9,099 | 6,805 | 989 | 11,925 | 18,730 | 12,080 |

## Table 5. GECToR Performance Under Different Input Conditions

### PRELIMINARY_SYNTHETIC_TUNING (n=8,199)

| Metric | Normalized input | Non-normalized input | Difference (NORM − RAW) |
| --- | --- | --- | --- |
| Precision | 90.63% | 88.48% | +2.15 pp |
| Recall | 78.94% | 38.71% | +40.23 pp |
| F₀.₅ | 88.02% | 70.38% | +17.64 pp |
| ERR | 74.81% | 37.97% | +36.84 pp |

### FILLY_MANUAL_GEC_POSITIVE_EXTENSION (n=900)

| Metric | Normalized input | Non-normalized input | Difference (NORM − RAW) |
| --- | --- | --- | --- |
| Precision | 74.51% | 72.50% | +2.01 pp |
| Recall | 34.22% | 18.64% | +15.58 pp |
| F₀.₅ | 60.31% | 45.95% | +14.36 pp |
| ERR | 29.81% | 17.20% | +12.61 pp |

### POOLED_COMBINED (n=9,099)

| Metric | Normalized input | Non-normalized input | Difference (NORM − RAW) |
| --- | --- | --- | --- |
| Precision | 89.56% | 87.31% | +2.25 pp |
| Recall | 73.64% | 36.33% | +37.31 pp |
| F₀.₅ | 85.85% | 68.18% | +17.67 pp |
| ERR | 69.47% | 35.50% | +33.97 pp |

## Table 6. Performance by Informal Input Type

### PRELIMINARY_SYNTHETIC_TUNING (n=8,199)

| Input type | Condition | N | Precision | Recall | F₀.₅ | ERR |
| --- | --- | --- | --- | --- | --- | --- |
| Slang | Normalized | 2,733 | 91.31% | 80.10% | 88.83% | 76.68% |
| Slang | Non-normalized | 2,733 | 88.16% | 38.05% | 69.78% | 37.34% |
| Abbreviations | Normalized | 2,733 | 88.73% | 73.69% | 85.25% | 68.44% |
| Abbreviations | Non-normalized | 2,733 | 88.51% | 39.05% | 70.62% | 38.42% |
| Spelling variations | Normalized | 2,733 | 91.70% | 83.04% | 89.83% | 79.30% |
| Spelling variations | Non-normalized | 2,733 | 88.77% | 39.03% | 70.74% | 38.14% |

### FILLY_MANUAL_GEC_POSITIVE_EXTENSION (n=900)

| Input type | Condition | N | Precision | Recall | F₀.₅ | ERR |
| --- | --- | --- | --- | --- | --- | --- |
| Slang | Normalized | 300 | 89.49% | 42.73% | 73.42% | 44.14% |
| Slang | Non-normalized | 300 | 77.12% | 11.71% | 36.43% | 13.64% |
| Abbreviations | Normalized | 300 | 59.58% | 28.77% | 49.07% | 21.17% |
| Abbreviations | Non-normalized | 300 | 58.50% | 22.69% | 44.46% | 16.73% |
| Spelling variations | Normalized | 300 | 75.00% | 30.69% | 58.19% | 23.21% |
| Spelling variations | Non-normalized | 300 | 97.96% | 21.98% | 57.92% | 21.98% |

### POOLED_COMBINED (n=9,099)

| Input type | Condition | N | Precision | Recall | F₀.₅ | ERR |
| --- | --- | --- | --- | --- | --- | --- |
| Slang | Normalized | 3,033 | 91.18% | 75.47% | 87.54% | 72.65% |
| Slang | Non-normalized | 3,033 | 87.64% | 34.79% | 67.21% | 34.41% |
| Abbreviations | Normalized | 3,033 | 86.49% | 68.05% | 82.04% | 62.51% |
| Abbreviations | Non-normalized | 3,033 | 85.15% | 37.00% | 67.56% | 35.70% |
| Spelling variations | Normalized | 3,033 | 90.85% | 77.48% | 87.82% | 73.34% |
| Spelling variations | Non-normalized | 3,033 | 89.30% | 37.22% | 69.77% | 36.43% |

Both end-to-end branches start from the same original source and grammar target. NORM applies Candidate D then GECToR; RAW applies GECToR directly. Table 5 corrected the difference units: P/R/F₀.₅ values are percentage-point differences, and ERR differences were already in percentage points. Markdown rounds displayed values to two decimals; `experiment_paper_tables.json` preserves full precision. These are micro-score differences, unlike the row-level means tested below.

## Experiment Paper No. 3

## Table 7. Paired-Sample t-Test Results

### PRELIMINARY_SYNTHETIC_TUNING

| Metric | n | NORM mean | RAW mean | Mean difference | t | df | p | α | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Precision | 7,065 | 90.74% | 88.61% | +2.14 pp | 8.154 | 7,064 | <0.001 | .05 | Reject H₀ |
| Recall | 8,199 | 78.86% | 38.47% | +40.38 pp | 158.832 | 8,198 | <0.001 | .05 | Reject H₀ |
| F₀.₅ | 8,199 | 85.45% | 63.75% | +21.70 pp | 68.556 | 8,198 | <0.001 | .05 | Reject H₀ |
| ERR | 8,199 | 74.70% | 37.70% | +37.00 pp | 106.448 | 8,198 | <0.001 | .05 | Reject H₀ |

### FILLY_MANUAL_GEC_POSITIVE_EXTENSION

| Metric | n | NORM mean | RAW mean | Mean difference | t | df | p | α | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Precision | 448 | 80.75% | 81.94% | -1.19 pp | -1.012 | 447 | 0.312 | .05 | Fail to reject H₀ |
| Recall | 900 | 36.60% | 20.14% | +16.46 pp | 19.696 | 899 | <0.001 | .05 | Reject H₀ |
| F₀.₅ | 900 | 52.82% | 33.28% | +19.53 pp | 16.528 | 899 | <0.001 | .05 | Reject H₀ |
| ERR | 900 | 32.15% | 19.14% | +13.02 pp | 13.464 | 899 | <0.001 | .05 | Reject H₀ |

### POOLED_COMBINED

| Metric | n | NORM mean | RAW mean | Mean difference | t | df | p | α | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Precision | 7,513 | 90.15% | 88.21% | +1.94 pp | 7.561 | 7,512 | <0.001 | .05 | Reject H₀ |
| Recall | 9,099 | 74.68% | 36.66% | +38.02 pp | 149.206 | 9,098 | <0.001 | .05 | Reject H₀ |
| F₀.₅ | 9,099 | 82.22% | 60.74% | +21.48 pp | 69.691 | 9,098 | <0.001 | .05 | Reject H₀ |
| ERR | 9,099 | 70.49% | 35.86% | +34.63 pp | 103.072 | 9,098 | <0.001 | .05 | Reject H₀ |

## Table 8. Interpretation of Hypothesis Test

### PRELIMINARY_SYNTHETIC_TUNING

| Metric | p | Direction | Decision | Interpretation |
| --- | --- | --- | --- | --- |
| Precision | <0.001 | NORM_HIGHER | Reject H₀ | Reject H0; the paired mean difference is statistically significant, direction NORM_HIGHER. |
| Recall | <0.001 | NORM_HIGHER | Reject H₀ | Reject H0; the paired mean difference is statistically significant, direction NORM_HIGHER. |
| F₀.₅ | <0.001 | NORM_HIGHER | Reject H₀ | Reject H0; the paired mean difference is statistically significant, direction NORM_HIGHER. |
| ERR | <0.001 | NORM_HIGHER | Reject H₀ | Reject H0; the paired mean difference is statistically significant, direction NORM_HIGHER. |

### FILLY_MANUAL_GEC_POSITIVE_EXTENSION

| Metric | p | Direction | Decision | Interpretation |
| --- | --- | --- | --- | --- |
| Precision | 0.312 | RAW_HIGHER | Fail to reject H₀ | Fail to reject H0; the paired test does not show a statistically significant mean difference. |
| Recall | <0.001 | NORM_HIGHER | Reject H₀ | Reject H0; the paired mean difference is statistically significant, direction NORM_HIGHER. |
| F₀.₅ | <0.001 | NORM_HIGHER | Reject H₀ | Reject H0; the paired mean difference is statistically significant, direction NORM_HIGHER. |
| ERR | <0.001 | NORM_HIGHER | Reject H₀ | Reject H0; the paired mean difference is statistically significant, direction NORM_HIGHER. |

### POOLED_COMBINED

| Metric | p | Direction | Decision | Interpretation |
| --- | --- | --- | --- | --- |
| Precision | <0.001 | NORM_HIGHER | Reject H₀ | Reject H0; the paired mean difference is statistically significant, direction NORM_HIGHER. |
| Recall | <0.001 | NORM_HIGHER | Reject H₀ | Reject H0; the paired mean difference is statistically significant, direction NORM_HIGHER. |
| F₀.₅ | <0.001 | NORM_HIGHER | Reject H₀ | Reject H0; the paired mean difference is statistically significant, direction NORM_HIGHER. |
| ERR | <0.001 | NORM_HIGHER | Reject H₀ | Reject H0; the paired mean difference is statistically significant, direction NORM_HIGHER. |

Tests are two-sided paired t tests over per-item metrics matched by sample ID. Undefined values remain null; each metric uses complete pairs. Markdown p-values below .001 display as `<0.001`, not 0.000; the machine-readable JSON preserves numeric p-values. H₀ (zero mean paired difference) is inferred from the manuscript’s stated H₁; it is not an explicitly printed source hypothesis.

## Table 9. Descriptive Performance by Informal Input Type

Pooled NORM per-item performance; mean ± sample SD, 0–1 scale; n is shown.

| Metric | Slang mean ± SD | Abbreviation mean ± SD | Spelling variation mean ± SD |
| --- | --- | --- | --- |
| Precision | 0.9114 ± 0.2325 (n=2,957) | 0.8734 ± 0.2743 (n=2,871) | 0.9019 ± 0.2435 (n=2,924) |
| Recall | 0.7678 ± 0.3086 (n=3,033) | 0.6932 ± 0.3365 (n=3,033) | 0.7792 ± 0.3145 (n=3,033) |
| F₀.₅ | 0.8463 ± 0.2647 (n=3,033) | 0.7813 ± 0.3160 (n=3,033) | 0.8391 ± 0.2856 (n=3,033) |

## Table 10. One-Way ANOVA Results

### PRELIMINARY_SYNTHETIC_TUNING — NORM condition

| Metric | F | df between | df within | p | α | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Precision | 10.099 | 2 | 8,036 | <0.001 | .05 | Reject H₀; at least one category mean differs |
| Recall | 73.290 | 2 | 8,196 | <0.001 | .05 | Reject H₀; at least one category mean differs |
| F₀.₅ | 41.523 | 2 | 8,196 | <0.001 | .05 | Reject H₀; at least one category mean differs |

### FILLY_MANUAL_GEC_POSITIVE_EXTENSION — NORM condition

| Metric | F | df between | df within | p | α | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Precision | 19.555 | 2 | 710 | <0.001 | .05 | Reject H₀; at least one category mean differs |
| Recall | 25.099 | 2 | 897 | <0.001 | .05 | Reject H₀; at least one category mean differs |
| F₀.₅ | 36.420 | 2 | 897 | <0.001 | .05 | Reject H₀; at least one category mean differs |

### POOLED_COMBINED — NORM condition

| Metric | F | df between | df within | p | α | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Precision | 18.117 | 2 | 8,749 | <0.001 | .05 | Reject H₀; at least one category mean differs |
| Recall | 64.537 | 2 | 9,096 | <0.001 | .05 | Reject H₀; at least one category mean differs |
| F₀.₅ | 46.053 | 2 | 9,096 | <0.001 | .05 | Reject H₀; at least one category mean differs |

The omnibus ANOVA identifies a difference among at least one category mean but does not identify category pairs; no post-hoc tests were conducted. Welch ANOVA and Kruskal–Wallis also reject for all nine NORM stratum/metric comparisons. Per-item measures are bounded and strongly non-normal; Brown–Forsythe/Levene rejects equal variances for eight of nine NORM comparisons (manual Recall p=.052), so classical ANOVA assumptions warrant caution. See `statistical_analysis.json` for diagnostics.
