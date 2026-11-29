# Revised mock-defense SOP results

**PRELIMINARY_SYNTHETIC_ONLY; not final TEST_v2.** The primary normalization comparison starts both pipelines from the same original `non_normalized_input` and scores against the same `grammar_target`.

## SOP 1 — Overall FILLY performance

Full FILLY (non_normalized_input → normalization → GEC) has Precision 60.12%, Recall 70.36%, F0.5 61.92%, ERR 31.89%, and exact sentence rate 26.05% (2136/8199). The common-source GEC-only branch has 6389 TP, 832 FP, and 10120 FN; its matched final output is the baseline branch for the pipeline comparison.

## SOP 2 — Normalized versus non-normalized inputs

### Primary: common-source end-to-end pipeline comparison

Both branches share the original noisy source and grammar target; only the final prediction differs in scoring.

| Metric | GEC-only | Normalizer→GEC | Δ (Normalizer→GEC − GEC-only) | 95% paired bootstrap CI |
|---|---:|---:|---:|---:|
| Precision | 88.48% | 60.12% | -28.36 pp | [-29.16, -27.48] pp |
| Recall | 38.70% | 70.36% | +31.66 pp | [31.09, 32.22] pp |
| F0.5 | 70.37% | 61.92% | -8.45 pp | [-9.10, -7.71] pp |
| ERR | 37.95% | 31.89% | -6.06 pp | [-7.29, -4.75] pp |
| Sentence exact | 0.00% (0/8199) | 26.05% (2136/8199) | +26.05 pp | Exact paired McNemar p=1.99967426E-643 |

The two branches share E_before=16,509. Normalizer→GEC changes precision by -28.36 pp, recall by +31.66 pp, F0.5 by -8.45 pp, ERR by -6.06 pp, and exact rate by +26.05 pp.

### Secondary: GEC component-relative performance

These metrics score each GEC component from its actual immediate input, so the source-relative gold edit sets differ.

| Metric | GEC-only: raw input → GEC | Normalized input → GEC |
|---|---:|---:|
| Precision | 88.48% | 87.85% |
| Recall | 38.70% | 36.41% |
| F0.5 | 70.37% | 68.50% |
| ERR | 37.95% | 35.76% |

## SOP 3 — Significance of the common-source difference

For paired sentence exactness, the contingency is normalized-only 2136, GEC-only 0, both 0, neither 6063; exact two-sided McNemar p=1.99967426E-643.

For edit-based corpus metrics, the paired, category-stratified percentile bootstrap used 2,000 resamples with seed 20261123. Delta confidence intervals are reported in the primary table; the F0.5 interval [-9.10, -7.71] pp and ERR interval [-7.29, -4.75] pp exclude zero.

## Common-source results by noise type

| Noise type | Support | Branch | Precision | Recall | F0.5 | ERR | Sentence exact |
|---|---:|---|---:|---:|---:|---:|---:|
| Slang | 2733 | GEC-only | 88.12% | 38.03% | 69.75% | 37.30% | 0/2733 (0.00%) |
| Slang | 2733 | Normalizer→GEC | 66.88% | 80.52% | 69.23% | 46.20% | 1000/2733 (36.59%) |
| Slang | 2733 | Delta (Normalizer→GEC minus GEC-only) | -21.23 pp | +42.49 pp | -0.52 pp | +8.89 pp | +36.59 pp |
| Abbreviation | 2733 | GEC-only | 88.59% | 39.09% | 70.69% | 38.45% | 0/2733 (0.00%) |
| Abbreviation | 2733 | Normalizer→GEC | 55.42% | 62.49% | 56.71% | 21.82% | 521/2733 (19.06%) |
| Abbreviation | 2733 | Delta (Normalizer→GEC minus GEC-only) | -33.17 pp | +23.41 pp | -13.98 pp | -16.63 pp | +19.06 pp |
| Spelling variation | 2733 | GEC-only | 88.72% | 38.98% | 70.68% | 38.09% | 0/2733 (0.00%) |
| Spelling variation | 2733 | Normalizer→GEC | 57.71% | 68.06% | 59.52% | 27.67% | 615/2733 (22.50%) |
| Spelling variation | 2733 | Delta (Normalizer→GEC minus GEC-only) | -31.01 pp | +29.08 pp | -11.16 pp | -10.42 pp | +22.50 pp |

The source-relative edit F0.5 is highest for GEC-only across the full set, while normalized processing produces more exact sentences in this synthetic challenge. This result describes the measured outputs; it does not assume the thesis hypothesis.

## Per-tag scope and limitations

Existing per-tag results remain gold-tag-grouped sentence exact rates. They are not token-level per-tag P/R/F0.5 because final text outputs do not retain aligned predicted label sequences. Multi-tag supports overlap. PRELIMINARY_SYNTHETIC_ONLY, balanced synthetic noise categories, and sparse tag support limit generalization.
