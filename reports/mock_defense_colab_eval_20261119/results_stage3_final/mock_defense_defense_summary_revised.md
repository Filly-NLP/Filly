# FILLY mock-defense summary — common-source audit

**PRELIMINARY_SYNTHETIC_ONLY; not final TEST_v2.** This is a paired evaluation on 8,199 synthetic examples, with 2,733 rows in each noise category.

## Primary result

Both pipelines were scored from `non_normalized_input` to `grammar_target`; GEC-only uses `non_normalized_gec_output`, while Normalizer→GEC uses `normalized_gec_output`. Their final texts differ on 6,912/8,199 rows.

GEC-only: P/R/F0.5/ERR = 88.48% / 38.70% / 70.37% / 37.95%; sentence exact 0/8199.
Normalizer→GEC: P/R/F0.5/ERR = 60.12% / 70.36% / 61.92% / 31.89%; sentence exact 2136/8199.
Normalizer→GEC minus GEC-only: ΔP -28.36 pp, ΔR +31.66 pp, ΔF0.5 -8.45 pp, ΔERR -6.06 pp, Δexact +26.05 pp.

Both branches have E_before=16,509; E_after is 10,244 for GEC-only and 11,244 for Normalizer→GEC. Exact paired McNemar p=1.99967426E-643; paired bootstrap 95% intervals are in `mock_defense_common_source_pipeline_metrics.md`.

## Noise categories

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

The former 68.50% vs 70.37% component-relative F0.5 comparison is not an apples-to-apples pipeline comparison because the immediate GEC source differs. The correct common-source comparison is 61.92% Normalizer→GEC versus 70.37% GEC-only F0.5; normalized processing has more exact sentences but lower source-relative edit F0.5/ERR.

The component-relative GEC metrics remain useful as a separate view of how GEC behaves after each actual input. Per-tag analyses remain grouped sentence exactness and cannot be described as token-level tag P/R/F0.5.

Limitations: PRELIMINARY_SYNTHETIC_ONLY; not final TEST_v2; synthetic balanced distribution; sparse support for many tags; no true token-level per-tag P/R/F0.5 from final-text outputs.
