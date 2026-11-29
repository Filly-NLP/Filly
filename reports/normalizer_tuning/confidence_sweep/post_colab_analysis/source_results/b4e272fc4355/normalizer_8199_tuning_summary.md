# PRELIMINARY_SYNTHETIC_TUNING

The 8,199-row synthetic challenge was used for candidate selection and optimization. These are tuning-set results, not untouched held-out test results. Final TEST_v2 was not accessed.

## Common-source tuning comparison

All branches use `source = non_normalized_input` and `target = grammar_target`.

| Branch | TP | FP | FN | Precision | Recall | F0.5 | ERR | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GEC-only | 6389 | 832 | 10120 | 88.48% | 38.70% | 70.37% | 37.95% | 0/8199 (0.00%) |
| Old Norm | 11615 | 7705 | 4894 | 60.12% | 70.36% | 61.92% | 31.89% | 2136/8199 (26.05%) |
| candidate_anchor_short_lt5_ed1 | 10951 | 5380 | 5558 | 67.06% | 66.33% | 66.91% | 41.32% | 2366/8199 (28.86%) |
| candidate_confidence_weak | 10374 | 4807 | 6135 | 68.34% | 62.84% | 67.16% | 39.83% | 2161/8199 (26.36%) |
| candidate_confidence_moderate | 9548 | 3376 | 6961 | 73.88% | 57.84% | 69.99% | 42.76% | 1930/8199 (23.54%) |
| candidate_confidence_strong | 9405 | 2738 | 7104 | 77.45% | 56.97% | 72.26% | 45.37% | 1943/8199 (23.70%) |

Winner minus GEC-only: TP +3016, FP +1906, FN -3016, Precision -11.03 pp, Recall +18.27 pp, F0.5 +1.88 pp, ERR +7.42 pp, Exact +1943 (+23.70 pp).

Winner minus Old Norm: TP -2210, FP -4967, FN +2210, Precision +17.33 pp, Recall -13.39 pp, F0.5 +10.34 pp, ERR +13.48 pp, Exact -193 (-2.35 pp).

## Confidence candidate tradeoffs against anchor

Positive FP removed and TP lost values mean fewer FP or TP than the anchor. Metric deltas are candidate minus anchor; all results remain tuning-set diagnostics.

| Candidate | FP removed | TP lost | FN added | FP removed / TP lost | Precision | Recall | F0.5 | ERR | Exact rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| candidate_confidence_weak | +573 | +577 | +577 | 0.993 | +1.279 pp | -3.495 pp | +0.250 pp | -1.490 pp | -2.500 pp |
| candidate_confidence_moderate | +2004 | +1403 | +1403 | 1.428 | +6.822 pp | -8.498 pp | +3.084 pp | +1.442 pp | -5.318 pp |
| candidate_confidence_strong | +2642 | +1546 | +1546 | 1.709 | +10.396 pp | -9.365 pp | +5.345 pp | +4.052 pp | -5.159 pp |

## Confidence candidate tradeoffs by noise type

| Candidate | Noise type | FP removed | TP lost | FN added | FP removed / TP lost | F0.5 delta | Precision delta |
|---|---|---:|---:|---:|---:|---:|---:|
| candidate_confidence_weak | SLANG | +125 | -7 | -7 | n/a | +1.357 pp | +1.622 pp |
| candidate_confidence_weak | ABBREVIATION | +275 | +374 | +374 | 0.735 | -1.069 pp | +0.758 pp |
| candidate_confidence_weak | SPELLING_VARIATION | +173 | +210 | +210 | 0.824 | -0.428 pp | +0.619 pp |
| candidate_confidence_moderate | SLANG | +547 | -22 | -22 | n/a | +6.232 pp | +7.587 pp |
| candidate_confidence_moderate | ABBREVIATION | +758 | +906 | +906 | 0.837 | -1.962 pp | +3.993 pp |
| candidate_confidence_moderate | SPELLING_VARIATION | +699 | +519 | +519 | 1.347 | +1.930 pp | +6.174 pp |
| candidate_confidence_strong | SLANG | +749 | -25 | -25 | n/a | +8.751 pp | +10.758 pp |
| candidate_confidence_strong | ABBREVIATION | +956 | +1015 | +1015 | 0.942 | -0.903 pp | +6.973 pp |
| candidate_confidence_strong | SPELLING_VARIATION | +937 | +556 | +556 | 1.685 | +4.487 pp | +10.330 pp |

## Winner and false-positive tradeoff

Winner: `candidate_confidence_strong`.
F0.5 improved over old normalizer: YES; surpassed GEC-only: YES.
Old normalizer FP 7,705; winner FP 2,738; reduction 4,967 (64.46%).
Old normalizer TP 11,615; winner TP 9,405; change -2,210.
FP removed per TP lost: 2.2475113122171946.

## Tuning-set diagnostics

Paired bootstrap intervals and exact-match McNemar tests are tuning-set diagnostics because these rows selected the candidate.

## Noise-type metrics

| Branch | Noise type | TP | FP | FN | Precision | Recall | F0.5 | ERR | Exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GEC-only | SLANG | 2091 | 282 | 3407 | 88.12% | 38.03% | 69.75% | 37.30% | 0/2733 (0.00%) |
| GEC-only | ABBREVIATION | 2151 | 277 | 3352 | 88.59% | 39.09% | 70.69% | 38.45% | 0/2733 (0.00%) |
| GEC-only | SPELLING_VARIATION | 2147 | 273 | 3361 | 88.72% | 38.98% | 70.68% | 38.09% | 0/2733 (0.00%) |
| Old Norm | SLANG | 4427 | 2192 | 1071 | 66.88% | 80.52% | 69.23% | 46.20% | 1000/2733 (36.59%) |
| Old Norm | ABBREVIATION | 3439 | 2766 | 2064 | 55.42% | 62.49% | 56.71% | 21.82% | 521/2733 (19.06%) |
| Old Norm | SPELLING_VARIATION | 3749 | 2747 | 1759 | 57.71% | 68.06% | 59.52% | 27.67% | 615/2733 (22.50%) |
| candidate_anchor_short_lt5_ed1 | SLANG | 4451 | 1521 | 1047 | 74.53% | 80.96% | 75.73% | 58.58% | 1257/2733 (45.99%) |
| candidate_anchor_short_lt5_ed1 | ABBREVIATION | 3280 | 1930 | 2223 | 62.96% | 59.60% | 62.26% | 33.35% | 582/2733 (21.30%) |
| candidate_anchor_short_lt5_ed1 | SPELLING_VARIATION | 3220 | 1929 | 2288 | 62.54% | 58.46% | 61.68% | 32.04% | 527/2733 (19.28%) |
| candidate_confidence_weak | SLANG | 4458 | 1396 | 1040 | 76.15% | 81.08% | 77.09% | 60.80% | 1307/2733 (47.82%) |
| candidate_confidence_weak | ABBREVIATION | 2906 | 1655 | 2597 | 63.71% | 52.81% | 61.19% | 28.44% | 418/2733 (15.29%) |
| candidate_confidence_weak | SPELLING_VARIATION | 3010 | 1756 | 2498 | 63.16% | 54.65% | 61.25% | 30.27% | 436/2733 (15.95%) |
| candidate_confidence_moderate | SLANG | 4473 | 974 | 1025 | 82.12% | 81.36% | 81.97% | 68.17% | 1461/2733 (53.46%) |
| candidate_confidence_moderate | ABBREVIATION | 2374 | 1172 | 3129 | 66.95% | 43.14% | 60.29% | 27.06% | 148/2733 (5.42%) |
| candidate_confidence_moderate | SPELLING_VARIATION | 2701 | 1230 | 2807 | 68.71% | 49.04% | 63.61% | 33.08% | 321/2733 (11.75%) |
| candidate_confidence_strong | SLANG | 4476 | 772 | 1022 | 85.29% | 81.41% | 84.48% | 71.79% | 1541/2733 (56.38%) |
| candidate_confidence_strong | ABBREVIATION | 2265 | 974 | 3238 | 69.93% | 41.16% | 61.35% | 28.44% | 89/2733 (3.26%) |
| candidate_confidence_strong | SPELLING_VARIATION | 2664 | 992 | 2844 | 72.87% | 48.37% | 66.16% | 35.91% | 313/2733 (11.45%) |

Compare `candidate_noise_type_metrics.csv` for slang, abbreviation, and spelling variation across every candidate and historical baseline.

## Final evaluation

Freeze the winning normalizer and evaluate once on sealed TEST_v2 for independent final results.
