# Confidence metrics by noise type

**PRELIMINARY_SYNTHETIC_TUNING.** Rows are grouped by frozen primary noise category.

| Branch | Noise type | Support | TP | FP | FN | Precision | Recall | F0.5 | ERR | Exact | F0.5 ? vs anchor | F0.5 ? vs GEC-only |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GEC-only | SLANG | 2733 | 2091 | 282 | 3407 | 88.1163% | 38.0320% | 69.7465% | 37.304% | 0/2733 (0.0000%) | -5.987 pp | +0.000 pp |
| Old Norm | SLANG | 2733 | 4427 | 2192 | 1071 | 66.8832% | 80.5202% | 69.2281% | 46.199% | 1000/2733 (36.5898%) | -6.505 pp | -0.518 pp |
| candidate_anchor_short_lt5_ed1 | SLANG | 2733 | 4451 | 1521 | 1047 | 74.5311% | 80.9567% | 75.7333% | 58.585% | 1257/2733 (45.9934%) | +0.000 pp | +5.987 pp |
| candidate_confidence_weak | SLANG | 2733 | 4458 | 1396 | 1040 | 76.1531% | 81.0840% | 77.0907% | 60.804% | 1307/2733 (47.8229%) | +1.357 pp | +7.344 pp |
| candidate_confidence_moderate | SLANG | 2733 | 4473 | 974 | 1025 | 82.1186% | 81.3569% | 81.9651% | 68.170% | 1461/2733 (53.4577%) | +6.232 pp | +12.219 pp |
| candidate_confidence_strong | SLANG | 2733 | 4476 | 772 | 1022 | 85.2896% | 81.4114% | 84.4847% | 71.790% | 1541/2733 (56.3849%) | +8.751 pp | +14.738 pp |
| GEC-only | ABBREVIATION | 2733 | 2151 | 277 | 3352 | 88.5914% | 39.0878% | 70.6868% | 38.452% | 0/2733 (0.0000%) | +8.431 pp | +0.000 pp |
| Old Norm | ABBREVIATION | 2733 | 3439 | 2766 | 2064 | 55.4230% | 62.4932% | 56.7061% | 21.824% | 521/2733 (19.0633%) | -5.549 pp | -13.981 pp |
| candidate_anchor_short_lt5_ed1 | ABBREVIATION | 2733 | 3280 | 1930 | 2223 | 62.9559% | 59.6039% | 62.2556% | 33.345% | 582/2733 (21.2953%) | +0.000 pp | -8.431 pp |
| candidate_confidence_weak | ABBREVIATION | 2733 | 2906 | 1655 | 2597 | 63.7141% | 52.8076% | 61.1867% | 28.439% | 418/2733 (15.2945%) | -1.069 pp | -9.500 pp |
| candidate_confidence_moderate | ABBREVIATION | 2733 | 2374 | 1172 | 3129 | 66.9487% | 43.1401% | 60.2936% | 27.058% | 148/2733 (5.4153%) | -1.962 pp | -10.393 pp |
| candidate_confidence_strong | ABBREVIATION | 2733 | 2265 | 974 | 3238 | 69.9290% | 41.1594% | 61.3522% | 28.439% | 89/2733 (3.2565%) | -0.903 pp | -9.335 pp |
| GEC-only | SPELLING_VARIATION | 2733 | 2147 | 273 | 3361 | 88.7190% | 38.9797% | 70.6808% | 38.090% | 0/2733 (0.0000%) | +9.004 pp | +0.000 pp |
| Old Norm | SPELLING_VARIATION | 2733 | 3749 | 2747 | 1759 | 57.7124% | 68.0646% | 59.5231% | 27.669% | 615/2733 (22.5027%) | -2.153 pp | -11.158 pp |
| candidate_anchor_short_lt5_ed1 | SPELLING_VARIATION | 2733 | 3220 | 1929 | 2288 | 62.5364% | 58.4604% | 61.6764% | 32.044% | 527/2733 (19.2828%) | +0.000 pp | -9.004 pp |
| candidate_confidence_weak | SPELLING_VARIATION | 2733 | 3010 | 1756 | 2498 | 63.1557% | 54.6478% | 61.2486% | 30.265% | 436/2733 (15.9532%) | -0.428 pp | -9.432 pp |
| candidate_confidence_moderate | SPELLING_VARIATION | 2733 | 2701 | 1230 | 2807 | 68.7103% | 49.0378% | 63.6068% | 33.079% | 321/2733 (11.7453%) | +1.930 pp | -7.074 pp |
| candidate_confidence_strong | SPELLING_VARIATION | 2733 | 2664 | 992 | 2844 | 72.8665% | 48.3660% | 66.1633% | 35.911% | 313/2733 (11.4526%) | +4.487 pp | -4.517 pp |
