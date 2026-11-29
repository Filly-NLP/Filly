# PRELIMINARY_SYNTHETIC_TUNING

The 8,199-row synthetic challenge was used for candidate selection and optimization. These are tuning-set results, not untouched held-out test results. Final TEST_v2 was not accessed.

## Common-source tuning comparison

All branches use `source = non_normalized_input` and `target = grammar_target`.

| Branch | TP | FP | FN | Precision | Recall | F0.5 | ERR | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GEC-only | 6389 | 832 | 10120 | 88.48% | 38.70% | 70.37% | 37.95% | 0/8199 (0.00%) |
| Old Norm | 11615 | 7705 | 4894 | 60.12% | 70.36% | 61.92% | 31.89% | 2136/8199 (26.05%) |
| candidate_current | 11615 | 7705 | 4894 | 60.12% | 70.36% | 61.92% | 31.89% | 2136/8199 (26.05%) |
| candidate_short_lt3_ed1 | 11591 | 7473 | 4918 | 60.80% | 70.21% | 62.48% | 32.99% | 2167/8199 (26.43%) |
| candidate_short_gate | 11002 | 6983 | 5507 | 61.17% | 66.64% | 62.19% | 32.22% | 2012/8199 (24.54%) |
| candidate_short_lt5_ed1 | 10951 | 5380 | 5558 | 67.06% | 66.33% | 66.91% | 41.32% | 2366/8199 (28.86%) |

Winner minus GEC-only: TP +4562, FP +4548, FN -4562, Precision -21.42 pp, Recall +27.63 pp, F0.5 -3.46 pp, ERR +3.37 pp, Exact +2366 (+28.86 pp).

Winner minus Old Norm: TP -664, FP -2325, FN +664, Precision +6.94 pp, Recall -4.02 pp, F0.5 +4.99 pp, ERR +9.43 pp, Exact +230 (+2.81 pp).

## Winner and false-positive tradeoff

Winner: `candidate_short_lt5_ed1`.
F0.5 improved over old normalizer: YES; surpassed GEC-only: NO.
Old normalizer FP 7,705; winner FP 5,380; reduction 2,325 (30.18%).
Old normalizer TP 11,615; winner TP 10,951; change -664.
FP removed per TP lost: 3.5015060240963853.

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
| candidate_current | SLANG | 4427 | 2192 | 1071 | 66.88% | 80.52% | 69.23% | 46.20% | 1000/2733 (36.59%) |
| candidate_current | ABBREVIATION | 3439 | 2766 | 2064 | 55.42% | 62.49% | 56.71% | 21.82% | 521/2733 (19.06%) |
| candidate_current | SPELLING_VARIATION | 3749 | 2747 | 1759 | 57.71% | 68.06% | 59.52% | 27.67% | 615/2733 (22.50%) |
| candidate_short_lt3_ed1 | SLANG | 4431 | 2116 | 1067 | 67.68% | 80.59% | 69.92% | 47.56% | 1024/2733 (37.47%) |
| candidate_short_lt3_ed1 | ABBREVIATION | 3438 | 2702 | 2065 | 55.99% | 62.48% | 57.18% | 22.97% | 527/2733 (19.28%) |
| candidate_short_lt3_ed1 | SPELLING_VARIATION | 3722 | 2655 | 1786 | 58.37% | 67.57% | 60.00% | 28.47% | 616/2733 (22.54%) |
| candidate_short_gate | SLANG | 4435 | 1992 | 1063 | 69.01% | 80.67% | 71.06% | 49.84% | 1056/2733 (38.64%) |
| candidate_short_gate | ABBREVIATION | 3305 | 2528 | 2198 | 56.66% | 60.06% | 57.31% | 23.46% | 499/2733 (18.26%) |
| candidate_short_gate | SPELLING_VARIATION | 3262 | 2463 | 2246 | 56.98% | 59.22% | 57.41% | 23.40% | 457/2733 (16.72%) |
| candidate_short_lt5_ed1 | SLANG | 4451 | 1521 | 1047 | 74.53% | 80.96% | 75.73% | 58.58% | 1257/2733 (45.99%) |
| candidate_short_lt5_ed1 | ABBREVIATION | 3280 | 1930 | 2223 | 62.96% | 59.60% | 62.26% | 33.35% | 582/2733 (21.30%) |
| candidate_short_lt5_ed1 | SPELLING_VARIATION | 3220 | 1929 | 2288 | 62.54% | 58.46% | 61.68% | 32.04% | 527/2733 (19.28%) |

Compare `candidate_noise_type_metrics.csv` for slang, abbreviation, and spelling variation across every candidate and historical baseline.

## Final evaluation

Freeze the winning normalizer and evaluate once on sealed TEST_v2 for independent final results.
