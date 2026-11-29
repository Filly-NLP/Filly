# Candidate comparison

**PRELIMINARY_SYNTHETIC_TUNING.** This 8,199-row synthetic set selected the candidate and is tuning evidence, not untouched confirmation. TEST_v2 was not accessed.

All branches use `non_normalized_input` as the source and `grammar_target` as the target; candidate normalized outputs are only GEC inputs. `Old Norm` labels the historical old/current normalizer -> GEC baseline.

Candidate ranks use the frozen rule: aggregate F0.5 first, then precision, ERR, recall, sentence exactness, fewer normalizer edits, and simpler configuration/name.

| Branch | Rank | TP | FP | FN | Precision | Recall | F0.5 | ERR | Exact | Delta F0.5 vs GEC-only | Delta F0.5 vs old normalizer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GEC-only | - | 6,389 | 832 | 10,120 | 88.48% | 38.70% | 70.37% | 37.95% | 0/8,199 (0.00%) | +0.00 pp | +8.45 pp |
| Old Norm | - | 11,615 | 7,705 | 4,894 | 60.12% | 70.36% | 61.92% | 31.89% | 2,136/8,199 (26.05%) | -8.45 pp | +0.00 pp |
| candidate_current | 4 | 11,615 | 7,705 | 4,894 | 60.12% | 70.36% | 61.92% | 31.89% | 2,136/8,199 (26.05%) | -8.45 pp | +0.00 pp |
| candidate_short_lt3_ed1 | 2 | 11,591 | 7,473 | 4,918 | 60.80% | 70.21% | 62.48% | 32.99% | 2,167/8,199 (26.43%) | -7.90 pp | +0.55 pp |
| candidate_short_gate | 3 | 11,002 | 6,983 | 5,507 | 61.17% | 66.64% | 62.19% | 32.22% | 2,012/8,199 (24.54%) | -8.18 pp | +0.27 pp |
| candidate_short_lt5_ed1 | 1 | 10,951 | 5,380 | 5,558 | 67.06% | 66.33% | 66.91% | 41.32% | 2,366/8,199 (28.86%) | -3.46 pp | +4.99 pp |

`candidate_current` reproduces Old Norm aggregate metrics exactly: **True**. Its final output strings also match Old Norm row by row for all 8,199 examples.

Every row in candidate_comparison.csv includes count deltas and percentage point deltas for precision, recall, F0.5, ERR, and exact rate against both baselines.

## FP/TP tradeoff against candidate_current

| Candidate | FP removed | TP lost | FN added | FP removed / TP lost | F0.5 gain per 1,000 FP removed (pp) | Delta ERR (pp) | Delta exact (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| candidate_short_lt3_ed1 | 232 | 24 | 24 | 9.667 | +2.389 | +1.10 | +0.38 |
| candidate_short_gate | 722 | 613 | 613 | 1.178 | +0.378 | +0.33 | -1.51 |
| candidate_short_lt5_ed1 | 2,325 | 664 | 664 | 3.502 | +2.146 | +9.43 | +2.81 |
