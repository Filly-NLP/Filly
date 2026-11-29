# Common-source end-to-end pipeline comparison

**PRELIMINARY_SYNTHETIC_ONLY; not final TEST_v2.** Both branches start from the same original `non_normalized_input` and are scored against the same `grammar_target` for 8,199 paired sample IDs.

| Metric | GEC-only | Normalizer→GEC | Delta (Normalizer→GEC − GEC-only) | Paired 95% bootstrap CI for delta |
|---|---:|---:|---:|---:|
| Precision | 88.48% | 60.12% | -28.36 pp | [-29.16, -27.48] pp |
| Recall | 38.70% | 70.36% | +31.66 pp | [31.09, 32.22] pp |
| F0.5 | 70.37% | 61.92% | -8.45 pp | [-9.10, -7.71] pp |
| ERR | 37.95% | 31.89% | -6.06 pp | [-7.29, -4.75] pp |
| Sentence exact | 0.00% (0/8199) | 26.05% (2136/8199) | +26.05 pp | paired McNemar |

## Edit counts and ERR baseline

| Branch | TP | FP | FN | E_before | E_after |
|---|---:|---:|---:|---:|---:|
| GEC-only | 6389 | 832 | 10120 | 16509 | 10244 |
| Normalizer→GEC | 11615 | 7705 | 4894 | 16509 | 11244 |

Both branches have the identical E_before = 16,509: edits from original `non_normalized_input` to `grammar_target`. E_after is the remaining canonical source-relative edit count from each branch's final output to `grammar_target`.

Sentence exact contingency: normalized-only 2136, GEC-only 0, both 0, neither 6063. Two-sided exact McNemar p = 1.99967426E-643.

Bootstrap: 2,000 paired resamples, stratified within the three fixed-size noise categories, seed 20261123; percentile 95% intervals for corpus metric deltas.

The project scorer derives edit multisets from tokenized source, target, and prediction text. Precision = TP/(TP+FP), recall = TP/(TP+FN), and F0.5 uses beta=0.5. Sentence exactness is literal final output equality with `grammar_target`.
