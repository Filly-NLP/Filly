# Confidence margin tradeoffs

**PRELIMINARY_SYNTHETIC_TUNING.** Positive FP removed/TP lost values mean reductions relative to the named baseline.

| Candidate | Baseline | FP removed | TP lost | FN added | FP/TP | Precision Δ | Recall Δ | F0.5 Δ | ERR Δ | Exact rate Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| candidate_confidence_weak | candidate_anchor_short_lt5_ed1 | +573 | +577 | +577 | 0.993 | +1.279 pp | -3.495 pp | +0.250 pp | -1.490 pp | -2.500 pp |
| candidate_confidence_moderate | candidate_anchor_short_lt5_ed1 | +2004 | +1403 | +1403 | 1.428 | +6.822 pp | -8.498 pp | +3.084 pp | +1.442 pp | -5.318 pp |
| candidate_confidence_strong | candidate_anchor_short_lt5_ed1 | +2642 | +1546 | +1546 | 1.709 | +10.396 pp | -9.365 pp | +5.345 pp | +4.052 pp | -5.159 pp |
| candidate_confidence_moderate | candidate_confidence_weak | +1431 | +826 | +826 | 1.732 | +5.543 pp | -5.003 pp | +2.834 pp | +2.932 pp | -2.817 pp |
| candidate_confidence_strong | candidate_confidence_moderate | +638 | +143 | +143 | 4.462 | +3.574 pp | -0.866 pp | +2.261 pp | +2.611 pp | +0.159 pp |
