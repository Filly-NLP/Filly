# Next-step recommendation

**PRELIMINARY_SYNTHETIC_TUNING.** This recommendation is limited to the 8,199-row tuning challenge.

## Reproduced confidence metrics

- `candidate_confidence_weak`: F0.5 67.1604%; Precision 68.3354%; FP 4807; TP 10374; ERR 39.827%; exact 26.3569%.
- `candidate_confidence_moderate`: F0.5 69.9949%; Precision 73.8781%; FP 3376; TP 9548; ERR 42.758%; exact 23.5395%.
- `candidate_confidence_strong`: F0.5 72.2561%; Precision 77.4520%; FP 2738; TP 9405; ERR 45.369%; exact 23.6980%.

## Strong by noise category

- SLANG: Strong F0.5 delta versus GEC-only +14.738 pp; ERR delta +34.485 pp; exact-rate delta +56.385 pp.
- ABBREVIATION: Strong F0.5 delta versus GEC-only -9.335 pp; ERR delta -10.013 pp; exact-rate delta +3.256 pp.
- SPELLING_VARIATION: Strong F0.5 delta versus GEC-only -4.517 pp; ERR delta -2.179 pp; exact-rate delta +11.453 pp.

## What the margin groups show

Across automatic correction events, downstream sentence deterioration associations were 18.8% for ties (215/1,143), 27.6% for margin 1 (584/2,115), 36.0% for margin 2 (250/695), 23.2% for margin ≥3 (118/509), and 33.4% for single-candidate cases (625/1,873). These are event/sentence co-occurrences, not token-level causal rates. The ordering is non-monotonic: margin 2 was riskiest, while accepted margin ≥3 changes had lower deterioration association and more improvement association (250 events). This does not support tightening beyond margin 3 without a separate hypothesis.

## Structural decision

Freeze Strong as the structural normalizer for this tuning cycle and stop broad threshold tightening. It wins the aggregate F0.5 comparison at 72.256% and exceeds GEC-only by 1.882 pp while retaining 3,016 more TP, 3,016 fewer FN, 1,943 more exact sentences, and +7.420 pp ERR. It is not simply approaching GEC-only by disabling normalization. The remaining 4,909 normalizer token edits retain substantial recall and exactness gains, especially in slang.

Do not add a learned confidence model, opaque weighted score, or another global DLD threshold on this evidence. A category-aware gate also lacks a production-reliable category signal and risks tuning to this synthetic set. Weak→Moderate removed 1,431 FP per 826 TP lost (1.73); Moderate→Strong removed 638 FP per 143 TP lost (4.46), so Strong's final increment was favorable, but threshold group associations are not a calibrated confidence curve.

A later, tightly scoped curated mapping experiment is now the logical fallback for the remaining abbreviation and spelling deficits: Strong's F0.5 remains 9.335 pp below GEC-only for abbreviation and 4.517 pp below for spelling variation. Versus anchor, spelling improves by 4.487 pp while abbreviation declines by 0.903 pp. The winner analysis records deterministic examples where correct `aku→ako`, `kmi→kami`, and `prang→parang` normalizations are abstained at low margins. Record and audit such cases before mapping; no mappings were added here. Slang is already strong and should remain unchanged.

Use the per-tag and transition findings as tuning diagnostics only. All results come from the 8,199-row challenge used to choose thresholds and cannot support confirmatory claims.

No new mappings were added and TEST_v2 was not accessed.
