# Confidence threshold sentence transitions

`PRELIMINARY_SYNTHETIC_TUNING`; only rows whose frozen normalized input differs across adjacent thresholds are counted. Exact-transition labels compare final Stage 3 sentences. TP/FP/FN deltas use the canonical source-to-target edit scorer on affected rows only. `TP removed` and `FP removed` are loose count minus strict count; negative values mean the stricter candidate gained TP/FP. `FN added` is strict count minus loose count; a negative value means stricter confidence reduced FN.

| Transition | Noise type | Affected rows | GEC outputs changed | Incorrect→correct | Correct→incorrect | Unchanged incorrect | Unchanged correct | TP removed | FP removed | FN added |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| candidate_anchor_short_lt5_ed1_to_candidate_confidence_weak | OVERALL | 1088 | 1087 | 81 | 286 | 720 | 1 | 577 | 573 | 577 |
| candidate_anchor_short_lt5_ed1_to_candidate_confidence_weak | SLANG | 98 | 97 | 50 | 0 | 47 | 1 | -7 | 125 | -7 |
| candidate_anchor_short_lt5_ed1_to_candidate_confidence_weak | ABBREVIATION | 623 | 623 | 14 | 178 | 431 | 0 | 374 | 275 | 374 |
| candidate_anchor_short_lt5_ed1_to_candidate_confidence_weak | SPELLING_VARIATION | 367 | 367 | 17 | 108 | 242 | 0 | 210 | 173 | 210 |
| candidate_confidence_weak_to_candidate_confidence_moderate | OVERALL | 1859 | 1858 | 224 | 455 | 1180 | 0 | 826 | 1431 | 826 |
| candidate_confidence_weak_to_candidate_confidence_moderate | SLANG | 333 | 333 | 154 | 0 | 179 | 0 | -15 | 422 | -15 |
| candidate_confidence_weak_to_candidate_confidence_moderate | ABBREVIATION | 842 | 842 | 18 | 288 | 536 | 0 | 532 | 483 | 532 |
| candidate_confidence_weak_to_candidate_confidence_moderate | SPELLING_VARIATION | 684 | 683 | 52 | 167 | 465 | 0 | 309 | 526 | 309 |
| candidate_confidence_moderate_to_candidate_confidence_strong | OVERALL | 659 | 659 | 109 | 96 | 454 | 0 | 143 | 638 | 143 |
| candidate_confidence_moderate_to_candidate_confidence_strong | SLANG | 155 | 155 | 80 | 0 | 75 | 0 | -3 | 202 | -3 |
| candidate_confidence_moderate_to_candidate_confidence_strong | ABBREVIATION | 265 | 265 | 7 | 66 | 192 | 0 | 109 | 198 | 109 |
| candidate_confidence_moderate_to_candidate_confidence_strong | SPELLING_VARIATION | 239 | 239 | 22 | 30 | 187 | 0 | 37 | 238 | 37 |
