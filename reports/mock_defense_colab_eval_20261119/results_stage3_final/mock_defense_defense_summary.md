# FILLY mock-defense summary

**PRELIMINARY_SYNTHETIC_ONLY — not final TEST_v2.** This is a controlled synthetic challenge result, not evidence of natural-text generalization.

**Experiment identity:** 8,199 paired rows; 2,733 each for Slang, Abbreviation, and Spelling Variation. Stage 3 run `stage3_train_v2_20261123T054508Z_6c3a645b`, selected epoch 2, checkpoint SHA-256 `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`, model revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`.

## Overall FILLY result

End-to-end FILLY (raw input → normalizer → GEC): Precision 60.12%, Recall 70.36%, F0.5 61.92%, ERR 31.89%. Final sentence exact rate: 26.05% (2136/8199).

## GEC conditions and normalization delta

Normalized input → GEC: P/R/F0.5/ERR 87.85% / 36.41% / 68.50% / 35.76%; sentence exact 26.05%.
Non-normalized input → GEC: P/R/F0.5/ERR 88.48% / 38.70% / 70.37% / 37.95%; sentence exact 0.00%.
Normalized-minus-direct differences: P -0.62 pp, R -2.29 pp, F0.5 -1.87 pp, ERR -2.19 pp, exact sentence +26.05 pp.
The edit metrics use different source-relative gold edit sets because each GEC condition starts from a different input. Their differences describe performance from those respective starting texts. Exact sentence rates use the same `grammar_target` and are a common outcome.

## Statistical result

Paired exact McNemar test: 2136 rows were exact only after normalization and 0 were exact only without it (ties 6063); two-sided p=1.99967426E-643. Within this synthetic paired challenge, sentence exactness favors Normalized input → GEC.
For corpus F0.5 delta, paired bootstrap 95% CI is [-2.36, -1.39] pp, which excludes zero and favors the direct condition. The condition-swap p-value is not used because its exchangeability assumption is not established under differing source-relative gold edits. The paired residual-edit t-test found +0.1220 edits per sentence for normalized minus direct (p=2.4502836609688124e-20); positive means more residual edits after normalization.

## Performance by noise type

| Noise type | Exact rate: normalized | Exact rate: direct | Exact delta | F0.5 delta |
|---|---|---|---|---|
| Slang | 36.59% | 0.00% | +36.59 pp | +2.33 pp |
| Abbreviation | 19.06% | 0.00% | +19.06 pp | -4.89 pp |
| Spelling Variation | 22.50% | 0.00% | +22.50 pp | -2.73 pp |

By edit F0.5, Slang benefits most from normalization (+2.33 pp); Abbreviation regresses most (-4.89 pp). Slang is the only positive F0.5 category delta. By sentence exactness, all categories favor normalized input, with the largest delta for Slang.

## Best-supported tag results

Gold-tag grouped exactness shows 29 Holm-significant differences among 37 tag groups with support ≥30. Strongest adequately supported improvements include `$REPLACE_naniniwala` (n=33, 51.52% exact, Δ=+51.52 pp), `$ADD_PUNC_QMARK` (n=82, 46.34% exact, Δ=+46.34 pp), `$REPLACE_lalaki` (n=150, 44.67% exact, Δ=+44.67 pp).
All 0 adequately supported regression slots are empty: no tag group with support ≥30 has a negative normalized-minus-direct sentence-exact delta. Significant paired tag differences: `$REPLACE_niya` (n=549, Δ=+32.79 pp, Holm p=4.82872531E-53), `$TRANSFORM_CASE_CAPITAL` (n=437, Δ=+37.53 pp, Holm p=3.07902495E-48), `$TRANSFORM_CASE_LOWER` (n=403, Δ=+32.51 pp, Holm p=2.57139389E-38), `$REPLACE_ng` (n=395, Δ=+32.15 pp, Holm p=3.99668079E-37), `$REPLACE_siya` (n=411, Δ=+30.41 pp, Holm p=1.55165254E-36), `$REPLACE_rin` (n=376, Δ=+31.65 pp, Holm p=9.62964972E-35), `$ADD_PUNC_PERIOD` (n=317, Δ=+34.07 pp, Holm p=1.91052250E-31), `$DELETE` (n=480, Δ=+22.50 pp, Holm p=1.91052250E-31), `$REPLACE_nang` (n=257, Δ=+27.63 pp, Holm p=2.45639555E-20), `$REPLACE_lalaki` (n=150, Δ=+44.67 pp, Holm p=3.79470760E-19), `$REPLACE_nila` (n=200, Δ=+29.50 pp, Holm p=9.36750677E-17), `$REPLACE_raw` (n=153, Δ=+34.64 pp, Holm p=5.77315973E-15), `$REPLACE_sila` (n=168, Δ=+29.76 pp, Holm p=4.44089210E-14), `$REPLACE_daw` (n=136, Δ=+30.88 pp, Holm p=1.09139364E-11), `$ADD_PUNC_QMARK` (n=82, Δ=+46.34 pp, Holm p=1.67347025E-10), `$REPLACE_nakikita` (n=115, Δ=+30.43 pp, Holm p=1.28056854E-9), `$REPLACE_din` (n=136, Δ=+21.32 pp, Holm p=7.82310963E-8), `$TRANSFORM_SPLIT_SPACE@pa%20rin` (n=83, Δ=+32.53 pp, Holm p=2.98023224E-7), `$REPLACE_makikita` (n=161, Δ=+12.42 pp, Holm p=3.62396240E-5), `$REPLACE_naniniwala` (n=33, Δ=+51.52 pp, Holm p=2.74658203E-4), `$REPLACE_sinabi` (n=100, Δ=+17.00 pp, Holm p=2.74658203E-4), `$REPLACE_sinasabi` (n=65, Δ=+21.54 pp, Holm p=1.95312500E-3), `$CHANGE_PUNC_QMARK` (n=53, Δ=+22.64 pp, Holm p=7.32421875E-3), `$ADD_PUNC_EMARK` (n=69, Δ=+15.94 pp, Holm p=1.36718750E-2), `$APPEND_ang` (n=62, Δ=+17.74 pp, Holm p=1.36718750E-2), `$APPEND_ng` (n=59, Δ=+16.95 pp, Holm p=2.34375000E-2), `$REPLACE_darating` (n=36, Δ=+27.78 pp, Holm p=2.34375000E-2), `$REPLACE_sinusulat` (n=45, Δ=+22.22 pp, Holm p=2.34375000E-2), `$REPLACE_nagbibigay` (n=31, Δ=+29.03 pp, Holm p=3.51562500E-2).

## Interpretation for the defense

The result depends on the outcome being discussed. Normalized input has more exact final sentences in this synthetic challenge, while the direct condition has higher aggregate source-relative edit F0.5 and ERR. A full-sentence exact match is all-or-nothing; edit F0.5 measures matched correction edits relative to each condition's own source text. This experiment supports a measured comparison on the frozen synthetic data, not a claim that normalization always helps or harms Filipino GEC.

## Limitations

PRELIMINARY_SYNTHETIC_ONLY; not final TEST_v2. The challenge distribution is synthetic and balanced across three generated noise types. Many gold tags have sparse support; tag incidence groups overlap for multi-tag rows. Final corrected strings do not retain predicted label sequences, so true token-level per-tag P/R/F0.5 is unavailable. Significance and effect size are reported separately.
