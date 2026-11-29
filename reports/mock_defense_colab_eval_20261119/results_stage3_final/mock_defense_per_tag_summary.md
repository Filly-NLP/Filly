# Gold-tag grouped sentence-exact results

**Scope: PRELIMINARY_SYNTHETIC_ONLY; this is not final TEST_v2.** The 8,199 paired examples are synthetic. These are sentence exact rates grouped by gold `expected_gec_tags_json`; they are not token-label precision, recall, or F0.5.

Conditions: **Normalized input → GEC** uses stored `normalizer_output`; **Non-normalized input → GEC** uses `non_normalized_input`. Both exact outcomes compare with `grammar_target`; `normalized_reference` is reference/scoring-only. Multi-tag examples count once in each tag group, so group supports overlap. Groups with support <30 are descriptive only.

## Noise categories

| Category | Support | Normalized exact | Non-normalized exact | Delta |
|---|---|---|---|---|
| Slang | 2733 | 36.59% | 0.00% | +36.59 pp |
| Abbreviation | 2733 | 19.06% | 0.00% | +19.06 pp |
| Spelling Variation | 2733 | 22.50% | 0.00% | +22.50 pp |

## Top adequately supported improvements

| Rank | Gold tag | Support | Normalized exact | Non-normalized exact | Delta |
|---|---|---|---|---|---|
| 1 | `$REPLACE_naniniwala` | 33 | 51.52% | 0.00% | +51.52 pp |
| 2 | `$ADD_PUNC_QMARK` | 82 | 46.34% | 0.00% | +46.34 pp |
| 3 | `$REPLACE_lalaki` | 150 | 44.67% | 0.00% | +44.67 pp |
| 4 | `$TRANSFORM_CASE_CAPITAL` | 437 | 37.53% | 0.00% | +37.53 pp |
| 5 | `$REPLACE_raw` | 153 | 34.64% | 0.00% | +34.64 pp |

## Adequately supported regressions

No adequately supported tag group regressed in sentence exact rate (support ≥30).

## Highest normalized exact rates (support ≥30)

| Rank | Gold tag | Support | Normalized exact | Non-normalized exact | Delta |
|---|---|---|---|---|---|
| 1 | `$REPLACE_naniniwala` | 33 | 51.52% | 0.00% | +51.52 pp |
| 2 | `$ADD_PUNC_QMARK` | 82 | 46.34% | 0.00% | +46.34 pp |
| 3 | `$REPLACE_lalaki` | 150 | 44.67% | 0.00% | +44.67 pp |
| 4 | `$TRANSFORM_CASE_CAPITAL` | 437 | 37.53% | 0.00% | +37.53 pp |
| 5 | `$REPLACE_raw` | 153 | 34.64% | 0.00% | +34.64 pp |

## Lowest normalized exact rates (support ≥30)

| Rank | Gold tag | Support | Normalized exact | Non-normalized exact | Delta |
|---|---|---|---|---|---|
| 1 | `$REPLACE_lumabas` | 31 | 6.45% | 0.00% | +6.45 pp |
| 2 | `$APPEND_at` | 32 | 9.38% | 0.00% | +9.38 pp |
| 3 | `$REPLACE_nakita` | 51 | 11.76% | 0.00% | +11.76 pp |
| 4 | `$APPEND_sa` | 65 | 12.31% | 0.00% | +12.31 pp |
| 5 | `$REPLACE_makikita` | 161 | 12.42% | 0.00% | +12.42 pp |

## Large observed effects with insufficient support

| Rank | Gold tag | Support | Normalized exact | Non-normalized exact | Delta |
|---|---|---|---|---|---|
| 1 | `$REPLACE_manganganak` | 2 | 100.00% | 0.00% | +100.00 pp |
| 2 | `$REPLACE_maniniwala` | 2 | 100.00% | 0.00% | +100.00 pp |
| 3 | `$REPLACE_inorder` | 1 | 100.00% | 0.00% | +100.00 pp |
| 4 | `$REPLACE_isasali` | 1 | 100.00% | 0.00% | +100.00 pp |
| 5 | `$REPLACE_nagpagupit` | 1 | 100.00% | 0.00% | +100.00 pp |

All rows in the preceding section have support <30; their rates are unstable and descriptive only. They are not definitive winners or losers.

## Holm-significant paired tag groups (n=37 eligible tests)

The test is a two-sided exact McNemar/binomial test on discordant paired sentence-exact outcomes, with Holm correction across all 37 groups with support ≥30. Ties are excluded from the discordant count. P-values use decimal scientific notation so extremely small values are never rounded to zero.

| Gold tag | Support | Normalized exact | Non-normalized exact | Delta | Holm p | Direction |
|---|---|---|---|---|---|---|
| `$REPLACE_niya` | 549 | 32.79% | 0.00% | +32.79 pp | 4.82872531E-53 | Normalization higher |
| `$TRANSFORM_CASE_CAPITAL` | 437 | 37.53% | 0.00% | +37.53 pp | 3.07902495E-48 | Normalization higher |
| `$TRANSFORM_CASE_LOWER` | 403 | 32.51% | 0.00% | +32.51 pp | 2.57139389E-38 | Normalization higher |
| `$REPLACE_ng` | 395 | 32.15% | 0.00% | +32.15 pp | 3.99668079E-37 | Normalization higher |
| `$REPLACE_siya` | 411 | 30.41% | 0.00% | +30.41 pp | 1.55165254E-36 | Normalization higher |
| `$REPLACE_rin` | 376 | 31.65% | 0.00% | +31.65 pp | 9.62964972E-35 | Normalization higher |
| `$ADD_PUNC_PERIOD` | 317 | 34.07% | 0.00% | +34.07 pp | 1.91052250E-31 | Normalization higher |
| `$DELETE` | 480 | 22.50% | 0.00% | +22.50 pp | 1.91052250E-31 | Normalization higher |
| `$REPLACE_nang` | 257 | 27.63% | 0.00% | +27.63 pp | 2.45639555E-20 | Normalization higher |
| `$REPLACE_lalaki` | 150 | 44.67% | 0.00% | +44.67 pp | 3.79470760E-19 | Normalization higher |
| `$REPLACE_nila` | 200 | 29.50% | 0.00% | +29.50 pp | 9.36750677E-17 | Normalization higher |
| `$REPLACE_raw` | 153 | 34.64% | 0.00% | +34.64 pp | 5.77315973E-15 | Normalization higher |
| `$REPLACE_sila` | 168 | 29.76% | 0.00% | +29.76 pp | 4.44089210E-14 | Normalization higher |
| `$REPLACE_daw` | 136 | 30.88% | 0.00% | +30.88 pp | 1.09139364E-11 | Normalization higher |
| `$ADD_PUNC_QMARK` | 82 | 46.34% | 0.00% | +46.34 pp | 1.67347025E-10 | Normalization higher |
| `$REPLACE_nakikita` | 115 | 30.43% | 0.00% | +30.43 pp | 1.28056854E-9 | Normalization higher |
| `$REPLACE_din` | 136 | 21.32% | 0.00% | +21.32 pp | 7.82310963E-8 | Normalization higher |
| `$TRANSFORM_SPLIT_SPACE@pa%20rin` | 83 | 32.53% | 0.00% | +32.53 pp | 2.98023224E-7 | Normalization higher |
| `$REPLACE_makikita` | 161 | 12.42% | 0.00% | +12.42 pp | 3.62396240E-5 | Normalization higher |
| `$REPLACE_naniniwala` | 33 | 51.52% | 0.00% | +51.52 pp | 2.74658203E-4 | Normalization higher |
| `$REPLACE_sinabi` | 100 | 17.00% | 0.00% | +17.00 pp | 2.74658203E-4 | Normalization higher |
| `$REPLACE_sinasabi` | 65 | 21.54% | 0.00% | +21.54 pp | 1.95312500E-3 | Normalization higher |
| `$CHANGE_PUNC_QMARK` | 53 | 22.64% | 0.00% | +22.64 pp | 7.32421875E-3 | Normalization higher |
| `$ADD_PUNC_EMARK` | 69 | 15.94% | 0.00% | +15.94 pp | 1.36718750E-2 | Normalization higher |
| `$APPEND_ang` | 62 | 17.74% | 0.00% | +17.74 pp | 1.36718750E-2 | Normalization higher |
| `$APPEND_ng` | 59 | 16.95% | 0.00% | +16.95 pp | 2.34375000E-2 | Normalization higher |
| `$REPLACE_darating` | 36 | 27.78% | 0.00% | +27.78 pp | 2.34375000E-2 | Normalization higher |
| `$REPLACE_sinusulat` | 45 | 22.22% | 0.00% | +22.22 pp | 2.34375000E-2 | Normalization higher |
| `$REPLACE_nagbibigay` | 31 | 29.03% | 0.00% | +29.03 pp | 3.51562500E-2 | Normalization higher |

## Metric and inference limits

The final-text inference artifact does not store predicted native tag sequences. Therefore these are gold-tag-grouped sentence exact rates, not per-tag token-label P/R/F0.5. Tag incidence groups overlap because some examples carry multiple gold tags. The result describes this controlled synthetic challenge and does not establish performance on natural Filipino text.
