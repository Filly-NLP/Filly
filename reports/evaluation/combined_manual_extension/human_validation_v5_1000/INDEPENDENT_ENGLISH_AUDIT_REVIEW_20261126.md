# Independent English eligibility review of the original 1,000-row sample

Review date: 2026-11-26. This review concerns the pre-repair workbook and is historical evidence. It must not be used as the final repaired-sample clearance.

## Materials and scope

The prior full-row audit is `ANTIGRAVITY_HUMAN_VALIDATION_ENGLISH_AUDIT.csv` (1,000 rows; SHA-256 `e8185db1660b144bca8e065ee562bcfa2d984e54e6e4a99597bdeb63412a9c8e`). Its corresponding adversarial report is `ANTIGRAVITY_HUMAN_VALIDATION_FINAL_REVIEW.md` (SHA-256 `f3407f60e720de3a308f2d2d43bdeec25b5f660aab11829a24eff4208108e22f`). The original sample workbook in this audit snapshot has SHA-256 `32200907035b037df6fa6e990686280301d51a95900c06120fc764cf1f4b387e`; the audit sidecar has SHA-256 `4d783cc806a4354c6ff0354cc923bd93f6a47f3a87e432732be00d460666bbe7`.

The Antigravity CSV contains a raw-sentence row and token counts, a literal English lexical ratio, a proper-name-adjusted ratio, and a classification for every sample row. I independently read the `Raw Sentence` values for all 1,000 rows in ten sequential batches (HV5-0001–0100, 0101–0200, ..., 0901–1000), assessing each sentence for whether ordinary English lexical content exceeds half after setting aside names and titles. I used the prior audit as a cross-check after the direct read; its classifications did not substitute for reading the other rows. I did not create a second token-by-token annotation for all 1,000 sentences, so I do not present this review as an independently recomputed exact ratio for every row. The exact per-row counts below are the prior audit's counts, while the finding that the six marked sentences are clear violations and that no additional clear violation surfaced is my independent linguistic judgment from the full raw-text pass.

The audit compares two ratios: English lexical tokens divided by lexical tokens after excluding punctuation, pure numbers, URLs and emoji; and English lexical tokens divided by the lexical-token denominator after excluding personal names, organization/agency names, titles and platform names. The second measure is the appropriate check for the manuscript's `more than 50% English` rule when named entities inflate literal counts. Proper names were not counted as ordinary English words unless used lexically.

## Findings on the original workbook

The prior full-row audit classified 993 rows as under or equal to 50%, six as clearly over 50% after name adjustment, and one as literal-only borderline. In my direct read of all 1,000 raw sentences, I independently identified the same six clear violations and found no additional clear >50% case. I also examined the prior audit's highest-scoring non-violation examples and the most mixed Taglish rows while reading the full set. The six clear violations are:

| Validation row | Sample ID | Literal ratio | Name-adjusted ratio | Independent assessment |
|---|---|---:|---:|---|
| HV5-0565 | FILLY-SYN-06185 | 19/26 (73.1%) | 19/26 (73.1%) | Clear violation; ordinary English clause dominates. |
| HV5-0930 | FILLY-SYN-07107 | 7/10 (70.0%) | 7/10 (70.0%) | Clear violation; English clause dominates. |
| HV5-0084 | FILLY-SYN-05493 | 15/23 (65.2%) | 15/23 (65.2%) | Clear violation; ordinary English clause dominates. |
| HV5-0208 | FILLY-SYN-05877 | 16/25 (64.0%) | 16/25 (64.0%) | Clear violation; English wedding wishes and clauses dominate. |
| HV5-0680 | FILLY-SYN-05844 | 17/31 (54.8%) | 17/28 (60.7%) | Clear violation; quoted English report text is ordinary English. |
| HV5-0620 | FILLY-SYN-05989 | 18/33 (54.5%) | 18/33 (54.5%) | Clear violation; multiple English clauses exceed half. |

`HV5-0301`, sample `FILLY-SYN-02508`, is a borderline case only under a literal English-looking-token count. The prior audit counts 13/24 (54.2%) literally but 2/9 (22.2%) after excluding 15 named-entity/title tokens. My direct read agrees that the apparent excess comes from names and institutional titles; the phrase “price monitoring” is ordinary English, but this is not a clear >50% ordinary-English sentence. This row should remain eligible unless a reviewer finds different evidence.

The highest-scoring non-violation identified in the prior audit is `HV5-0867` / `FILLY-SYN-05422`, 6/17 (35.3%). It contains “The only time ... was ... best friends,” but the rest is Filipino. Other notable mixed rows I inspected include HV5-0225 (roughly 13 English words in 31 tokens), HV5-0618 (technical rail vocabulary, roughly 10 in 30), and HV5-0739 (roughly 6 in 16). These are rough manual estimates, included only to show why they warranted attention; they are below 50% and are not independent lexicon-based exact counts. No additional clear violation surfaced in the full independent read.

## Replacement checks

I separately checked the six final replacement candidates against the same basic token convention: lexical word tokens, punctuation stripped, pure numbers omitted, named entities retained in the literal denominator and removed from the name-adjusted denominator. Hyphenated compounds count as one token; Filipino-affixed hybrids such as `Nag-share` are treated as Filipino. These are manual linguistic counts, not model-generated classifications. The final audit sidecar `INDEPENDENT_ENGLISH_AUDIT_FINAL_20261126.csv` combines the 994 retained original rows with these six replacement rows. The prior audit's exact counts are carried forward for retained originals; the six new rows have independent manual token counts.

| Replacement sample | Raw-sentence assessment | Literal ratio | Name-adjusted ratio | Notes |
|---|---|---:|---:|---|
| `FILLY-SYN-06582` | Under 50% | 7/25 (28.0%) | 7/25 (28.0%) | Counts nurse, pressure, successful, Filipino, artists, and, personalities. |
| `FILLY-SYN-04445` | Under 50% | 3/28 (10.7%) | 3/27 (11.1%) | Counts ferry, tickets, cash; removes Tulfo from adjusted denominator. |
| `FILLY-SYN-04399` | Under 50% | 3/33 (9.1%) | 3/28 (10.7%) | Counts page, TV, host; treats Nag-share and nagla-laptop as Filipino-affixed forms; removes personal/platform names from adjusted denominator. |
| `FILLY-SYN-03120` | Under 50% | 1/23 (4.3%) | 1/21 (4.8%) | Counts `tips`; removes Neri Miranda (two name tokens). |
| `FILLY-SYN-05481` | Under 50% | 1/30 (3.3%) | 1/29 (3.4%) | Conservatively counts `motor`; removes Raul. |
| `FILLY-SYN-07197` | Under 50% | 2/10 (20.0%) | 2/10 (20.0%) | Counts `legal`, `personal`; `i2` is Filipino `ito`. |

The final row mapping is: HV5-0084 / `FILLY-SYN-05493` → `FILLY-SYN-03120`; HV5-0208 / `FILLY-SYN-05877` → `FILLY-SYN-06582`; HV5-0565 / `FILLY-SYN-06185` → `FILLY-SYN-04445`; HV5-0620 / `FILLY-SYN-05989` → `FILLY-SYN-04399`; HV5-0680 / `FILLY-SYN-05844` → `FILLY-SYN-05481`; HV5-0930 / `FILLY-SYN-07107` → `FILLY-SYN-07197`.

For the reconstructed 1,000-row composition represented in the sidecar, the 994 retained original rows include the one prior literal-only borderline row; the six removed clear violations are replaced by the six under-threshold rows above. Totals are 999 `UNDER_OR_EQUAL_50_ENGLISH`, 1 `BORDERLINE_OVER_50_LITERAL_ONLY`, and 0 `CLEAR_OVER_50_ENGLISH`. This final count combines the prior full-row counts for 994 retained rows with independent manual counts for six replacements; the full raw-text pass found no additional clear violation among the original 1,000.

## Conclusion and limit

The original sample had six clear `>50% ordinary English` violations and one proper-name-inflated literal-only borderline case. My independent full-text pass found no additional clear violation beyond those six. The six final replacements are individually below 50% under the stated manual count convention. English-language eligibility verdict for the specified 994-original + six-replacement composition: **PASS** (0 clear violations; 1 retained borderline). The verdict covers raw-sentence language only; it does not verify the rebuilt workbook's row mapping or other package structure.
