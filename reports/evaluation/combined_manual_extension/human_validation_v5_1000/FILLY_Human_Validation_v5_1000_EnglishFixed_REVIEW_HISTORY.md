# English eligibility repair history (EnglishFixed-v1)

**Package state:** versioned repair artifacts built; sample repair and workbook structure passed independent review; adversarial package review remains pending. This record does not represent the final validation audit.

## Scope

The versioned package replaces six clear English-eligibility violations while retaining their six `HV5` validation slots. It leaves all other 994 original sample IDs unchanged. Source is restricted to the existing frozen eligible synthetic population. No FILLY output, model result, prediction, or GEC run was regenerated or used for selection.

Historical workbook, audit files, exclusions, reports, and manifest remain unchanged. The new workbook preserves the original two-sheet review layout, seven columns, blank reviewer fields, and validation instructions. Artifact-tool readback and independent workbook inspection confirmed 1,000 data rows and data equality with the repaired audit.

## Final replacements

| Removed sample | Slot | Replacement | Removed → replacement lexical tokens | Adjusted English | Exact-match preservation |
| --- | --- | --- | ---: | ---: | --- |
| `FILLY-SYN-05493` | `HV5-0084` | `FILLY-SYN-03120` | 23 → 23 | 1/21 = 4.8% | source, noise, exact family set, full ordered tags |
| `FILLY-SYN-05877` | `HV5-0208` | `FILLY-SYN-06582` | 25 → 25 | 7/25 = 28.0% | source, noise, exact family set, full ordered tags |
| `FILLY-SYN-06185` | `HV5-0565` | `FILLY-SYN-00662` | 26 → 30 | 3/28 = 10.7% | source, noise, exact family set, full ordered tags |
| `FILLY-SYN-05989` | `HV5-0620` | `FILLY-SYN-04399` | 33 → 33 | 3/28 = 10.7% | source, noise, exact family set, full ordered tags |
| `FILLY-SYN-05844` | `HV5-0680` | `FILLY-SYN-04971` | 31 → 31 | 6/28 = 21.4% | source, noise, exact family set, full ordered tags |
| `FILLY-SYN-07107` | `HV5-0930` | `FILLY-SYN-07197` | 10 → 10 | 2/10 = 20.0% | source, noise, exact family set, full ordered tags |

Token length follows the independent language-audit convention: remove URLs, strip punctuation, omit pure numerals, and count hyphenated compounds as one lexical token. Among unused candidates meeting the exact source/noise/family/full ordered tag stratum, the builder minimizes absolute lexical-token-count difference, then chooses the lowest `SHA-256(sample_id + salt)` rank. It does not use FILLY output or model-performance information. Each final replacement has candidate-pool rank 1 after these constraints.

## Duplicate screening corrections

Independent raw-text similarity screening rejected `FILLY-SYN-04445` because it was an obvious near-duplicate of retained `FILLY-SYN-01308` (normalized character similarity 0.973). It was removed from the eligible ranking pool; `FILLY-SYN-00662` was selected as the lowest-hash candidate at the next-nearest eligible length difference (4 tokens), ahead of `FILLY-SYN-05537`. The selected `FILLY-SYN-00662` has a maximum similarity of 0.469 to retained rows.

A corrected lexical tokenizer established that `FILLY-SYN-04971` has 31 lexical tokens, matching removed `FILLY-SYN-05844`; it therefore replaces the earlier provisional `FILLY-SYN-05481` selection (30 tokens). `FILLY-SYN-04971` has a maximum normalized character similarity of 0.420 to retained `FILLY-SYN-03394`. All six final candidates have maximum similarity below 0.48 to retained raw sentences. Per-candidate values are in `FILLY_Human_Validation_v5_1000_EnglishFixed_Duplicate_Screen.csv`.

## Eligibility and distribution results

The regenerated full-sample English report records zero clear violations, one retained literal-only borderline row (`FILLY-SYN-02508`), and no manual-review cases. Adjusted English ratios for all six replacements are below 30%. Recomputed sample reports preserve source/noise/family/tag contributions because each replacement matches its removed row on those strata. The audit has 1,000 rows and unique IDs; 994 original IDs remain unchanged.

## Independent review record

The sample-repair review is recorded in `FILLY_Human_Validation_v5_1000_EnglishFixed_Independent_Review_20261126.md`. It confirms the final six candidates, language ratios, sample coverage and v5 source lineage. Workbook layout was separately checked through artifact-tool and the workbook reviewer.

## Corrected independent language record

The historical independent audit files `INDEPENDENT_ENGLISH_AUDIT_FINAL_20261126.csv` and `INDEPENDENT_ENGLISH_AUDIT_REVIEW_20261126.md` are preserved unchanged; their two replacement rows (04445 and 05481) are stale for EnglishFixed-v1. The corrected current-sample language CSV is `INDEPENDENT_ENGLISH_AUDIT_ENGLISHFIXED_20261126.csv`, with a row-level provenance field and an addendum at `INDEPENDENT_ENGLISH_AUDIT_ENGLISHFIXED_ADDENDUM_20261126.md`. It carries forward 994 retained rows and the four unchanged replacements, and documents independent manual rechecks for 00662 and 04971.

## Historical anchors

The superseded original workbook SHA-256 is `32200907035b037df6fa6e990686280301d51a95900c06120fc764cf1f4b387e`; the original audit parquet SHA-256 is `4d783cc806a4354c6ff0354cc923bd93f6a47f3a87e432732be00d460666bbe7`. The original exclusions file is also retained unchanged. See the versioned manifest and hash inventory for hashes of all package artifacts.
