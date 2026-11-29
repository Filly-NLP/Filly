# Duplicate identity-repeat projection

This companion projection reads only the hash-verified production TRAIN/DEV Parquets. It does not align every row, open synthetic test, or alter data/splits.

Checkpoint Stage 3 views contain 235,200 TRAIN and 50,400 DEV rows. Synthetic-test rows read: no.

## Unique sentence counts

| View | Rows | Unique gold targets | Unique errorful sources | Identity KEEP rows | Unique identity sentences | `$DELETE` rows | Unique `$DELETE` sources | Unique `$DELETE` gold targets |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train_stage2 | 464,800 | 201,777 | 461,524 | 0 | 0 | 25,497 | 25,497 | 24,237 |
| train_stage3 | 235,200 | 171,630 | 115,974 | 119,000 | 119,000 | 6,374 | 6,374 | 6,289 |
| dev_stage2 | 99,600 | 43,219 | 98,887 | 0 | 0 | 5,458 | 5,458 | 5,169 |
| dev_stage3 | 50,400 | 36,914 | 24,846 | 25,500 | 25,500 | 1,364 | 1,364 | 1,345 |

Unique sentence keys use NFC normalization, collapsed whitespace, and casefolding. `$DELETE` counts are GEG row-level tags; unique GEC labels are a separate token-level concept.

## Identity KEEP rows with adjacent repeats

An adjacent repeat is two neighboring GEG whitespace tokens with equal punctuation-stripped cores after casefolding. The eligible subset has a repeated form in the 15 provisional GEG contexts and at least one interior, unprefixed/unaffixed token that `_duplicate` could select.

| View | Identity rows | Rows with adjacent equal cores | Core-repeat pair occurrences | Rows with literal equal token surfaces | Rows with eligible 15-context repeat | Eligible repeat pair occurrences |
|---|---:|---:|---:|---:|---:|---:|
| train_stage2 | 0 | 0 (0.000%) | 0 | 0 | 0 (0.000%) | 0 |
| train_stage3 | 119,000 | 1,046 (0.879%) | 1,123 | 769 | 225 (0.189%) | 225 |
| dev_stage2 | 0 | 0 (0.000%) | 0 | 0 | 0 (0.000%) | 0 |
| dev_stage3 | 25,500 | 199 (0.780%) | 209 | 149 | 37 (0.145%) | 37 |

Eligible repeated forms across identity rows: `ang` 75, `sa` 64, `na` 50, `ng` 24, `mga` 17, `at` 13, `si` 7, `ay` 4, `ni` 4, `nang` 2, `kung` 1, `para` 1

The separate overlap table in JSON gives exact identity sentence texts also used as `$DELETE` gold targets. These records have identity KEEP supervision and a duplicate-error target at the sentence level. This is token-pattern evidence only; it does not establish that the identity repetition is wrong or that a model deletion is a false positive. Review the selected examples before making a linguistic claim.

## GEG boundary positions

The main report's older position counters were based on alphabetic word spans. GEG `_duplicate` indexes whitespace-delimited tokens, including punctuation attached to tokens. The corrected counts below use GEG's `r'\S+'` tokenization and should be used when assessing the first/last-token exclusion.

| View | `$DELETE` rows | GEG initial | GEG interior | GEG final |
|---|---:|---:|---:|---:|
| train_stage2 | 25,497 | 0 | 25,497 | 0 |
| train_stage3 | 6,374 | 0 | 6,374 | 0 |
| dev_stage2 | 5,458 | 0 | 5,458 | 0 |
| dev_stage3 | 1,364 | 0 | 1,364 | 0 |

## Sampled review rows

`duplicate_data_identity_repeat_examples.csv` and `.json` contain 100 deterministic repeated-pair loci, including source IDs, the identity sentence, repeated form, literal surface match, and whether `_duplicate` has an eligible member position.

The model may face overlapping KEEP/DELETE signals for the same repeated form in different sentence contexts. The identity sentence and annotated correction need Filipino expert review before interpreting deletion behavior.
