# Duplicate word evaluator findings

## Finding

The stored `$DELETE` F0.5 of **0.954416** is a decoded correction-label score on a deterministic 75-row stratum from FILLY's frozen synthetic test set, not a full test-set or real-world score. The model's label precision is 0.971014 and recall is 0.893333. On the same rows, 69/75 final outputs exactly match TARGET; a read-only final-output edit rescore gives P=1.000, R=0.920, F0.5=0.982906. The F0.5 formula is correct. Its label-level definition has an ambiguity for repeated identical tokens, but that ambiguity penalizes two surface-correct outputs here; it does not explain the score being spuriously high. These results do not support “F0.5 is high because recall is actually around 30%.”

The historical `GEC_ALL_ERROR_TYPES_METRICS.csv` artifacts have N=0 and `NOT_EVALUATED`; their accompanying report says the full evaluation did not run. They are not the source of the 0.954416 result. The relevant historical result is in `GEC_SINGLE_PASS_ALL_TAG_METRICS.csv`, reproduced in `GEC_SINGLE_PASS_FINAL_EVALUATION.md`.

## Exact metric and category

The category is the GEG `$DELETE` / `duplicate_word` stratum. GEG creates the erroneous SOURCE by repeating an eligible function word; the GEC correction label is `$DELETE`. The single-pass per-tag F0.5 is produced by `correction_tag_metrics` over decoded gold and predicted labels at source-token positions, grouped by the row's primary generation tag. KEEP/KEEP positions do not count as edits. For each token, TP means the expected non-KEEP correction label is emitted at that same position; an incorrect non-KEEP label is FP, and a gold non-KEEP label that is not matched exactly is FN. A wrong-position delete of an otherwise identical adjacent word therefore contributes one FP and one FN even if the final string is exactly TARGET.

The repository computes P=TP/(TP+FP), R=TP/(TP+FN), and F0.5=1.25·P·R/(0.25·P+R), with zero when a denominator is zero. For the saved decoded-label counts, P=67/69=0.971014, R=67/75=0.893333, and F0.5=0.954416. An independent calculation matches the stored value.

The saved row and its raw prediction artifact show:

| View | N / gold deletes | TP | FP | FN | P | R | F0.5 | Final exact TARGET |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Decoded correction labels (stored) | 75 | 67 | 2 | 8 | 0.971014 | 0.893333 | 0.954416 | 69/75 |
| Raw argmax labels (stored supplementary view) | 75 | 72 | 5 | 3 | 0.935065 | 0.960000 | 0.939948 | Not the production decoded output |
| Final output edits, recomputed from the same 75 outputs | 75 | 69 | 0 | 6 | 1.000000 | 0.920000 | 0.982906 | 69/75 |

The decoded model emitted 69 `$DELETE` labels. Sixty-seven matched the chosen gold token positions. In two rows, it deleted the other of two identical adjacent tokens: `ay ay` and `at at`. The resulting strings exactly match TARGET, but the deterministic gold alignment assigns `$DELETE` to the first token in each pair while the model deletes the second. Those rows account for the two label FP and two of the eight label FN; the remaining six FN are unchanged SOURCE outputs. Thus the predicted operation count is 69, the exact-label TP count is 67, and the correct final-text count is 69.

For final-output edit scoring, `final_output_edit_counts` compares source-to-reference and source-to-prediction token-edit multisets. It uses a deterministic Levenshtein alignment with source positions. Its P1 counts are 69/0/6. This output view gives credit to both surface-equivalent deletions. The production multi-pass harness also scores each pass against the original SOURCE/TARGET, rather than comparing later-pass labels to labels on a changed input.

The saved artifacts contain no ERR field and the code does not define a category ERR. For clarity, this report derives a token-edit-distance reduction as `ERR = 1 - total_edits(prediction, TARGET) / total_edits(SOURCE, TARGET)`, where both edit counts use `final_output_edit_counts`' deterministic token alignment. This avoids treating a wrong replacement as two residual errors simply because it is one FP plus one FN in an edit-set comparison. The initial SOURCE-to-TARGET count is 75. ERR is 0.92 for the one-pass outputs. This is a new diagnostic definition, not a stored or thesis metric. Duplicate-specific deletion recall is also 69/75=0.92.

## Five-pass result on the same rows

The five-pass prediction artifact contains the same 75 pair IDs as the single-pass artifact; no inference was rerun. The per-pass rows below use the final-output edit scorer and the original SOURCE/TARGET. Every pass retains 69 correct duplicate deletions, with six misses. From pass 2 onward, six additional edits outside the duplicate correction make previously exact sentences differ from TARGET.

| Pass | Exact TARGET | Unchanged SOURCE | Other wrong outputs | TP | FP | FN | P | R | F0.5 | Residual edits to TARGET | Derived target-relative ERR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 69/75 | 6 | 0 | 69 | 0 | 6 | 1.000 | 0.920 | 0.982906 | 6 | 0.920 |
| 2 | 63/75 | 6 | 6 | 69 | 6 | 6 | 0.920 | 0.920 | 0.920000 | 12 | 0.840 |
| 3 | 63/75 | 6 | 6 | 69 | 6 | 6 | 0.920 | 0.920 | 0.920000 | 12 | 0.840 |
| 4 | 63/75 | 6 | 6 | 69 | 6 | 6 | 0.920 | 0.920 | 0.920000 | 12 | 0.840 |
| 5 | 63/75 | 6 | 6 | 69 | 6 | 6 | 0.920 | 0.920 | 0.920000 | 12 | 0.840 |

Residual edits to TARGET were independently counted as `total_edits(TARGET, pass_output)` with the same scorer. For duplicate-specific removal, recall stays at 0.920 across all five passes. Target-relative ERR falls to 0.840 after pass 1 because the later six extra edits leave 12 total token edits to TARGET: six missed duplicate deletions plus six collateral differences. This distinguishes retained duplicate correction from sentence-level multi-pass degradation.

## Tiny evaluator checks

I manually exercised both repository scorers with synthetic strings using the GEC environment Python executable. Results matched the expected counts:

| Case | Scorer result |
|---|---|
| One duplicate, prediction deletes it | TP=1, FP=0, FN=0 |
| One duplicate, prediction unchanged | TP=0, FP=0, FN=1 |
| One duplicate, prediction deletes both copies | TP=1, FP=1, FN=0 |
| Clean identity sentence, prediction deletes a legitimate word | TP=0, FP=1, FN=0 |
| Two distinct duplicate sites in one sentence, both fixed | TP=2, FP=0, FN=0 |
| Two distinct duplicate sites, neither fixed | TP=0, FP=0, FN=2 |
| Two sites, only one fixed | TP=1, FP=0, FN=1 |
| Three identical consecutive copies reduced to one | TP=2, FP=0, FN=0 |
| Three copies reduced only to two | TP=1, FP=0, FN=1 |
| Gold deletes the first of two identical adjacent tokens; prediction deletes the second | Label scorer: TP=0, FP=1, FN=1; output edit scorer: the identical final string matches TARGET |

These cases cover multiple edits in one sentence, partial correction, over-deletion, and identity false positives. The formula and output multiset matching behaved as implemented; no evaluator implementation bug was found. A focused regression test file now locks these cases and the distinction between equivalent token-label and final-output views. No historical metric or test set was changed.

## Current full-evaluation boundary and broader context

`all_error_type_eval.py` marks repeated-token inputs or targets as `unavailable_repeated_token_location` for its intended-edit score; sentence exact match is still counted separately. Its current checked-in all-type artifacts remain N=0 because that population run stopped before scoring. That explicit exclusion is appropriate for a location-sensitive edit claim, but means those artifacts cannot provide a full-test `$DELETE` edit P/R/F0.5.

The one-pass overall saved result is TP=3,055, FP=376, FN=675 for the 5,197-row stratified diagnostic sample (P=0.890411, R=0.819035, F0.5=0.875158). The weighted test estimate is TP=102,953.993, FP=11,387.420, FN=22,119.807 (P=0.900409, R=0.823146, F0.5=0.883817); sentence exact match is 4,444/5,197=85.51% in the sample and 84.18% weighted. These are not a full-test census.

The existing five-pass overall weighted output-edit F0.5 values are 0.889898, 0.859018, 0.858600, 0.858369, and 0.858600 for passes 1–5. This is consistent with the per-tag observation that later passes can preserve the intended deletion while damaging exact sentence recovery.

## Conclusion and scope

The scorer formulas are correct for their declared views. The decoded-label category F0.5 is high because that synthetic 75-row stratum has strong correction-label precision and recall; it is not concealing low recall in the stored sample. The label scorer does penalize two text-correct duplicate deletions because duplicate location is interchangeable in the surface string but fixed by a deterministic token alignment. Final-output scoring repairs that discrepancy for these rows. The five-pass artifact separately shows exact-match degradation from 92% at pass 1 to 84% at pass 5, while duplicate edit recall remains 92%.

This evaluator audit alone cannot explain why separate real-world manual cases corrected only about 3/10. The comparison is between a small deterministic sample of synthetic duplicate constructions and an uncharacterized manual sample. Data coverage, generator diversity, and domain differences remain investigation questions; this report makes no claim about their cause. No production code, historical result, or test set was modified.

## Evidence paths

- `Grammar-Error-Correction/src/filly_gec/evaluation/edit_metrics.py`: `_prf`, `correction_tag_metrics`, `_final_output_edit_sets`, `final_output_edit_counts`.
- `Filly/scripts/evaluation/score_stratified_single_pass.py`: per-row decoded/raw label scoring and tag aggregation.
- `Filly/reports/GEC_SINGLE_PASS_ALL_TAG_METRICS.csv`: saved `$DELETE` label counts and metrics.
- `Filly/reports/GEC_SINGLE_PASS_PREDICTIONS.csv`: row-level labels and final text used for the read-only rescore.
- `Filly/reports/GEC_FIVE_PASS_PREDICTIONS.csv` and `GEC_FIVE_PASS_TAG_METRICS.csv`: same 75 pair IDs and pass-by-pass sentence outputs.
- `Filly/reports/GEC_FIVE_PASS_ITERATION_METRICS.csv`: all-tag output-edit counts for each pass.
- `Filly/scripts/evaluation/all_error_type_eval.py`: current repeated-token metric reliability gate and full evaluation status.
