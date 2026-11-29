# Metric semantics and apples-to-apples audit

**PRELIMINARY_SYNTHETIC_ONLY; not final TEST_v2.** The completed inference artifacts were previously validated at 8,199 rows with zero failed rows. This audit reuses those final outputs.

## Traced semantics of existing reported rows

Source/prediction/target below are the actual fields passed to the scorer. Counts use `filly_gec.evaluation.edit_metrics.final_output_edit_counts` on each paired sentence; corpus totals sum those row-wise edit-multiset counts.

| Existing row | Source field | Prediction field | Target field | TP / FP / FN | E_before | E_after | P / R / F0.5 / ERR | Exact result |
|---|---|---|---|---:|---:|---:|---:|---:|
| FILLY end-to-end | `non_normalized_input` | `normalized_gec_output` | `grammar_target` | 11615/7705/4894 | 16509 | 11244 | 60.11904761904761% / 70.35556363195833% / 61.92090756911791% / 31.891695438851535% | 2136 |
| Normalized input → GEC | `normalizer_output` | `normalized_gec_output` | `grammar_target` | 6373/881/11129 | 17502 | 11244 | 87.85497656465398% / 36.41298137355731% / 68.50036544993337% / 35.75591360987316% | 2136 |
| Non-normalized input → GEC | `non_normalized_input` | `non_normalized_gec_output` | `grammar_target` | 6389/832/10120 | 16509 | 10244 | 88.47805013156072% / 38.70010297413532% / 70.37428678430595% / 37.94899751650615% | 0 |
| Normalizer | `non_normalized_input` | `normalizer_output` | `normalized_reference` | 5261/6879/2938 | 8199 | 9254 | 43.336079077429986% / 64.1663617514331% / 46.34507302806604% / -12.86742285644591% | N/A (not reported) |

TP is the intersection of the gold edit multiset (source→target) and the predicted edit multiset (source→prediction). FP is a predicted edit absent from the gold multiset; FN is a gold edit absent from the predicted multiset. Edits are extracted with the project's deterministic tokenized minimum-edit alignment.

For each row, E_before is the count of gold source→target edits. E_after is the count of remaining edits from final prediction→target. ERR is 100×(E_before−E_after)/E_before. Sentence exactness is literal final prediction string equality with the stated target; no target normalization beyond the frozen stored target is applied.

## Is the previous normalized-versus-non-normalized table apples-to-apples?

**NO, if the 68.50% normalized GEC F0.5 row is compared with the 70.37% non-normalized GEC F0.5 row as a pipeline effect.** The normalized component row scores from `normalizer_output`; the direct row scores from `non_normalized_input`. Their source-relative gold edit sets and E_before differ.

The prior `FILLY end-to-end` row is correctly computed from `non_normalized_input` to `normalized_gec_output` against `grammar_target`. The prior `Non-normalized input → GEC` row is correctly computed from the same `non_normalized_input` to `non_normalized_gec_output` against `grammar_target`. These two rows form the intended common-source comparison; the revised tables report it directly.

## Common-source scoring contract

Both branches use source `non_normalized_input` and target `grammar_target`, keyed by the same 8,199 `sample_id`s. GEC-only predicts from `non_normalized_gec_output`; Normalizer→GEC predicts from `normalized_gec_output`. The final prediction is the only changing field passed to the common-source scorer. The GEC component receives `normalizer_output` in the normalized branch, and `normalized_reference` is not used as a model input or common-source target.

The two final output strings differ on 6,912 of 8,199 rows. GEC-only sentence exactness is 0/8,199 because a direct comparison found no `non_normalized_gec_output == grammar_target` row; this is the observed exact-match count, not an assumed artifact failure.

Both common-source branches have the same E_before, the count of gold edits from original noisy input to grammar target. The branch-specific E_after values count remaining edits from each final output to that same target.

F0.5 uses the canonical project scorer with β=0.5: (1+β²)PR/(β²P+R). Precision is TP/(TP+FP); recall is TP/(TP+FN).
