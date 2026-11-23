# Preliminary mock-defense per-tag analysis

**Scope:** `PRELIMINARY_SYNTHETIC_ONLY`, frozen 8,199-row challenge. This analysis is not final `TEST_v2` and must not be interpreted as representative of natural Filipino grammar errors.

## Frozen challenge schema

The prepared artifact is `input/normalizer_outputs.parquet` (8,199 rows). `sample_id` and `canonical_test_row_id` are each unique across all rows. There are 2,733 rows in each `primary_noise_type`: `SLANG`, `ABBREVIATION`, and `SPELLING_VARIATION`. The artifact contains 6,528 Stage 2 and 1,671 Stage 3 parent rows.

Each row carries the source text (`non_normalized_input`), stored normalizer output (`normalizer_output`), normalized reference (`normalized_reference`), grammar target (`grammar_target`), and stable sample and parent IDs. There is no condition column in the challenge: the paired GEC conditions are represented by the two outputs in the inference receipt. `NORMALIZED_GEC` must consume `normalizer_output`; `NON_NORMALIZED_GEC` consumes `non_normalized_input`. `normalized_reference` is reference/scoring-only.

The challenge preserves three different tag concepts:

| Fields | Meaning | Observed support |
|---|---|---:|
| `primary_noise_type`, `secondary_noise_types` | Synthetic corruption category | Three primary categories, 2,733 each |
| `parent_geg_tag`, `parent_geg_tags_json` | Parent generation operation | Six exact values; `replace` 6,001, `case` 840, `add_punctuation` 481, `duplicate` 437, `append` 387, `change_punctuation` 53 |
| `parent_correction_tags_json` | Parent correction-label metadata | 36 distinct labels |
| `expected_gec_tags_json` | Gold correction labels derived by project GEC alignment | 590 distinct values; 42 rows contain multiple labels |
| `gold_gec_edits_json`, `gec_edit_spans_json`, `gec_edit_count` | Gold source/target edits and alignment spans | Available on the frozen rows; derivation is `project_gec_alignment` |

These fields are not interchangeable. A synthetic corruption category describes how the input was made; it is not a predicted GEC tag. Parent generation metadata is distinct from the gold GEC alignment labels.

## Existing scoring capability

Before the per-tag analysis addition, `scripts/evaluation/analyze_informal_mock_defense.py` already scored overall and by the three `primary_noise_type` groups. It compares paired `NORMALIZED_GEC` and `NON_NORMALIZED_GEC` outputs against the same `grammar_target`. It also calculates corpus edit metrics and has a paired bootstrap/condition-swap permutation for corpus F0.5, plus a paired t-test on per-sentence residual edit counts.

The old supplementary `supplementary_by_geg_tag.csv` and `supplementary_by_gec_tag.csv` aggregate source-relative row edit scores for rows carrying each metadata tag, with a support cutoff of 50. They do not compare predicted token labels with gold token labels. In particular, a row with multiple expected tags is included in each tag group, and the whole sentence's edit score is assigned to each group. Those tables therefore cannot be presented as exact-tag token-level precision, recall, or F0.5.

## Metric validity

The canonical `filly_gec.evaluation.edit_metrics.correction_tag_metrics` computes exact-label TP, FP, FN, precision, recall, and F0.5 when given aligned gold and predicted token-label sequences. The frozen inference output stores final corrected strings, not the predicted label sequence. Therefore canonical token-level per-label PRF cannot be recovered from the final inference Parquet alone. Do not infer it from sentence exact-match rates.

The canonical `final_output_edit_counts` scorer can compare source-to-reference and source-to-prediction edit multisets from text, yielding operational source-relative edit TP, FP, FN, precision, recall, and F0.5. These are edit-level measures without GEC label attribution. They remain valid for the full set and for disjoint synthetic-category strata, provided the source and target are stated explicitly.

Per-tag sentence exactness is also measurable: for each row, compare its condition output to `grammar_target`, then aggregate by gold tag incidence. The exact-tag view uses `expected_gec_tags_json`; each multi-tag row contributes once to each listed tag group, so group supports overlap and must not be summed as unique examples. This is a sentence-level outcome grouped by a gold tag, not label-level precision/recall.

## Validation and scoring CLI

The analysis script is separate from the earlier inference runner and does not execute inference.

Validate frozen structure before reserving GPU time:

```powershell
python scripts/evaluation/analyze_mock_defense_per_tag.py validate `
  --input reports/mock_defense_colab_eval_20261119/input/normalizer_outputs.parquet
```

After inference, score only when the matching inference receipt is present and matches the definitive Stage 3 model identity and the frozen prepared-input hash:

```powershell
python scripts/evaluation/analyze_mock_defense_per_tag.py score `
  --input reports/mock_defense_colab_eval_20261119/input/normalizer_outputs.parquet `
  --inference reports/mock_defense_colab_eval_20261119/mock_defense_inference_outputs_8199.parquet `
  --manifest reports/mock_defense_colab_eval_20261119/inference_manifest.json `
  --output-dir reports/mock_defense_colab_eval_20261119/per_tag_analysis
```

Validation checks the frozen row count and input digest, IDs, primary category counts, tag-field availability and support, and tag multiplicity. Scoring binds rows to stable IDs (not row order alone), validate output count and paired outputs, and reject a missing or mismatched receipt. The receipt must identify run `stage3_train_v2_20261123T054508Z_6c3a645b`, epoch 2, checkpoint SHA-256 `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`, 1,916 labels, vocabulary SHA-256 `bdd25157621dbefc05b1f312c297222f0a5291bf913f5139927b74e466f7e747`, and model revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`.

## Paired tag comparison and support

For each eligible tag-incidence group, sentence exactness is a paired binary outcome because the same challenge example is scored under both input conditions. McNemar's test is appropriate for discordant exact-match outcomes. Report support, exact counts/rates, absolute percentage-point difference (`NORMALIZED_GEC - NON_NORMALIZED_GEC`), raw p-value, and Holm-adjusted p-value across the eligible tag tests. Tags below 30 examples are descriptive only; they do not receive a significance claim. Report smaller supports and unstable rates visibly. The three primary synthetic categories have complete support and can also receive source-relative edit metrics and sentence-exact summaries.

No hypothesis test should be applied to a per-tag F0.5 difference as if it were a per-example binary outcome. Any inference about F0.5 would need a paired resampling method on the row pairs and a stated multiplicity plan.

## Interpretation limits

Report category-level edit PRF as source-relative edit-set metrics; report exact-tag sentence success as grouped sentence exactness. Never label the latter as token-label PRF. Keep low-support tags descriptive, identify the synthetic-only sampling design, and state that final `TEST_v2` remains separate.
