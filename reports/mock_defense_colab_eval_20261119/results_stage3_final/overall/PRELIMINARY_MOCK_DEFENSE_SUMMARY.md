# PRELIMINARY MOCK DEFENSE SUMMARY

**PRELIMINARY_SYNTHETIC_ONLY; not final TEST_v2.** This report uses the frozen 8,199-row controlled synthetic challenge.

**Stage 3 identity:** run `stage3_train_v2_20261123T054508Z_6c3a645b`, selected epoch 2, checkpoint SHA-256 `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`, model revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`. Inference status was verified from the matching manifest. The challenge was not used for checkpoint selection.

## SOP 1: Overall FILLY performance

FILLY end-to-end (non-normalized input → normalizer → GEC; output scored against `grammar_target`): Precision 60.12%, Recall 70.36%, F0.5 61.92%, ERR 31.89%. Sentence exact rate: 26.05% (2136/8199).

## SOP 2: GEC by input condition

Normalized input → GEC: Precision 87.85%, Recall 36.41%, F0.5 68.50%, ERR 35.76%; exact 26.05% (2136/8199).
Non-normalized input → GEC: Precision 88.48%, Recall 38.70%, F0.5 70.37%, ERR 37.95%; exact 0.00% (0/8199).
Normalized minus non-normalized deltas: Precision -0.62 pp; Recall -2.29 pp; F0.5 -1.87 pp; ERR -2.19 pp; sentence exact +26.05 pp.

Edit precision, recall, F0.5, and ERR use each condition's own input as the source. The normalized condition's gold edits are `normalizer_output → grammar_target`; the direct condition's are `non_normalized_input → grammar_target`. Their source-relative gold edit baselines differ. Sentence exactness uses the same target for both conditions and is a common all-or-nothing outcome.

## SOP 3: Paired statistical result

For sentence exactness, there are 2136 normalized-only exact outcomes and 0 raw-only exact outcomes; ties=6063. Two-sided exact McNemar p=1.99967426E-643; this paired synthetic sample favors Normalized input → GEC.
For corpus F0.5, the observed delta is -1.87 pp and the paired row-bootstrap 95% CI is [-2.36, -1.39] pp. The code's condition-swap p-value is not used as primary evidence because swapping condition-specific edit count vectors assumes exchangeability despite different source-relative gold edit baselines.
The existing paired t-test on per-sentence residual source-relative edit counts found normalized minus raw mean difference +0.1220 edits per sentence (t=9.265037910559334, df=8198, p=2.4502836609688124e-20). Positive means the normalized condition retained more residual edits per sentence on average. This is a separate outcome from sentence exactness and corpus F0.5.

## Noise-type results

See `mock_defense_noise_type_metrics.csv` for edit metrics and paired exact tests. On edit F0.5, Slang is the only category with a positive normalization delta; Abbreviation has the largest negative delta, followed by Spelling Variation. Sentence-exact rates favor normalized input in all three categories; these outcomes should be interpreted separately because the metrics measure different things.

## Per-tag results

The scorer reports gold-tag-grouped sentence exactness for 590 tag groups. 29 of 37 support-eligible groups (n≥30) have Holm-adjusted exact McNemar p<0.05. See `mock_defense_per_tag_summary.md` and `mock_defense_tag_rankings.csv` for supported ranks and effects. These are not token-level per-tag P/R/F0.5.

## Limits

The challenge is synthetic and balanced across three generated noise types; results do not establish real-world generalization. Many gold tags have sparse support; multi-tag incidence groups overlap. Final-text outputs do not preserve predicted label sequences. Final TEST_v2 has not been evaluated here.
