# Independent recomputation review

**Verdict: VALID for the core evaluation scores, statistical results, and corrected reporting artifacts listed below.** This was an independent, read-only audit of the prepared results. No model inference, Candidate D normalization, or scoring artifacts were rerun or changed. This review record is the only file created by this audit task.

## Provenance checked

The independently hashed inputs match the validated provenance gate:

- Gold: `fd3f72cb8bec6c4b05aa190ff9d548165bface1714051af6493150aaf8166176` (9,099 rows).
- Gold-free inference input: `0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35` (18,198 rows; `inference_id`, `sample_id`, `condition`, `model_input`).
- Predictions: `8a6b70923f63c581cc0c547eddd1f9757a334073763a51b5dfaa4404a7d07b77` (18,198 rows).
- Prediction manifest: `027ae5959fd91d3c7b90df4d229998289fc05dbc7b35ebe24623610bf0c1892b`.
- Stage 3 checkpoint: `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`.
- Model revision: `acb6b204dfb1afdd7476eae5da234cbcf8899846`; encoder manifest: `880430de8db2a00b899ddb569370b5792834684f64d41987428a0b09c82f3bde`.
- Scorer manifest identifies Candidate D (`candidate_D_maximal_curated_one_total_per_sentence`).

## Independent score recomputation

I joined raw gold, inference, and prediction rows by their stable IDs, then recomputed runtime and common-source metrics using the original non-optimized scorer and the pinned Stage 3 alignment/edit-scoring code. All 18,198 rows matched `row_level_condition_scores.parquet` for TP, FP, FN, E_before, E_after, precision, recall, F0.5, ERR, sentence exactness, and gold/prediction alignment statuses. The 9,099 paired rows also matched both NORM and RAW common-source fields.

Independent exact-edit grouping matched the original reference implementation, the optimized implementation, and stored values for the registered tag and family metrics. Results cover 468 unique tag keys and 120 unique family keys. The grouped metrics use the same sample, source token index/span, and label identity; family scoring excludes outside-ontology labels. F0.5 follows `1.25*TP / (1.25*TP + 0.25*FN + FP)`. ERR is `100*(E_before-E_after)/E_before`, undefined when E_before is zero.

## Trace integrity

For every prediction, the serialized native/applied tag arrays matched the flattened token traces in the iteration trace, and `iteration_count` matched the trace length. Independently counted summaries matched: 9,099 samples and iteration records in each condition; NORM had 249,162 native and applied token records, and RAW had 249,134 of each. These checks validate the stored traces and scorer joins; they do not independently establish model behavior beyond those artifacts.

## Statistical results

I independently recalculated the 12 paired t tests (four metrics across the synthetic, manual, and pooled strata) and the 18 classic one-way ANOVA and Kruskal-Wallis results (three metrics, two conditions, three strata). Complete-pair/group supports, t/F statistics, and p-values match `statistics_work/final/statistical_analysis.json` within floating-point tolerance. The paired t tests omit undefined metric pairs rather than imputing zero. Source-code review confirms the Welch, Brown-Forsythe/Levene, distribution, and normality diagnostic implementations; those diagnostics were not independently recomputed in this audit.

## Corrected reporting artifacts

The additive corrected files were checked against the underlying scored rows and manifests:

- `corrected_tag_coverage.csv` (14 rows; SHA-256 `ab42b64af922c6f045f4413de5dad1033c073767125402e7a17b1d178234c9a8`). Its fallback counts match the explicit deterministic-fallback traces; unregistered totals equal fallback plus non-fallback counts. This fixes the original coverage file's mislabeling of all unregistered edits as fallback edits.
- `table_05_corrected.csv` (12 rows; SHA-256 `c2b9b3c66e37cc12b0818b735c0cec91858ff7b19ff66959a435588922113351`). Precision, recall, and F0.5 deltas are converted from proportions to percentage points; ERR deltas were already percentage points. All NORM/RAW component values and deltas match aggregate metrics.
- `registered_tag_metrics_final.csv` (468 rows; SHA-256 `dbe4e0d7fb2069448d8fc6423f9ecafc017dfdc3e3a6413300de798832a1c104`), `gec_family_metrics_final.csv` (120 rows; SHA-256 `018b214d817126fa0fbba6389056f3d34511fc86d7bd6cd7097513e10182a21e`), `full_label_metrics_final.csv` (24,252 rows; SHA-256 `cfeb158d429eeabf736574a11e5bb83c87f4012eddf451130c8affafb92847d1`), and `fallback_label_metrics_final.csv` (23,472 rows; SHA-256 `6d81d02605b08a073964a58c5685d1d11e0f09e9f599a072d1b669a46756ab6a`). All rows match the source files after removing only identical `POOLED_COMBINED` duplicates. The deduplication manifest records each source/output hash and removed-row count.

The incidence column counts distinct eligible sample IDs, not edits. For example, ABBREVIATION/NORM `$DELETE` has 435 gold edits across 401 sentences. All 468 final registered-tag rows were independently checked against row-level edit traces, with no duplicate `(group, condition, dimension, label)` keys.

## Preserved output caveats

The original `score_outputs` files and `statistics_work/final/table_05.csv` remain preserved and unchanged. The original per-tag/family/full-label files contain identical pooled rows repeated three times because their grouping dimension is not represented in the output key; downstream reports should use the deduplicated final files and should not sum pooled rows with component strata. The original `per_tag_coverage.csv` and Table 5 also retain the two identified reporting defects; use the corrected sidecars above. These reporting corrections do not change TP/FP/FN, inference rows, model outputs, normalization, or scoring semantics.

No test suite was run as part of this read-only audit. The verdict is based on the independent raw-row, grouped-metric, trace, statistical, and corrected-artifact checks described above.