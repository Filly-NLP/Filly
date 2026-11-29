# FILLY combined evaluation report

**Quantitative results:** Final scored artifacts and stratified statistical outputs are provenance-validated. **Human linguistic validation remains pending.** These metrics measure edit agreement against supplied reference annotations; they do not establish expert-confirmed linguistic validity.

## Data and provenance

The evaluation contains 8,199 `PRELIMINARY_SYNTHETIC_TUNING` rows and 900 `FILLY_MANUAL_GEC_POSITIVE_EXTENSION` rows (9,099 pooled items), with matched NORM and RAW inference per item (18,198 rows). NORM applies Candidate D before GECToR; RAW bypasses normalization.

- Candidate: `candidate_D_maximal_curated_one_total_per_sentence`.
- Inference input SHA-256: `0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35`.
- Local gold SHA-256: `fd3f72cb8bec6c4b05aa190ff9d548165bface1714051af6493150aaf8166176`.
- Prediction artifact SHA-256: `8a6b70923f63c581cc0c547eddd1f9757a334073763a51b5dfaa4404a7d07b77` (18,198 rows).
- Prediction manifest SHA-256: `027ae5959fd91d3c7b90df4d229998289fc05dbc7b35ebe24623610bf0c1892b`.
- Stage 3 checkpoint SHA-256: `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`; revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`; float32.
- Scorer SHA-256: `cd38407b3595c93b6b4939165272bedc21eb417ffc36fe926ac6e863eb688afe`; aggregate CSV SHA-256: `a791f9d05886de9a1e9516b339e76b5436f4391a66808fc63b5e194c16a2dda1`; paired-row Parquet SHA-256: `617a394a678f8b30d72e7d47b351668c022cb6259e86ce206b32419b8ee665a2`.
- Statistics JSON: `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\evaluation\combined_manual_extension\final_results_20261126\statistics_work\final\statistical_analysis.json`; SHA-256 `310bc6c7931745ad9af0fc736824a69b8e0a7d3675bea829c54f092b6cdaf328`. Its provenance binds the same inference input, prediction, and checkpoint hashes.

## Pooled combined results

Normalization-only achieved **91.32% Precision**, **73.40% Recall**, **87.07% F₀.₅**, and **66.69% ERR** against the normalization references. GECToR after Candidate D normalization achieved stage-local **88.09%**, **56.00%**, **79.03%**, and **54.23%**. The common-source end-to-end NORM branch achieved **89.56% Precision**, **73.64% Recall**, **85.85% F₀.₅**, and **69.47% ERR**. The RAW GEC-only branch achieved **87.31%**, **36.33%**, **68.18%**, and **35.50%**. Corrected NORM−RAW micro differences are **+2.25 pp Precision**, **+37.31 pp Recall**, **+17.67 pp F₀.₅**, and **+33.97 pp ERR**. The revised Table 5 multiplies the P/R/F₀.₅ proportion deltas by 100 so all deltas truly use percentage-point units.

Two-sided paired row-level tests on pooled data found NORM−RAW mean differences for Precision (n=7,513, t(7,512)=7.561, p<.001, +1.94 pp), Recall (n=9,099, t(9,098)=149.206, p<.001, +38.02 pp), F₀.₅ (n=9,099, t(9,098)=69.691, p<.001, +21.48 pp), and ERR (n=9,099, t(9,098)=103.072, p<.001, +34.63 pp). Precision uses complete pairs only. In the manual extension, paired Precision was not significant (n=448, difference −1.19 pp, t(447)=−1.012, p=.312), even though the pooled micro Precision difference is +2.25 pp under the corrected Table 5. These are different estimands and samples; non-significance does not establish equivalence.

The pooled normalized-condition ANOVAs found category mean differences for Precision, F(2, 8,749)=18.117; Recall, F(2, 9,096)=64.537; and F₀.₅, F(2, 9,096)=46.053 (all p<.001). Welch ANOVA and Kruskal–Wallis sensitivity tests also reject for all three. Per-item measures are bounded and strongly non-normal; Levene/Brown–Forsythe rejected equal variances in eight of nine normalized stratum-metric comparisons (exception: manual-extension Recall, p=.052). Interpret classical ANOVA with caution. Omnibus tests do not identify which categories differ; no post-hoc tests were run.

## Metric scopes

Precision/Recall/F₀.₅ use the frozen project edit scorer; F₀.₅ = 1.25TP/(1.25TP + 0.25FN + FP). ERR = 100 × (E_before − E_after) / E_before; zero-denominator metrics remain null. Table 1 compares raw input with normalization references; Table 2 compares normalized input with the grammar target; common-source end-to-end rows compare NORM and RAW predictions against the same grammar reference and raw source. Keep stage-local counts and ERR denominators distinct. Tables 4–6 report micro counts/metrics; Tables 7–8 report row-level tests.

## Human validation and tag-coverage correction

Experiment Paper No. 4 is a set of forms, and the supplied reviewer decision/notes fields are blank. Although the manuscript describes manual validation in its planned method (printed pp. 51, 55–56), the available forms do not demonstrate completed review. Human validation is therefore pending.

Corrected v2 additive coverage file: `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\evaluation\combined_manual_extension\final_results_20261126\corrected_tag_coverage_v2.csv` (SHA-256 `1149c2c0c03d4dc8971a904936f9afe9210064c47441f4b8e712f559eb109fbf`). Independent review validated both corrections. The original coverage CSV incorrectly included one unregistered but non-fallback NORM gold edit in a fallback count; v1 separated it as `unregistered_nonfallback_gold_count=1`. V2 also joins the frozen manual-reference sidecar and counts statuses beginning `UNRESOLVED`: **189 unresolved source-reference labels** in the 900-item manual extension and pooled set. These source annotation statuses include fallback and identity-conflict cases; they differ from runtime aligner failures: **38 NORM and 2 RAW unresolved runtime alignment rows** in the manual extension. Neither correction changed inputs, predictions, or TP/FP/FN. Corrected pooled canonical tag-edit coverage is **48.03% NORM** and **37.40% RAW**. The independently reviewed incidence file is `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\evaluation\combined_manual_extension\final_results_20261126\registered_tag_metrics_with_incidence.csv` (SHA-256 `fc91916f470a50b6e38a1e87e2fe8af0919cb378af19bf2d93066fb3d7ab95c6`, 624 rows); it adds distinct-sentence incidence support. These diagnostics are separate from sentence/noise metrics. The independently reviewed deduplicated registered-tag/family metrics are `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\evaluation\combined_manual_extension\final_results_20261126\registered_tag_metrics_final.csv` (468 rows; SHA-256 `dbe4e0d7fb2069448d8fc6423f9ecafc017dfdc3e3a6413300de798832a1c104`) and `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\evaluation\combined_manual_extension\final_results_20261126\gec_family_metrics_final.csv` (120 rows; SHA-256 `018b214d817126fa0fbba6389056f3d34511fc86d7bd6cd7097513e10182a21e`). Identical repeated pooled rows were removed; do not sum pooled rows with component strata.

## Limitations

The synthetic stratum reflects the distribution used during Candidate D tuning, not independent confirmation. The 900-item manual-source extension retains source annotation/tag-coverage caveats (including 189 unresolved source-reference labels) and pending human validation. Results apply to the supplied data and references; they do not establish broader population generalization. Retain the manuscript scope (informal written Filipino categories, the stated 250-word request limit and exclusions, and dependence on data/rule/model coverage; printed p. 10).
