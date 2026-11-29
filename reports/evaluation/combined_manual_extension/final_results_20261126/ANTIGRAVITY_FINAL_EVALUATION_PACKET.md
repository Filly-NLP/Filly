# FILLY combined evaluation: final reproducibility packet

**Final independent verdict: `FILLY_FINAL_EVALUATION_VALID`.** The final adversary checked all 52 entries in the authoritative artifact hash inventory, 26 aggregate metric rows, 12 paired t tests, 18 ANOVA/Kruskal results, and the corrected Table 5, deduplicated tag/family outputs, tag incidence, and runtime coverage arithmetic. The reviewer’s verdict was delivered in the agent review channel; `FRESH_ADVERSARIAL_REVIEW_RECORD.md` preserves the scope and verdict because no reviewer-authored file was supplied. The separate `INDEPENDENT_RECOMPUTATION_REVIEW.md` records the independent raw-row score, trace, and statistics recomputation.

This packet describes the completed evaluation against frozen artifacts. It does not claim independent linguistic validation. `HUMAN_VALIDATION_PENDING` remains the status.

## Reproduction scope and fixed decisions

- Candidate D is the frozen normalization output: `candidate_D_maximal_curated_one_total_per_sentence`. It was not rerun or changed for this evaluation. No model training, checkpoint update, normalization rerun, TEST_v2 run, or Git push is part of the evaluation.
- Stage 3 inference used `jcblaise/roberta-tagalog-large`, revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`, checkpoint `epoch_002.pt` (SHA-256 `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`), frozen encoder manifest SHA-256 `880430de8db2a00b899ddb569370b5792834684f64d41987428a0b09c82f3bde`, and float32 inference on a Tesla T4.
- The downloaded prediction manifest records the v5 Drive output path, inference completion, checkpoint, revision, encoder pin, and output SHA. It does **not** record the v5 ZIP SHA, so the predictions are pinned to their inputs and model assets but are not cryptographically bound to the exact ZIP bytes. The v5 ZIP itself independently passed its fresh-extraction package review (`FILLY_COMBINED_EVAL_V5_BUNDLE_VALID`).
- The model-facing inference Parquet contains exactly `inference_id`, `sample_id`, `condition`, and `model_input`. It excludes gold, grammar targets, normalization references, and scoring labels. One `NORM` and one `RAW` row exist per sample. The inference contract was not relaxed.

## Corpus, strata, and support

| Stratum | Samples | Provenance and role |
|---|---:|---|
| `PRELIMINARY_SYNTHETIC_TUNING` | 8,199 | Synthetic challenge used while selecting/tuning Candidate D; not an independent confirmatory set. It contains 2,733 rows in each of `ABBREVIATION`, `SLANG`, and `SPELLING_VARIATION`. |
| `FILLY_MANUAL_GEC_POSITIVE_EXTENSION` | 900 | Positive workbook extension, 300 in each of the same three noise types. These rows were not used for Candidate D tuning; source annotation risks and pending human review still apply. |
| `POOLED_COMBINED` | 9,099 | The two strata above, each with matched `NORM` and `RAW` predictions. |

The gold-free inference file has 18,198 rows (9,099 per condition), 16,591 unique exact model-input strings, and 1,607 exact-string deduplication savings. Stable IDs, condition, and text were checked against gold and prediction artifacts. The stored trace summary has 9,099 iteration records in each condition; 249,162 NORM and 249,134 RAW native/applied token records, with tag arrays matching flattened iteration traces.

The original source workbook is `C:\Users\admin\Downloads\Filly Dataset.xlsx`. The adapted manual workbook and manual Parquet are retained under `adapter_v3`. The frozen combined gold, Candidate D normalized data, inference input, predictions, and v5 package paths and hashes are in `ANTIGRAVITY_FINAL_EVALUATION_EXPECTED_HASHES.json`.

## Scoring definitions and condition comparison

- `NORM`: Candidate D normalized text is the GECToR input. `RAW`: the unnormalized source text is the GECToR input. For end-to-end comparisons, the two branches are evaluated against the same grammar target using the original non-normalized text as their shared alignment source. The normalization reference is used only for local normalization scoring and is not exposed to inference.
- Normalization-only, GEC-stage-local, and common-source end-to-end metrics have distinct reference/source alignments and ERR denominators. Keep their scopes separate.
- Operation-level edit identity follows the frozen Stage 3 `final_output_edit_counts` multiset (source-relative token position, operation type, before token, after token). Canonical tag/family analysis has a narrower ontology: tag matches require the same sample, source token index/span, and canonical aligned transformation label. Unknown labels remain visible in full-label/outside-ontology/coverage outputs and cannot become generic methodology-family true positives.
- `F0.5 = 1.25 TP / (1.25 TP + 0.25 FN + FP)`. `ERR = 100 × (E_before − E_after) / E_before`.
- Corpus micro differences in corrected Table 5 are not the same estimand as mean paired per-row differences. For pooled common-source NORM minus RAW, the micro differences are +2.25 percentage points precision, +37.31 recall, +17.67 F0.5, and +33.97 ERR. The paired row means are +1.94 pp precision (`n=7,513`), +38.02 pp recall, +21.48 pp F0.5, and +34.63 pp ERR (`n=9,099` for each); each paired pooled t test is reported `p < .001`. In the manual stratum, paired precision is not significant (`n=448`, mean difference −1.19 pp, `t(447)=−1.012`, `p=.312`); failure to reject is not evidence of equivalence.
- Group ANOVA/Kruskal tests are observational omnibus tests. They do not identify which category pairs differ; no post-hoc category-pair claims are supported. Bounded, non-normal row scores and observed heteroscedasticity require caution with classical ANOVA.

Pooled micro rates are: normalization-only P/R/F0.5/ERR = 91.32% / 73.40% / 87.07% / 66.69%; GEC stage-local after Candidate D = 88.09% / 56.00% / 79.03% / 54.23%; common-source NORM = 89.56% / 73.64% / 85.85% / 69.47%; common-source RAW = 87.31% / 36.33% / 68.18% / 35.50%.

## Null, missingness, and coverage policies

- Precision is undefined at `TP + FP = 0`; recall at `TP + FN = 0`; F0.5 at `1.25 TP + 0.25 FN + FP = 0`; ERR at `E_before = 0`. Undefined values remain null and are counted. The scorer never substitutes zero. Paired tests use metric-specific complete pairs only; their `n` can differ by metric and stratum.
- Micro precision/recall/F0.5 with a zero corpus denominator are null. Per-tag/family denominators require successful canonical input-to-target and input-to-output alignment; failures are disclosed separately. Overall operation scoring still includes tokenizable rows even when canonical tag alignment is unavailable.
- Source-reference coverage, runtime alignment coverage, edit coverage, and sample coverage are different denominators. The source sidecar has 700/900 manual examples with fully registered reference tag sequences (599 single registered and 101 deterministic multi-edit registered). It has 189 `UNRESOLVED*` reference statuses (188 fallback plus one identity conflict); mixed registered/fallback examples remain a separate category.
- Runtime *fully registered nonempty gold sample* coverage requires the sample to have nonempty gold edits, all registered gold edits, and successful gold and prediction alignments; the single identity gold sample is reported separately. Pooled support is 3,989/9,099 NORM and 532/9,099 RAW. Manual-stratum support is 213/900 NORM and 23/900 RAW. Runtime registered gold-*edit* coverage is separately 48.03% NORM and 37.40% RAW pooled. These values are not interchangeable with the 700/900 source-reference figure.
- The corrected coverage file discloses 189 source-reference unresolved statuses separately from runtime alignment failures (38 NORM and 2 RAW in the manual stratum). These corrections do not change inference or TP/FP/FN.
- Table 5 P/R/F0.5 deltas are multiplied by 100 so their stated percentage-point unit is correct; ERR deltas were already points. Use `table_05_corrected.csv` / authoritative `table_05.csv`, not the preserved superseded `statistics_work/final/table_05.csv`.
- Deduplicated tag/family files remove only asserted identical repeated `POOLED_COMBINED` output rows. Use final deduplicated files and do not sum a pooled row with component strata. The incidence column is distinct sentence support, not edit count.

## Source risks and corrections that remain visible

- The synthetic challenge informed Candidate D selection and is not held-out confirmation.
- None of the 900 positive manual rows is marked human-reviewed. Human linguistic validation is pending; this evaluation measures edit agreement to provided references.
- Source workbook defects retained for interpretation: Slang `Allocation_Group` incorrectly indicates GEC CLEAN; 24 Slang metadata cells contain sentence text; `SLG-0060` has a source family/tag mismatch; `SLG-0016` is marked positive although its reference is identity.
- The leakage audits cover named sources only. The recorded 1,525 exact word-form overlaps with 78 normalizer validation rows are lexical overlaps, not demonstrated sentence-level leakage; the 20 reserved values were not parsed. This is not proof of a repository-wide absence of leakage.
- The prediction manifest lacks the v5 archive hash, as stated above. Do not infer cryptographic ZIP attribution from the Drive output path alone.
- Original defective/superseded coverage, Table 5, and repeated pooled outputs remain preserved for audit. The corrected files are additive; the artifact index classifies the superseded artifacts. No correction changes Candidate D, data, inference, TP/FP/FN, or scoring semantics.

## Reproduction commands

Run from the repository root in PowerShell. The first command validates the frozen data/prediction contract and writes a new gate, so do it in a disposable sibling layout if replaying it; do not delete or overwrite the retained validated gate. The remaining commands use a new timestamped output directory, leaving this handoff untouched.

```powershell
$repo = (Resolve-Path '.').Path
$combo = Join-Path $repo 'Filly\reports\evaluation\combined_manual_extension'
$eval = Join-Path $combo 'final_results_20261126'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$repro = Join-Path $env:TEMP "filly_eval_repro_$stamp"
New-Item -ItemType Directory -Path $repro | Out-Null
Copy-Item -LiteralPath (Join-Path $combo 'adapter_v3') -Destination (Join-Path $repro 'adapter_v3') -Recurse
Copy-Item -LiteralPath (Join-Path $combo 'adapter_v4') -Destination (Join-Path $repro 'adapter_v4') -Recurse
New-Item -ItemType Directory -Path (Join-Path $repro 'final_results_20261126') | Out-Null
Copy-Item -LiteralPath (Join-Path $eval 'validate_provenance.py') -Destination (Join-Path $repro 'final_results_20261126\validate_provenance.py')
Push-Location (Join-Path $repro 'final_results_20261126')
python .\validate_provenance.py
Pop-Location

$scoreOut = Join-Path $eval "score_outputs_repro_$stamp"
$statsOut = Join-Path $eval "statistics_work\final_repro_$stamp"
$downloads = Join-Path $env:USERPROFILE 'Downloads'
python (Join-Path $eval 'scoring_work\score_final_results_optimized.py') `
  --gold (Join-Path $combo 'adapter_v3\local_evaluation_gold.parquet') `
  --inference-inputs (Join-Path $combo 'adapter_v4\gec_inference_inputs.parquet') `
  --predictions (Join-Path $downloads 'stage3_predictions.parquet') `
  --prediction-manifest (Join-Path $downloads 'gec_inference_manifest.json') `
  --gate (Join-Path $eval 'provenance_gate.json') `
  --output-dir $scoreOut
python (Join-Path $eval 'statistics_work\analyze_results.py') `
  --provenance-gate (Join-Path $eval 'provenance_gate.json') `
  --scored-dir $scoreOut `
  --output-dir $statsOut
```

The scorer and statistics replay do not call the normalizer or GEC model. The correction scripts are fail-on-existing-file; to reproduce corrected sidecars, use a fresh copy of the final-results working directory so the retained originals and this packet stay intact. Their sources are `correct_table5_units.py`, `correct_tag_coverage.py`, `correct_tag_coverage_v2.py`, `enrich_tag_incidence.py`, `runtime_sample_coverage.py`, and `deduplicate_metrics.py`. The two independent review records document their arithmetic checks.

To verify this packet’s pinned files and all 52 authoritative outputs without writing to them:

```powershell
python .\Filly\reports\evaluation\combined_manual_extension\final_results_20261126\verify_antigravity_final_packet.py
```

The command checks each file hash in `ANTIGRAVITY_FINAL_EVALUATION_EXPECTED_HASHES.json`, including the 52-file authoritative manifest and the additive runtime-coverage/limitations records. It exits nonzero on a missing or changed file.

## Core pins

| Artifact | SHA-256 |
|---|---|
| Combined local gold / Candidate D normalized dataset (9,099 rows) | `fd3f72cb8bec6c4b05aa190ff9d548165bface1714051af6493150aaf8166176` |
| Gold-free inference Parquet (18,198 rows) | `0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35` |
| V5 Stage 3 predictions (18,198 rows) | `8a6b70923f63c581cc0c547eddd1f9757a334073763a51b5dfaa4404a7d07b77` |
| Stage 3 inference manifest | `027ae5959fd91d3c7b90df4d229998289fc05dbc7b35ebe24623610bf0c1892b` |
| V5 ZIP | `a5fdb5f6d11b90dc22ae9dcd0f059fa294934410223dde4f3fe514ea3fca1321` |
| V5 notebook | `c5e254b736a8c91ee5cc006996810dd0381ee2f7d3e2f10bea2ffc2d8bdeb630` |
| `epoch_002.pt` | `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449` |
| Statistical analysis JSON | `310bc6c7931745ad9af0fc736824a69b8e0a7d3675bea829c54f092b6cdaf328` |
| Corrected Table 5 | `c2b9b3c66e37cc12b0818b735c0cec91858ff7b19ff66959a435588922113351` |
| Corrected v2 tag coverage | `1149c2c0c03d4dc8971a904936f9afe9210064c47441f4b8e712f559eb109fbf` |
| Runtime registered-sample coverage | `e31007ea01319efcb82d41b28eb73c681b4d3f2ae803bcf31eb5fff9723c0e34` |

All 52 authoritative file hashes, source inputs, v5 package files and the independent review records are listed in `ANTIGRAVITY_FINAL_EVALUATION_EXPECTED_HASHES.json`. `FINAL_RESULT_ARTIFACT_INDEX.md` predates these packet files; see `FINAL_RESULT_ARTIFACT_INDEX_ADDENDUM_20261126.md` for their classification.
