# Antigravity Independent Adversarial Final Review — FILLY Combined Evaluation

**Final Verdict:** `FILLY_ANTIGRAVITY_FINAL_EVALUATION_VALID`  
**Per-Tag Analysis Verdict:** `PER_TAG_ANALYSIS_VALID`  
**Pooled SOP #3 (All 4 Metrics Significant at $\alpha = 0.05$):** **YES** (`SUPPORTED`, with disclosed tuning-distribution caveat for the 8,199 synthetic rows and non-significant manual-only paired Precision)  
**Human Validation Status:** `HUMAN_VALIDATION_PENDING` (no fabricated human-validation results)  

---

## 1. Executive Verdict

An independent, read-only adversarial audit was conducted against the raw frozen inputs (`local_evaluation_gold.parquet`, `gec_inference_inputs.parquet`, `stage3_predictions.parquet`, `gec_inference_manifest.json`) and canonical Stage 3 `filly_gec` alignment/scoring modules, without trusting Codex's summary reports as evidence. Every headline micro metric, NORM−RAW delta, stratified score, per-noise score, per-family score (120 rows), exact per-registered-tag score (468 rows), runtime coverage count, paired sample-level t-test, and one-way ANOVA across Experiment Paper Tables 1–10 reproduced with **zero** numerical discrepancies.

- **Blocking Issues (CRITICAL / MAJOR):** None.
- **Disclosed Provenance & Scope Limitations (INFORMATIONAL):**
  1. `gec_inference_manifest.json` does not directly record the v5 bundle ZIP SHA-256 (disclosed limitation; inputs, output, checkpoint `epoch_002.pt`, model revision, and encoder asset manifest hashes are all cryptographically bound).
  2. The 8,199 synthetic rows (`PRELIMINARY_SYNTHETIC_TUNING`) informed Candidate D selection; pooled 9,099 results are a whole-system evaluation, not wholly untouched held-out confirmation.
  3. `HUMAN_VALIDATION_PENDING` — none of the 900 manual-extension rows is marked human-reviewed, and Experiment Paper No. 4 forms remain blank.

Final verdict: **`FILLY_ANTIGRAVITY_FINAL_EVALUATION_VALID`**.

---

## 2. Provenance Audit

Independent SHA-256 verification (`ANTIGRAVITY_INDEPENDENT_HASH_AUDIT.json`) confirmed **0 mismatches** across:
- All **52** authoritative files + **2** supplemental files (`runtime_registered_sample_coverage.json`, `evaluation_limitations.json`) + **2** hash manifests (`authoritative_hashes.json`, `supplemental_authoritative_hashes.json`) = **56** files in `authoritative/`.
- All **112** core entries in `ANTIGRAVITY_FINAL_EVALUATION_EXPECTED_HASHES.json` (verified by both our independent script and `verify_antigravity_final_packet.py`).
- All **4** canonical `filly_gec` modules (`align.py`, `balarila_registry.py`, `edit_metrics.py`, `tokenizer.py`).

Colab inference manifest (`C:\Users\admin\Downloads\gec_inference_manifest.json`) pins:
- `status`: `INFERENCE_COMPLETE`, `failed_rows`: `0`, `precision_mode`: `float32`, `gpu`: `Tesla T4`
- `input_sha256`: `0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35` (exact match)
- `output_sha256`: `8a6b70923f63c581cc0c547eddd1f9757a334073763a51b5dfaa4404a7d07b77` (exact match)
- `checkpoint_sha256`: `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449` (`epoch_002.pt`, exact match)
- `model_revision`: `acb6b204dfb1afdd7476eae5da234cbcf8899846` (exact match)
- `encoder_asset_manifest_sha256`: `880430de8db2a00b899ddb569370b5792834684f64d41987428a0b09c82f3bde` (exact match)
- `v5_zip_sha256` in manifest: **absent** (disclosed provenance limitation; v5 ZIP itself hashes to `a5fdb5f6d11b90dc22ae9dcd0f059fa294934410223dde4f3fe514ea3fca1321`).

---

## 3. Sample & Pair Integrity

- `local_evaluation_gold.parquet`: **9,099** rows (**8,199** `PRELIMINARY_SYNTHETIC_TUNING` + **900** `FILLY_MANUAL_GEC_POSITIVE_EXTENSION`), 9,099 unique `sample_id`s.
- `gec_inference_inputs.parquet`: **18,198** rows.
- `stage3_predictions.parquet`: **18,198** rows, **18,198** unique `inference_id`s, `inference_status == 'SUCCESS'` for all 18,198 rows, **0** empty `final_output` rows.
- Conditions: **9,099** `NORM` + **9,099** `RAW`.
- Set equality: `NORM` `sample_id`s == `RAW` `sample_id`s == gold `sample_id`s.
- Exact `model_input` match against `system_normalized_input` (`NORM`) and `non_normalized_input` (`RAW`): **0** mismatches.

---

## 4. Gold Leakage Audit

- `gec_inference_inputs.parquet` schema is strictly `['inference_id', 'sample_id', 'condition', 'model_input']` (`inference_input_gold_free: true`).
- `FILLY_GEC_INFERENCE_ONLY_v5.ipynb` and `runner.py` inside `filly_gec_inference_only_bundle.zip` contain **zero** references to `grammar_target`, `normalized_reference`, `expected_gec_tags_json`, `parent_error_families_json`, `gold_gec_edits_json`, `gec_edit_spans_json`, or `local_evaluation_gold`.
- No target-bearing data was accessible or used at prediction time.

---

## 5. Candidate D Freeze Audit

- `normalization_work/normalization_manifest.json` records `candidate_D_maximal_curated_one_total_per_sentence` (`budget: total_one`, `confidence_min_dld_margin: 3`, `curated_mapping_set: maximal`).
- All 8,199 synthetic rows replayed through the frozen Candidate D selector matched the historical frozen Candidate D artifact row-for-row (`existing_rows_replayed_and_verified: 8199`).
- The 900 manual rows were processed by the exact same frozen configuration (`manual_rows_normalized: 900`, `normalization_reference_used_as_input: false`, `grammar_target_used_as_input: false`).

---

## 6. Metric Recomputation (Numeric Review Table)

All metrics were independently recomputed from raw text using canonical `final_output_edit_counts` and `_final_output_edit_sets` (`ANTIGRAVITY_INDEPENDENT_RECOMPUTATION.json`):

| Claim | Reported | Independently Recomputed | Difference | Verdict |
|---|---:|---:|---:|---|
| Normalization Precision (Pooled) | 91.32% | 91.316489% | 0.00 pp | VALID |
| Normalization Recall (Pooled) | 73.40% | 73.404596% | 0.00 pp | VALID |
| Normalization F0.5 (Pooled) | 87.07% | 87.067326% | 0.00 pp | VALID |
| Normalization ERR (Pooled) | 66.69% | 66.691609% | 0.00 pp | VALID |
| GEC-stage Precision (Pooled) | 88.09% | 88.090142% | 0.00 pp | VALID |
| GEC-stage Recall (Pooled) | 56.00% | 56.002881% | 0.00 pp | VALID |
| GEC-stage F0.5 (Pooled) | 79.03% | 79.033570% | 0.00 pp | VALID |
| GEC-stage ERR (Pooled) | 54.23% | 54.234032% | 0.00 pp | VALID |
| NORM End-to-End Precision (Pooled) | 89.56% | 89.559120% | 0.00 pp | VALID |
| NORM End-to-End Recall (Pooled) | 73.64% | 73.641217% | 0.00 pp | VALID |
| NORM End-to-End F0.5 (Pooled) | 85.85% | 85.847835% | 0.00 pp | VALID |
| NORM End-to-End ERR (Pooled) | 69.47% | 69.471436% | 0.00 pp | VALID |
| RAW End-to-End Precision (Pooled) | 87.31% | 87.310752% | 0.00 pp | VALID |
| RAW End-to-End Recall (Pooled) | 36.33% | 36.332088% | 0.00 pp | VALID |
| RAW End-to-End F0.5 (Pooled) | 68.18% | 68.178175% | 0.00 pp | VALID |
| RAW End-to-End ERR (Pooled) | 35.50% | 35.504538% | 0.00 pp | VALID |
| Pooled NORM−RAW Precision | +2.25 pp | +2.248368 pp | 0.00 pp | VALID |
| Pooled NORM−RAW Recall | +37.31 pp | +37.309130 pp | 0.00 pp | VALID |
| Pooled NORM−RAW F0.5 | +17.67 pp | +17.669660 pp | 0.00 pp | VALID |
| Pooled NORM−RAW ERR | +33.97 pp | +33.966898 pp | 0.00 pp | VALID |
| Slang F0.5 NORM / RAW (Pooled) | 87.54% / 67.21% | 87.538353% / 67.214730% | 0.00 / 0.00 pp | VALID |
| Abbreviation F0.5 NORM / RAW (Pooled) | 82.04% / 67.56% | 82.043225% / 67.564430% | 0.00 / 0.00 pp | VALID |
| Spelling F0.5 NORM / RAW (Pooled) | 87.82% / 69.77% | 87.817707% / 69.773101% | 0.00 / 0.00 pp | VALID |
| Manual F0.5 NORM / RAW | 60.31% / 45.95% | 60.307888% / 45.948946% | 0.00 / 0.00 pp | VALID |
| Pooled t-test p-values (P/R/F0.5/ERR) | <0.001 (4.49e-14, 0, 0, 0) | 4.4869e-14, 0.0, 0.0, 0.0 | 0 | VALID |
| Pooled t-test dfs (P/R/F0.5/ERR) | 7,512 / 9,098 / 9,098 / 9,098 | 7,512 / 9,098 / 9,098 / 9,098 | 0 | VALID |
| Manual Precision t / p / n | -1.012 / 0.312 / 448 | -1.011956 / 0.312107 / 448 | 0 | VALID |
| Pooled ANOVA Precision F / p | 18.117 / <0.001 | 18.117366 / 1.4060e-08 | 0 | VALID |
| Pooled ANOVA Recall F / p | 64.537 / <0.001 | 64.536993 / 1.4755e-28 | 0 | VALID |
| Pooled ANOVA F0.5 F / p | 46.053 / <0.001 | 46.053245 / 1.2587e-20 | 0 | VALID |

---

## 7. Source-Stratified Evaluation

- `PRELIMINARY_SYNTHETIC_TUNING` (n=8,199): NORM E2E P/R/F0.5/ERR = 90.63% / 78.94% / 88.02% / 74.81%; RAW E2E = 88.48% / 38.71% / 70.38% / 37.97%.
- `FILLY_MANUAL_GEC_POSITIVE_EXTENSION` (n=900): NORM E2E = 74.51% / 34.22% / 60.31% / 29.81%; RAW E2E = 72.50% / 18.64% / 45.95% / 17.20%.
- `POOLED_COMBINED` (n=9,099): NORM E2E = 89.56% / 73.64% / 85.85% / 69.47%; RAW E2E = 87.31% / 36.33% / 68.18% / 35.50%.
- All reports preserve the distinction that `PRELIMINARY_SYNTHETIC_TUNING` informed Candidate D tuning and `POOLED_COMBINED` is not wholly untouched held-out confirmation.

---

## 8. Per-Noise Review

Pooled common-source metrics by frozen `primary_noise_type`:
- `SLANG` (n=3,033): NORM F0.5 = 87.54% (P 91.18%, R 75.47%, ERR 72.65%); RAW F0.5 = 67.21% (P 87.64%, R 34.79%, ERR 34.41%).
- `ABBREVIATION` (n=3,033): NORM F0.5 = 82.04% (P 86.49%, R 68.05%, ERR 62.51%); RAW F0.5 = 67.56% (P 85.15%, R 37.00%, ERR 35.70%).
- `SPELLING_VARIATION` (n=3,033): NORM F0.5 = 87.82% (P 90.85%, R 77.48%, ERR 73.34%); RAW F0.5 = 69.77% (P 89.30%, R 37.22%, ERR 36.43%).
All 18 rows of `table_06.csv` matched recomputed values with 0 mismatches.

---

## 9. Per-Family Review

- `authoritative/gec_family_metrics.csv` contains **120** unique `(group, condition, label)` rows (6 groups × 2 conditions × 10 registered GEC families), **0** duplicate pooled rows.
- Independently recomputed using canonical `align_pair` and `TAG_TO_FAMILY` with `(source_index, source_start, source_end, family)` key matching: **0** mismatches across all 120 rows.
- Fallback/unregistered edits are excluded from GEC families (`OUTSIDE_GEC_ONTOLOGY`) and reported separately in `fallback_transformation_metrics.csv`.

---

## 10. Per-Tag Review

- `authoritative/registered_tag_metrics.csv` contains **468** unique `(group, condition, label)` rows (6 groups × 2 conditions × 39 registered tags), **0** duplicate pooled rows.
- Independently recomputed from actual Stage 3 input → final Stage 3 output (`system_normalized_input` for `NORM`, `non_normalized_input` for `RAW`) using `(source_index, source_start, source_end, tag)` exact matching: **0** mismatches across all 468 rows (including `gold_support`, `gold_sentence_incidence_support`, `predicted_count`, `tp`, `fp`, `fn`, `precision`, `recall`, `f0_5`).
- `gold_support` (edit count) and `gold_sentence_incidence_support` (distinct sample count) are kept strictly distinct; zero-TP, zero-prediction, and low-support tags are preserved.
- Model-native and applied tag traces (`model_native_tags_json`: 249,162 NORM / 249,134 RAW tokens) match serialized `iteration_trace_json` with 0 mismatches and are treated strictly as diagnostics in `native_tag_diagnostics.csv`.
- **Verdict:** `PER_TAG_ANALYSIS_VALID`.

---

## 11. Coverage Review

Independently verified against `authoritative/registered_tag_coverage.csv` and `authoritative/runtime_registered_sample_coverage.json`:
- **Workbook-reference audit (manual 900):** 700/900 fully registered (599 single + 101 multi-edit), 189 `UNRESOLVED*` source-reference statuses (188 fallback + 1 identity conflict `SLG-0016`).
- **Runtime sample coverage (non-empty fully registered aligned gold sequences):**
  - Pooled NORM: **3,989 / 9,099** (Manual: **213 / 900**; Synthetic: **3,776 / 8,199**)
  - Pooled RAW: **532 / 9,099** (Manual: **23 / 900**; Synthetic: **509 / 8,199**)
- **Runtime registered gold-edit coverage:**
  - Pooled NORM: **5,864 / 12,209** (**48.03%**) | Fallback: **6,344** | Unregistered non-fallback: **1** | Identity gold samples: **1** | Unresolved alignment rows: **38** (all in manual)
  - Pooled RAW: **6,919 / 18,502** (**37.40%**) | Fallback: **11,583** | Unregistered non-fallback: **0** | Unresolved alignment rows: **2** (all in manual)
- Both prior coverage bugs (the 1 unregistered non-fallback edit and the 189 prefixed `UNRESOLVED*` source statuses) are fixed in `authoritative/registered_tag_coverage.csv` (`corrected_tag_coverage_v2.csv`), while defective predecessors are marked `SUPERSEDED`.

---

## 12. Paired Statistical Review

- Unit of analysis: **paired sample-level** observations (`TP_i, FP_i, FN_i, E_before_i, E_after_i`), with strict null-on-zero-denominator policy (never converted to zero or imputed).
- **Pooled (α = 0.05, two-sided paired t-test):**
  - Precision: $n = 7,513$, $\text{df} = 7,512$, NORM mean $90.15\%$, RAW mean $88.21\%$, diff $+1.94\text{ pp}$, $t = 7.561$, $p = 4.49 \times 10^{-14}$ → **Reject $H_0$** ($d_z = 0.087$, Wilcoxon $p = 1.82 \times 10^{-13}$).
  - Recall: $n = 9,099$, $\text{df} = 9,098$, NORM mean $74.68\%$, RAW mean $36.66\%$, diff $+38.02\text{ pp}$, $t = 149.206$, $p < 0.001$ ($0.0$) → **Reject $H_0$** ($d_z = 1.564$, Wilcoxon $p = 0.0$).
  - F0.5: $n = 9,099$, $\text{df} = 9,098$, NORM mean $82.22\%$, RAW mean $60.74\%$, diff $+21.48\text{ pp}$, $t = 69.691$, $p < 0.001$ ($0.0$) → **Reject $H_0$** ($d_z = 0.731$, Wilcoxon $p = 0.0$).
  - ERR: $n = 9,099$, $\text{df} = 9,098$, NORM mean $70.49\%$, RAW mean $35.86\%$, diff $+34.63\text{ pp}$, $t = 103.072$, $p < 0.001$ ($0.0$) → **Reject $H_0$** ($d_z = 1.081$, Wilcoxon $p = 0.0$).
- **Manual-extension Precision:** $n = 448$, $\text{df} = 447$, NORM mean $80.75\%$, RAW mean $81.94\%$, diff $-1.19\text{ pp}$, $t = -1.012$, $p = 0.312$ → **Fail to reject $H_0$** (properly disclosed as not significant and not evidence of equivalence).

---

## 13. ANOVA Review

Pooled normalized-condition one-way ANOVAs across `SLANG`, `ABBREVIATION`, `SPELLING_VARIATION`:
- Precision: $F(2, 8749) = 18.117$, $p = 1.41 \times 10^{-8}$ (Welch $F = 16.864, p = 4.98 \times 10^{-8}$; Kruskal $H = 35.099, p = 2.39 \times 10^{-8}$) → **Reject $H_0$**.
- Recall: $F(2, 9096) = 64.537$, $p = 1.48 \times 10^{-28}$ (Welch $F = 61.256, p = 4.60 \times 10^{-27}$; Kruskal $H = 135.302, p = 4.16 \times 10^{-30}$) → **Reject $H_0$**.
- F0.5: $F(2, 9096) = 46.053$, $p = 1.26 \times 10^{-20}$ (Welch $F = 42.563, p = 4.41 \times 10^{-19}$; Kruskal $H = 125.099, p = 6.84 \times 10^{-28}$) → **Reject $H_0$**.
Sensitivity tests (Welch ANOVA, Kruskal–Wallis) agree with classical ANOVA across all 9 stratum-metric combinations and are clearly labeled supplementary; bounded non-normality and heteroscedasticity cautions and absence of post-hoc pairwise tests are properly disclosed.

---

## 14–16. SOP #1, #2, and #3 Review

- **SOP #1:** **VALID** — Accurately separates Normalization-only (91.32% / 73.40% / 87.07% / 66.69%), GEC stage-local (88.09% / 56.00% / 79.03% / 54.23%), and common-source end-to-end NORM (89.56% / 73.64% / 85.85% / 69.47%) without conflating their reference/source alignments or ERR denominators.
- **SOP #2:** **VALID** — Uses fair common-source comparison (`non_normalized_input` vs `grammar_target`) and reports exact pooled micro improvements (+2.25 pp P, +37.31 pp R, +17.67 pp F0.5, +33.97 pp ERR).
- **SOP #3:** **VALID** — Explicitly discloses that $H_0$ is inferred from manuscript $H_1$; rejects $H_0$ for all four metrics on the pooled 9,099-sample evaluation; transparently discloses the manual-only Precision non-significance ($p = .312$, not equivalence) and the 8,199 synthetic tuning-distribution caveat.
  - **Does the POOLED 9,099-sample analysis support statistically significant differences between normalized and non-normalized inputs for all four required metrics?** **YES** (`SUPPORTED`, with the disclosed caveat that 8,199 of the 9,099 rows belong to Candidate D's tuning distribution).

---

## 17. Experiment Paper Tables 1–10 Review

All 10 tables in `FILLY_EXPERIMENT_PAPER_RESULTS.md` and `authoritative/table_01.csv`–`table_10.csv` were verified cell-by-cell against independent recomputation:
- **Table 1:** **VALID** (Normalization-only; 0 mismatches across 12 rows).
- **Table 2:** **VALID** (GEC stage-local after Candidate D; 0 mismatches across 12 rows).
- **Table 3:** **VALID** (Three distinct system layers; 0 mismatches across 9 rows).
- **Table 4:** **VALID** (Common-source edit counts; 0 mismatches across 6 rows).
- **Table 5:** **VALID** (Corrected percentage-point units verified; 0 mismatches across 12 rows).
- **Table 6:** **VALID** (Per-noise NORM vs RAW; 0 mismatches across 18 rows).
- **Table 7:** **VALID** (Paired sample-level t-tests; 0 mismatches across 12 rows).
- **Table 8:** **VALID** (Hypothesis interpretation matches Table 7; 0 mismatches across 12 rows).
- **Table 9:** **VALID** (Sample-level Mean ± SD for pooled NORM; 0 mismatches across 3 rows).
- **Table 10:** **VALID** (One-way ANOVA F, df, p, decision; 0 mismatches across 9 rows).

---

## 18. Results & Discussion Review

`FILLY_RESULTS_AND_DISCUSSION_DRAFT.md` accurately reflects the quantitative findings, distinguishes micro ratios from paired sample-level means, notes modest paired precision effect size ($d_z \approx 0.087$) and manual precision non-significance without claiming equivalence, avoids unsupported causal/generalization claims, and refrains from claiming pooled data are fully held out.

---

## 19. Limitations Review

All 13 required limitations are prominently disclosed across `evaluation_limitations.json`, `FILLY_FINAL_EVALUATION_REPORT.md`, `FILLY_SOP_ANSWERS.md`, and `ANTIGRAVITY_FINAL_EVALUATION_PACKET.md`:
8,199 tuning-distribution reuse; Candidate D challenge-aware selection; 900 manual-extension annotation caveats; no manual positive row marked reviewed; 24 contaminated Slang metadata records; Slang `Allocation_Group` defect; `SLG-0060` family/tag conflict; `SLG-0016` identity-target conflict; registered tag coverage limitations; fallback labels; bounded leakage audit; absent v5 ZIP hash in inference manifest; and `HUMAN_VALIDATION_PENDING`.

---

## 20. Reproducibility Assessment

Headline results are fully reproducible from frozen gold, frozen Candidate D outputs, downloaded Stage 3 predictions, and canonical `filly_gec` scoring modules without depending on summary files. Exact reproduction commands in `ANTIGRAVITY_FINAL_EVALUATION_PACKET.md` and our independent scripts (`audit_hashes_and_provenance.py`, `independent_recomputation.py`, `verify_tables_and_family.py`) produce identical numbers. `git status --short` confirms no tracked repository files were modified during this review.

---

## 21. Blocking Issues

**None.**

---

## 22. Final Verdict

`FILLY_ANTIGRAVITY_FINAL_EVALUATION_VALID`
