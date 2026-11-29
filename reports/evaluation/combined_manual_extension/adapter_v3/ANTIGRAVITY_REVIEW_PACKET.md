# Antigravity adversarial review packet — FILLY combined evaluation, adapter v3

**Requested verdict:** independently attempt to falsify this package. Current internal verdict is `FILLY_COMBINED_EVAL_PREP_INVALID_PENDING_REMEDIATION`; do not mark it valid or Colab-ready until the blockers below are resolved and re-reviewed.

## Scope and provenance

The workbook source is `C:\Users\admin\Downloads\Filly Dataset.xlsx` (SHA-256 `242d2789888fd284ff05dcf4b43ab44ec0ab7bb3986bcfaaefac3b78e9eb356b`). It has 1,800 data records across Slang, Abbreviation, and SpellingVariation sheets. Selection uses `GEC_Error_Count == 1`, yielding 900 rows (300 per noise type) and excluding 900 controls. Slang `Allocation_Group` says `GEC CLEAN` on all 600 rows, so that field is demonstrably unsafe as a selector. Existing source data is `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\informal_challenge_v1_20261119\synthetic_challenge_8199.parquet` (8,199 rows, SHA-256 `c9b984f0e986907a6dc0c993a75bc28a2f63238a18d2fcae68416ffc8330ce91`), label `PRELIMINARY_SYNTHETIC_TUNING`; Candidate D was tuned/selected using it, so the pooled 9,099 rows are not a held-out confirmatory set.

The adapted v3 Parquet is `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\evaluation\combined_manual_extension\adapter_v3\filly_manual_gec_positive_adapted.parquet` (900 rows; SHA-256 `88997b7a8aff7ad58f9d207164f2cf55738478cbc862d6f79259741484aaa48b`). It preserves source text and source annotations. The corrected metadata-shift check flags 24 suspected Slang records (`SLG-0127`–`SLG-0150`). All positive Review_Status values remain pending. The workbook itself has another source defect: `SpellingVariation_600!A1` contains `78.0` in place of a title.

Known semantic/tag cases: `SLG-0016` has identical `Normalized` and `GEC corrected`; it is retained with identity alignment and unresolved exact tag. `SLG-0060` has source family “Wrong use of hyphens” with source tag `$REPLACE_riyan`; both are preserved and the text-derived disagreement is flagged. Thirty Slang morphology rows carry source `NONE/NONE`; v3 reports 29 unresolved and 1 ambiguous. Current v3 workbook-reference alignment audit reports 599/900 (66.5556%) registered canonical single-tag rows, 118 ambiguous, 183 unresolved, and 202 source-versus-derived mismatches (ambiguous/unresolved are counted separately). Treat 599/900 only as coverage for the stated `Normalized -> GEC corrected` reference alignment; independently establish the valid denominator for runtime `system_normalized_input -> grammar_target`. Multiple edits do not by themselves prove ambiguity.

## Frozen normalizer and model

The selected normalizer is `candidate_D_maximal_curated_one_total_per_sentence` with `budget=total_one`, `confidence_min_dld_margin=3`, maximal curated mappings, and selection order `exact_curated_then_automatic_confidence_then_start_offset`. Candidate D source, generator, mapping set, and resource hashes are included in [ANTIGRAVITY_EXPECTED_HASHES.json](ANTIGRAVITY_EXPECTED_HASHES.json). The recorded FILLY Git branch/HEAD are `main` / `5384ab3c20585192ee03ec375e661ad748d96237`; the working tree was already dirty with substantial staged, unstaged and untracked changes, so verify the locked source-file hashes rather than relying on HEAD alone.

All 8,199 existing rows were replayed through frozen Candidate D and matched the historical Candidate D output and operation trace. All 900 manual rows were normalized locally from `non_normalized_input`. The combined Candidate D file has 9,099 unique IDs (8,199 tuning rows plus 900 manual positives), SHA-256 `fd3f72cb8bec6c4b05aa190ff9d548165bface1714051af6493150aaf8166176`. `normalized_reference` and `grammar_target` were not inputs to normalization.

The pinned Stage 3 model is run `stage3_train_v2_20261123T054508Z_6c3a645b`, epoch 2, checkpoint `epoch_002.pt`, model revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`. Checkpoint path: `C:\Users\admin\Downloads\epoch_002.pt`. Required SHA-256: `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`.

## Inference and bundle

The local input `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\evaluation\combined_manual_extension\adapter_v3\gec_inference_inputs.parquet` has exactly `inference_id`, `sample_id`, `condition`, `model_input`: 18,198 rows, one NORM and one RAW branch for each of 9,099 samples, 16,591 unique exact input strings, 1,607 exact-string deduplication savings. SHA-256: `0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35`. Gold remains in the separate local file `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\evaluation\combined_manual_extension\adapter_v3\local_evaluation_gold.parquet`. The runner accepts a strict four-column schema and performs no normalization or scoring.

The GPU-only bundle is `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\evaluation\combined_manual_extension\adapter_v3\filly_gec_inference_only_bundle_v3.zip` (SHA-256 `a2dc154dbd08d2f442aefe05561a549f36f2a2201c8db1f2823d7f8a251dc989`); all 20 embedded file hashes and the checkpoint pin passed bundle-internal verification when this packet was built. Detached notebook: `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\evaluation\combined_manual_extension\adapter_v3\FILLY_GEC_INFERENCE_ONLY_v3.ipynb` (SHA-256 `ffdaac79b7b87f762d3a4ddb92cfb31661001af52e641bdd542085c0068eaba3`). **Filename mismatch to address before execution:** notebook expects Drive file `filly_gec_inference_only_bundle.zip`, while the delivered artifact is `filly_gec_inference_only_bundle_v3.zip`. Upload/copy it to Drive path `MyDrive/FILLY_GEC/evaluation/combined_manual_extension/adapter_v3/filly_gec_inference_only_bundle.zip` without changing bytes; verify against the notebook’s pinned SHA before running. Checkpoint Drive path is `MyDrive/FILLY_GEC/runs/stage3_train_v2/stage3_train_v2_20261123T054508Z_6c3a645b/training/stage3_train_v2_20261123T054508Z_6c3a645b/epoch_002.pt`.

No Colab/GPU inference has been run. No predictions, post-Colab scores, filled Experiment Paper tables, paired tests, or ANOVA results are present. Do not infer statistical significance from aggregate scores.

## Independent overlap audit and limits

 The workspace-root audit scripts and results are linked by hashes in the expected-hashes file: `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\reports\evaluation\combined_manual_extension\leakage_work`. Exact text, case/whitespace-normalized text, and sorted-token multiset checks found zero records against the 8,199-row challenge and Stage 3 TRAIN/DEV text columns. A separate normalizer training-form audit found 657 exact raw-token form matches across 486 manual rows. These form matches are retained and are not sentence-level leakage findings. A later audit of selected prior diagnostic suites reported zero matches but explicitly is not exhaustive; independently inventory remaining diagnostics before claiming no leakage.

## Current blockers; attempt to falsify

The independent reviewer currently returns `FILLY_COMBINED_EVAL_PREP_INVALID` pending remediation. In particular:

- Re-evaluate whether the 118 `AMBIGUOUS` statuses are supported by actual alignment ambiguity evidence; do not use multi-edit count alone as proof.
- The scorer currently has broad unresolved-row exclusions. Verify whether each failure affects overall/noise/family/tag metrics separately, and ensure only the proper denominator is excluded. Do not accept metrics until reproduced from raw row-level gold and prediction artifacts.
- Verify workbook-reference tag coverage separately from runtime-aligned gold tags for both branches. Never advertise 599/900 as universal model tag coverage.
- Recheck the single semantic identity case, all 30 Slang morphology `NONE` tags, `SLG-0060`, all mismatches, all source text, stable IDs, and source-control exclusion.
- Extend leakage review to previous diagnostics and any relevant normalizer/GEC sources not represented in the cited audit. Do not drop fuzzy matches automatically.
- Verify the inference runner’s instrumentation is observational: predictions, applied tags, thresholds, one-pass behavior, and outputs must match the frozen Stage 3 runtime decision path. Native tag traces and final-output-aligned edits must stay distinct.
- Verify all 18,198 inference IDs receive one output, exact dedup maps back without row drift, and model-facing files/notebook contain no target or reference access.
- Check the Drive bundle filename discrepancy above; validate checkpoint SHA at the exact Drive destination before inference.
- Inspect the actual CSV/Parquet outputs and recompute counts/metrics. The hash inventory proves file identity, not methodological validity.

## Reproduction and verification commands (PowerShell)

Run these from the workspace root containing `Filly` and `Grammar-Error-Correction`. Use a fresh output directory for adapter reproduction because generators refuse to overwrite evidence.

```powershell
$filly = (Resolve-Path .\Filly).Path
$adapter = Join-Path $filly 'reports\evaluation\combined_manual_extension'
$v3 = Join-Path $adapter 'adapter_v3'
$dataset = Join-Path $filly 'reports\informal_challenge_v1_20261119\synthetic_challenge_8199.parquet'
$repro = Join-Path $env:TEMP 'filly_manual_adapter_antigravity_repro'
python (Join-Path $adapter 'build_manual_extension.py') --workbook (Join-Path $env:USERPROFILE 'Downloads\Filly Dataset.xlsx') --evaluation $dataset --output-dir $repro
Get-FileHash -Algorithm SHA256 (Join-Path $repro 'filly_manual_gec_positive_adapted.parquet')
Get-FileHash -Algorithm SHA256 (Join-Path $v3 'filly_manual_gec_positive_adapted.parquet')
```

Compare workbook rows by original Case_ID and exact Raw/Normalized/GEC corrected strings; verify 300 positives per sheet, no count-zero rows, 900 positive rows total, and 900 controls in the exclusion file. Rebuild writes to the fresh temp folder and does not replace v3 evidence.

```powershell
Push-Location (Join-Path $v3 'inference_work')
python .\runner.py validate --input (Join-Path $v3 'gec_inference_inputs.parquet')
python -m unittest discover -s .\tests -p 'test_*.py' -v
Pop-Location
Push-Location $adapter
python -m unittest test_manual_extension_adapter -v
Pop-Location
```

Independently compare the first 8,199 rows of `combined_evaluation_dataset.parquet` with the canonical original row-for-row and field-for-field. Check that inference Parquet contains exactly the four permitted columns and exactly one NORM/RAW pair per ID. Verify the detached notebook hash, ZIP hash, every embedded manifest hash, Stage 3 lineage, and model-facing code by inspection. Hash commands are listed in `ANTIGRAVITY_EXPECTED_HASHES.json`.

On a separate clean reproduction copy with identical sibling source trees and pinned files, run the Candidate D steps in order:

```powershell
python .\Filly\reports\evaluation\combined_manual_extension\build_manual_extension.py --workbook "$env:USERPROFILE\Downloads\Filly Dataset.xlsx" --evaluation .\Filly\reports\informal_challenge_v1_20261119\synthetic_challenge_8199.parquet --output-dir .\Filly\reports\evaluation\combined_manual_extension\adapter_v3
python .\Filly\reports\evaluation\combined_manual_extension\adapter_v3\normalization_work\prepare_candidate_d_inputs.py
python .\Filly\reports\evaluation\combined_manual_extension\adapter_v3\normalization_work\build_local_eval_and_inference_inputs.py
python .\Filly\reports\evaluation\combined_manual_extension\adapter_v3\inference_work\build_bundle.py
```

The Candidate D script and bundle builder fail if outputs already exist; execute these only in a clean copy with preserved relative source paths. Compare generated file hashes to the inventory after confirming code/resource hashes first. ZIP hashes can differ across rebuilds because the internal manifest has a creation timestamp; verify all embedded hashes and the newly detached SHA file.

After the user downloads Colab results, and only then, post-Colab scoring can run:

```powershell
python .\Filly\reports\evaluation\combined_manual_extension\scoring_work\score_combined_evaluation.py --gold .\Filly\reports\evaluation\combined_manual_extension\adapter_v3\local_evaluation_gold.parquet --inference-inputs .\Filly\reports\evaluation\combined_manual_extension\adapter_v3\gec_inference_inputs.parquet --predictions <downloaded-stage3-predictions.parquet> --output-dir <new-post-colab-score-directory>
```

Then independently validate the scorer’s tag coverage and exclusion handling before building Tables 1–10 or running paired t-tests/ANOVA. Do not populate inference-dependent outputs before predictions exist.

## Required reviewer outcome

Return exactly one verdict: `FILLY_COMBINED_EVAL_PREP_VALID` or `FILLY_COMBINED_EVAL_PREP_INVALID`, and list exact evidence or blockers. Until the current ambiguity and scorer-denominator issues and the Colab filename issue are resolved and re-reviewed, the defensible verdict remains `FILLY_COMBINED_EVAL_PREP_INVALID`.
