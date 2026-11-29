# Supplemental Antigravity review packet v2 — corrected scorer and FP32 inference bundle

**Current verdict: `FILLY_COMBINED_EVAL_PREP_INVALID_PENDING_INDEPENDENT_RE_REVIEW`.** This packet v2 supersedes the original v3 packet’s tag-status interpretation, supplement v1’s scorer assumptions, and the earlier bundle’s precision approval. It preserves all earlier packets and hash inventories as historical files without editing them.

## Corrected reference-alignment sidecar

Use only `adapter_v3/manual_extension_tag_alignment_reassessment_v2.csv` and its `tag_coverage_reassessment_v2.json` for workbook-reference alignment status. The original `manual_extension_tag_audit.csv` and `tag_coverage_report.json` are stale for the 118 deterministic multi-label rows; v2 classifies them as deterministic edit-count conflicts with source `GEC_Error_Count=1`, not inherently ambiguous rows.

The v2 sidecar SHA-256 is `9a9b4d699a9a19305699c75473aad2d557ff24cfe5fe6fdfcabe3a35964852f7`. It covers all 900 adapted manual IDs exactly once and attests exact text replay on all rows. Its classes are `{"EXACT_MULTIPLE_REGISTERED_TAGS_DETERMINISTIC": 101, "EXACT_MULTI_EDIT_MIXED_REGISTERED_AND_FALLBACK": 11, "EXACT_MULTI_EDIT_UNREGISTERED_FALLBACK_ONLY": 6, "EXACT_SINGLE_REGISTERED_TAG": 599, "EXACT_SINGLE_UNREGISTERED_FALLBACK": 182, "IDENTITY_ALIGNMENT_NO_GOLD_EDIT": 1}`. This yields 599 exact single registered tag rows and 101 deterministic multi-edit rows with all registered labels (700/900 = 77.7778% full registered tag-sequence support). The remaining 11 mixed registered/fallback, 6 multi-fallback-only, 182 single fallback, and 1 identity rows are separately disclosed. None of these workbook-reference coverage figures replaces runtime branch alignment coverage. The final per-tag denominator must still come from `system_normalized_input -> grammar_target` and `model_input -> final_output` for the condition actually scored.

The v2 scorer SHA-256 is `31b3bb7924b87bbe60535eb036be4005ce13d54fe023b5ca0ae11af08c59f31d`. It requires the sidecar, checks the exact manual-ID join and exact replay, and records the sidecar hash in its future score manifest. It uses the frozen Stage 3 operation scorer for primary sentence/edit metrics. The revision excludes `OUTSIDE_GEC_ONTOLOGY` from family TP matching, avoiding false family true positives when unregistered labels collide. It reports fallback edits separately by exact full aligner label and source span, so differing lexical fallbacks count as FP and FN. Independent review must verify this fix from code and test cases before accepting family metrics.

`SLG-0016` remains an identity alignment even though the source count says it has a GEC error. It supplies no reference-aligned gold edit. `SLG-0060` retains its source hyphen family and `$REPLACE_riyan` tag with discrepancy evidence. The 30 Slang morphology source `NONE/NONE` rows are all retained and classified in the v2 sidecar.

## Authoritative Colab package

The v3 bundle `adapter_v3/filly_gec_inference_only_bundle_v3.zip` is **UNAPPROVED AND SUPERSEDED**. Its `auto` precision mode can enable BF16 autocast on some GPUs, while the production Stage 3 service runs FP32 forwards without autocast. Do not upload or execute that bundle.

Use the v4 bundle `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\evaluation\combined_manual_extension\adapter_v4\filly_gec_inference_only_bundle.zip` with SHA-256 `b3471f0a1f7f1b0bb97c5ab9558c165c5fe60efc2da15bcee239c34bf9ea3ca3` and detached notebook `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\evaluation\combined_manual_extension\adapter_v4\FILLY_GEC_INFERENCE_ONLY_v4.ipynb` with SHA-256 `92d7bd94f24a1aac614ceba0ec9ccb840fea436deb6636079d8307aac41467db`. V4 pins the same inference input hash `0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35`, exact checkpoint SHA `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`, and forces `--precision float32`; it keeps the bundle basename `filly_gec_inference_only_bundle.zip` expected by the notebook. The bundle’s 19 internal file hashes and checkpoint pin verified while building this packet. Upload the bundle to `MyDrive/FILLY_GEC/evaluation/combined_manual_extension/adapter_v4/filly_gec_inference_only_bundle.zip`, and the checkpoint to the previously pinned exact Stage 3 Drive path. Verify both hashes inside Colab before inference.

The new runner accepts only the four inference columns; input remains 18,198 rows, 9,099 samples, 16,591 exact unique inputs, and 1,607 dedup savings. The local normalized/gold datasets and inference input bytes did not change. No GPU inference has run. Prediction files and post-Colab scores do not exist.

## New leakage coverage

The independent overlap audit checked 13 reviewer-named prior diagnostic files and their named text fields. It found no exact/fingerprint matches. See `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\reports\evaluation\combined_manual_extension\leakage_work\reviewed_diagnostics_overlap_manifest.json` and its exact hash in the supplemental inventory. This coverage is bounded and is not an exhaustive repository inventory.

The base normalizer vocabulary audit covered 18,029 words, found no full-raw fingerprint matches, and recorded 9,256 raw-token reuse records across all 900 manual rows. This is word reuse, not sentence leakage. The vocabulary file is encoded with cp1252. Prior checks against the 8,199 evaluation set and Stage 3 TRAIN/DEV plus 657 train-pair/curated form matches are preserved in the original packet and prior supplemental inventory; fuzzy and additional diagnostic-source coverage remains bounded.

## Independent review still required

The reviewer has found and prompted fixes for: stale ambiguity classification, unregistered family false TP risk, and inference precision divergence. This supplement binds the fixes, but no completed independent re-review verdict has been issued yet. Keep status `FILLY_COMBINED_EVAL_PREP_INVALID` until review verifies the revised sidecar/scorer and that FP32 instrumentation follows the production Stage 3 decision path exactly. Verify the scorer’s full row-level exclusion behavior, fallback denominators, runtime branch-specific tag support, family and tag tables, pairing, and output provenance. Do not populate inference-dependent tables or calculate SOP tests until the v4 GPU run and local scoring occur.

## Verification commands (PowerShell)

Run from the workspace root:

```powershell
$v4 = '.\Filly\reports\evaluation\combined_manual_extension\adapter_v4'
$scoring = '.\Filly\reports\evaluation\combined_manual_extension\scoring_work'
Push-Location (Join-Path $v4 'inference_work')
python .\runner.py validate --input (Join-Path $v4 'gec_inference_inputs.parquet')
python -m unittest discover -s .\tests -p 'test_*.py' -v
Pop-Location
Push-Location $scoring
python -c "import test_scoring_contract as t; tests=[(n,f) for n,f in vars(t).items() if n.startswith('test_') and callable(f)]; [f() for n,f in tests]; print(str(len(tests)) + ' focused scorer checks passed')"
Pop-Location
Get-FileHash -Algorithm SHA256 (Join-Path $v4 'filly_gec_inference_only_bundle.zip')
Get-FileHash -Algorithm SHA256 (Join-Path $v4 'FILLY_GEC_INFERENCE_ONLY_v4.ipynb')
Get-FileHash -Algorithm SHA256 '.\Filly\reports\evaluation\combined_manual_extension\adapter_v3\manual_extension_tag_alignment_reassessment_v2.csv'
Get-FileHash -Algorithm SHA256 '.\Filly\reports\evaluation\combined_manual_extension\scoring_work\score_combined_evaluation.py'
```

The complete expected-hash JSON includes original v3 and supplement-v1 hash bindings as provenance. Recompute all listed file hashes and inspect the raw row artifacts; a matching hash proves identity, not scoring correctness. Rebuild sidecars and bundles only in a fresh relative-path reproduction copy because the builders refuse to overwrite prior evidence.

## Required verdict

Return `FILLY_COMBINED_EVAL_PREP_VALID` only if the independent reviewer proves all corrections and remaining scope are sound. Otherwise return `FILLY_COMBINED_EVAL_PREP_INVALID` with exact blockers. Until that re-review is complete, this v2 packet remains `INVALID_PENDING_INDEPENDENT_RE_REVIEW`.
