# Supplemental Antigravity review packet — corrected tag status and scorer

**Current verdict: `FILLY_COMBINED_EVAL_PREP_INVALID_PENDING_INDEPENDENT_RE_REVIEW`.** This supplement explicitly supersedes the original v3 packet’s tag-status interpretation and scorer assumptions by binding the corrected workbook-reference alignment sidecar and revised scorer. It does not replace or edit the original v3 packet. The original v3 packet and hash inventory remain unchanged historical artifacts and are included in the supplemental inventory by exact hash.

## What changed since the v3 packet

The adapter’s source rows, source gold values, selected IDs, and Candidate D outputs did not change. The original v3 `manual_extension_tag_audit.csv` and `tag_coverage_report.json` are stale for the 118 rows with multiple deterministic alignment labels: they represented those rows as ambiguous/unresolved. Use only the v2 correction sidecar and reassessment report in this supplement for `Normalized -> GEC corrected` reference-alignment status.

The corrected sidecar is `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\evaluation\combined_manual_extension\adapter_v3\manual_extension_tag_alignment_reassessment_v2.csv` (SHA-256 `9a9b4d699a9a19305699c75473aad2d557ff24cfe5fe6fdfcabe3a35964852f7`), bound to the 900-row adapter Parquet SHA-256 `88997b7a8aff7ad58f9d207164f2cf55738478cbc862d6f79259741484aaa48b`. It has one row per manual sample ID and exact text replay for all 900 rows. Its independent summary is `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\evaluation\combined_manual_extension\adapter_v3\tag_coverage_reassessment_v2.json` (SHA-256 `9262313f2891e4c8daba037fe65ce5335be0584910a15facbb93a432f3b7ac3b`).

Classification counts are: 599 exact single registered tag; 101 exact deterministic multi-edit rows containing registered labels; 11 multi-edit rows mixing registered and unregistered fallback labels; 6 multi-edit rows with fallback labels only; 182 single-edit rows with unregistered fallback labels; and 1 identity alignment for SLG-0016. The 118 multi-edit rows are a discrepancy with source `GEC_Error_Count=1`; a multi-edit alignment is deterministic evidence and is not intrinsically ambiguous. The fully registered tag-sequence support is 700/900 (77.7778%); the 599/900 (66.5556%) figure is singleton-only support. The mixed and fallback cases remain explicitly separate. Do not treat either percentage as the normalized runtime branch’s coverage: runtime gold tags must be derived separately from `system_normalized_input -> grammar_target` after inference.

SLG-0016 remains an identity reference alignment despite the source declaring a positive GEC error. Preserve the source conflict; it contributes no reference-aligned gold edit. The 30 source `NONE/NONE` Slang morphology rows are still represented in the sidecar classifications. SLG-0060 remains source family “Wrong use of hyphens” with source tag `$REPLACE_riyan`; source and derived evidence are both retained.

## Revised scorer binding

The revised scorer SHA-256 is `500adcb9ba299516cad887189b3b5836052f038c8c121ed3f90e99c84d43d751`. Its defaults point to the v3 local gold, four-column input, `adapter_v3/stage3_predictions.parquet`, and `adapter_v3/post_colab_scores`. It requires the v2 sidecar for manual rows, joins on exact `sample_id` with one-to-one coverage, reads its UTF-8 BOM safely, and records the sidecar hash in its eventual evaluation manifest. The scorer uses the pinned Stage 3 operation scorer for primary overall edit scores across tokenizable rows; ontology-tag metrics use successful canonical source-to-target and source-to-output alignments and registered labels. Unregistered fallback edits remain disclosed in the separate coverage/full-label outputs. The supplemental hash inventory records the current scorer and test file hashes.

This revision has not been independently re-reviewed yet. The required review must test the actual runtime `system_normalized_input -> grammar_target` gold alignment denominator, whether all tokenizable rows are scored by the primary edit scorer, per-tag exclusions, `OUTSIDE_GEC_ONTOLOGY` family treatment, SLG-0016, and condition-source semantics. Do not treat passing unit tests or this packet’s hashes as proof of validity.

## Files and provenance unchanged

Candidate D remains `candidate_D_maximal_curated_one_total_per_sentence`: maximal curated mapping set, confidence margin 3, at most one normalization operation per sentence. Its hash-bound local output remains `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\evaluation\combined_manual_extension\adapter_v3\candidate_d_normalized_inputs.parquet` (9,099 rows, SHA-256 `fd3f72cb8bec6c4b05aa190ff9d548165bface1714051af6493150aaf8166176`). The four-column model-facing input remains `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\reports\evaluation\combined_manual_extension\adapter_v3\gec_inference_inputs.parquet` (18,198 NORM/RAW rows, SHA-256 `0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35`); local gold remains separate. The 8,199 source rows retain `PRELIMINARY_SYNTHETIC_TUNING`; the 900 workbook positives retain `FILLY_MANUAL_GEC_POSITIVE_EXTENSION`.

The original v3 inference bundle/notebook are unchanged. The notebook’s expected ZIP filename still differs from the delivered `_v3.zip` filename; upload it to `MyDrive/FILLY_GEC/evaluation/combined_manual_extension/adapter_v3/filly_gec_inference_only_bundle.zip` without altering bytes, then verify the exact pinned hash. The Stage 3 checkpoint remains `epoch_002.pt`, SHA-256 `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`.

No GPU inference or prediction artifact exists in this supplement. The Experiment Paper tables under `post_colab_scores/experiment_tables` remain `PENDING_COLAB_INFERENCE`; no post-Colab metric or inferential result has been produced. The overlap checks are still bounded and incomplete for remaining diagnostic/tuning suites; inspect the original packet and its hash inventory for the audit coverage and caveats.

## Reproduction commands

Run from the workspace root. These generators refuse to overwrite existing files, so reproduce in a fresh clean copy of the same relative project tree.

```powershell
python .\Filly\reports\evaluation\combined_manual_extension\reassess_tag_alignment.py
Push-Location .\Filly\reports\evaluation\combined_manual_extension\scoring_work
python -m unittest test_scoring_contract -v
Pop-Location
```

The reassessment requires the exact adapter v3 Parquet and canonical Stage 3 aligner/registry hashes. It writes only the v2 sidecar and report in a clean reproduction copy. Independently verify 900 unique IDs, exact replay, all classification counts, the SLG-0016 identity, the 118 count-versus-aligned-edit discrepancy, and tag/family counts from raw edit traces.

```powershell
$v3 = '.\Filly\reports\evaluation\combined_manual_extension\adapter_v3'
Get-FileHash -Algorithm SHA256 (Join-Path $v3 'manual_extension_tag_alignment_reassessment_v2.csv')
Get-FileHash -Algorithm SHA256 '.\Filly\reports\evaluation\combined_manual_extension\scoring_work\score_combined_evaluation.py'
python (Join-Path $v3 'inference_work\runner.py') validate --input (Join-Path $v3 'gec_inference_inputs.parquet')
```

The complete supplemental inventory lists the current file paths and SHA-256 values. Recompute them independently. Hashes identify bytes and do not establish that the alignment or scoring interpretation is correct.

## Threats for the independent reviewer

Assume the integration remains wrong until proven otherwise. Check target/reference leakage, wrong Candidate D provenance, row drift, source-control contamination, invented tags, false ambiguity, source error count versus deterministic multiple aligned edits, undercounting/overcounting per-tag denominators, fallback-label handling, source-stratum pooling, common-source condition semantics, F0.5 and ERR formulas, leakage coverage, unsupported statistical claims, the Colab bundle filename/hash, and inference decision equivalence. Return `FILLY_COMBINED_EVAL_PREP_VALID` only after every blocker is resolved; otherwise return `FILLY_COMBINED_EVAL_PREP_INVALID` with exact evidence.
