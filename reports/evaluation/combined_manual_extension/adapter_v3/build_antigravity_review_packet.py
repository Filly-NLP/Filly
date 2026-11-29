"""Write the v3 external adversarial review packet and hash inventory."""
from __future__ import annotations
import csv, hashlib, json, zipfile
from pathlib import Path
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
FILLY=HERE.parents[3]
WORKSPACE=FILLY.parent
ATTACHMENT=Path.home()/'.codex/attachments/fc59ad37-7d7b-4e37-9d01-46d5c7cd5d85/Pasted text.txt'
BOOK=Path.home()/'Downloads'/'Filly Dataset.xlsx'
CHECKPOINT=Path.home()/'Downloads'/'epoch_002.pt'
EXT=WORKSPACE/'reports/evaluation/combined_manual_extension/leakage_work'
GEC=WORKSPACE/'Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119'
CANDIDATE=FILLY/'reports/normalizer_tuning/one_shot_maximal_curated_sweep'
BASE=FILLY/'reports/evaluation/combined_manual_extension'
FILES={
 'source_workbook':BOOK,
 'canonical_existing_evaluation':FILLY/'reports/informal_challenge_v1_20261119/synthetic_challenge_8199.parquet',
 'stage3_train':GEC/'data/train/dataset2_stage3.parquet',
 'stage3_dev':GEC/'data/dev/dataset2_stage3_dev_v2.parquet',
 'candidate_d_manifest':CANDIDATE/'candidate_normalizer_manifest.json',
 'candidate_d_artifact':CANDIDATE/'candidate_normalizer_inputs.parquet',
 'candidate_d_maximal_mapping_set':CANDIDATE/'maximal_mapping_set.json',
 'candidate_d_generator':CANDIDATE/'generate_candidates.py',
 'candidate_d_normalizer_source':FILLY/'backend/app/services/normalizer.py',
 'canonical_aligner':GEC/'src/filly_gec/tagging/align.py',
 'canonical_tag_registry':GEC/'src/filly_gec/tagging/balarila_registry.py',
 'adaptation_script':BASE/'build_manual_extension.py',
 'adapter_test_file':BASE/'test_manual_extension_adapter.py',
 'adapted_workbook_v3':HERE/'Filly_Dataset_GEC_Positive_Adapted.xlsx',
 'adapted_parquet_v3':HERE/'filly_manual_gec_positive_adapted.parquet',
 'tag_audit_v3':HERE/'manual_extension_tag_audit.csv',
 'quality_audit_v3':HERE/'manual_extension_data_quality_audit.json',
 'tag_coverage_v3':HERE/'tag_coverage_report.json',
 'family_distribution_v3':HERE/'gec_family_distribution_report.json',
 'exclusions_v3':HERE/'manual_extension_exclusions.csv',
 'schema_mapping_v3':HERE/'manual_extension_schema_mapping.json',
 'candidate_d_normalized_rows':HERE/'candidate_d_normalized_inputs.parquet',
 'combined_dataset':HERE/'combined_evaluation_dataset.parquet',
 'local_gold':HERE/'local_evaluation_gold.parquet',
 'inference_inputs':HERE/'gec_inference_inputs.parquet',
 'local_dataset_manifest':HERE/'local_dataset_and_inference_inputs_manifest.json',
 'normalization_manifest':HERE/'normalization_work/normalization_manifest.json',
 'normalization_builder':HERE/'normalization_work/prepare_candidate_d_inputs.py',
 'local_input_builder':HERE/'normalization_work/build_local_eval_and_inference_inputs.py',
 'inference_runner':HERE/'inference_work/runner.py',
 'inference_bundle_builder':HERE/'inference_work/build_bundle.py',
 'inference_bundle':HERE/'filly_gec_inference_only_bundle_v3.zip',
 'colab_notebook':HERE/'FILLY_GEC_INFERENCE_ONLY_v3.ipynb',
 'notebook_detached_sha_file':HERE/'FILLY_GEC_INFERENCE_ONLY_v3.sha256',
 'scorer':BASE/'scoring_work/score_combined_evaluation.py',
 'scorer_tests':BASE/'scoring_work/test_scoring_contract.py',
 'experiment_table_builder':BASE/'scoring_work/build_experiment_tables.py',
 'statistical_analysis_builder':BASE/'scoring_work/run_statistical_analysis.py',
 'inference_tests':HERE/'inference_work/tests/test_runner_contract.py',
 'review_packet_builder':HERE/'build_antigravity_review_packet.py',
 'sentence_overlap_audit_script':EXT/'audit_leakage.py',
 'normalizer_form_overlap_audit_script':EXT/'audit_normalizer_training.py',
 'diagnostic_overlap_audit_script':EXT/'audit_diagnostic_samples.py',
 'external_sentence_overlap_audit':EXT/'manual_extension_leakage_audit.csv',
 'external_sentence_overlap_manifest':EXT/'leakage_manifest.json',
 'normalizer_form_overlap_audit':EXT/'normalizer_form_overlap.csv',
 'normalizer_form_overlap_manifest':EXT/'normalizer_form_overlap_manifest.json',
 'selected_diagnostic_overlap_audit':EXT/'diagnostic_overlap.csv',
 'selected_diagnostic_overlap_manifest':EXT/'diagnostic_overlap_manifest.json',
 'pinned_stage3_checkpoint':CHECKPOINT,
}
EXPECTED_FIXED={
 'canonical_existing_evaluation':'c9b984f0e986907a6dc0c993a75bc28a2f63238a18d2fcae68416ffc8330ce91',
 'candidate_d_artifact':'26e84969817e16cb4bd71b95a9b21a8823ce2c0f66ad0f80b8f8e2ffbfb53bda',
 'candidate_d_maximal_mapping_set':'5db2bfce7e1afc1836b7a27be26bdc89b5da921522e5484ddbf3ccec3df9f014',
 'candidate_d_generator':'b607f70916de4ea2e1c21c746100f6014036d1465d33160ba91c33eb2635be47',
 'candidate_d_normalizer_source':'2c73a835e151eb7d62d8fc9ce562f57e0ed17ce24ec44eb6f91500d3c2e3a402',
 'canonical_aligner':'b9fb083ac25a5fc02aab280fdcf8f1366dfdce2220c6a5baa18afdb3dd21bf25',
 'canonical_tag_registry':'ed74685cfaa1f9dc52a111ca125e547c37edbb164c9812034138a80d1c414bcf',
 'pinned_stage3_checkpoint':'90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449',
 'inference_inputs':'0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35',
 'adapted_parquet_v3':'88997b7a8aff7ad58f9d207164f2cf55738478cbc862d6f79259741484aaa48b',
 'candidate_d_normalized_rows':'fd3f72cb8bec6c4b05aa190ff9d548165bface1714051af6493150aaf8166176',
 'inference_bundle':'a2dc154dbd08d2f442aefe05561a549f36f2a2201c8db1f2823d7f8a251dc989',
}

def sha(p:Path)->str:
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()

def main():
 absent=[f'{k}: {p}' for k,p in FILES.items() if not p.is_file()]
 if absent: raise FileNotFoundError('Missing expected review inputs:\n'+'\n'.join(absent))
 entries={k:{'path':str(p.resolve()),'sha256':sha(p),'bytes':p.stat().st_size} for k,p in FILES.items()}
 for name,expected in EXPECTED_FIXED.items():
  actual=entries[name]['sha256']
  if actual!=expected: raise ValueError(f'{name} hash mismatch: expected {expected}, got {actual}')
 adapted=pq.read_table(FILES['adapted_parquet_v3'])
 combined=pq.read_table(FILES['combined_dataset'])
 inf=pq.read_table(FILES['inference_inputs'])
 coverage=json.loads(FILES['tag_coverage_v3'].read_text(encoding='utf-8'))
 norm=json.loads(FILES['normalization_manifest'].read_text(encoding='utf-8'))
 local=json.loads(FILES['local_dataset_manifest'].read_text(encoding='utf-8'))
 with zipfile.ZipFile(FILES['inference_bundle']) as z:
  names=z.namelist(); manifest=json.loads(z.read('bundle_file_manifest.json'))
  bundle_inner={k:hashlib.sha256(z.read(k)).hexdigest() for k in manifest['files']}
  bad=[k for k,v in bundle_inner.items() if manifest['files'].get(k)!=v]
  if bad: raise ValueError(f'bundle internal hash mismatch: {bad}')
  if manifest.get('checkpoint_sha256')!=EXPECTED_FIXED['pinned_stage3_checkpoint']:
   raise ValueError('bundle checkpoint pin mismatch')
 inventory={
  'schema_version':'filly-antigravity-review-hashes-v1',
  'review_status':'PRE_COLAB_REVIEW_PENDING',
  'expected_hash_definition':'SHA-256 over exact file bytes. The Colab bundle includes a creation timestamp and its ZIP hash may change when rebuilt; validate its detached hash file and inner manifest for each build.',
  'git':{'branch':'main','head':'5384ab3c20585192ee03ec375e661ad748d96237','tree_state_at_task_start':'FILLY repository was already dirty with extensive staged, unstaged, and untracked work; exact relevant file hashes are listed.'},
  'files':entries,
  'expected_fixed_hashes':EXPECTED_FIXED,
  'counts':{'source_workbook_records':1800,'positive_adapted_rows':adapted.num_rows,'combined_rows':combined.num_rows,'inference_rows':inf.num_rows,'unique_model_inputs':local['inference']['unique_model_inputs'],'dedup_savings':local['inference']['deduplication_savings'],'normalized_rows_replayed_existing':norm['existing_rows_replayed_and_verified'],'manual_rows_normalized':norm['manual_rows_normalized'],'exact_tag_coverage_rows':coverage['derived_exact_canonical_tag_rows'],'exact_tag_coverage_percentage':coverage['derived_exact_tag_coverage_percentage'],'ambiguous_tag_rows':coverage['ambiguous_tag_rows'],'unresolved_tag_rows':coverage['unresolved_tag_rows']},
  'schema':{'adapted_manual_columns':adapted.schema.names,'combined_columns':combined.schema.names,'inference_columns':inf.schema.names,'bundle_members':names,'bundle_inner_hashes':manifest['files'],'bundle_inner_hash_errors':bad},
  'known_review_findings':[
   'Independent reviewer verdict: FILLY_COMBINED_EVAL_PREP_INVALID_PENDING_REMEDIATION. See packet for specific blockers.',
   'The 599/900 figure is registered canonical single-tag coverage for the workbook Normalized-to-GEC-corrected reference alignment; it is not overall tag coverage or runtime normalized-branch coverage.',
   'The 118 rows labeled AMBIGUOUS need evidence-based review. Multiple edit labels alone do not establish alignment ambiguity.',
   'The scorer has broad unresolved-row exclusions that require independent review before metrics can be trusted.',
   'Exact/case-whitespace/token-multiset sentence-level checks covered challenge and Stage 3 train/dev; exact normalizer-form audit found 657 raw-token form matches across 486 manual rows. Other diagnostic suites remain unaudited.',
   'GPU inference has not run. Predictions, final tag scoring, Experiment Paper tables, statistical tests, and post-Colab independent recomputation do not exist yet.',
   'Notebook expects filly_gec_inference_only_bundle.zip while delivered local file has _v3 in its name. Upload/rename the ZIP in Drive to the notebook-expected name without changing its bytes, then verify SHA-256.',
  ],
 }
 packet=f'''# Antigravity adversarial review packet — FILLY combined evaluation, adapter v3

**Requested verdict:** independently attempt to falsify this package. Current internal verdict is `FILLY_COMBINED_EVAL_PREP_INVALID_PENDING_REMEDIATION`; do not mark it valid or Colab-ready until the blockers below are resolved and re-reviewed.

## Scope and provenance

The workbook source is `{BOOK}` (SHA-256 `{entries['source_workbook']['sha256']}`). It has 1,800 data records across Slang, Abbreviation, and SpellingVariation sheets. Selection uses `GEC_Error_Count == 1`, yielding 900 rows (300 per noise type) and excluding 900 controls. Slang `Allocation_Group` says `GEC CLEAN` on all 600 rows, so that field is demonstrably unsafe as a selector. Existing source data is `{FILES['canonical_existing_evaluation']}` (8,199 rows, SHA-256 `{entries['canonical_existing_evaluation']['sha256']}`), label `PRELIMINARY_SYNTHETIC_TUNING`; Candidate D was tuned/selected using it, so the pooled 9,099 rows are not a held-out confirmatory set.

The adapted v3 Parquet is `{FILES['adapted_parquet_v3']}` (900 rows; SHA-256 `{entries['adapted_parquet_v3']['sha256']}`). It preserves source text and source annotations. The corrected metadata-shift check flags 24 suspected Slang records (`SLG-0127`–`SLG-0150`). All positive Review_Status values remain pending. The workbook itself has another source defect: `SpellingVariation_600!A1` contains `78.0` in place of a title.

Known semantic/tag cases: `SLG-0016` has identical `Normalized` and `GEC corrected`; it is retained with identity alignment and unresolved exact tag. `SLG-0060` has source family “Wrong use of hyphens” with source tag `$REPLACE_riyan`; both are preserved and the text-derived disagreement is flagged. Thirty Slang morphology rows carry source `NONE/NONE`; v3 reports 29 unresolved and 1 ambiguous. Current v3 workbook-reference alignment audit reports 599/900 (66.5556%) registered canonical single-tag rows, 118 ambiguous, 183 unresolved, and 202 source-versus-derived mismatches (ambiguous/unresolved are counted separately). Treat 599/900 only as coverage for the stated `Normalized -> GEC corrected` reference alignment; independently establish the valid denominator for runtime `system_normalized_input -> grammar_target`. Multiple edits do not by themselves prove ambiguity.

## Frozen normalizer and model

The selected normalizer is `candidate_D_maximal_curated_one_total_per_sentence` with `budget=total_one`, `confidence_min_dld_margin=3`, maximal curated mappings, and selection order `exact_curated_then_automatic_confidence_then_start_offset`. Candidate D source, generator, mapping set, and resource hashes are included in [ANTIGRAVITY_EXPECTED_HASHES.json](ANTIGRAVITY_EXPECTED_HASHES.json). The recorded FILLY Git branch/HEAD are `main` / `5384ab3c20585192ee03ec375e661ad748d96237`; the working tree was already dirty with substantial staged, unstaged and untracked changes, so verify the locked source-file hashes rather than relying on HEAD alone.

All 8,199 existing rows were replayed through frozen Candidate D and matched the historical Candidate D output and operation trace. All 900 manual rows were normalized locally from `non_normalized_input`. The combined Candidate D file has 9,099 unique IDs (8,199 tuning rows plus 900 manual positives), SHA-256 `{entries['candidate_d_normalized_rows']['sha256']}`. `normalized_reference` and `grammar_target` were not inputs to normalization.

The pinned Stage 3 model is run `stage3_train_v2_20261123T054508Z_6c3a645b`, epoch 2, checkpoint `epoch_002.pt`, model revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`. Checkpoint path: `{CHECKPOINT}`. Required SHA-256: `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`.

## Inference and bundle

The local input `{FILES['inference_inputs']}` has exactly `inference_id`, `sample_id`, `condition`, `model_input`: 18,198 rows, one NORM and one RAW branch for each of 9,099 samples, 16,591 unique exact input strings, 1,607 exact-string deduplication savings. SHA-256: `{entries['inference_inputs']['sha256']}`. Gold remains in the separate local file `{FILES['local_gold']}`. The runner accepts a strict four-column schema and performs no normalization or scoring.

The GPU-only bundle is `{FILES['inference_bundle']}` (SHA-256 `{entries['inference_bundle']['sha256']}`); all 20 embedded file hashes and the checkpoint pin passed bundle-internal verification when this packet was built. Detached notebook: `{FILES['colab_notebook']}` (SHA-256 `{entries['colab_notebook']['sha256']}`). **Filename mismatch to address before execution:** notebook expects Drive file `filly_gec_inference_only_bundle.zip`, while the delivered artifact is `filly_gec_inference_only_bundle_v3.zip`. Upload/copy it to Drive path `MyDrive/FILLY_GEC/evaluation/combined_manual_extension/adapter_v3/filly_gec_inference_only_bundle.zip` without changing bytes; verify against the notebook’s pinned SHA before running. Checkpoint Drive path is `MyDrive/FILLY_GEC/runs/stage3_train_v2/stage3_train_v2_20261123T054508Z_6c3a645b/training/stage3_train_v2_20261123T054508Z_6c3a645b/epoch_002.pt`.

No Colab/GPU inference has been run. No predictions, post-Colab scores, filled Experiment Paper tables, paired tests, or ANOVA results are present. Do not infer statistical significance from aggregate scores.

## Independent overlap audit and limits

 The workspace-root audit scripts and results are linked by hashes in the expected-hashes file: `{EXT}`. Exact text, case/whitespace-normalized text, and sorted-token multiset checks found zero records against the 8,199-row challenge and Stage 3 TRAIN/DEV text columns. A separate normalizer training-form audit found 657 exact raw-token form matches across 486 manual rows. These form matches are retained and are not sentence-level leakage findings. A later audit of selected prior diagnostic suites reported zero matches but explicitly is not exhaustive; independently inventory remaining diagnostics before claiming no leakage.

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
$filly = (Resolve-Path .\\Filly).Path
$adapter = Join-Path $filly 'reports\\evaluation\\combined_manual_extension'
$v3 = Join-Path $adapter 'adapter_v3'
$dataset = Join-Path $filly 'reports\\informal_challenge_v1_20261119\\synthetic_challenge_8199.parquet'
$repro = Join-Path $env:TEMP 'filly_manual_adapter_antigravity_repro'
python (Join-Path $adapter 'build_manual_extension.py') --workbook (Join-Path $env:USERPROFILE 'Downloads\\Filly Dataset.xlsx') --evaluation $dataset --output-dir $repro
Get-FileHash -Algorithm SHA256 (Join-Path $repro 'filly_manual_gec_positive_adapted.parquet')
Get-FileHash -Algorithm SHA256 (Join-Path $v3 'filly_manual_gec_positive_adapted.parquet')
```

Compare workbook rows by original Case_ID and exact Raw/Normalized/GEC corrected strings; verify 300 positives per sheet, no count-zero rows, 900 positive rows total, and 900 controls in the exclusion file. Rebuild writes to the fresh temp folder and does not replace v3 evidence.

```powershell
Push-Location (Join-Path $v3 'inference_work')
python .\\runner.py validate --input (Join-Path $v3 'gec_inference_inputs.parquet')
python -m unittest discover -s .\\tests -p 'test_*.py' -v
Pop-Location
Push-Location $adapter
python -m unittest test_manual_extension_adapter -v
Pop-Location
```

Independently compare the first 8,199 rows of `combined_evaluation_dataset.parquet` with the canonical original row-for-row and field-for-field. Check that inference Parquet contains exactly the four permitted columns and exactly one NORM/RAW pair per ID. Verify the detached notebook hash, ZIP hash, every embedded manifest hash, Stage 3 lineage, and model-facing code by inspection. Hash commands are listed in `ANTIGRAVITY_EXPECTED_HASHES.json`.

On a separate clean reproduction copy with identical sibling source trees and pinned files, run the Candidate D steps in order:

```powershell
python .\\Filly\\reports\\evaluation\\combined_manual_extension\\build_manual_extension.py --workbook "$env:USERPROFILE\\Downloads\\Filly Dataset.xlsx" --evaluation .\\Filly\\reports\\informal_challenge_v1_20261119\\synthetic_challenge_8199.parquet --output-dir .\\Filly\\reports\\evaluation\\combined_manual_extension\\adapter_v3
python .\\Filly\\reports\\evaluation\\combined_manual_extension\\adapter_v3\\normalization_work\\prepare_candidate_d_inputs.py
python .\\Filly\\reports\\evaluation\\combined_manual_extension\\adapter_v3\\normalization_work\\build_local_eval_and_inference_inputs.py
python .\\Filly\\reports\\evaluation\\combined_manual_extension\\adapter_v3\\inference_work\\build_bundle.py
```

The Candidate D script and bundle builder fail if outputs already exist; execute these only in a clean copy with preserved relative source paths. Compare generated file hashes to the inventory after confirming code/resource hashes first. ZIP hashes can differ across rebuilds because the internal manifest has a creation timestamp; verify all embedded hashes and the newly detached SHA file.

After the user downloads Colab results, and only then, post-Colab scoring can run:

```powershell
python .\\Filly\\reports\\evaluation\\combined_manual_extension\\scoring_work\\score_combined_evaluation.py --gold .\\Filly\\reports\\evaluation\\combined_manual_extension\\adapter_v3\\local_evaluation_gold.parquet --inference-inputs .\\Filly\\reports\\evaluation\\combined_manual_extension\\adapter_v3\\gec_inference_inputs.parquet --predictions <downloaded-stage3-predictions.parquet> --output-dir <new-post-colab-score-directory>
```

Then independently validate the scorer’s tag coverage and exclusion handling before building Tables 1–10 or running paired t-tests/ANOVA. Do not populate inference-dependent outputs before predictions exist.

## Required reviewer outcome

Return exactly one verdict: `FILLY_COMBINED_EVAL_PREP_VALID` or `FILLY_COMBINED_EVAL_PREP_INVALID`, and list exact evidence or blockers. Until the current ambiguity and scorer-denominator issues and the Colab filename issue are resolved and re-reviewed, the defensible verdict remains `FILLY_COMBINED_EVAL_PREP_INVALID`.
'''
 packet_path=HERE/'ANTIGRAVITY_REVIEW_PACKET.md'
 packet_path.write_text(packet,encoding='utf-8')
 entries['review_packet']={'path':str(packet_path.resolve()),'sha256':sha(packet_path),'bytes':packet_path.stat().st_size}
 inventory['files']=entries
 (HERE/'ANTIGRAVITY_EXPECTED_HASHES.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'expected_hashes':str(HERE/'ANTIGRAVITY_EXPECTED_HASHES.json'),'hash':sha(HERE/'ANTIGRAVITY_EXPECTED_HASHES.json'),'files':len(entries),'combined_rows':combined.num_rows,'inference_rows':inf.num_rows,'bundle_members':len(names),'inner_hash_errors':bad},indent=2))

if __name__=='__main__': main()
