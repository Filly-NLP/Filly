"""Build the v2 supplemental adversarial packet after scorer/runtime corrections."""
from __future__ import annotations
import csv, hashlib, json, zipfile
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
FILLY=HERE.parents[3]
WORKSPACE=FILLY.parent
BASE=FILLY/'reports/evaluation/combined_manual_extension'
V3=BASE/'adapter_v3'
SCORING=BASE/'scoring_work'
LEAK=WORKSPACE/'reports/evaluation/combined_manual_extension/leakage_work'
SIDECAR=V3/'manual_extension_tag_alignment_reassessment_v2.csv'
ASSESSMENT=V3/'tag_coverage_reassessment_v2.json'
MANUAL=V3/'filly_manual_gec_positive_adapted.parquet'
INFERENCE=HERE/'gec_inference_inputs.parquet'
OLD_PACKET=V3/'ANTIGRAVITY_REVIEW_PACKET.md'
OLD_HASHES=V3/'ANTIGRAVITY_EXPECTED_HASHES.json'
SUPP_V1=V3/'ANTIGRAVITY_SUPPLEMENTAL_REVIEW_PACKET.md'
SUPP_HASHES_V1=V3/'ANTIGRAVITY_SUPPLEMENTAL_EXPECTED_HASHES.json'
OLD_BUNDLE=V3/'filly_gec_inference_only_bundle_v3.zip'
NEW_BUNDLE=HERE/'filly_gec_inference_only_bundle.zip'
NEW_NOTEBOOK=HERE/'FILLY_GEC_INFERENCE_ONLY_v4.ipynb'
NEW_NOTEBOOK_HASH=HERE/'FILLY_GEC_INFERENCE_ONLY_v4.sha256'
CHECKPOINT=Path.home()/'Downloads'/'epoch_002.pt'
OUT_MD=HERE/'ANTIGRAVITY_SUPPLEMENTAL_REVIEW_PACKET_v2.md'
OUT_JSON=HERE/'ANTIGRAVITY_SUPPLEMENTAL_EXPECTED_HASHES_v2.json'

EXPECTED={
 'sidecar':'9a9b4d699a9a19305699c75473aad2d557ff24cfe5fe6fdfcabe3a35964852f7',
 'adapted':'88997b7a8aff7ad58f9d207164f2cf55738478cbc862d6f79259741484aaa48b',
 'inference_input':'0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35',
 'new_bundle':'b3471f0a1f7f1b0bb97c5ab9558c165c5fe60efc2da15bcee239c34bf9ea3ca3',
 'new_notebook':'92d7bd94f24a1aac614ceba0ec9ccb840fea436deb6636079d8307aac41467db',
 'checkpoint':'90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449',
 'canonical_dataset':'c9b984f0e986907a6dc0c993a75bc28a2f63238a18d2fcae68416ffc8330ce91',
 'canonical_aligner':'b9fb083ac25a5fc02aab280fdcf8f1366dfdce2220c6a5baa18afdb3dd21bf25',
 'canonical_registry':'ed74685cfaa1f9dc52a111ca125e547c37edbb164c9812034138a80d1c414bcf',
 'scorer':'31b3bb7924b87bbe60535eb036be4005ce13d54fe023b5ca0ae11af08c59f31d',
 'scorer_tests':'fa0177c5edf6b65200a7ddf12084d2465fda700ae38bfff11c0d490e09892fd6',
}

CURRENT={
 'corrected_reference_alignment_sidecar_v2':SIDECAR,
 'reference_alignment_reassessment_v2':ASSESSMENT,
 'adapted_manual_parquet_v3':MANUAL,
 'scorer_revision':SCORING/'score_combined_evaluation.py',
 'scorer_tests':SCORING/'test_scoring_contract.py',
 'experiment_table_builder':SCORING/'build_experiment_tables.py',
 'statistical_analysis_builder':SCORING/'run_statistical_analysis.py',
 'normalizer_training_form_audit':LEAK/'normalizer_form_overlap.csv',
 'normalizer_form_manifest':LEAK/'normalizer_form_overlap_manifest.json',
 'base_vocabulary_form_audit':LEAK/'base_vocabulary_form_overlap.csv',
 'base_vocabulary_manifest':LEAK/'base_vocabulary_form_overlap_manifest.json',
 'base_vocabulary_audit_script':LEAK/'audit_base_vocabulary.py',
 'selected_diagnostic_audit':LEAK/'reviewed_diagnostics_overlap.csv',
 'selected_diagnostic_manifest':LEAK/'reviewed_diagnostics_overlap_manifest.json',
 'selected_diagnostic_audit_script':LEAK/'audit_reviewed_diagnostics.py',
 'sentence_train_dev_overlap_audit':LEAK/'manual_extension_leakage_audit.csv',
 'sentence_train_dev_overlap_manifest':LEAK/'leakage_manifest.json',
 'v3_unapproved_bundle':OLD_BUNDLE,
 'v3_original_packet':OLD_PACKET,
 'v3_original_hashes':OLD_HASHES,
 'supplement_v1_packet':SUPP_V1,
 'supplement_v1_hashes':SUPP_HASHES_V1,
 'v4_bundle':NEW_BUNDLE,
 'v4_detached_notebook':NEW_NOTEBOOK,
 'v4_notebook_hash_file':NEW_NOTEBOOK_HASH,
 'v4_runner':HERE/'inference_work/runner.py',
 'v4_inference_tests':HERE/'inference_work/tests/test_runner_contract.py',
 'v4_inference_input':INFERENCE,
 'v4_local_gold':V3/'local_evaluation_gold.parquet',
 'v4_normalized_rows':V3/'candidate_d_normalized_inputs.parquet',
 'v4_input_manifest':V3/'local_dataset_and_inference_inputs_manifest.json',
 'v4_bundle_builder':HERE/'inference_work/build_bundle.py',
 'stage3_checkpoint':CHECKPOINT,
 'canonical_evaluation':FILLY/'reports/informal_challenge_v1_20261119/synthetic_challenge_8199.parquet',
 'candidate_d_manifest':FILLY/'reports/normalizer_tuning/one_shot_maximal_curated_sweep/candidate_normalizer_manifest.json',
 'base_vocabulary_artifact':FILLY/'backend/normalization/data/base_vocabulary.txt',
 'canonical_aligner':WORKSPACE/'Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119/src/filly_gec/tagging/align.py',
 'canonical_registry':WORKSPACE/'Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119/src/filly_gec/tagging/balarila_registry.py',
 'supplement_v2_builder':HERE/'build_antigravity_supplemental_packet_v2.py',
}

def sha(path:Path)->str:
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()

def main():
 if OUT_MD.exists() or OUT_JSON.exists(): raise FileExistsError('v2 supplement exists; do not overwrite')
 missing=[f'{k}: {p}' for k,p in CURRENT.items() if not p.is_file()]
 if missing: raise FileNotFoundError('\n'.join(missing))
 hashes={k:{'path':str(p.resolve()),'sha256':sha(p),'bytes':p.stat().st_size} for k,p in CURRENT.items()}
 for name,key in [('corrected_reference_alignment_sidecar_v2','sidecar'),('adapted_manual_parquet_v3','adapted'),('v4_inference_input','inference_input'),('v4_bundle','new_bundle'),('v4_detached_notebook','new_notebook'),('stage3_checkpoint','checkpoint'),('canonical_evaluation','canonical_dataset'),('canonical_aligner','canonical_aligner'),('canonical_registry','canonical_registry'),('scorer_revision','scorer'),('scorer_tests','scorer_tests')]:
  if hashes[name]['sha256'].lower()!=EXPECTED[key].lower(): raise ValueError(f'{name} hash mismatch: {hashes[name]["sha256"]}')
 assessment=json.loads(ASSESSMENT.read_text(encoding='utf-8'))
 with SIDECAR.open(encoding='utf-8-sig',newline='') as f: side=list(csv.DictReader(f))
 ids={str(x['sample_id']) for x in side}
 manual_ids={str(x['sample_id']) for x in pq.read_table(MANUAL,columns=['sample_id']).to_pylist()}
 if len(side)!=900 or len(ids)!=900 or ids!=manual_ids or any(x['exact_text_replay']!='True' for x in side): raise ValueError('v2 reference sidecar must cover all manual IDs once with exact replay')
 if assessment.get('alignment_errors')!=0 or assessment.get('exact_text_replay_rows')!=900: raise ValueError('v2 alignment audit report not exact/replay complete')
 classifications=dict(Counter(x['reference_alignment_interpretation'] for x in side))
 if classifications!=assessment['classification_counts']: raise ValueError('v2 report classification totals mismatch')
 with zipfile.ZipFile(NEW_BUNDLE) as z:
  manifest=json.loads(z.read('bundle_file_manifest.json'))
  member_errors=[n for n,d in manifest['files'].items() if hashlib.sha256(z.read(n)).hexdigest()!=d]
  if member_errors: raise ValueError(f'v4 embedded hashes mismatch: {member_errors}')
  if manifest.get('checkpoint_sha256')!=EXPECTED['checkpoint']: raise ValueError('v4 checkpoint pin mismatch')
  v4_input_sha=manifest.get('inference_input_sha256')
  if v4_input_sha!=EXPECTED['inference_input']: raise ValueError('v4 input pin mismatch')
 runner= (HERE/'inference_work/runner.py').read_text(encoding='utf-8')
 notebook=NEW_NOTEBOOK.read_text(encoding='utf-8')
 if 'choices=("float32",), default="float32"' not in runner or 'autocast' not in runner:
  raise ValueError('v4 runner precision contract changed; independently inspect runner')
 if "'--precision', 'float32'" not in notebook: raise ValueError('v4 notebook does not explicitly request FP32')
 scorer_text=CURRENT['scorer_revision'].read_text(encoding='utf-8')
 for needle in ('manual_extension_tag_alignment_reassessment_v2.csv','OUTSIDE_GEC_ONTOLOGY','runtime_ambiguity_note','utf-8-sig'):
  if needle not in scorer_text: raise ValueError(f'latest scorer lacks expected correction marker: {needle}')
 base_vocab=json.loads(CURRENT['base_vocabulary_manifest'].read_text(encoding='utf-8'))
 diag=json.loads(CURRENT['selected_diagnostic_manifest'].read_text(encoding='utf-8'))
 inventory={
  'schema_version':'filly-antigravity-supplemental-hashes-v2',
  'review_status':'INVALID_PENDING_INDEPENDENT_RE_REVIEW',
  'supersedes':['ANTIGRAVITY_REVIEW_PACKET.md tag interpretation','ANTIGRAVITY_SUPPLEMENTAL_REVIEW_PACKET.md bundle/scorer approval status'],
  'preserved_prior_packet_hashes':{'v3_packet':hashes['v3_original_packet']['sha256'],'v3_hashes':hashes['v3_original_hashes']['sha256'],'supplement_v1':hashes['supplement_v1_packet']['sha256'],'supplement_v1_hashes':hashes['supplement_v1_hashes']['sha256']},
  'files':hashes,
  'reference_alignment_classifications':classifications,
  'v2_registered_full_sequence_rows':assessment['registered_full_row_tag_sequence_coverage_rows'],
  'v2_registered_full_sequence_percent':assessment['registered_full_row_tag_sequence_coverage_percent'],
  'v4_inference_bundle':{'sha256':hashes['v4_bundle']['sha256'],'checkpoint_sha256':manifest['checkpoint_sha256'],'input_sha256':v4_input_sha,'precision_contract':'float32 only, no autocast; GPU inference still not run','internal_member_count':len(manifest['files']),'internal_hash_errors':member_errors},
  'v3_inference_bundle_status':'UNAPPROVED_SUPERSEDED: auto precision may use BF16 autocast unlike production FP32 service path; do not upload/run it.',
  'leakage_coverage':{
   'selected_diagnostic_files':len(diag['files']),'selected_diagnostic_matches':len(diag.get('match_records',[])) if isinstance(diag.get('match_records'),list) else sum(diag.get('match_records',{}).values()) if isinstance(diag.get('match_records'),dict) else None,
   'selected_diagnostic_scope':'13 reviewer-named diagnostic files/fields; zero matches; not exhaustive repository-wide.',
   'base_vocabulary_words':base_vocab['vocabulary_word_count'],'base_vocabulary_raw_token_match_records':base_vocab['raw_token_match_records'],'base_vocabulary_rows_with_form_match':base_vocab['rows_with_raw_token_match'],'base_vocabulary_whole_raw_fingerprint_matches':base_vocab['whole_raw_fingerprint_matches'],'base_vocabulary_scope':'word-level overlap is not sentence leakage; vocabulary source uses cp1252.',
  },
  'gpu_inference_run':False,
  'post_colab_scores_exist':False,
  'independent_review_complete':False,
  'verdict':'FILLY_COMBINED_EVAL_PREP_INVALID_PENDING_INDEPENDENT_RE_REVIEW',
 }
 packet=f'''# Supplemental Antigravity review packet v2 — corrected scorer and FP32 inference bundle

**Current verdict: `FILLY_COMBINED_EVAL_PREP_INVALID_PENDING_INDEPENDENT_RE_REVIEW`.** This packet v2 supersedes the original v3 packet’s tag-status interpretation, supplement v1’s scorer assumptions, and the earlier bundle’s precision approval. It preserves all earlier packets and hash inventories as historical files without editing them.

## Corrected reference-alignment sidecar

Use only `adapter_v3/manual_extension_tag_alignment_reassessment_v2.csv` and its `tag_coverage_reassessment_v2.json` for workbook-reference alignment status. The original `manual_extension_tag_audit.csv` and `tag_coverage_report.json` are stale for the 118 deterministic multi-label rows; v2 classifies them as deterministic edit-count conflicts with source `GEC_Error_Count=1`, not inherently ambiguous rows.

The v2 sidecar SHA-256 is `{hashes['corrected_reference_alignment_sidecar_v2']['sha256']}`. It covers all 900 adapted manual IDs exactly once and attests exact text replay on all rows. Its classes are `{json.dumps(classifications,ensure_ascii=False,sort_keys=True)}`. This yields 599 exact single registered tag rows and 101 deterministic multi-edit rows with all registered labels (700/900 = 77.7778% full registered tag-sequence support). The remaining 11 mixed registered/fallback, 6 multi-fallback-only, 182 single fallback, and 1 identity rows are separately disclosed. None of these workbook-reference coverage figures replaces runtime branch alignment coverage. The final per-tag denominator must still come from `system_normalized_input -> grammar_target` and `model_input -> final_output` for the condition actually scored.

The v2 scorer SHA-256 is `{hashes['scorer_revision']['sha256']}`. It requires the sidecar, checks the exact manual-ID join and exact replay, and records the sidecar hash in its future score manifest. It uses the frozen Stage 3 operation scorer for primary sentence/edit metrics. The revision excludes `OUTSIDE_GEC_ONTOLOGY` from family TP matching, avoiding false family true positives when unregistered labels collide. It reports fallback edits separately by exact full aligner label and source span, so differing lexical fallbacks count as FP and FN. Independent review must verify this fix from code and test cases before accepting family metrics.

`SLG-0016` remains an identity alignment even though the source count says it has a GEC error. It supplies no reference-aligned gold edit. `SLG-0060` retains its source hyphen family and `$REPLACE_riyan` tag with discrepancy evidence. The 30 Slang morphology source `NONE/NONE` rows are all retained and classified in the v2 sidecar.

## Authoritative Colab package

The v3 bundle `adapter_v3/filly_gec_inference_only_bundle_v3.zip` is **UNAPPROVED AND SUPERSEDED**. Its `auto` precision mode can enable BF16 autocast on some GPUs, while the production Stage 3 service runs FP32 forwards without autocast. Do not upload or execute that bundle.

Use the v4 bundle `{NEW_BUNDLE}` with SHA-256 `{hashes['v4_bundle']['sha256']}` and detached notebook `{NEW_NOTEBOOK}` with SHA-256 `{hashes['v4_detached_notebook']['sha256']}`. V4 pins the same inference input hash `{v4_input_sha}`, exact checkpoint SHA `{manifest['checkpoint_sha256']}`, and forces `--precision float32`; it keeps the bundle basename `filly_gec_inference_only_bundle.zip` expected by the notebook. The bundle’s {len(manifest['files'])} internal file hashes and checkpoint pin verified while building this packet. Upload the bundle to `MyDrive/FILLY_GEC/evaluation/combined_manual_extension/adapter_v4/filly_gec_inference_only_bundle.zip`, and the checkpoint to the previously pinned exact Stage 3 Drive path. Verify both hashes inside Colab before inference.

The new runner accepts only the four inference columns; input remains 18,198 rows, 9,099 samples, 16,591 exact unique inputs, and 1,607 dedup savings. The local normalized/gold datasets and inference input bytes did not change. No GPU inference has run. Prediction files and post-Colab scores do not exist.

## New leakage coverage

The independent overlap audit checked 13 reviewer-named prior diagnostic files and their named text fields. It found no exact/fingerprint matches. See `{LEAK/'reviewed_diagnostics_overlap_manifest.json'}` and its exact hash in the supplemental inventory. This coverage is bounded and is not an exhaustive repository inventory.

The base normalizer vocabulary audit covered 18,029 words, found no full-raw fingerprint matches, and recorded 9,256 raw-token reuse records across all 900 manual rows. This is word reuse, not sentence leakage. The vocabulary file is encoded with cp1252. Prior checks against the 8,199 evaluation set and Stage 3 TRAIN/DEV plus 657 train-pair/curated form matches are preserved in the original packet and prior supplemental inventory; fuzzy and additional diagnostic-source coverage remains bounded.

## Independent review still required

The reviewer has found and prompted fixes for: stale ambiguity classification, unregistered family false TP risk, and inference precision divergence. This supplement binds the fixes, but no completed independent re-review verdict has been issued yet. Keep status `FILLY_COMBINED_EVAL_PREP_INVALID` until review verifies the revised sidecar/scorer and that FP32 instrumentation follows the production Stage 3 decision path exactly. Verify the scorer’s full row-level exclusion behavior, fallback denominators, runtime branch-specific tag support, family and tag tables, pairing, and output provenance. Do not populate inference-dependent tables or calculate SOP tests until the v4 GPU run and local scoring occur.

## Verification commands (PowerShell)

Run from the workspace root:

```powershell
$v4 = '.\\Filly\\reports\\evaluation\\combined_manual_extension\\adapter_v4'
$scoring = '.\\Filly\\reports\\evaluation\\combined_manual_extension\\scoring_work'
Push-Location (Join-Path $v4 'inference_work')
python .\\runner.py validate --input (Join-Path $v4 'gec_inference_inputs.parquet')
python -m unittest discover -s .\\tests -p 'test_*.py' -v
Pop-Location
Push-Location $scoring
python -c "import test_scoring_contract as t; tests=[(n,f) for n,f in vars(t).items() if n.startswith('test_') and callable(f)]; [f() for n,f in tests]; print(str(len(tests)) + ' focused scorer checks passed')"
Pop-Location
Get-FileHash -Algorithm SHA256 (Join-Path $v4 'filly_gec_inference_only_bundle.zip')
Get-FileHash -Algorithm SHA256 (Join-Path $v4 'FILLY_GEC_INFERENCE_ONLY_v4.ipynb')
Get-FileHash -Algorithm SHA256 '.\\Filly\\reports\\evaluation\\combined_manual_extension\\adapter_v3\\manual_extension_tag_alignment_reassessment_v2.csv'
Get-FileHash -Algorithm SHA256 '.\\Filly\\reports\\evaluation\\combined_manual_extension\\scoring_work\\score_combined_evaluation.py'
```

The complete expected-hash JSON includes original v3 and supplement-v1 hash bindings as provenance. Recompute all listed file hashes and inspect the raw row artifacts; a matching hash proves identity, not scoring correctness. Rebuild sidecars and bundles only in a fresh relative-path reproduction copy because the builders refuse to overwrite prior evidence.

## Required verdict

Return `FILLY_COMBINED_EVAL_PREP_VALID` only if the independent reviewer proves all corrections and remaining scope are sound. Otherwise return `FILLY_COMBINED_EVAL_PREP_INVALID` with exact blockers. Until that re-review is complete, this v2 packet remains `INVALID_PENDING_INDEPENDENT_RE_REVIEW`.
'''
 OUT_MD.write_text(packet,encoding='utf-8')
 hashes['supplemental_packet_v2']={'path':str(OUT_MD.resolve()),'sha256':sha(OUT_MD),'bytes':OUT_MD.stat().st_size}
 final={'schema_version':'filly-antigravity-supplemental-hashes-v2','status':inventory['review_status'],'packet_sha256':sha(OUT_MD),'files':hashes,'inventory':{k:v for k,v in inventory.items() if k!='files'}}
 OUT_JSON.write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'packet':str(OUT_MD),'packet_sha256':sha(OUT_MD),'hash_inventory':str(OUT_JSON),'hash_inventory_sha256':sha(OUT_JSON),'bound_files':len(hashes),'classification_counts':classifications,'v4_bundle_verified_members':len(manifest['files']),'status':final['status']},indent=2))

if __name__=='__main__': main()
