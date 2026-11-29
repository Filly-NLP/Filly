"""Build final preparation review record v2.3 without changing earlier packets."""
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
DEV=LEAK/'dev_review'
OUT_MD=HERE/'ANTIGRAVITY_FINAL_REVIEW_v2_3.md'
OUT_JSON=HERE/'ANTIGRAVITY_FINAL_REVIEW_HASHES_v2_3.json'

FILES={
 'packet_builder':Path(__file__),
 'original_v3_packet':V3/'ANTIGRAVITY_REVIEW_PACKET.md',
 'original_v3_hashes':V3/'ANTIGRAVITY_EXPECTED_HASHES.json',
 'supplement_v2_packet':HERE/'ANTIGRAVITY_SUPPLEMENTAL_REVIEW_PACKET_v2.md',
 'supplement_v2_hashes':HERE/'ANTIGRAVITY_SUPPLEMENTAL_EXPECTED_HASHES_v2.json',
 'supplement_v2_1_packet':HERE/'ANTIGRAVITY_SUPPLEMENTAL_REVIEW_PACKET_v2_1.md',
 'supplement_v2_1_hashes':HERE/'ANTIGRAVITY_SUPPLEMENTAL_EXPECTED_HASHES_v2_1.json',
 'supplement_v2_2_packet':HERE/'ANTIGRAVITY_SUPPLEMENTAL_REVIEW_PACKET_v2_2.md',
 'supplement_v2_2_hashes':HERE/'ANTIGRAVITY_SUPPLEMENTAL_EXPECTED_HASHES_v2_2.json',
 'workbook_source':Path.home()/'Downloads'/'Filly Dataset.xlsx',
 'adapted_workbook_v3':V3/'Filly_Dataset_GEC_Positive_Adapted.xlsx',
 'adapted_parquet_v3':V3/'filly_manual_gec_positive_adapted.parquet',
 'adapter_quality_audit':V3/'manual_extension_data_quality_audit.json',
 'adapted_tag_audit_stale':V3/'manual_extension_tag_audit.csv',
 'tag_reassessment_sidecar_v2':V3/'manual_extension_tag_alignment_reassessment_v2.csv',
 'tag_reassessment_report_v2':V3/'tag_coverage_reassessment_v2.json',
 'candidate_d_normalized_rows':V3/'candidate_d_normalized_inputs.parquet',
 'combined_evaluation_dataset':V3/'combined_evaluation_dataset.parquet',
 'local_evaluation_gold':V3/'local_evaluation_gold.parquet',
 'normalization_manifest':V3/'normalization_work/normalization_manifest.json',
 'local_inputs_manifest':V3/'local_dataset_and_inference_inputs_manifest.json',
 'inference_input_v4':HERE/'gec_inference_inputs.parquet',
 'candidate_d_freeze_manifest':FILLY/'reports/normalizer_tuning/one_shot_maximal_curated_sweep/candidate_normalizer_manifest.json',
 'candidate_d_frozen_artifact':FILLY/'reports/normalizer_tuning/one_shot_maximal_curated_sweep/candidate_normalizer_inputs.parquet',
 'candidate_d_mapping_set':FILLY/'reports/normalizer_tuning/one_shot_maximal_curated_sweep/maximal_mapping_set.json',
 'canonical_existing_dataset':FILLY/'reports/informal_challenge_v1_20261119/synthetic_challenge_8199.parquet',
 'canonical_aligner':WORKSPACE/'Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119/src/filly_gec/tagging/align.py',
 'canonical_tag_registry':WORKSPACE/'Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119/src/filly_gec/tagging/balarila_registry.py',
 'scorer':SCORING/'score_combined_evaluation.py',
 'scorer_tests':SCORING/'test_scoring_contract.py',
 'experiment_table_builder':SCORING/'build_experiment_tables.py',
 'statistical_analysis_builder':SCORING/'run_statistical_analysis.py',
 'v4_bundle':HERE/'filly_gec_inference_only_bundle.zip',
 'v4_notebook':HERE/'FILLY_GEC_INFERENCE_ONLY_v4.ipynb',
 'v4_notebook_hash_file':HERE/'FILLY_GEC_INFERENCE_ONLY_v4.sha256',
 'v4_runner':HERE/'inference_work/runner.py',
 'v4_runner_tests':HERE/'inference_work/tests/test_runner_contract.py',
 'checkpoint':Path.home()/'Downloads'/'epoch_002.pt',
 'remaining_source_audit_script':DEV/'audit_remaining_sources.py',
 'remaining_source_overlaps':DEV/'remaining_diagnostic_overlaps.csv',
 'remaining_source_manifest':DEV/'remaining_diagnostic_overlap_manifest.json',
 'validation_baseline':FILLY/'backend/reports/normalizer_validation_baseline.json',
 'selected_diagnostic_manifest':LEAK/'reviewed_diagnostics_overlap_manifest.json',
 'base_vocabulary_manifest':LEAK/'base_vocabulary_form_overlap_manifest.json',
 'normalizer_form_manifest':LEAK/'normalizer_form_overlap_manifest.json',
}
TABLE_DIR=BASE/'post_colab_scores/experiment_tables'
TABLES={p.stem:p for p in sorted(TABLE_DIR.glob('table_*.csv'))}

EXPECTED={
 'workbook_source':'242d2789888fd284ff05dcf4b43ab44ec0ab7bb3986bcfaaefac3b78e9eb356b',
 'adapted_parquet_v3':'88997b7a8aff7ad58f9d207164f2cf55738478cbc862d6f79259741484aaa48b',
 'tag_reassessment_sidecar_v2':'9a9b4d699a9a19305699c75473aad2d557ff24cfe5fe6fdfcabe3a35964852f7',
 'candidate_d_normalized_rows':'fd3f72cb8bec6c4b05aa190ff9d548165bface1714051af6493150aaf8166176',
 'inference_input_v4':'0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35',
 'canonical_existing_dataset':'c9b984f0e986907a6dc0c993a75bc28a2f63238a18d2fcae68416ffc8330ce91',
 'canonical_aligner':'b9fb083ac25a5fc02aab280fdcf8f1366dfdce2220c6a5baa18afdb3dd21bf25',
 'canonical_tag_registry':'ed74685cfaa1f9dc52a111ca125e547c37edbb164c9812034138a80d1c414bcf',
 'scorer':'31b3bb7924b87bbe60535eb036be4005ce13d54fe023b5ca0ae11af08c59f31d',
 'v4_bundle':'b3471f0a1f7f1b0bb97c5ab9558c165c5fe60efc2da15bcee239c34bf9ea3ca3',
 'v4_notebook':'92d7bd94f24a1aac614ceba0ec9ccb840fea436deb6636079d8307aac41467db',
 'checkpoint':'90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449',
}

def sha(p:Path)->str:
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 if OUT_MD.exists() or OUT_JSON.exists():raise FileExistsError('v2.3 review record already exists; preserve it and version a new record')
 required={**FILES,**TABLES}
 missing=[f'{k}: {p}' for k,p in required.items() if not p.is_file()]
 if missing:raise FileNotFoundError('\n'.join(missing))
 hashes={k:{'path':str(p.resolve()),'sha256':sha(p),'bytes':p.stat().st_size} for k,p in required.items()}
 for key,expected in EXPECTED.items():
  if hashes[key]['sha256'].lower()!=expected.lower():raise ValueError(f'{key} hash mismatch: {hashes[key]["sha256"]}')
 normalized=pq.read_table(FILES['candidate_d_normalized_rows'])
 gold=pq.read_table(FILES['local_evaluation_gold'])
 inferred=pq.read_table(FILES['inference_input_v4'])
 if inferred.schema.names!=['inference_id','sample_id','condition','model_input'] or inferred.num_rows!=18198:raise ValueError('inference-only file schema/support mismatch')
 if normalized.num_rows!=9099 or gold.num_rows!=9099:raise ValueError('combined local dataset/gold support mismatch')
 with FILES['tag_reassessment_sidecar_v2'].open(encoding='utf-8-sig',newline='') as f: side=list(csv.DictReader(f))
 side_ids={r['sample_id'] for r in side}
 manual_ids={r['sample_id'] for r in pq.read_table(FILES['adapted_parquet_v3'],columns=['sample_id']).to_pylist()}
 if len(side)!=900 or len(side_ids)!=900 or side_ids!=manual_ids or any(r['exact_text_replay']!='True' for r in side):raise ValueError('reference sidecar support or replay mismatch')
 sideclass=dict(Counter(r['reference_alignment_interpretation'] for r in side))
 report=json.loads(FILES['tag_reassessment_report_v2'].read_text(encoding='utf-8'))
 if sideclass!=report['classification_counts'] or report['alignment_errors']!=0:raise ValueError('sidecar classification/report mismatch')
 overlap=json.loads(FILES['remaining_source_manifest'].read_text(encoding='utf-8'))
 if overlap['manual_positive_cases']!=900 or overlap['normalizer_validation_source']['validation_row_count']!=78 or overlap['normalizer_validation_source']['reserved_row_count']!=20 or overlap['normalizer_validation_source']['reserved_row_values_decoded_or_parsed']!=0:raise ValueError('new source audit selective-safety scope changed')
 with zipfile.ZipFile(FILES['v4_bundle']) as z:
  bm=json.loads(z.read('bundle_file_manifest.json'))
  errors=[n for n,d in bm['files'].items() if hashlib.sha256(z.read(n)).hexdigest()!=d]
  if errors or bm.get('checkpoint_sha256')!=EXPECTED['checkpoint'] or bm.get('inference_input_sha256')!=EXPECTED['inference_input_v4']:raise ValueError(f'v4 bundle hashes failed: {errors}')
 if any(x in FILES['v4_runner'].read_text(encoding='utf-8') for x in ('grammar_target','normalized_reference')):raise ValueError('model-facing runner mentions gold fields')
 outputs=BASE/'colab_results'
 predictions_found=outputs.exists() and any(outputs.rglob('*predictions*.parquet'))
 scored=(BASE/'post_colab_scores/paired_row_metrics.parquet').exists()
 md=f'''# Final independent review record v2.3

**Independent verdict: `FILLY_COMBINED_EVAL_PREP_VALID`.** The reviewer completed a re-review after the v2 reference sidecar, revised scorer, v4 FP32 bundle, and remaining-source audits were bound. This verdict covers the validity of evaluation preparation. It does not claim that GPU inference or post-Colab scoring has run.

## Evidence scope confirmed by the reviewer

The reviewer verified the corrected v2.2 audit bindings, v2 reference sidecar, corrected scorer, and v4 inference package. Specifically, review confirmed 900 accepted positive workbook rows, 300 per noise type, no GEC-clean controls in the adapted subset, and source-to-adapted text unchanged. The reference sidecar covers all 900 manual IDs with exact text replay. It distinguishes 599 single registered tags, 101 deterministic multi-edit registered sequences, 11 mixed registered/fallback sequences, 6 multi-edit fallback-only, 182 single fallback, and one identity alignment. Multiple deterministic edits are not treated as ambiguous. The known `SLG-0016`, 30 `NONE/NONE` Slang morphology rows, and `SLG-0060` mismatch remain disclosed.

The scorer uses exact full-label/source-span matching for fallback edit diagnostics; unregistered edits cannot create generic family true positives. Overall operation scores remain separate from ontology tag/family coverage. Runtime tag coverage is determined from the actual branch source-to-target and source-to-output alignments. The scorer and source rows have hash bindings in the companion inventory.

The reviewer verified that the 78 allowed normalizer-validation rows matched their signed row-payload SHA (`58cbe74dee8e4b120ffd4f4d02b59b8b894132f09d10e539c5046337eb531f71`), while all 20 reserved values were left undecoded and unparsed. The audit records 1,525 exact word-form reuse matches with manual text; these are lexical overlaps, not full-sentence leakage. It also checks the sample manifest and seven duplicate-data files, with no exact, case/whitespace, or token-fingerprint matches in those sources. These audits are scoped, not a repository-wide exhaustive inventory.

The reviewer verified the v4 bundle’s FP32-only contract, 19 internal asset hashes, checkpoint SHA, and inference-input SHA. The model-facing Parquet contains only `inference_id`, `sample_id`, `condition`, and `model_input`; the inference runner has no gold field access. The prior v3 auto-precision bundle remains unapproved and superseded.

## Current preparation inputs

The existing source is the 8,199-row `PRELIMINARY_SYNTHETIC_TUNING` challenge, which was used for Candidate D tuning; it is not a held-out confirmatory test. The 900 manual positives are separately labeled `FILLY_MANUAL_GEC_POSITIVE_EXTENSION`. Frozen Candidate D outputs cover 9,099 rows and have been hash/replay validated. The v4 inference input has 18,198 paired rows: one NORM and one RAW row per sample, 16,591 unique exact strings, and 1,607 exact input-string dedup savings. Input hashes and current artifact paths are listed in the companion inventory.

## Explicit limitations

**Excel visual QA was not performed.** Programmatic sheet, header, value, and source-preservation checks passed, but Excel rendering/desktop review was unavailable. Column widths, wrapping, readability, print layout, and other visual presentation remain unverified.

**No GPU inference or post-Colab scoring has run.** No Stage 3 prediction file, paired score file, final metric table, paired t-test, or ANOVA result exists. The experiment-table CSVs remain pending templates. This valid preparation verdict does not assert model performance or statistical significance.

The train/validation overlap audits cover the named artifacts and recognized fields recorded in the inventory. They do not establish that every file or diagnostic in the repository was searched. The 78-row validation set is prior normalizer tuning/validation data; its lexical overlaps are not held-out evidence. All examples were retained.

## Reproduction pointers

From the workspace root, use `ANTIGRAVITY_SUPPLEMENTAL_REVIEW_PACKET_v2_2.md` and its companion hash inventory for the selective validation/source-overlap reproduction commands. For the v4 inference input, resolve the v4 path before changing directories:

```powershell
$v4 = (Resolve-Path '.\\Filly\\reports\\evaluation\\combined_manual_extension\\adapter_v4').Path
Push-Location (Join-Path $v4 'inference_work')
python .\\runner.py validate --input (Join-Path $v4 'gec_inference_inputs.parquet')
python -m unittest discover -s .\\tests -p 'test_*.py' -v
Pop-Location
```

Recompute every hash in `ANTIGRAVITY_FINAL_REVIEW_HASHES_v2_3.json`, compare the bundle’s internal manifest, and retain the independent reviewer’s verdict with these explicit visual and execution limitations.
'''
 OUT_MD.write_text(md,encoding='utf-8')
 hashes['final_review_record_v2_3']={'path':str(OUT_MD.resolve()),'sha256':sha(OUT_MD),'bytes':OUT_MD.stat().st_size}
 final={'schema_version':'filly-antigravity-final-review-hashes-v2.3','independent_verdict':'FILLY_COMBINED_EVAL_PREP_VALID','verdict_scope':'evaluation preparation only; no GPU inference or post-Colab scoring claim','files':hashes,'counts':{'manual_positive_rows':900,'per_noise':{'SLANG':300,'ABBREVIATION':300,'SPELLING_VARIATION':300},'controls_excluded':900,'combined_rows':normalized.num_rows,'inference_rows':inferred.num_rows,'unique_model_inputs':16591,'dedup_savings':1607,'tag_reassessment_rows':len(side),'full_registered_tag_sequence_rows':report['registered_full_row_tag_sequence_coverage_rows'],'validation_rows_decoded':78,'reserved_rows_not_decoded':20,'validation_word_form_match_records':1525,'reviewed_remaining_diagnostic_sources':len(overlap['diagnostic_sources']),'remaining_diagnostic_overlap_records':0,'v4_bundle_members':len(bm['files'])},'limitations':{'excel_visual_qa':'NOT_PERFORMED','gpu_inference':'NOT_RUN','post_colab_scoring':'NOT_RUN','repo_wide_leakage_inventory':'NOT_EXHAUSTIVE'},'prediction_artifact_found':bool(predictions_found),'paired_score_artifact_found':bool(scored),'experiment_tables':{k:'TEMPLATE_PENDING_INFERENCE' for k in TABLES},'v4_bundle_internal_hash_errors':errors,'supersedes':['pending-review verdict status in v2/v2.1/v2.2 addenda for verdict only; original raw artifacts and hashes remain preserved']}
 OUT_JSON.write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'packet':str(OUT_MD),'packet_sha256':sha(OUT_MD),'hashes':str(OUT_JSON),'hashes_sha256':sha(OUT_JSON),'review_verdict':final['independent_verdict'],'prediction_artifact_found':bool(predictions_found),'paired_score_artifact_found':bool(scored),'bundle_internal_hash_errors':errors},indent=2))

if __name__=='__main__':main()
