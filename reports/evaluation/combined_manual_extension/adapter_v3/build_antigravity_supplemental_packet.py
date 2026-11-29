"""Bind a supplemental adversarial packet to the revised tag sidecar/scorer."""
from __future__ import annotations
import csv, hashlib, json
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
FILLY=HERE.parents[3]
WORKSPACE=FILLY.parent
BASE=FILLY/'reports/evaluation/combined_manual_extension'
SCORING=BASE/'scoring_work'
EXT=HERE.parent.parent.parent.parent.parent/'reports/evaluation/combined_manual_extension/leakage_work'
OLD_HASHES=HERE/'ANTIGRAVITY_EXPECTED_HASHES.json'
OLD_PACKET=HERE/'ANTIGRAVITY_REVIEW_PACKET.md'
SIDECAR=HERE/'manual_extension_tag_alignment_reassessment_v2.csv'
ASSESSMENT=HERE/'tag_coverage_reassessment_v2.json'
MANUAL=HERE/'filly_manual_gec_positive_adapted.parquet'
GOLD=HERE/'local_evaluation_gold.parquet'
INFERENCE=HERE/'gec_inference_inputs.parquet'
NORMALIZED=HERE/'candidate_d_normalized_inputs.parquet'
BUNDLE=HERE/'filly_gec_inference_only_bundle_v3.zip'
CHECKPOINT=Path.home()/'Downloads'/'epoch_002.pt'
OUT_MD=HERE/'ANTIGRAVITY_SUPPLEMENTAL_REVIEW_PACKET.md'
OUT_JSON=HERE/'ANTIGRAVITY_SUPPLEMENTAL_EXPECTED_HASHES.json'
EXPECTED_SIDECAR='9a9b4d699a9a19305699c75473aad2d557ff24cfe5fe6fdfcabe3a35964852f7'
EXPECTED_SCORER='500adcb9ba299516cad887189b3b5836052f038c8c121ed3f90e99c84d43d751'

CURRENT={
 'revised_scorer':SCORING/'score_combined_evaluation.py',
 'revised_scorer_tests':SCORING/'test_scoring_contract.py',
 'experiment_table_builder':SCORING/'build_experiment_tables.py',
 'statistical_analysis_builder':SCORING/'run_statistical_analysis.py',
 'sidecar_builder':BASE/'reassess_tag_alignment.py',
 'corrected_reference_alignment_sidecar_v2':SIDECAR,
 'corrected_tag_coverage_report_v2':ASSESSMENT,
 'v3_adapted_parquet':MANUAL,
 'v3_normalized_combined_rows':NORMALIZED,
 'v3_local_gold':GOLD,
 'v3_inference_input':INFERENCE,
 'v3_local_input_manifest':HERE/'local_dataset_and_inference_inputs_manifest.json',
 'v3_normalization_manifest':HERE/'normalization_work/normalization_manifest.json',
 'v3_original_tag_audit_stale':HERE/'manual_extension_tag_audit.csv',
 'v3_original_tag_coverage_stale':HERE/'tag_coverage_report.json',
 'v3_original_packet':OLD_PACKET,
 'v3_original_hash_inventory':OLD_HASHES,
 'v3_inference_runner':HERE/'inference_work/runner.py',
 'v3_colab_bundle':BUNDLE,
 'v3_colab_notebook':HERE/'FILLY_GEC_INFERENCE_ONLY_v3.ipynb',
 'canonical_aligner':WORKSPACE/'Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119/src/filly_gec/tagging/align.py',
 'canonical_registry':WORKSPACE/'Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119/src/filly_gec/tagging/balarila_registry.py',
 'canonical_existing_evaluation':FILLY/'reports/informal_challenge_v1_20261119/synthetic_challenge_8199.parquet',
 'candidate_d_manifest':FILLY/'reports/normalizer_tuning/one_shot_maximal_curated_sweep/candidate_normalizer_manifest.json',
 'source_workbook':Path.home()/'Downloads'/'Filly Dataset.xlsx',
 'stage3_checkpoint':CHECKPOINT,
 'sentence_leakage_audit':EXT/'manual_extension_leakage_audit.csv',
 'sentence_leakage_manifest':EXT/'leakage_manifest.json',
 'normalizer_form_audit':EXT/'normalizer_form_overlap.csv',
 'diagnostic_overlap_audit':EXT/'diagnostic_overlap.csv',
}

def digest(path:Path)->str:
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
 return h.hexdigest()

def main():
 if OUT_MD.exists() or OUT_JSON.exists():
  raise FileExistsError('Supplemental packet already exists; preserve it and version a new supplement.')
 absent=[f'{k}: {p}' for k,p in CURRENT.items() if not p.is_file()]
 if absent: raise FileNotFoundError('\n'.join(absent))
 sidecar_hash=digest(SIDECAR); scorer_hash=digest(CURRENT['revised_scorer'])
 if sidecar_hash!=EXPECTED_SIDECAR: raise ValueError(f'Unexpected v2 sidecar hash: {sidecar_hash}')
 if scorer_hash!=EXPECTED_SCORER: raise ValueError(f'Unexpected scorer revision hash: {scorer_hash}')
 report=json.loads(ASSESSMENT.read_text(encoding='utf-8'))
 if report.get('adapted_parquet_changed') is not False or report.get('input_sha256')!='88997b7a8aff7ad58f9d207164f2cf55738478cbc862d6f79259741484aaa48b':
  raise ValueError('corrected sidecar is not bound to the frozen adapter v3 Parquet')
 if report.get('exact_text_replay_rows')!=900 or report.get('alignment_errors')!=0:
  raise ValueError('reference reassessment does not attest exact replay for all 900 rows')
 with SIDECAR.open(encoding='utf-8-sig',newline='') as f:
  side_rows=list(csv.DictReader(f))
 side_by_id={r['sample_id']:r for r in side_rows}
 if len(side_rows)!=900 or len(side_by_id)!=900 or any(r['exact_text_replay']!='True' for r in side_rows):
  raise ValueError('sidecar row coverage, uniqueness, or exact replay validation failed')
 manual_rows=pq.read_table(MANUAL).to_pylist()
 manual_ids={str(r['sample_id']) for r in manual_rows}
 if manual_ids!=set(side_by_id): raise ValueError('sidecar IDs differ from the adapted manual rows')
 classifications=dict(Counter(r['reference_alignment_interpretation'] for r in side_rows))
 if classifications!=report.get('classification_counts'):
  raise ValueError('sidecar classification counts differ from its report')
 old_inventory=json.loads(OLD_HASHES.read_text(encoding='utf-8'))
 current_files={k:{'path':str(p.resolve()),'sha256':digest(p),'bytes':p.stat().st_size} for k,p in CURRENT.items()}
 if b'grammar_target' in CURRENT['v3_inference_input'].read_bytes():
  raise ValueError('inference input has forbidden gold field bytes')
 scorer_text=CURRENT['revised_scorer'].read_text(encoding='utf-8')
 for required in ('load_tag_reassessment','manual_extension_tag_alignment_reassessment_v2.csv','utf-8-sig','runtime_ambiguity_note'):
  if required not in scorer_text: raise ValueError(f'revised scorer missing expected sidecar/denominator behavior: {required}')
 inventory={
  'schema_version':'filly-antigravity-supplemental-hashes-v1',
  'review_status':'INVALID_PENDING_INDEPENDENT_RE_REVIEW',
  'scope':'Supplemental delta to the original adapter_v3 packet. Original v3 packet and inventory remain unchanged and are included as historical hashes.',
  'original_packet_inventory_sha256':digest(OLD_HASHES),
  'original_packet_sha256':digest(OLD_PACKET),
  'prior_inventory_entries':old_inventory.get('files',{}),
  'current_supplemental_files':current_files,
  'fixed_expected_hashes':{'corrected_reference_alignment_sidecar_v2':EXPECTED_SIDECAR,'revised_scorer':EXPECTED_SCORER},
  'reference_reassessment_counts':report['classification_counts'],
  'coverage_interpretation':{
   'exact_single_registered_rows':report['classification_counts']['EXACT_SINGLE_REGISTERED_TAG'],
   'deterministic_multi_edit_all_registered_rows':report['classification_counts']['EXACT_MULTIPLE_REGISTERED_TAGS_DETERMINISTIC'],
   'registered_full_row_tag_sequence_rows':report['registered_full_row_tag_sequence_coverage_rows'],
   'registered_full_row_tag_sequence_coverage_percent':report['registered_full_row_tag_sequence_coverage_percent'],
   'mixed_registered_and_fallback_rows':report['classification_counts']['EXACT_MULTI_EDIT_MIXED_REGISTERED_AND_FALLBACK'],
   'multi_edit_fallback_only_rows':report['classification_counts']['EXACT_MULTI_EDIT_UNREGISTERED_FALLBACK_ONLY'],
   'single_edit_fallback_rows':report['classification_counts']['EXACT_SINGLE_UNREGISTERED_FALLBACK'],
   'identity_rows':report['classification_counts']['IDENTITY_ALIGNMENT_NO_GOLD_EDIT'],
   'multi_edit_rows_are_not_intrinsically_ambiguous':True,
   'runtime_condition_tag_coverage_is_still_to_be_derived_after_inference':True,
  },
  'unchanged_outputs':{'manual_adapted_parquet_sha256':digest(MANUAL),'candidate_d_normalized_rows_sha256':digest(NORMALIZED),'inference_input_sha256':digest(INFERENCE)},
  'inference_status':'No GPU inference or prediction artifact is part of this supplement; Experiment Paper files remain templates.',
  'review_verdict':'FILLY_COMBINED_EVAL_PREP_INVALID_PENDING_INDEPENDENT_RE_REVIEW',
 }
 packet=f'''# Supplemental Antigravity review packet — corrected tag status and scorer

**Current verdict: `FILLY_COMBINED_EVAL_PREP_INVALID_PENDING_INDEPENDENT_RE_REVIEW`.** This supplement explicitly supersedes the original v3 packet’s tag-status interpretation and scorer assumptions by binding the corrected workbook-reference alignment sidecar and revised scorer. It does not replace or edit the original v3 packet. The original v3 packet and hash inventory remain unchanged historical artifacts and are included in the supplemental inventory by exact hash.

## What changed since the v3 packet

The adapter’s source rows, source gold values, selected IDs, and Candidate D outputs did not change. The original v3 `manual_extension_tag_audit.csv` and `tag_coverage_report.json` are stale for the 118 rows with multiple deterministic alignment labels: they represented those rows as ambiguous/unresolved. Use only the v2 correction sidecar and reassessment report in this supplement for `Normalized -> GEC corrected` reference-alignment status.

The corrected sidecar is `{SIDECAR}` (SHA-256 `{sidecar_hash}`), bound to the 900-row adapter Parquet SHA-256 `88997b7a8aff7ad58f9d207164f2cf55738478cbc862d6f79259741484aaa48b`. It has one row per manual sample ID and exact text replay for all 900 rows. Its independent summary is `{ASSESSMENT}` (SHA-256 `{digest(ASSESSMENT)}`).

Classification counts are: 599 exact single registered tag; 101 exact deterministic multi-edit rows containing registered labels; 11 multi-edit rows mixing registered and unregistered fallback labels; 6 multi-edit rows with fallback labels only; 182 single-edit rows with unregistered fallback labels; and 1 identity alignment for SLG-0016. The 118 multi-edit rows are a discrepancy with source `GEC_Error_Count=1`; a multi-edit alignment is deterministic evidence and is not intrinsically ambiguous. The fully registered tag-sequence support is 700/900 (77.7778%); the 599/900 (66.5556%) figure is singleton-only support. The mixed and fallback cases remain explicitly separate. Do not treat either percentage as the normalized runtime branch’s coverage: runtime gold tags must be derived separately from `system_normalized_input -> grammar_target` after inference.

SLG-0016 remains an identity reference alignment despite the source declaring a positive GEC error. Preserve the source conflict; it contributes no reference-aligned gold edit. The 30 source `NONE/NONE` Slang morphology rows are still represented in the sidecar classifications. SLG-0060 remains source family “Wrong use of hyphens” with source tag `$REPLACE_riyan`; source and derived evidence are both retained.

## Revised scorer binding

The revised scorer SHA-256 is `{scorer_hash}`. Its defaults point to the v3 local gold, four-column input, `adapter_v3/stage3_predictions.parquet`, and `adapter_v3/post_colab_scores`. It requires the v2 sidecar for manual rows, joins on exact `sample_id` with one-to-one coverage, reads its UTF-8 BOM safely, and records the sidecar hash in its eventual evaluation manifest. The scorer uses the pinned Stage 3 operation scorer for primary overall edit scores across tokenizable rows; ontology-tag metrics use successful canonical source-to-target and source-to-output alignments and registered labels. Unregistered fallback edits remain disclosed in the separate coverage/full-label outputs. The supplemental hash inventory records the current scorer and test file hashes.

This revision has not been independently re-reviewed yet. The required review must test the actual runtime `system_normalized_input -> grammar_target` gold alignment denominator, whether all tokenizable rows are scored by the primary edit scorer, per-tag exclusions, `OUTSIDE_GEC_ONTOLOGY` family treatment, SLG-0016, and condition-source semantics. Do not treat passing unit tests or this packet’s hashes as proof of validity.

## Files and provenance unchanged

Candidate D remains `candidate_D_maximal_curated_one_total_per_sentence`: maximal curated mapping set, confidence margin 3, at most one normalization operation per sentence. Its hash-bound local output remains `{NORMALIZED}` (9,099 rows, SHA-256 `{digest(NORMALIZED)}`). The four-column model-facing input remains `{INFERENCE}` (18,198 NORM/RAW rows, SHA-256 `{digest(INFERENCE)}`); local gold remains separate. The 8,199 source rows retain `PRELIMINARY_SYNTHETIC_TUNING`; the 900 workbook positives retain `FILLY_MANUAL_GEC_POSITIVE_EXTENSION`.

The original v3 inference bundle/notebook are unchanged. The notebook’s expected ZIP filename still differs from the delivered `_v3.zip` filename; upload it to `MyDrive/FILLY_GEC/evaluation/combined_manual_extension/adapter_v3/filly_gec_inference_only_bundle.zip` without altering bytes, then verify the exact pinned hash. The Stage 3 checkpoint remains `epoch_002.pt`, SHA-256 `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`.

No GPU inference or prediction artifact exists in this supplement. The Experiment Paper tables under `post_colab_scores/experiment_tables` remain `PENDING_COLAB_INFERENCE`; no post-Colab metric or inferential result has been produced. The overlap checks are still bounded and incomplete for remaining diagnostic/tuning suites; inspect the original packet and its hash inventory for the audit coverage and caveats.

## Reproduction commands

Run from the workspace root. These generators refuse to overwrite existing files, so reproduce in a fresh clean copy of the same relative project tree.

```powershell
python .\\Filly\\reports\\evaluation\\combined_manual_extension\\reassess_tag_alignment.py
Push-Location .\\Filly\\reports\\evaluation\\combined_manual_extension\\scoring_work
python -m unittest test_scoring_contract -v
Pop-Location
```

The reassessment requires the exact adapter v3 Parquet and canonical Stage 3 aligner/registry hashes. It writes only the v2 sidecar and report in a clean reproduction copy. Independently verify 900 unique IDs, exact replay, all classification counts, the SLG-0016 identity, the 118 count-versus-aligned-edit discrepancy, and tag/family counts from raw edit traces.

```powershell
$v3 = '.\\Filly\\reports\\evaluation\\combined_manual_extension\\adapter_v3'
Get-FileHash -Algorithm SHA256 (Join-Path $v3 'manual_extension_tag_alignment_reassessment_v2.csv')
Get-FileHash -Algorithm SHA256 '.\\Filly\\reports\\evaluation\\combined_manual_extension\\scoring_work\\score_combined_evaluation.py'
python (Join-Path $v3 'inference_work\\runner.py') validate --input (Join-Path $v3 'gec_inference_inputs.parquet')
```

The complete supplemental inventory lists the current file paths and SHA-256 values. Recompute them independently. Hashes identify bytes and do not establish that the alignment or scoring interpretation is correct.

## Threats for the independent reviewer

Assume the integration remains wrong until proven otherwise. Check target/reference leakage, wrong Candidate D provenance, row drift, source-control contamination, invented tags, false ambiguity, source error count versus deterministic multiple aligned edits, undercounting/overcounting per-tag denominators, fallback-label handling, source-stratum pooling, common-source condition semantics, F0.5 and ERR formulas, leakage coverage, unsupported statistical claims, the Colab bundle filename/hash, and inference decision equivalence. Return `FILLY_COMBINED_EVAL_PREP_VALID` only after every blocker is resolved; otherwise return `FILLY_COMBINED_EVAL_PREP_INVALID` with exact evidence.
'''
 OUT_MD.write_text(packet,encoding='utf-8')
 current_files['supplemental_packet']={'path':str(OUT_MD.resolve()),'sha256':digest(OUT_MD),'bytes':OUT_MD.stat().st_size}
 supplemental={
  'schema_version':'filly-antigravity-supplemental-hashes-v1',
  'review_status':'INVALID_PENDING_INDEPENDENT_RE_REVIEW',
  'packet_sha256':digest(OUT_MD),
  'files':current_files,
  'prior_v3_inventory':{'path':str(OLD_HASHES.resolve()),'sha256':digest(OLD_HASHES),'meaning':'Historical pre-correction packet inventory; its original tag-status interpretation is superseded by the v2 reassessment sidecar.'},
  'classification_counts':classifications,
  'coverage':inventory['coverage_interpretation'],
  'verdict':'FILLY_COMBINED_EVAL_PREP_INVALID_PENDING_INDEPENDENT_RE_REVIEW',
 }
 OUT_JSON.write_text(json.dumps(supplemental,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'packet':str(OUT_MD),'packet_sha256':digest(OUT_MD),'hashes':str(OUT_JSON),'hashes_sha256':digest(OUT_JSON),'files':len(current_files),'sidecar_rows':len(side_rows),'classification_counts':classifications,'review_status':supplemental['review_status']},indent=2))

if __name__=='__main__': main()
