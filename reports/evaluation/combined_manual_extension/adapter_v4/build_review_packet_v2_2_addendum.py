"""Bind the remaining-source audit to an additive review-packet addendum."""
from __future__ import annotations
import csv, hashlib, json, zipfile
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
FILLY=HERE.parents[3]
WORKSPACE=FILLY.parent
BASE=FILLY/'reports/evaluation/combined_manual_extension'
V3=BASE/'adapter_v3'
V4=HERE
SCORING=BASE/'scoring_work'
DEV=WORKSPACE/'reports/evaluation/combined_manual_extension/leakage_work/dev_review'
V2=V4/'ANTIGRAVITY_SUPPLEMENTAL_REVIEW_PACKET_v2.md'
V2H=V4/'ANTIGRAVITY_SUPPLEMENTAL_EXPECTED_HASHES_v2.json'
V21=V4/'ANTIGRAVITY_SUPPLEMENTAL_REVIEW_PACKET_v2_1.md'
V21H=V4/'ANTIGRAVITY_SUPPLEMENTAL_EXPECTED_HASHES_v2_1.json'
OUT_MD=V4/'ANTIGRAVITY_SUPPLEMENTAL_REVIEW_PACKET_v2_2.md'
OUT_JSON=V4/'ANTIGRAVITY_SUPPLEMENTAL_EXPECTED_HASHES_v2_2.json'
MANIFEST=DEV/'remaining_diagnostic_overlap_manifest.json'
OVERLAPS=DEV/'remaining_diagnostic_overlaps.csv'
WORKBOOK=Path.home()/'Downloads'/'Filly Dataset.xlsx'
CHECKPOINT=Path.home()/'Downloads'/'epoch_002.pt'

FILES={
 'packet_v2':V2,'hashes_v2':V2H,'addendum_v2_1':V21,'hashes_v2_1':V21H,
 'remaining_source_audit_script':DEV/'audit_remaining_sources.py',
 'remaining_source_overlap_csv':OVERLAPS,
 'remaining_source_overlap_manifest':MANIFEST,
 'normalizer_validation_baseline':FILLY/'backend/reports/normalizer_validation_baseline.json',
 'workbook':WORKBOOK,
 'manual_adapted_parquet':V3/'filly_manual_gec_positive_adapted.parquet',
 'candidate_d_normalized_rows':V3/'candidate_d_normalized_inputs.parquet',
 'inference_input_v4':V4/'gec_inference_inputs.parquet',
 'local_gold':V3/'local_evaluation_gold.parquet',
 'sidecar_v2':V3/'manual_extension_tag_alignment_reassessment_v2.csv',
 'scorer':SCORING/'score_combined_evaluation.py',
 'scorer_tests':SCORING/'test_scoring_contract.py',
 'bundle_v4':V4/'filly_gec_inference_only_bundle.zip',
 'notebook_v4':V4/'FILLY_GEC_INFERENCE_ONLY_v4.ipynb',
 'runner_v4':V4/'inference_work/runner.py',
 'checkpoint':CHECKPOINT,
 'canonical_dataset':FILLY/'reports/informal_challenge_v1_20261119/synthetic_challenge_8199.parquet',
}
EXPECTED={
 'workbook':'242d2789888fd284ff05dcf4b43ab44ec0ab7bb3986bcfaaefac3b78e9eb356b',
 'manual_adapted_parquet':'88997b7a8aff7ad58f9d207164f2cf55738478cbc862d6f79259741484aaa48b',
 'candidate_d_normalized_rows':'fd3f72cb8bec6c4b05aa190ff9d548165bface1714051af6493150aaf8166176',
 'inference_input_v4':'0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35',
 'sidecar_v2':'9a9b4d699a9a19305699c75473aad2d557ff24cfe5fe6fdfcabe3a35964852f7',
 'scorer':'31b3bb7924b87bbe60535eb036be4005ce13d54fe023b5ca0ae11af08c59f31d',
 'bundle_v4':'b3471f0a1f7f1b0bb97c5ab9558c165c5fe60efc2da15bcee239c34bf9ea3ca3',
 'notebook_v4':'92d7bd94f24a1aac614ceba0ec9ccb840fea436deb6636079d8307aac41467db',
 'checkpoint':'90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449',
 'canonical_dataset':'c9b984f0e986907a6dc0c993a75bc28a2f63238a18d2fcae68416ffc8330ce91',
}

def sha(p:Path)->str:
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 if OUT_MD.exists() or OUT_JSON.exists():raise FileExistsError('v2.2 addendum already exists; preserve it and version a new addendum')
 missing=[str(p) for p in FILES.values() if not p.is_file()]
 if missing:raise FileNotFoundError('\n'.join(missing))
 hashes={k:{'path':str(p.resolve()),'sha256':sha(p),'bytes':p.stat().st_size} for k,p in FILES.items()}
 for key,expected in EXPECTED.items():
  if hashes[key]['sha256'].lower()!=expected.lower():raise ValueError(f'{key} SHA mismatch: {hashes[key]["sha256"]}')
 report=json.loads(MANIFEST.read_text(encoding='utf-8'))
 if report.get('workbook_sha256')!=EXPECTED['workbook'] or report.get('manual_positive_cases')!=900:raise ValueError('remaining-source audit workbook/support mismatch')
 validation=report['normalizer_validation_source']
 if (validation.get('validation_row_count'),validation.get('reserved_row_count'),validation.get('reserved_row_values_decoded_or_parsed'))!=(78,20,0):raise ValueError('validation selective-read safety counts mismatch')
 if validation.get('validation_rows_sha256')!='58cbe74dee8e4b120ffd4f4d02b59b8b894132f09d10e539c5046337eb531f71' or validation.get('expected_validation_rows_sha256')!=validation.get('validation_rows_sha256'):raise ValueError('78-row validation byte-derived hash mismatch')
 if validation.get('baseline_manifest_sha256')!=sha(FILES['normalizer_validation_baseline']):raise ValueError('normalizer baseline manifest hash mismatch')
 if report.get('normalizer_validation_match_counts')!={'normalizer_validation_78:EXACT_WORD_FORM_IN_MANUAL_TEXT':1525}:raise ValueError('unexpected validation overlap classifications')
 sources=report['diagnostic_sources']
 if len(sources)!=8:raise ValueError(f'expected sample manifest plus seven duplicate-data files, got {len(sources)} sources')
 if any(sha(WORKSPACE/Path(name))!=meta['sha256'] for name,meta in sources.items()):raise ValueError('one of the audited diagnostic source hashes changed')
 with OVERLAPS.open(encoding='utf-8-sig',newline='') as f: overlap_rows=list(csv.DictReader(f))
 if len(overlap_rows)!=1525 or any(r['match_type']!='EXACT_WORD_FORM_IN_MANUAL_TEXT' or r['comparison_source']!='normalizer_validation_78' for r in overlap_rows):raise ValueError('overlap CSV contains unexpected match classes or sources')
 if sha(OVERLAPS)!=report['overlap_csv_sha256']:raise ValueError('overlap CSV hash differs from its manifest')
 with zipfile.ZipFile(FILES['bundle_v4']) as z:
  bundle_manifest=json.loads(z.read('bundle_file_manifest.json'))
  errors=[n for n,d in bundle_manifest['files'].items() if hashlib.sha256(z.read(n)).hexdigest()!=d]
  if errors or bundle_manifest.get('checkpoint_sha256')!=EXPECTED['checkpoint'] or bundle_manifest.get('inference_input_sha256')!=EXPECTED['inference_input_v4']:raise ValueError(f'v4 bundle verification failed: {errors}')
 packet=f'''# Addendum v2.2 — remaining source overlap evidence and visual QA limit

This additive evidence supplement preserves the v2, v2.1, and original v3 packet files without modification. It binds the additional remaining-source audit and carries forward the current verdict: `FILLY_COMBINED_EVAL_PREP_INVALID_PENDING_INDEPENDENT_RE_REVIEW`.

## 78-row validation source audit

The new audit is `{DEV}`. It uses the workbook SHA-256 `{report['workbook_sha256']}` and 900 manual positive rows. It reads and decodes only 78 signed-off normalizer validation rows from `{validation['archive_member']}`, verifying their canonical row-payload SHA-256 `{validation['validation_rows_sha256']}` against the same expected SHA in the baseline manifest. It identifies 20 reserved normalizer test rows but decodes/parses zero of their values; non-validation ZIP row bytes are streamed and discarded without decoding.

The audit records 1,525 exact lexical word-form reuse records between validation pairs and manual text. It found no whole sentence matches: all recorded matches have class `EXACT_WORD_FORM_IN_MANUAL_TEXT`, and the 78-row set is a prior normalizer tuning/validation set, so this is tuning overlap rather than held-out confirmation. It does not justify dropping any row; no samples were removed.

## Seven duplicate data files and sample manifest

The audit also checks the FILLY single-pass sample manifest plus seven `duplicate_data_*.csv` files, with each file hash, row count, and searched text fields recorded in `{MANIFEST}`. Across these eight named diagnostic sources it found no exact-text, case/whitespace, or token-multiset fingerprint matches. This scope is specific to those files and recognized text columns; it is not a repository-wide exhaustive search. The exact source-file hashes are preserved in the JSON audit and repeated in the supplemental expected-hashes inventory.

## Visual QA limitation

The adapted workbook’s sheets, values, and source preservation were checked programmatically. Excel visual rendering/desktop QA was unavailable in this environment, so page/sheet appearance, widths, wrapping, and print layout remain visually unverified. This limitation does not change the source values, and it must remain disclosed until someone verifies the workbook visually in Excel or an equivalent renderer.

## Existing alignment and scoring controls

This supplement does not change v2’s corrected reference-alignment interpretation: 599 singleton registered rows plus 101 deterministic multi-edit rows with only registered labels give 700/900 full registered tag-sequence support; the remaining fallback/mixed/identity cases stay separate. It does not change the v4 FP32-only bundle, final scorer, or branch input. The v4 bundle still validates all {len(bundle_manifest['files'])} member hashes plus the pinned checkpoint and inference input. No GPU inference or post-Colab scoring result exists. The previous adapter_v3 auto-precision BF16-capable bundle remains unapproved and superseded.

## Reproduction commands

From the workspace root, run the audit only in a clean reproduction copy because it refuses to overwrite its outputs:

```powershell
python .\\reports\\evaluation\\combined_manual_extension\\leakage_work\\dev_review\\audit_remaining_sources.py
Get-FileHash -Algorithm SHA256 '.\\reports\\evaluation\\combined_manual_extension\\leakage_work\\dev_review\\remaining_diagnostic_overlaps.csv'
Get-FileHash -Algorithm SHA256 '.\\reports\\evaluation\\combined_manual_extension\\leakage_work\\dev_review\\remaining_diagnostic_overlap_manifest.json'
```

The audit’s built-in guards require exactly 78 validation rows and 20 reserved indices, decode no reserved values, check the validation-only payload hash, and confirm the workbook SHA. To verify the duplicate data source files independently, compare each listed path and SHA in the manifest. The supplemental hash inventory links this addendum to v2/v2.1, v4 inference assets, the sidecar, scorer, and source files.

## Review status

An independent reviewer is rechecking the final scorer, corrected sidecar, v4 FP32 runtime bundle, and expanded overlap audit. Until that review returns a valid verdict, retain `FILLY_COMBINED_EVAL_PREP_INVALID`. Workbook visual QA also remains open.
'''
 OUT_MD.write_text(packet,encoding='utf-8')
 hashes['addendum_v2_2']={'path':str(OUT_MD.resolve()),'sha256':sha(OUT_MD),'bytes':OUT_MD.stat().st_size}
 output={'schema_version':'filly-antigravity-supplemental-hashes-v2.2','review_status':'INVALID_PENDING_INDEPENDENT_RE_REVIEW','verdict':'FILLY_COMBINED_EVAL_PREP_INVALID_PENDING_INDEPENDENT_RE_REVIEW','files':hashes,'validation_source':validation,'validation_overlap_counts':report['normalizer_validation_match_counts'],'diagnostic_source_count':len(sources),'diagnostic_audit_match_records':len(overlap_rows)-1525,'visual_qa':'NOT_PERFORMED; spreadsheet rendering/desktop Excel unavailable','v4_bundle_member_count':len(bundle_manifest['files']),'v4_bundle_internal_hash_errors':errors}
 OUT_JSON.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'addendum':str(OUT_MD),'addendum_sha256':sha(OUT_MD),'hash_inventory':str(OUT_JSON),'hash_inventory_sha256':sha(OUT_JSON),'validation_rows':78,'reserved_decoded':0,'word_form_match_records':1525,'diagnostic_sources':len(sources),'diagnostic_match_records':len(overlap_rows)-1525,'visual_qa':'unavailable','v4_bundle_internal_hash_errors':errors},indent=2))

if __name__=='__main__':main()
