"""Create an additive fix for the v2 packet's PowerShell working-directory command."""
from __future__ import annotations
import hashlib, json, zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
FILLY=HERE.parents[3]
BASE=FILLY/'reports/evaluation/combined_manual_extension'
V3=BASE/'adapter_v3'
SCORING=BASE/'scoring_work'
V2_MD=HERE/'ANTIGRAVITY_SUPPLEMENTAL_REVIEW_PACKET_v2.md'
V2_JSON=HERE/'ANTIGRAVITY_SUPPLEMENTAL_EXPECTED_HASHES_v2.json'
V4_BUNDLE=HERE/'filly_gec_inference_only_bundle.zip'
V4_NOTEBOOK=HERE/'FILLY_GEC_INFERENCE_ONLY_v4.ipynb'
V4_INPUT=HERE/'gec_inference_inputs.parquet'
SIDECAR=V3/'manual_extension_tag_alignment_reassessment_v2.csv'
OUT_MD=HERE/'ANTIGRAVITY_SUPPLEMENTAL_REVIEW_PACKET_v2_1.md'
OUT_JSON=HERE/'ANTIGRAVITY_SUPPLEMENTAL_EXPECTED_HASHES_v2_1.json'

FILES={
 'prior_packet_v2':V2_MD,
 'prior_hash_inventory_v2':V2_JSON,
 'float32_bundle_v4':V4_BUNDLE,
 'notebook_v4':V4_NOTEBOOK,
 'inference_input_v4':V4_INPUT,
 'runner_v4':HERE/'inference_work/runner.py',
 'sidecar_v2':SIDECAR,
 'scorer_final':SCORING/'score_combined_evaluation.py',
}
EXPECTED={
 'prior_packet_v2':'df98824d0d190ae846c61589931c56a4ce2d75febea83cdc2bb8255c7c53ca11',
 'bundle_v4':'b3471f0a1f7f1b0bb97c5ab9558c165c5fe60efc2da15bcee239c34bf9ea3ca3',
 'notebook_v4':'92d7bd94f24a1aac614ceba0ec9ccb840fea436deb6636079d8307aac41467db',
 'inference_input_v4':'0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35',
 'sidecar_v2':'9a9b4d699a9a19305699c75473aad2d557ff24cfe5fe6fdfcabe3a35964852f7',
 'scorer_final':'31b3bb7924b87bbe60535eb036be4005ce13d54fe023b5ca0ae11af08c59f31d',
}

def sha(path:Path)->str:
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()

def main():
 if OUT_MD.exists() or OUT_JSON.exists(): raise FileExistsError('v2.1 addendum exists; do not overwrite')
 missing=[str(p) for p in FILES.values() if not p.is_file()]
 if missing: raise FileNotFoundError('\n'.join(missing))
 rows={k:{'path':str(p.resolve()),'sha256':sha(p),'bytes':p.stat().st_size} for k,p in FILES.items()}
 for field,expected in EXPECTED.items():
  key={'prior_packet_v2':'prior_packet_v2','bundle_v4':'float32_bundle_v4','notebook_v4':'notebook_v4','inference_input_v4':'inference_input_v4','sidecar_v2':'sidecar_v2','scorer_final':'scorer_final'}[field]
  if rows[key]['sha256']!=expected: raise ValueError(f'{field} SHA mismatch: {rows[key]["sha256"]}')
 with zipfile.ZipFile(V4_BUNDLE) as z:
  manifest=json.loads(z.read('bundle_file_manifest.json'))
  errors=[n for n,d in manifest['files'].items() if hashlib.sha256(z.read(n)).hexdigest()!=d]
  if errors or manifest.get('checkpoint_sha256')!='90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449' or manifest.get('inference_input_sha256')!=EXPECTED['inference_input_v4']:
   raise ValueError(f'v4 bundle internal validation failed: {errors}')
 packet=f'''# Addendum v2.1 — corrected PowerShell verification paths

This addendum corrects the command block in `ANTIGRAVITY_SUPPLEMENTAL_REVIEW_PACKET_v2.md`. The prior packet and its hash inventory remain unchanged. Use this command block instead of its earlier path example.

The v2 packet SHA-256 is `{rows['prior_packet_v2']['sha256']}`. The authoritative v4 bundle SHA-256 is `{rows['float32_bundle_v4']['sha256']}`. This addendum leaves the evaluation verdict at `FILLY_COMBINED_EVAL_PREP_INVALID_PENDING_INDEPENDENT_RE_REVIEW`.

```powershell
$v4 = (Resolve-Path '.\\Filly\\reports\\evaluation\\combined_manual_extension\\adapter_v4').Path
$scoring = (Resolve-Path '.\\Filly\\reports\\evaluation\\combined_manual_extension\\scoring_work').Path
Push-Location (Join-Path $v4 'inference_work')
python .\\runner.py validate --input (Join-Path $v4 'gec_inference_inputs.parquet')
python -m unittest discover -s .\\tests -p 'test_*.py' -v
Pop-Location
Push-Location $scoring
python -c "import test_scoring_contract as t; tests=[(n,f) for n,f in vars(t).items() if n.startswith('test_') and callable(f)]; [f() for n,f in tests]; print(str(len(tests)) + ' focused scorer checks passed')"
Pop-Location
Get-FileHash -Algorithm SHA256 (Join-Path $v4 'filly_gec_inference_only_bundle.zip')
Get-FileHash -Algorithm SHA256 (Join-Path $v4 'FILLY_GEC_INFERENCE_ONLY_v4.ipynb')
Get-FileHash -Algorithm SHA256 (Join-Path $v4 'gec_inference_inputs.parquet')
Get-FileHash -Algorithm SHA256 '.\\Filly\\reports\\evaluation\\combined_manual_extension\\adapter_v3\\manual_extension_tag_alignment_reassessment_v2.csv'
Get-FileHash -Algorithm SHA256 '.\\Filly\\reports\\evaluation\\combined_manual_extension\\scoring_work\\score_combined_evaluation.py'
```

`$v4` is resolved before `Push-Location`, so `Join-Path $v4 ...` continues to point to the absolute adapter-v4 directory while commands run inside `inference_work`. The v4 ZIP still validates all {len(manifest['files'])} internal file hashes, the pinned checkpoint, and the four-column input hash. GPU inference has not been run; the FP32 v4 bundle supersedes the unapproved BF16-capable v3 bundle.

See `ANTIGRAVITY_SUPPLEMENTAL_EXPECTED_HASHES_v2_1.json` for the versioned hashes binding this addendum to v2 and the current v4/scorer/sidecar artifacts.
'''
 OUT_MD.write_text(packet,encoding='utf-8')
 rows['addendum_v2_1']={'path':str(OUT_MD.resolve()),'sha256':sha(OUT_MD),'bytes':OUT_MD.stat().st_size}
 data={'schema_version':'filly-antigravity-supplemental-hashes-v2.1','review_status':'INVALID_PENDING_INDEPENDENT_RE_REVIEW','verdict':'FILLY_COMBINED_EVAL_PREP_INVALID_PENDING_INDEPENDENT_RE_REVIEW','files':rows,'v4_internal_member_count':len(manifest['files']),'v4_internal_hash_errors':errors,'pinned_checkpoint_sha256':manifest['checkpoint_sha256'],'pinned_inference_input_sha256':manifest['inference_input_sha256']}
 OUT_JSON.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'addendum':str(OUT_MD),'addendum_sha256':sha(OUT_MD),'hash_inventory':str(OUT_JSON),'hash_inventory_sha256':sha(OUT_JSON),'files':len(rows),'v4_internal_hash_errors':errors},indent=2))

if __name__=='__main__': main()
