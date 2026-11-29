"""Correct source-reference unresolved-status counts via the frozen sidecar."""
from pathlib import Path
import csv,json,hashlib
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent
SOURCE=HERE/'corrected_tag_coverage.csv'
SIDECAR=HERE.parent/'adapter_v3/manual_extension_tag_alignment_reassessment_v2.csv'
GOLD=HERE.parent/'adapter_v3/local_evaluation_gold.parquet'
OUT=HERE/'corrected_tag_coverage_v2.csv'
MANIFEST=HERE/'corrected_tag_coverage_v2_manifest.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if OUT.exists() or MANIFEST.exists():raise FileExistsError('No overwrite')
 with SIDECAR.open(encoding='utf-8-sig',newline='') as f:s={r['sample_id']:r for r in csv.DictReader(f)}
 gold=pq.read_table(GOLD,columns=['sample_id','source_type','source_dataset_label','primary_noise_type']).to_pylist()
 manual=[r for r in gold if r['source_type']=='manual_excel']
 if len(manual)!=900 or set(s)!={r['sample_id'] for r in manual}:raise ValueError('sidecar join mismatch')
 with SOURCE.open(encoding='utf-8-sig',newline='') as f:r=csv.DictReader(f);fields=r.fieldnames;rows=list(r)
 for row in rows:
  group=row['group'];dim=row['group_dimension']
  selected=[x for x in manual if group=='POOLED_COMBINED' or x[dim]==group]
  row['source_adapter_unresolved_status_rows']=sum(s[x['sample_id']]['corrected_tag_status'].startswith('UNRESOLVED') for x in selected)
  row['note']+=' Source-reference unresolved statuses include fallback and identity conflicts; runtime tag denominators are independent.'
 with OUT.open('x',encoding='utf8',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 m={'source_sha256':sha(SOURCE),'sidecar_sha256':sha(SIDECAR),'gold_sha256':sha(GOLD),'output_sha256':sha(OUT),'rows':len(rows),'correction':'Source-reference status counter matched exact UNRESOLVED rather than prefixed corrected statuses; joins v2 sidecar and counts both UNRESOLVED_* statuses. Runtime alignment and TP/FP/FN unchanged.','manual_unresolved':sum(x['corrected_tag_status'].startswith('UNRESOLVED') for x in s.values())}
 MANIFEST.write_text(json.dumps(m,indent=2),encoding='utf8');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
