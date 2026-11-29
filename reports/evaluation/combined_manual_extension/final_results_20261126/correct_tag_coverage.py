"""Correct mislabeled fallback totals without changing scored edit counts."""
from pathlib import Path
import csv,hashlib,json

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'score_outputs/per_tag_coverage.csv'
DEST=HERE/'corrected_tag_coverage.csv'
MANIFEST=HERE/'corrected_tag_coverage_manifest.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if DEST.exists() or MANIFEST.exists():raise FileExistsError('No overwrite')
 with SOURCE.open(encoding='utf-8-sig',newline='') as f:
  reader=csv.DictReader(f); rows=list(reader); columns=reader.fieldnames
 if not rows:raise ValueError('empty source')
 extra=['unregistered_gold_total','unregistered_predicted_total']
 discrepancies=[]
 for r in rows:
  for side in ('gold','predicted'):
   fallback_field='unregistered_gold_fallback_support' if side=='gold' else 'unregistered_predicted_fallback_count'
   concrete='deterministic_concrete_fallback_gold_count' if side=='gold' else 'deterministic_concrete_fallback_predicted_count'
   other=f'unregistered_nonfallback_{side}_count'
   total=int(r[fallback_field]); concrete_count=int(r[concrete]); other_count=int(r[other])
   if total!=concrete_count+other_count:raise ValueError('unregistered category accounting mismatch')
   r[f'unregistered_{side}_total']=total;r[fallback_field]=concrete_count
   if other_count:discrepancies.append({'group_dimension':r['group_dimension'],'group':r['group'],'condition':r['condition'],'side':side,'unregistered_nonfallback_count':other_count})
 with DEST.open('x',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=columns+extra);w.writeheader();w.writerows(rows)
 m={'source':str(SOURCE),'source_sha256':sha(SOURCE),'output':str(DEST),'output_sha256':sha(DEST),'rows':len(rows),'correction':'Original unregistered_*_fallback fields included non-fallback labels; corrected fields now equal concrete fallback count, unregistered totals retained in new fields. No TP/FP/FN or input data changed.','nonfallback_observations':discrepancies}
 MANIFEST.write_text(json.dumps(m,indent=2),encoding='utf-8');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
