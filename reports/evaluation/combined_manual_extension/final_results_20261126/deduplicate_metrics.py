"""Remove identical duplicate group records only, preserving metrics and history."""
from pathlib import Path
import csv,json,hashlib
HERE=Path(__file__).resolve().parent
PAIRS=[('registered_tag_metrics_with_incidence.csv','registered_tag_metrics_final.csv'),('score_outputs/per_family_metrics.csv','gec_family_metrics_final.csv'),('score_outputs/per_full_label_metrics.csv','full_label_metrics_final.csv'),('score_outputs/outside_ontology_label_metrics.csv','fallback_label_metrics_final.csv')]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 manifest=HERE/'deduplicated_metrics_manifest.json'
 if manifest.exists() or any((HERE/o).exists() for _,o in PAIRS):raise FileExistsError('No overwrite')
 entries=[]
 for source,target in PAIRS:
  with (HERE/source).open(encoding='utf-8-sig',newline='') as f:
   r=csv.DictReader(f);fields=r.fieldnames;rows=list(r)
  unique={}; repeats=0
  for row in rows:
   key=tuple(row[k] for k in ('group','condition','dimension','label'))
   if key in unique:
    if row!=unique[key] or row['group']!='POOLED_COMBINED':raise ValueError('non-identical or unexpected duplicate key')
    repeats+=1
   else:unique[key]=row
  with (HERE/target).open('x',encoding='utf8',newline='') as f:
   w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(unique.values())
  entries.append({'source':source,'source_sha256':sha(HERE/source),'source_rows':len(rows),'identical_pooled_duplicate_rows_removed':repeats,'output':target,'output_sha256':sha(HERE/target),'output_rows':len(unique)})
 manifest.write_text(json.dumps({'reason':'The scorer emits pooled rows once for each grouping dimension, without a dimension indicator. All repeated pooled records were asserted identical; original files remain unchanged. Do not sum pooled and component strata.','files':entries},indent=2),encoding='utf8');print(json.dumps(entries,indent=2))
if __name__=='__main__':main()
