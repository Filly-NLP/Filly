"""Add sentence-incidence support to precomputed tag metrics without rerunning alignments."""
from pathlib import Path
from collections import Counter
import csv,json,hashlib
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent
ROW=HERE/'score_outputs/row_level_condition_scores.parquet'
METRICS=HERE/'score_outputs/per_tag_metrics.csv'
OUT=HERE/'registered_tag_metrics_with_incidence.csv'
MANIFEST=HERE/'tag_incidence_manifest.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if OUT.exists() or MANIFEST.exists():raise FileExistsError('No overwrite')
 inc=Counter(); totals=Counter(); seen=set()
 for batch in pq.ParquetFile(ROW).iter_batches(batch_size=512,columns=['sample_id','condition','source_dataset_label','primary_noise_type','runtime_metrics_json']):
  for row in batch.to_pylist():
   key=(row['sample_id'],row['condition'])
   if key in seen:raise ValueError('duplicate sample condition')
   seen.add(key); m=json.loads(row['runtime_metrics_json'])
   if m['gold_alignment_status']!='ALIGNED' or m['prediction_alignment_status']!='ALIGNED':continue
   tags={e['tag'] for e in m['gold_edits'] if e.get('family') is not None}
   for group in ('POOLED_COMBINED',row['source_dataset_label'],row['primary_noise_type']):
    for tag in tags:inc[(group,row['condition'],tag)]+=1
 if len(seen)!=18198:raise ValueError('incomplete branch support')
 with METRICS.open(encoding='utf-8-sig',newline='') as f:
  reader=csv.DictReader(f); rows=list(reader);fields=reader.fieldnames
 for r in rows:
  r['gold_sentence_incidence_support']=inc[(r['group'],r['condition'],r['label'])]
  if int(r['gold_sentence_incidence_support'])>int(r['gold_support']):raise ValueError('incidence exceeds edit support')
 with OUT.open('x',encoding='utf-8',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=fields+['gold_sentence_incidence_support']);writer.writeheader();writer.writerows(rows)
 MANIFEST.write_text(json.dumps({'source_row_level_sha256':sha(ROW),'source_tag_metrics_sha256':sha(METRICS),'output_sha256':sha(OUT),'rows':len(rows),'note':'Counts distinct sample IDs with a registered aligned gold tag within each matching source/noise/pooled group; only rows whose gold and prediction alignments both resolve are eligible, matching source tag metric denominator.'},indent=2),encoding='utf8')
 print('rows',len(rows),'sha256',sha(OUT))
if __name__=='__main__':main()
