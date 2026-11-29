"""Summarize registered/fallback coverage from saved branch-local alignments."""
from pathlib import Path
from collections import Counter
import json,hashlib
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent
IN=HERE/'score_outputs/row_level_condition_scores.parquet'
OUT=HERE/'runtime_registered_sample_coverage.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if OUT.exists():raise FileExistsError('No overwrite')
 counts={}
 for batch in pq.ParquetFile(IN).iter_batches(batch_size=512,columns=['condition','source_dataset_label','runtime_metrics_json']):
  for row in batch.to_pylist():
   m=json.loads(row['runtime_metrics_json'])
   for group in ('POOLED_COMBINED',row['source_dataset_label']):
    c=counts.setdefault((group,row['condition']),Counter());c['samples']+=1
    if m['gold_alignment_status']!='ALIGNED' or m['prediction_alignment_status']!='ALIGNED':c['alignment_unresolved_samples']+=1;continue
    c['aligned_samples']+=1; edits=m['gold_edits']
    if not edits:c['identity_gold_samples']+=1
    else:
     has_other=any(e.get('family') is None for e in edits)
     if has_other:c['samples_with_unregistered_gold_edits']+=1
     else:c['samples_with_fully_registered_nonempty_gold']+=1
    for e in edits:
     c['aligned_gold_edits']+=1
     if e.get('family') is not None:c['registered_gold_edits']+=1
     elif e.get('tag_status')=='DETERMINISTIC_CONCRETE_FALLBACK':c['fallback_gold_edits']+=1
     else:c['unregistered_nonfallback_gold_edits']+=1
 result=[]
 for (group,cond),c in sorted(counts.items()):
  d=dict(c);d.update(group=group,condition=cond,fully_registered_nonempty_gold_sample_fraction=c['samples_with_fully_registered_nonempty_gold']/c['samples'],registered_edit_fraction=c['registered_gold_edits']/c['aligned_gold_edits'] if c['aligned_gold_edits'] else None);result.append(d)
 OUT.write_text(json.dumps({'input_sha256':sha(IN),'denominator_note':'Sample coverage requires nonempty gold edits all registered and both gold and prediction alignment success, consistent with exact-tag metric denominator; identity samples are reported separately. Edit coverage uses successfully aligned rows.','groups':result},indent=2),encoding='utf8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
