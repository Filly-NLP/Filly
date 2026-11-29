"""Fail-closed pre-scoring validation of frozen data and downloaded inference."""
import hashlib,json
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
DOWNLOADS=Path.home()/'Downloads'
GOLD=BASE/'adapter_v3/local_evaluation_gold.parquet'
INPUT=BASE/'adapter_v4/gec_inference_inputs.parquet'
PRED=DOWNLOADS/'stage3_predictions.parquet'
MANIFEST=DOWNLOADS/'gec_inference_manifest.json'
PIN={'input':'0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35','gold':'fd3f72cb8bec6c4b05aa190ff9d548165bface1714051af6493150aaf8166176','checkpoint':'90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449','revision':'acb6b204dfb1afdd7476eae5da234cbcf8899846','encoder':'880430de8db2a00b899ddb569370b5792834684f64d41987428a0b09c82f3bde','prediction':'8a6b70923f63c581cc0c547eddd1f9757a334073763a51b5dfaa4404a7d07b77','manifest':'027ae5959fd91d3c7b90df4d229998289fc05dbc7b35ebe24623610bf0c1892b'}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def main():
 out=HERE/'provenance_gate.json'
 if out.exists(): raise FileExistsError('refusing to overwrite provenance gate')
 actual={k:sha(p) for k,p in [('input',INPUT),('gold',GOLD),('prediction',PRED),('manifest',MANIFEST)]}
 if any(actual[k]!=PIN[k] for k in actual): raise ValueError('artifact hash mismatch')
 m=json.loads(MANIFEST.read_text(encoding='utf8'))
 for key,value in {'status':'INFERENCE_COMPLETE','failed_rows':0,'input_sha256':PIN['input'],'output_sha256':PIN['prediction'],'checkpoint_sha256':PIN['checkpoint'],'model_revision':PIN['revision'],'encoder_asset_manifest_sha256':PIN['encoder'],'precision_mode':'float32','output_row_count':18198}.items():
  if m.get(key)!=value: raise ValueError(f'manifest mismatch: {key}')
 gold=pq.read_table(GOLD).to_pylist(); inputs=pq.read_table(INPUT); predictions=pq.read_table(PRED).to_pylist()
 if inputs.schema.names!=['inference_id','sample_id','condition','model_input']: raise ValueError('model input schema')
 inp=inputs.to_pylist(); expected={r['inference_id']:r for r in inp}; g={r['sample_id']:r for r in gold}
 if len(inp)!=18198 or len(expected)!=18198 or len(gold)!=9099 or len(g)!=9099 or len(predictions)!=18198: raise ValueError('row counts or duplicate IDs')
 seen=set(); conditions=Counter(); sample_conditions={}
 for p in predictions:
  i=p['inference_id']
  if i in seen or i not in expected: raise ValueError('duplicate/unexpected inference ID')
  seen.add(i);e=expected[i];sid=p['sample_id'];condition=p['condition'];s=g.get(sid)
  if not s or any(p[k]!=e[k] for k in ('sample_id','condition','model_input')):raise ValueError('join mismatch')
  if condition not in ('NORM','RAW') or p['model_input']!=s['system_normalized_input' if condition=='NORM' else 'non_normalized_input']:raise ValueError('condition mismatch')
  if p['inference_status']!='SUCCESS' or not isinstance(p['final_output'],str) or not p['final_output'].strip():raise ValueError('failed/empty output')
  for k in ('model_native_tags_json','applied_tags_json','iteration_trace_json'):
   if not isinstance(json.loads(p[k]),list):raise ValueError('invalid trace')
  conditions[condition]+=1;sample_conditions.setdefault(sid,[]).append(condition)
 if seen!=set(expected) or set(sample_conditions)!=set(g) or any(Counter(c)!=Counter(['NORM','RAW']) for c in sample_conditions.values()):raise ValueError('incomplete pairing')
 result={'status':'VALIDATED','artifact_paths':{'gold':str(GOLD),'input':str(INPUT),'prediction':str(PRED),'manifest':str(MANIFEST)},'sha256':actual,'pins':PIN,'samples':len(g),'prediction_rows':len(predictions),'conditions':dict(conditions),'all_id_joins_and_inputs_match':True,'trace_json_parse':'PASS','limitation':'Prediction manifest does not record v5 ZIP hash; bundle source and model/input/encoder pins were checked independently.'}
 out.write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
