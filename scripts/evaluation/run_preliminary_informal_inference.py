"""Paired one-pass FILLY inference over the frozen synthetic challenge.

Prepare normalizer outputs, then batch unique sentence inputs through the native
FILLY checkpoint predictor. Progress is append-only and resumes by sentence hash.
No row is discarded; individual inference errors use identity outputs and retain
an explicit error status.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[2]
BACKEND=ROOT/'backend'
GEC_SRC=ROOT.parent/'Grammar-Error-Correction'/'src'
sys.path.insert(0,str(BACKEND)); sys.path.insert(0,str(GEC_SRC))
os.environ.setdefault('GECTOR_LOCAL_FILES_ONLY','true')
DATA=ROOT/'reports/informal_challenge_v1_20261119/synthetic_challenge_8199.parquet'
OUT=ROOT/'reports/mock_defense_preliminary_20261119'
PREPARED=OUT/'normalizer_outputs.parquet'
PROGRESS=OUT/'gec_sentence_progress.jsonl'
MANIFEST=OUT/'inference_manifest.json'
RESULT=OUT/'preliminary_inference_outputs.parquet'
BATCH=8

def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def validate_source(rows):
    if len(rows)!=8199: raise ValueError(f'Expected 8199 frozen input rows; got {len(rows)}')
    if len({r['sample_id'] for r in rows})!=8199: raise ValueError('duplicate sample_id')
    if len({r['canonical_test_row_id'] for r in rows})!=8199: raise ValueError('duplicate canonical parent')
    cats=Counter(r['primary_noise_type'] for r in rows)
    expected={'SLANG':2733,'ABBREVIATION':2733,'SPELLING_VARIATION':2733}
    if dict(cats)!=expected: raise ValueError(f'category totals mismatch: {cats}')
    if not all(r['oracle_replay_pass'] is True for r in rows): raise ValueError('oracle replay not all passed')
    if any(r['noise_overlaps_gec_edit'] is True for r in rows): raise ValueError('noise/GEC overlap detected')
    return cats

def prepare(args):
    OUT.mkdir(parents=True,exist_ok=True)
    src=DATA.resolve(); digest=sha256(src)
    table=pq.read_table(src); rows=table.to_pylist(); cats=validate_source(rows)
    if args.limit:
        rows=rows[:args.limit]
    from app.services.normalizer import get_normalizer
    from app.core.config import Settings
    settings=Settings(_env_file=BACKEND/'.env' if (BACKEND/'.env').is_file() else None)
    normalizer=get_normalizer(rules_path=settings.NORMALIZER_RULES_PATH,vocabulary_path=settings.NORMALIZER_VOCAB_PATH)
    started=time.perf_counter(); prepared=[]
    for i,r in enumerate(rows,1):
        raw=r['non_normalized_input']; normalized=normalizer.normalize_text(raw)[0]
        prepared.append({**r,'normalizer_output':normalized,'normalized_gec_input':normalized,'non_normalized_gec_input':raw})
        if i%500==0 or i==len(rows): print(f'NORMALIZER {i}/{len(rows)}',flush=True)
    pq.write_table(pa.Table.from_pylist(prepared),PREPARED,compression='zstd')
    payload={'status':'PREPARED','dataset_path':str(src),'dataset_sha256':digest,'rows_in_dataset':len(table),'rows_prepared':len(rows),'sample_limit':args.limit,'category_counts':dict(cats),'normalizer_artifacts':{'rules':str(settings.NORMALIZER_RULES_PATH),'vocabulary':str(settings.NORMALIZER_VOCAB_PATH)},'prepared_sha256':sha256(PREPARED),'prepared_at_utc':datetime.now(timezone.utc).isoformat(),'preparation_seconds':time.perf_counter()-started}
    MANIFEST.write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')
    print('PREPARATION COMPLETE',payload['prepared_sha256'],flush=True)

def load_rows(limit=None):
    rows=pq.read_table(PREPARED).to_pylist()
    if limit: rows=rows[:limit]
    return rows

def layouts_for(rows):
    from app.services.gec import segment_sentences, tokenize_with_offsets
    layouts={}; sentence_tokens={}; row_keys={}
    for row in rows:
        keys=[]
        for field in ('non_normalized_gec_input','normalized_gec_input'):
            text=row[field]
            layout=segment_sentences(text)
            layouts[(row['sample_id'],field)]=layout
            fkeys=[]
            for sentence in layout.sentences:
                tokens=tokenize_with_offsets(sentence.text).tokens
                key=hashlib.sha256(sentence.text.encode('utf-8')).hexdigest()
                if key in sentence_tokens and sentence_tokens[key][0]!=sentence.text: raise RuntimeError('SHA collision')
                if tokens: sentence_tokens[key]=(sentence.text,tokens)
                else: sentence_tokens[key]=(sentence.text,())
                fkeys.append(key)
            row_keys[(row['sample_id'],field)]=fkeys
    return layouts,sentence_tokens,row_keys

def append_records(records):
    with PROGRESS.open('a',encoding='utf-8') as f:
        for r in records: f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
        f.flush(); os.fsync(f.fileno())

def infer(args):
    import torch
    from app.services.gec import GECService, tokenize_with_offsets, reassemble_sentences, _sanitize_predicted_labels
    from app.services.gec import segment_sentences
    OUT.mkdir(parents=True,exist_ok=True)
    rows=load_rows(args.limit)
    if not rows: raise ValueError('no prepared rows')
    manifest=json.loads(MANIFEST.read_text(encoding='utf-8'))
    if manifest['dataset_sha256']!=sha256(DATA): raise ValueError('frozen challenge hash changed')
    checkpoint=(ROOT/'best.pt').resolve()
    if not checkpoint.is_file(): raise FileNotFoundError(checkpoint)
    chk_hash=sha256(checkpoint)
    inference_identity={'checkpoint_path':str(checkpoint),'checkpoint_sha256':chk_hash,'device':'cpu','precision':'torch.float32','passes':1,'batch_size':BATCH,'decoder_additional_keep_confidence':0.2,'decoder_min_error_probability':0.5}
    if MANIFEST.exists() and manifest.get('inference_identity') not in (None,inference_identity): raise ValueError('inference configuration differs from existing progress')
    service=GECService(checkpoint_path=checkpoint,device='cpu')
    if next(service.model.parameters()).dtype!=torch.float32: raise RuntimeError('expected float32 checkpoint inference')
    service.model.eval()
    manifest.update({'inference_identity':inference_identity,'checkpoint_metadata':dict(service.metadata),'torch_version':torch.__version__,'torch_threads':torch.get_num_threads(),'cuda_available':torch.cuda.is_available(),'status':'INFERENCE_RUNNING'})
    MANIFEST.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    layouts,sentence_tokens,row_keys=layouts_for(rows)
    done={}
    if PROGRESS.exists():
        for line in PROGRESS.read_text(encoding='utf-8').splitlines():
            if line.strip():
                rec=json.loads(line)
                if rec.get('checkpoint_sha256')!=chk_hash: raise ValueError('progress checkpoint hash mismatch')
                done[rec['sentence_sha256']]=rec
    unique=[(key,v[0],v[1]) for key,v in sentence_tokens.items() if v[1] and key not in done]
    failures=[]; start=time.perf_counter(); new_count=0
    def run_batch(items):
        nonlocal new_count
        texts=[x[1] for x in items]; token_rows=[x[2] for x in items]
        try:
            predictions=service.predictor.predict(token_rows,batch_size=BATCH)
            records=[]
            for (key,text,tokens),pred in zip(items,predictions):
                try:
                    effective,out,rejected=_sanitize_predicted_labels(text,pred.labels); error=None
                    rejection_rows=[{'token_index':x.token_index,'source_token':x.source_token,'predicted_label':x.predicted_label,'effective_label':x.effective_label,'reason':x.reason} for x in rejected]
                except Exception as exc: effective=(); out=text; error=f'{type(exc).__name__}: {exc}'; rejection_rows=[]
                records.append({'sentence_sha256':key,'sentence_text':text,'tokens':list(tokens),'labels':list(effective),'raw_predicted_labels':list(pred.labels),'rejected_predictions':rejection_rows,'output':out,'error':error,'checkpoint_sha256':chk_hash})
            append_records(records)
            for rec in records: done[rec['sentence_sha256']]=rec
            new_count+=len(records)
        except Exception as exc:
            if len(items)>1:
                middle=len(items)//2; run_batch(items[:middle]); run_batch(items[middle:])
            else:
                key,text,tokens=items[0]; rec={'sentence_sha256':key,'sentence_text':text,'tokens':list(tokens),'labels':[],'raw_predicted_labels':[],'rejected_predictions':[],'output':text,'error':f'{type(exc).__name__}: {exc}','checkpoint_sha256':chk_hash}
                append_records([rec]); done[key]=rec; failures.append({'sentence_sha256':key,'error':rec['error']}); new_count+=1
        if new_count and new_count%128==0:
            manifest.update({'progress_unique_sentences':len(done),'new_unique_sentences':new_count,'progress_seconds':time.perf_counter()-start})
            MANIFEST.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
            print(f"GEC {len(done)}/{len(sentence_tokens)} unique sentence forms",flush=True)
    for offset in range(0,len(unique),BATCH): run_batch(unique[offset:offset+BATCH])
    # Use sentence replay outputs to reconstruct each condition, retaining all sample IDs.
    result=[]
    for row in rows:
        out={**row,'normalized_gec_output':None,'non_normalized_gec_output':None,'normalized_gec_error':None,'non_normalized_gec_error':None,'normalizer_error':None,'inference_failed':False}
        condition_outputs={}
        for field in ('normalized_gec_input','non_normalized_gec_input'):
            layout=layouts[(row['sample_id'],field)]; texts=[]; errs=[]
            keys=row_keys[(row['sample_id'],field)]
            for sentence,key in zip(layout.sentences,keys):
                rec=done.get(key)
                if rec is None: errs.append('missing prediction record'); texts.append(sentence.text)
                else:
                    texts.append(rec['output']);
                    if rec['error']: errs.append(rec['error'])
            output_text=reassemble_sentences(texts,layout.gaps) if layout.sentences else row[field]
            condition_outputs[field]=(None if errs else output_text,'; '.join(errs) if errs else None)
        out['normalized_gec_output'],out['normalized_gec_error']=condition_outputs['normalized_gec_input']
        out['non_normalized_gec_output'],out['non_normalized_gec_error']=condition_outputs['non_normalized_gec_input']
        out['inference_failed']=bool(out['normalized_gec_error'] or out['non_normalized_gec_error'])
        out['normalized_rejected_prediction_count']=sum(len(done[k].get('rejected_predictions',[])) for k in row_keys[(row['sample_id'],'normalized_gec_input')] if k in done)
        out['non_normalized_rejected_prediction_count']=sum(len(done[k].get('rejected_predictions',[])) for k in row_keys[(row['sample_id'],'non_normalized_gec_input')] if k in done)
        out['gec_input_same']=row['normalized_gec_input']==row['non_normalized_gec_input']
        result.append(out)
    pq.write_table(pa.Table.from_pylist(result),RESULT,compression='zstd')
    manifest.update({'status':'INFERENCE_COMPLETE','output_path':str(RESULT),'output_sha256':sha256(RESULT),'rows_in_output':len(result),'unique_sentence_forms':len(sentence_tokens),'unique_sentence_forms_shared_by_conditions':sum(1 for r in rows if r['normalized_gec_input']==r['non_normalized_gec_input']),'unique_forms_in_both_conditions':len(set(row_keys[(r['sample_id'],'normalized_gec_input')][0] for r in rows if row_keys[(r['sample_id'],'normalized_gec_input')]==row_keys[(r['sample_id'],'non_normalized_gec_input')] and row_keys[(r['sample_id'],'normalized_gec_input')])), 'failed_sentence_forms':len(failures),'failed_rows':sum(r['inference_failed'] for r in result),'failures':failures,'inference_seconds':time.perf_counter()-start,'output_rows':len(result),'completed_at_utc':datetime.now(timezone.utc).isoformat()})
    MANIFEST.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:manifest[k] for k in ('status','rows_in_output','unique_sentence_forms','failed_rows','inference_seconds','output_sha256')},indent=2),flush=True)
    if args.parity:
        sample_texts=[]
        for r in rows:
            for field in ('non_normalized_gec_input','normalized_gec_input'):
                sample_texts.extend(s.text for s in segment_sentences(r[field]).sentences[:1])
            if len(sample_texts)>=args.parity: break
        sample_texts=list(dict.fromkeys(sample_texts))[:args.parity]
        mismatches=[]
        for text in sample_texts:
            key=hashlib.sha256(text.encode()).hexdigest()
            direct=service.correct_iteratively(text,iterations=1).corrected_text
            batch=done[key]['output']
            if direct!=batch: mismatches.append({'text':text,'batch':batch,'direct':direct})
        manifest['parity_check']={'sample_count':len(sample_texts),'mismatch_count':len(mismatches),'mismatches':mismatches}
        MANIFEST.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
        if mismatches: raise RuntimeError(f'batch parity failed for {len(mismatches)} sentence inputs')
        print('NATIVE SERVICE PARITY PASS',len(sample_texts),flush=True)

def main():
    parser=argparse.ArgumentParser(); sub=parser.add_subparsers(dest='phase',required=True)
    p=sub.add_parser('prepare'); p.add_argument('--limit',type=int); p.set_defaults(func=prepare)
    i=sub.add_parser('infer'); i.add_argument('--limit',type=int); i.add_argument('--parity',type=int,default=16); i.set_defaults(func=infer)
    args=parser.parse_args(); args.func(args)
if __name__=='__main__': main()
