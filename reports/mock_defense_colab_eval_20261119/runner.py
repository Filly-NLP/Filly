"""Colab/GPU paired inference for FILLY's frozen 8,199-row synthetic challenge.

Uses the prepared normalizer outputs and exact native GECService decoder. No
training, tuning, filtering, or checkpoint selection occurs here.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, sys, tempfile, time
from contextlib import nullcontext
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'native'))
INPUT_SHA256='29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f'
SOURCE_DATASET_SHA256='c9b984f0e986907a6dc0c993a75bc28a2f63238a18d2fcae68416ffc8330ce91'
CHECKPOINT_SHA256='90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449'
MODEL_ID='jcblaise/roberta-tagalog-large'
MODEL_REVISION='acb6b204dfb1afdd7476eae5da234cbcf8899846'
TRANSFORMERS_VERSION='5.22.1'
STAGE3_RUN_ID='stage3_train_v2_20261123T054508Z_6c3a645b'
STAGE3_EPOCH=2
LABEL_VOCAB_SIZE=1916
LABEL_VOCAB_SHA256='bdd25157621dbefc05b1f312c297222f0a5291bf913f5139927b74e466f7e747'
STAGE2_PARENT_RUN_ID='stage2_train_v2_20261119T034227Z_8562c670'
STAGE2_PARENT_SHA256='231d66eea531228bc7888689cd883ae692597c6c00aac70579e87368ea3e35fc'
STAGE2_SELECTION_SHA256='64cc845cc219baa476f42597fbf976d6eb22a9bd54ba4d7fd0470f237e8e6e25'
ENCODER_ASSET_MANIFEST_SHA256='880430de8db2a00b899ddb569370b5792834684f64d41987428a0b09c82f3bde'
ENCODER_ASSET_ALLOWLIST=('config.json','tokenizer_config.json','special_tokens_map.json','tokenizer.json','vocab.json','merges.txt')
EVALUATION_LABEL='PRELIMINARY_SYNTHETIC_ONLY'
MODEL_STATUS='STAGE3_SELECTED_MODEL'

def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def stage_encoder_snapshot(source:Path,asset_manifest_path:Path):
    source=source.expanduser().resolve(); asset_manifest_path=asset_manifest_path.expanduser().resolve()
    if not source.is_dir() or source.name!=MODEL_REVISION or source.parent.name!='snapshots':
        raise ValueError('encoder snapshot path does not identify the pinned Hugging Face revision')
    if not asset_manifest_path.is_file() or sha256(asset_manifest_path)!=ENCODER_ASSET_MANIFEST_SHA256:
        raise ValueError('pinned encoder asset manifest is missing or has a SHA mismatch')
    manifest=json.loads(asset_manifest_path.read_text(encoding='utf-8'))
    expected=manifest.get('assets_sha256')
    if (manifest.get('model_id')!='jcblaise/roberta-tagalog-large'
            or manifest.get('revision')!=MODEL_REVISION
            or not isinstance(expected,dict)
            or set(expected)!=set(ENCODER_ASSET_ALLOWLIST)):
        raise ValueError('encoder asset manifest differs from the pinned runtime contract')
    source_files={p.name for p in source.iterdir() if p.is_file()}
    if source_files!=set(ENCODER_ASSET_ALLOWLIST):
        raise ValueError('encoder snapshot contains missing or unexpected files')
    temporary=tempfile.TemporaryDirectory(prefix='filly_encoder_assets_')
    staged=Path(temporary.name)/'models--jcblaise--roberta-tagalog-large'/'snapshots'/MODEL_REVISION
    staged.mkdir(parents=True,exist_ok=False)
    for name in ENCODER_ASSET_ALLOWLIST:
        source_file=source/name
        if sha256(source_file)!=expected[name]:
            temporary.cleanup()
            raise ValueError(f'pinned encoder asset SHA-256 mismatch: {name}')
        shutil.copyfile(source_file,staged/name)
    if {p.name for p in staged.iterdir() if p.is_file()}!=set(ENCODER_ASSET_ALLOWLIST):
        temporary.cleanup()
        raise ValueError('isolated encoder snapshot has an unexpected asset set')
    for name in ENCODER_ASSET_ALLOWLIST:
        if sha256(staged/name)!=expected[name]:
            temporary.cleanup()
            raise ValueError(f'staged encoder asset SHA-256 mismatch: {name}')
    return temporary,staged,sha256(asset_manifest_path)

def verify_checkpoint(path:Path):
    if not path.is_file(): raise FileNotFoundError(f'Stage 3 checkpoint does not exist: {path}')
    digest=sha256(path)
    if digest!=CHECKPOINT_SHA256:
        raise ValueError(f'definitive Stage 3 checkpoint SHA-256 mismatch: expected {CHECKPOINT_SHA256}, found {digest}')
    if path.name!='epoch_002.pt': raise ValueError(f'definitive Stage 3 checkpoint must be named epoch_002.pt, found {path.name}')
    return digest

def validate_input(path:Path):
    import pyarrow.parquet as pq
    if not path.is_file(): raise FileNotFoundError(path)
    digest=sha256(path)
    if digest!=INPUT_SHA256: raise ValueError(f'prepared input SHA-256 mismatch: {digest}')
    rows=pq.read_table(path).to_pylist()
    if len(rows)!=8199: raise ValueError(f'expected 8199 rows, found {len(rows)}')
    if len({r.get('sample_id') for r in rows})!=8199: raise ValueError('sample_id is missing or duplicated')
    if len({r.get('canonical_test_row_id') for r in rows})!=8199: raise ValueError('canonical parent is missing or duplicated')
    expected={'SLANG':2733,'ABBREVIATION':2733,'SPELLING_VARIATION':2733}
    if dict(Counter(r.get('primary_noise_type') for r in rows))!=expected: raise ValueError('noise category totals differ from frozen challenge')
    if not all(r.get('normalizer_output') is not None and r.get('normalized_reference') is not None and r.get('grammar_target') is not None for r in rows): raise ValueError('prepared normalization or gold fields are missing')
    if not all(r.get('oracle_replay_pass') is True for r in rows): raise ValueError('challenge oracle construction check failed')
    if any(r.get('noise_overlaps_gec_edit') is True for r in rows): raise ValueError('noise/GEC overlap found')
    return rows, digest

def make_layouts(rows):
    from app.services.gec import segment_sentences, tokenize_with_offsets
    layouts={}; text_tokens={}; row_sentences={}
    for row in rows:
        for cond,field in [('NORMALIZED_GEC','normalizer_output'),('NON_NORMALIZED_GEC','non_normalized_input')]:
            value=row[field]; layout=segment_sentences(value); layouts[(row['sample_id'],cond)]=layout
            keys=[]
            for sent in layout.sentences:
                tokens=tokenize_with_offsets(sent.text).tokens
                key=hashlib.sha256(sent.text.encode('utf-8')).hexdigest()
                if key in text_tokens and text_tokens[key][0]!=sent.text: raise RuntimeError('SHA-256 collision')
                text_tokens[key]=(sent.text,tokens)
                keys.append(key)
            row_sentences[(row['sample_id'],cond)]=keys
    return layouts,text_tokens,row_sentences

def append_jsonl(path:Path, records):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:
        for r in records: f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
        f.flush(); os.fsync(f.fileno())

def is_oom(exc,torch):
    return isinstance(exc,torch.cuda.OutOfMemoryError) or ('out of memory' in str(exc).lower() and ('cuda' in str(exc).lower() or isinstance(exc,RuntimeError)))

def halve_batch_size(batch_size:int)->int:
    return max(1,batch_size//2)

def pending_sentence_forms(text_tokens,done):
    return [(k,v[0],v[1]) for k,v in text_tokens.items() if v[1] and (k not in done or done[k].get('error'))]

def validate_output_rows(rows, output_rows, model_hash, input_hash):
    expected_ids=[row['sample_id'] for row in rows]
    actual_ids=[row.get('sample_id') for row in output_rows]
    if len(output_rows)!=len(rows): raise ValueError(f'output row count {len(output_rows)} differs from input {len(rows)}')
    if actual_ids!=expected_ids: raise ValueError('output challenge IDs or input ordering differ from the frozen challenge')
    if len(set(actual_ids))!=len(actual_ids): raise ValueError('output contains duplicate challenge IDs')
    if any(row.get('checkpoint_sha256')!=model_hash for row in output_rows): raise ValueError('output row model SHA differs from the verified checkpoint')
    if any(row.get('input_sha256')!=input_hash for row in output_rows): raise ValueError('output row input SHA differs from the frozen prepared input')
    if any(row.get('condition_pairing')!=['NORMALIZED_GEC','NON_NORMALIZED_GEC'] for row in output_rows): raise ValueError('output condition pairing differs from the paired experiment')

def infer(args):
    import pyarrow as pa
    import pyarrow.parquet as pq
    input_path=Path(args.input).resolve(); checkpoint=Path(args.checkpoint).resolve(); output=Path(args.output).resolve(); progress=Path(args.progress).resolve(); manifest_path=Path(args.manifest).resolve()
    rows,input_hash=validate_input(input_path)
    normalizer_provenance=json.loads((ROOT/'normalizer_provenance.json').read_text(encoding='utf-8'))
    replay_verification=json.loads((ROOT/'normalizer_replay_verification.json').read_text(encoding='utf-8'))
    if normalizer_provenance.get('mismatch_count')!=0 or replay_verification.get('mismatches')!=0 or replay_verification.get('gold_used_as_model_input') is not False: raise ValueError('normalizer provenance verification failed')
    model_hash=verify_checkpoint(checkpoint)
    print(f'Checkpoint path: {checkpoint}',flush=True)
    print(f'Checkpoint SHA-256: {model_hash}',flush=True)
    print(f'Prepared input SHA-256: {input_hash}',flush=True)
    import torch, transformers
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU is required for this Colab bundle')
    if transformers.__version__!=TRANSFORMERS_VERSION: raise RuntimeError(f'requires transformers=={TRANSFORMERS_VERSION}; found {transformers.__version__}')
    torch.manual_seed(20261119)
    if args.precision=='auto':
        precision='bfloat16' if torch.cuda.is_bf16_supported() else 'float32'
    elif args.precision=='bfloat16':
        if not torch.cuda.is_bf16_supported(): raise RuntimeError('BF16 was requested but this GPU does not support it')
        precision='bfloat16'
    else: precision='float32'
    amp_dtype=torch.bfloat16 if precision=='bfloat16' else None
    if hasattr(torch.backends,'cudnn'):
        torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    os.environ['GECTOR_MODEL_PATH']=str(checkpoint)
    os.environ['GECTOR_LOCAL_FILES_ONLY']='true'
    from app.services.gec import GECService, reassemble_sentences, _sanitize_predicted_labels
    encoder_temporary,encoder_snapshot,encoder_manifest_sha256=stage_encoder_snapshot(Path(args.encoder_snapshot_path),Path(args.encoder_asset_manifest_path))
    service=GECService(checkpoint_path=checkpoint,device='cuda',lineage_dir=ROOT/'lineage',encoder_snapshot_path=encoder_snapshot,encoder_asset_manifest_path=Path(args.encoder_asset_manifest_path))
    if service.metadata.get('run_id')!=STAGE3_RUN_ID or service.metadata.get('stage')!='stage3' or service.metadata.get('selected_epoch')!=STAGE3_EPOCH: raise RuntimeError('loaded checkpoint metadata differs from the selected Stage 3 run')
    if service.metadata.get('parent_lineage_verified') is not True: raise RuntimeError('native checkpoint validator did not verify the Stage 2 parent lineage')
    if (service.metadata.get('encoder_assets_verified') is not True
            or service.metadata.get('encoder_snapshot_revision')!=MODEL_REVISION
            or service.metadata.get('encoder_asset_manifest_sha256')!=encoder_manifest_sha256): raise RuntimeError('native checkpoint loader did not verify the pinned encoder assets')
    parent=service.metadata.get('stage2_parent') or {}
    if (parent.get('run_id')!=STAGE2_PARENT_RUN_ID or parent.get('selected_epoch')!=1
            or parent.get('checkpoint_sha256')!=STAGE2_PARENT_SHA256
            or parent.get('selection_result_sha256')!=STAGE2_SELECTION_SHA256): raise RuntimeError('loaded Stage 2 parent identity differs from the definitive selection')
    if service.metadata.get('label_vocab_size')!=LABEL_VOCAB_SIZE or service.metadata.get('label_vocab_sha256')!=LABEL_VOCAB_SHA256: raise RuntimeError('loaded checkpoint vocabulary differs from the selected Stage 3 contract')
    if next(service.model.parameters()).dtype!=torch.float32: raise RuntimeError('expected float32 model weights; autocast precision is separately recorded')
    service.model.eval()
    layouts,text_tokens,row_sentences=make_layouts(rows)
    print(f'Selected run: {STAGE3_RUN_ID}; epoch: {STAGE3_EPOCH}',flush=True)
    print(f'Model revision: {MODEL_REVISION}',flush=True)
    print(f'Pinned encoder/tokenizer assets verified; manifest SHA-256 {encoder_manifest_sha256}',flush=True)
    print(f'Label vocabulary: {LABEL_VOCAB_SIZE} labels; SHA-256 {LABEL_VOCAB_SHA256}',flush=True)
    print(f'GPU: {torch.cuda.get_device_name(service.device)}; precision: {precision}',flush=True)
    print(f'Loaded {len(rows)} prepared rows',flush=True)
    print('Checkpoint verified',flush=True)
    done={}
    if progress.exists():
        with progress.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                rec=json.loads(line)
                if rec.get('input_sha256')!=input_hash or rec.get('checkpoint_sha256')!=model_hash or rec.get('model_revision')!=MODEL_REVISION or rec.get('precision')!=precision: raise ValueError('progress file belongs to different inputs/model/precision')
                done[rec['sentence_sha256']]=rec
    empty_records=[]
    for key,(text,tokens) in text_tokens.items():
        if not tokens and key not in done:
            empty_records.append({'sentence_sha256':key,'sentence_text':text,'output':text,'labels':[],'raw_predicted_labels':[],'rejected_predictions':[],'error':None,'input_sha256':input_hash,'checkpoint_sha256':model_hash,'model_revision':MODEL_REVISION,'precision':precision,'batch_size':0,'oom_retries':0})
    if empty_records: append_jsonl(progress,empty_records); done.update({r['sentence_sha256']:r for r in empty_records})
    pending=pending_sentence_forms(text_tokens,done)
    current_batch=args.batch_size; oom_total=0; completed_now=0; start=time.perf_counter(); next_report=128
    def process(items,batch_size):
        nonlocal current_batch,oom_total,completed_now
        starting_ooms=oom_total
        try:
            precision_context=torch.autocast(device_type='cuda',dtype=amp_dtype) if amp_dtype is not None else nullcontext()
            with precision_context:
                preds=service.predictor.predict([x[2] for x in items],batch_size=batch_size)
            records=[]
            for (key,text,tokens),prediction in zip(items,preds):
                try:
                    effective,out,rejected=_sanitize_predicted_labels(text,prediction.labels)
                    error=None
                except Exception as exc:
                    effective=(); out=text; rejected=(); error=f'{type(exc).__name__}: {exc}'
                records.append({'sentence_sha256':key,'sentence_text':text,'tokens':list(tokens),'output':out,'labels':list(effective),'raw_predicted_labels':list(prediction.labels),'rejected_predictions':[{'token_index':x.token_index,'source_token':x.source_token,'predicted_label':x.predicted_label,'effective_label':x.effective_label,'reason':x.reason} for x in rejected],'error':error,'input_sha256':input_hash,'checkpoint_sha256':model_hash,'model_revision':MODEL_REVISION,'precision':precision,'batch_size':batch_size,'oom_retries':oom_total-starting_ooms})
            append_jsonl(progress,records)
            done.update({x['sentence_sha256']:x for x in records}); completed_now+=len(records)
        except Exception as exc:
            if is_oom(exc,torch):
                torch.cuda.empty_cache(); oom_total+=1
                if batch_size>1:
                    current_batch=halve_batch_size(batch_size)
                    process(items,current_batch); return
            if len(items)>1:
                midpoint=len(items)//2; process(items[:midpoint],max(1,min(batch_size,len(items[:midpoint])))); process(items[midpoint:],max(1,min(batch_size,len(items[midpoint:])))); return
            key,text,tokens=items[0]
            record={'sentence_sha256':key,'sentence_text':text,'tokens':list(tokens),'output':text,'labels':[],'raw_predicted_labels':[],'rejected_predictions':[],'error':f'{type(exc).__name__}: {exc}','input_sha256':input_hash,'checkpoint_sha256':model_hash,'model_revision':MODEL_REVISION,'precision':precision,'batch_size':1,'oom_retries':oom_total-starting_ooms}
            append_jsonl(progress,[record]); done[key]=record; completed_now+=1
    idx=0
    print(f'Inference: 0/{len(text_tokens)} sentence forms',flush=True)
    while idx<len(pending):
        take=min(current_batch,len(pending)-idx)
        process(pending[idx:idx+take],current_batch)
        # Dynamic OOM reduction advances only the rows actually completed.
        finished=sum(1 for item in pending[idx:idx+take] if item[0] in done)
        idx+=max(1,finished)
        if completed_now>=next_report:
            next_report=((completed_now//128)+1)*128
            manifest={'status':'INFERENCE_RUNNING','evaluation_label':EVALUATION_LABEL,'model_status':MODEL_STATUS,'rows':len(rows),'unique_sentence_forms':len(text_tokens),'completed_unique_sentence_forms':len(done),'checkpoint_sha256':model_hash,'input_sha256':input_hash,'adaptive_batch_size':current_batch,'oom_retries_total':oom_total,'elapsed_seconds':time.perf_counter()-start,'updated_utc':datetime.now(timezone.utc).isoformat()}
            manifest_path.parent.mkdir(parents=True,exist_ok=True); manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
            print(f"Inference: {len(done)}/{len(text_tokens)} sentence forms; batch={current_batch}; OOM retries={oom_total}",flush=True)
    print(f"Inference: {len(done)}/{len(text_tokens)} sentence forms complete",flush=True)
    output_rows=[]
    for row in rows:
        record={**row,'gold_normalized_reference':row['normalized_reference'],'normalized_gec_input':row['normalizer_output'],'non_normalized_gec_input':row['non_normalized_input'],'normalized_gec_output':None,'non_normalized_gec_output':None,'normalized_gec_error':None,'non_normalized_gec_error':None,'normalized_gec_rejected_prediction_count':0,'non_normalized_gec_rejected_prediction_count':0,'gec_input_same':row['normalizer_output']==row['non_normalized_input'],'condition_pairing':['NORMALIZED_GEC','NON_NORMALIZED_GEC'],'evaluation_label':EVALUATION_LABEL,'model_selection_status':MODEL_STATUS,'selected_run_id':STAGE3_RUN_ID,'selected_epoch':STAGE3_EPOCH,'model_revision':MODEL_REVISION,'encoder_assets_verified':service.metadata.get('encoder_assets_verified'),'encoder_snapshot_revision':service.metadata.get('encoder_snapshot_revision'),'encoder_asset_manifest_sha256':service.metadata.get('encoder_asset_manifest_sha256'),'label_vocab_size':LABEL_VOCAB_SIZE,'label_vocab_sha256':LABEL_VOCAB_SHA256,'checkpoint_sha256':model_hash,'input_sha256':input_hash,'gec_passes':1,'inference_device':'cuda','inference_precision':precision}
        for cond,outkey,errkey,countkey in [('NORMALIZED_GEC','normalized_gec_output','normalized_gec_error','normalized_gec_rejected_prediction_count'),('NON_NORMALIZED_GEC','non_normalized_gec_output','non_normalized_gec_error','non_normalized_gec_rejected_prediction_count')]:
            layout=layouts[(row['sample_id'],cond)]; keys=row_sentences[(row['sample_id'],cond)]; texts=[]; errors=[]; rejected=0
            for sent,key in zip(layout.sentences,keys):
                pred=done.get(key)
                if pred is None: errors.append('prediction missing'); texts.append(sent.text)
                else:
                    if pred.get('error'): errors.append(pred['error'])
                    rejected+=len(pred.get('rejected_predictions',[])); texts.append(pred['output'])
            value=reassemble_sentences(texts,layout.gaps) if layout.sentences else row['normalizer_output' if cond=='NORMALIZED_GEC' else 'non_normalized_input']
            record[outkey]=None if errors else value; record[errkey]='; '.join(errors) if errors else None; record[countkey]=rejected
        record['inference_failed']=bool(record['normalized_gec_error'] or record['non_normalized_gec_error'])
        output_rows.append(record)
    validate_output_rows(rows,output_rows,model_hash,input_hash)
    output.parent.mkdir(parents=True,exist_ok=True); pq.write_table(pa.Table.from_pylist(output_rows),output,compression='zstd')
    errors=sum(x['inference_failed'] for x in output_rows)
    manifest={'status':'INFERENCE_COMPLETE' if errors==0 else 'INFERENCE_COMPLETE_WITH_ERRORS','evaluation_label':EVALUATION_LABEL,'model_status':MODEL_STATUS,'selected_run_id':STAGE3_RUN_ID,'selected_epoch':STAGE3_EPOCH,'source_dataset_path':'synthetic_challenge_8199.parquet','source_dataset_sha256':SOURCE_DATASET_SHA256,'prepared_input_path':str(input_path),'prepared_input_sha256':input_hash,'rows':len(output_rows),'category_counts':dict(Counter(x['primary_noise_type'] for x in output_rows)),'unique_canonical_parents':len({x['canonical_test_row_id'] for x in output_rows}),'normalization_outputs_present':sum(isinstance(x['normalizer_output'],str) for x in output_rows),'checkpoint_path':str(checkpoint),'checkpoint_filename':checkpoint.name,'checkpoint_sha256':model_hash,'checkpoint_stage_from_payload':service.metadata.get('stage'),'checkpoint_readiness_from_payload':service.metadata.get('readiness_status'),'checkpoint_metadata':dict(service.metadata),'model_id':MODEL_ID,'model_revision':MODEL_REVISION,'encoder_assets_verified':service.metadata.get('encoder_assets_verified'),'encoder_snapshot_revision':service.metadata.get('encoder_snapshot_revision'),'encoder_asset_manifest_sha256':service.metadata.get('encoder_asset_manifest_sha256'),'label_vocab_size':LABEL_VOCAB_SIZE,'label_vocab_sha256':LABEL_VOCAB_SHA256,'transformers_version':transformers.__version__,'torch_version':torch.__version__,'cuda_device':torch.cuda.get_device_name(service.device),'device':str(service.device),'precision':precision,'precision_request':args.precision,'passes':1,'decoder_additional_keep_confidence':service.predictor.additional_confidence,'decoder_min_error_probability':service.predictor.min_error_probability,'initial_batch_size':args.batch_size,'final_batch_size':current_batch,'oom_retries_total':sum(x.get('oom_retries',0) for x in done.values()),'unique_sentence_forms':len(text_tokens),'completed_unique_sentence_forms':len(done),'shared_rows_reused':sum(x['gec_input_same'] for x in output_rows),'failed_sentence_forms':sum(bool(x.get('error')) for x in done.values()),'failed_rows':errors,'output_path':str(output),'output_sha256':sha256(output),'output_rows':len(output_rows),'challenge_ids_preserved':True,'duplicate_ids':0,'condition_pairing_preserved':True,'progress_path':str(progress),'parquet_compression':'zstd','runtime_seconds':time.perf_counter()-start,'completed_utc':datetime.now(timezone.utc).isoformat()}
    manifest_path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:manifest[k] for k in ('status','rows','unique_sentence_forms','failed_rows','checkpoint_sha256','output_sha256','runtime_seconds')},indent=2),flush=True)

def validate_only(args):
    rows,digest=validate_input(Path(args.input))
    print(json.dumps({'status':'INPUT_VALID','evaluation_label':EVALUATION_LABEL,'rows':len(rows),'sha256':digest,'category_counts':dict(Counter(r['primary_noise_type'] for r in rows))},indent=2))

def main():
    parser=argparse.ArgumentParser(); sub=parser.add_subparsers(dest='command',required=True)
    v=sub.add_parser('validate'); v.add_argument('--input',required=True); v.set_defaults(func=validate_only)
    p=sub.add_parser('infer'); p.add_argument('--input',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--output',required=True); p.add_argument('--progress',required=True); p.add_argument('--manifest',required=True); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--precision',choices=('auto','float32','bfloat16'),default='auto'); p.add_argument('--encoder-snapshot-path',required=True); p.add_argument('--encoder-asset-manifest-path',required=True); p.set_defaults(func=infer)
    a=parser.parse_args()
    if getattr(a,'batch_size',1)<1: parser.error('--batch-size must be positive')
    a.func(a)
if __name__=='__main__': main()
