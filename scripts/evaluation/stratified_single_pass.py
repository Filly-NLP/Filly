"""Frozen stratified sample -> verified one-pass decoder -> authoritative metrics.

Data environment: --prepare / --score. Production environment: --infer.
No iterative entrypoint is called and no model output becomes a model input.
"""
from pathlib import Path
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'Filly/reports'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT/'Filly/backend'))
sys.path.insert(0, str(ROOT/'Grammar-Error-Correction/src'))
sys.dont_write_bytecode = True
os.environ['GECTOR_LOCAL_FILES_ONLY'] = 'true'
import all_error_type_eval as census
from single_pass_test_eval import protected

PRIORITY = {'$REPLACE_siya','$REPLACE_niya','$REPLACE_sila','$REPLACE_nila',
            '$TRANSFORM_CASE_CAPITAL','$TRANSFORM_CASE_LOWER','$APPEND_t1',
            '$TRANSFORM_VERB_BASE','$TRANSFORM_VERB_COMPACT','$TRANSFORM_VERB_COMPOBJ',
            '$TRANSFORM_VERB_CONTACT','$TRANSFORM_VERB_CONTOBJ','$TRANSFORM_VERB_INCACT',
            '$TRANSFORM_VERB_INCOBJ','$TRANSFORM_VERB_RECCOMP'}
FACTS = OUT/'GEC_SINGLE_PASS_STRATIFIED_FACTS.json'
PREPARED = OUT/'GEC_SINGLE_PASS_STRATIFIED_ROWS.json'
MANIFEST = OUT/'GEC_SINGLE_PASS_SAMPLE_MANIFEST.csv'
RAW = OUT/'GEC_SINGLE_PASS_STRATIFIED_TRACE.jsonl'

def write_json(path, value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def load_json(path): return json.loads(path.read_text(encoding='utf-8'))

def pinned():
    result={}
    for name,path,expected in [('dataset',census.TEST_DATA,census.EXPECTED['test_sha256']),
                               ('checkpoint',census.CHECKPOINT,census.EXPECTED['checkpoint_sha256'])]:
        actual=census.sha256_file(path)
        if actual != expected: raise ValueError(f'{name} hash mismatch')
        result[name]={'path':str(path),'sha256':actual}
    return result

def prepare():
    from filly_gec.data.contract import GECRecord
    from filly_gec.tagging.edits import preprocess_records
    started=time.perf_counter()
    facts={'started_utc':datetime.now(timezone.utc).isoformat(),'seed':42,'passes':1,
           'batch_size':8,'device':'cpu','precision':'torch.float32',
           'requested_rows':5550,'protected_before':protected(),**pinned()}
    tags=census.load_tags(); assert len(tags)==39 and len(PRIORITY)==15
    quotas={tag['id']:150 if tag['id'] in PRIORITY else 75 for tag in tags}
    quotas['__IDENTITY__']=1500
    population,samples=census.scan_frozen_test(tags,quotas,42)
    facts['population']=population
    facts['quotas']=quotas
    counts={**population['tag_counts'],'__IDENTITY__':population['identity']}
    rows=[]; shortfalls={}
    for tag in [t['id'] for t in tags]+['__IDENTITY__']:
        selected=samples[tag]
        assert len(selected)==min(quotas[tag],counts[tag])
        if len(selected)<quotas[tag]: shortfalls[tag]=quotas[tag]-len(selected)
        for row in selected:
            row['sampling_group']='identity' if tag=='__IDENTITY__' else ('priority' if tag in PRIORITY else 'other_errorful')
            row['population_tag_count']=counts[tag]
            rows.append(row)
    fields=['pair_id','generation_tag','error_family','source','target','sampling_group','population_tag_count','seed']
    with MANIFEST.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for row in rows:
            writer.writerow(dict(pair_id=row['pair_id'],generation_tag=row['_stratum'],
                error_family=','.join(row['error_families']),source=row['source_text'],target=row['target_text'],
                sampling_group=row['sampling_group'],population_tag_count=row['population_tag_count'],seed=42))
    facts['manifest_sha256']=census.sha256_file(MANIFEST)
    facts['selected_rows']=len(rows)
    facts['shortfalls']=shortfalls
    facts['sampling_group_counts']=dict(Counter(r['sampling_group'] for r in rows))
    facts['sample_tag_counts']=dict(Counter(r['_stratum'] for r in rows))
    facts['status']='MANIFEST_FROZEN_BEFORE_INFERENCE'
    write_json(FACTS,facts)
    # Stage alias is an in-memory consumer adapter; physical Parquet is untouched.
    records=[GECRecord.from_mapping({**row,'dataset_stage':'stage3'},physical_split='synthetic_test',expected_stage='stage3') for row in rows]
    prepared=preprocess_records(records)
    gold={x.pair_id:list(x.labels) for x in prepared.admitted}
    quarantine={x.pair_id:x.reason for x in prepared.quarantine}
    for row in rows:
        row['gold_labels']=gold.get(row['pair_id'])
        row['gold_label_status']='EXACT_ROUNDTRIP' if row['pair_id'] in gold else 'UNAVAILABLE: '+quarantine[row['pair_id']]
    facts['gold_label_admitted']=len(gold)
    facts['gold_label_quarantine']=quarantine
    facts['preparation_seconds']=time.perf_counter()-started
    write_json(PREPARED,rows)
    facts['prepared_sha256']=census.sha256_file(PREPARED)
    write_json(FACTS,facts)
    print(json.dumps({k:facts[k] for k in ['selected_rows','shortfalls','sampling_group_counts','manifest_sha256','gold_label_admitted','gold_label_quarantine']},ensure_ascii=False),flush=True)

def infer():
    import torch
    from app.services.gec import GECService,segment_sentences,tokenize_with_offsets,apply_labels_to_text,reassemble_sentences
    started=time.perf_counter(); facts=load_json(FACTS)
    assert census.sha256_file(MANIFEST)==facts['manifest_sha256']
    assert census.sha256_file(PREPARED)==facts['prepared_sha256']
    assert protected()==facts['protected_before']
    pinned()
    rows=load_json(PREPARED)
    if RAW.exists(): raise FileExistsError('Trace already exists; refuse silent inference rerun')
    load_started=time.perf_counter()
    service=GECService(checkpoint_path=census.CHECKPOINT,device='cpu')
    facts['model_load_seconds']=time.perf_counter()-load_started
    assert next(service.model.parameters()).dtype==torch.float32
    service.model.eval()
    facts['runtime']={'torch':torch.__version__,'threads':torch.get_num_threads(),
        'metadata':service.metadata,'additional_confidence':service.predictor.additional_confidence,
        'min_error_probability':service.predictor.min_error_probability}
    layouts=[]; slot_map=[]; tokens=[]
    for row in rows:
        layout=segment_sentences(row['source_text']); layouts.append(layout); slots=[]
        flat=[]
        for sentence in layout.sentences:
            words=tokenize_with_offsets(sentence.text).tokens
            slots.append(len(tokens) if words else None)
            if words: tokens.append(words); flat.extend(words)
        assert tuple(flat)==tokenize_with_offsets(row['source_text']).tokens
        slot_map.append(slots)
    facts['model_sentence_slots']=len(tokens)
    facts['rows_with_multiple_slots']=sum(sum(x is not None for x in slots)>1 for slots in slot_map)
    # A read-only observer records raw argmax from the SAME forward call.
    # It returns None, so the authoritative predictor's logits/decoding are untouched.
    observed=[]
    def observer(_model,_args,_kwargs,output):
        assert torch.is_inference_mode_enabled() and not service.model.training
        observed.append(output.correction_logits.argmax(dim=-1).cpu().tolist())
    hook=service.model.register_forward_hook(observer,with_kwargs=True)
    predictions=[]; raw_labels=[]; inference_started=time.perf_counter()
    inverse={v:k for k,v in service.label_vocab.items()}
    try:
        for offset in range(0,len(tokens),8):
            chunk=tokens[offset:offset+8]; observed.clear()
            predictions.extend(service.predictor.predict(chunk,batch_size=8))
            assert len(observed)==1
            encoded=service.tokenizer([list(x) for x in chunk],is_split_into_words=True,
                return_tensors='pt',padding=True,truncation=False)
            for index,words in enumerate(chunk):
                first={}
                for position,word in enumerate(encoded.word_ids(index)):
                    if word is not None: first.setdefault(word,position)
                assert sorted(first)==list(range(len(words)))
                raw_labels.append([inverse[observed[0][index][first[word]]] for word in range(len(words))])
            if offset%200==0 or offset+8>=len(tokens):
                elapsed=time.perf_counter()-inference_started
                facts['progress_slots']=min(offset+8,len(tokens))
                facts['progress_seconds']=elapsed
                facts['status']='INFERENCE_RUNNING'
                write_json(FACTS,facts)
                print(f"SINGLE PASS {facts['progress_slots']}/{len(tokens)} source slots; {elapsed:.1f}s",flush=True)
    finally: hook.remove()
    facts['inference_seconds']=time.perf_counter()-inference_started
    assert len(predictions)==len(raw_labels)==len(tokens)
    with RAW.open('x',encoding='utf-8') as stream:
        for row,layout,slots in zip(rows,layouts,slot_map):
            texts=[]; labels=[]; head=[]; errors=[]
            for sentence,index in zip(layout.sentences,slots):
                lab=predictions[index].labels if index is not None else ()
                try: texts.append(apply_labels_to_text(sentence.text,lab))
                except ValueError as exc:
                    texts.append(sentence.text)  # placeholder only; no output is claimed
                    errors.append(f'{type(exc).__name__}: {exc}')
                labels.extend(lab)
                if index is not None: head.extend(raw_labels[index])
            record={**row,'output':None if errors else reassemble_sentences(texts,layout.gaps),
                'output_error':'; '.join(errors),'predicted_labels':labels,
                'raw_argmax_labels':head,'inference_passes':1}
            assert len(labels)==len(head)==len(tokenize_with_offsets(row['source_text']).tokens)
            stream.write(json.dumps(record,ensure_ascii=False)+'\n')
    facts['inference_stage_seconds']=time.perf_counter()-started
    facts['prediction_trace_sha256']=census.sha256_file(RAW)
    facts['prediction_rows']=len(rows)
    facts['protected_after']=protected()
    assert facts['protected_before']==facts['protected_after']
    for name,value in pinned().items(): facts[name]['post_sha256']=value['sha256']
    assert census.sha256_file(MANIFEST)==facts['manifest_sha256']
    facts['status']='INFERENCE_COMPLETE'
    write_json(FACTS,facts)
    print('INFERENCE COMPLETE',len(rows),'rows',facts['inference_seconds'],'seconds',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('phase',choices=['prepare','infer'])
    args=parser.parse_args()
    if args.phase=='prepare': prepare()
    else: infer()
