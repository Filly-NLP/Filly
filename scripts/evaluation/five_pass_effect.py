"""Repeat the verified single-pass operation on the frozen 5,197 rows.

No sampling, training, normalization, decoder changes or convergence shortcut.
Run in the production environment. One load; P1 checked before reuse.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from stratified_single_pass import ROOT,OUT,MANIFEST,PREPARED,load_json,write_json,pinned,protected,census

FACTS=OUT/'GEC_FIVE_PASS_FACTS.json'
TRACE=OUT/'GEC_FIVE_PASS_TRACE.json'
PROBE=OUT/'GEC_FIVE_PASS_BENCHMARK.json'

def file_bindings():
    names=['GEC_SINGLE_PASS_SAMPLE_MANIFEST.csv','GEC_SINGLE_PASS_PREDICTIONS.csv',
           'GEC_SINGLE_PASS_ALL_TAG_METRICS.csv','GEC_SINGLE_PASS_SME_FOCUS.md',
           'GEC_SINGLE_PASS_FINAL_EVALUATION.md','GEC_SINGLE_PASS_STRATIFIED_FACTS.json',
           'GEC_SINGLE_PASS_STRATIFIED_METRICS.json','GEC_SINGLE_PASS_STRATIFIED_ROWS.json',
           'GEC_SINGLE_PASS_STRATIFIED_TRACE.jsonl']
    return {name:census.sha256_file(OUT/name) for name in names}

def main():
    import torch
    from app.services.gec import GECService,segment_sentences,tokenize_with_offsets,apply_labels_to_text,reassemble_sentences
    if FACTS.exists() or TRACE.exists(): raise FileExistsError('Five-pass artifacts exist: refuse silent inference rerun')
    started=time.perf_counter()
    facts={'started_utc':datetime.now(timezone.utc).isoformat(),'status':'PREFLIGHT',
           'batch_size':8,'device':'cpu','precision':'torch.float32',
           'protected_before':protected(),'single_pass_artifacts_before':file_bindings(),**pinned()}
    previous=load_json(OUT/'GEC_SINGLE_PASS_STRATIFIED_FACTS.json')
    assert facts['single_pass_artifacts_before'][MANIFEST.name]==previous['manifest_sha256']
    assert facts['single_pass_artifacts_before']['GEC_SINGLE_PASS_PREDICTIONS.csv']==previous['prediction_csv_sha256']
    with MANIFEST.open(encoding='utf-8',newline='') as stream: manifest=list(csv.DictReader(stream))
    with (OUT/'GEC_SINGLE_PASS_PREDICTIONS.csv').open(encoding='utf-8',newline='') as stream:
        prior=list(csv.DictReader(stream))
    prepared=load_json(PREPARED)
    assert len(manifest)==len(prior)==len(prepared)==5197
    mapping={r['pair_id']:r for r in prior}; details={r['pair_id']:r for r in prepared}
    assert len(mapping)==len(details)==5197
    assert {r['pair_id'] for r in manifest}==set(mapping)==set(details)
    records=[]
    for m in manifest:
        p=mapping[m['pair_id']]; d=details[m['pair_id']]
        assert (m['source'],m['target'],m['generation_tag'],m['sampling_group'])==(p['source'],p['target'],p['generation_tag'],p['sampling_group'])
        assert m['source']==d['source_text'] and m['target']==d['target_text'] and m['generation_tag']==d['_stratum']
        assert not p['output_error']
        assert float(p['population_weight'])==int(m['population_tag_count'])/previous['sample_tag_counts'][m['generation_tag']]
        records.append({**d,'population_weight':float(p['population_weight']),
            'pass_0':m['source'],'pass_1':p['output'],
            'pass_1_labels':json.loads(p['predicted_labels']),'pass_1_error':''})
    assert len({r['_stratum'] for r in records if r['is_errorful']})==39
    facts.update(rows=5197,manifest_sha256=previous['manifest_sha256'],
        same_sample_as_single_pass=True,population=previous['population'],
        sampling_group_counts=dict(Counter(r['sampling_group'] for r in records)))
    write_json(FACTS,facts)
    load_started=time.perf_counter()
    service=GECService(checkpoint_path=census.CHECKPOINT,device='cpu')
    assert next(service.model.parameters()).dtype==torch.float32
    service.model.eval()
    facts['model_load_seconds']=time.perf_counter()-load_started
    facts['runtime']={'torch':torch.__version__,'threads':torch.get_num_threads(),
                     'metadata':service.metadata,'additional_confidence':service.predictor.additional_confidence,
                     'min_error_probability':service.predictor.min_error_probability}
    # Match correct_iteratively: original sentence slots and original gaps
    # remain fixed; only each slot's current text changes across passes.
    for record in records:
        layout=segment_sentences(record['pass_0'])
        record['sentence_gaps']=list(layout.gaps)
        record['pass_0_sentence_texts']=[s.text for s in layout.sentences]
        cursor=0;parts=[]
        for sentence in layout.sentences:
            length=len(tokenize_with_offsets(sentence.text).tokens)
            parts.append(apply_labels_to_text(sentence.text,record['pass_1_labels'][cursor:cursor+length]))
            cursor+=length
        assert cursor==len(record['pass_1_labels'])
        assert reassemble_sentences(parts,layout.gaps)==record['pass_1']
        record['pass_1_sentence_texts']=parts
    facts['sentence_layout_policy']='fixed original SOURCE slots and gaps, matching GECService.correct_iteratively'
    def run(texts,label,parts_input=None,gaps_input=None):
        begin=time.perf_counter();layouts=[];slots=[];tokens=[]
        for row_index,text in enumerate(texts):
            if text is None: layouts.append(None);slots.append([]);continue
            if parts_input is None:
                original=segment_sentences(text)
                parts=[sentence.text for sentence in original.sentences];gaps=list(original.gaps)
            else:
                parts=parts_input[row_index];gaps=gaps_input[row_index]
                assert reassemble_sentences(parts,gaps)==text
            layouts.append((parts,gaps));indices=[];flat=[]
            for sentence_text in parts:
                words=tokenize_with_offsets(sentence_text).tokens
                indices.append(len(tokens) if words else None)
                if words: tokens.append(words);flat.extend(words)
            assert tuple(flat)==tokenize_with_offsets(text).tokens
            slots.append(indices)
        predictions=[]
        for offset in range(0,len(tokens),8):
            predictions.extend(service.predictor.predict(tokens[offset:offset+8],batch_size=8))
            if len(texts)>100 and (offset%320==0 or offset+8>=len(tokens)):
                print(f'{label}: {min(offset+8,len(tokens))}/{len(tokens)} source slots; {time.perf_counter()-begin:.1f}s',flush=True)
        assert len(predictions)==len(tokens)
        outputs=[];labels=[];errors=[];new_parts=[]
        for text,layout,indices in zip(texts,layouts,slots):
            if text is None:
                outputs.append(None);labels.append([]);new_parts.append(None);errors.append('BLOCKED_BY_PRIOR_DECODER_ERROR');continue
            fragments=[];row_labels=[];row_errors=[]
            for sentence_text,index in zip(layout[0],indices):
                predicted=predictions[index].labels if index is not None else ()
                row_labels.extend(predicted)
                try: fragments.append(apply_labels_to_text(sentence_text,predicted))
                except ValueError as exc:
                    fragments.append(sentence_text)  # never claimed as output
                    row_errors.append(f'{type(exc).__name__}: {exc}')
            outputs.append(None if row_errors else reassemble_sentences(fragments,layout[1]))
            new_parts.append(None if row_errors else fragments)
            labels.append(row_labels);errors.append('; '.join(row_errors))
        elapsed=time.perf_counter()-begin
        return outputs,labels,errors,new_parts,{'rows':len(texts),'slots':len(tokens),'elapsed_seconds':elapsed,
                                    'rows_per_second':len(texts)/elapsed,'output_errors':sum(bool(e) for e in errors)}
    # This is a benchmark subset of the frozen sample, not a new evaluation sample.
    probe_indices=sorted(range(5197),key=lambda i:hashlib.sha256(
        f"42\0five-pass-equivalence\0{records[i]['pair_id']}".encode('utf-8')).digest())[:100]
    probe_ids=[records[i]['pair_id'] for i in probe_indices]
    checked,checked_labels,check_errors,_,timing=run([records[i]['pass_0'] for i in probe_indices],'P1 EQUIVALENCE')
    matches=sum(output==records[i]['pass_1'] for i,output in zip(probe_indices,checked))
    facts['pass1_equivalence']={'N':100,'exact_matches':matches,'rate':matches/100,
                              'exact_label_matches':sum(lab==records[i]['pass_1_labels'] for i,lab in zip(probe_indices,checked_labels)),
                              'pair_ids':probe_ids,'timing':timing,'errors':check_errors}
    facts['existing_pass1_reused']=matches==100 and facts['pass1_equivalence']['exact_label_matches']==100
    write_json(FACTS,facts)
    if not facts['existing_pass1_reused']:
        facts['pass1_discrepancies']=[{'pair_id':records[i]['pair_id'],'stored':records[i]['pass_1'],'current':output}
                                    for i,output in zip(probe_indices,checked) if output!=records[i]['pass_1']]
        out,labels,errors,parts,timing=run([r['pass_0'] for r in records],'FULL P1 RECOMPUTATION')
        for row,text,lab,error,part in zip(records,out,labels,errors,parts):
            row.update(pass_1=text,pass_1_labels=lab,pass_1_error=error,pass_1_sentence_texts=part)
        facts['pass1_recompute_timing']=timing
    print('P1 EQUIVALENCE',matches,'/100; reuse=',facts['existing_pass1_reused'],flush=True)
    benchmarks={};cached={};current=[records[i]['pass_1'] for i in probe_indices]
    parts=[records[i]['pass_1_sentence_texts'] for i in probe_indices]
    gaps=[records[i]['sentence_gaps'] for i in probe_indices]
    for iteration in range(2,6):
        current,labels,errors,parts,timing=run(current,f'BENCHMARK P{iteration}',parts,gaps)
        benchmarks[str(iteration)]=timing
        cached[str(iteration)]=[{'output':text,'labels':lab,'error':error,'sentence_texts':part} for text,lab,error,part in zip(current,labels,errors,parts)]
        print('BENCHMARK',iteration,json.dumps(timing),flush=True)
    remaining=5197-100
    eta=sum(remaining/item['rows_per_second'] for item in benchmarks.values())
    spent=time.perf_counter()-started
    facts.update(benchmark=benchmarks,remaining_eta_seconds=eta,
                 projected_total_seconds=spent+eta,
                 conservative_projected_total_seconds=spent+1.25*eta+120,
                 projection_margin='25% remaining inference plus 120 seconds offline scoring/postflight',runtime_limit_seconds=7200)
    write_json(PROBE,{'probe_ids':probe_ids,'pass1_equivalence':facts['pass1_equivalence'],
                     'pass_benchmarks':benchmarks,'cached_outputs':cached,'remaining_eta_seconds':eta})
    if facts['conservative_projected_total_seconds']>7200:
        facts['status']='STOPPED_AFTER_BENCHMARK_ETA';write_json(FACTS,facts)
        print('STOPPED: projected total',spent+eta,'seconds',flush=True);return
    facts['status']='FULL_ITERATIVE_RUN';write_json(FACTS,facts)
    print('PROCEED: remaining ETA',eta/60,'minutes',flush=True)
    probe_positions={index:position for position,index in enumerate(probe_indices)}
    full_indices=[index for index in range(5197) if index not in probe_positions]
    facts['pass_timings']={}
    for iteration in range(2,6):
        # The cached 100 chains have already received each pass exactly once.
        for index,position in probe_positions.items():
            item=cached[str(iteration)][position]
            records[index][f'pass_{iteration}']=item['output']
            records[index][f'pass_{iteration}_labels']=item['labels']
            records[index][f'pass_{iteration}_error']=item['error']
            records[index][f'pass_{iteration}_sentence_texts']=item['sentence_texts']
        current=[records[i][f'pass_{iteration-1}'] for i in full_indices]
        outputs,labels,errors,parts,timing=run(current,f'FULL P{iteration}',
            [records[i][f'pass_{iteration-1}_sentence_texts'] for i in full_indices],
            [records[i]['sentence_gaps'] for i in full_indices])
        for index,text,lab,error,part in zip(full_indices,outputs,labels,errors,parts):
            records[index][f'pass_{iteration}']=text
            records[index][f'pass_{iteration}_labels']=lab
            records[index][f'pass_{iteration}_error']=error
            records[index][f'pass_{iteration}_sentence_texts']=part
        facts['pass_timings'][str(iteration)]={'full_remaining':timing,'cached_probe':benchmarks[str(iteration)],
                                              'all_rows_seconds':timing['elapsed_seconds']+benchmarks[str(iteration)]['elapsed_seconds']}
        facts['completed_pass']=iteration
        write_json(TRACE,records);facts['trace_sha256']=census.sha256_file(TRACE);write_json(FACTS,facts)
        print('PASS COMPLETE',iteration,'5197 rows; errors',sum(bool(r[f'pass_{iteration}_error']) for r in records),flush=True)
    facts['protected_after']=protected();assert facts['protected_before']==facts['protected_after']
    facts['single_pass_artifacts_after']=file_bindings()
    assert facts['single_pass_artifacts_before']==facts['single_pass_artifacts_after']
    for name,entry in pinned().items(): facts[name]['post_sha256']=entry['sha256']
    facts['inference_stage_seconds']=time.perf_counter()-started
    facts['inference_finished_utc']=datetime.now(timezone.utc).isoformat()
    facts['status']='INFERENCE_COMPLETE';write_json(FACTS,facts)
    print('FIVE-PASS INFERENCE COMPLETE',facts['inference_stage_seconds']/60,'minutes',flush=True)

if __name__=='__main__':main()
