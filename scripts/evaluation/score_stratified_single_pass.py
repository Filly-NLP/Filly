"""Offline scorer: authoritative exact-label counts; locus-safe diagnostics.

No model is loaded or invoked. F0.5 is always derived from summed TP/FP/FN.
"""
from pathlib import Path
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from stratified_single_pass import OUT,FACTS,RAW,MANIFEST,PREPARED,load_json,write_json,census,protected
from filly_gec.evaluation.edit_metrics import correction_tag_metrics,correction_metrics,final_output_edit_counts,_final_output_edit_sets,_prf
from filly_gec.tagging.tokenizer import tokenize_text,tokenize_with_offsets
from app.services.gec_checkpoint.tokenizer import tokenize_text as production_tokens
from app.services.gec_checkpoint.segmentation import segment_sentences
from app.services.gec import _vocabulary_sha256

PRONOUNS={'siya','niya','sila','nila','ako','ko','kami','namin','tayo','natin',
          'ikaw','ka','mo','kayo','ninyo','ito','iyan','iyon','nito','niyan','niyon'}

def unique_alignment(source,target):
    """Require exactly one optimal Levenshtein path, not a chosen tie-break."""
    a,b=tokenize_text(source),tokenize_text(target)
    if a==b: return True
    costs=list(range(len(b)+1)); ways=[1]*(len(b)+1)
    for i,word in enumerate(a,1):
        next_cost=[i]; next_ways=[1]
        for j,other in enumerate(b,1):
            candidates=[(costs[j-1]+(word!=other),ways[j-1]),
                        (costs[j]+1,ways[j]),(next_cost[j-1]+1,next_ways[j-1])]
            minimum=min(x[0] for x in candidates)
            next_cost.append(minimum)
            next_ways.append(min(2,sum(count for cost,count in candidates if cost==minimum)))
        costs,ways=next_cost,next_ways
    return ways[-1]==1

def diagnostics(row):
    source,target,output=row['source_text'],row['target_text'],row['output']
    result={'intended_edit_corrected':None,'collateral_edit':None,'collateral_edit_count':None,
            'diagnostic_status':'UNAVAILABLE_OUTPUT_ERROR','wrong_pronoun':None,'wrong_morphology':None,
            'casing_position':'','expected_missing_word':'','expected_insertion_location':None,
            'exact_word_restored':None,'correct_position':None,'wrong_word':None,'wrong_position':None,'no_insertion':None}
    if not row['is_errorful']:
        if output is not None:
            result.update(intended_edit_corrected=None,collateral_edit=output!=source,
                          collateral_edit_count=final_output_edit_counts(source,source,output)['predicted_edit_count'],
                          diagnostic_status='IDENTITY')
        return result
    gold=_final_output_edit_sets(source,target)
    gold_unique=bool(gold) and unique_alignment(source,target)
    if row['_stratum'].startswith('$TRANSFORM_CASE_'):
        changed=[i for i,label in enumerate(row['gold_labels'] or []) if label!='$KEEP']
        original=tokenize_with_offsets(source)
        initial=set()
        for sentence in segment_sentences(source).sentences:
            # Exact original source offsets are retained by segmentation.
            for i,span in enumerate(original.spans):
                if sentence.start<=span.start<sentence.end and any(c.isalpha() for c in span.text):
                    initial.add(i); break
        if changed: result['casing_position']='sentence-initial' if all(i in initial for i in changed) else 'internal/non-initial'
    if row['_stratum']=='$APPEND_t1':
        inserts=[edit for edit in gold.elements() if edit[1]=='insert']
        if len(gold)==1 and len(inserts)==1:
            result['expected_missing_word']=inserts[0][3]
            if gold_unique: result['expected_insertion_location']=inserts[0][0]
    if output is None: return result
    predicted=_final_output_edit_sets(source,output)
    predicted_unique=unique_alignment(source,output)
    reliable=gold_unique and predicted_unique
    if output==target:
        result.update(intended_edit_corrected=True,collateral_edit=False,collateral_edit_count=0,
                      diagnostic_status='EXACT_TARGET')
    elif output==source:
        result.update(intended_edit_corrected=False,collateral_edit=False,collateral_edit_count=0,
                      diagnostic_status='UNCHANGED_SOURCE')
    elif reliable:
        corrected=not bool(gold-predicted)
        # Incorrect operations at the intended locus are wrong corrections;
        # only extra operations outside all gold loci are collateral.
        def locus(edit):
            return (edit[0],'insertion-boundary',edit[4]) if edit[1]=='insert' else (edit[0],'source-token',0)
        loci={locus(edit) for edit in gold}
        extra=predicted-gold
        collateral=sum(count for edit,count in extra.items() if locus(edit) not in loci)
        result.update(intended_edit_corrected=corrected,collateral_edit=collateral>0,
                      collateral_edit_count=collateral,diagnostic_status='UNIQUE_SOURCE_RELATIVE_ALIGNMENT')
    else:
        result['diagnostic_status']='UNAVAILABLE_AMBIGUOUS_OR_TOKEN_INVISIBLE_ALIGNMENT'
    if reliable or output in (source,target):
        # Replacement-specific diagnoses require an unambiguous gold locus.
        if gold_unique:
            wrong=[actual for expected in gold for actual in predicted
                   if expected[1]=='replace' and actual[1]=='replace'
                   and actual[0]==expected[0] and actual[3]!=expected[3]]
            if row['_stratum'].startswith('$REPLACE_') and row['_stratum'][9:] in {'siya','niya','sila','nila'}:
                result['wrong_pronoun']=any(edit[3].lower() in PRONOUNS for edit in wrong)
            if row['_stratum'].startswith('$TRANSFORM_VERB_'):
                result['wrong_morphology']=bool(wrong)
        if row['_stratum']=='$APPEND_t1' and gold_unique and result['expected_insertion_location'] is not None:
            expected=result['expected_missing_word']; position=result['expected_insertion_location']
            inserted=[edit for edit in predicted.elements() if edit[1]=='insert']
            result.update(exact_word_restored=any(e[3]==expected for e in inserted),
                correct_position=any(e[0]==position for e in inserted),
                wrong_word=any(e[0]==position and e[3]!=expected for e in inserted),
                wrong_position=any(e[3]==expected and e[0]!=position for e in inserted),
                no_insertion=not inserted)
    return result

def aggregate(rows,weighted=False,label_key='label_counts'):
    counts=Counter()
    for row in rows:
        scale=row['population_weight'] if weighted else 1
        for key in ('tp','fp','fn'): counts[key]+=row[label_key][key]*scale
    return _prf(counts['tp'],counts['fp'],counts['fn'])

def tag_summary(tag,rows,population):
    valid=[r for r in rows if r['intended_edit_corrected'] is not None]
    collateral=[r for r in rows if r['collateral_edit'] is not None]
    intended=sum(r['intended_edit_corrected'] for r in valid)
    coll=sum(r['collateral_edit'] for r in collateral)
    summary={'generation_tag':tag,'population_N':population,'N':len(rows),
        'exact_match_count':sum(r['exact_match'] for r in rows),
        'exact_match_rate':sum(r['exact_match'] for r in rows)/len(rows),
        'intended_error_correct_count':intended,'intended_error_correct_rate':intended/len(valid) if valid else None,
        'intended_edit_scored_N':len(valid),'intended_edit_unavailable_N':len(rows)-len(valid),
        'unchanged_count':sum(r['unchanged'] for r in rows),'unchanged_rate':sum(r['unchanged'] for r in rows)/len(rows),
        'wrong_correction_count':sum(not r['exact_match'] and not r['unchanged'] and r['output'] is not None for r in rows),
        'collateral_edit_count':coll,'collateral_edit_rate':coll/len(collateral) if collateral else None,
        'collateral_edit_scored_N':len(collateral),'collateral_edit_unavailable_N':len(rows)-len(collateral),
        'output_error_count':sum(r['output'] is None for r in rows),
        'gold_label_scored_N':sum(r['gold_labels'] is not None for r in rows)}
    summary.update(aggregate(rows)); summary['raw_argmax_f0_5']=aggregate(rows,label_key='raw_counts')['f0_5']
    for name in ('wrong_pronoun','wrong_morphology','exact_word_restored','correct_position','wrong_word','wrong_position','no_insertion'):
        available=[r for r in rows if r[name] is not None]
        summary[name+'_count']=sum(r[name] for r in available)
        summary[name+'_scored_N']=len(available)
    return summary

def main():
    started=time.perf_counter(); facts=load_json(FACTS)
    assert facts['status']=='INFERENCE_COMPLETE'
    assert census.sha256_file(RAW)==facts['prediction_trace_sha256']
    assert census.sha256_file(MANIFEST)==facts['manifest_sha256']
    rows=[json.loads(line) for line in RAW.read_text(encoding='utf-8').splitlines()]
    evidence=load_json(OUT.parent/'.stage3-remediation/checkpoint-evidence.json')
    vocabulary=evidence['label_vocab']
    assert _vocabulary_sha256(vocabulary)==facts['runtime']['metadata']['label_vocab_sha256']
    assert len(rows)==facts['selected_rows'] and len({r['pair_id'] for r in rows})==len(rows)
    counts=Counter(r['_stratum'] for r in rows)
    for index,row in enumerate(rows):
        assert tokenize_text(row['source_text'])==production_tokens(row['source_text'])
        assert row['inference_passes']==1
        assert row['gold_labels'] is not None,'Refuse a silently incomplete exact-label score'
        row['label_counts']=correction_tag_metrics([row['gold_labels']],[row['predicted_labels']])
        row['raw_counts']=correction_tag_metrics([row['gold_labels']],[row['raw_argmax_labels']])
        row['population_weight']=row['population_tag_count']/counts[row['_stratum']]
        row['exact_match']=row['output']==row['target_text']
        row['unchanged']=row['output']==row['source_text']
        row.update(diagnostics(row))
        row['output_edit_counts']=None if row['output'] is None else final_output_edit_counts(row['source_text'],row['target_text'],row['output'])
        if index%1000==0: print('OFFLINE SCORING',index,'/',len(rows),flush=True)
    population=facts['population']; grouped=defaultdict(list)
    for row in rows: grouped[row['_stratum']].append(row)
    summaries=[tag_summary(tag,grouped[tag],n) for tag,n in population['tag_counts'].items()]
    assert len(summaries)==39
    primary=aggregate(rows); weighted=aggregate(rows,True)
    raw=aggregate(rows,label_key='raw_counts'); raw_weighted=aggregate(rows,True,'raw_counts')
    identities=grouped['__IDENTITY__']; identity_success=sum(r['exact_match'] for r in identities)
    unwanted=sum(sum(label!='$KEEP' for label in r['predicted_labels']) for r in identities)
    successful=[r for r in rows if r['output'] is not None]
    authoritative_text=correction_metrics([r['target_text'] for r in successful],[r['output'] for r in successful],
                                        is_identity=[not r['is_errorful'] for r in successful])
    metrics={'scope':'STRATIFIED_DIAGNOSTIC_SCORE','stratified':primary,'population_weighted':weighted,
        'raw_argmax_head_stratified':raw,'raw_argmax_head_population_weighted':raw_weighted,
        'errorful_stratified':aggregate([r for r in rows if r['is_errorful']]),
        'errorful_population_weighted':aggregate([r for r in rows if r['is_errorful']],True),
        'raw_argmax_head_errorful_population_weighted':aggregate([r for r in rows if r['is_errorful']],True,'raw_counts'),
        'sentence_exact_match':sum(r['exact_match'] for r in rows)/len(rows),
        'sentence_exact_match_count':sum(r['exact_match'] for r in rows),
        'population_weighted_sentence_exact_match':sum(r['exact_match']*r['population_weight'] for r in rows)/150000,
        'identity':{'N':len(identities),'preserved':identity_success,'preservation_rate':identity_success/len(identities),
            'false_edit_rate':1-identity_success/len(identities),
            'unnecessary_change_rate':sum(r['output'] is not None and r['output']!=r['source_text'] for r in identities)/len(identities),
            'output_error_rate':sum(r['output'] is None for r in identities)/len(identities),
            'output_errors':sum(r['output'] is None for r in identities),
            'average_unwanted_edits':unwanted/len(identities),'unwanted_label_edits':unwanted},
        'output_errors':sum(r['output'] is None for r in rows),'authoritative_text_valid_outputs':authoritative_text,
        'population_weight_sum':sum(r['population_weight'] for r in rows),
        'dev_raw_f0_5':0.83881,'weighted_decoded_vs_dev_difference':weighted['f0_5']-0.83881,
        'weighted_raw_head_vs_dev_difference':raw_weighted['f0_5']-0.83881}
    oov=Counter(label for r in rows for label in r['gold_labels'] if label!='$KEEP' and label not in vocabulary)
    metrics['gold_oov_edit_count']=sum(oov.values());metrics['gold_oov_labels']=dict(oov)
    metrics['successful_output_rows']=len(successful)
    metrics['successful_output_population_weight']=sum(r['population_weight'] for r in successful)
    metrics['successful_output_population_fraction']=metrics['successful_output_population_weight']/150000
    valid_edits=[r for r in rows if r['output_edit_counts'] is not None]
    metrics['output_edit_stratified']=aggregate(valid_edits,label_key='output_edit_counts')
    metrics['output_edit_population_weighted']=aggregate(valid_edits,True,'output_edit_counts')
    metrics['output_edit_scored_N']=len(valid_edits)
    write_json(OUT/'GEC_SINGLE_PASS_STRATIFIED_METRICS.json',metrics)
    write_json(OUT/'GEC_SINGLE_PASS_STRATIFIED_SCORED_ROWS.json',rows)
    with (OUT/'GEC_SINGLE_PASS_ALL_TAG_METRICS.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    fields=['pair_id','generation_tag','error_family','sampling_group','source','target','output','exact_match',
            'intended_edit_corrected','unchanged','collateral_edit','collateral_edit_count','diagnostic_status',
            'expected_missing_word','expected_insertion_location','exact_word_restored','correct_position',
            'wrong_word','wrong_position','no_insertion','wrong_pronoun','wrong_morphology','casing_position',
            'gold_labels','predicted_labels','raw_argmax_labels','tp','fp','fn','raw_tp','raw_fp','raw_fn',
            'population_weight','output_error','inference_passes','evaluation_scope']
    with (OUT/'GEC_SINGLE_PASS_PREDICTIONS.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:
            values={key:row.get(key) for key in fields}
            values.update(generation_tag=row['_stratum'],error_family=','.join(row['error_families']),
                source=row['source_text'],target=row['target_text'],evaluation_scope='STRATIFIED_DIAGNOSTIC_SAMPLE')
            for key in ('gold_labels','predicted_labels','raw_argmax_labels'): values[key]=json.dumps(row[key],ensure_ascii=False)
            values.update({key:row['label_counts'][key] for key in ('tp','fp','fn')})
            values.update({'raw_'+key:row['raw_counts'][key] for key in ('tp','fp','fn')})
            writer.writerow(values)
    facts['offline_scoring_seconds']=time.perf_counter()-started
    facts['actual_compute_wall_seconds']=facts['preparation_seconds']+facts['inference_stage_seconds']+facts['offline_scoring_seconds']
    facts['scoring_finished_utc']=datetime.now(timezone.utc).isoformat()
    facts['actual_wall_seconds']=(datetime.fromisoformat(facts['scoring_finished_utc'])-datetime.fromisoformat(facts['started_utc'])).total_seconds()
    facts['protected_final']=protected();assert facts['protected_final']==facts['protected_before']
    facts['prediction_csv_sha256']=census.sha256_file(OUT/'GEC_SINGLE_PASS_PREDICTIONS.csv')
    facts['metrics_csv_sha256']=census.sha256_file(OUT/'GEC_SINGLE_PASS_ALL_TAG_METRICS.csv')
    facts['status']='SCORED'
    write_json(FACTS,facts)
    print(json.dumps(metrics,indent=2),flush=True)

if __name__=='__main__': main()
