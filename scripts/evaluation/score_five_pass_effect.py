"""Offline, original-SOURCE-relative scoring for each iterative endpoint."""
from pathlib import Path
import csv
import json
import re
import sys
import time
from collections import Counter,defaultdict
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from five_pass_effect import OUT,FACTS,TRACE,load_json,write_json,census,protected,file_bindings
from score_stratified_single_pass import diagnostics,unique_alignment
from filly_gec.evaluation.edit_metrics import _prf,final_output_edit_counts,_final_output_edit_sets,correction_metrics

TERMINALS='.!?！？。…‼⁇⁈⁉'
TERMINAL_RUN=re.compile('['+re.escape(TERMINALS)+']+')

def temporal(outputs,target):
    exact=[text==target for text in outputs]
    first=next((i+1 for i,value in enumerate(exact) if value),'NEVER')
    regression=any(exact[i] and not exact[j] for i in range(5) for j in range(i+1,5))
    recovered=any(exact[i] and not exact[j] and exact[k] for i in range(5) for j in range(i+1,5) for k in range(j+1,5))
    convergence=next((i+1 for i in range(4) if all(text==outputs[i] for text in outputs[i+1:])),
                     'STILL_CHANGING_AT_P5') if all(text is not None for text in outputs) else 'UNAVAILABLE_OUTPUT_ERROR'
    return {'first_correct_pass':first,'later_regression':regression,
            'stable_correction':any(exact) and not regression,'recovered_after_regression':recovered,
            'convergence_pass':convergence,'ever_correct':any(exact)}

def punctuation(outputs):
    counts=[sum(character in TERMINALS for character in text) if text is not None else None for text in outputs]
    runs=[max((len(m.group()) for m in TERMINAL_RUN.finditer(text)),default=0) if text is not None else None for text in outputs]
    first=next((p for p in range(1,6) if counts[p] is not None and counts[p-1] is not None
                and runs[p]>=2 and runs[p]>runs[p-1] and counts[p]>counts[p-1]),None)
    monotonic=all(c is not None for c in counts) and all(a<=b for a,b in zip(counts,counts[1:])) and counts[-1]>counts[0]
    return {'punctuation_counts':counts,'terminal_run_lengths':runs,'punctuation_amplification':first is not None,
            'first_amplification_pass':first,'monotonic_punctuation_growth':monotonic,
            'maximum_punctuation_gain':max((c-counts[0] for c in counts if c is not None),default=0),
            'maximum_terminal_run':max((c for c in runs if c is not None),default=0)}

def transition(previous,current,target):
    if previous is None or current is None:return 'OUTPUT_ERROR'
    before=previous==target;after=current==target
    return 'STAYED_CORRECT' if before and after else ('REGRESSED' if before else ('IMPROVED' if after else 'STAYED_INCORRECT'))

def aggregate(rows,pass_number,weighted):
    total=Counter()
    valid=0;weight=0
    for row in rows:
        count=row['pass_scores'][str(pass_number)]
        if count is None: continue
        scale=row['population_weight'] if weighted else 1
        valid+=1;weight+=row['population_weight']
        for key in ('tp','fp','fn'):total[key]+=scale*count[key]
    result=_prf(total['tp'],total['fp'],total['fn'])
    result.update(scored_N=valid,represented_population_weight=weight)
    return result

def main():
    started=time.perf_counter();facts=load_json(FACTS)
    assert facts['status'] in ('INFERENCE_COMPLETE','SCORED')
    assert census.sha256_file(TRACE)==facts['trace_sha256']
    records=load_json(TRACE)
    cache_path=OUT/'GEC_FIVE_PASS_ENDPOINT_CACHE.json'
    cache=load_json(cache_path) if cache_path.exists() else None
    if cache is not None:assert cache['manifest_sha256']==facts['manifest_sha256']
    assert len(records)==len({r['pair_id'] for r in records})==5197
    grouped=defaultdict(list)
    for index,row in enumerate(records):
        outputs=[row[f'pass_{p}'] for p in range(1,6)]
        row.update(temporal(outputs,row['target_text']))
        row.update(punctuation([row['pass_0']]+outputs))
        row['pass_scores']={};row['pass_diagnostics']={};row['transition_edits']={}
        for p in range(1,6):
            row[f'pass{p}_exact']=row[f'pass_{p}']==row['target_text']
            saved=cache['rows'].get(row['pair_id'],{}).get(str(p)) if cache is not None else None
            if saved is not None:
                from summarize_five_pass_checkpoint import output_hash
                assert saved['output_sha256']==output_hash(row[f'pass_{p}'])
                row['pass_scores'][str(p)]=saved['counts']
            else:
                row['pass_scores'][str(p)]=None if row[f'pass_{p}'] is None else final_output_edit_counts(
                    row['source_text'],row['target_text'],row[f'pass_{p}'])
            if row['_stratum']=='$APPEND_t1':
                row['pass_diagnostics'][str(p)]=diagnostics({**row,'output':row[f'pass_{p}']})
        for p in range(2,6):
            before=row[f'pass_{p-1}'];after=row[f'pass_{p}']
            row[f'transition_{p-1}_{p}']=transition(before,after,row['target_text'])
            changed=before is not None and after is not None and before!=after
            row[f'changed_{p-1}_{p}']=changed
            row[f'changed_but_not_exact_{p-1}_{p}']=changed and before!=row['target_text'] and after!=row['target_text']
            if before is None or after is None:
                row['transition_edits'][str(p)]=None;continue
            one=final_output_edit_counts(before,row['target_text'],after)
            gold_visible=before==row['target_text'] or one['gold_edit_count']>0
            prediction_visible=before==after or one['predicted_edit_count']>0
            one['locus_scored']=gold_visible and prediction_visible and unique_alignment(before,row['target_text']) and unique_alignment(before,after)
            one['collateral_operations']=None
            if one['locus_scored']:
                gold=_final_output_edit_sets(before,row['target_text']);predicted=_final_output_edit_sets(before,after)
                def locus(edit):return (edit[0],'boundary',edit[4]) if edit[1]=='insert' else (edit[0],'token',0)
                loci={locus(e) for e in gold}
                one['collateral_operations']=sum(n for e,n in (predicted-gold).items() if locus(e) not in loci)
            row['transition_edits'][str(p)]=one
        grouped[row['_stratum']].append(row)
        if index%1000==0:print('OFFLINE FIVE-PASS SCORING',index,'/5197',flush=True)
    pass_metrics=[];identity=[r for r in records if not r['is_errorful']]
    for p in range(1,6):
        valid=[r for r in records if r[f'pass_{p}'] is not None]
        metrics=correction_metrics([r['target_text'] for r in valid],[r[f'pass_{p}'] for r in valid],
                                   is_identity=[not r['is_errorful'] for r in valid])
        preserved=sum(r[f'pass{p}_exact'] for r in identity)
        cumulative=sum(r['pass_scores'][str(p)]['predicted_edit_count'] for r in identity if r['pass_scores'][str(p)] is not None)
        step=sum(sum(label!='$KEEP' for label in r[f'pass_{p}_labels']) for r in identity)
        damaged=sum(r[f'pass_{p-1}']==r['target_text'] and not r[f'pass{p}_exact'] for r in identity)
        recovered=sum(r[f'pass_{p-1}']!=r['target_text'] and r[f'pass{p}_exact'] for r in identity)
        stratified=aggregate(records,p,False);weighted=aggregate(records,p,True)
        item={'pass':p,'N':5197,'score_basis':'original_source_relative_output_edit_sets',
            'stratified':stratified,'weighted':weighted,
            'exact_count':sum(r[f'pass{p}_exact'] for r in records),
            'exact_rate':sum(r[f'pass{p}_exact'] for r in records)/5197,
            'weighted_exact_rate':sum(r[f'pass{p}_exact']*r['population_weight'] for r in records)/150000,
            'identity_preserved':preserved,'identity_preservation_rate':preserved/1500,
            'identity_false_edit_rate':1-preserved/1500,'newly_damaged_identity':damaged,
            'recovered_identity':recovered,'identity_cumulative_unwanted_edits':cumulative,
            'identity_average_cumulative_unwanted_edits':cumulative/1500,
            'identity_pass_nonkeep_labels':step,'identity_average_pass_label_edits':step/1500,
            'output_error_N':5197-len(valid),'authoritative_text_valid_output_metrics':metrics,
            'errorful_stratified':aggregate([r for r in records if r['is_errorful']],p,False),
            'errorful_weighted':aggregate([r for r in records if r['is_errorful']],p,True)}
        pass_metrics.append(item)
    previous=load_json(OUT/'GEC_SINGLE_PASS_STRATIFIED_METRICS.json')
    if facts['existing_pass1_reused']:
        for current,prior in [(pass_metrics[0]['weighted'],previous['output_edit_population_weighted']),
                              (pass_metrics[0]['stratified'],previous['output_edit_stratified'])]:
            for key in ('tp','fp','fn'):assert abs(current[key]-prior[key])<1e-8
            for key in ('precision','recall','f0_5'):assert abs(current[key]-prior[key])<1e-12
        assert pass_metrics[0]['exact_count']==previous['sentence_exact_match_count']
    transitions=[]
    for p in range(2,6):
        counter=Counter(r[f'transition_{p-1}_{p}'] for r in records)
        assert sum(counter.values())==5197
        changed=sum(r[f'changed_{p-1}_{p}'] for r in records)
        valid_N=5197-counter['OUTPUT_ERROR']
        edits=[r['transition_edits'][str(p)] for r in records if r['transition_edits'][str(p)] is not None]
        introduced=sum(e['predicted_edit_count'] for e in edits)
        useful=sum(e['tp'] for e in edits)
        unique=[e for e in edits if e['locus_scored']]
        collateral=sum(e['collateral_operations'] for e in unique)
        item={'transition':f'P{p-1}->P{p}','added_pass':p,'N':5197,**counter,
            'changed_but_not_exact':sum(r[f'changed_but_not_exact_{p-1}_{p}'] for r in records),
            'valid_transition_N':valid_N,'OUTPUT_ERROR':counter['OUTPUT_ERROR'],
            'sentences_changed':changed,'sentences_unchanged':valid_N-changed,
            'newly_corrected':counter['IMPROVED'],'newly_broken':counter['REGRESSED'],
            'net_exact_gain':counter['IMPROVED']-counter['REGRESSED'],
            'recovered_from_output_error_exact':sum(r[f'pass_{p-1}'] is None and r[f'pass{p}_exact'] for r in records),
            'previously_exact_now_output_error':sum(r[f'pass{p-1}_exact'] and r[f'pass_{p}'] is None for r in records),
            'total_edits_introduced':introduced,'average_edits_per_sentence':introduced/5197,
            'useful_reference_edits':useful,'nonreference_edits':introduced-useful,
            'collateral_operations_unique_alignment':collateral,'collateral_scored_N':len(unique),
            'edit_scored_N':len(edits)}
        for name in ('IMPROVED','REGRESSED','STAYED_CORRECT','STAYED_INCORRECT','changed_but_not_exact','OUTPUT_ERROR'):
            item.setdefault(name,0);item[name+'_rate']=item[name]/5197
        before,after=pass_metrics[p-2],pass_metrics[p-1]
        for key in ('precision','recall','f0_5'):item['delta_'+key]=after['weighted'][key]-before['weighted'][key]
        item['delta_exact_rate']=after['exact_rate']-before['exact_rate']
        item['delta_identity_preservation']=after['identity_preservation_rate']-before['identity_preservation_rate']
        assert item['net_exact_gain']+item['recovered_from_output_error_exact']-item['previously_exact_now_output_error']==after['exact_count']-before['exact_count']
        transitions.append(item)
    tags=[]
    for tag,rows in grouped.items():
        if tag=='__IDENTITY__':continue
        exact=[sum(r[f'pass{p}_exact'] for r in rows) for p in range(1,6)]
        best=exact.index(max(exact))+1
        summary={'generation_tag':tag,'N':len(rows),'small_N_warning':len(rows)<=6,
                 'best_pass':best,'best_exact_rate':max(exact)/len(rows),
                 'pass5_minus_pass1':(exact[4]-exact[0])/len(rows),'pass5_minus_pass1_count':exact[4]-exact[0],
                 'improved_after_pass1_count':sum(not r['pass1_exact'] and any(r[f'pass{p}_exact'] for p in range(2,6)) for r in rows),
                 'regressed_after_pass1_count':sum(r['pass1_exact'] and any(not r[f'pass{p}_exact'] for p in range(2,6)) for r in rows),
                 'later_regression_count':sum(r['later_regression'] for r in rows)}
        for p in range(1,6):summary[f'pass{p}_exact']=exact[p-1];summary[f'pass{p}_exact_rate']=exact[p-1]/len(rows)
        for p in (1,2,3,4,5,'NEVER'):summary[f'first_correct_{p}']=sum(r['first_correct_pass']==p for r in rows)
        tags.append(summary)
    assert len(tags)==39
    errorful=[r for r in records if r['is_errorful']]
    distribution=dict(Counter(str(r['first_correct_pass']) for r in errorful))
    convergence=dict(Counter(str(r['convergence_pass']) for r in records))
    def stability(rows):
        return {'N':len(rows),'ever_correct':sum(r['ever_correct'] for r in rows),
                'stable_corrections':sum(r['stable_correction'] for r in rows),
                'later_regressions':sum(r['later_regression'] for r in rows),
                'recovered_after_regression':sum(r['recovered_after_regression'] for r in rows)}
    amplified=[r for r in records if r['punctuation_amplification']]
    summary={'pass_metrics':pass_metrics,'transitions':transitions,'tag_metrics':tags,
        'first_correct_errorful':distribution,'errorful_N':len(errorful),'convergence':convergence,
        'stability_all':stability(records),'stability_errorful':stability(errorful),
        'punctuation_amplification_rows':len(amplified),
        'monotonic_punctuation_growth_rows':sum(r['monotonic_punctuation_growth'] for r in records),
        'monotonic_amplification_rows':sum(r['monotonic_punctuation_growth'] for r in amplified),
        'amplification_first_pass':dict(Counter(str(r['first_amplification_pass']) for r in amplified)),
        'maximum_punctuation_gain':max((r['maximum_punctuation_gain'] for r in records),default=0),
        'maximum_terminal_run':max((r['maximum_terminal_run'] for r in records),default=0),
        'amplification_by_tag':dict(Counter(r['_stratum'] for r in amplified)),
        'legacy_p1_label_weighted_f0_5':previous['population_weighted']['f0_5']}
    eligible=[p for p in pass_metrics if p['output_error_N']==0]
    summary['best_weighted_f0_5_pass']=max(eligible,key=lambda p:(p['weighted']['f0_5'],-p['pass']))['pass']
    summary['best_exact_match_pass']=max(pass_metrics,key=lambda p:(p['exact_rate'],-p['pass']))['pass']
    summary['best_identity_preservation_pass']=max(pass_metrics,key=lambda p:(p['identity_preservation_rate'],-p['pass']))['pass']
    write_json(OUT/'GEC_FIVE_PASS_SCORED_ROWS.json',records)
    write_json(OUT/'GEC_FIVE_PASS_METRICS.json',summary)
    columns=['pair_id','generation_tag','error_family','source','target','pass_0']+[f'pass_{p}' for p in range(1,6)]+[
        f'pass{p}_exact' for p in range(1,6)]+['first_correct_pass','later_regression','stable_correction',
        'recovered_after_regression','convergence_pass','punctuation_amplification','first_amplification_pass',
        'monotonic_punctuation_growth','population_weight']
    columns += [f'punctuation_count_P{p}' for p in range(6)]+[f'pass_{p}_error' for p in range(1,6)]
    with (OUT/'GEC_FIVE_PASS_PREDICTIONS.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for row in records:
            values={k:row.get(k) for k in columns}
            values.update(generation_tag=row['_stratum'],error_family=','.join(row['error_families']),
                          source=row['source_text'],target=row['target_text'])
            values.update({f'punctuation_count_P{p}':row['punctuation_counts'][p] for p in range(6)})
            writer.writerow(values)
    with (OUT/'GEC_FIVE_PASS_TAG_METRICS.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(tags[0]));writer.writeheader();writer.writerows(tags)
    flat=[]
    for p in pass_metrics:
        item={k:v for k,v in p.items() if not isinstance(v,dict)}
        for kind in ('stratified','weighted'):
            item.update({kind+'_'+k:v for k,v in p[kind].items()})
        flat.append(item)
    with (OUT/'GEC_FIVE_PASS_ITERATION_METRICS.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    with (OUT/'GEC_FIVE_PASS_TRANSITIONS.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(transitions[0]));writer.writeheader();writer.writerows(transitions)
    facts['scoring_seconds']=time.perf_counter()-started
    facts['scoring_finished_utc']=datetime.now(timezone.utc).isoformat()
    facts['actual_wall_seconds']=(datetime.fromisoformat(facts['scoring_finished_utc'])-datetime.fromisoformat(facts['started_utc'])).total_seconds()
    facts['protected_final']=protected();assert facts['protected_final']==facts['protected_before']
    assert facts['single_pass_artifacts_before']==file_bindings()
    facts['output_hashes']={name:census.sha256_file(OUT/name) for name in [
        'GEC_FIVE_PASS_PREDICTIONS.csv','GEC_FIVE_PASS_TAG_METRICS.csv',
        'GEC_FIVE_PASS_ITERATION_METRICS.csv','GEC_FIVE_PASS_TRANSITIONS.csv',
        'GEC_FIVE_PASS_METRICS.json','GEC_FIVE_PASS_SCORED_ROWS.json']}
    facts['status']='SCORED';write_json(FACTS,facts)
    print(json.dumps({'passes':pass_metrics,'transitions':transitions,'first_correct':distribution,
                     'stability':summary['stability_all'],'convergence':convergence,
                     'punctuation_amplification_rows':len(amplified)},indent=2),flush=True)

if __name__=='__main__':main()
