"""Produce Experiment Paper Tables 1–10 from local post-Colab artifacts.

Without scored inputs this writes explicit pending templates. It does not fill
inference-dependent values from earlier runs or tuning summaries.
"""
from __future__ import annotations
import argparse,csv,json,statistics
from pathlib import Path
from typing import Any
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
EVAL=HERE.parent
SCORE=EVAL/'post_colab_scores'
TABLE_DIR=SCORE/'experiment_tables'
TABLE_SCHEMAS={
 'table_01_normalization_module.csv':['table','source_stratum','noise_type','support','tp','fp','fn','precision','recall','f0_5','e_before','e_after','err','sentence_exact_count','sentence_exact_rate','status'],
 'table_02_gec_after_normalization.csv':['table','source_stratum','noise_type','support','tp','fp','fn','precision','recall','f0_5','e_before','e_after','err','sentence_exact_count','sentence_exact_rate','status'],
 'table_03_overall_filly_summary.csv':['table','condition_or_module','support','tp','fp','fn','precision','recall','f0_5','err','sentence_exact_count','sentence_exact_rate','status'],
 'table_04_edit_counts_by_condition.csv':['table','condition','support','tp','fp','fn','e_before','e_after','status'],
 'table_05_gec_by_input_condition.csv':['table','condition','support','precision','recall','f0_5','err','sentence_exact_count','sentence_exact_rate','status'],
 'table_06_per_informal_input_type.csv':['table','condition','noise_type','source_stratum','support','precision','recall','f0_5','err','sentence_exact_count','sentence_exact_rate','status'],
 'table_07_paired_sample_t_test.csv':['table','metric','n_complete_pairs','mean_paired_difference_norm_minus_raw','statistic','degrees_of_freedom','p_value','alpha','decision','status'],
 'table_08_hypothesis_interpretation.csv':['table','metric','null_hypothesis','alpha','p_value','decision','interpretation','status'],
 'table_09_descriptive_by_informal_type.csv':['table','condition','noise_type','metric','n_defined','mean','sd_sample','status'],
 'table_10_one_way_anova.csv':['table','condition','metric','slang_n','abbreviation_n','spelling_variation_n','statistic','degrees_of_freedom_between','p_value','alpha','decision','status'],
}

def write(path:Path,columns:list[str],rows:list[dict[str,Any]])->None:
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(rows)

def json_rows(path:Path)->list[dict[str,Any]]:
    return list(csv.DictReader(path.open(encoding='utf-8-sig',newline='')))

def as_float(value:Any)->float|None:
    try:return float(value) if value not in (None,'') else None
    except (TypeError,ValueError):return None

def pending_tables(out:Path)->None:
    out.mkdir(parents=True,exist_ok=True)
    for filename,columns in TABLE_SCHEMAS.items():
        write(out/filename,columns,[{'table':filename.replace('.csv','').replace('_',' ').title(),'status':'PENDING_COLAB_INFERENCE'}])

def build(out:Path)->None:
    aggregate_path=SCORE/'aggregate_metrics.csv'
    if not aggregate_path.is_file():
        pending_tables(out);return
    aggregates=json_rows(aggregate_path)
    stats_path=SCORE/'statistical_analysis.json'
    statdoc=json.loads(stats_path.read_text(encoding='utf-8')) if stats_path.is_file() else None
    def selected(scope:str,condition:str|None=None):
        return [r for r in aggregates if r.get('metric_scope')==scope and (condition is None or r.get('condition')==condition)]
    def pick(source:dict[str,Any], **keys):
        return {**keys,**{k:source.get(k) for k in ('support','tp','fp','fn','precision','recall','f0_5','e_before','e_after','err','sentence_exact_count','sentence_exact_rate')},'status':'COMPUTED'}
    # Table 1: normalization-only totals, noise strata, and source strata.
    t1=[]
    for row in selected('NORMALIZATION_ONLY'):
        t1.append(pick(row,table='Table 1',source_stratum=row.get('source_dataset_label','POOLED'),noise_type=row.get('primary_noise_type')))
    # Table 2: normalized-branch GEC-stage-local scores.
    t2=[pick(r,table='Table 2',source_stratum=r.get('source_dataset_label','POOLED'),noise_type=r.get('primary_noise_type')) for r in selected('GEC_STAGE_LOCAL','NORM')]
    # Table 3 combines module-local and primary common-source end-to-end rows.
    t3=[]
    for scope,label,cond in [('NORMALIZATION_ONLY','NORMALIZATION_ONLY',None),('GEC_STAGE_LOCAL','GEC_STAGE_LOCAL_NORM','NORM'),('COMMON_SOURCE_END_TO_END','END_TO_END_NORM','NORM'),('COMMON_SOURCE_END_TO_END','END_TO_END_RAW','RAW')]:
        candidates=selected(scope,cond)
        total=next((r for r in candidates if r.get('stratum')=='POOLED_COMBINED'),None)
        if total is None: total=next((r for r in candidates if r.get('source_dataset_label') in (None,'') and r.get('primary_noise_type') in (None,'')),None)
        if total: t3.append(pick(total,table='Table 3',condition_or_module=label))
    t4=[];t5=[]
    for cond in ('NORM','RAW'):
        total=next((r for r in selected('COMMON_SOURCE_END_TO_END',cond) if r.get('stratum')=='POOLED_COMBINED'),None)
        if total:
            t4.append({'table':'Table 4','condition':cond,**{k:total.get(k) for k in ('support','tp','fp','fn','e_before','e_after')},'status':'COMPUTED'})
            t5.append({'table':'Table 5','condition':cond,**{k:total.get(k) for k in ('support','precision','recall','f0_5','err','sentence_exact_count','sentence_exact_rate')},'status':'COMPUTED'})
    t6=[]
    for row in selected('COMMON_SOURCE_END_TO_END'):
        if row.get('primary_noise_type'):
            t6.append({'table':'Table 6','condition':row.get('condition'),'noise_type':row.get('primary_noise_type'),
                       'source_stratum':row.get('source_dataset_label'),**{k:row.get(k) for k in ('support','precision','recall','f0_5','err','sentence_exact_count','sentence_exact_rate')},'status':'COMPUTED'})
    t7=[];t8=[];t10=[]
    if statdoc:
        for row in statdoc.get('paired_sample_t_tests',[]):
            t7.append({'table':'Table 7',**{k:row.get(k) for k in ('metric','n_complete_pairs','mean_paired_difference_norm_minus_raw','statistic','degrees_of_freedom','p_value','alpha','decision')},'status':'COMPUTED'})
            t8.append({'table':'Table 8','metric':row.get('metric'),'null_hypothesis':f"Mean paired {row.get('metric')} difference between NORM and RAW equals zero.",
                       'alpha':row.get('alpha'),'p_value':row.get('p_value'),'decision':row.get('decision'),
                       'interpretation':('Evidence of a paired mean difference at alpha.' if row.get('decision')=='REJECT_EQUAL_MEANS' else 'Insufficient evidence to reject equal paired means at alpha.' if row.get('decision')=='FAIL_TO_REJECT_EQUAL_MEANS' else 'Not testable from available complete pairs.'),'status':'COMPUTED'})
        for row in statdoc.get('one_way_anova_by_noise_type',[]):
            ns=row.get('group_n',{})
            t10.append({'table':'Table 10','condition':row.get('condition'),'metric':row.get('metric'),
                        'slang_n':ns.get('SLANG'),'abbreviation_n':ns.get('ABBREVIATION'),'spelling_variation_n':ns.get('SPELLING_VARIATION'),
                        'statistic':row.get('statistic'),'degrees_of_freedom_between':row.get('degrees_of_freedom_between'),
                        'p_value':row.get('p_value'),'alpha':row.get('alpha'),'decision':row.get('decision'),'status':'COMPUTED'})
    t9=[]
    paired_path=SCORE/'paired_row_metrics.parquet'
    if paired_path.is_file():
        rows=pq.read_table(paired_path).to_pylist()
        for cond,prefix in [('NORM','norm_'),('RAW','raw_')]:
            for noise in ('SLANG','ABBREVIATION','SPELLING_VARIATION'):
                group=[r for r in rows if r.get('primary_noise_type')==noise]
                for metric in ('precision','recall','f0_5','err'):
                    values=[v for r in group if (v:=as_float(r.get(prefix+metric))) is not None]
                    t9.append({'table':'Table 9','condition':cond,'noise_type':noise,'metric':metric,'n_defined':len(values),
                               'mean':statistics.mean(values) if values else None,
                               'sd_sample':statistics.stdev(values) if len(values)>1 else None,'status':'COMPUTED'})
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('table_01_normalization_module.csv',t1),('table_02_gec_after_normalization.csv',t2),('table_03_overall_filly_summary.csv',t3),
                      ('table_04_edit_counts_by_condition.csv',t4),('table_05_gec_by_input_condition.csv',t5),('table_06_per_informal_input_type.csv',t6),
                      ('table_07_paired_sample_t_test.csv',t7),('table_08_hypothesis_interpretation.csv',t8),('table_09_descriptive_by_informal_type.csv',t9),('table_10_one_way_anova.csv',t10)]:
        write(out/name,TABLE_SCHEMAS[name],rows or [{'table':name.replace('.csv','').replace('_',' ').title(),'status':'PENDING_REQUIRED_INPUTS'}])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,default=TABLE_DIR);a=parser.parse_args();build(a.output_dir)
if __name__=='__main__':main()
