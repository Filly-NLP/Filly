"""Paired t-tests and noise-type ANOVA for post-Colab row-level scores.

No inferential statistic is computed until a scored paired-row parquet exists.
Undefined per-row metric values remain null and are omitted pairwise, with the
complete-pair sample size reported for each test.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from typing import Any
import pyarrow.parquet as pq
from scipy import stats

HERE=Path(__file__).resolve().parent
SCORE_DIR=HERE.parent/'post_colab_scores'
INPUT=SCORE_DIR/'paired_row_metrics.parquet'
OUTPUT=SCORE_DIR/'statistical_analysis.json'
ALPHA=0.05

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def clean_number(x: Any) -> float | None:
    try:
        value=float(x)
        return value if value == value and abs(value) != float('inf') else None
    except (TypeError,ValueError): return None

def paired_test(rows: list[dict[str,Any]], metric: str) -> dict[str,Any]:
    a=[];b=[]
    for row in rows:
        x=clean_number(row.get(f'norm_{metric}')); y=clean_number(row.get(f'raw_{metric}'))
        if x is not None and y is not None: a.append(x);b.append(y)
    if len(a)<2:
        return {'metric':metric,'n_complete_pairs':len(a),'statistic':None,'degrees_of_freedom':max(len(a)-1,0),'p_value':None,'decision':'NOT_TESTABLE_INSUFFICIENT_COMPLETE_PAIRS'}
    result=stats.ttest_rel(a,b,nan_policy='raise')
    p=float(result.pvalue)
    return {'metric':metric,'n_complete_pairs':len(a),'normalized_mean':float(sum(a)/len(a)),'raw_mean':float(sum(b)/len(b)),
            'mean_paired_difference_norm_minus_raw':float(sum(x-y for x,y in zip(a,b))/len(a)),
            'statistic':float(result.statistic),'degrees_of_freedom':len(a)-1,'p_value':p,
            'alpha':ALPHA,'decision':'REJECT_EQUAL_MEANS' if p<ALPHA else 'FAIL_TO_REJECT_EQUAL_MEANS',
            'undefined_pairs_omitted':len(rows)-len(a)}

def anova(rows: list[dict[str,Any]], condition: str, metric: str) -> dict[str,Any]:
    groups={noise:[] for noise in ('SLANG','ABBREVIATION','SPELLING_VARIATION')}
    for row in rows:
        if row.get('primary_noise_type') not in groups: continue
        field='norm_' if condition=='NORM' else 'raw_'
        value=clean_number(row.get(field+metric))
        if value is not None: groups[row['primary_noise_type']].append(value)
    valid=[values for values in groups.values() if len(values)>=2]
    result_base={'condition':condition,'metric':metric,'group_n':{k:len(v) for k,v in groups.items()},
                 'undefined_rows_omitted':sum(len(v) for v in groups.values())}
    result_base['undefined_rows_omitted']=len(rows)-sum(len(v) for v in groups.values())
    if len(valid)<2:
        return {**result_base,'statistic':None,'p_value':None,'decision':'NOT_TESTABLE_INSUFFICIENT_GROUPS'}
    result=stats.f_oneway(*valid)
    p=float(result.pvalue)
    return {**result_base,'statistic':float(result.statistic),'p_value':p,'degrees_of_freedom_between':len(valid)-1,
            'alpha':ALPHA,'decision':'REJECT_EQUAL_GROUP_MEANS' if p<ALPHA else 'FAIL_TO_REJECT_EQUAL_GROUP_MEANS'}

def run(path: Path, output: Path) -> dict[str,Any]:
    if not path.is_file(): raise FileNotFoundError(f'wait for post-Colab scoring: {path}')
    rows=pq.read_table(path).to_pylist()
    paired=[paired_test(rows,m) for m in ('precision','recall','f0_5','err')]
    anovas=[anova(rows,c,m) for c in ('NORM','RAW') for m in ('precision','recall','f0_5')]
    result={'status':'STATISTICS_COMPUTED','input_path':str(path),'input_sha256':digest(path),'row_count':len(rows),
            'alpha':ALPHA,'paired_sample_t_tests':paired,'one_way_anova_by_noise_type':anovas,
            'limitations':['t-tests use complete paired sample rows only; undefined metrics remain null.',
                           'ANOVA uses defined per-row metrics and reports each noise group support.',
                           'These results are descriptive of this dataset and do not establish sampling independence.']}
    if output.exists(): raise FileExistsError(f'refusing to overwrite {output}')
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,default=INPUT);parser.add_argument('--output',type=Path,default=OUTPUT);a=parser.parse_args()
    print(json.dumps(run(a.input,a.output),indent=2))
if __name__=='__main__':main()
