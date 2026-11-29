"""Score preliminary synthetic-only FILLY challenge outputs and paired summaries."""
from __future__ import annotations
import argparse, csv, json, math, random, statistics, sys
from collections import Counter, defaultdict
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
GEC_SRC=ROOT.parent/'Grammar-Error-Correction'/'src'
sys.path.insert(0,str(GEC_SRC))
from filly_gec.evaluation.edit_metrics import final_output_edit_counts, _final_output_edit_sets, _prf
OUT_DEFAULT=ROOT/'reports/mock_defense_colab_eval_20261119'
CAT_LABEL={'SLANG':'Slang','ABBREVIATION':'Abbreviation','SPELLING_VARIATION':'Spelling Variation'}
SEED=20261119


def _score(source, target, output):
    raw=final_output_edit_counts(source,target,output)
    before=raw['gold_edit_count']
    after=sum(_final_output_edit_sets(output,target).values())
    prf=_prf(raw['tp'],raw['fp'],raw['fn'],beta=0.5)
    # Preserve project scorer semantics when defined; explicitly mark zero-denominator P/R/F as NA.
    precision=raw['tp']/(raw['tp']+raw['fp']) if raw['tp']+raw['fp'] else None
    recall=raw['tp']/(raw['tp']+raw['fn']) if raw['tp']+raw['fn'] else None
    f05=float(prf['f0_5']) if precision is not None and recall is not None else None
    err=(before-after)/before*100.0 if before else None
    return {'tp':raw['tp'],'fp':raw['fp'],'fn':raw['fn'],'errors_before':before,'errors_after':after,
            'precision':precision,'recall':recall,'f05':f05,'err':err,
            'gold_edit_count':raw['gold_edit_count'],'predicted_edit_count':raw['predicted_edit_count']}


def _sum_scores(rows):
    tp=sum(r['tp'] for r in rows); fp=sum(r['fp'] for r in rows); fn=sum(r['fn'] for r in rows)
    before=sum(r['errors_before'] for r in rows); after=sum(r['errors_after'] for r in rows)
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    f05=float(_prf(tp,fp,fn,beta=.5)['f0_5']) if precision is not None and recall is not None else None
    return {'n':len(rows),'tp':tp,'fp':fp,'fn':fn,'errors_before':before,'errors_after':after,
            'precision':precision,'recall':recall,'f05':f05,'err':(before-after)/before*100 if before else None}


def _pct(x): return None if x is None else 100.0*x

def _write(path, rows, fields=None):
    rows=[{'evaluation_scope':'PRELIMINARY SYNTHETIC-ONLY',**r} for r in rows]
    if not rows: rows=[{'evaluation_scope':'PRELIMINARY SYNTHETIC-ONLY','record_status':'NO_ROWS'}]
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or (list(rows[0]) if rows else [])
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def _json_list(value):
    if not value: return []
    v=json.loads(value) if isinstance(value,str) else value
    return v if isinstance(v,list) else []

def _aggregate(records, group, labels):
    output=[]
    for key,label in labels:
        group_rows=[r for r in records if group(r)==key]
        s=_sum_scores(group_rows)
        output.append({'Group':label,'No. of Samples':s['n'],'TP':s['tp'],'FP':s['fp'],'FN':s['fn'],
            'Errors Before':s['errors_before'],'Errors After':s['errors_after'],
            'Precision (%)':_pct(s['precision']),'Recall (%)':_pct(s['recall']),'F0.5 (%)':_pct(s['f05']),'ERR (%)':s['err']})
    return output

# regularized incomplete beta, for t and F distribution tails without an extra dependency.
def _betacf(a,b,x):
    qab=a+b; qap=a+1.; qam=a-1.; c=1.; d=1.-qab*x/qap
    if abs(d)<1e-300:d=1e-300
    d=1./d; h=d
    for m in range(1,10001):
        m2=2*m; aa=m*(b-m)*x/((qam+m2)*(a+m2)); d=1.+aa*d
        if abs(d)<1e-300:d=1e-300
        c=1.+aa/c
        if abs(c)<1e-300:c=1e-300
        d=1./d; h*=d*c
        aa=-(a+m)*(qab+m)*x/((a+m2)*(qap+m2)); d=1.+aa*d
        if abs(d)<1e-300:d=1e-300
        c=1.+aa/c
        if abs(c)<1e-300:c=1e-300
        d=1./d; delta=d*c; h*=delta
        if abs(delta-1.)<3e-14:break
    return h

def _ibeta(a,b,x):
    if x<=0:return 0.
    if x>=1:return 1.
    bt=math.exp(math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)+a*math.log(x)+b*math.log1p(-x))
    if x<(a+1)/(a+b+2): return bt*_betacf(a,b,x)/a
    return 1.-bt*_betacf(b,a,1.-x)/b

def _t_two_sided_p(t,df):
    if df<=0:return None
    if not math.isfinite(t):return 0. if t else 1.
    return _ibeta(df/2.,.5,df/(df+t*t))

def _f_upper_p(f,df1,df2):
    if df1<=0 or df2<=0:return None
    if f<=0:return 1.
    return _ibeta(df2/2.,df1/2.,df2/(df2+df1*f))

def _paired_ttest(a,b):
    d=[x-y for x,y in zip(a,b)]; n=len(d)
    mean=statistics.mean(d); sd=statistics.stdev(d) if n>1 else 0.
    if sd==0: t=0. if mean==0 else math.copysign(math.inf,mean)
    else:t=mean/(sd/math.sqrt(n))
    return {'n':n,'mean_difference':mean,'sd_difference':sd,'t_statistic':t,'df':n-1,'p_value':_t_two_sided_p(t,n-1)}

def _anova(groups):
    usable=[list(g) for g in groups if g]
    if len(usable)<2:return {'F':None,'df_between':len(usable)-1,'df_within':sum(map(len,usable))-len(usable),'p_value':None}
    n=sum(map(len,usable)); k=len(usable); grand=sum(map(sum,usable))/n
    ssb=sum(len(g)*(statistics.mean(g)-grand)**2 for g in usable)
    ssw=sum(sum((x-statistics.mean(g))**2 for x in g) for g in usable)
    dfb=k-1; dfw=n-k
    if dfw<=0 or ssw==0: f=0. if ssb==0 else math.inf
    else:f=(ssb/dfb)/(ssw/dfw)
    return {'F':f,'df_between':dfb,'df_within':dfw,'p_value':_f_upper_p(f,dfb,dfw)}

def _metric_from_counts(rows, indices, key):
    tp=sum(rows[i][key]['tp'] for i in indices); fp=sum(rows[i][key]['fp'] for i in indices); fn=sum(rows[i][key]['fn'] for i in indices)
    if tp+fp==0 or tp+fn==0:return None
    return float(_prf(tp,fp,fn,beta=.5)['f0_5'])

def _paired_bootstrap_permutation(rows, reps=2000):
    rng=np.random.default_rng(SEED); n=len(rows)
    observed=_sum_scores([r['normalized_gec_score'] for r in rows])['f05']-_sum_scores([r['non_normalized_gec_score'] for r in rows])['f05']
    keys=('tp','fp','fn')
    norm=np.array([[r['normalized_gec_score'][k] for k in keys] for r in rows],dtype=np.float64)
    direct=np.array([[r['non_normalized_gec_score'][k] for k in keys] for r in rows],dtype=np.float64)
    boot=[]
    for _ in range(reps):
        idx=rng.integers(0,n,size=n)
        a=norm[idx].sum(axis=0); b=direct[idx].sum(axis=0)
        pa=a[0]/(a[0]+a[1]) if a[0]+a[1] else None; ra=a[0]/(a[0]+a[2]) if a[0]+a[2] else None
        pb=b[0]/(b[0]+b[1]) if b[0]+b[1] else None; rb=b[0]/(b[0]+b[2]) if b[0]+b[2] else None
        if pa is not None and ra is not None and pb is not None and rb is not None:
            fa=1.25*pa*ra/(.25*pa+ra) if .25*pa+ra else None
            fb=1.25*pb*rb/(.25*pb+rb) if .25*pb+rb else None
            if fa is not None and fb is not None:boot.append(fa-fb)
    boot.sort()
    lo=boot[int(.025*(len(boot)-1))] if boot else None; hi=boot[int(.975*(len(boot)-1))] if boot else None
    # Paired condition swaps preserve each row-pair and permute only condition labels.
    signs=rng.choice(np.array([-1.,1.]),size=(reps,n))
    delta=norm-direct; total=(norm+direct).sum(axis=0)
    diff_counts=signs @ delta
    a=(total[None,:]+diff_counts)/2; b=(total[None,:]-diff_counts)/2
    def f05(mat):
        tp,fp,fn=mat[:,0],mat[:,1],mat[:,2]
        den=1.25*tp+.25*fn+fp
        return np.divide(1.25*tp,den,out=np.zeros_like(tp),where=den!=0)
    perm_diff=f05(a)-f05(b)
    exceed=int(np.sum(np.abs(perm_diff)>=abs(observed)))
    return {'observed_difference_fraction':observed,'bootstrap_ci_low_fraction':lo,'bootstrap_ci_high_fraction':hi,
            'bootstrap_valid_replicates':len(boot),'replicates':reps,'paired_permutation_p_value':(exceed+1)/(reps+1),'seed':SEED}


def analyze(inference_path:Path,dataset_path:Path,out:Path,expected_rows=8199,permutation_reps=2000):
    challenge=pq.read_table(dataset_path).to_pylist(); inferred=pq.read_table(inference_path).to_pylist()
    if len(challenge)!=expected_rows or len(inferred)!=expected_rows:raise ValueError(f'Expected {expected_rows} frozen and inference rows')
    ids=[r['sample_id'] for r in challenge]; infer={r['sample_id']:r for r in inferred}
    if len(set(ids))!=expected_rows or set(ids)!=set(infer):raise ValueError('Inference sample_id set differs from frozen challenge')
    source={r['sample_id']:r for r in challenge}; scored=[]
    for sid in ids:
        d=source[sid]; p=infer[sid]
        for col in ('primary_noise_type','seen_status','grammar_target','non_normalized_input'):
            if p.get(col)!=d.get(col):raise ValueError(f'Inference mismatch in {col} for {sid}')
        raw=d['non_normalized_input']; norm_ref=d['normalized_reference']; target=d['grammar_target']
        norm_out=p.get('normalizer_output'); n_gec=p.get('normalized_gec_output'); d_gec=p.get('non_normalized_gec_output')
        if not all(isinstance(x,str) for x in (norm_out,n_gec,d_gec)):raise ValueError(f'Missing usable model output for {sid}; retain row but inference must complete before metrics')
        norm_score=_score(raw,norm_ref,norm_out)
        norm_gec_score=_score(norm_out,target,n_gec)
        direct_score=_score(raw,target,d_gec)
        e2e_score=_score(raw,target,n_gec)
        # store project scorer contributions for audit/reconstruction
        extra={}
        for prefix,score in [('normalization',norm_score),('normalized_gec',norm_gec_score),('non_normalized_gec',direct_score),('end_to_end',e2e_score)]:
            for k in ('tp','fp','fn','errors_before','errors_after'):extra[f'{prefix}_{k}']=score[k]
        scored.append({**p,'evaluation_scope':'PRELIMINARY SYNTHETIC-ONLY',**extra,'normalization_score':norm_score,'normalized_gec_score':norm_gec_score,
                       'non_normalized_gec_score':direct_score,'end_to_end_score':e2e_score,
                       'normalized_residual_errors':norm_gec_score['errors_after'],
                       'direct_residual_errors':direct_score['errors_after'],
                       'normalized_exact_match':n_gec==target,'direct_exact_match':d_gec==target})
    out.mkdir(parents=True,exist_ok=True)
    pq.write_table(pa.Table.from_pylist(scored),out/'preliminary_inference_outputs.parquet')
    cats=[('SLANG','Slang'),('ABBREVIATION','Abbreviation'),('SPELLING_VARIATION','Spelling Variation'),('OVERALL','Overall')]
    normrows=[]
    for c,label in cats[:3]:
        vals=_sum_scores([r['normalization_score'] for r in scored if r['primary_noise_type']==c])
        normrows.append({'Group':label,'No. of Samples':vals['n'],'TP':vals['tp'],'FP':vals['fp'],'FN':vals['fn'],'Errors Before':vals['errors_before'],'Errors After':vals['errors_after'],'Precision (%)':_pct(vals['precision']),'Recall (%)':_pct(vals['recall']),'F0.5 (%)':_pct(vals['f05']),'ERR (%)':vals['err']})
    vals=_sum_scores([r['normalization_score'] for r in scored])
    normrows.append({'Group':'Overall','No. of Samples':vals['n'],'TP':vals['tp'],'FP':vals['fp'],'FN':vals['fn'],'Errors Before':vals['errors_before'],'Errors After':vals['errors_after'],'Precision (%)':_pct(vals['precision']),'Recall (%)':_pct(vals['recall']),'F0.5 (%)':_pct(vals['f05']),'ERR (%)':vals['err']})
    _write(out/'experiment1_normalization.csv',normrows)
    gecnorm=[]
    for c,label in cats[:3]:
        s=_sum_scores([r['normalized_gec_score'] for r in scored if r['primary_noise_type']==c]); gecnorm.append({'Group':label,'No. of Sentences':s['n'],'TP':s['tp'],'FP':s['fp'],'FN':s['fn'],'Errors Before GEC':s['errors_before'],'Errors After GEC':s['errors_after'],'Precision (%)':_pct(s['precision']),'Recall (%)':_pct(s['recall']),'F0.5 (%)':_pct(s['f05']),'ERR (%)':s['err']})
    s=_sum_scores([r['normalized_gec_score'] for r in scored]); gecnorm.append({'Group':'Overall','No. of Sentences':s['n'],'TP':s['tp'],'FP':s['fp'],'FN':s['fn'],'Errors Before GEC':s['errors_before'],'Errors After GEC':s['errors_after'],'Precision (%)':_pct(s['precision']),'Recall (%)':_pct(s['recall']),'F0.5 (%)':_pct(s['f05']),'ERR (%)':s['err']})
    _write(out/'experiment1_gec_after_normalization.csv',gecnorm)
    summaryrows=[]
    for name,sel in [('N-Gram Text Normalization','normalization_score'),('GECToR after Normalization','normalized_gec_score'),('FILLY End-to-End Pipeline','end_to_end_score')]:
        s=_sum_scores([r[sel] for r in scored]); summaryrows.append({'Component':name,'No. of Samples':s['n'],'TP':s['tp'],'FP':s['fp'],'FN':s['fn'],'Precision (%)':_pct(s['precision']),'Recall (%)':_pct(s['recall']),'F0.5 (%)':_pct(s['f05']),'ERR (%)':s['err']})
    _write(out/'experiment1_filly_summary.csv',summaryrows)
    condrows=[]; condition_totals={}; bycat=[]; category_totals={}
    for cond,scorekey,label in [('NORMALIZED_GEC','normalized_gec_score','Normalized ? GECToR'),('NON_NORMALIZED_GEC','non_normalized_gec_score','Non-Normalized ? GECToR')]:
        s=_sum_scores([r[scorekey] for r in scored]); condition_totals[cond]=s
        condrows.append({'Condition':label,'No. of Sentences':s['n'],'TP':s['tp'],'FP':s['fp'],'FN':s['fn'],'Errors Before':s['errors_before'],'Errors After':s['errors_after']})
        for c,cl in cats[:3]:
            q=_sum_scores([r[scorekey] for r in scored if r['primary_noise_type']==c]); category_totals[(c,cond)]=q
    _write(out/'experiment2_condition_counts.csv',condrows)
    metr=[]
    for key,label in [('precision','Precision (%)'),('recall','Recall (%)'),('f05','F0.5 (%)'),('err','ERR (%)')]:
        a=condition_totals['NORMALIZED_GEC'][key]; b=condition_totals['NON_NORMALIZED_GEC'][key]
        aout=_pct(a) if key!='err' else a; bout=_pct(b) if key!='err' else b
        metr.append({'Metric':label,'Normalized Input':aout,'Non-Normalized Input':bout,'Difference (Normalized - Non-Normalized, pp)':None if aout is None or bout is None else aout-bout})
    _write(out/'experiment2_condition_metrics.csv',metr)
    for c,cl in cats[:3]:
        norm=category_totals[(c,'NORMALIZED_GEC')]; direct=category_totals[(c,'NON_NORMALIZED_GEC')]
        bycat.append({'Noise Type':cl,'No. of Sentences':norm['n'],
            'Normalized Precision (%)':_pct(norm['precision']),'Normalized Recall (%)':_pct(norm['recall']),'Normalized F0.5 (%)':_pct(norm['f05']),'Normalized ERR (%)':norm['err'],
            'Non-Normalized Precision (%)':_pct(direct['precision']),'Non-Normalized Recall (%)':_pct(direct['recall']),'Non-Normalized F0.5 (%)':_pct(direct['f05']),'Non-Normalized ERR (%)':direct['err'],
            '? Precision (pp)':None if norm['precision'] is None or direct['precision'] is None else _pct(norm['precision']-direct['precision']),
            '? Recall (pp)':None if norm['recall'] is None or direct['recall'] is None else _pct(norm['recall']-direct['recall']),
            '? F0.5 (pp)':None if norm['f05'] is None or direct['f05'] is None else _pct(norm['f05']-direct['f05']),
            '? ERR (pp)':None if norm['err'] is None or direct['err'] is None else norm['err']-direct['err']})
    _write(out/'experiment2_by_noise_type.csv',bycat)
    # paired t-test on per-sentence remaining target-relative edit counts; never per-row F-score.
    norm_err=[r['normalized_residual_errors'] for r in scored]; direct_err=[r['direct_residual_errors'] for r in scored]
    tt=_paired_ttest(norm_err,direct_err); boot=_paired_bootstrap_permutation(scored,reps=permutation_reps)
    paired=[{'comparison':'Paired t-test on per-sentence residual gold edit counts (normalized - raw)','unit':'remaining source-relative token edits per sentence','n':tt['n'],'mean_difference':tt['mean_difference'],'sd_difference':tt['sd_difference'],'statistic':tt['t_statistic'],'df':tt['df'],'p_value':tt['p_value'],'alpha':.05,'decision':'REJECT_EQUAL_MEAN' if tt['p_value'] is not None and tt['p_value']<.05 else 'FAIL_TO_REJECT','metric_scope':'residual edit burden; separate from corpus F0.5'},
            {'comparison':'Paired bootstrap of corpus F0.5 difference (normalized - raw)','unit':'resampled sample IDs, paired rows','n':len(scored),'mean_difference':boot['observed_difference_fraction'],'sd_difference':None,'statistic':None,'df':None,'p_value':None,'alpha':.05,'decision':'CI_EXCLUDES_ZERO' if boot['bootstrap_ci_low_fraction'] is not None and (boot['bootstrap_ci_low_fraction']>0 or boot['bootstrap_ci_high_fraction']<0) else 'CI_INCLUDES_ZERO','metric_scope':'corpus-level F0.5; bootstrap 95% CI'},
            {'comparison':'Paired permutation of corpus F0.5 difference','unit':'random within-sample condition swaps','n':len(scored),'mean_difference':boot['observed_difference_fraction'],'sd_difference':None,'statistic':None,'df':None,'p_value':boot['paired_permutation_p_value'],'alpha':.05,'decision':'REJECT_EQUAL_METRIC' if boot['paired_permutation_p_value']<.05 else 'FAIL_TO_REJECT','metric_scope':f"{boot['replicates']} paired swaps; seed {SEED}"}]
    _write(out/'experiment3_paired_results.csv',paired)
    anova=[]
    for field,label in [('normalized_residual_errors','NORMALIZED_GEC residual edits'),('direct_residual_errors','NON_NORMALIZED_GEC residual edits')]:
        values=[[r[field] for r in scored if r['primary_noise_type']==c] for c,_ in cats[:3]]; result=_anova(values)
        for (c,name),vals in zip(cats[:3],values):anova.append({'Outcome':label,'Noise Type':name,'N':len(vals),'Mean residual edits':statistics.mean(vals),'SD':statistics.stdev(vals) if len(vals)>1 else None,'F':result['F'],'df_between':result['df_between'],'df_within':result['df_within'],'p_value':result['p_value'],'alpha':.05,'decision':'REJECT_EQUAL_MEANS' if result['p_value'] is not None and result['p_value']<.05 else 'FAIL_TO_REJECT','Observation unit':'per-sentence residual source-relative token edit count'})
    deltas=[[r['normalized_residual_errors']-r['direct_residual_errors'] for r in scored if r['primary_noise_type']==c] for c,_ in cats[:3]]; result=_anova(deltas)
    for (c,name),vals in zip(cats[:3],deltas):anova.append({'Outcome':'Condition effect: normalized minus raw residual edits','Noise Type':name,'N':len(vals),'Mean residual edits':statistics.mean(vals),'SD':statistics.stdev(vals) if len(vals)>1 else None,'F':result['F'],'df_between':result['df_between'],'df_within':result['df_within'],'p_value':result['p_value'],'alpha':.05,'decision':'REJECT_EQUAL_MEANS' if result['p_value'] is not None and result['p_value']<.05 else 'FAIL_TO_REJECT','Observation unit':'paired per-sentence residual edit-count difference'})
    _write(out/'experiment3_anova_results.csv',anova)
    seenrows=[]
    for status in ('SEEN','UNSEEN'):
        rs=[r for r in scored if r['seen_status']==status]
        ns=_sum_scores([r['normalization_score'] for r in rs]); gs=_sum_scores([r['normalized_gec_score'] for r in rs])
        seenrows.append({'Seen Status':status,'No. of Samples':len(rs),'Normalization Precision (%)':_pct(ns['precision']),'Normalization Recall (%)':_pct(ns['recall']),'Normalization F0.5 (%)':_pct(ns['f05']),'Normalization ERR (%)':ns['err'],'Normalized→GEC F0.5 (%)':_pct(gs['f05'])})
    _write(out/'supplementary_seen_unseen.csv',seenrows)
    def tag_summary(field,score1,score2,source_key,threshold=50):
        rows=[]; buckets=defaultdict(list)
        for r in scored:
            tags=_json_list(r.get(field))
            if field=='parent_geg_tags_json' and not tags and r.get('parent_geg_tag'):tags=[r['parent_geg_tag']]
            for tag in set(tags):buckets[tag].append(r)
        for tag,rs in sorted(buckets.items(),key=lambda x:(-len(x[1]),str(x[0]))):
            if len(rs)<threshold:continue
            a=_sum_scores([r[score1] for r in rs]); b=_sum_scores([r[score2] for r in rs])
            rows.append({'Tag':tag,'N':len(rs),'Normalized GEC F0.5 (%)':_pct(a['f05']),'Non-Normalized GEC F0.5 (%)':_pct(b['f05']),'Difference (pp)':None if a['f05'] is None or b['f05'] is None else _pct(a['f05']-b['f05'])})
        _write(out/source_key,rows)
    tag_summary('parent_geg_tags_json','normalized_gec_score','non_normalized_gec_score','supplementary_by_geg_tag.csv')
    tag_summary('expected_gec_tags_json','normalized_gec_score','non_normalized_gec_score','supplementary_by_gec_tag.csv')
    overalln=_sum_scores([r['normalized_gec_score'] for r in scored]); overalld=_sum_scores([r['non_normalized_gec_score'] for r in scored])
    diff=None if overalln['f05'] is None or overalld['f05'] is None else _pct(overalln['f05']-overalld['f05'])
    with (out/'DEFENSE_SLIDE_TABLES.md').open('w',encoding='utf-8') as f:
        f.write('# PRELIMINARY SYNTHETIC-ONLY mock defense tables\n\n| Measure | Raw Noisy → GEC | Normalized → GEC | Difference (pp) |\n|---|---:|---:|---:|\n')
        for label,key in [('Precision','precision'),('Recall','recall'),('F0.5','f05'),('ERR','err')]:
            a=overalld[key]; b=overalln[key]; delta=None if a is None or b is None else (100*(b-a) if key!='err' else b-a)
            f.write(f"| {label} | {'' if a is None else (f'{_pct(a):.2f}' if key!='err' else f'{a:.2f}%')} | {'' if b is None else (f'{_pct(b):.2f}' if key!='err' else f'{b:.2f}%')} | {'' if delta is None else f'{delta:.2f}'} |\n")
        f.write('\n| Noise Type | Raw F0.5 (%) | Normalized F0.5 (%) | Δ F0.5 (pp) |\n|---|---:|---:|---:|\n')
        for c,label in cats[:3]:
            a=_sum_scores([r['non_normalized_gec_score'] for r in scored if r['primary_noise_type']==c])['f05']; b=_sum_scores([r['normalized_gec_score'] for r in scored if r['primary_noise_type']==c])['f05']
            f.write(f"| {label} | {'' if a is None else f'{_pct(a):.2f}'} | {'' if b is None else f'{_pct(b):.2f}'} | {'' if a is None or b is None else f'{_pct(b-a):.2f}'} |\n")
    model_manifest={}
    manifest_path=out/'model_and_dataset_manifest.json'
    if manifest_path.exists():
        try:model_manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        except (OSError,json.JSONDecodeError):model_manifest={}
    def fmt(value, percent=True): return 'NA' if value is None else f"{(100*value if percent else value):.2f}%"
    nsum=_sum_scores([r['normalization_score'] for r in scored]); esum=_sum_scores([r['end_to_end_score'] for r in scored])
    model_line=model_manifest.get('checkpoint_path') or model_manifest.get('model',{}).get('checkpoint_path') or 'See model_and_dataset_manifest.json'
    model_status=model_manifest.get('model_status') or model_manifest.get('selection_status') or 'PROVISIONAL_MODEL status to be confirmed from manifest'
    report=['# PRELIMINARY MOCK DEFENSE SUMMARY','', '**PRELIMINARY ? SYNTHETIC-ONLY.** The preliminary evaluation uses the completed 8,199-sample controlled synthetic informal challenge set. The manually curated real-world subset remains pending integration. These results do not replace the final mixed manual + synthetic evaluation.','',f"**Model:** {model_line} ({model_status}). The challenge set was not used for checkpoint selection.",'', '## SOP 1: Normalization and FILLY performance','',f"N-Gram normalization: Precision {fmt(nsum['precision'])}, Recall {fmt(nsum['recall'])}, F0.5 {fmt(nsum['f05'])}, ERR {fmt(nsum['err'],False)}.",f"GECToR after normalization: Precision {fmt(overalln['precision'])}, Recall {fmt(overalln['recall'])}, F0.5 {fmt(overalln['f05'])}, ERR {fmt(overalln['err'],False)}.",f"FILLY end-to-end: Precision {fmt(esum['precision'])}, Recall {fmt(esum['recall'])}, F0.5 {fmt(esum['f05'])}, ERR {fmt(esum['err'],False)}.",'','Category results are in `experiment1_normalization.csv` and `experiment1_gec_after_normalization.csv`.','', '## SOP 2: Paired input conditions','']
    for c,label in cats[:3]:
        a=category_totals[(c,'NON_NORMALIZED_GEC')]; b=category_totals[(c,'NORMALIZED_GEC')]
        delta=None if a['f05'] is None or b['f05'] is None else 100*(b['f05']-a['f05'])
        direction='higher' if delta is not None and delta>0 else 'lower' if delta is not None and delta<0 else 'the same as'
        report.append(f"{label}: raw F0.5 {fmt(a['f05'])}; normalized F0.5 {fmt(b['f05'])}; difference {('NA' if delta is None else f'{delta:+.2f} pp')}. The normalized condition is {direction} the raw condition.")
    report += ['',f"Overall, normalized?GEC F0.5 is {fmt(overalln['f05'])}; raw?GEC F0.5 is {fmt(overalld['f05'])}; difference is {('NA' if diff is None else f'{diff:+.2f} percentage points')}.",'','## SOP 3: Preliminary statistical comparison','',f"The paired t-test on per-sentence residual source-relative edit counts (normalized minus raw) has t={tt['t_statistic']:.4g}, df={tt['df']}, p={tt['p_value']:.4g}, alpha=.05; decision: {paired[0]['decision']}. Negative mean difference ({tt['mean_difference']:.4f}) means fewer residual edits in the normalized condition.",f"For the corpus F0.5 difference, paired bootstrap 95% CI is [{('NA' if boot['bootstrap_ci_low_fraction'] is None else f'{100*boot["bootstrap_ci_low_fraction"]:.2f}%')}, {('NA' if boot['bootstrap_ci_high_fraction'] is None else f'{100*boot["bootstrap_ci_high_fraction"]:.2f}%')}]; within-sample condition-swap permutation p={boot['paired_permutation_p_value']:.4g}. The point estimate is {('NA' if boot['observed_difference_fraction'] is None else f'{100*boot["observed_difference_fraction"]:+.2f} pp')}.",'','Paired inference uses the same 8,199 sample IDs and grammar targets in both conditions. The t-test unit is the per-sentence remaining edit count, not a sentence-level Precision, Recall, or F0.5. The paired bootstrap and permutation compare the corpus-level F0.5 directly. ANOVA results use per-sentence residual edit counts and their paired condition differences; they are supplementary, with the discrete-count assumptions documented in `scoring_manifest.json`.','', '## Scope and limitations','',f"All {len(scored):,} challenge rows are included. Results are preliminary and synthetic-only; the manual real-world subset is pending. Model selection did not use challenge performance. The scorer uses the project?s source-relative edit-set implementation, and ERR is calculated from total source-relative errors before and remaining source-relative edits after. See `model_and_dataset_manifest.json`, `experiment3_paired_results.csv`, and `supplementary_seen_unseen.csv` for reproducible details.",'']
    (out/'PRELIMINARY_MOCK_DEFENSE_SUMMARY.md').write_text('\n'.join(report),encoding='utf-8')
    validation={'evaluation_scope':'PRELIMINARY SYNTHETIC-ONLY','status':'SCORING_COMPLETE','frozen_input_rows':len(challenge),'inference_rows':len(inferred),'distinct_sample_ids':len(set(ids)),'same_sample_id_set':True,'category_counts':dict(Counter(r['primary_noise_type'] for r in challenge)),'canonical_parent_count':len({r.get('canonical_test_row_id') for r in challenge}),'all_rows_have_string_outputs':True,'rows_scored':len(scored),'both_conditions_same_target':True,'filtering_applied':False,'failure_status_counts':dict(Counter(str(r.get('inference_status','OK')) for r in inferred))}
    (out/'validation_summary.json').write_text(json.dumps(validation,indent=2,allow_nan=False),encoding='utf-8')
    meta={'labeling':['PRELIMINARY','SYNTHETIC-ONLY'],'dataset_rows':len(challenge),'sample_ids_paired':True,'metric_scorer':'filly_gec.evaluation.edit_metrics.final_output_edit_counts','normalization_comparison':'source=non_normalized_input,target=normalized_reference,prediction=normalizer_output','normalized_gec_comparison':'source=normalizer_output,target=grammar_target,prediction=normalized_gec_output','direct_gec_comparison':'source=non_normalized_input,target=grammar_target,prediction=non_normalized_gec_output','end_to_end':'source=non_normalized_input,target=grammar_target,prediction=normalized_gec_output','err_formula':'100*(errors_before-errors_after)/errors_before; errors after are remaining source-relative token edits from system output to target; NA when errors_before=0','f05_beta':.5,'paired_ttest_unit':'per-sentence residual source-relative token edit counts; not per-sentence F0.5','bootstrap_permutation':boot,'anova_unit':'per-sentence residual edit counts and paired residual-edit differences, supplementary; standard ANOVA assumptions are approximate for discrete edit counts'}
    (out/'scoring_manifest.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf-8')
    return {'scored_rows':len(scored),'overall_normalization':_sum_scores([r['normalization_score'] for r in scored]),'normalized_gec':overalln,'direct_gec':overalld,'f05_diff_pp':diff,'paired_ttest':tt,'bootstrap':boot}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--inference',type=Path,default=OUT_DEFAULT/'mock_defense_inference_outputs_8199.parquet'); p.add_argument('--dataset',type=Path,default=ROOT/'reports/informal_challenge_v1_20261119/synthetic_challenge_8199.parquet'); p.add_argument('--output-dir',type=Path,default=OUT_DEFAULT); a=p.parse_args(); print(json.dumps(analyze(a.inference,a.dataset,a.output_dir),indent=2))
