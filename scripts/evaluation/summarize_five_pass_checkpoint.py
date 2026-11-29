"""Score completed endpoints once and cache them for final offline scoring."""
import hashlib
import json
from collections import Counter
from five_pass_effect import OUT,FACTS,TRACE,load_json,write_json
from filly_gec.evaluation.edit_metrics import final_output_edit_counts,_prf

CACHE=OUT/'GEC_FIVE_PASS_ENDPOINT_CACHE.json'

def output_hash(text):return hashlib.sha256(text.encode('utf-8')).hexdigest() if text is not None else None

def main():
    facts=load_json(FACTS);completed=facts['completed_pass']
    content=TRACE.read_bytes()
    assert hashlib.sha256(content).hexdigest()==facts['trace_sha256']
    rows=json.loads(content)
    cache=load_json(CACHE) if CACHE.exists() else {'manifest_sha256':facts['manifest_sha256'],'rows':{}}
    assert cache['manifest_sha256']==facts['manifest_sha256']
    summary=[]
    for p in range(1,completed+1):
        totals=Counter();exact=identity=corrected=broken=0;errors=0
        for row in rows:
            pair=cache['rows'].setdefault(row['pair_id'],{})
            text=row[f'pass_{p}'];sha=output_hash(text)
            if str(p) not in pair:
                counts=None if text is None else final_output_edit_counts(row['source_text'],row['target_text'],text)
                pair[str(p)]={'output_sha256':sha,'counts':counts}
            assert pair[str(p)]['output_sha256']==sha
            counts=pair[str(p)]['counts']
            if counts is None:errors+=1
            else:
                for key in ('tp','fp','fn'):totals[key]+=counts[key]*row['population_weight']
            is_exact=text==row['target_text'];exact+=is_exact
            if not row['is_errorful']:identity+=is_exact
            if p>1:
                was_exact=row[f'pass_{p-1}']==row['target_text']
                corrected+=not was_exact and is_exact;broken+=was_exact and not is_exact
        metrics={**_prf(totals['tp'],totals['fp'],totals['fn']),'pass':p,'exact_count':exact,
                 'exact_rate':exact/5197,'identity_preserved':identity,'identity_preservation_rate':identity/1500,
                 'newly_corrected':corrected if p>1 else None,'newly_broken':broken if p>1 else None,
                 'net_exact_gain':corrected-broken if p>1 else None,'output_errors':errors}
        summary.append(metrics)
    write_json(CACHE,cache)
    write_json(OUT/'GEC_FIVE_PASS_PROGRESS_METRICS.json',summary)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
