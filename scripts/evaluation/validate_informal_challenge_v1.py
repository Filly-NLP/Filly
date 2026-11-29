"""Validate a candidate and produce lightweight analysis views by sample ID."""
import csv, json, re, statistics, sys
from collections import Counter, defaultdict
from pathlib import Path
import pyarrow.parquet as pq
from build_informal_challenge_v1 import edits, overlaps, replay

def run(path, out):
    rows=pq.read_table(path).to_pylist(); views=defaultdict(list); counts=Counter(); failures=Counter(); uses=Counter()
    for r in rows:
        cat=r['primary_noise_type']; status=r['seen_status']; counts[f'{cat}/{status}']+=1; uses[(cat,r['mapping_id'])]+=1
        n=json.loads(r['gold_normalization_edits_json']); g=json.loads(r['gold_gec_edits_json']); source=r['canonical_errorful_input']; noisy=r['non_normalized_input']; target=r['grammar_target']
        failures['normalization_replay']+=int(len(n)!=1 or replay(noisy,n[0])!=source)
        reconstructed=source
        for e in reversed(g): reconstructed=reconstructed[:e['start']]+e['target']+reconstructed[e['end']:]
        failures['gec_replay']+=int(reconstructed!=target)
        failures['overlap']+=int(overlaps(n[0]['start'],n[0]['start']+len(n[0]['normalized']),g))
        failures['references']+=int(source!=r['normalized_reference'] or source==noisy)
        views['synthetic'].append(r['sample_id']); views[f'synthetic_{status.lower()}'].append(r['sample_id']); views[cat.lower()].append(r['sample_id'])
        views[f"gec_edit_count/{r['gec_edit_count']}"] .append(r['sample_id'])
        for t in json.loads(r['parent_geg_tags_json']): views[f'by_geg_tag/{t}'].append(r['sample_id'])
        for t in json.loads(r['expected_gec_tags_json']): views[f'by_gec_tag/{t}'].append(r['sample_id'])
    failures['duplicate_parent']=len(rows)-len({r['canonical_test_row_id'] for r in rows}); failures['duplicate_sample_id']=len(rows)-len({r['sample_id'] for r in rows})
    out.mkdir(parents=True,exist_ok=True)
    for name,ids in views.items():
        # Windows forbids some characters in filenames; encoded names remain reversible.
        import urllib.parse
        bits=name.split('/'); filename=urllib.parse.quote(bits[-1],safe='')+'.csv'; dest=out.joinpath(*bits[:-1],filename); dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f); w.writerow(['sample_id']); w.writerows((x,) for x in ids)
    with (out/'manual_real.csv').open('w',encoding='utf-8',newline='') as f: csv.writer(f).writerow(['sample_id'])
    summary={'rows':len(rows),'counts':dict(counts),'failures':dict(failures),'mean_gec_edit_count':statistics.mean(x['gec_edit_count'] for x in rows),'median_gec_edit_count':statistics.median(x['gec_edit_count'] for x in rows),'maximum_mapping_reuse':max(uses.values()),'mapping_counts':dict(Counter(c for c,m in uses)),'gec_tag_derivation':dict(Counter(r['gec_tag_derivation'] for r in rows)),'parent_geg_tag_counts':dict(Counter(r['parent_geg_tag'] for r in rows))}
    print(json.dumps(summary,indent=2)); (out.parent/'validation_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    if any(failures.values()) or len(rows)!=8199: raise ValueError('validation failed')
if __name__=='__main__': run(Path(sys.argv[1]),Path(sys.argv[2]))
