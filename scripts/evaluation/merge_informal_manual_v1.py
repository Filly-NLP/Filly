"""Merge an independently curated manual CSV into an existing synthetic challenge."""
import argparse, csv, json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from build_informal_challenge_v1 import CATEGORIES, dump, edits

def merge(synthetic, manual, output):
    syn=pq.read_table(synthetic).to_pylist()
    if len(syn)!=8199 or any(sum(r['primary_noise_type']==c and r['source_type']=='synthetic' for r in syn)!=2733 for c in CATEGORIES): raise ValueError('Expected a complete 8,199-row synthetic challenge')
    with manual.open(encoding='utf-8-sig',newline='') as f: raw=list(csv.DictReader(f))
    counts={c:sum(r.get('primary_noise_type')==c for r in raw) for c in CATEGORIES}
    if len(raw)!=1800 or any(v!=600 for v in counts.values()): raise ValueError(f'Expected 600 manual rows per category: {counts}')
    rows=[]
    for i,r in enumerate(raw,1):
        noisy=r['non_normalized_input']; normal=r['normalized_reference']; target=r['grammar_target']
        if r.get('secondary_noise_types'): json.loads(r['secondary_noise_types'])
        if not all((noisy,normal,target,r.get('manual_validation_status'))): raise ValueError(f'Missing required reference or validation status in row {i}')
        norm=edits(noisy,normal); gold=edits(normal,target)
        if not norm: raise ValueError(f'No normalization edit in manual row {i}')
        row={k:None for k in syn[0]}
        row.update(sample_id=f'FILLY-MAN-{i:05d}',source_type='manual_real',primary_noise_type=r['primary_noise_type'],secondary_noise_types=r.get('secondary_noise_types') or '[]',seen_status='NOT_APPLICABLE',mapping_id=r.get('mapping_id') or None,mapping_source=r.get('mapping_source') or 'manual_real',noise_rule=None,normalized_surface=None,informal_surface=None,noise_start=None,noise_end=None,gold_normalization_edits_json=dump(norm),parent_geg_tags_json='[]',expected_gec_tags_json=dump(sorted(set(e['tag'] for e in gold))),gold_gec_edits_json=dump(gold),gec_edit_spans_json=dump([{'start':e['start'],'end':e['end']} for e in gold]),gec_edit_count=len(gold),canonical_errorful_input=normal,non_normalized_input=noisy,normalized_reference=normal,grammar_target=target,noise_overlaps_gec_edit=None,oracle_replay_pass=None,manual_validation_status=r['manual_validation_status'])
        rows.append(row)
    schema=pq.read_schema(synthetic)
    schema=schema.set(schema.get_field_index('manual_validation_status'),pa.field('manual_validation_status',pa.string()))
    pq.write_table(pa.Table.from_pylist(syn+rows,schema=schema),output)
    print(f'Merged {len(syn)} synthetic and {len(rows)} manual rows to {output}')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('synthetic',type=Path); p.add_argument('manual',type=Path); p.add_argument('output',type=Path); a=p.parse_args(); merge(a.synthetic,a.manual,a.output)
