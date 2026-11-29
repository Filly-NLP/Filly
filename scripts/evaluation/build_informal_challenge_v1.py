"""Construct a controlled challenge from frozen TEST pairs and an audited mapping table.

Run with the GEG virtualenv (requires pyarrow). No model inference is used.
"""
import argparse, csv, difflib, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'reports/informal_challenge_v1_20261119'
PARENT = ROOT.parent / 'Grammar-Error-Generator/reports/phase10_eval_surgery_20261119/test'
GEC_SRC = ROOT.parent / 'Grammar-Error-Correction/training_bundles/stage2_train_v2_olddev_20261119/src'
sys.path.insert(0, str(GEC_SRC))
from filly_gec.tagging.align import align_pair, AlignmentError
SEED = 20261119
# Exclude broad or sense-dependent slang mappings from free-context substitution.
SAFE_SLANG = set('akesh akiskis alaws anakis anech eabab ekalal ermat erpat ganern ganornch itech itey junakis juntis matsala mudra pudra sinetch waley dehins shota beshie chika lodi lods yosi rapsa pagoda yorme pokmaru qiqil jowa nakshie shelemet dabarkads noypi'.split())
CATEGORIES = ('SLANG', 'ABBREVIATION', 'SPELLING_VARIATION')

def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':'))

def edits(source, target):
    # Character alignment preserves exact offsets, including whitespace and punctuation.
    result = []
    for op, i, j, a, b in difflib.SequenceMatcher(None, source, target, autojunk=False).get_opcodes():
        if op != 'equal':
            result.append({'start': i, 'end': j, 'source': source[i:j], 'target': target[a:b], 'tag': op.upper()})
    return result

def overlaps(start, end, gold):
    # Insertions at either boundary are conservatively excluded too.
    return any((start <= e['start'] <= end if e['start'] == e['end'] else start < e['end'] and e['start'] < end) for e in gold)

def replay(noisy, edit):
    return noisy[:edit['start']] + edit['normalized'] + noisy[edit['end']:]

def read_mappings(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    by_word = defaultdict(list)
    for m in rows:
        cat, status = m.get('primary_noise_type',''), m.get('seen_status','')
        informal, normal = m.get('informal','').strip(), m.get('normalized','').strip()
        if cat not in CATEGORIES or status not in ('SEEN','UNSEEN') or not informal or not normal or informal == normal or (cat == 'SLANG' and informal not in SAFE_SLANG):
            continue
        # Whole-token lowercase replacement only; avoid case and multiword ambiguity.
        if not re.fullmatch(r'[^\W\d_]+', normal, re.UNICODE) or not re.fullmatch(r'\w+', informal, re.UNICODE):
            continue
        if normal != normal.lower() or informal != informal.lower():
            continue
        by_word[normal].append(m)
    return by_word

def load_parents():
    for stage, name in [('stage2','dataset1_stage2_test_v2.parquet'),('stage3','dataset2_stage3_test_v2.parquet')]:
        for row in pq.read_table(PARENT / stage / name).to_pylist():
            row['_stage'] = stage
            yield row

def construct(mapping_path, output, quota=2733, unseen=547, slang_unseen=None):
    rng = random.Random(SEED)
    mappings = read_mappings(mapping_path)
    buckets = defaultdict(list)
    counts = Counter(); pooled = Counter()
    for p in load_parents():
        src, tgt = p['source_text'], p['target_text']
        if not p['is_errorful'] or src == tgt:
            continue
        gold = edits(src,tgt)
        if not gold: continue
        pooled.update(set(p.get('correction_tags') or []))
        for match in re.finditer(r'[^\W\d_]+', src, re.UNICODE):
            word = match.group()
            if word not in mappings: continue
            if overlaps(match.start(), match.end(), gold):
                counts['overlap_rejections'] += len(mappings[word]); continue
            for m in mappings[word]:
                counts['candidates'] += 1
                buckets[(m['primary_noise_type'],m['seen_status'])].append((p,match.start(),match.end(),m,gold))
    for values in buckets.values(): rng.shuffle(values)
    capacity = {f'{c}/{s}': len(buckets[c,s]) for c in CATEGORIES for s in ('SEEN','UNSEEN')}
    unique_capacity = {f'{c}/{st}':len({x[0]['pair_id'] for x in buckets[c,st]}) for c in CATEGORIES for st in ('SEEN','UNSEEN')}
    print('candidate capacity', dump(capacity), 'unique parents',dump(unique_capacity), flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    (output.parent/'candidate_capacity.json').write_text(dump({'raw_candidate_occurrences':capacity,'unique_parent_capacity':unique_capacity,'overlap_rejections':counts['overlap_rejections']}),encoding='utf-8')
    # Fill the scarcer groups first, cycling categories to limit parent competition.
    used = set(); selected = []; usage = Counter(); distribution = {c:Counter() for c in CATEGORIES}
    unseen_targets = {c: unseen for c in CATEGORIES}
    if slang_unseen is not None:
        unseen_targets['SLANG'] = slang_unseen
        deficit = 3*unseen-slang_unseen-2*unseen
        unseen_targets['ABBREVIATION'] += (deficit+1)//2
        unseen_targets['SPELLING_VARIATION'] += deficit//2
    targets = {(c,s): unseen_targets[c] if s == 'UNSEEN' else quota-unseen_targets[c] for c in CATEGORIES for s in ('SEEN','UNSEEN')}
    # Mapping reuse is constrained to 5%, but the program fails explicitly if capacity is inadequate.
    cap = max(1, int(quota * .05)); pointers = Counter(); allocated = Counter()
    for status in ('UNSEEN','SEEN'):
        active = True
        while active:
            active = False
            for c in CATEGORIES:
                key=(c,status)
                if allocated[key] >= targets[key]: continue
                active=True; values=buckets[key]; found=False
                while pointers[key] < len(values):
                    item=values[pointers[key]]; pointers[key]+=1
                    p,start,end,m,gold=item
                    mid=m['mapping_id']
                    if p['pair_id'] in used or usage[(c,mid)] >= cap: continue
                    used.add(p['pair_id']); usage[(c,mid)]+=1
                    selected.append((key,item)); allocated[key]+=1; found=True; break
                if not found:
                    raise RuntimeError(f'Insufficient defensible candidates for {key}; allocated {allocated[key]} of {targets[key]}; capacities {capacity}')
    rows=[]
    for rank, (key,(p,start,end,m,gold)) in enumerate(selected,1):
        src=p['source_text']; informal=m['informal']; noisy=src[:start]+informal+src[end:]
        norm={'start':start,'end':start+len(informal),'informal':informal,'normalized':src[start:end],'mapping_id':m['mapping_id']}
        assert replay(noisy,norm)==src and not overlaps(start,end,gold)
        operation=json.loads(p['generation_operation'] or '{}')
        route=operation.get('type') or 'UNKNOWN'
        parent_tags=p.get('correction_tags') or []
        try:
            alignment=align_pair(src,p['target_text'])
            tags=sorted({t for t in alignment.labels if t != '$KEEP'})
            alignment_method='project_gec_alignment'
        except (AlignmentError, ValueError):
            tags=sorted(set(e['tag'] for e in gold))
            alignment_method='character_alignment_fallback'
        distribution[key[0]].update(set(p.get('correction_tags') or []))
        rows.append({'sample_id':f'FILLY-SYN-{rank:05d}','source_type':'synthetic','primary_noise_type':key[0], 'secondary_noise_types':'[]','seen_status':key[1], 'mapping_id':m['mapping_id'],'mapping_source':m.get('source_path_or_url',''),'noise_rule':m.get('generation_rule',''),'normalized_surface':src[start:end], 'informal_surface':informal,'noise_start':start,'noise_end':start+len(informal),'gold_normalization_edits_json':dump([norm]),'canonical_test_row_id':p['pair_id'],'source_stage':p['_stage'],'parent_geg_tag':route,'parent_geg_tags_json':dump([route]),'parent_generation_operation_json':p['generation_operation'],'parent_correction_tags_json':dump(p.get('correction_tags') or []),'parent_error_families_json':dump(p.get('error_families') or []),'expected_gec_tags_json':dump(tags),'gec_tag_derivation':alignment_method,'gold_gec_edits_json':dump(gold),'gec_edit_spans_json':dump([{'start':e['start'],'end':e['end']} for e in gold]),'gec_edit_count':len(gold),'canonical_errorful_input':src,'non_normalized_input':noisy,'normalized_reference':src,'grammar_target':p['target_text'],'noise_overlaps_gec_edit':False,'oracle_replay_pass':True,'synthetic_seed':SEED,'candidate_rank':rank,'manual_validation_status':None})
    output.parent.mkdir(parents=True,exist_ok=True); pq.write_table(pa.Table.from_pylist(rows),output)
    (output.parent/'construction_stats.json').write_text(dump({'capacity':capacity,'counts':dict(counts),'pooled_parent_correction_tags':dict(pooled),'selected_parent_correction_tags':{k:dict(v) for k,v in distribution.items()},'mapping_usage':{f'{c}/{m}':n for (c,m),n in usage.items()}}),encoding='utf-8')
    print('wrote',len(rows),output)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--mappings',type=Path,default=ROOT/'resources/evaluation/informal_noise_mappings_v1.csv'); parser.add_argument('--output',type=Path,default=REPORT/'synthetic_challenge_8199.parquet'); parser.add_argument('--quota',type=int,default=2733); parser.add_argument('--unseen',type=int,default=547); parser.add_argument('--slang-unseen',type=int,default=350); args=parser.parse_args()
    construct(args.mappings,args.output,args.quota,args.unseen,args.slang_unseen)
if __name__=='__main__': main()
