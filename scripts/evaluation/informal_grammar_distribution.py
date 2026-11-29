import json, collections, csv
from pathlib import Path
import pyarrow.parquet as pq
from build_informal_challenge_v1 import load_parents
out=Path('reports/informal_challenge_v1_20261119'); rows=pq.read_table(out/'synthetic_challenge_8199.parquet').to_pylist(); pooled=collections.Counter(); count=0
for p in load_parents():
 count+=1; pooled.update(set(p.get('correction_tags') or []))
groups={c:collections.Counter() for c in ['SLANG','ABBREVIATION','SPELLING_VARIATION']}
for r in rows:groups[r['primary_noise_type']].update(set(json.loads(r['parent_correction_tags_json'])))
with (out/'grammar_distribution_comparison.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.writer(f); w.writerow(['parent_correction_tag','pooled_count','pooled_fraction','slang_fraction','abbreviation_fraction','spelling_fraction','largest_absolute_fraction_deviation'])
 for tag,n in pooled.most_common():
  a=[groups[c][tag]/2733 for c in groups]; w.writerow([tag,n,n/count,*a,max(abs(x-n/count) for x in a)])
print('pooled rows',count,'max deviations')
for tag,n in sorted(pooled.items(),key=lambda x:max(abs(groups[c][x[0]]/2733-x[1]/count) for c in groups),reverse=True)[:6]:print(tag,n/count,*(round(groups[c][tag]/2733,4) for c in groups))

