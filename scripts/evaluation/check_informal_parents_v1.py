from pathlib import Path
import pyarrow.parquet as pq
from build_informal_challenge_v1 import load_parents
p=Path('reports/informal_challenge_v1_20261119/synthetic_challenge_8199.parquet'); rows=pq.read_table(p).to_pylist(); wanted={r['canonical_test_row_id']:r for r in rows}; mismatches=0; matched=0
for parent in load_parents():
 r=wanted.get(parent['pair_id'])
 if r:
  matched+=1; mismatches+=int((r['canonical_errorful_input'],r['grammar_target'],r['source_stage'])!=(parent['source_text'],parent['target_text'],parent['_stage']))
print('matched',matched,'mismatches',mismatches)
assert matched==len(rows) and not mismatches
