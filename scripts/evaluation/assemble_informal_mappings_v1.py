"""Assemble the census and bounded externally sourced candidate mappings."""
import csv
from pathlib import Path
from build_informal_challenge_v1 import SAFE_SLANG
root=Path(__file__).resolve().parents[2]; report=root/'reports/informal_challenge_v1_20261119'
with (report/'candidate_mappings_with_external.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f)); fields=list(rows[0])
fields.append('category_pool_eligible')
for row in rows:
    row['category_pool_eligible']=str(row['primary_noise_type'] in ('SLANG','ABBREVIATION','SPELLING_VARIATION') and row['seen_status'] in ('SEEN','UNSEEN') and (row['primary_noise_type']!='SLANG' or row['informal'] in SAFE_SLANG)).upper()
for path in [root/'resources/evaluation/informal_noise_mappings_v1.csv',report/'normalized_mapping_table.csv']:
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

