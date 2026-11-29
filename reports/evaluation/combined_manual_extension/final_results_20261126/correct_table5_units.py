"""Correct Table 5 difference units; preserve full-precision original rates."""
from pathlib import Path
import csv,json,hashlib,math
HERE=Path(__file__).resolve().parent
SOURCE=HERE/'statistics_work/final/table_05.csv'
OUTPUT=HERE/'table_05_corrected.csv'
MANIFEST=HERE/'table_05_correction_manifest.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if OUTPUT.exists() or MANIFEST.exists():raise FileExistsError('refusing overwrite')
 with SOURCE.open(encoding='utf-8-sig',newline='') as f:
  r=csv.DictReader(f); fields=r.fieldnames;rows=list(r)
 for x in rows:
  if x['difference_norm_minus_raw']:
   d=float(x['difference_norm_minus_raw']); assert math.isclose(d,float(x['normalized'])-float(x['non_normalized']),abs_tol=1e-12)
   if x['metric'] in ('precision','recall','f0_5'):x['difference_norm_minus_raw']=repr(d*100)
   elif x['metric']!='err':raise ValueError('unrecognized metric')
  x['difference_units']='percentage_points'
 with OUTPUT.open('x',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 data={'source_sha256':sha(SOURCE),'output_sha256':sha(OUTPUT),'rows':len(rows),'correction':'Original Table 5 mislabeled raw proportion differences as percentage points. P/R/F0.5 differences multiplied by 100; ERR differences were already percentage points. Original condition metrics and p-values unchanged.'}
 MANIFEST.write_text(json.dumps(data,indent=2),encoding='utf8');print(json.dumps(data,indent=2))
if __name__=='__main__':main()
