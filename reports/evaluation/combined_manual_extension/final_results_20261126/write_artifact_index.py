"""Inventory all existing evaluation artifacts and identify superseded outputs."""
from pathlib import Path
import hashlib
HERE=Path(__file__).resolve().parent
OUT=HERE/'FINAL_RESULT_ARTIFACT_INDEX.md'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def classify(rel):
 p=rel.as_posix()
 if p.startswith('authoritative/'):return 'FINAL','Authoritative review, data, table, or plot artifact','—'
 if p in ('score_outputs/per_tag_coverage.csv','corrected_tag_coverage.csv'):return 'SUPERSEDED','Coverage summary with known counter defect','authoritative/registered_tag_coverage.csv'
 if p=='statistics_work/final/table_05.csv':return 'SUPERSEDED','Table 5 difference units mislabeled','authoritative/table_05.csv'
 names={'score_outputs/per_tag_metrics.csv':'authoritative/registered_tag_metrics.csv','registered_tag_metrics_with_incidence.csv':'authoritative/registered_tag_metrics.csv','score_outputs/per_family_metrics.csv':'authoritative/gec_family_metrics.csv','score_outputs/per_full_label_metrics.csv':'authoritative/full_label_metrics.csv','score_outputs/outside_ontology_label_metrics.csv':'authoritative/fallback_transformation_metrics.csv'}
 if p in names:return 'SUPERSEDED','Repeated identical pooled rows','%s'%names[p]
 if p.endswith('.py'):return 'SOURCE SCRIPT','Reproduction, analysis, correction, or test script','—'
 if 'REVIEW' in p.upper() or 'provenance_gate' in p:return 'REVIEW','Provenance or review evidence','—'
 if p.startswith(('document_work/','statistics_work/','visualizations/','score_outputs/')):return 'INTERMEDIATE','Preserved worker output or source for authoritative handoff','See authoritative directory'
 return 'INTERMEDIATE','Preserved correction or supporting evidence','See authoritative directory'
def main():
 if OUT.exists():raise FileExistsError('Refuse overwrite')
 paths=[p for p in sorted(HERE.rglob('*')) if p.is_file() and p!=OUT and '__pycache__' not in p.parts and p.suffix!='.pyc']
 lines=['# FILLY final results artifact index','','All prior files are retained. The authoritative directory is the handoff; corrected files supersede the original coverage, Table 5, and duplicate pooled tag/family rows. Files created after this index are listed in the final review packet.','','| Relative path | Status | Role | SHA-256 | Replacement |','|---|---|---|---|---|']
 for p in paths:
  rel=p.relative_to(HERE);status,role,replacement=classify(rel)
  lines.append(f'| `{rel.as_posix()}` | {status} | {role} | `{sha(p)}` | `{replacement}` |')
 OUT.write_text('\n'.join(lines)+'\n',encoding='utf8');print('indexed',len(paths),'files')
if __name__=='__main__':main()
