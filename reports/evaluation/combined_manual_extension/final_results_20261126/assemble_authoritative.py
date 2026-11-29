"""Assemble reviewed artifacts into an immutable handoff directory; no scoring."""
from pathlib import Path
import csv,hashlib,json,shutil
HERE=Path(__file__).resolve().parent
OUT=HERE/'authoritative'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 if OUT.exists():raise FileExistsError('refuse to overwrite authoritative directory')
 OUT.mkdir()
 mapping={
 'provenance_gate.json':'evaluation_provenance.json',
 'score_outputs/row_level_condition_scores.parquet':'joined_row_level_predictions.parquet',
 'score_outputs/paired_row_metrics.parquet':'paired_row_metrics.parquet',
 'score_outputs/normalization_only_metrics.csv':'normalization_only_metrics.csv',
 'score_outputs/gec_stage_local_metrics.csv':'gec_stage_metrics.csv',
 'score_outputs/common_source_metrics.csv':'end_to_end_metrics.csv',
 'score_outputs/aggregate_metrics.csv':'source_and_noise_stratified_metrics.csv',
 'score_outputs/inference_trace_diagnostics.csv':'native_tag_diagnostics.csv',
 'score_outputs/support_cross_tabs.csv':'support_cross_tabs.csv',
 'corrected_tag_coverage_v2.csv':'registered_tag_coverage.csv',
 'registered_tag_metrics_final.csv':'registered_tag_metrics.csv',
 'gec_family_metrics_final.csv':'gec_family_metrics.csv',
 'fallback_label_metrics_final.csv':'fallback_transformation_metrics.csv',
 'full_label_metrics_final.csv':'full_label_metrics.csv',
 'table_05_corrected.csv':'table_05.csv',
 'statistics_work/final/paired_sample_statistics.csv':'paired_sample_statistics.csv',
 'statistics_work/final/paired_robustness_statistics.csv':'paired_robustness_statistics.csv',
 'statistics_work/final/anova_results.csv':'anova_results.csv',
 'statistics_work/final/anova_robustness_results.csv':'anova_robustness_results.csv',
 'statistics_work/final/statistical_analysis.json':'statistical_analysis.json',
 'score_outputs/evaluation_manifest.json':'scoring_manifest.json',
 'corrected_tag_coverage_v2_manifest.json':'tag_coverage_correction_manifest.json',
 'table_05_correction_manifest.json':'table_05_correction_manifest.json',
 'deduplicated_metrics_manifest.json':'deduplicated_metrics_manifest.json',
 'tag_incidence_manifest.json':'tag_incidence_manifest.json',
 }
 for i in list(range(1,5))+list(range(6,11)):mapping[f'statistics_work/final/table_{i:02}.csv']=f'table_{i:02}.csv'
 for name in ['FILLY_FINAL_EVALUATION_REPORT.md','FILLY_EXPERIMENT_PAPER_RESULTS.md','FILLY_SOP_ANSWERS.md','FILLY_RESULTS_AND_DISCUSSION_DRAFT.md','FILLY_MANUSCRIPT_RESULTS_INSERTION_MAP.md']:
  mapping['document_work/'+name]=name
 for source,target in mapping.items():
  if not (HERE/source).is_file():raise FileNotFoundError(source)
  shutil.copyfile(HERE/source,OUT/target)
 tables={}
 for i in range(1,11):
  with (OUT/f'table_{i:02}.csv').open(encoding='utf-8-sig',newline='') as f:tables[f'table_{i:02}']=list(csv.DictReader(f))
 (OUT/'experiment_paper_tables.json').write_text(json.dumps({'tables':tables,'note':'Table 5 differences are percentage points; input rates P/R/F0.5 are proportions and ERR is percent. Tables include provenance strata.'},ensure_ascii=False,indent=2),encoding='utf8')
 for name,source in [('tag_noise_cross_tab.csv','registered_tag_metrics.csv'),('family_noise_cross_tab.csv','gec_family_metrics.csv')]:
  with (OUT/source).open(encoding='utf-8-sig',newline='') as f:r=csv.DictReader(f);fields=r.fieldnames;rows=[x for x in r if x['group'] in ('SLANG','ABBREVIATION','SPELLING_VARIATION')]
  with (OUT/name).open('w',encoding='utf8',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 if (HERE/'document_work/sop_answers.json').exists():shutil.copyfile(HERE/'document_work/sop_answers.json',OUT/'sop_answers.json')
 shutil.copytree(HERE/'visualizations',OUT/'visualizations',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 manifest={p.relative_to(OUT).as_posix():sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()}
 (OUT/'authoritative_hashes.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
 print('authoritative files:',len(manifest))
if __name__=='__main__':main()
