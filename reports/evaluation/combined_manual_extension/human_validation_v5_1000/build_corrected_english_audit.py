#!/usr/bin/env python3
"""Create a corrected independent language audit addendum for EnglishFixed-v1."""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / 'INDEPENDENT_ENGLISH_AUDIT_FINAL_20261126.csv'
OUTPUT = HERE / 'INDEPENDENT_ENGLISH_AUDIT_ENGLISHFIXED_20261126.csv'
ADDENDUM = HERE / 'INDEPENDENT_ENGLISH_AUDIT_ENGLISHFIXED_ADDENDUM_20261126.md'

def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def main() -> None:
    builder_path = HERE / 'build_human_validation_sample.py'
    spec = importlib.util.spec_from_file_location('frozen_validation_population', builder_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    population_rows, _, _ = mod.make_rows()
    population = {row["sample_id"]: row for row in population_rows}
    with BASE.open(encoding='utf-8-sig', newline='') as f:
        reader=csv.DictReader(f); fields=list(reader.fieldnames or []); rows=list(reader)
    if len(rows)!=1000 or len({r['sample_id'] for r in rows})!=1000:
        raise ValueError('Historical independent English audit must have 1,000 unique IDs')
    specs={
      'HV5-0565': {
        'sample_id':'FILLY-SYN-00662','removed_sample_id':'FILLY-SYN-06185',
        'token_count':30,'english_tokens_literal':3,'proper_name_tokens':2,
        'adjusted_denominator':28,'adjusted_english_tokens':3,
        'explanation':'Independent reviewer counts lunch, hearing, softdrinks; treats nagse-serve as Filipino-affixed and excludes Senate/Sarah as named entities.',
        'provenance':'Independent repair reviewer manual lexical count; corrected EnglishFixed replacement. Punctuation stripped, pure numbers omitted, hyphenated compounds counted as one. See corrected addendum.'
      },
      'HV5-0680': {
        'sample_id':'FILLY-SYN-04971','removed_sample_id':'FILLY-SYN-05844',
        'token_count':31,'english_tokens_literal':6,'proper_name_tokens':3,
        'adjusted_denominator':28,'adjusted_english_tokens':6,
        'explanation':'Independent reviewer counts actor-politician, unnecessary, excessive, force, arrest, warrant; treats at as Filipino conjunction and excludes June/Senado/PNP from adjusted denominator.',
        'provenance':'Independent repair reviewer manual lexical count; corrected EnglishFixed replacement. Punctuation stripped, pure numbers omitted, actor-politician counted as one hyphenated compound. See corrected addendum.'
      },
    }
    for slot, data in specs.items():
        matches=[r for r in rows if r['validation_row_id']==slot]
        if len(matches)!=1: raise ValueError(f'Expected exactly one row for {slot}')
        r=matches[0]
        pop=population.get(data['sample_id'])
        if not pop: raise ValueError(f'Missing frozen population row {data["sample_id"]}')
        r['sample_id']=data['sample_id']
        r['Raw Sentence']=pop['raw_sentence']
        r['token_count']=str(data['token_count'])
        r['english_tokens_literal']=str(data['english_tokens_literal'])
        r['literal_english_ratio']=f"{data['english_tokens_literal']/data['token_count']:.6f}"
        r['proper_name_tokens']=str(data['proper_name_tokens'])
        r['adjusted_denominator']=str(data['adjusted_denominator'])
        r['adjusted_english_tokens']=str(data['adjusted_english_tokens'])
        r['adjusted_english_ratio']=f"{data['adjusted_english_tokens']/data['adjusted_denominator']:.6f}"
        r['classification']='UNDER_OR_EQUAL_50_ENGLISH'
        r['explanation']=data['explanation']
        r['replaced_sample_id']=data['removed_sample_id']
        r['audit_count_provenance']=data['provenance']
    rows.sort(key=lambda r:int(r['workbook_row']))
    if len({r['sample_id'] for r in rows})!=1000: raise ValueError('Corrected sample IDs are not unique')
    classes={}
    for r in rows: classes[r['classification']]=classes.get(r['classification'],0)+1
    if classes!={'UNDER_OR_EQUAL_50_ENGLISH':999,'BORDERLINE_OVER_50_LITERAL_ONLY':1}:
        raise ValueError(f'Unexpected corrected classifications: {classes}')
    with OUTPUT.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    old_sha=sha(BASE)
    ADDENDUM.write_text(f'''# Corrected independent English audit addendum (EnglishFixed-v1)\n\nDate: 2026-11-26. This addendum corrects the two replacement rows that changed after duplicate screening and lexical-token ranking were reconciled. The historical files `INDEPENDENT_ENGLISH_AUDIT_FINAL_20261126.csv` (SHA-256 `{old_sha}`) and `INDEPENDENT_ENGLISH_AUDIT_REVIEW_20261126.md` remain unchanged and document the earlier replacement IDs `FILLY-SYN-04445` and `FILLY-SYN-05481`; those two records are stale for the current EnglishFixed-v1 sample. The corrected deliverable is `INDEPENDENT_ENGLISH_AUDIT_ENGLISHFIXED_20261126.csv`.\n\n## Scope and provenance\n\nThe corrected CSV is derived from the historical independent 1,000-row audit: 994 retained original rows and the four replacement rows whose IDs did not change are carried forward; only slots HV5-0565 and HV5-0680 are corrected below. The repair reviewer independently read and manually assessed the two final raw sentences using the same lexical convention: punctuation stripped, pure numbers omitted, hyphenated compounds counted as one, names and organizations removed from the adjusted denominator, and Filipino-affixed hybrids and contextual Filipino words treated as Filipino. This is a corrected row-level addendum, not a second full read of all 1,000 raw sentences.\n\n## Corrected rows\n\n| Slot | Removed ID | Final replacement | Literal ratio | Adjusted ratio | Independent notes |\n|---|---|---|---:|---:|---|\n| HV5-0565 | `FILLY-SYN-06185` | `FILLY-SYN-00662` | 3/30 = 10.0% | 3/28 = 10.7% | Counts lunch, hearing, softdrinks. `nagse-serve` is Filipino-affixed; Senate and Sarah are names. |\n| HV5-0680 | `FILLY-SYN-05844` | `FILLY-SYN-04971` | 6/31 = 19.4% | 6/28 = 21.4% | Counts actor-politician as one compound, unnecessary, excessive, force, arrest, warrant. `at` is a Filipino conjunction; June, Senado and PNP are excluded from the adjusted denominator. |\n\nCandidate 04445 was removed after an independent duplicate screen found a 0.973 normalized-character similarity to retained sample 01308. Candidate 04971 has 31 lexical tokens, matching the removed row; candidate 05481 has 30 and therefore was not the closest by the corrected convention. The final replacements are independently language-reviewed below the 40% safety threshold.\n\n## Corrected language result\n\nThe corrected CSV contains 1,000 unique sample IDs and records 999 `UNDER_OR_EQUAL_50_ENGLISH`, one retained `BORDERLINE_OVER_50_LITERAL_ONLY` (`FILLY-SYN-02508`), and zero `CLEAR_OVER_50_ENGLISH` rows. This language result combines carried-forward classifications for 994 retained rows and four unchanged replacement rows with independent manual review of the two corrected replacement rows. It is limited to English-language eligibility; it does not certify other audit or package properties.\n''',encoding='utf-8')
    print(json.dumps({'output_csv':OUTPUT.name,'rows':len(rows),'classification_counts':classes,'historical_csv_sha256':old_sha,'corrected_csv_sha256':sha(OUTPUT),'addendum_sha256':sha(ADDENDUM)},indent=2))

if __name__=='__main__': main()
