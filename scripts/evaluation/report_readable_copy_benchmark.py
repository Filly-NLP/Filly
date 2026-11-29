"""Report the resumed timing-only run; never performs inference or selects rows."""
from pathlib import Path
import csv
import json
import re
import shutil

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports' / 'gec_readable_copy_eval'
facts = json.loads((OUT / 'gec_all_tags_preflight.json').read_text(encoding='utf-8'))
with (OUT / 'gec_all_tags_predictions.csv').open(encoding='utf-8', newline='') as stream:
    rows = list(csv.DictReader(stream))
population = facts['direct_population']
timing = facts['inference_facts']
assert len(rows) == timing['evaluated_rows'] == 40
assert all(row['evaluation_scope'] == 'BENCHMARK_SAMPLE_ONLY' for row in rows)
assert all(row['number_of_passes'] == '5' for row in rows)
seconds = timing['inference_seconds']
throughput = len(rows) / seconds
estimated_hours = facts['estimated_full_seconds'] / 3600
facts['runtime_decision'] = {
    'status': 'STOPPED_AFTER_BENCHMARK_RUNTIME',
    'input_rows_per_second': throughput,
    'estimated_full_five_pass_hours': estimated_hours,
    'full_rows_evaluated': 0,
    'reduced_evaluation_selected': False,
    'reason': '50.86 CPU hours is prohibitively slow; user requires stopping before any reduced evaluation.',
}
(OUT / 'gec_all_tags_preflight.json').write_text(json.dumps(facts, indent=2) + '\n', encoding='utf-8')
diagnostics = []
for row in rows:
    passes = [row['source_text']] + [row[f'pass_{i}'] for i in range(1, 6)]
    first = next((i for i, value in enumerate(passes) if value == row['target_text']), '')
    exact_loss = any(passes[i] == row['target_text'] and passes[i + 1] != row['target_text'] for i in range(5))
    stable = next((i for i in range(1, 5) if all(value == passes[i] for value in passes[i:])), '')
    oscillates = any(passes[i] == passes[j] and any(value != passes[i] for value in passes[i:j])
                     for i in range(6) for j in range(i + 2, 6))
    repeated = [max((len(m.group(0)) for m in re.finditer(r'([.!?])\1+', value)), default=1) for value in passes]
    diagnostics.append({
        'pair_id': row['pair_id'], 'generation_tag': row['generation_tag'],
        'first_exact_target_pass': first,
        'first_intended_correction_pass': '',
        'later_exact_target_loss': exact_loss,
        'stable_from_pass_before_5': stable, 'oscillation': oscillates,
        'repeated_punctuation_amplification': any(repeated[i] > repeated[i - 1] for i in range(1, 6)),
        'scope': 'BENCHMARK_SAMPLE_ONLY',
    })
with (OUT / 'benchmark_pass_diagnostics.csv').open('w', encoding='utf-8', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(diagnostics[0]))
    writer.writeheader()
    writer.writerows(diagnostics)
inventory = '\n'.join(f'| `{tag}` | {count} | 1 |' for tag, count in population['tag_counts'].items())
report = f'''# FILLY GEC all-error-type evaluation — readable-copy resume

**Status: STOPPED AFTER BOUNDED BENCHMARK — full evaluation is prohibitively slow on this CPU.**

## Verified artifacts and population

Readable test: `{facts['test_data']['path']}`.
Direct SHA256: `{facts['test_data']['actual_sha256']}`. MATCHES_FROZEN_R3=YES.
Checkpoint: `{facts['checkpoint']['path']}`.
Direct checkpoint SHA256: `{facts['checkpoint']['actual_sha256']}`.

Preflight passed: **150,000 unique test rows; 124,500 errorful; 25,500 identity; 39/39 tags**.
Every row has the stored synthetic_test split and phase10_final stage. All 150,000 SOURCE/TARGET orientations were checked: errorful stored edit spans recover TARGET from SOURCE; identity SOURCE equals TARGET. Original manifest access remains denied; the user-authorized copy is bound by its exact pinned physical SHA256. Original files were not modified.

## Measured runtime and stop decision

The existing harness selected seed-42 timing probes: one per registered tag plus one identity, **40 actual inference rows**, comprising 39 errorful and 1 identity. Production GECService.correct_iteratively received SOURCE unchanged and returned five passes per row. No normalization, threshold changes or model tuning occurred.

- Model loading: {timing['model_load_seconds']:.3f} seconds.
- Five-pass inference: {seconds:.3f} seconds for 40 rows.
- Measured throughput: **{throughput:.6f} input sentences/second** (Parquet rows, not model-internal sentence slots).
- Projected full 150,000-row runtime: **{facts['estimated_full_seconds']:.3f} seconds / {estimated_hours:.2f} hours**, including loading.
- Projected full five-pass runtime: **the same {estimated_hours:.2f} hours**; the benchmark already executed all five passes. It must not be multiplied by five again.

This is a linear estimate from a small, tag-stratified timing benchmark, not a population performance guarantee. At about 2.12 days of continuous CPU inference, the full run is prohibitively slow. **Stopped before any full or reduced evaluation**, as explicitly requested. Full evaluation rows=0. Benchmark rows=40. No reduced evaluation was silently substituted.

## Quality metrics and SME diagnostics

Overall exact match, correction precision/recall/F0.5, intended correction, identity preservation, false-edit rates, per-tag and per-family quality, pronoun/capitalization/missing-word/morphology correction rates, and best/worst tag rankings are **UNAVAILABLE for the requested population evaluation**. The metrics CSV retains 39 unevaluated tag rows and 10 family rows; these N=0 rows describe the unrun evaluation, while the raw CSV explicitly marks its 40 timing probes BENCHMARK_SAMPLE_ONLY.

SME realism judgments were not used as GEC labels. No full SME stress set was selected or evaluated. Intended-correction fields remain blank under the previously prepared methodology because there is no validated operation-locus scorer; exact target equality is not substituted for intended repair.

## Five-pass evidence — benchmark only

Pass_0 through pass_5 are preserved for all 40 rows. First exact-target pass and per-row stability are in benchmark_pass_diagnostics.csv; first intended-correction pass is unavailable. Benchmark exact-target degradation={timing['multi_pass_degradation_count']}; repeated-punctuation amplification={timing['punctuation_amplification_count']}; converged before pass 5={timing['converged_before_pass_5_count']}. These counts are timing-probe observations, not 150,000-row results.

## Direct tag inventory

| Declared transformation tag | Frozen test rows | Timing probes |
|---|---:|---:|
{inventory}

Identity: 25,500 population rows, 1 timing probe. All tag counts sum to 124,500.

## Artifacts and preservation

See [preflight and timing facts](gec_all_tags_preflight.json), [benchmark traces](gec_all_tags_predictions.csv), [unrun population metrics](GEC_ALL_ERROR_TYPES_METRICS.csv), [pass diagnostics](benchmark_pass_diagnostics.csv), and [final reviews](GEC_RESUME_REVIEWS.md).

The canonical singular tag column is expected_gec_tag; the case-only duplicate expected_GEC_tag is removed. PowerShell Import-Csv opens the raw output. All 112 protected source/resource files match the resume baseline. Production model modified=NO; production inference modified=NO; training performed=NO; dataset regenerated=NO. No original permissions or data were changed.
'''
(OUT / 'GEC_ALL_ERROR_TYPES_EVALUATION.md').write_text(report, encoding='utf-8')
(OUT / 'GEC_SME_FOCUS_DIAGNOSTICS.md').write_text(
    '# FILLY GEC SME-focus diagnostics — resumed run\n\n'
    '**NOT RUN: stopped after the runtime benchmark by user instruction.**\n\n'
    'All four pronoun correction tags, both casing tags, missing-word recovery and all eight morphology tags are directly represented in the frozen test census. The 40 timing probes are not the diagnostic stress set. Population correction rates and representative SME failure collections remain unavailable. SME realism judgments were not used as labels.\n\n'
    'See [runtime decision and verified population](GEC_ALL_ERROR_TYPES_EVALUATION.md).\n', encoding='utf-8')
for name in ('GEC_ALL_ERROR_TYPES_EVALUATION.md', 'GEC_ALL_ERROR_TYPES_METRICS.csv',
             'gec_all_tags_predictions.csv', 'gec_all_tags_preflight.json', 'GEC_SME_FOCUS_DIAGNOSTICS.md'):
    shutil.copyfile(OUT / name, ROOT / 'reports' / name)
print(f'Reported benchmark-only stop: {throughput:.6f} rows/s; {estimated_hours:.2f} hours projected.')
