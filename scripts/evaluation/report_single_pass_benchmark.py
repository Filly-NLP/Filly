"""Report an explicitly stopped timing experiment without sample quality claims."""
from pathlib import Path
import csv
import hashlib
import json

OUT = Path(__file__).resolve().parents[2] / 'reports'
facts = json.loads((OUT/'GEC_SINGLE_PASS_BENCHMARK.json').read_text(encoding='utf-8'))
assert facts['status'] == 'STOPPED_AFTER_BENCHMARK_RUNTIME'
assert facts['full_rows_evaluated'] == 0
best = facts['selected']
population = facts['population']

def duration(seconds):
    return f'{seconds/3600:.2f} hours ({seconds/60:.1f} minutes)'

with (OUT/'GEC_SINGLE_PASS_PREDICTIONS.csv').open(encoding='utf-8',newline='') as f:
    predictions = list(csv.DictReader(f))
assert len(predictions) == 200
assert len({r['pair_id'] for r in predictions}) == 200
assert all(r['evaluation_scope'] == 'BENCHMARK_ONLY' for r in predictions)
assert all(not r['intended_edit_corrected'] and not r['collateral_edit'] for r in predictions)

# Blank metrics distinguish unrun evaluation from observed zero success.
columns = ['generation_tag','population_N','benchmark_N','N','exact_match_count','exact_match_rate',
           'intended_error_corrected_count','intended_error_correction_rate','unchanged_count','unchanged_rate',
           'wrong_correction_count','collateral_edit_count','precision','recall','f0_5','status']
with (OUT/'GEC_SINGLE_PASS_ALL_TAG_METRICS.csv').open('w',encoding='utf-8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=columns); writer.writeheader()
    for tag, count in population['tag_counts'].items():
        writer.writerow({'generation_tag':tag,'population_N':count,
                         'benchmark_N':facts['benchmark_tag_counts'][tag],'N':0,
                         'status':'NOT_EVALUATED_RUNTIME_STOP'})

timings = '\n'.join(
    f"| {r['batch_size']} | {r['elapsed_seconds']:.3f} | {r['sentences_per_second']:.4f} | {r['ms_per_sentence']:.2f} | {r['exact_output_matches']}/200 | {r['exact_label_matches']}/200 |"
    for r in facts['benchmark_batches'] if 'elapsed_seconds' in r)
inventory = '\n'.join(f"| `{tag}` | {count} | {facts['benchmark_tag_counts'][tag]} | 0 |"
                      for tag,count in population['tag_counts'].items())
protected_count = len(facts['protected_before'])
report = f'''# FILLY GEC raw single-pass TEST experiment

**STOPPED AFTER SINGLE-PASS BENCHMARK: projected full-test CPU runtime is impractical.**

Full-population quality evaluation was not started. No reduced quality evaluation was substituted. There are **200 timing rows**, **0 full-evaluation rows**, and **39/39 tags represented in the timing sample**. No TEST quality metric or ranking is available.

## Benchmark and runtime decision

Selected throughput: **{best['sentences_per_second']:.4f} dataset sentences/second**, batch size **{best['batch_size']}**, device **{facts['device']}**, precision **{facts['precision']}**. CUDA available: **{facts['cuda_available']}**. Model loading: {facts['load_seconds']:.3f} seconds. Selected timing: {best['elapsed_seconds']:.3f} seconds for 200 rows; {best['ms_per_sentence']:.2f} ms/row.

Each dataset row is counted as one input sentence for the requested throughput; production segmentation expanded these 200 rows into **{facts['model_sentence_slots']} model sentence slots**. The separate model-slot rate is {facts['model_sentence_slots']/best['elapsed_seconds']:.4f} slots/second. Batch sizes refer to model sentence slots. All timings use the same original 200 source rows, never prior outputs.

| Batch | Elapsed seconds | Dataset sentences/sec | ms/dataset sentence | Output equality vs batch 1 | Label equality vs batch 1 |
|---:|---:|---:|---:|---:|---:|
{timings}

**EXACT_SINGLE_PASS_OUTPUT_EQUIVALENCE = 100% for the selected batch**, across all 200 rows. Label equality must also be 100% to select a batch. Any non-equivalent batch is excluded. Batch 128: {facts['batch_128']}

Estimated 5,550 rows: **{duration(facts['estimated_5550_seconds'])}**.
Estimated 150,000 rows: **{duration(facts['estimated_150000_seconds'])}**.

These are linear inference estimates plus model loading. They exclude Parquet preflight, precomputed segmentation/tokenization, scoring, and report writing; complete wall time would be longer. A tag-stratified timing sample has different frequencies from TEST and is not a runtime guarantee. A four-hour practical limit was selected before benchmarking for this interactive CPU run; the estimate exceeds it. Per user instruction, inference stopped after benchmarking.

The model and pinned tokenizer were loaded once in the successful inference process. `model.eval()` and `torch.inference_mode()` are used by the existing predictor. No quantization, precision conversion, checkpoint change, threshold change, tokenizer change, or decoding change was applied. A first load attempt in the data environment failed its Transformers-version guard before inference; inference then used the existing production environment (Transformers 5.16.1, PyTorch {facts['torch_version']}).

## Exactly one pass

Authoritative service operation: `Filly/backend/app/services/gec.py::GECService.correct_once`, delegating to `_correct_sentence_parts`. The benchmark flattens its source sentence slots across rows, calls the same `service.predictor.predict` once, applies the same labels to original source sentence text, and reassembles original gaps. Each slot enters the model once per independent timing trial. Repeating timing trials on SOURCE is not correction iteration. Warm-up uses one original source slot and is excluded from timing.

`correct_iteratively` was not called. Output was never fed back to the model. There was no convergence logic or iterative punctuation analysis. All multi-pass degradation, pass-2 through pass-5 behavior, convergence, and punctuation amplification metrics are **NOT EVALUATED — single-pass experiment**.

## Direct immutable-artifact verification

- Dataset: `{facts['dataset']['path']}`.
- Dataset SHA256: `{facts['dataset']['sha256']}`.
- Checkpoint: `{facts['checkpoint']['path']}`.
- Checkpoint SHA256: `{facts['checkpoint']['sha256']}`.
- Direct population: **150,000 unique pair IDs; 124,500 errorful; 25,500 identity; 39/39 tags**.
- All rows have `synthetic_test` split and `phase10_final` dataset stage.
- Every errorful SOURCE differs from TARGET; stored paired edit spans exactly recover TARGET from SOURCE. Every identity SOURCE equals TARGET and has no correction tag. All 150,000 orientations were verified.
- Deterministic selection: SHA256 rank of seed 42, stratum and pair ID; round-robin through 39 tags until 180 errorful rows, then 20 identities. Rare tags retain available rows. Raw timing predictions preserve source strings.

Post-run checkpoint and dataset hashes match pre-run hashes. All **{protected_count} protected application, GEC source, and generator resource files** match their pre-run hashes. Existing uncommitted workspace changes were not reverted. Production model modified=NO; training performed=NO; dataset modified=NO.

## DEV scoring audit and comparability

**DEV_EVALUATOR_REUSED = NO — full TEST scoring was not run following the required runtime stop.** The authoritative functions were located and audited; no replacement F0.5 implementation was created.

`Grammar-Error-Correction/src/filly_gec/training/trainer.py::_evaluate` produced the stored raw DEV precision 0.8387920373, recall 0.8388924354, and F0.5 0.8388121150 from raw correction-logit argmax at supervised token positions. Its counts are TP=21,026, FP=4,041, FN=4,038; wrong correction labels count as both FP and FN. Gold edits outside the frozen output vocabulary remain FN. Raw training identity false-edit rate is **6.2%**, distinct from the supplied 4.74%.

The supplied DEV sentence exact match **87.16%**, identity preservation **95.26%**, and false-edit rate **4.74%** are stored by `training/hpo.py::_iterative_dev_metrics_once` after its iterative decoder, using `evaluation/streaming.py::OnlineEvaluation`. They are not measured raw one-pass DEV text results. The metadata explicitly has `iterations=5`. This is a provenance finding, not a new five-pass experiment.

The production one-pass predictor retains existing KEEP confidence 0.2 and detection threshold 0.5. These differ from raw training argmax. For a future complete evaluation, `evaluation/edit_metrics.py::correction_tag_metrics` provides compatible exact-label counting, `correction_metrics` provides text exact-match/identity preservation, and `OnlineEvaluation` provides unwanted label-edit averages. Output edit sets from `final_output_edit_counts` must be reported separately from raw token-label DEV F0.5. Matching scorer alone cannot eliminate the decoding/segmentation differences. The requested DEV table is contextual; no claim of an identical one-pass baseline is made.

| Metric | DEV supplied | TEST | Difference |
|---|---:|---|---|
| Correction F0.5 | 0.83881 | NOT EVALUATED | N/A |
| Precision | 0.83879 | NOT EVALUATED | N/A |
| Recall | 0.83889 | NOT EVALUATED | N/A |
| Sentence exact match | 87.16% | NOT EVALUATED | N/A |
| Identity preservation | 95.26% | NOT EVALUATED | N/A |
| False-edit rate | 4.74% | NOT EVALUATED | N/A |

Average unwanted edits, errorful-only correction metrics, all per-tag quality metrics, SME-priority rates, and best/worst five tags are unavailable. Timing-sample exact-match booleans remain raw trace evidence and are not aggregated into TEST quality estimates. Intended-edit and collateral-edit fields are blank because no validated locus scorer was executed.

## All-tag census and timing representation

| Generation tag | Frozen population N | Timing N | Full evaluation N |
|---|---:|---:|---:|
{inventory}

Identity population N=25,500; timing N=20; full evaluation N=0. The per-tag CSV has 39 rows, N=0, blank quality metrics, and explicit NOT_EVALUATED_RUNTIME_STOP status.

## Outputs and reviews

Reproduction from the workspace root (preparation environment supplies PyArrow; inference environment supplies pinned Transformers):

```powershell
& Grammar-Error-Correction/.venv/Scripts/python.exe -B Filly/scripts/evaluation/single_pass_test_eval.py --prepare-only
& Filly/backend/.venv/Scripts/python.exe -B Filly/scripts/evaluation/single_pass_test_eval.py --prepared
& Grammar-Error-Correction/.venv/Scripts/python.exe -B Filly/scripts/evaluation/report_single_pass_benchmark.py
```

See [timing facts](GEC_SINGLE_PASS_BENCHMARK.json), [raw timing predictions](GEC_SINGLE_PASS_PREDICTIONS.csv), [all-tag unrun metrics](GEC_SINGLE_PASS_ALL_TAG_METRICS.csv), [SME focus](GEC_SINGLE_PASS_SME_FOCUS.md), [methodology review](GEC_SINGLE_PASS_METHODOLOGY_REVIEW.md), and [reproducibility review](GEC_SINGLE_PASS_REPRODUCIBILITY_REVIEW.md).

The raw predictions file contains 200 BENCHMARK_ONLY rows, not 150,000 population predictions. It has no pass_2 through pass_5 columns. Five-pass evaluation=NOT RUN. No evaluation beyond this benchmark was performed.
'''
(OUT/'GEC_SINGLE_PASS_TEST_EVALUATION.md').write_text(report,encoding='utf-8')

focus = '''# FILLY single-pass SME-priority analysis

**NOT EVALUATED — stopped after the required runtime benchmark.**

SME judgments motivated which categories to inspect; they were never used as model labels, relabeling rules, or exclusion criteria. No quality metrics are inferred from the 200 timing rows.

| Priority | Generation tags | Diagnostic status |
|---|---|---|
| Pronoun | `$REPLACE_siya`, `$REPLACE_niya`, `$REPLACE_sila`, `$REPLACE_nila` | Each represented independently in census and benchmark; exact match, intended correction, unchanged, wrong pronoun and collateral-edit population counts unavailable. |
| Capitalization | `$TRANSFORM_CASE_CAPITAL`, `$TRANSFORM_CASE_LOWER` | Both represented; separate sentence-initial/internal diagnostics not run. |
| Missing word | `$APPEND_t1` | Represented; expected word/location must be derived from actual SOURCE/TARGET diff, not SME prose. Restored-word/location, wrong word/location and no-insertion counts not run. |
| Morphology | `$TRANSFORM_VERB_BASE`, `$TRANSFORM_VERB_COMPACT`, `$TRANSFORM_VERB_COMPOBJ`, `$TRANSFORM_VERB_CONTACT`, `$TRANSFORM_VERB_CONTOBJ`, `$TRANSFORM_VERB_INCACT`, `$TRANSFORM_VERB_INCOBJ`, `$TRANSFORM_VERB_RECCOMP` | All eight represented separately. Intended morphology correction, wrong morphology and collateral edits not run. No examples excluded or relabeled. |

No intended-edit or collateral-edit scorer was validated in this bounded experiment, so those raw prediction fields are blank. Per-tag quality N=0 describes unrun population evaluation, not zero model accuracy. Best/worst rankings are unavailable.

All iterative metrics: **NOT EVALUATED — single-pass experiment**.

See [benchmark, runtime decision and DEV provenance](GEC_SINGLE_PASS_TEST_EVALUATION.md) and [all-tag census](GEC_SINGLE_PASS_ALL_TAG_METRICS.csv).
'''
(OUT/'GEC_SINGLE_PASS_SME_FOCUS.md').write_text(focus,encoding='utf-8')
facts['prediction_count'] = len(predictions)
facts['metric_tag_rows'] = 39
facts['prediction_sha256'] = hashlib.sha256((OUT/'GEC_SINGLE_PASS_PREDICTIONS.csv').read_bytes()).hexdigest()
(OUT/'GEC_SINGLE_PASS_BENCHMARK.json').write_text(json.dumps(facts,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
print('Created four requested reports; 200 timing predictions; population metrics intentionally unavailable.')
