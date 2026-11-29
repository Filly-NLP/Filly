"""Create reviewable reports from scored one-pass traces, without inference."""
import csv
from pathlib import Path
from collections import Counter,defaultdict
from score_stratified_single_pass import OUT,FACTS,load_json,write_json,tag_summary,census

def fmt(value):
    if value is None: return 'UNAVAILABLE'
    if isinstance(value,bool): return str(value)
    if isinstance(value,float): return f'{value:.6f}'
    return str(value).replace('|','\\|').replace('\n',' ')

def percent(value): return 'UNAVAILABLE' if value is None else f'{value*100:.2f}%'

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join('---' for _ in headers)+' |']+
                     ['| '+' | '.join(fmt(x) for x in row)+' |' for row in rows])

def sample_examples(rows,limit=2):
    failures=sorted((r for r in rows if not r['exact_match']),key=lambda r:r['pair_id'])[:limit]
    if not failures: return 'No failed sentence in this selected stratum.\n'
    text=[]
    for row in failures:
        text.extend([f"- Pair `{row['pair_id']}`; {row['diagnostic_status']}; intended={row['intended_edit_corrected']}; collateral={row['collateral_edit']}",
            f"  - SOURCE: {row['source_text']}",f"  - TARGET: {row['target_text']}",
            f"  - OUTPUT: {row['output'] if row['output'] is not None else 'UNAVAILABLE — decoder error: '+row['output_error']}"])
    return '\n'.join(text)+'\n'

def main():
    facts=load_json(FACTS); assert facts['status']=='SCORED'
    metrics=load_json(OUT/'GEC_SINGLE_PASS_STRATIFIED_METRICS.json')
    rows=load_json(OUT/'GEC_SINGLE_PASS_STRATIFIED_SCORED_ROWS.json')
    grouped=defaultdict(list)
    for row in rows: grouped[row['_stratum']].append(row)
    summaries={tag:tag_summary(tag,grouped[tag],n) for tag,n in facts['population']['tag_counts'].items()}
    counts=facts['sampling_group_counts']; ids=metrics['identity']
    primary=metrics['stratified']; weighted=metrics['population_weighted']; head=metrics['raw_argmax_head_population_weighted']
    best=sorted(summaries.values(),key=lambda r:(-r['exact_match_rate'],-r['f0_5'],r['generation_tag']))[:5]
    worst=sorted(summaries.values(),key=lambda r:(r['exact_match_rate'],r['f0_5'],r['generation_tag']))[:5]
    facts['best_5_tags']=[r['generation_tag'] for r in best]
    facts['worst_5_tags']=[r['generation_tag'] for r in worst]
    write_json(FACTS,facts)
    shortfall=table(['Tag','Requested','Population','Selected','Shortfall'],[
        [tag,facts['quotas'][tag],facts['population']['tag_counts'][tag],facts['sample_tag_counts'][tag],short]
        for tag,short in facts['shortfalls'].items()])
    alltags=table(['Tag','N','Exact','Exact rate','Intended / scored N','Unchanged','Wrong sentence correction','Collateral / scored N','P','R','F0.5'],[
        [tag,s['N'],s['exact_match_count'],percent(s['exact_match_rate']),
         f"{s['intended_error_correct_count']}/{s['intended_edit_scored_N']}",s['unchanged_count'],s['wrong_correction_count'],
         f"{s['collateral_edit_count']}/{s['collateral_edit_scored_N']}",s['precision'],s['recall'],s['f0_5']]
        for tag,s in summaries.items()])
    prf=table(['Scope / scorer','TP','FP','FN','Precision','Recall','F0.5'],[
        ['STRATIFIED DIAGNOSTIC SCORE — decoded exact labels',primary['tp'],primary['fp'],primary['fn'],primary['precision'],primary['recall'],primary['f0_5']],
        ['POPULATION-WEIGHTED TEST ESTIMATE — decoded exact labels',weighted['tp'],weighted['fp'],weighted['fn'],weighted['precision'],weighted['recall'],weighted['f0_5']],
        ['Population-weighted raw argmax head — same forwards',head['tp'],head['fp'],head['fn'],head['precision'],head['recall'],head['f0_5']]])
    errorful=metrics['errorful_stratified']; errorful_w=metrics['errorful_population_weighted']
    devtable=table(['Metric','DEV raw single pass','TEST diagnostic','Weighted TEST estimate','Weighted difference'],[
        ['Decoded label precision','0.83879',primary['precision'],weighted['precision'],weighted['precision']-0.83879],
        ['Decoded label recall','0.83889',primary['recall'],weighted['recall'],weighted['recall']-0.83889],
        ['Decoded label F0.5','0.83881',primary['f0_5'],weighted['f0_5'],metrics['weighted_decoded_vs_dev_difference']],
        ['Raw head F0.5 — supplementary','0.83881',metrics['raw_argmax_head_stratified']['f0_5'],head['f0_5'],metrics['weighted_raw_head_vs_dev_difference']],
        ['Sentence exact match','NOT ESTABLISHED FOR SINGLE PASS',percent(metrics['sentence_exact_match']),percent(metrics['population_weighted_sentence_exact_match']),'N/A'],
        ['Identity preservation','NOT ESTABLISHED FOR SINGLE PASS',percent(ids['preservation_rate']),percent(ids['preservation_rate']),'N/A'],
        ['Identity false-edit rate','NOT ESTABLISHED FOR SINGLE PASS',percent(ids['false_edit_rate']),percent(ids['false_edit_rate']),'N/A']])
    ranking=lambda group: table(['Tag','Exact match','N','Label F0.5'],[[r['generation_tag'],percent(r['exact_match_rate']),r['N'],r['f0_5']] for r in group])
    report=f'''# FILLY GEC held-out raw single-pass stratified evaluation

**Evaluation complete: {len(rows):,} rows, all 39 error tags, one pass only.** This is a **STRATIFIED DIAGNOSTIC SCORE**, plus a **POPULATION-WEIGHTED TEST ESTIMATE**. Neither is an observed full-150,000-row score.

## Population, quotas and frozen sample

Direct frozen population: 150,000 unique rows = 124,500 errorful + 25,500 identity; 39/39 tags. Every errorful SOURCE differs from TARGET and paired stored spans recover TARGET exactly. All identity SOURCE equals TARGET. Sampling used no output, success, SME answer, quality, difficulty, or morphology plausibility filter.

Seed **42**. Stable SHA256 ranking of `42`, stratum and pair ID (NUL separators) selects the lowest ranks independently per tag. Requested quotas: 150 for 15 priority tags, 75 for 24 other tags, 1,500 identities. Actual: **{counts['priority']} priority + {counts['other_errorful']} other errorful + {counts['identity']} identity = {len(rows)}**. Shortfall: **353**, entirely due to rare-tag population support. No tag substitution or duplicate sampling occurred.

{shortfall}

Manifest saved and hashed before model loading/inference: **`{facts['manifest_sha256']}`**. It contains all requested identifier, source, target, group, population count, and seed fields. [Manifest](GEC_SINGLE_PASS_SAMPLE_MANIFEST.csv).

## Runtime and inference

CPU FP32; batch size **8 model sentence slots**; original-source rows expand to **{facts['model_sentence_slots']} slots**, with {facts['rows_with_multiple_slots']} multi-slot rows. One model/tokenizer load. Model eval mode and `torch.inference_mode()` verified by the observer during every model forward. Pinned tokenizer/weights and decoding remain unchanged: KEEP confidence 0.2, minimum error probability 0.5. No batching investigation was repeated.

Preparation: {facts['preparation_seconds']:.3f}s. Model load: {facts['model_load_seconds']:.3f}s. Inference with raw-head observation and progress logging: **{facts['inference_seconds']:.3f}s ({facts['inference_seconds']/60:.2f} min)**. Inference-stage walltime including load/preprocessing/trace/postchecks: {facts['inference_stage_seconds']:.3f}s. Offline scoring: {facts['offline_scoring_seconds']:.3f}s. **Actual elapsed evaluation walltime: {facts['actual_wall_seconds']:.3f}s ({facts['actual_wall_seconds']/60:.2f} min)** from preparation start through scoring completion, including intervals between phase launches. Actual compute phase sum: {facts['actual_compute_wall_seconds']:.3f}s. Final report composition and independent reviewer work are outside these durations.

Measured inference throughput: **{len(rows)/facts['inference_seconds']:.4f} input dataset sentences/second**; {facts['model_sentence_slots']/facts['inference_seconds']:.4f} model slots/second. Compute-wall throughput: {len(rows)/facts['actual_compute_wall_seconds']:.4f} rows/second. This run's timing includes the observer, an extra tokenizer-only word-ID mapping call, and progress writes, so it need not exactly reproduce the benchmark rate.

Each original source slot is predicted exactly once. The decoder is the verified lower-level `GECService.correct_once` path: segment original SOURCE, predict labels, apply to original sentence text, reassemble original gaps. Outputs are never model inputs. The read-only forward hook returns None and only records raw correction-logit argmax from the same forward; those raw labels are not used to alter the production OUTPUT. The hook is removed in `finally`.

Output-application errors: **{metrics['output_errors']}**. Errors retain all emitted labels and score as unsuccessful sentence outputs; no fallback output is fabricated and no row is removed from primary label metrics. Text/edit-set supplementary scores apply only to {metrics['successful_output_rows']} valid-output rows, representing {metrics['successful_output_population_fraction']*100:.4f}% of population weight. Identity preservation includes errors as failures; false-edit rate is its complement, with actual unwanted changes and output failures separately recorded.

## Authoritative scoring and weighting

**DEV_EVALUATOR_REUSED = NO — the exact trainer `_evaluate` function was not invoked. AUTHORITATIVE_CORRECTION_SCORER_REUSED = YES; DEV-compatible gold and exact-label counting semantics are reused.** The trainer function requires a model, labeled DataLoader and accelerator and performs new forwards with raw argmax; invoking it after the required production pass would run another inference evaluation. Instead, saved decoded and same-forward raw-head labels are scored by the existing authoritative correction-label function, with the same TP/FP/FN rules and no new F0.5 implementation. `tagging/edits.py::preprocess_records` and exact raw-text roundtrip derive gold executable labels from SOURCE/TARGET for all {facts['gold_label_admitted']} rows, with no quarantine. The physical `phase10_final` stage is mapped to Stage3 only in the in-memory consumer adapter. Production and gold correction-token strings are checked equal for every row.

`evaluation/edit_metrics.py::correction_tag_metrics` supplies TP/FP/FN and precision/recall/F0.5. As in Stage3 trainer `_evaluate`, wrong correction labels count as both FP and FN; KEEP/KEEP does not inflate edit scores. Gold vocabulary-external labels remain FN (**{metrics['gold_oov_edit_count']} such gold edits**), rather than being dropped. Vocabulary evidence is hash-matched to the service's validated checkpoint vocabulary hash. `correction_metrics` is reused for exact match and identity behavior on valid outputs; full-row sentence exact match additionally counts decoder failures as incorrect. Average unwanted edits is the count of nonKEEP decoded labels per identity sentence, consistent with `OnlineEvaluation`.

For stratum h, row weight is **W_h = population_N_h / actual_sample_N_h**. Tags sampled in full have W_h=1; identities have W_h=25,500/1,500=17. Weighted TP = sum_h W_h TP_h, likewise FP and FN. Weighted precision=TP/(TP+FP), recall=TP/(TP+FN), and F0.5 is derived by the repository scorer from these totals. Tag F0.5 values are never averaged. Weights sum to **{metrics['population_weight_sum']:.6f}**, reconciling to 150,000. Identity false-positive label edits are included in aggregate precision.

{prf}

Errorful-only decoded label score: P={errorful['precision']:.6f}, R={errorful['recall']:.6f}, F0.5={errorful['f0_5']:.6f}; weighted errorful-only P={errorful_w['precision']:.6f}, R={errorful_w['recall']:.6f}, F0.5={errorful_w['f0_5']:.6f}. These separate correction from identity effects.

Sentence exact match: **{metrics['sentence_exact_match_count']}/{len(rows)} = {percent(metrics['sentence_exact_match'])}** (diagnostic), population-weighted estimate **{percent(metrics['population_weighted_sentence_exact_match'])}**. Identity preservation: **{ids['preserved']}/{ids['N']} = {percent(ids['preservation_rate'])}**. Identity false-edit rate: **{percent(ids['false_edit_rate'])}**; actual unnecessary-change rate {percent(ids['unnecessary_change_rate'])}; output-error rate {percent(ids['output_error_rate'])}. Average unwanted decoded label edits/identity sentence: **{ids['average_unwanted_edits']:.6f}** ({ids['unwanted_label_edits']} label edits).

Supplementary authoritative source-relative output-edit-set scores (valid outputs only): stratified F0.5={metrics['output_edit_stratified']['f0_5']:.6f}; weighted F0.5={metrics['output_edit_population_weighted']['f0_5']:.6f}. These use the repository's deterministic alignment/tie-break convention even where a locus is ambiguous; they are operational edit-set scores, not validated intended-locus diagnostics. They score textual edits, not exact correction labels, and must not be substituted for trainer raw-label DEV F0.5.

## DEV comparison and limits

The confirmed DEV P/R/F0.5 are raw correction-logit argmax token metrics. The primary TEST score uses the same exact-label counting rules, but the verified production decoder applies KEEP confidence and detection gating. Its difference from DEV is contextual rather than a matched-decoder generalization measurement. The supplementary raw-head TEST score removes that decoding difference without another forward, but still uses production sentence segmentation (including {facts['rows_with_multiple_slots']} split rows) and CPU FP32; it is not asserted to reproduce DEV's full input/runtime policy. The checkpoint records 50,400 Stage3 DEV rows and 25,500 identity rows, implying 24,900 errorful; TEST has 124,500 errorful and 25,500 identity. This differing identity/errorful mix also affects aggregate precision, because the trainer includes identity false positives. Both TEST aggregates are sample estimates with deliberate oversampling; no significance claim is made for an observed difference.

The previous 87.16% exact match, 95.26% preservation and 4.74% false-edit values came from iterative DEV evaluation. They are not used as raw text/identity baselines. The trainer has a token-label identity false-edit diagnostic, but it is not an established raw output-text preservation baseline.

{devtable}

## Intended repair, wrong correction and collateral edits

SME judgments only motivated extra tag coverage; they were never labels or exclusion criteria. Reference correctness is SOURCE/TARGET based.

Exact TARGET guarantees intended repair and no collateral edits. Unchanged SOURCE guarantees no intended repair and no collateral edits. For other outputs, intended repair requires all gold source-relative token edits to occur in the predicted edit multiset, and both gold and prediction must have **exactly one optimal Levenshtein alignment path**. Ambiguous repeated-token paths or token-invisible spacing changes leave intended/collateral fields unavailable. Explicit per-tag scored and unavailable denominators prevent fabricated operation-locus results.

Collateral counts are extra operations outside gold operation loci; insertion boundaries (with insertion ordinal) are distinct from source-token loci. Incorrect operations at the intended source-token locus are wrong corrections, not collateral. This is an operational source-relative definition, not a grammaticality judgment. Wrong sentence correction means changed output unequal to TARGET; it can include an intended repair accompanied by collateral edits. Output errors are separate from changed wrong sentences. CSV `collateral_edit_count` counts sentences with at least one collateral edit; predictions also retain the number of collateral operations.

{alltags}

## Best and worst five tags

Ranked by selected-sample sentence exact-match rate, then exact-label F0.5, then tag name. Small-N rare tags are included as requested; N=1 or N=3 rates are not evidence of robust performance or significant differences.

Best five:

{ranking(best)}

Worst five:

{ranking(worst)}

## Reproducibility, reviews and outputs

Methodology review: **{facts.get('reviews',{}).get('methodology','PENDING')}**. Reproducibility review: **{facts.get('reviews',{}).get('reproducibility','PENDING')}**. Reviews apply to this bounded stratified experiment and its population estimate, with the stated DEV-comparison limits.

Dataset SHA256: `{facts['dataset']['sha256']}`. Checkpoint SHA256: `{facts['checkpoint']['sha256']}`. Both directly verified before and after inference. Protected application/GEC source/generator resources: **{len(facts['protected_before'])} files**, all unchanged. Manifest and prepared-row hashes checked before inference; trace hash before scoring; predictions and metrics CSV hashes are in [run facts](GEC_SINGLE_PASS_STRATIFIED_FACTS.json).

Run from the workspace root:

```powershell
& Grammar-Error-Correction/.venv/Scripts/python.exe -B Filly/scripts/evaluation/stratified_single_pass.py prepare
& Filly/backend/.venv/Scripts/python.exe -B Filly/scripts/evaluation/stratified_single_pass.py infer
& Grammar-Error-Correction/.venv/Scripts/python.exe -B Filly/scripts/evaluation/score_stratified_single_pass.py
& Grammar-Error-Correction/.venv/Scripts/python.exe -B Filly/scripts/evaluation/report_stratified_single_pass.py
```

The inference script refuses to overwrite an existing trace, preventing accidental silent reruns. Preserve/version prior artifacts before a deliberate repeat. Original benchmark artifacts, including 200-row predictions, are preserved in `gec_single_pass_benchmark_archive`; the requested canonical predictions/metrics/SME files now describe this authorized stratified evaluation.

Outputs: [sample manifest](GEC_SINGLE_PASS_SAMPLE_MANIFEST.csv), [raw predictions](GEC_SINGLE_PASS_PREDICTIONS.csv), [39-tag metrics](GEC_SINGLE_PASS_ALL_TAG_METRICS.csv), [SME diagnostics](GEC_SINGLE_PASS_SME_FOCUS.md), [methodology review](GEC_SINGLE_PASS_STRATIFIED_METHODOLOGY_REVIEW.md), [reproducibility review](GEC_SINGLE_PASS_STRATIFIED_REPRODUCIBILITY_REVIEW.md).

**Five-pass evaluation: NOT RUN. All multi-pass metrics: NOT EVALUATED — single-pass experiment. Production model modified: NO. Training performed: NO. Dataset modified: NO.**
'''
    (OUT/'GEC_SINGLE_PASS_FINAL_EVALUATION.md').write_text(report,encoding='utf-8')
    focus=['# FILLY raw single-pass SME-focus diagnostics',
           '\nSME judgments motivated the 150-row priority quotas only; correctness is measured against the frozen TARGET. All tables describe the selected diagnostic sample, with no excluded or relabeled morphology examples.\n',
           'Intended/collateral rates use their explicit scorable denominators. Ambiguous edit paths are unavailable; exact TARGET and unchanged SOURCE are directly decidable. See the [methodology and weighting report](GEC_SINGLE_PASS_FINAL_EVALUATION.md).\n']
    pronouns=['$REPLACE_siya','$REPLACE_niya','$REPLACE_sila','$REPLACE_nila']
    casing=['$TRANSFORM_CASE_CAPITAL','$TRANSFORM_CASE_LOWER']
    morph=[t for t in summaries if t.startswith('$TRANSFORM_VERB_')]
    focus.extend(['## Pronoun — each generation tag independently\n',table(
        ['Tag','N','Exact','Intended / scored','Unchanged','Wrong pronoun / scored','Collateral / scored'],[
        [tag,summaries[tag]['N'],percent(summaries[tag]['exact_match_rate']),
         f"{summaries[tag]['intended_error_correct_count']}/{summaries[tag]['intended_edit_scored_N']}",
         summaries[tag]['unchanged_count'],f"{summaries[tag]['wrong_pronoun_count']}/{summaries[tag]['wrong_pronoun_scored_N']}",
         f"{summaries[tag]['collateral_edit_count']}/{summaries[tag]['collateral_edit_scored_N']}"] for tag in pronouns]),
         '\nWrong pronoun means an unambiguous substitution at the gold pronoun locus to a different recognized pronoun surface. Unchanged, deletion, and other non-pronoun wrong replacements are distinct failures; they are not automatically counted as wrong pronouns. Generation tags name the dataset stratum, not an SME correctness label.\n'])
    focus.extend(['## Capitalization — separate tags and source positions\n',table(
        ['Tag','Position','N','Exact rate','Intended / scored','Unchanged','Collateral / scored'],[
        [tag,position,len(group),percent(sum(r['exact_match'] for r in group)/len(group)) if group else None,
         f"{sum(r['intended_edit_corrected'] is True for r in group)}/{sum(r['intended_edit_corrected'] is not None for r in group)}",
         sum(r['unchanged'] for r in group),f"{sum(r['collateral_edit'] is True for r in group)}/{sum(r['collateral_edit'] is not None for r in group)}"]
        for tag in casing for position in ['sentence-initial','internal/non-initial','']
        if (group:=[r for r in grouped[tag] if r['casing_position']==position])]),
        '\nSentence-initial means the first alphabetic token in a production-segmented source sentence; quotation punctuation may precede it. Casing position is determined from gold label slots and original source offsets. Tag names are retained without reversing or relabeling their generation direction.\n'])
    missing=summaries['$APPEND_t1']; mr=grouped['$APPEND_t1']
    focus.extend(['## Missing word — actual SOURCE/TARGET restoration\n',
        f"N={missing['N']}; exact match={missing['exact_match_count']} ({percent(missing['exact_match_rate'])}); intended repair={missing['intended_error_correct_count']}/{missing['intended_edit_scored_N']}; unchanged={missing['unchanged_count']}.\n",
        table(['Diagnostic','Count','Scored N'],[[name,missing[name+'_count'],missing[name+'_scored_N']]
            for name in ['exact_word_restored','correct_position','wrong_word','wrong_position','no_insertion']]),
        '\nThe expected word comes from the actual SOURCE→TARGET token insertion. Insertion location is a zero-based boundary in original SOURCE tokens (0=before token 0; k=before source token k; n=after the last token). It must have a unique gold alignment; no SME prose or generation-operation description supplies the answer. Correct-position counts any inserted word at that boundary; exact-word-restored counts the expected word inserted anywhere. Wrong-word counts a non-reference insertion at the expected boundary; wrong-position counts the reference word inserted at another boundary. These can overlap when multiple insertions occur. Intended repair requires the exact gold source-relative edit, including its ordinal. No-insertion means no source-relative token insertion. Ambiguous paths are excluded from these locus counters and reported through scored N.\n',
        table(['Expected word from diff','Selected rows'],sorted(Counter(r['expected_missing_word'] or 'UNAVAILABLE' for r in mr).items())),
        '\nExpected-word and expected-boundary values are retained per row in raw predictions.\n'])
    focus.extend(['## Morphology — all eight authoritative tags\n',table(
        ['Tag','N','Exact','Intended / scored','Unchanged','Wrong morphology surface / scored','Collateral / scored'],[
        [tag,summaries[tag]['N'],percent(summaries[tag]['exact_match_rate']),
         f"{summaries[tag]['intended_error_correct_count']}/{summaries[tag]['intended_edit_scored_N']}",summaries[tag]['unchanged_count'],
         f"{summaries[tag]['wrong_morphology_count']}/{summaries[tag]['wrong_morphology_scored_N']}",
         f"{summaries[tag]['collateral_edit_count']}/{summaries[tag]['collateral_edit_scored_N']}"] for tag in morph]),
        '\nWrong morphology surface is an unambiguous substitution at a gold morphology replacement locus to a non-reference surface. It is an operational reference mismatch, not a new linguistic judgment that the surface itself is implausible. Other operation types and ambiguous loci remain separately unscored for this submetric. No tag is collapsed into a single morphology result and no SME objection changes the gold label.\n'])
    focus.append('## Deterministic illustrative failures\n\nAt most two non-exact outputs per priority tag, selected by ascending pair ID after evaluation. This selects illustrations only; it never changes the evaluated sample or metric denominators.\n')
    for tag in pronouns+casing+['$APPEND_t1']+morph:
        focus.extend([f'### `{tag}`\n',sample_examples(grouped[tag])])
    focus.append('\nFive-pass evaluation: **NOT RUN**. All iterative diagnostics: **NOT EVALUATED — single-pass experiment**.\n')
    (OUT/'GEC_SINGLE_PASS_SME_FOCUS.md').write_text('\n'.join(focus),encoding='utf-8')
    print('Final evaluation and SME-focus reports written.')

if __name__=='__main__': main()
