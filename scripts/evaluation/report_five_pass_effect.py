"""Report the completed fixed-layout five-pass experiment; no model calls."""
from collections import Counter,defaultdict
from pathlib import Path
from five_pass_effect import OUT,FACTS,load_json,write_json
from report_stratified_single_pass import table,percent,fmt

def example(row):
    return '\n'.join([f"Pair `{row['pair_id']}`; tag `{row['_stratum']}`",
        f"- TARGET: {row['target_text']}"]+[f"- P{p}: {row[f'pass_{p}']}" for p in range(6)])

def main():
    facts=load_json(FACTS);assert facts['status']=='SCORED'
    summary=load_json(OUT/'GEC_FIVE_PASS_METRICS.json')
    rows=load_json(OUT/'GEC_FIVE_PASS_SCORED_ROWS.json')
    passes=summary['pass_metrics'];transitions=summary['transitions'];tags=summary['tag_metrics']
    grouped=defaultdict(list)
    for row in rows:grouped[row['_stratum']].append(row)
    headers=['Metric']+[f'Pass {p}' for p in range(1,6)]
    main_table=table(headers,[
        ['Weighted Precision']+[p['weighted']['precision'] for p in passes],
        ['Weighted Recall']+[p['weighted']['recall'] for p in passes],
        ['Weighted F0.5']+[p['weighted']['f0_5'] for p in passes],
        ['Sentence Exact Match']+[percent(p['exact_rate']) for p in passes],
        ['Identity Preservation']+[percent(p['identity_preservation_rate']) for p in passes],
        ['Identity False-Edit Rate']+[percent(p['identity_false_edit_rate']) for p in passes]])
    delta_rows=[[t['transition'],t['delta_precision'],t['delta_recall'],t['delta_f0_5'],
                 f"{t['delta_exact_rate']*100:+.4f} pp",f"{t['delta_identity_preservation']*100:+.4f} pp"] for t in transitions]
    delta_rows.append(['P1->P5']+[passes[4]['weighted'][key]-passes[0]['weighted'][key] for key in ['precision','recall','f0_5']]+[
        f"{(passes[4]['exact_rate']-passes[0]['exact_rate'])*100:+.4f} pp",
        f"{(passes[4]['identity_preservation_rate']-passes[0]['identity_preservation_rate'])*100:+.4f} pp"])
    deltas=table(['Transition','Delta Precision','Delta Recall','Delta F0.5','Delta Exact Match','Delta Identity Preservation'],delta_rows)
    counts=table(['Added pass','Newly corrected','Newly broken','Net exact gain'],[
        [t['added_pass'],t['newly_corrected'],t['newly_broken'],t['net_exact_gain']] for t in transitions])
    distribution=table(['First exact pass','Errorful rows','Percent of 3,697'],[
        [p,summary['first_correct_errorful'].get(str(p),0),percent(summary['first_correct_errorful'].get(str(p),0)/3697)]
        for p in [1,2,3,4,5,'NEVER']])
    stability=table(['Scope','Ever exact','Stable correction','Later regression','Recovered after regression'],[
        [scope,s['ever_correct'],s['stable_corrections'],s['later_regressions'],s['recovered_after_regression']]
        for scope,s in [('All 5,197 rows',summary['stability_all']),('Errorful 3,697 rows',summary['stability_errorful'])]])
    convergence=table(['Earliest observed stable pass','Rows','Percent'],[
        [p,summary['convergence'].get(str(p),0),percent(summary['convergence'].get(str(p),0)/5197)]
        for p in [1,2,3,4,'STILL_CHANGING_AT_P5','UNAVAILABLE_OUTPUT_ERROR']])
    transitions_table=table(['Transition','Improved','Regressed','Stayed correct','Stayed incorrect','Changed but not exact','Output errors'],[
        [t['transition']]+[f"{t[k]} ({percent(t[k+'_rate'])})" for k in ['IMPROVED','REGRESSED','STAYED_CORRECT','STAYED_INCORRECT','changed_but_not_exact','OUTPUT_ERROR']]
        for t in transitions])
    identity_table=table(['Pass','Preserved / 1500','Preservation','False-edit','Newly damaged','Recovered','Unwanted edits vs SOURCE / sentence','This-pass nonKEEP labels / sentence'],[
        [p['pass'],p['identity_preserved'],percent(p['identity_preservation_rate']),percent(p['identity_false_edit_rate']),
         p['newly_damaged_identity'],p['recovered_identity'],p['identity_average_cumulative_unwanted_edits'],p['identity_average_pass_label_edits']] for p in passes])
    tag_table=table(['Tag','N','P1 exact','P2 exact','P3 exact','P4 exact','P5 exact','Best pass','P5-P1','Later improved','P1-correct later broken'],[
        [t['generation_tag'],str(t['N'])+(' SMALL N' if t['small_N_warning'] else '')]+[
            f"{t[f'pass{p}_exact']} ({percent(t[f'pass{p}_exact_rate'])})" for p in range(1,6)]+[
            t['best_pass'],f"{t['pass5_minus_pass1_count']:+d} ({t['pass5_minus_pass1']*100:+.2f} pp)",
            t['improved_after_pass1_count'],t['regressed_after_pass1_count']] for t in tags])
    edits=table(['Added pass','Changed','Unchanged','Introduced token edits','Edits / sentence','Useful reference edits','Non-reference edits','Collateral / unique locus N'],[
        [t['added_pass'],t['sentences_changed'],t['sentences_unchanged'],t['total_edits_introduced'],t['average_edits_per_sentence'],
         t['useful_reference_edits'],t['nonreference_edits'],f"{t['collateral_operations_unique_alignment']}/{t['collateral_scored_N']}"] for t in transitions])
    stratified=table(headers,[['Precision']+[p['stratified']['precision'] for p in passes],
        ['Recall']+[p['stratified']['recall'] for p in passes],['F0.5']+[p['stratified']['f0_5'] for p in passes],
        ['Weighted sentence exact']+[percent(p['weighted_exact_rate']) for p in passes],
        ['Valid-output N']+[p['weighted']['scored_N'] for p in passes],
        ['Represented population weight']+[p['weighted']['represented_population_weight'] for p in passes]])
    recommendations=summary['best_weighted_f0_5_pass']
    summary['recommended_pass_count']=recommendations
    p1,p5=passes[0],passes[4]
    summary['net_p1_p5_exact_gain']=p5['exact_count']-p1['exact_count']
    summary['p5_minus_p1_weighted_f0_5']=p5['weighted']['f0_5']-p1['weighted']['f0_5']
    direction='improves' if summary['p5_minus_p1_weighted_f0_5']>0 else ('degrades' if summary['p5_minus_p1_weighted_f0_5']<0 else 'does not change')
    summary['interpretation']=f"P5 {direction} weighted output-edit F0.5 relative to P1; the highest observed weighted F0.5 occurs at P{recommendations}."
    priority_groups={'Pronouns':['$REPLACE_siya','$REPLACE_niya','$REPLACE_sila','$REPLACE_nila'],
        'Capitalization':['$TRANSFORM_CASE_CAPITAL','$TRANSFORM_CASE_LOWER'],
        'Missing word':['$APPEND_t1'],
        'Morphology':[t['generation_tag'] for t in tags if t['generation_tag'].startswith('$TRANSFORM_VERB_')]}
    summary['priority_group_exact_counts']={group:[sum(r[f'pass{p}_exact'] for tag in members for r in grouped[tag])
        for p in range(1,6)] for group,members in priority_groups.items()}
    summary['priority_group_N']={group:sum(len(grouped[tag]) for tag in members) for group,members in priority_groups.items()}
    write_json(OUT/'GEC_FIVE_PASS_METRICS.json',summary)
    # The report adds only interpretation fields, so rebind this JSON hash explicitly.
    from five_pass_effect import census
    facts['output_hashes']['GEC_FIVE_PASS_METRICS.json']=census.sha256_file(OUT/'GEC_FIVE_PASS_METRICS.json')
    write_json(FACTS,facts)
    amplification_table=table(['First amplification pass','Rows'],sorted(summary['amplification_first_pass'].items()))
    affected=table(['Generation tag','Amplification rows'],sorted(summary['amplification_by_tag'].items()))
    benchmark=table(['Pass','100-row seconds','Rows/sec','Model slots'],[
        [p,item['elapsed_seconds'],item['rows_per_second'],item['slots']] for p,item in facts['benchmark'].items()])
    amplification_examples=sorted((r for r in rows if r['punctuation_amplification']),key=lambda r:(-r['maximum_punctuation_gain'],r['pair_id']))[:5]
    amplified_examples='\n\n'.join(example(r) for r in amplification_examples) or 'No detected amplification.'
    report=f'''# FILLY five-pass iterative effect analysis

**Same 5,197 held-out diagnostic rows; same checkpoint and decoder; original sentence layout preserved; P1 {'reused' if facts['existing_pass1_reused'] else 'recomputed for every row'}.** This reports iteration evidence only. Production configuration has not been changed.

## Common metric basis and main result

All pass precision/recall/F0.5 below use the authoritative **original-SOURCE-relative output-edit-set scorer**. Weighted P1 is **{p1['weighted']['f0_5']:.6f}** (stratified {p1['stratified']['f0_5']:.6f}). The earlier **{summary['legacy_p1_label_weighted_f0_5']:.6f}** primary score counted emitted correction labels on original P1 input positions; later input positions change, so it is reference-only. It is not used in any iteration delta. {'Common P1 TP/FP/FN and P/R/F0.5 are verified against the previous saved supplementary output-edit scores.' if facts['existing_pass1_reused'] else 'P1 was fully recomputed after parity failure; this run uses the recomputed common baseline rather than assuming prior metric equality.'}

{main_table}

**Most important deltas** (exact-match and identity changes are percentage points):

{deltas}

{counts}

{summary['interpretation']} P1-to-P5 exact gain={summary['net_p1_p5_exact_gain']:+d} sentences; weighted F0.5 difference={summary['p5_minus_p1_weighted_f0_5']:+.6f}. Best exact-match pass=P{summary['best_exact_match_pass']}; best identity-preservation pass=P{summary['best_identity_preservation_pass']}. Earliest pass wins exact ties. Analytical recommended fixed pass count: **{recommendations}**, prioritizing observed weighted F0.5 while showing exact-match, identity and amplification costs. This is an estimate from the deliberately stratified sample, not a full-TEST population score or evidence that an observed difference is statistically significant.

## Same-sample and pass-1 verification

**SAME_SAMPLE_AS_SINGLE_PASS=YES.** The existing manifest was reused without sampling or modification. It contains 5,197 unique IDs, 2,250 priority + 1,447 other errorful + 1,500 identity, and all 39 tags. Every manifest SOURCE/TARGET/tag/group matches the previous predictions and prepared rows. Population weights are the same per-row values (population stratum N / sample stratum N); identity weight=17. No tag substitution, exclusion, SME relabeling, or difficulty selection occurred.

Manifest SHA256: **`{facts['manifest_sha256']}`**. Checkpoint SHA256: `{facts['checkpoint']['sha256']}`. Dataset SHA256: `{facts['dataset']['sha256']}`. Each pinned artifact was directly verified before and after the run. The full prior manifest/prediction ID set and text fields agree exactly.

The probe consists of the 100 lowest SHA256 ranks of `42`, `five-pass-equivalence`, pair ID (NUL separators) within the existing sample. It is a timing/validation subset, not a new evaluation sample. **EXISTING_PASS1_EQUIVALENCE={facts['pass1_equivalence']['rate']*100:.0f}%**, outputs={facts['pass1_equivalence']['exact_matches']}/100 and labels={facts['pass1_equivalence']['exact_label_matches']}/100. Existing P1 reused={facts['existing_pass1_reused']}. All 5,197 P1 sentence fragments were reconstructed from SOURCE and saved labels, and exact reassembly was asserted against stored P1.

## Production-equivalent iteration and runtime gate

One model/tokenizer load, CPU FP32, eval/inference mode, batch size 8 sentence slots. This is the previously validated output-equivalent slot batching. The production service's per-row `correct_once` helper normally passes batch size 32 internally; the previous 200-row study established exact string and label equivalence for sizes 1,8,16,32,64. This experiment uses the user-required size 8 and validates current P1 at that size; it does not repeat the batching investigation.

The production `correct_iteratively` loop preserves original SOURCE sentence slots and original inter-sentence gaps. This harness matches that behavior: segment SOURCE once, reconstruct P1 slots from saved labels, then apply the same predictor and label-application function to each current slot for P2–P5. Each matching pair ID receives the next reconstructed paragraph. No concatenation of independent sentences, normalization, punctuation cleanup, manual rule, threshold change, precision conversion, or postprocessing occurs. Every current sentence state is passed through the model once per pass; unchanged/correct rows are not skipped through convergence logic. Empty source slots invoke no model, matching the service.

The first layout pilot was stopped before full inference and its initial facts were archived. Only the corrected fixed-layout run is used for the five-pass findings. A post-launch source edit tightened the parity fallback gate from output-only to output+label parity; both observed parity values were 100/100, so the executed path is unchanged. The delivered and reconstructed launched source versions, with an explicitly labelled reconstruction rather than a contemporaneous byte snapshot, are documented in [execution provenance](gec_five_pass_execution_provenance/EXECUTION_PROVENANCE.json). No live inference code or production file was altered.

{benchmark}

Measured remaining projection: **{facts['remaining_eta_seconds']/60:.2f} minutes**. Conservative projection including elapsed work, 25% remaining-inference margin and 120s scoring/postflight allowance: **{facts['conservative_projected_total_seconds']/60:.2f} minutes**, below the **120-minute** gate. Therefore full inference proceeded automatically. Cached P2–P5 outputs for the 100 probe rows are reused; only the other 5,097 rows are subsequently inferred each pass.

Successful run inference-stage walltime: {facts['inference_stage_seconds']/60:.2f} minutes. Latest offline scoring execution: {facts['scoring_seconds']:.3f}s. Elapsed corrected-run time through the latest scoring finish: **{facts['actual_wall_seconds']/60:.2f} minutes** (includes phase-launch intervals and the postflight review/report-refresh interval before rescoring; excludes the abandoned pilot and work after that timestamp). Per-pass timing and checkpoint metadata are in [run facts](GEC_FIVE_PASS_FACTS.json).

## Scoring, weights and diagnostic denominators

`filly_gec.evaluation.edit_metrics::final_output_edit_counts(SOURCE,TARGET,pass_n)` produces independent original-source TP/FP/FN at every endpoint. `SOURCE` is never replaced by the previous output in the primary endpoint metric. Source-relative deterministic token edits retain the repository's tie-breaking convention; they are operational scores even where location is ambiguous. They do not prove a specific intended linguistic operation. Raw text exact match preserves all punctuation/casing/whitespace differences. `correction_metrics` is reused for text/identity checks.

For every pass, weighted TP=sum(row_weight*row_TP), likewise FP/FN; the repository `_prf` derives precision/recall/F0.5 from weighted totals. F0.5 values are never averaged. Original population frequencies and sample weights remain fixed for all passes, including identity false positives. Weighted sample represents 150,000 population rows, but it is still an estimate. Invalid decoder outputs are retained with error fields; valid-output edit-score N and represented weight are shown explicitly and no missing text is fabricated. Exact-match failures include invalid outputs; transition-state diagnostics distinguish OUTPUT_ERROR rather than treating missing text as a changed incorrect sentence.

{stratified}

## Sentence-level transitions and net iteration value

IMPROVED = incorrect then exact TARGET; REGRESSED = exact TARGET then incorrect; STAYED_CORRECT = both exact; STAYED_INCORRECT = both incorrect. These four classes partition valid output transitions. CHANGED_BUT_NOT_EXACT is a subset of STAYED_INCORRECT, not a fifth mutually exclusive class. Percentages below use the full 5,197 rows; any output errors are a separate group. Net exact gain reconciles independently to the change in exact sentence count. Decoder failures count as unsuccessful endpoint outcomes and are separately identified.

{transitions_table}

## First correct pass and stability

The first-correct distribution below uses **3,697 errorful samples**. Identity sentences were correct at SOURCE and are analyzed separately.

{distribution}

STABLE_CORRECTION means TARGET is reached at a measured pass and never lost later. LATER_REGRESSION means TARGET was reached and subsequently lost. RECOVERED_AFTER_REGRESSION is a subset of later regressions: correct→incorrect→correct. Stability counts are unique rows, not the sum of transition regressions.

{stability}

## Observed convergence

The earliest reported pass is the first after which no later observed output changes. P5 alone cannot establish stability beyond the measured horizon; a P4→P5 change is **STILL_CHANGING_AT_P5**. Even empirically stable rows still received all requested passes.

{convergence}

## Identity degradation

All identity rates use the same 1,500 rows. Newly damaged and recovered counts compare each pass with the preceding state; P1 compares with SOURCE. False-edit rate is one minus preservation. “Unwanted edits vs SOURCE” is the current source-relative text edit count divided by 1,500, not the sum of edits over all previous passes. The final column separately records nonKEEP label actions introduced by that pass. These distinguish repeated amplification from a stable already-damaged identity rate.

{identity_table}

## All 39 per-tag iteration effects

Best pass uses earliest maximum exact-match rate. “Later improved” counts P1-nonexact rows that become exact at any later pass, even if later lost. “P1-correct later broken” counts P1-exact rows lost at any later pass. CSV also includes all-pass later regression and first-correct distributions. These are unique-row measures; rare tags with N=1–6 are explicitly weak evidence.

{tag_table}

## Punctuation amplification

Terminal characters counted are `{'. ! ? and Unicode terminal variants'}`. Raw counts are retained for P0–P5. A detected amplification step increases both total terminal-character count and the longest contiguous terminal run, with the new run length at least 2. Thus ordinary addition of one final period and an unchanged pre-existing ellipsis are not amplification. Mixed terminal runs are included; detection does not by itself prove a correction is wrong, so examples show TARGET and every state. Monotonic total growth is separately flagged when P0–P5 counts never decrease and increase at least once.

**PUNCTUATION_AMPLIFICATION_ROWS={summary['punctuation_amplification_rows']}**. Monotonic growth rows={summary['monotonic_punctuation_growth_rows']}; monotonic amplified rows={summary['monotonic_amplification_rows']}. Across all 5,197 rows and P0–P5, maximum terminal-character gain above SOURCE={summary['maximum_punctuation_gain']}; maximum observed terminal run={summary['maximum_terminal_run']}. These maxima include ordinary additions and punctuation already present in SOURCE. The detector compares consecutive passes, so it also catches growth after an earlier punctuation reduction.

{amplification_table}

{affected}

Representative amplification examples: five largest SOURCE-to-output terminal count gains, pair ID breaking ties; illustration selection never affects sample membership or metrics.

{amplified_examples}

## Edit accumulation

Transition token edits compare previous output→current output. Useful reference edits are the intersection with previous output→TARGET edits under the authoritative deterministic edit-set convention. Other edits are non-reference operations, not automatically collateral. Collateral is separately counted only for unique, token-visible gold and prediction alignments and outside gold token/boundary/ordinal loci. Correct identity gold edit sets may be empty: any new visible edits then count as collateral. Ambiguous or whitespace-only loci are unavailable. Scored N is shown.

{edits}

## Reviews and artifact preservation

Methodology review: **{facts.get('reviews',{}).get('methodology','PENDING')}**. Reproducibility review: **{facts.get('reviews',{}).get('reproducibility','PENDING')}**. See [methodology review](GEC_FIVE_PASS_METHODOLOGY_REVIEW.md) and [reproducibility review](GEC_FIVE_PASS_REPRODUCIBILITY_REVIEW.md).

All {len(facts['protected_before'])} protected application/GEC source/generator resource files match before/after/final hashes. All prior single-pass artifacts remain byte-identical. Five-pass outputs: [predictions](GEC_FIVE_PASS_PREDICTIONS.csv), [iteration metrics](GEC_FIVE_PASS_ITERATION_METRICS.csv), [tag metrics](GEC_FIVE_PASS_TAG_METRICS.csv), [SME focus](GEC_FIVE_PASS_SME_FOCUS.md), [transition counts](GEC_FIVE_PASS_TRANSITIONS.csv), [machine-readable metrics](GEC_FIVE_PASS_METRICS.json).

Reproduce from workspace root with existing frozen single-pass artifacts; inference refuses to overwrite existing five-pass facts/trace:

```powershell
& Filly/backend/.venv/Scripts/python.exe -B Filly/scripts/evaluation/five_pass_effect.py
& Grammar-Error-Correction/.venv/Scripts/python.exe -B Filly/scripts/evaluation/score_five_pass_effect.py
& Grammar-Error-Correction/.venv/Scripts/python.exe -B Filly/scripts/evaluation/report_five_pass_effect.py
```

**Recommendation is analytical only. Production model/configuration modified: NO. Training performed: NO. Dataset modified: NO. No evaluation beyond P5 was run.**
'''
    (OUT/'GEC_FIVE_PASS_ITERATION_ANALYSIS.md').write_text(report,encoding='utf-8')
    # SME-focus tables retain all priority tags independently.
    tagmap={t['generation_tag']:t for t in tags}
    focus=['# FILLY five-pass SME-priority iteration analysis\n',
        'SME judgments motivated diagnostic priority only. No example was excluded or relabeled. All tables use the same frozen sample and exact TARGET. [Main methodology and iteration deltas](GEC_FIVE_PASS_ITERATION_ANALYSIS.md).\n']
    for title,members in priority_groups.items():
        focus.append(f'## {title}\n')
        focus.append(table(['Tag','N','P1','P2','P3','P4','P5','Best pass','P5-P1','Later regression'],[
            [tag,tagmap[tag]['N']]+[f"{tagmap[tag][f'pass{p}_exact']} ({percent(tagmap[tag][f'pass{p}_exact_rate'])})" for p in range(1,6)]+[
            tagmap[tag]['best_pass'],tagmap[tag]['pass5_minus_pass1_count'],tagmap[tag]['later_regression_count']] for tag in members]))
        focus.append('\nP1-correct later-broken counts: '+', '.join(f"{tag}={tagmap[tag]['regressed_after_pass1_count']}" for tag in members)+'.\n')
        group_rows=[r for tag in members for r in grouped[tag]]
        exact_counts=summary['priority_group_exact_counts'][title]
        gained=sum(not r['pass1_exact'] and any(r[f'pass{p}_exact'] for p in range(2,6)) for r in group_rows)
        lost=sum(r['pass1_exact'] and any(not r[f'pass{p}_exact'] for p in range(2,6)) for r in group_rows)
        best_group=exact_counts.index(max(exact_counts))+1
        focus.append(f"\nGroup interpretation: earliest highest exact-match count occurs at P{best_group}; P5-P1 net exact change is {exact_counts[4]-exact_counts[0]:+d} sentences. Of P1-nonexact rows, {gained} become exact at a later pass; {lost} P1-exact rows are later lost. These are observed reference-match effects, not statistical significance or SME linguistic labels.\n")
        if title=='Morphology':
            focus.append(table(['Tag','First P1','First P2','First P3','First P4','First P5','Never'],[
                [tag]+[tagmap[tag][f'first_correct_{p}'] for p in [1,2,3,4,5,'NEVER']] for tag in members]))
    missing=grouped['$APPEND_t1']
    focus.append('\n## Missing-word restoration details\n')
    missing_rows=[]
    for p in range(1,6):
        results=[r['pass_diagnostics'][str(p)] for r in missing]
        values=[p,sum(r[f'pass{p}_exact'] for r in missing)]
        for key in ['exact_word_restored','correct_position','wrong_word','wrong_position','no_insertion']:
            valid=[r[key] for r in results if r[key] is not None]
            values.append(f'{sum(valid)}/{len(valid)}')
        missing_rows.append(values)
    focus.append(table(['Pass','Exact /150','Exact word / scored','Correct boundary / scored','Wrong word / scored','Wrong position / scored','No insertion / scored'],missing_rows))
    focus.append('\nExpected word and insertion boundary are derived from original SOURCE/TARGET using the existing single-pass diagnostics. Ambiguous location paths remain unscored; restored-word/location counters can overlap for multiple insertions. Exact sentence match remains available for every valid output.\n')
    misses=[r for r in missing if not r['pass1_exact']]
    original_correct=len(missing)-len(misses)
    focus.append(table(['Pass',f'P1-nonexact now exact /{len(misses)}',f'First fixed among original{len(misses)}',f'Originally P1-exact now broken /{original_correct}'],[
        [p,sum(r[f'pass{p}_exact'] for r in misses),sum(r['first_correct_pass']==p for r in misses),
         sum(r['pass1_exact'] and not r[f'pass{p}_exact'] for r in missing)] for p in range(2,6)]))
    focus.append(f"\nAmong the original {len(misses)} P1 misses, {sum(any(r[f'pass{p}_exact'] for p in range(2,6)) for r in misses)} become exact at least once later. Among the original{original_correct} correct rows, {sum(r['pass1_exact'] and any(not r[f'pass{p}_exact'] for p in range(2,6)) for r in missing)} are later lost.\n")
    focus.append('\n## Deterministic examples of later regression\n\nAt most two later-regressing rows per priority group, ordered by pair ID; illustrations do not alter evaluation membership.\n')
    for title,members in priority_groups.items():
        candidates=sorted((r for tag in members for r in grouped[tag] if r['later_regression']),key=lambda r:r['pair_id'])[:2]
        focus.append(f'### {title}\n'+ ('\n\n'.join(example(r) for r in candidates) if candidates else 'No later regression in this group.'))
    focus.append('\nProduction settings remain unchanged. No pass beyond P5 was run.\n')
    (OUT/'GEC_FIVE_PASS_SME_FOCUS.md').write_text('\n'.join(focus),encoding='utf-8')
    print('Five-pass analysis and SME reports written.')

if __name__=='__main__':main()
