# FILLY GEC held-out raw single-pass stratified evaluation

**Evaluation complete: 5,197 rows, all 39 error tags, one pass only.** This is a **STRATIFIED DIAGNOSTIC SCORE**, plus a **POPULATION-WEIGHTED TEST ESTIMATE**. Neither is an observed full-150,000-row score.

## Population, quotas and frozen sample

Direct frozen population: 150,000 unique rows = 124,500 errorful + 25,500 identity; 39/39 tags. Every errorful SOURCE differs from TARGET and paired stored spans recover TARGET exactly. All identity SOURCE equals TARGET. Sampling used no output, success, SME answer, quality, difficulty, or morphology plausibility filter.

Seed **42**. Stable SHA256 ranking of `42`, stratum and pair ID (NUL separators) selects the lowest ranks independently per tag. Requested quotas: 150 for 15 priority tags, 75 for 24 other tags, 1,500 identities. Actual: **2250 priority + 1447 other errorful + 1500 identity = 5197**. Shortfall: **353**, entirely due to rare-tag population support. No tag substitution or duplicate sampling occurred.

| Tag | Requested | Population | Selected | Shortfall |
| --- | --- | --- | --- | --- |
| $REPLACE_roon | 75 | 72 | 72 | 3 |
| $MERGE_HYPHEN | 75 | 14 | 14 | 61 |
| $TRANSFORM_SPLIT_HYPHEN | 75 | 3 | 3 | 72 |
| $TRANSFORM_SPLIT_SPACE | 75 | 6 | 6 | 69 |
| $CHANGE_PUNC_EMARK | 75 | 1 | 1 | 74 |
| $CHANGE_PUNC_PERIOD | 75 | 1 | 1 | 74 |

Manifest saved and hashed before model loading/inference: **`311e23cc54f029e9fb61e5235f50c21c51f5224f024cfb2fb280839480cdd4e0`**. It contains all requested identifier, source, target, group, population count, and seed fields. [Manifest](GEC_SINGLE_PASS_SAMPLE_MANIFEST.csv).

## Runtime and inference

CPU FP32; batch size **8 model sentence slots**; original-source rows expand to **5319 slots**, with 108 multi-slot rows. One model/tokenizer load. Model eval mode and `torch.inference_mode()` verified by the observer during every model forward. Pinned tokenizer/weights and decoding remain unchanged: KEEP confidence 0.2, minimum error probability 0.5. No batching investigation was repeated.

Preparation: 13.073s. Model load: 7.019s. Inference with raw-head observation and progress logging: **842.022s (14.03 min)**. Inference-stage walltime including load/preprocessing/trace/postchecks: 854.074s. Offline scoring: 13.534s. **Actual elapsed evaluation walltime: 949.855s (15.83 min)** from preparation start through scoring completion, including intervals between phase launches. Actual compute phase sum: 880.681s. Final report composition and independent reviewer work are outside these durations.

Measured inference throughput: **6.1720 input dataset sentences/second**; 6.3169 model slots/second. Compute-wall throughput: 5.9011 rows/second. This run's timing includes the observer, an extra tokenizer-only word-ID mapping call, and progress writes, so it need not exactly reproduce the benchmark rate.

Each original source slot is predicted exactly once. The decoder is the verified lower-level `GECService.correct_once` path: segment original SOURCE, predict labels, apply to original sentence text, reassemble original gaps. Outputs are never model inputs. The read-only forward hook returns None and only records raw correction-logit argmax from the same forward; those raw labels are not used to alter the production OUTPUT. The hook is removed in `finally`.

Output-application errors: **0**. Errors retain all emitted labels and score as unsuccessful sentence outputs; no fallback output is fabricated and no row is removed from primary label metrics. Text/edit-set supplementary scores apply only to 5197 valid-output rows, representing 100.0000% of population weight. Identity preservation includes errors as failures; false-edit rate is its complement, with actual unwanted changes and output failures separately recorded.

## Authoritative scoring and weighting

**DEV_EVALUATOR_REUSED = NO — the exact trainer `_evaluate` function was not invoked. AUTHORITATIVE_CORRECTION_SCORER_REUSED = YES; DEV-compatible gold and exact-label counting semantics are reused.** The trainer function requires a model, labeled DataLoader and accelerator and performs new forwards with raw argmax; invoking it after the required production pass would run another inference evaluation. Instead, saved decoded and same-forward raw-head labels are scored by the existing authoritative correction-label function, with the same TP/FP/FN rules and no new F0.5 implementation. `tagging/edits.py::preprocess_records` and exact raw-text roundtrip derive gold executable labels from SOURCE/TARGET for all 5197 rows, with no quarantine. The physical `phase10_final` stage is mapped to Stage3 only in the in-memory consumer adapter. Production and gold correction-token strings are checked equal for every row.

`evaluation/edit_metrics.py::correction_tag_metrics` supplies TP/FP/FN and precision/recall/F0.5. As in Stage3 trainer `_evaluate`, wrong correction labels count as both FP and FN; KEEP/KEEP does not inflate edit scores. Gold vocabulary-external labels remain FN (**8 such gold edits**), rather than being dropped. Vocabulary evidence is hash-matched to the service's validated checkpoint vocabulary hash. `correction_metrics` is reused for exact match and identity behavior on valid outputs; full-row sentence exact match additionally counts decoder failures as incorrect. Average unwanted edits is the count of nonKEEP decoded labels per identity sentence, consistent with `OnlineEvaluation`.

For stratum h, row weight is **W_h = population_N_h / actual_sample_N_h**. Tags sampled in full have W_h=1; identities have W_h=25,500/1,500=17. Weighted TP = sum_h W_h TP_h, likewise FP and FN. Weighted precision=TP/(TP+FP), recall=TP/(TP+FN), and F0.5 is derived by the repository scorer from these totals. Tag F0.5 values are never averaged. Weights sum to **150000.000000**, reconciling to 150,000. Identity false-positive label edits are included in aggregate precision.

| Scope / scorer | TP | FP | FN | Precision | Recall | F0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| STRATIFIED DIAGNOSTIC SCORE — decoded exact labels | 3055 | 376 | 675 | 0.890411 | 0.819035 | 0.875158 |
| POPULATION-WEIGHTED TEST ESTIMATE — decoded exact labels | 102953.993333 | 11387.420000 | 22119.806667 | 0.900409 | 0.823146 | 0.883817 |
| Population-weighted raw argmax head — same forwards | 105309.900000 | 13331.813333 | 19763.900000 | 0.887630 | 0.841982 | 0.878108 |

Errorful-only decoded label score: P=0.910581, R=0.819035, F0.5=0.890671; weighted errorful-only P=0.910699, R=0.823146, F0.5=0.891729. These separate correction from identity effects.

Sentence exact match: **4444/5197 = 85.51%** (diagnostic), population-weighted estimate **84.18%**. Identity preservation: **1424/1500 = 94.93%**. Identity false-edit rate: **5.07%**; actual unnecessary-change rate 5.07%; output-error rate 0.00%. Average unwanted decoded label edits/identity sentence: **0.050667** (76 label edits).

Supplementary authoritative source-relative output-edit-set scores (valid outputs only): stratified F0.5=0.880242; weighted F0.5=0.889898. These use the repository's deterministic alignment/tie-break convention even where a locus is ambiguous; they are operational edit-set scores, not validated intended-locus diagnostics. They score textual edits, not exact correction labels, and must not be substituted for trainer raw-label DEV F0.5.

## DEV comparison and limits

The confirmed DEV P/R/F0.5 are raw correction-logit argmax token metrics. The primary TEST score uses the same exact-label counting rules, but the verified production decoder applies KEEP confidence and detection gating. Its difference from DEV is contextual rather than a matched-decoder generalization measurement. The supplementary raw-head TEST score removes that decoding difference without another forward, but still uses production sentence segmentation (including 108 split rows) and CPU FP32; it is not asserted to reproduce DEV's full input/runtime policy. The checkpoint records 50,400 Stage3 DEV rows and 25,500 identity rows, implying 24,900 errorful; TEST has 124,500 errorful and 25,500 identity. This differing identity/errorful mix also affects aggregate precision, because the trainer includes identity false positives. Both TEST aggregates are sample estimates with deliberate oversampling; no significance claim is made for an observed difference.

The previous 87.16% exact match, 95.26% preservation and 4.74% false-edit values came from iterative DEV evaluation. They are not used as raw text/identity baselines. The trainer has a token-label identity false-edit diagnostic, but it is not an established raw output-text preservation baseline.

| Metric | DEV raw single pass | TEST diagnostic | Weighted TEST estimate | Weighted difference |
| --- | --- | --- | --- | --- |
| Decoded label precision | 0.83879 | 0.890411 | 0.900409 | 0.061619 |
| Decoded label recall | 0.83889 | 0.819035 | 0.823146 | -0.015744 |
| Decoded label F0.5 | 0.83881 | 0.875158 | 0.883817 | 0.045007 |
| Raw head F0.5 — supplementary | 0.83881 | 0.865908 | 0.878108 | 0.039298 |
| Sentence exact match | NOT ESTABLISHED FOR SINGLE PASS | 85.51% | 84.18% | N/A |
| Identity preservation | NOT ESTABLISHED FOR SINGLE PASS | 94.93% | 94.93% | N/A |
| Identity false-edit rate | NOT ESTABLISHED FOR SINGLE PASS | 5.07% | 5.07% | N/A |

## Intended repair, wrong correction and collateral edits

SME judgments only motivated extra tag coverage; they were never labels or exclusion criteria. Reference correctness is SOURCE/TARGET based.

Exact TARGET guarantees intended repair and no collateral edits. Unchanged SOURCE guarantees no intended repair and no collateral edits. For other outputs, intended repair requires all gold source-relative token edits to occur in the predicted edit multiset, and both gold and prediction must have **exactly one optimal Levenshtein alignment path**. Ambiguous repeated-token paths or token-invisible spacing changes leave intended/collateral fields unavailable. Explicit per-tag scored and unavailable denominators prevent fabricated operation-locus results.

Collateral counts are extra operations outside gold operation loci; insertion boundaries (with insertion ordinal) are distinct from source-token loci. Incorrect operations at the intended source-token locus are wrong corrections, not collateral. This is an operational source-relative definition, not a grammaticality judgment. Wrong sentence correction means changed output unequal to TARGET; it can include an intended repair accompanied by collateral edits. Output errors are separate from changed wrong sentences. CSV `collateral_edit_count` counts sentences with at least one collateral edit; predictions also retain the number of collateral operations.

| Tag | N | Exact | Exact rate | Intended / scored N | Unchanged | Wrong sentence correction | Collateral / scored N | P | R | F0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $REPLACE_nang | 75 | 65 | 86.67% | 65/75 | 9 | 1 | 1/75 | 0.984848 | 0.866667 | 0.958702 |
| $REPLACE_ng | 75 | 73 | 97.33% | 73/75 | 2 | 0 | 0/75 | 1.000000 | 0.973333 | 0.994550 |
| $REPLACE_daw | 75 | 65 | 86.67% | 65/75 | 9 | 1 | 1/75 | 0.984848 | 0.866667 | 0.958702 |
| $REPLACE_din | 75 | 69 | 92.00% | 70/75 | 3 | 3 | 3/75 | 0.958904 | 0.933333 | 0.953678 |
| $REPLACE_dito | 75 | 66 | 88.00% | 66/75 | 7 | 2 | 2/75 | 0.970588 | 0.880000 | 0.951009 |
| $REPLACE_diyan | 75 | 74 | 98.67% | 74/75 | 1 | 0 | 0/75 | 1.000000 | 0.986667 | 0.997305 |
| $REPLACE_doon | 75 | 67 | 89.33% | 67/75 | 8 | 0 | 0/75 | 1.000000 | 0.893333 | 0.976676 |
| $REPLACE_raw | 75 | 72 | 96.00% | 72/75 | 2 | 1 | 1/75 | 0.986301 | 0.960000 | 0.980926 |
| $REPLACE_rin | 75 | 73 | 97.33% | 73/75 | 2 | 0 | 0/75 | 1.000000 | 0.973333 | 0.994550 |
| $REPLACE_roon | 72 | 53 | 73.61% | 53/72 | 18 | 1 | 1/72 | 0.981481 | 0.736111 | 0.920139 |
| $REPLACE_rito | 75 | 64 | 85.33% | 64/75 | 11 | 0 | 0/75 | 1.000000 | 0.853333 | 0.966767 |
| $REPLACE_riyan | 75 | 70 | 93.33% | 70/74 | 3 | 2 | 1/74 | 0.972222 | 0.933333 | 0.964187 |
| $MERGE_HYPHEN | 14 | 13 | 92.86% | 13/13 | 0 | 1 | 0/13 | 1.000000 | 0.964286 | 0.992647 |
| $TRANSFORM_INSERT_HYPHEN | 75 | 73 | 97.33% | 73/74 | 0 | 2 | 1/74 | 0.973333 | 0.973333 | 0.973333 |
| $TRANSFORM_SPLIT_HYPHEN | 3 | 0 | 0.00% | 0/3 | 3 | 0 | 0/3 | 0.000000 | 0.000000 | 0.000000 |
| $MERGE_SPACE | 75 | 75 | 100.00% | 75/75 | 0 | 0 | 0/75 | 1.000000 | 1.000000 | 1.000000 |
| $TRANSFORM_SPLIT_SPACE | 6 | 0 | 0.00% | 0/6 | 6 | 0 | 0/6 | 0.000000 | 0.000000 | 0.000000 |
| $DELETE | 75 | 69 | 92.00% | 69/75 | 6 | 0 | 0/75 | 0.971014 | 0.893333 | 0.954416 |
| $TRANSFORM_VERB_BASE | 150 | 79 | 52.67% | 79/149 | 35 | 36 | 1/149 | 0.683761 | 0.529801 | 0.646204 |
| $TRANSFORM_VERB_COMPACT | 150 | 107 | 71.33% | 108/150 | 12 | 31 | 2/150 | 0.778571 | 0.721854 | 0.766526 |
| $TRANSFORM_VERB_COMPOBJ | 150 | 102 | 68.00% | 102/150 | 19 | 29 | 2/150 | 0.785185 | 0.688312 | 0.763689 |
| $TRANSFORM_VERB_CONTACT | 150 | 109 | 72.67% | 110/150 | 19 | 22 | 2/150 | 0.833333 | 0.733333 | 0.811209 |
| $TRANSFORM_VERB_CONTOBJ | 150 | 102 | 68.00% | 103/149 | 16 | 32 | 6/149 | 0.768116 | 0.692810 | 0.751773 |
| $TRANSFORM_VERB_INCACT | 150 | 99 | 66.00% | 99/150 | 33 | 18 | 4/150 | 0.846154 | 0.660000 | 0.800971 |
| $TRANSFORM_VERB_INCOBJ | 150 | 104 | 69.33% | 104/150 | 28 | 18 | 0/150 | 0.857143 | 0.701299 | 0.820669 |
| $TRANSFORM_VERB_RECCOMP | 150 | 124 | 82.67% | 124/149 | 10 | 16 | 9/149 | 0.885714 | 0.826667 | 0.873239 |
| $ADD_PUNC_EMARK | 75 | 36 | 48.00% | 40/75 | 2 | 37 | 0/75 | 0.506849 | 0.493333 | 0.504087 |
| $ADD_PUNC_PERIOD | 75 | 66 | 88.00% | 71/75 | 0 | 9 | 0/75 | 0.906667 | 0.906667 | 0.906667 |
| $ADD_PUNC_QMARK | 75 | 56 | 74.67% | 58/75 | 2 | 17 | 0/75 | 0.767123 | 0.746667 | 0.762943 |
| $CHANGE_PUNC_EMARK | 1 | 0 | 0.00% | 0/1 | 1 | 0 | 0/1 | 0.000000 | 0.000000 | 0.000000 |
| $CHANGE_PUNC_PERIOD | 1 | 0 | 0.00% | 0/1 | 1 | 0 | 0/1 | 0.000000 | 0.000000 | 0.000000 |
| $CHANGE_PUNC_QMARK | 75 | 60 | 80.00% | 60/75 | 12 | 3 | 3/75 | 0.952381 | 0.800000 | 0.917431 |
| $TRANSFORM_CASE_CAPITAL | 150 | 145 | 96.67% | 146/150 | 4 | 1 | 1/150 | 0.993197 | 0.973333 | 0.989160 |
| $TRANSFORM_CASE_LOWER | 150 | 147 | 98.00% | 147/150 | 3 | 0 | 0/150 | 1.000000 | 0.980000 | 0.995935 |
| $APPEND_t1 | 150 | 61 | 40.67% | 61/149 | 74 | 15 | 9/149 | 0.802632 | 0.406667 | 0.671806 |
| $REPLACE_nila | 150 | 147 | 98.00% | 147/150 | 3 | 0 | 0/150 | 1.000000 | 0.980000 | 0.995935 |
| $REPLACE_niya | 150 | 143 | 95.33% | 145/150 | 5 | 2 | 2/150 | 0.986395 | 0.966667 | 0.982385 |
| $REPLACE_sila | 150 | 145 | 96.67% | 145/150 | 4 | 1 | 0/150 | 0.993151 | 0.966667 | 0.987738 |
| $REPLACE_siya | 150 | 147 | 98.00% | 147/150 | 3 | 0 | 0/150 | 1.000000 | 0.980000 | 0.995935 |

## Best and worst five tags

Ranked by selected-sample sentence exact-match rate, then exact-label F0.5, then tag name. Small-N rare tags are included as requested; N=1 or N=3 rates are not evidence of robust performance or significant differences.

Best five:

| Tag | Exact match | N | Label F0.5 |
| --- | --- | --- | --- |
| $MERGE_SPACE | 100.00% | 75 | 1.000000 |
| $REPLACE_diyan | 98.67% | 75 | 0.997305 |
| $REPLACE_nila | 98.00% | 150 | 0.995935 |
| $REPLACE_siya | 98.00% | 150 | 0.995935 |
| $TRANSFORM_CASE_LOWER | 98.00% | 150 | 0.995935 |

Worst five:

| Tag | Exact match | N | Label F0.5 |
| --- | --- | --- | --- |
| $CHANGE_PUNC_EMARK | 0.00% | 1 | 0.000000 |
| $CHANGE_PUNC_PERIOD | 0.00% | 1 | 0.000000 |
| $TRANSFORM_SPLIT_HYPHEN | 0.00% | 3 | 0.000000 |
| $TRANSFORM_SPLIT_SPACE | 0.00% | 6 | 0.000000 |
| $APPEND_t1 | 40.67% | 150 | 0.671806 |

## Reproducibility, reviews and outputs

Methodology review: **PASS**. Reproducibility review: **PASS**. Reviews apply to this bounded stratified experiment and its population estimate, with the stated DEV-comparison limits.

Dataset SHA256: `999d7007ca9bae8a9fbfdb623a603e9163c3044b3f1741a237442a8d35fca94f`. Checkpoint SHA256: `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09`. Both directly verified before and after inference. Protected application/GEC source/generator resources: **112 files**, all unchanged. Manifest and prepared-row hashes checked before inference; trace hash before scoring; predictions and metrics CSV hashes are in [run facts](GEC_SINGLE_PASS_STRATIFIED_FACTS.json).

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
