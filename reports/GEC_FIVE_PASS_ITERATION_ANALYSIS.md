# FILLY five-pass iterative effect analysis

**Same 5,197 held-out diagnostic rows; same checkpoint and decoder; original sentence layout preserved; P1 reused.** This reports iteration evidence only. Production configuration has not been changed.

## Common metric basis and main result

All pass precision/recall/F0.5 below use the authoritative **original-SOURCE-relative output-edit-set scorer**. Weighted P1 is **0.889898** (stratified 0.880242). The earlier **0.883817** primary score counted emitted correction labels on original P1 input positions; later input positions change, so it is reference-only. It is not used in any iteration delta. Common P1 TP/FP/FN and P/R/F0.5 are verified against the previous saved supplementary output-edit scores.

| Metric | Pass 1 | Pass 2 | Pass 3 | Pass 4 | Pass 5 |
| --- | --- | --- | --- | --- | --- |
| Weighted Precision | 0.906416 | 0.865966 | 0.865436 | 0.865142 | 0.865436 |
| Weighted Recall | 0.829438 | 0.832306 | 0.832306 | 0.832306 | 0.832306 |
| Weighted F0.5 | 0.889898 | 0.859018 | 0.858600 | 0.858369 | 0.858600 |
| Sentence Exact Match | 85.51% | 82.89% | 82.93% | 82.91% | 82.93% |
| Identity Preservation | 94.93% | 95.00% | 94.93% | 95.00% | 94.93% |
| Identity False-Edit Rate | 5.07% | 5.00% | 5.07% | 5.00% | 5.07% |

**Most important deltas** (exact-match and identity changes are percentage points):

| Transition | Delta Precision | Delta Recall | Delta F0.5 | Delta Exact Match | Delta Identity Preservation |
| --- | --- | --- | --- | --- | --- |
| P1->P2 | -0.040450 | 0.002868 | -0.030880 | -2.6169 pp | +0.0667 pp |
| P2->P3 | -0.000530 | 0.000000 | -0.000417 | +0.0385 pp | -0.0667 pp |
| P3->P4 | -0.000294 | 0.000000 | -0.000231 | -0.0192 pp | +0.0667 pp |
| P4->P5 | 0.000294 | 0.000000 | 0.000231 | +0.0192 pp | -0.0667 pp |
| P1->P5 | -0.040980 | 0.002868 | -0.031298 | -2.5784 pp | +0.0000 pp |

| Added pass | Newly corrected | Newly broken | Net exact gain |
| --- | --- | --- | --- |
| 2 | 5 | 141 | -136 |
| 3 | 3 | 1 | 2 |
| 4 | 1 | 2 | -1 |
| 5 | 2 | 1 | 1 |

P5 degrades weighted output-edit F0.5 relative to P1; the highest observed weighted F0.5 occurs at P1. P1-to-P5 exact gain=-134 sentences; weighted F0.5 difference=-0.031298. Best exact-match pass=P1; best identity-preservation pass=P2. Earliest pass wins exact ties. Analytical recommended fixed pass count: **1**, prioritizing observed weighted F0.5 while showing exact-match, identity and amplification costs. This is an estimate from the deliberately stratified sample, not a full-TEST population score or evidence that an observed difference is statistically significant.

## Same-sample and pass-1 verification

**SAME_SAMPLE_AS_SINGLE_PASS=YES.** The existing manifest was reused without sampling or modification. It contains 5,197 unique IDs, 2,250 priority + 1,447 other errorful + 1,500 identity, and all 39 tags. Every manifest SOURCE/TARGET/tag/group matches the previous predictions and prepared rows. Population weights are the same per-row values (population stratum N / sample stratum N); identity weight=17. No tag substitution, exclusion, SME relabeling, or difficulty selection occurred.

Manifest SHA256: **`311e23cc54f029e9fb61e5235f50c21c51f5224f024cfb2fb280839480cdd4e0`**. Checkpoint SHA256: `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09`. Dataset SHA256: `999d7007ca9bae8a9fbfdb623a603e9163c3044b3f1741a237442a8d35fca94f`. Each pinned artifact was directly verified before and after the run. The full prior manifest/prediction ID set and text fields agree exactly.

The probe consists of the 100 lowest SHA256 ranks of `42`, `five-pass-equivalence`, pair ID (NUL separators) within the existing sample. It is a timing/validation subset, not a new evaluation sample. **EXISTING_PASS1_EQUIVALENCE=100%**, outputs=100/100 and labels=100/100. Existing P1 reused=True. All 5,197 P1 sentence fragments were reconstructed from SOURCE and saved labels, and exact reassembly was asserted against stored P1.

## Production-equivalent iteration and runtime gate

One model/tokenizer load, CPU FP32, eval/inference mode, batch size 8 sentence slots. This is the previously validated output-equivalent slot batching. The production service's per-row `correct_once` helper normally passes batch size 32 internally; the previous 200-row study established exact string and label equivalence for sizes 1,8,16,32,64. This experiment uses the user-required size 8 and validates current P1 at that size; it does not repeat the batching investigation.

The production `correct_iteratively` loop preserves original SOURCE sentence slots and original inter-sentence gaps. This harness matches that behavior: segment SOURCE once, reconstruct P1 slots from saved labels, then apply the same predictor and label-application function to each current slot for P2–P5. Each matching pair ID receives the next reconstructed paragraph. No concatenation of independent sentences, normalization, punctuation cleanup, manual rule, threshold change, precision conversion, or postprocessing occurs. Every current sentence state is passed through the model once per pass; unchanged/correct rows are not skipped through convergence logic. Empty source slots invoke no model, matching the service.

The first layout pilot was stopped before full inference and its initial facts were archived. Only the corrected fixed-layout run is used for the five-pass findings. A post-launch source edit tightened the parity fallback gate from output-only to output+label parity; both observed parity values were 100/100, so the executed path is unchanged. The delivered and reconstructed launched source versions, with an explicitly labelled reconstruction rather than a contemporaneous byte snapshot, are documented in [execution provenance](gec_five_pass_execution_provenance/EXECUTION_PROVENANCE.json). No live inference code or production file was altered.

| Pass | 100-row seconds | Rows/sec | Model slots |
| --- | --- | --- | --- |
| 2 | 15.210892 | 6.574237 | 102 |
| 3 | 15.337132 | 6.520124 | 102 |
| 4 | 15.241996 | 6.560821 | 102 |
| 5 | 15.392684 | 6.496593 | 102 |

Measured remaining projection: **51.97 minutes**. Conservative projection including elapsed work, 25% remaining-inference margin and 120s scoring/postflight allowance: **68.44 minutes**, below the **120-minute** gate. Therefore full inference proceeded automatically. Cached P2–P5 outputs for the 100 probe rows are reused; only the other 5,097 rows are subsequently inferred each pass.

Successful run inference-stage walltime: 54.79 minutes. Latest offline scoring execution: 36.181s. Elapsed corrected-run time through the latest scoring finish: **58.03 minutes** (includes phase-launch intervals and the postflight review/report-refresh interval before rescoring; excludes the abandoned pilot and work after that timestamp). Per-pass timing and checkpoint metadata are in [run facts](GEC_FIVE_PASS_FACTS.json).

## Scoring, weights and diagnostic denominators

`filly_gec.evaluation.edit_metrics::final_output_edit_counts(SOURCE,TARGET,pass_n)` produces independent original-source TP/FP/FN at every endpoint. `SOURCE` is never replaced by the previous output in the primary endpoint metric. Source-relative deterministic token edits retain the repository's tie-breaking convention; they are operational scores even where location is ambiguous. They do not prove a specific intended linguistic operation. Raw text exact match preserves all punctuation/casing/whitespace differences. `correction_metrics` is reused for text/identity checks.

For every pass, weighted TP=sum(row_weight*row_TP), likewise FP/FN; the repository `_prf` derives precision/recall/F0.5 from weighted totals. F0.5 values are never averaged. Original population frequencies and sample weights remain fixed for all passes, including identity false positives. Weighted sample represents 150,000 population rows, but it is still an estimate. Invalid decoder outputs are retained with error fields; valid-output edit-score N and represented weight are shown explicitly and no missing text is fabricated. Exact-match failures include invalid outputs; transition-state diagnostics distinguish OUTPUT_ERROR rather than treating missing text as a changed incorrect sentence.

| Metric | Pass 1 | Pass 2 | Pass 3 | Pass 4 | Pass 5 |
| --- | --- | --- | --- | --- | --- |
| Precision | 0.895352 | 0.858270 | 0.858036 | 0.858036 | 0.858036 |
| Recall | 0.824580 | 0.828519 | 0.828519 | 0.828519 | 0.828519 |
| F0.5 | 0.880242 | 0.852150 | 0.851966 | 0.851966 | 0.851966 |
| Weighted sentence exact | 84.18% | 80.86% | 80.89% | 80.86% | 80.89% |
| Valid-output N | 5197 | 5197 | 5197 | 5197 | 5197 |
| Represented population weight | 150000.000000 | 150000.000000 | 150000.000000 | 150000.000000 | 150000.000000 |

## Sentence-level transitions and net iteration value

IMPROVED = incorrect then exact TARGET; REGRESSED = exact TARGET then incorrect; STAYED_CORRECT = both exact; STAYED_INCORRECT = both incorrect. These four classes partition valid output transitions. CHANGED_BUT_NOT_EXACT is a subset of STAYED_INCORRECT, not a fifth mutually exclusive class. Percentages below use the full 5,197 rows; any output errors are a separate group. Net exact gain reconciles independently to the change in exact sentence count. Decoder failures count as unsuccessful endpoint outcomes and are separately identified.

| Transition | Improved | Regressed | Stayed correct | Stayed incorrect | Changed but not exact | Output errors |
| --- | --- | --- | --- | --- | --- | --- |
| P1->P2 | 5 (0.10%) | 141 (2.71%) | 4303 (82.80%) | 748 (14.39%) | 42 (0.81%) | 0 (0.00%) |
| P2->P3 | 3 (0.06%) | 1 (0.02%) | 4307 (82.87%) | 886 (17.05%) | 10 (0.19%) | 0 (0.00%) |
| P3->P4 | 1 (0.02%) | 2 (0.04%) | 4308 (82.89%) | 886 (17.05%) | 2 (0.04%) | 0 (0.00%) |
| P4->P5 | 2 (0.04%) | 1 (0.02%) | 4308 (82.89%) | 886 (17.05%) | 2 (0.04%) | 0 (0.00%) |

## First correct pass and stability

The first-correct distribution below uses **3,697 errorful samples**. Identity sentences were correct at SOURCE and are analyzed separately.

| First exact pass | Errorful rows | Percent of 3,697 |
| --- | --- | --- |
| 1 | 3020 | 81.69% |
| 2 | 4 | 0.11% |
| 3 | 1 | 0.03% |
| 4 | 0 | 0.00% |
| 5 | 0 | 0.00% |
| NEVER | 672 | 18.18% |

STABLE_CORRECTION means TARGET is reached at a measured pass and never lost later. LATER_REGRESSION means TARGET was reached and subsequently lost. RECOVERED_AFTER_REGRESSION is a subset of later regressions: correct→incorrect→correct. Stability counts are unique rows, not the sum of transition regressions.

| Scope | Ever exact | Stable correction | Later regression | Recovered after regression |
| --- | --- | --- | --- | --- |
| All 5,197 rows | 4450 | 4308 | 142 | 3 |
| Errorful 3,697 rows | 3025 | 2884 | 141 | 2 |

## Observed convergence

The earliest reported pass is the first after which no later observed output changes. P5 alone cannot establish stability beyond the measured horizon; a P4→P5 change is **STILL_CHANGING_AT_P5**. Even empirically stable rows still received all requested passes.

| Earliest observed stable pass | Rows | Percent |
| --- | --- | --- |
| 1 | 5009 | 96.38% |
| 2 | 174 | 3.35% |
| 3 | 9 | 0.17% |
| 4 | 0 | 0.00% |
| STILL_CHANGING_AT_P5 | 5 | 0.10% |
| UNAVAILABLE_OUTPUT_ERROR | 0 | 0.00% |

## Identity degradation

All identity rates use the same 1,500 rows. Newly damaged and recovered counts compare each pass with the preceding state; P1 compares with SOURCE. False-edit rate is one minus preservation. “Unwanted edits vs SOURCE” is the current source-relative text edit count divided by 1,500, not the sum of edits over all previous passes. The final column separately records nonKEEP label actions introduced by that pass. These distinguish repeated amplification from a stable already-damaged identity rate.

| Pass | Preserved / 1500 | Preservation | False-edit | Newly damaged | Recovered | Unwanted edits vs SOURCE / sentence | This-pass nonKEEP labels / sentence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1424 | 94.93% | 5.07% | 76 | 0 | 0.050667 | 0.050667 |
| 2 | 1425 | 95.00% | 5.00% | 0 | 1 | 0.052667 | 0.004000 |
| 3 | 1424 | 94.93% | 5.07% | 1 | 0 | 0.053333 | 0.000667 |
| 4 | 1425 | 95.00% | 5.00% | 0 | 1 | 0.052667 | 0.000667 |
| 5 | 1424 | 94.93% | 5.07% | 1 | 0 | 0.053333 | 0.000667 |

## All 39 per-tag iteration effects

Best pass uses earliest maximum exact-match rate. “Later improved” counts P1-nonexact rows that become exact at any later pass, even if later lost. “P1-correct later broken” counts P1-exact rows lost at any later pass. CSV also includes all-pass later regression and first-correct distributions. These are unique-row measures; rare tags with N=1–6 are explicitly weak evidence.

| Tag | N | P1 exact | P2 exact | P3 exact | P4 exact | P5 exact | Best pass | P5-P1 | Later improved | P1-correct later broken |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $REPLACE_nang | 75 | 65 (86.67%) | 62 (82.67%) | 62 (82.67%) | 62 (82.67%) | 62 (82.67%) | 1 | -3 (-4.00 pp) | 0 | 3 |
| $REPLACE_ng | 75 | 73 (97.33%) | 69 (92.00%) | 69 (92.00%) | 69 (92.00%) | 69 (92.00%) | 1 | -4 (-5.33 pp) | 0 | 4 |
| $REPLACE_daw | 75 | 65 (86.67%) | 63 (84.00%) | 63 (84.00%) | 63 (84.00%) | 63 (84.00%) | 1 | -2 (-2.67 pp) | 0 | 2 |
| $REPLACE_din | 75 | 69 (92.00%) | 69 (92.00%) | 69 (92.00%) | 69 (92.00%) | 69 (92.00%) | 1 | +0 (+0.00 pp) | 0 | 0 |
| $REPLACE_dito | 75 | 66 (88.00%) | 65 (86.67%) | 65 (86.67%) | 65 (86.67%) | 65 (86.67%) | 1 | -1 (-1.33 pp) | 0 | 1 |
| $REPLACE_diyan | 75 | 74 (98.67%) | 69 (92.00%) | 69 (92.00%) | 69 (92.00%) | 69 (92.00%) | 1 | -5 (-6.67 pp) | 0 | 5 |
| $REPLACE_doon | 75 | 67 (89.33%) | 66 (88.00%) | 66 (88.00%) | 66 (88.00%) | 66 (88.00%) | 1 | -1 (-1.33 pp) | 0 | 1 |
| $REPLACE_raw | 75 | 72 (96.00%) | 70 (93.33%) | 70 (93.33%) | 70 (93.33%) | 70 (93.33%) | 1 | -2 (-2.67 pp) | 0 | 2 |
| $REPLACE_rin | 75 | 73 (97.33%) | 70 (93.33%) | 70 (93.33%) | 70 (93.33%) | 70 (93.33%) | 1 | -3 (-4.00 pp) | 0 | 3 |
| $REPLACE_roon | 72 | 53 (73.61%) | 53 (73.61%) | 53 (73.61%) | 53 (73.61%) | 53 (73.61%) | 1 | +0 (+0.00 pp) | 0 | 0 |
| $REPLACE_rito | 75 | 64 (85.33%) | 58 (77.33%) | 58 (77.33%) | 58 (77.33%) | 58 (77.33%) | 1 | -6 (-8.00 pp) | 0 | 6 |
| $REPLACE_riyan | 75 | 70 (93.33%) | 69 (92.00%) | 69 (92.00%) | 69 (92.00%) | 69 (92.00%) | 1 | -1 (-1.33 pp) | 0 | 1 |
| $MERGE_HYPHEN | 14 | 13 (92.86%) | 12 (85.71%) | 12 (85.71%) | 12 (85.71%) | 12 (85.71%) | 1 | -1 (-7.14 pp) | 0 | 1 |
| $TRANSFORM_INSERT_HYPHEN | 75 | 73 (97.33%) | 70 (93.33%) | 70 (93.33%) | 70 (93.33%) | 70 (93.33%) | 1 | -3 (-4.00 pp) | 0 | 3 |
| $TRANSFORM_SPLIT_HYPHEN | 3 SMALL N | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 1 | +0 (+0.00 pp) | 0 | 0 |
| $MERGE_SPACE | 75 | 75 (100.00%) | 70 (93.33%) | 71 (94.67%) | 70 (93.33%) | 71 (94.67%) | 1 | -4 (-5.33 pp) | 0 | 5 |
| $TRANSFORM_SPLIT_SPACE | 6 SMALL N | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 1 | +0 (+0.00 pp) | 0 | 0 |
| $DELETE | 75 | 69 (92.00%) | 63 (84.00%) | 63 (84.00%) | 63 (84.00%) | 63 (84.00%) | 1 | -6 (-8.00 pp) | 0 | 6 |
| $TRANSFORM_VERB_BASE | 150 | 79 (52.67%) | 77 (51.33%) | 77 (51.33%) | 77 (51.33%) | 77 (51.33%) | 1 | -2 (-1.33 pp) | 0 | 2 |
| $TRANSFORM_VERB_COMPACT | 150 | 107 (71.33%) | 102 (68.00%) | 102 (68.00%) | 102 (68.00%) | 102 (68.00%) | 1 | -5 (-3.33 pp) | 1 | 6 |
| $TRANSFORM_VERB_COMPOBJ | 150 | 102 (68.00%) | 97 (64.67%) | 97 (64.67%) | 97 (64.67%) | 97 (64.67%) | 1 | -5 (-3.33 pp) | 1 | 6 |
| $TRANSFORM_VERB_CONTACT | 150 | 109 (72.67%) | 106 (70.67%) | 106 (70.67%) | 106 (70.67%) | 106 (70.67%) | 1 | -3 (-2.00 pp) | 0 | 3 |
| $TRANSFORM_VERB_CONTOBJ | 150 | 102 (68.00%) | 98 (65.33%) | 98 (65.33%) | 98 (65.33%) | 98 (65.33%) | 1 | -4 (-2.67 pp) | 1 | 5 |
| $TRANSFORM_VERB_INCACT | 150 | 99 (66.00%) | 93 (62.00%) | 94 (62.67%) | 93 (62.00%) | 94 (62.67%) | 1 | -5 (-3.33 pp) | 1 | 7 |
| $TRANSFORM_VERB_INCOBJ | 150 | 104 (69.33%) | 97 (64.67%) | 97 (64.67%) | 97 (64.67%) | 97 (64.67%) | 1 | -7 (-4.67 pp) | 0 | 7 |
| $TRANSFORM_VERB_RECCOMP | 150 | 124 (82.67%) | 117 (78.00%) | 118 (78.67%) | 118 (78.67%) | 118 (78.67%) | 1 | -6 (-4.00 pp) | 1 | 7 |
| $ADD_PUNC_EMARK | 75 | 36 (48.00%) | 36 (48.00%) | 36 (48.00%) | 36 (48.00%) | 36 (48.00%) | 1 | +0 (+0.00 pp) | 0 | 0 |
| $ADD_PUNC_PERIOD | 75 | 66 (88.00%) | 64 (85.33%) | 64 (85.33%) | 64 (85.33%) | 64 (85.33%) | 1 | -2 (-2.67 pp) | 0 | 2 |
| $ADD_PUNC_QMARK | 75 | 56 (74.67%) | 54 (72.00%) | 54 (72.00%) | 54 (72.00%) | 54 (72.00%) | 1 | -2 (-2.67 pp) | 0 | 2 |
| $CHANGE_PUNC_EMARK | 1 SMALL N | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 1 | +0 (+0.00 pp) | 0 | 0 |
| $CHANGE_PUNC_PERIOD | 1 SMALL N | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 1 | +0 (+0.00 pp) | 0 | 0 |
| $CHANGE_PUNC_QMARK | 75 | 60 (80.00%) | 58 (77.33%) | 58 (77.33%) | 58 (77.33%) | 58 (77.33%) | 1 | -2 (-2.67 pp) | 0 | 2 |
| $TRANSFORM_CASE_CAPITAL | 150 | 145 (96.67%) | 140 (93.33%) | 140 (93.33%) | 140 (93.33%) | 140 (93.33%) | 1 | -5 (-3.33 pp) | 0 | 5 |
| $TRANSFORM_CASE_LOWER | 150 | 147 (98.00%) | 133 (88.67%) | 133 (88.67%) | 133 (88.67%) | 133 (88.67%) | 1 | -14 (-9.33 pp) | 0 | 14 |
| $APPEND_t1 | 150 | 61 (40.67%) | 58 (38.67%) | 58 (38.67%) | 58 (38.67%) | 58 (38.67%) | 1 | -3 (-2.00 pp) | 0 | 3 |
| $REPLACE_nila | 150 | 147 (98.00%) | 141 (94.00%) | 141 (94.00%) | 141 (94.00%) | 141 (94.00%) | 1 | -6 (-4.00 pp) | 0 | 6 |
| $REPLACE_niya | 150 | 143 (95.33%) | 136 (90.67%) | 136 (90.67%) | 136 (90.67%) | 136 (90.67%) | 1 | -7 (-4.67 pp) | 0 | 7 |
| $REPLACE_sila | 150 | 145 (96.67%) | 137 (91.33%) | 137 (91.33%) | 137 (91.33%) | 137 (91.33%) | 1 | -8 (-5.33 pp) | 0 | 8 |
| $REPLACE_siya | 150 | 147 (98.00%) | 141 (94.00%) | 141 (94.00%) | 141 (94.00%) | 141 (94.00%) | 1 | -6 (-4.00 pp) | 0 | 6 |

## Punctuation amplification

Terminal characters counted are `. ! ? and Unicode terminal variants`. Raw counts are retained for P0–P5. A detected amplification step increases both total terminal-character count and the longest contiguous terminal run, with the new run length at least 2. Thus ordinary addition of one final period and an unchanged pre-existing ellipsis are not amplification. Mixed terminal runs are included; detection does not by itself prove a correction is wrong, so examples show TARGET and every state. Monotonic total growth is separately flagged when P0–P5 counts never decrease and increase at least once.

**PUNCTUATION_AMPLIFICATION_ROWS=0**. Monotonic growth rows=221; monotonic amplified rows=0. Across all 5,197 rows and P0–P5, maximum terminal-character gain above SOURCE=1; maximum observed terminal run=3. These maxima include ordinary additions and punctuation already present in SOURCE. The detector compares consecutive passes, so it also catches growth after an earlier punctuation reduction.

| First amplification pass | Rows |
| --- | --- |

| Generation tag | Amplification rows |
| --- | --- |

Representative amplification examples: five largest SOURCE-to-output terminal count gains, pair ID breaking ties; illustration selection never affects sample membership or metrics.

No detected amplification.

## Edit accumulation

Transition token edits compare previous output→current output. Useful reference edits are the intersection with previous output→TARGET edits under the authoritative deterministic edit-set convention. Other edits are non-reference operations, not automatically collateral. Collateral is separately counted only for unique, token-visible gold and prediction alignments and outside gold token/boundary/ordinal loci. Correct identity gold edit sets may be empty: any new visible edits then count as collateral. Ambiguous or whitespace-only loci are unavailable. Scored N is shown.

| Added pass | Changed | Unchanged | Introduced token edits | Edits / sentence | Useful reference edits | Non-reference edits | Collateral / unique locus N |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 188 | 5009 | 188 | 0.036175 | 20 | 168 | 152/5154 |
| 3 | 14 | 5183 | 14 | 0.002694 | 3 | 11 | 3/5154 |
| 4 | 5 | 5192 | 5 | 0.000962 | 1 | 4 | 2/5154 |
| 5 | 5 | 5192 | 5 | 0.000962 | 2 | 3 | 1/5154 |

## Reviews and artifact preservation

Methodology review: **PASS**. Reproducibility review: **PASS**. See [methodology review](GEC_FIVE_PASS_METHODOLOGY_REVIEW.md) and [reproducibility review](GEC_FIVE_PASS_REPRODUCIBILITY_REVIEW.md).

All 112 protected application/GEC source/generator resource files match before/after/final hashes. All prior single-pass artifacts remain byte-identical. Five-pass outputs: [predictions](GEC_FIVE_PASS_PREDICTIONS.csv), [iteration metrics](GEC_FIVE_PASS_ITERATION_METRICS.csv), [tag metrics](GEC_FIVE_PASS_TAG_METRICS.csv), [SME focus](GEC_FIVE_PASS_SME_FOCUS.md), [transition counts](GEC_FIVE_PASS_TRANSITIONS.csv), [machine-readable metrics](GEC_FIVE_PASS_METRICS.json).

Reproduce from workspace root with existing frozen single-pass artifacts; inference refuses to overwrite existing five-pass facts/trace:

```powershell
& Filly/backend/.venv/Scripts/python.exe -B Filly/scripts/evaluation/five_pass_effect.py
& Grammar-Error-Correction/.venv/Scripts/python.exe -B Filly/scripts/evaluation/score_five_pass_effect.py
& Grammar-Error-Correction/.venv/Scripts/python.exe -B Filly/scripts/evaluation/report_five_pass_effect.py
```

**Recommendation is analytical only. Production model/configuration modified: NO. Training performed: NO. Dataset modified: NO. No evaluation beyond P5 was run.**
