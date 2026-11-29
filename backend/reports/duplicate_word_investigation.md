# FILLY Duplicate-Word Investigation

## Executive Finding

**The strongest confirmed explanation is restricted synthetic coverage and a
large gap on the constructed DEV stress suite.** Training duplicate errors cover only **15 function
words**. All official DEV duplicate tokens were seen during training. On 100
new development-source corruptions, the real checkpoint repaired **23/100** in
one pass and **26/100** in five; **0/64 unseen-word duplicates** were repaired.
This demonstrates low repair on broader constructed development patterns. The
exact cause of the user's unprovided ten-case result remains unverified.

The historical high score is real for its narrow synthetic sample. The reported
duplicate F0.5 is an exact correction-label score on **75 sampled synthetic
test rows**, not a full-test census or a real-world benchmark. Recall in that
sample was 89.33%, so F0.5 masking recall near 30% is **not** the explanation
supported by these artifacts.

Current GEG code deliberately restricts duplication to a small function-word
list and excludes first/last generator tokens and punctuation-attached tokens.
The user's ten sentences were not supplied with the request;
the reported 3/10 is an unverified diagnostic observation, not a tuning set.

No model, threshold, production inference default, normalization, frontend,
training split, or historical thesis metric was changed. No training, commit,
push, or new final-test inference was performed.

## Baseline and Evidence Plan

All three repositories were on `main`:

| Repository | HEAD |
|---|---|
| FILLY | `c86f4fd2f6813f675c175e32aa15149a18f50cc0` |
| GEC | `c054c64c15d665d13f152bc495bd58ee84b1c1d1` |
| GEG | `bae14dac955a6f22d84c32e2f35d0c6f4eeb69ab` |

`duplicate_word_baseline.json` records the initial branch, HEAD and short status
for each repository, including substantial pre-existing modifications.
`duplicate_word_plan.md` records evidence gates and bounded worker assignments.
The planner used three investigators and one subsequent independent reviewer;
there were no recursive reviewers or training workers.

The checkpoint is `Filly/best.pt` (4,031,071,803 bytes), SHA-256
`4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09`.
It is selected Stage 3, with 1,913 labels and vocabulary hash
`f9f585732da3bf7a9a8206ebf0a7edfde48068cef3364967795692ca99cf7664`.
Encoder/tokenizer: `jcblaise/roberta-tagalog-large`, pinned revision
`acb6b204dfb1afdd7476eae5da234cbcf8899846`; backend Transformers 5.16.1.
The production manifest identity is
`5a07eb31e98ce5c8b0630640d78c3a3480e18c8ab100e7bd32d9fdc416b6d772`.

The current dirty working tree defaults to **one pass**, both in settings and
`GECService`. Earlier reports describe five passes. Five-pass results in this
investigation are explicitly requested diagnostic runs or saved historical
outputs, not a claim that the current default is five.

## Metric Audit

| View on same 75 rows | TP | FP | FN | P | R | F0.5 | Correct final text |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stored decoded correction labels | 67 | 2 | 8 | .971014 | .893333 | .954416 | 69/75 |
| Stored raw argmax labels, supplementary | 72 | 5 | 3 | .935065 | .960000 | .939948 | Not decoded output |
| Recomputed final-output edits | 69 | 0 | 6 | 1.000000 | .920000 | .982906 | 69/75 |

There are 75 gold duplicate deletions and 69 emitted deletion labels. The
synthetic-test population has 6,860 rows in this generation stratum, but these
are **sample results**, not 6,860 observed predictions. The independent formula
`1.25 * P * R / (0.25 * P + R)` matches the implementation and stored value.

The historical artifacts do not store duplicate-category ERR. A separately
labeled diagnostic ERR uses `1 - residual token edits to TARGET / initial token
edits to TARGET`: initial errors 75, residual errors 6, ERR .92. This is not a
replacement or revision of thesis metrics. A wrong substitution is counted as
one residual edit, rather than automatically counting both FP and FN as two
remaining errors.

## Evaluator Audit

**VALID for its declared scoring views. No implementation bug found.**

The authoritative scorer is
`Grammar-Error-Correction/src/filly_gec/evaluation/edit_metrics.py`.
`correction_tag_metrics` requires the exact non-KEEP label at its gold source
position. `edit_tag_metrics` is detection only and does not verify the emitted
correction. `final_output_edit_counts` compares source-relative edit multisets
derived from the final source/reference/prediction strings.

The saved category score is correction-label scoring grouped by the input row's
generation tag. It is not global deletion precision across all categories or a
sentence-exact score. Two correct strings lose exact-label credit because the
model deletes the other identical token of the pair; final-output scoring gives
them credit. This ambiguity lowered the stored score and did not inflate it.

The new regression suite covers correct deletion, missed deletion, identity
false deletion, over-deletion, two sites, partial correction, triple repeats,
equivalent token slots, and independent F0.5 arithmetic. All 11 cases pass.
See `duplicate_evaluator_findings.md` and `duplicate_evaluator_counts.json` for
raw counts, provenance hashes, overall saved metrics, and exact scoring rules.

## Dataset Audit

The four staged production copies were found under
`Grammar-Error-Correction/defense_prereqs/gec_cpu/production-data`.
They match the checkpoint-bound production descriptor hashes:

| View | Rows | SHA-256 |
|---|---:|---|
| Stage 2 TRAIN | 464,800 | `4171732145483e35f6670b2932828bc87af739d5ff8fc67f6327db2a6eb76d57` |
| Stage 3 TRAIN | 235,200 | `53113e24278fd0bbaff66243c2308cf1e1b12741fee02aba8199718be6bc2ed3` |
| Stage 2 DEV | 99,600 | `701e60059eb02ba58ece11c38c309ab2986e02e42150dbf55746086e44658082` |
| Stage 3 DEV | 50,400 | `5a20d0e81c60791f537207635e74d89b1a57c49e371d65d67ab141ab19ef353e` |

The checkpoint records Stage 3 consumption of 235,200 TRAIN rows (116,200
errorful, 119,000 identity) and 50,400 DEV rows. The contract records 99,600
Stage 2 plus 50,400 Stage 3 synthetic-test rows. Test-side row counts from prior
reports are distinguished from freshly recomputed TRAIN/DEV statistics.

| View | Duplicate rows | Share of all rows | Unique duplicated forms/bigrams |
|---|---:|---:|---:|
| Stage 2 TRAIN | 25,497 | 5.4856% | 15 / 15 |
| Stage 3 TRAIN | 6,374 | 2.7100% | 15 / 15 |
| TRAIN union | 31,871 | 4.5530% | 15 / 15 |
| Stage 2 DEV | 5,458 | 5.4799% | 15 / 15 |
| Stage 3 DEV | 1,364 | 2.7063% | 15 / 15 |
| DEV union | 6,822 | 4.5480% | 15 / 15 |
| Historical synthetic-test population | 6,860 | 4.5733% | Not freshly scanned |

All **38,693 available TRAIN/DEV duplicate rows** pass GEG operation replay and
canonical GEC `align_pair`; each supplies one executable DELETE. The 20-row
duplicate-specific export records the operation, both texts, source tokens,
gold token labels, spans, reconstructed target, and provenance. All four views
use the same 15 casefolded duplicate forms and bigrams: official DEV has **6,822
seen / 0 unseen** duplicate-token occurrences. It cannot measure unseen-word
duplicate generalization.

The forms are `ang, ng, mga, sa, at, na, ay, si, ni, kay, para, kung, dahil,
nang, upang`. In Stage 3 TRAIN, `sa`, `na`, `ng`, and `ang` account for
4,249/6,374 (66.66%) duplicate rows. Mean target lengths are 25.74 / 25.72 words
in Stage 2 / Stage 3 TRAIN, so the data are not predominantly very short
sentences. The restriction is lexical and structural, rather than simply too
few duplicate examples or uniformly short inputs.

Duplicate-specific unique sentence counts (NFC, casefold, collapsed whitespace):

| View | Unique erroneous duplicate SOURCE | Unique clean duplicate TARGET |
|---|---:|---:|
| Stage 2 TRAIN | 25,497 | 24,237 |
| Stage 3 TRAIN | 6,374 | 6,289 |
| Stage 2 DEV | 5,458 | 5,169 |
| Stage 3 DEV | 1,364 | 1,345 |

The independent fast identity projection finds repeated token cores in
1,046/119,000 Stage 3 TRAIN identity rows and 199/25,500 DEV identity rows.
Literal repeated whitespace surfaces occur in 769 and 149 rows, respectively.
Of these, 225 TRAIN and 37 DEV rows repeat one of the 15 generator contexts at
an eligible position. This is overlapping repetition-pattern KEEP supervision;
it does not establish label contradiction on the same input or wrong linguistic
gold. Thirteen TRAIN and five DEV repeated identity targets are also duplicate
gold targets, whose generated input has one extra occurrence. Human review is
required before changing those references.

## Label-Frequency and Gold Audit

Within the duplicate-row subset, canonical token counts are:

| View | DELETE | KEEP | DELETE share of these token labels |
|---|---:|---:|---:|
| Stage 2 TRAIN | 25,497 | 711,952 | 3.46% |
| Stage 3 TRAIN | 6,374 | 177,983 | 3.46% |
| Stage 2 DEV | 5,458 | 152,717 | 3.45% |
| Stage 3 DEV | 1,364 | 37,999 | 3.47% |

These are executable labels on duplicate rows, not a global label census.
Other edit categories can also require DELETE; row-level generation-tag
frequencies must not be substituted for global token-label counts. The
full tagged caches were not available for a global KEEP-versus-all-label audit.
The inspected loss uses masked, unweighted correction cross-entropy and
detection cross-entropy with weight 1.0. The loader permutes examples by seeded
epoch; no DELETE-specific oversampling or class weighting was found. Imbalance
as a causal explanation remains unproven.

## Distribution Analysis

P1 final-output duplicate-edit recall on the new stress suite:

| Group | Correct duplicate edits / gold | Recall |
|---|---:|---:|
| Function-word targets, heuristic list | 23/50 | 46.0% |
| Content-word targets | 0/50 | 0.0% |
| Interior function | 17/20 | 85.0% |
| Interior content | 0/20 | 0.0% |
| Initial function | 0/15 | 0.0% |
| Initial content | 0/15 | 0.0% |
| Final content | 0/15 | 0.0% |
| Punctuation-context function | 6/15 | 40.0% |
| One subword | 23/87 | 26.4% |
| Two subwords | 0/5 | 0.0% |
| Three or more subwords | 0/8 | 0.0% |
| Short (at most 15 correction tokens) | 9/50 | 18.0% |
| Long (at least 25 correction tokens) | 14/50 | 28.0% |
| Adjacent to punctuation | 6/33 | 18.2% |
| No adjacent punctuation | 17/67 | 25.4% |
| Seen duplicate form in Stage 3 TRAIN | 23/36 | 63.9% |
| Unseen duplicate form in Stage 3 TRAIN | 0/64 | 0.0% |

The two-copy subword counts agree for all generated sites, and all 100 gold
deletions align and replay exactly. Multi-subword misses do not establish a
subword-alignment bug: lexical class and position are correlated, and even
64/87 one-subword cases are missed. Function/content classification is a fixed
heuristic, not a POS gold annotation. Stage 2 parent and Stage 3 TRAIN contain
the same 15 forms, so seen/unseen classification is unchanged for their union.
CSV occurrence counts explicitly use Stage 3.

## Leakage Audit

TRAIN/DEV comparisons use artifact-bound data. Synthetic-test rows were not
opened: the local recovery instructions explicitly exclude test access. Prior
published full-scan integrity findings are inherited evidence, not a new scan.
No split or dataset generation ordering was changed.

Across all 700,000 TRAIN and 150,000 DEV rows, shared unique key counts are:

| Key | Shared unique values |
|---|---:|
| Pair ID | 0 |
| Clean ID | 0 |
| Source document ID | 0 |
| Normalized clean TARGET text | 0 |
| Normalized erroneous SOURCE text | 8 |
| Normalized SOURCE/TARGET pair | 0 |

Normalization here is NFC, casefolding, and whitespace collapse. The eight
SOURCE collisions do not have the same full SOURCE/TARGET pair. These are
full-corpus TRAIN/DEV counts, not duplicate-only leakage evidence.

The separate exact-candidate near-overlap audit compares all 29,906 unique
duplicate TRAIN targets with 6,387 unique duplicate DEV targets. At Unicode
word-3-gram-set Jaccard >= .90, it finds **one near pair**, involving the same
Spider-Verse text with comma-formatting variation, and **zero raw exact target
overlaps**. This is a near-surface formatting pair, not evidence of pervasive
semantic leakage. Test overlaps are inherited only from the earlier published
integrity report. Semantic paraphrase leakage and fresh test near-overlap were
not independently ruled out.

Stage 2 and Stage 3 intentionally reuse clean sources **within** a split:
120,188 clean IDs in TRAIN and 25,865 in DEV. That curriculum reuse is not
cross-split contamination.

## GEG Audit

`Grammar-Error-Generator/src/geg/generators.py::_duplicate` emits candidates
only when `token.core.lower()` belongs to `PROVISIONAL_FUNCTION_CONTEXTS`, the
token has no prefix or suffix, and its index is neither first nor last. It
inserts a space and an exact copy immediately after the selected word. Each
candidate contains one duplication, not a repeated phrase. Candidate enumeration
does not itself imply uniform sampling in the final dataset.

The generation operation is `duplicate`, the registered GEG tag is `$DELETE`,
the error family is `duplicate_word`, and executable GEC removal also uses
`$DELETE`. The inserted-copy removal span stored by GEG and the source position
chosen by GEC alignment must be distinguished: identical words permit more than
one surface-equivalent deletion. No unconditional duplicate postprocessor was
introduced.

Independent inspection of all 20 exported training examples finds canonical
alignment deletes the **original first copy in 13** and the **inserted second
copy in 7**; all 20 GEG and GEC replays match TARGET exactly. Thus it is wrong
to assume the inserted second occurrence always receives DELETE. The per-row
assignments are in `duplicate_twenty_example_trace.json`.

The measured scope is 100% of duplicate TRAIN/DEV rows using these 15 forms;
there are no generated content-word, phrase, or case-variation duplicates in
this category. All inserted surfaces match `space + original token`. The main
audit's lexical word-position counts occasionally identify an initial/final
word even though the generator excludes its first/last whitespace token; these
are different token definitions. They must not be used as evidence of a new
generator-boundary bug. No claim of uniform token sampling is made: the four
dominant Stage 3 TRAIN forms account for 66.66% of the rows.

The follow-up recomputation with **GEG's own whitespace tokenization** places
all 38,693 TRAIN/DEV duplicate loci in the interior, with zero first/last-token
loci. Content, phrase and case-variation counts are zero by construction;
all rows have one intended generated error rather than mixed generated errors.

## Model Prediction Analysis

The actual predictor adds **0.2** to KEEP's correction probability before argmax
and forces KEEP if the separate detection probability is below **0.5**. The API
edit confidence is detection confidence, not correction-tag probability.
Top-k diagnostics must therefore report raw correction probabilities separately
from these decoding gates. No thresholds were tuned.

The real pinned checkpoint made 600 forwards on 120 cases in 219.55 CPU seconds,
with zero case errors, eval mode and inference mode verified. At the **200
positions across both copies** of 100 generated sites, raw argmax was DELETE
24 times; KEEP-adjusted argmax and decoded DELETE occurred 23 times. DELETE was
in top five at 103 positions; the detection gate blocked zero adjusted DELETEs.
Of 77 missed sites, only one had a raw DELETE suppressed by the KEEP bonus;
39 had DELETE outside the top five at both copies. The model generally prefers
KEEP or another operation, rather than merely falling just below a detection
threshold. Lowering a threshold is not an evidence-supported main remedy.

Canonical gold assigns 100 DELETE positions, of which 20 match the decoded tag;
three more surface-correct repairs delete the other identical occurrence.
Both-copy top-k, raw KEEP/DELETE probabilities, detection probabilities, token
labels and source provenance are saved in `duplicate_inference_predictions.jsonl`.

## False Negatives and False Positives

The P1 stress misses are **50 content-word cases plus 27 function-word cases**.
All 64 unseen duplicate forms fail; the 13 seen-form misses additionally show
that lexical familiarity alone is insufficient. All 30 sentence-initial cases
fail, while matched interior groups give 17/20 function versus 0/20 content.
All 13 multi-subword cases fail, but the confounding factors above prevent a
causal subword claim. `duplicate_word_failures.csv` contains every non-exact
case/pass with input, gold, output, token frequency, pieces, length, context,
confidence/top-k, counts, and provenance; indicators are not forced into
mutually exclusive causes.

Among the 20 identity controls, 18 are preserved. Two corpus identities contain
`na na` and `sa sa`; the model removes the repetition. These score as FP against
the stored identity gold, but their communicative intent is unverified and the
deletions may be sensible grammatical repairs. They are **not confirmed false
deletions of intentional repetition**. This limitation prevents claiming that
the suite establishes safety for rhetorical repetition or hyphenated Filipino
reduplication. No threshold sweep or broad DELETE oversampling was undertaken.

## Five-Pass Analysis

Saved predictions on the same 75 historical duplicate rows give:

| Pass | Duplicate edit recall | Exact TARGET | TP | FP | FN | F0.5 | Diagnostic ERR |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | .92 | 69/75 | 69 | 0 | 6 | .982906 | .92 |
| 2 | .92 | 63/75 | 69 | 6 | 6 | .920000 | .84 |
| 3 | .92 | 63/75 | 69 | 6 | 6 | .920000 | .84 |
| 4 | .92 | 63/75 | 69 | 6 | 6 | .920000 | .84 |
| 5 | .92 | 63/75 | 69 | 6 | 6 | .920000 | .84 |

Later passes preserve the 69 correct deletions but add six collateral edits.
The service fixes sentence slots before the loop and retokenizes each slot's
current text each pass. Existing tests confirm dependent pass inputs and exact
edit replay. These findings do not establish segmentation as the cause of
duplicate misses, and the five-pass configuration was not changed.

The new stress suite has duplicate-edit recall **23%, 26%, 26%, 26%, 26%** after
passes 1 through 5. Exact clean output is **23, 23, 26, 26, 26 / 100**; pass 2
contains three duplicate repairs accompanied by collateral differences. Thus
five passes recover only three extra sites and do not solve unseen-word failure.

## Stress Suite

The suite is **100 newly injected duplicate corruptions plus 20 identity
controls**, from clean Stage 3 DEV identity rows only. Selection is deterministic
SHA-ranked with seed 42, distinct clean IDs, and recorded original row/document
provenance. Fifty targets are function words, fifty content words; fifty short,
fifty long. Six prespecified position/context strata cover initial, interior,
final, and punctuation contexts. Subword groups are measured after selection
and are not balanced (87 one-piece, 13 multi-piece); phrase duplication and
capitalization variation are not covered in this first suite.

An independent pre-inference gold check found one canonical curly-apostrophe
replay failure. That candidate was deterministically rejected and replaced by
the next eligible SHA-ranked candidate, before model inference. The rejection
reason and initial audit are retained. All final 100 corruptions have one
canonical DELETE and exact replay; all 20 controls have KEEP-only gold. No
model-success filter was used. The sealed case hash is
`ae6680ea78851303ac1d9c3fd0ac158d5c89408f734d549e3aac48dafb50be16`.

| Evaluation view, final-output edit scorer | TP | FP | FN | P | R | F0.5 | Exact correction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical synthetic sample P1, 75 rows | 69 | 0 | 6 | 1.0000 | .9200 | .9829 | 69/75 |
| New corruptions P1, 100 rows | 23 | 29 | 77 | .4423 | .2300 | .3734 | 23/100 |
| New corruptions P5, 100 rows | 26 | 27 | 74 | .4906 | .2600 | .4167 | 26/100 |
| Stress P1 including 20 identity controls | 23 | 31 | 77 | .4259 | .2300 | .3639 | 41/120 total exact |
| Stress P5 including 20 identity controls | 26 | 29 | 74 | .4727 | .2600 | .4063 | 44/120 total exact |
| User's ten manual examples | Unavailable | Unavailable | Unavailable | Unavailable | Unverified ~.30 | Unavailable | Reported ~3/10 |

Primary category-row precision counts all collateral edits on those sentences.
The secondary **deletion-operation-only** view on the 100 corruptions is
TP=23, FP=0, FN=77, P=1.0, R=.23, F0.5=.599 at P1. Including identity controls,
DELETE-only TP=23, FP=2, FN=77, P=.92, R=.23, F0.5=.575. High deletion precision
does not make the full corrected sentence reliable: non-delete collateral
edits lower the primary precision. New-corruption diagnostic ERR is .14 at P1
and .16 at P5; with controls it is .12 and .14. These are diagnostic edit-distance
reductions, not revised thesis ERR values.

## Root Causes

| Finding | Status | Evidence | Impact |
|---|---|---|---|
| Restricted synthetic coverage | CONFIRMED | 31,871 TRAIN duplicate rows, only 15 forms; all 6,822 DEV tokens seen | Benchmark does not test broad lexical generalization |
| Large model generalization gap | CONFIRMED | New DEV stress 23/100 P1; 0/64 unseen and 0/50 content | Strongest explanation consistent with manual observation |
| Zero initial repairs in constructed stress suite | CONFIRMED descriptive result | 0/30 initial vs 17/20 interior-function corrections | Position and lexical context are not fully crossed; no causal boundary claim |
| F0.5 merely hiding ~30% benchmark recall | RULED OUT for saved sample | Stored label R=.8933; output R=.92 | Not the observed discrepancy's explanation |
| Evaluator formula/output matching bug | RULED OUT for audited cases | Independent counts, 11 regressions; two valid other-slot deletions penalized by tag scoring | Clarify score view; retain historical scores |
| Executable duplicate-label/replay mismatch | RULED OUT in available duplicate rows | 38,693 TRAIN/DEV pairs align/replay; final stress 100 replay | Does not certify linguistic gold correctness |
| Linguistic gold correctness | POSSIBLE quality problem / unverified | Replay proves string reproduction, not grammaticality or accidental versus intentional repetition | Requires Filipino review; no automatic gold rewrite |
| Threshold/detection gate is the main bottleneck | RULED OUT on stress run | 0 gate-blocked DELETEs; only 1 KEEP-bonus suppression among 77 misses | No threshold change justified |
| Five passes solve misses | RULED OUT | Recall .23 to .26; unseen stays zero | Preserve current configuration; no claimed cure |
| Later-pass collateral damage | CONFIRMED in historical sample | Exact 69 to 63, duplicate recall unchanged | Score intended edits and final strings separately |
| Pervasive exact TRAIN/DEV leakage | RULED OUT for audited clean/doc/pair keys | Zero shared clean/doc/target/pair; one duplicate near-formatting pair | Does not explain broad contrast |
| Test near/semantic leakage | POSSIBLE / unaudited | Test rows not opened; earlier report is inherited evidence | No fresh test-side claim |
| Class imbalance contributes | POSSIBLE | KEEP dominates duplicate-row token labels; no global label census/ablation | Not enough evidence for loss weighting |
| Multi-subword difficulty | LIKELY association, causality unproven | 0/13 multi-piece; all replay and piece maps valid | Needs crossed coverage experiment, not tokenizer replacement |
| Corpus identity repetition conventions/quality | POSSIBLE | Two controls store repetitions as clean | Requires human gold review before false-positive claims |
| Normalization is necessary to cause these failures | RULED OUT | New stress ran raw directly through GEC | No normalization modification or blame |
| Fixed segmentation causes the main gap | Unsupported on measured suite | One-pass unseen failures already present; fresh segmentation count changes on 0 stress cases across all passes | No segmentation change justified |

## Remediation Implemented

Implemented deterministic development stress generation, provenance and gold
admissibility checks, real-checkpoint both-copy top-k/five-pass tracing,
duplicate-specific data/leakage audits, final-output scoring, failure CSVs, and
focused regression coverage. These improve the ability to detect and evaluate
the coverage problem; **they do not improve the deployed model's recall**.

No safe production remedy is demonstrated without new supervision and a bounded
training comparison. The model rarely selects DELETE for unseen constructions;
loosening thresholds would not supply that missing behavior. Changing GEG alone
would not change this already-trained checkpoint. Therefore no production
generator, decoder, tokenizer, segmentation, normalization, frontend, default
pass count, or thesis metric was changed.

`duplicate_training_experiment.md` specifies a proposed 3,200-row TRAIN-only
pilot: 800 identity replay rows, 800 other-category rows, 1,600 new balanced
duplicate examples; one seed/epoch and at most 100 optimizer updates from the
verified Stage 2 parent under the native Stage 3 contract. It includes the
training command shape, absent prerequisites, runtime cap, DEV-only selection,
confirmation split, and collateral-damage acceptance criteria. No training
examples were generated for that pilot and no training was launched.

## Before vs After

Production behavior is unchanged. Consequently no accuracy gain is claimed and
no new final-test evaluation was warranted. Historical baselines and development
diagnostics are evidence, not an after-treatment score.

| Metric / fixed development baseline | Before | After | Delta |
|---|---:|---:|---:|
| Stress duplicate-row P1 precision | .4423 | Unchanged | 0 by construction |
| Stress duplicate-row P1 recall | .2300 | Unchanged | 0 by construction |
| Stress duplicate-row P1 F0.5 | .3734 | Unchanged | 0 by construction |
| Stress duplicate-row diagnostic ERR | .1400 | Unchanged | 0 by construction |
| All-120 stress P1 precision / recall / F0.5 | .4259 / .2300 / .3639 | Unchanged | 0 by construction |
| All-120 stress diagnostic ERR | .1200 | Unchanged | 0 by construction |
| Overall official GEC / major categories after model remediation | No remediation run | Not applicable | Not measured |

Unchanged means the production checkpoint and code bytes were preserved, not a
second accuracy experiment. The existing overall stratified saved label score
is TP=3,055, FP=376, FN=675, P=.890411, R=.819035, F0.5=.875158; its weighted
test estimate is P=.900409, R=.823146, F0.5=.883817. No new overall/test score is
claimed. Since no production behavior changed, there is no proposed accuracy
gain whose collateral damage can yet be measured; the pilot must supply that
comparison on DEV before acceptance.

For major-category context, aggregating the existing stratified **label-score**
counts by registered generation family yields these historical F0.5 baselines:
ng/nang .977337, enclitics .967557, hyphen .972763, spacing .968992,
morphology .780642, punctuation .768428, casing .992547, missing word .671806,
and pronoun .990502. These are saved-sample views, not new measurements or
development acceptance scores. All remain unchanged because no production
model/decoder change was made; `duplicate_historical_category_baseline.json`
retains their raw counts. A proposed trained replacement still needs a new
DEV-based collateral-damage experiment.

## Regression Tests

See `duplicate_regression_results.md` for exact commands and results, including
the pre-existing one-pass versus five-pass API expectation failures and the
passing explicitly configured five-pass API check.

Final focused suites: **28 passed**. Broader backend with explicit
`GECTOR_ITERATIONS=5`: **171 passed, 2 skipped**, followed by the additional
passing import-isolation and manifest-integrity regressions in the final focused run. Existing GEG:
**25 passed**; existing GEC: **36 passed**. The default-config broader baseline
had **3 failed, 142 passed, 2 skipped**, all three failures expecting five passes
instead of the pre-existing one-pass default. No unrelated tests were edited.

## Files Changed

Only new investigation scripts, tests, and report artifacts are part of this
task. [The complete per-file inventory](duplicate_file_inventory.md) lists every
file and purpose; [the machine manifest](duplicate_files_manifest.json) records
sizes and SHA-256 hashes (excluding the manifest's self-reference).

| New file under `backend/` | Purpose |
|---|---|
| `scripts/audit_duplicate_data.py` | Hash-bound TRAIN/DEV support, labels, exact overlap, 20 duplicate examples |
| `scripts/audit_duplicate_identity_repeats.py` | Fast sentence uniqueness, GEG boundary positions and identity repetition review |
| `scripts/audit_duplicate_near_overlap.py` | Explicit duplicate-category surface near-overlap search |
| `scripts/diagnose_duplicate_inference.py` | Deterministic DEV stress preparation, real model top-k/pass traces and provenance |
| `scripts/summarize_duplicate_diagnostics.py` | Read-only final-output rescoring, grouped statistics and failure CSVs |
| `tests/test_duplicate_evaluation.py` | TP/FP/FN, partial edits, identical-slot ambiguity, formula |
| `tests/test_duplicate_data_audit.py` | GEG replay, canonical tags, coverage, identity eligibility and import isolation |
| `tests/test_diagnose_duplicate_inference.py` | Actual candidate discovery/insertion, deterministic selection and gold replay |
| `tests/test_duplicate_diagnostic_summary.py` | Collateral damage and fail-closed trace scoring |
| `tests/test_duplicate_near_overlap.py` | Indexed retrieval checked against brute force |
| `reports/duplicate_word_investigation.md` | Integrated research report |
| `reports/duplicate_training_experiment.md` | Unexecuted bounded remediation experiment |
| `reports/duplicate_regression_results.md` | Exact commands, outcomes and pre-existing failures |
| `reports/duplicate_review.md` | Single independent scientific/engineering review |

The inventory separately lists every raw/enriched trace, stress case manifest,
selection-rank/rejection sidecar, data/evaluator JSON/CSV, failure CSV and git/hash
record. Approximate inference runtime is not substituted for unknown data-audit
runtime: the full 850,000-row data scan duration was not recorded. The raw model
trace is preserved; the enriched trace adds only a derived KEEP-bonus margin at
200 focus positions, without changing any pass output.

The initial dirty-tree record identifies unrelated changes, which were preserved.
Final verification finds **zero changes in 136 protected production source
files** and **zero mismatches across the 14 evaluator-evidence hashes**.

The single independent review found **no blocking scientific or engineering
issue**. Its scope and remaining non-blocking runner hardening note are recorded
in [duplicate_review.md](duplicate_review.md). No recursive review loop was run.

## Remaining Limitations

- The ten manual examples and intended corrections were not included. Their
  structure, correctness, and recall cannot be independently reproduced.
- No new final-test inference, test-based selection, or expensive training was
  performed; original synthetic-test rows remain locked.
- A synthetic development stress suite is diagnostic evidence, not human
  validation of all Filipino grammatical conventions or real-world prevalence.
- Broad source-data quality concerns do not establish a duplicate-specific
  cause without corresponding duplicate evidence.
- Subword strata are measured but not balanced; phrase duplication, controlled
  proper-noun neighborhoods and capitalization variants need a larger held-out
  development suite. Function/content labels are heuristic.
- No expert-validated intentional-repetition set was available, so deletion
  precision on corpus identity controls is not a linguistic safety guarantee.
- Global executable-label frequencies and independently recomputed final-test
  lexical/subword distributions remain unavailable; all reported scopes are
  explicit.

## Git State

The baseline is `duplicate_word_baseline.json`; final `git status --short` and
`git diff --stat` are saved in `duplicate_git_state.txt`. No commit or push.

Global FILLY `git diff --check` reports CRLF/trailing-whitespace diagnostics in
pre-existing dirty files, including settings, services and API tests. Those files
were not edited by this task. Scoped checks and a separate new-file whitespace
audit are recorded in `duplicate_checks.json`; unrelated whitespace was not
rewritten to obtain a global pass.
