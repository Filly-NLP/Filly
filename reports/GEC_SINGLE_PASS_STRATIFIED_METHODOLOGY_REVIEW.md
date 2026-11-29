# Independent methodology review: stratified single-pass TEST evaluation

**Verdict: PASS for the requested bounded, seeded stratified single-pass diagnostic evaluation.** This verdict applies to the 5,197 sampled rows and the stated population-weighted estimate; it does not certify a full 150,000-row TEST evaluation or a raw-decoder-matched DEV comparison.

## Scope and evidence reviewed

I reviewed the frozen sample manifest and run facts, `stratified_single_pass.py`, `score_stratified_single_pass.py`, the completed evaluation and SME-focus reports, scored-row metrics, the Stage-3 trainer and correction scorer, and the diagnostic fixture checks. I performed no inference and made no production changes.

## Review findings

| Criterion | Result | Evidence and boundary |
| --- | --- | --- |
| One pass only | PASS | Each original source sentence slot is sent through one batched prediction. The same-forward raw-argmax observer is read-only and does not alter decoding. Outputs are not fed back as model inputs. The trace records one pass per row; the final report records 5,319 model sentence slots for 5,197 source rows. |
| Deterministic sample before inference | PASS | Seed 42 and stable SHA256 ranking by stratum and pair ID select each stratum independently. The manifest was written and hashed before model loading. Its SHA256 is `311e23cc54f029e9fb61e5235f50c21c51f5224f024cfb2fb280839480cdd4e0`. |
| Quota reconciliation and tag coverage | PASS | 2,250 priority rows, 1,447 other errorful rows, and 1,500 identity rows total 5,197. The 353-row shortfall is entirely due to six strata with fewer rows than requested; all available rows were used, with no substitutions. All 39 error tags have a scored summary. The rare strata with N=1, 3, 6, 14, or 72 are correctly shown with their actual support. |
| Gold-label validity | PASS | `preprocess_records` and exact SOURCE-to-TARGET roundtrip admitted all 5,197 selected rows without quarantine. The offline scorer verifies production and gold correction-token strings match. Eight gold labels outside the checkpoint vocabulary retain a false-negative contribution rather than being discarded; an emitted non-KEEP prediction also counts as a false positive. |
| Correction-label scoring | PASS, with comparison limits | `correction_tag_metrics` uses the authoritative exact-label TP/FP/FN semantics; wrong non-KEEP labels count as FP and FN, and KEEP/KEEP positions do not inflate edit scores. The report distinguishes production threshold-decoded labels from raw correction-head argmax captured on the same forward. The raw-head TEST score is the closest comparison to trainer DEV metrics; the trainer's `_evaluate` itself was not rerun because it performs new model forwards. |
| Population weighting | PASS | For each mutually exclusive tag or identity stratum, the scorer uses `W_h = population_N_h / sampled_N_h`, applies weights to TP/FP/FN, then derives precision, recall, and F0.5. The weights sum to 150,000. Identity false-positive labels are included in all-row precision. No per-tag F-scores are averaged. |
| Identity and sentence metrics | PASS | Identity preservation is counted against exact SOURCE equality; false-edit rate is its complement, and actual changes, unwanted label edits, and output errors are separately reported. All 5,197 outputs succeeded, so output-level score coverage is 100% of population weight. |
| Intended-locus and SME diagnostics | PASS, operational definitions | SME categories only determined sample allocation. Gold correctness comes from SOURCE/TARGET. Intended repair and collateral metrics require unique optimal source-relative alignments, with scored/unavailable denominators. Missing-word identity and boundary come from the actual token diff. Collateral counts extra edits outside gold loci; wrong operations at gold loci are classified as wrong corrections. Morphology mismatch is a reference-surface mismatch, not a new plausibility judgment. |

## Interpretation limits

The result is a stratified diagnostic score and a weighted TEST estimate, not an observed full-test score. The deterministic within-stratum design supports the stated weighted estimate, but the rare-tag rates have low support and no confidence intervals are reported. They should not be read as stable tag rankings.

The test primary score uses the production decoder, including KEEP confidence and detection gating, while DEV F0.5 uses raw correction-logit argmax. The same-forward raw-head score removes that decoder difference, but the data/runtime policies still differ: Stage-3 DEV has 50,400 rows including 25,500 identities, while TEST has 150,000 rows including 25,500 identities; the test service also segments rows into sentence slots and runs CPU FP32. The reported difference is therefore descriptive, not a matched-condition generalization estimate. The previously supplied iterative DEV sentence-exact and identity metrics are correctly excluded as raw single-pass baselines.

The supplementary output-edit-set F0.5 follows the repository's deterministic alignment tie-break and includes ambiguous alignments. The report labels it operational and separate from unique-path intended/collateral diagnostics; it should not be interpreted as a locus-reliability score.

The scorer's focused fixture checks cover unique/ambiguous alignments, collateral versus intended edits, wrong pronoun, missing-word position, casing positions, and weighted count aggregation; the run owner reports these checks passed. No additional model calls were made for this review.

**Final decision: PASS — bounded stratified single-pass methodology. Full TEST quality evaluation and iterative/multi-pass evaluation remain unperformed.**
