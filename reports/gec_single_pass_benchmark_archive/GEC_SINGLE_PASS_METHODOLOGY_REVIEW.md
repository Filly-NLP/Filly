# FILLY single-pass methodology review

**Review result: PASS for the bounded single-pass benchmark and required runtime stop.** The full TEST quality evaluation was not run, so this review does not certify TEST correction quality or per-tag outcomes.

## Scope and outcome

I reviewed `single_pass_test_eval.py`, the final benchmark facts and reports, and the authoritative production, training, HPO, and evaluation code. The result supports a timing-only decision: 200 deterministic rows were benchmarked, batch size 8 was selected at 6.0223 dataset rows/second, and the linear full-population inference estimate is 6.9236 hours including model loading. The predeclared four-hour limit was exceeded, so stopping before full TEST inference follows the requested gate.

The estimate covers inference and model loading. It excludes preflight, preprocessing, scoring, and artifact writing. The timing sample is balanced across tags rather than weighted to TEST prevalence, and has only 200 rows; its rate is an estimate, not a runtime guarantee. These limitations are disclosed in the evaluation report.

## Checks

| Check | Result | Evidence |
|---|---|---|
| Exactly one pass per timed input | PASS | Each timing trial predicts source sentence slots once, applies those labels to the original source, and reassembles the text. Outputs are not fed back. `correct_iteratively` is not called. |
| Production-path correspondence | PASS | The harness uses the service's sentence segmentation, tokenization, predictor, label application, and gap reassembly operations used by `GECService.correct_once`. It batches slots across rows for timing. |
| Batch equivalence | PASS | Batch 8 matches batch 1 on exact labels and reconstructed output for all 200 rows. Other benchmarked batch sizes also match; batch 128 was skipped. |
| Runtime-based stop | PASS | Estimated 150,000-row inference time is 6.9236 hours, above the four-hour cutoff. Full inference and quality scoring stopped. |
| DEV metric provenance and comparability | PASS WITH LIMITATION | The report distinguishes trainer `_evaluate` token-label metrics from HPO's five-iteration output metrics and does not claim a direct one-pass comparison. `DEV_EVALUATOR_REUSED=NO` is accurate because no full TEST scoring was executed. |
| All 39 tags | CENSUS AND TIMING ONLY | All 39 tags have frozen-population counts and are represented in the timing sample. Full quality support is zero; the per-tag CSV explicitly marks every row `NOT_EVALUATED_RUNTIME_STOP`. |
| Identity handling | CENSUS AND TIMING ONLY | The population census verifies 25,500 identity rows and the timing sample includes 20. No identity quality rate was computed or implied. |
| SME-focused analysis | NOT EVALUATED | The requested pronoun, capitalization, missing-word, and eight morphology groups are identified. SME judgments are used only to select focus areas, not as labels. No quality diagnoses or rankings are claimed. |
| Iterative behavior excluded | PASS | There are no pass-2 through pass-5 measurements, convergence logic, or iterative quality claims. |
| Sample quality kept out of TEST metrics | PASS | The 200 raw traces are marked `BENCHMARK_ONLY`; exact-match booleans are not aggregated or presented as population quality results. Intended-edit and collateral-edit fields remain blank. |

## DEV comparison finding

The supplied DEV correction precision/recall/F0.5 values (0.83879/0.83889/0.83881) come from `training/trainer.py::_evaluate`: raw correction-logit argmax at supervised token positions. The supplied 87.16% sentence exact match and 95.26% identity preservation (4.74% false-edit rate) come from HPO's iterative output evaluation under a five-iteration policy. Production single-pass inference instead uses the existing predictor's KEEP-confidence adjustment and detection threshold, followed by text edits. These are different inference/scoring paths.

The report correctly leaves TEST values unavailable and identifies the repository scorers that a complete evaluation should reuse. The DEV values are contextual; a matching metric implementation alone would not make raw argmax and thresholded single-pass decoding directly comparable. For a clean one-pass output-level comparison, DEV would need to be scored with the same single-pass decoder and output scorer as TEST.

## Coverage and interpretation

The frozen census confirms 150,000 unique rows: 124,500 errorful, 25,500 identity, and all 39 registered tags. The 200-row timing sample contains 180 errorful rows and 20 identity rows, with 1-5 examples for each tag depending on frozen support and the sample cap. This establishes timing representation, not all-tag evaluation.

The reported 6.0223 rate is calculated per dataset row (200 rows / elapsed time); the 200 rows expand to 204 model sentence slots, whose separate rate is 6.1427 slots/second. The evaluation report gives both rates and uses the row rate for its 150,000-row estimate. Calling the primary value `rows/second` would remove the small terminology ambiguity around rows that segment into multiple model slots.

**Final disposition:** methodology is sound for the bounded timing experiment and stopping decision. Full TEST correction metrics, identity behavior, all-tag quality, and SME-priority outcomes remain **NOT EVALUATED**; the 39-tag census and timing sample do not satisfy those quality-evaluation requirements.
