# GEC iteration contract investigation

## Finding

The canonical Stage 3 final evaluation used **exactly one GEC pass for each nonempty model input**, with no convergence-based early stopping. This is the policy that should define production when production behavior is expected to match the final Stage 3 evaluation outputs.

The final evaluation's detached inference bundle says it uses “one-pass inference configuration” in `reports/evaluation/combined_manual_extension/inference_work/README.md`. The runner executes a single prediction/application over the input, writes `iteration_count` as 1 for nonempty input (0 when there are no sentence slots), writes at most one iteration trace, and declares `gec_iterations: 1` in its manifest (`runner.py`, around lines 314, 398–408, and 450). The final combined evaluation report binds this inference to the canonical epoch-2 checkpoint SHA and describes 9,099 NORM plus 9,099 RAW predictions. The inference input is the normalized text for NORM and raw text for RAW; this report's contract concerns the GEC stage after each branch's supplied input.

The Stage 3 training selection config (`reports/evaluation/combined_manual_extension/inference_work/lineage/resolved_config.json`) selects on `dev_correction_f0_5`; it does not configure iterative inference. Epoch selection and the final inference pass policy are separate decisions.

## Evidence table

| Source | Configured passes | Early stop? | Purpose | Authoritative for production? |
|---|---:|---|---|---|
| Final Stage 3 inference bundle README and runner (`reports/evaluation/combined_manual_extension/inference_work/README.md`, `runner.py`) | 1 for each nonempty input; 0 for no sentence slots | No. The runner completes its one pass; `no_changes` is a trace outcome after that pass, not an early-stop trigger. | Generate the NORM/RAW predictions consumed by the final combined evaluation. It pins the epoch-2 checkpoint and tokenizer revision. | **Yes.** This is the actual inference policy behind the final Stage 3 evaluation outputs. |
| Final combined evaluation report and provenance (`reports/evaluation/combined_manual_extension/final_results_20261126/authoritative/FILLY_FINAL_EVALUATION_REPORT.md`, `evaluation_provenance.json`) | 1 per row, as recorded by its bound inference runner/manifest | No | Score the frozen 9,099-item NORM/RAW predictions. The provenance binds the checkpoint, revision, input, prediction artifact, and manifest hashes. | **Yes, as output evidence.** It confirms the evaluation scope and artifact bindings; the runner is the direct source for pass mechanics. |
| Stage 3 resolved training config (`reports/evaluation/combined_manual_extension/inference_work/lineage/resolved_config.json`) | Not specified | N/A | Choose the training epoch using `dev_correction_f0_5`; this is not an iterative inference configuration. | No pass-count decision is encoded here. |
| Current working-tree application settings and pipeline (`backend/app/core/config.py`, `backend/app/services/filly_pipeline.py`, `backend/app/services/gec.py`) | 1 by default | No. `GECService.correct_iteratively` loops through every requested pass; it does not stop when output stabilizes. | Current local application behavior. `GECTOR_ITERATIONS` remains an explicit configuration override. | Matches the final-evaluation contract, but current API/docs are inconsistent. |
| Committed application baseline at `HEAD` (the current local diff for `config.py` and `filly_pipeline.py`) | 5 by default | No; fixed requested count | Historical production behavior. | No. It predates the canonical Stage 3 final inference outputs and is not their pass policy. |
| Existing API tests (`backend/tests/test_api.py`, notably assertions around lines 88, 104–132) | Expect 5 | Tests require all five dependent passes | Preserve historical endpoint behavior and response trace shape. | No. Tests document an old expectation; they do not establish the behavior used to produce the final evaluation. |
| CLI help and README examples (`backend/app/evaluation/cli.py`, `README.md`) | Mixed: CLI says research=1/production=5; README states production=1 but its health example reports 5 | N/A | Documentation/configuration guidance | No. These contradictory statements need cleanup after the contract is independently reviewed. |

## Recommended production contract

Use **one fixed pass** by default for the GEC stage, and do not add convergence-based stopping. For nonempty inputs, one model pass produces the output. Empty/no-sentence inputs remain identity with zero model passes. This matches the canonical Stage 3 final inference implementation and makes API behavior reproduce the evaluated policy.

The existing multi-pass service mechanism may continue to accept an explicit pass count for controlled experiments or diagnostics, but it should not change the production default. The API tests, CLI help, README health example, and configuration docs should be updated together to reflect one default pass; tests should continue checking dependent-pass chaining where the count is explicitly set to more than one.

The historical five-pass behavior is real but is not the policy that generated the final Stage 3 evaluation outputs. The five-pass API assertions and previous default should therefore not override the direct inference artifact. This recommendation is based on the non-sealed 9,099-item final evaluation bundle and application source/configuration. No sealed `TEST_v2` input was opened or used.

**Investigation recommendation:** `FIXED_1_PASS_NO_EARLY_STOP`.

**Worker verdict:** evidence supports the contract; independent iteration-contract review is still required before implementation/default changes.
