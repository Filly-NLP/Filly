# Single-pass Stage 3 DEV regression preparation

**This is a Pass-1 DEV regression check only.**

**This experiment evaluates only Pass-1 DEV regression. It does not establish five-pass production performance.** It also does not establish an optimal pass count, final FILLY system performance, or final TEST performance. One pass is used to reduce the cost of this regression gate. No scientific regression conclusion exists until the paired Colab evaluation completes.

## Parent baseline audit

`PARENT_PASS1_BASELINE_NOT_REUSABLE`

The audited artifact is `metrics/parent_dev_metrics.json` from `run-20261021T120153Z-e7cc212d` (SHA-256 `8f2dcd53924acaee03b6d1d51928ee2071da3501198a4e08c1b1546c46c9b58c`). Its checkpoint SHA matches the selected parent. It identifies Stage 3 DEV and 50,400 rows, but explicitly records `inference_parameters.iterations = 5` and `native TaggedDataset + TokenLabelPredictor + five-pass build_evaluation_report`.

The report's first-pass detection and correction-label fields do not supply an interchangeable baseline: `gec_correction_first_pass` measures supervised token-label decisions, whereas this gate scores source-relative edits in decoded output. The old report's final-output metrics represent five passes. The DEV hash is recorded in the run configuration rather than directly in the metrics artifact. These facts preclude reuse even though checkpoint and dataset provenance agree.

## Selected plan

`PLAN_B_PARENT_AND_CANDIDATE_PASS1`

Evaluate the parent and candidate once each over the unchanged, ordered 50,400-row Stage 3 DEV set with the same frozen evaluator. The previous five-pass notebook/comparator is not invoked. Setting `GECTOR_ITERATIONS=1` on that comparator alone would be insufficient because it explicitly requests five passes.

## Frozen evaluation semantics

The native `GECService.correct_iteratively(text, iterations=1)` produces one prediction/decoding stage. Its iteration count changes only the number of sequential stages, preserving the original sentence slots, segmentation, tokenization, first-subword alignment, label mapping, edit replay, and sentence minibatch size of 32. A paragraph containing multiple sentences can require multiple model forwards within a single pass; forward count is not itself the pass count.

The tokenizer is the fast prefix-space tokenizer for `jcblaise/roberta-tagalog-large`, revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`. Native inference requires Transformers `5.16.1`. Additional KEEP confidence is `0.2`; minimum detection error probability is `0.5`. Both models use identical labels and native decoding. The candidate's existing audited metadata adapter preserves its checkpoint identity, validates provenance and tensor schema against the parent, and retains strict native state loading. It changes no weights or decoding rules.

Metrics reuse FILLY's official evaluation engine with normalization off and the authoritative `filly_gec.evaluation.edit_metrics` scorer. Required outputs include precision, recall, F0.5, TP/FP/FN, existing DEV family/tag groups, and supported exact/identity outcomes. No replacement metric or post-hoc category is introduced. Loss is not emitted by this native final-output evaluation path and must not be fabricated or compared with the historical parent loss.

Interpretation remains a manual evidence review: inspect overall precision/recall/F0.5 deltas, all existing category deltas, and collateral edits. No arbitrary 80% threshold, zero-regression rule, candidate-improvement requirement, promotion, or canonical retraining decision belongs in this notebook.

## Safety and Git state

The preparation started with dirty and untracked user work in both repositories; that work is preserved. No production source or checkpoint is intentionally modified by this handoff. No training, resume, HPO, promotion, full local DEV inference, or full five-pass DEV inference is authorized or performed. `final_test_opened = false`.

## Artifact verification

All three artifact hashes were computed from the actual local files. The candidate was found at its downloaded location, rather than the metadata-only extraction directory.

| Artifact | SHA-256 | Verified size / identity |
|---|---|---|
| Parent `Filly/best.pt` | `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09` | 4,031,071,803 bytes; provenance-selected Stage 3 parent |
| Candidate `Downloads/candidate_stage3_update100-002.pt` | `65d5ad2dc2703d527587e0e6ab860d36d4e85ef9f790c1ebc36d7299b4ff23f1` | 4,031,101,039 bytes; completed update-100 bounded run |
| DEV `defense_prereqs/gec_cpu/production-data/dev/dataset2_stage3.parquet` | `5a20d0e81c60791f537207635e74d89b1a57c49e371d65d67ab141ab19ef353e` | 9,346,846 bytes; 50,400 rows |

PyArrow verified the expected schema, and all rows' split/stage projection identified `dev` / `dataset2_stage3`. Independent family projection found 24,900 rows with exactly one family and 25,500 with none; zero rows have multiple families, satisfying the official engine's category contract. DEV was not regenerated or resplit. The candidate run records 3,200 examples, 100 optimizer updates, completed status, and the expected warm-start parent. Detailed evidence is in `Grammar-Error-Correction/experiments/duplicate_bounded_dev_regression_v1/provenance_audit.json`.

## Local smoke test

The independent native-service smoke completed on **five DEV rows per checkpoint** using the approved **Python 3.14.2 fallback**, PyTorch `2.14.0+cpu`, Transformers `5.16.1`, and PyArrow `25.0.1`. The existing local GEC Python environment has an incompatible Transformers version; no dependencies were changed. CPU is used only by the explicitly bounded local smoke helper; the Colab full-run path requires CUDA.

Both checkpoints loaded successfully. Each returned exactly one pass per row and produced five observed model forwards. Every observed forward ran in `model.eval()` and `torch.inference_mode()`. Parent and candidate settings matched; official-scoring schema checks passed; optimizer constructions and steps were zero. The smoke report is `Grammar-Error-Correction/outputs/duplicate_bounded_dev_regression_v1/local_smoke/smoke_report.json`. Its values have no scientific interpretation. An initial harness scoping error was corrected before this successful smoke; that attempt did not evaluate full DEV or train.

The final exact-runner smoke also passed using the finalized `run_pass1_eval.py` APIs: **five rows per checkpoint, five forwards each, one pass per row**, matching evaluator identities, native/official category scoring, and no optimizer or scheduler activity. Evidence: `Grammar-Error-Correction/outputs/duplicate_bounded_dev_regression_v1/local_smoke/frozen_runtime/20261031T134243/smoke_report.json`. CPU access is explicitly capped by the separate smoke option; this does not enable a CPU full DEV run. These smoke metrics are not scientific results.

## Multi-agent execution

The read-only planner inspected provenance, previous tooling, Git state, and the task constraints before implementation. The main agent reviewed the plan and selected the audited Plan B. The planner then served as provenance worker and independent methodology reviewer. A separate implementer owns the new notebook, runtime, manifest, and bundle builder. An inference/test worker inspected one-pass semantics, candidate adapter requirements, conducted the tiny smoke, and owns focused tests and adversarial review. After implementation, a fresh third reviewer independently inspected code/reproducibility without authoring the runtime, notebook, or tests. The main agent integrates the work, writes this report, and independently reviews code and reproducibility.

Initial material review findings were: incorrect local source-root resolution; omission of existing tag and identity category views; insufficient binding of prediction traces to checkpoint identity; insufficient protection of output paths; and insufficient cross-result compatibility checks.

These are resolved: source roots are correct locally and in the extracted snapshot; existing categories use the unchanged `_score_one` and `summarize_duplicate_diagnostics.metrics` helpers, cross-checked against the official engine; traces validate ordered IDs, text, pass count, and checkpoint hash; output helpers restrict filenames/extensions and refuse overwrites; comparison requires the complete pinned DEV, correct role hashes, matching evaluator identities, metric implementations, category sets, and category support. Candidate evaluator identity is checked before candidate inference.

Code/reproducibility review also found notebook startup imports/dependency ordering, overly broad output-directory refusal, and a missing lazy scorer dependency. The notebook now imports `Path` and installs pinned inference dependencies before use. The builder preserves smoke evidence and stages only its allowlisted payload. The scorer bundle now includes the exact `filly_gec.tagging.tokenizer` source. Minimal evaluation/tagging package initializers prevent unrelated modules from entering the import closure; both generated shims and the excluded original initializers are identified by hashes. The scorer, tokenizer, native model, predictor, segmentation, replay, and adapter files retain their original bytes.

Safety review additionally hardened forbidden data-path rejection before resolution/read, checkpoint binding, forward-time evaluation/inference assertions, training-label rejection, optimizer/scheduler tripwires, and the capped CPU smoke path. The full Colab path requires CUDA. No material finding remains open after the final recorded checks. All three independent reviewer responsibilities are approved: methodology (`methodology_review.md`), test/adversarial safety (`safety_review.md`), and code/reproducibility (`reproducibility_review.md`). The fresh reproducibility reviewer independently corroborated the isolated scorer, candidate envelope, source inventory, notebook compilation, and persistence checks.

## Final handoff artifacts and source identity

Paths below are relative to `Grammar-Error-Correction` unless specified otherwise.

| Artifact | Path / identity |
|---|---|
| Notebook | `experiments/duplicate_bounded_dev_regression_v1/duplicate_bounded_dev_regression_pass1.ipynb` |
| Evaluation-only ZIP | `outputs/duplicate_bounded_dev_regression_v1/filly_duplicate_bounded_dev_pass1_eval_only.zip` |
| ZIP bytes | `10026721` |
| ZIP SHA-256 | `6c0b6b2cd22265d6655be6ca8db93a582877d0470a06492bd797e91bdbb4b676` |
| Preparation manifest | `experiments/duplicate_bounded_dev_regression_v1/duplicate_bounded_dev_regression_pass1_manifest.json` |
| Exact instructions | `experiments/duplicate_bounded_dev_regression_v1/README.md` |
| Isolated validation evidence | `outputs/duplicate_bounded_dev_regression_v1/isolated_bundle_validation.json` |
| GEC source HEAD | `a2ea71d96ffc12434966673f24cbeae812f2a242` |
| FILLY source HEAD | `f16d0fbb4866c624267fe6b4a8b6c1b66870b7b3` |
| Frozen evaluator aggregate SHA-256 | `a24671d33afccab4c850ec5823650d4a485dcafc5f5dfa16ff8969633d008d0b` |
| Label vocabulary SHA-256 | `f9f585732da3bf7a9a8206ebf0a7edfde48068cef3364967795692ca99cf7664` |

The ZIP has **35 inventoried payload files plus its manifest**. It includes the immutable DEV parquet, pinned tokenizer/config files, candidate-provenance metadata, and the exact inference/scoring dependency closure. It excludes both checkpoint payloads, encoder weights, training data, optimizer state, historical run outputs, and final TEST. File-level hashes capture the actual source bytes, including pre-existing source differences from HEAD; commits alone are not used as the evaluator identity.

## Focused validation

The dedicated handoff suite passed **19 tests with no skips**. It covers artifact verification, baseline nonreuse, one-pass enforcement, CUDA-only full evaluation, bounded CPU smoke, checkpoint/trace binding, category and metric equivalence, result compatibility, no-optimization tripwires, forbidden paths, notebook compilation/configuration, and bundle integrity. The existing comparator/adapter/evaluation suite passed **26 tests**.

An independent `python -I -B` subprocess extracted the final ZIP into an isolated directory, validated every member hash/size and archive uniqueness, compiled all source files and all **12 notebook code cells**, imported the actual bundled scorer, scored a five-row fixture, validated candidate metadata envelopes, matched the aggregate fingerprint to the preparation manifest, and verified that bundled runtime source equals the live prepared source. This catches dependencies masked by a complete local checkout. It passed against the final ZIP SHA above and performed no model inference.

Commands, from the named working directories:

```powershell
# Grammar-Error-Correction
& '..\Grammar-Error-Generator\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider tests/test_duplicate_dev_pass1_handoff.py
& '..\Grammar-Error-Generator\.venv\Scripts\python.exe' -I -B outputs/duplicate_bounded_dev_regression_v1/validate_isolated_bundle.py
& '..\Grammar-Error-Generator\.venv\Scripts\python.exe' -B experiments/duplicate_bounded_dev_regression_v1/smoke_local.py

# Filly/backend
& '..\..\Grammar-Error-Generator\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider tests/test_compare_duplicate_candidate.py tests/test_evaluate_duplicate_candidate_adapter.py tests/test_duplicate_evaluation.py
```

## Exact Colab instructions

1. Open the prepared `.ipynb` in Google Colab and select a CUDA GPU runtime. Start with a fresh runtime and run the cells in order. Cell 1 checks the GPU, prints its memory and environment, and installs Transformers `5.16.1` and PyArrow `25.0.1`.
2. Upload only `filly_duplicate_bounded_dev_pass1_eval_only.zip` when prompted, then authorize the Drive mount. The checkpoints already reside on Drive; do not browser-upload them. The bundled DEV file is already frozen and hash-pinned.
3. Verify the two read-only checkpoint paths under `/content/drive/MyDrive/FILLY_GEC` printed by Cell 2. The parent is `hpo/stage2/colab-c054c64-v2/durable-stage3/g4-r3-c054c64-v2-stage3-from-s2-enc-low-full-v1/stage3/run/best.pt`. The candidate is `experiments/duplicate-bounded-mixed-v1-seed42/runs/run-20261021T120153Z-e7cc212d/checkpoints/candidate/candidate_stage3_update100.pt`. If Drive is organized differently, change only the source path to the exact same hash-verified artifact.
4. Continue through artifact verification, common settings, and the 100-row throughput benchmark. Cell 7 must print `ready_for_dev_regression: true`, with CUDA, all hashes, 50,400 rows, one pass, training disabled, and final TEST unopened. A failure stops the workflow.
5. Let Cell 8 finish the parent and Cell 9 finish the candidate. Each model loads once; benchmark outputs are reused as the first 100 rows of its full trace. Both traces and each completed metric file persist immediately under the unique Drive folder `FILLY_GEC/evaluations/duplicate_bounded_dev_regression_v1/pass1-<UTC timestamp>/`.
6. Run Cells 10–12. Preserve `comparison.json`, `comparison.csv`, `evaluation_manifest.json`, both role metric/runtime files, and both traces from the printed result directory. Review the overall and complete category deltas manually. The notebook will not promote a checkpoint or decide canonical retraining.

The handoff is prepared for the user's GPU run. **Colab itself and full DEV have not been run during preparation**; GPU compatibility, throughput, and scientific regression outcomes remain to be observed there. Production `best.pt` was rehashed after preparation and still matches the original parent. No commit, staging, or push was performed; pre-existing work remains preserved. No full local DEV, full five-pass DEV, training, resume, HPO, or promotion occurred. Final TEST remained sealed.
