# FILLY production readiness report

Status: `FILLY_UNIFIED_NORMALIZER_STAGE3_EPOCH2_PRODUCTION_READY`.

## Starting state and preservation

Repository `Filly`, branch `main`, HEAD `5384ab3c20585192ee03ec375e661ad748d96237`. The starting working tree contained substantial staged, unstaged, and untracked work. The starting status and staged and unstaged binary diffs are saved in this directory. No staging, commit, reset, clean, or push was performed.

## Dependency and iteration contracts

The observed Transformers 5.16.1 failure was the application's explicit strict-profile version guard, before model inference; it was not evidence of a library API failure. The canonical Stage 3 runtime specifies 5.22.1. The backend now pins 5.22.1; the legacy loader verifies all six pinned snapshot assets before accepting a missing local config commit hash. The actual legacy checkpoint produced identical inputs, tokens, labels, and outputs on 100 DEV inputs under 5.16.1 and the 5.22.1 adaptation. A fresh isolated environment resolved the requirements and ran the complete backend suite, with an actual strict Stage 3 inference. The independent verdict is `TRANSFORMERS_PRODUCTION_DEPENDENCY_VALID`. Other dependencies, including PyTorch, remain version ranges rather than a full lockfile. See [dependency review](TRANSFORMERS_PRODUCTION_DEPENDENCY_FINAL_REVIEW.md) and [legacy compatibility](LEGACY_TRANSFORMERS_5221_COMPATIBILITY_REPORT.md).

The authoritative final Stage 3 evaluation used one fixed pass for nonempty inputs, zero for empty input; this is now the application default, with explicit pass-count override retained. The independent iteration verdict is `GEC_ITERATION_CONTRACT_VALID`. See [iteration investigation](../production_unified_integration/GEC_ITERATION_CONTRACT_INVESTIGATION.md).

## Artifact and runtime identity

The independently verified tokenizer is the fast RoBERTa tokenizer from `jcblaise/roberta-tagalog-large`, revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`; six snapshot asset hashes matched, vocabulary size 30,000. See [tokenizer report](../production_unified_integration/STAGE3_TOKENIZER_IDENTITY_REPORT.md), verdict `STAGE3_TOKENIZER_IDENTITY_VALID`.

The local configured checkpoint is `C:\Users\admin\Downloads\epoch_002.pt`, SHA-256 `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`, selected epoch 2, run `stage3_train_v2_20261123T054508Z_6c3a645b`, 1,916 labels, label-vocabulary SHA-256 `bdd25157621dbefc05b1f312c297222f0a5291bf913f5139927b74e466f7e747`. The portable repository default is repository-root `epoch_002.pt`; the ignored local `backend/.env` supplies this machine's path only. Strict loading verifies identity and does not fall back to `best.pt`.

The production defaults are `UnifiedFilipinoNormalizer` and `stage3_epoch2`. Explicit rollback remains available using `FILLY_NORMALIZER_MODE=legacy`, `GECTOR_CHECKPOINT_PROFILE=legacy`, and `GECTOR_MODEL_PATH` pointing to legacy `best.pt`. The independent ordinary-startup review used no migration flags and found the expected normalizer, profile, checkpoint SHA, label count, revision and one-pass setting: `FILLY_DEFAULT_CONFIGURATION_VALID`. It repeated that check in the documented `backend/.venv` after installation from requirements, with no temporary overlay. See [default review](DEFAULT_CONFIGURATION_REVIEW.md). Its historical note about four failures was superseded by the final clean backend suite of 264 passed, 2 skipped.

## Validation

- Frozen normalization replay after activation: synthetic 8,199/8,199; manual 900/900; pooled 9,099/9,099; selected operations 7,492/7,492; zero operations 1,607/1,607; zero differing outputs. See [replay](PRODUCTION_NORMALIZER_PARITY_REVIEW.md).
- Production versus canonical real-weight GEC: 100/100 matched input, tokenization, labels, pass output and final output on a deterministic source-only DEV sample. See [parity report](STAGE3_PRODUCTION_PARITY_100_REPORT.md).
- Real application end to end: 100/100 frozen normalizer output/operation matches and normalized-text-to-GEC-input equalities; 100/100 full and GEC-only outputs agree. Parquet and JSONL records are preserved. `/api/v1/normalize`, `/api/v1/analyze`, `/api/analyze`, malformed input and 5,000/5,001-character boundary checks passed. See [end-to-end report](END_TO_END_STAGE3_EPOCH2_REPORT.md).
- Full backend tests in an isolated requirements environment: 264 passed, 2 skipped. Earlier failures reflected legacy-default expectations and a test fixture missing newly required snapshot files; tests were updated to express the reviewed behavior and fail-closed proof.
- The two-worker, eight-request real-pipeline concurrency probe matched serial outputs; the same singleton service was used across requests. Prior focused tests cover normalizer callback isolation. This is bounded testing, not a sustained-load capacity claim. See [concurrency report](PRODUCTION_CONCURRENCY_REPORT.md).
- Independent candidate-path reviews: `FILLY_PRODUCTION_END_TO_END_VALID` and `FILLY_PRODUCTION_SERVICE_VALID`. See [service review](END_TO_END_SERVICE_INDEPENDENT_REVIEW.md).

## Performance and limits

CPU cold startup 12.885 s; full analyze p50 0.288 s, p95 0.387 s, sequential throughput 3.27 requests/s. GEC-only p50 0.289 s, p95 0.436 s, 3.37 requests/s. Unified normalizer p50 0.644 ms versus legacy 0.252 ms on the same inputs. External working-set snapshots were 1,818,308,608–1,831,268,352 bytes, not peak RSS; CUDA was unavailable. Peak memory and sustained concurrency capacity were not measured. See [performance report](PRODUCTION_PERFORMANCE_AND_MEMORY_REPORT.md).

## Changes and protection

This task changed dependency declaration, checkpoint path and lifecycle handling, application defaults, relevant tests and documentation, `.gitignore`, and created the local ignored checkpoint-path configuration and reports in this directory and `production_unified_integration`. Existing integration code and pre-existing staged/unstaged work remain. Normalization mappings and thresholds were not changed by this task. The checkpoint was not modified; its loaded SHA matched the expected value. No sealed TEST_v2 data was opened or scored. Nothing was pushed.

Task edits include `.gitignore`, `README.md`, `docs/evaluation.md`, `backend/requirements.txt`, `backend/app/api/endpoints.py`, `backend/app/core/config.py`, `backend/app/evaluation/cli.py`, `backend/app/main.py`, `backend/app/services/gec.py`, and the relevant `backend/tests/test_api.py`, `test_config.py`, `test_gec.py`, and `test_unified_startup.py` files. Some of these already contained uncommitted work at the start. The ignored `backend/.env` was created for the local checkpoint path, and `backend/.venv` was updated from the declared requirements. New investigations, validation artifacts, scripts and reviews are under the two report directories named above; the captured starting Git state distinguishes prior work from this task.

The fresh final adversarial verdict is `FILLY_UNIFIED_NORMALIZER_STAGE3_EPOCH2_PRODUCTION_VALID`. See [final adversarial review](FINAL_ADVERSARIAL_REVIEW_FINAL.md). The verdict retains the stated limits on peak memory, sustained load, and dependency version ranges.
