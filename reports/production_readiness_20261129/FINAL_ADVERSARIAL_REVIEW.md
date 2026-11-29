# Final adversarial production review

Review date: 2026-11-29. Review scope: current FILLY working tree and evidence under `reports/production_unified_integration/` and `reports/production_readiness_20261129/`. I did not load a model, access TEST_v2, or modify implementation code. The repository has substantial staged, unstaged, and untracked work; HEAD remains `5384ab3c20585192ee03ec375e661ad748d96237` on `main`.

## Verdict

`FILLY_UNIFIED_NORMALIZER_STAGE3_EPOCH2_PRODUCTION_INVALID`

The implementation candidate has strong parity and integration evidence, but ordinary startup still selects the legacy normalizer and legacy GEC profile. The required default-configuration gate therefore fails. The code also chooses the Stage 3 checkpoint from a machine-specific Downloads path, contrary to the portability requirement. Production defaults must not be declared ready until both issues are resolved and the ordinary documented startup is independently exercised.

## Adversarial findings

| Gate | Finding |
|---|---|
| Dependency | `backend/requirements.txt` now pins Transformers 5.22.1. The backend suite passed 258 tests with 2 skips under a 5.22.1 overlay, and a fresh environment inheriting system packages passed the same suite. A fully isolated dependency install and test run was still in progress at review time. A separate 100-row real-weight legacy comparison under 5.16.1 and a scratch 5.22.1 loader adaptation matched inputs, tokens, labels, and outputs; the production loader now contains that pinned-snapshot asset proof. Independent review marked the loader change valid with full-suite/fresh-environment confirmation pending. This gate was not yet independently closed against a clean, isolated install. |
| Iteration | Independent evidence supports one fixed pass for every nonempty input and zero calls for empty input. The evidence is the actual final Stage 3 inference runner and bound final evaluation artifacts. The iteration review passed. |
| Tokenizer and checkpoint | The tokenizer report verifies revision `acb6b204dfb1afdd7476eae5da234cbcf8899846` and all six asset hashes. The Stage 3 100-row production-versus-canonical comparison matched all recorded fields. The checkpoint identity in those receipts is epoch 2, 1,916 labels, and SHA-256 `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`. |
| Frozen normalizer parity | The replay reports 8,199/8,199 synthetic and 900/900 manual normalized outputs, 7,492/7,492 selected operations, 1,607/1,607 zero-operation decisions, and zero output differences. Its summary verifies the frozen resource/input hashes. |
| Expanded GEC parity | 100/100 deterministic source-only DEV_v2 rows matched between production and the canonical Stage 3 wrapper for pass count, input text, tokenization, labels, pass output, and final output. This was a GEC-only raw-source sample; it is not a quality evaluation. |
| End-to-end and API | 100/100 real application inputs matched frozen normalization output and selected operation, and each normalized string was the exact GEC input. The same 100 full analyze and GEC-only outputs matched. `/api/v1/normalize`, `/api/v1/analyze`, legacy `/api/analyze`, malformed input, 5,000/5,001 character boundaries, and an eight-request two-worker concurrency probe passed. An independent service review passed for this candidate path. |
| Performance and memory | CPU measurements report 12.885 s startup, 0.288 s full-pipeline p50, 0.387 s p95, and 3.27 sequential requests/s. Unified normalizer p50 was 0.644 ms versus 0.252 ms for legacy. External process snapshots were about 1.70 GiB working set, but in-process and peak RSS were not measured; CUDA was unavailable. The small concurrency sample does not establish sustained capacity. The service review found no blocker within the measured scope. |
| Default configuration | **Invalid.** `backend/app/main.py` defaults `FILLY_NORMALIZER_MODE` to `legacy`; `backend/app/core/config.py` defaults `GECTOR_CHECKPOINT_PROFILE` to `legacy`, whose model path is `best.pt`. The successful real application run explicitly enabled migration flags, so it is not evidence for the required ordinary startup identity. No repository `.env` file exists at review time. |
| Checkpoint path portability | **Invalid.** `Settings.resolve_checkpoint_profile_path` and `_default_checkpoint_path` construct `Path.home() / "Downloads" / "epoch_002.pt"`. The request expressly says not to bake this machine-local location into portable business logic. Keep the checkpoint configurable through `GECTOR_MODEL_PATH` and require an explicit deployment or local configuration value. |
| Config propagation and rollback | For normal app startup, `main.py` copies `settings.GECTOR_MODEL_PATH` into process `GECTOR_MODEL_PATH` before calling the singleton; `_default_checkpoint_path` honors that process variable. The CLI passes `settings.GECTOR_MODEL_PATH` directly to `GECService`. Thus an explicit `.env` checkpoint path is honored in these entry points. The legacy profile remains available and has bounded compatibility evidence under the updated Transformers loader. `FILLY_NORMALIZER_MODE=legacy` remains accepted. The singleton rejects profile changes after initialization, as expected for a one-load lifecycle. |
| Sealed test and Git safety | The cited runners declare source-only DEV/evaluation columns and record `sealed_TEST_v2_accessed: false`; no sealed data was accessed for this review. No commit or push was made. The large pre-existing staged/unstaged/untracked working tree remains a material preservation constraint. |

## Required follow-up before readiness

1. Remove the Downloads path as an implicit source-code default. Make the canonical checkpoint path an explicit local/deployment `GECTOR_MODEL_PATH` configuration and keep strict SHA/profile validation with no older-checkpoint fallback.
2. After all reviewed gates pass, switch the actual application defaults to unified normalization and `stage3_epoch2`, then start the app using the documented normal setup without migration-only flags. Record the loaded class, checkpoint profile, path, and SHA.
3. Finish the fully isolated dependency installation and run the complete relevant backend suite there; record the exact resolved versions. Recheck strict and legacy startup behavior under that declared environment.
4. Complete the required final readiness report and fresh default-configuration, end-to-end, service, and final adversarial reviews against the final changed tree.

Until then, the appropriate status is `FILLY_UNIFIED_NORMALIZER_STAGE3_EPOCH2_INTEGRATED_NOT_PRODUCTION_READY`.
