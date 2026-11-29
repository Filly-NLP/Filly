# Independent Stage 3 epoch 2 review

## Verdict

`STAGE3_EPOCH2_INTEGRATION_INVALID` for production readiness under the repository's current default install. The strict loader and pinned snapshot strategy now load the canonical checkpoint successfully under Transformers 5.22.1, and bounded inference matches the canonical Stage 3 bundle. However, `backend/requirements.txt` still pins Transformers 5.16.1 and the application checkpoint profile still defaults to `legacy`, so the standard app environment does not start on epoch 2 without the separate 5.22.1 overlay and explicit opt-in profile.

## Verified artifact and payload

The file `C:\Users\admin\Downloads\epoch_002.pt` is 4,031,115,873 bytes. I independently verified its SHA-256 as `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`. The production helpers `_verify_canonical_stage3_file`, `_read_checkpoint` (`weights_only=True`, CPU, mmap), and `_validate_checkpoint(..., canonical_stage3=True)` accepted the payload. It reports run `stage3_train_v2_20261123T054508Z_6c3a645b`, Stage 3, epoch 2, contains 395 `model_state` entries, and embeds 1,916 labels with SHA-256 `bdd25157621dbefc05b1f312c297222f0a5291bf913f5139927b74e466f7e747`. The vocabulary contains the three appended hyphen labels. Its configuration and metadata identify revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`.

In addition to safe payload validation, the production `GECService` was independently loaded in a sequential CPU run using the isolated Transformers 5.22.1 package path and strict `stage3_epoch2` profile. Runtime metadata reported the canonical checkpoint hash, run ID, revision, and 1,916-label vocabulary. The model then ran inference on the bounded DEV_v2 sample compared below.

## Source review

`GECTOR_CHECKPOINT_PROFILE` defaults to `legacy`. In `stage3_epoch2` mode, the config resolves the default model path to the Downloads checkpoint; an explicit custom path is retained. The loader requires the filename `epoch_002.pt`, verifies the complete file SHA before safe payload reading, and rejects mismatched run, epoch, label count/hash, appended labels, Stage 2 lineage, model ID/revision, encoder dimensions, and tokenizer snapshot assets. It loads `model_state` with `strict=True, assign=True`. The strict path has no fallback to `best.pt`; missing or mismatched files and runtime versions raise errors. The default application profile remains the existing legacy checkpoint.

Environment propagation was checked: setting `GECTOR_CHECKPOINT_PROFILE=stage3_epoch2` resolves both `Settings.GECTOR_MODEL_PATH` and `_default_checkpoint_path()` to `C:\Users\admin\Downloads\epoch_002.pt`. An explicit checkpoint path is preserved and subjected to strict filename and SHA validation. The CLI passes its locally resolved profile into `GECService`, and application startup passes its configured profile into the singleton; the singleton rejects profile conflicts.

The Transformers 5.22.1 load failure was resolved by deriving the exact local snapshot from the tokenizer's cached asset paths, verifying all six config/tokenizer files against pinned hashes, then loading `AutoConfig` from that same local snapshot. An absent config `_commit_hash` is accepted only after those checks; a conflicting revision is rejected. The regression suite covers both cases. I also loaded the local cached tokenizer and config in the repository venv and verified the snapshot path, six asset hashes, 1,024 hidden size, 24 layers, vocabulary size 30,000, and 514 position limit.

## Runtime blocker, CLI configuration, and tests

The backend environment has Transformers 5.16.1, while the canonical Stage 3 profile requires 5.22.1. The backend requirements still pin 5.16.1. The strict profile therefore fails closed with the ordinary backend environment; this review used the already-installed isolated 5.22.1 overlay, with local-only model assets, and loaded the model sequentially on CPU to avoid concurrent memory pressure. Both production and canonical wrapper processes exited after inference. No CUDA path was available.

The CLI profile mismatch identified in the initial review has been corrected. `GECService` accepts an explicit profile, the CLI passes its locally loaded `Settings.GECTOR_CHECKPOINT_PROFILE`, and application startup passes the application setting into the singleton factory. The singleton rejects attempts to reuse a service loaded under a different profile. The settings validator now changes the default legacy path to the Downloads checkpoint only when `GECTOR_MODEL_PATH` was omitted; an explicitly supplied path is retained and checked by the strict loader.

After the snapshot fix and CLI profile change, I independently ran `backend/.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider tests/test_gec.py tests/test_evaluation_cli.py`: **87 passed, 2 skipped**. The skipped cases include optional legacy real-checkpoint diagnostics.

For bounded inference parity, I selected ten rows from the frozen Stage 3 DEV_v2 parquet, five per `is_errorful` stratum, using a deterministic SHA-256 rank of `pair_id` and a 250-character maximum. The preparation step read only `pair_id`, `source_text`, and `is_errorful`; the source file hash matched `f35e1a8bbcd5f6c83975ce522a641925f7b56b17b0461806a76043752326449a`. The ten rows were normalized by the production unified Candidate D normalizer. The production GEC service and separate canonical Stage 3 bundle service then received each exact normalized string in separate sequential CPU processes.

Production and canonical results matched on **10/10** examples for both one-pass and five-pass runs: pass count, each pass's text input, tokenization, predicted labels, pass output text, and final corrected text. There were zero differences. Both services reported Transformers 5.22.1 and the pinned epoch 2 model identity. Full per-row inputs, tags, iteration traces, and outputs are in `stage3_dev_gec_parity_summary.json`; the concise verdict is in `STAGE3_GEC_PARITY_REVIEW.md`. This is bounded inference parity, not a model-quality claim or full-distribution guarantee.

No `TEST_v2` data was accessed. No model artifact was modified. The strict runtime profile and bounded inference parity passed under the isolated pinned Transformers version. Production readiness remains invalid until the repository's standard dependency/runtime configuration supports that version and the application default or deployment profile is explicitly switched to Stage 3 after the remaining reviewers pass.
