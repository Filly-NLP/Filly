# Default configuration review

Verdict: `FILLY_DEFAULT_CONFIGURATION_VALID` for the ordinary application startup identity.

I inspected `backend/app/core/config.py`, `backend/app/main.py`, the documented startup steps in `README.md`, and the ignored local `backend/.env`. Code defaults select `stage3_epoch2` and `FILLY_NORMALIZER_MODE=unified`. The local `.env` contains only `GECTOR_MODEL_PATH=C:\Users\admin\Downloads\epoch_002.pt`; no migration flags were set for this check. The README documents unified and Stage 3 as defaults and retains explicit legacy rollback controls.

I launched the real FastAPI lifespan via `TestClient` from `backend/` using the clean environment installed from `backend/requirements.txt`. Before import, I removed `FILLY_NORMALIZER_MODE`, `GECTOR_CHECKPOINT_PROFILE`, `GECTOR_MODEL_PATH`, and `GECTOR_ITERATIONS` from the process environment, allowing code defaults and the local path configuration to apply. Startup succeeded, `/api/v1/health` returned ready, and runtime inspection found:

- Normalizer: `UnifiedFilipinoNormalizer`
- GEC profile: `stage3_epoch2`
- Checkpoint: `C:\Users\admin\Downloads\epoch_002.pt`
- Checkpoint SHA-256: `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`
- Run: `stage3_train_v2_20261123T054508Z_6c3a645b`; selected epoch: 2
- Labels: 1,916; encoder revision: `acb6b204dfb1afdd7476eae5da234cbcf8899846`
- Iterations: 1; device: CPU

The runtime verification passed without manually setting migration flags. No TEST_v2 data was accessed.

## Repeat using the documented backend environment

After installing `backend/requirements.txt` into the repository's documented `backend/.venv`, I repeated the same real FastAPI lifespan startup from `backend/`. I cleared `FILLY_NORMALIZER_MODE`, `GECTOR_CHECKPOINT_PROFILE`, `GECTOR_MODEL_PATH`, `GECTOR_ITERATIONS`, and `PYTHONPATH`; the ignored `.env` supplied only the local checkpoint path. The documented environment reported PyTorch `2.14.0+cpu` and Transformers `5.22.1`. Startup again returned ready and loaded `UnifiedFilipinoNormalizer`, `stage3_epoch2`, `epoch_002.pt` with SHA-256 `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`, canonical run ID, selected epoch 2, 1,916 labels, encoder revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`, and one pass. This independently confirms the normal repository environment and local `.env` produce the documented defaults without a temporary Transformers overlay.

The activation worker reported that the full clean backend suite after the default switch had 260 passed, 2 skipped, and 4 failures because existing tests still encode legacy defaults. Those failures do not change the observed startup identity, but the tests and final combined readiness report need reconciliation before overall production readiness can be declared.
