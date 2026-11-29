# Stage 3 epoch 2 identity and integration status

**Status:** canonical checkpoint identity, strict loader validation, and one real CPU inference smoke pass. Broad GEC parity and production-default approval remain open; the strict profile remains opt-in.

## Artifact and identity

The authoritative artifact is `C:\Users\admin\Downloads\epoch_002.pt` (4,031,115,873 bytes). Its SHA-256 was recomputed with `certutil` and matches the required value:

`90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`

The file was read with PyTorch's restricted `weights_only=True` loader and memory mapping. The actual payload reports Stage 3 run `stage3_train_v2_20261123T054508Z_6c3a645b`, `training_state.epoch == 2`, `training_state.best_epoch == 2`, and `metadata.selected_best == false`. The loader therefore identifies this artifact by its run, epoch, filename, and complete SHA instead of requiring the container's `selected_best` flag. It rejects the legacy `best.pt` filename and never substitutes another checkpoint in the strict profile.

The payload has 1,916 labels and vocabulary SHA-256 `bdd25157621dbefc05b1f312c297222f0a5291bf913f5139927b74e466f7e747`. IDs 1913–1915 are `$TRANSFORM_INSERT_HYPHEN@3`, `$TRANSFORM_INSERT_HYPHEN@5`, and `$TRANSFORM_INSERT_HYPHEN@6`. The correction head is 1916 × 1024; the detection head is 2 × 1024. The Stage 3 parent and run configuration hashes also match the pinned lineage constants in the loader.

The local Hugging Face snapshot at revision `acb6b204dfb1afdd7476eae5da234cbcf8899846` is present. All six config/tokenizer asset hashes match the canonical manifest values. Strict startup verifies these files as well as the tokenizer revision.

## Loader behavior

The legacy profile and its current default remain unchanged pending independent production reviews. App startup and the evaluation CLI now pass their locally loaded `GECTOR_CHECKPOINT_PROFILE` explicitly to `GECService`; the process-wide singleton rejects a request to reuse a service loaded with a different profile. To opt into the strict model, set:

```env
GECTOR_CHECKPOINT_PROFILE=stage3_epoch2
GECTOR_MODEL_PATH=C:\Users\admin\Downloads\epoch_002.pt
```

When the Stage 3 profile is selected without an explicit model path, settings resolve the default to the Downloads `epoch_002.pt`. An explicitly configured path is preserved; an explicit `best.pt` path fails the strict filename check. A hash, run, epoch, vocabulary, lineage, architecture, tokenizer revision, or tokenizer-asset mismatch fails startup without fallback.

The canonical Stage 3 inference bundle and recorded timing run pin Transformers 5.22.1. The normal backend environment and `backend/requirements.txt` remain on 5.16.1, so a strict startup there fails clearly with: `checkpoint profile 'stage3_epoch2' requires transformers==5.22.1; found 5.16.1`. The parent separately verified a real load and CPU inference in an isolated 5.22.1 environment after the snapshot fix. Requirements were left unchanged pending compatibility review.

## Verification and remaining gate

`backend/tests/test_gec.py` and `backend/tests/test_evaluation_cli.py`: **87 passed, 2 skipped**. The passing tests cover strict identity checks using fixtures, loading config from the hash-verified tokenizer snapshot when `_commit_hash` is absent, rejection of conflicting revisions, explicit profile propagation from local CLI settings, and singleton profile consistency. The actual checkpoint payload also passed `_validate_checkpoint(..., canonical_stage3=True)`, including its run ID, epoch, label vocabulary, appended IDs, head shapes, and parent/config provenance. `py_compile` passed for the changed service, settings, and test files.

The isolated 5.22.1 smoke loaded the canonical weights and passed normalized text `ako ay masaya.` to GEC; the model returned `Ako ay masaya.` with a case-capitalization tag. The parent also verified TestClient startup under the strict profile with HTTP 200. An independent bounded parity check now compares the production service and separate canonical Stage 3 bundle service on ten source-only DEV_v2 rows, with one-pass and five-pass traces: exact input, tokenization, labels, pass output, and final output agreement was 10/10 for each mode. See `STAGE3_GEC_PARITY_REVIEW.md` and `stage3_dev_gec_parity_summary.json`. This is bounded parity evidence, not a full-distribution or production-readiness claim. The checkpoint's memory-mapped model state contains 336,574,334 float32 parameters (1,346,297,336 bytes, about 1.254 GiB). The real model tests used an isolated Transformers 5.22.1 overlay; the installed backend runtime remains 5.16.1.
