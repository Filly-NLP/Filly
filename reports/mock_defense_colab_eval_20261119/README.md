# FILLY preliminary synthetic-only Colab inference bundle

Status: `PREPARED_FOR_COLAB_INFERENCE`. This evaluator runs a frozen 8,199-row synthetic challenge as a preliminary mock-defense experiment. It is not the final sealed TEST_v2 evaluation. It performs no training, tuning, or checkpoint selection.

## Bundle contents and frozen inputs

- `input/normalizer_outputs.parquet` contains the unchanged 8,199 prepared rows and stored runtime `normalizer_output` values. The challenge SHA-256 is `c9b984f0e986907a6dc0c993a75bc28a2f63238a18d2fcae68416ffc8330ce91`; the prepared table SHA-256 is `29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f`.
- Condition A consumes the stored `normalizer_output`. `normalized_reference` is scoring/reference-only. Condition B consumes `non_normalized_input`. The paired IDs and targets remain unchanged.
- `runner.py`, `native/app/services/`, the pinned tokenizer reference, and the `lineage/` evidence files provide native inference and checkpoint provenance. The checkpoint is external and is not included in the ZIP.
- The companion notebook is distributed separately so it can pin the whole ZIP SHA-256 without a self-referential hash.

All 8,199 stored normalizer outputs were replay-verified with zero mismatches. The included provenance files preserve the source and resource hashes.

## Definitive Stage 3 model and lineage

The evaluator is bound to selected Stage 3 run `stage3_train_v2_20261123T054508Z_6c3a645b`, selected epoch 2, checkpoint `epoch_002.pt`, SHA-256 `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`. The model revision is `acb6b204dfb1afdd7476eae5da234cbcf8899846`; its frozen label vocabulary has 1,916 labels and SHA-256 `bdd25157621dbefc05b1f312c297222f0a5291bf913f5139927b74e466f7e747`. The three appended labels remain part of that vocabulary.

The observed checkpoint lineage is in `config.stage3_parent_provenance` and `metadata.stage3_parent`. The native validator checks both against the Stage 3 `run_manifest.json`, `resolved_config.json`, the Stage 3 copy of the Stage 2 selector result, and the original Stage 2 selector result packaged under `lineage/`. The two Stage 2 selector files are byte-identical with SHA-256 `64cc845cc219baa476f42597fbf976d6eb22a9bd54ba4d7fd0470f237e8e6e25`. They select Stage 2 run `stage2_train_v2_20261119T034227Z_8562c670`, epoch 1, checkpoint SHA-256 `231d66eea531228bc7888689cd883ae692597c6c00aac70579e87368ea3e35fc`.

The notebook expects the checkpoint at:

```text
MyDrive/FILLY_GEC/runs/stage3_train_v2/stage3_train_v2_20261123T054508Z_6c3a645b/training/stage3_train_v2_20261123T054508Z_6c3a645b/epoch_002.pt
```

It verifies the whole-file SHA and native checkpoint metadata before inference. `epoch_002.pt` is selected by the authenticated run identity and epoch result; its `selected_best` field is false because the trainer reserves true for the derived `best.pt`. No checkpoint metadata is rewritten.

## Colab runtime and smoke

Upload the versioned ZIP and companion notebook to `MyDrive/FILLY_GEC/mock_defense_colab_eval_20261119/`. The notebook verifies the ZIP SHA, CRC, every manifest member, the frozen input, and the external checkpoint SHA. It downloads model assets at the pinned revision, checks the exact six files in `tokenizer_reference/asset_sha256.json`, and copies only those files into a fresh isolated snapshot directory. Native `GECService` repeats the manifest and asset hash checks, then loads its config and tokenizer only from that directory. Transformers 5.22.1 leaves `config._commit_hash` unset for local and repo-ID loads, so revision proof comes from the pinned snapshot identity and file hashes. `AutoModel.from_config` loads architecture only; the Stage 3 checkpoint supplies all model weights through strict loading. Use a CUDA GPU runtime; A100, L4, and T4 are supported when memory permits. The environment preserves Colab's installed CUDA-enabled PyTorch and installs `transformers==5.22.1`, matching the Stage 3 production runtime; it does not downgrade Torch.

The notebook loads native `GECService` with the packaged Stage 3 and Stage 2 lineage evidence. Its smoke checks the selected Stage 3 checkpoint, revision, vocabulary, Stage 2 selection identity, CUDA loading, and one prepared Condition A example. It prints `FILLY_STAGE3_REAL_CHECKPOINT_SMOKE_PASS` only after all checks and inference succeed. The full-inference cell refuses to run until that smoke passes.

The full run reports periodic progress and writes `mock_defense_inference_outputs_8199.parquet`, `inference_manifest.json`, and resumable progress under `MyDrive/FILLY_GEC/mock_defense_colab_eval_20261119/`. The two conditions use one native GEC pass. Model weights remain FP32; `auto` uses BF16 autocast only when supported and otherwise FP32. The output keeps one row per prepared ID, including explicit null/error fields on failures. Do not score an output with failed rows.

This artifact remains `PRELIMINARY_SYNTHETIC_ONLY`; it is not final TEST_v2 and must not be described as a sealed test result.
