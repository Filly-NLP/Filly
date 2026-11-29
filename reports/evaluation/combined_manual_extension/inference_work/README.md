# FILLY Stage 3 inference bundle

This directory contains a clean Stage 3 inference runner. Its only data input
is a Parquet file with exactly four columns: `inference_id`, `sample_id`,
`condition`, and `model_input`. Each sample must have one `NORM` and one `RAW`
row. The runner has no evaluation references, targets, gold edit labels, or
normalizer code.

The runner uses the frozen Stage 3 `epoch_002.pt` checkpoint and pinned encoder
assets. It applies the runtime's native sentence segmentation, tokenization,
label sanitizer, edit application, and one-pass inference configuration. The
prediction artifact stores every input token's model-native tag, detector
probability, applied tag, rejections, sentence edits, and final text. Repeated
model inputs are run once and mapped back to all inference IDs.

The Colab notebook is created as a detached file when `build_bundle.py` is run
with the final inference input. It mounts Drive, verifies the bundle and input
hashes, checks the checkpoint and GPU runtime, and invokes only this inference
runner. It does not perform normalization or evaluation.

The checkpoint must be at:

`MyDrive/FILLY_GEC/runs/stage3_train_v2/stage3_train_v2_20261123T054508Z_6c3a645b/training/stage3_train_v2_20261123T054508Z_6c3a645b/epoch_002.pt`

Expected SHA-256:

`90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`

The input rows are sentence-batched internally after using the same runtime
sentence segmentation. This permits safe batching and sentence-level exact
deduplication while preserving one output row per inference ID. Model-native
and applied tags remain separate in all output traces.
