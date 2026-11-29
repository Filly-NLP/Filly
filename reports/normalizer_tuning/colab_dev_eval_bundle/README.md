# FILLY normalizer DEV_v2 comparison bundle

This bundle runs a paired common-source comparison on the complete Stage3 DEV_v2 set. It compares direct GEC, the captured baseline normalizer, and a selected normalizer candidate. Every final prediction is scored from the same raw `source_text` against the same `target_text` with FILLY's canonical source-relative token edit scorer.

The fixed DEV input contains 50,400 rows and has SHA-256 `f35e1a8bbcd5f6c83975ce522a641925f7b56b17b0461806a76043752326449a`. This is the Stage3 DEV_v2 checkpoint-selection set, so it is suitable for engineering selection but not an independent final test. No synthetic test split, mock-defense challenge, or final TEST_v2 data is included. The Stage3 checkpoint is intentionally excluded from this ZIP. Supply `epoch_002.pt` separately; the native runtime verifies its exact SHA-256, model run, epoch, parent lineage, encoder assets, and vocabulary before inference.

## Candidate binding

`candidate_config.json` binds the selected provisional candidate: `minimum_token_length_for_dld2=4`. Automatic corrections shorter than four characters are limited to DLD1; curated whole-form mappings retain their existing priority and behavior. Candidate code is a separate snapshot under `candidate/backend/app/services/normalizer.py`; it uses the same captured normalizer artifacts as the baseline. The configuration, code, artifacts, DEV data, runtime, and scorer are hash-bound in `bundle_manifest.json`. The manifest intentionally excludes the external checkpoint bytes, which are checked against the fixed hash below.

For baseline reproduction, use `candidate_config.baseline_control.json`. It loads a second normalizer module and instance from the captured baseline code and resources. The normalizer-only DEV comparison that selected the threshold has 78 word pairs and no reliable noise-category labels. Selection on those rows does not establish an end-to-end gain; the full Stage3 comparison below is still required.

The 78-pair production-text-path comparison used TP = correct target changes, FP = other changes, and FN = needed corrections left unresolved. The threshold-4 gate changed the counts from 35/6/42 to 35/4/42, moving word-pair F0.5 from 0.7261 to 0.7511 while exact accuracy stayed 35/78. In a separate 6,074-entry valid-word diagnostic, changed forms decreased from 486 to 482. These small, partly overlapping diagnostics have no dependable category labels and do not measure sentence-level GEC effects; the lower FP count is a rationale to evaluate the candidate, not evidence of a full-pipeline gain.

The baseline copy and artifacts are snapshots of the local state when this bundle was built. The package manifest records each file hash. Use a new bundle build if the baseline changes.

## Colab steps

1. Start a GPU runtime. Upload and extract this ZIP, then upload the verified Stage3 `epoch_002.pt` to the extracted bundle directory.
2. Install the listed Python packages. Keep the Colab-provided PyTorch build so it retains GPU support; record its version in the inference manifest.
3. For baseline reproduction, prepare both normalizer outputs from source text only with the explicit baseline-control config:

   ```bash
   python prepare_dev_inputs.py --candidate-config candidate_config.baseline_control.json
   ```

   The script checks the DEV_v2 SHA and row count. It carries the gold target forward for scoring but never passes `target_text` to either normalizer.

   Run the baseline branches on the same verified checkpoint and score them. In this baseline-control run, the candidate branch intentionally duplicates the baseline normalizer and is only a reproduction check:

   ```bash
   python infer_stage3_dev.py --checkpoint epoch_002.pt --device auto --precision auto --batch-size 32
   python score_dev_pipeline.py
   ```

4. Run the already-bound threshold-4 candidate in the same Colab runtime. Its configuration is enabled by default; prepare a separate artifact so the baseline reproduction remains available:

   ```bash
   python prepare_dev_inputs.py --candidate-config candidate_config.json --output work/selected_prepared_dev_v2.parquet
   ```

   Run the same frozen Stage3 checkpoint over raw, baseline-normalized, and candidate-normalized sentence forms, using the selected prepared file:

   ```bash
   python infer_stage3_dev.py --input work/selected_prepared_dev_v2.parquet --output work/selected_predictions.parquet --progress work/selected_sentence_predictions.jsonl --checkpoint epoch_002.pt --device auto --precision auto --batch-size 32
   ```

   Model inference reads only `pair_id`, `source_text`, and the two normalized fields. The append-only progress file supports a restart with identical input, checkpoint, device, and precision. CUDA out-of-memory errors reduce batch size deterministically.

5. Score the complete paired output and generate 2,000 paired bootstrap replicates:

   ```bash
   python score_dev_pipeline.py --prepared work/selected_prepared_dev_v2.parquet --predictions work/selected_predictions.parquet --output work/selected_metrics.json --bootstrap-replicates 2000 --seed 20261123
   ```

   Outputs are written under `work/`. The scorer also runs exact paired McNemar tests for sentence-exact differences.

The input SHA-256 is `f35e1a8bbcd5f6c83975ce522a641925f7b56b17b0461806a76043752326449a` (50,400 rows). The required external checkpoint SHA-256 is `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449` (Stage3 run `stage3_train_v2_20261123T054508Z_6c3a645b`, epoch 2). Both baseline and candidate runs must use that same checkpoint and the scorer must receive each run's matching prepared and prediction files.

For a quick harness smoke check, `prepare_dev_inputs.py --limit 4` and `infer_stage3_dev.py --limit 4` are allowed. Such subset artifacts are marked as smoke-only, and the scorer refuses to report them as full DEV metrics. Do not use a smoke subset for candidate selection.

## Reproducibility and interpretation

The full DEV set is fixed, not randomly split. Model-input candidates are deduplicated by exact sentence form and passed through the canonical Stage3 tokenizer and decoder. Prediction rows are kept in original DEV order and joined by `pair_id` before scoring. The bootstrap resamples paired rows within the fixed identity/errorful strata.

This DEV set is provisional development data. It supports engineering comparison and does not provide final thesis or sealed TEST_v2 results. Its fields do not encode slang, abbreviation, or spelling-variation groups, so use the separate 78-row normalizer DEV for normalizer-only lexical precision diagnostics.
