# FILLY local-normalizer / Colab-GEC tuning bundle

**PRELIMINARY_SYNTHETIC_TUNING.** The 8,199-row synthetic challenge is used for tuning and candidate selection. These are not untouched held-out results. The sealed `TEST_v2` split remains untouched.

## Workflow

The local normalizer outputs are frozen in `candidate_normalizer_inputs.parquet`. This bundle's Colab notebook never imports or executes FILLY normalizer code. It verifies the candidate artifact and challenge provenance, loads the selected Stage 3 model once, runs GEC over the frozen candidate outputs, scores every final result from the original `non_normalized_input` against `grammar_target`, and compares candidates with the already validated GEC-only and old-normalizer outputs.

The candidate Parquet is long form, with one row per candidate/sample pair and the original source and target copied onto each row. The row-level GEC output keeps `sentence_exact`, available expected GEC tags and gold edit metadata, and parent tag metadata from the prepared challenge. Those gold fields are never passed to the model. Predicted aligned-tag analysis is explicitly marked unsupported because Stage 3 final-text inference does not retain a token-aligned predicted tag sequence.

## Required files

1. `filly_normalizer_8199_gec_only_colab_bundle.zip`
2. `epoch_002.pt`, SHA-256 `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`

Run the detached companion notebook `FILLY_NORMALIZER_8199_TUNING.ipynb` beside the ZIP. It pins and checks the exact ZIP SHA automatically. The same runnable notebook is inside the ZIP; because a ZIP cannot contain its own whole-archive SHA, that copy prompts you for the published digest shown in the `.sha256` sidecar or build manifest. Put the ZIP at `MyDrive/FILLY_GEC/normalizer_tuning_8199/filly_normalizer_8199_gec_only_colab_bundle.zip` and keep `epoch_002.pt` at its canonical Stage 3 run path under `MyDrive/FILLY_GEC/runs/stage3_train_v2/`. Both notebook modes verify the archive member manifest, candidate SHA, checkpoint SHA, challenge SHA, historical output SHA, and pinned encoder assets before inference.

## Historical outputs

The bundle carries the unchanged prepared challenge rows and the existing `mock_defense_inference_outputs_8199.parquet` plus its verified manifest. The inference artifact contains both `non_normalized_gec_output` (GEC-only) and `normalized_gec_output` (old normalizer). Candidate rows whose exact full normalized input text matches a historical input with one agreed prediction reuse that validated output; all other rows use Stage 3. Reuse counts and conditions are recorded in the output manifest and every row. Historical outputs are never reused as sentence-level predictions.

## Result label and selection

Primary selection metric is aggregate common-source F0.5. Tie-breakers, frozen before scoring, are precision, ERR, recall, sentence exact rate, fewer canonical token edits from source to frozen candidate input, then simpler configuration. Statistical outputs are labeled `TUNING-SET DIAGNOSTICS` because this challenge is used for selection.

The notebook writes `candidate_gec_outputs.parquet`, candidate and noise-type metrics, candidate ranking, paired bootstrap intervals, exact McNemar tests, and summary JSON/Markdown to the Drive output folder. No model training or checkpoint changes occur.
