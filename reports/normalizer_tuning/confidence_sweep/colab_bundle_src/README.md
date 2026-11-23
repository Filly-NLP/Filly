# FILLY confidence and abstention sweep bundle

**PRELIMINARY_SYNTHETIC_TUNING.** This frozen 8,199-row synthetic challenge is being used for threshold selection. Its results are tuning diagnostics, not untouched held-out evaluation.

The candidate Parquet is generated locally before packaging. The Colab bundle does not import the normalizer, create candidates, calculate confidence features, or choose thresholds. It verifies the frozen candidate inputs and provenance, reuses exact unambiguous outputs from both the historical GEC-only/old-normalizer run and the validated four-candidate run, then runs Stage 3 only for unresolved sentence inputs. It maps predictions back to every candidate/sample row and scores all branches from `non_normalized_input` to `grammar_target`.

## Required uploads

1. The deterministic `filly_normalizer_confidence_sweep_8199_<candidate-sha-prefix>_bundle.zip` generated beside this README.
2. `epoch_002.pt`, SHA-256 `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`.
3. The detached companion notebook generated beside the ZIP.

Put the ZIP and notebook under `MyDrive/FILLY_GEC/normalizer_confidence_sweep_8199/`. Keep the checkpoint at its canonical Stage 3 run path under `MyDrive/FILLY_GEC/runs/stage3_train_v2/`. Select a GPU with BF16 support and run the notebook cells from top to bottom; BF16 is required to match the prior reusable prediction provenance.

The notebook verifies every ZIP member, the frozen candidate artifact, historical artifacts, the prior prediction artifact and manifest, the checkpoint, and pinned encoder revision before inference. It reports candidate-row reuse separately from unique full strings and unique sentence inputs sent to Stage 3. Results go to `results/<candidate-artifact-sha-prefix>/`; the notebook stops if that directory already exists. Scoring outputs include aggregate and noise-type metrics, candidate ranking, per-candidate tradeoffs against the anchor, paired tuning-set diagnostics, row-level predictions, sentence-level confidence/outcome associations, and provenance manifests.

No checkpoint is changed or trained. `TEST_v2` is not included in this bundle and is not accessed.
