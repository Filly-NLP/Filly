# FILLY one-shot maximal-curated sweep

This package scores four frozen local normalizer outputs on the 8,199-row synthetic tuning set. It uses `PRELIMINARY_SYNTHETIC_TUNING`; the set is not held out.

The Colab notebook runs Stage 3 only. It consumes the frozen candidate Parquet, checks its SHA-256 and lineage, reuses exact normalized sentence predictions from provenance-validated local historical/short-token/confidence caches, infers only unresolved sentence forms on GPU, maps predictions back to candidate rows, and scores all candidates on the common source `non_normalized_input` against `grammar_target`.

Candidate B and D use a per-sentence normalization budget derived from the synthetic generator's one-noise-per-sentence design. They are labeled `CHALLENGE_STRUCTURE_AWARE_TUNING`. Candidate C and the maximal-curation portion of D are labeled `MAXIMAL_CURATED_TUNING_UPPER_BOUND`; those mappings can intentionally include risky forms. These experiments do not change or promote production normalizer settings.

The completed reviewed-curated Stage 3 output was only available in Drive when this package was prepared. It is listed in the bundle manifest as unavailable and is not reconstructed or substituted. Existing local cache rows remain eligible only on exact full input-string match and compatible model/checkpoint provenance.

## Run in Colab

1. Copy the ZIP and its detached notebook to `MyDrive/FILLY_GEC/one_shot_maximal_curated_sweep_8199/`.
2. Open the notebook, choose a GPU runtime with BF16 support, and run the cells from top to bottom.
3. Put `epoch_002.pt` at the checkpoint path named in the notebook. Its SHA-256 must be `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`.
4. Results are written under `MyDrive/FILLY_GEC/one_shot_maximal_curated_sweep_8199/results/<candidate-sha-prefix>/`.

The notebook writes `candidate_gec_outputs.parquet`, `candidate_gec_inference_manifest.json`, `candidate_gec_progress.jsonl`, and a `scoring/` directory containing common-source metrics, noise-type metrics, candidate ranking, JSON summary, and Markdown summary.

The bundle does not contain or execute the local normalizer, generate mappings, or apply sentence budgets. It does not access TEST_v2 or retrain GEC.
