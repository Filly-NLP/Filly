# Antigravity review: v5 encoder packaging correction

Independent verdict: `FILLY_COMBINED_EVAL_V5_BUNDLE_VALID`.

The previously distributed v4 package reached a real Colab runtime preflight and failed before Stage 3 inference with `ValueError: pinned encoder asset manifest is absent or has a SHA-256 mismatch`. The extracted v4 ZIP lacked the entire `tokenizer_reference` directory. Its internal file-manifest check had only proved that listed files existed; it had not proved that all runtime-required files were listed. V4 is superseded by v5. This is a packaging fix, not a Candidate D, dataset, inference, scoring, or checkpoint change.

The canonical frozen snapshot is `Filly/reports/mock_defense_colab_eval_20261119/tokenizer_reference/`. It was not downloaded or regenerated. Both the snapshot and a fresh extraction of the final v5 ZIP passed these checks: exact seven directory entries; exact JSON object with model ID `jcblaise/roberta-tagalog-large`, revision `acb6b204dfb1afdd7476eae5da234cbcf8899846` and the six SHA-256 entries below; and all individual hashes.

| File | SHA-256 |
|---|---|
| asset_sha256.json | 880430de8db2a00b899ddb569370b5792834684f64d41987428a0b09c82f3bde |
| config.json | a42c8a4bb706380fbedcf43011ec251b7a58c8813a253b82519ddc1dba2ca9c8 |
| merges.txt | 59c36608e829462775c973a147031e06fa114e7e770d13aec29b5e5bd9d24941 |
| special_tokens_map.json | c611b1f7d416eb001ee4f293d903ea8c88e703463f1d403f1866a0352743fd00 |
| tokenizer.json | cabd3923e6ea36f893a795cb969cf8b5ea46a8dde52f3a18732353fb88c22b73 |
| tokenizer_config.json | ce9d55aa41f019c341fa67a0135192816078cea8c1559e80d6037095bf9f3cad |
| vocab.json | 1f0873d47572ac985178c802762781b0f602e55e66a5dfd32e852d8599a3438a |

The independent reviewer extracted the final ZIP into a separate fresh temporary directory and verified all 27 members, all 26 entries in its internal bundle manifest, the asset contract against the extracted runner, and exact input schema and hash. Every v4 payload file except the intentionally updated bundle manifest is byte-identical; the seven encoder assets are the only added files. The unchanged extracted runner's own encoder-asset staging validation passed. This confirms no inference logic, trace instrumentation, precision policy or input text was changed by this package build. The detached notebook adds a standalone asset preflight that prints `ENCODER_ASSETS_VALID` before the inference call.

## Hashes and reproduction

- V4 parent ZIP SHA-256: `b3471f0a1f7f1b0bb97c5ab9558c165c5fe60efc2da15bcee239c34bf9ea3ca3`.
- V5 ZIP SHA-256: `a5fdb5f6d11b90dc22ae9dcd0f059fa294934410223dde4f3fe514ea3fca1321`.
- V5 notebook SHA-256: `c5e254b736a8c91ee5cc006996810dd0381ee2f7d3e2f10bea2ffc2d8bdeb630`.
- Inference Parquet SHA-256: `0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35`.
- Checkpoint `epoch_002.pt` SHA-256: `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`.

From the workspace root in PowerShell, run:

```powershell
$v5 = (Resolve-Path '.\Filly\reports\evaluation\combined_manual_extension\adapter_v5').Path
Push-Location $v5
python -m unittest -v test_v5_bundle
Get-FileHash -Algorithm SHA256 '.\filly_gec_inference_only_bundle.zip', '.\FILLY_GEC_INFERENCE_ONLY_v5.ipynb'
Pop-Location
```

`test_v5_bundle` extracts the final ZIP into fresh temporary directories; validates all assets and the entire bundle member list; compares old payload bytes to v4; executes the actual notebook preflight; and checks that a missing, modified or extra asset fails. `v5_build_verification.json` records the source and post-ZIP checks. `build_v5.py` builds only into an empty v5 output location and refuses to overwrite prior packages.

Run the v5 notebook with a GPU and upload the ZIP unchanged as `MyDrive/FILLY_GEC/evaluation/combined_manual_extension/adapter_v5/filly_gec_inference_only_bundle.zip`. The notebook retains the checkpoint path and validation, four-column input contract, float32 mode, tag traces and GEC-only execution. This v5 remediation has not been run on Colab or performed model inference; the prior Colab attempt failed before inference. Refer to `adapter_v4/ANTIGRAVITY_FINAL_REVIEW_v2_3.md` for dataset and scorer review, and recheck its hash bindings along with this packaging correction.
