# Final independent review record v2.3

**Independent verdict: `FILLY_COMBINED_EVAL_PREP_VALID`.** The reviewer completed a re-review after the v2 reference sidecar, revised scorer, v4 FP32 bundle, and remaining-source audits were bound. This verdict covers the validity of evaluation preparation. It does not claim that GPU inference or post-Colab scoring has run.

## Evidence scope confirmed by the reviewer

The reviewer verified the corrected v2.2 audit bindings, v2 reference sidecar, corrected scorer, and v4 inference package. Specifically, review confirmed 900 accepted positive workbook rows, 300 per noise type, no GEC-clean controls in the adapted subset, and source-to-adapted text unchanged. The reference sidecar covers all 900 manual IDs with exact text replay. It distinguishes 599 single registered tags, 101 deterministic multi-edit registered sequences, 11 mixed registered/fallback sequences, 6 multi-edit fallback-only, 182 single fallback, and one identity alignment. Multiple deterministic edits are not treated as ambiguous. The known `SLG-0016`, 30 `NONE/NONE` Slang morphology rows, and `SLG-0060` mismatch remain disclosed.

The scorer uses exact full-label/source-span matching for fallback edit diagnostics; unregistered edits cannot create generic family true positives. Overall operation scores remain separate from ontology tag/family coverage. Runtime tag coverage is determined from the actual branch source-to-target and source-to-output alignments. The scorer and source rows have hash bindings in the companion inventory.

The reviewer verified that the 78 allowed normalizer-validation rows matched their signed row-payload SHA (`58cbe74dee8e4b120ffd4f4d02b59b8b894132f09d10e539c5046337eb531f71`), while all 20 reserved values were left undecoded and unparsed. The audit records 1,525 exact word-form reuse matches with manual text; these are lexical overlaps, not full-sentence leakage. It also checks the sample manifest and seven duplicate-data files, with no exact, case/whitespace, or token-fingerprint matches in those sources. These audits are scoped, not a repository-wide exhaustive inventory.

The reviewer verified the v4 bundle’s FP32-only contract, 19 internal asset hashes, checkpoint SHA, and inference-input SHA. The model-facing Parquet contains only `inference_id`, `sample_id`, `condition`, and `model_input`; the inference runner has no gold field access. The prior v3 auto-precision bundle remains unapproved and superseded.

## Current preparation inputs

The existing source is the 8,199-row `PRELIMINARY_SYNTHETIC_TUNING` challenge, which was used for Candidate D tuning; it is not a held-out confirmatory test. The 900 manual positives are separately labeled `FILLY_MANUAL_GEC_POSITIVE_EXTENSION`. Frozen Candidate D outputs cover 9,099 rows and have been hash/replay validated. The v4 inference input has 18,198 paired rows: one NORM and one RAW row per sample, 16,591 unique exact strings, and 1,607 exact input-string dedup savings. Input hashes and current artifact paths are listed in the companion inventory.

## Explicit limitations

**Excel visual QA was not performed.** Programmatic sheet, header, value, and source-preservation checks passed, but Excel rendering/desktop review was unavailable. Column widths, wrapping, readability, print layout, and other visual presentation remain unverified.

**No GPU inference or post-Colab scoring has run.** No Stage 3 prediction file, paired score file, final metric table, paired t-test, or ANOVA result exists. The experiment-table CSVs remain pending templates. This valid preparation verdict does not assert model performance or statistical significance.

The train/validation overlap audits cover the named artifacts and recognized fields recorded in the inventory. They do not establish that every file or diagnostic in the repository was searched. The 78-row validation set is prior normalizer tuning/validation data; its lexical overlaps are not held-out evidence. All examples were retained.

## Reproduction pointers

From the workspace root, use `ANTIGRAVITY_SUPPLEMENTAL_REVIEW_PACKET_v2_2.md` and its companion hash inventory for the selective validation/source-overlap reproduction commands. For the v4 inference input, resolve the v4 path before changing directories:

```powershell
$v4 = (Resolve-Path '.\Filly\reports\evaluation\combined_manual_extension\adapter_v4').Path
Push-Location (Join-Path $v4 'inference_work')
python .\runner.py validate --input (Join-Path $v4 'gec_inference_inputs.parquet')
python -m unittest discover -s .\tests -p 'test_*.py' -v
Pop-Location
```

Recompute every hash in `ANTIGRAVITY_FINAL_REVIEW_HASHES_v2_3.json`, compare the bundle’s internal manifest, and retain the independent reviewer’s verdict with these explicit visual and execution limitations.
