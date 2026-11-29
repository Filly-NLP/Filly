# Addendum v2.1 — corrected PowerShell verification paths

This addendum corrects the command block in `ANTIGRAVITY_SUPPLEMENTAL_REVIEW_PACKET_v2.md`. The prior packet and its hash inventory remain unchanged. Use this command block instead of its earlier path example.

The v2 packet SHA-256 is `df98824d0d190ae846c61589931c56a4ce2d75febea83cdc2bb8255c7c53ca11`. The authoritative v4 bundle SHA-256 is `b3471f0a1f7f1b0bb97c5ab9558c165c5fe60efc2da15bcee239c34bf9ea3ca3`. This addendum leaves the evaluation verdict at `FILLY_COMBINED_EVAL_PREP_INVALID_PENDING_INDEPENDENT_RE_REVIEW`.

```powershell
$v4 = (Resolve-Path '.\Filly\reports\evaluation\combined_manual_extension\adapter_v4').Path
$scoring = (Resolve-Path '.\Filly\reports\evaluation\combined_manual_extension\scoring_work').Path
Push-Location (Join-Path $v4 'inference_work')
python .\runner.py validate --input (Join-Path $v4 'gec_inference_inputs.parquet')
python -m unittest discover -s .\tests -p 'test_*.py' -v
Pop-Location
Push-Location $scoring
python -c "import test_scoring_contract as t; tests=[(n,f) for n,f in vars(t).items() if n.startswith('test_') and callable(f)]; [f() for n,f in tests]; print(str(len(tests)) + ' focused scorer checks passed')"
Pop-Location
Get-FileHash -Algorithm SHA256 (Join-Path $v4 'filly_gec_inference_only_bundle.zip')
Get-FileHash -Algorithm SHA256 (Join-Path $v4 'FILLY_GEC_INFERENCE_ONLY_v4.ipynb')
Get-FileHash -Algorithm SHA256 (Join-Path $v4 'gec_inference_inputs.parquet')
Get-FileHash -Algorithm SHA256 '.\Filly\reports\evaluation\combined_manual_extension\adapter_v3\manual_extension_tag_alignment_reassessment_v2.csv'
Get-FileHash -Algorithm SHA256 '.\Filly\reports\evaluation\combined_manual_extension\scoring_work\score_combined_evaluation.py'
```

`$v4` is resolved before `Push-Location`, so `Join-Path $v4 ...` continues to point to the absolute adapter-v4 directory while commands run inside `inference_work`. The v4 ZIP still validates all 19 internal file hashes, the pinned checkpoint, and the four-column input hash. GPU inference has not been run; the FP32 v4 bundle supersedes the unapproved BF16-capable v3 bundle.

See `ANTIGRAVITY_SUPPLEMENTAL_EXPECTED_HASHES_v2_1.json` for the versioned hashes binding this addendum to v2 and the current v4/scorer/sidecar artifacts.
