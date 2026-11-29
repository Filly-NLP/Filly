# Addendum v2.2 — remaining source overlap evidence and visual QA limit

This additive evidence supplement preserves the v2, v2.1, and original v3 packet files without modification. It binds the additional remaining-source audit and carries forward the current verdict: `FILLY_COMBINED_EVAL_PREP_INVALID_PENDING_INDEPENDENT_RE_REVIEW`.

## 78-row validation source audit

The new audit is `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\reports\evaluation\combined_manual_extension\leakage_work\dev_review`. It uses the workbook SHA-256 `242d2789888fd284ff05dcf4b43ab44ec0ab7bb3986bcfaaefac3b78e9eb356b` and 900 manual positive rows. It reads and decodes only 78 signed-off normalizer validation rows from `efficient-spelling-normalization-filipino-main/data/test_words.csv`, verifying their canonical row-payload SHA-256 `58cbe74dee8e4b120ffd4f4d02b59b8b894132f09d10e539c5046337eb531f71` against the same expected SHA in the baseline manifest. It identifies 20 reserved normalizer test rows but decodes/parses zero of their values; non-validation ZIP row bytes are streamed and discarded without decoding.

The audit records 1,525 exact lexical word-form reuse records between validation pairs and manual text. It found no whole sentence matches: all recorded matches have class `EXACT_WORD_FORM_IN_MANUAL_TEXT`, and the 78-row set is a prior normalizer tuning/validation set, so this is tuning overlap rather than held-out confirmation. It does not justify dropping any row; no samples were removed.

## Seven duplicate data files and sample manifest

The audit also checks the FILLY single-pass sample manifest plus seven `duplicate_data_*.csv` files, with each file hash, row count, and searched text fields recorded in `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\reports\evaluation\combined_manual_extension\leakage_work\dev_review\remaining_diagnostic_overlap_manifest.json`. Across these eight named diagnostic sources it found no exact-text, case/whitespace, or token-multiset fingerprint matches. This scope is specific to those files and recognized text columns; it is not a repository-wide exhaustive search. The exact source-file hashes are preserved in the JSON audit and repeated in the supplemental expected-hashes inventory.

## Visual QA limitation

The adapted workbook’s sheets, values, and source preservation were checked programmatically. Excel visual rendering/desktop QA was unavailable in this environment, so page/sheet appearance, widths, wrapping, and print layout remain visually unverified. This limitation does not change the source values, and it must remain disclosed until someone verifies the workbook visually in Excel or an equivalent renderer.

## Existing alignment and scoring controls

This supplement does not change v2’s corrected reference-alignment interpretation: 599 singleton registered rows plus 101 deterministic multi-edit rows with only registered labels give 700/900 full registered tag-sequence support; the remaining fallback/mixed/identity cases stay separate. It does not change the v4 FP32-only bundle, final scorer, or branch input. The v4 bundle still validates all 19 member hashes plus the pinned checkpoint and inference input. No GPU inference or post-Colab scoring result exists. The previous adapter_v3 auto-precision BF16-capable bundle remains unapproved and superseded.

## Reproduction commands

From the workspace root, run the audit only in a clean reproduction copy because it refuses to overwrite its outputs:

```powershell
python .\reports\evaluation\combined_manual_extension\leakage_work\dev_review\audit_remaining_sources.py
Get-FileHash -Algorithm SHA256 '.\reports\evaluation\combined_manual_extension\leakage_work\dev_review\remaining_diagnostic_overlaps.csv'
Get-FileHash -Algorithm SHA256 '.\reports\evaluation\combined_manual_extension\leakage_work\dev_review\remaining_diagnostic_overlap_manifest.json'
```

The audit’s built-in guards require exactly 78 validation rows and 20 reserved indices, decode no reserved values, check the validation-only payload hash, and confirm the workbook SHA. To verify the duplicate data source files independently, compare each listed path and SHA in the manifest. The supplemental hash inventory links this addendum to v2/v2.1, v4 inference assets, the sidecar, scorer, and source files.

## Review status

An independent reviewer is rechecking the final scorer, corrected sidecar, v4 FP32 runtime bundle, and expanded overlap audit. Until that review returns a valid verdict, retain `FILLY_COMBINED_EVAL_PREP_INVALID`. Workbook visual QA also remains open.
