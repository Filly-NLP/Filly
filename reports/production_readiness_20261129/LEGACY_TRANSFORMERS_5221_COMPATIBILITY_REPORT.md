# Legacy GEC compatibility probe under Transformers 5.22.1

**Result:** `BOUNDED_LEGACY_TRANSFORMERS_5221_PARITY_VALID_WITH_CONFIG_PROOF_ADAPTATION`

The same real legacy `best.pt` weights were loaded sequentially on CPU under the installed Transformers 5.16.1 runtime and an isolated Transformers 5.22.1 overlay. Both services inferred the same deterministic 100 source-only DEV_v2 inputs. There were no differences in input text, input tokenization, output tokenization, predicted label sequences, or corrected text (100/100 for every field; zero differing rows).

The legacy checkpoint SHA-256 was `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09`. Both receipts report 1,913 labels, the same vocabulary hash, model revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`, CPU inference, and the same Stage 3 `run`/epoch 2 legacy checkpoint metadata. Input rows came from the already authorized bounded DEV_v2 source-only sample (`f35e1a8bbcd5f6c83975ce522a641925f7b56b17b0461806a76043752326449a`); only `pair_id`, `source_text`, and `is_errorful` were read. `TEST_v2` was not accessed.

The current production legacy loader still rejects 5.22.1 at its exact-version guard. A separate scratch copy of the application loader was used for the 5.22.1 run. That copy changed the expected legacy Transformers version and loaded `AutoConfig` from the tokenizer's exact cached snapshot only after all six pinned encoder/tokenizer assets matched their canonical SHA-256 values. This verification is needed because Transformers 5.22.1 returns a local config with `_commit_hash=None`; the unchanged legacy revision validator rejects that value. The scratch changes were confined to `%TEMP%\filly_legacy_transformers_5221_probe_20261129`; no application source or installed package was changed, and no third-party module was monkey-patched.

Receipts preserve every input, token sequence, label, and output:

- `legacy_gec_5161_predictions_100.json`
- `legacy_gec_5221_adapted_predictions_100.json`

This shows bounded inference parity for this checkpoint and sample after the config identity proof is adapted. It does not by itself validate a repository dependency change, all backend tests under 5.22.1, or full-distribution legacy behavior. A production dependency solution must keep the pinned snapshot asset proof in the legacy path and preserve the strict failure behavior when assets or revision do not match.
