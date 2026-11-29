# Independent review: legacy GEC on Transformers 5.22.1

## Verdict

`LEGACY_TRANSFORMERS_5221_BOUNDED_PARITY_VALID_WITH_PINNED_ASSET_PROOF`

I independently compared the two saved real-weight receipts. Both use the same `best.pt` SHA-256 (`4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09`), source dataset SHA-256, 100 row IDs, and source-only columns. `TEST_v2` is false in both receipts. Input text, input tokens, output tokens, predicted labels, corrected text, and `model_invoked` agree on 100/100 rows; there are zero differing row IDs.

The 5.22.1 scratch loader changed the legacy expected version and replaced the remote-revision config load with a local config load from the exact snapshot located through the tokenizer assets. Before accepting an absent Transformers `_commit_hash`, it ran the production helpers that require the pinned model repository and revision and verify all six config/tokenizer asset SHA-256 values. The shared revision validator permits the missing hash only when this asset verification succeeds, and rejects a conflicting nonempty hash. The tokenizer remains fast with prefix-space enabled. This is a concrete, fail-closed identity proof for the tested cache snapshot; the scratch source and runtime files stayed outside the repository.

This supports a minimal production adaptation: use the shared 5.22.1 runtime and apply verified-snapshot config loading to the legacy profile when Transformers omits `_commit_hash`. Do not merely relax the version check or accept a missing revision without the asset proof. The bounded evidence establishes 100-row deterministic inference parity for this legacy checkpoint on CPU. It does not establish all legacy behavior or dependency-wide compatibility.

Before accepting the dependency gate, implement this narrow adaptation in the production loader and verify in a fresh environment created from the repository dependency declaration. Run the full relevant backend, GEC, and CLI suites under 5.22.1; cover correct and wrong/missing snapshot assets, absent and conflicting commit hashes, tokenizer identity, strict legacy and Stage 3 checkpoint identity, and clean startup failure. Preserve the Stage 3 exact version and no-fallback checks. No Stage 3 default activation is approved by this legacy-only probe.
