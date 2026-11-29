# Candidate D unified normalizer replay

## Result

The isolated unified-normalizer POC reproduced Candidate D on all **9,099** frozen input rows: 8,199 synthetic rows and 900 manual rows. All 9,099 row classifications are `NO_DIFFERENCE`.

- Normalized output: **9,099/9,099** exact matches.
- Zero-operation versus one-operation decision: **9,099/9,099** matches. Among the 7,492 rows with a selected operation, operation details match **7,492/7,492**; the 1,607 zero-operation rows also agree.
- Eligible candidate set, ranking order, operation-budget suppression, overlap suppression, and selected source/category/rule-ID provenance: **100% agreement** on compared rows.
- Current Candidate D replay versus the frozen baseline: zero output, selected-operation, and eligible-count mismatches.
- Determinism: second replay of all 9,099 inputs produced **0 trace-hash mismatches**.
- Automatic edits masked by curated matches: 705 eligible token counterfactuals in 704 rows. The full data had **zero exact no-op curated matches**; an isolated regression for this edge exists at `reports/curated_ngram_investigation/test_unified_normalizer.py::test_identity_curated_match_masks_automatic_candidate` (the curated worker reported 14/14 focused tests passing).

Candidate D's one-operation cap is per full input text/row. The normalizer does not split the text into sentences for that budget.

## Frozen inputs and provenance

The replay verified the frozen Candidate D source, generator, maximal mapping, synthetic input, pooled normalized artifact, and the normalizer's rules, vocabulary, and curated-mapping resource hashes against the normalization manifest. The adapted-manual input hash was `48b4151500abba377dccd628675608f4d43cf4a351ed45c70aa18e8611448401`; its 900 unique IDs and raw input texts match all pooled `manual_excel` rows. The manual audit read only `sample_id` and `non_normalized_input`.

The run loaded no GEC gold/reference/tag columns, invoked no GEC model, accessed no sealed TEST_v2 data, changed no production defaults, and tuned no mappings or thresholds.

## Runtime

Under this instrumented Python replay, Candidate D took 64.74 seconds (140.5 rows/second) and the unified POC took 71.09 seconds (128.0 rows/second) for the primary comparison pass. The full loop including trace comparisons took 165.29 seconds. `tracemalloc` peak for Python comparison objects was 132,055,833 bytes; this is not process RSS and excludes native allocator memory. Treat these figures as local comparative measurements, not a production capacity estimate.

## Unmeasured behavior

The harness did not compare diagnostic-callback side effects for automatic tokens that overlap curated matches, or rejected automatic-token diagnostics when candidate generation has no best candidate. Those are trace/observability checks outside the verified output and eligible-operation parity.

## Reproduction and artifacts

Run from the repository root:

```powershell
python reports/curated_ngram_investigation/behavior_equivalence_final/compare_candidate_d_unified_final.py
```

The run source hash recorded at launch and verified against the file is `2f8af256461cdfd15d3d45c60ecbddb0c7d337c0b21f4654aea66b10bce5a9db`. The POC module hash is `7bc6be332dd078673e789bfe8e2a1a14ac0c6bebc5ce69a8d000d77ac3fcfc65`.

- Row-level comparisons: `curated_integration_equivalence_rows.parquet` (SHA-256 `5a3bfad7b7b363a08fb5cb13f9055adc85de5eb201464723dca93867ae285176`).
- Machine-readable results: `curated_integration_equivalence_summary.json`.
- Timing and determinism details: `curated_integration_performance_benchmark.json`.

The JSON files include post-run scope notes; those additions did not alter the row-level Parquet.
