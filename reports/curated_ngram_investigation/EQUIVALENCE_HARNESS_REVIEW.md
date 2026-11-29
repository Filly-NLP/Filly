# Independent equivalence harness review

## Verdict

`EQUIVALENCE_HARNESS_VALID`

The final harness and replay provide adequate evidence that the isolated unified-normalizer POC reproduces frozen Candidate D behavior on the pinned 9,099-row population. The verdict is limited to the measured normalization and candidate-selection dimensions below. It does not establish improved normalization quality, generalization beyond these inputs, complete diagnostic-trace parity, or production readiness.

## What was independently checked

- The final runner source hash recorded at launch is `2f8af256461cdfd15d3d45c60ecbddb0c7d337c0b21f4654aea66b10bce5a9db`; it matches the current runner file.
- The POC module hash is `7bc6be332dd078673e789bfe8e2a1a14ac0c6bebc5ce69a8d000d77ac3fcfc65`.
- The row-level Parquet hash is `5a3bfad7b7b363a08fb5cb13f9055adc85de5eb201464723dca93867ae285176`; it matches the hash in both result JSON files.
- Frozen source hashes cover the normalizer and Candidate D generator, maximal mapping, frozen synthetic challenge and Candidate D artifact, pooled normalized input, adapted manual input, and normalizer rules, vocabulary, and curated mappings. The runner fails closed on hash or manifest mismatches.
- The harness imports the original Candidate D generator and calls its `select_runtime_operations` as the current-path comparator. It separately verifies the synthetic rows against the frozen Candidate D artifact and checks that a fresh current-path replay has zero output, selected-operation, and eligible-count mismatches against that frozen record.
- The pooled input is 8,199 synthetic rows plus 900 manual rows. The harness explicitly reads only IDs, source type, raw input, frozen normalized output, Candidate D operation trace, and eligibility count from the pooled artifact. It independently verifies all 900 manual IDs and raw texts against the adapted manual source. No GEC targets, references, tags, model, or sealed TEST_v2 data were used.
- The comparison runner and the POC are separate code paths. The runner is pinned and its replay output is row-level, allowing the aggregate claims to be audited rather than inferred from a handful of examples.

## Replay results

Inspection of all 9,099 row records confirms:

| Dimension | Agreement |
| --- | ---: |
| Frozen/current/proposed normalized output | 9,099 / 9,099 |
| Zero-operation versus one-operation decision | 9,099 / 9,099 |
| Selected operation details | 7,492 / 7,492 selected rows |
| Eligible candidate set and ranking | 9,099 / 9,099 sets; 7,492 / 7,492 ranked rows |
| Budget and curated-overlap suppression | 9,099 / 9,099 for each |
| Selected provenance | 7,492 / 7,492 selected rows |
| Current Candidate D versus frozen baseline control | 0 mismatches |
| Deterministic second replay | 0 trace-hash mismatches across 9,099 rows |

All row classifications are `NO_DIFFERENCE`. The replay includes 1,607 zero-operation rows and 7,492 selected-operation rows. It observes 1,565 rows with budget-suppressed candidates. The 704 rows where a curated match masks at least one otherwise eligible automatic edit are a counterfactual suppression measure; those automatic edits do not become selectable operations in the proposed path.

The harness uses the same input order for both paths and records selected span, replacement, source, confidence evidence, candidate ranking, budget suppression, and overlap suppression. I independently inspected the Parquet booleans and cohort counts; they agree with the summary. The 8,199 synthetic and 900 manual cohort results are each 100% on the reported dimensions.

## Scope limits and qualifications

- The JSON `post_run_scope_notes` fields were added after the replay. They explicitly record `added_after_replay=true` and `row_level_parquet_unchanged=true`; treat them as explanatory metadata, not measurements emitted during the run. The run-bound row Parquet hash is unchanged.
- No exact no-op curated match occurred in these 9,099 rows. The no-op blocker behavior is covered by a targeted unit regression (`test_identity_curated_match_masks_automatic_candidate`), and the POC author reported 14 focused tests passing. The full replay therefore validates the broader curated overlap behavior but does not establish full-population frequency or parity for that exact edge.
- Diagnostic callback side effects for automatic tokens masked by curated matches were not compared. The POC enumerates automatic candidates before shared overlap resolution, so it can call the callback for a token that the current curated-first normalizer skips. Rejected-token diagnostics with no best candidate were also outside the measured comparison. Output and eligible-operation parity should not be described as complete observability parity.
- The current baseline's serialized trace does not carry curated source IDs. The harness reconstructs those IDs from the pinned curated mapping resource before comparing them with POC provenance. The result establishes consistency with that source mapping, not a historical baseline trace field that was never serialized.
- The current and proposed timing totals were 64.74 seconds and 71.09 seconds respectively (140.5 versus 128.0 rows/second) in this local instrumented run. This is about 9.8% more elapsed time for the POC. It is a comparative measurement, not a production capacity result. The reported 132,055,833-byte `tracemalloc` peak includes comparison rows/traces, excludes native allocator memory, and is not peak RSS.
- Candidate D's configured budget is one operation per full input text/row; this runner does not segment arbitrary text into sentences. The legacy candidate name contains “per_sentence,” but the observed selector receives each complete text argument.

## Review conclusion

The replay justifies a **GO for the isolated parity POC and its design review**. It does not justify switching production behavior. Before production use, separately compare callback and rejected-token diagnostic semantics, test concurrent calls and callback behavior under concurrent use, assess API compatibility and runtime cost in the intended service, and preserve the frozen hashes and one-operation-per-input-text scope.

`EQUIVALENCE_HARNESS_VALID`
