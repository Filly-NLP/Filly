# Production normalizer architecture review

## Verdict

`PRODUCTION_NORMALIZER_ARCHITECTURE_VALID`

The production module at `backend/app/services/unified_normalizer.py` has distinct curated and automatic providers that emit the same immutable `NormalizationCandidate` record. The common resolver relies on the `blocks_overlaps` capability. The common selector relies on `eligible`, `selectable`, `selection_priority`, and a deterministic `selection_key`. Neither common decision path branches on `kind`, source, or provenance.

## Findings

- Curated exact-form matching, case restoration, category/ID provenance, and no-op blocker creation live in `CuratedCandidateProvider`. It emits no automatic confidence evidence.
- `AutomaticNgramCandidateProvider` delegates candidate decisions to the existing `_normalize_automatic` implementation and carries its DLD, margin, count, and rule-weight diagnostic evidence. The configured Candidate D factory pins DLD 2, minimum token length 5, and margin 3.
- URL/email protection and word-boundary behavior use the native normalizer helpers. Multiword curated matches remain whole spans.
- A curated identity match is nonselectable, consumes no edit budget, and blocks overlapping automatic candidates. The resolver avoids blocker-to-blocker suppression, so blockers do not invalidate one another.
- `DeterministicCandidateSelector` ranks from candidate policy data and applies the default single-operation budget to the complete input string. `UnifiedFilipinoNormalizer.normalize_with_trace` invokes it once per text; no sentence splitting occurs in this path.
- Automatic diagnostics use a per-call shallow clone and request-local event sink. Internal evidence is copied before caller callbacks receive their own copy. The shared normalizer callback reference is not changed. As with the existing callback contract, a user callback used concurrently must handle concurrent invocations.
- The `kind` conditional in `normalize_text` adapts the selected candidate into the existing public `NormalizationItem.strategy`; it is outside the shared resolver and selector.
- `backend/app/main.py` retains legacy normalization as its default and offers the unified path only when `FILLY_NORMALIZER_MODE=unified`. The unified factory validates frozen mapping and base-resource hashes.

## Verification

Ran from `Filly/backend` with bytecode and pytest cache disabled:

```text
python -m pytest -q -p no:cacheprovider tests/test_unified_normalizer.py tests/test_normalizer.py tests/test_normalizer_confidence.py tests/test_normalizer_remediation.py
41 passed
```

The focused tests cover capability-based resolution with an unrelated provider, selector ranking, no-op blocking, a multi-sentence single-operation budget, concurrent callback isolation, callback payload consistency, word API compatibility, factory resource/threshold pinning, and automatic evidence preservation.

This verdict is limited to the normalizer architecture and focused tests. It does not certify the frozen 9,099-row production replay, Stage 3 loading/inference, GEC parity, or end-to-end service readiness. The unified path is opt-in and is not the application default.
