# Experimental Unified Normalizer API

This proof-of-concept lives only under `reports/curated_ngram_investigation/`. It does not alter the application normalizer or its defaults.

```python
from reports.curated_ngram_investigation.unified_normalizer import (
    UnifiedNormalizer,
    make_candidate_d_normalizer,
)

native = make_candidate_d_normalizer()  # current artifacts + frozen Candidate D config
engine = UnifiedNormalizer(native)
result = engine.normalize("naol, prang!")
row_trace = result.to_dict()
```

`make_candidate_d_normalizer(mapping_set_path=..., mapping_manifest_path=...)` loads the native resources, verifies the frozen maximal-map manifest/hash, and uses Candidate D's settings: maximum edit distance 2, minimum token length 5 for DLD-2, and minimum DLD margin 3. The map is the frozen preliminary synthetic tuning inventory. It is not a production mapping proposal.

`UnifiedNormalizer.generate_candidates(text)` produces a source-aware list. Curated regex matches include source offsets, replacement, `CURATED_*` provenance, rule/source IDs, category, and `confidence=None`. Automatic token proposals use native `_normalize_automatic()` and include `AUTO_NGRAM` provenance plus its diagnostic DLD, margin, candidate-count, and top rule-weight evidence. Automatic ineligible attempts with a generated best candidate remain in the trace as ineligible; no-candidate diagnostics do not become fake rules.

`resolve_overlaps(candidates)` marks automatic spans that overlap any curated exact match. Curated identity matches remain as `IDENTITY_BLOCKER` candidates so they mask automatic proposals even though they do not change the text. `select_candidate(resolution)` applies the explicit `SOURCE_SELECTION_POLICY` table and a one-operation budget per `.normalize(text)` call. Frozen Candidate D rows are sentence-level inputs, so this reproduces one operation per challenge sentence; the POC does not segment arbitrary multi-sentence strings itself. The table places curated candidates ahead of automatic candidates, then uses stable source position for curated rules and the Candidate D confidence key for automatic rules.

`normalize(text)` returns `NormalizationResult`. Direct fields are `text`, `selected`, `candidates`, `suppressed`, `operation_budget_outcome`, and `operation_count`. `to_dict()` serializes these as `normalized_text`, `selected_operation`, `candidates`, `suppressed_alternatives`, `operation_budget`, and `operation_budget_outcome`. Candidate statuses distinguish `SELECTED`, `OVERLAP_SUPPRESSED`, `IDENTITY_BLOCKER`, `INELIGIBLE`, and `OPERATION_BUDGET_SUPPRESSED`; `decision_reason` preserves native automatic gate evidence, while `suppression_reason` describes later conflict resolution.

The proposed candidate path does not call `FilipinoNormalizer.normalize_text()` or the old Candidate D `enumerate_operations()`. It tokenizes with the native letter, protected-span, digit, and underscore rules, invokes `_normalize_automatic()` directly, then sends both source types through the candidate resolver and selector. Native automatic diagnostics are collected on a shallow copy of the normalizer so the POC does not mutate a shared instance's diagnostic callback.

For a pinned baseline comparison, the architecture/equivalence harness may call the existing Candidate D `select_runtime_operations(text, normalizer, "total")`. That call is comparator-only; it is not used by the proposed path. This POC is an experimental comparator, not a production-safe shared service. Full 8,199 synthetic, 900 manual, and pooled 9,099 frozen-row results must come from the independent equivalence harness before any parity claim.
