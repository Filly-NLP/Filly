# Final adversarial review

## Verdict

`CURATED_NGRAM_INTEGRATION_DESIGN_VALID` — **GO for the isolated Design C proof-of-concept and parity experiment. NO-GO for production migration on this evidence alone.**

The POC is a genuine shared candidate pipeline at the conflict-resolution and selection layers: both source providers produce the immutable `NormalizationCandidate` record, curated matches act as overlap blockers, and a common selector applies a declarative source-priority policy and one-operation budget. It preserves source-specific matching and eligibility where the existing algorithms require them. This is consistent with Design C; separate matchers do not make the integration fake. The exact frozen replay supports behavioral parity for the measured Candidate D dimensions.

This is a conditional validation of the isolated architecture, not an endorsement of the frozen maximal map as a production resource or of the POC as a service implementation.

## Adversarial findings

### Shared integration versus source-specific behavior

The design does not collapse unlike evidence into a single N-gram distribution. Curated full-form matches retain their exact-span matcher, category, mapping IDs, and explicit priority. Automatic token proposals continue through native N-gram/DLD generation, including the minimum-length and margin gates. Both then reach `resolve_overlaps()` and `select_candidate()` through a common candidate type and policy table. This is a real shared selection pipeline, while generation remains source-specific by design.

The frozen Candidate D ordering is represented as curated priority followed by the earliest curated span, or the existing automatic evidence key. Curated mappings receive `confidence=None`; the automatic DLD, margin, candidate count, and best rule weight are ranking/gating evidence, not calibrated probabilities. No pseudo-count or fabricated statistical support is added. This avoids the main semantic failure mode in the rejected “inject curated rules into the existing N-gram distribution” option.

### Overlap and no-op semantics

The POC records every exact curated match, including a case-restored identity match. An identity match is ineligible as an edit, remains an `IDENTITY_BLOCKER`, and masks overlapping automatic proposals before the common selector. It therefore emits no operation and consumes no operation budget while preserving the current curated-first suppression behavior. Changed curated matches suppress overlaps the same way. Selected edits are applied against original offsets.

The full 9,099-row replay contained zero exact no-op curated matches. The targeted identity-blocker regression is consequently important but is unit-level evidence only; it does not show how often this case occurs in the frozen population. The POC author reported 14/14 focused tests passing, including that regression and multiword curated matching. No behavior from the absent full-population edge should be claimed as an observed replay frequency.

### Provenance and diagnostic limits

Curated records retain source/category identifiers. Automatic records retain the source class and native ranking diagnostics, but the automatic rule representation does not expose a stable per-rule ID in this candidate interface. The replay's selected-provenance agreement is useful, with one qualification: the frozen Candidate D serialized operation trace omits curated source IDs, so the harness reconstructs current curated provenance from the pinned mapping resource before comparison. That supports mapping-to-POC consistency, not equality to a historical baseline provenance field.

The shallow copy used for native automatic diagnostics avoids replacing the callback property on the normalizer object shared with another caller. It does not make callback side effects identical to the current path: because the POC generates automatic proposals before overlap resolution, it can call the supplied callback for a token that a curated-first pass would skip. No-best-candidate rejected-token diagnostics are also unmeasured. If callbacks mutate shared state, their own thread-safety remains the consumer's responsibility. No concurrent-call or callback-concurrency test has established production safety.

### Budget, scope, and performance

The effective Candidate D cap is **one operation per full input text/row**, with no sentence segmentation in the POC. The legacy candidate name includes `per_sentence`, and the frozen challenge rows may each be sentence-level, but the implementation and measured guarantee are for the complete argument passed to `normalize()`. A multi-sentence input still has one shared budget.

The replay verifies 8,199 synthetic rows, 900 manual rows, and the pooled 9,099 rows independently. It finds exact output, selected-operation, eligible-candidate, ranking, budget-suppression, and curated-overlap-suppression agreement on every applicable row. It also confirms a deterministic second replay and zero current-versus-frozen baseline mismatches. These results establish reproduction on the pinned population; they do not establish quality improvement or transfer to a broader corpus.

In the instrumented local run the POC took 71.09 seconds (128.0 rows/second), compared with 64.74 seconds (140.5 rows/second) for Candidate D. That roughly 9.8% elapsed-time increase is a measured cost to account for, not a capacity forecast. The recorded Python `tracemalloc` peak is not process RSS. The POC also relies on private normalizer helpers and attributes, so native implementation changes could silently break compatibility unless guarded by tests and hashes.

## Conditions before any production adoption

1. Preserve this POC behind an alternate constructor or feature flag; do not change production defaults or the frozen Candidate D mapping/threshold artifacts as part of this parity result.
2. Add explicit tests for diagnostic callback invocation counts and payloads on curated-overlap and no-best-candidate cases. Decide whether the additional callback events are intended API behavior.
3. Test concurrent normalization calls with the same normalizer and callback, then run service-level load and memory checks. The shallow-copy fix is helpful but is not concurrency evidence.
4. Define whether the production budget is per text argument or per sentence. If sentence-level selection is intended for arbitrary multi-sentence input, add segmentation and evaluate its semantics separately; that would no longer be the current full-text Candidate D behavior.
5. Stabilize the candidate/provenance API and reduce or wrap private normalizer dependencies before connecting the pipeline to application code.
6. Retain pinned-resource verification and rerun exact synthetic, manual, and pooled parity whenever source code, rules, curated mappings, tokenization, or tie-break policy changes. Any unexplained difference blocks a parity claim.
7. Evaluate normalization quality and intended generalization on a separately approved evaluation plan. This replay only compares the POC to Candidate D and intentionally provides no GEC or gold-label result.

## Final disposition

**Architecture:** valid for the isolated shared-selector Design C proof-of-concept.

**Frozen Candidate D parity:** valid for the measured 9,099-row population and the dimensions in `EQUIVALENCE_HARNESS_REVIEW.md`.

**Production:** no-go pending callback semantics, concurrency, API compatibility, and service performance evidence.

`CURATED_NGRAM_INTEGRATION_DESIGN_VALID`
