# Curated to N-gram integration decision matrix

**Architecture review verdict: `ARCHITECTURE_REVIEW_VALID`.** The independent reviewer recommends Design C as the smallest parity-first proof of concept. Design E remains a possible later packaging/index step if the proof of concept passes and a registry/index materially improves maintainability. Neither recommendation authorizes production migration or a claim of parity; frozen Candidate D equivalence remains unmeasured.

| Design | Behavior Parity | Clean Architecture | Provenance | Runtime | Implementation Risk | Thesis Clarity | Recommendation |
|---|---|---|---|---|---|---|---|
| A. Compile curated maps into existing N-gram table | WEAK | WEAK | WEAK | WEAK | REJECT | WEAK | REJECT |
| B. Multi-source canonical rule registry | STRONG | STRONG | STRONG | ACCEPTABLE | ACCEPTABLE | STRONG | ACCEPTABLE; viable if typed records remain source-aware |
| C. Separate candidate providers with one selector | STRONG | ACCEPTABLE | STRONG | ACCEPTABLE | STRONG | STRONG | RECOMMENDED NOW for isolated parity POC, conditional on exact parity |
| D. Curated mappings as pseudo-counts/priors | WEAK | WEAK | WEAK | STRONG | REJECT | WEAK | REJECT for Candidate D parity |
| E. Compiled hybrid runtime rule index | STRONG | STRONG | STRONG | STRONG | ACCEPTABLE | STRONG | POSSIBLE LATER if C establishes the contracts and indexing improves maintainability |

## Rationale and conditions

**A — reject.** The existing N-gram distribution describes character-fragment replacements with relative training weights. It cannot represent arbitrary complete curated forms, spans, categories, or source IDs without extending the schema. Fragment expansion would introduce new compositions and statistical-looking weights, increasing the chance of changed outputs and obscuring rule origin.

**B — acceptable.** A typed registry can represent complete curated forms and learned character rules without conflating their evidence. It needs separate lookup/matching by rule type, but one candidate contract and selector. This can be defended if source-specific confidence and priority remain explicit fields and never become fabricated learned support.

**C — acceptable and lowest-risk fallback.** Keeping the current two source matchers while making both emit a canonical candidate type into one conflict resolver and one total-operation selector is the smallest safe experimental refactor. It must preserve curated regex masking, including a matched no-op curated form that suppresses an automatic overlap. It is a real integration only when all candidates pass through the same selector; applying curated edits before that selector would remain a disguised branch.

**D — reject for this goal.** A pseudo-count changes learned distributions and may change unrelated automatic outputs. It also cannot by itself preserve exact curated replacement, source-priority, confidence-gate bypass, and the one-operation budget. Explicitly modeled expert priors could be a separate research question, but should not be presented as observed corpus support or used to claim Candidate D parity.

**E — possible later packaging step.** A deterministic typed runtime index could package the unchanged automatic and curated sources into separate lookup structures behind the candidate contracts proven by C. This preserves the distinction between learned evidence and manual rules while allowing source-neutral lookup and selection. Keep resource hashes, stable IDs, categories, rule provenance, and policy metadata in the compiled artifact. The architecture reviewer supports B/E as valid designs if they retain source types, but recommends starting with C because registry/index work is unnecessary until parity and maintainability are demonstrated.

The recommendation for C is conditional on the common candidate contract and selector meeting the independent review constraints and achieving exact output and selected-operation parity against frozen Candidate D. The initial target is 100% exact normalized-output agreement and 100% operation agreement for rows with an operation. Any unexplained difference blocks adoption. Candidate D's one-operation cap applies per full input text/row; do not call it a sentence-level guarantee because the selector performs no sentence segmentation. A multi-sentence input must still select at most one operation across that whole input. Production migration should wait for deterministic parity on the 8,199 synthetic rows, the 900 manual-extension rows, and their pooled set, plus targeted span, overlap, confidence, no-op-mask, and budget regression cases.

## Recommendation against the five design questions

- Do not insert curated mappings into the current ordinary N-gram probability table as-is.
- Keep curated and learned sources truthfully distinct, while letting them emit common candidate records and reach one selector.
- Preserve curated-first priority as declared selection policy because Candidate D uses it; do not describe it as statistical confidence.
- Keep the automatic DLD and margin policy for learned candidates. Curated candidates should retain the current exact-match eligibility policy rather than being assigned fabricated DLD confidence or corpus counts.
- The current `if curated, else automatic` normalization control flow can be removed without changing Candidate D only if its matching boundaries, no-op masking, priorities, tie-breaks, global operation budget, and provenance are all reproduced and measured. This remains unverified until the parity harness is run.
- The smallest safe code experiment is C, as recommended by the independent architecture review. Consider B or E only after the shared candidate contract passes parity and an index or registry has a concrete maintainability benefit.

## Source basis

This matrix is based on `CURRENT_NORMALIZATION_ARCHITECTURE.md`, `NGRAM_RULE_SCHEMA_AUDIT.md`, `CURATED_INTEGRATION_DESIGN_OPTIONS.md`, and the independent `ARCHITECTURE_REVIEW.md` in this directory. It does not substitute for the required independent equivalence review, adversarial review, or frozen-input benchmark.
