# Thesis Wording Options: Curated Rules and N-Gram Normalization

This note separates wording supported by the inspected implementation from wording that would only become accurate after a future unified-rule implementation. The proposed wording below is conditional; this audit found no such proof-of-concept in the application path.

## Current architecture

### Short version

> FILLY combines automatically induced character N-gram rules, ranked using Damerau–Levenshtein distance, with a separate set of manually curated whole-form slang mappings. The normalizer applies exact curated matches first and uses the automatic N-gram path for unmatched eligible tokens.

This describes the checked-in application. `backend/app/services/normalizer.py` loads `rules.json` and `curated_mappings.json` into separate stores (`FilipinoNormalizer.__init__`, lines 120–215). `normalize_text()` matches curated forms first and skips overlapping automatic token processing; `_normalize_lowercase()` directly returns a curated replacement or calls `_normalize_automatic()` (lines 456–565). The artifact builder `backend/scripts/train_normalizer.py:53–146` selects source rows categorized `slang`; current metadata reports 97 accepted direct mappings (`backend/artifacts/normalizer/metadata.json`, `curated_source`).

### Methods version

> The automatic normalizer induces character N-gram replacement rules from paired examples, prunes generated candidates by rule weights, filters candidates using a vocabulary, and ranks surviving candidates by Damerau–Levenshtein distance. Separately, manually curated whole-form mappings are matched case-insensitively with boundary constraints and take precedence on matched spans. Curated mappings do not receive the automatic candidate-generation or ranking procedure.

This is supported by `_collect_candidates()` and `_normalize_automatic()` in `backend/app/services/normalizer.py:233–454` and by `_compile_curated_pattern()` / `normalize_text()` in the same file (`:217–231`, `:492–578`). The project README also describes the current “curated whole-form rules first, then automatic N-Gram + DLD fallback” flow (`README.md:3–11`).

### Candidate D wording

> In the frozen Candidate D tuning experiment, exact curated edits and eligible automatic edits were enumerated from the same input sentence. A source-priority selector ranked curated edits ahead of automatic edits and retained at most one total normalization operation per sentence. Automatic edits used a DLD-margin confidence gate; curated edits were treated as exact-match rules and did not receive that confidence score.

This wording applies only to the isolated synthetic tuning generator, not the application default. `reports/normalizer_tuning/one_shot_maximal_curated_sweep/generate_candidates.py:127–228` constructs operation records and implements the Candidate D selector. Its candidate manifest calls the selection order “exact curated mapping first, then automatic confidence order, then stable source position”; `test_candidate_budgets.py` checks the one-operation invariant. The app normalizer itself can emit multiple operations per sentence.

## Potential unified architecture wording

Use this only after an implementation actually registers both rule sources in one canonical candidate representation, sends them through common eligibility/conflict resolution and selection, preserves source provenance, enforces the intended budget, and passes a frozen behavior comparison.

> The normalization module uses a source-aware rule registry containing automatically induced character N-gram rules and manually curated whole-form rules. Both rule sources contribute candidates to a shared span-level selection pipeline. Automatic candidates retain their N-gram-derived evidence and DLD-based eligibility policy; curated candidates retain explicit curated provenance and a declared exact-match priority policy. Candidate selection applies common conflict resolution and the configured sentence-level operation budget, while retaining source-specific evidence and provenance.

This wording intentionally does not call curated mappings statistically learned rules. A shared candidate representation would unify how candidates are selected, but it would not change the origin or meaning of source-specific evidence. If curated rules continue to bypass the automatic confidence threshold, state that explicitly. Do not describe curated priority as calibrated confidence.

If only the Candidate D wrapper is retained or extended, use the Candidate D wording above instead. The current Candidate D implementation joins *emitted operations* in a selector, while the actual curated matching and automatic candidate generation remain separate branches; its `inject_mappings()` function writes new entries into the existing curated mapping store, and `total_confidence_key()` gives curated operations source priority (`generate_candidates.py:79–100`, `:195–228`). That behavior alone does not support the claim that all rules enter common N-gram candidate generation.

## Manuscript changes required for a future unified implementation

- Update the architecture diagram and algorithm description to show the canonical candidate record, source-specific evidence/policy, shared overlap handling, and sentence-level selector. Name the branch that currently performs each step.
- Describe automatic-rule induction and curated-rule authoring separately. Report each source’s inputs, schema, build procedure, checksums or frozen IDs, exclusions, and provenance. The current app’s slang artifact and Candidate D’s 120 abbreviation plus 87 spelling-variation tuning forms are different inventories and must not be conflated.
- Define what “confidence” means for each source. If the automatic signal remains a DLD margin and curated rules remain exact-match priority rules, identify those as different forms of evidence; do not call either a calibrated probability without calibration evidence.
- State the exact source-priority and tie-break policy, span-overlap behavior, no-match behavior, and the sentence-level operation budget. Identify whether the policy applies to production, Candidate D only, or another experimental mode.
- Report frozen equivalence results against the unchanged Candidate D baseline, including operation/span agreement and differences. Only then describe the implementation as behavior-preserving; distinguish synthetic and manual evaluation populations.
- Revise limitations to cover unconditional curated matches, their possible vocabulary/context collisions, and the difference between manually selected rules and corpus-induced rules.

## Claims to avoid

- Do not claim the current application has a unified source-agnostic candidate generator or a shared sentence-level one-operation budget. Neither is present in `FilipinoNormalizer.normalize_text()`.
- Do not describe curated entries as statistically generated N-grams or assign them fabricated frequencies, probabilities, corpus support, or learned confidence. The runtime curated mapping schema stores the target, source IDs, and category; it does not store learned support (`backend/scripts/train_normalizer.py:117–136`).
- Do not claim curated and automatic candidates use the same confidence calculation. Current curated decisions bypass `_normalize_automatic()` and are represented with `confidence: None` in Candidate D traces; the runtime `NormalizationItem` confidence field is separately hard-coded to `0.0`.
- Do not say Candidate D is the production default. It is a frozen synthetic tuning candidate generated by `reports/normalizer_tuning/one_shot_maximal_curated_sweep/generate_candidates.py`.
- Do not describe the 207 maximal Candidate D mappings as the current checked-in application inventory or as production-safe rules. The maximal inventory is explicitly a preliminary synthetic tuning upper bound; current checked-in curated artifact metadata reports 97 accepted slang mappings.
- Do not claim exact Candidate D parity, improvement, or successful integration until the proposed implementation has been run on frozen inputs and all differences classified. This wording audit does not establish those results.

## Sources inspected

- `backend/app/services/normalizer.py` — runtime curated and automatic paths, candidate ranking, diagnostics, and edit output.
- `backend/scripts/train_normalizer.py` and `backend/artifacts/normalizer/metadata.json` — current curated source selection, schema, and counts.
- `README.md` and `backend/n-gram_normalization/README.md` — existing high-level descriptions of the shipped architecture.
- `reports/normalizer_tuning/one_shot_maximal_curated_sweep/generate_candidates.py`, `candidate_normalizer_manifest.json`, and `test_candidate_budgets.py` — isolated Candidate D selection, frozen candidate status, and operation-budget contract.
- `reports/normalizer_tuning/one_shot_maximal_curated_sweep/maximal_mapping_manifest.json` and `maximal_mapping_inventory_report.md` — Candidate D mapping inventory counts and tuning-only scope.
