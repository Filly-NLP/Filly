# Independent architecture review

## Verdict

`ARCHITECTURE_REVIEW_VALID`

The three audits correctly distinguish the application normalizer from the offline Candidate D wrapper, identify the literal curated-first control flow, and describe the automatic rule representation without assigning curated rules fictitious statistical evidence. The design options correctly reject direct insertion of whole-form mappings into the current character-fragment distribution, while recognizing that separately sourced matchers can still form a unified candidate pipeline if every eligible operation reaches one common representation, conflict policy, and selector.

This verdict validates the architectural investigation and the designs as options. It is **not** approval for production migration or a claim of Candidate D parity. An isolated proof-of-concept is a **GO** only with the constraints below. The final parity reviewer must still approve the harness and results.

## Independent source checks

I checked `backend/app/services/normalizer.py`, `reports/normalizer_tuning/one_shot_maximal_curated_sweep/generate_candidates.py`, and the three audit reports. The critical conclusions hold:

- `_normalize_lowercase()` checks a whole-form curated mapping and returns it before `_normalize_automatic()`; `normalize_text()` separately matches curated spans before its automatic token scan and skips automatic tokens overlapping those spans.
- `normalize_text()` emits all changed edits and has no one-operation budget. Candidate D's offline `select_runtime_operations(..., "total")` creates operations from those emitted edits and keeps one per **text argument/input row**. It performs no sentence segmentation. Describe this as a one-operation-per-input-text budget unless all evaluation rows are proven to contain exactly one sentence; do not state it as a general sentence-level guarantee.
- Candidate D receives only the automatic winner for each eligible token from `_normalize_automatic()`. Its outer selector ranks those per-token operations; it does not reconsider every internal N-gram alternative as a distinct cross-token operation. A unified prototype must preserve this two-level ranking to match D.
- Curated spans are added to `curated_spans` before checking whether the replacement changes the source. Thus a case-adjusted curated no-op still suppresses an overlapping automatic candidate, while no operation is emitted and no budget is consumed. The architecture report now records this. Preserve it explicitly; otherwise a proposed shared selector may apply an automatic fallback that Candidate D currently suppresses.
- For changed curated operations, Candidate D's global key puts every curated edit ahead of every automatic edit; among curated edits the earliest span wins. For automatic edits the existing DLD/margin/count/weight/span key applies. Same-span automatic candidates never reach this key when an accepted curated match masks them first. The key is not a probabilistic confidence model.
- The current Candidate D operation adapter drops curated `source_id` when converting `NormalizationItem` to its temporary dictionary. A prototype should restore provenance in its candidate/diagnostic record, using the source registry, while preserving the selected action. This is a trace enhancement, not a baseline serialized-trace parity requirement.

## Design challenge

Design A is not a faithful integration in the existing `rules: source-fragment -> replacement weights` representation. A multiword full-form rule cannot be represented as an ordinary character n-gram without changing composition, pruning, eligibility, or statistical meaning. If A is implemented by injecting fragments plus a hidden curated bypass/priority, that is `FAKE INTEGRATION`; the options report correctly identifies this failure mode.

Designs B and E can be genuine integrations if the registry/index holds typed records and their provenance, while keeping distinct match indexes and eligibility policies. Design C can also be genuine: separate curated and automatic providers may emit a shared candidate type, then use the same conflict resolver and global selector. Separate providers are allowed by the requested architecture. It becomes `FAKE INTEGRATION` if the curated provider edits text before common selection, if curated edits bypass the shared budget, or if its output is unwrapped as an unconditional replacement after selection.

Design D's priors/pseudo-counts are unsuitable for parity-first work unless manual evidence remains a separate, explicit prior. Treating curated mappings as corpus support would misstate the source and can change automatic candidates beyond the mapped forms. The options report is right to reject fabricated probability/support.

## Required corrections and constraints for the isolated POC

1. Correct all claims of “one operation per sentence” to “one operation per full input text/row” in architecture, design, harness metadata, and benchmark labels. Report the dataset's sentence granularity separately. Include a multi-sentence test proving the selector chooses at most one operation across the complete text.
2. Preserve Candidate D's exact operation-generation boundary: candidate generation/filtering/ranking inside each automatic token still produces its current winner or abstention; that accepted edit then becomes one automatic candidate for the shared outer selector. Do not promote all N-gram alternatives to the outer sentence/text selector.
3. Define curated no-op matches as span blockers or equivalent conflict metadata. They must suppress overlapping automatic candidates without appearing as selectable edits and without consuming the operation budget. Include a targeted case where the automatic path could change a token but a matched curated record normalizes to an identical surface after case restoration.
4. Preserve the curated regex's matching behavior: case-insensitive full-form matching; longest-first alternatives and leftmost non-overlapping `finditer` behavior; its word/apostrophe/hyphen boundaries; whitespace collapsing in keys and spaces/tabs between multiword components; URL/email exclusion; case restoration; punctuation preservation; and original-text offsets. Compile-time ambiguity and collision behavior must not create a new fallback path.
5. Resolve candidate conflicts before the shared selector in a way that reproduces current masking: a changed curated match suppresses overlapping automatic candidates, and a matched curated no-op suppresses them too. For remaining operations use the exact D key and deterministic tiebreaks; preserve the one-operation-per-input-text cap across every source.
6. Keep source policy separate from empirical confidence. Curated candidates may carry an explicit source priority, category, stable ID, and evidence metadata; they must not receive fabricated N-gram weight, support, or probability. Preserve automatic margin threshold 3 and the configured short-token gate without reinterpretation. Do not use `NormalizationItem.confidence=0.0` as Candidate D's automatic confidence signal.
7. Preserve raw-span validation and reverse-offset application. A selected candidate must match the original text at its stored span; no edit should be applied against already modified text.
8. Carry mapping IDs/category and automatic rule evidence in experimental diagnostics. Baseline D's frozen operation rows omit curated `source_id`; report that added provenance separately so it does not masquerade as a normalization difference.
9. Keep production defaults, mapping files, thresholds, D outputs, GEC assets, and sealed TEST_v2 unchanged. The POC stays behind an alternate constructor/entry point or equivalent isolated feature flag.
10. Exact replay is the acceptance gate: compare 8,199 synthetic rows, 900 manual rows, and pooled 9,099 rows separately. Require exact output and operation parity for an architectural parity claim. Classify every mismatch and stop before production adoption on any unexplained or intentional behavior difference. No tuning to the challenge is allowed.

## Recommended POC boundary

For the first experiment, Design C is the smallest useful boundary: keep current whole-form and automatic matchers as candidate providers, adapt their per-token/per-phrase decisions into one immutable candidate/operation contract, apply shared conflict suppression and the common total-one selector, and return the normalized text plus a diagnostic trace. This recommendation is only for the isolated parity experiment. If the experiment demonstrates parity and maintainability, Design B or E can package the same contracts into a typed registry/index later. Do not claim that a new registry alone removes special-case control flow; the critical proof is common selection and budgeting with the existing source-specific semantics visible in policy.

## Review artifacts checked

- `CURRENT_NORMALIZATION_ARCHITECTURE.md`
- `CURATED_MAPPING_PATH_AUDIT.md`
- `NGRAM_RULE_SCHEMA_AUDIT.md`
- `CURATED_INTEGRATION_DESIGN_OPTIONS.md`
- `backend/app/services/normalizer.py`
- `reports/normalizer_tuning/one_shot_maximal_curated_sweep/generate_candidates.py`
- `reports/evaluation/combined_manual_extension/normalization_work/prepare_candidate_d_inputs.py`

`ARCHITECTURE_REVIEW_VALID`
