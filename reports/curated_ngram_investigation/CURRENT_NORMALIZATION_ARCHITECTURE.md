# Current normalization architecture trace

**Verdict: `CURRENT_ARCHITECTURE_TRACED`**

This trace follows the checked-in runtime implementation and the isolated Candidate D generator. Candidate D is an experiment layered around the normalizer; it is not the default production behavior of `FilipinoNormalizer.normalize_text`.

## Raw text call path

Production startup loads one `FilipinoNormalizer` through `get_normalizer()` in `backend/app/main.py`. It is attached to a `FillyPipeline`. Both the legacy `/analyze` route and versioned `/v1/analyze` route call `pipeline.analyze(text)`. The versioned `/v1/normalize` route calls `pipeline.normalize(text)` and returns only normalization output. The public CLI `backend/n-gram_normalization/normalize.py` constructs the same class directly and calls `normalize_text`.

The combined application path is:

```text
POST /analyze or /v1/analyze
  -> endpoints.analyze_text / endpoints.analyze_pipeline
  -> FillyPipeline.analyze(text)
  -> FillyPipeline.normalize(text)
  -> FilipinoNormalizer.normalize_text(text)
  -> curated whole-form regex pass
  -> automatic letter-token pass for tokens not covered by curated spans
  -> apply all returned edits in reverse source-offset order
  -> GEC receives the normalized string
```

The normalizer itself can also be called directly with `normalize_word`, `normalize`, or `normalize_text`. `normalize_word` and `_normalize_lowercase` have a separate whole-form dictionary lookup before automatic normalization. The sentence/text API, `normalize_text`, is the path used by FILLY's pipeline.

## Candidate generation and selection in the normalizer

Automatic rules are loaded from `rules.json` into `self.rules`. `_collect_candidates(word, rules, max_ngram, cutoff)` recursively applies character-substring replacements. Each path's weight is the product of rule weights; recursion retains candidates by the top observed weights up to the stored cutoff. The candidate string insertion order is consequential for equal DLD scores.

`_normalize_automatic(word)` performs the automatic eligibility and winner selection:

1. Reject tokens shorter than two characters, longer than 128, or already in the vocabulary.
2. Generate candidate strings from the character rule table.
3. Keep nonempty candidates whose whitespace-separated parts all occur in the vocabulary.
4. Rank by unrestricted Damerau-Levenshtein distance (DLD). Equal distances retain candidate insertion order. Rule weight prunes candidate generation; it is diagnostic evidence and does not directly outrank a lower-DLD candidate.
5. Keep the original when no viable candidate exists, the best candidate is unchanged, it exceeds `max_edit_distance`, violates the optional short-token DLD-2 gate, or fails the optional runner-up DLD-margin gate.
6. Otherwise return the best candidate and its DLD.

The normal production class defaults are maximum DLD 2, no explicit minimum token length for DLD 2, and no confidence-margin threshold. The strong configuration used by Candidate D is set in the tuning wrapper: `max_edit_distance=2`, `minimum_token_length_for_dld2=5`, and `confidence_min_dld_margin=3`.

The runner-up margin is `runner_up_dld - best_dld`. If a runner-up exists and the margin is less than the configured threshold, the token is kept unchanged. This is a distance-separation gate, not a calibrated probability. No runner-up means no margin rejection.

## Curated and automatic paths in `normalize_text`

`normalize_text` first matches curated whole forms with a compiled case-insensitive regular expression. Alternatives are ordered longest-first, then lexically, and bounded to avoid matching inside words and certain hyphen/apostrophe compounds. The pattern supports multiword forms separated by spaces or tabs. URLs and email spans are excluded. Each matched mapping yields at most one direct replacement operation, with casing restored from the input.

The regex match spans are collected before edits are added. During the following automatic pass, any letter-token span overlapping a curated match is skipped, even when the case-adjusted curated replacement is an exact no-op and no `NormalizationItem` is emitted for it. The automatic pass recognizes letter/combining-mark runs, excludes tokens adjacent to digits or underscore, excludes URL/email spans, then calls `_normalize_automatic` separately for each token. Thus curated and automatic changes can both be emitted in one sentence when they occupy separate spans; curated wins an overlap because automatic token generation is skipped there. This no-op masking is a specific parity edge for an integrated candidate pipeline: the curated match can suppress an otherwise eligible automatic candidate without itself entering Candidate D's operation list.

This is literal special-case control flow in two places: `_normalize_lowercase` returns a dictionary replacement before calling `_normalize_automatic`; and `normalize_text` separately scans curated forms then suppresses overlapping automatic spans. Curated mappings are not fed into `_collect_candidates`, and curated operations do not pass automatic DLD/vocabulary/confidence checks. Curated matching itself is a privileged whole-form rule source, not merely an entry in the N-gram table.

For text-level output, the overlapping curated/automatic policy is therefore determined before any global ranking: the curated scan's regex selection chooses among matching curated forms; automatic spans that overlap those matches are discarded. Other edits are all applied. There is no overlap optimizer or sentence operation budget in the production normalizer. Applying edits in reverse offset order preserves source offsets while constructing the final text.

## Candidate D operation path

`reports/normalizer_tuning/one_shot_maximal_curated_sweep/generate_candidates.py` wraps the existing normalizer. It creates a Strong-configured normalizer and injects the frozen maximal mapping set into `normalizer.curated_mappings`, recompiling the curated regex. It calls `normalize_text` to enumerate the resulting operations, then `_automatic_confidence` calls `_normalize_automatic` with diagnostics to capture automatic candidate DLD/margin/count/weight evidence.

The temporary operation representation is a dictionary containing `kind` (`curated` or `automatic`), source surface, replacement, start/end offsets, and confidence evidence. Curated source IDs are present on the underlying `NormalizationItem`, but `enumerate_operations` does not carry that source ID into its operation dictionary. It labels origin by strategy only.

Candidate D's `select_runtime_operations(..., "total")` sorts all emitted operations using `total_confidence_key` and keeps at most one. Every curated operation ranks before every automatic operation. Among curated operations, deterministic ties resolve by start offset, end offset, then case-folded source and replacement. Among automatic operations, `confidence_key` orders by lower best DLD, larger runner-up margin (missing margin is treated as unbounded), fewer candidates, higher top rule weight, earlier start/end, and case-folded source/replacement. `apply_operations` rejects overlapping selected spans, verifies each source substring against the original text, and applies selected edits in reverse order.

This is a global one-operation budget for each input row/string in the Candidate D experiment. It applies across curated and automatic operation kinds, so Candidate D cannot emit one curated plus one automatic operation in the same input string. The Candidate D selector runs after the normalizer has already generated its separate curated and automatic operations. It unifies final operation selection at the tuning-wrapper layer, but it does not unify rule matching or candidate generation inside the normalizer. Candidate D's budget is not enforced by the default production `normalize_text` API.

## Provenance, diagnostics, and trace limits

`NormalizationItem` provides `word`, `suggestion`, offsets, type, confidence, category, strategy, and optional `source_id`. Curated output sets `strategy="curated_rule"` and copies the mapping's `source_id`; automatic output sets `strategy="ngram_dld"` and has no source ID. Both currently report `confidence=0.0` and `category="spelling_variation"` in `normalize_text`, so that output field does not communicate the actual automatic DLD margin or curated selection priority.

Automatic diagnostics are opt-in through `diagnostic_callback`; they include viable ranked candidates, DLD, rule weight, margin, eligibility, and a decision reason. The ordinary normalizer does not expose curated rejected alternatives or a combined candidate trace. Candidate D's experiment records only selected operation details in its final frozen trace; its temporary operation list is used for eligibility and selection.

## Source references

- `backend/app/main.py`: startup `get_normalizer()` and pipeline construction.
- `backend/app/api/endpoints.py`: `analyze_text`, `analyze_pipeline`, `normalize_text` route handlers.
- `backend/app/services/filly_pipeline.py`: `FillyPipeline.normalize` and `FillyPipeline.analyze`.
- `backend/app/services/normalizer.py`: `FilipinoNormalizer.__init__`, `_compile_curated_pattern`, `_collect_candidates`, `_normalize_automatic`, `_normalize_lowercase`, `explain_word`, `normalize_word`, `normalize_text`, `normalize`, `get_normalizer`.
- `backend/scripts/train_normalizer.py`: `induce_rules`, `build_curated_mappings`, and artifact assembly.
- `reports/normalizer_tuning/confidence_sweep/generate_confidence.py`: Candidate Strong base configuration and normalizer construction.
- `reports/normalizer_tuning/one_shot_maximal_curated_sweep/generate_candidates.py`: `inject_mappings`, `enumerate_operations`, confidence keys, `apply_operations`, and `select_runtime_operations` (Candidate D).
- `reports/normalizer_tuning/one_shot_maximal_curated_sweep/test_candidate_budgets.py`: unit-level assertions for Candidate D's single total operation and curated priority.
