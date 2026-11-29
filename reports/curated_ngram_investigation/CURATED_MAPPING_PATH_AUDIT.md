# Curated Mapping Path Audit

## Scope and verdict

This audit distinguishes the checked-in application normalizer from the frozen Candidate D tuning experiment. They share `backend/app/services/normalizer.py`, but Candidate D adds an experimental wrapper and a separate maximal mapping set; its one-operation behavior is not the default behavior of `FilipinoNormalizer.normalize_text()`.

**Verdict:** In the checked-in normalizer, curated mappings form a separate, privileged whole-form normalization path. Candidate D turns the resulting edits into an explicit curated operation source and sends them to a shared sentence-level one-operation selector with automatic edits. Curated mappings do not enter character N-gram candidate generation, share its confidence calculation, or become ordinary learned rules. Thus Candidate D is partially unified at operation selection, while the underlying match/generate paths remain separate.

## Checked-in application mapping source and schema

`backend/scripts/train_normalizer.py:53-146` implements `build_curated_mappings()`. The extracted source is `backend/normalization/data/curated_colloquial_source.csv`, with columns `ID`, `Informal`, `Normalized`, and `Category`. The builder selects rows whose `Category` casefolds exactly to `slang`; abbreviation and spelling rows in that CSV are not compiled into the runtime curated artifact. A curated key is whitespace-collapsed and casefolded while punctuation is retained.

The generated `backend/artifacts/normalizer/curated_mappings.json` has schema version 1 and mapping type `curated_whole_form_normalization_rules`. Its `mappings` object is keyed by normalized source surface and stores `normalized`, the first `source_id`, all same-target `source_ids`, and `category: "slang"`. Its `ambiguous` object records source keys with multiple distinct targets and the associated target/source IDs; these keys are omitted from direct mappings. Repeated same-target records are deduplicated. The selected first ID and full ID list preserve record provenance, but the runtime value contains no corpus frequency, learned support, probability, or confidence.

The currently checked-in artifact metadata reports 1,000 source rows (576 populated, 424 ID-only), 100 slang rows, 98 unique slang inputs, 97 accepted direct mappings, one same-target duplicate, and one conflicting input excluded as ambiguous. The loaded mapping artifact also has one ambiguous key. These are the actual current counts from `backend/artifacts/normalizer/metadata.json`; the historical 120 abbreviation plus 87 spelling-variation figures describe the separate frozen Candidate D mapping set, not this application artifact.

At construction, `FilipinoNormalizer.__init__()` in `backend/app/services/normalizer.py:120-215` loads and validates the curated JSON alongside `rules.json` and `vocabulary.txt`; `metadata.json` supplies SHA-256 checks for all three data artifacts. It stores `self.curated_mappings` and `self.curated_ambiguities` separately from `self.rules`, then compiles a dedicated regex with `_compile_curated_pattern()` (`:217-231`). Curated rules are not merged into the learned `rules` object.

## Exact application control flow

There are two concrete forms of the curated-versus-automatic branch:

1. **Word API:** `_normalize_lowercase()` (`backend/app/services/normalizer.py:456-460`) looks up the complete normalized form in `self.curated_mappings`. If enabled and present, it returns the stored replacement immediately; otherwise it calls `_normalize_automatic()`. `normalize_word()` applies source casing around that result. `explain_word()` (`:463-489`) reports `curated_rule` or `ngram_dld` and includes the mapping ID for a direct match.
2. **Text API:** `normalize_text()` (`:492-578`) runs a dedicated curated regex pass first. Accepted exact forms are replaced directly, and their source spans are recorded. A later character-token scan explicitly skips every token overlapping a curated span (`:542-543`); all other eligible tokens call `_normalize_automatic()` directly (`:563-565`). This is the literal `curated match -> direct replacement; otherwise automatic normalizer` architecture in sentence processing. `normalize_text()` applies every collected edit in reverse source-offset order; it has no sentence-wide operation cap.

The curated regex is case-insensitive, matches complete forms with explicit word/apostrophe/hyphen boundaries, permits one or more spaces or tabs between words, and orders alternatives longest-first (`:217-231`). It returns non-overlapping regex matches. Matching is independent of vocabulary membership, DLD, automatic confidence, and the short-token gate. A mapping therefore wins even if the source is a valid vocabulary item or is contextually appropriate. The replacement is case-adjusted from the source (`_apply_case`, `:96-105`). Curated phrases can normalize one source span to a multiword destination while preserving surrounding punctuation and the original source offsets.

By comparison, `_normalize_automatic()` (`:320-454`) skips short/long tokens and vocabulary hits, obtains candidates from `_collect_candidates()`, filters them against the vocabulary, ranks them by Damerau-Levenshtein distance with insertion order as the tie-break, and applies configured distance, short-token, and optional DLD-margin gates. Curated sources never pass through those stages. In the current app path, `NormalizationItem.confidence` is hard-coded to `0.0` for both kinds of edit; strategy is `curated_rule` or `ngram_dld`, with `source_id` only on curated edits. The normalizer also hard-codes the edit category to `spelling_variation`, including for curated slang; it does not expose a distinct abbreviation/spelling/slang category on these output objects.

Ambiguous forms remain in the diagnostics table, but the table does not block normalization. Since the conflicting key is absent from `mappings`, `explain_word()` reports the status as ambiguous while selecting the automatic path; `normalize_text()` likewise lets the token pass reach automatic N-gram normalization.

## Candidate D maximal curated path

The relevant experimental code is `reports/normalizer_tuning/one_shot_maximal_curated_sweep/generate_candidates.py`, which imports the app normalizer and the prior curated-sweep generator. It does not change the app normalizer defaults.

`maximal_mapping_set.json` contains accepted category lists with noisy and canonical forms. The manifest freezes 207 added forms: 120 abbreviation and 87 spelling-variation mappings. The source inventory has 241 surfaces, with 34 ambiguous/conflicting surfaces excluded; it marks 46 included surfaces as risky, 40 with case-insensitive collisions, and 204 of the included forms as previously rejected. This is labelled `MAXIMAL_CURATED_TUNING_UPPER_BOUND` and `PRELIMINARY_SYNTHETIC_TUNING`; the inventory explicitly excludes slang and is not a production-safe mapping recommendation. The existing application artifact supplies 97 direct slang mappings. A case-insensitive comparison of the frozen maximal keys with those 97 source keys found zero shared keys, so the combined Candidate D mapping table has 304 direct forms.

`inject_mappings()` (`generate_candidates.py:79-100`) copies the normalizer's current mapping dictionary, then adds each maximal entry into that same `curated_mappings` store. It rejects a different-target collision, skips an already present same-target key, and generates a deterministic `source_id` from source label, category, key, and target. The injected record contains `normalized`, `source_id`, `source_ids`, and a category such as `abbreviation_curated` or `spelling_variation_curated`. It rebuilds `_curated_pattern`. The output record does not receive the inventory's support/evidence fields, so runtime provenance identifies curated source/category and an ID, but it does not expose the annotation support as a confidence or pseudo-count.

Candidate D constructs the normalizer with `confidence_min_dld_margin = 3` (`STRONG_MARGIN`, `:44`, `:103`). Its `enumerate_operations()` (`:149-170`) calls the unbudgeted `normalize_text()` and labels its changes as `curated` or `automatic`. Automatic operations get diagnostic evidence (`best_dld`, margin, candidate count, best rule weight); curated operations get `confidence: None`. The same normalizer's text path ensures a curated span suppresses any overlapping automatic token before enumeration.

`select_runtime_operations(..., "total")` (`:215-228`) sorts all enumerated operations by `total_confidence_key()` and keeps one. That key gives every curated edit priority over every automatic edit; among curated edits it selects earliest start, then deterministic end/source/replacement order. Automatic edits are ordered by lower best DLD, larger margin, fewer candidates, higher best rule weight, then stable span/surface/replacement order. Thus when a curated and automatic edit occur on different spans, a curated edit wins globally even if the automatic correction is stronger under the automatic confidence key. If they would target overlapping spans, the curated text pass has already suppressed the automatic edit. If multiple curated edits exist, the earliest is selected. If there are no curated edits, the strongest automatic eligible edit is selected. `apply_operations()` checks that selected spans do not overlap and applies the sole operation at original offsets.

The frozen manifest documents D's selection as “exact curated mapping first, then automatic confidence order, then stable source position.” The Candidate D candidate artifact contains 8,199 rows; its contract test asserts no more than one total normalization operation per row (`test_candidate_budgets.py`). This establishes the one-operation-per-sentence constraint for Candidate D's frozen experimental generator. The application `normalize_text()` itself remains unbudgeted and may return multiple operations; the total-operation limit exists in this isolated candidate-generation wrapper.

The Candidate D route therefore has source-aware operation selection but no canonical shared candidate record or shared N-gram generator. Curated edits arise from the direct regex branch, automatic edits from `_normalize_automatic()`, and only after both are emitted does the wrapper put them into a common list. The source priority is encoded explicitly in `total_confidence_key()`, not inferred from calibrated probabilities. Candidate D preserves provenance (`kind`, span, source, replacement, curated category-derived ID), but its normalizer-facing confidence is `None` for curated edits and its selected operation trace records diagnostic evidence only for automatic edits.

## Collision, casing, and sentence cases

- **Curated/automatic on the same source span:** the regex pass creates a curated edit and records its span; the automatic token loop skips overlapping tokens. No automatic candidate reaches the selector for that span.
- **Curated/automatic on different spans in Candidate D:** both may be enumerated, but the total selector always chooses a curated edit first.
- **Multiple curated forms:** whole-form regex matches are case-insensitive and non-overlapping; longest alternative is preferred at a shared start. If several curated edits survive at distinct spans, Candidate D selects the earliest one.
- **Multiple automatic edits:** all eligible edits are enumerated; Candidate D picks one by the defined confidence key. The base app applies each independently and has no sentence-level ranking.
- **Abbreviation/spelling collision:** the maximal mapping inventory groups source surfaces by case-insensitive key and excludes target-conflicting sources. `parse_accepted_mappings()` rejects duplicate/cross-category keys before injection. Both accepted categories otherwise use the same curated match path and Candidate D priority.
- **Short-token gate:** it gates automatic N-gram edits only. Curated edits bypass it in the app and Candidate D.
- **Punctuation, casing, and repeated forms:** regex boundaries retain surrounding punctuation and allow case-insensitive matches; `_apply_case()` uppercases all-caps sources or initial capitalization. Each repeated source occurrence may yield its own curated span/operation. Curated matching can cover multiword source forms, unlike the automatic token pass.

## Direct answers

**Does the current curated path behave as a separate normalization engine, a privileged candidate source, or merely a rule source?** It is a separate whole-form engine/control path inside the checked-in normalizer. In Candidate D it acts as a privileged operation source that joins the automatic operation list at a shared one-operation selector. It is not merely a rule source consumed by N-gram candidate generation.

**Does it bypass ordinary candidate scoring, confidence, N-gram statistics, or the operation budget?** It bypasses automatic candidate generation/scoring, automatic confidence, DLD, vocabulary filtering, and the short-token gate. The base application normalizer has no sentence-level budget, so its curated path does not itself consume a global budget there. Candidate D's wrapper includes curated edits in the total budget and permits only one selected edit per sentence.

**Are the historical 120/87 figures current app mappings?** No. They are 207 frozen synthetic-tuning mappings (120 abbreviation, 87 spelling variation). The checked-in app artifact currently has 97 accepted slang mappings. Candidate D combines that base set with the 207 maximal forms (zero source-key overlap in the inspected artifacts).

**What happens when several curated candidates are in one sentence?** The normalizer can emit each non-overlapping match. Candidate D keeps only one, selecting the earliest curated operation after giving curated operations priority over all automatic operations.

## Source files inspected

- `backend/app/services/normalizer.py` — artifact loading, direct lookup, matching, diagnostics, automatic token scan, and edit application.
- `backend/scripts/train_normalizer.py` and `backend/artifacts/normalizer/metadata.json` — checked-in curated source schema, compilation, counts, and hashes.
- `backend/artifacts/normalizer/curated_mappings.json` — current curated mappings and ambiguity table.
- `reports/normalizer_tuning/curated_mapping_sweep/generate_curated_sweep.py` — category parsing and reviewed curated-mapping injection conventions.
- `reports/normalizer_tuning/one_shot_maximal_curated_sweep/build_maximal_mapping_inventory.py` and the frozen mapping manifest/report — actual Candidate D mapping inventory and source classification.
- `reports/normalizer_tuning/one_shot_maximal_curated_sweep/generate_candidates.py`, its candidate manifest, and budget tests — Candidate D runtime injection and selection semantics.
- `backend/tests/test_normalizer.py`, `backend/tests/test_normalizer_confidence.py`, and `backend/tests/test_normalizer_remediation.py` — existing tests documenting direct-match precedence, phrase boundaries, confidence bypass, ambiguity fallback, and category behavior. Tests were inspected but not run for this trace audit.

`CURATED_PATH_TRACED`
