# NORMALIZER_PIPELINE_MAP

## Runtime path

The live application path is `backend/app/main.py` → `get_normalizer()` in `backend/app/services/normalizer.py` → `FillyPipeline.analyze()` in `backend/app/services/filly_pipeline.py` → `GECService.correct_iteratively()`. `/api/v1/normalize` exposes the normalizer alone; `/api/v1/analyze` runs normalization and then passes the returned text to GEC. `FillyPipeline.analyze()` sends exactly `normalization.normalized_text` to GEC. The number of GEC passes comes from `GECTOR_ITERATIONS` in `backend/app/core/config.py` (currently defaulted to one in the inspected worktree).

`Settings.NORMALIZER_RULES_PATH` and `NORMALIZER_VOCAB_PATH` select the runtime rules and vocabulary. The curated mapping file is resolved beside the rules file. At load, the service checks artifact schema versions and SHA-256 values from `metadata.json`; the default resources are under `backend/artifacts/normalizer/`.

## Raw text and token eligibility

There is no separate text preprocessor before normalization. `normalize_text()` scans the original input and records edits at original Unicode code-point offsets. URLs and email addresses are protected as spans. A token begins on a Unicode alphabetic character and continues over letters and combining marks. Tokens touching a digit or underscore are skipped. Punctuation, whitespace outside curated phrases, and other non-token characters remain in place. Automatic token processing uses the original text; edits are applied afterward in reverse offset order.

Automatic normalization skips tokens shorter than two or longer than 128 characters and skips any lowercase token already present in the vocabulary. It does not otherwise detect proper nouns, English words, names, or valid alternate spellings. Initial capitalization is restored on output, and an all-uppercase source produces an all-uppercase suggestion; capitalization does not prevent a correction.

## Curated whole-form path

Before the automatic token scan, the service searches case-insensitively for complete curated forms with word, apostrophe, and hyphen boundaries. Alternatives are ordered longest-first. Multiword forms allow one or more spaces or tabs between words. Each accepted form maps directly to one output without a context check. This path has priority: matched spans are skipped by the later automatic token pass. The curated builder deduplicates repeated same-target rules and excludes conflicting targets from direct mappings.

The checked-in curated source is the extracted colloquial spreadsheet. The builder selects rows labelled `slang`: metadata reports 100 rows, 98 unique inputs, 97 accepted direct mappings, one duplicate mapping, and one conflicting input excluded. There is no dedicated abbreviation implementation; abbreviations are handled only if they match a curated whole form or the automatic character n-gram path.

The normalizer does not currently use the mapping's `category` when describing edits. `normalize_text()` labels every change `spelling_variation`, including curated slang changes, and sets every normalizer change confidence to `0.0`. The curated ambiguous-input table is available to `explain_word()`, but the runtime normalization decision does not abstain on that table: an ambiguous curated key has no direct rule and can still go through automatic token normalization.

## Automatic candidate generation and selection

The builder in `backend/scripts/train_normalizer.py` induces character n-gram replacement distributions from 303 paired training examples. The rules artifact has `max_ngram = 2` and `candidate_cutoff = 100`. The vocabulary combines 18,029 words from the licensed Tagalog stemmer list with the target tokens learned from the pairs, for 18,077 entries. Metadata identifies the upstream archive and checksums. There is no separate corpus n-gram language model or phonetic matcher.

For an eligible unknown token, `_collect_candidates()` recursively applies the learned n-gram replacements. Rule weights multiply along a path and are used to prune candidates below the 100th-ranked weight threshold; ties at that threshold can leave more than 100 candidates. Candidates are retained only if every whitespace-separated component is in the vocabulary. If none survive, the input is kept.

Surviving candidates are ranked only by unrestricted Damerau–Levenshtein distance to the lowercased input. The candidate with the smallest distance wins; equal-distance candidates keep their insertion order. The learned candidate weights are not used to break ranking ties or compared against a KEEP score. A winner is applied only when its distance is at most two (the runtime default); a winner equal to the input is a no-op. There is no contextual score, frequency ratio, confidence threshold, or minimum margin. The original can therefore win implicitly when it remains among the candidates, but KEEP is not an explicit competing hypothesis.

## Conflicts, cascades, and preservation

Accepted curated phrases are matched with non-overlapping regex `finditer()` results, with the longest alternative preferred at a shared start. Any token overlapping an accepted curated span is excluded from automatic normalization. Automatic tokens do not overlap one another. Every decision is made from the original text and applied once, so output replacements do not cascade into further normalizer decisions. A replacement can still contain spaces and change token boundaries for downstream GEC.

Curated mappings are unconditional once matched, even if their source is already a valid vocabulary word or contextually appropriate. Automatic corrections leave known vocabulary items untouched, but unknown valid forms receive no special protection beyond candidate availability, edit distance, and tie order. Proper nouns, English terms, and context-sensitive abbreviations have no dedicated safeguard. URLs, emails, and digit/underscore-attached forms are explicit protected cases. Punctuation and case are carried around the chosen token edits, subject to curated phrase whitespace collapsing to the mapping's stored spacing.

There is one selected automatic candidate per token and no subsequent candidate overwrite. Curated mappings take precedence over automatic candidates on their matched span. Ambiguous curated keys are excluded from that direct precedence path, but are not blocked from automatic candidate generation.

## Development evaluation resources

`backend/scripts/evaluate_normalizer.py` already provides a normalizer-only pair evaluator and deterministic validation/test partitioning. It excludes exact/source overlaps with the 303 training pairs, partitions the remaining archive rows by SHA-256 rank with seed 42, and records the source and partition hashes. Its validation split marks the separate reserved split as final-test-only. This supports standalone word-pair development measurements; it does not run the frozen GEC model or measure full-pipeline common-source F0.5. `backend/app/evaluation/cli.py` supports normalization off/on/both for an end-to-end evaluator when a suitable development dataset and the configured checkpoint are available.

The map was prepared read-only. At inspection time the repository worktree already had substantial unrelated staged, unstaged, and untracked changes. The normalizer service and training/evaluation scripts were not changed for this map. Existing modified pipeline/configuration and normalizer artifact status must be preserved and audited before tuning; no challenge rows or final TEST_v2 data were inspected here.

## Source locations

- Runtime loading and artifact validation: `backend/app/services/normalizer.py` (`_resolve_artifact_paths`, `FilipinoNormalizer.__init__`, `get_normalizer`).
- Token scanning, candidate generation, ranking, and text edits: `backend/app/services/normalizer.py` (`_protected_spans`, `_collect_candidates`, `_normalize_automatic`, `normalize_text`).
- Rule and curated-resource builders: `backend/scripts/train_normalizer.py` (`build_curated_mappings`, `collect_rules`, `induce_rules`, `build_artifact_bytes`).
- Runtime settings and pipeline ordering: `backend/app/core/config.py`, `backend/app/main.py`, `backend/app/services/filly_pipeline.py`, and `backend/app/api/endpoints.py`.
- Normalizer development split/evaluator: `backend/scripts/evaluate_normalizer.py`.
- End-to-end evaluation harness: `backend/app/evaluation/cli.py`.
