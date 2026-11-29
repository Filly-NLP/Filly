# Normalizer API compatibility

## Existing contract and callers

`FilipinoNormalizer.normalize_word` and `explain_word` provide word-level behavior; they should remain legacy APIs. `normalize_text` returns `(text, list[NormalizationItem])`, and `normalize` returns the edits alone. Existing offsets are Python code-point offsets into the original input. `NormalizationItem` exposes word, suggestion, start, end, type, confidence, category, strategy and optional source ID. The legacy implementation can apply multiple edits to one input.

`FillyPipeline.normalize` calls `normalize_text`; both analyze endpoints call `FillyPipeline.analyze`, which passes its normalized text to GEC. `/api/v1/normalize` calls the normalization stage only; `/api/v1/gec` is a direct GEC diagnostic. Document analysis also uses the pipeline. The evaluation CLI obtains `get_normalizer` separately and offers explicit normalization on/off/both modes. Startup creates one normalizer and one GEC service for the application lifetime.

## Migration constraint

Candidate D applies at most one edit to the entire input, so changing `FilipinoNormalizer.normalize_text` globally would silently change existing text callers and tests. The unified path needs an adapter implementing the existing `(text, changes)` contract while the legacy APIs and startup default remain available pending all gates. The adapter must preserve original offsets and the existing response schema; the richer candidate trace is internal. Curated mappings have provenance, not learned confidence. The legacy public confidence value is a placeholder, not a calibrated score.

This is an API inventory, not a claim that the new adapter, concurrency, endpoint behavior, or the full migration have passed production validation. CLI behavior requires an explicit migration decision because it constructs the normalizer independently of startup.
