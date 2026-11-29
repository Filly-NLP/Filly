# FILLY curated mapping sweep

This experiment freezes four candidate-normalizer outputs over the 8,199-row
`PRELIMINARY_SYNTHETIC_TUNING` challenge. A separate independent mapping review
must approve the exact mapping-set SHA before local candidate generation.

The Colab bundle contains candidate outputs, provenance, prior inference caches,
the Stage 3 runner and scorers. It does not contain or import the normalizer and
does not derive mappings. It validates all bundle files, reuses exact and
unambiguous predictions, infers unresolved inputs on a GPU, scores against the
common raw source, then reports category and sentence-level mapping associations.

The frozen mappings were selected from the 8,199-row tuning data, so all reported
results remain tuning-set results. `TEST_v2` is never read or scored.
