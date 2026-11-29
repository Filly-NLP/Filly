# Native N-gram rule schema audit

**Verdict: `NGRAM_RULE_SCHEMA_UNDERSTOOD`**

## Automatic rule source and runtime shape

`backend/scripts/train_normalizer.py::induce_rules` reads paired lowercase source/target training forms and collects aligned character substrings. For each observed source substring it counts replacement substrings and adds one unchanged-source observation. Each target replacement is serialized with a normalized relative frequency (`count / total`). No raw count is retained in the runtime artifact.

The current `backend/artifacts/normalizer/rules.json` has this effective schema:

```json
{
  "schema_version": 1,
  "algorithm": "character_n_gram_rules_with_damerau_levenshtein_ranking",
  "max_ngram": 2,
  "candidate_cutoff": 100,
  "rules": {
    "source substring": {
      "replacement substring": 0.0
    }
  }
}
```

The current artifact contains 304 source keys and 644 source/replacement entries. Source-key lengths are one and two characters, despite metadata stating the configured induction minimum as two; the source archive-compatible `collect_rules` advances the source cursor one character on mismatch, so one-character keys can occur. Each source key's alternatives are weights whose sum is 1 (within numeric serialization precision). The current vocabulary has 18,077 lowercase entries. Metadata records 303 training pairs, 304 induced source keys, and 644 induced replacements.

At runtime, `FilipinoNormalizer` stores `rules` as `dict[str, dict[str, float]]`. Here the outer key is a source character substring and each inner key is a replacement substring. `_collect_candidates` infers a rule's span length from the outer key length, recursively composes replacements into whole-token strings, multiplies alternative weights across a path, and prunes by `candidate_cutoff`. The runtime does not carry explicit rule records or rule IDs.

## Fields present and absent

The rule artifact contains source surface (as the mapping key), replacement surface (inner key), and a replacement weight. N-gram length is implicit in the source key; the maximum is top-level metadata. Provenance is implicit in the artifact/training metadata rather than attached to each candidate. There is no per-rule identifier, category, direction field, context, support count, raw frequency, calibrated confidence, source priority, or candidate span.

The weight is derived from aligned training pair counts with one added unchanged-form pseudo-observation. At runtime it functions as path-weighting/pruning evidence. It is not a sentence-level confidence score, and the normalizer's winner is selected by DLD, with insertion order resolving DLD ties. The optional margin threshold also uses the top two candidate DLDs, not rule-weight probabilities.

## Output candidate record is a different structure

The production result is a `NormalizationItem` with `word`, `suggestion`, `start`, `end`, `type`, `confidence`, `category`, `strategy`, and optional `source_id`. It is an accepted edit, not a representation of each possible N-gram rule or each alternative candidate. Automatic candidate alternatives appear only in opt-in diagnostics as records with `candidate`, `dld`, `rule_weight`, and rank. Curated alternatives are not presented in a common candidate record.

Candidate D's tuning wrapper creates a third, experiment-local operation record: `kind`, `source`, `suggestion`, `start`, `end`, and automatic-only confidence detail. It does not retain curated `source_id` when converting `NormalizationItem` into this dict. Therefore current schemas do not yet provide one common candidate/rule type across source kinds.

## Curated resource contrast and integration implications

`curated_mappings.json` uses schema version 1 and mapping type `curated_whole_form_normalization_rules`. Its accepted dictionary maps canonicalized complete surface forms to records containing `normalized`, `source_id`, `source_ids`, and `category`. A separate `ambiguous` mapping retains conflicting targets and their source IDs; those ambiguous forms are not direct mapping entries. The currently shipped artifact has 97 accepted whole-form mappings, all categorized as slang, plus one ambiguous input. This is separate from the expanded abbreviation/spelling inventories injected into the Candidate D experiment.

The curated source contains whole words or multiword forms and can preserve spaces, punctuation, and source identifiers. The native N-gram table contains character-substring replacement fragments and numeric training weights. Directly inserting an entire curated mapping into the existing `rules` object would make it look like a character substitution distribution, but the runtime recursive generator could compose it with other fragments, multiply invented/meaningless values, prune it by a statistical cutoff, and DLD-rank it as an ordinary automatic candidate. It could therefore change behavior and misstate statistical origin.

An integration can reuse the common final edit representation and selector while retaining separately sourced rule definitions. A richer rule/candidate record could add whole-form spans, provenance, category, stable mapping ID, and an explicit selection policy. It should leave empirical N-gram weight/support distinct from curated priority. If compiled into a shared runtime index, the index should retain these source-specific fields rather than inserting curated mappings as fake learned substrings or pseudo-counts.

## Fields appropriate for a future canonical candidate

A common candidate representation would need at least:

- source surface and replacement surface;
- raw input start/end span and span-matching mode;
- provenance/source type (`AUTO_NGRAM`, `CURATED_ABBREVIATION`, `CURATED_SPELLING`, and any separately established categories);
- stable rule ID and mapping source IDs where present;
- empirical evidence fields only for learned rules (N-gram path weight and, if retained, raw support counts);
- source-specific eligibility/confidence policy and declarative selection priority;
- accepted/suppressed status and suppression reason for traceability.

`span_length` can be derived from a matched source string/span and does not need to be stored if the canonical record carries the surface and actual offsets. Curated rules should not receive fabricated frequency, corpus support, or probability to fit the current auto rule schema. They may carry a declared selection priority without describing that priority as statistical confidence.

## Source references

- `backend/scripts/train_normalizer.py`: `collect_rules`, `induce_rules`, `build_curated_mappings`, `build_artifact_bytes`.
- `backend/artifacts/normalizer/rules.json`: checked-in source/replacement distributions.
- `backend/artifacts/normalizer/metadata.json`: source/training counts, parameters, checksums, and curated inventory counts.
- `backend/artifacts/normalizer/curated_mappings.json`: checked-in whole-form mappings and ambiguity schema.
- `backend/app/services/normalizer.py`: loaded runtime types and `_collect_candidates`/`_normalize_automatic` semantics.
- `backend/app/schemas/schemas.py`: `NormalizationItem` output schema.
- `reports/normalizer_tuning/one_shot_maximal_curated_sweep/generate_candidates.py`: Candidate D operation schema.
