# Maximal curated inventory report

Branch: `MAXIMAL_CURATED_TUNING_UPPER_BOUND`. Evaluation label: `PRELIMINARY_SYNTHETIC_TUNING`.

Frozen mapping SHA-256: `90ca10d6420aa7d4dc0d155d70f6f25339b3c9691f4b9629765c84f3ba357bdb`.

| Measure | Count |
|---|---:|
| challenge rows | 8199 |
| inventory surface count | 241 |
| included unique surface count | 207 |
| included abbreviation mapping count | 120 |
| included spelling variation mapping count | 87 |
| excluded ambiguous or conflicting surface count | 34 |
| risky surface count | 46 |
| included previously reviewed safe count | 3 |
| included previously rejected count | 204 |
| included with case insensitive collision count | 40 |

Mapping candidates are grouped by casefolded surface before ambiguity checks, matching the normalizer's case-insensitive lookup key. Any surface with multiple reference targets, annotation/reference disagreement, or missing reference alignment is excluded. Existing curated keys are also compared after casefolding; same-target mappings are left to the existing rule, and different-target collisions are excluded.

The inventory includes only abbreviation and spelling-variation categories. It excludes slang. Prior rejection status and reason, runtime vocabulary evidence, lexical/name/acronym risk cues, and case-insensitive collision flags remain visible in the CSV. This branch estimates a tuning-set upper bound and is not a production-safe mapping recommendation.

See `maximal_mapping_inventory.csv`, `conflict_report.csv` / `.json`, and `risk_report.csv` / `.json` for row-level details.
