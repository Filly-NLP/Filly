# Human-validation sample justification

All 9,099 samples remain covered by automated evaluation. Human validation uses a 1,000-row sample because reviewing every sentence manually would impose substantial operational burden. The sample is intended to make that review manageable while covering the three primary noise categories evenly and retaining the population's source representation.

The allocation preserves broad GEC error-family representation. A secondary, gold/reference-tag-aware coverage procedure reduces the chance that meaningful registered transformations disappear from the sample through random selection alone. Multi-tag sentences can contribute to several tag-incidence targets. Fallback and unresolved cases remain part of the eligible population so the manual review does not focus only on cases with fully resolved registered metadata.

Selection is deterministic and independent of FILLY's measured success or failure. The fixed noise totals take priority; source and family proportions guide the initial sample; tag-incidence floors are applied through constrained deterministic swaps; and the final display order is shuffled while its identity map remains private. These choices reduce reviewer burden, support linguistic breadth, and make the selection auditable and repeatable.

The 1,000-row size is an operational choice for human review. It is not presented as statistically optimal and does not replace the full-population automated results.
