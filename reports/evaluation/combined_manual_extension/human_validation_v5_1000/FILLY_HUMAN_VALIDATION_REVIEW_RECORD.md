# Human-validation preparation review record

The corrected sample was independently reproduced after an initial adversarial review found that unresolved reference tags had been conflated with unresolved error families. The builder was corrected, and the sample, reports, manifest and workbook were regenerated. The original trial's verdict was INVALID; it is not the final handoff.

- `SOURCE_PROVENANCE_VALID`: 9,099 unique gold samples and 9,099 NORM outputs joined with the frozen Candidate D inputs; hashes matched the evaluation provenance. The original prediction manifest does not itself record the v5 ZIP hash.
- `TAG_METADATA_VALID`: gold/reference tags and the frozen 39-tag registry were identified; the corrected manual v2 sidecar is used and multi-tag sequences are preserved.
- `SAMPLING_1000_TAG_AWARE_VALID`: corrected construction produced the required sample and reports.
- `WORKBOOK_VALID`: corrected workbook generated and read back with blank human fields.
- `POST_VALIDATION_TOOLING_VALID`: scorer was tested using synthetic fixtures; no human judgments were scored.
- `SAMPLING_REVIEW_VALID`: independent reproduction matched all 1,000 IDs, display order and 30 swaps. The reports and coverage were independently recalculated.
- `CONTENT_REVIEW_VALID`: a separate reviewer checked all 1,000 rows and full reference-tag sequences against the source, including the 18 selected known-family fallback rows.
- `WORKBOOK_REVIEW_VALID`: independent read-back verified rows, fields, blank judgments, dropdown, filter, instructions and matching hashes.
- `HUMAN_VALIDATION_TAG_COVERAGE_VALID`: all 30 supported registered types are represented, all 30 tier floors and 69 positive tag-by-noise soft targets are met. The nine other registered types have no population support.
- `FILLY_HUMAN_VALIDATION_V5_PREP_VALID`: a fresh adversarial reviewer independently reproduced the final IDs, ordering and swaps, challenged the family fix and lineage, checked hashes and workbook content, and found no remaining blocking issue.

The final auditor cautioned that coverage-aware sampling is not simple random sampling, and that the synthetic population's prior use for Candidate D tuning limits confirmatory claims. No human validation result has yet been collected.
