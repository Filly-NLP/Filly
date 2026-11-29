# Production normalizer parity review

Verdict: `PRODUCTION_NORMALIZER_PARITY_VALID`

This independent replay compares the production Candidate D normalizer with the original frozen Candidate D normalized outputs and operation traces. It does not regenerate the baseline, invoke GEC, or load TEST_v2. It reads only raw input text, row IDs/source labels, normalized outputs, selected-operation traces, and frozen eligible-operation counts.

| Check | Result |
|---|---:|
| Synthetic output matches | 8199 / 8,199 |
| Manual output matches | 900 / 900 |
| Pooled output matches | 9099 / 9,099 |
| Synthetic selected operations | 7032 / 7,032 |
| Manual selected operations | 460 / 460 |
| Pooled selected operations | 7492 / 7,492 |
| Synthetic zero-operation decisions | 1167 / 1,167 |
| Manual zero-operation decisions | 440 / 440 |
| Pooled zero-operation decisions | 1607 / 1,607 |
| Pooled eligible-operation counts match | 9099 / 9,099 |
| Selected-operation provenance/resource consistency | 9099 / 9,099 rows |
| Differing rows | 0 |
| Deterministic trace mismatches | 0 |
| Maximum operations observed per input | 1 |

The cohort counts, frozen source hashes, production source hashes, and latency distribution are in `production_candidate_d_parity_summary.json`. Row-level outcomes are in `production_candidate_d_parity_rows.parquet`.

Scope limit: the frozen pooled trace records only the selected operation and total eligible-operation count, not every historical candidate or suppression record. This replay compares all frozen fields available and checks production trace determinism. It does not claim that parity improves normalization quality.
