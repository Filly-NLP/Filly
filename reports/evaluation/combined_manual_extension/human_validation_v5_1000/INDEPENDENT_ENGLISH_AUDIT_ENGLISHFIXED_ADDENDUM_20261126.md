# Corrected independent English audit addendum (EnglishFixed-v1)

Date: 2026-11-26. This addendum corrects the two replacement rows that changed after duplicate screening and lexical-token ranking were reconciled. The historical files `INDEPENDENT_ENGLISH_AUDIT_FINAL_20261126.csv` (SHA-256 `45669dcf31558c05a0d74d0ccaba6c98b377460c1d0193bf9a08fbaf4570e118`) and `INDEPENDENT_ENGLISH_AUDIT_REVIEW_20261126.md` remain unchanged and document the earlier replacement IDs `FILLY-SYN-04445` and `FILLY-SYN-05481`; those two records are stale for the current EnglishFixed-v1 sample. The corrected deliverable is `INDEPENDENT_ENGLISH_AUDIT_ENGLISHFIXED_20261126.csv`.

## Scope and provenance

The corrected CSV is derived from the historical independent 1,000-row audit: 994 retained original rows and the four replacement rows whose IDs did not change are carried forward; only slots HV5-0565 and HV5-0680 are corrected below. The repair reviewer independently read and manually assessed the two final raw sentences using the same lexical convention: punctuation stripped, pure numbers omitted, hyphenated compounds counted as one, names and organizations removed from the adjusted denominator, and Filipino-affixed hybrids and contextual Filipino words treated as Filipino. This is a corrected row-level addendum, not a second full read of all 1,000 raw sentences.

## Corrected rows

| Slot | Removed ID | Final replacement | Literal ratio | Adjusted ratio | Independent notes |
|---|---|---|---:|---:|---|
| HV5-0565 | `FILLY-SYN-06185` | `FILLY-SYN-00662` | 3/30 = 10.0% | 3/28 = 10.7% | Counts lunch, hearing, softdrinks. `nagse-serve` is Filipino-affixed; Senate and Sarah are names. |
| HV5-0680 | `FILLY-SYN-05844` | `FILLY-SYN-04971` | 6/31 = 19.4% | 6/28 = 21.4% | Counts actor-politician as one compound, unnecessary, excessive, force, arrest, warrant. `at` is a Filipino conjunction; June, Senado and PNP are excluded from the adjusted denominator. |

Candidate 04445 was removed after an independent duplicate screen found a 0.973 normalized-character similarity to retained sample 01308. Candidate 04971 has 31 lexical tokens, matching the removed row; candidate 05481 has 30 and therefore was not the closest by the corrected convention. The final replacements are independently language-reviewed below the 40% safety threshold.

## Corrected language result

The corrected CSV contains 1,000 unique sample IDs and records 999 `UNDER_OR_EQUAL_50_ENGLISH`, one retained `BORDERLINE_OVER_50_LITERAL_ONLY` (`FILLY-SYN-02508`), and zero `CLEAR_OVER_50_ENGLISH` rows. This language result combines carried-forward classifications for 994 retained rows and four unchanged replacement rows with independent manual review of the two corrected replacement rows. It is limited to English-language eligibility; it does not certify other audit or package properties.
