# Independent Adversarial Review — FILLY v5 Human-Validation EnglishFix Repair

## Final Verdict

**`FILLY_HUMAN_VALIDATION_ENGLISHFIX_AGY_VALID`**

All 26 independent adversarial checks pass. The surgical 6-row replacement in `FILLY_Human_Validation_v5_1000_EnglishFixed.xlsx` cleanly removes all six >50% English violations, preserves all 994 remaining rows identically, sources all six replacements from the frozen 9,099-sample evaluation population with exact `source`, `noise`, `family set`, and `full ordered gold/reference tag sequence` preservation, uses actual final v5 `NORM` outputs, reproduces deterministically as rank #1 under the documented selection hierarchy without performance-based selection, and leaves the repaired 1,000-row workbook with **0** `CLEAR_OVER_50_ENGLISH` Raw Sentences.

---

## Independent Numeric Summary Table

| Claim | Expected | Recomputed | Verdict |
|---|---|---|---|
| Original Workbook SHA-256 | `32200907035b037df6fa6e990686280301d51a95900c06120fc764cf1f4b387e` | `32200907035b037df6fa6e990686280301d51a95900c06120fc764cf1f4b387e` | PASS |
| Repaired Workbook SHA-256 | `1257d2a48117d06e94ba1762a0b042123fde607e4b192b0b06fffc0bdefe3238` | `1257d2a48117d06e94ba1762a0b042123fde607e4b192b0b06fffc0bdefe3238` | PASS |
| Repaired Audit Parquet SHA-256 | `62bc8de34099d4b0268eebb446a507f9f4be889f9f46a4b20140d47795ce3fe9` | `62bc8de34099d4b0268eebb446a507f9f4be889f9f46a4b20140d47795ce3fe9` | PASS |
| Repaired Manifest SHA-256 | `d1c48c987bc5f7b29cd4f894a191cfffec267d6f21a002a638f387eaf9e8c831` | `d1c48c987bc5f7b29cd4f894a191cfffec267d6f21a002a638f387eaf9e8c831` | PASS |
| Exclusions CSV SHA-256 | `03867fbed70b2348f1d8da44b4d5dcb1404a9165043e56a2801647aaefce3e50` | `03867fbed70b2348f1d8da44b4d5dcb1404a9165043e56a2801647aaefce3e50` | PASS |
| Replacement Report SHA-256 | `251fcbfef506d7c499346e73c629b06ef8c6de1c5b0e7c74c10c4509f4350246` | `251fcbfef506d7c499346e73c629b06ef8c6de1c5b0e7c74c10c4509f4350246` | PASS |
| Data Rows | 1,000 | 1,000 | PASS |
| Changed Rows | 6 (`85, 209, 566, 621, 681, 931`) | 6 (`85, 209, 566, 621, 681, 931`) | PASS |
| Unchanged Rows | 994 | 994 | PASS |
| Slang Count | 334 | 334 (301 syn / 33 man) | PASS |
| Abbreviation Count | 333 | 333 (300 syn / 33 man) | PASS |
| Spelling Variation Count | 333 | 333 (300 syn / 33 man) | PASS |
| Synthetic Count | 901 | 901 | PASS |
| Manual Extension Count | 99 | 99 | PASS |
| Excluded English Violations | 6 | 6 | PASS |
| Replacement Count | 6 | 6 | PASS |
| Current Clear >50% English Count | 0 | 0 | PASS |
| Borderline Literal-Only Count | 1 (`FILLY-SYN-02508`) | 1 (`FILLY-SYN-02508`) | PASS |
| Supported Tags Represented | 30 / 30 (39 ontology) | 30 / 30 (39 ontology) | PASS |
| High-Support Floor Satisfaction | 15 / 15 | 15 / 15 | PASS |
| Medium-Support Floor Satisfaction | 11 / 11 | 11 / 11 | PASS |
| Low-Support Floor Satisfaction | 4 / 4 | 4 / 4 | PASS |
| Tag × Noise Soft-Target Satisfaction | 69 / 69 | 69 / 69 | PASS |
| `Reasonable?` / `Notes` Blank | 1,000 / 1,000 | 1,000 / 1,000 | PASS |

---

## Six-Row Review Table

| Slot (Row) | Removed ID | Replacement ID | Same Source? | Same Noise? | Same Family Set? | Same Ordered Tags? | Replacement <=50% English? (Lit / Adj) | Verdict |
|---|---|---|---|---|---|---|---|---|
| HV5-0084 (85) | `FILLY-SYN-05493` (65.2%) | `FILLY-SYN-03120` | YES (`synthetic`) | YES (`Spelling Variation`) | YES (`Wrong use of ang/ng pronouns`) | YES (`["$REPLACE_niya"]`) | YES (4.3% / 4.8%) | PASS |
| HV5-0208 (209) | `FILLY-SYN-05877` (64.0%) | `FILLY-SYN-06582` | YES (`synthetic`) | YES (`Spelling Variation`) | YES (`Wrong use of enclitics`) | YES (`["$REPLACE_rin"]`) | YES (28.0% / 28.0%) | PASS |
| HV5-0565 (566) | `FILLY-SYN-06185` (73.1%) | `FILLY-SYN-00662` | YES (`synthetic`) | YES (`Abbreviation`) | YES (`Morphological errors`) | YES (`["$REPLACE_binibigyan"]`) | YES (10.0% / 10.7%) | PASS |
| HV5-0620 (621) | `FILLY-SYN-05989` (54.5%) | `FILLY-SYN-04399` | YES (`synthetic`) | YES (`Slang`) | YES (`Morphological errors`) | YES (`["$REPLACE_makikita"]`) | YES (9.1% / 10.7%) | PASS |
| HV5-0680 (681) | `FILLY-SYN-05844` (60.7%) | `FILLY-SYN-04971` | YES (`synthetic`) | YES (`Spelling Variation`) | YES (`Missing words`) | YES (`["$APPEND_ng"]`) | YES (19.4% / 21.4%) | PASS |
| HV5-0930 (931) | `FILLY-SYN-07107` (70.0%) | `FILLY-SYN-07197` | YES (`synthetic`) | YES (`Spelling Variation`) | YES (`Improper word casing`) | YES (`["$TRANSFORM_CASE_CAPITAL"]`) | YES (20.0% / 20.0%) | PASS |

---

## Detailed Verification Summary (Checks 1–26)

1. **Exact Surgicality (Check 1)**: Cell-by-cell comparison of `FILLY_Human_Validation_v5_1000.xlsx` vs `FILLY_Human_Validation_v5_1000_EnglishFixed.xlsx` confirms 1,000 data rows in both, exact slot ordering preserved, **994** rows byte-for-byte identical across `Raw Sentence`, `Target Sentence`, `Error Type`, `Noise Type`, `Output`, `Reasonable?`, `Notes`, and **6** rows changed at Excel rows `85, 209, 566, 621, 681, 931`.
2. **Workbook Structure & Blinding (Check 2)**: Exact 7 headers, `['FILLY System Validation', 'Instructions']` sheets, 0 formulas, 0 hidden sheets/cols/rows, 0 comments, 0 defined names, 0 leaked sample IDs or metric tokens in `xl/sharedStrings.xml`, 0 duplicate full rows or Raw Sentences, `Reasonable?` and `Notes` 1,000/1,000 blank, `Yes,No` dropdown on `F2:F1001`.
3. **Noise & Source Counts (Checks 3–4)**: `334` Slang (`301` synthetic / `33` manual), `333` Abbreviation (`300` synthetic / `33` manual), `333` Spelling Variation (`300` synthetic / `33` manual); `901` synthetic / `99` manual overall.
4. **Lineage & V5 NORM Output (Checks 5–9)**: All 6 replacement IDs exist in the frozen 9,099-row `local_evaluation_gold.parquet` and `joined_row_level_predictions.parquet`. For all 6, `Workbook Output == joined NORM final_output == stage3_predictions.parquet (NORM) final_output`, and `stage3_predictions.parquet (NORM) model_input == Candidate D system_normalized_input`. Base tags and full ordered gold/reference tag sequences match identically.
5. **English Ratios & Borderline Audit (Checks 10–14)**: All 6 removed rows genuinely violated >50% ordinary English (54.5%–73.1%). All 6 replacements are comfortably <=28.0% ordinary English (4.3%–28.0%). Full 1,000-row re-audit (`ANTIGRAVITY_ENGLISHFIX_FULL_LANGUAGE_AUDIT.csv`) yields **999** `UNDER_OR_EQUAL_50_ENGLISH`, **1** `BORDERLINE_OVER_50_LITERAL_ONLY` (`FILLY-SYN-02508` at Excel row 302: 13/24 = 54.2% literal due to government agency/title names, 2/9 = 22.2% name-adjusted — properly retained), **0** `CLEAR_OVER_50_ENGLISH`, **0** `REQUIRES_MANUAL_LANGUAGE_REVIEW`, and **0** problematic `Target Sentence` or `Output` rows after name neutralization.
6. **Near-Duplicate Audit (Check 15)**: Maximum normalized character similarity of the 6 replacements against all 994 retained rows is `0.4239–0.4765` (max token Jaccard `0.1429–0.2353`). Independently verified that excluded candidate `FILLY-SYN-04445` has `0.9725` normalized character similarity to retained `FILLY-SYN-01308`, justifying its exclusion.
7. **Performance-Blindness & Deterministic Ranking (Checks 16–17)**: Static inspection of `build_english_fixed_package.py` and `finalize_english_fixed_manifest.py` confirms zero performance metrics (`TP`, `FP`, `FN`, `Precision`, `Recall`, `F0.5`, `ERR`, exact-match, confidence, `NORM`-vs-`RAW`) were loaded or used. Independent reconstruction of the exact-match candidate pools (`unused synthetic`, excluding `FILLY-SYN-04445`, same noise/family/ordered tags, minimum `|len_cand - len_removed|`, ascending `SHA-256(sample_id + salt)`) reproduced all **6 / 6** replacements at **rank #1**.
8. **Coverage & Class Preservation (Checks 18–21)**: Recomputed from repaired IDs: `30/30` supported tags represented (`15/15` high, `11/11` medium, `4/4` low, `0` rare, `0` under-covered); `69/69` tag × noise soft targets met; error-family incidence distribution `100%` unchanged (`0` drift); `608` `REGISTERED`, `374` `FALLBACK`, `18` `UNRESOLVED` (all 18 with resolved error families, `0` empty families), `392` fallback-containing rows, `0` `IDENTITY_CONFLICT`.
9. **Exclusions, Audit Sidecar, Manifest Versioning (Checks 22–24)**: `FILLY_Human_Validation_Exclusions_EnglishFixed.csv` logs all 6 removed IDs with `Raw Sentence exceeds 50% ordinary English lexical content...`. `FILLY_Human_Validation_v5_1000_EnglishFixed_Audit.parquet` preserves all 994 unaffected slots and documents full provenance for the 6 replaced slots. `FILLY_Human_Validation_v5_1000_EnglishFixed_Manifest.json` records `version: "EnglishFixed-v1"`, `supersedes` pointers and SHA-256s for the preserved original artifacts, all 6 removed/replacement IDs, English policy, and replacement algorithm.
10. **Manuscript Compliance & System Safety (Checks 25–26)**: The repaired sample now complies with the manuscript's >50% English exclusion rule and Taglish scope (`Manuscript_Final(Revised)_Group5.docx.pdf`, pp. 14, 45), while preserving the operational 7-column `Reasonable?` workbook schema (`FILLY_HUMAN_VALIDATION_METHOD_UPDATE.md`, distinct from Experiment Paper Table 12's 5-column `Correct?` template). No Candidate D, GEC, Stage 3, `TEST_v2`, or git state was altered.

---

## Final Decision

`FILLY_HUMAN_VALIDATION_ENGLISHFIX_AGY_VALID`
