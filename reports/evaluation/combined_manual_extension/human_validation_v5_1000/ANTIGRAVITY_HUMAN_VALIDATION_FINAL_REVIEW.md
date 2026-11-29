# Independent Adversarial Review — FILLY v5 Human-Validation Package

## 1. Executive Verdict

**Verdict: `FILLY_HUMAN_VALIDATION_AGY_INVALID`**

All structural, cryptographic, lineage, stratification, coverage-repair, deterministic-reproduction, and validator-blinding checks (Checks 1–12, 14–15) pass without discrepancy. However, **Critical Check 13** identified **6 `CLEAR_OVER_50_ENGLISH` Raw Sentences** (`FILLY-SYN-06185`, `FILLY-SYN-07107`, `FILLY-SYN-05877`, `FILLY-SYN-05493`, `FILLY-SYN-05844`, `FILLY-SYN-05989`) containing **54.5% to 73.1%** ordinary English lexical content (including full English clauses), plus **1** name-inflated literal-only borderline row (`FILLY-SYN-02508`). Because `Manuscript_Final(Revised)_Group5.docx.pdf` (p. 45) explicitly mandates dropping sentences containing more than 50% English and `FILLY_Human_Validation_Exclusions.csv` reports 0 exclusions, this is a **MAJOR** methodological violation. The workbook must be rebuilt after adding a deterministic >50% English exclusion rule to the sampling pipeline (without manual row substitution) and independently re-reviewed.

---

## 2. Workbook Integrity

Independently verified on `FILLY_Human_Validation_v5_1000.xlsx` (`openpyxl` `data_only=False` + raw OOXML zip inspection):
- **SHA-256**: `32200907035b037df6fa6e990686280301d51a95900c06120fc764cf1f4b387e` — **MATCHES** expected hash and `FILLY_Human_Validation_v5_1000_Manifest.json`.
- **Worksheets**: `['FILLY System Validation', 'Instructions']` (both visible; 0 hidden/veryHidden sheets in XML).
- **Dimensions & Headers**: Exactly **1,000** data rows (`A2:G1001`) + 1 header row (`A1:G1`) with exact headers: `Raw Sentence`, `Target Sentence`, `Error Type`, `Noise Type`, `Output`, `Reasonable?`, `Notes`.
- **Blank Human Fields**: `Reasonable?` is blank in **1,000 / 1,000** rows; `Notes` is blank in **1,000 / 1,000** rows. Data validation dropdown (`Yes,No`, `allow_blank=True`) is configured on `F2:F1001`.
- **Formulas / Hidden Data / Duplicates**: 0 formulas (`=`), 0 hidden columns, 0 hidden rows, 0 comments, 0 defined names, 0 duplicate full rows, 0 duplicate `Raw Sentence` values.

---

## 3. Source / Output Lineage

Verified all **1,000 / 1,000** rows against `FILLY_Human_Validation_v5_1000_Audit.parquet`, `local_evaluation_gold.parquet`, `joined_row_level_predictions.parquet` (`condition="NORM"` and `"RAW"`), and `C:\Users\admin\Downloads\stage3_predictions.parquet` (`condition="NORM"`):
- **Source SHA-256s**: All 5 authoritative source files (`gold`, `joined_predictions`, `manual_corrected_reference_alignment`, `registered_tag_ontology`, `prediction`) match the manifest hashes (`ANTIGRAVITY_HUMAN_VALIDATION_HASH_AUDIT.json`).
- **Stage 3 / Candidate D Lineage**: Across all 9,099 `NORM` rows in `stage3_predictions.parquet`, `model_input == system_normalized_input` (9,099/9,099) and `final_output == joined_row_level_predictions.final_output` (9,099/9,099).
- **1,000-Row Exact Match**: 0 mismatches across `Raw Sentence` (`non_normalized_input`), `Target Sentence` (`grammar_target`), `Output` (`NORM final_output`), `Noise Type` (frozen `primary_noise_type`), and `Error Type` (deterministic semicolon-joined family labels in `FAMILY_ORDER`).
- **Non-triviality of `Output`**: `Output` differs from `RAW` GEC `final_output` in **831/1,000** rows, from Candidate D `system_normalized_input` in **848/1,000** rows, and from `Target Sentence` in **413/1,000** rows, confirming it is the genuine final v5 `Raw -> Candidate D -> Stage 3 -> NORM` output.

---

## 4. Noise Balance

Verified directly from workbook column `Noise Type` (`D2:D1001`) and audit parquet:
- **Slang**: **334**
- **Abbreviation**: **333**
- **Spelling Variation**: **333**
- **Total**: **1,000**

---

## 5. Source Balance

Verified from `FILLY_Human_Validation_v5_1000_Audit.parquet` joined to `local_evaluation_gold.parquet`:
- **synthetic**: **901** (Slang: 301, Abbreviation: 300, Spelling Variation: 300)
- **manual extension**: **99** (Slang: 33, Abbreviation: 33, Spelling Variation: 33)
- Derived directly from largest-remainder proportional allocation over the 9,099 population (8,199 synthetic / 900 manual; 3,033 per noise type).

---

## 6. Error-Family Coverage

Independently recomputed from `gold` + `manual_extension_tag_alignment_reassessment_v2.csv` (multi-family rows contribute to each applicable family):
- Morphological errors (`morphology`): **340**
- Wrong use of ang/ng pronouns (`pronoun`): **155**
- Wrong use of enclitics (`enclitic`): **109**
- Improper word casing (`casing`): **103**
- Wrong use of nang/ng (`ng_nang`): **80**
- Duplicate words (`duplicate_word`): **68**
- Wrong use of punctuation marks (`punctuation`): **68**
- Missing words (`missing_word`): **52**
- Wrong use of spaces (`space`): **19**
- Wrong use of hyphens (`hyphen`): **16**
- `Unresolved / requires review`: **0**

---

## 7. GEC-Tag Coverage

Independently parsed all **39** registered tags from `balarila_registry.py` and recomputed sentence incidences from raw sample IDs and authoritative gold/sidecar tag metadata:
- Registered ontology size: **39**
- Supported in 9,099 population: **30** (9 verb/append tags have 0 population support)
- Supported tags represented in 1,000 sample: **30 / 30**
- Tier floors satisfied:
  - High-support (`A_HIGH`, pop >= 100, floor 12): **15 / 15**
  - Medium-support (`B_MEDIUM`, pop 20–99, floor 6): **11 / 11**
  - Low-support (`C_LOW`, pop 5–19, floor 3): **4 / 4**
  - Rare-tier (`D_RARE`, pop 1–4, floor 0): **0** supported in population
  - Under-covered supported tags: **0**

---

## 8. Tag × Noise Coverage

Independently recomputed overlapping tag × noise sentence incidences across all 30 supported tags × 3 noise types:
- Positive soft targets (`population_sentence_incidence >= 10` -> `soft_target = 2`): **69 / 69** satisfied (**100%**).

---

## 9. Sampling Determinism

Independently implemented the full sampling pipeline from scratch using salt `FILLY_HUMAN_VALIDATION_V5_1000_20261126` (SHA-256 ranking, largest-remainder allocation, family-minimum repair, 3-scope tag-coverage repair, and `|DISPLAY` ordering):
- Family-coverage repairs: **0**
- Tag-coverage repair swaps: **30 / 30** reproduced identically (`incoming_sample_id`, `outgoing_sample_id`, `scope`, `tags_helped`, `type`).
- Each swap preserved `N = 1,000`, preserved the `334 / 333 / 333` noise allocation, preserved all met tag floors, and used zero performance fields.
- Final 1,000 selected IDs and display order (`HV5-0001`..`HV5-1000`) match `FILLY_Human_Validation_v5_1000_Audit.parquet` and `FILLY_Human_Validation_v5_1000_Manifest.json` **100% identically**.

---

## 10. Performance-Blindness

Static inspection of `build_human_validation_sample.py` confirms no predicted-performance fields (`TP`, `FP`, `FN`, `Precision`, `Recall`, `F0.5`, `ERR`, exact-match, confidence, similarity, or `NORM`-vs-`RAW` delta) are loaded or referenced. Empirical diagnostic check shows sample `NORM` exact-match rate (`58.70%`, 587/1,000) closely tracks the 9,099 population rate (`57.35%`, 5,218/9,099).

---

## 11. Fallback / Unresolved Representation

Verified in the 1,000-row sample:
- **Fallback-containing rows**: **392** (`374` `FALLBACK` + `18` `UNRESOLVED` that also carry fallback labels).
- **Unresolved tag-status rows**: **18** (`tag_coverage_class == "UNRESOLVED"`, `0` `IDENTITY_CONFLICT`).
- All 18 unresolved-tag rows properly retain resolved GEC error families (`9` `Missing words`, `9` `Morphological errors`) via `gold_canonical_family_consistent_source_family` and are **not** mislabeled as `Unresolved / requires review`.

---

## 12. >50% English Audit

All **1,000** `Raw Sentence` values were audited using two complementary ratios (full row-by-row output in `ANTIGRAVITY_HUMAN_VALIDATION_ENGLISH_AUDIT.csv`):
- **A. Literal Token Ratio (`english_tokens_literal / token_count`)**: Lexical word tokens excluding punctuation, pure numbers, URLs, and emoji; hyphenated Filipino-English hybrids (`nag-concentrate`, `ipa-inhibit`) counted as Filipino; apostrophes normalized.
- **B. Linguistic / Name-Adjusted Ratio (`adjusted_english_tokens / (token_count - proper_name_tokens)`)**: Excludes personal names, organization/agency names, titles, and platform names from the denominator unless used as ordinary lexical material.

### Summary Counts (All 1,000 Rows)
- `CLEAR_OVER_50_ENGLISH`: **6** (Slang: 1, Abbreviation: 1, Spelling Variation: 4; all 6 `synthetic`)
- `BORDERLINE_OVER_50_LITERAL_ONLY`: **1** (Spelling Variation: 1, `synthetic`)
- `REQUIRES_MANUAL_LANGUAGE_REVIEW`: **0**
- `UNDER_OR_EQUAL_50_ENGLISH`: **993**

### Affected Rows (>50% English & Borderline)

| Excel Row | Validation ID | Sample ID | Noise / Source | Literal Ratio | Name-Adj. Ratio | Classification |
|---:|---|---|---|---|---|---|
| 566 | HV5-0565 | `FILLY-SYN-06185` | Abbreviation / synthetic | 19/26 (73.1%) | 19/26 (73.1%) | `CLEAR_OVER_50_ENGLISH` |
| 931 | HV5-0930 | `FILLY-SYN-07107` | Spelling Variation / synthetic | 7/10 (70.0%) | 7/10 (70.0%) | `CLEAR_OVER_50_ENGLISH` |
| 85 | HV5-0084 | `FILLY-SYN-05493` | Spelling Variation / synthetic | 15/23 (65.2%) | 15/23 (65.2%) | `CLEAR_OVER_50_ENGLISH` |
| 209 | HV5-0208 | `FILLY-SYN-05877` | Spelling Variation / synthetic | 16/25 (64.0%) | 16/25 (64.0%) | `CLEAR_OVER_50_ENGLISH` |
| 681 | HV5-0680 | `FILLY-SYN-05844` | Spelling Variation / synthetic | 17/31 (54.8%) | 17/28 (60.7%) | `CLEAR_OVER_50_ENGLISH` |
| 621 | HV5-0620 | `FILLY-SYN-05989` | Slang / synthetic | 18/33 (54.5%) | 18/33 (54.5%) | `CLEAR_OVER_50_ENGLISH` |
| 302 | HV5-0301 | `FILLY-SYN-02508` | Spelling Variation / synthetic | 13/24 (54.2%) | 2/9 (22.2%) | `BORDERLINE_OVER_50_LITERAL_ONLY` |

*(Note: Row 190 `FILLY-SYN-02931` is `UNDER_OR_EQUAL_50_ENGLISH` at 5/23 literal = 21.7%, 5/16 name-adjusted = 31.3%.)*

### Secondary Diagnostic (`Target Sentence` and `Output`)
- Exactly the same **6** rows (`85, 209, 566, 621, 681, 931`) exceed 50% English in `Target Sentence` (53.1%–73.1%) and `Output` (54.5%–70.0%). Zero additional rows exceed 50% English in `Target Sentence` or `Output`.

### Severity & Deterministic Replacement Rule
- **Severity**: **MAJOR** — 6 sampled `Raw Sentence` rows contain full English clauses (54.5%–73.1% ordinary English), directly violating the manuscript's >50% English drop rule.
- **Deterministic Replacement Rule**: Do not manually edit rows. Add a deterministic pre-sampling eligibility filter in `build_human_validation_sample.py` (logging exclusions to `FILLY_Human_Validation_Exclusions.csv`) that excludes any row whose `Raw Sentence` linguistic/name-adjusted English token ratio exceeds `0.50` (using the documented lexicon + proper-name neutralization policy), then re-run deterministic allocation, repair, and workbook generation.

---

## 13. Methodology Alignment

Compared against `Group5_Experiment Paper.docx` (Experiment Paper No. 4, Tables 12–13) and `Manuscript_Final(Revised)_Group5.docx.pdf` (pp. 14, 16, 45, 54–58, 62–63):
- **Defensible operational clarifications**:
  - 1,000-row sample size from the 9,099-row evaluation set with 334/333/333 noise split and deterministic SHA-256 ranking (`FILLY_HUMAN_VALIDATION_METHOD_UPDATE.md`).
  - Including `Error Type` and `Noise Type` alongside `Raw Sentence`, `Target Sentence`, `Output`, `Reasonable?`, `Notes` (7 columns vs. Experiment Paper Table 12's 5 columns `Original Errorful Sentence`, `Target Sentence`, `Output`, `Correct?`, `Notes`).
  - Defining `Reasonable?` as linguistic acceptability rather than strict target exact-match.
- **Methodological changes requiring manuscript update**:
  - Tag-aware coverage repair (30 swaps) and `334/333/333` + `901/99` stratified allocation vs. the manuscript's general description of purposive sampling (pp. 16, 45, 57).
  - Retaining 18 unresolved-tag / 392 fallback rows in the human-validation sample.
- **Contradictions requiring correction**:
  - **>50% English exclusion rule** (`Manuscript_Final(Revised)_Group5.docx.pdf`, p. 45: *"if a sentence contains more than 50% English, it will be dropped"*; p. 14: *"does not include mixed-language inputs such as Taglish"*): 6 sampled sentences clearly exceed 50% English, yet `FILLY_Human_Validation_Exclusions.csv` is empty.

---

## 14. Validator Blinding

Verified via `openpyxl` and `xl/sharedStrings.xml`: the validator sees only the 7 requested columns and the `Instructions` sheet. Zero sample IDs (`FILLY-SYN-*`, `MANUAL_FILLY_*`, `HV5-*`), GEC tags, source strata, exact-match flags, metrics, or `NORM`/`RAW` labels are exposed.

---

## 15. Blocking Issues

1. **MAJOR — 6 `CLEAR_OVER_50_ENGLISH` Raw Sentences in Workbook**: `FILLY-SYN-06185`, `FILLY-SYN-07107`, `FILLY-SYN-05493`, `FILLY-SYN-05877`, `FILLY-SYN-05844`, `FILLY-SYN-05989` (Excel rows 566, 931, 85, 209, 681, 621) violate the manuscript's >50% English exclusion rule.

---

## 16. Required Corrections

1. Implement the deterministic >50% English eligibility filter (with proper-name neutralization) in the sampling pipeline (`build_human_validation_sample.py`) and record all excluded IDs in `FILLY_Human_Validation_Exclusions.csv`.
2. Regenerate the 1,000-row sample, audit sidecars, distribution reports, manifest, and `FILLY_Human_Validation_v5_1000.xlsx` deterministically (no manual row substitution).
3. Update `Manuscript_Final(Revised)_Group5.docx.pdf` / `Group5_Experiment Paper.docx` to align with `FILLY_HUMAN_VALIDATION_METHOD_UPDATE.md` (7-column schema, `Reasonable?` rubric, 1,000-row tag-aware stratified design).
4. Re-run independent adversarial verification on the rebuilt package.

---

## 17. Final Verdict

`FILLY_HUMAN_VALIDATION_AGY_INVALID`
