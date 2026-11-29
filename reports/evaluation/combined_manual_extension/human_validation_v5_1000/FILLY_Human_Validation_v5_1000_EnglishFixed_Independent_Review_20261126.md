# Independent review: EnglishFixed-v1 sample repair

Review date: 2026-11-26  
Scope: six English-eligibility replacements, their provenance and deterministic selection, corrected language audit rows, preserved sample composition, coverage, and v5 output lineage. This record supplements and does not overwrite the historical review records.

## Verdicts

- `SIX_REPLACEMENTS_VALID`
- `REPLACEMENT_COVERAGE_VALID`
- English eligibility for the repaired composition: `PASS` (zero clear violations; one retained literal-only borderline row)

## Final replacement review

I independently read all six final raw sentences and checked the replacement audit rows against the frozen population builder and source gold. Each replacement is previously unused, synthetic, and matches the removed row on noise type, exact family set, and full ordered gold-tag list. Raw, target, NORM output, and Candidate D normalized input match the frozen source row. The recorded lexical counts and deterministic hashes reproduce the minimum absolute length difference followed by ascending SHA-256 rank using `FILLY_HUMAN_VALIDATION_V5_1000_20261126`. All six adjusted English ratios are below the 40% safety threshold.

| Slot | Removed → final ID | Exact family / ordered gold tag | Lexical tokens old → new | English count, literal / adjusted | Rank check |
| --- | --- | --- | ---: | ---: | --- |
| HV5-0084 | `FILLY-SYN-05493` → `FILLY-SYN-03120` | pronoun / `$REPLACE_niya` | 23 → 23 | 1/23; 1/21 (4.8%) | minimum delta 0; lowest SHA |
| HV5-0208 | `FILLY-SYN-05877` → `FILLY-SYN-06582` | enclitic / `$REPLACE_rin` | 25 → 25 | 7/25; 7/25 (28.0%) | minimum delta 0; lowest SHA |
| HV5-0565 | `FILLY-SYN-06185` → `FILLY-SYN-00662` | morphology / `$REPLACE_binibigyan` | 26 → 30 | 3/30; 3/28 (10.7%) | minimum delta 4; lower SHA than `05537` |
| HV5-0620 | `FILLY-SYN-05989` → `FILLY-SYN-04399` | morphology / `$REPLACE_makikita` | 33 → 33 | 3/33; 3/28 (10.7%) | minimum delta 0; lowest SHA |
| HV5-0680 | `FILLY-SYN-05844` → `FILLY-SYN-04971` | missing word / `$APPEND_ng` | 31 → 31 | 6/31; 6/28 (21.4%) | minimum delta 0; lowest SHA |
| HV5-0930 | `FILLY-SYN-07107` → `FILLY-SYN-07197` | casing / `$TRANSFORM_CASE_CAPITAL` | 10 → 10 | 2/10; 2/10 (20.0%) | minimum delta 0; lowest SHA |

For `FILLY-SYN-00662`, the literal English words are lunch, hearing, and softdrinks; `nagse-serve` is Filipino-affixed, while Senate and Sarah are names. For `FILLY-SYN-04971`, I count `actor-politician` as one hyphenated English compound, plus unnecessary, excessive, force, arrest, and warrant. `At` is the Filipino conjunction in context; June is part of the date, and June, Senado, and PNP are excluded from the name-adjusted denominator. These conservative counts give 6/31 literal and 6/28 adjusted.

Near-duplicate review rejected provisional candidate `FILLY-SYN-04445`: its raw sentence is a near-copy of retained `FILLY-SYN-01308` (SequenceMatcher similarity 0.973 on lowercase, whitespace-collapsed text). It is excluded before candidate ranking. A separate lowercase, whitespace-collapsed SequenceMatcher pass over final candidates versus all 994 retained rows found no obvious near duplicate; the largest score was 0.472 for `FILLY-SYN-04399`. Scores vary slightly with character normalization; the package duplicate-screen table records its own results. `FILLY-SYN-04971` is not a near duplicate of its closest scored retained row `FILLY-SYN-03394` (0.420 in the package screen).

The corrected independent language CSV now contains the six final IDs and 994 retained original IDs. I verified its IDs and raw sentences against the repaired audit and compared its counts/classifications with the package language audit: 1,000 unique rows, 999 under/equal to 50%, one retained literal-only borderline (`FILLY-SYN-02508`), and zero clear violations. The two changed final rows are manually counted above; the 994 retained rows and four unchanged replacement rows carry forward the earlier independent full-row review. This corrected addendum is not a second full reread of all 1,000 sentences.

## Sample and coverage checks

- Final audit has 1,000 unique IDs. Exactly 994 original IDs remain; for these, all 31 fields shared with the original audit match value-for-value. The six removed IDs are absent, and the six validation slots are preserved.
- Noise allocation remains Slang 334, Abbreviation 333, Spelling Variation 333. Source allocation remains 901 synthetic and 99 manual-extension rows.
- Family incidences remain morphology 340, pronoun 155, enclitic 109, casing 103, ng/nang 80, punctuation 68, duplicate-word 68, missing-word 52, space 19, hyphen 16; no family is unresolved.
- All 30 population-supported registered tags are represented. High-support floors are met for 15/15 tags, medium 11/11, and low 4/4. There are no supported tags below floor. All 69 positive tag-by-noise soft targets are met.
- Fallback-containing rows remain 392; unresolved tag-status rows remain 18, with zero unresolved family rows.

The original workbook, original audit Parquet, and original exclusions file remain present and match their recorded historical SHA-256 hashes. The final versioned workbook and repaired audit Parquet match the current manifest and hash inventory. All five source-file hashes in the manifest also match the current source files.

## v5 lineage and selection blindness

I compared all 9,099 `NORM` rows in the joined predictions artifact with the stage-3 prediction artifact: every `model_input` equals `system_normalized_input`, and every final output matches. All 1,000 repaired audit rows match the frozen source-row builder for raw, target, output, noise, and Candidate D normalized input.

The replacement-ranking code uses source, noise, family, ordered tags, raw-sentence lexical length, and deterministic SHA rank. It does not use model performance, correctness, confidence, predicted tags, or output similarity to choose candidates. NORM outputs are retained as workbook content and checked for lineage, not ranked or scored.

## Artifact anchors and review limits

- Repaired workbook SHA-256: `1257d2a48117d06e94ba1762a0b042123fde607e4b192b0b06fffc0bdefe3238`
- Repaired audit Parquet SHA-256: `62bc8de34099d4b0268eebb446a507f9f4be889f9f46a4b20140d47795ce3fe9`
- Final manifest SHA-256 at review: `9768d09226a6963a2926b2ade48ca11cab5f40b94b37fcb791312cf7f6e3ede3`
- Corrected independent English audit SHA-256: `a52e971c18ab390859148f3cdfb2b37953ecf06e2888946188a82e90e55f3cba`

This review covers replacement validity, sample composition and coverage, language counts, and source lineage. Workbook visual/layout controls are outside this record's independent checks; the workbook hash is recorded above.
