# FILLY informal challenge handoff

Status: `FILLY_INFORMAL_CHALLENGE_SYNTHETIC_READY`. The manual real-world corpus was not located, so this is the synthetic-only TEST corpus, not the 9,999-row complete corpus.

| Category | Seen | Unseen | Total |
|---|---:|---:|---:|
| SLANG | 2,383 | 350 | 2,733 |
| ABBREVIATION | 2,087 | 646 | 2,733 |
| SPELLING_VARIATION | 2,088 | 645 | 2,733 |
| Total | 6,558 | 1,641 | 8,199 |

Slang falls below the approximate 410 fallback floor: the attested available pool and 5% per-mapping cap supported only 356 selections in the first allocation attempt. The final allocation uses 350, redistributing the balance to the other categories. This is a documented departure, not a claim that new contexts constitute unseen mappings.

Input TEST_v2 files matched the requested SHA-256 hashes and contained 99,600 and 50,400 rows. The released sample has 8,199 distinct parent IDs. Candidate capacity and 66,083 overlap rejections are in `candidate_capacity.json`; raw occurrence and unique-parent capacities are upper bounds before cross-category competition and mapping caps. There are 34 slang, 141 abbreviation and 100 spelling mapping IDs represented. Maximum reuse is 136 rows, 4.98% of a category.

The gold character edits replay to targets for all rows; normalization inverse replay succeeds for all; no noise/grammar spans overlap. Parent lookup checked all 8,199 source/target/stage triples with zero mismatches. The revised allocation was generated twice and the resulting tables compare equal. Mean/median character edit count is 1.249/1. Parent route counts and machine-readable checks are in `validation_summary.json`. The largest parent-label distribution deviation is `$TRANSFORM_VERB_INCOBJ`: pooled 4.57%, categories 7.98%, 7.24%, and 7.50%; full distributions are in `grammar_distribution_comparison.csv`. These distributions use original parent correction labels as a proxy for underlying grammatical difficulty, not as independently derived GEC tags. The three categories remain broadly similar but not identical.

The independent reviewer initially rejected a draft for a meaning-changing slang example and provenance/tag separation. The revised draft excludes that mapping through the allowlist, stores operation routes separately and uses project alignment labels. The same reviewer approved the revision against those three findings. Source-attested slang still merits human contextual validation; the allowlist is not a semantic model.

Every final sample preserves informal-noise provenance separately from grammatical-error provenance. Original GEG tags are retained where available and are not assumed to equal gold GEC correction tags. Gold GEC edits support multiple corrections per sentence. Manual real-world samples may have null GEG provenance but retain gold normalization and grammatical-correction references. Dataset construction did not use FILLY normalization success/failure as a candidate-selection criterion. The challenge dataset can be grouped directly by noise type, seen/unseen status, source type, GEG tag, and GEC tag without reconstructing labels from text.

The output is `synthetic_challenge_8199.parquet`; `analysis_manifests/` contains sample-ID views. `manual_dataset_expected_schema.csv` specifies the minimum manual inputs. Merge with the GEG virtualenv:

```powershell
..\Grammar-Error-Generator\.venv\Scripts\python.exe scripts/evaluation/merge_informal_manual_v1.py reports/informal_challenge_v1_20261119/synthetic_challenge_8199.parquet PATH_TO_MANUAL.csv reports/informal_challenge_v1_20261119/challenge_9999.parquet
```

The merge validates 600 per category, keeps input texts, and derives reversible gold edits; manual GEC labels use a coarse alignment fallback and should be reviewed. Rebuild with `..\Grammar-Error-Generator\.venv\Scripts\python.exe scripts/evaluation/build_informal_challenge_v1.py` from Filly. Fixed seed: 20261119. Dataset rows pair both planned experiment conditions on `sample_id`; no experiment was run. Baseline Filly: `main` at `4b980e2c48e96be39a25887b9de532eb8f0749e3`; GEG: `main` at `fd77001984131708253073a29f6fd2b14b6bce97`. Both repositories had substantial unrelated dirty work, preserved.
