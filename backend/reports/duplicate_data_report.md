# FILLY duplicate-data audit

Generated 2026-10-21T05:41:28.022298+00:00. This read-only audit hashes and scans the recovered production TRAIN/DEV Parquets.

Checkpoint evidence binds Stage 3 TRAIN to 235,200 rows (116,200 errorful; 119,000 identity) and DEV to 50,400. Its phase manifest SHA-256 is `5a07eb31e98ce5c8b0630640d78c3a3480e18c8ab100e7bd32d9fdc416b6d772`. The evidence records `synthetic_test_accessed=false`.

All four available Stage 2/Stage 3 TRAIN/DEV copies match their compatibility-manifest hashes. Synthetic-test rows were not opened; test counts and hashes are metadata only. Stage 3 TRAIN/DEV are the checkpoint inputs; Stage 2 views are included to assess broader support and coverage.

## Duplicate-generator finding

The GEG `$DELETE` path is labeled `duplicate_word` and is implemented by `_duplicate` in `Grammar-Error-Generator\src\geg\generators.py`. It only duplicates exact, unprefixed/unaffixed members of its 15-word context set; it rejects the first and last word positions. The observed task therefore has no open-class or sentence-boundary duplicate labels by construction. This is a data-support limitation; the audit does not attribute model errors to it without prediction-linked evidence.

| View | Rows | `$DELETE` rows | % all rows | % errorful | Unique token forms | Unique adjacent duplicate bigrams |
|---|---:|---:|---:|---:|---:|---:|
| train_stage2 | 464,800 | 25,497 | 5.4856% | 5.4856% | 15 | 15 |
| train_stage3 | 235,200 | 6,374 | 2.7100% | 5.4854% | 15 | 15 |
| dev_stage2 | 99,600 | 5,458 | 5.4799% | 5.4799% | 15 | 15 |
| dev_stage3 | 50,400 | 1,364 | 2.7063% | 5.4779% | 15 | 15 |

Duplicate-token frequency, position, neighboring context, punctuation context, and target sentence-length counts are in `duplicate_data_duplicate_token_distribution.csv`. Top forms and bigrams are in JSON. The operation surface and source-to-target replay are checked against each row.

### Train-to-DEV duplicate-token coverage

| Audited views | Measure | TRAIN types | DEV types | Shared | DEV type coverage | DEV occurrences seen in TRAIN | DEV occurrence coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| Stage 3 TRAIN → Stage 3 DEV | duplicate token forms | 15 | 15 | 15 | 100.0000% | 1,364/1,364 | 100.0000% |
| Stage 3 TRAIN → Stage 3 DEV | immediate duplicate bigrams | 15 | 15 | 15 | 100.0000% | 1,364/1,364 | 100.0000% |
| Stage 2+3 TRAIN → Stage 2+3 DEV | duplicate token forms | 15 | 15 | 15 | 100.0000% | 6,822/6,822 | 100.0000% |
| Stage 2+3 TRAIN → Stage 2+3 DEV | immediate duplicate bigrams | 15 | 15 | 15 | 100.0000% | 6,822/6,822 | 100.0000% |

Coverage counts casefolded duplicate token forms and immediate doubled-word bigrams only among labeled `$DELETE` rows. It does not measure tokenizer subword coverage or detect untagged natural repetitions.

### End-to-end examples

`duplicate_data_duplicate_examples.csv` contains 20 deterministic Stage 3 TRAIN `$DELETE` examples, SHA-256-ranked by pair ID. Each includes source, target, operation, spans, duplicated surface, context/position, replayed target, and replay/span checks.

### Exact duplicates and split isolation

Text keys are NFC-normalized, whitespace-collapsed, casefolded, then hashed. Pair IDs, clean IDs, source-document IDs, source text, target text, and exact source/target pairs are compared across TRAIN and DEV.

| Key | TRAIN unique | DEV unique | Shared TRAIN/DEV |
|---|---:|---:|---:|
| pair_id | 700,000 | 150,000 | 0 |
| clean_id | 253,219 | 54,268 | 0 |
| source_doc_id | 28,437 | 6,092 | 0 |
| source_text_norm | 671,919 | 144,001 | 8 |
| target_text_norm | 253,219 | 54,268 | 0 |
| pair_text_norm | 671,932 | 144,001 | 0 |

Within-view repeat counts and Stage 2/Stage 3 overlap are in JSON. Repeated clean IDs or source-document IDs inside a split can represent multiple generated examples from the same clean source; they are not equivalent to duplicate training pairs.

### Labels and row verification

The tag registry has 39 tags. All errorful rows were checked for tag/family cardinality, tag-to-family mapping, one-error count, and row contract. Every `$DELETE` row also gets GEG replay/span verification and canonical GEC `align_pair` labels. Row-level GEG tag counts are in `duplicate_data_tag_distribution.csv`; duplicate-row GEC token-label counts are in JSON. Global KEEP/all-token label frequencies were not recomputed.

General alphabetic word-form overlap remains under `lexical_coverage` in JSON. It is separate from the duplicate-token coverage above.

### Provenance and limits

Production manifest and checkpoint hashes are recorded in JSON. Synthetic-test descriptors are metadata-only; no test rows were read. The previous Phase 10 full-data report is documentary evidence only and was not used to infer duplicate-token findings.

`duplicate_data_dev_stress.csv` contains 120 deterministic Stage 3 DEV examples (100 errorful rows across labels plus 20 identity rows), supplied for the separate inference audit.

This audit characterizes tagged data support and integrity. It does not establish that generator restrictions caused a model prediction error. Exact normalized equality checks do not detect paraphrase-level leakage; synthetic-test duplicate rates were not recomputed.

## Identity repetition follow-up

The companion [identity-repeat projection](duplicate_data_identity_repeats.md) finds adjacent repeated cores in 1,046/119,000 Stage 3 TRAIN identity rows and 199/25,500 DEV identity rows. Of these, 225 TRAIN and 37 DEV rows repeat one of the 15 provisional contexts at a generator-eligible position. It finds 13 TRAIN and 5 exact repeated identity sentence texts also used as `$DELETE` gold targets. This is overlapping KEEP/DELETE pattern supervision, not a judgment that the repeat is incorrect.

The companion pass supersedes the first run's alphabetic-span position counters. The saved JSON and distribution CSV now use GEG's whitespace-token positions, matching the generator's first/last-token rule.

## Repository state

HEADs at task entry were Filly `c86f4fd2f6813f675c175e32aa15149a18f50cc0`, Grammar-Error-Generator `bae14dac955a6f22d84c32e2f35d0c6f4eeb69ab`, and Grammar-Error-Correction `c054c64c15d665d13f152bc495bd58ee84b1c1d1`. All three worktrees already had modifications or untracked defense artifacts. The JSON records the audit-time status snapshot; it is not a clean-baseline diff. This audit did not modify datasets, splits, or production code.
