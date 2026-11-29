# Independent Lexicon Gate Review

Date: 2026-11-23
Scope: read-only resource and development-path audit. No challenge rows, TEST_v2 rows, checkpoint bytes, or final normalizer implementation changes were used.

## Resource lineage and shape

The resource is `backend/normalization/data/base_vocabulary.txt`. Its rows parse as records from `efficient-spelling-normalization-filipino-main/TagalogStemmerPython/output/with_info.txt` in the pinned spelling-normalization archive. The archive SHA-256 matches the pinned `f001e49b9e7854925068774f0c600e1a83b9d00dc895a49377e648041e494b7c`. The upstream member SHA-256 is `8832b8c7d54c026a85af104c0f3b78af5a3345d09f7225e34d650d54d2ed809b`; the local CRLF-line-ending-converted file hash is `7c80a1fba3fc7f48adc2ab8a4db14623c2283cf9590c545b720a81b532fc09d0`. The 18,202 parsed records are identical in order and values; the byte difference is only line endings: the archive uses LF and the local file uses CRLF.

Resource counts: 18,202 rows; 18,029 unique casefolded surface forms; 124 exact duplicate rows and 173 duplicate rows after casefolding; 674 rows with non-lowercase spelling; 937 punctuation-bearing forms; zero multiword forms; 14,451 rows with at least one morphology annotation; 18,202 nonempty root fields and 7,189 distinct roots. The resource contains inflected surface forms alongside roots; it is not merely a root list.

## Relationship to current normalizer gates

All 18,029 casefolded base forms are already in `FilipinoNormalizer.vocabulary`. The current normalizer vocabulary contains 18,077 forms total, adding 48 target forms learned from `train_pairs.csv`. `_normalize_automatic()` returns immediately when the source is in that vocabulary, before candidate generation or ranking. Therefore an exact base-lexicon KEEP check is redundant on the automatic path. Candidate components are already filtered against the same larger vocabulary; requiring base-lexicon membership is a narrower candidate filter, not a new clean-word gate.

The curated path is separate and takes priority. It has 97 accepted direct slang mappings, and the current text runtime changes all 97. Two source forms also occur in the base lexicon: `langya` and `yosi`; a lexicon KEEP check before curated matching would suppress those 2 mappings. Requiring curated targets to be wholly present in the base lexicon would reject another 23 mappings, so source KEEP plus target validation would suppress 25/97 (25.8%) of direct slang edits. A gate inside the automatic path suppresses none of these. Preserve curated matching priority and measure any lexicon-based loss on slang before adopting it.

## Coverage on the fixed normalizer DEV split

This audit used the evaluator's 78-row deterministic validation split only; the separate 20-row reserve was not opened. Two of 78 gold-noisy inputs are present in the base lexicon (2.56%); 61 of 81 gold target tokens are present (75.31%). The lexicon therefore gives a useful positive validity signal, but it is not a canonical-normalization lexicon: it includes two inputs whose DEV references require normalization, and it omits about one quarter of target-token occurrences.

The current normalizer-only evaluator calls `normalize_word()`. Comparing that API with the production `normalize_text()` path on the same DEV strings finds three different predictions, all because production skips letter sequences attached to digits: `0n`, `ma2naw`, and `ngay0n`. Candidate metrics below use `normalize_text()` with its production token boundaries and the proposed gate applied only to its automatic-candidate method.

## Normalizer-only text-path variants

Counts use TP = exact target changes, FP = other changed outputs (including changed identity items), and FN = normalization-needed inputs left incorrect. F0.5 uses the precision-weighted formula. These are word-pair DEV results; they are not common-source end-to-end GEC metrics and have no noise-category breakdown.

| Variant | TP | FP | FN | Precision | Recall | F0.5 | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current production text path | 35 | 6 | 42 | 0.8537 | 0.4545 | 0.7261 | 35/78 |
| Exact lexicon KEEP, automatic path | 35 | 6 | 42 | 0.8537 | 0.4545 | 0.7261 | 35/78 |
| KEEP + require candidate in base lexicon | 34 | 6 | 43 | 0.8500 | 0.4416 | 0.7173 | 34/78 |
| KEEP + candidate in lexicon + unique nearest candidate at DLD <= 1 | 27 | 2 | 50 | 0.9310 | 0.3506 | 0.6995 | 27/78 |
| Length gate: DLD <= 1 below length 4, otherwise current DLD <= 2 | 35 | 4 | 42 | 0.8974 | 0.4545 | 0.7511 | 35/78 |

The alphabetic exact KEEP gate changes no DEV predictions because the automatic path already keeps every base-lexicon form. Protecting punctuated lexicon entries before the text tokenizer splits them is a separate surface gate; it changes 11 valid-list outputs but no DEV pair prediction. Strict candidate validation removes one correct change (`ppbayaan` to `papabayaan`) and removes no false positives, so its F0.5 falls. The unique-candidate DLD <= 1 evidence gate lowers FP by four but loses eight TP; its F0.5 is below current and the length-gate candidate. On this small normalizer-only split, the length gate is the best of the tested variants by F0.5, with two fewer FP and no TP loss. This does not establish a common-source pipeline improvement.

On the separate 6,074-word valid-word diagnostic list, production `normalize_text()` changes 486 entries under current settings, 475 under the exact surface KEEP policy, 459 under strict candidate validation, 215 under unique-candidate DLD <= 1, and 482 under the length gate. The surface policy preserves 11 additional entries because the tokenizer otherwise splits attested hyphenated or punctuated forms. The strict candidate and strong-evidence policies also suppress curated slang, so their preservation counts cannot be attributed only to automatic corrections. These are diagnostics, not adjudicated false-positive rates.

## Review answers and limits

1. The system has no calibrated confidence or candidate-vs-KEEP comparison for unknown automatic candidates. Known vocabulary forms already have a hard KEEP rule.
2. It does not generate candidates for tokenizable exact forms in its normalizer vocabulary. The 18k base resource is included in that vocabulary. Punctuated surface forms can still be split and edited by `normalize_text()` unless an exact surface span is protected. Curated mappings bypass the automatic KEEP gate.
3. Lexicon membership is useful as a positive signal, but the resource is incomplete for DEV targets and includes some gold-noisy inputs; base-only candidate validation is too strict on the observed DEV set.
4. No variant has yet been evaluated with the frozen GEC on a common-source development set. Among normalizer-only production-text-path tests, the length-4 gate has the highest F0.5 (0.7511).
5. The length gate reduces normalizer-only FP from 6 to 4 with no TP or recall loss on this DEV split. Alphabetic lexicon KEEP and candidate validation reduce no FP. Unique-candidate DLD <= 1 reduces four FP but loses eight TP. The punctuated-surface KEEP policy changes no DEV pair metric. The one identity false positive (`mglaho` to `maglaho`) remains because its source is absent from the lexicon.
6. The lexicon gates do not outperform the length-gate candidate on DEV F0.5. Strict candidate validation and unique-candidate DLD <= 1 underperform current normalizer-only F0.5; the length gate improves it. The punctuated-surface policy improves only the separate unchanged-word diagnostic on this split.

The validation set has only 78 pairs and one identity pair, contains no slang/abbreviation/spelling labels, and evaluates word-level normalization. The Stage3 DEV_v2 set was used for checkpoint selection; any end-to-end scoring on it must be labeled development/selection-set evidence. No category-specific or final evaluation claim follows from this audit.
