# Morphology lexicon and KEEP-gate audit

## Data and method

The 18k morphology resource is `backend/normalization/data/base_vocabulary.txt`. It is a line-oriented Python-literal dictionary file, not a CSV. Its rows match the supplied example and are parsed by the existing normalizer builder. The resource is Latin-1 encoded; its SHA-256 (`7c80a1fba3fc7f48adc2ab8a4db14623c2283cf9590c545b720a81b532fc09d0`) matches `backend/artifacts/normalizer/metadata.json`. The related archive provenance is pinned there.

The comparison used only the evaluator's deterministic 78-row validation split after excluding exact/source overlaps with the 303 training pairs, plus the separate Tagalog stemmer valid-word list. All candidate variants ran through the production `normalize_text()` path, including curated phrase priority, URL/email protection, digit/underscore guards, punctuation token boundaries, and exact surface preservation. A separate script implements and verifies the prior length-gate replay against the new production option. No mock-defense or TEST_v2 row was read, and no GEC inference was run.

Reproduction:

```powershell
python reports/normalizer_tuning/worker_c_lexicon_gate_experiments.py
python reports/normalizer_tuning/worker_c_length_gate_experiments.py
```

The first command writes `worker_c_lexicon_gate_results.csv` and `worker_c_lexicon_resource_audit.json`. The second writes `worker_c_length_gate_results.csv` and asserts that each setting matches the normalizer's production text path.

## Resource coverage and quality

The morphology file has 18,202 rows, 18,078 unique exact surfaces, and 18,029 case-insensitive/lowercase forms. There are 124 exact duplicate rows and 173 duplicate rows after case folding across 154 repeated forms. It contains 674 capitalized rows, 937 rows with punctuation (934 unique punctuated forms), and no multiword surface entries.

Every row has a root. The resource contains 7,189 unique roots; 14,123 rows have a surface form that differs from its root. Prefix, repeat, infix, suffix, `dup#1`, or `dup#2` is populated on 14,451 rows. The resource therefore contains many attested inflected/reduplicated forms and is not merely a root list.

All 18,029 normalized lexicon forms already occur in the 18,077-entry runtime candidate vocabulary. The runtime vocabulary has only 48 forms beyond this resource, added from the normalizer training targets. Exact membership already protects ordinary automatic tokens because `_normalize_automatic()` returns before generating candidates when the input is in the vocabulary. A new KEEP gate on plain automatic tokens therefore has no effect; the main gaps are curated direct mappings, surface forms split by punctuation before membership is checked, and noisy forms that also happen to be attested.

On the 78 validation pairs, 61 of 81 whitespace-separated gold target tokens are in the lexicon (75.31%), and all target tokens are covered for 58/78 rows. Two of the 77 nonidentity noisy sources are also present: `sya` → `siya` and `ung` → `yung`. This demonstrates the lexicon's recall ceiling: membership is a strong preservation signal for many forms, but it cannot certify a token as clean in this task's normalization distribution. Both inputs are currently already left unchanged by the normalizer's vocabulary check.

## DEV variants on the production text path

| Variant | TP | FP | FN | Precision | Recall | F0.5 | Exact | Normalizer exact ERR | Valid-list changes / preserved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Current normalizer | 35 | 6 | 42 | 85.37% | 45.45% | 0.7261 | 35/78 | 44.16% | 486 / 6,074; 92.00% |
| Lexicon KEEP | 35 | 6 | 42 | 85.37% | 45.45% | 0.7261 | 35/78 | 44.16% | 475 / 6,074; 92.18% |
| Lexicon KEEP + candidate validation | 34 | 6 | 43 | 85.00% | 44.16% | 0.7173 | 34/78 | 42.86% | 459 / 6,074; 92.44% |
| Lexicon KEEP + strong evidence | 27 | 2 | 50 | 93.10% | 35.06% | 0.6995 | 27/78 | 33.77% | 215 / 6,074; 96.46% |
| Length gate: DLD 2 only at token length ≥4 | 35 | 4 | 42 | 89.74% | 45.45% | 0.7511 | 35/78 | 44.16% | 482 / 6,074; 92.06% |

Lexicon KEEP protects exact attested punctuated surface forms before token splitting, and exact known inputs take KEEP priority over curated direct rules. It leaves all 78 DEV predictions unchanged from baseline and only changes 11 valid-list outputs. This small preservation gain is consistent with automatic token membership already being a KEEP gate.

Candidate validation requires every output token to occur in the base lexicon. It loses one correct DEV normalization without reducing any DEV false positives. The missed target is absent from the base list, which is expected given the 75.31% target-token coverage. Strong evidence additionally requires a unique nearest automatic candidate at DLD ≤1; this reduces FP by four but loses eight TP, so F0.5 declines. It is too conservative for the stated recall-preservation objective.

The short-token length gate is the best of these normalizer-only DEV variants. It reduces FP from six to four without losing a correct change. Its measured valid-list preservation gain is small: four fewer changes than the current text path. This is a candidate for end-to-end development validation, not proof of common-source GEC improvement.

The exact ERR shown above is normalizer-only string error reduction against the raw DEV inputs: `(raw source-target mismatches - normalized output-target mismatches) / raw source-target mismatches`. It is not the thesis's end-to-end GEC ERR. The single identity pair is changed by every variant (1 unnecessary change out of 1 identity row), so the split cannot reliably estimate preservation on already-correct inputs. Sentence exact and canonical end-to-end ERR were not measured because no GEC inference was run.

## Answers to the lexicon hypothesis

The current normalizer has a partial “should this token change?” gate. Automatic single-word tokens already in the generated vocabulary are kept before candidate generation; unknown tokens can still be changed on DLD alone, and curated whole-form rules are applied directly without that automatic KEEP check. Punctuated clean surface forms can also be split before the vocabulary check.

The lexicon is useful as a deterministic KEEP signal for attested forms, including many inflections, proper-name forms, and punctuated spellings. It does not cover every clean DEV target and includes two noisy DEV inputs. Since it is already contained in runtime vocabulary, applying it only to the automatic path adds no coverage. Protecting curated forms and punctuated surfaces improved valid-list preservation slightly but did not improve the 78-pair score. Requiring candidate membership lost recall, while the stricter DLD ≤1 gate gave up too many true corrections.

Among measured normalizer-only DEV configurations, the length-four DLD gate has the best F0.5 (0.7511). This is not a measured DEV common-source pipeline F0.5: the Stage 3 model was not run. No category-specific conclusions are available because the archive validation split has no slang/abbreviation/spelling labels.

Morphology fields could later support a deterministic plausibility check for unseen forms by checking whether an attested root and recognized affix/reduplication pattern compose into a well-formed surface form. The current file does not itself define a complete productive morphology grammar, so generating or accepting unseen forms from these fields would need separate validation. No morphology generation was implemented.

## Implementation state

The short-token gate is now available as opt-in `minimum_token_length_for_dld2` on `FilipinoNormalizer` and `get_normalizer()`, and as `NORMALIZER_MINIMUM_TOKEN_LENGTH_FOR_DLD2` in application settings. The default is `None`, which preserves existing behavior until the full frozen Stage 3 DEV evaluation is available. Lexicon-gating variants remain experiments only; no lexicon resources or candidate rules were changed.
