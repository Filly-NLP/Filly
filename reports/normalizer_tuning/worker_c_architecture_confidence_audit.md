# Architecture and confidence audit

## Scope and method

This audit used only the evaluator's 78-row deterministic validation split and its separate Tagalog stemmer valid-word list. The evaluator excludes exact/source overlaps with the 303 training pairs, verifies the source archive checksum, and assigns the archive's reserved 20% split by SHA-256 ranking (seed 42). No mock-defense row, final TEST_v2 row, GEC inference, or production source edit was used.

For the bounded sweep, I called `evaluate_normalizer.evaluate(split="validation", max_edit_distance=d, include_runtime=False)` for `d = 0, 1, 2, 3, 4`. It reports changed-word precision and recall; I additionally calculated F0.5 from those reported values using `(1.25 * P * R) / (0.25 * P + R)`. The pair-level quantities below use TP = correct normalization changes, FP = changed outputs that do not equal the gold target (including the one identity pair when changed), and FN = normalization-needed pairs that were not corrected exactly. The valid-word change rate is changed words divided by 6,074 valid-list words after excluding eight training-source overlaps.

I also simulated a candidate-ambiguity gate without changing the implementation. Candidates retain the runtime vocabulary filter and are ranked by DLD. For a required DLD gap `g`, the selected candidate is applied only if its distance is at most `d` and the next distinct candidate is at least `g` distance units farther away. `g=0` replays the current stable tie behavior; `g=1` abstains on a tie at the best distance; `g=2` also abstains when the next candidate is only one distance unit worse. Curated mappings retain their current direct-match behavior in all these simulations.

The reproducible output is `worker_c_threshold_results.csv`. The existing normalizer evaluator is `backend/scripts/evaluate_normalizer.py`; the relevant DEV split logic is `deterministic_validation_test_split()` and the standard metrics are `compute_pair_metrics()` and `evaluate_valid_words()`.

## Threshold findings

| Maximum DLD | TP | FP | FN | Precision | Recall | F0.5 | Exact | Valid-list changes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 77 | undefined | 0.00% | undefined | 1/78 | 3/6,074 |
| 1 | 28 | 2 | 49 | 93.33% | 36.36% | 0.7107 | 28/78 | 242/6,074 (3.98%) |
| 2 (current) | 36 | 8 | 41 | 81.82% | 46.75% | 0.7115 | 36/78 | 441/6,074 (7.26%) |
| 3 | 37 | 13 | 40 | 74.00% | 48.05% | 0.6679 | 37/78 | 678/6,074 (11.16%) |
| 4 | 37 | 16 | 40 | 69.81% | 48.05% | 0.6401 | 37/78 | 901/6,074 (14.83%) |

Increasing the edit-distance limit from two to three or four adds no more than one correct validation pair while increasing wrong changes and valid-list changes substantially. Those settings are unsupported. Distance one has nearly the same word-pair F0.5 as the current threshold (0.7107 versus 0.7115), improves precision by 11.52 percentage points, and changes 199 fewer valid-list entries (45.1% fewer). It also loses eight correct normalizations, reducing recall by 10.39 points. That makes distance one a plausible conservative candidate for an end-to-end DEV check, not a selected production configuration.

The `d=0` result is not a clean “normalizer off” baseline: the 97 curated mappings bypass the automatic distance threshold. The three changed entries in the valid-word list were `yosi` → `sigarilyo` (source 0163), `langya` → `walang hiya` (0153), and `dedma` → `patay malisya` (0566). These are slang expansions, so their presence in the valid Tagalog word list does not prove they are wrong; it does show that valid-word change rate is only a preservation diagnostic, not a semantic false-positive label.

## Candidate-gap findings

At current maximum DLD two, requiring a unique nearest candidate (`g=1`) changes 380 instead of 441 valid-list entries, but on the 78 validation pairs it reduces TP from 36 to 34 and FP from 8 to 7. F0.5 falls from 0.7115 to 0.7054, and recall falls 2.60 points. A two-unit gap (`g=2`) is too restrictive: F0.5 falls to 0.6215 and recall to 28.57%.

This gap tests ambiguity among generated replacements; it does not compare the best replacement against a calibrated KEEP score. The one-unit gap is not justified as the preferred candidate by the stated F0.5-first tie-break, although it is a possible conservative ablation if the team prioritizes valid-form preservation and verifies end-to-end behavior. The current rule probabilities are only used to prune candidates, so treating their products as a confidence probability or KEEP margin would need its own development validation and calibration.

## Production `normalize_text()` path follow-up

The earlier threshold and candidate-gap tables above use the evaluator's standalone `normalize_word()` API. The requested length-gate follow-up was rerun through a faithful simulation of production `normalize_text()`, including curated phrase matching, URL/email protection, Unicode token boundaries, digit/underscore adjacency protection, original offsets, and one-pass reverse-order edits. At minimum length two, the simulator's outputs exactly matched the current production service on all validation and valid-word inputs. The reproducible runner is `reports/normalizer_tuning/worker_c_length_gate_experiments.py`; it writes `worker_c_length_gate_results.csv`. That CSV keeps both `normalize_text()` and `normalize_word()` metrics so the API difference remains visible.

On the same 78 validation rows, the actual text path changes the baseline from the word API's TP/FP/FN 36/8/41 to 35/6/42. Precision/recall/F0.5 are 85.37%/45.45%/0.7261, and exact is 35/78. The three API disagreements are `0n` (`normalize_word` suggests `oo`, while `normalize_text` keeps it), `ma2naw` (`matunaw` versus keep), and `ngay0n` (`ngayo` versus keep). The text tokenizer's digit-adjacency guard protects those mixed digit forms.

The valid-word set also differs: `normalize_word()` and `normalize_text()` produced different outputs for 47 of the 6,074 non-training-overlap words. Many contain hyphens, which the sentence path splits and normalizes piece by piece; examples include `e-mail` → `e-maga` and `taus-puso` → `ta-puso`. This is an architecture-level preservation risk that a standalone word evaluator does not expose.

| Text-path gate | TP | FP | FN | Precision | Recall | F0.5 | Exact | Valid-word changes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Current DLD 2 | 35 | 6 | 42 | 85.37% | 45.45% | 0.7261 | 35/78 | 486/6,074 (8.00%) |
| DLD 2 only at length ≥3 | 35 | 6 | 42 | 85.37% | 45.45% | 0.7261 | 35/78 | 485/6,074 (7.98%) |
| DLD 2 only at length ≥4 | 35 | 4 | 42 | 89.74% | 45.45% | 0.7511 | 35/78 | 482/6,074 (7.94%) |
| DLD 2 only at length ≥5 | 33 | 3 | 44 | 91.67% | 42.86% | 0.7466 | 33/78 | 390/6,074 (6.42%) |
| DLD 2 only at length ≥6 | 31 | 2 | 46 | 93.94% | 40.26% | 0.7416 | 31/78 | 355/6,074 (5.84%) |
| DLD 2 only at length ≥7 | 30 | 2 | 47 | 93.75% | 38.96% | 0.7317 | 30/78 | 288/6,074 (4.74%) |

The length-four gate is the best F0.5 among the tested text-path gates. It blocks two incorrect short-token edits and no correct edits in this DEV split, reducing observed FP from six to four (33.3%) while preserving all 35 true corrections. The two blocked replacements are `ntn` → `ta` and `yng` → `yan`; the standalone word API also counted `0n` as a blocked error, but the real text path already protects it. Valid-word preservation improves only slightly at length four (four fewer changes). More restrictive minimum lengths reduce more valid-word changes but also lose correct validation changes and score lower F0.5.

## Architecture diagnosis and recommendation

The only production confidence control is maximum DLD. A vocabulary hit is protected, but curated mappings apply unconditionally and an unknown proper noun, English item, valid alternate spelling, or context-sensitive abbreviation can still be replaced when a candidate survives. The normalizer assigns `confidence=0.0` to edits and does not use context, token frequency, a calibrated candidate margin, or an explicit KEEP hypothesis. Candidate weights influence pruning, while candidate choice uses DLD and stable insertion-order tie resolution. The curated ambiguity table is diagnostic; ambiguous forms can fall through to automatic normalization.

The leading normalizer-only candidate is maximum DLD two for tokens of length at least four and maximum DLD one for shorter tokens, subject to a frozen Stage 3 end-to-end DEV evaluation. On actual `normalize_text()` outputs, it improves validation F0.5 from 0.7261 to 0.7511, raises precision by 4.38 points, and preserves observed recall, while the valid-word change rate moves only from 8.00% to 7.94%. This result comes from two short-token cases in a 78-row split, so it is not a reliable generalization estimate. Do not claim improvement in common-source pipeline F0.5, ERR, or sentence exact: those metrics were not measured because no GEC inference was run. No category-specific threshold is supported here because this validation split has no category labels (`category_metrics` is empty).

## Limitations

The 78-pair split is small and contains only one identity pair, so it cannot reliably estimate false-positive behavior on already-correct inputs. The archive's pair metric is not end-to-end GEC scoring. The 6,074 valid-word denominator is much larger but treats slang expansions as changes, not adjudicated errors; tokenization also creates extra changes for hyphenated words in the production text path. The results support a bounded candidate for the next development step, not a final tuned configuration. No checkpoint was loaded and no model inference was run.
