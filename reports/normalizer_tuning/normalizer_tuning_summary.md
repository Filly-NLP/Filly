# Normalizer tuning: provisional DEV candidate

The production default remains unchanged. The opt-in setting `NORMALIZER_MINIMUM_TOKEN_LENGTH_FOR_DLD2=4` limits automatic corrections of tokens shorter than four characters to edit distance one; curated whole-form rules remain unchanged. It is a candidate for end-to-end validation, not an established pipeline improvement.

The existing 78-row held-out normalizer validation partition was evaluated through `normalize_text`, the production text path. A wrong replacement counts as both a false positive and a missed gold correction. These are word-pair results, not common-source GEC edit metrics:

| Configuration | TP | FP | FN | Precision | Recall | F0.5 | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 35 | 6 | 42 | 85.37% | 45.45% | 72.61% | 35/78 |
| Short-token gate | 35 | 4 | 42 | 89.74% | 45.45% | 75.11% | 35/78 |

The candidate changes 482 of 6,074 separate valid-word diagnostic entries, compared with 486 for the baseline. These diagnostics are not representative sentence-level false-positive rates. The validation data have no reliable noise-category labels and only one identity pair. See `worker_c_lexicon_gate_audit.md`, `worker_c_length_gate_results.csv`, and `independent_lexicon_gate_review.md` for the experimental details and limitations.

The 18,029-form morphological surface lexicon is already included in the runtime vocabulary. Known vocabulary words are protected by the automatic path, although curated mappings are applied first. Lexicon-only KEEP gives identical scores on these 78 inputs; strict base-lexicon candidate validation loses one correct normalization. Lexicon-wide gates can also suppress curated slang rules. Absence from this lexicon does not establish that a word is incorrect.

The verified Stage 3 checkpoint ran locally on CPU. The observed 24-form timing implies approximately 4.91 hours for the 75,355 unique baseline development forms alone; this extrapolation excludes setup and scoring and is not a measured full run. The Stage 3 DEV_v2 data were used to select the checkpoint and are not an independent test set. End-to-end baseline and candidate metrics, ERR, confidence intervals, and challenge validation are pending. No candidate was chosen using the 8,199 challenge targets.
