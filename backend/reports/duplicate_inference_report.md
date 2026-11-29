# FILLY duplicate-word inference stress diagnostic

Status: **COMPLETED**. Suite size: **120** (100 new corruptions, 20 identity controls).

This is a deterministic engineering stress test built from clean Stage-3 DEV target text. It does not estimate natural error prevalence or claim final-test performance.

The existing saved synthetic 75-row duplicate benchmark is a separate historical result: its decoded `$DELETE` labels were TP=67, FP=2, FN=8 (P=0.971, R=0.893, F0.5=0.954), with 69/75 exact final texts. It was not rerun here; see [the evaluator findings](duplicate_evaluator_findings.md).

DEV SHA-256: `5a20d0e81c60791f537207635e74d89b1a57c49e371d65d67ab141ab19ef353e`. Checkpoint SHA-256: `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09`. Encoder/tokenizer revision: `acb6b204dfb1afdd7476eae5da234cbcf8899846`. Label vocabulary: 1913 labels, `f9f585732da3bf7a9a8206ebf0a7edfde48068cef3364967795692ca99cf7664`.

Current configured iteration count: **1**. The current one-pass endpoint is P1 from the same forward trace; P1–P5 were explicitly recorded. Model eval and inference mode verified: **True / True**. Runtime `219.55s` over 600 model forwards.

## Pass outcomes across all 120 rows

The exact-match columns split the 100 constructed corruptions by token class and show the 20 identity controls separately. P/R/F0.5 and ERR in this table aggregate all 120 rows, including identity controls.

| Pass | New corruptions exact | Function exact | Content exact | Identity repeats exact | Plain identities exact | P | R | F0.5 | ERR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 23 | 23/50 | 0/50 | 8 | 10 | 0.426 | 0.230 | 0.364 | 0.120 |
| 2 | 23 | 23/50 | 0/50 | 8 | 10 | 0.448 | 0.260 | 0.392 | 0.110 |
| 3 | 26 | 26/50 | 0/50 | 8 | 10 | 0.473 | 0.260 | 0.406 | 0.140 |
| 4 | 26 | 26/50 | 0/50 | 8 | 10 | 0.473 | 0.260 | 0.406 | 0.140 |
| 5 | 26 | 26/50 | 0/50 | 8 | 10 | 0.473 | 0.260 | 0.406 | 0.140 |

## Constructed-corruption edit metrics (100 rows only)

These P/R/F0.5/ERR values exclude the 20 identity controls. P/R/F0.5 use the authoritative source-to-target versus source-to-output edit multiset scorer; ERR is 1 - residual target-relative edits / gold source-relative edits.

| Pass | TP | FP | FN | Gold edits | Residual target edits | P | R | F0.5 | ERR | Exact target |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 23 | 29 | 77 | 100 | 86 | 0.442 | 0.230 | 0.373 | 0.140 | 23/100 |
| 2 | 26 | 30 | 74 | 100 | 87 | 0.464 | 0.260 | 0.401 | 0.130 | 23/100 |
| 3 | 26 | 27 | 74 | 100 | 84 | 0.491 | 0.260 | 0.417 | 0.160 | 26/100 |
| 4 | 26 | 27 | 74 | 100 | 84 | 0.491 | 0.260 | 0.417 | 0.160 | 26/100 |
| 5 | 26 | 27 | 74 | 100 | 84 | 0.491 | 0.260 | 0.417 | 0.160 | 26/100 |

The aggregate P1–P5 case counts and targeted token labels are in the machine-readable facts/predictions. P1 is the active one-pass service behavior; the five-pass run is diagnostic only. Each pass reuses sentence slots segmented from the original input, while the report records how a fresh segmentation would split each output.

## First-subword top-k and decoder gates

Across both copies at each of 100 generated duplicate sites, raw correction argmax selected `$DELETE` for 24/200; `$DELETE` appeared in raw top-5 for 103; KEEP-adjusted argmax selected `$DELETE` for 23; the KEEP bonus suppressed a raw `$DELETE` argmax 1 times; the detection gate blocked it 0 times; the decoded label was `$DELETE` 23 times. Canonical alignment assigns `$DELETE` to 100 of these focus positions; decoded-delete matches there: 20, versus extra `$DELETE` predictions on canonical KEEP positions: 3. Mean source-token subword pieces: 1.26 (distribution {'1': 174, '2': 10, '4': 6, '3': 8, '5': 2}); mean raw P(DELETE)/P(KEEP): 0.1226/0.7334.

The raw margin P(DELETE) - P(KEEP) - 0.2 had mean -0.8108, ranged -1.2000 to 0.7859, and was positive at 23/200 focused positions. This margin is observational and does not capture competing correction labels.
The predictor uses first-subword logits, softmax over correction labels, adds 0.2 to KEEP's score, then forces KEEP when detection error probability is below 0.5. There is no correction-label top-k decoder: top-k is read-only instrumentation from the same forward tensors.

P/R/F0.5 use FILLY's authoritative final-output edit scorer on source, target, and each pass output. ERR is derived as 1 - residual target-relative edits / gold source-relative edits. Exact text matches and scorer counts are separate because either identical copy may be deleted to reach the same string. Each generated case's two adjacent copies carry canonical alignment labels. Identity-repeat controls are corpus rows with adjacent equal tokens; their original communicative intent was not manually verified. The suite does not include hand-written reduplication controls, which would fall outside the pinned DEV-source rule.

Fresh segmentation differed from the initial sentence slots in 0 case-pass outputs across P1 through P5. The production five-pass loop kept the initial slots; [duplicate_inference_facts.json](duplicate_inference_facts.json) records per-pass slot counts.

## Provenance and files

The sealed case-file SHA-256 is recorded in the manifest. Its `selection_rank` field predates the quota-rank audit and holds a candidate-level rank for positive cases; the sidecar records the actual group-and-length quota rank. The audit replay selected the same 100 case IDs and logged one canonical-replay rejection before replacement.

Checkpoint metadata: stage `stage3`, selected_best `True`, run `run`, format 1; encoder `jcblaise/roberta-tagalog-large` revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`, Transformers `5.16.1`. Training source-manifest SHA-256: `5a07eb31e98ce5c8b0630640d78c3a3480e18c8ab100e7bd32d9fdc416b6d772`. Authoritative scorer SHA-256: `0359adb921904a355795702d9a2c74d8d7a1ca00582e644cd3bdb3982e46e8e4`.

Prediction trace post-processing: the initial raw trace SHA-256 was `45a6131f19f15754e2a5383c83e7cadfa3459fe6fdfbe715b338f2e819eeb04e`, preserved byte-for-byte as [duplicate_inference_predictions_raw.jsonl](duplicate_inference_predictions_raw.jsonl). The enriched trace SHA-256 is `da7838a9011481ff96930aa5be30318d56a6ea70b9417cb10a4d0753e9591519`; its only change is 200 derived `topk_focus[].delete_over_keep_bonus_margin` values (P(DELETE) - P(KEEP) - 0.2). Removing that field yields the exact initial trace hash, and all P1-P5 output texts are unchanged; exact-target repairs by pass are 23, 23, 26, 26, 26.

Checkpoint: `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\best.pt` (4031071803 bytes). Predictions SHA-256: `da7838a9011481ff96930aa5be30318d56a6ea70b9417cb10a4d0753e9591519`. Case file: [duplicate_inference_stress_cases.jsonl](duplicate_inference_stress_cases.jsonl). Run facts: [duplicate_inference_facts.json](duplicate_inference_facts.json). Detailed traces: [duplicate_inference_predictions.jsonl](duplicate_inference_predictions.jsonl). Preparation manifest: [duplicate_inference_stress_manifest.json](duplicate_inference_stress_manifest.json). Rejected candidates: [duplicate_inference_rejections.json](duplicate_inference_rejections.json). Selection rank audit: [duplicate_inference_selection_ranks.json](duplicate_inference_selection_ranks.json).

No final-test records were read or inferred. No production inference, normalization, or frontend code was changed.
