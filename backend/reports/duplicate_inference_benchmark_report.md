# FILLY duplicate-word inference stress diagnostic

Status: **COMPLETED**. Suite size: **2** (2 new corruptions, 0 identity controls).

This is a deterministic engineering stress test built from clean Stage-3 DEV target text. It does not estimate natural error prevalence or claim final-test performance.

DEV SHA-256: `5a20d0e81c60791f537207635e74d89b1a57c49e371d65d67ab141ab19ef353e`. Checkpoint SHA-256: `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09`. Encoder/tokenizer revision: `acb6b204dfb1afdd7476eae5da234cbcf8899846`. Label vocabulary: 1913 labels, `f9f585732da3bf7a9a8206ebf0a7edfde48068cef3364967795692ca99cf7664`.

Current configured iteration count: **1**. The current one-pass endpoint is P1 from the same forward trace; P1–P5 were explicitly recorded. Model eval and inference mode verified: **True / True**. Runtime `5.62s` over 10 model forwards.

## Pass outcomes

| Pass | New corruptions exact | Function exact | Content exact | Identity repeats exact | Plain identities exact | P | R | F0.5 | ERR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 2/2 | 0/0 | — | — | 1.000 | 1.000 | 1.000 | 1.000 |
| 2 | 2 | 2/2 | 0/0 | — | — | 1.000 | 1.000 | 1.000 | 1.000 |
| 3 | 2 | 2/2 | 0/0 | — | — | 1.000 | 1.000 | 1.000 | 1.000 |
| 4 | 2 | 2/2 | 0/0 | — | — | 1.000 | 1.000 | 1.000 | 1.000 |
| 5 | 2 | 2/2 | 0/0 | — | — | 1.000 | 1.000 | 1.000 | 1.000 |

The aggregate P1–P5 case counts and targeted token labels are in the machine-readable facts/predictions. P1 is the active one-pass service behavior; the five-pass run is diagnostic only. Each pass reuses sentence slots segmented from the original input, while the report records how a fresh segmentation would split each output.

## First-subword top-k and decoder gates

Across both copies at each of the 100 generated duplicate sites, raw correction argmax selected `$DELETE` for 2/4; `$DELETE` appeared in raw top-5 for 4; KEEP-adjusted argmax selected `$DELETE` for 2; the detection gate blocked it 0 times; the decoded label was `$DELETE` 2 times. Canonical alignment assigns `$DELETE` to 2 of these focus positions; decoded-delete matches there: 1, versus extra `$DELETE` predictions on canonical KEEP positions: 1. Mean source-token subword pieces at these locations: 1.0.

The predictor uses first-subword logits, softmax over correction labels, adds 0.2 to KEEP's score, then forces KEEP when detection error probability is below 0.5. There is no correction-label top-k decoder: top-k is read-only instrumentation from the same forward tensors.

P/R/F0.5 use FILLY's authoritative final-output edit scorer on source, target, and each pass output. ERR is derived as 1 - residual target-relative edits / gold source-relative edits. Exact text matches and scorer counts are separate because either identical copy may be deleted to reach the same string. Each generated case's two adjacent copies carry canonical alignment labels. Identity-repeat controls are corpus rows with adjacent equal tokens; their original communicative intent was not manually verified. The suite does not include hand-written reduplication controls, which would fall outside the pinned DEV-source rule.

## Provenance and files

Checkpoint: `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\best.pt` (4031071803 bytes). Predictions SHA-256: `95adf08a63a03c7e796b1ff500009a66767814d1a77264f2df6b4c75a6e3d40f`. Case file: [duplicate_inference_stress_cases.jsonl](duplicate_inference_stress_cases.jsonl). Run facts: [duplicate_inference_facts.json](duplicate_inference_facts.json). Detailed traces: [duplicate_inference_predictions.jsonl](duplicate_inference_predictions.jsonl).

No final-test records were read or inferred. No production inference, normalization, or frontend code was changed.
