# Local candidate generation summary

Status: `LOCAL_CANDIDATE_INPUTS_FROZEN`.
Metrics in this report describe normalizer-only behavior. No GEC inference or pipeline F0.5 was run locally.
The 8,199-row synthetic challenge is a tuning set; any later model metrics must be labeled `PRELIMINARY_SYNTHETIC_TUNING`.

Prepared input SHA-256: `29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f` (expected `29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f`).
Challenge source SHA-256 recorded from its existing manifest: `c9b984f0e986907a6dc0c993a75bc28a2f63238a18d2fcae68416ffc8330ce91`.
Definitive Stage 3 checkpoint verified: `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`.
Candidate artifact: `candidate_normalizer_inputs.parquet`, 32,796 long-form rows, 4 candidates, SHA-256 `99a92c4a1199ed496cda7559c0e5f9adaaf2ac460cd576a9cf17d1bc26b147db`.
Sample ID order hash: `7195292eede4be96a0463961bb904ceb47d0affe0afeb734fa873509443f7581`.

## Candidates and local diagnostics

| Candidate | Configuration | Changed sentences | Changed tokens | Runtime normalizer sentence deltas | Runtime normalizer token deltas |
|---|---|---:|---:|---:|---:|
| `candidate_current` | `{"max_edit_distance":2,"minimum_token_length_for_dld2":null,"use_curated_mappings":true}` | 6912 | 11868 | 0 | 0 |
| `candidate_short_lt3_ed1` | `{"max_edit_distance":2,"minimum_token_length_for_dld2":3,"use_curated_mappings":true}` | 6860 | 11605 | 249 | 263 |
| `candidate_short_gate` | `{"max_edit_distance":2,"minimum_token_length_for_dld2":4,"use_curated_mappings":true}` | 6480 | 10534 | 1226 | 1338 |
| `candidate_short_lt5_ed1` | `{"max_edit_distance":2,"minimum_token_length_for_dld2":5,"use_curated_mappings":true}` | 6106 | 8798 | 2450 | 3077 |

## Short-token diagnosis

| Candidate | Length | Automatic normalization attempts | Accepted automatic changes | Blocked automatic changes / abstentions | Curated mapping tokens |
|---|---:|---:|---:|---:|---:|
| `candidate_current` | 1 | 0 | 0 | 0 | 0 |
| `candidate_current` | 2 | 3054 | 1716 | 0 | 0 |
| `candidate_current` | 3 | 5589 | 2633 | 0 | 0 |
| `candidate_current` | 4 | 8219 | 2753 | 0 | 194 |
| `candidate_current` | 5+ | 34510 | 2303 | 0 | 2269 |
| `candidate_short_lt3_ed1` | 1 | 0 | 0 | 0 | 0 |
| `candidate_short_lt3_ed1` | 2 | 3054 | 1453 | 263 | 0 |
| `candidate_short_lt3_ed1` | 3 | 5589 | 2633 | 0 | 0 |
| `candidate_short_lt3_ed1` | 4 | 8219 | 2753 | 0 | 194 |
| `candidate_short_lt3_ed1` | 5+ | 34510 | 2303 | 0 | 2269 |
| `candidate_short_gate` | 1 | 0 | 0 | 0 | 0 |
| `candidate_short_gate` | 2 | 3054 | 1453 | 263 | 0 |
| `candidate_short_gate` | 3 | 5589 | 1562 | 1071 | 0 |
| `candidate_short_gate` | 4 | 8219 | 2753 | 0 | 194 |
| `candidate_short_gate` | 5+ | 34510 | 2303 | 0 | 2269 |
| `candidate_short_lt5_ed1` | 1 | 0 | 0 | 0 | 0 |
| `candidate_short_lt5_ed1` | 2 | 3054 | 1453 | 263 | 0 |
| `candidate_short_lt5_ed1` | 3 | 5589 | 1562 | 1071 | 0 |
| `candidate_short_lt5_ed1` | 4 | 8219 | 1017 | 1736 | 194 |
| `candidate_short_lt5_ed1` | 5+ | 34510 | 2303 | 0 | 2269 |

## Normalizer-only scoring

These are normalizer-only edit metrics, scored with FILLY's canonical final-output scorer from `non_normalized_input` to the reference-only `normalized_reference`. They do not use `grammar_target` and are not pipeline GEC metrics.

| Candidate | Noise type | TP | FP | FN | Precision | Recall | F0.5 | ERR (%) | Exact rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `candidate_current` | Overall | 5261 | 6879 | 2938 | 0.4334 | 0.6417 | 0.4635 | -12.87 | 0.3361 |
| `candidate_short_lt3_ed1` | Overall | 5233 | 6647 | 2966 | 0.4405 | 0.6382 | 0.4696 | -10.64 | 0.3417 |
| `candidate_short_gate` | Overall | 4642 | 6166 | 3557 | 0.4295 | 0.5662 | 0.4513 | -12.31 | 0.3177 |
| `candidate_short_lt5_ed1` | Overall | 4552 | 4579 | 3647 | 0.4985 | 0.5552 | 0.5089 | 5.65 | 0.3697 |

Blocked automatic transformation examples are in `candidate_normalizer_change_examples.csv` (600 rows; capped at 100 per candidate and token-length bin).
Curated whole-form mappings remain enabled for every candidate. The short-token gate applies only to automatic N-gram/DLD corrections.
`normalized_reference`, expected GEC tags, and gold edits are retained for analysis only. The candidate model input is `candidate_normalizer_output`; scoring source remains `non_normalized_input`.

## Output files

- `candidate_normalizer_inputs.parquet` — long-form frozen candidate inputs.
- `candidate_normalizer_manifest.json` — candidate configurations, source and artifact hashes, row-order hash, and output hashes.
- `candidate_normalizer_change_counts.csv` — changes by candidate, noise type, and token length, including deltas against the historical runtime normalizer output.
- `candidate_token_length_summary.csv` — attempts, accepted automatic changes, blocked changes, and curated changes for lengths 1, 2, 3, 4, and 5+.
- `candidate_normalizer_change_examples.csv` — examples where a short-token candidate blocked an automatic transformation.
- `candidate_normalizer_only_metrics.csv` — normalizer-only common-source metrics against `normalized_reference`; not a GEC pipeline score.
