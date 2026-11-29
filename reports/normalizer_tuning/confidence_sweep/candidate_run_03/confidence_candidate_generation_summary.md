# Frozen confidence candidate inputs

Status: `LOCAL_CANDIDATE_INPUTS_FROZEN`.
All measurements use the 8,199-row `PRELIMINARY_SYNTHETIC_TUNING` set. No Stage 3 inference ran locally.
The margin is candidate-distance separation, not a calibrated probability or explicit estimate of KEEP utility.
Curated whole-form mappings bypass the automatic confidence gate. No new spelling or abbreviation mappings were added.

Candidate artifact: `candidate_normalizer_inputs.parquet`, 32796 rows, SHA-256 `b4e272fc43553f8d2e8588f5979ad9919a66cf3bbf72c30b653ea626dea44ccb`.
Anchor reproduction: 8199/8199, zero mismatches.

| Candidate | Minimum margin | Complexity | Accepted auto corrections | Confidence abstentions | Changed sentences | Changed tokens |
|---|---:|---:|---:|---:|---:|---:|
| `candidate_anchor_short_lt5_ed1` | anchor | 0 | 6335 | 0 | 6106 | 8798 |
| `candidate_confidence_weak` | 1 | 1 | 5192 | 1143 | 5497 | 7655 |
| `candidate_confidence_moderate` | 2 | 2 | 3077 | 3258 | 4431 | 5540 |
| `candidate_confidence_strong` | 3 | 3 | 2382 | 3953 | 4051 | 4845 |

Confidence logic: curated mapping first; then the validated short-token/DLD gate; then abstain only when a runner-up exists and `runner_up_dld - best_dld < minimum_margin`. A single surviving candidate has no runner-up and is retained if prior gates allow it. DLD ties are abstained at margin >= 1.
The confidence threshold sweep was prefigured from the observed anchor-margin buckets in `diagnostic_manifest.json`; it remains tuning-set analysis.
