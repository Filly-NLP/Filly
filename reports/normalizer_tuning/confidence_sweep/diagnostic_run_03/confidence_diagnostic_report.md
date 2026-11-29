# Confidence feature diagnostic

`PRELIMINARY_SYNTHETIC_TUNING`. This is a tuning-set diagnostic, not independent validation.
Candidate distances describe separation among surviving vocabulary-valid candidates; they are not calibrated probabilities or KEEP scores.
Stage 3 associations below are sentence-level co-occurrences and do not establish token-level causality.

Prepared challenge SHA-256: `29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f`.
Anchor replay: 8199/8199; mismatches: 0.

## Observed anchor distribution

| Item | Count |
|---|---:|
| Automatic token attempts | 218345 |
| Anchor accepted automatic corrections | 6335 |
| Tied best candidates | 4600 |
| Single candidate | 12420 |
| No-best / zero-candidate attempts | 194060 |
| No vocabulary-valid candidate | 27087 |
| Curated mapping matches, including identity outputs | 2463 |

### Margin thresholds projected from currently accepted anchor corrections

| Minimum DLD margin | Additional abstentions | Retained corrections |
|---:|---:|---:|
| 1 | 1143 | 5192 |
| 2 | 3258 | 3077 |
| 3 | 3953 | 2382 |

Full per-token features and sentence-level associations are recorded in the CSV outputs.
