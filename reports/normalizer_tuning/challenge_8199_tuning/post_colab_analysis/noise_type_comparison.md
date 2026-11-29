# Noise type comparison

**PRELIMINARY_SYNTHETIC_TUNING.** Every noise type has support 2,733. Metrics use the same common source and target for all branches.

| Branch | Noise type | TP | FP | FN | Precision | Recall | F0.5 | ERR | Exact | Delta F0.5 vs GEC | Delta F0.5 vs current |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GEC-only | Slang | 2,091 | 282 | 3,407 | 88.12% | 38.03% | 69.75% | 37.30% | 0/2,733 (0.00%) | +0.00 pp | +0.52 pp |
| GEC-only | Abbreviation | 2,151 | 277 | 3,352 | 88.59% | 39.09% | 70.69% | 38.45% | 0/2,733 (0.00%) | +0.00 pp | +13.98 pp |
| GEC-only | Spelling variation | 2,147 | 273 | 3,361 | 88.72% | 38.98% | 70.68% | 38.09% | 0/2,733 (0.00%) | +0.00 pp | +11.16 pp |
| Old Norm | Slang | 4,427 | 2,192 | 1,071 | 66.88% | 80.52% | 69.23% | 46.20% | 1,000/2,733 (36.59%) | -0.52 pp | +0.00 pp |
| Old Norm | Abbreviation | 3,439 | 2,766 | 2,064 | 55.42% | 62.49% | 56.71% | 21.82% | 521/2,733 (19.06%) | -13.98 pp | +0.00 pp |
| Old Norm | Spelling variation | 3,749 | 2,747 | 1,759 | 57.71% | 68.06% | 59.52% | 27.67% | 615/2,733 (22.50%) | -11.16 pp | +0.00 pp |
| candidate_current | Slang | 4,427 | 2,192 | 1,071 | 66.88% | 80.52% | 69.23% | 46.20% | 1,000/2,733 (36.59%) | -0.52 pp | +0.00 pp |
| candidate_current | Abbreviation | 3,439 | 2,766 | 2,064 | 55.42% | 62.49% | 56.71% | 21.82% | 521/2,733 (19.06%) | -13.98 pp | +0.00 pp |
| candidate_current | Spelling variation | 3,749 | 2,747 | 1,759 | 57.71% | 68.06% | 59.52% | 27.67% | 615/2,733 (22.50%) | -11.16 pp | +0.00 pp |
| candidate_short_lt3_ed1 | Slang | 4,431 | 2,116 | 1,067 | 67.68% | 80.59% | 69.92% | 47.56% | 1,024/2,733 (37.47%) | +0.17 pp | +0.69 pp |
| candidate_short_lt3_ed1 | Abbreviation | 3,438 | 2,702 | 2,065 | 55.99% | 62.48% | 57.18% | 22.97% | 527/2,733 (19.28%) | -13.51 pp | +0.47 pp |
| candidate_short_lt3_ed1 | Spelling variation | 3,722 | 2,655 | 1,786 | 58.37% | 67.57% | 60.00% | 28.47% | 616/2,733 (22.54%) | -10.68 pp | +0.48 pp |
| candidate_short_gate | Slang | 4,435 | 1,992 | 1,063 | 69.01% | 80.67% | 71.06% | 49.84% | 1,056/2,733 (38.64%) | +1.31 pp | +1.83 pp |
| candidate_short_gate | Abbreviation | 3,305 | 2,528 | 2,198 | 56.66% | 60.06% | 57.31% | 23.46% | 499/2,733 (18.26%) | -13.38 pp | +0.60 pp |
| candidate_short_gate | Spelling variation | 3,262 | 2,463 | 2,246 | 56.98% | 59.22% | 57.41% | 23.40% | 457/2,733 (16.72%) | -13.27 pp | -2.11 pp |
| candidate_short_lt5_ed1 | Slang | 4,451 | 1,521 | 1,047 | 74.53% | 80.96% | 75.73% | 58.58% | 1,257/2,733 (45.99%) | +5.99 pp | +6.51 pp |
| candidate_short_lt5_ed1 | Abbreviation | 3,280 | 1,930 | 2,223 | 62.96% | 59.60% | 62.26% | 33.35% | 582/2,733 (21.30%) | -8.43 pp | +5.55 pp |
| candidate_short_lt5_ed1 | Spelling variation | 3,220 | 1,929 | 2,288 | 62.54% | 58.46% | 61.68% | 32.04% | 527/2,733 (19.28%) | -9.00 pp | +2.15 pp |
