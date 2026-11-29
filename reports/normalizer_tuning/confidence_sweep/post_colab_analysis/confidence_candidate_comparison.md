# Independently reproduced confidence candidate comparison

**PRELIMINARY_SYNTHETIC_TUNING.** The 8,199-row challenge selected these configurations; treat all metrics as tuning-set results.

Scores use source `non_normalized_input`, final Stage 3 prediction, and target `grammar_target`, calculated with the frozen canonical FILLY edit scorer.

| Rank | Branch | Support | TP | FP | FN | Precision | Recall | F0.5 | E_before | E_after | ERR | Exact |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | candidate_confidence_strong | 8199 | 9405 | 2738 | 7104 | 77.4520% | 56.9689% | 72.2561% | 16509 | 9019 | 45.3692% | 1943/8199 (23.6980%) |
| 2 | GEC-only | 8199 | 6389 | 832 | 10120 | 88.4781% | 38.7001% | 70.3743% | 16509 | 10244 | 37.9490% | 0/8199 (0.0000%) |
| 3 | candidate_confidence_moderate | 8199 | 9548 | 3376 | 6961 | 73.8781% | 57.8351% | 69.9949% | 16509 | 9450 | 42.7585% | 1930/8199 (23.5395%) |
| 4 | candidate_confidence_weak | 8199 | 10374 | 4807 | 6135 | 68.3354% | 62.8385% | 67.1604% | 16509 | 9934 | 39.8268% | 2161/8199 (26.3569%) |
| 5 | candidate_anchor_short_lt5_ed1 | 8199 | 10951 | 5380 | 5558 | 67.0565% | 66.3335% | 66.9107% | 16509 | 9688 | 41.3169% | 2366/8199 (28.8572%) |
| 6 | Old Norm | 8199 | 11615 | 7705 | 4894 | 60.1190% | 70.3556% | 61.9209% | 16509 | 11244 | 31.8917% | 2136/8199 (26.0520%) |
