# Duplicate-word investigation plan

Baseline repository identities and pre-existing modifications are recorded in
`duplicate_word_baseline.json`. No existing implementation or dataset was changed
while establishing the baseline.

## Evidence gates

1. Evaluator investigator: locate authoritative metrics and historical result
   provenance; independently calculate TP/FP/FN and F0.5; test correct deletion,
   missed deletion, false deletion, and two errors. Distinguish tag scores from
   final-output scores and row-category scores from operation-category scores.
2. Dataset investigator: trace GEG duplication through alignment and executable
   labels; count train/dev/test support, lexical and structural diversity, label
   imbalance, exact and near overlaps, and source identity where available.
3. Inference investigator: identify the actual selected checkpoint and tokenizer;
   inspect first-subword predictions and confidence gates; produce deterministic
   development-source stress cases with provenance and five-pass diagnostics.
4. Planner integrates evidence before selecting remediation. No final-test
   inference or test-based tuning, production duplicate cleanup, normalization or
   frontend edits, expensive training, commits, or pushes.
5. After investigators finish, one implementation task if warranted and one
   independent review. No recursive reviewers. At most three concurrent workers
   plus planner. Focused regression and relevant existing backend/GEG/GEC tests
   validate changes; missing resources are reported rather than inferred.

## Current configuration caveat

The working tree already sets both service and settings iteration defaults to
one. Existing multipass reports describe an earlier five-pass configuration.
Requested five-pass traces must therefore be labeled as explicit diagnostic
runs, not silently described as current default behavior.

## Selection criteria

A model-affecting change requires development evidence of improved duplicate
recall with strong precision, stable duplicate F0.5 and overall GEC metrics,
including major categories and legitimate-repetition controls. If evidence or
resources cannot establish these conditions, deliver diagnostic infrastructure
and a bounded experiment plan without changing production behavior.
