# Independent review: duplicate-word investigation

Review date: 2026-10-21. Scope: scientific claims, evaluation, stress-set
provenance, data-split separation, inference instrumentation, and source
preservation in the final investigation package. This review did not change
production code or rerun the expensive checkpoint evaluation.

## Blockers

No blocking scientific or engineering issue remains in the reported findings.
The main report now limits its conclusion to the constructed Stage-3 DEV stress
suite and explicitly says the user's ten examples were unavailable. The saved
synthetic result, new development diagnostic, and their distinct scoring views
are separated.

## Findings

- The historical duplicate score is correctly described as a 75-row sample, not
  a full synthetic-test census. The decoded-label score and final-output edit
  score answer different questions. Equivalent deletion of the other adjacent
  copy can be correct at the text level while failing exact tag-position credit;
  this penalizes, rather than inflates, the stored label score.
- The new inference suite is reproducible and model-blind in construction: 100
  deterministic SHA-ranked corruptions and 20 identity controls come from
  hash-pinned Stage-3 DEV identity rows, with distinct clean IDs, recorded
  provenance, prespecified class/position/length quotas, and a sealed case
  digest. One canonical-replay failure was rejected before inference. The final
  100 corruption targets replay exactly, and no model-success filter is used.
- The scoring implementation is appropriate for the declared views. Primary
  counts use source-relative final-output edits and include collateral edits;
  deletion-only counts are clearly secondary. The report distinguishes all-120
  metrics from positive-only metrics and diagnostic edit-distance ERR from the
  historical thesis metric. The independent formula and regression cases
  support the evaluator audit.
- The inference traces come from the selected Stage-3 checkpoint and record
  both copies, raw correction probabilities, decoder gates, and P1-P5 outputs.
  The evidence supports low repair on this constructed suite (23/100 at P1,
  26/100 at P5), including 0/64 unseen forms. It does not establish that a
  threshold change would help: the detection gate blocked no decoded DELETE,
  while only one miss was suppressed by the KEEP bonus. No threshold, model,
  production default, training data, or final-test score was changed.
- The data audit is appropriately scoped to hash-verified TRAIN/DEV artifacts.
  It finds the same 15 duplicate forms across the audited generation views and
  reports exact key overlap separately from a narrowly defined word-3-gram
  near-overlap check. It does not claim a fresh test-side or semantic leakage
  audit. The identity-repeat projection also avoids treating corpus repetitions
  as confirmed intentional repetitions.
- The new run guard pins the case manifest, DEV identity, case filename, and
  case-file hash before model initialization. The already completed run is
  tied to the sealed case hash in its facts. The final focused suite reports 28
  passing tests; the broader explicit-five-pass backend run reports 171 passed
  and 2 skipped before the last focused guard regression. Existing GEG and GEC
  suites report 25 and 36 passes, respectively.
- The preservation record reports zero changes across 136 protected production
  source files and no mismatches across 14 historical evidence hashes. Scoped
  whitespace checks pass. The global FILLY diff check still reports diagnostics
  in pre-existing dirty files; the report identifies them and leaves those
  unrelated files untouched.

## Limitations

- The user's ten manual examples and intended corrections were not supplied.
  This package cannot reproduce their 3/10 result or establish its cause.
- The stress suite is a targeted deterministic diagnostic, not a prevalence
  sample or human-validated Filipino test. The unseen/content, boundary,
  subword, and length groups are small and partly confounded; they support
  descriptive observations, not causal attribution or population estimates.
- Corpus identity controls include repetitions whose communicative intent was
  not expert-reviewed. Their deletion counts are not a linguistic safety
  estimate.
- The new guard verifies the manifest's pinned checkpoint identity before
  model initialization, while `run_inference` verifies the actual loaded
  checkpoint file digest after inference. For future reuse, checking the
  configured checkpoint file before loading weights would fail faster if the
  local checkpoint had changed. This does not invalidate the recorded run,
  whose checkpoint digest matches the pinned value.

The integrated evidence and detailed limitations are documented in
[duplicate_word_investigation.md](duplicate_word_investigation.md), with raw
counts, traces, selection audits, and file hashes listed in the companion
inventory and manifest.
