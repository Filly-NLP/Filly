# Read-only planner findings

Planner: COMPLETE. No files modified by the planner.

PRODUCTION_INFERENCE_PATH: Filly/backend/app/services/gec.py::GECService.correct_iteratively. GEC-only endpoint calls this service without normalization.
CHECKPOINT_PATH: Filly/best.pt.
CHECKPOINT_SHA256: 4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09.
PASS_COUNT: 5 defaults, with fixed original sentence slots, exact inter-sentence gaps and sentence batches up to 32. Every configured nonempty pass is recorded.
TEST_DATASET_PATH: Grammar-Error-Generator/data/phase10-final-1m-r3-20260928/synthetic_test/final.parquet.
TAG_MAPPING_SOURCE: Grammar-Error-Generator/resources/balarila_tags.yaml; Grammar-Error-Correction/src/filly_gec/tagging/metadata_compatibility.py; actual generator operation and row metadata. Inverse-generation operation differs from intended correction taxonomy; preserve both.
EXISTING_EVALUATORS: Grammar-Error-Correction/src/filly_gec/evaluation/{edit_metrics,tag_metrics,streaming,runner}.py. Use edit_metrics for operational edit precision/recall/F0.5 without bypassing official locked evaluation contract.
TEST_PLAN: Verify immutable hashes/split orientation/counts and all39 tags first. Time bounded frozen-test production inference, evaluate full population if practical, otherwise explicitly report cost and deterministic stratified fallback. Derive seed42 SME strata from frozen test only. Store five-pass traces and identity controls. Score exact equality and intended repair separately; mark unreliable intended-edit cases unavailable.
METRICS: Per-tag and family exact match, intended repair, unchanged errors, wrong corrections, collateral changes, first/final pass repair, regression, identity preservation, repository edit precision/recall/F0.5, punctuation amplification and convergence.
RISKS: Frozen final files are access-denied. Counts/hashes in historical R3 report are not current direct verification. Provisional development train/dev export and defense demo cannot replace frozen test. README checkpoint-stage claim is stale relative to hash-specific Stage3 report; directly verify metadata. Full CPU inference cost unknown until valid frozen test accessible. Do not alter production/model/dataset to overcome blockers.
