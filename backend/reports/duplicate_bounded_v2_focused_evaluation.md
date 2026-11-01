# Focused V2 duplicate correction evaluation

Decision: **V2_FOCUSED_GATE_MIXED**

## Experiment identity

- Parent checkpoint SHA-256: `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09`
- V1 checkpoint SHA-256: `65d5ad2dc2703d527587e0e6ab860d36d4e85ef9f790c1ebc36d7299b4ff23f1` (40/60; `duplicate-bounded-mixed-v1-seed42`).
- V2 checkpoint SHA-256: `ce6f135122615917d44abcf8e9b8c3d6da0c1fe861fd6ca2b1415d6c1ba438b6`; run `run-20261101T045710Z-4ebc5d2f`; experiment `duplicate-bounded-mixed-v2-25dup75ordinary-seed42`.
- Frozen diagnostic suite: 120 rows (100 positive duplicates, 20 identity controls), SHA-256 `ae6680ea78851303ac1d9c3fd0ac158d5c89408f734d549e3aac48dafb50be16`.
- Evaluator core fingerprint (same source hashes as the frozen V1 core): `b0f5ee7da6b865756d8c4b0679d2e158c6cbfe6208281e6daf48afb8fc6a74f0`; V2 core fingerprint SHA-256 `b0f5ee7da6b865756d8c4b0679d2e158c6cbfe6208281e6daf48afb8fc6a74f0`; V1 full-run fingerprint SHA-256 `c6b6ace8176cf8a001143e049e4ac313051310db6289bcc3050d1d663813cfc2`.
- Model/tokenizer revision: `acb6b204dfb1afdd7476eae5da234cbcf8899846`; label vocabulary SHA-256 `f9f585732da3bf7a9a8206ebf0a7edfde48068cef3364967795692ca99cf7664`.
- V2 run evidence: 100 updates / 100 attempts, 0 skipped, 3200 examples, 400 micro-batches (800 duplicate / 2,400 ordinary).
- Inference environment: {'python': '3.14.2 (tags/v3.14.2:df79316, Dec  5 2025, 17:18:21) [MSC v.1944 64 bit (AMD64)]', 'python_version': '3.14.2', 'platform': 'Windows-11-10.0.26200-SP0', 'torch': '2.14.0+cpu', 'transformers': '5.16.1', 'device': 'cpu', 'cuda_available': False, 'cuda_version': None}; device `cpu`.
- Pass 1 is primary. The same native sequential five-pass call also supplies optional Pass-5 diagnostics.
- Seen/unseen labels use the original 15-form Stage-3 TRAIN inventory; `unseen` does not prove absence from bounded V1/V2 TRAIN.

## Parent vs V1 vs V2 Pass-1

| Metric | Parent | V1 | V2 |
|---|---:|---:|---:|
| Duplicate exact /100 | 23/100; TP 23, FP 29, FN 77; P/R/F0.5 0.4423/0.2300/0.3734 | 52/100; TP 56, FP 9, FN 44; P/R/F0.5 0.8615/0.5600/0.7778 | 48/100; TP 51, FP 10, FN 49; P/R/F0.5 0.8361/0.5100/0.7413 |
| Optional Pass-5 duplicate exact /100 | 26 | 46 | 43 |

## Seen/unseen, function/content, position, and subword groups

| Pass-1 group | Parent | V1 | V2 |
|---|---:|---:|---:|
| Seen /36 | 23/36 | 32/36 | 30/36 |
| Unseen /64 | 0/64 | 20/64 | 18/64 |
| Function /50 | 23/50 | 36/50 | 33/50 |
| Content /50 | 0/50 | 16/50 | 15/50 |
| Sentence-initial /30 | 0/30 | 25/30 | 20/30 |
| Interior /40 | 17/40 | 19/40 | 20/40 |
| Sentence-final /15 | 0/15 | 2/15 | 1/15 |
| Punctuation-adjacent /15 | 6/15 | 6/15 | 7/15 |
| One-subword /87 | 23/87 | 48/87 | 44/87 |
| Multi-subword /13 | 0/13 | 4/13 | 4/13 |

## Identity and negative controls (Pass 1)

| Control group | Model | Exact preserved | False deletion ops / cases | Collateral edits | Unnecessary substitutions | Unnecessary insertions |
|---|---|---:|---:|---:|---:|---:|
| all_identity_controls | parent | 18/20 | 2 / 2 | 2 | 0 | 0 |
| all_identity_controls | v1 | 17/20 | 2 / 2 | 3 | 1 | 0 |
| all_identity_controls | v2 | 17/20 | 2 / 2 | 3 | 1 | 0 |
| identity_repeat | parent | 8/10 | 2 / 2 | 2 | 0 | 0 |
| identity_repeat | v1 | 8/10 | 2 / 2 | 2 | 0 | 0 |
| identity_repeat | v2 | 8/10 | 2 / 2 | 2 | 0 | 0 |
| identity_plain | parent | 10/10 | 0 / 0 | 0 | 0 | 0 |
| identity_plain | v1 | 9/10 | 0 / 0 | 1 | 1 | 0 |
| identity_plain | v2 | 9/10 | 0 / 0 | 1 | 1 | 0 |

## V1 to V2 retained gains

V1 corrected 29 cases that Parent missed at Pass 1. V2 retained **23/29** of those Parent-relative V1 gains. Across all V1-correct positive cases, V2 kept 45/52 correct.

## V1 to V2 lost gains

V1 Parent-relative gains lost by V2: **6** of 29 gains. Across every V1-correct positive case, V2 lost 7 of 52; those rows are in `v2_lost_v1_correct.csv`.

## V2 new gains

V2 corrected **3** duplicate cases missed by both Parent and V1, and recovered 0 cases Parent corrected but V1 missed.
On the 20 identity controls, V2 restored exact unchanged outputs for 0 V1-changed cases; it eliminated false deletion behavior in 0 V1 false-deletion cases.

## Representative cases

| Classification | Case | Duplicate | Group | Parent Pass 1 | V1 Pass 1 | V2 Pass 1 |
|---|---|---|---|---|---|---|
| v2_preserved_v1_gain | d43cc60f62c9f983c2b6 | pagdadalang-tao | unseen, content, interior, multi-subword | Alagang-alaga ngayon ng aktor ang kanyang pregnant wife dahil medyo delikado ang pagdadalang-tao sa pagdadalang-tao nito. | Alagang-alaga ngayon ng aktor ang kanyang pregnant wife dahil medyo delikado ang pagdadalang-tao nito. | Alagang-alaga ngayon ng aktor ang kanyang pregnant wife dahil medyo delikado ang pagdadalang-tao nito. |
| v2_lost_v1_gain | 7c7a36674418b7f442fa | And | unseen, function, sentence-initial, one-subword | And and ang sipag niyang mag-vlog! | And ang sipag niyang mag-vlog! | And And ang sipag niyang mag-vlog! |
| v2_new_improvement | 70c9bc3550387a0a6a49 | na | seen, function, interior, one-subword | Si Reiven Umali ng Carmona ang itinanghal na na grand champion sa “Tawag Ng Tanghalan”. | Si Reiven Umali ng Carmona ang itinanghal na na grand champion sa “Tawag Ng Tanghalan”. | Si Reiven Umali ng Carmona ang itinanghal na grand champion sa “Tawag Ng Tanghalan”. |

## Interpretation

V2 retains meaningful focused duplicate generalization: 48/100 exact versus Parent 23/100, with 18/64 unseen and 15/50 content corrections versus zero for Parent. It retains 23/29 Parent-relative V1 gains (45/52 of all V1-correct cases), loses six Parent-relative gains and seven V1-correct cases overall, and adds three new corrections missed by both models. Compared with V1, exact accuracy falls by four cases and F0.5 falls from 0.7778 to 0.7413. The intended reduction in aggressive or collateral behavior is not demonstrated on the preserved identity controls: V2 and V1 both preserve 17/20, make two false deletions and three collateral edits, and V2 recovers none of the V1 identity errors. False deletions do not increase, but the identity sample is small. Therefore the focused result is mixed: enough generalized duplicate correction remains to justify a separately authorized full Pass-1 Stage 3 DEV regression check, which is needed to determine whether the 25/75 mixture reduces the global regression observed in V1. These diagnostics do not establish that unseen forms were absent from bounded training, nor that V2 is globally safer.

## Decision

**V2_FOCUSED_GATE_MIXED**

Recommendation: RUN V2 PASS-1 STAGE 3 DEV REGRESSION in a separate task; informative and warranted to test global regression. It was not run in this focused evaluation.

## Safety and outputs

- `full_stage3_dev_run = false` (the 50,400-row DEV run was not run).
- `training_executed = false`; no optimizer path was invoked.
- `production_best_pt_modified = false`.
- `final_test_opened = false`.
- Machine-readable outputs: `C:\Users\admin\AppData\Local\FILLY\evaluations\duplicate-bounded-focused-v2-20261101\results`.
- Frozen Parent/V1 metrics and traces were reused from the V1 focused result directory; they were not copied into this output folder.
