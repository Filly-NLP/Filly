# V2 Pass-1 Stage 3 DEV regression preparation

EVALUATION ONLY — PASS 1 — NO OPTIMIZATION

This handoff asks whether the 25% duplicate / 75% ordinary continuation reduces V1's broad one-pass DEV regression. It does not establish five-pass production performance. No V2 full-DEV result exists from this preparation, and no scientific DEV decision or promotion is made here.

## Focused gate context

`V2_FOCUSED_GATE_MIXED`

The preserved 100-case diagnostic produced Parent/V1/V2 exact counts of 23/52/48, unseen counts of 0/20/18, and content counts of 0/16/15. V2 retained 23/29 Parent-relative V1 gains and 45/52 V1-correct cases, adding three new corrections. The identity controls showed no improvement over V1: both preserved 17/20 and made three collateral edits, including two false deletions. Full DEV is therefore informative for global FP, exact accuracy, and category regression.

## Focused evaluation commit

Filly commit `6ad880c806c72a7e7262eed240ce28afcd4dd652`, message `eval: compare duplicate bounded v2`, contains the focused report, two V2 scripts and tests, and the two required pre-existing focused helper modules and their tests: nine source/report/test files. An independent scope reviewer approved the dependency closure. The focused validation passed 23 tests. No GEC or GEG focused-evaluation commit was needed.

No checkpoints, large predictions, AppData directories, caches, or downloaded archives were committed. Unrelated dirty work was preserved, the index was empty after the commit, and no push occurred. The new handoff preparation is separate and remains uncommitted.

## Baseline reuse audit

`PARENT_PASS1_DEV_BASELINE_REUSABLE`

`V1_PASS1_DEV_RESULT_REUSABLE`

The actual completed run is `FILLY_GEC/evaluations/duplicate_bounded_dev_regression_v1/pass1-20261031T062000Z`. The downloaded ZIP is `pass1-20261031T062000Z-20261101T070737Z-1-001.zip`, SHA-256 `bb07ef97d19ec04f762290579316cf5e6b21f9b6f2d9b2b8a5a8969aea4aa89a`.

Both traces have exactly 50,400 unique records. Every ordered case ID, source, gold, checkpoint SHA, and one-pass field matched the frozen DEV; the audit found zero mismatches. All eight manifest-listed result hashes matched, and all 24 recorded evaluator source files matched frozen bundle v3. The audit uses these machine-readable artifacts, not manually copied headline figures. The initial missing-artifact audit is retained separately; the completed downloaded run supersedes it.

| Frozen Pass-1 DEV metric | Parent | V1 40/60 |
|---|---:|---:|
| TP | 20,949 | 20,535 |
| FP | 3,328 | 3,991 |
| FN | 4,390 | 4,804 |
| Precision | 0.8629155167442435 | 0.8372747288591699 |
| Recall | 0.826749279766368 | 0.810410829156636 |
| F0.5 | 0.8554313294731596 | 0.8317604076375331 |
| Exact /50,400 | 44,715 | 43,831 |
| Exact rate | 0.8872023809523809 | 0.8696626984126984 |
| Gold edits | 25,339 | 25,339 |
| Predicted edits | 24,277 | 24,526 |
| Residual edits | 5,921 | 6,989 |
| Final system error reduction | 0.7663285843955957 | 0.7241801176052725 |

## Selected plan

`PLAN_A_V2_ONLY`

Only V2 needs GPU inference. Parent and V1 metrics are reused as immutable, individually hash-verified artifacts with their original manifest, evaluator identity, and audited trace hashes. This avoids two unnecessary 50,400-row model evaluations. No Parent or V1 checkpoint is required by the selected Colab plan.

## Frozen identities

| Artifact | SHA-256 |
|---|---|
| Original Stage 3 Parent | `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09` |
| V1 40/60 | `65d5ad2dc2703d527587e0e6ab860d36d4e85ef9f790c1ebc36d7299b4ff23f1` |
| V2 25/75 | `ce6f135122615917d44abcf8e9b8c3d6da0c1fe861fd6ca2b1415d6c1ba438b6` |
| Unchanged `dataset2_stage3.parquet` | `5a20d0e81c60791f537207635e74d89b1a57c49e371d65d67ab141ab19ef353e` |
| Original common evaluator source aggregate | `a24671d33afccab4c850ec5823650d4a485dcafc5f5dfa16ff8969633d008d0b` |
| Label vocabulary | `f9f585732da3bf7a9a8206ebf0a7edfde48068cef3364967795692ca99cf7664` |

All three checkpoint hashes were physically recomputed. DEV is unchanged at 9,346,846 bytes and 50,400 rows. V2 run `run-20261101T045710Z-4ebc5d2f` verifies completed status, 100 updates and attempts, zero skipped steps, 3,200 examples, 400 micro-batches, 800 duplicate and 2,400 ordinary rows, and the original Parent lineage. Its bookkeeping repair did not retrain.

## One-pass semantics and comparability

The native service is configured with `GECTOR_ITERATIONS=1` and is explicitly called with `iterations=1`. It must return exactly one stage whose input matches the original source. One sequential pass may use multiple sentence minibatches for a multi-sentence row; this is not repeated correction.

The frozen tokenizer is `jcblaise/roberta-tagalog-large`, revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`, fast, with prefix space. The complete label-to-ID mapping, native decoder, segmentation, alignment, sentence batch size 32, minimum error probability 0.5, and additional KEEP confidence 0.2 are preserved. The scorer is the existing official source-relative final-output edit scorer with normalization off. Existing family, tag, identity, duplicate, and natural-repetition groups are retained; no post-hoc category or automatic scientific acceptance threshold is added.

The original common source inventory remains distinct from the new V2 provenance/comparison wrapper, which has its own hash and equivalence checks. The wrapper does not claim that its complete code is byte-identical to the old runner. Candidate metadata adaptation validates the actual V2 payload and strict native state load without rewriting the checkpoint or changing inference rules.

The reusable GPU run recorded Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, NVIDIA L4, Transformers 5.16.1, and PyArrow 25.0.1. The notebook checks this compatibility before accepting reuse. A mismatch must stop the run rather than silently relax the audit or rerun a baseline. NVIDIA driver and cuDNN versions were not recorded in the baseline, so their exact equivalence cannot be established. The local CPU smoke is a bounded loader/schema check and is not a scientific substitute for this GPU environment.

## Validation and handoff artifacts

Paths below are relative to `Grammar-Error-Correction` unless otherwise stated.

| Artifact | Location / identity |
|---|---|
| Notebook | `experiments/duplicate_bounded_dev_regression_v2/duplicate_bounded_v2_dev_regression_pass1.ipynb` |
| Notebook SHA-256 | `2c169f6d12ca68377cd6ef312f530d877b789abb363bc79d1cfcdc584f3d00a9` |
| Evaluation-only ZIP | `outputs/duplicate_bounded_dev_regression_v2/filly_duplicate_bounded_v2_dev_pass1_eval_only.zip` |
| ZIP SHA-256 | `6af03dcdd3083dfc8cd9910e96a4e3afed4964e47bc6840935e33178131a50ba` |
| ZIP bytes | `10,196,149` |
| Inventoried payload members | `58`, plus the bundle manifest |
| Preparation manifest | `experiments/duplicate_bounded_dev_regression_v2/duplicate_bounded_v2_dev_regression_pass1_manifest.json` |
| V2 wrapper SHA-256 | `e359b070a60b17cc446f40776973dcab6293b6ed3591faa9be85038e6466350c` |
| Instructions | `experiments/duplicate_bounded_dev_regression_v2/README.md` |
| Authoritative reuse audit SHA-256 | `a4f620582e9498d320ad12170b155cf7d6491a3616cf80bcc5ece4fc75290dc2` |

The ZIP contains the original DEV artifact, tokenizer/config assets, 24 byte-identical common evaluator source files, the separately inventoried V2 wrapper, V2 provenance metadata, and immutable Parent/V1 metrics and provenance. It omits all checkpoints, encoder weight downloads, training data, optimizer state, large prediction traces, and TEST data. Baseline trace hashes and complete row-alignment evidence preserve the audit without duplicating the two 31 MB traces.

The 15 focused handoff tests passed. They cover checkpoint and DEV pins, audited baseline reuse, AST equivalence of shared inference/scoring functions, wrapper identity, one-pass enforcement, CUDA-only full inference, the 1–20-row CPU cap, optimizer/scheduler tripwires, missing provenance counts and altered mix rejection, nonzero three-way/category arithmetic, notebook compilation, split mount/discovery, bundled offline tokenizer cache, safe extraction, and every member's hash and size. A fresh subprocess imported the extracted wrapper and verified the 24-source fingerprint without importing the model runtime. The main agent separately verified all 58 payload members and the notebook hash and compiled its 13 code cells.

The combined existing/new handoff suite passed **34 tests** in 9.52 seconds (19 existing and 15 new), including a real duplicate-copy ZIP discovery check. The separate focused-evaluation commit validation passed **23 tests**. No full DEV model inference was part of these checks.

### Tiny local smoke test

The exact extracted-bundle five-row V2 smoke **passed**. It loaded, forwarded, and scored exactly five DEV rows, with one sequential pass per row, five observed forwards, eval and inference mode active throughout, and zero optimizer/scheduler constructions. Parent and V1 models were not loaded. `GECTOR_CACHE_DIR` pointed to the extracted bundle's tokenizer/config assets, using an isolated Hugging Face cache. The scorer and category schema checks passed. These outputs have no scientific interpretation.

The validated local fallback was Python 3.14.2, PyTorch 2.14.0+cpu, Transformers 5.16.1, and PyArrow 25.0.1. This CPU environment is explicitly limited to smoke validation; the eventual baseline-comparable full run still requires the audited L4 environment.

Smoke evidence: `%LOCALAPPDATA%/FILLY/evaluations/duplicate-bounded-v2-dev-preparation/v2_exact_bundle_cpu_smoke/smoke_audit.json`, SHA-256 `1cc26d038cf1332cda3b7f7bd52eb4679b21b7a0cdddda47cfa82d09abaad03f`. The five-row trace SHA-256 is `ef491678dcb7971bc7ed7d0ba0c59ce00af5623b710a94ed92a9d94913421809`.

## Colab instructions after the separate preparation commit

1. Review and separately commit/push the new preparation files. This task does not perform that commit or push.
2. Place the ZIP in `MyDrive/FILLY_GEC/evaluations/duplicate_bounded_dev_regression_v2/`. The notebook locates it from Drive; no browser upload is triggered. Multiple matching ZIPs require explicit selection.
3. Keep the verified V2 checkpoint at `MyDrive/FILLY_GEC/experiments/duplicate-bounded-mixed-v2-25dup75ordinary-seed42/runs/run-20261101T045710Z-4ebc5d2f/checkpoints/candidate/candidate_stage3_v2_25_75_update100.pt`. Parent and V1 checkpoint files are unnecessary for Plan A.
4. Open the notebook in a fresh matching NVIDIA L4/CUDA runtime. Cell 1 checks Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, Transformers 5.16.1, and PyArrow 25.0.1; it fails on an incompatible runtime or unavailable CUDA. Mount Drive in the separate mount-only cell, then run the remaining cells in order.
5. Verify the printed frozen identities and the machine-readable readiness gate. The first 100 V2 predictions are persisted to the unique Drive result folder. The same loaded service continues at row 100; Parent/V1 cells only verify/copy their frozen metrics.
6. Inspect the new `pass1-...` result folder under `FILLY_GEC/evaluations/duplicate_bounded_dev_regression_v2/`: incremental predictions, V2 metrics/runtime, reused baselines, overall/category comparison JSON/CSV, the run manifest, integrity JSON, and manifest checksum sidecar. Metrics are saved immediately after scoring. Compare global FP, F0.5, exact rate, and all 52 existing categories; the notebook makes no automatic scientific decision or promotion.

## Multi-agent review summary

The read-only planner completed reconnaissance before implementation. Workers independently audited commit scope, actual baseline/provenance artifacts, implemented the handoff, and tested safety and the bounded smoke. All three independent reviews **approved** the final package: methodology, reproducibility/code, and adversarial safety. They verified the final notebook/ZIP identities, baseline reuse, one-pass behavior, V2-only benchmark/continuation, durable persistence, and actual extracted scorer imports. There are **zero unresolved material findings**. The driver/cuDNN recording limit is documented above.

The small Git-intended `experiments/duplicate_bounded_dev_regression_v2/validation_summary.json` binds the final artifact identities, 34 handoff tests, five-row smoke evidence, reviewer approvals, and safety state. It is separate from the already-frozen evaluation ZIP and remains uncommitted with the preparation files.

Preparation review corrected the Plan-A loader's unnecessary Parent weight-file dependency, a missing bundled-tokenizer cache path, incomplete persistence of the run-manifest checksum, a missing scorer-identity comparison, incorrect spacing/hyphen highlight names, metadata validation that defaulted missing counts, and bundle discovery that did not catch duplicate-copy filenames. Shared inference/scoring function bodies remain equivalent to the frozen V1 implementation. The progress artifact legitimately omits Parent lineage; the training and candidate manifests must explicitly agree on Parent, while a conflicting progress lineage is rejected.

## Safety

- `full_stage3_dev_run = false`
- `full_dev_run_local = false`
- `training_enabled = false`
- `final_test_opened = false`
- Production `best.pt` is untouched; no checkpoint is promoted.
- New handoff files remain uncommitted and unstaged. No push or Colab run occurred.

This preparation must receive its separate commit and push before the eventual Colab run.
