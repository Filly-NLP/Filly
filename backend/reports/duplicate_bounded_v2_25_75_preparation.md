# Bounded duplicate V2 preparation

## Motivation and V1 evidence

V2 tests whether more ordinary replay reduces the collateral forgetting observed in V1 while retaining useful diversified duplicate generalization. The intended major change is **40/60 to 25/75**; original parent, total examples, update budget, architecture, optimizer, learning rates, labels, tokenizer, decoder thresholds and evaluation data stay fixed.

The preserved V1 focused report records Pass-1 exact improvement from 23/100 to 52/100, unseen-form exact from 0/64 to 20/64, and content-word exact from 0/50 to 16/50. Precision/recall/F0.5 improved from 44.23/23.00/37.34% to 86.15/56.00/77.78%. Seen and function-word exact were 32/36 and 36/50 for V1.

The completed full DEV results supplied with this preparation request show ordinary GEC regression: parent precision/recall/F0.5 were 0.8629155167/0.8267492798/0.8554313295, versus V1 0.8372747289/0.8104108292/0.8317604076. Exact fell from 44,715 to 43,831 of 50,400 (-884); FP rose 663 and TP fell 414. Missing-word / `$APPEND_t1`, casing, punctuation, and identity false positives warrant particular attention. These are historical V1 findings; no V2 metrics exist yet.

## Fixed design and parent lineage

Experiment: `duplicate-bounded-mixed-v2-25dup75ordinary-seed42`.

- TRAIN: 3,200 rows = 800 diversified duplicate + 2,400 ordinary replay (25/75).
- Original Stage 3 parent SHA-256: `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09`.
- The independent auditor physically hashed the 4,031,071,803-byte parent and V1's 4,031,101,039-byte candidate. The latter, SHA `65d5ad2dc2703d527587e0e6ab860d36d4e85ef9f790c1ebc36d7299b4ff23f1`, is comparison-only and never a V2 parent.
- Seed 42, micro-batch 8, accumulation 4, effective batch 32; one epoch is 400 micro-batches and exactly 100 actual optimizer steps.
- AdamW, encoder LR 5e-6, head LR 1e-4, weight decay 0.01; 6% linear warmup then linear decay; BF16 and gradient checkpointing.
- Same pinned `jcblaise/roberta-tagalog-large` revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`, fast prefix-space tokenizer, 512-subword cap and 1,913 labels; vocabulary SHA `f9f585732da3bf7a9a8206ebf0a7edfde48068cef3364967795692ca99cf7664`.
- No HPO, threshold tuning, postprocessor, fallback duplicate rule, architecture change or checkpoint promotion.

Detailed V1 evidence and immutable-variable ledger: `duplicate_bounded_v2_25_75_v1_audit.json` beside this report. V1 frozen TRAIN SHA is `5f41490677888ecd074ef298c503cbcedbed0ca4e84a6087d67cbd2a633b8079`; manifest/config SHA values are recorded in that ledger.

## Duplicate subset diversity

The subset uses the frozen, validated 1,280-row V1 diversified pool, not the old narrow generator. Maximum bipartite matching assigns a first example for each feasible form to class/position and historical-vocabulary quota slots; SHA-256 ranks with seed 42 break ties. Repeats fill the remaining slots under the V1 frequency cap, prioritizing less-used forms and scarce positions.

The selected 800 rows contain **428 unique forms**, the maximum feasible under the fixed constraints: the source pool has only 28 function forms and the 400 content slots permit at most 400 content forms. All 28 function forms and 400 distinct content forms are retained. Maximum frequency is 19 rows per form, below V1's cap of 25.

An offline audit with the pinned fast prefix-space tokenizer found 693 single-subword and 107 multi-subword duplicated-word rows (piece counts 1/2/3/4/5/6: 693/70/27/7/2/1). This measures each original-case word in isolation; complete contextual tokenization remains a Colab preflight check. Evidence: `duplicate_bounded_v2_25_75_tokenizer_diversity.json` beside this report. No model forward or optimizer was used for this audit.

| Dimension | Rows |
|---|---:|
| Function / content | 400 / 400 |
| Seen historical-15 / outside historical-15 | 200 / 600 |
| Initial / interior / final | 200 / 400 / 200 |
| Each class: initial / interior / final | 100 / 200 / 100 |

“Unseen” means outside the historical 15-word vocabulary, not absent from V1's diversified pool or the encoder's pretraining. The selection keeps the V1 generation-operation identity and records separate V2 selection membership. No duplicate sentence is regenerated. V1's artifacts remain unchanged.

## Ordinary replay

All **1,920 frozen V1 ordinary rows** are preserved unchanged; 480 additional rows come exclusively from the same hashed 235,200-row Stage 3 TRAIN artifact. The additions use V1's category-stratified allocation policy and exact `stage3-replay` hash-ranking namespace, excluding existing replay IDs and protected diagnostic/DEV text. There is no manual oversampling in response to the observed regression. The combined mix retains V1's `mixed-row` ordering policy.

The 2,400 replay examples cover 38 tag/family strata. Their existing family counts are:

| Family | Rows |
|---|---:|
| casing | 188 |
| enclitic | 562 |
| hyphen | 57 |
| missing_word | 94 |
| morphology | 659 |
| ng_nang | 172 |
| pronoun | 326 |
| punctuation | 278 |
| space | 64 |
| **Total** | **2,400** |

Complete tag/family-stratum quotas, capacities, IDs and distributions are recorded in the frozen V2 manifest. Source TRAIN SHA is `53113e24278fd0bbaff66243c2308cf1e1b12741fee02aba8199718be6bc2ed3`.

## Leakage and collision audit scope

Actual evaluation controls are excluded by stable IDs and normalized source/target text. The frozen 120-case suite contains 100 duplicate corruptions, 10 natural-repetition identity controls and 10 plain identity controls, with DEV provenance. Historical failure/stress CSVs and historical DEV alignment/diagnostic artifacts also enter the exclusion inventory. Final TEST descriptors are retained as metadata only: zero TEST provenance is established by exclusive TRAIN-source lineage; no TEST-content comparison is claimed because the split remains sealed.

The similarly named `duplicate_data_identity_repeats*` reports are data-quality inventories with both TRAIN and DEV views, rather than a held-out control suite. Treating their TRAIN examples as evaluation cases initially caused three overlaps. Inspection of their split provenance resolved the classification: the builder excludes actual evaluation controls and independently checks all unchanged DEV IDs/text, while preserving legitimate frozen V1 TRAIN replay rows. This distinction does not remove the natural-repetition controls from the evaluation exclusion set.

The final artifact has zero DEV pair-ID, clean-ID, normalized source, normalized target and exact-pair overlap; zero diagnostic ID/clean-ID/text overlap; zero TEST provenance; zero pair/ID collisions; and zero normalized-source/target contradictions. Required structural fields are populated. Independent canonical alignment and operation replay checks passed for all components. The unchanged DEV SHA and 50,400-row count were rechecked. TEST-content overlap was deliberately not scanned.

## Determinism and validation

The finalized builder ran twice with seed 42. All six files were **byte-identical**, including Parquets, distribution CSV, canonical resolved config and manifest; ordered mixed/component ID hashes also matched. The durable record is `Grammar-Error-Correction/experiments/duplicate_bounded_v2_25_75_validation.json` (Python 3.12.2, PyArrow 24.0.0). No serialization exception or weaker content-only comparison was needed.

The combined focused/relevant existing suite passed **31 tests and 7 subtests**, with zero failures. Two existing tests that construct and step a toy optimizer were intentionally deselected. Coverage includes deterministic selection and maximum forms, exact composition, preserved V1 replay, provenance, leakage, collision checks, replay/alignment, frozen config and update-budget validation, and rejecting missing/failed/stale/mismatched dry-run evidence before native training. Separate handoff checks verify notebook compilation, the single user-run optimization cell, manifest relocation, ZIP CRC and every inventoried file hash. No pre-existing source-test failure was encountered in the selected suites. GEC's environment lacks pytest, so the aggregate used the existing GEG pytest environment; this does not change the pinned Colab training dependencies.

The main agent independently rehashed production `best.pt` after preparation and all six critical V1 dataset/config/manifest files; every hash is unchanged. It also compared the V1/V2 optimizer loop, seed setup, model inputs, parent validation and model construction as Python ASTs: all five functions match. Run-config construction differs only in the runner identifier naming the isolated V2 module. Evidence and test details are in `duplicate_bounded_v2_25_75_local_validation.json` beside this report.

## Frozen artifacts and Colab handoff

Paths in this table are relative to `Grammar-Error-Correction`.

| Artifact | Path / SHA-256 |
|---|---|
| Frozen TRAIN | `outputs/duplicate_bounded_v2_25_75/duplicate_bounded_mixed_v2_25_75.parquet` |
| TRAIN SHA | `cc45cb8099a1f5b8618cafecb3f5f8c1229f0560884fd09e4963d64cc7c61ce8` |
| Frozen manifest | `outputs/duplicate_bounded_v2_25_75/duplicate_bounded_mixed_v2_25_75_manifest.json` |
| Manifest SHA | `cbdc4052bfde18283a024123c2798dae3076c42b5bf4d0dcbcda7b6ca20455dd` |
| Resolved dataset config | `outputs/duplicate_bounded_v2_25_75/duplicate_bounded_mixed_v2_25_75_resolved_config.json` |
| Dataset config SHA | `4f4925870319d15faca8b98f1cac6199e14007de93725e52f6a8f870b45e983d` |
| Colab training config | `experiments/duplicate_bounded_colab_v2_25_75/colab_experiment_config.json` |
| Notebook | `notebooks/FILLY_Duplicate_Bounded_V2_25_75_Colab.ipynb` |
| Handoff ZIP | `outputs/duplicate_bounded_v2_25_75/colab_handoff/filly_duplicate_bounded_v2_25_75_colab_bundle.zip` |
| ZIP size / SHA | 12,082,853 bytes / `e3fd87a417ab3e820a2f23f26f7223690cd868f63e18b761b7c10ba2543d4a4f` |
| Bundle inventory and summary | `outputs/duplicate_bounded_v2_25_75/colab_handoff/{bundle_inventory,bundle_summary}.json` |
| Exact handoff instructions | `experiments/duplicate_bounded_colab_v2_25_75/README.md` |

The ZIP includes frozen inputs, source code, tokenizer assets, source-pool/component provenance and small audit/evaluation-plan metadata. It excludes checkpoints and evaluation-case/TEST content. Every member is inventoried and checked. The notebook pins the outer ZIP SHA and uses the existing Drive parent; it requires no 4 GB checkpoint browser upload.

In Colab:

1. Open the V2 notebook and select a CUDA runtime supporting BF16.
2. Run cells in order and mount Drive. Put the ZIP in the V2 `inputs` directory, or upload only this small ZIP when prompted.
3. Use the existing original parent Drive path in `PARENT_DRIVE_PATH`; change that variable if the Drive layout differs. The SHA check must pass.
4. Run verification/preflight and the zero-update dry run. Require `ready_for_training=true`, CUDA/BF16, finite loss, zero optimizer updates and unchanged parent.
5. Manually run the single section-9 training cell. It must finish at 100 actual steps, 400 micro-batches and 3,200 examples.
6. Keep the full durable V2 attempt, manifests, logs and candidate hashes. The distinct candidate is `candidate_stage3_v2_25_75_update100.pt` beneath `/content/drive/MyDrive/FILLY_GEC/experiments/duplicate-bounded-mixed-v2-25dup75ordinary-seed42/runs/<unique-run>/`.

The GPU dry run and optimization have **not** been executed locally. There is no automatic parent DEV baseline or post-training DEV evaluation: those would add unnecessary evaluation work before the conditional post-training gates.

## Post-training evaluation plan

The machine-readable plan is `duplicate_bounded_v2_25_75_evaluation_plan.json` beside this report. Gate 1 uses the same frozen 100-case duplicate suite and 20 identity controls, primarily Pass 1. Inspect natural repetition and historical diagnostics as evaluation-only controls. A modest reduction from V1 duplicate metrics can be acceptable if ordinary preservation improves; no arbitrary target is imposed.

Only after meaningful focused improvement, Gate 2 compares original parent and V2 candidate at Pass 1 on unchanged Stage 3 DEV: 50,400 rows, SHA `5a20d0e81c60791f537207635e74d89b1a57c49e371d65d67ab141ab19ef353e`. Reuse V1's frozen evaluator identity `a24671d33afccab4c850ec5823650d4a485dcafc5f5dfa16ff8969633d008d0b`, normalization off, KEEP confidence 0.2, error probability 0.5 and sentence batch size 32. Reuse a saved parent result only after checking complete Pass-1 provenance; the V1 training five-pass baseline is unsuitable.

The existing V1 evaluation adapters bind V1-specific checkpoint hashes and metadata. A later V2 evaluation manifest must bind the completed V2 candidate without overwriting V1 manifests or changing the frozen inference/scoring implementation. No evaluation gate has been run during preparation. Final TEST stays sealed.

## Git and local execution boundaries

Initial Git status was inspected in all three repositories. Unrelated tracked and untracked changes remain in place. Task outputs use new V2 paths; generated Parquets and ZIPs remain under GEC's ignored `outputs/`. No checkpoint, cache, prediction trace or unrelated file is staged. No commit or push is required for this preparation.

No local optimization is authorized. Local checks use dataset processing, static checks, mocks and hash verification. The required model/CUDA/BF16/finite-loss zero-update dry run is a Colab step and must pass before the user runs the single bounded training cell.

## Multi-agent audit and review summary

The read-only planner completed reconnaissance before implementation. Four distinct worker responsibilities were dispatched: V1 lineage/provenance audit; deterministic V2 dataset construction; isolated training/Colab handoff implementation; and independent data/test safety audit. File ownership separated the builder/tests, runtime/notebook/bundle, and final reports.

Three independent Phase C reviewers approved the preparation:

- Methodology: `Grammar-Error-Correction/experiments/duplicate_bounded_colab_v2_25_75/methodology_review.md`.
- Reproducibility/code safety: `Grammar-Error-Correction/experiments/duplicate_bounded_colab_v2_25_75/reproducibility_review.md`.
- Adversarial audit: `Grammar-Error-Correction/experiments/duplicate_bounded_colab_v2_25_75/adversarial_review.md`.

Material findings were resolved before finalization: exact quota-aware maximum-form selection; accurate separation of V1 generation origin and V2 selection membership; distinguishing TRAIN inventory reports from held-out controls; correct local DEV descriptor paths; frozen batch/update metadata; dry-run evidence bound to all inputs and the model envelope; and a V2-specific runner identifier in saved metadata. Notebook archive naming, existing Drive parent selection and final archive hash pin were also checked. The final ZIP was independently extracted and imported; its CRC, 92 members, inventory and all 91 payload hashes/sizes passed verification.

The methodology note records that determinism was pending at its review time. The later reproducibility and adversarial reviews independently confirmed the completed six-file byte-identical rebuild and close that dependency. No material finding remains open.

The machine-readable preparation ledger is `duplicate_bounded_v2_25_75_preparation_manifest.json` beside this report, with a separate SHA-256 sidecar. It binds the final dataset, manifest, configs, unchanged DEV, parent provenance, notebook, ZIP, validation records and review files. No commits, staging or pushes were performed. Production `best.pt` and V1 artifacts remain unchanged; final TEST remains sealed. Actual GPU dry run, training and post-training evaluation remain manual Colab tasks.
