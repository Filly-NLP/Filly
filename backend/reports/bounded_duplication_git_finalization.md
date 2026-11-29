# FILLY Bounded Duplication Mix Commit Result

## Repository Summary

| Repository | Starting HEAD | Commit created? | New HEAD |
|---|---|---|---|
| Grammar-Error-Generator | `bae14dac955a6f22d84c32e2f35d0c6f4eeb69ab` | Yes | `5ea67f0ba8a96fb2207b29f11c86f130fa2282be` |
| Grammar-Error-Correction | `c054c64c15d665d13f152bc495bd58ee84b1c1d1` | Yes | `a2ea71d96ffc12434966673f24cbeae812f2a242` |
| Filly | `c86f4fd2f6813f675c175e32aa15149a18f50cc0` | Yes | `f16d0fbb4866c624267fe6b4a8b6c1b66870b7b3` |

## Files Included

GEG duplicate-v2: eligibility/position/versioned provenance and forward replay, with focused tests. Bounded mixer/replay: GEC-owned TRAIN-only sampler/builder. Continuation/preflight: isolated runner and Colab adapter. Colab handoff: notebook, runbook, configuration, package utility and input-hash references. Tests: generator/mixer/continuation/Colab/comparator and its required diagnostic helper tests. Documentation/manifests: selected small preparation/review/distribution/provenance records and Git reproduction instructions.

The comparator's existing diagnostic helper modules are included because they were untracked direct source dependencies; no unrelated production/backend/frontend edits are included.

### Grammar-Error-Generator

- `src/geg/alignment.py`
- `src/geg/generators.py`
- `tests/test_duplicate_word_v2.py`

### Grammar-Error-Correction

- `src/filly_gec/training/duplicate_mixer.py`
- `scripts/build_duplicate_bounded_mixed.py`
- `src/filly_gec/experimental_stage3_continuation.py`
- `src/filly_gec/duplicate_colab_runtime.py`
- `tests/test_duplicate_mixer.py`
- `tests/test_experimental_stage3_continuation.py`
- `tests/test_duplicate_colab_runtime.py`
- `notebooks/FILLY_Duplicate_Bounded_Colab.ipynb`
- `experiments/duplicate_bounded_colab_v1/README.md`
- `experiments/duplicate_bounded_colab_v1/GIT_REPRODUCIBILITY.md`
- `experiments/duplicate_bounded_colab_v1/colab_experiment_config.json`
- `experiments/duplicate_bounded_colab_v1/requirements-colab-bounded.txt`
- `experiments/duplicate_bounded_colab_v1/prepare_bundle.py`
- `experiments/duplicate_bounded_colab_v1/test_handoff.py`
- `experiments/duplicate_bounded_colab_v1/local_input_inventory.json`
- `experiments/duplicate_bounded_colab_v1/gradient_checkpointing_lineage_validation.json`
- `experiments/duplicate_bounded_colab_v1/independent_review.md`
- `experiments/duplicate_bounded_colab_v1/validation_results.json`
- `experiments/duplicate_bounded_colab_v1/packaged_asset_validation.json`
- `experiments/duplicate_bounded_colab_v1/local_safety_audit.json`

### Filly

- `backend/scripts/compare_duplicate_candidate.py`
- `backend/scripts/diagnose_duplicate_inference.py`
- `backend/scripts/summarize_duplicate_diagnostics.py`
- `backend/tests/test_compare_duplicate_candidate.py`
- `backend/tests/test_diagnose_duplicate_inference.py`
- `backend/tests/test_duplicate_diagnostic_summary.py`
- `backend/reports/diverse_duplicate_preparation.md`
- `backend/reports/duplicate_colab_preparation.md`
- `backend/reports/diverse_duplicate_preparation/architecture_notes.md`
- `backend/reports/diverse_duplicate_preparation/candidate_acceptance_plan.md`
- `backend/reports/diverse_duplicate_preparation/independent_review.md`
- `backend/reports/diverse_duplicate_preparation/generator_benchmark.json`
- `backend/reports/diverse_duplicate_preparation/reproducibility_validation.json`
- `backend/reports/diverse_duplicate_preparation/root_validation.json`

## Generated Files Intentionally Excluded

Generated mixed/duplicate/replay Parquets and the reproducibility-check copies; the approximately 11 MB upload ZIP; production/candidate model files and optimizer state; tokenizer/tagged caches; logs; temporary outputs; generated worktree snapshots; the large historical audit distribution CSV and diagnostic JSONL input suite. They remain local. Ignored output-folder files were not force-added. Small textual configuration, hash references and research evidence were included where needed. `COLAB_RUNBOOK.md` remains an output copy of the committed experiment README.

## Validation

All commands below used `Grammar-Error-Generator/.venv/Scripts/python.exe -B -m pytest -q -p no:cacheprovider` from the stated directory (relative interpreter paths vary by cwd).

- Cwd `Grammar-Error-Generator`: `.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_duplicate_word_v2.py tests/test_phase5_8.py tests/test_remediation_core.py tests/test_remediation_eval.py tests/test_gec_dataset_contract.py` ? **48 passed**, 6 subtests passed (13.35s).
- Cwd `Grammar-Error-Correction`: `-B -m pytest -q -p no:cacheprovider tests/test_duplicate_mixer.py tests/test_duplicate_colab_runtime.py` ? **14 passed**, 5 subtests passed (12.29s).
- Cwd `Grammar-Error-Correction`: `-B -m pytest -q -p no:cacheprovider tests/test_experimental_stage3_continuation.py -k "test_default_subword_limit or test_exact_mixed_budget or test_update_plan_rejects"` ? **3 passed**, 2 optimizer-loop tests deselected (12.01s).
- Cwd `Grammar-Error-Correction`: `-B -m pytest -q -p no:cacheprovider experiments/duplicate_bounded_colab_v1/test_handoff.py` ? **4 passed** (0.3s).
- Cwd `Filly/backend`: `-B -m pytest -q -p no:cacheprovider tests/test_compare_duplicate_candidate.py` ? **8 passed** (0.39s).
- Cwd `Filly/backend`: `-B -m pytest -q -p no:cacheprovider tests/test_diagnose_duplicate_inference.py tests/test_duplicate_diagnostic_summary.py` ? **9 passed** (0.15s).

No optimizer steps were executed. In particular, the two continuation fake-model optimizer tests were not run. All other tests above use source/config/fixtures/scoring only; the frozen real dataset was not rebuilt.

Scoped `git diff --check -- <task files>` and cached checks passed for GEG/GEC. FILLY uses `git -c core.whitespace=cr-at-eol diff --cached --check -- <task files>` for existing CRLF files; direct text scanning found zero actual trailing whitespace. No files were rewritten for line endings.

The previous broad `test_gate4_finalization.py` import-time syntax error is unrelated and its file was not modified. AST parsing passed during finalization; that does not claim a full import/test-suite pass. The broad suite was not rerun.

## Commit(s)

- **Grammar-Error-Generator** ? SHA `5ea67f0ba8a96fb2207b29f11c86f130fa2282be`; message: `feat: bounded duplication mix`.
- **Grammar-Error-Correction** ? SHA `a2ea71d96ffc12434966673f24cbeae812f2a242`; message: `feat: bounded duplication mix`.
- **Filly** ? SHA `f16d0fbb4866c624267fe6b4a8b6c1b66870b7b3`; message: `feat: bounded duplication mix`.

For each repository, post-commit `git log -1 --oneline`, `git show --name-status --oneline HEAD`, `git show --stat HEAD`, and `git status --short` were captured in the companion JSON audit. Commit file lists match the exact 3/20/14 allowlist; indexes are empty.

## Colab Reproducibility

Notebook, committed runbook, local ZIP, frozen mixed TRAIN/manifest/config, DEV and Stage 3 parent reference all exist. Required source dependencies are committed. All 53 archived Python source paths are present in the GEC commit. No model checkpoint was committed.

Frozen ZIP SHA: `303d820d1751b7efcc214a26fd18859e4487d4125268adfb64dbcfdc6a3433aa`.

Reviewed GEC task commit: `a2ea71d96ffc12434966673f24cbeae812f2a242`. The archive records base HEAD `c054c64c15d665d13f152bc495bd58ee84b1c1d1` plus the exact then-dirty worktree/per-file hashes; this is historical provenance, not an old checkout pin. The notebook loads and hashes that frozen archive, rather than cloning a moving branch. Its required source matches the committed files modulo line endings. The archive also preserves an unrelated modified CLI snapshot which the notebook never invokes; that CLI edit remains uncommitted. No ZIP/data rebuild or notebook pin change was needed, and no amend occurred.

## Remaining Worktree

**DIRTY ? unrelated/generated work preserved** in all three repositories. Remaining categories include historical GEG audit/demo outputs; unrelated GEC CLI/CPU-defense work; existing FILLY backend/frontend/config/normalizer edits and bytecode; prior investigation data/logs/reports; local experiment audit snapshots and generated Parquet/ZIP/cache artifacts. Originally dirty tracked-file bytes match their starting hashes.

## Safety Confirmation

No canonical Stage 3 dataset was overwritten. Production best.pt was neither modified nor committed. No optimizer steps, training, candidate creation, data rebuild or inference were performed by this Git-finalization task. No unrelated work was discarded or intentionally committed. No history was rewritten. Nothing was pushed.

The companion `bounded_duplication_git_finalization.json` retains full baseline/status/diff-stat/staged-review/post-commit outputs, exact allowlists, artifact hashes, preservation results and the new commit mapping. Both finalization reports remain local audit artifacts rather than being included in their own commits.
