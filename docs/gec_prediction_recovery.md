# Inference prediction recovery

The V2 failure was a vocabulary-valid split prediction whose payload (`pa rin`)
did not concatenate to the source token (`nanaman`). The strict transform decoder
correctly rejected it; the service previously allowed that rejection to abort
inference. The regression uses the supplied sentence and prediction with a fake
predictor, without loading a checkpoint or running a DEV evaluation.

Recovery belongs to the inference service. Strict transformation primitives remain
unchanged and continue rejecting illegal operations. Successful strict replay must
retain its corrected text, effective labels, and exact change records.

## Compatibility and audit

`GECIteration.labels` describes effective replay. Default-empty rejection diagnostics
are additive to the Python pass dataclass; existing positional constructors remain
valid. Each rejected slot retains its raw predicted label, source token, effective
KEEP label, reason, and paragraph-relative token index. Raw predictions can be
reconstructed by overlaying these records on effective labels, including consumed
DELETE slots. Predictor results are not mutated.

When a result has rejections, existing result metadata carries the records and their
iteration numbers, allowing the existing HTTP metadata mapping to expose them
without changing response schemas. Successful results retain existing metadata.
Clients that enumerate every Python dataclass field may observe the additive field.

## Atomic operation policy

A bounded merge is one logical operation: its leader and predicted DELETE slots
inside the declared source span become KEEP together on rejection. Oversized
widths claim only available slots. Non-DELETE predictions remain independent;
DELETEs owned by a structurally valid inner merge remain with that inner merge.
Width-zero hyphen removal is a single-token operation. A malformed width has no
determinable claimed span and is treated as a singleton; checkpoint vocabulary
validation normally rejects malformed forms before inference.

Raw gap operations similarly retain their immediately consumed DELETE run as a
unit. Isolated probes run against the full source sentence with unrelated labels
set to KEEP, using strict replay rather than duplicated transform rules. After
source-invalid operations are removed, strict replay checks the combined effective
sequence again. A deterministic conflict search handles remaining interaction
failures by rejecting one whole operation and retrying, preserving other operations.
Only `UnsupportedEditLabel` enters recovery; other exceptions propagate.

## Scope

No training, checkpoint modification, production `best.pt` modification, DEV run,
final TEST access, push, frozen metric/artifact change, Colab handoff rebuild, or
modification of the failed historical Colab run is part of this task.

## Validation (2026-11-16)

Backend commands ran from `Filly/backend` with these environment settings:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH='.'
$env:FILLY_REAL_GEC_TESTS='0'
.\.venv\Scripts\python.exe -B -m pytest --version
# pytest 9.1.1
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_gec.py tests/test_gec_segmentation.py
# Before edits: 68 passed, 2 skipped.
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_gec_prediction_recovery.py
# Initial suite: 13 passed. Final expanded suite: 16 passed.
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_gec.py tests/test_gec_segmentation.py tests/test_alignment.py tests/test_api.py
# 86 passed, 2 skipped, 3 failed (preexisting API default mismatch).
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_gec_prediction_recovery.py tests/test_gec.py tests/test_gec_segmentation.py tests/test_alignment.py
# Final affected suite: 93 passed, 2 skipped.
```

The 16 new tests cover the supplied regression; valid split/merge; preserved valid
transforms and merges beside invalid predictions; atomic, oversized, incomplete
and nested merges; another source-dependent transform; raw-gap replay; unchanged
success metadata; global token indices; per-iteration metadata; consistent replay
and change traces; strict rejection; RuntimeError propagation on initial replay
and inside recovery; and synthetic conflict/raw-gap rejection probes. Reviewers
found no natural individually-valid operation pair causing a raw-patch conflict;
synthetic probes exercise those defensive branches explicitly.

From `Grammar-Error-Correction`, with bytecode disabled:

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_transform_remediation.py tests/test_model_integration.py
# Environment failure: this venv has no pytest; no tests collected.
$env:PYTHONPATH='src'
& '..\Filly\backend\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider tests/test_transform_remediation.py tests/test_model_integration.py
# 43 passed, 38 subtests passed.
& '..\Filly\backend\.venv\Scripts\python.exe' -B -m pytest -q -p no:cacheprovider tests/test_model_training_inference.py -k 'inference_maps_one_label_per_word or min_error_probability'
# 2 passed, 11 deselected. Only predictor tests selected; no training executed.
```

### Preexisting API failures

`test_health_routes_report_ready_services`,
`test_gec_route_runs_five_dependent_passes_without_normalizing`, and
`test_analyze_runs_normalization_before_gec_and_preserves_safe_suggestions`
expect five iterations, while the preexisting dirty configuration selects one.
The same three failures reproduced against saved pre-fix service source loaded
in memory, leaving the working tree unchanged. Exact reproducer, from
`Filly/backend`, with the backend environment above:

```powershell
@'
import os, pathlib, pytest
import app.services.gec as gec
baseline=pathlib.Path(os.environ['TEMP'])/'filly-inference-fix'/'gec-before.py'
exec(compile(baseline.read_bytes(), gec.__file__, 'exec'), gec.__dict__)
raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','tests/test_api.py::test_health_routes_report_ready_services','tests/test_api.py::test_gec_route_runs_five_dependent_passes_without_normalizing','tests/test_api.py::test_analyze_runs_normalization_before_gec_and_preserves_safe_suggestions']))
'@ | .\.venv\Scripts\python.exe -B -
# 3 failed, same assertions (1 != 5), confirming preexisting behavior.
```

API runs also emitted an existing Starlette/httpx deprecation warning. Unrelated
configuration and API tests were preserved.

## Review and equivalence

A read-only planner proposed service-only recovery. An implementation worker
added the fix/tests. Reviewer 1 and an independent adversarial reviewer approved
the final patch. Findings resolved before finalization:

- A valid merge initially lost its own reserved DELETE slots during isolated
  probing. Ownership was repaired and a mixed valid-merge/invalid-transform
  regression added.
- Conflict recovery initially discarded every operation in a minimal failing
  set. It now rejects only the highest-source-index logical group and retries.
  The source index is explicit because search partitions can reorder candidates.
- Unexpected-exception coverage now fails inside a recovery probe as well as on
  initial replay.

`git diff -- backend/app/services/gec_checkpoint/transforms.py` is empty. Direct
strict primitive and replay tests continue requiring UnsupportedEditLabel for
illegal operations. The related repository was not edited.

When legacy strict replay succeeds, the first strict call returns the same text
and original label tuple without entering recovery. Unchanged `_change_records`
then receives identical text, labels, probabilities and iteration. This supports
exact output/label/change equivalence for successful legacy paths, including
Parent/V1 histories. Rejection metadata is absent on that path. No DEV rerun or
frozen-artifact/metric change was needed or performed.

## Git preservation

Initial status: 30 tracked dirty entries, 84 untracked status entries, empty index.
Initial full unstaged/cached diffs, status and tracked-dirty hashes were saved under
`%TEMP%/filly-inference-fix`. The preexisting `DEFAULT_ITERATIONS=1` change remains
in the working tree and is excluded from the fix commit. All other preexisting
tracked dirty hashes remained identical; existing untracked content was not
edited. Only `gec.py`, the new focused test file and this document belong to the
fix. No checkpoints, datasets, predictions, caches, notebooks or archives are
included.
