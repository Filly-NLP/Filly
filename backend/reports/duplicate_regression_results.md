# Regression results

All commands use backend `.venv/Scripts/python.exe -B`,
`PYTHONDONTWRITEBYTECODE=1`, `GECTOR_LOCAL_FILES_ONLY=true`, and
`-p no:cacheprovider`. No real-checkpoint opt-in tests were enabled.

## Initial focused baseline

```
python -B -m pytest tests/test_gec.py tests/test_gec_segmentation.py tests/test_evaluation_engine.py tests/test_evaluation_cli.py -q -p no:cacheprovider --basetemp reports/duplicate-baseline-pytest
```

98 passed, 2 skipped in 45.74 seconds; exit 0.

## Broader backend baseline

```
python -B -m pytest tests -q -p no:cacheprovider --basetemp reports/duplicate-backend-pytest
```

3 failed, 142 passed, 2 skipped, 1 warning in 127.27 seconds; exit 1.
All failures concern the pre-existing one-pass default versus API tests expecting
five:

- `test_health_routes_report_ready_services`: iterations 1 versus 5.
- `test_gec_route_runs_five_dependent_passes_without_normalizing`: 1 versus 5.
- `test_analyze_runs_normalization_before_gec_and_preserves_safe_suggestions`:
  1 versus 5.

The test run preceded all investigation implementation changes. Neither existing
configuration nor existing API tests were modified to hide these failures.
The warning is Starlette's existing TestClient/httpx deprecation.

## Explicit five-pass API check

```
$env:GECTOR_ITERATIONS='5'
python -B -m pytest tests/test_api.py -q -p no:cacheprovider --basetemp reports/duplicate-api-five-pytest
```

12 passed, 1 warning in 43.80 seconds. This establishes that the three broader
baseline failures are configuration expectations; no production default was
changed. The environment override applies only to this test subprocess.

## Existing GEG tests

In `Grammar-Error-Generator`, using its own virtual environment:

```
python -B -m pytest tests/test_phase5_8.py tests/test_remediation_core.py tests/test_gec_dataset_contract.py -q -p no:cacheprovider --basetemp ../Filly/backend/reports/duplicate-geg-pytest
```

25 passed in 24.20 seconds; exit 0.

## Existing GEC tests

The GEC environment has no pytest (`No module named pytest`, exit 1). Its
existing unittest suites were run directly, without installing dependencies:

```
$env:PYTHONPATH='src'
python -B -c "import unittest; loader=unittest.TestLoader(); suite=unittest.TestSuite(loader.discover('tests',pattern=p) for p in ['test_data_tagging.py','test_tagged_dataset.py','test_model_training_inference.py','test_streaming_evaluation_artifacts.py']); result=unittest.TextTestRunner(verbosity=1).run(suite); raise SystemExit(not result.wasSuccessful())"
```

36 tests passed in 0.377 seconds; exit 0. Covers executable tag construction,
first-subword supervision, confidence decoding, and evaluation artifacts.

## New investigation regression suites (final combined run)

```
python -B -m pytest tests/test_duplicate_evaluation.py tests/test_diagnose_duplicate_inference.py tests/test_duplicate_data_audit.py tests/test_duplicate_diagnostic_summary.py tests/test_duplicate_near_overlap.py -q -p no:cacheprovider --basetemp reports/duplicate-focused-final-pytest
```

25 passed in 0.44 seconds; exit 0. Includes the actual candidate-discovery and
gold-replay path, deterministic selection, two-copy scoring ambiguity, incomplete
trace rejection, collateral edit accounting, duplicate-data metadata and label
replay, and indexed near-overlap comparison with a brute-force oracle.

The independent stress gold audit verifies all 120 final cases: 100 single-DELETE
exact replays and 20 all-KEEP identities; zero final alignment failures. The
earlier rejected candidate is retained as preparation evidence and was rejected
before inference, independently of model output. No subword or production
five-pass implementation was modified.

## Final import-isolation regression and broader verification

The first combined backend run exposed three collection errors because the new
audit test temporarily prepended GEG's repository root, whose regular `scripts`
package shadowed the backend's existing namespace package. The new audit/test
imports now restore their original search paths; no existing normalization or
backend application module was changed. An explicit import-isolation regression
was added for the existing `scripts.evaluate_normalizer` module.

With `GECTOR_ITERATIONS=5`:

```
python -B -m pytest tests -q -p no:cacheprovider --basetemp reports/duplicate-all-five-final2-pytest
```

171 passed, 2 skipped, 1 warning in 41.48 seconds; exit 0. This broader run
included the identity-repeat test added after the earlier 25-test focused run.
After adding the final import-isolation test, the same focused five-file
command above using `--basetemp reports/duplicate-focused-final2-pytest` gives
**27 passed in 0.50 seconds**, exit 0. No production implementation changed
between those checks.

The final reviewer suggested binding future run inputs to the prepared case
manifest before loading weights. The new diagnostic runner now accepts
`run --manifest`, checks the pinned DEV/checkpoint identities and exact case
filename/hash, and rejects altered bytes or non-DEV provenance. The already
completed real run was not repeated. The sealed case manifest also passes the
new guard directly. The final focused five-file run using
`--basetemp reports/duplicate-focused-final3-pytest` is **28 passed in 0.40
seconds**, exit 0. This is the final focused result.

Whitespace checks: global FILLY `git diff --check` exits 2 on pre-existing
dirty-file CRLF/trailing-whitespace diagnostics; GEC and GEG exit 0. Scoped
investigation `git diff --check -- <new task files>` exits 0, and direct scanning
also finds no trailing spaces/tabs in the new untracked files. See
`duplicate_checks.json`. No unrelated whitespace was changed.
