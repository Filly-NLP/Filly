# Service and pipeline integration review

## Verdict

`FILLY_END_TO_END_PIPELINE_NOT_VERIFIED`

The application path is wired correctly for the opt-in unified normalizer, and the normalized string is passed directly to GEC. A recording GEC fixture confirmed this through startup and `/api/v1/analyze`. The live canonical Stage 3 model was not loaded or invoked, so this is not an end-to-end model validation and does not meet the requested `FILLY_END_TO_END_PIPELINE_VALID` gate.

## Source review

- Startup in `backend/app/main.py` selects legacy normalization by default. `FILLY_NORMALIZER_MODE=unified` constructs `UnifiedFilipinoNormalizer` through `build_candidate_d_normalizer`; invalid values fail startup. The unified mode rejects a configured DLD-2 token length other than 5.
- `FillyPipeline.normalize` calls the supplied normalizer's compatible `normalize_text` method. `FillyPipeline.analyze` passes `normalization.normalized_text` directly into `_run_gec`; no raw-input bypass exists in that path.
- `/api/v1/normalize` remains normalization-only. `/api/v1/analyze` and `/api/analyze` use the combined path. `/api/v1/gec` intentionally sends submitted text directly to GEC as an explicit GEC-only diagnostic.
- Response models and fields are unchanged. The unified adapter returns the existing `NormalizationItem` shape and original-input offsets.
- The canonical GEC profile remains opt-in (`GECTOR_CHECKPOINT_PROFILE=stage3_epoch2`); default profile remains legacy. The GEC worker has not completed its loader changes/review in this service review. Actual canonical checkpoint load and inference are therefore unverified.
- The normalizer makes a request-local shallow clone and callback sink; the shared callback is not assigned during requests. Callback payloads are copied before storing/forwarding. As with the legacy callback contract, a user callback must be safe for concurrent invocation.

## Runtime checks

`tests/test_unified_startup.py::test_unified_startup_and_exact_gec_handoff` passed. It exercised real application startup and endpoint routing with a recording GEC fixture: `/api/v1/normalize` did not invoke GEC, and `/api/v1/analyze` passed its returned `normalized_text` unchanged as the GEC input.

A focused API compatibility run produced **4 passed, 2 failed**. The failures are `test_gec_route_runs_five_dependent_passes_without_normalizing` and `test_analyze_runs_normalization_before_gec_and_preserves_safe_suggestions`; both expected five iterations but received one. The current pre-existing uncommitted settings change sets `GECTOR_ITERATIONS` default to 1. The route behavior otherwise reached a successful response. This finding should be reconciled with the intended public iteration default before declaring API compatibility.

## Limits

No real Stage 3 inference, tokenizer parity, model output comparison, CPU/CUDA inference check, or actual-weight end-to-end test was run. The local environment is CPU-only with limited free memory, and its installed Transformers version differs from the Stage 3 inference bundle's pinned version. The startup handoff test uses a fixture and proves string routing only. No TEST_v2 data was read.
