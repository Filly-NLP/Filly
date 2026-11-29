# Independent end-to-end and service review

Verdicts:

- `FILLY_PRODUCTION_END_TO_END_VALID`
- `FILLY_PRODUCTION_SERVICE_VALID`

I reviewed `validate_end_to_end_api.py`, its source and frozen-row selection, JSONL/Parquet outputs, the summary, the 100-row GEC parity report, and the existing canonical Stage 3 identity report. I did not load a model, change production code, or access TEST_v2.

## End-to-end evidence

The runner verifies the source Parquet SHA-256 before reading only the listed non-target columns. It confirms the 9,099-row source count, maps frozen normalizer outputs by `sample_id`, and deterministically selects 100 rows: 50 synthetic and 50 manual. Its explicit family strata include five examples per each of nine labeled GEC families, plus normalization operation/type strata and pinned automatic/overlap proposals.

The application starts through its FastAPI lifespan with `UnifiedFilipinoNormalizer`, CPU inference, one pass, the strict `stage3_epoch2` profile, and the local 5.22.1 overlay. The reported checkpoint SHA, run ID, epoch, label count, and model revision agree with the canonical identity. Each analyze request compares its normalized text and selected operation to the frozen row; it also compares the first returned GEC pass input to the exact normalized text. The recorded results report 100/100 agreement for both frozen normalization and handoff. A separate GEC-only request on every same normalized input matched the full analyze final output 100/100.

The `/api/v1/normalize` check patches the loaded service method to fail if GEC is called. Other checks cover 100 analyze and 100 GEC requests, the legacy `/api/analyze` fields, malformed input, and 5,000/5,001-character boundaries. The row artifact and JSONL traces are present and sized consistently with 100 records. The separate production/canonical model parity comparison also reports exact agreement on 100 source-only DEV_v2 inputs for input, tokenization, labels, pass outputs, and final outputs.

## Service evidence and limits

The measured CPU run reports 12.885 seconds cold startup; full analyze p50/p95 0.288/0.387 seconds and 3.27 sequential requests/second; GEC p50/p95 0.289/0.436 seconds and 3.37 requests/second. Unified normalization p50 was 0.644 ms versus legacy 0.252 ms, an absolute median difference of 0.392 ms. This is a small overhead relative to GEC request time. The runner checks reuse of one service object and compares eight two-worker concurrent outputs against serial outputs; all matched.

Memory is a limitation of the evidence: `psutil` was unavailable, so there is no in-process before/after or peak RSS. External process snapshots during the run were 1,818,308,608–1,831,268,352 bytes working set, not a peak. CUDA was unavailable. The concurrency check is eight requests across two workers and does not establish capacity under sustained load. These limits are reported clearly; they do not reveal an observed startup-per-request issue, nondeterminism, or impractical CPU latency in the tested configuration.

The runner explicitly sets migration flags and the temporary Transformers 5.22.1 overlay. Therefore this review validates the real-weight candidate path and API behavior; it does not validate ordinary defaults or a fresh environment. Those remain separate dependency/default gates.
