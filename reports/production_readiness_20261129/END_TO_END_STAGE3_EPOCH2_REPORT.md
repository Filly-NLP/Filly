# Real-weight Stage 3 API and end-to-end validation

Status: `END_TO_END_STAGE3_EPOCH2_VALIDATION_COMPLETE`.

The documented application lifespan started successfully with the migration flags set for this validation, the unified normalizer, and the real canonical epoch 2 checkpoint. The run used the CPU and Transformers 5.22.1 overlay. Startup took 12.885 seconds. The loaded service reported run `stage3_train_v2_20261123T054508Z_6c3a645b`, 1,916 labels, and revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`; the checkpoint SHA-256 was `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`.

All 100 source-only inputs matched frozen normalizer output and selected operation, and the exact normalized string reached GEC on all 100. The full `/api/v1/analyze` and GEC-only `/api/v1/gec` outputs matched on all 100. GEC changed 72 final outputs. The sample contains 50 synthetic and 50 manual rows, 34 slang, 34 abbreviation, 32 spelling variation, five examples from each of nine labeled GEC families, 48 selected curated operations, five selected automatic N-gram operations, 47 zero-operation rows, and three suppressed overlapping automatic proposals. Across the sample, 36 rows changed in both normalization and GEC, 17 by normalization only, 36 by GEC only, and 11 by neither.

API checks passed for `/api/v1/normalize` with the loaded GEC method patched to fail if invoked, 100 `/api/v1/analyze` requests, 100 `/api/v1/gec` requests, legacy `/api/analyze` response shape, malformed input (422), and the 5,000-character limit (5,000 spaces accepted; 5,001 rejected with 422).

Warm full analyze latency was 0.288 seconds p50 and 0.387 seconds p95, with measured sequential throughput of 3.27 requests per second. GEC-only latency was 0.289 seconds p50 and 0.436 seconds p95, with 3.37 requests per second. On the same 100 inputs repeated twice, unified normalizer latency was 0.644 ms p50 / 2.347 ms p95 and legacy normalizer latency was 0.252 ms p50 / 1.878 ms p95. The unified path's p50 was about 2.55 times legacy, a 0.39 ms absolute increase; GEC dominated request time.

The application loaded one GEC service during startup and kept using the same service through the requests; there was no per-request model reload. An eight-request, two-worker full-pipeline probe produced deterministic outputs matching serial runs. This small probe does not establish high-load capacity.

The app process did not have `psutil`, so in-process RSS before/after and peak memory were not measured. External Windows process snapshots during the run showed a working set between 1,818,308,608 and 1,831,268,352 bytes (about 1.70 GiB); these point-in-time observations are not a peak. CUDA was unavailable.

The 100 rows were selected deterministically from the authorized 9,099-row development/evaluation artifact. Only source text and non-target metadata columns were read; no target/reference columns or sealed TEST_v2 data were accessed. The detailed row artifact is [END_TO_END_STAGE3_EPOCH2_VALIDATION.parquet](END_TO_END_STAGE3_EPOCH2_VALIDATION.parquet), and the measurements are in [end_to_end_stage3_epoch2_summary.json](end_to_end_stage3_epoch2_summary.json).
