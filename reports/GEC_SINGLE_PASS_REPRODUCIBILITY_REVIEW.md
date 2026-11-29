# FILLY GEC single-pass reproducibility review

**Verdict: PASS for the bounded timing benchmark and the required stop decision.** This review covers benchmark reproducibility and artifact integrity. The 150,000-row TEST quality evaluation did not run: the measured runtime estimate exceeded the predeclared four-hour limit.

## Artifact identity and census

I independently recalculated the current file hashes. Both match the pinned values recorded in the benchmark facts:

| Artifact | Expected SHA-256 | Current SHA-256 | Result |
|---|---|---|---|
| `GEC_EVAL_INPUT/final.parquet` | `999d7007ca9bae8a9fbfdb623a603e9163c3044b3f1741a237442a8d35fca94f` | Same | PASS |
| `Filly/best.pt` | `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09` | Same | PASS |

The recorded direct census reconciles to 150,000 unique `synthetic_test` rows from `phase10_final`: 124,500 errorful and 25,500 identity rows. Source/target orientation was verified for all rows, and every registered error type is present (39/39). Identity rows have equal source and target and no correction tag.

The benchmark selection is deterministic: rows are ranked by SHA-256 of seed 42, stratum, and pair ID; the selected set contains 180 errorful rows across all 39 tags and 20 identities. The JSON lists 200 unique IDs. I independently confirmed the prediction CSV contains those same 200 IDs exactly once each.

## Timing and prediction reconciliation

The benchmark used CPU `torch.float32`; CUDA was unavailable. Model loading was recorded once (17.38 seconds). Batch sizes 1, 8, 16, 32, and 64 each produced identical outputs and label lists to batch size 1 on all 200 rows. Batch 8 was selected at 6.0223 dataset rows per second (166.05 ms per row). The rows expand to 204 internal model sentence slots, whose corresponding rate is recorded separately.

Using the selected row rate plus model load, the estimates are 939 seconds for 5,550 rows and 24,924.95 seconds (6.9236 hours) for 150,000 rows. The full estimate exceeds the four-hour limit, and the run status is `STOPPED_AFTER_BENCHMARK_RUNTIME`, as requested.

The prediction CSV has 200 unique rows, is marked `BENCHMARK_ONLY`, and includes no pass-2 through pass-5 fields. Its SHA-256 matches the value in the benchmark JSON. The all-tag CSV has 39 rows with `N=0`, blank quality metrics, and `NOT_EVALUATED_RUNTIME_STOP` for every tag. No benchmark-sample accuracy was presented as a TEST quality result. Full-population prediction count and metric reconciliation are therefore not applicable; full quality inference was not started.

## Protected files and one-pass boundary

The JSON's 112 protected application, GEC source, and generator resource files have identical pre/post hashes. I independently rehashed the pre-run file list against the current workspace: no listed files are missing and no hashes differ. The checkpoint and dataset post-run hashes also match their pre-run pinned values. Training was not performed; the model, checkpoint, and dataset were not modified.

Source inspection confirms the harness calls the predictor once on each original sentence slot in each independent timing trial and never feeds outputs back into inference. `correct_iteratively` is not called. The predictor sets `model.eval()` and uses `torch.inference_mode()`.

The benchmark JSON records the SHA-256 of the delivered harness and notes that post-run hash verification and documentation clarifications were added during or after the live benchmark; it does not claim that the post-edited file hash is the exact hash of the in-memory script used for inference. The inference call path and batch outputs are the evidence for this bounded run.

## Reviewed artifacts

- [Benchmark facts](GEC_SINGLE_PASS_BENCHMARK.json)
- [Timing predictions](GEC_SINGLE_PASS_PREDICTIONS.csv)
- [All-tag quality status](GEC_SINGLE_PASS_ALL_TAG_METRICS.csv)
- [Main evaluation report](GEC_SINGLE_PASS_TEST_EVALUATION.md)
