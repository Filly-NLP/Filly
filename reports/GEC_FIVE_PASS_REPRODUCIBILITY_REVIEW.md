# Five-Pass Reproducibility Review

**Verdict: PASS for the bounded five-pass reproducibility and artifact-integrity scope.** This review independently checked the completed five-pass run against its frozen sample, prior P1 artifacts, pinned model/data, run facts, and offline metric outputs. It did not rerun model inference or assess linguistic quality beyond the reported metrics.

## Sample and P1 reuse

The final prediction file has 5,197 unique pair IDs, exactly matching the frozen manifest and prior single-pass prediction file. Each row's source, target, and generation tag match the manifest; P0 equals SOURCE, and P1 output equals the stored single-pass output for all 5,197 rows. The manifest SHA256 is `311e23cc54f029e9fb61e5235f50c21c51f5224f024cfb2fb280839480cdd4e0`.

The parity probe is the deterministic 100 lowest SHA256 ranks of `42\0five-pass-equivalence\0<pair_id>` within that manifest. I independently regenerated its IDs and order; they match the facts file. Probe parity is 100/100 for output and 100/100 for labels, so the recorded P1 reuse gate passes. The sample has 2,250 priority, 1,447 other-errorful, and 1,500 identity rows, covering 39 error types. All P2–P5 output fields are populated and every pass error field is blank.

## Pinned artifacts and preservation

Direct SHA256 checks match the run facts for the dataset (`999d7007ca9bae8a9fbfdb623a603e9163c3044b3f1741a237442a8d35fca94f`), checkpoint (`4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09`), manifest, and inference trace. The six delivered prediction/metric artifacts match their recorded output hashes. All 112 protected-file hashes match before, after, final facts, and current files. The nine protected single-pass artifacts also match their before/after bindings and current hashes.

## Pass and metric reconciliation

I recomputed source-relative TP/FP/FN and exact-match counts from the 5,197 prediction rows using the repository's offline edit-count routine. Both stratified and population-weighted results match the iteration CSV and metrics JSON for all five passes; every pass represents total population weight 150,000. The 39 tag-metric rows reconcile to the 3,697 errorful rows.

| Pass | Weighted TP / FP / FN | Weighted F0.5 | Exact rows |
|---|---:|---:|---:|
| P1 | 104,834.98 / 10,823.8067 / 21,557.82 | 0.889898 | 4,444 |
| P2 | 105,197.5133 / 16,282.4867 / 21,195.2867 | 0.859018 | 4,308 |
| P3 | 105,197.5133 / 16,356.9 / 21,195.2867 | 0.858600 | 4,310 |
| P4 | 105,197.5133 / 16,398.18 / 21,195.2867 | 0.858369 | 4,309 |
| P5 | 105,197.5133 / 16,356.9 / 21,195.2867 | 0.858600 | 4,310 |

These P1 values use `original_source_relative_output_edit_sets`; they are separate from the earlier label-based P1 metric. The run facts record CPU FP32, batch size 8, all five passes complete, no output errors, and a conservative projected runtime of 4,106 seconds under the 7,200-second cap.

## Execution provenance and limits

The delivered harness hash is `5817be55a53e98fc2b34f3231e021552f8577c11b15a7663bc7715a6920e49b0`. The provenance note explicitly labels the launched-source snapshot as reconstructed rather than a contemporaneous byte capture. It records two post-launch reuse-predicate edits; both versions select reuse on the observed 100/100 output and label parity, with inference and scoring inputs unchanged. The first fixed-layout pilot was aborted before full inference and is excluded; this verdict covers the corrected final run, which preserves original SOURCE sentence slots and gaps.

The pass verdict establishes consistency and preservation for this diagnostic sample and recorded procedure. It does not establish broader population quality or independent reproducibility on a second machine.

**Checked artifacts:** [run facts](GEC_FIVE_PASS_FACTS.json), [predictions](GEC_FIVE_PASS_PREDICTIONS.csv), [metrics](GEC_FIVE_PASS_METRICS.json), [iteration metrics](GEC_FIVE_PASS_ITERATION_METRICS.csv), [tag metrics](GEC_FIVE_PASS_TAG_METRICS.csv), [execution provenance](gec_five_pass_execution_provenance/EXECUTION_PROVENANCE.json).
