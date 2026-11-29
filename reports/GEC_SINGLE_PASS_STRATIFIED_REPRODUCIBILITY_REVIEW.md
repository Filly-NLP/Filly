# FILLY GEC stratified single-pass reproducibility review

**Verdict: PASS.** The frozen artifacts, deterministic sample, inference outputs, weighted metric counts, and protected-file checks reconcile. This is a stratified diagnostic sample, not a direct evaluation of all 150,000 rows.

## Frozen artifacts and deterministic sample

I independently recalculated the current dataset and checkpoint SHA-256 values; each matches the pinned value in the run facts and its post-run hash:

| Artifact | SHA-256 | Result |
|---|---|---|
| `GEC_EVAL_INPUT/final.parquet` | `999d7007ca9bae8a9fbfdb623a603e9163c3044b3f1741a237442a8d35fca94f` | PASS |
| `Filly/best.pt` | `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09` | PASS |

The frozen-test census is 150,000 unique rows: 124,500 errorful, 25,500 identity, and 39/39 registered tags. I independently scanned the Parquet file and recomputed the seed-42 SHA-256 ranks within each stratum. The manifest's IDs exactly match the lowest-ranked eligible rows for every tag and the identity stratum; its 5,197 IDs are unique and carry seed 42.

All 15 priority tags supplied their full 150-row quotas (2,250 total). The 24 other tags supplied 1,447 of 1,800 requested rows. Six rare-tag shortfalls total 353: `$REPLACE_roon` 3, `$MERGE_HYPHEN` 61, `$TRANSFORM_SPLIT_HYPHEN` 72, `$TRANSFORM_SPLIT_SPACE` 69, `$CHANGE_PUNC_EMARK` 74, and `$CHANGE_PUNC_PERIOD` 74. All available examples were used, without substituting another tag. The identity quota is 1,500, so the final population is 5,197 rows.

The sample manifest SHA-256 is `311e23cc54f029e9fb61e5235f50c21c51f5224f024cfb2fb280839480cdd4e0`; the current file hash matches the run facts. The manifest was frozen before inference began.

## Inference and output reconciliation

The run facts identify one pass, batch size 8, CPU, and `torch.float32`. The prediction CSV contains 5,197 unique pair IDs and exactly matches the manifest ID set. I reconciled each of the 39 tag metric Ns to the prediction CSV and the directly verified tag populations. All 5,197 rows have `inference_passes=1`; there are zero output-application errors.

The prediction CSV, all-tag metrics CSV, and inference trace hashes match the recorded SHA-256 values:

- Predictions: `a08b7ca5c495aac3a00b753d7afd26a2dcb1518f8bf76462519ffa5ca57fb8ca`
- Tag metrics: `7704e5833b7c94fc7a62360b241843ca92d7ff8b74fb5e33b8af7482c4b0f242`
- Trace: `20a903a885ae623625fa300517cb6977563ba13f77f7dd302de163cb86cbcf43`

## Metric-count reconciliation

I rebuilt the label counts from the prediction CSV and independently recomputed P/R/F0.5. The stratified totals are TP=3,055, FP=376, FN=675, yielding precision 0.890411, recall 0.819035, and F0.5 0.875158. They match the metrics JSON.

Applying each row's population weight (`tag population N / sampled N`) gives TP=102,953.9933, FP=11,387.4200, and FN=22,119.8067. From those summed counts, the population-weighted precision is 0.900409, recall 0.823146, and F0.5 0.883817. These match the metrics JSON; the row weights sum to 150,000 within floating-point tolerance. The report derives F0.5 from weighted TP/FP/FN rather than averaging tag F0.5 scores.

## Protected files and run boundary

The before, post-inference, and final protected snapshots each contain 112 files and match exactly. I also recalculated the current hashes for all 112 files against the pre-run snapshot; none are missing or changed. Direct current hashes and recorded post-run hashes for the checkpoint and dataset also match their pins.

The reviewed harness uses the selected batch size and does not call `correct_iteratively`; all emitted prediction rows record one inference pass. The 5,197-row evaluation completed in 949.85 seconds from preparation start through offline scoring, including 842.02 seconds of inference. No training ran, and the production model, checkpoint, and dataset remained unchanged.

## Reviewed artifacts

- [Final evaluation](GEC_SINGLE_PASS_FINAL_EVALUATION.md)
- [Run facts and hash inventory](GEC_SINGLE_PASS_STRATIFIED_FACTS.json)
- [Sample manifest](GEC_SINGLE_PASS_SAMPLE_MANIFEST.csv)
- [Predictions](GEC_SINGLE_PASS_PREDICTIONS.csv)
- [All-tag metrics](GEC_SINGLE_PASS_ALL_TAG_METRICS.csv)
- [Aggregated metrics](GEC_SINGLE_PASS_STRATIFIED_METRICS.json)
