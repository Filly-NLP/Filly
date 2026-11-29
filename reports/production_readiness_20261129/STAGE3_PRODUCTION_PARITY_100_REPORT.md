# Stage 3 production parity on 100 DEV_v2 inputs

Verdict: `STAGE3_PRODUCTION_PARITY_100_VALID`

Production `GECService` and the separate canonical Stage 3 wrapper each ran the same 100 source-only DEV_v2 inputs through exactly one pass. The cohort contains 50 rows in each `is_errorful` source stratum, selected deterministically by SHA-256 ranking of `pair_id`; only `pair_id`, `source_text`, and `is_errorful` were read from the dataset. The model received raw source text directly; normalization was not part of this GEC-only parity run.

Source DEV_v2 SHA-256: `f35e1a8bbcd5f6c83975ce522a641925f7b56b17b0461806a76043752326449a`. TEST_v2 accessed: `False`.
Checkpoint: `C:\Users\admin\Downloads\epoch_002.pt`; SHA-256 `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`; run `stage3_train_v2_20261123T054508Z_6c3a645b`, epoch 2, 1916 labels; label vocabulary SHA-256 `bdd25157621dbefc05b1f312c297222f0a5291bf913f5139927b74e466f7e747`; encoder revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`.
Runtime: Transformers 5.22.1 in production and 5.22.1 in canonical; both ran on CPU.

| Comparison | Exact agreements |
|---|---:|
| Exactly one pass | 100/100 |
| Per-pass input text | 100/100 |
| Input and output tokenization | 100/100 |
| Predicted tag sequence | 100/100 |
| Pass output text | 100/100 |
| Final output text | 100/100 |

The production engine changed 44/100 inputs. Character lengths ranged from 18 to 262 (mean 132.17). Row-level comparisons are in `stage3_dev_gec_parity_100_summary.json`; the two engine receipts preserve token and label traces.

This validates implementation parity for this deterministic DEV_v2 sample only. It does not evaluate correction quality or cover normalized end-to-end behavior; the sample is source-stratified and capped at 300 characters.
