# Bounded Stage 3 GEC parity review

Verdict: `STAGE3_GEC_PARITY_VALID`

Compared production `GECService` with the separate canonical Stage 3 bundle service on 10 source-only DEV_v2 rows (five errorful and five identity-source rows). Each engine received exactly the output of the production Candidate D unified normalizer. No target, tag, or TEST_v2 columns were loaded.

Checkpoint: `C:\Users\admin\Downloads\epoch_002.pt` (SHA-256 `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`); run `stage3_train_v2_20261123T054508Z_6c3a645b`, epoch 2, 1916 labels, revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`.

| Comparison field | One pass | Five passes |
|---|---:|---:|
| pass count equal | 10/10 | 10/10 |
| input text equal | 10/10 | 10/10 |
| tokenization equal | 10/10 | 10/10 |
| labels equal | 10/10 | 10/10 |
| pass outputs equal | 10/10 | 10/10 |
| final output equal | 10/10 | 10/10 |

Runtime: production Transformers 5.22.1; canonical Transformers 5.22.1; both CPU.

The JSON summary contains every row's normalized input, one-pass and five-pass input/output texts, token sequences, predicted labels, and comparison flags. This bounded DEV_v2 result establishes inference parity only for these ten examples and does not make a model-quality claim.
