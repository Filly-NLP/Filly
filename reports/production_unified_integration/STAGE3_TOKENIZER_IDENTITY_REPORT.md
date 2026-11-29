# Stage 3 tokenizer identity verification

Verdict: `STAGE3_TOKENIZER_IDENTITY_VALID`

The tokenizer assets used by the strict Stage 3 loader identify the canonical model snapshot and match its frozen asset manifest. This verifies tokenizer identity for the opt-in `stage3_epoch2` profile; it does not resolve the separate repository dependency mismatch.

## Checkpoint and tokenizer provenance

The strict production loader pins model ID `jcblaise/roberta-tagalog-large` at revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`. Its `AutoTokenizer.from_pretrained` call passes that revision, `use_fast=True`, and `add_prefix_space=True`. The runtime derives the revision from the tokenizer's own cached asset paths, checks that they all refer to this one Hugging Face snapshot, and verifies each of the six files below before loading the encoder config. The canonical Stage 3 checkpoint identity is recorded separately in [STAGE3_EPOCH2_IDENTITY_AND_INTEGRATION.md](STAGE3_EPOCH2_IDENTITY_AND_INTEGRATION.md): `epoch_002.pt`, SHA-256 `90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449`, run `stage3_train_v2_20261123T054508Z_6c3a645b`, epoch 2, 1,916 labels, and label-vocabulary SHA-256 `bdd25157621dbefc05b1f312c297222f0a5291bf913f5139927b74e466f7e747`.

I called the production loader's `_stage3_tokenizer_snapshot_path` and `_verify_stage3_tokenizer_assets` helpers with the loaded tokenizer. The helpers accepted the exact pinned snapshot and verified all six expected hashes successfully. The files were read from:

`C:\Users\admin\.cache\huggingface\hub\models--jcblaise--roberta-tagalog-large\snapshots\acb6b204dfb1afdd7476eae5da234cbcf8899846`

Each computed SHA-256 matched the expected value in `reports/mock_defense_colab_eval_20261119/tokenizer_reference/asset_sha256.json`:

| Asset | SHA-256 | Match |
|---|---|---|
| `config.json` | `a42c8a4bb706380fbedcf43011ec251b7a58c8813a253b82519ddc1dba2ca9c8` | yes |
| `merges.txt` | `59c36608e829462775c973a147031e06fa114e7e770d13aec29b5e5bd9d24941` | yes |
| `special_tokens_map.json` | `c611b1f7d416eb001ee4f293d903ea8c88e703463f1d403f1866a0352743fd00` | yes |
| `tokenizer.json` | `cabd3923e6ea36f893a795cb969cf8b5ea46a8dde52f3a18732353fb88c22b73` | yes |
| `tokenizer_config.json` | `ce9d55aa41f019c341fa67a0135192816078cea8c1559e80d6037095bf9f3cad` | yes |
| `vocab.json` | `1f0873d47572ac985178c802762781b0f602e55e66a5dfd32e852d8599a3438a` | yes |

## Loaded tokenizer behavior

I loaded the tokenizer only, using the isolated Transformers 5.22.1 package overlay used for the canonical Stage 3 runtime. No model weights were loaded during this inspection. The tokenizer reported:

- Class: `transformers.models.roberta.tokenization_roberta.RobertaTokenizer`, with `is_fast == true` and fast-tokenizer `word_ids()` support.
- Vocabulary: 30,000 base entries; `len(tokenizer) == 30,000`.
- Prefix-space mode: enabled (`add_prefix_space == true`), as required by the Stage 3 loader.
- Special tokens: `<s>`/`<cls>` ID 0, `<pad>` ID 1, `</s>`/`<sep>` ID 2, `<unk>` ID 3, and `<mask>` ID 4.
- Padding: right padding with the model's pad ID 1; padding positions receive attention-mask value 0.
- Encoder limit: `config.json` declares 514 positional embeddings. The tokenizer's generic `model_max_length` value is a very large sentinel, so the GEC predictor uses the encoder limit instead.
- Truncation: production inference requests `truncation=False`; the predictor raises an error if encoded input exceeds the encoder limit rather than silently dropping source tokens.

As a deterministic tokenizer smoke check, `Ako ay masaya.` produced the RoBERTa tokens `ĠAko`, `Ġay`, `Ġmasaya`, `.` and IDs `[0, 2307, 306, 3169, 18, 2]` including `<s>` and `</s>`. Pretokenized correction tokens produced word IDs `[null, 0, 1, 2, 3, null]`, preserving the four input words for tag alignment.

## Canonical inference comparison

The production and canonical Stage 3 implementations both request a fast prefix-space tokenizer at the pinned revision and use the same word-aligned predictor behavior: `is_split_into_words=True`, `padding=True`, and `truncation=False`, followed by a hard length check against the model's positional limit. The existing real-weight comparison on ten source-only DEV_v2 examples reports exact tokenization agreement on all 10 rows for both one-pass and five-pass traces; it also reports exact pass output and final output agreement. See [STAGE3_GEC_PARITY_REVIEW.md](STAGE3_GEC_PARITY_REVIEW.md) and [stage3_dev_gec_parity_summary.json](stage3_dev_gec_parity_summary.json). No sealed TEST_v2 data was accessed.

## Runtime limitation

The primary backend interpreter currently has Transformers 5.16.1. Its strict Stage 3 loader checks the exact Transformers version before calling `AutoTokenizer`, so the default backend environment fails clearly before loading this tokenizer. The tokenizer inspection above used the available isolated 5.22.1 overlay; the earlier real-checkpoint smoke and bounded parity record also used 5.22.1. The dependency contract still needs to be made reproducible from repository dependency files before production activation.
