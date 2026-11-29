# FILLY GEC all-error-type evaluation

**Status: BLOCKED at `pyarrow`. pyarrow is required to inspect the frozen Parquet file No model scores were produced.**

## 1. Objective and scope

Evaluate the current FILLY GEC service on the frozen synthetic test set across all supported Balarila Table-2 types, with deeper reporting for SME-priority groups. SME realism judgments are not used as GEC labels. This run stops at preflight.

## 2. Production path and checkpoint

Planned production entrypoint: `Filly/backend/app/services/gec.py::GECService.correct_iteratively`; five exact service passes; source strings are passed without normalization. Selected checkpoint expected SHA-256 is `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09`. The checkpoint SHA-256 `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09` was direct SHA256 in current preflight. Runtime import/model-load/inference remain unvalidated because data preflight blocks first.

## 3. Frozen test identity and access

Frozen manifest: `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Grammar-Error-Generator\data\phase10-final-1m-r3-20260928\manifest.json` (expected SHA-256 `5a07eb31e98ce5c8b0630640d78c3a3480e18c8ab100e7bd32d9fdc416b6d772`). Frozen test file: `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\GEC_EVAL_INPUT\final.parquet` (expected SHA-256 `999d7007ca9bae8a9fbfdb623a603e9163c3044b3f1741a237442a8d35fca94f`). Current blocker: `pyarrow` — pyarrow is required to inspect the frozen Parquet file. Direct file hashes, Parquet split, and tag counts therefore remain unverified in this run.

Known historical population is 150,000 rows: 124,500 errorful and 25,500 identity rows. These are provenance context, not directly verified evaluation support. Direct rows: 0; direct errorful: 0; direct identities: 0. Per-tag metrics remain N=0 because inference did not run; exact and intended counts are zero; rates and edit scores are unavailable. The metrics CSV contains 39 tag rows and family roll-ups. The predictions CSV has a header only.

## 4. All-type coverage

The checked-in taxonomy has 39 unique tags and 10 families. `ALL_39_TAGS_ACCOUNTED_FOR=YES` for taxonomy coverage. `ALL_39_TAGS_EVALUATED=NO`; the frozen test file could not be opened. Per-tag historical counts are left blank rather than inferred from another dataset.

| error_family | generation_tag | expected_GEC_tag | N | exact/intended rates | notes |
|---|---|---|---:|---|---|
| ng_nang | `$REPLACE_nang` | `$REPLACE_nang` | 0 | unavailable | NOT_EVALUATED |
| ng_nang | `$REPLACE_ng` | `$REPLACE_ng` | 0 | unavailable | NOT_EVALUATED |
| enclitic | `$REPLACE_daw` | `$REPLACE_daw` | 0 | unavailable | NOT_EVALUATED |
| enclitic | `$REPLACE_din` | `$REPLACE_din` | 0 | unavailable | NOT_EVALUATED |
| enclitic | `$REPLACE_dito` | `$REPLACE_dito` | 0 | unavailable | NOT_EVALUATED |
| enclitic | `$REPLACE_diyan` | `$REPLACE_diyan` | 0 | unavailable | NOT_EVALUATED |
| enclitic | `$REPLACE_doon` | `$REPLACE_doon` | 0 | unavailable | NOT_EVALUATED |
| enclitic | `$REPLACE_raw` | `$REPLACE_raw` | 0 | unavailable | NOT_EVALUATED |
| enclitic | `$REPLACE_rin` | `$REPLACE_rin` | 0 | unavailable | NOT_EVALUATED |
| enclitic | `$REPLACE_roon` | `$REPLACE_roon` | 0 | unavailable | NOT_EVALUATED |
| enclitic | `$REPLACE_rito` | `$REPLACE_rito` | 0 | unavailable | NOT_EVALUATED |
| enclitic | `$REPLACE_riyan` | `$REPLACE_riyan` | 0 | unavailable | NOT_EVALUATED |
| hyphen | `$MERGE_HYPHEN` | `$MERGE_HYPHEN` | 0 | unavailable | NOT_EVALUATED |
| hyphen | `$TRANSFORM_INSERT_HYPHEN` | `$TRANSFORM_INSERT_HYPHEN` | 0 | unavailable | NOT_EVALUATED |
| hyphen | `$TRANSFORM_SPLIT_HYPHEN` | `$TRANSFORM_SPLIT_HYPHEN` | 0 | unavailable | NOT_EVALUATED |
| space | `$MERGE_SPACE` | `$TRANSFORM_SPLIT_SPACE` | 0 | unavailable | NOT_EVALUATED |
| space | `$TRANSFORM_SPLIT_SPACE` | `$MERGE_SPACE` | 0 | unavailable | NOT_EVALUATED |
| duplicate_word | `$DELETE` | `$DELETE` | 0 | unavailable | NOT_EVALUATED |
| morphology | `$TRANSFORM_VERB_BASE` | `$TRANSFORM_VERB_BASE` | 0 | unavailable | NOT_EVALUATED |
| morphology | `$TRANSFORM_VERB_COMPACT` | `$TRANSFORM_VERB_COMPACT` | 0 | unavailable | NOT_EVALUATED |
| morphology | `$TRANSFORM_VERB_COMPOBJ` | `$TRANSFORM_VERB_COMPOBJ` | 0 | unavailable | NOT_EVALUATED |
| morphology | `$TRANSFORM_VERB_CONTACT` | `$TRANSFORM_VERB_CONTACT` | 0 | unavailable | NOT_EVALUATED |
| morphology | `$TRANSFORM_VERB_CONTOBJ` | `$TRANSFORM_VERB_CONTOBJ` | 0 | unavailable | NOT_EVALUATED |
| morphology | `$TRANSFORM_VERB_INCACT` | `$TRANSFORM_VERB_INCACT` | 0 | unavailable | NOT_EVALUATED |
| morphology | `$TRANSFORM_VERB_INCOBJ` | `$TRANSFORM_VERB_INCOBJ` | 0 | unavailable | NOT_EVALUATED |
| morphology | `$TRANSFORM_VERB_RECCOMP` | `$TRANSFORM_VERB_RECCOMP` | 0 | unavailable | NOT_EVALUATED |
| punctuation | `$ADD_PUNC_EMARK` | `$ADD_PUNC_EMARK` | 0 | unavailable | NOT_EVALUATED |
| punctuation | `$ADD_PUNC_PERIOD` | `$ADD_PUNC_PERIOD` | 0 | unavailable | NOT_EVALUATED |
| punctuation | `$ADD_PUNC_QMARK` | `$ADD_PUNC_QMARK` | 0 | unavailable | NOT_EVALUATED |
| punctuation | `$CHANGE_PUNC_EMARK` | `$CHANGE_PUNC_EMARK` | 0 | unavailable | NOT_EVALUATED |
| punctuation | `$CHANGE_PUNC_PERIOD` | `$CHANGE_PUNC_PERIOD` | 0 | unavailable | NOT_EVALUATED |
| punctuation | `$CHANGE_PUNC_QMARK` | `$CHANGE_PUNC_QMARK` | 0 | unavailable | NOT_EVALUATED |
| casing | `$TRANSFORM_CASE_CAPITAL` | `$TRANSFORM_CASE_CAPITAL` | 0 | unavailable | NOT_EVALUATED |
| casing | `$TRANSFORM_CASE_LOWER` | `$TRANSFORM_CASE_LOWER` | 0 | unavailable | NOT_EVALUATED |
| missing_word | `$APPEND_t1` | `$APPEND_<target payload>` | 0 | unavailable | NOT_EVALUATED |
| pronoun | `$REPLACE_nila` | `$REPLACE_nila` | 0 | unavailable | NOT_EVALUATED |
| pronoun | `$REPLACE_niya` | `$REPLACE_niya` | 0 | unavailable | NOT_EVALUATED |
| pronoun | `$REPLACE_sila` | `$REPLACE_sila` | 0 | unavailable | NOT_EVALUATED |
| pronoun | `$REPLACE_siya` | `$REPLACE_siya` | 0 | unavailable | NOT_EVALUATED |

## 5. SME-priority stress-test groups

Pronoun substitutions (`$REPLACE_siya`, `$REPLACE_niya`, `$REPLACE_sila`, `$REPLACE_nila`), capitalization (`$TRANSFORM_CASE_CAPITAL`, `$TRANSFORM_CASE_LOWER`), missing-word recovery (`$APPEND_t1` with a concrete target payload), and all eight registered morphology tags are included in the taxonomy table. Their per-direction / per-tag diagnostics, failures, and representative examples are unavailable because no frozen test rows were read. SME judgments were not treated as expected model behavior.

## 6. Five-pass and identity diagnostics

No inference ran, so pass progression, punctuation amplification, convergence, regression, identity preservation, and false-positive edit counts are unavailable. The raw schema reserves `pass_0` through `pass_5`, one row per source pair, and preserves morphology provenance fields where present.

## 7. Tag direction and intended correction

Generation tags identify how GEG made the erroneous SOURCE. Expected GEC operations use the repository compatibility mapping: space merge/split directions are inverted; duplicate deletion maps to `$DELETE`; missing-word generation maps to a concrete `$APPEND_<target>`; other declared tags retain their registered correction mapping unless the source mapping says otherwise. The row's `generation_operation` and source/target are retained. No operation prediction was inferred from the gold tag.

## 8. Metrics and reliability

Exact match compares the final raw string with TARGET. The planned edit precision/recall/F0.5 uses `filly_gec.evaluation.edit_metrics.final_output_edit_counts`. Token edits do not encode raw whitespace gaps. Repeated-token location ambiguity and spacing-only differences are marked unavailable for intended-edit scoring; exact full-string match remains separate.

## 9. Intended correction and collateral behavior

`TARGET_ERROR_CORRECTED`, unchanged error, wrong correction, collateral edit, first-pass repair, and multi-pass degradation are not evaluated. Synthetic one-error intent does not establish that the target has no other linguistic issues; exact target recovery and intended-error recovery will remain separate measures after access is available.

## 10. Artifacts and reproducibility

Machine preflight facts: [`gec_all_tags_preflight.json`](gec_all_tags_preflight.json). Per-tag and family metrics: [`GEC_ALL_ERROR_TYPES_METRICS.csv`](GEC_ALL_ERROR_TYPES_METRICS.csv). Raw predictions (header only): [`gec_all_tags_predictions.csv`](gec_all_tags_predictions.csv). The harness uses the frozen paths and hashes, checks the split and all 39 primary tags, then calls the production service. Benchmark/full/stratified inference was not run.

## 11. Evaluation gate

`EVALUATION_GATE=NOT_EVALUATED`. No evaluation or model-quality pass/fail conclusion is available. The first blocking path is recorded exactly in the machine facts. After the exact frozen artifacts are readable, run `python -B Filly/scripts/evaluation/all_error_type_eval.py --mode preflight`, then a bounded benchmark before selecting full or deterministic seed-42 stratified inference.
