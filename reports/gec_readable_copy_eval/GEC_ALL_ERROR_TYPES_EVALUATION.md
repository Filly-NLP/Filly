# FILLY GEC all-error-type evaluation — readable-copy resume

**Status: STOPPED AFTER BOUNDED BENCHMARK — full evaluation is prohibitively slow on this CPU.**

## Verified artifacts and population

Readable test: `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\GEC_EVAL_INPUT\final.parquet`.
Direct SHA256: `999d7007ca9bae8a9fbfdb623a603e9163c3044b3f1741a237442a8d35fca94f`. MATCHES_FROZEN_R3=YES.
Checkpoint: `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\best.pt`.
Direct checkpoint SHA256: `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09`.

Preflight passed: **150,000 unique test rows; 124,500 errorful; 25,500 identity; 39/39 tags**.
Every row has the stored synthetic_test split and phase10_final stage. All 150,000 SOURCE/TARGET orientations were checked: errorful stored edit spans recover TARGET from SOURCE; identity SOURCE equals TARGET. Original manifest access remains denied; the user-authorized copy is bound by its exact pinned physical SHA256. Original files were not modified.

## Measured runtime and stop decision

The existing harness selected seed-42 timing probes: one per registered tag plus one identity, **40 actual inference rows**, comprising 39 errorful and 1 identity. Production GECService.correct_iteratively received SOURCE unchanged and returned five passes per row. No normalization, threshold changes or model tuning occurred.

- Model loading: 20.949 seconds.
- Five-pass inference: 48.818 seconds for 40 rows.
- Measured throughput: **0.819366 input sentences/second** (Parquet rows, not model-internal sentence slots).
- Projected full 150,000-row runtime: **183089.245 seconds / 50.86 hours**, including loading.
- Projected full five-pass runtime: **the same 50.86 hours**; the benchmark already executed all five passes. It must not be multiplied by five again.

This is a linear estimate from a small, tag-stratified timing benchmark, not a population performance guarantee. At about 2.12 days of continuous CPU inference, the full run is prohibitively slow. **Stopped before any full or reduced evaluation**, as explicitly requested. Full evaluation rows=0. Benchmark rows=40. No reduced evaluation was silently substituted.

## Quality metrics and SME diagnostics

Overall exact match, correction precision/recall/F0.5, intended correction, identity preservation, false-edit rates, per-tag and per-family quality, pronoun/capitalization/missing-word/morphology correction rates, and best/worst tag rankings are **UNAVAILABLE for the requested population evaluation**. The metrics CSV retains 39 unevaluated tag rows and 10 family rows; these N=0 rows describe the unrun evaluation, while the raw CSV explicitly marks its 40 timing probes BENCHMARK_SAMPLE_ONLY.

SME realism judgments were not used as GEC labels. No full SME stress set was selected or evaluated. Intended-correction fields remain blank under the previously prepared methodology because there is no validated operation-locus scorer; exact target equality is not substituted for intended repair.

## Five-pass evidence — benchmark only

Pass_0 through pass_5 are preserved for all 40 rows. First exact-target pass and per-row stability are in benchmark_pass_diagnostics.csv; first intended-correction pass is unavailable. Benchmark exact-target degradation=0; repeated-punctuation amplification=0; converged before pass 5=40. These counts are timing-probe observations, not 150,000-row results.

## Direct tag inventory

| Declared transformation tag | Frozen test rows | Timing probes |
|---|---:|---:|
| `$REPLACE_nang` | 3942 | 1 |
| `$REPLACE_ng` | 6860 | 1 |
| `$REPLACE_daw` | 1866 | 1 |
| `$REPLACE_din` | 2566 | 1 |
| `$REPLACE_dito` | 723 | 1 |
| `$REPLACE_diyan` | 177 | 1 |
| `$REPLACE_doon` | 177 | 1 |
| `$REPLACE_raw` | 1977 | 1 |
| `$REPLACE_rin` | 5400 | 1 |
| `$REPLACE_roon` | 72 | 1 |
| `$REPLACE_rito` | 442 | 1 |
| `$REPLACE_riyan` | 228 | 1 |
| `$MERGE_HYPHEN` | 14 | 1 |
| `$TRANSFORM_INSERT_HYPHEN` | 103 | 1 |
| `$TRANSFORM_SPLIT_HYPHEN` | 3 | 1 |
| `$MERGE_SPACE` | 1316 | 1 |
| `$TRANSFORM_SPLIT_SPACE` | 6 | 1 |
| `$DELETE` | 6860 | 1 |
| `$TRANSFORM_VERB_BASE` | 750 | 1 |
| `$TRANSFORM_VERB_COMPACT` | 6860 | 1 |
| `$TRANSFORM_VERB_COMPOBJ` | 6860 | 1 |
| `$TRANSFORM_VERB_CONTACT` | 6860 | 1 |
| `$TRANSFORM_VERB_CONTOBJ` | 6860 | 1 |
| `$TRANSFORM_VERB_INCACT` | 6860 | 1 |
| `$TRANSFORM_VERB_INCOBJ` | 6860 | 1 |
| `$TRANSFORM_VERB_RECCOMP` | 306 | 1 |
| `$ADD_PUNC_EMARK` | 1438 | 1 |
| `$ADD_PUNC_PERIOD` | 6860 | 1 |
| `$ADD_PUNC_QMARK` | 1730 | 1 |
| `$CHANGE_PUNC_EMARK` | 1 | 1 |
| `$CHANGE_PUNC_PERIOD` | 1 | 1 |
| `$CHANGE_PUNC_QMARK` | 951 | 1 |
| `$TRANSFORM_CASE_CAPITAL` | 6860 | 1 |
| `$TRANSFORM_CASE_LOWER` | 6860 | 1 |
| `$APPEND_t1` | 6860 | 1 |
| `$REPLACE_nila` | 3090 | 1 |
| `$REPLACE_niya` | 6860 | 1 |
| `$REPLACE_sila` | 2313 | 1 |
| `$REPLACE_siya` | 5728 | 1 |

Identity: 25,500 population rows, 1 timing probe. All tag counts sum to 124,500.

## Artifacts and preservation

See [preflight and timing facts](gec_all_tags_preflight.json), [benchmark traces](gec_all_tags_predictions.csv), [unrun population metrics](GEC_ALL_ERROR_TYPES_METRICS.csv), [pass diagnostics](benchmark_pass_diagnostics.csv), and [final reviews](GEC_RESUME_REVIEWS.md).

The canonical singular tag column is expected_gec_tag; the case-only duplicate expected_GEC_tag is removed. PowerShell Import-Csv opens the raw output. All 112 protected source/resource files match the resume baseline. Production model modified=NO; production inference modified=NO; training performed=NO; dataset regenerated=NO. No original permissions or data were changed.
