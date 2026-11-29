# FILLY single-pass SME-priority analysis

**NOT EVALUATED — stopped after the required runtime benchmark.**

SME judgments motivated which categories to inspect; they were never used as model labels, relabeling rules, or exclusion criteria. No quality metrics are inferred from the 200 timing rows.

| Priority | Generation tags | Diagnostic status |
|---|---|---|
| Pronoun | `$REPLACE_siya`, `$REPLACE_niya`, `$REPLACE_sila`, `$REPLACE_nila` | Each represented independently in census and benchmark; exact match, intended correction, unchanged, wrong pronoun and collateral-edit population counts unavailable. |
| Capitalization | `$TRANSFORM_CASE_CAPITAL`, `$TRANSFORM_CASE_LOWER` | Both represented; separate sentence-initial/internal diagnostics not run. |
| Missing word | `$APPEND_t1` | Represented; expected word/location must be derived from actual SOURCE/TARGET diff, not SME prose. Restored-word/location, wrong word/location and no-insertion counts not run. |
| Morphology | `$TRANSFORM_VERB_BASE`, `$TRANSFORM_VERB_COMPACT`, `$TRANSFORM_VERB_COMPOBJ`, `$TRANSFORM_VERB_CONTACT`, `$TRANSFORM_VERB_CONTOBJ`, `$TRANSFORM_VERB_INCACT`, `$TRANSFORM_VERB_INCOBJ`, `$TRANSFORM_VERB_RECCOMP` | All eight represented separately. Intended morphology correction, wrong morphology and collateral edits not run. No examples excluded or relabeled. |

No intended-edit or collateral-edit scorer was validated in this bounded experiment, so those raw prediction fields are blank. Per-tag quality N=0 describes unrun population evaluation, not zero model accuracy. Best/worst rankings are unavailable.

All iterative metrics: **NOT EVALUATED — single-pass experiment**.

See [benchmark, runtime decision and DEV provenance](GEC_SINGLE_PASS_TEST_EVALUATION.md) and [all-tag census](GEC_SINGLE_PASS_ALL_TAG_METRICS.csv).
