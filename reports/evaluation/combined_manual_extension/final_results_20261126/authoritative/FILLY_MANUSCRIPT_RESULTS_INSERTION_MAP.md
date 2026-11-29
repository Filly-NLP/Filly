# Manuscript results insertion map

Use printed manuscript pagination (supplied PDF page = printed page + 4).

| Destination | Source location | Insert | Controls |
|---|---|---|---|
| Chapter IV pipeline performance | SOP 1, printed pp. 8–9; metrics pp. 62–63 | Tables 1–3 | Separate normalization-only, GEC stage-local, and common-source end-to-end denominators. Show all strata and pooled headline. |
| Chapter IV normalized/raw comparison | SOP 2, printed p. 9 | Tables 4–6 | Both conditions use same items; use corrected Table 5 percentage-point deltas. |
| Chapter IV significance | SOP 3 and H₁, printed pp. 9–10; statistical rules pp. 63–64 | Tables 7–8 | Paired row-level tests and complete-pair n; say H₀ is inferred. Report manual precision exception. |
| Chapter IV category analysis | Statistical treatment p. 63; Experiment Paper No. 3 | Tables 9–10 | Table 9 pooled NORM per-item means; Table 10 stratified and pooled NORM ANOVA. No post-hoc pairwise claim. |
| Chapter V discussion | Architecture pp. 43–46; metrics pp. 62–64 | `FILLY_RESULTS_AND_DISCUSSION_DRAFT.md` | Disclose synthetic tuning status, manual validation gap, and assumption diagnostics. |
| Limitations / appendix | Scope p. 10; validation plan pp. 51, 55–56; EP No. 4 | Report caveats and completed validation records only | Human validation pending; v2 coverage and incidence received independent review. Distinguish 189 unresolved source-reference labels from runtime alignment failures. |

The manuscript states H₁ on printed p. 10 but does not print H₀ separately. Tables use the conventional zero mean paired-difference null, marked as inferred. ERR is 100 × (E_before − E_after) / E_before. `corrected_tag_coverage_v2.csv` SHA-256 `1149c2c0c03d4dc8971a904936f9afe9210064c47441f4b8e712f559eb109fbf` corrects the fallback classification and source-reference unresolved-status counter; source-reference unresolved labels differ from runtime aligner failures. Coverage and incidence are independently reviewed. Table 5 SHA-256 `c2b9b3c66e37cc12b0818b735c0cec91858ff7b19ff66959a435588922113351` uses corrected pp units.
