# FILLY SOP answers

Scores below use the 9,099-item pooled combined set unless otherwise stated. Rates are percentages. Full stratified tables and test outputs are in `FILLY_EXPERIMENT_PAPER_RESULTS.md` and `experiment_paper_tables.json`.

## SOP 1 — pipeline accuracy

> What is the accuracy of N-Gram Rule-Based Text Normalization and GECToR-based Grammatical Error Correction in terms of: Precision; Recall; F0.5 Score; Error Reduction Rate

Normalization-only: Precision 91.32%, Recall 73.40%, F₀.₅ 87.07%, ERR 66.69%. GECToR after Candidate D normalization (stage-local): 88.09%, 56.00%, 79.03%, 54.23%. Common-source end-to-end NORM: 89.56%, 73.64%, 85.85%, 69.47%. These stages use distinct reference/source alignments and ERR denominators. See Tables 1–3.

## SOP 2 — normalized vs. raw input

> What is the performance of GECToR-based Grammatical Error Correction across different input conditions namely: Normalized Text Input and Non-normalized Text Input, in terms of: Precision; Recall; F0.5 Score; Error Reduction Rate

For identical sources, NORM achieved Precision 89.56%, Recall 73.64%, F₀.₅ 85.85%, ERR 69.47%. RAW achieved 87.31%, 36.33%, 68.18%, 35.50%. NORM−RAW micro differences: Precision +2.25 pp, Recall +37.31 pp, F₀.₅ +17.67 pp, ERR +33.97 pp. These are descriptive micro differences; see SOP 3 for row-level inference.

## SOP 3 — significance

> Is there a significant difference between normalized and non-normalized inputs in the performance of the GECToR-based Grammatical Error Correction in terms of: Precision; Recall; F0.5 Score; Error Reduction Rate

Precision: n=7,513, mean NORM−RAW difference +1.94 pp, t(7,512)=7.561, p <0.001; Reject H₀ (NORM higher).
Recall: n=9,099, mean NORM−RAW difference +38.02 pp, t(9,098)=149.206, p <0.001; Reject H₀ (NORM higher).
F₀.₅: n=9,099, mean NORM−RAW difference +21.48 pp, t(9,098)=69.691, p <0.001; Reject H₀ (NORM higher).
ERR: n=9,099, mean NORM−RAW difference +34.63 pp, t(9,098)=103.072, p <0.001; Reject H₀ (NORM higher).

The pooled paired t tests reject the conventional zero-mean-difference null for all four metrics. In the manual-extension stratum, precision is not significant (n=448, t(447)=−1.012, p=.312; RAW mean higher 1.19 pp); this is not evidence of equivalence. The synthetic stratum rejects all four nulls but is not independent confirmation because it informed Candidate D tuning.

### Hypothesis wording

> H₁: “There is a significant difference between normalized and non-normalized inputs in the performance of the GECToR based Grammar Error Correction in terms of precision, recall, F₀.₅ score, and error reduction rate” (Manuscript printed p. 10).

The manuscript does not state H₀ separately; tables use the conventional zero mean paired-difference null, clearly marked as inferred.

### Category analysis

Pooled normalized-input ANOVAs reject equal means for Precision, Recall, and F₀.₅ (all p<.001). Abbreviations have the lowest pooled NORM descriptive means in Table 9. Omnibus tests do not identify which category pairs differ; no post-hoc comparisons were conducted. Human validation remains pending.
