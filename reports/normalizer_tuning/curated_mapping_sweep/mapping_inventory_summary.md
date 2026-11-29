# Pre-Stage 3 curated mapping inventory

**Status:** proposed mapping set; independent review pending. **Label:** `PRELIMINARY_SYNTHETIC_TUNING`.

Frozen challenge rows: 8,199; unique direct source-target pairs: 275; inventory rows: 275.
Accepted draft mappings: 3; inventory rejections: 272.
Mapping set SHA-256: `2c38c349bec31b28c02fb5f544ac54dbb57c44cbe2b4bb61da42c984f5b26bcc`.

## Proposed accepted set

| Category | Noisy form | Canonical form | Direct reference support | Distinct contexts | Strong changed to target | Strong abstained | Acronym/proper-name flag |
|---|---|---:|---:|---:|---:|---:|---|
| abbreviation | `lht` | `lahat` | 29/29 | 29 | 0 | 29 | False |
| abbreviation | `ksma` | `kasama` | 21/21 | 21 | 0 | 21 | True |
| spelling_variation | `nmen` | `namin` | 37/37 | 37 | 0 | 37 | False |

The accepted `ksma→kasama` source has an acronym/proper-name risk flag: KSMA is also a licensed radio call sign ([FCC record](https://docs.fcc.gov/public/attachments/DOC-367278A1.pdf)). It is retained because this collision is niche in ordinary Filipino text, while 21 distinct lowercase contexts directly support `ksma→kasama`; the case-insensitive runtime still leaves residual risk.


## Rejection notes for shortlisted mappings

| Mapping | Evidence | Reason |
|---|---:|---|
| `nmn→naman` (ABBREVIATION) | 84/84 direct; 84 contexts | Rejected: the case-insensitive runtime would also rewrite the standard supplement/biochemical acronym NMN as NAMAN. NIH ODS DSLD documents an NMN product (https://dsld.od.nih.gov/label/268378). All 84 tuning examples are lowercase, so there is no uppercase safety evidence. |
| `nman→naman` (ABBREVIATION) | 84/84 direct; 83 contexts | Rejected for this bounded sweep: the pair has clean direct support, but it was not in the prior pre-scoring blocked-transformation shortlist; keep the shortlist frozen instead of expanding after a broad census. |
| `cia→siya` (SPELLING_VARIATION) | 136/136 direct; 135 contexts | Rejected: the live curated matcher is case-insensitive/casefolded, so it would also rewrite the well-known acronym CIA. Tuning references contain lowercase only and provide no safe uppercase boundary. |
| `nea→niya` (SPELLING_VARIATION) | 136/136 direct; 136 contexts | Rejected: the live curated matcher is case-insensitive/casefolded, so it would also rewrite NEA, including the Philippine National Electrification Administration acronym. Uppercase behavior is unsupported by the tuning rows. |
| `kci→kasi` (SPELLING_VARIATION) | 40/40 direct; 40 contexts | Rejected conservatively: KCI can be a proper-name/acronym form and the existing matcher has no case-sensitive guard; uppercase safety is not established by lowercase tuning examples. |
| `cla→sila` (SPELLING_VARIATION) | 98/98 direct; 98 contexts | Rejected: prior blocked-transformation audit reports only 95/97 reference matches and two reference-keeps-source cases; preserve the conflict signal despite the prepared direct-edit metadata discrepancy. |
| `tlga→talaga` (ABBREVIATION) | 16/16 direct; 16 contexts | Rejected: prior diagnostic reports 16/17 reference alignment; retain the conflict warning despite the current direct-edit table showing 16 matching annotations. |
| `xia→siya` (SPELLING_VARIATION) | 128/128 direct; 126 contexts | Rejected: Xia is a known personal-name form; the lowercase tuning support does not justify a case-insensitive mapping that would rewrite proper names. |

## Limits

The inventory preserves direct alignment evidence, possible lexical/proper-name flags, case and punctuation variants, current Strong behavior, effective curated-map coverage, and available sentence-level associations. Sentence exactness and blocked-transformation outcomes are descriptive row co-occurrences, not token-level causal claims. The proposed mapping set uses only prior diagnostics and frozen normalization references; new candidate Stage 3 scores were not available or used.

See `mapping_candidate_inventory.csv` for the full candidate-level inventory, `mapping_inventory_summary.json` for the evidence manifest, and `mapping_set_payload.json` for the exact set hashed above.
