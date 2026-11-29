# Next normalizer tuning recommendation

**Research label: `PRELIMINARY_SYNTHETIC_TUNING`.** The 8,199-row challenge has selected the current winner and remains a tuning set. Nothing here is final TEST_v2 confirmation.

## Recommendation

Keep `candidate_short_lt5_ed1` as the anchor. The paired comparison shows the short-token gate removed 2,325 net FP edits for 664 net TP edits lost, improving F0.5 by 4.99 points over the current normalizer and sentence exactness by 2.81 points. It still trails GEC-only by 3.46 F0.5 points because its FP count is 4,548 higher, even as it gains 4,562 TP edits. The next experiment should try to restore a small set of reference-confirmed corrections while preserving the gate's broad FP reduction.

## Ranked hypotheses

1. **Add a small spelling-variation whitelist to the winner.** The aligned frozen outputs repeatedly show `cia -> siya` (131/131 normalized-reference matches), `nea -> niya` (128/128), `cla -> sila` (95/97), `nmen -> namin` (36/36), and `kci -> kasi` (35/35). These mappings are associated with TP loss when blocked, especially in sentences containing only one aligned blocked transformation. Add them as deterministic curated forms while leaving the winner's automatic fallback intact. Review the two `cla` cases whose reference keeps the source before admitting that mapping.

2. **Add a separate abbreviation whitelist.** `nmn -> naman` has 81/81 reference matches and the paired sentence outcomes show a TP loss signal when it is blocked. `lht -> lahat` is 29/29, while `ksma -> kasama` is 18/18 and `tlga -> talaga` is 16/17; treat the latter low-support results as descriptive. Abbreviation is the second-largest remaining category deficit after spelling variation, so a separate candidate will show whether it can improve without changing spelling and slang behavior.

3. **Test the union of the vetted spelling and abbreviation lists.** This measures interactions when both additions feed the GEC model together. Keep it separate from the two single-list variants so the next sweep can attribute gains or regressions.

4. **Run a curated-only ablation as a diagnostic candidate.** The runtime already has deterministic whole-form mapping support; disabling automatic corrections while keeping curated mappings enabled can be represented with the current `max_edit_distance=0` path. Compare this output to noisy->GEC, the current automatic candidate, and the short-gated winner. This will show how much of the remaining benefit comes from the curated path, including slang, before investing in a more complex confidence gate.

5. **Investigate a confidence margin after the mapping sweep.** The actual generator exposes candidate rule weights and the runtime computes distances to all vocabulary-valid candidates, but runtime selection currently uses minimum DLD and discards the runner-up and the weights. A best-vs-second DLD margin and KEEP(original) can be measured from the real candidates; the weights are not calibrated confidence. First collect those diagnostics and relate them to errors, then define at most one moderate and one stronger margin candidate. Do not invent a probability or threshold from the current scores.

Length-normalized DLD is lower priority. This comparison only changed DLD-2 behavior for source tokens shorter than five characters; it supplies no paired evidence about a `DLD / length` rule for length-5+ inputs. Keep curated slang behavior intact. The repeated `post -> po`, `page -> pa`, `diaz -> di`, `last -> la`, and similar mappings should stay blocked; their aligned normalized references keep the source form, and their associated rows usually show fewer final FP edits under the winner.

## Proposed bounded candidate sweep

| Candidate | Definition | Question answered |
|---|---|---|
| `next_anchor_short_lt5_ed1` | Exact frozen winner behavior, unchanged. | Stable anchor for the next comparison. |
| `next_winner_curated_spelling_core` | Winner plus the reviewed spelling additions `cia->siya`, `nea->niya`, `cla->sila` only if the two exceptions are resolved, `nmen->namin`, and `kci->kasi`. | Can a few repeated, reference-confirmed spellings recover TP without reopening broad DLD-2 behavior-> |
| `next_winner_curated_abbreviation_core` | Winner plus `nmn->naman`; optionally include `lht->lahat` as a separate low-support entry only if review confirms it is unambiguous. | Can a targeted abbreviation map improve the largest remaining category weakness-> |
| `next_winner_curated_both_core` | Winner plus the accepted spelling and abbreviation sets above. | Do the mapping gains persist when combined-> |
| `next_curated_only` | No automatic DLD corrections; keep current curated whole-form mappings. | How much performance comes from curated normalization alone-> |

These five candidates keep the sweep bounded and preserve the winner as the reference configuration. The mapping additions are experiments on a tuning set and must not be promoted as general Filipino rules without further review. Continue to score every candidate from `non_normalized_input` against `grammar_target`, label all outputs `PRELIMINARY_SYNTHETIC_TUNING`, and keep the Stage 3 checkpoint unchanged.

## Decision after the sweep

Promote a mapping variant only if its aggregate common-source F0.5 exceeds 66.9106595% or achieves a justified precision/recall trade with a clear paired explanation, while retaining the winner's strong ERR and exact-match gains. Inspect category metrics and paired exact outcomes before choosing. If the curated-only variant identifies a useful category-specific pattern, keep that as a separate follow-up rather than expanding the sweep with many automatic thresholds.
