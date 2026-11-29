# Strong confidence candidate analysis

**PRELIMINARY_SYNTHETIC_TUNING.** These comparisons describe tuning-set behavior.

Strong ranks first among the four confidence candidates by independently reproduced F0.5 (72.2561%).
Against the anchor, Strong changes TP by -1546, FP by -2642, FN by +1546; it removes 2,642 FP while losing 1,546 TP (1.709 FP per TP).
Its F0.5 change versus anchor is +5.345 percentage points; ERR changes +4.052 pp; exact rate changes -5.159 pp.

## Strong versus GEC-only

- F0.5: 72.2561% vs 70.3743%, a +1.882 pp difference (exceeds GEC-only).
- Precision: -11.026 pp; recall: +18.269 pp; ERR: +7.420 pp; exact rate: +23.698 pp.
- Strong has +3,016 TP, -3,016 FN, and +1,943 exact sentences compared with GEC-only.

## Strong versus previous baselines

Strong versus the previous Old Norm baseline: TP -2,210, FP -4,967, FN +2,210, F0.5 +10.335 pp, ERR +13.477 pp, exact -193.
Strong retains 3,016 more TP, 3,016 fewer FN, and 1,943 more exact sentences than GEC-only. Its normalizer transformation tie-break count is 4,909.

## Noise categories

Strong versus anchor: slang F0.5 +8.751 pp (ERR +13.205 pp, exact +10.392 pp); abbreviation F0.5 -0.903 pp (ERR -4.906 pp, exact -18.039 pp); spelling variation F0.5 +4.487 pp (ERR +3.867 pp, exact -7.830 pp). Versus GEC-only, Strong remains +14.738 pp on slang but -9.335 pp on abbreviation and -4.517 pp on spelling variation. Slang and spelling variation explain the aggregate F0.5 gain; abbreviation is the largest category deficit and exact-match regression versus anchor.

Strong improves ERR versus anchor in slang and spelling variation, while abbreviation ERR worsens. Versus GEC-only, only slang has a positive ERR delta; abbreviation and spelling variation are below GEC-only. Strong exact rate is above GEC-only in all three groups, despite the spelling and abbreviation declines versus anchor.

## Gold-tag sentence exactness

The per-tag files report gold-tag incidence sentence exactness, not token-level per-tag precision/recall/F0.5. Multi-tag rows appear in each applicable group. At support ≥30, no Strong-versus-Anchor exactness gain survives Holm correction. Five regressions survive correction:

| Gold tag | Support | Anchor exact | Strong exact | Strong − Anchor | Holm adjusted p |
|---|---:|---:|---:|---:|---:|
| `$REPLACE_niya` | 549 | 218 | 156 | -11.29 pp | 2.62e-7 |
| `$ADD_PUNC_PERIOD` | 317 | 114 | 78 | -11.36 pp | 1.08e-4 |
| `$REPLACE_rin` | 376 | 138 | 102 | -9.57 pp | 0.00131 |
| `$TRANSFORM_CASE_CAPITAL` | 437 | 160 | 133 | -6.18 pp | 0.04131 |
| `$REPLACE_raw` | 153 | 57 | 41 | -10.46 pp | 0.04021 |

The largest positive point estimates at support ≥30 are `$REPLACE_lumabas` (+3.23 pp, support 31) and `$REPLACE_sinusulat` (+2.22 pp, support 45); neither survives Holm correction (adjusted p=1). These tag associations are sentence-level outcomes, not proof that normalization caused the change.

## Examples of useful changes Strong abstained from

The following examples were selected deterministically from rows where the anchor normalized input equals `normalized_reference`, Strong keeps the raw input, and the anchor final output is exact while Strong is not. They illustrate tuning-set cases and do not estimate how often this happens elsewhere.

- `FILLY-SYN-00039` (spelling variation, margin 1): source `Hindi aku ninenerbeyos kapag paramihan nang linya.` Anchor normalizes `aku → ako`; Strong keeps `aku`. Target: `Hindi ako ninenerbeyos kapag paramihan ng linya.` The anchor final output is exact; Strong leaves `aku`.
- `FILLY-SYN-00344` (abbreviation, margin 1): source begins `Tawa kmi nang tawa`. Anchor normalizes `kmi → kami`; Strong keeps `kmi`. The target uses `kami`; the anchor final output is exact and Strong retains `kmi`.
- `FILLY-SYN-00485` (abbreviation, tied best candidates, margin 0): source begins `Sunod-sunod ang mga eksenang prang college romance`. Anchor normalizes `prang → parang`; Strong abstains on the tie and keeps `prang`. Target uses `parang`; anchor is exact and Strong is not.
- `FILLY-SYN-00579` (spelling variation, margin 1): source `alam mo naman aku, e, real person ako.` Anchor normalizes `aku → ako`; Strong keeps `aku`. The target and anchor final output use `ako`; Strong leaves `aku`.

These examples show a real precision/recall tradeoff: abstention avoids many harmful edits, but it also discards some useful normalizations. They do not establish token-level causality.
