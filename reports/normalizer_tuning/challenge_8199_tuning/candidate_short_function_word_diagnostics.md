# Short Filipino function-word diagnosis

This is a separate local diagnostic over the frozen candidate inputs. It does not modify the candidate Parquet or its manifest.
The inspected inventory is an explicit set of common short Filipino forms, not a complete linguistic lexicon.
Frozen candidate Parquet SHA-256: `99a92c4a1199ed496cda7559c0e5f9adaaf2ac460cd576a9cf17d1bc26b147db`.
Source occurrences across the 8,199 raw inputs: 77,592 tokens across 39 inventory forms.

| Candidate | Source occurrences | Output occurrence delta | Automatic attempts on listed source forms | Accepted auto changes to listed source forms | Blocked listed source forms / abstentions | Curated mapping tokens |
|---|---:|---:|---:|---:|---:|---:|
| `candidate_current` | 77,592 | +3890 | 0 | 0 | 0 | 0 |
| `candidate_short_lt3_ed1` | 77,592 | +3858 | 0 | 0 | 0 | 0 |
| `candidate_short_gate` | 77,592 | +3281 | 0 | 0 | 0 | 0 |
| `candidate_short_lt5_ed1` | 77,592 | +2112 | 0 | 0 | 0 | 0 |

Source occurrences count exact matches to the listed forms in the raw input. Automatic attempts follow the production normalizer's token eligibility and vocabulary checks. Curated forms bypass automatic DLD gating.
Output occurrence delta is a net token-frequency change, not a one-to-one correction count. The examples file shows source-relative aligned spans where a candidate emitted a listed function form from a different token span.
Source-relative transformation examples are in `candidate_short_function_word_examples.csv` (1088 rows; capped at 10 per candidate and output form).

## Token-level counts

| Word | Length | Raw source occurrences | Current accepted source form | Short<3 accepted source form | Short<3 blocked | Short<4 accepted source form | Short<4 blocked | Short<5 accepted source form | Short<5 blocked | Current emitted from other span | Short<3 emitted from other span | Short<4 emitted from other span | Short<5 emitted from other span |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `at` | 2 | 5073 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 30 | 30 | 28 | 13 |
| `ay` | 2 | 2840 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 5 | 4 | 2 |
| `ba` | 2 | 334 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 191 | 191 | 181 | 108 |
| `di` | 2 | 200 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 131 | 131 | 117 | 45 |
| `ka` | 2 | 229 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 248 | 248 | 158 | 102 |
| `ko` | 2 | 630 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 12 | 12 | 12 | 7 |
| `mo` | 2 | 291 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 142 | 142 | 141 | 85 |
| `na` | 2 | 11370 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 411 | 411 | 404 | 256 |
| `ng` | 2 | 8898 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 65 | 65 | 0 | 0 |
| `ni` | 2 | 2842 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 264 | 264 | 235 | 188 |
| `oo` | 2 | 30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 4 | 4 |
| `pa` | 2 | 1883 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 205 | 205 | 165 | 39 |
| `po` | 2 | 214 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 451 | 451 | 451 | 68 |
| `sa` | 2 | 11815 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 329 | 329 | 271 | 209 |
| `si` | 2 | 2546 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 46 | 46 | 44 | 29 |
| `to` | 2 | 133 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 211 | 211 | 210 | 111 |
| `ako` | 3 | 418 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 315 | 288 | 288 | 288 |
| `ang` | 3 | 9628 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 136 | 136 | 136 | 136 |
| `daw` | 3 | 792 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `din` | 3 | 972 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 87 | 83 | 83 | 75 |
| `ito` | 3 | 1344 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 274 | 274 | 274 | 274 |
| `man` | 3 | 136 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 35 | 35 | 35 | 35 |
| `may` | 3 | 1139 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 108 | 108 | 108 | 108 |
| `mga` | 3 | 3573 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `nga` | 3 | 838 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `raw` | 3 | 793 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 5 | 5 | 3 |
| `rin` | 3 | 1558 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |
| `iyan` | 4 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `iyon` | 4 | 38 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `kami` | 4 | 228 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 44 | 44 | 22 | 22 |
| `kayo` | 4 | 37 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 2 | 2 |
| `kita` | 4 | 80 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 | 11 | 11 | 11 |
| `kung` | 4 | 1890 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 84 | 84 | 84 | 84 |
| `lang` | 4 | 827 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 45 | 45 | 45 | 45 |
| `sana` | 4 | 130 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 12 | 12 | 11 | 11 |
| `sila` | 4 | 894 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100 | 100 | 0 | 0 |
| `siya` | 4 | 2490 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 138 | 138 | 4 | 4 |
| `tayo` | 4 | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `yung` | 4 | 420 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
