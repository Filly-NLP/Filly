# Winner error analysis: current normalizer vs short-token gate

**Status: `PRELIMINARY_SYNTHETIC_TUNING`.** These findings use the frozen 8,199-row synthetic challenge as a tuning set. They are not final thesis confirmation and do not involve sealed TEST_v2.

## Paired pipeline result

I paired rows by `sample_id` and independently scored each final GEC output from `non_normalized_input` to `grammar_target` with the pinned final-output edit scorer. The predictions came from `candidate_gec_output`; `candidate_normalizer_output` was used only for the transformation audit.

| Candidate | TP | FP | FN | F0.5 | ERR | Exact sentences |
|---|---:|---:|---:|---:|---:|---:|
| `candidate_current` | 11,615 | 7,705 | 4,894 | 61.92% | 31.89% | 2,136 / 8,199 (26.05%) |
| `candidate_short_lt5_ed1` | 10,951 | 5,380 | 5,558 | 66.91% | 41.32% | 2,366 / 8,199 (28.86%) |
| Winner minus current | -664 | -2,325 | +664 | +4.99 pp | +9.43 pp | +230 sentences (+2.81 pp) |

The net trade is 2,325 fewer FP edits for 664 fewer TP edits, or **3.50 net FP removed per net TP lost**. At the paired-row level, the winner removed 2,334 FP edits and added 9; it lost 735 TP edits and gained 71. Thus the gross ratio is 3.18 FP removed per TP lost. FP changes were distributed across 1,875 rows with a decrease and 9 with an increase. TP decreased in 711 rows and increased in 71.

Sentence exactness improved in 502 rows and regressed in 272. These sentence outcomes are paired pipeline results. They do not identify which token caused a final GEC edit to change.

## Where the FP/TP exchange occurred

| Primary noise group | FP removed, net | TP lost, net | FN added, net | Exact sentences, current -> winner |
|---|---:|---:|---:|---:|
| Slang | 671 | -24 (winner gained 24) | -24 | 1,000 -> 1,257 |
| Abbreviation | 836 | 159 | 159 | 521 -> 582 |
| Spelling variation | 818 | 529 | 529 | 615 -> 527 |

The gate's largest category FP reduction was abbreviation, narrowly ahead of spelling variation. It lost the most TP in spelling variation. Slang gained TP and exact sentences while removing 671 net FP. This supports keeping the current curated slang behavior and retaining the short-token gate; it does not support reopening all automatic short-token corrections.

## Blocked transformations in the frozen normalizer outputs

The generation summary records **3,070 automatic corrections blocked** by the winner: 263 length-2, 1,071 length-3, and 1,736 length-4 tokens. Curated mappings remained enabled for both current and winner candidates; their recorded counts stayed at 194 length-4 and 2,269 length-5+ mapping tokens. The gate applies only to automatic DLD-2 corrections below length 5.

The reproducible diagnostic script uses the generator's word-token pattern and separate deterministic alignments from source to current and winner outputs. It reports **2,558 mapped occurrences across 2,157 unique sample IDs**. An independent reviewer copied the script's exact alignment logic and reproduced these counts and the displayed mapping supports. The remaining 512 of the 3,070 generation-time blocked attempts do not have a token-level match under this documented alignment. Mapping tables below use the reproducible script's counts; its CSV contains the full transformation list. No normalizer was rerun.

The candidate configuration and implementation establish these differences as automatic N-gram/DLD changes; curated mappings were held constant. The inference rows do not retain per-token strategy labels or offsets, so that path attribution comes from the frozen candidate-generation configuration, not from the Colab inference artifact itself. Mappings below are grouped by primary noise label and are token-level alignments from the saved strings. They are not token-level GEC outcomes.

### Frequent blocked mappings and paired sentence associations

"Gold match" compares the blocked suggestion with the source-index-aligned `normalized_reference` token. FP/TP outcome columns count **unique sample IDs** where the winner's final GEC output has fewer FP or TP edits than current. A sentence containing a mapping more than once contributes once to those association counts. Rows across mappings can overlap, and the association does not assign a final GEC edit to a specific token.

| Blocked automatic mapping | Occurrences | Unique sample IDs | Normalized-reference match | Unique rows with FP decrease | Unique rows with TP decrease |
|---|---:|---:|---:|---:|---:|
| `post -> po` | 325 | 307 | 0 / 325 | 305 | 30 |
| `cia -> siya` | 131 | 131 | 131 / 131 | 24 | 129 |
| `nea -> niya` | 128 | 128 | 128 / 128 | 29 | 127 |
| `cla -> sila` | 97 | 97 | 95 / 97 | 29 | 95 |
| `nmn -> naman` | 81 | 81 | 81 / 81 | 18 | 80 |
| `kim -> ka` | 73 | 68 | 0 / 73 | 68 | 4 |
| `naka -> na` | 69 | 69 | 0 / 69 | 67 | 9 |
| `page -> pa` | 53 | 53 | 0 / 53 | 53 | 8 |
| `diaz -> di` | 49 | 48 | 0 / 49 | 48 | 2 |
| `last -> la` | 47 | 47 | 0 / 47 | 46 | 6 |
| `nmen -> namin` | 36 | 36 | 36 / 36 | 9 | 36 |
| `kci -> kasi` | 35 | 35 | 35 / 35 | 7 | 34 |

The strongest repeated over-normalization signal is `post -> po`: the normalized reference preserves `post` in every aligned occurrence, and unique sentence-level FP edit counts decrease in 305 of its 307 associated rows. Other short forms such as `page -> pa`, `diaz -> di`, and `last -> la` also align to unchanged reference tokens in every occurrence shown and usually appear in rows where the winner reduces FP edits. These are examples of automatic distance-only matches colliding with valid short English words or names.

The next table ranks frequent transformations by how often their sentence rows show a net FP decrease under the winner. The ordering is descriptive; row sets overlap across transformations.

| Rank | Blocked automatic mapping | Aligned occurrences | Unique rows with FP decrease |
|---:|---|---:|---:|
| 1 | `post -> po` | 325 | 305 / 307 (99.3%) |
| 2 | `kim -> ka` | 73 | 68 / 68 (100%) |
| 3 | `naka -> na` | 69 | 67 / 69 (97.1%) |
| 4 | `page -> pa` | 53 | 53 / 53 (100%) |
| 5 | `diaz -> di` | 49 | 48 / 48 (100%) |
| 6 | `last -> la` | 47 | 46 / 47 (97.9%) |
| 7 | `day -> sa` | 35 | 34 / 35 (97.1%) |
| 8 | `team -> ta` | 34 | 33 / 33 (100%) |

The following table ranks frequent transformations by how often their sentence rows show a net TP decrease under the winner. These rows identify useful recovery candidates; they do not prove that the token transformation itself caused the edit difference.

| Rank | Blocked automatic mapping | Aligned occurrences | Unique rows with TP decrease | Normalized-reference match |
|---:|---|---:|---:|---:|
| 1 | `cia -> siya` | 131 | 129 / 131 (98.5%) | 131 / 131 |
| 2 | `nea -> niya` | 128 | 127 / 128 (99.2%) | 128 / 128 |
| 3 | `cla -> sila` | 97 | 95 / 97 (97.9%) | 95 / 97 |
| 4 | `nmn -> naman` | 81 | 80 / 81 (98.8%) | 81 / 81 |
| 5 | `nmen -> namin` | 36 | 36 / 36 (100%) | 36 / 36 |
| 6 | `kci -> kasi` | 35 | 34 / 35 (97.1%) | 35 / 35 |

The strongest candidates for narrowly recovering useful corrections are `cia -> siya`, `nea -> niya`, `cla -> sila`, `nmn -> naman`, `nmen -> namin`, and `kci -> kasi`. Their suggestions match the aligned normalized reference in 95-100% of the primary alignment instances. In sentences with exactly one aligned mapping, current minus winner TP edit counts are +107 for `cia -> siya` (107 such rows), +99 for `nea -> niya` (100 rows), +75 for `cla -> sila` (75 rows), +75 for `nmn -> naman` (68 rows), +30 for `nmen -> namin` (27 rows), and +31 for `kci -> kasi` (31 rows). These paired outcomes make the mappings good whitelist experiments; the mapping-to-outcome relation remains a sentence-level correlation because GEC can react to the whole normalized sentence.

### Transformations associated with FP reduction and TP loss

The aligned cases show two different patterns. Short English/name-like inputs often map to unrelated short Filipino function words and are almost always wrong against the normalization reference: `post -> po`, `kim -> ka`, `page -> pa`, `diaz -> di`, `last -> la`, `day -> sa`, and `team -> ta`. Their rows commonly show fewer final FP edits under the winner. They should remain blocked unless a separate, explicit context rule is justified.

Several recurring noise forms are reference-confirmed and appear in rows where the winner loses TP: `cia -> siya`, `nea -> niya`, `cla -> sila`, `nmn -> naman`, `nmen -> namin`, and `kci -> kasi`. These are candidates for deterministic, reviewed mappings. They should be added selectively and scored as a separate candidate; the findings do not justify making all short DLD-2 corrections automatic again.

The current curated dictionary does not contain the audited source forms above. The `normalized_reference` is reference-only metadata, not model input. Matching it is evidence for a tuning candidate on this synthetic set, not proof of correctness in general Filipino text.

## Remaining error and limits

Against GEC-only, the winner has 4,562 more TP edits, 4,548 more FP edits, and 4,562 fewer FN edits. Its F0.5 remains 3.46 percentage points lower because the extra FP burden nearly matches the recovered TP count and F0.5 weights precision strongly. The remaining gap is therefore primarily a precision problem in the aggregate counts, not a corpus-wide TP shortage. By primary category, slang is now F0.5-positive versus GEC-only; abbreviation and spelling variation remain below it, with spelling variation retaining the largest winner-vs-current TP loss.

These data do not isolate whether each remaining FP comes from a normalizer-to-GEC interaction, a GEC edit independent of normalization, or a particular mapping. Nor do the saved final strings support true token-level predicted-tag precision/recall. The analysis should guide the next bounded sweep, still labeled `PRELIMINARY_SYNTHETIC_TUNING`.

## Reproducibility inputs

- Colab output: `colab_results_analysis/results/candidate_gec_outputs.parquet`, SHA-256 `1ffbf51096560a36c79609bea65eac04bef8ed0719bd91b3421be438085bd42b`.
- Frozen candidate inputs: `candidate_normalizer_inputs.parquet`, SHA-256 `99a92c4a1199ed496cda7559c0e5f9adaaf2ac460cd576a9cf17d1bc26b147db`.
- Block counts and gate configuration: `local_diagnostics/candidate_normalizer_generation_summary.md` and `candidate_token_length_summary.csv`.
- Common-source row pairing and scoring fields: `candidate_gec_outputs.parquet` fields `sample_id`, `non_normalized_input`, `grammar_target`, `candidate_gec_output`, and `candidate_normalizer_output`.
- Reproduction: `analyze_winner_blocked_transformations.py`; its outputs are `blocked_transformation_comparison.csv`, `current_winner_sentence_deltas.csv`, and `blocked_transformation_diagnostics.json`.
