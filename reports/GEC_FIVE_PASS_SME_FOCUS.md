# FILLY five-pass SME-priority iteration analysis

SME judgments motivated diagnostic priority only. No example was excluded or relabeled. All tables use the same frozen sample and exact TARGET. [Main methodology and iteration deltas](GEC_FIVE_PASS_ITERATION_ANALYSIS.md).

## Pronouns

| Tag | N | P1 | P2 | P3 | P4 | P5 | Best pass | P5-P1 | Later regression |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $REPLACE_siya | 150 | 147 (98.00%) | 141 (94.00%) | 141 (94.00%) | 141 (94.00%) | 141 (94.00%) | 1 | -6 | 6 |
| $REPLACE_niya | 150 | 143 (95.33%) | 136 (90.67%) | 136 (90.67%) | 136 (90.67%) | 136 (90.67%) | 1 | -7 | 7 |
| $REPLACE_sila | 150 | 145 (96.67%) | 137 (91.33%) | 137 (91.33%) | 137 (91.33%) | 137 (91.33%) | 1 | -8 | 8 |
| $REPLACE_nila | 150 | 147 (98.00%) | 141 (94.00%) | 141 (94.00%) | 141 (94.00%) | 141 (94.00%) | 1 | -6 | 6 |

P1-correct later-broken counts: $REPLACE_siya=6, $REPLACE_niya=7, $REPLACE_sila=8, $REPLACE_nila=6.


Group interpretation: earliest highest exact-match count occurs at P1; P5-P1 net exact change is -27 sentences. Of P1-nonexact rows, 0 become exact at a later pass; 27 P1-exact rows are later lost. These are observed reference-match effects, not statistical significance or SME linguistic labels.

## Capitalization

| Tag | N | P1 | P2 | P3 | P4 | P5 | Best pass | P5-P1 | Later regression |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $TRANSFORM_CASE_CAPITAL | 150 | 145 (96.67%) | 140 (93.33%) | 140 (93.33%) | 140 (93.33%) | 140 (93.33%) | 1 | -5 | 5 |
| $TRANSFORM_CASE_LOWER | 150 | 147 (98.00%) | 133 (88.67%) | 133 (88.67%) | 133 (88.67%) | 133 (88.67%) | 1 | -14 | 14 |

P1-correct later-broken counts: $TRANSFORM_CASE_CAPITAL=5, $TRANSFORM_CASE_LOWER=14.


Group interpretation: earliest highest exact-match count occurs at P1; P5-P1 net exact change is -19 sentences. Of P1-nonexact rows, 0 become exact at a later pass; 19 P1-exact rows are later lost. These are observed reference-match effects, not statistical significance or SME linguistic labels.

## Missing word

| Tag | N | P1 | P2 | P3 | P4 | P5 | Best pass | P5-P1 | Later regression |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $APPEND_t1 | 150 | 61 (40.67%) | 58 (38.67%) | 58 (38.67%) | 58 (38.67%) | 58 (38.67%) | 1 | -3 | 3 |

P1-correct later-broken counts: $APPEND_t1=3.


Group interpretation: earliest highest exact-match count occurs at P1; P5-P1 net exact change is -3 sentences. Of P1-nonexact rows, 0 become exact at a later pass; 3 P1-exact rows are later lost. These are observed reference-match effects, not statistical significance or SME linguistic labels.

## Morphology

| Tag | N | P1 | P2 | P3 | P4 | P5 | Best pass | P5-P1 | Later regression |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $TRANSFORM_VERB_BASE | 150 | 79 (52.67%) | 77 (51.33%) | 77 (51.33%) | 77 (51.33%) | 77 (51.33%) | 1 | -2 | 2 |
| $TRANSFORM_VERB_COMPACT | 150 | 107 (71.33%) | 102 (68.00%) | 102 (68.00%) | 102 (68.00%) | 102 (68.00%) | 1 | -5 | 6 |
| $TRANSFORM_VERB_COMPOBJ | 150 | 102 (68.00%) | 97 (64.67%) | 97 (64.67%) | 97 (64.67%) | 97 (64.67%) | 1 | -5 | 6 |
| $TRANSFORM_VERB_CONTACT | 150 | 109 (72.67%) | 106 (70.67%) | 106 (70.67%) | 106 (70.67%) | 106 (70.67%) | 1 | -3 | 3 |
| $TRANSFORM_VERB_CONTOBJ | 150 | 102 (68.00%) | 98 (65.33%) | 98 (65.33%) | 98 (65.33%) | 98 (65.33%) | 1 | -4 | 5 |
| $TRANSFORM_VERB_INCACT | 150 | 99 (66.00%) | 93 (62.00%) | 94 (62.67%) | 93 (62.00%) | 94 (62.67%) | 1 | -5 | 7 |
| $TRANSFORM_VERB_INCOBJ | 150 | 104 (69.33%) | 97 (64.67%) | 97 (64.67%) | 97 (64.67%) | 97 (64.67%) | 1 | -7 | 7 |
| $TRANSFORM_VERB_RECCOMP | 150 | 124 (82.67%) | 117 (78.00%) | 118 (78.67%) | 118 (78.67%) | 118 (78.67%) | 1 | -6 | 7 |

P1-correct later-broken counts: $TRANSFORM_VERB_BASE=2, $TRANSFORM_VERB_COMPACT=6, $TRANSFORM_VERB_COMPOBJ=6, $TRANSFORM_VERB_CONTACT=3, $TRANSFORM_VERB_CONTOBJ=5, $TRANSFORM_VERB_INCACT=7, $TRANSFORM_VERB_INCOBJ=7, $TRANSFORM_VERB_RECCOMP=7.


Group interpretation: earliest highest exact-match count occurs at P1; P5-P1 net exact change is -37 sentences. Of P1-nonexact rows, 5 become exact at a later pass; 43 P1-exact rows are later lost. These are observed reference-match effects, not statistical significance or SME linguistic labels.

| Tag | First P1 | First P2 | First P3 | First P4 | First P5 | Never |
| --- | --- | --- | --- | --- | --- | --- |
| $TRANSFORM_VERB_BASE | 79 | 0 | 0 | 0 | 0 | 71 |
| $TRANSFORM_VERB_COMPACT | 107 | 1 | 0 | 0 | 0 | 42 |
| $TRANSFORM_VERB_COMPOBJ | 102 | 1 | 0 | 0 | 0 | 47 |
| $TRANSFORM_VERB_CONTACT | 109 | 0 | 0 | 0 | 0 | 41 |
| $TRANSFORM_VERB_CONTOBJ | 102 | 1 | 0 | 0 | 0 | 47 |
| $TRANSFORM_VERB_INCACT | 99 | 1 | 0 | 0 | 0 | 50 |
| $TRANSFORM_VERB_INCOBJ | 104 | 0 | 0 | 0 | 0 | 46 |
| $TRANSFORM_VERB_RECCOMP | 124 | 0 | 1 | 0 | 0 | 25 |

## Missing-word restoration details

| Pass | Exact /150 | Exact word / scored | Correct boundary / scored | Wrong word / scored | Wrong position / scored | No insertion / scored |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 61 | 61/149 | 66/149 | 5/149 | 0/149 | 83/149 |
| 2 | 58 | 61/149 | 66/149 | 5/149 | 0/149 | 83/149 |
| 3 | 58 | 61/149 | 66/149 | 5/149 | 0/149 | 83/149 |
| 4 | 58 | 61/149 | 66/149 | 5/149 | 0/149 | 83/149 |
| 5 | 58 | 61/149 | 66/149 | 5/149 | 0/149 | 83/149 |

Expected word and insertion boundary are derived from original SOURCE/TARGET using the existing single-pass diagnostics. Ambiguous location paths remain unscored; restored-word/location counters can overlap for multiple insertions. Exact sentence match remains available for every valid output.

| Pass | P1-nonexact now exact /89 | First fixed among original89 | Originally P1-exact now broken /61 |
| --- | --- | --- | --- |
| 2 | 0 | 0 | 3 |
| 3 | 0 | 0 | 3 |
| 4 | 0 | 0 | 3 |
| 5 | 0 | 0 | 3 |

Among the original 89 P1 misses, 0 become exact at least once later. Among the original61 correct rows, 3 are later lost.


## Deterministic examples of later regression

At most two later-regressing rows per priority group, ordered by pair ID; illustrations do not alter evaluation membership.

### Pronouns
Pair `02a11eae6d3b741622b6b2b0b9308b96`; tag `$REPLACE_nila`
- TARGET: Dati pa man raw ay pangarap na nila ito sapagkat parehas na silang may mga anak na lalake sa mga nakalipas nilang partners.
- P0: Dati pa man raw ay pangarap na sila ito sapagkat parehas na silang may mga anak na lalake sa mga nakalipas nilang partners.
- P1: Dati pa man raw ay pangarap na nila ito sapagkat parehas na silang may mga anak na lalake sa mga nakalipas nilang partners.
- P2: Dati pa man daw ay pangarap na nila ito sapagkat parehas na silang may mga anak na lalake sa mga nakalipas nilang partners.
- P3: Dati pa man daw ay pangarap na nila ito sapagkat parehas na silang may mga anak na lalake sa mga nakalipas nilang partners.
- P4: Dati pa man daw ay pangarap na nila ito sapagkat parehas na silang may mga anak na lalake sa mga nakalipas nilang partners.
- P5: Dati pa man daw ay pangarap na nila ito sapagkat parehas na silang may mga anak na lalake sa mga nakalipas nilang partners.

Pair `2123eb3928e1cc9e39237aa388a9310f`; tag `$REPLACE_niya`
- TARGET: Samantala, may experience si Lassy na hindi niya makakalimutan na gamit ang dating app noon dahil ang naka eye ball niya ay kasamahan niya sa trabaho at isa ring bading.
- P0: Samantala, may experience si Lassy na hindi niya makakalimutan na gamit ang dating app noon dahil ang naka eye ball siya ay kasamahan niya sa trabaho at isa ring bading.
- P1: Samantala, may experience si Lassy na hindi niya makakalimutan na gamit ang dating app noon dahil ang naka eye ball niya ay kasamahan niya sa trabaho at isa ring bading.
- P2: Samantala, may experience si Lassy na hindi niya makakalimutan na ginagamit ang dating app noon dahil ang naka eye ball niya ay kasamahan niya sa trabaho at isa ring bading.
- P3: Samantala, may experience si Lassy na hindi niya makakalimutan na ginagamit ang dating app noon dahil ang naka eye ball niya ay kasamahan niya sa trabaho at isa ring bading.
- P4: Samantala, may experience si Lassy na hindi niya makakalimutan na ginagamit ang dating app noon dahil ang naka eye ball niya ay kasamahan niya sa trabaho at isa ring bading.
- P5: Samantala, may experience si Lassy na hindi niya makakalimutan na ginagamit ang dating app noon dahil ang naka eye ball niya ay kasamahan niya sa trabaho at isa ring bading.
### Capitalization
Pair `0f513a1732a4d55209fd446ae4cd4289`; tag `$TRANSFORM_CASE_LOWER`
- TARGET: Nakachikahan namin si Sarah sa naganap advance screening at mediacon ng comeback teleserye niya sa TV5, ang “Lumuhod Ka Sa Lupa” kung saan makakatambal niya sina Sid Lucero at Kiko Estrada.
- P0: Nakachikahan namin si Sarah sa naganap advance screening at mediacon ng comeback teleserye niya sa TV5, ang “Lumuhod Ka Sa Lupa” kung saan makakatambal Niya sina Sid Lucero at Kiko Estrada.
- P1: Nakachikahan namin si Sarah sa naganap advance screening at mediacon ng comeback teleserye niya sa TV5, ang “Lumuhod Ka Sa Lupa” kung saan makakatambal niya sina Sid Lucero at Kiko Estrada.
- P2: Nakachikahan namin si Sarah sa naganap na advance screening at mediacon ng comeback teleserye niya sa TV5, ang “Lumuhod Ka Sa Lupa” kung saan makakatambal niya sina Sid Lucero at Kiko Estrada.
- P3: Nakachikahan namin si Sarah sa naganap na advance screening at mediacon ng comeback teleserye niya sa TV5, ang “Lumuhod Ka Sa Lupa” kung saan makakatambal niya sina Sid Lucero at Kiko Estrada.
- P4: Nakachikahan namin si Sarah sa naganap na advance screening at mediacon ng comeback teleserye niya sa TV5, ang “Lumuhod Ka Sa Lupa” kung saan makakatambal niya sina Sid Lucero at Kiko Estrada.
- P5: Nakachikahan namin si Sarah sa naganap na advance screening at mediacon ng comeback teleserye niya sa TV5, ang “Lumuhod Ka Sa Lupa” kung saan makakatambal niya sina Sid Lucero at Kiko Estrada.

Pair `124f917fc1ae9a03f9b52280d0d3b0ed`; tag `$TRANSFORM_CASE_CAPITAL`
- TARGET: Ang kaibigan ng aktres ay nakaranas din ng ganitong senaryo pero hindi naman niya nabanggit kung nabawi niya dahil ayaw na rin niyang maalala pa ang taong nanloko sa kanya.
- P0: ang kaibigan ng aktres ay nakaranas din ng ganitong senaryo pero hindi naman niya nabanggit kung nabawi niya dahil ayaw na rin niyang maalala pa ang taong nanloko sa kanya.
- P1: Ang kaibigan ng aktres ay nakaranas din ng ganitong senaryo pero hindi naman niya nabanggit kung nabawi niya dahil ayaw na rin niyang maalala pa ang taong nanloko sa kanya.
- P2: Ang kaibigan ng aktres ay nakaranas din ng ganitong senaryo pero hindi naman niya nabanggit kung nabawi siya dahil ayaw na rin niyang maalala pa ang taong nanloko sa kanya.
- P3: Ang kaibigan ng aktres ay nakaranas din ng ganitong senaryo pero hindi naman niya nabanggit kung nabawi siya dahil ayaw na rin niyang maalala pa ang taong nanloko sa kanya.
- P4: Ang kaibigan ng aktres ay nakaranas din ng ganitong senaryo pero hindi naman niya nabanggit kung nabawi siya dahil ayaw na rin niyang maalala pa ang taong nanloko sa kanya.
- P5: Ang kaibigan ng aktres ay nakaranas din ng ganitong senaryo pero hindi naman niya nabanggit kung nabawi siya dahil ayaw na rin niyang maalala pa ang taong nanloko sa kanya.
### Missing word
Pair `0dba5ed0c400568063a4451447e0fed3`; tag `$APPEND_t1`
- TARGET: Kagabi, May 7, ang itinakdang huling campaign rally ng lahat ng partido bansa at talagang kanya-kanyang paandar at pasabog ang mga kandidato sa kanilang mga miting de avance.
- P0: Kagabi, May 7, ang itinakdang huling campaign rally ng lahat ng partido bansa at talagang kanya-kanyang paandar at pasabog mga kandidato sa kanilang mga miting de avance.
- P1: Kagabi, May 7, ang itinakdang huling campaign rally ng lahat ng partido bansa at talagang kanya-kanyang paandar at pasabog ang mga kandidato sa kanilang mga miting de avance.
- P2: Kagabi, May 7, ang itinakdang huling campaign rally ng lahat ng partido sa bansa at talagang kanya-kanyang paandar at pasabog ang mga kandidato sa kanilang mga miting de avance.
- P3: Kagabi, May 7, ang itinakdang huling campaign rally ng lahat ng partido sa bansa at talagang kanya-kanyang paandar at pasabog ang mga kandidato sa kanilang mga miting de avance.
- P4: Kagabi, May 7, ang itinakdang huling campaign rally ng lahat ng partido sa bansa at talagang kanya-kanyang paandar at pasabog ang mga kandidato sa kanilang mga miting de avance.
- P5: Kagabi, May 7, ang itinakdang huling campaign rally ng lahat ng partido sa bansa at talagang kanya-kanyang paandar at pasabog ang mga kandidato sa kanilang mga miting de avance.

Pair `156adb4ad697909fd00310b936b27c05`; tag `$APPEND_t1`
- TARGET: Hangad naman ni Catriona na maglalatag rin ng panibagong inclusive measures at guidelines ang Miss Universe organization para sa mga ina at may asawang mananalo sa beauty pageant.
- P0: Hangad naman ni Catriona na maglalatag rin ng panibagong inclusive measures at guidelines ang Miss Universe organization para sa mga ina at may asawang mananalo beauty pageant.
- P1: Hangad naman ni Catriona na maglalatag rin ng panibagong inclusive measures at guidelines ang Miss Universe organization para sa mga ina at may asawang mananalo sa beauty pageant.
- P2: Hangad naman ni Catriona na maglalatag din ng panibagong inclusive measures at guidelines ang Miss Universe organization para sa mga ina at may asawang mananalo sa beauty pageant.
- P3: Hangad naman ni Catriona na maglalatag din ng panibagong inclusive measures at guidelines ang Miss Universe organization para sa mga ina at may asawang mananalo sa beauty pageant.
- P4: Hangad naman ni Catriona na maglalatag din ng panibagong inclusive measures at guidelines ang Miss Universe organization para sa mga ina at may asawang mananalo sa beauty pageant.
- P5: Hangad naman ni Catriona na maglalatag din ng panibagong inclusive measures at guidelines ang Miss Universe organization para sa mga ina at may asawang mananalo sa beauty pageant.
### Morphology
Pair `04ecbb42ed68fcd2ddee086ded3538a5`; tag `$TRANSFORM_VERB_INCACT`
- TARGET: At naniniwala siya na sa pamamagitan ng “Easter Sunday”, marami pang magsasabi na mga talentado talaga ang mga Asians at kering-keri ng mga ito ang maka-penetrate sa Hollywood.
- P0: At paniniwalaan siya na sa pamamagitan ng “Easter Sunday”, marami pang magsasabi na mga talentado talaga ang mga Asians at kering-keri ng mga ito ang maka-penetrate sa Hollywood.
- P1: At naniniwala siya na sa pamamagitan ng “Easter Sunday”, marami pang magsasabi na mga talentado talaga ang mga Asians at kering-keri ng mga ito ang maka-penetrate sa Hollywood.
- P2: At naniniwala siya na sa pamamagitan ng “Easter Sunday”, marami pang nagsasabi na mga talentado talaga ang mga Asians at kering-keri ng mga ito ang maka-penetrate sa Hollywood.
- P3: At naniniwala siya na sa pamamagitan ng “Easter Sunday”, marami pang nagsasabi na mga talentado talaga ang mga Asians at kering-keri ng mga ito ang maka-penetrate sa Hollywood.
- P4: At naniniwala siya na sa pamamagitan ng “Easter Sunday”, marami pang nagsasabi na mga talentado talaga ang mga Asians at kering-keri ng mga ito ang maka-penetrate sa Hollywood.
- P5: At naniniwala siya na sa pamamagitan ng “Easter Sunday”, marami pang nagsasabi na mga talentado talaga ang mga Asians at kering-keri ng mga ito ang maka-penetrate sa Hollywood.

Pair `064b95b8e81450ce3c6e98d5373cc22f`; tag `$TRANSFORM_VERB_INCOBJ`
- TARGET: Super happy naman ang mga netizens at may mga naantig rin ang puso habang binabasa ang kwento ng newlywed couple.
- P0: Super happy naman ang mga netizens at may mga naantig rin ang puso habang basa ang kwento ng newlywed couple.
- P1: Super happy naman ang mga netizens at may mga naantig rin ang puso habang binabasa ang kwento ng newlywed couple.
- P2: Super happy naman ang mga netizens at may mga naantig din ang puso habang binabasa ang kwento ng newlywed couple.
- P3: Super happy naman ang mga netizens at may mga naantig din ang puso habang binabasa ang kwento ng newlywed couple.
- P4: Super happy naman ang mga netizens at may mga naantig din ang puso habang binabasa ang kwento ng newlywed couple.
- P5: Super happy naman ang mga netizens at may mga naantig din ang puso habang binabasa ang kwento ng newlywed couple.

Production settings remain unchanged. No pass beyond P5 was run.
