# FILLY raw single-pass SME-focus diagnostics

SME judgments motivated the 150-row priority quotas only; correctness is measured against the frozen TARGET. All tables describe the selected diagnostic sample, with no excluded or relabeled morphology examples.

Intended/collateral rates use their explicit scorable denominators. Ambiguous edit paths are unavailable; exact TARGET and unchanged SOURCE are directly decidable. See the [methodology and weighting report](GEC_SINGLE_PASS_FINAL_EVALUATION.md).

## Pronoun — each generation tag independently

| Tag | N | Exact | Intended / scored | Unchanged | Wrong pronoun / scored | Collateral / scored |
| --- | --- | --- | --- | --- | --- | --- |
| $REPLACE_siya | 150 | 98.00% | 147/150 | 3 | 0/150 | 0/150 |
| $REPLACE_niya | 150 | 95.33% | 145/150 | 5 | 0/150 | 2/150 |
| $REPLACE_sila | 150 | 96.67% | 145/150 | 4 | 1/150 | 0/150 |
| $REPLACE_nila | 150 | 98.00% | 147/150 | 3 | 0/150 | 0/150 |

Wrong pronoun means an unambiguous substitution at the gold pronoun locus to a different recognized pronoun surface. Unchanged, deletion, and other non-pronoun wrong replacements are distinct failures; they are not automatically counted as wrong pronouns. Generation tags name the dataset stratum, not an SME correctness label.

## Capitalization — separate tags and source positions

| Tag | Position | N | Exact rate | Intended / scored | Unchanged | Collateral / scored |
| --- | --- | --- | --- | --- | --- | --- |
| $TRANSFORM_CASE_CAPITAL | sentence-initial | 150 | 96.67% | 146/150 | 4 | 1/150 |
| $TRANSFORM_CASE_LOWER | internal/non-initial | 150 | 98.00% | 147/150 | 3 | 0/150 |

Sentence-initial means the first alphabetic token in a production-segmented source sentence; quotation punctuation may precede it. Casing position is determined from gold label slots and original source offsets. Tag names are retained without reversing or relabeling their generation direction.

## Missing word — actual SOURCE/TARGET restoration

N=150; exact match=61 (40.67%); intended repair=61/149; unchanged=74.

| Diagnostic | Count | Scored N |
| --- | --- | --- |
| exact_word_restored | 61 | 149 |
| correct_position | 66 | 149 |
| wrong_word | 5 | 149 |
| wrong_position | 0 | 149 |
| no_insertion | 83 | 149 |

The expected word comes from the actual SOURCE→TARGET token insertion. Insertion location is a zero-based boundary in original SOURCE tokens (0=before token 0; k=before source token k; n=after the last token). It must have a unique gold alignment; no SME prose or generation-operation description supplies the answer. Correct-position counts any inserted word at that boundary; exact-word-restored counts the expected word inserted anywhere. Wrong-word counts a non-reference insertion at the expected boundary; wrong-position counts the reference word inserted at another boundary. These can overlap when multiple insertions occur. Intended repair requires the exact gold source-relative edit, including its ordinal. No-insertion means no source-relative token insertion. Ambiguous paths are excluded from these locus counters and reported through scored N.

| Expected word from diff | Selected rows |
| --- | --- |
| Ang | 2 |
| At | 1 |
| Kung | 2 |
| Para | 1 |
| Sa | 1 |
| Upang | 1 |
| ang | 24 |
| at | 9 |
| ay | 5 |
| dahil | 3 |
| kay | 5 |
| kung | 2 |
| mga | 6 |
| na | 25 |
| nang | 2 |
| ng | 17 |
| ni | 4 |
| para | 2 |
| sa | 27 |
| si | 11 |

Expected-word and expected-boundary values are retained per row in raw predictions.

## Morphology — all eight authoritative tags

| Tag | N | Exact | Intended / scored | Unchanged | Wrong morphology surface / scored | Collateral / scored |
| --- | --- | --- | --- | --- | --- | --- |
| $TRANSFORM_VERB_BASE | 150 | 52.67% | 79/149 | 35 | 34/149 | 1/149 |
| $TRANSFORM_VERB_COMPACT | 150 | 71.33% | 108/150 | 12 | 29/149 | 2/150 |
| $TRANSFORM_VERB_COMPOBJ | 150 | 68.00% | 102/150 | 19 | 27/148 | 2/150 |
| $TRANSFORM_VERB_CONTACT | 150 | 72.67% | 110/150 | 19 | 20/150 | 2/150 |
| $TRANSFORM_VERB_CONTOBJ | 150 | 68.00% | 103/149 | 16 | 25/146 | 6/149 |
| $TRANSFORM_VERB_INCACT | 150 | 66.00% | 99/150 | 33 | 14/150 | 4/150 |
| $TRANSFORM_VERB_INCOBJ | 150 | 69.33% | 104/150 | 28 | 18/147 | 0/150 |
| $TRANSFORM_VERB_RECCOMP | 150 | 82.67% | 124/149 | 10 | 6/149 | 9/149 |

Wrong morphology surface is an unambiguous substitution at a gold morphology replacement locus to a non-reference surface. It is an operational reference mismatch, not a new linguistic judgment that the surface itself is implausible. Other operation types and ambiguous loci remain separately unscored for this submetric. No tag is collapsed into a single morphology result and no SME objection changes the gold label.

## Deterministic illustrative failures

At most two non-exact outputs per priority tag, selected by ascending pair ID after evaluation. This selects illustrations only; it never changes the evaluated sample or metric denominators.

### `$REPLACE_siya`

- Pair `21a142563bb1285fdbf3f72bf3f6c0e8`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: Matindi na raw talaga ang tama sa utak ng isang kilalang “rakista” at kahit mga kaanak nito ay hindi na niya makausap ng matino.
  - TARGET: Matindi na raw talaga ang tama sa utak ng isang kilalang “rakista” at kahit mga kaanak nito ay hindi na siya makausap ng matino.
  - OUTPUT: Matindi na raw talaga ang tama sa utak ng isang kilalang “rakista” at kahit mga kaanak nito ay hindi na niya makausap ng matino.
- Pair `4d2ee2f9da81910c2fdca4adaa9eaf07`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: E, ang huling manager pa naman niya ay sobrang bait at lahat ng talents nitong hawak ay dekada na ang binilang at hindi niya iniiwan at lahat ay money-maker.
  - TARGET: E, ang huling manager pa naman niya ay sobrang bait at lahat ng talents nitong hawak ay dekada na ang binilang at hindi siya iniiwan at lahat ay money-maker.
  - OUTPUT: E, ang huling manager pa naman niya ay sobrang bait at lahat ng talents nitong hawak ay dekada na ang binilang at hindi niya iniiwan at lahat ay money-maker.

### `$REPLACE_niya`

- Pair `1ba23c42bbcec82bbdc340e26cefa9ac`; UNIQUE_SOURCE_RELATIVE_ALIGNMENT; intended=True; collateral=True
  - SOURCE: Sa huling post siya kamakailan ng larawan sa mahabang tulay siya na kuha sa ibang bansa ay ipinaliwanag niya kung bakit hindi siya aktibo sa loob ng ilang linggo.
  - TARGET: Sa huling post niya kamakailan ng larawan sa mahabang tulay siya na kuha sa ibang bansa ay ipinaliwanag niya kung bakit hindi siya aktibo sa loob ng ilang linggo.
  - OUTPUT: Sa huling post niya kamakailan ng larawan sa mahabang tulay niya na kuha sa ibang bansa ay ipinaliwanag niya kung bakit hindi siya aktibo sa loob ng ilang linggo.
- Pair `6aa82291e4e629e2d2a1ab6b64488b64`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: AWARE kaya ang aktres na hindi nakapangalan sa kanya ang bahay na ibinigay ng kanyang mayamang boyfriend o posibleng maging hubby na siya sa tamang panahon?
  - TARGET: AWARE kaya ang aktres na hindi nakapangalan sa kanya ang bahay na ibinigay ng kanyang mayamang boyfriend o posibleng maging hubby na niya sa tamang panahon?
  - OUTPUT: AWARE kaya ang aktres na hindi nakapangalan sa kanya ang bahay na ibinigay ng kanyang mayamang boyfriend o posibleng maging hubby na siya sa tamang panahon?

### `$REPLACE_sila`

- Pair `a240213b96e02dab04e51fd4e90bd96f`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: Pinapahanap ko na si Chairman (Romando) Artes, magpapadala ako ng P100,000 premyo sa mga nanghuli para ma-encourage nila na manghuli.
  - TARGET: Pinapahanap ko na si Chairman (Romando) Artes, magpapadala ako ng P100,000 premyo sa mga nanghuli para ma-encourage sila na manghuli.
  - OUTPUT: Pinapahanap ko na si Chairman (Romando) Artes, magpapadala ako ng P100,000 premyo sa mga nanghuli para ma-encourage nila na manghuli.
- Pair `e3284d30666829ca47f805580b52f8da`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: Nagkataon lang daw na ang babaeng sinasabing apple of the eye ng aktor kaibigan din ng kanyang mga friends kaya pictorial nila to the max.
  - TARGET: Nagkataon lang daw na ang babaeng sinasabing apple of the eye ng aktor kaibigan din ng kanyang mga friends kaya pictorial sila to the max.
  - OUTPUT: Nagkataon lang daw na ang babaeng sinasabing apple of the eye ng aktor kaibigan din ng kanyang mga friends kaya pictorial nila to the max.

### `$REPLACE_nila`

- Pair `60ebf99f2fab6bb612a5c82182f2b79c`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: Natanong namin kung kumusta na ‘yung kinunan sila ng alahas na kapalit ng paintings niya dahil first time niyang makapagbigay ng alahas sa asawa.
  - TARGET: Natanong namin kung kumusta na ‘yung kinunan nila ng alahas na kapalit ng paintings niya dahil first time niyang makapagbigay ng alahas sa asawa.
  - OUTPUT: Natanong namin kung kumusta na ‘yung kinunan sila ng alahas na kapalit ng paintings niya dahil first time niyang makapagbigay ng alahas sa asawa.
- Pair `c76a7497a1a9ca96e6046998cc59b2d8`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: Dumarami ang mga girls at mga beki ang nagkakainteres kay Hernandez dahil sa kagwapuhan at kakaibang karisma nito, lalo na kapag napapanood daw sila sa Senate hearing.
  - TARGET: Dumarami ang mga girls at mga beki ang nagkakainteres kay Hernandez dahil sa kagwapuhan at kakaibang karisma nito, lalo na kapag napapanood daw nila sa Senate hearing.
  - OUTPUT: Dumarami ang mga girls at mga beki ang nagkakainteres kay Hernandez dahil sa kagwapuhan at kakaibang karisma nito, lalo na kapag napapanood daw sila sa Senate hearing.

### `$TRANSFORM_CASE_CAPITAL`

- Pair `471409c3d039da603607f273c24d9523`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: yang hinihinge mo trabaho nayan ng ibat ibang tao.
  - TARGET: Yang hinihinge mo trabaho nayan ng ibat ibang tao.
  - OUTPUT: yang hinihinge mo trabaho nayan ng ibat ibang tao.
- Pair `87f612982921f30d73dd84629f3e1fa6`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: kahit sa taong sinabotahe ako.
  - TARGET: Kahit sa taong sinabotahe ako.
  - OUTPUT: kahit sa taong sinabotahe ako.

### `$TRANSFORM_CASE_LOWER`

- Pair `7bc5aa8bc68b6c67fb409601672399cc`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: Kwento naman ni Kris, Kay Perry noya nahanap ang mga bagay ná siguro ay hinahanap niya rin sa kanyang career.
  - TARGET: Kwento naman ni Kris, kay Perry noya nahanap ang mga bagay ná siguro ay hinahanap niya rin sa kanyang career.
  - OUTPUT: Kwento naman ni Kris, Kay Perry noya nahanap ang mga bagay ná siguro ay hinahanap niya rin sa kanyang career.
- Pair `972713ac7dc252b520198db790c66c93`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: Dagdag pa niya, Sa kani-kanilang social media account na lang sila maglabas ng kanilang mga opinyon at pahayag.
  - TARGET: Dagdag pa niya, sa kani-kanilang social media account na lang sila maglabas ng kanilang mga opinyon at pahayag.
  - OUTPUT: Dagdag pa niya, Sa kani-kanilang social media account na lang sila maglabas ng kanilang mga opinyon at pahayag.

### `$APPEND_t1`

- Pair `05b9fdb0bdf68208911645216cad0346`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: Panawagan pa niya, dapat polycarbonate at matibay ang passport hindi basta-basta mapunit.
  - TARGET: Panawagan pa niya, dapat polycarbonate at matibay ang passport para hindi basta-basta mapunit.
  - OUTPUT: Panawagan pa niya, dapat polycarbonate at matibay ang passport hindi basta-basta mapunit.
- Pair `0b94cc2180ea70ec31a699bcc6d8961a`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: Ito’y matapos umabot sa 500% ang bilang at porsiyento ng mga Pilipinong may edad 15 hanggang 25 nagkaroon ng mga nasabing sakit at kondisyon.
  - TARGET: Ito’y matapos umabot sa 500% ang bilang at porsiyento ng mga Pilipinong may edad 15 hanggang 25 na nagkaroon ng mga nasabing sakit at kondisyon.
  - OUTPUT: Ito’y matapos umabot sa 500% ang bilang at porsiyento ng mga Pilipinong may edad 15 hanggang 25 nagkaroon ng mga nasabing sakit at kondisyon.

### `$TRANSFORM_VERB_BASE`

- Pair `046355a24a009878825f66ea23bce3fb`; UNIQUE_SOURCE_RELATIVE_ALIGNMENT; intended=False; collateral=False
  - SOURCE: Iniisip ko na lang hindi ko sila magpapakilala.
  - TARGET: Iniisip ko na lang hindi ko sila kilala.
  - OUTPUT: Iniisip ko na lang hindi ko sila kinikilala.
- Pair `0c77ebcb2c6671caa4406e45e919befe`; UNIQUE_SOURCE_RELATIVE_ALIGNMENT; intended=False; collateral=False
  - SOURCE: Matinding banat at panghuhusga raw ang tinanggap niya mula sa mga tao dahil sa pakikipagrelasyon niya kay Ogie na kinakasal pa noon sa dati nitong asawang Australian beauty queen na si Michelle Van Eimeren.
  - TARGET: Matinding banat at panghuhusga raw ang tinanggap niya mula sa mga tao dahil sa pakikipagrelasyon niya kay Ogie na kasal pa noon sa dati nitong asawang Australian beauty queen na si Michelle Van Eimeren.
  - OUTPUT: Matinding banat at panghuhusga raw ang tinanggap niya mula sa mga tao dahil sa pakikipagrelasyon niya kay Ogie na ikakasal pa noon sa dati nitong asawang Australian beauty queen na si Michelle Van Eimeren.

### `$TRANSFORM_VERB_COMPACT`

- Pair `029f7d6d1fc0780f01d1d479a3494d0e`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: Ito rin ang dahilan kung bakit pinili niyang huwag lalabas sa mga programang katapat ng kanilang noontime show.
  - TARGET: Ito rin ang dahilan kung bakit pinili niyang huwag lumabas sa mga programang katapat ng kanilang noontime show.
  - OUTPUT: Ito rin ang dahilan kung bakit pinili niyang huwag lalabas sa mga programang katapat ng kanilang noontime show.
- Pair `0aa48a9079b20f84b227ebf12ea65b47`; UNIQUE_SOURCE_RELATIVE_ALIGNMENT; intended=False; collateral=False
  - SOURCE: Yan ang hamon ng madlang pipol sa pamunuan ng Light Rail Transit Authority (LRTA) sa naturang vlogger na lagay daw sa buhay ng mga kapwa niya pasahero sa panganib.
  - TARGET: Yan ang hamon ng madlang pipol sa pamunuan ng Light Rail Transit Authority (LRTA) sa naturang vlogger na naglagay daw sa buhay ng mga kapwa niya pasahero sa panganib.
  - OUTPUT: Yan ang hamon ng madlang pipol sa pamunuan ng Light Rail Transit Authority (LRTA) sa naturang vlogger na naglalagay daw sa buhay ng mga kapwa niya pasahero sa panganib.

### `$TRANSFORM_VERB_COMPOBJ`

- Pair `00f9050c1dcb01e20a3a55d1ccd61d6c`; UNIQUE_SOURCE_RELATIVE_ALIGNMENT; intended=False; collateral=False
  - SOURCE: Kahapon, nagpa-presscon nga ang nanay ni Carlos kasama ang kanyang legal counsel na si Atty. Raymond Fortun (na libreng nagbigay ang serbisyo), kung saan humingi ito ng patawad sa anak.
  - TARGET: Kahapon, nagpa-presscon nga ang nanay ni Carlos kasama ang kanyang legal counsel na si Atty. Raymond Fortun (na libreng ibinigay ang serbisyo), kung saan humingi ito ng patawad sa anak.
  - OUTPUT: Kahapon, nagpa-presscon nga ang nanay ni Carlos kasama ang kanyang legal counsel na si Atty. Raymond Fortun (na libreng ibinibigay ang serbisyo), kung saan humingi ito ng patawad sa anak.
- Pair `01da5eb0fb511aaaf48e68a4cd7f9f16`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: PAGKATAPOS gawing “santo” ng mga niloloko at pinagtaksilan ang Kapuso actress na si Heart Evangelista, si Angelica Panganiban naman ngayon ang hiningan ng “prayer petition” ng netizens.
  - TARGET: PAGKATAPOS gawing “santo” ng mga niloko at pinagtaksilan ang Kapuso actress na si Heart Evangelista, si Angelica Panganiban naman ngayon ang hiningan ng “prayer petition” ng netizens.
  - OUTPUT: PAGKATAPOS gawing “santo” ng mga niloloko at pinagtaksilan ang Kapuso actress na si Heart Evangelista, si Angelica Panganiban naman ngayon ang hiningan ng “prayer petition” ng netizens.

### `$TRANSFORM_VERB_CONTACT`

- Pair `0bdca49c80da6dd996684177629ae0a7`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: Feeling ko lang po, lumabas yung pagiging mom niya na, ‘O ganito.
  - TARGET: Feeling ko lang po, lalabas yung pagiging mom niya na, ‘O ganito.
  - OUTPUT: Feeling ko lang po, lumabas yung pagiging mom niya na, ‘O ganito.
- Pair `0e1177375c811676d186ce20e708d512`; UNIQUE_SOURCE_RELATIVE_ALIGNMENT; intended=False; collateral=False
  - SOURCE: Siguro ni piso hindi ako tulong.
  - TARGET: Siguro ni piso hindi ako tutulong.
  - OUTPUT: Siguro ni piso hindi ako tinulungan.

### `$TRANSFORM_VERB_CONTOBJ`

- Pair `0011790493d22a9d9e4b6f06d6013ab7`; UNIQUE_SOURCE_RELATIVE_ALIGNMENT; intended=False; collateral=False
  - SOURCE: Totoong mapangahas at palaban ang mga love scenes na ginawa nila sa pelikula pero hindi naman daw sila umabot sa puntong tawag na silang mga “pornstar”.
  - TARGET: Totoong mapangahas at palaban ang mga love scenes na ginawa nila sa pelikula pero hindi naman daw sila umabot sa puntong tatawagin na silang mga “pornstar”.
  - OUTPUT: Totoong mapangahas at palaban ang mga love scenes na ginawa nila sa pelikula pero hindi naman daw sila umabot sa puntong tinatawag na silang mga “pornstar”.
- Pair `0c4ae30cc9cada842394710448e43e96`; UNIQUE_SOURCE_RELATIVE_ALIGNMENT; intended=False; collateral=False
  - SOURCE: Pero nu’ng iniiwan-iwan mo kami (kung kelan mo gusto, kung kelan mo kmi bunabalik scenario) , dmo sila inisip??
  - TARGET: Pero nu’ng iniiwan-iwan mo kami (kung kelan mo gusto, kung kelan mo kmi babalikan scenario) , dmo sila inisip??
  - OUTPUT: Pero nu’ng iniiwan-iwan mo kami (kung kelan mo gusto, kung kelan mo kmi binalikan scenario) , dmo sila inisip??

### `$TRANSFORM_VERB_INCACT`

- Pair `08cd0b804e72fc2e7695d2dc0a28abca`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: SA lahat ng nagtanong kung naging boyfriend nga ba ni Judy Ann Santos ang yumaong aktor na si Rico Yan, may diretsahang sagot diyan ang Soap Opera Queen.
  - TARGET: SA lahat ng nagtatanong kung naging boyfriend nga ba ni Judy Ann Santos ang yumaong aktor na si Rico Yan, may diretsahang sagot diyan ang Soap Opera Queen.
  - OUTPUT: SA lahat ng nagtanong kung naging boyfriend nga ba ni Judy Ann Santos ang yumaong aktor na si Rico Yan, may diretsahang sagot diyan ang Soap Opera Queen.
- Pair `0ab9a7d2b4f288af783a96b1758f8a96`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: Napag-alaman kasi ng aktres na may 47 aso na nasa “death row” ngayon ng ilang city pounds sa iba’t ibang bahagi ng bansa dahil sa pagpapabaya ng mga taong dating nag-alaga sa kanila.
  - TARGET: Napag-alaman kasi ng aktres na may 47 aso na nasa “death row” ngayon ng ilang city pounds sa iba’t ibang bahagi ng bansa dahil sa pagpapabaya ng mga taong dating nag-aalaga sa kanila.
  - OUTPUT: Napag-alaman kasi ng aktres na may 47 aso na nasa “death row” ngayon ng ilang city pounds sa iba’t ibang bahagi ng bansa dahil sa pagpapabaya ng mga taong dating nag-alaga sa kanila.

### `$TRANSFORM_VERB_INCOBJ`

- Pair `072c2f4a3f2113555264348def5a7874`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: Kalaunan, nakilala ni Cream si John Louis, isang mayamang dentista na inamin niyang ginusto na niya.
  - TARGET: Kalaunan, nakilala ni Cream si John Louis, isang mayamang dentista na inamin niyang nagugustuhan na niya.
  - OUTPUT: Kalaunan, nakilala ni Cream si John Louis, isang mayamang dentista na inamin niyang ginusto na niya.
- Pair `1a68753e93e54aaf95466b4ac8346eeb`; UNIQUE_SOURCE_RELATIVE_ALIGNMENT; intended=False; collateral=False
  - SOURCE: Samantala, ang nag-iisang anak nina Richard at Lucy na si Juliana Gomez na 23 years old na sa Setyembre 8 kaya ang tanong ni Bea kung binigay niya ng advice tungkol sa lovelife.
  - TARGET: Samantala, ang nag-iisang anak nina Richard at Lucy na si Juliana Gomez na 23 years old na sa Setyembre 8 kaya ang tanong ni Bea kung binibigyan niya ng advice tungkol sa lovelife.
  - OUTPUT: Samantala, ang nag-iisang anak nina Richard at Lucy na si Juliana Gomez na 23 years old na sa Setyembre 8 kaya ang tanong ni Bea kung bibigyan niya ng advice tungkol sa lovelife.

### `$TRANSFORM_VERB_RECCOMP`

- Pair `0e1b22233c2705d98c0a2511b77e2e9e`; UNIQUE_SOURCE_RELATIVE_ALIGNMENT; intended=False; collateral=True
  - SOURCE: Sa isang panayam sa kanya noong nagbalik lamang niya sa bansa ay nagpahiwatig siya na hiwalay na sila ng kanyang asawa.
  - TARGET: Sa isang panayam sa kanya noong kababalik lamang niya sa bansa ay nagpahiwatig siya na hiwalay na sila ng kanyang asawa.
  - OUTPUT: Sa isang panayam sa kanya noong nagbalik lamang siya sa bansa ay nagpahiwatig siya na hiwalay na sila ng kanyang asawa.
- Pair `101963140c47c00b706a3f5d2adff990`; UNCHANGED_SOURCE; intended=False; collateral=False
  - SOURCE: Kahit nanggaling pa lamang sa ospital ng kanyang ama, agad umano itong sumama sa paghahanap sa cellphone.
  - TARGET: Kahit kagagaling pa lamang sa ospital ng kanyang ama, agad umano itong sumama sa paghahanap sa cellphone.
  - OUTPUT: Kahit nanggaling pa lamang sa ospital ng kanyang ama, agad umano itong sumama sa paghahanap sa cellphone.


Five-pass evaluation: **NOT RUN**. All iterative diagnostics: **NOT EVALUATED — single-pass experiment**.
