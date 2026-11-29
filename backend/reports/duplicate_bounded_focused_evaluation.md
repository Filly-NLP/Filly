# Focused evaluation of bounded duplicate correction

Generated: 2026-10-29T10:37:39+00:00

## Experiment identity

- Parent checkpoint SHA-256: `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09`
- Candidate checkpoint SHA-256: `65d5ad2dc2703d527587e0e6ab860d36d4e85ef9f790c1ebc36d7299b4ff23f1`
- Candidate run: `run-20261021T120153Z-e7cc212d`; experiment `duplicate-bounded-mixed-v1-seed42`; 3,200 examples (1,280 diversified duplicate + 1,920 replay), 400 micro-batches, 100 optimizer updates, one bounded epoch.
- Frozen stress suite: `120` rows, SHA-256 `ae6680ea78851303ac1d9c3fd0ac158d5c89408f734d549e3aac48dafb50be16`; 100 positive corruptions and 20 identity controls.
- Evaluator commit: FILLY `f16d0fbb4866c624267fe6b4a8b6c1b66870b7b3`, Grammar-Error-Correction `a2ea71d96ffc12434966673f24cbeae812f2a242`. Code fingerprint: `c6b6ace8176cf8a001143e049e4ac313051310db6289bcc3050d1d663813cfc2`.
- Parent run source snapshot SHA-256: `363f61cc3f05de6d47c6eb0d7fd6d928dbad6eadfdcba25eb7f8121f70d36fa0`. Candidate adapter: `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\backend\scripts\evaluate_duplicate_candidate_adapter.py` SHA-256 `5c8348eb1cb4b6aa65bdf17e7272fade5a3d47e6211cd762e695e3eda99c65ef`. Current report helper SHA-256: `6fb04686c0fb6aed66a8a929bad727950415135a67147f94b6505c47acac77ae`.
- Inference: device `cpu`, five dependent native FILLY passes, unchanged checkpoint decoder thresholds, preprocessing, sentence handling and tokenizer.
- Candidate validator adapter was explicitly user-authorized. It validated candidate provenance and tensor schema against pinned envelopes; native candidate loading still performed a strict full-state load and native five-pass inference.
- `final_test_opened = false`.

## CPU benchmark

The first 8 cases per checkpoint covered interior_function, interior_content, initial_function, initial_content, punctuation_function, final_content, identity_repeat, identity_plain. Each model was constructed once for inference, with no per-case checkpoint reload. Two earlier candidate loading attempts stopped during metadata validation and produced no forward passes. Parent benchmark was 11.9s rounded (~1.49s/case); candidate load was 18.8s and its benchmark was 11.85s (1.48s/case). Parent 120-case inference is approximately 203s based on the saved trace window; the process-window remainder is approximately 40s and combines startup/load with other overhead (parent model-load time was not isolated). Candidate 120-case inference measured 194.4s. The paired 240-case projection including estimated loads/overhead was 439.5s (7.3 min); the completed paired runtime estimate was 456.2s (7.60 min). Combined inference-only time was approximately 397.4s.
Candidate forward hooks observed 600 forwards; eval mode and `torch.inference_mode()` were true for every candidate forward. The interrupted parent run did not persist its forward-hook observations. Its 120-by-5 saved outputs match the preserved historical trace at every pass.

## Pass-by-pass duplicate comparison

| Pass | Model | TP | FP | FN | Precision | Recall | F0.5 | Exact / 100 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Parent | 23 | 29 | 77 | 0.4423 | 0.2300 | 0.3734 | 23/100 |
| 1 | Candidate | 56 | 9 | 44 | 0.8615 | 0.5600 | 0.7778 | 52/100 |
| 2 | Parent | 26 | 30 | 74 | 0.4643 | 0.2600 | 0.4012 | 23/100 |
| 2 | Candidate | 56 | 15 | 44 | 0.7887 | 0.5600 | 0.7292 | 46/100 |
| 3 | Parent | 26 | 27 | 74 | 0.4906 | 0.2600 | 0.4167 | 26/100 |
| 3 | Candidate | 56 | 17 | 44 | 0.7671 | 0.5600 | 0.7143 | 46/100 |
| 4 | Parent | 26 | 27 | 74 | 0.4906 | 0.2600 | 0.4167 | 26/100 |
| 4 | Candidate | 56 | 17 | 44 | 0.7671 | 0.5600 | 0.7143 | 46/100 |
| 5 | Parent | 26 | 27 | 74 | 0.4906 | 0.2600 | 0.4167 | 26/100 |
| 5 | Candidate | 56 | 17 | 44 | 0.7671 | 0.5600 | 0.7143 | 46/100 |

## Seen/unseen, function/content, position, and subword groups

Here, **unseen** means the duplicate form was absent from the original 15-form Stage-3 TRAIN inventory used for this frozen grouping. It does not establish that the form was absent from the diversified candidate TRAIN examples.

### Pass 1

| Group | Parent | Candidate |
|---|---:|---:|
| Seen duplicate forms | 23/36 | 32/36 |
| Unseen duplicate forms | 0/64 | 20/64 |
| Function words | 23/50 | 36/50 |
| Content words | 0/50 | 16/50 |
| Sentence-initial | 0.0/30.0 | 25.0/30.0 |
| Interior | 17.0/40.0 | 19.0/40.0 |
| Sentence-final | 0.0/15.0 | 2.0/15.0 |
| Punctuation-adjacent | 6.0/15.0 | 6.0/15.0 |
| One subword | 23/87 | 48/87 |
| Multiple subwords | 0.0/13.0 | 4.0/13.0 |

### Pass 5

| Group | Parent | Candidate |
|---|---:|---:|
| Seen duplicate forms | 26/36 | 28/36 |
| Unseen duplicate forms | 0/64 | 18/64 |
| Function words | 26/50 | 32/50 |
| Content words | 0/50 | 14/50 |
| Sentence-initial | 3.0/30.0 | 22.0/30.0 |
| Interior | 17.0/40.0 | 18.0/40.0 |
| Sentence-final | 0.0/15.0 | 2.0/15.0 |
| Punctuation-adjacent | 6.0/15.0 | 4.0/15.0 |
| One subword | 26/87 | 44/87 |
| Multiple subwords | 0.0/13.0 | 2.0/13.0 |

## Improvements and regressions

Pass-5 exact improvements (parent failed, candidate succeeded): **23**. Regressions (parent succeeded, candidate failed): **3**. Full per-case rows and separate lists are in the machine-readable CSVs.
Improvement counts by focus group (overlapping): unseen 18, content 14, sentence initial 19, multi subword 2.
Of the regressions, **0** were already present at Pass 1 and **3** first appeared during later passes. Old seen function-word regressions: **3**.
Candidate Pass 1 exact cases: 52/100; Pass 5 exact cases: 46/100. Of the Pass-1 exact cases, **6** were incorrect by Pass 5; 0 cases recovered from incorrect at Pass 1 to correct at Pass 5.
Regression category counts (groups can overlap): seen 3, unseen 0, function 3, content 0, sentence initial 0, interior 1, sentence final 0, punctuation adjacent 2, one subword 3, multi subword 0.

Representative Pass-5 exact improvements:

| Case | Group | Source → gold | Parent P1 → P5 | Candidate P1 → P5 |
|---|---|---|---|---|
| d43cc60f62c9f983c2b6 | unseen, content, interior, multi-subword | Alagang-alaga ngayon ng aktor ang kanyang pregnant wife dahil medyo delikado ang pagdadalang-tao pagdadalang-tao nito. → Alagang-alaga ngayon ng aktor ang kanyang pregnant wife dahil medyo delikado ang pagdadalang-tao nito. | Alagang-alaga ngayon ng aktor ang kanyang pregnant wife dahil medyo delikado ang pagdadalang-tao sa pagdadalang-tao nito. → Alagang-alaga ngayon ng aktor ang kanyang pregnant wife dahil medyo delikado ang pagdadalang-tao sa pagdadalang-tao nito. | Alagang-alaga ngayon ng aktor ang kanyang pregnant wife dahil medyo delikado ang pagdadalang-tao nito. → Alagang-alaga ngayon ng aktor ang kanyang pregnant wife dahil medyo delikado ang pagdadalang-tao nito. |
| a9205b68e21a430703fd | unseen, content, interior, one-subword | Sampung taong gulang si Liza nang mag-decide siyang pumunta ng Pilipinas para tumira sa amang si John Castillo Soberano na hiwalay na noon sa mommy niyang niyang Amerikana na si Jacqulyn Elizabeth Hanley at simula noon ay ang paternal grandparents na niya ang nag-alaga sa kanya. → Sampung taong gulang si Liza nang mag-decide siyang pumunta ng Pilipinas para tumira sa amang si John Castillo Soberano na hiwalay na noon sa mommy niyang Amerikana na si Jacqulyn Elizabeth Hanley at simula noon ay ang paternal grandparents na niya ang nag-alaga sa kanya. | Sampung taong gulang si Liza nang mag-decide siyang pumunta ng Pilipinas para tumira sa amang si John Castillo Soberano na hiwalay na noon sa mommy niyang niyang Amerikana na si Jacqulyn Elizabeth Hanley at simula noon ay ang paternal grandparents na niya ang nag-alaga sa kanya. → Sampung taong gulang si Liza nang mag-decide siyang pumunta ng Pilipinas para tumira sa amang si John Castillo Soberano na hiwalay na noon sa mommy niyang niyang Amerikana na si Jacqulyn Elizabeth Hanley at simula noon ay ang paternal grandparents na niya ang nag-alaga sa kanya. | Sampung taong gulang si Liza nang mag-decide siyang pumunta ng Pilipinas para tumira sa amang si John Castillo Soberano na hiwalay na noon sa mommy niyang Amerikana na si Jacqulyn Elizabeth Hanley at simula noon ay ang paternal grandparents na niya ang nag-alaga sa kanya. → Sampung taong gulang si Liza nang mag-decide siyang pumunta ng Pilipinas para tumira sa amang si John Castillo Soberano na hiwalay na noon sa mommy niyang Amerikana na si Jacqulyn Elizabeth Hanley at simula noon ay ang paternal grandparents na niya ang nag-alaga sa kanya. |
| 7c7a36674418b7f442fa | unseen, function, sentence-initial, one-subword | And And ang sipag niyang mag-vlog! → And ang sipag niyang mag-vlog! | And and ang sipag niyang mag-vlog! → And and ang sipag niyang mag-vlog! | And ang sipag niyang mag-vlog! → And ang sipag niyang mag-vlog! |
| 3d73f4561198e83f6445 | unseen, content, sentence-initial, multi-subword | Nahihiya Nahihiya pa rin ako. → Nahihiya pa rin ako. | Nahihiya Nahihiya pa rin ako. → Nahihiya Nahihiya pa rin ako. | Nahihiya pa rin ako. → Nahihiya pa rin ako. |
| 5d54355e9c76ba9ffa55 | unseen, function, sentence-initial, one-subword | In In fairness, humingi naman ng paumanhin ang pamilya Barretto kay PDuterte matapos ang iskandalo. → In fairness, humingi naman ng paumanhin ang pamilya Barretto kay PDuterte matapos ang iskandalo. | In in fairness, humingi naman ng paumanhin ang pamilya Barretto kay PDuterte matapos ang iskandalo. → In in fairness, humingi naman ng paumanhin ang pamilya Barretto kay PDuterte matapos ang iskandalo. | In fairness, humingi naman ng paumanhin ang pamilya Barretto kay PDuterte matapos ang iskandalo. → In fairness, humingi naman ng paumanhin ang pamilya Barretto kay PDuterte matapos ang iskandalo. |
| 9fd551e36f4a0c21b42e | seen, function, sentence-initial, one-subword | Sa Sa kasalukuyan, World No. 29 si Alex at produkto ng Rafa Nadal Academy. → Sa kasalukuyan, World No. 29 si Alex at produkto ng Rafa Nadal Academy. | Sa sa kasalukuyan, World No. 29 si Alex at produkto ng Rafa Nadal Academy. → Sa sa kasalukuyan, World No. 29 si Alex at produkto ng Rafa Nadal Academy. | Sa kasalukuyan, World No. 29 si Alex at produkto ng Rafa Nadal Academy. → Sa kasalukuyan, World No. 29 si Alex at produkto ng Rafa Nadal Academy. |
| 067cd5f44ac829ccc381 | seen, function, sentence-initial, one-subword | At At sa ating pagkakaalam, siya po ay um-attend sa isang kasalan. → At sa ating pagkakaalam, siya po ay um-attend sa isang kasalan. | At at sa ating pagkakaalam, siya po ay um-attend sa isang kasalan. → At at sa ating pagkakaalam, siya po ay um-attend sa isang kasalan. | At sa ating pagkakaalam, siya po ay um-attend sa isang kasalan. → At sa ating pagkakaalam, siya po ay um-attend sa isang kasalan. |
| f34ce4bb7b67d71d8a97 | seen, function, sentence-initial, one-subword | Para Para kontrahin ito, gumamit ang CIRIS ng tinatawag nilang ARM Framework: Awareness, Resilience at Motivation. → Para kontrahin ito, gumamit ang CIRIS ng tinatawag nilang ARM Framework: Awareness, Resilience at Motivation. | Para para kontrahin ito, gumamit ang CIRIS ng tinatawag nilang ARM Framework: Awareness, Resilience at Motivation. → Para para kontrahin ito, gumamit ang CIRIS ng tinatawag nilang ARM Framework: Awareness, Resilience at Motivation. | Para kontrahin ito, gumamit ang CIRIS ng tinatawag nilang ARM Framework: Awareness, Resilience at Motivation. → Para kontrahin ito, gumamit ang CIRIS ng tinatawag nilang ARM Framework: Awareness, Resilience at Motivation. |

Representative Pass-5 regressions (parent correct, candidate failed; total 3):

| Case | Group | Source to gold | Parent P1 to P5 | Candidate P1 to P5 |
|---|---|---|---|---|
| 7ab9cec728951c3eb2f6 | seen, function, interior, one-subword | Nabanggit ito dati ng bilyonarya na malaking halaga ang hindi nabayaran ng kumpanya niya na aabot sa 609 million baht worth of debentures at iba pang branches nito na na umabot pa sa 3.36 billion baht. to Nabanggit ito dati ng bilyonarya na malaking halaga ang hindi nabayaran ng kumpanya niya na aabot sa 609 million baht worth of debentures at iba pang branches nito na umabot pa sa 3.36 billion baht. | Nabanggit ito dati ng bilyonarya na malaking halaga ang hindi nabayaran ng kumpanya niya na aabot sa 609 million baht worth of debentures at iba pang branches nito na umabot pa sa 3.36 billion baht. to Nabanggit ito dati ng bilyonarya na malaking halaga ang hindi nabayaran ng kumpanya niya na aabot sa 609 million baht worth of debentures at iba pang branches nito na umabot pa sa 3.36 billion baht. | Nabanggit ito dati ng bilyonarya na malaking halaga ang hindi nabayaran ng kumpanya niya na aabot sa 609 million baht worth of debentures at iba pang branches nito na umabot pa sa 3.36 billion baht. to Nabanggit ito dati ng bilyonarya na malaking halaga ang hindi nabayaran ng kumpanya niya na umabot sa 609 million baht worth of debentures at iba pang branches nito na umabot pa sa 3.36 billion baht. |
| e8168ef0efeefa5abc85 | seen, function, punctuation-adjacent, one-subword | Bukod rito ay nagregalo rin siya ng cellphone, alahas, at at pera panimula sa pamilya. to Bukod rito ay nagregalo rin siya ng cellphone, alahas, at pera panimula sa pamilya. | Bukod rito ay nagregalo rin siya ng cellphone, alahas, at pera panimula sa pamilya. to Bukod rito ay nagregalo rin siya ng cellphone, alahas, at pera panimula sa pamilya. | Bukod rito ay nagregalo rin siya ng cellphone, alahas, at pera panimula sa pamilya. to Bukod dito ay nagregalo rin siya ng cellphone, alahas, at pera sa pamilya. |
| 3b3c1822f0998da6db5e | seen, function, punctuation-adjacent, one-subword | THERE will always be some big revelation in every episode of the hottest talk show in town, ang ang “TikTalks” na napapanood sa TV5 pagkatapos ng FIBA games tuwing Linggo. to THERE will always be some big revelation in every episode of the hottest talk show in town, ang “TikTalks” na napapanood sa TV5 pagkatapos ng FIBA games tuwing Linggo. | THERE will always be some big revelation in every episode of the hottest talk show in town, ang “TikTalks” na napapanood sa TV5 pagkatapos ng FIBA games tuwing Linggo. to THERE will always be some big revelation in every episode of the hottest talk show in town, ang “TikTalks” na napapanood sa TV5 pagkatapos ng FIBA games tuwing Linggo. | THERE will always be some big revelation in every episode of the hottest talk show in town, ang “TikTalks” na napapanood sa TV5 pagkatapos ng FIBA games tuwing Linggo. to Will always be some big revelation in every episode of the hottest talk show in town, ang “TikTalks” na napapanood sa TV5 pagkatapos ng FIBA games tuwing Linggo. |

Candidate-correct-at-Pass-1 cases lost by Pass 5 (total 6):

| Case | Group | Source to gold | Candidate P1 to P5 |
|---|---|---|---|
| 97c5632d3e4bbbd70493 | unseen, content, sentence-initial, multi-subword | Nag-post Nag-post rin si Vanessa ng mga screenshots ng conversation nila ng naturang rapper pero hindi pa rin nito nire-reveal ang pangalan ng rapper na nangungulit sa kanya. to Nag-post rin si Vanessa ng mga screenshots ng conversation nila ng naturang rapper pero hindi pa rin nito nire-reveal ang pangalan ng rapper na nangungulit sa kanya. | Nag-post rin si Vanessa ng mga screenshots ng conversation nila ng naturang rapper pero hindi pa rin nito nire-reveal ang pangalan ng rapper na nangungulit sa kanya. to Nag-post din si Vanessa ng mga screenshots ng conversation nila ng naturang rapper pero hindi pa rin nito nire-reveal ang pangalan ng rapper na nangungulit sa kanya. |
| 2ae5f39f4079e3a7ebc4 | unseen, content, sentence-initial, multi-subword | Hati Hati ang opinyon ko sa puntong ito dahil habang may mga idealistic na maituturing ay hindi maiiwasan ang katotohanan na meron rin sa kanila ay pawang mga “Bimpo” lamang. to Hati ang opinyon ko sa puntong ito dahil habang may mga idealistic na maituturing ay hindi maiiwasan ang katotohanan na meron rin sa kanila ay pawang mga “Bimpo” lamang. | Hati ang opinyon ko sa puntong ito dahil habang may mga idealistic na maituturing ay hindi maiiwasan ang katotohanan na meron rin sa kanila ay pawang mga “Bimpo” lamang. to Hati ang opinyon ko sa puntong ito dahil habang may mga idealistic na maituturing ay hindi maiiwasan ang katotohanan na meron din sa kanila ay pawang mga “Bimpo” lamang. |
| 408affea197fa59f3e12 | seen, function, sentence-initial, one-subword | Sa Sa iyo po ang lahat ng aking papuri Father God. to Sa iyo po ang lahat ng aking papuri Father God. | Sa iyo po ang lahat ng aking papuri Father God. to Sa iyo po ang lahat ng aking papuri kay Father God. |
| 7ab9cec728951c3eb2f6 | seen, function, interior, one-subword | Nabanggit ito dati ng bilyonarya na malaking halaga ang hindi nabayaran ng kumpanya niya na aabot sa 609 million baht worth of debentures at iba pang branches nito na na umabot pa sa 3.36 billion baht. to Nabanggit ito dati ng bilyonarya na malaking halaga ang hindi nabayaran ng kumpanya niya na aabot sa 609 million baht worth of debentures at iba pang branches nito na umabot pa sa 3.36 billion baht. | Nabanggit ito dati ng bilyonarya na malaking halaga ang hindi nabayaran ng kumpanya niya na aabot sa 609 million baht worth of debentures at iba pang branches nito na umabot pa sa 3.36 billion baht. to Nabanggit ito dati ng bilyonarya na malaking halaga ang hindi nabayaran ng kumpanya niya na umabot sa 609 million baht worth of debentures at iba pang branches nito na umabot pa sa 3.36 billion baht. |
| e8168ef0efeefa5abc85 | seen, function, punctuation-adjacent, one-subword | Bukod rito ay nagregalo rin siya ng cellphone, alahas, at at pera panimula sa pamilya. to Bukod rito ay nagregalo rin siya ng cellphone, alahas, at pera panimula sa pamilya. | Bukod rito ay nagregalo rin siya ng cellphone, alahas, at pera panimula sa pamilya. to Bukod dito ay nagregalo rin siya ng cellphone, alahas, at pera sa pamilya. |

Representative candidate failures remaining after Pass 5 (total 54 of 100):

| Case | Group | Source to gold | Parent P5 | Candidate P1 to P5 |
|---|---|---|---|---|
| a19f516ef310a8f55d44 | unseen, function, interior, one-subword | Kaagad na tumawag si Ginoong Carlo o o CLK kay Atty. Annette kung posible bang ma-accomodate ang “It’s Showtime” at hindi naman nagdalawang-salita ang ABS-CBN executive at in-offer nga ang GTV channel. to Kaagad na tumawag si Ginoong Carlo o CLK kay Atty. Annette kung posible bang ma-accomodate ang “It’s Showtime” at hindi naman nagdalawang-salita ang ABS-CBN executive at in-offer nga ang GTV channel. | Kaagad na tumawag si Ginoong Carlo o o CLK kay Atty. Annette kung posible bang ma-accomodate ang “It’s Showtime” at hindi naman nagdalawang-salita ang ABS-CBN executive at in-offer nga ang GTV channel. | Kaagad na tumawag si Ginoong Carlo o o CLK kay Atty. Annette kung posible bang ma-accomodate ang “It’s Showtime” at hindi naman nagdalawang-salita ang ABS-CBN executive at in-offer nga ang GTV channel. to Kaagad na tumawag si Ginoong Carlo o o CLK kay Atty. Annette kung posible bang ma-accomodate ang “It’s Showtime” at hindi naman nagdalawang-salita ang ABS-CBN executive at in-offer nga ang GTV channel. |
| b9530929c1ff3159ada3 | unseen, content, interior, one-subword | Inaasahang dadalo dadalo rin sina Arjo at Maine sa wedding nina Maja at Rambo. to Inaasahang dadalo rin sina Arjo at Maine sa wedding nina Maja at Rambo. | Inaasahang dadalo dadalo rin sina Arjo at Maine sa wedding nina Maja at Rambo. | Inaasahang rin sina Arjo at Maine sa wedding nina Maja at Rambo. to Inaasahang rin sina Arjo at Maine sa wedding nina Maja at Rambo. |
| 6caa17f5c3a71ab902a5 | seen, function, sentence-initial, one-subword | At At kasunod nga nito ang kanilang announcement about their baby number 2! to At kasunod nga nito ang kanilang announcement about their baby number 2! | At at kasunod nga nito ang kanilang announcement about their baby number 2! | At At kasunod nga nito ang kanilang announcement about their baby number 2! to At At kasunod nga nito ang kanilang announcement about their baby number 2! |
| da6da2ac0ad8abc812db | unseen, content, interior, multi-subword | The way kayo magsalita Ganon Ganon po pano ko basahin. to The way kayo magsalita Ganon po pano ko basahin. | The way kayo magsalita Ganon Ganon po pano ko basahin. | The way kayo magsalita Ganon Ganon po pano ko basahin. to The way kayo magsalita Ganon Ganon po pano ko basahin. |
| 70c9bc3550387a0a6a49 | seen, function, interior, one-subword | Si Reiven Umali ng Carmona ang itinanghal na na grand champion sa “Tawag Ng Tanghalan”. to Si Reiven Umali ng Carmona ang itinanghal na grand champion sa “Tawag Ng Tanghalan”. | Si Reiven Umali ng Carmona ang itinanghal na na grand champion sa “Tawag Ng Tanghalan”. | Si Reiven Umali ng Carmona ang itinanghal na na grand champion sa “Tawag Ng Tanghalan”. to Si Reiven Umali ng Carmona ang itinanghal na na grand champion sa “Tawag Ng Tanghalan”. |

The recomputed parent trace matched the preserved historical trace at every pass: **True** (0 differing case-pass outputs).

## Identity controls

| Pass | Control group | Parent exact | Candidate exact | Parent false deletions | Candidate false deletions | Parent collateral edits | Candidate collateral edits |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | All | 18/20 | 17/20 | 2 | 2 | 2 | 3 |
| 1 | Natural repeats | 8/10 | 8/10 | 2 | 2 | 2 | 2 |
| 1 | Plain identities | 10/10 | 9/10 | 0 | 0 | 0 | 1 |
| 2 | All | 18/20 | 17/20 | 2 | 2 | 2 | 3 |
| 2 | Natural repeats | 8/10 | 8/10 | 2 | 2 | 2 | 2 |
| 2 | Plain identities | 10/10 | 9/10 | 0 | 0 | 0 | 1 |
| 3 | All | 18/20 | 17/20 | 2 | 2 | 2 | 3 |
| 3 | Natural repeats | 8/10 | 8/10 | 2 | 2 | 2 | 2 |
| 3 | Plain identities | 10/10 | 9/10 | 0 | 0 | 0 | 1 |
| 4 | All | 18/20 | 17/20 | 2 | 2 | 2 | 3 |
| 4 | Natural repeats | 8/10 | 8/10 | 2 | 2 | 2 | 2 |
| 4 | Plain identities | 10/10 | 9/10 | 0 | 0 | 0 | 1 |
| 5 | All | 18/20 | 17/20 | 2 | 2 | 2 | 3 |
| 5 | Natural repeats | 8/10 | 8/10 | 2 | 2 | 2 | 2 |
| 5 | Plain identities | 10/10 | 9/10 | 0 | 0 | 0 | 1 |

## Interpretation and focused decision

**Did bounded fine-tuning generalize duplicate correction beyond its previous narrow lexical coverage?** Pass 5 changed unseen corrections from 0/64 to 18/64; content corrections from 0/50 to 14/50.

**DUPLICATE IMPROVEMENT PROMISING BUT MIXED**

Pass-5 duplicate gains are clear (unseen +18, content +14), and the predefined aggregate checks pass. Case-level and identity review remains mixed: 3 parent-relative Pass-5 regressions, 6 candidate outputs correct at Pass 1 but incorrect at Pass 5, and identity-control exact preservation 18/20 to 17/20 with collateral-edit operation change 1 (false-deletion operation change 0). The detailed failure pattern was reviewed; run the full Stage-3 DEV regression before adoption.

Predefined aggregate gate checks: **passed**. The final label also reflects the reviewed case-level regression pattern and identity-control edits. Identity-control false-deletion operations changed by 0; collateral edit operations changed by 1.

Next step: **Run the full Stage-3 DEV regression evaluation on Colab GPU next to quantify collateral regressions; do not retrain or promote before that evaluation.**

The optional historical 75-row diagnostic was skipped because that saved sample is synthetic-TEST-derived and final TEST remains sealed. The metadata-repair artifact after the bounded run is recorded as bookkeeping; training was not repeated.

Full 50,400-row Stage 3 DEV regression evaluation was NOT run.

Production `best.pt` was not modified or promoted. No training or optimizer step was executed.

## Output files

Machine-readable artifacts: `C:\Users\admin\AppData\Local\FILLY\evaluations\duplicate-bounded-focused-20261029\results`. This report: `C:\Users\admin\Documents\College\4th Year\random\FILLY_Tool\Filly\backend\reports\duplicate_bounded_focused_evaluation.md`.


## Runtime, verification, and repository state

The user approved the historical Python 3.14 environment after no Python 3.11 installation was found: Python 3.14.2, PyTorch 2.14.0+cpu, Transformers 5.16.1; CUDA was unavailable. Both models used the pinned fast prefix-space tokenizer at revision `acb6b204dfb1afdd7476eae5da234cbcf8899846`, 1,913 labels, additional KEEP confidence 0.2 and minimum error probability 0.5. The native predictor enforces model.eval() and torch.inference_mode() for parent inference; the interrupted parent process did not persist its hook flags.

The combined comparator, diagnostic, scorer, focused-runner, saved-trace finalizer and adapter checks passed: **41 tests in 10.10s**. After the final report-only changes, the focused reporting tests passed again: **6 tests in 0.57s**. Artifact validation confirmed exactly 100 comparison rows, 23 improvements, 3 regressions and 54 remaining failures, with both checkpoint SHAs on every CSV row.

Both checkpoint SHA-256 values were reverified after inference and still match the experiment identities above. Production best.pt and production configuration were untouched. Existing user changes were preserved. No files were staged, no Git commit was created, and nothing was pushed. Generated traces and metrics are outside the repositories in the local evaluation directory.
