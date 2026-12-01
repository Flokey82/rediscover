# Wild Random Manuscript Audit (N=30, seed=42)

- **Script Family Accuracy:** `29/30` (`96.7%`)
- **Exact Script Accuracy:** `28/30` (`93.3%`)
- **Zero-Gap Clean Folios:** `17/30` | **Median Time:** `89.8s/folio`

| # | Domain | Route (Conf) | Model Used | Words / `lex3` (`ratio`) | Conf | Time | Gap Flags | Sample Excerpt |
|---|---|---|---|---|---|---|---|---|
| 1 | `arabic` | `arabic_naskh` (0.925) | `Kraken (arabic_muharaf) [bifolium_split]` | 516 / 318 (`0.738`) | `0.702` | 205.6s | SLOW(205.6s) | وكن مع الكافور ودم كول قال محل المادة ما ولي وايل افرج لورق بيشه جرديم معامي بكد بادمار / ويمين لان  |
| 2 | `european_early_modern` | `european_early_modern` (0.463) | `Kraken (european_mccatmus)` | 347 / 73 (`0.299`) | `0.805` | 89.0s | OK | 14 / Ma |
| 3 | `german_kanzlei` | `german_kanzlei` (0.961) | `Kraken (german_kanzlei_ft)` | 437 / 228 (`0.583`) | `0.698` | 61.4s | OK | Albrecht und lenpolt gebnider von gottes gnaden Hetzogen ze Oͧstereich ze Steyr ze Kernden und ze kr |
| 4 | `german_kurrent` | `german_kurrent` (0.979) | `Kraken (german_kurrent_ft)` | 132 / 42 (`0.462`) | `0.763` | 177.2s | SLOW(177.2s) | f z. Dienstag vor St. Urban / Driciat Urkunde |
| 5 | `greek` | `greek_byzantine` (0.967) | `Kraken (greek_byz_ren_ft)` | 139 / 72 (`0.667`) | `0.904` | 34.2s | OK | σδ / 26 |
| 6 | `hebrew` | `hebrew_genizah` (0.579) | `Kraken (hebrew_genizah_ft)` | 39 / 23 (`0.719`) | `0.749` | 25.8s | OK | אל / מנהא |
| 7 | `latin` | `latin_medieval` (0.964) | `Kraken (latin_catmus)` | 453 / 103 (`0.298`) | `0.931` | 19.4s | OK | inhysto tꝑtita / usagoge.d̾regĩe |
| 8 | `syriac` | `syriac_codex` (0.997) | `Kraken (syriac_codex_ft)` | 192 / 141 (`0.904`) | `0.639` | 73.9s | OK | 93 / ܠܗ ܐܢܬܬܐ ܗ̇ܝ. ܝ̇ܕܥܐ ܐܢܐ ܕܡܫܝܚܐ ܐܬܐ. ܘܡܐ ܕܐܬ̣ܐ ܗ̣ܘ ܡܠܦܕ ܠܢ ܟܠ |
| 9 | `western_humanist_16c` | `western_humanist_16c` (0.901) | `Kraken (western_early_modern_ft)` | 216 / 158 (`0.79`) | `0.748` | 74.8s | OK | Dic etiam mulier princeps sua vulnera cernens / Non studat ulterius solitis, non gaudia curat |
| 10 | `arabic` | `arabic_documentary` (0.554) | `Kraken (arabic_documentary_ft)` | 283 / 214 (`0.895`) | `0.936` | 42.0s | OK | السبب فقط ويسمي التقدم بالحفظ س ماكم هي الاشيا / التي تدل علي صواب الحكم في الاستقرانج من كليات القا |
| 11 | `european_early_modern` | `european_early_modern` (0.753) | `Kraken (european_mccatmus)` | 62 / 16 (`0.258`) | `0.567` | 159.8s | SLOW(159.8s) | dans serarmée en len ne peulet eur / l'aut repchose encloutebeaucon |
| 12 | `german_kanzlei` | `german_kanzlei` (0.705) | `Kraken (german_kanzlei_ft)` | 297 / 147 (`0.553`) | `0.625` | 160.0s | SLOW(160.0s) | chultlis und / dat inͦ Bereit Cunkunndt offenlich hiemit |
| 13 | `german_kurrent` | `german_kurrent` (0.983) | `Kraken (german_kurrent_ft)` | 18 / 4 (`0.25`) | `0.774` | 89.8s | NEEDS_INVESTIGATION | Warfisserplat / somnn quondam dictanr ze Wine |
| 14 | `greek` | `greek_byzantine` (0.974) | `Kraken (greek_byz_ren_ft)` | 234 / 118 (`0.686`) | `0.935` | 62.4s | OK | κς εἶτα ΐνα μη τῶ τόν αυτον ὁμολου ὁ τίου κατὰ κνλαλει. <α> ὁτι / κα |
| 15 | `hebrew` | `hebrew_genizah` (0.753) | `Kraken (hebrew_genizah_ft)` | 62 / 25 (`0.758`) | `0.274` | 45.6s | OK | אל / וא |
| 16 | `latin` | `latin_medieval` (0.964) | `Kraken (latin_catmus)` | 303 / 169 (`0.668`) | `0.974` | 26.3s | OK | & inuenias solutũ lapidem ItE / Saxifrage radi |
| 17 | `syriac` | `syriac_codex` (0.985) | `Kraken (syriac_codex_ft)` | 183 / 139 (`0.914`) | `0.704` | 110.1s | SLOW(110.1s) | ܐܫܬܐ. ܘܝܕܥ ܐܒܘܗܝ ܕܒܗ̇ܝ ܫܥܬܐ ܐܡ̣ܪ ܕܒܗ̇ ܠܗ ܝܫܘܥ / ܕܒܪܟ ܚܝܐ. ܘܗܝܡܢ ܗ̣ܘ ܘܒܝܬܗ ܟܠܗ. ܗܕܐ ܬܘܒ ܐܬܐ ܕܬܪܬܝܢ |
| 18 | `western_humanist_16c` | `western_humanist_16c` (0.808) | `Kraken (western_early_modern_ft)` | 193 / 134 (`0.827`) | `0.725` | 79.7s | OK | BETHSABA / Hoc ego te lachrymas oro, quae munera vitae |
| 19 | `arabic` | `arabic_maghrebi` (0.83) | `Kraken (arabic_documentary_ft)` | 366 / 262 (`0.809`) | `0.865` | 93.5s | SLOW(93.5s) | ٣ / الاورام الحادة |
| 20 | `european_early_modern` | `german_kurrent` (0.511) | `Kraken (german_kurrent_ft)` | 84 / 3 (`0.111`) | `0.634` | 119.0s | SUBSCRIPT_DRIFT(exp=european,got=german), LOW_LEX3(0.11), NEEDS_INVESTIGATION, SLOW(119.0s) | 1 / 1 |
| 21 | `german_kanzlei` | `german_kanzlei` (0.928) | `Kraken (german_kanzlei_ft)` | 193 / 111 (`0.617`) | `0.779` | 89.8s | OK | leupolt von Gots gnaden Hertzog ze Oster ze Steyr ze Kernden und ze Kram Graf ze Tyrol / zarggras ze |
| 22 | `german_kurrent` | `german_kurrent` (0.974) | `Kraken (german_kurrent_ft)` | 124 / 39 (`0.429`) | `0.807` | 221.0s | SLOW(221.0s) | 1363. anntag nach Hinnelfahrt. / Pflinal Urkunde |
| 23 | `greek` | `greek_uncial` (0.907) | `Kraken (greek_minuscule)` | 485 / 206 (`0.539`) | `0.729` | 216.7s | SLOW(216.7s) | καὶ τῶ βωνιαμεὶν εἶ / πεν ηιαειννένος ὑ |
| 24 | `hebrew` | `arabic_documentary` (0.6) | `Kraken (arabic_documentary_ft)` | 75 / 40 (`0.87`) | `0.52` | 148.9s | WRONG_SCRIPT(exp=hebrew,got=arabic), SLOW(148.9s) | لا لا لا وج الا / ٨ |
| 25 | `latin` | `latin_medieval` (0.971) | `Kraken (latin_catmus)` | 422 / 161 (`0.521`) | `0.965` | 28.5s | OK | ui ⁊ i. nuc̃ nouelle cortiẽ suc̃ gũmi. ed̃e. ãb zuiii ꝯf. c̃ aceto ⁊ uesꝑe / Ied̃ adlñtig̃. n so |
| 26 | `syriac` | `syriac_codex` (0.991) | `Kraken (syriac_codex_ft)` | 141 / 92 (`0.78`) | `0.963` | 106.7s | SLOW(106.7s) | ܫܠܡ ܠܡܟܬܒ ܟܬܒܐ ܕܐܟܢܓܥܝܘܢ ܩܕܝܫܐ. ܕܡܬܝ ܘܡܪܩܡܘ / ܩܠܘܩܐ ܘܝܘܚܢܢ. ܥܠ ܝܕ ܡܘܫܐ ܡܚܝܠܐ ܘܚܛܝܐ ܒܪ ܏ܒ |
| 27 | `western_humanist_16c` | `western_humanist_16c` (0.973) | `Kraken (western_early_modern_ft)` | 222 / 167 (`0.852`) | `0.955` | 90.0s | OK | Hei quoties miserę totas ex ordine noctes / Ducimus insomnes mollis dulcedine formę |
| 28 | `arabic` | `arabic_naskh` (0.99) | `Kraken (arabic_muharaf) [bifolium_split]` | 368 / 221 (`0.752`) | `0.66` | 336.6s | SLOW(336.6s) | الحمل / دوي |
| 29 | `european_early_modern` | `european_early_modern` (0.558) | `Kraken (european_mccatmus)` | 93 / 20 (`0.286`) | `0.876` | 46.7s | OK | E 55 / As nevee lAbe Bosud. |
| 30 | `german_kanzlei` | `german_kanzlei` (0.7) | `Kraken (german_kanzlei_ft)` | 272 / 148 (`0.607`) | `0.776` | 74.6s | OK | wir heinrich von Randegg probst und daz cappitel gemeinlich der ztift ze werde in / costnz Bystuͦm T |
