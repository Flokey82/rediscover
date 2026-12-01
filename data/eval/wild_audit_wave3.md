# Wild Random Manuscript Audit (N=50, seed=1337)

- **Script Family Accuracy:** `47/50` (`94.0%`)
- **Exact Script Accuracy:** `46/50` (`92.0%`)
- **Zero-Gap Clean Folios:** `29/50` | **Median Time:** `70.9s/folio`

| # | Domain | Route (Conf) | Model Used | Words / `lex3` (`ratio`) | Conf | Time | Gap Flags | Sample Excerpt |
|---|---|---|---|---|---|---|---|---|
| 1 | `arabic` | `arabic_naskh` (0.627) | `Kraken (arabic_muharaf)` | 316 / 198 (`0.707`) | `0.939` | 30.9s | OK | فقسَمان احد حما ضرب من الاصرية على الابجار فمنها فايض الطع / كالكيتون ومنها حادة القوة كلمافتجونا وم |
| 2 | `european_early_modern` | `european_early_modern` (0.731) | `Kraken (european_mccatmus)` | 65 / 15 (`0.288`) | `0.928` | 30.7s | OK | dont plusieurs dicentqueleliuvée, / n'est pas digne en dit ici que |
| 3 | `german_kanzlei` | `german_kanzlei` (0.976) | `Kraken (german_kanzlei_ft)` | 1224 / 766 (`0.674`) | `0.933` | 46.9s | OK | dir nachbenempten welti gerwer Birger ze Mellingen und hans foig von Scherntz Bekenent offenlich mit |
| 4 | `german_kurrent` | `latin_medieval` (0.356) | `Kraken (latin_catmus)` | 137 / 11 (`0.104`) | `0.862` | 93.0s | SUBSCRIPT_DRIFT(exp=german,got=latin), LOW_LEX3(0.10), SLOW(93.0s) | Strasss: / ALIS CHNILOESTRASSO |
| 5 | `greek` | `greek_byzantine` (0.987) | `Kraken (greek_byz_ren_ft)` | 115 / 55 (`0.567`) | `0.879` | 15.6s | OK | σιζ / βη |
| 6 | `hebrew` | `hebrew_genizah` (0.389) | `Kraken (hebrew_genizah_ft)` | 66 / 46 (`0.885`) | `0.605` | 15.0s | OK | עפצ עפי / עפץ עפי |
| 7 | `latin` | `latin_medieval` (0.919) | `Kraken (latin_catmus)` | 371 / 117 (`0.385`) | `0.93` | 25.3s | OK | echxiui / cchxxu |
| 8 | `syriac` | `syriac_codex` (0.723) | `Kraken (syriac_codex_ft)` | 388 / 295 (`0.841`) | `0.934` | 39.9s | OK | ܕܠܗ ܫܘ ܠܥܠܡ ܥܠܡܝܢ ܐܡܝܢ / ܡܐܚܝܢܢ. ܠܛܝܛܘܣ ܒܪܐ |
| 9 | `western_humanist_16c` | `western_humanist_16c` (0.905) | `Kraken (western_early_modern_ft)` | 327 / 142 (`0.793`) | `0.738` | 63.2s | OK | 243 / Si forte his possit nos rapuisse malis. |
| 10 | `arabic` | `arabic_naskh` (0.986) | `Kraken (arabic_muharaf)` | 313 / 153 (`0.544`) | `0.899` | 50.2s | OK | وج شجرة النبق اذا نطل بطبيخ امتول اووزقه جبر / العظام المنكرة ونفغماذ الحمها سَر بقًا الى |
| 11 | `european_early_modern` | `european_early_modern` (0.593) | `Kraken (european_mccatmus)` | 336 / 80 (`0.343`) | `0.665` | 146.6s | SLOW(146.6s) | 1 / aa R Co |
| 12 | `german_kanzlei` | `german_kanzlei` (0.973) | `Kraken (german_kanzlei_ft)` | 239 / 129 (`0.614`) | `0.744` | 87.0s | OK | Heinrich wienner schultheisse ze Brugge Tuͦn chunt ✳ allen den die disen brief ansehent lesent oder  |
| 13 | `german_kurrent` | `german_kurrent` (0.865) | `Kraken (german_kurrent_ft)` | 41 / 11 (`0.324`) | `0.666` | 143.9s | SLOW(143.9s) | un / 21a. |
| 14 | `greek` | `greek_uncial` (0.917) | `Kraken (greek_minuscule)` | 496 / 202 (`0.544`) | `0.928` | 27.4s | OK | ιοι / λωκεν ὁ βασιλεὺς τὸ |
| 15 | `hebrew` | `arabic_documentary` (0.435) | `Kraken (arabic_documentary_ft)` | 17 / 6 (`0.857`) | `0.37` | 74.0s | WRONG_SCRIPT(exp=hebrew,got=arabic), NEEDS_INVESTIGATION | A)JA110 / :aArE91٢ |
| 16 | `latin` | `latin_medieval` (0.958) | `Kraken (latin_catmus)` | 586 / 161 (`0.381`) | `0.968` | 19.8s | OK | cu rad̾. cucu. ag̾stis us ad succi / sulꝑtõne. ⁊ tẽ liq̃ fiat cera ru. ⁊ de |
| 17 | `syriac` | `syriac_codex` (0.992) | `Kraken (syriac_codex_ft)` | 407 / 306 (`0.889`) | `0.926` | 70.9s | OK | ܡܣܬܒܪ / ܐܝܢܐ ܓܝܪ ܕܥܠ ܠܚܚܬܘܢ |
| 18 | `western_humanist_16c` | `western_humanist_16c` (0.951) | `Kraken (western_early_modern_ft)` | 194 / 151 (`0.84`) | `0.981` | 114.9s | SLOW(114.9s) | At si tantus amor fraterno crimine dextras / Inficere et durę germanum tradere morti |
| 19 | `arabic` | `arabic_naskh` (0.987) | `Kraken (arabic_muharaf)` | 348 / 219 (`0.74`) | `0.87` | 23.4s | OK | والكال السبات اغير البقر قيل التواز يقل اما الماء الن اذا / كيل السمار ولول الزجاج والاد واغبرو اخر  |
| 20 | `european_early_modern` | `european_early_modern` (0.529) | `Kraken (european_mccatmus)` | 161 / 31 (`0.258`) | `0.848` | 136.0s | SLOW(136.0s) | me de Cro illi / et ariec mdabbe |
| 21 | `german_kanzlei` | `german_kanzlei` (0.95) | `Kraken (german_kanzlei_ft)` | 794 / 501 (`0.677`) | `0.678` | 118.6s | SLOW(118.6s) | ch albrecht von Rnach Beken offenlich mitt disem brieff als den wilent d edel und streng her hemnan  |
| 22 | `german_kurrent` | `german_kurrent` (0.786) | `Kraken (german_kurrent_ft)` | 102 / 26 (`0.448`) | `0.818` | 160.2s | SLOW(160.2s) | 1467 Lirne post Corparis Christi. / Alg |
| 23 | `greek` | `greek_byzantine` (0.378) | `Kraken (greek_byz_ren_ft)` | 140 / 56 (`0.514`) | `0.631` | 132.2s | SLOW(132.2s) | ἡ τι ἀδτητα μετω ἀλαημάκιλαι φὐτῶν παρθενεύου- / πεν ἢθοσττον ὁ ποσουθων ἐκων καὶ σέμνοοει- |
| 24 | `hebrew` | `arabic_documentary` (0.958) | `Kraken (arabic_documentary_ft)` | 26 / 11 (`0.846`) | `0.44` | 208.0s | WRONG_SCRIPT(exp=hebrew,got=arabic), NEEDS_INVESTIGATION, SLOW(208.0s) | eiia a / الا لولا او يا اما |
| 25 | `latin` | `latin_medieval` (0.956) | `Kraken (latin_catmus)` | 295 / 170 (`0.656`) | `0.974` | 20.0s | OK | laridaco caetere et tribas in mostario commiscis et cum aceto qđ sa / tis ẽ fricabis et adicies in  |
| 26 | `syriac` | `syriac_codex` (0.992) | `Kraken (syriac_codex_ft)` | 169 / 128 (`0.948`) | `0.977` | 57.1s | OK | ܕܐܠܗܐ ܢܩܘܐ ܥܠܘܗܝ܀ / ܝܕܥ ܕܝܢ ܝܫܘܥ ܕܫܡܥܘ ܦܪ̈ܝܫܐ |
| 27 | `western_humanist_16c` | `western_humanist_16c` (0.839) | `Kraken (western_early_modern_ft)` | 376 / 141 (`0.766`) | `0.731` | 84.1s | OK | Armme Ionę / Sud luciS |
| 28 | `arabic` | `arabic_naskh` (0.721) | `Kraken (arabic_muharaf) [bifolium_split]` | 331 / 203 (`0.705`) | `0.912` | 145.6s | SLOW(145.6s) | ويغط ماره متي نحن مريشف ويحقق عسيادة الافتين / اجوده المعصور في عن بوان ننفع من الحياة الفيقة ويفتح |
| 29 | `european_early_modern` | `european_early_modern` (0.434) | `Kraken (european_mccatmus)` | 352 / 85 (`0.307`) | `0.756` | 157.2s | SLOW(157.2s) | 2 / 37 |
| 30 | `german_kanzlei` | `german_kanzlei` (0.871) | `Kraken (german_kanzlei_ft) [bifolium_split]` | 382 / 186 (`0.559`) | `0.754` | 115.0s | SLOW(115.0s) | Allen die disen brief sohent oder hoͤrrent losens kunden wir Gerdrut zullin und / Ruͦdolf ir elich s |
| 31 | `german_kurrent` | `german_kurrent` (0.951) | `Kraken (german_kurrent_ft)` | 74 / 24 (`0.414`) | `0.849` | 180.9s | SLOW(180.9s) | Sgatte / undgcatfit |
| 32 | `greek` | `greek_uncial` (0.924) | `Kraken (greek_minuscule)` | 548 / 272 (`0.675`) | `0.926` | 35.3s | OK | ἑθεὶ ωωρυ: / σαγ. ιχ |
| 33 | `hebrew` | `hebrew_genizah` (0.281) | `Kraken (hebrew_genizah_ft)` | 80 / 46 (`0.793`) | `0.573` | 24.9s | OK | אל / מא |
| 34 | `latin` | `latin_medieval` (0.972) | `Kraken (latin_catmus)` | 409 / 124 (`0.382`) | `0.925` | 31.5s | OK | tiens dimissis uestib sub fumiget᷑ ita tñ ut aqua marma ĩq̃ añ bullierĩt / umigiũ tipice febrie |
| 35 | `syriac` | `syriac_codex` (0.996) | `Kraken (syriac_codex_ft)` | 160 / 115 (`0.891`) | `0.935` | 23.5s | OK | ܟܠ ܡܕܡ ܕܥܒܕܬ. ܘܟܕ ܐܬܘ ܠܘܬܗ ܗܢܘܢ ܫܡܪ̈ܝܐ. ܒܥܘ ܡܢܗ ܕܝܗܘܐ / ܠܘܬܗܘܢ. ܘܗܘܐ ܠܘܬܗܘܢ ܬܪܝܢ ܝܘܡ̈ܝܢ. ܘܣ̈ܓ̈ܝܐܐ ܗܝ |
| 36 | `western_humanist_16c` | `western_humanist_16c` (0.872) | `Kraken (western_early_modern_ft)` | 306 / 147 (`0.799`) | `0.723` | 74.8s | OK | Dum niuns imiti tristis moerore iacebam / Ae Dominus memorem fecerat esse sui. |
| 37 | `arabic` | `arabic_documentary` (0.445) | `Kraken (arabic_documentary_ft)` | 291 / 156 (`0.693`) | `0.923` | 29.8s | OK | وفساردمن لا سيما لمن يكثر من الطعام سن لا البول الاخم / دل علي اختلاط وان كان مع حمع لينة وكان اكترم |
| 38 | `european_early_modern` | `european_early_modern` (0.665) | `Kraken (european_mccatmus)` | 170 / 53 (`0.421`) | `0.905` | 115.1s | SLOW(115.1s) | 13 j..X / Monsrur Mon fonsin |
| 39 | `german_kanzlei` | `german_kanzlei` (0.725) | `Kraken (german_kanzlei_ft)` | 23 / 6 (`0.273`) | `0.578` | 151.3s | NEEDS_INVESTIGATION, SLOW(151.3s) | 32 / Ein begabung von sinem pfret |
| 40 | `german_kurrent` | `german_kurrent` (0.977) | `Kraken (german_kurrent_ft)` | 119 / 30 (`0.319`) | `0.743` | 129.9s | SLOW(129.9s) | 197. Dienstag vor Ot.ratentin / Official rtuunde. |
| 41 | `greek` | `greek_uncial` (0.925) | `Kraken (greek_minuscule) [bifolium_split]` | 474 / 194 (`0.539`) | `0.901` | 37.3s | OK | σηρ / σηρ |
| 42 | `hebrew` | `arabic_documentary` (0.969) | `Kraken (arabic_documentary_ft)` | 66 / 33 (`0.917`) | `0.463` | 101.6s | WRONG_SCRIPT(exp=hebrew,got=arabic), SLOW(101.6s) | ايد الا فلا اما ان لم الا / اذا ما f |
| 43 | `latin` | `latin_medieval` (0.969) | `Kraken (latin_catmus)` | 391 / 153 (`0.492`) | `0.907` | 21.3s | OK | .xx. / xxi |
| 44 | `syriac` | `syriac_codex` (0.997) | `Kraken (syriac_codex_ft)` | 162 / 122 (`0.924`) | `0.725` | 60.2s | OK | ܘܗܘ ܡܢܗ̇ ܐܫܬܝ ܘܒܢ̈ܘܗܝ ܘܥܢܗ. ܥܢܐ ܝܫܘܥ ܘܐܡ̣ܪ ܠܗ̇. ܟܠ / ܕܢܫܬܐ ܡܢ ܗܠܝܢ ܡ̈ܝܐ ܬܘܒ ܢܨܗܐ. ܟܠ ܕܝܢ ܕܢܫܬܐ ܡܢ ܡ̈ |
| 45 | `western_humanist_16c` | `western_humanist_16c` (0.951) | `Kraken (western_early_modern_ft)` | 180 / 116 (`0.678`) | `0.909` | 102.3s | SLOW(102.3s) | Fratribus atque meis presenti munine semper / Adsis, nec merita comissae crimina cędis |
| 46 | `arabic` | `arabic_naskh` (0.592) | `Kraken (arabic_muharaf)` | 306 / 174 (`0.68`) | `0.787` | 48.9s | OK | كانت القوة والسن من الشباب والزمان / فيجب ان يقصد المديمن فيا بني حدوث عدا |
| 47 | `german_kanzlei` | `german_kanzlei` (0.913) | `Kraken (german_kanzlei_ft)` | 19 / 9 (`0.321`) | `0.517` | 119.1s | NEEDS_INVESTIGATION, SLOW(119.1s) | Knze / 385 |
| 48 | `german_kurrent` | `german_kurrent` (0.974) | `Kraken (german_kurrent_ft)` | 57 / 26 (`0.491`) | `0.706` | 119.1s | SLOW(119.1s) | 138 Ante dien etri apostoli. / Anna relicta quondam Alberti alias nammatibr den |
| 49 | `greek` | `greek_byzantine` (0.891) | `Kraken (greek_byz_ren_ft)` | 195 / 102 (`0.694`) | `0.978` | 48.2s | OK | καὶ καταργήσει φὴ τῆ παρουσία αὐτοῦ ὁ κς. τὸν ἀντίχριστον. οὗ ἀντιχρίστι / ἔσται ἡ παρουσία κατενέργ |
| 50 | `hebrew` | `hebrew_genizah` (0.81) | `Kraken (hebrew_genizah_ft)` | 66 / 31 (`0.674`) | `0.658` | 34.4s | OK | קטר בקרעה ואבבי ה / אל |
