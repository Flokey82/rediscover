# HTR Training Corpus Full-Alphabet, Case, Digit, Symbol, Distribution & Sub-Style Coverage Audit (`2026-12-25`)

> **Scope:** Read-only audit across all local ground-truth corpora in `data/corpora_htr/` (PageXML, ALTO XML, Parquet, JSONL, `.gt.txt`, COCO JSON) normalized to NFC.
> **Policy (`docs/FINETUNING_RECIPE.md` §1.7):** Lowercase and uppercase letters are counted **strictly separately**, alongside positional finals, diacritics, **numbers/digits**, **archival symbols**, **natural-language letter distribution fit (`1 - JSD`)**, **within-script sub-style balance entropy**, and **illuminated/decorated initial** annotations.

---

## 1. Master Scorecard Across All 17 Script Styles

| Script Style | Corpora | Lines | Missing (Letters/Digits) | Rare `<20` (L/D) | Missing Symbols | Lang Dist Fit (`1-JSD`) | Sub-Style Entropy | Missing Sub-Styles | Illum Initials | Non-NFC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`german_kurrent`** | 6 | 161,434 | **0** | 2 | 1 | **0.996** | 0.50 | 1 | 0 | 0.1% |
| **`german_kanzlei`** | 5 | 26,555 | **2** | 2 | 6 | **0.988** | 0.57 | 2 | 0 | 0.0% |
| **`latin_medieval`** | 10 | 12,109 | **0** | 9 | 1 | **0.987** | 0.77 | 0 | 0 | 17.3% |
| **`western_humanist_16c`** | 3 | 23,884 | **6** | 4 | 5 | **0.999** | — | — | 0 | 0.1% |
| **`european_early_modern`** | 5 | 29,289 | **0** | 3 | 2 | **0.994** | 0.76 | 0 | 0 | 20.0% |
| **`modern_cursive_19_20c`** | 2 | 27,594 | **1** | 0 | 8 | **0.988** | — | — | 0 | 20.8% |
| **`greek_byzantine`** | 10 | 34,611 | **1** | 1 | 1 | **0.981** | 0.66 | 0 | 0 | 39.4% |
| **`greek_papyrus`** | 3 | 2,704 | **2** | 1 | 1 | **0.953** | — | — | 0 | 0.1% |
| **`hebrew_manuscript`** | 2 | 41,051 | **0** | 0 | 0 | **0.998** | 0.56 | 1 | 0 | 3.7% |
| **`arabic_manuscript`** | 3 | 19,921 | **8** | 2 | 1 | **0.988** | 0.39 | 0 | 0 | 2.5% |
| **`ottoman_riqah`** | 2 | 11,690 | **0** | 13 | 1 | **0.951** | 0.00 | 1 | 0 | 10.3% |
| **`persian_nastaliq`** | 2 | 14,267 | **1** | 8 | 0 | **0.971** | — | — | 0 | 2.2% |
| **`syriac_codex`** | 3 | 21,133 | **0** | 0 | 1 | — | 0.45 | 0 | 0 | 0.3% |
| **`coptic_codex`** | 1 | 1,445 | **26** | 2 | 2 | — | 0.00 | 1 | 0 | 0.0% |
| **`armenian_bolorgir`** | 2 | 4,875 | **9** | 17 | 0 | — | — | — | 0 | 0.0% |
| **`ethiopic_geez`** | 1 | 57,374 | **0** | 1 | 0 | — | — | — | 0 | 0.0% |
| **`sanskrit_devanagari`** | 2 | 7,975 | **0** | 0 | 0 | — | — | — | 0 | 3.8% |
| **`tibetan_uchen`** | 2 | 35,519 | **0** | 3 | 0 | — | — | — | 0 | 1.2% |

---

## 2. Per-Style Detailed Breakdown (Lowercase, Uppercase, Digits, Symbols, Distribution & Sub-Styles)

### `german_kurrent` (161,434 lines, 6,256 docs, 6 corpora)
- **Corpora:** `s13_german_dresden_kurrent` (383L / 20d), `german_dresden_hofdiarium_1665` (218L / 10d), `german_dresden_hofdiarium_1653` (314L / 12d), `s13_german_kurrent_19c_swiss` (3,202L / 3202d), `german_semper_manuscripts_19c` (85,572L / 2023d), `german_semper_proofs_19c` (71,745L / 989d)
- **Sub-Style Balance:** entropy=`0.50`, max_share=`53.0%` (`slanted_personal_correspondence`:85,572L, `mixed_antiqua_letterhead`:71,745L, `formal_straight_ledger`:3,202L, `early_17c_18c_kurrent`:915L) | **Missing sub-styles:** `late_suetterlin_20c`
- **Language Distribution Fit (`german` prior):** `1-JSD = 0.996` | **Under-represented (`<0.35×`):** `ß`(0.01% vs 0.30%)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower` (26/26):** Full coverage & good cross-doc variety!
- **`core_upper`:** **Low (`20–99`):** `Y`(48×/33d)
- **`special`:** **Crit Rare (`<20`):** `Ä`(18×/16d), `Ö`(5×/5d) | **Low (`20–99`):** `Ü`(20×/20d)
- **`digits` (10/10):** Full coverage & good cross-doc variety!
- **`symbols`:** **MISSING (`0`):** `¶` | **Crit Rare (`<20`):** `%`(10×/10d), `¼`(5×/5d), `¾`(5×/4d) | **Low (`20–99`):** `†`(75×/57d), `½`(33×/24d)
- **Top Combining Marks (post-NFC):** `U+0313` (combining comma above: 7×)

### `german_kanzlei` (26,555 lines, 1,708 docs, 5 corpora)
- **Corpora:** `german_stabs_ratsbuch_16c` (8,371L / 195d), `s13_german_bbaw_kanzlei` (2,177L / 50d), `s13_german_bbaw_waterdamaged` (2,258L / 53d), `s13_german_icfhr2016_kanzlei` (10,544L / 450d), `em_bullinger_lat_deu_16c` (3,205L / 960d)
- **Sub-Style Balance:** entropy=`0.57`, max_share=`71.2%` (`civic_council_protocol`:18,915L, `swiss_humanist_16c`:3,205L, `water_damaged_archival`:2,258L, `formal_charter_kanzlei`:2,177L) | **Missing sub-styles:** `flowing_cursive_codex`, `mixed_latin_german`
- **Language Distribution Fit (`german` prior):** `1-JSD = 0.988` | **Under-represented (`<0.35×`):** `ä`(0.09% vs 0.59%), `ß`(0.10% vs 0.30%)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower`:** **Low (`20–99`):** `q`(41×/35d)
- **`core_upper`:** **MISSING (`0`):** `X` | **Crit Rare (`<20`):** `Y`(8×/8d) | **Low (`20–99`):** `Q`(24×/21d)
- **`special`:** **MISSING (`0`):** `Ä` | **Crit Rare (`<20`):** `Ö`(10×/10d) | **Low (`20–99`):** `Ü`(27×/26d)
- **`digits` (10/10):** Full coverage & good cross-doc variety!
- **`symbols`:** **MISSING (`0`):** `§ ¶ † % ¼ ½` | **Crit Rare (`<20`):** `!`(18×/16d), `?`(12×/10d), `–`(1×/1d), `„`(4×/4d), `“`(8×/8d), `+`(2×/1d), `¾`(1×/1d) | **Low (`20–99`):** `"`(37×/22d) | **Narrow Variety:** `;`(245×, 1c/194d)
- **Top Combining Marks (post-NFC):** `U+0305` (combining overline: 3,478×), `U+0366` (combining latin small letter o: 614×), `U+0364` (combining latin small letter e: 198×), `U+0308` (combining diaeresis: 61×)

### `latin_medieval` (12,109 lines, 1,192 docs, 10 corpora)
- **Corpora:** `latin_catmus_caroline` (200L / 200d), `latin_catmus_cursiva` (200L / 200d), `latin_catmus_humanistica` (200L / 200d), `latin_catmus_hybrida` (200L / 200d), `latin_catmus_textualis` (200L / 200d), `latin_onb_2160_9c_carol` (1,939L / 31d), `latin_onb_3891_13c` (1,009L / 14d), `latin_paris_bible_gothic` (1,700L / 19d), `latin_transcriboquest_2025` (549L / 6d), `italian_htromance_med` (5,912L / 122d)
- **Sub-Style Balance:** entropy=`0.77`, max_share=`50.5%` (`gothic_cursiva`:6,112L, `gothic_textualis`:2,909L, `caroline_precaroline`:2,139L, `hybrida_bastarda`:749L, `humanistica`:200L) | **Missing sub-styles:** None
- **Language Distribution Fit (`latin` prior):** `1-JSD = 0.987` | **Under-represented (`<0.35×`):** `v`(0.33% vs 1.00%)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **NFC/NFD Drift Alert:** `2,093` lines (`17.3%`) non-NFC — normalize before codec pruning!
- **`core_lower`:** **Crit Rare (`<20`):** `w`(3×/3d) | **Low (`20–99`):** `k`(27×/19d)
- **`core_upper`:** **Crit Rare (`<20`):** `W`(1×/1d), `Y`(6×/6d), `Z`(13×/5d) | **Low (`20–99`):** `G`(67×/50d), `H`(72×/41d), `J`(46×/14d) | **Narrow Variety:** `J`(46×, 1c/14d)
- **`special`:** **Crit Rare (`<20`):** `æ`(5×/3d), `œ`(13×/5d)
- **`digits`:** **Crit Rare (`<20`):** `0`(13×/10d), `6`(17×/17d), `8`(18×/18d) | **Low (`20–99`):** `1`(51×/35d), `2`(77×/53d), `3`(39×/31d), `4`(42×/35d), `5`(25×/20d), `7`(22×/17d), `9`(37×/30d)
- **`symbols`:** **MISSING (`0`):** `†` | **Crit Rare (`<20`):** `!`(4×/2d), `?`(6×/6d), `(`(2×/2d), `)`(2×/2d) | **Low (`20–99`):** `¶`(54×/30d), `ꝵ`(21×/6d)
- **Top Combining Marks (post-NFC):** `U+0304` (combining macron: 767×), `U+033E` (combining vertical tilde: 460×), `U+0303` (combining tilde: 425×), `U+0365` (combining latin small letter i: 293×)

### `western_humanist_16c` (23,884 lines, 3,447 docs, 3 corpora)
- **Corpora:** `em_gwalther_16c_humanist` (4,037L / 142d), `latin_onb_3445_piccolomini_15c` (6,573L / 211d), `em_bullinger_lat_deu_16c` (13,274L / 3094d)
- **Language Distribution Fit (`latin` prior):** `1-JSD = 0.999` | **Under-represented (`<0.35×`):** None
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower`:** **Low (`20–99`):** `j`(31×/22d) | **Narrow Variety:** `j`(31×, 1c/22d)
- **`core_upper`:** **Crit Rare (`<20`):** `Y`(3×/3d) | **Low (`20–99`):** `J`(26×/24d), `K`(20×/20d), `Z`(70×/66d)
- **`special`:** **MISSING (`0`):** `Ä Ö Ü ſ æ œ` | **Crit Rare (`<20`):** `ä`(9×/9d), `ö`(17×/17d), `ß`(15×/13d) | **Low (`20–99`):** `ü`(27×/26d)
- **`digits`:** **Low (`20–99`):** `3`(93×/88d), `6`(75×/71d), `7`(81×/79d), `8`(67×/62d), `9`(48×/47d)
- **`symbols`:** **MISSING (`0`):** `† ⁊ ꝑ ꝓ ꝵ` | **Crit Rare (`<20`):** `¶`(1×/1d) | **Low (`20–99`):** `-`(23×/19d)
- **Top Combining Marks (post-NFC):** `U+0366` (combining latin small letter o: 14×), `U+0364` (combining latin small letter e: 7×)

### `european_early_modern` (29,289 lines, 467 docs, 5 corpora)
- **Corpora:** `em_english_sloane_17c` (7,070L / 195d), `em_italian_episearch_18c` (296L / 17d), `em_catmus_modern_multilang` (15,775L / 24d), `s13_french_cremma17` (2,129L / 107d), `s13_french_cremma18` (4,019L / 124d)
- **Sub-Style Balance:** entropy=`0.76`, max_share=`53.9%` (`modern_cursive_19c`:15,775L, `english_secretary_17c`:7,070L, `french_cursive_17c_18c`:6,148L, `italian_chancery_18c`:296L) | **Missing sub-styles:** None
- **Language Distribution Fit (`english_french` prior):** `1-JSD = 0.994` | **Under-represented (`<0.35×`):** `w`(0.42% vs 1.22%)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **NFC/NFD Drift Alert:** `5,846` lines (`20.0%`) non-NFC — normalize before codec pruning!
- **`core_lower` (26/26):** Full coverage & good cross-doc variety!
- **`core_upper`:** **Low (`20–99`):** `Z`(92×/25d)
- **`special`:** **Crit Rare (`<20`):** `À`(9×/4d), `Ç`(8×/3d), `ſ`(2×/1d) | **Low (`20–99`):** `â`(83×/25d), `ë`(32×/23d), `î`(41×/11d), `ï`(76×/30d), `ù`(76×/28d), `ü`(59×/43d), `È`(27×/4d), `ñ`(42×/13d) | **Narrow Variety:** `È`(27×, 1c/4d)
- **`digits` (10/10):** Full coverage & good cross-doc variety!
- **`symbols`:** **MISSING (`0`):** `§ ¶` | **Crit Rare (`<20`):** `!`(17×/7d) | **Narrow Variety:** `"`(541×, 1c/13d)
- **Top Combining Marks (post-NFC):** `U+0303` (combining tilde: 214×), `U+0304` (combining macron: 3×), `U+0363` (combining latin small letter a: 1×), `U+0336` (combining long stroke overlay: 1×)

### `modern_cursive_19_20c` (27,594 lines, 11,843 docs, 2 corpora)
- **Corpora:** `german_scads_handwriting_ccby` (11,819L / 11819d), `em_catmus_modern_multilang` (15,775L / 24d)
- **Language Distribution Fit (`german` prior):** `1-JSD = 0.988` | **Under-represented (`<0.35×`):** `ß`(0.09% vs 0.30%)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **NFC/NFD Drift Alert:** `5,727` lines (`20.8%`) non-NFC — normalize before codec pruning!
- **`core_lower` (26/26):** Full coverage & good cross-doc variety!
- **`core_upper` (26/26):** Full coverage & good cross-doc variety!
- **`special`:** **MISSING (`0`):** `ñ` | **Low (`20–99`):** `Ä`(44×/44d), `Ö`(80×/80d), `Ü`(81×/81d) | **Narrow Variety:** `ä`(2675×, 1c/2374d), `Ä`(44×, 1c/44d), `Ö`(80×, 1c/80d), `ß`(721×, 1c/680d), `è`(1824×, 1c/12d), `à`(2440×, 1c/14d), `ç`(187×, 1c/12d)
- **`digits` (10/10):** Full coverage & good cross-doc variety!
- **`symbols`:** **MISSING (`0`):** `„ “ § ¶ † ¼ ½ ¾` | **Crit Rare (`<20`):** `!`(15×/7d), `–`(2×/2d) | **Low (`20–99`):** `?`(84×/8d), `%`(66×/29d), `+`(84×/14d)
- **Top Combining Marks (post-NFC):** `U+0303` (combining tilde: 16×)

### `greek_byzantine` (34,611 lines, 1,030 docs, 10 corpora)
- **Corpora:** `greek_eparchos_16c` (2,272L / 120d), `greek_hpgtr_barocci` (1,698L / 70d), `greek_palatine_anthology_10c` (3,374L / 70d), `greek_stavronikita_14c` (1,038L / 54d), `greek_stavronikita_15c` (1,006L / 44d), `greek_stavronikita_79_16c` (803L / 40d), `greek_vat2228_phil130` (10,905L / 265d), `greek_dresden_a151` (1,845L / 90d), `greek_patrologia_graeca_ccby` (11,058L / 266d), `s13_greek_bnf1360` (612L / 11d)
- **Sub-Style Balance:** entropy=`0.66`, max_share=`75.2%` (`renaissance_cursive_15c_16c`:26,044L, `early_byzantine_10c_12c`:5,072L, `late_byzantine_13c_14c`:3,495L) | **Missing sub-styles:** None
- **Language Distribution Fit (`greek` prior):** `1-JSD = 0.981` | **Under-represented (`<0.35×`):** None
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **NFC/NFD Drift Alert:** `13,651` lines (`39.4%`) non-NFC — normalize before codec pruning!
- **`core_lower` (25/25):** Full coverage & good cross-doc variety!
- **`core_upper`:** **MISSING (`0`):** `Ω` | **Crit Rare (`<20`):** `Ψ`(4×/4d) | **Low (`20–99`):** `Ζ`(66×/60d), `Η`(44×/43d), `Ι`(75×/45d), `Ν`(92×/68d), `Ξ`(36×/19d), `Ρ`(79×/41d), `Υ`(30×/22d), `Φ`(74×/58d)
- **`special` (29/29):** Full coverage & good cross-doc variety!
- **`symbols`:** **MISSING (`0`):** `†` | **Low (`20–99`):** `(`(55×/49d), `)`(55×/49d)
- **Top Combining Marks (post-NFC):** `U+0308` (combining diaeresis: 1×)

### `greek_papyrus` (2,704 lines, 303 docs, 3 corpora)
- **Corpora:** `greek_zenon_papyri_ccby` (321L / 27d), `s13_greek_helldate` (2,194L / 87d), `w5_greek_icdar2023_papyri` (189L / 189d)
- **Language Distribution Fit (`greek` prior):** `1-JSD = 0.953` | **Under-represented (`<0.35×`):** `σ`(0.00% vs 5.34%), `ς`(0.00% vs 3.50%)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower`:** **MISSING (`0`):** `ς` | **Crit Rare (`<20`):** `σ`(2×/1d) | **Low (`20–99`):** `ψ`(85×/49d)
- **`core_upper`:** **MISSING (`0`):** `Σ` | **Low (`20–99`):** `Ζ`(86×/51d), `Ψ`(36×/31d) | **Narrow Variety:** `Α`(3783×, 1c/149d), `Β`(179×, 1c/83d), `Γ`(497×, 1c/121d), `Δ`(1100×, 1c/137d), `Ε`(4081×, 1c/150d), `Ζ`(86×, 1c/51d), `Η`(1462×, 1c/146d), `Θ`(610×, 1c/121d) … (+15)
- **`symbols`:** **MISSING (`0`):** `,` | **Crit Rare (`<20`):** `·`(1×/1d), `.`(2×/2d), `/`(5×/4d)
- **Top Combining Marks (post-NFC):** `U+0305` (combining overline: 2×), `U+0323` (combining dot below: 1×)

### `hebrew_manuscript` (41,051 lines, 28,003 docs, 2 corpora)
- **Corpora:** `hebrew_biblia_med` (12,459L / 202d), `hebrew_heocr_historical_cc0` (28,592L / 27801d)
- **Sub-Style Balance:** entropy=`0.56`, max_share=`69.6%` (`semi_cursive_sephardic_ashkenazi`:28,592L, `square_codex_vocalized`:12,459L) | **Missing sub-styles:** `documentary_genizah_cursive`
- **Language Distribution Fit (`hebrew` prior):** `1-JSD = 0.998` | **Under-represented (`<0.35×`):** None
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **NFC/NFD Drift Alert:** `1,509` lines (`3.7%`) non-NFC — normalize before codec pruning!
- **`core_lower` (22/22):** Full coverage & good cross-doc variety!
- **`finals` (5/5):** Full coverage & good cross-doc variety!
- **`symbols`:** **Narrow Variety:** `"`(495×, 1c/305d), `.`(5908×, 1c/4872d), `,`(6217×, 1c/4180d), `-`(1365×, 1c/1138d)
- **Top Combining Marks (post-NFC):** `U+05BC` (hebrew point dagesh or mapiq: 9,241×), `U+05B8` (hebrew point qamats: 8,188×), `U+05B0` (hebrew point sheva: 7,315×), `U+05B7` (hebrew point patah: 6,617×)

### `arabic_manuscript` (19,921 lines, 1,388 docs, 3 corpora)
- **Corpora:** `arabic_rasam2_extra` (744L / 2d), `s13_arabic_agapet` (17,663L / 592d), `s13_arabic_haam` (1,514L / 794d)
- **Sub-Style Balance:** entropy=`0.39`, max_share=`88.7%` (`classical_naskh_codex`:17,663L, `documentary_cursive`:1,514L, `maghrebi_andalusi`:744L) | **Missing sub-styles:** None
- **Language Distribution Fit (`arabic` prior):** `1-JSD = 0.988` | **Under-represented (`<0.35×`):** `ة`(0.27% vs 1.90%)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **NFC/NFD Drift Alert:** `492` lines (`2.5%`) non-NFC — normalize before codec pruning!
- **`core_lower` (28/28):** Full coverage & good cross-doc variety!
- **`special`:** **Low (`20–99`):** `ؤ`(76×/50d), `ئ`(71×/18d)
- **`digits`:** **MISSING (`0`):** `١ ٢ ٣ ٤ ٥ ٦ ٧ ٩` | **Crit Rare (`<20`):** `٠`(3×/1d), `٨`(5×/1d)
- **`symbols`:** **MISSING (`0`):** `؛` | **Crit Rare (`<20`):** `،`(2×/2d), `؟`(4×/4d), `(`(3×/3d), `)`(2×/2d), `-`(1×/1d) | **Narrow Variety:** `.`(16648×, 1c/357d)
- **Top Combining Marks (post-NFC):** `U+0651` (arabic shadda: 10,233×), `U+064B` (arabic fathatan: 4,996×), `U+064F` (arabic damma: 2,795×), `U+0650` (arabic kasra: 2,285×)

### `ottoman_riqah` (11,690 lines, 4 docs, 2 corpora)
- **Corpora:** `ottoman_akis_apache` (8,036L / 1d), `ottoman_makhzan_nc` (3,654L / 3d)
- **Sub-Style Balance:** entropy=`0.00`, max_share=`100.0%` (`chancery_riqah`:11,690L) | **Missing sub-styles:** `classical_ottoman_naskh_taliq`
- **Language Distribution Fit (`arabic` prior):** `1-JSD = 0.951` | **Under-represented (`<0.35×`):** `ف`(0.93% vs 2.90%), `ة`(0.12% vs 1.90%), `ذ`(0.19% vs 0.90%), `ث`(0.12% vs 0.80%)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **NFC/NFD Drift Alert:** `1,203` lines (`10.3%`) non-NFC — normalize before codec pruning!
- **`core_lower`:** **Narrow Variety:** `ا`(16749×, 1c/3d), `ب`(5847×, 1c/3d), `ت`(3167×, 1c/3d), `ث`(158×, 1c/3d), `ج`(2013×, 1c/3d), `ح`(1298×, 1c/3d), `خ`(998×, 1c/3d), `د`(8851×, 1c/3d) … (+20)
- **`special`:** **Crit Rare (`<20`):** `ژ`(3×/2d), `گ`(15×/3d), `ڭ`(14×/2d) | **Low (`20–99`):** `إ`(31×/3d), `ؤ`(30×/3d), `ئ`(92×/2d) | **Narrow Variety:** `پ`(416×, 1c/3d), `چ`(925×, 1c/3d), `ک`(126×, 1c/3d), `ى`(3835×, 1c/3d), `ة`(154×, 1c/3d), `أ`(389×, 1c/3d), `إ`(31×, 1c/3d), `آ`(390×, 1c/3d) … (+2)
- **`digits`:** **Crit Rare (`<20`):** `٠`(6×/2d), `١`(12×/2d), `٢`(6×/2d), `٣`(4×/2d), `٤`(2×/2d), `٥`(4×/2d), `٦`(2×/2d), `٧`(3×/1d), `٨`(3×/2d), `٩`(5×/2d)
- **`symbols`:** **MISSING (`0`):** `؛` | **Crit Rare (`<20`):** `؟`(14×/2d), `/`(8×/1d) | **Low (`20–99`):** `،`(66×/3d) | **Narrow Variety:** `،`(66×, 1c/3d)
- **Top Combining Marks (post-NFC):** `U+064E` (arabic fatha: 863×), `U+0651` (arabic shadda: 605×), `U+0652` (arabic sukun: 438×), `U+0650` (arabic kasra: 405×)

### `persian_nastaliq` (14,267 lines, 10,828 docs, 2 corpora)
- **Corpora:** `persian_hpmd_nc` (3,662L / 223d), `nastaliq_nust_uhwr` (10,605L / 10605d)
- **Language Distribution Fit (`persian` prior):** `1-JSD = 0.971` | **Under-represented (`<0.35×`):** `ه`(1.53% vs 5.95%)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **NFC/NFD Drift Alert:** `318` lines (`2.2%`) non-NFC — normalize before codec pruning!
- **`core_lower` (26/26):** Full coverage & good cross-doc variety!
- **`special`:** **MISSING (`0`):** `إ` | **Crit Rare (`<20`):** `أ`(5×/5d) | **Low (`20–99`):** `ژ`(45×/45d), `ة`(22×/20d) | **Narrow Variety:** `گ`(5236×, 1c/4088d), `ؤ`(180×, 1c/173d), `ئ`(5028×, 1c/3871d), `ة`(22×, 1c/20d)
- **`digits`:** **Crit Rare (`<20`):** `۰`(9×/8d), `۲`(19×/15d), `۵`(15×/15d), `۶`(7×/7d), `۷`(1×/1d), `۸`(2×/2d), `۹`(6×/5d) | **Low (`20–99`):** `۱`(20×/18d), `۳`(21×/15d), `۴`(24×/18d) | **Narrow Variety:** `۱`(20×, 1c/18d), `۳`(21×, 1c/15d), `۴`(24×, 1c/18d)
- **`symbols`:** **Crit Rare (`<20`):** `؛`(15×/15d) | **Low (`20–99`):** `-`(81×/67d) | **Narrow Variety:** `،`(1576×, 1c/1169d), `؟`(166×, 1c/153d), `.`(417×, 1c/156d), `(`(401×, 1c/335d), `)`(353×, 1c/293d), `-`(81×, 1c/67d)
- **Top Combining Marks (post-NFC):** `U+0650` (arabic kasra: 95×), `U+064B` (arabic fathatan: 93×), `U+064F` (arabic damma: 76×), `U+0670` (arabic letter superscript alef: 60×)

### `syriac_codex` (21,133 lines, 288 docs, 3 corpora)
- **Corpora:** `syriac_onb_syr1` (2,868L / 140d), `syriac_stmarks_36_12c` (17,836L / 133d), `s13_syriac_alqosh65` (429L / 15d)
- **Sub-Style Balance:** entropy=`0.45`, max_share=`84.4%` (`estrangelo`:17,836L, `serto_west_syriac`:2,868L, `east_syriac_alqosh`:429L) | **Missing sub-styles:** None
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower` (22/22):** Full coverage & good cross-doc variety!
- **`special` (3/3):** Full coverage & good cross-doc variety!
- **`symbols`:** **MISSING (`0`):** `׃` | **Crit Rare (`<20`):** `܄`(5×/5d) | **Low (`20–99`):** `܂`(42×/16d) | **Narrow Variety:** `܂`(42×, 1c/16d)
- **Top Combining Marks (post-NFC):** `U+0308` (combining diaeresis: 6,452×), `U+0307` (combining dot above: 5,035×), `U+0323` (combining dot below: 4,503×), `U+073C` (syriac hbasa-esasa dotted: 2,108×)

### `coptic_codex` (1,445 lines, 24 docs, 1 corpora)
- **Corpora:** `exotic_htr_gt/coptic_scam` (1,445L / 24d)
- **Sub-Style Balance:** entropy=`0.00`, max_share=`100.0%` (`sahidic_uncial`:1,445L) | **Missing sub-styles:** `bohairic_thick_nib`
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower`:** **Crit Rare (`<20`):** `ⲍ`(16×/8d), `ⲯ`(12×/9d) | **Low (`20–99`):** `ⲑ`(87×/22d), `ⲝ`(20×/12d), `ⲫ`(53×/18d), `ⲭ`(73×/20d)
- **`core_upper`:** **MISSING (`0`):** `Ⲁ Ⲃ Ⲅ Ⲇ Ⲉ Ⲍ Ⲏ Ⲑ Ⲓ Ⲕ Ⲗ Ⲙ Ⲛ Ⲝ Ⲟ Ⲡ Ⲣ Ⲥ Ⲧ Ⲩ Ⲫ Ⲭ Ⲯ Ⲱ`
- **`special`:** **MISSING (`0`):** `ϧ ⳉ` | **Low (`20–99`):** `ϭ`(58×/19d), `ϯ`(25×/14d)
- **`symbols`:** **MISSING (`0`):** `, †` | **Crit Rare (`<20`):** `.`(13×/1d), `:`(1×/1d)
- **Top Combining Marks (post-NFC):** `U+0307` (combining dot above: 1,002×), `U+0308` (combining diaeresis: 187×), `U+FE26` (combining conjoining macron: 96×), `U+0323` (combining dot below: 10×)

### `armenian_bolorgir` (4,875 lines, 1,748 docs, 2 corpora)
- **Corpora:** `exotic_htr_gt/armenian_nomikos` (3,408L / 1706d), `armenian_dulaurier_calfa` (1,467L / 42d)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower`:** **Crit Rare (`<20`):** `ֆ`(12×/5d)
- **`core_upper`:** **MISSING (`0`):** `Ը Լ Ճ Ռ Ր Ց Ւ Փ Ֆ` | **Crit Rare (`<20`):** `Բ`(11×/9d), `Դ`(7×/4d), `Զ`(17×/11d), `Է`(4×/4d), `Ժ`(3×/1d), `Խ`(3×/3d), `Ծ`(3×/2d), `Ձ`(2×/2d), `Ղ`(2×/2d), `Շ`(2×/2d), `Չ`(2×/2d), `Պ`(16×/10d), `Ջ`(6×/3d), `Տ`(13×/12d) … (+2) | **Low (`20–99`):** `Գ`(21×/15d), `Ե`(68×/23d), `Թ`(31×/18d), `Ի`(26×/19d), `Կ`(58×/32d), `Հ`(47×/23d), `Մ`(36×/20d), `Յ`(23×/13d), `Ն`(23×/15d), `Ո`(23×/15d) … (+1) | **Narrow Variety:** `Թ`(31×, 1c/18d)
- **`special` (1/1):** Full coverage & good cross-doc variety!
- **`symbols`:** **Crit Rare (`<20`):** `՞`(7×/3d) | **Low (`20–99`):** `՝`(98×/45d), `՜`(30×/14d)

### `ethiopic_geez` (57,374 lines, 2,295 docs, 1 corpora)
- **Corpora:** `ethiopic_hhd_full_train_ccby` (57,374L / 2295d)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower`:** **Crit Rare (`<20`):** `ፐ`(2×/2d)
- **`digits` (10/10):** Full coverage & good cross-doc variety!
- **`symbols`:** **Crit Rare (`<20`):** `፣`(17×/17d), `፥`(1×/1d), `፦`(4×/2d)

### `sanskrit_devanagari` (7,975 lines, 2,905 docs, 2 corpora)
- **Corpora:** `htru_sanskrit_heidelberg_deva` (5,129L / 59d), `exotic_htr_gt/sanskrit_egangotri` (2,846L / 2846d)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **NFC/NFD Drift Alert:** `299` lines (`3.8%`) non-NFC — normalize before codec pruning!
- **`core_lower`:** **Low (`20–99`):** `ऊ`(94×/36d), `झ`(99×/33d)
- **`special` (13/13):** Full coverage & good cross-doc variety!
- **`digits` (10/10):** Full coverage & good cross-doc variety!
- **`symbols`:** **Crit Rare (`<20`):** `ॐ`(4×/3d) | **Low (`20–99`):** `ऽ`(50×/33d) | **Narrow Variety:** `।`(3956×, 1c/54d), `॥`(1277×, 1c/45d)
- **Top Combining Marks (post-NFC):** `U+094D` (devanagari sign virama: 30,549×), `U+093E` (devanagari vowel sign aa: 25,012×), `U+093F` (devanagari vowel sign i: 16,162×), `U+0902` (devanagari sign anusvara: 12,216×)

### `tibetan_uchen` (35,519 lines, 18,307 docs, 2 corpora)
- **Corpora:** `tibetan_bdrc_open` (604L / 604d), `tibetan_openpecha_odcby` (34,915L / 17703d)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **NFC/NFD Drift Alert:** `430` lines (`1.2%`) non-NFC — normalize before codec pruning!
- **`core_lower` (30/30):** Full coverage & good cross-doc variety!
- **`special` (4/4):** Full coverage & good cross-doc variety!
- **`digits`:** **Crit Rare (`<20`):** `༠`(15×/8d), `༥`(17×/8d), `༨`(18×/10d) | **Low (`20–99`):** `༦`(21×/12d), `༧`(37×/26d)
- **`symbols`:** **Low (`20–99`):** `༎`(66×/64d) | **Narrow Variety:** `༎`(66×, 1c/64d)
- **Top Combining Marks (post-NFC):** `U+0F72` (tibetan vowel sign i: 250,237×), `U+0F7C` (tibetan vowel sign o: 210,978×), `U+0F7A` (tibetan vowel sign e: 173,265×), `U+0F74` (tibetan vowel sign u: 157,242×)

