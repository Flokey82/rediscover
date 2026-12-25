# HTR Training Corpus Full-Alphabet, Case, Digit, Symbol, Distribution & Sub-Style Coverage Audit (`2026-12-25`)

> **Scope:** Read-only audit across all local ground-truth corpora in `data/corpora_htr/` (PageXML, ALTO XML, Parquet, JSONL, `.gt.txt`, COCO JSON) normalized to NFC.
> **Policy (`docs/FINETUNING_RECIPE.md` §1.7):** Lowercase and uppercase letters are counted **strictly separately**, alongside positional finals, diacritics, **numbers/digits**, **archival symbols**, **natural-language letter distribution fit (`1 - JSD`)**, **within-script sub-style balance entropy**, and **illuminated/decorated initial** annotations.

---

## 1. Master Scorecard Across All 17 Script Styles

| Script Style | Corpora | Lines | Missing (Letters/Digits) | Rare `<20` (L/D) | Missing Symbols | Lang Dist Fit (`1-JSD`) | Sub-Style Entropy | Missing Sub-Styles | Illum Initials | Non-NFC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`german_kurrent`** | 2 | 3,585 | **0** | 6 | 7 | **0.996** | 0.21 | 3 | 0 | 0.0% |
| **`german_kanzlei`** | 5 | 31,981 | **2** | 2 | 10 | **0.986** | 0.34 | 1 | 0 | 0.0% |
| **`latin_medieval`** | 10 | 14,747 | **0** | 7 | 1 | **0.991** | 0.79 | 0 | 0 | 14.2% |
| **`western_humanist_16c`** | 1 | 8,074 | **15** | 14 | 7 | **0.998** | — | — | 0 | 0.9% |
| **`european_early_modern`** | 5 | 29,289 | **0** | 3 | 2 | **0.994** | 0.76 | 0 | 0 | 20.0% |
| **`greek_byzantine`** | 9 | 23,902 | **1** | 9 | 3 | **0.984** | 0.83 | 0 | 0 | 8.2% |
| **`greek_papyrus`** | 1 | 189 | **3** | 1 | 3 | **0.950** | — | — | 0 | 0.0% |
| **`hebrew_manuscript`** | 2 | 41,051 | **0** | 0 | 0 | **0.998** | 0.56 | 1 | 0 | 3.7% |
| **`arabic_manuscript`** | 3 | 19,921 | **8** | 2 | 1 | **0.988** | 0.39 | 0 | 0 | 2.5% |
| **`ottoman_riqah`** | 2 | 11,690 | **0** | 13 | 1 | **0.951** | 0.00 | 1 | 0 | 10.3% |
| **`persian_nastaliq`** | 1 | 3,662 | **16** | 0 | 7 | **0.981** | — | — | 0 | 0.0% |
| **`syriac_codex`** | 3 | 38,969 | **0** | 0 | 1 | — | 0.29 | 0 | 0 | 0.3% |
| **`coptic_codex`** | 1 | 1,445 | **26** | 2 | 2 | — | 0.00 | 1 | 0 | 0.0% |
| **`armenian_bolorgir`** | 1 | 3,408 | **21** | 14 | 1 | — | — | — | 0 | 0.0% |
| **`ethiopic_geez`** | 1 | 4,000 | **0** | 4 | 1 | — | — | — | 0 | 0.0% |
| **`sanskrit_devanagari`** | 2 | 7,975 | **0** | 0 | 0 | — | — | — | 0 | 3.8% |
| **`tibetan_uchen`** | 2 | 35,519 | **0** | 3 | 0 | — | — | — | 0 | 1.2% |

---

## 2. Per-Style Detailed Breakdown (Lowercase, Uppercase, Digits, Symbols, Distribution & Sub-Styles)

### `german_kurrent` (3,585 lines, 3,222 docs, 2 corpora)
- **Corpora:** `s13_german_dresden_kurrent` (383L / 20d), `s13_german_kurrent_19c_swiss` (3,202L / 3202d)
- **Sub-Style Balance:** entropy=`0.21`, max_share=`89.3%` (`formal_straight_ledger`:3,202L, `early_17c_18c_kurrent`:383L) | **Missing sub-styles:** `slanted_personal_correspondence`, `late_suetterlin_20c`, `mixed_antiqua_letterhead`
- **Language Distribution Fit (`german` prior):** `1-JSD = 0.996` | **Under-represented (`<0.35×`):** None
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower`:** **Low (`20–99`):** `j`(81×/80d), `q`(31×/31d), `x`(45×/43d)
- **`core_upper`:** **Crit Rare (`<20`):** `Q`(9×/9d), `X`(8×/6d), `Y`(1×/1d) | **Narrow Variety:** `I`(150×, 1c/133d)
- **`special`:** **Crit Rare (`<20`):** `Ä`(4×/4d), `Ö`(2×/2d), `Ü`(12×/12d) | **Narrow Variety:** `ſ`(216×, 1c/19d)
- **`digits` (10/10):** Full coverage & good cross-doc variety!
- **`symbols`:** **MISSING (`0`):** `! ¶ † + ¼ ½ ¾` | **Crit Rare (`<20`):** `?`(2×/2d), `–`(10×/9d), `„`(3×/3d), `“`(1×/1d), `'`(5×/5d), `§`(4×/4d), `%`(9×/9d) | **Low (`20–99`):** `;`(62×/55d), `(`(97×/94d), `/`(88×/64d), `"`(34×/26d) | **Narrow Variety:** `"`(34×, 1c/26d)

### `german_kanzlei` (31,981 lines, 1,203 docs, 5 corpora)
- **Corpora:** `german_stabs_ratsbuch_16c` (16,742L / 390d), `s13_german_bbaw_kanzlei` (2,177L / 50d), `s13_german_bbaw_waterdamaged` (2,258L / 53d), `s13_german_icfhr2016_kanzlei` (10,544L / 450d), `em_bullinger_lat_deu_16c` (260L / 260d)
- **Sub-Style Balance:** entropy=`0.34`, max_share=`85.3%` (`civic_council_protocol`:27,286L, `water_damaged_archival`:2,258L, `formal_charter_kanzlei`:2,177L, `mixed_latin_german`:260L) | **Missing sub-styles:** `flowing_cursive_codex`
- **Language Distribution Fit (`german` prior):** `1-JSD = 0.986` | **Under-represented (`<0.35×`):** `ä`(0.05% vs 0.59%), `ß`(0.02% vs 0.30%)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower` (26/26):** Full coverage & good cross-doc variety!
- **`core_upper`:** **MISSING (`0`):** `X` | **Crit Rare (`<20`):** `Y`(7×/7d) | **Low (`20–99`):** `Q`(30×/27d)
- **`special`:** **MISSING (`0`):** `Ä` | **Crit Rare (`<20`):** `Ö`(12×/12d) | **Low (`20–99`):** `Ü`(36×/34d) | **Narrow Variety:** `Ü`(36×, 1c/34d)
- **`digits` (10/10):** Full coverage & good cross-doc variety!
- **`symbols`:** **MISSING (`0`):** `? – „ “ § ¶ † % ¼ ½` | **Crit Rare (`<20`):** `!`(3×/3d), `"`(13×/7d), `+`(2×/1d), `¾`(1×/1d) | **Low (`20–99`):** `;`(30×/29d), `(`(88×/81d), `)`(88×/81d) | **Narrow Variety:** `;`(30×, 1c/29d)
- **Top Combining Marks (post-NFC):** `U+0305` (combining overline: 3,478×), `U+0308` (combining diaeresis: 61×), `U+0304` (combining macron: 56×), `U+0366` (combining latin small letter o: 8×)

### `latin_medieval` (14,747 lines, 1,232 docs, 10 corpora)
- **Corpora:** `latin_catmus_caroline` (200L / 200d), `latin_catmus_cursiva` (200L / 200d), `latin_catmus_humanistica` (200L / 200d), `latin_catmus_hybrida` (200L / 200d), `latin_catmus_textualis` (200L / 200d), `latin_onb_2160_9c_carol` (3,568L / 57d), `latin_onb_3891_13c` (2,018L / 28d), `latin_paris_bible_gothic` (1,700L / 19d), `latin_transcriboquest_2025` (549L / 6d), `italian_htromance_med` (5,912L / 122d)
- **Sub-Style Balance:** entropy=`0.79`, max_share=`41.4%` (`gothic_cursiva`:6,112L, `gothic_textualis`:3,918L, `caroline_precaroline`:3,768L, `hybrida_bastarda`:749L, `humanistica`:200L) | **Missing sub-styles:** None
- **Language Distribution Fit (`latin` prior):** `1-JSD = 0.991` | **Under-represented (`<0.35×`):** None
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **NFC/NFD Drift Alert:** `2,094` lines (`14.2%`) non-NFC — normalize before codec pruning!
- **`core_lower`:** **Crit Rare (`<20`):** `w`(6×/6d) | **Low (`20–99`):** `k`(32×/24d)
- **`core_upper`:** **Crit Rare (`<20`):** `W`(2×/2d), `Y`(8×/8d), `Z`(13×/5d) | **Low (`20–99`):** `G`(72×/55d), `H`(84×/50d), `J`(46×/14d) | **Narrow Variety:** `J`(46×, 1c/14d)
- **`special`:** **Crit Rare (`<20`):** `æ`(5×/3d), `œ`(13×/5d)
- **`digits`:** **Crit Rare (`<20`):** `0`(16×/12d) | **Low (`20–99`):** `1`(72×/43d), `3`(57×/41d), `4`(60×/48d), `5`(29×/23d), `6`(22×/22d), `7`(28×/22d), `8`(20×/20d), `9`(46×/38d)
- **`symbols`:** **MISSING (`0`):** `†` | **Crit Rare (`<20`):** `!`(4×/2d), `?`(6×/6d), `(`(2×/2d), `)`(2×/2d) | **Low (`20–99`):** `¶`(54×/30d), `ꝵ`(21×/6d)
- **Top Combining Marks (post-NFC):** `U+0304` (combining macron: 767×), `U+033E` (combining vertical tilde: 460×), `U+0303` (combining tilde: 425×), `U+0365` (combining latin small letter i: 293×)

### `western_humanist_16c` (8,074 lines, 284 docs, 1 corpora)
- **Corpora:** `em_gwalther_16c_humanist` (8,074L / 284d)
- **Language Distribution Fit (`latin` prior):** `1-JSD = 0.998` | **Under-represented (`<0.35×`):** None
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower`:** **MISSING (`0`):** `j k w` | **Crit Rare (`<20`):** `z`(6×/6d)
- **`core_upper`:** **MISSING (`0`):** `J K W` | **Crit Rare (`<20`):** `X`(4×/4d), `Y`(4×/4d), `Z`(2×/2d) | **Low (`20–99`):** `B`(90×/66d), `G`(92×/72d)
- **`special`:** **MISSING (`0`):** `ä ö Ä Ö Ü ß ſ æ œ` | **Crit Rare (`<20`):** `ü`(4×/4d)
- **`digits`:** **Crit Rare (`<20`):** `0`(6×/6d), `2`(12×/12d), `3`(2×/2d), `4`(8×/8d), `5`(4×/2d), `6`(2×/2d), `7`(4×/4d), `8`(2×/2d), `9`(2×/2d) | **Low (`20–99`):** `1`(26×/16d)
- **`symbols`:** **MISSING (`0`):** `/ ¶ † ⁊ ꝑ ꝓ ꝵ` | **Crit Rare (`<20`):** `;`(2×/2d), `!`(12×/10d), `-`(2×/2d) | **Low (`20–99`):** `:`(32×/26d)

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

### `greek_byzantine` (23,902 lines, 761 docs, 9 corpora)
- **Corpora:** `greek_eparchos_16c` (2,272L / 120d), `greek_hpgtr_barocci` (1,698L / 70d), `greek_palatine_anthology_10c` (3,374L / 70d), `greek_stavronikita_14c` (1,038L / 54d), `greek_stavronikita_15c` (1,006L / 44d), `greek_stavronikita_79_16c` (803L / 40d), `greek_vat2228_phil130` (10,905L / 265d), `s13_greek_bnf1360` (612L / 11d), `s13_greek_helldate` (2,194L / 87d)
- **Sub-Style Balance:** entropy=`0.83`, max_share=`62.7%` (`renaissance_cursive_15c_16c`:14,986L, `early_byzantine_10c_12c`:5,072L, `late_byzantine_13c_14c`:3,844L) | **Missing sub-styles:** None
- **Language Distribution Fit (`greek` prior):** `1-JSD = 0.984` | **Under-represented (`<0.35×`):** None
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **NFC/NFD Drift Alert:** `1,965` lines (`8.2%`) non-NFC — normalize before codec pruning!
- **`core_lower` (25/25):** Full coverage & good cross-doc variety!
- **`core_upper`:** **MISSING (`0`):** `Ω` | **Crit Rare (`<20`):** `Ζ`(5×/4d), `Η`(3×/2d), `Ι`(4×/3d), `Ν`(18×/18d), `Ξ`(4×/2d), `Ρ`(2×/2d), `Υ`(1×/1d), `Χ`(11×/10d), `Ψ`(3×/3d) | **Low (`20–99`):** `Α`(25×/24d), `Β`(20×/13d), `Γ`(38×/32d), `Ε`(53×/40d), `Θ`(61×/31d), `Κ`(96×/66d), `Λ`(35×/22d), `Μ`(45×/39d), `Ο`(67×/55d), `Σ`(62×/46d) … (+1)
- **`special` (29/29):** Full coverage & good cross-doc variety!
- **`symbols`:** **MISSING (`0`):** `† ( )`
- **Top Combining Marks (post-NFC):** `U+0308` (combining diaeresis: 1×)

### `greek_papyrus` (189 lines, 189 docs, 1 corpora)
- **Corpora:** `w5_greek_icdar2023_papyri` (189L / 189d)
- **Language Distribution Fit (`greek` prior):** `1-JSD = 0.950` | **Under-represented (`<0.35×`):** `σ`(0.00% vs 5.34%), `ς`(0.00% vs 3.50%)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower`:** **MISSING (`0`):** `σ ς` | **Crit Rare (`<20`):** `ψ`(10×/7d) | **Low (`20–99`):** `β`(49×/21d), `ζ`(20×/13d), `ξ`(42×/21d)
- **`core_upper`:** **MISSING (`0`):** `Σ` | **Low (`20–99`):** `Ζ`(86×/51d), `Ψ`(36×/31d)
- **`symbols`:** **MISSING (`0`):** `· , /` | **Crit Rare (`<20`):** `.`(2×/2d)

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

### `persian_nastaliq` (3,662 lines, 223 docs, 1 corpora)
- **Corpora:** `persian_hpmd_nc` (3,662L / 223d)
- **Language Distribution Fit (`persian` prior):** `1-JSD = 0.981` | **Under-represented (`<0.35×`):** `گ`(0.00% vs 1.79%)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower` (26/26):** Full coverage & good cross-doc variety!
- **`special`:** **MISSING (`0`):** `گ أ إ ؤ ئ ة` | **Low (`20–99`):** `ژ`(23×/23d)
- **`digits`:** **MISSING (`0`):** `۰ ۱ ۲ ۳ ۴ ۵ ۶ ۷ ۸ ۹`
- **`symbols`:** **MISSING (`0`):** `، ؛ ؟ . ( ) -`

### `syriac_codex` (38,969 lines, 421 docs, 3 corpora)
- **Corpora:** `syriac_onb_syr1` (2,868L / 140d), `syriac_stmarks_36_12c` (35,672L / 266d), `s13_syriac_alqosh65` (429L / 15d)
- **Sub-Style Balance:** entropy=`0.29`, max_share=`91.5%` (`estrangelo`:35,672L, `serto_west_syriac`:2,868L, `east_syriac_alqosh`:429L) | **Missing sub-styles:** None
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower` (22/22):** Full coverage & good cross-doc variety!
- **`special` (3/3):** Full coverage & good cross-doc variety!
- **`symbols`:** **MISSING (`0`):** `׃` | **Crit Rare (`<20`):** `܄`(10×/10d) | **Low (`20–99`):** `܂`(84×/32d) | **Narrow Variety:** `܂`(84×, 1c/32d)
- **Top Combining Marks (post-NFC):** `U+0308` (combining diaeresis: 10,784×), `U+0307` (combining dot above: 8,542×), `U+0323` (combining dot below: 7,394×), `U+073C` (syriac hbasa-esasa dotted: 2,620×)

### `coptic_codex` (1,445 lines, 24 docs, 1 corpora)
- **Corpora:** `exotic_htr_gt/coptic_scam` (1,445L / 24d)
- **Sub-Style Balance:** entropy=`0.00`, max_share=`100.0%` (`sahidic_uncial`:1,445L) | **Missing sub-styles:** `bohairic_thick_nib`
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower`:** **Crit Rare (`<20`):** `ⲍ`(16×/8d), `ⲯ`(12×/9d) | **Low (`20–99`):** `ⲑ`(87×/22d), `ⲝ`(20×/12d), `ⲫ`(53×/18d), `ⲭ`(73×/20d)
- **`core_upper`:** **MISSING (`0`):** `Ⲁ Ⲃ Ⲅ Ⲇ Ⲉ Ⲍ Ⲏ Ⲑ Ⲓ Ⲕ Ⲗ Ⲙ Ⲛ Ⲝ Ⲟ Ⲡ Ⲣ Ⲥ Ⲧ Ⲩ Ⲫ Ⲭ Ⲯ Ⲱ`
- **`special`:** **MISSING (`0`):** `ϧ ⳉ` | **Low (`20–99`):** `ϭ`(58×/19d), `ϯ`(25×/14d)
- **`symbols`:** **MISSING (`0`):** `, †` | **Crit Rare (`<20`):** `.`(13×/1d), `:`(1×/1d)
- **Top Combining Marks (post-NFC):** `U+0307` (combining dot above: 1,002×), `U+0308` (combining diaeresis: 187×), `U+FE26` (combining conjoining macron: 96×), `U+0323` (combining dot below: 10×)

### `armenian_bolorgir` (3,408 lines, 1,706 docs, 1 corpora)
- **Corpora:** `exotic_htr_gt/armenian_nomikos` (3,408L / 1706d)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower`:** **MISSING (`0`):** `ֆ` | **Low (`20–99`):** `փ`(70×/37d)
- **`core_upper`:** **MISSING (`0`):** `Բ Դ Ը Թ Ժ Լ Խ Ծ Ձ Ղ Ճ Շ Ջ Ռ Ր Ց Ւ Փ Օ Ֆ` | **Crit Rare (`<20`):** `Գ`(4×/4d), `Ե`(8×/6d), `Զ`(6×/3d), `Է`(2×/2d), `Ի`(10×/7d), `Հ`(8×/5d), `Մ`(4×/3d), `Յ`(2×/2d), `Ն`(16×/10d), `Չ`(2×/2d), `Պ`(14×/8d), `Ս`(6×/4d), `Տ`(4×/3d), `Ք`(8×/6d) | **Low (`20–99`):** `Ա`(46×/25d), `Կ`(52×/26d), `Ո`(20×/12d)
- **`special` (1/1):** Full coverage & good cross-doc variety!
- **`symbols`:** **MISSING (`0`):** `՞` | **Low (`20–99`):** `՝`(60×/30d), `՜`(26×/13d), `.`(96×/43d), `,`(26×/12d)

### `ethiopic_geez` (4,000 lines, 4,000 docs, 1 corpora)
- **Corpora:** `exotic_htr_gt/ethiopic_hhd` (4,000L / 4000d)
- **Illuminated / Decorated Initials:** **`0` explicitly tagged illuminated/drop-cap initial lines** (needs BLLA + HTR display-initial GT or Synth Lab!)
- **`core_lower`:** **Crit Rare (`<20`):** `ጰ`(8×/7d), `ፐ`(1×/1d) | **Low (`20–99`):** `ሠ`(95×/93d), `ዐ`(66×/65d), `ጠ`(77×/74d), `ፀ`(63×/62d)
- **`digits`:** **Crit Rare (`<20`):** `፮`(17×/16d), `፰`(17×/17d) | **Low (`20–99`):** `፩`(39×/38d), `፪`(49×/47d), `፫`(24×/24d), `፬`(53×/53d), `፭`(33×/33d), `፯`(29×/29d), `፱`(28×/28d), `፲`(50×/50d)
- **`symbols`:** **MISSING (`0`):** `፥` | **Crit Rare (`<20`):** `፣`(1×/1d), `፤`(2×/2d), `፦`(1×/1d)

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

