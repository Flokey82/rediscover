# Rediscover — Experimental Layer 2 Semi-Deterministic Post-OCR Correction Roadmap

> **Status:** Experimental `v1.0` implemented across **16 language/script profiles**, tested (`17/17` unit + FastAPI tests), benchmarked across **15 held-out packs (7 languages/scripts)** + **7-variant ablation study** (**`90.3%` Tier-A precision** on ablation suite; **`44/49` = `89.8%`** across all 15 packs), integrated with **OCR Studio (`:8090` Layer 2 Post-OCR tab + Human Feedback Vault)**, **Closed-Set Local VLM/LLM Tie-Breaker**, **Translator Glossary Hints**, **Explorer Search Aliases**, and piloted live on **5 real transcribed manuscripts** (`Wellcome MS Arabic 9 & 426`, `St. Gallen Carolingian Latin`, `Cairo Genizah Judaeo-Arabic`, `Fuggerzeitungen Cod. 8949` 4-language auto-routed).  
> **Scope:** Cross-script, cross-language statistical & paleographic post-OCR/HTR error detection, gap/fragmentation matching, scribal abbreviation separation, and calibrated correction proposals — strictly published as a **Layer 2 standoff annotation overlay**, never mutating **Layer 1 diplomatic transcriptions**.

---

## 1. Scientific Invariants & Guardrails (Non-Negotiable)

1. **Layer 1 Remains 100% Pure & Diplomatic:** Raw HTR/OCR output (`human_verified: false`) is never overwritten. Every correction is stored as a **standoff Layer 2 overlay** (`postcorr.jsonl` and optional TEI `<choice><sic>…</sic><corr cert="…" resp="#postcorr_v0">…</corr></choice>`), always toggleable back to the raw diplomatic witness.
2. **Zero OCR Feedback Loop:** Post-corrected text must **never** be fed back into:
   - Kraken HTR training datasets,
   - `lex3` corpus frequency tables or `lacuna.py` n-gram indexes, or
   - Primary corpus token counts / attestation statistics in `rediscover.db`.
   *(Only explicit `human_verified: true` scholar-approved transcripts may ever re-enter primary corpora or training splits.)*
3. **Zero Dictionary-to-Corpus Contamination:** Historical & official dictionaries (`dictionaries_v2.sqlite`, LSJ, Lewis & Short, *Lisān al-ʿArab*, Dozy, Morpheus, DTA/ENHG lexicons) act strictly as **read-only scoring priors**, never inserted into manuscript witness counts.
4. **Archaic Orthography & Rare-Word / Proper-Name Preservation ("Do No Harm"):**
   - Authentic historical spellings (e.g., ENHG *vmb*, *ſey*, *eyn*; 17th-c. French *estoit*; Latin *michil*; Greek iotacism; Arabic *rasm*) are **not OCR errors** and must pass through untouched via a script/era-specific orthographic shield.
   - High-confidence OOV tokens (proper names, toponyms, rare drugs/loanwords, *hapax legomena*) must trigger **abstention**, never blind snapping to a common modern dictionary entry.
5. **Strict Train/Eval Disjointness for Confusion Tables:** Empirical confusion probabilities must be estimated on **disjoint held-out pages** (or leave-one-page-out cross-validation during prototyping) — never fit on the same page being scored.

---

## 2. Architecture: Semi-Deterministic Noisy-Channel Engine (`src/rediscover/ocr/postcorr.py`)

For an observed OCR span $o$ (1 token, a 2–3 token split fragment, a glued token, or a `[?]` gap span) in local context $C$, each candidate $w$ is scored via a calibrated noisy-channel posterior:

$$P(w \mid o, C) \propto P_{\text{err}}(o \mid w, \text{script}, \text{lang}, \text{model}, \text{conf}) \cdot P_{\text{lex}}(w \mid \text{lang}, \text{era}, \text{doc}) \cdot P_{\text{ctx}}(w \mid C)$$

### Core Components

| Component | Mechanism | Why It Matters |
|---|---|---|
| **1. Updatable Empirical + Prior Confusion Matrix** | Learned by aligning held-out `Kraken pred ↔ human GT` per `(script, language, hand_style, model_id)` (`1→1`, `1→2`, `2→1`, insertion, deletion, space split/merge), smoothed with paleographic priors (`Dirichlet`/`Laplace`), stored as versioned JSON tables that can be incrementally updated as new eval packs or human-verified diffs arrive. | Automatically adapts to each script *and* each specific HTR checkpoint's quirks (e.g., Kurrent `ſ↔f`, `n↔u`, `m↔in`; Arabic *taṣḥīf*; Hebrew `ד↔ר`; Gothic minim runs). |
| **2. Joint Fragmentation + Weighted-Edit + Gap Lattice** | Extends [word_boundary.py](../src/rediscover/ocr/word_boundary.py) & [lacuna.py](../src/rediscover/core/lacuna.py) to evaluate single tokens, `2-token` / `3-token` merges (`A B → AB`), conservative OOV splits (`AB → A B`), and `[?]` lacuna patterns jointly under weighted edit cost. | Captures compound HTR errors (e.g., a space split *plus* a 1-letter confusion) that neither pure spacing repair nor single-word spellcheck can solve alone. |
| **3. CTC Character-Confidence Gating** | Reads per-character `OcrChar.confidence` (from [schema.py](../src/rediscover/ocr/schema.py)) when available: edits on low-confidence glyphs (`< 0.70`) cost less, while edits on crisp high-confidence glyphs (`≥ 0.95`) carry a steep penalty. | Dramatically cuts false edits on clearly written proper names, numbers, and rare loanwords. |
| **4. Historical Orthography Shield** | Language/era normalization rules (`v↔u`, `i↔y↔j`, `ſ↔s`, `dt↔t`, polytonic/monotonic Greek, Latin `u/v`/`i/j`, Arabic hamza/alif/ta-marbuta) verify whether an OOV surface form is an authentic historical spelling before proposing any fix. | Prevents turning authentic 16th-c. German, 17th-c. French, or medieval Latin into anachronistic modern spelling. |
| **5. Multi-Source Lexical + Doc-Internal Self-Lexicon + Bigram Prior** | Blends strictly non-OCR historical corpus frequencies, read-only official dictionaries, **high-confidence words repeated elsewhere in the same manuscript/volume**, and corpus bigrams. | Document-internal vocabulary rescues recurring local surnames, villages, and domain terms absent from national dictionaries. |
| **6. Three-Tier Abstention & Optional Closed-Set VLM/LLM Tie-Breaker** | **Tier A (`auto_high`, `p ≥ 0.92`, strong margin):** safe for toggleable Layer 2 reading views & search/translation hints.<br>**Tier B (`proposed`, `0.65–0.92`):** ranked top-3 candidates + probabilities for human triage or closed-set local VLM/LLM selection (`{keep, cand_1, cand_2, abstain}`) on the cropped line.<br>**Tier C (`abstain`, `< 0.65` or protected OOV):** leave unchanged. | Guarantees precision-first behavior and transparent confidence reporting. |

---

## 3. All-Languages & Scripts Rollout Roadmap

Every language/script track follows the **3-Regime Validation Protocol**:
1. **Medium-CER Calibration Set (`~8%–25%` CER):** primary ground for learning confusions and measuring real WER/CER recovery.
2. **Low-CER "Do No Harm" Control (`≤ 7%` CER):** verifies near-zero false edits on already-clean text, archaic spellings, and proper names.
3. **High-CER Abstention Stress Test (`> 30%` CER):** verifies that the engine **abstains cleanly** instead of hallucinating fluent nonsense on degraded/illegible lines.

### Wave 1 — Experimental `v0` Core Proving Ground (Latin, Greek & Early Modern European)

| Language / Script | Key Paleographic Confusions & Guards | Existing Held-Out Eval Packs | Lexicon & Orthography Sources | Status |
|---|---|---|---|---|
| **Early New High German / Kurrent / Kanzlei / Fraktur** (`de_enhg`) | `ſ↔f`, `c↔e`, `n↔u`, `m↔in/ni`, `h↔b`, `B↔V`, `r↔v`, `d↔t`, compound splits; shield ENHG `v↔u`, `ey↔ei`, `dt↔t`, `th↔t`, `ſ↔s` | **Med:** `gold12_german_kanzlei` (`18.0%`), `bbaw_waterdamaged` (`19.6%`), `dresden_kurrent` (`19.5%`), `gold12_german_kurrent` (`23.3%`)<br>**Low Control:** `bbaw_kanzlei` (`5.9%`) | Non-eval German HTR GT corpora (`data/corpora_htr/*`) + ENHG orthography normalizer + doc self-lexicon | **Wave 1 (Active `v0`)** |
| **Ancient, Late Antique & Byzantine Greek** (`grc`) | Breathings/accents, `α↔ο`, `υ↔ν`, `ε↔σ/ς`, `τ↔π`, `ι↔η`, ligature splits; shield monotonic/polytonic & iotacism (`ει/ι/η`, `αι/ε`, `οι/υ`) | **Low Control:** `gold12_greek_byz_ren` (`6.9%`)<br>**High Stress:** `palatine_10c` (`34.0%`), `papyrus_helldate` (`77.9%`) | `First1KGreek` + `DDbDP/DCLP` (`2.19M` tokens) + LSJ + Morpheus (`965k+` forms) | **Wave 1 (Active `v0`)** |
| **Medieval & Humanist Latin** (`la`) | Minim runs (`m/n/u/i/v`: `iu↔n`, `ui↔m`), `c↔t`, `ſ↔f`, `e↔o`, MUFI abbreviation marks (never split inside MUFI abbreviations!); shield `u↔v`, `i↔j`, `ae↔e`, `ci↔ti` | **Med:** `g20_latin_catmus` (`19.7%`)<br>**Low Control:** `gold12_western_em_gwalther` (`4.4%`)<br>**High Stress:** `bullinger_16c_latin` (`75.6%`) | `rediscover.db` `latin_medieval` (`801k+` tokens) + Lewis & Short (`1.06M` forms) | **Wave 1 (Active `v0`)** |
| **Early Modern French / English / Dutch / Italian / Spanish** (`em_west`) | Long `ſ↔f`, `u↔n`, `r↔v`, `e↔c`, apostrophe/elision splits (`l'`, `d'`, `qu'`); shield 17th-c. orthography (`estoit`, `avoit`, `roy`, `foy`, `hath`, `doth`, `tusschen`) | **Low Control:** `cremma18` (`5.3%`), `western_em_gwalther` (`4.4%`)<br>**Med:** `gold20_early_modern` (`24.4%`)<br>**High Stress:** `italian_episearch_18c` (`43.5%`) | Historical correspondence seed + non-eval European HTR GT + Latin code-switch blend | **Wave 1 (Active `v0`)** |

### Wave 2 — Semitic / Abjad Scripts (Proving True Script-Agnosticism)

| Language / Script | Key Paleographic Confusions & Guards | Existing Held-Out Eval Packs | Lexicon & Orthography Sources | Status |
|---|---|---|---|---|
| **Classical & Documentary Arabic** (`ar`) | *Taṣḥīf* dot shifts (`ب/ت/ث/ن/ي`, `ج/ح/خ`, `د/ذ`, `ر/ز`, `س/ش`, `ص/ض`, `ط/ظ`, `ع/غ`, `ف/ق`), bound clitic splits (`ال`, `وال`, `بال`), non-connector spacing; shield hamza/alif/ta-marbuta & dotless *rasm* variants | **Med/High:** `s13_eval_arabic_agapet` (`39.1%`), `gold20_arabic_regional` (`53.8%`), Wellcome `MS 9` / `MS 426` (`~82–88%` lex3) | OpenITI (`9.38M` non-OCR tokens) + PGP Arabic + `Lisān/Dozy` (`1.92M` forms) | **Wave 2 (Planned)** |
| **Hebrew & Judaeo-Arabic** (`he` / `jrb`) | `ד↔ר`, `ב↔כ`, `ו↔י↔ז`, `ה↔ח↔ת`, `ם↔ס`, final-form mismatches (`ךםןףץ`), bound single-letter prefixes (`והבלכמש`); shield phonetic Judaeo-Arabic spelling drift | **Low/Med/High:** `gold19_hebrew_biblia_codex`, `gold20_genizah_hebrew` (`49.5%`), `genizah_heldout` | PGP Genizah human transcriptions + Sefaria/Hebrew lexicons | **Wave 2 (Planned)** |
| **Syriac (Serto / Estrangelo / East)** (`syr`) | `ܕ↔ܪ` (dot position), `ܒ↔ܟ`, `ܘ↔ܙ`, `ܢ↔ܝ`, seyame plural dots, connected-stroke splits | **Low Control:** `s13_eval_syriac_east_alqosh65` (`8.7%`)<br>**High Stress:** `gold24_syriac_serto_estrangelo` (`40.1%`) | Digital Syriac Corpus (`2.09M` tokens, `20.5k` skeletons) + non-eval `syriac_onb_syr1` | **Wave 2 (Planned)** |

### Wave 3 — Global & Frontier Scripts (Enabled as Eval Packs & Lexicons Mature)

| Language / Script | Key Paleographic Confusions & Notes | Planned Lexicon / Eval Anchors | Status |
|---|---|---|---|
| **Classical Persian & Ottoman Turkish** (`fa`, `ota`) | Arabic *taṣḥīf* + Persian/Ottoman dotted letters (`پ/ب`, `چ/ج`, `ژ/ز`, `گ/ک`), *ezafe* & suffix spacing | OpenITI Persian + Ottoman archival lexicons + Wellcome/QDL eval packs | **Wave 3** |
| **Sanskrit (Devanagari / Sharada / IAST)** (`sa`) | Conjunct/ligature confusions, virama/matra drops, long sandhi compound boundaries (never naively split valid compounds!) | GRETIL/SARIT/DCS (`sanskrit_ayurveda`) + Monier-Williams / Apte / Wisdom Library | **Wave 3** |
| **Central & Northern European Historical Scripts** (`cs`, `sv`, `pl`, `nl`) | Czech 15th-c. diacritics (*Paderov*), Swedish Fraktur (*Riksarkivet*), Dutch VOC cursive (`Prize Papers`) | External OOD packs (`paderov_czech_15c`, `fraktur_swedish_riks`, `prizepapers`) | **Wave 3** |
| **Coptic** (`cop`) | Greek-derived uncial confusions + Demotic letters (`ϣ/ϥ/ϧ/ϩ/ϫ/ϭ/ϯ`), supralinear stroke drops, Sahidic vs. Bohairic orthography shield | `Coptic Scriptorium` human transcriptions | **Wave 3** |
| **Cyrillic / Old Church Slavonic / Early Modern Russian** (`cu`, `ru`) | Titlo abbreviations, `и↔н`, `п↔л`, `ш↔щ`, archaic letters (`ѣ`, `ъ`, `і`, `ѳ`) | Historical Cyrillic HTR packs + `typewriter_ussr_20c` | **Wave 3** |
| **Armenian, Ge'ez (Ethiopic), Tibetan & Allographic Bridges** (`hy`, `gez`, `bo`, *Garshuni* / *Aljamiado*) | Script-specific syllabary/abugida confusions (Ge'ez fidel vowel orders; Tibetan stacked root letters & *tsheg* boundaries); cross-script phonemic confusion tables for allographic texts | OpenPecha / BDRC / vHMML / EAP eval packs | **Wave 3** |

---

## 4. Promotion Gates & Dual-Use Payoffs

### Strict Promotion Gates (Before Any Public Layer 2 Release)
A language/script profile graduates from **`experimental`** to **`layer2_publishable`** only when held-out benchmarks verify **all four gates**:
1. **Tier A Precision ≥ 90%** (target `≥ 95%`) — at least 9 of 10 high-confidence edits match ground truth exactly.
2. **Net Positive WER & CER Delta** on the Medium-CER calibration set.
3. **"Do No Harm" on Low-CER Control:** false-edit rate `< 0.5%` of already-correct tokens, and `≤ 0.2%` damage on proper nouns / archaic variants.
4. **Safe Abstention on High-CER Stress Test:** zero runaway hallucinated edits when CER > 35%.

### Bonus Downstream Payoffs
- **Better Layer 2 EN/DE Translations & Search:** Tier A fixes feed into alternate search-index tokens and translator glossaries while keeping diplomatic Layer 1 untouched.
- **HTR Training Failure Radar:** Aggregating top proposed confusions across an untranscribed codex surfaces exact glyph-pair blind spots for Synth Lab and character balancing (strictly diagnostic — never using OCR text as training labels).
- **Bulk Triage Accelerator:** Recurring identical low-confidence confusions across a codex can be reviewed once in Explorer / OCR Studio for fast `human_verified: true` promotion.

---

## 5. Verified `v1.0` Empirical Results & Live Pilots (`2027-01-01`)

### A. 7-Variant Ablation Study (7 Representative Held-Out Packs, Leave-One-Page-Out CV)

| Variant | Tier-A (`+/−`) | Tier-A Precision | False-Edit Rate | Mean Δ WER | Tier-B Hit@1 |
|---|---|---:|---:|---:|---|
| **Full `v1.0` (`SubFirst+Ortho+Compound+Viterbi+LOO+Doc`)** | `+28 / -3` (`34`) | **90.3%** (`95.8%` excl. 41%-CER AR) | `0.0145%` | **`-0.304%`** | `48 / 131` |
| No Line-Level Viterbi (`enable_viterbi_line=False`) | `+28 / -3` (`34`) | `90.3%` | `0.0145%` | `-0.304%` | `48 / 131` |
| No Compound/Morph Shield (`enable_compound_shield=False`) | `+28 / -4` (`35`) | `87.5%` | `0.0194%` | `-0.304%` | `53 / 141` |
| Allow Split Competing With Sub (`require_no_sub_for_split=False`) | `+30 / -6` (`39`) | `83.3%` | `0.0290%` | `-0.313%` | `47 / 132` |
| No Archaic Orthography Shield (`enable_ortho_shield=False`) | `+30 / -32` (`66`) | `48.4%` | `0.1549%` | `-0.156%` | `65 / 211` |
| Priors Only (No Empirical LOO Confusion Learning) | `+11 / -13` (`28`) | `45.8%` | `0.0629%` | `-0.009%` | `53 / 170` |
| No Doc-Self Lexicon (`enable_doc_self_lexicon=False`) | `+25 / -3` (`31`) | `89.3%` | `0.0145%` | `-0.274%` | `45 / 137` |

**Verified Engineering Lessons from `v0 → v1.0`:**
1. **Empirical Confusion Learning Is Essential:** Fitting per-`(script, model)` confusion probabilities from held-out alignments **nearly doubled Tier-A precision** (`45.8% → 90.3%`) and drove Mean Δ WER from `-0.009% → -0.304%`.
2. **Archaic Orthography Shield Cuts Harm by >10×:** Disabling it raised false edits from `3 → 32` (`48.4%` precision). For **Arabic**, keep dot-shifts (*taṣḥīf*) visible while normalizing hamza/alif/ta-marbuta/ya in `normalize_surface()`.
3. **Compound/Morph Shield & Sub-Before-Split Push Precision Over 90%:** Shielding German linking compounds & Semitic proclitics raised precision `87.5% → 90.3%`, while `require_no_sub_for_split=True` eliminated false German splits (`andem`, `deran`, `derauf`) without losing any genuine Greek/French/Arabic splits.
4. **Dedicated Vernacular Profiles Unlock French & Italian:** Splitting `french`, `italian`, `english`, and `dutch` out of generic `european` jumped `FR_CREMMA18_Clean` to **`+8 / -0` (`100%` prec, `-0.47%` WER)** and `IT_Episearch_18c_Hard` to **`+4 / -0` (`100%` prec, `-0.83%` WER)**.
5. **Hints-Augmented LLM Handoff Beats Silent Pre-Mutation (Verified on UB Kassel *Alchemica*):** When feeding Layer 1 HTR into a Layer 2 bilingual LLM (`EN` + `DE`), **never** replace diplomatic Layer 1 with auto-mutated `layer2_reading.txt`. Instead, feed **100% untouched raw Layer 1** + per-volume `translator_hints.txt` with a domain-vocabulary safeguard: on Kassel *Alchemica*, `postcorr v1.0` nailed Latin/German alchemical slips (`oqua → aqua`, `olcum → oleum`, `igue/ignc → igne`, `auru → aurum`, `sliessen → fliessen`, `anch → auch`, `Dni → Domini`) while proposing `sieden → sie den` (*boil*) & `annoch → an noch` (*still*) because chancery lexicons under-weight lab verbs. In Hints Mode, `Gemma-4-31B` keeps every authentic domain term intact via paragraph context while gaining the full paleographic & abbreviation boost — and the pipeline streams cleanly in parallel (`scripts/run_kassel_postcorr_batch.py` + `scripts/run_kassel_alchemica_enrichment.py --watch --require-postcorr`).
6. **$O(N^2) \to O(N)$ Scaling Fix for 1,000+ Page Codices (`src/rediscover/ocr/postcorr.py`, verified `18/18` `tests/test_postcorr.py`):** Previously, `MultiLanguagePostCorrector.scan_pages_jsonl()` rebuilt the entire volume's `doc_self` lexicon on every single page *and* `HistoricalLexicon.generate_candidates()` linearly scanned every word in `doc_self` (`abs(len(dw) - lo) <= 2`) per OOV token — causing 1,000-page codices (`~12k` `doc_self` words) to stall for `>15 min`/vol while crowding out real edit-distance-1 matches in `max_candidates=90`. Fixed directly in shared `postcorr.py` (automatically inherited by every agent & campaign): (a) `build_doc_self_lexicon()` returns `_DocSelfLexicon(Counter)` with a prebuilt SymSpell delete-1 index (`del1_index`) for $O(L)$ lookup, and (b) `scan_pages_jsonl()` precomputes `doc_self_by_prof[prof]` once per volume and caches `PostCorrector` per `(prof, sec)`.

### B. 15-Pack Cross-Script Highlights ([postcorr_v0_benchmark.md](../data/eval/postcorr_v0_benchmark.md))

- **Grand 15-Pack Total:** **`+44 / -5`** (`89.8%` Tier-A precision across all 7 languages/scripts including 34%–50% CER stress tests).
- **Byzantine Greek (`GRC_ByzRen_Gold12`, `6.64%` CER, `418k` vocab):** **`100.0%` Tier-A precision (`+13 / -0`, `0.000%` harm)**, dropping WER **`33.36% → 31.79%` (`-1.56%`)** with polytonic breathings/accents preserved (`ὑπότην → ὑπό την`, `μηὄντος → μη ὄντος`).
- **Humanist Latin (`EM_Gwalther_Humanist`, `4.40%` CER, `212k` vocab):** **`100.0%` Tier-A precision (`+8 / -0`, `0.000%` harm)**, dropping WER **`14.53% → 14.18%` (`-0.35%`)** (`sempr → semper`, `pectare → pectore`, `vrba → verba`, `lange → longe`).
- **18th-c. French (`FR_CREMMA18_Clean`, `5.37%` CER):** **`100.0%` Tier-A precision (`+8 / -0`, `0.000%` harm)**, dropping WER **`22.37% → 21.90%` (`-0.47%`)** (`afsaire → affaire`, `avee → avec`, `cequi → ce qui`, `pardes → par des`), plus `21/39` Tier-B Hit@1.
- **18th-c. Italian (`IT_Episearch_18c_Hard`, `37.36%` CER):** **`100.0%` Tier-A precision (`+4 / -0`, `0.000%` harm)**, dropping WER **`73.29% → 72.46%` (`-0.83%`)** (`delt → dell`, `dallo → dalla`, `soro → sono`, `nou → non`).
- **German Kurrent / Kanzlei (`69k–74k` disjoint vocab):** `DE_Dresden_Kurrent` (`+2/-0`, `100%`, `-0.30%` WER), `DE_Kurrent_Gold12` (`+1/-0`, `100%`, `-0.09%` WER), `DE_BBAW_Kanzlei_Clean` (`0` harm), `DE_BBAW_Waterdamaged` (`0` harm), `DE_ICFHR2016_Kanzlei` (`0` harm).
- **Semitic Stress Tests (`41%–50%` CER):** `HE_Genizah_Gold20_Hard` (`+1/-0`, `100%` prec — caught `יאנא → ואנא` on `49.9%` CER Genizah!), `AR_Agapet_Hard` (`+5/-2`, `71.4%` prec, `-0.13%` WER — `الكتات → الكتاب`, `نفسير → تفسير`, `مثلهذا → مثل هذا`, `ميها → منها`, `وتجب → ويجب`), `GRC_Palatine_10c` (`0` harm).

### C. Live Real-Manuscript Layer 2 Pilots (`data/eval/postcorr_pilots/`)

- **`Wellcome_MS_Arabic_9_Aminiyya.ocr.json` (`172 pp.`, `4,604` lines, `32,958` tokens, `100%` live `OcrChar.confidence`, `27.1s`):** `10` Tier-A + `24` Tier-B fixes + `8` search alias terms + `translator_hints.txt`; rescued core hospital-formulary terms (`المارستا نيه / المارستانه / المازستانيه / المارسياني → المارستانيه` *al-māristāniyya*, `التعال → السعال` "cough", `نابس → يابس` "dry", `ويستعل / ويسعمل → ويستعمل` "is used", `ازبعه → اربعه` "four", `فيقوته → في قوته` "in its potency") with **zero** rare hospital drugs corrupted.
- **`Wellcome_MS_Arabic_426_Imtihan.ocr.json` (`66 pp.`, `1,274` lines, `9,197` tokens, `5.0s`):** Clean Arabic medical fixes (`التول → البول` *al-bawl* "urine", `العصو → العضو` *al-ʿuḍw* "organ", `المطركثير → المطر كثير`, `انخلا → ان خلا`).
- **`0850StGallen.CarolingianMedicalReceptaria.ocr.json` (`9 pp.`, `272` lines, `2,567` tokens, `2.3s`):** Cleanly separated **`17` scribal abbreviations** (`quide → quidem`, `eoru → eorum`, `+m` nasal macrons) into `action="abbrev"` (`<abbr>/<expan>`) while keeping `danguine → sanguine` (`action="sub"`) and `sictamen → sic tamen` (`action="split"`).
- **`0500CairoGenizah.UntranscribedJudaeoArabicMedicalOCR.ocr.json` (`14 pp.`, `500` lines, `2,935` tokens, `1.65s`):** Caught `כלבית → כל בית` (`p=0.99`), `הדותא → שהדותא`, `אאחד → אלאחד`.
- **`fuggerzeitungen_cod8949_full/pages_ocr.jsonl` (`40 pp.`, `1,633` lines, `23,125` tokens, `--auto-route-lang`, `29.8s`):** Automatically routed across **4 languages** (`italian: 24, german: 7, latin: 6, french: 3`, `305k` combined vocab), eliminated the earlier French `ont` false edit, and produced **`61` Tier-A fixes** across all 4 languages (`pent → peut`, `estet → est et`, `caslello → castello`, `matrimono → matrimonio`, `mandalo → mandato`, `crano → erano`, `dellequali → delle quali`, `chehanno → che hanno`, `essend osi → essendosi`, `en trati → entrati`, `came ra → camera`, `fuer → für`).

### D. CLI Usage, OCR Studio UI & Future Extensions

```powershell
# Run held-out 15-pack benchmark + 7-variant ablation study
.venv\Scripts\python.exe scripts/eval_postcorr_v0.py --ablate

# Single-language .ocr.json with live char confidences (+ optional closed-set Lemonade tie-breaker)
.venv\Scripts\python.exe scripts/run_postcorr_layer2.py `
  --input data/ocr/Wellcome_MS_Arabic_9_Aminiyya.ocr.json `
  --script arabic --language "Classical Arabic" `
  --confusion data/eval/postcorr_confusions/ar_agapet_hard.json `
  --out data/eval/postcorr_pilots/wellcome_ms9

# Multilingual archival campaign with per-page auto-routing + optional --tiebreak
.venv\Scripts\python.exe scripts/run_postcorr_layer2.py `
  --input data/exports/fuggerzeitungen_cod8949_full/pages_ocr.jsonl `
  --script german --auto-route-lang --max-pages 40 `
  --out data/eval/postcorr_pilots/fugger_cod8949_multilang
```

- **OCR Studio (`:8090` → `🩹 Layer 2 Post-OCR` tab):** Browse all pilot bundles, trigger on-demand Layer 2 scans, inspect the HTR Failure Radar, view cropped handwriting thumbnails (`bbox`), download TEI `<choice>` / JSONL / translator hints / search aliases, and click `✓ Accept` / `✗ Reject` to log **`human_verified: true`** feedback into `data/curation/postcorr_reviews.jsonl` (updating `human_verified_<profile>.json` strictly on human-verified reviews).
- **Next-Wave `v1.1` Opportunities:** Wire `OcrChar.alts` emission directly into future Kraken inference runs (outside active training boundaries), expand open DTA/ENHG & Middle Dutch wordlists, and run live `--tiebreak` VLM benchmarks on Lemonade once online.

---

## 6. Standardized Layer 2 Publication Format (`postcorr_l2_v1`)

To guarantee that **every agent, script, and archival campaign emits the exact same Layer 2 patched & standoff format** for Zenodo (`v2.0`) and Hugging Face (`config: layer2_postcorr`), **all** Layer 2 post-OCR outputs MUST be written via the single shared exporter **`write_postcorr_bundle(..., public_safe=True)`** in [`src/rediscover/ocr/postcorr_bridge.py`](../src/rediscover/ocr/postcorr_bridge.py) (used by both `scripts/run_postcorr_layer2.py --public-safe` and multi-volume watchers like `scripts/run_kassel_postcorr_batch.py`).

### A. Mandatory Per-Volume / Per-Document 9-File Bundle (`volumes/<record_id>/`)

| File | Role | Mandatory Schema & Invariants |
|---|---|---|
| **`manifest.json`** | Atomic bundle manifest & provenance (written strictly last) | `schema_version: "postcorr_l2_v1"`, `postcorr_engine: "v1.0"`, `record_id`, `title`, `input` (basename only when `public_safe=true`), `layer1_source_sha256`, `public_safe: true`, `profile`, `language`, `model_id`, `human_verified: false`, `tier_a_count`, `tier_b_count`, `abbrev_count`, `translator_hint_count`, `search_alias_terms`, `pages_patched_rows`, `files[]`, `created_at_utc`. |
| **`postcorr_spans.jsonl`** | Canonical standoff diff log (Tier A + Tier B; zero `abstain`) | `schema_version`, `postcorr_engine`, `record_id`, `page_num`, `line_idx`, `token_start`, `token_end`, `original`, `best_text`, `action` (`sub\|merge\|split\|gap\|abbrev`), `tier` (`auto_high\|auto_high_ai_verified\|proposed`), `probability`, `margin`, `candidates[]`, `profile`, `routed_profile`, `language`, `model_id`, `mean_char_conf`, `bbox`, `tiebreaker_*`, `human_verified: false`. **`page_image_path` MUST be `""` when `public_safe=true` (zero local Windows/Linux paths!).** |
| **`layer2_reading.txt`** | Full-volume Tier-A (+ AI-verified) patched reading view | Patched **strictly** with `tier in {"auto_high", "auto_high_ai_verified"}` and `action != "abbrev"` (preserves scribal abbreviations and untouched lines; Layer 1 diplomatic file never overwritten). |
| **`layer2_pages_patched.jsonl`** | Per-page aligned Layer 1 ↔ Layer 2 patched witness JSONL | One row per non-blank page: `schema_version`, `postcorr_engine`, `record_id`, `page_1based`, `canvas_id`, `viewer_url`, `routed_profile`, `text_diplomatic` (untouched Layer 1), `text_patched` (Tier-A patched Layer 2), `n_patches_applied`, `n_proposed_tier_b`, `n_abbrev_detected`, `human_verified: false`. |
| **`layer2_choice.tei.xml`** | TEI P5 `<choice>` standoff edition (`xmlns="http://www.tei-c.org/ns/1.0"`) | `<choice><sic>…</sic><corr cert="…" resp="#rediscover_postcorr_v10" type="…">…</corr></choice>` for OCR fixes and `<choice><abbr>…</abbr><expan cert="…" resp="#rediscover_postcorr_v10">…</expan></choice>` for scribal abbreviations. |
| **`translator_hints.txt`** | Diplomatic-safe reading hints for Layer 2 `EN`/`DE` LLM prompts | Compact ranked bullets (`- \`orig\` -> \`best\` (likely OCR fix, p=… | abbrev)`) injected into LLM system prompts alongside **untouched raw Layer 1** (Hints Mode). |
| **`search_aliases.json`** | Dual-index Explorer search alias map | Maps normalized Layer 2 corrected tokens → Layer 1 diplomatic surface tokens (`diplomatic`, `corrected`, `action`, `tier`, `probability`, `page_num`, `line_idx`, `bbox`, `human_verified: false`). |
| **`confusion_radar.json`** | Machine-readable diagnostic HTR failure radar | Full summary metadata + `confusion_radar: [{op, count}]` (top 25 edit ops). |
| **`POSTCORR_REPORT.md`** | Human-readable QA & triage report | Profile/language split, Tier-A/Tier-B totals, top 15 HTR edit ops, and sample Tier-A/Tier-B tables. |

### B. Multi-Volume Archival Release Layout (Zenodo `v2.0` + Hugging Face Layer 2 Repo)

Multi-volume post-OCR rollups MUST be generated via the single shared exporter **`write_corpus_postcorr_rollup(out_root, slug="<slug>", public_safe=True)`** in [`src/rediscover/ocr/postcorr_bridge.py`](../src/rediscover/ocr/postcorr_bridge.py) and hosted strictly inside the **Layer 2 Enrichment Hugging Face repo (`frohrweck/<slug>-enrichment`, under `layer2_postcorr/`)** so Layer 1 (`frohrweck/<slug>-htr`) stays 100% pure diplomatic text:

```text
layer2_postcorr/
├── manifest.json                         # Corpus-wide postcorr_l2_v1 index, totals & hf_configs_yaml
├── CORPUS_CONFUSION_RADAR.json           # Aggregated corpus-wide HTR edit-op & Tier-A pair radar
├── data/<slug>_pages_patched.parquet     # Unified zstd Parquet of per-page diplomatic vs. patched text
├── data/<slug>_postcorr_spans.parquet    # Unified zstd Parquet of all standoff spans
└── volumes/<record_id>/                  # Exact 9-file canonical bundle above (zero local paths!)
```

- **Canonical Flat Parquet Schemas (emitted automatically by `write_corpus_postcorr_rollup()`):**
  - **`<slug>_pages_patched.parquet`:** `schema_version`, `postcorr_engine`, `record_id`, `page_1based`, `canvas_id`, `viewer_url`, `routed_profile`, `n_patches_applied`, `n_proposed_tier_b`, `n_abbrev_detected`, `human_verified`, `text_diplomatic`, `text_patched`.
  - **`<slug>_postcorr_spans.parquet`:** `schema_version`, `postcorr_engine`, `record_id`, `page_num`, `line_idx`, `token_start`, `token_end`, `original`, `best_text`, `action`, `tier`, `probability`, `margin`, `profile`, `routed_profile`, `language`, `model_id`, `top_ops`, `human_verified`.
- **Mandatory Hugging Face Dataset Card YAML (`configs:` — TWO Separate Configs!):**
  - **CRITICAL:** Never point a single HF config at `layer2_postcorr/data/*.parquet` — the pages and spans Parquets have different schemas and will break the HF Dataset Viewer (`config-info` failure). Every Layer 2 `README.md` MUST declare explicit `configs:` entries so the HF Viewer stays 100% green across all splits:
  ```yaml
  configs:
    - config_name: default
      data_files:
        - split: train
          path: data/<slug>_enrichment_v1.parquet
    - config_name: layer2_postcorr_pages
      data_files:
        - split: train
          path: layer2_postcorr/data/<slug>_pages_patched.parquet
    - config_name: layer2_postcorr_spans
      data_files:
        - split: train
          path: layer2_postcorr/data/<slug>_postcorr_spans.parquet
  ```
- **Hard Release Assertions (Mandatory Before Publishing — enforced by `assert_postcorr_public_safe()`):** `manifest["schema_version"] == "postcorr_l2_v1"`, `manifest["public_safe"] == True`, `human_verified == False` on every unverified machine row, `0` leaked local filesystem paths (`C:\`, `C:/Users`, `/home/`, `/mnt/`, `local_path`) or personal emails, and `layer1_source_sha256` matches the published Layer 1 `pages_ocr.jsonl` witness.

