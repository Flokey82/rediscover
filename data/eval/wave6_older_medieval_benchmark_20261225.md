# Wave 6 Older & Medieval Manuscripts CPU Benchmark (`2026-12-25`)

> **Scope:** 5 diverse **8th–16th century** public-domain manuscripts from the **Wellcome Collection (`PDM 1.0`)** and **Basel UB / e-codices (`CC0-1.0`)** — spanning 15c Gothic cursive Latin medical recipes, 15c–16c Renaissance Greek medical treatise (Rufus of Ephesus), 15c–16c Sephardic/Oriental semi-cursive Hebrew medical philosophy (quoting Ibn Sīnā), a Classical Arabic pharmacopoeia bifolium with **red & green ink** headings (quoting Ibn al-Tilmīdh), and an **8th-century Anglo-Saxon Insular Minuscule** codex (Isidore of Seville, *De natura rerum*).
> **Execution Mode:** Strictly **CPU-only** (`seg_device="cpu"`, `rec_device="cpu"`, `OMP_NUM_THREADS=6`, `blla_wave7_commercial`, zero GPU) alongside active concurrent ROCm training.
> **Raw Data:** [`data/scans/diverse_stress_wave6_older/wave6_benchmark_cpu.json`](../scans/diverse_stress_wave6_older/wave6_benchmark_cpu.json)

---

## 1. End-to-End Scorecard (Router v3 + CPU OCR)

- **Script-Family Accuracy:** **5 / 5 (`100.0%`)**
- **Exact Route Top-1 Accuracy:** **4 / 5 (`80.0%`)** (only miss: polychrome red/green Arabic *Naskh* routed to `arabic_maghrebi` at `0.95` — still Arabic family!)
- **Combined Unseen Wild Router v3 Top-1 Across All 6 Waves (42 scans):** **`33 / 42` (`78.6%`)** exact route, **`39 / 42` (`92.9%`)** script-family!

| # | Document (`License`) | Century & Script | Router v3 Prediction | Hit? | Specialist OCR (CPU) | `ppocrv6_multilingual` (CPU) | Real Quality Winner |
|---|---|---|---|---|---|---|---|
| 1 | **Wellcome MS 550** (*Miscellanea Medica XXIV*, `PDM 1.0`) | 15c Gothic cursive Latin medical recipes w/ red rubrics & manicule | `latin_medieval (0.69)` | **HIT** | `latin_catmus`: `26L`, `0.928`, `12.7s` | `26L`, `0.876`, `19.6s` | **Tie** (`latin_catmus` 1.5× faster & crisper abbreviations; `ppocrv6` slightly cleaner on `dentis leonis` / `scabiem`) |
| 2 | **Wellcome MS.MSL.109** (Rufus of Ephesus, `PDM 1.0`) | 15c–16c Renaissance cursive Greek medical codex | `greek_byzantine (0.51)` | **HIT** | `greek_byz_ren_ft`: `30L`, `0.775`, `7.8s` | `30L`, `0.674`, `22.3s` | **`ppocrv6_multilingual`** on Greek medical terms (*Rufus*, *mandrake*, *ischuria*), **but** code-switches to Latin on 2 cursive lines → **needs GPU-9 Greek-only `PP-OCRv6`** |
| 3 | **Wellcome MS Hebrew A12** (Commentary on Ibn Sīnā's *Canon*, `PDM 1.0`) | 15c–16c Sephardic/Oriental semi-cursive Hebrew | `hebrew_genizah (0.61)` | **HIT** | `hebrew_genizah_ft`: `40L`, `0.802`, `8.7s` | `40L`, **`0.934`**, `34.5s` | **`ppocrv6_multilingual` (landslide!)** — crystal-clear Hebrew medical & astrological humors |
| 4 | **Wellcome MS Arabic 431** (Pharmacopoeia quoting *Ibn al-Tilmīdh*, `PDM 1.0`) | Classical Arabic *Naskh* bifolium w/ **red & green** headings | `arabic_maghrebi (0.95)` | Family hit | `arabic_doc_ft`: `38L`, `0.890`, `11.9s`<br>`arabic_muharaf`: `38L`, `0.918`, `11.7s` | `38L`, `0.907`, `26.3s` | **`ppocrv6_multilingual`** (again beats overconfident `arabic_muharaf` `0.918`!) + **`blla_wave7` cleanly detected green & red headings inline** |
| 5 | **Basel UB F III 15a** (Isidore, *De natura rerum*, `CC0-1.0`) | **8th-century** Anglo-Saxon Insular Minuscule w/ zoomorphic initials | `latin_medieval (0.69)` | **HIT** | `latin_catmus`: `27L`, **`0.924`**, `6.7s` | `27L`, `0.912`, `21.1s` | **`latin_catmus`** (3.2× faster, zero stray Arabic glyph `م`); both ~80–85% readable on 1,250-year-old Insular hand! |

---

## 2. Historical Highlights Decoded (With Romanization & Plain-English Glosses)

> *Per `AGENTS.md`: primary OCR evidence is kept separate from AI philological glosses (`human_verified: false`).*

### 1. Wellcome MS 550 (*Miscellanea Medica XXIV*, 15c Latin)
- **OCR (`latin_catmus` + `ppocrv6`):** *"Contra scabiem: nota pro illis qui paciuntur post egritudinem propter debilitatem digestionis & immundiciam sanguinis: resolue in colatura furfuris ... de medulla cassie fistule ... quia relaxat molliendo egestionem & tenet hominem laxum & sanguinem mundificat"*
- **English gloss:** A 15th-century prescription for skin eruptions (*scabies*) occurring after illness due to weak digestion and impure blood — dissolving *Cassia fistula* pulp in strained bran-water to loosen bowel movement and purify the blood — followed by a compound herbal salve of henbane, violet, plantain, nightshade, burdock, mallow, dandelion (*dentis leonis*), lettuce, poplar, willow, and elderberry leaves cooked with olive oil, frankincense, wax, and turpentine.

### 2. Wellcome MS.MSL.109 (15c–16c Renaissance Greek — Rufus of Ephesus)
- **OCR (`ppocrv6_multilingual`):**
  - `ἐγὼ δὲ φησιν ὁ ῥοῦφος δῆλον ὅτι σφοδροτέρων ὄντων...` (*egō de phēsin ho Rhouphos dēlon hoti sphodroterōn ontōn...*) — **"And I, says Rufus [of Ephesus], clearly when [the pains] are more severe..."** *(old VGSL `greek_byz_ren_ft` garbled Rufus's name as `ἱῥιδρις` despite higher reported confidence `0.775` vs `0.674`!)*
  - `μανδραγόρου χυλὸν βραχύ` (*mandragorou chylon brachy*) — **"a little mandrake juice"**
  - `ὑδρελαίου θερμοῦ ἢ ἀλεύρου θέρμων` (*hydrelaiou thermou ē aleurou thermōn*) — **"warm oil-and-water or lupin flour"**
  - `ἰσχουρίαν κίνδυνος ἐξ ἀνάγκης` (*ischourian kindynos ex anankēs*) — **"danger of urinary retention of necessity"** *(matching Rufus's treatise On Diseases of the Kidneys and Bladder)*.

### 3. Wellcome MS Hebrew A12 (15c–16c Sephardic Semi-Cursive Hebrew — Commentary on Ibn Sīnā)
- **OCR (`ppocrv6_multilingual`, `0.934`):**
  - `ולזה כשאב"ס אמר שהאדומה תחייב השלישית הבין השלישית המפסקת והשלישית הדבקה` (*ve-la-zeh ke-she-Ibn Sīnā amar she-ha-adummah teḥayyev ha-shelishit, hevin ha-shelishit ha-mafseqet ve-ha-shelishit ha-deveqah*) — **"And therefore when Ibn Sīnā [Avicenna, `אב"ס`] said yellow bile causes tertian fever, he meant both intermittent and continuous tertian fever."**
  - `למה האדומה תתנועע משלישי לשלישי והשחורה מרביעי לרביעי והלבנה בכל יום` (*lamah ha-adummah titnoʿeaʿ mi-shelishi li-shelishi, ve-ha-sheḥorah mi-reviʿi li-reviʿi, ve-ha-levanah be-khol yom*) — **"Why yellow bile cycles every 3rd day [tertian], black bile every 4th day [quartan], and phlegm every day [quotidian]."**
  - `ביחסם הדם לצדק והאדומה למאדים והלבנה לירח והשחורה אל שבתאי` (*be-yaḥasam ha-dam le-Tsedeq, ve-ha-adummah le-Maʾadim, ve-ha-levanah la-Yareaḥ, ve-ha-sheḥorah el Shabbetai*) — **"Assigning blood to Jupiter, yellow bile to Mars, phlegm to the Moon, and black bile to Saturn."**

### 4. Wellcome MS Arabic 431 (Classical Arabic Pharmacopoeia — Ibn al-Tilmīdh & *al-Irshād*)
- **OCR (`ppocrv6_multilingual`, `0.907` — including green & red rubricated headings!):**
  - Green/red headings detected cleanly: `مطبوخ الافسنتين من الارشاد` (*maṭbūkh al-afsantīn min al-Irshād* — **"Decoction of Wormwood from *al-Irshād*"**), `صفة اتخاذ ماء الهندباء الرطبة عن ابن التلميذ` (*ṣifat ittikhādh māʾ al-hindabāʾ al-raṭbah ʿan Ibn al-Tilmīdh* — **"Preparation of fresh chicory/endive water, according to Ibn al-Tilmīdh"**).
  - **Regional Dialect Synonymy for Watermelon:** `صورة اتخاذ ماء البطيخ الهندي وهو الرقي وهو الفلسطيني وهو عند اهل مصر الاخضر وعند الشاميين الجبس وعند المغاربة الدلاع عن ابن التلميذ` (*ṣūrat ittikhādh māʾ al-biṭṭīkh al-hindī, wa-huwa al-raqqī, wa-huwa al-filasṭīnī, wa-huwa ʿinda ahl Miṣr al-akhḍar, wa-ʿinda al-Shāmiyyīn al-jabbas, wa-ʿinda al-Maghāribah al-dullāʿ, ʿan Ibn al-Tilmīdh*) — **"Preparation of Indian watermelon juice — called *al-raqqī* [Iraq], *al-filasṭīnī* [Palestinian], *al-akhḍar* in Egypt, *al-jabbas* in Syria/Levant, and *al-dullāʿ* in the Maghreb — according to Ibn al-Tilmīdh: choose one of moderate size, ripe, cut in half, score the flesh with a knife until its juice runs out, and take 50 *dirhams* to half a *raṭl* with cooling syrups like pomegranate syrup."**

### 5. Basel UB F III 15a (8th-Century Anglo-Saxon Insular Minuscule, `CC0-1.0`)
- **OCR (`latin_catmus` `0.924` + `ppocrv6` `0.912`):** Isidore of Seville, *De natura rerum* ch. 28 (*De nocte* — *"On Night"*) and ch. 29 (*De tonitruo* — *"On Thunder"*): *"Omne enim umbram corpus facit, et naturaliter umbra corpori adheret; ideo etiam pictores umbras corporum priusquam pinxerint nituntur exprimere idque artis esse asserunt"* (**"For every body casts a shadow, and by nature a shadow clings to a body; therefore even painters strive to depict the shadows of bodies before painting them, and affirm that this belongs to art."**).

---

## 3. Concrete Engineering & GPU Retraining Takeaways

1. **New GPU Queue Item — `GPU-9: greek_byz_ren_ppocrv6_ft v1`:**
   - On Renaissance cursive medical Greek (`MS.MSL.109`), stock `ppocrv6_multilingual` decoded real Greek names & pharmacopoeia (*Rufus*, *mandrake*, *lupin*, *ischuria*) that overconfident VGSL `greek_byz_ren_ft` (`0.775`) mangled, **but** unconstrained `ppocrv6_multilingual` code-switched into Latin letters (`s nπa ś cs υ plos`) on 2 heavily ligatured lines.
   - Training a **Greek-only pruned-codec `PP-OCRv6`** (`greek_byz_ren_ppocrv6_ft`) combines `PP-OCRv6`'s cursive Greek accuracy with **zero Latin-script hallucination**.
2. **Validates `GPU-4 (arabic_naskh_ppocrv6_ft)` & Frontier Hebrew `PP-OCRv6`:**
   - For the 2nd straight Wellcome Arabic codex (`MS Arabic 464` in Wave 3 + `MS Arabic 431` here), `ppocrv6_multilingual` beat overconfident VGSL `arabic_muharaf` (`0.918`).
   - On `MS Hebrew A12`, `ppocrv6_multilingual` (`0.934`) crushed old VGSL `hebrew_genizah_ft` (`0.802`) — confirming the exact value of the concurrent ROCm session's Hebrew `PP-OCRv6` training, and giving us a `PDM 1.0` held-out Sephardic semi-cursive medical eval folio!
3. **8th-Century Anglo-Saxon Insular Palaeographic Gaps Logged:**
   - Systematic Insular errors across both `latin_catmus` and `ppocrv6_multilingual`: tall/ligatured Insular `e` → `b/h/o`, flat-topped Insular `g` → `z` (`fragore → Efrazore`, `generantur → zenerantur`), and dropped zoomorphic display initials (`[A]mbrosius`, `[T]onitrua`).
4. **Polychrome Green/Red Ink & Soft-Cradle Bifolium Notes:**
   - `blla_wave7_commercial` segmented **both** facing pages and detected **green & red** Arabic recipe headings inline without fusing left and right pages!
   - `detect_bifolium_gutter` missed `wellcome_med_ara_b20297014` (`aspect=1.66`, `crossing_row_frac=0.036`, `valley_ratio=0.231`, `crease_ratio=1.35`) because the Wellcome book cradle produces a soft, low-contrast gutter shadow (`< 1.55` crease ratio); worth tracking for soft-cradle bifolia (while keeping strict zero-false-positive precision on single degraded leaves).
5. **High-Value Public-Domain Wellcome Manuscript Collections Discovered (`PDM 1.0`):**
   - Wellcome hosts hundreds of fully digitized `PDM 1.0` medieval medical & pharmaceutical codices in **Arabic** (*Ibn al-Tilmīdh*, *Ibn Sīnā*, *al-Rāzī*), **Hebrew** (Sephardic/Oriental commentaries on Avicenna & Galen), **Greek** (Rufus, Hippocrates, Galen), and **Latin/Middle English** (John of Arderne, *Miscellanea Medica*) — ideal open-access targets for Rediscover's multi-script medical & historical recipe extraction pipeline!
