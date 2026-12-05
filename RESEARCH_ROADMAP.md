# Rediscover — Scientific Research Roadmap & Discovery Log

> **Purpose:** While [PROJECT.md](PROJECT.md) tracks software architecture and engineering phases, and [OCR_ROADMAP.md](OCR_ROADMAP.md) tracks our global untranscribed manuscript corpora, stratified OCR evaluation matrix, and fine-tuning strategy, **this document is our living scientific research notebook**: what corpora are only partially sampled, which concrete historical questions we are investigating, what counts as a publishable scientific result, and our running log of verified discoveries & wins.

---

## 1. Current Corpus Coverage Audit (What We Have vs. What’s Still Untouched)

| Source / Tradition | Currently Ingested in `rediscover.db` | Still Untouched in Upstream Source | Highest-Signal Next Addition |
|---|---|---|---|
| **OpenITI Arabic Medicine, Botany, Cookbooks & Material Culture** | **137 works** (130 `openiti` + 7 `cookbook_dietetics`, **9.05M tokens** — includes al-Zahrāwī, Ḥunayn's translation catalog, 6 Silk Road/Mediterranean geographers, *Ḥisba* market manuals, veterinary/falconry, scribal inks & optics) | External medieval cookbooks not digitized in OpenITI | External medieval cookbooks via QDL/BL IIIF (*al-Baghdādī*, *Ibn al-‘Adīm*, *Ibn Razīn*) |
| **Cairo Genizah (`genizah_pgp`)** | **538 clean fragments** (147.8k tokens — 550 leaked English/French PGP translations purged; Hebrew/Aramaic legal code-switching isolated into `hebrew_known`) | Additional non-medical India-trade spice/commodity letters in PGP | Expand into India-trade spice letters or CUDL IIIF un-transcribed fragments |
| **Wellcome / QDL / PGP Manuscript Scans (`ocr`)** | **4 OCR docs** (`Wellcome MS Arabic 9` + PGP scans, 1,350 tokens; automated OpenCV preprocessing + PGP CER/Rasm-CER benchmark live) | **~1,000+ unedited** Arabic, Persian, Ottoman & Latin medical MSS | Full-codex OCR (50–100 folios) on 1 unedited Wellcome/QDL medical or culinary codex |
| **Ancient & Late Antique / Byzantine Greek (`First1KGreek`)** | **75 works** (65 `first1kgreek` + **7 `byzantine_greek` 350–530 CE** + 3 `cookbook_dietetics` — **1.83M tokens**: Dioscorides, 45 Galen, Theophrastus, Hippocrates, Cassius Iatrosophista, Adamantius, Ps.-Alexander *De Febribus*, Ps.-Hippocrates Lapidary, John Philoponus) | **Oribasius**, **Aëtius of Amida**, **Paul of Aegina**, **Alexander of Tralles** (CMG hosts page scans, not open TEI-XML) + Byzantine *Geoponica* | OCR CMG Byzantine editions or ingest open *Geoponica* |
| **Greco-Egyptian Medical Papyri (`papyri/idp.data` DCLP)** | **227 medical papyri** (**300 BCE–649 CE**, 41.1k tokens — **77** right in the 3rd–8th c. CE bridge; EpiDoc inline parser live) | Documentary prescriptions in `DDbDP` (beyond literary `DCLP`) | Expand into `DDbDP` documentary druggist receipts & orders |
| **Classical, Late Antique & Medieval Latin (`latin_medieval`)** | **43 works** (**799.5k tokens**, 160 BCE–1556 CE — Cato, Varro ×3, Vitruvius ×7, Celsus, Columella ×2, Pliny XII–XXXVII, Apicius, **Palladius** ×2 (450 CE), Anthimus, Isidore ×8, Walafrid Strabo, **Hrabanus Maurus** ×6 (844 CE), Macer Floridus, **Albertus Magnus** (1260 CE), **Agricola *De Re Metallica*** I–XII (1556 CE)) | **Marcellus Empiricus**, **Scribonius Largus**, **Pseudo-Apuleius (*Herbarium*)**, **Hildegard *Physica***, **Salernitan *Circa Instans* / *Antidotarium Nicolai*** | Add **Salernitan *receptaria*** & Toledo Arabic→Latin translations |
| **Digital Syriac Corpus** | **80 works** (941k tokens — etymon bridge) | ~150+ remaining TEI works + **Budge's *Syriac Book of Medicines*** (public domain) | Ingest the ***Syriac Book of Medicines*** as a primary witness bridge |
| **Official Dictionary Sync & Human Verification** | **Arabic:** **1.92M forms** (*Lisān al-ʿArab* + *al-Qāmūs* + *al-Mukhaṣṣaṣ* + *al-Ṣiḥāḥ* + *Kitāb al-ʿAyn* + Dozy + Wiktionary + `simplemma['ar']` + `qalsadi` → `20,656` attested, `1,671` Dozy-only, `439` Heb/Aram, **`1,622` clean unattested**)<br>**Greek:** **LSJ (27 vols) + Kaikki (869k) + Perseus Morpheus (803k)** → `39,330` attested (**97.6%**), **`803` unattested**, `157` unrec. variants<br>**Latin:** **Lewis & Short + Kaikki (1.04M) + `simplemma['la']` (1.29M)** → `29,900` attested (**98.3%**), **`466` unattested**, `60` unrec. variants | **Arabic dossiers:** `213` (`16` mysteries)<br>**Greek dossiers:** `38` (`0` mysteries)<br>**Latin dossiers:** `0` (`0` mysteries)<br>**`human_verified`:** still needs Rapid Triage sprint | **Immediate win:** Queue top clean Greek & Latin unmatched clusters for Lemonade, rapid-triage 50–100 leads, & publish FAIR v0.3! |

---

## 2. Structured Research Campaigns (Goals, Hypotheses & Deliverables)

### Campaign 1 — "The Unlexicalized Lexicon" *(Immediate — Zero New Downloads Needed)*
* **Research Question:** Among the `3,947` Arabic, `6,263` Greek, and `549` Latin clusters absent from official dictionaries, which are **genuinely unrecorded drugs, regional synonyms, or scribal variants** vs. inflections, editorial artifacts, or Persian/Syriac/Berber loanwords?
* **Method:**
  1. Spend 20–30 minutes in the **Rapid Triage** tab (`1/2/3/4/S` keys) on `arabic_premodern`, `greek_ancient`, and `latin_medieval` to establish real **Gold-Standard Precision & OCR-Noise benchmarks**.
  2. Run **Mission Control → Autonomous Researcher** on the top unattested multi-variant clusters in each of the 3 languages.
  3. Use inline **`✓ Verify / Edit`** (`human_verified = true`) on the 25–50 strongest discoveries and group them into named **Research Collections** (e.g., *Unrecorded Plant Names*, *Cross-Cultural Loanwords*, *Genizah-Only Drugs*).
* **Target Deliverable:** **FAIR Release Bundle v0.2** (`rediscover export` + `rediscover publish-site`) with real human-verified precision metrics, ready to share on GitHub Pages / Zenodo.

### Campaign 2 — "Everyday Clinics vs. Elite Encyclopedias" *(Expand Partially-Sampled Practice Corpora)*
* **Research Question:** How closely did real-world doctors and druggists follow elite treatises (Galen, Dioscorides, Ibn Sīnā, Pliny), and what substances appear in everyday prescriptions & cookbooks that formal encyclopedias ignore?
* **Datasets to Expand Next:**
  1. **Cairo Genizah (PGP):** Expand from 250 → **1,000+ medical/prescription/spice-trade fragments**.
  2. **Papyri.info (`papyri/idp.data` DCLP):** Expand from 1 → **150+ Greco-Egyptian medical papyri** (our EpiDoc parser + iotacism keyer is already live!).
  3. **Medieval Latin *Receptaria*:** Add *Marcellus Empiricus*, *Herbarium Pseudo-Apuleii*, and Cambridge *Curious Cures* / St. Gallen IIFF samples.
* **Target Deliverable:** Quantitative comparison of **Prescribed vs. Encylopedic Materia Medica** across 1st–13th c. Egypt and Europe (via the **Dataset Bridges** & **Pharmacology Matrix** tabs).

### Campaign 3 — "The Translation Funnel" *(Close the Missing Linguistic Links)*
* **Research Question:** How did pharmacological knowledge mutate as it passed from Greek → Byzantine → Syriac → Persian/Arabic → Hebrew/Latin — and can 2nd-order recipe-guild projection automatically identify **non-cognate translations** across languages?
* **Datasets & Capabilities to Add:**
  1. **Explicit Multilingual Synonym Miner** *(zero new downloads!)*: Mine `"called in Persian / Berber / Greek / Syriac / Coptic / Romance..."` statements already sitting inside Ibn al-Bayṭār, al-Rāzī, Ibn Sīnā, Dioscorides, and Pliny.
  2. **Byzantine Greek Bridge (`First1KGreek`):** Add **Oribasius**, **Paul of Aegina**, **Aetius of Amida**, and **Alexander of Tralles**.
  3. **Classical Persian (`persian_premodern`):** Add *Kitāb al-Abniya* (975 CE) and *Zakhīra-yi Khwārazmshāhī* — immediately explaining hundreds of currently "unattested" Arabic terms of Persian/Sanskrit origin.
  4. **Jewish / Hebrew Medical Bridge (`hebrew_medieval`):** Maimonides' *Glossary of Drug Names*, *Asaph ha-Rofe*, and *Sefer ha-Shimmush*.
* **Target Deliverable:** Validated **Multilingual Historical Drug Synonym Graph** linking 5+ scripts with chronological First-Mention curves.
* **Potential Exploratory Add-On (`BERTopic`):** Run multilingual passage-level topic modeling (`Qwen3-Embedding-8B` + UMAP/HDBSCAN/c-TF-IDF) across Greek, Arabic, and Latin passages to discover cross-lingual recipe/ailment themes, unsupervised *Topics Over Time*, and topic fingerprints for unattested mystery clusters.

### Campaign 4 — "First-Ever Digital Edition of an Unedited Manuscript" *(Original Primary-Source Science)*
* **Research Question:** What rare vocabulary, marginalia, and variant recipes hide in **completely unedited** medieval manuscripts that have never been transcribed or searchable before?
* **Method:** Select 1 complete, clean, high-signal manuscript from **Wellcome Collection** or **Qatar Digital Library** (e.g., full **Wellcome MS Arabic 9** or an unedited BL/QDL medieval Arabic cookbook like *al-Wuṣla ilā al-Ḥabīb* or an Ottoman Turkish medical codex), run **WSL2 Kraken + Muharaf** locally across all folios, escalate only low-confidence/damaged lines to **Gemini Vision**, and cross-link every folio crop straight into our corpus.
* **Target Deliverable:** Openly citable diplomatic transcription + aligned word-crop dataset (`DATA_CARD.md`, `CITATION.cff`, TEI-XML).

### Campaign 5 — "Deep Antiquity: 4,000 Years of Materia Medica (1800 BCE – 1800 CE)"
* **Research Question:** Which ingredients, compound preparations, and medical metaphors survived continuously from Bronze Age Mesopotamia and Pharaonic Egypt into Medieval Islam and Europe — and can recipe-guild co-occurrence help narrow down **still-unidentified Babylonian (`Ú`) and Egyptian (*Papyrus Ebers*) plants**?
* **Datasets:**
  1. **Babylon & Assyria (`akkadian_babylonian`):** ORACC (*BabMed* / BAM, *Uruanna*, Yale Culinary Tablets) + CDLI.
  2. **Ancient Egypt & Coptic (`egyptian_coptic`):** Thesaurus Linguae Aegyptiae (*Papyrus Ebers*, *Edwin Smith*) + Coptic Scriptorium.
  3. **Anatolia, North Africa & Caucasus:** Hittite (`TLHdig`), Ottoman Turkish (Wellcome/BL IIIF), Maghrebi/Amazigh MSS, and Middle Armenian (*Amirdovlat of Amasia*'s 6-language pharmacopoeia).

### Campaign 6 — "Silk Road, Indian Ocean, Palm Leaves & Beyond: Global Niche Traditions"
* **Research Question:** How did pharmacological, alchemical, and spice-trade vocabularies flow across the **full Afro-Eurasian arc** (Mediterranean ↔ Persia ↔ Central Asian Silk Road ↔ India/Tibet ↔ Spice Islands ↔ East Africa), what hides inside barely explored **allographic ("wrong-script")** and **weird-media** transcriptions, and how do independent **New World** medical traditions compare structurally?
* **Design Rule:** Separate *writing medium* from *corpus availability* — ingest **open scholarly transcriptions/transliterations** first (even when originals are palm leaves, birch bark, bamboo slips, or lead rolls) and keep undeciphered/non-textual systems (e.g., Inca *Khipu*, Linear A, Indus script) out of scope.
* **Datasets:**
  1. **India & Tibet (`sanskrit_ayurveda`, `tibetan_sowa_rigpa`, `tamil_siddha`):** GRETIL/SARIT/DCS Sanskrit *Ayurveda*, *Nighaṇṭu* drug synonym lexicons, *Rasaśāstra* alchemy, *Pākaśāstra* cookbooks, Buddhist *Bhaiṣajyavastu* monastic medicine, and the birch-bark *Bower MS*; OpenPecha/BDRC Classical Tibetan *Sowa Rigpa* (*Gyüshi*, *Shel gong shel phreng*, *Tengyur* medical translations, Dunhuang medical scrolls — a 4-way Greco-Persian ↔ Sanskrit ↔ Chinese ↔ Himalayan nexus); transcribed Tamil Siddha palm-leaf (*ōlai chuvadi*) *paribhāṣā* drug codes.
  2. **Indian Ocean Palm Leaves (`lontar_usada`):** Romanized Balinese & Old Javanese (*Kawi*) *Usada* medical *lontar* transcriptions linking Spice Islands botany directly into our Cairo Genizah & Arabic India-trade corpus.
  3. **Silk Road Oasis Languages & Chinese Bamboo Slips (`silk_road_oasis`, `chinese_bamboo_slips`):** Transliterated **Old Uyghur**, **Khotanese (Saka)** (*Siddhasāra*, *Jīvakapustaka*), and **Sogdian** Turfan/Dunhuang medical fragments (*Digitales Turfan-Archiv* / IDP / TITUS), plus transcribed Han-dynasty medical bamboo slips (*Mawangdui*, *Wuwei*, *Laoguanshan*).
  4. **Allographic "Wrong-Script" Bridges (`allographic_bridges`):** **Garshuni** (Syriac-script Arabic/Malayalam), **Aljamiado** (Arabic-script Morisco Spanish recipes), and **West African *Ajami*** (Timbuktu Arabic-script herbalism) — extending our proven Judaeo-Arabic cross-script bridge.
  5. **Birch Bark, Lead Rolls, Horn of Africa & Mesoamerica (`birch_mandaic`, `geez_ethiopic`, `mesoamerican_herbaria`):** **Mandaic** lead rolls & incantation bowls, **Old Novgorod** birch-bark letters (`gramoty.ru`), **Ge‘ez / Ethiopian** parchment healing scrolls (*Mäṣḥafä Fäws*, *‘Ǝṣä Däbdabbe*), and **Classical Nahuatl / Colonial Yucatec Maya** (*Badianus MS*, *Florentine Codex* Book 11, *Ritual of the Bacabs*).

---

## 3. Discoveries, Verified Wins & Open Mysteries Log

> Update this section as you explore, verify glosses (`✓ Verify`), and save Research Collections!

### Verified System & Philological Wins So Far
- [x] **Cross-Manuscript *Taṣḥīf* Recovery on Live Handwriting OCR:** Running CPU **Kraken + Muharaf** on 2 unedited spreads of **Wellcome MS Arabic 9** produced dot-shifted spellings (`والبابويخ`, `البرنجاسف`, `نطولات`) that Rediscover's dotless *rasm* automatically unified into classical clusters (`Bābūnj` chamomile, `brnjāsf` mugwort, `nṭūlāt` medicinal fomentations) with zero VLM hallucination.
- [x] **Automatic Homograph Splitting via Embeddings:** `Qwen3-Embedding-8B-GGUF` coherence scoring caught the genuine *rasm* collision **`Qasṭūs`** (separating the medicinal plant *Costus* from the agronomist author *Cassianus Bassus / Qasṭūs*!).
- [x] **3-Way Practice ↔ Encyclopedia ↔ Cookbook Bridges:** Connected **250 Cairo Genizah Judaeo-Arabic prescriptions** directly into OpenITI medical encyclopedias and Arabic cookbooks via the Hebrew→Arabic *rasm* bridge (**23 live 3+ way bridges** including `aftīmūn`, `ʿaqāqīr`, `halīlaj`, `iqlīmiyā`).
- [x] **47 Live 3-Way Greek ↔ Syriac ↔ Arabic ↔ Latin Propagation Chains (100% Verified Lexicon Precision):**
  - Expanded Greek corpus to **59 works (1.55M tokens, +40 Galen treatises)** and Cairo Genizah to **538 medical fragments**, raising live 3-way bridges from 33 → **47** (138 total bridges, cached in **0.4s**).
  - Non-circular Gold-Standard Eval (`rediscover eval-xlinks` → `data/eval/xling_eval_latest.json`): **100% precision (31/31)** on `exact_hint` (22/22) & `stem_hint` (9/9), **0/5 gold negatives hit**, and clean separation of `english_pivot` candidates (`phlegma ↔ pituitae`, `strobilon ↔ pineis`, `amarakinon ↔ amaracum`) for human review.
- [x] **3,986 Explicit Multilingual Synonym Statements Harvested (`rediscover mine-synonyms`):**
  - Mined **3,653 Arabic** (`1,867` anchored to rare clusters — Greek 1,298, Persian 734, Rūmī 524, Syriac 360, Nabataean 315, Indian/Sanskrit 195, Amazigh/Berber 113, Latin 49, Romance 28, Hebrew 16, Coptic 14), **58 Greek** (Latin, Punic, Syriac, Egyptian, Cappadocian, Etruscan, Gaulish, Armenian), and **275 Latin** explicit naming statements directly from ingested treatises.
- [x] **Full 27-Volume LSJ & 2-Volume Lewis & Short + Inflection/Enclitic Filtering:** Upgraded classical dictionaries to **3.70M+ total official forms** across Arabic, Greek (all 27 Perseus LSJ volumes = 965k forms), and Latin (both L&S volumes = 1.06M forms), cutting Latin false-unattested from `549 → 212` and holding Greek unattested to `4,319` even after doubling the Greek corpus.
- [x] **Rebuild-Proof Curation Vault & Witness Alignment:** All **213 Arabic + 38 Greek Lemonade dossiers** survive full rebuilds via `data/curation/curation.db` + git-tracked `curation_export.json`; added side-by-side **Compare Witnesses** copyist-drift alignment and **Provenance Badges** across the UI.
- [x] **4th–8th c. CE Bridge Closed (DCLP Medical Papyri + Byzantine Greek + Medieval Latin + OpenITI Material Culture):**
  - Sparse-checked out `papyri/idp.data` (`DCLP/`), upgraded the EpiDoc XML parser, and ingested **227 Greco-Egyptian medical papyri (300 BCE–649 CE; 77 in the 3rd–8th c. bridge)** + **7 Late Antique/Byzantine Greek treatises (350–530 CE)** → **40** bridges now carry a live dated papyrus stop and **23** carry a live Byzantine Greek stop.
  - Added **18 clean OpenITI Material Culture, Trade, Geography, Crafts & Translation-Movement works** (al-Zahrāwī, Ḥunayn's translation catalog, 6 geographers, *Ḥisba*, veterinary, scribal inks & optics) and expanded **Latin from 27 → 43 works** (Palladius 450 CE, Hrabanus Maurus 844 CE, Albertus Magnus 1260 CE, Agricola *De Re Metallica* 1556 CE).
- [x] **Gold-Standard Lexicon Parity Across All 3 Languages (`~98%` Greek/Latin, `1.92M` Arabic):**
  - Purged **550 leaked PGP modern translations** and isolated Cairo Genizah Hebrew/Aramaic formulas (`hebrew_known`).
  - Integrated **Perseus Morpheus (`803,703` Greek inflections)** → Greek `unattested` fell `4,658 → 803` (**−82.8%**, **97.6%** matched).
  - Integrated **Lisān al-ʿArab + al-Qāmūs al-Muḥīṭ + al-Mukhaṣṣaṣ + al-Ṣiḥāḥ** from OpenITI → Arabic lexicon reached **1.92M** forms and clean `unattested` dropped to **`1,622`** (top hits are now overwhelmingly true Greek/Persian medical loanwords).
- [x] **Agentic Auto-Researcher + Skeptic Philologist Gate + OCR Preprocessing Suite:**
  - Built multi-step `AgenticResearcher` (defaulting to heavyweight `Gemma-4-31B-it-MTP-GGUF`, `T=0.15`), adversarial **Skeptic Philologist** audit, rebuild-proof `research_hypotheses` memory, disk-space guards, and full Mission Control UI + SSE tracking.
  - Built OpenCV manuscript preprocessing recipes (`red_channel`, `bg_div_red_clahe`, `sauvola_hybrid`), dual-view Gemini Vision escalation, and automated PGP ground-truth `rediscover bench-ocr` evaluation.
- [x] **True N-Way Eurasian Cross-Lingual Engine (Sanskrit + Custom Collections), Non-Medical Starter Packs & Protocol Evolution Diffs:**
  - Upgraded `cross_lingual.py` to bridge **Sanskrit Ayurveda** (`30` works, `978` dossiers) and any `custom_*` collection alongside Greek, Syriac, Arabic/Genizah, and Latin — immediately surfacing **10 live 4-way (Sanskrit+Greek+Arabic+Latin) bridges**, **83 Silk-Road & custom N-way bridges** (e.g., *triphalā ↔ iṭrīfal*, *harītakī ↔ halīlaj*, *manaḥśilā ↔ sandaraca*, *nīlī ↔ indicum*, *kuṅkuma ↔ krokos ↔ qrqs ↔ croco*), and **30 Arabic↔Sanskrit non-cognate recipe-guild equivalents**.
  - Packaged & ingested 3 open-license non-medical starter packs (`rediscover import-starter-packs`: `custom_assyrian_rituals` from ORACC SAA 10, `custom_civic_festivals`, `custom_alchemy_crafts`) and added interactive **Protocol Flowcharts** + **Side-by-Side Protocol Evolution Diffs** across manuscripts and centuries.

### Open Mysteries & Candidate Discoveries to Investigate Next
- [ ] **Arabic `★ Not in Official Dictionaries` (`1,622` clean clusters):** Top terms are now concentrated Greek & Persian pharmacological loanwords (`قلقند`, `رشياوشان`, `ماساريقا`, `شيرخشك`, `سقولوقندريون`, `خامالاون`, `خشكريشات`) — ready for Rapid Triage & Sanskrit/Persian bridging!
- [ ] **Greek `★ Not in LSJ/Morpheus` (`803` clusters) & `★ Unrecorded Iotacism Variants` (`157` clusters):** Queue top clean unmatched Greek clusters for Lemonade to surface genuine papyrus & specialized medical mysteries.
- [ ] **Latin `★ Not in Lewis & Short/Wiktionary` (`466` clusters) & Medieval Drift (`60` variants):** Queue top Latin clusters for Lemonade (currently `0` dossiers) and inspect medieval plant/mineral spellings across Palladius, Isidore, Hrabanus, Macer, Albertus & Agricola.
- [ ] **Validate Top 8 Non-Cognate Translation Candidates:** Use Lemonade `Translate` & `📋 Recipe Card` side-by-side on the Greek and Arabic passages of our top guild-projected pairs to verify which are true translations/calques vs. shared dosage roles.

---

## 4. Scientific Standards & Research Best Practices

To ensure every finding, FAIR export, and published model meets scholarly standards (kept in sync with [README.md](README.md), [PROJECT.md](PROJECT.md), [OCR_ROADMAP.md](OCR_ROADMAP.md), and [AGENTS.md](AGENTS.md)):

- **Strict Evidence Provenance:** Keep primary manuscript witness attestations strictly distinct from AI-generated working hypotheses (`human_verified: false`). Only mark a discovery as verified after inspecting primary passages in context.
- **No Dictionary-to-Corpus Contamination:** Official lexicons (LSJ, Lewis & Short, *Lisān al-ʿArab*, Dozy, Wiktionary, Morpheus) are strictly read-only reference filters — never merge external dictionary entries into corpus attestation counts. Record external lookups as metadata (`found externally` + dictionary name & URL).
- **Zero OCR Feedback Loop & Diplomatic Fidelity:** Lacuna restoration and historical LMs train exclusively on human-transcribed corpora. VLM OCR must transcribe diplomatically without silently "correcting" rare words, and sharable model weights are never distilled from proprietary cloud APIs.
- **Transparent Model Attribution & Meaningful History:** Every LLM dossier, protocol extraction, and dictionary audit records which model produced it (including when a model did not recognize a term). Re-analyses preserve manual passage translations and record prior interpretations in `dossier_revisions` only when a substantive factual or nuance shift occurs.
- **Multi-Discipline & Accessible Outputs:** Present historical scripts alongside Latin romanization and plain-English translations/glosses, and keep research lenses, playbooks, and evaluation rubrics adaptable across medicine, chemistry/alchemy, rituals/magic, civic/festival protocols, law/charters, crafts, and custom user collections.
