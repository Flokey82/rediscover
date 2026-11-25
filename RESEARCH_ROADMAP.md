# Rediscover — Scientific Research Roadmap & Discovery Log

> **Purpose:** While [PROJECT.md](PROJECT.md) tracks software architecture and engineering phases, **this document is our living scientific research notebook**: what corpora are only partially sampled, which concrete historical questions we are investigating, what counts as a publishable scientific result, and our running log of verified discoveries & wins.

---

## 1. Current Corpus Coverage Audit (What We Have vs. What’s Still Untouched)

| Source / Tradition | Currently Ingested in `rediscover.db` | Still Untouched in Upstream Source | Highest-Signal Next Addition |
|---|---|---|---|
| **OpenITI Arabic Medicine, Botany & Cookbooks** | **100 works** (93 `openiti` + 7 `cookbook_dietetics`, 7.27M tokens) | Mostly complete for core medical/botanical treatises; missing external medieval cookbooks (not digitized in OpenITI) | External medieval cookbooks via QDL/BL IIIF (*al-Baghdādī*, *Ibn al-‘Adīm*, *Ibn Razīn*) |
| **Cairo Genizah (`genizah_pgp`)** | **538 fragments** (expanded from 250 — all 540 medical/pharmacological PGP matches) | Additional non-medical trade/commercial letters in PGP | Expand into broader India-trade spice/commodity letters or CUDL IIIF un-transcribed fragments |
| **Wellcome / QDL Manuscript Scans (`ocr`)** | **1 codex, 2 spreads** (`Wellcome MS Arabic 9`, 756 tokens) | **~1,000+ unedited** Arabic, Persian, Ottoman & Latin medical MSS | Full-codex OCR (50–100 folios) on 1 unedited Wellcome/QDL medical or culinary codex |
| **Ancient Greek (`First1KGreek`)** | **59 works** (Dioscorides, **45 Galen treatises**, Theophrastus ×4, Hippocrates ×2, Nicander ×2, Rufus, Soranus ×2; **1.55M tokens**) | **Byzantine encyclopedists** (**Oribasius**, **Aetius of Amida**, **Paul of Aegina**, **Alexander of Tralles**, **Aretaeus** — not in `First1KGreek`) + ~50 more Galenic treatises | Source **Oribasius / Paul of Aegina / Aetius** (CMG/TLG-open editions) for the 4th–7th c. bridge into Syriac & Arabic |
| **Greco-Egyptian Medical Papyri (`papyri/idp.data`)** | **1 papyrus** (*Anonymus Londinensis*, 12.6k tokens) | **Hundreds of everyday prescriptions, druggist lists & receipts** (1st–8th c. CE) in DCLP/DDbDP | Bulk-pull **100–300 DCLP medical papyri** (the Greek twin of the Cairo Genizah!) |
| **Classical & Medieval Latin (`latin_medieval`)** | **16 works** (Cato, Vitruvius VII, Celsus, Columella, Pliny XX–XXXVII, Apicius, Anthimus, Isidore ×5, Walafrid Strabo, Macer Floridus; 400k tokens) | **Marcellus Empiricus**, **Scribonius Largus**, **Pseudo-Apuleius (*Herbarium*)**, **Salernitan *Circa Instans* / *Antidotarium Nicolai***, **St. Gallen & Cambridge *Curious Cures* receptaria** | Add **Late Antique & Salernitan *receptaria*** (bridges directly into Arabic-to-Latin translations!) |
| **Digital Syriac Corpus** | **80 works** (941k tokens — etymon bridge) | ~150+ remaining TEI works + **Budge's *Syriac Book of Medicines*** (public domain) | Ingest the ***Syriac Book of Medicines*** as a primary witness bridge |
| **Official Dictionary Sync & Human Verification** | **Arabic:** 1.68M forms synced (`7,401` unattested, `3,334` unrec. variants across 639 docs)<br>**Greek:** 965k forms (all 27 LSJ vols + Wiktionary + inflection stems → `29,832` attested, `4,319` unattested, `486` unrec. variants across 59 works)<br>**Latin:** 1.06M forms (both L&S vols + Wiktionary + enclitic/stem guard → `14,138` attested, **`212` unattested**, `15` unrec. variants) | **`human_verified`: 0** across all domains<br>**`triaged`: 0** across all domains<br>**Greek/Latin Lemonade dossiers:** 1 / 0 | **Immediate win:** Rapid-triage 50–100 top unattested terms & publish our first Gold-Standard FAIR v0.2 dataset! |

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
- [x] **Rebuild-Proof Curation Vault & Witness Alignment:** All **178 Lemonade dossiers** survived full 3-domain rebuilds via `data/curation/curation.db` + git-tracked `curation_export.json`; added side-by-side **Compare Witnesses** copyist-drift alignment and **Provenance Badges** across the UI.

### Open Mysteries & Candidate Discoveries to Investigate Next
- [ ] **Arabic `★ Not in Official Dictionaries` (3,947 clean clusters):** Triage top 50 multi-variant (`≥ 2 vars`, `2–5 docs`) clusters in **Rapid Triage** to separate true unrecorded drugs/loanwords from editorial/OCR artifacts.
- [ ] **Greek `★ Unrecorded Iotacism Variants` (682 clusters) & `★ Not in LSJ/Wiktionary` (6,263 clusters):** Inspect papyrus/Byzantine variants (e.g., `kapeita` ↔ `καπιθα` Persian measure) and verify whether inflected medical compounds in Galen/Dioscorides are absent from LSJ.
- [ ] **Latin `★ Not in Lewis & Short/Wiktionary` (549 clusters) & Medieval Herbal Drift (78 variants):** Inspect medieval plant/mineral spellings in Walafrid Strabo (840 CE), Macer Floridus (1070 CE), and Apicius (e.g., `cimolia`, `inlitum`).
- [ ] **Validate Top 8 Non-Cognate Translation Candidates:** Use Lemonade `Translate` & `📋 Recipe Card` side-by-side on the Greek and Arabic passages of our top guild-projected pairs to verify which are true translations/calques vs. shared dosage roles.
