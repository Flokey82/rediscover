# Rediscover — Historical Text Rare-Word & Transmission Network Engine

> A domain-agnostic philological discovery engine that ingests large historical corpora (digital editions and scanned manuscripts), isolates unknown and rare domain vocabulary across independent witnesses, clusters spelling variants, maps weighted text-and-term networks, and uses local + frontier LLMs to generate grounded hypotheses for forgotten substances, lost sources, trade routes, and regional technical vocabulary.

---

## 1. Core Concept

Historical technical literatures—starting with **premodern Arabic medical (*ṭibb*), pharmacological (*materia medica*), and culinary (*ṭabīkh*) manuscripts**—are full of forgotten terms: unattested plants and drugs, regional dialect words, transliterated Greek/Syriac/Persian/Sanskrit/Berber loanwords, and scribal variants (*taṣḥīf*).

Instead of discarding out-of-vocabulary tokens as noise, **Rediscover** treats them as primary signal:

1. **Dual Ingestion:** Accepts ready-made digital corpora (starting with **OpenITI** `mARkdown` + YAML metadata) and scanned manuscript pages via a **hybrid OCR/HTR pipeline** (local model first, routing only damaged/low-confidence pages to Gemini Vision).
2. **Layered Unknown/Rare Filtering:** Flags words absent from a layered reference vocabulary (general lexicon, known domain vocabulary, and corpus-wide document frequency).
3. **Cross-Manuscript Noise Suppression:** A candidate unknown term only counts when it appears in **at least two independent manuscripts/works**, naturally filtering out single-scribe typos and one-off OCR errors.
4. **Script-Aware Variant Grouping:** Collapses spelling drift into canonical variant keys—for Arabic, primarily by ***rasm*** (the dotless letter skeleton, catching copyist dot-shift errors / *taṣḥīf*) with length guards and loanword-aware normalization.
5. **Weighted Network & Clustering:** Constructs a weighted bipartite graph (`Text ↔ VariantCluster`) plus projections (`Text ↔ Text` and `Cluster ↔ Cluster`) whose communities point to unidentified drugs/plants, shared lost sources, trade routes, and regional vocabularies.
6. **Grounded LLM Dossiers:** An LLM reads every occurrence of a shared rare cluster in context (across centuries, authors, and genres) to propose structured, citation-grounded hypotheses.
7. **Domain-Agnostic Core:** Swap the **Domain Pack** (reference vocabulary, normalizer/variant keyer, and prompt templates) and the same engine runs on early modern metallurgy manuals, alchemical recipes, archival technical reports, or historical patents.

---

## 2. Local Environment & LemonadeSDK Integration

This machine runs **Lemonade Server** (v2026.47.1) on **AMD Ryzen AI 9 HX 370 (Radeon 890M iGPU + XDNA2 NPU) with 96 GB unified memory** and ~531 GB free storage.

* **Server URL:** `http://192.168.86.208:8000`
* **OpenAI-Compatible API Base:** `http://192.168.86.208:8000/api/v1`
* **Lemonade Management Endpoints:** `GET /api/v1/health`, `GET /api/v1/models`, `POST /api/v1/load`, `POST /api/v1/unload`, `GET /api/v1/system-info`, `GET /api/v1/system-stats`
* **Docs:** <https://lemonade-server.ai/docs/api/lemonade/>

### Recommended Lemonade Models (Downloaded & Catalog)

| Role in Pipeline | Best Already-Downloaded Model | Optional Catalog Upgrade | Why It Fits |
|---|---|---|---|
| **Multilingual / Arabic Context Embeddings** | `Qwen3-Embedding-8B-GGUF` (7.5 GB) | `bge-reranker-v2-m3-GGUF` (636 MB, reranker) | SOTA multilingual/Classical Arabic embeddings for splitting homographic *rasm* collisions and semantic reuse scoring |
| **Fast Batch Triage / Cluster Tagging** | `Gemma-4-26B-A4B-it-MTP-GGUF` (17.3 GB) or `Qwen3-30B-A3B-GGUF` (16.2 GB) | `Qwen3.6-35B-A3B-MTP-GGUF` (23.8 GB) | Sparse MoE (3B–4B active params + MTP) gives high throughput across thousands of clusters with strong Arabic accuracy |
| **Deep Philological Dossiers (Local Heavyweight)** | `Qwen3.6-27B-MTP-GGUF` (17.5 GB) & `Gemma-4-31B-it-MTP-GGUF` (18.7 GB) | `Qwen3-Next-80B-A3B-Instruct-GGUF` (46.1 GB) | Dense 27B–31B reasoning & historical multilingual knowledge; 80B-A3B fits effortlessly in 96 GB RAM with 3B active speed |
| **Local Manuscript OCR / Vision (First Pass)** | `Qwen3.6-27B-MTP-GGUF` / `Gemma-4-26B-A4B-it-MTP-GGUF` | `Qwen3-VL-8B-Instruct-GGUF` (6.2 GB) or `MiniCPM-V-4.5-GGUF` (6.1 GB) | `Qwen3-VL-8B` is purpose-built for OCR/document transcription; pairs with Gemini Vision escalation for damaged folios |
| **Cloud Escalation (Damaged Pages & Deep Philology)** | Google Gemini API | — | Escalation target for heavily degraded manuscript scans and highest-centrality mystery dossiers |

### Windows Native vs. WSL2 Strategy

* **Phases 1–3 (Native Windows):** Core Python pipeline, SQLite/FTS5 database, OpenITI ingestion, graph/community analysis, web explorer UI, and LemonadeSDK API calls all run cleanly on native Windows (Python 3.12).
* **Phase 4 (Optional WSL2 Worker):** Keep OCR adapters behind a strict page/line JSON contract. Local VLM OCR via Lemonade can be tested on native Windows first; **WSL2** is introduced cleanly as an isolated worker when running Linux-native **Kraken / eScriptorium** HTR (for polygon line segmentation, per-character confidence scores, and cropped word bounding boxes).

---

## 3. Critical Philological & Engineering Safeguards

To avoid common failure modes in historical text mining, Rediscover bakes in five safeguards from Phase 1:

1. **The VLM "Autocorrect Trap" (OCR):** VLMs tend to silently "correct" unfamiliar drug names into common Arabic words. Prompts must enforce *diplomatic transcription* (literal glyph transcription preserving unfamiliar forms). Pairing line-level HTR (**Kraken**, weak language prior + explicit confidence scores) with VLM escalation prevents silent erasure and gives a clean routing trigger for Gemini.
2. **Conservative Arabic Clitic Stripping:** Proclitics (`و`, `ف`, `ب`, `ل`, `ك`, `ال`) and enclitic pronouns (`ه`, `ها`, `هم`, `كم`) attach directly to stems. The filter peels clitics *only to test membership in the reference vocabulary*—avoiding over-stripping of foreign loanwords (e.g., words genuinely beginning with `ف` or `ب`) while still keeping original surface forms intact.
3. ***Rasm* Collision Guards:** Pure dotless *rasm* collapses unrelated short words (`بنت`, `بيت`, `نبت`, `تبن`, `ثبت`). We enforce a **minimum skeleton length** (default ≥ 4 *rasm* characters), normalize hamza/alif/ta-marbuta cleanly, and plan context-embedding splitting (via `Qwen3-Embedding-8B-GGUF`) for ambiguous high-frequency clusters.
4. **Verbatim Reuse vs. Independent Attestation:** Premodern authors quoted each other verbatim (e.g., al-Rāzī → Ibn Sīnā → Ibn al-Bayṭār). Comparing local context windows lets us tag every shared-word edge as:
   * **`verbatim_reuse`** — points to a shared or lost textual source / transmission chain;
   * **`independent_attestation`** — the same rare word used in distinct contexts across unrelated works (strongest proof of a real circulating substance or regional term).
5. **Near-Known-Word Noise Guard:** Systematic OCR or copyist errors often sit at Levenshtein/rasm distance 1 from a very frequent known word. We flag candidates that are distance-1 neighbors of high-frequency known vocabulary so they can be inspected separately from genuinely foreign/unattested terms.

---

## 4. High-Leverage Extensions

* **Layered Reference Vocabularies:**
  * *Layer 0:* General Classical Arabic wordlist (derived from broad non-medical OpenITI corpora + standard lexicons).
  * *Layer 1:* Known domain *materia medica* & culinary lexicon (toggleable: find *all* specialized terms vs. *only* unrecognized mysteries).
  * *Layer 2:* **Corpus-wide IDF** (words rare in general literature/fiqh/history that spike across ≥ 2 medical or culinary texts).
* **Word ↔ Word Co-Occurrence Projection ("Ingredient Guilds"):** Projecting rare clusters that co-occur in the same recipe/remedy immediately constrains meaning (e.g., always paired with rosewater/saffron vs. eye-salve minerals).
* **Multi-Manuscript Visual Consensus (Phase 4):** Storing bounding boxes per OCR token lets the UI display cropped handwriting images of the *same* mystery *rasm* from 3+ different manuscripts side-by-side—enabling both humans and Gemini Vision to decipher damaged glyphs via cross-scribe comparison.
* **Spatiotemporal Drift Maps:** Leveraging OpenITI Hijri death dates and regional provenance (Baghdad, Persia, Levant, Egypt, al-Andalus) to plot where and when a mystery term appears and migrates.
* **Structured Philological Dossiers:** Rather than free-form LLM guesses, each analyzed cluster receives a JSON-backed dossier: inferred semantic category, humoral/culinary properties, paired substances, candidate etymologies/cognates (Greek, Syriac, Persian, Sanskrit, Berber, Romance) & *taṣḥīf* hypotheses, with explicit passage citations.

---

## 5. Architecture & Repository Layout

The core engine is strictly domain-agnostic; language- and subject-specific logic lives in pluggable **Domain Packs** (`domains/`).

```text
Rediscover/
├── PROJECT.md                        # This design & roadmap document
├── pyproject.toml                    # Dependencies & CLI entrypoint (`rediscover`)
├── data/                             # Local corpora, reference vocabs, SQLite DB (gitignored)
│   ├── corpora/openiti/              # Downloaded OpenITI mARkdown texts + metadata
│   ├── vocabs/                       # Layered reference wordlists
│   └── rediscover.db                 # SQLite (+ FTS5) project database
├── src/rediscover/
│   ├── cli.py                        # CLI commands (fetch, ingest, analyze, report, serve)
│   ├── core/
│   │   ├── models.py                 # Dataclasses for Document, Passage, Occurrence, Cluster
│   │   ├── store.py                  # SQLite schema & queries (texts, passages, tokens, clusters)
│   │   ├── pipeline.py               # Domain-agnostic ingest → filter → cluster → attest engine
│   │   ├── reuse.py                  # Context overlap (verbatim_reuse vs independent_attestation)
│   │   ├── network.py                # Bipartite & projected graphs + Leiden clustering (Phase 2)
│   │   └── llm/
│   │       ├── client.py             # Unified LemonadeSDK (local) + Gemini API router (Phase 3)
│   │       └── dossier.py            # Batch triage + grounded philological dossiers (Phase 3)
│   ├── domains/
│   │   ├── base.py                   # DomainPack protocol
│   │   └── arabic_premodern/         # OpenITI mARkdown parser, clitic check, rasm keyer, vocab
│   ├── ocr/                          # Hybrid OCR router + Lemonade Vision / WSL2 Kraken (Phase 4)
│   └── ui/                           # FastAPI + interactive RTL graph/concordance explorer (Phase 2)
└── tests/                            # Unit tests for rasm, clitics, OpenITI parser, pipeline
```

### Core SQLite Data Model (Phase 1+)

* `documents` — `doc_id`, `uri`, `title`, `author`, `date_ah`, `region`, `genre`, `domain`, `source_type` (`openiti` | `ocr`), `token_count`, `metadata_json`
* `passages` — `passage_id`, `doc_id`, `seq_idx`, `heading`, `page_ref`, `raw_text` (indexed with FTS5 for instant concordance search)
* `clusters` — `cluster_id`, `domain`, `variant_key` (e.g., *rasm*), `canonical_form`, `variant_forms_json`, `doc_count`, `total_occurrences`, `idf_score`, `near_known_flag`, `near_known_match`, `status`
* `occurrences` — `occ_id`, `cluster_id`, `doc_id`, `passage_id`, `surface_form`, `normalized_form`, `char_start`, `char_end`, `context_before`, `context_after`, `bbox_json` (nullable, populated by OCR in Phase 4)
* `doc_edges` — `src_doc_id`, `dst_doc_id`, `weight`, `shared_cluster_count`, `edge_type` (`verbatim_reuse` | `independent_attestation` | `mixed`) *(Phase 2)*
* `dossiers` — `cluster_id`, `model_used`, `category`, `summary`, `hypotheses_json`, `created_at` *(Phase 3)*

---

## 6. External Historical Manuscript & Scan Corpora (Expansion Plan)

Beyond OpenITI (~100 premodern medical/botanical/zoological works total; 33 starter texts ingested, ~65–70 remaining including al-Rāzī's 1.1M-token *al-Ḥāwī* and Ibn al-‘Awwām's full 575k-token *Kitāb al-Filāḥa*), key external corpora rank as follows:

| Collection | Format / Access | Medical & Technical Signal | Integration Strategy | Priority |
|---|---|---|---|---|
| **Wellcome Collection** | Open REST Catalogue API + **Open IIIF** (public domain / CC-BY) | Huge (~1,000+ Arabic/Persian medical MSS + early modern European alchemy & recipe books) | Generic IIIF fetcher → Phase 4 Hybrid OCR (feeds both `arabic_premodern` & `historical_technical`) | **Tier 1 (Top OCR target)** |
| **Qatar Digital Library (QDL)** | **Open IIIF** (British Library × Qatar Foundation, public domain) | Very high (Arabic medicine, pharmacy, botany, science + bilingual metadata) | Same generic IIIF fetcher → Phase 4 Hybrid OCR | **Tier 1 (Top OCR target)** |
| **Princeton Geniza Project (PGP)** | **Open bulk transcriptions & metadata** (Zenodo / GitHub) | Extraordinary (10th–13th c. Cairo prescriptions, druggist inventories, India-trade spice/drug letters) | **Judaeo-Arabic (Hebrew-script Arabic) → Arabic *rasm* bridge** plugs Genizah directly into the OpenITI network! | **Tier 1 (Top ready-text expansion)** |
| **Cambridge Genizah (CUDL)** | **Open IIIF** (`images.lib.cam.ac.uk`, ~193k Taylor-Schechter fragments) | Extraordinary (`T-S Ar.` / `T-S NS` medical boxes), but torn cursive scraps are hard for local VLMs | Pair with PGP transcriptions first; escalate un-transcribed fragments to Gemini Vision | **Tier 1–2 (paired w/ PGP)** |
| **Digital Syriac Corpus** | **Open TEI-XML on GitHub** (`syriac-corpus`, CC-BY-4.0) | Medium medical slice, high etymological value for Syriac bridge terms in Arabic *ṭibb* | **Done:** TEI-XML loader + Syriac consonant-skeleton etymon bridge (80 works, 941k tokens, 14,854 skeletons) | **Tier 2 (Done)** |
| **`OpenGreekAndLatin/First1KGreek`** | **Open TEI-XML on GitHub** (CC-BY-SA) | Huge medical/botanical/pharmacological slice (**Dioscorides**, **Galen**, **Rufus**, **Soranus**, **Nicander**, **Theophrastus**, **Hippocrates**, **Anonymus Londinensis** medical papyrus) | **Done:** `greek_ancient` DomainPack (`rediscover fetch-greek`) with polytonic normalizer, Byzantine/papyrological **iotacism phonetic keyer**, instant Latin romanizer, Layer-0 General Greek vocab, live-switchable in Explorer UI! | **Tier 1 (Done)** |
| **`papyri/idp.data` (Papyri.info DCLP/DDbDP)** | **Open EpiDoc TEI-XML on GitHub** (CC-BY) | **The Greek twin of the Cairo Genizah!** Everyday Greco-Egyptian prescriptions, druggist lists & medical-magical scraps (1st–8th c. CE) | EpiDoc `<ab>` parser + iotacism keyer already live in `greek_ancient` (starting with *Anonymus Londinensis* papyrus; ready to bulk-pull DCLP medical papyri next!) | **Tier 1 (Ready)** |
| **Early Medieval Latin *Receptaria* (`e-codices` St. Gallen & Cambridge *Curious Cures*)** | **Open IIIF** (`e-codices.ch`, CUDL ~190 MSS / 8,000+ recipes, Wellcome Latin MSS) | Thousands of unedited monastic & lay remedies (8th–14th c.) with wild non-standard Latin spelling (`ae/oe/e`, `ph/f`, `y/i`) | **`latin_medieval` DomainPack (Next):** medieval Latin phonetic keyer + Phase 4 Kraken/IIIF OCR | **Tier 1–2 (Planned Next)** |
| **Late Antique & Medieval Latin Medical, Herbal & Culinary Corpus (`latin_medieval`)** | **Open TEI-XML + HTML + Wikisource** (`PerseusDL/canonical-latinLit`, Latin Library, Latin Wikisource) | **16 curated works (160 BCE – 1070 CE):** Cato, Vitruvius (Book VII minerals), Celsus (*De Medicina*), Columella, Pliny the Elder (*Naturalis Historia* Books 20–37 Botany/Animals/Minerals), **Apicius** (*De Re Coquinaria*), **Anthimus** (*De Observatione Ciborum*), **Isidore of Seville** (*Etymologiae* IV/XII/XVI/XVII/XX), **Walafrid Strabo** (*Hortulus*, 840 CE), and **Macer Floridus** (*De Viribus Herbarum*, 1070 CE) | **Done:** `latin_medieval` DomainPack (`rediscover fetch-latin`) with medieval Latin phonetic keyer (`ae/oe→e`, `ph→f`, `ch→c`, `th→t`, `y→i`, `ti→ci`, `h`-drop, geminates), 14,697-term Layer-0 General Classical Latin vocab, and **live 3-way Greek ↔ Arabic ↔ Latin linking**! | **Tier 1 (Done)** |
| **Jewish & Hebrew Medical, Botanical & Alchemical Manuscripts (`hebrew_medieval` — TODO)** | **Open Sefaria API/GitHub (`Sefaria-Export`) + National Library of Israel `Ktiv` Open IIIF + Bodleian / BSB Hebrew MSS** | Extraordinary bridge between Arabic, Romance/Provençal, and Latin medicine: **Maimonides' *Glossary of Drug Names* (*Sharḥ Asmāʾ al-ʿUqqār*) & *Medical Aphorisms*** (explicit multilingual drug synonym lists!), **Asaph ha-Rofe's *Sefer Refu'ot*** (earliest Hebrew medical treatise, 6th–9th c.), **Shem Tov ben Isaac's *Sefer ha-Shimmush*** (13th c. Marseille translation of al-Zahrāwī packed with Hebrew/Arabic/Old Occitan plant synonyms), **Shabbetai Donnolo's *Sefer ha-Mirqaḥot*** (10th c. Southern Italy), and Hebrew translations of Ibn Sīnā & Galen | **`hebrew_medieval` DomainPack (Planned Next):** Hebrew/Judaeo-Arabic consonant-skeleton bridge (extending our existing PGP Genizah Hebrew→Arabic bridge!), ingesting open texts from Sefaria + Phase 4 IIIF/Kraken HTR on `Ktiv` & Bodleian Hebrew medical MSS | **Tier 1 (TODO)** |
| **Babylon & Assyria (`akkadian_babylonian`, ~1800–300 BCE — TODO)** | **ORACC** (open JSON/ATF: *BabMed* / BAM medical tablets, *Uruanna* plant-synonym lists, **Yale Babylonian Culinary Tablets**) + **CDLI (`cdli-gh/data`)** + **eBL** | Hundreds of unidentified Akkadian plant (`Ú`) & mineral (`NA₄`) names + the world's oldest recipes; Akkadian is Semitic (cousin to Syriac, Arabic & Hebrew), pushing First-Mention propagation timelines back to **1800 BCE**! | **`akkadian_babylonian` DomainPack (TODO):** ATF/ORACC JSON parser + Semitic consonant-skeleton bridge + determinative tagging (`Ú`/`NA₄`/`ŠIM`) | **Tier 1 (TODO)** |
| **Ancient Egypt & Coptic (`egyptian_coptic`, ~1550 BCE–1000 CE — TODO)** | **Thesaurus Linguae Aegyptiae (`thesaurus-linguae-aegyptiae` on Hugging Face, open JSONL)** including ***Papyrus Ebers*** (~877 recipes!), *Edwin Smith*, *Hearst*, *Kahūn* + **Coptic Scriptorium** (GitHub TEI-XML) + **KELLIA Dictionary** | Hundreds of unidentified Pharaonic botanical/mineral drugs; Coptic medical texts & ostraca bridge Pharaonic Egypt ↔ Greco-Egyptian papyri ↔ Cairo Genizah & Egyptian Arabic | **`egyptian_coptic` DomainPack (TODO):** TLA JSONL + Coptic TEI-XML loader with TLA lemma-ID & Coptic phonetic linking | **Tier 1 (TODO)** |
| **Classical Persian (`persian_premodern`, 950–1700 CE — TODO)** | **OpenITI Persian** + **Wellcome / QDL Persian Open IIIF** — **Abū Manṣūr Muwaffaq's *Kitāb al-Abniya*** (c. 975 CE), **al-Jurjānī's *Zakhīra-yi Khwārazmshāhī***, *Ikhtiyārāt-i Badī‘ī*, *Tuḥfat al-Muʾminīn* | Uses Arabic script (reuses *rasm* + Kraken Muharaf!) and unlocks the **Indo-Persian → Arabic** eastward drug corridor explaining many currently "unattested" Arabic loanwords (*kzmāzk*, *māhūdāna*, *jundbīdastar*) | **`persian_premodern` DomainPack (TODO):** Arabic-script *rasm* reuse (`پ/چ/ژ/گ` normalization) + Persian medical/botanical lexicon bridge | **Tier 1 (TODO)** |
| **Turkey / Ottoman Anatolia (`ottoman_turkish`, 1350–1900 CE — TODO)** | **Wellcome Collection & British Library Open IIIF** Ottoman medical MSS + İSAM / Milli Kütüphane portals (*Hacı Paşa's Müntahab-ı Şifâ*, *İbn Şerîf's Yâdigâr*, *Sabuncuoğlu's Cerrahiyyetü'l-Haniyye*) | Uses Arabic script (reuses *rasm* + Kraken/Gemini HTR!) and bridges **Arabic/Persian pharmacology ↔ Byzantine Greek ↔ Anatolian/Balkan folk botany** — heavily under-digitized | **`ottoman_turkish` DomainPack (TODO):** Arabic-script Ottoman normalizer + Phase 4 IIIF/Kraken/Gemini HTR | **Tier 2 (TODO)** |
| **Bronze Age Anatolia (`hittite_anatolian`, 1650–1200 BCE — TODO)** | **TLHdig (`Hethiter.net`, open CC-BY XML)** | Hittite medical, botanical & purification ritual tablets bridging Bronze Age Mesopotamia (Babylon/Assyria) and Aegean Greece | **`hittite_anatolian` DomainPack (TODO):** TLHdig XML parser + Anatolian/Mesopotamian determinative bridge | **Tier 2 (TODO)** |
| **North Africa / Maghrib, Amazigh (Berber) & West Africa (`maghrib_amazigh` — TODO)** | **BnF Gallica, QDL, Wellcome & Timbuktu Open IIIF** Maghrebi-script medical MSS (*Ibn al-Jazzār of Qayrawān*, *al-Idrīsī*, *Abū al-Khayr's ‘Umdat al-Ṭabīb*, Maghrebi *mujarrabāt*) | Rich in **Amazigh (Berber), Punic, Sub-Saharan & Andalusi Romance (*‘ajamiyya*)** plant names absent from eastern Arabic lexicons | Extend `arabic_premodern` with **Maghrebi-script HTR** (Kraken + Gemini Vision) + Amazigh/Romance synonym extraction | **Tier 2 (TODO)** |
| **Anatolia / Caucasus — Middle Armenian (`armenian_medieval`, 12th–16th c. — TODO)** | **Amirdovlat of Amasia's *Angitats Anpet*** (1482, chief physician to Sultan Mehmed II — ~3,700 drugs with Armenian/Arabic/Persian/Turkish/Greek/Latin synonyms!) + **Mkhitar Heratsi** (*Relief of Fevers*, 1184) | Literal **6-language Anatolian Rosetta Stone** connecting Arabic, Persian, Ottoman Turkish, Greek, Latin, and Armenian drug names side-by-side | **`armenian_medieval` DomainPack (TODO):** Middle Armenian normalizer + 6-language synonym bridge | **Tier 2 (TODO)** |
| **Beta maṣāḥǝft (Ge‘ez)** | Open TEI-XML on GitHub + DTS API | Primarily manuscript catalog/authority metadata; smaller medical full-text slice | Optional Ge‘ez abugida consonant-series pack later | **Tier 3** |
| **vHMML** | Reading Room IIIF (**access-restricted** by partner agreements) | Massive Arabic, Syriac, Garshuni medical MSS | Respect license restrictions — manual scholar verification only, not bulk automated harvesting | **Manual lookup only** |

### OCR Strategy: Lemonade Vision vs. WSL2 Kraken HTR
* **Immediate zero-setup path (Windows native):** **Lemonade Vision** (`Gemma-4-26B-A4B-it-MTP-GGUF`, `Qwen3.6-27B-MTP-GGUF`, or `Qwen3-VL-8B`) → **Gemini Vision** escalation for damaged pages. Handles messy layouts, marginalia, and mixed scripts (*Maghrebi*, *Nasta‘līq*) immediately.
* **High-scale book-OCR path (WSL2 CPU Kraken — no painful ROCm setup needed):** Add **Kraken** (open *Muharaf* / OpenITI Naskh models) when processing dozens/hundreds of dense folios to gain:
  1. **Zero LLM "autocorrect bias"** against rare/unknown drug names (CRNN+CTC transcribes literal visual strokes),
  2. **Exact ALTO-XML pixel bounding boxes** powering side-by-side cropped manuscript snippets in the Explorer UI (`GET /api/crop/{occ_id}`),
  3. **True mathematical CTC confidence scores** for routing only damaged lines/pages to Gemini, and
  4. **Baseline line segmentation** (even on hard scripts, Kraken's line crops can be fed to Lemonade Vision or Gemini to prevent full-page VLM line-skipping).

---

## 7. Phased Roadmap & Current Status

### Phase 1 — OpenITI Vertical Slice *(Done)*
* Built domain-agnostic core (`DomainPack` protocol, SQLite/FTS5 store, pipeline, CLI) and `arabic_premodern` pack (OpenITI `mARkdown` cleaner, editorial/Persian-footnote filter, missing-space compound-word guard, conservative clitics, positional *rasm*, instant Latin romanization).
* Built empirical 74,048-term Layer-0 Classical Arabic vocab and ingested 33 curated medical/botanical/dietary works (3.5M tokens, 3,704 clean clusters).

### Phase 2 — Weighted Network, Reuse Classification & Explorer UI *(Done)*
* Implemented context-window overlap (`verbatim_reuse` vs `independent`), IDF-weighted `Text ↔ Text` & PMI-weighted `Cluster ↔ Cluster` ("Ingredient Guild") projections, and Leiden community detection (recovering 5 historical traditions + 67 ingredient guilds).
* Built the FastAPI + Cytoscape.js interactive Web Explorer (`rediscover serve` → `http://127.0.0.1:8088`).

### Phase 3 — Local LemonadeSDK + Gemini Philological Analyst *(Done)*
* Connected LemonadeSDK (`http://192.168.86.208:8000/api/v1`) with SSE streaming (preventing long-prompt idle timeouts), JSON-mode structured English Philological Dossiers, inline English passage translations, and `Qwen3-Embedding-8B-GGUF` semantic coherence / homograph detection (confirmed catching the real *Qasṭūs* plant-vs-author homograph).

### Phase 4 — Hybrid Manuscript OCR Pipeline *(Core + IIIF + WSL2 Kraken Built)*
* Implemented unified `.ocr.json` schema, generic IIIF v2/v3 fetcher (`rediscover fetch-iiif` + `search-wellcome`), Lemonade Vision diplomatic adapter, Gemini Vision escalation adapter, WSL2 Kraken ALTO-XML adapter, confidence/damage gate, and Explorer crop viewer (`GET /api/crop/{occ_id}` with Pillow).
* Ingested **250 official Princeton Geniza Project (PGP)** medical/prescription/spice-trade documents via the Judaeo-Arabic Hebrew→*rasm* bridge and expanded OpenITI to **101 curated medical/botanical/dietetic/*ḥisba* works** (**351+ total corpus documents**, 7.66M tokens, 7,934 clean clusters, 62+ preserved Lemonade dossiers).

### Phase 5 — Second Domain Validation *(Done)*
* Implemented `DomainPack` registry + `historical_technical` pack (early modern metallurgy, assaying & patent orthographic variant keyer) and validated end-to-end with a 6-text demo (`rediscover demo-metallurgy`) live-switchable inside the Explorer UI.

### Phase 6 — Living Knowledge Graph, Cross-Dataset Bridges, Trade Routes, Cookbooks & Syriac Bridge *(Implemented)*
* **Interactive Cross-Links, Tooltips & Breadcrumbs *(Done)*:** Every rare/analyzed term in English translations and Arabic snippets is hoverable with a rich Philological Tooltip and clickable for breadcrumb drill-down.
* **Cross-Dataset Bridges *(Done)*:** Links formal OpenITI encyclopedias ↔ **Cookbooks & Dietetics** ↔ **Princeton Geniza Project** Cairo prescriptions ↔ **OCR Manuscripts**, surfaced in the Explorer's **Dataset Bridges** view (`GET /api/bridges`).
* **Compound Recipe Diff & Distributional Synonym/Substitute Discovery *(Done)*:** Isolates multi-ingredient preparations across centuries, diffs core vs. manuscript-specific ingredients (with on-demand Lemonade plain-English comparison), and surfaces regional synonyms & pharmacological substitutes (*abdāl*) via 2nd-order Ingredient-Guild similarity + explicit Arabic naming cues.
* **Medieval Arabic Cookbooks & Food ↔ Medicine Crossovers *(Done)*:**
  * Tagged culinary, beverage, dietetic, and *ḥisba* (market-inspector) works under dedicated `source_type = "cookbook_dietetics"` with a sidebar **Dataset Filter** (`All / OpenITI / Cookbooks & Dietetics / Cairo Genizah / OCR`) so cookbooks can be explored both **independently** and via 3-way **Dataset Bridges** (`aftīmūn`, `ʿaqāqīr`, `halīlaj`, `iqlīmiyā`, `mlʿqh`, `mṭḥūn`).
  * **External medieval cookbooks (not in OpenITI — ready for Phase 4 OCR / IIIF import):** Ibn Sayyār al-Warrāq's *Kitāb al-Ṭabīkh* (10th c. Baghdad), **al-Baghdādī's *Kitāb al-Ṭabīkh*** (1226 CE — QDL / British Library **Or 5099**), **Ibn al-‘Adīm's *al-Wuṣla ilā al-Ḥabīb*** (13th c. Aleppo — QDL / British Library **Add MS 23419**, ff. 234r–280r), **Ibn Razīn al-Tujībī's *Faḍālat al-Khiwān*** (13th c. al-Andalus — QDL / British Library **Or 5927**, ff. 101r–204v), and Mamluk *Kanz al-Fawā’id fī Tanwī‘ al-Mawā’id* (14th c. Cairo).
* **Spatiotemporal Trade-Route & Regional Drift Map *(Done)*:** Dedicated **Trade Routes** tab (`GET /api/spatiotemporal`) plotting a West→East **Century × Region** heatmap (al-Andalus → Maghrib & Sicily → Egypt & Genizah → Levant/Syria → Iraq → Yemen & Red Sea → Persia & Central Asia), single-substance chronological migration trails, Wide Trade-Route Travelers, and Regional Exclusives.
* **Digital Syriac Corpus TEI-XML Etymon Bridge *(Done)*:** Built `rediscover fetch-syriac` + `src/rediscover/domains/syriac/` ingesting 80 open TEI-XML works from `srophe/syriac-corpus` (**941,606 Syriac tokens**, **14,854 consonant skeletons**) with automatic cross-script Syriac cognate/etymon lookup (including Syriac *dālath/rēsh* dot-confusion matching) displayed directly in the Explorer Dossier Drawer (e.g., *afsantīn* → Syriac `ܐܦܣܢܬܝܢ`, *shūnīz* → `ܫܢܙ`, *ṣnūbar* → `ܫܢܒܪܐ`, *ruṭūbāt* → `ܪܛܝܒܘܬܐ`).
* **WSL2 Kraken HTR, Empirical OCR Benchmark & Real Word Bounding-Box Crops *(Done)*:** Installed CPU-only **Kraken 7.2** in WSL2 Debian (`~/kraken-venv`) and benchmarked 4 local engines on Arabic-script **Wellcome Collection MS Arabic 9** (2 two-page spreads):
  * **Kraken + Muharaf (`10.5281/zenodo.14295489`):** **~55s**, **86 lines / 758 word bboxes**, **zero hallucination**—transcribes literal visual strokes (`الكيد`, `والبابويخ`, `البرنجاسف`, `نطولات`) whose dot slips Rediscover's dotless *rasm* automatically unifies into classical clusters (`Bābūnj`, `brnjāsf`, `nṭūlāt`) with live Pillow PNG handwriting crops at `GET /api/crop/{occ_id}`.
  * **Kraken + TariMa (`7810571`):** noisier on this Naskh hand (`1/24` exact drugs vs. Muharaf's `3/24` + rasm hits).
  * **Local VLMs (`Gemma-4-26B-A4B`, `Qwen3.6-27B-MTP`):** built `kraken_vlm_hybrid` (Kraken line/word bboxes + cropped-strip VLM refinement), confirming empirically that local 26B–27B VLMs tend to hallucinate fluent Arabic on cursive medieval Naskh—validating our **Kraken local-first → frontier Gemini Vision escalation** strategy for publication-grade cursive manuscripts.
* **Length-Fair Manuscript Network & OCR Quality Audit *(Done)*:**
  * Upgraded `GET /api/graph/texts` and the Explorer toolbar with **Top-K Backbone (length-fair)** default, **Containment % (overlap)** mode, **Hide unconnected** toggle (with inspectable hidden-manuscript breakdown), **Dataset toggles**, and **Genizah bridges only**—eliminating 293 floating isolated dots and connecting short Genizah slips & Wellcome OCR directly to formal books.
  * Added automatic upstream broken-OCR detection (`src/rediscover/core/quality.py`), persistent rebuild-safe flagging (`ocr_flags` table + inline `⚠ Suspect OCR` badges & `🚩 Broken OCR` buttons), the **OCR Audit** tab with JSON export, quarantined the 100%-dirty 1802 bilingual duplicate (`0580IbnCawwam.KitabFilaha`), and added a pipeline dirty-passage guard (`noise_score >= 0.68`).
* **Official Classical Arabic Dictionary Cross-Check *(Done)*:** Compiled **1,683,319 official Arabic forms** (319,845 dotless *rasm* skeletons) from *Kitāb al-‘Ayn* (99k), Reinhart Dozy’s *Supplément aux dictionnaires arabes* (121k), and Arabic Wiktionary (1.56M) in `src/rediscover/domains/arabic_premodern/dictionaries.py` (`rediscover fetch-dicts` / `sync-dicts`). Classifies every cluster into `in_classical_dict`, `dozy_only`, `★ unrecorded_variant` (exact form missing, *rasm* matches a known headword), or `★ unattested` (absent from all official dictionaries!), filterable directly in the Explorer sidebar.
* **Mission Control — Real-Time SSE Processing Queue, Autonomous Researcher & FAIR Scientific Exporter *(Done)*:**
  * Built persistent SQLite `JobManager` (`src/rediscover/core/jobs.py`) with real-time Server-Sent Events (`GET /api/jobs/stream`) for live monitoring of IIIF downloads, Kraken WSL2 OCR, dictionary sync, Lemonade batch analysis, autonomous research runs, and FAIR exports inside the new **Mission Control** tab.
  * Built the **Autonomous Philological Researcher** (`src/rediscover/core/researcher.py`, `rediscover research`) which discovers unattested dictionary terms, unrecorded variants, and 3-way bridges, drafts research plans, and generates Markdown + JSON Lab Reports strictly separating **Primary Witness Evidence** from **AI Working Hypotheses (`human_verified: false`)**.
  * Built the **FAIR Scientific Release Exporter** (`src/rediscover/core/exporter.py`, `rediscover export`) producing JOHD/Zenodo-ready release bundles (`clusters.csv`, `documents.csv`, `attestations.csv`, `syriac_cognates.csv`, **TEI Lex-0 XML**, **OntoLex-Lemon JSON-LD**, `corpus_lock.json`, `datapackage.json`, `DATA_CARD.md`, and `CITATION.cff`).
* **User-Friendly Discovery & Scholarly Polish Suite *(Done)*:**
  * **Full Translation Chain:** Added **Ancient Greek (*Dioscorides/Galen*) & Medieval Latin (*Circa Instans*) Etymon Bridge** (`src/rediscover/domains/classical_etymons.py`) alongside Syriac, Classical Arabic, and Judaeo-Arabic.
  * **Interactive Silk-Road & Mediterranean Geographic SVG Map** with a live **Century Time-Scrubber Slider** inside the **Trade Routes** tab.
  * **Plain-English Semantic Search** (`src/rediscover/core/semantic_search.py`, `GET /api/search/semantic`) expanding English medical/culinary concepts into Classical Arabic FTS5 + cross-lingual `bge-reranker-v2-m3-GGUF` reranking on Lemonade.
  * **Structured Pharmacology & Dietetics Matrix** (`src/rediscover/core/pharmacology.py`, **Pharmacology** tab) mapping Dosage Forms × Target Organs/Ailments + top rare terms per system.
  * **Structured English Recipe Card Extractor** (`extract_recipe_card`, `POST /api/recipe-card`, `📋 Recipe Card` button on every passage).
  * **Zoomable Manuscript Folio Lightbox** (`GET /api/folio/{occ_id}` highlighting the exact OCR word bounding box on the full Wellcome/QDL scan).
  * **Human-in-the-Loop Curation & Rapid Triage:** Inline `✓ Verify / Edit Gloss` (`human_verified = true` flowing into FAIR exports), persistent named **Research Collections / Bookmarks**, One-Click **Discovery Preset** pills, keyboard-driven **Rapid Triage Flashcard Mode** (`1/2/3/4/S`) with live Gold-Standard Precision metrics, and One-Click **Static GitHub Pages Showcase Publisher** (`rediscover publish-site` → `data/site/`).
* **3-Way Cross-Language Linking, First-Mention Propagation (BCE→CE) & Unknown Translation Discovery *(Done)*:**
  * Built `src/rediscover/core/cross_lingual.py` (`GET /api/cross-lingual/bridges`, `GET /api/cross-lingual/cluster/{id}`) and the Explorer's **Cross-Cultural** tab + inline **Trace First Mention** drawer action across **all 3 live classical/medieval language domains** (`greek_ancient`, `arabic_premodern`, `latin_medieval`) + Digital Syriac Corpus.
  * **Unified BCE→CE Timeline:** Converts Arabic Hijri dates (`hijri_to_ce`) onto the same chronological axis as Ancient Greek BCE/CE dates, Classical Roman/Late Antique/Medieval Latin witnesses (Cato 160 BCE, Celsus 35 CE, Pliny 77 CE, Apicius 400 CE, Anthimus 511 CE, Isidore 625 CE, Walafrid Strabo 840 CE, Macer Floridus 1070 CE), Late Antique Syriac, Cairo Genizah, Arabic Cookbooks, and Wellcome OCR — identifying the earliest attested culture & propagation span automatically.
  * **3-Tier Cross-Lingual Matcher:** (1) Known Greco-Arabic-Latin bridges matched against live ingested Greek, Arabic & Latin clusters, (2) **Universal Consonant Skeleton** phonetic discovery uncovering uncataloged loanwords across Greek, Arabic & Latin scripts (`ἀψίνθιον` == `أفسنتين` == `absinthium`), and (3) **2nd-Order Recipe-Guild Anchor Projection** discovering **potential unknown non-cognate translations/calques** across both Greek↔Arabic and Arabic↔Latin recipes.
* **Official Classical Dictionaries for Greek & Latin + Explorer UX Suite *(Done)*:**
  * Built `src/rediscover/domains/classical_dictionaries.py` (`rediscover fetch-classical-dicts`) compiling **all 27 Perseus LSJ XML volumes + Ancient Greek Wiktionary** (**964,955 Greek forms**, **275,062 free English glosses**, with inflection-stem matching) and **both Perseus Lewis & Short volumes + Latin Wiktionary** (**1,057,122 Latin forms**, **932,161 free English glosses**, with inflection-stem + `-que/-cum/-ve/-ne` enclitic handling).
  * Made Lemonade Dossiers, inline Translations, and Recipe Cards fully domain-aware across Arabic, Greek, and Latin (`src/rediscover/core/llm/dossier.py`), and upgraded the Explorer UI with **collapsible sidebar Filters** (with active-filter badge + Reset), **free inline dictionary glosses**, **domain-adaptive `BCE/CE` vs `AH` dates & presets**, **in-page Search panel**, **keyboard navigation (`↑/↓`, `/`)**, **collapsible right Dossier Pane (`⇔`)**, and **URL hash + `localStorage` session persistence**.
* **Hardening, Scientific Accuracy, Modular UI & Automation Suite *(Done)*:**
  * **Git & Rebuild-Proof Curation Vault:** Initialized git repository with smart `.gitignore`/`.gitattributes` + pinned `requirements.lock`; split irreplaceable human/AI curation into `data/curation/curation.db` + git-tracked `data/curation/curation_export.json` (`src/rediscover/core/curation.py`, `rediscover backup`, `rediscover curation stats`), auto-syncing on every write and auto-restoring after full DB rebuilds (verified 178/178 dossiers preserved across all 3 domain rebuilds).
  * **Unified `date_ce`, Cached Cross-Lingual Bridges & Gold-Standard Evaluation:** Added `documents.date_ce` and `computed_cache` (`rediscover build-xlinks` — **0.4s** cached load); added semantic gloss-compatibility guard + head-noun English pivot filtering + explicit `is_estimate` date labeling for non-witness strata (Syriac, Salerno); built non-circular evaluation harness (`src/rediscover/core/xling_eval.py`, `rediscover eval-xlinks` → `data/eval/xling_eval_latest.json`: **100% precision on `exact_hint` [22/22] & `stem_hint` [9/9]**, **0/5 gold negatives hit**, **47 live 3-way Greek↔Arabic↔Latin bridges**).
  * **Explicit Multilingual Synonym Miner (`src/rediscover/core/synonyms.py`, `rediscover mine-synonyms`):** Harvested **3,986 explicit multilingual synonym statements** directly from our ingested corpora (`3,653` Arabic across 13 languages including Greek, Persian, Rūmī, Syriac, Nabataean, Sanskrit/Indian, Amazigh/Berber, Latin, Romance, Hebrew, Coptic, Frankish, Turkish; `58` Greek; `275` Latin).
  * **Compare Witnesses & Provenance Badges:** Built word-by-word copyist-drift alignment (`src/rediscover/core/witnesses.py`, `GET /api/clusters/{id}/witnesses`, `🔀 Compare Witnesses` drawer view) and consistent **Provenance Badges** (`Witness`, `Dictionary`, `Reference`, `Algorithm`, `AI hypothesis`, `Human verified`, `Estimate`) across the UI.
  * **Modular Frontend:** Split monolithic 3,425-line `index.html` into `static/css/app.css` + 9 ordered JS modules (`core.js`, `sidebar.js`, `drawer.js`, `graphs.js`, `views_maps.js`, `views_mission.js`, `views_crosscultural.js`, `views_search.js`, `main.js`), syntax-validated via `scripts/check_js.py` (`esprima`).
  * **Corpus Expansion & Nightly Automation:** Added `rediscover expand` (`genizah` expanded to **538 docs**, `greek-galen` expanded to **59 Greek works / 1.55M tokens**), `rediscover rebuild-all`, `rediscover nightly` + opt-in Windows Task Scheduler installer (`scripts/register_nightly_task.ps1`), and `--domain`/`--dict-status` flags on `rediscover analyze`.
* **Research Memory Timeline, Evidence-Aware Staleness, Meaningful Evolution History & Workbench *(Done)*:**
  * **Rebuild-Proof Activity Timeline & Seen Memory (`🧠 Timeline` tab):** Logs timestamped cluster views, analyses, re-analyses, verifications, bookmarks, triage verdicts, witness comparisons, and personal notes in `activity_log` + `cluster_notes` (mirrored to `CurationVault` & `curation_export.json`); adds `👁` seen indicators, `Hide seen` & `Stale only` sidebar filters, and a collapsible **"What Changed Since Your Last Visit?" Digest Banner**.
  * **Evidence-Aware Staleness & Substantive Evolution Gate (`src/rediscover/core/memory.py`, `src/rediscover/core/evolution.py`, `rediscover stale`):** Snapshots corpus/synonym/bridge/dictionary evidence on every dossier to flag stale analyses whenever new cross-references appear (`131 / 179` existing pre-snapshot dossiers immediately surfaced with fresh explicit synonyms, Genizah slips, or cross-lingual bridges). Re-analyzing feeds explicit synonyms into the prompt and compares OLD vs. NEW — **preserving the previous interpretation in `dossier_revisions` (`v1 → v2`) ONLY when a fact or nuance actually evolves**, while silently discarding mere stylistic rephrasings.
  * **Researcher Workbench:** Auto-saving searchable **Personal Scratchpad Notes**, **`✨ Daily 5`** guided warm-up queue, docked **Pinned Workbench Tray** (up to 5 terms across languages), **Side-by-Side Cluster Comparator** (`⚖️ Compare Two Words`), and 1-click **Citation-Ready Markdown / Obsidian Research Card** export (`📋 Copy MD`).
  * **Per-Manuscript "Solve & Complete" Workbench & Co-Occurring Hotspot Plans (`📜 Manuscripts` tab, `src/rediscover/core/manuscripts.py`):** Per-manuscript completion progress bars (`Verified` + `AI Analyzed` vs. `Open`), sortable by closest-to-100%, most unsolved, or densest **Mystery Hotspot Passages** (2+ open unknowns appearing close together in the same passage, highlighted inline), cross-linked sister manuscripts bridged via shared open words, and 3 Autonomous Researcher plan strategies (`Balanced`, `🔥 Co-Occurring Unknown Hotspots`, and `📜 Complete a Manuscript`).

---

### Phase 7 — 4,000-Year Near Eastern, North African & Anatolian Expansion *(Roadmap TODO)*
Once we finish exploring and validating our current 4 live domains (`arabic_premodern`, `greek_ancient`, `latin_medieval`, `historical_technical`) + Syriac bridge:
1. **N-Way Cross-Lingual Engine & Explicit Multilingual Synonym Miner:** Generalize `cross_lingual.py` to auto-link *any* N ingested domains pairwise and automatically harvest explicit *"called in Persian / Berber / Greek / Syriac / Coptic / Turkish / Romance..."* synonym statements already embedded inside our ingested encyclopedias.
2. **Classical Persian (`persian_premodern`):** Reuse Arabic-script *rasm* & Kraken Muharaf to bridge the Indo-Persian → Arabic corridor (*Kitāb al-Abniya*, *Zakhīra-yi Khwārazmshāhī*).
3. **Babylon (`akkadian_babylonian` via ORACC/BabMed) & Ancient Egypt (`egyptian_coptic` via TLA *Papyrus Ebers* + Coptic Scriptorium):** Push First-Mention propagation back to **1800–1550 BCE** with botanical/mineral determinatives (`Ú`/`NA₄`).
4. **Hebrew & Jewish Medicine (`hebrew_medieval`), Ottoman Turkish (`ottoman_turkish`), and Maghrebi / Amazigh / North African IIIF MSS** (expanding Kraken + Gemini Vision HTR onto Maghrebi, Hebrew, and Ottoman hands).
5. **Anatolian & Caucasus Rosetta Stones:** Bronze Age **Hittite** (`TLHdig`) and Middle **Armenian** (*Amirdovlat of Amasia*'s 6-language pharmacopoeia).
6. **Neural Topic Modeling (`BERTopic` + `Qwen3-Embedding-8B` — Exploratory):** Optional passage-level thematic clustering complementing Rediscover's word-level philological microscope:
   * **Multilingual Cross-Corpus Topics:** Embed Arabic, Greek, and Latin passages into one shared semantic space to group recipes/ailments across languages (amplifying non-cognate translation discovery).
   * **Topics Over Time & Regional Trends:** Use BERTopic's `topics_over_time()` and `topics_per_class(region)` to discover emergent medical/culinary/alchemical themes without hand-curated taxonomies.
   * **Context Fingerprints & Homograph Signals:** Attach passage topic distributions to `★ Not in Official Dictionaries` mystery clusters and auto-filter non-medical chapters inside broad encyclopedias.
