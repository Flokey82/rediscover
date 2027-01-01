# Rediscover Corpus & License Atlas

> **Master inventory of every HTR/OCR training dataset, base model checkpoint, reference text corpus, and candidate expansion archive known to Rediscover — with verified URLs, split `annotation_license` vs. `image_license` tracking, and commercial-safety status.**
>
> **Living Document Rule:** Whenever a new dataset, archive, or base checkpoint is discovered, evaluated, ingested, or used in training, add or update it here alongside [`src/rediscover/ocr/datasets/default_registry.yaml`](../src/rediscover/ocr/datasets/default_registry.yaml) and [`data/corpora_htr/CATALOG.json`](../data/corpora_htr/CATALOG.json).

---

## 1. Dual-Layer License Policy & Release Buckets

1. **Always Separate Annotation Rights from Image Rights:**
   - **`annotation_license`**: Publisher license on transcriptions, baselines, line polygons, and XML/Parquet packaging.
   - **`image_license`**: Holding-library or publisher license on the underlying manuscript scans / IIIF images.
   - **`effective_license`**: Strictest combined license across `(base_model_license, all annotation_licenses, all image_licenses)`, enforced programmatically by `compute_effective_model_license()` and `validate_hf_release_target()` in [`src/rediscover/ocr/datasets/registry.py`](../src/rediscover/ocr/datasets/registry.py).
2. **Conservative Commercial-Safe Gate:** A dataset or model is marked `commercial_safe: true` **only** when the base checkpoint, every annotation layer, and every image source carry unambiguously commercial-compatible licenses (`CC0-1.0`, `PDM`, `MIT`, `BSD`, `Apache-2.0`, `CC-BY-*`, or `CC-BY-SA-*`). Institutional clickwrap/non-commercial scan terms (CUDL, Digital Bodleian, JTS/Figgy, DigiVatLib, BnF Gallica, Internet Culturale, Italian state libraries) are treated as **Non-Commercial (`NC`)**.
3. **Hugging Face & Zenodo Dual-Distribution Buckets:**
   - **[`frohrweck/rediscover-models`](https://huggingface.co/frohrweck/rediscover-models)** — Strictly commercial-compatible checkpoints (`Apache-2.0` / `CC-BY-4.0` / `CC-BY-SA-4.0`), ONNX routers, and zero-leakage lexicons.
   - **[`frohrweck/rediscover-models-nc`](https://huggingface.co/frohrweck/rediscover-models-nc)** — Non-Commercial research specialists (`CC-BY-NC-4.0` / `CC-BY-NC-SA-4.0`).
   - **[`frohrweck/rediscover-hebrew-genizah-nc`](https://huggingface.co/frohrweck/rediscover-hebrew-genizah-nc)** — Cairo Genizah & BiblIA medieval Hebrew specialists (`CC-BY-NC-SA-4.0`).
   - **Public Transcript & Benchmark Datasets (Dual-Published on Hugging Face + Zenodo DOI):** Every public dataset released to Hugging Face (`frohrweck/*`) is also deposited on **Zenodo** to mint a permanent citable DOI (`CITATION.cff` + `.zenodo.json` + `SHA256SUMS.txt`), with Layer 1 diplomatic HTR (`human_verified: false`, zero restricted scan redistribution) kept strictly separate from Layer 2 LLM enrichments:
     - **ÖNB *Fuggerzeitungen* Full 27-Volume HTR Corpus (`Cod. 8949–8975`, `1568–1605`, `v1.0`):** `39,457` canvases · `6,029,008` words · zero raw ÖNB images · `CC-BY-4.0` transcripts + ÖNB IIIF links — **Zenodo DOI:** https://doi.org/10.5281/zenodo.25727828 · **Hugging Face:** https://huggingface.co/datasets/frohrweck/fuggerzeitungen-htr
4. **Source Code & Synthetic Pipeline (`Apache-2.0`):**
   - All Rediscover source code in `src/` (including `src/rediscover/ocr/synthetic/` and `src/rediscover/ocr/synth_lab/`) is `Apache-2.0` with **zero binary textures, stain images, or third-party fonts bundled in Git**.
   - Optional local runtime-harvested asset caches (`data/synthetic_assets/`, `data/synth_substrate_library/`, `data/synth_living_font_priors/`) inherit the licenses of whichever scans were fed to them; always build shared/commercial-safe caches with `--commercial-safe-only` / `CC0`/`CC-BY` scans only.

---

## 2. Active & Ingested HTR Ground-Truth Corpora (By Script Family)

### 2.1 Hebrew & Judaeo-Arabic

| Corpus ID / Name | Source URL / DOI | Annotation License | Image License | Effective License | Commercial-Safe | Format & Volume | Used In |
|---|---|---|---|---|---|---|---|
| **Princeton Geniza Project (`pgp-text` / `pgp-metadata`) + CUDL / Bodleian / JTS IIIF** | https://github.com/princetongenizalab/pgp-text · https://github.com/princetongenizalab/pgp-metadata · CUDL / Figgy / Bodl. IIIF | `CC-BY-4.0` *(varies by export)* | `CC-BY-NC-3.0/4.0` (CUDL/Bodl.) · JTS Institutional NC (Figgy) | `CC-BY-NC-4.0` | **No** | `1,473` aligned Hebrew/JA fragments (`20,899` lines) + `162` Arabic fragments (`1,205` lines) | `hebrew_genizah_ft`, `hebrew_genizah_ppocrv6_ft`, `arabic_documentary_ft` |
| **`hebrew_biblia_med` (BiblIA Open Annotated Dataset)** | https://zenodo.org/records/5167263 | `CC-BY-NC-SA-4.0` | `CC-BY-NC-SA-4.0` (BnF bundled; BAV via DigiVatLib IIIF) | `CC-BY-NC-SA-4.0` | **No** | `202` BnF/BAV codex pages (`12,459` ALTO lines; Ashkenazi/Italian/Sephardi) | `hebrew_codex_biblia_ft`, `script_router` |
| **`hebrew_heocr_historical_cc0` (`HeOCR/*` Bundle)** | https://huggingface.co/datasets/HeOCR/hebrew-line-pairs-cc0 · `hebrew-ocr-vlm-train-v1` · `hebrew-handwriting-lines-v1` | `CC0-1.0` | `CC0-1.0` *(see per-row source metadata)* | `CC0-1.0` | **Yes** | `8,298` `CC0-1.0` lines (Vilna Talmud Rashi/Square, vocalized Tanakh photos, Bialik print, `3×` real `CC0` Hebrew handwriting; writer-disjoint test splits) | `hebrew_commercial_ppocrv6_ft` (`Apache-2.0`), Wave 6 `hebrew_print_apache_ppocrv6_ft` eval |

### 2.2 Arabic

| Corpus ID / Name | Source URL / DOI | Annotation License | Image License | Effective License | Commercial-Safe | Format & Volume | Used In |
|---|---|---|---|---|---|---|---|
| **`arabic_rasam2_extra` / `calfa-ai/RASAM-1 & 2`** | https://huggingface.co/datasets/calfa-ai/RASAM-2 · https://github.com/calfa-co/rasam-dataset | `Apache-2.0` | `Apache-2.0` | `Apache-2.0` | **Yes** | `8+` Maghrebi BULAC MSS (`2,953` train PAGE-XML lines + `744` parquet rows) | `arabic_documentary_ft`, `arabic_documentary_ppocrv6_ft_synth_v1`, `arabic_naskh_commercial_ppocrv6_ft`, `blla` |
| **`s13_arabic_agapet` (Agapet Christian Arabic)** | https://zenodo.org/records/15473122 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | Sinai / BnF Christian Arabic PAGE-XML (`Sin423`, `BnF Arabe 76`, `SA-418`) | `arabic_documentary_ft`, `arabic_documentary_ppocrv6_ft_synth_v1`, `arabic_naskh_commercial_ppocrv6_ft`, `blla_wave4_archival` |
| **`s13_arabic_haam` (HAAM Ancient Arabic MSS)** | https://zenodo.org/records/21627021 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | Hierarchical Naskh/Maghrebi/Kufi PAGE-XML | Registered / expansion pool |
| **`s13_arabic_muharaf_pagexml` (Muharaf Standard PageXML)** | https://zenodo.org/records/21453896 | `CC-BY-NC-SA-4.0` | `CC-BY-NC-SA-4.0` | `CC-BY-NC-SA-4.0` | **No** | `1,216` pages / `24,447` lines *(note: base model `14295489` is `CC-BY-4.0`, dataset `21453896` is `NC-SA`!)* | `arabic_documentary_ft`, `arabic_documentary_ppocrv6_ft`, Wave 12 `arabic_documentary_ppocrv6_ft_synth_v1` (`24.98%` unseen `RASM 2019`!), `blla_wave4_archival` |
| **`arabic_vml_moc` (VML-MOC Multi-Oriented & Curved Arabic)** | https://zenodo.org/records/3559038 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `30` heavily curved/skewed Arabic marginalia pages + `150` polygon/pixel label maps (`25.9 MB`, layout-only) | Ingested (`blla_wave8_commercial` curved Arabic pool) |

### 2.3 Ancient, Byzantine & Post-Byzantine Greek

| Corpus ID / Name | Source URL / DOI | Annotation License | Image License | Effective License | Commercial-Safe | Format & Volume | Used In |
|---|---|---|---|---|---|---|---|
| **`greek_palatine_anthology_10c` (`HTR_CPgr23`)** | https://gitlab.huma-num.fr/ecrinum/anthologia/htr_cpgr23 | `CC-BY-4.0` | `Public Domain Mark` (Heidelberg UB `diglit.3449`) | `CC-BY-4.0` | **Yes** | `70` 10th-c. Byzantine minuscule pages (`3,374` ALTO lines; `53` train / `8` eval) | `greek_byz_ren_commercial_ft` (v2), `greek_byz_ren_ft`, `script_router` |
| **`greek_eparchos_16c` (EPARCHOS)** | https://zenodo.org/records/4095301 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `120` 16th-c. Renaissance Greek pages (`21,254` PAGE-XML lines) | `greek_byz_ren_ft`, `blla_wave4_archival` |
| **`greek_stavronikita_14c` (No. 53)** | https://zenodo.org/records/5595669 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `54` 14th-c. Byzantine pages (`7,009` PAGE-XML lines) | `greek_byz_ren_ft` |
| **`greek_stavronikita_15c` (No. 114)** | https://zenodo.org/records/5578251 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `44` 15th-c. Byzantine pages (`6,942` PAGE-XML lines) | `greek_byz_ren_ft` |
| **`greek_stavronikita_79_16c` (No. 79)** | https://zenodo.org/records/5578136 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `40` 16th-c. Post-Byzantine pages (`5,654` PAGE-XML lines) | `greek_byz_ren_ft` |
| **`greek_vat2228_phil130`** | https://zenodo.org/records/22850225 | `CC-BY-SA-4.0` | `CC-BY-SA-4.0` *(XML-only locally)* | `CC-BY-SA-4.0` | **Yes** | `265` PAGE-XMLs (`10,905` lines; images fetched separately) | Vault / lexicon |
| **`greek_dresden_a151` (SLUB Cod. Dresden A.151)** | https://zenodo.org/records/17909605 | `CC-BY-4.0` | `Public Domain Mark` (SLUB Dresden IIIF) | `CC-BY-4.0` | **Yes** | `90` Byzantine Greek pages (`1,845` PAGE-XML lines; SLUB `PDM` images) | Ingested (`GPU-9` `greek_byz_ren_ppocrv6_ft` pool) |
| **`greek_patrologia_graeca_ccby` (Calfa Patrologia Graeca v2)** | https://zenodo.org/records/20008699 | `CC-BY-4.0` | `CC-BY-4.0` / 19c historical print `PDM` | `CC-BY-4.0` | **Yes** | `304` paired images + PAGE-XMLs (`406 MB` — closes missing Greek uppercase **`Ω`** & capitals!) | Ingested (`GPU-9` `greek_byz_ren_ppocrv6_ft` pool) |
| **`s13_greek_bnf1360` (Nomikos BnF Grec 1360)** | https://huggingface.co/datasets/nomikos-project/greek-manuscript-htr | `CC-BY-4.0` | `Gallica-BnF-Institutional-NC` | `CC-BY-NC-4.0` | **No** | 14th-c. Byzantine codex Parquet/PAGE-XML | `greek_byz_ren_ft v2` |
| **`greek_hpgtr_barocci` (HPGTR Bodleian Barocci)** | https://github.com/vivianpl/HPGTR | `CC-BY-NC-SA-3.0` | `CC-BY-NC-SA-3.0` | `CC-BY-NC-SA-4.0` | **No** | `70` pages (`1,768` lines) | `script_router` |
| **`greek_uncial_vaticanus_iiif` (`Vat.gr.1209/354`)** | https://digi.vatlib.it/view/MSS_Vat.gr.1209 | `none_router_only` | `DigiVatLib-Institutional-NC` | `CC-BY-NC-4.0` | **No** | `23` image-only Uncial folios | `script_router` (`greek_uncial` visual coverage) |
| **Zenon Papyri HTR Ground Truth (`greek_zenon_papyri_ccby`)** | https://zenodo.org/records/6565706 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `27` 3rd-c. BCE Ptolemaic papyri (`23` train / `4` held-out; `277` lines) | `greek_papyrus_ft`, `greek_papyrus_ppocrv6_ft`, Wave 12 `greek_papyrus_commercial_ppocrv6_ft_synth_v1` |
| **`s13_greek_helldate` (Hell-Date EGRAPSA)** | https://zenodo.org/records/15083590 (and `15083589`) | `CC-BY-NC-4.0` | `CC-BY-NC-4.0` | `CC-BY-NC-4.0` | **No** | `187` dated Hellenistic papyri (310–3 BCE) | `greek_papyrus_ft v2/v3`, `greek_papyrus_ppocrv6_ft`, Wave 12 `greek_papyrus_ppocrv6_ft_synth_v2` |
| **`w5_greek_icdar2023_papyri` (ICDAR 2023 Homer Papyri)** | https://zenodo.org/records/13825619 | `CC-BY-4.0` / competition terms | Mixed institutional holding-library terms (`NC`) | `CC-BY-NC-4.0` | **No** | `152` train + `34` test Homer *Iliad* papyri (`35,597` char boxes → `2,470` lines) | `greek_papyrus_ft v3`, `greek_papyrus_ppocrv6_ft`, Wave 12 `greek_papyrus_ppocrv6_ft_synth_v2` |

### 2.4 Classical Syriac

| Corpus ID / Name | Source URL / DOI | Annotation License | Image License | Effective License | Commercial-Safe | Format & Volume | Used In |
|---|---|---|---|---|---|---|---|
| **`syriac_onb_syr1` (ÖNB Cod. Syr. 1, 1545 CE Serto)** | https://zenodo.org/records/14714089 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `140` paired pages (`2,869` PAGE-XML lines) | `syriac_codex_ft`, `blla_wave4_archival` |
| **`syriac_stmarks_36_12c` (St. Mark's MS 36, 12th-c. Estrangelo)** | https://zenodo.org/records/18157525 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `133` paired pages (`17,836` unique lines in PAGE+ALTO) | `syriac_codex_ft`, `blla_wave4_archival` |
| **`s13_syriac_alqosh65` (Nomikos East Syriac Alqosh 65)** | https://huggingface.co/datasets/nomikos-project/syriac-manuscript-htr | `CC-BY-4.0` | `Holding-Collection-Institutional-NC` | `CC-BY-NC-4.0` | **No** | 19th-c. East Syriac PAGE-XML/Parquet | `syriac_codex_ft v3` |

### 2.5 Medieval Latin, Romance & Early Modern European

| Corpus ID / Name | Source URL / DOI | Annotation License | Image License | Effective License | Commercial-Safe | Format & Volume | Used In |
|---|---|---|---|---|---|---|---|
| **`CATMuS/medieval` (`latin_catmus_*`)** | https://huggingface.co/datasets/CATMuS/medieval | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | Caroline/Textualis/Humanistica/Hybrida/Cursiva subsets (`1,000+` cached lines) | `script_atlas`, `script_router`, Living Font |
| **`em_catmus_modern_multilang` (`CATMuS/modern`)** | https://huggingface.co/datasets/CATMuS/modern | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `371` stratified 16th–19th c. European lines | `script_router` |
| **`latin_onb_2160_9c_carol` (ÖNB Cod. 2160, 9th c.)** | https://zenodo.org/records/7467027 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `35` pages (`11,257` PAGE-XML lines) | `script_router`, Living Font prior |
| **`latin_onb_473_1239_carol` (HTR Winter School 2023/24 ÖNB Cod. 473/1239)** | https://zenodo.org/records/10610704 | `CC-BY-4.0` | `Public Domain Mark` (ÖNB Vienna) | `CC-BY-4.0` | **Yes** | `46` ÖNB Carolingian Latin images + XMLs (`86 MB`) | Ingested (`latin_medieval` Caroline pool) |
| **`latin_onb_3445_piccolomini_15c` (HTR Winter School 2025: Piccolomini ÖNB 3445, Cosmas ÖNB 508, BSB Clm 476, Prague NKP)** | https://zenodo.org/records/17911438 | `CC-BY-4.0` | `Public Domain Mark` / `CC-BY-4.0` (ÖNB, BSB, NKP) | `CC-BY-4.0` | **Yes** | `236` images + `252` XMLs (`198 MB` — Vienna Renaissance Humanist Latin & Central European chronicles!) | Ingested (`western_humanist_16c` & `latin_medieval` pool) |
| **`latin_onb_3891_13c` (ÖNB Cod. 3891, 13th c.)** | https://zenodo.org/records/7467249 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `14` pages (`3,415` lines) | `script_router`, Living Font prior |
| **`latin_paris_bible_gothic` (Paris Bible Project)** | https://github.com/parisbible/ground_truth | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `19` 2-column Gothic Bible pages (`1,700` lines) | `script_router`, Living Font prior |
| **`italian_htromance_med` (HTRomance Medieval Italian)** | https://github.com/HTRomance-Project/medieval-italian | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `61` 12th–15th c. Italian/Venetian pages (`5,912` XML lines) | `script_router`, Living Font |
| **`em_gwalther_16c_humanist` (Rudolf Gwalther 16c)** | https://zenodo.org/records/4780947 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `142` pages (`34,546` ALTO lines) | `western_early_modern_ft`, `western_humanist_16c_ppocrv6_ft`, `zurich_reformation_16c_ppocrv6_ft_synth_v1`, `blla_wave4_archival` |
| **`em_bullinger_lat_deu_16c` (Bullinger HTR)** | https://github.com/pstroe/bullinger-htr | `CC-BY-SA-4.0` | `CC-BY-SA-4.0` | `CC-BY-SA-4.0` | **Yes** | 7-zip full Latin/ENHG correspondence (`12,000+` train lines across `2,802` letters) | `western_early_modern_ft v3`, `western_humanist_16c_ppocrv6_ft`, `zurich_reformation_16c_ppocrv6_ft_synth_v1` |
| **`s13_french_cremma17` (CREMMA-MSS-17)** | https://zenodo.org/records/10813666 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | 17th-c. French correspondence PAGE-XML | `european_vernacular_em_ft` |
| **`s13_french_cremma18` (CREMMA-MSS-18)** | https://zenodo.org/records/10813111 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | 18th-c. French PAGE-XML | `european_vernacular_em_ft` |
| **`em_italian_episearch_18c` (EpiSearch 1705–1709)** | https://github.com/vedph/episearch-htr | `CC-BY-SA-4.0` | `CC-BY-NC-SA-3.0` (Internet Culturale) | `CC-BY-NC-SA-4.0` | **No** | `35` pages (`17` paired ALTO / `296` lines) | `european_vernacular_em_ft` *(drop for commercial build)* |
| **`bentham_en_19c` (`dronefreak/Bentham-HTR`)** | https://huggingface.co/datasets/dronefreak/Bentham-HTR | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `4,500` staged train lines (`default/train-00000.parquet`) + strictly disjoint held-out `test-00000.parquet` (18c–19c English HW) | Wave 11 `modern_cursive_ppocrv6_ft` (`v3` commercial) + External OOD Gauntlet |
| **`latin_transcriboquest_2025`** | https://zenodo.org/records/17062009 | `CC-BY-NC-SA-4.0` | `CC-BY-NC-SA-4.0` | `CC-BY-NC-SA-4.0` | **No** | `36` pages (`6` ALTO / `549` lines) | `script_router` |
| **`em_english_sloane_17c` (Sloane Lab 1680–1750)** | https://github.com/sloanelab-org/HTR-Model | `CC-BY-NC-SA-4.0` | `CC-BY-NC-SA-4.0` *(XML-only locally)* | `CC-BY-NC-SA-4.0` | **No** | `195` PAGE-XMLs (`7,372` lines) | Vault / lexicon |

### 2.6 Historic German (*Kanzleischrift* & *Kurrent*) & Commercial Archival Layout

| Corpus ID / Name | Source URL / DOI | Annotation License | Image License | Effective License | Commercial-Safe | Format & Volume | Used In |
|---|---|---|---|---|---|---|---|
| **Königsfelden Charters (`dh-unibe`)** | https://huggingface.co/datasets/dh-unibe/image-text_koenigsfelden-charters-post-1500 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `225+` 16th–17th c. ENHG charters (`4,518` lines) | `german_kanzlei_ft`, Wave 11 `german_kanzlei_commercial_ppocrv6_ft`, `blla_wave4_archival` |
| **`s13_german_bbaw_kanzlei` (BBAW Regesta Imperii 15c)** | https://zenodo.org/records/21257167 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | 15th-c. ENHG diplomatic chancery PAGE-XML | `german_kanzlei_ft v2`, Wave 11 `german_kanzlei_commercial_ppocrv6_ft` |
| **`s13_german_bbaw_waterdamaged` (BBAW Water-Damaged)** | https://zenodo.org/records/21438740 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | 15th-c. water-damaged ENHG PAGE-XML | `german_kanzlei_ft v2`, Wave 11 `german_kanzlei_commercial_ppocrv6_ft`, eval pack |
| **`s13_german_icfhr2016_kanzlei` (Ratsprotokolle 1470–1805)** | https://zenodo.org/records/1297399 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | ICFHR 2016 German chancery PAGE-XML | `german_kanzlei_ft v2`, Wave 11 `german_kanzlei_commercial_ppocrv6_ft` |
| **Historisches Grundbuch Basel (`dh-unibe`)** | https://huggingface.co/datasets/dh-unibe/image-text_historisches-grundbuch-basel_xix-xx | `MIT` | `MIT` | `MIT` | **Yes** | `300+` 19th-c. Basel Kurrent pages (`4,503` lines) | `german_kurrent_ft`, `german_kurrent_ppocrv6_ft` |
| **`s13_german_dresden_kurrent` (Dresdner Hofdiarien 1673)** | https://zenodo.org/records/15303243 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | Late 17th-c. Saxon *Kanzleikurrent* PAGE-XML | `german_kurrent_ft v2`, `german_kurrent_ppocrv6_ft` |
| **`german_dresden_hofdiarium_1665` & `1653` (SLUB Mscr.Dresd.K.80/K.113)** | https://zenodo.org/records/14356190 · https://zenodo.org/records/15303398 | `CC-BY-4.0` | `Public Domain Mark` (SLUB Dresden) | `CC-BY-4.0` | **Yes** | `22` paired JPG + PAGE-XML pages (`532` lines — triples 17c early Kurrent sub-style!) | `german_kurrent_ppocrv6_ft` |
| **`german_semper_manuscripts_19c` & `german_semper_proofs_19c` (Gottfried Semper, ETH Zürich)** | https://zenodo.org/records/21257417 · https://zenodo.org/records/21168640 | `CC-BY-4.0` | Open IIIF (`iiif.gta.arch.ethz.ch`, pre-1879 public-domain originals) | `CC-BY-4.0` | **Yes** | `3,012` PAGE-XML pages (`85,572` slanted Kurrent + `71,745` mixed Kurrent+Print lines!) | `german_kurrent_ppocrv6_ft` |
| **`german_scads_handwriting_ccby` (ScaDS.AI Leipzig German Handwriting)** | https://huggingface.co/datasets/dronefreak/ScaDS-German-Handwriting | `CC-BY-4.0` | `CC-BY-4.0` (original Leipzig collection) | `CC-BY-4.0` | **Yes** | `11,819` modern German handwriting lines (`94 MB` Parquet, `775+` pp — rich in `Ä Ö Ü Q X Y` & modern symbols!) | Wave 10/11 `modern_cursive_ppocrv6_ft` |
| **`layout_cbad2017_complex` (ICDAR 2017 cBAD Complex Track)** | https://zenodo.org/records/257972 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `270` Complex Train archival pages (`7,102` lines; tables, ledgers, marginalia, bifolia) | `blla_wave6_commercial`, `blla_wave10_commercial` |
| **`layout_catmus_med_seg_ccby` (CATMuS Medieval Segmentation — Commercial Slice)** | https://huggingface.co/datasets/CATMuS/medieval-segmentation | `CC-BY-4.0` | Filtered to `40` verified `PDM`/`CC0`/`CC-BY` MSS (BSB, SBB, UPenn OPenn, BL, KBR, BNE — excluding Gallica/Vatican/NC!) | `CC-BY-4.0` | **Yes (filtered)** | `488` commercial-safe pages (`train+dev` metadata ingested) with **`203` `DropCapitalZone` illuminated initial polygons** | `blla_wave8/10_commercial` illuminated initial pool |
| **`layout_horae_lsv2` (HORAE-LSv2 Books of Hours Metadata & Labels)** | https://zenodo.org/records/16919911 | `CC-BY-4.0` | Mixed (`53+` Harvard/Stanford/UBC/Walters `CC0`/`PDM` vs. `214` Gallica NC & `288` IRHT) | `CC-BY-4.0` *(filtered)* / `NC` *(full)* | **Yes (filtered)** | `555` annotated pages (`2,917` ornamented + `600` simple + `25` historiated initials; `163+` verified commercial on Harvard/Stanford/UBC alone!) | Illuminated initial layout pool *(full `images.zip` held NC)* |
| **`s13_german_kurrent_19c_swiss` (Swiss Federal Council 1848–1903)** | https://zenodo.org/records/4746341 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | 19th-c. Swiss Kurrent PAGE-XML | `german_kurrent_ft v2`, `german_kurrent_ppocrv6_ft`, Wave 11 `modern_cursive_ppocrv6_ft` |
| **`german_stabs_ratsbuch_16c` (StABS Ratsbuch O 10)** | https://zenodo.org/records/5153263 | `CC-BY-NC-SA-4.0` | `CC-BY-NC-SA-4.0` | `CC-BY-NC-SA-4.0` | **No** | `201` paired pages (`16,742` ALTO lines) | Vault / router *(excluded from commercial `german_kanzlei_*`)* |

### 2.7 Coptic, Armenian, Ethiopic / Ge'ez & Sanskrit Devanagari

| Corpus ID / Name | Source URL / DOI | Annotation License | Image License | Effective License | Commercial-Safe | Format & Volume | Used In |
|---|---|---|---|---|---|---|---|
| **`coptic_bl_or6801_pdm` (British Library `Or. 6801` × `CopticScriptorium`)** | https://bl.digirati.io/iiif/ark:/81055/vdc_100171516337.0x000001 · https://github.com/CopticScriptorium/corpora | `CC-BY-SA-4.0` | `Public Domain Mark 1.0` (BL) | `CC-BY-SA-4.0` | **Yes** | `42` 10th-c. Sahidic parchment folios (`ff. 1r–21v`, `873` monotonically aligned lines; folio-disjoint split `696/39/138`; zero NC scans!) | `coptic_commercial_ft`, Wave 12 **`coptic_commercial_ppocrv6_ft_synth_v1`** (`5.28%` BL / `35.80%` 0-shot `SCAM-A`, default `coptic_codex`!) |
| **SCAM-A & `s13_coptic_scam_b` (`blowing-up-groundhogs/scam`)** | https://huggingface.co/datasets/blowing-up-groundhogs/scam | `CC-BY-4.0` | `DigiVatLib` (SCAM-A) / `Italian-State-Library-NC` (SCAM-B Napoli) | `CC-BY-NC-4.0` | **No** | SCAM-A `~1.4k` Sahidic lines; SCAM-B `1,795` annotations only | `coptic_codex_ft` (NC) & zero-shot OOD eval for commercial Coptic |
| **Nomikos Armenian (`nomikos-project/armenian-manuscript-htr`)** | https://huggingface.co/datasets/nomikos-project/armenian-manuscript-htr | `CC-BY-4.0` | `Gallica-BnF-Institutional-NC` / UCLA (`nomikos-mixed`) | `CC-BY-NC-4.0` | **No** | `~1,704` train + `313` test lines (BnF Arm. 172 *Bolorgir* + UCLA MS 72 *Notrgir*) | `armenian_codex_ft`, `armenian_codex_ppocrv6_ft` |
| **`htru_armenian_dulaurier` / `armenian_dulaurier_calfa` (Calfa Dulaurier Armenian GT)** | https://github.com/calfa-co/datalab-dulaurier | `Apache-2.0` | `Gallica-BnF-Institutional-NC` (BnF Datalab fonds Dulaurier) | `CC-BY-NC-4.0` *(XML `Apache-2.0`)* | **No (images NC)** | `42` XMLs / `1,583` text blocks — adds `ֆ` (`24×`) & lifts uppercase capitals `17 → 28/38`! | Ingested (NC Armenian pool & `Apache-2.0` lexicon) |
| **HHD-Ethiopic (`OCR-Ethiopic/HHD-Ethiopic` / `ethiopic_hhd_full_train_ccby`)** | https://huggingface.co/datasets/OCR-Ethiopic/HHD-Ethiopic · https://zenodo.org/records/7978722 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | **`57,374` train lines** (`train_raw/train_gt.txt`, extracted!) + `22,310` held-out `test_18th`/`test_rand` lines | `ethiopic_geez_ft`, `ethiopic_geez_ppocrv6_ft` |
| **MIDF-eGangotri Sanskrit (`AtharvBhujade/midf-egangotri-sanskrit`)** | https://huggingface.co/datasets/AtharvBhujade/midf-egangotri-sanskrit | `other` on HF *(eGangotri upstream `CC0-1.0`; kept NC conservatively)* | `other` / `CC0-1.0` | `CC-BY-NC-4.0` *(conservative)* | **No** | `11,001` pothī lines across `18` MSS (`M00635`/`M00640`/`M00661` held out) | `sanskrit_devanagari_ft`, Wave 6 `sanskrit_devanagari_pothi_ppocrv6_ft` |
| **`s13_sanskrit_himalaya` (`himalaya-ai/devanagari_ocr_dataset`)** | https://huggingface.co/datasets/himalaya-ai/devanagari_ocr_dataset | `Apache-2.0` *(aggregates 7 public datasets)* | `Apache-2.0` *(verify sub-corpora for raw crop redistribution)* | `Apache-2.0` | **Yes** | `4,437` QC-filtered document lines | `sanskrit_devanagari_apache_ft`, `sanskrit_devanagari_ccby_ft` |

### 2.8 Persian (*Nastaʿlīq*), Urdu, Ottoman Turkish, Classical Tibetan & Glagolitic

| Corpus ID / Name | Source URL / DOI | Annotation License | Image License | Effective License | Commercial-Safe | Format & Volume | Used In |
|---|---|---|---|---|---|---|---|
| **`persian_hpmd_nc` (HPMD Persian Manuscripts)** | https://github.com/saeed5959/persian_handwritten_dataset | `CC-BY-NC-4.0` | `CC-BY-NC-4.0` | `CC-BY-NC-4.0` | **No** | `223` *Nastaʿlīq* pages (`2,576` train / `350` val / `734` test PAGE-XML lines) | `persian_nastaliq_ppocrv6_ft` (NC), Router v2/v5 `persian_nastaliq`; **strictly zero-shot eval ONLY** for Wave 12C commercial Persian |
| **`nastaliq_nust_uhwr` (NUST-UHWR Offline *Nastaʿlīq*)** | https://zenodo.org/records/21674269 | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `10,605` unconstrained handwritten *Nastaʿlīq* JPG lines + TSV GT (`8,483` train / `1,061` val / `1,061` test — closes `گ`, `ئ`, `ؤ`, `۰–۹` & all 7 symbols!) | Wave 12 **`urdu_nastaliq_commercial_ppocrv6_ft`** (`16.56%` CER!) & Wave 12C **`persian_nastaliq_commercial_ppocrv6_ft_synth_v1`** (`27.65%` 0-shot `HPMD`, `CC-BY-4.0`!) |
| **`ottoman_makhzan_nc` (OpenITI MAKHZAN Ottoman)** | https://zenodo.org/records/19861912 · https://huggingface.co/datasets/OttomanNLP/OpenITI-MAKHZAN-Ottoman-Lines | `CC-BY-NC-SA-4.0` | `CC-BY-NC-SA-4.0` | `CC-BY-NC-SA-4.0` | **No** | `3,145` train / `348` val / `142` official test diplomatic Arabic-script lines | `ottoman_riqah_ppocrv6_ft`, Router v2/v5 `ottoman_riqah` |
| **`ottoman_akis_apache` (OttomanNLP Akis)** | https://huggingface.co/datasets/OttomanNLP/Akis-Ottoman-Dataset | `Apache-2.0` | `Apache-2.0` | `Apache-2.0` | **Yes** | `8,036` Ottoman handwritten line images (Latinized Turkish text) | Router v2/v5 `ottoman_riqah` visual strips *(not diplomatic Arabic-script HTR)* |
| **`tibetan_openpecha_odcby` (OpenPecha Pan-Tibetan Pecha Corpora)** | https://huggingface.co/datasets/openpecha/OCR-Lhasakanjur · `OCR-Betsug` · `OCR-Drutsa` | `ODC-By-1.0` | `CC0-1.0` | `CC-BY-4.0` *(with `CATMuS` base)* / `ODC-By-1.0` | **Yes** | `12,000` balanced *Uchen* + *Betsug/Ume* + *Drutsa* lines (`4,500`/`3,750`/`3,750` train + `900` val + `500` held-out) | `tibetan_pecha_ccby_ft`, `tibetan_pecha_ppocrv6_ft` |
| **`tibetan_bdrc_open` (BDRC Script Cls + OCR Diagnostic)** | https://huggingface.co/datasets/BDRC/tibetan-script-classification-benchmark · https://huggingface.co/datasets/BDRC/tibetan-ocr-diagnostic-benchmark | `MIT` / `CC0-1.0` | `CC0-1.0` | `MIT` / `CC0-1.0` | **Yes** | `480` pages across 6 Tibetan scripts (`MIT`) + `604` Uchen lines (`CC0-1.0`) + ERC-TibSchol Zenodo `10450635` (`CC0-1.0`) | Router v2/v5 `tibetan_uchen`, Tibetan eval benchmark |
| **`glagolitic_open` (DigiVatLib `Borg.ill.4` + Glago01)** | https://zenodo.org/records/7755504 · https://digi.vatlib.it/view/MSS_Borg.ill.4 | `CC-BY-2.0` | `Public-Domain` / DigiVatLib IIIF | `CC-BY-2.0` | **Yes** | `20` Croatian angular Glagolitic folios (`15` train / `5` eval) + `glago01_best.mlmodel` | `slavonic_glagolitic`, Router v2/v5 `glagolitic` |

### 2.9 Wave 11 External Zero-Shot OOD Benchmark Gauntlet (`scripts/stage_external_ood_gauntlet.py`)

Strictly held-out external ground-truth evaluation splits staged in `data/eval/external_ood_gauntlet_20261227/` for zero-leakage reality-check benchmarking (**never mixed into training unless explicitly marked commercial-safe with disjoint splits**, e.g. `bentham_en_19c`):

| Benchmark ID / Name | Source URL / DOI | License | Commercial-Safe? | Scope & Role |
|---|---|---|---|---|
| **`rasm2019_bl_arabic_sci` (RASM 2019 BL Arabic Science)** | https://zenodo.org/records/19354570 | `CC-BY-SA-4.0` | **Yes** *(kept strictly unseen eval)* | British Library medieval Arabic scientific & medical PAGE-XML (`255L` OOD benchmark; Wave 12 `arabic_documentary_ppocrv6_ft_synth_v1` hit **`24.98%`** nodia CER) |
| **`read2016_bozen_habsburg` (READ 2016 Bozen Ratsprotokolle)** | https://zenodo.org/records/218236 | `CC-BY-4.0` | **Yes** *(kept strictly unseen eval)* | 15th–19th c. Habsburg Tyrol / Stadtarchiv Bozen German chancery PAGE-XML (`400L` OOD benchmark for `german_kanzlei_*`) |
| **`paderov_czech_15c` (Padeřov Bible 1432–1435)** | https://zenodo.org/records/7467034 | `CC-BY-4.0` | **Yes** *(kept strictly unseen eval)* | 15th-c. Bohemian Czech Gothic manuscript PAGE-XML (Central European OOD test) |
| **`bentham_en_19c` (`dronefreak/Bentham-HTR` test split)** | https://huggingface.co/datasets/dronefreak/Bentham-HTR | `CC-BY-4.0` | **Yes** | Held-out `test-00000.parquet` (`400L` eval, strictly disjoint from Wave 11 `train-00000.parquet`) |
| **`iam_en_20c` (`Teklia/IAM-line`)** | https://huggingface.co/datasets/Teklia/IAM-line | Academic NC *(eval-only)* | **No (eval-only)** | 20th-c. modern English unconstrained handwriting (`test.parquet`, `400L` OOD) |
| **`rimes_fr_20c` (`Teklia/RIMES-2011-line`)** | https://huggingface.co/datasets/Teklia/RIMES-2011-line | Academic Eval *(eval-only)* | **No (eval-only)** | 20th-c. modern French handwritten correspondence (`test.parquet`, `400L` OOD) |
| **`khatt_ar_hw` (`Teklia/KHATT_v1.0`)** | https://huggingface.co/datasets/Teklia/KHATT_v1.0 | Academic Eval *(eval-only)* | **No (eval-only)** | Modern unconstrained Arabic handwriting (`400L` OOD benchmark) |
| **`fraktur_impresso_eu` (`impresso-project/frakturline-testset`)** | https://huggingface.co/datasets/impresso-project/frakturline-testset | `CC-BY-NC-4.0` *(eval-only)* | **No (eval-only)** | `250` European German/French/Luxembourgish historical Fraktur newspaper lines |
| **`typewriter_ussr_20c` (`technocreep/ussr_typewriter_ocr_bench`)** | https://huggingface.co/datasets/technocreep/ussr_typewriter_ocr_bench | Unstated *(eval-only)* | **No (eval-only)** | 20th-c. archival Cyrillic typewriter lines OOD check |

### 2.10 Active Research Transcription Archives (Inference-Only — NEVER Trained Into Public Weights)

Primary historical archives being transcribed with Rediscover's HTR pipeline to produce open research datasets (diplomatic transcripts, TEI/CMIF correspondence exports, and social graphs) while keeping raw institutional scans strictly local:

| Archive / Collection | Source IIIF / Catalog URL | Raw Image Rights | Exported Transcript & Metadata License | Scale & Status |
|---|---|---|---|---|
| **ÖNB *Fuggerzeitungen* (`Cod. 8949–8975`, `1568–1605`)** | https://digital.onb.ac.at/ · ÖNB IIIF v3 (`api.onb.ac.at/iiif/presentation/v3/1000...`) | **`ONB-Rights-Inquiry-Required`** — local transient research cache ONLY (`data/scans/fuggerzeitungen_corpus/`, auto-pruned `<80 GB` free); **NEVER redistributed or used to train sharable weights** | **`CC-BY-4.0`** (`human_verified: false`, linked via ÖNB IIIF canvas URIs + correspondence JSONL, TEI-CMIF, GraphML & Data Package) | **27 volumes · `39,457` canvases** (Layer 1 Zenodo DOI `10.5281/zenodo.25727828` published; Layer 2 OpenRouter `Gemma-4-31B` EN+DE running across Batches 1–4) |
| **Vatican Apostolic Library *Avvisi di Roma / Urbino* (`Urb.lat.1038–1113`, `1554–1648`)** | https://digi.vatlib.it/mss/Urb.lat · DigiVatLib IIIF | **`BAV-DigiVatLib-Institutional`** (`Images Copyright Biblioteca Apostolica Vaticana`) — local research cache ONLY (`data/corpora_htr/vatican_avvisi_urblat/`, `cache_only_no_image_redistribution: true`); **NEVER redistributed or used to train sharable weights** | **`CC-BY-4.0`** (`human_verified: false` Layer 1 transcripts + DigiVatLib IIIF URIs; Layer 2 translations separate) | **75 live volumes · `65,962` canvases** (`65` color single-page + `10` B&W microfilm spreads; polite pre-download active; `vatican_watermark.py` in-memory suppressor verified) |
| **ZB Zürich *Rudolf Gwalther Correspondence, Thesaurus Hottingerianus, Wickiana & Simler Index* (`1535–1587+`)** | https://www.e-manuscripta.ch/ · ZB Zürich IIIF v2 (`e-manuscripta.ch/i3f/v20/<vlid>/manifest`) | **`PDM 1.0`** (`Public Domain Mark 1.0` verified per-volume via OAI-PMH `dc:rights` & IIIF manifest; `Ms D 152` poetry GT strictly excluded for zero-leakage) | **`CC-BY-4.0`** (`human_verified: false` Layer 1 transcripts + persistent `doi/10.7891/e-manuscripta-*` & IIIF URIs; Layer 2 EN+DE translations separate) | **71 / 71 volumes PUBLISHED (`22,020` canvases · `4,178,248` words · `0.9605` med conf)** — L1 [Zenodo `10.5281/zenodo.25864457`](https://doi.org/10.5281/zenodo.25864457) · [HF `gwalther-simler-zurich-htr`](https://huggingface.co/datasets/frohrweck/gwalther-simler-zurich-htr) \| L2 [Zenodo `10.5281/zenodo.25864462`](https://doi.org/10.5281/zenodo.25864462) · [HF `gwalther-simler-zurich-enrichment`](https://huggingface.co/datasets/frohrweck/gwalther-simler-zurich-enrichment) (`16,083` EN+DE blocks · `38,833` nodes · `42,540` TEI-CMIF) |

### 2.11 16th–18th c. Italian Baroque HTR Training Corpora (Ingested Dec 2026)

| Corpus ID / Name | Source URL / DOI | Annotation License | Image License | Effective License | Commercial-Safe | Format & Volume | Used In |
|---|---|---|---|---|---|---|---|
| **`italian_rinuccini22_17c` (*Rinuccini 22*, Basilio Brollo da Gemona, `1648–1704`)** | https://zenodo.org/records/19573561 | `CC-BY-4.0` | `CC-BY-4.0` (Florence BML, published with library permission) | `CC-BY-4.0` | **Yes** | `3,876` filtered pure Latin/Italian 17th-c. Baroque 1-bit lines (`12px`-padded, from `9,434` total) | `italian_baroque_avvisi_ccby_v1` & `italian_baroque_avvisi_lam_nc_v1` |
| **`italian_catmus_16_19c` (`CATMuS/medieval` 16c + `CATMuS/modern` 19c Italian)** | https://huggingface.co/datasets/CATMuS/medieval · `CATMuS/modern` | `CC-BY-4.0` | `CC-BY-4.0` | `CC-BY-4.0` | **Yes** | `1,124` Italian lines (`BnF ita 1534/820/1729` 16c + Zurich KHI 19c) | `italian_baroque_avvisi_ccby_v1` & `italian_baroque_avvisi_lam_nc_v1` |
| **`italian_lam_muratori_nc` (LAM — Ludovico Antonio Muratori, `1690–1750`)** | https://aimagelab.ing.unimore.it/go/lam · `deepcopy/LAM-handwritten` | Academic / Non-Commercial (ICPR 2022) | Academic / Non-Commercial | **Academic-NC** | **No** *(segregated to `rediscover-models-nc`!)* | `25,823` Italian cursive letter lines (`18,725` clean `#`-free train / `2,470` val / `3,520` test) | `italian_baroque_avvisi_lam_nc_v1` (`frohrweck/rediscover-models-nc` ONLY) |

---

## 3. Base Foundation Checkpoints & Stock Models

| Model / File | Source URL / DOI | Publisher License | Commercial-Safe | ShareAlike? | Used As Base For |
|---|---|---|---|---|---|
| **Kraken `blla.mlmodel`** | https://kraken.re / Zenodo Kraken | `Apache-2.0` | **Yes** | No | Default segmenter; `blla_wave4_archival`, `blla_wave5/6/7_commercial` |
| **Inria `pp-ocrv6-medium.safetensors`** (44 langs / 10 scripts) | https://zenodo.org/records/21788410 | `Apache-2.0` | **Yes** | No | All Wave 6 & Track 1 `*_ppocrv6_ft` specialists |
| **Inria `pp-ocrv6-ethiopic.safetensors`** (49 Ge'ez MSS) | https://zenodo.org/records/22757232 | `Apache-2.0` | **Yes** | No | `ethiopic_ppocrv6`; Wave 6 Ethiopic eval |
| **UVDoc (`UVDoc_grid.onnx`)** (Sheet dewarping) | https://github.com/tanguymagne/UVDoc | `MIT` | **Yes** | No | Optional Stage-0 pre-crop dewarping |
| **`CATMuS-Medieval 1.6.0`** | https://zenodo.org/records/12743230 · https://huggingface.co/CATMuS | `CC-BY-4.0` | **Yes** | No | `german_kanzlei_ft`, `armenian_codex_ft`, `ethiopic_geez_ft`, `sanskrit_devanagari_*` |
| **`McCATMuS V1`** | https://zenodo.org/records/13788177 · https://huggingface.co/CATMuS | `CC-BY-4.0` | **Yes** | No | `german_kurrent_ft`, `western_early_modern_ft`, `european_vernacular_em_ft` |
| **`Muharaf` base model** (`muharaf_rec_best.mlmodel`) | https://zenodo.org/records/14295489 | `CC-BY-4.0` | **Yes** | No | `arabic_documentary_ft`, `arabic_commercial_ft` |
| **Beth Mardutho `Sophro Mhiro`** | https://zenodo.org/records/17406773 | `CC-BY-4.0` | **Yes** | No | `syriac_codex_ft`, `syriac_codex_commercial_ft` |
| **Old Cyrillic `Cyr02full_best.mlmodel`** | https://zenodo.org/records/7755483 | `CC-BY-2.0` | **Yes** | No | `slavonic_cyrillic` |
| **Glagolitic `Glago01_best.mlmodel`** | https://zenodo.org/records/7755504 | `CC-BY-2.0` | **Yes** | No | `slavonic_glagolitic` |
| **PTA `greek_minuscule_s9-12_NFC.mlmodel`** | https://zenodo.org/records/15838142 | `CC-BY-SA-4.0` | **Yes** | **Yes** | `greek_byz_ren_ft`, `greek_papyrus_ft` (BiLSTM), `coptic_codex_ft` |
| **`BiblIA_01` (`hebrew_biblia.mlmodel`)** | https://zenodo.org/records/5468286 | `CC-BY-NC-SA-4.0` | **No** | **Yes** | `hebrew_genizah_ft` (BiLSTM), `hebrew_codex_biblia_ft` |

---

## 4. Candidate & Frontier Expansion Corpora (Expansion Radar)

Tracked open datasets & digitized archives we know about for future fine-tuning, commercial-safe retrains, or untranched discovery campaigns:

### 4.1 Hebrew & Judaeo-Arabic

| Candidate Corpus / Archive | URL | Known License / Access | Expansion Opportunity |
|---|---|---|---|
| **HeOCR Open Hebrew Datasets** | https://heocr.org/datasets.html | Cleanly split by tier: `CC0` / `CC-BY` / `CC-BY-SA` / `NC` | Direct commercial-safe Hebrew & synthetic handwriting collaboration bridge |
| **Sofer Mahir (`dstoekl/sofer_mahir`)** | https://github.com/dstoekl/sofer_mahir | `CC-BY-NC-SA-4.0` | Tannaitic rabbinic manuscript HTR + `BiblIAlong02` / `SoferMahirCleanFL06Eb` main-text vs. margin/paratext layout models |
| **Tikkoun Sofrim & HTR-United Hebrew (`heb`)** | https://htr-united.github.io/ · https://github.com/HTR-United/htr-united | Check per-repo Zenodo/GitHub license | Pixel-exact medieval Hebrew manuscript GT beyond BiblIA |
| **ERC-Midrash (`ERC-Midrash/rabbinic_chunker`)** | https://github.com/ERC-Midrash/rabbinic_chunker | Check repo license | Manually segmented unpunctuated historic Hebrew & Aramaic text datasets |
| **Ktiv (National Library of Israel)** | https://www.nli.org.il/en/discover/manuscripts/hebrew-manuscripts | Open IIIF (varies by holding library) | Millions of Hebrew, Judaeo-Arabic, Yiddish & Ladino manuscript scans |
| **MiDRASH (`MiDRASH_Gen_01.mlmodel`)** | https://zenodo.org/records/18732245 | `CC-BY-NC-SA-4.0` *(request-only weights)* | Reference benchmark (`86.78%` line acc on Genizah) |

### 4.2 Arabic, Persian & Ottoman Turkish

| Candidate Corpus / Archive | URL | Known License / Access | Expansion Opportunity |
|---|---|---|---|
| **`htru_arabic_tarima` (TariMa Maghrebi GT, `calfa-co/tarima`)** | https://github.com/calfa-co/tarima | `Apache-2.0` XML *(verify BULAC image provenance)* | Commercial-safe Maghrebi Arabic ground truth (complements `RASAM`) |
| **Iskandar Oriental Scripts (`lipa/iskandar`)** | https://gitlab.huma-num.fr/lipa/iskandar | Open (Calfa/DISTAM — verify per-subset license) | Multi-script Oriental HTR ground truth |
| **OpenITI Gold Standard (`OpenITI/OCR_GS_Data` & `arabic_script_ocr_models`)** | https://github.com/OpenITI/OCR_GS_Data · https://github.com/OpenITI/arabic_script_ocr_models | `CC-BY-NC-SA-4.0` | Human double-checked gold standard for **Persian, Arabic, Ottoman Turkish & Azeri Turkish** |
| **OttomanPages (`Osmanlica-com/OttomanPages`)** | https://github.com/Osmanlica-com/OttomanPages | `CC-BY-4.0` annotations *(check Zenodo image subsets)* | Ottoman Turkish layout & segmentation benchmark (manuscripts, kadi registries, population registers) |
| **LMU Arabic Papyrology Database (`APD`) + Vienna ÖNB / Heidelberg IIIF** | https://www.apd.gwi.uni-muenchen.de/apd/project.jsp | Academic Open / Open IIIF | `13,500+` transcribed early Arabic papyri (7th–16th c.) for bootstrapping documentary Arabic |
| **Wellcome Collection IIIF (Arabic & Persian Medical)** | https://wellcomecollection.org/ | `CC-BY-4.0` / `PDM` (open IIIF) | `21` Persian medical MSS (`b20295339` for *Nastaʿlīq*!) + full-codex Arabic Campaign 4 editions |
| **Qatar Digital Library (`QDL`)** | https://www.qdl.qa/ | Open Government / Public Domain (mostly) | `2.5M+` Arabic, Persian & Ottoman pages (science codices + Gulf correspondence) |
| **Staatsbibliothek Berlin (`Qalamos`) & BnF `Gallica`** | https://www.qalamos.net/ · https://gallica.bnf.fr/ | Open IIIF (`Gallica` NC terms) | `11k+` Arabic, `2.9k` Persian, `3.1k` Ottoman codices |
| **Sinai Manuscripts Digital Library** | https://sinai.library.ucla.edu/ | Open IIIF (UCLA / St. Catherine's / LoC) | 8th–10th c. Arabic, Syriac, Greek & Christian Palestinian Aramaic codices + palimpsests |

### 4.3 Greek, Coptic & Armenian

| Candidate Corpus / Archive | URL | Known License / Access | Expansion Opportunity |
|---|---|---|---|
| **PTA GreekHTR (`PatristicTextArchive/GreekHTR`)** | https://github.com/PatristicTextArchive/GreekHTR | `GPL-3.0` *(check per-dataset XML/image terms)* | Direct PTA medieval Greek minuscule ground truth & Kraken/eScriptorium guidelines |
| **`GT4HistCommentLayout`** | https://htr-united.github.io/ | Check HTR-United YAML | Classical Greek/Latin commentary layout GT (SegmOnto — high value for `blla_wave5` marginalia!) |
| **`papyri/idp.data` (`DDbDP` / `HGV` / `APIS`) + `BerlPap` / Heidelberg / Michigan / Oxford SDS** | https://github.com/papyri/idp.data · https://papyri.info/ | `CC-BY-3.0/4.0` text + institutional IIIF | Scale `greek_papyrus_ft` from `5k` → `15k–20k+` lines across Ptolemaic, Roman & Byzantine papyri |
| **Calfa Armenian Dulaurier (`calfa-co/datalab-dulaurier` & `hye-open-ocr`)** | https://github.com/calfa-co/datalab-dulaurier · https://github.com/calfa-co/hye-open-ocr | `Apache-2.0` repo *(verify BnF Dulaurier image terms!)* | Medieval Armenian PAGE-XML + SegmOnto regions/baselines/GT — scales `armenian_codex` beyond 2 Nomikos MSS! |
| **Commercial-Safe Coptic Path (`Coptic Scriptorium` × US/UK IIIF)** | https://copticscriptorium.org/ | `CC-BY-4.0` text + `CC0`/`PDM`/`CC-BY` IIIF (Morgan Hamuli, UMich, Duke, BL PDM, Bodleian) | Unpin Coptic & build a 100% commercial-safe `3k–6k`-line Sahidic/Bohairic specialist |
| **DigiVatLib Bohairic Coptic (`Vat.copt.1/9/57/61/66`)** | https://digi.vatlib.it/ | `DigiVatLib-Institutional-NC` | NC Bohairic Coptic expansion (`1,500+` pages) |

### 4.4 Latin, German, Early Modern, Slavonic & Multi-Script Meta-Catalogs

| Candidate Corpus / Archive | URL | Known License / Access | Expansion Opportunity |
|---|---|---|---|
| **HTR-United Master Registry (`HTR-United/htr-united`)** | https://github.com/HTR-United/htr-united · https://htr-united.github.io/ | Per-dataset (`htr-united.yml`) | Programmatically queryable master catalog across all ISO codes (`heb`, `ara`, `syr`, `grc`, `cop`, `fas`, `ota`, `yid`, `lad`, `arm`, `chu`) |
| **HTR-School-Vienna (`HTR-School-Vienna`)** | https://github.com/HTR-School-Vienna | `Apache-2.0` / `CC-BY-4.0` / `CC-BY-SA-4.0` XML *(+ holding-library image terms)* | Annual Vienna HTR Winter School repos (Carolingian Latin, Medieval Czech, Syriac, Early Modern) |
| **Polyscriptor (`achimrabus/polyscriptor`) + HF Slavonic/Glagolitic Models** | https://github.com/achimrabus/polyscriptor · `achimrabus/crnn-ctc-{church-slavonic,glagolitic}` | `MIT` (code); verify HF model cards | Old Church Slavonic (*Codex Suprasliensis*, *Velikie Minei Četʹi*), Croatian Glagolitic (*Breviary of Vid of Omišalj*), Hebrew & Ottoman pipelines |
| **Swiss `e-codices` (St. Gallen Medical Codices)** | https://www.e-codices.unifr.ch/ | Open IIIF (`CC-BY-NC-4.0` on many scans; check per-codex) | Complete Carolingian medical editions (`Cod. Sang. 751, 752, 758, 759`) |
| **Cambridge *Curious Cures* IIIF** | https://cudl.lib.cam.ac.uk/ | `CC-BY-NC` (CUDL) | Medieval English & Latin medical recipes |
| **UK National Archives *Prize Papers*** | https://www.prizepapers.de/ | Open IIIF portal | `~160,000` undelivered maritime letters (1652–1815) for Rediscover Social Graph |
| **Bentham Papers & Lectaurep** | https://htr-united.github.io/ | Open (`CC-BY` / `CC-BY-SA`, verify per record) | 18th–19th c. English & administrative French HTR |
| **Zenodo 19th-c. German Kurrent (`17252677`, `9.3k` lines)** | https://zenodo.org/records/17252677 | **MIXED (`CC-BY-4.0` DTA slice vs. `CC-BY-NC-SA-4.0` *Bayerische Schriftkunde* transcriptions!)** | Filter strictly to *Deutsches Textarchiv* subset for commercial `frohrweck/rediscover-models`; full set NC-only! |
| **Gottfried Semper HTR Suite (`21168640`, `21257417`, `21360877`)** | https://zenodo.org/records/21168640 · `21257417` · `21360877` | `CC-BY-4.0` / `CC-BY-SA-4.0` XML *(images via ETH Zürich gta IIIF — verify IIIF rights)* | 19c slanted Kurrent + **mixed Kurrent & printed Antiqua proofs (`Proofs_Semper_kurrent_and_print.zip`)** + Latin/Greek code-switching |
| **Dresdner Hofdiarium 1665 & 1653–56 (`14356190`, `15303398`)** | https://zenodo.org/records/14356190 · https://zenodo.org/records/15303398 | **`CC-BY-4.0` GT + `PDM` SLUB Dresden scans (100% verified commercial-safe!)** | Triples 17c early Kurrent sub-style alongside `15303243` (1673) |
| **`ScaDS.AI German Handwriting`** | https://huggingface.co/datasets/dronefreak/ScaDS-German-Handwriting | **`CC-BY-4.0` (both images & GT, 100% commercial-safe!)** | `11,819` modern German handwriting lines (`775+` pp) — uppercase `Ä Ö Ü Q X Y` + symbols `! ? „ “ § % +` |
| **`dh-unibe/image-text_kurrent-xix`** | https://huggingface.co/datasets/dh-unibe/image-text_kurrent-xix | `MIT` HF mirror *(**audit underlying archive image rights per sub-project**; `15.5 TB` — stream select shards only!)* | `158,525` 19c Kurrent pages incl. `Binder_Kochbuch_2`, `Tagebuch_Arnold_v1`, `Protokoll_Hoftheater_1806` |
| **`NUST-UHWR` (*Nastaʿlīq* Lines) & `persian-handwritten-digits`** | https://zenodo.org/records/21674269 · https://huggingface.co/datasets/Mehdinmz/persian-handwritten-digits | **`CC-BY-4.0` (`NUST-UHWR`) & `MIT` (`80k` digits `۰–۹`) — 100% commercial-safe!** | Closes Persian missing **`گ`** & **`۰–۹`** digits |
| **`SAQR` Arabic (`21800019`), `VML-MOC` (`3559038`), `Cod. Dresden A.151` (`17909605`), `Patrologia Graeca` (`20008699`)** | https://zenodo.org/records/21800019 · `3559038` · `17909605` · `20008699` | **`CC-BY-4.0`** (`Dresden A.151` + `SLUB PDM`; `SAQR`/`VML-MOC` original `CC-BY-4.0`) | Commercial-safe Arabic handwriting/curved marginalia + Byzantine Greek (`Ω` & capitals) |
| **`HORAE-LSv2` (`16919911`) & `Vorau Abbey Cod. 253` (`5443258`)** | https://zenodo.org/records/16919911 · https://zenodo.org/records/5443258 | **`CC-BY-4.0`** *(for `HORAE-LSv2`, filter embedded IIIF manifest metadata to `PDM`/`CC0` libraries; `Vorau 253` is Austrian Academy `CC-BY-4.0`)* | **Illuminated / historiated drop-capital initial** layout & ornament detection (`555` + `228` pages) |
| **Wellcome Modern English Notebooks (`11.9k` MSS)** | https://wellcomecollection.org/ | `CC-BY` / `PDM` open IIIF | 19th–20th c. modern English cursive track |
| **`medieval-data/church-slavonic-region` & `QuantiSlav`** | Hugging Face / Zenodo | Open (verify per record) | Old Church Slavonic fine-tuning & Gold-12 eval pack |
| **DigiVatLib Croatian Glagolitic (`MSS_Borg.ill.4`)** | https://digi.vatlib.it/view/MSS_Borg.ill.4 | `DigiVatLib-Institutional-NC` | New `glagolitic` router & HTR frontier track |

### 4.5 South Asia, Silk Road, Africa & Global Frontier

| Candidate Corpus / Archive | URL | Known License / Access | Expansion Opportunity |
|---|---|---|---|
| **PALM-LAY Multi-Script Palm-Leaf Layout (`back-kh/PALM-LAY-...`)** | https://github.com/back-kh/PALM-LAY-Multi-Script-Cross-Regional-Dataset-for-Layout-Analysis | `CC-BY` (PALM-WORLD / ICDAR) | Cross-regional palm-leaf layout + **physical damage** GT (Tamil, Malayalam, Khmer, Sundanese, Balinese) — ideal for pothī BLLA & synthetic damage calibration |
| **Divergent Discourses Tibetan (Zenodo)** | https://zenodo.org/ (search *Divergent Discourses Tibetan*) | `CC-BY-4.0` | Thousands of Tibetan PAGE-XML transcribed pages (`Tibetan Generic 0.1` ecosystem) |
| **Sanskrit OCR Images (`Shreeshrii/imagessan`)** | https://github.com/Shreeshrii/imagessan | Check repo license | Page-level Sanskrit Devanagari images + `-gt.txt` |
| **Sanskrit Post-OCR Benchmark (`ayushbits/pe-ocr-sanskrit`)** | https://github.com/ayushbits/pe-ocr-sanskrit | **`CC-BY-NC-ND-4.0`** *(NoDerivatives — **EVAL-ONLY**, do NOT train sharable weights!)* | Classical Sanskrit OCR error-correction benchmark (*Brahmasutra*, *Grahalaghava*, *Goladhyaya*) |
| **Cambridge CUDL Sanskrit Palm-Leaf Pothīs** | https://cudl.lib.cam.ac.uk/ (`MS-ADD-01049/1364/1464/1643/1683`) | `CC-BY-NC` (CUDL) | `1,576+` Sanskrit pothī pages aligned against SARIT/DCS |
| **BDRC / BUDA & OpenPecha** | https://library.bdrc.io/ · https://openpecha.org/ | `CC0` / `ODC-By-1.0` / Open IIIF | Additional Tibetan pecha & cursive expansion beyond active `tibetan_openpecha_odcby` & `tibetan_bdrc_open` (see §2.8) |
| **British Library `Add MS 5114` (*Pistis Sophia*) & BerlPap / Duke Papyri** | https://bl.digirati.io/ · https://berlpap.smb.museum/ · https://papyri.info/ | BL `PDM` (HTTP `403` pending restoration); BerlPap BPK `NC`; `papyri.info`/Duke gated by Anubis PoW | Commercial-safe Coptic & Greek papyrus expansion beyond active `coptic_bl_or6801_pdm` (see §2.7) |
| **International Dunhuang Programme (`IDP`)** | https://idp.bl.uk/ | Open archive (verify per institution) | Silk Road fragments across London/Paris/Berlin for cross-museum Fragment Join-Finding |
| **British Library Endangered Archives (`EAP`)** | https://eap.bl.uk/ | Open IIIF (`CC-BY` / `CC-BY-NC` per project) | Millions of untranscribed pages (Timbuktu, Yemen, Zanzibar, Ethiopia, South Asia) |
| **vHMML & Beta maṣāḥǝft** | https://www.vhmml.org/ · https://betamasaheft.eu/ | Free Reading Room / `CC-BY-SA` editions | Endangered Syriac, Ethiopic/Ge'ez, Armenian & Timbuktu manuscripts |
| **CDLI (Cuneiform Digital Library Initiative)** | https://cdli.earth/ | Open data (`CC-BY-SA` / `CC0` varies) | `~500k` clay tablets (Old Assyrian Kültepe merchant letters for Social Graph) |

### 4.6 Live HTR-United Programmatic Discovery Highlights (`scripts/discover_htr_united.py`)
> Re-run `.venv\Scripts\python.exe scripts/discover_htr_united.py --refresh` anytime to refresh the full `138`-corpus report in `data/eval/htr_united_discovery.md`. *(Reminder: HTR-United's declared license is usually XML/annotations — always verify `image_license` before ingest!)*

| Corpus | Script / Langs | Era | Declared License | Volume & Format | URL | Strategic Value |
|---|---|---|---|---|---|---|
| **IRHAS — Ibero-Romance in Arabic Script (Aljamiado)** | `Arab (osp, arg, ara)` | 1400–1610 | **`CC-BY-NC-SA-4.0`** *(Zenodo deposit; per-library images — HTR-United summary listed SA only)* | `480` files / `10,825` lines (ALTO) | https://doi.org/10.5281/zenodo.21824878 | Registered (`htru_arabic_irhas_aljamiado`, NC): huge Maghrebi/Andalusian Arabic-script Aljamiado set |
| **Heidelberg Printed Devanagari** | `Deva (hin, san, bra)` | 1880–1953 | **`CC-BY-4.0`** *(verified commercial-safe, Heidelberg UB / FID4SA)* | `4,333` lines (ALTO) | https://doi.org/10.11588/data/EGOKEI | Registered (`htru_sanskrit_heidelberg_deva`, **commercial-safe**): clean `CC-BY-4.0` Devanagari complement |
| **CHI-KNOW-PO Corpus (Calfa)** | `Hant (lzh)` | 1604–1921 | `CC-BY-4.0` *(verify images)* | `327` files / `1,248` lines (PAGE) | https://github.com/calfa-co/chi-know-po | Classical Chinese HTR frontier starter |
| **Eutyches (Bilingual 9th-c. Latin + Greek)** | `Latn/Grek (lat, grc)` | 850–900 | `Apache-2.0` XML + `Gallica-BnF-NC` images | `65` pages (ALTO) | https://github.com/malamatenia/Eutyches | Registered (`htru_bilingual_eutyches_9c`, NC): real 9th-c. bilingual Latin–Greek manuscript GT |
| **GT4HistCommentLayout (`AjaxMultiCommentary`)** | `Latn/Grek` | 1835–1903 | **`CC-BY-4.0` XML + `Public-Domain` images** *(verified commercial-safe; regions-only `lines=0` — see sister `GT-commentaries-OCR` for line baselines!)* | `371` layout files (ALTO) | https://github.com/AjaxMultiCommentary/GT-commentaries-OLR | Registered (`htru_layout_gt4hist_commentaries`, **commercial-safe**): multi-zone commentary region GT |
| **DIVA-HisDB (`Cod. Sang. 18`, `863`, `CB55`)** | `Latn/Ita` | 11th–14th c. | **`CC-BY-NC-4.0`** *(Zenodo `19127869` annotations `CC-BY-4.0`, but all 3 e-codices IIIF manifests carry `CC-BY-NC-4.0` — **NC-only**, excluded from commercial BLLA!)* | `150` complex glossed/marginalia/multi-col pages (PAGE-XML) | https://zenodo.org/records/19127869 | NC-only real medieval glosses & marginalia (use only for `*-nc` BLLA tracks) |
| **`layout_cbad2017_complex` & cBAD 2019 (ICDAR Baseline Detection)** | `Multi-European` | 1470–1930 | **`CC-BY-4.0`** *(Zenodo `257972` / `3568023` — **verified commercial-safe!**)* | `270` Complex Train (`7,102` lines, `0.857` baselines; ingested) + `3,021` cBAD 2019 (PAGE-XML) | https://zenodo.org/records/257972 · https://zenodo.org/records/3568023 | **Ingested (`layout_cbad2017_complex`)**: commercial-safe real archival tables, multi-column ledgers, marginalia & bifolia for `blla_wave6_commercial` |
| **CATMuS Medieval Segmentation** | `Multi-Medieval` | 9th–16th c. | **`CC-BY-4.0`** *(Hugging Face SegmOnto; verify subset image licenses)* | Large SegmOnto multi-column/marginalia/drop-cap PAGE/ALTO benchmark | https://huggingface.co/datasets/CATMuS/medieval-segmentation | Commercial-safe real multi-column, drop-cap, running-title & marginal-gloss layout training data |
| **AjaxMultiCommentary `GT-commentaries-OCR`** | `Latn/Grek/Deu/Eng` | 1835–1903 | **`CC-BY-4.0` + Public-Domain scans** | Classical multi-zone commentaries **with line baselines + text** | https://github.com/AjaxMultiCommentary/GT-commentaries-OCR | Line-bearing complement to `GT4HistCommentLayout` for mixed prose + apparatus + 2-col commentary BLLA |
| **Old Ancient Greek Print Dataset** | `Grek (grc, lat)` | 1644–2000 | `CC-BY-4.0` *(verify images)* | `37` files / `2,113` lines (ALTO) | https://doi.org/10.5281/zenodo.22098097 | Historical polytonic Greek print |
| **`OCR-D/gt_structure_text`** | `Latn/Latf (eng, fra, deu, heb, lat)` | 1500–1900 | `CC-BY-SA-4.0` *(verify images)* | `217` files / `6,608` lines (PAGE) | https://github.com/OCR-D/gt_structure_text | Includes historical Hebrew + Fraktur/Latin layout & text |
| **TranscriboQuest Arabic** | `Arab (ara)` | 1200–1600 | `CC-BY-SA-4.0` *(verify images)* | `153` lines (ALTO) | https://doi.org/10.5281/zenodo.13757236 | Extra medieval Arabic lines |
| **Heidelberg Printed Malayalam** | `Mlym (mal)` | 1850–1996 | `CC-BY-4.0` *(verify images)* | `43` pages (PAGE) | https://doi.org/10.11588/data/L2KRZO | South Asian frontier starter |
| **Burchards Dekret Digital (Segmentation)** | `Latn (lat)` | 1000–1199 | `CC-BY-4.0` XML + per-library IIIF (`BSB`/`Vatican`, NC unless filtered) | **`3,000` pages** (PAGE) | https://github.com/michaelscho/bdd-segmentation-data | Registered (`htru_layout_burchards_dekret`): filter to PDM/CC0 libraries for commercial `blla_wave5` |
| **Königsfelden Full Charters (1308–1662)** | `Latn (lat, deu)` | 1292–1570 | `CC-BY-4.0` | **`60,000` lines** (PAGE) | https://doi.org/10.5281/zenodo.5179361 | 13× larger Königsfelden chancery GT (`german_kanzlei`) |
| **ARletta (Dutch & French)** | `Latn (nld, fra)` | 1600–1940 | `CC-BY-SA-4.0` | **`431,359` lines / `10,267` pp.** (PAGE) | https://zenodo.org/records/11191457 | Massive Early Modern & Modern European cursive set |
| **ANR e-NDP & Late Medieval Castilian** | `Latn (fra, lat, spa)` | 1300–1504 | `CC-BY-4.0` / `CC-BY-SA-4.0` | `34,231` + `28,000` lines | https://zenodo.org/records/7575693 · https://doi.org/10.5281/zenodo.7386489 | Massive medieval French/Latin & Castilian manuscript GT |

---

## 5. Text-Only Primary Corpora, Zero-Leakage Lexicons & Open Synthetic Fonts

Strictly human-transcribed text corpora used for Explorer, Hangman/Lacuna restoration, CTC Beam LMs, and commercial-safe Synth Lab rendering (**Zero OCR Feedback Loop**):

| Corpus / Asset | URL | License | Scripts / Role |
|---|---|---|---|
| **OpenITI** | https://openiti.org/ · https://github.com/OpenITI | `CC-BY-4.0` / Open Academic | Classical & premodern Arabic (`248k`-word `lex3` + medical/alchemical/culinary corpora) |
| **Princeton Geniza Project (`pgp-text`)** | https://github.com/princetongenizalab/pgp-text | `CC-BY-4.0` *(check per release)* | Cairo Genizah Hebrew & Judaeo-Arabic (`6,783+` docs) |
| **Digital Syriac Corpus** | https://syriaccorpus.org/ · https://github.com/srophe/syriac-corpus | `CC-BY-4.0` | `627` TEI works → `69.7k`-word / `80k`-bigram Syriac `lex3` |
| **Perseus / First1KGreek / Latin Library** | https://github.com/OpenGreekAndLatin | `CC-BY-SA-4.0` | Ancient Greek (`70.9k`–`133k` words) & Latin (`56.7k`–`102k` words) |
| **Church Slavonic (`slavonic/cu-books`)** | https://github.com/slavonic/cu-books | `MIT` | `65k`-word / `65k`-bigram Church Slavonic `lex3` |
| **SARIT / DCS (Sanskrit)** | https://sarit.indology.info/ · http://www.sanskrit-linguistics.org/dcs/ | `CC-BY-SA-4.0` / Academic Open | Sanskrit Ayurveda & medical/philosophical corpora (`19k+` words) |
| **Coptic Scriptorium Corpora** | https://github.com/CopticScriptorium/corpora | `CC-BY-SA-4.0` | Sahidic Coptic human GT texts (`coptic_bl_or6801_pdm` alignment + Wave 12 multi-hand synthetic rendering) |
| **Ganjoor Classical Persian Corpus (`farbodbij/Ganjoor-Corpus`)** | https://huggingface.co/datasets/farbodbij/Ganjoor-Corpus | Public-Domain classical Persian poetry | Classical Iranian Persian couplets/prose lines for Wave 12/12C commercial *Nastaʿlīq* synthetic training (`6,000` lines) |
| **Verified `SIL OFL-1.1` Synthetic Rendering Fonts** (`IranNastaliq`, `Gulzar`, `NotoNastaliqUrdu`, `NotoSansCoptic`, `Amiri`) | https://github.com/google/fonts/tree/main/ofl · Supreme Council of ICT Iran (`IranNastaliq`) | **`OFL-1.1`** *(100% commercial-safe; downloaded at runtime to local `data/fonts/`, never bundled in Git)* | HarfBuzz (`raqm=True`) synthetic line rendering for Wave 12/12C commercial Persian *Nastaʿlīq*, Coptic & Arabic specialists |

---

## 6. Maintenance Checklist (When Adding Any New Corpus)

1. Verify **both** `annotation_license` and `image_license` directly on the publisher's Zenodo/HF/GitHub landing page or README (never guess from a model card alone).
2. Add the entry to [`src/rediscover/ocr/datasets/default_registry.yaml`](../src/rediscover/ocr/datasets/default_registry.yaml) (or `data/corpora_htr/registry_local.yaml`) and run `rediscover htr-preflight`.
3. Update this Atlas (`docs/CORPUS_AND_LICENSE_ATLAS.md`) so the active table and candidate expansion radar stay current.
4. Before uploading any trained weights to Hugging Face, run `compute_effective_model_license()` + `validate_hf_release_target()` to confirm the exact derivative license and repo bucket.
