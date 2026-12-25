# Commercial-Safe Training Data Scout for Alphabet, Symbol & Sub-Style Gaps (`2026-12-25`)

> **Goal:** Close the exact missing/rare letter, uppercase, digit, symbol, illuminated-initial, and within-script sub-style gaps identified in [`corpus_char_coverage_audit_20261225.md`](corpus_char_coverage_audit_20261225.md) using **verified commercial-safe (`CC0-1.0` / `PDM` / `MIT` / `Apache-2.0` / `CC-BY-4.0` / `CC-BY-SA-4.0`)** datasets — with strict **dual-layer license verification** (`annotation_license` AND `image_license`).

---

## 1. Critical License Catch (Saved Commercial Bucket From Accidental NC Leak!)

- **`Zenodo 17252677` (TU Wien / Gantner 19c German Kurrent, `7.4 GB`, `9,317` lines):**
  - Zenodo's top-level badge shows `cc-by-4.0`, **HOWEVER** inspecting its full deposit description revealed a **mixed two-source split**:
    1. ***Deutsches Textarchiv* subset:** **`CC-BY-4.0`** (commercial-safe!)
    2. ***Bayerische Schriftkunde* subset:** Images `CC0`/`PDM` (Staatliche Archive Bayerns), **BUT editorial transcriptions = `CC-BY-NC-SA-4.0`!**
  - **Rule:** Filter strictly to the **`Deutsches Textarchiv` (`CC-BY-4.0`)** subset for commercial `frohrweck/rediscover-models`; use the full archive only for `frohrweck/rediscover-models-nc`.

---

## 2. Verified Commercial-Safe Gap-Filling Candidates (Ranked by ROI)

### A. `german_kurrent` (Closes `ssEnt=0.21`, missing `slanted_personal_correspondence` / `mixed_antiqua_letterhead`, starved `Ö Ä Ü Q X Y ! ? „ “ § ¼ ½ ¾`)

| Dataset | URL / DOI | Annotation License | Image License | Commercial-Safe? | Volume & Gap Closed |
|---|---|---|---|---|---|
| **Gottfried Semper Print Proofs (`Proofs_Semper_kurrent_and_print.zip`)** | https://zenodo.org/records/21168640 | `CC-BY-4.0` | ETH Zürich gta Archives IIIF *(verify per-folio IIIF rights before bundling)* | **Yes (filter PDM/CC-BY IIIF)** | `30 MB` — **Mixed Kurrent + printed Antiqua/Fraktur proofs**! Directly fixes Egon Schiele letterhead Antiqua forgetting! |
| **Gottfried Semper Manuscripts (`Manuscripts_Semper.zip`)** | https://zenodo.org/records/21257417 | `CC-BY-4.0` | ETH Zürich gta / UB Braunschweig IIIF *(verify IIIF rights)* | **Yes (filter PDM/CC-BY IIIF)** | `63.3 MB` — 19c **slanted personal/scholarly Kurrent** + inline Latin, Greek, French & English! |
| **Gottfried Semper Fair Copies (`Semper Fair Copies.zip`)** | https://zenodo.org/records/21360877 | `CC-BY-SA-4.0` | ETH Zürich gta IIIF *(verify IIIF rights)* | **Yes (SA, verify IIIF)** | `83.6 MB` — 4 named 19c hands (Baumann, Hans & Elisabeth Semper, Herrmann) |
| **Dresdner Hofdiarium 1665 & 1653–56 (`SLUB Mscr.Dresd.K.80` & `K.113`)** | https://zenodo.org/records/14356190 · https://zenodo.org/records/15303398 | **`CC-BY-4.0`** | **`Public Domain Mark`** *(explicitly verified SLUB Dresden!)* | **YES (100% verified)** | `12.9 MB` + `71.8 MB` — Triples `early_17c_18c_kurrent` sub-style with zero NC risk! |
| **`ScaDS.AI German Handwriting`** | https://huggingface.co/datasets/dronefreak/ScaDS-German-Handwriting | **`CC-BY-4.0`** | **`CC-BY-4.0`** *(newly created by ScaDS.AI Leipzig)* | **YES (100% verified)** | `11,819` lines / `37,406` words / `775+` pages — modern German handwriting + uppercase `Ä Ö Ü Q X Y` + symbols `! ? „ “ § % +`! Ideal for `GPU-8` (`modern_cursive_ppocrv6_ft`) AND modern-Kurrent/Antiqua balance! |
| **`dh-unibe/image-text_kurrent-xix` (Targeted Shard Streaming Only!)** | https://huggingface.co/datasets/dh-unibe/image-text_kurrent-xix | `MIT` (HF mirror) | **Varies per sub-project** *(audit per project before commercial use!)* | **Audit per sub-project** | `158,525` pages (`15.5 TB` total — **stream select shards only!**): includes `Binder_Kochbuch_2` (fractions `¼ ½ ¾`), `Tagebuch_Arnold_v1` (personal diary), `Protokoll_Hoftheater_1806` (Austrian/German theater), `Rehlen_1834`, `Escher_M1`! |
| **TU Wien / Gantner 19c Kurrent (`Deutsches Textarchiv` slice ONLY)** | https://zenodo.org/records/17252677 | **`CC-BY-4.0`** *(DTA slice only!)* | **`CC-BY-4.0`** *(DTA slice only!)* | **YES (DTA slice only)** | Subset of `9,317` lines (exclude `Bayerische Schriftkunde` `CC-BY-NC-SA` slice for commercial bucket!) |

### B. `german_kanzlei` (Closes `ssEnt=0.34`, missing `flowing_cursive_codex`, missing `Ä` & `X`, under-rep `ä`/`ß`, missing symbols)

| Dataset | URL / DOI | Annotation License | Image License | Commercial-Safe? | Volume & Gap Closed |
|---|---|---|---|---|---|
| **Königsfelden Full Charters & Cartularies (`1308–1662`)** | https://zenodo.org/records/5179361 | **`CC-BY-4.0`** | **`Public Domain`** *(explicitly verified StAAG!)* | **YES (100% verified)** | `60,000` lines (`u17_pageXML.zip` `20 MB` + `kbs_pageXML.zip` `8 MB`; `digitized_documents.zip` is `20 GB` — check disk headroom first!). Massive boost to `formal_charter_kanzlei` + rare capitals/symbols. |
| **FGHO Hanseatic Town Assemblies 15c–16c (`hanse-kurrent-xv/xvi`)** | https://huggingface.co/datasets/fgho/hanse-kurrent-xv · https://huggingface.co/datasets/fgho/hanse-kurrent-xvi-rawxml | `MIT` | Mixed Hanseatic archives *(verify archive image terms before commercial promotion)* | **Verify archive images** | `429` 15c pages (`5 GB`) + 16c Low German/ENHG chancery minutes — adds Northern German chancery variation alongside Swiss/Austrian! |

### C. `persian_nastaliq` (Closes missing `گ`, `أ إ ؤ ئ ة`, and all 10 Persian digits `۰–۹`)

| Dataset | URL / DOI | Annotation License | Image License | Commercial-Safe? | Volume & Gap Closed |
|---|---|---|---|---|---|
| **`NUST-UHWR` Offline Unconstrained *Nastaʿlīq* Lines** | https://zenodo.org/records/21674269 | **`CC-BY-4.0`** | **`CC-BY-4.0`** *(original newly scanned NUST dataset)* | **YES (100% verified)** | `151.6 MB` — Unconstrained handwritten **Nastaʿlīq** line images + GT carrying **`گ پ چ ژ ک ی`** and flowing *Nastaʿlīq* ligatures (Urdu/Persian shared script — filter out Urdu-only retroflex `ٹ ڈ ڑ ں ے` when training strict Persian or keep as pretraining bridge!). |
| **`Mehdinmz/persian-handwritten-digits` (Hoda-style `۰–۹`)** | https://huggingface.co/datasets/Mehdinmz/persian-handwritten-digits | **`MIT`** | **`MIT`** | **YES (100% verified)** | `80,000` handwritten Persian digits (`۰۱۲۳۴۵۶۷۸۹`, `8,000`/class) — ideal for synthesizing authentic manuscript folio numbers, dates, and medical dosage lines in Synth Lab (`*_synth_v1`)! |

### D. `arabic_manuscript` & `ottoman_riqah` (Closes missing Arabic-Indic digits `١–٩`, `classical_ottoman_naskh_taliq`, starved `ژ گ ڭ`)

| Dataset | URL / DOI | Annotation License | Image License | Commercial-Safe? | Volume & Gap Closed |
|---|---|---|---|---|---|
| **`SAQR` Arabic Handwriting Dataset** | https://zenodo.org/records/21800019 | **`CC-BY-4.0`** | **`CC-BY-4.0`** *(newly written diverse writers)* | **YES (100% verified)** | `278.4 MB` — `2,263` handwritten Arabic lines across diverse contemporary hands (verify Arabic-Indic digit density on ingest!). |
| **`VML-MOC` Multiply-Oriented & Curved Arabic Lines** | https://zenodo.org/records/3559038 | **`CC-BY-4.0`** | **`CC-BY-4.0`** | **YES (100% verified)** | `25.9 MB` — `30` real pages of heavily skewed/curved Arabic marginalia (high ROI for BLLA & curved Arabic HTR!). |
| **`OpenITI` Printed Persian (`7050336`) & Ottoman (`7050342`)** | https://zenodo.org/records/7050336 · https://zenodo.org/records/7050342 | `CC0-1.0` *(weights only)* | N/A *(model checkpoints only, no raw lines)* | Reference weights only | Confirmed `.mlmodel` weights only (not raw image-line GT); keep `OttomanPages` (`CC-BY-4.0`) + Synth Lab for commercial Ottoman. |

### E. `greek_byzantine` (Closes missing `Ω` & starved capitals) & `armenian_bolorgir` (Closes missing `ֆ` + 20 capitals)

| Dataset | URL / DOI | Annotation License | Image License | Commercial-Safe? | Volume & Gap Closed |
|---|---|---|---|---|---|
| **`Cod. Dresden A.151` Greek MS Ground Truth** | https://zenodo.org/records/17909605 | **`CC-BY-4.0`** | **`Public Domain Mark`** *(SLUB Dresden!)* | **YES (100% verified)** | `2.1 MB` XML + SLUB `PDM` IIIF scans — adds fresh commercial-safe medieval Greek codex GT! |
| **`Patrologia Graeca` OCR Ground Truth (Calfa)** | https://zenodo.org/records/20008699 | **`CC-BY-4.0`** | Historical 19c print (`PDM` / `CC-BY-4.0` package) | **YES (verify scans)** | `501.9 MB` — `304` pageXML pairs rich in polytonic Greek **uppercase capitals (`Ω Υ Ρ Η Ψ Ι Ξ Ζ`)**! |
| **`tetrak/armenian-ocr-crops` (`crops-v6-caps` split!)** | https://huggingface.co/datasets/tetrak/armenian-ocr-crops | **`CC-BY-SA-4.0`** | Synthetic / rendered crops | **YES (SA, synth track!)** | `58,500` Armenian **uppercase-rich** crops (`crops-v6-caps`) — use strictly in separate `*_synth_v1` track (Invariant #2) to close all 20 missing Armenian capitals + `ֆ`! |

### F. Illuminated / Decorated Initials (`0` tagged across ALL 17 styles!)

| Dataset | URL / DOI | Annotation License | Image License | Commercial-Safe? | Volume & Gap Closed |
|---|---|---|---|---|---|
| **`CATMuS/medieval-segmentation`** | https://huggingface.co/datasets/CATMuS/medieval-segmentation | **`CC-BY-4.0`** | Per-manuscript *(filter `PDM`/`CC0`/`CC-BY` MSS via metadata)* | **YES (after manifest filter)** | `200+` medieval manuscripts & incunabula with standardized SegmOnto **`DropCapitalZone` / `DropCapitalLine`** tags! |
| **`HORAE-LSv2` (Books of Hours Layout Segmentation v2)** | https://zenodo.org/records/16919911 | **`CC-BY-4.0`** | Per-manuscript IIIF URLs embedded in `metadata.zip`! | **YES (filter `PDM`/`CC0` IIIF rows, drop Gallica NC!)** | `1.46 GB` — `555` 4-way verified pages across `334` richly illuminated MSS (miniatures, historiated/zoomorphic initials, marginalia)! |
| **`Vorau Abbey Cod. 253` (Styria, Austria!)** | https://zenodo.org/records/5443258 | **`CC-BY-4.0`** | `CC-BY-4.0` (Austrian Academy of Sciences) | **YES (100% verified)** | `733.8 MB` — `228` Austrian medieval pages (regions/initials layout; no baselines — useful for ornament/initial zone detection!). |

### G. `coptic_codex` (Closes missing Bohairic `ϧ`, `ⳉ`, 24 Coptic capitals, `bohairic_thick_nib`)
- **Finding:** No pre-packaged commercial-safe Bohairic HTR dataset currently exists on Zenodo or Hugging Face (`megalaa/coptic-corpora` is text-only).
- **Best Commercial-Safe Path:** Align **`Coptic Scriptorium` (`CC-BY-4.0` text)** against **Morgan Hamuli / British Library `PDM` / UMich / Duke open IIIF** + synthesize Bohairic thick-nib `ϧ` & Coptic capitals in a separate commercial `_synth_v1` track (while using DigiVatLib `Vat.copt.1/9/57/61/66` for the NC track).

---

## 3. Recommended Immediate Download Order (Respecting Disk & GPU Boundaries)
1. **Quick Small Wins (`< 300 MB` total, zero disk stress, 100% commercial-safe!):**
   - `Zenodo 14356190` + `15303398` (Dresdner Hofdiarium 1665 & 1653–56, `85 MB`, `CC-BY-4.0` + `PDM`)
   - `Zenodo 21168640` + `21257417` (Gottfried Semper Kurrent+Print Proofs & Manuscripts, `93 MB` XMLs + IIIF check)
   - `Zenodo 17909605` (Cod. Dresden A.151 Greek, `2.1 MB` XML + SLUB `PDM` IIIF)
   - `Zenodo 21674269` (`NUST-UHWR` *Nastaʿlīq*, `152 MB`, `CC-BY-4.0`)
   - `Zenodo 3559038` (`VML-MOC` curved Arabic, `26 MB`, `CC-BY-4.0`)
2. **Medium High-Impact Commercial Pulls (`~300 MB–1.5 GB`):**
   - `dronefreak/ScaDS-German-Handwriting` (`CC-BY-4.0`, `11,819` German handwriting lines)
   - `CATMuS/medieval-segmentation` (`DropCapitalZone` filtered to commercial-safe MSS) + `HORAE-LSv2` (`metadata.zip` first to count `PDM`/`CC0` illuminated folios!)
   - `Zenodo 20008699` (`Patrologia Graeca`, `502 MB`, `CC-BY-4.0`) & `Zenodo 21800019` (`SAQR` Arabic, `278 MB`, `CC-BY-4.0`)
3. **Selective Streaming Only (Never Bulk-Download Full Multi-GB Archives):**
   - `dh-unibe/image-text_kurrent-xix` (`15.5 TB` — stream specific projects like `Binder_Kochbuch_2`, `Tagebuch_Arnold_v1`, `Protokoll_Hoftheater_1806` after per-project image-rights verification)
   - `Zenodo 5179361` (Königsfelden `20 GB` — fetch `u17_pageXML.zip` + `kbs_pageXML.zip` `28 MB` first, check disk budget before `digitized_documents.zip`)
   - `Zenodo 17252677` (`7.4 GB` — split strictly into `Deutsches Textarchiv` commercial vs `Bayerische Schriftkunde` NC!)
