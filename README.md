# Rediscover

**Historical Manuscript HTR/OCR Escalation, Multi-Script ONNX Routing, CTC Beam Decoding, Physical-Width Lacuna Reconstruction & Cross-Lingual Philological Discovery.**

Rediscover combines lightweight CPU-friendly neural models, open historical HTR engines (Kraken + local VLMs), and strict zero-hallucination corpus methods to read, verify, and connect untranscribed premodern manuscripts across **10 historical scripts / 18 paleographic routes**: **Hebrew / Judaeo-Arabic, Arabic, Syriac (Serto, Estrangelo & East Syriac), Ancient & Byzantine Greek, Medieval Latin, Early New High German (*Kanzleischrift* & *Kurrent*), Early Modern European (16th-c. Humanist Latin + 17th–18th c. French/Italian), Old Church Slavonic, Coptic, Classical Armenian, Ethiopic / Ge'ez, and Sanskrit Devanagari**.

---

## Core Capabilities

1. **Universal 10-Script / 18-Route Visual + Text Router (`4.03 MB` ONNX CPU, `~235 ms/page`)**
   - Classifies **18 paleographic routes across 10 scripts** (`hebrew`, `arabic`, `syriac`, `greek`, `latin`, `cyrillic`, `coptic`, `armenian`, `ethiopic`, `sanskrit`) plus macro-region, century estimate, mixed-script pages, and 128-D nearest-scribe retrieval (`98.5%` script accuracy on core 5-script gold folios, `100%` Top-2 across frontier scripts).
   - Stage 2 `TextLanguageSorter` (`<1 ms/line`) separates Judaeo-Arabic vs. Pure Hebrew, flags inline code-switching & Latin transliterations, and quarantines mislabeled or blank training scans.
   - Optional **Wave C Top-2 Warm Kraken Tie-Breaker** for low-confidence folios (`conf < 0.78`).
2. **Stage 0→4 Zero-Hallucination HTR Escalation + Warm CTC Beam Search + Wave 3 Synthetic-Hardened Fleet**
   - Illumination leveling, border-aware blue-mat/graph-paper removal, automatic 180° orientation detection, autocorrelation line-pitch scaling, dedicated Devanagari pothī line segmentation, and persistent warm Kraken daemon decoding (supporting both `.mlmodel` and Kraken 7.2 `.safetensors`).
   - **Archival Layout, Marginalia, Tables, Strikethroughs & Transient OCR-Only Watermark Suppression (`src/rediscover/ocr/reading_order.py`, `preprocess.py`, `watermark_ocr.py`):** Multi-column, facing-page, catena, and outer-margin gloss stream ordering with gutter-bridged line splitting; vertical table-rule detection + Markdown table reconstruction; mid-band horizontal strikethrough tagging (`~~...~~ [durchgestrichen]`); and transient, in-memory OCR-only archival watermark suppression (PDF overlay skip + multi-page statistical template median/MAD suppression) strictly for transcription accuracy — **never for circumventing rights or redistributing watermark-stripped archival images** (`OCR_ONLY_WATERMARK_NOTICE`).
   - **Clean + Separate Wave 3 Synthetic-Hardened Specialists & Wave 4 Archival BLLA Segmenter:** 10 Section 13 clean multi-script promotions (`sanskrit_devanagari_ft` `9.37%` CER, `western_early_modern_ft` `0.929` Gwalther / `21.48%` Bullinger CER, `european_vernacular_em_ft` `0.658`, `greek_papyrus_ft` `0.442`, `syriac_codex_ft` East Syriac `0.853`, etc.), **11 separate Wave 3 `*_synth_vN.mlmodel` models** trained fresh from original foundation bases (`synthetic_augmented: True`), and **Wave 4 `blla_wave4_archival.mlmodel`** (`4.9 MB` layout/baseline segmenter winning 3/3 zero-leakage A/B sweeps across Arabic, zero-shot Hebrew, and water-damaged German) — selectable side-by-side in **OCR Studio (`:8090`)** with Stage-0 damage auto-recommendation.
   - **Full Unedited Manuscript Digital Editions (`Campaign 4`):** End-to-end word-crop-aligned diplomatic editions of **Wellcome MS Arabic 9** (Treatise 5 *al-Maqāla al-Amīniyya*, `172 pp.`, `32,843` tokens, `99.9%` clickable Explorer word crops) and **Wellcome MS Arabic 426** (*Imtiḥān al-alibbāʾ*, `66 pp.`, `63/66 GOLD_HIGH`, `9,186` tokens, `100.0%` clickable word crops, verified `1777 CE` Basilian colophon).
   - Raw CTC Prefix Beam Search (`src/rediscover/ocr/ctc_beam.py`) fused with strictly zero-leakage historical word & bigram LMs across all 10 scripts (`lex3` calibration Spearman $\rho = 0.83\text{–}0.99$) + per-character uncertainty clouds.
   - Optional local VLM line-crop rescue (`LightOnOCR-3`, `Medusa0.1Line-9B`, `Gemma-4-26B`, `Qwen3.6-27B` via Lemonade/OpenAI-compatible API).
3. **Phase 5: Mixed-Script Decomposition, Physical-Width Hangman & Torn-Glyph Recovery**
   - Line-level multi-script arbitration for bilingual codices (e.g., 9th-c. Greek–Latin Psalters).
   - Scribe-calibrated **Physical-Width Hangman Gap Solver** (`79–89%` exact lacuna recovery, `100%` abstention on impossible/wrong-width queries — zero OCR feedback loop).
   - Same-scroll **Masked-Glyph Siamese ONNX Encoder** (`2.35 MB`) that recovers torn/edge-clipped letters and feeds `[abc]` candidate brackets directly into Hangman.
4. **General-Purpose Historical Research Workbench (`:8088`), OCR Studio (`:8090`) & Social Graph (`:8089`)**
   - **Pluggable Research Lenses, Universal Protocol Flowcharts & Side-by-Side Evolution Diff (`src/rediscover/core/lenses.py`, `procedures.py`, `views_procedures.js`):** Medicine is just one lens alongside *Chemistry & Alchemy*, *Ritual, Magic & Liturgy*, *Festivals, Civic & Logistics*, *Law & Charters*, and *Cookery/Crafts*. Extracts structured protocols with materials/provisions, actors & roles, calendar/astrological timing, venues, and spoken formulas/clauses — rendered as interactive step-by-step **Protocol Flowcharts** and **Side-by-Side Evolution Diffs** (`GET /api/procedures/diff`).
   - **Bring Your Own Source Material & Curated Non-Medical Starter Packs (`src/rediscover/domains/custom_collection/`):** Drop in any folder or pasted texts (`.txt`, `.md`, `.csv`, `.tsv`, `.json`, `.jsonl`, `.xml`/TEI, `.ocr.json`) via `rediscover import-collection`, or load 3 built-in open-license non-medical collections (`custom_assyrian_rituals`, `custom_civic_festivals`, `custom_alchemy_crafts`) via `rediscover import-starter-packs` or Mission Control.
   - **True N-Way Cross-Lingual Engine (`src/rediscover/core/cross_lingual.py`, `views_crosscultural.js`):** Unifies **Sanskrit Ayurveda** ↔ **Ancient/Byzantine Greek** ↔ **Syriac** ↔ **Classical Arabic / Cairo Genizah / Cookbooks / OCR** ↔ **Classical & Medieval Latin** ↔ **`custom_*` collections** on a single BCE→CE propagation timeline, including 4-way live bridges, Silk-Road Sanskrit transfers, and 2nd-order Arabic↔Sanskrit recipe-guild equivalents.
   - **Agentic Researcher 2.0 Playbooks (`src/rediscover/core/research_playbooks.py`, `agentic_researcher.py`):** Composable playbooks, custom research briefs, expanded toolbelt (semantic search, procedure search, protocol extraction, guild neighbors, social graph), and domain-adaptable adversarial Skeptic rubrics.
   - **Automated 0%-GPU Online Dictionary Prescreen (`external_dict_signal`), Dense-Model Provenance & FAIR v0.3.0 / Static Showcase:** Read-only external lexicon probing across Wiktionary (50-word batched + target-language filtering), Wisdom Library Sanskrit `/definition/<slug>`, Cologne CDSL, Sefaria, and Wikidata (`scripts/run_external_dict_prescreen.py`) flags potential local-dictionary false positives vs. true unknowns (`Zero Corpus Pollution`), paired with `dense_verified` (`31B`) vs. `lightweight_moe_triage` (`26B-A4B`) Explorer badges/filters, SHA-256-checksummed FAIR Release v0.3.0 (`scripts/export_fair_v03.py`), and an offline GitHub-Pages-ready static showcase (`rediscover publish-site`).
5. **Unified HTR Dataset Pipeline (`src/rediscover/ocr/datasets/`) & Next-Wave Synthetic Lab (`src/rediscover/ocr/synth_lab/`)**
   - Declarative corpus registry (`default_registry.yaml` + local overrides), canonical PAGE-XML 2019 converters (`ALTO`, `CVAT`, `HF Parquet`, `line_pairs`) with proportional `--max-width` downscaling, and pre-flight sanity/zero-leakage/epoch-time audits (`rediscover htr-*`).
   - Standalone **Real-vs-Synthetic Realism Calibrator**, **Error-Driven Wave 4 Defect Weight Optimizer**, and **Multi-Zone Layout Synthetic PAGE-XML Generator** (marginalia, 2-column spreads, interlinear glosses, ruled ledger tables, CUDL blue mats, JTS graph-paper cards) via `rediscover synth-*`.
6. **Experimental Layer 2 Semi-Deterministic Post-OCR Correction (`src/rediscover/ocr/postcorr.py`, `postcorr_tiebreaker.py`, `postcorr_bridge.py`, [docs/POST_OCR_CORRECTION_ROADMAP.md](docs/POST_OCR_CORRECTION_ROADMAP.md))**
   - Updatable per-`(script, language, model)` empirical + paleographic confusion tables across **16 profiles**, per-page multilingual routing (`MultiLanguagePostCorrector`), CTC confidence + optional top-k `OcrChar.alts` gating, compound-word & archaic-orthography shields, abbreviation separation (`<abbr>/<expan>` vs. `<sic>/<corr>`), optional line-level Viterbi decoding, and a closed-set local VLM/LLM Tier-B tie-breaker (`--tiebreak`).
   - Strictly non-destructive Layer 2 standoff exports (`postcorr_spans.jsonl`, `layer2_choice.tei.xml`, `translator_hints.txt`, `search_aliases.json`, `confusion_radar.json`) plus an interactive **Layer 2 Post-OCR Review & Human Feedback Vault** tab in OCR Studio (`:8090`) that updates confusion tables exclusively on `human_verified: true` reviews (`90.3%` Tier-A precision on the 7-pack ablation suite; `100%` precision on Byzantine Greek, Humanist Latin, 18th-c. French, 18th-c. Italian, German Kurrent, and Cairo Genizah stress tests).

---

## Repository Layout

```text
src/rediscover/
├── ocr/               # Standalone HTR engine: script_router, ctc_beam, escalation,
│   ├── adapters/      #   lexicon, word_boundary, multilingual, partial_glyph, eval_matrix
│   ├── datasets/      #   Declarative HTR registry, PAGE-XML converters & pre-flight audit
│   ├── synthetic/     #   Phase 5.3d/e physical-damage augmentation pipeline
│   └── synth_lab/     #   Realism calibrator, error-driven weight optimizer & multi-zone layout synth
├── core/              # Research lenses, playbooks, protocols, Agentic Researcher, Hangman, cross-lingual
├── domains/           # Script/language packs + `custom_collection` Bring-Your-Own-Source importer
├── ocr_studio/        # FastAPI OCR Studio web app (:8090)
├── social/            # Historical correspondence Social Graph engine (:8089)
└── ui/                # Main Research Workbench web UI (:8088)
scripts/               # Reproducible data fetchers, lexicon builders, router & Kraken trainers
tests/                 # Pytest suite covering OCR, CTC Beam, Router, Lenses, Custom Collections & Synth Lab
data/                  # Local working dir (raw scans/weights/DBs gitignored; manifests tracked)
```

---

## Quickstart & Reproduction

### 1. Python Environment (Windows / Linux / macOS)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[ocr,dev]"
```

Verify your environment and download the pretrained lightweight ONNX models + zero-leakage historical lexicons (`~12 MB` bundle):

```bash
python scripts/setup_reproduce.py --download-assets --check
```

Run the core offline test suite (no GPU or WSL2 required):

```bash
pytest tests/test_script_router.py tests/test_ctc_beam.py tests/test_phase5_multilingual_hangman_glyphs.py tests/test_word_boundary.py -v
```

### 2. Optional: Kraken HTR Environment & Pretrained Models (WSL2 on Windows or Native Linux)

Print (or run) the reproducible WSL2 Kraken + open base-model installation steps:

```bash
python scripts/setup_reproduce.py --print-wsl-setup
```

Download Rediscover's fine-tuned Kraken specialist weights & open historical HTR datasets (dual-published on **Hugging Face** and **Zenodo**):
- **Commercial-compatible models (`Apache-2.0` / `CC-BY-4.0` / `CC-BY-SA-4.0`):** https://huggingface.co/frohrweck/rediscover-models
- **Non-commercial research specialists (`CC-BY-NC-4.0`: Armenian, Sanskrit, Hell-Date Greek Papyrus):** https://huggingface.co/frohrweck/rediscover-models-nc
- **Cairo Genizah Hebrew / Judaeo-Arabic (`CC-BY-NC-SA-4.0`, optional):** https://huggingface.co/frohrweck/rediscover-hebrew-genizah-nc
- **ÖNB *Fuggerzeitungen* Full 27-Volume Diplomatic HTR Corpus (`Cod. 8949–8975`, `1568–1605`, `39,457` canvases / `6.03M` words, `CC-BY-4.0`, zero ÖNB images):** [Zenodo DOI `10.5281/zenodo.25727828`](https://doi.org/10.5281/zenodo.25727828) · [Hugging Face `frohrweck/fuggerzeitungen-htr`](https://huggingface.co/datasets/frohrweck/fuggerzeitungen-htr)
- **ÖNB *Fuggerzeitungen* Full 27-Volume Layer 2 Bilingual Enrichment (`v2.0`, `EN` + `DE` + `postcorr_l2_v1`, `18,855` blocks · `48,894` actors/places · `31,240` edges · `18,540` CMIF dispatches · `36,369` pp / `14,594` Tier-A `postcorr`, `google/gemma-4-31b-it`, `CC-BY-4.0`):** [Zenodo `v2.0` `10.5281/zenodo.25879960`](https://doi.org/10.5281/zenodo.25879960) (Concept `25794406`) · [Hugging Face `frohrweck/fuggerzeitungen-enrichment`](https://huggingface.co/datasets/frohrweck/fuggerzeitungen-enrichment)
- **Vatican Apostolic Library *Avvisi di Roma / Urbino* Full 75-Volume Diplomatic HTR Corpus (`Urb.lat.1038–1113`, `1554–1648`, `65,962` canvases / `14.17M` words, `CC-BY-4.0`, zero BAV images):** [Zenodo DOI `10.5281/zenodo.25843715`](https://doi.org/10.5281/zenodo.25843715) · [Hugging Face `frohrweck/vatican-avvisi-htr`](https://huggingface.co/datasets/frohrweck/vatican-avvisi-htr)
- **Vatican Apostolic Library *Avvisi di Roma / Urbino* Full 75-Volume Layer 2 Bilingual Enrichment (`v2.0`, `EN` + `DE` + `postcorr_l2_v1`, `56,546` blocks · `142,398` actors/places · `102,631` edges · `88,058` TEI-CMIF dispatches · `65,962` pp / `108,290` Tier-A `postcorr`, `google/gemma-4-31b-it`, `CC-BY-4.0`, zero BAV images):** [Zenodo `v2.0` `10.5281/zenodo.25879998`](https://doi.org/10.5281/zenodo.25879998) (Concept `25860404`) · [Hugging Face `frohrweck/vatican-avvisi-enrichment`](https://huggingface.co/datasets/frohrweck/vatican-avvisi-enrichment)
- **ZB Zürich *Rudolf Gwalther Correspondence, Thesaurus Hottingerianus, Wickiana & Simler Indexes* (`1535–1587+`, `71` vols / `22,020` canvases / `4.18M` words · `16,083` EN+DE blocks · `38,833` actors/places · `19,598` edges · `42,540` TEI-CMIF dispatches, `PDM 1.0` originals / `CC-BY-4.0` zero-image release):** Layer 1 [Zenodo `10.5281/zenodo.25864457`](https://doi.org/10.5281/zenodo.25864457) · [HF `gwalther-simler-zurich-htr`](https://huggingface.co/datasets/frohrweck/gwalther-simler-zurich-htr) | Layer 2 (`v2.0`, `EN` + `DE` + `postcorr_l2_v1` `22,020` pp / `3,448` Tier-A) [Zenodo `v2.0` `10.5281/zenodo.25879459`](https://doi.org/10.5281/zenodo.25879459) (Concept `25864461`) · [HF `gwalther-simler-zurich-enrichment`](https://huggingface.co/datasets/frohrweck/gwalther-simler-zurich-enrichment)
- **Kurfürst Ludwig V. *Zwölfbändiges Buch der Medizin* (`Cod. Pal. germ. 261–272`, `1526–1544`, `12` vols / `6,259` pp / `1.49M` words · `13,004` recipes):** Layer 1 [Zenodo `10.5281/zenodo.25762467`](https://doi.org/10.5281/zenodo.25762467) · [HF](https://huggingface.co/datasets/frohrweck/ludwig-v-buch-der-medizin-htr) | Layer 2 (`v2.0`, `EN` + `DE` + `postcorr_l2_v1` `6,259` pp / `1,866` Tier-A) [Zenodo `v2.0` `10.5281/zenodo.25880692`](https://doi.org/10.5281/zenodo.25880692) (Concept `25786615`) · [HF](https://huggingface.co/datasets/frohrweck/ludwig-v-buch-der-medizin-enrichment)
- **Landgrave Moritz of Hesse-Kassel's *Alchemica* (`2°/4°/8° Ms. chem. et alchem.`, UB Kassel / ORKA, `16th–17th c.`, all `190` digitized codices / `52,540` canvases / `8.08M` words / `221,186` Unicode alchemical & apothecary symbols, `CC-BY-4.0`, zero ORKA images):** Layer 1 [Zenodo `10.5281/zenodo.25894002`](https://doi.org/10.5281/zenodo.25894002) · [HF `kassel-alchemica-htr`](https://huggingface.co/datasets/frohrweck/kassel-alchemica-htr) | Layer 2 (`EN` + `DE` + `postcorr_l2_v1` `52,540` pp / `71,280` spans · `24,002` blocks · `27,215` lab protocols · `56,447` Decknamen · `10,093` actors / `4,856` edges, `google/gemma-4-31b-it`) [Zenodo `10.5281/zenodo.25894523`](https://doi.org/10.5281/zenodo.25894523) · [HF `kassel-alchemica-enrichment`](https://huggingface.co/datasets/frohrweck/kassel-alchemica-enrichment) | Alchemy HTR Specialist (`CC-BY-4.0`, `60.5%` zero-shot clean-room symbol recall): [`kassel_alchemica_ppocrv6_ft_stroke_v7_ccby.safetensors`](https://huggingface.co/frohrweck/rediscover-models/blob/main/kraken/kassel_alchemica_ppocrv6_ft_stroke_v7_ccby.safetensors)
- **Bavarian Rural Courts & Council Manuscripts (`1598–1799`, `4` vols / `1,152` pp / `142k` words, `CC-BY-4.0`, `PDM 1.0`):** Layer 1 (`v2.0`) [Zenodo `10.5281/zenodo.25871620`](https://doi.org/10.5281/zenodo.25871620) · [HF](https://huggingface.co/datasets/frohrweck/bavarian-rural-courts-htr) | Layer 2 (`v2.0`, `EN` + `DE` + Village Graph `3,081` actors / `13,620` edges + `postcorr_l2_v1`, `google/gemma-4-31b-it`) [Zenodo `10.5281/zenodo.25879471`](https://doi.org/10.5281/zenodo.25879471) · [HF](https://huggingface.co/datasets/frohrweck/bavarian-rural-courts-enrichment)
- **Bavarian Peasant Revolt `1705/06` Complete 3-Part Acts (`1912–1915` ed., `876` pp / `506k` words, `CC-BY-NC-SA-4.0`, zero BSB/MDZ images):** Layer 1 (`v2.0`) [Zenodo `10.5281/zenodo.25871623`](https://doi.org/10.5281/zenodo.25871623) · [HF](https://huggingface.co/datasets/frohrweck/bavarian-peasant-revolt-1705-ocr) | Layer 2 (`v2.0`, `EN` + `DE` + Uprising Graph `2,318` actors / `13,223` edges + `postcorr_l2_v1`, `google/gemma-4-31b-it`) [Zenodo `10.5281/zenodo.25879474`](https://doi.org/10.5281/zenodo.25879474) · [HF](https://huggingface.co/datasets/frohrweck/bavarian-peasant-revolt-1705-enrichment)
- **The Prize Papers — Chapter 1A *The Unlucky Captains* (`HCA 32`, `1741–1781`, all `25` repeat-captured masters / `47` ship dossiers / `1,423` docs / `4,079` pp / `712k` words / `176` 2D tables, `CC-BY-4.0`, zero TNA images):** Layer 1 [Zenodo `10.5281/zenodo.25803659`](https://doi.org/10.5281/zenodo.25803659) · [HF](https://huggingface.co/datasets/frohrweck/prizepapers-unlucky-captains-htr) | Layer 2 (`v2.0`, `EN` + Maritime Graph + `postcorr_l2_v1` `4,079` pp / `4,089` Tier-A, `google/gemma-4-31b-it`) [Zenodo `v2.0` `10.5281/zenodo.25880693`](https://doi.org/10.5281/zenodo.25880693) (Concept `25803691`) · [HF](https://huggingface.co/datasets/frohrweck/prizepapers-unlucky-captains-enrichment)

```bash
# Download fine-tuned Kraken specialists (add --include-synth for Wave 3 synthetic variants and --include-nc for CC-BY-NC models):
python scripts/setup_reproduce.py --download-kraken-models --kraken-dest ~/kraken-models
python scripts/setup_reproduce.py --download-kraken-models --include-synth --include-nc --kraken-dest ~/kraken-models
```

Base open-license Kraken checkpoints (downloaded directly from Zenodo into `~/kraken-models/`):
- **Arabic:** Muharaf (`10.5281/zenodo.7050270` / `14295489`, `CC-BY-4.0`)
- **Hebrew:** BiblIA (`10.5281/zenodo.5167263`, `CC-BY-NC-SA-4.0`)
- **Medieval Latin:** CATMuS-Medieval 1.6 (`CC-BY-4.0`)
- **Early Modern European:** McCATMuS V1 (`CC-BY-4.0`)
- **Byzantine Greek:** PTA `greek_minuscule_s9-12_NFC` (`10.5281/zenodo.15838142`, `CC-BY-SA-4.0`)

### 3. Fetch Open Dual-Use HTR Ground-Truth Corpora & Build Zero-Leakage Lexicons

```bash
# Fetch & audit open CC-BY / CC-BY-SA / Apache-2.0 HTR corpora into data/corpora_htr/
python scripts/fetch_diverse_htr_corpora.py

# Build zero-leakage historical lex3 dictionaries & CTC Beam bigrams (Syriac, Greek, Latin, German, European)
python scripts/build_historical_lexicons.py
```

### 4. Retrain Lightweight ONNX Routers & Partial-Glyph Encoder (CPU, ~4–6 min each)

```bash
# 12-route MobileNetV3-Small Multi-Script Router -> data/models/script_router/script_router_cnn_v1.onnx (4.03 MB)
python -m scripts.train_script_router_cnn --all --wsl-threads 4

# Phase 5.3b Masked-Glyph Siamese Encoder -> data/models/partial_glyph/masked_glyph_cnn_v1.onnx (2.35 MB)
python -m scripts.train_partial_glyph_cnn --prep-exact
python -m scripts.train_partial_glyph_cnn --train --wsl-threads 4
```

### 5. Launch Explorer Workbench & OCR Studio

```bash
# Main Historical Research Workbench (Lenses, Protocols, Custom Collections, Agentic Playbooks)
rediscover serve --port 8088

# Standalone OCR & Paleography Studio
uvicorn rediscover.ocr_studio.app:app --host 127.0.0.1 --port 8090
```

### 6. General-Purpose Research, Custom Collections, Unified HTR Ingest & Synth Lab CLI

```bash
# Explore available Research Lenses & Agentic Playbooks
rediscover lenses
rediscover playbooks

# Import your own folder of texts (.txt, .md, .csv, .jsonl, .xml/TEI, .ocr.json) or load built-in non-medical starter packs
rediscover import-collection path/to/sources --domain custom_festivals --lens civic_festival_admin
rediscover import-starter-packs

# Unified HTR dataset registry, PAGE-XML conversion & pre-flight audit
rediscover htr-list --commercial-safe
rediscover htr-preflight path/to/staged_pagexml --script latin

# Next-Wave Synthetic Lab (realism calibration, Wave 4 weight optimization, multi-zone layout synth)
rediscover synth-weights --base-preset genizah_fragment
rediscover synth-calibrate data/eval/packs/gold20_genizah_hebrew/imgs path/to/synth_dir
rediscover synth-layout path/to/clean_lines path/to/layout_out --count 24
```

---

## Established Best Practices & Scientific Standards

Rediscover follows a strict set of research and engineering conventions developed through empirical benchmarking across historical corpora and HTR training runs. Contributors and users extending the platform should maintain these practices:

### Scientific Rigor & Zero-Contamination
- **Primary Evidence vs. AI Hypotheses:** Keep manuscript witness evidence strictly separated from AI dossiers and hypotheses (`human_verified: false`); never invent cognates or overconfident glosses on thin context.
- **Read-Only Dictionaries (No Corpus Pollution):** Never merge external dictionary entries into manuscript-derived corpora, token counts, or attestation statistics. Record external dictionary matches as separate metadata (e.g., `found externally` with dictionary name + URL).
- **Zero OCR Feedback Loop:** Lacuna/Hangman solvers and language models must train strictly on **human-transcribed primary corpora**, never on OCR predictions.
- **Diplomatic Transcription & Clean Model Provenance:** Enforce literal diplomatic transcription in VLM OCR prompts (no silent "autocorrection" of rare terms). Always prioritize human ground truth; never distill proprietary cloud APIs into training data for publicly sharable model weights.
- **Transient OCR-Only Watermark Suppression (No Rights Circumvention):** `src/rediscover/ocr/watermark_ocr.py` exists **strictly** to prevent library overlay seals from corrupting temporary HTR/OCR inference in memory; never persist, publish, or redistribute watermark-stripped archival images, and always preserve the original archive attribution and license terms (`OCR_ONLY_WATERMARK_NOTICE`).

### HTR Training, Synthetic Damage & Evaluation Lineage
- **Fresh-from-Original-Base (No Chaining):** Always train clean specialist `.mlmodel` checkpoints **fresh from the original foundation base** on the full combined clean dataset (`existing_clean + new_clean`) in one run. Never chain `clean_v1 → clean_v2` or `synth_v1 → synth_v2`.
- **Separate Synthetic Models & Curriculum:** Keep synthetic-augmented models strictly separate (`<domain>_ft_synth_vN.mlmodel`, `synthetic_augmented: True`), trained fresh from the original foundation base on **~75% clean + ~25% curriculum-synthetic** lines (~70% with 1–2 damage types + thinning tail of 3–6 defects). Always apply Tier-2 zone-aware label trimming (`htr_trim`) so erased glyphs are never hallucinated, and visually inspect synthetic QC contact sheets before training.
- **Preflight, Quarantine & Split-Expert Promotion Gate:** Prefer dual-use transcribed corpora, scrub archive junk (`._*`, `__MACOSX`), run `rediscover htr-preflight` (catching `>1600px` lines, script leakage, and eval-pack leakage), and gate every candidate on frozen zero-leakage benchmarks before promotion. If a new script/hand style degrades an existing specialist, split it into a dedicated routed expert rather than diluting the specialist.
- **License-Segregated Releases & Dual-Layer Guardrail:** Every dataset tracks both `annotation_license` and `image_license` (see [docs/CORPUS_AND_LICENSE_ATLAS.md](docs/CORPUS_AND_LICENSE_ATLAS.md) and `src/rediscover/ocr/datasets/registry.py`). Commercial-compatible weights (`Apache-2.0`/`CC-BY-4.0`/`CC-BY-SA-4.0`) publish to `frohrweck/rediscover-models`, non-commercial specialists (`CC-BY-NC-4.0`/`CC-BY-NC-SA-4.0`) to `frohrweck/rediscover-models-nc`, and Cairo Genizah/BiblIA Hebrew weights to `frohrweck/rediscover-hebrew-genizah-nc` — enforced programmatically via `scripts/sync_hf_models.py`. Never bundle restricted library scans.

### Local LLM, Curation Vault & Multi-Discipline Workbench
- **Local LLM Defaults & Attribution:** Prefer MTP GGUF variants on Lemonade (`Gemma-4-31B-it-MTP-GGUF`, `Gemma-4-26B-A4B-it-MTP-GGUF`, `Qwen3.6-27B-MTP-GGUF`); disable thinking (`disable_thinking=True`) on dense models for structured JSON and batch audits. Always record which model evaluated each dossier or dictionary check (including negative results).
- **Rebuild-Proof Curation & Readable Outputs:** Preserve all human verifications, notes, and substantive dossier revisions in `data/curation/curation.db` + `curation_export.json`, retain manual passage translations across re-analyses, and surface Latin romanization + plain-English glosses alongside historical scripts.
- **Multi-Discipline & Doc Sync:** Keep lenses, prompts, and UI filters domain-general via `/api/explorer/schema`. Whenever best practices, training policies, or workflows evolve, keep `README.md`, `docs/FINETUNING_RECIPE.md`, `PROJECT.md`, `RESEARCH_ROADMAP.md`, `OCR_ROADMAP.md`, `AGENTS.md`, and `.agents/skills/*/SKILL.md` updated in sync.

---

## Configuration (Environment Variables)

Copy [`.env.example`](.env.example) to `.env` and fill in any optional values you use:

| Variable | Default | Purpose |
|---|---|---|
| `REDISCOVER_KRAKEN_MODELS_DIR` | `~/kraken-models` | Directory inside WSL2/Linux containing Kraken `.mlmodel` weights |
| `REDISCOVER_KRAKEN_PYTHON` | `~/kraken-venv/bin/python` | CPU-only Python interpreter inside WSL2/Linux with `kraken` + `torch` (default, 0% GPU) |
| `REDISCOVER_KRAKEN_ROCM_PYTHON` | `~/kraken-rocm-venv/bin/python` | Optional ROCm GPU Python interpreter inside WSL2 for 2D-Conv BLLA segmentation |
| `REDISCOVER_KRAKEN_BLLA_DEVICE` | `cpu` | Optional BLLA layout segmentation device (`cpu` default; set `cuda:0` / `rocm` to opt in to Radeon 890M ROCm GPU BLLA while keeping 1D BiLSTM HTR on CPU) |
| `LEMONADE_BASE_URL` | `http://127.0.0.1:8000/api/v1` | Optional local OpenAI-compatible VLM/LLM server for Stage 3e line rescue |
| `LEMONADE_API_KEY` | *(unset)* | Optional API key for local OpenAI-compatible server |
| `GEMINI_API_KEY` | *(unset)* | Optional Gemini API key (only used if explicitly enabled) |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token (public model downloads work without one) |

---

## Licensing: Source Code vs. Model Weights & Data

* **Source Code (`src/`, `scripts/`, `tests/`):** Licensed under **Apache-2.0** (see [LICENSE](LICENSE)). All synthetic damage & layout synthesis code (`src/rediscover/ocr/synthetic/`, `src/rediscover/ocr/synth_lab/`) is pure procedural `Apache-2.0` with zero third-party textures or fonts bundled in the package (illustrative gallery renders under `src/rediscover/ocr/synthetic/showcase/` demonstrating `CC-BY-4.0` swatches/lines are `CC-BY-4.0`).
* **Trained Model Weights (`.mlmodel`, `.safetensors`, `.onnx`):** Distributed separately via Hugging Face under their audited effective open licenses (`Apache-2.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `CC-BY-NC-4.0`, or `CC-BY-NC-SA-4.0` depending on base model + dataset annotation/image licenses — enforced by `scripts/sync_hf_models.py` and documented in [docs/CORPUS_AND_LICENSE_ATLAS.md](docs/CORPUS_AND_LICENSE_ATLAS.md) and `docs/hf_cards/`).
* **Manuscript Images & Corpora:** Never bundled in this repository; fetched reproducibly from holding libraries (IIIF) and open repositories (Zenodo, HTR-United via `scripts/discover_htr_united.py`, GitHub, Hugging Face) under each archive's terms (cataloged with split `annotation_license` & `image_license` in [data/corpora_htr/CATALOG.json](data/corpora_htr/CATALOG.json) and [default_registry.yaml](src/rediscover/ocr/datasets/default_registry.yaml)).

---

## Documentation, Roadmaps & Agent Rules

* [docs/FINETUNING_RECIPE.md](docs/FINETUNING_RECIPE.md) — **Master HTR/OCR Fine-Tuning Recipe & Empirical Playbook** (1D-BiLSTM, Kraken 7.3 `PP-OCRv6` ROCm/pre-pruning, 4-channel BLLA, synthetic curriculum, hyperparameters, and empirical lessons log — kept continuously updated).
* [docs/CORPUS_AND_LICENSE_ATLAS.md](docs/CORPUS_AND_LICENSE_ATLAS.md) — **Master Corpus & License Atlas** (all active HTR datasets, base checkpoints, text corpora, and frontier expansion archives with URLs, split `annotation_license` vs. `image_license`, and commercial-safety status).
* [OCR_ROADMAP.md](OCR_ROADMAP.md) — Detailed OCR architecture, benchmark scorecards, fine-tune licensing matrix, and retraining playbook.
* [RESEARCH_ROADMAP.md](RESEARCH_ROADMAP.md) — Philological & cross-lingual discovery roadmap and scientific standards.
* [PROJECT.md](PROJECT.md) — Historical background, system design notes, and documentation sync policy.
* [AGENTS.md](AGENTS.md) — Workspace-wide scientific, hardware, and engineering guardrails (kept in sync with the roadmaps above).
* [`.agents/skills/rediscover-ocr-training/SKILL.md`](.agents/skills/rediscover-ocr-training/SKILL.md) & [`.agents/skills/rediscover-explorer-dev/SKILL.md`](.agents/skills/rediscover-explorer-dev/SKILL.md) — Step-by-step runbooks for Kraken HTR training/releases and Explorer/Curation development.
* [src/rediscover/domains/custom_collection/README.md](src/rediscover/domains/custom_collection/README.md) — Bring-Your-Own-Source-Material custom collection importer & `collection.yaml` reference.
* [src/rediscover/ocr/datasets/README.md](src/rediscover/ocr/datasets/README.md) — Unified declarative HTR corpus registry, canonical PAGE-XML converters & pre-flight audit guide.
* [src/rediscover/ocr/synthetic/README.md](src/rediscover/ocr/synthetic/README.md) — **Synthetic Manuscript & Physical-Damage Showcase** (10 technical/notebook paper rulings, dense Beer-Lambert bleed-through, illuminated/*Kadelle*/*ekthetic* initials, torn deckled edges, wet-ink smears, quill droplets, monastery cat paws, and CA corner ink bleed).
* [src/rediscover/ocr/synth_lab/README.md](src/rediscover/ocr/synth_lab/README.md) — Next-Wave Synthetic Data Lab (Realism Calibrator, Error-Driven Wave 4 Weight Optimizer & Multi-Zone Layout Generator).
