# Rediscover

**Historical Manuscript HTR/OCR Escalation, Multi-Script ONNX Routing, CTC Beam Decoding, Physical-Width Lacuna Reconstruction & Cross-Lingual Philological Discovery.**

Rediscover combines lightweight CPU-friendly neural models, open historical HTR engines (Kraken + local VLMs), and strict zero-hallucination corpus methods to read, verify, and connect untranscribed premodern manuscripts across **Hebrew / Judaeo-Arabic, Arabic, Syriac, Ancient & Byzantine Greek, Medieval Latin, Early New High German (*Kanzleischrift* & *Kurrent*), Early Modern European, and Sanskrit**.

---

## Core Capabilities

1. **Minimal Multi-Script Visual + Text Router (`4.03 MB` ONNX CPU, `~235 ms/page`)**
   - Classifies **12 paleographic routes across 5 scripts** (`hebrew`, `arabic`, `syriac`, `greek`, `latin`) plus macro-region, century estimate, mixed-script pages, and 128-D nearest-scribe retrieval (`98.5%` script accuracy / `86.3%` route Top-1 / `93.1%` Top-2 on 131 strictly unseen held-out folios).
   - Stage 2 `TextLanguageSorter` (`<1 ms/line`) separates Judaeo-Arabic vs. Pure Hebrew, flags inline code-switching & Latin transliterations, and quarantines mislabeled or blank training scans.
   - Optional **Wave C Top-2 Warm Kraken Tie-Breaker** for low-confidence folios (`conf < 0.78`).
2. **Stage 0→4 Zero-Hallucination HTR Escalation + Warm CTC Beam Search**
   - Illumination leveling, border-aware blue-mat/graph-paper removal, automatic 180° orientation detection, autocorrelation line-pitch scaling, and persistent warm Kraken daemon decoding.
   - Raw CTC Prefix Beam Search (`src/rediscover/ocr/ctc_beam.py`) fused with strictly zero-leakage historical word & bigram LMs (`lex3` calibration Spearman $\rho = 0.83\text{–}0.98$) + per-character uncertainty clouds.
   - Optional local VLM line-crop rescue (`LightOnOCR-3`, `Medusa0.1Line-9B`, `Gemma-4-26B`, `Qwen3.6-27B` via Lemonade/OpenAI-compatible API).
3. **Phase 5: Mixed-Script Decomposition, Physical-Width Hangman & Torn-Glyph Recovery**
   - Line-level multi-script arbitration for bilingual codices (e.g., 9th-c. Greek–Latin Psalters).
   - Scribe-calibrated **Physical-Width Hangman Gap Solver** (`79–89%` exact lacuna recovery, `100%` abstention on impossible/wrong-width queries — zero OCR feedback loop).
   - Same-scroll **Masked-Glyph Siamese ONNX Encoder** (`2.35 MB`) that recovers torn/edge-clipped letters and feeds `[abc]` candidate brackets directly into Hangman.
4. **OCR Studio (`:8090`) & Philological Research / Social Graph Explorer (`:8089`)**
   - Interactive web UI for folio triage, line-crop model arenas, script taxonomy PCA maps, fragment join discovery, and cross-lingual pharmacological/historical transmission networks.

---

## Repository Layout

```text
src/rediscover/
├── ocr/               # Standalone HTR engine: script_router, ctc_beam, escalation,
│   ├── adapters/      #   lexicon, word_boundary, multilingual, partial_glyph, eval_matrix
│   └── ...            #   + Kraken WSL2/Linux warm daemon & VLM adapters
├── core/              # Hangman lacuna solver, fragment joins, stylometry, cross-lingual discovery
├── domains/           # Script/language normalizers & open corpus fetchers
├── ocr_studio/        # FastAPI OCR Studio web app (:8090)
├── social/            # Historical correspondence Social Graph engine
└── ui/                # Main Research Workbench web UI (:8089)
scripts/               # Reproducible data fetchers, lexicon builders, router & Kraken trainers
tests/                 # Pytest suite covering OCR, CTC Beam, Router, Hangman, and Studio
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

Download Rediscover's fine-tuned Kraken specialist weights from Hugging Face:
- **Commercial-compatible models (`Apache-2.0` / `CC-BY-4.0` / `CC-BY-SA-4.0`):** https://huggingface.co/frohrweck/rediscover-models
- **Cairo Genizah Hebrew / Judaeo-Arabic (`CC-BY-NC-SA-4.0`, optional):** https://huggingface.co/frohrweck/rediscover-hebrew-genizah-nc

```bash
# Download fine-tuned Kraken specialists (add --include-nc for the CC-BY-NC-SA Hebrew Genizah model):
python scripts/setup_reproduce.py --download-kraken-models --kraken-dest ~/kraken-models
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

### 5. Launch OCR Studio

```bash
uvicorn rediscover.ocr_studio.app:app --host 127.0.0.1 --port 8090
```

---

## Configuration (Environment Variables)

Copy [`.env.example`](.env.example) to `.env` and fill in any optional values you use:

| Variable | Default | Purpose |
|---|---|---|
| `REDISCOVER_KRAKEN_MODELS_DIR` | `~/kraken-models` | Directory inside WSL2/Linux containing Kraken `.mlmodel` weights |
| `REDISCOVER_KRAKEN_PYTHON` | `~/kraken-venv/bin/python` | Python interpreter inside WSL2/Linux with `kraken` + `torch` |
| `LEMONADE_BASE_URL` | `http://127.0.0.1:8000/api/v1` | Optional local OpenAI-compatible VLM/LLM server for Stage 3e line rescue |
| `LEMONADE_API_KEY` | *(unset)* | Optional API key for local OpenAI-compatible server |
| `GEMINI_API_KEY` | *(unset)* | Optional Gemini API key (only used if explicitly enabled) |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token (public model downloads work without one) |

---

## Licensing: Source Code vs. Model Weights & Data

* **Source Code (`src/`, `scripts/`, `tests/`):** Licensed under **Apache-2.0** (see [LICENSE](LICENSE)).
* **Trained Model Weights (`.mlmodel`, `.onnx`):** Distributed separately from this Git repository (e.g., via Zenodo / Hugging Face) under their respective compatible open licenses (`CC-BY-4.0`, `CC-BY-SA-4.0`, or `CC-BY-NC-SA-4.0` depending on base model & training scans — see [OCR_ROADMAP.md](OCR_ROADMAP.md) Section 7.1).
* **Manuscript Images & Corpora:** Never bundled in this repository; fetched reproducibly from holding libraries (IIIF) and open repositories (Zenodo, HTR-United, GitHub, Hugging Face) under each archive's terms (cataloged in [data/corpora_htr/CATALOG.json](data/corpora_htr/CATALOG.json)).

---

## Documentation & Roadmaps

* [OCR_ROADMAP.md](OCR_ROADMAP.md) — Detailed OCR architecture, benchmark scorecards, fine-tune licensing matrix, and retraining playbook.
* [RESEARCH_ROADMAP.md](RESEARCH_ROADMAP.md) — Philological & cross-lingual discovery roadmap.
* [PROJECT.md](PROJECT.md) — Historical background and system design notes.
