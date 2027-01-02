---
name: rediscover-archival-transcription
description: End-to-end runbook for running archival manuscript transcription campaigns (IIIF/PDF ingestion, rights & visual pre-audit, stratified A/B HTR benchmarking, dual-GPU CUDA+ROCm Layer 1 diplomatic transcription, Hugging Face + Zenodo DOI dual-publishing, Layer 2 local LLM translation/triage/social-graph export, and courtesy archive outreach). Activate whenever starting, running, benchmarking, translating, or publishing an archival transcription project.
---

# Rediscover End-to-End Archival Transcription Runbook

Follow this runbook alongside the canonical human- & agent-facing master guide in **[`docs/ARCHIVAL_TRANSCRIPTION_PLAYBOOK.md`](../../../docs/ARCHIVAL_TRANSCRIPTION_PLAYBOOK.md)**, the partial-series ledger in **[`docs/SERIES_COMPLETION_TRACKER.md`](../../../docs/SERIES_COMPLETION_TRACKER.md)** (always record partial multi-volume series & known untranscribed sibling volumes!), and the reusable scaffold in **[`templates/archival_project/`](../../../templates/archival_project/)**. Whenever a campaign reveals a new IIIF quirk, hardware speed recipe, schema field, or publishing rule, update **both** this `SKILL.md` and `docs/ARCHIVAL_TRANSCRIPTION_PLAYBOOK.md`.

---

## Core Architecture: Strict Two-Layer Epistemic Separation

Always separate every archival transcription project into two clean, independently versioned layers:

- **Layer 1 (`v1.0` — Diplomatic HTR Transcripts):** Verbatim machine transcription (`human_verified: false`), exact model + segmenter attribution (`frohrweck/rediscover-models`), per-page confidence, ordered line arrays, and clickable IIIF/viewer provenance URIs back to the holding library. **Zero LLM rewriting.**
- **Layer 2 (`v2.0` — Translations, Discovery Digests, CMIF & Social Graphs):** Plain-English translations/glosses, modern-language normalizations, entity/event triage, correspondence CMIF XML, and dated actor/place Social Graphs (`social_graph.json` / `.graphml`) generated via local Lemonade LLMs (`human_verified: false`, model-attributed). Publish as a separate Hugging Face dataset config (`enrichment` / `translations_and_graph`) and Zenodo `v2.0` version under the same concept DOI.

---

## 6-Phase End-to-End Execution Gate Checklist

### Phase 0 — Discovery, Rights Audit & Visual Sample Inspection (MANDATORY)
1. Scaffold a new project workspace (optional helper):
   ```powershell
   .venv\Scripts\python.exe scripts/init_archival_project.py --slug <project_slug> --title "<Title>" --archive "<Institution>"
   ```
2. **Verify BOTH `image_license` and `metadata_license` directly from the archive's live manifest/API** (never guess from a blog post or summary table!):
   - `PDM 1.0` / `CC0 1.0` / `CC-BY-4.0`: scans & highlight crops may be shared openly with attribution.
   - `CC-BY-NC-*` or institutional clickwrap (e.g., ÖNB `ONB-Rights-Inquiry-Required`, Gallica, CUDL, DigiVatLib): cache scans **strictly locally** for HTR and ship **zero raw image bytes** in public releases (link back via official IIIF/viewer URIs only).
3. **Visually inspect 1–2 interior pages per volume** (`read_file` on JPEG) before choosing models — catches print vs. handwriting surprises (e.g., 1914 Antiqua print inside an archival series), bilingual switches, margin layouts, and bleed-through.

### Phase 1 — Polite Pre-Downloading & Blank Filtering (`0% GPU`)
- Respect holding-library servers strictly:
  - **Global `download.lock` mutex** whenever running dual-GPU workers (at most **1 process** fetching from an archive host at a time — concurrent bursts trigger `WinError 10054` / rate-limit resets).
  - **`max_workers=2`**, polite per-image sleep **`0.18–0.22s`**, **atomic `.jpg.tmp -> .jpg`** writes, **`7x` exponential backoff (`2s..60s`)**, and per-canvas failure tolerance (fail volume only if `>5%` canvases fail).
  - Check free disk space (`min_free_gb >= 80 GB` guard) before bulk pulls.
- Run blank/binding ink-density filter (`ink_frac < 0.0040` or dark binding `median < 95`) and Visual Script Router v5 (`load_best_router(..., prefer_cnn=True)` + `constrain_route_by_archive_prior(...)`) when a corpus mixes scripts.

### Phase 2 — Mandatory Stratified Random-Page A/B Benchmark & Visual QC
**NEVER burn multi-hour GPU runs on an unseen archival hand without benchmarking first!**
1. Sample **3 stratified non-blank pages per book/series** (1 early, 1 mid, 1 late folio, fixed seed) to capture scribe & ink drift across years.
2. Run **2–3 candidate `PP-OCRv6` specialists** head-to-head on RTX 5060 Ti CUDA (`~30–60s` total) and save **BLLA red-baseline overlay images** (`*_seg.jpg`) alongside transcripts + `mean`/`p10` confidence tables (reference implementation: `scripts/benchmark_bavarikon_samples.py`).
3. **Visually inspect overlays & lines side-by-side** with `read_file`:
   - Check BLLA bleed-through rejection, giant baroque margin initials, multi-column reading order, and actual visual CER.
   - Pick the empirical winner (prefer commercial-safe `CC-BY-4.0` / `CC-BY-SA-4.0` / `Apache-2.0` checkpoints whenever accuracy is comparable!).
   - **Decision Gate:** If visual CER is `<= 8–10%` and lines are clean → proceed to Phase 3. If severe failure (`>20%` CER or broken segmentation) → pause and improve the model/segmenter via `rediscover-ocr-training` first.

### Phase 3 — Dual-GPU Full-Corpus Layer 1 Diplomatic HTR
Maximize hardware without starving Chrome Remote Desktop (`<= 7/24` CPU threads total):
- **Worker A — RTX 5060 Ti 16GB (`cuda`, `--direction forward`, `~1,300–2,800 pp/hr`):**
  - `~/kraken-cuda-venv/bin/python`, `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, **`if torch.cuda.is_available(): torch.set_float32_matmul_precision("high")`** (TF32 Tensor-Core standard — never `"medium"` on delicate fine-tunes), `blla.segment(..., device="cuda:0")`, `PP-OCRv6` `batch_size=32`, `precision="32-true"`.
- **Worker B — AMD Radeon 890M iGPU (`rocm`, `--direction reverse`, `~380–465 pp/hr`):**
  - `~/kraken-rocm-venv/bin/python`, **`HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 MIOPEN_FIND_MODE=FAST TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=3`** (OMIT `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL` during dynamic-width inference!), **`blla.segment(..., device="cpu")`**, `PP-OCRv6` `batch_size=16`, `precision="32-true"`.
- **Kraken 7 `.safetensors` Inference API:** Always call `net = load_models(path, tasks=["recognition"])[0]` → `net.prepare_for_inference(RecognitionInferenceConfig(...))` → `list(net.predict(im, seg))` (never legacy `rpred.rpred` on `PPOCRv6Recognizer`).
- **Crash-Proof Queueing & Photo-Finish Scheduling:**
  - Atomic per-volume `O_CREAT | O_EXCL` locks (`locks/<vol>.lock`), per-page `fh.flush()` to `pages_ocr.jsonl` for instant resume, `DONE.json` summary per volume, and live `STATUS.md`.
  - Order workload / directions so the **slower iGPU never grabs the final huge volume** while the 5060 Ti sits idle (aim for both GPUs to finish within ~15 min of each other!).
  - Reference runners: `scripts/run_fuggerzeitungen_corpus_htr.py`, `scripts/run_bavarikon_rural_courts.py`.

### Phase 4 — QA Audit & Dual-Publishing (`Zenodo DOI` + `Hugging Face`)
Follow the repository **Dual-Publishing Policy** (reference packager: `scripts/package_fuggerzeitungen_htr_release.py`):
1. **Normalize & Audit (`QA_AUDIT_REPORT.json`):**
   - Uniform schema across every volume/book; deduplicate & sort `canvas_index`; assert `0` canvas count mismatches and report any `htr_error`.
   - **Hard Privacy & Rights Assertions:** Assert `0` leaked `local_path` / Windows user paths, `human_verified == False` on 100% of machine HTR rows, valid `https://` archive provenance URIs, and **`0` raw image files** whenever `image_license` is restricted/NC.
2. **Build Unified Release Bundle (`data/releases/<slug>_v1/`):**
   - `data/<slug>_v1.parquet` (zstd level 9, explicit PyArrow schema for instant HF Dataset Viewer).
   - `volumes/<vol>.jsonl.gz` (compact per-volume JSONL).
   - `volumes_summary.csv` & `.json`, `datapackage.json` (Frictionless Data), `CITATION.cff`, `.zenodo.json`, `QA_AUDIT_REPORT.json`, `README.md` (HF YAML Dataset Card), and `SHA256SUMS.txt` (verify 100% of checksums on disk!).
   - `data/releases/<slug>_v1.0_zenodo.zip` for 1-click Zenodo deposit.
3. **Publish Order (Mint/Reserve DOI First → Embed DOI → Zenodo Direct Bucket API via WSL2 → Hugging Face):**
   - **Step A (Zenodo Draft + Reserve DOI):** Create the Zenodo draft (either via API or browser at `https://zenodo.org/uploads/new`) and click **"Get a DOI now!"** (`Reserve DOI`) to lock in the permanent DOI `10.5281/zenodo.<ID>` *before* uploading the archive! Keep strictly separate Zenodo records & HF repos whenever source licenses differ (e.g., never mix `PDM 1.0`/`CC-BY-4.0` raw MSS with `CC-BY-NC-SA-4.0` scans!).
   - **Step B (Embed DOI & Upload ZIP via WSL2 OpenSSL `curl` Direct Bucket API — CRITICAL WINDOWS FIX!):**
     - **Why NOT Windows browser / Windows `curl.exe` / Python `urllib`:** Windows Schannel TLS + Zenodo's InvenioRDM `/api/records/{id}/draft/files/.../content` endpoint frequently hits `SSL EOF` / `ERR_CONNECTION_RESET` / `HTTP 400` on multi-MB `PUT` uploads (and concurrent multi-tab uploads trip Zenodo throttling).
     - **Permanent 1-Command Fix (`scripts/upload_zenodo_draft.py`):** Re-run the packager with `--zenodo-doi 10.5281/zenodo.<ID>` so the reserved DOI is embedded directly inside `README.md` & `CITATION.cff` *inside* the ZIP, then stream the ZIP straight into Zenodo's direct `bucket` endpoint (`GET /api/deposit/depositions/{id}` → `links.bucket` → `PUT {bucket}/{filename}`) using **WSL2 Linux OpenSSL `curl -sS --fail-with-body -H "Authorization: Bearer $TOK" -H "Expect:" -T <wsl_zip>`**! Token lives strictly in gitignored `data/private/zenodo.local.json` (`{"token": "..."}`) or `.env` (`ZENODO_TOKEN=...`).
     - Verify MD5 match, then publish (`--publish` ONLY with user approval!) and record BOTH the **version DOI** (`10.5281/zenodo.<ID>`) and the **Concept DOI** ("Cite all versions" — used to append future volumes or `v2.0` re-translations cleanly via Zenodo's "New version" workflow!).
   - **Step C (Hugging Face):** Push the DOI-cross-linked folder to `frohrweck/<slug>` (`repo_type="dataset"`, using Python with `huggingface_hub`, e.g., `C:\Users\Flervius\AppData\Local\Programs\Python\Python312\python.exe`).
   - **Step D (Lightweight Translation Model Callout):** Whenever Layer 2 translations use a smaller/faster local model (e.g. `Gemma-4-26B-A4B-it-MTP` MoE or `Gemma-4-12B-it-MTP`), explicitly state in `README.md`, `DISCOVERY_DIGEST_{EN,DE}.md`, and `.zenodo.json` that **v1.0 used a smaller/more lightweight local model and later editions (`v2.0+`) may re-translate with a larger model for improved accuracy**.
   - **Step E (GitHub Sync):** Update `README.md`, `docs/SERIES_COMPLETION_TRACKER.md`, and `docs/CORPUS_AND_LICENSE_ATLAS.md` with both live links and push scripts/docs cleanly (respecting any concurrent session file boundaries!).

### Phase 5 — Layer 2 Hints-Augmented Post-OCR + Bilingual LLM Enrichment, Translation & Social Graph
Run **after** Layer 1 HTR volumes complete (or **in parallel via `--watch --require-postcorr`** using zero-GPU OpenRouter while dual GPUs finish remaining volumes; reference: `scripts/run_kassel_postcorr_batch.py` + `scripts/run_kassel_alchemica_enrichment.py`):
- **Step 5a — Standoff Post-OCR (`postcorr v1.0` · Canonical `postcorr_l2_v1` Bundle) in Hints Mode (CRITICAL — Never Pre-Mutate Layer 1!):**
  - Run `postcorr v1.0` **exclusively through the canonical exporters `write_postcorr_bundle(..., public_safe=True)` (per volume) + `write_corpus_postcorr_rollup(out_root, slug="<slug>", public_safe=True)` (multi-volume rollup)** in `src/rediscover/ocr/postcorr_bridge.py` so every agent emits the **exact same 9-file `postcorr_l2_v1` bundle** per volume plus identical `layer2_postcorr/` Parquets, `CORPUS_CONFUSION_RADAR.json`, and atomic `manifest.json` with zero leaked local paths. Host `layer2_postcorr/` inside the **Layer 2 `-enrichment` HF repo** (keeping Layer 1 `-htr` pure diplomatic) and declare **two separate YAML `configs:`** (`layer2_postcorr_pages` + `layer2_postcorr_spans`) alongside `default` in `README.md` so the HF Dataset Viewer never hits a schema conflict (full contract in `docs/POST_OCR_CORRECTION_ROADMAP.md` §6).
  - **Hints-Augmented Handoff Rule:** Always send **100% untouched raw Layer 1 diplomatic text** to the LLM and append each volume's `translator_hints.txt` to the `EN` & `DE` system prompts with an explicit **domain-vocabulary safeguard** (*accept genuine paleographic slips & abbreviations confirmed by sentence context, e.g. `oqua → aqua`, `olcum → oleum`, `sliessen → fliessen`, `auru → aurum`, while ignoring statistical misfires on valid historical/domain terms such as `sieden` [boil], `annoch` [still], Decknamen, symbols, or proper names*). Never feed pre-mutated `layer2_reading.txt` in place of diplomatic Layer 1!
- **Step 5b — LLM Backends (Local Lemonade OR OpenRouter):**
  - **Local Lemonade Server (`http://192.168.86.208:8000/api/v1`):** Never co-load two 26B–31B models simultaneously (`vk::Device::allocateMemory: ErrorOutOfDeviceMemory`). Load **solo `Gemma-4-12B-it-MTP-GGUF`** (high-throughput triage, `~4.5–5.5s`/block) or **solo `Gemma-4-31B-it-MTP-GGUF`** (deep dossiers) with `"chat_template_kwargs": {"enable_thinking": False}`.
  - **OpenRouter Cloud Batch (`src/rediscover/core/llm_provider.py`):** Default to dense **`google/gemma-4-31b-it`** with **`provider_sort="price"`** (`provider: {"sort": "price"}`) and **`disable_thinking=True`** (`reasoning: {"effort": "none", "exclude": True}`) for large multi-volume campaigns (`0%` local GPU usage — safe to run in parallel with dual-GPU HTR!). Remember: **Layer 2 ONLY** — never distill cloud outputs into sharable HTR weights.
- **Zero-Truncation Chunking Rule:** Split into `<= 2` pages (`<= 7,500` chars) with prompt slice `>= 12,000` chars so **0% of page text is silently truncated**.
- **Two-Pass Bilingual Translation Preference (`EN` + `DE` — Mandatory for All Campaigns):**
  - **Pass 1 — English (`en`):** `DISCOVERY_DIGEST_EN.md`, English translation fields in structured JSONL/CMIF/Social Graph, and international public Layer 2 releases.
  - **Pass 2 — Modern Standard German (`de`):** Readable modern German translations (`*_uebersetzung_de.md` + `DISCOVERY_DIGEST_DE.md` / Highlights & Kuriositäten, matching the `Traunkirchensia` style) uploaded to a dedicated project folder on **Google Drive** via `gdrive mutate upload`, **always led by a top-sorted master index (`00_INHALTSVERZEICHNIS_DE.md` with per-volume summaries, topic guide, and highlight jump-links via `scripts/build_drive_inhaltsverzeichnis_de.py`)**, **a dedicated top-sorted German Magic, Witchcraft & Folklore Guide (`00_MAGIE_HEXEN_VOLKSGLAUBE_DE.md`, following `scripts/build_magic_folklore_guides_de.py` — false-positive-scrubbed chapters for witchcraft, curses, alchemy, ghosts, exorcisms, prophecies, sky omens, mythical creatures & *Sagen*-worthy curiosities whenever the corpus has genuine matches)**, and **accompanied by a subfolder `Original_Transkriptionen_Diplomatisch/` containing the raw Layer 1 diplomatic transcripts (`*_fulltext.txt`)** so the user's mum can browse the whole collection from one index, dive straight into folklore & supernatural stories, and compare the modern German edition directly against the original transcription.
  - **Strict Privacy & Ask-Before-Sharing Rule:** Personal/family email addresses live **exclusively** in the gitignored local file `data/private/family_contacts.local.json` — **NEVER** write or echo them into git-tracked files, docs, commits, or public releases. After uploading the German edition to Google Drive, **ALWAYS ask the user explicitly if they want to share it with their mum** before running `gdrive mutate share`!
- **Accessibility & Structure:** Every digest entry and card must expose:
  1. **Plain-English (`EN`) AND Modern German (`DE`) translations / summaries**
  2. **Original diplomatic quote**
  3. **Clickable archive viewer URL** (and cropped highlight images ONLY for `PDM 1.0`/`CC0` collections!)
  4. **Model attribution + `human_verified: false`**
- **Standard Exports:** `cases.jsonl` / `correspondence.jsonl`, `cmif.xml` (for letter/newsletter corpora), `social_graph.json` + `social_graph.graphml` (actors, places, dated directed edges), `DISCOVERY_DIGEST_EN.md`, `DISCOVERY_DIGEST_DE.md` (+ per-volume `*_uebersetzung_de.md`), and optional **`layer2_postcorr/`** standoff overlay (`scripts/run_postcorr_layer2.py` → `postcorr_spans.jsonl`, `layer2_choice.tei.xml`, `translator_hints.txt`, `search_aliases.json`, `confusion_radar.json`, strictly `human_verified: false` and never overwriting Layer 1).
- **Publish Layer 2** as a separate config/version (`v2.0`) linked to Layer 1's concept DOI & HF dataset repo, and upload the German reading edition to Google Drive (asking before sharing!).

### Phase 6 — Archival Etiquette & Courtesy Outreach
Whenever publishing a complete collection derived from an institutional library/archive (ÖNB, bavarikon/BSB, Stadtarchiv Wasserburg, e-codices, Wellcome, etc.):
- Verify the holding institution's official Digital Labs & Manuscript/Archive department email addresses via `search_web`.
- Draft a **polite bilingual (local language + brief English summary) courtesy email** thanking them for open digitization/IIIF access, sharing the live Zenodo DOI + Hugging Face URLs, explicitly confirming **zero restricted-image redistribution** (or proper `PDM 1.0` attribution) and `human_verified: false` framing.
- **ALWAYS save as a Gmail Draft (`gmail mutate create-draft`) — NEVER send without explicit user review and approval!**
