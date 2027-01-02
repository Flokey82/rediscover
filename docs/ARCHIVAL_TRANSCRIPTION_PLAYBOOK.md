# Rediscover End-to-End Archival Transcription & Publishing Playbook

> **Canonical human- and agent-facing blueprint for taking any historical archival collection from raw IIIF manifests / PDFs all the way to QA-verified, dual-published (Zenodo DOI + Hugging Face) diplomatic HTR corpora, plain-English Discovery Digests, CMIF exports, and historical Social Graphs.**
>
> **Companion Agent Skill:** [`.agents/skills/rediscover-archival-transcription/SKILL.md`](../.agents/skills/rediscover-archival-transcription/SKILL.md)  
> **Starter Template & Scaffolder:** [`templates/archival_project/`](../templates/archival_project/) · [`scripts/init_archival_project.py`](../scripts/init_archival_project.py)  
> **Reference Production Campaigns:**
> - **ÖNB *Fuggerzeitungen* (`Cod. 8949–8975`, `1568–1605`):** `27` volumes · `39,457` canvases · `6,029,008` words · `0` errors · [Zenodo `10.5281/zenodo.25727828`](https://doi.org/10.5281/zenodo.25727828) · [HF `frohrweck/fuggerzeitungen-htr`](https://huggingface.co/datasets/frohrweck/fuggerzeitungen-htr)
> - **bavarikon / MDZ Rural Court & Council Books (`1598–1799`):** `5` books · `1,715` pages (`4` `PDM 1.0` + `1` `CC-BY-NC-SA 4.0`)

---

## 1. Standard Project Directory Structure

Every archival transcription campaign uses the same predictable, gitignore-safe layout (scans, outputs, and releases stay in `data/` while declarative config and reproducible scripts live in `projects/` and `scripts/`):

```text
projects/<project_slug>/
├── project.yaml                  # Declarative manifest: archive, volumes, verified licenses, specialists, contacts
├── README.md                     # Human overview, benchmark decisions, findings & release links
└── courtesy_email.md             # Draft outreach letter to the holding archive (saved to Gmail Drafts)

data/
├── scans/<project_slug>/         # Local-only scan cache (NEVER committed or redistributed unless PDM/CC0!)
│   └── <volume_id>/
│       ├── manifest_raw.json     # Raw IIIF / archive object JSON
│       ├── pages_meta.json       # Blank flags, ink_frac, visual script routes, IIIF provenance URIs
│       └── <vol>_p0000.jpg ...
├── eval/<project_slug>_qc/       # Phase 2 stratified random-page A/B benchmark + BLLA overlays
│   ├── BENCHMARK_REPORT.md
│   ├── benchmark_results.json
│   └── <vol>_pXXXX_{clean,seg}.jpg
├── exports/<project_slug>/       # Phase 3 (Layer 1 HTR) & Phase 5 (Layer 2 Enrichment) working outputs
│   ├── STATUS.md                 # Live Markdown progress dashboard
│   ├── locks/                    # Atomic volume locks + global download.lock
│   ├── <volume_id>/
│   │   ├── pages_ocr.jsonl       # Append-flushed per-page diplomatic HTR
│   │   └── DONE.json             # Per-volume stats summary
│   └── enrichment/               # Layer 2 outputs (kept strictly separate from Layer 1!)
│       ├── dispatches_or_cases.jsonl
│       ├── DISCOVERY_DIGEST.md   # Plain-English + original quotes + viewer links (+ PDM highlight crops)
│       ├── cmif.xml              # Correspondence Metadata Interchange Format (when applicable)
│       ├── social_graph.json
│       └── social_graph.graphml
└── releases/<project_slug>_v1/   # Phase 4 clean dual-publish package (ZERO restricted images!)
    ├── README.md                 # Hugging Face YAML Dataset Card + Zenodo DOI badge
    ├── data/<project_slug>_v1.parquet
    ├── volumes/<volume_id>.jsonl.gz
    ├── volumes_summary.csv & .json
    ├── datapackage.json
    ├── CITATION.cff
    ├── .zenodo.json
    ├── QA_AUDIT_REPORT.json
    └── SHA256SUMS.txt
data/releases/<project_slug>_v1.0_zenodo.zip
```

---

## 2. Two-Layer Epistemic Separation (Non-Negotiable)

| Layer | Version / HF Config | Contents | `human_verified` | May Include LLM Rewriting? |
|---|---|---|---|---|
| **Layer 1: Primary Diplomatic HTR** | `v1.0` (`htr_pages`) | Literal page/line HTR, confidence scores, script routes, model attribution, IIIF provenance URIs | `false` | **NEVER** |
| **Layer 2: Interpretive Enrichment** | `v2.0` (`enrichment` / `translations_and_graph`) | Plain-English translations, modern-language normalization, event/case triage, CMIF XML, dated Social Graphs, Discovery Digests | `false` | Yes (with exact LLM attribution) |

**Why separate them?**
1. Linguists, historians, and NLP researchers can analyze raw diplomatic orthography without AI normalization contaminating primary witness text.
2. Layer 1 delivers immediate full-text search value across tens of thousands of pages while Layer 2 can be re-run cleanly whenever stronger local LLMs appear.
3. Both layers share one Hugging Face repo (via separate dataset configs) and one Zenodo Concept DOI (via `v1.0` → `v2.0` versioning).

---

## 3. End-to-End 6-Phase Workflow

### Phase 0: Discovery, Live Rights Verification & Visual Sample Check
1. Scaffold with:
   ```powershell
   .venv\Scripts\python.exe scripts/init_archival_project.py `
     --slug my_archive_1600 `
     --title "My Archive Series (1600-1650)" `
     --archive "Holding Institution Name"
   ```
2. **Always probe the live IIIF manifest / object JSON** to verify BOTH `image_license` and `metadata_license` per volume — do not assume every volume in a portal shares one license (e.g., bavarikon `AWA-AKT` manuscripts are `PDM 1.0`, whereas `BSB-MDZ` 1914 editions on the same portal can be `CC-BY-NC-SA-4.0`).
3. **Visually inspect 1–2 interior pages per book** before writing any runner:
   - Confirms exact script & period (`Kanzleischrift`, `Kurrent`, `16c Humanist`, printed `Antiqua`/`Fraktur`, Arabic/Hebrew/Greek/etc.).
   - Flags multi-column layouts, heavy verso bleed-through, margin columns, folded packets, or blank flyleaves.

### Phase 1: Polite Pre-Downloading & Metadata Indexing (`0% GPU`)
- **Strict Archival Netiquette:**
  - Always serialize downloads across workers using a global `locks/download.lock` mutex (only **one** process talks to an archive host at a time).
  - Cap concurrency to `max_workers=2` with `0.18–0.22s` spacing, `7×` exponential backoff (`2s..60s`), and atomic `.jpg.tmp → .jpg` writes.
  - Enforce a `min_free_gb >= 80 GB` disk guard before bulk downloads.
- Filter blank/binding pages (`ink_frac < 0.0040` or `median < 95`) and run Visual Script Router v5 when volumes contain multiple scripts/languages.

### Phase 2: Stratified Random-Page A/B Benchmark & Visual QC (Mandatory Gate)
Before transcribing hundreds or thousands of pages:
1. Sample **3 stratified non-blank pages per book** (1 early, 1 middle, 1 late folio — catches hand changes across decades).
2. Run **2–3 candidate `PP-OCRv6` models** head-to-head on GPU (`~30–60s` total) and render **BLLA red-baseline overlay JPEGs** (`*_seg.jpg`).
3. Inspect the overlays and transcripts side-by-side:
   - Verify BLLA rejects verso bleed-through cleanly and captures headers/columns accurately.
   - Measure estimated visual CER and check `mean` + `p10` confidence.
   - Prefer `CC-BY-4.0` / `CC-BY-SA-4.0` / `Apache-2.0` commercial-safe checkpoints unless an NC specialist yields a decisive accuracy jump (and document the choice explicitly).
   - **Go / Tune Gate:** Proceed to Phase 3 if visual CER is `<= 8–10%` and lines are clean; otherwise log failure modes (e.g., currency ligatures, ornate capitals) and run targeted fine-tuning via [`FINETUNING_RECIPE.md`](FINETUNING_RECIPE.md) first.

### Phase 3: Dual-GPU Full-Corpus Layer 1 Diplomatic HTR
Run both local GPUs simultaneously with zero contention and responsive Chrome Remote Desktop (`<= 7/24` CPU threads total):

| Worker | Device | Venv & Env | Segmenter | Recognizer | Real-World Speed |
|---|---|---|---|---|---|
| **Worker A (`forward`)** | NVIDIA RTX 5060 Ti 16GB (`cuda`) | `~/kraken-cuda-venv` · `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` · `torch.set_float32_matmul_precision("high")` | `blla_wave10_commercial` on `cuda:0` | `PP-OCRv6` `batch_size=32`, `32-true` | `1,300–2,800 pp/hr` |
| **Worker B (`reverse`)** | AMD Radeon 890M iGPU (`rocm`) | `~/kraken-rocm-venv` · `HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 MIOPEN_FIND_MODE=FAST TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=3` *(no AOTRITON!)* | `blla_wave10_commercial` on `cpu` | `PP-OCRv6` `batch_size=16`, `32-true` | `380–465 pp/hr` |

- **Photo-Finish Load Balancing Rule:** Allocate ~20–25% of pages (smaller volumes or reverse tail) to the Radeon 890M and ~75–80% to the RTX 5060 Ti so **the slower iGPU never claims the final huge volume** while the 5060 Ti finishes early.
- **Crash-Proof Checkpointing:** Flush every single page to `pages_ocr.jsonl` (`fh.flush()`), hold atomic `O_CREAT | O_EXCL` per-volume locks, write `DONE.json` on completion, and update `STATUS.md`.

### Phase 4: QA Audit & Dual-Publishing (`Zenodo DOI` + `Hugging Face`)
Every public Layer 1 release must pass automated QA gates before upload:
1. **Integrity Checks:** `0` missing/duplicate canvases, uniform normalized schema across all volumes, explicit `htr_error` accounting, `35/35` (100%) `SHA256SUMS.txt` verification.
2. **Privacy & Archival Rights Gates:**
   - Assert `0` leaked local filesystem paths (`local_path`, `C:/Users/...`).
   - Assert `human_verified == False` on 100% of machine HTR rows.
   - Assert `0` raw image files inside the release directory whenever `image_license` is non-public-domain / restricted.
   - Include clickable `viewer_url`, `iiif_manifest_url`, and `canvas_id` on every single row.
3. **Standard Dual-Publish Sequence (Reserve DOI → Embed → WSL2 Bucket Upload → Hugging Face):**
   - **Step 1 — Zenodo Draft & Reserve DOI:** Create the Zenodo draft (`https://zenodo.org/uploads/new`), fill Resource Type (`Dataset`), strict license (`CC-BY-4.0` for `PDM 1.0` sources; separate `CC-BY-NC-SA-4.0` zero-image record for NC sources — never mix!), languages, keywords, version `1.0.0`, related identifiers, and click **"Get a DOI now!"** (`Reserve DOI`) to obtain `10.5281/zenodo.<ID>` before uploading.
   - **Step 2 — Embed DOI & Upload via WSL2 OpenSSL `curl` Direct Bucket API (`scripts/upload_zenodo_draft.py`):**
     - Re-run the packager with `--zenodo-doi 10.5281/zenodo.<ID>` so even the Zenodo ZIP's own `README.md` and `CITATION.cff` carry its permanent DOI.
     - **Windows TLS / Browser Stall Fix:** Zenodo's browser uploader and Windows `schannel` `curl.exe` / `urllib` frequently hit `SSL EOF` / `ERR_CONNECTION_RESET` / `HTTP 400` on multi-MB `PUT /draft/files/.../content` uploads (especially when uploading two tabs concurrently). Always upload via **`scripts/upload_zenodo_draft.py`** (reads `ZENODO_TOKEN` from strictly gitignored `data/private/zenodo.local.json` or `.env`), which queries Zenodo's **direct bucket URL** (`GET /api/deposit/depositions/{id}` → `links.bucket`) and streams via **WSL2 Linux OpenSSL `curl`** (`-H "Expect:" -T <wsl_zip>`) with automatic MD5 verification.
     - Pass `--publish` only after user approval, and record BOTH the **version DOI** (`10.5281/zenodo.<ID>`) and Zenodo's **Concept DOI** ("Cite all versions" — lets us append new volumes or larger-model `v2.0` re-translations cleanly under the same record via Zenodo's *New version* workflow!).
   - **Step 3 — Hugging Face (`frohrweck/<slug>`):** Upload the DOI-cross-linked folder (`data/*.parquet`, `volumes/*.jsonl.gz`, separated `layer2_enrichment/`, metadata files) to Hugging Face (`repo_type="dataset"`). Always explicitly note in `README.md`, digests, and `.zenodo.json` whenever a lighter/smaller local model was used for `v1.0` Layer 2 translations and that later editions (`v2.0+`) may re-translate with a larger model for improved accuracy.
   - **Step 4 — GitHub Sync:** Record both live DOIs & Hugging Face links in [`README.md`](../README.md), [`docs/SERIES_COMPLETION_TRACKER.md`](SERIES_COMPLETION_TRACKER.md), and [`docs/CORPUS_AND_LICENSE_ATLAS.md`](CORPUS_AND_LICENSE_ATLAS.md), and push reproducible pipeline scripts.

### Phase 5: Layer 2 Bilingual Local LLM Translations (`EN` + `DE`), Triage, Social Graph & Google Drive Edition
- Run **solo dense MTP model** on local Lemonade (`Gemma-4-12B-it-MTP-GGUF` for high-throughput triage at `~5s`/block, or solo `Gemma-4-31B-it-MTP-GGUF` for deep dossiers — **never co-load two 26B–31B models** in Vulkan VRAM!).
- Disable thinking (`"chat_template_kwargs": {"enable_thinking": False}`) for structured JSON stability.
- **Zero-Truncation Chunking:** Keep blocks `<= 2` pages (`<= 7,500` chars) inside a `>= 12,000`-char prompt slice so zero lines are dropped.
- **Mandatory Two-Pass Bilingual Translations:**
  1. **Pass A — English (`en`):** `DISCOVERY_DIGEST_EN.md`, English translation/summary fields in `correspondence.jsonl` / `cases.jsonl`, `cmif.xml`, and `social_graph.{json,graphml}` (for international public `v2.0` releases on Zenodo & Hugging Face).
  2. **Pass B — Modern Standard German (`de`):** Readable modern German reading edition (`DISCOVERY_DIGEST_DE.md` + per-book `*_uebersetzung_de.md`, preserving historical names, places, and charm) uploaded to a dedicated project folder on **Google Drive** via `gdrive mutate upload`, **always led by a top-sorted master table of contents (`00_INHALTSVERZEICHNIS_DE.md` with per-volume summaries, topic guide, and highlight jump-links via `scripts/build_drive_inhaltsverzeichnis_de.py`)**, **a dedicated top-sorted German Magic, Witchcraft & Folklore Guide (`00_MAGIE_HEXEN_VOLKSGLAUBE_DE.md`, following `scripts/build_magic_folklore_guides_de.py` — covering witchcraft, curses, alchemy, ghosts, demons/exorcisms, astrology/prophecies, omens, mythical creatures & *Sagen*-worthy curiosities whenever the corpus yields genuine matches)**, and **accompanied by a subfolder `Original_Transkriptionen_Diplomatisch/` containing the raw Layer 1 diplomatic transcripts (`*_fulltext.txt`)** so the user's mum can navigate straight to interesting topics, dive straight into folklore & supernatural stories, and compare the modern German translation with the original transcription side by side.
- **Strict Privacy & Ask-Before-Sharing Rule:** Personal/family contact details are stored **strictly locally** in gitignored `data/private/family_contacts.local.json` (never committed or echoed into tracked docs/releases). After uploading the German reading edition to Google Drive, **always ask the user explicitly whether to share the folder with their mum** before executing `gdrive mutate share`.
- **Required Provenance:** Include original diplomatic quotes, clickable archive viewer URLs, LLM attribution, `human_verified: false`, and (for `PDM 1.0`/`CC0` scans only!) cropped highlight images.
- **Standard Layer 2 Semi-Deterministic Post-OCR Overlay — Canonical `postcorr_l2_v1` Format & Hints-Augmented Mode (`layer2_postcorr/`, [`POST_OCR_CORRECTION_ROADMAP.md`](POST_OCR_CORRECTION_ROADMAP.md)):**
  - Before (or streaming ahead of) Pass A/B LLM translation, run `postcorr v1.0` via the single canonical exporter **`write_postcorr_bundle(..., public_safe=True)`** (`src/rediscover/ocr/postcorr_bridge.py` — wired into `scripts/run_postcorr_layer2.py --public-safe` and batch runners like `scripts/run_gwalther_postcorr_batch.py` / `scripts/run_kassel_postcorr_batch.py`) so every agent emits the **exact same 9-file `postcorr_l2_v1` bundle per volume** (`manifest.json` with `layer1_source_sha256`, `postcorr_spans.jsonl` with zero local paths, `layer2_reading.txt`, `layer2_pages_patched.jsonl`, TEI P5 `layer2_choice.tei.xml`, `translator_hints.txt`, `search_aliases.json`, `confusion_radar.json`, `POSTCORR_REPORT.md`). For multi-volume Zenodo `v2.0` + Hugging Face Layer 2 (`frohrweck/<slug>-enrichment`) releases, build the rollup strictly via **`write_corpus_postcorr_rollup(out_root, slug="<slug>", public_safe=True)`** and declare **two separate HF Dataset Viewer configs** (`layer2_postcorr_pages` → `layer2_postcorr/data/<slug>_pages_patched.parquet` and `layer2_postcorr_spans` → `layer2_postcorr/data/<slug>_postcorr_spans.parquet`) in `README.md` YAML frontmatter alongside `default`.
  - **Mandatory Hints-Mode Rule (Never Pre-Mutate Layer 1 Before the LLM):** Always pass **100% untouched raw Layer 1 diplomatic text** as the user prompt and inject `translator_hints.txt` into the `EN` & `DE` system prompts with an explicit **domain-vocabulary safeguard**. Empirically proven on Kassel *Alchemica*: `postcorr v1.0` surfaces high-value paleographic fixes & abbreviations (`oqua → aqua`, `olcum → oleum`, `igue → igne`, `auru → aurum`, `sliessen → fliessen`) while occasionally proposing splits on domain-specific verbs/archaisms (`sieden → sie den` *"boil"*, `annoch → an noch` *"still"*); giving `Gemma-4-31B` full paragraph context alongside hints gets 100% of the paleographic lift with zero domain corruption. Standoff `postcorr` outputs remain strictly separate from Layer 1 and are never fed back into HTR training without `human_verified: true`.
- Publish public Layer 2 as `v2.0` on Zenodo (same concept DOI) and a separate config (`enrichment`) in the same Hugging Face dataset repo.

### Phase 6: Courtesy Outreach to the Holding Institution
- Look up the holding library's official Digital Labs and Manuscript/Archive department contacts.
- Prepare a warm, concise bilingual email (local language + brief English summary) using [`templates/archival_project/courtesy_email_template.md`](../templates/archival_project/courtesy_email_template.md) thanking them for open digitization/IIIF access, sharing the live Zenodo DOI + Hugging Face URL, and explicitly confirming image-rights compliance and `human_verified: false` labeling.
- **Always save as a Gmail Draft first** for human review before sending.
