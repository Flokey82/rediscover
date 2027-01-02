# Landgrave Moritz of Hesse-Kassel's *Alchemica* (`2°/4°/8° Ms. chem. et alchem.`, UB Kassel / ORKA)

> **Research Path:** `medicine_alchemy_science` · **Status:** Phase 0 + Phase 1 CPU A/B Benchmark **DONE** · **Phase 1.5 Alchemical-Symbol Specialist Fine-Tune Triggered** (paused pending user review & completion of concurrent Gwalther/Zurich and Vatican L2 jobs).

## 1. Corpus Scope & Verified Rights Audit

- **Holding Institution:** Universitätsbibliothek Kassel (ORKA — Open Repository Kassel)
- **IIIF Collection API:** `https://orka.bibliothek.uni-kassel.de/viewer/api/v1/collections/DC/handschriften.mschem`
- **Exact Live Tally:** **`190` digitized codices · `52,540` exact canvases** (`min 3`, `median 234`, `mean 276.53`, `max 1,325` pp)
- **Multi-Script Codices Identified:**
  - **Greek Byzantine (`2` vols):** `1385651931289` (`191` pp), `1385652064444` (`201` pp) → route to `greek_byzantine_ppocrv6_ft_synth_v1`
  - **French / English (`4` vols):** `1529919581986`, `1580299282642`, `1533213940746`, `1546844082950` → route to `european_vernacular_em_ppocrv6_ft`
  - **Core 16c–18c German/Latin Alchemica (`184` vols):** bilingual lab diaries, *Chemische Korrespondenz*, spagyric recipes, *Splendor Solis*, *Probirbuch*, *Lustgarten der Philosophen*, contemporary *Chymisches Wörterverzeichnis*
- **Rights / METS Audit:**
  - ORKA IIIF API (`/viewer/api/v1/`) is completely open (`HTTP 200`), with `license`/`rights` fields blank (`None`) across all 190 manifests.
  - ORKA's METS/XML endpoint (`/viewer/metsresolver?id=...`) is gated by **Anubis v1.25.0** proof-of-work anti-bot protection. Per policy we do **not** bypass Anubis; `project.yaml` defaults safely to **`zero_image_release_enforced: true`** until per-volume PDM 1.0 status is confirmed directly via browser or UB Kassel (`sondersammlungen@bibliothek.uni-kassel.de`, `orka@bibliothek.uni-kassel.de`).
- **Phase 2 Sibling Collections (Logged, Not Mixed into Wave 1):** `handschriften.msmath` (`62`), `handschriften.msastron` (`40`), `handschriften.msmed` (`33`), `handschriften.msphysethistnat` (`9`).

## 2. Phase 0–1 Visual, Masker & CPU A/B HTR Benchmark Results

Benchmarked **5 commercial-safe `PP-OCRv6` specialists on CPU (`0%` GPU)** across `13` stratified pages (`5` strata) with `blla_wave10_commercial.mlmodel` + `archival_page_masker_v3.onnx`, and scored against **`32` manually read diplomatic GT lines (`43` real alchemical/apothecary symbol instances)**:

| Candidate Model | Full Diplomatic CER | Text-Only CER | Symbol Recall (`hits/43`) | Notes |
|---|---:|---:|---:|---|
| `kanzlei_synth_v1` (`CC-BY-4.0`) | **27.89%** | 27.89% | **9.3%** (`4/43`) | Recalled `℔` `3/3` & `℞` `1/5` zero-shot (proving procedural Synth Lab works!), **0/35** planetary/alchemical glyphs; hallucinated `℈` 21× & over-predicted German umlauts on Latin |
| `zurich_16c_synth` (`CC-BY-SA-4.0`) | **30.36%** | 30.98% | **0.0%** (`0/43`) | 0/16 planetary/alchemical glyphs in codec |
| `kurrent_comm` (`CC-BY-SA-4.0`) | **29.59%** | 29.39% | **2.3%** (`1/43`) | Only `℔` 1/3 |
| `humanist_16c` (`CC-BY-SA-4.0`) | **27.30%** | 27.71% | **0.0%** (`0/43`) | 0/16 planetary/alchemical glyphs in codec |
| `ppocrv6_medium` (`Apache-2.0`) | **23.55%** | 23.57% | **0.0%** (`0/43`) | **Key Discovery:** codec already retains warm pretrained rows for `☉ ☽ ☿ ♀ ♂ ♃ ♄ 🜍 ℞ ℥ ʒ ℔`! |

### Empirical Failure Diagnosis (Why Fine-Tuning Is Mandatory)
- Every existing fine-tuned German/Latin specialist pruned `☉ ☽ ☿ ♀ ♂ ♃ ♄ 🜁 🜂 🜃 🜄 🜍 🜔 🜕 🜖 🜗` out of its codec (guaranteed 0% recall).
- Real Kassel glyphs (`☉`, `☿`, `🜂`, `🜄`, `🜍`, `🜔`, `🜖`, `℥`) are systematically misread as `O`, `8`/`L`/`S`, `A`, `V`, `4`/`℈`, `O`/`E`/`Ø`, `♀`/`J`, and `Z`/`3`.
- **Page Masker v3 & BLLA QC:** Cleanly strips facing-page bleed (`D1` *Figulus*) and ignores painted brick furnaces (`E1` *Alchemistische Öfen*); requires grayscale contrast ghost filtering (`~38`) for faint verso show-through below apparatus drawings and optional gap-stitching for wide-spaced calligraphy (`E4` *Probirbuch*).

## 3. Phase 1.5 Commercial-Safe Alchemical-Symbol Specialist Plan (`kassel_alchemica_ppocrv6_ft_synth_v1`)

Following `docs/FINETUNING_RECIPE.md` (Invariants #1–#7, fresh from `pp-ocrv6-medium.safetensors`, zero proprietary VLM distillation, 100% `CC-BY-4.0` / `CC-BY-SA-4.0` / `OFL-1.1` / `Apache-2.0`):
1. **Clean Bilingual Human GT (~75% mix, balanced via `balance_training_lines()` on train split only):**
   - Commercial-safe diplomatic German Kanzlei (`BBAW` + `ICFHR2016` + `BBAW waterdamaged`, `CC-BY-4.0`, excluding NC `StABS` and modernized `Bullinger` per Lesson #22)
   - Commercial-safe 16c Humanist Latin (`em_gwalther_16c_humanist` + `latin_onb_3445_piccolomini_15c`)
   - Early 17c–18c German Kurrent (`dresden_kurrent`, `hofdiarium_1653/1665`, balanced sample)
2. **Synth Lab Alchemical & Apothecary Symbol Shard (~25% mix, ~3,500 lines):**
   - Extend `src/rediscover/ocr/synthetic/rubric_apothecary.py` with procedural quill-drawn **plus `Noto Sans Symbols 2` (`OFL-1.1`)** glyphs for all **25 target symbols**: `☉ ☽ ☾ ☿ ♀ ♂ ♃ ♄ 🜁 🜂 🜃 🜄 🜍 🜔 🜕 🜖 🜗 🜊 🝆 ✶ ♁ ♉ ℞ ℔ ℥ ʒ ℈`, rendered inline in authentic Latin & German alchemical formulas (including Latin case inflections `☿ij`, `☿us`, `☿m`, `🜔is`, `🜍is`, `🜖is`, fractions `¼ ½ ¾`, rubricated headings, sweeping Kadelle capitals, and `X/Ä/Ö/Ü/§/¶/†` gap-closers).
3. **Zero-Leakage A/B Promotion Gate:**
   - Evaluate candidate fresh-trained on RTX 5060 Ti (`B=24`, `bf16-mixed`, ~18 min once GPU clears) against frozen `Bozen`, `Ludwig V. OOD`, `Gwalther`, AND our held-out **Kassel Alchemica visual-GT benchmark** (expanding to ~60–80 lines across all 5 strata) — promoting ONLY if both General CER and Alchemical/Apothecary Symbol Recall jump sharply with `<= 0.5 pp` regression on frozen packs!

## 4. Pipeline Scripts Ready (Do Not Launch Until GPUs & Review Clear)

- **Phase 0 Catalog:** [fetch_kassel_alchemica_catalog.py](../../scripts/fetch_kassel_alchemica_catalog.py) *(DONE)*
- **Phase 0 Sample & Masker Audit:** [sample_kassel_alchemica_phase0.py](../../scripts/sample_kassel_alchemica_phase0.py) *(DONE)*
- **Phase 1 CPU A/B Benchmark:** [benchmark_kassel_alchemica_samples.py](../../scripts/benchmark_kassel_alchemica_samples.py) *(DONE)*
- **Phase 1 Exact CER & Symbol-Recall Scorer:** [eval_kassel_alchemica_gt.py](../../scripts/eval_kassel_alchemica_gt.py) *(DONE)*
- **Phase 2 Staged IIIF Downloader:** [fetch_kassel_alchemica_scans.py](../../scripts/fetch_kassel_alchemica_scans.py) *(`--wave1` 8 vols / `--all` 190 vols)*
- **Phase 2 Dual-GPU Layer 1 HTR Runner:** [run_kassel_alchemica_htr.py](../../scripts/run_kassel_alchemica_htr.py) *(`--wave1` / `--all-downloaded --gpu 0|1`)*
- **Phase 4 Layer 2 Bilingual (`EN`+`DE`) Enrichment:** [run_kassel_alchemica_enrichment.py](../../scripts/run_kassel_alchemica_enrichment.py) *(OpenRouter `google/gemma-4-31b-it` `sort=price`)*
- **Phase 6 Courtesy Outreach Draft:** [courtesy_email.md](courtesy_email.md) *(draft only — never send without approval)*
