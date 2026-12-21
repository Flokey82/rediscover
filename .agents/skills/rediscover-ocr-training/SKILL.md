---
name: rediscover-ocr-training
description: End-to-end runbook for Rediscover Kraken HTR fine-tuning, corpus expansion, synthetic damage generation, zero-leakage A/B evaluation, and Hugging Face model releases. Activate when pulling HTR training corpora, running preflight/quarantine, generating synthetic damage datasets, training or debugging Kraken .mlmodel checkpoints, calibrating Synth Lab, or publishing models to Hugging Face.
---

# Rediscover OCR & HTR Training Runbook

Follow this runbook for all Kraken HTR corpus expansion, synthetic augmentation, training, evaluation, and Hugging Face release workflows.

## 1. Check Concurrency First
Before launching any WSL2 job or editing `OCR_ROADMAP.md` / `data/ft_*` / `scripts/run_s13_*`:
- Confirm no other conversation is running WSL2 Kraken training or writing to the same model directory.
- Do not disturb `:8088`, `:8089`, or `:8090` servers unless explicitly asked.

## 2. Training Lineage Policy (Strict — Never Violate)
1. **Fresh-from-Original-Base (NO Chaining):** Always train clean specialist models **fresh from the original foundation base** (e.g., `BiblIA`, `Muharaf`, `Sophro Mhiro`, `CATMuS 1.6`, `McCATMuS V1`, `greek_minuscule_s9-12_NFC`) on the full combined clean dataset (`existing_clean + new_clean`) in a single run. Never chain `clean_v1 -> clean_v2` or `synth_v1 -> synth_v2` (prevents catastrophic forgetting and drift).
2. **Keep Synthetic Models Strictly Separate:**
   - Save synthetic-augmented models under separate filenames (`<domain>_ft_synth_vN.mlmodel`) and flag `synthetic_augmented: True` in metadata/scorecards so potential hallucination risk is always explicit.
   - Train synthetic variants fresh from the **original foundation base** on **~75% clean + ~25% curriculum-synthetic** lines.
3. **Split Mismatched Styles Into Dedicated Experts:** If adding a distinct script/epoch/hand style degrades an existing frozen benchmark (e.g., the `gold12_western_em_gwalther` regression lesson), do **not** dilute the strong specialist — filter or split the conflicting style into its own expert routed by the visual/script router.

## 3. Mandatory Corpus Expansion & Preflight Pipeline
1. **Prefer Dual-Use Transcribed Corpora:** Prioritize sources that include human ground-truth transcriptions alongside images. Explicitly label any untranscribed pulls as eval/discovery-only.
2. **Scrub Archive Junk:** Remove macOS resource forks (`._*`, `__MACOSX`) before indexing or arrow compilation.
3. **Run Unified Preflight & Hygiene:**
   ```powershell
   .venv\Scripts\python.exe -m rediscover.cli htr-preflight <dataset_dir_or_manifest>
   ```
   Verify and fix:
   - Oversized line crops (`>1600px` wide) that stall Kraken epochs (30+ min/epoch).
   - Wrong-script contamination (e.g., Georgian lines in Armenian sets, Arabic/Hebrew swaps, modern margin annotations).
   - Exact image/stem/hand-cluster leakage against frozen `data/eval/` packs.
4. **Sort, Quarantine & Split:** Run `scripts/section13_sort_and_quarantine.py` (ONNX visual router + `TextLanguageSorter` + global MD5/stem quarantine + hand-cluster disjoint train/val splits).
5. **Check Line-to-GT Alignment:** Flag multi-fragment joins, two-page spreads treated as one block, or large word-count gaps between GT and detected lines before training.

## 4. Synthetic Damage Curriculum & Wave 4 Calibration
1. **Failure-Driven Calibration (Synth Lab):** Calibrate synthetic damage parameters against real low-confidence failures (`ocr_needs_investigation.jsonl`, `chaos_and_missed_ink_audit.json`):
   ```powershell
   .venv\Scripts\python.exe -m rediscover.cli synth-calibrate ...
   .venv\Scripts\python.exe -m rediscover.cli synth-weights ...
   .venv\Scripts\python.exe -m rediscover.cli synth-layout ...
   ```
2. **Curriculum Composition:** Keep **~70%** of synthetic lines at **1–2 damage types** (partial ink fading, bleed-through, stains, strikethroughs, layered paper tears with exposed thinned margin) with a **thinning tail of 3–6 combined defects** so models do not overfit to extreme destruction.
3. **Tier-2 Zone-Aware Label Trimming (`htr_trim`):** Whenever structural damage (vertical/horizontal/diagonal tears, holes, edge loss) destroys characters, trim erased glyphs from the ground-truth transcription while keeping legible partial strokes — never train Kraken to hallucinate missing text.
4. **Mandatory Visual QC:** Generate and visually inspect synthetic QC contact sheets **before** kicking off multi-hour training runs. For pre-quarantined single-line exotic/correspondence corpora (e.g., Sanskrit, Ethiopic, Bullinger), use `scripts/build_exotic_line_synth.py` (parallel Tier-1 `--no-mat` curriculum synthesis + contact sheet).

## 4.5 Kraken 7, Radeon 890M ROCm GPU & HX 370 Speed Best Practices
- **Kraken 7 `--resize` flag:** Use `--resize union` (NOT `--resize add`) when adding characters to a same-script HTR recognition checkpoint, and `--resize new` when replacing the alphabet for a new script (e.g., Devanagari, Ethiopic, Armenian).
- **BLLA Segmenter Fine-Tuning (`--resize fail` MANDATORY):** Stock `blla.mlmodel` uses an exact 4-channel output head (`_start_separator`, `_end_separator`, `baselines: default`, `regions: text`). Always normalize training PAGE-XMLs to `default` baselines + `text` regions and pass `--resize fail` (NEVER `--resize union`, which adds extra channels and dilutes baseline recall). Exclude Kraken-aligned ALTOs to maintain the Zero OCR Feedback Loop invariant.
- **Hybrid HX 370 Compute Rule (CPU for 1D HTR, Radeon 890M ROCm GPU for 2D BLLA):**
  - **1D BiLSTM Line HTR (`ketos train`):** Use **CPU `/dev/shm` + 2-way parallel (`shm_parallel2_t5_b1`: `192.7s/model`, `1.79×`)** — stage `.arrow` shards into `/dev/shm/<run_dir>` with a literal-path `trap 'rm -rf ...' EXIT` cleanup, copy `best_*.safetensors` back to Windows immediately on finish, and run up to **2 independent jobs in parallel** at `--threads 5 --workers 2 -B 1 --accumulate-grad-batches 8 -F 1.0` with `OMP_PROC_BIND=close OMP_PLACES=cores` (keeps 14 logical threads free for Chrome Remote Desktop). Zen 5 AVX-512 outperforms WSL2 `/dev/dxg` on 200-step sequential 1D BiLSTMs (`58.5` vs `26.9–49.1 lines/s`). **Small-dataset rule (`<2,500` lines):** drop `--accumulate-grad-batches` to `1–2` (or scale epochs/LR) so optimizer step counts are not starved (e.g. `943` SCAM-A Coptic lines at `acc=8` yields only `~117` updates/epoch and underfits compared to `acc=1`).
  - **2D-Conv BLLA Segmentation (`ketos segtrain` / `blla.segment`):** Use the isolated WSL2 ROCm venv (`~/kraken-rocm-venv`: `librocdxg v1.2.2` + `rocm 7.13.0rc2` + `torch 2.9.1+rocm7.13.0rc2` + `torchvision 0.24.0+rocm7.13.0rc2` + `kraken 7.3`) with `-d cuda:0 --precision bf16-mixed` and **`HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 MIOPEN_FIND_MODE=FAST`** (`1.34×` faster full `blla.mlmodel` training, `1.62×` faster forward inference, `2.84×` faster 2D-Conv backbone, zero CRD lag; avoid `7.14.0a` nightlies which segfault in `GpuAgent::InitDma()`).
  - **Live Warm Kraken Daemon Opt-In & Provenance:** `WarmKrakenDaemonClient` / `transcribe_page_kraken_warm` default strictly to `seg_device="cpu"` (`~/kraken-venv`, 0% GPU) so busy GPU workloads stay untouched. Set `REDISCOVER_KRAKEN_BLLA_DEVICE=cuda:0` (or pass `seg_device="cuda:0"`) to opt in to `~/kraken-rocm-venv` for 2D-Conv BLLA while keeping 1D BiLSTM recognition on CPU. Every OCR page records `model_provenance` (`preset_id`, `model_version`, `model_sha256_12`, `seg_model_id`, `seg_model_version`, `seg_device_used`, `ocr_timestamp_utc`); refresh the global upgrade index anytime with `.venv\Scripts\python.exe scripts/build_ocr_provenance_registry.py`.
- **Avoid bash variables in `wsl.exe -- bash -lc`:** Interpolate literal Linux paths instead of `"$VAR"` inside `wsl.exe` arguments from Windows Python (or execute scratch `.sh` scripts with `tr -d '\r'`) to avoid quote-stripping and CRLF bugs.

## 5. Zero-Leakage A/B Promotion Gate
- Evaluate every candidate checkpoint against frozen held-out `gold*` packs and the Tricky Gauntlet using zero-leakage metrics (`tri_f1`, `skel_CER`, `CER`, Word Prec/Rec, GT hits, low-cert count).
- **Never overwrite a promoted `.mlmodel`** if the candidate regresses on any frozen pack. Keep candidates suffixed (`*_cand.mlmodel`) until A/B win is verified and reported.
- Record all runs, promotions, holds, and regressions in `OCR_ROADMAP.md`.

## 6. Hugging Face Release, Licensing & Doc Sync Checklist
Whenever promoting a winning `.mlmodel` or changing training policy:
1. **Enforce License Segregation:**
   - Commercial-safe bases/corpora (`Apache-2.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`, Public Domain / `CC0`) -> **`frohrweck/rediscover-models`**.
   - Non-commercial bases/corpora (`CC-BY-NC-SA`, e.g., BiblIA / Genizah, eGangotri, ICDAR 2023 Homer Papyri, or institutional state-library image restrictions such as Biblioteca Nazionale di Napoli `SCAM-B` / *Codice dei beni culturali* & DigiVatLib `SCAM-A` unless commercial rights are explicitly cleared) -> **`frohrweck/rediscover-hebrew-genizah-nc`** / **`frohrweck/rediscover-models-nc`**.
2. **Never Bundle Restricted Media:** Upload model weights, configs, and evaluation scorecards only — never raw library scans (especially access-restricted sources like vHMML).
3. **Keep Docs & Rules in Sync:** Update the Hugging Face Model Card scorecards, `scripts/setup_reproduce.py`, `OCR_ROADMAP.md`, `README.md`, `PROJECT.md`, and this skill (`SKILL.md`) / `AGENTS.md` whenever training best practices or model lineage rules evolve.
