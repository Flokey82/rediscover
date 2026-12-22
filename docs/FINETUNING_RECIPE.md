# Rediscover — Master HTR/OCR Fine-Tuning Recipe & Empirical Playbook

> **Canonical Reference:** This is Rediscover's single source of truth for fine-tuning historical HTR line recognizers (**Kraken 1D-BiLSTM `.mlmodel`** and **Kraken 7.3 `PP-OCRv6` 2D-Attention `.safetensors`**), layout/baseline segmenters (**BLLA**), separate synthetic-hardened curriculum variants, and lightweight ONNX auxiliary CNNs.  
> **Code License:** `Apache-2.0` ([LICENSE](../LICENSE)) · **Companion Docs:** [README.md](../README.md) · [OCR_ROADMAP.md](../OCR_ROADMAP.md) · [TRAINING_GUIDE.md](../src/rediscover/ocr/synthetic/TRAINING_GUIDE.md) · [`.agents/skills/rediscover-ocr-training/SKILL.md`](../.agents/skills/rediscover-ocr-training/SKILL.md)

---

## 0. Living-Document Rule (Keep This Recipe Up to Date!)

This document is **not** a one-off write-up — it must stay in sync with every empirically verified training discovery.

**Update this file (and mirror key guardrails in `SKILL.md` / `AGENTS.md` / `README.md` / `OCR_ROADMAP.md`) whenever:**
1. A new training run reveals a **hyperparameter, precision, codec, or architecture win or failure** (add to §4 or §6).
2. A new **data hygiene, quarantine, or pretraining-overlap guardrail** is introduced (§3).
3. Hardware/runtime settings change (e.g., new ROCm/PyTorch/Kraken release or GPU/CPU optimal flags).
4. A new **model family, synthetic stage, or decoding gate** is promoted to production (§4–§5).
5. Always update the **"Last Updated"** stamp and **Changelog** at the bottom when editing.

---

## 1. The 6 Non-Negotiable Training Invariants

1. **Fresh-From-Original-Base (Zero Chaining):** Always train clean specialist checkpoints **fresh from the original foundation base** (`BiblIA`, `Muharaf`, `Sophro Mhiro`, `CATMuS 1.6`, `McCATMuS V1`, PTA `greek_minuscule_s9-12_NFC`, `pp-ocrv6-medium.safetensors`, `pp-ocrv6-ethiopic.safetensors`) on the **full combined clean dataset (`existing_clean + new_clean`)** in a single run. Never chain `clean_v1 → clean_v2 → clean_v3` or `synth_v1 → synth_v2` (prevents catastrophic forgetting, old-data overweighting, and drift).
2. **Strict Clean vs. Synthetic Separation:** Keep pure human-GT models (`<domain>_ft`, `synthetic_augmented: False`) strictly separate from synthetic-hardened models (`<domain>_ft_synth_vN`, `synthetic_augmented: True`). Train promoted synthetic variants **fresh from the same original foundation base** on **`~75%` full clean GT + `~25%` curriculum synthetic** in one joint run so clean-vs-synth A/B comparisons remain controlled on identical epoch budgets.
3. **Split Conflicting Paleographic Styles Into Dedicated Experts:** Never dilute a strong specialist by mixing visually incompatible hands/centuries. Examples we learned empirically:
   - 16th-c. Humanist Latin (`western_early_modern_ft`) vs. 17th–18th c. French/Italian vernacular (`european_vernacular_em_ft`)
   - 15th–17th c. German *Kanzleischrift* (`german_kanzlei_ft`) vs. 17th–20th c. German *Kurrent* (`german_kurrent_ft`)
   - Cairo Genizah medieval cursive (`hebrew_genizah_ft`) vs. medieval square/semi-cursive codices (`hebrew_codex_biblia_ft`) vs. historical print/Rashi (`hebrew_print_apache_ppocrv6_ft`)
4. **Zero-Leakage Quarantine & Pretraining Overlap Audit:** Hold out **manuscript-/scribe-/volume-disjoint** eval packs *before* staging training data. Exclude all eval stems, normalized stems, image MD5s, and 4-gram text overlaps (`rediscover htr-preflight` + `scripts/section13_sort_and_quarantine.py`). When using multilingual foundation bases like `pp-ocrv6-medium.safetensors` (Zenodo `21788410`), audit upstream pretraining lists and evaluate on strictly **out-of-distribution (OOD)** blind packs alongside legacy packs.
5. **Zero OCR Feedback Loop & Clean Provenance:** Language models, `lex3` lexicons, CTC bigrams, Hangman lacuna models, and BLLA segmenters train **exclusively on human-annotated primary data** (never OCR outputs or Kraken-aligned ALTOs). Never distill proprietary cloud APIs (Gemini/OpenAI/Anthropic) into sharable model weights.
6. **Strict License Segregation:**
   - Commercial-safe bases + corpora (`CC0-1.0`, `Apache-2.0`, `MIT`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `CC-BY-2.0`) → **`frohrweck/rediscover-models`**.
   - Non-commercial bases or corpora (`CC-BY-NC-4.0`, `CC-BY-NC-SA-4.0`, or institutional state-library image restrictions) → **`frohrweck/rediscover-models-nc`** or **`frohrweck/rediscover-hebrew-genizah-nc`**.
   - Never bundle restricted library scans in Git or Hugging Face; publish weights, configs, scorecards, and reproducible fetch manifests only.

---

## 2. Script-Complexity Data Budgets (Minimum Clean Lines)

Empirical minimum **human-transcribed clean line counts** before expecting stable generalization across unseen scribes:

| Complexity Tier | Script / Hand Archetype | Target Clean Lines | Scribe / Codex Diversity | Examples |
|---|---|---:|---|---|
| **Tier A** | Regular bookhands & formal codices | **`4,000–8,000`** | `≥ 8–15` codices / centuries | Byzantine Greek, Classical Syriac, 16c Humanist Latin, Coptic, Armenian, Ethiopic |
| **Tier B** | Cursive, ligatured, or abbreviated archival scripts | **`8,000–12,000`** | `≥ 15–30+` scribes / archives | German *Kanzleischrift*, German *Kurrent*, 17c–18c European vernacular, Devanagari *pothī* |
| **Tier C** | Rapid documentary cursive, unpointed abjads & *scriptio continua* | **`15,000–25,000+`** | `≥ 50–100+` scribes / regions / centuries | Cairo Genizah Hebrew/JA, Documentary Arabic + papyri, Ancient Greek papyri |

> **Small-Dataset Rule (`< 2,500` lines):** Drop `--accumulate-grad-batches` to **`1–2`** (never `8`!). With `943` SCAM-A Coptic lines at `acc=8`, Kraken got only `~117` optimizer updates/epoch and severely underfit compared to `acc=1`. Also pin/hold a domain rather than forcing regressions until image-bearing GT reaches `3k–6k` lines.

---

## 3. Mandatory Pre-Training Data Hygiene & Preflight Pipeline

Run **every** new or combined corpus through these gates before launching `ketos`:

1. **Scrub Archive Junk Immediately:** Delete macOS resource forks (`._*`, `__MACOSX`) on extraction (`fetch_section13_corpora.py` / `rediscover htr-ingest`).
2. **Convert to Canonical PAGE-XML 2019 + Proportional Width Cap:**
   ```powershell
   .venv\Scripts\python.exe -m rediscover.cli htr-convert <fmt> <src_dir> <out_page_dir> --max-width 1600
   ```
   - **Hard width guard (`≤ 1600 px` for 1D-BiLSTM; `--max-width 1024–1280` for `PP-OCRv6`):** Oversized line crops (`>1600px`) stall Kraken epochs (`30+ min/epoch`) and explode 2D attention FLOPs.
   - For **Devanagari *pothī* / palm-leaf manuscripts**, use `_segment_devanagari_pothi` (horizontal-band projection slicer) rather than European `blla` (which shatters the top *śirorekhā* headline).
   - For **bootstrapped archival IIIF scans** (e.g., Cairo Genizah), run Stage-0 mat/border cleaning (`isolate_parchment_clean`, stripping CUDL blue mats & JTS graph-paper grids when `mat_frac >= 6%`) and blank-canvas-1 fallback *before* alignment.
3. **Run Unified Pre-Flight Audit (Must Pass Before Training!):**
   ```powershell
   .venv\Scripts\python.exe -m rediscover.cli htr-preflight <staged_pagexml_dir> --script <script>
   ```
   Checks:
   - Line width/height `p50/p90/p95/p99/max` & epoch-time estimate
   - Zero-leakage overlap against `data/eval/packs/*/manifest.json` (exact stem, normalized stem, image MD5)
   - Corrupt/blank/tiny images, missing baselines, duplicate MD5s
   - Script purity (e.g., rejecting Georgian lines in Armenian, German/Greek lines in Latin, neon scene-text crops in Devanagari datasets!)
   - Unicode normalization consistency (`NFC` for legacy `.mlmodel`, `NFD` for `PP-OCRv6`)
4. **Sort, Quarantine & Disjoint Split:** Run `scripts/section13_sort_and_quarantine.py` (Wave B ONNX visual router + Stage 2 `TextLanguageSorter` + global eval quarantine + `scribe_embed` hand-cluster disjoint splits so the same scribe/codex never lands in both train and val/test).
5. **Check Line-to-GT Alignment & Annotation Conventions:** Audit for split mismatches (e.g., editorial word-spacing mismatch between train vs. test in SCAM-A, or Recto+Verso GT matched to single-side scans).

---

## 4. Exact Architecture Recipes & Validated Hyperparameters

### Choosing the Right Architecture

| Workload / Script | Recommended Architecture | Why |
|---|---|---|
| **Clean medieval/early-modern bookhands** (`4–9%` CER already) | **Recipe A: 1D-BiLSTM `.mlmodel`** (CPU) | Ultra-fast (`58 lines/s` CPU, `~16 MB`), zero GPU needed, already Tier-1 (`4.4–9.4%` CER). |
| **Hard cursive, heavy ligatures, papyri, cross-script transfer, or commercial-safe rebuild** | **Recipe B: Kraken 7.3 `PP-OCRv6` `.safetensors`** (`HGNet + SVTR` 2D-attention) | Breaks 1D-BiLSTM capacity ceiling (`p2` Greek papyri `0.485 → 0.591`, Armenian `8.33% → 7.77%`), `Apache-2.0` base, `4.19s/p` ROCm GPU inference! |
| **Archival layout / baseline segmentation** (marginalia, mats, grids, water damage) | **Recipe C: 4-Channel BLLA `.mlmodel`** (`--resize fail`) | 2D-Conv backbone (`2.84×` faster on ROCm GPU); beats stock `blla.mlmodel` 3-for-3 when strictly 4-channel. |
| **Damaged / stained / torn / faded folios** | **Recipe D: Separate `*_synth_vN`** (`~75%` clean + `~25%` Phase 5.3e synth) | Improves real damaged & clean folios without contaminating pure human-GT models. |
| **Page routing & partial-glyph matching** | **Recipe E: Lightweight ONNX CNNs** | Fast native Windows `onnxruntime` CPU (`217 ms/p` router, `2.35 MB` Siamese glyph encoder). |

---

### Recipe A — Kraken 1D-BiLSTM Line HTR (`.mlmodel`, Zen 5 CPU `/dev/shm`)

**Compute rule:** On Ryzen AI 9 HX 370 + WSL2, Zen 5 AVX-512 CPU beats WSL2 `/dev/dxg` GPU on sequential 1D BiLSTMs (`58.5` vs `26.9–49.1 lines/s`). Run up to **2 independent jobs in parallel** (`shm_parallel2_t5_b1`: `1.79×` throughput, 10 total threads leaving 14 logical threads free for Chrome Remote Desktop).

1. **Compile `.arrow` shards:**
   ```bash
   ~/kraken-venv/bin/ketos -v --workers 4 compile -f page -o dataset.arrow -F train_xmls.txt
   ```
2. **Stage into `/dev/shm` with guaranteed cleanup (`trap 'rm -rf ...' EXIT`) and train:**
   ```bash
   OMP_PROC_BIND=close OMP_PLACES=cores OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 \
   ~/kraken-venv/bin/ketos -d cpu --precision bf16-mixed --threads 5 --workers 2 -s 42 \
     train -f binary \
     -i ~/kraken-models/<original_foundation_base>.mlmodel \
     --resize <union|new> \
     --base-dir <L|R> \
     -B 1 --accumulate-grad-batches <8_or_1-2_if_small> \
     -r <1.5e-4_same_script_or_2.5e-4_new_script> \
     --schedule cosine --cos-max <epochs> \
     -F 1.0 -q fixed -N <epochs> \
     -o <run_tag> /dev/shm/<run>/train.arrow
   ```
3. **Key parameter guide:**
   - `--resize union` for **same-script** adaptation (never legacy `--resize add` in Kraken 7!); `--resize new` when **replacing the alphabet** for a new script (e.g., `CATMuS 1.6 → Devanagari / Ethiopic / Armenian`).
   - `--accumulate-grad-batches 8` for `≥ 2,500` lines; **`1–2`** for `< 2,500` lines.
   - Epochs & LR: **`6–8` epochs @ `lr=1.5e-4`** for same-script fine-tuning; **`6–12` epochs @ `lr=2.0e-4–2.5e-4`** when training a fresh `--resize new` head.
   - Upsampling rare sub-corpora: pass balanced arrow repeats (e.g., `Zenon ×2`, `Alqosh East Syriac ×5`, `PGP ×2`) rather than dropping rare hands.
4. **Export best checkpoint to CoreML `.mlmodel`:**
   ```bash
   ~/kraken-venv/bin/ketos convert -o ~/kraken-models/<preset>_cand.mlmodel --weights-format coreml best_*.safetensors
   ```

---

### Recipe B — Kraken 7.3 `PP-OCRv6` 2D-Attention Line HTR (`.safetensors`, Wave 6)

**Canonical implementation:** [scripts/wave6_ppocrv6_engine.py](../scripts/wave6_ppocrv6_engine.py) & [scripts/run_wave6_master.py](../scripts/run_wave6_master.py).  
**Environment:** Isolated WSL2 ROCm venv `~/kraken-rocm-venv` (`librocdxg v1.2.2` + `rocm 7.13.0rc2` + `torch 2.9.1+rocm7.13.0rc2` + `kraken 7.3`; **avoid `7.14.0a` nightlies**, which segfault in `GpuAgent::InitDma()`).

1. **MANDATORY Step 1 — Single-Script Codec Pre-Pruning (`prune_ppocrv6_to_arrows`):**
   - `pp-ocrv6-medium.safetensors` ships with a `1,623`-class multilingual head. Before training, scan the target `.arrow` datasets in `NFD`, merge with the base codec, and slice `m.resize_output(merged_codec.max_label + 1, del_labels)` to save `base_pruned.safetensors` (~60–180 classes).
   - **Why this is huge:** Keeps **100%** of pretrained `HGNet + SVTR` backbone + target-script CTC projection weights, shrinks NRTR/CTC softmax by **`10–25×`**, and **eliminates cross-script hallucinations** (e.g., `1,298 → 0` Georgian leak characters in Armenian!).
2. **Step 2 — Train on Uncontested Radeon 890M ROCm GPU (`16-mixed` FP16 + AOTriton):**
   ```bash
   export HSA_ENABLE_DXG_DETECTION=1
   export HSA_TOOLS_DISABLE_REGISTER=1
   export MIOPEN_FIND_MODE=FAST
   export TORCH_COMPILE_DISABLE=1
   export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

   ~/kraken-rocm-venv/bin/ketos -d cuda:0 --precision 16-mixed --workers 2 --threads 4 \
     train --arch ppocrv6 \
     -i /dev/shm/<run>/base_pruned.safetensors --resize union \
     -u NFD -n --base-dir <L|R> --max-width <1024_or_1280> \
     -B 16 --accumulate-grad-batches <1_or_2> \
     -r <1.5e-4_to_3.0e-4> --schedule cosine --warmup <60_to_100> --cos-max <epochs> \
     --epochs <epochs> -q fixed -F 1.0 --no-augment \
     -f binary -t /dev/shm/<run>/train.txt -e /dev/shm/<run>/val.txt \
     -o /dev/shm/<run>/model
   ```
   - **Why `16-mixed` (not `bf16-mixed`) on GPU:** On Radeon 890M (`gfx1150`), ROCm `fp16` hits **`3.8 lines/s`** (`1.52×` faster than ROCm `bf16` and `4.2×` faster than CPU `fp32`, at ~0% CPU load!).
   - **Companion CPU slot (optional parallel job):** `-d cpu --precision bf16-mixed --workers 2 --threads 8` with `TORCH_COMPILE_DISABLE=1 OMP_PROC_BIND=close OMP_PLACES=cores` (`2.6 lines/s` on Zen 5 AVX-512 BF16).
   - **Hyperparameters by scenario:**
     - Same-script adaptation (`5k–20k` lines): `2–4` epochs, `lr=1.5e-4–2.0e-4`, `B=16`, `acc_grad=1–2`, `max_width=1024`.
     - Cross-script backbone transfer (0 pretrained glyphs, e.g., Devanagari): `3–5` epochs, `lr=3.0e-4`, `warmup=80`, `prune_codec=True`.
     - Small datasets (`< 2,500` lines, e.g., Armenian `1.7k`): `acc_grad=1`, `warmup=30–60`.
   - **Windows→WSL2 Pitfall:** Always write a pure LF-only `.sh` script and run `wsl -- bash /mnt/c/.../run.sh` instead of nesting `"$VAR"` quotes inside `wsl.exe -- bash -lc`.
3. **CRITICAL Inference Rule (OMIT AOTriton on Variable-Width Pages!):**
   - Training uses fixed padded `--max-width`, where AOTriton shines.
   - Real page inference has **variable line widths** — leaving `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` enabled triggers per-width kernel JIT (`60 s/page`!). **Unset AOTriton for inference** (keep `HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 MIOPEN_FIND_MODE=FAST TORCH_COMPILE_DISABLE=1`) and run ROCm `fp32` (`B=16`) → **`4.19 s/page`** (`2.73×` faster than CPU, faster than 1D-BiLSTM CPU, exact match!).
   - Use `RecognitionInferenceConfig(return_logits=True)` to feed raw `(C, T)` logits straight into Rediscover's CTC Prefix Beam + Shannon entropy coherence gate.

---

### Recipe C — Kraken BLLA 2D-Conv Layout & Baseline Segmenter (`blla_wave4_archival.mlmodel`)

**Canonical implementation:** [scripts/build_wave4_blla_dataset.py](../scripts/build_wave4_blla_dataset.py) & [scripts/eval_wave4_blla_ab.py](../scripts/eval_wave4_blla_ab.py).

1. **Exact 4-Channel Schema (NON-NEGOTIABLE):**
   - Stock `blla.mlmodel` has an exact 4-channel output head (`_start_separator`, `_end_separator`, `baselines: default`, `regions: text`).
   - Normalize **every** training PAGE-XML strictly to `TextRegion` → `structure {type:text;}` and `TextLine` → `structure {type:default;}`.
   - Pass **`--resize fail`** to `ketos segtrain` — **NEVER `--resize union`** (custom region/line tags dilute baseline recall and caused our Section 6.3d `1W/15L` regression!).
2. **Dataset Mix (Zero OCR Feedback Loop):**
   - **~70% complete, 100%-human-annotated multi-script PAGE-XML pages** (excluding any Kraken-aligned ALTOs!) + **~30% empirically weighted Synth Lab multi-zone pages** (`rediscover synth-weights` → `rediscover synth-layout`: `marginal_glosses`, `cudl_blue_mat_scrap`, `jts_graph_grid_card`, `interlinear_gloss`, `bilingual_two_column`, `ledger_table`).
   - Calibrate synthetic framing/tone/stains with `rediscover synth-calibrate` until **Realism Alignment Score ≥ 80/100** (Wave 4 achieved `82.7/100`).
3. **Train on Radeon 890M ROCm GPU (`2.84×` faster 2D-Conv backbone):**
   - Fresh from stock `blla.mlmodel`, `-d cuda:0 --precision bf16-mixed`, `--resize fail`, cosine schedule **`lr=5e-5 → 8e-6`**, `4` epochs (~24 min for 156 pages).
   - Keep `blla_wave4_archival.mlmodel` separate from stock `blla.mlmodel` (`synthetic_augmented: True`).

---

### Recipe D — Separate Synthetic-Hardened Curriculum Models (`*_synth_vN`)

**Canonical reference:** [src/rediscover/ocr/synthetic/TRAINING_GUIDE.md](../src/rediscover/ocr/synthetic/TRAINING_GUIDE.md) & [scripts/run_s13_phase2_and_wave3_synth.py](../scripts/run_s13_phase2_and_wave3_synth.py).

1. **Offline Deterministic Generation (Not Random Online Noise):**
   - For full-page PAGE-XML/ALTO corpora: `scripts/generate_synthetic_damage.py build-set`
   - For single-line exotic/correspondence corpora: `scripts/build_exotic_line_synth.py` (parallel Tier-1 `--no-mat`)
2. **Ratio & Curriculum Schedule:**
   - **Combined mix:** **`~75%` clean human GT + `~25%` synthetic** (`--synthetic-ratio 0.30–0.33`). Going above `~40%` degrades clean-page CER.
   - **Defect complexity mix:** **`70%` 1–2 defects** (`38%` 1 defect, `32%` 2 defects) + **`30%` thinning tail** (`14%` 3, `9%` 4, `5%` 5, `2%` 6 defects). Avoid training mostly on 5–6-defect "damage soup."
   - **Tier-1 vs. Tier-2 split:** `--tier2-frac 0.50–0.55` for heavily torn documentary/Genizah corpora; `0.35–0.40` for cleaner codices.
3. **Zero-Hallucination Tier-2 Label Trimming (`htr_trim`):**
   - Always pass `--tier2-mode htr_trim --zone-policy core --core-keep-threshold 0.60 --keep-partial-threshold 0.45`.
   - Ascender/descender-only clipping keeps the character; losing `>40%` of the **x-height core** (or occlusion by ply peel/charring/dense scribble) **drops the character and clips/splits the line polygon** so CTC never learns to hallucinate invisible text.
4. **Mandatory Visual QC Gate:** Inspect `training_mix_summary.json` and `qc_sheet_curriculum_<preset>.jpg` *before* launching training.
5. **Clean-Room Licensing for Synthetic Shards:** Synthetic images inherit the most restrictive license of their source scans AND any real tiles in `AssetBank` / bleed-through donors. For strictly `CC0` / commercial-safe synthetic shards, pass `asset_bank=None` (100% procedural mode) or restrict `AssetBank` and donors to `CC0`/`CC-BY`/`Apache-2.0` scans only.

---

### Recipe E — Lightweight PyTorch → ONNX Auxiliary CNNs (True On-the-Fly Augmentation)

- **Multi-Script Visual Router (`script_router_cnn_v1.onnx`, `4.04 MB`, `scripts/wsl_train_cnn_router.py`):** Pretrained `MobileNetV3-Small` over `3×64×256` `[soft_ink, |Sobel_x|, |Sobel_y|]` line strips (`6,147` strips across 18 routes / 10 scripts), with **22% on-the-fly stitched mixed-script strips** (left 128px Script A + right 128px Script B), vertical shift `±4px`, gamma/scale jitter, random hole cutouts, and **NO horizontal flip** (preserves RTL/LTR chirality!). Trains in ~4 min on CPU.
- **Masked-Glyph Siamese Encoder (`masked_glyph_cnn_v1.onnx`, `2.35 MB`, `scripts/wsl_train_partial_glyph_cnn.py`):** 4-stage residual CNN (`3×32×32` `[masked_ink, mask, y_coord*mask]` → `64-D` L2 embedding) using **on-the-fly** 8-family tear masks + 1–2 px edge ink attenuation from `src/rediscover/ocr/synthetic/glyph_masks.py`.

---

## 5. Inference Calibration, Decoding & Zero-Leakage Promotion Gate

1. **Stage-0 Sheet Flattening (`UVDoc`, MIT):** Always run `flatten_sheet_uvdoc()` **pre-crop** (before `isolate_parchment_clean()`). Running UVDoc post-crop regressed both Hebrew and Arabic Gold-20 packs because its 2D grid needs full sheet borders.
2. **CTC Prefix Beam + Historical LM + Coherence Gate:** Decode raw CTC logits with strictly zero-leakage historical unigrams/bigrams, guarded by `evaluate_ctc_coherence_gate()` (active-frame Shannon entropy + mean token length + short-token ratio + non-stopword content ratio) to auto-reject function-word hallucinations (`ENA 3956.4` failure mode).
3. **Zero-Leakage A/B Promotion Gate:**
   - Export candidate as `*_cand.mlmodel` / `*_cand.safetensors` — **never overwrite production weights directly**.
   - Evaluate apples-to-apples against the current production model on **all frozen held-out `gold*` packs + expansion/OOD packs + Tricky Gauntlet** (`tri_f1`, `skel_CER`, `CER`, Word Prec/Rec, exact GT hits, low-cert count, `lex3` Spearman $\rho$).
   - **Promote only if** there is a verified net gain AND zero material regression on frozen packs (for synthetic variants, verify real-damage gain with `≤ 0.3–0.5 pp` clean CER delta).
4. **Release & Sync Checklist (After Every Promotion):**
   - Register in `KRAKEN_MODELS` + `KRAKEN_MODEL_VERSIONS` (`src/rediscover/ocr/adapters/kraken_wsl.py`) and refresh `scripts/build_ocr_provenance_registry.py`.
   - Upload to the license-matched Hugging Face repo (`frohrweck/rediscover-models`, `frohrweck/rediscover-models-nc`, or `frohrweck/rediscover-hebrew-genizah-nc`) and update its Model Card scorecard.
   - Register in `scripts/setup_reproduce.py`, log results in `OCR_ROADMAP.md`, and update this recipe if any technique evolved.

---

## 6. Hard-Won Empirical Lessons Log (What Broke & How We Fixed It)

| # | What Happened | Root Cause | Permanent Fix / Rule |
|---|---|---|---|
| **1** | `blla_archival_ft` lost `1W / 15L / 4T` to stock `blla.mlmodel` despite `0.939` val F1 | `--resize union` added custom Muharaf XML region/line classes, diluting stock `blla`'s exact 4-channel head | Normalize all PAGE-XMLs to `text`/`default` and pass **`--resize fail`** → `blla_wave4_archival` swept **3/3** A/B packs! |
| **2** | `coptic_codex_ft v2` regressed `14.33% → 18.02%` CER | `943` train lines × `--accumulate-grad-batches 8` yielded only `~117` optimizer steps/epoch (underfit) + SCAM-A train/test editorial spacing mismatch | Small-dataset rule: **`<2,500` lines → `acc_grad = 1–2`**; pin Coptic until corpus reaches `3k–6k` image-bearing lines. |
| **3** | Stock `pp-ocrv6-medium` emitted `1,298` Georgian characters on Armenian MSS | Shared `1,623`-class multilingual CTC head confuses visually similar Caucasian scripts | **Pre-prune codec** to target script (`prune_ppocrv6_to_arrows`) → **`0` Georgian leaks** & **`7.77%` CER**! |
| **4** | Kraken 7.3 `PP-OCRv6` hung & lagged CRD on WSL2 ROCm startup | `PPOCRv6RecognitionModel.on_fit_start()` calls `torch.compile()`, spawning 24 inductor workers | Always export **`TORCH_COMPILE_DISABLE=1`**. |
| **5** | `PP-OCRv6` ROCm GPU inference crawled at `60 s/page` | `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` triggered per-width kernel JIT on variable line widths | Use AOTriton **only for fixed-`max-width` training**; **omit AOTriton for inference** → **`4.19 s/page`** (`14×` faster!). |
| **6** | Adding 17c French/Italian degraded 16c Humanist `gold12_western_em_gwalther` | Visually distinct epochs/hands diluted a high-accuracy specialist | **Split experts** (`western_early_modern_ft` vs. `european_vernacular_em_ft`) routed by `script_router_cnn_v1.onnx`. |
| **7** | Kraken epochs took `30+ min/epoch` on high-res scans | Uncapped line crops (`>1600px` wide) bottlenecked 1D BiLSTM unrolling | Enforce `≤ 1600 px` width cap in `htr-convert` + `htr-preflight` (and `--max-width 1024/1280` for `PP-OCRv6`). |
| **8** | Post-crop `UVDoc` flattening regressed Gold-20 Hebrew & Arabic | UVDoc's 2D dewarp grid relies on full page borders | Always run `flatten_sheet_uvdoc()` **pre-crop** → **2/2** Gold-20 win (`-0.92pp` / `-1.68pp` skel CER). |
| **9** | Devanagari `himalaya-ai` initial raw slice had noisy scene-text labels | `34,466` neon/inverted street-sign crops mixed with document lines | Visual/luminance QC filter (`prepare_wave5_sanskrit_apache.py`) → `4,437` clean document lines (`4.77%` CER). |
| **10** | ROCm `7.14.0a` nightlies segfaulted inside WSL2 `/dev/dxg` | `rocr::AMD::GpuAgent::InitDma()` incompatibility with `librocdxg v1.2.2` | Pin **`rocm 7.13.0rc2`** + `torch 2.9.1+rocm7.13.0rc2` in `~/kraken-rocm-venv`. |
| **11** | `blla_wave5_commercial` Cand 1 lost 3/3 packs (`-1.8` to `-6.2` pp vs stock `blla`) | Replacing Wave 4's dense straight archival templates (`baseline_y_frac = 0.792`) with 66% extreme-geometry `multi_orient_composer` arcs/waves/flips (`baseline_y_frac = 0.563`) pulled BLLA's baselines up into mid-line (`val_bl_f1 0.610 → 0.559`) | Keeping Wave 4's dense straight archival templates (`0.78` bottom baselines) upgraded with crisp real `CC-BY-4.0` Hann-quilted swatches + seamless ink-only extraction + ascender headroom (`blla_wave5_commercial` v2) jumped `val_bl_f1` to **`0.969`** and **swept 3/3 packs** (`0.4883` Arabic `+27` hits, `0.4293` zero-shot Hebrew `+34` hits, `0.9078` German `6W/0L/0T` `+38` hits — beating Wave 4 NC in GT hits on all 3 packs with 100% `CC-BY-4.0` data!). |

---

## Changelog

- **`2026-12-22` (v1.1):** Added Empirical Lesson #11 from Wave 5 Commercial BLLA Candidate 1 zero-leakage A/B hold (`baseline_y_frac` shift + extreme-curve dilution diagnosis).
- **`2026-12-21` (v1.0):** Initial unified Master Fine-Tuning Recipe consolidating Sections 5–14 of `OCR_ROADMAP.md`, `.agents/skills/rediscover-ocr-training/SKILL.md`, `src/rediscover/ocr/synthetic/TRAINING_GUIDE.md`, Wave 4 BLLA (`--resize fail`), Wave 5 UVDoc/coherence/Coptic lessons, and Wave 6 `PP-OCRv6` ROCm FP16 + single-script codec pre-pruning.
