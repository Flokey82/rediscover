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

## 1. The 7 Non-Negotiable Training Invariants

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
7. **Full-Alphabet, Case/Digit/Symbol, Language-Distribution, Illuminated-Initial & Sub-Style Coverage:** Before training any specialist, audit the training split against the **entire known canonical alphabet** of the script (`scripts/audit_corpus_char_coverage.py` + `src/rediscover/ocr/datasets/char_balancer.py`):
   - **Count lowercase and uppercase strictly separately** (never fold `Ä/ä`, `Ö/ö`, `Ü/ü`, `Q/q`, `Ω/ω`, `Ա/ա`), alongside positional finals (`ך ם ן ף ץ`), script-specific letters/diacritics (`ß ſ ϧ گ ڭ`), **numbers/digits** (`0–9`, `٠–٩`, `۰–۹`, `፩–፲`, `०–९`, `༠–༩`), and **archival symbols/punctuation** (`§ ¶ † ⁊ ꝑ ꝓ ꝵ ½ …`).
   - **Match natural-language letter distributions (`1 - JSD`):** Flag letters `< 0.35×` expected prose frequency so narrow ledger/formulaic corpora do not starve rare letters.
   - **Cover within-script sub-styles evenly:** Balance slanted vs. straight/upright, formal charter vs. flowing cursive, and regional variants (e.g., Sahidic vs. Bohairic, Caroline vs. Gothic vs. Cursiva) via train-split-only capped sampling (`balance_training_lines(..., max_repeat=4)`) plus extensive multi-archive data so natural variation emerges organically.
   - **Include illuminated / decorated / sweeping calligraphic initials** (`has_illuminated_initial`, e.g. *Kadelle* loops, zoomorphic/rubricated display caps) in both BLLA layout and HTR recognition training, and explicitly fill any `0×` missing-character gaps via targeted corpus pulls or Synth Lab rather than silently pruning them away.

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
6. **Full-Alphabet, Case/Digit/Symbol, Distribution & Sub-Style Coverage Gate (Invariant #7):**
   ```powershell
   .venv\Scripts\python.exe scripts/audit_corpus_char_coverage.py
   ```
   - Inspect missing (`0×`), critically rare (`< 20×`), and narrow-variety characters across **lowercase and uppercase separately**, positional finals, diacritics, **digits**, **archival symbols**, and **illuminated/decorated initials**.
   - Check **Language Distribution Fit (`1 - JSD`)** and **within-script sub-style balance entropy** (slanted vs. straight/upright, formal charter vs. cursive, regional variants).
   - Apply train-split-only capped balancing (`balance_training_lines()` in `src/rediscover/ocr/datasets/char_balancer.py`, `max_repeat=4`) and feed the emitted `gap_manifest` directly into corpus pulls or Synth Lab (`0×` gaps and illuminated initials).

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
   - **~70% complete, 100%-human-annotated multi-script PAGE-XML/ALTO pages** (excluding any Kraken-aligned ALTOs!) — including real commercial-safe `CC-BY-4.0` multi-column / miniature-wrap codices (`latin_paris_bible_gothic`, `latin_onb_2160_9c_carol`, `latin_onb_3891_13c`, `italian_htromance_med`, all verified `0.627–0.699` bottom baselines) — + **~30% empirically weighted Synth Lab multi-zone pages** (`rediscover synth-weights` → `rediscover synth-layout`: `marginal_glosses`, `frame_catena_inset`, `three_column_codex_and_list`, `synoptic_mixed_orient_table`, `tapered_colophon_and_goblet`, `diagram_and_cartouche_wrap`, `asymmetric_bifolium_and_strip_ruler`, `diagonal_hashiya_margins`, `cudl_blue_mat_scrap`, `jts_graph_grid_card`, `interlinear_gloss`, `bilingual_two_column`, `ledger_table`).
   - **Tight Non-Convex Region Polygons:** Always wrap synthetic & loose-bbox real PAGE-XML `TextRegion` masks via `compute_tight_region_polygon(...)` (with mutual exclusion moats) rather than coarse full-page rectangles, so the `regions: text` channel preserves non-convex C/L/Π-wrap moats around inset lemmas instead of flooding the whole page into 1 blob.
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

- **Multi-Script Visual Router v5 (`script_router_cnn_v5.onnx`, `4.04 MB`, `scripts/train_script_router_cnn_v5b.py` / `scripts/wsl_train_cnn_router.py`):** Pretrained `MobileNetV3-Small` over `3×64×256` `[soft_ink, |Sobel_x|, |Sobel_y|]` line strips (**`9,949` strips across `26` routes / `12` scripts / `940` manuscript prototypes** — adding `german_fraktur_print` [route #25] and `modern_typewriter_print` [route #26] via full-page-parity rendering + Stage-0-isolated papyri!), with **22% on-the-fly stitched mixed-script strips**, vertical shift `±4px`, gamma/scale jitter, random hole cutouts, and **NO horizontal flip** (preserves RTL/LTR chirality!). Trains in ~12 min on Zen 5 CPU (`4` threads, zero GPU contention); hits **all-time record `17/20 (85.0%)` Wild W1+W2+AU**, **`87.4%` Top-1 / `93.2%` Top-2** on v2 6-route, **`6/6 (100%)`** Fraktur, and **`3/8` Top-1 / `4/8` Top-2** on the real ÖNB/WBR Round 1–8 stress suite (pulling `onb_1321BF2E` all-caps purple typewriter below `0.50` into Top-2 so Stage-2 rescues it 100%). `load_best_router()` automatically prefers `v5` over `v4`/`v3`/`v2`/`v1`.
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
| **12** | `blla_wave4_archival` & `blla_wave5_commercial` collapsed 5/5 Basel `AN III 11` frame-catena pages into `1` merged `text` region (vs. `stock_blla` cleanly splitting `3/5` into C-frame + Inset) & clipped hanging red initials; all 3 models hoisted detached left-margin numerals (`ξϛ`–`ξθ`) to top of page splitting words mid-sentence | Training PAGE-XMLs used loose 4-corner rectangular `TextRegion` bboxes covering empty margins & overlapping `interlinear_gloss` rectangles, with zero C/L/Π-wrap frame-catena templates; Kraken's default LTR sorter treats outer-margin numerals as a leftmost column and `kraken_daemon_worker.py` discarded `seg.regions` | Added `frame_catena_inset` (C/L/Π-wrap LTR & RTL + hanging vermilion *ekthetic* initials + non-baseline supralinear marks) and `compute_tight_region_polygon(...)` with mutual exclusion moats across `layout_synth.py` & BLLA builders; wired `src/rediscover/ocr/reading_order.py` + `OcrLine.region_id`/`zone_role` into `kraken_daemon_worker.py` & `kraken_daemon.py` to preserve separate `catena_frame` vs. `inset_lemma` streams and re-anchor marginal numerals. |
| **13** | Wave 6 Commercial BLLA Cand 2 (cutting `cBAD 2017 Complex` `27 → 13` pp with a `0.16*W` line-length filter + boosting `german_kanzlei` `14 → 25` pp) posted higher val metrics (`val_bl_f1 0.965`, `mean_iu 0.533`) yet **regressed on ALL 3 held-out packs** vs. Cand 1 (`0.4832` vs `0.4928` Arabic, `0.4279` vs `0.4309` Hebrew, `0.8724` vs `0.8866` German) | Removing 9-archive `cBAD 2017 Complex` layout diversity (`CC-BY-4.0`, Zenodo `257972`, automatically split from single dummy boxes into tight non-convex polygons via `_split_lines_by_contours`) hurt out-of-domain generalization across scripts, even on water-damaged German! Also verified via e-codices IIIF manifests that `DIVA-HisDB` (`csg-0018/0863`, `fmb-cb-0055`) is `CC-BY-NC-4.0` despite Zenodo metadata | Promoted **Cand 1** as **`blla_wave6_commercial.mlmodel`** (`CC-BY-4.0`, `220` pp = `70%` real across `11` `CC-BY-4.0` corpora incl. `27` diverse `cBAD` train pp + `30%` 13-template tight-polygon synth): all-time records on `gold20_arabic_regional` (**`0.4928`**, `+0.0256` vs stock / `+0.0044` vs W5) & zero-shot `gold20_genizah_hebrew` (**`0.4309` / `1,054` hits**), `3/3` sweep over stock `blla`, and restores 2-region C-frame + Inset separation + hanging red initials on `AN_III_11_p280`/`p440`. Keep `blla_wave5_commercial` alongside for peak water-damaged German Kanzlei (`0.9078`). Never trust Zenodo license badges without checking underlying IIIF image manifests! |
| **14** | Closing Wave 6's `-0.0213` water-damaged German gap (`0.8866` vs. Wave 5 `0.9078`): (a) pre-recognition collinear baseline stitching slashed `skel_cer` `-4.03 pp` (`18.55% → 14.52%`) but coarsened polygons and dropped `tri_f1` (`0.8787`, `-22` hits); (b) training Wave 7 (`300` pp: `24` stratified real `german_waterdam` + `35` `water_stain_bridge` damp-wash pages) smashed German to **`0.9228` (`880` hits, `9.49%` CER!)** yet over-bridged Catena (`1r/1r`) & Semitic (`0.4795` Arabic, `0.4261` Hebrew) | 1.3M-param 4-channel BLLA faces a sharp Pareto frontier between breaking narrow whitespace moats (Catena/multi-col) vs. bridging washed-out mid-line water stains. Crucially, BLLA uses **100% GroupNorm (`bn_running = 0`)**, making linear **Model Soup** parameter interpolation mathematically drift-free! *(Also caught Kraken 7 `TorchVGSLModel.save_model()` bug: string `model_type='segmentation'` serializes as `'s'` unless wrapped as `['segmentation']`!)* | **GroupNorm Model Soup (`0.55 × Wave 6 + 0.45 × Wave 7 water_bridge`, both fresh from stock `blla.mlmodel`, `seed=42`, `CC-BY-4.0`)** promoted as **`blla_wave7_commercial.mlmodel`** — shatters the Pareto frontier in 0 training minutes: **NEW ALL-TIME RECORDS** on Arabic (**`0.4929`**) & zero-shot Hebrew (**`0.4311` / `1,057` hits**), jumps German **`+0.0203`** to **`0.9069` (`857` hits, tying Wave 5 exact hits!)**, and preserves **`2r/2r` Catena** (`p280`/`p440`), `2r` Syriac 3-col & `3r` *Sphere of Apuleius* (`csg_752`)! (Avoid mixing Wave 5's loose-bbox weights into the soup, which re-collapses Catena to `1r/1r`.) |
| **15** | `prune_ppocrv6_to_arrows()` silently scanned `0` rows on Kraken 7 binary `.arrow` files (`old_classes=1622 → new_classes=1`), cold-starting classifier heads; meanwhile extended 10-ep cold-head `PP-OCRv6` on Devanagari plateaued at Ep 7 (`0.7585` / `24.15%` val CER vs `sanskrit_devanagari_ccby_ft.mlmodel` BiLSTM `7.01%`) | Kraken 7 `ketos compile` stores line text inside a nested struct column `lines.text` (`pc.struct_field(tbl["lines"], "text")`), not a top-level `"text"` column; Devanagari itself has `0` pretrained glyphs in `pp-ocrv6-medium`'s 44-language codec | Fixed `prune_ppocrv6_to_arrows()` to read `lines.text` + schema alphabet metadata → Gothic Latin Epoch 0 jumped straight to **`88.55%`** (`112/115` pretrained head rows retained, `10.87%` full test CER vs `28.60%` CATMuS!). Keep BiLSTM champions for scripts absent from `pp-ocrv6-medium` (`Devanagari`, `Coptic`). |
| **16** | First end-to-end Living-Font OOV synthetic training A/B (`latin_gothic_ccby`, `1,089` lines = `25%` mix, `76.6/100` `WELL_CALIBRATED` realism vs real Gothic strips) | Mixing realistic scribe-rendered OOV medieval Latin vocabulary (pharmacology, charters, astronomy) into clean Gothic+MUFI training (`latin_gothic_mufi_ppocrv6_ft_synth_v1`) | Preserves in-domain Gothic+MUFI CER within `+0.11 pp` (`10.98%` vs `10.87%`) while **boosting out-of-distribution cross-codex `gold20_medieval_latin` by `+0.0090` `tri_f1` (`0.7296` vs `0.7206`), `-0.81 pp` CER (`26.18%` vs `26.99%`), `+3.84 pp` word recall (`54.42%` vs `50.58%`), and `+137` exact GT word hits (`3,199` vs `3,062`)!** Always promote separately as `*_synth_v1`. |
| **17** | Frontier Commercial-Safe Specialists (`2026-12-26`): (a) `BDRC/tibetan-ocr-diagnostic-benchmark` eval initially timed out (`>1200s`); (b) single-manuscript `BL Or. 6801` Coptic (`696` lines) beat NC by `-5.53 pp` on held-out folios (`16.92%` vs `22.45%`) while scoring `67.41%` zero-shot on Vatican `SCAM-A`; (c) `hebrew_commercial_ppocrv6_ft` (`Apache-2.0`) slashed Vilna Rashi/Sq `3.27% → 0.25%` & real `CC0` HW `47.13% → 15.21%` while slightly dropping on consonantal `gold19_hebrew_biblia_codex` (`0.7767 → 0.7072`) | (a) BDRC diagnostic stores **full-page pecha images** (`1280×859`, `~3.5 KB` multi-line GT), not single-line crops, AND `~/kraken-rocm-venv` lacks MKL Zen 5 CPU BiLSTM optimizations; (b) `BL Or. 6801` is 100% `PDM 1.0` single-column (`mean_align_sim=0.929`), whereas other BL Coptic IIIF (`Add MS 5114`) are still offline (`403`); (c) vocalized Tanakh *niqqud* differs from unvocalized medieval codex GT | Always verify image aspect ratio (`w×h`) before line-level vs. full-page E2E BLLA eval and run CPU BiLSTM inference in **`~/kraken-venv`** (NOT `~/kraken-rocm-venv`). Applied Lesson #15 cleanly: **Tibetan** (`10.44%` Uchen / `8.96%` Betsug / `37.80%` Drutsa → flips Router `tibetan_uchen` to `ocr_supported: True`, **25/25 routes!**) & **Coptic** (`16.92%` BL Or. 6801) succeeded on Zen 5 CPU BiLSTM, while **Hebrew** (`Apache-2.0`, `0.25%` Vilna / `15.21%` HW) & **Greek Papyrus** (`CC-BY-SA-4.0`, `p2` `0.4925` / `36.5%` CER vs v1 `42.2%`) succeeded on warm-head ROCm GPU `PP-OCRv6`. |
| **18** | Heterogeneous Dual-GPU Overnight Sprint (`2026-12-26/27`, **26/26** models): (a) RTX 5060 Ti 16GB (`sm_120`, `torch 2.11.0+cu128`) throttled at `B=32` (`16,004/16,311 MiB` → `45W`); (b) tight 1-bit `ScaDS` crops stalled at `65.2%` val acc; (c) Windows `cv2.imread` silently skipped all `211` Vienna ÖNB pages under NFD Unicode paths (`Österreichische`); (d) physics-grounded `archival_artifacts.py` synthetic shards beat clean-only models even on clean held-out packs across 7 script families | (a) `B=32` at `--max-width 1024` crosses the 16 GB GDDR7 ceiling and spills into Windows WDDM shared memory; (b) tight 1-bit crops clip ascender/descender margins needed by `PP-OCRv6`'s 2D-attention stem; (c) OpenCV Windows C++ `imread` rejects NFD non-ASCII filepaths; (d) Cellular-Automaton corner ink bleed + RTL/LTR end-of-line wet-ink smear + quill droplets + subtle water tide-lines regularize stroke junctions without corrupting glyph skeletons | (a) Pin RTX 5060 Ti `PP-OCRv6` to **`~/kraken-cuda-venv` + `cuda_bf16` + `B=24`** (`~12.4 GB` VRAM, zero WDDM spill, `135W`, `68°C`, **10–13× faster** than Radeon 890M) and run **simultaneously** with `~/kraken-rocm-venv` on Radeon 890M using disjoint `/dev/shm/{cuda,rocm}_*` prefixes + bounded CPU threads (`4` + `3`); (b) pad tight 1-bit crops by **12 px** (`+25.6 pp` val acc `65.2% → 90.8%`, `ScaDS` CER `22.47% → 9.36%`, Kurrent `v3` Dresden `4.26%` CER); (c) always read images on Windows via `cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)`; (d) include `archival_artifacts.py` (~25% mix) in every `*_synth_v1` specialist (beat clean on Arabic `0.5128` [+70 hits], Persian `20.77%` HPMD record, Ethiopic `16.57%`, Syriac `0.7989`, Western 16c `5.37%`, Hebrew `0.7249`, Greek `8.27%` / `+12` hits) while always enforcing strict 3-layer license segregation (`StABS Ratsbuch` `CC-BY-NC-SA-4.0`, `Alqosh 65` NC, `EpiSearch` NC → `-nc` repo!). |
| **19** | Wave 10 Empirical Failure-Driven Upgrade from **61 Unseen Non-Famous ÖNB/WBR Archival Scans (`2026-12-27`)**: (a) Router v5 missed full-page ALL-CAPS/mixed typewriter scans when trained on isolated tight single-line typewriter renders; (b) `modern_cursive_ppocrv6_ft_synth_v1` (trained only on German ScaDS + Swiss) regressed 19c–20c English+French cursive to `22.36%` CER (`0.635` conf on 1882 pale-violet English `wbr_4912421`); (c) raw mounted ÖNB papyri still triggered bottom museum shelfmark tags in neural BLLA even after adding 18 synthetic decoy-tag pages | (a) Full-page `extract_page_line_strips()` extracts wide, thin `32–44 px × 1533 px` strips (`40:1` aspect ratio), causing a train/test resolution mismatch with isolated tight line renders; (b) monolingual German cursive fine-tuning overwrote `PP-OCRv6`'s English/French cursive priors; (c) crisp black-on-white printed shelfmark stickers on bright museum boards have 5× higher optical contrast than dark brown woven papyrus | (a) **Full-Page Parity Rule for Visual Routers:** always render new synthetic router classes (`modern_typewriter_print`, violet/pencil cursive, mounted papyri) as full `1500–1800 × 2000–2280` pages and pass them through the exact production Stage-0 + `_page_img_to_strip_records()` pipeline (`script_router_cnn_v5.onnx` jumped Wild W1+W2+AU to all-time record **`17/20 = 85.0%`**, `87.4%` v2 6-route, `6/6` Fraktur, and pulled `onb_1321BF2E` below `0.50` into Top-2 for 100% Stage-2 rescue!); (b) mix `CC-BY-4.0` **`CATMuS-Modern` 19c–20c English (×4) + French** into `modern_cursive_ppocrv6_ft` (`CATMuS` CER **`22.36% → 13.95%` [`-8.41 pp`]**, `wbr_4912421` conf **`0.635 → 0.830`**) & `_synth_v2` (pale violet aniline + soft-graphite pencil + uphill slant: **`ScaDS-pad` `9.03%` all-time best**, uphill pencil `0.870`), plus `german_kurrent_ppocrv6_ft_synth_v2` (**`gold12_kurrent` `0.7470`** beating both `v3_synth` & `v3_clean`!); (c) always pair `blla_wave7_commercial` / `blla_wave10_commercial` (`0.6988` water-damaged German record) with Stage-0 `isolate_mounted_papyrus_and_mask_tags()` (with `non_warm_frac <= 0.06` painted-plate guard: `11/11` real ÖNB papyri isolated, `0` false positives on painted plates!). |
| **20** | 9-Corpus Zero-Shot External OOD Benchmark Gauntlet + Wave 11 Commercial Gap Closers (`2026-12-27`): (a) `arabic_naskh_ppocrv6_ft` v1 (Agapet+HAAM only, `lr=2e-4`, 5 ep) regressed on unseen `RASM 2019` Arabic Science (`29.3%` vs 0-shot `27.7%`) and `KHATT` (`58.2%` vs `27.8%`); (b) commercial `persian_nastaliq` trained on Urdu `NUST-UHWR` alone halved Urdu CER (`32.87% → 16.56%`) yet regressed Persian `HPMD` (`32.88% → 71.05%`); (c) dropping NC `StABS Ratsbuch` from Kanzlei and training strictly on `CC-BY-4.0` `BBAW+ICFHR+Königsfelden+Dresden` actually **beat** the NC champion on unseen Habsburg Tyrol `READ 2016 Bozen`! | (a) Narrow 2-corpus Arabic fine-tuning at high LR/epochs overwrote `pp-ocrv6-medium`'s broad Arabic handwriting & scientific priors; (b) Urdu *Nastaʿlīq* uses distinct Unicode codepoints (`ہ/ی/ے/ں/ٹ/ڈ/ڑ`) vs. classical Persian (`ه/ي/گ`), causing a cross-script codec mismatch without Persian anchors; (c) clean normalized `CC-BY-4.0` Kanzlei corpora generalized more cleanly to Tyrolean chancery hands than adding `StABS` Swiss dialectal variance | (a) Mix **`calfa-ai/RASAM` (`Apache-2.0` ×2) + `Agapet` + `HAAM` at gentle LR `1.2e-4` (3 ep)** → `arabic_naskh_ppocrv6_ft` v2 shattered `gold20_arabic_regional` (**`0.5475`**, `+0.0499`!), `agapet` (**`0.8459`** / `_synth_v2` **`0.8482`**!), and beat 0-shot on unseen British Library `RASM 2019` (**`26.36%`** nodia CER); (b) never substitute Urdu *Nastaʿlīq* for Persian *Nastaʿlīq* without Persian training anchors (held candidate cleanly per A/B gate); (c) promote **`german_kanzlei_commercial_ppocrv6_ft`** (`CC-BY-4.0`, `6.66%` Bozen OOD vs NC `6.98%`, `ICFHR16` `0.8087`) as the default Kanzlei route AND add `CC-BY-4.0` `Bentham-HTR` train to `modern_cursive_ppocrv6_ft` v3 (**`3.14%` Bentham, `9.53%` unseen `IAM`, `11.22%` unseen `RIMES`**; `_synth_v3` **`9.01%` `ScaDS`, `3.10%` `Bentham`, `11.16%` `RIMES`**)! |
| **21** | Wave 12 & 12C Hard Historical Gaps (`2026-12-27`): (a) initial `CopticScriptorium` synthetic render produced uppercase + spaced Coptic (`ⲦⲘⲀⲢ...`) while real codices (`BL Or. 6801`, Vatican `SCAM-A`) use lowercase *scriptio continua*; (b) Kraken 7.2 `ketos train` BiLSTM emits `best_*.safetensors` (not `*.mlmodel`) and Kraken 7 safetensors prefix every tensor key with a per-file UUID (`<uuid>.nn.backbone...`), causing naive key-matching soups to match `0/418` tensors; (c) single fine-tuned HarfBuzz *Nastaʿlīq* checkpoints (`35.65%` / `46.61%`) still trailed `pp-ocrv6-medium` 0-shot (`32.88%`) on real `HPMD` Persian scans | (a) Always audit exact Unicode case + word-spacing conventions across target eval arrows BEFORE training; (b) stripping the leading UUID prefix (`k.split(".", 1)[1]`) unlocks exact `PP-OCRv6` WiSE-FT parameter-space ensembling across fine-tunes sharing the same base; (c) single synthetic fine-tunes drift from real-manuscript BatchNorm & visual priors, whereas **WiSE-FT (`0.45 × base_pruned + 0.25 × Ganjoor/RASAM/Agapet + 0.15 × IranNastaliq OFL kashida/vermilion/jadwal + 0.15 × real NUST-UHWR Nastaliq`) with frozen pretrained BatchNorm stats (`bn=base`)** fuses all four commercial strengths without domain shift! | (a) **Commercial Coptic `PP-OCRv6`** (`coptic_commercial_ppocrv6_ft_synth_v1`, `CC-BY-SA-4.0`): **slashed `BL Or. 6801` `16.92% → 5.28%` (`53.8%` exact, `3.2×` fewer errors) AND HALVED zero-shot Vatican `SCAM-A` `67.41% → 35.80%`!** (b) **Commercial Persian *Nastaʿlīq* 4-Way WiSE-FT Soup** (`persian_nastaliq_commercial_ppocrv6_ft_synth_v1`, `CC-BY-4.0`, ZERO NC `HPMD`!): **slashed zero-shot `HPMD` `32.88% → 27.90%` (`N=500`, `−4.98 pp`!) and `32.03% → 27.65%` across all `734` lines (`−4.38 pp`)!** (c) Woven-brown-papyrus + RTL archival realism v2 synth set **ALL-TIME records** on Documentary Arabic (`arabic_documentary_ppocrv6_ft_synth_v1`: `gold20` **`0.5818`**, `agapet` **`0.8671`**, unseen BL `RASM 2019` **`24.98%`**), NC Greek Papyrus (`greek_papyrus_ppocrv6_ft_synth_v2`: **`0.5952`**), Commercial Greek Papyrus (`0.5040`), and Commercial Urdu *Nastaʿlīq* (`urdu_nastaliq_commercial_ppocrv6_ft`, **`16.56%`**). |
| **22** | Commercial German Kanzlei `synth_v1` vs `synth_v2` (+Bullinger 1524–1575 DE) vs `synth_v2_dip` (Stage-2 Diplomatic Polish) (`2026-12-29`): (a) adding `2,600` rubricated headings + procedural quill-drawn apothecary symbols (`℞ ʒ ℥ ℈ ℔`) into `german_kanzlei_commercial_ppocrv6_ft_synth_v1` swept every benchmark (`Bozen 6.66% → 6.50%`, `Ludwig V. Medical OOD 9.58% → 7.50%` [`-2.08 pp`], zero-shot Unicode `ʒ`/`℥` on real 1530s recipes); (b) mixing `3,242` real 1524–1575 Swiss Bullinger letters (`CC-BY-SA-4.0`) + `1,200` OFL-font arcless-`u`/short-`r` hard negatives (`synth_v2`) slashed `Bullinger OOD 32.87% → 13.02%` and `Ludwig V. rubric_glossary 7.19% → 2.99%`, YET regressed `Bozen` (`6.50% → 7.38%`) and `Ludwig V. prose` (`6.73% → 8.18%`); (c) a 2-epoch `lr=1e-4` Stage-2 diplomatic polish (`synth_v2_dip`) recovered `Bozen` (`6.55%`, `32.2%` exact), restored `ʒ`, hit a `BBAW-waterdamaged` record (`0.7452`), and kept `Bullinger 14.51%`, yet still trailed `synth_v1` slightly on `Ludwig V.` (`8.11%` vs `7.50%`) | Two independent traps caught by our 6-pack zero-leakage gate: (1) **Critical-Edition Normalization Trap:** Swiss Bullinger HBBW GT silently modernizes historical orthography (`Vnd vff → und uff`, `bulluer → bullver`, `j → 1`, lowercase nouns, modern commas), creating label-convention conflict when mixed directly with diplomatic Kanzlei corpora; (2) **Typographic vs. Handwritten Minim Gap:** OFL printed/calligraphic fonts draw typographically distinct `u` bowls and `r` shoulders, so font-rendered hard negatives cannot teach a model to disambiguate real 1530s identical twin-minim `u`/`n` (`bulluer`/`bullner`, `thu`/`thn`) or short-`r` (`wurtzell`/`wintzell`) without real diplomatic handwritten training lines | **Always audit whether a new historical corpus uses diplomatic vs. modernized critical-edition transcription before mixing it into a diplomatic HTR specialist!** Keep **`german_kanzlei_commercial_ppocrv6_ft_synth_v1`** as the promoted diplomatic Kanzlei champion (`6.50%` Bozen, `7.50%` Ludwig V., `0.8169` ICFHR16, zero-shot `ʒ`/`℥`); reserve modernized critical-edition corpora (like Bullinger HBBW) for separate normalized/Swiss 16c specialists or pretraining-only experiments, and close real-hand minim confusions (`u→n`, `r→n`) using **real diplomatic 16c handwritten lines**, not OFL printed fonts. |
| **23** | **18th-Century French / Maritime + Ledger Digit Specialist (`french_18c_maritime_ppocrv6_ft_synth_v1`, `CC-BY-4.0`, `2026-12-29`):** Zero-shot `pp-ocrv6-medium` (`10.09%` CER on held-out `CREMMA-MSS-18`) and `modern_cursive_v3` (`13.87%` CER) systematically misread 18th-century French cursive `r` as `z`/`2` (`baril → bazil`, `argenterie → argentezie`, `Chaudiere → Chaudieze`, `miroirs → mizoizs`) and dropped/glued digits on 1744 French Prize Papers cargo sales ledgers | Mixing `8,206` commercial-safe real `CC-BY-4.0` French handwritten lines (`CREMMA-MSS-18` `3,617`L + `CREMMA-MSS-17` `2,128`L + `CATMuS-Modern FR` `2,461`L incl. `1,200` digit-bearing lines, page-level zero-leakage split) + `2,200` Synth Lab Old Regime ledger & maritime lines (`21.1%` mix: `lt/s/d` amounts, `,,` spacers, `¼ ½ ¾`, French cursive `r` cargo items on real `CC-BY-4.0` swatches), fresh from `pp-ocrv6-medium` (`B=24`, `bf16-mixed`, 4 ep, `14.3m` on RTX 5060 Ti). *(Note: always pass **`-f path`** to `ketos compile` when compiling `.png` + `.gt.txt` lists — default `-f xml` silently skips PNGs!)* | Promoted **`french_18c_maritime_ppocrv6_ft_synth_v1.safetensors`** (`CC-BY-4.0`): slashed held-out `CREMMA-MSS-18` OOD CER to **`7.34%`** (`-2.75 pp` vs 0-shot, **`-6.53 pp`** vs `modern_v3`; `22.3%` exact), eliminated `r → z` across real 1744 Prize Papers French cargo ledgers (`barils`, `Cervelat`, `argenterie`, `Chagrin`, `Parasols`, `cuilleres`, `miroirs`, `chaudiere`), and paired cleanly with `src/rediscover/ocr/tables.py` (2D column-collision-guarded row alignment + spanning curly-brace & unlabeled grand-total detection + base-20/12 `livres/sous/deniers` arithmetic checksum). |
| **24** | **Early Modern Alchemical & Apothecary Symbol Specialist (`v4` pure `CC-BY` → `v5` Real-Ink Patch Bank, `2027-01-01`):** Standard German/Latin HTR models scored **`0/35` (`0%`)** on planetary/alchemical glyphs (`☉ ☽ ☿ ♀ ♂ ♃ ♄ 🜂 🜄 🜍 🜔 🜖 🜊 ✶`) and `9.3%` (`4/43`) overall on UB Kassel *Alchemica*; `v1` font-synth reached `32.6%`; `v2` uniform-45-symbol real-splice (`39%` synth) hit `34.9%` yet suffered rare-class cannibalization (`☿→🜿/♉`, `🜄→🜗`, `🜔→🝮/🜃`) and regressed `Ludwig V.` (`8.58%→9.97%`); `v4` pure `CC-BY` suffix-attached procedural splice reached `51.2%` (`22/43`, `24.91%` CER); staging dual-GPU runs in `/tmp` (`12 GiB` `tmpfs`) hit `ENOSPC` mid-Epoch 4 and wedged WSL2 `/dev/dxg` | (1) Exceeding Recipe D's `~25–28%` synth ceiling (`39%` in `v2`) dilutes real-ink priors; (2) uniform weighting across 45 visually overlapping symbols lets rare lookalikes (`🜿`, `♉`, `🜗`, `🝮`, `☾`) steal predictions from core workhorses (`☿`, `🜄`, `🜔`, `C`); (3) real manuscripts glue Latin/German inflections directly onto symbols (`☿us`, `☿ij`, `🜍is`, `🜔is`, `℔.ij.`, `℥j ss.`); (4) procedural OpenCV curves plateau around `~51%` because real 16c–18c quill strokes & ligatures have scribe-specific geometry — whereas **mining + 100% visually verifying a multi-scribe Real-Ink Glyph Patch Bank (`357` alpha-extracted real Renaissance ink glyphs across `20` symbols from `42` strictly disjoint codices via RGB-distance from paper + strict centered-component extraction, rejecting neighbor letters & mislabeled glyphs like `♁` vs `♂`)** and cut-and-pasting those real ink glyphs at `82%` rate onto real `CC-BY` lines bridges the final domain gap! | **Two-Tier Promoted Alchemy Specialists (`B=20`, staged on `/home/frohrweck/ft_stage` ext4 — NEVER `12 GiB` `/tmp` `tmpfs`!):** (a) **`kassel_alchemica_ppocrv6_ft_synth_v4.safetensors`** (`100%` pure `CC-BY-4.0`/`Apache-2.0`/`OFL-1.1`, zero Kassel pixels): **`51.2%` (`22/43`)** symbol recall, **`24.91%`** CER (`Bozen 6.49%`, `Ludwig V. 9.27%`); (b) **`kassel_alchemica_ppocrv6_ft_realbank_v5.safetensors`** (`26.9%` mix with `357` visually verified strictly disjoint Renaissance ink glyphs pasted `6,500×` onto `CC-BY` lines): **EXPLODED zero-shot recall to `72.1%` (`31/43`, `7.75×` baseline — `81.3%` [`26/32`] on planetary/alchemical glyphs: `☉ 3/3`, `🜂 2/2`, `🜍 4/4`, `🜔 5/5`, `🜊 2/2`, `✶ 1/1`, `☿ 6/8`, `🜄 3/5`, `℥ 2/3`, `℞ 2/5`!)** while slashing Kassel Full CER to **`23.47%` (`-5.61 pp`)** AND improving `Ludwig V.` (`9.27% → 9.04%`)! |

---

## Changelog

- **`2027-01-01` (v2.5):** Added Empirical Lesson #24 for **`kassel_alchemica_ppocrv6_ft_synth_v4`** (`100%` pure `CC-BY-4.0`/`Apache-2.0`/`OFL-1.1`, zero-shot UB Kassel alchemical/apothecary symbol recall **`9.3% → 51.2%`** [`5.5×`], Kassel CER **`29.08% → 24.91%`** [`-4.17 pp`], zero-space suffix-attached real-hand splicing, rare-class anti-cannibalization, `.notdef` tofu guard, and native ext4 `--stage-root` rule vs. WSL2 `/tmp` `tmpfs`).

- **`2026-12-29` (v2.4):** Added Empirical Lesson #23 for **`french_18c_maritime_ppocrv6_ft_synth_v1`** (`CC-BY-4.0`, `CREMMA-18` `7.34%` CER, crushing 18c French `r → z` on Prize Papers ledgers + `ketos compile -f path` rule) and `src/rediscover/ocr/tables.py` (2D archival table reconstructor + Old Regime currency checksum).

- **`2026-12-29` (v2.3):** Added Empirical Lesson #22 covering `german_kanzlei_commercial_ppocrv6_ft_synth_v1` (rubricated headings + procedural quill-drawn apothecary symbols `℞ ʒ ℥ ℈ ℔` sweeping `Bozen 6.50%` & `Ludwig V. 7.50%`), the **Critical-Edition Normalization Trap** (Bullinger HBBW `vnd→und` / `vff→uff` clash vs. diplomatic Kanzlei), and the **Typographic vs. Handwritten Minim Gap** (why OFL fonts don't replicate 1530s cursive arcless-`u`/`n` twin minims).

- **`2026-12-27` (v2.2):** Added **Wave 12C Commercial Persian *Nastaʿlīq* UUID-Aligned 4-Way WiSE-FT Soup (`bn=base`)** breakthrough (`persian_nastaliq_commercial_ppocrv6_ft_synth_v1`, `CC-BY-4.0`, zero NC `HPMD`: slashes `HPMD` **`32.88% → 27.90%`** [`−4.98 pp`, `N=500`] / **`32.03% → 27.65%`** [`−4.38 pp`, full `734` lines]!) to Lesson #21.
- **`2026-12-27` (v2.1):** Added Empirical Lesson #21 from **Wave 12 Hard Historical Gaps**: commercial-safe `PP-OCRv6` Sahidic Coptic breakthrough (`coptic_commercial_ppocrv6_ft_synth_v1`, `CC-BY-SA-4.0`: `BL Or. 6801` **`5.28%` CER / `53.8%` exact**, zero-shot Vatican `SCAM-A` **`67.41% → 35.80%`**!), all-time Documentary Arabic record (`arabic_documentary_ppocrv6_ft_synth_v1`: `gold20` **`0.5818`**, `agapet` **`0.8671`**, unseen `RASM 2019` **`24.98%`**), all-time Greek Papyrus records (`greek_papyrus_ppocrv6_ft_synth_v2` **`0.5952`**, commercial `greek_papyrus_commercial_ppocrv6_ft_synth_v1` **`0.5040`**), and commercial Urdu *Nastaʿlīq* (`urdu_nastaliq_commercial_ppocrv6_ft`, **`16.56%`** CER).
- **`2026-12-27` (v2.0):** Added Empirical Lesson #20 from the **9-Corpus Zero-Shot External OOD Gauntlet** (`READ 2016 Bozen`, `RASM 2019` BL Arabic Science, `Padeřov 15c Czech`, `Bentham 19c EN`, `IAM`, `RIMES`, `KHATT`, `Swedish Fraktur`, `USSR Typewriter`; Router v5 **`54/55 = 98.2%`** unseen archive routing) and **Wave 11 Commercial-Safe Gap Closers** (`german_kanzlei_commercial_ppocrv6_ft`, `arabic_naskh_ppocrv6_ft` v2 + `_synth_v2`, `modern_cursive_ppocrv6_ft` v3 + `_synth_v3`).
- **`2026-12-27` (v1.9):** Added Empirical Lesson #19 & updated Recipe E to **`script_router_cnn_v5.onnx`** (26 routes / 12 scripts, full-page parity rule, `17/20 = 85.0%` Wild W1+W2 record), Stage-0 archival hygiene (painted-plate guard + split-back postcard splitter + calibration target guard), Synthetic Realism v2 (violet aniline ink, soft-graphite pencil, uphill slant, postal cancellation, mounted papyrus decoy tags), and Wave 10 commercial-safe promotions (`modern_cursive_ppocrv6_ft` clean & `_synth_v2`, `german_kurrent_ppocrv6_ft_synth_v2`, `blla_wave10_commercial`).
- **`2026-12-27` (v1.8):** Added Empirical Lesson #18 from the **26-model Dual-GPU Overnight Sprint** (`RTX 5060 Ti 16GB` `cu128` `sm_120` `B=24` + `Radeon 890M` ROCm in parallel): 12 px padding on tight 1-bit crops (`+25.6 pp` val acc / `-13.11 pp` CER), `cv2.imdecode(np.fromfile(...))` Windows NFD fix, and `archival_artifacts.py` (CA corner ink bleed + wet-ink smear) beating clean-only models across 7 script families.
- **`2026-12-26` (v1.7):** Added Empirical Lesson #17 covering the 4 Commercial-Safe Frontier Specialists (`tibetan_pecha_ccby_ft`, `hebrew_commercial_ppocrv6_ft`, `coptic_commercial_ft`, `greek_papyrus_commercial_ppocrv6_ft`), full-page vs. line-crop benchmark verification, and `~/kraken-venv` vs. `~/kraken-rocm-venv` CPU BiLSTM inference speed.
- **`2026-12-25` (v1.6):** Added Invariant #7 & §3 Step 6 — **Full-Alphabet, Case-Separated, Digit, Symbol, Language-Distribution (`1-JSD`), Illuminated-Initial & Sub-Style Coverage Gate** (`scripts/audit_corpus_char_coverage.py` + `src/rediscover/ocr/datasets/char_balancer.py`), synced with `AGENTS.md` and `.agents/skills/rediscover-ocr-training/SKILL.md`.
- **`2026-12-25` (v1.5):** Added Empirical Lessons #15–16 (Kraken 7 `.arrow` nested `lines.text` codec-pruning fix, confirmed 10-ep cold-head Devanagari negative result, and verified Living-Font OOV cross-codex generalization gain `+0.0090` `tri_f1` / `+137` GT hits) and updated Recipe E to `script_router_cnn_v2.onnx` (24 routes / 12 scripts).
- **`2026-12-24` (v1.4):** Added Empirical Lesson #14 documenting `blla_wave7_commercial` (`CC-BY-4.0`) — GroupNorm Model Soup (`0.55 × Wave 6 + 0.45 × Wave 7 water_stain_bridge`) shattering the complex-layout vs. water-damaged-prose Pareto frontier, plus pre-rec stitching findings and Kraken 7 `save_model` `model_type` list serialization fix.
- **`2026-12-23` (v1.3):** Added Empirical Lesson #13 documenting `blla_wave6_commercial` (`CC-BY-4.0`) promotion, Cand 1 vs. Cand 2 `cBAD 2017 Complex` ablation proof, and the `DIVA-HisDB` e-codices `CC-BY-NC-4.0` dual-layer license catch.
- **`2026-12-23` (v1.2):** Added Empirical Lesson #12 on Byzantine frame-catena / Talmud C/L/Π-wrap layouts: tight non-convex region polygons (`compute_tight_region_polygon`), `frame_catena_inset` synthetic template with hanging vermilion initials & supralinear marks, and deterministic `reading_order.py` multi-stream + marginal-numeral repair.
- **`2026-12-22` (v1.1):** Added Empirical Lesson #11 from Wave 5 Commercial BLLA Candidate 1 zero-leakage A/B hold (`baseline_y_frac` shift + extreme-curve dilution diagnosis).
- **`2026-12-21` (v1.0):** Initial unified Master Fine-Tuning Recipe consolidating Sections 5–14 of `OCR_ROADMAP.md`, `.agents/skills/rediscover-ocr-training/SKILL.md`, `src/rediscover/ocr/synthetic/TRAINING_GUIDE.md`, Wave 4 BLLA (`--resize fail`), Wave 5 UVDoc/coherence/Coptic lessons, and Wave 6 `PP-OCRv6` ROCm FP16 + single-script codec pre-pruning.
