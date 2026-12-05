# Synthetic Physical-Damage Training Set Recipe (Phase 5.3d / 5.3e)

How to generate a balanced, anti-hallucination synthetic damage shard from clean human-transcribed GT manuscripts (ALTO v4 or PageXML) for Kraken HTR, `MaskedGlyphNet`, and layout/segmentation models.

---

## 1. Core Principles (Why Most Synthetic Data Hurts HTR — and How to Avoid It)

1. **Don't drown clean data:** Keep synthetic pages at **20–30% of the final combined training set** (`--synthetic-ratio 0.33` adds 1 synthetic page per 3 clean pages -> 25% synthetic share). Going above ~40% degrades clean-page CER.
2. **Complexity curriculum (majority 1–2 defects, thinning tail of 3–6+):** Real manuscripts rarely suffer every defect simultaneously. Training mostly on "damage soup" teaches the recognizer an unrealistic prior. Use the default curriculum distribution:

   | Defect families stacked (`k`) | Share of synthetic shard | Typical severity | What the model learns |
   |---|---:|---|---|
   | **1 defect** | **38%** | mild / medium | Cleanly separate a single defect (e.g., water stain, stepped ply peel, single strikethrough) from ink strokes |
   | **2 defects** | **32%** | mild / medium (15% severe) | Realistic pairwise co-occurrence (e.g., browning + edge tear, washout + bleed-through) |
   | **3 defects** | **14%** | medium / severe | Moderate archival degradation (stained + cockled + torn/struck) |
   | **4 defects** | **9%** | medium / severe | Heavy documentary/Genizah scrap conditions |
   | **5 defects** | **5%** | severe | Compound damage stress cases |
   | **6 defects** | **2%** | severe | Extreme worst-case tail (prevents catastrophic collapse on salvage scraps) |

   **Total:** **70%** have 1–2 damage types; **30%** step progressively from 3 up to 6 stacked defects.

3. **Zero-Hallucination Ground-Truth Guardrails:**
   - **Tier 1 (zero GT change):** stains, foxing, browning, washout, ink erosion/halo, rubrication, verso bleed-through, cockling/gutter/fold warp, mats/stamps/watermarks, optical/microfilm. Safe to mix freely.
   - **Tier 2 (`--tier2-mode htr_trim`):** physical tears (`shave_top`, `shave_bottom`, `line_start_end`, `diagonal`, `corner`, `vertical_split`, `knife_trim`, `crumbled_edge`, `fold_split`, `charred_edge`, `ply_peel`, `wormholes`, `worm_gallery`, `sewn_repair`), papyrus delamination, and varied pen strikethroughs (`single`, `double`, `diagonal`, `hatch`, `cross`, `block_cross`, `squiggle`, `zigzag`, `scribble`).
   - **Zone-aware trimming (`--zone-policy core --core-keep-threshold 0.60 --keep-partial-threshold 0.45`):**
     - Ascender/descender-only clipping keeps the character (and tags the segment `top`/`bottom`).
     - Losing >40% of the **x-height core** (or getting covered by a dense scribble/peel/char) **drops the character** and clips/splits the line polygon so Kraken CTC is **never** trained to hallucinate invisible letters.
   - Use `--tier2-frac 0.50` (roughly 50% Tier-1, 50% Tier-2 `htr_trim`) for general HTR hardening, or `0.35` for cleaner codices (`arabic_codex_doc`, `latin_medieval`, `greek_byzantine`).

4. **Strict Zero-Leakage Eval Quarantine:** Every CLI command calls `collect_eval_quarantine_stems("data/eval")` and skips any source XML/image matching an evaluation pack shelfmark or stem.
5. **Fresh-From-Original-Base Lineage Rule (No Chaining!):**
   - Keep pure human-GT models (`<domain>_ft.mlmodel`, `"synthetic_augmented": False`) strictly separate from synthetic-hardened models (`<domain>_ft_synth_vN.mlmodel`, `"synthetic_augmented": True`).
   - For final promoted synthetic checkpoints, **train fresh from the original foundation base model** (e.g. `catmus-medieval-1.6.0`, `McCATMuS_nfd_nofix_V1`, `greek_minuscule_s9-12_NFC`, `syriac_sophro_mhiro`, `muharaf_rec_best`, `hebrew_biblia`) on **`~75% full combined clean GT + ~25% Phase 5.3e curriculum synthetic`** in a single joint run. This teaches damage-invariant features from epoch 0 and keeps clean-vs-synth A/B comparisons strictly controlled on identical epoch budgets.
   - Reserve short low-LR adaptation on top of `clean_vN` only for fast experimental ablations of new defect mixes; **never** chain `synth → synth`.

---

## 2. Step-by-Step Generation Commands

### Step 0 (One-Time): Harvest Real Zero-Leakage Holes & Substrate Tiles
```powershell
.venv\Scripts\python.exe scripts/generate_synthetic_damage.py build-assets `
  --out-dir data/synthetic_assets --eval-root data/eval
```

### Step 1: Build a Curriculum-Stratified Training Set (`build-set`)
This is the recommended single-command recipe. It writes the synthetic images + trimmed XMLs, `training_mix_summary.json`, a curriculum QC contact sheet spanning `k=1..6`, and `combined_train_xmls_wsl.txt` (clean + synthetic) ready for `ketos compile -F`.

**Cairo Genizah / Judaeo-Arabic (rag paper, heavy tears, ply peels, stains, strikes):**
```powershell
.venv\Scripts\python.exe scripts/generate_synthetic_damage.py build-set `
  --input-dir data/ft_genizah_v4_new/train_alto `
  --img-dir data/ft_genizah_v4_new/prep_imgs `
  --output-dir data/ft_genizah_v6_synth `
  --preset genizah_fragment `
  --synthetic-ratio 0.33 `
  --tier2-frac 0.55 `
  --mix "1:0.38,2:0.32,3:0.14,4:0.09,5:0.05,6:0.02" `
  --seed 42 --qc-sheet 10
```

**Medieval Latin / Early Modern Codices (knife trims, corners, rubrication, strikethroughs, peels):**
```powershell
.venv\Scripts\python.exe scripts/generate_synthetic_damage.py build-set `
  --input-dir data/ft_western_em_v1/train_page `
  --output-dir data/ft_western_em_v2_synth `
  --preset latin_medieval `
  --synthetic-ratio 0.30 `
  --tier2-frac 0.40 `
  --seed 42 --qc-sheet 10
```

**Available domain presets:** `genizah_fragment`, `arabic_codex_doc`, `greek_byzantine`, `greek_papyrus`, `latin_medieval`, `syriac_parchment`, `early_modern_german`, `frontier_codex_pothi`.

### Step 2 (Optional): Targeted Micro-Shards for Specific Weaknesses
If error analysis shows a model struggling with a specific physical defect (e.g. shaved glyph tops/bottoms, stepped ply peels, or pen strikethroughs), generate a small targeted micro-shard (5–10% of the synthetic budget) using `generate`:

```powershell
# Shaved glyph tops/bottoms, stepped ply peels, and line start/end tears
.venv\Scripts\python.exe scripts/generate_synthetic_damage.py generate `
  --input-dir data/ft_genizah_v4_new/train_alto `
  --img-dir data/ft_genizah_v4_new/prep_imgs `
  --output-dir data/synth_micro_shaves `
  --preset genizah_fragment --tier 2 --mode htr_trim --damage-budget sparse `
  --tear-families shave_top,shave_bottom,line_start_end,ply_peel,diagonal,vertical_split `
  --limit 60 --seed 101 --qc-sheet 8

# Varied strikethrough cancellations (horizontal, parallel, diagonal, X, hatch, squiggle, zigzag, scribble)
.venv\Scripts\python.exe scripts/generate_synthetic_damage.py generate `
  --input-dir data/ft_western_em_v1/train_page `
  --output-dir data/synth_micro_strikes `
  --preset latin_medieval --tier 2 --mode htr_trim --damage-budget sparse `
  --strike-styles single,double,diagonal,hatch,cross,block_cross,squiggle,zigzag,scribble `
  --limit 50 --seed 202 --qc-sheet 8
```

### Step 3: Visual QC Gate (Mandatory Before Training!)
Before spending GPU/CPU hours on Kraken fine-tuning, inspect two artifacts in `--output-dir`:
1. **`training_mix_summary.json`:** Confirm `synthetic_share_of_combined` is `0.20–0.32`, `defect_count_histogram` has ~70% in `1`+`2` and a smooth tail `3..6`, and no single tear family dominates unintentionally.
2. **`qc_sheet_curriculum_<preset>.jpg`:** Check 8–10 pages visually:
   - Green boxes = intact kept lines; cyan = kept lines with legible partial glyphs (`T`/`B` label when ascenders/descenders are shaved); red = dropped erased/occluded character spans; magenta = physical substrate tear contour.
   - Verify no kept box encloses an illegible erased/peeled/scribbled core.

### Step 4: Compile & Train in Kraken (WSL2)
Pass the generated `combined_train_xmls_wsl.txt` directly to `ketos compile -F` (use `-f alto` or `-f page` matching your source corpus), then **train fresh from the original foundation base model** (`-i <original_base>.mlmodel`, `lr=1.5e-4`, cosine schedule, `6–8` epochs, `~75%` clean + `~25%` synthetic) in one joint run and export to a **separate** `<domain>_ft_synth_vN.mlmodel` checkpoint (never overwriting the clean `<domain>_ft.mlmodel`). For rapid defect-ablation checks only, you may run a short low-LR (`8e-5`, 3–4 epochs) branch from the clean specialist before committing to a full fresh run.

### Step 5: Zero-Leakage Real-Damage Validation
Always accept a synthetic-augmented checkpoint **only** if it:
1. Improves CER / `lex3` on *real* physically damaged held-out folios (`dent50_genizah_medical`, `ENA 2738.29`, `Bodl. b 12/11`, `St. Gallen 751`), **and**
2. Does not regress clean held-out pack CER by more than `0.3–0.5 pp`.

---

## 3. Training `MaskedGlyphNet` with Realistic Glyph Tear Masks
`scripts/wsl_train_partial_glyph_cnn.py` automatically loads `src/rediscover/ocr/synthetic/glyph_masks.py` (pure NumPy) to mix legacy rectangular cuts (24%) + full glyphs (20%) with jagged, slanted, corner, diagonal, wormhole, and split-band glyph masks (56%), plus 1–2 px tear-edge ink attenuation:
```powershell
.venv\Scripts\python.exe -m scripts.train_partial_glyph_cnn --train --epochs 24 --wsl-threads 4
.venv\Scripts\python.exe -m scripts.train_partial_glyph_cnn --eval
```
(Pass `--legacy-masks` to the WSL script for a direct A/B against rectangular-only training.)
