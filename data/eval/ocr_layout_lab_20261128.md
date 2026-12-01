# Rediscover OCR & Layout Analysis — Experimental Report & Benchmarks

**Date:** 2026-11-28  
**Scope:** End-to-end audit and empirical benchmarking of Rediscover's OCR stack (`layout.py`, `preprocess.py`, `kraken_wsl.py`, `lemonade_vision.py`, `ocr_studio/router.py`) across all 9 requested Cairo Genizah / manuscript folios.

---

## Executive Summary

We systematically tested every hypothesis (curved-line word reconstruction, multi-directional block separation, contrast sweeps, tiled degraded-zone rescue, local VLM vs Kraken HTR, mirrored offset recovery, and domain fine-tuning) against **held-out PGP ground-truth transcriptions** (character trigram F1, exact 3+ char word recall/precision, and exact GT word hits) plus a validated unsupervised corpus-lexicon proxy (`lex3`, Spearman $\rho = 0.79\text{--}0.95$ with true GT word hits).

### Headline Results (Held-Out Ground-Truth Folios — Stock → v1 → v2 + Stage 0–4 Escalation Ladder)

| Folio | Challenge | Stock (`hebrew_biblia` crop) | v1 (`958` lines + layers) | **v2 (`4,495` lines + Stage 0–4 ladder)** | Total Gain vs Stock |
|---|---|---:|---:|---:|---:|
| `med_pgp_3044` (`T-S 10J6.5`) | Main body + diagonal/vertical margin | `F1=0.399`, `P=24.6%`, **97** GT hits | `F1=0.525`, `P=48.4%`, **199** hits | **`F1=0.552`, `P=56.7%`, `236` GT hits** (`stage1`) | **+38% F1 · 2.43× GT words** |
| `med_pgp_9121` (`CUL Or.1080 J24`) | Curved/slanted right & top margins | `F1=0.236`, `P=13.3%`, **32** GT hits | `F1=0.325`, `P=36.3%`, **94** hits | **`F1=0.344`, `P=43.9%`, `118` GT hits** (`stage2` on margin) | **+46% F1 · 3.69× GT words** |
| `join_pgp_576_partB` (`Bodl. d 66/47`) | Horizontal + 90° vertical columns | `F1=0.165`, `P=15.1%`, **16** GT hits | `F1=0.256`, `P=24.8%`, **37** hits | **`F1=0.286`, `P=37.7%`, `55` GT hits** (`stage1`) | **+73% F1 · 3.44× GT words** |
| `med_pgp_6502` (`Bodl. e 98/63`) | Multi-directional court notebook | `lex3=37` attested words | `lex3=58` | **`lex3=79`** (`stage1`, vert col `22` @ `0.81` conf) | **2.14× attested words** |
| `med_pgp_6938` (`ENA NS 22.16`) | Stained/torn JTS accounts ledger | `lex3=32` attested words | `lex3=35` | **`lex3=47`** (`stage2` on vert block) | **+47% attested words** |
| `med_pgp_6360` (`Bodl. b 12/11`) | Severe center ink washout | `lex3=13` (43 tokens) | `lex3=40` (sauvola) | **`lex3=49`** (auto `patchy` → `stage2 sauvola`) | **3.77× attested words** |
| `join_pgp_577_partB` / `join_pgp_601_partA` | Mirrored ghost offset / Arabic scribbles | `0` hits (silent failure) | — | **Auto-flagged `stage4_needs_investigation`** (`inv=True`, JSONL logged) | **100% edge-case triage** |

> [!IMPORTANT]
> **Biggest single discovery:** Two silent bugs in the existing layout/scoring code (`isolate_parchment_clean` punching holes into dark iron-gall ink strokes, and patch-grid masks slicing rotated columns in half) were actively hurting multi-directional OCR — and on cursive Genizah Hebrew/Judaeo-Arabic, **recognizer domain gap** was the #1 bottleneck. Combining **glyph-level orientation layers** with a **9-epoch PGP fine-tune of Kraken `hebrew_biblia`** (trained on 958 auto-aligned lines from 105 local scans, zero overlap with test folios) produced **super-additive gains** (e.g., on `join_pgp_576_partB`: `+0.027` F1 from layers alone, `+0.044` from fine-tune alone, **`+0.091` combined**).

---

## 1. Root-Cause Findings from Testing Every Hypothesis

### A. Why existing `segment_directional_blocks` underperformed raw full-page OCR
1. **Dark-ink hole bug in `isolate_parchment_clean()`:** The scanner-mat filter `is_dark_mat = v_ch < 42` matched thick black iron-gall strokes *inside* the parchment. Multiplying `compute_ink_darkness` by this mask erased the darkest, clearest letters on `join_pgp_576_partB` and `med_pgp_6502`. **Fix:** Added `fill_mask_holes()` in [layout.py](file:///c:/Users/Flervius/Dev/Rediscover/src/rediscover/ocr/layout.py).
2. **Coarse patch-grid masking cut words in half:** `segment_directional_blocks()` masked pixels at ~100px square patch granularity, leaving blocky parchment-colored cutouts through the middle of vertical lines (`join_pgp_576_partB` dropped from `tri_f1=0.170` raw to `0.145` with blocks). **Fix:** Implemented **`segment_orientation_layers()`** — uses a dense projection-profile (Radon) orientation field smoothed at region scale, then assigns every **ink connected component (glyph)** intact to one of 4 directional families (`h`, `dpos`, `v`, `dneg`), erasing only *other-direction* glyphs to the local background plate before leveling each layer to `0°`.
3. **180° orientation ambiguity on non-horizontal layers:** Leveled vertical/diagonal blocks have an inherent 0° vs 180° ambiguity. We verified that **Kraken mean CTC confidence** resolves 0° vs 180° accurately (upright reads score `0.07–0.19` higher mean confidence), matching the GT-better orientation on every substantive layer.

### B. Curved-line word-box reconstruction (`med_pgp_9121`, `med_pgp_3044`, `join_pgp_576_partB`)
We built a complete word-level flow-line pipeline in [flowlines.py](file:///c:/Users/Flervius/Dev/Rediscover/src/rediscover/ocr/flowlines.py):
1. Structure-tensor local orientation field → orientation-adaptive morphological closing → oriented word bounding boxes.
2. Mutual-nearest-neighbor word chaining along curved tangents + multi-round endpoint merging (`merge_chains`).
3. Continuous centreline curve resampling + `cv2.remap` ribbon unrolling → Kraken no-segmentation (`-s`) line recognition.

**Empirical verdict:**
- **Geometry works well** — visually, curved and diagonal margins on `med_pgp_9121` and `med_pgp_3044` unroll into clean straight horizontal ribbons.
- **On straight body text, Kraken's native baseline segmenter still beats custom ribbon extraction** (`med_pgp_3044`: `tri_f1=0.399` native vs `0.291` ribbons; `med_pgp_9121`: `0.236` vs `0.174`), because `hebrew_biblia` was trained on Kraken's own polygon-extracted line geometry.
- **Recommendation:** Use `reconstruct_flow()` specifically for **curved / wrapping non-horizontal chains** (marginalia) unioned with the native/layer pass, rather than replacing full-page segmentation on straight body lines.

### C. Contrast sweeps, local degradation & tiling (`med_pgp_6360`, `med_pgp_6938`, `med_pgp_6502`)
We swept 6 contrast transforms (`crop`, `red_clahe`, `retinex_log`, `gamma_ink_boost`, `sauvola_soft`, `dstretch_ghost_ink`, `blue_ghost_retinex`) both full-page and on overlapping `2×2`/`3×2` tiles:

| Folio | `crop` (`lex3` / `tri_f1`) | `local_sauvola` | `retinex_log` | `dstretch_ghost_ink` | Takeaway |
|---|---:|---:|---:|---:|---|
| **`med_pgp_6360`** (locally faded ketubba) | `lex3=13` (43 toks) | **`lex3=45` (272 toks)** | `lex3=35` | `lex3=34` | **Massive win (+246% attested words)** from `local_sauvola`! |
| **`med_pgp_6938`** (stained/torn ledger) | `lex3=32` (182 toks) | `lex3=30` | **`lex3=35`** (210 toks) | `lex3=24` | `retinex_log` + per-tile selection helps top faded half. |
| **`med_pgp_3044`** (clean contrast) | `tri_f1=0.399` | `tri_f1=0.398` | `tri_f1=0.375` | `tri_f1=0.303` | Heavy contrast hurts clean scans (`dstretch` drops F1 by -0.096). |
| **`med_pgp_9121`** (curved + stains) | `tri_f1=0.236` | **`tri_f1=0.244`** | `tri_f1=0.228` | `tri_f1=0.206` | `local_sauvola` is safe/beneficial; `dstretch` over-amplifies stains. |

**Why tiling alone wasn't a universal win:** Splitting multi-column/wide-line folios (`join_pgp_576_partB`) into a `3×2` grid slices horizontal lines in half (`tri_f1` dropped from `0.165` → `0.063`), whereas on `med_pgp_3044` (`2×2`) and `med_pgp_6938` (`2×2`), per-tile `lex3` selection slightly improved recall (`tri_f1` `0.399 → 0.408`). **Key rule:** Run full-page/layer `local_sauvola` + `crop_deskew` + `bg_div_L_clahe` + `bg_div_red_clahe` and select automatically via our validated **`lex3` corpus-lexicon scorer** in [lexicon.py](file:///c:/Users/Flervius/Dev/Rediscover/src/rediscover/ocr/lexicon.py) — it never picks noisy `dstretch` or horizontally mirrored garbage.

### D. Local VLM (`Gemma-4-26B` / `Qwen3.6-27B`) vs Kraken HTR
- **Cursive Hebrew / Judaeo-Arabic (`med_pgp_3044`, `join_pgp_576_partB`):** Local VLMs fail catastrophically (`tri_f1 = 0.016–0.041`, severe repetition loops like `כדכדכד...` or hallucinated lines). **Kraken HTR beats local VLMs by >10×.**
- **Arabic & Ottoman Turkish (`med_pgp_9994`):** Local VLMs shine! `Gemma-4-26B` and `Qwen3.6-27B` accurately read both the Ottoman/Arabic pharmacological recipe (`شاف كم كوز... نشادر زاج سوسن... لحصر البول...`) AND, when zone-cropped separately, almost every cell of the ruled abjad/jafr table (`١٤ عدد حروف / بسط رابع / ١٤٤١ / بسط خامس / ٩٩١ / ١٩٩٥ / ٢٠١١ / ١٧٨٣`).

---

## 2. Special & Bonus Folios Analysis

| Folio | Visual Diagnosis | Best Recovery Strategy & Result |
|---|---|---|
| **`join_pgp_577_partB`** (`Bodl. d 66/49`) | **Mirrored ink offset!** The faint Hebrew square script is horizontally mirror-reversed (blotted from a facing leaf). Raw Kraken yields **0 tokens**; raw unflipped VLM yields **0 tokens**. | Horizontal flip (`mirror=True`) + `local_sauvola` / `retinex_log` + projection-band line OCR recovers legible words (`גמו ויבא`, `הרה אמה`, `בני מקו`; VLM `Gemma-4-26B` flips from `0` → `tri_p=0.69` / `2` GT hits). Wired automatic mirror rescue into `run_best_preprocessed_ocr()`. |
| **`join_pgp_601_partA`** (`Bodl. e 74/57`) | **Catalog/side mismatch + Arabic strikethroughs.** PGPID 601's GT is a Hebrew elegy (on the *opposite* side/folio), whereas `folio_0001.jpg` is heavily crossed-out **Arabic-script** fiscal/medical notes ("doctor's handwriting"). | Routing to Arabic instead of Hebrew immediately yields legible Arabic (`Qwen3.6-27B`: `٥٧ / كامله ... الذى لصاحبه كل ما يسمع و يلازمه عسر الامساك ...`). `strikethrough_clean` doubles `Gemma-4-26B` `lex3` hits (`3 → 7`, recovering `السوس`). `arabic_tarima` + `sauvola` gets `lex3=12` vs `arabic_muharaf`'s `2`. |
| **`med_pgp_9994`** (`ENA 2643.14`) | **3-zone hybrid folio:** Top Ottoman Turkish/Arabic medical recipe, middle diagonal marginalia (`-47°` & `+31°`), bottom ruled abjad letter-count table. | Zone-cropping (`top` + `table`) with **`Gemma-4-26B`** recovers both the pharmacological recipe and the full numeric/abjad table cleanly (`conf=0.95`), while `segment_orientation_layers()` automatically isolates both diagonal recipes (`dneg -46.7°`, `dpos +30.5°`). |
| **`med_pgp_6938`** (`ENA NS 22.16`) | Two-column Judaeo-Arabic accounts ledger with central holes/tears, horizontal divider lines, and a 90° vertical bottom-right block. | `segment_orientation_layers()` isolates the vertical bottom-right block (`+87°`); `retinex_log` / `ft_e07 + sauvola` recovers `lex3=35` (vs `32` baseline). |
| **`med_pgp_6360`** (`Bodl. b 12/11`) | Wide horizontal Aramaic/Hebrew ketubba with severe center-folio ink washout. | `local_sauvola` jumps yield from **43 → 272 tokens** (**13 → 45** corpus-attested words, **3.46×**), recovering genuine ketubba phrases across the faded center. |

---

## 3. Domain Fine-Tuning (`hebrew_genizah_ft`)

Using the 105 local Hebrew/Judaeo-Arabic scans in `data/scans/` that had PGP transcriptions (strictly excluding all 9 evaluation PGPIDs), we auto-aligned 958 Kraken baseline polygons to human GT lines (normalized Levenshtein $\ge 0.50$) and fine-tuned `hebrew_biblia.mlmodel` with `ketos train` (`lr=1e-4`, batch size 8):

- **Validation character accuracy:** `75.3%` (epoch 0) → **`81.6%`** (epoch 9)
- **Validation word accuracy:** `36.5%` (epoch 0) → **`51.0%`** (epoch 9, **+14.5 pts**)
- **Installed model:** `/home/frohrweck/kraken-models/hebrew_genizah_ft.mlmodel` (16 MB)
- **Reproducible scaling script:** [finetune_kraken_genizah.py](file:///c:/Users/Flervius/Dev/Rediscover/scripts/finetune_kraken_genizah.py) — scaling from 105 scans (~958 lines) to 1,000+ PGP IIIF scans (~10k+ lines) is the highest-leverage next step to push exact word precision past 65–70%.

---

## 4. Code Changes Implemented & Verified

All changes are covered by unit tests (**23/23 passing** in `tests/test_ocr_layout_lab.py`, `tests/test_layout_stylometry_studio.py`, and `tests/test_scientific_rigor_and_ocr.py`):

1. [layout.py](file:///c:/Users/Flervius/Dev/Rediscover/src/rediscover/ocr/layout.py): Fixed `isolate_parchment_clean()` dark-ink holes via `fill_mask_holes()`; added `radon_orientation_field()`, `segment_orientation_layers()`, and `ocr_orientation_layers_kraken()`.
2. [flowlines.py](file:///c:/Users/Flervius/Dev/Rediscover/src/rediscover/ocr/flowlines.py): New word-box extraction, tangent chaining (`chain_words` / `merge_chains`), and curved-baseline ribbon unrolling (`reconstruct_flow`).
3. [lexicon.py](file:///c:/Users/Flervius/Dev/Rediscover/src/rediscover/ocr/lexicon.py): Corpus-derived PGP lexicon (`load_pgp_lexicon`, `lexicon_hits`, `lexical_page_score`) validated against GT ($\rho = 0.79\text{--}0.95$).
4. [preprocess.py](file:///c:/Users/Flervius/Dev/Rediscover/src/rediscover/ocr/preprocess.py): Added `local_sauvola` to `AUTO_CANDIDATE_RECIPES`, added `mirror=True` support and automatic mirror-offset rescue in `run_best_preprocessed_ocr()`, and upgraded variant selection to use `lexical_page_score`.
5. [kraken_wsl.py](file:///c:/Users/Flervius/Dev/Rediscover/src/rediscover/ocr/adapters/kraken_wsl.py) & [ocr_studio/router.py](file:///c:/Users/Flervius/Dev/Rediscover/src/rediscover/ocr_studio/router.py) & [index.html](file:///c:/Users/Flervius/Dev/Rediscover/src/rediscover/ocr_studio/static/index.html): Registered `hebrew_genizah_ft` (and exposed `arabic_tarima`), and switched OCR Studio's default Kraken multi-direction mode to `layout_method="layers"`.
6. [finetune_kraken_genizah.py](file:///c:/Users/Flervius/Dev/Rediscover/scripts/finetune_kraken_genizah.py): Standalone script to rebuild or scale the Genizah HTR fine-tune.
7. [test_ocr_layout_lab.py](file:///c:/Users/Flervius/Dev/Rediscover/tests/test_ocr_layout_lab.py): 6 new unit tests covering mask hole filling, glyph orientation layers, wavy word chaining, lexicon scoring, and mirror preprocessing.
