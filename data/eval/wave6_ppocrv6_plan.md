# Wave 6 Plan — Kraken 7 `PP-OCRv6` (2D-Attention) Specialist Fine-Tuning & Integration

- **Created:** `2026-12-21`
- **Triggering Result:** Wave 5 Architecture A/B (`data/eval/wave5_architecture_ab.md`) proved that **Kraken 7 `PP-OCRv6 Medium`** (`61 MB`, `~15.92M` params, `HGNet + SVTR` 2D-attention, **Apache-2.0**, Zenodo `21788410`) is a decisive architectural leap over `~4M` 1D-BiLSTM `.mlmodel` networks on hard cursive/papyrus hands — scoring **`tri_f1 = 0.4979` (`+0.0733`, `1.41×` GT hits)** zero-shot on `gold20_genizah_hebrew` and **`40.99%` CER (#1 overall, `7.5×` GT hits)** zero-shot on `p2_greek_papyri_byz`, while unadapted `Qwen3-VL-8B` line-crop rescue regressed both packs at `6–19×` slower latency.
- **Universal Base Advantage:** `pp-ocrv6-medium.safetensors` (`Apache-2.0`) covers **8 of our 10 script families** natively in its `1,622`-class multilingual codec and supports `--arch ppocrv6 -i pp-ocrv6-medium.safetensors --resize new` in Kraken 7.3 (`~/kraken-rocm-venv`), allowing us to:
  1. **Prune unrelated scripts per specialist** (`--resize new`), eliminating cross-script leakage (e.g., Armenian→Georgian) and shrinking the CTC head from `1,622` classes to `40–180` script-specific classes for faster, cleaner beam decoding.
  2. **Transfer-learn the 2D-attention visual backbone** (`HGNet + SVTR`) onto the 2 missing scripts (**Sanskrit/Devanagari** and, once more data is gathered, **Coptic**).
  3. **Unlock clean `Apache-2.0` / `CC-BY-4.0` commercial-safe licensing** for scripts previously constrained by `CC-BY-NC-SA` `.mlmodel` bases (notably Medieval Hebrew codices!).

---

## Phase 0 — Mandatory Pre-Flight, Zero-Leakage Overlap Audit & Runtime Wiring

Before launching multi-hour training runs, complete all four Phase 0 gates:

### 0.1 Zenodo `21788410` Pretraining Overlap Audit *(Zero-Leakage Guardrail)*
Our live inspection of Zenodo `21788410` revealed that `pp-ocrv6-medium.safetensors` was pretrained on several public corpora that overlap with older Rediscover eval packs (plus undisclosed private sets):

| Script / Frozen Eval Pack | Confirmed / Suspected in Zenodo `21788410` Pretraining | Required Zero-Leakage Action Before Promotion |
|---|---|---|
| **Greek Papyri** (`p2_greek_papyri_byz`, `helldate_test`) | **CLEAN** — `21788410` trained only on Byzantine codices (`EPARCHOS`, `Stavronikita`, `HPGTR`, `HTR_CPgr23`) + 11 private Greek sets; no Zenon/Hell-Date papyri listed. | Safe primary zero-leakage benchmark immediately! |
| **Hebrew / Genizah** (`gold20_genizah_hebrew`, `gold19_hebrew_biblia_codex`) | **AUDIT NEEDED** — `21788410` lists `2025-hebrew` + **2 private Hebrew datasets** (+ 7 private Yiddish). Cannot rule out partial overlap with `PGP` or `BiblIA`. | Build a strictly fresh **OOD Genizah / Hebrew blind eval pack** (10–20 newly aligned / never-published `Ktiv`/NLI or freshly transcribed Wellcome/CUDL leaves) and report **both** `gold20` and `ood_hebrew` side by side. |
| **Arabic** (`gold20_arabic_regional`, `s13_eval_arabic_agapet`) | **PARTIAL OVERLAP** — `21788410` explicitly includes `Muharaf`, `RASAM`, `TariMa`, `Agapet`, `OpenITI`, `iskandar`. Does **NOT** list `PGP` documentary petitions or `LMU APD` Arabic papyri. | Evaluate on **PGP-only** subset of `gold20_arabic_regional` + a fresh **`ood_arabic_apd_papyri`** held-out pack (Vienna/Heidelberg Arabic papyri) so RASAM/Agapet pretraining cannot inflate scores. |
| **Latin / German / Vernacular** (`gwalther`, `kanzlei`, `kurrent`, `early_modern`) | **HIGH OVERLAP** — `21788410` includes `Bullinger/Gwalther`, `koenigsfelden`, `EpiSearch`, `Dresdner Hofdiarium`, `mkn-kurrent-gt`, `CREMMA`. | Create a fresh **blind OOD European pack** (e.g., St. Gallen *Receptaria*, Cambridge *Curious Cures*, Prize Papers) before promoting any Latin/German `PP-OCRv6` specialist over 1D-BiLSTM. |
| **Syriac / Armenian / Ethiopic / Sanskrit** | Syriac (`18157525`, Vienna + 2 private); **Armenian & Ge'ez were synthetic-only** in `medium`; **Devanagari & Coptic = 0 real training lines**. | Audit Syriac `gold24` vs `18157525`; Armenian, Ethiopic `HHD`, Sanskrit, and Coptic are cleanly OOD. |

### 0.2 Radeon 890M ROCm GPU `PP-OCRv6` Training & Inference Smoke Test
- Because `PP-OCRv6` is a **pure 2D-Conv + non-recurrent 2D-attention (`HGNet + SVTR`)** architecture with **zero sequential 1D LSTM bottlenecks**, it is ideally suited to our **AMD Radeon 890M (`gfx1150`, `78.5 GB` unified memory)** via `~/kraken-rocm-venv` (`kraken 7.3`, `torch 2.9.1+rocm7.13.0rc2`):
  ```bash
  export HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 MIOPEN_FIND_MODE=FAST
  ~/kraken-rocm-venv/bin/ketos -d cuda:0 --precision bf16-mixed --workers 2 --threads 4 \
    train --arch ppocrv6 \
    -i ~/kraken-models/pp-ocrv6-medium.safetensors \
    --resize new \
    -u NFD \
    -B 16 --accumulate-grad-batches 2 \
    -r 2e-4 --schedule cosine --warmup 200 \
    --epochs 12 -F 1.0 \
    -f binary -t /dev/shm/<run>/train_manifest.txt -e /dev/shm/<run>/val_manifest.txt \
    -o /dev/shm/<run>/model
  ```
- **Calibrate in a 1-epoch smoke run first (`scripts/bench_wave6_ppocrv6_rocm.py`):**
  1. Compare `bf16-mixed` ROCm GPU vs CPU `lines/s` and confirm zero Chrome Remote Desktop lag.
  2. Test batch sizes `B=8, 16, 32` and verify MIOpen kernel caching (`MIOPEN_FIND_MODE=FAST`).
  3. Confirm Unicode normalization consistency (`-u NFD` during training vs NFC scoring in `score_prediction_vs_gt`).
  4. Verify `--resize new` preserves pretrained backbone weights (`HGNet` + `SVTR` neck) while cleanly re-initializing/slicing only the CTC head.

### 0.3 `.safetensors` CTC Beam + Entropy + Coherence Gate Wiring
- Currently, warm CTC Beam decoding (`ctc_beam.py`) and `compute_ctc_entropy()` extract raw logits from legacy `.mlmodel` `TorchVGSLModel` networks; `.safetensors` `PPOCRv6Model` runs greedy decoding only.
- **Deliverable:** Extend `scripts/kraken_daemon_worker.py` so `PPOCRv6Model` exposes its `(T, C)` CTC log-probabilities + codec to `ctc_prefix_beam_search()` and `compute_ctc_entropy()` — unlocking the full **`PP-OCRv6` + Lexicon/Bigram CTC Beam + Coherence Gate** stack (and test with a dedicated unit/integration test in `tests/`).

### 0.4 Optional ROCm GPU Inference Slot for `PP-OCRv6`
- CPU `PP-OCRv6` runs at `~9.8–11.5 s/page` (`~2×` slower than 1D-BiLSTM's `5–6 s/page`).
- Benchmark `PPOCRv6Model` forward inference on Radeon 890M ROCm (`seg_device="cuda:0"`, `rec_device="cuda:0"` opt-in via `REDISCOVER_KRAKEN_REC_DEVICE=cuda:0`; strictly **`cpu` default** so busy GPU sessions stay untouched). Target: `1.5–3.0 s/page` end-to-end!

---

## Prioritized Wave 6 Training Queue (All 10 Scripts)

Strict lineage rules remain unchanged (`SKILL.md` §2):
- **Fresh from original `pp-ocrv6-medium.safetensors` (or `pp-ocrv6-ethiopic.safetensors`)** — never chain fine-tunes!
- **Separate Clean vs. Synthetic checkpoints:** `<domain>_ppocrv6_ft.safetensors` (100% human GT) vs `<domain>_ppocrv6_ft_synth_v1.safetensors` (`~75%` clean + `~25%` Phase 5.3e curriculum synthetic, `synthetic_augmented: True`).
- **Keep legacy 1D-BiLSTM `.mlmodel` specialists** (`58 lines/s` CPU) intact as fast CPU bookhand anchors; promote `PP-OCRv6` only where zero-leakage A/B wins decisively!

### Tier 1 — Highest-ROI Hard Cursive & Papyrus Breakthroughs *(Run First)*

| Order | Target Model (`*.safetensors`) | Base & Codec Strategy | Training Data & License Track | Zero-Leakage Eval Target & Promotion Gate |
|---|---|---|---|---|
| **1A** | **`greek_papyrus_ppocrv6_ft`** *(Clean + Synth)* | `pp-ocrv6-medium` (`--resize new`, Greek polytonic + papyrus symbols) | `4,953` lines (`Zenon ×2 + Hell-Date 78 + ICDAR23 149`) → **`CC-BY-NC-4.0`** (`rediscover-models-nc`) | Must beat `greek_papyrus_ft_synth_v4` (`0.4923` F1 / `42.25%` CER) on `p2_greek_papyri_byz` AND beat `0.2467` on `helldate_test`. Stretch goal: **`<32%` CER**! |
| **1B** | **`hebrew_genizah_ppocrv6_ft`** *(Clean + Synth)* | `pp-ocrv6-medium` (`--resize new`, Hebrew + Judaeo-Arabic diacritics) | `20,899` clean PGP Genizah lines (+ `7,097` Phase 5.3e synth) → **`CC-BY-NC-SA-4.0`** (`rediscover-hebrew-genizah-nc`) | Must beat 0-shot `pp-ocrv6-medium` (`0.4979`) AND 1D-BiLSTM+Beam (`0.509`) on `gold20_genizah_hebrew` + win on fresh **OOD Genizah blind pack**. |
| **1C** | **`hebrew_codex_apache_ppocrv6_ft`** *(Commercial-Safe!)* | **`pp-ocrv6-medium` (`Apache-2.0`, `--resize new`)** | Open commercial-safe Hebrew codices ONLY (`Sofer Mahir` / `Tikkoun Sofrim` / public-domain `Ktiv` IIIF — **zero `BiblIA` NC data!**) → **`Apache-2.0` / `CC-BY-4.0`** (`rediscover-models`) | Unlocks Rediscover's **first 100% commercial-safe Medieval Hebrew specialist**! Gate on `gold19_hebrew_biblia_codex` (zero-shot) + OOD codex pack. |
| **1D** | **`arabic_documentary_ppocrv6_ft`** *(Clean + Synth)* | `pp-ocrv6-medium` (`--resize new`, Arabic + Persian/Ottoman letters) | `20,019` PGP + RASAM + Muharaf + Agapet (+ new `LMU APD` early Arabic papyri) → **`CC-BY-4.0`** (`rediscover-models`) | Must beat `arabic_documentary_ft_synth_v3` (`0.476` raw / `0.537` beam) on PGP-only `gold20_arabic_regional` AND fresh **OOD APD Arabic papyri**. |

### Tier 2 — Specialist Upgrades, Cross-Script Leak Fixes & Hard 17c–19c Cursive

| Order | Target Model (`*.safetensors`) | Base & Codec Strategy | Training Data & License Track | Zero-Leakage Eval Target & Promotion Gate |
|---|---|---|---|---|
| **2A** | **`armenian_codex_ppocrv6_ft`** *(Clean + Synth)* | `pp-ocrv6-medium` (`--resize new`, **Armenian only — prunes Georgian!**) | `1,704` Nomikos lines (`BnF Arm. 172` + `UCLA MS 72`, **`acc=1–2`** small-dataset rule!) → **`CC-BY-NC-4.0`** | Must beat `armenian_codex_ft` (`8.09%` CER) on `Nomikos` test AND maintain **`0%` Georgian leakage** on unseen Vatican `Borg.arm.1`. |
| **2B** | **`syriac_codex_ppocrv6_ft`** *(Clean + Synth)* | `pp-ocrv6-medium` (`--resize new`, Syriac Serto/Estrangelo/East) | `8,786` gold PAGE-XML lines (`Serto + Estrangelo + Alqosh 65`) → **`CC-BY-4.0`** | Must beat `syriac_codex_ft_synth_v2` (`0.774` `gold24`, `0.859` `Alqosh 65`) with verified non-overlap against `zenodo.18157525`. |
| **2C** | **`german_kurrent_ppocrv6_ft`** *(Clean + Synth)* | `pp-ocrv6-medium` (`--resize new`, German/Latin Kurrent) | `7,407` Basel + Dresden 1673 + Swiss 1848–1903 (+ Zenodo 19c Kurrent `9.3k`) → **`CC-BY-4.0`** | Fixes `21788410`'s mixed conventions; gate on fresh non-`21788410` 19c Kurrent letters + `gold12_german_kurrent` (`<20%` CER target). |
| **2D** | **`ethiopic_geez_ppocrv6_ft`** *(Clean + Synth)* | **`pp-ocrv6-ethiopic.safetensors`** (`22757232`, `Apache-2.0`, `--resize union`) | Blend `15,000` `HHD-Ethiopic` (B&W + parchment) with `22757232` color codex lines → **`CC-BY-4.0`** | Single unified Ethiopic `PP-OCRv6` beating `ethiopic_geez_ft_synth_v2` (`22.56%`/`17.16%` CER on HHD) while preserving `Vat.et.30` color codex quality. |

### Tier 3 — Backbone Transfer (Non-Pretrained Scripts) & Pinned Expansion

| Order | Target Model (`*.safetensors`) | Base & Codec Strategy | Training Data & License Track | Zero-Leakage Eval Target & Promotion Gate |
|---|---|---|---|---|
| **3A** | **`sanskrit_devanagari_apache_ppocrv6_ft`** *(Commercial-Safe)* + **`sanskrit_devanagari_pothi_ppocrv6_ft`** *(NC)* | `pp-ocrv6-medium` (`--resize new`, fresh Devanagari head over `HGNet+SVTR` backbone!) | Track 1: `4,437` QC `himalaya-ai` + open Cambridge CUDL Sanskrit pothīs (**`Apache-2.0`**).<br>Track 2: `11,001` `eGangotri` pothī lines (**`CC-BY-NC-4.0`**). | Track 1: beat `4.77%` CER (`himalaya`) + unlock commercial pothī reading.<br>Track 2: beat `9.37%` / `11.09%` CER (`M00635` / `test_multi_ms`). |
| **3B** | **📌 PINNED — `coptic_codex_ft` (1D-BiLSTM & `PP-OCRv6`)** | **HOLD until corpus reaches `3,000–6,000` image-bearing lines** *(current `SCAM-A` has only `943` train lines!)* | 1. **Commercial-Safe Path (`CC-BY-4.0`):** Align **`Coptic Scriptorium`** (`CC-BY-4.0`) with open IIIF codices (**Morgan Hamuli**, **UMich / Duke**, **British Library PDM**, **Bodleian `CC-BY-4.0`**).<br>2. **NC Research Path:** Acquire **`SCAM-B` Napoli images** (`1,795` local CVAT annotations ready!) + **DigiVatLib Bohairic** (`Vat.copt.1/9/57/66`). | Keep prod `coptic_codex_ft` v1 (`14.33%` raw / `7.42%` skel CER) live until expanded corpus is staged. Enforce `--accumulate-grad-batches 1–2` on small corpora and run clean A/B comparing `greek_minuscule` 1D-BiLSTM vs `pp-ocrv6-medium --resize new`. |
| **3C** | **Optional Bookhands & New Paleographic Specialists** | `pp-ocrv6-medium` (`--resize new`) | Only pursue **Persian *Nastaʿlīq*** (`Wellcome Persian` + `Qalamos`), **Ottoman *Riqʿa***, and **Greek Uncial** where 1D-BiLSTM has no specialist yet. Keep fast 1D-BiLSTM (`4–7%` CER) as default for clean Latin/Greek/German bookhands (`western_early_modern_ft`, `greek_byz_ren_ft`, `german_kanzlei_ft`). | Promote only if OOD A/B beats existing specialists at acceptable latency. |

---

## Execution Hygiene & Promotion Checklist

1. **Zero-Leakage Discipline:** Every dataset goes through `rediscover htr-preflight` + `scripts/section13_sort_and_quarantine.py` + Zenodo `21788410` overlap check before training.
2. **Hardware Safety (`AGENTS.md`):** Run `PP-OCRv6` training on Radeon 890M ROCm GPU (`~/kraken-rocm-venv`, `--workers 2 --threads 4`) with `.arrow` shards staged in `/dev/shm` and `trap 'rm -rf ...' EXIT` cleanup; never touch running `:8088` / `:8089` / `:8090` / Lemonade servers.
3. **License Segregation on Hugging Face:**
   - Commercial-safe (`Apache-2.0` / `CC-BY-4.0` / `CC-BY-SA-4.0`) → `frohrweck/rediscover-models`
   - NC multi-script (`CC-BY-NC-4.0`) → `frohrweck/rediscover-models-nc`
   - NC-SA Hebrew (`CC-BY-NC-SA-4.0`) → `frohrweck/rediscover-hebrew-genizah-nc`
4. **Provenance & Upgrade Index:** Register every promoted `.safetensors` checkpoint in `KRAKEN_MODELS` + `KRAKEN_MODEL_VERSIONS` (`kraken_wsl.py`), refresh `scripts/build_ocr_provenance_registry.py`, update `scripts/setup_reproduce.py`, and run full OCR `pytest` before committing/uploading.
