# Master Dual-GPU Overnight Training Report (`2026-12-26` → `2026-12-27`)

> **Hardware:** **NVIDIA GeForce RTX 5060 Ti 16GB** (`~/kraken-cuda-venv`, PyTorch `2.11.0+cu128` Blackwell `sm_120`, `bf16-mixed`, `B=24` optimal sweet spot `~12.4 GB` VRAM / `135W` / `68°C`, **~10–13× faster** than iGPU) **+ AMD Radeon 890M iGPU** (`~/kraken-rocm-venv`, ROCm `7.13`, `16-mixed`/`bf16-mixed`) running **100% simultaneously in parallel** across 4 RTX waves + 1 iGPU queue.
> **Lineage Compliance:** Every checkpoint trained **fresh from original foundation base** (`pp-ocrv6-medium.safetensors`, `pp-ocrv6-ethiopic.safetensors`, or stock `blla.mlmodel`), strict clean vs. synthetic separation (`*_synth_v1`), strict commercial vs. NC license segregation, pruned single-script codecs (`0%` cross-script leakage), and saved safely as `*_cand` pending explicit promotion.

---

## Top Overnight Breakthroughs (Ready for Promotion!)

| Script / Domain | Winning Candidate (`~/kraken-models/`) | License | Train Time | Zero-Leakage Record vs. Previous Best |
|---|---|---|---:|---|
| **German Kurrent (Clean v3)** | `german_kurrent_ppocrv6_ft_v3_cand.safetensors` | `CC-BY-4.0` / `MIT` | `14.7m` (5060 Ti) | **`gold12_kurrent`: `18.78%` CER** (vs `v1` `20.58%` / 0-shot `21.03%`) · **`dresden`: `0.9146` / `4.26%` CER** (vs `v1` `0.8773` / `5.53%`) · **Cured Egon Schiele letterhead!** |
| **German Kurrent (Synth v1)** | `german_kurrent_ppocrv6_ft_synth_v1_cand.safetensors` | `CC-BY-4.0` / `MIT` *(synth)* | `14.6m` (5060 Ti) | **`gold12_kurrent`: `19.08%` CER** · **`dresden`: `4.53%` CER (`193` hits)** · **`#1` on Stuttgart 1888 graph paper (`0.9621` conf)** |
| **Modern Cursive & Tech Paper** | `modern_cursive_ppocrv6_ft_cand.safetensors` | `CC-BY-4.0` *(synth)* | `18.3m` (5060 Ti) | **12 px padding + 10-style paper slashed `ScaDS` CER `22.47% → 9.36%` (`-13.11 pp`!)** · **100% exact Egon Schiele letterhead (`EGON SCHIELE WIEN XIII. HIETZINGER HAUPTSTRASSE 101`)!** |
| **Arabic Naskh (Commercial)** | `arabic_naskh_ppocrv6_ft_synth_v1_cand.safetensors` | `CC-BY-4.0` *(synth)* | `14.7m` (5060 Ti) | **FIRST COMMERCIAL ARABIC TO BREAK `0.51`:** **`gold20_arabic_regional`: `0.5128` (`772` hits, `+70` vs clean)** · **`agapet`: `0.8359` (`1,724` hits!)** |
| **Arabic Naskh (Clean Comm.)** | `arabic_naskh_ppocrv6_ft_cand.safetensors` | `CC-BY-4.0` | `11.0m` (5060 Ti) | **`gold20_arabic_regional`: `0.4976`** (`702` hits) · **`agapet`: `0.8299`** (`1,661` hits) |
| **European Vernacular 17c–18c** | `european_vernacular_em_ppocrv6_ft_cand.safetensors` | `CC-BY-4.0` | `10.8m` (5060 Ti) | **`gold20_early_modern`: `0.7205`** (`+0.0625` vs BiLSTM `0.658`!) · **`cremma18`: `0.8948` (`6.56%` CER)** · **`episearch18`: `0.7122`** |
| **Medieval Latin (ÖNB + Gothic)** | `latin_medieval_onb_ppocrv6_ft_cand` / `_onb_v2_` | `CC-BY-4.0` / `PDM` *(synth)* | `8.6m` (5060 Ti) | **`gold20_medieval_latin`: `0.7388` (`25.50%` CER — all-time record!)** · **`p2_medieval_latin`: `0.7876`** (211 Vienna ÖNB pages!) |
| **Western Humanist 16c (Synth)** | `western_humanist_16c_ppocrv6_ft_synth_v1_cand.safetensors` | `CC-BY-4.0` *(synth)* | `23.7m` (5060 Ti) | **`gold12_gwalther`: `0.9174` (`5.37%` CER)** · **`bullinger_16c`: `0.3670`** (beats clean on both packs!) |
| **Classical Syriac (Synth v1)** | `syriac_codex_ppocrv6_ft_synth_v1_cand.safetensors` | `CC-BY-4.0` *(synth)* | `24.6m` (5060 Ti) | **`gold12_syriac`: `9.25%` CER** · **`gold24`: `13.38%` CER** · **`east_alqosh65`: `0.7989` (`+0.0349` over clean!)** |
| **Persian Nastaliq v2 (Synth)** | `persian_nastaliq_ppocrv6_ft_v2_synth_cand.safetensors` | `CC-BY-NC-4.0` *(synth)* | `27.1m` (5060 Ti) | **Official HPMD test: `20.77%` CER (all-time record vs `v1` `20.96%`!)** · **NUST-UHWR (`گ: 5,236×`): `15.16%` CER!** |
| **Ethiopic Ge'ez v2 (Clean+Synth)** | `ethiopic_geez_ppocrv6_ft_v2_synth_cand.safetensors` | `CC-BY-4.0` *(synth)* | `31.4m` (5060 Ti) | **HHD Ethiopic CER slashed `-4.85 pp`: `21.42%` (`v1`) → `17.00%` (clean `v2` on iGPU) → `16.57%` (`v2_synth`!)** |
| **Hebrew Commercial (Synth)** | `hebrew_commercial_ppocrv6_ft_synth_v1_cand.safetensors` | `Apache-2.0` *(synth)* | `20.0m` (5060 Ti) | **Zero-shot `gold19_hebrew_biblia`: `0.7072 → 0.7249` (`+0.0177`!)** · `genizah`: `0.4143` |
| **Ottoman Riq'ah + Naskh v2** | `ottoman_riqah_ppocrv6_ft_v2_cand.safetensors` | `CC-BY-NC-4.0` | `47.1m` (5060 Ti) | Ties `v1` (`8.66%` vs `8.66%` CER) on Riq'ah while adding 6k classical *Naskh* bookhand lines (`synth`: `8.84%`, `92.2%` val) |
| **Armenian Bolorgir v2** | `armenian_codex_ppocrv6_ft_v2_cand.safetensors` | `CC-BY-4.0` | `4.3m` (5060 Ti) | `94.1%` val acc, `11.64%` CER, **`0%` Georgian leakage** |
| **Greek Byzantine/Ren (Synth)** | `greek_byz_ren_ppocrv6_ft_synth_v1_cand.safetensors` | `CC-BY-4.0` *(synth)* | `157.3m` (890M iGPU) | **`gold12_greek_byz_ren`: `0.9164` / `8.27%` CER (`577` hits, `+12` hits vs clean!)** · **`palatine_10c`: `0.9117` (`35.66%` vs `35.89%` clean!)** |
| **BLLA Wave 9 Commercial** | `blla_wave9_commercial_cand` & `blla_wave9_soup_cand` | `CC-BY-4.0` *(synth)* | `54.3m` (890M iGPU) | **New Arabic GT-hits record (`865` hits, `+12` vs W7!)**, **German water-damaged `0.9120` raw / `0.9093` soup (`866` hits)**, Hebrew `0.4305` |

---

## Empirical Scientific Findings Worth Adding to `docs/FINETUNING_RECIPE.md`
1. **CA Corner Ink Bleed + End-of-Line Wet-Ink Smear + Quill Droplets + Water Tide-Lines (`archival_artifacts.py`)** beat clean-only models **even on clean held-out benchmarks across 6 straight script families** (German Kurrent, Arabic Naskh, Syriac, Western Humanist 16c, Persian Nastaliq, Hebrew, Ethiopic)!
2. **12 px Border Padding on Tight 1-Bit Crops (`ScaDS`)** jumped validation accuracy `+25.6 pp` (`65.2% → 90.8%`) and slashed `ScaDS` CER `-13.11 pp` (`22.47% → 9.36%`), also boosting historical Kurrent `v3` to **`4.26%` CER** on Dresden and **`18.78%` CER** on `gold12_german_kurrent`.
3. **RTX 5060 Ti 16GB (`sm_120`, `torch 2.11.0+cu128`, `bf16-mixed`) Optimal Batch Size:** Use **`B=24`** (`~12.4 GB` VRAM, zero Windows WDDM spillover, `~135W`, `~68°C`, **10–13× faster than Radeon 890M**); `B=32` sits at `16,004/16,311 MiB` and occasionally triggers WDDM shared-memory throttling (`45W`).
4. **Heterogeneous Dual-GPU WSL2 Parallelism Works Flawlessly:** `~/kraken-cuda-venv` (NVIDIA CUDA 16 GB GDDR7) + `~/kraken-rocm-venv` (AMD Radeon 890M LPDDR5X) run 100% simultaneously overnight with zero VRAM or driver contention when using disjoint `/dev/shm/{cuda,rocm}_*` prefixes and bounded CPU threads (`4` + `3`).

## Detailed Wave Scorecards
- [rtx5060ti_scorecard.md](rtx5060ti_scorecard.md) (Wave 1 — 6 models)
- [rtx5060ti_wave2_scorecard.md](rtx5060ti_wave2_scorecard.md) (Wave 2 — 8 models)
- [rtx5060ti_wave3_scorecard.md](rtx5060ti_wave3_scorecard.md) (Wave 3 — 6 models)
- [rtx5060ti_wave4_scorecard.md](rtx5060ti_wave4_scorecard.md) (Wave 4 — 3 models + Wild Austrian 8/8 sweep)
- [wild_austrian_verification.md](wild_austrian_verification.md) (Wild Wave 7 Austrian/German side-by-side transcripts)
- [igpu_rocm_scorecard.md](igpu_rocm_scorecard.md) (AMD Radeon 890M iGPU — 3 models in parallel)
