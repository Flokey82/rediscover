# Lemonade LLM/VLM Benchmark: Qwen4-35B-A3B vs Gemma-4-26B-A4B-MTP vs Gemma-4-31B-MTP
- **Generated:** `2026-12-05T20:28:04.114379+00:00`

## Executive Summary
| Model | Dossier Acc / Schema / Trap | Protocol Pass | Vision OCR `tri_f1` / `skel_CER` / `GT hits` | Text Decode `tok/s` | Text TTFT | Vision `s/page` | `disable_thinking` Clean? |
|---|---|---|---|---:|---:|---:|---|
| `Qwen4-35B-A3B-GGUF-UD-Q4_K_XL` | **5/6** acc · 6/6 schema · trap=PASS | **2/2** | **0.488** / 39.5% / **138** | **12.5** | 1.36s | 50.25s | YES (0 think chars) |
| `Gemma-4-26B-A4B-it-MTP-GGUF` | **4/6** acc · 6/6 schema · trap=PASS | **2/2** | **0.530** / 41.5% / **128** | **17.7** | 1.15s | 33.21s | YES (0 think chars) |
| `Gemma-4-31B-it-MTP-GGUF` | **4/6** acc · 6/6 schema · trap=PASS | **2/2** | **0.513** / 36.2% / **126** | **6.5** | 3.0s | 80.82s | YES (0 think chars) |

## Suite C Per-Manuscript Vision OCR Breakdown (`tri_f1` / `skel_CER` / `GT hits` / `s`)
| Folio (Script) | `Qwen4-35B-A3B-GGUF-UD-Q4_K_XL` | `Gemma-4-26B-A4B-it-MTP-GGUF` | `Gemma-4-31B-it-MTP-GGUF` |
|---|---|---|---|
| `pgp_1258` (arabic) | **0.575** / 34.7% / 16w (23.66s) | **0.486** / 40.4% / 14w (16.36s) | **0.501** / 35.1% / 16w (44.69s) |
| `rasam_BULAC_MS_ARA_1926_0157` (arabic) | **0.505** / 29.6% / 13w (29.2s) | **0.738** / 15.0% / 18w (20.03s) | **0.712** / 17.7% / 17w (49.89s) |
| `pgp_694` (hebrew) | **0.000** / 100.0% / 0w (121.47s) | **0.007** / 86.5% / 0w (67.14s) | **0.003** / 77.5% / 0w (92.33s) |
| `gold12_greek_byz_ren_00_greek_eparchos_16c_6791_18_` (greek) | **0.565** / 31.2% / 29w (58.45s) | **0.503** / 36.5% / 22w (48.0s) | **0.479** / 33.1% / 20w (148.81s) |
| `gold12_western_em_gwalther_00_em_gwalther_16c_humanist_1111764` (european) | **0.660** / 22.7% / 76w (51.58s) | **0.652** / 18.8% / 67w (38.81s) | **0.674** / 18.4% / 65w (124.31s) |
| `gold12_german_kurrent_HGB_1_024_100_1` (european) | **0.624** / 18.8% / 4w (17.15s) | **0.797** / 51.8% / 7w (8.94s) | **0.712** / 35.3% / 8w (24.91s) |
