# Overnight Commercial-Safe Retrains — Zero-Leakage A/B Scorecard

Every candidate was trained **fresh from its original foundation base** on 100% verified commercial-safe (`CC-BY-4.0` / `CC-BY-SA-4.0` / `Apache-2.0`) datasets.

## 1. Page-Level Multi-Script A/B Benchmarks (Fixed `stock_blla` Segmenter)

| Domain & Candidate (`License`) | Eval Pack | N | Base `tri_f1` | Old NC `tri_f1` | **New Comm `tri_f1`** | Δ vs Base | Δ vs NC | GT Hits (Base → NC → **Comm**) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **European Vernacular EM (French 17-18c)** (`CC-BY-4.0`) | `s13_eval_french_cremma18` | 8 | 0.9240 | 0.9058 | **0.9137** | -0.0103 | +0.0079 | 1023 → 945 → **985** |
| **Classical Syriac (Serto + Estrangelo)** (`CC-BY-4.0`) | `gold24_syriac_serto_estrangelo` | 24 | 0.6948 | 0.7775 | **0.7701** | +0.0753 | -0.0074 | 2622 → 3114 → **3006** |
| **Byzantine & Renaissance Greek (v2: +Palatine 10c)** (`CC-BY-SA-4.0`) | `gold12_greek_byz_ren` | 12 | 0.7063 | 0.9044 | **0.9071** | +0.2008 | +0.0027 | 437 → 641 → **643** |
| **Byzantine & Renaissance Greek (v2: +Palatine 10c)** (`CC-BY-SA-4.0`) | `s13_eval_greek_palatine_10c` | 8 | 0.7826 | 0.8973 | **0.8990** | +0.1164 | +0.0017 | 738 → 1054 → **1057** |
| **Arabic Bookhand / Maghrebi + Christian Arabic** (`CC-BY-4.0`) | `s13_eval_arabic_agapet` | 12 | 0.6674 | 0.7766 | **0.7714** | +0.1040 | -0.0052 | 840 → 1418 → **1330** |
| **Arabic Bookhand / Maghrebi + Christian Arabic** (`CC-BY-4.0`) | `gold20_arabic_regional` | 20 | 0.3494 | 0.4672 | **0.4705** | +0.1211 | +0.0033 | 354 → 848 → **972** |

## 2. Devanagari Line-Level Zero-Leakage Benchmarks (Raw CER %, Lower = Better)

| Model | License | `himalaya_val` CER (%) | Heidelberg Held-Out 2 Books (`287` lines) CER (%) |
|---|---|---:|---:|
| `sanskrit_devanagari_apache_ft.mlmodel` | `CC-BY-4.0` | 7.39% | 36.17% |
| **`sanskrit_devanagari_ccby_ft.mlmodel`** (promoted) | `CC-BY-4.0` | **7.01%** | **12.95%** |
| `sanskrit_devanagari_ft.mlmodel` | `CC-BY-NC-4.0` | 86.76% | 95.93% |
