# Wave 6 Master Zero-Leakage A/B Scorecard — Kraken 7 `PP-OCRv6` Specialist Fleet

- **Updated (UTC):** `2026-12-22T15:53:59.945684+00:00`
- **Hardware & Policy:** Uncontested Radeon 890M ROCm GPU (`16-mixed`, `TORCH_COMPILE_DISABLE=1`, `AOTriton` training / non-AOTriton `4.19s/p` inference), single-script pre-pruned codecs, fresh from original `pp-ocrv6-medium.safetensors` (or `pp-ocrv6-ethiopic.safetensors`), clean vs. synthetic strictly separated.

## Summary Matrix
| Tier | Domain / Model | License | Train Min | Key Zero-Leakage A/B Result | Status |
|---|---|---|---:|---|---|
| **Tier 2A** | **`armenian_codex_ppocrv6_ft.safetensors`** | `CC-BY-NC-4.0` | `52` | Nomikos N=313: 0-shot `57.69%` (`1,298` Georgian leak) / BiLSTM `8.33%` → **`7.77%` CER (`122/313` exact, `0` Georgian leak!)** | **PROMOTED** |
| **Tier 1A** | **`greek_papyrus_ppocrv6_ft`** | `CC-BY-NC-4.0` | `143.7` | `p2`: Greedy 0.5595 (`38.27%` CER, `7` hits) / Beam 0.5912 · `helldate`: 0.2633 (vs BiLSTM v3 `0.4849` / `0.2414`) | **PROMOTED** |
| **Tier 1A-Synth** | **`greek_papyrus_ppocrv6_ft_synth_v1`** | `CC-BY-NC-4.0` | `119.52` | `p2`: Greedy 0.5390 (`42.60%` CER, `5` hits) / Beam 0.5634 · `helldate`: 0.2628 | **INSTALLED_SEPARATE** |
| **Tier 1C** | **`hebrew_print_apache_ppocrv6_ft`** | `Apache-2.0` | `121.34` | CC0 Test N=300: 0-shot `0.36%` / BiblIA `7.34%` → **`0.73%` CER** (`223/300` exact) · 0-shot BiblIA19 `0.6952` | **HELD** |
| **Tier 1B** | **`hebrew_genizah_ppocrv6_ft`** | `CC-BY-NC-4.0` | `190.0` | `gold20`: Greedy 0.4719 (`56.14%` skel, `1270` hits) / Beam **0.5136** (`1617` hits; vs 0-shot `0.4979` & BiLSTM+Beam `0.509`) · `held`: 0.3289 · `tricky`: 0.3196 | **PROMOTED** |
| **Tier 1B-Synth** | **`hebrew_genizah_ppocrv6_ft_synth_v1`** | `CC-BY-NC-4.0` | `262.52` | `gold20`: Greedy 0.4735 (`1248` hits) / Beam 0.5140 · `tricky`: 0.3242 | **INSTALLED_SEPARATE** |
| **Tier 1D** | **`arabic_documentary_ppocrv6_ft`** | `CC-BY-NC-SA-4.0` | `189.69` | PGP-OOD10: BiLSTM `0.2499` / 0-shot `0.1825` → Greedy **0.2759** / Beam **0.3005** · Full20 `0.5403` / `0.5625` | **PROMOTED** |
| **Tier 2B** | **`syriac_codex_ppocrv6_ft`** | `CC-BY-4.0` | `123.14` | `gold24`: BiLSTM `0.7776` / 0-shot `0.7871` → **`0.7701`** (`30.52%` CER) · `alqosh65`: `0.7382` | **HELD** |
| **Tier 2C** | **`german_kurrent_ppocrv6_ft`** | `CC-BY-4.0` | `106.16` | `gold12`: BiLSTM `0.6300` / 0-shot `0.7039` → **`0.7144`** (`18.77%` CER) · `dresden`: `0.8788` | **PROMOTED** |
| **Tier 2D** | **`ethiopic_geez_ppocrv6_ft`** | `CC-BY-4.0` | `120.25` | `18th`: Base `41.26%` / BiLSTM `22.13%` → **`24.78%`** · `rand`: BiLSTM `18.29%` → **`20.29%`** | **HELD** |
| **Tier 3A-Apache** | **`sanskrit_devanagari_apache_ppocrv6_ft`** | `Apache-2.0` | `119.23` | Himalaya N=250: **`20.58%` CER** (`16/250` exact, vs BiLSTM `5.43%`) · 0-shot M00635 `60.20%` | **INSTALLED_EVAL** |
| **Tier 3A-Pothi** | **`sanskrit_devanagari_pothi_ppocrv6_ft`** | `CC-BY-NC-4.0` | `157.79` | `M00635`: **`79.80%`** (vs BiLSTM `9.37%`) · `multi_ms`: **`80.59%`** (vs BiLSTM `11.09%`) | **INSTALLED_EVAL** |
| **Tier 3B** | **📌 `coptic_codex_ft`** *(Pinned)* | Institutional NC / Commercial Scriptorium path | — | Prod 1D-BiLSTM `v1` (`14.33%` raw / `7.42%` skel CER) kept live until Coptic corpus scales to `3k–6k` image-bearing lines | **PINNED** |
