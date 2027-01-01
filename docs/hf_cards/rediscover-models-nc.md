---
license: cc-by-nc-sa-4.0
tags:
  - ocr
  - htr
  - kraken
  - historical-manuscripts
  - paleography
  - non-commercial
library_name: kraken
---

# Rediscover Models — Non-Commercial Research Specialists

Non-commercial research HTR/OCR models for **[Rediscover](https://github.com/Flokey82/rediscover)** (source code: `Apache-2.0`).

> **Why Separate?** Every checkpoint here uses at least one upstream dataset, base model, or holding-library image collection carrying Non-Commercial (`NC`), `CC-BY-NC-SA`, or institutional non-commercial image terms (e.g., Muharaf PageXML `CC-BY-NC-SA-4.0`, BnF Gallica, DigiVatLib, Internet Culturale, CUDL/JTS). Keeping them in this repository guarantees that [`frohrweck/rediscover-models`](https://huggingface.co/frohrweck/rediscover-models) stays 100% commercial-compatible. Cairo Genizah & BiblIA Hebrew models live in [`frohrweck/rediscover-hebrew-genizah-nc`](https://huggingface.co/frohrweck/rediscover-hebrew-genizah-nc).

---

## Per-Model Provenance & License Table

| File (`kraken/`) | Architecture | Base Weights & License | Training Datasets & Publisher Licenses | Effective License |
|---|---|---|---|---|
| `arabic_documentary_ft.mlmodel` (+ `_synth_v3`) | 1D-BiLSTM | `Muharaf` base (Zenodo `14295489`, `CC-BY-4.0`) | Muharaf Standard PageXML (Zenodo `21453896`, **`CC-BY-NC-SA-4.0`**) + RASAM (`Apache-2.0`) + Agapet (`CC-BY-4.0`) + PGP Arabic (CUDL/JTS IIIF `CC-BY-NC`) | **`CC-BY-NC-SA-4.0`** |
| `arabic_documentary_ppocrv6_ft.safetensors` (+ **`_synth_v1`**) | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (`Apache-2.0`) | Clean v1 (`PGP-OOD10` `0.2759` / `0.3005` Beam; Full20 `0.5625`). **Wave 12 `_synth_v1`** (`Muharaf + RASAM ×2 + PGP ×2 + Agapet/HAAM + RTL woven-papyrus & archival realism v2 synth`) sets **ALL-TIME records across ALL 3 Arabic benchmarks**: `gold20_arabic_regional` **`0.5818`** (`46.68%` CER), `s13_eval_arabic_agapet` **`0.8671`** (`15.53%` CER), and **FIRST SUB-25% on unseen British Library `RASM 2019` Arabic Science (`24.98%` nodia CER, `4.7%` exact!)** | **`CC-BY-NC-SA-4.0`** |
| `blla_archival_ft.mlmodel` & `blla_wave4_archival.mlmodel` | 2D-Conv BLLA | Stock Kraken `blla.mlmodel` (`Apache-2.0`) | Multi-script gold PAGE-XML (incl. Muharaf PageXML `CC-BY-NC-SA-4.0`) + Wave 4 synthetic archival layouts | **`CC-BY-NC-SA-4.0`** |
| `greek_papyrus_ft_v3_nc.mlmodel` (+ `_synth_v4`) | 1D-BiLSTM | PTA `greek_minuscule` (Zenodo `15838142`, **`CC-BY-SA-4.0`**) | Zenon Papyri (`CC-BY-4.0`) + Hell-Date (`CC-BY-NC-4.0`) + ICDAR 2023 Homer Papyri (mixed institutional) | **`CC-BY-NC-SA-4.0`** |
| `greek_papyrus_ppocrv6_ft.safetensors` (+ `_synth_v1`, **`_synth_v2`**) | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (`Apache-2.0`) | Clean v1 (`p2` `0.5595` / `0.5912` Beam, `38.27%` CER; no PTA base → no `SA`). **Wave 12 `_synth_v2`** (`Zenon ×6 + Hell-Date + ICDAR23 + 1,872 woven-brown-papyrus synth lines`) sets a **NEW ALL-TIME RECORD on `p2_greek_papyri_byz`: `0.5952` (`+0.0357` vs v1; `P.Cair.Zen.III.59376` `26.65%` CER, `II.59263r` `28.34%` CER)** & `helldate` `0.2923`! | **`CC-BY-NC-4.0`** |
| `greek_byz_ren_ft.mlmodel` (+ `_synth_v2`) | 1D-BiLSTM | PTA `greek_minuscule` (`CC-BY-SA-4.0`) | Palatine 10c + EPARCHOS + Stavronikita 53/114/79 (`CC-BY-4.0`) + Nomikos BnF Grec 1360 (`CC-BY-4.0` XML, **Gallica NC images**) | **`CC-BY-NC-SA-4.0`** |
| `german_kanzlei_ppocrv6_ft.safetensors` | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (`Apache-2.0`) | BBAW + ICFHR 2016 + Dresden 1665 (`CC-BY-4.0`) + Bullinger 16c (`CC-BY-SA-4.0`) + StABS Ratsbuch 16c (Zenodo `5153263`, **`CC-BY-NC-SA-4.0`**; crushes `ICFHR 2016` `0.8017` vs `0.5975` 0-shot, BBAW `0.9214`, `#1` on 5/5 Wave 7 Heidelberg/Wellcome 16c folios!) | **`CC-BY-NC-SA-4.0`** |
| `syriac_codex_ft.mlmodel` (+ `_synth_v2`) | 1D-BiLSTM | `Sophro Mhiro` (Zenodo `17406773`, `CC-BY-4.0`) | ÖNB Cod. Syr. 1 + St. Mark's 36 (`CC-BY-4.0`) + Nomikos Alqosh 65 (`CC-BY-4.0` XML, **holding-collection image terms**) | **`CC-BY-NC-4.0`** |
| `syriac_codex_ppocrv6_ft.safetensors` (+ `_synth_v1`) | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (`Apache-2.0`) | Wave 9 v2 on ÖNB Cod. Syr. 1 + St. Mark's 36 (`CC-BY-4.0`) + Nomikos Alqosh 65 `×6` (**holding-collection NC image terms**): Clean `g12` `0.9115` / `g24` `0.8716`; `_synth_v1` `g12` **`9.25%` CER**, `g24` **`13.38%` CER**, `east_alqosh65` **`0.7989` (`+0.0349` over clean!)** | **`CC-BY-NC-4.0`** |
| `european_vernacular_em_ft.mlmodel` (+ `_synth_v2`) | 1D-BiLSTM | `McCATMuS V1` (`CC-BY-4.0`) | CREMMA-17/18 (`CC-BY-4.0`) + EpiSearch Italian (`CC-BY-SA-4.0` XML, **Internet Culturale `CC-BY-NC-SA-3.0` images**) | **`CC-BY-NC-SA-4.0`** |
| `european_vernacular_em_ppocrv6_ft.safetensors` (+ `_synth_v1`) | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (`Apache-2.0`) | CREMMA-17/18 (`CC-BY-4.0`) + EpiSearch 18c Italian `×4` (**Internet Culturale `CC-BY-NC-SA-3.0` images**): **`gold20_early_modern` `0.7205`** (`+0.0625` vs BiLSTM), `cremma18` **`6.51%` CER** (synth), `episearch18` `0.7122` | **`CC-BY-NC-SA-4.0`** |
| `italian_baroque_avvisi_lam_nc_v1.safetensors` *(Wave 12 Italian Baroque!)* | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (`Apache-2.0`) | 16th–17th c. Italian Baroque correspondence & newsletter specialist trained fresh on `LAM` Muratori (`18,725` clean `#`-free lines, `Academic-NC`) + `Rinuccini 22` (`3,876` lines, Florence BML `CC-BY-4.0`) + `CATMuS` Italian (`1,124` lines, `CC-BY-4.0`) + `EpiSearch` (`240` lines, Internet Culturale `CC-BY-NC-SA-3.0`) + `CREMMA-17` + `Bullinger` + `3,200` iron-gall bleed-through & 1-bit microfilm Synth Lab lines: **`97.42%` val acc (`2.58%` CER)**, beats 0-shot by `+9.2 pp` on 1590s–1615s Vatican *Avvisi* & beats `PRIMA HTR` by `+10–27 pp` on 17th-c. hands! | **`CC-BY-NC-SA-4.0`** |
| `coptic_codex_ft.mlmodel` | 1D-BiLSTM | PTA `greek_minuscule` (`CC-BY-SA-4.0`) | `blowing-up-groundhogs/scam` SCAM-A (`CC-BY-4.0` annotations, **DigiVatLib NC images**) | **`CC-BY-NC-SA-4.0`** |
| `armenian_codex_ft.mlmodel` | 1D-BiLSTM | `CATMuS-Medieval 1.6` (`CC-BY-4.0`) | `nomikos-project/armenian-manuscript-htr` (`CC-BY-4.0` XML, **BnF Gallica / UCLA NC images**) | **`CC-BY-NC-4.0`** |
| `armenian_codex_ppocrv6_ft.safetensors` | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (`Apache-2.0`) | Same Nomikos Armenian corpus (`7.77%` CER, `0` Georgian leak) | **`CC-BY-NC-4.0`** |
| `persian_nastaliq_ppocrv6_ft.safetensors` (+ `_synth_v1`) | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (`Apache-2.0`) | Wave 9 v2 on HPMD Persian *Nastaʿlīq* (`×2`, `CC-BY-NC-4.0`) + NUST-UHWR (`CC-BY-4.0`, closing `گ: 5,236×`): Clean ties `20.97%` HPMD + `17.0%` UHWR; `_synth_v1` sets **NEW ALL-TIME HPMD RECORD `20.77%` CER** + **`15.16%` UHWR CER**! | **`CC-BY-NC-4.0`** |
| `ottoman_riqah_ppocrv6_ft.safetensors` (+ `_synth_v1`) | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (`Apache-2.0`) | Wave 9 v2 on OpenITI MAKHZAN Ottoman Turkish (`×2`, Zenodo `19861912`, `CC-BY-NC-SA-4.0`) + 6k classical Arabic *Naskh* lines (`CC-BY-4.0`): Clean ties **`8.66%` CER** on Riq'ah with broad Naskh coverage; `_synth_v1` `8.84%` CER (`92.2%` val acc)! | **`CC-BY-NC-SA-4.0`** |
| `sanskrit_devanagari_ft.mlmodel` (+ `_synth_v2`) | 1D-BiLSTM | `CATMuS-Medieval 1.6` (`CC-BY-4.0`) | `AtharvBhujade/midf-egangotri-sanskrit` (`11,001` pothī lines; kept NC conservatively) | **`CC-BY-NC-4.0`** |

Full URLs, attributions, and zero-leakage scorecards: [`docs/CORPUS_AND_LICENSE_ATLAS.md`](https://github.com/Flokey82/rediscover/blob/main/docs/CORPUS_AND_LICENSE_ATLAS.md). Raw manuscript images are never redistributed.
