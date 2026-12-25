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
| `arabic_documentary_ppocrv6_ft.safetensors` | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (`Apache-2.0`) | Same Arabic documentary corpus (`PGP-OOD10` `0.2759` greedy / `0.3005` Beam; Full20 `0.5625`) | **`CC-BY-NC-SA-4.0`** |
| `blla_archival_ft.mlmodel` & `blla_wave4_archival.mlmodel` | 2D-Conv BLLA | Stock Kraken `blla.mlmodel` (`Apache-2.0`) | Multi-script gold PAGE-XML (incl. Muharaf PageXML `CC-BY-NC-SA-4.0`) + Wave 4 synthetic archival layouts | **`CC-BY-NC-SA-4.0`** |
| `greek_papyrus_ft_v3_nc.mlmodel` (+ `_synth_v4`) | 1D-BiLSTM | PTA `greek_minuscule` (Zenodo `15838142`, **`CC-BY-SA-4.0`**) | Zenon Papyri (`CC-BY-4.0`) + Hell-Date (`CC-BY-NC-4.0`) + ICDAR 2023 Homer Papyri (mixed institutional) | **`CC-BY-NC-SA-4.0`** |
| `greek_papyrus_ppocrv6_ft.safetensors` (+ `_synth_v1`) | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (`Apache-2.0`) | Zenon + Hell-Date + ICDAR 2023 (`p2` `0.5595` / `0.5912` Beam, `38.27%` CER; no PTA base → no `SA`) | **`CC-BY-NC-4.0`** |
| `greek_byz_ren_ft.mlmodel` (+ `_synth_v2`) | 1D-BiLSTM | PTA `greek_minuscule` (`CC-BY-SA-4.0`) | Palatine 10c + EPARCHOS + Stavronikita 53/114/79 (`CC-BY-4.0`) + Nomikos BnF Grec 1360 (`CC-BY-4.0` XML, **Gallica NC images**) | **`CC-BY-NC-SA-4.0`** |
| `syriac_codex_ft.mlmodel` (+ `_synth_v2`) | 1D-BiLSTM | `Sophro Mhiro` (Zenodo `17406773`, `CC-BY-4.0`) | ÖNB Cod. Syr. 1 + St. Mark's 36 (`CC-BY-4.0`) + Nomikos Alqosh 65 (`CC-BY-4.0` XML, **holding-collection image terms**) | **`CC-BY-NC-4.0`** |
| `european_vernacular_em_ft.mlmodel` (+ `_synth_v2`) | 1D-BiLSTM | `McCATMuS V1` (`CC-BY-4.0`) | CREMMA-17/18 (`CC-BY-4.0`) + EpiSearch Italian (`CC-BY-SA-4.0` XML, **Internet Culturale `CC-BY-NC-SA-3.0` images**) | **`CC-BY-NC-SA-4.0`** |
| `coptic_codex_ft.mlmodel` | 1D-BiLSTM | PTA `greek_minuscule` (`CC-BY-SA-4.0`) | `blowing-up-groundhogs/scam` SCAM-A (`CC-BY-4.0` annotations, **DigiVatLib NC images**) | **`CC-BY-NC-SA-4.0`** |
| `armenian_codex_ft.mlmodel` | 1D-BiLSTM | `CATMuS-Medieval 1.6` (`CC-BY-4.0`) | `nomikos-project/armenian-manuscript-htr` (`CC-BY-4.0` XML, **BnF Gallica / UCLA NC images**) | **`CC-BY-NC-4.0`** |
| `armenian_codex_ppocrv6_ft.safetensors` | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (`Apache-2.0`) | Same Nomikos Armenian corpus (`7.77%` CER, `0` Georgian leak) | **`CC-BY-NC-4.0`** |
| `persian_nastaliq_ppocrv6_ft.safetensors` | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (`Apache-2.0`) | HPMD Persian *Nastaʿlīq* manuscripts (`2,576` train / `350` val / `734` test, `CC-BY-NC-4.0`; official test `23.45%` CER vs `34.76%` 0-shot & `55.93%` Muharaf!) | **`CC-BY-NC-4.0`** |
| `ottoman_riqah_ppocrv6_ft.safetensors` | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (`Apache-2.0`) | OpenITI MAKHZAN Ottoman Turkish diplomatic Arabic-script lines (Zenodo `19861912`, `CC-BY-NC-SA-4.0`; `3,145` train / `142` official test: **`8.68%` CER** / `18.3%` exact vs `16.35%` 0-shot & `32.42%` Muharaf!) | **`CC-BY-NC-SA-4.0`** |
| `sanskrit_devanagari_ft.mlmodel` (+ `_synth_v2`) | 1D-BiLSTM | `CATMuS-Medieval 1.6` (`CC-BY-4.0`) | `AtharvBhujade/midf-egangotri-sanskrit` (`11,001` pothī lines; kept NC conservatively) | **`CC-BY-NC-4.0`** |

Full URLs, attributions, and zero-leakage scorecards: [`docs/CORPUS_AND_LICENSE_ATLAS.md`](https://github.com/Flokey82/rediscover/blob/main/docs/CORPUS_AND_LICENSE_ATLAS.md). Raw manuscript images are never redistributed.
