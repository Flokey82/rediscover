---
license: cc-by-sa-4.0
tags:
  - ocr
  - htr
  - kraken
  - historical-manuscripts
  - paleography
  - onnx
library_name: kraken
---

# Rediscover Models (Commercial-Compatible Tier)

Commercial-compatible historical HTR/OCR models, lightweight CPU ONNX routers, and zero-leakage historical lexicons for **[Rediscover](https://github.com/Flokey82/rediscover)** (source code: `Apache-2.0`).

> **Strict Commercial-Safe Policy:** Every fine-tuned checkpoint in this repository is audited across **three layers** — base weights, annotation/XML license, and holding-library image license — and verified free of Non-Commercial (`NC`) or institutional-NC scan restrictions. Non-commercial research specialists live separately in [`frohrweck/rediscover-models-nc`](https://huggingface.co/frohrweck/rediscover-models-nc) and [`frohrweck/rediscover-hebrew-genizah-nc`](https://huggingface.co/frohrweck/rediscover-hebrew-genizah-nc).

---

## Per-Model Provenance & License Table

| File (`kraken/`) | Architecture | Base Weights & License | Training Datasets & Licenses | Effective License |
|---|---|---|---|---|
| `blla_wave7_commercial.mlmodel` *(Recommended Flagship)* | 2D-Conv 4-ch BLLA (GroupNorm Soup) | Stock Kraken `blla.mlmodel` (`Apache-2.0`) | 100% `CC-BY-4.0` GroupNorm Model Soup (`0.55 × Wave 6 + 0.45 × Wave 7 water_stain_bridge`) over 12 verified `CC-BY-4.0` corpora (incl. `ICDAR 2017 cBAD Complex`, 4 medieval multi-column codices, stratified real water-damaged BBAW) + 13 tight non-convex `Apache-2.0` synthetic flows (**3/3 A/B sweep** over stock `blla`, **NEW ALL-TIME RECORDS** on Arabic `0.4929` & zero-shot Hebrew `0.4311` / `1,057` hits, closes water-damaged German gap to `0.9069` / `857` hits [`+0.0203` vs W6, ties W5 hits!], and preserves Byzantine C-frame catena `2r/2r` + `3r` St. Gallen *Sphere of Apuleius*!) | **`CC-BY-4.0`** |
| `blla_wave6_commercial.mlmodel` | 2D-Conv 4-ch BLLA | Stock Kraken `blla.mlmodel` (`Apache-2.0`) | Strictly `CC-BY-4.0` / `MIT` multi-script + complex-layout pages (6 Wave 5 script anchors + 4 medieval multi-column/miniature-wrap codices + `ICDAR 2017 cBAD Complex` Zenodo `257972`) + 13 tight non-convex `Apache-2.0` synthetic flow templates (**3/3 A/B sweep** over stock `blla`, Arabic `0.4928`, zero-shot Hebrew `0.4309` / `1,054` hits, water-damaged German `0.8866`, restores Byzantine C-frame catena region separation & hanging red initials!) | **`CC-BY-4.0`** |
| `blla_wave5_commercial.mlmodel` | 2D-Conv 4-ch BLLA | Stock Kraken `blla.mlmodel` (`Apache-2.0`) | Strictly `CC-BY-4.0` / `MIT` multi-script pages (Agapet, EPARCHOS/Stavronikita, ÖNB/St. Mark's Syriac, CREMMA-17/18, BBAW/ICFHR/Kurrent) + crisp real-swatch `Apache-2.0` synthetic archival layouts (**3/3 A/B sweep** over stock `blla`: Arabic `0.4883` `+27` hits, zero-shot Hebrew `0.4293` `+34` hits, peak water-damaged German `0.9078` `6W/0L/0T` `+38` hits!) | **`CC-BY-4.0`** |
| `german_kanzlei_ft.mlmodel` (+ `_synth_v2`) | 1D-BiLSTM | `CATMuS-Medieval 1.6` (`CC-BY-4.0`) | Königsfelden Charters (`CC-BY-4.0`) + BBAW 15c ENHG (`CC-BY-4.0`) + BBAW Water-Damaged (`CC-BY-4.0`) + ICFHR 2016 (`CC-BY-4.0`) | **`CC-BY-4.0`** |
| `german_kurrent_ft.mlmodel` (+ `_synth_v2`) | 1D-BiLSTM | `McCATMuS V1` (`CC-BY-4.0`) | Historisches Grundbuch Basel (`MIT`) + Dresdner Hofdiarien 1673 (`CC-BY-4.0`) + Swiss Federal Council 1848–1903 (`CC-BY-4.0`) | **`CC-BY-4.0`** |
| `german_kurrent_ppocrv6_ft.safetensors` | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (`Apache-2.0`, Zenodo `21788410`) | Same verified `MIT` + `CC-BY-4.0` German Kurrent corpus (`gold12` `0.7144` / `18.77%` CER; Dresden `0.8788`) | **`CC-BY-4.0`** |
| `latin_gothic_mufi_ppocrv6_ft.safetensors` (+ `_synth_v1`) | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (`Apache-2.0`, Zenodo `21788410`) | Abbreviated Gothic Latin + MUFI (`37` manuscript groups: Paris Bible + ÖNB 3891 + CATMuS Gothic, `CC-BY-4.0`; held-out `10.87%` full / `11.31%` CER vs `17.33%` 0-shot & `28.60%` CATMuS 1.6). `_synth_v1` mixes 25% Living-Font OOV scribe lines (`76.6/100` realism) for **`+0.0090` `tri_f1` / `+137` GT word hits** on unseen `gold20_medieval_latin`! | **`CC-BY-4.0`** |
| `western_early_modern_ft.mlmodel` (+ `_synth_v2`) | 1D-BiLSTM | `McCATMuS V1` (`CC-BY-4.0`) | Gwalther 16c Humanist (`CC-BY-4.0`, Zenodo `4780947`) + Bullinger HTR (`CC-BY-SA-4.0`) | **`CC-BY-SA-4.0`** |
| `greek_papyrus_ft.mlmodel` *(v1 Zenon-only)* | 1D-BiLSTM | PTA `greek_minuscule` (Zenodo `15838142`, `CC-BY-SA-4.0`) | Zenon Papyri HTR GT (Zenodo `6565706`, `CC-BY-4.0`; `v2/v3` + Hell-Date/ICDAR23 live in `-nc`) | **`CC-BY-SA-4.0`** |
| `ethiopic_geez_ft.mlmodel` (+ `_synth_v2`) | 1D-BiLSTM | `CATMuS-Medieval 1.6` (`CC-BY-4.0`) | HHD-Ethiopic (`CC-BY-4.0`, `15,000` lines) | **`CC-BY-4.0`** |
| `sanskrit_devanagari_apache_ft.mlmodel` (+ `_synth_v1`) | 1D-BiLSTM | `CATMuS-Medieval 1.6` (`CC-BY-4.0`) | `himalaya-ai/devanagari_ocr_dataset` (`Apache-2.0`, `4,437` QC lines) | **`CC-BY-4.0`** |
| `sanskrit_devanagari_ccby_ft.mlmodel` | 1D-BiLSTM | `CATMuS-Medieval 1.6` (`CC-BY-4.0`) | `himalaya-ai` (`Apache-2.0`) + Heidelberg UB Devanagari (`CC-BY-4.0`, `4,553` lines; `7.01%` himalaya CER, `12.95%` unseen Heidelberg books vs `36.17%`!) | **`CC-BY-4.0`** |
| `arabic_commercial_ft.mlmodel` | 1D-BiLSTM | `Muharaf` base (Zenodo `14295489`, `CC-BY-4.0`) | `calfa-ai/RASAM` (`Apache-2.0`, ×2) + Agapet Christian Arabic (`CC-BY-4.0`, zero Muharaf PageXML/PGP; `gold20` `0.4705` / `972` hits beats NC `0.4672`; `agapet` `0.7714`) | **`CC-BY-4.0`** |
| `syriac_codex_commercial_ft.mlmodel` | 1D-BiLSTM | `Sophro Mhiro` (Zenodo `17406773`, `CC-BY-4.0`) | ÖNB Cod. Syr. 1 + St. Mark's MS 36 (`CC-BY-4.0`, zero Alqosh 65; `gold24` `0.7701` / `3,006` hits vs base `0.6948`) | **`CC-BY-4.0`** |
| `greek_byz_ren_commercial_ft.mlmodel` | 1D-BiLSTM | PTA `greek_minuscule` (Zenodo `15838142`, `CC-BY-SA-4.0`) | Palatine Anthology 10c (`CC-BY-4.0` / PD Heidelberg UB `diglit.3449`) + EPARCHOS 16c + Stavronikita 53/114/79 (298 pages / 7,385 lines, zero BnF 1360; beats NC on BOTH `gold12` `0.9071` vs `0.9044` & `palatine_10c` `0.8990` vs `0.8973`) | **`CC-BY-SA-4.0`** |
| `european_vernacular_em_commercial_ft.mlmodel` | 1D-BiLSTM | `McCATMuS V1` (`CC-BY-4.0`) | CREMMA-MSS-17 + CREMMA-MSS-18 (`CC-BY-4.0`, zero EpiSearch; `cremma18` `0.9137` / `985` hits beats NC `0.9058`) | **`CC-BY-4.0`** |
| `slavonic_cyrillic.mlmodel` | 1D-BiLSTM | Stock mirror: `Cyr02full_best` (Zenodo `7755483`) | Stock upstream checkpoint | **`CC-BY-2.0`** |
| `glago01_best.mlmodel` | 1D-BiLSTM | Stock mirror: `Glago01_best` (Zenodo `7755504`) | Stock upstream Old Church Slavonic / Croatian Glagolitic checkpoint | **`CC-BY-2.0`** |
| `pp-ocrv6-medium.safetensors` | Kraken 7 `PP-OCRv6` | Stock mirror: Inria `pp-ocrv6-medium` (Zenodo `21788410`) | 44 languages / 10 scripts (`0.36%` CER 0-shot on `HeOCR/hebrew-line-pairs-cc0`) | **`Apache-2.0`** |
| `pp-ocrv6-ethiopic.safetensors` | Kraken 7 `PP-OCRv6` | Stock mirror: Inria `pp-ocrv6-ethiopic` (Zenodo `22757232`) | 49 medieval/pre-modern Ge'ez codices | **`Apache-2.0`** |

- **`onnx/` & `lexicons/` (`bundles/rediscover-onnx-and-lexicons-v1.tar.gz`):** Lightweight CPU ONNX routers (`script_router_cnn_v2.onnx` — **24 routes / 12 scripts**, `85.4%` Top-1 / `94.6%` Top-2 on 18-route suite & `90.3%` Top-1 / `93.2%` Top-2 on 6 new routes at `180 ms/page` CPU; `script_router_cnn_v1.onnx`; `masked_glyph_cnn_v1.onnx`), `text_sorter_v1.json`, and zero-leakage historical lexicons (`CC-BY-SA-4.0`).
- **Synthetic variants (`*_synth_vN`):** Always kept strictly separate from clean human-GT checkpoints, trained fresh from the original foundation base on ~75% clean human GT + ~25% procedural `Apache-2.0` synthetic archival damage.

Full dataset URLs, dual annotation/image licenses, and zero-leakage scorecards: [`docs/CORPUS_AND_LICENSE_ATLAS.md`](https://github.com/Flokey82/rediscover/blob/main/docs/CORPUS_AND_LICENSE_ATLAS.md).
