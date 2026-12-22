---
license: cc-by-nc-sa-4.0
tags:
  - ocr
  - htr
  - kraken
  - hebrew
  - judeo-arabic
  - cairo-genizah
  - historical-manuscripts
  - non-commercial
library_name: kraken
---

# Rediscover — Cairo Genizah & Medieval Hebrew HTR Models (NC)

Fine-tuned Kraken HTR specialist checkpoints for **Cairo Genizah Hebrew / Judaeo-Arabic** and **Medieval Hebrew Codices** from **[Rediscover](https://github.com/Flokey82/rediscover)** (source code: `Apache-2.0`).

> **Why Separate?** BiLSTM checkpoints derive from **BiblIA** (`CC-BY-NC-SA-4.0`, Zenodo `5468286` / `5167263`), and Genizah training fragments are fetched via IIIF from holding libraries carrying Non-Commercial terms (Cambridge Digital Library CUDL `CC-BY-NC`, Digital Bodleian `CC-BY-NC`, and JTS/ENA via Princeton Figgy). Raw manuscript images are never bundled or redistributed.

---

## Per-Model Provenance & License Table

| File (`kraken/`) | Architecture | Base Weights & License | Training Datasets & Publisher Licenses | Effective License |
|---|---|---|---|---|
| `hebrew_genizah_ft.mlmodel` (+ `_synth_v2`) | 1D-BiLSTM | `BiblIA` (`hebrew_biblia.mlmodel`, Zenodo `5468286`, **`CC-BY-NC-SA-4.0`**) | Princeton Geniza Project (`pgp-text` / `pgp-metadata`, `CC-BY-4.0`) + `1,473` IIIF fragments (`888` CUDL `CC-BY-NC`, `343` JTS/Figgy institutional NC, `240` Bodleian/JRL `CC-BY-NC`, `1` UPenn, `1` NLI; `20,899` aligned lines) | **`CC-BY-NC-SA-4.0`** |
| `hebrew_codex_biblia_ft.mlmodel` (+ `_synth_v1`) | 1D-BiLSTM | `BiblIA_01` (Zenodo `5468286`, **`CC-BY-NC-SA-4.0`**) | *BiblIA Open Annotated Dataset* (Zenodo `5167263`, **`CC-BY-NC-SA-4.0`**; `9,868` Ashkenazi/Italian/Sephardi codex lines from BnF + BAV) | **`CC-BY-NC-SA-4.0`** |
| `hebrew_genizah_ppocrv6_ft.safetensors` (+ `_synth_v1`) | Kraken 7 `PP-OCRv6` | `pp-ocrv6-medium` (Zenodo `21788410`, **`Apache-2.0`**) | Same `20,899`-line PGP + CUDL/JTS/Bodleian Genizah set (**no BiblIA weights** → drops `SA`; `gold20` `0.5136` / `0.5140` Beam, `1,617` exact GT hits) | **`CC-BY-NC-4.0`** |

*(For commercial-safe historical printed Hebrew, stock `Apache-2.0` `pp-ocrv6-medium` already achieves `0.36%` CER zero-shot on [`HeOCR/hebrew-line-pairs-cc0`](https://huggingface.co/datasets/HeOCR/hebrew-line-pairs-cc0).)*

### Attributions
- **BiblIA:** Daniel Stökl Ben Ezra, Bronson Brown-DeVost, Paweł Jabłoński, Benjamin Kiessling, Elena Lolli, and Hayim Lapin (EPHE-PSL / Scripta-PSL / Sofer Mahir).
- **Princeton Geniza Project (PGP):** Marina Rustow, Princeton Geniza Lab & contributors (`princetongenizalab/pgp-text`, `pgp-metadata`).
- **Holding Libraries:** Cambridge University Library (CUDL / Taylor-Schechter & Mosseri), Jewish Theological Seminary (JTS / ENA via Princeton Figgy), Bodleian Library (University of Oxford), John Rylands Library (Manchester), BnF, and Biblioteca Apostolica Vaticana (BAV).
- **PP-OCRv6 Base:** Benjamin Kiessling / Inria (`zenodo.org/records/21788410`, `Apache-2.0`).
