# Wave 5 Step 5 — Commercial-Safe Sanskrit (Apache-2.0) & Greek Papyrus v3 Scorecard

## 1. Commercial-Safe Sanskrit Devanagari (`Apache-2.0`, Fresh from `CATMuS 1.6 --resize new`)
- **Training Source:** `himalaya-ai/devanagari_ocr_dataset` (`Apache-2.0`, `4,437` clean real-document Devanagari lines after scene-text QC filter + `1,480` [25.0%] curriculum pothī synth; zero `CC-BY-NC` eGangotri lines!)

| Model | License | Train (min) | Himalaya Held-Out CER (N=250) | Unseen Pothī `M00635` (0-shot) CER | Unseen Pothī `multi_ms` (0-shot) CER | Status |
|---|---|---:|---:|---:|---:|---|
| `sanskrit_devanagari_apache_ft` v1 (Clean) | `Apache-2.0` | 69.2 | 5.43% | 65.11% | 54.33% | **INSTALLED_COMMERCIAL_SAFE** |
| `sanskrit_devanagari_apache_ft_synth_v1` | `Apache-2.0` | 87.4 | 4.77% | 62.47% | 52.23% | **INSTALLED_SEPARATE** |
| Reference `sanskrit_devanagari_ft` v2 (eGangotri) | `CC-BY-NC-4.0` | — | 87.09% | 9.37% | 10.84% | Reference (NC) |

## 2. Scaled Ancient Greek Papyri (`greek_papyrus_ft v3` + `synth_v4`, Fresh from `greek_minuscule_s9-12_NFC`)
- **Combined Clean GT:** `Zenon (x2) + Hell-Date (78) + ICDAR 2023 Homer Papyri (149)` = `4,953` pixel-exact human-annotated lines (`2.0x` `v2`!)

| Model | Train (min) | `p2_greek_papyri_byz` `tri_f1` | `p2_greek_papyri_byz` `CER` | `helldate_test` `tri_f1` | `helldate_test` `CER` | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Baseline `greek_papyrus_ft` v2 Clean | — | 0.4381 | 45.41% | 0.2266 | 78.50% | Baseline |
| Candidate `greek_papyrus_ft` v3 Clean | 79.4 | 0.4849 | 42.17% | 0.2414 | 78.59% | **PROMOTED** |
| Prior `greek_papyrus_ft_synth_v3` | — | 0.4817 | 43.27% | 0.2312 | 77.57% | Prior Synth |
| Wave 5 `greek_papyrus_ft_synth_v4` | 98.3 | 0.4923 | 42.25% | 0.2467 | 78.56% | **INSTALLED_SEPARATE** |
