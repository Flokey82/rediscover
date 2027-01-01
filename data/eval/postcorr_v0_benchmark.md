# Experimental Layer 2 Post-OCR Correction (`v1.0`) — Held-Out 'Do No Harm' Benchmark

> **Protocol:** Zero-leakage disjoint historical lexicons + Leave-One-Page-Out cross-validated empirical confusion tables (`human_verified: false`).

| Regime | Pack | Pages | Vocab | Base CER | Tier-A CER | Δ CER | Base WER | Tier-A WER | Δ WER | Tier-A (+/−) | Tier-A Prec | False-Edit % | Tier-B (Hit@1 / Hit@3) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `medium_calib` | **DE_Kanzlei_Gold12** | 12 | 73,791 | 7.86% | 7.86% | +0.00 | 34.64% | 34.64% | +0.00 | `+1 / -1` (2) | **50.0%** | 0.017% | 9 / 9 (31) |
| `medium_calib` | **DE_BBAW_Waterdamaged** | 6 | 73,791 | 19.62% | 19.62% | +0.00 | 27.64% | 27.64% | +0.00 | `+0 / -0` (1) | **100.0%** | 0.000% | 1 / 1 (21) |
| `medium_calib` | **DE_Dresden_Kurrent** | 4 | 73,475 | 18.73% | 18.64% | -0.10 | 64.39% | 64.09% | -0.30 | `+2 / -0` (2) | **100.0%** | 0.000% | 3 / 3 (7) |
| `medium_calib` | **DE_Kurrent_Gold12** | 12 | 71,379 | 24.61% | 24.60% | -0.02 | 60.50% | 60.41% | -0.09 | `+1 / -0` (1) | **100.0%** | 0.000% | 7 / 9 (14) |
| `medium_calib` | **DE_ICFHR2016_Kanzlei** | 12 | 69,043 | 29.46% | 29.46% | +0.00 | 64.49% | 64.49% | +0.00 | `+0 / -0` (0) | **100.0%** | 0.000% | 6 / 6 (19) |
| `medium_calib` | **EM_Vernacular_Gold20** | 20 | 42,078 | 32.16% | 32.16% | +0.01 | 66.58% | 66.58% | +0.00 | `+0 / -1` (1) | **0.0%** | 0.027% | 12 / 14 (27) |
| `low_control` | **SYR_Alqosh65_East** | 2 | 69,653 | 10.60% | 10.60% | +0.00 | 34.10% | 33.72% | -0.38 | `+1 / -1` (2) | **50.0%** | 0.383% | 0 / 0 (1) |
| `low_control` | **DE_BBAW_Kanzlei_Clean** | 6 | 73,791 | 6.03% | 6.03% | +0.00 | 10.11% | 10.11% | +0.00 | `+0 / -0` (0) | **100.0%** | 0.000% | 0 / 0 (3) |
| `low_control` | **GRC_ByzRen_Gold12** | 12 | 418,260 | 6.64% | 6.49% | -0.15 | 33.36% | 31.79% | -1.56 | `+13 / -0` (13) | **100.0%** | 0.000% | 7 / 7 (9) |
| `low_control` | **EM_Gwalther_Humanist** | 12 | 211,851 | 4.40% | 4.34% | -0.06 | 14.53% | 14.18% | -0.35 | `+8 / -0` (8) | **100.0%** | 0.000% | 9 / 9 (11) |
| `low_control` | **FR_CREMMA18_Clean** | 8 | 9,427 | 5.37% | 5.31% | -0.05 | 22.37% | 21.90% | -0.47 | `+8 / -0` (8) | **100.0%** | 0.000% | 21 / 21 (39) |
| `high_stress` | **GRC_Palatine_10c_Hard** | 8 | 418,260 | 34.15% | 34.15% | +0.00 | 57.94% | 57.94% | +0.00 | `+0 / -0` (0) | **100.0%** | 0.000% | 4 / 4 (10) |
| `high_stress` | **AR_Agapet_Hard** | 12 | 303,057 | 41.09% | 41.07% | -0.02 | 71.31% | 71.18% | -0.13 | `+5 / -2` (9) | **71.4%** | 0.042% | 15 / 16 (42) |
| `high_stress` | **HE_Genizah_Gold20_Hard** | 19 | 71,598 | 49.89% | 49.89% | -0.00 | 76.02% | 76.02% | +0.00 | `+1 / -0` (1) | **100.0%** | 0.000% | 6 / 7 (12) |
| `high_stress` | **IT_Episearch_18c_Hard** | 4 | 270 | 37.36% | 37.20% | -0.15 | 73.29% | 72.46% | -0.83 | `+4 / -0` (4) | **100.0%** | 0.000% | 2 / 2 (7) |

## Ablation Study (7 Representative Packs)

| Variant | Tier-A (+/−) | Tier-A Prec | False-Edit % | Mean Δ WER | Tier-B Hit@1 |
|---|---|---:|---:|---:|---|
| **Full v1.0 (SubFirst+Ortho+Compound+Viterbi+LOO+Doc)** | `+28 / -3` (34) | **90.3%** | 0.0145% | -0.304% | 48 / 131 |
| **No Line-Level Viterbi** | `+28 / -3` (34) | **90.3%** | 0.0145% | -0.304% | 48 / 131 |
| **No Compound/Morph Shield** | `+28 / -4` (35) | **87.5%** | 0.0194% | -0.304% | 53 / 141 |
| **Allow Split Competing With Sub** | `+30 / -6` (39) | **83.3%** | 0.0290% | -0.313% | 47 / 132 |
| **No Archaic Ortho Shield** | `+30 / -32` (66) | **48.4%** | 0.1549% | -0.156% | 65 / 211 |
| **Priors Only (No Empirical LOO)** | `+11 / -13` (28) | **45.8%** | 0.0629% | -0.009% | 53 / 170 |
| **No Doc-Self Lexicon** | `+25 / -3` (31) | **89.3%** | 0.0145% | -0.274% | 45 / 137 |

## Sample Tier-A Fixes vs. False Edits

### DE_Kanzlei_Gold12 (`medium_calib`)
- **True Fixes:** `kungsfeld` → `kùngsfeld` (GT `kùngsfeld`, p=0.94, sub)
- **False Edits:** `andem` → `an dem` (GT `andern`, p=0.97, split)

### DE_Dresden_Kurrent (`medium_calib`)
- **True Fixes:** `Abrr` → `Aber` (GT `ober`, p=0.98, sub) · `dritde` → `dritte` (GT `dritte`, p=0.90, sub)

### DE_Kurrent_Gold12 (`medium_calib`)
- **True Fixes:** `zwschen` → `zwischen` (GT `zwischen`, p=0.91, sub)

### EM_Vernacular_Gold20 (`medium_calib`)
- **False Edits:** `mavie` → `marie` (GT `ma vie`, p=0.93, sub)

### SYR_Alqosh65_East (`low_control`)
- **True Fixes:** `ܘܒܠ` → `ܘܟܠ` (GT `ܘܟܠ`, p=0.95, sub)
- **False Edits:** `ܕܝܝܵܐ` → `ܕܝܢܐ` (GT `ܕܚܝܐ`, p=0.95, sub)

### GRC_ByzRen_Gold12 (`low_control`)
- **True Fixes:** `μὴδέντι` → `μὴδέν τι` (GT `δεν τι`, p=1.00, split) · `δύναμινεχον` → `δύναμιν εχον` (GT `δυναμιν εχον`, p=0.97, split) · `ὑπότην` → `ὑπό την` (GT `υπο την`, p=1.00, split) · `μηὄντος` → `μη ὄντος` (GT `μη οντοσ`, p=0.99, split) · `μήνοτι` → `μήν οτι` (GT `μην οτι`, p=1.00, split) · `καιοτι` → `και οτι` (GT `και οτι`, p=0.99, split)

### EM_Gwalther_Humanist (`low_control`)
- **True Fixes:** `sempr` → `semper` (GT `semper`, p=0.97, sub) · `pectare` → `pectore` (GT `pectore`, p=0.99, sub) · `sempr` → `semper` (GT `semper`, p=0.98, sub) · `vrba` → `verba` (GT `verba`, p=0.97, sub) · `lange` → `longe` (GT `longe`, p=0.92, sub) · `vrba` → `verba` (GT `verba`, p=0.93, sub)

### FR_CREMMA18_Clean (`low_control`)
- **True Fixes:** `cequi` → `ce qui` (GT `ce qui`, p=0.95, split) · `pardes` → `par des` (GT `par des`, p=0.96, split) · `cequi` → `ce qui` (GT `ce qui`, p=0.92, split) · `afsaire` → `affaire` (GT `affaire`, p=0.96, sub) · `ceque` → `ce que` (GT `ce que`, p=0.90, split) · `avee` → `avec` (GT `avec`, p=0.97, sub)

### AR_Agapet_Hard (`high_stress`)
- **True Fixes:** `الكتات` → `الكتاب` (GT `الكتاب`, p=0.95, sub) · `وتجب` → `ويجب` (GT `ويجب`, p=0.92, sub) · `نفسير` → `تفسير` (GT `تفسير`, p=0.99, sub) · `مثلهذا` → `مثل هذا` (GT `مثل هذا`, p=0.99, split) · `ميها` → `منها` (GT `منها`, p=0.99, sub)
- **False Edits:** `الضيد` → `الصيد` (GT `الضد`, p=0.91, sub) · `اكثراو` → `اكثر او` (GT `اكثر`, p=0.91, split)

### HE_Genizah_Gold20_Hard (`high_stress`)
- **True Fixes:** `יאנא` → `ואנא` (GT `ואנא`, p=0.92, sub)

### IT_Episearch_18c_Hard (`high_stress`)
- **True Fixes:** `delt` → `dell` (GT `dell`, p=0.97, sub) · `dallo` → `dalla` (GT `dalla`, p=0.96, sub) · `soro` → `sono` (GT `sono`, p=0.96, sub) · `nou` → `non` (GT `non`, p=0.98, sub)
