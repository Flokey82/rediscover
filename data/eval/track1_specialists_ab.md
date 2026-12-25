# Track 1 New Paleographic Specialists — Zero-Leakage A/B Scorecard

| Specialist | License | Train Min | Baseline CER | 0-Shot PP-OCRv6 CER | **Candidate CER** | Exact % | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `persian_nastaliq_ppocrv6_ft` | `CC-BY-NC-4.0` | 122.96 | 55.93% *(Muharaf)* | 34.76% | **23.45%** | 0.9% | **PROMOTED** (`-11.31 pp` vs 0-shot, `-32.48 pp` vs Muharaf) |
| `ottoman_riqah_ppocrv6_ft` | `CC-BY-NC-SA-4.0` | 184.19 | 32.42% *(Muharaf)* | 16.35% | **8.68%** | 18.3% | **PROMOTED** (`-7.67 pp` vs 0-shot, `-23.74 pp` vs Muharaf) |
| `latin_gothic_mufi_ppocrv6_ft` | `CC-BY-4.0` | 154.93 | 28.6% *(CATMuS 1.6)* | 17.33% | **11.31%** | 8.6% | **PROMOTED** (`-6.02 pp` vs 0-shot, `-17.29 pp` vs CATMuS on Gothic+MUFI) |
| `sanskrit_devanagari_ccby_ppocrv6_ft` *(10/16 ep cold-head)* | `CC-BY-4.0` | ~510 | 7.01% val *(BiLSTM CC-BY)* | — | **24.15% val** *(Ep 7 peak 0.7585)* | — | **NOT PROMOTED** (honest negative result: Devanagari absent from `pp-ocrv6-medium` base; `sanskrit_devanagari_ccby_ft.mlmodel` stays champion) |
