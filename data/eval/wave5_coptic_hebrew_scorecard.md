# Wave 5 Step 4 — Coptic v2 (Pinned) & BiblIA Medieval Hebrew Codex (`CC-BY-NC-SA-4.0`) Scorecard

## 1. Coptic (`coptic_codex_ft v2` + `coptic_codex_ft_synth_v2`, Fresh from `greek_minuscule_s9-12_NFC`)
- **SCAM-B Note & Pin:** `s13_coptic_scam_b` holds 1,795-line CVAT XML/RTF annotations only (Naples library images restricted to direct library request per SCAM README); trained fresh from `greek_minuscule_s9-12_NFC` on SCAM-A (943 lines) + Wave 3 synth. Clean v2 underfit at `acc=8` (`18.02%` vs prod `v1` `14.33%`) and is **pinned until additional image-bearing Coptic GT (`3k–6k` lines) is acquired**.

| Model | Train (min) | SCAM-A Test Raw CER (N=260) | SCAM-A Skel CER | Exact / Exact Skel | Verdict |
|---|---:|---:|---:|---:|---|
| Baseline `coptic_codex_ft` v1 | — | 14.33% | 7.42% | 77 / 159 | Baseline (Kept Live) |
| Clean `coptic_codex_ft` v2 | 30.7 | 18.02% | 10.33% | 46 / 126 | **HELD_AND_PINNED** |
| Synth `coptic_codex_ft_synth_v2` | 39.3 | 17.57% | 9.52% | 50 / 134 | **HELD_AND_PINNED** |

## 2. Medieval Hebrew Codex (`hebrew_codex_biblia_ft`, `CC-BY-NC-SA-4.0`, Fresh from `BiblIA_01`)

| Model | Train (min) | `gold19_biblia` `tri_f1` | `gold19_biblia` `skel_CER` | `gold19` GT Hits | `gold20_genizah` (0-shot) `tri_f1` | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Stock `BiblIA_01` | — | 0.7657 | 61.78% | 2812 | 0.2802 | Baseline |
| Clean `hebrew_codex_biblia_ft` v1 | 101.8 | 0.7687 | 60.68% | 2818 | 0.2848 | **PROMOTED** |
| Synth `hebrew_codex_biblia_ft_synth_v1` | 128.4 | 0.7678 | 60.54% | 2829 | 0.2872 | **INSTALLED_SEPARATE** |
