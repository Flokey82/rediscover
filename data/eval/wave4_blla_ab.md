# Wave 4 BLLA Segmenter — Zero-Leakage A/B Evaluation

- **Candidate:** `blla_wave4_cand.mlmodel` (fresh from stock `blla.mlmodel`, `--resize fail` exact 4-channel head, 285 human-annotated multi-script pages + 120 empirically calibrated Wave 4 multi-zone layout synthetic pages, trained on Radeon 890M ROCm GPU)
- **Baseline:** Stock `blla.mlmodel`

| Eval Pack | N | Stock `tri_f1` | Wave 4 `tri_f1` | Delta `tri_f1` | Stock `skel_cer` | Wave 4 `skel_cer` | Stock GT Hits | Wave 4 GT Hits | Mean Lines (Stock -> W4) | W / L / T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `gold20_arabic_regional` | 20 | 0.4672 | 0.4862 | +0.0190 | 0.5287 | 0.5036 | 848 | 839 | 31.8 -> 33.1 | 8W / 6L / 6T |
| `gold20_genizah_hebrew` | 20 | 0.4246 | 0.4310 | +0.0064 | 0.5722 | 0.5664 | 1008 | 1027 | 37.9 -> 38.6 | 8W / 5L / 7T |
| `s13_eval_german_bbaw_waterdamaged` | 6 | 0.8753 | 0.8915 | +0.0162 | 0.1959 | 0.1827 | 819 | 840 | 58.7 -> 58.2 | 6W / 0L / 0T |
