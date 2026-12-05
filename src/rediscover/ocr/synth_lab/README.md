# Next-Wave Synthetic Data Lab (`rediscover.ocr.synth_lab`)

Standalone diagnostic, weight-optimization, and multi-zone segmentation synthesis suite — kept decoupled from `rediscover.ocr.synthetic` so it can be developed and run safely alongside active Kraken training.

---

## Tools

### 1. Real-vs-Synthetic Realism Calibrator (`calibrator.py`)
Quantitatively compares a directory of **real historical scans** against a directory of **synthetically degraded images** across 9 physical statistics:
- Luminance median (`lum_p50`) & dynamic range (`lum_range`)
- Ink-to-background contrast (`ink_bg_contrast`) & 4×4 local contrast CV (`local_contrast_cv`)
- CIE Lab parchment chromaticity (`bg_lab_a`, `bg_lab_b`)
- Optical sharpness (`log_laplacian_var`), stroke-width radius (`stroke_radius_px`), and substrate texture (`bg_texture_std`)

Outputs per-metric 1D Wasserstein distance, perceptual-floor-normalized `z_shift`, an overall **Realism Alignment Score (`0–100`)**, and concrete `DomainPreset` tuning hints.

```powershell
rediscover synth-calibrate data\eval\packs\gold20_genizah_hebrew\imgs path\to\synth_dir --out-md calibration.md
```

### 2. Error-Driven Wave 4 Defect Weight Optimizer (`weight_optimizer.py`)
Reads real OCR failure telemetry (`data/eval/ocr_needs_investigation.jsonl` and `data/eval/chaos_and_missed_ink_audit.json`) plus optional calibration drift, clusters errors into 8 physical/layout failure modes, and computes bounded, anti-hallucination-safe Wave 4 `DomainPreset` overrides and layout-synthesis mix weights.

```powershell
rediscover synth-weights --base-preset genizah_fragment --out-json wave4_plan.json --out-md wave4_plan.md
```

### 3. Multi-Zone Layout & Segmentation Synthetic Generator (`layout_synth.py`)
Composes ground-truthed **PAGE-XML 2019 + JPEG + QC contact sheets** from clean line crops or existing PAGE-XML pages (100% verbatim GT, zero hallucination) targeting real archival segmentation traps:
- `marginal_glosses` — Main block + upright or 90°-rotated side marginalia (`MainZone` + `MarginaliaZone`)
- `bilingual_two_column` — Side-by-side 2-column codex/psalter spread with binding gutter shadow
- `interlinear_gloss` — Tightly tucked smaller/fainter interlinear gloss lines (`InterlinearZone`)
- `ledger_table` — Ruled multi-column ledger / account / festival-budget / astronomical tables (`TableCell`)
- `cudl_blue_mat_scrap` — Irregular torn parchment scrap on a CUDL bright-blue mat with white stitching threads & color bar
- `jts_graph_grid_card` — Parchment fragment over JTS/ENA millimeter graph paper + black shelfmark header bar

```powershell
rediscover synth-layout path\to\clean_lines path\to\layout_synth_out --count 24 --templates all
```
