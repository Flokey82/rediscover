# Error-Driven Wave 4 Synthetic Weight Plan — `genizah_fragment`

- **Telemetry Analyzed:** `59` low-confidence investigation logs + `15` chaos/missed-ink audits
- **Recommended Training Mix (Anti-Hallucination Safe):** `synthetic_ratio=0.33`, `tier2_frac=0.47`

## Empirical Failure Cluster Rates
| Failure Cluster | Count | Rate |
|---|---:|---:|
| `globally_faint_washout` | 19 | 32.2% |
| `patchy_staining_contrast` | 36 | 61.0% |
| `heavy_background_clutter_mats` | 20 | 33.9% |
| `bleedthrough_and_ghosting` | 2 | 3.4% |
| `strikethrough_and_crossings` | 9 | 12.2% |
| `severe_tear_or_low_yield` | 25 | 33.8% |
| `rotated_chaotic_layout` | 15 | 100.0% |
| `macro_scale_or_crowding` | 20 | 27.0% |

## Proposed Preset Parameter Adjustments
| Parameter | Before | After | Delta | Rationale |
|---|---:|---:|---:|---|
| `washout_prob` | 0.82 | **0.92** | +0.100 | High rate of globally faint/low-contrast failures |
| `erosion_prob` | 0.45 | **0.534** | +0.084 | Faint iron-gall ink strokes benefit from stroke-erosion augmentation |
| `water_stain_prob` | 0.78 | **0.92** | +0.140 | Frequent patchy local contrast drops (stain/washout fronts) |
| `washout_swipe_prob` | 0.45 | **0.6** | +0.150 | High local neighbor contrast drop (`max_neighbor_drop >= 0.55`) |
| `water_warp_prob` | 0.75 | **0.855** | +0.105 | Coupled moisture staining + geometry warping |
| `mat_prob` | 0.55 | **0.675** | +0.125 | High background std / archival mount interference (`unmasked_full_guard`) |
| `edge_soiling` | 0.3 | **0.378** | +0.078 | Cluttered margins / dark archival borders |
| `strikethrough_prob` | 0.12 | **0.161** | +0.041 | Ink heterogeneity & strikethrough-clean rescue triggers |
| `tears_holes_prob` | 0.75 | **0.84** | +0.090 | Low word yield / missed-writing fragments (physical losses) |
| `cockling_prob` | 0.65 | **0.755** | +0.105 | High layout chaos / orientation entropy in archival scans |
| `blur_prob` | 0.3 | **0.359** | +0.059 | Crowded / macro-scale scans needing mild optical blur tolerance |

## Recommended Multi-Zone Layout Synthesis Mix (for Segmentation Hardening)
- `marginal_glosses`: **32.0%**
- `bilingual_two_column`: **10.4%**
- `interlinear_gloss`: **14.8%**
- `ledger_table`: **8.9%**
- `cudl_blue_mat_scrap`: **18.3%**
- `jts_graph_grid_card`: **15.5%**
