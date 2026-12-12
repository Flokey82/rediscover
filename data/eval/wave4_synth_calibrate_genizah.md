# Real-vs-Synthetic Realism Calibration — `WELL_CALIBRATED` (82.7/100)

- **Samples:** `56` real scans vs `60` synthetic images

| Metric | Real (mean ± std) | Synth (mean ± std) | z-shift | Norm W1 | Status |
|---|---:|---:|---:|---:|---|
| `lum_p50` | 157.6786 ± 27.8536 | 154.4667 ± 29.0232 | -0.11 | 0.40 | **aligned** |
| `lum_range` | 141.4107 ± 43.8507 | 115.5833 ± 41.5043 | -0.60 | 0.72 | **moderate_drift** |
| `ink_bg_contrast` | 0.4271 ± 0.1354 | 0.4654 ± 0.0939 | +0.33 | 0.59 | **aligned** |
| `local_contrast_cv` | 0.4794 ± 0.2355 | 0.4467 ± 0.1777 | -0.16 | 0.45 | **aligned** |
| `bg_lab_a` | 2.8593 ± 1.6647 | 2.5193 ± 5.716 | -0.08 | 0.89 | **moderate_drift** |
| `bg_lab_b` | 9.095 ± 11.9486 | 13.677 ± 6.8173 | +0.47 | 0.69 | **aligned** |
| `log_laplacian_var` | 5.8804 ± 0.4653 | 5.6063 ± 0.4008 | -0.63 | 0.65 | **aligned** |
| `stroke_radius_px` | 28.1799 ± 17.2245 | 26.6623 ± 23.3973 | -0.07 | 0.47 | **aligned** |
| `bg_texture_std` | 49.2532 ± 12.1833 | 43.3725 ± 12.8878 | -0.47 | 0.58 | **aligned** |

## Actionable Wave 4 Preset Tuning Hints
- **[moderate_drift]** `bg_lab_a` (`z=-0.08`): Synthetic substrate lacks warm red/amber undertone -> adjust `color_cast` or `foxing_prob`.
