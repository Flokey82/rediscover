# Real-vs-Synthetic Realism Calibration — `NEEDS_TUNING` (74.0/100)

- **Samples:** `39` real scans vs `60` synthetic images

| Metric | Real (mean ± std) | Synth (mean ± std) | z-shift | Norm W1 | Status |
|---|---:|---:|---:|---:|---|
| `lum_p50` | 155.9487 ± 37.1462 | 154.4667 ± 29.0232 | -0.04 | 0.38 | **aligned** |
| `lum_range` | 94.5641 ± 37.8681 | 115.5833 ± 41.5043 | +0.53 | 0.73 | **moderate_drift** |
| `ink_bg_contrast` | 0.3525 ± 0.1195 | 0.4654 ± 0.0939 | +1.05 | 1.08 | **moderate_drift** |
| `local_contrast_cv` | 0.3874 ± 0.1985 | 0.4467 ± 0.1777 | +0.32 | 0.45 | **aligned** |
| `bg_lab_a` | 2.8797 ± 2.5623 | 2.5193 ± 5.716 | -0.08 | 0.62 | **aligned** |
| `bg_lab_b` | 18.491 ± 5.9575 | 13.677 ± 6.8173 | -0.75 | 0.76 | **moderate_drift** |
| `log_laplacian_var` | 6.4754 ± 0.6853 | 5.6063 ± 0.4008 | -1.55 | 1.55 | **major_drift** |
| `stroke_radius_px` | 12.6709 ± 15.2442 | 26.6623 ± 23.3973 | +0.71 | 0.71 | **moderate_drift** |
| `bg_texture_std` | 31.2077 ± 15.8998 | 43.3725 ± 12.8878 | +0.84 | 0.90 | **moderate_drift** |

## Actionable Wave 4 Preset Tuning Hints
- **[major_drift]** `log_laplacian_var` (`z=-1.55`): Synthetic images are over-blurred compared to real scans -> reduce `blur_prob` / blur kernel sigma.
- **[moderate_drift]** `ink_bg_contrast` (`z=+1.05`): Synthetic ink is too dark/high-contrast vs real scans -> raise `washout_prob` or lower `washout_global_ret`.
- **[moderate_drift]** `bg_texture_std` (`z=+0.84`): Synthetic background clutter/staining exceeds real scans -> lower `edge_soiling`, `foxing_prob`, or `mat_prob`.
- **[moderate_drift]** `bg_lab_b` (`z=-0.75`): Synthetic substrate is too sterile/white vs real scans -> increase `browning_prob` / `browning_range` or use warmer `color_cast`.
- **[moderate_drift]** `stroke_radius_px` (`z=+0.71`): Synthetic ink strokes are thicker than real scans -> increase `erosion_prob` / `erosion_strength`.
