# Real-vs-Synthetic Realism Calibration — `NEEDS_TUNING` (70.3/100)

- **Samples:** `56` real scans vs `60` synthetic images

| Metric | Real (mean ± std) | Synth (mean ± std) | z-shift | Norm W1 | Status |
|---|---:|---:|---:|---:|---|
| `lum_p50` | 157.6786 ± 27.8536 | 181.6 ± 37.2291 | +0.73 | 0.93 | **moderate_drift** |
| `lum_range` | 141.4107 ± 43.8507 | 54.1 ± 34.0052 | -2.23 | 2.23 | **major_drift** |
| `ink_bg_contrast` | 0.4271 ± 0.1354 | 0.3954 ± 0.1114 | -0.26 | 0.33 | **aligned** |
| `local_contrast_cv` | 0.4794 ± 0.2355 | 0.4553 ± 0.2012 | -0.11 | 0.32 | **aligned** |
| `bg_lab_a` | 2.8593 ± 1.6647 | 0.7097 ± 4.827 | -0.59 | 0.93 | **moderate_drift** |
| `bg_lab_b` | 9.095 ± 11.9486 | 12.0875 ± 6.0614 | +0.32 | 0.71 | **moderate_drift** |
| `log_laplacian_var` | 5.8804 ± 0.4653 | 5.6027 ± 0.6511 | -0.49 | 0.50 | **aligned** |
| `stroke_radius_px` | 28.1799 ± 17.2245 | 16.0119 ± 26.8398 | -0.54 | 0.84 | **moderate_drift** |
| `bg_texture_std` | 49.2532 ± 12.1833 | 23.3902 ± 19.5027 | -1.59 | 1.59 | **major_drift** |

## Actionable Wave 4 Preset Tuning Hints
- **[major_drift]** `bg_texture_std` (`z=-1.59`): Synthetic background is cleaner than real scans -> increase `fiber_prob`, `foxing_prob`, `edge_soiling`, or `bleedthrough_prob`.
- **[moderate_drift]** `lum_p50` (`z=+0.73`): Synthetic pages are brighter than real scans -> increase `browning_prob` / `vignette_prob`.
- **[moderate_drift]** `bg_lab_a` (`z=-0.59`): Synthetic substrate lacks warm red/amber undertone -> adjust `color_cast` or `foxing_prob`.
- **[moderate_drift]** `stroke_radius_px` (`z=-0.54`): Synthetic ink strokes are over-eroded vs real scans -> lower `erosion_prob` / `erosion_strength`.
- **[moderate_drift]** `bg_lab_b` (`z=+0.32`): Synthetic substrate is too yellow/brown vs real scans -> reduce `browning_range` upper bound or soften `color_cast`.
