# Wave 5 MIT UVDoc Sheet Flattening — Zero-Leakage A/B Benchmark

- **Model:** `UVDoc_grid.onnx` (ETH Zurich MIT UVDoc -> Apache-2.0 ONNX coordinate-grid unwarping + full-res `cv2.remap`)
- **Arms:** `baseline_raw`, `uvdoc_full`, `stage0_crop`, `stage0_crop_uvdoc`

| Pack (N) | Arm | Mean `tri_f1` | Mean `skel_CER` | Mean `CER` | GT Hits | W/L/T vs Base | UVDoc s/p | OCR s/p |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `gold20_genizah_hebrew` (20) | `baseline_raw` | 0.4246 | 0.5722 | 0.5743 | 1008 | — | 0.00s | 5.20s |
| `gold20_genizah_hebrew` (20) | `uvdoc_full` | 0.4276 | 0.5630 | 0.5656 | 1024 | 10W/6L/4T (vs baseline_raw) | 0.15s | 5.06s |
| `gold20_genizah_hebrew` (20) | `stage0_crop` | 0.4278 | 0.5652 | 0.5675 | 1042 | 10W/7L/3T (vs baseline_raw) | 0.00s | 5.77s |
| `gold20_genizah_hebrew` (20) | `stage0_crop_uvdoc` | 0.4190 | 0.5772 | 0.5792 | 1006 | 5W/12L/3T (vs stage0_crop) | 0.14s | 5.36s |
| `gold20_arabic_regional` (20) | `baseline_raw` | 0.4672 | 0.5287 | 0.5473 | 848 | — | 0.00s | 4.79s |
| `gold20_arabic_regional` (20) | `uvdoc_full` | 0.4803 | 0.5119 | 0.5322 | 856 | 8W/7L/5T (vs baseline_raw) | 0.15s | 4.48s |
| `gold20_arabic_regional` (20) | `stage0_crop` | 0.4679 | 0.5264 | 0.5453 | 832 | 7W/9L/4T (vs baseline_raw) | 0.00s | 4.96s |
| `gold20_arabic_regional` (20) | `stage0_crop_uvdoc` | 0.4575 | 0.5382 | 0.5586 | 798 | 7W/9L/4T (vs stage0_crop) | 0.14s | 4.53s |
