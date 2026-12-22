# Wave 6 Phase 0.2 — Radeon 890M ROCm GPU Calibration (`PP-OCRv6`)

- **Date:** `2026-12-21`
- **Hardware:** AMD Ryzen AI 9 HX 370 (Zen 5 AVX-512) + AMD Radeon 890M (`gfx1150`, `78.5 GB` unified memory), WSL2 `~/kraken-rocm-venv` (`rocm 7.13.0rc2`, `torch 2.9.1+rocm7.13.0rc2`, `kraken 7.3`).

## 1. Key Diagnostic Breakthroughs
1. **`TORCH_COMPILE_DISABLE=1` is MANDATORY on WSL2 ROCm:** Kraken 7.3's `PPOCRv6RecognitionModel.on_fit_start()` calls `torch.compile()` unconditionally, spawning 24 TorchInductor compile workers that hang/thrash CPU and lag Chrome Remote Desktop. Setting `TORCH_COMPILE_DISABLE=1` eliminates all compile-worker overhead cleanly.
2. **`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`** enables AOTriton memory-efficient attention forward+backward on `gfx1150` SVTR/NRTR attention blocks.
3. **`--max-width 1280` (vs default `2560`) + Pre-Pruned Single-Script Codecs:** Static-width collation pads every batch to `max_width` and scales NRTR decoder length as `max_width // 4 + 2`. Capping `--max-width 1280` cuts attention FLOPs by `4×`, and pruning `pp-ocrv6-medium`'s `1,622`-class multilingual head down to each script's exact alphabet (`~60–180` classes) preserves 100% of pretrained backbone + target-script CTC weights while shrinking NRTR/CTC softmax by `10–25×` and eliminating cross-script hallucinations (e.g., Georgian in Armenian).
4. **Native `.safetensors` CTC Logits Verified:** `RecognitionInferenceConfig(return_logits=True)` exposes raw `(C, T)` logits on every `BaselineOCRRecord`/`BBoxOCRRecord`; column-wise softmax feeds directly into `ctc_prefix_beam_decode()` and `compute_ctc_entropy()`.

## 2. Inference Speed Benchmark (`p2_greek_papyri_byz`, `N=4`, `109` lines)

| Backend & Precision | Total Time | `sec / page` | `lines / sec` | Speedup vs CPU | Output Agreement |
|---|---:|---:|---:|---:|---|
| CPU `fp32` (`threads=8, B=8`) | `45.84s` | `11.46s/p` | `2.38` | `1.00×` | Reference |
| ROCm `bf16-mixed` (`B=16`) | `17.87s` | `4.47s/p` | `6.10` | `2.57×` | Exact match |
| **ROCm `fp32` (`B=16`)** | **`16.77s`** | **`4.19s/p`** | **`6.50`** | **`2.73×`** | **Exact match** (faster than 1D-BiLSTM CPU!) |

## 3. Forward + Backward Training Throughput (`mw=1024`, `B=8`, `96px` height)

| Backend & Precision | Forward | Backward | Total / Batch | `lines / sec` | Notes |
|---|---:|---:|---:|---:|---|
| **ROCm GPU `fp16` (`16-mixed`)** | **`735.4 ms`** | **`1366.8 ms`** | **`2102.2 ms`** | **`3.8`** | **#1 Fastest (`4.2×` vs CPU `fp32`, `1.52×` vs ROCm `bf16`, ~0% CPU load!)** |
| Zen 5 CPU `bf16` (`threads=8`) | `1266.0 ms` | `1857.0 ms` | `3123.0 ms` | `2.6` | Strong AVX-512 BF16 fallback / concurrent companion! |
| ROCm GPU `bf16` (`bf16-mixed`) | `814.0 ms` | `2365.1 ms` | `3179.1 ms` | `2.5` | Slower MIOpen backward on `gfx1150` |
| ROCm GPU `fp32` (`32-true`) | `1154.0 ms` | `2660.7 ms` | `3814.7 ms` | `2.1` | — |
| Zen 5 CPU `fp32` (`threads=8`) | `3637.1 ms` | `5740.5 ms` | `9377.6 ms` | `0.9` | Baseline |
