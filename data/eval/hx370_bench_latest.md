# HX 370 Kraken Training Speed Benchmark

- **Timestamp (UTC):** 2026-12-06T10:22:19.626811+00:00
- **Dataset:** `data\ft_western_em_v1\dataset.arrow`
- **Base Model:** `/home/frohrweck/kraken-models/McCATMuS_nfd_nofix_V1.mlmodel`
- **Epochs:** `1`
- **AMD Driver:** `AMD Radeon(TM) 890M Graphics` · Adrenalin `26.11.2` (ROCDXG ready: `True`)

| Profile | Status | Wall (s) | Eff. s / Model | Speedup vs Baseline | Val Acc | Notes |
|---|---|---:|---:|---:|---|---|
| `baseline_mntc_t16_b1` | OK | 344.3 | 344.3 | 1.00x | 0.9190 | Current Section-13 baseline: /mnt/c, -d cpu, --threads 16, -B 1 (accum 8), -F 0.5 |
| `shm_t12_b1_f1` | OK | 309.2 | 309.2 | 1.11x | 0.9190 | Linux RAM-disk (/dev/shm), 12 physical cores, OMP_PROC_BIND=close, -B 1, -F 1.0 |
| `shm_t8_b4_f1` | OK | 401.5 | 401.5 | 0.86x | 0.9190 | /dev/shm, 8 threads, -B 4 (accum 2, eff batch 8), -F 1.0 |
| `shm_t12_b8_f1` | OK | 326.7 | 326.7 | 1.05x | 0.9200 | /dev/shm, 12 threads, -B 8 (accum 1, eff batch 8), -F 1.0 |
| `shm_parallel2_t5_b1` | OK | 385.4 | 192.7 | 1.79x | 0.9190, 0.9190 | 2 concurrent jobs on /dev/shm (5 threads each, -B 1, -F 1.0; keeps CRD snappy) |
| `rocm_gpu_b8` | `failed` | — | — | — | — | Radeon 890M ROCm GPU (cuda:0 via ROCDXG), /dev/shm, -B 8 (accum 1), bf16-mixed |
| `rocm_gpu_b16` | `failed` | — | — | — | — | Radeon 890M ROCm GPU (cuda:0 via ROCDXG), /dev/shm, -B 16 (accum 1), bf16-mixed |
