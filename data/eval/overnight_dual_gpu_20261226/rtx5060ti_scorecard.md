# RTX 5060 Ti 16GB (CUDA cu128) — Overnight Dual-GPU Scorecard (`2026-12-26`)

| Job | Model | License | Elapsed | Best Val | Key Zero-Leakage A/B Results |
|---|---|---|---:|---:|---|
| `RTX-2` | `arabic_naskh_ppocrv6_ft_cand` | `CC-BY-4.0` | 11.0m | 0.9980 | gold20_arabic_regional: 0.4976 (51.9%, 702 hits) · s13_eval_arabic_agapet: 0.8299 (18.6%, 1661 hits) |
| `RTX-3` | `persian_nastaliq_ppocrv6_ft_v2_cand` | `CC-BY-NC-4.0` | 22.8m | 0.8160 | HPMD test CER: v2=20.97% vs v1=20.96% | UHWR val CER=17.0% |
| `RTX-4` | `ottoman_riqah_ppocrv6_ft_v2_cand` | `CC-BY-NC-4.0` | 47.1m | 0.9190 | Ottoman test CER: v2=8.66% vs v1=8.66% |
| `RTX-1` | `german_kanzlei_ppocrv6_ft_v2_cand` | `CC-BY-4.0 / MIT` | 13.0m | 0.8750 | kanzlei: 0.6579 (24.5%) · icfhr2016: 0.7977 (22.3%) · bbaw_kanzlei: 0.7084 (16.7%) · bbaw_waterdamaged: 0.7285 (22.0%) |
| `RTX-5` | `german_kurrent_ppocrv6_ft_synth_v1_cand` | `CC-BY-4.0 / MIT (synth)` | 14.6m | 0.6520 | gold12_german_kurrent: 0.7401 (19.08%, 384 hits) · s13_eval_german_dresden_kurrent: 0.8988 (4.53%, 193 hits) |
| `RTX-6` | `modern_cursive_ppocrv6_ft_cand` | `CC-BY-4.0 (synth)` | 18.3m | 0.9080 | ScaDS-pad CER: new=9.36% vs 0-shot=22.47% | gold12_kurrent=0.5942 |
