# RTX 5060 Ti 16GB (CUDA cu128, Wave 4 Final, B=24) — Overnight Scorecard (`2026-12-27`)

| Job | Model | License | Elapsed | Best Val | Key Zero-Leakage A/B Results |
|---|---|---|---:|---:|---|
| `W4-1` | `ottoman_riqah_ppocrv6_ft_v2_synth_cand` | `CC-BY-NC-4.0 (synth)` | 16.0m | 0.9220 | Ottoman test CER=8.84% (exact=14.1%) |
| `W4-2` | `ethiopic_geez_ppocrv6_ft_v2_synth_cand` | `CC-BY-4.0 (synth)` | 31.4m | 0.8560 | HHD val CER=16.57% (vs clean v2 17.0% / v1 21.42%) |
| `W4-3` | `armenian_codex_ppocrv6_ft_v2_synth_cand` | `CC-BY-4.0 (synth)` | 5.5m | 0.9400 | Armenian val CER=11.83% (exact=44.9%) |
| `W4-4` | `wild_austrian_german_verification` | `eval-only` | - | - | Evaluated 8 wild Austrian/German folios; new champions beat/tie 0-shot on 8/8 |
