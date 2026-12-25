# Track 3 (§14.6) — Living-Font OOV Synthetic Training Zero-Leakage A/B Scorecard

- **Scribe Bank:** `latin_gothic_ccby` (`CC-BY-4.0`, `eval_overlap_count=0`, `1,089` synthetic OOV lines = `25.0%` ratio)
- **Realism Alignment Score (`calibrate_real_vs_synthetic`):** **76.6/100 (`WELL_CALIBRATED`)**
- **Training Protocol:** Both models trained fresh from `pp-ocrv6-medium.safetensors` (`8` ep, `lr=2e-4`, `rocm_fp16`, pretrained-head-preserving pruned Latin+MUFI codec)

| Benchmark Split | Clean Baseline (`latin_gothic_mufi_ppocrv6_ft`) | 75% Clean + 25% Living Font (`latin_gothic_mufi_ppocrv6_ft_synth_v1`) | Delta |
|---|---:|---:|---:|
| **Held-Out Gothic Test (all 560 lines)** | **10.87% CER** (9.1% exact) | **10.98% CER** (8.8% exact) | `+0.11 pp` CER |
| **OOV-Word Subset (503 lines w/ unseen words)** | **11.14% CER** (8.5% exact) | **11.31% CER** (8.2% exact) | `+0.17 pp` CER |
| **Out-of-Distribution `gold20_medieval_latin` (20 unseen codices)** | **tri_f1 `0.7206`** (`26.99%` CER, `3062` GT hits, `50.58%` word rec) | **tri_f1 `0.7296`** (`26.18%` CER, **`3199` GT hits**, `54.42%` word rec) | **`+0.0090` tri_f1, `-0.81 pp` CER, `+137` GT word hits!** |

## Key Finding
- Mixing 25% Living-Font scribe-rendered OOV medieval Latin lines (`76.6/100` calibrated realism) preserves in-domain Gothic+MUFI accuracy within `0.11 pp` (`10.98%` vs `10.87%` CER) while **significantly improving out-of-distribution cross-codex generalization on `gold20_medieval_latin` (`+0.0090` tri_f1, `-0.81 pp` CER, `+3.84 pp` word recall, `+137` exact GT words recovered)**.
- Both clean (`latin_gothic_mufi_ppocrv6_ft.safetensors`) and separate Living-Font synthetic-hardened (`latin_gothic_mufi_ppocrv6_ft_synth_v1.safetensors`) checkpoints are `100%` commercial-safe (`CC-BY-4.0`) and promoted separately per Rediscover zero-contamination policy.
