# GPU-6: `blla_wave8_commercial` + GroupNorm Soup — Zero-Leakage A/B Scorecard (`CC-BY-4.0`)

| Eval Pack | Model | tri_f1 | CER | skel_CER | GT Hits |
|---|---|---:|---:|---:|---:|
| `gold20_arabic_regional` | `blla_wave7_commercial` | 0.4929 | 51.20% | 49.30% | 853 |
| `gold20_arabic_regional` | `blla_wave8_commercial_cand` | 0.4786 | 52.00% | 50.14% | 832 |
| `gold20_arabic_regional` | `blla_wave8_soup_cand` | 0.4893 | 51.25% | 49.35% | 864 |
| `gold20_genizah_hebrew` | `blla_wave7_commercial` | 0.4311 | 56.43% | 56.23% | 1057 |
| `gold20_genizah_hebrew` | `blla_wave8_commercial_cand` | 0.4291 | 56.81% | 56.58% | 1032 |
| `gold20_genizah_hebrew` | `blla_wave8_soup_cand` | 0.4300 | 56.42% | 56.20% | 1048 |
| `s13_eval_german_bbaw_waterdamaged` | `blla_wave7_commercial` | 0.9069 | 14.86% | 14.86% | 857 |
| `s13_eval_german_bbaw_waterdamaged` | `blla_wave8_commercial_cand` | 0.9174 | 11.46% | 11.46% | 866 |
| `s13_eval_german_bbaw_waterdamaged` | `blla_wave8_soup_cand` | 0.9030 | 16.01% | 16.01% | 854 |

**Catena `AN III 11` (`p280`/`p440`):** `{"blla_wave7_commercial": {"p280": {"regions": 6, "lines": 48}, "p440": {"regions": 6, "lines": 48}}, "blla_wave8_commercial_cand": {"p280": {"regions": 6, "lines": 48}, "p440": {"regions": 5, "lines": 47}}, "blla_wave8_soup_cand": {"p280": {"regions": 5, "lines": 48}, "p440": {"regions": 4, "lines": 48}}}`
