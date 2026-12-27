# GPU-2: german_kanzlei_ppocrv6_ft v1 — Zero-Leakage A/B Scorecard

| Eval Pack | Model | tri_f1 | CER | Word Rec | GT Hits | sec/p |
|---|---|---:|---:|---:|---:|---:|
| gold12_german_kanzlei | german_kanzlei_ppocrv6_ft_cand | 0.6608 | 24.69% | 46.84% | 1413 | 24.5s |
| gold12_german_kanzlei | ppocrv6_multilingual_0shot | 0.7706 | 19.99% | 65.65% | 1989 | 23.3s |
| gold12_german_kanzlei | german_kanzlei_ft_bilstm | 0.7100 | 23.45% | 53.22% | 1614 | 11.9s |
| s13_eval_german_bbaw_kanzlei | german_kanzlei_ppocrv6_ft_cand | 0.9214 | 8.13% | 86.61% | 917 | 22.1s |
| s13_eval_german_bbaw_kanzlei | ppocrv6_multilingual_0shot | 0.7288 | 15.72% | 51.86% | 550 | 21.9s |
| s13_eval_german_bbaw_kanzlei | german_kanzlei_ft_bilstm | 0.9553 | 6.79% | 93.16% | 988 | 12.3s |
| s13_eval_german_bbaw_waterdamaged | german_kanzlei_ppocrv6_ft_cand | 0.8795 | 16.01% | 80.82% | 810 | 21.4s |
| s13_eval_german_bbaw_waterdamaged | ppocrv6_multilingual_0shot | 0.7392 | 21.56% | 54.53% | 546 | 21.3s |
| s13_eval_german_bbaw_waterdamaged | german_kanzlei_ft_bilstm | 0.9069 | 14.86% | 85.52% | 857 | 10.9s |
| s13_eval_german_icfhr2016 | german_kanzlei_ppocrv6_ft_cand | 0.8017 | 21.88% | 64.04% | 406 | 8.0s |
| s13_eval_german_icfhr2016 | ppocrv6_multilingual_0shot | 0.5975 | 29.75% | 38.53% | 245 | 8.1s |
| s13_eval_german_icfhr2016 | german_kanzlei_ft_bilstm | 0.6272 | 29.46% | 42.55% | 271 | 4.7s |
