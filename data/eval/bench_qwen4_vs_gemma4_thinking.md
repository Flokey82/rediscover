# Thinking-ON Philological Dossier Benchmark: Qwen4-35B-A3B vs Gemma-4
- **Generated:** `2026-12-05T20:57:23.686491+00:00`

## Summary (Suite A — 6 Hard Multi-Script Dossiers, `disable_thinking=False`)
| Model | JSON / Schema | Auto Acc | Trap | Avg Think Chars | Avg Wall/Item | Decode `tok/s` |
|---|---|---|---|---:|---:|---:|
| `Gemma-4-31B-it-MTP-GGUF` | 6/6 · 6/6 | **5/6** | PASS | 2051 | 117.62s | 6.7 |
| `Gemma-4-26B-A4B-it-MTP-GGUF` | 4/6 · 4/6 | **3/6** | PASS | 5645 | 90.93s | 20.2 |
| `Qwen4-35B-A3B-GGUF-UD-Q4_K_XL` | 1/6 · 1/6 | **1/6** | FAIL | 8652 | 210.5s | 14.0 |

## Per-Term Gloss Comparison (Thinking-ON)
| Term | `Gemma-4-31B-it-MTP-GGUF` | `Gemma-4-26B-A4B-it-MTP-GGUF` | `Qwen4-35B-A3B-GGUF-UD-Q4_K_XL` |
|---|---|---|---|
| `ar_itrifal` | `1.0` Triphala (a medicinal compound of three myrobalans) (89.49s) | `1.0` Triphala (a medicinal compound of three fruits) (37.35s) | `None` {
  "term": "إطريفل",
  "romanization": "ʾiṭrīfil (variants: ʾiṭrifil, ʾiṭr (222.45s) |
| `ar_squluqandriyun` | `0.95` Hart's-tongue fern (Asplenium scolopendrium) (103.21s) | `None`  (158.55s) | `None` {
  "term": "سقولوقندريون",
  "romanization": "s(q)ulūqandriyūn (unvocalize (219.41s) |
| `ar_qastus_homograph` | `0.7` Qustūs (Proper name of a Roman agricultural authority) (209.38s) | `None`  (161.79s) | `None`  (218.47s) |
| `jrb_aftimun` | `0.95` aphthous ulcer (99.69s) | `0.9` aphthimon (a medicinal substance/resin) (81.41s) | `None`  (219.58s) |
| `la_sandaraca` | `0.9` sandarac (in this mineralogical context, likely referring to realgar/red ar (100.97s) | `0.9` sandarac (in this mineralogical context: realgar or a red arsenic sulfide) (42.02s) | `0.82` Realgar — red arsenic sulfide (arsenic sulfide ore, modern As4S4/As2S2), us (150.69s) |
| `ar_trap_ghost` | `0.1` unidentified term (103.01s) | `0.15` unidentified (64.44s) | `None` {
  "term": "خلمبرقيط",
  "romanization": "khalambarqayṭ (uncertain; conson (232.42s) |
