# Priority Re-Examination Queue (`Gemma-4-26B-A4B` → Dense `Gemma-4-31B-it-MTP-GGUF`)

- **Generated (UTC):** 2026-12-12T23:46:44.195660+00:00
- **Total Substantive Lightweight-MoE Dossiers Queued:** `1,437`

## Tier Summary

| Tier | Criteria | Count | Cumulative | Domain Breakdown | Est. Time (`31B-MTP` ~100s/item) |
|---|---|---:|---:|---|---|
| **P0** | `doc_count >= 5` & (mystery / non-high conf / homograph) | **1** | 1 | `{'arabic_premodern': 1}` | ~0.0 h |
| **P1** | Remaining `doc_count >= 5` substantive unmatched | **2** | 3 | `{'greek_ancient': 2}` | ~0.1 h (P0+P1) |
| **P2** | `doc_count` 3–4 substantive unmatched | **38** | 41 | `{'arabic_premodern': 15, 'greek_ancient': 23}` | ~1.1 h (P0–P2) |
| **P3** | `doc_count <= 2` (mysteries prioritized) | **1396** | 1437 | `{'arabic_premodern': 430, 'greek_ancient': 258, 'latin_medieval': 260, 'sanskrit_ayurveda': 448}` | Multi-session |

## P0 Immediate Citation-Risk Queue (1 Clusters)

| # | Domain | Term (Script) | Romanization | Docs | Dict | Current `26B-A4B` Gloss | Risk Reasons |
|---:|---|---|---|---:|---|---|---|
| 1 | `arabic_premodern` | دمسيرين | `Damsīrīn` | 5 | `unattested` | Damsīrīn — likely a legal/commercial term for 'stipulations' or 'conditi | `high_witness(5 docs), is_mystery, conf=low` |
