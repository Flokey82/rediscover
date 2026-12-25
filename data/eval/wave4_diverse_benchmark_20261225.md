# Wave 4 Multi-Hazard Diverse Archival CPU Benchmark (`2026-12-25`)

> **Hardware Discipline:** 100% CPU-only (`~/kraken-venv`, `threads=6`, `blla_wave7_commercial`, **zero GPU contention**).
> **Raw Output:** [wave4_benchmark_cpu.json](file:///c:/Users/Flervius/Dev/Rediscover/data/scans/diverse_stress_wave4/wave4_benchmark_cpu.json)

---

## Summary Table (`N=6` Multi-Hazard Unseen Wild Manuscripts)

`strip_institutional_footer_bar` achieved **`6/6` (100% precision & recall)** (stripped all 3 DigiVatLib banners, `0` false positives), `detect_bifolium_gutter` hit **`6/6`** (caught the 2-page *Bayāḍ wa-Riyāḍ* spread), and `blla_wave7_commercial` cleanly segmented text around giant watercolor illuminations (`MS.190` Geber portrait & `Vat.ar.368` waterwheel miniature).

| # | Manuscript & License | Stage-0 | Visual → Tie-Breaker Route | Best CPU Recognizer & Metrics | Verified Transcribed Evidence (English Gloss) |
|---|---|---|---|---|---|
| 1 | **Wienbibliothek Johann Strauss II Letter** (`wbr_letter_2043114`, faint ink + illuminated `JS` monogram, `PDM 1.0`) | `dmg=40`, `1-col` | `em (0.39)` → `em` *(Top-2 `german_kurrent`)* | **`ppocrv6_multilingual`: `0.841`** (`20L`, `22.4s`) vs `german_kurrent_ft`: `0.604` | *"J.N. 8696 — Euer Excellenz! Als mir Dr. Steiner schon vor einigen Tagen flüchtig mittheilte..."* (**8-for-8** proof `ppocrv6_multilingual` beats Kurrent `v1`!) |
| 2 | **DigiVatLib Babylonian Talmud *Sotah*** (`MSS_Vat.ebr.110`, 2-col Ashkenazi Rabbinic Hebrew, `DigiVatLib-NC`) | `footer✅`, `2-col` | `hebrew_genizah (0.60)` *(Top-2 `hebrew_square_rashi_print`)* | **`ppocrv6_multilingual`: `0.972`** (`60L`, `36.9s`); **`hebrew_codex_biblia_ft`: `0.963`** (`10.2s`, **3.6× faster!**) | *Mishnah Sotah 2:1: "All meal-offerings require oil and frankincense, whereas this one requires neither... all come from wheat, whereas this comes from barley"* |
| 3 | **St. Gallen `Cod. Sang. 878`** (9c Walahfrid Strabo autograph *Vademecum*, torn bottom edge, `CC-BY-NC-4.0`) | `dmg=54`, `1-col` | **`latin_medieval (0.98)` ✅** | **`latin_catmus`: `0.962`** (`33L`, **`8.7s`**) vs `ppocrv6_multilingual`: `0.955` (`32.5s`) | *9c Latin grammar of defective verbs ("cedo, ave, salve, fore, sis, infit, sodes, ferit, amabo") with MUFI abbreviations (`Plusꝗpf`, `cũ`, `ñ poss̃`, `⁊`)!* |
| 4 | **DigiVatLib Ottoman Turkish Sufi Codex** (`MSS_Vat.turc.25`, framed + facing edge + rubrics, `DigiVatLib-NC`) | `footer✅`, `dmg=74` | `arabic_maghrebi (0.25)` → **`ottoman_riqah (0.58)` ✅ (TB FLIP!)** | **`ppocrv6_multilingual`: `0.865`** (`24L`, `16.2s`) vs `ottoman_riqah_ppocrv6_ft`: `0.815` (`15.5s`) | *"صورتده نيجه قريب اولنلر / اى نيجه بعيد جسم اوركم"* (Ottoman verse + *Abū Bakr ibn Shaʿbān* biography — classical Ottoman *Naskh* beat *Riqʿa*-only FT!) |
| 5 | **DigiVatLib 13c *Ḥadīth Bayāḍ wa-Riyāḍ*** (`MSS_Vat.ar.368`, Andalusi/Maghrebi bifolium + waterwheel miniature + conservation tape patch!, `DigiVatLib-NC`) | `footer✅`, `bifolium✅`, `2-col` | `syriac_codex (0.35)` *(Arabic beat Syriac `0.480` vs `0.442`, missed `0.04` margin by `0.002`!)* | **`ppocrv6_multilingual`: `0.790`** (`33L`, `27.2s`) vs `arabic_documentary_ft`: `0.671` | *"وَافحعتاه من الهوى وَنكاله / واستل سيفًا..."* (13th-c. Andalusi love verse read right next to miniature & paper tape patch!) |
| 6 | **Wellcome `MS.190` Illustrated Geber Alchemy** (`b19177240`, 16c watercolor Geber portrait taking 80% of page + 3 Latin header lines, `PDM 1.0`) | `dmg=40`, `1-col` | `arabic_documentary (0.20)` → **`german_kanzlei (0.31)` (TB FLIP Arabic→Latin ✅)** | **`ppocrv6_multilingual`: `0.917`** (`6L`, `9.5s`) vs `western_early_modern_ft`: `0.857` (`6.6s`) | *"Vos alchimistae fillij attendite & Videte res subscriptas. p.ᵐa materia rem ex qua trahitꝰ res lapidis..."* (BLLA cleanly ignored Geber's full-page portrait!) |

---

## Key Engineering Actions from Wave 4
1. **Immediate CPU Bug Fix Applied ([script_router.py](file:///c:/Users/Flervius/Dev/Rediscover/src/rediscover/ocr/script_router.py#L2360-L2400)):** Caught that `_default_multilingual_probe_scorer` passed `legacy_segment=True` to `ppocrv6_multilingual`, causing the `< 0.45` multilingual Unicode-script probe to fail silently on `Vat.ar.368` (instead of reading 100% Unicode Arabic and flipping `syriac_codex → arabic_maghrebi`!). Switched it to `seg_model_path=blla_wave7_commercial` (`legacy_segment=False`).
2. **8-for-8 Austrian Kurrent Validation:** Johann Strauss II's faint-ink Hietzing letter (`wbr_letter_2043114`) is the **8th consecutive unseen Austrian Kurrent manuscript** where stock `ppocrv6_multilingual` (`0.841`) crushed `german_kurrent_ft` (`0.604`) — further validating **GPU-1 (`german_kurrent_ppocrv6_ft v2` + faint-ink washout + bleed-through synth)**.
3. **New GPU-7 Candidate — `ottoman_bookhand_naskh` mix in `ottoman_riqah_ppocrv6_ft v2`:** On classical Ottoman *Naskh*/*Taʿlīq* bookhand (`Vat.turc.25`), `ppocrv6_multilingual` (`0.865`) outperformed *Riqʿa*-focused `ottoman_riqah_ppocrv6_ft` (`0.815`). Mixing Ottoman *Naskh* bookhand into `v2` will cover both chancery *Riqʿa* and classical Ottoman codices.
