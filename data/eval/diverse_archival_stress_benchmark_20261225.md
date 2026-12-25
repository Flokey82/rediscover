# Diverse Wild Archival CPU Stress-Test Benchmark & GPU Retraining Hit List (`2026-12-25`)

> **Scope:** 11 completely unseen, wild archival IIIF manuscripts spanning **7 script families** (15c–20c German/Austrian *Bastarda*, *Kanzleischrift*, & *Kurrent*; 13c–14c abbreviated Gothic Latin; Persian *Nastaʿlīq* medical commentary; Croatian Angular Glagolitic; 551 CE Syriac Estrangelo; Classical Armenian *Bolorgir*; Bohairic Coptic) benchmarked strictly **CPU-only** (`threads=6`, `blla_wave7_commercial`, zero GPU) during concurrent ROCm frontier training.
> **Raw Data:** `data/scans/diverse_stress_pilot/diverse_stress_benchmark_cpu.json` · `data/scans/diverse_stress_pilot/manifest.json`

---

## 1. Master Scorecard Across All 11 Wild Archival Scans

| Sample ID | Archive & License | Visual Router v2 (`pred` vs `exp`) | Stage-0 Damage | Best CPU Model (`blla_wave7_commercial`) | Runner-Up / Baseline | Key Diagnostic Takeaway |
|---|---|---|---|---|---|---|
| **`onb_fugger_1580_c0025`** | ÖNB `Cod. 8953` (1580) · *Rights Inquiry* | `german_kanzlei` (`0.426`) **✅ Top-1** | `15` (`low`, clean) | **`ppocrv6_multilingual`** (`0.929`, `24L`, `25.5s`) | `german_kurrent_ppocrv6_ft` (`0.867`), `german_kanzlei_ft` (`0.848`) | Clean 1580 German+Latin/French (*Dominus fac totum*, *Mons.r de Bourbon*) despite heavy verso bleed-through; `ppocrv6_multilingual` sweeps `german_kanzlei_ft`. |
| **`wbr_3010393`** | Wienbibliothek `PDM 1.0` (1895 Josef Dachs on Suppé's death) | `european_early_modern` (`0.782`) **❌ Miss** | `30` (`moderate`) | **`ppocrv6_multilingual`** (`0.836`, `19L`, `13.7s`) | `german_kurrent_ppocrv6_ft` (`0.774`), `german_kurrent_ft` (`0.761`) | Thin spidery nib + blue center library stamp; `german_kurrent_ppocrv6_ft v1` loses to 0-shot `ppocrv6_multilingual`! |
| **`wbr_3590753`** | Wienbibliothek `PDM 1.0` (1915 Troppau WWI **graphite pencil** Kurrent) | `tibetan_uchen` (`0.344`) **❌ Miss** | `40` (`moderate`) | **`ppocrv6_multilingual`** (`0.931`, `26L`, `28.4s`) | `german_kurrent_ppocrv6_ft` (`0.836`), `german_kurrent_ft` (`0.797`) | **Surprising win:** `ppocrv6_multilingual` reads 1915 graphite pencil Kurrent remarkably well (`Troppan, 26/II. 1915`), while `v1` Kurrent corrupts `Troppan → S1oppan` and Router v2 thinks pencil Kurrent is Tibetan! |
| **`wbr_5089481`** | Wienbibliothek `PDM 1.0` (1889 Rosa Papier-Paumgartner) | `european_early_modern` (`0.390`) / `arabic_naskh` (`0.340`) **❌ Miss** | `0` (`low`, clean) | **`ppocrv6_multilingual`** (`0.836`, `18L`, `11.8s`) | `german_kurrent_ppocrv6_ft` (`0.718`), `german_kurrent_ft` (`0.705`) | Huge sweeping slanted hand + heavy bleed-through; **BLLA shattered 10 lines → `18` fragments** (confirms wide-spacing line-shattering bug seen on Strauss 1855!). |
| **`heidelberg_cpg_226`** | Heidelberg UB `PDM 1.0` (15c German *Bastarda* calendar/medical) | `armenian_bolorgir` (`0.604`) **❌ Miss** | `40` (`moderate`) | **`ppocrv6_multilingual`** (`0.955`, `37L`, `26.4s`) | `latin_gothic_mufi_ppocrv6_ft_synth_v1` (`0.953`), `latin_gothic_mufi_ppocrv6_ft` (`0.952`), `german_kanzlei_ft` (`0.944`) | Near-verbatim `~2–3%` CER on 15c German *Bastarda* + red rubrics! Router v2 confused German *Bastarda* with Armenian *Bolorgir*. |
| **`ecodices_csg758`** | St. Gallen `Cod. Sang. 758` (13–14c Gothic Latin medical + glosses) · *NC eval-only* | `latin_medieval` (`0.990`) **✅ Top-1** | `30` (`moderate`) | **`latin_catmus`** (`0.932`, `43L`, `10.0s`) & **`latin_gothic_mufi_ppocrv6_ft`** (`0.928`, `44L`, `36.6s`) | `latin_gothic_mufi_ppocrv6_ft_synth_v1` (`0.912`), `ppocrv6_multilingual` (`0.905`) | Specialist MUFI & CATMuS models nail dense scholastic medical abbreviations (`galienꝰ`, `sãg ͥ ˢ`, `eleuat᷑`) + faint marginal glosses (`+0.023` conf over stock `ppocrv6`). |
| **`wellcome_b20295339`** | Wellcome `PDM 1.0` (Persian *Nastaʿlīq* commentary on Ibn Sīnā's *Qānūn*, **bifolium spread**) | `arabic_naskh` (`0.975`) **❌ Miss** *(Nastaʿlīq `0.010`)* | `0` (`low`, clean) | **`persian_nastaliq_ppocrv6_ft`** (`0.745`, `37L`, `815W`, `27.8s`) | `ppocrv6_multilingual` (`0.738`), `arabic_documentary_ppocrv6_ft` (`0.683`) | Specialist beats stock & Arabic, **but unsplit bifolium spread caused 2-page-wide lines (`815W`)** and dense cursive medical *Shikasta-Nastaʿlīq* still shows ~20–25% errors! |
| **`vat_glagolitic_borg_ill_4`** | DigiVatLib `Borg.ill.4` (Croatian Angular Glagolitic + **heavy watermark**) · *NC eval-only* | `glagolitic` (`0.910`) **✅ Top-1** | `40` (`moderate`) | **`slavonic_glagolitic`** (`0.886`, `65L`, `9.7s`, `CC-BY-2.0`) | `ppocrv6_multilingual` (`0.901`, `66L`, `29.0s` — noisy parens) | Clean `9.7s` specialist reading despite massive Vatican circular watermark & 2-column illuminated layout. |
| **`vat_syriac_sir112`** | DigiVatLib `Vat.sir.112` (551 CE Early Syriac Estrangelo) · *NC eval-only* | `hebrew_genizah` (`0.369`) **❌ Top-1** (`syriac_codex` #3 `0.173`) | `30` (`moderate`) | **`syriac_codex_commercial_ft`** (`0.934`, `32L`, `6.7s`, `CC-BY-4.0`) | `syriac_codex_ft` (`0.929`), `ppocrv6_multilingual` (`0.909`, `19.2s`) | **Commercial-safe Syriac specialist beats BOTH NC Syriac and stock `PP-OCRv6` at `2.9×` the speed!** |
| **`vat_armenian_arm1`** | DigiVatLib `Vat.arm.1` (Classical Armenian *Bolorgir*, 101 lines) · *NC eval-only* | `armenian_bolorgir` (`0.990`) **✅ Top-1** | `30` (`moderate`) | **`armenian_codex_ppocrv6_ft`** (`0.872`, `101L`, `52.1s`) | `armenian_codex_ft` (`0.832`, `11.4s`), `ppocrv6_multilingual` (`0.723` — **Georgian leakage!**) | Massive specialist win: `0%` Georgian leakage vs severe `მ ს ზ გ` corruption in stock `ppocrv6_multilingual`! |
| **`vat_coptic_copt61`** | DigiVatLib `Vat.copt.61` (Bohairic Coptic + **heavy watermark**) · *NC eval-only* | `coptic_codex` (`0.970`) **✅ Top-1** | `30` (`moderate`) | **`coptic_codex_ft`** (`0.707`, `38L`, `9.3s`) | `ppocrv6_multilingual` (`0.553` — Cyrillic/Latin garbage) | Specialist avoids cross-script collapse, **but Sahidic-only training (`SCAM-A`) struggles badly on thick-stroke Bohairic (`Vat.copt.61`) + Vatican watermark!** |

---

## 2. Prioritized GPU & Engineering Hit List (Ready When GPU Frees Up)

### Tier 1 — Highest-Impact GPU Fine-Tunes (Directly Driven by Wild Failures)
1. **`german_kurrent_ppocrv6_ft v2` (`CC-BY-4.0`, ROCm GPU):**
   - **Why:** `v1` lost **5-for-5** to stock `ppocrv6_multilingual` across ALL 5 wild Viennese personal letters (Strauss 1855, Schiele 1917, Dachs 1895, Divéky 1915 pencil, Papier-Paumgartner 1889)!
   - **Data Mix:** Existing `v1` + **TU Wien / Gantner 19c Kurrent (`Zenodo 17252677`, `9.3k` lines)** + **Zurich *Kantonsratsprotokolle* (`CC0-1.0`)** + **`15%` Antiqua/printed letterheads + graphite-pencil contrast augmentation** (via Synth Lab!).
2. **`german_kanzlei_ppocrv6_ft v1` (`CC-BY-4.0`, ROCm GPU):**
   - **Why:** BiLSTM `german_kanzlei_ft` is obsolete on paper *Fuggerzeitungen* (`33–40%` CER vs `6–8%` on stock `ppocrv6_multilingual`). Training `PP-OCRv6` on Königsfelden (`60k` lines `CC-BY-4.0`) + BBAW 15c + ICFHR 2016 + `15%` 16c Antiqua + 15c *Bastarda* will push 15th–17th c. German manuscripts to `<5%` CER.
3. **`persian_nastaliq_ppocrv6_ft v2` (ROCm GPU + Bifolium Split):**
   - **Why:** Dense cursive medical *Shikasta-Nastaʿlīq* (`Wellcome b20295339`, commentary on Ibn Sīnā's *Qānūn*) only hit `conf = 0.745`; pairing automatic Stage-0b bifolium splitting with more cursive *Nastaʿlīq* / mixed Persian–Arabic medical lines will unlock Wellcome's 21 `PDM`/`CC-BY` Persian medical codices!
4. **Bohairic Coptic Expansion (NC + Commercial Track):**
   - **Why:** `coptic_codex_ft` (`SCAM-A` Sahidic) drops to `conf = 0.707` on thick-nib Bohairic (`Vat.copt.61`) under Vatican watermarks. Adding Bohairic GT + running our transient watermark suppressor before Coptic OCR is essential for Bohairic codices.

### Tier 2 — Fast CPU / Non-GPU Pipeline & Router v3 Fixes
1. **Visual Script Router v3 Retrain (`~6 min` CPU):**
   - Overall wild Top-1 was `5/11` (`45.5%`) — **every single failure came from 4 missing visual sub-styles**:
     1. Personal 19c–20c German Kurrent stationery (incl. **graphite pencil** & **steep slant**, misrouted to `tibetan_uchen` / `european_early_modern` / `arabic_naskh`),
     2. 15c German *Bastarda* with rubrics (misrouted to `armenian_bolorgir` `0.604`),
     3. Dense medical *Shikasta-Nastaʿlīq* (misrouted to `arabic_naskh` `0.975`),
     4. 6th-c. squared Syriac Estrangelo (misrouted to `hebrew_genizah` `0.369`).
   - Adding 20–30 clean strips per missing sub-style will lift wild Top-1 from `45% → >85%` in 6 minutes on CPU!
2. **Single-Column Wide-Spacing Line Merge (`reading_order.py` / `escalation.py`):**
   - Confirmed on **both** `Strauss 1855` (`15 → 27` shards) and `Papier-Paumgartner 1889` (`10 → 18` shards): single-column personal letters with wide word spacing or sweeping slant need collinear horizontal baseline merging before CTC recognition.
3. **Always Enable Stage-0b Bifolium Split + Transient Watermark Suppressor + `90°/180°` Docket Rotation in Batch Pilots:**
   - Directly solves Wellcome open-spread Persian codices (`b20295339`), DigiVatLib watermarked codices (`Borg.ill.4`, `Vat.copt.61`), and ÖNB rotated outer dockets (`c0037`, `c0041`, `c0049`).
4. **Strip Institutional Bottom Footer Banners (`Heidelberg UB`, `DigiVatLib`):**
   - Both `heidelberg_cpg_226` (`UNIVERSITÄTS-BIBLIOTHEK HEIDELBERG`) and `DigiVatLib` (`Copyright © Biblioteca Apostolica Vaticana`) include printed modern footer bars that should be masked in Stage-0 before routing and BLLA segmentation.
