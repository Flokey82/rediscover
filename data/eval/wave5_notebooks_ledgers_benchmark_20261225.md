# Wave 5 Notebooks, Ledgers & Technical Scans CPU Benchmark (`2026-12-25`)

> **Hardware Discipline:** 100% CPU-only (`~/kraken-venv`, `threads=6`, `blla_wave7_commercial`, **zero GPU contention**).
> **Raw Output:** [wave5_benchmark_cpu.json](file:///c:/Users/Flervius/Dev/Rediscover/data/scans/diverse_stress_wave5/wave5_benchmark_cpu.json)

---

## Live Verification of `< 0.45` Multilingual Unicode-Script Rescue + Wave 5 (`N=4`)

With our BLLA parchment-padding fix inside `_default_multilingual_probe_scorer`, the `< 0.45` multilingual Unicode-script rescue delivered **3 live cross-script rescues across Waves 4 & 5**:
- **Wave 4 `Vat.ar.368` (*Bayāḍ wa-Riyāḍ* bifolium + waterwheel miniature + tape patch):** `syriac_codex (0.345)` → **`arabic_documentary (0.589)` ✅** (`purity=90.9%`, `conf=0.693`)
- **Wave 5 `b20053101` (1950 Virology Green Graph + Lined Lab Notebook):** `arabic_documentary (0.449)` → **`modern_cursive_19_20c (0.658)` ✅** (`purity=100%`, `conf=0.774`, read `"30 NI-50 / Ultsacentsfige / 1000 spos in 18.8 sec."`)
- **Wave 5 `b19080955` (1700/1701 Pocket Physician's Ledger w/ 90° Print Bleed-Through & Ink Blots):** `arabic_documentary (0.265)` → **`european_early_modern (0.533)` ✅** (`purity=100%`, `conf=0.627`)
- **Wave 3 `Vat.gr.1209 f.39` (3-col Greek minuscule):** Confirmed `greek_byzantine` (`purity=100%`, `conf=0.862`, `52` Greek letters, 0 false flip).

### Wave 5 Scorecard (`N=4` — Visual Top-1 `1/4` → Final Top-1 **`3/4 (75%)`**, Script Family **`4/4 (100%)`**)

| # | Manuscript & License | Visual → Final Route | Best CPU Recognizer & Evidence |
|---|---|---|---|
| 1 | **1950 Virology Ultracentrifuge Lab Notebook** (`wellcome_lab_nb_b20053101`, green graph left + lined right w/ margin, `CC-BY-4.0`) | `arabic_documentary (0.45)` → **`modern_cursive_19_20c (0.66)` ✅ (ML Rescue!)** | **`ppocrv6_multilingual` (`0.796`, `15.6s`)** read *"30 .I.50. / Ultsacentsfige van / Nims in M/50 borate p475 M/50 Kel."* — dramatically more faithful to scientific notation than overconfident `european_mccatmus` (`0.844` on *"Altacente prse oune / 140 boategls"*). |
| 2 | **1700/1701 Pocket Physician's Prescription Ledger** (`wellcome_ledger_b19080955`, written over recycled 90°-rotated printed leaf + ink blots, `PDM 1.0`) | `arabic_documentary (0.27)` → **`european_early_modern (0.53)` ✅ (ML Rescue!)** | `blla_wave7_commercial` segmented `41–42` horizontal handwritten lines **ignoring the 90° vertical print bleed-through!** `ppocrv6_multilingual` (`0.702`) read *"January ... 1700 ... (18) A"*, vs `european_vernacular_em_ft` (`0.728` on *"Jeryacy ... 1200"*). |
| 3 | **19c Blue-Paper Medical Lecture Notes** (`wellcome_lined_notes_b25354589`, *Allbutt's med / F.W. Mott — Nutrition / Hypertrophy*, `CC-BY-4.0`) | `german_kurrent (0.26)` *(Latin script confirmed `97.1%`)* | **`ppocrv6_multilingual` (`0.733`, `17.4s`)** read *"Nutrition / Allbutt's med). Feo. Mort / Aypertropka"* cleanly, beating overconfident `european_mccatmus` (`0.805` on *"Pubnition / Aelbretls med"*) & `german_kurrent_ft` (`0.719` on *"Statrtion"*). |
| 4 | **9c St. Gallen `Cod. Sang. 752` Herbal Medicine** (`ecodices_csg_0752`, *AD COLERA* rubrics, `CC-BY-NC-4.0`) | **`latin_medieval (0.98)` ✅** | **`latin_catmus`: `0.987` (`6.9s`, 3.9× faster!)** — verbatim Carolingian herbal remedies (*"Mala siluestria eduntur. Aqua in qua pruna agrestia cocta sunt bibitur..."*). |

---

## Cross-Wave Synthesis (Waves 1–5, `37` Diverse Wild Archival Scans)
- **VGSL/BiLSTM Overconfidence Pattern:** Across Waves 3, 4, and 5, older VGSL/BiLSTM recognizers (`arabic_muharaf`, `european_mccatmus`, `german_kurrent_ft`, `european_vernacular_em_ft`) routinely emit **higher raw CTC confidence on garbled output**, while **`PP-OCRv6` (`ppocrv6_multilingual`)** reads cleaner cursive, scientific fractions, dates, and faint ink — confirming **GPU-1 (`german_kurrent_ppocrv6_ft v2`)**, **GPU-4 (`arabic_naskh_ppocrv6_ft`)**, and **GPU-8 (`modern_cursive_ppocrv6_ft` trained with our new 10-style ruled/graph/Millimeterpapier/GZ/ledger + bleed-through synthetic generator)** as the highest-ROI GPU jobs once ROCm frees up.
- **BLLA Wave 7 Commercial Robustness:** Cleanly ignored giant watercolor portraits (`Geber MS.190`), waterwheel miniatures (`Bayāḍ wa-Riyāḍ`), green millimeter graph grids (`b20053101`), AND 90° vertical recycled-print bleed-through (`b19080955`)!
