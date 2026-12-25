# Austrian & Habsburg HTR Improvement Recommendations (*Kurrent* & *Kanzleischrift*)

> **Origin:** Empirical audit on live ÖNB *Fuggerzeitungen* (`Cod. 8949`, `Cod. 8952`) and Wienbibliothek Digital `PDM 1.0` *Korrespondenzen* (`Johann Strauss II` 1855, `Egon Schiele` 1917), evaluated CPU-only with `blla_wave7_commercial` (`2026-12-25`).
> **Note:** Kept in `data/eval/` to respect active frontier training boundaries; merge into `OCR_ROADMAP.md` and `docs/CORPUS_AND_LICENSE_ATLAS.md` once concurrent GPU training finishes.

---

## 1. Empirical Baseline Findings (What Worked vs. Where Models Failed)

| Target Domain | Stock `ppocrv6_multilingual` (`Apache-2.0`) | Current Specialist | Root-Cause Bottleneck |
|---|---|---|---|
| **16c German *Kanzleischrift* (*Fuggerzeitungen* `Cod. 8952`)** | **`6.10%–8.37%` CER** (`conf 0.91–0.94`) | `german_kanzlei_ft` (BiLSTM): `33.7%–40.6%` CER<br>`german_kurrent_ppocrv6_ft`: `8.9%–16.3%` CER | 1D-BiLSTM collapses on paper *Kanzleischrift* + inline Antiqua code-switching; stock `PP-OCRv6` already excels except calligraphic capitals (`G/P → B`) and clipped sweeping left-margin initials (`D`). |
| **16c Italian *Avvisi* (*Fuggerzeitungen* `Cod. 8949`)** | **`7.82%` CER** (`conf 0.938`, 680 words) | `european_vernacular_em_commercial_ft`: `17.84%` CER | Stock `PP-OCRv6` already production-ready; minor errors on 16c chancery abbreviations (`cap.o`, `Sig.r`, `m.to`, `S. S.ta`). |
| **19c Viennese Personal *Kurrent* (`Strauss II` 1855)** | **~18–22% CER** (`conf 0.876`) | `german_kurrent_ppocrv6_ft`: `conf 0.737`<br>`german_kurrent_ft`: `conf 0.723` | **1) BLLA line-shattering** (`15` true lines → `27` 1-word shards on wide-spaced personal stationery); **2) Ledger overfitting** (current Kurrent model trained primarily on neat Swiss/Saxon ledgers, not rapid personal letters); **3) Inline Latin *Fremdwortschreibung*** (`Introduktion`, `Exemplare`, `Coda`, `Libelle`). |
| **20c Artistic/Expressive *Kurrent* (`Schiele` 1917 letter & card)** | **`26.14%` CER** (letter; `0%` on letterhead) · Collapse on card | `german_kurrent_ppocrv6_ft`: `33.43%` CER *(corrupted printed letterhead!)* | Current Kurrent fine-tune catastrophically forgets printed/Antiqua capitals (`EGON SCHIELE` → `E0oN ScHELe`) and lacks expressive/thick-nib personal hands; extreme vertically colliding folded cards need VLM/human escalation. |

---

## 2. Prioritized Recommendations (Ranked by ROI)

### P0 — Train `german_kurrent_ppocrv6_ft v2` (`CC-BY-4.0` Commercial-Safe, Personal-Letter Diversity + Antiqua/Print Retention)
- **Why:** Current `v1` (`7.4k` lines: Basel *Grundbuch* + Dresden 1673 + Swiss Federal Council) is ledger-heavy and forgot Antiqua/printed capitals, causing it to **lose** to 0-shot `ppocrv6_multilingual` on real Viennese personal letters (`33.4%` vs `26.1%` CER).
- **Recommended Training Mix (All Fresh from `pp-ocrv6-medium.safetensors`, `CC-BY-4.0` / `CC0` / `MIT` only):**
  1. **Existing `v1` Core (`~7,400` lines):** Basel *Grundbuch* (`MIT`), Dresden 1673 (`CC-BY-4.0`), Swiss Federal Council 1848–1903 (`CC-BY-4.0`).
  2. **Add TU Wien / Myriam Gantner 19c German Kurrent (`Zenodo 17252677`, `9,317` lines):** Directly adds Bavarian & Habsburg correspondence hands (including Maria Theresia letters!) — verify exact Zenodo image+annotation license before ingesting into commercial weights.
  3. **Add Zurich *Kantonsratsprotokolle* 1803–1898 (`staatsarchiv-zh/image-text_zh-kantonsratsprotokolle_xix`, `CC0-1.0`):** Massive pure-`CC0` 19th-c. cursive Kurrent diversity.
  4. **Anti-Forgetting Antiqua & Printed Letterhead Mix (`~10–15%` of batch):** Include clean `CC-BY`/`CC0` 19th-c. Latin cursive & Antiqua/Fraktur print lines (e.g., from `CATMuS/modern` `CC-BY-4.0` + `OCR-D` / `Heidelberg` print) so the model stops corrupting printed Viennese letterheads and inline Latin loanwords (*Fremdwortschreibung* like `Introduktion`, `Exemplare`, `Coda`).
  5. **Keep Full Latin+German Pruned Codec & Gentle LR:** Follow `docs/FINETUNING_RECIPE.md` (warm-head codec pruning preserving uppercase Antiqua + German `äöüßſ` + digits + punctuation, `lr=1.5e-4`, `4–6` epochs `16-mixed` on ROCm GPU).
  6. **Separate Living-Font OOV Variant (`german_kurrent_ppocrv6_ft_synth_v1`):** Blend `~20–25%` OOV lines rendered from our `CC-BY-4.0` `german_kurrent_dresden_ccby` (plus a newly harvested 19c personal-letter bank) with vertical ascender/descender overlap and purple/iron-gall ink tinting.
- **Expected Impact:** Cuts personal Viennese Kurrent CER by **8–15 pp** (`26–33% → 12–18%`) while keeping printed letterheads and Latin loanwords intact.

### P1 — Train `german_kanzlei_ppocrv6_ft` (`CC-BY-4.0` Commercial-Safe)
- **Why:** Our 1D-BiLSTM `german_kanzlei_ft` scored `33.7%–40.6%` CER on 1579 *Fuggerzeitungen*, while 0-shot `ppocrv6_multilingual` already scored `6.1%–8.4%` CER. Fine-tuning `PP-OCRv6` specifically on 15th–17th c. German chancery + mixed Antiqua will push *Fuggerzeitungen* & Monasterium charters into the **3–5% CER** range!
- **Recommended Training Mix (`CC-BY-4.0`):**
  - Full **Königsfelden Charters (`Zenodo 5179361`, `60,000` lines, `CC-BY-4.0` — balanced sample `~10–15k` lines)** + **BBAW Regesta Imperii 15c (`21257167`)** + **BBAW Water-Damaged (`21438740`)** + **ICFHR 2016 *Ratsprotokolle* (`1297399`)** + **`~15%` 16c Humanist Latin/Italian (`em_gwalther_16c_humanist` + `CATMuS/modern`)** so mid-line Antiqua proper names (`Duca de Alanzon`, `Mons.or della Mota`) stay razor-sharp!
- **Expected Impact:** Eliminates calligraphic `G/P → B` confusion (`Graf`, `Prinz`, `Parma`) and reaches `<5%` CER on 16th–17th c. Habsburg chancery and *Fuggerzeitungen*.

### P2 — Single-Column Wide-Spacing Line Merge & Calligraphic Initial Margin Padding (Layout / BLLA)
- **Bug Observed on `wbr_2043130_p01.jpg` (Strauss 1855):** `blla_wave7_commercial` split 15 wide-spaced personal letter lines into `27` 1-word fragments (`Liebster` | `framn` | `Fabiger`), destroying sequence context for CTC decoding.
- **Bug Observed on `Cod_8952_c0042/43` (*Fuggerzeitungen*):** Large ornate left-margin calligraphic initials (`D` in `Die`/`Der`) were clipped outside the baseline start point (`Die` → `in`).
- **Recommended Fix (Post-BLLA Geometry Pass for Single-Column Letters):**
  1. When `reading_order.py` confirms `layout_mode == "single_column"`, merge horizontally separated baseline fragments whose vertical baseline offset is `< 0.35 × median_line_height`, horizontal gap is `< 3.5 × median_line_height`, and no vertical ruling/column valley exists between them (strictly gated on single-column mode so 2-column codices and tables are never merged!).
  2. Extend baseline start/end bounds slightly leftward (`~0.8 × line_height` when dark connected components touch the baseline left edge) to capture sweeping calligraphic paragraph initials (`D`, `V`, `S`).

### P3 — Correspondence Pipeline Guardrails & Router v3 Updates
- **Archive-Metadata Routing Priors (Already Implemented in `src/rediscover/social/correspondence.py`):** Use `constrain_route_by_archive_prior()` whenever OAI-PMH / MARC metadata identifies an archive (`fuggerzeitungen`, `wienbibliothek_kurrent`, `prize_papers`).
- **Router v3 Paper-Correspondence Retrain:** Add 16th-c. German *Kanzleischrift* paper strips and 19th-c. personal Kurrent stationery strips (from `CC0`/`CC-BY` sets like Zurich `CC0` + TU Wien) so blind routing stops confusing personal Kurrent with `arabic_naskh` / `greek_uncial` and 16th-c. paper *Kanzleischrift* with `western_humanist_16c`.
- **Blank / Flyleaf / 90°-Docket Gate:** Pair our newly fixed `probe_contrast_uniformity(..., is_likely_blank)` with orientation-layer detection so bound volumes (`1,000+` canvases) automatically skip blank versos and auto-rotate `90°` folded-letter archival dockets (like `Cod_8952_c0015.jpg`) before OCR.
- **Extreme Outlier Escalation (e.g., Schiele Folded Card `wbr_1861236_p01`):** When mean CTC confidence `< 0.65` and line-count/word-count collapses, auto-route to Stage 4 (`needs_investigation`) or VLM/human review rather than polluting automated correspondence exports.

---

## 3. Zero-Leakage Austrian Evaluation Pack Plan
Before training `german_kurrent_ppocrv6_ft v2` or `german_kanzlei_ppocrv6_ft`, create two small, permanently quarantined held-out benchmark packs:
1. **`gold10_austrian_kurrent_personal`** (10 unseen `PDM 1.0` Wienbibliothek / TU Wien personal letters spanning 1820–1918, including letterheads & *Fremdwortschreibung*).
2. **`gold10_fuggerzeitungen_16c`** (10 unseen ÖNB *Fuggerzeitungen* folios — 7 German *Kanzleischrift* + 3 Italian *avvisi* — strictly eval-only, zero training use!).
