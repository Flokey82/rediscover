# Rediscover Archival Series Completion Tracker

> **Canonical ledger of multi-volume archival series we have partially or fully transcribed — tracking exact completed volumes, known untranscribed sibling volumes, verified licenses, and next candidates so we can systematically complete whole series over time.**
>
> **Living Document Rule:** Whenever a campaign transcribes one or more volumes belonging to a larger multi-volume archival series, register the series here (and set `series_completion` in `projects/<slug>/project.yaml`) so partial series never get forgotten.

---

## 1. Completed Series (`100%`)

| Series | Holding Archive | Span | Completed / Total | Image License | Layer 1 HTR Release | Layer 2 (`EN` + `DE`) Status |
|---|---|---|---:|---|---|---|
| **ÖNB *Fuggerzeitungen*** (`Cod. 8949–8975`) | Österreichische Nationalbibliothek (ÖNB), Vienna | `1568–1605` | **`27 / 27` (100%)** · `39,457` canvases · `6.03M` words | Institutional (zero-image release) | [Zenodo `10.5281/zenodo.25727828`](https://doi.org/10.5281/zenodo.25727828) · [HF `frohrweck/fuggerzeitungen-htr`](https://huggingface.co/datasets/frohrweck/fuggerzeitungen-htr) | `Cod. 8949` complete (`EN` + Social Graph); Vols. 2–27 queued after bavarikon |

---

## 2. Partial Series (Sibling Volumes Available to Complete!)

### 2.1 Stadtarchiv Wasserburg am Inn — *Ratsprotokolle* (Town Council Minutes)
- **Archive & Portal:** Stadtarchiv Wasserburg am Inn via [bavarikon](https://www.bavarikon.de/)
- **Rights:** **`PDM 1.0`** scans + **`CC0 1.0`** metadata (100% Public Domain!)
- **Best Specialist:** `german_kanzlei_commercial_ppocrv6_ft` (`CC-BY-4.0`, `~5–8%` visual CER, `0.9483` mean conf)
- **Completed (`1` volume):**
  - `1620` — `bav:AWA-AKT-00000BAV80038194` (`354` pp · `79,175` words · `0.9483` conf) — **HTR DONE**, Layer 2 (`EN` + `DE`) queued
- **Known Untranscribed Sibling Volumes:**
  - `1557` — `bav:AWA-AKT-00000BAV80038183` (`304` pp, `PDM 1.0`)
  - `1564` — `bav:AWA-AKT-00000BAV80038316` (`360` pp, `PDM 1.0`)
  - *(Additional 16th–17th c. Wasserburg Ratsprotokolle digitized on bavarikon — scout full `AWA-AKT` series index before full-series run!)*

### 2.2 Stadtarchiv Wasserburg am Inn — *Wendelbücher des Stadtgerichts* (Misdemeanor & Fine Ledgers)
- **Archive & Portal:** Stadtarchiv Wasserburg am Inn via [bavarikon](https://www.bavarikon.de/)
- **Rights:** **`PDM 1.0`** scans + **`CC0 1.0`** metadata (100% Public Domain!)
- **Best Specialist:** `german_kanzlei_commercial_ppocrv6_ft` (`CC-BY-4.0`, `0.9177` mean conf)
- **Completed (`1` volume):**
  - `1598–1612` — `bav:AWA-AKT-00000BAV80039005` (`490` pp · `32,847` words · `0.9177` conf) — **HTR DONE**, Layer 2 (`EN` + `DE`) queued
- **Known Untranscribed Sibling Volumes:**
  - *(Scout full Wasserburg *Wendelbücher* series on bavarikon for pre-1598 and post-1612 ledger volumes to build a continuous multi-decade small-town crime & fine timeline!)*

### 2.3 Hofmark Brandstetten — *Brief- und Verhörprotokolle* (Manor-Court Deeds & Interrogations)
- **Archive & Portal:** Stadtarchiv Wasserburg am Inn via [bavarikon](https://www.bavarikon.de/)
- **Rights:** **`PDM 1.0`** scans + **`CC0 1.0`** metadata (100% Public Domain!)
- **Best Specialist:** `german_kurrent_ppocrv6_ft` (`CC-BY-SA-4.0`, `~3–5%` visual CER, `0.9436` mean conf)
- **Completed (`1` volume):**
  - `1762–1799` — `bav:AWA-AKT-00000BAV80039019` (`274` pp · `27,617` words · `0.9436` conf) — **HTR DONE**, Layer 2 (`EN` + `DE`) queued
- **Known Untranscribed Sibling Volumes:**
  - *(Check bavarikon for earlier pre-1762 or neighboring Hofmark manor-court books in the Wasserburg / Edling district.)*

### 2.4 *Akten zur Geschichte des bairischen Bauernaufstandes 1705/06* (Complete 3-Part Edition — Completing Now!)
- **Archive & Portal:** Bayerische Staatsbibliothek (BSB / MDZ) via [bavarikon](https://www.bavarikon.de/)
- **Rights:** **`CC-BY-NC-SA-4.0`** scans + **`CC0 1.0`** metadata *(do NOT redistribute scan crops as PDM!)*
- **Best Specialist:** `pp-ocrv6-medium` (`Apache-2.0`, `<0.2%` CER, **`0.9947` mean conf** on 1912–1915 Antiqua print!)
- **Key Discovery:** `bsb00125710` (`563` pp) binds **BOTH Part 2** (*XXVI. Bd., 6. Abh.*, *Akten 1706–1719*, pp. 7–294) **AND Part 3** (*XXIX. Bd., 1. Abh.*, *Verhörprotokolle & Augenzeugenberichte*, pp. 295–563) together in a single scan!
- **Volumes (`3 / 3` parts):**
  - **Part 1** (*Akten des Jahres 1705*, 1912) — `bav:BSB-MDZ-00000BSB00125711` (`313` pp) — **HTR running now (~27 min to 100% trilogy completion!)**
  - **Parts 2 & 3** (*Akten 1706–1719* + *Verhörprotokolle*, 1914–1915) — `bav:BSB-MDZ-00000BSB00125710` (`563` pp · `340,905` words · **`0.9947` conf**) — **HTR DONE!**

### 2.5 Wellcome Arabic Medical Manuscripts (`Campaign 4`)
- **Archive & Portal:** Wellcome Collection (`CC-BY-4.0` / `PDM`)
- **Completed / Partial:**
  - **Wellcome MS Arabic 426** (*Imtiḥān al-alibbāʾ*, `1777 CE`): `66 / 66` pp (**Complete**)
  - **Wellcome MS Arabic 9** (composite medical codex): Treatise 5 (*al-Maqāla al-Amīniyya*, `172` pp) **Complete**; remaining treatises in the composite codex still **Partial**

---

## 3. Standalone Single-File Cases (Not Part of a Multi-Volume Series)

| Case / Document | Archive | Year | Pages | License | Status |
|---|---|---|---:|---|---|
| *Streitsache Christoph Thum gegen Hans Fröhlich wegen Injurien* (Glazier Slander Lawsuit) | Stadtarchiv Wasserburg (`bav:AWA-AKT-00000BAV80037129`) | `1620` | `34` | `PDM 1.0` | **HTR DONE**, Layer 2 (`EN` + `DE`) queued |
