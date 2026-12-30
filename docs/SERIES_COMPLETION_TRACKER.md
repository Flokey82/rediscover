# Rediscover Archival Series Completion Tracker

> **Canonical ledger of multi-volume archival series we have partially or fully transcribed — tracking exact completed volumes, known untranscribed sibling volumes, verified licenses, and next candidates so we can systematically complete whole series over time.**
>
> **Living Document Rule:** Whenever a campaign transcribes one or more volumes belonging to a larger multi-volume archival series, register the series here (and set `series_completion` in `projects/<slug>/project.yaml`) so partial series never get forgotten.

---

## 1. Completed Series (`100%`)

| Series | Holding Archive | Span | Completed / Total | Image License | Layer 1 HTR Release | Layer 2 (`EN` + `DE`) Status |
|---|---|---|---:|---|---|---|
| **ÖNB *Fuggerzeitungen*** (`Cod. 8949–8975`) | Österreichische Nationalbibliothek (ÖNB), Vienna | `1568–1605` | **`27 / 27` (100%)** · `39,457` canvases · `6.03M` words | Institutional (zero-image release) | [Zenodo `10.5281/zenodo.25727828`](https://doi.org/10.5281/zenodo.25727828) · [HF `frohrweck/fuggerzeitungen-htr`](https://huggingface.co/datasets/frohrweck/fuggerzeitungen-htr) | `Cod. 8949` complete (`EN` + Social Graph); Vols. 2–27 queued after bavarikon |
| ***Akten zur Geschichte des bairischen Bauernaufstandes 1705/06*** (Teile 1–3, Riezler/Wallmenich) | BSB / MDZ via bavarikon (`bsb00125711` + `bsb00125710`) | `1705–1719` (`1912–1915` ed.) | **`3 / 3` parts (100%)** · `876` pp · `505,879` words (`0.9963` conf) | `CC-BY-NC-SA-4.0` scans (zero-image release) | [Zenodo `10.5281/zenodo.25756368`](https://doi.org/10.5281/zenodo.25756368) (Concept `25756367`) · [HF `frohrweck/bavarian-peasant-revolt-1705-ocr`](https://huggingface.co/datasets/frohrweck/bavarian-peasant-revolt-1705-ocr) | **100% DONE (`EN` + `DE` + Social Graph `2,044` actors / `9,661` edges)** + shared on Google Drive |
| **Kurfürst Ludwig V. *Zwölfbändiges Buch der Medizin*** (`Cod. Pal. germ. 261–272`) | UB Heidelberg (Bibliotheca Palatina – digital) | `1526–1544` | **`12 / 12` (100%)** · `6,259` pp · `1,487,509` words (`0.9675` med conf) | **`PDM 1.0`** (100% Public Domain!) | [Zenodo `10.5281/zenodo.25762467`](https://doi.org/10.5281/zenodo.25762467) (Concept `25762466`) · [HF `frohrweck/ludwig-v-buch-der-medizin-htr`](https://huggingface.co/datasets/frohrweck/ludwig-v-buch-der-medizin-htr) | **100% DONE & PUBLISHED (`EN` + `DE`, `google/gemma-4-31b-it`)** — [Zenodo `10.5281/zenodo.25786616`](https://doi.org/10.5281/zenodo.25786616) · [HF `frohrweck/ludwig-v-buch-der-medizin-enrichment`](https://huggingface.co/datasets/frohrweck/ludwig-v-buch-der-medizin-enrichment) (`13,004` recipes · `937` glossary · `2,080` donors) |

---

## 2. Partial Series (Sibling Volumes Available to Complete!)

### 2.1 Stadtarchiv Wasserburg am Inn — *Ratsprotokolle* (Town Council Minutes)
- **Archive & Portal:** Stadtarchiv Wasserburg am Inn via [bavarikon](https://www.bavarikon.de/)
- **Rights:** **`PDM 1.0`** scans + **`CC0 1.0`** metadata (100% Public Domain!)
- **Best Specialist:** `german_kanzlei_commercial_ppocrv6_ft` (`CC-BY-4.0`, `~5–8%` visual CER, `0.9483` mean conf)
- **Completed (`1` volume — published in [Zenodo `10.5281/zenodo.25756311`](https://doi.org/10.5281/zenodo.25756311) / Concept `25756310` & [HF `frohrweck/bavarian-rural-courts-htr`](https://huggingface.co/datasets/frohrweck/bavarian-rural-courts-htr)):**
  - `1620` — `bav:AWA-AKT-00000BAV80038194` (`354` pp · `79,175` words · `0.9483` conf) — **HTR + Layer 2 (`EN` + `DE` + Social Graph) DONE & PUBLISHED (`v1.0`)**
- **Known Untranscribed Sibling Volumes:**
  - `1557` — `bav:AWA-AKT-00000BAV80038183` (`304` pp, `PDM 1.0`)
  - `1564` — `bav:AWA-AKT-00000BAV80038316` (`360` pp, `PDM 1.0`)
  - *(Additional 16th–17th c. Wasserburg Ratsprotokolle digitized on bavarikon — scout full `AWA-AKT` series index before full-series run!)*

### 2.2 Stadtarchiv Wasserburg am Inn — *Wendelbücher des Stadtgerichts* (Misdemeanor & Fine Ledgers)
- **Archive & Portal:** Stadtarchiv Wasserburg am Inn via [bavarikon](https://www.bavarikon.de/)
- **Rights:** **`PDM 1.0`** scans + **`CC0 1.0`** metadata (100% Public Domain!)
- **Best Specialist:** `german_kanzlei_commercial_ppocrv6_ft` (`CC-BY-4.0`, `0.9177` mean conf)
- **Completed (`1` volume — published in [Zenodo `10.5281/zenodo.25756311`](https://doi.org/10.5281/zenodo.25756311) / Concept `25756310` & [HF `frohrweck/bavarian-rural-courts-htr`](https://huggingface.co/datasets/frohrweck/bavarian-rural-courts-htr)):**
  - `1598–1612` — `bav:AWA-AKT-00000BAV80039005` (`490` pp · `32,847` words · `0.9177` conf) — **HTR + Layer 2 (`EN` + `DE` + Social Graph) DONE & PUBLISHED (`v1.0`)**
- **Known Untranscribed Sibling Volumes:**
  - *(Scout full Wasserburg *Wendelbücher* series on bavarikon for pre-1598 and post-1612 ledger volumes to build a continuous multi-decade small-town crime & fine timeline!)*

### 2.3 Hofmark Brandstetten — *Brief- und Verhörprotokolle* (Manor-Court Deeds & Interrogations)
- **Archive & Portal:** Stadtarchiv Wasserburg am Inn via [bavarikon](https://www.bavarikon.de/)
- **Rights:** **`PDM 1.0`** scans + **`CC0 1.0`** metadata (100% Public Domain!)
- **Best Specialist:** `german_kurrent_ppocrv6_ft` (`CC-BY-SA-4.0`, `~3–5%` visual CER, `0.9436` mean conf)
- **Completed (`1` volume — published in [Zenodo `10.5281/zenodo.25756311`](https://doi.org/10.5281/zenodo.25756311) / Concept `25756310` & [HF `frohrweck/bavarian-rural-courts-htr`](https://huggingface.co/datasets/frohrweck/bavarian-rural-courts-htr)):**
  - `1762–1799` — `bav:AWA-AKT-00000BAV80039019` (`274` pp · `27,617` words · `0.9436` conf) — **HTR + Layer 2 (`EN` + `DE` + Social Graph) DONE & PUBLISHED (`v1.0`)**
- **Known Untranscribed Sibling Volumes:**
  - *(Check bavarikon for earlier pre-1762 or neighboring Hofmark manor-court books in the Wasserburg / Edling district.)*

### 2.4 Wellcome Arabic Medical Manuscripts (`Campaign 4`)
- **Archive & Portal:** Wellcome Collection (`CC-BY-4.0` / `PDM`)
- **Completed / Partial:**
  - **Wellcome MS Arabic 426** (*Imtiḥān al-alibbāʾ*, `1777 CE`): `66 / 66` pp (**Complete**)
  - **Wellcome MS Arabic 9** (composite medical codex): Treatise 5 (*al-Maqāla al-Amīniyya*, `172` pp) **Complete**; remaining treatises in the composite codex still **Partial**

---

## 3. Standalone Single-File Cases (Not Part of a Multi-Volume Series)

| Case / Document | Archive | Year | Pages | License | Status |
|---|---|---|---:|---|---|
| *Streitsache Christoph Thum gegen Hans Fröhlich wegen Injurien* (Glazier Slander Lawsuit) | Stadtarchiv Wasserburg (`bav:AWA-AKT-00000BAV80037129`) | `1620` | `34` | `PDM 1.0` | **DONE & PUBLISHED** ([Zenodo `25756311`](https://doi.org/10.5281/zenodo.25756311) · [HF](https://huggingface.co/datasets/frohrweck/bavarian-rural-courts-htr)) |

---

## 4. Research Paths & Queued High-Impact Investigations (Automation Backlog)

> **Automation Design Rule:** Every archival campaign maps to a canonical **`research_path`** slug (mirroring `research_path:` in `projects/<slug>/project.yaml`). Grouping investigations by research path lets Rediscover standardize HTR model routing, Layer 2 structured JSON extraction schemas, bilingual (`EN` + `DE`) digest templates, and graph/time-series exports so future campaigns can run end-to-end with minimal bespoke glue code.

### 4.1 Canonical Research Path Taxonomy (Automation Blueprints)

| `research_path` Slug | Domain Focus | Default Layer 2 Extraction Schema | Primary Outputs |
|---|---|---|---|
| `medicine_alchemy_science` | Pre-modern medicine, pharmacy, botany, alchemy, metallurgy, astronomy | `(recipe_id, ingredients[], preparation, apparatus, ailments[], synonyms[])` | Structured recipe/protocol JSONL, Explorer rare-word & synonym bridge, Zenodo + HF release |
| `intelligence_correspondence` | Early modern newsletters, diplomatic dispatches, merchant & scholar letters | `(date, origin_place, recipient_place, sender, entities[], event_type, summary)` | CMIF correspondence export, Social Graph (`people × places × institutions`), propagation-speed analytics |
| `maritime_ports_piracy` | Pirate-era port diaries, ship logs, prize courts, privateering & oceanic trade (`1650–1815`) | `(date, port_or_coords, vessel, captain, flag, cargo[], incident_type, wind_weather, quarantine)` | Maritime Capture & Trade Graph, pre-1850 storm/hurricane & epidemic logs, `EN` + `DE` digest |
| `municipal_court_microhistory` | Town councils, manor courts, fines, slander, everyday local drama | `(date, case_type, parties[], offense, fine_or_verdict, place, drama_score)` | Case ledger JSONL, Local Social Graph, `EN` + `DE` Discovery Digest |
| `climate_environment_phenology` | Weather diaries, Alpine/glacier logs, harvest & natural-disaster chronicles | `(date, place, temp_or_barometer, wind, precip_or_frost, flood_or_glacier_note)` | Machine-readable climate time series (Euro-Climhist / Tambora-style CSV/JSONL) |

---

### 4.2 COMPLETED LAYER 1 HTR (Priority #1): `medicine_alchemy_science` — Kurfürst Ludwig V.'s *Zwölfbändiges Buch der Medizin* (`Cod. Pal. germ. 261–272`)
- **Queue Position:** **LAYER 1 HTR 100% DONE (`12 / 12` vols, `6,259` pp, `1,487,509` words, median conf `0.963–0.972`) using `german_kanzlei_commercial_ppocrv6_ft_synth_v1` (`CC-BY-4.0`, `7.50%` Ludwig V. OOD CER)! Ready for Zenodo + HF Layer 1 publishing & Layer 2 (`EN` + `DE`) recipe extraction.**
- **Research Path:** `medicine_alchemy_science`
- **Archive & Portal:** Universitätsbibliothek Heidelberg — [Bibliotheca Palatina – digital (`cpg261`)](https://digi.ub.uni-heidelberg.de/diglit/cpg261)
- **Rights & Automation Readiness:** **`PDM 1.0`** (`http://creativecommons.org/publicdomain/mark/1.0/deed.de`) across all 12 volumes · **Automation-ready** (live IIIF: `https://digi.ub.uni-heidelberg.de/diglit/iiif/cpg{261..272}/manifest.json`, single primary 16th-c. German hand!)
- **Span & Scale:** `1526–1544` · **`12` volumes · `6,259` pages total** (~`18,750` handwritten medical, herbal, surgical, veterinary, and alchemical recipes — ~6.5h RTX 5060 Ti HTR for the entire set):
  - `cpg261` (`478` pp, incl. plant/ingredient synonym glossary) · `cpg262` (`486` pp) · `cpg263` (`574` pp) · `cpg264` (`532` pp) · `cpg265` (`434` pp) · `cpg266` (`523` pp) · `cpg267` (`510` pp) · `cpg268` (`562` pp) · `cpg269` (`574` pp) · `cpg270` (`450` pp) · `cpg271` (`640` pp) · `cpg272` (`496` pp)
- **Scientific Value:** Never full-text transcribed due to sheer scale. Unlocks a quantitative **Ingredient → Preparation → Target Ailment** database for ethnopharmacology, historical German plant-name synonymy, history of medicine, and antimicrobial bioprospecting.

---

### 4.3 Queued Investigations by Research Path

#### Path A: `medicine_alchemy_science` (Medicine, Alchemy & Global History of Science)
| Priority | Investigation / Series | Archive / Portal | Span & Scale | Rights, IIIF & HTR Readiness | Scientific Value |
|---:|---|---|---|---|---|
| **1 (NEXT)** | **Kurfürst Ludwig V.'s *Zwölfbändiges Buch der Medizin*** (`Cod. Pal. germ. 261–272`) | UB Heidelberg | `1526–1544` · `12` vols (`6,259` pp) | **`PDM 1.0` + IIIF** · Ready (`german_kanzlei` / `kurrent`) | ~18,750 untranscribed recipes; single-scribe ethnopharmacology & plant synonymy |
| **3** | **Landgrave Moritz of Hesse-Kassel's *Alchemica*** (`2°/4°/8° Ms. chem.`) | UB Kassel ([ORKA](https://orka.bibliothek.uni-kassel.de/)) | `16th–17th c.` · **100+ bound vols** | Open ORKA digital archive (audit per-vol license & IIIF) · Ready for German/Latin pilot | Early chemistry (*chymistry*), court laboratories, metallurgy, pigments & alchemical ciphers |
| **5** | **Pre-Modern Arabic & Early Modern European Medical / Scientific MSS** | [Wellcome Collection](https://wellcomecollection.org/) & [Qatar Digital Library](https://www.qdl.qa) | `12th–19th c.` · **`647` online Arabic MSS** at Wellcome (e.g., al-Jildakī's *Nihāyat al-ṭalab*, "The End of the Search" on alchemy; Ibn Sallūm's *Ghāyat al-itqān*, "The Utmost Perfection" on Ottoman-Paracelsian medicine) + QDL BL Arabic astronomy/medicine MSS | **`PDM` / `CC-BY` / OGL + native IIIF** · Ready (`arabic` + `german_kurrent`) | Global history of medicine, pharmacology & astronomy across Arabic, Ottoman, and European traditions |

#### Path B: `intelligence_correspondence` (Early Modern News, Diplomacy & Scholarly Networks)
| Priority | Investigation / Series | Archive / Portal | Span & Scale | Rights, IIIF & HTR Readiness | Scientific Value |
|---:|---|---|---|---|---|
| **2** | ***Avvisi di Roma / Urbino*** (`Urb. lat. 1038–1113`) | Vatican Apostolic Library ([DigiVatLib](https://digi.vatlib.it/view/MSS_Urb.lat.1038.pt.A/0001)) | `1554–1648` · **~75+ vols (`40,000+` pp)**; verified sample: `1038.pt.A` (`738` pp), `1039` (`844` pp), `1040` (`1,356` pp), `1042` (`1,056` pp) | Open IIIF (`digi.vatlib.it/iiif/MSS_Urb.lat.<id>/manifest.json`; verify reuse terms) · Ready for Italian pilot | **Direct Italian/Roman sister archive to the *Fuggerzeitungen*** — quantitative news propagation speed, rumor distortion & intelligence networks |

#### Path C: `maritime_ports_piracy` (Pirate-Era Port Diaries, Ship Logs & Prize Courts, `1650–1815`)
| Priority | Investigation / Series | Archive / Portal | Span & Scale | Rights, IIIF & HTR Readiness | Scientific & Historical Value |
|---:|---|---|---|---|---|
| **6** | **The *Prize Papers*** (`HCA 30 / HCA 32`) — Captured Ships' Logs, Diaries & Intercepted Letters | The National Archives (UK) via [prizepapers.de](https://www.prizepapers.de) & [Huygens](https://prizepapers.huygens.knaw.nl/) | `1652–1815` · **~35,000 captured ships · ~160,000+ intercepted letters** in 19 languages | Open portal / IIIF (TNA research cache ONLY; zero raw image redistribution) · **2 complete ships running/done:** `HCA 32/158/20` (*De Vrouw Elizabeth en Susanna*, `25` docs / `109` pp / `25,488` words / `41` 2D tables **DONE**) + `HCA 32/108/2` (*De Eendraght*, `68` docs / `252` pp **RUNNING**) + promoted `french_18c_maritime_ppocrv6_ft_synth_v1` (`7.34%` `CREMMA-18` CER) | Frozen time capsule of Caribbean, Atlantic, Mediterranean & Indian Ocean crews, privateering commissions, smuggling & unopened sailors' letters |
| **7** | ***Gombroon Diaries* (`IOR/G/29/2–14`) & *Basra Factory Diaries*** | British Library via [Qatar Digital Library](https://www.qdl.qa) | `1708–1763` · **13+ daily port diary volumes** | **`PDM` / OGL + native IIIF** · Needs 18th-c. English cursive pilot benchmark | Daily handwritten port diaries from the Persian Gulf / Indian Ocean during Angria/Maratha piracy, ship captures (*Augusta*), mutinies & monsoon weather |
| **8** | **Dutch West India Company (`Tweede WIC`) — Curaçao & Caribbean *Kaapvaart* (Privateering)** | [Nationaal Archief](https://www.nationaalarchief.nl/) (inv. `1.05.01.02` & `1.05.06`) | `1674–1791` (Golden Age peak `1680–1730`) · Multi-volume Caribbean port & prize files | **`CC0` + native IIIF** · Needs quick 17th–18th c. Dutch cursive pilot | Golden Age Caribbean free-port smuggling, *kaperbrieven* (letters of marque), Spanish protests & prize disputes |
| **9** | **French *Corsaires*, *Flibustiers* & Caribbean *Journaux de bord*** | [Gallica (BnF)](https://gallica.bnf.fr) (*Fonds français*, Colbert/Maurepas MSS) | `1680–1750` · Ship logs & colonial port registers (Saint-Domingue / Tortuga, Martinique, St. Malo, Marseille) | **`PDM` + native IIIF** · Good fit for French/Romance cursive pilot | Classic *flibustier* cruises, Caribbean hurricane & wind logs, Barbary encounters |
| **10** | **Spanish Main Port Defense & Anti-Pirate Records** (Cartagena, Havana, Veracruz, Portobelo) | *Archivo General de Indias* via [PARES](https://pares.cultura.gob.es/) | `1650–1750` · Massive governor dispatches & captured-buccaneer interrogations | Free web viewer (**not** bulk IIIF — lower automation priority) · Needs Spanish *bastardilla/procesal* pilot | Spanish Treasure Fleet (*Flota de Indias*) defense against Henry Morgan & Caribbean buccaneers |

#### Path D: `climate_environment_phenology` (Historical Climatology & Natural Hazards)
| Priority | Investigation / Series | Archive / Portal | Span & Scale | Rights, IIIF & HTR Readiness | Scientific Value |
|---:|---|---|---|---|---|
| **4** | **Johann Jakob Scheuchzer's Meteorological & Alpine Natural-History Papers** | ZB Zürich ([e-manuscripta.ch](https://www.e-manuscripta.ch)) | `1690s–1733` · **Thousands of pp** (letters, barometer/weather & Alpine glacier logs) | **`PDM 1.0` + open IIIF** · Ready (`german_kurrent` / Latin) | Structured Little Ice Age daily/seasonal weather, flood, avalanche & paleoglaciology time series |

#### Path E: `municipal_court_microhistory` (Local Court Books, Salzkammergut & Regional Everyday Drama)
| Priority | Investigation / Series | Archive / Portal | Span & Scale | Rights, IIIF & HTR Readiness | Scientific & Local Value |
|---:|---|---|---|---|---|
| **Ongoing** | **Complete Wasserburg & Brandstetten bavarikon Series** (*Ratsprotokolle*, *Wendelbücher*, *Hofmark* protocols) | Stadtarchiv Wasserburg via [bavarikon](https://www.bavarikon.de/) | `1557–1799` · Multi-decade sibling volumes (see Section 2 above) | **`PDM 1.0` + `CC0` + IIIF** · **Fully battle-tested (`~3–8%` CER)** | Continuous multi-decade quantitative rural/small-town crime, slander, debt & governance microhistory |
| **Local / AT** | **Salzkammergut Heritage Scout** (Stift Mondsee ÖNB codices, Monasterium `MondseeOSB` charters, ÖNB AKON `1895–1925` Ebensee/Mondsee/Hallstatt/Ischl postcards, Matricula *Sterbebücher*) | ÖNB / Monasterium / Matricula *(note: OÖLA Ebensee/Mondsee court & salt-office books are reading-room only in Linz)* | `9th–20th c.` · `~4,000+` ÖNB Salzkammergut postcards + Mondsee codices/charters | Mixed (ÖNB `PDM`/IIIF for postcards & codices; Matricula viewing-only) | Regional Upper Austrian social history + cramped multi-orientation postcard HTR stress test |
