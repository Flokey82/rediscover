# Rediscover Archival Series Completion Tracker

> **Canonical ledger of multi-volume archival series we have partially or fully transcribed — tracking exact completed volumes, known untranscribed sibling volumes, verified licenses, and next candidates so we can systematically complete whole series over time.**
>
> **Living Document Rule:** Whenever a campaign transcribes one or more volumes belonging to a larger multi-volume archival series, register the series here (and set `series_completion` in `projects/<slug>/project.yaml`) so partial series never get forgotten.

---

## 1. Completed Series (`100%`)

| Series | Holding Archive | Span | Completed / Total | Image License | Layer 1 HTR Release | Layer 2 (`EN` + `DE`) Status |
|---|---|---|---:|---|---|---|
| **ÖNB *Fuggerzeitungen*** (`Cod. 8949–8975`) | Österreichische Nationalbibliothek (ÖNB), Vienna | `1568–1605` | **`27 / 27` (100%)** · `39,457` canvases · `6.03M` words | Institutional (zero-image release) | [Zenodo `10.5281/zenodo.25727828`](https://doi.org/10.5281/zenodo.25727828) · [HF `frohrweck/fuggerzeitungen-htr`](https://huggingface.co/datasets/frohrweck/fuggerzeitungen-htr) | **100% DONE & PUBLISHED (`EN` + `DE`, `google/gemma-4-31b-it` dense)** — [Zenodo `10.5281/zenodo.25794407`](https://doi.org/10.5281/zenodo.25794407) (Concept `25794406`) · [HF `frohrweck/fuggerzeitungen-enrichment`](https://huggingface.co/datasets/frohrweck/fuggerzeitungen-enrichment) (`18,855` blocks · `48,894` actors/places · `31,240` edges · `18,540` CMIF dispatches) |
| ***Akten zur Geschichte des bairischen Bauernaufstandes 1705/06*** (Teile 1–3, Riezler/Wallmenich) | BSB / MDZ via bavarikon (`bsb00125711` + `bsb00125710`) | `1705–1719` (`1912–1915` ed.) | **`3 / 3` parts (100%)** · `876` pp · `505,879` words (`0.9963` conf) | `CC-BY-NC-SA-4.0` scans (zero-image release) | [Zenodo `10.5281/zenodo.25756368`](https://doi.org/10.5281/zenodo.25756368) (Concept `25756367`) · [HF `frohrweck/bavarian-peasant-revolt-1705-ocr`](https://huggingface.co/datasets/frohrweck/bavarian-peasant-revolt-1705-ocr) | **100% DONE (`EN` + `DE` + Social Graph `2,044` actors / `9,661` edges)** + shared on Google Drive |
| **Kurfürst Ludwig V. *Zwölfbändiges Buch der Medizin*** (`Cod. Pal. germ. 261–272`) | UB Heidelberg (Bibliotheca Palatina – digital) | `1526–1544` | **`12 / 12` (100%)** · `6,259` pp · `1,487,509` words (`0.9675` med conf) | **`PDM 1.0`** (100% Public Domain!) | [Zenodo `10.5281/zenodo.25762467`](https://doi.org/10.5281/zenodo.25762467) (Concept `25762466`) · [HF `frohrweck/ludwig-v-buch-der-medizin-htr`](https://huggingface.co/datasets/frohrweck/ludwig-v-buch-der-medizin-htr) | **100% DONE & PUBLISHED (`EN` + `DE`, `google/gemma-4-31b-it`)** — [Zenodo `10.5281/zenodo.25786616`](https://doi.org/10.5281/zenodo.25786616) · [HF `frohrweck/ludwig-v-buch-der-medizin-enrichment`](https://huggingface.co/datasets/frohrweck/ludwig-v-buch-der-medizin-enrichment) (`13,004` recipes · `937` glossary · `2,080` donors) |
| **Vatican *Avvisi di Roma / Urbino*** (`Urb.lat.1038–1113`) | Biblioteca Apostolica Vaticana (DigiVatLib) | `1554–1648` | **`75 / 75` (100%)** · `65,962` canvases · `14.17M` words (`0.9489` med conf) | Institutional (zero-image release) | [Zenodo `10.5281/zenodo.25843715`](https://doi.org/10.5281/zenodo.25843715) (Concept `25843714`) · [HF `frohrweck/vatican-avvisi-htr`](https://huggingface.co/datasets/frohrweck/vatican-avvisi-htr) | **100% DONE & PUBLISHED (`EN` + `DE`, `google/gemma-4-31b-it` dense, `sort=price`, `$18.05`)** — [Zenodo `10.5281/zenodo.25860405`](https://doi.org/10.5281/zenodo.25860405) (Concept `25860404`) · [HF `frohrweck/vatican-avvisi-enrichment`](https://huggingface.co/datasets/frohrweck/vatican-avvisi-enrichment) (`56,546` blocks · `142,398` actors/places · `102,631` edges · `88,058` TEI-CMIF dispatches) + uploaded to Google Drive |
| **Rudolf Gwalther & ZB Zürich Reformation Archive** (*Gwalther*, *Thesaurus Hottingerianus* `Ms F 37–57`, *Wickiana* `Ms F 18–35`, *Simler Indexes* `Ms E 128–131`) | Zentralbibliothek Zürich ([e-manuscripta.ch](https://www.e-manuscripta.ch)) | `1535–1587+` | **`71 / 71` Wave 1 (100%)** · `22,020` canvases · `4.18M` words (`0.9605` med conf) | **`PDM 1.0`** (zero-image release; `Ms D 152` excluded) | [Zenodo `10.5281/zenodo.25864457`](https://doi.org/10.5281/zenodo.25864457) · [HF `frohrweck/gwalther-simler-zurich-htr`](https://huggingface.co/datasets/frohrweck/gwalther-simler-zurich-htr) | **100% DONE & PUBLISHED (`EN` + `DE`, `google/gemma-4-31b-it`, `sort=price`, `$6.59`)** — [Zenodo `10.5281/zenodo.25864462`](https://doi.org/10.5281/zenodo.25864462) · [HF `frohrweck/gwalther-simler-zurich-enrichment`](https://huggingface.co/datasets/frohrweck/gwalther-simler-zurich-enrichment) (`16,083` EN+DE blocks · `38,833` actors/places · `19,598` edges · `42,540` TEI-CMIF dispatches) + Google Drive (`00_INHALTSVERZEICHNIS_DE.md` + `00_MAGIE_HEXEN_VOLKSGLAUBE_DE.md`) |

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
| **3 (LAYER 1 HTR RUNNING — Science)** | **Landgrave Moritz of Hesse-Kassel's *Alchemica*** (`2°/4°/8° Ms. chem. et alchem.`) | UB Kassel ([ORKA](https://orka.bibliothek.uni-kassel.de/)) | `16th–17th c.` · **EXACT LIVE TALLY: `190` digitized codices (`52,540` canvases)** (`projects/kassel_alchemica`, `min 3`, `median 234`, `mean 276.53`, `max 1,325` pp; incl. `2` Greek Byzantine & `4` FR/EN codices) + sibling ORKA science sets (`Ms. math.` `62`, `Ms. astron.` `40`, `Ms. med.` `33`, `Ms. phys. et hist. nat.` `9`) | **Phase 1.5 `v5` Real-Ink Patch Bank Champion Promoted & Dual-GPU Layer 1 RUNNING (`2027-01-01`):** IIIF API 100% open (`162+/190` pre-downloaded); METS/XML Anubis v1.25.0 PoW gated (NOT bypassed → `zero_image_release_enforced: true`). **Zero-leakage A/B Champion `kassel_alchemica_ppocrv6_ft_realbank_v5` (`357` visually verified strictly disjoint Renaissance ink glyphs pasted `6,500×` onto `CC-BY` lines; pure `CC-BY` `v4` `51.2%` also archived):** slashed Kassel Full CER **`29.08% → 23.47%` (`-5.61 pp`)** and exploded zero-shot symbol recall **`9.3% (4/43) → 72.1% (31/43)` (`7.75×` baseline — `81.3%` [`26/32`] on planetary/alchemical glyphs: `☉ 3/3, 🜂 2/2, 🜍 4/4, 🜔 5/5, 🜊 2/2, ✶ 1/1, ☿ 6/8, 🜄 3/5`, `Bozen 6.86%`, `Ludwig V. 9.04%`)**! Dual RTX 5060 Ti GPUs actively rolling through all **`190` codices (`52,540` pp, ~16h)**, followed by Layer 1 Zenodo+HF publishing + Layer 2 `EN+DE` (`~\$10–\$14` OpenRouter `google/gemma-4-31b-it`). | World's largest intact Renaissance court laboratory archive (*chymistry*, Johannes Hartmann / first European chair of chemistry at Marburg 1609, metallurgy, pigments, recipes, apparatus & alchemical ciphers) — direct alchemy/chemistry companion to Ludwig V.'s *Zwölfbändiges Buch der Medizin* |
| **5** | **Pre-Modern Arabic & Early Modern European Medical / Scientific MSS** | [Wellcome Collection](https://wellcomecollection.org/) & [Qatar Digital Library](https://www.qdl.qa) | `12th–19th c.` · **`647` online Arabic MSS** at Wellcome (e.g., al-Jildakī's *Nihāyat al-ṭalab*, "The End of the Search" on alchemy; Ibn Sallūm's *Ghāyat al-itqān*, "The Utmost Perfection" on Ottoman-Paracelsian medicine) + QDL BL Arabic astronomy/medicine MSS | **`PDM` / `CC-BY` / OGL + native IIIF** · Ready (`arabic` + `german_kurrent`) | Global history of medicine, pharmacology & astronomy across Arabic, Ottoman, and European traditions |

#### Path B: `intelligence_correspondence` (Early Modern News, Diplomacy & Scholarly Networks)
| Priority | Investigation / Series | Archive / Portal | Span & Scale | Rights, IIIF & HTR Readiness | Scientific Value |
|---:|---|---|---|---|---|
| **2 (DONE)** | ***Avvisi di Roma / Urbino*** (`Urb. lat. 1038–1113`) | Vatican Apostolic Library ([DigiVatLib](https://digi.vatlib.it/view/MSS_Urb.lat.1038.pt.A/0001)) | `1554–1648` · **`75 / 75` vols (`65,962` canvases · `14.17M` words)** | **100% DONE & DUAL-PUBLISHED (zero BAV images):** L1 [Zenodo `25843715`](https://doi.org/10.5281/zenodo.25843715) · [HF](https://huggingface.co/datasets/frohrweck/vatican-avvisi-htr) \| L2 (`EN` + `DE`, `56,546` blocks, `88,058` CMIF, `142,398` nodes, `102,631` edges) [Zenodo `25860405`](https://doi.org/10.5281/zenodo.25860405) · [HF](https://huggingface.co/datasets/frohrweck/vatican-avvisi-enrichment) | **Direct Italian/Roman sister archive to the *Fuggerzeitungen*** — quantitative news propagation speed, rumor distortion & intelligence networks |
| **2b (DONE & PUBLISHED)** | **Rudolf Gwalther Correspondence & ZB Zürich Reformation Archive (`Ms F` / `Ms E` / `Ms S`)** | ZB Zürich via [e-manuscripta.ch](https://www.e-manuscripta.ch) | `1535–1587+` · **Wave 1: `71 / 71` volumes (`22,020` canvases · `4,178,248` words · `0.9605` med conf, `100% PDM 1.0`)** across 5 tiers (`33` direct Gwalther letters + *Thesaurus Hottingerianus* `Ms F 37–57` + *Wickiana* `Ms F 18–35` + `Ms S` excerpts + *Simler/Hottinger Indexes* `Ms E 128–131`, `Ms St 287`; `Ms D 152` excluded for zero-leakage) | **`PDM 1.0` + native IIIF** · **100% PUBLISHED:** L1 [Zenodo `10.5281/zenodo.25864457`](https://doi.org/10.5281/zenodo.25864457) · [HF `gwalther-simler-zurich-htr`](https://huggingface.co/datasets/frohrweck/gwalther-simler-zurich-htr) \| L2 [Zenodo `10.5281/zenodo.25864462`](https://doi.org/10.5281/zenodo.25864462) · [HF `gwalther-simler-zurich-enrichment`](https://huggingface.co/datasets/frohrweck/gwalther-simler-zurich-enrichment) (`16,083` EN+DE blocks · `38,833` nodes · `19,598` edges · `42,540` TEI-CMIF) + commercial-safe `zurich_reformation_16c_ppocrv6_ft_synth_v1` (`4.30%` Gwalther CER) on `frohrweck/rediscover-models`! | **Completes the European Reformation Intelligence Trifecta (Habsburg *Fuggerzeitungen* + Papal *Avvisi* + Protestant Zurich *Gwalther/Wickiana/Hottinger*)!** |
| **2c (Lower)** | **Heinrich Bullinger Correspondence** *(deprioritized — already mostly transcribed online)* | ZB Zürich / StAZH via [Bullinger Digital](https://www.bullinger-digital.ch/) & [e-manuscripta.ch](https://www.e-manuscripta.ch) | `1531–1575` · **`~12,000` letters** (`3,200` critically edited + `5,300` manual human GT + `2,800` older auto-HTR; raw 16c Latin & Early New High German, largely untranslated) | **`PDM 1.0` + native IIIF + open TEI/XML** · **Strategy (later):** preserve all `8,500` human-transcribed letters untouched; A/B-benchmark our `western_humanist_16c_ppocrv6_ft` (`5.37%` Gwalther CER) + `german_kanzlei_commercial_ppocrv6_ft` on the `2,800` auto-HTR letters and **re-transcribe ONLY if we measurably improve CER** (~2h dual-5060-Ti); then run full `EN` + `DE` translation (`~5–6h`, `~\$6–\$8` OpenRouter `sort=price`) | Completes the Protestant Zurich network backward to `1531` via bilingual `EN` + `DE` translation & Trifecta Knowledge Graph, though lower urgency since the raw Latin/German text is already searchable on Bullinger Digital |

#### Path C: `maritime_ports_piracy` (Pirate-Era Port Diaries, Ship Logs & Prize Courts, `1650–1815`)
| Priority | Investigation / Series | Archive / Portal | Span & Scale | Rights, IIIF & HTR Readiness | Scientific & Historical Value |
|---:|---|---|---|---|---|
| **6** | **The *Prize Papers*** (`HCA 32 / HCA 45`) — Captured Ships' Logs, Ledgers, Appeals & Intercepted Letters | The National Archives (UK) via [prizepapers.de](https://www.prizepapers.de) | `1652–1815` · **`1,107` digitized `HCA 32` ship bundles + `1,754` `HCA 45` appeals** | Open portal / IIIF (TNA research cache ONLY; zero raw image redistribution) · **`99` complete ships (`6,913` docs, `15,910`-node Fleet Graph) 100% Layer 1 + Layer 2 `EN` DONE!** **Chapter 1A (*The Unlucky Captains* — 100% of `25` repeat-captured `HCA 32` masters, `47` bundles) PUBLISHED LIVE:** L1 [Zenodo `25803659`](https://doi.org/10.5281/zenodo.25803659) · [HF](https://huggingface.co/datasets/frohrweck/prizepapers-unlucky-captains-htr) \| L2 [Zenodo `25803692`](https://doi.org/10.5281/zenodo.25803692) · [HF](https://huggingface.co/datasets/frohrweck/prizepapers-unlucky-captains-enrichment). Next chapters staged: **Ch 2A** (`1740s Hunters`, `26` bundles) → **Ch 3A** (`Repeat Ships`, `64` bundles) → **Ch 2B** (`Napoleonic HCA 45 Aces`, `251` printed appeals) → **Ch 1B** (`American Revolution 1775–1783`, `122` bundles). | Frozen time capsule of Atlantic, Caribbean & European crews, privateering commissions, Lütkens/Hertzer smuggling syndicates, 2D cargo ledgers & unopened sailors' letters |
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
