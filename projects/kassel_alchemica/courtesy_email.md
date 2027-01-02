Sehr geehrte Damen und Herren der Abteilung Sondersammlungen sowie des ORKA-Teams der Universitätsbibliothek Kassel,

herzlichen Dank für die hervorragende, offene IIIF-Bereitstellung der **Alchemica-Sammlung des Landgrafen Moritz von Hessen-Kassel** (*2°/4°/8° Ms. chem. et alchem.*) im Open Repository Kassel (ORKA)!

Im Rahmen des offenen Forschungsprojekts **Rediscover** (https://github.com/Flokey82/rediscover) haben wir sämtliche **190 digitalisierten Handschriften** (`52.540` Seiten) der Sammlung *handschriften.mschem* mit einem eigens für frühneuzeitliche Alchemie- und Apothekersymbole trainierten Kraken-HTR-Modell maschinell transkribiert und vollständig offen, nachhaltig zitierbar und **ohne jegliche Weitergabe von Bilddateien** veröffentlicht:

### 1. Layer 1 — Diplomatische HTR-Volltexttranskriptionen (`human_verified: false`, 0 Bilddateien)
- **Umfang:** `190` Codices · `52.540` Seiten · `8.080.732` Wörter · `221.186` direkt in Unicode erfasste alchemistische & pharmazeutische Symbole (`☉ ☽ ☿ ♀ ♂ ♃ ♄ ♁ 🜂 🜄 🜍 🜔 🜖 ℞ ℔ ℥ ʒ` u. a.) · `844` markierte Illustrations-/Apparaturseiten.
- **Zenodo DOI:** https://doi.org/10.5281/zenodo.25894002
- **Hugging Face Dataset:** https://huggingface.co/datasets/frohrweck/kassel-alchemica-htr
- Jeder einzelne Datensatz verlinkt direkt zurück auf die offizielle ORKA-Viewer-URL (`viewer_url`), Canvas-URI (`canvas_id`) und das IIIF-Manifest der UB Kassel.

### 2. Layer 2 — Zweisprachige Erschließung (`EN` + `DE`), Laborprotokolle, Decknamen-Glossar, Soziales Netzwerk & Post-OCR-Overlay (`human_verified: false`, streng von Layer 1 getrennt)
- **Umfang:** `24.002` zweisprachige Übersetzungsblöcke (`EN` + modernes Hochdeutsch), `27.215` strukturierte Labor- und Rezeptprotokolle, `56.447` Decknamen-/Symbol-Einträge, ein gerichtetes Akteurs- und Korrespondenznetzwerk des Kasseler Hof-Laboratoriums (`10.093` Akteure, `4.856` Beziehungen) sowie ein nicht-destruktives statistisches `postcorr_l2_v1`-Overlay (`71.280` Standoff-Korrekturvorschläge & TEI-`<choice>`-Editionen).
- **Zenodo DOI:** https://doi.org/10.5281/zenodo.25894523
- **Hugging Face Dataset:** https://huggingface.co/datasets/frohrweck/kassel-alchemica-enrichment

### 3. Spezialisiertes Alchemie-HTR-Modell & Zero-Leakage-Evaluierung (Kraken 7 `PP-OCRv6`)
Da herkömmliche frühneuzeitliche Kanzleischrift-HTR-Modelle Planeten-, Metall- und Apothekersymbole nahezu vollständig übersehen (`0/35` Planeten-/Alchemiesymbole in unserem Benchmark), haben wir ein dediziertes **Alchemie- und Apothekersymbol-Spezialmodell** entwickelt und auf einem strikt ausgeschlossenen Kasseler Testset (`32` diplomatisch transkribierte Zeilen mit `43` realen Symbolvorkommen aus `6` nicht im Training enthaltenen *Ms. chem.*-Codices) evaluiert:

- **Offen veröffentlichtes `CC-BY-4.0`-Spezialmodell (`kassel_alchemica_ppocrv6_ft_synth_v4.safetensors`):**
  - **Download (Hugging Face):** https://huggingface.co/frohrweck/rediscover-models/blob/main/kraken/kassel_alchemica_ppocrv6_ft_synth_v4.safetensors
  - **Trainingsbasis:** 100 % kommerziell nutzbare offene Daten (`CC-BY-4.0` / `Apache-2.0` / `OFL-1.1`, **ohne** jegliche Kasseler Bilddaten) kombiniert mit prozeduraler Injektion von `24` alchemistischen und pharmazeutischen Symbolen (`☉ ☽ ☿ ♀ ♂ ♃ ♄ ♁ 🜁 🜂 🜃 🜄 🜍 🜔 🜕 🜖 🜗 🜊 ✶ ℞ ℔ ℥ ʒ ℈`).
  - **Zero-Shot-Evaluierung (unbekannte Kasseler Codices):** Steigert den Symbol-Recall um das **`5,5`-Fache** gegenüber unserer Standard-Kanzleischrift-HTR (`9,3 %` [4/43] → **`51,2 %` [22/43]**), senkt die Gesamt-CER von `29,08 %` auf **`24,91 %`** (`−4,17 pp`) und bewahrt die Genauigkeit auf externen Benchmarks (`READ 2016 Bozen 6,49 %` CER, Heidelberger *Buch der Medizin* `9,27 %` CER).
- **Produktivmodell der 190-Bände-Kampagne (`kassel_alchemica_ppocrv6_ft_realbank_v5`):**
  - Ergänzt um eine visuell geprüfte, strikt disjunkte Bank aus `357` echten Renaissance-Tintenglyphen (`20` Symbolklassen aus `42` anderen Codices, Null Überschneidung mit den Eval-Bänden).
  - **Zero-Shot-Evaluierung:** Erreicht **`72,1 %` Gesamt-Symbol-Recall (`31/43`, `7,75×` Baseline)** und **`81,3 %` (`26/32`) auf Planeten- und Alchemiesymbolen** (`☉ 3/3`, `🜂 2/2`, `🜍 4/4`, `🜔 5/5`, `🜊 2/2`, `✶ 1/1`, `☿ 6/8`, `🜄 3/5`, `℥ 2/3`), senkt die Kasseler Gesamt-CER weiter auf **`23,47 %`** (`−5,61 pp`) und verbessert zugleich das externe *Buch der Medizin* auf **`9,04 %` CER**.
  - Mit diesem Modell konnten die `221.186` Unicode-Symbole im Kasseler Gesamtkorpus automatisch erschlossen werden.

**Transparenz, Rechte & optionale Freigabe von `v5`:** Beide Datensätze sind durchgehend als automatisch erzeugte Forschungsdaten (`human_verified: false`) gekennzeichnet, enthalten **keinerlei Original-Bilddateien** und verweisen für jedes Faksimile direkt auf ORKA. Da eine automatisierte Rechteprüfung per METS/XML derzeit technisch nicht möglich war, haben wir aus Vorsicht sowohl die Datensätze als Zero-Image-Releases publiziert als auch zunächst ausschließlich das reine `CC-BY-4.0`-Modell (`v4`, ohne Kasseler Bildanteile) offen geteilt. Sollten Sie uns bestätigen können, dass die *Ms. chem.*-Digitalisate durchgängig unter **Public Domain Mark 1.0** stehen, stellen wir sehr gerne auch die `v5`-Modellgewichte offen für die Forschung (und weitere naturwissenschaftliche ORKA-Bestände wie *Ms. math.*, *Ms. astron.* oder *Ms. med.*) bereit!

Falls das Datenpaket oder das HTR-Modell für Ihre Wissenschafts-, Editions- oder Digital-Humanities-Arbeit in Kassel von Interesse ist oder Sie Korrekturhinweise zu Metadaten oder Verlinkungen haben, freuen wir uns jederzeit über Ihre Rückmeldung!

---

*Brief English Summary:*
Dear UB Kassel Special Collections & ORKA Team,
Thank you for making Landgrave Moritz of Hesse-Kassel's *Alchemica* (`2°/4°/8° Ms. chem. et alchem.`, 190 codices, 52,540 canvases) openly accessible via IIIF. As part of the open-source Rediscover project, we have published:
- **Layer 1 Diplomatic HTR** (`human_verified: false`, strict zero-image release — `8.08M` words, `221,186` transcribed Unicode alchemical/apothecary symbols): Zenodo https://doi.org/10.5281/zenodo.25894002 · Hugging Face https://huggingface.co/datasets/frohrweck/kassel-alchemica-htr
- **Layer 2 Bilingual Enrichment (`EN`+`DE`)** (27,215 lab protocols, 56,447 Decknamen decodings, 10,093-actor court social graph & standoff `postcorr_l2_v1` overlay): Zenodo https://doi.org/10.5281/zenodo.25894523 · Hugging Face https://huggingface.co/datasets/frohrweck/kassel-alchemica-enrichment
- **Open Alchemy/Apothecary HTR Specialist (`CC-BY-4.0`):** `kassel_alchemica_ppocrv6_ft_synth_v4.safetensors` (https://huggingface.co/frohrweck/rediscover-models/blob/main/kraken/kassel_alchemica_ppocrv6_ft_synth_v4.safetensors), trained strictly on 100% open `CC-BY-4.0`/`Apache-2.0`/`OFL-1.1` data (zero Kassel pixels), boosting zero-shot symbol recall `5.5×` (`9.3% → 51.2%` [22/43] vs `0/35` planetary symbols on standard German Kanzlei HTR) and cutting Kassel CER `29.08% → 24.91%` on held-out ground truth (`Bozen 6.49%`, `Ludwig V. 9.27%`). Our production real-ink patch-bank model (`v5`, `357` strictly disjoint glyphs) reaches **`72.1%` overall (`31/43`, `7.75×`) / `81.3%` planetary-alchemical symbol recall** and **`23.47%` CER** (`Ludwig V. 9.04%`); if you can confirm `Public Domain Mark 1.0` across the *Ms. chem.* scans, we would be delighted to publish `v5` openly as well.

Mit freundlichen Grüßen / Kind regards,
Florian Rohrweck
Rediscover Project (https://github.com/Flokey82/rediscover)
