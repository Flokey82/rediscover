Subject: Offener HTR-Volltextdatensatz zu Rudolf Gwalther, Thesaurus Hottingerianus, Wickiana & Simler-Registern (ZB Zürich / e-manuscripta.ch) — CC-BY-4.0

Sehr geehrtes Team der Zentralbibliothek Zürich und von e-manuscripta.ch,

vielen herzlichen Dank für die hervorragende Digitalisierung der Zürcher Reformationshandschriften sowie die vorbildliche Bereitstellung unter **Public Domain Mark 1.0 (`PDM 1.0`)** und offenem IIIF-Zugang!

Ich möchte Sie aus Höflichkeit und wissenschaftlicher Transparenz gerne darüber informieren, dass im Rahmen des Open-Source-Projekts **Rediscover** ein vollständiger, maschinell erzeugter **diplomatischer HTR-Volltextdatensatz (Layer 1, v1.0)** sowie eine separat gekennzeichnete **zweisprachige Erschließungs- und Übersetzungsschicht (`EN` + `DE`, TEI-CMIF & Akteursnetzwerk, Layer 2)** über **71 bisher nicht volltexttranskribierte Bände (`22.020` Digitalisat-Seiten, `4.178.248` Wörter)** aus Ihren Beständen erstellt wurden:

- **Abgedeckte Bestände (`100% PDM 1.0`, ohne `Ms D 152`):**
  - `33` eigenhändige Einzelbriefe von und an **Rudolf Gwalther** (`1540–1582`)
  - **Thesaurus Hottingerianus** (`Ms F 37–42`, `Ms F 46–47`, `Ms F 57`) sowie Zürcher Diplomatie- und `Ms S`-Auszüge (`Ms B 29`, `Ms Briefe fol, Bellièvre 1.1`, `Ms S 148`, `Ms S 154`)
  - **Wickiana** (`Ms F 18–23`, `Ms F 25–35`, `1568–1587`, ohne das bereits transkribierte `Ms F 24`)
  - **Simler- & Hottinger-Gesamtregister** (`Ms E 128–131`, `Ms St 287` — `42.540` automatisch indizierte Korrespondenz-Einträge im TEI-CMIF-Format)
- **Zenodo (Layer 1 HTR, zitierfähige DOI):** https://doi.org/10.5281/zenodo.25864457
- **Zenodo (Layer 2 Übersetzungen & TEI-CMIF):** https://doi.org/10.5281/zenodo.25864462
- **Hugging Face (Layer 1 Volltextsuche im Browser):** https://huggingface.co/datasets/frohrweck/gwalther-simler-zurich-htr
- **Hugging Face (Layer 2 Übersetzungen EN/DE, TEI-CMIF & Akteursnetzwerk):** https://huggingface.co/datasets/frohrweck/gwalther-simler-zurich-enrichment
- **Verwendetes kommerziell nutzbares Open-Weight-HTR-Modell (`zurich_reformation_16c_ppocrv6_ft_synth_v1`, `CC-BY-SA-4.0`, `4,30%` CER auf Gwalther-Testseiten):** https://huggingface.co/frohrweck/rediscover-models
- **Quellcode / Pipeline (`Apache-2.0`):** https://github.com/Flokey82/rediscover

### Hinweise zu Bildrechten & wissenschaftlicher Transparenz

- **Keine Bildweiterverbreitung (`images_redistributed: false`):** Obwohl alle 71 ausgewählten Bände unter `PDM 1.0` stehen, enthält der Datensatz ausschließlich Texttranskriptionen und Metadaten; jede einzelne Seite verlinkt über die persistenten `e-manuscripta.ch`-DOIs (`10.7891/e-manuscripta-*`) und IIIF-Canvas-URIs direkt auf die Originale bei der Zentralbibliothek Zürich.
- **Klare Trennung von Layer 1 & Layer 2 (`human_verified: false`):** Alle diplomatischen HTR-Transkriptionen (Layer 1, mediane Seitenkonfidenz `0,9605`) sowie die KI-gestützten Übersetzungen und Entitäten (Layer 2, `google/gemma-4-31b-it`) sind durchgehend als ungeprüft (`human_verified: false`) gekennzeichnet und strikt voneinander getrennt. Der Datensatz versteht sich ausdrücklich als **Such- und Erschließungshilfe** ergänzend zu kritischen Editionen und den Originalhandschriften.

Über Rückmeldungen, Hinweise zur Zitierweise oder Interesse an einer Einbindung in Ihre Forschungs- oder Katalogangebote freue ich mich jederzeit!

Mit freundlichen Grüßen

**Florian Rohrweck**

---

*(English summary: Courtesy notice that a CC-BY-4.0 Layer 1 diplomatic HTR index [`human_verified: false`, 71 volumes, 22,020 canvases, 4,178,248 words, zero images redistributed] and separate Layer 2 bilingual EN+DE translation/TEI-CMIF/social-graph dataset covering Rudolf Gwalther correspondence, Thesaurus Hottingerianus, Wickiana, and the Simler/Hottinger Indexes have been prepared from Zentralbibliothek Zürich's PDM 1.0 e-manuscripta.ch holdings, linking every page directly back to persistent e-manuscripta.ch DOIs and IIIF canvas URIs.)*
