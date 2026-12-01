"""Curated open-access Classical, Late Antique & Medieval Latin medical, botanical, and culinary fetcher.

Sources (all public domain / CC-BY-SA):
  - PerseusDL/canonical-latinLit (TEI-XML: Celsus, Pliny the Elder, Columella + Caesar/Cicero/Livy/Apuleius background)
  - The Latin Library (HTML: Cato, Vitruvius Book VII, Isidore of Seville Etymologiae IV/XII/XVI/XVII/XX)
  - Latin Wikisource (MediaWiki API: Macer Floridus De Viribus Herbarum, Walafrid Strabo Hortulus,
    Anthimus De Observatione Ciborum, Apicius De Re Coquinaria Books I-X)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

PERSEUS_LATIN_RAW = "https://raw.githubusercontent.com/PerseusDL/canonical-latinLit/master/data"
LATIN_LIBRARY_BASE = "https://www.thelatinlibrary.com"
LA_WIKISOURCE_API = "https://la.wikisource.org/w/api.php"

USER_AGENT = "RediscoverResearchBot/0.2 (https://github.com/rediscover; philology@example.org)"

CURATED_LATIN_MEDICAL: list[dict[str, Any]] = [
    # --- Early Roman Agriculture & Herbal Remedies ---
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/cato/cato.agri.html",
        "filename": "0160BCECato.DeAgriCultura.html",
        "doc_id": "0160BCECato.DeAgriCultura",
        "title": "De Agri Cultura (Cato the Elder — Herbal & Wine Remedies)",
        "author": "Cato the Elder",
        "date_ah": -160,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/vitruvius/vitruvius7.html",
        "filename": "0025BCEVitruvius.DeArchitectura7_Pigments.html",
        "doc_id": "0025BCEVitruvius.DeArchitectura7_Pigments",
        "title": "De Architectura Book VII (Vitruvius — Minerals, Cinnabar & Pigments)",
        "author": "Vitruvius",
        "date_ah": -25,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    # --- Imperial Roman Medicine, Pharmacology & Botany (Perseus TEI-XML) ---
    {
        "kind": "perseus_xml",
        "rel_path": "phi0836/phi002/phi0836.phi002.perseus-lat6.xml",
        "filename": "0035Celsus.DeMedicina.xml",
        "doc_id": "0035Celsus.DeMedicina",
        "title": "De Medicina (Aulus Cornelius Celsus)",
        "author": "Celsus",
        "date_ah": 35,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "kind": "perseus_xml",
        "rel_path": "phi0845/phi002/phi0845.phi002.perseus-lat3.xml",
        "filename": "0065Columella.DeReRustica.xml",
        "doc_id": "0065Columella.DeReRustica",
        "title": "De Re Rustica (Columella — Veterinary Medicine, Herbal Wines & Preserves)",
        "author": "Columella",
        "date_ah": 65,
        "region": "Hispania / Rome",
        "source_type": "latin_classical",
    },
    {
        "kind": "perseus_xml_shared",
        "shared_file": "_raw_0077Pliny.NaturalisHistoria_full.xml",
        "rel_path": "phi0978/phi001/phi0978.phi001.perseus-lat2.xml",
        "filename": "0077Pliny.NaturalisHistoria_BotanyRemedies.txt",
        "books": [20, 21, 22, 23, 24, 25, 26, 27],
        "doc_id": "0077Pliny.NaturalisHistoria_BotanyRemedies",
        "title": "Naturalis Historia Books XX–XXVII (Pliny — Botanical Materia Medica)",
        "author": "Pliny the Elder",
        "date_ah": 77,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "kind": "perseus_xml_shared",
        "shared_file": "_raw_0077Pliny.NaturalisHistoria_full.xml",
        "rel_path": "phi0978/phi001/phi0978.phi001.perseus-lat2.xml",
        "filename": "0077Pliny.NaturalisHistoria_AnimalRemedies.txt",
        "books": [28, 29, 30, 31, 32],
        "doc_id": "0077Pliny.NaturalisHistoria_AnimalRemedies",
        "title": "Naturalis Historia Books XXVIII–XXXII (Pliny — Animal & Aquatic Remedies)",
        "author": "Pliny the Elder",
        "date_ah": 77,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "kind": "perseus_xml_shared",
        "shared_file": "_raw_0077Pliny.NaturalisHistoria_full.xml",
        "rel_path": "phi0978/phi001/phi0978.phi001.perseus-lat2.xml",
        "filename": "0077Pliny.NaturalisHistoria_MineralsMetals.txt",
        "books": [33, 34, 35, 36, 37],
        "doc_id": "0077Pliny.NaturalisHistoria_MineralsMetals",
        "title": "Naturalis Historia Books XXXIII–XXXVII (Pliny — Minerals, Metals & Stones)",
        "author": "Pliny the Elder",
        "date_ah": 77,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    # --- Late Antique Roman Cookbook & Frankish Dietetics (Wikisource) ---
    {
        "kind": "wikisource_multi",
        "pages": [
            "De re coquinaria/Liber I",
            "De re coquinaria/Liber II",
            "De re coquinaria/Liber III",
            "De re coquinaria/Liber IV",
            "De re coquinaria/Liber V",
            "De re coquinaria/Liber VI",
            "De re coquinaria/Liber VII",
            "De re coquinaria/Liber VIII",
            "De re coquinaria/Liber IX",
            "De re coquinaria/Liber X",
        ],
        "filename": "0400Apicius.DeReCoquinaria.txt",
        "doc_id": "0400Apicius.DeReCoquinaria",
        "title": "De Re Coquinaria (Apicius — Roman Cookbook & Spices)",
        "author": "Apicius",
        "date_ah": 400,
        "region": "Italy / Rome",
        "source_type": "cookbook_dietetics",
    },
    {
        "kind": "wikisource_single",
        "page": "De observatione ciborum",
        "filename": "0511Anthimus.DeObservationeCiborum.txt",
        "doc_id": "0511Anthimus.DeObservationeCiborum",
        "title": "De Observatione Ciborum (Anthimus — Frankish Court Medical Dietetics)",
        "author": "Anthimus",
        "date_ah": 511,
        "region": "Gaul / Frankish Kingdom",
        "source_type": "cookbook_dietetics",
    },
    # --- Early Medieval Visigothic Encyclopedia (Isidore of Seville, 625 CE) ---
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/isidore/4.shtml",
        "filename": "0625Isidore.Etymologiae04_Medicina.shtml",
        "doc_id": "0625Isidore.Etymologiae04_Medicina",
        "title": "Etymologiae Book IV: De Medicina (Isidore of Seville)",
        "author": "Isidore of Seville",
        "date_ah": 625,
        "region": "Hispania / Seville",
        "source_type": "medieval_latin",
    },
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/isidore/12.shtml",
        "filename": "0625Isidore.Etymologiae12_Animalia.shtml",
        "doc_id": "0625Isidore.Etymologiae12_Animalia",
        "title": "Etymologiae Book XII: De Animalibus (Isidore of Seville)",
        "author": "Isidore of Seville",
        "date_ah": 625,
        "region": "Hispania / Seville",
        "source_type": "medieval_latin",
    },
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/isidore/16.shtml",
        "filename": "0625Isidore.Etymologiae16_LapidesMetalla.shtml",
        "doc_id": "0625Isidore.Etymologiae16_LapidesMetalla",
        "title": "Etymologiae Book XVI: De Lapidibus et Metallis (Isidore of Seville)",
        "author": "Isidore of Seville",
        "date_ah": 625,
        "region": "Hispania / Seville",
        "source_type": "medieval_latin",
    },
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/isidore/17.shtml",
        "filename": "0625Isidore.Etymologiae17_Botanica.shtml",
        "doc_id": "0625Isidore.Etymologiae17_Botanica",
        "title": "Etymologiae Book XVII: De Rebus Rusticiss / Botany & Spices (Isidore)",
        "author": "Isidore of Seville",
        "date_ah": 625,
        "region": "Hispania / Seville",
        "source_type": "medieval_latin",
    },
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/isidore/20.shtml",
        "filename": "0625Isidore.Etymologiae20_Cibaria.shtml",
        "doc_id": "0625Isidore.Etymologiae20_Cibaria",
        "title": "Etymologiae Book XX: Foods, Wines & Vessels (Isidore of Seville)",
        "author": "Isidore of Seville",
        "date_ah": 625,
        "region": "Hispania / Seville",
        "source_type": "cookbook_dietetics",
    },
    # --- Carolingian & High Medieval Monastic Herbals (Wikisource) ---
    {
        "kind": "wikisource_single",
        "page": "Hortulus",
        "filename": "0840WalafridStrabo.Hortulus.txt",
        "doc_id": "0840WalafridStrabo.Hortulus",
        "title": "Hortulus / De Cultura Hortorum (Walafrid Strabo — Carolingian Abbey Herbal)",
        "author": "Walafrid Strabo",
        "date_ah": 840,
        "region": "Germany / Reichenau",
        "source_type": "medieval_herbal",
    },
    {
        "kind": "wikisource_single",
        "page": "De viribus herbarum",
        "filename": "1070MacerFloridus.DeViribusHerbarum.txt",
        "doc_id": "1070MacerFloridus.DeViribusHerbarum",
        "title": "De Viribus Herbarum / Macer Floridus (Odo of Meung — Medieval Herbal)",
        "author": "Odo of Meung (Macer Floridus)",
        "date_ah": 1070,
        "region": "France / Loire Valley",
        "source_type": "medieval_herbal",
    },
    # --- Additional Roman Agronomy, Architecture, Spices & Trees ---
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/varro.rr1.html",
        "filename": "0037BCEVarro.DeReRustica1.html",
        "doc_id": "0037BCEVarro.DeReRustica1",
        "title": "De Re Rustica Book I (Varro — Roman Agronomy, Oil & Wine)",
        "author": "Varro",
        "date_ah": -37,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/varro.rr2.html",
        "filename": "0037BCEVarro.DeReRustica2.html",
        "doc_id": "0037BCEVarro.DeReRustica2",
        "title": "De Re Rustica Book II (Varro — Livestock, Wool, Milk & Cheese-Making)",
        "author": "Varro",
        "date_ah": -37,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/varro.rr3.html",
        "filename": "0037BCEVarro.DeReRustica3.html",
        "doc_id": "0037BCEVarro.DeReRustica3",
        "title": "De Re Rustica Book III (Varro — Beekeeping, Honey, Fishponds & Game)",
        "author": "Varro",
        "date_ah": -37,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/vitruvius/vitruvius1.html",
        "filename": "0025BCEVitruvius.DeArchitectura1_Urbanism.html",
        "doc_id": "0025BCEVitruvius.DeArchitectura1_Urbanism",
        "title": "De Architectura Book I (Vitruvius — Engineering Principles, Site & Winds)",
        "author": "Vitruvius",
        "date_ah": -25,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/vitruvius/vitruvius2.html",
        "filename": "0025BCEVitruvius.DeArchitectura2_Materials.html",
        "doc_id": "0025BCEVitruvius.DeArchitectura2_Materials",
        "title": "De Architectura Book II (Vitruvius — Concrete, Lime, Bricks & Timber)",
        "author": "Vitruvius",
        "date_ah": -25,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/vitruvius/vitruvius5.html",
        "filename": "0025BCEVitruvius.DeArchitectura5_AcousticsHarbors.html",
        "doc_id": "0025BCEVitruvius.DeArchitectura5_AcousticsHarbors",
        "title": "De Architectura Book V (Vitruvius — Acoustics, Baths & Marine Concrete Harbors)",
        "author": "Vitruvius",
        "date_ah": -25,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/vitruvius/vitruvius8.html",
        "filename": "0025BCEVitruvius.DeArchitectura8_Hydraulics.html",
        "doc_id": "0025BCEVitruvius.DeArchitectura8_Hydraulics",
        "title": "De Architectura Book VIII (Vitruvius — Hydraulics, Aqueducts & Mineral Waters)",
        "author": "Vitruvius",
        "date_ah": -25,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/vitruvius/vitruvius9.html",
        "filename": "0025BCEVitruvius.DeArchitectura9_ClocksAstronomy.html",
        "doc_id": "0025BCEVitruvius.DeArchitectura9_ClocksAstronomy",
        "title": "De Architectura Book IX (Vitruvius — Sundials, Water Clocks & Archimedes)",
        "author": "Vitruvius",
        "date_ah": -25,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/vitruvius/vitruvius10.html",
        "filename": "0025BCEVitruvius.DeArchitectura10_Machines.html",
        "doc_id": "0025BCEVitruvius.DeArchitectura10_Machines",
        "title": "De Architectura Book X (Vitruvius — Cranes, Waterwheels, Gears & Pumps)",
        "author": "Vitruvius",
        "date_ah": -25,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "kind": "wikisource_single",
        "page": "De Arboribus",
        "filename": "0065Columella.DeArboribus.txt",
        "doc_id": "0065Columella.DeArboribus",
        "title": "De Arboribus (Columella — Trees, Vines, Olives & Grafting)",
        "author": "Columella",
        "date_ah": 65,
        "region": "Hispania / Rome",
        "source_type": "latin_classical",
    },
    {
        "kind": "perseus_xml_shared",
        "shared_file": "_raw_0077Pliny.NaturalisHistoria_full.xml",
        "rel_path": "phi0978/phi001/phi0978.phi001.perseus-lat2.xml",
        "filename": "0077Pliny.NaturalisHistoria_SpicesResinsOils.txt",
        "books": [12, 13, 14, 15],
        "doc_id": "0077Pliny.NaturalisHistoria_SpicesResinsOils",
        "title": "Naturalis Historia Books XII–XV (Pliny — Exotic Spices, Resins, Perfumes, Wines & Oils)",
        "author": "Pliny the Elder",
        "date_ah": 77,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "kind": "perseus_xml_shared",
        "shared_file": "_raw_0077Pliny.NaturalisHistoria_full.xml",
        "rel_path": "phi0978/phi001/phi0978.phi001.perseus-lat2.xml",
        "filename": "0077Pliny.NaturalisHistoria_TreesPitchCrops.txt",
        "books": [16, 17, 18, 19],
        "doc_id": "0077Pliny.NaturalisHistoria_TreesPitchCrops",
        "title": "Naturalis Historia Books XVI–XIX (Pliny — Forest Trees, Pitch, Flax & Garden Plants)",
        "author": "Pliny the Elder",
        "date_ah": 77,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    # --- Late Antique Agriculture & Veterinary Medicine (Palladius, c. 450 CE!) ---
    {
        "kind": "wikisource_multi",
        "pages": [
            "Opus agriculturae/I",
            "Opus agriculturae/II",
            "Opus agriculturae/III",
            "Opus agriculturae/IV",
            "Opus agriculturae/V",
            "Opus agriculturae/VI",
            "Opus agriculturae/VII",
            "Opus agriculturae/VIII",
            "Opus agriculturae/IX",
            "Opus agriculturae/X",
            "Opus agriculturae/XI",
            "Opus agriculturae/XII",
            "Opus agriculturae/XIII",
        ],
        "filename": "0450Palladius.OpusAgriculturae.txt",
        "doc_id": "0450Palladius.OpusAgriculturae",
        "title": "Opus Agriculturae Books I–XIII (Palladius — Late Antique Herbs, Wines & Grafting)",
        "author": "Palladius",
        "date_ah": 450,
        "region": "Italy / Gaul",
        "source_type": "medieval_latin",
    },
    {
        "kind": "wikisource_single",
        "page": "Opus agriculturae/XIV",
        "filename": "0450Palladius.DeVeterinariaMedicina.txt",
        "doc_id": "0450Palladius.DeVeterinariaMedicina",
        "title": "De Veterinaria Medicina / Opus Agriculturae Book XIV (Palladius — Veterinary Remedies)",
        "author": "Palladius",
        "date_ah": 450,
        "region": "Italy / Gaul",
        "source_type": "medieval_latin",
    },
    # --- Early Medieval Visigothic Science & Crafts (Isidore, 613-625 CE) ---
    {
        "kind": "wikisource_single",
        "page": "De natura rerum (Isidorus)",
        "filename": "0613Isidore.DeNaturaRerum.txt",
        "doc_id": "0613Isidore.DeNaturaRerum",
        "title": "De Natura Rerum (Isidore of Seville — Elements, Meteorology & Natural Philosophy)",
        "author": "Isidore of Seville",
        "date_ah": 613,
        "region": "Hispania / Seville",
        "source_type": "medieval_latin",
    },
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/isidore/11.shtml",
        "filename": "0625Isidore.Etymologiae11_Anatomia.shtml",
        "doc_id": "0625Isidore.Etymologiae11_Anatomia",
        "title": "Etymologiae Book XI: De Homine / Human Anatomy (Isidore of Seville)",
        "author": "Isidore of Seville",
        "date_ah": 625,
        "region": "Hispania / Seville",
        "source_type": "medieval_latin",
    },
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/isidore/13.shtml",
        "filename": "0625Isidore.Etymologiae13_ElementaAquae.shtml",
        "doc_id": "0625Isidore.Etymologiae13_ElementaAquae",
        "title": "Etymologiae Book XIII: Elements, Mineral Springs & Waters (Isidore of Seville)",
        "author": "Isidore of Seville",
        "date_ah": 625,
        "region": "Hispania / Seville",
        "source_type": "medieval_latin",
    },
    {
        "kind": "http_html",
        "url": f"{LATIN_LIBRARY_BASE}/isidore/19.shtml",
        "filename": "0625Isidore.Etymologiae19_CraftsTextiles.shtml",
        "doc_id": "0625Isidore.Etymologiae19_CraftsTextiles",
        "title": "Etymologiae Book XIX: Ships, Buildings, Textiles, Dyes & Tools (Isidore)",
        "author": "Isidore of Seville",
        "date_ah": 625,
        "region": "Hispania / Seville",
        "source_type": "medieval_latin",
    },
    # --- Carolingian Encyclopedia (Hrabanus Maurus, c. 844 CE — 9th c. CE!) ---
    {
        "kind": "wikisource_single",
        "page": "De rerum naturis (Rabanus)/VI",
        "filename": "0844HrabanusMaurus.DeRerumNaturis06_Anatomia.txt",
        "doc_id": "0844HrabanusMaurus.DeRerumNaturis06_Anatomia",
        "title": "De Rerum Naturis Book VI: Human Anatomy (Hrabanus Maurus)",
        "author": "Hrabanus Maurus",
        "date_ah": 844,
        "region": "Germany / Fulda",
        "source_type": "medieval_latin",
    },
    {
        "kind": "wikisource_single",
        "page": "De rerum naturis (Rabanus)/VIII",
        "filename": "0844HrabanusMaurus.DeRerumNaturis08_Animalia.txt",
        "doc_id": "0844HrabanusMaurus.DeRerumNaturis08_Animalia",
        "title": "De Rerum Naturis Book VIII: Animals & Venoms (Hrabanus Maurus)",
        "author": "Hrabanus Maurus",
        "date_ah": 844,
        "region": "Germany / Fulda",
        "source_type": "medieval_latin",
    },
    {
        "kind": "wikisource_single",
        "page": "De rerum naturis (Rabanus)/XVII",
        "filename": "0844HrabanusMaurus.DeRerumNaturis17_LapidesMetalla.txt",
        "doc_id": "0844HrabanusMaurus.DeRerumNaturis17_LapidesMetalla",
        "title": "De Rerum Naturis Book XVII: Stones, Gems & Metals (Hrabanus Maurus)",
        "author": "Hrabanus Maurus",
        "date_ah": 844,
        "region": "Germany / Fulda",
        "source_type": "medieval_latin",
    },
    {
        "kind": "wikisource_single",
        "page": "De rerum naturis (Rabanus)/XVIII",
        "filename": "0844HrabanusMaurus.DeRerumNaturis18_Medicina.txt",
        "doc_id": "0844HrabanusMaurus.DeRerumNaturis18_Medicina",
        "title": "De Rerum Naturis Book XVIII: Medicine, Weights & Measures (Hrabanus Maurus)",
        "author": "Hrabanus Maurus",
        "date_ah": 844,
        "region": "Germany / Fulda",
        "source_type": "medieval_latin",
    },
    {
        "kind": "wikisource_single",
        "page": "De rerum naturis (Rabanus)/XIX",
        "filename": "0844HrabanusMaurus.DeRerumNaturis19_Botanica.txt",
        "doc_id": "0844HrabanusMaurus.DeRerumNaturis19_Botanica",
        "title": "De Rerum Naturis Book XIX: Trees, Herbs, Spices & Aromatics (Hrabanus Maurus)",
        "author": "Hrabanus Maurus",
        "date_ah": 844,
        "region": "Germany / Fulda",
        "source_type": "medieval_herbal",
    },
    {
        "kind": "wikisource_single",
        "page": "De rerum naturis (Rabanus)/XXII",
        "filename": "0844HrabanusMaurus.DeRerumNaturis22_Cibaria.txt",
        "doc_id": "0844HrabanusMaurus.DeRerumNaturis22_Cibaria",
        "title": "De Rerum Naturis Book XXII: Foods, Drinks & Culinary Vessels (Hrabanus Maurus)",
        "author": "Hrabanus Maurus",
        "date_ah": 844,
        "region": "Germany / Fulda",
        "source_type": "cookbook_dietetics",
    },
    # --- High Medieval Scholastic Natural History (Albertus Magnus, c. 1260 CE!) ---
    {
        "kind": "wikisource_single",
        "page": "De animalibus/Liber XXII",
        "filename": "1260AlbertusMagnus.DeAnimalibus22.txt",
        "doc_id": "1260AlbertusMagnus.DeAnimalibus22",
        "title": "De Animalibus Book XXII (Albertus Magnus — Quadrupeds & Animal Materia Medica, citing Avicenna)",
        "author": "Albertus Magnus",
        "date_ah": 1260,
        "region": "Germany / Cologne",
        "source_type": "medieval_latin",
    },
    # --- Renaissance Metallurgy, Vitriols, Alums & Furnace Chemistry (Agricola, 1556 CE) ---
    {
        "kind": "wikisource_multi",
        "pages": [
            "De re metallica/Liber I",
            "De re metallica/Liber II",
            "De re metallica/Liber III",
            "De re metallica/Liber IV",
            "De re metallica/Liber V",
            "De re metallica/Liber VI",
        ],
        "filename": "1556Agricola.DeReMetallica_I_VI.txt",
        "doc_id": "1556Agricola.DeReMetallica_I_VI",
        "title": "De Re Metallica Books I–VI (Georgius Agricola — Mining, Ores & Veins)",
        "author": "Georgius Agricola",
        "date_ah": 1556,
        "region": "Germany / Saxony",
        "source_type": "medieval_latin",
    },
    {
        "kind": "wikisource_multi",
        "pages": [
            "De re metallica/Liber VII",
            "De re metallica/Liber VIII",
            "De re metallica/Liber IX",
            "De re metallica/Liber X",
            "De re metallica/Liber XI",
            "De re metallica/Liber XII",
        ],
        "filename": "1556Agricola.DeReMetallica_VII_XII.txt",
        "doc_id": "1556Agricola.DeReMetallica_VII_XII",
        "title": "De Re Metallica Books VII–XII (Georgius Agricola — Assaying, Smelting, Vitriols, Alums & Salts)",
        "author": "Georgius Agricola",
        "date_ah": 1556,
        "region": "Germany / Saxony",
        "source_type": "medieval_latin",
    },
]

# General non-medical Classical Latin prose works (Perseus TEI-XML) for empirical Layer-0 Latin vocab
CURATED_LATIN_BACKGROUND: list[dict[str, Any]] = [
    {"rel_path": "phi0448/phi001/phi0448.phi001.perseus-lat2.xml", "doc_id": "BG_Caesar_BellumGallicum"},
    {"rel_path": "phi0474/phi013/phi0474.phi013.perseus-lat2.xml", "doc_id": "BG_Cicero_InCatilinam"},
    {"rel_path": "phi0914/phi001/phi0914.phi001.perseus-lat2.xml", "doc_id": "BG_Livy_AbUrbeCondita"},
    {"rel_path": "phi1212/phi002/phi1212.phi002.perseus-lat1.xml", "doc_id": "BG_Apuleius_Metamorphoses"},
]


def _fetch_wikisource_page(client: httpx.Client, title: str) -> str:
    import html as _html
    import re as _re

    r = client.get(
        LA_WIKISOURCE_API,
        params={
            "action": "query",
            "titles": title,
            "prop": "revisions",
            "rvprop": "content",
            "rvslots": "main",
            "format": "json",
        },
    )
    if r.status_code != 200:
        return ""
    pages = r.json().get("query", {}).get("pages", {})
    raw = ""
    for pid, pd in pages.items():
        if pid == "-1":
            continue
        revs = pd.get("revisions", [])
        if revs:
            raw = revs[0].get("slots", {}).get("main", {}).get("*", "")
            break
    # If the page uses ProofreadPage <pages .../> transclusion (e.g. Agricola De Re Metallica),
    # fetch the rendered HTML via action=parse and strip tags to get the full Latin text.
    if "<pages " in raw or "<pages\n" in raw:
        rp = client.get(
            LA_WIKISOURCE_API,
            params={
                "action": "parse",
                "page": title,
                "prop": "text",
                "disableeditsection": "1",
                "format": "json",
            },
        )
        if rp.status_code == 200:
            html_txt = rp.json().get("parse", {}).get("text", {}).get("*", "")
            if html_txt:
                html_txt = _re.sub(r"<(script|style|table)[^>]*>.*?</\1>", " ", html_txt, flags=_re.S | _re.I)
                html_txt = _re.sub(r"<span[^>]*class=\"[^\"]*pagenum[^\"]*\"[^>]*>.*?</span>", " ", html_txt, flags=_re.S | _re.I)
                html_txt = _re.sub(r"</(?:p|div|br|h\d|li)[^>]*>", "\n\n", html_txt, flags=_re.I)
                plain = _html.unescape(_re.sub(r"<[^>]+>", " ", html_txt))
                return "\n\n".join(" ".join(p.split()) for p in plain.split("\n\n") if len(p.strip()) > 3)
    return raw


def fetch_latin_medical_corpus(
    target_dir: Path,
    background_dir: Path,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Download curated Classical, Late Antique & Medieval Latin medical/botanical/culinary texts."""
    target_dir.mkdir(parents=True, exist_ok=True)
    background_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT}

    manifest: list[dict[str, Any]] = []
    downloaded_bg: list[Path] = []

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        for item in CURATED_LATIN_MEDICAL:
            kind = item["kind"]
            fname = item["filename"]
            dest = target_dir / fname

            if not dest.exists() or dest.stat().st_size < 500:
                if kind == "perseus_xml":
                    url = f"{PERSEUS_LATIN_RAW}/{item['rel_path']}"
                    r = client.get(url)
                    if r.status_code != 200 or "<TEI" not in r.text[:1000]:
                        continue
                    dest.write_bytes(r.content)
                elif kind == "perseus_xml_shared":
                    from rediscover.domains.latin_medieval.normalizer import parse_latin_file

                    raw_dest = target_dir / item["shared_file"]
                    if not raw_dest.exists() or raw_dest.stat().st_size < 500:
                        url = f"{PERSEUS_LATIN_RAW}/{item['rel_path']}"
                        r = client.get(url)
                        if r.status_code != 200 or "<TEI" not in r.text[:1000]:
                            continue
                        raw_dest.write_bytes(r.content)
                    _, passages = parse_latin_file(raw_dest, metadata={"books": item["books"]})
                    if not passages:
                        continue
                    dest.write_text("\n\n".join(p.raw_text for p in passages), encoding="utf-8")
                elif kind == "http_html":
                    r = client.get(item["url"])
                    if r.status_code != 200 or len(r.content) < 500:
                        continue
                    dest.write_bytes(r.content)
                elif kind == "wikisource_single":
                    txt = _fetch_wikisource_page(client, item["page"])
                    if len(txt) < 500:
                        continue
                    dest.write_text(txt, encoding="utf-8")
                elif kind == "wikisource_multi":
                    import time as _time

                    parts: list[str] = []
                    for pg in item["pages"]:
                        t = _fetch_wikisource_page(client, pg)
                        if len(t) >= 200:
                            parts.append(t)
                        _time.sleep(0.15)
                    if not parts:
                        continue
                    dest.write_text("\n\n".join(parts), encoding="utf-8")

            if dest.exists() and dest.stat().st_size >= 500:
                entry = {
                    k: v
                    for k, v in item.items()
                    if k not in {"kind", "pages"}
                }
                entry["uri"] = f"latin_medieval:{item['doc_id']}"
                manifest.append(entry)

        for item in CURATED_LATIN_BACKGROUND:
            fname = f"{item['doc_id']}.xml"
            dest = background_dir / fname
            if not dest.exists() or dest.stat().st_size < 500:
                url = f"{PERSEUS_LATIN_RAW}/{item['rel_path']}"
                r = client.get(url)
                if r.status_code != 200 or "<TEI" not in r.text[:1000]:
                    continue
                dest.write_bytes(r.content)
            if dest.exists() and dest.stat().st_size >= 500:
                downloaded_bg.append(dest)

    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "target_count": len(manifest),
        "background_count": len(downloaded_bg),
        "manifest_path": str(target_dir / "manifest.json"),
    }
