"""Curated OpenGreekAndLatin/First1KGreek medical, botanical, toxicological, and papyrus TEI-XML fetcher."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

FIRST1K_RAW_BASE = "https://raw.githubusercontent.com/OpenGreekAndLatin/First1KGreek/master/data"

# Curated high-signal Ancient & Late Antique Greek medical, botanical, pharmacological,
# toxicological, and Greco-Egyptian papyrus works (all verified open CC-BY-SA TEI-XML!)
CURATED_GREEK_MEDICAL: list[dict[str, Any]] = [
    # --- Dioscorides (1st c. CE Cilicia/Anatolia) ---
    {
        "rel_path": "tlg0656/tlg001/tlg0656.tlg001.1st1K-grc1.xml",
        "doc_id": "0065Dioscorides.DeMateriaMedica",
        "title": "De Materia Medica (Pedanius Dioscorides)",
        "author": "Dioscorides",
        "date_ah": 65,
        "region": "Anatolia / Cilicia",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0656/tlg002/tlg0656.tlg002.1st1K-grc1.xml",
        "doc_id": "0065Dioscorides.DeSimplicibus",
        "title": "Euporista / De Simplicibus Medicinis (Dioscorides)",
        "author": "Dioscorides",
        "date_ah": 65,
        "region": "Anatolia / Cilicia",
        "source_type": "first1kgreek",
    },
    # --- Anonymus Londinensis (1st c. CE Greco-Egyptian Medical Papyrus!) ---
    {
        "rel_path": "tlg0643/tlg001/tlg0643.tlg001.1st1K-grc1.xml",
        "doc_id": "0100AnonLondinensis.MedicalPapyrus",
        "title": "Anonymus Londinensis (Greco-Egyptian Medical Papyrus)",
        "author": "Anonymous (Egypt)",
        "date_ah": 100,
        "region": "Egypt",
        "source_type": "greek_papyrus",
    },
    # --- Rufus & Soranus of Ephesus (1st-2nd c. CE) ---
    {
        "rel_path": "tlg0564/tlg001/tlg0564.tlg001.1st1K-grc1.xml",
        "doc_id": "0100RufusEphesius.MedicalWorks",
        "title": "Medical Treatises (Rufus of Ephesus)",
        "author": "Rufus of Ephesus",
        "date_ah": 100,
        "region": "Ephesus / Egypt",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0565/tlg001/tlg0565.tlg001.1st1K-grc1.xml",
        "doc_id": "0110Soranus.Gynaecia",
        "title": "Gynaecia (Soranus of Ephesus)",
        "author": "Soranus of Ephesus",
        "date_ah": 110,
        "region": "Ephesus / Rome",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0565/tlg002/tlg0565.tlg002.1st1K-grc1.xml",
        "doc_id": "0110Soranus.DeSignisFracturarum",
        "title": "De Signis Fracturarum (Soranus)",
        "author": "Soranus of Ephesus",
        "date_ah": 110,
        "region": "Ephesus / Rome",
        "source_type": "first1kgreek",
    },
    # --- Nicander of Colophon (2nd c. BCE Poisons & Antidotes) ---
    {
        "rel_path": "tlg0022/tlg001/tlg0022.tlg001.1st1K-grc1.xml",
        "doc_id": "0150BCENicander.Theriaca",
        "title": "Theriaca (Venomous Bites & Antidotes)",
        "author": "Nicander",
        "date_ah": -150,
        "region": "Anatolia / Colophon",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0022/tlg002/tlg0022.tlg002.1st1K-grc1.xml",
        "doc_id": "0150BCENicander.Alexipharmaca",
        "title": "Alexipharmaca (Poisons & Counter-Drugs)",
        "author": "Nicander",
        "date_ah": -150,
        "region": "Anatolia / Colophon",
        "source_type": "first1kgreek",
    },
    # --- Theophrastus (Botany, Perfumes, Stones/Minerals!) ---
    {
        "rel_path": "tlg0093/tlg001/tlg0093.tlg001.1st1K-grc1.xml",
        "doc_id": "0287BCETheophrastus.HistoriaPlantarum",
        "title": "Historia Plantarum (Enquiry into Plants)",
        "author": "Theophrastus",
        "date_ah": -287,
        "region": "Greece / Athens",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0093/tlg002/tlg0093.tlg002.1st1K-grc1.xml",
        "doc_id": "0287BCETheophrastus.DeCausisPlantarum",
        "title": "De Causis Plantarum",
        "author": "Theophrastus",
        "date_ah": -287,
        "region": "Greece / Athens",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0093/tlg003/tlg0093.tlg003.1st1K-grc1.xml",
        "doc_id": "0287BCETheophrastus.DeLapidibus",
        "title": "De Lapidibus (On Stones & Minerals)",
        "author": "Theophrastus",
        "date_ah": -287,
        "region": "Greece / Athens",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0093/tlg005/tlg0093.tlg005.1st1K-grc1.xml",
        "doc_id": "0287BCETheophrastus.DeOdoribus",
        "title": "De Odoribus (On Aromatics & Perfumes)",
        "author": "Theophrastus",
        "date_ah": -287,
        "region": "Greece / Athens",
        "source_type": "first1kgreek",
    },
    # --- Galen of Pergamon (2nd c. CE Pharmacology, Foods & Therapeutics) ---
    {
        "rel_path": "tlg0057/tlg037/tlg0057.tlg037.1st1K-grc1.xml",
        "doc_id": "0200Galen.DeAlimentorumFacultatibus",
        "title": "De Alimentorum Facultatibus (Properties of Foods — Dietetics)",
        "author": "Galen",
        "date_ah": 200,
        "region": "Pergamon / Rome",
        "source_type": "cookbook_dietetics",
    },
    {
        "rel_path": "tlg0057/tlg075/tlg0057.tlg075.1st1K-grc1.xml",
        "doc_id": "0200Galen.DeSimpliciumMedicamentorum",
        "title": "De Simplicium Medicamentorum Temperamentis (Simple Drugs)",
        "author": "Galen",
        "date_ah": 200,
        "region": "Pergamon / Rome",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0057/tlg076/tlg0057.tlg076.1st1K-grc1.xml",
        "doc_id": "0200Galen.DeCompositioneSecundumLocos",
        "title": "De Compositione Medicamentorum Secundum Locos (Compound Drugs by Place)",
        "author": "Galen",
        "date_ah": 200,
        "region": "Pergamon / Rome",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0057/tlg077/tlg0057.tlg077.1st1K-grc1.xml",
        "doc_id": "0200Galen.DeCompositionePerGenera",
        "title": "De Compositione Medicamentorum Per Genera (Katagenes!)",
        "author": "Galen",
        "date_ah": 200,
        "region": "Pergamon / Rome",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0057/tlg078/tlg0057.tlg078.1st1K-grc1.xml",
        "doc_id": "0200Galen.DeAntidotis",
        "title": "De Antidotis (Theriac & Compound Antidotes)",
        "author": "Galen",
        "date_ah": 200,
        "region": "Pergamon / Rome",
        "source_type": "first1kgreek",
    },
    # --- Hippocratic Pharmacological & Dietetic Treatises ---
    {
        "rel_path": "tlg0627/tlg010/tlg0627.tlg010.1st1K-grc1.xml",
        "doc_id": "0400BCEHippocrates.DeVictu",
        "title": "De Victu / Regimen (Hippocratic Dietetics)",
        "author": "Hippocratic Corpus",
        "date_ah": -400,
        "region": "Greece / Cos",
        "source_type": "cookbook_dietetics",
    },
    {
        "rel_path": "tlg0627/tlg023/tlg0627.tlg023.1st1K-grc1.xml",
        "doc_id": "0400BCEHippocrates.DeAffectionibus",
        "title": "De Affectionibus (Internal Diseases & Remedies)",
        "author": "Hippocratic Corpus",
        "date_ah": -400,
        "region": "Greece / Cos",
        "source_type": "first1kgreek",
    },
]

# General non-medical Greek prose works in First1KGreek for empirical Layer-0 Greek background vocabulary
CURATED_GREEK_BACKGROUND: list[dict[str, Any]] = [
    {"rel_path": "tlg0007/tlg146/tlg0007.tlg146.1st1K-grc1.xml", "doc_id": "BG_Plutarch_Proverbs"},
    {"rel_path": "tlg0086/tlg002/tlg0086.tlg002.1st1K-grc1.xml", "doc_id": "BG_Aristotle_DeAnima"},
    {"rel_path": "tlg0086/tlg001/tlg0086.tlg001.1st1K-grc1.xml", "doc_id": "BG_Aristotle_Analytica"},
    {"rel_path": "tlg0527/tlg001/tlg0527.tlg001.opp-grc2.xml", "doc_id": "BG_Septuagint_Genesis"},
    {"rel_path": "tlg0527/tlg002/tlg0527.tlg002.opp-grc2.xml", "doc_id": "BG_Septuagint_Exodus"},
    {"rel_path": "tlg0555/tlg001/tlg0555.tlg001.1st1K-grc1.xml", "doc_id": "BG_Clement_Protrepticus"},
    {"rel_path": "tlg0555/tlg002/tlg0555.tlg002.1st1K-grc1.xml", "doc_id": "BG_Clement_Paedagogus"},
    {"rel_path": "tlg0059/tlg037/tlg0059.tlg037.1st1K-grc1.xml", "doc_id": "BG_Plato_Definitiones"},
]


def fetch_first1k_greek_corpus(
    target_dir: Path,
    background_dir: Path,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Download curated First1KGreek medical/botanical/papyrus texts + general prose background."""
    target_dir.mkdir(parents=True, exist_ok=True)
    background_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Rediscover/0.1"}

    manifest: list[dict[str, Any]] = []
    downloaded_target: list[Path] = []
    downloaded_bg: list[Path] = []

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        for item in CURATED_GREEK_MEDICAL:
            fname = f"{item['doc_id']}.xml"
            dest = target_dir / fname
            if not dest.exists() or dest.stat().st_size < 500:
                url = f"{FIRST1K_RAW_BASE}/{item['rel_path']}"
                r = client.get(url)
                if r.status_code != 200 or "<TEI" not in r.text[:800]:
                    continue
                dest.write_bytes(r.content)
            downloaded_target.append(dest)
            manifest.append({**item, "filename": fname, "uri": f"first1kgreek:{item['rel_path']}"})

        for item in CURATED_GREEK_BACKGROUND:
            fname = f"{item['doc_id']}.xml"
            dest = background_dir / fname
            if not dest.exists() or dest.stat().st_size < 500:
                url = f"{FIRST1K_RAW_BASE}/{item['rel_path']}"
                r = client.get(url)
                if r.status_code != 200 or "<TEI" not in r.text[:800]:
                    continue
                dest.write_bytes(r.content)
            downloaded_bg.append(dest)

    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "target_downloaded": len(downloaded_target),
        "background_downloaded": len(downloaded_bg),
        "target_dir": str(target_dir),
        "background_dir": str(background_dir),
    }
