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

    # Preserve previously-added extension works (e.g. `rediscover expand greek-galen`)
    mf_path = target_dir / "manifest.json"
    if mf_path.exists():
        try:
            curated_files = {m["filename"] for m in manifest}
            for old in json.loads(mf_path.read_text(encoding="utf-8")):
                if old.get("extension") and old.get("filename") not in curated_files and (target_dir / old["filename"]).exists():
                    manifest.append(old)
        except (ValueError, KeyError):
            pass
    mf_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "target_downloaded": len(downloaded_target),
        "background_downloaded": len(downloaded_bg),
        "target_dir": str(target_dir),
        "background_dir": str(background_dir),
    }


GALEN_TLG = "tlg0057"


def fetch_galen_extended(target_dir: Path, max_works: int = 40, timeout: float = 60.0) -> dict[str, Any]:
    """Extend the Greek corpus with additional Galenic treatises from First1KGreek (97 available).

    New works are appended to manifest.json with `"extension": "galen"` so they survive
    re-runs of `rediscover fetch-greek`.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    mf_path = target_dir / "manifest.json"
    manifest: list[dict[str, Any]] = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else []
    have_paths = {m.get("rel_path") for m in manifest}
    headers = {"User-Agent": "Rediscover/0.1"}
    added: list[str] = []
    skipped = 0
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        r = client.get(f"https://api.github.com/repos/OpenGreekAndLatin/First1KGreek/contents/data/{GALEN_TLG}")
        r.raise_for_status()
        work_dirs = sorted(x["name"] for x in r.json() if x["type"] == "dir")
        for wd in work_dirs:
            if len(added) >= max_works:
                break
            rel = f"{GALEN_TLG}/{wd}/{GALEN_TLG}.{wd}.1st1K-grc1.xml"
            if rel in have_paths:
                continue
            fname = f"0200Galen.{wd}.xml"
            dest = target_dir / fname
            if not dest.exists() or dest.stat().st_size < 500:
                rr = client.get(f"{FIRST1K_RAW_BASE}/{rel}")
                if rr.status_code != 200 or "<TEI" not in rr.text[:1200]:
                    skipped += 1
                    continue
                dest.write_bytes(rr.content)
            title = wd
            try:
                head = dest.read_text(encoding="utf-8", errors="replace")[:6000]
                import re as _re

                m = _re.search(r"<title[^>]*>([^<]{3,160})</title>", head)
                if m:
                    title = " ".join(m.group(1).split())
            except OSError:
                pass
            manifest.append(
                {
                    "rel_path": rel,
                    "doc_id": f"0200Galen.{wd}",
                    "title": f"{title} (Galen)",
                    "author": "Galen",
                    "date_ah": 200,
                    "region": "Pergamon / Rome",
                    "source_type": "first1kgreek",
                    "filename": fname,
                    "uri": f"first1kgreek:{rel}",
                    "extension": "galen",
                }
            )
            added.append(fname)
    mf_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"added": len(added), "skipped": skipped, "manifest_works": len(manifest), "files": added}


# Verified Late Antique & Byzantine Greek medical, pharmacological, mineralogical,
# and natural-science works in OpenGreekAndLatin/First1KGreek (3rd-6th c. CE bridge!)
CURATED_GREEK_BYZANTINE: list[dict[str, Any]] = [
    {
        "rel_path": "tlg0733/tlg001/tlg0733.tlg001.1st1K-grc1.xml",
        "doc_id": "0350CassiusIatrosophista.QuaestionesMedicae",
        "title": "Quaestiones Medicae et Problemata Physica (Cassius Iatrosophista)",
        "author": "Cassius Iatrosophista",
        "date_ah": 350,
        "region": "Alexandria / Byzantium",
        "genre": "medicine",
        "source_type": "byzantine_greek",
    },
    {
        "rel_path": "tlg0732/tlg003/tlg0732.tlg003.1st1K-grc1.xml",
        "doc_id": "0450PsAlexanderAphrodisiensis.DeFebribus",
        "title": "De Febribus (Pseudo-Alexander of Aphrodisias / Late Antique Medicine)",
        "author": "Pseudo-Alexander of Aphrodisias",
        "date_ah": 450,
        "region": "Byzantium / Alexandria",
        "genre": "medicine",
        "source_type": "byzantine_greek",
    },
    {
        "rel_path": "tlg0751/tlg005/tlg0751.tlg005.1st1K-grc1.xml",
        "doc_id": "0500PsHippocrates.PeriEnergonLithon",
        "title": "Hermeneia Peri Energon Lithon (On Active / Medicinal Stones)",
        "author": "Pseudo-Hippocrates (Byzantine Lapidary)",
        "date_ah": 500,
        "region": "Byzantium / Eastern Mediterranean",
        "genre": "minerals_pharmacology",
        "source_type": "byzantine_greek",
    },
    {
        "rel_path": "tlg0751/tlg034/tlg0751.tlg034.1st1K-grc1.xml",
        "doc_id": "0400PsHippocrates.DeSeptimestriPartu",
        "title": "De Septimestri Partu (Pseudo-Hippocrates)",
        "author": "Pseudo-Hippocrates",
        "date_ah": 400,
        "region": "Byzantium / Alexandria",
        "genre": "medicine",
        "source_type": "byzantine_greek",
    },
    {
        "rel_path": "tlg0731/tlg001/tlg0731.tlg001.1st1K-grc1.xml",
        "doc_id": "0350AdamantiusJudaeus.Physiognomonica",
        "title": "Physiognomonica (Adamantius Judaeus of Alexandria)",
        "author": "Adamantius Judaeus",
        "date_ah": 350,
        "region": "Alexandria / Egypt",
        "genre": "medicine",
        "source_type": "byzantine_greek",
    },
    {
        "rel_path": "tlg4015/tlg005/tlg4015.tlg005.1st1K-grc1.xml",
        "doc_id": "0530JohnPhiloponus.InMeteorologicorum",
        "title": "In Aristotelis Meteorologicorum (John Philoponus — Minerals & Substances)",
        "author": "John Philoponus",
        "date_ah": 530,
        "region": "Alexandria / Egypt",
        "genre": "natural_philosophy_alchemy",
        "source_type": "byzantine_greek",
    },
    {
        "rel_path": "tlg4015/tlg006/tlg4015.tlg006.1st1K-grc1.xml",
        "doc_id": "0530JohnPhiloponus.DeGenerationeEtCorruptione",
        "title": "In De Generatione et Corruptione (John Philoponus — Elements & Mixtures)",
        "author": "John Philoponus",
        "date_ah": 530,
        "region": "Alexandria / Egypt",
        "genre": "natural_philosophy_alchemy",
        "source_type": "byzantine_greek",
    },
    {
        "rel_path": "tlg0732/tlg001/tlg0732.tlg001.1st1K-grc1.xml",
        "doc_id": "0200AlexanderAphrodisiensis.DeMixtione",
        "title": "De Mixtione (Alexander of Aphrodisias — Chemical Mixture Theory)",
        "author": "Alexander of Aphrodisias",
        "date_ah": 200,
        "region": "Aphrodisias / Athens",
        "genre": "natural_philosophy_alchemy",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0643/tlg002/tlg0643.tlg002.1st1K-grc1.xml",
        "doc_id": "0100AnonLondinensis.Fragmenta",
        "title": "Anonymus Londinensis Fragmenta (Greco-Egyptian Medical Papyrus)",
        "author": "Anonymous (Egypt)",
        "date_ah": 100,
        "region": "Egypt",
        "genre": "medicine",
        "source_type": "greek_papyrus",
    },
    {
        "rel_path": "tlg0643/opp003/tlg0643.opp003.1st1K-grc1.xml",
        "doc_id": "0100AnonLondinensis.IatricaReliqua",
        "title": "Anonymus Londinensis Iatrica Fragmenta Reliqua (Medical Papyrus)",
        "author": "Anonymous (Egypt)",
        "date_ah": 100,
        "region": "Egypt",
        "genre": "medicine",
        "source_type": "greek_papyrus",
    },
    {
        "rel_path": "tlg0565/tlg003/tlg0565.tlg003.1st1K-grc1.xml",
        "doc_id": "0110Soranus.DeFasciis",
        "title": "De Fasciis (Soranus of Ephesus — Bandages & Surgical Dressings)",
        "author": "Soranus of Ephesus",
        "date_ah": 110,
        "region": "Ephesus / Rome",
        "genre": "medicine",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0627/tlg001/tlg0627.tlg001.1st1K-grc1.xml",
        "doc_id": "0400BCEHippocrates.DePriscaMedicina",
        "title": "De Prisca Medicina (On Ancient Medicine)",
        "author": "Hippocratic Corpus",
        "date_ah": -400,
        "region": "Greece / Cos",
        "genre": "medicine",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0627/tlg002/tlg0627.tlg002.1st1K-grc1.xml",
        "doc_id": "0400BCEHippocrates.DeAereAquisLocis",
        "title": "De Aere, Aquis, Locis (Airs, Waters, Places)",
        "author": "Hippocratic Corpus",
        "date_ah": -400,
        "region": "Greece / Cos",
        "genre": "medicine",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0627/tlg004/tlg0627.tlg004.1st1K-grc1.xml",
        "doc_id": "0400BCEHippocrates.DeDiaetaInMorbisAcutis",
        "title": "De Diaeta in Morbis Acutis (Regimen in Acute Diseases)",
        "author": "Hippocratic Corpus",
        "date_ah": -400,
        "region": "Greece / Cos",
        "genre": "cookbook_dietetics",
        "source_type": "cookbook_dietetics",
    },
    {
        "rel_path": "tlg0627/tlg006/tlg0627.tlg006.1st1K-grc1.xml",
        "doc_id": "0400BCEHippocrates.Epidemiarum",
        "title": "Epidemiarum (Clinical Casebooks & Remedies)",
        "author": "Hippocratic Corpus",
        "date_ah": -400,
        "region": "Greece / Cos",
        "genre": "medicine",
        "source_type": "first1kgreek",
    },
]


def fetch_byzantine_greek_corpus(target_dir: Path, timeout: float = 45.0) -> dict[str, Any]:
    """Download verified Late Antique & Byzantine Greek medical/scientific TEI-XML works.

    Appends to `target_dir/manifest.json` with `"extension": "byzantine"` so works
    survive `rediscover fetch-greek` and `rediscover rebuild-all`.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    mf_path = target_dir / "manifest.json"
    manifest: list[dict[str, Any]] = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else []
    have_ids = {m.get("doc_id") for m in manifest}
    headers = {"User-Agent": "Rediscover/0.2"}
    added: list[str] = []
    skipped = 0

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        for item in CURATED_GREEK_BYZANTINE:
            fname = f"{item['doc_id']}.xml"
            dest = target_dir / fname
            if not dest.exists() or dest.stat().st_size < 500:
                url = f"{FIRST1K_RAW_BASE}/{item['rel_path']}"
                r = client.get(url)
                if r.status_code != 200 or "<TEI" not in r.text[:1200]:
                    skipped += 1
                    continue
                dest.write_bytes(r.content)
            if item["doc_id"] not in have_ids:
                manifest.append(
                    {
                        **item,
                        "filename": fname,
                        "uri": f"first1kgreek:{item['rel_path']}",
                        "extension": "byzantine",
                    }
                )
                have_ids.add(item["doc_id"])
                added.append(fname)

    mf_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "added": len(added),
        "skipped": skipped,
        "manifest_works": len(manifest),
        "files": added,
    }


# Verified Hippocratic pharmacological/gynecological/surgical/dietetic treatises &
# Alexander of Aphrodisias mineralogical/sensory commentaries in First1KGreek
CURATED_GREEK_HIPPOCRATIC_PHARMA: list[dict[str, Any]] = [
    {"rel_path": "tlg0627/tlg036/tlg0627.tlg036.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeMuliebribus", "title": "De Muliebribus (Gynecological Remedies & Pessaries)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg032/tlg0627.tlg032.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeAffectionibusInterioribus", "title": "De Affectionibus Interioribus (Internal Affections & Remedies)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg033/tlg0627.tlg033.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeNaturaMuliebri", "title": "De Natura Muliebri (Gynecological Materia Medica)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg031/tlg0627.tlg031.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeDiaeta", "title": "De Diaeta (Regimen & Dietetic Materia Medica)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "cookbook_dietetics", "source_type": "cookbook_dietetics"},
    {"rel_path": "tlg0627/tlg012/tlg0627.tlg012.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.Aphorismi", "title": "Aphorismi (Clinical Prognosis & Therapeutics)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg017/tlg0627.tlg017.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.CoaPraesagia", "title": "Coa Praesagia (Coan Prognoses)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg016/tlg0627.tlg016.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.ProrrheticonI", "title": "Prorrheticon I (Clinical Prognostics)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg025/tlg0627.tlg025.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeAffectionibusLit", "title": "De Affectionibus (Acute & Chronic Remedies)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg026/tlg0627.tlg026.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeLocisInHomine", "title": "De Locis in Homine (Places in Man & Pharmacology)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg019/tlg0627.tlg019.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeNaturaHominis", "title": "De Natura Hominis (Four Humors & Constitution)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg028/tlg0627.tlg028.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeUlceribus", "title": "De Ulceribus (Wound Salves, Mineral Plasters & Poultices)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg038/tlg0627.tlg038.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeSuperfoetatione", "title": "De Superfoetatione (Obstetric & Uterine Remedies)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg043/tlg0627.tlg043.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeCarnibus", "title": "De Carnibus (Anatomy & Substances)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg021/tlg0627.tlg021.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeFlatibus", "title": "De Flatibus (Breaths & Vapors)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg015/tlg0627.tlg015.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeHumoribus", "title": "De Humoribus (Humoral Diagnostics)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg022/tlg0627.tlg022.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeLiquidorumUsu", "title": "De Liquidorum Usu (Therapeutic Use of Liquids)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg030/tlg0627.tlg030.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeFistulis", "title": "De Fistulis (Surgical & Topical Remedies)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg029/tlg0627.tlg029.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeHaemorrhoidibus", "title": "De Haemorrhoidibus (Mineral Caustics & Topical Drugs)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg047/tlg0627.tlg047.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeVisu", "title": "De Visu (Ophthalmology & Collyria)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "medicine", "source_type": "first1kgreek"},
    {"rel_path": "tlg0627/tlg046/tlg0627.tlg046.1st1K-grc1.xml", "doc_id": "0400BCEHippocrates.DeAlimento", "title": "De Alimento (Nutriment & Dietetics)", "author": "Hippocratic Corpus", "date_ah": -400, "region": "Greece / Cos", "genre": "cookbook_dietetics", "source_type": "cookbook_dietetics"},
    {"rel_path": "tlg0732/tlg008/tlg0732.tlg008.1st1K-grc1.xml", "doc_id": "0200AlexanderAphrodisiensis.InMeteorologicorum", "title": "In Aristotelis Meteorologicorum (Minerals, Metals & Alchemy)", "author": "Alexander of Aphrodisias", "date_ah": 200, "region": "Aphrodisias / Athens", "genre": "natural_philosophy_alchemy", "source_type": "first1kgreek"},
    {"rel_path": "tlg0732/tlg007/tlg0732.tlg007.1st1K-grc1.xml", "doc_id": "0200AlexanderAphrodisiensis.InDeSensu", "title": "In Librum De Sensu (Aromatics, Flavors & Pigments)", "author": "Alexander of Aphrodisias", "date_ah": 200, "region": "Aphrodisias / Athens", "genre": "natural_philosophy_alchemy", "source_type": "first1kgreek"},
]


def fetch_hippocratic_pharma_corpus(target_dir: Path, timeout: float = 45.0) -> dict[str, Any]:
    """Download verified Hippocratic therapeutic treatises & Alexander of Aphrodisias natural-science works."""
    target_dir.mkdir(parents=True, exist_ok=True)
    mf_path = target_dir / "manifest.json"
    manifest: list[dict[str, Any]] = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else []
    have_ids = {m.get("doc_id") for m in manifest}
    have_paths = {m.get("rel_path") for m in manifest}
    headers = {"User-Agent": "Rediscover/0.3"}
    added: list[str] = []
    skipped = 0

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        for item in CURATED_GREEK_HIPPOCRATIC_PHARMA:
            fname = f"{item['doc_id']}.xml"
            dest = target_dir / fname
            if not dest.exists() or dest.stat().st_size < 500:
                url = f"{FIRST1K_RAW_BASE}/{item['rel_path']}"
                r = client.get(url)
                if r.status_code != 200 or "<TEI" not in r.text[:1200]:
                    skipped += 1
                    continue
                dest.write_bytes(r.content)
            if item["doc_id"] not in have_ids and item["rel_path"] not in have_paths:
                manifest.append(
                    {
                        **item,
                        "filename": fname,
                        "uri": f"first1kgreek:{item['rel_path']}",
                        "extension": "hippocratic_pharma",
                    }
                )
                have_ids.add(item["doc_id"])
                have_paths.add(item["rel_path"])
                added.append(fname)

    mf_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "added": len(added),
        "skipped": skipped,
        "manifest_works": len(manifest),
        "files": added,
    }


DCLP_REPO_URL = "https://github.com/papyri/idp.data.git"

# Strict metadata keywords identifying genuine medical / pharmacological / botanical / alchemical
# papyri in the Digital Corpus of Literary Papyri (DCLP) EpiDoc <teiHeader>
_DCLP_MEDICAL_TERMS = (
    "medicine",
    "medical",
    "pharmacology",
    "pharmacological",
    "prescription",
    "prescriptions",
    "recipe",
    "recipes",
    "botany",
    "botanical",
    "alchemy",
    "alchemical",
    "chemistry",
    "veterinary",
    "hippiatrica",
    "dietetics",
    "gynecology",
    "gynaecology",
    "ophthalmology",
    "surgery",
    "anatomy",
    "pathology",
    "therapeutics",
    "materia medica",
    "antidote",
    "collyrium",
    "marganne",
    "andorlini",
    "gmp ",
    "greek medical papyri",
)

_DCLP_PREFILTER_BYTES = tuple(
    k.encode("utf-8")
    for k in (
        "medicine",
        "medical",
        "pharmac",
        "prescription",
        "recipe",
        "marganne",
        "andorlini",
        "botan",
        "alchem",
        "veterinar",
        "hippiatr",
        "collyri",
        "dioscor",
        "dioscur",
        "galen",
        "hippocrat",
        "oribas",
    )
)


def _parse_dclp_year(orig_date_el: Any) -> int | None:
    """Parse EpiDoc <origDate notBefore='...' notAfter='...' when='...'> into midpoint CE/BCE int."""
    if orig_date_el is None:
        return None

    def _to_year(val: str | None) -> int | None:
        if not val:
            return None
        s = val.strip()
        neg = s.startswith("-")
        digits = s.lstrip("+-").split("-")[0]
        if not digits.isdigit():
            return None
        yr = int(digits)
        return -yr if neg else yr

    when = _to_year(orig_date_el.attrib.get("when"))
    if when is not None:
        return when
    nb = _to_year(orig_date_el.attrib.get("notBefore"))
    na = _to_year(orig_date_el.attrib.get("notAfter"))
    if nb is not None and na is not None:
        return (nb + na) // 2
    return nb if nb is not None else na


def _inspect_dclp_medical_xml(path: Path, min_greek_words: int = 15) -> dict[str, Any] | None:
    """Validate and extract metadata from a single DCLP EpiDoc TEI-XML file if it is medical."""
    import xml.etree.ElementTree as ET

    from rediscover.domains.greek_ancient.normalizer import GREEK_WORD_RE, parse_greek_tei_file

    try:
        raw_bytes = path.read_bytes()
    except OSError:
        return None

    low_bytes = raw_bytes.lower()
    if b'type="edition"' not in low_bytes:
        return None
    if not any(tok in low_bytes for tok in _DCLP_PREFILTER_BYTES):
        return None

    try:
        root = ET.fromstring(raw_bytes)
    except ET.ParseError:
        return None

    ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""

    def _text(el: ET.Element | None) -> str:
        return " ".join("".join(el.itertext()).split()).strip() if el is not None else ""

    terms = [_text(el).lower() for el in root.findall(f".//{ns}textClass//{ns}term")]
    bibls = [_text(el).lower() for el in root.findall(f".//{ns}sourceDesc//{ns}bibl")]
    titles = [_text(el) for el in root.findall(f".//{ns}titleStmt/{ns}title") if _text(el)]
    work_titles = [_text(el) for el in root.findall(f".//{ns}msItem//{ns}title") if _text(el)]

    subject_blob = " | ".join(terms + bibls[:6] + [t.lower() for t in work_titles[:4]])
    matched_kw = next((kw for kw in _DCLP_MEDICAL_TERMS if kw in subject_blob), None)
    if not matched_kw:
        return None

    # Exclude pure Christian/Biblical/Homeric magical amulets unless explicitly medical/prescription
    if ("magic" in terms or "religion" in terms) and not any(
        k in subject_blob for k in ("medicine", "medical", "prescription", "recipe", "pharmac", "marganne")
    ):
        return None

    # Verify actual Greek edition content using our upgraded EpiDoc parser
    _, passages = parse_greek_tei_file(path, metadata={"doc_id": path.stem})
    greek_words = sum(len(GREEK_WORD_RE.findall(p.raw_text)) for p in passages)
    if greek_words < min_greek_words:
        return None

    dclp_id = ""
    tm_id = ""
    for idno in root.findall(f".//{ns}publicationStmt/{ns}idno"):
        itype = (idno.attrib.get("type") or "").lower()
        val = _text(idno)
        if itype == "dclp" and val:
            dclp_id = val
        elif itype == "tm" and val:
            tm_id = val
    ident = dclp_id or tm_id or path.stem

    orig_date = _parse_dclp_year(root.find(f".//{ns}origin/{ns}origDate"))
    orig_place_raw = _text(root.find(f".//{ns}origin/{ns}origPlace"))
    region = "Egypt"
    if orig_place_raw:
        # Clean "Found: Oxyrhynchos (Oxyrhynchites, Egypt); written: Egypt" -> "Oxyrhynchos, Egypt"
        place_clean = orig_place_raw.replace("Found:", "").split(";")[0].strip()
        if place_clean:
            region = place_clean[:64]

    overview = next(
        (_text(el) for el in root.findall(f".//{ns}textClass//{ns}term") if el.attrib.get("type") == "overview"),
        "",
    )
    base_title = titles[0] if titles else f"DCLP {ident}"
    full_title = f"{base_title} — {overview[:95]}" if overview else f"{base_title} (Medical Papyrus)"
    if len(full_title) > 155:
        full_title = full_title[:152] + "..."

    author = "Anonymous (Greco-Egyptian Papyrus)"
    for au in root.findall(f".//{ns}msItem//{ns}author"):
        atxt = _text(au)
        if atxt:
            author = atxt[:90]
            break

    return {
        "src_path": path,
        "dclp_id": ident,
        "doc_id": f"DCLP_{ident}",
        "title": full_title,
        "author": author,
        "date_ah": orig_date,
        "region": region,
        "genre": "medical_papyrus",
        "source_type": "greek_papyrus",
        "greek_words": greek_words,
        "matched_keyword": matched_kw,
        "uri": f"https://papyri.info/dclp/{ident}",
    }


def fetch_dclp_medical_papyri(
    cache_dir: Path,
    target_dir: Path,
    max_docs: int = 250,
    min_greek_words: int = 15,
    min_free_gb: float = 15.0,
    on_progress: Any = None,
) -> dict[str, Any]:
    """Sparse-checkout official Papyri.info DCLP EpiDoc XML from GitHub and ingest medical papyri.

    Uses `git clone --depth 1 --filter=blob:none --sparse` for ONLY `DCLP/` (~70 MB instead of 3 GB),
    checks free disk space before cloning, filters strictly for medical/pharmacological/botanical
    papyri with real Greek edition text, and appends them to `target_dir/manifest.json` with
    `"extension": "dclp_papyri"` so they survive `rediscover fetch-greek` and `rediscover rebuild-all`.
    """
    import shutil
    import subprocess

    def _log(msg: str) -> None:
        if callable(on_progress):
            on_progress(msg)

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Disk space guard
    usage = shutil.disk_usage(cache_dir.parent)
    free_gb = usage.free / 1e9
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Refusing DCLP sparse checkout: only {free_gb:.1f} GB free (disk floor: {min_free_gb:.1f} GB)."
        )

    dclp_root = cache_dir / "DCLP"
    if not (cache_dir / ".git").exists():
        _log("Cloning Papyri.info DCLP EpiDoc XML (sparse shallow checkout of DCLP/ only)...")
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                DCLP_REPO_URL,
                str(cache_dir),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
        subprocess.run(
            ["git", "-C", str(cache_dir), "sparse-checkout", "set", "DCLP"],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
    elif not dclp_root.exists():
        _log("Completing DCLP sparse-checkout...")
        subprocess.run(
            ["git", "-C", str(cache_dir), "sparse-checkout", "set", "DCLP"],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
    else:
        _log(f"Using cached DCLP EpiDoc repository at {dclp_root}")

    xml_files = sorted(dclp_root.rglob("*.xml"))
    _log(f"Scanning {len(xml_files):,} DCLP EpiDoc XML files for medical & pharmacological papyri...")

    matches: list[dict[str, Any]] = []
    for xf in xml_files:
        rec = _inspect_dclp_medical_xml(xf, min_greek_words=min_greek_words)
        if rec is not None:
            matches.append(rec)

    # Prioritize Late Antique 3rd-8th c. CE bridge papyri + richest Greek text!
    def _rank_key(rec: dict[str, Any]) -> tuple[int, int]:
        yr = rec.get("date_ah")
        in_bridge = 1 if (yr is not None and 250 <= yr <= 800) else 0
        return (in_bridge, int(rec.get("greek_words", 0)))

    matches.sort(key=_rank_key, reverse=True)
    selected = matches[:max_docs]

    mf_path = target_dir / "manifest.json"
    manifest: list[dict[str, Any]] = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else []
    manifest_by_id = {m.get("doc_id"): idx for idx, m in enumerate(manifest)}

    exported = 0
    bridge_count = 0
    for rec in selected:
        src_path: Path = rec["src_path"]
        fname = f"{rec['doc_id']}.xml"
        dest = target_dir / fname
        shutil.copy2(src_path, dest)
        entry = {
            "rel_path": f"DCLP/{src_path.parent.name}/{src_path.name}",
            "doc_id": rec["doc_id"],
            "title": rec["title"],
            "author": rec["author"],
            "date_ah": rec["date_ah"],
            "region": rec["region"],
            "genre": rec["genre"],
            "source_type": "greek_papyrus",
            "filename": fname,
            "uri": rec["uri"],
            "extension": "dclp_papyri",
            "greek_words": rec["greek_words"],
            "matched_keyword": rec["matched_keyword"],
        }
        if rec["doc_id"] in manifest_by_id:
            manifest[manifest_by_id[rec["doc_id"]]] = entry
        else:
            manifest_by_id[rec["doc_id"]] = len(manifest)
            manifest.append(entry)
        exported += 1
        yr = rec.get("date_ah")
        if yr is not None and 250 <= yr <= 800:
            bridge_count += 1

    mf_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    _log(
        f"Exported {exported} DCLP medical papyri ({bridge_count} in 3rd-8th c. CE bridge) "
        f"out of {len(matches)} medical matches -> {target_dir}"
    )
    return {
        "scanned_xml": len(xml_files),
        "medical_matches": len(matches),
        "exported_docs": exported,
        "bridge_3rd_8th_c_docs": bridge_count,
        "manifest_works": len(manifest),
        "cache_dir": str(cache_dir),
        "target_dir": str(target_dir),
    }


DDBDP_RAW_BASE = "https://raw.githubusercontent.com/papyri/idp.data/master/DDbDP"
HGV_XML_URL = "https://raw.githubusercontent.com/papyri/idp.data/master/HGV_metadata/XML_dump/HGV.xml"

# High-precision HGV subject filter for genuine Greco-Egyptian documentary prescriptions,
# druggist/spice inventories, forensic physician wound reports, and materia medica accounts.
_HGV_PHARMA_STRONG_RE = None


def _get_hgv_pharma_regex():
    global _HGV_PHARMA_STRONG_RE
    if _HGV_PHARMA_STRONG_RE is None:
        import re

        _HGV_PHARMA_STRONG_RE = re.compile(
            r"(Rezept|Arznei|Heilmittel|Medizin|medizinisch|Salbe|Augensalbe|Droge|Drogenhändler|"
            r"Salbenhändler|Gewürz|Gewürzhändler|Kräuter|Apotheke|Heilkunde|Aderlass|Pflaster|"
            r"Pfeffer|Myrrhe|Weihrauch|Wunde|Krankheit|Tierarzt|Augen|prescription|recipe|pharmac|"
            r"ointment|salve|collyrium|druggist|spice|myrrh|incense|medical|medicine)",
            re.I,
        )
    return _HGV_PHARMA_STRONG_RE


def fetch_ddbdp_medical_papyri(
    hgv_xml_path: Path,
    target_dir: Path,
    max_docs: int = 200,
    min_greek_words: int = 15,
    timeout: float = 25.0,
) -> dict[str, Any]:
    """Fetch genuine Greco-Egyptian documentary medical/druggist/spice papyri from GitHub `papyri/idp.data/DDbDP`.

    Uses the official HGV metadata index (`HGV.xml`) to locate documentary prescriptions,
    druggist inventories, spice-merchant orders, and forensic physician reports by Trismegistos ID,
    fetches ONLY those EpiDoc XML files directly from GitHub (`DDbDP/{tm//1000}/{tm}.xml`),
    validates >= `min_greek_words` real Greek tokens via `parse_greek_tei_file`, deduplicates
    against existing DCLP papyri, and registers them in `manifest.json` with `"extension": "ddbdp_papyri"`.
    """
    import re
    import xml.etree.ElementTree as ET

    from rediscover.domains.greek_ancient.normalizer import GREEK_WORD_RE, parse_greek_tei_file

    target_dir.mkdir(parents=True, exist_ok=True)
    hgv_xml_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Rediscover/0.3"}

    if not hgv_xml_path.exists() or hgv_xml_path.stat().st_size < 1_000_000:
        with httpx.Client(timeout=90.0, follow_redirects=True, headers=headers) as dl_client:
            r = dl_client.get(HGV_XML_URL)
            r.raise_for_status()
            hgv_xml_path.write_bytes(r.content)

    ns = "{http://www.filemaker.com/fmpxmlresult}"
    pharma_re = _get_hgv_pharma_regex()
    arzt_re = re.compile(r"\b(Arzt|Ärzte|physician|doctor)\b", re.I)
    arzt_ctx_re = re.compile(r"(Gutachten|Bericht|Wunde|Verletzung|Untersuchung|Brief|Honorar|Arznei|Krank|Heil)", re.I)

    fields: list[str] = []
    candidates: dict[int, dict[str, Any]] = {}
    for _, elem in ET.iterparse(str(hgv_xml_path), events=("end",)):
        if elem.tag == f"{ns}FIELD":
            fields.append(elem.attrib.get("NAME", ""))
        elif elem.tag == f"{ns}ROW":
            cols = ["".join(c.itertext()).strip() for c in elem.findall(f"{ns}COL")]
            rec = dict(zip(fields, cols))
            inhalt = rec.get("Inhalt", "") or rec.get("InhaltUnicode", "")
            orig_title = rec.get("Originaltitel", "") or rec.get("OriginaltitelUnicode", "")
            subj = f"{inhalt} | {orig_title}".strip(" |")
            m = pharma_re.search(subj)
            if not m and arzt_re.search(subj) and arzt_ctx_re.search(subj):
                m = arzt_re.search(subj)
            if m:
                tm_raw = re.sub(r"\D", "", rec.get("TM_Nr.", ""))
                if tm_raw:
                    tm_id = int(tm_raw)
                    if tm_id not in candidates:
                        yr_raw = (rec.get("J", "") or "").replace(" ", "")
                        yr: int | None = None
                        if re.fullmatch(r"-?\d{1,4}", yr_raw):
                            yr = int(yr_raw)
                        candidates[tm_id] = {
                            "tm_id": tm_id,
                            "pub": rec.get("PublikationL", "") or f"TM {tm_id}",
                            "region": (rec.get("Ort", "") or "Egypt")[:64],
                            "date_ah": yr,
                            "summary": inhalt[:120],
                            "matched_keyword": m.group(0),
                        }
            elem.clear()

    mf_path = target_dir / "manifest.json"
    manifest: list[dict[str, Any]] = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else []
    have_ids = {m.get("doc_id") for m in manifest}
    # Also avoid duplicating TM numbers already imported from DCLP
    dclp_tms = {
        m.get("doc_id", "").replace("DCLP_", "")
        for m in manifest
        if str(m.get("doc_id", "")).startswith("DCLP_")
    }

    added: list[str] = []
    skipped_short = 0
    skipped_404 = 0
    bridge_count = 0

    # Prioritize Late Antique 3rd-8th c. CE bridge papyri first
    ordered = sorted(
        candidates.values(),
        key=lambda c: (1 if (c["date_ah"] is not None and 250 <= c["date_ah"] <= 800) else 0, c["tm_id"]),
        reverse=True,
    )

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        for cand in ordered:
            if len(added) >= max_docs:
                break
            tm_id = cand["tm_id"]
            if str(tm_id) in dclp_tms:
                continue
            doc_id = f"DDbDP_{tm_id}"
            fname = f"{doc_id}.xml"
            dest = target_dir / fname
            rel_path = f"DDbDP/{tm_id // 1000}/{tm_id}.xml"
            if not dest.exists() or dest.stat().st_size < 300:
                r = client.get(f"{DDBDP_RAW_BASE}/{tm_id // 1000}/{tm_id}.xml")
                if r.status_code != 200 or "<TEI" not in r.text[:800]:
                    skipped_404 += 1
                    continue
                dest.write_bytes(r.content)

            # Verify substantive Greek edition content (skip Latin-only / fragmentary stubs)
            try:
                _, passages = parse_greek_tei_file(dest, metadata={"doc_id": doc_id})
                greek_words = sum(len(GREEK_WORD_RE.findall(p.raw_text)) for p in passages)
            except Exception:
                greek_words = 0
            if greek_words < min_greek_words:
                dest.unlink(missing_ok=True)
                skipped_short += 1
                continue

            title = f"{cand['pub']} — {cand['summary']}" if cand["summary"] else f"{cand['pub']} (Documentary Papyrus)"
            if len(title) > 155:
                title = title[:152] + "..."
            entry = {
                "rel_path": rel_path,
                "doc_id": doc_id,
                "title": title,
                "author": "Documentary Papyrus (Greco-Egyptian DDbDP)",
                "date_ah": cand["date_ah"],
                "region": cand["region"],
                "genre": "documentary_medical_papyrus",
                "source_type": "greek_papyrus_ddbdp",
                "filename": fname,
                "uri": f"https://www.trismegistos.org/text/{tm_id}",
                "extension": "ddbdp_papyri",
                "greek_words": greek_words,
                "matched_keyword": cand["matched_keyword"],
            }
            if doc_id not in have_ids:
                manifest.append(entry)
                have_ids.add(doc_id)
            added.append(fname)
            yr = cand["date_ah"]
            if yr is not None and 250 <= yr <= 800:
                bridge_count += 1

    mf_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "hgv_candidates": len(candidates),
        "exported_docs": len(added),
        "bridge_3rd_8th_c_docs": bridge_count,
        "skipped_short": skipped_short,
        "skipped_404": skipped_404,
        "manifest_works": len(manifest),
    }
