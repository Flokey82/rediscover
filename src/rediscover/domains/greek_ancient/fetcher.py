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
