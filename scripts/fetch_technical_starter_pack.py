"""Fetch and ingest the curated Technical Starter Pack across Alchemy/Chemistry, Crafts/Metals/Inks,
Trade/Guilds (Hisba), Agronomy/Botany, and Engineering for Arabic, Latin, and Greek!

Safe & rebuild-proof: always uses Layer-0 reference vocabs and calls store.restore_curation()
after rebuilding so all Curation Vault dossiers, notes, translations, flags & classifications stay intact.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import httpx

from rediscover.core.network import build_networks
from rediscover.core.pipeline import load_reference_vocab, run_pipeline
from rediscover.core.store import RediscoverStore
from rediscover.domains.arabic_premodern.dictionaries import OfficialDictionaryIndex
from rediscover.domains.arabic_premodern.fetcher import _row_text_url, extract_region
from rediscover.domains.classical_dictionaries import ClassicalDictionaryIndex
from rediscover.domains.registry import get_domain_pack

DATA_ROOT = Path("data")
DB_PATH = DATA_ROOT / "rediscover.db"

ARABIC_TECH_URIS: tuple[str, ...] = (
    "0440AbuRayhanBiruni.Jamahir",                # Metallurgy, crucible steel, gems, glass
    "0454IbnBadisSanhaji.CumdatKuttab",           # Ink-making, gold leaf, paper, dyes, bookbinding
    "0749IbnAkfaniSinjari.NukhabDhakhair",        # Gemology & minerals
    "0727ShamsDinDimashqi.NukhbatDahr",           # Mines, metals, stones, regional crafts
    "0200YahyaIbnBitriq.SirrAsrar",               # Secretum Secretorum (alchemy, stones, dietetics)
    "0682ZakariyaQazwini.CajaibMakhluqat",        # Minerals, alchemy, plants & natural science
    "0949MuhammadIbnYusufHarawi.BahrJawahir",     # Technical lexicon of alchemy, minerals & materia medica
    "0590IbnNasrJalalDinShayzari.NihayatRutba",   # 40 craft guilds & market adulteration tests
    "0626IbnBassamMuhtasib.NihayatRutba",         # 114 medieval Egyptian craft guilds & workshops
    "0729IbnUkhuwwa.MacalimQurba",                # 70 chapters on artisans, foods, dyers, smiths
    "0370CaribQurtubi.TartibAnwa",                # Calendar of Cordoba (agronomy, silk, sugar, saffron)
)

LATIN_TECH_ITEMS: list[dict[str, Any]] = [
    {
        "url": "https://www.thelatinlibrary.com/vitruvius/vitruvius2.html",
        "filename": "0025BCEVitruvius.DeArchitectura2_Materials.html",
        "doc_id": "0025BCEVitruvius.DeArchitectura2_Materials",
        "title": "De Architectura Book II (Vitruvius — Concrete, Lime, Bricks & Timber)",
        "author": "Vitruvius",
        "date_ah": -25,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "url": "https://www.thelatinlibrary.com/vitruvius/vitruvius8.html",
        "filename": "0025BCEVitruvius.DeArchitectura8_Hydraulics.html",
        "doc_id": "0025BCEVitruvius.DeArchitectura8_Hydraulics",
        "title": "De Architectura Book VIII (Vitruvius — Hydraulics, Aqueducts & Mineral Waters)",
        "author": "Vitruvius",
        "date_ah": -25,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "url": "https://www.thelatinlibrary.com/vitruvius/vitruvius10.html",
        "filename": "0025BCEVitruvius.DeArchitectura10_Machines.html",
        "doc_id": "0025BCEVitruvius.DeArchitectura10_Machines",
        "title": "De Architectura Book X (Vitruvius — Cranes, Waterwheels, Gears & Pumps)",
        "author": "Vitruvius",
        "date_ah": -25,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "url": "https://www.thelatinlibrary.com/isidore/19.shtml",
        "filename": "0625Isidore.Etymologiae19_CraftsTextiles.shtml",
        "doc_id": "0625Isidore.Etymologiae19_CraftsTextiles",
        "title": "Etymologiae Book XIX: Ships, Buildings, Textiles, Dyes & Tools (Isidore)",
        "author": "Isidore of Seville",
        "date_ah": 625,
        "region": "Hispania / Seville",
        "source_type": "medieval_latin",
    },
    {
        "url": "https://www.thelatinlibrary.com/varro.rr1.html",
        "filename": "0037BCEVarro.DeReRustica1.html",
        "doc_id": "0037BCEVarro.DeReRustica1",
        "title": "De Re Rustica Book I (Varro — Roman Agronomy, Oil & Wine)",
        "author": "Varro",
        "date_ah": -37,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
]

GREEK_TECH_ITEMS: list[dict[str, Any]] = [
    {
        "rel_path": "tlg0559/tlg001/tlg0559.tlg001.1st1K-grc1.xml",
        "doc_id": "0060HeroAlexandrinus.Pneumatica",
        "title": "Pneumatica (Hero of Alexandria — Siphons, Steam & Mechanical Devices)",
        "author": "Hero of Alexandria",
        "date_ah": 60,
        "region": "Egypt / Alexandria",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0559/tlg002/tlg0559.tlg002.1st1K-grc1.xml",
        "doc_id": "0060HeroAlexandrinus.Automata",
        "title": "Automata (Hero of Alexandria — Mechanical Theater & Gears)",
        "author": "Hero of Alexandria",
        "date_ah": 60,
        "region": "Egypt / Alexandria",
        "source_type": "first1kgreek",
    },
]


def fetch_arabic_pack(client: httpx.Client) -> list[str]:
    meta_path = DATA_ROOT / "corpora" / "openiti" / "OpenITI_metadata_light.csv"
    target_dir = DATA_ROOT / "corpora" / "openiti" / "target"
    manifest_path = target_dir / "manifest.json"
    manifest: list[dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    by_fname = {m.get("filename"): m for m in manifest if m.get("filename")}
    wanted = set(ARABIC_TECH_URIS)
    found_rows: dict[str, dict[str, str]] = {}

    txt = meta_path.read_text(encoding="utf-8", errors="replace")
    delim = "\t" if "\t" in txt.splitlines()[0] else ","
    for r in csv.DictReader(txt.splitlines(), delimiter=delim):
        if (r.get("status") or "").lower() != "pri":
            continue
        bk = (r.get("book") or "").strip()
        if bk in wanted and bk not in found_rows:
            found_rows[bk] = r

    added: list[str] = []
    for bk in ARABIC_TECH_URIS:
        row = found_rows.get(bk)
        if not row:
            print(f"[Arabic] Missing in metadata: {bk}")
            continue
        url = _row_text_url(row)
        if not url:
            continue
        vuri = (row.get("version_uri") or bk).strip()
        safe_v = re.sub(r"[^A-Za-z0-9_.-]+", "_", vuri)
        fname = f"{bk}__{safe_v}.mARkdown"
        dest = target_dir / fname
        if not dest.exists() or dest.stat().st_size < 500:
            r = client.get(url)
            if r.status_code != 200 or len(r.text) < 500:
                print(f"[Arabic] Download failed ({r.status_code}): {bk}")
                continue
            dest.write_text(r.text, encoding="utf-8")
            print(f"[Arabic] Downloaded {bk} ({dest.stat().st_size // 1024} KB)")
        else:
            print(f"[Arabic] Already exists: {bk}")
        tags = (row.get("tags") or "").strip()
        date_s = (row.get("date") or "").strip()
        by_fname[fname] = {
            "filename": fname,
            "doc_id": bk,
            "uri": vuri,
            "book_uri": bk,
            "title": (row.get("title_ar") or row.get("title_lat") or bk).strip(),
            "title_lat": (row.get("title_lat") or "").strip(),
            "author": (row.get("author_ar") or row.get("author_lat") or "").strip(),
            "date_ah": int(date_s) if date_s.isdigit() else None,
            "genre": tags,
            "region": extract_region(tags),
            "source_type": "openiti",
        }
        added.append(bk)

    manifest_path.write_text(json.dumps(list(by_fname.values()), ensure_ascii=False, indent=2), encoding="utf-8")
    return added


def fetch_latin_pack(client: httpx.Client) -> list[str]:
    target_dir = DATA_ROOT / "corpora" / "latin_medieval" / "target"
    manifest_path = target_dir / "manifest.json"
    manifest: list[dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    by_fname = {m.get("filename"): m for m in manifest if m.get("filename")}
    added: list[str] = []
    for item in LATIN_TECH_ITEMS:
        fname = item["filename"]
        dest = target_dir / fname
        if not dest.exists() or dest.stat().st_size < 500:
            r = client.get(item["url"])
            if r.status_code != 200 or len(r.text) < 500:
                print(f"[Latin] Failed ({r.status_code}): {item['doc_id']}")
                continue
            dest.write_bytes(r.content)
            print(f"[Latin] Downloaded {item['doc_id']} ({dest.stat().st_size // 1024} KB)")
        else:
            print(f"[Latin] Already exists: {item['doc_id']}")
        by_fname[fname] = {**item, "uri": item["url"]}
        added.append(item["doc_id"])
    manifest_path.write_text(json.dumps(list(by_fname.values()), ensure_ascii=False, indent=2), encoding="utf-8")
    return added


def fetch_greek_pack(client: httpx.Client) -> list[str]:
    target_dir = DATA_ROOT / "corpora" / "greek_ancient" / "target"
    manifest_path = target_dir / "manifest.json"
    manifest: list[dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    by_fname = {m.get("filename"): m for m in manifest if m.get("filename")}
    added: list[str] = []
    for item in GREEK_TECH_ITEMS:
        fname = f"{item['doc_id']}.xml"
        dest = target_dir / fname
        if not dest.exists() or dest.stat().st_size < 500:
            url = f"https://raw.githubusercontent.com/OpenGreekAndLatin/First1KGreek/master/data/{item['rel_path']}"
            r = client.get(url)
            if r.status_code != 200 or "<TEI" not in r.text[:1000]:
                print(f"[Greek] Not available at {url} ({r.status_code}) — skipping")
                continue
            dest.write_bytes(r.content)
            print(f"[Greek] Downloaded {item['doc_id']} ({dest.stat().st_size // 1024} KB)")
        else:
            print(f"[Greek] Already exists: {item['doc_id']}")
        by_fname[fname] = {**item, "filename": fname, "uri": f"first1kgreek:{item['rel_path']}"}
        added.append(item["doc_id"])
    manifest_path.write_text(json.dumps(list(by_fname.values()), ensure_ascii=False, indent=2), encoding="utf-8")
    return added


def rebuild_domain(domain: str, corpus_dir: Path, vocab_path: Path, hf_min_docs: int) -> None:
    if not vocab_path.exists():
        raise FileNotFoundError(f"Missing Layer-0 vocab: {vocab_path}")
    files = sorted(
        p for p in corpus_dir.glob("*") if p.is_file() and (p.name.endswith(".ocr.json") or p.suffix != ".json")
    )
    mpath = corpus_dir / "manifest.json"
    meta_map: dict[str, dict[str, Any]] = {}
    if mpath.exists():
        for entry in json.loads(mpath.read_text(encoding="utf-8")):
            if "filename" in entry:
                meta_map[entry["filename"]] = entry

    ref_vocab, hf_vocab = load_reference_vocab([vocab_path], high_freq_min_docs=hf_min_docs)
    pack = get_domain_pack(domain, min_rasm_len=4) if domain == "arabic_premodern" else get_domain_pack(domain)
    store = RediscoverStore(DB_PATH)
    try:
        print(f"[{domain}] Running pipeline on {len(files)} files (ref_vocab={len(ref_vocab)})...")
        stats = run_pipeline(
            pack=pack,
            store=store,
            corpus_files=files,
            metadata_by_filename=meta_map,
            reference_vocab=ref_vocab,
            high_freq_vocab=hf_vocab,
            min_docs=2,
        )
        build_networks(store=store, domain=domain)
        restored = store.restore_curation()
        if domain == "arabic_premodern":
            didx = OfficialDictionaryIndex(DATA_ROOT / "vocabs" / "official_dictionaries.json")
        else:
            fname = "official_dict_greek.json" if domain == "greek_ancient" else "official_dict_latin.json"
            didx = ClassicalDictionaryIndex(DATA_ROOT / "vocabs" / fname, domain=domain)
        if didx.stats().get("loaded"):
            store.sync_dictionary_statuses(didx, domain=domain)
        print(f"[{domain}] DONE! stats={stats} restored_vault={restored}")
    finally:
        store.close()


def main() -> None:
    import sys

    only_domains = set(sys.argv[1:])
    headers = {"User-Agent": "RediscoverResearchBot/0.2"}
    with httpx.Client(timeout=60.0, follow_redirects=True, headers=headers) as client:
        ar = fetch_arabic_pack(client) if (not only_domains or "arabic_premodern" in only_domains) else []
        la = fetch_latin_pack(client) if (not only_domains or "latin_medieval" in only_domains) else []
        gr = fetch_greek_pack(client) if (not only_domains or "greek_ancient" in only_domains) else []
    print(f"Downloaded/verified: Arabic={len(ar)}, Latin={len(la)}, Greek={len(gr)}")

    if ar:
        rebuild_domain(
            "arabic_premodern",
            DATA_ROOT / "corpora" / "openiti" / "target",
            DATA_ROOT / "vocabs" / "arabic_layer0_general.json",
            hf_min_docs=4,
        )
    if la:
        rebuild_domain(
            "latin_medieval",
            DATA_ROOT / "corpora" / "latin_medieval" / "target",
            DATA_ROOT / "vocabs" / "layer0_latin_general.json",
            hf_min_docs=2,
        )
    if gr:
        rebuild_domain(
            "greek_ancient",
            DATA_ROOT / "corpora" / "greek_ancient" / "target",
            DATA_ROOT / "vocabs" / "greek_layer0_general.json",
            hf_min_docs=2,
        )


if __name__ == "__main__":
    main()
