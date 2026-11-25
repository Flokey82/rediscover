"""Pull expanded multi-discipline technical corpora from local & open repositories:
1. Cairo Genizah Craft/Trade/Alchemy/Cooking/Textile transcriptions straight from local pgp-text-main.zip (600+ docs!)
2. Additional OpenITI premodern Arabic technical/surgical/hisba/agronomy/craft books
3. Additional Classical Latin technical/engineering/agronomy works (Vitruvius remaining books, Varro II-III, Palladius)
4. Additional First1KGreek medical & technical works (Aretaeus, Paul of Aegina, Hippocrates surgical/regimen)

Safely rebuilds each modified domain with Layer-0 reference vocabs, restores Curation Vault,
and syncs official dictionaries.
"""

from __future__ import annotations

import csv
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import httpx

from rediscover.core.network import build_networks
from rediscover.core.pipeline import load_reference_vocab, run_pipeline
from rediscover.core.store import RediscoverStore
from rediscover.domains.arabic_premodern.dictionaries import OfficialDictionaryIndex
from rediscover.domains.arabic_premodern.fetcher import _row_text_url, extract_region
from rediscover.domains.arabic_premodern.judeo_arabic import _ce_year_to_ah
from rediscover.domains.classical_dictionaries import ClassicalDictionaryIndex
from rediscover.domains.registry import get_domain_pack

DATA_ROOT = Path("data")
DB_PATH = DATA_ROOT / "rediscover.db"

# Broad technical/craft/trade/cooking/alchemy/dye/metal keywords for local PGP Genizah transcriptions
PGP_TECH_RE = re.compile(
    r"\b(?:alchem|elixir|mercury|sulfur|sulphur|vitriol|alum|alkali|distill|glass|pigment|ink|"
    r"dye|dyer|indigo|purple|kermes|crimson|silk|linen|flax|wool|weaver|cloth|garment|"
    r"gold|silver|copper|iron|tin|lead|brass|steel|smith|jewel|pearl|coral|amber|"
    r"paper|parchment|leather|tanner|soap|wax|perfume|incense|musk|camphor|saffron|myrrh|"
    r"cook|bread|wine|cheese|sugar|honey|oil|vinegar|olive|spice|spices|pepper|ginger|cinnamon|"
    r"clove|cardamom|lac|brazilwood|gum arabic|borax|ammoniac|workshop|artisan|guild|druggist|"
    r"apothecary|prescription|medical|medicine|remedy|salve|ointment|recipe|herbal|botan)\b",
    re.I,
)

EXTRA_ARABIC_URIS: tuple[str, ...] = (
    "0685IbnQuffKaraki.Cumda",                # Surgical instruments, metallurgy & wound compounding (117k toks)
    "0311AbuBakrKhallal.HaththCalaTijara",    # On trade & crafts/industry
    "0276IbnQutaybaDinawari.RisalatKhatt",    # Pens, calligraphy & scribal tools
    "0909IbnMabrid.Hisba",                    # Damascus craft guilds & market manual
    "0944IbnDaybac.BughratIrba",              # Yemeni Hisba market & craft manual
    "1127KhayrDinIbnIlyas.FalahFallah",       # Late premodern agronomy & rural craft treatise
    "0728IbnTaymiyya.Hisba",                  # Hisba market regulation & craft ethics
    "0418WazirMaghribi.AdabKhawass",          # Courtly knowledge, substances & customs
)

EXTRA_LATIN_ITEMS: list[dict[str, Any]] = [
    {
        "url": "https://www.thelatinlibrary.com/vitruvius/vitruvius1.html",
        "filename": "0025BCEVitruvius.DeArchitectura1_Urbanism.html",
        "doc_id": "0025BCEVitruvius.DeArchitectura1_Urbanism",
        "title": "De Architectura Book I (Vitruvius — Engineering Principles, Site & Winds)",
        "author": "Vitruvius",
        "date_ah": -25,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "url": "https://www.thelatinlibrary.com/vitruvius/vitruvius5.html",
        "filename": "0025BCEVitruvius.DeArchitectura5_AcousticsHarbors.html",
        "doc_id": "0025BCEVitruvius.DeArchitectura5_AcousticsHarbors",
        "title": "De Architectura Book V (Vitruvius — Acoustics, Baths & Marine Concrete Harbors)",
        "author": "Vitruvius",
        "date_ah": -25,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "url": "https://www.thelatinlibrary.com/vitruvius/vitruvius9.html",
        "filename": "0025BCEVitruvius.DeArchitectura9_ClocksAstronomy.html",
        "doc_id": "0025BCEVitruvius.DeArchitectura9_ClocksAstronomy",
        "title": "De Architectura Book IX (Vitruvius — Sundials, Water Clocks & Archimedes)",
        "author": "Vitruvius",
        "date_ah": -25,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "url": "https://www.thelatinlibrary.com/varro.rr2.html",
        "filename": "0037BCEVarro.DeReRustica2.html",
        "doc_id": "0037BCEVarro.DeReRustica2",
        "title": "De Re Rustica Book II (Varro — Livestock, Wool, Milk & Cheese-Making)",
        "author": "Varro",
        "date_ah": -37,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "url": "https://www.thelatinlibrary.com/varro.rr3.html",
        "filename": "0037BCEVarro.DeReRustica3.html",
        "doc_id": "0037BCEVarro.DeReRustica3",
        "title": "De Re Rustica Book III (Varro — Beekeeping, Honey, Fishponds & Game)",
        "author": "Varro",
        "date_ah": -37,
        "region": "Italy / Rome",
        "source_type": "latin_classical",
    },
    {
        "url": "https://www.thelatinlibrary.com/palladius/palladius1.html",
        "filename": "0450Palladius.OpusAgriculturae1.html",
        "doc_id": "0450Palladius.OpusAgriculturae1",
        "title": "Opus Agriculturae Book I (Palladius — Farm Building, Lime Mortar, Water & Storage)",
        "author": "Palladius",
        "date_ah": 450,
        "region": "Italy / Gaul",
        "source_type": "latin_classical",
    },
]

EXTRA_GREEK_ITEMS: list[dict[str, Any]] = [
    {
        "rel_path": "tlg0719/tlg001/tlg0719.tlg001.1st1K-grc1.xml",
        "doc_id": "0150Aretaeus.DeCausisEtSignis",
        "title": "De Causis et Signis Acutorum Morborum (Aretaeus of Cappadocia)",
        "author": "Aretaeus of Cappadocia",
        "date_ah": 150,
        "region": "Anatolia / Cappadocia",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0719/tlg003/tlg0719.tlg003.1st1K-grc1.xml",
        "doc_id": "0150Aretaeus.DeCuratione",
        "title": "De Curatione Acutorum Morborum (Aretaeus — Therapeutics & Remedies)",
        "author": "Aretaeus of Cappadocia",
        "date_ah": 150,
        "region": "Anatolia / Cappadocia",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0716/tlg001/tlg0716.tlg001.1st1K-grc1.xml",
        "doc_id": "0360Oribasius.CollectionesMedicae",
        "title": "Collectiones Medicae (Oribasius of Pergamon — Imperial Encyclopedia of Drugs & Diet)",
        "author": "Oribasius of Pergamon",
        "date_ah": 360,
        "region": "Pergamon / Byzantium",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0627/tlg007/tlg0627.tlg007.1st1K-grc1.xml",
        "doc_id": "0400BCEHippocrates.DeArticulis",
        "title": "De Articulis (Hippocratic Surgical Orthopedics & Instruments)",
        "author": "Hippocratic Corpus",
        "date_ah": -400,
        "region": "Greece / Cos",
        "source_type": "first1kgreek",
    },
    {
        "rel_path": "tlg0627/tlg027/tlg0627.tlg027.1st1K-grc1.xml",
        "doc_id": "0400BCEHippocrates.DeUlceribus",
        "title": "De Ulceribus (Hippocratic Wound Plasters, Minerals & Salves)",
        "author": "Hippocratic Corpus",
        "date_ah": -400,
        "region": "Greece / Cos",
        "source_type": "first1kgreek",
    },
]


def pull_local_pgp_craft_transcriptions(max_new: int = 550) -> int:
    """Extract craft, dye, textile, metal, cooking, spice & alchemy transcriptions from local pgp-text-main.zip."""
    pgp_dir = DATA_ROOT / "corpora" / "pgp"
    meta_csv = pgp_dir / "documents.csv"
    text_zip = pgp_dir / "pgp-text-main.zip"
    out_dir = DATA_ROOT / "corpora" / "openiti" / "target"
    if not meta_csv.exists() or not text_zip.exists():
        print("[PGP] Missing local pgp catalog/zip — skipping")
        return 0

    existing_pids: set[str] = set()
    for p in out_dir.glob("PGP*__PGP*.mARkdown"):
        m = re.search(r"__PGP(\d+)\.mARkdown$", p.name)
        if m:
            existing_pids.add(m.group(1))

    selected: dict[str, dict[str, str]] = {}
    with meta_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("has_transcription") or "").strip().upper() != "Y":
                continue
            pid = (row.get("pgpid") or "").strip()
            if not pid or pid in existing_pids:
                continue
            langs = f"{row.get('languages_primary', '')} {row.get('languages_secondary', '')}".lower()
            if "arabic" not in langs and "judaeo" not in langs:
                continue
            haystack = " ".join(row.get(k, "") for k in ("type", "tags", "description", "shelfmark"))
            if not PGP_TECH_RE.search(haystack):
                continue
            selected[pid] = row

    texts_by_pid: dict[str, str] = {}
    with zipfile.ZipFile(text_zip, "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".txt"):
                continue
            parts = name.split("/")
            if len(parts) < 4:
                continue
            pid = parts[-2]
            if pid not in selected:
                continue
            txt = zf.read(name).decode("utf-8", errors="replace").strip()
            if len(txt) < 45:
                continue
            if pid not in texts_by_pid or len(txt) > len(texts_by_pid[pid]):
                texts_by_pid[pid] = txt

    ranked = sorted(texts_by_pid.keys(), key=lambda p: -len(texts_by_pid[p]))[:max_new]
    written = 0
    for pid in ranked:
        row = selected[pid]
        shelfmark = (row.get("shelfmark") or f"PGP_{pid}").strip()
        doc_type = (row.get("type") or "Genizah").strip()
        origin = (row.get("origin") or row.get("location") or "Misr_Fustat").strip()
        date_str = row.get("doc_date_standard") or row.get("inferred_date_standard") or row.get("description") or ""
        date_ah = _ce_year_to_ah(date_str)
        iiif_url = (row.get("iiif_urls") or "").split(";")[0].strip()
        safe_shelf = re.sub(r"[^A-Za-z0-9]+", "", shelfmark)[:24]
        doc_id = f"PGP{pid}_{safe_shelf}" if safe_shelf else f"PGP{pid}"
        dest = out_dir / f"{doc_id}__PGP{pid}.mARkdown"
        header_lines = [
            "#OpenITI#",
            f"#META# Title :: {shelfmark} (PGPID {pid})",
            f"#META# Author :: Cairo Genizah — {doc_type}",
            f"#META# Region :: {origin or 'Misr_Fustat'}",
            f"#META# Genre :: {row.get('tags') or row.get('description', '')[:120] or doc_type}",
            "#META# SourceType :: genizah_pgp",
        ]
        if date_ah:
            header_lines.append(f"#META# DateAH :: {date_ah}")
        if iiif_url:
            header_lines.append(f"#META# IIIF :: {iiif_url}")
        header_lines.append("#META#Header#End#")
        dest.write_text("\n".join(header_lines) + "\n" + texts_by_pid[pid] + "\n", encoding="utf-8")
        written += 1

    print(f"[PGP] Extracted {written} NEW craft/trade/alchemy/cooking Genizah transcriptions (total pool matched={len(texts_by_pid)})")
    return written


def pull_extra_arabic_openiti(client: httpx.Client) -> int:
    meta_path = DATA_ROOT / "corpora" / "openiti" / "OpenITI_metadata_light.csv"
    target_dir = DATA_ROOT / "corpora" / "openiti" / "target"
    manifest_path = target_dir / "manifest.json"
    manifest: list[dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    by_fname = {m.get("filename"): m for m in manifest if m.get("filename")}
    wanted = set(EXTRA_ARABIC_URIS)
    found: dict[str, dict[str, str]] = {}

    txt = meta_path.read_text(encoding="utf-8", errors="replace")
    delim = "\t" if "\t" in txt.splitlines()[0] else ","
    for r in csv.DictReader(txt.splitlines(), delimiter=delim):
        if (r.get("status") or "").lower() != "pri":
            continue
        bk = (r.get("book") or "").strip()
        if bk in wanted and bk not in found:
            found[bk] = r

    added = 0
    for bk in EXTRA_ARABIC_URIS:
        row = found.get(bk)
        if not row:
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
                print(f"[Arabic] Skip {bk} ({r.status_code})")
                continue
            dest.write_text(r.text, encoding="utf-8")
            print(f"[Arabic] Downloaded {bk} ({dest.stat().st_size // 1024} KB)")
            added += 1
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
    manifest_path.write_text(json.dumps(list(by_fname.values()), ensure_ascii=False, indent=2), encoding="utf-8")
    return added


def pull_extra_latin(client: httpx.Client) -> int:
    target_dir = DATA_ROOT / "corpora" / "latin_medieval" / "target"
    manifest_path = target_dir / "manifest.json"
    manifest: list[dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    by_fname = {m.get("filename"): m for m in manifest if m.get("filename")}
    added = 0
    for item in EXTRA_LATIN_ITEMS:
        fname = item["filename"]
        dest = target_dir / fname
        if not dest.exists() or dest.stat().st_size < 500:
            r = client.get(item["url"])
            if r.status_code != 200 or len(r.text) < 500:
                print(f"[Latin] Skip {item['doc_id']} ({r.status_code})")
                continue
            dest.write_bytes(r.content)
            print(f"[Latin] Downloaded {item['doc_id']} ({dest.stat().st_size // 1024} KB)")
            added += 1
        by_fname[fname] = {**item, "uri": item["url"]}
    manifest_path.write_text(json.dumps(list(by_fname.values()), ensure_ascii=False, indent=2), encoding="utf-8")
    return added


def pull_extra_greek(client: httpx.Client) -> int:
    target_dir = DATA_ROOT / "corpora" / "greek_ancient" / "target"
    manifest_path = target_dir / "manifest.json"
    manifest: list[dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    by_fname = {m.get("filename"): m for m in manifest if m.get("filename")}
    added = 0
    for item in EXTRA_GREEK_ITEMS:
        fname = f"{item['doc_id']}.xml"
        dest = target_dir / fname
        if not dest.exists() or dest.stat().st_size < 500:
            url = f"https://raw.githubusercontent.com/OpenGreekAndLatin/First1KGreek/master/data/{item['rel_path']}"
            r = client.get(url)
            if r.status_code != 200 or "<TEI" not in r.text[:1000]:
                print(f"[Greek] Skip {item['doc_id']} ({r.status_code})")
                continue
            dest.write_bytes(r.content)
            print(f"[Greek] Downloaded {item['doc_id']} ({dest.stat().st_size // 1024} KB)")
            added += 1
        by_fname[fname] = {**item, "filename": fname, "uri": f"first1kgreek:{item['rel_path']}"}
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
        print(f"[{domain}] Rebuilding {len(files)} files (ref_vocab={len(ref_vocab)})...")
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
        print(f"[{domain}] DONE! docs={stats['documents']} clean_clusters={stats['clusters_clean']} restored={restored}")
    finally:
        store.close()


def main() -> None:
    pgp_n = pull_local_pgp_craft_transcriptions(max_new=550)
    headers = {"User-Agent": "RediscoverResearchBot/0.2"}
    with httpx.Client(timeout=60.0, follow_redirects=True, headers=headers) as client:
        ar_n = pull_extra_arabic_openiti(client)
        la_n = pull_extra_latin(client)
        gr_n = pull_extra_greek(client)
    print(f"Summary new files -> PGP={pgp_n}, Arabic OpenITI={ar_n}, Latin={la_n}, Greek={gr_n}")

    if pgp_n or ar_n:
        rebuild_domain(
            "arabic_premodern",
            DATA_ROOT / "corpora" / "openiti" / "target",
            DATA_ROOT / "vocabs" / "arabic_layer0_general.json",
            hf_min_docs=4,
        )
    if la_n:
        rebuild_domain(
            "latin_medieval",
            DATA_ROOT / "corpora" / "latin_medieval" / "target",
            DATA_ROOT / "vocabs" / "layer0_latin_general.json",
            hf_min_docs=2,
        )
    if gr_n:
        rebuild_domain(
            "greek_ancient",
            DATA_ROOT / "corpora" / "greek_ancient" / "target",
            DATA_ROOT / "vocabs" / "greek_layer0_general.json",
            hf_min_docs=2,
        )


if __name__ == "__main__":
    main()
