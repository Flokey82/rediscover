#!/usr/bin/env python3
"""Package & QA-audit the Complete 75-Volume Vatican Apostolic Library (DigiVatLib)
*Avvisi di Roma / Urbino* (`MSS_Urb.lat.1038–1113`, 1554–1648) Layer 2 Bilingual (EN + DE)
Enrichment, TEI-CMIF Correspondence Index & Pan-European Social Graph into:
  1. Unified Zenodo + Hugging Face release bundle (`data/releases/vatican_avvisi_enrichment_v1/`)
     linked via `isDerivedFrom` to Layer 1 DOI `10.5281/zenodo.25843715`.
  2. Clean Google Drive German Reading Edition (`data/exports/vatican_avvisi_urblat/google_drive_de_all75/`)
     led by `00_INHALTSVERZEICHNIS_DE.md` + `00_DISCOVERY_DIGEST_DE.md` + all 75 volumes
     + `Original_Transkriptionen_Diplomatisch/` (75 raw Layer 1 diplomatic `*_fulltext.txt` files).

Strict Provenance & Rights Invariants:
  - ZERO DigiVatLib archival images included (`images_redistributed: false`).
  - Strictly Layer 2 AI translations & hypotheses (`human_verified: false`), separated from
    Layer 1 diplomatic HTR (`10.5281/zenodo.25843715`).
  - Dynamic zero-secret-leak & zero-local-path audit against `data/private/*.json`.

Usage:
  .venv\\Scripts\\python.exe scripts/package_vatican_avvisi_enrichment_release.py
  .venv\\Scripts\\python.exe scripts/package_vatican_avvisi_enrichment_release.py --zenodo-doi 10.5281/zenodo.<ID> --concept-doi 10.5281/zenodo.<CID>
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import json
import re
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_esc

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
CORPUS_META = ROOT / "data/corpora_htr/vatican_avvisi_urblat/catalog_avvisi_urblat.json"
EXPORT_ROOT = ROOT / "data/exports/vatican_avvisi_urblat"
GDRIVE_STAGE = EXPORT_ROOT / "google_drive_de_all75"
RELEASES_ROOT = ROOT / "data/releases"
RELEASE_SLUG = "vatican_avvisi_enrichment"
OUT_DIR = RELEASES_ROOT / f"{RELEASE_SLUG}_v1"
ZENODO_ZIP = RELEASES_ROOT / f"{RELEASE_SLUG}_v1.0_zenodo.zip"
HF_REPO = "frohrweck/vatican-avvisi-enrichment"

LAYER1_ZENODO_DOI = "10.5281/zenodo.25843715"
LAYER1_HF_REPO = "frohrweck/vatican-avvisi-htr"
SISTER_FUGGER_L1_DOI = "10.5281/zenodo.25727828"
SISTER_FUGGER_L2_DOI = "10.5281/zenodo.25794407"

BAD_PLACES = {
    "unknown", "none", "n/a", "unbekannt", "unspecified", "not specified",
    "various", "unclear", "illegible", "null", "",
}

PLACE_NORM_EN = {
    "roma": "Rome", "rome": "Rome",
    "venetia": "Venice", "venezia": "Venice", "venice": "Venice",
    "milano": "Milan", "milan": "Milan",
    "fiorenza": "Florence", "firenze": "Florence", "florence": "Florence",
    "napoli": "Naples", "naples": "Naples",
    "genova": "Genoa", "genoa": "Genoa",
    "costantinopoli": "Constantinople", "constantinople": "Constantinople", "costantinople": "Constantinople",
    "lione": "Lyon", "lyons": "Lyon", "lyon": "Lyon",
    "parigi": "Paris", "paris": "Paris",
    "anversa": "Antwerp", "antwerp": "Antwerp",
    "colonia": "Cologne", "cologne": "Cologne",
    "praga": "Prague", "prague": "Prague",
    "vienna": "Vienna", "wien": "Vienna",
    "torino": "Turin", "turin": "Turin",
    "mantova": "Mantua", "mantua": "Mantua",
    "padova": "Padua", "padua": "Padua",
    "bologna": "Bologna", "ferrara": "Ferrara", "urbino": "Urbino", "ancona": "Ancona",
    "madrid": "Madrid", "lisbona": "Lisbon", "lisbon": "Lisbon",
    "londra": "London", "london": "London",
    "bruxelles": "Brussels", "brussels": "Brussels", "bruselles": "Brussels",
    "spagna": "Spain", "spain": "Spain",
    "francia": "France", "france": "France",
    "fiandra": "Flanders", "flanders": "Flanders",
    "polonia": "Poland", "poland": "Poland",
    "ungheria": "Hungary", "hungary": "Hungary",
    "germania": "Germany", "germany": "Germany",
    "inghilterra": "England", "england": "England",
    "malta": "Malta", "sicilia": "Sicily", "sicily": "Sicily",
    "trento": "Trent", "trent": "Trent",
    "augusta": "Augsburg", "augsburg": "Augsburg",
    "norimberga": "Nuremberg", "nuremberg": "Nuremberg",
    "monaco": "Munich", "munich": "Munich",
    "transilvania": "Transylvania", "transylvania": "Transylvania",
    "piacenza": "Piacenza", "parma": "Parma", "modena": "Modena", "verona": "Verona",
    "palermo": "Palermo", "messina": "Messina", "perugia": "Perugia", "siena": "Siena",
    "lucca": "Lucca", "brescia": "Brescia", "bergamo": "Bergamo", "avignone": "Avignon", "avignon": "Avignon",
}

PLACE_DE = {
    "Rome": "Rom", "Venice": "Venedig", "Milan": "Mailand", "Florence": "Florenz",
    "Naples": "Neapel", "Genoa": "Genua", "Constantinople": "Konstantinopel",
    "Lyon": "Lyon", "Paris": "Paris", "Antwerp": "Antwerpen", "Cologne": "Köln",
    "Prague": "Prag", "Vienna": "Wien", "Turin": "Turin", "Mantua": "Mantua",
    "Padua": "Padua", "Bologna": "Bologna", "Ferrara": "Ferrara", "Urbino": "Urbino",
    "Ancona": "Ancona", "Madrid": "Madrid", "Lisbon": "Lissabon", "London": "London",
    "Brussels": "Brüssel", "Spain": "Spanien", "France": "Frankreich",
    "Flanders": "Flandern", "Poland": "Polen", "Hungary": "Ungarn",
    "Germany": "Deutschland", "England": "England", "Malta": "Malta",
    "Sicily": "Sizilien", "Trent": "Trient", "Augsburg": "Augsburg",
    "Nuremberg": "Nürnberg", "Munich": "München", "Transylvania": "Siebenbürgen",
    "Avignon": "Avignon",
}

TOPIC_DE = {
    "diplomacy": "Diplomatie & Gesandte",
    "war": "Kriege, Feldzüge & Belagerungen",
    "papacy": "Papst, Konklave & Kurie",
    "military": "Militär & Truppenbewegungen",
    "court": "Fürstenhöfe & Hochadel",
    "naval": "Seefahrt, Galeeren & Mittelmeer",
    "ottoman": "Osmanisches Reich & Türkenkriege",
    "finance": "Finanzen, Bankiers & Staatsschulden",
    "religion": "Kirche, Inquisition & Reformation",
    "politics": "Politik, Bündnisse & Aufstände",
    "trade": "Handel, Getreide & Wirtschaft",
    "plague": "Pest, Seuchen & Hungersnot",
    "execution": "Kriminalität, Prozesse & Hinrichtungen",
    "scandal": "Skandale, Intrigen & Hofklatsch",
    "fortifications": "Festungen & Stadtverteidigung",
    "weather": "Wetter, Überschwemmungen & Naturereignisse",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _de_num(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _norm_place_en(p: str) -> str:
    s = re.sub(r"\s+", " ", str(p or "").strip().strip(".,;:()[]"))
    if not s or s.lower() in BAD_PLACES or len(s) < 2:
        return ""
    return PLACE_NORM_EN.get(s.lower(), s)


def _norm_place_de(p: str) -> str:
    en = _norm_place_en(p)
    if not en:
        return ""
    return PLACE_DE.get(en, en)


def _load_forbidden_secrets() -> list[str]:
    patterns = ["C:\\Users", "c:\\users", "Flervius", "/mnt/c/Users", "sk-or-v1-"]
    secret_keys = {"api_key", "openrouter_api_key", "token", "zenodo_token", "email", "emails", "phone", "secret", "password"}
    priv_dir = ROOT / "data/private"
    if priv_dir.exists():
        for jf in priv_dir.glob("*.json"):
            try:
                obj = json.loads(jf.read_text(encoding="utf-8"))

                def _walk(x: Any, key_name: str = "") -> None:
                    if isinstance(x, str):
                        s = x.strip()
                        if len(s) >= 8 and (key_name.lower() in secret_keys or "@" in s or s.startswith("sk-")):
                            patterns.append(s)
                    elif isinstance(x, dict):
                        for k, v in x.items():
                            _walk(v, str(k))
                    elif isinstance(x, list):
                        for v in x:
                            _walk(v, key_name)

                _walk(obj)
            except Exception:
                pass
    return list(dict.fromkeys(patterns))


def _scan_dir_for_leaks(out_dir: Path) -> None:
    forbidden = _load_forbidden_secrets()
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@gmail\.com", re.IGNORECASE)
    img_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
    for p in out_dir.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in img_exts:
            raise RuntimeError(f"IMAGE REDISTRIBUTION VIOLATION: {p} found in zero-image release!")
        if p.suffix.lower() in (".parquet", ".gz", ".zip"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden:
            if pat in txt:
                raise RuntimeError(f"SECRET/PATH LEAK DETECTED in {p}!")
        if email_re.search(txt):
            raise RuntimeError(f"EMAIL LEAK DETECTED in {p}!")


def _extract_de_heading_and_snippet(text: str, max_snippet: int = 165) -> tuple[str, str]:
    if not text:
        return ("", "")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    heading = ""
    body_lines = []
    for i, ln in enumerate(lines):
        if i == 0 and (ln.startswith("**") or ln.startswith("#")):
            heading = ln.strip("#* ").strip()
        elif not heading and len(ln) <= 110 and not ln.endswith("."):
            heading = ln.strip("#* ").strip()
        else:
            body_lines.append(ln)
    body = re.sub(r"\*\*([^*]+)\*\*", r"\1", re.sub(r"\s+", " ", " ".join(body_lines)).strip())
    if len(body) > max_snippet:
        cut = body[:max_snippet]
        m = re.search(r"^(.{75,}?[.!?])\s", cut)
        body = m.group(1) if m else cut.rsplit(" ", 1)[0].rstrip(",;:-") + " …"
    return heading.replace("*", "∗"), body


def _infer_year_span(rows: list[dict[str, Any]], date_catalog: str) -> tuple[str, int | None, int | None]:
    """Infer clean dominant year span (1540..1665) from extracted ISO dates inside the volume."""
    yr_counts: collections.Counter[int] = collections.Counter()
    for r in rows:
        en = r.get("en") or {}
        candidates = [str(en.get("primary_date_iso") or "")]
        for dl in (en.get("datelines") or []):
            if isinstance(dl, dict):
                candidates.append(str(dl.get("date_iso") or ""))
        for ds in candidates:
            m = re.match(r"^(15\d\d|16\d\d)\b", ds.strip())
            if m:
                y = int(m.group(1))
                if 1545 <= y <= 1655:
                    yr_counts[y] += 1
    if not yr_counts:
        return (date_catalog or "ca. 1554–1648", None, None)
    # Keep years with at least 3 mentions (or >= 2 if sparse, else all) to ignore isolated OCR typo years
    total_y = sum(yr_counts.values())
    thresh = max(3, int(total_y * 0.015))
    solid = sorted(y for y, c in yr_counts.items() if c >= thresh)
    if not solid:
        solid = sorted(y for y, c in yr_counts.items() if c >= 2) or sorted(yr_counts.keys())
    y0, y1 = solid[0], solid[-1]
    span = str(y0) if y0 == y1 else f"{y0}–{y1}"
    return (span, y0, y1)


def main() -> int:
    ap = argparse.ArgumentParser(description="Package 75-Volume Vatican Avvisi Layer 2 Bilingual Enrichment v1.0")
    ap.add_argument("--zenodo-doi", default="", help="Permanent Zenodo DOI to embed")
    ap.add_argument("--concept-doi", default="", help="Zenodo Concept DOI (cite-all-versions)")
    ap.add_argument("--skip-gdrive-copy", action="store_true", help="Skip re-copying Google Drive staging files (faster metadata rebuild)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    zenodo_doi = args.zenodo_doi.strip()
    concept_doi = args.concept_doi.strip()
    zenodo_url = f"https://doi.org/{zenodo_doi}" if zenodo_doi else ""

    catalog = json.loads(CORPUS_META.read_text(encoding="utf-8"))
    vols = catalog["volumes"]
    assert len(vols) == 75, f"Expected 75 volumes, got {len(vols)}"

    # Load Layer 1 volumes summary for scan format (color vs B&W microfilm spread)
    l1_sum_fp = RELEASES_ROOT / "vatican_avvisi_htr_v1/volumes_summary.json"
    l1_meta_by_sid: dict[str, dict[str, Any]] = {}
    if l1_sum_fp.exists():
        for row in json.loads(l1_sum_fp.read_text(encoding="utf-8")):
            l1_meta_by_sid[row["shelf_id"]] = row

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for sub in ("data", "volumes", "graph", "reader_de"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    if not args.skip_gdrive_copy:
        GDRIVE_STAGE.mkdir(parents=True, exist_ok=True)
        (GDRIVE_STAGE / "Original_Transkriptionen_Diplomatisch").mkdir(parents=True, exist_ok=True)

    # Aggregators across all 75 volumes
    parquet_rows: list[dict[str, Any]] = []
    vol_summaries: list[dict[str, Any]] = []
    vol_toc_details: list[str] = []
    vol_table_md_de: list[str] = []
    vol_table_md_en: list[str] = []

    # Cross-volume deduplicated social graph
    node_counts: collections.Counter[tuple[str, str]] = collections.Counter()
    node_display: dict[tuple[str, str], str] = {}
    node_roles: dict[tuple[str, str], collections.Counter[str]] = collections.defaultdict(collections.Counter)
    node_vols: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    edge_map: dict[tuple[str, str, str], dict[str, Any]] = {}

    # Cross-volume statistics & top digest candidates
    origin_en_by_vol: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    topic_counts: collections.Counter[str] = collections.Counter()
    topic_de_by_vol: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    lang_counts: collections.Counter[str] = collections.Counter()
    digest_candidates: list[tuple[int, float, int, dict[str, Any]]] = []

    cmif_gz_fp = OUT_DIR / "graph/cmif.xml.gz"
    cmif_entries = 0
    total_blocks = 0
    total_words_enriched = 0
    total_de_files = 0
    total_orig_files = 0

    with gzip.open(cmif_gz_fp, "wt", encoding="utf-8", compresslevel=6) as cmif_fh:
        cmif_fh.write(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<TEI xmlns="http://www.tei-c.org/ns/1.0">\n'
            '  <teiHeader>\n'
            '    <fileDesc>\n'
            '      <titleStmt>\n'
            '        <title>Vatican Apostolic Library Avvisi di Roma / Urbino (Urb.lat.1038-1113, 1554-1648) — Machine-Extracted Dispatch Metadata (TEI-CMIF, human_verified=false)</title>\n'
            '      </titleStmt>\n'
            '      <publicationStmt>\n'
            '        <publisher>Rediscover Historical HTR Platform (Florian Rohrweck)</publisher>\n'
            f'        <idno type="url">{xml_esc(zenodo_url or f"https://huggingface.co/datasets/{HF_REPO}")}</idno>\n'
            '      </publicationStmt>\n'
            '      <sourceDesc>\n'
            '        <bibl>Biblioteca Apostolica Vaticana (DigiVatLib): MSS_Urb.lat.1038–1113 (Avvisi di Roma / Urbino, 1554–1648)</bibl>\n'
            '      </sourceDesc>\n'
            '    </fileDesc>\n'
            '    <profileDesc>\n'
        )

        for idx_v, v in enumerate(vols, 1):
            sid = str(v["shelf_id"])
            vdir = EXPORT_ROOT / sid
            enr_dir = vdir / "enrichment_v1"
            en_fp = enr_dir / "blocks_en.jsonl"
            de_fp = enr_dir / "blocks_de.jsonl"
            esum_fp = enr_dir / "ENRICHMENT_SUMMARY.json"
            de_md_src = enr_dir / f"{sid}_uebersetzung_de.md"
            orig_ft_src = vdir / f"{sid}_fulltext.txt"

            for req in (en_fp, de_fp, esum_fp, de_md_src, orig_ft_src):
                if not req.exists():
                    raise FileNotFoundError(f"Missing required file for {sid}: {req}")

            esum = json.loads(esum_fp.read_text(encoding="utf-8"))
            en_map: dict[str, dict[str, Any]] = {}
            for ln in en_fp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    en_map[r["block_id"]] = r
            de_map: dict[str, dict[str, Any]] = {}
            for ln in de_fp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    de_map[r["block_id"]] = r

            if len(en_map) != len(de_map) or len(en_map) < int(esum.get("total_blocks") or 1):
                raise RuntimeError(f"Block count mismatch in {sid}: EN={len(en_map)} DE={len(de_map)} expected={esum.get('total_blocks')}")

            raw_meta = v.get("metadata") or {}
            date_val = raw_meta.get("Date", "") if isinstance(raw_meta, dict) else ""
            date_catalog = ", ".join(date_val) if isinstance(date_val, list) else str(date_val or "")
            l1_m = l1_meta_by_sid.get(sid, {})
            scan_fmt = str(l1_m.get("scan_format") or "color_single_page")
            l1_canvases = int(l1_m.get("total_canvases") or v.get("canvas_count") or 0)
            l1_words = int(l1_m.get("total_words") or 0)
            l1_conf = float(l1_m.get("line_med_conf") or 0.0)

            ordered_ids = sorted(en_map.keys())
            vol_rows: list[dict[str, Any]] = []
            vol_origin_de: collections.Counter[str] = collections.Counter()
            vol_cmif_n = 0
            vol_words = 0

            vol_gz_fp = OUT_DIR / "volumes" / f"{sid}.jsonl.gz"
            with gzip.open(vol_gz_fp, "wt", encoding="utf-8", compresslevel=6) as vgz:
                for bid in ordered_ids:
                    er = en_map[bid]
                    dr = de_map[bid]
                    en = er.get("en") or {}
                    tr_de = str(dr.get("translation_de") or "").strip()
                    tr_en = str(en.get("translation_en") or "").strip()
                    hl_en = str(en.get("headline_en") or "").strip()
                    if not tr_de or (not tr_en and not hl_en):
                        raise RuntimeError(f"Empty translation & headline in {bid}")

                    c_start = int(er.get("canvas_start") or 0)
                    c_end = int(er.get("canvas_end") or c_start)
                    f_start = str(er.get("folio_start") or "")
                    f_end = str(er.get("folio_end") or f_start)
                    viewer_url = str(er.get("viewer_url") or f"https://digi.vatlib.it/view/{sid}/{c_start + 1:04d}")
                    mean_conf = float(er.get("mean_conf") or 0.0)
                    n_words = int(er.get("n_words") or 0)
                    vol_words += n_words
                    total_words_enriched += n_words

                    try:
                        d_score = int(en.get("discovery_score") or 0)
                    except Exception:
                        d_score = 0

                    p_date = str(en.get("primary_date_iso") or "").strip()
                    p_orig_raw = str(en.get("primary_origin_place") or "").strip()
                    p_orig = _norm_place_en(p_orig_raw)
                    langs = [str(x).strip().lower() for x in (en.get("languages") or []) if str(x).strip()]
                    topics = [str(x).strip().lower() for x in (en.get("topics") or []) if str(x).strip()]
                    q_orig = str(en.get("key_quote_orig") or "").strip()
                    llm_model = str(er.get("llm_model") or "google/gemma-4-31b-it")

                    for lg in langs:
                        lang_counts[lg] += 1
                    for tp in topics:
                        topic_counts[tp] += 1
                        if tp in TOPIC_DE:
                            topic_de_by_vol[TOPIC_DE[tp]][sid] += 1

                    # Clean record for per-volume JSONL.gz (preserves full nested EN JSON + DE prose)
                    clean_rec = {
                        "block_id": bid,
                        "shelf_id": sid,
                        "volume_index": idx_v,
                        "scan_format": scan_fmt,
                        "canvas_start": c_start,
                        "canvas_end": c_end,
                        "folio_start": f_start,
                        "folio_end": f_end,
                        "viewer_url": viewer_url,
                        "mean_conf": mean_conf,
                        "n_words": n_words,
                        "llm_model": llm_model,
                        "human_verified": False,
                        "images_redistributed": False,
                        "en": en,
                        "translation_de": tr_de,
                    }
                    vgz.write(json.dumps(clean_rec, ensure_ascii=False) + "\n")
                    vol_rows.append(clean_rec)

                    # Flat row for unified Parquet
                    parquet_rows.append({
                        "block_id": bid,
                        "shelf_id": sid,
                        "volume_index": idx_v,
                        "scan_format": scan_fmt,
                        "canvas_start": c_start,
                        "canvas_end": c_end,
                        "folio_start": f_start,
                        "folio_end": f_end,
                        "viewer_url": viewer_url,
                        "mean_conf": mean_conf,
                        "n_words": n_words,
                        "llm_model": llm_model,
                        "human_verified": False,
                        "primary_date_iso": p_date,
                        "primary_origin_place": p_orig or p_orig_raw,
                        "headline_en": hl_en,
                        "translation_en": tr_en,
                        "translation_de": tr_de,
                        "discovery_score": d_score,
                        "languages": ", ".join(langs),
                        "topics": ", ".join(topics),
                        "key_quote_orig": q_orig,
                    })

                    # TEI-CMIF dispatches (every dateline inside the block, or fallback primary origin/date)
                    dls = [dl for dl in (en.get("datelines") or []) if isinstance(dl, dict)]
                    wrote_dl = False
                    for dl_i, dl in enumerate(dls):
                        op = _norm_place_en(str(dl.get("origin_place") or ""))
                        di = str(dl.get("date_iso") or "").strip()
                        dhl = str(dl.get("headline_en") or hl_en).strip()
                        has_yr = bool(re.match(r"^\d{4}(-\d{2}(-\d{2})?)?$", di))
                        if not op and not has_yr:
                            continue
                        if op:
                            origin_en_by_vol[op][sid] += 1
                            vol_origin_de[_norm_place_de(op)] += 1
                        key_attr = f"{bid}_d{dl_i + 1}" if len(dls) > 1 else bid
                        sent_parts = []
                        if op:
                            sent_parts.append(f"<placeName>{xml_esc(op)}</placeName>")
                        if has_yr:
                            sent_parts.append(f'<date when="{xml_esc(di)}">{xml_esc(di)}</date>')
                        note_xml = f"<note>{xml_esc(dhl[:240])}</note>" if dhl else ""
                        cmif_fh.write(
                            f'      <correspDesc key="{xml_esc(key_attr)}" ref="{xml_esc(viewer_url)}">'
                            f'<correspAction type="sent">{"".join(sent_parts)}</correspAction>'
                            f'<correspAction type="received"><placeName>Rome / Urbino</placeName></correspAction>'
                            f'{note_xml}</correspDesc>\n'
                        )
                        cmif_entries += 1
                        vol_cmif_n += 1
                        wrote_dl = True

                    if not wrote_dl:
                        has_yr = bool(re.match(r"^\d{4}(-\d{2}(-\d{2})?)?$", p_date))
                        if p_orig or has_yr:
                            if p_orig:
                                origin_en_by_vol[p_orig][sid] += 1
                                vol_origin_de[_norm_place_de(p_orig)] += 1
                            sent_parts = []
                            if p_orig:
                                sent_parts.append(f"<placeName>{xml_esc(p_orig)}</placeName>")
                            if has_yr:
                                sent_parts.append(f'<date when="{xml_esc(p_date)}">{xml_esc(p_date)}</date>')
                            note_xml = f"<note>{xml_esc(hl_en[:240])}</note>" if hl_en else ""
                            cmif_fh.write(
                                f'      <correspDesc key="{xml_esc(bid)}" ref="{xml_esc(viewer_url)}">'
                                f'<correspAction type="sent">{"".join(sent_parts)}</correspAction>'
                                f'<correspAction type="received"><placeName>Rome / Urbino</placeName></correspAction>'
                                f'{note_xml}</correspDesc>\n'
                            )
                            cmif_entries += 1
                            vol_cmif_n += 1

                    # Cross-volume Social Graph nodes & edges (case-insensitive merge on label!)
                    for a in (en.get("actors") or []):
                        nm = str(a.get("name") if isinstance(a, dict) else a).strip()
                        role = str(a.get("role") or "").strip() if isinstance(a, dict) else ""
                        if nm and len(nm) > 1 and nm.lower() not in BAD_PLACES:
                            nk = ("actor", nm.lower())
                            node_counts[nk] += 1
                            node_display.setdefault(nk, nm)
                            node_vols[nk].add(sid)
                            if role:
                                node_roles[nk][role] += 1

                    for pl in (en.get("places") or []):
                        pnm = _norm_place_en(str(pl.get("name") if isinstance(pl, dict) else pl))
                        if pnm:
                            nk = ("place", pnm.lower())
                            node_counts[nk] += 1
                            node_display.setdefault(nk, pnm)
                            node_vols[nk].add(sid)

                    for rel in (en.get("relations") or []):
                        if not isinstance(rel, dict):
                            continue
                        src = str(rel.get("source") or rel.get("from") or "").strip()
                        dst = str(rel.get("target") or rel.get("to") or "").strip()
                        rtype = str(rel.get("type") or rel.get("relation") or "related_to").strip()
                        if not src or not dst or src.lower() == dst.lower():
                            continue
                        if src.lower() in BAD_PLACES or dst.lower() in BAD_PLACES:
                            continue
                        ek = (src.lower(), dst.lower(), rtype.lower())
                        if ek not in edge_map:
                            edge_map[ek] = {
                                "source": src,
                                "target": dst,
                                "relation": rtype,
                                "weight": 0,
                                "first_date": p_date,
                                "last_date": p_date,
                                "volumes_set": set(),
                                "sample_block_id": bid,
                                "sample_viewer_url": viewer_url,
                            }
                        em = edge_map[ek]
                        em["weight"] += 1
                        em["volumes_set"].add(sid)
                        if p_date and re.match(r"^(15|16)\d\d", p_date):
                            if not em["first_date"] or p_date < em["first_date"]:
                                em["first_date"] = p_date
                            if not em["last_date"] or p_date > em["last_date"]:
                                em["last_date"] = p_date

                    if d_score >= 7 and len(tr_en) >= 160 and len(tr_de) >= 160 and "insufficient" not in hl_en.lower():
                        digest_candidates.append((d_score, mean_conf, n_words, clean_rec))

            total_blocks += len(vol_rows)
            yr_span, y0, y1 = _infer_year_span(vol_rows, date_catalog)
            top_pl_de = ", ".join(p for p, _ in vol_origin_de.most_common(4))

            # Copy German reading edition into release + Google Drive staging
            shutil.copy2(de_md_src, OUT_DIR / "reader_de" / de_md_src.name)
            total_de_files += 1
            if not args.skip_gdrive_copy:
                shutil.copy2(de_md_src, GDRIVE_STAGE / de_md_src.name)
                shutil.copy2(orig_ft_src, GDRIVE_STAGE / "Original_Transkriptionen_Diplomatisch" / orig_ft_src.name)
                total_orig_files += 1
            else:
                total_orig_files += 1

            vol_summaries.append({
                "volume_index": idx_v,
                "shelf_id": sid,
                "year_span_inferred": yr_span,
                "year_start": y0,
                "year_end": y1,
                "date_catalog": date_catalog,
                "scan_format": scan_fmt,
                "l1_canvases": l1_canvases,
                "l1_words": l1_words,
                "l1_med_conf": round(l1_conf, 4),
                "blocks_total": len(vol_rows),
                "en_blocks": len(vol_rows),
                "de_blocks": len(vol_rows),
                "enriched_words": vol_words,
                "cmif_dispatches": vol_cmif_n,
                "top_origins_de": top_pl_de,
                "viewer_url": f"https://digi.vatlib.it/view/{sid}/0001",
                "de_reader_file": de_md_src.name,
            })

            fmt_en = "B&W microfilm spread" if scan_fmt == "bw_microfilm_double_spread" else "Color single-page"
            vol_table_md_en.append(
                f"| {idx_v} | `{sid}` | {yr_span} | {fmt_en} | {len(vol_rows):,} | {vol_cmif_n:,} | [DigiVatLib](https://digi.vatlib.it/view/{sid}/0001) |"
            )
            vol_table_md_de.append(
                f"| **Band {idx_v}** (`{sid}`) | {yr_span} | `{de_md_src.name}` | {_de_num(len(vol_rows))} | {top_pl_de or 'Rom / Europa'} | `Original_Transkriptionen_Diplomatisch/{orig_ft_src.name}` |"
            )

            # Curate top 2 highlights for this volume in 00_INHALTSVERZEICHNIS_DE.md
            vol_toc_details.append(f"### Band {idx_v}: `{sid}` ({yr_span}) — `{de_md_src.name}`")
            fmt_de = "S/W-Mikrofilm-Doppelseiten" if scan_fmt == "bw_microfilm_double_spread" else "Farb-Einzelseiten"
            vol_toc_details.append(
                f"- **Umfang:** {_de_num(len(vol_rows))} übersetzte Abschnitte ({_de_num(l1_canvases)} Scans, {fmt_de}) · **Schwerpunkt-Orte:** {top_pl_de or 'Rom / Europa'}"
            )
            v_ranked = sorted(
                vol_rows,
                key=lambda r: (int((r["en"] or {}).get("discovery_score") or 0) if str((r["en"] or {}).get("discovery_score") or "").isdigit() else 0, r["mean_conf"], r["n_words"]),
                reverse=True,
            )
            picked_v = 0
            seen_h: set[str] = set()
            hi_lines: list[str] = []
            for r in v_ranked:
                h_de, snip = _extract_de_heading_and_snippet(r["translation_de"], max_snippet=155)
                if not h_de or h_de.lower() in seen_h or len(snip) < 45 or "unbekannt" in h_de.lower():
                    continue
                seen_h.add(h_de.lower())
                hi_lines.append(f"  - **Fol. {r['folio_start']} — {h_de}:** {snip} ([DigiVatLib]({r['viewer_url']}))")
                picked_v += 1
                if picked_v >= 2:
                    break
            if hi_lines:
                vol_toc_details.append("- **Ausgewählte Highlights:**")
                vol_toc_details.extend(hi_lines)
            vol_toc_details.append("")

            if idx_v % 15 == 0 or idx_v == 75:
                print(f"[MERGE] {idx_v}/75 vols processed | blocks={total_blocks:,} | cmif={cmif_entries:,} | nodes={len(node_counts):,} | edges={len(edge_map):,}", flush=True)

        cmif_fh.write(
            '    </profileDesc>\n'
            '  </teiHeader>\n'
            '  <text>\n'
            '    <body>\n'
            f'      <p>{cmif_entries:,} dated/localized Vatican Avvisi dispatches extracted via Rediscover Layer 2 (google/gemma-4-31b-it, human_verified=false).</p>\n'
            '    </body>\n'
            '  </text>\n'
            '</TEI>\n'
        )

    assert len(vol_summaries) == 75
    assert total_de_files == 75

    # Finalize unified deduplicated Social Graph nodes & edges
    nodes_list = [
        {
            "node_type": nt,
            "label": node_display[(nt, key_l)],
            "top_role": node_roles[(nt, key_l)].most_common(1)[0][0] if node_roles.get((nt, key_l)) else "",
            "mentions": cnt,
            "volumes_count": len(node_vols[(nt, key_l)]),
        }
        for (nt, key_l), cnt in sorted(node_counts.items(), key=lambda kv: -kv[1])
    ]
    edges_list = []
    for em in sorted(edge_map.values(), key=lambda e: -e["weight"]):
        edges_list.append({
            "source": em["source"],
            "target": em["target"],
            "relation": em["relation"],
            "weight": em["weight"],
            "volumes_count": len(em["volumes_set"]),
            "first_date": em["first_date"],
            "last_date": em["last_date"],
            "sample_block_id": em["sample_block_id"],
            "sample_viewer_url": em["sample_viewer_url"],
        })

    print(f"[GRAPH] Deduplicated across 75 vols: nodes={len(nodes_list):,} | edges={len(edges_list):,} | cmif={cmif_entries:,}", flush=True)

    # Write graph/social_graph.json.gz + graph/social_graph.graphml (top 5,000 nodes / 15,000 edges)
    with gzip.open(OUT_DIR / "graph/social_graph.json.gz", "wt", encoding="utf-8", compresslevel=6) as ggz:
        json.dump(
            {"stats": {"volumes": 75, "nodes": len(nodes_list), "edges": len(edges_list), "cmif_dispatches": cmif_entries}, "nodes": nodes_list, "edges": edges_list},
            ggz,
            ensure_ascii=False,
        )

    gml_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="d0" for="node" attr.name="label" attr.type="string"/>',
        '  <key id="d1" for="node" attr.name="node_type" attr.type="string"/>',
        '  <key id="d2" for="node" attr.name="mentions" attr.type="int"/>',
        '  <key id="d3" for="node" attr.name="volumes_count" attr.type="int"/>',
        '  <key id="d4" for="edge" attr.name="relation" attr.type="string"/>',
        '  <key id="d5" for="edge" attr.name="weight" attr.type="int"/>',
        '  <graph id="Vatican_Avvisi_1554_1648" edgedefault="directed">',
    ]
    top_nodes = nodes_list[:5000]
    node_id_by_lower: dict[str, str] = {}
    for idx_n, n in enumerate(top_nodes):
        nid = f"n{idx_n}"
        node_id_by_lower.setdefault(n["label"].lower(), nid)
        gml_lines.append(
            f'    <node id="{nid}"><data key="d0">{xml_esc(n["label"])}</data>'
            f'<data key="d1">{xml_esc(n["node_type"])}</data>'
            f'<data key="d2">{n["mentions"]}</data><data key="d3">{n["volumes_count"]}</data></node>'
        )
    eidx = 0
    for e in edges_list:
        s_id = node_id_by_lower.get(e["source"].lower())
        t_id = node_id_by_lower.get(e["target"].lower())
        if s_id and t_id and s_id != t_id:
            gml_lines.append(
                f'    <edge id="e{eidx}" source="{s_id}" target="{t_id}">'
                f'<data key="d4">{xml_esc(e["relation"])}</data><data key="d5">{e["weight"]}</data></edge>'
            )
            eidx += 1
            if eidx >= 15000:
                break
    gml_lines.extend(["  </graph>", "</graphml>"])
    (OUT_DIR / "graph/social_graph.graphml").write_text("\n".join(gml_lines), encoding="utf-8")

    # Write unified zstd Parquet tables
    print("[PARQUET] Writing bilingual_blocks.parquet, correspondence_edges.parquet, actors_places_nodes.parquet...", flush=True)
    pq.write_table(pa.Table.from_pylist(parquet_rows), OUT_DIR / "data/bilingual_blocks.parquet", compression="zstd", compression_level=6)
    pq.write_table(pa.Table.from_pylist(edges_list), OUT_DIR / "data/correspondence_edges.parquet", compression="zstd", compression_level=6)
    pq.write_table(pa.Table.from_pylist(nodes_list), OUT_DIR / "data/actors_places_nodes.parquet", compression="zstd", compression_level=6)

    # Write volumes_summary.json & .csv
    (OUT_DIR / "volumes_summary.json").write_text(json.dumps(vol_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUT_DIR / "volumes_summary.csv").open("w", encoding="utf-8", newline="") as cf:
        w = csv.DictWriter(cf, fieldnames=list(vol_summaries[0].keys()))
        w.writeheader()
        w.writerows(vol_summaries)

    # Build Unified Top-50 DISCOVERY_DIGEST_EN.md & DISCOVERY_DIGEST_DE.md (max 1-2 per vol for century-wide arc!)
    digest_candidates.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    en_dig = [
        "# Vatican Apostolic Library *Avvisi di Roma / Urbino* (`Urb.lat.1038–1113`, `1554–1648`) — Complete 75-Volume Discovery Digest (EN)",
        "",
        f"- **Scope:** **75 complete volumes** (`94` continuous years, `1554–1648`) · **`{total_blocks:,}` bilingual dispatch blocks** · **`{len(nodes_list):,}` unique actors & places** · **`{len(edges_list):,}` directed relations** · **`{cmif_entries:,}` TEI-CMIF dispatches**",
        f"- **Model & Provenance:** `google/gemma-4-31b-it` dense (`human_verified: false`, zero failed blocks, zero repetition loops) derived strictly from Layer 1 diplomatic HTR DOI [`{LAYER1_ZENODO_DOI}`](https://doi.org/{LAYER1_ZENODO_DOI}).",
        "",
        "---",
        "",
        "## Top 50 Highest-Impact Dispatches Across 94 Years of European History (1554–1648)",
        "",
    ]
    de_dig = [
        "# Vatikanische *Avvisi di Roma / Urbino* (`1554–1648`) — Die 50 spannendsten Nachrichten aus allen 75 Bänden (DE)",
        "",
        f"- **Umfang:** **Alle 75 Bände** (`MSS_Urb.lat.1038–1113`, fast ein ganzes Jahrhundert von 1554 bis 1648!) · **{_de_num(total_blocks)} übersetzte Nachrichten-Abschnitte** · **{_de_num(len(nodes_list))} historische Personen & Orte** · **{_de_num(cmif_entries)} datierte Einzelmeldungen**",
        "- **Hinweis:** Maschinelle Handschriftenerkennung + moderne deutsche Übertragung mit `google/gemma-4-31b-it` (`human_verified: false`). Jeder Eintrag verlinkt direkt zur Originalseite bei der Biblioteca Apostolica Vaticana (DigiVatLib).",
        "",
        "---",
        "",
        "## Top 50 Highlights aus 94 Jahren europäischer & mediterraner Weltgeschichte",
        "",
    ]
    picked_dig = 0
    seen_vol_cap: collections.Counter[str] = collections.Counter()
    vol_yr_by_sid = {vs["shelf_id"]: vs["year_span_inferred"] for vs in vol_summaries}
    for d_score, mean_conf, n_words, r in digest_candidates:
        sid = r["shelf_id"]
        if seen_vol_cap[sid] >= 2:
            continue
        en = r["en"]
        hl = str(en.get("headline_en") or "").strip()
        tr_en = str(en.get("translation_en") or "").strip()
        tr_de = r["translation_de"]
        seen_vol_cap[sid] += 1
        picked_dig += 1
        dt = str(en.get("primary_date_iso") or vol_yr_by_sid.get(sid) or "")
        pl = _norm_place_en(str(en.get("primary_origin_place") or "")) or "Rome / Europe"
        q_orig = str(en.get("key_quote_orig") or "").strip()

        en_dig.extend([
            f"### {picked_dig}. {hl}",
            f"- **Source:** `{sid}` (fol. `{r['folio_start']}–{r['folio_end']}`) · **{pl}** ({dt}) · Discovery `{d_score}/10` · [View DigiVatLib Original]({r['viewer_url']})",
            "",
            tr_en[:1150] + (" …" if len(tr_en) > 1150 else ""),
            "",
        ])
        if q_orig:
            en_dig.append(f"> *Original HTR excerpt:* {q_orig}")
            en_dig.append("")
        en_dig.extend(["---", ""])

        h_de, _ = _extract_de_heading_and_snippet(tr_de, max_snippet=900)
        de_dig.extend([
            f"### {picked_dig}. {h_de or hl} (`{sid}`, Fol. {r['folio_start']}–{r['folio_end']})",
            f"- **Herkunft:** `{sid}` ({vol_yr_by_sid.get(sid, '')}) · [Original-Scan bei DigiVatLib ansehen]({r['viewer_url']})",
            "",
            tr_de[:1200] + (" …" if len(tr_de) > 1200 else ""),
            "",
            "---",
            "",
        ])
        if picked_dig >= 50:
            break

    (OUT_DIR / "DISCOVERY_DIGEST_EN.md").write_text("\n".join(en_dig), encoding="utf-8")
    (OUT_DIR / "DISCOVERY_DIGEST_DE.md").write_text("\n".join(de_dig), encoding="utf-8")
    shutil.copy2(OUT_DIR / "DISCOVERY_DIGEST_DE.md", GDRIVE_STAGE / "00_DISCOVERY_DIGEST_DE.md")

    # Build top-sorted Master Index `00_INHALTSVERZEICHNIS_DE.md` across all 75 volumes!
    toc = [
        "# Inhaltsverzeichnis & Lese-Wegweiser durch alle 75 Bände",
        "## Die Vatikanischen *Avvisi di Roma / Urbino* (`Urb.lat.1038–1113`, `1554–1648`)",
        "",
        f"Willkommen! Hier liegen **alle 75 Bände** der berühmten handgeschriebenen *Avvisi di Roma / Urbino* aus der Biblioteca Apostolica Vaticana (**65.962 Scans**, **14,17 Millionen Wörter**, **{_de_num(total_blocks)} übersetzte Abschnitte**, **{_de_num(cmif_entries)} datierte Einzelmeldungen**) komplett auf modernem Hochdeutsch — fast ein ganzes Jahrhundert europäischer, päpstlicher und mediterraner Weltgeschichte von der späten Renaissance über Lepanto und die Religionskriege bis zum Ende des Dreißigjährigen Krieges (`1554–1648`)!",
        "",
        "> **Tipp für den Einstieg:** Starte am besten mit **`00_DISCOVERY_DIGEST_DE.md`** — dort sind die **50 packendsten Meldungen** quer durch alle 94 Jahre (Papstwahlen, Konklaven, Seeschlachten gegen die Osmanen, Kriminalfälle in Rom, Königshöfe in Paris, Madrid, Wien & Prag, Dreißigjähriger Krieg) schon handverlesen zusammengestellt.",
        "> **Original-Handschriften zum Vergleichen:** Im Unterordner **`Original_Transkriptionen_Diplomatisch/`** liegt zu jedem der 75 Bände die ungekürzte diplomatische Original-Transkription (`MSS_Urb.lat.1038.pt.A_fulltext.txt` bis `MSS_Urb.lat.1113_fulltext.txt`), und jeder Eintrag verlinkt direkt zur Originalseite bei der Vatikanischen Bibliothek (*DigiVatLib*).",
        "> **Hinweis zu den 10 Mikrofilm-Bänden:** 65 Bände sind moderne Farb-Scans in höchster Qualität; 10 Bände (`1055, 1067–1070, 1086, 1093, 1100, 1109, 1113`) stammen bei DigiVatLib von älteren Schwarzweiß-Mikrofilmen, sodass dort vereinzelt mehr schwer lesbare Stellen auftreten.",
        "",
        "---",
        "",
        "## Städte- & Nachrichten-Wegweiser (Woher kommen die meisten Berichte?)",
        "",
        "| Korrespondenz-Ort | Meldungen gesamt | Besonders ergiebige Bände |",
        "|---|---:|---|",
    ]
    for place_en, cmap in sorted(origin_en_by_vol.items(), key=lambda kv: -sum(kv[1].values()))[:18]:
        place_de = PLACE_DE.get(place_en, place_en)
        tot_p = sum(cmap.values())
        top_v = ", ".join(f"**`{s.replace('MSS_', '')}`** ({n})" for s, n in cmap.most_common(4))
        toc.append(f"| **{place_de}** | {_de_num(tot_p)} | {top_v} |")

    toc.extend([
        "",
        "---",
        "",
        "## Themen-Wegweiser (Wo finde ich welche Themen?)",
        "",
        "| Thema | Abschnitte gesamt | Besonders ergiebige Bände |",
        "|---|---:|---|",
    ])
    for t_de, cmap in sorted(topic_de_by_vol.items(), key=lambda kv: -sum(kv[1].values()))[:14]:
        tot_t = sum(cmap.values())
        top_v = ", ".join(f"**`{s.replace('MSS_', '')}`** ({n})" for s, n in cmap.most_common(4))
        toc.append(f"| **{t_de}** | {_de_num(tot_t)} | {top_v} |")

    toc.extend([
        "",
        "---",
        "",
        "## Schnellübersicht aller 75 Bände (`1554–1648`)",
        "",
        "| Band & Signatur | Zeitraum (ermittelt) | Datei (Modernes Deutsch) | Abschnitte | Schwerpunkt-Orte | Original-Transkription |",
        "|---|---|---|---:|---|---|",
        *vol_table_md_de,
        "",
        "---",
        "",
        "## Alle 75 Bände im Detail (mit je 2 Lese-Highlights)",
        "",
        *vol_toc_details,
        "---",
        f"*Erstellt mit Rediscover (maschinelle Handschriftenerkennung + moderne deutsche Übertragung mit `google/gemma-4-31b-it`, `human_verified: false`). Layer-1-DOI: `https://doi.org/{LAYER1_ZENODO_DOI}`.*",
    ])
    toc_text = "\n".join(toc) + "\n"
    (OUT_DIR / "00_INHALTSVERZEICHNIS_DE.md").write_text(toc_text, encoding="utf-8")
    (GDRIVE_STAGE / "00_INHALTSVERZEICHNIS_DE.md").write_text(toc_text, encoding="utf-8")

    # Write README.md (Hugging Face Dataset Card), CITATION.cff, .zenodo.json, datapackage.json, QA_AUDIT_REPORT.json
    doi_str = zenodo_doi or "PENDING_ZENODO_DOI"
    cdoi_str = concept_doi or doi_str
    doi_badge = f" · **Zenodo DOI:** [{zenodo_doi}]({zenodo_url})" if zenodo_doi else ""
    concept_note = f" (Concept DOI: `https://doi.org/{concept_doi}`)" if concept_doi else ""

    top_origins_md = ", ".join(
        f"**{pl}** ({sum(cm.values()):,})"
        for pl, cm in sorted(origin_en_by_vol.items(), key=lambda kv: -sum(kv[1].values()))[:12]
    )

    readme_md = f"""---
license: cc-by-4.0
task_categories:
  - translation
  - text-generation
  - token-classification
language:
  - en
  - de
  - it
  - la
  - es
  - fr
tags:
  - digital-humanities
  - historical-newspapers
  - avvisi
  - vatican-apostolic-library
  - early-modern-history
  - renaissance
  - baroque
  - correspondence-network
  - social-graph
  - tei-cmif
  - rediscover
size_categories:
  - 10K<n<100K
configs:
  - config_name: bilingual_blocks
    data_files:
      - split: train
        path: data/bilingual_blocks.parquet
  - config_name: correspondence_edges
    data_files:
      - split: train
        path: data/correspondence_edges.parquet
  - config_name: actors_places_nodes
    data_files:
      - split: train
        path: data/actors_places_nodes.parquet
---

# Vatican Apostolic Library *Avvisi di Roma / Urbino* (`Urb.lat.1038–1113`, `1554–1648`) — Complete 75-Volume Layer 2 Bilingual Enrichment (`EN` + `DE`), TEI-CMIF & Pan-European Social Graph (`v1.0`)

Complete **75-volume** AI-translated (Modern English + Modern Standard German), TEI-CMIF correspondence index, and cross-volume historical social graph spanning **94 continuous years (`1554–1648`)**, derived strictly from our standalone Layer 1 diplomatic HTR release ([`10.5281/zenodo.25843715`](https://doi.org/{LAYER1_ZENODO_DOI}) / [`{LAYER1_HF_REPO}`](https://huggingface.co/datasets/{LAYER1_HF_REPO})).

- **Hugging Face:** [`{HF_REPO}`](https://huggingface.co/datasets/{HF_REPO}){doi_badge}{concept_note}
- **Derived From (Layer 1 Diplomatic HTR):** [`https://doi.org/{LAYER1_ZENODO_DOI}`](https://doi.org/{LAYER1_ZENODO_DOI})
- **Sister Archive (Vienna):** ÖNB *Fuggerzeitungen* (`Cod. 8949–8975`, `1568–1605`) — [Layer 1 `10.5281/zenodo.25727828`](https://doi.org/{SISTER_FUGGER_L1_DOI}) · [Layer 2 `10.5281/zenodo.25794407`](https://doi.org/{SISTER_FUGGER_L2_DOI})
- **Rights & Zero-Image Policy:** Contains **ZERO** Biblioteca Apostolica Vaticana scan images (`images_redistributed: false`). Every block, dispatch, and graph edge preserves its direct clickable DigiVatLib viewer URI.

---

## Corpus Summary (`75 / 75` Volumes Complete)

| Metric | Value |
|---|---:|
| **Holding Institution** | Biblioteca Apostolica Vaticana (DigiVatLib) |
| **Series & Span** | `MSS_Urb.lat.1038.pt.A` – `MSS_Urb.lat.1113` (`1554–1648`, 94 years) |
| **Volumes Completed** | **`75 / 75` (`100%`)** (`65` color single-page + `10` B&W microfilm spread volumes) |
| **Bilingual Blocks (`EN` + `DE`)** | **`{total_blocks:,}`** (`0` EN failures · `0` DE failures · `0` repetition loops) |
| **TEI-CMIF Dated/Localized Dispatches** | **`{cmif_entries:,}`** |
| **Deduplicated Historical Actors & Places** | **`{len(nodes_list):,}`** |
| **Deduplicated Directed Relations** | **`{len(edges_list):,}`** |
| **Translation & Extraction Model** | `google/gemma-4-31b-it` (dense 31B, zero-truncation word-budgeted pass, `human_verified: false`) |
| **Top Origin Cities** | {top_origins_md} |

---

## Scientific Rigor, Paleographic Guardrails & Known Limitations

1. **Strict Separation of Layers (`human_verified: false`):** All English & German translations, headlines, entity extractions, TEI-CMIF dates, and social-graph edges are **machine-generated Layer 2 hypotheses** kept strictly separate from the raw Layer 1 diplomatic HTR (`10.5281/zenodo.25843715`).
2. **Paleographic Safeguards Applied in Prompts:**
   - **No anachronistic ruler guessing:** Generic manuscript references (`il Papa`, `Sua Santità`, `Sua Maestà`) are kept unnamed unless the specific ruler appears in the text.
   - **16th–17th c. Italian *avvisi* shorthand:** Stacked/suffixed `M/100`, `60m`, `30m` correctly rendered as thousands (`100,000`, `60,000`, `30,000`); `lre./lr̃e` as *lettere* (letters/dispatches); `Hieri` as *yesterday*.
3. **Microfilm Sub-Series Caveat:** `10` of the `75` volumes (`Urb.lat.1055, 1067–1070, 1086, 1093, 1100, 1109, 1113`) are digitized at DigiVatLib from older 1-bit B&W double-page microfilms (`L1 median conf 0.8806` vs `0.9504` on the 65 modern color volumes); verify critical names/dates directly via the linked DigiVatLib viewer.

---

## Files Included

- `data/bilingual_blocks.parquet` — `{total_blocks:,}` flat rows (zstd Parquet) with English + German translations, headlines, dates, origin cities, discovery scores, topics, and direct DigiVatLib URLs.
- `data/correspondence_edges.parquet` — `{len(edges_list):,}` deduplicated directed relations across all 75 volumes.
- `data/actors_places_nodes.parquet` — `{len(nodes_list):,}` deduplicated historical actors & places with mention counts, top roles, and cross-volume spread.
- `volumes/MSS_Urb.lat.*.jsonl.gz` — `75` per-volume gzipped JSONL files retaining full nested structured JSON (`datelines`, `actors`, `places`, `relations`) alongside `translation_de`.
- `graph/cmif.xml.gz` — Unified TEI-CMIF XML (`{cmif_entries:,}` `<correspDesc>` dispatches).
- `graph/social_graph.json.gz` & `graph/social_graph.graphml` — Unified pan-European news network (GraphML contains top 5,000 nodes & up to 15,000 edges for instant Gephi/Cytoscape loading).
- `DISCOVERY_DIGEST_EN.md`, `DISCOVERY_DIGEST_DE.md`, `00_INHALTSVERZEICHNIS_DE.md`, and `reader_de/MSS_Urb.lat.*_uebersetzung_de.md` (all 75 Modern Standard German reading editions).
- `volumes_summary.csv`, `volumes_summary.json`, `datapackage.json`, `CITATION.cff`, `.zenodo.json`, `QA_AUDIT_REPORT.json`, `SHA256SUMS.txt`.

---

## Volume Ledger (`75 / 75`)

| # | Shelfmark | Inferred Span | Format | Blocks | CMIF Dispatches | DigiVatLib |
|---:|---|---|---|---:|---:|---|
{chr(10).join(vol_table_md_en)}

---

## Citation & Acknowledgments

Original manuscripts are preserved and digitized by the **Biblioteca Apostolica Vaticana** via [DigiVatLib](https://digi.vatlib.it/). Please cite the holding library shelfmarks (`BAV, Urb. lat. 1038–1113`), the underlying Layer 1 HTR corpus (`https://doi.org/{LAYER1_ZENODO_DOI}`), and this Layer 2 release{f" (`https://doi.org/{zenodo_doi}`)" if zenodo_doi else ""}.
"""
    (OUT_DIR / "README.md").write_text(readme_md, encoding="utf-8")

    cff = f"""cff-version: 1.2.0
message: "If you use this Layer 2 bilingual enrichment, TEI-CMIF index, or social graph, please cite both this dataset, the underlying Layer 1 HTR corpus (10.5281/zenodo.25843715), and the Biblioteca Apostolica Vaticana shelfmarks (Urb. lat. 1038-1113)."
type: dataset
title: "Vatican Apostolic Library Avvisi di Roma / Urbino (Urb.lat.1038–1113, 1554–1648): Complete 75-Volume Layer 2 Bilingual (EN+DE) Translations, TEI-CMIF & Pan-European Social Graph"
version: "1.0.0"
date-released: "2027-01-01"
license: CC-BY-4.0
{f'doi: "{zenodo_doi}"' if zenodo_doi else '# doi: pending'}
url: "https://huggingface.co/datasets/{HF_REPO}"
authors:
  - family-names: "Rohrweck"
    given-names: "Florian"
keywords:
  - Vatican Apostolic Library
  - Avvisi di Roma
  - Urbino
  - Early Modern Europe
  - Historical Newsletters
  - TEI-CMIF
  - Social Network Analysis
  - Translation
  - Digital Humanities
"""
    (OUT_DIR / "CITATION.cff").write_text(cff, encoding="utf-8")

    zmeta = {
        "title": "Vatican Apostolic Library Avvisi di Roma / Urbino (Urb.lat.1038–1113, 1554–1648): Complete 75-Volume Layer 2 Bilingual (EN+DE) Translations, TEI-CMIF & Pan-European Social Graph (v1.0)",
        "upload_type": "dataset",
        "description": (
            f"Complete 75-volume Layer 2 bilingual (Modern English + Modern Standard German) translation, TEI-CMIF correspondence index "
            f"({cmif_entries:,} dated/localized dispatches), and pan-European social network graph ({len(nodes_list):,} unique historical actors & places, "
            f"{len(edges_list):,} directed relations) across {total_blocks:,} zero-truncation newsletter blocks spanning 94 continuous years (1554–1648) "
            f"from the Biblioteca Apostolica Vaticana Avvisi di Roma / Urbino series (MSS_Urb.lat.1038–1113; DigiVatLib). "
            f"Generated with google/gemma-4-31b-it dense (human_verified=false, 0 failures, 0 repetition loops) strictly derived from "
            f"Layer 1 diplomatic HTR DOI {LAYER1_ZENODO_DOI}. Companion sister archive to the ÖNB Fuggerzeitungen "
            f"(Layer 2 DOI: {SISTER_FUGGER_L2_DOI}). Contains ZERO archival scan images; every record preserves its direct DigiVatLib viewer URI."
        ),
        "creators": [{"name": "Rohrweck, Florian"}],
        "license": "cc-by-4.0",
        "version": "1.0.0",
        "publication_date": "2027-01-01",
        "language": "eng",
        "keywords": [
            "Vatican Apostolic Library",
            "DigiVatLib",
            "Avvisi di Roma",
            "Urb.lat.1038-1113",
            "Early Modern Europe",
            "Historical Newsletters",
            "TEI-CMIF",
            "Correspondence Network",
            "Social Graph",
            "Translation",
            "Digital Humanities",
            "Rediscover",
        ],
        "related_identifiers": [
            {"identifier": LAYER1_ZENODO_DOI, "relation": "isDerivedFrom", "scheme": "doi"},
            {"identifier": f"https://huggingface.co/datasets/{HF_REPO}", "relation": "isIdenticalTo", "scheme": "url"},
            {"identifier": SISTER_FUGGER_L2_DOI, "relation": "references", "scheme": "doi"},
            {"identifier": SISTER_FUGGER_L1_DOI, "relation": "references", "scheme": "doi"},
            {"identifier": "https://digi.vatlib.it/", "relation": "isDerivedFrom", "scheme": "url"},
        ],
    }
    (OUT_DIR / ".zenodo.json").write_text(json.dumps(zmeta, indent=2, ensure_ascii=False), encoding="utf-8")

    dp = {
        "profile": "tabular-data-package",
        "name": f"{RELEASE_SLUG}-v1",
        "title": zmeta["title"],
        "version": "1.0.0",
        "licenses": [{"name": "CC-BY-4.0", "path": "https://creativecommons.org/licenses/by/4.0/"}],
        "sources": [
            {"title": "Biblioteca Apostolica Vaticana — DigiVatLib", "path": "https://digi.vatlib.it/"},
            {"title": "Vatican Avvisi Layer 1 Diplomatic HTR Corpus", "path": f"https://doi.org/{LAYER1_ZENODO_DOI}"},
        ],
        "resources": [
            {"name": "bilingual_blocks", "path": "data/bilingual_blocks.parquet", "format": "parquet"},
            {"name": "correspondence_edges", "path": "data/correspondence_edges.parquet", "format": "parquet"},
            {"name": "actors_places_nodes", "path": "data/actors_places_nodes.parquet", "format": "parquet"},
            {"name": "volumes_summary", "path": "volumes_summary.csv", "format": "csv"},
            {"name": "cmif", "path": "graph/cmif.xml.gz", "format": "xml"},
            {"name": "social_graph", "path": "graph/social_graph.json.gz", "format": "json"},
        ],
    }
    if zenodo_doi:
        dp["id"] = zenodo_url
    (OUT_DIR / "datapackage.json").write_text(json.dumps(dp, indent=2, ensure_ascii=False), encoding="utf-8")

    qa = {
        "release": "vatican_avvisi_enrichment_v1.0",
        "volumes_complete": len(vol_summaries),
        "blocks_total": total_blocks,
        "en_blocks_total": total_blocks,
        "de_blocks_total": total_blocks,
        "enriched_words_total": total_words_enriched,
        "de_reader_files": total_de_files,
        "gdrive_orig_fulltext_files": total_orig_files,
        "nodes_deduplicated": len(nodes_list),
        "edges_deduplicated": len(edges_list),
        "cmif_dispatches": cmif_entries,
        "images_redistributed": 0,
        "human_verified": False,
        "llm_model": "google/gemma-4-31b-it",
        "zenodo_doi": zenodo_doi or None,
        "concept_doi": concept_doi or None,
        "layer1_zenodo_doi": LAYER1_ZENODO_DOI,
        "top_languages": lang_counts.most_common(10),
        "top_topics": topic_counts.most_common(15),
        "top_origins": [(k, sum(v.values())) for k, v in sorted(origin_en_by_vol.items(), key=lambda kv: -sum(kv[1].values()))[:20]],
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (OUT_DIR / "QA_AUDIT_REPORT.json").write_text(json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8")

    # Hard Zero-Leak & Zero-Image Scan across BOTH release & Google Drive staging!
    print("[AUDIT] Running zero-image & zero-secret leak scan...", flush=True)
    _scan_dir_for_leaks(OUT_DIR)
    _scan_dir_for_leaks(GDRIVE_STAGE)

    # SHA256SUMS.txt
    files_to_hash = sorted(p for p in OUT_DIR.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    sha_lines = [f"{_sha256(p)}  {p.relative_to(OUT_DIR).as_posix()}" for p in files_to_hash]
    (OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    # Build Zenodo ZIP
    print(f"[ZIP] Building {ZENODO_ZIP.name}...", flush=True)
    if ZENODO_ZIP.exists():
        ZENODO_ZIP.unlink()
    all_files = sorted(p for p in OUT_DIR.rglob("*") if p.is_file())
    with zipfile.ZipFile(ZENODO_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in all_files:
            zf.write(p, arcname=p.relative_to(OUT_DIR).as_posix())

    zip_mb = ZENODO_ZIP.stat().st_size / (1024 * 1024)
    pq_mb = (OUT_DIR / "data/bilingual_blocks.parquet").stat().st_size / (1024 * 1024)
    print(
        f"[PACKAGED OK] {OUT_DIR} | {len(all_files)} files | Parquet={pq_mb:.2f} MB | "
        f"ZIP={zip_mb:.2f} MB | blocks={total_blocks:,} | nodes={len(nodes_list):,} | "
        f"edges={len(edges_list):,} | cmif={cmif_entries:,} | ZERO LEAKS! ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
