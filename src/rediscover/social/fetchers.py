"""Open Primary-Source Letter Archive Fetchers & Parsers for Rediscover Social.

Supports:
  1. `cairo_genizah_letters` — Instant local ingestion from Princeton Geniza Project
     (`data/corpora/pgp/documents.csv` + `pgp-text-main.zip`: real Judaeo-Arabic transcriptions
     + scholarly English translations + origin/destination + dates + tags!).
  2. `vindolanda_tablets` (`t.vindol`, ~90–120 CE Roman Britain Latin frontier letters)
  3. `zenon_archive` (`p.cair.zen`, ~260–240 BCE Ptolemaic Egypt Greek estate letters)
  4. `oxyrhynchus_letters` (`p.oxy`, 1st c. BCE – 6th c. CE Greco-Roman Egyptian town letters)
     (2–4 pulled cleanly via git sparse-checkout from official `papyri/idp.data` EpiDoc XML!)
"""

from __future__ import annotations

import csv
import html as _html
import json
import re
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from rediscover.social.store import SocialStore


PGP_YEAR_RE = re.compile(r"\b(9\d{2}|1[0-5]\d{2})\b")
TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}

ORACC_ARCHIVES: dict[str, dict[str, Any]] = {
    "assyrian_spy_reports_saa05": {
        "label": "Assyrian Spy Reports — Sargon II's Northern Frontier (SAA 5, ~715 BCE)",
        "project": "saao/saa05",
        "zip_name": "saao-saa05.zip",
        "language": "Akkadian (Neo-Assyrian)",
        "default_place": "Nineveh / Urartian Frontier",
        "default_recipient": "Sargon II (King of Assyria)",
        "default_date_ce": -715,
        "date_display": "~715 BCE (Sargon II)",
    },
    "assyrian_informants_saa16": {
        "label": "Assyrian Palace Informants & Conspiracies — Esarhaddon (SAA 16, ~672 BCE)",
        "project": "saao/saa16",
        "zip_name": "saao-saa16.zip",
        "language": "Akkadian (Neo-Assyrian)",
        "default_place": "Nineveh",
        "default_recipient": "Esarhaddon (King of Assyria)",
        "default_date_ce": -672,
        "date_display": "~672 BCE (Esarhaddon)",
    },
    "assyrian_palace_scholars_saa10": {
        "label": "Assyrian Palace Astrologers & Court Scholars Intrigue (SAA 10, ~670 BCE)",
        "project": "saao/saa10",
        "zip_name": "saao-saa10.zip",
        "language": "Akkadian (Neo-Assyrian)",
        "default_place": "Nineveh",
        "default_recipient": "Esarhaddon / Ashurbanipal",
        "default_date_ce": -670,
        "date_display": "~670 BCE (Esarhaddon / Ashurbanipal)",
    },
    "assyrian_state_intel_saa01": {
        "label": "Assyrian Royal Intelligence & Syrian Frontier (SAA 1, ~715 BCE)",
        "project": "saao/saa01",
        "zip_name": "saao-saa01.zip",
        "language": "Akkadian (Neo-Assyrian)",
        "default_place": "Nimrud (Kalhu)",
        "default_recipient": "Sargon II (King of Assyria)",
        "default_date_ce": -715,
        "date_display": "~715 BCE (Sargon II)",
    },
    "amarna_diplomatic_letters": {
        "label": "Amarna Letters — Bronze Age Palace & Vassal Diplomacy (EA, ~1350 BCE)",
        "project": "aemw/amarna",
        "zip_name": "aemw-amarna.zip",
        "language": "Akkadian (Middle Babylonian)",
        "default_place": "Amarna (Akhetaten)",
        "default_recipient": "Pharaoh (Amenhotep III / Akhenaten)",
        "default_date_ce": -1350,
        "date_display": "~1350 BCE (Amarna Age)",
    },
}

EPIDOC_ARCHIVES: dict[str, dict[str, Any]] = {
    "vindolanda_tablets": {
        "label": "Vindolanda Tablets (Roman Britain, ~90–120 CE)",
        "series": "t.vindol",
        "language": "latin",
        "default_place": "Vindolanda (Hadrian's Wall)",
        "default_date_ce": 100,
    },
    "zenon_archive": {
        "label": "Zenon Archive (Ptolemaic Egypt, ~260–240 BCE)",
        "series": "p.cair.zen",
        "language": "greek",
        "default_place": "Philadelphia (Fayum, Egypt)",
        "default_date_ce": -250,
    },
    "oxyrhynchus_letters": {
        "label": "Oxyrhynchus Papyri (Greco-Roman Egypt)",
        "series": "p.oxy",
        "language": "greek",
        "default_place": "Oxyrhynchus (Egypt)",
        "default_date_ce": 150,
    },
}


def _parse_year(raw: str) -> int | None:
    if not raw:
        return None
    m = PGP_YEAR_RE.search(raw)
    if m:
        return int(m.group(1))
    m2 = re.search(r"-?\d{2,4}", raw)
    if m2:
        try:
            y = int(m2.group(0))
            if -3000 <= y <= 1900:
                return y
        except ValueError:
            pass
    return None


def _strip_xml_text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    parts: list[str] = []
    for txt in elem.itertext():
        t = txt.strip()
        if t:
            parts.append(t)
    joined = " ".join(parts)
    return re.sub(r"\s+", " ", joined).strip()


def ingest_genizah_personal_letters(
    store: SocialStore,
    pgp_dir: Path | str = Path("data/corpora/pgp"),
    max_letters: int = 150,
    prefer_translated: bool = True,
    topic_filter: str = "",
    require_text: bool = True,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Ingest real personal, family, communal & merchant letters from local Princeton Geniza Project cache.

    Set `max_letters <= 0` to ingest ALL matching letters (e.g. all 1,090 translated + 2,783 transcribed = 3,873).
    """
    pdir = Path(pgp_dir)
    csv_path = pdir / "documents.csv"
    zip_path = pdir / "pgp-text-main.zip"
    if not csv_path.exists():
        raise FileNotFoundError(f"PGP documents.csv not found at {csv_path}")

    existing_ids: set[str] = set()
    if skip_existing:
        with store._lock:
            existing_ids = {
                str(r[0])
                for r in store.conn.execute(
                    "SELECT letter_id FROM letters WHERE archive = 'cairo_genizah_letters'"
                ).fetchall()
            }

    # Index available .txt transcriptions & translations inside pgp-text-main.zip by PGPID
    transcriptions: dict[str, list[str]] = {}
    translations: dict[str, list[str]] = {}
    zf: zipfile.ZipFile | None = None
    if zip_path.exists():
        zf = zipfile.ZipFile(zip_path, "r")
        for name in zf.namelist():
            if not name.endswith(".txt"):
                continue
            m = re.search(r"PGPID(\d+)_", name)
            if not m:
                continue
            pid = m.group(1)
            low = name.lower()
            if "translation" in low:
                translations.setdefault(pid, []).append(name)
            elif "transcription" in low:
                transcriptions.setdefault(pid, []).append(name)

    candidates: list[tuple[int, dict[str, str]]] = []
    tf = topic_filter.strip().lower()
    try:
        with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                dtype = (row.get("type") or "").strip().lower()
                if "letter" not in dtype:
                    continue
                pid = (row.get("pgpid") or "").strip()
                if not pid:
                    continue
                if skip_existing and f"pgp:{pid}" in existing_ids:
                    continue
                desc = (row.get("description") or "").strip()
                tags = (row.get("tags") or "").strip()
                has_tr = pid in translations
                has_tx = pid in transcriptions
                if require_text:
                    if not has_tr and not has_tx:
                        continue
                elif not has_tr and not has_tx and len(desc) < 80:
                    continue
                if tf and tf not in desc.lower() and tf not in tags.lower():
                    continue
                # Score rich personal/social/dispute/family/merchant letters highest!
                score = 0
                if has_tr:
                    score += 50 if prefer_translated else 15
                if has_tx:
                    score += 15
                if len(desc) >= 120:
                    score += 10
                low_all = (desc + " " + tags).lower()
                for kw in ("personal", "family", "wife", "brother", "mother", "father", "marriage", "divorce", "conflict", "dispute", "complaint", "excommunication", "debt", "rumor", "scandal", "nahray", "merchant", "trade", "business", "apology", "warning"):
                    if kw in low_all:
                        score += 6
                if row.get("origin") or row.get("destination"):
                    score += 4
                candidates.append((score, row))

        candidates.sort(key=lambda x: (-x[0], int(x[1].get("pgpid") or 0)))
        chosen = candidates if max_letters <= 0 else candidates[:max_letters]

        ingested = 0
        with_translations = 0
        with_transcriptions_only = 0
        for _, row in chosen:
            pid = (row.get("pgpid") or "").strip()
            raw_txt = ""
            eng_txt = ""
            if zf is not None:
                if pid in transcriptions:
                    try:
                        raw_txt = zf.read(transcriptions[pid][0]).decode("utf-8", errors="replace").strip()
                    except Exception:
                        pass
                if pid in translations:
                    try:
                        eng_txt = zf.read(translations[pid][0]).decode("utf-8", errors="replace").strip()
                    except Exception:
                        pass
            desc = (row.get("description") or "").strip()
            if eng_txt:
                with_translations += 1
            elif raw_txt:
                with_transcriptions_only += 1
            date_disp = (row.get("doc_date_standard") or row.get("inferred_date_display") or row.get("inferred_date_standard") or "").strip()
            date_ce = _parse_year(row.get("doc_date_standard") or row.get("inferred_date_standard") or date_disp)
            shelf = (row.get("shelfmark") or f"PGPID {pid}").strip()
            origin = (row.get("origin") or "").strip()
            dest = (row.get("destination") or "").strip()
            tags_list = [t.strip() for t in (row.get("tags") or "").split(",") if t.strip()]
            store.upsert_letter(
                {
                    "letter_id": f"pgp:{pid}",
                    "archive": "cairo_genizah_letters",
                    "language": (row.get("languages_primary") or "Judaeo-Arabic").strip(),
                    "title": f"{shelf} (PGP #{pid})",
                    "sender_raw": "",
                    "recipient_raw": "",
                    "origin_place": origin,
                    "dest_place": dest,
                    "date_ce": date_ce,
                    "date_display": date_disp or (f"{date_ce} CE" if date_ce else "11th–12th c. CE"),
                    "raw_text": raw_txt[:8000],
                    "english_text": eng_txt[:8000],
                    "english_summary": desc[:420] if desc else "",
                    "topics": tags_list[:8],
                    "source_url": (row.get("url") or f"https://geniza.princeton.edu/documents/{pid}/").strip(),
                    "metadata": {
                        "pgpid": pid,
                        "shelfmark": shelf,
                        "description": desc,
                        "iiif_urls": (row.get("iiif_urls") or "").strip(),
                        "tags": tags_list,
                    },
                }
            )
            ingested += 1
    finally:
        if zf is not None:
            zf.close()

    return {
        "archive": "cairo_genizah_letters",
        "ingested": ingested,
        "with_english_translation": with_translations,
        "with_transcription_only": with_transcriptions_only,
        "total_letter_candidates": len(candidates),
    }


def fetch_and_ingest_epidoc_archive(
    store: SocialStore,
    archive_key: str,
    repo_dir: Path | str = Path("data/corpora/papyri_letters_repo"),
    max_letters: int = 120,
) -> dict[str, Any]:
    """Sparse-checkout and ingest Vindolanda (`t.vindol`), Zenon (`p.cair.zen`), or Oxyrhynchus (`p.oxy`) letters from `papyri/idp.data`."""
    spec = EPIDOC_ARCHIVES.get(archive_key)
    if not spec:
        raise ValueError(f"Unknown EpiDoc archive '{archive_key}'. Choose from: {list(EPIDOC_ARCHIVES)}")
    series = spec["series"]
    rdir = Path(repo_dir)
    series_dir = rdir / "DDB_EpiDoc_XML" / series

    if not series_dir.exists() or not any(series_dir.rglob("*.xml")):
        rdir.parent.mkdir(parents=True, exist_ok=True)
        if not (rdir / ".git").exists():
            subprocess.run(
                [
                    "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                    "https://github.com/papyri/idp.data.git", str(rdir),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=240,
            )
        subprocess.run(
            ["git", "-C", str(rdir), "sparse-checkout", "add", f"DDB_EpiDoc_XML/{series}"],
            check=True,
            capture_output=True,
            text=True,
            timeout=240,
        )

    xml_files = sorted(series_dir.rglob("*.xml"))
    ingested = 0
    scanned = 0
    for xf in xml_files:
        if ingested >= max_letters:
            break
        scanned += 1
        try:
            root = ET.parse(xf).getroot()
        except Exception:
            continue
        ed_div = root.find(".//tei:div[@type='edition']", TEI_NS)
        raw_txt = _strip_xml_text(ed_div)
        if len(raw_txt) < 55:
            continue
        # For Oxyrhynchus (`p.oxy`), prefer private letters (greeting formula χαίρειν / χαιρειν!)
        if archive_key == "oxyrhynchus_letters":
            if "χαίρ" not in raw_txt.lower() and "χαιρ" not in raw_txt.lower():
                continue

        tr_div = root.find(".//tei:div[@type='translation']", TEI_NS)
        eng_txt = _strip_xml_text(tr_div)
        title_el = root.find(".//tei:titleStmt/tei:title", TEI_NS)
        title = _strip_xml_text(title_el) or xf.stem
        hgv_el = root.find(".//tei:publicationStmt/tei:idno[@type='ddb-hybrid']", TEI_NS)
        ddb_id = _strip_xml_text(hgv_el) or xf.stem
        tm_el = root.find(".//tei:publicationStmt/tei:idno[@type='TM']", TEI_NS)
        tm_id = _strip_xml_text(tm_el)

        store.upsert_letter(
            {
                "letter_id": f"{series}:{xf.stem}",
                "archive": archive_key,
                "language": spec["language"],
                "title": title,
                "origin_place": spec["default_place"],
                "date_ce": spec["default_date_ce"],
                "date_display": f"{abs(spec['default_date_ce'])} {'BCE' if spec['default_date_ce'] < 0 else 'CE'} (approx.)",
                "raw_text": raw_txt[:8000],
                "english_text": eng_txt[:8000],
                "source_url": f"https://papyri.info/ddbdp/{ddb_id}" if ddb_id else "",
                "metadata": {"ddb_hybrid": ddb_id, "tm": tm_id, "file": xf.name},
            }
        )
        ingested += 1

    return {
        "archive": archive_key,
        "series": series,
        "scanned_xml": scanned,
        "ingested": ingested,
    }


_ORACC_TR_P_RE = re.compile(r'<p\s+class="tr"[^>]*>(.*?)</p>', re.DOTALL | re.IGNORECASE)
_ORACC_TR_LABEL_RE = re.compile(r'<span\s+class="xtr-label"[^>]*>.*?</span>', re.DOTALL | re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _parse_oracc_html_translation(page_html: str) -> str:
    """Extract clean scholarly English prose translation from an Oracc `/html` page."""
    if not page_html:
        return ""
    paras: list[str] = []
    for m in _ORACC_TR_P_RE.finditer(page_html):
        chunk = _ORACC_TR_LABEL_RE.sub("", m.group(1))
        chunk = _HTML_TAG_RE.sub(" ", chunk)
        chunk = _html.unescape(chunk)
        chunk = re.sub(r"\s+", " ", chunk).strip()
        chunk = re.sub(r"\s+([,.;:!?])", r"\1", chunk)
        if chunk:
            paras.append(chunk)
    return "\n".join(paras).strip()


def fetch_oracc_english_translation(
    project: str,
    text_id: str,
    oracc_dir: Path | str = Path("data/corpora/oracc"),
    timeout: int = 18,
) -> str:
    """Fetch & locally cache official Oracc scholarly English translation for a tablet via `curl.exe`."""
    slug = project.replace("/", "-")
    cdir = Path(oracc_dir) / "translations" / slug
    cdir.mkdir(parents=True, exist_ok=True)
    cache_file = cdir / f"{text_id}.txt"
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8", errors="replace").strip()

    url = f"https://oracc.museum.upenn.edu/{project}/{text_id}/html"
    try:
        proc = subprocess.run(
            ["curl.exe", "-fsSL", "--max-time", str(timeout), url],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout + 5,
        )
        if proc.returncode != 0 or not proc.stdout:
            return ""
        eng = _parse_oracc_html_translation(proc.stdout)
        if eng:
            cache_file.write_text(eng, encoding="utf-8")
        return eng
    except Exception:
        return ""


def _extract_oracc_cdl_lines(corpus_json: dict[str, Any]) -> tuple[str, str, int]:
    """Walk Oracc `corpusjson` CDL tree to produce (akkadian_lines, interlinear_gloss_lines, word_count)."""
    raw_lines: list[str] = []
    gloss_lines: list[str] = []
    cur_raw: list[str] = []
    cur_gloss: list[str] = []
    word_count = 0

    def _flush() -> None:
        if cur_raw:
            raw_lines.append(" ".join(cur_raw))
            cur_raw.clear()
        if cur_gloss:
            gloss_lines.append(" ".join(cur_gloss))
            cur_gloss.clear()

    def _walk(node: Any) -> None:
        nonlocal word_count
        if isinstance(node, dict):
            ntype = node.get("node")
            if ntype == "d" and node.get("type") in {"line-start", "surface"}:
                _flush()
                return
            if ntype == "l" and isinstance(node.get("f"), dict):
                f = node["f"]
                form = str(f.get("form") or "").strip()
                norm = str(f.get("norm") or f.get("cf") or form).strip()
                gw = str(f.get("gw") or "").strip()
                pos = str(f.get("pos") or "").strip()
                if form and form != "x":
                    cur_raw.append(form)
                    word_count += 1
                    if pos in {"PN", "GN", "RN", "DN", "EN"}:
                        cur_gloss.append(f"{norm}[{pos}]")
                    elif gw and gw != "1":
                        cur_gloss.append(f"{norm}({gw})")
                    else:
                        cur_gloss.append(norm)
                elif form == "x":
                    cur_raw.append("[...]")
                    cur_gloss.append("[...]")
                return
            for child in node.get("cdl") or []:
                _walk(child)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(corpus_json.get("cdl") or [])
    _flush()
    return "\n".join(raw_lines), "\n".join(gloss_lines), word_count


def fetch_and_ingest_oracc_archive(
    store: SocialStore,
    archive_key: str,
    oracc_dir: Path | str = Path("data/corpora/oracc"),
    max_letters: int = 0,
    fetch_english_limit: int = 40,
    workers: int = 6,
) -> dict[str, Any]:
    """Download (if needed) & ingest Oracc SAAo Neo-Assyrian spy/palace letters or Amarna letters.

    - Reads `catalogue.json` + `corpusjson/*.json` from `data/corpora/oracc/{zip_name}`.
    - Optionally fetches & caches official scholarly English translations from Oracc HTML for up to
      `fetch_english_limit` top-scored letters (0 = skip live HTML fetch, -1 = fetch all!).
    """
    spec = ORACC_ARCHIVES.get(archive_key)
    if not spec:
        raise ValueError(f"Unknown Oracc archive '{archive_key}'. Choose from: {list(ORACC_ARCHIVES)}")

    odir = Path(oracc_dir)
    odir.mkdir(parents=True, exist_ok=True)
    zip_path = odir / spec["zip_name"]
    project = spec["project"]

    if not zip_path.exists() or zip_path.stat().st_size < 10_000:
        url = f"https://oracc.museum.upenn.edu/json/{spec['zip_name']}"
        subprocess.run(
            ["curl.exe", "-fsSL", "-o", str(zip_path), url],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )

    candidates: list[tuple[int, str, dict[str, Any], str, str, int]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        cat_candidates = [n for n in names if n.endswith("catalogue.json")]
        if not cat_candidates:
            raise RuntimeError(f"catalogue.json not found in {zip_path}")
        cat = json.loads(zf.read(cat_candidates[0]).decode("utf-8", errors="replace"))
        members = cat.get("members") or {}
        cj_map: dict[str, str] = {}
        for n in names:
            if "/corpusjson/" in n and n.endswith(".json"):
                tid = Path(n).stem
                cj_map[tid] = n

        for tid, meta in members.items():
            if tid not in cj_map:
                continue
            try:
                cj = json.loads(zf.read(cj_map[tid]).decode("utf-8", errors="replace"))
            except Exception:
                continue
            raw_txt, gloss_txt, wc = _extract_oracc_cdl_lines(cj)
            if wc < 12:
                continue
            title = str(meta.get("title") or "").strip()
            if title.lower() in {"(no title)", "no title", "fragment"}:
                title = ""
            # Score richer, better-preserved intrigue/intelligence/diplomatic letters first!
            score = min(80, wc)
            if title:
                score += 20
            if meta.get("ancient_author"):
                score += 12
            low_t = (title + " " + str(meta.get("ch_name") or "") + " " + str(meta.get("subgenre") or "")).lower()
            for kw in ("spy", "urart", "rebel", "conspir", "enemy", "troop", "attack", "prisoner", "inform", "denounc", "report", "king", "gold", "traitor", "treason", "eclipse", "omen", "scholar", "plot", "escape", "fugitive", "arrest"):
                if kw in low_t:
                    score += 10
            candidates.append((score, tid, meta, raw_txt, gloss_txt, wc))

    candidates.sort(key=lambda x: (-x[0], x[1]))
    chosen = candidates if max_letters <= 0 else candidates[:max_letters]

    # Fetch scholarly English translations in parallel for top N chosen letters (respecting local cache!)
    eng_by_tid: dict[str, str] = {}
    slug = project.replace("/", "-")
    tr_dir = odir / "translations" / slug
    to_fetch: list[str] = []
    for idx, (_, tid, *_rest) in enumerate(chosen):
        cf = tr_dir / f"{tid}.txt"
        if cf.exists():
            eng_by_tid[tid] = cf.read_text(encoding="utf-8", errors="replace").strip()
        elif fetch_english_limit < 0 or len(to_fetch) < fetch_english_limit:
            to_fetch.append(tid)

    if to_fetch:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, 8))) as pool:
            futs = {pool.submit(fetch_oracc_english_translation, project, tid, odir): tid for tid in to_fetch}
            for fut in as_completed(futs):
                tid = futs[fut]
                try:
                    txt = fut.result()
                    if txt:
                        eng_by_tid[tid] = txt
                except Exception:
                    pass

    ingested = 0
    with_eng = 0
    for _, tid, meta, raw_txt, gloss_txt, wc in chosen:
        desig = str(meta.get("designation") or tid).strip()
        sub_title = str(meta.get("title") or "").strip()
        if sub_title.lower() in {"(no title)", "no title"}:
            sub_title = ""
        full_title = f"{desig} · {sub_title}" if (sub_title and sub_title.lower() != desig.lower()) else desig
        sender = str(meta.get("ancient_author") or "").strip()
        recip = str(meta.get("ancient_recipient") or meta.get("recipient") or spec["default_recipient"]).strip()
        prov = str(meta.get("provenience") or spec["default_place"]).strip()
        eng_txt = eng_by_tid.get(tid, "")
        if eng_txt:
            with_eng += 1
        ch_name = str(meta.get("ch_name") or "").strip()
        subgenre = str(meta.get("subgenre") or meta.get("genre") or "").strip()
        topics = [t for t in [subgenre, ch_name] if t][:6]
        # Store Akkadian + Oracc word glosses inside raw_text so even untranslated tablets are rich for Lemonade!
        combined_raw = raw_txt[:4200] + ("\n\n[Oracc Glosses]\n" + gloss_txt[:3600] if gloss_txt else "")
        desc_bits = [b for b in [sub_title, f"Chapter: {ch_name}" if ch_name else "", f"Sender: {sender}" if sender else "", f"From: {prov}" if prov else ""] if b]

        store.upsert_letter(
            {
                "letter_id": f"{slug}:{tid}",
                "archive": archive_key,
                "language": spec["language"],
                "title": full_title,
                "sender_raw": sender,
                "recipient_raw": recip,
                "origin_place": prov,
                "dest_place": spec["default_place"],
                "date_ce": spec["default_date_ce"],
                "date_display": str(meta.get("date_of_origin") or meta.get("date") or spec["date_display"]).strip(),
                "raw_text": combined_raw[:8000],
                "english_text": eng_txt[:8000],
                "english_summary": " · ".join(desc_bits)[:360],
                "topics": topics,
                "source_url": f"https://oracc.museum.upenn.edu/{project}/{tid}",
                "metadata": {
                    "oracc_project": project,
                    "oracc_id": tid,
                    "designation": desig,
                    "primary_publication": str(meta.get("primary_publication") or ""),
                    "word_count": wc,
                    "description": " · ".join(desc_bits),
                },
            }
        )
        ingested += 1

    return {
        "archive": archive_key,
        "project": project,
        "ingested": ingested,
        "with_english_translation": with_eng,
        "total_candidates": len(candidates),
    }
