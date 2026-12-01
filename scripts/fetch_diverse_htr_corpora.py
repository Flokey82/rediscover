"""Fetch diverse, open-license, dual-use HTR ground-truth corpora (Images + Human Transcriptions).

Downloads verified PAGE-XML, ALTO-XML, and Parquet datasets across Byzantine/Renaissance Greek,
Medieval Latin (Carolingian & 2-col Gothic), Early Modern European (English/French/German-Latin),
Syriac, and Maghrebi Arabic into `data/corpora_htr/<dataset_id>/`.

Every dataset gets a verified `manifest.json` with explicit `has_transcription`, `transcription_format`,
`license`, `source_url`, `paired_pages`, `transcribed_lines`, and zero-leakage eval exclusion counts,
plus a master `data/corpora_htr/CATALOG.json` usable by both the Script Router and Kraken/VLM fine-tunes.

Usage:
  python scripts/fetch_diverse_htr_corpora.py
  python scripts/fetch_diverse_htr_corpora.py --only greek_eparchos_16c latin_onb_3891_13c
  python scripts/fetch_diverse_htr_corpora.py --skip syriac_onb_syr1
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

USER_AGENT = "Rediscover-HTR-Research/1.0"

# Curated open-access dual-use HTR datasets (all verified open licenses, high diversity)
CORPORA_SPECS: list[dict[str, Any]] = [
    # --- BYZANTINE & POST-BYZANTINE / RENAISSANCE GREEK ---
    {
        "id": "greek_eparchos_16c",
        "kind": "zenodo",
        "record_id": 4095301,
        "title": "EPARCHOS — 16th-c. Renaissance Greek Manuscripts",
        "script": "greek",
        "route_bucket": "greek_byzantine",
        "language": "Ancient/Renaissance Greek",
        "region": "eastern_med_byz",
        "century": 15.5,
        "license": "CC-BY-4.0",
        "source_url": "https://zenodo.org/records/4095301",
    },
    {
        "id": "greek_stavronikita_14c",
        "kind": "zenodo",
        "record_id": 5595669,
        "title": "Stavronikita Monastery Collection No. 53 (14th-c. Byzantine Greek)",
        "script": "greek",
        "route_bucket": "greek_byzantine",
        "language": "Byzantine Greek",
        "region": "eastern_med_byz",
        "century": 13.5,
        "license": "CC-BY-4.0",
        "source_url": "https://zenodo.org/records/5595669",
    },
    {
        "id": "greek_stavronikita_15c",
        "kind": "zenodo",
        "record_id": 5578251,
        "title": "Stavronikita Monastery Collection No. 114 (15th-c. Byzantine Greek)",
        "script": "greek",
        "route_bucket": "greek_byzantine",
        "language": "Byzantine Greek",
        "region": "eastern_med_byz",
        "century": 14.5,
        "license": "CC-BY-4.0",
        "source_url": "https://zenodo.org/records/5578251",
    },
    {
        "id": "greek_vat2228_phil130",
        "kind": "zenodo",
        "record_id": 22850225,
        "title": "Medieval Greek HTR & TLD Ground Truth (Vat. gr. 2228 & Phil. gr. 130, 14th c.)",
        "script": "greek",
        "route_bucket": "greek_byzantine",
        "language": "Byzantine Greek",
        "region": "eastern_med_byz",
        "century": 14.0,
        "license": "CC-BY-SA-4.0",
        "source_url": "https://zenodo.org/records/22850225",
    },
    {
        "id": "greek_hpgtr_barocci",
        "kind": "github_zip",
        "repo": "vivianpl/HPGTR",
        "branch": "main",
        "title": "HPGTR — Bodleian Library Barocci Greek Codices (10th–16th c., ALTO-XML)",
        "script": "greek",
        "route_bucket": "greek_byzantine",
        "language": "Byzantine & Post-Byzantine Greek",
        "region": "eastern_med_byz",
        "century": 13.0,
        "license": "CC-BY-NC-SA-3.0",
        "source_url": "https://github.com/vivianpl/HPGTR",
    },
    # --- MEDIEVAL LATIN FULL-PAGE (CAROLINGIAN + 2-COL GOTHIC) ---
    {
        "id": "latin_paris_bible_gothic",
        "kind": "github_zip",
        "repo": "parisbible/ground_truth",
        "branch": "main",
        "title": "Paris Bible Project — 13th–14th c. 2-Column Gothic Latin Bibles",
        "script": "latin",
        "route_bucket": "latin_medieval",
        "language": "Medieval Latin",
        "region": "western_europe",
        "century": 13.0,
        "license": "CC-BY-4.0",
        "source_url": "https://github.com/parisbible/ground_truth",
    },
    {
        "id": "latin_onb_3891_13c",
        "kind": "zenodo",
        "record_id": 7467249,
        "title": "ÖNB Cod. 3891 — 13th-c. Medieval Latin Ground Truth",
        "script": "latin",
        "route_bucket": "latin_medieval",
        "language": "Medieval Latin",
        "region": "western_europe",
        "century": 12.5,
        "license": "CC-BY-4.0",
        "source_url": "https://zenodo.org/records/7467249",
    },
    {
        "id": "latin_onb_2160_9c_carol",
        "kind": "zenodo",
        "record_id": 7467027,
        "title": "Wien ÖNB Cod. 2160 — 9th-c. Carolingian Minuscule Latin Ground Truth",
        "script": "latin",
        "route_bucket": "latin_medieval",
        "language": "Medieval Latin",
        "region": "western_europe",
        "century": 9.0,
        "license": "CC-BY-4.0",
        "source_url": "https://zenodo.org/records/7467027",
    },
    {
        "id": "latin_transcriboquest_2025",
        "kind": "zenodo",
        "record_id": 17062009,
        "title": "TranscriboQuest 2025 — Diverse Medieval Latin Manuscripts (9th–15th c.)",
        "script": "latin",
        "route_bucket": "latin_medieval",
        "language": "Medieval Latin",
        "region": "western_europe",
        "century": 13.0,
        "license": "CC-BY-NC-SA-4.0",
        "source_url": "https://zenodo.org/records/17062009",
    },
    # --- EARLY MODERN EUROPEAN (MIXED LATIN/GERMAN, HUMANIST, ENGLISH/FRENCH/SPANISH/ITALIAN) ---
    {
        "id": "em_bullinger_lat_deu_16c",
        "kind": "github_zip",
        "repo": "pstroe/bullinger-htr",
        "branch": "main",
        "title": "Bullinger HTR — 16th-c. Mixed Latin & Early New High German Correspondence",
        "script": "latin",
        "route_bucket": "german_kanzlei",
        "language": "Latin / Early New High German (Mixed)",
        "region": "german_swiss",
        "century": 15.5,
        "license": "CC-BY-SA-4.0",
        "source_url": "https://github.com/pstroe/bullinger-htr",
    },
    {
        "id": "em_gwalther_16c_humanist",
        "kind": "zenodo",
        "record_id": 4780947,
        "title": "Gwalther Handwriting GT — 16th-c. Humanist Latin Correspondence",
        "script": "latin",
        "route_bucket": "european_early_modern",
        "language": "Renaissance Latin",
        "region": "german_swiss",
        "century": 15.6,
        "license": "CC-BY-4.0",
        "source_url": "https://zenodo.org/records/4780947",
    },
    {
        "id": "em_catmus_modern_multilang",
        "kind": "hf_catmus_modern",
        "repo": "CATMuS/modern",
        "max_shards_per_lang": 3,
        "max_shard_mb": 22.0,
        "title": "CATMuS/modern — Stratified 16th–19th c. Handwritten English/French/Spanish/Italian/German",
        "script": "latin",
        "route_bucket": "european_early_modern",
        "language": "English / French / Spanish / Italian / German",
        "region": "western_europe",
        "century": 18.0,
        "license": "CC-BY-4.0",
        "source_url": "https://huggingface.co/datasets/CATMuS/modern",
    },
    # --- SYRIAC (BRAND-NEW SCRIPT FAMILY FOR ROUTER + FUTURE KRAKEN FINE-TUNE!) ---
    {
        "id": "syriac_onb_syr1",
        "kind": "zenodo",
        "record_id": 14714089,
        "title": "HTR Winter School 2024 — Syriac ÖNB Cod. Syr. 1 (1545 CE, PAGE-XML + Images)",
        "script": "syriac",
        "route_bucket": "syriac_codex",
        "language": "Classical Syriac",
        "region": "egypt_levant",
        "century": 15.5,
        "license": "CC-BY-4.0",
        "source_url": "https://zenodo.org/records/14714089",
    },
    # --- ARABIC MAGHREBI (APACHE-2.0 EXTRA UNSEEN RASAM-2 SHARDS) ---
    {
        "id": "arabic_rasam2_extra",
        "kind": "hf_files",
        "repo": "calfa-ai/RASAM-2",
        "files": [
            "data/validation-00000-of-00001.parquet",
            "data/test-00000-of-00001.parquet",
        ],
        "title": "RASAM-2 (Validation + Test Parquet) — Arabic Maghrebi Manuscripts",
        "script": "arabic",
        "route_bucket": "arabic_maghrebi",
        "language": "Arabic (Maghrebi)",
        "region": "maghreb",
        "century": 18.0,
        "license": "Apache-2.0",
        "source_url": "https://huggingface.co/datasets/calfa-ai/RASAM-2",
    },
    # --- WAVE 2 EXPANSION: SYRIAC ESTRANGELO, MEDIEVAL HEBREW, 10TH/16TH C. GREEK, 16TH C. GERMAN, ITALIAN, ENGLISH ---
    {
        "id": "syriac_stmarks_36_12c",
        "kind": "zenodo",
        "record_id": 18157525,
        "title": "HTR Winter School 2025 — Syriac Estrangelo MS Jerusalem Saint Mark's Monastery 36 (12th–14th c., PAGE/ALTO + Images)",
        "script": "syriac",
        "route_bucket": "syriac_codex",
        "language": "Classical Syriac (Estrangelo)",
        "region": "egypt_levant",
        "century": 12.5,
        "license": "CC-BY-4.0",
        "source_url": "https://zenodo.org/records/18157525",
    },
    {
        "id": "hebrew_biblia_med",
        "kind": "zenodo",
        "record_id": 5167263,
        "title": "BiblIA — Medieval Hebrew Manuscripts Ground Truth (11th–15th c., BnF/Vatican Ashkenazi/Sephardi/Italian/Oriental)",
        "script": "hebrew",
        "route_bucket": "hebrew_genizah",
        "language": "Medieval Hebrew",
        "region": "egypt_levant",
        "century": 13.0,
        "license": "CC-BY-NC-SA-4.0",
        "source_url": "https://zenodo.org/records/5167263",
    },
    {
        "id": "greek_palatine_anthology_10c",
        "kind": "url_zip",
        "url": "https://gitlab.huma-num.fr/ecrinum/anthologia/htr_cpgr23/-/archive/master/htr_cpgr23-master.zip",
        "title": "Palatine Anthology (HTR_CPgr23) — 10th-c. Byzantine Greek Minuscule Ground Truth",
        "script": "greek",
        "route_bucket": "greek_byzantine",
        "language": "Byzantine Greek (10th c.)",
        "region": "eastern_med_byz",
        "century": 9.5,
        "license": "CC-BY-4.0",
        "source_url": "https://gitlab.huma-num.fr/ecrinum/anthologia/htr_cpgr23",
    },
    {
        "id": "greek_stavronikita_79_16c",
        "kind": "zenodo",
        "record_id": 5578136,
        "title": "Stavronikita Monastery Collection No. 79 (16th-c. Post-Byzantine Greek)",
        "script": "greek",
        "route_bucket": "greek_byzantine",
        "language": "Post-Byzantine Greek",
        "region": "eastern_med_byz",
        "century": 15.5,
        "license": "CC-BY-4.0",
        "source_url": "https://zenodo.org/records/5578136",
    },
    {
        "id": "german_stabs_ratsbuch_16c",
        "kind": "zenodo",
        "record_id": 5153263,
        "title": "StABS Ratsbuch O 10 (1563–1569) — 16th-c. Basel Early New High German Kanzleischrift Ground Truth",
        "script": "latin",
        "route_bucket": "german_kanzlei",
        "language": "Early New High German",
        "region": "german_swiss",
        "century": 15.6,
        "license": "CC-BY-NC-SA-4.0",
        "source_url": "https://zenodo.org/records/5153263",
    },
    {
        "id": "italian_htromance_med",
        "kind": "github_zip",
        "repo": "HTRomance-Project/medieval-italian",
        "branch": "main",
        "title": "HTRomance — Medieval Italian & Venetian Manuscripts Ground Truth (12th–15th c.)",
        "script": "latin",
        "route_bucket": "latin_medieval",
        "language": "Medieval Italian / Venetian",
        "region": "western_europe",
        "century": 13.5,
        "license": "CC-BY-4.0",
        "source_url": "https://github.com/HTRomance-Project/medieval-italian",
    },
    {
        "id": "em_italian_episearch_18c",
        "kind": "github_zip",
        "repo": "vedph/episearch-htr",
        "branch": "main",
        "title": "EpiSearch HTR — Early Modern Italian Correspondence (1705–1709)",
        "script": "latin",
        "route_bucket": "european_early_modern",
        "language": "Early Modern Italian",
        "region": "western_europe",
        "century": 17.1,
        "license": "CC-BY-SA-4.0",
        "source_url": "https://github.com/vedph/episearch-htr",
    },
    {
        "id": "em_english_sloane_17c",
        "kind": "github_zip",
        "repo": "sloanelab-org/HTR-Model",
        "branch": "main",
        "title": "The Sloane Lab HTR Ground Truth — Early Modern English Manuscripts (1680–1750)",
        "script": "latin",
        "route_bucket": "european_early_modern",
        "language": "Early Modern English",
        "region": "western_europe",
        "century": 17.2,
        "license": "CC-BY-NC-SA-4.0",
        "source_url": "https://github.com/sloanelab-org/HTR-Model",
    },
]


def _collect_eval_stems(data_root: Path) -> set[str]:
    stems: set[str] = set()
    pdir = data_root / "eval" / "packs"
    if pdir.exists():
        for mp in pdir.glob("*/manifest.json"):
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                for it in m.get("items") or []:
                    if it.get("image_path"):
                        stems.add(Path(str(it["image_path"])).stem.lower())
                    if it.get("item_id"):
                        stems.add(str(it["item_id"]).strip().lower())
            except Exception:
                continue
    return stems


def _download_file(client: httpx.Client, url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with client.stream("GET", url) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                if chunk:
                    fh.write(chunk)
    tmp.replace(dest)
    return dest


def _safe_extract_zip(zip_path: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            # Guard against zip-slip, macOS AppleDouble junk, and overly long Windows paths
            parts = [p for p in Path(info.filename).parts if p not in ("", ".", "..")]
            if not parts or "__MACOSX" in parts or parts[-1].startswith("._"):
                continue
            rel = Path(*parts)
            target = out_dir / rel
            if len(str(target)) > 240:
                target = out_dir / f"{abs(hash(info.filename)) % 100000}_{rel.name}"
            if target.exists() and target.stat().st_size == info.file_size:
                count += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                dst.write(src.read())
            count += 1
    return count


def _count_xml_transcriptions(xml_path: Path) -> tuple[str, int]:
    """Return `(format_kind, nonempty_line_count)` for a PAGE-XML or ALTO-XML file."""
    try:
        raw = xml_path.read_text(encoding="utf-8", errors="replace")
        root = ET.fromstring(raw)
    except Exception:
        return "invalid", 0
    tag_l = root.tag.lower()
    if "alto" in tag_l:
        lines = 0
        for tl in root.iter():
            if tl.tag.endswith("TextLine"):
                ws = [st.attrib.get("CONTENT", "") for st in tl.iter() if st.tag.endswith("String")]
                if any(w.strip() for w in ws):
                    lines += 1
        return "alto_xml", lines
    if "pcgts" in tag_l or "page" in tag_l:
        lines = 0
        for el in root.iter():
            if el.tag.endswith("Unicode") and el.text and el.text.strip():
                lines += 1
        return "page_xml", lines
    return "other_xml", 0


def _audit_extracted_corpus(corpus_dir: Path, eval_stems: set[str]) -> dict[str, Any]:
    """Scan extracted files to verify images, XML/parquet transcriptions, and zero-leakage overlaps."""
    img_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    imgs: list[Path] = []
    xmls: list[Path] = []
    parquets: list[Path] = []
    txts: list[Path] = []

    for p in corpus_dir.rglob("*"):
        if not p.is_file() or p.name in {"manifest.json"}:
            continue
        suf = p.suffix.lower()
        if suf in img_exts:
            imgs.append(p)
        elif suf == ".xml":
            xmls.append(p)
        elif suf == ".parquet":
            parquets.append(p)
        elif suf == ".txt" and p.name.lower() not in {"license.txt", "readme.txt"}:
            txts.append(p)

    # Also unpack any nested alto.zip / page.zip / images.zip automatically!
    nested_zips = [p for p in corpus_dir.rglob("*.zip") if p.parent != corpus_dir / "archives"]
    for nz in nested_zips:
        if nz.stat().st_size > 1024:
            sub = nz.parent / f"_unpacked_{nz.stem}"
            if not sub.exists():
                try:
                    _safe_extract_zip(nz, sub)
                except Exception:
                    pass
    if nested_zips:
        imgs = [p for p in corpus_dir.rglob("*") if p.is_file() and p.suffix.lower() in img_exts]
        xmls = [p for p in corpus_dir.rglob("*.xml") if p.is_file()]

    xml_formats: dict[str, int] = {}
    xml_lines = 0
    xml_with_text = 0
    xml_stems: set[str] = set()
    for xp in xmls:
        fmt, n_ln = _count_xml_transcriptions(xp)
        xml_formats[fmt] = xml_formats.get(fmt, 0) + 1
        if n_ln > 0:
            xml_with_text += 1
            xml_lines += n_ln
            xml_stems.add(xp.stem.lower())

    parquet_rows = 0
    parquet_has_text = False
    if parquets:
        import pyarrow.parquet as pq

        for pp in parquets:
            try:
                pf = pq.ParquetFile(pp)
                cols = {c.lower() for c in pf.schema_arrow.names}
                if any(c in cols for c in ("text", "transcription", "label", "pagexml", "xml", "gt")):
                    parquet_has_text = True
                parquet_rows += int(pf.metadata.num_rows)
            except Exception:
                continue

    img_stems = {p.stem.lower() for p in imgs}
    paired_by_stem = len(img_stems & xml_stems)
    overlap_eval = len((img_stems | xml_stems) & eval_stems)

    has_transcription = bool(xml_lines > 0 or (parquet_has_text and parquet_rows > 0) or len(txts) > 0)
    if xml_lines > 0:
        dom_fmt = max(xml_formats.items(), key=lambda kv: kv[1])[0]
    elif parquet_has_text and parquet_rows > 0:
        dom_fmt = "line_parquet"
    elif txts:
        dom_fmt = "plain_text"
    else:
        dom_fmt = "none"

    return {
        "has_transcription": has_transcription,
        "transcription_format": dom_fmt,
        "n_images": len(imgs),
        "n_xml_files": len(xmls),
        "n_xml_with_text": xml_with_text,
        "n_paired_by_stem": paired_by_stem,
        "n_transcribed_lines": int(xml_lines if xml_lines > 0 else (parquet_rows if parquet_has_text else 0)),
        "n_parquets": len(parquets),
        "parquet_rows": parquet_rows,
        "eval_overlap_stems": overlap_eval,
    }


def fetch_one_corpus(
    client: httpx.Client,
    spec: dict[str, Any],
    base_dir: Path,
    eval_stems: set[str],
) -> dict[str, Any]:
    cid = spec["id"]
    cdir = base_dir / cid
    arch_dir = cdir / "archives"
    raw_dir = cdir / "extracted"
    cdir.mkdir(parents=True, exist_ok=True)
    arch_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    downloaded_files: list[str] = []
    kind = spec["kind"]

    if kind == "zenodo":
        zid = spec["record_id"]
        rec = client.get(f"https://zenodo.org/api/records/{zid}").json()
        for f in rec.get("files") or []:
            key = str(f["key"])
            if key.lower().endswith((".pdf",)):
                continue
            dl_url = f["links"]["self"]
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(key).name)
            dest = arch_dir / safe_name
            print(f"  [{cid}] Downloading {key} ({f['size']/1e6:.1f} MB)...", flush=True)
            _download_file(client, dl_url, dest)
            downloaded_files.append(str(dest))
            if dest.suffix.lower() == ".zip":
                _safe_extract_zip(dest, raw_dir / dest.stem)

    elif kind == "github_zip":
        repo = spec["repo"]
        br = spec.get("branch", "main")
        url = f"https://github.com/{repo}/archive/refs/heads/{br}.zip"
        dest = arch_dir / f"{cid}.zip"
        print(f"  [{cid}] Downloading GitHub archive {repo}@{br}...", flush=True)
        _download_file(client, url, dest)
        downloaded_files.append(str(dest))
        _safe_extract_zip(dest, raw_dir)

    elif kind == "url_zip":
        url = spec["url"]
        dest = arch_dir / f"{cid}.zip"
        print(f"  [{cid}] Downloading archive {url}...", flush=True)
        _download_file(client, url, dest)
        downloaded_files.append(str(dest))
        _safe_extract_zip(dest, raw_dir)

    elif kind == "hf_files":
        repo = spec["repo"]
        for rel in spec["files"]:
            enc = "/".join(urllib.parse.quote(s) for s in rel.split("/"))
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{enc}"
            dest = raw_dir / Path(rel).name
            print(f"  [{cid}] Downloading HF {repo}/{rel}...", flush=True)
            _download_file(client, url, dest)
            downloaded_files.append(str(dest))

    elif kind == "hf_catmus_modern":
        repo = spec["repo"]
        tree = client.get(f"https://huggingface.co/api/datasets/{repo}/tree/main/data/train").json()
        max_per = int(spec.get("max_shards_per_lang", 3))
        max_mb = float(spec.get("max_shard_mb", 22.0))
        picked_per_lang: dict[str, int] = {}
        target_langs = ("eng", "fra", "spa", "ita", "deu")
        for item in tree:
            p = str(item.get("path") or "")
            sz_mb = float(item.get("size") or 0) / 1e6
            if not p.endswith(".parquet") or "T<handwritten>" not in p or sz_mb < 0.2 or sz_mb > max_mb:
                continue
            m_lang = re.search(r"L<([a-z]+)>", p)
            m_cent = re.search(r"C<(\d+)>", p)
            if not m_lang:
                continue
            lg = m_lang.group(1)
            cent = int(m_cent.group(1)) if m_cent else 19
            if lg not in target_langs or cent > 19:
                continue
            if picked_per_lang.get(lg, 0) >= max_per:
                continue
            picked_per_lang[lg] = picked_per_lang.get(lg, 0) + 1
            enc = "/".join(urllib.parse.quote(s) for s in p.split("/"))
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{enc}"
            safe_fn = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(p).name)
            dest = raw_dir / safe_fn
            print(f"  [{cid}] Downloading HF {lg} C{cent} ({sz_mb:.1f} MB)...", flush=True)
            _download_file(client, url, dest)
            downloaded_files.append(str(dest))

    audit = _audit_extracted_corpus(raw_dir, eval_stems)
    manifest = {
        "id": cid,
        "title": spec["title"],
        "script": spec["script"],
        "route_bucket": spec["route_bucket"],
        "language": spec["language"],
        "region": spec["region"],
        "century": spec["century"],
        "license": spec["license"],
        "source_url": spec["source_url"],
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "extracted_dir": str(raw_dir),
        "downloaded_files": downloaded_files,
        **audit,
    }
    (cdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"  [{cid}] DONE in {manifest['elapsed_sec']}s | "
        f"has_gt={manifest['has_transcription']} ({manifest['transcription_format']}) | "
        f"imgs={manifest['n_images']} xml_gt={manifest['n_xml_with_text']} lines={manifest['n_transcribed_lines']} "
        f"eval_overlap={manifest['eval_overlap_stems']}",
        flush=True,
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch diverse open transcribed HTR corpora into data/corpora_htr/.")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of corpus IDs to fetch")
    ap.add_argument("--skip", nargs="*", default=[], help="Optional corpus IDs to skip")
    args = ap.parse_args()

    base_dir = args.data_root / "corpora_htr"
    base_dir.mkdir(parents=True, exist_ok=True)
    eval_stems = _collect_eval_stems(args.data_root)

    skip_set = set(args.skip or [])
    only_set = set(args.only) if args.only else None

    specs = [
        s
        for s in CORPORA_SPECS
        if (only_set is None or s["id"] in only_set) and s["id"] not in skip_set
    ]

    catalog_entries: list[dict[str, Any]] = []
    with httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(connect=25.0, read=240.0, write=30.0, pool=30.0),
        headers={"User-Agent": USER_AGENT},
    ) as client:
        for spec in specs:
            try:
                mf = fetch_one_corpus(client, spec, base_dir, eval_stems)
                catalog_entries.append(mf)
            except Exception as exc:
                print(f"  [{spec['id']}] ERROR: {exc}", flush=True)
                catalog_entries.append({"id": spec["id"], "error": str(exc), "has_transcription": False})

    # Merge with any previously fetched manifests in data/corpora_htr/*/manifest.json
    by_id: dict[str, dict[str, Any]] = {}
    for mp in sorted(base_dir.glob("*/manifest.json")):
        try:
            d = json.loads(mp.read_text(encoding="utf-8"))
            by_id[d["id"]] = d
        except Exception:
            continue
    for e in catalog_entries:
        if "error" not in e:
            by_id[e["id"]] = e

    master = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "total_corpora": len(by_id),
        "total_with_transcription": sum(1 for v in by_id.values() if v.get("has_transcription")),
        "total_images": sum(int(v.get("n_images", 0)) for v in by_id.values()),
        "total_transcribed_lines": sum(int(v.get("n_transcribed_lines", 0)) for v in by_id.values()),
        "corpora": list(by_id.values()),
    }
    (base_dir / "CATALOG.json").write_text(json.dumps(master, ensure_ascii=False, indent=2), encoding="utf-8")

    # Also write a crisp human/agent-readable README.md
    lines_md = [
        "# Rediscover Dual-Use HTR Ground-Truth Vault (`data/corpora_htr/`)",
        "",
        f"Updated: `{master['updated_at']}` | Corpora: **`{master['total_corpora']}`** (`{master['total_with_transcription']}` with verified human transcriptions) | Total Images: **`{master['total_images']:,}`** | Total Transcribed Lines/Rows: **`{master['total_transcribed_lines']:,}`**",
        "",
        "| Dataset ID | Script / Route | Language & Era | Has Transcription? | Format | Images | Transcribed Lines | License |",
        "|---|---|---|---|---|---:|---:|---|",
    ]
    for v in master["corpora"]:
        gt_flag = "✅ YES" if v.get("has_transcription") else "❌ NO (image-only)"
        lines_md.append(
            f"| `{v['id']}` | `{v['script']}` / `{v['route_bucket']}` | {v['language']} ({v['century']} c.) | {gt_flag} | `{v['transcription_format']}` | {v.get('n_images',0):,} | {v.get('n_transcribed_lines',0):,} | `{v['license']}` |"
        )
    (base_dir / "README.md").write_text("\n".join(lines_md) + "\n", encoding="utf-8")
    print(
        f"\n[CATALOG] Saved {base_dir / 'CATALOG.json'} | "
        f"{master['total_with_transcription']}/{master['total_corpora']} transcribed | "
        f"{master['total_images']:,} images | {master['total_transcribed_lines']:,} lines!",
        flush=True,
    )


if __name__ == "__main__":
    main()
