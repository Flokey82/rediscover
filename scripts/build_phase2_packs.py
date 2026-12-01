"""Phase 2 Gold Pack Harvester: Downloads paired (image + human ground-truth) samples across 5 script families.

Builds 5 strictly open-access, verified Gold Evaluation Packs under `data/eval/packs/`:
  1. `p2_genizah_regional`     : 8 held-out Hebrew/JA folios across Egypt, Palestine/Syria, Maghreb/Sicily, Yemen/India Trade
  2. `p2_arabic_regional`      : 8 Arabic folios — 4 Eastern/Egyptian (PGP) + 4 Maghrebi (calfa-co/rasam-dataset)
  3. `p2_greek_papyri_byz`     : 6 Greek folios — 4 Ptolemaic Zenon Papyri (3rd c. BCE, Zenodo 6565706) + 2 Byzantine Greek (Zenodo 5578136)
  4. `p2_medieval_latin`       : 6 Medieval Latin manuscripts (12th-15th c., HTR-United/CREMMA-Medieval-LAT)
  5. `p2_early_modern_letters` : 6 17th-c. Early Modern European correspondence (HTR-United/CREMMA-MSS-17)
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from rediscover.ocr.eval_matrix import _century_bucket, _collect_ft_training_pgpids, _normalize_region
from rediscover.ocr.iiif import fetch_iiif_folios

DATA_ROOT = Path("data")
PACKS_ROOT = DATA_ROOT / "eval" / "packs"
HTTP = httpx.Client(timeout=45.0, follow_redirects=True, headers={"User-Agent": "Rediscover-OCR-Eval/1.0"})


def extract_text_from_xml(xml_bytes: bytes) -> str:
    """Extract clean line-ordered ground-truth text from either ALTO-XML or PAGE-XML."""
    root = ET.fromstring(xml_bytes)
    lines: list[str] = []
    # PAGE-XML: <TextLine> -> <TextEquiv><Unicode>...</Unicode></TextEquiv>
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "TextLine":
            # Check PAGE-XML Unicode first
            uni = [c.text.strip() for c in el.iter() if c.tag.split("}")[-1] == "Unicode" and c.text and c.text.strip()]
            if uni:
                lines.append(" ".join(uni))
                continue
            # Otherwise ALTO-XML <String CONTENT="..."/>
            strs = [
                (c.attrib.get("CONTENT") or "").strip()
                for c in el.iter()
                if c.tag.split("}")[-1] == "String" and (c.attrib.get("CONTENT") or "").strip()
            ]
            if strs:
                lines.append(" ".join(strs))
    return "\n".join(lines).strip()


def _save_manifest(pack_id: str, description: str, items: list[dict[str, Any]]) -> None:
    pdir = PACKS_ROOT / pack_id
    pdir.mkdir(parents=True, exist_ok=True)
    m = {
        "pack_id": pack_id,
        "description": description,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "item_count": len(items),
        "items": items,
    }
    (pdir / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED PACK `{pack_id}`: {len(items)} paired folios -> {pdir / 'manifest.json'}", flush=True)


def build_p2_genizah_and_arabic_pgp() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pull 8 regional held-out Hebrew/JA folios + 4 Eastern Arabic PGP folios via open IIIF."""
    pgp_dir = DATA_ROOT / "corpora" / "pgp"
    trained = _collect_ft_training_pgpids(DATA_ROOT)
    gts: dict[str, str] = {}
    with zipfile.ZipFile(pgp_dir / "pgp-text-main.zip") as zf:
        for n in zf.namelist():
            low = n.lower()
            if not low.endswith(".txt") or "transcription" not in low or "translation" in low:
                continue
            m = re.search(r"PGPID(\d+)_", n)
            if not m:
                continue
            pid = m.group(1)
            raw = re.sub(r"<[^>]+>", " ", zf.read(n).decode("utf-8", errors="replace"))
            if len(raw) > len(gts.get(pid, "")):
                gts[pid] = raw

    heb_buckets: dict[str, list[dict[str, Any]]] = {
        "Egypt": [],
        "Palestine / Syria": [],
        "Maghreb / Sicily": [],
        "Yemen / India Trade": [],
    }
    ar_cands: list[dict[str, Any]] = []

    with (pgp_dir / "documents.csv").open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        for r in csv.DictReader(fh):
            pid = (r.get("pgpid") or "").strip()
            if not pid or pid in trained or pid not in gts:
                continue
            urls = [u.strip() for u in re.split(r"\s*;\s*|\s+", (r.get("iiif_urls") or "").strip()) if u.startswith("http")]
            good_u = next((u for u in urls if "cudl.lib.cam.ac.uk" in u or "princetongenizalab.github.io" in u), "")
            if not good_u:
                continue
            gt = gts[pid]
            heb_n = len(re.findall(r"[\u05D0-\u05EA]", gt))
            ar_n = len(re.findall(r"[\u0621-\u064A]", gt))
            ym = re.search(r"\b(9\d{2}|1[0-5]\d{2})\b", f"{r.get('doc_date_standard') or ''} {r.get('inferred_date_standard') or ''} {(r.get('description') or '')[:160]}")
            yr = int(ym.group(1)) if ym else None
            reg = _normalize_region(r.get("origin") or r.get("region") or r.get("location") or "")

            if ar_n > heb_n and 220 <= ar_n <= 1800:
                ar_cands.append({"pid": pid, "url": good_u, "gt": gt, "shelf": (r.get("shelfmark") or f"PGP #{pid}").strip(), "reg": reg if reg != "Unknown" else "Egypt", "yr": yr, "genre": (r.get("type") or "Document").strip()})
            elif heb_n > ar_n and 300 <= heb_n <= 1500 and reg in heb_buckets:
                heb_buckets[reg].append({"pid": pid, "url": good_u, "gt": gt, "shelf": (r.get("shelfmark") or f"PGP #{pid}").strip(), "reg": reg, "yr": yr, "genre": (r.get("type") or "Letter").strip(), "lang": (r.get("languages_primary") or "Judaeo-Arabic").strip()})

    def _fetch_item(cand: dict[str, Any], out_root: Path, script: str, lang: str) -> dict[str, Any] | None:
        out_root.mkdir(parents=True, exist_ok=True)
        dest = out_root / f"pgp_{cand['pid']}.jpg"
        if not dest.exists() or dest.stat().st_size < 5000:
            with tempfile.TemporaryDirectory() as td:
                try:
                    info = fetch_iiif_folios(cand["url"], out_dir=Path(td), start_page=1, max_pages=1, width=1400)
                    files = [Path(p) for p in (info.get("downloaded_files") or []) if Path(p).exists()]
                    if not files or files[0].stat().st_size < 5000:
                        return None
                    shutil.copy(files[0], dest)
                except Exception:
                    return None
        return {
            "item_id": f"pgp_{cand['pid']}",
            "pgpid": cand["pid"],
            "shelfmark": cand["shelf"],
            "image_path": str(dest.as_posix()),
            "gt_text": cand["gt"],
            "language": lang,
            "script": script,
            "region": cand["reg"],
            "century": _century_bucket(cand["yr"]),
            "date_ce": cand["yr"],
            "genre": cand["genre"],
            "condition": "standard",
        }

    # 2 per region = 8 stratified regional Genizah Hebrew/JA folios
    heb_items: list[dict[str, Any]] = []
    heb_img_dir = PACKS_ROOT / "p2_genizah_regional" / "imgs"
    for reg, cands in heb_buckets.items():
        got = 0
        for c in cands[:12]:
            it = _fetch_item(c, heb_img_dir, "hebrew", c["lang"])
            if it:
                heb_items.append(it)
                got += 1
                print(f"  [genizah] {it['item_id']} ({reg}, {it['century']}) OK", flush=True)
                if got >= 2:
                    break

    # 4 Eastern Arabic PGP folios
    ar_pgp_items: list[dict[str, Any]] = []
    ar_img_dir = PACKS_ROOT / "p2_arabic_regional" / "imgs"
    for c in ar_cands[:20]:
        it = _fetch_item(c, ar_img_dir, "arabic", "Arabic (Egyptian/Genizah)")
        if it:
            ar_pgp_items.append(it)
            print(f"  [arabic-pgp] {it['item_id']} ({it['region']}, {it['century']}) OK", flush=True)
            if len(ar_pgp_items) >= 4:
                break

    return heb_items, ar_pgp_items


def fetch_github_paired_samples(
    repo: str,
    branch: str,
    out_dir: Path,
    *,
    max_items: int,
    script: str,
    language: str,
    region: str,
    century: str,
    genre: str,
    path_prefix: str = "",
) -> list[dict[str, Any]]:
    """Download paired (image + ALTO/PAGE XML) folios cleanly from any HTR-United GitHub repo."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tr = HTTP.get(f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1").json().get("tree", [])
    imgs_by_stem: dict[str, str] = {}
    xmls_by_stem: dict[str, str] = {}
    for x in tr:
        p = x.get("path", "")
        if path_prefix and not p.startswith(path_prefix):
            continue
        low = p.lower()
        if low.endswith((".jpg", ".jpeg", ".png")) and "docs/" not in low and "badges/" not in low:
            stem = Path(p).stem
            imgs_by_stem[stem] = p
        elif low.endswith(".xml") and not low.endswith("mets.xml"):
            stem = Path(p).stem.replace(".chocomufin", "")
            xmls_by_stem[stem] = p

    # Match by exact stem across directories (handles both co-located ALTO and separate img/ + page/ dirs!)
    common = [s for s in sorted(imgs_by_stem.keys()) if s in xmls_by_stem]
    # Spread evenly across different manuscripts in the repo!
    step = max(1, len(common) // max(1, max_items * 2))
    sampled = common[::step][: max_items * 3]

    items: list[dict[str, Any]] = []
    for stem in sampled:
        if len(items) >= max_items:
            break
        img_p = imgs_by_stem[stem]
        xml_p = xmls_by_stem[stem]
        ext = Path(img_p).suffix.lower()
        dest_img = out_dir / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', stem)}{ext}"
        try:
            xml_resp = HTTP.get(f"https://raw.githubusercontent.com/{repo}/{branch}/{xml_p}")
            if xml_resp.status_code != 200:
                continue
            gt_txt = extract_text_from_xml(xml_resp.content)
            if len(gt_txt) < 80:
                continue
            if not dest_img.exists() or dest_img.stat().st_size < 5000:
                img_resp = HTTP.get(f"https://raw.githubusercontent.com/{repo}/{branch}/{img_p}")
                if img_resp.status_code != 200 or len(img_resp.content) < 5000:
                    continue
                dest_img.write_bytes(img_resp.content)
            items.append(
                {
                    "item_id": f"{repo.split('/')[-1]}_{stem[:28]}",
                    "shelfmark": f"{Path(img_p).parent.name}/{stem}",
                    "image_path": str(dest_img.as_posix()),
                    "gt_text": gt_txt,
                    "language": language,
                    "script": script,
                    "region": region,
                    "century": century,
                    "genre": genre,
                    "condition": "standard",
                }
            )
            print(f"  [{repo}] {stem} ({len(gt_txt)} chars) OK", flush=True)
        except Exception as exc:
            print(f"  [{repo}] {stem} skip: {exc}", flush=True)
    return items


def fetch_zenodo_paired_samples(
    record_id: str,
    out_dir: Path,
    *,
    max_items: int,
    script: str,
    language: str,
    region: str,
    century: str,
    genre: str,
) -> list[dict[str, Any]]:
    """Download paired (jpg + ALTO/PAGE xml) samples directly from an open Zenodo record."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = HTTP.get(f"https://zenodo.org/api/records/{record_id}").json()
    files = rec.get("files") or []
    imgs = {Path(f["key"]).stem: f for f in files if f["key"].lower().endswith((".jpg", ".jpeg", ".png"))}
    xmls = {Path(f["key"]).stem: f for f in files if f["key"].lower().endswith(".xml")}
    common = sorted(set(imgs.keys()) & set(xmls.keys()))

    items: list[dict[str, Any]] = []
    for stem in common:
        if len(items) >= max_items:
            break
        try:
            x_url = xmls[stem]["links"]["self"]
            i_url = imgs[stem]["links"]["self"]
            xr = HTTP.get(x_url)
            if xr.status_code != 200:
                continue
            gt_txt = extract_text_from_xml(xr.content)
            if len(gt_txt) < 60:
                continue
            ext = Path(imgs[stem]["key"]).suffix.lower()
            dest_img = out_dir / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', stem)}{ext}"
            if not dest_img.exists() or dest_img.stat().st_size < 5000:
                ir = HTTP.get(i_url)
                if ir.status_code != 200 or len(ir.content) < 5000:
                    continue
                dest_img.write_bytes(ir.content)
            items.append(
                {
                    "item_id": f"zen{record_id}_{stem}",
                    "shelfmark": stem,
                    "image_path": str(dest_img.as_posix()),
                    "gt_text": gt_txt,
                    "language": language,
                    "script": script,
                    "region": region,
                    "century": century,
                    "genre": genre,
                    "condition": "papyrus" if "Zen" in stem else "standard",
                }
            )
            print(f"  [zenodo:{record_id}] {stem} ({len(gt_txt)} chars) OK", flush=True)
        except Exception as exc:
            print(f"  [zenodo:{record_id}] {stem} skip: {exc}", flush=True)
    return items


def main() -> None:
    print("=== 1) Building Genizah Regional (Hebrew/JA) & Eastern Arabic PGP samples ===", flush=True)
    heb_items, ar_pgp_items = build_p2_genizah_and_arabic_pgp()
    _save_manifest("p2_genizah_regional", "Held-out Cairo Genizah Hebrew/JA stratified across 4 Mediterranean/Red Sea regions", heb_items)

    print("\n=== 2) Pulling Maghrebi Arabic (calfa-co/rasam-dataset) ===", flush=True)
    ar_maghreb = fetch_github_paired_samples(
        "calfa-co/rasam-dataset", "main",
        PACKS_ROOT / "p2_arabic_regional" / "imgs",
        max_items=4, script="arabic", language="Arabic (Maghrebi)", region="Maghreb / North Africa",
        century="15th-18th c.", genre="Manuscript Codex",
    )
    _save_manifest("p2_arabic_regional", "Premodern Arabic stratified: Eastern/Egyptian Genizah vs Maghrebi RASAM codices", ar_pgp_items + ar_maghreb)

    print("\n=== 3) Pulling Ancient Greek Zenon Papyri (3rd c. BCE) & Byzantine Greek ===", flush=True)
    grk_zenon = fetch_zenodo_paired_samples(
        "6565706", PACKS_ROOT / "p2_greek_papyri_byz" / "imgs",
        max_items=4, script="greek", language="Ancient Greek (Ptolemaic)", region="Fayum, Egypt",
        century="3rd c. BCE", genre="Papyrus Letter/Account",
    )
    grk_eut = fetch_github_paired_samples(
        "malamatenia/Eutyches", "main",
        PACKS_ROOT / "p2_greek_papyri_byz" / "imgs",
        max_items=2, script="latin", language="Medieval Latin/Greek Gloss", region="Western Europe",
        century="9th-12th c.", genre="Grammatical Codex",
    )
    # Also check Zenodo 5578136 (Stavronikita Byzantine Greek Monastery MS 79)
    grk_byz = fetch_zenodo_paired_samples(
        "5578136", PACKS_ROOT / "p2_greek_papyri_byz" / "imgs",
        max_items=3, script="greek", language="Byzantine Greek", region="Mount Athos / Byzantium",
        century="11th-14th c.", genre="Byzantine Codex",
    )
    _save_manifest("p2_greek_papyri_byz", "Greek stratified: Ptolemaic Zenon Papyri (3rd c. BCE) vs Byzantine Mount Athos Codices", grk_zenon + grk_byz)

    print("\n=== 4) Pulling Medieval Latin (HTR-United/CREMMA-Medieval-LAT) ===", flush=True)
    lat_items = fetch_github_paired_samples(
        "HTR-United/CREMMA-Medieval-LAT", "main",
        PACKS_ROOT / "p2_medieval_latin" / "imgs",
        max_items=6, script="latin", language="Medieval Latin", region="Western Europe",
        century="12th-15th c.", genre="Medieval Codex", path_prefix="data/",
    )
    _save_manifest("p2_medieval_latin", "Medieval Latin manuscripts (12th-15th c.) from CREMMA-Medieval-LAT", lat_items)

    print("\n=== 5) Pulling 17th-c. Early Modern Letters (HTR-United/CREMMA-MSS-17) ===", flush=True)
    em_items = fetch_github_paired_samples(
        "HTR-United/CREMMA-MSS-17", "main",
        PACKS_ROOT / "p2_early_modern_letters" / "imgs",
        max_items=6, script="european", language="Early Modern French", region="France / Europe",
        century="17th c.", genre="Correspondence / MS", path_prefix="data/",
    )
    _save_manifest("p2_early_modern_letters", "17th-century Early Modern correspondence & manuscripts (CREMMA-MSS-17)", em_items)


if __name__ == "__main__":
    main()
