"""Build five N=20 hygiene-audited, leak-free Gold Eval Packs across all 5 core script families.

Packs created under `data/eval/packs/`:
  1. `gold20_genizah_hebrew`   : 20 single-folio CUDL/Figgy Hebrew/JA scans (recto >= 90% Hebrew, no joins, zero FT overlap)
  2. `gold20_arabic_regional`  : 20 pure-Arabic folios (10 Egyptian Genizah rectos + 10 distinct Maghrebi BULAC RASAM codices)
  3. `gold20_medieval_latin`   : 20 Medieval Latin folios spread across CREMMA-Medieval-LAT manuscripts
  4. `gold20_early_modern`     : 20 17th-c. Early Modern folios spread across CREMMA-MSS-17 authors/hands
  5. `gold20_greek_byz_pap`    : 4 Ptolemaic Zenon Papyri (3rd c. BCE) + up to 16 Medieval/Byzantine Greek folios (Zenodo 22850225)
"""
from __future__ import annotations

import csv
import io
import json
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from rediscover.ocr.eval_matrix import (
    _century_bucket,
    _collect_ft_training_pgpids,
    _normalize_region,
    audit_item_hygiene,
    extract_recto_portion,
)
from rediscover.ocr.iiif import fetch_iiif_folios

DATA_ROOT = Path("data")
PACKS_ROOT = DATA_ROOT / "eval" / "packs"
HTTP = httpx.Client(timeout=45.0, follow_redirects=True, headers={"User-Agent": "Rediscover-Gold20/1.0"})


def extract_xml_text(xml_bytes: bytes) -> str:
    root = ET.fromstring(xml_bytes)
    lines: list[str] = []
    for el in root.iter():
        if el.tag.split("}")[-1] == "TextLine":
            uni = [c.text.strip() for c in el.iter() if c.tag.split("}")[-1] == "Unicode" and c.text and c.text.strip()]
            if uni:
                lines.append(" ".join(uni))
                continue
            strs = [
                (c.attrib.get("CONTENT") or "").strip()
                for c in el.iter()
                if c.tag.split("}")[-1] == "String" and (c.attrib.get("CONTENT") or "").strip()
            ]
            if strs:
                lines.append(" ".join(strs))
    return "\n".join(lines).strip()


def save_pack(pack_id: str, description: str, items: list[dict[str, Any]]) -> None:
    pdir = PACKS_ROOT / pack_id
    pdir.mkdir(parents=True, exist_ok=True)
    # Run automatic hygiene pre-check on every single item before saving!
    clean_items = [it for it in items if audit_item_hygiene(it)["clean"]]
    dropped = len(items) - len(clean_items)
    m = {
        "pack_id": pack_id,
        "description": description,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "item_count": len(clean_items),
        "hygiene_dropped": dropped,
        "items": clean_items,
    }
    (pdir / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED `{pack_id}`: {len(clean_items)} clean folios (hygiene dropped {dropped})", flush=True)


def _load_pgp_gts() -> dict[str, str]:
    gts: dict[str, str] = {}
    with zipfile.ZipFile(DATA_ROOT / "corpora" / "pgp" / "pgp-text-main.zip") as zf:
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
    return gts


def _collect_all_trained_pgpids() -> set[str]:
    used = _collect_ft_training_pgpids(DATA_ROOT)
    for ft_dir in DATA_ROOT.glob("ft_*"):
        img_dir = ft_dir / "imgs"
        if img_dir.exists():
            for p in img_dir.glob("pgp_*.jpg"):
                used.add(p.stem.replace("pgp_", ""))
    return used


def build_gold20_genizah_and_arabic_pgp() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    gts = _load_pgp_gts()
    trained = _collect_all_trained_pgpids()
    print(f"[pgp] Excluding {len(trained)} previously trained PGPIDs", flush=True)

    heb_buckets: dict[str, list[dict[str, Any]]] = {
        "Egypt": [],
        "Palestine / Syria": [],
        "Maghreb / Sicily": [],
        "Yemen / India Trade": [],
    }
    ar_cands: list[dict[str, Any]] = []

    with (DATA_ROOT / "corpora" / "pgp" / "documents.csv").open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        for r in csv.DictReader(fh):
            pid = (r.get("pgpid") or "").strip()
            if not pid or pid in trained or pid not in gts:
                continue
            shelf = (r.get("shelfmark") or f"PGP #{pid}").strip()
            # Strictly exclude multi-fragment joins (+) and multi-folio Bodleian bound volumes (start_page=1 trap!)
            if " + " in shelf or shelf.startswith("Bodl."):
                continue
            gt = gts[pid]
            if re.match(r"(?is)^\s*verso\b", gt.strip()):
                continue
            recto = extract_recto_portion(gt)
            heb_n = len(re.findall(r"[\u05D0-\u05EA]", recto))
            ar_n = len(re.findall(r"[\u0621-\u064A]", recto))
            tot_r = max(1, heb_n + ar_n)

            urls = [u.strip() for u in re.split(r"\s*[;,]\s*|\s+", (r.get("iiif_urls") or "").strip()) if u.startswith("http")]
            # Strictly single-fragment Cambridge CUDL / Princeton Figgy IIIF manifests
            good_u = next((u for u in urls if "cudl.lib.cam.ac.uk" in u or "figgy.princeton.edu" in u), "")
            if not good_u:
                continue

            ym = re.search(r"\b(9\d{2}|1[0-5]\d{2})\b", f"{r.get('doc_date_standard') or ''} {r.get('inferred_date_standard') or ''} {(r.get('description') or '')[:160]}")
            yr = int(ym.group(1)) if ym else None
            reg = _normalize_region(r.get("origin") or r.get("region") or r.get("location") or "")

            if ar_n >= 220 and ar_n <= 1800 and (ar_n / tot_r) >= 0.92:
                ar_cands.append({"pid": pid, "url": good_u, "gt": gt, "shelf": shelf, "reg": reg if reg != "Unknown" else "Egypt", "yr": yr, "genre": (r.get("type") or "Document").strip(), "lang": "Arabic (Egyptian/Genizah)"})
            elif heb_n >= 300 and heb_n <= 1600 and (heb_n / tot_r) >= 0.92 and reg in heb_buckets:
                heb_buckets[reg].append({"pid": pid, "url": good_u, "gt": gt, "shelf": shelf, "reg": reg, "yr": yr, "genre": (r.get("type") or "Letter").strip(), "lang": (r.get("languages_primary") or "Judaeo-Arabic").strip()})

    def _fetch_one(cand: dict[str, Any], out_dir: Path, script: str) -> dict[str, Any] | None:
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / f"pgp_{cand['pid']}.jpg"
        if not dest.exists() or dest.stat().st_size < 6000:
            with tempfile.TemporaryDirectory() as td:
                try:
                    info = fetch_iiif_folios(cand["url"], out_dir=Path(td), start_page=1, max_pages=1, width=1400)
                    files = [Path(p) for p in (info.get("downloaded_files") or []) if Path(p).exists()]
                    if not files or files[0].stat().st_size < 6000:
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
            "language": cand["lang"],
            "script": script,
            "region": cand["reg"],
            "century": _century_bucket(cand["yr"]),
            "date_ce": cand["yr"],
            "genre": cand["genre"],
            "condition": "standard",
        }

    # Fetch 5 per region = 20 clean single-folio Hebrew/JA Genizah scans
    heb_dir = PACKS_ROOT / "gold20_genizah_hebrew" / "imgs"
    heb_items: list[dict[str, Any]] = []
    for reg, cands in heb_buckets.items():
        got = 0
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(_fetch_one, c, heb_dir, "hebrew") for c in cands[:14]]
            for fut in as_completed(futs):
                it = fut.result()
                if it:
                    heb_items.append(it)
                    got += 1
                    if got >= 5:
                        break
        print(f"  [gold20_genizah] {reg}: {got} folios", flush=True)

    # Fetch 10 clean pure-Arabic Egyptian Genizah rectos
    ar_dir = PACKS_ROOT / "gold20_arabic_regional" / "imgs"
    ar_east: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_fetch_one, c, ar_dir, "arabic") for c in ar_cands[:28]]
        for fut in as_completed(futs):
            it = fut.result()
            if it:
                ar_east.append(it)
                if len(ar_east) >= 10:
                    break
    print(f"  [gold20_arabic] Eastern Egypt PGP: {len(ar_east)} folios", flush=True)
    return heb_items[:20], ar_east[:10]


def fetch_rasam_maghrebi(out_dir: Path, count: int = 10) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv_txt = HTTP.get("https://raw.githubusercontent.com/calfa-co/rasam-dataset/main/list-images.tsv").text
    rows = list(csv.DictReader(tsv_txt.splitlines(), delimiter="\t"))
    by_ms: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        ms = (r.get("Manuscript") or "").strip()
        if ms and (r.get("IIIF image ID") or "").strip():
            by_ms.setdefault(ms, []).append(r)

    chosen_rows: list[dict[str, str]] = []
    for ms in sorted(by_ms.keys()):
        chosen_rows.append(by_ms[ms][len(by_ms[ms]) // 3])
    # Add second folio from largest manuscripts if fewer than count unique MSS
    if len(chosen_rows) < count + 4:
        for ms in sorted(by_ms.keys(), key=lambda m: -len(by_ms[m])):
            if len(by_ms[ms]) > 5:
                chosen_rows.append(by_ms[ms][(2 * len(by_ms[ms])) // 3])

    def _dl_rasam(r: dict[str, str]) -> dict[str, Any] | None:
        ds = (r.get("Dataset") or "RASAM1").strip().lower()
        fn = (r.get("FileName") or "").strip()
        ms = (r.get("Manuscript") or "").strip()
        img_id = (r.get("IIIF image ID") or "").strip()
        xml_url = f"https://raw.githubusercontent.com/calfa-co/rasam-dataset/main/page/{ds}/{fn}.xml"
        img_url = f"https://bina.bulac.fr/iiif/2/{img_id}/full/1400,/0/default.jpg"
        try:
            xr = HTTP.get(xml_url)
            if xr.status_code != 200:
                return None
            gt = extract_xml_text(xr.content)
            if len(re.findall(r"[\u0621-\u064A]", gt)) < 150:
                return None
            dest = out_dir / f"{fn}.jpg"
            if not dest.exists() or dest.stat().st_size < 6000:
                ir = HTTP.get(img_url)
                if ir.status_code != 200 or len(ir.content) < 6000:
                    return None
                dest.write_bytes(ir.content)
            return {
                "item_id": f"rasam_{fn}",
                "shelfmark": f"BULAC {ms} ({fn.split('_')[-1]})",
                "image_path": str(dest.as_posix()),
                "gt_text": gt,
                "language": "Arabic (Maghrebi)",
                "script": "arabic",
                "region": "Maghreb / North Africa",
                "century": "17th-19th c.",
                "genre": "Maghrebi Codex",
                "condition": "standard",
            }
        except Exception:
            return None

    items: list[dict[str, Any]] = []
    seen_fn: set[str] = set()
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_dl_rasam, r) for r in chosen_rows[: count + 8]]
        for fut in as_completed(futs):
            it = fut.result()
            if it and it["item_id"] not in seen_fn:
                seen_fn.add(it["item_id"])
                items.append(it)
                if len(items) >= count:
                    break
    print(f"  [gold20_arabic] Maghrebi BULAC RASAM: {len(items)} folios", flush=True)
    return items[:count]


def fetch_github_spread(
    repo: str,
    out_dir: Path,
    *,
    count: int,
    script: str,
    language: str,
    region: str,
    century: str,
    genre: str,
    path_prefix: str = "data/",
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tr = HTTP.get(f"https://api.github.com/repos/{repo}/git/trees/main?recursive=1").json().get("tree", [])
    imgs: dict[str, str] = {}
    xmls: dict[str, str] = {}
    for x in tr:
        p = x.get("path", "")
        if path_prefix and not p.startswith(path_prefix):
            continue
        low = p.lower()
        if low.endswith((".jpg", ".jpeg", ".png")):
            imgs[Path(p).stem] = p
        elif low.endswith(".xml") and not low.endswith("mets.xml"):
            xmls[Path(p).stem.replace(".chocomufin", "")] = p

    # Group by parent folder (manuscript/author) and round-robin so all 20 cover maximum hand diversity!
    by_folder: dict[str, list[str]] = {}
    for stem in sorted(set(imgs.keys()) & set(xmls.keys())):
        folder = Path(imgs[stem]).parent.name
        by_folder.setdefault(folder, []).append(stem)

    ordered: list[str] = []
    folders = sorted(by_folder.keys())
    idx = 0
    while len(ordered) < count + 12:
        added = False
        for f in folders:
            if idx < len(by_folder[f]):
                ordered.append(by_folder[f][idx])
                added = True
        if not added:
            break
        idx += 1

    def _dl_one(stem: str) -> dict[str, Any] | None:
        img_p, xml_p = imgs[stem], xmls[stem]
        ext = Path(img_p).suffix.lower()
        dest = out_dir / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', stem)}{ext}"
        try:
            xr = HTTP.get(f"https://raw.githubusercontent.com/{repo}/main/{xml_p}")
            if xr.status_code != 200:
                return None
            gt = extract_xml_text(xr.content)
            if len(gt) < 100:
                return None
            if not dest.exists() or dest.stat().st_size < 6000:
                ir = HTTP.get(f"https://raw.githubusercontent.com/{repo}/main/{img_p}")
                if ir.status_code != 200 or len(ir.content) < 6000:
                    return None
                dest.write_bytes(ir.content)
            return {
                "item_id": f"{repo.split('/')[-1]}_{stem[:28]}",
                "shelfmark": f"{Path(img_p).parent.name}/{stem}",
                "image_path": str(dest.as_posix()),
                "gt_text": gt,
                "language": language,
                "script": script,
                "region": region,
                "century": century,
                "genre": genre,
                "condition": "standard",
            }
        except Exception:
            return None

    items: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_dl_one, s) for s in ordered[: count + 10]]
        for fut in as_completed(futs):
            it = fut.result()
            if it:
                items.append(it)
                if len(items) >= count:
                    break
    print(f"  [{repo}] fetched {len(items)} diverse folios across {len(folders)} MSS/authors", flush=True)
    return items[:count]


def build_gold20_greek() -> list[dict[str, Any]]:
    # Keep our 4 held-out Ptolemaic Zenon Papyri + pull up to 16 Medieval/Byzantine Greek folios from Zenodo 22850225
    out_dir = PACKS_ROOT / "gold20_greek_byz_pap" / "imgs"
    out_dir.mkdir(parents=True, exist_ok=True)
    p2_grk = json.loads((PACKS_ROOT / "p2_greek_papyri_byz" / "manifest.json").read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = list(p2_grk.get("items") or [])

    try:
        z_resp = HTTP.get("https://zenodo.org/api/records/22850225/files/dataset.zip/content")
        if z_resp.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(z_resp.content)) as zf:
                names = zf.namelist()
                imgs = {Path(n).stem: n for n in names if n.lower().endswith((".jpg", ".jpeg", ".png"))}
                xmls = {Path(n).stem: n for n in names if n.lower().endswith(".xml")}
                common = sorted(set(imgs.keys()) & set(xmls.keys()))
                step = max(1, len(common) // 16)
                for stem in common[::step][:16]:
                    gt = extract_xml_text(zf.read(xmls[stem]))
                    if len(re.findall(r"[\u0370-\u03FF\u1F00-\u1FFF]", gt)) < 60:
                        continue
                    ext = Path(imgs[stem]).suffix.lower()
                    dest = out_dir / f"byz_{re.sub(r'[^A-Za-z0-9_.-]+', '_', stem)}{ext}"
                    dest.write_bytes(zf.read(imgs[stem]))
                    items.append(
                        {
                            "item_id": f"zen22850225_{stem[:26]}",
                            "shelfmark": f"ByzGreek/{stem}",
                            "image_path": str(dest.as_posix()),
                            "gt_text": gt,
                            "language": "Byzantine / Medieval Greek",
                            "script": "greek",
                            "region": "Byzantium / Eastern Med",
                            "century": "9th-14th c.",
                            "genre": "Byzantine Codex",
                            "condition": "standard",
                        }
                    )
            print(f"  [gold20_greek] Zenon papyri=4 + Zenodo 22850225 Byzantine={len(items) - 4}", flush=True)
    except Exception as exc:
        print(f"  [gold20_greek] Zenodo 22850225 skip: {exc}", flush=True)
    return items[:20]


def main() -> None:
    print("=== Building Five N=20 Hygiene-Audited Gold Eval Packs ===", flush=True)
    heb_20, ar_east_10 = build_gold20_genizah_and_arabic_pgp()
    save_pack("gold20_genizah_hebrew", "N=20 single-folio hygiene-audited Cairo Genizah Hebrew/JA across 4 regions", heb_20)

    ar_maghreb_10 = fetch_rasam_maghrebi(PACKS_ROOT / "gold20_arabic_regional" / "imgs", count=10)
    save_pack("gold20_arabic_regional", "N=20 pure-Arabic Gold Pack: 10 Egyptian Genizah rectos + 10 distinct Maghrebi BULAC RASAM codices", ar_east_10 + ar_maghreb_10)

    lat_20 = fetch_github_spread(
        "HTR-United/CREMMA-Medieval-LAT",
        PACKS_ROOT / "gold20_medieval_latin" / "imgs",
        count=20, script="latin", language="Medieval Latin", region="Western Europe", century="12th-15th c.", genre="Medieval Codex",
    )
    save_pack("gold20_medieval_latin", "N=20 Medieval Latin manuscripts (12th-15th c.) spread across CREMMA-Medieval-LAT", lat_20)

    em_20 = fetch_github_spread(
        "HTR-United/CREMMA-MSS-17",
        PACKS_ROOT / "gold20_early_modern" / "imgs",
        count=20, script="european", language="Early Modern French", region="France / Europe", century="17th c.", genre="17th-c. Correspondence / MS",
    )
    save_pack("gold20_early_modern", "N=20 17th-century Early Modern correspondence & manuscripts spread across CREMMA-MSS-17", em_20)

    grk_20 = build_gold20_greek()
    save_pack("gold20_greek_byz_pap", "N=20 Greek stratified: 3rd-c. BCE Ptolemaic Zenon Papyri + 9th-14th c. Byzantine Greek Codices", grk_20)


if __name__ == "__main__":
    main()
