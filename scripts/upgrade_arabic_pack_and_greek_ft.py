"""Upgrade `p2_arabic_regional` (pure-Arabic Eastern + Maghrebi RASAM) & stage leak-free Zenon Greek Papyri XMLs."""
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

from rediscover.ocr.eval_matrix import _century_bucket, _normalize_region
from rediscover.ocr.iiif import fetch_iiif_folios

DATA_ROOT = Path("data")
PACKS_ROOT = DATA_ROOT / "eval" / "packs"
HTTP = httpx.Client(timeout=45.0, follow_redirects=True, headers={"User-Agent": "Rediscover-OCR-Eval/1.0"})


def extract_page_xml_text(xml_bytes: bytes) -> str:
    root = ET.fromstring(xml_bytes)
    lines: list[str] = []
    for el in root.iter():
        if el.tag.split("}")[-1] == "TextLine":
            uni = [c.text.strip() for c in el.iter() if c.tag.split("}")[-1] == "Unicode" and c.text and c.text.strip()]
            if uni:
                lines.append(" ".join(uni))
    return "\n".join(lines).strip()


def find_one_pure_arabic_pgp(exclude_pids: set[str], out_dir: Path) -> dict[str, Any] | None:
    pgp_dir = DATA_ROOT / "corpora" / "pgp"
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

    with (pgp_dir / "documents.csv").open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        for r in csv.DictReader(fh):
            pid = (r.get("pgpid") or "").strip()
            if not pid or pid in exclude_pids or pid not in gts:
                continue
            gt = gts[pid]
            heb_n = len(re.findall(r"[\u05D0-\u05EA]", gt))
            ar_n = len(re.findall(r"[\u0621-\u064A]", gt))
            # Strictly ZERO Hebrew letters anywhere in the transcription -> 100% pure Arabic recto!
            if heb_n != 0 or not (250 <= ar_n <= 1500):
                continue
            urls = [u.strip() for u in re.split(r"\s*[;,]\s*|\s+", (r.get("iiif_urls") or "").strip()) if u.startswith("http")]
            good_u = next((u for u in urls if "cudl.lib.cam.ac.uk" in u), "")
            if not good_u:
                continue
            dest = out_dir / f"pgp_{pid}.jpg"
            with tempfile.TemporaryDirectory() as td:
                try:
                    info = fetch_iiif_folios(good_u, out_dir=Path(td), start_page=1, max_pages=1, width=1400)
                    files = [Path(p) for p in (info.get("downloaded_files") or []) if Path(p).exists()]
                    if not files or files[0].stat().st_size < 6000:
                        continue
                    shutil.copy(files[0], dest)
                except Exception:
                    continue
            ym = re.search(r"\b(9\d{2}|1[0-5]\d{2})\b", f"{r.get('doc_date_standard') or ''} {r.get('inferred_date_standard') or ''}")
            yr = int(ym.group(1)) if ym else None
            reg = _normalize_region(r.get("origin") or r.get("region") or "")
            return {
                "item_id": f"pgp_{pid}",
                "pgpid": pid,
                "shelfmark": (r.get("shelfmark") or f"PGP #{pid}").strip(),
                "image_path": str(dest.as_posix()),
                "gt_text": gt,
                "language": "Arabic (Egyptian/Genizah)",
                "script": "arabic",
                "region": reg if reg != "Unknown" else "Egypt",
                "century": _century_bucket(yr),
                "date_ce": yr,
                "genre": (r.get("type") or "Document").strip(),
                "condition": "standard",
            }
    return None


def fetch_rasam_maghrebi(out_dir: Path, max_items: int = 4) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv_txt = HTTP.get("https://raw.githubusercontent.com/calfa-co/rasam-dataset/main/list-images.tsv").text
    rows = list(csv.DictReader(tsv_txt.splitlines(), delimiter="\t"))
    # Pick 1 folio from each distinct manuscript first for maximum paleographic diversity!
    by_ms: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        ms = (r.get("Manuscript") or "").strip()
        if ms and (r.get("IIIF image ID") or "").strip():
            by_ms.setdefault(ms, []).append(r)

    chosen_rows: list[dict[str, str]] = []
    for ms in sorted(by_ms.keys()):
        mid = by_ms[ms][len(by_ms[ms]) // 3]
        chosen_rows.append(mid)

    items: list[dict[str, Any]] = []
    for r in chosen_rows:
        if len(items) >= max_items:
            break
        ds = (r.get("Dataset") or "RASAM1").strip().lower()
        fn = (r.get("FileName") or "").strip()
        ms = (r.get("Manuscript") or "").strip()
        img_id = (r.get("IIIF image ID") or "").strip()
        if not fn or not img_id:
            continue
        xml_url = f"https://raw.githubusercontent.com/calfa-co/rasam-dataset/main/page/{ds}/{fn}.xml"
        img_url = f"https://bina.bulac.fr/iiif/2/{img_id}/full/1400,/0/default.jpg"
        try:
            xr = HTTP.get(xml_url)
            if xr.status_code != 200:
                continue
            gt = extract_page_xml_text(xr.content)
            if len(re.findall(r"[\u0621-\u064A]", gt)) < 150:
                continue
            dest = out_dir / f"{fn}.jpg"
            if not dest.exists() or dest.stat().st_size < 6000:
                ir = HTTP.get(img_url)
                if ir.status_code != 200 or len(ir.content) < 6000:
                    continue
                dest.write_bytes(ir.content)
            items.append(
                {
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
            )
            print(f"  [rasam] {ms} / {fn} ({len(gt)} chars) OK", flush=True)
        except Exception as exc:
            print(f"  [rasam] {fn} skip: {exc}", flush=True)
    return items


def stage_zenon_greek_training_xmls() -> int:
    eval_manifest = json.loads((PACKS_ROOT / "p2_greek_papyri_byz" / "manifest.json").read_text(encoding="utf-8"))
    eval_stems = {Path(it["image_path"]).stem for it in eval_manifest.get("items") or []}
    out_dir = DATA_ROOT / "ft_greek_papyrus_v1" / "raw_xml"
    out_dir.mkdir(parents=True, exist_ok=True)

    rec = HTTP.get("https://zenodo.org/api/records/6565706").json()
    files = rec.get("files") or []
    imgs = {Path(f["key"]).stem: f for f in files if f["key"].lower().endswith((".jpg", ".jpeg", ".png"))}
    xmls = {Path(f["key"]).stem: f for f in files if f["key"].lower().endswith(".xml")}

    staged = 0
    total_lines = 0
    for stem in sorted(set(imgs.keys()) & set(xmls.keys())):
        if stem in eval_stems:
            print(f"  [zenon-ft] EXCLUDED held-out eval stem: {stem}", flush=True)
            continue
        ext = Path(imgs[stem]["key"]).suffix.lower()
        img_dest = out_dir / f"{stem}{ext}"
        xml_dest = out_dir / f"{stem}.xml"
        try:
            xr = HTTP.get(xmls[stem]["links"]["self"])
            if xr.status_code != 200:
                continue
            # Ensure imageFilename matches local image basename cleanly for ketos compile!
            xml_txt = xr.content.decode("utf-8", errors="replace")
            xml_txt = re.sub(r'imageFilename="[^"]+"', f'imageFilename="{img_dest.name}"', xml_txt, count=1)
            lines = [ln for ln in extract_page_xml_text(xml_txt.encode("utf-8")).splitlines() if ln.strip()]
            if len(lines) < 2:
                continue
            if not img_dest.exists() or img_dest.stat().st_size < 5000:
                ir = HTTP.get(imgs[stem]["links"]["self"])
                if ir.status_code != 200 or len(ir.content) < 5000:
                    continue
                img_dest.write_bytes(ir.content)
            xml_dest.write_text(xml_txt, encoding="utf-8")
            staged += 1
            total_lines += len(lines)
        except Exception as exc:
            print(f"  [zenon-ft] {stem} skip: {exc}", flush=True)
    print(f"STAGED Zenon Greek Papyri training set: {staged} folios ({total_lines} lines) -> {out_dir}", flush=True)
    return staged


def main() -> None:
    print("=== 1) Upgrading p2_arabic_regional (pure-Arabic Eastern + Maghrebi RASAM) ===", flush=True)
    ar_manifest_fp = PACKS_ROOT / "p2_arabic_regional" / "manifest.json"
    ar_manifest = json.loads(ar_manifest_fp.read_text(encoding="utf-8"))
    kept_east = [it for it in ar_manifest.get("items") or [] if it.get("item_id") != "pgp_944" and it.get("region") == "Egypt"]

    # Exclude all trained ft_arabic_doc_v1 PGPIDs + already-kept IDs + bilingual pgp_944
    exclude_pids = {"944"} | {str(it.get("pgpid") or "") for it in kept_east}
    ft_ar_imgs = DATA_ROOT / "ft_arabic_doc_v1" / "imgs"
    if ft_ar_imgs.exists():
        for jp in ft_ar_imgs.glob("pgp_*.jpg"):
            exclude_pids.add(jp.stem.replace("pgp_", ""))

    ar_img_dir = PACKS_ROOT / "p2_arabic_regional" / "imgs"
    if len(kept_east) < 4:
        extra = find_one_pure_arabic_pgp(exclude_pids, ar_img_dir)
        if extra:
            kept_east.append(extra)
            print(f"  [arabic-pgp] Added pure-Arabic replacement: {extra['item_id']} ({extra['shelfmark']})", flush=True)

    maghreb = fetch_rasam_maghrebi(ar_img_dir, max_items=4)
    all_ar = kept_east + maghreb
    ar_manifest["description"] = "Pure-Arabic stratified Gold Pack: 4 Eastern/Egyptian Genizah vs 4 Maghrebi BULAC RASAM codices"
    ar_manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    ar_manifest["item_count"] = len(all_ar)
    ar_manifest["items"] = all_ar
    ar_manifest_fp.write_text(json.dumps(ar_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"UPDATED p2_arabic_regional: {len(all_ar)} pure-Arabic folios ({len(kept_east)} Egypt + {len(maghreb)} Maghreb)!", flush=True)

    print("\n=== 2) Staging leak-free Zenon Ptolemaic Greek Papyri (Zenodo 6565706) ===", flush=True)
    stage_zenon_greek_training_xmls()


if __name__ == "__main__":
    main()
