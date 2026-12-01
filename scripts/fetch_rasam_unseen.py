"""Fetch & pixel-align strictly unseen-manuscript RASAM Maghrebi PAGE-XML folios for Arabic v4 training."""
from __future__ import annotations

import csv
import json
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
from PIL import Image

HTTP = httpx.Client(timeout=45.0, follow_redirects=True, headers={"User-Agent": "Rediscover/1.0"})

EVAL_PACK = Path("data/eval/packs/gold20_arabic_regional/manifest.json")
OUT_DIR = Path("data/ft_arabic_doc_v4/rasam_page")
MAX_PER_MS = 45
TARGET_WIDTH = 1600


def _scale_points(pts_str: str, sx: float, sy: float, max_x: int, max_y: int) -> str:
    out: list[str] = []
    for tok in (pts_str or "").strip().split():
        if "," not in tok:
            continue
        xs, ys = tok.split(",", 1)
        nx = max(0, min(max_x, int(round(float(xs) * sx))))
        ny = max(0, min(max_y, int(round(float(ys) * sy))))
        out.append(f"{nx},{ny}")
    return " ".join(out)


def _rescale_page_xml(xml_bytes: bytes, img_filename: str, new_w: int, new_h: int) -> tuple[bytes, int] | None:
    root = ET.fromstring(xml_bytes)
    ns_m = re.match(r"(\{[^}]+\})", root.tag)
    ns = ns_m.group(1) if ns_m else ""
    if ns:
        ET.register_namespace("", ns[1:-1])

    page_el = root.find(f"{ns}Page")
    if page_el is None:
        return None
    orig_w = float(page_el.attrib.get("imageWidth") or new_w)
    orig_h = float(page_el.attrib.get("imageHeight") or new_h)
    if orig_w <= 10 or orig_h <= 10:
        return None

    sx = float(new_w) / orig_w
    sy = float(new_h) / orig_h
    page_el.set("imageFilename", img_filename)
    page_el.set("imageWidth", str(new_w))
    page_el.set("imageHeight", str(new_h))

    valid_lines = 0
    for el in root.iter():
        tag = el.tag.replace(ns, "")
        if tag in ("Coords", "Baseline") and "points" in el.attrib:
            el.set("points", _scale_points(el.attrib["points"], sx, sy, new_w - 1, new_h - 1))
        elif tag == "TextLine":
            # Count Arabic lines with non-empty Unicode text and a Baseline
            bl = el.find(f"{ns}Baseline")
            te = el.find(f"{ns}TextEquiv")
            uni = te.find(f"{ns}Unicode") if te is not None else None
            txt = (uni.text or "").strip() if uni is not None else ""
            if bl is not None and len(re.findall(r"[\u0621-\u064A]", txt)) >= 3:
                valid_lines += 1

    if valid_lines < 2:
        return None
    return ET.tostring(root, encoding="utf-8", xml_declaration=True), valid_lines


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    man = json.loads(EVAL_PACK.read_text(encoding="utf-8"))
    eval_mss: set[str] = set()
    eval_stems: set[str] = set()
    for it in man.get("items", []):
        eval_stems.add(Path(it["image_path"]).stem)
        sh = it.get("shelfmark", "")
        if sh.startswith("BULAC "):
            eval_mss.add(sh.split(" (")[0].replace("BULAC ", "").strip())

    print(f"[rasam-v4] Strictly excluding {len(eval_mss)} held-out eval MSS: {sorted(eval_mss)}", flush=True)

    tsv_url = "https://raw.githubusercontent.com/calfa-co/rasam-dataset/main/list-images.tsv"
    tsv_txt = HTTP.get(tsv_url).text
    rows = list(csv.DictReader(tsv_txt.splitlines(), delimiter="\t"))

    by_ms: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        ms = (r.get("Manuscript") or "").strip()
        fn = (r.get("FileName") or "").strip()
        if not ms or not fn or ms in eval_mss or fn in eval_stems:
            continue
        if (r.get("IIIF image ID") or "").strip():
            by_ms.setdefault(ms, []).append(r)

    chosen: list[dict[str, str]] = []
    for ms, mrows in sorted(by_ms.items()):
        # Evenly sample up to MAX_PER_MS folios per manuscript so no single MS dominates
        if len(mrows) <= MAX_PER_MS:
            chosen.extend(mrows)
        else:
            step = len(mrows) / float(MAX_PER_MS)
            chosen.extend(mrows[int(i * step)] for i in range(MAX_PER_MS))
    print(f"[rasam-v4] Selected {len(chosen)} folios across {len(by_ms)} completely unseen MSS", flush=True)

    def _fetch_one(r: dict[str, str]) -> tuple[str, int]:
        ds = (r.get("Dataset") or "RASAM1").strip().lower()
        fn = (r.get("FileName") or "").strip()
        img_id = (r.get("IIIF image ID") or "").strip()
        out_jpg = OUT_DIR / f"{fn}.jpg"
        out_xml = OUT_DIR / f"{fn}.xml"
        if out_jpg.exists() and out_xml.exists() and out_jpg.stat().st_size > 6000 and out_xml.stat().st_size > 500:
            return fn, 1

        xml_url = f"https://raw.githubusercontent.com/calfa-co/rasam-dataset/main/page/{ds}/{fn}.xml"
        img_url = f"https://bina.bulac.fr/iiif/2/{img_id}/full/{TARGET_WIDTH},/0/default.jpg"
        try:
            xr = HTTP.get(xml_url)
            if xr.status_code != 200:
                return fn, 0
            ir = HTTP.get(img_url)
            if ir.status_code != 200 or len(ir.content) < 6000:
                return fn, 0
            xml_b = xr.content
            img_b = ir.content
            out_jpg.write_bytes(img_b)
            with Image.open(out_jpg) as im:
                nw, nh = im.size
            rescaled = _rescale_page_xml(xml_b, out_jpg.name, nw, nh)
            if rescaled is None:
                out_jpg.unlink(missing_ok=True)
                return fn, 0
            new_xml_b, n_lines = rescaled
            out_xml.write_bytes(new_xml_b)
            return fn, n_lines
        except Exception:
            out_jpg.unlink(missing_ok=True)
            out_xml.unlink(missing_ok=True)
            return fn, 0

    ok_pages = 0
    tot_lines = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_fetch_one, r) for r in chosen]
        for idx, fut in enumerate(as_completed(futs), 1):
            _, nl = fut.result()
            if nl > 0:
                ok_pages += 1
                tot_lines += nl
            if idx % 20 == 0 or idx == len(chosen):
                print(f"  [rasam-v4] {idx}/{len(chosen)} checked -> ok_pages={ok_pages}, lines={tot_lines}", flush=True)
    print(f"[rasam-v4] DONE: {ok_pages} unseen-MS RASAM folios ({tot_lines} gold lines) staged in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
