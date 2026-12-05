"""Download Hell-Date (EGRAPSA) Hellenistic Greek Papyri images & reconstruct exact PAGE-XML lines from COCO char boxes.

Strictly preserves Hell-Date's official train (`annotations_training.json`) vs test (`annotations_test.json`) split,
maps Greek uppercase labels to lowercase unaccented Greek with lunate sigma (`ϲ`, U+03F2) matching Zenon Papyri GT,
and reconstructs exact line polygons & baselines from per-character bounding boxes.
"""

from __future__ import annotations

import csv
import io
import json
import statistics
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

BASE = Path("data/corpora_htr/s13_greek_helldate/extracted/Hell-Date/Hell-Date")
OUT_ROOT = Path("data/corpora_htr/s13_greek_helldate")
IMG_DIR = OUT_ROOT / "images"
PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"

ARCHIVES = {
    "TM5287_P.Ryl.2.6.jpg",
    "TM5291_P.Ryl.2.73.jpg",
    "TM13019_P.Ryl.4.600.jpg",
    "TM5287_P.Ryl.2.69.jpg",
}

GREEK_MAP = {
    "Α": "α", "Β": "β", "Γ": "γ", "Δ": "δ", "Ε": "ε", "Ζ": "ζ", "Η": "η", "Θ": "θ",
    "Ι": "ι", "Κ": "κ", "Λ": "λ", "Μ": "μ", "Ν": "ν", "Ξ": "ξ", "Ο": "ο", "Π": "π",
    "Ρ": "ρ", "Σ": "ϲ", "Τ": "τ", "Υ": "υ", "Φ": "φ", "Χ": "χ", "Ψ": "ψ", "Ω": "ω",
    "Ϛ": "ϛ", "Ϙ": "ϙ", "Ϡ": "ϡ",
}


def download_all_images(needed_names: set[str]) -> dict[str, Path]:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    url_map: dict[str, str] = {}
    with (BASE / "data.csv").open(encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            nm = (row.get("image_name") or "").strip().lstrip("#")
            lk = (row.get("Image link") or "").strip()
            if nm and lk and nm in needed_names:
                url_map[nm] = lk

    print(f"[Hell-Date] Downloading {len(url_map)}/{len(needed_names)} annotated papyrus images...", flush=True)

    def _fetch_one(nm: str, url: str) -> tuple[str, Path | None, str]:
        dst = IMG_DIR / nm
        if dst.exists() and dst.stat().st_size > 2000:
            try:
                with Image.open(dst) as im:
                    im.verify()
                return nm, dst, "cached"
            except Exception:
                dst.unlink(missing_ok=True)
        try:
            with httpx.Client(
                timeout=45,
                follow_redirects=True,
                verify=False,
                headers={"User-Agent": "Rediscover-Papyrus-Research/1.0"},
            ) as cl:
                r = cl.get(url)
                if r.status_code != 200 or len(r.content) < 1000:
                    return nm, None, f"http_{r.status_code}"
                raw = r.content
                if nm in ARCHIVES or raw[:2] == b"PK":
                    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                        jpgs = [n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png", ".tif"))]
                        if not jpgs:
                            return nm, None, "empty_zip"
                        raw = zf.read(jpgs[0])
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                im.save(dst, format="JPEG", quality=92)
                return nm, dst, "ok"
        except Exception as exc:
            return nm, None, f"err:{type(exc).__name__}"

    ok_paths: dict[str, Path] = {}
    stats: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_fetch_one, nm, u) for nm, u in sorted(url_map.items())]
        for idx, fut in enumerate(as_completed(futs), 1):
            nm, p, st = fut.result()
            stats[st] = stats.get(st, 0) + 1
            if p is not None:
                ok_paths[nm] = p
            if idx % 25 == 0 or idx == len(futs):
                print(f"  [DL {idx}/{len(futs)}] ok={len(ok_paths)} stats={stats}", flush=True)
    return ok_paths


def cluster_chars_into_lines(chars: list[dict[str, Any]], img_w: int, img_h: int) -> list[dict[str, Any]]:
    """Cluster per-character boxes into physical horizontal text lines & emit line polygon, baseline, text."""
    if not chars:
        return []
    # Median char height & width for adaptive tolerances
    hs = [c["h"] for c in chars if c["h"] > 4]
    ws = [c["w"] for c in chars if c["w"] > 2]
    med_h = statistics.median(hs) if hs else 40.0
    med_w = statistics.median(ws) if ws else 35.0

    # Group by zone_id first (Body vs Paratext vs Addition) so margins don't merge with body!
    by_zone: dict[int, list[dict[str, Any]]] = {}
    for c in chars:
        by_zone.setdefault(c["zone_id"], []).append(c)

    out_lines: list[dict[str, Any]] = []
    for _zid, zchars in sorted(by_zone.items()):
        # Sort LEFT-TO-RIGHT by x_center so tilted/curved lines chain naturally from left to right!
        zchars.sort(key=lambda c: (c["xc"], c["yc"]))
        lines: list[list[dict[str, Any]]] = []
        for ch in zchars:
            best_i = -1
            best_score = 1e9
            for li, ln in enumerate(lines):
                tail = ln[-1]
                # Local tail y (average of last 3 chars to smooth jitter while tracking line slope!)
                tail_win = ln[-3:]
                tail_y = statistics.median(c["yc"] for c in tail_win)
                dx = ch["x0"] - tail["x1"]
                dy = abs(ch["yc"] - tail_y)
                ov = min(ch["y1"], tail["y1"]) - max(ch["y0"], tail["y0"])
                min_h = max(6.0, min(ch["h"], tail["h"]))
                dy_lim = max(0.55 * med_h, 0.65 * min_h)
                # Allow connecting across moderate lacunae/gaps (up to 6x med_w) if vertically aligned
                if dx >= -0.6 * med_w and dx <= 6.0 * med_w and (ov >= 0.25 * min_h or dy <= dy_lim):
                    score = dy + 0.08 * max(0.0, dx)
                    if score < best_score:
                        best_score = score
                        best_i = li
            if best_i >= 0:
                lines[best_i].append(ch)
            else:
                lines.append([ch])

        # Second pass: merge adjacent segments across wider lacunae when endpoints align tightly
        merged = True
        while merged:
            merged = False
            lines.sort(key=lambda ln: (ln[0]["xc"], statistics.median(c["yc"] for c in ln)))
            for i in range(len(lines)):
                if not lines[i]:
                    continue
                a = lines[i]
                a_x1 = a[-1]["x1"]
                a_yr = statistics.median(c["yc"] for c in a[-3:])
                best_j = -1
                best_d = 1e9
                for j in range(len(lines)):
                    if i == j or not lines[j]:
                        continue
                    b = lines[j]
                    dx = b[0]["x0"] - a_x1
                    b_yl = statistics.median(c["yc"] for c in b[:3])
                    dy = abs(b_yl - a_yr)
                    if -0.3 * med_w <= dx <= 10.0 * med_w and dy <= 0.50 * med_h:
                        d = dx + 2.0 * dy
                        if d < best_d:
                            best_d = d
                            best_j = j
                if best_j >= 0:
                    lines[i].extend(lines[best_j])
                    lines[best_j] = []
                    merged = True
            lines = [ln for ln in lines if ln]

        # Sort lines top-to-bottom by median y_center
        lines.sort(key=lambda ln: statistics.median(c["yc"] for c in ln))
        for ln in lines:
            ln.sort(key=lambda c: c["xc"])
            # Filter lines with >= 3 known Greek chars (skip single stray isolated glyphs)
            known = [c for c in ln if c["ch"] is not None]
            if len(known) < 3:
                continue
            # Build text: preserve scriptio continua, insert space only for wide physical gaps
            text_parts: list[str] = []
            prev_x1 = None
            for c in ln:
                if c["ch"] is None:
                    # Unknown/symbol marker: insert space break if followed by more letters
                    if text_parts and text_parts[-1] != " ":
                        text_parts.append(" ")
                    prev_x1 = c["x1"]
                    continue
                if prev_x1 is not None and (c["x0"] - prev_x1) > 1.35 * med_w:
                    if text_parts and text_parts[-1] != " ":
                        text_parts.append(" ")
                text_parts.append(c["ch"])
                prev_x1 = c["x1"]
            text = " ".join("".join(text_parts).split()).strip()
            if len(text) < 3:
                continue

            # Build smooth upper/lower polygon envelope + curved baseline following actual character bottoms!
            pad_x = int(max(4, 0.20 * med_w))
            pad_y = int(max(4, 0.22 * med_h))
            # Sample anchor points along the line (every ~3 chars + endpoints)
            step = max(1, len(ln) // 8)
            idxs = sorted(set(list(range(0, len(ln), step)) + [len(ln) - 1]))
            top_pts = []
            bot_pts = []
            bl_pts = []
            for k in idxs:
                # Local window around k for smooth envelope
                win = ln[max(0, k - 1): min(len(ln), k + 2)]
                xc = int(max(0, min(img_w - 1, ln[k]["xc"])))
                if k == 0:
                    xc_poly = int(max(0, ln[k]["x0"] - pad_x))
                elif k == len(ln) - 1:
                    xc_poly = int(min(img_w - 1, ln[k]["x1"] + pad_x))
                else:
                    xc_poly = xc
                y_top = int(max(0, min(c["y0"] for c in win) - pad_y))
                y_bot = int(min(img_h - 1, max(c["y1"] for c in win) + pad_y))
                y_bl = int(min(img_h - 1, statistics.median(c["y0"] + 0.80 * c["h"] for c in win)))
                top_pts.append((xc_poly, y_top))
                bot_pts.append((xc_poly, y_bot))
                bl_pts.append((xc_poly, y_bl))

            if len(bl_pts) < 2 or bl_pts[-1][0] <= bl_pts[0][0] + 8:
                continue
            poly = top_pts + list(reversed(bot_pts))
            out_lines.append({"text": text, "poly": poly, "baseline": bl_pts, "n_chars": len(known)})
    return out_lines


def build_split(coco_path: Path, ok_imgs: dict[str, Path], out_dir: Path) -> tuple[int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    cat_map = {int(c["id"]): c["name"] for c in coco.get("categories") or []}
    img_by_id = {int(im["id"]): im for im in coco.get("images") or []}
    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for a in coco.get("annotations") or []:
        anns_by_img.setdefault(int(a["image_id"]), []).append(a)

    ET.register_namespace("", PAGE_NS)
    n_pages = 0
    n_lines_total = 0
    for iid, im_meta in sorted(img_by_id.items()):
        fname = Path(im_meta["file_name"]).name
        src_img = ok_imgs.get(fname)
        if src_img is None or not src_img.exists():
            continue
        with Image.open(src_img) as pil:
            w, h = pil.size
        # Compute scale factor in case downloaded image size differs from COCO metadata size
        cw = float(im_meta.get("width") or w)
        ch = float(im_meta.get("height") or h)
        sx = w / max(1.0, cw)
        sy = h / max(1.0, ch)

        chars = []
        for a in anns_by_img.get(iid, []):
            bx, by, bw, bh = [float(v) for v in a["bbox"]]
            if bw <= 1 or bh <= 1:
                continue
            x0, y0 = bx * sx, by * sy
            sw, sh = bw * sx, bh * sy
            cname = cat_map.get(int(a["category_id"]), "")
            mapped = GREEK_MAP.get(cname)
            chars.append(
                {
                    "x0": x0, "y0": y0, "x1": x0 + sw, "y1": y0 + sh,
                    "w": sw, "h": sh, "xc": x0 + 0.5 * sw, "yc": y0 + 0.5 * sh,
                    "ch": mapped,
                    "zone_id": int(a.get("zone_id") or 0),
                }
            )
        lines = cluster_chars_into_lines(chars, w, h)
        if len(lines) < 2:
            continue

        stem = Path(fname).stem
        out_img_name = f"{stem}.jpg"
        out_img_path = out_dir / out_img_name
        if not out_img_path.exists():
            with Image.open(src_img) as pil:
                pil.convert("RGB").save(out_img_path, format="JPEG", quality=92)

        pcgts = ET.Element(f"{{{PAGE_NS}}}PcGts")
        meta = ET.SubElement(pcgts, f"{{{PAGE_NS}}}Metadata")
        ET.SubElement(meta, f"{{{PAGE_NS}}}Creator").text = "Rediscover-HellDate-LineReconstructor"
        page_el = ET.SubElement(
            pcgts,
            f"{{{PAGE_NS}}}Page",
            {"imageFilename": out_img_name, "imageWidth": str(w), "imageHeight": str(h)},
        )
        reg = ET.SubElement(page_el, f"{{{PAGE_NS}}}TextRegion", {"id": "r_main"})
        ET.SubElement(reg, f"{{{PAGE_NS}}}Coords", {"points": f"0,0 {w-1},0 {w-1},{h-1} 0,{h-1}"})
        for li, ln in enumerate(lines):
            tl = ET.SubElement(reg, f"{{{PAGE_NS}}}TextLine", {"id": f"l_{li:04d}"})
            poly_s = " ".join(f"{x},{y}" for x, y in ln["poly"])
            bl_s = " ".join(f"{x},{y}" for x, y in ln["baseline"])
            ET.SubElement(tl, f"{{{PAGE_NS}}}Coords", {"points": poly_s})
            ET.SubElement(tl, f"{{{PAGE_NS}}}Baseline", {"points": bl_s})
            te = ET.SubElement(tl, f"{{{PAGE_NS}}}TextEquiv")
            ET.SubElement(te, f"{{{PAGE_NS}}}Unicode").text = ln["text"]
            n_lines_total += 1
        (out_dir / f"{stem}.xml").write_text(ET.tostring(pcgts, encoding="unicode"), encoding="utf-8")
        n_pages += 1
    return n_pages, n_lines_total


def main() -> None:
    tr_coco = json.loads((BASE / "annotations_training.json").read_text(encoding="utf-8"))
    te_coco = json.loads((BASE / "annotations_test.json").read_text(encoding="utf-8"))
    needed = {Path(im["file_name"]).name for im in (tr_coco["images"] + te_coco["images"])}
    ok_imgs = download_all_images(needed)
    tr_p, tr_l = build_split(BASE / "annotations_training.json", ok_imgs, OUT_ROOT / "pagexml_train")
    te_p, te_l = build_split(BASE / "annotations_test.json", ok_imgs, OUT_ROOT / "pagexml_test")
    print(f"[Hell-Date DONE] train={tr_p} pages / {tr_l} lines | test={te_p} pages / {te_l} lines", flush=True)


if __name__ == "__main__":
    main()
