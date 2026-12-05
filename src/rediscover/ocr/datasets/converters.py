"""Unified HTR Ground-Truth Format Converters -> Canonical PAGE-XML 2019 + JPEG.

Supports:
  - ALTO v3/v4 XML -> PAGE-XML 2019 (preserving or synthesizing baselines)
  - CVAT XML polygons/polylines -> PAGE-XML 2019
  - Line-crop pairs (`<stem>.png/.jpg` + `<stem>.gt.txt` / `<stem>.txt`) -> PAGE-XML 2019
  - HuggingFace Parquet (single-line crops OR Nomikos paired pages+lines) -> PAGE-XML 2019

Includes automatic macOS `._*`/`__MACOSX` scrubbing, Unicode normalization (NFC/NFD),
proportional `max_width` downscaling (preventing slow Kraken epochs on oversized lines),
and strict coordinate clamping.
"""

from __future__ import annotations

import io
import re
import shutil
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from PIL import Image

PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufeff]")


def scrub_macos_junk(root: Path) -> int:
    """Remove macOS resource-fork `._*` files and `__MACOSX` directories under `root`."""
    if not root.exists():
        return 0
    removed = 0
    for p in list(root.rglob("*")):
        if not p.exists():
            continue
        if p.name == "__MACOSX" and p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            removed += 1
        elif p.is_file() and p.name.startswith("._"):
            p.unlink(missing_ok=True)
            removed += 1
    return removed


def normalize_gt_text(text: str, form: str = "NFC") -> str:
    """Clean control characters, collapse whitespace, and normalize Unicode."""
    s = _CTRL_RE.sub("", text or "")
    s = re.sub(r"\s+", " ", s).strip()
    if form in {"NFC", "NFD", "NFKC", "NFKD"} and s:
        s = unicodedata.normalize(form, s)
    return s


def _clamp_points(pts: list[tuple[float, float]], w: int, h: int, scale: float = 1.0) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    max_x = max(0, w - 1)
    max_y = max(0, h - 1)
    for x, y in pts:
        ix = max(0, min(max_x, int(round(x * scale))))
        iy = max(0, min(max_y, int(round(y * scale))))
        out.append((ix, iy))
    return out


def _synth_baseline_from_poly(poly: list[tuple[int, int]], y_frac: float = 0.78) -> list[tuple[int, int]]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    yb = int(round(y0 + y_frac * max(1, y1 - y0)))
    return [(x0, yb), (max(x0 + 1, x1), yb)]


def _pts_str(pts: list[tuple[int, int]]) -> str:
    return " ".join(f"{x},{y}" for x, y in pts)


def _save_image_maybe_downscale(im: Image.Image, dst_jpg: Path, max_width: int | None = None, quality: int = 92) -> tuple[int, int, float]:
    im_rgb = im.convert("RGB")
    w, h = im_rgb.size
    scale = 1.0
    if max_width and max_width > 0 and w > max_width:
        scale = max_width / float(w)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        im_rgb = im_rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
        w, h = im_rgb.size
    dst_jpg.parent.mkdir(parents=True, exist_ok=True)
    im_rgb.save(dst_jpg, format="JPEG", quality=quality)
    return w, h, scale


def _write_pagexml(
    out_xml: Path,
    img_filename: str,
    width: int,
    height: int,
    lines: list[dict[str, Any]],
    creator: str = "Rediscover-Dataset-Converter",
) -> int:
    ET.register_namespace("", PAGE_NS)
    pcgts = ET.Element(f"{{{PAGE_NS}}}PcGts")
    meta = ET.SubElement(pcgts, f"{{{PAGE_NS}}}Metadata")
    ET.SubElement(meta, f"{{{PAGE_NS}}}Creator").text = creator
    page_el = ET.SubElement(
        pcgts,
        f"{{{PAGE_NS}}}Page",
        {"imageFilename": img_filename, "imageWidth": str(width), "imageHeight": str(height)},
    )
    reg = ET.SubElement(page_el, f"{{{PAGE_NS}}}TextRegion", {"id": "r_main"})
    ET.SubElement(reg, f"{{{PAGE_NS}}}Coords", {"points": f"0,0 {max(0, width - 1)},0 {max(0, width - 1)},{max(0, height - 1)} 0,{max(0, height - 1)}"})

    kept = 0
    for idx, ln in enumerate(lines):
        txt = str(ln.get("text") or "").strip()
        poly = ln.get("polygon") or []
        if not txt or len(poly) < 3:
            continue
        bl = ln.get("baseline") or []
        if len(bl) < 2:
            bl = _synth_baseline_from_poly(poly)
        tl = ET.SubElement(reg, f"{{{PAGE_NS}}}TextLine", {"id": str(ln.get("id") or f"l_{idx:04d}")})
        ET.SubElement(tl, f"{{{PAGE_NS}}}Coords", {"points": _pts_str(poly)})
        ET.SubElement(tl, f"{{{PAGE_NS}}}Baseline", {"points": _pts_str(bl)})
        te = ET.SubElement(tl, f"{{{PAGE_NS}}}TextEquiv")
        ET.SubElement(te, f"{{{PAGE_NS}}}Unicode").text = txt
        kept += 1

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(ET.tostring(pcgts, encoding="unicode"), encoding="utf-8")
    return kept


def _parse_points_attr(raw: str) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    if not raw:
        return pts
    tokens = raw.replace(";", " ").strip().split()
    if all("," in t for t in tokens):
        for t in tokens:
            parts = t.split(",")
            if len(parts) >= 2:
                try:
                    pts.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    continue
    else:
        # ALTO flat space-separated coordinates: "x1 y1 x2 y2 ..."
        nums: list[float] = []
        for t in tokens:
            try:
                nums.append(float(t))
            except ValueError:
                continue
        for i in range(0, len(nums) - 1, 2):
            pts.append((nums[i], nums[i + 1]))
    return pts


def _find_paired_image(xml_path: Path, img_dir: Path | None = None, declared_name: str = "") -> Path | None:
    search_dirs = [d for d in (img_dir, xml_path.parent, xml_path.parent.parent) if d is not None and d.exists()]
    if declared_name:
        clean_name = Path(declared_name).name
        for d in search_dirs:
            cand = d / clean_name
            if cand.exists():
                return cand
    for d in search_dirs:
        for ext in IMG_EXTS:
            cand = d / f"{xml_path.stem}{ext}"
            if cand.exists():
                return cand
    return None


def convert_alto_to_page(
    input_dir: Path,
    output_dir: Path,
    img_dir: Path | None = None,
    unicode_norm: str = "NFC",
    max_width: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Convert ALTO v3/v4 XML + images into canonical PAGE-XML 2019 + JPEGs."""
    scrub_macos_junk(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    xmls = sorted(p for p in input_dir.rglob("*.xml") if not p.name.startswith("._"))

    n_pages = 0
    n_lines = 0
    skipped_missing_img = 0
    skipped_empty = 0

    for xp in xmls:
        if limit and n_pages >= limit:
            break
        try:
            root = ET.parse(xp).getroot()
        except Exception:
            skipped_empty += 1
            continue
        if "alto" not in root.tag.lower():
            continue

        # Locate declared source image name
        declared_img = ""
        for el in root.iter():
            if el.tag.endswith("fileName") and el.text:
                declared_img = el.text.strip()
                break
        img_path = _find_paired_image(xp, img_dir=img_dir, declared_name=declared_img)
        if img_path is None:
            skipped_missing_img += 1
            continue

        with Image.open(img_path) as im:
            stem = xp.stem
            dst_img_name = f"{stem}.jpg"
            w, h, scale = _save_image_maybe_downscale(im, output_dir / dst_img_name, max_width=max_width)

        lines: list[dict[str, Any]] = []
        for idx, tl in enumerate(el for el in root.iter() if el.tag.endswith("TextLine")):
            strings = [
                str(s.attrib.get("CONTENT") or "")
                for s in tl
                if s.tag.endswith("String") and s.attrib.get("CONTENT")
            ]
            txt = normalize_gt_text(" ".join(strings), form=unicode_norm)
            if not txt:
                continue

            poly_pts: list[tuple[float, float]] = []
            for ch in tl.iter():
                if ch.tag.endswith("Polygon") and ch.attrib.get("POINTS"):
                    poly_pts = _parse_points_attr(ch.attrib["POINTS"])
                    break
            if len(poly_pts) < 3:
                try:
                    x0 = float(tl.attrib.get("HPOS", 0))
                    y0 = float(tl.attrib.get("VPOS", 0))
                    bw = float(tl.attrib.get("WIDTH", 0))
                    bh = float(tl.attrib.get("HEIGHT", 0))
                    if bw > 1 and bh > 1:
                        poly_pts = [(x0, y0), (x0 + bw, y0), (x0 + bw, y0 + bh), (x0, y0 + bh)]
                except ValueError:
                    continue
            if len(poly_pts) < 3:
                continue

            bl_pts = _parse_points_attr(tl.attrib.get("BASELINE", ""))
            poly_clamped = _clamp_points(poly_pts, w, h, scale=scale)
            bl_clamped = _clamp_points(bl_pts, w, h, scale=scale) if len(bl_pts) >= 2 else _synth_baseline_from_poly(poly_clamped)
            lines.append(
                {
                    "id": tl.attrib.get("ID") or f"l_{idx:04d}",
                    "text": txt,
                    "polygon": poly_clamped,
                    "baseline": bl_clamped,
                }
            )

        if not lines:
            skipped_empty += 1
            (output_dir / dst_img_name).unlink(missing_ok=True)
            continue

        kept = _write_pagexml(output_dir / f"{stem}.xml", dst_img_name, w, h, lines, creator="Rediscover-ALTO-to-PAGE")
        n_pages += 1
        n_lines += kept

    return {
        "format": "alto_xml",
        "pages_converted": n_pages,
        "lines_converted": n_lines,
        "skipped_missing_img": skipped_missing_img,
        "skipped_empty": skipped_empty,
        "output_dir": str(output_dir),
    }


def convert_cvat_to_page(
    cvat_xml: Path,
    img_dir: Path,
    output_dir: Path,
    unicode_norm: str = "NFC",
    max_width: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Convert CVAT-for-images XML annotations (polygon/polyline/box with text attribute) to PAGE-XML."""
    output_dir.mkdir(parents=True, exist_ok=True)
    root = ET.parse(cvat_xml).getroot()
    n_pages = 0
    n_lines = 0
    skipped_missing_img = 0

    for img_el in root.findall(".//image"):
        if limit and n_pages >= limit:
            break
        raw_name = str(img_el.attrib.get("name") or "").strip()
        if not raw_name:
            continue
        img_path = img_dir / Path(raw_name).name
        if not img_path.exists():
            cands = list(img_dir.rglob(Path(raw_name).name))
            img_path = cands[0] if cands else None
        if img_path is None or not img_path.exists():
            skipped_missing_img += 1
            continue

        stem = img_path.stem
        dst_img_name = f"{stem}.jpg"
        with Image.open(img_path) as im:
            w, h, scale = _save_image_maybe_downscale(im, output_dir / dst_img_name, max_width=max_width)

        lines: list[dict[str, Any]] = []
        for idx, shape in enumerate(list(img_el)):
            tag = shape.tag.lower()
            if tag not in {"polygon", "box", "polyline"}:
                continue
            txt = ""
            for attr in shape.findall("attribute"):
                if str(attr.attrib.get("name") or "").lower() in {"text", "transcription", "unicode", "value"}:
                    txt = normalize_gt_text(attr.text or "", form=unicode_norm)
                    if txt:
                        break
            if not txt:
                continue

            if tag == "box":
                x0 = float(shape.attrib["xtl"])
                y0 = float(shape.attrib["ytl"])
                x1 = float(shape.attrib["xbr"])
                y1 = float(shape.attrib["ybr"])
                poly_pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                bl_pts: list[tuple[float, float]] = []
            elif tag == "polygon":
                poly_pts = _parse_points_attr(shape.attrib.get("points", ""))
                bl_pts = []
            else:
                bl_pts = _parse_points_attr(shape.attrib.get("points", ""))
                if len(bl_pts) < 2:
                    continue
                xs = [p[0] for p in bl_pts]
                ys = [p[1] for p in bl_pts]
                pad_y = max(10.0, 0.025 * h)
                poly_pts = [
                    (min(xs), max(0.0, min(ys) - pad_y)),
                    (max(xs), max(0.0, min(ys) - pad_y)),
                    (max(xs), min(float(h - 1), max(ys) + pad_y * 0.4)),
                    (min(xs), min(float(h - 1), max(ys) + pad_y * 0.4)),
                ]

            if len(poly_pts) < 3:
                continue
            poly_clamped = _clamp_points(poly_pts, w, h, scale=scale)
            bl_clamped = _clamp_points(bl_pts, w, h, scale=scale) if len(bl_pts) >= 2 else _synth_baseline_from_poly(poly_clamped)
            lines.append({"id": f"l_{idx:04d}", "text": txt, "polygon": poly_clamped, "baseline": bl_clamped})

        if not lines:
            (output_dir / dst_img_name).unlink(missing_ok=True)
            continue
        kept = _write_pagexml(output_dir / f"{stem}.xml", dst_img_name, w, h, lines, creator="Rediscover-CVAT-to-PAGE")
        n_pages += 1
        n_lines += kept

    return {
        "format": "cvat_xml",
        "pages_converted": n_pages,
        "lines_converted": n_lines,
        "skipped_missing_img": skipped_missing_img,
        "output_dir": str(output_dir),
    }


def convert_line_pairs_to_page(
    input_dir: Path,
    output_dir: Path,
    unicode_norm: str = "NFC",
    max_width: int | None = 1600,
    limit: int | None = None,
) -> dict[str, Any]:
    """Convert line-crop image + `.gt.txt`/`.txt` pairs into canonical single-line PAGE-XML 2019."""
    scrub_macos_junk(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS and not p.name.startswith("._")
    )

    n_lines = 0
    skipped_no_gt = 0
    for idx, ip in enumerate(imgs):
        if limit and n_lines >= limit:
            break
        gt_path = None
        for cand in (
            ip.with_suffix(".gt.txt"),
            ip.parent / f"{ip.stem}.gt.txt",
            ip.with_suffix(".txt"),
        ):
            if cand.exists():
                gt_path = cand
                break
        if gt_path is None:
            skipped_no_gt += 1
            continue
        txt = normalize_gt_text(gt_path.read_text(encoding="utf-8", errors="replace"), form=unicode_norm)
        if not txt:
            skipped_no_gt += 1
            continue

        rel_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{ip.parent.name}_{ip.stem}") if ip.parent != input_dir else ip.stem
        stem = f"{rel_slug}_{idx:05d}" if (output_dir / f"{rel_slug}.xml").exists() else rel_slug
        dst_img_name = f"{stem}.jpg"
        try:
            with Image.open(ip) as im:
                w, h, _scale = _save_image_maybe_downscale(im, output_dir / dst_img_name, max_width=max_width)
        except Exception:
            skipped_no_gt += 1
            continue

        poly = [(0, 0), (max(1, w - 1), 0), (max(1, w - 1), max(1, h - 1)), (0, max(1, h - 1))]
        bl = _synth_baseline_from_poly(poly, y_frac=0.78)
        _write_pagexml(
            output_dir / f"{stem}.xml",
            dst_img_name,
            w,
            h,
            [{"id": "l_0000", "text": txt, "polygon": poly, "baseline": bl}],
            creator="Rediscover-LinePairs-to-PAGE",
        )
        n_lines += 1

    return {
        "format": "line_pairs",
        "pages_converted": n_lines,
        "lines_converted": n_lines,
        "skipped_no_gt": skipped_no_gt,
        "output_dir": str(output_dir),
    }


def convert_parquet_lines_to_page(
    input_dir: Path,
    output_dir: Path,
    unicode_norm: str = "NFC",
    max_width: int | None = 1600,
    limit: int | None = None,
) -> dict[str, Any]:
    """Convert HuggingFace Parquet HTR shards (single-line OR Nomikos page+line) into PAGE-XML 2019."""
    import pyarrow.parquet as pq

    output_dir.mkdir(parents=True, exist_ok=True)
    # Detect Nomikos paired pages+lines layout first
    pages_pq = input_dir / "data" / "pages" / "train-00000-of-00001.parquet"
    lines_pq = input_dir / "data" / "lines" / "train-00000-of-00001.parquet"
    if pages_pq.exists() and lines_pq.exists():
        pt = pq.read_table(pages_pq)
        lt = pq.read_table(lines_pq)
        lines_by_page: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for i in range(lt.num_rows):
            ms = str(lt["manuscript"][i].as_py())
            pidx = int(lt["page_index"][i].as_py())
            lines_by_page.setdefault((ms, pidx), []).append(
                {
                    "line_index": int(lt["line_index"][i].as_py()),
                    "text": normalize_gt_text(str(lt["text"][i].as_py() or ""), form=unicode_norm),
                    "polygon": lt["polygon"][i].as_py(),
                    "baseline": lt["baseline"][i].as_py(),
                    "bbox": lt["bbox"][i].as_py(),
                }
            )
        n_pages = 0
        n_lines = 0
        for i in range(pt.num_rows):
            if limit and n_pages >= limit:
                break
            ms = str(pt["manuscript"][i].as_py())
            pidx = int(pt["page_index"][i].as_py())
            img_obj = pt["image"][i].as_py()
            stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{ms}_{pidx:04d}")
            dst_img_name = f"{stem}.jpg"
            if isinstance(img_obj, dict) and img_obj.get("bytes"):
                im = Image.open(io.BytesIO(img_obj["bytes"]))
            else:
                cands = sorted((input_dir / "images" / ms).glob(f"{pidx:04d}.*"))
                if not cands:
                    continue
                im = Image.open(cands[0])
            with im:
                w, h, scale = _save_image_maybe_downscale(im, output_dir / dst_img_name, max_width=max_width)
            plines = sorted(lines_by_page.get((ms, pidx), []), key=lambda x: x["line_index"])
            out_lines: list[dict[str, Any]] = []
            for li, row in enumerate(plines):
                if not row["text"]:
                    continue
                poly = row["polygon"] or []
                bl = row["baseline"] or []
                if len(poly) >= 3:
                    poly_pts = [(float(p[0]), float(p[1])) for p in poly]
                elif row["bbox"] and len(row["bbox"]) == 4:
                    x0, y0, x1, y1 = [float(v) for v in row["bbox"]]
                    poly_pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                else:
                    continue
                poly_clamped = _clamp_points(poly_pts, w, h, scale=scale)
                bl_clamped = (
                    _clamp_points([(float(p[0]), float(p[1])) for p in bl], w, h, scale=scale)
                    if len(bl) >= 2
                    else _synth_baseline_from_poly(poly_clamped)
                )
                out_lines.append({"id": f"l_{li:04d}", "text": row["text"], "polygon": poly_clamped, "baseline": bl_clamped})
            if not out_lines:
                (output_dir / dst_img_name).unlink(missing_ok=True)
                continue
            n_lines += _write_pagexml(output_dir / f"{stem}.xml", dst_img_name, w, h, out_lines, creator="Rediscover-Nomikos-to-PAGE")
            n_pages += 1
        return {
            "format": "parquet_nomikos",
            "pages_converted": n_pages,
            "lines_converted": n_lines,
            "output_dir": str(output_dir),
        }

    # Generic single-line parquet shards
    pqs = sorted(p for p in input_dir.rglob("*.parquet") if not p.name.startswith("._"))
    n_lines = 0
    for pq_path in pqs:
        if limit and n_lines >= limit:
            break
        tbl = pq.read_table(pq_path)
        cols = set(tbl.column_names)
        img_col = next((c for c in ("image", "img", "line_image") if c in cols), None)
        txt_col = next((c for c in ("text", "transcription", "label", "gt", "ground_truth") if c in cols), None)
        if not img_col or not txt_col:
            continue
        for i in range(tbl.num_rows):
            if limit and n_lines >= limit:
                break
            txt = normalize_gt_text(str(tbl[txt_col][i].as_py() or ""), form=unicode_norm)
            if not txt:
                continue
            img_obj = tbl[img_col][i].as_py()
            raw_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else (img_obj if isinstance(img_obj, (bytes, bytearray)) else None)
            if not raw_bytes:
                continue
            stem = f"{pq_path.stem}_{i:06d}"
            dst_img_name = f"{stem}.jpg"
            try:
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    w, h, _scale = _save_image_maybe_downscale(im, output_dir / dst_img_name, max_width=max_width)
            except Exception:
                continue
            poly = [(0, 0), (max(1, w - 1), 0), (max(1, w - 1), max(1, h - 1)), (0, max(1, h - 1))]
            bl = _synth_baseline_from_poly(poly, y_frac=0.78)
            _write_pagexml(
                output_dir / f"{stem}.xml",
                dst_img_name,
                w,
                h,
                [{"id": "l_0000", "text": txt, "polygon": poly, "baseline": bl}],
                creator="Rediscover-Parquet-to-PAGE",
            )
            n_lines += 1

    return {
        "format": "parquet_lines",
        "pages_converted": n_lines,
        "lines_converted": n_lines,
        "output_dir": str(output_dir),
    }
