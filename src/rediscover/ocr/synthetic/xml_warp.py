"""Exact PageXML & ALTO v3/v4 parser, polygon extractor, and coupled geometry warper.

Ensures every `<TextLine>`, `<Baseline>`, `<Word>`, `<String>`, and `<TextRegion>/<TextBlock>`
polygon is densified and mapped through the exact same forward displacement field and affine
transform applied to the image — so Kraken HTR and `blla` segmentation labels never drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import xml.etree.ElementTree as ET

import numpy as np


@dataclass
class LineGeom:
    """Extracted line polygon and optional baseline in source image pixel coordinates."""

    line_id: str
    polygon: np.ndarray  # (N, 2) float32
    baseline: np.ndarray | None  # (M, 2) float32 or None
    text: str


@dataclass
class ParsedAnnotation:
    """Loaded PageXML or ALTO XML document ready for geometry inspection & warping."""

    fmt: str  # "page" | "alto"
    tree: ET.ElementTree
    ns_uri: str
    image_filename: str
    width: int
    height: int
    lines: list[LineGeom]


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _extract_ns(tag: str) -> str:
    if tag.startswith("{") and "}" in tag:
        return tag[1 : tag.index("}")]
    return ""


def _parse_page_points(pts_str: str) -> np.ndarray:
    pts: list[list[float]] = []
    for tok in (pts_str or "").strip().split():
        if "," not in tok:
            continue
        x_s, y_s = tok.split(",", 1)
        pts.append([float(x_s), float(y_s)])
    return np.array(pts, dtype=np.float32) if pts else np.zeros((0, 2), dtype=np.float32)


def _format_page_points(pts: np.ndarray) -> str:
    if pts.size == 0:
        return ""
    return " ".join(f"{int(round(float(x)))},{int(round(float(y)))}" for x, y in pts)


def _parse_alto_points(pts_str: str) -> np.ndarray:
    toks = (pts_str or "").replace(",", " ").strip().split()
    if len(toks) < 2:
        return np.zeros((0, 2), dtype=np.float32)
    vals = [float(t) for t in toks[: (len(toks) // 2) * 2]]
    return np.array(vals, dtype=np.float32).reshape(-1, 2)


def _format_alto_points(pts: np.ndarray) -> str:
    if pts.size == 0:
        return ""
    return " ".join(f"{int(round(float(x)))} {int(round(float(y)))}" for x, y in pts)


def _bbox_to_poly(hpos: float, vpos: float, width: float, height: float) -> np.ndarray:
    return np.array(
        [
            [hpos, vpos],
            [hpos + width, vpos],
            [hpos + width, vpos + height],
            [hpos, vpos + height],
        ],
        dtype=np.float32,
    )


def densify_polyline(pts: np.ndarray, *, max_step: float = 12.0, closed: bool = False) -> np.ndarray:
    """Subdivide long segments before nonlinear warping so warped baselines/polygons hug curves."""
    if pts.shape[0] < 2:
        return pts.copy()
    out: list[np.ndarray] = []
    n = pts.shape[0]
    seg_count = n if closed else (n - 1)
    for i in range(seg_count):
        a = pts[i]
        b = pts[(i + 1) % n]
        dist = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        steps = max(1, int(np.ceil(dist / max(2.0, max_step))))
        for s in range(steps):
            t = s / float(steps)
            out.append((1.0 - t) * a + t * b)
    if not closed:
        out.append(pts[-1])
    return np.stack(out, axis=0).astype(np.float32)


def load_xml_annotation(xml_path: str | Path) -> ParsedAnnotation:
    """Parse a PageXML (`PcGts`) or ALTO (`alto`) file and extract line geometry."""
    p = Path(xml_path)
    tree = ET.parse(p)
    root = tree.getroot()
    ns_uri = _extract_ns(root.tag)
    root_name = _local_tag(root.tag).lower()

    if root_name == "pcgts":
        fmt = "page"
    elif root_name == "alto":
        fmt = "alto"
    else:
        raise ValueError(f"Unsupported XML root tag `{root.tag}` in {p}")

    lines: list[LineGeom] = []
    img_name = ""
    width = 0
    height = 0

    if fmt == "page":
        page_el = next((el for el in root.iter() if _local_tag(el.tag) == "Page"), None)
        if page_el is not None:
            img_name = page_el.attrib.get("imageFilename", "")
            width = int(round(float(page_el.attrib.get("imageWidth", "0") or 0)))
            height = int(round(float(page_el.attrib.get("imageHeight", "0") or 0)))
        for tl in root.iter():
            if _local_tag(tl.tag) != "TextLine":
                continue
            coords_el = next((c for c in tl if _local_tag(c.tag) == "Coords"), None)
            base_el = next((c for c in tl if _local_tag(c.tag) == "Baseline"), None)
            poly = _parse_page_points(coords_el.attrib.get("points", "")) if coords_el is not None else np.zeros((0, 2), np.float32)
            base = _parse_page_points(base_el.attrib.get("points", "")) if base_el is not None else None
            # Extract line text (direct TextEquiv/Unicode or joined Word/TextEquiv/Unicode)
            text = ""
            for ch in tl:
                if _local_tag(ch.tag) == "TextEquiv":
                    uni = next((u for u in ch if _local_tag(u.tag) == "Unicode"), None)
                    if uni is not None and uni.text:
                        text = uni.text
                        break
            if not text:
                words: list[str] = []
                for ch in tl:
                    if _local_tag(ch.tag) == "Word":
                        for sub in ch.iter():
                            if _local_tag(sub.tag) == "Unicode" and sub.text:
                                words.append(sub.text)
                                break
                text = " ".join(words)
            if poly.shape[0] >= 3:
                lines.append(LineGeom(line_id=tl.attrib.get("id", ""), polygon=poly, baseline=base, text=text))
    else:  # alto
        fn_el = next((el for el in root.iter() if _local_tag(el.tag) == "fileName"), None)
        if fn_el is not None and fn_el.text:
            img_name = fn_el.text.strip()
        page_el = next((el for el in root.iter() if _local_tag(el.tag) == "Page"), None)
        if page_el is not None:
            width = int(round(float(page_el.attrib.get("WIDTH", "0") or 0)))
            height = int(round(float(page_el.attrib.get("HEIGHT", "0") or 0)))
        for tl in root.iter():
            if _local_tag(tl.tag) != "TextLine":
                continue
            poly = np.zeros((0, 2), np.float32)
            for ch in tl:
                if _local_tag(ch.tag) == "Shape":
                    poly_el = next((p_el for p_el in ch if _local_tag(p_el.tag) == "Polygon"), None)
                    if poly_el is not None:
                        poly = _parse_alto_points(poly_el.attrib.get("POINTS", ""))
                        break
            if poly.shape[0] < 3 and all(k in tl.attrib for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT")):
                poly = _bbox_to_poly(
                    float(tl.attrib["HPOS"]),
                    float(tl.attrib["VPOS"]),
                    float(tl.attrib["WIDTH"]),
                    float(tl.attrib["HEIGHT"]),
                )
            base_str = tl.attrib.get("BASELINE", "")
            base = _parse_alto_points(base_str) if base_str else None
            tokens = [ch.attrib.get("CONTENT", "") for ch in tl if _local_tag(ch.tag) == "String"]
            text = " ".join(t for t in tokens if t)
            if poly.shape[0] >= 3:
                lines.append(LineGeom(line_id=tl.attrib.get("ID", ""), polygon=poly, baseline=base, text=text))

    return ParsedAnnotation(
        fmt=fmt,
        tree=tree,
        ns_uri=ns_uri,
        image_filename=img_name,
        width=width,
        height=height,
        lines=lines,
    )


def map_points_affine(pts: np.ndarray, affine_2x3: np.ndarray) -> np.ndarray:
    """Apply a 2x3 OpenCV affine matrix to Nx2 points."""
    arr = np.asarray(pts, dtype=np.float32)
    if arr.size == 0:
        return arr.reshape(0, 2)
    m = np.asarray(affine_2x3, dtype=np.float32)
    ones = np.ones((arr.shape[0], 1), dtype=np.float32)
    hom = np.concatenate([arr, ones], axis=1)
    return (hom @ m.T).astype(np.float32)


def warp_and_save_xml(
    ann: ParsedAnnotation,
    out_xml_path: str | Path,
    *,
    out_image_filename: str,
    new_width: int,
    new_height: int,
    point_mapper: Callable[[np.ndarray], np.ndarray],
    densify_step: float = 12.0,
) -> list[np.ndarray]:
    """Warp all coordinates in `ann` through `point_mapper` and write clean UTF-8 XML.

    Returns the list of warped `<TextLine>` polygons (useful for QC overlay & Tier-2 masks).
    """
    # Deep-copy via serialize/reparse so caller's ParsedAnnotation stays immutable
    root_copy = ET.fromstring(ET.tostring(ann.tree.getroot(), encoding="utf-8"))
    if ann.ns_uri:
        ET.register_namespace("", ann.ns_uri)

    warped_line_polys: list[np.ndarray] = []

    def _clamp(pts: np.ndarray) -> np.ndarray:
        if pts.size == 0:
            return pts
        out = pts.copy()
        out[:, 0] = np.clip(out[:, 0], 0.0, float(max(1, new_width - 1)))
        out[:, 1] = np.clip(out[:, 1], 0.0, float(max(1, new_height - 1)))
        return out

    def _map_poly(pts: np.ndarray, *, closed: bool) -> np.ndarray:
        if pts.shape[0] < 2:
            return _clamp(point_mapper(pts))
        dense = densify_polyline(pts, max_step=densify_step, closed=closed)
        return _clamp(point_mapper(dense))

    def _bbox_attrs(pts: np.ndarray) -> tuple[int, int, int, int]:
        x0 = int(round(float(pts[:, 0].min())))
        y0 = int(round(float(pts[:, 1].min())))
        x1 = int(round(float(pts[:, 0].max())))
        y1 = int(round(float(pts[:, 1].max())))
        return x0, y0, max(1, x1 - x0), max(1, y1 - y0)

    if ann.fmt == "page":
        for el in root_copy.iter():
            lname = _local_tag(el.tag)
            if lname == "Page":
                el.attrib["imageFilename"] = out_image_filename
                el.attrib["imageWidth"] = str(int(new_width))
                el.attrib["imageHeight"] = str(int(new_height))
            elif lname == "TextLine":
                for ch in el:
                    cname = _local_tag(ch.tag)
                    if cname == "Coords" and "points" in ch.attrib:
                        pts = _parse_page_points(ch.attrib["points"])
                        if pts.shape[0] >= 3:
                            wp = _map_poly(pts, closed=True)
                            ch.attrib["points"] = _format_page_points(wp)
                            warped_line_polys.append(wp)
                    elif cname == "Baseline" and "points" in ch.attrib:
                        pts = _parse_page_points(ch.attrib["points"])
                        if pts.shape[0] >= 2:
                            wp = _map_poly(pts, closed=False)
                            ch.attrib["points"] = _format_page_points(wp)
            elif lname in ("TextRegion", "Word", "Glyph", "PrintSpace", "Border"):
                for ch in el:
                    if _local_tag(ch.tag) == "Coords" and "points" in ch.attrib:
                        pts = _parse_page_points(ch.attrib["points"])
                        if pts.shape[0] >= 3:
                            ch.attrib["points"] = _format_page_points(_map_poly(pts, closed=True))
    else:  # alto
        for el in root_copy.iter():
            lname = _local_tag(el.tag)
            if lname == "fileName":
                el.text = out_image_filename
            elif lname == "Page":
                el.attrib["WIDTH"] = str(int(new_width))
                el.attrib["HEIGHT"] = str(int(new_height))
            elif lname == "PrintSpace":
                el.attrib["HPOS"] = "0"
                el.attrib["VPOS"] = "0"
                el.attrib["WIDTH"] = str(int(new_width))
                el.attrib["HEIGHT"] = str(int(new_height))
            elif lname in ("TextBlock", "TextLine"):
                shape_poly: np.ndarray | None = None
                for ch in el:
                    if _local_tag(ch.tag) == "Shape":
                        poly_el = next((p_el for p_el in ch if _local_tag(p_el.tag) == "Polygon"), None)
                        if poly_el is not None and "POINTS" in poly_el.attrib:
                            pts = _parse_alto_points(poly_el.attrib["POINTS"])
                            if pts.shape[0] >= 3:
                                wp = _map_poly(pts, closed=True)
                                poly_el.attrib["POINTS"] = _format_alto_points(wp)
                                shape_poly = wp
                                break
                if shape_poly is None and all(k in el.attrib for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT")):
                    box = _bbox_to_poly(
                        float(el.attrib["HPOS"]),
                        float(el.attrib["VPOS"]),
                        float(el.attrib["WIDTH"]),
                        float(el.attrib["HEIGHT"]),
                    )
                    shape_poly = _map_poly(box, closed=True)
                if shape_poly is not None:
                    hpos, vpos, bw, bh = _bbox_attrs(shape_poly)
                    el.attrib["HPOS"] = str(hpos)
                    el.attrib["VPOS"] = str(vpos)
                    el.attrib["WIDTH"] = str(bw)
                    el.attrib["HEIGHT"] = str(bh)
                    if lname == "TextLine":
                        warped_line_polys.append(shape_poly)
                if lname == "TextLine" and "BASELINE" in el.attrib:
                    bpts = _parse_alto_points(el.attrib["BASELINE"])
                    if bpts.shape[0] >= 2:
                        wb = _map_poly(bpts, closed=False)
                        el.attrib["BASELINE"] = _format_alto_points(wb)
            elif lname == "String":
                if all(k in el.attrib for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT")):
                    box = _bbox_to_poly(
                        float(el.attrib["HPOS"]),
                        float(el.attrib["VPOS"]),
                        float(el.attrib["WIDTH"]),
                        float(el.attrib["HEIGHT"]),
                    )
                    wbox = _map_poly(box, closed=True)
                    hpos, vpos, bw, bh = _bbox_attrs(wbox)
                    el.attrib["HPOS"] = str(hpos)
                    el.attrib["VPOS"] = str(vpos)
                    el.attrib["WIDTH"] = str(bw)
                    el.attrib["HEIGHT"] = str(bh)

    out_path = Path(out_xml_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root_copy).write(out_path, encoding="utf-8", xml_declaration=True)
    return warped_line_polys
