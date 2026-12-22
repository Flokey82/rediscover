"""Wave 7 Multi-Orientation, Multi-Origin & Curved-Line Synthetic Page Composer.

Composes realistic, zero-leakage archival manuscript pages from isolated human
ground-truth text lines (PAGE-XML, ALTO-XML, or line-pair directories) with:
  1. Analytic geometric line warping (`straight`, `arc`, `wave`, `perspective`)
     via exact closed-form inverse maps and `cv2.remap`, preserving exact curved
     baseline polylines and boundary polygons (sub-pixel centerline alignment).
  2. Seamless ink-only parchment transfer (`extract_ink_layer` +
     `composite_warped_line`) removing source paper backgrounds so zero
     rectangular crop-box seams appear on the target archival surface.
  3. Explicit multi-origin & multi-script mixing (Origin A main body vs Origin B/C
     margins, postscripts, 180-deg reuse replies, and wrapping curved glosses)
     with bounding-polygon collision avoidance.
  4. Kraken `blla_wave4_archival --resize fail`-compatible PAGE-XML 2019 output
     (`TextRegion` -> `structure {type:text;}`, `TextLine` -> `structure {type:default;}`),
     rich `.meta.json` sidecars, and color-coded visual QC overlays (`*_qc.jpg`).
"""

from __future__ import annotations

import json
import math
import random
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from rediscover.ocr.synth_lab.archival_defects import (
    ARCHIVAL_DEFECT_PROFILES,
    apply_3d_normal_lighting_and_curl,
    apply_conservation_artifacts,
    apply_iron_gall_pinholes,
    apply_microfilm_artifacts,
    apply_nontext_manuscript_elements,
    apply_palimpsest_undertext,
    apply_quill_dynamics_and_feathering,
)
from rediscover.ocr.synth_lab.layout_synth import (
    IMG_EXTS,
    PAGE_NS,
    _make_parchment_canvas,
    _read_bgr,
)

MULTI_ORIENT_RECIPES: tuple[str, ...] = (
    "straight_perp_margins",
    "diag_postscript",
    "genizah_reuse_180",
    "wrapping_arc_margins",
    "wavy_multi_origin",
)

WARP_KINDS: tuple[str, ...] = ("straight", "arc", "wave", "perspective")

# Historical ink chromaticities in BGR (OpenCV) order
INK_STYLES: dict[str, tuple[int, int, int]] = {
    "iron_gall_dark": (30, 36, 44),
    "iron_gall_brown": (46, 62, 82),
    "faded_sepia": (68, 86, 108),
    "carbon_black": (22, 24, 26),
    "faded_charcoal": (58, 62, 66),
    "vermilion_rubric": (38, 48, 158),
}

_GENERIC_SUBDIRS = {
    "extracted",
    "data",
    "pages",
    "page",
    "xml",
    "alto",
    "imgs",
    "img",
    "image",
    "images",
    "lines",
    "train",
    "val",
    "test",
    "gt",
}

_SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "hebrew": ((0x0590, 0x05FF),),
    "arabic": ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF)),
    "syriac": ((0x0700, 0x074F),),
    "greek": ((0x0370, 0x03FF), (0x1F00, 0x1FFF)),
    "coptic": ((0x2C80, 0x2CFF), (0x03E2, 0x03EF)),
    "armenian": ((0x0530, 0x058F),),
    "ethiopic": ((0x1200, 0x137F), (0x1380, 0x139F)),
    "devanagari": ((0x0900, 0x097F),),
    "cyrillic": ((0x0400, 0x052F),),
    "latin": ((0x0041, 0x024F), (0x1E00, 0x1EFF)),
}


@dataclass
class IsolatedLine:
    """An isolated ground-truth text line with local baseline & polygon geometry."""

    image_bgr: np.ndarray
    baseline: list[tuple[float, float]]
    polygon: list[tuple[float, float]]
    text: str
    origin_id: str
    script: str = "unknown"
    source_stem: str = ""
    line_id: str = ""


@dataclass
class WarpedLine:
    """Analytically warped isolated line crop + exact warped baseline & polygon."""

    image_bgr: np.ndarray
    valid_mask: np.ndarray
    baseline: list[tuple[float, float]]
    polygon: list[tuple[float, float]]
    warp_kind: str
    warp_params: dict[str, Any]
    text: str
    origin_id: str
    script: str = "unknown"
    source_stem: str = ""
    line_id: str = ""


@dataclass
class PlacedLine:
    """A line composited into full-page coordinates with full provenance metadata."""

    line_id: str
    region_id: str
    origin_id: str
    script: str
    zone_role: str
    angle_deg: float
    warp_kind: str
    warp_params: dict[str, Any]
    scale: float
    relative_scale: float
    ink_style: str
    source_stem: str
    baseline: list[tuple[int, int]]
    polygon: list[tuple[int, int]]
    text: str

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "line_id": self.line_id,
            "region_id": self.region_id,
            "origin_id": self.origin_id,
            "script": self.script,
            "zone_role": self.zone_role,
            "angle_deg": round(float(self.angle_deg), 2),
            "warp_kind": self.warp_kind,
            "warp_params": self.warp_params,
            "scale": round(float(self.scale), 4),
            "relative_scale": round(float(self.relative_scale), 3),
            "ink_style": self.ink_style,
            "source_stem": self.source_stem,
            "baseline": [[int(x), int(y)] for x, y in self.baseline],
            "coords": [[int(x), int(y)] for x, y in self.polygon],
            "text": self.text,
        }


def _norm_stem(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def infer_script_from_text(text: str) -> str:
    """Infer primary historical script label from Unicode code points in text."""
    counts: dict[str, int] = defaultdict(int)
    for ch in text or "":
        cp = ord(ch)
        for script_name, ranges in _SCRIPT_RANGES.items():
            if any(lo <= cp <= hi for lo, hi in ranges):
                counts[script_name] += 1
                break
    if not counts:
        return "unknown"
    return max(counts.items(), key=lambda kv: kv[1])[0]


def make_synthetic_isolated_line(
    text: str,
    *,
    origin_id: str = "synth_origin_a",
    script: str | None = None,
    width: int = 460,
    height: int = 60,
    bg_bgr: tuple[int, int, int] = (232, 236, 242),
    ink_bgr: tuple[int, int, int] = (28, 30, 34),
    baseline_y_frac: float = 0.74,
    draw_baseline_bar: bool = False,
    line_id: str = "synth_l0",
    source_stem: str = "synth_src",
) -> IsolatedLine:
    """Create an in-memory synthetic IsolatedLine (fast deterministic helper for tests)."""
    img = np.full((height, width, 3), bg_bgr, dtype=np.uint8)
    yb = float(round(baseline_y_frac * (height - 1)))
    if draw_baseline_bar:
        # Solid ink band centered exactly on yb for sub-pixel warp verification
        cv2.line(img, (10, int(round(yb))), (width - 11, int(round(yb))), ink_bgr, thickness=3, lineType=cv2.LINE_AA)
    else:
        cv2.putText(
            img,
            text[:48],
            (12, int(round(yb))),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.45, min(1.0, height / 72.0)),
            ink_bgr,
            2,
            cv2.LINE_AA,
        )
    baseline = [(10.0, yb), (float(width - 11), yb)]
    polygon = [
        (4.0, 4.0),
        (float(width - 5), 4.0),
        (float(width - 5), float(height - 5)),
        (4.0, float(height - 5)),
    ]
    return IsolatedLine(
        image_bgr=img,
        baseline=baseline,
        polygon=polygon,
        text=text,
        origin_id=origin_id,
        script=script or infer_script_from_text(text),
        source_stem=source_stem,
        line_id=line_id,
    )


def load_eval_exclude_stems(eval_root: Path = Path("data/eval")) -> set[str]:
    """Collect all held-out eval pack stems (raw + normalized) for zero-leakage quarantine."""
    from rediscover.ocr.datasets.preflight import collect_eval_quarantine_index

    idx = collect_eval_quarantine_index(eval_root=eval_root)
    return set(idx.get("stems") or set()) | set(idx.get("norm_stems") or set())


def _build_exclude_lookup(exclude_stems: set[str] | None) -> tuple[set[str], set[str]]:
    raw_ex: set[str] = set()
    norm_ex: set[str] = set()
    if not exclude_stems:
        return raw_ex, norm_ex
    for s in exclude_stems:
        sl = str(s or "").strip().lower()
        if not sl:
            continue
        raw_ex.add(sl)
        # Also strip extension if a filename was passed
        if "." in sl:
            raw_ex.add(Path(sl).stem.lower())
        ns = _norm_stem(sl)
        if len(ns) >= 5:
            norm_ex.add(ns)
    return raw_ex, norm_ex


def _is_stem_excluded(stem: str, raw_ex: set[str], norm_ex: set[str]) -> bool:
    if not raw_ex and not norm_ex:
        return False
    sl = stem.lower()
    if sl in raw_ex:
        return True
    ns = _norm_stem(sl)
    if len(ns) >= 5 and ns in norm_ex:
        return True
    return False


def _parse_points_str(s: str) -> list[tuple[float, float]]:
    """Parse either 'x1,y1 x2,y2' (PAGE-XML / ALTO v4) or 'x1 y1 x2 y2' (ALTO)."""
    pts: list[tuple[float, float]] = []
    tokens = (s or "").strip().split()
    if not tokens:
        return pts
    if "," in tokens[0]:
        for tok in tokens:
            if "," not in tok:
                continue
            parts = tok.split(",")
            try:
                pts.append((float(parts[0]), float(parts[1])))
            except (ValueError, IndexError):
                continue
    else:
        nums: list[float] = []
        for tok in tokens:
            try:
                nums.append(float(tok))
            except ValueError:
                continue
        for i in range(0, len(nums) - 1, 2):
            pts.append((nums[i], nums[i + 1]))
    return pts


def _derive_origin_id(file_path: Path, source_root: Path, multi_root: bool) -> str:
    """Derive a stable manuscript/corpus origin identifier for a loaded file."""
    try:
        rel = file_path.relative_to(source_root)
    except ValueError:
        return source_root.name
    meaningful = [p for p in rel.parts[:-1] if p.lower() not in _GENERIC_SUBDIRS]
    if multi_root:
        return source_root.name
    if meaningful:
        return meaningful[0]
    return source_root.name


def _index_source_images(source_root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    by_name: dict[str, Path] = {}
    by_stem: dict[str, Path] = {}
    for fp in source_root.rglob("*"):
        if not fp.is_file() or fp.name.startswith("._") or fp.suffix.lower() not in IMG_EXTS:
            continue
        by_name.setdefault(fp.name.lower(), fp)
        by_stem.setdefault(fp.stem.lower(), fp)
    return by_name, by_stem


def _resolve_xml_image(
    xml_path: Path,
    img_filename: str,
    by_name: dict[str, Path],
    by_stem: dict[str, Path],
) -> Path | None:
    if img_filename:
        base_name = Path(img_filename).name
        direct = xml_path.parent / base_name
        if direct.exists():
            return direct
        if base_name.lower() in by_name:
            return by_name[base_name.lower()]
        if Path(base_name).stem.lower() in by_stem:
            return by_stem[Path(base_name).stem.lower()]
    for ext in IMG_EXTS:
        cand = xml_path.parent / f"{xml_path.stem}{ext}"
        if cand.exists():
            return cand
    return by_stem.get(xml_path.stem.lower())


def _extract_lines_from_xml(xml_path: Path) -> tuple[str, list[dict[str, Any]]]:
    """Parse both PAGE-XML 2019 and ALTO-XML line geometries + transcriptions."""
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return "", []

    tag_l = root.tag.lower()
    out_lines: list[dict[str, Any]] = []
    img_filename = ""

    if "alto" in tag_l:
        for fn in root.iter():
            if fn.tag.endswith("fileName") and fn.text:
                img_filename = fn.text.strip()
                break
        for idx, tl in enumerate(el for el in root.iter() if el.tag.endswith("TextLine")):
            words = [
                str(ch.attrib.get("CONTENT") or "").strip()
                for ch in tl
                if ch.tag.endswith("String") and ch.attrib.get("CONTENT")
            ]
            txt = " ".join(w for w in words if w).strip()
            if not txt:
                continue
            poly: list[tuple[float, float]] = []
            for ch in tl.iter():
                if ch.tag.endswith("Polygon") and ch.attrib.get("POINTS"):
                    poly = _parse_points_str(ch.attrib["POINTS"])
                    break
            if len(poly) < 3:
                try:
                    x = float(tl.attrib["HPOS"])
                    y = float(tl.attrib["VPOS"])
                    w = float(tl.attrib["WIDTH"])
                    h = float(tl.attrib["HEIGHT"])
                    poly = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
                except (KeyError, ValueError):
                    continue
            bl = _parse_points_str(tl.attrib.get("BASELINE") or "")
            out_lines.append(
                {
                    "line_id": tl.attrib.get("ID") or f"{xml_path.stem}_l{idx}",
                    "text": txt,
                    "polygon": poly,
                    "baseline": bl,
                }
            )
        return img_filename, out_lines

    # PAGE-XML
    page_el = next((el for el in root.iter() if el.tag.endswith("Page")), None)
    if page_el is not None:
        img_filename = (page_el.attrib.get("imageFilename") or "").strip()
    for idx, tl in enumerate(el for el in root.iter() if el.tag.endswith("TextLine")):
        txt = ""
        poly = []
        bl = []
        for ch in tl:
            if ch.tag.endswith("Coords") and ch.attrib.get("points"):
                poly = _parse_points_str(ch.attrib["points"])
            elif ch.tag.endswith("Baseline") and ch.attrib.get("points"):
                bl = _parse_points_str(ch.attrib["points"])
            elif ch.tag.endswith("TextEquiv"):
                for u in ch:
                    if u.tag.endswith("Unicode") and u.text:
                        txt = u.text.strip()
                        break
        if not txt or len(poly) < 3:
            continue
        out_lines.append(
            {
                "line_id": tl.attrib.get("id") or f"{xml_path.stem}_l{idx}",
                "text": txt,
                "polygon": poly,
                "baseline": bl,
            }
        )
    return img_filename, out_lines


def _prune_neighbor_line_bleed(
    crop: np.ndarray,
    poly_mask: np.ndarray,
    local_bl: list[tuple[float, float]],
    bg_fill: np.ndarray,
) -> np.ndarray:
    """Conservatively prune only obvious neighbor-line bleed well outside the diacritic halo.

    Strictly protects Arabic i'jam dots, Hebrew niqqud, Syriac vowel/seyame dots, and Greek
    accents/superscripts by keeping a generous diacritic halo around the main text band and
    only pruning components that are either:
      1. Severed across the outer top/bottom polygon cut edge outside the diacritic halo, OR
      2. Stranded far beyond the diacritic halo across a wide empty vertical gap.
    """
    ch, cw = crop.shape[:2]
    if ch < 18 or cw < 18 or not np.any(poly_mask > 0):
        return crop

    # Build per-column baseline y(x)
    bl_sorted = sorted(local_bl, key=lambda p: p[0])
    bx = np.asarray([p[0] for p in bl_sorted], dtype=np.float32)
    by = np.asarray([p[1] for p in bl_sorted], dtype=np.float32)
    xs_all = np.arange(cw, dtype=np.float32)
    if len(bx) >= 2 and float(bx[-1] - bx[0]) > 1e-3:
        bl_y_col = np.interp(xs_all, bx, by).astype(np.float32)
    else:
        bl_y_col = np.full(cw, float(by[0]) if len(by) else 0.72 * ch, dtype=np.float32)

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_lum = float(0.114 * bg_fill[0] + 0.587 * bg_fill[1] + 0.299 * bg_fill[2])
    in_vals = gray[poly_mask > 0]
    p85 = float(np.percentile(in_vals, 85)) if in_vals.size else bg_lum
    p15 = float(np.percentile(in_vals, 15)) if in_vals.size else bg_lum
    contrast = max(12.0, p85 - p15)
    ink_thresh = p85 - max(14.0, 0.28 * contrast)
    ink_bin = ((gray < ink_thresh) & (poly_mask > 0)).astype(np.uint8)
    if int(np.count_nonzero(ink_bin)) < 12:
        return crop

    ys_ink, xs_ink = np.nonzero(ink_bin)
    y_rel = ys_ink.astype(np.float32) - bl_y_col[xs_ink]
    body_q20, body_q80 = np.percentile(y_rel, [20, 80])
    body_span = max(10.0, float(body_q80 - body_q20))

    # Core letter band + generous protected diacritic halo (niqqud, i'jam dots, accents, seyame)
    core_top = float(body_q20) - 0.50 * body_span
    core_bot = float(body_q80) + 0.45 * body_span
    halo_top = float(body_q20) - 1.15 * body_span
    halo_bot = float(body_q80) + 0.95 * body_span

    # Per-column polygon top and bottom rim y-coordinates
    poly_bool = poly_mask > 0
    has_col = np.any(poly_bool, axis=0)
    top_rim = np.where(has_col, np.argmax(poly_bool, axis=0), 0)
    bot_rim = np.where(has_col, (ch - 1) - np.argmax(poly_bool[::-1, :], axis=0), ch - 1)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(ink_bin, connectivity=8)
    if n_labels <= 1:
        return crop

    core_mask = np.zeros_like(ink_bin)
    comp_meta: list[tuple[int, int, int, int, int, float, float, int, int]] = []
    for lbl in range(1, n_labels):
        lx = int(stats[lbl, cv2.CC_STAT_LEFT])
        ly = int(stats[lbl, cv2.CC_STAT_TOP])
        lw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        lh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx = int(max(0, min(cw - 1, round(float(centroids[lbl, 0])))))
        bl_here = float(bl_y_col[cx])
        top_rel = float(ly) - bl_here
        bot_rel = float(ly + lh - 1) - bl_here

        sub_ys, sub_xs = np.nonzero(labels[ly : ly + lh, lx : lx + lw] == lbl)
        sub_ys = sub_ys + ly
        sub_xs = sub_xs + lx
        top_rim_hits = int(np.count_nonzero(sub_ys <= top_rim[sub_xs] + 1))
        bot_rim_hits = int(np.count_nonzero(sub_ys >= bot_rim[sub_xs] - 1))

        if (bot_rel >= core_top) and (top_rel <= core_bot):
            core_mask[sub_ys, sub_xs] = 1
        comp_meta.append((lbl, lx, ly, lw, lh, top_rel, bot_rel, top_rim_hits, bot_rim_hits))

    if not np.any(core_mask):
        return crop

    prune_mask = np.zeros_like(ink_bin)
    gap_far = max(7.0, 0.55 * body_span)

    for lbl, lx, ly, lw, lh, top_rel, bot_rel, top_rim_hits, bot_rim_hits in comp_meta:
        # Never prune anything touching the core letter band
        if (bot_rel >= core_top) and (top_rel <= core_bot):
            continue

        is_far_below = top_rel > halo_bot
        is_far_above = bot_rel < halo_top

        # Rule 1: Clearly severed neighbor-line stroke cut by outer top/bottom rim AND well outside diacritic zone
        severed_bot = (bot_rim_hits >= 4) and (top_rel > core_bot + 0.50 * body_span)
        severed_top = (top_rim_hits >= 4) and (bot_rel < core_top - 0.55 * body_span)
        if severed_bot or severed_top:
            prune_mask[labels == lbl] = 1
            continue

        # Rule 2: Stranded far outside the diacritic halo across a wide vertical white gap
        if not (is_far_below or is_far_above):
            continue

        x_pad = max(8, lw // 2)
        wx0, wx1 = max(0, lx - x_pad), min(cw, lx + lw + x_pad)
        local_core_ys = np.nonzero(core_mask[:, wx0:wx1])[0]
        if local_core_ys.size == 0:
            local_core_ys = np.nonzero(core_mask)[0]

        if is_far_below:
            v_gap = float(ly) - float(np.percentile(local_core_ys, 94))
            if v_gap >= gap_far:
                prune_mask[labels == lbl] = 1
        elif is_far_above:
            v_gap = float(np.percentile(local_core_ys, 6)) - float(ly + lh - 1)
            if v_gap >= gap_far * 1.15:
                prune_mask[labels == lbl] = 1

    if np.any(prune_mask):
        dil = cv2.dilate(prune_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
        out = crop.copy()
        out[dil > 0] = bg_fill
        return out
    return crop


def _crop_isolated_line_from_page(
    bgr: np.ndarray,
    poly_pts: list[tuple[float, float]],
    bl_pts: list[tuple[float, float]],
    *,
    pad_px: int = 4,
    min_line_width: int = 36,
    min_line_height: int = 16,
    max_aspect_ratio: float = 40.0,
) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]] | None:
    """Crop a single line tightly from a full page and prune adjacent-line ink bleed."""
    H, W = bgr.shape[:2]
    all_pts = list(poly_pts) + list(bl_pts)
    xs = [max(0.0, min(float(W - 1), p[0])) for p in all_pts]
    ys = [max(0.0, min(float(H - 1), p[1])) for p in all_pts]
    x0 = max(0, int(math.floor(min(xs))) - pad_px)
    y0 = max(0, int(math.floor(min(ys))) - pad_px)
    x1 = min(W, int(math.ceil(max(xs))) + pad_px + 1)
    y1 = min(H, int(math.ceil(max(ys))) + pad_px + 1)
    cw, ch = x1 - x0, y1 - y0
    if cw < min_line_width or ch < min_line_height:
        return None
    if (cw / float(max(1, ch))) > max_aspect_ratio or (ch / float(max(1, cw))) > 2.0:
        # Skip extreme vertical slivers or ultra-thin artifacts
        return None

    crop = bgr[y0:y1, x0:x1].copy()
    local_poly = [(max(0.0, min(cw - 1.0, p[0] - x0)), max(0.0, min(ch - 1.0, p[1] - y0))) for p in poly_pts]
    if len(bl_pts) >= 2:
        local_bl = [(max(0.0, min(cw - 1.0, p[0] - x0)), max(0.0, min(ch - 1.0, p[1] - y0))) for p in bl_pts]
    else:
        yb = 0.76 * (ch - 1.0)
        local_bl = [(0.0, yb), (float(cw - 1), yb)]

    # Mask strictly to exact polygon (no outward vertical dilation that grabs neighbor lines)
    # and prune detached neighbor-line ascender/descender/accent leftovers inside generous polygons.
    if len(local_poly) >= 3:
        mask = np.zeros((ch, cw), dtype=np.uint8)
        cv2.fillPoly(mask, [np.asarray(np.round(local_poly), dtype=np.int32)], 255)
        outside = mask == 0
        if np.any(mask > 0):
            bg_fill = np.percentile(crop[mask > 0], 88, axis=0).astype(np.uint8)
            if np.any(outside):
                crop[outside] = bg_fill
            crop = _prune_neighbor_line_bleed(crop, mask, local_bl, bg_fill)

    return crop, local_bl, local_poly


def load_isolated_line_bank(
    sources: Path | Sequence[Path],
    *,
    max_lines: int = 400,
    max_lines_per_origin: int = 80,
    exclude_stems: set[str] | None = None,
    default_script: str | None = None,
    min_line_width: int = 36,
    min_line_height: int = 16,
    max_aspect_ratio: float = 40.0,
    pad_px: int = 4,
    seed: int = 42,
) -> list[IsolatedLine]:
    """Load isolated human-GT lines from PAGE-XML, ALTO-XML, or line-pair directories.

    Enforces strict zero-leakage quarantine via `exclude_stems` (exact + normalized stems).
    """
    src_list = [Path(sources)] if isinstance(sources, (str, Path)) else [Path(s) for s in sources]
    raw_ex, norm_ex = _build_exclude_lookup(exclude_stems)
    rng = random.Random(seed)
    multi_root = len(src_list) > 1

    bank: list[IsolatedLine] = []
    origin_counts: dict[str, int] = defaultdict(int)

    for src_root in src_list:
        if len(bank) >= max_lines:
            break
        if not src_root.exists():
            continue

        xmls = sorted(p for p in src_root.rglob("*.xml") if not p.name.startswith("._"))
        if xmls:
            by_name, by_stem = _index_source_images(src_root)
            # Deterministic shuffle so we sample across multiple manuscripts/pages per origin
            rng.shuffle(xmls)
            for xp in xmls:
                if len(bank) >= max_lines:
                    break
                if _is_stem_excluded(xp.stem, raw_ex, norm_ex):
                    continue
                origin_id = _derive_origin_id(xp, src_root, multi_root)
                if origin_counts[origin_id] >= max_lines_per_origin:
                    continue
                img_name, xml_lines = _extract_lines_from_xml(xp)
                if not xml_lines:
                    continue
                ip = _resolve_xml_image(xp, img_name, by_name, by_stem)
                if ip is None or not ip.exists():
                    continue
                if _is_stem_excluded(ip.stem, raw_ex, norm_ex):
                    continue
                bgr = _read_bgr(ip)
                if bgr is None or bgr.size == 0:
                    continue
                rng.shuffle(xml_lines)
                per_page_cap = max(8, min(20, max_lines_per_origin - origin_counts[origin_id]))
                taken_from_page = 0
                for ln in xml_lines:
                    if len(bank) >= max_lines or origin_counts[origin_id] >= max_lines_per_origin:
                        break
                    if taken_from_page >= per_page_cap:
                        break
                    cropped = _crop_isolated_line_from_page(
                        bgr,
                        ln["polygon"],
                        ln["baseline"],
                        pad_px=pad_px,
                        min_line_width=min_line_width,
                        min_line_height=min_line_height,
                        max_aspect_ratio=max_aspect_ratio,
                    )
                    if cropped is None:
                        continue
                    crop_bgr, local_bl, local_poly = cropped
                    # Check line actually has some ink contrast (skip blank crops)
                    gray_c = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
                    if float(np.percentile(gray_c, 92) - np.percentile(gray_c, 8)) < 18.0:
                        continue
                    scr = default_script or infer_script_from_text(ln["text"])
                    bank.append(
                        IsolatedLine(
                            image_bgr=crop_bgr,
                            baseline=local_bl,
                            polygon=local_poly,
                            text=ln["text"],
                            origin_id=origin_id,
                            script=scr,
                            source_stem=ip.stem,
                            line_id=str(ln["line_id"]),
                        )
                    )
                    origin_counts[origin_id] += 1
                    taken_from_page += 1
            continue

        # Fallback: line-pair directories (*.png/*.jpg + *.gt.txt/*.txt)
        imgs = sorted(
            fp
            for fp in src_root.rglob("*")
            if fp.is_file() and fp.suffix.lower() in IMG_EXTS and not fp.name.startswith("._")
        )
        rng.shuffle(imgs)
        for ip in imgs:
            if len(bank) >= max_lines:
                break
            if _is_stem_excluded(ip.stem, raw_ex, norm_ex):
                continue
            origin_id = _derive_origin_id(ip, src_root, multi_root)
            if origin_counts[origin_id] >= max_lines_per_origin:
                continue
            gt_p = ip.with_suffix(".gt.txt") if ip.with_suffix(".gt.txt").exists() else ip.with_suffix(".txt")
            if not gt_p.exists():
                continue
            txt = gt_p.read_text(encoding="utf-8", errors="replace").strip()
            if not txt:
                continue
            if ip.suffix.lower() == ".png":
                try:
                    raw_u = cv2.imdecode(np.fromfile(str(ip), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                except Exception:
                    raw_u = None
                if raw_u is not None and raw_u.ndim == 3 and raw_u.shape[2] == 4:
                    # Composite transparent polygon-masked PNG border onto local parchment instead of black!
                    a_ch = raw_u[:, :, 3].astype(np.float32) / 255.0
                    rgb_f = raw_u[:, :, :3].astype(np.float32)
                    op = a_ch >= 0.85
                    bg_c = (
                        np.percentile(rgb_f[op], 85, axis=0).astype(np.float32)
                        if int(np.count_nonzero(op)) >= 24
                        else np.array([225.0, 232.0, 238.0], dtype=np.float32)
                    )
                    bgr = np.clip(np.round(rgb_f * a_ch[:, :, None] + bg_c[None, None, :] * (1.0 - a_ch[:, :, None])), 0, 255).astype(np.uint8)
                else:
                    bgr = _read_bgr(ip)
            else:
                bgr = _read_bgr(ip)
            if bgr is None or bgr.shape[0] < min_line_height or bgr.shape[1] < min_line_width:
                continue
            ch, cw = bgr.shape[:2]
            yb = 0.76 * (ch - 1.0)
            local_bl = [(0.0, yb), (float(cw - 1), yb)]
            local_poly = [(0.0, 0.0), (float(cw - 1), 0.0), (float(cw - 1), float(ch - 1)), (0.0, float(ch - 1))]
            scr = default_script or infer_script_from_text(txt)
            bank.append(
                IsolatedLine(
                    image_bgr=bgr,
                    baseline=local_bl,
                    polygon=local_poly,
                    text=txt,
                    origin_id=origin_id,
                    script=scr,
                    source_stem=ip.stem,
                    line_id=ip.stem,
                )
            )
            origin_counts[origin_id] += 1

    return bank


# ---------------------------------------------------------------------------
# 2. Analytic Geometric Line Warping (`warp_line_with_baseline`)
# ---------------------------------------------------------------------------


def _resample_polyline(
    pts: Sequence[tuple[float, float]],
    *,
    step_px: float = 12.0,
    min_points: int = 16,
    closed: bool = False,
) -> list[tuple[float, float]]:
    """Resample an open polyline or closed polygon densely so nonlinear warps stay smooth."""
    if len(pts) < 2:
        return [(float(p[0]), float(p[1])) for p in pts]
    arr = np.asarray(pts, dtype=np.float64)
    if closed:
        arr = np.vstack([arr, arr[0:1]])
    diffs = np.diff(arr, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total_len = float(np.sum(seg_lens))
    if total_len < 1e-6:
        return [(float(p[0]), float(p[1])) for p in pts]

    n_target = max(min_points, int(math.ceil(total_len / max(2.0, step_px))) + 1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    samples = np.linspace(0.0, total_len, num=n_target, endpoint=not closed)
    out: list[tuple[float, float]] = []
    for s in samples:
        idx = int(np.searchsorted(cum, s, side="right")) - 1
        idx = max(0, min(len(seg_lens) - 1, idx))
        slen = seg_lens[idx]
        t = 0.0 if slen < 1e-9 else (s - cum[idx]) / slen
        x = float(arr[idx, 0] + t * diffs[idx, 0])
        y = float(arr[idx, 1] + t * diffs[idx, 1])
        out.append((x, y))
    return out


def _build_perspective_homography(
    w: int,
    h: int,
    *,
    left_scale: float = 1.0,
    right_scale: float = 0.78,
    y_skew: float = 0.0,
    x_foreshorten: float = 0.04,
) -> np.ndarray:
    """Construct exact 3x3 homography for trapezoidal / binding-edge foreshortening."""
    wf = float(max(1, w - 1))
    hf = float(max(1, h - 1))
    cy = hf * 0.5
    src = np.array([[0.0, 0.0], [wf, 0.0], [wf, hf], [0.0, hf]], dtype=np.float32)

    lh = 0.5 * hf * float(left_scale)
    rh = 0.5 * hf * float(right_scale)
    x_in_l = wf * max(0.0, float(x_foreshorten)) * (1.0 if left_scale < right_scale else 0.0)
    x_in_r = wf * max(0.0, float(x_foreshorten)) * (1.0 if right_scale <= left_scale else 0.0)
    dy_r = float(y_skew) * hf

    dst = np.array(
        [
            [x_in_l, cy - lh],
            [wf - x_in_r, cy - rh + dy_r],
            [wf - x_in_r, cy + rh + dy_r],
            [x_in_l, cy + lh],
        ],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


def warp_line_with_baseline(
    line: IsolatedLine,
    warp_kind: str = "straight",
    *,
    params: dict[str, Any] | None = None,
    rng: random.Random | None = None,
) -> WarpedLine:
    """Analytically warp an isolated line crop + baseline + polygon via `cv2.remap`.

    Supported `warp_kind` values:
      - `straight`: optional slight natural slant (`slant_deg`)
      - `arc`: exact circular-polar arch (`arc_angle_deg`, + convex / - concave)
      - `wave`: sinusoidal / S-curve buckling (`amplitude_px`, `cycles`, `phase`, `slant_deg`)
      - `perspective`: projective binding-edge trapezoid (`left_scale`, `right_scale`, `y_skew`, `x_foreshorten`)
    """
    kind = warp_kind if warp_kind in WARP_KINDS else "straight"
    r = rng if rng is not None else random.Random(42)
    p: dict[str, Any] = dict(params or {})

    src = line.image_bgr
    hs, ws = src.shape[:2]
    cx = (ws - 1) * 0.5
    cy = (hs - 1) * 0.5

    # Build source feathered validity mask (1 inside crop, 0 outside after remap)
    src_mask = np.ones((hs, ws), dtype=np.float32)
    if hs >= 6 and ws >= 6:
        src_mask[0, :] = 0.5
        src_mask[-1, :] = 0.5
        src_mask[:, 0] = 0.5
        src_mask[:, -1] = 0.5

    # Estimate clean background color for out-of-bounds remap padding
    border_bgr = tuple(float(v) for v in np.percentile(src, 90, axis=(0, 1)))

    # Define analytic forward F(xs, ys) -> (xd, yd) (before shift) and inverse F_inv(xd, yd) -> (xs, ys)
    if kind == "straight":
        slant_deg = float(p.setdefault("slant_deg", r.uniform(-2.2, 2.2)))
        slope = math.tan(math.radians(slant_deg))

        def fwd(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return xs.copy(), ys + slope * (xs - cx)

        def inv(xd: np.ndarray, yd: np.ndarray, sx: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
            xs = xd - sx
            ys = (yd - sy) - slope * (xs - cx)
            return xs, ys

    elif kind == "arc":
        arc_angle_deg = float(p.setdefault("arc_angle_deg", r.choice([-1.0, 1.0]) * r.uniform(22.0, 52.0)))
        # Clamp sweep so |theta| <= 75 deg on either side (safe single-valued inverse)
        arc_angle_deg = max(-130.0, min(130.0, arc_angle_deg))
        p["arc_angle_deg"] = round(arc_angle_deg, 2)
        if abs(arc_angle_deg) < 1.5:
            def fwd(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                return xs.copy(), ys.copy()

            def inv(xd: np.ndarray, yd: np.ndarray, sx: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
                return xd - sx, yd - sy
        else:
            sign = 1.0 if arc_angle_deg > 0 else -1.0
            sweep_rad = math.radians(abs(arc_angle_deg))
            radius = max(float(hs) * 1.8, float(max(1, ws - 1)) / sweep_rad)
            p["radius_px"] = round(radius, 2)

            if sign > 0:
                # Convex arch: circle center BELOW line at (cx, cy + R)
                yc = cy + radius

                def fwd(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                    theta = (xs - cx) / radius
                    rad = radius - (ys - cy)
                    return cx + rad * np.sin(theta), yc - rad * np.cos(theta)

                def inv(xd: np.ndarray, yd: np.ndarray, sx: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
                    dx = (xd - sx) - cx
                    dy_c = yc - (yd - sy)
                    rad = np.hypot(dx, dy_c)
                    theta = np.arctan2(dx, dy_c)
                    return cx + radius * theta, cy + (radius - rad)
            else:
                # Concave arch: circle center ABOVE line at (cx, cy - R)
                yc = cy - radius

                def fwd(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                    theta = (xs - cx) / radius
                    rad = radius + (ys - cy)
                    return cx + rad * np.sin(theta), yc + rad * np.cos(theta)

                def inv(xd: np.ndarray, yd: np.ndarray, sx: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
                    dx = (xd - sx) - cx
                    dy_c = (yd - sy) - yc
                    rad = np.hypot(dx, dy_c)
                    theta = np.arctan2(dx, dy_c)
                    return cx + radius * theta, cy + (rad - radius)

    elif kind == "wave":
        amp = float(p.setdefault("amplitude_px", r.uniform(max(6.0, hs * 0.16), max(12.0, hs * 0.42))))
        cycles = float(p.setdefault("cycles", r.uniform(0.65, 1.55)))
        phase = float(p.setdefault("phase", r.uniform(0.0, 2.0 * math.pi)))
        slant_deg = float(p.setdefault("slant_deg", r.uniform(-1.5, 1.5)))
        p["amplitude_px"] = round(amp, 2)
        p["cycles"] = round(cycles, 3)
        p["phase"] = round(phase, 3)
        p["slant_deg"] = round(slant_deg, 2)
        slope = math.tan(math.radians(slant_deg))
        inv_w = 1.0 / float(max(1, ws - 1))

        def fwd(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            dy = amp * np.sin(2.0 * math.pi * cycles * (xs * inv_w) + phase) + slope * (xs - cx)
            return xs.copy(), ys + dy

        def inv(xd: np.ndarray, yd: np.ndarray, sx: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
            xs = xd - sx
            dy = amp * np.sin(2.0 * math.pi * cycles * (xs * inv_w) + phase) + slope * (xs - cx)
            return xs, (yd - sy) - dy

    else:  # perspective
        if "left_scale" not in p and "right_scale" not in p:
            if r.random() < 0.5:
                p["left_scale"] = 1.0
                p["right_scale"] = round(r.uniform(0.68, 0.86), 3)
            else:
                p["left_scale"] = round(r.uniform(0.68, 0.86), 3)
                p["right_scale"] = 1.0
        left_scale = float(p.setdefault("left_scale", 1.0))
        right_scale = float(p.setdefault("right_scale", 0.78))
        y_skew = float(p.setdefault("y_skew", r.uniform(-0.18, 0.18)))
        x_fore = float(p.setdefault("x_foreshorten", r.uniform(0.02, 0.08)))
        p["y_skew"] = round(y_skew, 3)
        p["x_foreshorten"] = round(x_fore, 3)

        H = _build_perspective_homography(
            ws, hs, left_scale=left_scale, right_scale=right_scale, y_skew=y_skew, x_foreshorten=x_fore
        )
        H_inv = np.linalg.inv(H)

        def fwd(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            denom = H[2, 0] * xs + H[2, 1] * ys + H[2, 2]
            denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
            xd = (H[0, 0] * xs + H[0, 1] * ys + H[0, 2]) / denom
            yd = (H[1, 0] * xs + H[1, 1] * ys + H[1, 2]) / denom
            return xd, yd

        def inv(xd: np.ndarray, yd: np.ndarray, sx: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
            ux = xd - sx
            uy = yd - sy
            denom = H_inv[2, 0] * ux + H_inv[2, 1] * uy + H_inv[2, 2]
            denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
            xs = (H_inv[0, 0] * ux + H_inv[0, 1] * uy + H_inv[0, 2]) / denom
            ys = (H_inv[1, 0] * ux + H_inv[1, 1] * uy + H_inv[1, 2]) / denom
            return xs, ys

    # Sample source grid to compute exact tight output bounding box
    gx, gy = np.meshgrid(np.linspace(0.0, float(ws - 1), 33), np.linspace(0.0, float(hs - 1), 9))
    fx, fy = fwd(gx, gy)
    pad = 3
    shift_x = float(-math.floor(float(np.min(fx))) + pad)
    shift_y = float(-math.floor(float(np.min(fy))) + pad)
    wd = max(8, int(math.ceil(float(np.max(fx)) + shift_x)) + pad + 1)
    hd = max(8, int(math.ceil(float(np.max(fy)) + shift_y)) + pad + 1)

    # Analytic inverse map for cv2.remap
    dx_grid, dy_grid = np.meshgrid(
        np.arange(wd, dtype=np.float64),
        np.arange(hd, dtype=np.float64),
    )
    map_x, map_y = inv(dx_grid, dy_grid, shift_x, shift_y)
    map_x_f = map_x.astype(np.float32)
    map_y_f = map_y.astype(np.float32)

    warped_bgr = cv2.remap(
        src,
        map_x_f,
        map_y_f,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_bgr,
    )
    warped_mask = cv2.remap(
        src_mask,
        map_x_f,
        map_y_f,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    warped_mask = np.clip(warped_mask, 0.0, 1.0)

    # Densely resample & analytically transform baseline and polygon
    bl_dense = _resample_polyline(
        line.baseline,
        step_px=12.0,
        min_points=20 if kind in {"arc", "wave"} else 10,
        closed=False,
    )
    poly_dense = _resample_polyline(
        line.polygon,
        step_px=16.0,
        min_points=24 if kind in {"arc", "wave"} else 12,
        closed=True,
    )

    def _map_pts(pts_in: list[tuple[float, float]]) -> list[tuple[float, float]]:
        arr = np.asarray(pts_in, dtype=np.float64)
        mx, my = fwd(arr[:, 0], arr[:, 1])
        mx = np.clip(mx + shift_x, 0.0, float(wd - 1))
        my = np.clip(my + shift_y, 0.0, float(hd - 1))
        return [(float(x), float(y)) for x, y in zip(mx, my)]

    warped_bl = _map_pts(bl_dense)
    warped_poly = _map_pts(poly_dense)

    return WarpedLine(
        image_bgr=warped_bgr,
        valid_mask=warped_mask,
        baseline=warped_bl,
        polygon=warped_poly,
        warp_kind=kind,
        warp_params=p,
        text=line.text,
        origin_id=line.origin_id,
        script=line.script,
        source_stem=line.source_stem,
        line_id=line.line_id,
    )


# ---------------------------------------------------------------------------
# 3. Seamless Ink-Only Parchment Transfer
# ---------------------------------------------------------------------------


def extract_ink_layer(
    image_bgr: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    noise_floor_bias: float = 0.0,
) -> np.ndarray:
    """Estimate and remove source paper background to yield a seamless ink alpha layer in [0, 1].

    Background pixels strictly map to `0.0` so zero rectangular crop-box seams
    can ever transfer onto a target parchment canvas. Automatically detects and
    ignores pure-black (`<= 4`) border-connected polygon-mask padding (common in
    CATMuS / eScriptorium / Kraken line PNG exports).
    """
    img_f = image_bgr.astype(np.float32).copy()
    h, w = img_f.shape[:2]

    # Detect border-connected pure-black polygon padding (e.g. CATMuS / eScriptorium masked PNGs)
    eff_valid_mask = valid_mask.astype(np.float32).copy() if valid_mask is not None else None
    is_pure_black = np.max(image_bgr, axis=2) <= 4
    if int(np.count_nonzero(is_pure_black)) >= 12:
        n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(is_pure_black.astype(np.uint8), connectivity=8)
        pad_mask = np.zeros((h, w), dtype=bool)
        for lbl in range(1, n_cc):
            lx = int(cc_stats[lbl, cv2.CC_STAT_LEFT])
            ly = int(cc_stats[lbl, cv2.CC_STAT_TOP])
            lw = int(cc_stats[lbl, cv2.CC_STAT_WIDTH])
            lh = int(cc_stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(cc_stats[lbl, cv2.CC_STAT_AREA])
            touches_border = (lx == 0) or (ly == 0) or (lx + lw >= w) or (ly + lh >= h)
            if touches_border and area >= 12:
                pad_mask |= cc_lbl == lbl
        if np.any(pad_mask) and int(np.count_nonzero(~pad_mask)) >= 32:
            # Fill pure-black polygon border with local parchment color BEFORE background estimation
            parch_bgr = np.percentile(img_f[~pad_mask], 85, axis=0).astype(np.float32)
            img_f[pad_mask] = parch_bgr
            # Dilate mask by 1px to kill 1px anti-aliased dark fringe along polygon cut edge
            pad_fringe = cv2.dilate(pad_mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
            valid_poly = (~pad_fringe).astype(np.float32)
            eff_valid_mask = valid_poly if eff_valid_mask is None else (eff_valid_mask * valid_poly)

    # Local paper background estimation via morphological closing + smoothing
    # Kernel sized to bridge stroke thickness while tracking gradual illumination shifts
    k = max(13, min(35, (int(round(min(h, w) * 0.45)) | 1)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(img_f, cv2.MORPH_CLOSE, kernel)
    blur_k = max(9, min(31, (k | 1)))
    bg_local = cv2.GaussianBlur(closed, (blur_k, blur_k), 0)

    # Guard against large solid ink blobs dragging bg_local down
    if eff_valid_mask is not None and np.any(eff_valid_mask > 0.5):
        p90 = np.percentile(img_f[eff_valid_mask > 0.5], 90, axis=0).astype(np.float32)
    else:
        p90 = np.percentile(img_f, 90, axis=(0, 1)).astype(np.float32)
    bg_est = np.maximum(bg_local, np.maximum(p90 * 0.82, 32.0))

    # Background division -> transmittance -> scalar ink optical density
    trans = np.clip(img_f / bg_est, 0.0, 1.0)
    lum_density = 1.0 - (0.114 * trans[:, :, 0] + 0.587 * trans[:, :, 1] + 0.299 * trans[:, :, 2])
    ch_density = 1.0 - np.min(trans, axis=2)
    raw_density = np.maximum(lum_density, 0.85 * ch_density)

    if eff_valid_mask is not None and np.any(eff_valid_mask > 0.5):
        sample_vals = raw_density[eff_valid_mask > 0.5]
    else:
        sample_vals = raw_density.ravel()

    if sample_vals.size >= 16:
        # Estimate paper-grain noise floor from the lower 70% (non-ink majority) of pixels
        q70 = float(np.percentile(sample_vals, 70))
        bg_vals = sample_vals[sample_vals <= q70 + 1e-6]
        if bg_vals.size >= 8:
            med = float(np.median(bg_vals))
            mad = float(np.median(np.abs(bg_vals - med)))
            floor = med + 3.0 * max(mad, 0.008) + float(noise_floor_bias)
        else:
            floor = 0.06 + float(noise_floor_bias)
        # Keep floor conservative so genuine faint ink survives while paper grain zeroes cleanly
        p98 = float(np.percentile(sample_vals, 98))
        floor = max(0.035, min(0.18, min(floor, max(0.04, p98 * 0.35))))
    else:
        floor = 0.05

    # Exact zeroing below noise floor -> ZERO rectangular seam on target canvas
    denom = max(0.10, 1.0 - floor)
    alpha = np.clip((raw_density - floor) / denom, 0.0, 1.0)
    # Restore rich stroke opacity smoothly above noise floor
    alpha = np.where(alpha > 0.0, np.power(alpha, 0.78), 0.0).astype(np.float32)

    if eff_valid_mask is not None:
        alpha *= np.clip(eff_valid_mask.astype(np.float32), 0.0, 1.0)
    return alpha


def _resolve_ink_bgr(ink_style: str | tuple[int, int, int]) -> tuple[str, tuple[int, int, int]]:
    if isinstance(ink_style, str):
        return ink_style, INK_STYLES.get(ink_style, INK_STYLES["iron_gall_dark"])
    return "custom", (int(ink_style[0]), int(ink_style[1]), int(ink_style[2]))


def composite_warped_line(
    canvas: np.ndarray,
    warped: WarpedLine,
    *,
    center_xy: tuple[float, float],
    scale: float = 1.0,
    relative_scale: float | None = None,
    angle_deg: float = 0.0,
    ink_style: str | tuple[int, int, int] = "iron_gall_dark",
    ink_strength: float = 0.92,
    zone_role: str = "main_body",
    region_id: str = "r_00",
    line_id: str = "l_000",
    occupied_mask: np.ndarray | None = None,
    max_overlap_frac: float = 0.02,
    collision_pad_px: int = 4,
    safe_rect: tuple[int, int, int, int] | None = None,
    quill_dynamics: bool = False,
    quill_rng: random.Random | None = None,
    fg_ink_mask: np.ndarray | None = None,
) -> PlacedLine | None:
    """Composite a warped line's ink-only layer onto `canvas` at arbitrary scale & rotation.

    Applies the exact same 2x3 affine matrix to both the ink layer (`cv2.warpAffine`)
    and the baseline/polygon coordinates so ground-truth geometry matches ink pixels
    to sub-pixel accuracy at any angle (0, +-90, +-20..65, 180).
    """
    H_c, W_c = canvas.shape[:2]
    hw, ww = warped.image_bgr.shape[:2]
    if hw < 4 or ww < 4 or scale <= 0.05:
        return None

    cx_w = (ww - 1) * 0.5
    cy_w = (hw - 1) * 0.5

    # Exact rigid similarity matrix: warped-crop -> full-page
    M = cv2.getRotationMatrix2D((cx_w, cy_w), float(angle_deg), float(scale))
    M[0, 2] += float(center_xy[0]) - cx_w
    M[1, 2] += float(center_xy[1]) - cy_w

    def _xform(pts: Sequence[tuple[float, float]]) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float64)
        ones = np.ones((len(arr), 1), dtype=np.float64)
        return (np.hstack([arr, ones]) @ M.T)

    bl_page = _xform(warped.baseline)
    poly_page = _xform(warped.polygon)

    # Bounds check against safe_rect (or full page)
    if safe_rect is not None:
        sx0, sy0, sx1, sy1 = safe_rect
    else:
        sx0, sy0, sx1, sy1 = 2, 2, W_c - 3, H_c - 3

    # Every baseline point must lie comfortably inside the writable sheet area
    if (
        float(np.min(bl_page[:, 0])) < sx0
        or float(np.max(bl_page[:, 0])) > sx1
        or float(np.min(bl_page[:, 1])) < sy0
        or float(np.max(bl_page[:, 1])) > sy1
    ):
        return None

    # Tight ROI covering the transformed crop corners
    corners = _xform([(0.0, 0.0), (float(ww - 1), 0.0), (float(ww - 1), float(hw - 1)), (0.0, float(hw - 1))])
    rx0 = max(0, int(math.floor(float(np.min(corners[:, 0])))) - 2)
    ry0 = max(0, int(math.floor(float(np.min(corners[:, 1])))) - 2)
    rx1 = min(W_c, int(math.ceil(float(np.max(corners[:, 0])))) + 3)
    ry1 = min(H_c, int(math.ceil(float(np.max(corners[:, 1])))) + 3)
    rw, rh = rx1 - rx0, ry1 - ry0
    if rw < 6 or rh < 6:
        return None

    poly_i = np.round(poly_page).astype(np.int32)
    poly_i[:, 0] = np.clip(poly_i[:, 0], 0, W_c - 1)
    poly_i[:, 1] = np.clip(poly_i[:, 1], 0, H_c - 1)

    # Collision check before touching canvas
    local_poly_mask: np.ndarray | None = None
    if occupied_mask is not None:
        local_poly_mask = np.zeros((rh, rw), dtype=np.uint8)
        shifted_poly = poly_i.copy()
        shifted_poly[:, 0] -= rx0
        shifted_poly[:, 1] -= ry0
        cv2.fillPoly(local_poly_mask, [shifted_poly], 255)
        area = int(np.count_nonzero(local_poly_mask))
        if area < 12:
            return None
        occ_roi = occupied_mask[ry0:ry1, rx0:rx1]
        overlap = int(np.count_nonzero((local_poly_mask > 0) & (occ_roi > 0)))
        if (overlap / float(area)) > max_overlap_frac:
            return None

    # Extract clean ink-only alpha layer (0.0 outside ink -> zero rectangular box seam!)
    ink_alpha = extract_ink_layer(warped.image_bgr, valid_mask=warped.valid_mask)
    if quill_dynamics:
        ink_alpha, _ = apply_quill_dynamics_and_feathering(
            ink_alpha,
            quill_rng if quill_rng is not None else random.Random(42),
        )
    # Gentle anti-aliasing pre-filter when downscaling so thin strokes stay unbroken
    if scale < 0.78:
        sigma = max(0.35, min(1.2, 0.42 / max(0.25, scale)))
        ink_alpha = cv2.GaussianBlur(ink_alpha, (0, 0), sigmaX=sigma, sigmaY=sigma)

    M_roi = M.copy()
    M_roi[0, 2] -= float(rx0)
    M_roi[1, 2] -= float(ry0)

    alpha_roi = cv2.warpAffine(
        ink_alpha,
        M_roi,
        (rw, rh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    alpha_eff = np.clip(alpha_roi * float(ink_strength), 0.0, 1.0)

    # Physical pigment-absorption compositing: untouched background where alpha_eff == 0
    style_name, ink_bgr = _resolve_ink_bgr(ink_style)
    roi = canvas[ry0:ry1, rx0:rx1].astype(np.float32)
    ink_col = np.asarray(ink_bgr, dtype=np.float32)[None, None, :]
    # Modulate pigment slightly by underlying parchment reflectance so stains/shadows show through
    pigment = np.minimum(roi, ink_col * (0.62 + 0.38 * (roi / 255.0)))
    a3 = alpha_eff[:, :, None]
    blended = roi * (1.0 - a3) + pigment * a3
    # Keep pixels where alpha_eff == 0 bit-for-bit identical to original canvas
    nonzero = alpha_eff > 1e-5
    if np.any(nonzero):
        roi_out = canvas[ry0:ry1, rx0:rx1]
        roi_out[nonzero] = np.clip(np.round(blended[nonzero]), 0, 255).astype(np.uint8)
        if fg_ink_mask is not None:
            fg_ink_mask[ry0:ry1, rx0:rx1] = np.maximum(fg_ink_mask[ry0:ry1, rx0:rx1], alpha_eff)

    # Update occupied mask with optional safety buffer
    if occupied_mask is not None and local_poly_mask is not None:
        if collision_pad_px > 0:
            pk = max(3, (int(collision_pad_px) * 2 + 1))
            dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pk, pk))
            mark = cv2.dilate(local_poly_mask, dil_k, iterations=1)
        else:
            mark = local_poly_mask
        occupied_mask[ry0:ry1, rx0:rx1] = np.maximum(occupied_mask[ry0:ry1, rx0:rx1], mark)

    bl_i = [
        (int(max(0, min(W_c - 1, round(x)))), int(max(0, min(H_c - 1, round(y)))))
        for x, y in bl_page
    ]
    poly_out = [(int(x), int(y)) for x, y in poly_i]

    return PlacedLine(
        line_id=line_id,
        region_id=region_id,
        origin_id=warped.origin_id,
        script=warped.script,
        zone_role=zone_role,
        angle_deg=float(angle_deg),
        warp_kind=warped.warp_kind,
        warp_params=warped.warp_params,
        scale=float(scale),
        relative_scale=float(relative_scale if relative_scale is not None else scale),
        ink_style=style_name,
        source_stem=warped.source_stem,
        baseline=bl_i,
        polygon=poly_out,
        text=warped.text,
    )


# ---------------------------------------------------------------------------
# 4. Archival Canvas, Multi-Origin Page Composition & Outputs
# ---------------------------------------------------------------------------


SUBSTRATE_KINDS: tuple[str, ...] = (
    "clean_laid_rag",
    "water_tidemark_rag",
    "folded_creased_genizah",
    "foxed_vellum_follicle",
    "fibrous_papyrus_tan",
    "stained_damaged_parchment",
    "bw_microfilm_scan",
)

DEFAULT_SUBSTRATE_LIBRARY_DIR = Path("data/synth_substrate_library")
DEFAULT_SUBSTRATE_SURVEY_JSON = Path("data/eval/substrate_survey/substrate_survey.json")

_SCRIPT_TO_SURVEY_KEYS: dict[str, tuple[str, ...]] = {
    "hebrew": ("hebrew_genizah", "hebrew_codex"),
    "arabic": ("arabic_naskh", "persian_nastaliq"),
    "greek": ("greek_byzantine", "greek_papyrus"),
    "syriac": ("syriac",),
    "latin": ("latin_medieval", "european_early_modern"),
    "german": ("german_kanzlei", "german_kurrent"),
    "coptic": ("coptic",),
    "armenian": ("armenian",),
    "ethiopic": ("ethiopic",),
    "sanskrit": ("sanskrit_devanagari",),
    "cyrillic": ("slavonic_cyrillic",),
    "slavonic": ("slavonic_cyrillic",),
}

_MATERIAL_TO_COMPOSER_SUBSTRATE: dict[str, str] = {
    "water_stained_rag": "water_tidemark_rag",
    "folded_genizah_rag": "folded_creased_genizah",
    "foxed_parchment": "foxed_vellum_follicle",
    "smooth_vellum": "foxed_vellum_follicle",
    "papyrus_fibrous": "fibrous_papyrus_tan",
    "pothi_ochre_paper": "fibrous_papyrus_tan",
    "dark_aged_parchment": "stained_damaged_parchment",
    "laid_rag_paper": "clean_laid_rag",
    "bw_microfilm_scan": "bw_microfilm_scan",
}

_SUBSTRATE_LIB_CACHE: dict[str, dict[str, Any]] = {}


def _load_substrate_library_cached(library_dir: Path | None) -> dict[str, Any] | None:
    """Lazily load and cache zero-leakage substrate swatches + leaf contours from `library_dir`."""
    if library_dir is None:
        return None
    lib_dir = Path(library_dir)
    idx_path = lib_dir / "library_index.json"
    if not idx_path.exists():
        return None
    key = str(lib_dir.resolve())
    if key in _SUBSTRATE_LIB_CACHE:
        return _SUBSTRATE_LIB_CACHE[key]
    try:
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not idx_data.get("zero_leakage_verified", False) or int(idx_data.get("eval_overlap_count", 1)) != 0:
        return None

    swatches = [s for s in (idx_data.get("swatches") or []) if s.get("rel_path") or s.get("swatch_path")]
    contours: list[dict[str, Any]] = []
    cnt_path = lib_dir / "edge_contours.json"
    if cnt_path.exists():
        try:
            cnt_data = json.loads(cnt_path.read_text(encoding="utf-8"))
            if cnt_data.get("zero_leakage_verified", False):
                contours = [
                    c
                    for c in (cnt_data.get("contours") or [])
                    if isinstance(c.get("polygon"), list)
                    and len(c["polygon"]) >= 6
                    and float(c.get("leaf_fill_ratio", 0.0)) >= 0.72
                ]
        except Exception:
            contours = []

    bundle = {"lib_dir": lib_dir, "swatches": swatches, "contours": contours}
    _SUBSTRATE_LIB_CACHE[key] = bundle
    return bundle


_AXIS_PRESERVING_MATERIALS: frozenset[str] = frozenset({
    "laid_rag_paper",
    "clean_laid_rag",
    "papyrus_fibrous",
    "fibrous_papyrus_tan",
    "pothi_ochre_paper",
})


def _should_preserve_grain_axis(
    material: str = "",
    substrate_kind: str = "",
    anisotropy: float | None = None,
) -> bool:
    """Return True when rotating patches by 90 deg would create an unnatural cross-hatch plaid."""
    if str(material).strip().lower() in _AXIS_PRESERVING_MATERIALS:
        return True
    if str(substrate_kind).strip().lower() in _AXIS_PRESERVING_MATERIALS:
        return True
    if anisotropy is not None:
        try:
            if float(anisotropy) >= 0.28:
                return True
        except (TypeError, ValueError):
            pass
    return False


def _select_tone_matched_peer_swatches(
    chosen_sw: dict[str, Any],
    pool: Sequence[dict[str, Any]],
    rng: random.Random,
    *,
    max_peers: int = 4,
    max_lab_delta: float = 12.0,
) -> list[dict[str, Any]]:
    """Select up to `max_peers` tone- and grain-matched peer swatches to eliminate macro repetition."""
    if max_peers <= 0 or len(pool) <= 1:
        return []
    chosen_id = str(chosen_sw.get("swatch_id") or "")
    others = [
        s for s in pool
        if s is not chosen_sw and (not chosen_id or str(s.get("swatch_id") or "") != chosen_id)
    ]
    if not others:
        return []

    chosen_lab = chosen_sw.get("lab_median")
    chosen_hf = chosen_sw.get("hf_grain")
    chosen_corpus = str(chosen_sw.get("source_corpus") or "")
    has_lab = isinstance(chosen_lab, (list, tuple)) and len(chosen_lab) == 3
    has_hf = chosen_hf is not None and float(chosen_hf) > 1e-4

    if has_lab or has_hf:
        c_arr = (
            np.array([float(chosen_lab[0]), float(chosen_lab[1]), float(chosen_lab[2])], dtype=np.float32)
            if has_lab
            else None
        )
        c_hf = float(chosen_hf) if has_hf else 1.0
        scored: list[tuple[float, float, dict[str, Any]]] = []
        for cand in others:
            d_lab = 0.0
            if c_arr is not None:
                cl = cand.get("lab_median")
                if isinstance(cl, (list, tuple)) and len(cl) == 3:
                    d_lab = float(np.linalg.norm(
                        np.array([float(cl[0]), float(cl[1]), float(cl[2])], dtype=np.float32) - c_arr
                    ))
                else:
                    d_lab = 20.0
            d_hf = 0.0
            if has_hf and cand.get("hf_grain") is not None and float(cand["hf_grain"]) > 1e-4:
                ratio = float(cand["hf_grain"]) / c_hf
                d_hf = abs(math.log(max(0.1, ratio))) * 14.0
            # Small bonus for same archival corpus (matches scanner DPI & paper stock)
            corpus_bonus = -1.5 if (chosen_corpus and str(cand.get("source_corpus") or "") == chosen_corpus) else 0.0
            scored.append((d_lab + d_hf + corpus_bonus, d_lab, cand))
        scored.sort(key=lambda pair: pair[0])
        # Keep peers whose color and grain roughness are genuinely compatible (no smooth-vs-grainy islands)
        close = [cand for score, d_lab, cand in scored if d_lab <= max_lab_delta and score <= (max_lab_delta + 8.0)]
        if not close:
            close = [cand for _, d_lab, cand in scored[: max(max_peers, 4)] if d_lab <= max_lab_delta * 1.35]
        close = close[: max(max_peers * 2 + 2, 10)]
        if not close:
            return []
        k = min(max_peers, len(close))
        return rng.sample(close, k) if k < len(close) else list(close)

    k = min(max_peers, len(others))
    return rng.sample(others, k) if k < len(others) else list(others)


def _swatch_hv_bias(sw_f32: np.ndarray) -> float:
    """Return signed vertical-vs-horizontal Sobel energy bias in [-1, 1] (+ = horizontal lines/fibers)."""
    gray = cv2.cvtColor(np.clip(sw_f32, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    ex = float(np.mean(gx * gx))
    ey = float(np.mean(gy * gy))
    return (ey - ex) / max(1e-6, ey + ex)


def _detrend_swatch_to_mean(
    swatch_bgr: np.ndarray,
    target_mean: np.ndarray,
    target_hf_std: float | None = None,
) -> np.ndarray:
    """Remove low-frequency studio lighting tilt, align DC color, and softly match grain contrast."""
    sw = swatch_bgr.astype(np.float32)
    sh, sw_w = sw.shape[:2]
    blur_k = max(31, (min(sh, sw_w) // 3) | 1)
    low = cv2.GaussianBlur(sw, (blur_k, blur_k), 0)
    hf = sw - low
    if target_hf_std is not None and target_hf_std > 0.5:
        cur_std = float(np.std(hf))
        if cur_std > 0.5:
            # Clamp gain to avoid amplifying sensor noise on ultra-flat patches while matching grain contrast
            gain = float(np.clip(target_hf_std / cur_std, 0.55, 1.85))
            hf = hf * gain
    return np.clip(target_mean + hf, 0.0, 255.0)


def _quilt_real_swatch(
    swatch_bgr: np.ndarray,
    w: int,
    h: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    *,
    extra_swatches: Sequence[np.ndarray] | None = None,
    preserve_axis: bool = False,
) -> np.ndarray:
    """Seamlessly quilt real blank substrate swatch(es) to (h, w) via cosine-feathered overlap.

    Detrends slow studio illumination gradient inside each swatch and DC-matches optional peer
    swatches to the primary swatch's tone so opposing edges match with zero color blotches.
    Overlaps 50%-strided patches with a 2D Hann window, interior sub-crop phase jitter, neighbor
    de-duplication, and either:
      - 4 axis-preserving symmetries (`0°`/`180°` × optional `fliplr`) when `preserve_axis=True`
        so directional laid-paper wire lines and papyrus fibers never cross-hatch into a plaid; or
      - 8 full dihedral symmetries for isotropic parchment/vellum/microfilm.
    """
    sw0 = swatch_bgr.astype(np.float32)
    sh, sw_w = sw0.shape[:2]
    primary_mean = np.mean(sw0, axis=(0, 1), keepdims=True)

    # Slight scale variation (0.92x..1.22x) so paper grain matches target canvas resolution,
    # plus an interior margin for random per-patch sub-crop phase shifts (zero wrap seams).
    tile_sz = max(128, min(320, int(round(min(sh, sw_w) * rng.uniform(0.92, 1.22)))))
    jitter_px = max(12, tile_sz // 8)
    src_sz = tile_sz + 2 * jitter_px

    det0 = _detrend_swatch_to_mean(swatch_bgr, primary_mean)
    primary_hf_std = float(np.std(det0 - primary_mean))
    primary_hv_bias = _swatch_hv_bias(det0) if preserve_axis else 0.0
    interp0 = cv2.INTER_CUBIC if min(det0.shape[0], det0.shape[1]) < src_sz else cv2.INTER_AREA
    tile_pool: list[np.ndarray] = [cv2.resize(det0, (src_sz, src_sz), interpolation=interp0)]

    for raw_sw in (extra_swatches or ()):
        if raw_sw is None or raw_sw.ndim != 3 or raw_sw.shape[2] != 3 or raw_sw.size == 0:
            continue
        raw_det = _detrend_swatch_to_mean(raw_sw, primary_mean)
        peer_hf_std = float(np.std(raw_det - primary_mean))
        # Reject peers whose texture contrast differs wildly from primary (prevents smooth-vs-grainy islands)
        if primary_hf_std > 1.5 and peer_hf_std > 0.2:
            contrast_ratio = peer_hf_std / primary_hf_std
            if contrast_ratio < 0.50 or contrast_ratio > 2.0:
                continue
        det = _detrend_swatch_to_mean(raw_sw, primary_mean, target_hf_std=primary_hf_std)
        if preserve_axis and abs(primary_hv_bias) > 0.04:
            peer_bias = _swatch_hv_bias(det)
            # Align peer fiber axis to primary swatch if orthogonal (avoids mixing horizontal & vertical grains)
            if abs(peer_bias) > 0.04 and (peer_bias * primary_hv_bias) < 0.0:
                det = np.rot90(det, 1)
        interp = cv2.INTER_CUBIC if min(det.shape[0], det.shape[1]) < src_sz else cv2.INTER_AREA
        tile_pool.append(cv2.resize(det, (src_sz, src_sz), interpolation=interp))

    # 2D raised-cosine Hann blending window (sum of 50%-overlapping windows is strictly constant!)
    win1d = np.hanning(tile_sz).astype(np.float32)
    win1d = np.maximum(win1d, 1e-3)
    win2d = np.outer(win1d, win1d)[:, :, None]

    symmetries: tuple[tuple[int, bool], ...] = (
        ((0, False), (0, True), (2, False), (2, True))
        if preserve_axis
        else (
            (0, False), (0, True),
            (1, False), (1, True),
            (2, False), (2, True),
            (3, False), (3, True),
        )
    )
    n_tiles = len(tile_pool)
    n_syms = len(symmetries)

    stride = max(48, tile_sz // 2)
    accum = np.zeros((h, w, 3), dtype=np.float32)
    w_sum = np.zeros((h, w, 1), dtype=np.float32)

    ys = list(range(-stride, h + stride, stride))
    xs = list(range(-stride, w + stride, stride))
    prev_row_choices: list[tuple[int, int] | None] = [None] * len(xs)

    for y0 in ys:
        left_choice: tuple[int, int] | None = None
        cur_row_choices: list[tuple[int, int] | None] = []
        for col_idx, x0 in enumerate(xs):
            top_choice = prev_row_choices[col_idx]
            # Pick a (tile_idx, sym_idx) distinct from immediate top/left neighbors when possible
            choice = (rng.randrange(n_tiles), rng.randrange(n_syms))
            for _ in range(4):
                if choice != left_choice and choice != top_choice:
                    if n_tiles == 1 or (
                        (left_choice is None or choice[0] != left_choice[0])
                        and (top_choice is None or choice[0] != top_choice[0])
                    ):
                        break
                choice = (rng.randrange(n_tiles), rng.randrange(n_syms))
            left_choice = choice
            cur_row_choices.append(choice)

            tile_idx, sym_idx = choice
            k_rot, do_flip = symmetries[sym_idx]
            oy = rng.randint(0, 2 * jitter_px)
            ox = rng.randint(0, 2 * jitter_px)
            patch = tile_pool[tile_idx][oy : oy + tile_sz, ox : ox + tile_sz]
            if k_rot:
                patch = np.rot90(patch, k_rot)
            if do_flip:
                patch = np.fliplr(patch)
            # Subtle natural reflectance jitter per patch
            patch = patch * rng.uniform(0.985, 1.015)

            py0 = max(0, y0)
            px0 = max(0, x0)
            py1 = min(h, y0 + tile_sz)
            px1 = min(w, x0 + tile_sz)
            if py1 <= py0 or px1 <= px0:
                continue
            sy0 = py0 - y0
            sx0 = px0 - x0
            sy1 = sy0 + (py1 - py0)
            sx1 = sx0 + (px1 - px0)
            w_crop = win2d[sy0:sy1, sx0:sx1]
            accum[py0:py1, px0:px1] += patch[sy0:sy1, sx0:sx1] * w_crop
            w_sum[py0:py1, px0:px1] += w_crop
        prev_row_choices = cur_row_choices

    out = accum / np.maximum(w_sum, 1e-4)
    # Re-introduce very gentle natural macro illumination drift across the whole sheet
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lx = rng.uniform(0.15, 0.85) * w
    ly = rng.uniform(0.15, 0.85) * h
    grad_r = np.hypot((xx - lx) / max(1.0, float(w)), (yy - ly) / max(1.0, float(h)))
    out *= (1.0 - rng.uniform(0.04, 0.13) * np.clip(grad_r, 0.0, 1.4))[:, :, None]
    # Add tiny subtle micro-grain variation so quilted canvas matches real scanner noise floor
    out += np_rng.normal(0.0, rng.uniform(1.5, 3.2), size=(h, w, 1)).astype(np.float32)
    return out


def _sample_real_leaf_contour(
    contours: list[dict[str, Any]],
    width: int,
    height: int,
    mx: int,
    my: int,
    rng: random.Random,
    *,
    preferred_scripts: tuple[str, ...] = (),
) -> tuple[np.ndarray, str] | None:
    """Sample a real zero-leakage normalized leaf contour and map it cleanly into canvas margins."""
    if not contours:
        return None
    pool = [c for c in contours if c.get("script") in preferred_scripts] if preferred_scripts else []
    if len(pool) < 3:
        pool = contours
    chosen = rng.choice(pool)
    poly = chosen.get("polygon") or []
    if len(poly) < 6:
        return None
    arr = np.asarray(poly, dtype=np.float32)
    # Normalize bounding box of contour tightly to [0, 1] x [0, 1] then map into [mx..W-mx, my..H-my]
    xmin, ymin = float(arr[:, 0].min()), float(arr[:, 1].min())
    xmax, ymax = float(arr[:, 0].max()), float(arr[:, 1].max())
    span_x = max(1e-4, xmax - xmin)
    span_y = max(1e-4, ymax - ymin)
    nx = (arr[:, 0] - xmin) / span_x
    ny = (arr[:, 1] - ymin) / span_y
    if rng.random() < 0.5:
        nx = 1.0 - nx
    if rng.random() < 0.5:
        ny = 1.0 - ny
    pts = np.stack(
        [
            mx + nx * float(max(10, width - 2 * mx)),
            my + ny * float(max(10, height - 2 * my)),
        ],
        axis=1,
    )
    pts_i = np.round(pts).astype(np.int32)
    # Verify interior area covers enough of the writable sheet
    area = float(cv2.contourArea(pts_i))
    rect_area = float(max(1, (width - 2 * mx) * (height - 2 * my)))
    if area / rect_area < 0.72:
        return None
    return pts_i, str(chosen.get("contour_id") or "")


def _domain_warped_field(
    w: int,
    h: int,
    np_rng: np.random.Generator,
    *,
    cell_x: int,
    cell_y: int,
    warp_px: float = 28.0,
) -> np.ndarray:
    """Zero-mean unit-std noise field warped smoothly so shapes are organic & non-grid-like."""
    gw = max(4, w // max(8, cell_x))
    gh = max(4, h // max(8, cell_y))
    base = cv2.resize(
        np_rng.normal(0.0, 1.0, size=(gh, gw)).astype(np.float32),
        (w, h),
        interpolation=cv2.INTER_CUBIC,
    )
    if warp_px > 1.0:
        ww = max(4, w // 120)
        wh = max(4, h // 120)
        dx = cv2.resize(np_rng.normal(0.0, warp_px, size=(wh, ww)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        dy = cv2.resize(np_rng.normal(0.0, warp_px, size=(wh, ww)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        base = cv2.remap(base, xx + dx, yy + dy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    std = float(np.std(base))
    return (base - float(np.mean(base))) / max(1e-5, std)


def _add_water_tidemarks(
    canvas: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
    *,
    count: int = 2,
) -> None:
    """Stamp irregular, domain-warped water stains with crisp darker tidemark rings."""
    h, w = canvas.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(count):
        # Often anchored near a corner or edge, occasionally interior
        if rng.random() < 0.65:
            cx = rng.choice([rng.uniform(-0.08 * w, 0.28 * w), rng.uniform(0.72 * w, 1.08 * w)])
            cy = rng.choice([rng.uniform(-0.08 * h, 0.30 * h), rng.uniform(0.70 * h, 1.08 * h)])
        else:
            cx = rng.uniform(0.18 * w, 0.82 * w)
            cy = rng.uniform(0.18 * h, 0.82 * h)
        rx = rng.uniform(0.16 * w, 0.44 * w)
        ry = rng.uniform(0.14 * h, 0.40 * h)
        ang = rng.uniform(0.0, math.pi)
        ca, sa = math.cos(ang), math.sin(ang)
        dx = (xx - cx) * ca + (yy - cy) * sa
        dy = -(xx - cx) * sa + (yy - cy) * ca
        theta = np.arctan2(dy, dx)
        # Organic multi-harmonic non-circular boundary perturbation
        harm = (
            1.0
            + rng.uniform(-0.18, 0.18) * np.sin(2.0 * theta + rng.uniform(0, 6.28))
            + rng.uniform(-0.14, 0.14) * np.cos(3.0 * theta + rng.uniform(0, 6.28))
            + rng.uniform(-0.09, 0.09) * np.sin(5.0 * theta + rng.uniform(0, 6.28))
        )
        # Plus fine irregular edge crinkle
        crinkle = _domain_warped_field(w, h, np_rng, cell_x=rng.randint(36, 72), cell_y=rng.randint(36, 72), warp_px=12.0)
        r_norm = np.sqrt((dx / max(1.0, rx)) ** 2 + (dy / max(1.0, ry)) ** 2) / np.clip(harm, 0.55, 1.45) + 0.045 * crinkle

        # Interior: subtle warm-brown darkening (or faint wash)
        inside = np.clip((1.0 - r_norm) * 7.5, 0.0, 1.0)
        interior_drop = rng.uniform(0.05, 0.16)
        canvas *= 1.0 - (inside[:, :, None] * interior_drop * np.array([1.28, 1.05, 0.86], dtype=np.float32)[None, None, :])

        # Crisp dark sepia tidemark ring right along r_norm ~ 1.0
        ring_w = rng.uniform(0.018, 0.042)
        ring = np.exp(-0.5 * ((r_norm - 1.0) / ring_w) ** 2)
        ring_strength = rng.uniform(0.14, 0.30)
        canvas *= 1.0 - (ring[:, :, None] * ring_strength * np.array([1.35, 1.10, 0.85], dtype=np.float32)[None, None, :])


def _add_fold_creases(
    canvas: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
    *,
    count: int = 2,
) -> None:
    """Add crisp archival horizontal/vertical fold creases with directional light+shadow ridges."""
    h, w = canvas.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(count):
        horiz = rng.random() < 0.65
        width_px = rng.uniform(2.5, 7.5)
        strength = rng.uniform(14.0, 32.0)
        if horiz:
            y0 = rng.uniform(0.18 * h, 0.82 * h)
            tilt = rng.uniform(-0.025, 0.025)
            bow = rng.uniform(-8.0, 8.0)
            y_fold = y0 + tilt * (xx - w * 0.5) + bow * np.sin(math.pi * xx / max(1.0, float(w)))
            d = yy - y_fold
        else:
            x0 = rng.uniform(0.20 * w, 0.80 * w)
            tilt = rng.uniform(-0.025, 0.025)
            bow = rng.uniform(-8.0, 8.0)
            x_fold = x0 + tilt * (yy - h * 0.5) + bow * np.sin(math.pi * yy / max(1.0, float(h)))
            d = xx - x_fold
        # Asymmetric dark trough + bright highlight ridge along the crease
        shadow = np.exp(-0.5 * (d / width_px) ** 2)
        highlight = np.exp(-0.5 * ((d - width_px * 1.45) / (width_px * 1.15)) ** 2)
        jitter = 0.78 + 0.22 * np.clip(
            cv2.resize(np_rng.normal(0.0, 1.0, size=(max(4, h // 48), max(4, w // 48))).astype(np.float32), (w, h)),
            -1.0,
            1.0,
        )
        delta = (-strength * shadow + 0.55 * strength * highlight) * jitter
        canvas += delta[:, :, None]


def _add_clustered_foxing(
    canvas: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
    *,
    n_clusters: int = 3,
    spots_per_cluster: tuple[int, int] = (8, 22),
) -> None:
    """Add spatially clustered, irregularly shaped foxing/rust speckles of varied density & size."""
    h, w = canvas.shape[:2]
    for _ in range(n_clusters):
        cx = rng.randint(int(w * 0.05), int(w * 0.95))
        cy = rng.randint(int(h * 0.05), int(h * 0.95))
        spread = rng.uniform(min(w, h) * 0.05, min(w, h) * 0.24)
        n_spots = rng.randint(spots_per_cluster[0], spots_per_cluster[1])
        for _ in range(n_spots):
            fx = int(round(np_rng.normal(cx, spread)))
            fy = int(round(np_rng.normal(cy, spread)))
            if fx < 4 or fx >= w - 4 or fy < 4 or fy >= h - 4:
                continue
            rx = rng.randint(1, 9)
            ry = max(1, int(round(rx * rng.uniform(0.45, 1.85))))
            ang = rng.uniform(0.0, math.pi)
            pad = max(rx, ry) + 2
            y0, y1 = max(0, fy - pad), min(h, fy + pad + 1)
            x0, x1 = max(0, fx - pad), min(w, fx + pad + 1)
            patch = canvas[y0:y1, x0:x1]
            ph, pw = patch.shape[:2]
            gy, gx = np.mgrid[:ph, :pw].astype(np.float32)
            dx = gx - (fx - x0)
            dy = gy - (fy - y0)
            ca, sa = math.cos(ang), math.sin(ang)
            ux = (dx * ca + dy * sa) / float(max(1, rx))
            uy = (-dx * sa + dy * ca) / float(max(1, ry))
            dist = np.sqrt(ux * ux + uy * uy)
            wt = np.clip(1.0 - dist, 0.0, 1.0) ** rng.uniform(1.1, 2.2) * rng.uniform(0.14, 0.42)
            fox_col = np.array(
                [rng.uniform(55.0, 92.0), rng.uniform(86.0, 125.0), rng.uniform(128.0, 168.0)],
                dtype=np.float32,
            )
            canvas[y0:y1, x0:x1] = patch * (1.0 - wt[:, :, None]) + fox_col * wt[:, :, None]


def _resolve_script_profile(
    script_hint: str | None,
    survey_json: Path | None,
    rng: random.Random,
) -> tuple[dict[str, Any] | None, str]:
    """Load an empirical Script -> Substrate profile from substrate_survey.json if available."""
    if not script_hint:
        return None, ""
    sp = Path(survey_json) if survey_json is not None else DEFAULT_SUBSTRATE_SURVEY_JSON
    if not sp.exists():
        return None, ""
    try:
        from rediscover.ocr.synth_lab.substrate_survey import load_script_substrate_profile
    except Exception:
        return None, ""
    cands = _SCRIPT_TO_SURVEY_KEYS.get(script_hint.strip().lower(), (script_hint.strip().lower(),))
    loaded: list[tuple[str, dict[str, Any]]] = []
    for k in cands:
        try:
            prof = load_script_substrate_profile(k, survey_json=sp)
            if prof and prof.get("material_weights"):
                loaded.append((k, prof))
        except Exception:
            continue
    if not loaded:
        return None, ""
    chosen_key, chosen_prof = rng.choice(loaded)
    return chosen_prof, chosen_key


def _make_aged_parchment(
    w: int,
    h: int,
    rng: random.Random,
    substrate_kind: str = "auto",
    *,
    script_hint: str | None = None,
    script_profile: dict[str, Any] | None = None,
    substrate_library: dict[str, Any] | None = None,
    use_real_swatches: bool = True,
) -> tuple[np.ndarray, str, dict[str, Any]]:
    """Create realistic historical paper/parchment substrates (real tiled swatches or 7 archetypes).

    When a verified zero-leakage swatch library is available and `use_real_swatches=True`, quilts
    real ink-free manuscript swatches weighted by the empirical `Script -> Substrate` survey
    profile and layers realistic script-matched creases, water tidemarks, and foxing. Falls back
    cleanly to 7 diverse procedural archetypes (including `bw_microfilm_scan`).
    """
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    preferred_scripts = _SCRIPT_TO_SURVEY_KEYS.get((script_hint or "").strip().lower(), ())

    # 1. Pick target substrate archetype (empirical script profile if available -> balanced default)
    kind = substrate_kind
    sampled_material = ""
    if kind == "auto" or kind not in SUBSTRATE_KINDS:
        if script_profile and script_profile.get("material_weights"):
            mw = script_profile["material_weights"]
            mats = list(mw.keys())
            wts = [max(0.0, float(mw[m])) for m in mats]
            if sum(wts) > 0:
                sampled_material = rng.choices(mats, weights=wts, k=1)[0]
                kind = _MATERIAL_TO_COMPOSER_SUBSTRATE.get(sampled_material, "water_tidemark_rag")
        if kind == "auto" or kind not in SUBSTRATE_KINDS:
            kind = rng.choices(
                list(SUBSTRATE_KINDS),
                weights=[0.18, 0.20, 0.18, 0.14, 0.11, 0.10, 0.09],
                k=1,
            )[0]

    defect_rates = (script_profile or {}).get("defect_rates") or {}
    crease_p = float(defect_rates.get("crease_rate", 0.45))
    water_p = float(defect_rates.get("water_stain_rate", 0.40))
    fox_p = float(defect_rates.get("foxing_rate", 0.45))

    # 2. Try seamless real zero-leakage swatch quilting when library is present
    if use_real_swatches and substrate_library and substrate_library.get("swatches"):
        lib_dir: Path = substrate_library["lib_dir"]
        all_sw = substrate_library["swatches"]
        # Exclude ultra-dark studio-mat / inverted-microfilm swatches (L* < 52) so ink remains clearly legible
        legible_sw = [
            s for s in all_sw
            if not (isinstance(s.get("lab_median"), (list, tuple)) and len(s["lab_median"]) >= 1 and float(s["lab_median"][0]) < 52.0)
        ]
        if legible_sw:
            all_sw = legible_sw

        # Match by material (or mapped composer substrate) + script preference
        target_mats = {sampled_material} if sampled_material else {
            m for m, ck in _MATERIAL_TO_COMPOSER_SUBSTRATE.items() if ck == kind
        }
        pool = [s for s in all_sw if s.get("material") in target_mats and s.get("script") in preferred_scripts]
        if len(pool) < 2:
            pool = [s for s in all_sw if s.get("material") in target_mats]
        if not pool and preferred_scripts:
            pool = [s for s in all_sw if s.get("script") in preferred_scripts]
        if not pool:
            pool = all_sw

        chosen_sw = rng.choice(pool)
        sw_path = lib_dir / chosen_sw["rel_path"] if chosen_sw.get("rel_path") else Path(chosen_sw["swatch_path"])
        sw_bgr = _read_bgr(sw_path) if sw_path.exists() else None
        if sw_bgr is not None and sw_bgr.size > 0 and float(sw_bgr.mean()) >= 112.0:
            # Mix up to 4 tone-matched peer swatches from the same material pool to break macro repetition
            peer_meta = _select_tone_matched_peer_swatches(chosen_sw, pool, rng, max_peers=4)
            extra_bgrs: list[np.ndarray] = []
            mixed_ids: list[str] = [str(chosen_sw.get("swatch_id") or "")]
            for peer in peer_meta:
                p_path = lib_dir / peer["rel_path"] if peer.get("rel_path") else Path(peer["swatch_path"])
                p_bgr = _read_bgr(p_path) if p_path.exists() else None
                if p_bgr is not None and p_bgr.size > 0:
                    extra_bgrs.append(p_bgr)
                    mixed_ids.append(str(peer.get("swatch_id") or ""))
            preserve_axis = _should_preserve_grain_axis(
                material=str(chosen_sw.get("material") or sampled_material),
                substrate_kind=kind,
                anisotropy=chosen_sw.get("anisotropy"),
            )
            canvas = _quilt_real_swatch(
                sw_bgr,
                w,
                h,
                rng,
                np_rng,
                extra_swatches=extra_bgrs,
                preserve_axis=preserve_axis,
            )
            # Layer subtle script-matched macro physical defects onto the real paper substrate
            if kind == "bw_microfilm_scan":
                gray_m = cv2.cvtColor(np.clip(canvas, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
                canvas = np.repeat(gray_m[:, :, None], 3, axis=2)
                if rng.random() < min(0.55, crease_p * 0.6):
                    _add_fold_creases(canvas, rng, np_rng, count=1)
            else:
                if kind == "water_tidemark_rag" or rng.random() < min(0.55, water_p * 0.70):
                    _add_water_tidemarks(canvas, rng, np_rng, count=rng.randint(1, 3))
                if kind == "folded_creased_genizah" or rng.random() < min(0.60, crease_p * 0.65):
                    _add_fold_creases(canvas, rng, np_rng, count=rng.randint(1, 3))
                if kind == "foxed_vellum_follicle" or rng.random() < min(0.45, fox_p * 0.50):
                    _add_clustered_foxing(canvas, rng, np_rng, n_clusters=rng.randint(1, 3), spots_per_cluster=(5, 14))

            # Subtle asymmetric archival handling edge darkening
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            nx = (xx - w * rng.uniform(0.42, 0.58)) / max(1.0, w * 0.5)
            ny = (yy - h * rng.uniform(0.42, 0.58)) / max(1.0, h * 0.5)
            rad2 = np.clip(nx * nx + ny * ny, 0.0, 2.2)
            vig_strength = rng.uniform(0.05, 0.22)
            canvas *= (1.0 - vig_strength * np.power(rad2 / 2.0, rng.uniform(1.3, 2.2)))[:, :, None]

            sub_info = {
                "substrate_source": "real_swatch_library",
                "swatch_id": str(chosen_sw.get("swatch_id") or ""),
                "swatch_material": str(chosen_sw.get("material") or ""),
                "swatch_script": str(chosen_sw.get("script") or ""),
                "mixed_swatch_count": len(mixed_ids),
                "preserve_axis": bool(preserve_axis),
            }
            return np.clip(canvas, 0, 255).astype(np.uint8), kind, sub_info

    # 3. Procedural fallback (7 diverse realistic historical paper/parchment/microfilm archetypes)
    if kind == "bw_microfilm_scan":
        v = rng.randint(195, 236)
        r = g = b = v
    elif kind == "clean_laid_rag":
        r = rng.randint(186, 224)
        g = max(168, r - rng.randint(7, 16))
        b = max(144, g - rng.randint(8, 22))
    elif kind == "water_tidemark_rag":
        r = rng.randint(172, 212)
        g = max(145, r - rng.randint(10, 22))
        b = max(116, g - rng.randint(12, 26))
    elif kind == "folded_creased_genizah":
        r = rng.randint(160, 204)
        g = max(134, r - rng.randint(12, 24))
        b = max(106, g - rng.randint(14, 28))
    elif kind == "foxed_vellum_follicle":
        r = rng.randint(176, 214)
        g = max(150, r - rng.randint(12, 22))
        b = max(120, g - rng.randint(16, 30))
    elif kind == "fibrous_papyrus_tan":
        r = rng.randint(158, 198)
        g = max(124, r - rng.randint(18, 30))
        b = max(90, g - rng.randint(20, 34))
    else:  # stained_damaged_parchment
        r = rng.randint(146, 192)
        g = max(116, r - rng.randint(16, 28))
        b = max(86, g - rng.randint(18, 34))

    canvas = np.empty((h, w, 3), dtype=np.float32)
    canvas[:, :, 0] = float(b)
    canvas[:, :, 1] = float(g)
    canvas[:, :, 2] = float(r)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lx = rng.uniform(0.15, 0.85) * w
    ly = rng.uniform(0.15, 0.85) * h
    grad_r = np.hypot((xx - lx) / max(1.0, float(w)), (yy - ly) / max(1.0, float(h)))
    canvas *= (1.0 - rng.uniform(0.06, 0.16) * np.clip(grad_r, 0.0, 1.4))[:, :, None]

    if kind == "bw_microfilm_scan":
        # Neutral grayscale archival microfilm / photostat: subtle tonal drift + crisp grain + occasional gutter
        broad = _domain_warped_field(w, h, np_rng, cell_x=rng.randint(180, 360), cell_y=rng.randint(180, 360), warp_px=20.0)
        canvas += broad[:, :, None] * rng.uniform(4.0, 11.0)
        if rng.random() < 0.45:
            _add_fold_creases(canvas, rng, np_rng, count=1)
        # Keep strictly neutral monochrome (a* = 0, b* = 0)
        mono = np.mean(canvas, axis=2, keepdims=True)
        canvas = np.repeat(mono, 3, axis=2)

    elif kind == "clean_laid_rag":
        wire_pitch = rng.uniform(3.2, 5.4)
        wire_amp = rng.uniform(2.2, 4.8)
        canvas += (np.sin(2.0 * math.pi * yy / wire_pitch) * wire_amp)[:, :, None]
        chain_pitch = rng.uniform(52.0, 96.0)
        chain_phase = rng.uniform(0.0, chain_pitch)
        chain_d = np.abs(((xx + chain_phase) % chain_pitch) - chain_pitch * 0.5)
        chain_line = np.exp(-0.5 * (chain_d / 1.4) ** 2) * rng.uniform(3.5, 7.5)
        canvas -= chain_line[:, :, None]
        broad = _domain_warped_field(w, h, np_rng, cell_x=rng.randint(240, 420), cell_y=rng.randint(240, 420), warp_px=20.0)
        canvas += broad[:, :, None] * rng.uniform(3.5, 7.0)
        if rng.random() < 0.65:
            _add_clustered_foxing(canvas, rng, np_rng, n_clusters=rng.randint(1, 2), spots_per_cluster=(4, 10))

    elif kind == "water_tidemark_rag":
        broad = _domain_warped_field(w, h, np_rng, cell_x=rng.randint(180, 340), cell_y=rng.randint(180, 340), warp_px=24.0)
        canvas += broad[:, :, None] * rng.uniform(5.0, 10.0)
        _add_water_tidemarks(canvas, rng, np_rng, count=rng.randint(2, 4))
        if rng.random() < 0.55:
            _add_fold_creases(canvas, rng, np_rng, count=1)

    elif kind == "folded_creased_genizah":
        patch_field = _domain_warped_field(w, h, np_rng, cell_x=rng.randint(120, 260), cell_y=rng.randint(80, 220), warp_px=34.0)
        patch_mask = np.clip((patch_field - 0.55) / 1.2, 0.0, 1.0)
        canvas -= patch_mask[:, :, None] * rng.uniform(16.0, 34.0) * np.array([1.22, 1.02, 0.86], dtype=np.float32)[None, None, :]
        _add_fold_creases(canvas, rng, np_rng, count=rng.randint(2, 4))
        if rng.random() < 0.50:
            _add_water_tidemarks(canvas, rng, np_rng, count=1)
        _add_clustered_foxing(canvas, rng, np_rng, n_clusters=rng.randint(1, 3), spots_per_cluster=(6, 16))

    elif kind == "foxed_vellum_follicle":
        broad = _domain_warped_field(w, h, np_rng, cell_x=rng.randint(160, 320), cell_y=rng.randint(140, 280), warp_px=18.0)
        canvas += broad[:, :, None] * rng.uniform(5.0, 11.0) * np.array([1.15, 1.0, 0.90], dtype=np.float32)[None, None, :]
        stip = np_rng.random((h, w))
        follicles = (stip > rng.uniform(0.985, 0.994)).astype(np.float32)
        follicles = cv2.GaussianBlur(follicles, (3, 3), 0.5)
        canvas -= follicles[:, :, None] * rng.uniform(14.0, 28.0)
        _add_clustered_foxing(canvas, rng, np_rng, n_clusters=rng.randint(3, 6), spots_per_cluster=(10, 26))

    elif kind == "fibrous_papyrus_tan":
        fib_h = cv2.resize(
            np_rng.normal(0.0, 1.0, size=(max(40, h // 3), max(8, w // 90))).astype(np.float32),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        fib_v = cv2.resize(
            np_rng.normal(0.0, 1.0, size=(max(8, h // 95), max(32, w // 4))).astype(np.float32),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        canvas += (fib_h * rng.uniform(6.5, 12.5) + fib_v * rng.uniform(2.5, 5.5))[:, :, None] * np.array(
            [1.18, 1.02, 0.88], dtype=np.float32
        )[None, None, :]
        for _ in range(rng.randint(5, 14)):
            sy = rng.randint(8, h - 9)
            sx0 = rng.randint(0, max(1, w // 3))
            sx1 = rng.randint(min(w - 1, sx0 + w // 4), w - 1)
            col_drop = rng.uniform(12.0, 26.0)
            thick = rng.randint(1, 2)
            canvas[max(0, sy - thick) : min(h, sy + thick + 1), sx0:sx1] -= col_drop
        if rng.random() < 0.50:
            _add_water_tidemarks(canvas, rng, np_rng, count=1)

    else:  # stained_damaged_parchment
        cx_s = rng.randint(48, 175)
        cy_s = rng.randint(48, 175)
        f1 = _domain_warped_field(w, h, np_rng, cell_x=cx_s, cell_y=cy_s, warp_px=rng.uniform(22.0, 56.0))
        dark_patches = np.clip((f1 - rng.uniform(0.15, 0.65)) * 1.15, 0.0, 1.8)
        canvas -= dark_patches[:, :, None] * rng.uniform(18.0, 34.0) * np.array([1.28, 1.04, 0.84], dtype=np.float32)[None, None, :]
        _add_water_tidemarks(canvas, rng, np_rng, count=rng.randint(1, 3))
        if rng.random() < 0.60:
            _add_fold_creases(canvas, rng, np_rng, count=rng.randint(1, 2))
        _add_clustered_foxing(canvas, rng, np_rng, n_clusters=rng.randint(2, 4), spots_per_cluster=(8, 18))

    nx = (xx - w * rng.uniform(0.42, 0.58)) / max(1.0, w * 0.5)
    ny = (yy - h * rng.uniform(0.42, 0.58)) / max(1.0, h * 0.5)
    rad2 = np.clip(nx * nx + ny * ny, 0.0, 2.2)
    vig_strength = rng.uniform(0.07, 0.28) if kind not in {"clean_laid_rag", "bw_microfilm_scan"} else rng.uniform(0.04, 0.13)
    vig = 1.0 - vig_strength * np.power(rad2 / 2.0, rng.uniform(1.3, 2.2))
    canvas *= vig[:, :, None]

    fine_sigma = rng.uniform(3.8, 7.2)
    fine_grain = np_rng.normal(0.0, fine_sigma, size=(h, w, 1)).astype(np.float32)
    canvas += fine_grain
    if kind == "bw_microfilm_scan":
        mono = np.mean(canvas, axis=2, keepdims=True)
        canvas = np.repeat(mono, 3, axis=2)

    return np.clip(canvas, 0, 255).astype(np.uint8), kind, {"substrate_source": "procedural", "swatch_id": ""}


def _make_archival_background(
    width: int,
    height: int,
    rng: random.Random,
    framing_mode: str = "auto",
    substrate_kind: str = "auto",
    *,
    script_hint: str | None = None,
    script_profile: dict[str, Any] | None = None,
    substrate_library: dict[str, Any] | None = None,
    use_real_swatches: bool = True,
) -> tuple[np.ndarray, tuple[int, int, int, int], str, str, dict[str, Any]]:
    """Generate an archival background canvas + interior writable parchment `safe_rect`."""
    preferred_scripts = _SCRIPT_TO_SURVEY_KEYS.get((script_hint or "").strip().lower(), ())
    contours = (substrate_library or {}).get("contours") or []
    mode = framing_mode
    if mode == "auto":
        fw = (script_profile or {}).get("framing_weights") or {}
        if fw:
            # Map survey framing labels cleanly to composer framing modes
            mapped: dict[str, float] = defaultdict(float)
            for k, v in fw.items():
                vf = max(0.0, float(v))
                if k in {"dark_cradle", "cudl_blue_mat", "jts_grid"}:
                    mapped[k] += vf
                else:
                    mapped["full_parchment"] += vf
            if sum(mapped.values()) > 0:
                mkeys = list(mapped.keys())
                mode = rng.choices(mkeys, weights=[mapped[k] for k in mkeys], k=1)[0]
        if mode == "auto":
            u = rng.random()
            if u < 0.50:
                mode = "dark_cradle"
            elif u < 0.78:
                mode = "full_parchment"
            elif u < 0.90:
                mode = "cudl_blue_mat"
            else:
                mode = "jts_grid"

    if mode == "cudl_blue_mat":
        canvas = np.full((height, width, 3), (174, 106, 44), dtype=np.uint8)
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        canvas = np.clip(canvas.astype(np.int16) + np_rng.integers(-6, 7, size=canvas.shape), 0, 255).astype(np.uint8)
        pad_x, pad_y = int(width * 0.075), int(height * 0.065)
        scrap, actual_sub, sub_info = _make_aged_parchment(
            width,
            height,
            rng,
            substrate_kind=substrate_kind,
            script_hint=script_hint,
            script_profile=script_profile,
            substrate_library=substrate_library,
            use_real_swatches=use_real_swatches,
        )
        cnt_hit = _sample_real_leaf_contour(contours, width, height, pad_x, pad_y, rng, preferred_scripts=preferred_scripts) if use_real_swatches else None
        if cnt_hit is not None:
            poly_arr, cid = cnt_hit
            sub_info["edge_contour_id"] = cid
        else:
            poly_pts = []
            for x in range(pad_x, width - pad_x, 48):
                poly_pts.append((x, pad_y + rng.randint(-12, 12)))
            for y in range(pad_y, height - pad_y - 45, 52):
                poly_pts.append((width - pad_x + rng.randint(-14, 14), y))
            for x in range(width - pad_x, pad_x, -48):
                poly_pts.append((x, height - pad_y - 45 + rng.randint(-12, 12)))
            for y in range(height - pad_y - 45, pad_y, -52):
                poly_pts.append((pad_x + rng.randint(-14, 14), y))
            poly_arr = np.asarray(poly_pts, dtype=np.int32)
            sub_info["edge_contour_id"] = ""
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [poly_arr], 255)
        canvas[mask > 0] = scrap[mask > 0]
        for sy in range(pad_y + 110, height - pad_y - 120, 240):
            cv2.line(canvas, (pad_x - 24, sy - 10), (pad_x + 22, sy + 10), (236, 238, 242), 2)
            cv2.line(canvas, (width - pad_x - 22, sy + 10), (width - pad_x + 24, sy - 10), (236, 238, 242), 2)
        safe = (pad_x + 28, pad_y + 28, width - pad_x - 28, height - pad_y - 68)
        return canvas, safe, mode, actual_sub, sub_info

    if mode == "jts_grid":
        canvas = np.full((height, width, 3), (230, 234, 236), dtype=np.uint8)
        for gx in range(0, width, 24):
            cv2.line(canvas, (gx, 0), (gx, height), (196, 208, 196), 2 if gx % 120 == 0 else 1)
        for gy in range(0, height, 24):
            cv2.line(canvas, (0, gy), (width, gy), (196, 208, 196), 2 if gy % 120 == 0 else 1)
        hdr_h = max(60, int(height * 0.05))
        cv2.rectangle(canvas, (0, 0), (width, hdr_h), (24, 24, 26), -1)
        cv2.putText(
            canvas,
            f"ENA-SYNTH {rng.randint(1000, 9999)}.{rng.randint(1, 99)}",
            (32, int(hdr_h * 0.68)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (232, 232, 232),
            2,
            cv2.LINE_AA,
        )
        x0, y0 = int(width * 0.06), hdr_h + 24
        x1, y1 = int(width * 0.94), int(height * 0.94)
        scrap, actual_sub, sub_info = _make_aged_parchment(
            x1 - x0,
            y1 - y0,
            rng,
            substrate_kind=substrate_kind,
            script_hint=script_hint,
            script_profile=script_profile,
            substrate_library=substrate_library,
            use_real_swatches=use_real_swatches,
        )
        sub_info["edge_contour_id"] = ""
        canvas[y0:y1, x0:x1] = scrap
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (118, 108, 95), 2)
        safe = (x0 + 22, y0 + 22, x1 - 22, y1 - 22)
        return canvas, safe, mode, actual_sub, sub_info

    if mode == "dark_cradle":
        bg_val = rng.randint(24, 52)
        canvas = np.full((height, width, 3), (bg_val, bg_val + 2, bg_val + 4), dtype=np.uint8)
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        canvas = np.clip(canvas.astype(np.int16) + np_rng.integers(-4, 5, size=canvas.shape), 0, 255).astype(np.uint8)
        mx = int(width * rng.uniform(0.045, 0.075))
        my = int(height * rng.uniform(0.04, 0.065))
        parch, actual_sub, sub_info = _make_aged_parchment(
            width,
            height,
            rng,
            substrate_kind=substrate_kind,
            script_hint=script_hint,
            script_profile=script_profile,
            substrate_library=substrate_library,
            use_real_swatches=use_real_swatches,
        )
        cnt_hit = _sample_real_leaf_contour(contours, width, height, mx, my, rng, preferred_scripts=preferred_scripts) if use_real_swatches else None
        if cnt_hit is not None:
            poly_arr, cid = cnt_hit
            sub_info["edge_contour_id"] = cid
        else:
            poly_pts = []
            for x in range(mx, width - mx, 60):
                poly_pts.append((x, my + rng.randint(-7, 7)))
            for y in range(my, height - my, 65):
                poly_pts.append((width - mx + rng.randint(-8, 8), y))
            for x in range(width - mx, mx, -60):
                poly_pts.append((x, height - my + rng.randint(-7, 7)))
            for y in range(height - my, my, -65):
                poly_pts.append((mx + rng.randint(-8, 8), y))
            poly_arr = np.asarray(poly_pts, dtype=np.int32)
            sub_info["edge_contour_id"] = ""
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [poly_arr], 255)
        soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (5, 5), 1.4)
        canvas = np.clip(
            canvas.astype(np.float32) * (1.0 - soft[:, :, None]) + parch.astype(np.float32) * soft[:, :, None],
            0,
            255,
        ).astype(np.uint8)
        safe = (mx + 26, my + 26, width - mx - 26, height - my - 26)
        return canvas, safe, mode, actual_sub, sub_info

    # Default: full_parchment with subtle binding gutter shadow on left or right
    canvas, actual_sub, sub_info = _make_aged_parchment(
        width,
        height,
        rng,
        substrate_kind=substrate_kind,
        script_hint=script_hint,
        script_profile=script_profile,
        substrate_library=substrate_library,
        use_real_swatches=use_real_swatches,
    )
    sub_info["edge_contour_id"] = ""
    gutter_x = rng.choice([int(width * 0.03), int(width * 0.97)])
    xs = np.arange(width, dtype=np.float32)
    dist_g = np.abs(xs - float(gutter_x)) / float(max(30, width * 0.10))
    shade = 1.0 - 0.24 * np.clip(1.0 - dist_g, 0.0, 1.0) ** 2
    canvas = np.clip(canvas.astype(np.float32) * shade[None, :, None], 0, 255).astype(np.uint8)
    safe = (28, 28, width - 28, height - 28)
    return canvas, safe, "full_parchment", actual_sub, sub_info


def _apply_archival_finish(canvas: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply crisp archival scanner micro-grain & fiber texture matching real high-frequency spectra."""
    out = canvas.astype(np.float32)
    h, w = out.shape[:2]
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))

    # Crisp unblurred camera/paper micro-texture (lifts log_laplacian_var to match real 5.9–6.5 archival scans)
    lum_grain = np_rng.normal(0.0, rng.uniform(5.2, 9.2), size=(h, w, 1)).astype(np.float32)
    chroma_grain = np_rng.normal(0.0, rng.uniform(1.8, 3.4), size=(h, w, 3)).astype(np.float32)
    out = np.clip(out + lum_grain + chroma_grain, 0, 255).astype(np.uint8)
    return out


def _fit_scale(
    warped: WarpedLine,
    target_w: float,
    target_h: float,
    *,
    min_scale: float = 0.25,
    max_scale: float = 2.2,
) -> float:
    hw, ww = warped.image_bgr.shape[:2]
    sc = min(target_w / float(max(1, ww)), target_h / float(max(1, hw)))
    return max(min_scale, min(max_scale, sc))


def _pick_distinct_origins(
    by_origin: dict[str, list[IsolatedLine]],
    rng: random.Random,
) -> tuple[str, str, str]:
    """Select (origin_a, origin_b, origin_c) maximizing distinct origins (and scripts for C)."""
    origins = sorted(by_origin.keys())
    if len(origins) == 1:
        return origins[0], origins[0], origins[0]
    origin_a = rng.choice(origins)
    others = [o for o in origins if o != origin_a]
    origin_b = rng.choice(others)
    if len(origins) >= 3:
        rem = [o for o in others if o != origin_b]
        # Prefer an origin with a distinct primary script for origin_c if available
        scr_a = by_origin[origin_a][0].script
        diff_scr = [o for o in rem if by_origin[o][0].script != scr_a]
        origin_c = rng.choice(diff_scr if diff_scr else rem)
    else:
        origin_c = origin_b
    return origin_a, origin_b, origin_c


def _select_archival_defects(
    profile: str,
    actual_substrate: str,
    rng: random.Random,
    *,
    enable_3d_curl: bool = True,
    force_defects: Sequence[str] | None = None,
) -> dict[str, bool]:
    """Select which Wave 7+ archival defect families activate for a page."""
    if force_defects is not None:
        fset = {str(x).strip().lower() for x in force_defects}
        return {
            "quill_feathering": "quill_feathering" in fset,
            "palimpsest_undertext": "palimpsest_undertext" in fset,
            "iron_gall_pinholes": "iron_gall_pinholes" in fset,
            "nontext_elements": "nontext_elements" in fset,
            "conservation_artifacts": "conservation_artifacts" in fset,
            "normal_lighting": ("normal_lighting_3d_curl" in fset) or ("normal_lighting" in fset),
            "curl_3d": enable_3d_curl and (("normal_lighting_3d_curl" in fset) or ("curl_3d" in fset)),
            "microfilm_artifacts": "microfilm_artifacts" in fset,
        }

    prof = profile if profile in ARCHIVAL_DEFECT_PROFILES else "auto"
    if prof == "none":
        return {
            "quill_feathering": False,
            "palimpsest_undertext": False,
            "iron_gall_pinholes": False,
            "nontext_elements": False,
            "conservation_artifacts": False,
            "normal_lighting": False,
            "curl_3d": False,
            "microfilm_artifacts": False,
        }

    is_bw = actual_substrate == "bw_microfilm_scan"
    is_damaged_sub = actual_substrate in {"stained_damaged_parchment", "folded_creased_genizah", "water_tidemark_rag"}

    if prof == "light":
        return {
            "quill_feathering": rng.random() < 0.55,
            "palimpsest_undertext": False,
            "iron_gall_pinholes": False,
            "nontext_elements": rng.random() < 0.15,
            "conservation_artifacts": rng.random() < 0.18,
            "normal_lighting": rng.random() < 0.45,
            "curl_3d": False,
            "microfilm_artifacts": is_bw and (rng.random() < 0.65),
        }

    if prof == "heavy":
        return {
            "quill_feathering": True,
            "palimpsest_undertext": (not is_bw) and (rng.random() < 0.55),
            "iron_gall_pinholes": (not is_bw) and (rng.random() < 0.65),
            "nontext_elements": rng.random() < 0.72,
            "conservation_artifacts": rng.random() < 0.80,
            "normal_lighting": True,
            "curl_3d": enable_3d_curl and (rng.random() < 0.75),
            "microfilm_artifacts": is_bw,
        }

    # Default "auto": measured, realism-calibrated substrate-aware archival probabilities
    do_lighting = rng.random() < 0.55
    return {
        "quill_feathering": rng.random() < 0.65,
        "palimpsest_undertext": (not is_bw) and (rng.random() < (0.22 if is_damaged_sub else 0.14)),
        "iron_gall_pinholes": (not is_bw) and (rng.random() < (0.32 if is_damaged_sub else 0.14)),
        "nontext_elements": rng.random() < 0.28,
        "conservation_artifacts": rng.random() < 0.34,
        "normal_lighting": do_lighting,
        "curl_3d": enable_3d_curl and do_lighting and (rng.random() < 0.62),
        "microfilm_artifacts": is_bw and (rng.random() < 0.88),
    }


def compose_multi_orient_page(
    line_bank: Sequence[IsolatedLine],
    recipe: str = "straight_perp_margins",
    *,
    width: int = 1200,
    height: int = 1600,
    seed: int = 42,
    framing_mode: str = "auto",
    substrate_kind: str = "auto",
    archival_finish: bool = True,
    archival_defects: str = "auto",
    enable_3d_curl: bool = True,
    force_defects: Sequence[str] | None = None,
    substrate_library_dir: Path | None = DEFAULT_SUBSTRATE_LIBRARY_DIR,
    survey_json: Path | None = DEFAULT_SUBSTRATE_SURVEY_JSON,
    use_real_swatches: bool = True,
) -> tuple[np.ndarray, list[PlacedLine], dict[str, Any]]:
    """Compose a single multi-orientation, multi-origin synthetic archival page."""
    if not line_bank:
        raise ValueError("line_bank must contain at least one IsolatedLine")
    rec = recipe if recipe in MULTI_ORIENT_RECIPES else "straight_perp_margins"
    rng = random.Random(seed)

    by_origin: dict[str, list[IsolatedLine]] = defaultdict(list)
    for ln in line_bank:
        by_origin[ln.origin_id].append(ln)

    origin_a, origin_b, origin_c = _pick_distinct_origins(by_origin, rng)

    # Keep main-body line heights coherent within Origin A (avoids mixing big biblical lines with tiny Masora glosses)
    body_pool_a = by_origin[origin_a]
    if len(body_pool_a) >= 6:
        hs = sorted(int(ln.image_bgr.shape[0]) for ln in body_pool_a)
        med_h = float(hs[len(hs) // 2])
        coherent = [ln for ln in body_pool_a if 0.62 * med_h <= float(ln.image_bgr.shape[0]) <= 1.55 * med_h]
        if len(coherent) >= 4:
            body_pool_a = coherent

    def _pick(origin_id: str, *, for_body: bool = False) -> IsolatedLine:
        pool = body_pool_a if (for_body and origin_id == origin_a) else by_origin[origin_id]
        return pool[rng.randrange(len(pool))]

    main_script = body_pool_a[0].script if body_pool_a else ""
    sub_lib = _load_substrate_library_cached(substrate_library_dir) if use_real_swatches else None
    script_profile, profile_key = _resolve_script_profile(main_script, survey_json, rng)

    canvas, safe_rect, actual_framing, actual_substrate, sub_info = _make_archival_background(
        width,
        height,
        rng,
        framing_mode=framing_mode,
        substrate_kind=substrate_kind,
        script_hint=main_script,
        script_profile=script_profile,
        substrate_library=sub_lib,
        use_real_swatches=use_real_swatches,
    )

    defect_flags = _select_archival_defects(
        archival_defects,
        actual_substrate,
        rng,
        enable_3d_curl=enable_3d_curl,
        force_defects=force_defects,
    )
    defect_details: dict[str, Any] = {}
    applied_defect_families: list[str] = []

    # Pre-text stage: True Palimpsest undertext (NEVER emitted to PAGE-XML or occupied_mask!)
    if defect_flags["palimpsest_undertext"]:
        pal_meta = apply_palimpsest_undertext(
            canvas,
            line_bank,
            safe_rect,
            rng,
            extract_ink_fn=extract_ink_layer,
            exclude_origin=origin_a,
        )
        if pal_meta.get("applied"):
            defect_details["palimpsest_undertext"] = pal_meta
            applied_defect_families.append("palimpsest_undertext")

    # Select distinct archival ink styles per origin (neutral grayscale on B&W microfilm scans)
    if actual_substrate == "bw_microfilm_scan":
        body_ink = "carbon_black"
        margin_ink_b = "faded_charcoal"
        margin_ink_c = rng.choice(["carbon_black", "faded_charcoal"])
    else:
        body_ink = rng.choice(["iron_gall_dark", "carbon_black", "iron_gall_brown"])
        alt_inks = [k for k in ("iron_gall_brown", "faded_sepia", "faded_charcoal", "iron_gall_dark") if k != body_ink]
        margin_ink_b = rng.choice(alt_inks)
        margin_ink_c = rng.choice([k for k in alt_inks if k != margin_ink_b] + ["vermilion_rubric"])
    sx0, sy0, sx1, sy1 = safe_rect
    sw, sh = sx1 - sx0, sy1 - sy0
    occupied = np.zeros((height, width), dtype=np.uint8)
    fg_ink_mask = np.zeros((height, width), dtype=np.float32) if defect_flags["iron_gall_pinholes"] else None
    placed: list[PlacedLine] = []
    line_seq = 0
    use_quill = bool(defect_flags["quill_feathering"])
    if use_quill:
        applied_defect_families.append("quill_feathering")
        defect_details["quill_feathering"] = {"applied": True}

    body_line_h = max(36.0, min(62.0, sh * 0.038))

    def _place(
        src_line: IsolatedLine,
        *,
        warp_kind: str,
        warp_params: dict[str, Any] | None,
        center_xy: tuple[float, float],
        max_w: float,
        target_h: float,
        rel_scale: float,
        angle_deg: float,
        ink_style: str,
        ink_strength: float,
        zone_role: str,
        region_id: str,
        collision_pad_px: int = 5,
    ) -> PlacedLine | None:
        nonlocal line_seq
        warped = warp_line_with_baseline(src_line, warp_kind=warp_kind, params=warp_params, rng=rng)
        sc = _fit_scale(warped, max_w, target_h)
        res = composite_warped_line(
            canvas,
            warped,
            center_xy=center_xy,
            scale=sc,
            relative_scale=rel_scale,
            angle_deg=angle_deg,
            ink_style=ink_style,
            ink_strength=ink_strength,
            zone_role=zone_role,
            region_id=region_id,
            line_id=f"{region_id}_l{line_seq:03d}",
            occupied_mask=occupied,
            max_overlap_frac=0.015,
            collision_pad_px=collision_pad_px,
            safe_rect=safe_rect,
            quill_dynamics=use_quill,
            quill_rng=rng,
            fg_ink_mask=fg_ink_mask,
        )
        if res is not None:
            placed.append(res)
            line_seq += 1
        return res

    # -----------------------------------------------------------------------
    # Recipe 1: straight_perp_margins (0 deg Origin A body + +-90 deg Origin B margins)
    # -----------------------------------------------------------------------
    if rec == "straight_perp_margins":
        bx0 = sx0 + int(sw * 0.19)
        bx1 = sx1 - int(sw * 0.21)
        by0 = sy0 + int(sh * 0.12)
        by1 = sy1 - int(sh * 0.11)
        y = float(by0 + body_line_h * 0.6)
        row_step = body_line_h * rng.uniform(1.38, 1.56)
        n_body = 0
        while y + body_line_h * 0.5 < by1 and n_body < 14:
            ang = rng.uniform(-1.2, 1.2)
            _place(
                _pick(origin_a, for_body=True),
                warp_kind="straight",
                warp_params={"slant_deg": rng.uniform(-1.0, 1.0)},
                center_xy=((bx0 + bx1) * 0.5 + rng.uniform(-8, 8), y),
                max_w=(bx1 - bx0) * rng.uniform(0.86, 0.98),
                target_h=body_line_h,
                rel_scale=1.0,
                angle_deg=ang,
                ink_style=body_ink,
                ink_strength=rng.uniform(0.86, 0.96),
                zone_role="main_body",
                region_id="r_00",
                collision_pad_px=6,
            )
            y += row_step * rng.uniform(0.94, 1.06)
            n_body += 1

        # Right vertical margin (-90 or +90 deg) from Origin B
        rel_m = rng.uniform(0.62, 0.80)
        mh = body_line_h * rel_m
        right_ang = rng.choice([90.0, -90.0])
        mx = float(bx1 + mh * 0.95)
        while mx + mh * 0.6 < sx1 - 6:
            _place(
                _pick(origin_b),
                warp_kind="straight",
                warp_params={"slant_deg": rng.uniform(-1.2, 1.2)},
                center_xy=(mx, (by0 + by1) * 0.5 + rng.uniform(-45, 45)),
                max_w=(by1 - by0) * rng.uniform(0.62, 0.88),
                target_h=mh,
                rel_scale=rel_m,
                angle_deg=right_ang + rng.uniform(-2.0, 2.0),
                ink_style=margin_ink_b,
                ink_strength=rng.uniform(0.74, 0.88),
                zone_role="margin_right_perp",
                region_id="r_01",
                collision_pad_px=5,
            )
            mx += mh * rng.uniform(1.38, 1.55)

        # Left vertical margin (+90 or -90 deg) from Origin B / C
        left_ang = -right_ang if rng.random() < 0.5 else right_ang
        mx_l = float(bx0 - mh * 0.95)
        while mx_l - mh * 0.6 > sx0 + 6:
            _place(
                _pick(origin_b if rng.random() < 0.7 else origin_c),
                warp_kind="straight",
                warp_params={"slant_deg": rng.uniform(-1.2, 1.2)},
                center_xy=(mx_l, (by0 + by1) * 0.5 + rng.uniform(-60, 60)),
                max_w=(by1 - by0) * rng.uniform(0.55, 0.82),
                target_h=mh,
                rel_scale=rel_m,
                angle_deg=left_ang + rng.uniform(-2.0, 2.0),
                ink_style=margin_ink_b,
                ink_strength=rng.uniform(0.72, 0.86),
                zone_role="margin_left_perp",
                region_id="r_02",
                collision_pad_px=5,
            )
            mx_l -= mh * rng.uniform(1.40, 1.58)

        # Optional top margin note from Origin C
        top_rel = rng.uniform(0.60, 0.76)
        _place(
            _pick(origin_c),
            warp_kind="straight",
            warp_params={"slant_deg": rng.uniform(-1.5, 1.5)},
            center_xy=((bx0 + bx1) * 0.5, sy0 + int(sh * 0.055)),
            max_w=(bx1 - bx0) * 0.72,
            target_h=body_line_h * top_rel,
            rel_scale=top_rel,
            angle_deg=rng.uniform(-2.5, 2.5),
            ink_style=margin_ink_c,
            ink_strength=rng.uniform(0.74, 0.88),
            zone_role="margin_top",
            region_id="r_03",
            collision_pad_px=5,
        )

    # -----------------------------------------------------------------------
    # Recipe 2: diag_postscript (0 deg Origin A body + +-20..60 deg Origin B/C)
    # -----------------------------------------------------------------------
    elif rec == "diag_postscript":
        bx0 = sx0 + int(sw * 0.05)
        bx1 = sx0 + int(sw * 0.68)
        by0 = sy0 + int(sh * 0.05)
        by1 = sy0 + int(sh * 0.66)
        y = float(by0 + body_line_h * 0.6)
        row_step = body_line_h * rng.uniform(1.36, 1.52)
        n_body = 0
        while y + body_line_h * 0.5 < by1 and n_body < 12:
            _place(
                _pick(origin_a, for_body=True),
                warp_kind="straight",
                warp_params={"slant_deg": rng.uniform(-1.2, 1.2)},
                center_xy=((bx0 + bx1) * 0.5 + rng.uniform(-6, 6), y),
                max_w=(bx1 - bx0) * rng.uniform(0.86, 0.96),
                target_h=body_line_h,
                rel_scale=1.0,
                angle_deg=rng.uniform(-1.2, 1.2),
                ink_style=body_ink,
                ink_strength=rng.uniform(0.88, 0.96),
                zone_role="main_body",
                region_id="r_00",
                collision_pad_px=8,
            )
            y += row_step * rng.uniform(0.95, 1.05)
            n_body += 1

        # Diagonal postscript block in bottom area (Origin B, +22..+45 deg or -45..-22 deg)
        diag_ang_1 = rng.choice([1.0, -1.0]) * rng.uniform(22.0, 44.0)
        rel_d1 = rng.uniform(0.68, 0.88)
        dh1 = body_line_h * rel_d1
        step_vec_x = math.sin(math.radians(diag_ang_1)) * (dh1 * 1.48)
        step_vec_y = math.cos(math.radians(diag_ang_1)) * (dh1 * 1.48)
        cx_base = sx0 + sw * 0.42
        cy_base = sy0 + sh * 0.77
        for i in range(4):
            offset = (i - 1.5)
            _place(
                _pick(origin_b),
                warp_kind="straight",
                warp_params={"slant_deg": rng.uniform(-1.5, 1.5)},
                center_xy=(cx_base + offset * step_vec_x, cy_base + offset * step_vec_y),
                max_w=sw * rng.uniform(0.38, 0.54),
                target_h=dh1,
                rel_scale=rel_d1,
                angle_deg=diag_ang_1 + rng.uniform(-2.0, 2.0),
                ink_style=margin_ink_b,
                ink_strength=rng.uniform(0.76, 0.90),
                zone_role="postscript_diag",
                region_id="r_01",
                collision_pad_px=5,
            )

        # Steep diagonal endorsement along right margin (Origin C, +-35..58 deg)
        diag_ang_2 = -math.copysign(rng.uniform(35.0, 58.0), diag_ang_1)
        rel_d2 = rng.uniform(0.58, 0.76)
        dh2 = body_line_h * rel_d2
        for i in range(3):
            cy_r = sy0 + sh * (0.18 + i * 0.19)
            cx_r = sx0 + sw * 0.84
            _place(
                _pick(origin_c),
                warp_kind="straight",
                warp_params={"slant_deg": rng.uniform(-1.5, 1.5)},
                center_xy=(cx_r, cy_r),
                max_w=sw * rng.uniform(0.24, 0.34),
                target_h=dh2,
                rel_scale=rel_d2,
                angle_deg=diag_ang_2 + rng.uniform(-3.0, 3.0),
                ink_style=margin_ink_c,
                ink_strength=rng.uniform(0.72, 0.88),
                zone_role="margin_diag_endorsement",
                region_id="r_02",
                collision_pad_px=5,
            )

    # -----------------------------------------------------------------------
    # Recipe 3: genizah_reuse_180 (0 deg Origin A letter + 180 deg Origin B reply + side margin)
    # -----------------------------------------------------------------------
    elif rec == "genizah_reuse_180":
        bx0 = sx0 + int(sw * 0.05)
        bx1 = sx0 + int(sw * 0.78)
        top_y0 = sy0 + int(sh * 0.05)
        mid_y = sy0 + int(sh * 0.52)

        # Upper 0-deg letter (Origin A)
        y = float(top_y0 + body_line_h * 0.6)
        row_step = body_line_h * rng.uniform(1.38, 1.54)
        n_top = 0
        while y + body_line_h * 0.5 < mid_y - 18 and n_top < 9:
            _place(
                _pick(origin_a, for_body=True),
                warp_kind="straight",
                warp_params={"slant_deg": rng.uniform(-1.4, 1.4)},
                center_xy=((bx0 + bx1) * 0.5 + rng.uniform(-8, 8), y),
                max_w=(bx1 - bx0) * rng.uniform(0.84, 0.96),
                target_h=body_line_h,
                rel_scale=1.0,
                angle_deg=rng.uniform(-1.5, 1.5),
                ink_style=body_ink,
                ink_strength=rng.uniform(0.85, 0.95),
                zone_role="main_body",
                region_id="r_00",
                collision_pad_px=6,
            )
            y += row_step * rng.uniform(0.95, 1.05)
            n_top += 1

        # Lower 180-deg upside-down draft reply (Origin B)
        rel_rep = rng.uniform(0.82, 1.06)
        rep_h = body_line_h * rel_rep
        rep_step = rep_h * rng.uniform(1.38, 1.54)
        y_rep = float(sy1 - int(sh * 0.06) - rep_h * 0.5)
        n_rep = 0
        while y_rep - rep_h * 0.5 > mid_y + 18 and n_rep < 8:
            _place(
                _pick(origin_b),
                warp_kind="straight",
                warp_params={"slant_deg": rng.uniform(-1.5, 1.5)},
                center_xy=((bx0 + bx1) * 0.5 + rng.uniform(-10, 10), y_rep),
                max_w=(bx1 - bx0) * rng.uniform(0.80, 0.95),
                target_h=rep_h,
                rel_scale=rel_rep,
                angle_deg=180.0 + rng.uniform(-2.0, 2.0),
                ink_style=margin_ink_b,
                ink_strength=rng.uniform(0.76, 0.92),
                zone_role="reply_180",
                region_id="r_01",
                collision_pad_px=6,
            )
            y_rep -= rep_step * rng.uniform(0.95, 1.05)
            n_rep += 1

        # Side margin along right edge (+-90 deg, Origin C)
        rel_sm = rng.uniform(0.62, 0.78)
        smh = body_line_h * rel_sm
        side_ang = rng.choice([90.0, -90.0])
        mx = float(bx1 + smh * 1.05)
        while mx + smh * 0.6 < sx1 - 6:
            _place(
                _pick(origin_c),
                warp_kind="straight",
                warp_params={"slant_deg": rng.uniform(-1.2, 1.2)},
                center_xy=(mx, (sy0 + sy1) * 0.5 + rng.uniform(-50, 50)),
                max_w=sh * rng.uniform(0.55, 0.78),
                target_h=smh,
                rel_scale=rel_sm,
                angle_deg=side_ang + rng.uniform(-2.0, 2.0),
                ink_style=margin_ink_c,
                ink_strength=rng.uniform(0.72, 0.88),
                zone_role="margin_side_perp",
                region_id="r_02",
                collision_pad_px=5,
            )
            mx += smh * rng.uniform(1.42, 1.60)

    # -----------------------------------------------------------------------
    # Recipe 4: wrapping_arc_margins (central Origin A body + arced L/U wrapping Origin B/C)
    # -----------------------------------------------------------------------
    elif rec == "wrapping_arc_margins":
        bx0 = sx0 + int(sw * 0.23)
        bx1 = sx1 - int(sw * 0.23)
        by0 = sy0 + int(sh * 0.21)
        by1 = sy1 - int(sh * 0.21)

        body_wave = rng.random() < 0.45
        wave_phase = rng.uniform(0.0, 2.0 * math.pi)
        wave_cycles = rng.uniform(0.7, 1.1)
        y = float(by0 + body_line_h * 0.6)
        row_step = body_line_h * rng.uniform(1.42, 1.58)
        n_body = 0
        while y + body_line_h * 0.5 < by1 and n_body < 10:
            wk = "wave" if body_wave else "straight"
            wp = (
                {"amplitude_px": rng.uniform(5.0, 9.0), "cycles": wave_cycles, "phase": wave_phase + n_body * 0.12}
                if body_wave
                else {"slant_deg": rng.uniform(-1.2, 1.2)}
            )
            _place(
                _pick(origin_a, for_body=True),
                warp_kind=wk,
                warp_params=wp,
                center_xy=((bx0 + bx1) * 0.5, y),
                max_w=(bx1 - bx0) * rng.uniform(0.84, 0.96),
                target_h=body_line_h,
                rel_scale=1.0,
                angle_deg=rng.uniform(-1.0, 1.0),
                ink_style=body_ink,
                ink_strength=rng.uniform(0.88, 0.96),
                zone_role="main_body",
                region_id="r_00",
                collision_pad_px=8,
            )
            y += row_step
            n_body += 1

        rel_arc = rng.uniform(0.64, 0.80)
        ah = body_line_h * rel_arc

        # Top convex arch wrapping above body (Origin B)
        for ti in range(2):
            _place(
                _pick(origin_b),
                warp_kind="arc",
                warp_params={"arc_angle_deg": rng.uniform(26.0, 44.0)},
                center_xy=((sx0 + sx1) * 0.5, sy0 + int(sh * (0.08 + ti * 0.065))),
                max_w=sw * (0.74 - ti * 0.08),
                target_h=ah * 2.2,  # taller bounding box due to arch sagitta
                rel_scale=rel_arc,
                angle_deg=0.0,
                ink_style=margin_ink_b,
                ink_strength=rng.uniform(0.76, 0.90),
                zone_role="wrap_arc_top",
                region_id="r_01",
                collision_pad_px=5,
            )

        # Left outward-bowing arch (+90 deg + convex arc -> curves left '(' around body)
        _place(
            _pick(origin_b),
            warp_kind="arc",
            warp_params={"arc_angle_deg": rng.uniform(24.0, 40.0)},
            center_xy=(sx0 + int(sw * 0.115), (by0 + by1) * 0.5),
            max_w=(by1 - by0) * 0.88,
            target_h=ah * 2.2,
            rel_scale=rel_arc,
            angle_deg=90.0,
            ink_style=margin_ink_b,
            ink_strength=rng.uniform(0.74, 0.88),
            zone_role="wrap_arc_left",
            region_id="r_02",
            collision_pad_px=5,
        )

        # Right outward-bowing arch (-90 deg + convex arc -> curves right ')' around body)
        _place(
            _pick(origin_c),
            warp_kind="arc",
            warp_params={"arc_angle_deg": rng.uniform(24.0, 40.0)},
            center_xy=(sx1 - int(sw * 0.115), (by0 + by1) * 0.5),
            max_w=(by1 - by0) * 0.88,
            target_h=ah * 2.2,
            rel_scale=rel_arc,
            angle_deg=-90.0,
            ink_style=margin_ink_c,
            ink_strength=rng.uniform(0.74, 0.88),
            zone_role="wrap_arc_right",
            region_id="r_03",
            collision_pad_px=5,
        )

        # Bottom concave arch wrapping below body (Origin B/C)
        _place(
            _pick(origin_c),
            warp_kind="arc",
            warp_params={"arc_angle_deg": -rng.uniform(26.0, 44.0)},
            center_xy=((sx0 + sx1) * 0.5, sy1 - int(sh * 0.10)),
            max_w=sw * 0.72,
            target_h=ah * 2.2,
            rel_scale=rel_arc,
            angle_deg=0.0,
            ink_style=margin_ink_c,
            ink_strength=rng.uniform(0.76, 0.90),
            zone_role="wrap_arc_bottom",
            region_id="r_04",
            collision_pad_px=5,
        )

    # -----------------------------------------------------------------------
    # Recipe 5: wavy_multi_origin (buckled parchment wave/perspective Origin A + angled/arced B & C)
    # -----------------------------------------------------------------------
    else:
        bx0 = sx0 + int(sw * 0.06)
        bx1 = sx0 + int(sw * 0.71)
        by0 = sy0 + int(sh * 0.08)
        by1 = sy0 + int(sh * 0.76)

        base_cycles = rng.uniform(0.95, 1.55)
        base_phase = rng.uniform(0.0, 2.0 * math.pi)
        base_amp = rng.uniform(11.0, 19.0)
        y = float(by0 + body_line_h * 0.9)
        row_step = body_line_h * rng.uniform(1.62, 1.82)
        n_body = 0
        while y + body_line_h * 0.9 < by1 and n_body < 10:
            # Mix sinusoidal parchment buckling with occasional binding-edge perspective foreshortening
            if n_body % 4 == 3:
                wk = "perspective"
                wp: dict[str, Any] = {
                    "left_scale": 1.0,
                    "right_scale": round(rng.uniform(0.72, 0.85), 3),
                    "y_skew": round(rng.uniform(-0.14, 0.14), 3),
                    "x_foreshorten": round(rng.uniform(0.03, 0.07), 3),
                }
                tgt_h = body_line_h * 1.25
            else:
                wk = "wave"
                wp = {
                    "amplitude_px": round(base_amp * rng.uniform(0.85, 1.15), 2),
                    "cycles": round(base_cycles, 3),
                    "phase": round(base_phase + n_body * 0.22, 3),
                    "slant_deg": round(rng.uniform(-1.5, 1.5), 2),
                }
                tgt_h = body_line_h * 1.65
            _place(
                _pick(origin_a, for_body=True),
                warp_kind=wk,
                warp_params=wp,
                center_xy=((bx0 + bx1) * 0.5 + rng.uniform(-6, 6), y),
                max_w=(bx1 - bx0) * rng.uniform(0.86, 0.96),
                target_h=tgt_h,
                rel_scale=1.0,
                angle_deg=rng.uniform(-1.5, 1.5),
                ink_style=body_ink,
                ink_strength=rng.uniform(0.86, 0.95),
                zone_role="main_body_wavy",
                region_id="r_00",
                collision_pad_px=6,
            )
            y += row_step
            n_body += 1

        # Right-side angled & arced glosses (Origin B)
        rel_b = rng.uniform(0.60, 0.78)
        gb_h = body_line_h * rel_b
        for gi in range(3):
            cy_g = sy0 + sh * (0.19 + gi * 0.22)
            _place(
                _pick(origin_b),
                warp_kind="arc" if gi % 2 == 0 else "wave",
                warp_params=(
                    {"arc_angle_deg": rng.choice([-1.0, 1.0]) * rng.uniform(22.0, 38.0)}
                    if gi % 2 == 0
                    else {"amplitude_px": rng.uniform(7.0, 12.0), "cycles": 0.9, "phase": rng.uniform(0.0, 6.28)}
                ),
                center_xy=(sx0 + sw * 0.85, cy_g),
                max_w=sw * 0.25,
                target_h=gb_h * 1.9,
                rel_scale=rel_b,
                angle_deg=rng.choice([-1.0, 1.0]) * rng.uniform(22.0, 48.0),
                ink_style=margin_ink_b,
                ink_strength=rng.uniform(0.75, 0.90),
                zone_role="gloss_angled_b",
                region_id="r_01",
                collision_pad_px=5,
            )

        # Bottom curved commentary / secondary-script note (Origin C)
        rel_c = rng.uniform(0.66, 0.84)
        gc_h = body_line_h * rel_c
        for ci in range(2):
            _place(
                _pick(origin_c),
                warp_kind="arc",
                warp_params={"arc_angle_deg": -rng.uniform(22.0, 40.0)},
                center_xy=((sx0 + sx1) * 0.48, sy0 + sh * (0.835 + ci * 0.075)),
                max_w=sw * (0.68 - ci * 0.10),
                target_h=gc_h * 2.0,
                rel_scale=rel_c,
                angle_deg=rng.uniform(-8.0, 8.0),
                ink_style=margin_ink_c,
                ink_strength=rng.uniform(0.75, 0.90),
                zone_role="gloss_curved_c",
                region_id="r_02",
                collision_pad_px=5,
            )

    # Post-text archival defect stages (guaranteed collision-free diagrams, pinholes, conservation, 3D curl, microfilm)
    if defect_flags["nontext_elements"]:
        nt_meta = apply_nontext_manuscript_elements(
            canvas,
            occupied,
            safe_rect,
            rng,
            substrate_kind=actual_substrate,
        )
        if nt_meta.get("applied"):
            defect_details["nontext_elements"] = nt_meta
            applied_defect_families.append("nontext_elements")

    if defect_flags["iron_gall_pinholes"] and fg_ink_mask is not None:
        backing = (174, 106, 44) if actual_framing == "cudl_blue_mat" else (32, 34, 38)
        ig_meta = apply_iron_gall_pinholes(
            canvas,
            fg_ink_mask,
            rng,
            max_pinholes=16 if archival_defects == "heavy" else 11,
            backing_bgr=backing,
        )
        if ig_meta.get("applied"):
            defect_details["iron_gall_pinholes"] = ig_meta
            applied_defect_families.append("iron_gall_pinholes")

    if defect_flags["conservation_artifacts"]:
        cons_meta = apply_conservation_artifacts(
            canvas,
            safe_rect,
            rng,
            occupied_mask=occupied,
            framing_mode=actual_framing,
            substrate_kind=actual_substrate,
        )
        if cons_meta.get("applied"):
            defect_details["conservation_artifacts"] = cons_meta
            applied_defect_families.append("conservation_artifacts")

    if defect_flags["normal_lighting"] or defect_flags["curl_3d"]:
        canvas, c3d_meta = apply_3d_normal_lighting_and_curl(
            canvas,
            placed,
            rng,
            enable_lighting=bool(defect_flags["normal_lighting"]),
            enable_curl=bool(defect_flags["curl_3d"]),
        )
        if c3d_meta.get("applied"):
            defect_details["normal_lighting_3d_curl"] = c3d_meta
            applied_defect_families.append("normal_lighting_3d_curl")

    if archival_finish:
        canvas = _apply_archival_finish(canvas, rng)
        if actual_substrate == "bw_microfilm_scan":
            gray_fin = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
            canvas = cv2.cvtColor(gray_fin, cv2.COLOR_GRAY2BGR)

    if defect_flags["microfilm_artifacts"]:
        canvas, mf_meta = apply_microfilm_artifacts(canvas, rng)
        if mf_meta.get("applied"):
            defect_details["microfilm_artifacts"] = mf_meta
            applied_defect_families.append("microfilm_artifacts")

    used_origins = sorted({ln.origin_id for ln in placed})
    used_scripts = sorted({ln.script for ln in placed})
    page_meta: dict[str, Any] = {
        "recipe": rec,
        "seed": seed,
        "width": width,
        "height": height,
        "framing_mode": actual_framing,
        "substrate_kind": actual_substrate,
        "substrate_source": str(sub_info.get("substrate_source") or "procedural"),
        "swatch_id": str(sub_info.get("swatch_id") or ""),
        "edge_contour_id": str(sub_info.get("edge_contour_id") or ""),
        "script_profile_used": profile_key,
        "archival_defects": {
            "profile": archival_defects if archival_defects in ARCHIVAL_DEFECT_PROFILES else "auto",
            "applied_families": applied_defect_families,
            "details": defect_details,
        },
        "origins": {
            "main_origin_id": origin_a,
            "secondary_origin_b": origin_b,
            "secondary_origin_c": origin_c,
            "used_origins": used_origins,
            "distinct_origin_count": len(used_origins),
            "scripts_present": used_scripts,
        },
        "line_count": len(placed),
        "lines": [ln.to_meta_dict() for ln in placed],
    }
    return canvas, placed, page_meta


def write_kraken_blla_pagexml(
    out_xml: Path,
    img_filename: str,
    width: int,
    height: int,
    placed_lines: Sequence[PlacedLine],
) -> int:
    """Write Kraken `blla_wave4_archival --resize fail`-compatible PAGE-XML 2019.

    Strictly uses `TextRegion` -> `structure {type:text;}` and
    `TextLine` -> `structure {type:default;}` with exact curved baselines & polygons.
    """
    ET.register_namespace("", PAGE_NS)
    pcgts = ET.Element(f"{{{PAGE_NS}}}PcGts")
    meta = ET.SubElement(pcgts, f"{{{PAGE_NS}}}Metadata")
    ET.SubElement(meta, f"{{{PAGE_NS}}}Creator").text = "Rediscover-SynthLab-MultiOrient-W7"
    page_el = ET.SubElement(
        pcgts,
        f"{{{PAGE_NS}}}Page",
        {"imageFilename": img_filename, "imageWidth": str(width), "imageHeight": str(height)},
    )

    by_reg: dict[str, list[PlacedLine]] = defaultdict(list)
    for ln in placed_lines:
        by_reg[ln.region_id].append(ln)

    total_lines = 0
    for ridx, reg_id in enumerate(sorted(by_reg.keys())):
        rlines = [ln for ln in by_reg[reg_id] if len(ln.baseline) >= 2 and len(ln.polygon) >= 3]
        if not rlines:
            continue
        all_pts = np.asarray([pt for ln in rlines for pt in ln.polygon], dtype=np.int32)
        hull = cv2.convexHull(all_pts).reshape(-1, 2)
        if len(hull) < 3:
            xs, ys = all_pts[:, 0], all_pts[:, 1]
            r_poly = [
                (int(xs.min()), int(ys.min())),
                (int(xs.max()), int(ys.min())),
                (int(xs.max()), int(ys.max())),
                (int(xs.min()), int(ys.max())),
            ]
        else:
            r_poly = [(int(p[0]), int(p[1])) for p in hull]

        r_el = ET.SubElement(
            page_el,
            f"{{{PAGE_NS}}}TextRegion",
            {"id": f"r_{ridx:02d}", "custom": "structure {type:text;}"},
        )
        ET.SubElement(r_el, f"{{{PAGE_NS}}}Coords", {"points": " ".join(f"{x},{y}" for x, y in r_poly)})
        for lidx, ln in enumerate(rlines):
            tl = ET.SubElement(
                r_el,
                f"{{{PAGE_NS}}}TextLine",
                {"id": f"r{ridx:02d}_l{lidx:03d}", "custom": "structure {type:default;}"},
            )
            ET.SubElement(tl, f"{{{PAGE_NS}}}Coords", {"points": " ".join(f"{x},{y}" for x, y in ln.polygon)})
            ET.SubElement(tl, f"{{{PAGE_NS}}}Baseline", {"points": " ".join(f"{x},{y}" for x, y in ln.baseline)})
            te = ET.SubElement(tl, f"{{{PAGE_NS}}}TextEquiv")
            ET.SubElement(te, f"{{{PAGE_NS}}}Unicode").text = ln.text
            total_lines += 1

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(ET.tostring(pcgts, encoding="unicode"), encoding="utf-8")
    return total_lines


def _qc_color_for_line(ln: PlacedLine) -> tuple[int, int, int]:
    """Return distinct BGR highlight color by orientation / role for visual QC."""
    role = ln.zone_role
    ang = abs(((ln.angle_deg + 180.0) % 360.0) - 180.0)
    if "wrap_arc" in role or ln.warp_kind == "arc":
        return (0, 215, 255)  # Gold-yellow: curved/arced margins
    if abs(ang - 180.0) <= 20.0 or "180" in role:
        return (40, 60, 245)  # Crimson-red: 180-deg reuse reply
    if abs(ang - 90.0) <= 18.0 or "perp" in role:
        return (235, 70, 235)  # Vivid magenta: +-90-deg perpendicular margins
    if ang >= 15.0 or "diag" in role:
        return (245, 210, 40)  # Bright cyan: diagonal postscripts / glosses
    if ln.warp_kind in {"wave", "perspective"}:
        return (60, 230, 140)  # Mint-green: wavy/perspective main body
    return (55, 215, 70)  # Emerald green: upright 0-deg main body


def draw_multi_orient_qc_overlay(
    img_bgr: np.ndarray,
    placed_lines: Sequence[PlacedLine],
    *,
    recipe: str = "",
    origins_info: dict[str, Any] | None = None,
) -> np.ndarray:
    """Draw color-coded curved baselines + faint polygons + compact legend for instant QC."""
    vis = img_bgr.copy()
    poly_layer = img_bgr.copy()

    for ln in placed_lines:
        col = _qc_color_for_line(ln)
        if len(ln.polygon) >= 3:
            ppts = np.asarray(ln.polygon, dtype=np.int32)
            cv2.polylines(poly_layer, [ppts], isClosed=True, color=col, thickness=1, lineType=cv2.LINE_AA)
    vis = cv2.addWeighted(vis, 0.72, poly_layer, 0.28, 0.0)

    for ln in placed_lines:
        col = _qc_color_for_line(ln)
        if len(ln.baseline) >= 2:
            bpts = np.asarray(ln.baseline, dtype=np.int32)
            cv2.polylines(vis, [bpts], isClosed=False, color=(15, 15, 15), thickness=4, lineType=cv2.LINE_AA)
            cv2.polylines(vis, [bpts], isClosed=False, color=col, thickness=2, lineType=cv2.LINE_AA)
            # Mark baseline start point
            cv2.circle(vis, (int(bpts[0, 0]), int(bpts[0, 1])), 4, col, -1, lineType=cv2.LINE_AA)

    # Compact translucent header banner with recipe, origins & color legend
    h, w = vis.shape[:2]
    bar_h = 54
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (18, 20, 24), -1)
    vis = cv2.addWeighted(vis, 0.25, overlay, 0.75, 0.0)

    used_origins = (origins_info or {}).get("used_origins") or sorted({ln.origin_id for ln in placed_lines})
    scripts = (origins_info or {}).get("scripts_present") or sorted({ln.script for ln in placed_lines})
    title = f"Recipe: {recipe} | Lines: {len(placed_lines)} | Origins ({len(used_origins)}): {', '.join(used_origins[:3])} | Scripts: {', '.join(scripts[:3])}"
    cv2.putText(vis, title[:118], (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (242, 244, 248), 1, cv2.LINE_AA)

    legend = [
        ("0 deg Body", (55, 215, 70)),
        ("+-90 Perp", (235, 70, 235)),
        ("Diagonal", (245, 210, 40)),
        ("180 Reuse", (40, 60, 245)),
        ("Arc / Curve", (0, 215, 255)),
    ]
    lx = 14
    for lbl, col in legend:
        cv2.line(vis, (lx, 40), (lx + 22, 40), col, 3, lineType=cv2.LINE_AA)
        cv2.putText(vis, lbl, (lx + 28, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 232, 236), 1, cv2.LINE_AA)
        lx += 145
    return vis


def generate_multi_orient_dataset(
    sources: Path | Sequence[Path] | None = None,
    output_dir: Path = Path("data/eval/synth_multi_orient"),
    *,
    line_bank: Sequence[IsolatedLine] | None = None,
    count: int = 10,
    recipes: list[str] | None = None,
    recipe_weights: dict[str, float] | None = None,
    seed: int = 42,
    width: int = 1200,
    height: int = 1600,
    exclude_stems: set[str] | None = None,
    image_format: str = "jpg",
    write_qc_overlays: bool = True,
    qc_sheet: bool = True,
    framing_mode: str = "auto",
    archival_finish: bool = True,
    archival_defects: str = "auto",
    enable_3d_curl: bool = True,
    substrate_library_dir: Path | None = DEFAULT_SUBSTRATE_LIBRARY_DIR,
    survey_json: Path | None = DEFAULT_SUBSTRATE_SURVEY_JSON,
    use_real_swatches: bool = True,
    max_lines: int = 500,
    max_lines_per_origin: int = 100,
) -> dict[str, Any]:
    """Generate a full multi-orientation, multi-origin synthetic PAGE-XML + sidecar + QC dataset."""
    if line_bank is not None:
        bank = list(line_bank)
    elif sources is not None:
        bank = load_isolated_line_bank(
            sources,
            max_lines=max_lines,
            max_lines_per_origin=max_lines_per_origin,
            exclude_stems=exclude_stems,
            seed=seed,
        )
    else:
        raise ValueError("Either `sources` or `line_bank` must be provided")

    if not bank:
        raise ValueError("No valid isolated lines found after loading/quarantine filtering")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    chosen_recipes = [r for r in (recipes or list(MULTI_ORIENT_RECIPES)) if r in MULTI_ORIENT_RECIPES]
    if not chosen_recipes:
        chosen_recipes = list(MULTI_ORIENT_RECIPES)

    rng = random.Random(seed)
    ext = "png" if image_format.lower() == "png" else "jpg"

    # Build recipe schedule (weighted or balanced round-robin)
    schedule: list[str] = []
    if recipe_weights:
        w_vals = [max(0.0, float(recipe_weights.get(r, 0.0))) for r in chosen_recipes]
        if sum(w_vals) <= 0.0:
            w_vals = [1.0] * len(chosen_recipes)
        for _ in range(count):
            schedule.append(rng.choices(chosen_recipes, weights=w_vals, k=1)[0])
    else:
        for idx in range(count):
            schedule.append(chosen_recipes[idx % len(chosen_recipes)])

    total_lines = 0
    recipe_counts: dict[str, int] = defaultdict(int)
    defect_counts: dict[str, int] = defaultdict(int)
    page_records: list[dict[str, Any]] = []
    qc_thumbs: list[np.ndarray] = []

    for idx, rec in enumerate(schedule):
        page_seed = seed + idx * 31
        canvas, placed, meta = compose_multi_orient_page(
            bank,
            recipe=rec,
            width=width,
            height=height,
            seed=page_seed,
            framing_mode=framing_mode,
            archival_finish=archival_finish,
            archival_defects=archival_defects,
            enable_3d_curl=enable_3d_curl,
            substrate_library_dir=substrate_library_dir,
            survey_json=survey_json,
            use_real_swatches=use_real_swatches,
        )
        stem = f"mo_{idx:04d}_{rec}"
        img_name = f"{stem}.{ext}"
        xml_name = f"{stem}.xml"
        meta_name = f"{stem}.meta.json"

        img_path = output_dir / img_name
        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        if ext == "png":
            pil_img.save(img_path, format="PNG")
        else:
            pil_img.save(img_path, format="JPEG", quality=rng.randint(84, 92))

        n_written = write_kraken_blla_pagexml(output_dir / xml_name, img_name, width, height, placed)
        total_lines += n_written
        recipe_counts[rec] += 1
        applied_fams = list((meta.get("archival_defects") or {}).get("applied_families") or [])
        for fam in applied_fams:
            defect_counts[fam] += 1

        qc_path_str = ""
        if write_qc_overlays or (qc_sheet and len(qc_thumbs) < 10):
            qc_img = draw_multi_orient_qc_overlay(canvas, placed, recipe=rec, origins_info=meta["origins"])
            if write_qc_overlays:
                qc_p = output_dir / f"{stem}_qc.jpg"
                Image.fromarray(cv2.cvtColor(qc_img, cv2.COLOR_BGR2RGB)).save(qc_p, format="JPEG", quality=90)
                qc_path_str = str(qc_p)
            if qc_sheet and len(qc_thumbs) < 10:
                thumb = cv2.resize(qc_img, (360, 480), interpolation=cv2.INTER_AREA)
                qc_thumbs.append(thumb)

        meta_full = {
            "page_id": stem,
            "image_filename": img_name,
            "xml_filename": xml_name,
            "qc_overlay_path": qc_path_str,
            **meta,
        }
        (output_dir / meta_name).write_text(json.dumps(meta_full, ensure_ascii=False, indent=2), encoding="utf-8")
        page_records.append(
            {
                "page_id": stem,
                "recipe": rec,
                "image_path": str(img_path),
                "xml_path": str(output_dir / xml_name),
                "meta_path": str(output_dir / meta_name),
                "qc_overlay_path": qc_path_str,
                "lines_placed": n_written,
                "distinct_origins": meta["origins"]["distinct_origin_count"],
                "scripts": meta["origins"]["scripts_present"],
                "archival_defects": applied_fams,
            }
        )

    qc_sheet_path = ""
    if qc_sheet and qc_thumbs:
        cols = min(5, len(qc_thumbs))
        rows = (len(qc_thumbs) + cols - 1) // cols
        sheet = np.full((rows * 480, cols * 360, 3), 24, dtype=np.uint8)
        for ti, th in enumerate(qc_thumbs):
            rr, cc = divmod(ti, cols)
            sheet[rr * 480 : (rr + 1) * 480, cc * 360 : (cc + 1) * 360] = th
        qp = output_dir / "qc_sheet_multi_orient.jpg"
        Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB)).save(qp, format="JPEG", quality=90)
        qc_sheet_path = str(qp)

    unique_origins = sorted({ln.origin_id for ln in bank})
    summary = {
        "output_dir": str(output_dir),
        "line_bank_size": len(bank),
        "available_origins": unique_origins,
        "pages_generated": len(page_records),
        "lines_placed": total_lines,
        "recipe_counts": dict(recipe_counts),
        "archival_defect_counts": dict(defect_counts),
        "qc_sheet_path": qc_sheet_path,
        "pages": page_records,
    }
    (output_dir / "multi_orient_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
