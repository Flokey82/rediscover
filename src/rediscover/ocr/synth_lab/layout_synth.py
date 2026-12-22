"""Multi-Zone Layout & Segmentation Synthetic PAGE-XML Generator (Wave 4 / Segmentation Hardening).

Composes realistic, ground-truthed multi-region historical manuscript pages from clean line crops
(or existing single-zone PAGE-XML lines) with 100% verbatim text GT and exact PAGE-XML 2019
region/line polygons + baselines — targeting the exact archival layout traps that choke stock
`blla.mlmodel` and baseline segmenters:
  1. `marginal_glosses` — Main text block + narrow side marginalia column (upright or 90-deg rotated)
  2. `bilingual_two_column` — Facing 2-column codex/psalter layout with central binding gutter shadow
  3. `interlinear_gloss` — Main lines with smaller, lighter interlinear annotations tucked between baselines
  4. `ledger_table` — Ruled horizontal/vertical ledger/budget/astronomical table cells
  5. `cudl_blue_mat_scrap` — Irregular torn parchment scrap on a bright-blue CUDL archival mat with white conservation stitching
  6. `jts_graph_grid_card` — Parchment fragment over JTS/ENA millimeter graph-paper grid + black shelfmark header bar
"""

from __future__ import annotations

import json
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}

LAYOUT_TEMPLATES: tuple[str, ...] = (
    "marginal_glosses",
    "bilingual_two_column",
    "interlinear_gloss",
    "ledger_table",
    "cudl_blue_mat_scrap",
    "jts_graph_grid_card",
)


@dataclass
class LineSample:
    image_bgr: np.ndarray
    text: str
    source_id: str


def _read_bgr(path: Path) -> np.ndarray | None:
    raw = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def load_line_pool(source_dir: Path, max_lines: int = 250) -> list[LineSample]:
    """Load clean line crops from either line-pair (`img + .gt.txt/.txt`) or PAGE-XML directories."""
    pool: list[LineSample] = []
    if not source_dir.exists():
        return pool

    xmls = sorted(p for p in source_dir.rglob("*.xml") if not p.name.startswith("._"))
    if xmls:
        for xp in xmls:
            if len(pool) >= max_lines:
                break
            try:
                root = ET.parse(xp).getroot()
            except Exception:
                continue
            page_el = next((el for el in root.iter() if el.tag.endswith("Page")), None)
            if page_el is None:
                continue
            img_name = page_el.attrib.get("imageFilename") or ""
            ip = xp.parent / Path(img_name).name if img_name else None
            if ip is None or not ip.exists():
                ip = next((xp.parent / f"{xp.stem}{ext}" for ext in IMG_EXTS if (xp.parent / f"{xp.stem}{ext}").exists()), None)
            if ip is None:
                continue
            bgr = _read_bgr(ip)
            if bgr is None:
                continue
            H, W = bgr.shape[:2]
            for li, tl in enumerate(el for el in root.iter() if el.tag.endswith("TextLine")):
                if len(pool) >= max_lines:
                    break
                txt = ""
                pts: list[tuple[int, int]] = []
                for ch in tl:
                    if ch.tag.endswith("Coords") and ch.attrib.get("points"):
                        for tok in ch.attrib["points"].split():
                            if "," in tok:
                                a, b = tok.split(",")[:2]
                                pts.append((int(float(a)), int(float(b))))
                    elif ch.tag.endswith("TextEquiv"):
                        for u in ch:
                            if u.tag.endswith("Unicode") and u.text:
                                txt = u.text.strip()
                                break
                if not txt or len(pts) < 3:
                    continue
                xs = [max(0, min(W - 1, p[0])) for p in pts]
                ys = [max(0, min(H - 1, p[1])) for p in pts]
                x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                if (x1 - x0) < 20 or (y1 - y0) < 12:
                    continue
                crop = bgr[y0:y1, x0:x1].copy()
                pool.append(LineSample(image_bgr=crop, text=txt, source_id=f"{xp.stem}_l{li}"))
        if pool:
            return pool

    # Fallback: line-pair files (`*.png/*.jpg` + `.gt.txt`/`.txt`)
    for ip in sorted(source_dir.rglob("*")):
        if len(pool) >= max_lines:
            break
        if not ip.is_file() or ip.suffix.lower() not in IMG_EXTS or ip.name.startswith("._"):
            continue
        gt_p = ip.with_suffix(".gt.txt") if ip.with_suffix(".gt.txt").exists() else ip.with_suffix(".txt")
        if not gt_p.exists():
            continue
        txt = gt_p.read_text(encoding="utf-8", errors="replace").strip()
        if not txt:
            continue
        bgr = _read_bgr(ip)
        if bgr is None or bgr.shape[0] < 10 or bgr.shape[1] < 16:
            continue
        pool.append(LineSample(image_bgr=bgr, text=txt, source_id=ip.stem))
    return pool


def _make_parchment_canvas(
    w: int,
    h: int,
    rng: random.Random,
    base_bgr: tuple[int, int, int] | None = None,
    *,
    use_real_swatches: bool = True,
    substrate_library_dir: Path | None = Path("data/synth_substrate_library"),
) -> np.ndarray:
    """Create a crisp archival parchment/paper canvas using real CC-BY swatches when available."""
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    if use_real_swatches and base_bgr is None and substrate_library_dir is not None:
        try:
            from rediscover.ocr.synth_lab.multi_orient_composer import (
                _load_substrate_library_cached,
                _quilt_real_swatch,
                _select_tone_matched_peer_swatches,
                _should_preserve_grain_axis,
            )

            lib = _load_substrate_library_cached(substrate_library_dir)
            swatches = list((lib or {}).get("swatches") or [])
            # Keep only bright, legible paper/parchment swatches (L* >= 55, non-microfilm)
            legible = [
                s for s in swatches
                if str(s.get("material") or "") != "bw_microfilm_scan"
                and isinstance(s.get("lab_median"), (list, tuple))
                and len(s["lab_median"]) >= 1
                and float(s["lab_median"][0]) >= 55.0
            ]
            if legible and lib is not None:
                lib_dir: Path = lib["lib_dir"]
                chosen = rng.choice(legible)
                sw_p = lib_dir / chosen["rel_path"] if chosen.get("rel_path") else Path(chosen["swatch_path"])
                sw_bgr = _read_bgr(sw_p) if sw_p.exists() else None
                if sw_bgr is not None and sw_bgr.size > 0 and float(sw_bgr.mean()) >= 125.0:
                    same_mat = [s for s in legible if s.get("material") == chosen.get("material")]
                    peers = _select_tone_matched_peer_swatches(chosen, same_mat or legible, rng, max_peers=4)
                    extra_bgrs = []
                    for peer in peers:
                        pp = lib_dir / peer["rel_path"] if peer.get("rel_path") else Path(peer["swatch_path"])
                        pb = _read_bgr(pp) if pp.exists() else None
                        if pb is not None and pb.size > 0 and float(pb.mean()) >= 120.0:
                            extra_bgrs.append(pb)
                    preserve = _should_preserve_grain_axis(
                        material=str(chosen.get("material") or ""),
                        anisotropy=chosen.get("anisotropy"),
                    )
                    quilted = _quilt_real_swatch(
                        sw_bgr, w, h, rng, np_rng, extra_swatches=extra_bgrs, preserve_axis=preserve
                    )
                    return np.clip(quilted, 0, 255).astype(np.uint8)
        except Exception:
            pass

    if base_bgr is None:
        # Warm parchment / archival rag paper fallback with multi-octave crisp grain
        b = rng.randint(172, 206)
        g = rng.randint(196, 224)
        r = rng.randint(212, 236)
        base_bgr = (b, g, r)
    canvas = np.full((h, w, 3), base_bgr, dtype=np.float32)
    coarse = cv2.resize(
        np_rng.normal(0.0, 6.0, size=(max(8, h // 48), max(8, w // 48), 1)).astype(np.float32),
        (w, h),
        interpolation=cv2.INTER_CUBIC,
    )[:, :, None]
    mid = cv2.resize(
        np_rng.normal(0.0, 3.8, size=(max(16, h // 8), max(16, w // 8), 1)).astype(np.float32),
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )[:, :, None]
    fine = np_rng.normal(0.0, 3.2, size=(h, w, 3)).astype(np.float32)
    canvas = np.clip(canvas + coarse + mid + fine, 0, 255).astype(np.uint8)
    return canvas


def _blend_line_onto_canvas(
    canvas: np.ndarray,
    crop_bgr: np.ndarray,
    x0: int,
    y0: int,
    target_w: int,
    target_h: int,
    *,
    alpha_scale: float = 0.94,
    rotate_ccw_90: bool = False,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]] | None:
    """Seamlessly transfer ink strokes (zero crop-box seams) onto `canvas` & return (poly, baseline)."""
    H, W = canvas.shape[:2]
    src = crop_bgr
    if rotate_ccw_90:
        src = cv2.rotate(src, cv2.ROTATE_90_COUNTERCLOCKWISE)

    sh, sw = src.shape[:2]
    # Prevent squishing an ultra-wide full line into a tiny narrow margin/table column:
    # slice a clean contiguous segment instead of shrinking text to an illegible 6px smudge.
    if not rotate_ccw_90 and target_w > 24 and target_h > 14:
        max_src_w = int(round(sh * (target_w / float(target_h)) * 1.35))
        if sw > max_src_w and max_src_w >= max(48, sh * 2):
            src = src[:, :max_src_w]
            sh, sw = src.shape[:2]

    scale = min(target_w / float(max(1, sw)), target_h / float(max(1, sh)))
    nw = max(12, int(round(sw * scale)))
    nh = max(12, int(round(sh * scale)))
    if x0 + nw >= W:
        nw = max(12, W - x0 - 2)
    if y0 + nh >= H:
        nh = max(12, H - y0 - 2)
    if x0 < 0 or y0 < 0 or x0 + nw > W or y0 + nh > H or nw < 12 or nh < 12:
        return None

    resized = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)
    # Seamless ink-alpha extraction (strictly maps source paper background -> 0.0 -> ZERO crop-box seams!)
    try:
        from rediscover.ocr.synth_lab.multi_orient_composer import extract_ink_layer

        ink_alpha = extract_ink_layer(resized)
    except Exception:
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg = float(np.percentile(gray, 88))
        ink_alpha = np.clip((bg - gray - 12.0) / max(30.0, bg * 0.55), 0.0, 1.0)

    # Softly fade outer 2px border of alpha to guarantee zero edge cutoffs from neighbor descenders
    if nh >= 16 and nw >= 16:
        ink_alpha[0, :] *= 0.25
        ink_alpha[-1, :] *= 0.25
        ink_alpha[:, 0] *= 0.25
        ink_alpha[:, -1] *= 0.25

    eff_alpha = np.clip(ink_alpha * float(alpha_scale), 0.0, 0.98)[:, :, None]
    # Preserve authentic ink chromaticity from strong ink pixels (fallback: dark iron-gall)
    strong = ink_alpha > 0.38
    if int(np.count_nonzero(strong)) >= 12:
        ink_col = np.percentile(resized[strong].astype(np.float32), 25, axis=0).reshape(1, 1, 3)
        ink_col = np.clip(ink_col, 14.0, 92.0)
    else:
        ink_col = np.array([[[34.0, 42.0, 52.0]]], dtype=np.float32)

    roi = canvas[y0 : y0 + nh, x0 : x0 + nw].astype(np.float32)
    blended = np.clip(roi * (1.0 - eff_alpha) + ink_col * eff_alpha, 0.0, 255.0).astype(np.uint8)
    canvas[y0 : y0 + nh, x0 : x0 + nw] = blended

    poly = [(x0, y0), (x0 + nw - 1, y0), (x0 + nw - 1, y0 + nh - 1), (x0, y0 + nh - 1)]
    if rotate_ccw_90:
        # Vertical text running bottom-to-top: baseline near right edge of rotated strip
        xb = x0 + int(round(0.76 * nw))
        bl = [(xb, y0 + nh - 1), (xb, y0)]
    else:
        yb = y0 + int(round(0.78 * nh))
        bl = [(x0, yb), (x0 + nw - 1, yb)]
    return poly, bl


def _write_multi_zone_pagexml(
    out_xml: Path,
    img_filename: str,
    width: int,
    height: int,
    regions: list[dict[str, Any]],
) -> int:
    ET.register_namespace("", PAGE_NS)
    pcgts = ET.Element(f"{{{PAGE_NS}}}PcGts")
    meta = ET.SubElement(pcgts, f"{{{PAGE_NS}}}Metadata")
    ET.SubElement(meta, f"{{{PAGE_NS}}}Creator").text = "Rediscover-SynthLab-MultiZone"
    page_el = ET.SubElement(
        pcgts,
        f"{{{PAGE_NS}}}Page",
        {"imageFilename": img_filename, "imageWidth": str(width), "imageHeight": str(height)},
    )
    total_lines = 0
    for ridx, reg in enumerate(regions):
        rlines = reg.get("lines") or []
        if not rlines:
            continue
        r_type = str(reg.get("region_type") or "MainZone")
        r_poly = reg["polygon"]
        r_el = ET.SubElement(
            page_el,
            f"{{{PAGE_NS}}}TextRegion",
            {"id": f"r_{ridx:02d}", "custom": f"structure {{type:{r_type};}}"},
        )
        ET.SubElement(r_el, f"{{{PAGE_NS}}}Coords", {"points": " ".join(f"{x},{y}" for x, y in r_poly)})
        for lidx, ln in enumerate(rlines):
            tl = ET.SubElement(
                r_el,
                f"{{{PAGE_NS}}}TextLine",
                {"id": f"r{ridx:02d}_l{lidx:03d}", "custom": f"structure {{type:{ln.get('line_type', 'DefaultLine')};}}"},
            )
            ET.SubElement(tl, f"{{{PAGE_NS}}}Coords", {"points": " ".join(f"{x},{y}" for x, y in ln["polygon"])})
            ET.SubElement(tl, f"{{{PAGE_NS}}}Baseline", {"points": " ".join(f"{x},{y}" for x, y in ln["baseline"])})
            te = ET.SubElement(tl, f"{{{PAGE_NS}}}TextEquiv")
            ET.SubElement(te, f"{{{PAGE_NS}}}Unicode").text = ln["text"]
            total_lines += 1
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(ET.tostring(pcgts, encoding="unicode"), encoding="utf-8")
    return total_lines


def _draw_qc_overlay(img_bgr: np.ndarray, regions: list[dict[str, Any]]) -> np.ndarray:
    vis = img_bgr.copy()
    colors = {
        "MainZone": (60, 200, 80),
        "MarginaliaZone": (220, 110, 255),
        "InterlinearZone": (60, 210, 240),
        "TableCell": (70, 165, 255),
    }
    for reg in regions:
        col = colors.get(reg.get("region_type", "MainZone"), (80, 220, 80))
        rpts = np.asarray(reg["polygon"], dtype=np.int32)
        cv2.polylines(vis, [rpts], isClosed=True, color=col, thickness=2)
        for ln in reg.get("lines") or []:
            bpts = np.asarray(ln["baseline"], dtype=np.int32)
            cv2.polylines(vis, [bpts], isClosed=False, color=(0, 60, 245), thickness=2)
    return vis


def synthesize_layout_page(
    line_pool: list[LineSample],
    template: str,
    *,
    width: int = 1200,
    height: int = 1600,
    seed: int = 42,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Synthesize a single multi-zone archival page + ground-truth region/line metadata."""
    if not line_pool:
        raise ValueError("line_pool must contain at least one LineSample")
    rng = random.Random(seed)
    tmpl = template if template in LAYOUT_TEMPLATES else "marginal_glosses"

    def _pick() -> LineSample:
        return line_pool[rng.randrange(len(line_pool))]

    regions: list[dict[str, Any]] = []

    if tmpl == "cudl_blue_mat_scrap":
        # Bright CUDL conservation blue mat + irregular torn parchment scrap + white zigzag stitching!
        canvas = np.full((height, width, 3), (178, 108, 42), dtype=np.uint8)
        # Subtle mat weave noise
        np_rng = np.random.default_rng(seed)
        canvas = np.clip(canvas.astype(np.int16) + np_rng.integers(-6, 7, size=canvas.shape), 0, 255).astype(np.uint8)
        # Color calibration bar at bottom
        cv2.rectangle(canvas, (80, height - 65), (width - 80, height - 20), (35, 35, 35), -1)
        for ci, bgr in enumerate(((40, 40, 210), (45, 190, 60), (210, 90, 40), (230, 230, 230))):
            x_bar = 100 + ci * 120
            cv2.rectangle(canvas, (x_bar, height - 58), (x_bar + 100, height - 26), bgr, -1)

        # Jagged parchment scrap mask in center
        pad_x, pad_y = int(width * 0.14), int(height * 0.12)
        scrap = _make_parchment_canvas(width, height, rng)
        poly_pts = []
        for x in range(pad_x, width - pad_x, 45):
            poly_pts.append((x, pad_y + rng.randint(-18, 18)))
        for y in range(pad_y, height - pad_y - 90, 50):
            poly_pts.append((width - pad_x + rng.randint(-20, 20), y))
        for x in range(width - pad_x, pad_x, -45):
            poly_pts.append((x, height - pad_y - 90 + rng.randint(-18, 18)))
        for y in range(height - pad_y - 90, pad_y, -50):
            poly_pts.append((pad_x + rng.randint(-20, 20), y))
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [np.asarray(poly_pts, dtype=np.int32)], 255)
        canvas[mask > 0] = scrap[mask > 0]

        # White archival stitching threads crossing the scrap edge
        for sy in range(pad_y + 80, height - pad_y - 160, 180):
            cv2.line(canvas, (pad_x - 35, sy - 14), (pad_x + 35, sy + 14), (242, 244, 248), 2)
            cv2.line(canvas, (width - pad_x - 35, sy + 10), (width - pad_x + 35, sy - 12), (242, 244, 248), 2)

        main_lines = []
        y = pad_y + 65
        x_left, x_right = pad_x + 55, width - pad_x - 55
        while y + 68 < height - pad_y - 140 and len(main_lines) < 12:
            samp = _pick()
            res = _blend_line_onto_canvas(canvas, samp.image_bgr, x_left, y, x_right - x_left, 56)
            if res:
                main_lines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "DefaultLine"})
            y += rng.randint(76, 94)
        regions.append({"region_type": "MainZone", "polygon": [(x_left, pad_y + 50), (x_right, pad_y + 50), (x_right, y), (x_left, y)], "lines": main_lines})
        return canvas, regions

    if tmpl == "jts_graph_grid_card":
        # JTS / ENA millimeter graph-paper backing + black shelfmark header bar + mounted scrap
        canvas = np.full((height, width, 3), (235, 238, 240), dtype=np.uint8)
        for gx in range(0, width, 24):
            thick = 2 if gx % 120 == 0 else 1
            cv2.line(canvas, (gx, 0), (gx, height), (200, 212, 200), thick)
        for gy in range(0, height, 24):
            thick = 2 if gy % 120 == 0 else 1
            cv2.line(canvas, (0, gy), (width, gy), (200, 212, 200), thick)
        # Black shelfmark header bar
        cv2.rectangle(canvas, (0, 0), (width, 92), (22, 22, 24), -1)
        cv2.putText(canvas, "ENA-SYNTH 2738.29  [JTS ARCHIVAL CARD]", (40, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (235, 235, 235), 2)

        x0, y0, x1, y1 = int(width * 0.12), 140, int(width * 0.88), int(height * 0.88)
        scrap = _make_parchment_canvas(x1 - x0, y1 - y0, rng)
        canvas[y0:y1, x0:x1] = scrap
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (130, 120, 105), 2)

        main_lines = []
        y = y0 + 50
        while y + 65 < y1 - 40 and len(main_lines) < 12:
            samp = _pick()
            res = _blend_line_onto_canvas(canvas, samp.image_bgr, x0 + 45, y, (x1 - x0) - 90, 54)
            if res:
                main_lines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "DefaultLine"})
            y += rng.randint(76, 96)
        regions.append({"region_type": "MainZone", "polygon": [(x0 + 35, y0 + 35), (x1 - 35, y0 + 35), (x1 - 35, y), (x0 + 35, y)], "lines": main_lines})
        return canvas, regions

    canvas = _make_parchment_canvas(width, height, rng)

    if tmpl == "bilingual_two_column":
        # Central gutter shadow + two side-by-side text columns
        mid = width // 2
        for dx in range(-45, 46):
            shade = 1.0 - 0.22 * (1.0 - abs(dx) / 46.0)
            col_x = max(0, min(width - 1, mid + dx))
            canvas[:, col_x] = np.clip(canvas[:, col_x].astype(np.float32) * shade, 0, 255).astype(np.uint8)
        for col_idx, (cx0, cx1) in enumerate(((75, mid - 55), (mid + 55, width - 75))):
            clines = []
            y = 110
            while y + 60 < height - 110 and len(clines) < 15:
                samp = _pick()
                res = _blend_line_onto_canvas(canvas, samp.image_bgr, cx0, y, cx1 - cx0, 50)
                if res:
                    clines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "DefaultLine"})
                y += rng.randint(72, 88)
            regions.append({"region_type": "MainZone", "polygon": [(cx0, 95), (cx1, 95), (cx1, y), (cx0, y)], "lines": clines})
        return canvas, regions

    if tmpl == "interlinear_gloss":
        # Main lines + smaller, slightly lighter interlinear gloss lines tucked tightly above each main line
        main_lines = []
        inter_lines = []
        y = 130
        x0, x1 = 90, width - 90
        while y + 100 < height - 100 and len(main_lines) < 9:
            # Interlinear gloss right above main line
            gloss = _pick()
            g_res = _blend_line_onto_canvas(canvas, gloss.image_bgr, x0 + 40, y, int((x1 - x0) * 0.65), 32, alpha_scale=0.72)
            if g_res:
                inter_lines.append({"text": gloss.text, "polygon": g_res[0], "baseline": g_res[1], "line_type": "InterlinearLine"})
            main = _pick()
            m_res = _blend_line_onto_canvas(canvas, main.image_bgr, x0, y + 36, x1 - x0, 56, alpha_scale=0.96)
            if m_res:
                main_lines.append({"text": main.text, "polygon": m_res[0], "baseline": m_res[1], "line_type": "DefaultLine"})
            y += rng.randint(115, 134)
        regions.append({"region_type": "MainZone", "polygon": [(x0, 120), (x1, 120), (x1, y), (x0, y)], "lines": main_lines})
        regions.append({"region_type": "InterlinearZone", "polygon": [(x0 + 30, 115), (x1 - 30, 115), (x1 - 30, y), (x0 + 30, y)], "lines": inter_lines})
        return canvas, regions

    if tmpl == "ledger_table":
        # Ruled historical ledger / festival budget / astronomical table
        x_cols = [80, int(width * 0.56), int(width * 0.78), width - 80]
        y_top, row_h, n_rows = 120, 86, 12
        y_bot = min(height - 100, y_top + row_h * n_rows)
        # Draw ruled grid lines (slightly faded brown ink)
        rule_col = (115, 125, 145)
        for xc in x_cols:
            cv2.line(canvas, (xc, y_top), (xc, y_bot), rule_col, 2)
        for r in range(n_rows + 1):
            yr = y_top + r * row_h
            if yr <= y_bot:
                cv2.line(canvas, (x_cols[0], yr), (x_cols[-1], yr), rule_col, 2 if r in (0, 1) else 1)
        for c_idx in range(len(x_cols) - 1):
            cx0, cx1 = x_cols[c_idx] + 12, x_cols[c_idx + 1] - 12
            cell_lines = []
            for r in range(n_rows):
                ry = y_top + r * row_h + 14
                if ry + 54 > y_bot:
                    break
                samp = _pick()
                res = _blend_line_onto_canvas(canvas, samp.image_bgr, cx0, ry, cx1 - cx0, 52)
                if res:
                    cell_lines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "TableLine"})
            regions.append({"region_type": "TableCell", "polygon": [(cx0, y_top), (cx1, y_top), (cx1, y_bot), (cx0, y_bot)], "lines": cell_lines})
        return canvas, regions

    # Default: `marginal_glosses` (main block + right-side marginalia, half of the time rotated 90 deg!)
    main_x0, main_x1 = 85, int(width * 0.70)
    marg_x0, marg_x1 = int(width * 0.75), width - 55
    main_lines = []
    y = 110
    while y + 62 < height - 110 and len(main_lines) < 14:
        samp = _pick()
        res = _blend_line_onto_canvas(canvas, samp.image_bgr, main_x0, y, main_x1 - main_x0, 54)
        if res:
            main_lines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "DefaultLine"})
        y += rng.randint(76, 94)
    regions.append({"region_type": "MainZone", "polygon": [(main_x0, 95), (main_x1, 95), (main_x1, y), (main_x0, y)], "lines": main_lines})

    marg_lines = []
    rotate_marg = (seed % 2 == 1)
    if rotate_marg:
        # 2-3 vertical rotated marginalia strips running alongside main text
        mx = marg_x0 + 10
        for _ in range(3):
            if mx + 52 >= marg_x1:
                break
            samp = _pick()
            res = _blend_line_onto_canvas(canvas, samp.image_bgr, mx, 180, 46, height - 360, alpha_scale=0.85, rotate_ccw_90=True)
            if res:
                marg_lines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "MarginaliaLine"})
            mx += 58
    else:
        my = 160
        while my + 50 < height - 180 and len(marg_lines) < 10:
            samp = _pick()
            res = _blend_line_onto_canvas(canvas, samp.image_bgr, marg_x0, my, marg_x1 - marg_x0, 42, alpha_scale=0.85)
            if res:
                marg_lines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "MarginaliaLine"})
            my += rng.randint(68, 92)
    regions.append({"region_type": "MarginaliaZone", "polygon": [(marg_x0, 130), (marg_x1, 130), (marg_x1, height - 130), (marg_x0, height - 130)], "lines": marg_lines})
    return canvas, regions


def generate_layout_synthetic_set(
    source_dir: Path,
    output_dir: Path,
    *,
    count: int = 12,
    templates: list[str] | None = None,
    seed: int = 42,
    width: int = 1200,
    height: int = 1600,
    qc_sheet: bool = True,
) -> dict[str, Any]:
    """Generate a set of ground-truthed multi-zone PAGE-XML + JPEG pages + optional QC contact sheet."""
    pool = load_line_pool(source_dir)
    if not pool:
        raise ValueError(f"No clean line crops or PAGE-XML lines found in {source_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    chosen_tmpls = [t for t in (templates or list(LAYOUT_TEMPLATES)) if t in LAYOUT_TEMPLATES] or list(LAYOUT_TEMPLATES)

    total_lines = 0
    tmpl_counts: dict[str, int] = {}
    qc_thumbs: list[np.ndarray] = []

    for idx in range(count):
        tmpl = chosen_tmpls[idx % len(chosen_tmpls)]
        canvas, regions = synthesize_layout_page(pool, tmpl, width=width, height=height, seed=seed + idx * 17)
        stem = f"layout_{idx:04d}_{tmpl}"
        img_name = f"{stem}.jpg"
        Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).save(output_dir / img_name, format="JPEG", quality=92)
        n_ln = _write_multi_zone_pagexml(output_dir / f"{stem}.xml", img_name, width, height, regions)
        total_lines += n_ln
        tmpl_counts[tmpl] = tmpl_counts.get(tmpl, 0) + 1

        if qc_sheet and len(qc_thumbs) < 6:
            ov = _draw_qc_overlay(canvas, regions)
            thumb = cv2.resize(ov, (360, 480), interpolation=cv2.INTER_AREA)
            cv2.putText(thumb, tmpl, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 3)
            cv2.putText(thumb, tmpl, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
            qc_thumbs.append(thumb)

    qc_path = ""
    if qc_sheet and qc_thumbs:
        cols = min(3, len(qc_thumbs))
        rows = (len(qc_thumbs) + cols - 1) // cols
        sheet = np.full((rows * 480, cols * 360, 3), 24, dtype=np.uint8)
        for ti, th in enumerate(qc_thumbs):
            r, c = divmod(ti, cols)
            sheet[r * 480 : (r + 1) * 480, c * 360 : (c + 1) * 360] = th
        qp = output_dir / "qc_sheet_layout_synth.jpg"
        Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB)).save(qp, format="JPEG", quality=90)
        qc_path = str(qp)

    summary = {
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "line_pool_size": len(pool),
        "pages_generated": count,
        "lines_placed": total_lines,
        "template_counts": tmpl_counts,
        "qc_sheet_path": qc_path,
    }
    (output_dir / "layout_synth_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
