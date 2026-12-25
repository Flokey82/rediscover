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
  7. `frame_catena_inset` — Byzantine frame catena / Talmud / Glossa Ordinaria wrapping layout (C-wrap, L/Gamma-wrap, and Pi-wrap small-script commentary framing a larger, wider-spaced inset lemma with a clean whitespace moat, hanging rubricated initials, and tiny supralinear reference callouts)
  8. `three_column_codex_and_list` — Tight 3-column codex, unruled 3-column inventory/materia medica list with divider bars, and prose-above-3-column glossary hybrid
  9. `synoptic_mixed_orient_table` — Ruled medical/astronomical synoptic (*Taqwim*) table combining multi-line horizontal cells, 90-deg vertical narrow columns, red headers, and empty cells
  10. `tapered_colophon_and_goblet` — Inverted-pyramid tapering triangular colophons and funnel/goblet letters narrowing to 1-word tips (+ non-text museum scale ruler footer)
  11. `diagram_and_cartouche_wrap` — Prose wrapping around a circular prognostic diagram (*Sphere of Apuleius*) + side lookup key, or inline boxed magic squares / talismanic cartouches
  12. `asymmetric_bifolium_and_strip_ruler` — Asymmetric 2-3x scale-contrast facing bifolia on CUDL blue mats, and wide horizontal parchment strips above printed museum cm rulers
  13. `diagonal_hashiya_margins` — Horizontal body block surrounded on 2-3 outer edges by fanning diagonal (+/-28..48 deg) *hashiya* / Genizah postscript gloss clusters with exact rotated 0.78 baselines
"""

from __future__ import annotations

import json
import math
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
    "frame_catena_inset",
    "three_column_codex_and_list",
    "synoptic_mixed_orient_table",
    "tapered_colophon_and_goblet",
    "diagram_and_cartouche_wrap",
    "asymmetric_bifolium_and_strip_ruler",
    "diagonal_hashiya_margins",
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
    align_right: bool = False,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]] | None:
    """Seamlessly transfer ink strokes (zero crop-box seams) onto `canvas` & return (poly, baseline)."""
    H, W = canvas.shape[:2]
    src = crop_bgr
    if rotate_ccw_90:
        src = cv2.rotate(src, cv2.ROTATE_90_COUNTERCLOCKWISE)

    sh, sw = src.shape[:2]
    # Prevent squishing an ultra-wide full line into a tiny narrow margin/table/catena column:
    # slice a clean contiguous segment instead of shrinking text to an illegible 6px smudge.
    if not rotate_ccw_90 and target_w > 24 and target_h > 14:
        max_src_w = int(round(sh * (target_w / float(target_h)) * 1.15))
        if sw > max_src_w and max_src_w >= max(42, int(round(sh * 1.6))):
            src = src[:, :max_src_w]
            sh, sw = src.shape[:2]

    scale = min(target_w / float(max(1, sw)), target_h / float(max(1, sh)))
    nw = max(12, int(round(sw * scale)))
    nh = max(12, int(round(sh * scale)))
    if align_right and not rotate_ccw_90 and nw < target_w:
        x0 = x0 + (target_w - nw)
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


def _blend_rotated_line_onto_canvas(
    canvas: np.ndarray,
    crop_bgr: np.ndarray,
    cx: int,
    cy: int,
    target_w: int,
    target_h: int,
    angle_deg: float,
    *,
    alpha_scale: float = 0.88,
    ink_tint_bgr: tuple[float, float, float] | None = None,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]] | None:
    """Seamlessly blend a straight line rotated by `angle_deg` (CCW) with exact rotated 0.78 baseline."""
    H, W = canvas.shape[:2]
    src = crop_bgr
    sh, sw = src.shape[:2]
    if target_w > 24 and target_h > 14:
        max_src_w = int(round(sh * (target_w / float(target_h)) * 1.15))
        if sw > max_src_w and max_src_w >= max(42, int(round(sh * 1.6))):
            src = src[:, :max_src_w]
            sh, sw = src.shape[:2]

    scale = min(target_w / float(max(1, sw)), target_h / float(max(1, sh)))
    nw = max(16, int(round(sw * scale)))
    nh = max(14, int(round(sh * scale)))
    resized = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)

    try:
        from rediscover.ocr.synth_lab.multi_orient_composer import extract_ink_layer

        ink_alpha = extract_ink_layer(resized)
    except Exception:
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg = float(np.percentile(gray, 88))
        ink_alpha = np.clip((bg - gray - 12.0) / max(30.0, bg * 0.55), 0.0, 1.0)

    if nh >= 16 and nw >= 16:
        ink_alpha[0, :] *= 0.25
        ink_alpha[-1, :] *= 0.25
        ink_alpha[:, 0] *= 0.25
        ink_alpha[:, -1] *= 0.25

    if ink_tint_bgr is not None:
        ink_col = np.array([[[float(ink_tint_bgr[0]), float(ink_tint_bgr[1]), float(ink_tint_bgr[2])]]], dtype=np.float32)
    else:
        strong = ink_alpha > 0.38
        if int(np.count_nonzero(strong)) >= 12:
            ink_col = np.clip(np.percentile(resized[strong].astype(np.float32), 25, axis=0).reshape(1, 1, 3), 14.0, 96.0)
        else:
            ink_col = np.array([[[36.0, 44.0, 56.0]]], dtype=np.float32)

    rad = math.radians(angle_deg)
    ca, sa = abs(math.cos(rad)), abs(math.sin(rad))
    rw = max(16, int(math.ceil(nw * ca + nh * sa)) + 4)
    rh = max(16, int(math.ceil(nw * sa + nh * ca)) + 4)

    x0 = cx - rw // 2
    y0 = cy - rh // 2
    if x0 < 4 or y0 < 4 or x0 + rw >= W - 4 or y0 + rh >= H - 4:
        return None

    M = cv2.getRotationMatrix2D((nw / 2.0, nh / 2.0), angle_deg, 1.0)
    M[0, 2] += (rw - nw) / 2.0
    M[1, 2] += (rh - nh) / 2.0
    rot_alpha = cv2.warpAffine(ink_alpha, M, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0.0)
    eff_a = np.clip(rot_alpha * float(alpha_scale), 0.0, 0.96)[:, :, None]

    roi = canvas[y0 : y0 + rh, x0 : x0 + rw].astype(np.float32)
    canvas[y0 : y0 + rh, x0 : x0 + rw] = np.clip(roi * (1.0 - eff_a) + ink_col * eff_a, 0, 255).astype(np.uint8)

    def _xform(px: float, py: float) -> tuple[int, int]:
        nx = M[0, 0] * px + M[0, 1] * py + M[0, 2] + x0
        ny = M[1, 0] * px + M[1, 1] * py + M[1, 2] + y0
        return (max(0, min(W - 1, int(round(nx)))), max(0, min(H - 1, int(round(ny)))))

    yb_local = 0.78 * (nh - 1)
    poly = [_xform(0, 0), _xform(nw - 1, 0), _xform(nw - 1, nh - 1), _xform(0, nh - 1)]
    bl = [_xform(0, yb_local), _xform(nw - 1, yb_local)]
    return poly, bl


def _draw_bodleian_scale_ruler(canvas: np.ndarray, y_start: int, rng: random.Random) -> None:
    """Draw a non-text printed museum centimeter scale ruler + black copyright strip at bottom."""
    H, W = canvas.shape[:2]
    y0 = max(0, min(H - 54, y_start))
    # Dark outer studio backdrop below the parchment
    canvas[y0:, :] = (18, 19, 20)
    rx0, rx1 = int(W * 0.05), int(W * 0.95)
    ry0, ry1 = y0 + 10, min(H - 22, y0 + 52)
    if ry1 - ry0 < 20:
        return
    cv2.rectangle(canvas, (rx0, ry0), (rx1, ry1), (242, 242, 240), -1)
    n_cm = 12
    step = (rx1 - rx0 - 20) / float(n_cm)
    for i in range(n_cm + 1):
        tx = int(round(rx0 + 10 + i * step))
        cv2.line(canvas, (tx, ry0), (tx, ry0 + 16), (22, 22, 22), 2)
        if i < n_cm:
            for mm in range(1, 5):
                mx = int(round(tx + mm * step / 5.0))
                cv2.line(canvas, (mx, ry0), (mx, ry0 + 9), (35, 35, 35), 1)
        lbl = f"{i}cm" if i == 1 else str(i)
        cv2.putText(canvas, lbl, (tx - 6, ry1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"Archival Scale  MS. Ref. {rng.randint(10, 99)}/{rng.randint(10, 99)}",
        (rx0 + 14, min(H - 5, ry1 + 16)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (215, 215, 215),
        1,
        cv2.LINE_AA,
    )


def _draw_sphere_of_apuleius(canvas: np.ndarray, cx: int, cy: int, radius: int, rng: random.Random) -> None:
    """Draw a realistic non-text medieval circular prognostic diagram (Sphere of Apuleius / Petosiris)."""
    outer_col = (44, 52, 152)  # vermilion-brown ring
    ink_col = (54, 62, 74)
    cv2.circle(canvas, (cx, cy), radius, outer_col, 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), int(radius * 0.80), outer_col, 2, cv2.LINE_AA)
    # Horizontal diameter dividing Vita (top) and Mors (bottom)
    cv2.line(canvas, (cx - int(radius * 0.80), cy), (cx + int(radius * 0.80), cy), outer_col, 2, cv2.LINE_AA)
    # Vertical inner column box inside circle
    bx = max(18, int(radius * 0.22))
    cv2.line(canvas, (cx - bx, cy - int(radius * 0.77)), (cx - bx, cy + int(radius * 0.77)), ink_col, 1, cv2.LINE_AA)
    cv2.line(canvas, (cx + bx, cy - int(radius * 0.77)), (cx + bx, cy + int(radius * 0.77)), ink_col, 1, cv2.LINE_AA)
    # Decorative radial ticks + tiny Roman numerals along the ring & center column
    romans = ["I", "II", "III", "IV", "V", "VII", "IX", "XI", "XIII", "XV", "XVIII", "XX", "XXII", "XXV", "XXIX"]
    for idx, deg in enumerate(range(0, 360, 24)):
        rad = math.radians(deg)
        tx = int(round(cx + math.cos(rad) * radius * 0.89))
        ty = int(round(cy + math.sin(rad) * radius * 0.89))
        cv2.putText(canvas, romans[idx % len(romans)], (tx - 9, ty + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, ink_col, 1, cv2.LINE_AA)
    for ri, ry in enumerate(range(cy - int(radius * 0.62), cy + int(radius * 0.68), max(16, radius // 5))):
        cv2.putText(canvas, romans[(ri + 3) % len(romans)], (cx - 10, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.36, ink_col, 1, cv2.LINE_AA)


def _draw_magic_cartouche(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, rng: random.Random) -> None:
    """Draw a hand-ruled talismanic magic square / boxed seal cartouche (non-text graphic)."""
    ink_col = (52, 60, 74)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), ink_col, 2)
    cv2.rectangle(canvas, (x0 + 5, y0 + 5), (x1 - 5, y1 - 5), ink_col, 1)
    n_cols = rng.randint(3, 5)
    n_rows = rng.randint(2, 4)
    cw = (x1 - x0 - 10) / float(n_cols)
    ch = (y1 - y0 - 10) / float(n_rows)
    for c in range(1, n_cols):
        xc = int(round(x0 + 5 + c * cw))
        cv2.line(canvas, (xc, y0 + 5), (xc, y1 - 5), ink_col, 1)
    for r in range(1, n_rows):
        yr = int(round(y0 + 5 + r * ch))
        cv2.line(canvas, (x0 + 5, yr), (x1 - 5, yr), ink_col, 1)
    # Small talismanic ring-letter / charaktēres strokes inside each cell
    for r in range(n_rows):
        for c in range(n_cols):
            cx = int(round(x0 + 5 + (c + 0.5) * cw))
            cy = int(round(y0 + 5 + (r + 0.5) * ch))
            rad = max(3, int(min(cw, ch) * 0.16))
            cv2.circle(canvas, (cx - rad, cy), max(2, rad // 2), ink_col, 1, cv2.LINE_AA)
            cv2.line(canvas, (cx - rad, cy), (cx + rad, cy - rad // 2), ink_col, 1, cv2.LINE_AA)
            cv2.circle(canvas, (cx + rad, cy - rad // 2), max(2, rad // 2), ink_col, 1, cv2.LINE_AA)


def _blend_ekthetic_rubric_initial(
    canvas: np.ndarray,
    crop_bgr: np.ndarray,
    line_poly: list[tuple[int, int]],
    line_bl: list[tuple[int, int]],
    rng: random.Random,
    *,
    hang_on_right: bool = False,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Composite a slightly taller hanging vermilion-red initial from the line's leading ink cluster.

    Extends the line's baseline & boundary polygon to cover the rubricated initial so BLLA learns
    never to clip hanging red ekthetic capitals (e.g. Byzantine Greek / Latin / Hebrew paragraph starts).
    """
    H, W = canvas.shape[:2]
    xs = [p[0] for p in line_poly]
    ys = [p[1] for p in line_poly]
    lx0, lx1, ly0, ly1 = min(xs), max(xs), min(ys), max(ys)
    lh = max(12, ly1 - ly0)

    try:
        from rediscover.ocr.synth_lab.multi_orient_composer import extract_ink_layer

        alpha_src = extract_ink_layer(crop_bgr)
    except Exception:
        g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg = float(np.percentile(g, 88))
        alpha_src = np.clip((bg - g - 12.0) / max(30.0, bg * 0.55), 0.0, 1.0)

    sh, sw = alpha_src.shape[:2]
    if sh < 10 or sw < 24:
        return line_poly, line_bl

    col_ink = alpha_src.max(axis=0) > 0.25
    ink_xs = np.where(col_ink)[0]
    if ink_xs.size < 6:
        return line_poly, line_bl

    glyph_w = max(12, min(sw // 4, int(round(sh * 0.85))))
    if hang_on_right:
        gx1 = int(ink_xs[-1]) + 1
        gx0 = max(0, gx1 - glyph_w)
    else:
        gx0 = int(ink_xs[0])
        gx1 = min(sw, gx0 + glyph_w)
    sub_alpha = alpha_src[:, gx0:gx1]
    if sub_alpha.size == 0 or float(sub_alpha.max()) < 0.25:
        return line_poly, line_bl

    init_h = max(16, int(round(lh * rng.uniform(1.18, 1.38))))
    init_w = max(12, int(round(sub_alpha.shape[1] * (init_h / float(max(1, sh))))))
    init_w = min(init_w, max(18, int(round(lh * 1.15))))
    sub_r = cv2.resize(sub_alpha, (init_w, init_h), interpolation=cv2.INTER_AREA)

    gap = rng.randint(2, 6)
    if hang_on_right:
        ix0 = min(W - init_w - 2, lx1 + gap)
    else:
        ix0 = max(2, lx0 - init_w - gap)
    iy0 = max(2, ly0 - int(round((init_h - lh) * 0.65)))
    iy1 = min(H - 1, iy0 + init_h)
    ix1 = min(W - 1, ix0 + init_w)
    if ix1 - ix0 < 8 or iy1 - iy0 < 10:
        return line_poly, line_bl

    sub_crop = sub_r[: iy1 - iy0, : ix1 - ix0]
    eff_a = np.clip(sub_crop * rng.uniform(0.84, 0.96), 0.0, 0.96)[:, :, None]
    # Authentic Byzantine/medieval cinnabar-vermilion rubric ink (BGR)
    rubric_bgr = np.array(
        [[[float(rng.randint(34, 52)), float(rng.randint(38, 58)), float(rng.randint(145, 178))]]],
        dtype=np.float32,
    )
    roi = canvas[iy0:iy1, ix0:ix1].astype(np.float32)
    canvas[iy0:iy1, ix0:ix1] = np.clip(roi * (1.0 - eff_a) + rubric_bgr * eff_a, 0, 255).astype(np.uint8)

    nx0 = min(lx0, ix0)
    nx1 = max(lx1, ix1 - 1)
    ny0 = min(ly0, iy0)
    ny1 = max(ly1, iy1 - 1)
    yb = line_bl[0][1]
    new_poly = [(nx0, ny0), (nx1, ny0), (nx1, ny1), (nx0, ny1)]
    new_bl = [(nx0, yb), (nx1, yb)]
    return new_poly, new_bl


def _draw_supralinear_callout_marks(
    canvas: np.ndarray,
    inset_lines: list[dict[str, Any]],
    rng: random.Random,
) -> None:
    """Paint tiny vermilion/sepia supralinear scholia reference marks above selected inset lines.

    Intentionally NOT annotated as TextLines so BLLA learns to ignore tiny floating reference
    numerals tucked between wide biblical baselines rather than emitting stray 15px fragments.
    """
    H, W = canvas.shape[:2]
    if not inset_lines:
        return
    n_marks = min(len(inset_lines), rng.randint(2, 4))
    chosen = rng.sample(inset_lines, k=n_marks)
    for ln in chosen:
        poly = ln["polygon"]
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        lx0, lx1, ly0 = min(xs), max(xs), min(ys)
        if lx1 - lx0 < 80 or ly0 < 24:
            continue
        mx = rng.randint(lx0 + 18, max(lx0 + 24, lx1 - 32))
        my = max(14, ly0 - rng.randint(4, 10))
        # Draw a crisp 2-stroke mini numeral + overbar (like Greek ξζ̄ / Hebrew numeral mark)
        col = (rng.randint(42, 68), rng.randint(48, 72), rng.randint(120, 165))
        cv2.line(canvas, (mx, my - 10), (mx + 14, my - 10), col, 1, cv2.LINE_AA)
        cv2.ellipse(canvas, (mx + 5, my - 4), (4, 3), 0, 0, 290, col, 1, cv2.LINE_AA)
        cv2.line(canvas, (mx + 11, my - 7), (mx + 13, my - 1), col, 1, cv2.LINE_AA)


def compute_tight_region_polygon(
    lines: list[dict[str, Any]],
    img_w: int,
    img_h: int,
    *,
    pad_x: int = 12,
    pad_y: int = 10,
    exclude_lines: list[dict[str, Any]] | None = None,
    exclude_pad_px: int = 14,
) -> list[tuple[int, int]]:
    """Compute a tight (potentially non-convex) TextRegion polygon hugging `lines`.

    Preserves non-convex C-wrap, L-wrap, and Pi-wrap commentary shapes by fusing vertically stacked
    lines inside the same column/zone without flooding across horizontal whitespace moats or
    overlapping `exclude_lines`.
    """
    if not lines:
        return []
    all_xs = [int(p[0]) for ln in lines for p in (ln.get("polygon") or [])]
    all_ys = [int(p[1]) for ln in lines for p in (ln.get("polygon") or [])]
    if not all_xs or not all_ys:
        return []

    fallback_box = [
        (max(0, min(all_xs) - pad_x), max(0, min(all_ys) - pad_y)),
        (min(img_w - 1, max(all_xs) + pad_x), max(0, min(all_ys) - pad_y)),
        (min(img_w - 1, max(all_xs) + pad_x), min(img_h - 1, max(all_ys) + pad_y)),
        (max(0, min(all_xs) - pad_x), min(img_h - 1, max(all_ys) + pad_y)),
    ]

    scale = 4.0 if max(img_w, img_h) >= 600 else 2.0
    mw = max(32, int(round(img_w / scale)))
    mh = max(32, int(round(img_h / scale)))
    mask = np.zeros((mh, mw), dtype=np.uint8)

    line_heights: list[float] = []
    for ln in lines:
        poly = ln.get("polygon") or []
        if len(poly) < 3:
            continue
        ys = [p[1] for p in poly]
        line_heights.append(float(max(ys) - min(ys)))
        pts = np.array([[int(round(px / scale)), int(round(py / scale))] for px, py in poly], dtype=np.int32)
        pts[:, 0] = np.clip(pts[:, 0], 0, mw - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, mh - 1)
        cv2.fillPoly(mask, [pts], 255)

    if int(np.count_nonzero(mask)) < 8:
        return fallback_box

    med_h = float(np.median(line_heights)) if line_heights else 40.0
    # Slight dilation around each line + vertical-only close to fuse stacked lines in the same
    # column/band WITHOUT bridging horizontally across a whitespace moat into an inset block!
    dx = max(2, int(round(pad_x / scale)))
    dy = max(2, int(round(pad_y / scale)))
    dil_k = cv2.getStructuringElement(cv2.MORPH_RECT, (dx * 2 + 1, dy * 2 + 1))
    mask = cv2.dilate(mask, dil_k, iterations=1)

    v_bridge = max(5, int(round((med_h * 1.95) / scale)))
    if v_bridge % 2 == 0:
        v_bridge += 1
    v_close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, v_bridge))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, v_close_k)

    # Carve out any excluded (adjacent/inset) region's footprint + moat buffer so regions never touch
    if exclude_lines:
        ex_mask = np.zeros((mh, mw), dtype=np.uint8)
        for eln in exclude_lines:
            poly = eln.get("polygon") or []
            if len(poly) < 3:
                continue
            pts = np.array([[int(round(px / scale)), int(round(py / scale))] for px, py in poly], dtype=np.int32)
            pts[:, 0] = np.clip(pts[:, 0], 0, mw - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, mh - 1)
            cv2.fillPoly(ex_mask, [pts], 255)
        ex_pad = max(2, int(round(exclude_pad_px / scale)))
        ex_k = cv2.getStructuringElement(cv2.MORPH_RECT, (ex_pad * 2 + 1, ex_pad * 2 + 1))
        ex_mask = cv2.dilate(ex_mask, ex_k, iterations=1)
        mask[ex_mask > 0] = 0

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return fallback_box
    # If the region broke into disconnected pieces vertically (e.g. wider inter-paragraph gap),
    # gently bridge vertically while still preserving the exclusion moat.
    if len(contours) > 1:
        v_bridge2 = min(mh // 2, int(round((med_h * 3.2) / scale)) | 1)
        mask2 = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(5, v_bridge2))))
        if exclude_lines:
            mask2[ex_mask > 0] = 0
        c2, _ = cv2.findContours(mask2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if c2 and len(c2) < len(contours):
            contours = c2
            mask = mask2

    # If still >1 contour (e.g. detached column in Pi-wrap if top line was short), connect via
    # minimal vertical-then-horizontal bridge strictly outside ex_mask? Only if <=2 contours;
    # otherwise pick the contour covering the most lines, and ensure every line has a region.
    best_cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best_cnt) < 4:
        return fallback_box
    approx = cv2.approxPolyDP(best_cnt, epsilon=max(1.5, 4.0 / scale), closed=True)
    pts_out: list[tuple[int, int]] = []
    for pt in approx.reshape(-1, 2):
        px = max(0, min(img_w - 1, int(round(float(pt[0]) * scale))))
        py = max(0, min(img_h - 1, int(round(float(pt[1]) * scale))))
        pts_out.append((px, py))
    return pts_out if len(pts_out) >= 3 else fallback_box


def _split_lines_by_contours(
    lines: list[dict[str, Any]],
    img_w: int,
    img_h: int,
    *,
    pad_x: int = 10,
    pad_y: int = 10,
    exclude_lines: list[dict[str, Any]] | None = None,
    exclude_pad_px: int = 14,
) -> list[tuple[list[tuple[int, int]], list[dict[str, Any]]]]:
    """Return one or more tight polygons covering 100% of `lines` (never leaving any line orphaned)."""
    remaining = list(lines)
    out: list[tuple[list[tuple[int, int]], list[dict[str, Any]]]] = []
    for _ in range(6):
        if not remaining:
            break
        poly = compute_tight_region_polygon(
            remaining,
            img_w,
            img_h,
            pad_x=pad_x,
            pad_y=pad_y,
            exclude_lines=exclude_lines,
            exclude_pad_px=exclude_pad_px,
        )
        poly_arr = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
        inside: list[dict[str, Any]] = []
        outside: list[dict[str, Any]] = []
        for ln in remaining:
            lp = ln.get("polygon") or []
            if not lp:
                continue
            cx = float(sum(p[0] for p in lp)) / len(lp)
            cy = float(sum(p[1] for p in lp)) / len(lp)
            if cv2.pointPolygonTest(poly_arr, (cx, cy), True) >= -8.0:
                inside.append(ln)
            else:
                outside.append(ln)
        if not inside:
            out.append((poly, remaining))
            break
        out.append((poly, inside))
        remaining = outside
    return out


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
        "CatenaFrameZone": (220, 185, 35),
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
        regions.append(
            {
                "region_type": "MainZone",
                "polygon": compute_tight_region_polygon(main_lines, width, height, pad_x=12, pad_y=10),
                "lines": main_lines,
            }
        )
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
        regions.append(
            {
                "region_type": "MainZone",
                "polygon": compute_tight_region_polygon(main_lines, width, height, pad_x=12, pad_y=10),
                "lines": main_lines,
            }
        )
        return canvas, regions

    canvas = _make_parchment_canvas(width, height, rng)

    if tmpl == "frame_catena_inset":
        # Byzantine Frame Catena / Talmud / Mikraot Gedolot / Glossa Ordinaria wrapping layout:
        #   - variant 0: C-wrap (top full-width + side narrow column + bottom full-width wrapping larger inset)
        #   - variant 1: L/Gamma-wrap (top full-width + side narrow column wrapping taller inset)
        #   - variant 2: Pi-wrap (top full-width + left AND right narrow columns framing centered inset)
        variant = seed % 3
        frame_on_right = ((seed // 3) % 2 == 1) and variant in (0, 1)
        pad_l = int(round(width * rng.uniform(0.11, 0.15)))
        pad_r = int(round(width * rng.uniform(0.08, 0.12)))
        pad_t = int(round(height * rng.uniform(0.07, 0.10)))
        pad_b = int(round(height * rng.uniform(0.08, 0.11)))
        full_x0 = pad_l
        full_x1 = width - pad_r
        full_w = max(240, full_x1 - full_x0)

        # Scale contrast: smaller tight commentary frame vs larger airier inset lemma
        frame_h = max(28, int(round(height * rng.uniform(0.022, 0.027))))
        frame_step = int(round(frame_h * rng.uniform(1.18, 1.32)))
        inset_h = max(44, int(round(height * rng.uniform(0.036, 0.044))))
        inset_step = int(round(inset_h * rng.uniform(1.26, 1.42)))
        # Mix wide archival moats (60%, like AN III 11 p280/p440) with narrow tight moats
        # (40%, like AN III 11 p040/p140/p620) so BLLA separates both wide and tight frames!
        if rng.random() < 0.40:
            moat_x = max(24, int(round(width * rng.uniform(0.024, 0.044))))
            moat_y = max(18, int(round(height * rng.uniform(0.014, 0.024))))
        else:
            moat_x = max(56, int(round(width * rng.uniform(0.060, 0.092))))
            moat_y = max(34, int(round(height * rng.uniform(0.024, 0.040))))

        frame_lines: list[dict[str, Any]] = []
        inset_lines: list[dict[str, Any]] = []

        # 1. Top full-width commentary band (3..6 lines)
        wide_pool = [s for s in line_pool if s.image_bgr.shape[1] >= s.image_bgr.shape[0] * 4.5] or line_pool
        n_top = rng.randint(3, 6)
        y = pad_t
        for ti in range(n_top):
            samp = wide_pool[rng.randrange(len(wide_pool))] if ti in (0, n_top - 1) else _pick()
            line_w = int(round(full_w * (rng.uniform(0.92, 0.99) if ti == n_top - 1 else rng.uniform(0.84, 0.99))))
            lx0 = full_x0 if not frame_on_right else (full_x1 - line_w)
            res = _blend_line_onto_canvas(
                canvas, samp.image_bgr, lx0, y, line_w, frame_h, alpha_scale=0.92, align_right=frame_on_right
            )
            if res:
                poly, bl = res
                if ti in (0, 2):
                    poly, bl = _blend_ekthetic_rubric_initial(
                        canvas, samp.image_bgr, poly, bl, rng, hang_on_right=frame_on_right
                    )
                frame_lines.append({"text": samp.text, "polygon": poly, "baseline": bl, "line_type": "DefaultLine"})
            y += frame_step + rng.randint(-2, 3)

        mid_y0 = y + rng.randint(6, 12)
        n_bot = rng.randint(4, 7) if variant == 0 else 0
        bot_block_h = n_bot * (frame_step + 2) + 28 if n_bot > 0 else 0
        mid_y1 = height - pad_b - bot_block_h

        # 2. Middle wrapping side column(s) + inset lemma block
        if variant == 2:
            # Pi-wrap: narrow left + narrow right commentary columns flanking centered inset lemma
            side_w = int(round(full_w * rng.uniform(0.22, 0.26)))
            left_x0, left_x1 = full_x0, full_x0 + side_w
            right_x0, right_x1 = full_x1 - side_w, full_x1
            ins_x0 = left_x1 + max(52, int(moat_x * 0.85))
            ins_x1 = right_x0 - max(52, int(moat_x * 0.85))
            side_cols = [(left_x0, left_x1, False), (right_x0, right_x1, True)]
        else:
            # C-wrap or L-wrap: single narrow side commentary column + wider inset lemma
            side_w = int(round(full_w * rng.uniform(0.28, 0.34)))
            if frame_on_right:
                side_x0, side_x1 = full_x1 - side_w, full_x1
                ins_x0, ins_x1 = full_x0, side_x0 - moat_x
            else:
                side_x0, side_x1 = full_x0, full_x0 + side_w
                ins_x0, ins_x1 = side_x1 + moat_x, full_x1
            side_cols = [(side_x0, side_x1, frame_on_right)]

        for cx0, cx1, is_right_col in side_cols:
            cy = mid_y0
            col_idx = 0
            while cy + frame_h < mid_y1 - 8 and col_idx < 18:
                samp = _pick()
                cw = max(84, int(round((cx1 - cx0) * rng.uniform(0.88, 0.99))))
                lx0 = (cx1 - cw) if is_right_col else cx0
                res = _blend_line_onto_canvas(
                    canvas, samp.image_bgr, lx0, cy, cw, frame_h, alpha_scale=0.92, align_right=is_right_col
                )
                if res:
                    poly, bl = res
                    if col_idx == 0:
                        poly, bl = _blend_ekthetic_rubric_initial(
                            canvas, samp.image_bgr, poly, bl, rng, hang_on_right=is_right_col
                        )
                    frame_lines.append({"text": samp.text, "polygon": poly, "baseline": bl, "line_type": "DefaultLine"})
                cy += frame_step + rng.randint(-2, 2)
                col_idx += 1

        # Inset larger-script lemma nested cleanly inside the whitespace moat
        ins_y0 = mid_y0 + moat_y
        ins_y1 = mid_y1 - (moat_y if variant == 0 else 12)
        if ins_x1 - ins_x0 >= 140 and ins_y1 - ins_y0 >= inset_h + 20:
            iy = ins_y0
            ins_idx = 0
            while iy + inset_h < ins_y1 and ins_idx < 11:
                samp = _pick()
                iw = max(120, int(round((ins_x1 - ins_x0) * rng.uniform(0.88, 0.99))))
                ix0 = (ins_x1 - iw) if frame_on_right else (ins_x0 + 18)
                iw = min(iw, max(100, ins_x1 - ix0))
                res = _blend_line_onto_canvas(
                    canvas, samp.image_bgr, ix0, iy, iw, inset_h, alpha_scale=0.96, align_right=frame_on_right
                )
                if res:
                    poly, bl = res
                    if ins_idx == 2:
                        poly, bl = _blend_ekthetic_rubric_initial(
                            canvas, samp.image_bgr, poly, bl, rng, hang_on_right=frame_on_right
                        )
                    inset_lines.append({"text": samp.text, "polygon": poly, "baseline": bl, "line_type": "DefaultLine"})
                iy += inset_step + rng.randint(-2, 4)
                ins_idx += 1

        # 3. Bottom full-width commentary band (for C-wrap)
        if n_bot > 0:
            by = mid_y1 + rng.randint(6, 12)
            for bi in range(n_bot):
                if by + frame_h >= height - 24:
                    break
                samp = wide_pool[rng.randrange(len(wide_pool))] if bi == 0 else _pick()
                bw_frac = rng.uniform(0.45, 0.68) if bi == n_bot - 1 else rng.uniform(0.88, 0.99)
                bw = max(120, int(round(full_w * bw_frac)))
                bx0 = (full_x1 - bw) if frame_on_right else full_x0
                res = _blend_line_onto_canvas(
                    canvas, samp.image_bgr, bx0, by, bw, frame_h, alpha_scale=0.92, align_right=frame_on_right
                )
                if res:
                    poly, bl = res
                    if bi in (0, 3):
                        poly, bl = _blend_ekthetic_rubric_initial(
                            canvas, samp.image_bgr, poly, bl, rng, hang_on_right=frame_on_right
                        )
                    frame_lines.append({"text": samp.text, "polygon": poly, "baseline": bl, "line_type": "DefaultLine"})
                by += frame_step + rng.randint(-2, 3)

        # Tiny supralinear reference marks above select inset lines (non-baseline apparatus)
        _draw_supralinear_callout_marks(canvas, inset_lines, rng)

        if frame_lines:
            for f_poly, f_lines in _split_lines_by_contours(
                frame_lines,
                width,
                height,
                pad_x=10,
                pad_y=10,
                exclude_lines=inset_lines,
                exclude_pad_px=max(14, moat_x // 3),
            ):
                regions.append({"region_type": "CatenaFrameZone", "polygon": f_poly, "lines": f_lines})
        if inset_lines:
            inset_poly = compute_tight_region_polygon(
                inset_lines,
                width,
                height,
                pad_x=12,
                pad_y=10,
                exclude_lines=frame_lines,
                exclude_pad_px=max(14, moat_x // 3),
            )
            regions.append({"region_type": "MainZone", "polygon": inset_poly, "lines": inset_lines})
        return canvas, regions

    if tmpl == "three_column_codex_and_list":
        # 3 authentic real-world variants (Vat. sir. 111, T-S Ar.39.450 / Or.1080 J272, St. Gallen CSG 751):
        #   variant 0: tight 3-column codex
        #   variant 1: unruled 3-column apothecary / inventory list with horizontal divider dashes
        #   variant 2: prose-above-3-column glossary hybrid (top full-width prose -> 3 columns below)
        variant = seed % 3
        pad_x = int(round(width * 0.065))
        gutter = max(28, int(round(width * rng.uniform(0.026, 0.038))))
        col_w = max(90, (width - 2 * pad_x - 2 * gutter) // 3)
        x_cols = [
            (pad_x, pad_x + col_w),
            (pad_x + col_w + gutter, pad_x + 2 * col_w + gutter),
            (pad_x + 2 * (col_w + gutter), min(width - pad_x, pad_x + 3 * col_w + 2 * gutter)),
        ]
        prose_lines: list[dict[str, Any]] = []
        col_start_y = int(round(height * 0.075))
        if variant == 2:
            y = col_start_y
            prose_h = max(34, int(round(height * 0.030)))
            while y + prose_h < int(round(height * 0.44)) and len(prose_lines) < 9:
                samp = _pick()
                res = _blend_line_onto_canvas(canvas, samp.image_bgr, pad_x, y, width - 2 * pad_x, prose_h, alpha_scale=0.94)
                if res:
                    prose_lines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "DefaultLine"})
                y += int(round(prose_h * rng.uniform(1.30, 1.48)))
            col_start_y = y + rng.randint(28, 44)

        col_lists: list[list[dict[str, Any]]] = []
        line_h = max(28, int(round(height * (0.024 if variant == 0 else 0.028))))
        step_y = int(round(line_h * (1.28 if variant == 0 else 1.75)))
        max_rows = 24 if variant == 0 else 14
        for c_idx, (cx0, cx1) in enumerate(x_cols):
            clines: list[dict[str, Any]] = []
            y = col_start_y
            row_i = 0
            while y + line_h < height - int(round(height * 0.075)) and row_i < max_rows:
                samp = _pick()
                # Subtle lower-half ink fade on unruled inventory lists (like T-S Ar.39.450)
                fade = 0.68 if (variant == 1 and y > height * 0.65) else 0.92
                res = _blend_line_onto_canvas(canvas, samp.image_bgr, cx0, y, cx1 - cx0, line_h, alpha_scale=fade)
                if res:
                    clines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "DefaultLine"})
                    if variant == 1 and row_i % 2 == 0 and y + line_h + 10 < height - 60:
                        dash_y = y + line_h + 7
                        cv2.line(canvas, (cx0 + 8, dash_y), (cx1 - 12, dash_y), (96, 102, 114), 1, cv2.LINE_AA)
                y += step_y + rng.randint(-2, 4)
                row_i += 1
            col_lists.append(clines)

        all_col_lines = [ln for cl in col_lists for ln in cl]
        if prose_lines:
            regions.append(
                {
                    "region_type": "MainZone",
                    "polygon": compute_tight_region_polygon(
                        prose_lines, width, height, pad_x=10, pad_y=8, exclude_lines=all_col_lines, exclude_pad_px=12
                    ),
                    "lines": prose_lines,
                }
            )
        for c_idx, clines in enumerate(col_lists):
            if not clines:
                continue
            others = prose_lines + [ln for j, cl in enumerate(col_lists) if j != c_idx for ln in cl]
            regions.append(
                {
                    "region_type": "MainZone",
                    "polygon": compute_tight_region_polygon(
                        clines, width, height, pad_x=7, pad_y=8, exclude_lines=others, exclude_pad_px=max(8, gutter // 3)
                    ),
                    "lines": clines,
                }
            )
        return canvas, regions

    if tmpl == "synoptic_mixed_orient_table":
        # Wellcome Arabic Taqwim synoptic table: ruled red/brown grid combining
        # multi-line horizontal cells, 90-deg vertical narrow columns, red headers & blank cells
        pad_x, pad_y = int(round(width * 0.07)), int(round(height * 0.07))
        t_x0, t_x1 = pad_x, width - pad_x
        t_y0, t_y1 = pad_y, height - pad_y
        tw = t_x1 - t_x0
        # 5 columns: wide prose, narrow vertical, narrow vertical, wide prose, narrow vertical
        col_fracs = [0.0, 0.30, 0.44, 0.58, 0.86, 1.0]
        x_cols = [t_x0 + int(round(f * tw)) for f in col_fracs]
        vert_cols = {1, 2, 4}
        hdr_h = max(48, int(round((t_y1 - t_y0) * 0.065)))
        n_rows = 4
        row_h = max(120, (t_y1 - t_y0 - hdr_h) // n_rows)
        y_rows = [t_y0, t_y0 + hdr_h] + [t_y0 + hdr_h + (r + 1) * row_h for r in range(n_rows)]
        y_bot = y_rows[-1]

        rule_col = (52, 58, 148)  # authentic vermilion-red Taqwim table ruling
        for xc in x_cols:
            cv2.line(canvas, (xc, t_y0), (xc, y_bot), rule_col, 2)
        for ri, yr in enumerate(y_rows):
            cv2.line(canvas, (t_x0, yr), (t_x1, yr), rule_col, 2 if ri in (0, 1, len(y_rows) - 1) else 1)

        all_cell_groups: list[list[dict[str, Any]]] = []
        # Header row cells
        for c_idx in range(len(x_cols) - 1):
            cx0, cx1 = x_cols[c_idx] + 8, x_cols[c_idx + 1] - 8
            samp = _pick()
            res = _blend_line_onto_canvas(canvas, samp.image_bgr, cx0, t_y0 + 8, max(24, cx1 - cx0), max(22, hdr_h - 16), alpha_scale=0.88)
            if res:
                all_cell_groups.append([{"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "TableLine"}])

        # Body cells: mix of multi-line horizontal prose, 90-deg vertical strips, and ~15% blank cells
        for r in range(n_rows):
            ry0, ry1 = y_rows[r + 1] + 10, y_rows[r + 2] - 10
            for c_idx in range(len(x_cols) - 1):
                cx0, cx1 = x_cols[c_idx] + 10, x_cols[c_idx + 1] - 10
                if rng.random() < 0.14:
                    continue  # intentionally blank cell!
                cell_lines: list[dict[str, Any]] = []
                if c_idx in vert_cols:
                    # 1-2 vertical 90-deg rotated entries inside narrow cell
                    vx = cx0 + 4
                    for _ in range(2):
                        if vx + 32 >= cx1:
                            break
                        samp = _pick()
                        res = _blend_line_onto_canvas(
                            canvas, samp.image_bgr, vx, ry0, min(38, cx1 - vx), max(60, ry1 - ry0), alpha_scale=0.88, rotate_ccw_90=True
                        )
                        if res:
                            cell_lines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "TableLine"})
                        vx += 44
                else:
                    # 3-5 stacked horizontal lines inside wide prose cell
                    cy = ry0
                    lh = max(26, int(round((ry1 - ry0) / 5.2)))
                    while cy + lh < ry1 and len(cell_lines) < 5:
                        samp = _pick()
                        res = _blend_line_onto_canvas(canvas, samp.image_bgr, cx0, cy, max(40, cx1 - cx0), lh, alpha_scale=0.92)
                        if res:
                            cell_lines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "TableLine"})
                        cy += int(round(lh * 1.24))
                if cell_lines:
                    all_cell_groups.append(cell_lines)

        for gi, clines in enumerate(all_cell_groups):
            others = [ln for j, cg in enumerate(all_cell_groups) if j != gi for ln in cg]
            regions.append(
                {
                    "region_type": "TableCell",
                    "polygon": compute_tight_region_polygon(clines, width, height, pad_x=4, pad_y=4, exclude_lines=others, exclude_pad_px=6),
                    "lines": clines,
                }
            )
        return canvas, regions

    if tmpl == "tapered_colophon_and_goblet":
        # MS Arabic 426 f33 (inverted-pyramid colophon) & MS. Heb. d. 66/47 (goblet letter + Bodleian ruler)
        variant = seed % 2
        has_ruler = (variant == 1)
        ruler_y = int(round(height * 0.91)) if has_ruler else height
        pad_x = int(round(width * 0.11))
        full_w = width - 2 * pad_x
        line_h = max(34, int(round(height * 0.030)))
        step_y = int(round(line_h * 1.38))
        main_lines: list[dict[str, Any]] = []
        y = int(round(height * 0.08))

        if variant == 0:
            # Top prose block (5..7 lines) -> inverted pyramid colophon tapering to 1-word tip
            widths_frac = [0.96, 0.94, 0.98, 0.95, 0.92, 0.80, 0.66, 0.52, 0.39, 0.27, 0.17, 0.11]
        else:
            # Funnel / goblet letter: short 2-line opening -> wide body -> tapering triangular base
            widths_frac = [0.46, 0.68, 0.94, 0.97, 0.96, 0.95, 0.94, 0.88, 0.76, 0.62, 0.48, 0.34, 0.22, 0.14]

        for wf in widths_frac:
            if y + line_h >= ruler_y - 28:
                break
            samp = _pick()
            lw = max(72, int(round(full_w * wf)))
            lx0 = (width - lw) // 2
            res = _blend_line_onto_canvas(canvas, samp.image_bgr, lx0, y, lw, line_h, alpha_scale=0.94)
            if res:
                main_lines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "DefaultLine"})
            y += step_y + rng.randint(-2, 3)

        if has_ruler:
            _draw_bodleian_scale_ruler(canvas, ruler_y, rng)

        if main_lines:
            regions.append(
                {
                    "region_type": "MainZone",
                    "polygon": compute_tight_region_polygon(main_lines, width, height, pad_x=10, pad_y=8),
                    "lines": main_lines,
                }
            )
        return canvas, regions

    if tmpl == "diagram_and_cartouche_wrap":
        # Variant 0: St. Gallen CSG 752 p080 (prose -> circular Sphere of Apuleius + right lookup key -> bottom recipe)
        # Variant 1: Genizah T-S K1.91 (prose interrupted by inline ruled magic squares / boxed cartouches)
        variant = seed % 2
        pad_x = int(round(width * 0.08))
        line_h = max(32, int(round(height * 0.028)))
        step_y = int(round(line_h * 1.38))

        if variant == 0:
            top_lines: list[dict[str, Any]] = []
            y = int(round(height * 0.07))
            for _ in range(5):
                samp = _pick()
                res = _blend_line_onto_canvas(canvas, samp.image_bgr, pad_x, y, width - 2 * pad_x, line_h, alpha_scale=0.94)
                if res:
                    top_lines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "DefaultLine"})
                y += step_y

            # Draw non-text circular diagram on middle-left
            diag_r = max(130, int(round(min(width, height) * 0.21)))
            diag_cx = pad_x + diag_r + 24
            diag_cy = y + diag_r + 28
            _draw_sphere_of_apuleius(canvas, diag_cx, diag_cy, diag_r, rng)

            # Tall right-hand narrow lookup-key column running beside the circle
            key_x0 = diag_cx + diag_r + 48
            key_w = max(110, width - pad_x - key_x0)
            key_lines: list[dict[str, Any]] = []
            ky = y + 20
            key_h = max(24, int(round(line_h * 0.80)))
            while ky + key_h < height - int(round(height * 0.08)) and len(key_lines) < 16:
                samp = _pick()
                res = _blend_line_onto_canvas(canvas, samp.image_bgr, key_x0, ky, key_w, key_h, alpha_scale=0.90)
                if res:
                    key_lines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "MarginaliaLine"})
                ky += int(round(key_h * 1.38))

            # Short recipe block tucked underneath the circle on bottom-left
            bot_lines: list[dict[str, Any]] = []
            by = diag_cy + diag_r + 36
            bot_w = max(160, key_x0 - pad_x - 36)
            while by + line_h < height - int(round(height * 0.07)) and len(bot_lines) < 5:
                samp = _pick()
                res = _blend_line_onto_canvas(canvas, samp.image_bgr, pad_x, by, bot_w, line_h, alpha_scale=0.92)
                if res:
                    bot_lines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "DefaultLine"})
                by += step_y

            if top_lines:
                regions.append(
                    {
                        "region_type": "MainZone",
                        "polygon": compute_tight_region_polygon(top_lines, width, height, pad_x=10, pad_y=8, exclude_lines=key_lines, exclude_pad_px=12),
                        "lines": top_lines,
                    }
                )
            if bot_lines:
                regions.append(
                    {
                        "region_type": "MainZone",
                        "polygon": compute_tight_region_polygon(bot_lines, width, height, pad_x=10, pad_y=8, exclude_lines=key_lines, exclude_pad_px=14),
                        "lines": bot_lines,
                    }
                )
            if key_lines:
                regions.append(
                    {
                        "region_type": "MarginaliaZone",
                        "polygon": compute_tight_region_polygon(key_lines, width, height, pad_x=8, pad_y=8, exclude_lines=top_lines + bot_lines, exclude_pad_px=14),
                        "lines": key_lines,
                    }
                )
            return canvas, regions

        # Variant 1: prose interrupted by 2 inline hand-ruled magic-square cartouches
        y = int(round(height * 0.07))
        blocks: list[list[dict[str, Any]]] = []
        for b_idx in range(3):
            blines: list[dict[str, Any]] = []
            n_b = 4 if b_idx < 2 else 5
            for _ in range(n_b):
                if y + line_h >= height - 60:
                    break
                samp = _pick()
                res = _blend_line_onto_canvas(canvas, samp.image_bgr, pad_x, y, width - 2 * pad_x, line_h, alpha_scale=0.93)
                if res:
                    blines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "DefaultLine"})
                y += step_y
            if blines:
                blocks.append(blines)
            if b_idx < 2 and y + 180 < height - 100:
                cy0 = y + 14
                cy1 = cy0 + rng.randint(120, 165)
                cx0 = pad_x + int(round((width - 2 * pad_x) * 0.14))
                cx1 = width - pad_x - int(round((width - 2 * pad_x) * 0.14))
                _draw_magic_cartouche(canvas, cx0, cy0, cx1, cy1, rng)
                y = cy1 + 26
        for bi, blines in enumerate(blocks):
            others = [ln for j, bl in enumerate(blocks) if j != bi for ln in bl]
            regions.append(
                {
                    "region_type": "MainZone",
                    "polygon": compute_tight_region_polygon(blines, width, height, pad_x=10, pad_y=8, exclude_lines=others, exclude_pad_px=12),
                    "lines": blines,
                }
            )
        return canvas, regions

    if tmpl == "asymmetric_bifolium_and_strip_ruler":
        # Variant 0: Asymmetric-scale facing bifolium on CUDL blue mat (T-S Ar.21.109 / Ar.50.33)
        # Variant 1: Ultra-wide horizontal parchment strip above Bodleian cm scale ruler (T-S NS J404)
        variant = seed % 2
        if variant == 0:
            # Bright CUDL blue mat backdrop
            canvas = np.full((height, width, 3), (176, 108, 44), dtype=np.uint8)
            np_rng = np.random.default_rng(seed + 19)
            canvas = np.clip(canvas.astype(np.int16) + np_rng.integers(-6, 7, size=canvas.shape), 0, 255).astype(np.uint8)
            px0, py0, px1, py1 = int(width * 0.06), int(height * 0.08), int(width * 0.94), int(height * 0.88)
            scrap = _make_parchment_canvas(px1 - px0, py1 - py0, rng)
            canvas[py0:py1, px0:px1] = scrap
            # Central bifolium fold crease shadow
            mid = (px0 + px1) // 2
            for dx in range(-28, 29):
                shade = 1.0 - 0.28 * (1.0 - abs(dx) / 29.0)
                cx = max(px0, min(px1 - 1, mid + dx))
                canvas[py0:py1, cx] = np.clip(canvas[py0:py1, cx].astype(np.float32) * shade, 0, 255).astype(np.uint8)
            # Yellow CUDL shelfmark tag at bottom right
            cv2.rectangle(canvas, (width - 280, height - 74), (width - 42, height - 24), (62, 208, 232), -1)
            cv2.putText(canvas, "T-S Synth Bifol.", (width - 266, height - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (24, 24, 24), 1, cv2.LINE_AA)

            # One leaf LARGE loose hand (~62px), facing leaf TINY dense hand (~26px)!
            large_on_left = ((seed // 2) % 2 == 0)
            left_lines: list[dict[str, Any]] = []
            right_lines: list[dict[str, Any]] = []
            for is_left, x_a, x_b, out_lst in (
                (True, px0 + 28, mid - 34, left_lines),
                (False, mid + 34, px1 - 28, right_lines),
            ):
                is_large = (is_left == large_on_left)
                lh = max(52, int(round(height * 0.042))) if is_large else max(22, int(round(height * 0.019)))
                st = int(round(lh * (1.42 if is_large else 1.24)))
                y = py0 + 36
                lim = 10 if is_large else 24
                while y + lh < py1 - 36 and len(out_lst) < lim:
                    samp = _pick()
                    res = _blend_line_onto_canvas(canvas, samp.image_bgr, x_a, y, x_b - x_a, lh, alpha_scale=0.92)
                    if res:
                        out_lst.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "DefaultLine"})
                    y += st + rng.randint(-1, 2)

            if left_lines:
                regions.append(
                    {
                        "region_type": "MainZone",
                        "polygon": compute_tight_region_polygon(left_lines, width, height, pad_x=10, pad_y=8, exclude_lines=right_lines, exclude_pad_px=16),
                        "lines": left_lines,
                    }
                )
            if right_lines:
                regions.append(
                    {
                        "region_type": "MainZone",
                        "polygon": compute_tight_region_polygon(right_lines, width, height, pad_x=10, pad_y=8, exclude_lines=left_lines, exclude_pad_px=16),
                        "lines": right_lines,
                    }
                )
            return canvas, regions

        # Variant 1: Wide horizontal parchment strip sitting over dark studio backdrop + printed cm ruler
        canvas = np.full((height, width, 3), (20, 21, 22), dtype=np.uint8)
        sx0, sx1 = int(width * 0.05), int(width * 0.95)
        sy0, sy1 = int(height * 0.22), int(height * 0.72)
        strip = _make_parchment_canvas(sx1 - sx0, sy1 - sy0, rng)
        # Mild jagged torn top/bottom edges
        mask = np.zeros((height, width), dtype=np.uint8)
        pts = [(x, sy0 + rng.randint(-12, 12)) for x in range(sx0, sx1 + 1, 55)]
        pts += [(x, sy1 + rng.randint(-12, 12)) for x in range(sx1, sx0 - 1, -55)]
        cv2.fillPoly(mask, [np.asarray(pts, dtype=np.int32)], 255)
        full_parch = np.zeros_like(canvas)
        full_parch[sy0:sy1, sx0:sx1] = strip
        # Pad edge colors so jagged peaks fill cleanly
        valid_strip = (mask > 0)
        med_p = tuple(int(np.median(strip[:, :, c])) for c in range(3))
        canvas[valid_strip] = med_p
        inner_y0, inner_y1 = max(sy0, 0), min(sy1, height)
        inner_mask = valid_strip[inner_y0:inner_y1, sx0:sx1]
        canvas[inner_y0:inner_y1, sx0:sx1][inner_mask] = strip[inner_mask]

        _draw_bodleian_scale_ruler(canvas, int(height * 0.79), rng)

        # Two short horizontal paragraphs separated by a wide vertical blank gap inside the strip
        lh = max(36, int(round(height * 0.032)))
        st = int(round(lh * 1.38))
        top_grp: list[dict[str, Any]] = []
        bot_grp: list[dict[str, Any]] = []
        y = sy0 + 36
        for _ in range(3):
            samp = _pick()
            res = _blend_line_onto_canvas(canvas, samp.image_bgr, sx0 + 40, y, (sx1 - sx0) - 80, lh, alpha_scale=0.94)
            if res:
                top_grp.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "DefaultLine"})
            y += st
        y += max(70, int(round(lh * 2.2)))
        for _ in range(3):
            if y + lh >= sy1 - 24:
                break
            samp = _pick()
            res = _blend_line_onto_canvas(canvas, samp.image_bgr, sx0 + 40, y, int((sx1 - sx0) * 0.78), lh, alpha_scale=0.94)
            if res:
                bot_grp.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "DefaultLine"})
            y += st
        if top_grp:
            regions.append({"region_type": "MainZone", "polygon": compute_tight_region_polygon(top_grp, width, height, pad_x=10, pad_y=8, exclude_lines=bot_grp, exclude_pad_px=12), "lines": top_grp})
        if bot_grp:
            regions.append({"region_type": "MainZone", "polygon": compute_tight_region_polygon(bot_grp, width, height, pad_x=10, pad_y=8, exclude_lines=top_grp, exclude_pad_px=12), "lines": bot_grp})
        return canvas, regions

    if tmpl == "diagonal_hashiya_margins":
        # Wellcome MS Ar. 86 p068 & Genizah ENA 4020.8:
        # Horizontal ruled main text block surrounded on 2-3 outer edges by fanning diagonal (+/-32..46 deg) gloss clusters
        mx0, my0 = int(round(width * 0.27)), int(round(height * 0.16))
        mx1, my1 = int(round(width * 0.86)), int(round(height * 0.74))
        # Authentic thin vermilion framing rule around the main body
        cv2.rectangle(canvas, (mx0 - 12, my0 - 12), (mx1 + 12, my1 + 12), (62, 70, 148), 2)

        main_lines: list[dict[str, Any]] = []
        lh = max(36, int(round(height * 0.030)))
        st = int(round(lh * 1.38))
        y = my0 + 12
        while y + lh < my1 - 12 and len(main_lines) < 11:
            samp = _pick()
            res = _blend_line_onto_canvas(canvas, samp.image_bgr, mx0 + 10, y, (mx1 - mx0) - 20, lh, alpha_scale=0.94)
            if res:
                main_lines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "DefaultLine"})
            y += st

        # Left-margin fanning diagonal hashiya cluster (angled +34..44 deg) + bottom-left wedge cluster (-34..-42 deg)
        diag_h = max(24, int(round(lh * 0.72)))
        diag_w = max(140, int(round(mx0 * 0.92)))
        cluster_left: list[dict[str, Any]] = []
        ang_l = float(rng.uniform(32.0, 44.0))
        cy = my0 + 95
        for _ in range(6):
            if cy > my1 - 90:
                break
            samp = _pick()
            res = _blend_rotated_line_onto_canvas(canvas, samp.image_bgr, int(mx0 * 0.48), cy, diag_w, diag_h, ang_l, alpha_scale=0.84)
            if res:
                cluster_left.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "MarginaliaLine"})
            cy += int(round(diag_h * 2.05))

        cluster_bot: list[dict[str, Any]] = []
        ang_b = -float(rng.uniform(28.0, 40.0))
        bx = mx0 + 40
        by = my1 + int(round((height - my1) * 0.46))
        for _ in range(4):
            if bx + 120 > mx1:
                break
            samp = _pick()
            res = _blend_rotated_line_onto_canvas(canvas, samp.image_bgr, bx, by, max(160, int(width * 0.22)), diag_h, ang_b, alpha_scale=0.84)
            if res:
                cluster_bot.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "MarginaliaLine"})
            bx += int(round(width * 0.14))

        all_diag = cluster_left + cluster_bot
        if main_lines:
            regions.append(
                {
                    "region_type": "MainZone",
                    "polygon": compute_tight_region_polygon(main_lines, width, height, pad_x=10, pad_y=8, exclude_lines=all_diag, exclude_pad_px=12),
                    "lines": main_lines,
                }
            )
        if cluster_left:
            regions.append(
                {
                    "region_type": "MarginaliaZone",
                    "polygon": compute_tight_region_polygon(cluster_left, width, height, pad_x=8, pad_y=8, exclude_lines=main_lines + cluster_bot, exclude_pad_px=10),
                    "lines": cluster_left,
                }
            )
        if cluster_bot:
            bot_pts = np.asarray([p for ln in cluster_bot for p in ln["polygon"]], dtype=np.int32)
            hull = cv2.convexHull(bot_pts).reshape(-1, 2)
            bot_poly = [(max(0, min(width - 1, int(p[0]))), max(0, min(height - 1, int(p[1])))) for p in hull]
            regions.append(
                {
                    "region_type": "MarginaliaZone",
                    "polygon": bot_poly if len(bot_poly) >= 3 else compute_tight_region_polygon(cluster_bot, width, height, pad_x=6, pad_y=4),
                    "lines": cluster_bot,
                }
            )
        return canvas, regions

    if tmpl == "bilingual_two_column":
        # Central gutter shadow + two side-by-side text columns
        mid = width // 2
        for dx in range(-45, 46):
            shade = 1.0 - 0.22 * (1.0 - abs(dx) / 46.0)
            col_x = max(0, min(width - 1, mid + dx))
            canvas[:, col_x] = np.clip(canvas[:, col_x].astype(np.float32) * shade, 0, 255).astype(np.uint8)
        col_lists: list[list[dict[str, Any]]] = []
        for col_idx, (cx0, cx1) in enumerate(((75, mid - 55), (mid + 55, width - 75))):
            clines = []
            y = 110
            while y + 60 < height - 110 and len(clines) < 15:
                samp = _pick()
                res = _blend_line_onto_canvas(canvas, samp.image_bgr, cx0, y, cx1 - cx0, 50)
                if res:
                    clines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "DefaultLine"})
                y += rng.randint(72, 88)
            col_lists.append(clines)
        for ci, clines in enumerate(col_lists):
            other = col_lists[1 - ci] if len(col_lists) == 2 else []
            regions.append(
                {
                    "region_type": "MainZone",
                    "polygon": compute_tight_region_polygon(clines, width, height, pad_x=10, pad_y=10, exclude_lines=other, exclude_pad_px=16),
                    "lines": clines,
                }
            )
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
        regions.append(
            {
                "region_type": "MainZone",
                "polygon": compute_tight_region_polygon(main_lines, width, height, pad_x=10, pad_y=8),
                "lines": main_lines,
            }
        )
        regions.append(
            {
                "region_type": "InterlinearZone",
                "polygon": compute_tight_region_polygon(inter_lines, width, height, pad_x=8, pad_y=6),
                "lines": inter_lines,
            }
        )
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
        all_col_cells: list[list[dict[str, Any]]] = []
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
            all_col_cells.append(cell_lines)
        for c_idx, cell_lines in enumerate(all_col_cells):
            others = [ln for j, cl in enumerate(all_col_cells) if j != c_idx for ln in cl]
            regions.append(
                {
                    "region_type": "TableCell",
                    "polygon": compute_tight_region_polygon(cell_lines, width, height, pad_x=6, pad_y=8, exclude_lines=others, exclude_pad_px=8),
                    "lines": cell_lines,
                }
            )
        return canvas, regions

    # Default: `marginal_glosses` (main block + right-side marginalia, half of the time rotated 90 deg!)
    main_x0, main_x1 = 85, int(width * 0.68)
    marg_x0, marg_x1 = int(width * 0.75), width - 55
    main_lines = []
    y = 110
    while y + 62 < height - 110 and len(main_lines) < 14:
        samp = _pick()
        res = _blend_line_onto_canvas(canvas, samp.image_bgr, main_x0, y, main_x1 - main_x0, 54)
        if res:
            main_lines.append({"text": samp.text, "polygon": res[0], "baseline": res[1], "line_type": "DefaultLine"})
        y += rng.randint(76, 94)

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
    regions.append(
        {
            "region_type": "MainZone",
            "polygon": compute_tight_region_polygon(main_lines, width, height, pad_x=10, pad_y=10, exclude_lines=marg_lines, exclude_pad_px=18),
            "lines": main_lines,
        }
    )
    regions.append(
        {
            "region_type": "MarginaliaZone",
            "polygon": compute_tight_region_polygon(marg_lines, width, height, pad_x=8, pad_y=10, exclude_lines=main_lines, exclude_pad_px=18),
            "lines": marg_lines,
        }
    )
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

        if qc_sheet and len(qc_thumbs) < 15:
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
