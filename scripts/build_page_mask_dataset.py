"""Build a 100% License-Clean (PDM 1.0 + CC-BY-4.0) Archival Page-Masking Dataset.

Generates paired RGB images (384x384) and 5-class pixel masks for training a
lightweight universal archival page-cropper / spine-bleed / ruler-masking model:

  Class 0: background        (dark velvet mat, gray tabletop, outer studio backdrop)
  Class 1: primary_page      (intended page(s) to transcribe, incl. interior folds)
  Class 2: facing_bleed      (partial adjacent page sliver across spine — discard!)
  Class 3: archive_artifact  (scale rulers, library footer banners, color bars, clips)
  Class 4: spine_gutter      (binding crease ribbon separating primary & bleed or L/R)

Provenance invariant (AGENTS.md):
  - Training & validation draw EXCLUSIVELY from open PDM 1.0 / CC-BY-4.0 corpora
    (UB Heidelberg Ludwig V. cpg 261-272, Bavarikon rural courts, Wellcome Arabic MSS).
  - ZERO TNA Prize Papers or restricted images ever enter train/val — Prize Papers
    and ÖNB Fuggerzeitungen remain strictly held-out zero-shot OOD benchmarks!
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CLASS_NAMES = [
    "background",
    "primary_page",
    "facing_bleed",
    "archive_artifact",
    "spine_gutter",
]

ROOT = Path(__file__).resolve().parents[1]


def _read_bgr(p: Path) -> np.ndarray | None:
    try:
        buf = np.fromfile(str(p), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _extract_clean_paper_interior(bgr: np.ndarray, *, source_tag: str) -> np.ndarray:
    """Crop the clean inner manuscript page from a PDM 1.0 scan (removing dark mat, banners, bleed)."""
    h, w = bgr.shape[:2]
    # Strip known UB Heidelberg footer banner
    if source_tag == "ludwig":
        bgr = bgr[: int(h * 0.935), :]
        h, w = bgr.shape[:2]

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Find bright paper bounding box
    mask = (gray > 65).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    if len(xs) < 200:
        return bgr
    x0, x1 = int(np.percentile(xs, 3)), int(np.percentile(xs, 97))
    y0, y1 = int(np.percentile(ys, 3)), int(np.percentile(ys, 97))
    # Trim an extra 10% inward on left/right so no source spine-bleed leaks into the clean sheet
    pw = max(64, x1 - x0)
    ph = max(64, y1 - y0)
    ix0 = min(w - 32, x0 + int(0.10 * pw))
    ix1 = max(ix0 + 32, x1 - int(0.10 * pw))
    iy0 = min(h - 32, y0 + int(0.03 * ph))
    iy1 = max(iy0 + 32, y1 - int(0.03 * ph))
    crop = bgr[iy0:iy1, ix0:ix1]
    return crop if crop.size >= 4096 else bgr


def _make_studio_backdrop(h: int, w: int, rng: random.Random, np_rng: np.random.Generator, *, force_mode: str | None = None) -> np.ndarray:
    """Synthesize realistic archival photography studio backdrop (black velvet / blue mat / graph paper / slate)."""
    mode = force_mode or rng.choice(["black_velvet", "black_velvet", "charcoal", "warm_slate", "mid_gray"])
    if mode == "black_velvet":
        base = np.array([rng.randint(12, 32), rng.randint(12, 32), rng.randint(12, 34)], dtype=np.float32)
    elif mode == "charcoal":
        v = rng.randint(35, 62)
        base = np.array([v + rng.randint(-3, 3), v, v + rng.randint(-3, 3)], dtype=np.float32)
    elif mode == "warm_slate":
        base = np.array([rng.randint(45, 75), rng.randint(50, 80), rng.randint(55, 88)], dtype=np.float32)
    elif mode == "cudl_blue":
        # Cambridge CUDL royal blue felt conservation mat (BGR!)
        base = np.array([rng.randint(155, 215), rng.randint(85, 135), rng.randint(5, 35)], dtype=np.float32)
    elif mode == "jts_graph":
        # JTS / FGP white conservation grid paper (1x1 cm squares)
        v = rng.randint(218, 240)
        bg = np.ones((h, w, 3), dtype=np.float32) * np.array([v, v, v], dtype=np.float32)
        step = rng.randint(14, 24)
        grid_col = rng.randint(165, 198)
        for gx in range(0, w, step):
            bg[:, gx : gx + 1, :] = grid_col
        for gy in range(0, h, step):
            bg[gy : gy + 1, :, :] = grid_col
        noise = np_rng.normal(0.0, 2.0, size=(h, w, 3)).astype(np.float32)
        return np.clip(bg + noise, 0, 255).astype(np.uint8)
    else:
        v = rng.randint(85, 130)
        base = np.array([v, v, v], dtype=np.float32)

    bg = np.ones((h, w, 3), dtype=np.float32) * base
    # Subtle studio lighting vignette + fine cloth grain
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = w * rng.uniform(0.35, 0.65)
    cy = h * rng.uniform(0.35, 0.65)
    dist = np.sqrt(((xx - cx) / max(1.0, w)) ** 2 + ((yy - cy) / max(1.0, h)) ** 2)
    vign = 1.0 - rng.uniform(0.08, 0.25) * dist
    bg *= vign[:, :, None]
    noise = np_rng.normal(0.0, rng.uniform(1.5, 4.5), size=(h, w, 3)).astype(np.float32)
    return np.clip(bg + noise, 0, 255).astype(np.uint8)


def _draw_zigzag_line(canvas: np.ndarray, p0: tuple[int, int], p1: tuple[int, int], amp: int = 3, period: int = 8) -> None:
    """Draw white CUDL-style zigzag Mylar pocket stitching between p0 and p1 (stays Class 0 background)."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    length = max(1.0, math.hypot(dx, dy))
    nx, ny = -dy / length, dx / length
    n_pts = max(3, int(length / max(2, period // 2)))
    pts = []
    for i in range(n_pts + 1):
        t = i / float(n_pts)
        sign = 1.0 if (i % 2 == 0) else -1.0
        px = int(round(x0 + dx * t + nx * amp * sign))
        py = int(round(y0 + dy * t + ny * amp * sign))
        pts.append([px, py])
    cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, (235, 238, 242), 1, cv2.LINE_AA)


def _draw_cudl_yellow_tag(canvas: np.ndarray, mask: np.ndarray, rng: random.Random) -> None:
    """Draw Cambridge CUDL yellow shelfmark & cm/ins scale tag (Class 3 archive_artifact)."""
    h, w = canvas.shape[:2]
    tw = int(w * rng.uniform(0.22, 0.36))
    th = int(h * rng.uniform(0.04, 0.075))
    pos = rng.choice(["br", "tr", "mid_low"])
    if pos == "br":
        x0 = w - tw - int(w * rng.uniform(0.015, 0.04))
        y0 = h - th - int(h * rng.uniform(0.015, 0.04))
    elif pos == "tr":
        x0 = w - tw - int(w * rng.uniform(0.015, 0.04))
        y0 = int(h * rng.uniform(0.015, 0.04))
    else:
        x0 = int(w * rng.uniform(0.35, 0.62))
        y0 = int(h * rng.uniform(0.38, 0.58))
    x1, y1 = min(w, x0 + tw), min(h, y0 + th)
    # Warm archival yellow tag (BGR)
    canvas[y0:y1, x0:x1] = (rng.randint(55, 95), rng.randint(200, 230), rng.randint(220, 245))
    cv2.putText(canvas, "T-S  10K 15.9", (x0 + 4, y0 + max(10, th // 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.line(canvas, (x0 + 18, y1 - 4), (x1 - 6, y1 - 4), (25, 25, 25), 2)
    mask[y0:y1, x0:x1] = 3


def _make_torn_polygon_mask(h: int, w: int, x0: int, y0: int, x1: int, y1: int, rng: random.Random, *, add_holes: bool = True, l_shape: bool = False) -> np.ndarray:
    """Create an organic jagged torn-parchment binary mask inside [x0:x1, y0:y1]."""
    m = np.zeros((h, w), dtype=np.uint8)
    pw, ph = max(12, x1 - x0), max(12, y1 - y0)
    # Build jagged perimeter points around the box
    pts: list[list[int]] = []
    n_side = rng.randint(8, 16)
    jitter_x = max(2, int(pw * rng.uniform(0.04, 0.14)))
    jitter_y = max(2, int(ph * rng.uniform(0.04, 0.14)))
    for i in range(n_side):
        t = i / float(n_side)
        pts.append([int(x0 + pw * t), int(np.clip(y0 + rng.randint(-jitter_y, jitter_y), 0, h - 1))])
    for i in range(n_side):
        t = i / float(n_side)
        pts.append([int(np.clip(x1 + rng.randint(-jitter_x, jitter_x), 0, w - 1)), int(y0 + ph * t)])
    for i in range(n_side):
        t = 1.0 - i / float(n_side)
        pts.append([int(x0 + pw * t), int(np.clip(y1 + rng.randint(-jitter_y, jitter_y), 0, h - 1))])
    for i in range(n_side):
        t = 1.0 - i / float(n_side)
        pts.append([int(np.clip(x0 + rng.randint(-jitter_x, jitter_x), 0, w - 1)), int(y0 + ph * t)])
    cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 1)

    # Optional L-shape / big missing corner bite (like dent_med_pgp_12762 & 19756!)
    if l_shape or rng.random() < 0.35:
        corner = rng.choice(["tl", "tr", "bl", "br"])
        bw = int(pw * rng.uniform(0.28, 0.52))
        bh = int(ph * rng.uniform(0.28, 0.52))
        if corner == "tr":
            m[max(0, y0 - 4) : y0 + bh, max(0, x1 - bw) : min(w, x1 + 4)] = 0
        elif corner == "tl":
            m[max(0, y0 - 4) : y0 + bh, max(0, x0 - 4) : x0 + bw] = 0
        elif corner == "br":
            m[max(0, y1 - bh) : min(h, y1 + 4), max(0, x1 - bw) : min(w, x1 + 4)] = 0
        else:
            m[max(0, y1 - bh) : min(h, y1 + 4), max(0, x0 - 4) : x0 + bw] = 0

    # Optional internal wormholes / lacunae showing backdrop through parchment
    if add_holes and pw >= 60 and ph >= 60 and rng.random() < 0.55:
        for _ in range(rng.randint(2, 7)):
            hx = rng.randint(x0 + pw // 8, max(x0 + pw // 8 + 1, x1 - pw // 8))
            hy = rng.randint(y0 + ph // 8, max(y0 + ph // 8 + 1, y1 - ph // 8))
            rx = rng.randint(3, max(4, pw // 16))
            ry = rng.randint(2, max(3, ph // 18))
            cv2.ellipse(m, (hx, hy), (rx, ry), rng.randint(0, 180), 0, 360, 0, -1)

    return m


def _paste_aged_fragment(canvas: np.ndarray, mask: np.ndarray, sheet: np.ndarray, frag_bin: np.ndarray, rng: random.Random) -> None:
    """Paste an aged/parchment-tinted manuscript crop onto canvas wherever frag_bin==1, setting mask=1."""
    h, w = canvas.shape[:2]
    ys, xs = np.where(frag_bin > 0)
    if len(xs) < 40:
        return
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    # Random sub-crop of real manuscript text so fragments look genuinely torn from real pages
    sh, sw = sheet.shape[:2]
    cw = max(48, int(sw * rng.uniform(0.35, 0.95)))
    ch = max(48, int(sh * rng.uniform(0.35, 0.95)))
    sx0 = rng.randint(0, max(0, sw - cw))
    sy0 = rng.randint(0, max(0, sh - ch))
    patch = cv2.resize(sheet[sy0 : sy0 + ch, sx0 : sx0 + cw], (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    # Optional warm parchment aging tint (like Cairo Genizah brown/tan parchment!)
    if rng.random() < 0.70:
        tint = np.array([rng.uniform(0.68, 0.92), rng.uniform(0.80, 0.97), rng.uniform(0.88, 1.04)], dtype=np.float32)
        patch = np.clip(patch.astype(np.float32) * tint[None, None, :], 0, 255).astype(np.uint8)
    sub_m = frag_bin[y0:y1, x0:x1] > 0
    canvas[y0:y1, x0:x1][sub_m] = patch[sub_m]
    mask[y0:y1, x0:x1][sub_m] = 1


def _draw_archival_ruler_or_banner(
    canvas: np.ndarray,
    mask: np.ndarray,
    rng: random.Random,
    *,
    force_kind: str | None = None,
) -> str:
    """Draw a realistic scale ruler, color-checker bar, or library footer banner (Class 3)."""
    h, w = canvas.shape[:2]
    kind = force_kind or rng.choice(["tna_top_ruler", "bottom_banner", "side_colorbar", "bottom_ruler"])

    if kind in ("tna_top_ruler", "bottom_ruler"):
        rh = int(h * rng.uniform(0.055, 0.115))
        rw = int(w * rng.uniform(0.55, 0.88))
        rx0 = int((w - rw) * rng.uniform(0.15, 0.85))
        if kind == "tna_top_ruler":
            ry0 = int(h * rng.uniform(0.015, 0.055))
        else:
            ry0 = h - rh - int(h * rng.uniform(0.01, 0.04))
        ry1 = min(h, ry0 + rh)
        rx1 = min(w, rx0 + rw)

        tone = rng.randint(175, 225)
        canvas[ry0:ry1, rx0:rx1] = (tone, tone, tone)
        # Draw dark tick marks & ruler spine
        mid_y = ry0 + rh // 2
        cv2.line(canvas, (rx0 + 4, mid_y), (rx1 - 4, mid_y), (35, 35, 35), 1)
        step = max(6, rw // rng.randint(18, 32))
        for i, tx in enumerate(range(rx0 + 6, rx1 - 6, step)):
            tick_h = (rh // 3) if (i % 5 == 0) else (rh // 5)
            cv2.line(canvas, (tx, ry0 + 2), (tx, min(ry1 - 1, ry0 + 2 + tick_h)), (30, 30, 30), 1)
            cv2.line(canvas, (tx, max(ry0 + 1, mid_y - tick_h // 2)), (tx, min(ry1 - 1, mid_y + tick_h // 2)), (30, 30, 30), 1)
        # Small color logo square & faux text strip
        if rh >= 18:
            cv2.rectangle(canvas, (rx0 + rw // 4, mid_y + 2), (rx0 + rw // 4 + 10, ry1 - 3), (120, 60, 40), -1)
            cv2.putText(
                canvas,
                "Centimetres  Archive Scale",
                (rx0 + rw // 3, ry1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.28,
                (40, 40, 40),
                1,
                cv2.LINE_AA,
            )
        mask[ry0:ry1, rx0:rx1] = 3
        return kind

    if kind == "bottom_banner":
        # UB Heidelberg / institutional footer strip flush at bottom (or top)
        bh = int(h * rng.uniform(0.045, 0.085))
        at_top = rng.random() < 0.20
        y0, y1 = (0, bh) if at_top else (h - bh, h)
        tone = rng.randint(145, 195)
        canvas[y0:y1, :] = (tone, tone, tone)
        cv2.line(canvas, (0, y0 if not at_top else y1 - 1), (w, y0 if not at_top else y1 - 1), (20, 20, 20), 2)
        cv2.putText(
            canvas,
            "UNIVERSITAETS-BIBLIOTHEK  http://digi.archive.org/ms/0116",
            (int(w * 0.06), y0 + int(bh * 0.65)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.30,
            (25, 25, 25),
            1,
            cv2.LINE_AA,
        )
        mask[y0:y1, :] = 3
        return kind

    # side_colorbar: Kodak/X-Rite color checker patches along a border
    vertical = rng.random() < 0.65
    colors = [
        (45, 55, 145), (90, 130, 195), (155, 120, 85), (70, 110, 80),
        (170, 115, 145), (175, 170, 90), (45, 125, 210), (165, 90, 75),
        (240, 240, 240), (180, 180, 180), (110, 110, 110), (35, 35, 35),
    ]
    if vertical:
        bw = int(w * rng.uniform(0.045, 0.085))
        bh = int(h * rng.uniform(0.45, 0.78))
        bx0 = int(w * 0.01) if rng.random() < 0.5 else (w - bw - int(w * 0.01))
        by0 = int((h - bh) * rng.uniform(0.15, 0.85))
        canvas[by0 : by0 + bh, bx0 : bx0 + bw] = (30, 30, 30)
        ph = max(4, bh // len(colors))
        for idx, col in enumerate(colors):
            py0 = by0 + idx * ph + 2
            py1 = min(by0 + bh - 2, py0 + ph - 3)
            if py1 > py0:
                canvas[py0:py1, bx0 + 3 : bx0 + bw - 3] = col
        mask[by0 : by0 + bh, bx0 : bx0 + bw] = 3
    else:
        bh = int(h * rng.uniform(0.045, 0.085))
        bw = int(w * rng.uniform(0.45, 0.78))
        by0 = int(h * 0.015) if rng.random() < 0.5 else (h - bh - int(h * 0.015))
        bx0 = int((w - bw) * rng.uniform(0.15, 0.85))
        canvas[by0 : by0 + bh, bx0 : bx0 + bw] = (30, 30, 30)
        pw = max(4, bw // len(colors))
        for idx, col in enumerate(colors):
            px0 = bx0 + idx * pw + 2
            px1 = min(bx0 + bw - 2, px0 + pw - 3)
            if px1 > px0:
                canvas[by0 + 3 : by0 + bh - 3, px0:px1] = col
        mask[by0 : by0 + bh, bx0 : bx0 + bw] = 3
    return kind


def _apply_spine_shadow_and_curve(
    canvas: np.ndarray,
    mask: np.ndarray,
    spine_xs: np.ndarray,
    y0: int,
    y1: int,
    rng: random.Random,
    *,
    gutter_half_w: int = 5,
    shadow_width: int = 24,
    shadow_strength: float = 0.42,
) -> None:
    """Paint realistic optical binding-gutter shading along a straight or curved spine curve."""
    h, w = canvas.shape[:2]
    arr = canvas.astype(np.float32)
    for y in range(max(0, y0), min(h, y1)):
        sx = int(round(spine_xs[y]))
        x_lo = max(0, sx - shadow_width)
        x_hi = min(w, sx + shadow_width + 1)
        if x_hi <= x_lo:
            continue
        xs = np.arange(x_lo, x_hi, dtype=np.float32)
        d = np.abs(xs - sx)
        # Sharp dark valley at center + soft exponential falloff onto both adjacent pages
        atten = 1.0 - shadow_strength * np.exp(-((d / max(2.5, shadow_width * 0.32)) ** 1.4))
        arr[y, x_lo:x_hi, :] *= atten[:, None]
        # Crisp dark crease line right in the spine
        c0 = max(0, sx - 1)
        c1 = min(w, sx + 2)
        arr[y, c0:c1, :] *= rng.uniform(0.55, 0.80)
        # Mark Class 4 (spine_gutter) ribbon
        g0 = max(0, sx - gutter_half_w)
        g1 = min(w, sx + gutter_half_w + 1)
        valid = (mask[y, g0:g1] == 1) | (mask[y, g0:g1] == 2)
        mask[y, g0:g1][valid] = 4
    canvas[:] = np.clip(arr, 0, 255).astype(np.uint8)


def _apply_interior_fold_crease(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, rng: random.Random) -> None:
    """Add realistic paper fold crease INSIDE a single sheet (remains Class 1 primary_page!)."""
    arr = canvas.astype(np.float32)
    if rng.random() < 0.65:
        # Vertical fold line inside the letter
        fx = int(x0 + (x1 - x0) * rng.uniform(0.22, 0.78))
        fw = rng.randint(5, 13)
        strength = rng.uniform(0.10, 0.24)
        for dx in range(-fw, fw + 1):
            xx = fx + dx
            if x0 <= xx < x1:
                atten = 1.0 - strength * math.exp(-((abs(dx) / max(2.0, fw * 0.35)) ** 1.5))
                arr[y0:y1, xx, :] *= atten
    else:
        # Horizontal fold line
        fy = int(y0 + (y1 - y0) * rng.uniform(0.25, 0.75))
        fh = rng.randint(5, 12)
        strength = rng.uniform(0.10, 0.22)
        for dy in range(-fh, fh + 1):
            yy = fy + dy
            if y0 <= yy < y1:
                atten = 1.0 - strength * math.exp(-((abs(dy) / max(2.0, fh * 0.35)) ** 1.5))
                arr[yy, x0:x1, :] *= atten
    canvas[:] = np.clip(arr, 0, 255).astype(np.uint8)


def _apply_ruled_margin_and_notebook_lines(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rng: random.Random,
) -> None:
    """Draw medieval drypoint/ink margin rulings, modern lined notebook rules, or ledger columns.

    All of these sit INSIDE `primary_page` (Class 1) so the masker learns NEVER to mistake
    a vertical margin ruling, red notebook margin line, or ledger column divider for a book spine!
    """
    pw = x1 - x0
    ph = y1 - y0
    if pw < 60 or ph < 80:
        return

    # Keep squared_notebook out so it never collides with JTS 1x1 cm conservation graph paper mounts!
    style = rng.choice(["medieval_drypoint", "medieval_2col_ruled", "notebook_lined", "ledger_columns"])
    overlay = canvas.copy()

    if style in ("medieval_drypoint", "medieval_2col_ruled"):
        # Faint brown/gray parchment drypoint or plummet ruling lines (like St. Gallen & Cosmas!)
        col = (rng.randint(110, 155), rng.randint(120, 165), rng.randint(135, 180))
        alpha = rng.uniform(0.30, 0.65)
        lx = x0 + int(pw * rng.uniform(0.08, 0.20))
        rx = x0 + int(pw * rng.uniform(0.80, 0.92))
        ty = y0 + int(ph * rng.uniform(0.06, 0.14))
        by = y0 + int(ph * rng.uniform(0.84, 0.93))
        # Vertical outer/inner frame rulings (single or double)
        cv2.line(overlay, (lx, y0 + 2), (lx, y1 - 2), col, 1)
        if rng.random() < 0.55:
            cv2.line(overlay, (lx + rng.randint(3, 6), y0 + 2), (lx + rng.randint(3, 6), y1 - 2), col, 1)
        cv2.line(overlay, (rx, y0 + 2), (rx, y1 - 2), col, 1)
        if style == "medieval_2col_ruled":
            mx1 = x0 + int(pw * rng.uniform(0.46, 0.49))
            mx2 = mx1 + rng.randint(6, 14)
            cv2.line(overlay, (mx1, y0 + 2), (mx1, y1 - 2), col, 1)
            cv2.line(overlay, (mx2, y0 + 2), (mx2, y1 - 2), col, 1)
        # Horizontal text ruling lines
        step = rng.randint(9, 15)
        for hy in range(ty, by, step):
            cv2.line(overlay, (x0 + 2, hy), (x1 - 2, hy), col, 1)
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, dst=canvas)
        return

    if style == "notebook_lined":
        # Modern / 19th-20th c. ruled notebook: horizontal blue/gray lines + vertical red/pink margin!
        h_col = (rng.randint(175, 225), rng.randint(155, 195), rng.randint(135, 175))  # light blue/gray BGR
        m_col = (rng.randint(120, 170), rng.randint(115, 165), rng.randint(195, 235))  # soft red/pink margin BGR
        alpha = rng.uniform(0.35, 0.65)
        step = rng.randint(10, 17)
        top_y = y0 + int(ph * rng.uniform(0.06, 0.14))
        for hy in range(top_y, y1 - 6, step):
            cv2.line(overlay, (x0 + 2, hy), (x1 - 2, hy), h_col, 1)
        mx = x0 + int(pw * rng.uniform(0.10, 0.22))
        cv2.line(overlay, (mx, y0 + 2), (mx, y1 - 2), m_col, 1)
        if rng.random() < 0.35:
            cv2.line(overlay, (mx + 3, y0 + 2), (mx + 3, y1 - 2), m_col, 1)
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, dst=canvas)
        return

    if style == "ledger_columns":
        # Accounting ledger / school exercise sheet: left date column + right money columns (£/s/d)
        col = (rng.randint(115, 165), rng.randint(120, 165), rng.randint(145, 200))
        alpha = rng.uniform(0.35, 0.68)
        for frac in (rng.uniform(0.10, 0.18), rng.uniform(0.68, 0.76), rng.uniform(0.78, 0.84), rng.uniform(0.86, 0.92)):
            vx = x0 + int(pw * frac)
            cv2.line(overlay, (vx, y0 + 4), (vx, y1 - 4), col, 1)
        if rng.random() < 0.65:
            step = rng.randint(11, 17)
            for hy in range(y0 + int(ph * 0.10), y1 - 6, step):
                cv2.line(overlay, (x0 + 2, hy), (x1 - 2, hy), (170, 165, 160), 1)
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, dst=canvas)
        return

    # squared_notebook: subtle millimeter/5mm grid inside a notebook page + vertical red margin
    g_col = (rng.randint(175, 215), rng.randint(165, 200), rng.randint(155, 190))
    alpha = rng.uniform(0.28, 0.55)
    step = rng.randint(10, 16)
    for gx in range(x0 + step, x1 - 4, step):
        cv2.line(overlay, (gx, y0 + 2), (gx, y1 - 2), g_col, 1)
    for gy in range(y0 + step, y1 - 4, step):
        cv2.line(overlay, (x0 + 2, gy), (x1 - 2, gy), g_col, 1)
    if rng.random() < 0.60:
        mx = x0 + int(pw * rng.uniform(0.12, 0.22))
        cv2.line(overlay, (mx, y0 + 2), (mx, y1 - 2), (130, 130, 215), 1)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, dst=canvas)


def _make_spine_curve(h: int, base_x: float, rng: random.Random) -> np.ndarray:
    """Generate a straight, slightly slanted, or bowed codex spine x(y) profile."""
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    slope = rng.uniform(-10.0, 10.0) if rng.random() < 0.55 else 0.0
    bow = rng.uniform(-12.0, 12.0) if rng.random() < 0.45 else 0.0
    return base_x + slope * ys + bow * (1.0 - ys ** 2)


def _compose_sample(
    main_page: np.ndarray,
    bleed_page: np.ndarray,
    out_size: int,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Synthesize one pixel-exact (image, 5-class mask, scenario) training pair."""
    h = w = out_size
    mask = np.zeros((h, w), dtype=np.uint8)

    scenario = rng.choices(
        [
            "recto_left_bleed",
            "verso_right_bleed",
            "tight_bound_page_no_bleed",
            "double_spread_50_50",
            "single_sheet_mat",
            "single_sheet_folded",
            "tight_crop",
            "genizah_blue_fragment",
            "genizah_multi_fragment_grid",
            "genizah_graph_mount",
            "genizah_torn_bifolio_blue",
        ],
        weights=[0.18, 0.17, 0.11, 0.10, 0.07, 0.06, 0.03, 0.09, 0.07, 0.06, 0.06],
        k=1,
    )[0]

    # ----- GENIZAH & RAGGED MULTI-FRAGMENT CONSERVATION MOUNT SCENARIOS -----
    if scenario == "genizah_blue_fragment":
        canvas = _make_studio_backdrop(h, w, rng, np_rng, force_mode="cudl_blue")
        # Outer white zigzag Mylar stitch frame (50% of cases)
        if rng.random() < 0.70:
            m_pad = rng.randint(6, 16)
            _draw_zigzag_line(canvas, (m_pad, m_pad), (w - m_pad, m_pad))
            _draw_zigzag_line(canvas, (m_pad, h - m_pad), (w - m_pad, h - m_pad))
            _draw_zigzag_line(canvas, (m_pad, m_pad), (m_pad, h - m_pad))
            _draw_zigzag_line(canvas, (w - m_pad, m_pad), (w - m_pad, h - m_pad))

        # Optionally add an album guard-book blank page on right (like dent_med_pgp_19895!)
        has_guard_leaf = rng.random() < 0.25
        right_lim = int(w * 0.80) if has_guard_leaf else int(w * 0.94)
        # Either a ragged strip (top/mid), an L-shaped fragment, or a medium torn scrap
        shape_kind = rng.choice(["strip", "l_shape", "ragged_scrap"])
        if shape_kind == "strip":
            fx0 = int(w * rng.uniform(0.04, 0.10))
            fx1 = int(min(right_lim, w * rng.uniform(0.75, 0.94)))
            fy0 = int(h * rng.uniform(0.08, 0.35))
            fy1 = int(min(h * 0.90, fy0 + h * rng.uniform(0.22, 0.45)))
            fmask = _make_torn_polygon_mask(h, w, fx0, fy0, fx1, fy1, rng, add_holes=True, l_shape=False)
        elif shape_kind == "l_shape":
            fx0, fx1 = int(w * 0.06), int(min(right_lim, w * 0.92))
            fy0, fy1 = int(h * 0.06), int(h * 0.92)
            fmask = _make_torn_polygon_mask(h, w, fx0, fy0, fx1, fy1, rng, add_holes=True, l_shape=True)
        else:
            fx0 = int(w * rng.uniform(0.08, 0.22))
            fx1 = int(min(right_lim, w * rng.uniform(0.68, 0.90)))
            fy0 = int(h * rng.uniform(0.08, 0.22))
            fy1 = int(h * rng.uniform(0.68, 0.90))
            fmask = _make_torn_polygon_mask(h, w, fx0, fy0, fx1, fy1, rng, add_holes=True, l_shape=False)

        _paste_aged_fragment(canvas, mask, main_page, fmask, rng)

        if has_guard_leaf:
            gx = int(w * rng.uniform(0.82, 0.90))
            gy0, gy1 = int(h * 0.06), int(h * 0.92)
            canvas[gy0:gy1, gx:w] = (rng.randint(205, 228), rng.randint(220, 238), rng.randint(228, 244))
            mask[gy0:gy1, gx:w] = 2  # Blank guard-book leaf = facing_bleed (not the fragment!)
            cv2.line(canvas, (gx, gy0), (gx, gy1), (95, 95, 95), 2)
            mask[gy0:gy1, max(0, gx - 3) : min(w, gx + 4)] = 4

        if rng.random() < 0.85:
            _draw_cudl_yellow_tag(canvas, mask, rng)
        return canvas, mask, scenario

    if scenario == "genizah_multi_fragment_grid":
        # Multi-fragment conservation mount (2x2 up to 5x5 ragged scraps in stitched Mylar pockets!)
        canvas = _make_studio_backdrop(h, w, rng, np_rng, force_mode="cudl_blue")
        n_rows = rng.randint(2, 5)
        n_cols = rng.randint(2, 5)
        pad = rng.randint(6, 12)
        ys_grid = [int(round(pad + (h - 2 * pad) * r / float(n_rows))) for r in range(n_rows + 1)]
        xs_grid = [int(round(pad + (w - 2 * pad) * c / float(n_cols))) for c in range(n_cols + 1)]

        for r_i in range(n_rows):
            for c_i in range(n_cols):
                # Leave bottom-right cell empty for yellow CUDL scale tag
                if r_i == n_rows - 1 and c_i == n_cols - 1 and rng.random() < 0.85:
                    continue
                if rng.random() < 0.08:
                    continue
                cx0, cx1 = xs_grid[c_i] + 5, xs_grid[c_i + 1] - 5
                cy0, cy1 = ys_grid[r_i] + 5, ys_grid[r_i + 1] - 5
                if (cx1 - cx0) < 18 or (cy1 - cy0) < 18:
                    continue
                # Slight random shrink inside each pocket
                iw = max(14, int((cx1 - cx0) * rng.uniform(0.62, 0.92)))
                ih = max(14, int((cy1 - cy0) * rng.uniform(0.58, 0.92)))
                fx0 = cx0 + rng.randint(0, max(0, (cx1 - cx0) - iw))
                fy0 = cy0 + rng.randint(0, max(0, (cy1 - cy0) - ih))
                fmask = _make_torn_polygon_mask(h, w, fx0, fy0, fx0 + iw, fy0 + ih, rng, add_holes=False, l_shape=(rng.random() < 0.25))
                src = main_page if ((r_i + c_i) % 2 == 0) else bleed_page
                _paste_aged_fragment(canvas, mask, src, fmask, rng)

        # Draw white zigzag Mylar stitch grid over the blue mat
        for gy in ys_grid:
            _draw_zigzag_line(canvas, (pad, gy), (w - pad, gy), amp=2, period=7)
        for gx in xs_grid:
            _draw_zigzag_line(canvas, (gx, pad), (gx, h - pad), amp=2, period=7)

        if rng.random() < 0.90:
            _draw_cudl_yellow_tag(canvas, mask, rng)
        return canvas, mask, scenario

    if scenario == "genizah_graph_mount":
        # JTS / FGP white 1x1 cm graph paper + black shelfmark binding strip + ragged fragment(s)
        canvas = _make_studio_backdrop(h, w, rng, np_rng, force_mode="jts_graph")
        strip_right = rng.random() < 0.75
        sw_bar = int(w * rng.uniform(0.16, 0.25))
        by0 = int(h * rng.uniform(0.12, 0.22))
        by1 = int(h * rng.uniform(0.88, 0.95))
        if strip_right:
            bx0, bx1 = w - sw_bar, w
            area_x0, area_x1 = int(w * 0.08), bx0 - int(w * 0.04)
        else:
            bx0, bx1 = 0, sw_bar
            area_x0, area_x1 = bx1 + int(w * 0.04), int(w * 0.92)

        # Draw black cloth binding strip with white vertical shelfmark (Class 3 archive_artifact)
        canvas[by0:by1, bx0:bx1] = (rng.randint(18, 35), rng.randint(18, 35), rng.randint(18, 35))
        cv2.putText(canvas, "ENA", (bx0 + 12, by0 + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, "NS 41", (bx0 + 10, by0 + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 235, 235), 1, cv2.LINE_AA)
        mask[by0:by1, bx0:bx1] = 3

        # Bottom archive watermark text bar (Class 3)
        cv2.putText(canvas, "Each square = 1 X 1 cm   FGP / JTS", (12, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (125, 125, 125), 1, cv2.LINE_AA)
        mask[h - 18 : h, :] = 3

        # Place 1-3 irregular torn parchment fragments inside the graph area
        n_frags = rng.choices([1, 2, 3], weights=[0.55, 0.30, 0.15], k=1)[0]
        for fi in range(n_frags):
            fw = int((area_x1 - area_x0) * rng.uniform(0.42, 0.82))
            fh = int((by1 - by0) * rng.uniform(0.32, 0.72))
            fx0 = area_x0 + rng.randint(0, max(1, (area_x1 - area_x0) - fw))
            fy0 = by0 + rng.randint(0, max(1, (by1 - by0) - fh))
            fmask = _make_torn_polygon_mask(h, w, fx0, fy0, fx0 + fw, fy0 + fh, rng, add_holes=True, l_shape=(fi == 0))
            _paste_aged_fragment(canvas, mask, main_page if fi % 2 == 0 else bleed_page, fmask, rng)
        return canvas, mask, scenario

    if scenario == "genizah_torn_bifolio_blue":
        # Torn, hole-riddled dual-page Genizah bifolio on CUDL blue mat (like 19736 & 20360!)
        canvas = _make_studio_backdrop(h, w, rng, np_rng, force_mode="cudl_blue")
        m_pad = rng.randint(6, 14)
        _draw_zigzag_line(canvas, (m_pad, m_pad), (w - m_pad, m_pad))
        _draw_zigzag_line(canvas, (m_pad, h - m_pad), (w - m_pad, h - m_pad))
        _draw_zigzag_line(canvas, (m_pad, m_pad), (m_pad, h - m_pad))
        _draw_zigzag_line(canvas, (w - m_pad, m_pad), (w - m_pad, h - m_pad))

        fx0, fx1 = int(w * rng.uniform(0.05, 0.10)), int(w * rng.uniform(0.90, 0.96))
        fy0, fy1 = int(h * rng.uniform(0.04, 0.10)), int(h * rng.uniform(0.84, 0.93))
        fmask = _make_torn_polygon_mask(h, w, fx0, fy0, fx1, fy1, rng, add_holes=True, l_shape=(rng.random() < 0.25))
        _paste_aged_fragment(canvas, mask, main_page, fmask, rng)
        # Central spine fold down the middle of the torn bifolio (Class 4)
        spine_xs = _make_spine_curve(h, w * rng.uniform(0.46, 0.54), rng)
        _apply_spine_shadow_and_curve(canvas, mask, spine_xs, fy0, fy1, rng, gutter_half_w=4, shadow_width=16, shadow_strength=0.30)
        if rng.random() < 0.90:
            _draw_cudl_yellow_tag(canvas, mask, rng)
        return canvas, mask, scenario

    # ----- STANDARD BOUND CODEX & SINGLE-SHEET SCENARIOS -----
    canvas = _make_studio_backdrop(h, w, rng, np_rng)

    # Optionally reserve top space for TNA-style ruler or bottom space for library banner
    add_ruler = rng.random() < (0.65 if scenario in ("recto_left_bleed", "verso_right_bleed", "single_sheet_mat", "single_sheet_folded") else 0.35)
    ruler_kind = None
    top_pad_min = 0.03
    bot_pad_min = 0.03
    if add_ruler:
        ruler_kind = rng.choice(["tna_top_ruler", "tna_top_ruler", "bottom_banner", "side_colorbar", "bottom_ruler"])
        if ruler_kind == "tna_top_ruler":
            top_pad_min = rng.uniform(0.11, 0.17)
        elif ruler_kind in ("bottom_banner", "bottom_ruler"):
            bot_pad_min = rng.uniform(0.08, 0.13)

    if scenario == "tight_bound_page_no_bleed":
        # CRITICAL HARD NEGATIVE (prevents shortcut bias on St. Gallen / tightly-cropped bound codices!):
        # Paper extends ALL the way to x=0 (recto) or x=W (verso), dark studio velvet sits on the opposite
        # side, soft binding curvature shadows the inner 0..4% edge, AND a medieval drypoint or notebook
        # vertical margin line sits at x=0.08..0.20 — yet 100% of the sheet is primary_page (ZERO bleed!).
        py0 = int(h * rng.uniform(top_pad_min, top_pad_min + 0.05))
        py1 = int(h * (1.0 - rng.uniform(bot_pad_min, bot_pad_min + 0.06)))
        ph = max(64, py1 - py0)
        is_left_flush = rng.random() < 0.50
        if is_left_flush:
            px0, px1 = 0, int(w * rng.uniform(0.84, 0.96))
        else:
            px0, px1 = int(w * rng.uniform(0.04, 0.16)), w
        pw = max(64, px1 - px0)
        sheet = cv2.resize(main_page, (pw, ph))
        if rng.random() < 0.75:
            _apply_ruled_margin_and_notebook_lines(sheet, 0, 0, pw, ph, rng)
        # Subtle binding-edge curvature shadow right along the flush border (NOT a facing page!)
        arr_s = sheet.astype(np.float32)
        shad_w = rng.randint(10, 26)
        strength = rng.uniform(0.10, 0.28)
        for dx in range(min(shad_w, pw)):
            atten = 1.0 - strength * math.exp(-((dx / max(2.0, shad_w * 0.35)) ** 1.3))
            col_i = dx if is_left_flush else (pw - 1 - dx)
            arr_s[:, col_i, :] *= atten
        canvas[py0:py1, px0:px1] = np.clip(arr_s, 0, 255).astype(np.uint8)
        mask[py0:py1, px0:px1] = 1

    elif scenario in ("recto_left_bleed", "verso_right_bleed"):
        py0 = int(h * rng.uniform(top_pad_min, top_pad_min + 0.05))
        py1 = int(h * (1.0 - rng.uniform(bot_pad_min, bot_pad_min + 0.06)))
        ph = max(64, py1 - py0)

        if scenario == "recto_left_bleed":
            # Include both narrow codex bleeds (4.5%-10%, like UB Graz Ms 1244!) and wide booklet bleeds (11%-27%, like TNA!)
            spine_base = w * (rng.uniform(0.045, 0.10) if rng.random() < 0.30 else rng.uniform(0.11, 0.27))
            px1 = int(w * rng.uniform(0.87, 0.96))
            spine_xs = _make_spine_curve(h, spine_base, rng)
            bleed_crop = cv2.resize(bleed_page[:, -max(32, bleed_page.shape[1] // 3) :], (max(16, int(spine_base + 22)), ph))
            main_w = max(32, px1 - int(max(0, spine_base - 22)))
            main_crop = cv2.resize(main_page, (main_w, ph))
            if rng.random() < 0.45:
                _apply_ruled_margin_and_notebook_lines(main_crop, 0, 0, main_w, ph, rng)
            # Composite pixel-by-pixel along the (possibly curved) spine
            for y in range(py0, py1):
                sx = int(np.clip(round(spine_xs[y]), 8, w - 30))
                # Bleed on [0, sx)
                bw_now = min(sx, bleed_crop.shape[1])
                if bw_now > 0:
                    canvas[y, sx - bw_now : sx] = bleed_crop[y - py0, bleed_crop.shape[1] - bw_now :]
                    mask[y, 0:sx] = 2
                    if sx > bw_now:
                        canvas[y, 0 : sx - bw_now] = bleed_crop[y - py0, 0]
                # Primary page on [sx, px1)
                mw_now = min(px1 - sx, main_crop.shape[1])
                if mw_now > 0:
                    canvas[y, sx : sx + mw_now] = main_crop[y - py0, :mw_now]
                    mask[y, sx : sx + mw_now] = 1
        else:
            spine_base = w * (rng.uniform(0.90, 0.955) if rng.random() < 0.30 else rng.uniform(0.73, 0.89))
            px0 = int(w * rng.uniform(0.04, 0.13))
            spine_xs = _make_spine_curve(h, spine_base, rng)
            bleed_crop = cv2.resize(bleed_page[:, : max(32, bleed_page.shape[1] // 3)], (max(16, int(w - spine_base + 22)), ph))
            main_w = max(32, int(min(w, spine_base + 22)) - px0)
            main_crop = cv2.resize(main_page, (main_w, ph))
            if rng.random() < 0.45:
                _apply_ruled_margin_and_notebook_lines(main_crop, 0, 0, main_w, ph, rng)
            for y in range(py0, py1):
                sx = int(np.clip(round(spine_xs[y]), 30, w - 8))
                mw_now = min(sx - px0, main_crop.shape[1])
                if mw_now > 0:
                    canvas[y, px0 : px0 + mw_now] = main_crop[y - py0, :mw_now]
                    mask[y, px0 : px0 + mw_now] = 1
                bw_now = min(w - sx, bleed_crop.shape[1])
                if bw_now > 0:
                    canvas[y, sx : sx + bw_now] = bleed_crop[y - py0, :bw_now]
                    mask[y, sx:w] = 2
                    if sx + bw_now < w:
                        canvas[y, sx + bw_now : w] = bleed_crop[y - py0, -1]

        _apply_spine_shadow_and_curve(
            canvas,
            mask,
            spine_xs,
            py0,
            py1,
            rng,
            gutter_half_w=rng.randint(3, 6),
            shadow_width=rng.randint(14, 30),
            shadow_strength=rng.uniform(0.24, 0.52),
        )

    elif scenario == "double_spread_50_50":
        py0 = int(h * rng.uniform(top_pad_min, top_pad_min + 0.06))
        py1 = int(h * (1.0 - rng.uniform(bot_pad_min, bot_pad_min + 0.06)))
        px0 = int(w * rng.uniform(0.03, 0.09))
        px1 = int(w * rng.uniform(0.91, 0.97))
        ph = max(64, py1 - py0)
        spine_base = w * rng.uniform(0.45, 0.55)
        spine_xs = _make_spine_curve(h, spine_base, rng)
        left_crop = cv2.resize(bleed_page, (max(32, int(spine_base - px0 + 18)), ph))
        right_crop = cv2.resize(main_page, (max(32, int(px1 - spine_base + 18)), ph))
        if rng.random() < 0.35:
            _apply_ruled_margin_and_notebook_lines(left_crop, 0, 0, left_crop.shape[1], ph, rng)
            _apply_ruled_margin_and_notebook_lines(right_crop, 0, 0, right_crop.shape[1], ph, rng)
        for y in range(py0, py1):
            sx = int(np.clip(round(spine_xs[y]), px0 + 25, px1 - 25))
            lw = min(sx - px0, left_crop.shape[1])
            rw = min(px1 - sx, right_crop.shape[1])
            if lw > 0:
                canvas[y, px0 : px0 + lw] = left_crop[y - py0, :lw]
                mask[y, px0 : px0 + lw] = 1
            if rw > 0:
                canvas[y, sx : sx + rw] = right_crop[y - py0, :rw]
                mask[y, sx : sx + rw] = 1
        _apply_spine_shadow_and_curve(
            canvas,
            mask,
            spine_xs,
            py0,
            py1,
            rng,
            gutter_half_w=rng.randint(4, 7),
            shadow_width=rng.randint(14, 28),
            shadow_strength=rng.uniform(0.22, 0.48),
        )

    elif scenario in ("single_sheet_mat", "single_sheet_folded"):
        py0 = int(h * rng.uniform(top_pad_min, top_pad_min + 0.08))
        py1 = int(h * (1.0 - rng.uniform(bot_pad_min, bot_pad_min + 0.08)))
        px0 = int(w * rng.uniform(0.05, 0.16))
        px1 = int(w * rng.uniform(0.84, 0.95))
        ph, pw = max(64, py1 - py0), max(64, px1 - px0)
        sheet = cv2.resize(main_page, (pw, ph))
        if rng.random() < 0.60:
            _apply_ruled_margin_and_notebook_lines(sheet, 0, 0, pw, ph, rng)
        canvas[py0:py1, px0:px1] = sheet
        mask[py0:py1, px0:px1] = 1
        if scenario == "single_sheet_folded":
            _apply_interior_fold_crease(canvas, px0, py0, px1, py1, rng)
            if rng.random() < 0.45:
                _apply_interior_fold_crease(canvas, px0, py0, px1, py1, rng)

    else:  # tight_crop
        sheet = cv2.resize(main_page, (w, h))
        if rng.random() < 0.70:
            _apply_ruled_margin_and_notebook_lines(sheet, 0, 0, w, h, rng)
        canvas[:] = sheet
        mask[:] = 1
        if rng.random() < 0.4:
            _apply_interior_fold_crease(canvas, 0, 0, w, h, rng)

    # Slight realistic rotation / perspective jitter (keeps mask aligned!)
    if rng.random() < 0.45 and scenario != "tight_crop":
        ang = rng.uniform(-3.0, 3.0)
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
        canvas = cv2.warpAffine(canvas, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)

    # Overlay studio ruler / library banner / color-checker AFTER geometry warp (rulers sit flat!)
    if add_ruler and ruler_kind is not None:
        _draw_archival_ruler_or_banner(canvas, mask, rng, force_kind=ruler_kind)

    # Mild photometric brightness/contrast/color-temp jitter
    if rng.random() < 0.65:
        alpha = rng.uniform(0.86, 1.14)
        beta = rng.uniform(-12.0, 12.0)
        canvas = np.clip(canvas.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    return canvas, mask, scenario


def _auto_mask_real_ludwig(bgr: np.ndarray, out_size: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Create high-precision ground-truth mask for a real UB Heidelberg Ludwig V. (PDM 1.0) scan."""
    h, w = bgr.shape[:2]
    if h < 400 or w < 300:
        return None
    img = cv2.resize(bgr, (out_size, out_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = np.zeros((out_size, out_size), dtype=np.uint8)

    # 1. Exact UB Heidelberg institutional footer banner (bottom ~5.5%)
    ban_y = int(round(out_size * 0.943))
    # Refine banner top edge by looking for the crisp horizontal black separator line in [0.92..0.96]
    row_means = gray[int(out_size * 0.91) : int(out_size * 0.97), :].mean(axis=1)
    if row_means.size > 0:
        ban_y = int(out_size * 0.91) + int(np.argmin(row_means))
    mask[ban_y:, :] = 3

    # 2. Paper region above banner
    body = gray[:ban_y, :]
    paper = (body > 60).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, k)
    paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, k)
    mask[:ban_y, :][paper > 0] = 1

    # 3. Detect facing-page bleed across spine (left x in [0.05..0.22] or right x in [0.78..0.95])
    crop = body[int(0.15 * ban_y) : int(0.85 * ban_y), :].astype(np.float32)
    main_med = float(np.median(crop[:, int(0.35 * out_size) : int(0.65 * out_size)]))
    col_med = np.median(crop, axis=0)
    ks = max(9, int(0.05 * out_size) | 1)
    bg = cv2.blur(col_med.reshape(1, -1), (ks, 1)).ravel()
    dip = bg - col_med

    for side in ("left", "right"):
        if side == "left":
            edge_med = float(np.median(crop[:, : int(0.05 * out_size)]))
            lo, hi = int(0.06 * out_size), int(0.24 * out_size)
        else:
            edge_med = float(np.median(crop[:, int(0.95 * out_size) :]))
            lo, hi = int(0.76 * out_size), int(0.94 * out_size)
        if edge_med < 0.50 * main_med:
            continue
        bi = lo + int(np.argmax(dip[lo:hi]))
        if float(dip[bi]) >= 8.0:
            if side == "left":
                mask[:ban_y, :bi][mask[:ban_y, :bi] == 1] = 2
            else:
                mask[:ban_y, bi:][mask[:ban_y, bi:] == 1] = 2
            g0, g1 = max(0, bi - 4), min(out_size, bi + 5)
            mask[:ban_y, g0:g1][(mask[:ban_y, g0:g1] == 1) | (mask[:ban_y, g0:g1] == 2)] = 4
            break

    return img, mask


def _auto_mask_real_wellcome_spread(bgr: np.ndarray, out_size: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Create high-precision mask for a real Wellcome CC-BY-4.0 double-page spread."""
    h, w = bgr.shape[:2]
    if h < 400 or w < 500 or (w / float(h)) < 1.15:
        return None
    img = cv2.resize(bgr, (out_size, out_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = np.zeros((out_size, out_size), dtype=np.uint8)
    paper = (gray > 55).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, k)
    paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, k)
    mask[paper > 0] = 1
    # Locate central spine gutter in [0.43, 0.57]
    crop = gray[int(0.15 * out_size) : int(0.85 * out_size), :].astype(np.float32)
    col_med = np.median(crop, axis=0)
    lo, hi = int(0.43 * out_size), int(0.57 * out_size)
    bi = lo + int(np.argmin(col_med[lo:hi]))
    g0, g1 = max(0, bi - 4), min(out_size, bi + 5)
    mask[:, g0:g1][mask[:, g0:g1] == 1] = 4
    return img, mask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/ft_page_masker_v1")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--n-train-synth", type=int, default=1200)
    ap.add_argument("--n-train-real", type=int, default=260)
    ap.add_argument("--n-val-synth", type=int, default=160)
    ap.add_argument("--n-val-real", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    for sp in ("train", "val"):
        (out_dir / sp / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / sp / "masks").mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)

    # Strictly disjoint volume-level train vs. val pools (ZERO leakage, 100% PDM 1.0 / CC-BY-4.0!)
    ludwig_root = ROOT / "data/corpora_htr/ludwig_v_medizin_cpg261_272"
    bav_root = ROOT / "data/scans/bavarikon_rural_courts"
    well_train_root = ROOT / "data/scans/wellcome_ms_arabic_426"
    well_val_root = ROOT / "data/scans/wellcome_ms_arabic_9"

    train_ludwig = [
        p for vol in sorted(ludwig_root.iterdir())
        if vol.is_dir() and vol.name != "cpg272"
        for p in (vol / "images").glob("*.jpg")
    ]
    val_ludwig = list((ludwig_root / "cpg272" / "images").glob("*.jpg"))

    train_bav = [
        p for d in sorted(bav_root.iterdir())
        if d.is_dir() and "brandstetten" not in d.name.lower()
        for p in d.glob("*.jpg")
    ]
    val_bav = [
        p for d in sorted(bav_root.iterdir())
        if d.is_dir() and "brandstetten" in d.name.lower()
        for p in d.glob("*.jpg")
    ]

    train_well = list(well_train_root.glob("*.jpg")) if well_train_root.exists() else []
    val_well = list(well_val_root.glob("*.jpg")) if well_val_root.exists() else []

    print(
        f"[POOLS] train: ludwig={len(train_ludwig)} bav={len(train_bav)} well={len(train_well)} | "
        f"val: ludwig={len(val_ludwig)} bav={len(val_bav)} well={len(val_well)}",
        flush=True,
    )

    # Preload a diverse pool of clean interior pages into RAM (~180 train, ~60 val) for ultra-fast compositing
    def _load_clean_pool(lud: list[Path], bav: list[Path], n_lud: int, n_bav: int) -> list[np.ndarray]:
        pool: list[np.ndarray] = []
        for p in rng.sample(lud, min(n_lud, len(lud))):
            im = _read_bgr(p)
            if im is not None:
                c = _extract_clean_paper_interior(im, source_tag="ludwig")
                pool.append(cv2.resize(c, (420, 560), interpolation=cv2.INTER_AREA))
        for p in rng.sample(bav, min(n_bav, len(bav))):
            im = _read_bgr(p)
            if im is not None:
                c = _extract_clean_paper_interior(im, source_tag="bavarikon")
                pool.append(cv2.resize(c, (420, 560), interpolation=cv2.INTER_AREA))
        return pool

    print("[LOAD] Caching clean PDM 1.0 manuscript sheets...", flush=True)
    train_sheets = _load_clean_pool(train_ludwig, train_bav, 120, 80)
    val_sheets = _load_clean_pool(val_ludwig, val_bav, 40, 30)
    print(f"[LOAD] Cached train_sheets={len(train_sheets)}, val_sheets={len(val_sheets)}", flush=True)

    meta: dict[str, Any] = {
        "class_names": CLASS_NAMES,
        "image_size": args.size,
        "license_provenance": "100% PDM 1.0 (UB Heidelberg cpg 261-272, Bavarikon/MDZ) + CC-BY-4.0 (Wellcome Arabic MSS). ZERO TNA Prize Papers in train/val.",
        "splits": {},
    }

    for split_name, sheets, n_synth, n_real, lud_paths, well_paths in (
        ("train", train_sheets, args.n_train_synth, args.n_train_real, train_ludwig, train_well),
        ("val", val_sheets, args.n_val_synth, args.n_val_real, val_ludwig, val_well),
    ):
        img_dir = out_dir / split_name / "images"
        msk_dir = out_dir / split_name / "masks"
        counts: dict[str, int] = {}
        idx = 0

        # Stream A: Pixel-exact procedural archival studio composites from real PDM 1.0 pages
        for _ in range(n_synth):
            p1 = rng.choice(sheets)
            p2 = rng.choice(sheets)
            im, mk, scen = _compose_sample(p1, p2, args.size, rng, np_rng)
            stem = f"{split_name}_{idx:05d}_{scen}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            cv2.imwrite(str(msk_dir / f"{stem}.png"), mk)
            counts[scen] = counts.get(scen, 0) + 1
            idx += 1

        # Stream B: Real uncomposited PDM 1.0 (UB Heidelberg) + CC-BY-4.0 (Wellcome spreads)
        n_real_well = min(len(well_paths), max(10, n_real // 3))
        n_real_lud = max(0, n_real - n_real_well)

        for p in rng.sample(lud_paths, min(n_real_lud, len(lud_paths))):
            raw = _read_bgr(p)
            if raw is None:
                continue
            pair = _auto_mask_real_ludwig(raw, args.size)
            if pair is None:
                continue
            im, mk = pair
            stem = f"{split_name}_{idx:05d}_real_ludwig"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            cv2.imwrite(str(msk_dir / f"{stem}.png"), mk)
            counts["real_ludwig"] = counts.get("real_ludwig", 0) + 1
            idx += 1

        for p in rng.sample(well_paths, min(n_real_well, len(well_paths))):
            raw = _read_bgr(p)
            if raw is None:
                continue
            pair = _auto_mask_real_wellcome_spread(raw, args.size)
            if pair is None:
                continue
            im, mk = pair
            stem = f"{split_name}_{idx:05d}_real_wellcome"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            cv2.imwrite(str(msk_dir / f"{stem}.png"), mk)
            counts["real_wellcome"] = counts.get("real_wellcome", 0) + 1
            idx += 1

        meta["splits"][split_name] = {"total": idx, "scenarios": counts}
        print(f"[{split_name.upper()}] Wrote {idx} pairs -> {counts}", flush=True)

    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nDONE -> {out_dir / 'dataset_meta.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
