"""Physically Grounded Archival Manuscript Quirks & Folio Edge Realism (Apache-2.0).

Clean-room procedural operators modeling real-world historical codex & archival document artifacts
without altering ground-truth line coordinates (100% PAGE-XML coordinate-preserving):

  1. `apply_irregular_folio_edges`: Deckled, worn, or gently torn leaf outline over a museum cradle /
     scanner bed with fibrous paper-ply rim, soft cast shadow, corner chipping, and outer-edge thumbing dirt
     (strictly outside GT text polygons so text is never clipped).
  2. `apply_subtle_water_and_dirt_stains`: Translucent multi-lobe damp water tide-line rings (with
     darker mineral-dried capillary rims) and gentle archival edge dirt / foxing speckles.
  3. `apply_ink_droplets`: Quill-nib flick micro-droplets, capillary coffee-ring iron-gall blots, and
     directional micro-satellite splatters in Beer-Lambert optical density space.
  4. `apply_wet_ink_smear`: End-of-line wet-ink scribe cuff/hand smear (LTR right-end or RTL left-end),
     extracting actual ink optical density from the final wet strokes of a line and advecting it along
     an exponentially decaying, striated directional smudge while slightly thinning the source wet stroke.
  5. `apply_cat_paw_print`: Anatomically authentic 4-toe + trilobed metacarpal feline paw print
     (the classic 15c Dubrovnik / Deventer monastery-cat manuscript artifact!) with optional multi-step
     walking trail and physical per-step ink depletion (~55% transfer decay).
  6. `apply_corner_ink_bleed`: Multi-step Cellular Automaton capillary ink pooling at concave corners,
     stroke intersections, acute vertices, and tight loops (pixels with `>= min_neighbors` inked neighbors
     wick pigment into anisotropic paper fibers while straight stroke edges stay crisp).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np

from rediscover.ocr.synthetic.noise import fbm2d, smooth_noise_1d


def _extract_line_bboxes(lines: Sequence[Any] | None, w: int, h: int) -> list[tuple[int, int, int, int]]:
    """Normalize line dicts / PackedLineGT / bbox tuples into clamped `(x0, y0, x1, y1)` tuples."""
    boxes: list[tuple[int, int, int, int]] = []
    if not lines:
        return boxes
    for ln in lines:
        if isinstance(ln, dict):
            if "polygon" in ln and ln["polygon"]:
                pts = ln["polygon"]
                xs = [int(p[0]) for p in pts]
                ys = [int(p[1]) for p in pts]
                bx0, by0, bx1, by1 = min(xs), min(ys), max(xs), max(ys)
            elif "bbox" in ln and len(ln["bbox"]) == 4:
                bx0, by0, bx1, by1 = (int(v) for v in ln["bbox"])
            else:
                continue
        elif hasattr(ln, "bbox") and len(ln.bbox) == 4:
            bx0, by0, bx1, by1 = (int(v) for v in ln.bbox)
        elif isinstance(ln, (tuple, list)) and len(ln) == 4:
            bx0, by0, bx1, by1 = (int(v) for v in ln)
        else:
            continue
        bx0, by0 = max(0, bx0), max(0, by0)
        bx1, by1 = min(w - 1, bx1), min(h - 1, by1)
        if bx1 - bx0 >= 12 and by1 - by0 >= 8:
            boxes.append((bx0, by0, bx1, by1))
    return boxes


def _blend_beer_lambert(
    canvas_bgr: np.ndarray,
    alpha_map: np.ndarray,
    pigment_bgr: tuple[float, float, float],
    *,
    max_alpha: float = 0.94,
) -> np.ndarray:
    """Physically blend a pigment optical-density map onto paper/parchment without flat-paint clipping."""
    a = np.clip(alpha_map.astype(np.float32), 0.0, max_alpha)
    # Transmittance T = exp(-k * a) blended with pigment reflectance
    pig = np.array(pigment_bgr, dtype=np.float32).reshape(1, 1, 3)
    base = canvas_bgr.astype(np.float32)
    # Multiplicative darkening + subtle additive pigment tint (preserves paper grain underneath!)
    pig_norm = np.clip(pig / 255.0, 0.04, 0.95)
    # Optical density per channel
    od = -np.log(pig_norm) * a[:, :, None] * 1.15
    trans = np.exp(-od)
    blended = base * trans * (1.0 - 0.18 * a[:, :, None]) + pig * (0.18 * a[:, :, None])
    return np.clip(blended, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Irregular Deckled / Torn Folio Edges + Museum Cradle + Edge Thumbing Dirt
# ---------------------------------------------------------------------------


def apply_irregular_folio_edges(
    img_bgr: np.ndarray,
    *,
    lines: Sequence[Any] | None = None,
    margin_inset_px: tuple[int, int] = (14, 34),
    raggedness_px: float = 11.0,
    corner_chip_prob: float = 0.65,
    bg_style: str = "auto",  # "auto" | "dark_velvet" | "museum_slate" | "warm_wood" | "neutral_charcoal"
    add_edge_dirt: bool = True,
    dirt_strength: float = 0.45,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Carve an irregular deckled/worn folio silhouette strictly outside GT text bounds.

    Preserves exact `(H, W)` image dimensions and line coordinates — zero PAGE-XML remapping needed!
    Adds a realistic museum cradle background, soft cast shadow, bright fibrous deckle rim, and
    centuries of outer-margin thumbing/handling dirt.
    """
    h, w = img_bgr.shape[:2]
    rng = np.random.default_rng(int(seed))
    boxes = _extract_line_bboxes(lines, w, h)

    # Compute safe outer text envelope so irregular edges NEVER clip GT text!
    pad_safe = 10
    if boxes:
        tx0 = max(6, min(b[0] for b in boxes) - pad_safe)
        ty0 = max(6, min(b[1] for b in boxes) - pad_safe)
        tx1 = min(w - 7, max(b[2] for b in boxes) + pad_safe)
        ty1 = min(h - 7, max(b[3] for b in boxes) + pad_safe)
    else:
        tx0, ty0 = int(w * 0.08), int(h * 0.06)
        tx1, ty1 = int(w * 0.92), int(h * 0.94)

    lo_in, hi_in = margin_inset_px
    base_left = min(max(4, int(rng.integers(lo_in, hi_in + 1))), max(4, tx0 - 4))
    base_right = min(max(4, int(rng.integers(lo_in, hi_in + 1))), max(4, (w - 1 - tx1) - 4))
    base_top = min(max(4, int(rng.integers(lo_in, hi_in + 1))), max(4, ty0 - 4))
    base_bot = min(max(4, int(rng.integers(lo_in, hi_in + 1))), max(4, (h - 1 - ty1) - 4))

    def _edge_curve(n_pts: int, base_off: float, max_off: float, amp: float) -> np.ndarray:
        # Multi-scale deckle: broad organic warp + medium ragged tear + fine paper-fiber roughness
        coarse = smooth_noise_1d(n_pts, rng, n_waves=(1.0, 3.5), n_terms=4) * (amp * 0.65)
        med = smooth_noise_1d(n_pts, rng, n_waves=(6.0, 16.0), n_terms=5) * (amp * 0.40)
        fine = smooth_noise_1d(n_pts, rng, n_waves=(24.0, 65.0), n_terms=5) * (amp * 0.18)
        curve = base_off + coarse + med + fine
        # Optional 1-2 shallow marginal nicks / small edge tears
        if rng.random() < 0.70 and max_off > base_off + 6:
            n_nicks = int(rng.integers(1, 3))
            xs_idx = np.arange(n_pts, dtype=np.float32)
            for _ in range(n_nicks):
                center = float(rng.uniform(0.12 * n_pts, 0.88 * n_pts))
                width_n = float(rng.uniform(max(8.0, 0.015 * n_pts), max(18.0, 0.065 * n_pts)))
                depth = float(rng.uniform(4.0, min(26.0, max(5.0, max_off - base_off))))
                curve += depth * np.exp(-0.5 * ((xs_idx - center) / width_n) ** 2)
        return np.clip(curve, 2.0, max(2.0, float(max_off)))

    top_y = _edge_curve(w, base_top, max(4, ty0 - 3), raggedness_px)
    bot_y = h - 1 - _edge_curve(w, base_bot, max(4, (h - 1 - ty1) - 3), raggedness_px)
    left_x = _edge_curve(h, base_left, max(4, tx0 - 3), raggedness_px)
    right_x = w - 1 - _edge_curve(h, base_right, max(4, (w - 1 - tx1) - 3), raggedness_px)

    yy, xx = np.mgrid[0:h, 0:w]
    leaf = (
        (yy >= top_y[None, :])
        & (yy <= bot_y[None, :])
        & (xx >= left_x[:, None])
        & (xx <= right_x[:, None])
    )

    # Optional worn/chipped corners (classic dog-eared or nibbled archival corners!)
    chipped_corners: list[str] = []
    corner_specs = [
        ("top_left", 0, 0, tx0, ty0),
        ("top_right", w - 1, 0, w - 1 - tx1, ty0),
        ("bot_left", 0, h - 1, tx0, h - 1 - ty1),
        ("bot_right", w - 1, h - 1, w - 1 - tx1, h - 1 - ty1),
    ]
    for cname, cx, cy, max_dx, max_dy in corner_specs:
        if rng.random() < corner_chip_prob and max_dx >= 18 and max_dy >= 18:
            rx = float(rng.uniform(14.0, min(68.0, max_dx * 0.92)))
            ry = float(rng.uniform(14.0, min(72.0, max_dy * 0.92)))
            # Diagonal-curved chipped corner with ragged boundary
            nx = np.abs(xx - cx) / max(1.0, rx)
            ny = np.abs(yy - cy) / max(1.0, ry)
            f_noise = fbm2d(h, w, rng, base_grid=8, octaves=3)
            chip_field = (nx ** 1.15 + ny ** 1.15) + (f_noise - 0.5) * 0.35
            leaf &= chip_field >= 1.0
            chipped_corners.append(cname)

    leaf_u8 = (leaf.astype(np.uint8) * 255)
    # Slight anti-aliased edge feathering (0.8 px) for photorealistic scan edge
    leaf_alpha = cv2.GaussianBlur(leaf_u8.astype(np.float32) / 255.0, (3, 3), 0.7)

    # Build museum cradle / archival scanner background
    bg_choices = {
        "dark_velvet": (24, 24, 26),
        "museum_slate": (46, 44, 42),
        "warm_wood": (34, 46, 62),
        "neutral_charcoal": (34, 34, 36),
    }
    chosen_bg = str(rng.choice(list(bg_choices.keys()))) if bg_style == "auto" else bg_style
    bg_col = bg_choices.get(chosen_bg, (30, 30, 32))
    bg = np.full((h, w, 3), bg_col, dtype=np.float32)
    bg_grain = fbm2d(h, w, rng, base_grid=6, octaves=3)
    bg += (bg_grain[:, :, None] - 0.5) * 14.0
    bg += rng.normal(0.0, 2.2, (h, w, 3)).astype(np.float32)
    bg = np.clip(bg, 8, 95)

    # Soft cast drop-shadow onto the cradle behind the leaf edge
    sh_dx = int(rng.choice([-4, -3, 3, 4]))
    sh_dy = int(rng.integers(3, 7))
    M_sh = np.float32([[1, 0, sh_dx], [0, 1, sh_dy]])
    shifted = cv2.warpAffine(leaf_u8, M_sh, (w, h), borderValue=0)
    shadow = cv2.GaussianBlur(shifted.astype(np.float32) / 255.0, (0, 0), sigmaX=7.0, sigmaY=7.0)
    bg *= (1.0 - 0.58 * shadow[:, :, None])

    # Distance inward from the irregular leaf edge -> fibrous bright rim + centuries of thumbing dirt!
    dist_in = cv2.distanceTransform(leaf_u8, cv2.DIST_L2, 5)
    folio = img_bgr.astype(np.float32)

    if add_edge_dirt and dirt_strength > 0.01:
        dirt_fbm = fbm2d(h, w, rng, base_grid=6, octaves=4)
        # Edge thumbing dirt decays inward over ~45-95 px, stronger along outer/bottom margins
        dirt_band = np.exp(-dist_in / float(rng.uniform(32.0, 68.0))) * (0.45 + 0.85 * dirt_fbm)
        # Subtle bias toward right fore-edge & bottom corner (classic page-turning grime!)
        fore_bias = 0.65 + 0.55 * (xx.astype(np.float32) / max(1, w)) * (0.4 + 0.6 * (yy.astype(np.float32) / max(1, h)))
        dirt_alpha = np.clip(dirt_band * fore_bias * float(dirt_strength) * 0.42, 0.0, 0.42)
        # Warm umber/sepia archival grime
        grime_bgr = np.array([72.0, 96.0, 124.0], dtype=np.float32).reshape(1, 1, 3)
        folio = folio * (1.0 - dirt_alpha[:, :, None]) + grime_bgr * dirt_alpha[:, :, None]

    # Subtle 1.5-3.5 px bright/fibrous torn paper ply rim right along the deckle edge
    rim = np.exp(-((dist_in - 1.4) / 1.5) ** 2) * (dist_in > 0.2)
    rim_noise = 0.65 + 0.55 * fbm2d(h, w, rng, base_grid=16, octaves=2)
    rim_boost = np.clip(rim * rim_noise * 18.0, 0.0, 22.0)
    folio = np.clip(folio + rim_boost[:, :, None], 0, 255)

    out = folio * leaf_alpha[:, :, None] + bg * (1.0 - leaf_alpha[:, :, None])
    return (
        np.clip(out, 0, 255).astype(np.uint8),
        leaf_u8,
        {"bg_style": chosen_bg, "chipped_corners": chipped_corners, "add_edge_dirt": add_edge_dirt},
    )


# ---------------------------------------------------------------------------
# 2. Subtle Water Tide-Line Stains & Archival Foxing/Dirt
# ---------------------------------------------------------------------------


def apply_subtle_water_and_dirt_stains(
    img_bgr: np.ndarray,
    *,
    leaf_mask: np.ndarray | None = None,
    n_stains: int = 2,
    strength: float = 0.45,
    foxing_specks: int = 18,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply subtle translucent water tide-line stains (with mineral-dried rims) and foxing speckles."""
    h, w = img_bgr.shape[:2]
    rng = np.random.default_rng(int(seed))
    out = img_bgr.copy()
    leaf_f = (leaf_mask.astype(np.float32) / 255.0) if leaf_mask is not None else np.ones((h, w), dtype=np.float32)

    placed = 0
    for _ in range(max(0, int(n_stains))):
        # Bias water stains toward folio edges & corners (how moisture enters a bound codex!)
        if rng.random() < 0.75:
            side = str(rng.choice(["top", "bottom", "left", "right"]))
            if side == "top":
                cx, cy = int(rng.uniform(0.1 * w, 0.9 * w)), int(rng.uniform(0.0, 0.18 * h))
            elif side == "bottom":
                cx, cy = int(rng.uniform(0.1 * w, 0.9 * w)), int(rng.uniform(0.82 * h, 1.0 * h))
            elif side == "left":
                cx, cy = int(rng.uniform(0.0, 0.18 * w)), int(rng.uniform(0.1 * h, 0.9 * h))
            else:
                cx, cy = int(rng.uniform(0.82 * w, 1.0 * w)), int(rng.uniform(0.1 * h, 0.9 * h))
        else:
            cx, cy = int(rng.uniform(0.2 * w, 0.8 * w)), int(rng.uniform(0.2 * h, 0.8 * h))

        rx = int(rng.uniform(0.08 * w, 0.24 * w))
        ry = int(rng.uniform(0.07 * h, 0.22 * h))
        blob = np.zeros((h, w), dtype=np.float32)
        for _lobe in range(int(rng.integers(3, 6))):
            ox = cx + int(rng.normal(0.0, rx * 0.35))
            oy = cy + int(rng.normal(0.0, ry * 0.35))
            lrx = max(18, int(rx * rng.uniform(0.55, 1.10)))
            lry = max(18, int(ry * rng.uniform(0.55, 1.10)))
            cv2.ellipse(blob, (ox, oy), (lrx, lry), float(rng.uniform(0, 180)), 0, 360, 1.0, -1)

        fbm = fbm2d(h, w, rng, base_grid=6, octaves=4)
        blob = cv2.GaussianBlur(blob * (0.65 + 0.65 * fbm), (0, 0), sigmaX=10.0, sigmaY=10.0)
        if float(blob.max()) < 0.2:
            continue
        blob = np.clip(blob / float(blob.max()), 0.0, 1.0)

        # Interior faint warm stain + classic darker capillary tide-line ring at blob ≈ 0.32 (organically feathered!)
        interior = np.clip((blob - 0.18) / 0.82, 0.0, 1.0) * 0.22 * float(strength)
        rim_mod = 0.55 + 0.70 * fbm2d(h, w, rng, base_grid=12, octaves=3)
        tide_rim = np.exp(-((blob - 0.30) / 0.105) ** 2) * 0.36 * float(strength) * rim_mod
        tide_rim = cv2.GaussianBlur(tide_rim, (0, 0), sigmaX=3.0, sigmaY=3.0)
        stain_a = (interior + tide_rim) * leaf_f

        # Warm brownish-ochre water-stain pigment (BGR)
        stain_bgr = (
            float(rng.uniform(96.0, 126.0)),
            float(rng.uniform(132.0, 162.0)),
            float(rng.uniform(162.0, 192.0)),
        )
        out = _blend_beer_lambert(out, stain_a, stain_bgr, max_alpha=0.55)
        placed += 1

    # Subtle archival foxing specks (tiny warm rust-brown dots typical of aged rag paper)
    if foxing_specks > 0:
        fox_a = np.zeros((h, w), dtype=np.float32)
        for _ in range(int(foxing_specks)):
            fx = int(rng.integers(12, max(13, w - 12)))
            fy = int(rng.integers(12, max(13, h - 12)))
            fr = int(rng.integers(1, 5))
            fv = float(rng.uniform(0.10, 0.28) * strength)
            cv2.circle(fox_a, (fx, fy), fr, fv, -1, lineType=cv2.LINE_AA)
        fox_a = cv2.GaussianBlur(fox_a, (5, 5), 1.2) * leaf_f
        out = _blend_beer_lambert(out, fox_a, (74.0, 112.0, 152.0), max_alpha=0.35)

    return out, {"water_stains": placed, "foxing_specks": int(foxing_specks)}


# ---------------------------------------------------------------------------
# 3. Quill-Flick Ink Droplets & Capillary Coffee-Ring Blots
# ---------------------------------------------------------------------------


def apply_ink_droplets(
    img_bgr: np.ndarray,
    *,
    leaf_mask: np.ndarray | None = None,
    n_droplets: int = 16,
    n_blots: int = 3,
    ink_bgr: tuple[int, int, int] = (34, 42, 54),
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render realistic quill-nib flick micro-droplets, capillary coffee-ring blots, and micro-splatter."""
    h, w = img_bgr.shape[:2]
    rng = np.random.default_rng(int(seed))
    leaf_f = (leaf_mask.astype(np.float32) / 255.0) if leaf_mask is not None else np.ones((h, w), dtype=np.float32)

    alpha = np.zeros((h, w), dtype=np.float32)

    # 1) Fine quill micro-droplets (1-3 px radius, occasionally in small flick clusters)
    for _ in range(max(0, int(n_droplets))):
        dx = int(rng.integers(24, max(25, w - 24)))
        dy = int(rng.integers(24, max(25, h - 24)))
        rad = float(rng.uniform(1.0, 3.2))
        val = float(rng.uniform(0.45, 0.88))
        cv2.circle(alpha, (dx, dy), max(1, int(round(rad))), val, -1, lineType=cv2.LINE_AA)
        # Occasional micro-spray trail (2-3 tiny companions along a quill flick vector)
        if rng.random() < 0.30:
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            for k in range(1, int(rng.integers(2, 4))):
                dist = float(rng.uniform(4.0, 14.0)) * k
                sx = int(round(dx + math.cos(ang) * dist + rng.normal(0.0, 1.8)))
                sy = int(round(dy + math.sin(ang) * dist + rng.normal(0.0, 1.8)))
                if 2 <= sx < w - 2 and 2 <= sy < h - 2:
                    cv2.circle(alpha, (sx, sy), 1, val * (0.75 ** k), -1, lineType=cv2.LINE_AA)

    # 2) Slightly larger round/teardrop ink blots (3.5-9.5 px) with dried capillary coffee-ring rims
    blot_centers: list[tuple[int, int]] = []
    for _ in range(max(0, int(n_blots))):
        bx = int(rng.integers(36, max(37, w - 36)))
        by = int(rng.integers(36, max(37, h - 36)))
        rad = float(rng.uniform(3.5, 9.5))
        blot_centers.append((bx, by))

        # Local patch for crisp organic capillary blot
        pr = int(rad * 2.6) + 6
        x0, x1 = max(0, bx - pr), min(w, bx + pr + 1)
        y0, y1 = max(0, by - pr), min(h, by + pr + 1)
        ph, pw = y1 - y0, x1 - x0
        if ph < 4 or pw < 4:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx_f = (xx - bx) / max(1.0, rad)
        dy_f = (yy - by) / max(1.0, rad * float(rng.uniform(0.82, 1.25)))
        ang = np.arctan2(dy_f, dx_f)
        # Subtle irregular harmonic contour
        r_mod = 1.0 + 0.14 * np.sin(3.0 * ang + float(rng.uniform(0, 6.28))) + 0.08 * np.cos(5.0 * ang + float(rng.uniform(0, 6.28)))
        r_norm = np.sqrt(dx_f ** 2 + dy_f ** 2) / np.clip(r_mod, 0.72, 1.30)

        inside = np.clip((1.05 - r_norm) / 0.25, 0.0, 1.0)
        # Capillary ring: darker dried outer perimeter, slightly lighter center
        ring = np.exp(-((r_norm - 0.84) / 0.16) ** 2) * 0.32
        blot_a = np.clip((inside * 0.62 + ring * inside) * float(rng.uniform(0.75, 1.05)), 0.0, 0.94)
        alpha[y0:y1, x0:x1] = np.maximum(alpha[y0:y1, x0:x1], blot_a)

    # Slight paper-fiber ink feathering
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0.55) * leaf_f
    out = _blend_beer_lambert(img_bgr, alpha, ink_bgr, max_alpha=0.92)
    return out, {"droplets": int(n_droplets), "blots": len(blot_centers)}


# ---------------------------------------------------------------------------
# 4. Wet-Ink End-of-Line Scribe Hand / Cuff Smear
# ---------------------------------------------------------------------------


def apply_wet_ink_smear(
    img_bgr: np.ndarray,
    *,
    lines: Sequence[Any] | None = None,
    rtl: bool = False,
    n_smears: int = 2,
    smear_len_px: tuple[int, int] = (34, 96),
    strength: float = 0.68,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Simulate a scribe accidentally brushing wet ink at the end of a freshly written line.

    Extracts real ink optical density from the last 12-26% of selected lines (right end for LTR,
    left end for RTL), slightly thins/softens the freshly wiped source strokes, and advects the
    transferred pigment laterally along an exponentially decaying, cloth/skin-striated smudge trail.
    100% GT-preserving (the original final word remains legible beneath the smudge).
    """
    h, w = img_bgr.shape[:2]
    rng = np.random.default_rng(int(seed))
    boxes = _extract_line_bboxes(lines, w, h)

    if not boxes:
        # Fallback: locate dark ink clusters in the middle band of the page
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        med = float(np.median(gray))
        ys_ink, xs_ink = np.where(gray < med - 35)
        if len(xs_ink) < 20:
            return img_bgr.copy(), {"smears": 0}
        # Synthesize 2 pseudo-tail boxes near existing ink
        for _ in range(max(1, int(n_smears))):
            i = int(rng.integers(0, len(xs_ink)))
            cx, cy = int(xs_ink[i]), int(ys_ink[i])
            boxes.append((max(0, cx - 60), max(0, cy - 18), min(w - 1, cx + 60), min(h - 1, cy + 18)))

    chosen_idxs = rng.choice(len(boxes), size=min(len(boxes), max(0, int(n_smears))), replace=False)
    out = img_bgr.astype(np.float32)
    applied: list[dict[str, Any]] = []

    for idx in chosen_idxs:
        x0, y0, x1, y1 = boxes[int(idx)]
        lw, lh = x1 - x0, y1 - y0
        if lw < 36 or lh < 12:
            continue

        # Target the wet tail: last 14..26% of the line (right side for LTR, left side for RTL)
        tail_w = max(18, min(110, int(lw * float(rng.uniform(0.14, 0.26)))))
        if rtl:
            tx0, tx1 = x0, min(x1, x0 + tail_w)
            direction = -1
        else:
            tx0, tx1 = max(x0, x1 - tail_w), x1
            direction = 1

        ty0 = max(0, y0 - 4)
        ty1 = min(h, y1 + 4)

        # Estimate local parchment tone right around the tail
        pad_bg = 24
        roi_bg = out[max(0, ty0 - pad_bg) : min(h, ty1 + pad_bg), max(0, tx0 - pad_bg) : min(w, tx1 + pad_bg)]
        paper_bgr = np.percentile(roi_bg.reshape(-1, 3), 85, axis=0)
        paper_gray = float(0.114 * paper_bgr[0] + 0.587 * paper_bgr[1] + 0.299 * paper_bgr[2])

        # Extract wet ink mask + actual pigment color from the tail box
        tail_patch = out[ty0:ty1, tx0:tx1]
        tail_gray = 0.114 * tail_patch[:, :, 0] + 0.587 * tail_patch[:, :, 1] + 0.299 * tail_patch[:, :, 2]
        ink_strength = np.clip((paper_gray - tail_gray) / max(45.0, paper_gray * 0.65), 0.0, 1.0)
        ink_strength = np.where(ink_strength > 0.16, ink_strength, 0.0).astype(np.float32)
        if float(ink_strength.max()) < 0.18:
            continue

        # Measure real ink pigment color from the darkest pixels of this tail!
        dark_mask = ink_strength > float(np.percentile(ink_strength[ink_strength > 0.16], 50))
        ink_col = np.median(tail_patch[dark_mask], axis=0) if np.any(dark_mask) else np.array([38.0, 46.0, 58.0])

        # Build an asymmetric exponentially decaying smear kernel (wiping outward from wet letters!)
        slen = int(rng.integers(smear_len_px[0], smear_len_px[1] + 1))
        slope_y = float(rng.uniform(-0.08, 0.14))  # Hand drag usually slopes slightly downward-outward
        ext_l = slen + 12 if direction < 0 else 10
        ext_r = slen + 12 if direction > 0 else 10
        ext_v = max(12, int(abs(slope_y) * slen) + 10)

        wx0, wx1 = max(0, tx0 - ext_l), min(w, tx1 + ext_r)
        wy0, wy1 = max(0, ty0 - ext_v), min(h, ty1 + ext_v)
        wh, ww = wy1 - wy0, wx1 - wx0

        src_map = np.zeros((wh, ww), dtype=np.float32)
        src_map[ty0 - wy0 : ty1 - wy0, tx0 - wx0 : tx1 - wx0] = ink_strength

        # Advect wet ink across steps t = 1..slen with exponential decay + slight broadening
        smear_acc = np.zeros((wh, ww), dtype=np.float32)
        decay_tau = max(10.0, slen * float(rng.uniform(0.32, 0.52)))
        n_steps = min(slen, 44)
        step_dx = float(slen) / float(n_steps)
        for s in range(1, n_steps + 1):
            dist = s * step_dx
            dx_s = direction * dist
            dy_s = slope_y * dist
            wt = math.exp(-dist / decay_tau) * (1.0 - (dist / (slen * 1.08)) ** 2)
            if wt <= 0.02:
                continue
            M = np.float32([[1.0, 0.0, dx_s], [0.0, 1.0, dy_s]])
            shifted = cv2.warpAffine(src_map, M, (ww, wh), flags=cv2.INTER_LINEAR, borderValue=0.0)
            smear_acc = np.maximum(smear_acc, shifted * wt)

        # Horizontal cloth / fingertip micro-striations (makes smudges look unmistakably real!)
        striations = 0.68 + 0.32 * smooth_noise_1d(wh, rng, n_waves=(3.0, 12.0), n_terms=4)[:, None]
        smear_acc = cv2.GaussianBlur(smear_acc, (0, 0), sigmaX=2.2, sigmaY=1.2) * striations

        # Slightly soften/thin the original wet stroke where the hand lifted ink off (~18% wipe)
        wipe_lift = np.clip(src_map * 0.22 * float(strength), 0.0, 0.28)
        patch_cur = out[wy0:wy1, wx0:wx1]
        patch_cur = patch_cur * (1.0 - wipe_lift[:, :, None]) + paper_bgr.reshape(1, 1, 3) * wipe_lift[:, :, None]

        # Blend the advected wet-ink smudge back in Beer-Lambert optical density space
        smear_alpha = np.clip(smear_acc * float(strength) * 0.72, 0.0, 0.62)
        blended = _blend_beer_lambert(
            np.clip(patch_cur, 0, 255).astype(np.uint8),
            smear_alpha,
            (float(ink_col[0]), float(ink_col[1]), float(ink_col[2])),
            max_alpha=0.65,
        )
        out[wy0:wy1, wx0:wx1] = blended.astype(np.float32)
        applied.append({"line_bbox": [x0, y0, x1, y1], "tail_x": [tx0, tx1], "smear_len": slen, "rtl": rtl})

    return np.clip(out, 0, 255).astype(np.uint8), {"smears": len(applied), "details": applied}


# ---------------------------------------------------------------------------
# 5. Medieval Monastery Cat Paw Print (Dubrovnik 1445 / Deventer Codex Style)
# ---------------------------------------------------------------------------


def _render_single_cat_paw_mask(size_px: int, rng: np.random.Generator) -> np.ndarray:
    """Procedurally generate an anatomically authentic 4-toe + trilobed metacarpal cat paw alpha mask."""
    s = max(48, int(size_px))
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    # Normalized coords in [-1, 1] with -y = forward (toes) and +y = heel
    nx = (xx - 0.5 * s) / (0.42 * s)
    ny = (yy - 0.5 * s) / (0.42 * s)

    paw = np.zeros((s, s), dtype=np.float32)

    def _add_pad(cx: float, cy: float, rx: float, ry: float, angle_deg: float, weight: float = 1.0) -> None:
        rad = math.radians(angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        dx = nx - cx
        dy = ny - cy
        u = (dx * ca + dy * sa) / max(1e-3, rx)
        v = (-dx * sa + dy * ca) / max(1e-3, ry)
        d2 = u * u + v * v
        # Soft-edged organic pad pressure profile (heaviest contact in pad center)
        pad = np.clip((1.12 - np.sqrt(d2)) / 0.34, 0.0, 1.0) ** 0.75
        np.maximum(paw, pad * weight, out=paw)

    # 1) Trilobed feline metacarpal (central heel) pad: 1 upper apex + 2 lower side lobes
    _add_pad(0.0, 0.14, 0.28, 0.25, 0.0, weight=0.98)
    _add_pad(-0.22, 0.34, 0.23, 0.22, -16.0, weight=0.95)
    _add_pad(0.22, 0.34, 0.23, 0.22, 16.0, weight=0.95)
    _add_pad(0.0, 0.30, 0.24, 0.17, 0.0, weight=0.92)

    # 2) Four splayed asymmetrical feline toe beans (inner two slightly further forward)
    jitter = lambda scale: float(rng.uniform(-scale, scale))
    toes = [
        (-0.56 + jitter(0.04), -0.14 + jitter(0.04), 0.16, 0.22, -32.0 + jitter(5.0)),
        (-0.20 + jitter(0.03), -0.44 + jitter(0.04), 0.16, 0.24, -10.0 + jitter(4.0)),
        (0.19 + jitter(0.03), -0.46 + jitter(0.04), 0.16, 0.24, 10.0 + jitter(4.0)),
        (0.56 + jitter(0.04), -0.16 + jitter(0.04), 0.16, 0.22, 32.0 + jitter(5.0)),
    ]
    for cx, cy, rx, ry, ang in toes:
        _add_pad(cx, cy, rx, ry, ang, weight=float(rng.uniform(0.86, 1.00)))

    # 3) Natural organic pad skin-grain + capillary rim pooling + faint fur-tuft edge stippling
    grain = fbm2d(s, s, rng, base_grid=6, octaves=4)
    # Subtle micro-stipple texture so pad looks stamped by real skin/ink rather than vector ellipses
    stipple = rng.uniform(0.76, 1.12, (s, s)).astype(np.float32)
    stipple = cv2.GaussianBlur(stipple, (3, 3), 0.7)
    # Slight capillary ring near pad edge (characteristic of ink squished to pad rim!)
    edge_ring = np.exp(-((paw - 0.45) / 0.22) ** 2) * 0.20
    paw = np.clip(paw * (0.62 + 0.48 * grain) * stipple + edge_ring * (paw > 0.12), 0.0, 1.0)
    paw = cv2.GaussianBlur(paw, (3, 3), 0.65)
    return paw


def apply_cat_paw_print(
    img_bgr: np.ndarray,
    *,
    leaf_mask: np.ndarray | None = None,
    n_steps: int = 2,
    mode: str = "inked",  # "inked" | "muddy" | "faint_dust"
    paw_size_px: int | None = None,
    ink_bgr: tuple[int, int, int] = (36, 44, 56),
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stamp 1-3 realistic monastery cat paw prints with physical per-step ink depletion (~55% decay)."""
    h, w = img_bgr.shape[:2]
    rng = np.random.default_rng(int(seed))
    leaf_f = (leaf_mask.astype(np.float32) / 255.0) if leaf_mask is not None else np.ones((h, w), dtype=np.float32)

    p_size = int(paw_size_px) if paw_size_px is not None else int(np.clip(min(h, w) * float(rng.uniform(0.065, 0.105)), 58, 128))
    if mode == "muddy":
        pig_bgr = (68.0, 92.0, 118.0)
        base_strength = float(rng.uniform(0.42, 0.62))
    elif mode == "faint_dust":
        pig_bgr = (102.0, 116.0, 130.0)
        base_strength = float(rng.uniform(0.22, 0.36))
    else:
        pig_bgr = (float(ink_bgr[0]), float(ink_bgr[1]), float(ink_bgr[2]))
        base_strength = float(rng.uniform(0.68, 0.86))

    # Choose a natural walking path angle and starting point
    walk_deg = float(rng.uniform(-42.0, 42.0)) if rng.random() < 0.5 else float(rng.uniform(138.0, 222.0))
    walk_rad = math.radians(walk_deg)
    stride = float(p_size) * float(rng.uniform(1.65, 2.35))
    n_st = max(1, min(4, int(n_steps)))

    # Pick start point so steps stay mostly inside the folio
    span_x = abs(math.cos(walk_rad) * stride * (n_st - 1))
    span_y = abs(math.sin(walk_rad) * stride * (n_st - 1))
    pad = p_size // 2 + 24
    sx = float(rng.uniform(pad, max(pad + 1, w - pad - span_x * 0.5)))
    sy = float(rng.uniform(pad, max(pad + 1, h - pad - span_y * 0.5)))
    if math.cos(walk_rad) < 0:
        sx = min(w - pad, sx + span_x * 0.5)
    if math.sin(walk_rad) < 0:
        sy = min(h - pad, sy + span_y * 0.5)

    alpha = np.zeros((h, w), dtype=np.float32)
    step_coords: list[tuple[int, int]] = []
    for k in range(n_st):
        # Alternating subtle left/right lateral gait offset
        side_sign = 1.0 if (k % 2 == 0) else -1.0
        lat = side_sign * float(p_size) * float(rng.uniform(0.18, 0.30))
        cx = int(round(sx + math.cos(walk_rad) * stride * k - math.sin(walk_rad) * lat))
        cy = int(round(sy + math.sin(walk_rad) * stride * k + math.cos(walk_rad) * lat))
        if not (p_size // 2 < cx < w - p_size // 2 and p_size // 2 < cy < h - p_size // 2):
            continue

        paw = _render_single_cat_paw_mask(p_size, rng)
        # Rotate paw to face walking direction (base mask faces -y = -90 deg)
        rot_deg = -(walk_deg + 90.0) + side_sign * float(rng.uniform(4.0, 11.0))
        M = cv2.getRotationMatrix2D((p_size / 2.0, p_size / 2.0), rot_deg, 1.0)
        paw_rot = cv2.warpAffine(paw, M, (p_size, p_size), flags=cv2.INTER_LINEAR, borderValue=0.0)

        # Physical ink depletion: each step leaves ~55% of the previous step's pigment
        step_alpha = paw_rot * base_strength * (0.56 ** k)
        x0, y0 = cx - p_size // 2, cy - p_size // 2
        x1, y1 = x0 + p_size, y0 + p_size
        alpha[y0:y1, x0:x1] = np.maximum(alpha[y0:y1, x0:x1], step_alpha)
        step_coords.append((cx, cy))

    alpha *= leaf_f
    out = _blend_beer_lambert(img_bgr, alpha, pig_bgr, max_alpha=0.88)
    return out, {"mode": mode, "steps": len(step_coords), "centers": step_coords, "paw_size_px": p_size}


# ---------------------------------------------------------------------------
# 6. Cellular-Automaton Corner & Stroke-Junction Capillary Ink Bleed
# ---------------------------------------------------------------------------


def apply_corner_ink_bleed(
    img_bgr: np.ndarray,
    *,
    leaf_mask: np.ndarray | None = None,
    steps: int = 3,
    min_neighbors: float = 3.85,
    bleed_strength: float = 0.65,
    fiber_anisotropy: tuple[float, float] = (1.6, 0.7),
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Simulate capillary ink pooling & corner bleed via a continuous Cellular Automaton.

    Physics: On porous rag paper or parchment, straight pen edges have only ~2–3 inked 8-neighbors
    and stay crisp, whereas **concave corners, acute vertices (`v`, `w`, `A`, `M`), stroke crossings
    (`+`, `x`, `t`, `k`), and tight interior loops (`e`, `a`, `o`, `g`, `ß`, `ϧ`)** surround empty
    pixels with `>= min_neighbors` (typically 4–7 out of 8) inked neighbors. Over `steps` CA
    iterations, ink wicks specifically into those high-neighbor pockets modulated by an anisotropic
    laid-paper fiber permeability field, plus subtle capillary darkening at the pooling core.
    """
    h, w = img_bgr.shape[:2]
    rng = np.random.default_rng(int(seed))
    leaf_f = (leaf_mask.astype(np.float32) / 255.0) if leaf_mask is not None else np.ones((h, w), dtype=np.float32)

    # 1) Estimate local parchment brightness via large median/percentile-like Gaussian background
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Dilate slightly before blur so local background ignores dark ink strokes cleanly
    k_bg = max(15, (min(h, w) // 28) | 1)
    bg_gray = cv2.GaussianBlur(
        cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))),
        (k_bg, k_bg),
        0,
    )
    ink_od = np.clip((bg_gray - gray) / np.maximum(45.0, bg_gray * 0.62), 0.0, 1.0)
    # Suppress low-level parchment mottling noise so CA only triggers on real ink strokes!
    ink_od = np.where(ink_od > 0.22, (ink_od - 0.14) / 0.86, 0.0).astype(np.float32) * leaf_f
    if float(ink_od.max()) < 0.15:
        return img_bgr.copy(), {"steps": 0, "pooled_pixels": 0}

    # Measure authentic local ink pigment color from the darkest ink pixels
    dark_px = img_bgr[ink_od > float(np.percentile(ink_od[ink_od > 0.15], 55))]
    ink_bgr = (
        (float(np.median(dark_px[:, 0])), float(np.median(dark_px[:, 1])), float(np.median(dark_px[:, 2])))
        if len(dark_px) > 10
        else (36.0, 44.0, 56.0)
    )

    # 2) Anisotropic laid-paper fiber permeability field in [0.45, 1.25]
    perm = 0.45 + 0.80 * fbm2d(h, w, rng, base_grid=18, octaves=3, anisotropy=fiber_anisotropy)

    # 3) Multi-step Cellular Automaton on 8-neighborhood (orthogonal weight 1.0, diagonal 0.85 -> max sum 7.4)
    k_nbr = np.array(
        [
            [0.85, 1.00, 0.85],
            [1.00, 0.00, 1.00],
            [0.85, 1.00, 0.85],
        ],
        dtype=np.float32,
    )
    # Secondary 5x5 outer-pocket kernel catches slightly wider acute corners (e.g. inside `V`, `W`, `K`, `A`)
    k_wide = np.ones((5, 5), dtype=np.float32)
    k_wide[1:4, 1:4] = 0.0
    k_wide /= 16.0

    state = ink_od.copy()
    initial = ink_od.copy()
    bleed_acc = np.zeros((h, w), dtype=np.float32)

    n_steps = max(1, min(8, int(steps)))
    thr = float(min_neighbors)
    for s_idx in range(n_steps):
        # Continuous neighbor count (weighted by ink density so faint stains never trigger bleeding)
        ink_bin = np.clip((state - 0.12) / 0.35, 0.0, 1.0)
        nbr_sum = cv2.filter2D(ink_bin, cv2.CV_32F, k_nbr, borderType=cv2.BORDER_CONSTANT)
        wide_frac = cv2.filter2D(ink_bin, cv2.CV_32F, k_wide, borderType=cv2.BORDER_CONSTANT)

        # Effective neighbor activation: concave corners & tight loops exceed `thr` (straight edges sit ~2.6-3.1!)
        eff_nbr = nbr_sum + 1.15 * wide_frac
        excess = np.clip((eff_nbr - thr) / max(1.2, 7.4 - thr), 0.0, 1.0)
        # Newly wicked ink density (decays slightly per CA step like physical capillary depletion)
        step_decay = 0.82 ** s_idx
        delta = excess * perm * float(bleed_strength) * step_decay * 0.72
        # Only deposit into pixels not already saturated, AND add slight junction-core pooling darkening!
        new_bleed = np.clip(delta * (1.0 - 0.45 * state), 0.0, 0.85)
        state = np.clip(state + new_bleed, 0.0, 1.0)
        bleed_acc = np.maximum(bleed_acc, np.clip(state - initial, 0.0, 1.0))

    # Subtle capillary core pooling right at dense stroke junctions (where >= 5.5 neighbors are already inked)
    orig_bin = np.clip((initial - 0.18) / 0.35, 0.0, 1.0)
    core_nbr = cv2.filter2D(orig_bin, cv2.CV_32F, k_nbr, borderType=cv2.BORDER_CONSTANT)
    junction_pool = np.clip((core_nbr - 5.2) / 2.2, 0.0, 1.0) * initial * 0.30 * float(bleed_strength)

    # Gentle sub-pixel capillary feathering so wicked corners fuse organically into paper fibers
    total_bleed = cv2.GaussianBlur(np.clip(bleed_acc + junction_pool, 0.0, 0.90), (3, 3), 0.55) * leaf_f
    pooled_pixels = int(np.sum(bleed_acc > 0.08))

    out = _blend_beer_lambert(img_bgr, total_bleed, ink_bgr, max_alpha=0.88)
    return out, {
        "steps": n_steps,
        "min_neighbors": thr,
        "pooled_pixels": pooled_pixels,
        "pooled_frac": round(pooled_pixels / float(max(1, int(np.sum(initial > 0.15)))), 4),
    }


# ---------------------------------------------------------------------------
# 7. Unified Composable Archival Realism Pass
# ---------------------------------------------------------------------------


def apply_archival_realism_pass(
    img_bgr: np.ndarray,
    *,
    lines: Sequence[Any] | None = None,
    rtl: bool = False,
    irregular_edges: bool = True,
    water_stains: bool = True,
    corner_bleed: bool = True,
    ink_droplets: bool = True,
    wet_ink_smear: bool = True,
    cat_paw_prob: float = 0.08,
    force_cat_paw: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a cohesive, GT-coordinate-preserving archival realism pass to any synthetic folio."""
    rng = np.random.default_rng(int(seed))
    cur = img_bgr.copy()
    meta: dict[str, Any] = {}
    leaf_mask: np.ndarray | None = None

    if irregular_edges:
        cur, leaf_mask, meta["edges"] = apply_irregular_folio_edges(
            cur,
            lines=lines,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
    if corner_bleed:
        cur, meta["corner_bleed"] = apply_corner_ink_bleed(
            cur,
            leaf_mask=leaf_mask,
            steps=int(rng.integers(2, 5)),
            min_neighbors=float(rng.uniform(3.75, 4.25)),
            bleed_strength=float(rng.uniform(0.48, 0.78)),
            seed=int(rng.integers(0, 2**31 - 1)),
        )
    if water_stains:
        cur, meta["stains"] = apply_subtle_water_and_dirt_stains(
            cur,
            leaf_mask=leaf_mask,
            n_stains=int(rng.integers(1, 3)),
            strength=float(rng.uniform(0.32, 0.58)),
            foxing_specks=int(rng.integers(10, 26)),
            seed=int(rng.integers(0, 2**31 - 1)),
        )
    if wet_ink_smear:
        cur, meta["wet_smear"] = apply_wet_ink_smear(
            cur,
            lines=lines,
            rtl=rtl,
            n_smears=int(rng.integers(1, 3)),
            strength=float(rng.uniform(0.55, 0.78)),
            seed=int(rng.integers(0, 2**31 - 1)),
        )
    if ink_droplets:
        cur, meta["droplets"] = apply_ink_droplets(
            cur,
            leaf_mask=leaf_mask,
            n_droplets=int(rng.integers(8, 22)),
            n_blots=int(rng.integers(1, 4)),
            seed=int(rng.integers(0, 2**31 - 1)),
        )
    if force_cat_paw or (rng.random() < float(cat_paw_prob)):
        paw_mode = str(rng.choice(["inked", "inked", "muddy", "faint_dust"]))
        cur, meta["cat_paw"] = apply_cat_paw_print(
            cur,
            leaf_mask=leaf_mask,
            n_steps=int(rng.integers(1, 4)),
            mode=paw_mode,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
    else:
        meta["cat_paw"] = {"steps": 0}

    return cur, meta


# ---------------------------------------------------------------------------
# 8. Wave 10 Empirical Failure-Driven Realism Modules (Rounds 1-8 Discoveries)
# ---------------------------------------------------------------------------


def apply_aniline_ink_and_pencil_style(
    img_bgr: np.ndarray,
    *,
    mode: str = "violet_aniline",  # "violet_aniline" | "blue_ballpoint" | "soft_graphite_pencil" | "faded_purple_ribbon"
    strength: float = 0.85,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Recolor dark ink strokes into 1870s-1940s pale violet/lavender aniline ink, blue pen, or soft graphite pencil.

    Directly models visually verified ÖNB/WBR failures:
      - `wbr_4912421` (1882 Sophy MacDermott pale violet-ink English cursive letter)
      - `onb_13219A12` (1922 Franz Schmidt soft-graphite pencil German letter)
      - `onb_1321BF2E` (1927 purple-ribbon Leningrad typewriter letter)
    Preserves paper/parchment background tone untouched while replacing dark stroke pigment in optical-density space.
    """
    h, w = img_bgr.shape[:2]
    rng = np.random.default_rng(int(seed))
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k_bg = max(15, (min(h, w) // 24) | 1)
    bg_gray = cv2.GaussianBlur(
        cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))),
        (k_bg, k_bg),
        0,
    )
    ink_od = np.clip((bg_gray - gray) / np.maximum(40.0, bg_gray * 0.72), 0.0, 1.0)
    ink_mask = np.where(ink_od > 0.12, (ink_od - 0.08) / 0.92, 0.0).astype(np.float32)
    if float(ink_mask.max()) < 0.12:
        return img_bgr.copy(), {"mode": mode, "applied": False}

    # Estimate clean background paper BGR around strokes
    bg_bgr = cv2.GaussianBlur(
        cv2.dilate(img_bgr, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))),
        (k_bg, k_bg),
        0,
    ).astype(np.float32)

    m = (mode or "violet_aniline").strip().lower()
    if m == "blue_ballpoint":
        target_bgr = np.array([float(rng.uniform(168, 205)), float(rng.uniform(72, 112)), float(rng.uniform(32, 62))], dtype=np.float32)
        fade = float(rng.uniform(0.72, 0.92))
        grain_amp = 0.08
    elif m == "soft_graphite_pencil":
        g_val = float(rng.uniform(86, 128))
        target_bgr = np.array([g_val + 4.0, g_val + 2.0, g_val], dtype=np.float32)
        fade = float(rng.uniform(0.58, 0.80))
        grain_amp = 0.28  # graphite paper-tooth texture!
    elif m == "faded_purple_ribbon":
        target_bgr = np.array([float(rng.uniform(128, 165)), float(rng.uniform(62, 94)), float(rng.uniform(96, 132))], dtype=np.float32)
        fade = float(rng.uniform(0.68, 0.88))
        grain_amp = 0.16
    else:  # "violet_aniline" (1870s-1920s copying ink!)
        target_bgr = np.array([float(rng.uniform(172, 210)), float(rng.uniform(106, 142)), float(rng.uniform(118, 156))], dtype=np.float32)
        fade = float(rng.uniform(0.62, 0.84))
        grain_amp = 0.10

    # Paper-tooth micro-grain (subtle for aniline ink, pronounced for graphite pencil)
    tooth = 1.0 - grain_amp * rng.uniform(0.0, 1.0, (h, w)).astype(np.float32)
    eff_alpha = np.clip(ink_mask * fade * float(strength) * tooth, 0.0, 0.92)

    # Reconstruct stroke over local paper using target pigment color
    out = img_bgr.astype(np.float32)
    # First lift original black stroke back toward paper proportionally to `strength`, then deposit target pigment
    lifted = out * (1.0 - ink_mask[:, :, None] * float(strength)) + bg_bgr * (ink_mask[:, :, None] * float(strength))
    recolored = lifted * (1.0 - eff_alpha[:, :, None]) + target_bgr.reshape(1, 1, 3) * eff_alpha[:, :, None]
    return np.clip(recolored, 0, 255).astype(np.uint8), {
        "mode": m,
        "applied": True,
        "fade": round(fade, 3),
        "target_bgr": [int(round(x)) for x in target_bgr],
    }


def apply_uphill_slant_line(
    img_bgr: np.ndarray,
    *,
    angle_deg: float | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply realistic unruled-letter uphill/downhill baseline slant (`+4..10°` or `-4..-8°`, e.g. `onb_13219A12`)."""
    h, w = img_bgr.shape[:2]
    rng = np.random.default_rng(int(seed))
    ang = float(angle_deg) if angle_deg is not None else float(rng.uniform(4.0, 9.5) * (1.0 if rng.random() < 0.72 else -1.0))
    rad = math.radians(ang)
    # Expand height minimally so rotated line never clips ascenders/descenders
    new_h = int(min(h * 2.2, math.ceil(h * abs(math.cos(rad)) + w * abs(math.sin(rad)) * 0.45) + 12))
    new_h = max(h, new_h)
    bg_col = tuple(int(np.percentile(img_bgr[:, :, c], 85)) for c in range(3))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
    M[1, 2] += (new_h - h) / 2.0
    rot = cv2.warpAffine(img_bgr, M, (w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bg_col)
    return rot, {"angle_deg": round(ang, 2), "orig_shape": [w, h], "new_shape": [w, new_h]}


def apply_postal_cancellation_and_stamp(
    img_bgr: np.ndarray,
    *,
    add_stamp: bool = True,
    add_cancel_bars: bool = True,
    add_postmark_ring: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Overlay realistic postal stamps, circular postmarks, and wavy/dashed cancellation stripes (0 GT baselines!).

    Directly models `onb_13225E56` (1926 Charlottenburg envelope) and `wbr_5352043` (1908 Hungarian stamp
    postcard) so BLLA Wave 10 and Router v3 learn to ignore postal markings rather than mistaking them for lines.
    """
    h, w = img_bgr.shape[:2]
    rng = np.random.default_rng(int(seed))
    out = img_bgr.copy()
    alpha = np.zeros((h, w), dtype=np.float32)

    stamp_box: list[int] | None = None
    if add_stamp and min(h, w) >= 220:
        sw = int(np.clip(w * float(rng.uniform(0.08, 0.13)), 54, 150))
        sh = int(round(sw * float(rng.uniform(1.10, 1.28))))
        sx1 = w - int(rng.integers(14, max(18, int(w * 0.06))))
        sx0 = max(10, sx1 - sw)
        sy0 = int(rng.integers(12, max(16, int(h * 0.08))))
        sy1 = min(h - 10, sy0 + sh)
        # Vintage Austro-Hungarian / Reich postage stamp palette (olive green, carmine red, Prussian blue)
        pal = rng.choice(["green", "red", "blue"])
        s_col = (88, 148, 108) if pal == "green" else ((68, 72, 178) if pal == "red" else (165, 104, 62))
        stamp = np.full((sy1 - sy0, sx1 - sx0, 3), s_col, dtype=np.uint8)
        cv2.rectangle(stamp, (5, 5), (stamp.shape[1] - 6, stamp.shape[0] - 6), (235, 232, 222), 2)
        cv2.ellipse(stamp, (stamp.shape[1] // 2, stamp.shape[0] // 2), (stamp.shape[1] // 4, stamp.shape[0] // 4), 0, 0, 360, (220, 215, 200), 1)
        # Perforated edge notches
        for px in range(0, stamp.shape[1], 8):
            cv2.circle(stamp, (px, 0), 2, (230, 224, 212), -1)
            cv2.circle(stamp, (px, stamp.shape[0] - 1), 2, (230, 224, 212), -1)
        for py in range(0, stamp.shape[0], 8):
            cv2.circle(stamp, (0, py), 2, (230, 224, 212), -1)
            cv2.circle(stamp, (stamp.shape[1] - 1, py), 2, (230, 224, 212), -1)
        out[sy0:sy1, sx0:sx1] = cv2.addWeighted(out[sy0:sy1, sx0:sx1], 0.18, stamp, 0.82, 0)
        stamp_box = [sx0, sy0, sx1, sy1]

    if add_cancel_bars and min(h, w) >= 220:
        # 5-7 horizontal wavy or dashed machine cancellation stripes across top 22% of envelope/postcard
        n_bars = int(rng.integers(5, 8))
        y_top = int(h * float(rng.uniform(0.04, 0.11)))
        bar_gap = max(10, int(h * float(rng.uniform(0.018, 0.028))))
        x_start = int(w * float(rng.uniform(0.15, 0.42)))
        x_end = w - int(w * float(rng.uniform(0.02, 0.08)))
        wavy = bool(rng.random() < 0.55)
        bar_mask = np.zeros((h, w), dtype=np.uint8)
        for b in range(n_bars):
            yb = y_top + b * bar_gap
            if yb >= h - 12:
                break
            if wavy:
                pts = []
                for x in range(x_start, x_end, 10):
                    yw = int(round(yb + 4.5 * math.sin(x * 0.055 + b * 0.25)))
                    pts.append([x, max(2, min(h - 3, yw))])
                if len(pts) >= 2:
                    cv2.polylines(bar_mask, [np.array(pts, dtype=np.int32)], False, 255, thickness=int(rng.integers(2, 4)))
            else:
                seg_w = int(rng.integers(26, 48))
                gap_w = int(rng.integers(14, 24))
                x = x_start
                while x < x_end:
                    cv2.line(bar_mask, (x, yb), (min(x_end, x + seg_w), yb), 255, thickness=int(rng.integers(2, 4)))
                    x += seg_w + gap_w
        bar_f = (bar_mask.astype(np.float32) / 255.0) * float(rng.uniform(0.45, 0.78))
        alpha = np.maximum(alpha, cv2.GaussianBlur(bar_f, (3, 3), 0.7))

    if add_postmark_ring and min(h, w) >= 220:
        rad = int(np.clip(min(h, w) * float(rng.uniform(0.055, 0.095)), 34, 96))
        cx = int(w * float(rng.uniform(0.62, 0.86)))
        cy = int(h * float(rng.uniform(0.10, 0.26)))
        pm = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(pm, (cx, cy), rad, 255, thickness=3)
        cv2.circle(pm, (cx, cy), max(8, rad - 8), 255, thickness=1)
        cv2.line(pm, (cx - rad + 6, cy - rad // 4), (cx + rad - 6, cy - rad // 4), 255, 2)
        cv2.line(pm, (cx - rad + 6, cy + rad // 4), (cx + rad - 6, cy + rad // 4), 255, 2)
        cv2.putText(pm, "WIEN 18.9.12", (max(4, cx - rad + 10), cy + 5), cv2.FONT_HERSHEY_SIMPLEX, max(0.32, rad / 145.0), 255, 1, cv2.LINE_AA)
        pm_f = (pm.astype(np.float32) / 255.0) * float(rng.uniform(0.48, 0.82))
        alpha = np.maximum(alpha, cv2.GaussianBlur(pm_f, (3, 3), 0.7))

    if float(alpha.max()) > 0.02:
        out = _blend_beer_lambert(out, alpha, (32.0, 34.0, 38.0), max_alpha=0.84)
    return out, {"stamp_box": stamp_box, "cancel_bars": add_cancel_bars, "postmark_ring": add_postmark_ring}


def compose_mounted_papyrus_with_decoy_tag(
    text_patch_bgr: np.ndarray,
    *,
    canvas_size: tuple[int, int] = (1400, 1000),  # (W, H)
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compose a realistic brown woven-papyrus fragment floating on a bright cream museum mount
    with a crisp white printed bottom accession card (`K 04192 (R/V) / +Z311703401`) — ZERO GT baselines on tag!

    Directly models ÖNB Papyrussammlung (`P.Vindob. A. P. 03553`, `K 00492`) so BLLA Wave 10 learns
    to segment ink on brown woven papyrus fibers while completely ignoring museum shelfmark stickers.
    Returns `(composed_bgr, meta)` where `meta['paste_offset'] = (x0, y0)` and `meta['scale']` map
    input coordinates into the composed page.
    """
    cw, ch = int(canvas_size[0]), int(canvas_size[1])
    rng = np.random.default_rng(int(seed))
    # Bright neutral/cream archival mounting board (matches ÖNB studio photography)
    board_col = (int(rng.integers(222, 238)), int(rng.integers(230, 242)), int(rng.integers(234, 246)))
    canvas = np.full((ch, cw, 3), board_col, dtype=np.uint8)
    # Subtle studio light vignette
    noise = rng.normal(0.0, 1.8, (ch, cw, 1)).astype(np.float32)
    canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Fit input text patch into top 66% of the mounting board
    th, tw = text_patch_bgr.shape[:2]
    max_pw = int(cw * float(rng.uniform(0.58, 0.78)))
    max_ph = int(ch * float(rng.uniform(0.46, 0.62)))
    sc = min(max_pw / float(max(1, tw)), max_ph / float(max(1, th)))
    nw, nh = max(64, int(round(tw * sc))), max(64, int(round(th * sc)))
    patch = cv2.resize(text_patch_bgr, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC)

    # Synthesize authentic woven brown papyrus fiber texture (orthogonal horizontal & vertical reeds!)
    h_reeds = fbm2d(nh, nw, rng, base_grid=10, octaves=4, anisotropy=(6.0, 0.4))
    v_reeds = fbm2d(nh, nw, rng, base_grid=12, octaves=3, anisotropy=(0.45, 5.5))
    weave = 0.65 * h_reeds + 0.35 * v_reeds
    # Warm ochre-brown papyrus palette (BGR: R > G > B)
    base_pap = np.array([float(rng.uniform(86, 112)), float(rng.uniform(124, 152)), float(rng.uniform(158, 186))], dtype=np.float32)
    pap_bg = np.clip(base_pap.reshape(1, 1, 3) * (0.76 + 0.44 * weave[:, :, None]), 35, 225)

    # Extract ink darkness from input text patch and composite onto woven papyrus in Beer-Lambert space
    p_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p_bg = cv2.GaussianBlur(cv2.dilate(p_gray, np.ones((7, 7), np.uint8)), (31, 31), 0)
    ink_od = np.clip((p_bg - p_gray) / np.maximum(45.0, p_bg * 0.68), 0.0, 1.0)
    ink_od = np.where(ink_od > 0.14, ink_od * float(rng.uniform(0.68, 0.92)), 0.0).astype(np.float32)
    pap_with_ink = _blend_beer_lambert(pap_bg.astype(np.uint8), ink_od, (34.0, 42.0, 50.0), max_alpha=0.88)

    # Ragged fibrous torn papyrus boundary mask (preserves central text region!)
    mask = np.full((nh, nw), 255, dtype=np.uint8)
    edge_j = (smooth_noise_1d(nw, rng, n_waves=(6.0, 18.0), n_terms=5) * min(22, nh * 0.07)).astype(np.int32)
    edge_b = (smooth_noise_1d(nw, rng, n_waves=(6.0, 18.0), n_terms=5) * min(22, nh * 0.07)).astype(np.int32)
    edge_l = (smooth_noise_1d(nh, rng, n_waves=(6.0, 18.0), n_terms=5) * min(26, nw * 0.06)).astype(np.int32)
    edge_r = (smooth_noise_1d(nh, rng, n_waves=(6.0, 18.0), n_terms=5) * min(26, nw * 0.06)).astype(np.int32)
    for x in range(nw):
        mask[: max(1, edge_j[x]), x] = 0
        mask[nh - max(1, edge_b[x]) :, x] = 0
    for y in range(nh):
        mask[y, : max(1, edge_l[y])] = 0
        mask[y, nw - max(1, edge_r[y]) :] = 0

    x0 = (cw - nw) // 2 + int(rng.integers(-cw // 16, cw // 16 + 1))
    y0 = int(ch * float(rng.uniform(0.06, 0.14)))
    x0 = max(24, min(cw - nw - 24, x0))
    y0 = max(20, min(int(ch * 0.72) - nh, y0))

    # Subtle drop shadow under mounted papyrus + composite fragment onto cream board
    roi = canvas[y0 : y0 + nh, x0 : x0 + nw]
    m_bool = mask > 0
    roi[m_bool] = pap_with_ink[m_bool]
    canvas[y0 : y0 + nh, x0 : x0 + nw] = roi

    # Place crisp white printed decoy museum shelfmark sticker in bottom 22% (ZERO GT baselines!)
    tag_w = int(cw * float(rng.uniform(0.24, 0.36)))
    tag_h = int(ch * float(rng.uniform(0.11, 0.16)))
    tx0 = (cw - tag_w) // 2 + int(rng.integers(-cw // 12, cw // 12 + 1))
    ty0 = min(ch - tag_h - 14, max(y0 + nh + 24, int(ch * 0.78)))
    # Slight grey card drop-shadow
    cv2.rectangle(canvas, (tx0 - 3, ty0 - 2), (tx0 + tag_w + 4, ty0 + tag_h + 4), (196, 200, 204), -1)
    cv2.rectangle(canvas, (tx0, ty0), (tx0 + tag_w, ty0 + tag_h), (244, 245, 246), -1)
    pref = str(rng.choice(["K", "A. P.", "G"]))
    num = int(rng.integers(100, 39999))
    barcode = f"+Z{int(rng.integers(100000000, 999999999))}"
    f_sc = max(0.65, tag_w / 460.0)
    cv2.putText(canvas, f"{pref} {num:05d} (R/V)", (tx0 + 24, ty0 + int(tag_h * 0.46)), cv2.FONT_HERSHEY_COMPLEX, f_sc, (28, 28, 30), 2, cv2.LINE_AA)
    cv2.putText(canvas, barcode, (tx0 + 36, ty0 + int(tag_h * 0.80)), cv2.FONT_HERSHEY_COMPLEX, f_sc * 0.88, (34, 34, 36), 2, cv2.LINE_AA)

    return canvas, {
        "paste_offset": [int(x0), int(y0)],
        "paste_size": [int(nw), int(nh)],
        "scale": round(sc, 4),
        "tag_box": [int(tx0), int(ty0), int(tx0 + tag_w), int(ty0 + tag_h)],
    }
