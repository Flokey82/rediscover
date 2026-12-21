"""Wave 7+ Professional Archival Defects, 3D Fold/Curl Physics & Non-Text Elements.

100% pure NumPy / OpenCV / PIL and completely decoupled from `rediscover.ocr.synthetic`
so it runs safely on CPU alongside any active Kraken training.

Implements 6 high-impact real-world historical digitization & physical-degradation families
derived from our commercial/academic synthetic document survey (Augraphy, DocCreator,
Genalog, SynthDoG, Doc3D/UVDoc):

  1. `apply_quill_dynamics_and_feathering`:
       Anisotropic capillary ink wicking along horizontal paper fibers + cyclic
       quill dip-and-fade ink depletion across each text line.
  2. `apply_palimpsest_undertext` & `apply_iron_gall_pinholes`:
       Scraped-off 90-deg / shifted older hand rendered at 8-20% opacity beneath the
       primary script (never emitted as foreground PAGE-XML baselines) + distance-
       transform-guided iron-gall acid burn-through pinholes at thick ink junctions.
  3. `apply_nontext_manuscript_elements`:
       Collision-checked negative zones for BLLA — ruled apothecary/abjad ledger
       grids, circular astrological/medical diagrams (Sphere of Apuleius), and
       hand-ruled vermilion/iron-gall frame borders & marginal brackets.
  4. `apply_conservation_artifacts`:
       Translucent Japanese tissue / cellophane repair tape strips, charred/scorched
       outer borders, glass-platen specular glare hotspots, book-cradle hold-down
       straps, museum Macbeth color-checker bars, and faint archival pencil shelfmarks.
  5. `apply_3d_normal_lighting_and_curl`:
       Pure-NumPy 3D heightfield `Z(x, y)` (book-spine gutter + fold ridges +
       parchment cockling) with exact surface-normal raking studio lighting AND
       analytic invertible 3D perspective/gutter page curl that warps both image
       pixels (`cv2.remap`) and every `PlacedLine` baseline/polygon to `< 0.5 px`.
  6. `apply_microfilm_artifacts`:
       Vertical microfilm emulsion scratches & fine dust hairs, harsh photocopy /
       adaptive-binarization stroke dropout (hollowed thick strokes, broken hairlines,
       edge pepper speckles), and low-DPI JPEG DCT / halftone micro-ringing.
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable, Sequence

import cv2
import numpy as np

ARCHIVAL_DEFECT_PROFILES: tuple[str, ...] = ("none", "light", "auto", "heavy")

ARCHIVAL_DEFECT_FAMILIES: tuple[str, ...] = (
    "quill_feathering",
    "palimpsest_undertext",
    "iron_gall_pinholes",
    "nontext_elements",
    "conservation_artifacts",
    "normal_lighting_3d_curl",
    "microfilm_artifacts",
)


def _smooth_noise_field(
    w: int,
    h: int,
    np_rng: np.random.Generator,
    cell_x: int = 96,
    cell_y: int = 96,
) -> np.ndarray:
    """Zero-mean unit-std smooth 2D float32 noise field."""
    gw = max(4, w // max(8, cell_x))
    gh = max(4, h // max(8, cell_y))
    raw = np_rng.normal(0.0, 1.0, size=(gh, gw)).astype(np.float32)
    field = cv2.resize(raw, (w, h), interpolation=cv2.INTER_CUBIC)
    std = float(np.std(field))
    return (field - float(np.mean(field))) / max(1e-5, std)


# ---------------------------------------------------------------------------
# 1. Anisotropic Capillary Ink Feathering & Quill Pressure Dynamics
# ---------------------------------------------------------------------------


def apply_quill_dynamics_and_feathering(
    ink_alpha: np.ndarray,
    rng: random.Random,
    *,
    feather_strength: float | None = None,
    depletion_depth: float | None = None,
    enable_feather: bool = True,
    enable_depletion: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply anisotropic capillary fiber feathering + cyclic quill dip-and-fade to crop-local ink alpha.

    Operates in line-local coordinates (before full-page rotation) so capillary wicking tracks
    horizontal paper fibers along the writing direction and quill dip cycles span 3-6 words.
    Background pixels with `ink_alpha == 0` remain strictly `0.0` outside tiny stroke-adjacent halos
    so zero crop-box seams are ever introduced.
    """
    h, w = ink_alpha.shape[:2]
    if h < 4 or w < 8 or not np.any(ink_alpha > 1e-4):
        return ink_alpha, {"applied": False}

    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    out = ink_alpha.astype(np.float32, copy=True)
    meta: dict[str, Any] = {"applied": True}

    if enable_feather:
        f_str = float(feather_strength if feather_strength is not None else rng.uniform(0.10, 0.26))
        f_str = max(0.0, min(0.55, f_str))
        # Anisotropic blur: wider horizontally along rag/papyrus fibers than vertically
        sig_x = rng.uniform(1.15, 2.25)
        sig_y = rng.uniform(0.35, 0.72)
        wicked = cv2.GaussianBlur(out, (0, 0), sigmaX=sig_x, sigmaY=sig_y)
        # Modulate wicking by fine horizontal fiber micro-variation so bleeding looks fibrous, not uniform blur
        fiber_mod = cv2.resize(
            np_rng.uniform(0.45, 1.35, size=(max(4, h // 2), max(4, w // 14))).astype(np.float32),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        # Only add soft halo tightly near real strokes (strictly zero far from ink -> zero crop box seam!)
        halo = np.clip((wicked * fiber_mod - 0.045) * f_str, 0.0, 0.48)
        out = np.clip(np.maximum(out, out * 0.92 + halo), 0.0, 1.0)
        meta["feather_strength"] = round(f_str, 3)
        meta["feather_sigma_xy"] = [round(sig_x, 2), round(sig_y, 2)]

    if enable_depletion and w >= 48:
        depth = float(depletion_depth if depletion_depth is not None else rng.uniform(0.14, 0.34))
        depth = max(0.0, min(0.55, depth))
        period = rng.uniform(max(75.0, w * 0.22), max(130.0, w * 0.58))
        phase = rng.uniform(0.0, period)
        xs = np.arange(w, dtype=np.float32)
        # Smooth sawtooth: freshly dipped (high density) -> gradual depletion -> soft re-dip transition
        cycle = ((xs + phase) % period) / max(1.0, period)
        # Soft ramp up on the first 8% of each cycle so re-dip never causes a hard vertical seam
        dip_gain = np.where(
            cycle < 0.08,
            (1.0 - depth) + (depth + 0.08) * (cycle / 0.08),
            1.08 - (depth + 0.08) * ((cycle - 0.08) / 0.92),
        ).astype(np.float32)
        # Slight hand pressure micro-wobble along the line
        wobble = cv2.GaussianBlur(
            np_rng.normal(0.0, 0.035, size=(1, w)).astype(np.float32),
            (15, 1),
            3.0,
        )[0]
        gain_1d = np.clip(dip_gain + wobble, 0.45, 1.15)
        out = np.clip(out * gain_1d[None, :], 0.0, 1.0)
        # Slight dry-nib granularity where quill is most depleted
        dry_zone = np.clip((0.86 - gain_1d) * 2.2, 0.0, 1.0)[None, :]
        if float(np.max(dry_zone)) > 0.05:
            dry_grain = np_rng.uniform(0.76, 1.04, size=(h, w)).astype(np.float32)
            out = np.clip(out * (1.0 - dry_zone * (1.0 - dry_grain)), 0.0, 1.0)
        meta["depletion_depth"] = round(depth, 3)
        meta["dip_period_px"] = round(period, 1)

    return out, meta


# ---------------------------------------------------------------------------
# 2. True Palimpsest Undertext & Iron-Gall Corrosion Pinholes
# ---------------------------------------------------------------------------


def apply_palimpsest_undertext(
    canvas: np.ndarray,
    line_bank: Sequence[Any],
    safe_rect: tuple[int, int, int, int],
    rng: random.Random,
    *,
    extract_ink_fn: Callable[..., np.ndarray],
    exclude_origin: str | None = None,
    opacity_range: tuple[float, float] = (0.09, 0.19),
    n_lines: int | None = None,
) -> dict[str, Any]:
    """Composite scraped-off 90-deg or shifted older script beneath primary text (in-place).

    Crucially, palimpsest lines are NEVER emitted to PAGE-XML or `occupied_mask` so
    segmentation models learn to ignore faint scraped undertext rather than hallucinating
    spurious baselines.
    """
    if not line_bank:
        return {"applied": False}

    sx0, sy0, sx1, sy1 = safe_rect
    sw, sh = sx1 - sx0, sy1 - sy0
    if sw < 120 or sh < 120:
        return {"applied": False}

    # Prefer a distinct origin for the scraped undertext (authentic palimpsest reuse!)
    alt_pool = [ln for ln in line_bank if getattr(ln, "origin_id", None) != exclude_origin]
    pool = alt_pool if len(alt_pool) >= 3 else list(line_bank)
    if not pool:
        return {"applied": False}

    H_c, W_c = canvas.shape[:2]
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))

    # Classical medieval palimpsests most often rotate the parchment 90 deg (sometimes 180 deg / offset)
    pal_angle = rng.choice([90.0, -90.0, 90.0, -90.0, 180.0])
    perp = abs(abs(pal_angle) - 90.0) < 10.0
    count = int(n_lines if n_lines is not None else rng.randint(5, 9))
    base_opacity = rng.uniform(opacity_range[0], opacity_range[1])

    # Build patchy pumice-scraping erasure mask so parts of the undertext are rubbed away unevenly
    scrape_field = _smooth_noise_field(W_c, H_c, np_rng, cell_x=rng.randint(110, 210), cell_y=rng.randint(110, 210))
    scrape_survival = np.clip((scrape_field + 0.65) / 1.55, 0.12, 1.0).astype(np.float32)

    # Washed-out warm ochre / scraped iron-gall sepia pigment in BGR
    pal_bgr = np.array(
        [rng.uniform(76.0, 108.0), rng.uniform(96.0, 130.0), rng.uniform(118.0, 154.0)],
        dtype=np.float32,
    )

    under_alpha = np.zeros((H_c, W_c), dtype=np.float32)
    placed_cnt = 0
    used_origins: set[str] = set()

    if perp:
        span_primary = sw
        step = span_primary / float(max(1, count + 1))
    else:
        span_primary = sh
        step = span_primary / float(max(1, count + 1))

    for i in range(count):
        ln = pool[rng.randrange(len(pool))]
        img_bgr = getattr(ln, "image_bgr", None)
        if img_bgr is None or img_bgr.size == 0:
            continue
        lh, lw = img_bgr.shape[:2]
        if lh < 8 or lw < 24:
            continue

        alpha_src = extract_ink_fn(img_bgr)
        # Soften slightly to emulate pumice abrasion + aged ink diffusion into parchment fibers
        alpha_src = cv2.GaussianBlur(alpha_src, (3, 3), 0.75)

        target_len = (sh * rng.uniform(0.68, 0.90)) if perp else (sw * rng.uniform(0.68, 0.90))
        target_h = rng.uniform(34.0, 56.0)
        sc = max(0.25, min(1.8, min(target_len / float(max(1, lw)), target_h / float(max(1, lh)))))

        if perp:
            cx = sx0 + (i + 1) * step + rng.uniform(-10.0, 10.0)
            cy = (sy0 + sy1) * 0.5 + rng.uniform(-sh * 0.08, sh * 0.08)
        else:
            cx = (sx0 + sx1) * 0.5 + rng.uniform(-sw * 0.08, sw * 0.08)
            cy = sy0 + (i + 1) * step + rng.uniform(-10.0, 10.0)

        ang = pal_angle + rng.uniform(-2.2, 2.2)
        M = cv2.getRotationMatrix2D(((lw - 1) * 0.5, (lh - 1) * 0.5), ang, sc)
        M[0, 2] += cx - (lw - 1) * 0.5
        M[1, 2] += cy - (lh - 1) * 0.5

        warped_a = cv2.warpAffine(
            alpha_src,
            M,
            (W_c, H_c),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        line_op = base_opacity * rng.uniform(0.72, 1.25)
        under_alpha = np.maximum(under_alpha, warped_a * line_op)
        placed_cnt += 1
        if getattr(ln, "origin_id", None):
            used_origins.add(str(ln.origin_id))

    if placed_cnt == 0:
        return {"applied": False}

    # Apply patchy scraping survival and confine neatly inside safe_rect with feathered edge
    sheet_mask = np.zeros((H_c, W_c), dtype=np.float32)
    sheet_mask[sy0:sy1, sx0:sx1] = 1.0
    sheet_mask = cv2.GaussianBlur(sheet_mask, (15, 15), 4.0)
    eff_a = np.clip(under_alpha * scrape_survival * sheet_mask, 0.0, 0.24)

    nz = eff_a > 1e-4
    if np.any(nz):
        c_f = canvas.astype(np.float32)
        pigment = np.minimum(c_f, pal_bgr[None, None, :] * (0.55 + 0.45 * (c_f / 255.0)))
        a3 = eff_a[:, :, None]
        blended = c_f * (1.0 - a3) + pigment * a3
        canvas[nz] = np.clip(np.round(blended[nz]), 0, 255).astype(np.uint8)

    return {
        "applied": True,
        "palimpsest_angle_deg": float(pal_angle),
        "lines_composited": placed_cnt,
        "base_opacity": round(float(base_opacity), 3),
        "origins": sorted(used_origins),
    }


def apply_iron_gall_pinholes(
    canvas: np.ndarray,
    fg_ink_mask: np.ndarray,
    rng: random.Random,
    *,
    max_pinholes: int = 14,
    backing_bgr: tuple[int, int, int] = (34, 36, 40),
) -> dict[str, Any]:
    """Punch realistic acid-burn-through pinholes at the thickest iron-gall ink junctions (in-place)."""
    if fg_ink_mask is None or fg_ink_mask.shape[:2] != canvas.shape[:2]:
        return {"applied": False, "pinholes": 0}

    h, w = canvas.shape[:2]
    ink_bin = (fg_ink_mask > 0.42).astype(np.uint8)
    if int(np.count_nonzero(ink_bin)) < 60:
        return {"applied": False, "pinholes": 0}

    dist = cv2.distanceTransform(ink_bin, cv2.DIST_L2, 3)
    # Thickest ink junctions / pools where sulfuric acid concentrates
    thresh = max(1.35, float(np.percentile(dist[ink_bin > 0], 88)))
    cand_ys, cand_xs = np.nonzero(dist >= thresh)
    if cand_ys.size < 4:
        return {"applied": False, "pinholes": 0}

    n_target = rng.randint(max(2, max_pinholes // 3), max(3, max_pinholes))
    idxs = list(range(int(cand_ys.size)))
    rng.shuffle(idxs)

    chosen: list[tuple[int, int]] = []
    min_dist2 = 28 * 28
    for idx in idxs:
        if len(chosen) >= n_target:
            break
        px, py = int(cand_xs[idx]), int(cand_ys[idx])
        if px < 10 or px >= w - 10 or py < 10 or py >= h - 10:
            continue
        if any((px - ox) ** 2 + (py - oy) ** 2 < min_dist2 for ox, oy in chosen):
            continue
        chosen.append((px, py))

    if not chosen:
        return {"applied": False, "pinholes": 0}

    out = canvas.astype(np.float32)
    back_col = np.array(backing_bgr, dtype=np.float32)
    halo_col = np.array([34.0, 52.0, 74.0], dtype=np.float32)  # dark oxidized brown rim

    for px, py in chosen:
        rx = rng.uniform(1.5, 4.2)
        ry = rng.uniform(1.2, 3.4)
        ang = rng.uniform(0.0, math.pi)
        pad = int(math.ceil(max(rx, ry))) + 5
        y0, y1 = max(0, py - pad), min(h, py + pad + 1)
        x0, x1 = max(0, px - pad), min(w, px + pad + 1)
        gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx = gx - float(px)
        dy = gy - float(py)
        ca, sa = math.cos(ang), math.sin(ang)
        ux = (dx * ca + dy * sa) / max(0.8, rx)
        uy = (-dx * sa + dy * ca) / max(0.8, ry)
        theta = np.arctan2(uy, ux)
        # Organic ragged acid-eaten perimeter
        jag = 1.0 + 0.22 * np.sin(3.0 * theta + rng.uniform(0, 6.28)) + 0.14 * np.cos(5.0 * theta + rng.uniform(0, 6.28))
        r_eff = np.sqrt(ux * ux + uy * uy) / np.clip(jag, 0.65, 1.35)

        # Oxidized iron-gall corrosion rim (1.0 < r_eff < 1.85)
        rim = np.exp(-0.5 * ((r_eff - 1.15) / 0.36) ** 2) * rng.uniform(0.45, 0.75)
        patch = out[y0:y1, x0:x1]
        patch = patch * (1.0 - rim[:, :, None]) + halo_col[None, None, :] * rim[:, :, None]

        # Punched-through hole interior (r_eff <= 1.0)
        hole = np.clip((1.05 - r_eff) * 4.5, 0.0, 1.0)
        # Slight color jitter inside hole
        hcol = np.clip(back_col + rng.uniform(-6.0, 8.0), 10.0, 95.0)
        patch = patch * (1.0 - hole[:, :, None]) + hcol[None, None, :] * hole[:, :, None]
        out[y0:y1, x0:x1] = patch

    canvas[:] = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return {"applied": True, "pinholes": len(chosen)}


# ---------------------------------------------------------------------------
# 3. Non-Text Manuscript Elements (BLLA Negative / Diagram / Table Distractors)
# ---------------------------------------------------------------------------


def _find_free_rect(
    occupied_mask: np.ndarray,
    safe_rect: tuple[int, int, int, int],
    box_w: int,
    box_h: int,
    rng: random.Random,
    *,
    trials: int = 45,
) -> tuple[int, int] | None:
    """Find a collision-free `(x0, y0)` top-left inside `safe_rect` where `occupied_mask == 0`."""
    sx0, sy0, sx1, sy1 = safe_rect
    max_x = sx1 - box_w - 6
    max_y = sy1 - box_h - 6
    if max_x <= sx0 + 6 or max_y <= sy0 + 6:
        return None
    # Deterministic candidate corners + random interior probes
    candidates: list[tuple[int, int]] = [
        (sx0 + 10, sy1 - box_h - 10),
        (sx1 - box_w - 10, sy1 - box_h - 10),
        (sx0 + 10, sy0 + 10),
        (sx1 - box_w - 10, sy0 + 10),
    ]
    rng.shuffle(candidates)
    for _ in range(trials):
        candidates.append((rng.randint(sx0 + 8, max_x), rng.randint(sy0 + 8, max_y)))
    for x0, y0 in candidates:
        roi = occupied_mask[y0 : y0 + box_h, x0 : x0 + box_w]
        if int(np.count_nonzero(roi)) == 0:
            return x0, y0
    return None


def _draw_wobbly_line(
    layer: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int],
    thickness: int,
    rng: random.Random,
    *,
    wobble_px: float = 1.6,
) -> None:
    """Draw a hand-ruled slightly wobbly medieval pen line."""
    dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n_seg = max(3, int(dist / 24.0))
    pts = []
    for i in range(n_seg + 1):
        t = i / float(n_seg)
        jx = 0.0 if (i == 0 or i == n_seg) else rng.uniform(-wobble_px, wobble_px)
        jy = 0.0 if (i == 0 or i == n_seg) else rng.uniform(-wobble_px, wobble_px)
        pts.append((int(round(p0[0] + t * (p1[0] - p0[0]) + jx)), int(round(p0[1] + t * (p1[1] - p0[1]) + jy))))
    cv2.polylines(layer, [np.asarray(pts, dtype=np.int32)], False, color, thickness, lineType=cv2.LINE_AA)


def apply_nontext_manuscript_elements(
    canvas: np.ndarray,
    occupied_mask: np.ndarray,
    safe_rect: tuple[int, int, int, int],
    rng: random.Random,
    *,
    substrate_kind: str = "water_tidemark_rag",
    elements: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Draw collision-checked non-text medieval manuscript elements (negative BLLA training zones).

    Supported element kinds:
      - `ledger_grid`: hand-ruled apothecary / abjad table with small non-text tally marks
      - `circular_diagram`: concentric astrological / medical wheel (Sphere of Apuleius)
      - `rubricated_border`: double-ruled medieval page border + marginal decorative brackets
    Never creates `TextLine` baselines; marks `occupied_mask` for placed diagrams/tables.
    """
    H_c, W_c = canvas.shape[:2]
    sx0, sy0, sx1, sy1 = safe_rect
    sw, sh = sx1 - sx0, sy1 - sy0
    if sw < 180 or sh < 180:
        return {"applied": False, "elements": []}

    is_bw = substrate_kind == "bw_microfilm_scan"
    ink_dark = (42, 42, 42) if is_bw else (48, 62, 82)
    ink_rubric = (64, 64, 64) if is_bw else (46, 56, 152)

    if elements is None:
        pool = ["rubricated_border", "circular_diagram", "ledger_grid"]
        chosen = rng.sample(pool, k=rng.randint(1, 2))
    else:
        chosen = list(elements)

    # Render onto a soft pigment overlay so strokes blend naturally into parchment grain
    overlay = canvas.copy()
    applied_list: list[dict[str, Any]] = []

    for kind in chosen:
        if kind == "rubricated_border":
            pad = rng.randint(6, 14)
            bx0, by0 = max(4, sx0 - pad), max(4, sy0 - pad)
            bx1, by1 = min(W_c - 5, sx1 + pad), min(H_c - 5, sy1 + pad)
            col = ink_rubric if rng.random() < 0.65 else ink_dark
            gap = rng.randint(5, 9)
            # Outer + inner hand-ruled double frame
            for off in (0, gap):
                x0, y0, x1, y1 = bx0 + off, by0 + off, bx1 - off, by1 - off
                if x1 - x0 < 80 or y1 - y0 < 80:
                    continue
                _draw_wobbly_line(overlay, (x0, y0), (x1, y0), col, 2 if off == 0 else 1, rng, wobble_px=1.4)
                _draw_wobbly_line(overlay, (x1, y0), (x1, y1), col, 2 if off == 0 else 1, rng, wobble_px=1.4)
                _draw_wobbly_line(overlay, (x1, y1), (x0, y1), col, 2 if off == 0 else 1, rng, wobble_px=1.4)
                _draw_wobbly_line(overlay, (x0, y1), (x0, y0), col, 2 if off == 0 else 1, rng, wobble_px=1.4)
            # Corner floral/cross finials
            for cx, cy in ((bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)):
                cv2.circle(overlay, (cx, cy), 4, col, 1, lineType=cv2.LINE_AA)
            applied_list.append({"kind": "rubricated_border", "bbox": [bx0, by0, bx1, by1]})

        elif kind == "circular_diagram":
            rad = rng.randint(52, min(92, max(56, min(sw, sh) // 6)))
            box = rad * 2 + 16
            spot = _find_free_rect(occupied_mask, safe_rect, box, box, rng)
            if spot is None:
                continue
            cx = spot[0] + box // 2
            cy = spot[1] + box // 2
            col_outer = ink_rubric if rng.random() < 0.55 else ink_dark
            # Concentric hand-drawn slightly elliptical rings
            for frac, col_r, th in ((1.0, col_outer, 2), (0.72, ink_dark, 1), (0.36, col_outer, 1)):
                rr = max(8, int(round(rad * frac)))
                pts = []
                for k in range(36):
                    ang = 2.0 * math.pi * (k / 36.0)
                    r_j = rr + rng.uniform(-1.4, 1.4)
                    pts.append((int(round(cx + r_j * math.cos(ang))), int(round(cy + r_j * math.sin(ang)))))
                cv2.polylines(overlay, [np.asarray(pts, dtype=np.int32)], True, col_r, th, lineType=cv2.LINE_AA)
            # Radial zodiac / medical sector spokes
            n_spokes = rng.choice([6, 8, 12])
            ang0 = rng.uniform(0.0, math.pi)
            for k in range(n_spokes):
                a = ang0 + 2.0 * math.pi * (k / float(n_spokes))
                p_in = (cx + rad * 0.36 * math.cos(a), cy + rad * 0.36 * math.sin(a))
                p_out = (cx + rad * 1.0 * math.cos(a), cy + rad * 1.0 * math.sin(a))
                _draw_wobbly_line(overlay, p_in, p_out, ink_dark, 1, rng, wobble_px=0.9)
                # Tiny decorative dot/cross inside each ring sector (non-text visual symbol)
                a_mid = a + math.pi / float(n_spokes)
                dx_m = int(round(cx + rad * 0.54 * math.cos(a_mid)))
                dy_m = int(round(cy + rad * 0.54 * math.sin(a_mid)))
                cv2.circle(overlay, (dx_m, dy_m), 2, col_outer, -1, lineType=cv2.LINE_AA)
            cv2.circle(occupied_mask, (cx, cy), rad + 8, 255, -1)
            applied_list.append({"kind": "circular_diagram", "center": [cx, cy], "radius": rad})

        elif kind == "ledger_grid":
            gw = rng.randint(130, min(250, max(140, sw // 3)))
            gh = rng.randint(100, min(210, max(110, sh // 5)))
            spot = _find_free_rect(occupied_mask, safe_rect, gw + 12, gh + 12, rng)
            if spot is None:
                continue
            gx0, gy0 = spot[0] + 6, spot[1] + 6
            gx1, gy1 = gx0 + gw, gy0 + gh
            n_cols = rng.randint(3, 5)
            n_rows = rng.randint(3, 6)
            col_grid = ink_rubric if rng.random() < 0.4 else ink_dark
            # Outer box + internal hand-ruled grid
            for ci in range(n_cols + 1):
                x = gx0 + (gw * ci) / float(n_cols)
                _draw_wobbly_line(overlay, (x, gy0), (x, gy1), col_grid, 2 if ci in (0, n_cols) else 1, rng, wobble_px=1.1)
            for ri in range(n_rows + 1):
                y = gy0 + (gh * ri) / float(n_rows)
                _draw_wobbly_line(overlay, (gx0, y), (gx1, y), col_grid, 2 if ri in (0, n_rows) else 1, rng, wobble_px=1.1)
            # Small non-text tally marks / apothecary dots inside cells
            cell_w = gw / float(n_cols)
            cell_h = gh / float(n_rows)
            for ri in range(n_rows):
                for ci in range(n_cols):
                    if rng.random() < 0.45:
                        cx = int(round(gx0 + (ci + 0.5) * cell_w))
                        cy = int(round(gy0 + (ri + 0.5) * cell_h))
                        sym = rng.choice(["dot", "cross", "slash"])
                        if sym == "dot":
                            cv2.circle(overlay, (cx, cy), 2, ink_dark, -1, lineType=cv2.LINE_AA)
                        elif sym == "cross":
                            cv2.line(overlay, (cx - 4, cy), (cx + 4, cy), ink_dark, 1, lineType=cv2.LINE_AA)
                            cv2.line(overlay, (cx, cy - 4), (cx, cy + 4), ink_dark, 1, lineType=cv2.LINE_AA)
                        else:
                            cv2.line(overlay, (cx - 4, cy + 3), (cx + 4, cy - 3), ink_dark, 1, lineType=cv2.LINE_AA)
            cv2.rectangle(occupied_mask, (gx0 - 4, gy0 - 4), (gx1 + 4, gy1 + 4), 255, -1)
            applied_list.append({"kind": "ledger_grid", "bbox": [gx0, gy0, gx1, gy1], "rows": n_rows, "cols": n_cols})

    if not applied_list:
        return {"applied": False, "elements": []}

    # Blend gently so parchment fiber texture shows through the drawn rules & diagrams,
    # and naturally clip borders/diagrams at torn dark-cradle cutouts rather than drawing into thin air!
    alpha_blend = rng.uniform(0.58, 0.78)
    blended = cv2.addWeighted(canvas, 1.0 - alpha_blend, overlay, alpha_blend, 0.0)
    gray_c = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    on_leaf = gray_c > 72
    canvas[on_leaf] = blended[on_leaf]
    return {"applied": True, "elements": applied_list}


# ---------------------------------------------------------------------------
# 4. Conservation & Museum-Digitization Artifacts
# ---------------------------------------------------------------------------


def apply_conservation_artifacts(
    canvas: np.ndarray,
    safe_rect: tuple[int, int, int, int],
    rng: random.Random,
    *,
    occupied_mask: np.ndarray | None = None,
    framing_mode: str = "dark_cradle",
    substrate_kind: str = "water_tidemark_rag",
    artifacts: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Apply museum conservation & digitization artifacts (tape, scorch, glare, straps, color bar, shelfmark)."""
    H_c, W_c = canvas.shape[:2]
    sx0, sy0, sx1, sy1 = safe_rect
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    is_bw = substrate_kind == "bw_microfilm_scan"

    if artifacts is None:
        cands = ["repair_tape", "glass_glare", "cradle_straps", "color_bar_and_shelfmark"]
        if not is_bw and framing_mode in {"dark_cradle", "cudl_blue_mat", "full_parchment"}:
            cands.append("scorched_edge")
        chosen = rng.sample(cands, k=rng.randint(1, 2))
    else:
        chosen = list(artifacts)

    applied: list[dict[str, Any]] = []
    out = canvas.astype(np.float32)

    for art in chosen:
        if art == "repair_tape":
            # 1-2 translucent Japanese tissue / cellophane conservation tape strips across margins/tears
            n_strips = rng.randint(1, 2)
            strip_infos = []
            for _ in range(n_strips):
                tw = rng.randint(95, 220)
                th = rng.randint(24, 44)
                # Anchor near a leaf edge or corner where real tears are mended
                edge = rng.choice(["left", "right", "top", "bottom"])
                if edge == "left":
                    cx = rng.uniform(max(20, sx0 - 10), sx0 + 90)
                    cy = rng.uniform(sy0 + 80, sy1 - 80)
                    ang = rng.uniform(-25.0, 25.0)
                elif edge == "right":
                    cx = rng.uniform(sx1 - 90, min(W_c - 20, sx1 + 10))
                    cy = rng.uniform(sy0 + 80, sy1 - 80)
                    ang = rng.uniform(-25.0, 25.0)
                elif edge == "top":
                    cx = rng.uniform(sx0 + 100, sx1 - 100)
                    cy = rng.uniform(max(20, sy0 - 10), sy0 + 70)
                    ang = rng.uniform(65.0, 115.0)
                else:
                    cx = rng.uniform(sx0 + 100, sx1 - 100)
                    cy = rng.uniform(sy1 - 70, min(H_c - 20, sy1 + 10))
                    ang = rng.uniform(65.0, 115.0)

                # Local strip mask via rotated rectangle
                box = cv2.boxPoints(((cx, cy), (float(tw), float(th)), ang)).astype(np.int32)
                mask = np.zeros((H_c, W_c), dtype=np.uint8)
                cv2.fillPoly(mask, [box], 255)
                # Subtle wavy tear crack running down center of strip underneath the tape
                rad = math.radians(ang)
                p0 = (int(cx - 0.36 * tw * math.cos(rad)), int(cy - 0.36 * tw * math.sin(rad)))
                p1 = (int(cx + 0.36 * tw * math.cos(rad)), int(cy + 0.36 * tw * math.sin(rad)))
                tear_m = np.zeros((H_c, W_c), dtype=np.uint8)
                cv2.line(tear_m, p0, p1, 255, 1, lineType=cv2.LINE_AA)
                out[tear_m > 0] *= 0.72

                # Semi-opaque warm Japanese tissue or slightly glossy cellophane sheen
                is_tissue = rng.random() < 0.65
                tape_col = (
                    np.array([218.0, 224.0, 232.0], dtype=np.float32)
                    if (is_tissue and not is_bw)
                    else np.array([224.0, 228.0, 226.0], dtype=np.float32)
                )
                alpha_base = rng.uniform(0.24, 0.38) if is_tissue else rng.uniform(0.14, 0.24)
                soft_m = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (5, 5), 1.0)
                # Edge specular highlight along tape perimeter
                edge_rim = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32) / 255.0
                # Slight fibrous texture inside Japanese tissue
                fib = np_rng.normal(0.0, 4.5 if is_tissue else 1.5, size=(H_c, W_c, 1)).astype(np.float32)
                a = (soft_m * alpha_base)[:, :, None]
                out = out * (1.0 - a) + np.clip(tape_col[None, None, :] + fib, 0, 255) * a
                out += (edge_rim * (14.0 if not is_tissue else 7.0))[:, :, None]
                strip_infos.append({"kind": "japanese_tissue" if is_tissue else "cellophane", "center": [round(cx, 1), round(cy, 1)]})
            applied.append({"kind": "repair_tape", "strips": strip_infos})

        elif art == "scorched_edge":
            # Charred / scorched dark-gradient burnt edge strictly outside occupied text!
            side = rng.choice(["top", "bottom", "left", "right"])
            depth_px = rng.uniform(22.0, 52.0)
            yy, xx = np.mgrid[0:H_c, 0:W_c].astype(np.float32)
            # Smooth wavy organic burn front
            if side in {"top", "bottom"}:
                wave = (
                    0.35 * depth_px * np.sin(2.0 * math.pi * xx / rng.uniform(220.0, 460.0) + rng.uniform(0, 6.28))
                    + 0.18 * depth_px * np.cos(2.0 * math.pi * xx / rng.uniform(90.0, 170.0) + rng.uniform(0, 6.28))
                )
                d = (yy - sy0 + 18.0 + wave) if side == "top" else ((sy1 + 18.0) - yy + wave)
            else:
                wave = (
                    0.35 * depth_px * np.sin(2.0 * math.pi * yy / rng.uniform(220.0, 460.0) + rng.uniform(0, 6.28))
                    + 0.18 * depth_px * np.cos(2.0 * math.pi * yy / rng.uniform(90.0, 170.0) + rng.uniform(0, 6.28))
                )
                d = (xx - sx0 + 18.0 + wave) if side == "left" else ((sx1 + 18.0) - xx + wave)

            # Restrict scorch away from GT text pixels if occupied_mask is provided
            protect = np.ones((H_c, W_c), dtype=np.float32)
            if occupied_mask is not None and np.any(occupied_mask > 0):
                occ_dil = cv2.dilate((occupied_mask > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
                protect = 1.0 - cv2.GaussianBlur(occ_dil.astype(np.float32), (19, 19), 5.0)

            # Multi-stage thermal gradient: amber brown -> dark umber -> charred rim
            t_amber = np.clip(1.0 - d / (depth_px * 1.65), 0.0, 1.0) * protect
            t_char = np.clip(1.0 - d / (depth_px * 0.58), 0.0, 1.0) * protect
            amber_col = np.array([34.0, 62.0, 108.0], dtype=np.float32)
            char_col = np.array([18.0, 22.0, 28.0], dtype=np.float32)
            out = out * (1.0 - 0.55 * t_amber[:, :, None]) + amber_col[None, None, :] * (0.55 * t_amber[:, :, None])
            out = out * (1.0 - 0.85 * t_char[:, :, None]) + char_col[None, None, :] * (0.85 * t_char[:, :, None])
            applied.append({"kind": "scorched_edge", "side": side, "depth_px": round(depth_px, 1)})

        elif art == "glass_glare":
            # Smooth anisotropic overhead studio glass-platen specular glare hotspot
            yy, xx = np.mgrid[0:H_c, 0:W_c].astype(np.float32)
            gx = rng.uniform(0.18 * W_c, 0.82 * W_c)
            gy = rng.uniform(0.15 * H_c, 0.85 * H_c)
            rx = rng.uniform(0.14 * W_c, 0.34 * W_c)
            ry = rng.uniform(0.06 * H_c, 0.18 * H_c)
            ang = rng.uniform(-0.6, 0.6)
            ca, sa = math.cos(ang), math.sin(ang)
            ux = ((xx - gx) * ca + (yy - gy) * sa) / max(1.0, rx)
            uy = (-(xx - gx) * sa + (yy - gy) * ca) / max(1.0, ry)
            bloom = np.exp(-0.5 * (ux * ux + uy * uy))
            lift = rng.uniform(22.0, 46.0)
            # Soft additive specular bloom + slight local contrast washout
            out = out + (bloom * lift)[:, :, None]
            applied.append({"kind": "glass_glare", "center": [round(gx, 1), round(gy, 1)], "lift": round(lift, 1)})

        elif art == "cradle_straps":
            # 1-2 translucent mylar / clear plexiglass book-cradle hold-down straps or edge clips
            n_straps = rng.randint(1, 2)
            strap_infos = []
            for _ in range(n_straps):
                side = rng.choice(["left", "right"])
                sy_pos = rng.randint(int(H_c * 0.14), int(H_c * 0.84))
                strap_h = rng.randint(24, 42)
                reach = rng.randint(55, 115)
                x0 = 0 if side == "left" else max(0, W_c - reach)
                x1 = reach if side == "left" else W_c
                y0 = max(0, sy_pos - strap_h // 2)
                y1 = min(H_c, sy_pos + strap_h // 2)
                # Ensure strap doesn't stamp directly across dense text
                if occupied_mask is not None:
                    occ_frac = float(np.count_nonzero(occupied_mask[y0:y1, x0:x1])) / float(max(1, (y1 - y0) * (x1 - x0)))
                    if occ_frac > 0.10:
                        continue
                mylar = rng.random() < 0.65
                if mylar:
                    # Translucent clear plexiglass / mylar strip with bright edge catch-lights
                    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * 0.78 + 240.0 * 0.22
                    out[y0 : min(H_c, y0 + 2), x0:x1] = np.minimum(255.0, out[y0 : min(H_c, y0 + 2), x0:x1] + 32.0)
                    out[max(0, y1 - 2) : y1, x0:x1] = np.maximum(0.0, out[max(0, y1 - 2) : y1, x0:x1] - 24.0)
                else:
                    # Matte archival black velvet / foam finger-wedge clip
                    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * 0.14 + np.array([26.0, 26.0, 28.0], dtype=np.float32) * 0.86
                strap_infos.append({"side": side, "material": "mylar" if mylar else "black_clip", "y": sy_pos})
            if strap_infos:
                applied.append({"kind": "cradle_straps", "straps": strap_infos})

        elif art == "color_bar_and_shelfmark":
            # Museum Macbeth mini color-checker bar in bottom outer margin + faint pencil shelfmark
            bar_w = min(220, int(W_c * 0.22))
            bar_h = 26
            bx0 = max(12, int(W_c * 0.04))
            by0 = max(6, H_c - bar_h - 10)
            place_bar = True
            if occupied_mask is not None and np.any(occupied_mask[by0 : by0 + bar_h, bx0 : bx0 + bar_w] > 0):
                place_bar = False
            if place_bar:
                patches_bgr = [
                    (22, 22, 24),
                    (118, 118, 120),
                    (232, 232, 234),
                    (52, 54, 182),
                    (66, 152, 74),
                    (178, 86, 48),
                    (46, 198, 212),
                ]
                if is_bw:
                    patches_bgr = [(v, v, v) for v in (24, 64, 108, 148, 186, 218, 240)]
                pw = max(10, bar_w // len(patches_bgr))
                out[by0 - 2 : min(H_c, by0 + bar_h + 2), bx0 - 2 : min(W_c, bx0 + pw * len(patches_bgr) + 2)] = 28.0
                for pi, col in enumerate(patches_bgr):
                    px0 = bx0 + pi * pw
                    px1 = min(W_c - 2, px0 + pw - 2)
                    out[by0 : by0 + bar_h, px0:px1] = np.array(col, dtype=np.float32)

            # Faint librarian graphite pencil shelfmark in a clean top/bottom corner outside text
            mark_txt = rng.choice(
                [
                    f"MS. {rng.randint(12, 980)} f.{rng.randint(1, 180)}r",
                    f"Or. {rng.randint(100, 9999)}",
                    f"T-S {rng.choice(['Ar.', 'NS', 'AS'])} {rng.randint(1, 99)}.{rng.randint(1, 240)}",
                    f"Cod. {rng.randint(10, 450)}",
                ]
            )
            mx = W_c - 175
            my = max(24, sy0 - 6) if sy0 >= 32 else H_c - 16
            can_mark = True
            if occupied_mask is not None:
                rx0, ry0 = max(0, mx - 4), max(0, my - 18)
                rx1, ry1 = min(W_c, mx + 165), min(H_c, my + 6)
                if np.any(occupied_mask[ry0:ry1, rx0:rx1] > 0):
                    can_mark = False
            if can_mark:
                tmp = np.clip(np.round(out), 0, 255).astype(np.uint8)
                # Blend softly as light graphite pencil
                pen_layer = tmp.copy()
                # Pick contrasting faint pencil tone depending on local background brightness
                local_l = float(np.mean(tmp[max(0, my - 16) : min(H_c, my + 4), max(0, mx) : min(W_c, mx + 140)]))
                pen_col = (195, 198, 202) if local_l < 95.0 else (106, 108, 112)
                cv2.putText(pen_layer, mark_txt, (mx, my), cv2.FONT_HERSHEY_SIMPLEX, 0.48, pen_col, 1, cv2.LINE_AA)
                out = out * 0.42 + pen_layer.astype(np.float32) * 0.58
            applied.append({"kind": "color_bar_and_shelfmark", "color_bar": place_bar, "shelfmark": mark_txt if can_mark else ""})

    if applied:
        canvas[:] = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return {"applied": bool(applied), "artifacts": applied}


# ---------------------------------------------------------------------------
# 5. 3D Normal-Map Fold Lighting & Exact Analytic Parametric 3D Page Curl
# ---------------------------------------------------------------------------


def apply_3d_normal_lighting_and_curl(
    canvas: np.ndarray,
    placed_lines: Sequence[Any],
    rng: random.Random,
    *,
    enable_lighting: bool = True,
    enable_curl: bool = True,
    curl_strength: float | None = None,
    light_strength: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply pure-NumPy 3D surface-normal raking-light shading + exact invertible 3D gutter/page curl.

    When `enable_curl=True`, uses a closed-form analytic 3D perspective/cylindrical forward map
    `F(x, y) -> (x', y')` inverted to `< 0.05 px` via vectorized fixed-point iteration for
    `cv2.remap`, and transforms every `PlacedLine.baseline` and `PlacedLine.polygon` with the
    exact same forward function `F` so PAGE-XML coordinates stay pixel-accurate.
    """
    H_c, W_c = canvas.shape[:2]
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    yy, xx = np.mgrid[0:H_c, 0:W_c].astype(np.float32)

    # --- A. Analytic macro 3D sheet surface Z_macro(x, y) (gutter curl + corner bow) ---
    gutter_side = rng.choice(["left", "right"])
    gutter_amp = float(curl_strength if curl_strength is not None else rng.uniform(22.0, 58.0))
    gutter_w = rng.uniform(0.11, 0.22) * float(W_c)
    bow_amp = rng.uniform(-16.0, 16.0)
    corner_amp = rng.uniform(-22.0, 22.0)
    corner_y_top = rng.random() < 0.5

    def _eval_z_macro(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        d_g = x if gutter_side == "left" else (float(W_c - 1) - x)
        z_g = -gutter_amp * np.exp(-np.maximum(0.0, d_g) / max(20.0, gutter_w))
        xn = (x / max(1.0, float(W_c - 1))) * 2.0 - 1.0
        yn = (y / max(1.0, float(H_c - 1))) * 2.0 - 1.0
        # Gentle arching across page width
        z_bow = bow_amp * (1.0 - xn * xn) * (0.65 + 0.35 * np.cos(0.5 * math.pi * yn))
        # Subtle lifted corner opposite the gutter
        cx_c = 1.0 if gutter_side == "left" else -1.0
        cy_c = -1.0 if corner_y_top else 1.0
        d_corner2 = (xn - cx_c) ** 2 + (yn - cy_c) ** 2
        z_corner = corner_amp * np.exp(-d_corner2 / 0.38)
        return z_g + z_bow + z_corner

    z_macro = _eval_z_macro(xx, yy).astype(np.float32)

    # --- B. Add fine 3D fold ridge + parchment cockling heightfield for raking-light normals ---
    z_total = z_macro.copy()
    n_ridges = rng.randint(1, 2)
    for _ in range(n_ridges):
        ang = rng.choice([rng.uniform(-0.08, 0.08), rng.uniform(1.49, 1.65), rng.uniform(0.35, 1.15)])
        cx_r = rng.uniform(0.22 * W_c, 0.78 * W_c)
        cy_r = rng.uniform(0.22 * H_c, 0.78 * H_c)
        d_r = (xx - cx_r) * math.sin(ang) - (yy - cy_r) * math.cos(ang)
        ridge_w = rng.uniform(14.0, 34.0)
        ridge_amp = rng.choice([-1.0, 1.0]) * rng.uniform(6.0, 16.0)
        z_total += (ridge_amp * np.exp(-0.5 * (d_r / ridge_w) ** 2)).astype(np.float32)

    # Organic low-frequency parchment cockling ripples
    cockle = _smooth_noise_field(W_c, H_c, np_rng, cell_x=rng.randint(140, 260), cell_y=rng.randint(140, 260))
    z_total += cockle * rng.uniform(4.0, 10.0)

    out = canvas.astype(np.float32)
    meta: dict[str, Any] = {
        "applied": bool(enable_lighting or enable_curl),
        "gutter_side": gutter_side,
        "gutter_amp_px": round(gutter_amp, 2),
        "lighting_applied": False,
        "curl_applied": False,
    }

    # --- C. Surface-normal (nx, ny, nz) raking-light Lambertian + specular shading ---
    if enable_lighting:
        # Scale gradient gently so realistic raking studio lighting stays natural
        l_str = float(light_strength if light_strength is not None else rng.uniform(0.55, 0.95))
        dz_dx = (cv2.Sobel(z_total, cv2.CV_32F, 1, 0, ksize=3) / 8.0) * 1.6
        dz_dy = (cv2.Sobel(z_total, cv2.CV_32F, 0, 1, ksize=3) / 8.0) * 1.6
        norm = np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 1.0)
        nx = -dz_dx / norm
        ny = -dz_dy / norm
        nz = 1.0 / norm

        # Side-raking overhead studio lamp vector
        az = rng.uniform(0.0, 2.0 * math.pi)
        elev = rng.uniform(0.75, 1.12)  # ~43..64 deg elevation
        lx = math.cos(elev) * math.cos(az)
        ly = math.cos(elev) * math.sin(az)
        lz = math.sin(elev)

        ndotl = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
        # Normalize relative to flat page normal (0, 0, 1) -> dot = lz
        rel_diff = ndotl / max(0.25, lz)
        shade = 1.0 + l_str * (rel_diff - 1.0)
        shade = np.clip(shade, 0.74, 1.13)

        # Subtle Blinn-Phong grazing specular sheen along fold crests & gutter shoulder
        hx, hy, hz = lx, ly, lz + 1.0
        hlen = math.sqrt(hx * hx + hy * hy + hz * hz)
        ndoth = np.clip((nx * hx + ny * hy + nz * hz) / max(1e-5, hlen), 0.0, 1.0)
        spec = np.power(ndoth, 28.0) * (10.0 * l_str)

        out = np.clip(out * shade[:, :, None] + spec[:, :, None], 0.0, 255.0)
        meta["lighting_applied"] = True
        meta["light_dir"] = [round(lx, 3), round(ly, 3), round(lz, 3)]
        meta["light_strength"] = round(l_str, 3)

    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)

    # --- D. Exact Analytic 3D Perspective / Gutter Curl Warp + Baseline Propagation ---
    if enable_curl and abs(gutter_amp) > 1.0:
        cx_0 = (W_c - 1) * 0.5
        cy_0 = (H_c - 1) * 0.5
        focal = float(max(W_c, H_c)) * rng.uniform(2.2, 3.2)
        # Slight vertical gutter pull simulates spine dip perspective
        tilt_x = rng.uniform(-0.14, 0.14)
        tilt_y = rng.uniform(-0.10, 0.10)

        def _fwd(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            z = _eval_z_macro(x, y)
            sc = focal / np.maximum(0.45 * focal, focal - z)
            xd = cx_0 + (x - cx_0) * sc + tilt_x * z
            yd = cy_0 + (y - cy_0) * sc + tilt_y * z
            return xd, yd

        # Vectorized fixed-point inversion (converges to < 0.05 px in 5 steps since |z| << focal)
        xs_est = xx.copy()
        ys_est = yy.copy()
        for _ in range(5):
            fx, fy = _fwd(xs_est, ys_est)
            xs_est += xx - fx
            ys_est += yy - fy

        fx_chk, fy_chk = _fwd(xs_est, ys_est)
        max_inv_err = float(np.max(np.hypot(fx_chk - xx, fy_chk - yy)))

        # Use border color matching outer dark cradle / sheet border
        border_col = tuple(int(v) for v in np.median(out_u8[0, :], axis=0))
        warped = cv2.remap(
            out_u8,
            xs_est.astype(np.float32),
            ys_est.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_col,
        )

        # Propagate EVERY PlacedLine baseline & polygon using the exact same _fwd() map!
        for ln in placed_lines:
            if getattr(ln, "baseline", None):
                b_arr = np.asarray(ln.baseline, dtype=np.float32)
                bx, by = _fwd(b_arr[:, 0], b_arr[:, 1])
                ln.baseline = [
                    (int(max(0, min(W_c - 1, round(float(x))))), int(max(0, min(H_c - 1, round(float(y))))))
                    for x, y in zip(bx, by)
                ]
            if getattr(ln, "polygon", None):
                p_arr = np.asarray(ln.polygon, dtype=np.float32)
                px, py = _fwd(p_arr[:, 0], p_arr[:, 1])
                ln.polygon = [
                    (int(max(0, min(W_c - 1, round(float(x))))), int(max(0, min(H_c - 1, round(float(y))))))
                    for x, y in zip(px, py)
                ]

        out_u8 = warped
        meta["curl_applied"] = True
        meta["focal_px"] = round(focal, 1)
        meta["max_inverse_err_px"] = round(max_inv_err, 4)

    return out_u8, meta


# ---------------------------------------------------------------------------
# 6. Microfilm & B&W Digitization Artifacts
# ---------------------------------------------------------------------------


def apply_microfilm_artifacts(
    canvas: np.ndarray,
    rng: random.Random,
    *,
    enable_scratches: bool = True,
    enable_dropout: bool = True,
    enable_jpeg_halftone: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply authentic microfilm emulsion scratches, photocopy stroke dropout & JPEG/halftone ringing.

    Preserves strict neutral grayscale (B == G == R) so `bw_microfilm_scan` pages remain monochrome.
    """
    H_c, W_c = canvas.shape[:2]
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY).astype(np.float32)
    meta: dict[str, Any] = {"applied": True}

    # 1. Harsh photocopy / adaptive-binarization stroke dropout (hollowed thick strokes + broken hairlines + pepper)
    if enable_dropout:
        # Adaptive local ink detection
        bg_loc = cv2.GaussianBlur(gray, (31, 31), 0)
        ink_diff = bg_loc - gray
        thick_bin = (ink_diff > rng.uniform(42.0, 62.0)).astype(np.uint8)
        # Hollowed interior of very thick strokes (xerox/microfilm toner dropout)
        if int(np.count_nonzero(thick_bin)) > 40:
            dist = cv2.distanceTransform(thick_bin, cv2.DIST_L2, 3)
            hollow = np.clip((dist - rng.uniform(2.0, 3.0)) * 0.45, 0.0, 0.65)
            hollow_noise = np_rng.uniform(0.35, 1.0, size=(H_c, W_c)).astype(np.float32)
            gray += hollow * hollow_noise * rng.uniform(35.0, 72.0)

        # Broken hairline dropout in patchy low-frequency zones
        thin_band = ((ink_diff > 14.0) & (ink_diff < 52.0)).astype(np.float32)
        patch_drop = _smooth_noise_field(W_c, H_c, np_rng, cell_x=rng.randint(70, 140), cell_y=rng.randint(70, 140))
        drop_mask = np.clip((patch_drop - 0.85) * 1.4, 0.0, 1.0) * thin_band
        gray += drop_mask * rng.uniform(22.0, 52.0)

        # Crisp pepper speckle halos near ink & edges
        grad = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) ** 2
        near_edge = (cv2.dilate((grad > 900.0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
        speck_rand = np_rng.random((H_c, W_c))
        pepper = (near_edge & (speck_rand > 0.992)) | (speck_rand > 0.9992)
        gray[pepper] = np.minimum(gray[pepper], np_rng.uniform(18.0, 72.0, size=int(np.count_nonzero(pepper))))

        # Subtle S-curve high-contrast microfilm tonal snap
        mid = float(np.percentile(gray, 60))
        gain = rng.uniform(1.08, 1.24)
        gray = np.clip(mid + (gray - mid) * gain, 0.0, 255.0)
        meta["photocopy_dropout"] = True

    # 2. Vertical microfilm emulsion scratch streaks & curved dust hairs
    if enable_scratches:
        n_scratches = rng.randint(2, 6)
        scratch_u8 = np.clip(np.round(gray), 0, 255).astype(np.uint8)
        for _ in range(n_scratches):
            x_base = rng.uniform(W_c * 0.04, W_c * 0.96)
            y0 = rng.randint(0, int(H_c * 0.25))
            y1 = rng.randint(int(H_c * 0.65), H_c - 1)
            bright = rng.random() < 0.60
            val = rng.randint(228, 252) if bright else rng.randint(28, 72)
            th = 1 if rng.random() < 0.78 else 2
            pts = []
            wob = rng.uniform(0.4, 1.8)
            for y in range(y0, y1 + 1, 28):
                x_cur = x_base + wob * math.sin(y / rng.uniform(80.0, 220.0)) + rng.uniform(-0.5, 0.5)
                pts.append((int(max(0, min(W_c - 1, round(x_cur)))), y))
            if len(pts) >= 2:
                cv2.polylines(scratch_u8, [np.asarray(pts, dtype=np.int32)], False, val, th, lineType=cv2.LINE_AA)

        # Tiny curved dust hairs
        n_hairs = rng.randint(3, 9)
        for _ in range(n_hairs):
            hx = rng.uniform(20, W_c - 20)
            hy = rng.uniform(20, H_c - 20)
            ang = rng.uniform(0.0, 2.0 * math.pi)
            hlen = rng.uniform(10.0, 32.0)
            bend = rng.uniform(-6.0, 6.0)
            pts_h = []
            for t in np.linspace(0.0, 1.0, 7):
                px = hx + t * hlen * math.cos(ang) - bend * math.sin(math.pi * t) * math.sin(ang)
                py = hy + t * hlen * math.sin(ang) + bend * math.sin(math.pi * t) * math.cos(ang)
                pts_h.append((int(max(0, min(W_c - 1, round(px)))), int(max(0, min(H_c - 1, round(py))))))
            hval = rng.randint(22, 65) if rng.random() < 0.7 else rng.randint(225, 250)
            cv2.polylines(scratch_u8, [np.asarray(pts_h, dtype=np.int32)], False, hval, 1, lineType=cv2.LINE_AA)

        gray = scratch_u8.astype(np.float32)
        meta["scratches"] = n_scratches
        meta["dust_hairs"] = n_hairs

    # 3. Low-DPI JPEG DCT ringing + optional subtle halftone screen texture
    gray_u8 = np.clip(np.round(gray), 0, 255).astype(np.uint8)
    if enable_jpeg_halftone:
        if rng.random() < 0.45:
            # Subtle 4x4 diagonal halftone dot modulation
            yy, xx = np.mgrid[0:H_c, 0:W_c].astype(np.float32)
            pitch = rng.uniform(3.2, 5.2)
            screen = 0.5 * (np.sin(2.0 * math.pi * (xx + yy) / pitch) * np.sin(2.0 * math.pi * (xx - yy) / pitch))
            gray_u8 = np.clip(np.round(gray_u8.astype(np.float32) + screen * rng.uniform(6.0, 13.0)), 0, 255).astype(np.uint8)
            meta["halftone_screen"] = True
        jpg_q = rng.randint(32, 54)
        ok, enc = cv2.imencode(".jpg", gray_u8, [int(cv2.IMWRITE_JPEG_QUALITY), jpg_q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
            if dec is not None:
                gray_u8 = dec
        meta["jpeg_ringing_quality"] = jpg_q

    out_bgr = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
    return out_bgr, meta
