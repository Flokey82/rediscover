"""Tier-1 substrate aging, water/oil staining with capillary tide lines, foxing, and fiber weaves."""

from __future__ import annotations

import cv2
import numpy as np

from rediscover.ocr.synthetic.decompose import DocumentLayers
from rediscover.ocr.synthetic.noise import clustered_points, fbm2d, smoothstep


def apply_water_stains(
    layers: DocumentLayers,
    rng: np.random.Generator,
    *,
    n_stains_range: tuple[int, int] = (1, 3),
    strength_range: tuple[float, float] = (0.18, 0.55),
    oil_stain_prob: float = 0.20,
) -> tuple[DocumentLayers, np.ndarray, list[tuple[float, float, float]], dict]:
    """Synthesize physically grounded water/damp/oil stains with oxidized capillary tide lines.

    Returns `(layers, moisture_mask, stain_specs, meta)` where `stain_specs` is a list of
    `(cx, cy, radius)` tuples passed downstream to coupled radial-tangential warping (AncBench 2026).
    """
    h, w = layers.substrate_smooth.shape[:2]
    n_stains = int(rng.integers(n_stains_range[0], n_stains_range[1] + 1))

    # Compute smooth stain geometry on <= 960px working grid for fast execution on 4K scans
    sc = min(1.0, 960.0 / float(max(h, w)))
    wh = max(32, int(round(h * sc))) if sc < 1.0 else h
    ww = max(32, int(round(w * sc))) if sc < 1.0 else w

    yy, xx = np.mgrid[0:wh, 0:ww].astype(np.float32)
    moisture_sm = np.zeros((wh, ww), dtype=np.float32)
    stain_density_sm = np.zeros((wh, ww, 3), dtype=np.float32)
    stain_specs: list[tuple[float, float, float]] = []

    is_oil = bool(rng.random() < oil_stain_prob)

    for _ in range(n_stains):
        # Water stains frequently ingress from page margins/corners or pool centrally
        if rng.random() < 0.65:
            side = int(rng.integers(0, 4))
            if side == 0:
                cx, cy = float(rng.uniform(0, ww)), float(rng.uniform(-0.1 * wh, 0.25 * wh))
            elif side == 1:
                cx, cy = float(rng.uniform(0, ww)), float(rng.uniform(0.75 * wh, 1.1 * wh))
            elif side == 2:
                cx, cy = float(rng.uniform(-0.1 * ww, 0.25 * ww)), float(rng.uniform(0, wh))
            else:
                cx, cy = float(rng.uniform(0.75 * ww, 1.1 * ww)), float(rng.uniform(0, wh))
        else:
            cx = float(rng.uniform(0.15 * ww, 0.85 * ww))
            cy = float(rng.uniform(0.15 * wh, 0.85 * wh))

        rx = float(rng.uniform(0.16, 0.50) * ww)
        ry = float(rng.uniform(0.16, 0.50) * wh)
        # Dual-scale fBm perturbation so tide lines wiggle organically rather than smooth compass arcs
        dist = np.sqrt(((xx - cx) / max(10.0, rx)) ** 2 + ((yy - cy) / max(10.0, ry)) ** 2)
        warp_lo = fbm2d(wh, ww, rng, base_grid=4, octaves=4) - 0.5
        warp_hi = fbm2d(wh, ww, rng, base_grid=12, octaves=3) - 0.5
        perturbed = dist + warp_lo * float(rng.uniform(0.55, 0.95)) + warp_hi * float(rng.uniform(0.16, 0.30))

        # Interior body mask (1 inside stain, 0 outside)
        body = 1.0 - smoothstep(perturbed, 0.72, 1.04)

        # Capillary tide-line ring right along the drying front (~perturbed in [0.85, 1.02])
        rim_width = float(rng.uniform(0.035, 0.085))
        rim_raw = np.exp(-(((perturbed - 0.94) / rim_width) ** 2)).astype(np.float32)
        rim_mod = 0.45 + 0.85 * fbm2d(wh, ww, rng, base_grid=11, octaves=3)
        tide_line = rim_raw * rim_mod

        strength = float(rng.uniform(*strength_range))
        if is_oil:
            body_bgr = np.array([1.10, 0.78, 0.50], dtype=np.float32) * (strength * 1.15)
            rim_bgr = np.array([1.20, 0.85, 0.54], dtype=np.float32) * (strength * 0.40)
        else:
            body_bgr = np.array([1.22, 0.76, 0.36], dtype=np.float32) * (strength * 0.62)
            rim_bgr = np.array([1.35, 0.88, 0.42], dtype=np.float32) * (strength * 0.92)

        stain_density_sm += body[:, :, None] * body_bgr[None, None, :] + tide_line[:, :, None] * rim_bgr[None, None, :]
        moisture_sm = np.maximum(moisture_sm, body)
        stain_specs.append((cx / sc, cy / sc, 0.5 * (rx + ry) / sc))

    if sc < 1.0:
        moisture_total = cv2.resize(moisture_sm, (w, h), interpolation=cv2.INTER_LINEAR)
        stain_density = cv2.resize(stain_density_sm, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        moisture_total = moisture_sm
        stain_density = stain_density_sm

    # Respect existing document mask so stains never bleed onto museum cards/rulers
    doc_gate = (layers.parchment_mask > 0).astype(np.float32)
    moisture_total = moisture_total * doc_gate
    layers.extra_density += stain_density * doc_gate[:, :, None]
    if float(moisture_total.max()) > 0.2:
        layers.ink_density = layers.ink_density * (1.0 - 0.16 * moisture_total[:, :, None])

    return layers, moisture_total, stain_specs, {
        "op": "water_stains",
        "n_stains": n_stains,
        "is_oil": is_oil,
        "coverage_frac": round(float((moisture_total > 0.25).mean()), 3),
    }


def apply_foxing(
    layers: DocumentLayers,
    rng: np.random.Generator,
    *,
    n_clusters_range: tuple[int, int] = (3, 10),
    spots_per_cluster: tuple[int, int] = (5, 18),
    intensity_range: tuple[float, float] = (0.18, 0.55),
) -> tuple[DocumentLayers, dict]:
    """Clustered iron-oxidation & fungal foxing spots (wellcome_gr_354, 29_01079, vat_copt_61)."""
    h, w = layers.substrate_smooth.shape[:2]
    min_dim = float(min(h, w))
    n_cl = int(rng.integers(n_clusters_range[0], n_clusters_range[1] + 1))
    pts = clustered_points(h, w, rng, n_clusters=n_cl, points_per_cluster=spots_per_cluster, spread_frac=0.11)

    spot_map = np.zeros((h, w), dtype=np.float32)
    core_map = np.zeros((h, w), dtype=np.float32)

    for x, y in pts:
        r_px = max(2, int(round(rng.uniform(0.0025, 0.014) * min_dim)))
        ax_x = max(2, int(round(r_px * rng.uniform(0.7, 1.35))))
        ax_y = max(2, int(round(r_px * rng.uniform(0.7, 1.35))))
        ang = float(rng.uniform(0.0, 180.0))
        val = float(rng.uniform(*intensity_range))
        cv2.ellipse(spot_map, (int(round(x)), int(round(y))), (ax_x, ax_y), ang, 0, 360, val, -1)
        if rng.random() < 0.45:
            cv2.ellipse(
                core_map,
                (int(round(x)), int(round(y))),
                (max(1, ax_x // 2), max(1, ax_y // 2)),
                ang,
                0,
                360,
                val * 0.75,
                -1,
            )

    k_blur = max(3, int(round(min_dim * 0.0045)) | 1)
    spot_soft = cv2.GaussianBlur(spot_map, (k_blur, k_blur), sigmaX=max(1.0, k_blur * 0.30))
    core_soft = cv2.GaussianBlur(core_map, (3, 3), sigmaX=0.9)

    # Break up circular symmetry with organic high-frequency cellular fBm (no airbrushed dots!)
    irreg = smoothstep(fbm2d(h, w, rng, base_grid=max(18, min(h, w) // 28), octaves=3), 0.28, 0.78)
    doc_gate = (layers.parchment_mask > 0).astype(np.float32)
    spot_soft = spot_soft * (0.35 + 0.95 * irreg) * doc_gate
    core_soft = core_soft * (0.45 + 0.85 * irreg) * doc_gate

    # Rusty reddish-brown iron-oxide absorption (strong Blue absorb, moderate Green, low Red)
    fox_bgr = np.array([1.22, 0.74, 0.36], dtype=np.float32)
    core_bgr = np.array([1.32, 0.88, 0.50], dtype=np.float32)
    layers.extra_density += spot_soft[:, :, None] * fox_bgr[None, None, :] + core_soft[:, :, None] * core_bgr[None, None, :]

    return layers, {
        "op": "foxing",
        "n_spots": len(pts),
    }


def apply_substrate_browning_and_cast(
    layers: DocumentLayers,
    rng: np.random.Generator,
    *,
    browning_range: tuple[float, float] = (0.08, 0.42),
    edge_soiling: float = 0.25,
    color_cast: str = "amber",
) -> tuple[DocumentLayers, dict]:
    """Age/brown parchment or rag paper globally + darken outer margins (finger soiling / oxidation).

    Supports `amber` (Genizah/palm-leaf browning), `parchment_warm`, `grey_soiled`, and
    `cyan_scroll` (Ethiopic healing-scroll tint like `wellcome_eth19_c0014`).
    """
    h, w = layers.substrate_smooth.shape[:2]
    amt = float(rng.uniform(*browning_range))

    # Smooth mottling across substrate
    mottle = 0.65 + 0.70 * fbm2d(h, w, rng, base_grid=3, octaves=3)

    # Outer edge darkening / handling soiling
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    edge_dist = np.maximum(np.abs(xx), np.abs(yy))
    edge_mask = smoothstep(edge_dist, 0.62, 1.02) * float(np.clip(edge_soiling, 0.0, 0.9))

    if color_cast == "cyan_scroll":
        # Absorbs Red strongly, reflects Blue & Green => cyan/blue-green tinted parchment
        cast_bgr = np.array([0.12, 0.22, 0.85], dtype=np.float32)
    elif color_cast == "grey_soiled":
        cast_bgr = np.array([0.82, 0.76, 0.72], dtype=np.float32)
    elif color_cast == "parchment_warm":
        cast_bgr = np.array([0.95, 0.56, 0.24], dtype=np.float32)
    else:  # amber (Genizah / browned palm leaf)
        cast_bgr = np.array([1.28, 0.72, 0.30], dtype=np.float32)

    doc_gate = (layers.parchment_mask > 0).astype(np.float32)
    total_field = (amt * mottle + edge_mask * (0.65 + 0.5 * fbm2d(h, w, rng, base_grid=5, octaves=2))) * doc_gate
    layers.extra_density += total_field[:, :, None] * cast_bgr[None, None, :]

    return layers, {
        "op": "substrate_browning",
        "amount": round(amt, 3),
        "edge_soiling": round(float(edge_soiling), 3),
        "color_cast": color_cast,
    }


def _quilt_density_tile(
    tile: np.ndarray,
    h: int,
    w: int,
    rng: np.random.Generator,
    *,
    preserve_axis: bool = True,
) -> np.ndarray:
    """Seamlessly quilt a small real optical-density tile to `(h, w, C)` via 2D Hann overlap.

    Replaces raw `np.tile` (which causes hard seams and periodic grid repeats) with a zero-mean
    50%-strided raised-cosine Hann quilt using interior sub-crop jitter and axis-preserving
    symmetries (`0°`/`180°` × optional `fliplr`) so directional fibers never cross-hatch.
    """
    arr = tile.astype(np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    th, tw, ch = arr.shape
    # Detrend slow illumination ramp inside the tile so opposing borders match smoothly
    blur_k = max(15, (min(th, tw) // 3) | 1)
    low = cv2.GaussianBlur(arr, (blur_k, blur_k), 0)
    if low.ndim == 2:
        low = low[:, :, None]
    det = arr - low

    patch_h = max(32, min(th, max(32, (th * 7) // 8)))
    patch_w = max(32, min(tw, max(32, (tw * 7) // 8)))
    max_oy = max(0, th - patch_h)
    max_ox = max(0, tw - patch_w)

    wy = np.maximum(np.hanning(patch_h).astype(np.float32), 1e-3)
    wx = np.maximum(np.hanning(patch_w).astype(np.float32), 1e-3)
    win2d = np.outer(wy, wx)[:, :, None]

    stride_y = max(16, patch_h // 2)
    stride_x = max(16, patch_w // 2)
    accum = np.zeros((h, w, ch), dtype=np.float32)
    w_sum = np.zeros((h, w, 1), dtype=np.float32)

    can_rot90 = (not preserve_axis) and (patch_h == patch_w)
    sym_rots = (0, 1, 2, 3) if can_rot90 else (0, 2)

    for y0 in range(-stride_y, h + stride_y, stride_y):
        for x0 in range(-stride_x, w + stride_x, stride_x):
            oy = int(rng.integers(0, max_oy + 1)) if max_oy > 0 else 0
            ox = int(rng.integers(0, max_ox + 1)) if max_ox > 0 else 0
            patch = det[oy : oy + patch_h, ox : ox + patch_w]
            k_rot = sym_rots[int(rng.integers(0, len(sym_rots)))]
            if k_rot:
                patch = np.rot90(patch, k_rot)
            if bool(rng.integers(0, 2)):
                patch = np.fliplr(patch)

            py0 = max(0, y0)
            px0 = max(0, x0)
            py1 = min(h, y0 + patch_h)
            px1 = min(w, x0 + patch_w)
            if py1 <= py0 or px1 <= px0:
                continue
            sy0 = py0 - y0
            sx0 = px0 - x0
            sy1 = sy0 + (py1 - py0)
            sx1 = sx0 + (px1 - px0)
            w_crop = win2d[sy0:sy1, sx0:sx1]
            accum[py0:py1, px0:px1] += patch[sy0:sy1, sx0:sx1] * w_crop
            w_sum[py0:py1, px0:px1] += w_crop

    return accum / np.maximum(w_sum, 1e-4)


NOTEBOOK_PAPER_STYLES: tuple[str, ...] = (
    "lined_notebook",
    "grid_notebook",
    "lined_dual_margin",
    "square_dual_margin",
    "millimeter_paper",
    "gz_paper",
    "engineering_graph",
    "seyes_paper",
    "ledger_columnar",
    "dot_grid",
)


def _render_notebook_paper_ruling(
    h: int,
    w: int,
    rng: np.random.Generator,
    *,
    style: str,
    strength: float,
) -> tuple[np.ndarray, dict]:
    """Procedurally render historical & technical ruled/graph/GZ paper optical density + exact rule geometry.

    All 10 styles are 100% Apache-2.0 procedural NumPy/OpenCV and return `(total_density_bgr, meta)`
    where `meta["rule_geometry"]` exposes `horizontal_ys`, `spacing_px`, `left_margin_x`,
    `right_margin_x`, and `header_y` so downstream dense text synthesizers can either snap text
    baselines realistically to the paper rules or write freely across them.
    """
    y_idx = np.arange(h, dtype=np.float32)[:, None]
    x_idx = np.arange(w, dtype=np.float32)[None, :]
    rule_mod = (0.78 + 0.36 * fbm2d(h, w, rng, base_grid=4, octaves=2)).astype(np.float32)

    # Ink optical absorption profiles in BGR (high absorption in B & G -> orange/red; high R -> cyan/blue; high B & R -> green)
    ink_palettes = {
        "light_blue": np.array([0.28, 0.62, 1.05], dtype=np.float32),
        "grey_slate": np.array([0.78, 0.78, 0.78], dtype=np.float32),
        "violet_seyes": np.array([0.38, 0.92, 0.56], dtype=np.float32),
        "red_margin": np.array([0.92, 0.88, 0.18], dtype=np.float32),
        "mm_orange": np.array([1.22, 0.72, 0.14], dtype=np.float32),     # classic Schleicher & Schuell orange-amber Millimeterpapier
        "mm_green": np.array([0.95, 0.24, 0.88], dtype=np.float32),      # classic green engineering/lab graph paper
        "mm_cyan": np.array([0.18, 0.52, 1.08], dtype=np.float32),       # cyan-blue technical / GZ drafting paper
        "ledger_blue": np.array([0.32, 0.58, 0.98], dtype=np.float32),
    }

    rule_density = np.zeros((h, w, 3), dtype=np.float32)
    horizontal_ys: list[float] = []
    left_margin_x: int | None = None
    right_margin_x: int | None = None
    header_y = 0
    spacing = 36.0
    sub_style = style

    def _periodic_lines(coord: np.ndarray, period: float, phase: float, sigma: float) -> np.ndarray:
        d = np.abs(((coord + phase) % period) - 0.5 * period)
        return np.exp(-0.5 * (d / max(0.35, sigma)) ** 2).astype(np.float32)

    def _collect_periodic_positions(limit: int, period: float, phase: float, start_min: float, end_max: float) -> list[float]:
        # Positions where ((pos + phase) % period) == 0.5 * period
        first = (0.5 * period - phase) % period
        pos = first
        out: list[float] = []
        while pos <= end_max:
            if pos >= start_min:
                out.append(round(float(pos), 2))
            pos += period
        return out

    if style in {"lined_notebook", "grid_notebook"}:
        target_lines = float(rng.uniform(22.0, 34.0)) if style == "lined_notebook" else float(rng.uniform(32.0, 48.0))
        spacing = float(np.clip(h / target_lines, 18.0, 64.0))
        y_phase = float(rng.uniform(0.0, spacing))
        line_sigma = float(rng.uniform(0.75, 1.35))
        h_rules = _periodic_lines(y_idx, spacing, y_phase, line_sigma)
        if h >= 320 and rng.random() < 0.70:
            header_y = int(h * rng.uniform(0.06, 0.11))
            h_rules[:header_y, :] = 0.0
        horizontal_ys = _collect_periodic_positions(h, spacing, y_phase, max(float(header_y) + 4.0, 12.0), float(h - 12))
        rule_bgr = ink_palettes["light_blue"]
        if style == "grid_notebook":
            x_phase = float(rng.uniform(0.0, spacing))
            v_rules = _periodic_lines(x_idx, spacing, x_phase, line_sigma)
            rules = np.maximum(h_rules, v_rules) * rule_mod
        else:
            rules = h_rules * rule_mod
        rule_density += rules[:, :, None] * rule_bgr[None, None, :] * float(strength) * 1.15

        if w >= 280 and rng.random() < 0.65:
            rtl_margin = bool(rng.random() < 0.50)
            mx = int(w * (rng.uniform(0.86, 0.92) if rtl_margin else rng.uniform(0.08, 0.14)))
            if rtl_margin:
                right_margin_x = mx
            else:
                left_margin_x = mx
            m_line = np.exp(-0.5 * ((x_idx - float(mx)) / (line_sigma * 1.15)) ** 2).astype(np.float32)
            rule_density += (m_line * rule_mod)[:, :, None] * ink_palettes["red_margin"][None, None, :] * float(strength) * 0.95

    elif style in {"lined_dual_margin", "square_dual_margin"}:
        # Austrian/German Schulheft / Kanzleipapier (Liniert or 5mm Kariert with left + right vertical margins!)
        is_sq = style == "square_dual_margin"
        target_lines = float(rng.uniform(34.0, 48.0)) if is_sq else float(rng.uniform(22.0, 32.0))
        spacing = float(np.clip(h / target_lines, 18.0, 64.0))
        y_phase = float(rng.uniform(0.0, spacing))
        line_sigma = float(rng.uniform(0.75, 1.20))
        header_y = int(h * rng.uniform(0.055, 0.095)) if h >= 320 else 0
        footer_y = int(h * rng.uniform(0.92, 0.96)) if h >= 320 else h

        h_rules = _periodic_lines(y_idx, spacing, y_phase, line_sigma)
        if header_y > 0:
            h_rules[:header_y, :] = 0.0
        if footer_y < h:
            h_rules[footer_y:, :] = 0.0
        horizontal_ys = _collect_periodic_positions(h, spacing, y_phase, float(header_y) + 4.0, float(footer_y) - 6.0)

        ink_name = str(rng.choice(["grey_slate", "light_blue", "violet_seyes"], p=[0.48, 0.37, 0.15]))
        rule_bgr = ink_palettes[ink_name]
        if is_sq:
            x_phase = float(rng.uniform(0.0, spacing))
            v_rules = _periodic_lines(x_idx, spacing, x_phase, line_sigma)
            if header_y > 0:
                v_rules[:header_y, :] = 0.0
            if footer_y < h:
                v_rules[footer_y:, :] = 0.0
            rules = np.maximum(h_rules, v_rules) * rule_mod
        else:
            rules = h_rules * rule_mod
        rule_density += rules[:, :, None] * rule_bgr[None, None, :] * float(strength) * 1.12

        # Dual vertical margins (classic Austrian Schulheft Korrekturrand on right + left margin)
        if w >= 280:
            left_margin_x = int(w * rng.uniform(0.09, 0.14))
            right_margin_x = int(w * rng.uniform(0.84, 0.90))
            m_color = ink_palettes["red_margin"] if rng.random() < 0.60 else rule_bgr
            m_left = np.exp(-0.5 * ((x_idx - float(left_margin_x)) / (line_sigma * 1.15)) ** 2).astype(np.float32)
            # Optional double-stroke left margin (classic Kanzleipapier)
            if rng.random() < 0.35:
                m_left = np.maximum(m_left, np.exp(-0.5 * ((x_idx - float(left_margin_x + 4.5)) / (line_sigma * 0.95)) ** 2).astype(np.float32))
            m_right = np.exp(-0.5 * ((x_idx - float(right_margin_x)) / (line_sigma * 1.15)) ** 2).astype(np.float32)
            rule_density += (np.maximum(m_left, m_right) * rule_mod)[:, :, None] * m_color[None, None, :] * float(strength) * 1.05
            # Optional top & bottom frame borders (Schulheft framed grid)
            if header_y > 0:
                top_bar = np.exp(-0.5 * ((y_idx - float(header_y)) / (line_sigma * 1.25)) ** 2).astype(np.float32)
                rule_density += (top_bar * rule_mod)[:, :, None] * m_color[None, None, :] * float(strength) * 0.95

    elif style in {"millimeter_paper", "engineering_graph"}:
        # 3-tier Millimeterpapier (1mm fine + 5mm medium + 10mm bold) or 2-tier 5x5 Engineering Graph Pad
        is_mm = style == "millimeter_paper"
        # Major 10mm (1cm) pitch ~ 14-22 major squares tall
        n_major = float(rng.uniform(14.0, 22.0)) if is_mm else float(rng.uniform(16.0, 26.0))
        major_px = float(np.clip(h / n_major, 36.0, 110.0))
        med_px = major_px / 2.0        # 5mm rule
        fine_px = major_px / 10.0 if is_mm else major_px / 5.0  # 1mm (or 2mm) sub-grid
        spacing = med_px               # typical handwriting snaps to 5mm or 10mm lines!

        mx0 = int(w * rng.uniform(0.05, 0.085))
        mx1 = int(w * rng.uniform(0.915, 0.95))
        my0 = int(h * rng.uniform(0.045, 0.08))
        my1 = int(h * rng.uniform(0.92, 0.955))
        left_margin_x, right_margin_x, header_y = mx0, mx1, my0

        box_mask = np.zeros((h, w), dtype=np.float32)
        box_mask[my0:my1, mx0:mx1] = 1.0

        y_rel = y_idx - float(my0)
        x_rel = x_idx - float(mx0)
        h_maj = _periodic_lines(y_rel, major_px, 0.5 * major_px, 1.35)
        v_maj = _periodic_lines(x_rel, major_px, 0.5 * major_px, 1.35)
        h_med = _periodic_lines(y_rel, med_px, 0.5 * med_px, 0.95)
        v_med = _periodic_lines(x_rel, med_px, 0.5 * med_px, 0.95)
        if fine_px >= 4.0:
            h_fine = _periodic_lines(y_rel, fine_px, 0.5 * fine_px, 0.58)
            v_fine = _periodic_lines(x_rel, fine_px, 0.5 * fine_px, 0.58)
        else:
            h_fine = np.zeros((h, 1), dtype=np.float32)
            v_fine = np.zeros((1, w), dtype=np.float32)

        grid_field = np.maximum(
            1.00 * np.maximum(h_maj, v_maj),
            np.maximum(0.62 * np.maximum(h_med, v_med), 0.30 * np.maximum(h_fine, v_fine)),
        ) * box_mask * rule_mod

        # Bold outer frame border around the printed graph area
        border = np.zeros((h, w), dtype=np.float32)
        cv2.rectangle(border, (mx0, my0), (mx1, my1), 1.0, thickness=max(1, int(round(min(h, w) / 700.0))))
        border = cv2.GaussianBlur(border, (3, 3), sigmaX=0.7) * rule_mod
        grid_field = np.maximum(grid_field, 1.05 * border)

        if is_mm:
            ink_name = str(rng.choice(["mm_orange", "mm_green", "mm_cyan"], p=[0.52, 0.30, 0.18]))
        else:
            ink_name = str(rng.choice(["mm_green", "mm_cyan", "light_blue"], p=[0.55, 0.25, 0.20]))
        sub_style = f"{style}:{ink_name}"
        rule_density += grid_field[:, :, None] * ink_palettes[ink_name][None, None, :] * float(strength) * 1.20
        horizontal_ys = _collect_periodic_positions(h, med_px, 0.5 * med_px - float(my0), float(my0) + 6.0, float(my1) - 6.0)

    elif style == "gz_paper":
        # Austrian/German GZ-Papier (Geometrisches Zeichnen):
        # 50% 30-deg/60-deg Isometric triangular drafting grid; 50% Construction drafting sheet w/ Schriftfeld title block!
        variant = str(rng.choice(["isometric_30_60", "construction_schriftfeld"]))
        sub_style = f"gz_paper:{variant}"
        mx0 = int(w * rng.uniform(0.045, 0.075))
        mx1 = int(w * rng.uniform(0.925, 0.955))
        my0 = int(h * rng.uniform(0.04, 0.07))
        my1 = int(h * rng.uniform(0.93, 0.96))
        left_margin_x, right_margin_x, header_y = mx0, mx1, my0

        box_mask = np.zeros((h, w), dtype=np.float32)
        box_mask[my0:my1, mx0:mx1] = 1.0
        ink_name = str(rng.choice(["mm_cyan", "grey_slate", "mm_green"], p=[0.48, 0.34, 0.18]))

        if variant == "isometric_30_60":
            # Classic GZ isometric grid: vertical lines + +30 deg & -30 deg diagonal lines (cos30=0.866, sin30=0.5)
            pitch = float(np.clip(h / rng.uniform(22.0, 34.0), 26.0, 72.0))
            spacing = pitch
            sigma = 0.85
            xr = x_idx - float(mx0)
            yr = y_idx - float(my0)
            v_iso = _periodic_lines(xr, pitch * 0.8660254, 0.5 * pitch * 0.8660254, sigma)
            d_pos = _periodic_lines(0.5 * xr + 0.8660254 * yr, pitch * 0.8660254, 0.0, sigma)
            d_neg = _periodic_lines(-0.5 * xr + 0.8660254 * yr, pitch * 0.8660254, 0.0, sigma)
            # Subtle horizontal construction reference lines
            h_ref = _periodic_lines(yr, pitch, 0.5 * pitch, sigma * 0.85) * 0.45
            iso_field = np.maximum(np.maximum(v_iso, h_ref), np.maximum(d_pos, d_neg)) * box_mask * rule_mod
            rule_density += iso_field[:, :, None] * ink_palettes[ink_name][None, None, :] * float(strength) * 1.15
            horizontal_ys = _collect_periodic_positions(h, pitch, 0.5 * pitch - float(my0), float(my0) + 6.0, float(my1) - 6.0)
        else:
            # Construction GZ sheet: outer DIN border + fine construction grid + bottom-right Schriftfeld title block!
            major_px = float(np.clip(h / rng.uniform(18.0, 26.0), 34.0, 88.0))
            minor_px = major_px / 2.0
            spacing = minor_px
            yr = y_idx - float(my0)
            xr = x_idx - float(mx0)
            grid = np.maximum(
                0.88 * np.maximum(_periodic_lines(yr, major_px, 0.5 * major_px, 1.1), _periodic_lines(xr, major_px, 0.5 * major_px, 1.1)),
                0.42 * np.maximum(_periodic_lines(yr, minor_px, 0.5 * minor_px, 0.72), _periodic_lines(xr, minor_px, 0.5 * minor_px, 0.72)),
            ) * box_mask * rule_mod
            rule_density += grid[:, :, None] * ink_palettes[ink_name][None, None, :] * float(strength) * 1.05
            horizontal_ys = _collect_periodic_positions(h, minor_px, 0.5 * minor_px - float(my0), float(my0) + 8.0, float(my1) - int(h * 0.12))

        # Outer DIN/ÖNORM drafting frame + bottom-right Schriftfeld title block
        frame = np.zeros((h, w), dtype=np.float32)
        thick = max(1, int(round(min(h, w) / 550.0)))
        cv2.rectangle(frame, (mx0, my0), (mx1, my1), 1.0, thickness=thick)
        # Bottom-right Schriftfeld (Name / Klasse / Datum / Zeichnungs-Nr.)
        sf_w = int((mx1 - mx0) * rng.uniform(0.32, 0.42))
        sf_h = int((my1 - my0) * rng.uniform(0.08, 0.11))
        sf_x0, sf_y0 = mx1 - sf_w, my1 - sf_h
        cv2.rectangle(frame, (sf_x0, sf_y0), (mx1, my1), 1.0, thickness=thick)
        cv2.line(frame, (sf_x0, sf_y0 + sf_h // 2), (mx1, sf_y0 + sf_h // 2), 1.0, thickness=max(1, thick - 1))
        cv2.line(frame, (sf_x0 + sf_w // 2, sf_y0), (sf_x0 + sf_w // 2, my1), 1.0, thickness=max(1, thick - 1))
        frame = cv2.GaussianBlur(frame, (3, 3), sigmaX=0.65) * rule_mod
        rule_density += frame[:, :, None] * ink_palettes["grey_slate"][None, None, :] * float(strength) * 1.45

    elif style == "seyes_paper":
        # French/European Seyès (Grands Carreaux): 8mm bold grid + 3 finer 2mm horizontal sub-lines + red vertical margin
        major_px = float(np.clip(h / rng.uniform(22.0, 30.0), 32.0, 76.0))
        sub_px = major_px / 4.0
        spacing = major_px
        header_y = int(h * rng.uniform(0.07, 0.11)) if h >= 320 else 0
        y_rel = y_idx - float(header_y)
        x_phase = float(rng.uniform(0.0, major_px))
        h_maj = _periodic_lines(y_rel, major_px, 0.5 * major_px, 1.20)
        v_maj = _periodic_lines(x_idx, major_px, x_phase, 1.05)
        h_sub = _periodic_lines(y_rel, sub_px, 0.5 * sub_px, 0.65) * 0.42
        if header_y > 0:
            h_maj[:header_y, :] = 0.0
            h_sub[:header_y, :] = 0.0
        seyes = np.maximum(np.maximum(h_maj, v_maj * 0.78), h_sub) * rule_mod
        rule_density += seyes[:, :, None] * ink_palettes["violet_seyes"][None, None, :] * float(strength) * 1.18
        if w >= 280:
            left_margin_x = int(w * rng.uniform(0.11, 0.16))
            m_line = np.exp(-0.5 * ((x_idx - float(left_margin_x)) / 1.25) ** 2).astype(np.float32)
            rule_density += (m_line * rule_mod)[:, :, None] * ink_palettes["red_margin"][None, None, :] * float(strength) * 1.05
        horizontal_ys = _collect_periodic_positions(h, major_px, 0.5 * major_px - float(header_y), float(header_y) + 6.0, float(h - 14))

    elif style == "ledger_columnar":
        # Historical Kassenbuch / Apothecary / Clinical Casebook Ledger
        target_lines = float(rng.uniform(24.0, 36.0))
        spacing = float(np.clip(h / target_lines, 20.0, 58.0))
        header_y = int(h * rng.uniform(0.08, 0.13)) if h >= 320 else 0
        y_rel = y_idx - float(header_y)
        h_rules = _periodic_lines(y_rel, spacing, 0.5 * spacing, 0.90)
        if header_y > 0:
            h_rules[:header_y, :] = 0.0
        rule_density += (h_rules * rule_mod)[:, :, None] * ink_palettes["ledger_blue"][None, None, :] * float(strength) * 1.08

        # Double-ruled red/blue horizontal header bar
        if header_y > 10:
            hb1 = np.exp(-0.5 * ((y_idx - float(header_y)) / 1.2) ** 2).astype(np.float32)
            hb2 = np.exp(-0.5 * ((y_idx - float(header_y - 5.0)) / 1.0) ** 2).astype(np.float32)
            rule_density += (np.maximum(hb1, hb2) * rule_mod)[:, :, None] * ink_palettes["red_margin"][None, None, :] * float(strength) * 1.20

        # Vertical ledger columns: date col on left + 2-3 currency/dosage columns on right
        if w >= 320:
            left_margin_x = int(w * rng.uniform(0.11, 0.15))
            c_r1 = int(w * rng.uniform(0.70, 0.76))
            c_r2 = int(w * rng.uniform(0.81, 0.85))
            c_r3 = int(w * rng.uniform(0.90, 0.93))
            right_margin_x = c_r1
            v_red = np.zeros((1, w), dtype=np.float32)
            v_blue = np.zeros((1, w), dtype=np.float32)
            for cx in (left_margin_x, c_r1, c_r3):
                v_red = np.maximum(v_red, np.exp(-0.5 * ((x_idx - float(cx)) / 1.15) ** 2).astype(np.float32))
            for cx in (c_r1 + 4, c_r2):
                v_blue = np.maximum(v_blue, np.exp(-0.5 * ((x_idx - float(cx)) / 0.95) ** 2).astype(np.float32))
            rule_density += (v_red * rule_mod)[:, :, None] * ink_palettes["red_margin"][None, None, :] * float(strength) * 1.12
            rule_density += (v_blue * rule_mod)[:, :, None] * ink_palettes["ledger_blue"][None, None, :] * float(strength) * 0.95
        horizontal_ys = _collect_periodic_positions(h, spacing, 0.5 * spacing - float(header_y), float(header_y) + 6.0, float(h - 14))

    elif style == "dot_grid":
        # Punktraster (Bullet / Field / Lab Notebook dot matrix)
        target_lines = float(rng.uniform(28.0, 42.0))
        spacing = float(np.clip(h / target_lines, 20.0, 56.0))
        y_phase = float(rng.uniform(0.0, spacing))
        x_phase = float(rng.uniform(0.0, spacing))
        dot_sigma = float(rng.uniform(1.1, 1.8))
        dy = np.abs(((y_idx + y_phase) % spacing) - 0.5 * spacing)
        dx = np.abs(((x_idx + x_phase) % spacing) - 0.5 * spacing)
        dots = np.exp(-0.5 * (dy * dy + dx * dx) / (dot_sigma * dot_sigma)).astype(np.float32)
        mx0, mx1 = int(w * 0.05), int(w * 0.95)
        my0, my1 = int(h * 0.045), int(h * 0.955)
        dots[:my0, :] = 0.0
        dots[my1:, :] = 0.0
        dots[:, :mx0] = 0.0
        dots[:, mx1:] = 0.0
        header_y, left_margin_x, right_margin_x = my0, mx0, mx1
        rule_density += (dots * rule_mod)[:, :, None] * ink_palettes["grey_slate"][None, None, :] * float(strength) * 1.35
        horizontal_ys = _collect_periodic_positions(h, spacing, y_phase, float(my0) + 4.0, float(my1) - 6.0)

    # Subtle modern bond paper micro-grain
    grain = (fbm2d(h, w, rng, base_grid=max(16, min(h, w) // 24), octaves=2) - 0.5).astype(np.float32)
    grain_density = grain[:, :, None] * np.array([0.16, 0.16, 0.15], dtype=np.float32)[None, None, :] * float(strength)

    return rule_density + grain_density, {
        "op": "substrate_fiber_texture",
        "style": sub_style,
        "base_style": style,
        "strength": round(float(strength), 3),
        "line_spacing_px": round(float(spacing), 2),
        "rule_geometry": {
            "horizontal_ys": horizontal_ys,
            "spacing_px": round(float(spacing), 2),
            "left_margin_x": left_margin_x,
            "right_margin_x": right_margin_x,
            "header_y": int(header_y),
        },
    }


def apply_substrate_fiber_texture(
    layers: DocumentLayers,
    rng: np.random.Generator,
    *,
    style: str = "papyrus",
    strength: float = 0.22,
    tile: np.ndarray | None = None,
) -> tuple[DocumentLayers, dict]:
    """Overlay papyrus cross-fiber weave, palm-leaf striations, laid paper, or technical/notebook rulings."""
    h, w = layers.substrate_micro.shape[:2]

    doc_gate = (layers.parchment_mask > 0).astype(np.float32)
    if tile is not None and tile.ndim >= 2:
        preserve_axis = style.lower() in {"papyrus", "palm_leaf", "laid", "laid_paper", "rag_paper"}
        tiled = _quilt_density_tile(tile, h, w, rng, preserve_axis=preserve_axis)
        layers.substrate_micro += tiled * float(strength) * doc_gate[:, :, None]
        return layers, {
            "op": "substrate_fiber_texture",
            "style": f"real_tile:{style}",
            "strength": round(float(strength), 3),
            "quilt_mode": "hann_axis_preserved" if preserve_axis else "hann_dihedral",
        }

    if style == "papyrus":
        # Distinct horizontal recto fibers + fainter vertical verso cross-fibers (`P.Cair.Zen.*`)
        horiz = fbm2d(h, w, rng, base_grid=max(10, h // 45), octaves=4, anisotropy=(3.5, 0.22)) - 0.5
        vert = fbm2d(h, w, rng, base_grid=max(10, w // 45), octaves=3, anisotropy=(0.25, 3.0)) - 0.5
        # Add subtle periodic strip seams
        tex = (0.72 * horiz + 0.35 * vert).astype(np.float32)
        fiber_bgr = np.array([1.22, 0.90, 0.60], dtype=np.float32)
    elif style == "palm_leaf":
        # Fine elongated horizontal palm-leaf striations (`cudl_add1683`)
        horiz = fbm2d(h, w, rng, base_grid=max(14, h // 32), octaves=4, anisotropy=(4.2, 0.14)) - 0.5
        tex = horiz.astype(np.float32)
        fiber_bgr = np.array([1.18, 0.86, 0.55], dtype=np.float32)
    elif style in NOTEBOOK_PAPER_STYLES:
        total_d, meta = _render_notebook_paper_ruling(h, w, rng, style=style, strength=float(strength))
        layers.substrate_micro += total_d * doc_gate[:, :, None]
        return layers, meta
    else:  # laid paper
        # Periodic horizontal laid lines + wider vertical chain lines
        y_idx = np.arange(h, dtype=np.float32)[:, None]
        x_idx = np.arange(w, dtype=np.float32)[None, :]
        laid_period = float(rng.uniform(5.0, 9.5))
        chain_period = float(rng.uniform(45.0, 85.0))
        laid = 0.5 * np.sin(2.0 * np.pi * y_idx / laid_period)
        chain = 0.5 * np.exp(-(((x_idx % chain_period) - 0.5 * chain_period) / 1.4) ** 2)
        tex = (0.28 * laid + 0.45 * chain).astype(np.float32)
        fiber_bgr = np.array([0.85, 0.78, 0.70], dtype=np.float32)

    layers.substrate_micro += tex[:, :, None] * fiber_bgr[None, None, :] * float(strength) * doc_gate[:, :, None]
    return layers, {
        "op": "substrate_fiber_texture",
        "style": style,
        "strength": round(float(strength), 3),
    }
