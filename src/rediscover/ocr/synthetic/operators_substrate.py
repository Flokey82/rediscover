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


def apply_substrate_fiber_texture(
    layers: DocumentLayers,
    rng: np.random.Generator,
    *,
    style: str = "papyrus",
    strength: float = 0.22,
    tile: np.ndarray | None = None,
) -> tuple[DocumentLayers, dict]:
    """Overlay papyrus cross-fiber weave, palm-leaf horizontal striations, or laid paper lines."""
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
    elif style in {"lined_notebook", "grid_notebook"}:
        # Modern thin lined/grid notebook paper (Apache-2.0 procedural — supports RTL & LTR margins)
        y_idx = np.arange(h, dtype=np.float32)[:, None]
        x_idx = np.arange(w, dtype=np.float32)[None, :]
        # Scale line spacing realistically to page height (typical notebook has ~22-34 lines per page)
        target_lines = float(rng.uniform(22.0, 34.0)) if style == "lined_notebook" else float(rng.uniform(32.0, 48.0))
        spacing = float(np.clip(h / target_lines, 18.0, 64.0))
        y_phase = float(rng.uniform(0.0, spacing))
        line_sigma = float(rng.uniform(0.75, 1.35))
        # Soft Gaussian ruled horizontal lines
        dy = np.abs(((y_idx + y_phase) % spacing) - 0.5 * spacing)
        h_rules = np.exp(-0.5 * (dy / line_sigma) ** 2).astype(np.float32)
        # Optional top header margin (blank strip at top ~7-11% of page on full-page inputs)
        if h >= 320 and rng.random() < 0.70:
            header_y = int(h * rng.uniform(0.06, 0.11))
            h_rules[:header_y, :] = 0.0
        # Slight uneven offset-press ink density across the ruling
        rule_mod = (0.78 + 0.36 * fbm2d(h, w, rng, base_grid=4, octaves=2)).astype(np.float32)
        # Cool light-blue / blue-grey ruled ink (absorbs red & green slightly -> faint blue line)
        rule_bgr = np.array([0.28, 0.62, 1.05], dtype=np.float32)
        if style == "grid_notebook":
            x_phase = float(rng.uniform(0.0, spacing))
            dx = np.abs(((x_idx + x_phase) % spacing) - 0.5 * spacing)
            v_rules = np.exp(-0.5 * (dx / line_sigma) ** 2).astype(np.float32)
            rules = np.maximum(h_rules, v_rules) * rule_mod
        else:
            rules = h_rules * rule_mod
        rule_density = rules[:, :, None] * rule_bgr[None, None, :] * float(strength) * 1.15

        # Optional red/pink vertical margin rule (50% right side for RTL Hebrew notebooks, 50% left for LTR)
        if w >= 280 and rng.random() < 0.65:
            rtl_margin = bool(rng.random() < 0.50)
            mx = int(w * (rng.uniform(0.86, 0.92) if rtl_margin else rng.uniform(0.08, 0.14)))
            m_line = np.exp(-0.5 * ((x_idx - float(mx)) / (line_sigma * 1.15)) ** 2).astype(np.float32)
            # Red-pink ink absorbs blue & green -> warm pink/red vertical margin line
            margin_bgr = np.array([0.92, 0.88, 0.18], dtype=np.float32)
            rule_density += (m_line * rule_mod)[:, :, None] * margin_bgr[None, None, :] * float(strength) * 0.95

        # Subtle modern bond paper micro-grain
        grain = (fbm2d(h, w, rng, base_grid=max(16, min(h, w) // 24), octaves=2) - 0.5).astype(np.float32)
        grain_density = grain[:, :, None] * np.array([0.16, 0.16, 0.15], dtype=np.float32)[None, None, :] * float(strength)

        layers.substrate_micro += (rule_density + grain_density) * doc_gate[:, :, None]
        return layers, {
            "op": "substrate_fiber_texture",
            "style": style,
            "strength": round(float(strength), 3),
            "line_spacing_px": round(spacing, 2),
        }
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
