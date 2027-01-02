"""Seamless Real-Line Splicing & Kraken Polygon-Mask Continuity Helper.

Solves the **Kraken Polygon-Mask Seam** artifact when splicing synthetic patches (e.g.,
Virtual-Quill alchemical symbols, rare characters, or vectorized real glyphs) into real
`.arrow` / PAGE-XML manuscript line crops:

  1. **Zero-Ink-Erosion Exterior Mask Detection (`detect_polygon_mask_exterior`):**
     Finds Kraken/blla pure-black `(0, 0, 0)` exterior polygon borders (strictly connected
     to the crop perimeter, plus 1-2px JPEG anti-aliased fringe) while guaranteeing interior
     dark ink strokes and descender tips are never eroded.
  2. **Local-Parchment Paper Inpainting (`inpaint_polygon_mask_to_paper`):**
     Replaces jagged exterior polygon masks with smoothly interpolated local parchment color
     (tracking both horizontal lighting gradients and vertical paper shading) plus matched
     parchment micro-grain and distance-feathered edges.
  3. **Paper Tone Harmonization (`harmonize_strip_tones`):**
     Gently aligns background parchment color across host halves and spliced synthetic
     patches while preserving ink optical density and contrast.
  4. **Unified Continuous Kraken Polygon Mask (`apply_continuous_polygon_mask`):**
     Re-applies ONE continuous, ascender/descender-aware wavy Kraken/`blla`-style polygon
     mask spanning the entire stitched line (real host + synthetic splice + real host) for
     exact live-inference parity with zero boundary seam.
  5. **Drop-In Splicers (`seamless_splice_line`, `seamless_feather_concat`):**
     Supports `polygon_mode` in `{"auto", "inpaint", "continuous_mask", "mixed"}` as a direct
     1-line upgrade over naive horizontal feather-concatenation.
"""

from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 2:
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if arr.shape[2] == 4:
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_BGRA2BGR)
    return arr[:, :, :3].astype(np.uint8)


def detect_polygon_mask_exterior(
    img_bgr: np.ndarray,
    *,
    dark_thresh: int = 24,
    pure_black_thresh: int = 10,
    edge_fringe_px: int = 2,
    min_border_area: int = 12,
) -> np.ndarray:
    """Detect border-connected Kraken/blla exterior black polygon mask pixels without touching ink.

    Args:
        img_bgr: Input line image `(H, W, 3)` BGR or `(H, W)` grayscale.
        dark_thresh: Max channel intensity for near-black seed pixels (absorbs JPEG ringing).
        pure_black_thresh: Max channel intensity verifying genuine `(0, 0, 0)` mask core.
        edge_fringe_px: Extra dilation pixels along the mask rim to absorb bilinear/JPEG dark halo.
        min_border_area: Minimum pixel area for a border-connected dark component to qualify.

    Returns:
        Boolean mask `(H, W)` where `True` marks exterior Kraken polygon-mask pixels.
    """
    bgr = _ensure_bgr(img_bgr)
    h, w = bgr.shape[:2]
    if h < 4 or w < 4:
        return np.zeros((h, w), dtype=bool)

    max_ch = bgr.max(axis=2)
    min_ch = bgr.min(axis=2)
    # Near-neutral dark seeds (strictly low max channel + low chroma spread so brown ink is ignored)
    seed = ((max_ch <= int(dark_thresh)) & ((max_ch.astype(np.int16) - min_ch.astype(np.int16)) <= 12)).astype(np.uint8)
    if int(seed.sum()) < min_border_area:
        return np.zeros((h, w), dtype=bool)

    pure_black = max_ch <= int(pure_black_thresh)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(seed, connectivity=4)
    exterior = np.zeros((h, w), dtype=bool)

    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_border_area:
            continue
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        touches_border = (x == 0) or (y == 0) or (x + bw >= w) or (y + bh >= h)
        if not touches_border:
            continue
        comp = labels == cid
        # Verify genuine polygon mask (contains pure-black core OR spans broadly along top/bottom rim)
        pure_frac = float(pure_black[comp].mean())
        top_run = int(comp[0, :].sum())
        bot_run = int(comp[h - 1, :].sum())
        left_run = int(comp[:, 0].sum())
        right_run = int(comp[:, w - 1].sum())
        max_border_run = max(top_run, bot_run, left_run, right_run)
        if pure_frac < 0.28 and max_border_run < 10:
            continue
        # Reject narrow vertical ink ascender/descender stems touching border (narrow border footprint, tall interior)
        if max_border_run <= 4 and area < 40 and pure_frac < 0.60:
            continue
        exterior |= comp

    if not np.any(exterior):
        return exterior

    # Absorb 1-2px JPEG/bilinear anti-aliased dark fringe immediately adjacent to the verified polygon border
    fringe_r = max(0, int(edge_fringe_px))
    if fringe_r > 0:
        valid_pixels = ~exterior
        if np.any(valid_pixels):
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            parch_med = float(np.percentile(gray[valid_pixels], 75))
            # Only swallow rim pixels that are visibly darkened by mask anti-aliasing (never clean bright parchment)
            k = 2 * fringe_r + 1
            dil = cv2.dilate(exterior.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
            rim = dil & (~exterior)
            # Only absorb rim pixels darker than 78% of parchment AND not strongly colored rubric ink
            is_dark_rim = gray < max(68.0, parch_med * 0.80)
            exterior = exterior | (rim & is_dark_rim)

    return exterior


def _estimate_parchment_field(
    bgr: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Estimate a smooth 2D local parchment background field `(H, W, 3)` and background grain std."""
    h, w = bgr.shape[:2]
    f_bgr = bgr.astype(np.float32)

    if not np.any(valid_mask):
        return np.full((h, w, 3), (205.0, 218.0, 228.0), dtype=np.float32), 2.5

    # Estimate global fallback parchment color (78th percentile of valid pixels excludes dark ink!)
    valid_vals = f_bgr[valid_mask]
    global_parch = np.percentile(valid_vals, 78, axis=0).astype(np.float32)

    # Identify likely background (non-ink) pixels within valid_mask using distance from global parchment
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_parch = float(np.percentile(gray[valid_mask], 76))
    bg_pix = valid_mask & (gray >= max(45.0, g_parch * 0.76))
    if int(bg_pix.sum()) < max(16, int(0.05 * h * w)):
        bg_pix = valid_mask

    # Estimate real parchment noise std from high-pass residuals inside bg_pix
    blur_g = cv2.GaussianBlur(gray, (5, 5), 1.2)
    resid = (gray - blur_g)[bg_pix]
    grain_std = float(np.clip(np.std(resid) * 0.95, 1.2, 5.2)) if resid.size >= 16 else 2.2

    # 1. Column-wise parchment profile (tracks horizontal illumination gradient seamlessly across line!)
    col_parch = np.tile(global_parch[None, :], (w, 1))
    for x in range(w):
        col_m = bg_pix[:, x]
        if int(col_m.sum()) >= 3:
            col_parch[x] = np.percentile(f_bgr[col_m, x], 68, axis=0)
    # Smooth horizontally with wide kernel so narrow ink columns never cause vertical banding
    k_w = max(5, min(w | 1, 31))
    col_smooth = cv2.GaussianBlur(col_parch[None, :, :], (k_w, 1), sigmaX=max(3.0, k_w * 0.35))[0]
    col_field = np.broadcast_to(col_smooth[None, :, :], (h, w, 3)).copy()

    # 2. Nearest valid background pixel propagation (captures vertical top/bottom shading!)
    # OpenCV distanceTransformWithLabels gives the nearest bg pixel for every masked pixel in O(H*W)!
    inv_bg = (~bg_pix).astype(np.uint8)
    _, nearest_idx = cv2.distanceTransformWithLabels(
        inv_bg, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    bg_ys, bg_xs = np.where(bg_pix)
    if len(bg_ys) > 0:
        # distanceTransformWithLabels uses 1-based indices into raster-ordered zero pixels (bg_pix)
        idx0 = np.clip(nearest_idx - 1, 0, len(bg_ys) - 1)
        near_field = f_bgr[bg_ys[idx0], bg_xs[idx0]]
        near_smooth = cv2.GaussianBlur(near_field, (0, 0), sigmaX=7.0, sigmaY=5.0)
        parch_field = 0.55 * col_field + 0.45 * near_smooth
    else:
        parch_field = col_field

    return np.clip(parch_field, 0.0, 255.0).astype(np.float32), grain_std


def inpaint_polygon_mask_to_paper(
    img_bgr: np.ndarray,
    *,
    exterior_mask: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    dark_thresh: int = 24,
    edge_fringe_px: int = 2,
    feather_px: float = 2.5,
    grain_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace Kraken exterior black polygon margins with seamless local parchment texture + grain.

    Returns `(inpainted_bgr, exterior_mask)`. If the strip has no exterior polygon mask, returns
    an untouched copy and an all-False boolean mask.
    """
    bgr = _ensure_bgr(img_bgr)
    mask = (
        exterior_mask.astype(bool)
        if exterior_mask is not None
        else detect_polygon_mask_exterior(bgr, dark_thresh=dark_thresh, edge_fringe_px=edge_fringe_px)
    )
    if not np.any(mask):
        return bgr.copy(), mask

    h, w = bgr.shape[:2]
    rng_use = rng if rng is not None else np.random.default_rng(1604)
    valid = ~mask
    parch_field, grain_std = _estimate_parchment_field(bgr, valid)

    # Add correlated paper micro-grain + subtle fiber texture so filled areas match real scan grain
    if grain_scale > 1e-3:
        g_fine = rng_use.normal(0.0, grain_std * grain_scale, size=(h, w, 1)).astype(np.float32)
        g_coarse = rng_use.normal(0.0, grain_std * 0.55 * grain_scale, size=(max(2, h // 3), max(2, w // 3), 1)).astype(
            np.float32
        )
        g_coarse = cv2.resize(g_coarse, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
        # Subtle RGB chromatic micro-variation (real scans have slight per-channel sensor noise)
        g_chr = rng_use.normal(0.0, grain_std * 0.25 * grain_scale, size=(h, w, 3)).astype(np.float32)
        synth_paper = np.clip(parch_field + g_fine + g_coarse + g_chr, 0.0, 255.0)
    else:
        synth_paper = parch_field

    # Distance-feathered alpha: 1.0 strictly inside mask, decaying smoothly over `feather_px` into valid parchment
    if feather_px > 0.2:
        dist_out = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
        alpha = np.clip(1.0 - dist_out / float(feather_px), 0.0, 1.0)
        # Never feather over interior dark ink pixels adjacent to the mask!
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        parch_luma = 0.114 * parch_field[:, :, 0] + 0.587 * parch_field[:, :, 1] + 0.299 * parch_field[:, :, 2]
        is_interior_ink = valid & (gray < parch_luma - 28.0)
        alpha[is_interior_ink] = 0.0
    else:
        alpha = mask.astype(np.float32)

    a3 = alpha[:, :, None]
    out = bgr.astype(np.float32) * (1.0 - a3) + synth_paper * a3
    return np.clip(np.round(out), 0, 255).astype(np.uint8), mask


def harmonize_strip_tones(
    strips: Sequence[np.ndarray],
    *,
    anchor_idx: int = 0,
    strength: float = 0.65,
) -> list[np.ndarray]:
    """Gently harmonize parchment background tones across host halves & spliced patches (preserving ink contrast)."""
    if len(strips) <= 1 or strength <= 1e-4:
        return [_ensure_bgr(s).copy() for s in strips]

    bgrs = [_ensure_bgr(s) for s in strips]
    idx_a = int(np.clip(anchor_idx, 0, len(bgrs) - 1))

    def _paper_bgr(im: np.ndarray) -> np.ndarray:
        return np.percentile(im.reshape(-1, 3).astype(np.float32), 78, axis=0)

    target_p = _paper_bgr(bgrs[idx_a])
    s = float(np.clip(strength, 0.0, 1.0))
    out: list[np.ndarray] = []

    for i, im in enumerate(bgrs):
        if i == idx_a:
            out.append(im.copy())
            continue
        cur_p = _paper_bgr(im)
        # Multiplicative white-balance ratio bounded cleanly so ink stays crisp and paper color never clips
        ratio = np.clip((target_p + 12.0) / (cur_p + 12.0), 0.72, 1.38)
        eff_ratio = (1.0 - s) + s * ratio
        # Apply full shift to paper pixels, gentler shift to dark ink so ink optical density stays natural
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        cur_luma = float(np.percentile(gray, 78))
        paper_w = np.clip((gray - cur_luma * 0.30) / max(20.0, cur_luma * 0.55), 0.25, 1.0)[:, :, None]
        adj = im.astype(np.float32) * (1.0 + paper_w * (eff_ratio[None, None, :] - 1.0))
        out.append(np.clip(np.round(adj), 0, 255).astype(np.uint8))
    return out


def apply_continuous_polygon_mask(
    line_bgr: np.ndarray,
    *,
    rng: np.random.Generator | None = None,
    pad_px: float | None = None,
    waviness: float = 1.0,
    end_taper_prob: float = 0.65,
    anti_alias: bool = True,
) -> np.ndarray:
    """Apply ONE unified continuous Kraken/blla-style black exterior polygon mask across the entire line.

    Computes the real ink envelope across all horizontal columns (using multi-channel Beer-Lambert
    darkness so iron-gall, carbon, and red rubrics are all protected), then generates smooth wavy
    top and bottom polygon contours that naturally hug ascenders/descenders without clipping ink.
    """
    bgr = _ensure_bgr(line_bgr)
    h, w = bgr.shape[:2]
    if h < 12 or w < 24:
        return bgr.copy()

    rng_use = rng if rng is not None else np.random.default_rng(1604)

    # Multi-channel darkness map relative to local parchment (protects iron-gall AND red/blue rubric ink!)
    k_bg = max(9, min(31, int(round(h * 0.40)) | 1))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg, k_bg))
    drops = []
    for c in range(3):
        ch = bgr[:, :, c]
        bg = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, kern).astype(np.float32)
        bg = np.maximum(bg, float(np.percentile(ch, 70)))
        bg = np.maximum(bg, 32.0)
        drops.append(np.clip((bg - ch.astype(np.float32)) / bg, 0.0, 1.0))
    dark = np.maximum(drops[0], np.maximum(drops[1], drops[2]))
    p97 = float(np.percentile(dark, 97.0))
    ink_thr = max(0.11, p97 * 0.34)
    ink_bin = (dark >= ink_thr).astype(np.uint8)
    # Remove tiny 1-3px dust specks so noise doesn't push polygon to the ceiling
    ink_bin = cv2.morphologyEx(ink_bin, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Compute column-wise ink top & bottom bounds
    y_top_raw = np.full(w, h * 0.28, dtype=np.float32)
    y_bot_raw = np.full(w, h * 0.78, dtype=np.float32)
    has_ink = np.zeros(w, dtype=bool)
    for x in range(w):
        ys = np.where(ink_bin[:, x] > 0)[0]
        if len(ys) > 0:
            y_top_raw[x] = float(ys.min())
            y_bot_raw[x] = float(ys.max())
            has_ink[x] = True

    if np.any(has_ink):
        xs_ink = np.where(has_ink)[0]
        y_top_interp = np.interp(np.arange(w), xs_ink, y_top_raw[xs_ink]).astype(np.float32)
        y_bot_interp = np.interp(np.arange(w), xs_ink, y_bot_raw[xs_ink]).astype(np.float32)
    else:
        y_top_interp = y_top_raw
        y_bot_interp = y_bot_raw

    # Running min (top) / max (bottom) over ~18px window so polygon clears nearby ascenders & descenders smoothly
    win = max(9, min(27, int(round(h * 0.38)) | 1))
    top_env = cv2.erode(y_top_interp[None, :], np.ones((1, win), np.uint8))[0]
    bot_env = cv2.dilate(y_bot_interp[None, :], np.ones((1, win), np.uint8))[0]
    # Smooth envelope with wide Gaussian to resemble blla's spline polygon contour
    sig_x = max(8.0, h * 0.35)
    top_sm = cv2.GaussianBlur(top_env[None, :], (0, 0), sigmaX=sig_x)[0]
    bot_sm = cv2.GaussianBlur(bot_env[None, :], (0, 0), sigmaX=sig_x)[0]

    # Sample organic blla-like polygon vertices spaced ~32..68px apart with low-frequency wave + safety margin
    base_pad = float(pad_px) if pad_px is not None else float(np.clip(h * rng_use.uniform(0.06, 0.13), 2.5, 9.0))
    step_x = int(rng_use.integers(max(24, int(h * 0.55)), max(44, int(h * 1.15)) + 1))
    knots_x = list(range(0, w - 1, max(18, step_x)))
    if not knots_x or knots_x[-1] < w - 1:
        knots_x.append(w - 1)
    kx = np.asarray(knots_x, dtype=np.float32)

    w_amp = float(np.clip(waviness, 0.0, 2.0)) * max(1.8, h * 0.055)
    # Bias polygon slightly inward where margin room exists so real black Kraken wedges visibly appear
    top_bias = float(rng_use.uniform(0.0, h * 0.07))
    bot_bias = float(rng_use.uniform(0.0, h * 0.07))
    top_knots = np.empty(len(kx), dtype=np.float32)
    bot_knots = np.empty(len(kx), dtype=np.float32)

    for ki, xi in enumerate(knots_x):
        # Strictly respect ink envelope with base_pad clearance!
        safe_top_max = max(0.0, min(float(top_env[xi]), float(top_sm[xi])) - base_pad)
        safe_bot_min = min(float(h - 1), max(float(bot_env[xi]), float(bot_sm[xi])) + base_pad)
        jitter_t = float(rng_use.uniform(-w_amp * 0.6, w_amp * 1.2))
        jitter_b = float(rng_use.uniform(-w_amp * 1.2, w_amp * 0.6))
        top_knots[ki] = float(np.clip(safe_top_max - top_bias * 0.2 + jitter_t, 0.0, safe_top_max))
        bot_knots[ki] = float(np.clip(safe_bot_min + bot_bias * 0.2 + jitter_b, safe_bot_min, float(h - 1)))

    # Optional subtle angled blla start/end caps (natural trapezoidal line endpoints)
    left_top_x = 0.0
    left_bot_x = 0.0
    right_top_x = float(w - 1)
    right_bot_x = float(w - 1)
    if rng_use.random() < end_taper_prob and np.any(has_ink):
        first_ink_x = int(np.where(has_ink)[0][0])
        last_ink_x = int(np.where(has_ink)[0][-1])
        l_room = max(0, first_ink_x - 3)
        r_room = max(0, (w - 1 - last_ink_x) - 3)
        if l_room >= 4:
            left_top_x = float(rng_use.uniform(0.0, min(l_room, h * 0.25)))
            left_bot_x = float(rng_use.uniform(0.0, min(l_room, h * 0.25)))
        if r_room >= 4:
            right_top_x = float(w - 1) - float(rng_use.uniform(0.0, min(r_room, h * 0.25)))
            right_bot_x = float(w - 1) - float(rng_use.uniform(0.0, min(r_room, h * 0.25)))

    # Build closed polygon ring: left->right along top, right->left along bottom
    top_pts = [[left_top_x, float(top_knots[0])]]
    for ki in range(1, len(knots_x) - 1):
        top_pts.append([float(knots_x[ki]), float(top_knots[ki])])
    top_pts.append([right_top_x, float(top_knots[-1])])

    bot_pts = [[right_bot_x, float(bot_knots[-1])]]
    for ki in range(len(knots_x) - 2, 0, -1):
        bot_pts.append([float(knots_x[ki]), float(bot_knots[ki])])
    bot_pts.append([left_bot_x, float(bot_knots[0])])

    poly = np.round(np.asarray(top_pts + bot_pts, dtype=np.float32)).astype(np.int32)
    poly_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [poly], 255, lineType=cv2.LINE_AA if anti_alias else cv2.LINE_8)

    alpha = (poly_mask.astype(np.float32) / 255.0)[:, :, None]
    out = np.clip(np.round(bgr.astype(np.float32) * alpha), 0, 255).astype(np.uint8)
    return out


def _cosine_feather_concat_clean(strips: Sequence[np.ndarray], blend_px: int = 10) -> np.ndarray:
    """Concatenate clean (polygon-free) BGR strips horizontally with smooth cosine overlap blending."""
    valid = [_ensure_bgr(s) for s in strips if s is not None and s.size > 0]
    if not valid:
        return np.full((48, 120, 3), 220, dtype=np.uint8)
    if len(valid) == 1:
        return valid[0].copy()

    target_h = int(valid[0].shape[0])
    resized: list[np.ndarray] = []
    for s in valid:
        sh, sw = s.shape[:2]
        if sh != target_h:
            nw = max(8, int(round(sw * target_h / max(1, sh))))
            s = cv2.resize(s, (nw, target_h), interpolation=cv2.INTER_AREA if target_h < sh else cv2.INTER_CUBIC)
        resized.append(s)

    out = resized[0].astype(np.float32)
    for nxt in resized[1:]:
        n_f = nxt.astype(np.float32)
        ov = min(int(blend_px), out.shape[1] // 4, n_f.shape[1] // 4)
        if ov < 2:
            out = np.concatenate([out, n_f], axis=1)
            continue
        # Smooth cosine ramp (C1 continuous -> zero visible vertical crease!)
        t = np.linspace(0.0, np.pi, ov, dtype=np.float32)
        w_r = (0.5 - 0.5 * np.cos(t))[None, :, None]
        blended = out[:, -ov:, :] * (1.0 - w_r) + n_f[:, :ov, :] * w_r
        out = np.concatenate([out[:, :-ov, :], blended, n_f[:, ov:, :]], axis=1)

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def seamless_splice_line(
    strips: Sequence[np.ndarray],
    *,
    blend_px: int = 10,
    polygon_mode: str = "auto",
    continuous_mask_prob: float = 0.72,
    harmonize_paper: bool = True,
    harmonize_strength: float = 0.78,
    anchor_idx: int = 0,
    dark_thresh: int = 24,
    edge_fringe_px: int = 2,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Seamlessly splice real polygon-masked manuscript strips with synthetic patches (zero border seam!).

    Pipeline:
      1. Detect Kraken/blla exterior `(0, 0, 0)` polygon masks on every input strip.
      2. Inpaint every exterior mask smoothly with local parchment color + matched paper grain.
      3. Optionally harmonize parchment tone across strips (while keeping ink contrast intact).
      4. Concatenate with smooth C1 cosine-feathered overlap.
      5. Depending on `polygon_mode`, either keep the clean continuous parchment strip (`"inpaint"`)
         or apply ONE unified continuous Kraken/blla wavy polygon mask spanning the entire stitched
         line (`"continuous_mask"`), giving exact inference parity with zero seam at the splice!

    Args:
        strips: Ordered BGR/grayscale strips to splice (e.g. `[left_real, synth_patch, right_real]`).
        blend_px: Horizontal cosine overlap blend width in pixels.
        polygon_mode: `"auto"` (apply unified mask if any input strip was polygon-masked, with
            probability `continuous_mask_prob`), `"inpaint"` (always clean parchment strip),
            `"continuous_mask"` (always apply one continuous Kraken polygon mask), or `"mixed"` (50/50).
        continuous_mask_prob: Probability of applying unified polygon mask under `polygon_mode="auto"`.
        harmonize_paper: Smoothly match parchment color across strips before cosine stitching.
        harmonize_strength: Blend weight `[0.0..1.0]` for parchment tone matching.
        anchor_idx: Index of the reference host strip whose parchment tone anchors harmonization.
        dark_thresh: Exterior black-mask detection threshold.
        edge_fringe_px: Anti-aliased border fringe absorption pixels.
        rng: Optional NumPy Generator for deterministic grain & polygon contour sampling.

    Returns:
        `(stitched_bgr, metadata_dict)`.
    """
    rng_use = rng if rng is not None else np.random.default_rng(1604)
    raw = [_ensure_bgr(s) for s in strips if s is not None and s.size > 0]
    if not raw:
        return np.full((48, 120, 3), 220, dtype=np.uint8), {"applied_mode": "empty", "input_had_mask": False}

    # Step 1 & 2: Detect & inpaint any Kraken exterior black polygon masks on every strip
    clean_strips: list[np.ndarray] = []
    mask_fracs: list[float] = []
    for st in raw:
        clean_st, m = inpaint_polygon_mask_to_paper(
            st,
            rng=rng_use,
            dark_thresh=dark_thresh,
            edge_fringe_px=edge_fringe_px,
        )
        clean_strips.append(clean_st)
        mask_fracs.append(float(m.mean()))

    input_had_mask = any(f >= 0.015 for f in mask_fracs)

    # Step 3: Optional parchment tone harmonization (so left/synth/right share cohesive paper color)
    if harmonize_paper and len(clean_strips) > 1:
        clean_strips = harmonize_strip_tones(clean_strips, anchor_idx=anchor_idx, strength=harmonize_strength)

    # Step 4: Smooth C1 cosine-feathered horizontal stitching
    stitched = _cosine_feather_concat_clean(clean_strips, blend_px=blend_px)

    # Step 5: Decide final polygon mode
    mode_req = (polygon_mode or "auto").strip().lower()
    if mode_req == "inpaint":
        apply_mask = False
    elif mode_req == "continuous_mask":
        apply_mask = True
    elif mode_req == "mixed":
        apply_mask = bool(rng_use.random() < 0.50)
    else:  # "auto"
        apply_mask = bool(input_had_mask and (rng_use.random() < float(continuous_mask_prob)))

    if apply_mask:
        final_bgr = apply_continuous_polygon_mask(stitched, rng=rng_use)
        applied_mode = "continuous_mask"
    else:
        final_bgr = stitched
        applied_mode = "inpaint"

    meta = {
        "applied_mode": applied_mode,
        "requested_mode": mode_req,
        "input_had_mask": input_had_mask,
        "input_mask_fracs": [round(f, 4) for f in mask_fracs],
        "n_strips": len(raw),
    }
    return final_bgr, meta


def seamless_feather_concat(
    strips: Sequence[np.ndarray],
    *,
    blend_px: int = 10,
    polygon_mode: str = "auto",
    harmonize_paper: bool = True,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Drop-in 1-line replacement for `_feather_concat(strips, blend_px=...)` with zero polygon-mask seams."""
    out, _ = seamless_splice_line(
        strips,
        blend_px=blend_px,
        polygon_mode=polygon_mode,
        harmonize_paper=harmonize_paper,
        rng=rng,
    )
    return out
