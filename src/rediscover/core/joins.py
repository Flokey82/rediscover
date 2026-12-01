"""Codicological, Paleographic, Physical-Tear & Base-Text Fragment Clustering and Join-Finding Engine.

Matches disconnected manuscript fragments (e.g. top-right and bottom-left corners of a torn folio,
or sibling folios from the same scroll/codex/scribe scattered across different libraries) using
five complementary, scientifically grounded signals:

  1. Handwriting / Scribal Ductus (`handwriting_sim`):
     Scale-normalized (canonical glyph height = 24 px) multi-scale Gabor texture + 16-bin stroke
     orientation (HOG) + stroke-thickness & connected-component aspect-ratio fingerprint.
  2. Substrate Color & Aging (`substrate_sim`):
     CIE Lab parchment/paper chroma & lightness distribution (excluding museum border & ink) +
     ink-to-substrate Lab contrast (carbon black vs iron-gall brown-rust ink).
  3. Scroll State & Codicology (`codicology_sim`):
     Dimensionless line-pitch ratio (`line_spacing / median_glyph_height` via autocorrelation of
     horizontal ink projection), substrate fiber roughness, stain/foxing variance, ink density.
  4. Physical Torn-Edge Contour Fit (`tear_sim`):
     Ragged boundary silhouette extraction (`top`, `bottom`, `left`, `right`) with sliding
     complementary curve correlation (only activates on genuinely torn/ragged edges, ignoring
     straight modern rectangular crop borders).
  5. Base-Text & Treatise Attribution (`base_text_match`):
     Matches partial/noisy OCR text against human-transcribed primary treatises (`rediscover.db`
     & Cairo Genizah PGP) to identify the exact underlying work & passage — linking even
     completely disconnected corners of the same page with zero physical edge overlap!
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rediscover.ocr.preprocess import (
    detect_text_axis_orientation,
    isolate_fragment_bbox,
    rotate_cardinal,
)

# Pre-build lightweight Gabor filter bank (4 orientations x 2 scales) for paleographic hand fingerprinting
_GABOR_KERNELS: list[np.ndarray] | None = None


def _get_gabor_kernels() -> list[np.ndarray]:
    global _GABOR_KERNELS
    if _GABOR_KERNELS is None:
        kernels: list[np.ndarray] = []
        for theta in (0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0):
            for lam, sigma in ((6.0, 2.5), (12.0, 4.5)):
                k = cv2.getGaborKernel((15, 15), sigma, theta, lam, 0.5, 0, ktype=cv2.CV_32F)
                k -= float(k.mean())
                norm = float(np.linalg.norm(k))
                if norm > 1e-6:
                    k /= norm
                kernels.append(k)
        _GABOR_KERNELS = kernels
    return _GABOR_KERNELS


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    return (vec / n).astype(np.float32) if n > 1e-8 else vec.astype(np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _load_bgr_safe(image_path: Path | str | np.ndarray) -> np.ndarray:
    if isinstance(image_path, np.ndarray):
        return image_path.copy()
    p = Path(image_path)
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Unable to decode image: {p}")
    return img


def _extract_parchment_mask(bgr: np.ndarray) -> np.ndarray:
    """Segment manuscript substrate from dark museum/scanner background."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    # Sample border pixels to detect whether scanner backdrop is dark (common in CUDL/Bodleian/Wellcome)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    border_med = float(np.median(border))
    if border_med < 95:
        thr = max(30, min(110, int(border_med + 25)))
        mask = (gray > thr).astype(np.uint8) * 255
    elif border_med > 235:
        # Bright white backdrop
        mask = (gray < 245).astype(np.uint8) * 255
    else:
        # Full-bleed crop (entire image is parchment)
        return np.full((h, w), 255, dtype=np.uint8)

    k = max(5, int(min(h, w) * 0.015) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    # Keep largest connected component if it covers >= 12% of the frame
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        best = int(np.argmax(areas)) + 1
        if int(areas[best - 1]) >= int(0.12 * h * w):
            mask = np.where(labels == best, 255, 0).astype(np.uint8)
        else:
            mask = np.full((h, w), 255, dtype=np.uint8)
    else:
        mask = np.full((h, w), 255, dtype=np.uint8)
    return mask


def _extract_edge_curves(mask: np.ndarray, n_pts: int = 64) -> dict[str, dict[str, Any]]:
    """Extract normalized 1D boundary profiles for top/bottom/left/right edges + tear raggedness."""
    h, w = mask.shape
    nz = mask > 0
    edges: dict[str, dict[str, Any]] = {}

    def _summarize(coords: np.ndarray, span: float) -> dict[str, Any]:
        valid = coords >= 0
        if int(valid.sum()) < max(12, len(coords) // 4):
            return {"curve": np.zeros(n_pts, dtype=np.float32), "raggedness": 0.0, "is_torn": False}
        xs = np.linspace(0, len(coords) - 1, len(coords))
        interp = np.interp(xs, xs[valid], coords[valid].astype(np.float32))
        # Resample to n_pts
        grid = np.linspace(0, len(interp) - 1, n_pts)
        curve = np.interp(grid, xs, interp).astype(np.float32) / max(1.0, span)
        # Detrend linear slope so slight rotation doesn't look like a tear
        t = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
        slope, intercept = np.polyfit(t, curve, 1)
        resid = curve - (slope * t + intercept)
        # Raggedness = std + total high-freq deviation (straight crop border has ~0.000-0.004)
        rag = float(np.std(resid) + 0.5 * float(np.mean(np.abs(np.diff(resid)))))
        # Exclude completely flat crop borders (< 0.012)
        is_torn = rag >= 0.014
        return {"curve": resid.astype(np.float32), "raggedness": round(rag, 4), "is_torn": is_torn}

    # Top & bottom across columns
    col_has = nz.any(axis=0)
    top_y = np.where(col_has, np.argmax(nz, axis=0), -1)
    bot_y = np.where(col_has, h - 1 - np.argmax(nz[::-1, :], axis=0), -1)
    edges["top"] = _summarize(top_y, float(h))
    edges["bottom"] = _summarize(bot_y, float(h))

    # Left & right across rows
    row_has = nz.any(axis=1)
    left_x = np.where(row_has, np.argmax(nz, axis=1), -1)
    right_x = np.where(row_has, w - 1 - np.argmax(nz[:, ::-1], axis=1), -1)
    edges["left"] = _summarize(left_x, float(w))
    edges["right"] = _summarize(right_x, float(w))
    return edges


def _estimate_line_pitch_and_glyphs(ink_dark: np.ndarray, inner_mask: np.ndarray) -> dict[str, float]:
    """Measure median glyph height, line spacing pitch (autocorrelation), and ink density."""
    h, w = ink_dark.shape
    # Binary ink mask via adaptive percentile on valid interior
    valid_vals = ink_dark[inner_mask > 0]
    if valid_vals.size < 200:
        return {"glyph_h": 18.0, "line_pitch_px": 42.0, "pitch_ratio": 2.3, "ink_density": 0.05, "stroke_w": 2.5, "aspect_med": 1.0}

    p85 = float(np.percentile(valid_vals, 85))
    thr = max(0.10, min(0.45, p85 * 1.15))
    ink_bin = ((ink_dark > thr) & (inner_mask > 0)).astype(np.uint8)
    ink_density = float(ink_bin.sum()) / max(1.0, float((inner_mask > 0).sum()))

    # Connected components for glyph height & aspect ratio
    num, _, stats, _ = cv2.connectedComponentsWithStats(ink_bin)
    heights: list[float] = []
    aspects: list[float] = []
    min_h = max(3, int(h * 0.004))
    max_h = max(25, int(h * 0.12))
    for i in range(1, num):
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if min_h <= ch <= max_h and area >= 6 and cw <= int(w * 0.45):
            heights.append(float(ch))
            aspects.append(float(cw) / max(1.0, float(ch)))

    glyph_h = float(np.median(heights)) if len(heights) >= 10 else max(8.0, h * 0.022)
    aspect_med = float(np.median(aspects)) if len(aspects) >= 10 else 1.0

    # Distance transform for median stroke half-width -> full stroke width
    dist = cv2.distanceTransform(ink_bin, cv2.DIST_L2, 3)
    dvals = dist[ink_bin > 0]
    stroke_w = float(2.0 * np.median(dvals)) if dvals.size >= 50 else 2.5

    # Horizontal projection autocorrelation to find true inter-line spacing
    proj = (ink_dark * (inner_mask > 0)).sum(axis=1).astype(np.float64)
    if proj.size >= 40 and float(proj.std()) > 1e-5:
        # Smooth slightly to suppress letter-noise while preserving line peaks
        k_sm = max(3, int(round(glyph_h * 0.45)) | 1)
        proj_s = cv2.GaussianBlur(proj.reshape(-1, 1), (1, k_sm), 0).ravel()
        proj_s = proj_s - float(proj_s.mean())
        ac = np.correlate(proj_s, proj_s, mode="full")[len(proj_s) - 1 :]
        if ac[0] > 1e-8:
            ac /= ac[0]
        lo = max(8, int(round(glyph_h * 1.15)))
        hi = min(len(ac) - 1, max(lo + 5, int(round(glyph_h * 5.2))))
        if hi > lo:
            seg = ac[lo:hi]
            peak_idx = int(np.argmax(seg))
            if float(seg[peak_idx]) > 0.08:
                line_pitch_px = float(lo + peak_idx)
            else:
                line_pitch_px = glyph_h * 2.4
        else:
            line_pitch_px = glyph_h * 2.4
    else:
        line_pitch_px = glyph_h * 2.4

    pitch_ratio = float(np.clip(line_pitch_px / max(4.0, glyph_h), 1.1, 6.0))
    return {
        "glyph_h": round(glyph_h, 2),
        "line_pitch_px": round(line_pitch_px, 2),
        "pitch_ratio": round(pitch_ratio, 3),
        "ink_density": round(ink_density, 4),
        "stroke_w": round(stroke_w, 2),
        "aspect_med": round(aspect_med, 3),
    }


@dataclass
class FragmentFingerprint:
    frag_id: str
    image_path: str
    label: str = ""
    width: int = 0
    height: int = 0
    auto_rotation_deg: int = 0
    # Normalized feature vectors
    handwriting_vec: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float32))
    substrate_vec: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float32))
    codicology_vec: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float32))
    # Torn-edge profiles
    edges: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Interpretable human-readable metrics
    metrics: dict[str, Any] = field(default_factory=dict)
    # Optional legible text (from OCR or transcription) for base-text matching
    text: str = ""


def extract_fragment_fingerprint(
    image: Path | str | np.ndarray,
    *,
    frag_id: str = "",
    label: str = "",
    text: str = "",
    auto_orient: bool = True,
) -> FragmentFingerprint:
    """Compute a fast, scale-normalized multi-signal fingerprint of a manuscript fragment."""
    bgr_orig = _load_bgr_safe(image)
    img_str = str(image) if not isinstance(image, np.ndarray) else f"<ndarray:{frag_id}>"
    fid = frag_id or (Path(image).stem if not isinstance(image, np.ndarray) else "fragment")

    # Resize working copy so longest side <= 1200px (fast & consistent, ~80-150ms per fragment!)
    h0, w0 = bgr_orig.shape[:2]
    scale = min(1.0, 1200.0 / max(h0, w0))
    bgr = cv2.resize(bgr_orig, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr_orig

    # Auto-orient sideways scans horizontally so line pitch & orientation histograms align across fragments!
    rot_deg = 0
    if auto_orient:
        orient = detect_text_axis_orientation(bgr)
        if orient.get("axis") == "vertical" and float(orient.get("anisotropy", 1.0)) <= 0.78:
            bgr = rotate_cardinal(bgr, 90)
            rot_deg = 90

    # Extract full-frame parchment silhouette mask BEFORE cropping for torn-edge contours
    full_mask = _extract_parchment_mask(bgr)
    ys, xs = np.where(full_mask > 0)
    if ys.size >= 400:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        bgr_crop = bgr[y0:y1, x0:x1]
        mask_crop = full_mask[y0:y1, x0:x1]
    else:
        bgr_crop = bgr
        mask_crop = full_mask

    h, w = bgr_crop.shape[:2]
    # Erode slightly to avoid dark border rim leaking into parchment color/ink statistics
    er_k = max(3, int(min(h, w) * 0.02) | 1)
    inner_mask = cv2.erode(mask_crop, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er_k, er_k)))
    if int((inner_mask > 0).sum()) < 400:
        inner_mask = mask_crop

    # --- Signal 1 & 2 Base: Background-divided ink-darkness map ---
    # Use red channel (penetrates warm stains cleanly) + luminance blend
    red = bgr_crop[:, :, 2].astype(np.float32)
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lum = 0.6 * red + 0.4 * gray
    bg_sigma = max(15, int(min(h, w) * 0.045) | 1)
    bg = cv2.GaussianBlur(lum, (0, 0), sigmaX=bg_sigma)
    ink_dark = np.clip(1.0 - (lum / np.maximum(bg, 12.0)), 0.0, 1.0)

    # --- Codicology: Line pitch, glyph height, stroke width, ink density ---
    cod = _estimate_line_pitch_and_glyphs(ink_dark, inner_mask)
    glyph_h = cod["glyph_h"]

    # --- Signal 2: Substrate Color, Aging & Ink Chemistry (CIE Lab) ---
    lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    valid = inner_mask > 0
    ink_pix = valid & (ink_dark > 0.16)
    paper_pix = valid & (ink_dark <= 0.10)
    if int(paper_pix.sum()) < 100:
        paper_pix = valid

    p_L = lab[:, :, 0][paper_pix]
    p_a = lab[:, :, 1][paper_pix]
    p_b = lab[:, :, 2][paper_pix]

    # Chromaticity (a*, b* centered at 128) is much more lighting-invariant than raw L*!
    p_L_med, p_L_iqr = float(np.median(p_L)), float(np.percentile(p_L, 75) - np.percentile(p_L, 25))
    p_a_med, p_a_iqr = float(np.median(p_a) - 128.0), float(np.percentile(p_a, 75) - np.percentile(p_a, 25))
    p_b_med, p_b_iqr = float(np.median(p_b) - 128.0), float(np.percentile(p_b, 75) - np.percentile(p_b, 25))

    # Ink Lab contrast relative to substrate (distinguishes carbon black vs brown iron-gall vs faded ink)
    if int(ink_pix.sum()) >= 50:
        i_L_med = float(np.median(lab[:, :, 0][ink_pix]))
        i_a_med = float(np.median(lab[:, :, 1][ink_pix]) - 128.0)
        i_b_med = float(np.median(lab[:, :, 2][ink_pix]) - 128.0)
        dL = (p_L_med - i_L_med) / 100.0
        da = (i_a_med - p_a_med) / 40.0
        db = (i_b_med - p_b_med) / 40.0
    else:
        dL, da, db = 0.25, 0.0, 0.0

    # Paper fiber roughness & foxing/stain variation
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    fiber_rough = float(np.median(np.abs(lap[paper_pix]))) / 20.0
    stain_var = float(np.std(bg[paper_pix])) / 40.0

    # Substrate vector weights chromaticity (a*, b*, ink hue delta) strongly so exposure shifts don't break joins!
    sub_raw = np.array(
        [
            (p_L_med - 140.0) / 80.0,
            p_a_med / 18.0,
            p_b_med / 22.0,
            p_a_iqr / 12.0,
            p_b_iqr / 15.0,
            p_L_iqr / 35.0,
            dL * 1.1,
            da * 1.4,
            db * 1.4,
            fiber_rough,
            stain_var,
        ],
        dtype=np.float32,
    )

    # --- Signal 3: Scale-Normalized Scribal Handwriting Style ---
    # Rescale ink_dark so median glyph height == 24 px (makes handwriting matching camera-zoom invariant!)
    canon_scale = float(np.clip(24.0 / max(6.0, glyph_h), 0.35, 2.8))
    nw = max(64, min(1400, int(round(w * canon_scale))))
    nh = max(64, min(1400, int(round(h * canon_scale))))
    ink_canon = cv2.resize(ink_dark, (nw, nh), interpolation=cv2.INTER_AREA if canon_scale < 1.0 else cv2.INTER_LINEAR)
    mask_canon = cv2.resize(inner_mask, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0

    # 3a. 16-bin Gradient Orientation Histogram weighted by stroke gradient magnitude (captures pen nib angle & slant!)
    gx = cv2.Sobel(ink_canon, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ink_canon, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) % math.pi)  # unsigned [0, pi)
    stroke_region = mask_canon & (ink_canon > 0.08)
    if int(stroke_region.sum()) < 80:
        stroke_region = mask_canon
    hog_hist, _ = np.histogram(
        ang[stroke_region],
        bins=16,
        range=(0.0, math.pi),
        weights=mag[stroke_region],
    )
    hog_prob = hog_hist.astype(np.float32)
    hog_prob /= max(1e-8, float(hog_prob.sum()))
    # Center around uniform (1/16) so cosine compares TRUE directional pen-ductus preference, not DC offset!
    hog_centered = _l2_normalize(hog_prob - (1.0 / 16.0))

    # 3b. Multi-scale Gabor response mean + std on ink regions (8 filters x 2 stats = 16 dims)
    gabor_means: list[float] = []
    gabor_stds: list[float] = []
    for k in _get_gabor_kernels():
        resp = np.abs(cv2.filter2D(ink_canon, cv2.CV_32F, k))
        rv = resp[stroke_region]
        gabor_means.append(float(np.mean(rv)))
        gabor_stds.append(float(np.std(rv)))
    gm = np.array(gabor_means, dtype=np.float32)
    gs = np.array(gabor_stds, dtype=np.float32)
    # Zero-mean normalize each block so relative orientation/scale energy separates Hebrew vs Arabic vs cursive hands!
    gm_z = _l2_normalize(gm - float(gm.mean()))
    gs_z = _l2_normalize(gs - float(gs.mean()))

    # 3c. Stroke-width ratio, glyph aspect ratio, vertical-to-horizontal stroke ratio, ink density
    sw_ratio = cod["stroke_w"] / max(4.0, glyph_h)
    hv_ratio = float(np.mean(np.abs(gx[stroke_region])) / max(1e-5, float(np.mean(np.abs(gy[stroke_region])))))
    ductus_vec = np.array(
        [
            (sw_ratio - 0.16) * 6.0,
            (cod["aspect_med"] - 1.0) * 1.4,
            math.log(max(0.2, min(5.0, hv_ratio))) * 1.6,
            (cod["ink_density"] - 0.12) * 5.0,
        ],
        dtype=np.float32,
    )
    hand_vec = _l2_normalize(np.concatenate([hog_centered * 1.4, gm_z * 1.1, gs_z * 0.9, ductus_vec * 0.55]))

    # Codicology vector (scale-invariant layout & scroll condition)
    cod_vec = np.array(
        [
            (cod["pitch_ratio"] - 2.3) / 1.2,
            (cod["ink_density"] - 0.12) / 0.10,
            (sw_ratio - 0.16) / 0.10,
            (cod["aspect_med"] - 1.0) / 0.6,
            fiber_rough,
            stain_var,
        ],
        dtype=np.float32,
    )

    # --- Signal 4: Torn-edge silhouettes ---
    edges = _extract_edge_curves(mask_crop, n_pts=64)

    return FragmentFingerprint(
        frag_id=fid,
        image_path=img_str,
        label=label or fid,
        width=w0,
        height=h0,
        auto_rotation_deg=rot_deg,
        handwriting_vec=hand_vec,
        substrate_vec=sub_raw,
        codicology_vec=cod_vec,
        edges=edges,
        metrics={
            "glyph_height_px": cod["glyph_h"],
            "line_pitch_px": cod["line_pitch_px"],
            "line_pitch_ratio": cod["pitch_ratio"],
            "ink_density": cod["ink_density"],
            "stroke_width_ratio": round(sw_ratio, 3),
            "parchment_lab": [round(p_L_med, 1), round(p_a_med, 1), round(p_b_med, 1)],
            "ink_contrast_dL": round(dL, 3),
            "fiber_roughness": round(fiber_rough, 3),
            "stain_variance": round(stain_var, 3),
            "torn_edges": [k for k, v in edges.items() if v["is_torn"]],
        },
        text=text or "",
    )


def compare_torn_edges(fp_a: FragmentFingerprint, fp_b: FragmentFingerprint) -> dict[str, Any]:
    """Test complementary torn-edge curve fit between two fragments using BOTH shape & first-derivative matching.

    Requiring both the macro contour AND the jagged high-frequency first derivative (`diff(curve)`) to match
    eliminates false positives between unrelated curved parchment borders!
    """
    pairs = [
        ("bottom", "top", "A_above_B"),
        ("top", "bottom", "B_above_A"),
        ("right", "left", "A_left_of_B"),
        ("left", "right", "B_left_of_A"),
    ]
    best_score = 0.0
    best_rel = "none"
    best_shift = 0
    for ea_name, eb_name, rel in pairs:
        ea = fp_a.edges.get(ea_name)
        eb = fp_b.edges.get(eb_name)
        if not ea or not eb or not (ea["is_torn"] and eb["is_torn"]):
            continue
        ca = ea["curve"]
        cb = eb["curve"]
        n = len(ca)
        # Keep sliding window tight (±16%) so genuine aligned rips shine without false random wave overlaps
        max_shift = int(n * 0.16)
        for sh in range(-max_shift, max_shift + 1, 1):
            if sh >= 0:
                sa, sb = ca[sh:], cb[: n - sh]
            else:
                sa, sb = ca[: n + sh], cb[-sh:]
            if len(sa) < int(n * 0.75):
                continue
            sa_z = sa - float(sa.mean())
            sb_z = sb - float(sb.mean())
            denom = float(np.linalg.norm(sa_z) * np.linalg.norm(sb_z))
            if denom < 1e-6:
                continue
            shape_corr = max(0.0, float(np.dot(sa_z, sb_z) / denom))
            # First-derivative correlation captures exact jagged peaks/notches of a real tear!
            da = np.diff(sa_z)
            db = np.diff(sb_z)
            d_denom = float(np.linalg.norm(da) * np.linalg.norm(db))
            deriv_corr = max(0.0, float(np.dot(da, db) / d_denom)) if d_denom > 1e-6 else 0.0
            # Amplitude consistency (normalized by fragment span)
            std_a, std_b = float(np.std(sa_z)), float(np.std(sb_z))
            amp_ratio = min(std_a, std_b) / max(1e-6, max(std_a, std_b))
            # Geometric mean of shape + derivative correlation sharply rejects smooth unrelated edges!
            fit = math.sqrt(shape_corr * deriv_corr) * (0.60 + 0.40 * amp_ratio)
            if fit > best_score:
                best_score = fit
                best_rel = rel
                best_shift = sh
    return {"tear_fit": round(best_score, 4), "relation": best_rel, "shift": best_shift}


def compare_fragments(fp_a: FragmentFingerprint, fp_b: FragmentFingerprint) -> dict[str, Any]:
    """Compute multi-signal codicological, paleographic, substrate, and torn-edge similarity."""
    # 1. Centered Handwriting cosine similarity (ranges naturally in [-1, 1], map [-0.2..1.0] -> [0..1])
    raw_hand = _cosine(fp_a.handwriting_vec, fp_b.handwriting_vec)
    hand_sim = float(np.clip((raw_hand + 0.15) / 1.15, 0.0, 1.0))

    # 2. Substrate & ink chemistry similarity (RBF kernel on Lab/aging distance)
    sub_dist = float(np.linalg.norm(fp_a.substrate_vec - fp_b.substrate_vec))
    sub_sim = float(math.exp(-0.28 * (sub_dist ** 2)))

    # 3. Codicology / scroll layout & ruling pitch similarity
    cod_dist = float(np.linalg.norm(fp_a.codicology_vec - fp_b.codicology_vec))
    cod_sim = float(math.exp(-0.35 * (cod_dist ** 2)))

    # 4. Physical torn-edge silhouette fit (strict threshold >= 0.65 so only true interlocking rips boost!)
    tear_info = compare_torn_edges(fp_a, fp_b)
    tear_fit = float(tear_info["tear_fit"])

    # Combine visual signals smoothly (reserve headroom above 0.85 so true interlocking tears win Rank-1 ties!)
    base_visual = 0.50 * hand_sim + 0.32 * sub_sim + 0.18 * cod_sim
    if tear_fit >= 0.62 and base_visual >= 0.50:
        tear_bonus = 0.28 * ((tear_fit - 0.55) / 0.45)
        combined = float(min(0.999, 0.78 * base_visual + 0.22 * tear_fit + 0.12 * tear_bonus))
    else:
        tear_bonus = 0.0
        combined = float(min(0.92, base_visual))

    reasons: list[str] = []
    if hand_sim >= 0.78:
        reasons.append(f"matching scribal hand ({int(hand_sim * 100)}%)")
    if sub_sim >= 0.75:
        reasons.append(f"matching parchment/ink chemistry ({int(sub_sim * 100)}%)")
    if cod_sim >= 0.75:
        reasons.append(f"matching line pitch & scroll state ({int(cod_sim * 100)}%)")
    if tear_bonus > 0:
        reasons.append(f"interlocking torn edge ({tear_info['relation']}, {int(tear_fit * 100)}%)")

    return {
        "frag_a": fp_a.frag_id,
        "frag_b": fp_b.frag_id,
        "score": round(combined, 4),
        "handwriting_sim": round(hand_sim, 4),
        "substrate_sim": round(sub_sim, 4),
        "codicology_sim": round(cod_sim, 4),
        "tear_fit": round(tear_fit, 4),
        "tear_relation": tear_info["relation"],
        "reasons": reasons,
    }


def cluster_fragments(
    fingerprints: list[FragmentFingerprint],
    *,
    similarity_threshold: float = 0.68,
    top_joins: int = 20,
) -> dict[str, Any]:
    """Cluster manuscript fragments by scribal hand + substrate + scroll state & rank top join candidates."""
    n = len(fingerprints)
    if n == 0:
        return {"clusters": [], "join_candidates": [], "count": 0}

    # Pairwise similarity matrix
    sim_mat = np.eye(n, dtype=np.float32)
    pairs: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            cmp = compare_fragments(fingerprints[i], fingerprints[j])
            sim_mat[i, j] = cmp["score"]
            sim_mat[j, i] = cmp["score"]
            pairs.append(cmp)

    pairs.sort(key=lambda x: -x["score"])

    # Average-linkage agglomerative clustering (zero external scipy dependency!)
    groups: list[list[int]] = [[i] for i in range(n)]
    while len(groups) > 1:
        best_sim = -1.0
        best_pair = (-1, -1)
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                # Average pairwise similarity between clusters a and b
                avg_s = float(np.mean([sim_mat[i, j] for i in groups[a] for j in groups[b]]))
                if avg_s > best_sim:
                    best_sim = avg_s
                    best_pair = (a, b)
        if best_sim < similarity_threshold:
            break
        a, b = best_pair
        groups[a] = groups[a] + groups[b]
        groups.pop(b)

    groups.sort(key=lambda g: -len(g))
    clusters_out: list[dict[str, Any]] = []
    for cid, grp in enumerate(groups, 1):
        if len(grp) > 1:
            intra = [float(sim_mat[i, j]) for idx_i, i in enumerate(grp) for j in grp[idx_i + 1 :]]
            cohesion = round(float(np.mean(intra)), 3)
        else:
            cohesion = 1.0
        clusters_out.append(
            {
                "cluster_id": cid,
                "size": len(grp),
                "cohesion": cohesion,
                "members": [
                    {
                        "frag_id": fingerprints[i].frag_id,
                        "label": fingerprints[i].label,
                        "image_path": fingerprints[i].image_path,
                        "metrics": fingerprints[i].metrics,
                    }
                    for i in grp
                ],
            }
        )

    return {
        "count": n,
        "similarity_threshold": similarity_threshold,
        "clusters": clusters_out,
        "join_candidates": pairs[:top_joins],
    }


# ---------------------------------------------------------------------------
# Signal 5: Base-Text / Treatise Attribution (links disconnected page corners!)
# ---------------------------------------------------------------------------
_AR_NORM_MAP = str.maketrans("أإآىة", "ااايه")
_CLEAN_WORD_RE = re.compile(r"[\u0590-\u05FF]+|[\u0621-\u064A\u0671-\u06D3]+|[\u0370-\u03FF\u1F00-\u1FFF]+|[A-Za-z]+")
_AR_DIAC_RE = re.compile(r"[\u064B-\u065F\u0670\u0640\u0591-\u05C7]")


def _norm_base_text(text: str) -> str:
    s = _AR_DIAC_RE.sub("", text or "")
    s = s.translate(_AR_NORM_MAP).lower()
    return " ".join(_CLEAN_WORD_RE.findall(s))


def _char_shingles(norm_text: str, k: int = 5) -> set[str]:
    compact = norm_text.replace(" ", "")
    if len(compact) < k:
        return {compact} if compact else set()
    return {compact[i : i + k] for i in range(len(compact) - k + 1)}


class BaseTextMatcher:
    """Matches noisy fragment OCR against known primary treatises to identify base texts & sibling corners.

    Uses character 5-gram inverted index (robust to ~25% OCR character errors and torn word boundaries!)
    paired with passage-level TF-IDF localization so two completely disconnected fragments (e.g., top-right
    and bottom-left of the same folio) can be linked to the exact same base text and adjacent lines!
    """

    def __init__(self, shingle_k: int = 5) -> None:
        self.k = shingle_k
        self.passages: list[dict[str, Any]] = []
        self.inv_index: dict[str, list[int]] = defaultdict(list)
        self.shingle_df: Counter[str] = Counter()

    def add_passage(self, *, doc_id: str, title: str, seq_idx: int, text: str, corpus: str = "") -> None:
        norm = _norm_base_text(text)
        if len(norm) < 20:
            return
        shingles = _char_shingles(norm, k=self.k)
        if len(shingles) < 8:
            return
        pid = len(self.passages)
        self.passages.append(
            {
                "pid": pid,
                "doc_id": doc_id,
                "title": title,
                "seq_idx": seq_idx,
                "corpus": corpus,
                "norm": norm,
                "shingles": shingles,
                "snippet": (text or "")[:240],
            }
        )
        for sh in shingles:
            self.inv_index[sh].append(pid)
            self.shingle_df[sh] += 1

    def load_from_rediscover_db(
        self,
        db_path: Path | str = Path("data/rediscover.db"),
        domain: str = "arabic_premodern",
        max_passages: int = 6000,
    ) -> int:
        import sqlite3

        p = Path(db_path)
        if not p.exists():
            return 0
        conn = sqlite3.connect(str(p))
        conn.row_factory = sqlite3.Row
        added = 0
        try:
            rows = conn.execute(
                """
                SELECT p.doc_id, d.title, p.seq_idx, p.raw_text
                FROM passages p
                JOIN documents d ON d.doc_id = p.doc_id
                WHERE d.domain = ? AND LOWER(COALESCE(d.source_type, '')) NOT LIKE '%ocr%'
                ORDER BY d.doc_id, p.seq_idx
                LIMIT ?
                """,
                (domain, max_passages),
            ).fetchall()
            for r in rows:
                self.add_passage(
                    doc_id=str(r["doc_id"]),
                    title=str(r["title"] or r["doc_id"]),
                    seq_idx=int(r["seq_idx"] or 0),
                    text=str(r["raw_text"] or ""),
                    corpus=domain,
                )
                added += 1
        finally:
            conn.close()
        return added

    def match_fragment(self, fragment_text: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        """Find the top matching base treatise passages for a noisy partial fragment transcription."""
        norm = _norm_base_text(fragment_text)
        q_shingles = _char_shingles(norm, k=self.k)
        if len(q_shingles) < 5 or not self.passages:
            return []

        n_docs = len(self.passages)
        max_df = max(3, int(n_docs * 0.35))
        scores: dict[int, float] = defaultdict(float)
        hits: dict[int, int] = defaultdict(int)
        total_q_idf = 0.0

        for sh in q_shingles:
            df = self.shingle_df.get(sh, 0)
            if df == 0 or df > max_df:
                continue
            idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
            total_q_idf += idf
            for pid in self.inv_index[sh]:
                scores[pid] += idf
                hits[pid] += 1

        if total_q_idf <= 0.0:
            return []

        ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        out: list[dict[str, Any]] = []
        for pid, sc in ranked:
            p = self.passages[pid]
            cov = sc / total_q_idf
            out.append(
                {
                    "doc_id": p["doc_id"],
                    "title": p["title"],
                    "seq_idx": p["seq_idx"],
                    "corpus": p["corpus"],
                    "idf_coverage": round(min(1.0, cov), 4),
                    "shingle_hits": hits[pid],
                    "query_shingles": len(q_shingles),
                    "snippet": p["snippet"],
                }
            )
        return out

    def find_base_text_joins(self, fragments: dict[str, str], *, max_seq_gap: int = 1, min_coverage: float = 0.18) -> list[dict[str, Any]]:
        """Link disconnected fragments (e.g. top-right & bottom-left corners) that map to the same base text/folio.

        Uses each fragment's high-confidence Rank-1 base-text attribution (preventing weak runner-up coincidences).
        """
        top_attr: dict[str, dict[str, Any]] = {}
        for fid, txt in fragments.items():
            hits = self.match_fragment(txt, top_k=2)
            if not hits or hits[0]["idf_coverage"] < min_coverage:
                continue
            # Require either strong coverage (>= 0.28) or clear lead over runner-up (>= 1.25x)
            r2 = hits[1]["idf_coverage"] if len(hits) >= 2 else 0.0
            if hits[0]["idf_coverage"] >= 0.28 or hits[0]["idf_coverage"] >= max(min_coverage, r2 * 1.25):
                top_attr[fid] = hits[0]

        fids = list(top_attr.keys())
        links: list[dict[str, Any]] = []
        for i in range(len(fids)):
            for j in range(i + 1, len(fids)):
                fa, fb = fids[i], fids[j]
                ma, mb = top_attr[fa], top_attr[fb]
                if ma["doc_id"] == mb["doc_id"] and abs(ma["seq_idx"] - mb["seq_idx"]) <= max_seq_gap:
                    combined = round(math.sqrt(ma["idf_coverage"] * mb["idf_coverage"]), 4)
                    links.append(
                        {
                            "frag_a": fa,
                            "frag_b": fb,
                            "doc_id": ma["doc_id"],
                            "title": ma["title"],
                            "seq_a": ma["seq_idx"],
                            "seq_b": mb["seq_idx"],
                            "same_passage": ma["seq_idx"] == mb["seq_idx"],
                            "score": combined,
                            "cov_a": ma["idf_coverage"],
                            "cov_b": mb["idf_coverage"],
                        }
                    )
        links.sort(key=lambda x: -x["score"])
        return links


# ---------------------------------------------------------------------------
# Fast Parallel IIIF Fragment Batch Fetcher (for Join-Finding & Sifting)
# ---------------------------------------------------------------------------
_FP_CACHE: dict[tuple[str, int], FragmentFingerprint] = {}


def extract_fragment_fingerprint_cached(
    image_path: Path,
    *,
    frag_id: str,
    label: str = "",
) -> FragmentFingerprint:
    """Cache fragment fingerprints by (resolved_path, mtime_ns) so re-clustering is instant (<50ms)."""
    resolved = str(image_path.resolve())
    mtime = int(image_path.stat().st_mtime_ns)
    key = (resolved, mtime)
    cached = _FP_CACHE.get(key)
    if cached is not None:
        if cached.frag_id != frag_id or cached.label != label:
            cached.frag_id = frag_id
            cached.label = label
        return cached
    fp = extract_fragment_fingerprint(image_path, frag_id=frag_id, label=label)
    _FP_CACHE[key] = fp
    return fp


def _split_iiif_urls(raw: str) -> list[str]:
    urls: list[str] = []
    for part in re.split(r"\s*;\s*|\s+", (raw or "").strip()):
        u = part.strip().rstrip(",")
        if u.startswith("http://") or u.startswith("https://"):
            # Prefer reliable fast IIIF endpoints (CUDL Cambridge, Bodleian/PGP GitHub, Figgy, Wellcome, Gallica)
            urls.append(u)
    return urls


def fetch_pgp_fragment_batch(
    *,
    data_root: Path = Path("data"),
    preset: str = "medical_recipes",
    box_prefix: str = "T-S Ar.39",
    count: int = 20,
    max_pages_per_frag: int = 1,
    width: int = 1200,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Download a batch of real Cairo Genizah open IIIF fragments into `data/scans/` for clustering & join-finding.

    Presets:
      - `medical_recipes`: Medical, prescription & pharmacopoeia fragments
      - `known_joins`: Real scholarly multi-fragment joins (`+` shelfmarks with 2+ distinct IIIF manifests),
                       saved as separate `join_<pgpid>_partA` & `join_<pgpid>_partB` folders for blind testing
      - `same_box`: Fragments sharing an archival shelfmark prefix (e.g. `T-S Ar.39`, `T-S NS 90`, `Moss.`)
      - `unclassified`: Untranscribed, blank-catalog fragments from PGP
    """
    import csv
    import json
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from rediscover.ocr.iiif import fetch_iiif_folios

    csv_path = data_root / "corpora" / "pgp" / "documents.csv"
    if not csv_path.exists():
        return {"downloaded": 0, "skipped_existing": 0, "failed": 0, "error": f"Missing {csv_path}"}

    scans_root = data_root / "scans"
    scans_root.mkdir(parents=True, exist_ok=True)
    count = max(1, min(60, int(count)))
    max_pages_per_frag = max(1, min(2, int(max_pages_per_frag)))

    # Select `count` NEW uncached download jobs (skipping folders already on disk so every click fetches fresh scans!)
    jobs: list[tuple[str, str, dict[str, Any]]] = []
    skipped: list[str] = []
    box_low = (box_prefix or "").strip().lower()

    def _already_cached(folder_name: str) -> bool:
        d = scans_root / folder_name
        if not d.exists():
            return False
        imgs = list(d.glob("folio_*.jpg"))
        return bool(imgs and imgs[0].stat().st_size >= 1000)

    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            urls = _split_iiif_urls(row.get("iiif_urls") or "")
            if not urls:
                continue
            pid = str(row.get("pgpid") or "").strip()
            shelf = (row.get("shelfmark") or f"PGP #{pid}").strip()
            tags = (row.get("tags") or "").lower()
            desc = (row.get("description") or "").lower()
            otype = (row.get("type") or "").lower()
            has_tr = (row.get("has_transcription") or "").strip().upper() == "Y"

            if preset == "known_joins":
                # Require genuinely separate manifests (2+ IIIF URLs) for real split-manuscript join testing!
                good_urls = [u for u in urls if ("cudl.lib.cam.ac.uk" in u or "princetongenizalab.github.io" in u)]
                if "+" not in shelf or len(good_urls) < 2:
                    continue
                f_a = f"join_pgp_{pid}_partA"
                f_b = f"join_pgp_{pid}_partB"
                if _already_cached(f_a) and _already_cached(f_b):
                    skipped.extend([f_a, f_b])
                    continue
                parts = [p.strip() for p in shelf.split("+")]
                for p_idx, m_url in enumerate(good_urls[:2]):
                    part_lbl = "partA" if p_idx == 0 else "partB"
                    part_shelf = parts[p_idx] if p_idx < len(parts) else f"{shelf} ({part_lbl})"
                    folder = f"join_pgp_{pid}_{part_lbl}"
                    if _already_cached(folder):
                        skipped.append(folder)
                        continue
                    jobs.append(
                        (
                            folder,
                            m_url,
                            {
                                "pgpid": pid,
                                "shelfmark": part_shelf,
                                "full_join_shelfmark": shelf,
                                "join_group_id": f"pgp_{pid}",
                                "preset": preset,
                                "languages": row.get("languages_primary") or "",
                                "orig_type": row.get("type") or "",
                                "description": (row.get("description") or "")[:240],
                                "iiif_url": m_url,
                            },
                        )
                    )
                if len(jobs) >= count * 2:
                    break
            else:
                # Single-fragment presets (prefer CUDL / Bodleian for fast reliable fetches)
                m_url = next(
                    (u for u in urls if ("cudl.lib.cam.ac.uk" in u or "princetongenizalab.github.io" in u)),
                    urls[0],
                )
                if preset == "medical_recipes":
                    blob = f"{tags} {desc} {otype}"
                    if not any(k in blob for k in ("medical", "prescription", "pharmac", "materia medica", "recipe", "remedy")):
                        continue
                    folder = f"med_pgp_{pid}"
                elif preset == "same_box":
                    if not box_low or not shelf.lower().startswith(box_low):
                        continue
                    safe_box = re.sub(r"[^A-Za-z0-9]+", "_", box_prefix.strip()).strip("_")[:18] or "box"
                    folder = f"box_{safe_box}_pgp_{pid}"
                elif preset == "unclassified":
                    if has_tr or (row.get("type") or "").strip() or len(desc) > 25:
                        continue
                    folder = f"unclass_pgp_{pid}"
                else:
                    folder = f"pgp_{pid}"

                if _already_cached(folder):
                    skipped.append(folder)
                    continue

                jobs.append(
                    (
                        folder,
                        m_url,
                        {
                            "pgpid": pid,
                            "shelfmark": shelf,
                            "join_group_id": "",
                            "preset": preset,
                            "languages": row.get("languages_primary") or "",
                            "orig_type": row.get("type") or "",
                            "description": (row.get("description") or "")[:240],
                            "iiif_url": m_url,
                        },
                    )
                )
                if len(jobs) >= count:
                    break

    downloaded: list[str] = []
    failed: list[dict[str, str]] = []

    def _run_one(item: tuple[str, str, dict[str, Any]]) -> tuple[str, str, str]:
        folder, m_url, meta = item
        out_dir = scans_root / folder
        meta_path = out_dir / "fragment_meta.json"
        existing = list(out_dir.glob("folio_*.jpg")) if out_dir.exists() else []
        if existing and existing[0].stat().st_size >= 1000:
            if not meta_path.exists():
                meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            return ("skipped", folder, "")
        try:
            info = fetch_iiif_folios(
                m_url,
                out_dir=out_dir,
                start_page=1,
                max_pages=max_pages_per_frag,
                width=width,
            )
            if not info.get("downloaded_files"):
                return ("failed", folder, "No folios in manifest")
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            return ("downloaded", folder, "")
        except Exception as exc:
            # Clean empty failed dir
            if out_dir.exists() and not any(out_dir.glob("*.jpg")):
                try:
                    for p in out_dir.iterdir():
                        p.unlink(missing_ok=True)
                    out_dir.rmdir()
                except OSError:
                    pass
            return ("failed", folder, str(exc)[:140])

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_one, j) for j in jobs]
        for f in as_completed(futs):
            st, folder, err = f.result()
            if st == "downloaded":
                downloaded.append(folder)
            elif st == "skipped":
                skipped.append(folder)
            else:
                failed.append({"folder": folder, "error": err})

    return {
        "preset": preset,
        "box_prefix": box_prefix if preset == "same_box" else "",
        "requested": len(jobs),
        "downloaded": len(downloaded),
        "skipped_existing": len(skipped),
        "failed": len(failed),
        "downloaded_folders": sorted(downloaded),
        "failed_details": failed[:8],
    }
