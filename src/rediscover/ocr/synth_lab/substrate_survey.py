"""Archival Substrate & Physical-Defect Survey + Zero-Leakage Material Library Builder.

Measures pure, ink-masked physical paper/parchment/papyrus properties across Rediscover's
multi-script manuscript holdings (`data/corpora_htr/`, `data/scans/`, `data/eval/packs/`):
  1. Ink-masked CIE L*a*b* substrate color, illumination gradient, and edge vignetting.
  2. Archival digitization framing (`dark_cradle`, `cudl_blue_mat`, `jts_grid`, `white_studio`,
     `full_bleed`, `bifolium_spread`) + physical leaf contour & torn-edge roughness.
  3. Paper structure & micro-texture: 1D FFT laid-paper wire-line score, Sobel fiber
     anisotropy, ink-free Laplacian grain sharpness, and 3-scale mottling breakdown.
  4. Physical defect detectors: fold creases / binding gutters, curved water tidemarks,
     clustered warm-brown foxing specks, and inter-line bleedthrough ghost ink.
  5. Empirical material archetype taxonomy (`laid_rag_paper`, `smooth_vellum`,
     `papyrus_fibrous`, `folded_genizah_rag`, `water_stained_rag`, `foxed_parchment`,
     `dark_aged_parchment`, `pothi_ochre_paper`, `bw_microfilm_scan`).
  6. Zero-leakage real blank-substrate swatch & irregular leaf-contour library builder
     (strictly enforcing `load_eval_exclude_stems()` — never harvesting pixels from eval packs!).
  7. Profile loader hook (`load_script_substrate_profile`) so synthetic page composers can
     sample real script-matched substrates, palettes, framing modes, and defect frequencies.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from rediscover.ocr.synth_lab.multi_orient_composer import (
    SUBSTRATE_KINDS,
    _build_exclude_lookup,
    _is_stem_excluded,
    load_eval_exclude_stems,
)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}

SUBSTRATE_MATERIALS: tuple[str, ...] = (
    "laid_rag_paper",
    "smooth_vellum",
    "papyrus_fibrous",
    "folded_genizah_rag",
    "water_stained_rag",
    "foxed_parchment",
    "dark_aged_parchment",
    "pothi_ochre_paper",
    "bw_microfilm_scan",
)

FRAMING_MODES: tuple[str, ...] = (
    "dark_cradle",
    "cudl_blue_mat",
    "jts_grid",
    "white_studio",
    "full_bleed",
    "bifolium_spread",
)

# Maps empirical survey material classes -> multi_orient_composer.SUBSTRATE_KINDS
MATERIAL_TO_COMPOSER_SUBSTRATE: dict[str, str] = {
    "laid_rag_paper": "clean_laid_rag",
    "smooth_vellum": "foxed_vellum_follicle",
    "papyrus_fibrous": "fibrous_papyrus_tan",
    "folded_genizah_rag": "folded_creased_genizah",
    "water_stained_rag": "water_tidemark_rag",
    "foxed_parchment": "foxed_vellum_follicle",
    "dark_aged_parchment": "stained_damaged_parchment",
    "pothi_ochre_paper": "fibrous_papyrus_tan",
    "bw_microfilm_scan": "clean_laid_rag",
}

_SCRIPT_ALIASES: dict[str, str] = {
    "hebrew": "hebrew_genizah",
    "genizah": "hebrew_genizah",
    "judeo_arabic": "hebrew_genizah",
    "arabic": "arabic_naskh",
    "persian": "persian_nastaliq",
    "greek": "greek_byzantine",
    "papyrus": "greek_papyrus",
    "latin": "latin_medieval",
    "german": "german_kanzlei",
    "kanzlei": "german_kanzlei",
    "kurrent": "german_kurrent",
    "french": "european_early_modern",
    "italian": "european_early_modern",
    "english": "european_early_modern",
    "early_modern": "european_early_modern",
    "sanskrit": "sanskrit_devanagari",
    "devanagari": "sanskrit_devanagari",
    "cyrillic": "slavonic_cyrillic",
    "slavonic": "slavonic_cyrillic",
}

_SKIP_FILENAME_TOKENS = (
    "_qc",
    "qc_sheet",
    "overlay",
    "preview",
    "contact_sheet",
    "substrate_atlas",
)

_EVAL_PATH_TOKENS = {
    "eval",
    "eval_pages",
    "heldout",
    "gold",
}

_LINE_CROP_CORPUS_NAMES = {
    "s13_arabic_haam",
    "em_bullinger_lat_deu_16c",
    "s13_german_kurrent_19c_swiss",
}


def _read_bgr_unicode(path: Path) -> np.ndarray | None:
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return None
        return bgr
    except Exception:
        return None


def _write_jpg_unicode(path: Path, bgr: np.ndarray, quality: int = 90) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            return False
        buf.tofile(str(path))
        return True
    except Exception:
        return False


def _fast_gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur using pyramid downscaling for large sigmas (mathematically ~identical, 20-50x faster)."""
    h, w = img.shape[:2]
    if sigma >= 20.0 and min(h, w) >= 64:
        ds = 4
        small = cv2.resize(img, (max(8, w // ds), max(8, h // ds)), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma / float(ds))
        return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)
    if sigma >= 10.0 and min(h, w) >= 48:
        ds = 2
        small = cv2.resize(img, (max(8, w // ds), max(8, h // ds)), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma / float(ds))
        return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


def _percentiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"p10": 0.0, "p50": 0.0, "p90": 0.0, "mean": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    p10, p50, p90 = np.percentile(arr, [10, 50, 90])
    return {
        "p10": round(float(p10), 4),
        "p50": round(float(p50), 4),
        "p90": round(float(p90), 4),
        "mean": round(float(np.mean(arr)), 4),
    }


def _largest_component_mask(binary: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = int(np.argmax(areas)) + 1
    out = np.zeros_like(binary)
    out[labels == best] = 255
    return out


def _fill_mask_holes(binary: np.ndarray) -> np.ndarray:
    """Fill interior holes in a 0/255 binary mask cleanly."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return binary
    largest = max(contours, key=cv2.contourArea)
    out = np.zeros_like(binary)
    cv2.drawContours(out, [largest], -1, 255, thickness=-1)
    return out


def _compute_leaf_contour_stats(
    leaf_mask: np.ndarray,
) -> tuple[float, float, list[list[float]] | None]:
    """Compute leaf_fill_ratio, edge_roughness in [0, 1], and optional normalized contour polygon."""
    h, w = leaf_mask.shape[:2]
    total_area = float(max(1, h * w))
    contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 1.0, 0.0, None
    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    fill_ratio = float(np.clip(area / total_area, 0.0, 1.0))
    if area < 0.04 * total_area or len(cnt) < 12:
        return fill_ratio, 0.0, None

    hull = cv2.convexHull(cnt)
    hull_area = float(max(1.0, cv2.contourArea(hull)))
    solidity = float(np.clip(area / hull_area, 0.0, 1.0))

    cnt_perim = float(cv2.arcLength(cnt, True))
    hull_perim = float(max(1.0, cv2.arcLength(hull, True)))
    perim_excess = max(0.0, cnt_perim / hull_perim - 1.0)

    # Local high-frequency edge deckle / tear jitter around smoothed contour
    pts = cnt[:, 0, :].astype(np.float32)
    n_pts = len(pts)
    win = max(7, min(35, (n_pts // 24) | 1))
    if n_pts > win * 2:
        pad = win // 2
        padded = np.vstack([pts[-pad:], pts, pts[:pad]])
        kernel = np.ones(win, dtype=np.float32) / float(win)
        sx = np.convolve(padded[:, 0], kernel, mode="valid")[:n_pts]
        sy = np.convolve(padded[:, 1], kernel, mode="valid")[:n_pts]
        dev = np.hypot(pts[:, 0] - sx, pts[:, 1] - sy)
        norm_dev = float(np.percentile(dev, 85)) / math.sqrt(area)
    else:
        norm_dev = 0.0

    # Combine concavity (1 - solidity), perimeter excess, and local tear jitter into [0, 1]
    roughness = float(
        np.clip(
            1.8 * (1.0 - solidity) + 1.4 * perim_excess + 14.0 * norm_dev,
            0.0,
            1.0,
        )
    )

    # Normalized simplified polygon for irregular/torn leaf silhouette library
    norm_poly: list[list[float]] | None = None
    if roughness >= 0.055 and 0.22 <= fill_ratio <= 0.94:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw >= 32 and bh >= 32:
            eps = 0.004 * cnt_perim
            approx = cv2.approxPolyDP(cnt, eps, True)[:, 0, :]
            if 6 <= len(approx) <= 160:
                norm_poly = [
                    [
                        round(float(np.clip((px - x) / float(bw), 0.0, 1.0)), 4),
                        round(float(np.clip((py - y) / float(bh), 0.0, 1.0)), 4),
                    ]
                    for px, py in approx
                ]

    return round(fill_ratio, 4), round(roughness, 4), norm_poly


def _border_grid_score(border_strip: np.ndarray) -> float:
    """Measure periodic grid-line spectral peak in a grayscale border strip (JTS graph paper)."""
    if border_strip.size < 256:
        return 0.0
    prof = np.mean(border_strip.astype(np.float32), axis=0)
    if prof.size < 48:
        return 0.0
    prof = prof - cv2.GaussianBlur(prof.reshape(1, -1), (15, 1), 0).ravel()
    win = np.hanning(len(prof)).astype(np.float32)
    spec = np.abs(np.fft.rfft(prof * win))
    freqs = np.fft.rfftfreq(len(prof), d=1.0)
    # Graph paper grid lines typically have pitch 4..32 px at <=1024px resolution
    band = (freqs >= 1.0 / 34.0) & (freqs <= 1.0 / 4.0)
    if not np.any(band):
        return 0.0
    sub = spec[band]
    med = float(np.median(sub))
    if med <= 1e-6:
        return 0.0
    return float(np.max(sub) / med)


def _detect_framing_and_leaf(
    bgr: np.ndarray,
    gray: np.ndarray,
    lab_l: np.ndarray,
    lab_a: np.ndarray,
    lab_b: np.ndarray,
    orig_aspect: float,
) -> dict[str, Any]:
    """Classify archival framing mode and isolate the physical manuscript leaf mask."""
    h, w = gray.shape[:2]
    bw = max(8, int(round(w * 0.055)))
    bh = max(8, int(round(h * 0.055)))

    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bh, :] = True
    border_mask[h - bh :, :] = True
    border_mask[:, :bw] = True
    border_mask[:, w - bw :] = True

    interior_mask = np.zeros((h, w), dtype=bool)
    interior_mask[int(h * 0.16) : int(h * 0.84), int(w * 0.16) : int(w * 0.84)] = True

    b_ch = bgr[:, :, 0].astype(np.float32)
    g_ch = bgr[:, :, 1].astype(np.float32)
    r_ch = bgr[:, :, 2].astype(np.float32)
    chroma = np.hypot(lab_a, lab_b)

    # 1. CUDL conservation blue mat
    blue_px = (b_ch - r_ch > 24.0) & (b_ch > 85.0) & (lab_b < -10.0)
    border_blue_frac = float(np.mean(blue_px[border_mask]))

    # 2. JTS graph-paper card (dark shelfmark top bar + cool/neutral bright gridded surround)
    top_bar_h = max(6, int(round(h * 0.065)))
    top_bar_dark = float(np.mean(gray[:top_bar_h, :] < 65))
    side_mask = np.zeros((h, w), dtype=bool)
    side_mask[top_bar_h:, :bw] = True
    side_mask[top_bar_h:, w - bw :] = True
    side_mask[h - bh :, :] = True
    side_bright = float(np.mean(gray[side_mask] > 170)) if np.any(side_mask) else 0.0
    side_neutral = float(np.mean(chroma[side_mask] < 10.0)) if np.any(side_mask) else 0.0
    grid_score = max(
        _border_grid_score(gray[h - bh :, :]),
        _border_grid_score(gray[top_bar_h:, :bw].T),
        _border_grid_score(gray[top_bar_h:, w - bw :].T),
    )

    # 3. Dark digitization cradle
    border_dark_frac = float(np.mean(gray[border_mask] < 65))
    interior_p50 = float(np.median(gray[interior_mask])) if np.any(interior_mask) else float(np.median(gray))
    border_p50 = float(np.median(gray[border_mask]))

    # 4. White studio backdrop
    border_white_frac = float(np.mean((gray[border_mask] > 234) & (chroma[border_mask] < 6.5)))
    interior_l_p50 = float(np.median(lab_l[interior_mask])) if np.any(interior_mask) else float(np.median(lab_l))
    interior_b_p50 = float(np.median(lab_b[interior_mask])) if np.any(interior_mask) else float(np.median(lab_b))
    border_l_p50 = float(np.median(lab_l[border_mask]))
    border_b_p50 = float(np.median(lab_b[border_mask]))

    # 5. Bifolium central binding gutter check
    is_bifolium = False
    if 1.18 <= orig_aspect <= 2.25:
        mid_strip = gray[int(h * 0.15) : int(h * 0.85), :]
        col_med = np.median(mid_strip, axis=0).astype(np.float32)
        left_med = float(np.percentile(col_med[int(w * 0.15) : int(w * 0.40)], 65))
        right_med = float(np.percentile(col_med[int(w * 0.60) : int(w * 0.85)], 65))
        center_band = col_med[int(w * 0.42) : int(w * 0.58)]
        center_min = float(np.min(center_band)) if center_band.size else 255.0
        gutter_drop = min(left_med, right_med) - center_min
        if gutter_drop >= 14.0 or (orig_aspect >= 1.32 and gutter_drop >= 8.0):
            is_bifolium = True

    framing_mode = "full_bleed"
    leaf_mask = np.full((h, w), 255, dtype=np.uint8)
    secondary_framing: list[str] = []

    if border_blue_frac >= 0.12:
        framing_mode = "cudl_blue_mat"
        secondary_framing.append("blue_mat")
        raw_leaf = (~blue_px).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        raw_leaf = cv2.morphologyEx(raw_leaf, cv2.MORPH_OPEN, k)
        raw_leaf = _fill_mask_holes(_largest_component_mask(raw_leaf))
        if np.mean(raw_leaf > 0) >= 0.12:
            leaf_mask = raw_leaf
    elif (top_bar_dark >= 0.45 and side_bright >= 0.45 and side_neutral >= 0.40 and grid_score >= 2.8) or (
        grid_score >= 4.5 and side_bright >= 0.55 and side_neutral >= 0.55 and interior_b_p50 > border_b_p50 + 3.0
    ):
        framing_mode = "jts_grid"
        secondary_framing.append("jts_grid")
        # Exclude top dark bar and neutral bright grid border
        non_grid = np.ones((h, w), dtype=bool)
        if top_bar_dark >= 0.35:
            non_grid[: max(top_bar_h + 4, int(h * 0.075)), :] = False
        # Leaf is warmer or darker than neutral graph paper
        grid_px = (gray > 180) & (chroma < 7.5) & (np.abs(lab_b - border_b_p50) < 4.0)
        cand = (non_grid & (~grid_px)).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, k)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k)
        cand = _fill_mask_holes(_largest_component_mask(cand))
        if np.mean(cand > 0) >= 0.15:
            leaf_mask = cand
        else:
            leaf_mask = non_grid.astype(np.uint8) * 255
    elif border_dark_frac >= 0.16 and (interior_p50 - border_p50) >= 18.0:
        framing_mode = "dark_cradle"
        secondary_framing.append("dark_cradle")
        thresh = int(np.clip(min(92.0, max(38.0, 0.45 * border_p50 + 0.55 * min(interior_p50, 150.0) - 18.0)), 32, 95))
        raw_leaf = (gray >= thresh).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        raw_leaf = cv2.morphologyEx(raw_leaf, cv2.MORPH_CLOSE, k)
        raw_leaf = cv2.morphologyEx(raw_leaf, cv2.MORPH_OPEN, k)
        raw_leaf = _fill_mask_holes(_largest_component_mask(raw_leaf))
        if np.mean(raw_leaf > 0) >= 0.12:
            leaf_mask = raw_leaf
    elif border_white_frac >= 0.28 and (
        (border_l_p50 - interior_l_p50) >= 5.5 or (interior_b_p50 - border_b_p50) >= 4.5
    ):
        framing_mode = "white_studio"
        secondary_framing.append("white_studio")
        white_bg = (gray > 232) & (chroma < 6.5)
        raw_leaf = (~white_bg).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        raw_leaf = cv2.morphologyEx(raw_leaf, cv2.MORPH_CLOSE, k)
        raw_leaf = cv2.morphologyEx(raw_leaf, cv2.MORPH_OPEN, k)
        raw_leaf = _fill_mask_holes(_largest_component_mask(raw_leaf))
        if np.mean(raw_leaf > 0) >= 0.12:
            leaf_mask = raw_leaf

    if is_bifolium:
        secondary_framing.append("bifolium")
        if framing_mode in {"full_bleed", "white_studio"} or (
            framing_mode == "dark_cradle" and border_dark_frac < 0.28
        ):
            framing_mode = "bifolium_spread"

    fill_ratio, edge_roughness, norm_poly = _compute_leaf_contour_stats(leaf_mask)
    return {
        "framing_mode": framing_mode,
        "secondary_framing": sorted(set(secondary_framing)),
        "leaf_mask": leaf_mask,
        "leaf_fill_ratio": fill_ratio,
        "edge_roughness": edge_roughness,
        "norm_contour": norm_poly,
    }


def _build_pure_substrate_mask(
    gray: np.ndarray,
    lab_a: np.ndarray,
    leaf_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Separate foreground ink strokes from pure physical substrate inside the leaf.

    Returns:
      - interior_leaf: bool mask (slightly eroded from leaf edges to ignore edge shadows)
      - ink_mask: bool mask of detected dark/rubricated ink strokes
      - pure_substrate: bool mask of clean, ink-free substrate pixels
      - substrate_gray: float32 continuous image with ink pixels replaced by local closed background
      - crease_gray: float32 image with compact text strokes replaced, preserving elongated fold creases
      - ink_area_frac: fraction of interior leaf covered by ink
    """
    h, w = gray.shape[:2]
    erode_px = max(3, min(14, min(h, w) // 55))
    ek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    interior_u8 = cv2.erode(leaf_mask, ek)
    if np.mean(interior_u8 > 0) < 0.08:
        interior_u8 = leaf_mask
    interior_leaf = interior_u8 > 0

    # Morphological closing bridges dark ink strokes while preserving paper illumination/stains
    close_k = max(9, min(21, (min(h, w) // 48) | 1))
    ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    bg_close = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, ck)
    ink_diff = bg_close.astype(np.float32) - gray.astype(np.float32)

    vals = ink_diff[interior_leaf]
    if vals.size >= 64:
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) + 1e-4
        # Robust threshold above paper grain noise
        thresh_diff = max(13.0, min(32.0, med + 3.4 * 1.4826 * mad))
    else:
        thresh_diff = 16.0

    # Also catch thick/dense dark ink blocks via local adaptive mean
    sigma_loc = max(5.0, min(14.0, float(min(h, w)) / 48.0))
    gray_f = gray.astype(np.float32)
    local_mean = _fast_gaussian_blur(gray_f, sigma_loc)
    local_sq = _fast_gaussian_blur(gray_f * gray_f, sigma_loc)
    local_std = np.sqrt(np.maximum(0.0, local_sq - local_mean * local_mean))
    adaptive_ink = gray_f < (local_mean - np.maximum(14.0, 0.35 * local_std + 8.0))

    # Rubrication / red ink strokes (high local a* shift + modest darkening)
    leaf_a_p50 = float(np.median(lab_a[interior_leaf])) if np.any(interior_leaf) else 0.0
    rubric_ink = (lab_a > leaf_a_p50 + 16.0) & (ink_diff > 6.0)

    raw_ink = interior_leaf & ((ink_diff >= thresh_diff) | adaptive_ink | rubric_ink)
    ink_area_frac = float(np.mean(raw_ink[interior_leaf])) if np.any(interior_leaf) else 0.0

    # Dilate ink mask slightly to remove anti-aliasing stroke halos
    dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ink_dilated = (cv2.dilate(raw_ink.astype(np.uint8) * 255, dk) > 0) & interior_leaf

    pure_substrate = interior_leaf & (~ink_dilated)
    # Safety fallback if an image is extreme low-contrast or mostly black
    if np.sum(pure_substrate) < max(64, int(0.05 * np.sum(interior_leaf))):
        leaf_grays = gray[interior_leaf]
        if leaf_grays.size:
            p60 = float(np.percentile(leaf_grays, 60))
            pure_substrate = interior_leaf & (gray >= p60)
        else:
            pure_substrate = np.ones((h, w), dtype=bool)

    # Continuous ink-free substrate image: keep untouched pure pixels, fill ink strokes with local closed bg
    substrate_gray = np.where(ink_dilated, bg_close, gray).astype(np.float32)

    # Preserve elongated fold-crease troughs (even slightly bowed or moderate-contrast) when building `crease_gray`:
    # only mask compact, high-contrast ink strokes (`ink_diff >= 26` or rubrication), never soft fold shadows or long lines!
    strong_ink = interior_leaf & ((ink_diff >= max(26.0, thresh_diff * 1.35)) | rubric_ink)
    text_only_mask = np.zeros((h, w), dtype=bool)
    num_lbl, lbl_img, stats, _ = cv2.connectedComponentsWithStats(strong_ink.astype(np.uint8) * 255, connectivity=8)
    ys_i, xs_i = np.where(interior_leaf)
    leaf_w = max(32, int(xs_i.max() - xs_i.min()) + 1) if xs_i.size else w
    leaf_h = max(32, int(ys_i.max() - ys_i.min()) + 1) if ys_i.size else h
    keep_text_ids: list[int] = []
    for lid in range(1, num_lbl):
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        is_long_horiz = (bw >= 0.14 * leaf_w) and (bw / float(max(1, bh)) >= 4.5)
        is_long_vert = (bh >= 0.14 * leaf_h) and (bh / float(max(1, bw)) >= 4.5)
        if not (is_long_horiz or is_long_vert):
            keep_text_ids.append(lid)
    if keep_text_ids:
        lut = np.zeros(num_lbl, dtype=bool)
        lut[keep_text_ids] = True
        text_only_mask = lut[lbl_img]
        text_only_mask = (cv2.dilate(text_only_mask.astype(np.uint8) * 255, dk) > 0) & interior_leaf
    crease_gray = np.where(text_only_mask, bg_close, gray).astype(np.float32)

    return interior_leaf, raw_ink, pure_substrate, substrate_gray, crease_gray, round(ink_area_frac, 4)


def _compute_laid_line_score(substrate_gray: np.ndarray, interior_leaf: np.ndarray) -> float:
    """Detect European/Oriental laid-paper wire lines via 1D FFT spectral peak ratio."""
    ys, xs = np.where(interior_leaf)
    if ys.size < 400:
        return 0.0
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    # Inset 10% inside bounding box to stay cleanly inside the leaf
    dy = max(0, int((y1 - y0) * 0.10))
    dx = max(0, int((x1 - x0) * 0.10))
    crop = substrate_gray[y0 + dy : y1 - dy, x0 + dx : x1 - dx]
    ch, cw = crop.shape[:2]
    if ch < 64 or cw < 64:
        return 0.0

    def _axis_peak_ratio(prof: np.ndarray) -> float:
        n = len(prof)
        if n < 64:
            return 0.0
        # Remove low-frequency illumination/text-line envelope (wavelength > 15px)
        low = cv2.GaussianBlur(prof.reshape(1, -1).astype(np.float32), (15, 1), 0).ravel()
        hp = prof - low
        win = np.hanning(n).astype(np.float32)
        spec = np.abs(np.fft.rfft(hp * win))
        freqs = np.fft.rfftfreq(n, d=1.0)
        # Laid wire-line pitch at <=1024px scale is typically 2.4..10.5 px (strictly below text-line pitch!)
        band = (freqs >= 1.0 / 10.5) & (freqs <= 1.0 / 2.4)
        if np.sum(band) < 6:
            return 0.0
        sub = spec[band]
        med = float(np.median(sub))
        if med <= 1e-6:
            return 0.0
        # Require a physically meaningful minimum oscillation amplitude so flat noise doesn't spike
        if float(np.std(hp)) < 0.35:
            return 1.0
        return float(np.max(sub) / med)

    prof_y = np.mean(crop, axis=1)  # horizontal wire lines vary along y
    prof_x = np.mean(crop, axis=0)  # vertical wire lines vary along x
    return round(max(_axis_peak_ratio(prof_y), _axis_peak_ratio(prof_x)), 3)


def _detect_fold_creases(
    substrate_gray: np.ndarray,
    interior_leaf: np.ndarray,
) -> tuple[float, int]:
    """Detect elongated horizontal/vertical fold creases and binding gutters on ink-free substrate."""
    h, w = substrate_gray.shape[:2]
    if min(h, w) < 96 or np.sum(interior_leaf) < 400:
        return 0.0, 0

    # Erode leaf mask further (6% inset) so outer leaf edges never register as creases
    inset = max(6, min(28, int(min(h, w) * 0.055)))
    ik = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inset + 1, 2 * inset + 1))
    core_mask = cv2.erode(interior_leaf.astype(np.uint8) * 255, ik) > 0
    if np.sum(core_mask) < 400:
        return 0.0, 0

    # Horizontal fold creases: sharp vertical trough/ridge smoothed strongly along X
    by_fine = cv2.GaussianBlur(substrate_gray, (1, 5), 1.4)
    by_broad = cv2.GaussianBlur(substrate_gray, (1, 25), 6.5)
    h_ridge = cv2.GaussianBlur(by_broad - by_fine, (37, 1), 11.0)

    # Vertical fold creases / gutters: sharp horizontal trough/ridge smoothed strongly along Y
    bx_fine = cv2.GaussianBlur(substrate_gray, (5, 1), 1.4)
    bx_broad = cv2.GaussianBlur(substrate_gray, (25, 1), 6.5)
    v_ridge = cv2.GaussianBlur(bx_broad - bx_fine, (1, 37), 11.0)

    ys, xs = np.where(core_mask)
    leaf_h = max(32, int(ys.max() - ys.min()) + 1)
    leaf_w = max(32, int(xs.max() - xs.min()) + 1)

    total_creases = 0
    strength_terms: list[float] = []

    for orient, ridge, span_len in (("h", h_ridge, leaf_w), ("v", v_ridge, leaf_h)):
        vals = ridge[core_mask]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) + 1e-4
        # Dark trough (positive broad-fine) above robust floor (ignores faint ruling/text shading)
        thr = max(5.8, med + 3.6 * 1.4826 * mad)
        bw = ((ridge >= thr) & core_mask).astype(np.uint8) * 255
        if np.sum(bw > 0) < 24:
            continue
        # Directional morphological closing bridges small ink/jitter breaks along gently bowed creases
        if orient == "h":
            ck_dir = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
        else:
            ck_dir = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 25))
        bw_conn = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, ck_dir)

        min_len = max(36, int(span_len * 0.24))
        num_c, lbl_c, stats_c, _ = cv2.connectedComponentsWithStats(bw_conn, connectivity=8)
        coords: list[tuple[float, float, float]] = []
        for cid in range(1, num_c):
            cx = int(stats_c[cid, cv2.CC_STAT_LEFT])
            cy = int(stats_c[cid, cv2.CC_STAT_TOP])
            cw = int(stats_c[cid, cv2.CC_STAT_WIDTH])
            ch = int(stats_c[cid, cv2.CC_STAT_HEIGHT])
            if orient == "h":
                if cw < min_len or (cw / float(max(1, ch))) < 4.5:
                    continue
                pos = cy + 0.5 * ch
                length = float(cw)
            else:
                if ch < min_len or (ch / float(max(1, cw))) < 4.5:
                    continue
                pos = cx + 0.5 * cw
                length = float(ch)
            comp_vals = ridge[lbl_c == cid]
            peak_c = float(np.percentile(comp_vals, 90)) if comp_vals.size else thr
            coords.append((pos, length, peak_c))

        if not coords:
            continue
        coords.sort(key=lambda t: t[0])
        clusters: list[tuple[float, float, float]] = []
        merge_tol = max(14.0, (leaf_h if orient == "h" else leaf_w) * 0.035)
        for pos, ln, pk in coords:
            if not clusters or abs(pos - clusters[-1][0]) > merge_tol:
                clusters.append((pos, ln, pk))
            else:
                prev_pos, prev_ln, prev_pk = clusters[-1]
                clusters[-1] = (0.5 * (prev_pos + pos), max(prev_ln, ln), max(prev_pk, pk))
        total_creases += len(clusters)
        for _, ln, pk in clusters:
            cov = min(1.0, ln / float(max(1, span_len)))
            strength_terms.append(cov * min(1.0, pk / 12.0))

    crease_score = float(np.clip(sum(strength_terms) * 0.65, 0.0, 1.0)) if strength_terms else 0.0
    return round(crease_score, 4), int(total_creases)


def _detect_water_stains(
    substrate_gray: np.ndarray,
    lab_b: np.ndarray,
    interior_leaf: np.ndarray,
) -> float:
    """Detect localized water stains with curved dark tidemark rims and interior darkening."""
    h, w = substrate_gray.shape[:2]
    if min(h, w) < 64 or np.sum(interior_leaf) < 400:
        return 0.0

    # Smooth out fine grain & creases while preserving water stain pools and rims
    g5 = _fast_gaussian_blur(substrate_gray, 4.5)
    g40 = _fast_gaussian_blur(substrate_gray, 38.0)

    # Detrend linear studio lighting gradient so gentle illumination falloff doesn't mimic a stain
    ys_i, xs_i = np.where(interior_leaf)
    step = max(1, ys_i.size // 3000)
    y_span = max(1.0, float(ys_i.max() - ys_i.min()))
    x_span = max(1.0, float(xs_i.max() - xs_i.min()))
    xn = (xs_i[::step].astype(np.float64) - float(xs_i.min())) / x_span - 0.5
    yn = (ys_i[::step].astype(np.float64) - float(ys_i.min())) / y_span - 0.5
    A = np.column_stack([np.ones_like(xn), xn, yn])
    coef, _, _, _ = np.linalg.lstsq(A, g5[ys_i[::step], xs_i[::step]].astype(np.float64), rcond=None)
    yy_g, xx_g = np.mgrid[0:h, 0:w].astype(np.float32)
    plane = (
        float(coef[0])
        + float(coef[1]) * ((xx_g - float(xs_i.min())) / x_span - 0.5)
        + float(coef[2]) * ((yy_g - float(ys_i.min())) / y_span - 0.5)
    )
    g5_det = g5 - plane + float(coef[0])

    vals = g5_det[interior_leaf]
    p80 = float(np.percentile(vals, 80))
    p20 = float(np.percentile(vals, 20))
    leaf_b_p50 = float(np.median(lab_b[interior_leaf]))

    # Localized darkened zone relative to clean bright regions of the detrended leaf
    dark_drop = np.clip(p80 - g5_det, 0.0, 255.0)
    # Also check mid-coarse dark-rim ring response (high gradient right around darkened zones)
    gx = cv2.Sobel(g5_det, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g5_det, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)

    # Erode leaf mask so border vignette/edge doesn't masquerade as a water stain rim
    ek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    core = cv2.erode(interior_leaf.astype(np.uint8) * 255, ek) > 0
    if np.sum(core) < 256:
        core = interior_leaf

    stain_mask = core & (dark_drop >= 18.0) & (g40 - g5 >= -5.0)
    stain_frac = float(np.mean(stain_mask[core]))
    if stain_frac < 0.015 or stain_frac > 0.72:
        # Also check for crisp dark tidemark rings even if interior drop is subtle
        ring_drop = np.clip(g40 - g5, 0.0, 255.0)
        ring_mask = core & (ring_drop >= 12.0) & (grad_mag >= 6.0)
        ring_frac = float(np.mean(ring_mask[core]))
        if ring_frac < 0.01:
            return 0.0
        rim_strength = float(np.percentile(grad_mag[ring_mask], 85)) if np.any(ring_mask) else 0.0
        return round(float(np.clip(ring_frac * 4.5 * min(1.4, rim_strength / 10.0), 0.0, 1.0)), 4)

    # Measure crispness of the stain boundary (tidemark rim) + warm chromatic shift
    dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    s_u8 = stain_mask.astype(np.uint8) * 255
    rim = ((cv2.dilate(s_u8, dk) - cv2.erode(s_u8, dk)) > 0) & core
    base_grad = float(np.median(grad_mag[core])) + 0.6
    rim_grad = float(np.percentile(grad_mag[rim], 80)) if np.any(rim) else 0.0
    rim_ratio = max(0.0, rim_grad / base_grad - 1.2)

    # Warm-brown b* tint shift inside stained zone vs clean zone
    clean_zone = core & (~stain_mask)
    if np.any(clean_zone):
        b_shift = max(0.0, float(np.median(lab_b[stain_mask]) - np.median(lab_b[clean_zone])))
    else:
        b_shift = max(0.0, float(np.median(lab_b[stain_mask]) - leaf_b_p50))

    depth = max(0.0, (p80 - p20) / 48.0)
    area_factor = min(1.0, stain_frac / 0.16)
    score = area_factor * (
        0.48 * min(1.2, rim_ratio / 2.6)
        + 0.30 * min(1.2, depth)
        + 0.22 * min(1.2, b_shift / 7.5)
    )
    return round(float(np.clip(score, 0.0, 1.0)), 4)


def _detect_foxing(
    gray: np.ndarray,
    lab_a: np.ndarray,
    lab_b: np.ndarray,
    interior_leaf: np.ndarray,
    raw_ink: np.ndarray,
) -> tuple[float, float, int]:
    """Detect small warm-brown foxing specks and measure their density & spatial clustering."""
    h, w = gray.shape[:2]
    leaf_area = int(np.sum(interior_leaf))
    if min(h, w) < 64 or leaf_area < 400:
        return 0.0, 0.0, 0

    g_med = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=1.0)
    g_bg = _fast_gaussian_blur(gray.astype(np.float32), 10.0)
    local_dark = g_bg - g_med

    pure = interior_leaf & (~raw_ink)
    ref_mask = pure if np.sum(pure) >= 128 else interior_leaf
    base_a = float(np.median(lab_a[ref_mask]))
    base_b = float(np.median(lab_b[ref_mask]))

    # Warm-brown/rust small localized spots (excluding pitch-black carbon/iron-gall strokes & minor grain)
    warm_mask = (lab_b > base_b + 4.5) & (lab_a > base_a + 1.8) & (gray > 55)
    cand = (interior_leaf & warm_mask & (local_dark >= 10.0) & (local_dark <= 68.0)).astype(np.uint8) * 255

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cand, connectivity=8)
    spot_pixels = 0
    spot_centers: list[tuple[float, float]] = []

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 4 or area > 280:
            continue
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        aspect = max(bw, bh) / float(max(1, min(bw, bh)))
        if aspect > 2.8:
            continue
        fill = area / float(max(1, bw * bh))
        if fill < 0.32:
            continue
        spot_pixels += area
        spot_centers.append((float(centroids[lbl][0]), float(centroids[lbl][1])))

    spot_count = len(spot_centers)
    density = float(spot_pixels) / float(max(1, leaf_area))

    # Spatial dispersion index (Variance-to-Mean Ratio on 8x8 grid over leaf bbox)
    clustering = 0.0
    if spot_count >= 5:
        ys, xs = np.where(interior_leaf)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        grid = np.zeros((8, 8), dtype=np.float32)
        for cx, cy in spot_centers:
            gx = min(7, max(0, int((cx - x0) / max(1.0, float(x1 - x0)) * 8)))
            gy = min(7, max(0, int((cy - y0) / max(1.0, float(y1 - y0)) * 8)))
            grid[gy, gx] += 1.0
        mean_c = float(np.mean(grid))
        if mean_c > 1e-5:
            clustering = float(np.var(grid) / mean_c)

    return round(density, 5), round(clustering, 3), int(spot_count)


def _detect_bleedthrough(
    gray: np.ndarray,
    substrate_gray: np.ndarray,
    pure_substrate: np.ndarray,
) -> float:
    """Estimate faint mid-contrast ghost-ink / verso bleedthrough energy in pure substrate."""
    if np.sum(pure_substrate) < 256:
        return 0.0
    g_broad = _fast_gaussian_blur(substrate_gray, 14.0)
    g_fine = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=1.2)
    ghost = g_broad - g_fine
    # Ghost ink sits in a faint-to-moderate mid-frequency dark band (6..26 gray levels)
    ghost_px = pure_substrate & (ghost >= 6.5) & (ghost <= 28.0)
    # Exclude smooth broad stains by checking local high-pass response
    g_mid = _fast_gaussian_blur(substrate_gray, 5.5)
    local_stroke = (g_mid - g_fine) >= 3.2
    bleed_px = ghost_px & local_stroke
    frac = float(np.mean(bleed_px[pure_substrate]))
    return round(float(np.clip(frac * 5.5, 0.0, 1.0)), 4)


def classify_substrate_material(
    metrics: dict[str, Any],
    *,
    script_hint: str | None = None,
) -> tuple[str, list[str]]:
    """Classify a document into an empirical substrate material archetype + secondary defect tags."""
    l_p50 = float(metrics.get("lab_l_p50", 75.0))
    b_p50 = float(metrics.get("lab_b_p50", 8.0))
    b_iqr = float(metrics.get("lab_b_iqr", 2.0))
    chroma_p50 = float(metrics.get("chroma_p50", 8.0))
    aspect = float(metrics.get("aspect_ratio", 0.75))
    framing = str(metrics.get("framing_mode", "full_bleed"))
    laid = float(metrics.get("laid_line_score", 0.0))
    aniso = float(metrics.get("fiber_anisotropy", 0.0))
    hf_grain = float(metrics.get("hf_grain_log_lap", 4.0))
    coarse_std = float(metrics.get("mottling_scales", {}).get("coarse_std", 4.0))
    crease_score = float(metrics.get("crease_score", 0.0))
    crease_count = int(metrics.get("crease_count", 0))
    water_stain = float(metrics.get("water_stain_score", 0.0))
    foxing_density = float(metrics.get("foxing_density", 0.0))
    foxing_spots = int(metrics.get("foxing_spot_count", 0))
    foxing_clust = float(metrics.get("foxing_clustering", 0.0))
    bleed = float(metrics.get("bleedthrough_score", 0.0))
    rough = float(metrics.get("edge_roughness", 0.0))
    vignette = float(metrics.get("edge_vignette_drop", 0.0))

    # Secondary defect & physical feature tags
    tags: list[str] = list(metrics.get("secondary_framing") or [])
    if crease_count >= 1 and crease_score >= 0.28:
        tags.append("creased")
    if water_stain >= 0.36:
        tags.append("water_stained")
    if foxing_density >= 0.0025 or foxing_spots >= 18:
        tags.append("foxed")
    if rough >= 0.14:
        tags.append("torn_fragment")
    if bleed >= 0.18:
        tags.append("bleedthrough")
    if laid >= 6.5:
        tags.append("laid_lines")
    if abs(aniso) >= 0.24:
        tags.append("fibrous")
    if vignette >= 7.0:
        tags.append("heavy_vignette")

    # Primary empirical substrate material classification
    if chroma_p50 < 2.2 and abs(b_p50) < 2.5 and b_iqr < 1.8:
        material = "bw_microfilm_scan"
    elif (aspect >= 1.85 and framing != "bifolium_spread" and b_p50 >= 9.0) or (
        script_hint == "sanskrit_devanagari" and aspect >= 1.60
    ):
        material = "pothi_ochre_paper"
    elif (
        (abs(aniso) >= 0.28 and laid < 7.0 and b_p50 >= 8.5 and l_p50 <= 80.0)
        or (aniso >= 0.35 and hf_grain >= 4.0)
        or (script_hint == "greek_papyrus" and abs(aniso) >= 0.14 and b_p50 >= 9.0)
    ):
        material = "papyrus_fibrous"
    elif l_p50 < 66.0 and b_p50 >= 10.0 and water_stain < 0.55:
        material = "dark_aged_parchment"
    elif water_stain >= 0.46:
        material = "water_stained_rag"
    elif (crease_count >= 2 and crease_score >= 0.34) or (
        crease_count >= 1 and rough >= 0.16 and crease_score >= 0.24
    ):
        material = "folded_genizah_rag"
    elif foxing_density >= 0.0038 or (foxing_spots >= 24 and foxing_clust >= 1.5):
        material = "foxed_parchment"
    elif laid >= 6.5 or (l_p50 >= 78.0 and b_p50 <= 12.5 and coarse_std < 7.5):
        material = "laid_rag_paper"
    else:
        material = "smooth_vellum"

    return material, sorted(set(tags))


def analyze_document_substrate(
    image_or_path: Path | np.ndarray,
    *,
    max_side: int = 1024,
    script_hint: str | None = None,
    return_masks: bool = False,
) -> dict[str, Any] | None:
    """Extract ink-masked physical substrate features, framing, and defect scores from a manuscript image."""
    if isinstance(image_or_path, np.ndarray):
        bgr_full = image_or_path
        if bgr_full.ndim == 2:
            bgr_full = cv2.cvtColor(bgr_full, cv2.COLOR_GRAY2BGR)
    else:
        bgr_full = _read_bgr_unicode(Path(image_or_path))
    if bgr_full is None or bgr_full.size == 0:
        return None

    orig_h, orig_w = bgr_full.shape[:2]
    if min(orig_h, orig_w) < 32:
        return None
    orig_aspect = float(orig_w) / float(max(1, orig_h))

    if max(orig_h, orig_w) > max_side:
        scale = float(max_side) / float(max(orig_h, orig_w))
        bgr = cv2.resize(
            bgr_full,
            (max(32, int(round(orig_w * scale))), max(32, int(round(orig_h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        bgr = bgr_full

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_l = lab_u8[:, :, 0] * (100.0 / 255.0)
    lab_a = lab_u8[:, :, 1] - 128.0
    lab_b = lab_u8[:, :, 2] - 128.0

    framing_info = _detect_framing_and_leaf(bgr, gray, lab_l, lab_a, lab_b, orig_aspect)
    leaf_mask = framing_info["leaf_mask"]

    interior_leaf, raw_ink, pure_substrate, substrate_gray, crease_gray, ink_area_frac = _build_pure_substrate_mask(
        gray, lab_a, leaf_mask
    )

    # Pure-substrate CIE L*a*b* statistics
    l_vals = lab_l[pure_substrate]
    a_vals = lab_a[pure_substrate]
    b_vals = lab_b[pure_substrate]
    l_p25, l_p50, l_p75 = [float(x) for x in np.percentile(l_vals, [25, 50, 75])]
    a_p50 = float(np.median(a_vals))
    b_p25, b_p50, b_p75 = [float(x) for x in np.percentile(b_vals, [25, 50, 75])]
    chroma_p50 = float(np.median(np.hypot(a_vals, b_vals)))

    # Illumination gradient (2D linear plane fit on L* over pure substrate)
    ys_p, xs_p = np.where(pure_substrate)
    if ys_p.size >= 64:
        # Deterministic subsample up to 4000 pixels for fast least-squares plane fit
        step = max(1, ys_p.size // 4000)
        ys_s = ys_p[::step].astype(np.float64)
        xs_s = xs_p[::step].astype(np.float64)
        ls_s = lab_l[ys_p[::step], xs_p[::step]].astype(np.float64)
        y_span = max(1.0, float(ys_p.max() - ys_p.min()))
        x_span = max(1.0, float(xs_p.max() - xs_p.min()))
        xn = (xs_s - float(xs_p.min())) / x_span - 0.5
        yn = (ys_s - float(ys_p.min())) / y_span - 0.5
        A = np.column_stack([np.ones_like(xn), xn, yn])
        coef, _, _, _ = np.linalg.lstsq(A, ls_s, rcond=None)
        illum_grad_strength = float(math.hypot(float(coef[1]), float(coef[2])))
    else:
        illum_grad_strength = 0.0

    # Border darkening / edge vignette drop inside the leaf
    dist_leaf = cv2.distanceTransform(leaf_mask, cv2.DIST_L2, 3)
    max_d = float(np.max(dist_leaf))
    if max_d >= 12.0:
        core_v = pure_substrate & (dist_leaf >= 0.45 * max_d)
        rim_v = pure_substrate & (dist_leaf >= 0.08 * max_d) & (dist_leaf <= 0.30 * max_d)
        if np.sum(core_v) >= 32 and np.sum(rim_v) >= 32:
            edge_vignette_drop = max(0.0, float(np.median(lab_l[core_v]) - np.median(lab_l[rim_v])))
        else:
            edge_vignette_drop = 0.0
    else:
        edge_vignette_drop = 0.0

    # Erode pure_substrate by 1px so 3x3 Sobel/Laplacian never touch ink boundary pixels
    k3 = np.ones((3, 3), dtype=np.uint8)
    pure_eroded = cv2.erode(pure_substrate.astype(np.uint8) * 255, k3) > 0
    if np.sum(pure_eroded) < 64:
        pure_eroded = pure_substrate

    # Laid-paper 1D FFT score
    laid_line_score = _compute_laid_line_score(substrate_gray, interior_leaf)

    # Fiber anisotropy: >0 horizontal striations (strong vertical derivative gy), ~0 isotropic
    gx = cv2.Sobel(substrate_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(substrate_gray, cv2.CV_32F, 0, 1, ksize=3)
    e_horiz = float(np.mean((gy[pure_eroded]) ** 2))
    e_vert = float(np.mean((gx[pure_eroded]) ** 2))
    fiber_anisotropy = float(math.log((e_horiz + 1e-4) / (e_vert + 1e-4)))

    # Ink-free high-frequency paper/scanner grain (log Laplacian variance on untouched pure pixels)
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=3)
    hf_grain_log_lap = float(math.log1p(max(0.0, float(np.var(lap[pure_eroded])))))

    # Multi-scale mottling breakdown on continuous ink-free substrate
    g3 = cv2.GaussianBlur(substrate_gray, (0, 0), sigmaX=3.0)
    g16 = _fast_gaussian_blur(substrate_gray, 16.0)
    g64 = _fast_gaussian_blur(substrate_gray, 64.0)
    fine_std = float(np.std((substrate_gray - g3)[pure_eroded]))
    mid_std = float(np.std((g3 - g16)[pure_eroded]))
    coarse_std = float(np.std((g16 - g64)[pure_eroded]))

    # Tile-to-tile non-uniformity (6x6 grid across leaf bounding box)
    ys_l, xs_l = np.where(interior_leaf)
    tile_stds: list[float] = []
    if ys_l.size >= 128:
        ly0, ly1 = int(ys_l.min()), int(ys_l.max()) + 1
        lx0, lx1 = int(xs_l.min()), int(xs_l.max()) + 1
        grid_n = 6 if min(ly1 - ly0, lx1 - lx0) >= 120 else 3
        for r in range(grid_n):
            ty0 = ly0 + (r * (ly1 - ly0)) // grid_n
            ty1 = ly0 + ((r + 1) * (ly1 - ly0)) // grid_n
            for c in range(grid_n):
                tx0 = lx0 + (c * (lx1 - lx0)) // grid_n
                tx1 = lx0 + ((c + 1) * (lx1 - lx0)) // grid_n
                tm = pure_substrate[ty0:ty1, tx0:tx1]
                if tm.size >= 16 and float(np.mean(tm)) >= 0.25:
                    tile_stds.append(float(np.std(gray[ty0:ty1, tx0:tx1][tm])))
    if len(tile_stds) >= 3 and float(np.mean(tile_stds)) > 1e-4:
        local_patch_cv = float(np.std(tile_stds) / np.mean(tile_stds))
    else:
        local_patch_cv = 0.0

    # Physical defect detectors
    crease_score, crease_count = _detect_fold_creases(crease_gray, interior_leaf)
    water_stain_score = _detect_water_stains(substrate_gray, lab_b, interior_leaf)
    foxing_density, foxing_clustering, foxing_spot_count = _detect_foxing(
        gray, lab_a, lab_b, interior_leaf, raw_ink
    )
    bleedthrough_score = _detect_bleedthrough(gray, substrate_gray, pure_substrate)

    result: dict[str, Any] = {
        "orig_width": int(orig_w),
        "orig_height": int(orig_h),
        "aspect_ratio": round(orig_aspect, 4),
        "framing_mode": framing_info["framing_mode"],
        "secondary_framing": framing_info["secondary_framing"],
        "leaf_fill_ratio": framing_info["leaf_fill_ratio"],
        "edge_roughness": framing_info["edge_roughness"],
        "ink_area_frac": ink_area_frac,
        "lab_l_p50": round(l_p50, 2),
        "lab_l_iqr": round(max(0.0, l_p75 - l_p25), 2),
        "lab_a_p50": round(a_p50, 2),
        "lab_b_p50": round(b_p50, 2),
        "lab_b_iqr": round(max(0.0, b_p75 - b_p25), 2),
        "chroma_p50": round(chroma_p50, 2),
        "illum_grad_strength": round(illum_grad_strength, 2),
        "edge_vignette_drop": round(edge_vignette_drop, 2),
        "laid_line_score": laid_line_score,
        "fiber_anisotropy": round(fiber_anisotropy, 4),
        "hf_grain_log_lap": round(hf_grain_log_lap, 4),
        "mottling_scales": {
            "coarse_std": round(coarse_std, 3),
            "mid_std": round(mid_std, 3),
            "fine_std": round(fine_std, 3),
        },
        "local_patch_cv": round(local_patch_cv, 4),
        "crease_score": crease_score,
        "crease_count": crease_count,
        "water_stain_score": water_stain_score,
        "foxing_density": foxing_density,
        "foxing_clustering": foxing_clustering,
        "foxing_spot_count": foxing_spot_count,
        "bleedthrough_score": bleedthrough_score,
    }

    material, tags = classify_substrate_material(result, script_hint=script_hint)
    result["material"] = material
    result["defect_tags"] = tags

    if return_masks:
        result["_masks"] = {
            "bgr_scaled": bgr,
            "interior_leaf": interior_leaf,
            "raw_ink": raw_ink,
            "pure_substrate": pure_substrate,
            "norm_contour": framing_info["norm_contour"],
        }
    elif framing_info["norm_contour"] is not None:
        result["_norm_contour"] = framing_info["norm_contour"]

    return result


# ---------------------------------------------------------------------------
# Corpus & Script Auto-Discovery
# ---------------------------------------------------------------------------


def _infer_script_and_tradition(name: str) -> tuple[str, str]:
    """Map a corpus/pack/scan directory name to (script_key, tradition_label)."""
    low = name.lower()
    if any(k in low for k in ("genizah", "pgp_")):
        return "hebrew_genizah", "Cairo Genizah Documentary"
    if "hebrew" in low or "biblia" in low:
        return "hebrew_codex", "Medieval Hebrew Codex"
    if "persian" in low or "nastaliq" in low:
        return "persian_nastaliq", "Persian Nasta'liq Codex"
    if "arabic" in low or "maghrebi" in low or "wellcome_ms_arabic" in low or "dent_ar_" in low or "wellcome_sample" in low:
        if "maghrebi" in low:
            return "arabic_maghrebi", "Maghrebi Arabic"
        if "doc" in low or "charter" in low:
            return "arabic_documentary", "Arabic Documentary"
        return "arabic_naskh", "Arabic Naskh Codex"
    if "syriac" in low or "alqosh" in low or "stmarks" in low:
        return "syriac", "Syriac Serto/Estrangelo"
    if "papyr" in low or "helldate" in low or "icdar2023" in low:
        return "greek_papyrus", "Greek Literary/Documentary Papyrus"
    if "greek" in low or "grk" in low or "barocci" in low or "palatine" in low or "stavronikita" in low or "eparchos" in low or "vaticanus" in low or "bnf1360" in low:
        return "greek_byzantine", "Byzantine & Uncial Greek"
    if "kanzlei" in low or "ratsbuch" in low or "icfhr2016" in low or "bbaw" in low:
        return "german_kanzlei", "Early Modern German Kanzlei"
    if "kurrent" in low or "dresden" in low:
        return "german_kurrent", "18th-19th c. German Kurrent"
    if any(k in low for k in ("gwalther", "bullinger", "episearch", "cremma", "early_modern", "modern_cursive", "sloane")):
        return "european_early_modern", "Early Modern European"
    if any(k in low for k in ("latin", "dent_lat", "htromance", "bilingual_basel", "transcriboquest", "paris_bible")):
        return "latin_medieval", "Medieval Latin & Romance Codex"
    if "coptic" in low:
        return "coptic", "Coptic Codex"
    if "armenian" in low or "bolorgir" in low:
        return "armenian", "Armenian Bolorgir Codex"
    if "ethiopic" in low or "geez" in low:
        return "ethiopic", "Ethiopic Ge'ez Codex"
    if "sanskrit" in low or "devanagari" in low or "egangotri" in low:
        return "sanskrit_devanagari", "Sanskrit Devanagari Pothi"
    if "slavonic" in low or "cyrillic" in low:
        return "slavonic_cyrillic", "Church Slavonic Cyrillic"
    return "other_archival", "Other Archival"


def _is_valid_survey_image_path(path: Path) -> bool:
    if not path.is_file() or path.name.startswith("._"):
        return False
    if path.suffix.lower() not in IMG_EXTS:
        return False
    low_name = path.stem.lower()
    if any(tok in low_name for tok in _SKIP_FILENAME_TOKENS):
        return False
    low_parts = {p.lower() for p in path.parts}
    if "lines" in low_parts or "_iiif_cache" in low_parts:
        return False
    return True


def _deterministic_sample(paths: list[Path], limit: int) -> list[Path]:
    paths_sorted = sorted(paths)
    if limit <= 0 or len(paths_sorted) <= limit:
        return paths_sorted
    idxs = np.linspace(0, len(paths_sorted) - 1, num=limit, dtype=int)
    return [paths_sorted[int(i)] for i in idxs]


def discover_survey_corpora(
    *,
    corpora_root: Path = Path("data/corpora_htr"),
    scans_root: Path = Path("data/scans"),
    eval_packs_root: Path = Path("data/eval/packs"),
    max_per_corpus: int = 28,
    exclude_stems: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Auto-discover manuscript page images across HTR corpora, raw scans, and eval packs.

    Each returned item carries:
      `path`, `script`, `tradition`, `corpus_name`, `split` (`train_pool` or `eval_pack`),
      and `harvest_eligible` (strictly False for any eval path or eval-quarantined stem!).
    """
    raw_ex, norm_ex = _build_exclude_lookup(exclude_stems)
    buckets: dict[tuple[str, str, str, str], list[Path]] = defaultdict(list)

    # 1. data/corpora_htr/
    if corpora_root.exists():
        for child in sorted(corpora_root.iterdir()):
            if not child.is_dir() or child.name.startswith("_"):
                continue
            cname = child.name
            if cname in _LINE_CROP_CORPUS_NAMES:
                continue

            if cname == "exotic_scripts_iiif":
                for split_dir in sorted(child.iterdir()):
                    if not split_dir.is_dir():
                        continue
                    sp = "eval_pack" if split_dir.name.lower() in _EVAL_PATH_TOKENS else "train_pool"
                    for script_dir in sorted(split_dir.iterdir()):
                        if not script_dir.is_dir():
                            continue
                        script, trad = _infer_script_and_tradition(script_dir.name)
                        corpus_id = f"exotic_iiif_{split_dir.name}_{script_dir.name}"
                        imgs = [fp for fp in script_dir.rglob("*") if _is_valid_survey_image_path(fp)]
                        if imgs:
                            buckets[(script, trad, corpus_id, sp)].extend(imgs)
                continue

            if cname == "exotic_htr_gt":
                for sub in sorted(child.iterdir()):
                    if not sub.is_dir() or sub.name.startswith("_"):
                        continue
                    script, trad = _infer_script_and_tradition(sub.name)
                    # Only take full-page folders (`pages`, `eval_pages`), never line crops (`lines`, `pagexml`, `test`)
                    for page_sub in ("pages", "eval_pages", "train_pages"):
                        pdir = sub / page_sub
                        if not pdir.is_dir():
                            continue
                        sp = "eval_pack" if "eval" in page_sub else "train_pool"
                        imgs = [fp for fp in pdir.rglob("*") if _is_valid_survey_image_path(fp)]
                        if imgs:
                            buckets[(script, trad, f"exotic_gt_{sub.name}_{page_sub}", sp)].extend(imgs)
                continue

            script, trad = _infer_script_and_tradition(cname)
            imgs = [fp for fp in child.rglob("*") if _is_valid_survey_image_path(fp)]
            if imgs:
                buckets[(script, trad, cname, "train_pool")].extend(imgs)

    # 2. data/scans/ (group single-folio scan dirs into logical collections)
    if scans_root.exists():
        for child in sorted(scans_root.iterdir()):
            if not child.is_dir() or child.name.startswith("_"):
                continue
            cname = child.name
            low = cname.lower()
            if any(k in low for k in ("med_pgp_", "join_pgp_", "pgp_")):
                group = "scans_pgp_genizah"
            elif "wellcome_ms_arabic" in low or "dent_ar_wellcome" in low or "wellcome_sample" in low:
                group = "scans_wellcome_arabic"
            elif "dent_grk_" in low:
                group = "scans_dent_greek"
            elif "dent_lat_" in low or "phase5_bilingual_basel" in low:
                group = "scans_dent_latin"
            else:
                group = f"scans_{cname}"
            script, trad = _infer_script_and_tradition(cname)
            imgs = [fp for fp in child.rglob("*") if _is_valid_survey_image_path(fp)]
            if imgs:
                buckets[(script, trad, group, "train_pool")].extend(imgs)

    # 3. data/eval/packs/ (strictly split="eval_pack", NEVER harvestable!)
    if eval_packs_root.exists():
        for pack in sorted(eval_packs_root.iterdir()):
            if not pack.is_dir() or pack.name.startswith("_"):
                continue
            script, trad = _infer_script_and_tradition(pack.name)
            imgs = [fp for fp in pack.rglob("*") if _is_valid_survey_image_path(fp)]
            if imgs:
                buckets[(script, trad, f"eval_{pack.name}", "eval_pack")].extend(imgs)

    # Sample balanced per-corpus slices deterministically and tag harvest eligibility
    records: list[dict[str, Any]] = []
    for (script, trad, corpus_name, split), img_list in sorted(buckets.items()):
        sampled = _deterministic_sample(img_list, max_per_corpus)
        for fp in sampled:
            in_eval_path = split == "eval_pack" or any(
                tok in {p.lower() for p in fp.parts} for tok in _EVAL_PATH_TOKENS
            )
            stem_quarantined = _is_stem_excluded(fp.stem, raw_ex, norm_ex) or _is_stem_excluded(
                fp.parent.name, raw_ex, norm_ex
            )
            effective_split = "eval_pack" if (in_eval_path or stem_quarantined) else "train_pool"
            records.append(
                {
                    "path": fp,
                    "script": script,
                    "tradition": trad,
                    "corpus_name": corpus_name,
                    "split": effective_split,
                    "harvest_eligible": effective_split == "train_pool",
                }
            )
    return records


def _is_full_page_geometry(orig_w: int, orig_h: int, script: str) -> bool:
    """Reject tiny single-line crops while preserving narrow horizontal pothi manuscripts."""
    if min(orig_w, orig_h) < 220:
        return False
    aspect = max(orig_w, orig_h) / float(max(1, min(orig_w, orig_h)))
    max_allowed = 6.8 if script == "sanskrit_devanagari" else 4.2
    return aspect <= max_allowed


# ---------------------------------------------------------------------------
# Zero-Leakage Real Substrate Swatch & Edge Contour Harvester
# ---------------------------------------------------------------------------


def _extract_clean_swatches_from_image(
    bgr_full: np.ndarray,
    interior_leaf: np.ndarray,
    raw_ink: np.ndarray,
    *,
    swatch_size: int = 256,
    max_swatches: int = 2,
    max_ink_frac: float = 0.005,
) -> list[dict[str, Any]]:
    """Extract clean, ink-free (<0.5% ink) substrate swatches from leaf margins/gutters/blank zones."""
    sh, sw = interior_leaf.shape[:2]
    fh, fw = bgr_full.shape[:2]
    if min(sh, sw) < 96 or min(fh, fw) < 128:
        return []

    # Tile size on the scaled analysis grid corresponding to `swatch_size` (or smaller for narrow pothi leaves)
    scale_x = float(fw) / float(sw)
    scale_y = float(fh) / float(sh)
    tile_s = int(round(swatch_size / max(1.0, min(scale_x, scale_y))))
    tile_s = max(40, min(tile_s, max(44, min(sh, sw) // 3)))
    if tile_s < 36:
        return []

    # Fast O(1) window checks via integral images
    bad_leaf = (~interior_leaf).astype(np.uint8)
    # Dilate raw_ink slightly so swatches stay safely away from ink strokes
    dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    ink_padded = (cv2.dilate(raw_ink.astype(np.uint8) * 255, dk) > 0).astype(np.uint8)

    int_bad = cv2.integral(bad_leaf)
    int_ink = cv2.integral(ink_padded)
    area = float(tile_s * tile_s)

    stride = max(12, tile_s // 4)
    candidates: list[tuple[float, int, int, float]] = []
    for y0 in range(0, sh - tile_s + 1, stride):
        y1 = y0 + tile_s
        for x0 in range(0, sw - tile_s + 1, stride):
            x1 = x0 + tile_s
            bad_sum = int_bad[y1, x1] - int_bad[y0, x1] - int_bad[y1, x0] + int_bad[y0, x0]
            if bad_sum / area > 0.005:
                continue
            ink_sum = int_ink[y1, x1] - int_ink[y0, x1] - int_ink[y1, x0] + int_ink[y0, x0]
            ink_f = float(ink_sum) / area
            if ink_f > max_ink_frac:
                continue
            # Prefer cleaner, slightly more interior swatches
            candidates.append((ink_f, x0, y0, ink_f))

    if not candidates:
        return []
    candidates.sort(key=lambda t: t[0])

    chosen: list[dict[str, Any]] = []
    used_boxes: list[tuple[int, int, int, int]] = []
    for _, x0, y0, coarse_ink_f in candidates:
        if len(chosen) >= max_swatches:
            break
        # Avoid overlapping swatches from the same image
        if any(
            not (x0 + tile_s <= bx0 or x0 >= bx1 or y0 + tile_s <= by0 or y0 >= by1)
            for bx0, by0, bx1, by1 in used_boxes
        ):
            continue

        fx0 = int(round(x0 * scale_x))
        fy0 = int(round(y0 * scale_y))
        fx1 = min(fw, int(round((x0 + tile_s) * scale_x)))
        fy1 = min(fh, int(round((y0 + tile_s) * scale_y)))
        if (fx1 - fx0) < 64 or (fy1 - fy0) < 64:
            continue
        crop = bgr_full[fy0:fy1, fx0:fx1]
        if crop.shape[0] != swatch_size or crop.shape[1] != swatch_size:
            interp = cv2.INTER_AREA if crop.shape[0] > swatch_size else cv2.INTER_CUBIC
            crop = cv2.resize(crop, (swatch_size, swatch_size), interpolation=interp)

        # Direct pixel-level verification on the final swatch (guards against tiny stray ink specks!)
        cg = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        c_lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        c_l = c_lab[:, :, 0] * (100.0 / 255.0)
        l_med = float(np.median(c_l))
        # Reject blown-out solid white, pitch-black, or studio-border-straddling tiles
        if l_med > 97.5 or l_med < 14.0:
            continue
        if float(np.percentile(c_l, 96) - np.percentile(c_l, 4)) >= 26.0:
            continue
        c_bg = cv2.morphologyEx(cg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        c_diff = c_bg.astype(np.float32) - cg.astype(np.float32)
        # Strict high-contrast ink check on the swatch itself
        dark_ink_frac = float(np.mean(c_diff >= 24.0))
        if dark_ink_frac >= max_ink_frac:
            continue

        a_med = float(np.median(c_lab[:, :, 1] - 128.0))
        b_med = float(np.median(c_lab[:, :, 2] - 128.0))
        lap = cv2.Laplacian(cg.astype(np.float32), cv2.CV_32F, ksize=3)
        hf_grain = float(math.log1p(max(0.0, float(np.var(lap)))))
        gx = cv2.Sobel(cg.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(cg.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        aniso = float(math.log((float(np.mean(gy * gy)) + 1e-4) / (float(np.mean(gx * gx)) + 1e-4)))

        chosen.append(
            {
                "bgr": crop,
                "ink_frac": round(max(coarse_ink_f, dark_ink_frac), 5),
                "lab_median": [round(l_med, 2), round(a_med, 2), round(b_med, 2)],
                "hf_grain": round(hf_grain, 4),
                "anisotropy": round(aniso, 4),
            }
        )
        used_boxes.append((x0, y0, x0 + tile_s, y0 + tile_s))

    return chosen


def _load_commercial_safe_corpus_lookup(
    catalog_path: Path | None = Path("data/corpora_htr/CATALOG.json"),
) -> dict[str, tuple[str, bool]]:
    """Map corpus_id -> (effective_license, commercial_safe) from default_registry.yaml + CATALOG.json."""
    from rediscover.ocr.datasets.registry import (
        combine_licenses,
        is_license_commercial_safe,
        load_dataset_registry,
    )

    out: dict[str, tuple[str, bool]] = {}
    try:
        for cid, sp in load_dataset_registry().items():
            out[cid.lower()] = (sp.effective_license, bool(sp.commercial_safe))
    except Exception:
        pass

    if catalog_path is not None and catalog_path.exists():
        try:
            raw = json.loads(catalog_path.read_text(encoding="utf-8"))
            for rec in raw.get("corpora") or []:
                cid = str(rec.get("id") or rec.get("corpus_id") or "").strip().lower()
                if not cid:
                    continue
                ann = str(rec.get("annotation_license") or rec.get("license") or "unknown").strip()
                img = str(rec.get("image_license") or rec.get("license") or "unknown").strip()
                eff = str(rec.get("effective_license") or combine_licenses(ann, img)).strip()
                comm = is_license_commercial_safe(img) and (
                    ann == "none_router_only" or is_license_commercial_safe(ann)
                )
                if "commercial_safe" in rec:
                    comm = bool(rec["commercial_safe"]) and comm
                out[cid] = (eff, comm)
        except Exception:
            pass
    return out


def _resolve_candidate_license(
    corpus_name: str,
    fp: Path,
    lookup: dict[str, tuple[str, bool]],
) -> tuple[str, bool]:
    """Return `(effective_license, commercial_safe)` for a survey candidate (defaults to unverified=False)."""
    cands = [corpus_name.strip().lower()]
    for part in fp.parts:
        pl = part.strip().lower()
        if pl and pl not in cands:
            cands.append(pl)
    for key in cands:
        if key in lookup:
            return lookup[key]
    return "unknown", False


def harvest_substrate_library(
    candidates: Sequence[dict[str, Any]],
    output_dir: Path = Path("data/synth_substrate_library"),
    *,
    eval_root: Path | None = Path("data/eval"),
    exclude_stems: set[str] | None = None,
    swatch_size: int = 256,
    max_swatches_per_image: int = 2,
    max_swatches_per_bucket: int = 18,
    max_side: int = 1024,
    commercial_safe_only: bool = False,
    catalog_path: Path | None = Path("data/corpora_htr/CATALOG.json"),
) -> dict[str, Any]:
    """Harvest clean, zero-leakage real blank substrate swatches & torn leaf edge contours.

    NON-NEGOTIABLE ZERO-LEAKAGE GUARD:
      Only candidates with `split == "train_pool"` AND `harvest_eligible == True` AND
      NOT matching `load_eval_exclude_stems(eval_root)` (or explicit `exclude_stems`)
      are ever read for pixel harvesting!
      When `commercial_safe_only=True`, candidates whose corpus is not verified commercial-safe
      (both `annotation_license` and `image_license`) are also strictly skipped.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    swatches_dir = output_dir / "swatches"
    swatches_dir.mkdir(parents=True, exist_ok=True)

    quarantine_stems: set[str] = set(exclude_stems or set())
    if eval_root is not None and eval_root.exists():
        quarantine_stems |= load_eval_exclude_stems(eval_root)
    raw_ex, norm_ex = _build_exclude_lookup(quarantine_stems)
    lic_lookup = _load_commercial_safe_corpus_lookup(catalog_path=catalog_path)

    bucket_counts: dict[tuple[str, str], int] = defaultdict(int)
    swatches_meta: list[dict[str, Any]] = []
    contours_meta: list[dict[str, Any]] = []
    skipped_eval_count = 0
    skipped_nc_count = 0
    processed_train_count = 0

    for item in candidates:
        fp = Path(item["path"])
        split = str(item.get("split", "eval_pack"))
        eligible = bool(item.get("harvest_eligible", split == "train_pool"))
        in_eval_path = any(tok in {p.lower() for p in fp.parts} for tok in _EVAL_PATH_TOKENS)
        quarantined = _is_stem_excluded(fp.stem, raw_ex, norm_ex) or _is_stem_excluded(
            fp.parent.name, raw_ex, norm_ex
        )

        # Hard zero-leakage barrier
        if split != "train_pool" or not eligible or in_eval_path or quarantined:
            skipped_eval_count += 1
            continue

        script = str(item.get("script", "other_archival"))
        corpus_name = str(item.get("corpus_name", fp.parent.name))
        src_lic, src_comm = _resolve_candidate_license(corpus_name, fp, lic_lookup)
        if commercial_safe_only and not src_comm:
            skipped_nc_count += 1
            continue
        # Reuse pre-computed material if present to throttle saturated (material, script) buckets
        pre_mat = item.get("material")
        if pre_mat and bucket_counts[(str(pre_mat), script)] >= max_swatches_per_bucket:
            continue

        bgr_full = _read_bgr_unicode(fp)
        if bgr_full is None:
            continue
        oh, ow = bgr_full.shape[:2]
        if not _is_full_page_geometry(ow, oh, script):
            continue

        analysis = analyze_document_substrate(
            bgr_full, max_side=max_side, script_hint=script, return_masks=True
        )
        if analysis is None:
            continue
        processed_train_count += 1

        material = str(analysis["material"])
        masks = analysis.get("_masks") or {}
        norm_contour = masks.get("norm_contour")
        if norm_contour is not None and len(contours_meta) < 250:
            contours_meta.append(
                {
                    "contour_id": f"cnt_{len(contours_meta):04d}",
                    "script": script,
                    "material": material,
                    "framing_mode": analysis["framing_mode"],
                    "edge_roughness": analysis["edge_roughness"],
                    "leaf_fill_ratio": analysis["leaf_fill_ratio"],
                    "aspect_ratio": analysis["aspect_ratio"],
                    "source_corpus": corpus_name,
                    "source_stem": fp.stem,
                    "polygon": norm_contour,
                }
            )

        if bucket_counts[(material, script)] >= max_swatches_per_bucket:
            continue

        extracted = _extract_clean_swatches_from_image(
            bgr_full,
            masks["interior_leaf"],
            masks["raw_ink"],
            swatch_size=swatch_size,
            max_swatches=max_swatches_per_image,
            max_ink_frac=0.005,
        )
        for sw_idx, sw_item in enumerate(extracted):
            if bucket_counts[(material, script)] >= max_swatches_per_bucket:
                break
            safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", fp.stem)[:48]
            swatch_id = f"{material}__{script}__{safe_stem}__s{sw_idx}"
            rel_path = Path("swatches") / material / f"{swatch_id}.jpg"
            abs_path = output_dir / rel_path
            if _write_jpg_unicode(abs_path, sw_item["bgr"], quality=92):
                bucket_counts[(material, script)] += 1
                swatches_meta.append(
                    {
                        "swatch_id": swatch_id,
                        "script": script,
                        "material": material,
                        "composer_substrate": MATERIAL_TO_COMPOSER_SUBSTRATE.get(material, "clean_laid_rag"),
                        "framing_mode": analysis["framing_mode"],
                        "source_corpus": corpus_name,
                        "source_license": src_lic,
                        "source_commercial_safe": src_comm,
                        "source_stem": fp.stem,
                        "swatch_path": abs_path.as_posix(),
                        "rel_path": rel_path.as_posix(),
                        "lab_median": sw_item["lab_median"],
                        "hf_grain": sw_item["hf_grain"],
                        "anisotropy": sw_item["anisotropy"],
                        "ink_frac": sw_item["ink_frac"],
                    }
                )

    # Final defensive verification: zero eval stems in harvested outputs
    overlap_swatches = [
        s["source_stem"]
        for s in swatches_meta
        if _is_stem_excluded(s["source_stem"], raw_ex, norm_ex)
    ]
    overlap_contours = [
        c["source_stem"]
        for c in contours_meta
        if _is_stem_excluded(c["source_stem"], raw_ex, norm_ex)
    ]
    if overlap_swatches or overlap_contours:
        raise RuntimeError(
            f"ZERO-LEAKAGE VIOLATION DETECTED: eval stems leaked into substrate library: "
            f"{overlap_swatches[:5]} / {overlap_contours[:5]}"
        )

    by_material = dict(Counter(s["material"] for s in swatches_meta).most_common())
    by_script = dict(Counter(s["script"] for s in swatches_meta).most_common())

    contours_path = output_dir / "edge_contours.json"
    contours_path.write_text(
        json.dumps(
            {
                "contour_count": len(contours_meta),
                "zero_leakage_verified": True,
                "commercial_safe_only": bool(commercial_safe_only),
                "contours": contours_meta,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    index_doc = {
        "schema_version": "1.0",
        "swatch_size": int(swatch_size),
        "zero_leakage_verified": True,
        "commercial_safe_only": bool(commercial_safe_only),
        "eval_exclude_stem_count": len(quarantine_stems),
        "eval_overlap_count": 0,
        "skipped_eval_candidates": int(skipped_eval_count),
        "skipped_non_commercial_candidates": int(skipped_nc_count),
        "processed_train_images": int(processed_train_count),
        "swatch_count": len(swatches_meta),
        "contour_count": len(contours_meta),
        "by_material": by_material,
        "by_script": by_script,
        "contours_path": contours_path.as_posix(),
        "swatches": swatches_meta,
    }
    index_path = output_dir / "library_index.json"
    index_path.write_text(json.dumps(index_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return index_doc


def build_substrate_atlas_contact_sheet(
    library_index: dict[str, Any],
    out_path: Path = Path("data/eval/substrate_survey/substrate_atlas_qc.jpg"),
    *,
    cols: int = 8,
    tile_px: int = 160,
) -> Path | None:
    """Render a visual contact sheet of harvested real substrate swatches grouped by material class."""
    swatches = list(library_index.get("swatches") or [])
    if not swatches:
        return None

    by_mat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sw in swatches:
        by_mat[str(sw["material"])].append(sw)

    # Order rows by canonical SUBSTRATE_MATERIALS (only materials with >=1 swatch)
    ordered_mats = [m for m in SUBSTRATE_MATERIALS if m in by_mat]
    for m in sorted(by_mat):
        if m not in ordered_mats:
            ordered_mats.append(m)

    pad = 12
    row_hdr = 30
    caption_h = 28
    title_h = 46
    cell_w = tile_px + pad
    cell_h = tile_px + caption_h + pad

    canvas_w = pad + cols * cell_w
    canvas_h = title_h + sum(row_hdr + cell_h for _ in ordered_mats) + pad
    canvas = np.full((canvas_h, canvas_w, 3), (26, 28, 32), dtype=np.uint8)

    cv2.putText(
        canvas,
        f"Rediscover Archival Substrate Atlas — {len(swatches)} Real Zero-Leakage Swatches ({len(ordered_mats)} Materials)",
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )

    y_cur = title_h
    for mat in ordered_mats:
        items = by_mat[mat]
        # Pick script-diverse representatives across this material row
        picked: list[dict[str, Any]] = []
        by_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_sc[str(it["script"])].append(it)
        sc_keys = sorted(by_sc.keys())
        idx = 0
        while len(picked) < cols and any(by_sc.values()):
            k = sc_keys[idx % len(sc_keys)]
            if by_sc[k]:
                picked.append(by_sc[k].pop(0))
            idx += 1
            if idx > cols * (len(sc_keys) + 2):
                break

        cv2.rectangle(canvas, (0, y_cur), (canvas_w, y_cur + row_hdr - 2), (44, 48, 56), -1)
        cv2.putText(
            canvas,
            f"{mat.upper()}  (n={len(items)} swatches -> composer: {MATERIAL_TO_COMPOSER_SUBSTRATE.get(mat, 'clean_laid_rag')})",
            (14, y_cur + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (130, 215, 255),
            1,
            cv2.LINE_AA,
        )
        y_tile = y_cur + row_hdr + 4
        for col_i, sw in enumerate(picked[:cols]):
            x0 = pad + col_i * cell_w
            im = _read_bgr_unicode(Path(sw["swatch_path"]))
            if im is None:
                continue
            thumb = cv2.resize(im, (tile_px, tile_px), interpolation=cv2.INTER_AREA)
            canvas[y_tile : y_tile + tile_px, x0 : x0 + tile_px] = thumb
            cv2.rectangle(canvas, (x0, y_tile), (x0 + tile_px, y_tile + tile_px), (95, 95, 100), 1)
            sc_lbl = str(sw["script"])[:18]
            lab = sw.get("lab_median") or [0, 0, 0]
            cv2.putText(
                canvas,
                sc_lbl,
                (x0 + 2, y_tile + tile_px + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"L{lab[0]:.0f} a{lab[1]:+.0f} b{lab[2]:+.0f}",
                (x0 + 2, y_tile + tile_px + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                (170, 200, 175),
                1,
                cv2.LINE_AA,
            )
        y_cur += row_hdr + cell_h

    if _write_jpg_unicode(out_path, canvas, quality=90):
        return out_path
    return None


# ---------------------------------------------------------------------------
# Aggregation, Survey Runner, Markdown Report & Profile Loader Hook
# ---------------------------------------------------------------------------


def _aggregate_group_profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"sample_count": 0}

    mat_counts = Counter(str(r["material"]) for r in rows)
    mat_weights = {m: round(c / float(n), 4) for m, c in mat_counts.most_common()}

    comp_counts: Counter[str] = Counter()
    for m, c in mat_counts.items():
        comp_counts[MATERIAL_TO_COMPOSER_SUBSTRATE.get(m, "clean_laid_rag")] += c
    comp_weights = {k: round(v / float(n), 4) for k, v in comp_counts.most_common()}

    frame_counts = Counter(str(r["framing_mode"]) for r in rows)
    frame_weights = {f: round(c / float(n), 4) for f, c in frame_counts.most_common()}

    tag_counts = Counter(t for r in rows for t in (r.get("defect_tags") or []))
    split_counts = dict(Counter(str(r.get("split", "train_pool")) for r in rows))

    return {
        "sample_count": n,
        "splits": split_counts,
        "dominant_material": mat_counts.most_common(1)[0][0],
        "dominant_framing": frame_counts.most_common(1)[0][0],
        "material_weights": mat_weights,
        "composer_substrate_weights": comp_weights,
        "framing_weights": frame_weights,
        "defect_rates": {
            "crease_rate": round(float(np.mean([1.0 if "creased" in (r.get("defect_tags") or []) else 0.0 for r in rows])), 4),
            "water_stain_rate": round(float(np.mean([1.0 if "water_stained" in (r.get("defect_tags") or []) else 0.0 for r in rows])), 4),
            "foxing_rate": round(float(np.mean([1.0 if "foxed" in (r.get("defect_tags") or []) else 0.0 for r in rows])), 4),
            "bleedthrough_rate": round(float(np.mean([1.0 if "bleedthrough" in (r.get("defect_tags") or []) else 0.0 for r in rows])), 4),
            "laid_line_rate": round(float(np.mean([1.0 if "laid_lines" in (r.get("defect_tags") or []) else 0.0 for r in rows])), 4),
            "torn_fragment_rate": round(float(np.mean([1.0 if "torn_fragment" in (r.get("defect_tags") or []) else 0.0 for r in rows])), 4),
        },
        "lab_palette": {
            "l": _percentiles([r["lab_l_p50"] for r in rows]),
            "a": _percentiles([r["lab_a_p50"] for r in rows]),
            "b": _percentiles([r["lab_b_p50"] for r in rows]),
            "l_iqr": _percentiles([r["lab_l_iqr"] for r in rows]),
            "b_iqr": _percentiles([r["lab_b_iqr"] for r in rows]),
            "illum_grad_strength": _percentiles([r["illum_grad_strength"] for r in rows]),
            "edge_vignette_drop": _percentiles([r["edge_vignette_drop"] for r in rows]),
        },
        "texture_stats": {
            "hf_grain_log_lap": _percentiles([r["hf_grain_log_lap"] for r in rows]),
            "laid_line_score": _percentiles([r["laid_line_score"] for r in rows]),
            "fiber_anisotropy": _percentiles([r["fiber_anisotropy"] for r in rows]),
            "coarse_std": _percentiles([r["mottling_scales"]["coarse_std"] for r in rows]),
            "mid_std": _percentiles([r["mottling_scales"]["mid_std"] for r in rows]),
            "fine_std": _percentiles([r["mottling_scales"]["fine_std"] for r in rows]),
            "local_patch_cv": _percentiles([r["local_patch_cv"] for r in rows]),
            "edge_roughness": _percentiles([r["edge_roughness"] for r in rows]),
            "aspect_ratio": _percentiles([r["aspect_ratio"] for r in rows]),
            "leaf_fill_ratio": _percentiles([r["leaf_fill_ratio"] for r in rows]),
        },
        "top_tags": {k: round(v / float(n), 3) for k, v in tag_counts.most_common(8)},
    }


def render_substrate_survey_markdown(survey: dict[str, Any]) -> str:
    """Render a human-readable Markdown Archival Substrate Atlas report."""
    meta = survey.get("summary") or {}
    lib = survey.get("material_library") or {}
    lines = [
        "# Rediscover Archival Substrate & Physical-Defect Atlas",
        "",
        f"- **Total Manuscript Pages Surveyed:** `{meta.get('total_images_surveyed', 0)}` "
        f"(`train_pool`: `{meta.get('train_pool_images', 0)}`, `eval_pack`: `{meta.get('eval_pack_images', 0)}`)",
        f"- **Scripts / Paleographic Traditions Covered:** `{meta.get('scripts_covered', 0)}` across `{meta.get('corpora_covered', 0)}` corpora/collections",
        f"- **Zero-Leakage Real Substrate Library:** `{lib.get('swatch_count', 0)}` clean ink-free swatches (`<0.5%` ink) + `{lib.get('contour_count', 0)}` torn/irregular leaf contours (`eval_overlap_count = {lib.get('eval_overlap_count', 0)}`)",
        "",
        "## Script → Empirical Substrate Material, Framing & Defect Matrix",
        "",
        "| Script / Tradition | n | Dominant Material (share) | Top Framing | CIE L* / a* / b* (p50) | Crease | Water | Foxing | Laid | Bleed | HF Grain | Aniso |",
        "|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    script_profiles = survey.get("script_profiles") or {}
    for sc, prof in sorted(script_profiles.items(), key=lambda kv: -kv[1].get("sample_count", 0)):
        n = prof["sample_count"]
        dom_mat = prof["dominant_material"]
        dom_share = prof["material_weights"].get(dom_mat, 0.0)
        dom_fr = prof["dominant_framing"]
        fr_share = prof["framing_weights"].get(dom_fr, 0.0)
        lab = prof["lab_palette"]
        dr = prof["defect_rates"]
        tx = prof["texture_stats"]
        lines.append(
            f"| `{sc}` | {n} | `{dom_mat}` ({dom_share*100:.0f}%) | `{dom_fr}` ({fr_share*100:.0f}%) "
            f"| {lab['l']['p50']:.1f} / {lab['a']['p50']:+.1f} / {lab['b']['p50']:+.1f} "
            f"| {dr['crease_rate']*100:.0f}% | {dr['water_stain_rate']*100:.0f}% "
            f"| {dr['foxing_rate']*100:.0f}% | {dr['laid_line_rate']*100:.0f}% "
            f"| {dr['bleedthrough_rate']*100:.0f}% | {tx['hf_grain_log_lap']['p50']:.2f} "
            f"| {tx['fiber_anisotropy']['p50']:+.2f} |"
        )

    lines.extend(
        [
            "",
            "## Material Archetype Distribution (All Surveyed Scans)",
            "",
            "| Material Archetype | Survey Share | Composer Substrate Target | Harvested Swatches |",
            "|---|---:|---|---:|",
        ]
    )
    global_prof = survey.get("global_profile") or {}
    lib_by_mat = lib.get("by_material") or {}
    for mat, w in (global_prof.get("material_weights") or {}).items():
        lines.append(
            f"| `{mat}` | {w*100:.1f}% | `{MATERIAL_TO_COMPOSER_SUBSTRATE.get(mat, 'clean_laid_rag')}` | {lib_by_mat.get(mat, 0)} |"
        )

    lines.extend(["", "## Actionable Generator Tuning Notes by Script", ""])
    for sc, prof in sorted(script_profiles.items()):
        dr = prof["defect_rates"]
        tx = prof["texture_stats"]
        lab = prof["lab_palette"]
        notes: list[str] = []
        top_mats = ", ".join(
            f"`{m}` {w*100:.0f}%" for m, w in list((prof.get("material_weights") or {}).items())[:3]
        )
        notes.append(f"Materials: {top_mats}")
        notes.append(
            f"L*={lab['l']['p10']:.0f}–{lab['l']['p90']:.0f}, b*={lab['b']['p10']:+.0f}..{lab['b']['p90']:+.0f}"
        )
        if dr["water_stain_rate"] >= 0.25:
            notes.append(f"high water-stain rate ({dr['water_stain_rate']*100:.0f}%) -> boost tidemarks")
        if dr["crease_rate"] >= 0.25:
            notes.append(f"frequent fold creases ({dr['crease_rate']*100:.0f}%) -> boost fold ridges")
        if dr["laid_line_rate"] >= 0.20:
            notes.append(f"strong laid paper ({dr['laid_line_rate']*100:.0f}%) -> enable wire/chain lines")
        if abs(tx["fiber_anisotropy"]["p50"]) >= 0.20:
            notes.append(f"strong fiber anisotropy ({tx['fiber_anisotropy']['p50']:+.2f}) -> directional fiber streaks")
        if tx["aspect_ratio"]["p50"] >= 1.55:
            notes.append(f"wide landscape/pothi aspect ({tx['aspect_ratio']['p50']:.2f})")
        if dr["torn_fragment_rate"] >= 0.20:
            notes.append(f"torn/deckled edges ({dr['torn_fragment_rate']*100:.0f}%) -> sample irregular leaf contours")
        lines.append(f"- **`{sc}`** (`n={prof['sample_count']}`): " + "; ".join(notes) + ".")

    lines.extend(
        [
            "",
            "## Corpus-Level Breakdown",
            "",
            "| Corpus | Script | Split | n | Dominant Material | Dominant Framing | L* p50 | b* p50 |",
            "|---|---|---|---:|---|---|---:|---:|",
        ]
    )
    for cname, cprof in sorted((survey.get("corpus_profiles") or {}).items()):
        splits_str = ",".join(sorted((cprof.get("splits") or {}).keys()))
        lines.append(
            f"| `{cname}` | `{cprof.get('script', '')}` | `{splits_str}` | {cprof['sample_count']} "
            f"| `{cprof['dominant_material']}` | `{cprof['dominant_framing']}` "
            f"| {cprof['lab_palette']['l']['p50']:.1f} | {cprof['lab_palette']['b']['p50']:+.1f} |"
        )
    return "\n".join(lines) + "\n"


def run_substrate_survey(
    *,
    corpora_root: Path = Path("data/corpora_htr"),
    scans_root: Path = Path("data/scans"),
    eval_packs_root: Path = Path("data/eval/packs"),
    eval_root: Path | None = Path("data/eval"),
    output_dir: Path = Path("data/eval/substrate_survey"),
    library_dir: Path | None = Path("data/synth_substrate_library"),
    max_per_corpus: int = 28,
    max_side: int = 1024,
    workers: int = 4,
    harvest_library: bool = True,
    commercial_safe_only: bool = False,
    swatch_size: int = 256,
    max_swatches_per_bucket: int = 18,
) -> dict[str, Any]:
    """Run the full multi-script archival substrate survey and optionally build the zero-leakage library."""
    output_dir.mkdir(parents=True, exist_ok=True)
    exclude_stems = (
        load_eval_exclude_stems(eval_root)
        if (eval_root is not None and eval_root.exists())
        else set()
    )
    raw_ex, norm_ex = _build_exclude_lookup(exclude_stems)
    lic_lookup = _load_commercial_safe_corpus_lookup(
        catalog_path=(corpora_root / "CATALOG.json") if (corpora_root / "CATALOG.json").exists() else Path("data/corpora_htr/CATALOG.json")
    )

    candidates = discover_survey_corpora(
        corpora_root=corpora_root,
        scans_root=scans_root,
        eval_packs_root=eval_packs_root,
        max_per_corpus=max_per_corpus,
        exclude_stems=exclude_stems,
    )

    do_lib = bool(harvest_library and library_dir is not None)
    if do_lib and library_dir is not None:
        library_dir.mkdir(parents=True, exist_ok=True)
        (library_dir / "swatches").mkdir(parents=True, exist_ok=True)

    lib_lock = threading.Lock()
    bucket_counts: dict[tuple[str, str], int] = defaultdict(int)
    swatches_meta: list[dict[str, Any]] = []
    contours_meta: list[dict[str, Any]] = []
    skipped_eval_count = 0
    skipped_nc_count = 0
    processed_train_count = 0

    def _analyze_one(rec: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal skipped_eval_count, skipped_nc_count, processed_train_count
        fp = Path(rec["path"])
        bgr = _read_bgr_unicode(fp)
        if bgr is None:
            return None
        oh, ow = bgr.shape[:2]
        if not _is_full_page_geometry(ow, oh, rec["script"]):
            return None

        # Hard zero-leakage check before ever requesting masks for swatch harvesting
        in_eval_path = any(tok in {p.lower() for p in fp.parts} for tok in _EVAL_PATH_TOKENS)
        quarantined = _is_stem_excluded(fp.stem, raw_ex, norm_ex) or _is_stem_excluded(
            fp.parent.name, raw_ex, norm_ex
        )
        src_lic, src_comm = _resolve_candidate_license(str(rec["corpus_name"]), fp, lic_lookup)
        can_harvest = (
            do_lib
            and rec["split"] == "train_pool"
            and bool(rec.get("harvest_eligible", False))
            and (not in_eval_path)
            and (not quarantined)
        )
        if can_harvest and commercial_safe_only and not src_comm:
            can_harvest = False
            with lib_lock:
                skipped_nc_count += 1
        elif do_lib and not can_harvest:
            with lib_lock:
                skipped_eval_count += 1

        metrics = analyze_document_substrate(
            bgr, max_side=max_side, script_hint=rec["script"], return_masks=can_harvest
        )
        if metrics is None:
            return None

        if can_harvest and library_dir is not None:
            masks = metrics.pop("_masks", None) or {}
            material = str(metrics["material"])
            script = str(rec["script"])
            norm_contour = masks.get("norm_contour")

            with lib_lock:
                processed_train_count += 1
                need_swatches = bucket_counts[(material, script)] < max_swatches_per_bucket
                if norm_contour is not None and len(contours_meta) < 250:
                    contours_meta.append(
                        {
                            "contour_id": f"cnt_{len(contours_meta):04d}",
                            "script": script,
                            "material": material,
                            "framing_mode": metrics["framing_mode"],
                            "edge_roughness": metrics["edge_roughness"],
                            "leaf_fill_ratio": metrics["leaf_fill_ratio"],
                            "aspect_ratio": metrics["aspect_ratio"],
                            "source_corpus": rec["corpus_name"],
                            "source_stem": fp.stem,
                            "polygon": norm_contour,
                        }
                    )

            if need_swatches and "interior_leaf" in masks and "raw_ink" in masks:
                extracted = _extract_clean_swatches_from_image(
                    bgr,
                    masks["interior_leaf"],
                    masks["raw_ink"],
                    swatch_size=swatch_size,
                    max_swatches=2,
                    max_ink_frac=0.005,
                )
                for sw_idx, sw_item in enumerate(extracted):
                    with lib_lock:
                        if bucket_counts[(material, script)] >= max_swatches_per_bucket:
                            break
                        bucket_counts[(material, script)] += 1
                    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", fp.stem)[:48]
                    swatch_id = f"{material}__{script}__{safe_stem}__s{sw_idx}"
                    rel_path = Path("swatches") / material / f"{swatch_id}.jpg"
                    abs_path = library_dir / rel_path
                    if _write_jpg_unicode(abs_path, sw_item["bgr"], quality=92):
                        with lib_lock:
                            swatches_meta.append(
                                {
                                    "swatch_id": swatch_id,
                                    "script": script,
                                    "material": material,
                                    "composer_substrate": MATERIAL_TO_COMPOSER_SUBSTRATE.get(
                                        material, "clean_laid_rag"
                                    ),
                                    "framing_mode": metrics["framing_mode"],
                                    "source_corpus": rec["corpus_name"],
                                    "source_license": src_lic,
                                    "source_commercial_safe": src_comm,
                                    "source_stem": fp.stem,
                                    "swatch_path": abs_path.as_posix(),
                                    "rel_path": rel_path.as_posix(),
                                    "lab_median": sw_item["lab_median"],
                                    "hf_grain": sw_item["hf_grain"],
                                    "anisotropy": sw_item["anisotropy"],
                                    "ink_frac": sw_item["ink_frac"],
                                }
                            )
        else:
            metrics.pop("_masks", None)
            metrics.pop("_norm_contour", None)

        metrics["path"] = fp.as_posix()
        metrics["stem"] = fp.stem
        metrics["script"] = rec["script"]
        metrics["tradition"] = rec["tradition"]
        metrics["corpus_name"] = rec["corpus_name"]
        metrics["split"] = rec["split"]
        metrics["harvest_eligible"] = rec["harvest_eligible"]
        return metrics

    analyzed_rows: list[dict[str, Any]] = []
    max_w = max(1, min(4, int(workers)))
    if max_w == 1 or len(candidates) <= 8:
        for rec in candidates:
            row = _analyze_one(rec)
            if row is not None:
                analyzed_rows.append(row)
    else:
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            futs = [pool.submit(_analyze_one, rec) for rec in candidates]
            for fut in as_completed(futs):
                row = fut.result()
                if row is not None:
                    analyzed_rows.append(row)
        analyzed_rows.sort(key=lambda r: (r["script"], r["corpus_name"], r["stem"]))

    # Aggregate by script, by corpus, and globally
    by_script: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_corpus: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in analyzed_rows:
        by_script[r["script"]].append(r)
        by_corpus[r["corpus_name"]].append(r)

    script_profiles = {sc: _aggregate_group_profile(rows) for sc, rows in sorted(by_script.items())}
    corpus_profiles: dict[str, dict[str, Any]] = {}
    for cname, rows in sorted(by_corpus.items()):
        prof = _aggregate_group_profile(rows)
        prof["script"] = rows[0]["script"]
        prof["tradition"] = rows[0]["tradition"]
        corpus_profiles[cname] = prof

    global_profile = _aggregate_group_profile(analyzed_rows)

    # Finalize zero-leakage material library index + contact sheet
    library_summary: dict[str, Any] = {
        "swatch_count": 0,
        "contour_count": 0,
        "eval_overlap_count": 0,
        "zero_leakage_verified": True,
        "by_material": {},
        "by_script": {},
    }
    atlas_qc_path: Path | None = None
    if do_lib and library_dir is not None:
        swatches_meta.sort(key=lambda s: (s["material"], s["script"], s["swatch_id"]))
        contours_meta.sort(key=lambda c: (c["script"], c["material"], c["source_stem"]))

        overlap_swatches = [
            s["source_stem"]
            for s in swatches_meta
            if _is_stem_excluded(s["source_stem"], raw_ex, norm_ex)
        ]
        overlap_contours = [
            c["source_stem"]
            for c in contours_meta
            if _is_stem_excluded(c["source_stem"], raw_ex, norm_ex)
        ]
        if overlap_swatches or overlap_contours:
            raise RuntimeError(
                f"ZERO-LEAKAGE VIOLATION DETECTED: eval stems leaked into substrate library: "
                f"{overlap_swatches[:5]} / {overlap_contours[:5]}"
            )

        by_material = dict(Counter(s["material"] for s in swatches_meta).most_common())
        by_script_lib = dict(Counter(s["script"] for s in swatches_meta).most_common())

        contours_path = library_dir / "edge_contours.json"
        contours_path.write_text(
            json.dumps(
                {
                    "contour_count": len(contours_meta),
                    "zero_leakage_verified": True,
                    "contours": contours_meta,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        library_summary = {
            "schema_version": "1.0",
            "swatch_size": int(swatch_size),
            "zero_leakage_verified": True,
            "commercial_safe_only": bool(commercial_safe_only),
            "eval_exclude_stem_count": len(exclude_stems),
            "eval_overlap_count": 0,
            "skipped_eval_candidates": int(skipped_eval_count),
            "skipped_non_commercial_candidates": int(skipped_nc_count),
            "processed_train_images": int(processed_train_count),
            "swatch_count": len(swatches_meta),
            "contour_count": len(contours_meta),
            "by_material": by_material,
            "by_script": by_script_lib,
            "contours_path": contours_path.as_posix(),
            "swatches": swatches_meta,
        }
        (library_dir / "library_index.json").write_text(
            json.dumps(library_summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        atlas_qc_path = build_substrate_atlas_contact_sheet(
            library_summary,
            out_path=output_dir / "substrate_atlas_qc.jpg",
        )

    train_n = sum(1 for r in analyzed_rows if r["split"] == "train_pool")
    eval_n = sum(1 for r in analyzed_rows if r["split"] == "eval_pack")

    survey_doc: dict[str, Any] = {
        "schema_version": "1.0",
        "summary": {
            "candidates_discovered": len(candidates),
            "total_images_surveyed": len(analyzed_rows),
            "train_pool_images": train_n,
            "eval_pack_images": eval_n,
            "scripts_covered": len(script_profiles),
            "corpora_covered": len(corpus_profiles),
            "eval_exclude_stem_count": len(exclude_stems),
            "atlas_qc_path": atlas_qc_path.as_posix() if atlas_qc_path else None,
        },
        "global_profile": global_profile,
        "script_profiles": script_profiles,
        "corpus_profiles": corpus_profiles,
        "material_library": {
            "library_dir": library_dir.as_posix() if (harvest_library and library_dir) else None,
            "swatch_count": library_summary.get("swatch_count", 0),
            "contour_count": library_summary.get("contour_count", 0),
            "eval_overlap_count": library_summary.get("eval_overlap_count", 0),
            "zero_leakage_verified": library_summary.get("zero_leakage_verified", True),
            "skipped_eval_candidates": library_summary.get("skipped_eval_candidates", 0),
            "by_material": library_summary.get("by_material") or {},
            "by_script": library_summary.get("by_script") or {},
        },
    }

    json_path = output_dir / "substrate_survey.json"
    md_path = output_dir / "substrate_survey.md"
    json_path.write_text(json.dumps(survey_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = render_substrate_survey_markdown(survey_doc)
    md_path.write_text(md_text, encoding="utf-8")

    survey_doc["json_path"] = json_path.as_posix()
    survey_doc["md_path"] = md_path.as_posix()
    return survey_doc


def _default_fallback_profile(script: str) -> dict[str, Any]:
    equal_comp = round(1.0 / float(len(SUBSTRATE_KINDS)), 4)
    return {
        "script": script,
        "resolved_from": "default_fallback",
        "sample_count": 0,
        "material_weights": {"smooth_vellum": 0.4, "laid_rag_paper": 0.35, "folded_genizah_rag": 0.25},
        "composer_substrate_weights": {k: equal_comp for k in SUBSTRATE_KINDS},
        "framing_weights": {"dark_cradle": 0.50, "full_bleed": 0.30, "cudl_blue_mat": 0.10, "jts_grid": 0.10},
        "lab_palette": {
            "l": {"p10": 62.0, "p50": 75.0, "p90": 86.0, "mean": 74.5},
            "a": {"p10": 0.0, "p50": 3.5, "p90": 8.0, "mean": 3.5},
            "b": {"p10": 6.0, "p50": 14.0, "p90": 24.0, "mean": 14.5},
        },
        "defect_rates": {
            "crease_rate": 0.20,
            "water_stain_rate": 0.20,
            "foxing_rate": 0.20,
            "bleedthrough_rate": 0.15,
            "laid_line_rate": 0.20,
            "torn_fragment_rate": 0.15,
        },
        "texture_stats": {
            "hf_grain_log_lap": {"p10": 4.2, "p50": 5.3, "p90": 6.4, "mean": 5.3},
            "fiber_anisotropy": {"p10": -0.15, "p50": 0.05, "p90": 0.25, "mean": 0.05},
        },
    }


def load_script_substrate_profile(
    script: str,
    survey_json: Path = Path("data/eval/substrate_survey/substrate_survey.json"),
) -> dict[str, Any]:
    """Load the empirical substrate profile for a script (for direct sampling in synthetic composers)."""
    key = (script or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not survey_json.exists():
        return _default_fallback_profile(key or "default")

    try:
        doc = json.loads(survey_json.read_text(encoding="utf-8"))
    except Exception:
        return _default_fallback_profile(key or "default")

    profiles = doc.get("script_profiles") or {}
    resolved_key = key
    if resolved_key not in profiles:
        alias = _SCRIPT_ALIASES.get(resolved_key)
        if alias and alias in profiles:
            resolved_key = alias
        else:
            # Substring match fallback (e.g. "greek_byz" -> "greek_byzantine")
            match = next((k for k in profiles if resolved_key and (resolved_key in k or k in resolved_key)), None)
            if match:
                resolved_key = match

    if resolved_key in profiles:
        prof = dict(profiles[resolved_key])
        prof["script"] = resolved_key
        prof["resolved_from"] = survey_json.as_posix()
        return prof

    glob = doc.get("global_profile")
    if glob and glob.get("sample_count", 0) > 0:
        prof = dict(glob)
        prof["script"] = key or "global"
        prof["resolved_from"] = f"{survey_json.as_posix()}#global_profile"
        return prof

    return _default_fallback_profile(key or "default")
