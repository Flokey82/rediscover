"""Manuscript & Fragment Image Preprocessing for Historical HTR/OCR.

Provides physically grounded document-imaging transforms (OpenCV + NumPy) tailored for
medieval paper, parchment, Cairo Genizah scraps, and iron-gall ink:
  - `raw`: original scan (baseline)
  - `crop_deskew`: foreground parchment isolation (strips dark studio backdrop/color bars/rulers) + gentle deskew
  - `bg_div_L_clahe`: CIE Lab L* morphological background illumination division + gentle CLAHE
  - `bg_div_red_clahe`: Red-channel background division + CLAHE (neutralizes yellow/brown foxing & water stains)
  - `bilateral_unsharp`: background division + edge-preserving bilateral denoise + mild unsharp mask
  - `sauvola_soft`: soft local adaptive Sauvola stretch for very faded ink on uneven substrates

Also provides unsupervised multi-variant best-pass scoring (including 90/180/270 orientation rescue
when a fragment yields almost no lines) and coordinate back-projection so ALTO-XML word bboxes stay
aligned with the original folio image.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from rediscover.ocr.schema import OcrPage

PREPROCESS_RECIPES: tuple[str, ...] = (
    "raw",
    "crop_deskew",
    "bg_div_L_clahe",
    "bg_div_red_clahe",
    "bilateral_unsharp",
    "sauvola_soft",
    "local_sauvola",
)

# Default fast candidate set tried during automatic fragment OCR best-pass selection.
# `local_sauvola` (window ~6% of the fragment, red background division, soft stretch) was the single biggest
# win in the 2026-11-28 layout lab on locally faded folios (Bodl. b 12/11: 43 -> 272 Kraken tokens,
# corpus-attested tokens 7 -> 48) while staying neutral on clean folios.
AUTO_CANDIDATE_RECIPES: tuple[str, ...] = (
    "crop_deskew",
    "bg_div_L_clahe",
    "bg_div_red_clahe",
    "local_sauvola",
)

_SCRIPT_CHAR_RE: dict[str, re.Pattern[str]] = {
    "arabic": re.compile(r"[\u0621-\u064A\u0671]"),
    "hebrew": re.compile(r"[\u05D0-\u05EA]"),
    "greek": re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]"),
    "latin": re.compile(r"[A-Za-z]"),
}


@dataclass
class PreprocessResult:
    image_path: Path
    recipe: str
    crop_x0: int = 0
    crop_y0: int = 0
    orig_w: int = 0
    orig_h: int = 0
    out_w: int = 0
    out_h: int = 0
    rotation_deg: int = 0
    deskew_deg: float = 0.0


def _read_bgr(image_path: Path) -> np.ndarray:
    """Read image robustly on Windows (handles Unicode paths via np.fromfile)."""
    buf = np.fromfile(str(image_path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {image_path}")
    return img


def _write_png(img: np.ndarray, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"Failed to encode PNG to {dest}")
    dest.write_bytes(enc.tobytes())
    return dest


def _encode_jpeg_bytes(img: np.ndarray, quality: int = 90) -> bytes:
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode JPEG")
    return enc.tobytes()


def isolate_fragment_bbox(bgr: np.ndarray, pad: int = 24) -> tuple[int, int, int, int]:
    """Detect the primary parchment/paper fragment, excluding dark studio backdrops and museum color bars.

    Returns (x0, y0, x1, y1). Falls back to full frame if the scan is already tightly cropped.
    """
    h, w = bgr.shape[:2]
    if h < 80 or w < 80:
        return 0, 0, w, h

    # Downscale for fast contour analysis
    scale = min(1.0, 900.0 / max(w, h))
    small = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    # Studio backdrop is typically either very dark (L < 55) or neutral gray border; parchment/paper has higher L
    # Also exclude bright synthetic color-checker strips near image edges (extreme chroma or tiny aspect ratio)
    border_l = np.concatenate([l_chan[0, :], l_chan[-1, :], l_chan[:, 0], l_chan[:, -1]])
    bg_l = float(np.median(border_l))

    if bg_l < 95:
        # Dark studio backdrop (CUDL / Bodleian / Wellcome standard)
        thresh_val = max(45, min(145, int(bg_l + 28)))
        mask = (l_chan > thresh_val).astype(np.uint8) * 255
    else:
        # Already light background or tight book page -> keep full image
        return 0, 0, w, h

    # Morphological cleanup: close holes inside parchment, open to detach thin ruler/color-bar strips
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    # Zero out outer 2% border where calibration bars often sit flush
    mx, my = max(2, int(sw * 0.015)), max(2, int(sh * 0.015))
    mask[:my, :] = 0
    mask[-my:, :] = 0
    mask[:, :mx] = 0
    mask[:, -mx:] = 0

    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return 0, 0, w, h

    # Pick the largest plausible parchment component (ignore ultra-thin bars: aspect > 8:1)
    best_idx = -1
    best_area = 0
    img_area = sw * sh
    for i in range(1, num_labels):
        cx, cy, cw, ch, area = stats[i]
        if area < img_area * 0.03:
            continue
        aspect = max(cw / max(1, ch), ch / max(1, cw))
        if aspect > 7.5:
            continue
        if area > best_area:
            best_area = area
            best_idx = i

    if best_idx == -1:
        return 0, 0, w, h

    cx, cy, cw, ch, _ = stats[best_idx]
    # Include nearby secondary components (e.g. two halves of a torn fragment or bifolio spread)
    x0, y0, x1, y1 = cx, cy, cx + cw, cy + ch
    for i in range(1, num_labels):
        if i == best_idx:
            continue
        ix, iy, iw, ih, area = stats[i]
        aspect = max(iw / max(1, ih), ih / max(1, iw))
        if area >= best_area * 0.25 and aspect <= 6.0:
            x0 = min(x0, ix)
            y0 = min(y0, iy)
            x1 = max(x1, ix + iw)
            y1 = max(y1, iy + ih)

    # If the detected crop covers >92% of the frame, skip cropping
    if ((x1 - x0) * (y1 - y0)) / max(1, img_area) > 0.92:
        return 0, 0, w, h

    ox0 = max(0, int(x0 / scale) - pad)
    oy0 = max(0, int(y0 / scale) - pad)
    ox1 = min(w, int(x1 / scale) + pad)
    oy1 = min(h, int(y1 / scale) + pad)
    return ox0, oy0, ox1, oy1


def estimate_small_skew_angle(gray: np.ndarray, max_angle: float = 10.0) -> float:
    """Estimate small text-line skew angle (degrees) using horizontal projection variance."""
    h, w = gray.shape[:2]
    scale = min(1.0, 700.0 / max(w, h))
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    # Emphasize dark strokes via inverted adaptive threshold
    inv = cv2.adaptiveThreshold(
        small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10
    )
    sh, sw = inv.shape[:2]
    center = (sw / 2.0, sh / 2.0)

    best_angle = 0.0
    best_score = -1.0
    # Coarse search (-10 to +10 deg in 1.0 deg steps) then fine (±1.0 in 0.25 steps)
    for angle in np.arange(-max_angle, max_angle + 0.1, 1.0):
        mat = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rot = cv2.warpAffine(inv, mat, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        proj = rot.sum(axis=1, dtype=np.float64)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    for angle in np.arange(best_angle - 0.75, best_angle + 0.8, 0.25):
        if abs(angle) > max_angle:
            continue
        mat = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rot = cv2.warpAffine(inv, mat, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        proj = rot.sum(axis=1, dtype=np.float64)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    return round(best_angle, 2) if abs(best_angle) >= 0.75 else 0.0


def _rotate_bound_gentle(img: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 0.5:
        return img
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    border_val = tuple(int(v) for v in np.median(img.reshape(-1, 3), axis=0)) if img.ndim == 3 else int(np.median(img))
    return cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=border_val)


def rotate_cardinal(img: np.ndarray, rotation_deg: int) -> np.ndarray:
    """Rotate image clockwise by 0, 90, 180, or 270 degrees."""
    deg = int(rotation_deg) % 360
    if deg == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def detect_text_axis_orientation(bgr: np.ndarray) -> dict[str, Any]:
    """Fast (<15ms) OpenCV anisotropy check: determine whether text lines run horizontally or vertically.

    Horizontal text lines produce high row-sum variance and low column-sum variance (`hv_ratio > 1.35`).
    Sideways (90°/270°) text lines produce high column-sum variance (`hv_ratio < 0.72`).
    """
    h, w = bgr.shape[:2]
    if h < 60 or w < 60:
        return {"axis": "ambiguous", "hv_ratio": 1.0, "suggest_90_270": False}
    scale = min(1.0, 640.0 / max(w, h))
    small = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # Use red channel background division first so dark brown stains don't skew projections
    norm_r = _background_division(small[:, :, 2])
    inv = cv2.adaptiveThreshold(norm_r, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11)
    # Trim outer 6% margins where torn parchment edges can create false edge spikes
    sh, sw = inv.shape[:2]
    my, mx = max(2, int(sh * 0.06)), max(2, int(sw * 0.06))
    core = inv[my : sh - my, mx : sw - mx]
    if core.size < 400:
        core = inv
    # Normalize each projection by its mean so aspect ratio doesn't bias horizontal vs vertical variance
    row_proj = core.mean(axis=1, dtype=np.float64)
    col_proj = core.mean(axis=0, dtype=np.float64)
    row_var = float(np.var(row_proj))
    col_var = float(np.var(col_proj))
    ratio = (row_var + 1e-6) / (col_var + 1e-6)
    if ratio >= 1.35:
        axis = "horizontal"
    elif ratio <= 0.72:
        axis = "vertical"
    else:
        axis = "ambiguous"
    return {
        "axis": axis,
        "hv_ratio": round(ratio, 3),
        "suggest_90_270": axis == "vertical",
    }


def _resize_max_dim(img: np.ndarray, max_dim: int = 1800) -> np.ndarray:
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_dim or max_dim <= 0:
        return img
    sc = max_dim / float(m)
    return cv2.resize(img, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)


def render_enhanced_array(bgr: np.ndarray, recipe: str = "bg_div_red_clahe") -> np.ndarray:
    """Apply a named contrast/stain-removal enhancement directly to an in-memory BGR array."""
    if recipe == "raw" or recipe == "crop_deskew":
        return bgr
    if recipe == "bg_div_L_clahe":
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        return _apply_clahe(_background_division(lab[:, :, 0]), clip_limit=2.2, grid=8)
    if recipe == "bg_div_red_clahe":
        return _apply_clahe(_background_division(bgr[:, :, 2]), clip_limit=2.4, grid=8)
    if recipe == "bilateral_unsharp":
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        enh = _apply_clahe(_background_division(lab[:, :, 0]), clip_limit=2.0, grid=8)
        den = cv2.bilateralFilter(enh, d=5, sigmaColor=35, sigmaSpace=35)
        blur = cv2.GaussianBlur(den, (0, 0), sigmaX=1.4)
        return cv2.addWeighted(den, 1.45, blur, -0.45, 0)
    if recipe == "sauvola_soft":
        norm_r = _background_division(bgr[:, :, 2])
        return _sauvola_soft_gray(norm_r, window=35, k=0.22)
    raise ValueError(f"Unknown preprocess recipe: {recipe!r}")


def prepare_vlm_views(
    image_path: Path,
    rotation_deg: int = 0,
    recipe: str = "bg_div_red_clahe",
    deskew: bool = True,
    max_dim: int = 1800,
    jpeg_quality: int = 90,
) -> dict[str, Any]:
    """Prepare cropped, rotated, deskewed color + stain-removed enhanced JPEG views for Vision LLMs."""
    bgr = _read_bgr(image_path)
    orig_h, orig_w = bgr.shape[:2]
    x0, y0, x1, y1 = isolate_fragment_bbox(bgr)
    cropped = bgr[y0:y1, x0:x1]
    axis_before = detect_text_axis_orientation(cropped)

    if rotation_deg:
        cropped = rotate_cardinal(cropped, rotation_deg)

    deskew_deg = 0.0
    if deskew and recipe != "raw":
        gray_probe = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        deskew_deg = estimate_small_skew_angle(gray_probe)
        if abs(deskew_deg) >= 0.75:
            cropped = _rotate_bound_gentle(cropped, deskew_deg)

    color_arr = _resize_max_dim(cropped, max_dim=max_dim)
    enh_arr = render_enhanced_array(color_arr, recipe=recipe)
    thumb_arr = _resize_max_dim(cropped, max_dim=768)

    oh, ow = color_arr.shape[:2]
    return {
        "color_arr": color_arr,
        "enhanced_arr": enh_arr,
        "color_jpeg": _encode_jpeg_bytes(color_arr, quality=jpeg_quality),
        "enhanced_jpeg": _encode_jpeg_bytes(enh_arr, quality=jpeg_quality),
        "thumb_jpeg": _encode_jpeg_bytes(thumb_arr, quality=85),
        "meta": {
            "orig_size": [orig_w, orig_h],
            "out_size": [ow, oh],
            "crop_offset": [x0, y0, x1, y1],
            "rotation_deg": int(rotation_deg) % 360,
            "deskew_deg": deskew_deg,
            "recipe": recipe,
            "axis_probe": axis_before,
        },
    }


def slice_overlapping_strips(
    img: np.ndarray,
    n_strips: int = 3,
    overlap_ratio: float = 0.14,
    jpeg_quality: int = 92,
) -> list[bytes]:
    """Slice an upright manuscript image into `n_strips` overlapping horizontal bands for full-res VLM reading."""
    h, w = img.shape[:2]
    n = max(1, min(int(n_strips), 5))
    if n == 1 or h < 300:
        return [_encode_jpeg_bytes(img, quality=jpeg_quality)]
    band_h = h / float(n)
    ov = int(band_h * overlap_ratio)
    strips: list[bytes] = []
    for i in range(n):
        sy0 = max(0, int(round(i * band_h)) - (ov if i > 0 else 0))
        sy1 = min(h, int(round((i + 1) * band_h)) + (ov if i < n - 1 else 0))
        if sy1 - sy0 < 40:
            continue
        strips.append(_encode_jpeg_bytes(img[sy0:sy1, 0:w], quality=jpeg_quality))
    return strips


def _background_division(channel: np.ndarray, kernel_frac: float = 0.035) -> np.ndarray:
    """Flatten uneven parchment lighting, shadows, and stains via large-kernel background division."""
    h, w = channel.shape[:2]
    k = int(max(31, min(111, round(min(h, w) * kernel_frac))))
    if k % 2 == 0:
        k += 1
    # Morphological closing preserves bright parchment envelope while ignoring dark ink strokes
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, se)
    bg = cv2.GaussianBlur(bg, (k, k), 0)
    bg_f = np.maximum(bg.astype(np.float32), 1.0)
    norm = np.clip((channel.astype(np.float32) / bg_f) * 245.0, 0, 255).astype(np.uint8)
    return norm


def _apply_clahe(gray: np.ndarray, clip_limit: float = 2.2, grid: int = 8) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid))
    return clahe.apply(gray)


def _sauvola_soft_gray(gray: np.ndarray, window: int = 35, k: float = 0.22) -> np.ndarray:
    """Soft local adaptive Sauvola enhancement (blended with normalized grayscale to keep stroke edges smooth)."""
    win = window if window % 2 == 1 else window + 1
    g_f = gray.astype(np.float32)
    mean = cv2.boxFilter(g_f, ddepth=-1, ksize=(win, win), normalize=True)
    sq_mean = cv2.boxFilter(g_f * g_f, ddepth=-1, ksize=(win, win), normalize=True)
    std = np.sqrt(np.maximum(sq_mean - mean * mean, 0.0))
    thresh = mean * (1.0 + k * ((std / 128.0) - 1.0))
    bin_img = np.where(g_f < thresh, 0, 255).astype(np.uint8)
    # Blend 60% Sauvola + 40% normalized grayscale so neural HTR (Kraken) retains anti-aliased stroke info
    return cv2.addWeighted(bin_img, 0.60, gray, 0.40, 0)


def apply_preprocess_recipe(
    image_path: Path,
    out_path: Path,
    recipe: str = "bg_div_L_clahe",
    rotation_deg: int = 0,
    deskew: bool = True,
    mirror: bool = False,
) -> PreprocessResult:
    """Apply a named manuscript preprocessing recipe and save PNG to `out_path`.

    `mirror=True` flips the fragment horizontally - recovers mirror-image ink offsets / show-through text
    (e.g. Bodl. MS heb. d 66/49, whose only legible writing is a mirrored offset of a facing leaf).
    """
    bgr = _read_bgr(image_path)
    if mirror:
        bgr = cv2.flip(bgr, 1)
    orig_h, orig_w = bgr.shape[:2]

    if recipe == "raw" and rotation_deg == 0:
        _write_png(bgr, out_path)
        return PreprocessResult(
            image_path=out_path,
            recipe="raw",
            orig_w=orig_w,
            orig_h=orig_h,
            out_w=orig_w,
            out_h=orig_h,
        )

    # 1. Isolate foreground fragment
    x0, y0, x1, y1 = isolate_fragment_bbox(bgr)
    cropped = bgr[y0:y1, x0:x1]

    # Optional 90/180/270 rotation rescue
    if rotation_deg == 90:
        cropped = cv2.rotate(cropped, cv2.ROTATE_90_CLOCKWISE)
    elif rotation_deg == 180:
        cropped = cv2.rotate(cropped, cv2.ROTATE_180)
    elif rotation_deg == 270:
        cropped = cv2.rotate(cropped, cv2.ROTATE_90_COUNTERCLOCKWISE)

    # 2. Gentle deskew
    deskew_deg = 0.0
    if deskew and recipe != "raw":
        gray_probe = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        deskew_deg = estimate_small_skew_angle(gray_probe)
        if abs(deskew_deg) >= 0.75:
            cropped = _rotate_bound_gentle(cropped, deskew_deg)

    # 3. Apply specific imaging transform
    if recipe == "raw" or recipe == "crop_deskew":
        out_img = cropped
    elif recipe == "bg_div_L_clahe":
        lab = cv2.cvtColor(cropped, cv2.COLOR_BGR2LAB)
        l_chan = lab[:, :, 0]
        norm_l = _background_division(l_chan)
        out_img = _apply_clahe(norm_l, clip_limit=2.2, grid=8)
    elif recipe == "bg_div_red_clahe":
        # OpenCV stores BGR -> index 2 is Red channel (neutralizes yellow/brown foxing & stains)
        r_chan = cropped[:, :, 2]
        norm_r = _background_division(r_chan)
        out_img = _apply_clahe(norm_r, clip_limit=2.4, grid=8)
    elif recipe == "bilateral_unsharp":
        lab = cv2.cvtColor(cropped, cv2.COLOR_BGR2LAB)
        norm_l = _background_division(lab[:, :, 0])
        enh = _apply_clahe(norm_l, clip_limit=2.0, grid=8)
        den = cv2.bilateralFilter(enh, d=5, sigmaColor=35, sigmaSpace=35)
        blur = cv2.GaussianBlur(den, (0, 0), sigmaX=1.4)
        out_img = cv2.addWeighted(den, 1.45, blur, -0.45, 0)
    elif recipe == "sauvola_soft":
        r_chan = cropped[:, :, 2]
        norm_r = _background_division(r_chan)
        out_img = _sauvola_soft_gray(norm_r, window=35, k=0.22)
    elif recipe == "local_sauvola":
        from rediscover.ocr.layout import enhance_patch_variants

        out_img = enhance_patch_variants(cropped)["variants"]["sauvola_soft"]["image_bgr"][:, :, 0]
    else:
        raise ValueError(f"Unknown preprocess recipe: {recipe!r}. Choose from {PREPROCESS_RECIPES}")

    _write_png(out_img, out_path)
    oh, ow = out_img.shape[:2]
    return PreprocessResult(
        image_path=out_path,
        recipe=recipe,
        crop_x0=x0,
        crop_y0=y0,
        orig_w=orig_w,
        orig_h=orig_h,
        out_w=ow,
        out_h=oh,
        rotation_deg=rotation_deg,
        deskew_deg=deskew_deg,
    )


def build_enhanced_jpeg_bytes(image_path: Path, recipe: str = "bg_div_red_clahe") -> bytes | None:
    """Return JPEG bytes of a stain-removed enhanced view (for dual-view Gemini Vision escalation)."""
    try:
        bgr = _read_bgr(image_path)
        x0, y0, x1, y1 = isolate_fragment_bbox(bgr)
        cropped = bgr[y0:y1, x0:x1]
        if recipe == "bg_div_red_clahe":
            norm = _background_division(cropped[:, :, 2])
            out = _apply_clahe(norm, clip_limit=2.4, grid=8)
        else:
            lab = cv2.cvtColor(cropped, cv2.COLOR_BGR2LAB)
            norm = _background_division(lab[:, :, 0])
            out = _apply_clahe(norm, clip_limit=2.2, grid=8)
        return _encode_jpeg_bytes(out, quality=90)
    except Exception:
        return None


def project_page_bboxes_to_original(page: OcrPage, prep: PreprocessResult, original_image_path: Path) -> OcrPage:
    """Map cropped-image ALTO-XML bboxes back onto the original folio scan coordinates."""
    page.image_path = str(original_image_path.resolve())
    if prep.rotation_deg != 0 or getattr(prep, "mirror", False):
        # When rotated 90/180/270, original-image axis-aligned bboxes are ambiguous; leave crop offset unshifted
        return page
    dx, dy = prep.crop_x0, prep.crop_y0
    if dx == 0 and dy == 0:
        return page
    for ln in page.lines:
        if ln.bbox and len(ln.bbox) == 4:
            ln.bbox = [ln.bbox[0] + dx, ln.bbox[1] + dy, ln.bbox[2] + dx, ln.bbox[3] + dy]
        for w in ln.words:
            if w.bbox and len(w.bbox) == 4:
                w.bbox = [w.bbox[0] + dx, w.bbox[1] + dy, w.bbox[2] + dx, w.bbox[3] + dy]
    return page


def score_ocr_page_unsupervised(page: OcrPage, script: str = "arabic") -> float:
    """Objective unsupervised quality score for selecting the best preprocessed OCR variant.

    Rewards: coherent multi-character words in the expected script + higher CTC confidence + multi-line yield.
    Penalizes: empty/tiny yields and fragmented 1-char gibberish storms.
    """
    text = (page.text or "").strip()
    if not text:
        return 0.0
    toks = text.split()
    if not toks:
        return 0.0

    if script.lower() in {"auto", "mixed", "unclear", ""}:
        pat = max(_SCRIPT_CHAR_RE.values(), key=lambda p: len(p.findall(text)))
    else:
        pat = _SCRIPT_CHAR_RE.get(script.lower(), _SCRIPT_CHAR_RE["arabic"])
    script_chars = len(pat.findall(text))
    non_space = max(1, len(re.sub(r"\s+", "", text)))
    script_ratio = script_chars / non_space

    # Count UNIQUE plausible words (>= 2 script letters) vs 1-char noise fragments & duplicate-line loops!
    good_toks = [t for t in toks if len(pat.findall(t)) >= 2 and "[?]" not in t]
    unique_good_words = len(set(good_toks))
    tiny_words = sum(1 for t in toks if len(t) == 1)
    tiny_penalty = max(0.35, 1.0 - (tiny_words / max(1, len(toks))))

    # Penalize VLM repetition loops where the same line repeats 3+ times
    clean_lines = [ln.text.strip() for ln in page.lines if ln.text and ln.text.strip()]
    if len(clean_lines) >= 3:
        line_diversity = len(set(clean_lines)) / float(len(clean_lines))
        rep_penalty = max(0.25, line_diversity ** 1.3)
    else:
        rep_penalty = 1.0

    conf = max(0.05, float(page.confidence or 0.0))
    # Log-dampened UNIQUE word yield * confidence * script purity * anti-fragmentation * anti-repetition
    score = math.log1p(unique_good_words) * (0.45 + 0.55 * conf) * (0.25 + 0.75 * script_ratio) * tiny_penalty * rep_penalty
    # Extra credit for finding >= 3 distinct lines
    if len(set(clean_lines)) >= 3:
        score *= 1.12
    return round(score, 4)


def _variant_score(page: OcrPage, script: str) -> float:
    """Prefer the corpus-lexicon score (validated vs GT, rho 0.79-0.95); fall back to the generic score."""
    if script in {"hebrew", "arabic"}:
        try:
            from rediscover.ocr.lexicon import lexical_page_score, load_pgp_lexicon

            if load_pgp_lexicon(script):
                # tiny generic term breaks ties between zero-hit variants
                return lexical_page_score(page.text, page.confidence, script) + 0.01 * score_ocr_page_unsupervised(page, script)
        except Exception:
            pass
    return score_ocr_page_unsupervised(page, script=script)


def run_best_preprocessed_ocr(
    image_path: Path,
    transcribe_fn: Callable[[Path], OcrPage],
    script: str = "arabic",
    recipes: tuple[str, ...] = AUTO_CANDIDATE_RECIPES,
    try_orientation_rescue: bool = True,
    try_mirror_rescue: bool = True,
) -> tuple[OcrPage, dict[str, Any]]:
    """Run candidate preprocessing recipes and select the highest-scoring transcription automatically."""
    import tempfile

    best_page: OcrPage | None = None
    best_prep: PreprocessResult | None = None
    best_score = -1.0
    trials: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        for rec in recipes:
            out_png = tmp_dir / f"{rec}.png"
            try:
                prep = apply_preprocess_recipe(image_path, out_png, recipe=rec)
                page = transcribe_fn(prep.image_path)
                sc = _variant_score(page, script)
                trials.append(
                    {
                        "recipe": rec,
                        "rotation_deg": 0,
                        "score": sc,
                        "lines": len(page.lines),
                        "words": len((page.text or "").split()),
                        "confidence": page.confidence,
                    }
                )
                if sc > best_score:
                    best_score = sc
                    best_page = page
                    best_prep = prep
            except Exception as exc:
                trials.append({"recipe": rec, "rotation_deg": 0, "score": 0.0, "error": str(exc)})

        # Orientation rescue: trigger if OpenCV detects vertical text lines (90°/270°) OR yield/score is weak
        best_words = len((best_page.text or "").split()) if best_page else 0
        try:
            probe_bgr = _read_bgr(image_path)
            px0, py0, px1, py1 = isolate_fragment_bbox(probe_bgr)
            axis_info = detect_text_axis_orientation(probe_bgr[py0:py1, px0:px1])
        except Exception:
            axis_info = {"axis": "ambiguous", "suggest_90_270": False}

        probe_angles: list[int] = []
        if try_orientation_rescue:
            if axis_info.get("suggest_90_270"):
                probe_angles = [90, 270, 180]
            elif best_words < 8 or best_score < 1.35:
                probe_angles = [90, 180, 270]

        for deg in probe_angles:
            out_png = tmp_dir / f"rot_{deg}.png"
            try:
                prep = apply_preprocess_recipe(image_path, out_png, recipe="bg_div_L_clahe", rotation_deg=deg)
                page = transcribe_fn(prep.image_path)
                sc = _variant_score(page, script)
                trials.append(
                    {
                        "recipe": "bg_div_L_clahe",
                        "rotation_deg": deg,
                        "score": sc,
                        "lines": len(page.lines),
                        "words": len((page.text or "").split()),
                        "confidence": page.confidence,
                    }
                )
                if sc > best_score:
                    best_score = sc
                    best_page = page
                    best_prep = prep
            except Exception as exc:
                trials.append({"recipe": "bg_div_L_clahe", "rotation_deg": deg, "score": 0.0, "error": str(exc)})

        # Mirror rescue: ink offsets / show-through leave mirror-image writing. Only triggered when nothing
        # lexically plausible was read; a mirrored read of normal text scores far lower, so it never wins wrongly.
        if try_mirror_rescue and script in {"hebrew", "arabic"} and best_page is not None:
            try:
                from rediscover.ocr.lexicon import lexicon_hits

                weak = lexicon_hits(best_page.text, script)["lex3"] < 5
            except Exception:
                weak = False
            if weak:
                out_png = tmp_dir / "mirror.png"
                try:
                    prep = apply_preprocess_recipe(image_path, out_png, recipe="local_sauvola", mirror=True)
                    prep.mirror = True  # type: ignore[attr-defined]
                    page = transcribe_fn(prep.image_path)
                    sc = _variant_score(page, script)
                    trials.append({"recipe": "local_sauvola", "mirror": True, "score": sc, "lines": len(page.lines),
                                   "words": len((page.text or "").split()), "confidence": page.confidence})
                    if sc > best_score:
                        best_score, best_page, best_prep = sc, page, prep
                        best_page.damage_notes = f"{best_page.damage_notes} [mirror-image text recovered]".strip()
                except Exception as exc:
                    trials.append({"recipe": "local_sauvola", "mirror": True, "score": 0.0, "error": str(exc)})

    if best_page is None or best_prep is None:
        # Fallback to raw image directly
        best_page = transcribe_fn(image_path)
        meta = {"selected_recipe": "raw", "rotation_deg": 0, "score": 0.0, "trials": trials}
        return best_page, meta

    project_page_bboxes_to_original(best_page, best_prep, original_image_path=image_path)
    tag = f"[preprocess={best_prep.recipe}" + (f", rot={best_prep.rotation_deg}°" if best_prep.rotation_deg else "") + f", score={best_score:.2f}]"
    best_page.damage_notes = f"{best_page.damage_notes} {tag}".strip()
    return best_page, {
        "selected_recipe": best_prep.recipe,
        "rotation_deg": best_prep.rotation_deg,
        "deskew_deg": best_prep.deskew_deg,
        "crop_offset": [best_prep.crop_x0, best_prep.crop_y0],
        "score": best_score,
        "trials": trials,
    }
