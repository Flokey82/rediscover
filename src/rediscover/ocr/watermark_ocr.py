"""OCR-Only Transient Watermark Detection & Suppression for Archival HTR/OCR.

================================================================================
IMPORTANT RIGHTS, ETHICS & PROVENANCE NOTICE — READ BEFORE USE
================================================================================
THIS MODULE IS STRICTLY FOR TRANSIENT OCR/HTR PREPROCESSING ONLY.
DO NOT USE THIS MODULE TO BYPASS COPYRIGHT, LICENSING TERMS, INSTITUTIONAL
ACCESS RESTRICTIONS, OR ARCHIVAL RIGHTS, AND NEVER SAVE, PUBLISH, OR
REDISTRIBUTE WATERMARK-STRIPPED COPIES OF ARCHIVAL IMAGES.

Purpose:
  Many digitized historical archives overlay semi-transparent institutional
  watermarks directly across manuscript text lines. Those overlays break
  baseline layout segmenters (e.g. Kraken BLLA) and degrade handwritten text
  recognition (HTR). This module suppresses repeating overlays *solely* inside
  transient in-memory arrays or auto-deleted temporary files passed to OCR/HTR
  models, while keeping original archival files untouched and recording
  `ocr_watermark_suppressed: true` in OCR provenance metadata.

Three-Tier Architecture:
  - Tier 0 (`inspect_pdf_overlay_watermark`, `iter_pdf_primary_pages_for_ocr`):
      Layer-aware transient PDF reading when a scanned PDF stores primary page
      rasters (e.g. `JPXDecode`) separately from a repeated overlay XObject
      (e.g. a single `DCTDecode` watermark seal).
  - Tier 1 (`estimate_multipage_watermark_template`, `suppress_watermark_from_template`):
      Unsupervised multi-page statistical template estimation (per-pixel median
      of background-normalized residuals + cross-page MAD consistency gate +
      high-pass illumination separation). Isolates any static repeating baked-in
      watermark across >= 5 pages with zero hardcoded logos and suppresses it
      with ink-preserving inversion.
  - Tier 2 (`detect_and_suppress_single_page_watermark_for_ocr`):
      Conservative single-page fallback for standalone warm-paper archival scans
      with a neutral-grey digital watermark overlay.
  - Transient Guard (`transient_ocr_watermark_view`):
      Context manager that writes a temporary PNG strictly for an OCR engine
      call and deletes it automatically on exit.
================================================================================
"""

from __future__ import annotations

import io
import re
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import cv2
import numpy as np
from PIL import Image

OCR_ONLY_WATERMARK_NOTICE: str = (
    "WARNING — STRICTLY FOR TRANSIENT OCR/HTR PREPROCESSING ONLY: "
    "Watermark suppression is performed solely in temporary buffers fed to OCR/HTR "
    "engines so overlay graphics do not break text segmentation or recognition. "
    "NOT to be used to bypass copyright, licensing, or institutional rights; "
    "never save, publish, or redistribute watermark-stripped archival images."
)


@dataclass
class WatermarkDetectionReport:
    """Structured diagnostic and provenance record for OCR-only watermark handling."""

    detected: bool
    method: str = "none"
    confidence: float = 0.0
    area_ratio: float = 0.0
    mean_strength: float = 0.0
    pages_sampled: int = 0
    notes: str = ""
    rights_notice: str = OCR_ONLY_WATERMARK_NOTICE

    def to_provenance_dict(self) -> dict[str, Any]:
        return {
            "ocr_watermark_suppressed": bool(self.detected),
            "watermark_detection_method": self.method,
            "watermark_confidence": round(float(self.confidence), 4),
            "watermark_area_ratio": round(float(self.area_ratio), 4),
            "watermark_mean_strength": round(float(self.mean_strength), 2),
            "watermark_pages_sampled": int(self.pages_sampled),
            "watermark_notes": self.notes,
            "rights_notice": self.rights_notice,
        }


@dataclass
class WatermarkTemplate:
    """Estimated repeating watermark residual template for transient multi-page OCR."""

    report: WatermarkDetectionReport
    residual_bgr: np.ndarray  # float32 (H, W, 3) high-pass watermark delta in BGR space
    mask: np.ndarray  # float32 (H, W) soft mask in [0.0, 1.0]
    canvas_size: tuple[int, int]  # (W, H)


# ---------------------------------------------------------------------------
# Internal imaging helpers
# ---------------------------------------------------------------------------


def _read_bgr_robust(image_path: Path) -> np.ndarray:
    buf = np.fromfile(str(image_path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {image_path}")
    return img


def _estimate_paper_background_bgr(bgr: np.ndarray, kernel_frac: float = 0.14) -> np.ndarray:
    """Estimate smooth local paper envelope per channel without absorbing ink or bright watermarks.

    Clamps dark ink strokes (below 35th percentile) and bright highlights/white watermarks (above
    80th percentile) to the page median before applying a large-radius smooth illumination blur.
    """
    h, w = bgr.shape[:2]
    scale = min(1.0, 240.0 / max(1, max(h, w)))
    sh, sw = max(16, int(round(h * scale))), max(16, int(round(w * scale)))
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr

    k = int(max(21, min(91, round(min(sh, sw) * kernel_frac))))
    if k % 2 == 0:
        k += 1
    chans = []
    for c in range(3):
        ch = small[:, :, c].astype(np.float32)
        p35, p55, p80 = np.percentile(ch, [35.0, 55.0, 80.0])
        # Replace extreme dark ink and extreme bright white overlays with mid-paper estimate
        trimmed = np.where((ch < p35) | (ch > p80), p55, ch).astype(np.float32)
        smooth = cv2.GaussianBlur(trimmed, (k, k), 0)
        chans.append(smooth)
    bg_small = np.stack(chans, axis=2)
    if scale < 1.0:
        return cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return bg_small.astype(np.float32)


def _highpass_residual(residual_bgr: np.ndarray, blur_frac: float = 0.16) -> np.ndarray:
    """Remove slow page-wide illumination/vignette gradients while keeping structured watermark strokes."""
    h, w = residual_bgr.shape[:2]
    k = int(max(41, min(201, round(min(h, w) * blur_frac))))
    if k % 2 == 0:
        k += 1
    low = cv2.GaussianBlur(residual_bgr, (k, k), 0)
    return residual_bgr - low


# ---------------------------------------------------------------------------
# Tier 0: PDF Layer-Aware Transient Page Extraction (OCR-Only)
# ---------------------------------------------------------------------------


def _extract_pdf_filter_streams(pdf_bytes: bytes, filter_token: bytes) -> list[bytes]:
    """Extract raw compressed byte payloads for all streams matching `filter_token`."""
    streams: list[bytes] = []
    pos = 0
    while True:
        idx = pdf_bytes.find(filter_token, pos)
        if idx == -1:
            break
        s_start = pdf_bytes.find(b"stream", idx)
        if s_start == -1:
            break
        s_start += 6
        if pdf_bytes[s_start : s_start + 2] == b"\r\n":
            s_start += 2
        elif pdf_bytes[s_start : s_start + 1] in (b"\n", b"\r"):
            s_start += 1
        s_end = pdf_bytes.find(b"endstream", s_start)
        if s_end == -1:
            break
        streams.append(pdf_bytes[s_start:s_end].rstrip(b"\r\n"))
        pos = s_end + 9
    return streams


def inspect_pdf_overlay_watermark(pdf_path: Path | str) -> WatermarkDetectionReport:
    """Inspect a scanned PDF to detect whether an overlay watermark XObject sits on a separate layer.

    Many archival PDFs embed one primary raster image per page (e.g. `N` `JPXDecode` scans)
    and stamp a single repeated overlay image XObject (e.g. 1 `DCTDecode` library seal) on top.
    Detecting this allows transient OCR reading of the underlying page scan without pixel artifacts.
    """
    p = Path(pdf_path)
    raw = p.read_bytes()
    n_pages = len(re.findall(rb"/Type\s*/Page\b(?!s)", raw))
    n_jpx = len(re.findall(rb"/JPXDecode", raw))
    n_dct = len(re.findall(rb"/DCTDecode", raw))
    n_jbig = len(re.findall(rb"/JBIG2Decode", raw))

    if n_pages >= 2 and n_jpx == n_pages and 1 <= n_dct <= 3:
        return WatermarkDetectionReport(
            detected=True,
            method="pdf_overlay_layer",
            confidence=0.95,
            area_ratio=0.0,
            mean_strength=0.0,
            pages_sampled=n_pages,
            notes=(
                f"PDF contains {n_jpx} primary JPXDecode page scans plus {n_dct} separate "
                "DCTDecode overlay XObject(s). Transient OCR can read the primary page streams directly."
            ),
        )
    if n_pages >= 2 and n_dct == n_pages + 1 and n_jpx == 0:
        return WatermarkDetectionReport(
            detected=True,
            method="pdf_overlay_layer",
            confidence=0.75,
            area_ratio=0.0,
            mean_strength=0.0,
            pages_sampled=n_pages,
            notes=(
                f"PDF contains {n_dct} DCTDecode streams for {n_pages} pages (likely 1 shared overlay XObject). "
                "Verify with multi-page template check if watermark is rasterized."
            ),
        )
    return WatermarkDetectionReport(
        detected=False,
        method="none",
        confidence=0.0,
        pages_sampled=n_pages,
        notes=(
            f"No separate PDF watermark overlay layer detected "
            f"(pages={n_pages}, JPX={n_jpx}, DCT={n_dct}, JBIG2={n_jbig}). "
            "Use multi-page template estimation if a baked-in watermark is present."
        ),
    )


def iter_pdf_primary_pages_for_ocr(
    pdf_path: Path | str,
    page_indices: Sequence[int] | None = None,
) -> Iterator[tuple[int, np.ndarray, WatermarkDetectionReport]]:
    """Yield `(1-based page_num, bgr_array, report)` strictly in memory for transient OCR.

    IMPORTANT: Strictly for transient OCR/HTR preprocessing — never persist stripped
    archival copies for redistribution or rights circumvention.

    `page_indices`: optional 0-based page indices to decode (defaults to all pages).
    """
    p = Path(pdf_path)
    report = inspect_pdf_overlay_watermark(p)
    raw = p.read_bytes()

    jpx_streams = _extract_pdf_filter_streams(raw, b"/JPXDecode")
    if jpx_streams:
        streams = jpx_streams
    else:
        streams = _extract_pdf_filter_streams(raw, b"/DCTDecode")
        if not streams:
            raise ValueError(f"No supported JPXDecode or DCTDecode page streams found in {p.name}")

    n_total = len(streams)
    indices = list(range(n_total)) if page_indices is None else [i for i in page_indices if 0 <= i < n_total]

    for idx in indices:
        im = Image.open(io.BytesIO(streams[idx])).convert("RGB")
        rgb = np.asarray(im, dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        yield idx + 1, bgr, report


# ---------------------------------------------------------------------------
# Tier 1: Multi-Page Statistical Template Watermark Detection & Suppression
# ---------------------------------------------------------------------------


def estimate_multipage_watermark_template(
    pages_bgr: Sequence[np.ndarray],
    *,
    template_max_dim: int = 960,
    max_samples: int = 24,
    min_pages: int = 5,
    min_strength: float = 7.5,
    min_area_ratio: float = 0.0025,
    max_area_ratio: float = 0.55,
    border_margin_frac: float = 0.03,
) -> WatermarkTemplate:
    """Detect and estimate a static repeating baked-in watermark across multiple pages.

    Works completely unsupervised (no hardcoded library logos):
      1. Resizes a balanced sample of pages to a shared normalized template grid.
      2. Subtracts each page's local smooth paper envelope (`D_k = I_k - B_k`).
      3. Computes per-pixel median (`D_med`) and MAD (`D_mad`) across pages:
         moving manuscript ink cancels out (`D_med ≈ 0`), while static repeating
         overlays survive with high magnitude and low cross-page variance.
      4. High-pass filters `D_med` so gentle page shading/vignetting is never confused
         with a watermark, and masks out outer scanner borders.
    """
    n_in = len(pages_bgr)
    if n_in == 0:
        raise ValueError("pages_bgr must contain at least one page image")

    # Determine canonical canvas size from median aspect ratio
    shapes = [(img.shape[1], img.shape[0]) for img in pages_bgr]
    med_w = float(np.median([s[0] for s in shapes]))
    med_h = float(np.median([s[1] for s in shapes]))
    scale = min(1.0, float(template_max_dim) / max(1.0, max(med_w, med_h)))
    tw = max(64, int(round(med_w * scale)))
    th = max(64, int(round(med_h * scale)))

    empty_res = np.zeros((th, tw, 3), dtype=np.float32)
    empty_mask = np.zeros((th, tw), dtype=np.float32)

    if n_in < min_pages:
        rep = WatermarkDetectionReport(
            detected=False,
            method="multipage_median_template",
            confidence=0.0,
            pages_sampled=n_in,
            notes=f"Need at least {min_pages} pages for statistical multi-page estimation (got {n_in}).",
        )
        return WatermarkTemplate(report=rep, residual_bgr=empty_res, mask=empty_mask, canvas_size=(tw, th))

    # Evenly sample up to `max_samples` pages
    if n_in > max_samples:
        pick_idx = np.linspace(0, n_in - 1, max_samples, dtype=int).tolist()
        sampled = [pages_bgr[i] for i in pick_idx]
    else:
        sampled = list(pages_bgr)

    residuals: list[np.ndarray] = []
    for img in sampled:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        resized = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        bg = _estimate_paper_background_bgr(resized)
        residuals.append(resized.astype(np.float32) - bg)

    stack = np.stack(residuals, axis=0)  # (K, th, tw, 3)
    med = np.median(stack, axis=0).astype(np.float32)
    mad = np.median(np.abs(stack - med[None, ...]), axis=0).astype(np.float32)

    # High-pass filter to eliminate broad page-wide illumination/gutter gradients
    hp = _highpass_residual(med, blur_frac=0.16)

    # Magnitude across BGR channels + cross-page stability check
    mag = np.max(np.abs(hp), axis=2)  # (th, tw)
    mad_max = np.mean(mad, axis=2)
    # Static overlay pixels have strong median shift AND low cross-page MAD
    snr = mag / (mad_max + 2.5)

    # Exclude outer border where book spine / scanner edges naturally repeat across pages
    interior = np.ones((th, tw), dtype=bool)
    my = max(2, int(round(th * border_margin_frac)))
    mx = max(2, int(round(tw * border_margin_frac)))
    interior[:my, :] = False
    interior[-my:, :] = False
    interior[:, :mx] = False
    interior[:, -mx:] = False

    raw_mask = interior & (mag >= float(min_strength)) & (snr >= 1.15)
    raw_u8 = raw_mask.astype(np.uint8) * 255

    # Remove isolated 1-2px sensor noise while preserving fine watermark typography/seals
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean_u8 = cv2.morphologyEx(raw_u8, cv2.MORPH_OPEN, k_open)

    # Keep only coherent support (drop tiny disconnected speckles < 12 px)
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(clean_u8, connectivity=8)
    kept = np.zeros_like(clean_u8)
    for lbl in range(1, num_lbl):
        if stats[lbl, cv2.CC_STAT_AREA] >= 12:
            kept[labels == lbl] = 255

    interior_pixels = float(np.sum(interior))
    active_pixels = float(np.sum(kept > 0))
    area_ratio = active_pixels / max(1.0, interior_pixels)

    if active_pixels < 60 or area_ratio < min_area_ratio or area_ratio > max_area_ratio:
        rep = WatermarkDetectionReport(
            detected=False,
            method="multipage_median_template",
            confidence=0.0,
            area_ratio=area_ratio,
            mean_strength=float(np.mean(mag[kept > 0])) if active_pixels > 0 else 0.0,
            pages_sampled=len(sampled),
            notes=(
                f"No coherent repeating watermark template detected across {len(sampled)} pages "
                f"(area_ratio={area_ratio:.4f})."
            ),
        )
        return WatermarkTemplate(report=rep, residual_bgr=empty_res, mask=empty_mask, canvas_size=(tw, th))

    # Dilate slightly and feather mask edges so suppression has zero hard boundary seams
    dilated = cv2.dilate(kept, k_dilate, iterations=1)
    soft_mask = cv2.GaussianBlur(dilated.astype(np.float32) / 255.0, (7, 7), 0)
    soft_mask = np.clip(soft_mask, 0.0, 1.0)
    soft_mask[~interior] = 0.0

    # Use full median shift `med` inside the detected soft support (keeps broad seal bodies
    # at full amplitude while strictly zeroing everything outside the watermark mask)
    template_res = med * soft_mask[:, :, None]

    mean_strength = float(np.mean(mag[kept > 0]))
    mean_snr = float(np.mean(snr[kept > 0]))
    # Confidence rises with both mean strength and cross-page SNR stability
    conf = float(np.clip(0.35 * min(1.0, mean_strength / 25.0) + 0.65 * min(1.0, mean_snr / 3.5), 0.0, 0.99))

    rep = WatermarkDetectionReport(
        detected=True,
        method="multipage_median_template",
        confidence=conf,
        area_ratio=area_ratio,
        mean_strength=mean_strength,
        pages_sampled=len(sampled),
        notes=(
            f"Detected static repeating watermark across {len(sampled)} pages "
            f"(area={area_ratio * 100:.1f}%, mean_shift={mean_strength:.1f}/255, SNR={mean_snr:.2f})."
        ),
    )
    return WatermarkTemplate(
        report=rep,
        residual_bgr=template_res.astype(np.float32),
        mask=soft_mask.astype(np.float32),
        canvas_size=(tw, th),
    )


def suppress_watermark_from_template(
    bgr: np.ndarray,
    template: WatermarkTemplate,
    *,
    strength: float = 1.0,
    ink_protect: float = 0.85,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a multi-page `WatermarkTemplate` transiently to a single page for OCR.

    Ink-preserving suppression physics:
      - Where the watermark *darkens* paper (`D_wm < 0`, e.g. grey library seal over cream paper):
        subtracts `D_wm` at full strength on paper pixels (lifting the watermark cleanly back to
        local paper tone) while damping the lift by `ink_protect` on dark manuscript ink strokes
        so real ink is never washed out.
      - Where the watermark *brightens* paper (`D_wm > 0`, e.g. semi-transparent white text):
        subtracts `D_wm` across both paper and washed-out ink strokes to restore contrast.

    Returns `(cleaned_bgr_uint8, provenance_dict)`.
    """
    prov = template.report.to_provenance_dict()
    if not template.report.detected:
        return bgr.copy(), prov

    if bgr.ndim == 2:
        bgr_work = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    else:
        bgr_work = bgr

    h, w = bgr_work.shape[:2]
    res_full = cv2.resize(template.residual_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    mask_full = cv2.resize(template.mask, (w, h), interpolation=cv2.INTER_LINEAR)
    mask_full = np.clip(mask_full, 0.0, 1.0)

    # Estimate local paper luminance to identify dark manuscript ink strokes
    bg = _estimate_paper_background_bgr(bgr_work)
    img_f = bgr_work.astype(np.float32)

    img_gray = cv2.cvtColor(bgr_work, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_gray = (0.114 * bg[:, :, 0] + 0.587 * bg[:, :, 1] + 0.299 * bg[:, :, 2]).astype(np.float32)
    # Ink score: 0 on paper, -> 1 on strong dark ink strokes
    # Compensate for the watermark's own darkening first so dark watermark regions aren't mistaken for ink
    res_gray = 0.114 * res_full[:, :, 0] + 0.587 * res_full[:, :, 1] + 0.299 * res_full[:, :, 2]
    est_paper_under_wm = bg_gray + np.minimum(res_gray, 0.0)
    ink_drop = np.maximum(0.0, est_paper_under_wm - img_gray)
    ink_weight = np.clip(ink_drop / np.maximum(35.0, 0.30 * bg_gray), 0.0, 1.0)

    # Darkening watermark (res < 0): protect dark ink strokes from being lightened
    # Brightening watermark (res > 0): restore full subtraction on both paper and ink
    darken_scale = (1.0 - float(ink_protect) * ink_weight)[:, :, None]
    delta = np.where(res_full < 0.0, res_full * darken_scale, res_full)
    delta *= float(strength) * mask_full[:, :, None]

    cleaned = np.clip(img_f - delta, 0.0, 255.0).astype(np.uint8)
    return cleaned, prov


# ---------------------------------------------------------------------------
# Tier 2: Single-Page Conservative Neutral-Overlay Fallback (OCR-Only)
# ---------------------------------------------------------------------------


def detect_and_suppress_single_page_watermark_for_ocr(
    bgr: np.ndarray,
    *,
    min_area_ratio: float = 0.012,
    max_area_ratio: float = 0.45,
) -> tuple[np.ndarray, WatermarkDetectionReport]:
    """Conservative single-page fallback for standalone aged-paper scans with neutral-grey overlays.

    Designed for the common archival case where aged parchment/paper is warm (sepia/cream,
    CIE Lab `b* > 133`) and a digital library stamps a semi-transparent neutral-grey logo
    (much lower chroma / shifted toward neutral grey, moderate luminance drop 8..52 below paper).

    Strictly gated so clean scans, B&W scans, and non-watermarked warm manuscripts return
    `detected=False` and pass through untouched.
    """
    if bgr.ndim == 2:
        return bgr.copy(), WatermarkDetectionReport(
            detected=False,
            method="single_page_neutral_overlay",
            pages_sampled=1,
            notes="Grayscale image has no chroma separation for single-page watermark detection.",
        )

    h, w = bgr.shape[:2]
    if h < 120 or w < 120:
        return bgr.copy(), WatermarkDetectionReport(
            detected=False,
            method="single_page_neutral_overlay",
            pages_sampled=1,
            notes="Image too small for single-page watermark analysis.",
        )

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # Paper must have distinct warm tone so neutral-grey overlays are chromatically separable
    paper_b_med = float(np.median(b_ch))
    if paper_b_med < 133.5:
        return bgr.copy(), WatermarkDetectionReport(
            detected=False,
            method="single_page_neutral_overlay",
            pages_sampled=1,
            notes=f"Paper is not sufficiently warm-toned (median Lab b*={paper_b_med:.1f} < 133.5); skipping.",
        )

    bg_bgr = _estimate_paper_background_bgr(bgr)
    bg_lab = cv2.cvtColor(np.clip(bg_bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_l, bg_b = bg_lab[:, :, 0], bg_lab[:, :, 2]

    dl = bg_l - l_ch  # positive when darker than paper
    db = bg_b - b_ch  # positive when cooler/more neutral-grey than warm paper
    chroma_a = np.abs(a_ch - 128.0)

    # Interior region (ignore outer 5% scanner edges)
    interior = np.ones((h, w), dtype=bool)
    my, mx = max(4, int(round(h * 0.05))), max(4, int(round(w * 0.05)))
    interior[:my, :] = False
    interior[-my:, :] = False
    interior[:, :mx] = False
    interior[:, -mx:] = False

    # Neutral-grey semi-transparent overlay signature:
    # - Moderately darker than local paper (8..48 Lab L* units — NOT deep dark ink)
    # - Noticeably less yellow/warm than local paper (`db >= 2.8`) and near-neutral `a*`
    cand = interior & (dl >= 8.0) & (dl <= 48.0) & (db >= 2.8) & (chroma_a <= 5.5)
    cand_u8 = cand.astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_OPEN, k3)

    # Keep only sizable connected components or dense graphic cluster
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)
    kept = np.zeros_like(cand_u8)
    for lbl in range(1, num_lbl):
        if stats[lbl, cv2.CC_STAT_AREA] >= 35:
            kept[labels == lbl] = 255

    area_ratio = float(np.sum(kept > 0)) / max(1.0, float(np.sum(interior)))
    if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
        return bgr.copy(), WatermarkDetectionReport(
            detected=False,
            method="single_page_neutral_overlay",
            area_ratio=area_ratio,
            pages_sampled=1,
            notes=(
                f"No large neutral-grey overlay detected on single page "
                f"(candidate area={area_ratio * 100:.2f}%)."
            ),
        )

    # Smoothly lift neutral-overlay pixels toward local paper background
    soft = cv2.GaussianBlur(cv2.dilate(kept, k3, iterations=1).astype(np.float32) / 255.0, (7, 7), 0)
    soft = np.clip(soft, 0.0, 1.0)
    # Protect any dark ink pixel (`dl > 45`) that might touch the dilated mask edge
    ink_guard = np.clip((48.0 - dl) / 14.0, 0.0, 1.0)
    alpha = (soft * ink_guard)[:, :, None]

    img_f = bgr.astype(np.float32)
    cleaned = np.clip(img_f * (1.0 - alpha) + bg_bgr * alpha, 0.0, 255.0).astype(np.uint8)
    mean_dl = float(np.mean(dl[kept > 0]))
    conf = float(np.clip(0.35 + 0.45 * min(1.0, area_ratio / 0.10), 0.0, 0.85))
    rep = WatermarkDetectionReport(
        detected=True,
        method="single_page_neutral_overlay",
        confidence=conf,
        area_ratio=area_ratio,
        mean_strength=mean_dl,
        pages_sampled=1,
        notes=(
            f"Suppressed single-page neutral-grey overlay for OCR "
            f"(area={area_ratio * 100:.1f}%, mean_Lab_L_shift={mean_dl:.1f})."
        ),
    )
    return cleaned, rep


# ---------------------------------------------------------------------------
# Transient OCR-Only Context Manager (Auto-Deletes Temp Buffer on Exit)
# ---------------------------------------------------------------------------


@contextmanager
def transient_ocr_watermark_view(
    image_or_path: Path | str | np.ndarray,
    *,
    template: WatermarkTemplate | None = None,
    single_page_fallback: bool = True,
) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Yield `(temp_png_path, provenance_dict)` strictly for an OCR/HTR call, deleting the file on exit.

    This enforces Rediscover's OCR-only watermark policy: watermark-suppressed views exist
    only inside an ephemeral temporary directory during transcription and are never written
    to permanent archival storage.
    """
    if isinstance(image_or_path, np.ndarray):
        bgr = image_or_path
    else:
        bgr = _read_bgr_robust(Path(image_or_path))

    if template is not None and template.report.detected:
        cleaned, prov = suppress_watermark_from_template(bgr, template)
    elif single_page_fallback:
        cleaned, rep = detect_and_suppress_single_page_watermark_for_ocr(bgr)
        prov = rep.to_provenance_dict()
    else:
        cleaned = bgr
        prov = WatermarkDetectionReport(detected=False, method="none", pages_sampled=1).to_provenance_dict()

    with tempfile.TemporaryDirectory(prefix="rediscover_ocr_wm_") as td:
        out_png = Path(td) / "transient_ocr_input.png"
        ok, enc = cv2.imencode(".png", cleaned)
        if not ok:
            raise RuntimeError("Failed to encode transient OCR PNG")
        out_png.write_bytes(enc.tobytes())
        yield out_png, prov
