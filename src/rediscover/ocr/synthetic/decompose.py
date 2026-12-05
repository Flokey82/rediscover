"""Optical Beer-Lambert / Kubelka-Munk ink-substrate decomposition for existing RGB scans.

Given an existing historical manuscript scan `I(x, y)`, separates:
  - `substrate_smooth`: smooth local paper/parchment reflectance `S(x, y)` in [0, 1]^3
  - `substrate_micro`: high-frequency non-ink substrate fiber/grain optical density
  - `ink_density`: non-negative 3-channel foreground ink optical density `D_ink(x, y)`
  - `ink_alpha`: soft scalar foreground ink probability in [0, 1]

Recomposition uses Beer-Lambert transmission:
    I_out = S' * exp(-(substrate_micro' + ink_density' + extra_density))
which gives near-exact round-trip reconstruction (PSNR > 48 dB) on unmodified layers while
enabling physically independent ink washout, rubrication, verso bleed-through, and staining.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from rediscover.ocr.layout import compute_ink_darkness


_EPS = 1.0 / 255.0


@dataclass
class DocumentLayers:
    """Decomposed optical layers of an existing manuscript page (BGR float32)."""

    substrate_smooth: np.ndarray  # (H, W, 3) float32 in [_EPS, 1.0]
    substrate_micro: np.ndarray   # (H, W, 3) float32 signed optical density residual (paper grain)
    ink_density: np.ndarray       # (H, W, 3) float32 >= 0 foreground ink optical density
    ink_alpha: np.ndarray         # (H, W) float32 in [0, 1] soft foreground ink mask
    parchment_mask: np.ndarray    # (H, W) uint8 (255 = document, 0 = mat/background)
    extra_density: np.ndarray     # (H, W, 3) float32 additive stain/bleed/stamp optical density

    def copy(self) -> "DocumentLayers":
        return DocumentLayers(
            substrate_smooth=self.substrate_smooth.copy(),
            substrate_micro=self.substrate_micro.copy(),
            ink_density=self.ink_density.copy(),
            ink_alpha=self.ink_alpha.copy(),
            parchment_mask=self.parchment_mask.copy(),
            extra_density=self.extra_density.copy(),
        )


def _estimate_smooth_substrate(
    img_f: np.ndarray,
    ink_alpha: np.ndarray,
    parchment_mask: np.ndarray,
) -> np.ndarray:
    """Estimate smooth local paper/parchment reflectance S(x, y) without text-halo bias."""
    h, w = img_f.shape[:2]
    # Work at <= 640px max dimension for fast, smooth morphological/normalized background fit
    scale = min(1.0, 640.0 / float(max(h, w)))
    sh = max(24, int(round(h * scale)))
    sw = max(24, int(round(w * scale)))
    sm = cv2.resize(img_f, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_f
    sm_ink = cv2.resize(ink_alpha, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else ink_alpha
    sm_mask = (
        (cv2.resize(parchment_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
        if scale < 1.0
        else (parchment_mask > 0).astype(np.float32)
    )

    # Weight pixels strongly away from foreground ink so dense text blocks don't pull S downward
    bg_weight = np.clip(1.0 - sm_ink * 2.4, 0.02, 1.0) * np.maximum(sm_mask, 0.05)

    # Also compute morphological closing upper envelope as fallback for ultra-dense ink regions
    k_morph = max(7, int(round(min(sh, sw) * 0.032)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_morph, k_morph))
    sigma = max(7.0, min(sh, sw) * 0.028)

    w_blur = cv2.GaussianBlur(bg_weight, (0, 0), sigmaX=sigma)
    sub_sm = np.empty_like(sm)
    for c in range(3):
        ch = sm[:, :, c]
        num = cv2.GaussianBlur(ch * bg_weight, (0, 0), sigmaX=sigma)
        norm_bg = num / np.maximum(w_blur, 1e-4)
        closed = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, kernel)
        closed = cv2.GaussianBlur(closed, (0, 0), sigmaX=max(3.0, sigma * 0.5))
        # Take soft blend biased toward brighter non-ink estimate where ink was thick
        sub_sm[:, :, c] = np.maximum(norm_bg, 0.92 * closed)

    sub = cv2.resize(sub_sm, (w, h), interpolation=cv2.INTER_LINEAR) if scale < 1.0 else sub_sm
    return np.clip(sub, _EPS, 1.0).astype(np.float32)


def decompose_document(
    bgr: np.ndarray,
    parchment_mask: np.ndarray | None = None,
) -> DocumentLayers:
    """Decompose an RGB/BGR manuscript scan into independent substrate and ink optical layers."""
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 BGR image, got shape {bgr.shape}")

    h, w = bgr.shape[:2]
    if parchment_mask is None:
        pmask = np.full((h, w), 255, dtype=np.uint8)
    else:
        pmask = (parchment_mask > 0).astype(np.uint8) * 255

    # Chromaticity-aware soft ink map (handles both dark carbon/iron-gall AND red rubrication).
    # For 4K-7K archival scans, estimate ink_raw at <=1600px max dim to avoid giant O(sigma) blurs!
    sc_ink = min(1.0, 1600.0 / float(max(h, w)))
    if sc_ink < 1.0:
        ih, iw = max(64, int(round(h * sc_ink))), max(64, int(round(w * sc_ink)))
        sm_bgr = cv2.resize(bgr, (iw, ih), interpolation=cv2.INTER_AREA)
        sm_pm = cv2.resize(pmask, (iw, ih), interpolation=cv2.INTER_NEAREST)
        ink_sm = compute_ink_darkness(sm_bgr, sm_pm if int((sm_pm > 0).sum()) > 200 else None)
        ink_raw = cv2.resize(ink_sm, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        ink_raw = compute_ink_darkness(bgr, pmask if int((pmask > 0).sum()) > 200 else None)
    # Build soft ramp so subtle paper texture stays in substrate_micro while genuine strokes live in ink_density
    # Adaptive floor anchored just above median background darkness
    valid = ink_raw[pmask > 0] if int((pmask > 0).sum()) > 200 else ink_raw.ravel()
    p50 = float(np.percentile(valid, 50)) if valid.size else 0.02
    p95 = float(np.percentile(valid, 95)) if valid.size else 0.25
    lo_thr = max(0.04, p50 + 0.03)
    hi_thr = max(lo_thr + 0.08, min(0.32, p95 * 0.72))
    ink_alpha = np.clip((ink_raw - lo_thr) / max(1e-4, hi_thr - lo_thr), 0.0, 1.0).astype(np.float32)
    # Smooth slightly to avoid harsh pixel-level seams when rubricating or fading strokes
    ink_alpha = cv2.GaussianBlur(ink_alpha, (3, 3), sigmaX=0.6)

    img_f = np.clip(bgr.astype(np.float32) / 255.0, _EPS, 1.0)
    substrate_smooth = _estimate_smooth_substrate(img_f, ink_alpha, pmask)

    # Exact total optical density relative to smooth substrate: I = S * exp(-D_total)
    total_density = -np.log(np.clip(img_f, _EPS, 1.0) / np.clip(substrate_smooth, _EPS, 1.0))

    # Split total density into non-negative foreground ink density and signed substrate micro-texture
    pos_density = np.maximum(total_density, 0.0)
    alpha3 = ink_alpha[:, :, None]
    ink_density = (pos_density * alpha3).astype(np.float32)
    substrate_micro = (total_density - ink_density).astype(np.float32)

    return DocumentLayers(
        substrate_smooth=substrate_smooth,
        substrate_micro=substrate_micro,
        ink_density=ink_density,
        ink_alpha=ink_alpha,
        parchment_mask=pmask,
        extra_density=np.zeros((h, w, 3), dtype=np.float32),
    )


def compose_document(layers: DocumentLayers) -> np.ndarray:
    """Recompose modified optical layers back into a uint8 BGR image."""
    total_density = layers.substrate_micro + layers.ink_density + layers.extra_density
    # Clamp exponent to avoid overflow on extreme negative micro-density
    total_density = np.clip(total_density, -2.5, 8.0)
    out_f = layers.substrate_smooth * np.exp(-total_density)
    return np.clip(np.round(out_f * 255.0), 0.0, 255.0).astype(np.uint8)
