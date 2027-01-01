"""Ephemeral in-memory DigiVatLib circular watermark suppressor for Vatican HTR.

Extracts / applies a multi-page median-delta circular watermark template
(Biblioteca Apostolica Vaticana ALL RIGHTS RESERVED ©) strictly in memory
prior to BLLA segmentation and Kraken HTR recognition so that:
  1. Sparse / half-blank / docket folios do not trigger bogus BLLA baselines
     on the circular gray watermark ring.
  2. Dense handwritten strokes crossing the watermark ring remain untouched
     while faint gray stamp contrast is cleanly inverted.

Rights Notice:
  DigiVatLib scans are strictly local research cache (`cache_only_no_image_redistribution`).
  Never save or redistribute watermark-suppressed archival scans publicly — this
  module is exclusively an in-memory OCR preprocessing filter (Layer 1 HTR).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

DEFAULT_TEMPLATE_PATH = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "models"
    / "vatican_wm_template_v2_1600.npz"
)
DEFAULT_BANNER_H_AT_1600 = 72


@dataclass(frozen=True)
class WatermarkSuppressionMeta:
    applied: bool
    scale: float = 1.0
    dx: int = 0
    dy: int = 0
    gain: float = 0.0
    corr: float = 0.0
    banner_crop_y: int = 0
    skipped_reason: str = ""


class VaticanWatermarkSuppressor:
    """In-memory multi-page template inverter for DigiVatLib circular watermarks."""

    def __init__(
        self,
        template_path: str | Path = DEFAULT_TEMPLATE_PATH,
        *,
        min_gain: float = 0.28,
        max_gain: float = 1.45,
        min_corr: float = 0.22,
        banner_crop_frac: float = 0.045,
    ) -> None:
        self.template_path = Path(template_path)
        if not self.template_path.exists():
            raise FileNotFoundError(
                f"Vatican watermark template missing: {self.template_path}"
            )
        data = np.load(self.template_path)
        self._wm_diff = data["wm_diff"].astype(np.float32)    # (1600, 1600, 3) <= 0
        self._wm_ratio = data["wm_ratio"].astype(np.float32)  # (1600, 1600, 3) <= 1
        self._mask = data["mask"].astype(bool)                # (1600, 1600)
        self._keep = (~self._mask).astype(np.float32)
        self._keep_blur = np.maximum(cv2.GaussianBlur(self._keep, (0, 0), 10), 1e-4)
        self._tpl_luma = -self._wm_diff.mean(axis=2)          # >= 0 on stamp strokes
        self.min_gain = float(min_gain)
        self.max_gain = float(max_gain)
        self.min_corr = float(min_corr)
        self.banner_crop_frac = float(banner_crop_frac)

    def _scaled_template(
        self, scale: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if abs(scale - 1.0) < 0.005:
            return (
                self._wm_diff,
                self._wm_ratio,
                self._keep,
                self._keep_blur,
                self._tpl_luma,
            )
        nsz = max(64, int(round(1600 * scale)))
        d_tpl = cv2.resize(self._wm_diff, (nsz, nsz), interpolation=cv2.INTER_LINEAR)
        r_tpl = cv2.resize(self._wm_ratio, (nsz, nsz), interpolation=cv2.INTER_LINEAR)
        m_tpl = (
            cv2.resize(
                self._mask.astype(np.uint8), (nsz, nsz), interpolation=cv2.INTER_NEAREST
            )
            > 0
        )
        k_tpl = (~m_tpl).astype(np.float32)
        kb_tpl = np.maximum(cv2.GaussianBlur(k_tpl, (0, 0), 10), 1e-4)
        t_luma = -d_tpl.mean(axis=2)
        return d_tpl, r_tpl, k_tpl, kb_tpl, t_luma

    def suppress(
        self,
        image: Image.Image,
        *,
        crop_footer: bool = True,
    ) -> tuple[Image.Image, WatermarkSuppressionMeta]:
        """Return an in-memory watermark-suppressed RGB PIL image + diagnostic metadata."""
        im_rgb = image.convert("RGB")
        arr = np.asarray(im_rgb, dtype=np.float32)
        h, w, _ = arr.shape

        # Guard against narrow binding-guard strips (e.g., 397x5000 stubs in DigiVatLib)
        if min(w, h) / max(w, h) < 0.25:
            crop_y = int(h * (1.0 - self.banner_crop_frac)) if crop_footer else h
            out_im = im_rgb.crop((0, 0, w, crop_y)) if crop_footer else im_rgb
            return out_im, WatermarkSuppressionMeta(
                applied=False,
                banner_crop_y=crop_y,
                skipped_reason="narrow_stub_aspect",
            )

        # Estimate bottom DigiVatLib footer height proportionally
        banner_h = max(32, int(round(DEFAULT_BANNER_H_AT_1600 * (w / 1600.0))))
        crop_y = int(h * (1.0 - self.banner_crop_frac)) if crop_footer else h
        h_scan = max(1, h - banner_h)
        scale = min(w, h_scan) / 1600.0
        if scale < 0.35:
            out_im = im_rgb.crop((0, 0, w, crop_y)) if crop_footer else im_rgb
            return out_im, WatermarkSuppressionMeta(
                applied=False,
                scale=round(scale, 3),
                banner_crop_y=crop_y,
                skipped_reason="small_scale",
            )

        _, r_tpl, k_tpl, kb_tpl, t_luma = self._scaled_template(scale)
        bh, bw = t_luma.shape[:2]
        y0_nom = h_scan // 2 - bh // 2
        x0_nom = w // 2 - bw // 2

        # Ink-clipped high-pass alignment so dense handwriting never drags registration
        luma = arr.mean(axis=2)
        hp_luma = luma - cv2.GaussianBlur(luma, (0, 0), 15)
        hp_clip = np.clip(-hp_luma, -5.0, 45.0)
        hp_s = hp_clip[::4, ::4]
        t_s = t_luma[::4, ::4]

        best_dy, best_dx, best_sc = 0, 0, -1e12
        for dy in range(-52, 53, 4):
            for dx in range(-20, 21, 4):
                y0, x0 = y0_nom + dy, x0_nom + dx
                if y0 < 0 or x0 < 0 or y0 + bh > h or x0 + bw > w:
                    continue
                ys0, xs0 = y0 // 4, x0 // 4
                patch = hp_s[ys0 : ys0 + t_s.shape[0], xs0 : xs0 + t_s.shape[1]]
                if patch.shape != t_s.shape:
                    continue
                sc = float((patch * t_s).sum())
                if sc > best_sc:
                    best_sc, best_dy, best_dx = sc, dy, dx

        # 1-pixel refinement around coarse optimum
        best_sc_f = -1e12
        b_dy, b_dx = best_dy, best_dx
        for dy in range(best_dy - 4, best_dy + 5):
            for dx in range(best_dx - 4, best_dx + 5):
                y0, x0 = y0_nom + dy, x0_nom + dx
                if y0 < 0 or x0 < 0 or y0 + bh > h or x0 + bw > w:
                    continue
                sc = float((hp_clip[y0 : y0 + bh, x0 : x0 + bw] * t_luma).sum())
                if sc > best_sc_f:
                    best_sc_f, b_dy, b_dx = sc, dy, dx

        y0, x0 = y0_nom + b_dy, x0_nom + b_dx
        if y0 < 0 or x0 < 0 or y0 + bh > h or x0 + bw > w:
            out_im = im_rgb.crop((0, 0, w, crop_y)) if crop_footer else im_rgb
            return out_im, WatermarkSuppressionMeta(
                applied=False,
                scale=round(scale, 3),
                banner_crop_y=crop_y,
                skipped_reason="oob",
            )

        # Uncontaminated per-page background estimation excluding dark handwritten ink
        crop_luma = luma[y0 : y0 + bh, x0 : x0 + bw]
        bg_luma = cv2.GaussianBlur(crop_luma * k_tpl, (0, 0), 10) / kb_tpl
        uncont_delta = bg_luma - crop_luma
        st = (t_luma > 10.0) & (uncont_delta < 48.0) & (crop_luma > 125.0)

        if int(st.sum()) < 100:
            out_im = im_rgb.crop((0, 0, w, crop_y)) if crop_footer else im_rgb
            return out_im, WatermarkSuppressionMeta(
                applied=False,
                scale=round(scale, 3),
                dx=b_dx,
                dy=b_dy,
                banner_crop_y=crop_y,
                skipped_reason="insufficient_parchment_pixels",
            )

        gain = float(np.median(uncont_delta[st] / np.maximum(t_luma[st], 1.0)))
        corr = float(np.corrcoef(uncont_delta[st], t_luma[st])[0, 1])
        gain_c = float(np.clip(gain, 0.0, self.max_gain))

        out = arr.copy()
        applied = False
        if gain_c >= self.min_gain and corr >= self.min_corr:
            eff_ratio = np.clip(1.0 - gain_c * (1.0 - r_tpl), 0.40, 1.0)
            out[y0 : y0 + bh, x0 : x0 + bw] = np.clip(
                out[y0 : y0 + bh, x0 : x0 + bw] / eff_ratio, 0.0, 255.0
            )
            applied = True

        if crop_footer:
            out = out[:crop_y, :, :]

        return Image.fromarray(out.astype(np.uint8)), WatermarkSuppressionMeta(
            applied=applied,
            scale=round(scale, 3),
            dx=b_dx,
            dy=b_dy,
            gain=round(gain, 3),
            corr=round(corr, 3),
            banner_crop_y=crop_y,
        )


def is_vatican_watermark_text(line_text: str) -> bool:
    """Safety-net text filter for any residual DigiVatLib circular stamp hits.

    Carefully avoids filtering genuine 16th-17th c. historical references such as
    'cod. Vaticano', 'Santo Apostolo', or 'scrittor Apostolico'.
    """
    t = " ".join((line_text or "").lower().split())
    if not t:
        return False
    hits = (
        "biblioteca apostolica",
        "apostolica vaticana",
        "vaticana all",
        "all rights reserved",
        "rights reserved",
        "powered by amlad",
        "ntt data",
        "aticana all",
        "postolica",
    )
    if any(h in t for h in hits):
        return True
    # Catch short standalone circular-stamp fragments on blank versos (e.g. "Vaticana", "vaticana At", "Vaticana re2e", "Vaticania ALL")
    if len(t) <= 22:
        short_ghosts = ("vaticana", "vaticania", "apostolci", "aticana")
        if any(g in t for g in short_ghosts):
            return True
    return False
