"""Real-vs-Synthetic Realism Calibrator.

Quantitatively compares a set of real historical manuscript scans against a set of
synthetically degraded images across 8 physically interpretable image statistics:
  - Luminance median (`lum_p50`) & dynamic range (`lum_range`)
  - Ink-to-background contrast (`ink_bg_contrast`) & local tile contrast CV (`local_contrast_cv`)
  - CIE Lab parchment chromaticity (`bg_lab_a` redness, `bg_lab_b` warmth/browning)
  - Focus / optical sharpness (`log_laplacian_var`)
  - Stroke-width radius proxy (`stroke_radius_px`)
  - Background grain / staining heterogeneity (`bg_texture_std`)

Computes 1D Wasserstein distance and standardized mean shift (`z_shift`) per metric,
an aggregate Realism Alignment Score (0-100), and concrete `DomainPreset` tuning hints.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def _wasserstein_1d(u: np.ndarray, v: np.ndarray) -> float:
    """Exact 1D Wasserstein-1 (Earth Mover's) distance using pure NumPy."""
    if len(u) == 0 or len(v) == 0:
        return 0.0
    u_s = np.sort(np.asarray(u, dtype=np.float64))
    v_s = np.sort(np.asarray(v, dtype=np.float64))
    all_vals = np.concatenate([u_s, v_s])
    all_vals.sort()
    deltas = np.diff(all_vals)
    if len(deltas) == 0:
        return 0.0
    u_cdf = np.searchsorted(u_s, all_vals[:-1], side="right") / float(len(u_s))
    v_cdf = np.searchsorted(v_s, all_vals[:-1], side="right") / float(len(v_s))
    return float(np.sum(np.abs(u_cdf - v_cdf) * deltas))


def extract_image_realism_metrics(image_path: Path, max_side: int = 1024) -> dict[str, float] | None:
    """Extract 9 physical appearance metrics from a single manuscript image."""
    raw = np.fromfile(str(image_path), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return None

    h, w = bgr.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        bgr = cv2.resize(bgr, (max(8, int(round(w * scale))), max(8, int(round(h * scale)))), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    p10, p50, p90 = [float(x) for x in np.percentile(gray, [10, 50, 90])]
    lum_range = max(0.0, p90 - p10)

    # Otsu foreground (ink) vs background (substrate) separation
    otsu_t, bw_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_mask = bw_inv > 0
    bg_mask = ~ink_mask
    ink_frac = float(np.mean(ink_mask))
    if np.any(ink_mask) and np.any(bg_mask):
        ink_mean = float(np.mean(gray[ink_mask]))
        bg_mean = float(np.mean(gray[bg_mask]))
        ink_bg_contrast = max(0.0, (bg_mean - ink_mean) / 255.0)
        bg_lab_a = float(np.mean(lab[:, :, 1][bg_mask]) - 128.0)
        bg_lab_b = float(np.mean(lab[:, :, 2][bg_mask]) - 128.0)
    else:
        ink_bg_contrast = 0.0
        bg_lab_a = float(np.mean(lab[:, :, 1]) - 128.0)
        bg_lab_b = float(np.mean(lab[:, :, 2]) - 128.0)

    # Local 4x4 grid contrast heterogeneity (captures patchy stains / uneven washout)
    gh, gw = gray.shape
    tile_contrasts: list[float] = []
    rows = 4 if gh >= 64 else 2
    cols = 4 if gw >= 64 else 2
    for r in range(rows):
        y0 = (r * gh) // rows
        y1 = ((r + 1) * gh) // rows
        for c in range(cols):
            x0 = (c * gw) // cols
            x1 = ((c + 1) * gw) // cols
            tile = gray[y0:y1, x0:x1]
            if tile.size >= 16:
                t10, t90 = np.percentile(tile, [10, 90])
                tile_contrasts.append(float(t90 - t10) / 255.0)
    if tile_contrasts and np.mean(tile_contrasts) > 1e-5:
        local_contrast_cv = float(np.std(tile_contrasts) / np.mean(tile_contrasts))
    else:
        local_contrast_cv = 0.0

    # Optical sharpness / blur proxy (log1p Laplacian variance)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    log_lap_var = float(math.log1p(max(0.0, lap_var)))

    # Stroke-width radius proxy via Euclidean distance transform on foreground ink
    if 0.002 <= ink_frac <= 0.65:
        dist = cv2.distanceTransform(bw_inv, cv2.DIST_L2, 3)
        fg_dists = dist[ink_mask]
        stroke_radius_px = float(np.percentile(fg_dists, 65)) if fg_dists.size else 0.0
    else:
        stroke_radius_px = 0.0

    # Background substrate texture / stain std (after morphological closing removes thin ink)
    ksize = max(5, min(15, (min(gh, gw) // 24) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    bg_est = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg_texture_std = float(np.std(bg_est))

    return {
        "lum_p50": round(p50, 2),
        "lum_range": round(lum_range, 2),
        "ink_bg_contrast": round(ink_bg_contrast, 4),
        "local_contrast_cv": round(local_contrast_cv, 4),
        "bg_lab_a": round(bg_lab_a, 2),
        "bg_lab_b": round(bg_lab_b, 2),
        "log_laplacian_var": round(log_lap_var, 4),
        "stroke_radius_px": round(stroke_radius_px, 3),
        "bg_texture_std": round(bg_texture_std, 2),
    }


def _collect_images(paths_or_dirs: list[Path], limit: int = 80) -> list[Path]:
    found: list[Path] = []
    for p in paths_or_dirs:
        if p.is_file() and p.suffix.lower() in IMG_EXTS and not p.name.startswith("._"):
            found.append(p)
        elif p.is_dir():
            for fp in sorted(p.rglob("*")):
                if fp.is_file() and fp.suffix.lower() in IMG_EXTS and not fp.name.startswith("._"):
                    if fp.name.startswith("qc_sheet_") or fp.stem.endswith("_qc"):
                        continue
                    found.append(fp)
    if len(found) > limit:
        # Deterministic even stride sampling across the folder
        idxs = np.linspace(0, len(found) - 1, num=limit, dtype=int)
        found = [found[int(i)] for i in idxs]
    return found


_METRIC_MIN_SCALE: dict[str, float] = {
    "lum_p50": 8.0,
    "lum_range": 10.0,
    "ink_bg_contrast": 0.05,
    "local_contrast_cv": 0.06,
    "bg_lab_a": 3.5,
    "bg_lab_b": 3.5,
    "log_laplacian_var": 0.35,
    "stroke_radius_px": 0.35,
    "bg_texture_std": 3.0,
}

_METRIC_TUNING_RULES: dict[str, tuple[str, str]] = {
    "ink_bg_contrast": (
        "Synthetic ink is too dark/high-contrast vs real scans -> raise `washout_prob` or lower `washout_global_ret`.",
        "Synthetic ink is too faint/washed-out vs real scans -> raise `washout_global_ret` floor or lower `washout_prob`.",
    ),
    "local_contrast_cv": (
        "Synthetic pages have excessive patchy contrast variation -> dial back `water_stain_strength` or `washout_swipe_prob`.",
        "Synthetic pages are too uniform vs real scans -> increase `water_stain_prob`, `washout_swipe_prob`, or `vignette_prob`.",
    ),
    "bg_lab_b": (
        "Synthetic substrate is too yellow/brown vs real scans -> reduce `browning_range` upper bound or soften `color_cast`.",
        "Synthetic substrate is too sterile/white vs real scans -> increase `browning_prob` / `browning_range` or use warmer `color_cast`.",
    ),
    "bg_lab_a": (
        "Synthetic substrate has too much red/magenta cast -> reduce `rubrication_prob` or warm-red stain tint.",
        "Synthetic substrate lacks warm red/amber undertone -> adjust `color_cast` or `foxing_prob`.",
    ),
    "log_laplacian_var": (
        "Synthetic images are artificially sharper than real archival scans -> raise `blur_prob` or `jpeg_prob`.",
        "Synthetic images are over-blurred compared to real scans -> reduce `blur_prob` / blur kernel sigma.",
    ),
    "stroke_radius_px": (
        "Synthetic ink strokes are thicker than real scans -> increase `erosion_prob` / `erosion_strength`.",
        "Synthetic ink strokes are over-eroded vs real scans -> lower `erosion_prob` / `erosion_strength`.",
    ),
    "bg_texture_std": (
        "Synthetic background clutter/staining exceeds real scans -> lower `edge_soiling`, `foxing_prob`, or `mat_prob`.",
        "Synthetic background is cleaner than real scans -> increase `fiber_prob`, `foxing_prob`, `edge_soiling`, or `bleedthrough_prob`.",
    ),
    "lum_p50": (
        "Synthetic pages are brighter than real scans -> increase `browning_prob` / `vignette_prob`.",
        "Synthetic pages are darker than real scans -> lower `browning_range` / `edge_soiling`.",
    ),
}


def calibrate_real_vs_synthetic(
    real_sources: list[Path] | Path,
    synth_sources: list[Path] | Path,
    *,
    max_samples: int = 80,
    max_side: int = 1024,
) -> dict[str, Any]:
    """Compare real archival scans against synthetic images and emit quantitative drift + tuning hints."""
    r_list = [real_sources] if isinstance(real_sources, Path) else list(real_sources)
    s_list = [synth_sources] if isinstance(synth_sources, Path) else list(synth_sources)

    real_imgs = _collect_images(r_list, limit=max_samples)
    synth_imgs = _collect_images(s_list, limit=max_samples)
    if not real_imgs:
        raise ValueError(f"No readable images found in real sources: {r_list}")
    if not synth_imgs:
        raise ValueError(f"No readable images found in synthetic sources: {s_list}")

    real_rows = [m for p in real_imgs if (m := extract_image_realism_metrics(p, max_side=max_side)) is not None]
    synth_rows = [m for p in synth_imgs if (m := extract_image_realism_metrics(p, max_side=max_side)) is not None]
    if not real_rows or not synth_rows:
        raise ValueError("Could not decode valid images in one or both source sets.")

    metric_names = list(real_rows[0].keys())
    comparison: dict[str, dict[str, Any]] = {}
    hints: list[dict[str, Any]] = []
    z_penalties: list[float] = []

    for m in metric_names:
        r_arr = np.asarray([row[m] for row in real_rows], dtype=np.float64)
        s_arr = np.asarray([row[m] for row in synth_rows], dtype=np.float64)
        r_mean, r_std = float(np.mean(r_arr)), float(np.std(r_arr))
        s_mean, s_std = float(np.mean(s_arr)), float(np.std(s_arr))
        pooled_std = math.sqrt(0.5 * (r_std**2 + s_std**2))
        scale_denom = max(_METRIC_MIN_SCALE.get(m, 0.05), pooled_std)
        z_shift = (s_mean - r_mean) / scale_denom
        w1 = _wasserstein_1d(r_arr, s_arr)
        norm_w1 = w1 / scale_denom

        status = "aligned"
        if abs(z_shift) >= 1.25 or norm_w1 >= 1.25:
            status = "major_drift"
        elif abs(z_shift) >= 0.65 or norm_w1 >= 0.70:
            status = "moderate_drift"

        comparison[m] = {
            "real_mean": round(r_mean, 4),
            "real_std": round(r_std, 4),
            "synth_mean": round(s_mean, 4),
            "synth_std": round(s_std, 4),
            "z_shift": round(z_shift, 3),
            "wasserstein_1d": round(w1, 4),
            "norm_wasserstein": round(norm_w1, 3),
            "status": status,
        }
        z_penalties.append(min(3.0, 0.55 * abs(z_shift) + 0.45 * norm_w1))

        if status != "aligned" and m in _METRIC_TUNING_RULES:
            high_msg, low_msg = _METRIC_TUNING_RULES[m]
            hints.append(
                {
                    "metric": m,
                    "severity": status,
                    "z_shift": round(z_shift, 3),
                    "direction": "synth_too_high" if z_shift > 0 else "synth_too_low",
                    "recommendation": high_msg if z_shift > 0 else low_msg,
                }
            )

    mean_pen = float(np.mean(z_penalties)) if z_penalties else 0.0
    alignment_score = round(max(0.0, min(100.0, 100.0 * math.exp(-0.42 * mean_pen))), 1)
    verdict = "WELL_CALIBRATED" if alignment_score >= 75.0 else ("NEEDS_TUNING" if alignment_score >= 50.0 else "HIGH_DRIFT")

    hints.sort(key=lambda h: -abs(h["z_shift"]))
    return {
        "real_sample_count": len(real_rows),
        "synth_sample_count": len(synth_rows),
        "alignment_score": alignment_score,
        "verdict": verdict,
        "metrics": comparison,
        "tuning_hints": hints,
    }


def render_calibration_markdown(report: dict[str, Any]) -> str:
    """Render Real-vs-Synthetic calibration metrics and tuning hints as Markdown."""
    lines = [
        f"# Real-vs-Synthetic Realism Calibration — `{report['verdict']}` ({report['alignment_score']}/100)",
        "",
        f"- **Samples:** `{report['real_sample_count']}` real scans vs `{report['synth_sample_count']}` synthetic images",
        "",
        "| Metric | Real (mean ± std) | Synth (mean ± std) | z-shift | Norm W1 | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for m, d in (report.get("metrics") or {}).items():
        lines.append(
            f"| `{m}` | {d['real_mean']} ± {d['real_std']} | {d['synth_mean']} ± {d['synth_std']} | {d['z_shift']:+.2f} | {d['norm_wasserstein']:.2f} | **{d['status']}** |"
        )
    if report.get("tuning_hints"):
        lines.extend(["", "## Actionable Wave 4 Preset Tuning Hints"])
        for h in report["tuning_hints"]:
            lines.append(f"- **[{h['severity']}]** `{h['metric']}` (`z={h['z_shift']:+.2f}`): {h['recommendation']}")
    else:
        lines.extend(["", "All measured appearance distributions align closely with real archival scans."])
    return "\n".join(lines) + "\n"
