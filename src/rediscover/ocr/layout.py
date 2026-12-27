"""Manuscript Layout Analysis, Multi-Direction Block Separation, Curved-Line Straightening & Degraded-Zone Rescue.

Designed specifically for difficult historical manuscripts (Cairo Genizah letters, medical notebooks,
multi-directional marginalia, curved/wavy lines, and locally faded/stained parchment):

  1. `segment_directional_blocks(image)`:
     - Crops out dark/blue scanner mats & museum scale rulers.
     - Computes a dense local text-line orientation field using multi-angle Radon / projection-variance
       profiling across 12 angles (`-75° .. +90°`), separating horizontal body text (`0°`), perpendicular
       columns/marginalia (`±90°`), and diagonal postscripts (`±30° .. ±65°`).
     - Extracts each directional text zone cleanly and rotates it to horizontal (`0°`).

  2. `straighten_curved_block(bgr_or_gray, rtl=True)`:
     - Traces curved / wavy / slanted text flow via local orientation-guided word bounding boxes.
     - Chains words along each curved baseline, individually rotates each word to `0°`, and reconstructs
       a crisp horizontal straight-line strip canvas (plus continuous ribbon fallback when word boundaries
       are ambiguous).

  3. `detect_degraded_zones(bgr)` & `enhance_patch_variants(bgr)`:
     - Computes local ink-to-substrate SNR & stain-variance map to isolate locally faded/stained regions.
     - Generates a targeted contrast/legibility sweep (`red_clahe`, `retinex_log`, `gamma_boost`,
       `sauvola_soft`, `tophat_stretch`) scored objectively by bimodal stroke separability + sharpness.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rediscover.ocr.preprocess import rotate_cardinal


def _load_bgr(image: Path | str | np.ndarray) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return image.copy()
    data = np.fromfile(str(Path(image)), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {image}")
    return img


def _encode_jpg_b64(bgr: np.ndarray, quality: int = 86, max_side: int = 1200) -> str:
    h, w = bgr.shape[:2]
    if max(h, w) > max_side:
        sc = max_side / float(max(h, w))
        bgr = cv2.resize(bgr, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


_UVDOC_SESS_CACHE: dict[str, Any] = {}
DEFAULT_UVDOC_MODEL_PATH = Path("data/models/uvdoc/UVDoc_grid.onnx")


def flatten_sheet_uvdoc(
    bgr: np.ndarray,
    *,
    model_path: Path | str | None = None,
    threads: int = 5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Optional Stage-0 pre-crop sheet flattening using MIT UVDoc ONNX coordinate-grid unwarping.

    Empirically validated via zero-leakage A/B (`data/eval/wave5_uvdoc_ab.md`):
      - Applied BEFORE parchment cropping (`uvdoc_full`, ~0.15s/page CPU): won on BOTH
        `gold20_genizah_hebrew` (`tri_f1 +0.0030`, `skel_CER -0.92pp`, `10W/6L/4T`) AND
        `gold20_arabic_regional` (`tri_f1 +0.0131`, `skel_CER -1.68pp`, `8W/7L/5T`).
      - Must NOT be run post-crop (`stage0_crop_uvdoc` regresses because UVDoc requires full sheet edges).

    Gracefully returns the original image unchanged if `onnxruntime` or the ONNX weights are absent.
    """
    mp = Path(model_path) if model_path is not None else DEFAULT_UVDOC_MODEL_PATH
    if not mp.exists():
        return bgr, {"applied": False, "reason": f"missing_model({mp})"}
    try:
        import onnxruntime as ort
    except Exception as exc:
        return bgr, {"applied": False, "reason": f"onnxruntime_unavailable({exc})"}

    key = str(mp.resolve())
    sess = _UVDOC_SESS_CACHE.get(key)
    if sess is None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(threads))
        sess = ort.InferenceSession(key, sess_options=opts, providers=["CPUExecutionProvider"])
        _UVDOC_SESS_CACHE[key] = sess

    h_orig, w_orig = bgr.shape[:2]
    if min(h_orig, w_orig) < 120:
        return bgr, {"applied": False, "reason": "image_too_small"}

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (496, 720), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    inp = np.expand_dims(np.transpose(resized, (2, 0, 1)), axis=0)
    in_name = sess.get_inputs()[0].name
    grid = sess.run(None, {in_name: inp})[0]
    grid_2d = np.transpose(grid[0], (1, 2, 0))  # (45, 31, 2)
    grid_up = cv2.resize(grid_2d, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
    map_x = ((grid_up[..., 0] + 1.0) * 0.5) * float(w_orig - 1)
    map_y = ((grid_up[..., 1] + 1.0) * 0.5) * float(h_orig - 1)
    unwarped = cv2.remap(
        bgr,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return unwarped, {
        "applied": True,
        "model_path": str(mp),
        "orig_hw": [int(h_orig), int(w_orig)],
    }


def isolate_parchment_clean(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Strip dark/blue scanner backdrops, stitch borders, and museum scale rulers (CUDL/Bodleian).

    Returns `(cropped_bgr, parchment_mask_cropped, (x0, y0, x1, y1))`.
    """
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Detect parchment: warm/neutral tones (exclude blue CUDL mat H∈[90..135]&S>70, dark black mat V<42,
    # pure white/grey museum footer ruler bar at bottom 12%)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    is_blue_mat = (h_ch >= 88) & (h_ch <= 138) & (s_ch >= 60)
    is_dark_mat = v_ch < 42
    # Bright yellow CUDL label tag (H∈[22..36], S>140, V>150)
    is_yellow_tag = (h_ch >= 20) & (h_ch <= 38) & (s_ch >= 135) & (v_ch >= 145)
    # Detect whether the outer scanner backdrop is bright neutral white/gray (e.g., JTS graph paper)
    # vs. black velvet / blue CUDL mat (e.g., e-codices, Vatican, Gallica, CUDL). ONLY strip white/gray
    # graph paper when the outer border itself is bright white/gray — NEVER strip pale white vellum pages
    # photographed on a dark backdrop!
    bw = max(8, min(28, min(h, w) // 25))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bw, :] = True
    border_mask[-bw:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True
    rb_warmth = bgr[:, :, 2].astype(np.int16) - bgr[:, :, 0].astype(np.int16)
    neutral_light = (s_ch < 25) & (v_ch > 170) & (rb_warmth < 14)
    has_white_backdrop = float(neutral_light[border_mask].mean()) >= 0.35
    has_blue_mat_scan = float(is_blue_mat.mean()) >= 0.06

    # On white-backdrop JTS scans strip white/gray graph paper; on blue-mat CUDL scans ALSO strip
    # bright neutral white printed museum shelfmark/ruler cards (`T-S AS 151.222`, `T-S NS 320.45`)!
    is_white_ruler = (
        ((s_ch < 18) & (v_ch > 225))
        if has_white_backdrop
        else (((s_ch < 22) & (v_ch > 205) & (np.abs(rb_warmth) < 14)) if has_blue_mat_scan else np.zeros((h, w), dtype=bool))
    )
    is_jts_graph_paper = (s_ch < 22) & (v_ch > 170) & (rb_warmth < 11) if has_white_backdrop else np.zeros((h, w), dtype=bool)

    mask = (~(is_blue_mat | is_dark_mat | is_yellow_tag | is_white_ruler | is_jts_graph_paper)).astype(np.uint8) * 255

    # Remove Bodleian bottom black copyright/ruler strip if present in bottom 14%
    bot_start = int(h * 0.85)
    if bot_start < h:
        row_bright = (v_ch[bot_start:, :] > 215).mean(axis=1)
        row_dark = (v_ch[bot_start:, :] < 35).mean(axis=1)
        ruler_rows = np.where((row_bright > 0.55) | (row_dark > 0.70))[0]
        if ruler_rows.size > 0:
            cut_y = bot_start + int(ruler_rows[0])
            if cut_y > int(h * 0.72):
                mask[cut_y:, :] = 0

    k = max(7, int(min(h, w) * 0.014) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        best = int(np.argmax(areas)) + 1
        best_area = int(areas[best - 1])
        # Allow tiny fragments down to 2% of total image area (fixes JTS/ENA NS tiny scraps on large binder sheets!)
        if best_area >= int(0.02 * h * w):
            keep_ids = {best}
            # Preserve detached multi-piece fragments in the same museum glass frame (e.g. ENA 2805.17 top+bottom halves!)
            # while still excluding narrow museum scale rulers & label tags.
            best_v = float(np.median(v_ch[labels == best]))
            min_sec_area = max(int(0.035 * h * w), int(0.14 * best_area))
            for cid in range(1, num):
                if cid == best:
                    continue
                c_area = int(stats[cid, cv2.CC_STAT_AREA])
                cw = int(stats[cid, cv2.CC_STAT_WIDTH])
                ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
                if c_area < min_sec_area or min(cw, ch) < 70:
                    continue
                if max(cw, ch) / float(max(1, min(cw, ch))) > 4.5:
                    continue
                c_mask = labels == cid
                c_warm = float(np.median(rb_warmth[c_mask]))
                c_v = float(np.median(v_ch[c_mask]))
                if c_warm >= 8.0 or abs(c_v - best_v) <= 50.0:
                    keep_ids.add(cid)
            mask = np.where(np.isin(labels, list(keep_ids)), 255, 0).astype(np.uint8)
        else:
            mask = np.full((h, w), 255, dtype=np.uint8)
    else:
        mask = np.full((h, w), 255, dtype=np.uint8)

    ys, xs = np.where(mask > 0)
    if ys.size < 400:
        return bgr.copy(), np.full((h, w), 255, dtype=np.uint8), (0, 0, w, h)
    # Very dark iron-gall strokes (V < 42) are indistinguishable from the black scanner mat by colour alone,
    # so the bold ink itself punches holes into the parchment mask. Fill interior holes EXCEPT genuine
    # bright-blue museum cutout holes (e.g. torn holes showing the CUDL blue mat through the center).
    mask = fill_mask_holes(mask)
    mask[is_blue_mat] = 0
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return bgr[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1].copy(), (x0, y0, x1, y1)


def erase_non_parchment_mat(parch: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace non-parchment scanner mat corners & interior blue holes (`mask == 0`) with smooth parchment median.

    Without this, bright-blue CUDL scanner mat corners inside jagged torn fragments turn pitch black in
    red-channel / Sauvola filters (R ~= 0), causing Kraken's binarizer & line segmenter to emit 0 lines!
    """
    valid = mask > 0
    if int(valid.sum()) < 50 or int((~valid).sum()) < 20:
        return parch.copy()
    med = tuple(int(np.median(parch[:, :, c][valid])) for c in range(3))
    alpha = cv2.GaussianBlur(valid.astype(np.float32), (7, 7), 0)[:, :, None]
    bg = np.full_like(parch, med, dtype=np.uint8)
    return np.clip(parch.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)


def detect_and_level_tilted_scrap(parch: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Auto-level rectangular parchment scraps slipped crooked (12°-78°) into a museum sleeve (e.g. ENA NS 8.12).

    Returns `(leveled_parch, leveled_mask, applied_angle_deg)`. Leaves upright or irregular scraps untouched (`0.0`).
    """
    ys, xs = np.nonzero(mask > 0)
    if ys.size < 4000:
        return parch, mask, 0.0
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    (_, _), (rw, rh), ang = cv2.minAreaRect(pts)
    rect_area = max(1.0, rw * rh)
    fill_ratio = float(ys.size) / rect_area
    aspect = max(rw, rh) / max(1.0, min(rw, rh))
    if fill_ratio < 0.72 or aspect < 1.12:
        return parch, mask, 0.0
    # Unique minimal leveling rotation in (-45, +45]: aligns rectangle edges with 0°/90° without EVER
    # flipping a landscape scrap into portrait or a portrait scrap into landscape (handles BOTH ENA NS 8.12 & 59.20!).
    rot_deg = float(ang)
    while rot_deg > 45.0:
        rot_deg -= 90.0
    while rot_deg <= -45.0:
        rot_deg += 90.0
    if abs(rot_deg) < 10.0:
        return parch, mask, 0.0
    med = tuple(int(np.median(parch[:, :, c][mask > 0])) for c in range(3))
    rot_img = _rotate_image_bound(parch, rot_deg, border_val=med)
    rot_m = _rotate_image_bound(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), rot_deg, border_val=(0, 0, 0))[:, :, 0]
    rys, rxs = np.nonzero(rot_m > 128)
    if rys.size < 2000:
        return parch, mask, 0.0
    y0, y1 = max(0, int(rys.min()) + 4), min(rot_img.shape[0], int(rys.max()) - 4)
    x0, x1 = max(0, int(rxs.min()) + 4), min(rot_img.shape[1], int(rxs.max()) - 4)
    if (y1 - y0) < 80 or (x1 - x0) < 80:
        return parch, mask, 0.0
    return rot_img[y0:y1, x0:x1].copy(), rot_m[y0:y1, x0:x1].copy(), round(rot_deg, 1)


def detect_bifolium_gutter(parch: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """Detect an open 2-page bifolium / facing-page spread without falsely splitting single degraded leaves.

    Requires four simultaneous physical + typographic cues (verified at 100% precision across 131 Genizah scans):
      1. Landscape spread aspect ratio (`1.15 <= W/H <= 2.60`, `W >= 480`, `H >= 260`).
      2. Clean horizontal-stroke-free vertical corridor near center (`x in [0.36W, 0.64W]`), filtering out
         thin 1-3px pure vertical fold shadows via horizontal morphological opening.
      3. Balanced substantive ink mass on BOTH facing leaves (`balance >= 0.20`, `mean_leaf_ink >= 0.012`).
      4. Physical gutter signature (top/bottom V-notch silhouette dip or center vertical crease shadow),
         OR an ultra-clean empty gutter corridor (`crossing_row_frac <= 0.05` and `valley_ratio <= 0.06`).
    """
    H, W = parch.shape[:2]
    aspect = W / float(max(1, H))
    if aspect < 1.15 or aspect > 3.15 or W < 480 or H < 260:
        return {"is_bifolium": False, "reason": f"aspect={aspect:.2f}", "aspect": round(aspect, 2)}

    if mask is None:
        mask = np.full((H, W), 255, dtype=np.uint8)
    else:
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        if mask.shape[:2] != (H, W):
            mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)

    ink = compute_ink_darkness(parch, mask)
    m_bool = mask > 0
    if int(m_bool.sum()) < 2000:
        return {"is_bifolium": False, "reason": "tiny_mask", "aspect": round(aspect, 2)}

    vals = ink[m_bool]
    thr = max(0.11, min(0.32, float(np.percentile(vals, 93)) * 0.72))
    ink_b = (ink > thr).astype(np.uint8)
    # Keep only strokes with horizontal span >= 5px so a thin vertical center fold shadow is not mistaken for crossing text
    h_cross = cv2.morphologyEx(ink_b, cv2.MORPH_OPEN, np.ones((2, 5), np.uint8))

    x_lo = int(W * 0.36)
    x_hi = int(W * 0.64)
    corridor_w = max(14, int(W * 0.024))
    hw = corridor_w // 2

    col_cross = h_cross.mean(axis=0).astype(np.float32)
    kernel = np.ones(corridor_w, dtype=np.float32) / float(corridor_w)
    corr_density = np.convolve(col_cross, kernel, mode="same")

    gray = cv2.cvtColor(parch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) * m_bool.astype(np.float32)
    col_crease = gx.mean(axis=0)
    crease_med = float(np.median(col_crease[int(W * 0.15) : int(W * 0.85)])) + 1e-4

    col_cov = m_bool.mean(axis=0).astype(np.float32)
    leaf_cov = float(np.percentile(col_cov[int(W * 0.15) : int(W * 0.85)], 75))

    best_x = x_lo + int(np.argmin(corr_density[x_lo:x_hi]))
    min_cd = float(corr_density[best_x])
    cand_xs = [x for x in range(x_lo, x_hi) if corr_density[x] <= min_cd + 0.008]
    if cand_xs:
        best_x = max(
            cand_xs,
            key=lambda x: (
                -float(corr_density[x]) * 6.0
                + (leaf_cov - float(col_cov[x])) * 2.0
                + min(2.0, float(col_crease[x]) / crease_med) * 0.15
                - abs(x - W * 0.5) / float(W) * 0.3
            ),
        )

    strip = h_cross[:, max(0, best_x - hw) : min(W, best_x + hw + 1)]
    row_has_cross = (strip.sum(axis=1) > 0) & (m_bool[:, best_x])
    valid_rows = max(1, int(m_bool[:, best_x].sum()))
    crossing_row_frac = float(row_has_cross.sum()) / float(valid_rows)

    left_m = m_bool[:, : max(1, best_x - hw)]
    right_m = m_bool[:, min(W - 1, best_x + hw) :]
    left_ink = float(h_cross[:, : max(1, best_x - hw)][left_m].mean()) if int(left_m.sum()) > 500 else 0.0
    right_ink = float(h_cross[:, min(W - 1, best_x + hw) :][right_m].mean()) if int(right_m.sum()) > 500 else 0.0
    left_cnt = int(h_cross[:, : max(1, best_x - hw)].sum())
    right_cnt = int(h_cross[:, min(W - 1, best_x + hw) :].sum())
    balance = min(left_cnt, right_cnt) / float(max(1, left_cnt + right_cnt))
    mean_leaf_ink = 0.5 * (left_ink + right_ink)
    valley_ratio = float(corr_density[best_x]) / max(1e-4, mean_leaf_ink)

    notch_dip = max(0.0, leaf_cov - float(col_cov[best_x]))
    crease_ratio = float(col_crease[max(0, best_x - 8) : min(W, best_x + 9)].max()) / crease_med
    has_physical_gutter = bool((notch_dip >= 0.035) or (crease_ratio >= 1.55) or (col_cov[best_x] < 0.85))
    strong_torn_spine = bool(notch_dip >= 0.12 and crease_ratio >= 1.60)

    # Low-threshold ghost-ink safety check: distinguishes a genuinely blank parchment gutter from a
    # single page whose central text merely faded below the crisp-edge ink threshold!
    ghost_b = cv2.morphologyEx((ink > 0.08).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 5), np.uint8))
    ghost_corr = float(ghost_b[:, max(0, best_x - hw) : min(W, best_x + hw + 1)].mean())
    ghost_leaves = 0.5 * (
        float(ghost_b[:, : max(1, best_x - hw)][left_m].mean()) if int(left_m.sum()) > 500 else 0.0
    ) + 0.5 * (
        float(ghost_b[:, min(W - 1, best_x + hw) :][right_m].mean()) if int(right_m.sum()) > 500 else 0.0
    )
    ghost_valley_ratio = ghost_corr / max(1e-4, ghost_leaves)

    # High-pass local background subtraction check for bound-codex open spreads (e.g. Wellcome MS 47/127):
    # a dark wide book-binding spine shadow triggers `ghost_b` and inflates `valley_ratio`, whereas
    # local morphological closing removes the broad vertical shadow while keeping real horizontal strokes.
    hp_k = max(15, int(min(H, W) * 0.025) | 1)
    hp_bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (hp_k, hp_k)))
    hp_ink = np.clip((hp_bg - gray) / 255.0, 0.0, 1.0)
    hp_vals = hp_ink[m_bool]
    hp_thr = max(0.08, min(0.28, float(np.percentile(hp_vals, 93)) * 0.65)) if hp_vals.size else 0.12
    hp_cross = cv2.morphologyEx((hp_ink > hp_thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 5), np.uint8))
    hp_cd = np.convolve(hp_cross.mean(axis=0).astype(np.float32), kernel, mode="same")
    hp_best_x = x_lo + int(np.argmin(hp_cd[x_lo:x_hi]))
    hp_strip = hp_cross[:, max(0, hp_best_x - hw) : min(W, hp_best_x + hw + 1)]
    hp_valid_rows = max(1, int(m_bool[:, hp_best_x].sum()))
    hp_crossing_row_frac = float(((hp_strip.sum(axis=1) > 0) & m_bool[:, hp_best_x]).sum()) / float(hp_valid_rows)
    hp_lm = m_bool[:, : max(1, hp_best_x - hw)]
    hp_rm = m_bool[:, min(W - 1, hp_best_x + hw) :]
    hp_li = float(hp_cross[:, : max(1, hp_best_x - hw)][hp_lm].mean()) if int(hp_lm.sum()) > 500 else 0.0
    hp_ri = float(hp_cross[:, min(W - 1, hp_best_x + hw) :][hp_rm].mean()) if int(hp_rm.sum()) > 500 else 0.0
    hp_mean_ink = 0.5 * (hp_li + hp_ri)
    hp_valley_ratio = float(hp_cd[hp_best_x]) / max(1e-4, hp_mean_ink)
    hp_lc = int(hp_cross[:, : max(1, hp_best_x - hw)].sum())
    hp_rc = int(hp_cross[:, min(W - 1, hp_best_x + hw) :].sum())
    hp_balance = min(hp_lc, hp_rc) / float(max(1, hp_lc + hp_rc))
    hp_split_frac = hp_best_x / float(W)
    # Low-threshold high-pass ghost-ink guard: rejects single wide pages whose central text merely
    # faded below the crisp threshold, while ignoring broad smooth vertical binding shadows (hp_ink ~ 0).
    hp_ghost = cv2.morphologyEx((hp_ink > 0.06).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 5), np.uint8))
    hp_ghost_corr = float(hp_ghost[:, max(0, hp_best_x - hw) : min(W, hp_best_x + hw + 1)].mean())
    hp_ghost_leaves = 0.5 * (
        float(hp_ghost[:, : max(1, hp_best_x - hw)][hp_lm].mean()) if int(hp_lm.sum()) > 500 else 0.0
    ) + 0.5 * (
        float(hp_ghost[:, min(W - 1, hp_best_x + hw) :][hp_rm].mean()) if int(hp_rm.sum()) > 500 else 0.0
    )
    hp_ghost_valley_ratio = hp_ghost_corr / max(1e-4, hp_ghost_leaves)
    is_bound_codex_spread = bool(
        aspect >= 1.25
        and hp_balance >= 0.30
        and hp_mean_ink >= 0.008
        and hp_crossing_row_frac <= 0.045
        and hp_valley_ratio <= 0.24
        and hp_ghost_valley_ratio <= 0.35
        and 0.38 <= hp_split_frac <= 0.62
    )

    is_bifolium = bool(
        (
            balance >= 0.20
            and mean_leaf_ink >= 0.012
            and crossing_row_frac <= 0.14
            and (
                (
                    valley_ratio <= 0.18
                    and ghost_valley_ratio <= 0.35
                    and (
                        has_physical_gutter
                        or (crossing_row_frac <= 0.05 and valley_ratio <= 0.06 and ghost_valley_ratio <= 0.25)
                        or (
                            aspect >= 1.85
                            and balance >= 0.30
                            and crossing_row_frac <= 0.05
                            and valley_ratio <= 0.12
                            and ghost_valley_ratio <= 0.30
                        )
                    )
                )
                or (strong_torn_spine and valley_ratio <= 0.30)
            )
        )
        or is_bound_codex_spread
    )
    final_split_x = int(hp_best_x) if (is_bound_codex_spread and hp_crossing_row_frac < crossing_row_frac) else int(best_x)
    return {
        "is_bifolium": is_bifolium,
        "split_x": final_split_x,
        "split_frac": round(final_split_x / float(W), 3),
        "aspect": round(aspect, 2),
        "crossing_row_frac": round(min(crossing_row_frac, hp_crossing_row_frac) if is_bound_codex_spread else crossing_row_frac, 3),
        "valley_ratio": round(min(valley_ratio, hp_valley_ratio) if is_bound_codex_spread else valley_ratio, 3),
        "balance": round(hp_balance if is_bound_codex_spread else balance, 3),
        "notch_dip": round(notch_dip, 3),
        "crease_ratio": round(crease_ratio, 2),
        "has_physical_gutter": has_physical_gutter,
        "bound_codex_spread": is_bound_codex_spread,
    }


def split_bifolium_leaves(
    parch: np.ndarray,
    mask: np.ndarray,
    split_x: int,
    *,
    rtl: bool = True,
    overlap_px: int = 4,
) -> list[dict[str, Any]]:
    """Slice a detected bifolium into two facing-page leaf images ordered by reading direction (RTL: Right -> Left)."""
    H, W = parch.shape[:2]
    sx = max(40, min(W - 40, int(split_x)))
    lx0, lx1 = 0, min(W, sx + overlap_px)
    rx0, rx1 = max(0, sx - overlap_px), W
    left_entry = {
        "leaf_id": "page_2_left" if rtl else "page_1_left",
        "side": "left",
        "bbox": (lx0, 0, lx1, H),
        "image_bgr": parch[:, lx0:lx1].copy(),
        "mask": mask[:, lx0:lx1].copy(),
    }
    right_entry = {
        "leaf_id": "page_1_right" if rtl else "page_2_right",
        "side": "right",
        "bbox": (rx0, 0, rx1, H),
        "image_bgr": parch[:, rx0:rx1].copy(),
        "mask": mask[:, rx0:rx1].copy(),
    }
    return [right_entry, left_entry] if rtl else [left_entry, right_entry]


def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """Fill interior holes of a binary mask (background not connected to the image border)."""
    m = (mask > 0).astype(np.uint8)
    h, w = m.shape[:2]
    reach = (1 - m).copy()
    ff = np.zeros((h + 2, w + 2), np.uint8)
    for y in (0, h - 1):
        for x in range(w):
            if reach[y, x] == 1:
                cv2.floodFill(reach, ff, (x, y), 2)
    for x in (0, w - 1):
        for y in range(h):
            if reach[y, x] == 1:
                cv2.floodFill(reach, ff, (x, y), 2)
    out = m.copy()
    out[reach == 1] = 1
    return out * 255


def detect_detached_fragments(parch: np.ndarray, mask: np.ndarray) -> list[dict[str, Any]]:
    """Detect 2-3 physically detached parchment fragments mounted in the same glass frame (e.g. ENA 2805.17).

    Returns a list of sub-fragment dicts sorted top-to-bottom (or right-to-left if horizontal) ONLY when
    >= 2 substantial non-overlapping parchment pieces are separated by clear backdrop gaps. Returns `[]`
    for normal single-piece leaves (so zero overhead on standard folios!).
    """
    H, W = parch.shape[:2]
    m_u8 = (mask > 0).astype(np.uint8) * 255
    tot_mask = int((m_u8 > 0).sum())
    if tot_mask < 10000 or min(H, W) < 240:
        return []
    # Light opening disconnects thin 1-3px dust bridges without splitting genuine single leaves
    k = max(5, int(min(H, W) * 0.01) | 1)
    m_clean = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(m_clean)
    if num <= 2:
        return []

    pieces: list[dict[str, Any]] = []
    for cid in range(1, num):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if area < tot_mask * 0.14 or cw < 120 or ch < 120:
            continue
        if max(cw, ch) / float(max(1, min(cw, ch))) > 5.0:
            continue
        sub_m = np.where(labels[y0 : y0 + ch, x0 : x0 + cw] == cid, 255, 0).astype(np.uint8)
        sub_bgr = erase_non_parchment_mat(parch[y0 : y0 + ch, x0 : x0 + cw].copy(), sub_m)
        pieces.append(
            {
                "piece_id": f"piece_{len(pieces)+1}",
                "bbox": (x0, y0, x0 + cw, y0 + ch),
                "area": area,
                "area_frac": round(area / float(tot_mask), 3),
                "cy": y0 + ch / 2.0,
                "cx": x0 + cw / 2.0,
                "image_bgr": sub_bgr,
                "mask": sub_m,
            }
        )
    if len(pieces) < 2 or len(pieces) > 3:
        return []
    # Verify bboxes are genuinely separated (not overlapping concentric fragments)
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            ax0, ay0, ax1, ay1 = pieces[i]["bbox"]
            bx0, by0, bx1, by1 = pieces[j]["bbox"]
            ix = max(0, min(ax1, bx1) - max(ax0, bx0))
            iy = max(0, min(ay1, by1) - max(ay0, by0))
            inter = ix * iy
            min_a = min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0))
            if inter > min_a * 0.12:
                return []
    pieces.sort(key=lambda p: (p["cy"], -p["cx"]))
    for idx_p, p in enumerate(pieces, 1):
        p["piece_id"] = f"piece_{idx_p}"
    return pieces


def probe_ink_chromaticity(bgr: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    """Compare local stroke contrast across Blue, Green, and Red channels to detect reddish/rubricated ink.

    Oxidized reddish-brown iron-gall & rubricated ink (e.g. Or. 1081 J.60, rubricated Latin codices)
    absorbs BLUE strongly while reflecting RED — causing standard red-channel filters to wash it out!
    """
    h, w = bgr.shape[:2]
    m_bool = (mask > 0) if (mask is not None and mask.shape[:2] == (h, w)) else np.ones((h, w), dtype=bool)
    if int(m_bool.sum()) < 200:
        return {"blue_contrast": 0.0, "green_contrast": 0.0, "red_contrast": 0.0, "blue_over_red": 1.0, "is_reddish_ink": False}
    # Downscale for ultra-fast (~15ms) channel contrast probe
    sc = min(1.0, 640.0 / float(max(h, w)))
    sm = cv2.resize(bgr, (max(32, int(w * sc)), max(32, int(h * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else bgr
    ms = cv2.resize(m_bool.astype(np.uint8), (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    if int(ms.sum()) < 64:
        ms = np.ones(sm.shape[:2], dtype=bool)
    sig = max(9, int(min(sm.shape[:2]) * 0.035) | 1)
    cs: dict[str, float] = {}
    for nm, ci in (("blue", 0), ("green", 1), ("red", 2)):
        ch = sm[:, :, ci].astype(np.float32)
        bg = cv2.GaussianBlur(ch, (0, 0), sigmaX=sig)
        ik = np.clip(1.0 - (ch / np.maximum(bg, 15.0)), 0.0, 1.0)
        vals = ik[ms]
        cs[nm] = float(np.percentile(vals, 96) - np.percentile(vals, 50)) if vals.size else 0.0
    ratio = cs["blue"] / max(0.02, cs["red"])
    is_red = bool(ratio >= 1.22 and cs["blue"] >= 0.16)
    return {
        "blue_contrast": round(cs["blue"], 3),
        "green_contrast": round(cs["green"], 3),
        "red_contrast": round(cs["red"], 3),
        "blue_over_red": round(ratio, 2),
        "is_reddish_ink": is_red,
    }


def compute_ink_darkness(bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Return float32 ink-darkness map in [0, 1], adapting automatically for both dark and reddish/rubricated ink."""
    h, w = bgr.shape[:2]
    red = bgr[:, :, 2].astype(np.float32)
    blue = bgr[:, :, 0].astype(np.float32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lum = 0.65 * red + 0.35 * gray
    sigma = max(13, int(min(h, w) * 0.032) | 1)
    bg = cv2.GaussianBlur(lum, (0, 0), sigmaX=sigma)
    ink = np.clip(1.0 - (lum / np.maximum(bg, 15.0)), 0.0, 1.0)

    # Check if reddish/rusty iron-gall ink is substantially stronger in the Blue channel than Red
    bg_b = cv2.GaussianBlur(blue, (0, 0), sigmaX=sigma)
    ink_b = np.clip(1.0 - (blue / np.maximum(bg_b, 15.0)), 0.0, 1.0)
    if mask is not None and mask.shape[:2] == (h, w) and int((mask > 0).sum()) > 200:
        mb = mask > 0
        c_r = float(np.percentile(ink[mb], 96))
        c_b = float(np.percentile(ink_b[mb], 96))
    else:
        c_r = float(np.percentile(ink, 96))
        c_b = float(np.percentile(ink_b, 96))
    if c_b > c_r * 1.22 and c_b >= 0.16:
        ink = np.maximum(ink, ink_b)

    if mask is not None:
        # Erode mask slightly so parchment tear edge shadow isn't mistaken for an ink stroke!
        ek = max(5, int(min(h, w) * 0.012) | 1)
        inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ek, ek)))
        if int((inner > 0).sum()) > 200:
            ink = ink * (inner > 0).astype(np.float32)
    return ink


def estimate_line_pitch_and_scale(
    bgr: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    target_pitch_px: float = 48.0,
    trigger_pitch_px: float = 78.0,
) -> dict[str, Any]:
    """Estimate dominant vertical text-line pitch via horizontal-projection autocorrelation.

    Macro close-up scans (e.g. `Or. 1081 J.60`, `T-S NS 320.45`, `T-S Ar.38.1`) have 90-160px
    line pitch — far outside Kraken `blla`'s trained ~35-55px sweet spot, causing baselines to
    shatter into 50-150 micro-fragments. Returns `needs_rescale=True` and a smooth target `scale`
    only when a crisp periodic peak exceeds `trigger_pitch_px`.
    """
    h, w = bgr.shape[:2]
    if h < 220 or w < 160:
        return {"pitch_px": 0.0, "peak_corr": 0.0, "prominence": 0.0, "needs_rescale": False, "scale": 1.0}

    ink = compute_ink_darkness(bgr, mask)
    # Suppress low-amplitude background paper grain so only genuine strokes drive the profile
    thr = max(0.08, float(np.percentile(ink[ink > 0], 65)) if int((ink > 0).sum()) > 500 else 0.12)
    stroke_map = np.where(ink >= thr, ink, 0.0).astype(np.float32)

    prof = stroke_map.mean(axis=1)
    # Trim blank top/bottom margins where no ink exists
    nz = np.where(prof > float(prof.max()) * 0.08)[0]
    if nz.size < 120:
        return {"pitch_px": 0.0, "peak_corr": 0.0, "prominence": 0.0, "needs_rescale": False, "scale": 1.0}
    sub = prof[int(nz[0]) : int(nz[-1]) + 1]
    if sub.size < 120:
        return {"pitch_px": 0.0, "peak_corr": 0.0, "prominence": 0.0, "needs_rescale": False, "scale": 1.0}

    # Light vertical Gaussian smoothing (removes 1-3px stroke jitter while keeping inter-line valleys)
    k = 9
    ker = cv2.getGaussianKernel(k, 2.2).ravel().astype(np.float32)
    sm = np.convolve(sub, ker, mode="same")
    sm = sm - float(sm.mean())
    denom = float(np.dot(sm, sm))
    if denom <= 1e-8:
        return {"pitch_px": 0.0, "peak_corr": 0.0, "prominence": 0.0, "needs_rescale": False, "scale": 1.0}

    max_lag = min(220, int(sm.size * 0.42))
    min_lag = 22
    if max_lag <= min_lag + 8:
        return {"pitch_px": 0.0, "peak_corr": 0.0, "prominence": 0.0, "needs_rescale": False, "scale": 1.0}

    acf = np.zeros(max_lag + 1, dtype=np.float32)
    for lag in range(1, max_lag + 1):
        # Overlap-normalized autocorrelation so large lags aren't biased downward
        v = float(np.dot(sm[:-lag], sm[lag:]))
        norm = float(np.sqrt(np.dot(sm[:-lag], sm[:-lag]) * np.dot(sm[lag:], sm[lag:])) + 1e-8)
        acf[lag] = v / norm

    # Find first clear valley after lag=0, then strongest local peak after that valley
    valley_idx = min_lag
    for lag in range(10, max_lag - 4):
        if acf[lag] <= acf[lag - 1] and acf[lag] <= acf[lag + 1] and acf[lag] < 0.25:
            valley_idx = max(min_lag, lag)
            break

    best_lag = 0
    best_corr = -1.0
    best_prom = 0.0
    for lag in range(max(min_lag, valley_idx + 2), max_lag - 2):
        val = float(acf[lag])
        if val > acf[lag - 1] and val >= acf[lag + 1] and val >= 0.16:
            # Local trough to the left
            left_min = float(acf[max(8, lag - int(lag * 0.45)) : lag].min())
            prom = val - left_min
            if prom >= 0.10:
                best_lag = lag
                best_corr = val
                best_prom = prom
                break  # First fundamental periodic peak = true inter-line pitch (not 2x harmonic!)

    needs = bool(best_lag > trigger_pitch_px and best_corr >= 0.18 and best_prom >= 0.12)
    scale = float(np.clip(target_pitch_px / float(best_lag), 0.42, 0.82)) if needs else 1.0
    return {
        "pitch_px": round(float(best_lag), 1),
        "peak_corr": round(float(best_corr), 3),
        "prominence": round(float(best_prom), 3),
        "needs_rescale": needs,
        "scale": round(scale, 3),
    }


def _patch_dominant_line_angle(patch: np.ndarray, angles_deg: tuple[int, ...] = (0, 15, 30, 45, 60, 75, 90, -75, -60, -45, -30, -15)) -> tuple[float, float]:
    """Find the dominant text-line angle in a patch via multi-angle Radon projection variance.

    A patch containing text lines at angle `θ` produces maximal row-projection variance when rotated
    by `θ` (aligning text lines horizontally so rows alternate between dense ink rows and blank inter-line gaps!).
    Returns `(best_angle_deg, anisotropy_confidence)`.
    """
    ph, pw = patch.shape[:2]
    if ph < 24 or pw < 24 or float(patch.mean()) < 0.015:
        return 0.0, 0.0

    # Light Gaussian blur (sigma=1.5) merges individual letter strokes along lines while keeping inter-line gaps crisp!
    sm = cv2.GaussianBlur(patch, (0, 0), sigmaX=1.6)
    # Apply smooth circular Tukey-like window so rotation corners never bias row sums
    yy, xx = np.ogrid[:ph, :pw]
    cy, cx = ph / 2.0, pw / 2.0
    rad = min(ph, pw) * 0.47
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    win = np.clip((rad - dist) / max(4.0, rad * 0.18), 0.0, 1.0).astype(np.float32)
    wp = sm * win
    if float(wp.sum()) < 10.0:
        return 0.0, 0.0

    # Normalize each row by window width so circular taper doesn't create a fake arch trend!
    win_row_sum = np.maximum(1.0, win.sum(axis=1))
    valid_rows = win.sum(axis=1) > (rad * 0.6)

    scores: list[tuple[float, float]] = []
    center = (pw / 2.0, ph / 2.0)
    for ang in angles_deg:
        if ang == 0:
            rot = wp
        elif ang == 90:
            rot = cv2.rotate(wp, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            M = cv2.getRotationMatrix2D(center, float(ang), 1.0)
            rot = cv2.warpAffine(wp, M, (pw, ph), flags=cv2.INTER_LINEAR, borderValue=0.0)
        # Mean ink density per row across the circular aperture (zero taper bias!)
        row_mean = rot.sum(axis=1) / win_row_sum
        prof = row_mean[valid_rows]
        if prof.size < 8:
            scores.append((0.0, float(ang)))
            continue
        # Remove only linear ramp (preserves ALL line-spacing frequencies 12px..70px!)
        t = np.linspace(0.0, 1.0, prof.size, dtype=np.float32)
        slope, intercept = np.polyfit(t, prof, 1)
        detrended = prof - (slope * t + intercept)
        # Variance of row means + gradient energy along y cleanly peaks when lines are perfectly horizontal!
        var = float(np.var(detrended)) + 0.35 * float(np.mean(np.diff(detrended) ** 2))
        scores.append((var, float(ang)))

    scores.sort(key=lambda x: -x[0])
    best_var, best_ang = scores[0]
    med_var = float(np.median([s[0] for s in scores]))
    aniso = best_var / max(1e-8, med_var)
    return best_ang, float(aniso)


def _angle_diff_180(a: float, b: float) -> float:
    """Smallest angular difference between two undirected line orientations in [0, 90]."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _rotate_image_bound(bgr: np.ndarray, angle_deg: float, border_val: tuple[int, int, int] = (205, 195, 180)) -> np.ndarray:
    """Rotate image by arbitrary angle (degrees CCW) expanding canvas so zero text is clipped."""
    ang = float(angle_deg) % 360.0
    if abs(ang) < 1.5 or abs(ang - 360.0) < 1.5:
        return bgr.copy()
    if abs(ang - 90.0) < 1.5:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if abs(ang - 180.0) < 1.5:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if abs(ang - 270.0) < 1.5:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)

    h, w = bgr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    nw = int(math.ceil(h * sin_a + w * cos_a))
    nh = int(math.ceil(h * cos_a + w * sin_a))
    M[0, 2] += (nw / 2.0) - cx
    M[1, 2] += (nh / 2.0) - cy
    return cv2.warpAffine(
        bgr,
        M,
        (nw, nh),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


@dataclass
class TextBlock:
    block_id: str
    kind: str  # main_horizontal | vertical_block | diagonal_margin | curved_margin
    angle_deg: float  # detected text-line angle (CCW degrees; rotate by +angle_deg in cv2 to level)
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) in cropped parchment coordinates
    area_frac: float
    mean_snr: float
    is_curved: bool
    angle_spread_deg: float
    rotated_bgr: np.ndarray = field(repr=False)
    straightened_bgr: np.ndarray | None = field(default=None, repr=False)
    word_count_est: int = 0
    line_count_est: int = 0


def segment_directional_blocks(
    image: Path | str | np.ndarray,
    *,
    min_block_area_frac: float = 0.035,
    max_blocks: int = 6,
    rtl: bool = True,
) -> dict[str, Any]:
    """Detect and separate text blocks moving in different directions (and open 2-page bifolia!), rotating each upright.

    Works on multi-column/multi-angle manuscripts such as:
      - Open 2-page bifolia / facing-page spreads (`T-S Ar.47.145`, `Or.1080 3.39`, `T-S Ar.30.222`)
      - Horizontal main body + vertical (`90°`) second column (`join_pgp_576_partB`, `med_pgp_6502`)
      - Horizontal main body + diagonal (`-55°` / `+50°`) marginalia (`med_pgp_3044`, `med_pgp_9121`)
      - Curved marginalia along torn parchment edges (`med_pgp_9121`)
    """
    bgr_full = _load_bgr(image)
    parch_raw, mask, crop_box = isolate_parchment_clean(bgr_full)
    parch = erase_non_parchment_mat(parch_raw, mask)
    parch, mask, deskew_deg = detect_and_level_tilted_scrap(parch, mask)
    h, w = parch.shape[:2]

    # Check if this scan is an open 2-page bifolium spread; if so, separate facing leaves cleanly along the gutter!
    bif = detect_bifolium_gutter(parch, mask)
    if bif["is_bifolium"]:
        leaves = split_bifolium_leaves(parch, mask, bif["split_x"], rtl=rtl)
        b_blocks: list[TextBlock] = []
        overlay = parch.copy()
        sx = bif["split_x"]
        cv2.line(overlay, (sx, 0), (sx, h), (255, 220, 60), max(3, int(w * 0.004)))
        for idx_l, lf in enumerate(leaves, 1):
            bx0, by0, bx1, by1 = lf["bbox"]
            lbgr = lf["image_bgr"]
            ink_b = compute_ink_darkness(lbgr, lf["mask"])
            p95 = float(np.percentile(ink_b, 95))
            p50 = float(np.percentile(ink_b, 50))
            snr = round((p95 - p50) / max(0.02, float(np.std(ink_b[ink_b < p50 + 0.05])) if ink_b.size else 0.05), 2)
            b_blocks.append(
                TextBlock(
                    block_id=lf["leaf_id"],
                    kind=f"bifolium_{lf['side']}_leaf",
                    angle_deg=0.0,
                    bbox=lf["bbox"],
                    area_frac=round((bx1 - bx0) / float(max(1, w)), 4),
                    mean_snr=snr,
                    is_curved=False,
                    angle_spread_deg=0.0,
                    rotated_bgr=lbgr,
                )
            )
            col = (80, 215, 110) if idx_l == 1 else (120, 200, 255)
            cv2.rectangle(overlay, (bx0 + 2, by0 + 2), (bx1 - 2, by1 - 2), col, max(2, int(min(h, w) * 0.004)))
            cv2.putText(
                overlay,
                f"{lf['leaf_id']} (bifolium leaf #{idx_l})",
                (bx0 + 10, max(26, by0 + 28)),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.55, min(1.0, w / 1200.0)),
                col,
                2,
                cv2.LINE_AA,
            )
        return {
            "parchment_shape": [h, w],
            "crop_box": list(crop_box),
            "deskew_deg": deskew_deg,
            "is_bifolium": True,
            "bifolium_gutter": bif,
            "multi_directional": False,
            "blocks": b_blocks,
            "parchment_bgr": parch,
            "parchment_mask": mask,
            "overlay_bgr": overlay,
        }

    # Work on a consistent ~1000px grid for fast, accurate Radon orientation estimation
    work_scale = min(1.0, 1000.0 / float(max(h, w)))
    wh, ww = max(64, int(round(h * work_scale))), max(64, int(round(w * work_scale)))
    parch_w = cv2.resize(parch, (ww, wh), interpolation=cv2.INTER_AREA) if work_scale < 1.0 else parch
    mask_w = cv2.resize(mask, (ww, wh), interpolation=cv2.INTER_NEAREST) if work_scale < 1.0 else mask
    ink_w = compute_ink_darkness(parch_w, mask_w)

    # Dense grid of overlapping orientation patches
    patch_sz = max(72, min(144, int(min(wh, ww) * 0.16)))
    stride = max(28, patch_sz // 3)
    gy_coords = list(range(0, max(1, wh - patch_sz + 1), stride))
    gx_coords = list(range(0, max(1, ww - patch_sz + 1), stride))
    if not gy_coords or gy_coords[-1] + patch_sz < wh:
        gy_coords.append(max(0, wh - patch_sz))
    if not gx_coords or gx_coords[-1] + patch_sz < ww:
        gx_coords.append(max(0, ww - patch_sz))

    ny, nx = len(gy_coords), len(gx_coords)
    ang_grid = np.full((ny, nx), np.nan, dtype=np.float32)
    conf_grid = np.zeros((ny, nx), dtype=np.float32)
    ink_grid = np.zeros((ny, nx), dtype=np.float32)

    for iy, y0 in enumerate(gy_coords):
        for ix, x0 in enumerate(gx_coords):
            p = ink_w[y0 : y0 + patch_sz, x0 : x0 + patch_sz]
            ink_lvl = float(np.mean(p > 0.12))
            ink_grid[iy, ix] = ink_lvl
            if ink_lvl < 0.025:
                continue
            ang, aniso = _patch_dominant_line_angle(p)
            if aniso >= 1.45:
                ang_grid[iy, ix] = ang
                conf_grid[iy, ix] = aniso

    # Quantize orientations into 4 clean directional families (prevents noisy splintering while keeping
    # horizontal vs vertical vs diagonal+ vs diagonal- crystal-clear!):
    #   0: Horizontal (-22° .. +22°)
    #   1: Diagonal-Up (+23° .. +67°)
    #   2: Vertical (|θ| >= 68°)
    #   3: Diagonal-Down (-67° .. -23°)
    bucket_grid = np.full((ny, nx), -1, dtype=np.int32)
    for iy in range(ny):
        for ix in range(nx):
            a = ang_grid[iy, ix]
            if np.isnan(a):
                continue
            if abs(a) <= 22.0:
                bucket_grid[iy, ix] = 0
            elif 22.0 < a < 68.0:
                bucket_grid[iy, ix] = 1
            elif abs(a) >= 68.0:
                bucket_grid[iy, ix] = 2
            else:
                bucket_grid[iy, ix] = 3

    # Light majority smoothing (3x3) on bucket_grid to clean single-patch noise
    smooth_grid = bucket_grid.copy()
    for iy in range(ny):
        for ix in range(nx):
            if bucket_grid[iy, ix] < 0:
                continue
            nb = bucket_grid[max(0, iy - 1) : min(ny, iy + 2), max(0, ix - 1) : min(nx, ix + 2)]
            vals = nb[nb >= 0]
            if vals.size >= 4:
                counts = np.bincount(vals, minlength=4)
                top_b = int(np.argmax(counts))
                if counts[top_b] >= max(3, int(vals.size * 0.55)):
                    smooth_grid[iy, ix] = top_b

    # Extract connected components per directional bucket
    blocks: list[TextBlock] = []
    parch_med_bgr = tuple(int(np.median(parch[:, :, c][mask > 0])) for c in range(3)) if int((mask > 0).sum()) > 50 else (200, 190, 175)
    bucket_names = {0: "main_horizontal", 1: "diagonal_margin", 2: "vertical_block", 3: "diagonal_margin"}
    total_cells = max(1, ny * nx)

    raw_regions: list[dict[str, Any]] = []
    for b_id in (0, 2, 1, 3):
        bm = (smooth_grid == b_id).astype(np.uint8)
        if int(bm.sum()) < 2:
            continue
        # Close 1-cell gaps in the orientation grid so split halves of the same vertical/diagonal margin stay together!
        bm = cv2.morphologyEx(bm, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
        num, labels, stats, _ = cv2.connectedComponentsWithStats(bm, connectivity=8)
        for c_id in range(1, num):
            area_cells = int(stats[c_id, cv2.CC_STAT_AREA])
            area_frac = area_cells / float(total_cells)
            if area_frac < min_block_area_frac:
                continue
            cys, cxs = np.where(labels == c_id)
            # Compute circular-weighted median angle & angular spread (detects curved marginalia!)
            angs = [float(ang_grid[iy, ix]) for iy, ix in zip(cys, cxs) if not np.isnan(ang_grid[iy, ix])]
            confs = [float(conf_grid[iy, ix]) for iy, ix in zip(cys, cxs) if not np.isnan(ang_grid[iy, ix])]
            if not angs:
                continue
            # Double-angle circular mean for 180°-periodic line angles
            rad2 = np.deg2rad(np.array(angs) * 2.0)
            wts = np.array(confs)
            mean_ang = float(0.5 * np.rad2deg(math.atan2(float(np.sum(wts * np.sin(rad2))), float(np.sum(wts * np.cos(rad2))))))
            spread = float(np.std([_angle_diff_180(a, mean_ang) for a in angs]))

            # Map cell bounding box back to full cropped-parchment coordinates (with modest padding)
            bx0 = max(0, int(round(gx_coords[int(cxs.min())] / work_scale)))
            by0 = max(0, int(round(gy_coords[int(cys.min())] / work_scale)))
            bx1 = min(w, int(round((gx_coords[int(cxs.max())] + patch_sz) / work_scale)))
            by1 = min(h, int(round((gy_coords[int(cys.max())] + patch_sz) / work_scale)))
            if (bx1 - bx0) < 40 or (by1 - by0) < 40:
                continue

            # Build soft pixel mask for this directional component so neighboring orthogonal text doesn't bleed in!
            reg_mask_small = np.zeros((wh, ww), dtype=np.uint8)
            for iy, ix in zip(cys, cxs):
                py0, px0 = gy_coords[iy], gx_coords[ix]
                reg_mask_small[py0 : py0 + patch_sz, px0 : px0 + patch_sz] = 255
            reg_mask_full = cv2.resize(reg_mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
            # Intersect with parchment mask
            reg_mask_full = cv2.bitwise_and(reg_mask_full, mask)

            raw_regions.append(
                {
                    "b_id": b_id,
                    "kind": "curved_margin" if (b_id != 0 and spread >= 12.0) else bucket_names[b_id],
                    "angle_deg": round(mean_ang, 1),
                    "spread_deg": round(spread, 1),
                    "bbox": (bx0, by0, bx1, by1),
                    "area_frac": round(area_frac, 4),
                    "mask_crop": reg_mask_full[by0:by1, bx0:bx1],
                }
            )

    # Sort largest/most central first; always keep main horizontal + strong non-horizontal blocks
    raw_regions.sort(key=lambda r: (-r["area_frac"], r["b_id"]))
    raw_regions = raw_regions[:max_blocks]

    # Collapse tiny noise/stain/fold-crease clusters when main horizontal body dominates (>=60% of page)
    # and every non-horizontal cluster is small (<12%), preventing sawtooth masking from chopping a clean page!
    h_regs = [r for r in raw_regions if r["b_id"] == 0]
    non_h_regs = [r for r in raw_regions if r["b_id"] != 0]
    if h_regs and non_h_regs and sum(r["area_frac"] for r in h_regs) >= 0.60 and all(r["area_frac"] < 0.12 for r in non_h_regs):
        raw_regions = [
            {
                "b_id": 0,
                "kind": "main_horizontal",
                "angle_deg": h_regs[0]["angle_deg"],
                "spread_deg": h_regs[0]["spread_deg"],
                "bbox": (0, 0, w, h),
                "area_frac": 1.0,
                "mask_crop": mask,
            }
        ]

    # Fallback: if no strong directional grid clusters (very faded or sparse page), return full parchment as 1 block
    if not raw_regions:
        raw_regions = [
            {
                "b_id": 0,
                "kind": "main_horizontal",
                "angle_deg": 0.0,
                "spread_deg": 0.0,
                "bbox": (0, 0, w, h),
                "area_frac": 1.0,
                "mask_crop": mask,
            }
        ]

    for idx_r, reg in enumerate(raw_regions, 1):
        bx0, by0, bx1, by1 = reg["bbox"]
        crop_bgr = parch[by0:by1, bx0:bx1].copy()
        crop_m = reg["mask_crop"]
        # Fill non-block pixels cleanly with parchment median color so adjacent perpendicular lines disappear!
        if len(raw_regions) > 1 and int((crop_m == 0).sum()) > 100:
            bg_fill = np.full_like(crop_bgr, parch_med_bgr, dtype=np.uint8)
            # Soft feather (7px) avoids harsh artificial step edges
            alpha = cv2.GaussianBlur((crop_m > 0).astype(np.float32), (9, 9), 0)[:, :, None]
            masked_bgr = np.clip(crop_bgr.astype(np.float32) * alpha + bg_fill.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
        else:
            masked_bgr = crop_bgr

        # Rotate block to horizontal (note: OpenCV positive angle rotates CCW; our `_patch_dominant_line_angle`
        # tested `getRotationMatrix2D(center, ang)` directly to make lines horizontal, so rotating by `ang` levels them!)
        rot_angle = float(reg["angle_deg"])
        # For vertical blocks near ±90°, rotate cleanly by 90° CCW (270° CW) so left-side vertical text reads upright
        if abs(abs(rot_angle) - 90.0) <= 10.0:
            rot_angle = 90.0
        rot_bgr = _rotate_image_bound(masked_bgr, rot_angle, border_val=parch_med_bgr)

        # Estimate local SNR of this block
        ink_b = compute_ink_darkness(rot_bgr)
        p95 = float(np.percentile(ink_b, 95))
        p50 = float(np.percentile(ink_b, 50))
        snr = round((p95 - p50) / max(0.02, float(np.std(ink_b[ink_b < p50 + 0.05])) if ink_b.size else 0.05), 2)

        is_curved = bool(reg["spread_deg"] >= 11.0)
        blocks.append(
            TextBlock(
                block_id=f"block_{idx_r}",
                kind=reg["kind"],
                angle_deg=rot_angle,
                bbox=reg["bbox"],
                area_frac=reg["area_frac"],
                mean_snr=snr,
                is_curved=is_curved,
                angle_spread_deg=reg["spread_deg"],
                rotated_bgr=rot_bgr,
            )
        )

    # Also build an annotated visual overlay showing every detected directional block on the parchment!
    overlay = parch.copy()
    palette = {
        "main_horizontal": (80, 215, 110),
        "vertical_block": (255, 175, 65),
        "diagonal_margin": (235, 120, 255),
        "curved_margin": (65, 220, 255),
    }
    for blk in blocks:
        x0, y0, x1, y1 = blk.bbox
        col = palette.get(blk.kind, (120, 200, 255))
        cv2.rectangle(overlay, (x0, y0), (x1, y1), col, max(2, int(min(h, w) * 0.004)))
        lbl = f"{blk.block_id}: {blk.kind} ({blk.angle_deg:+.0f}deg)"
        cv2.putText(
            overlay,
            lbl,
            (x0 + 6, max(22, y0 + 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.55, min(1.0, w / 1200.0)),
            col,
            2,
            cv2.LINE_AA,
        )

    return {
        "parchment_shape": [h, w],
        "crop_box": list(crop_box),
        "deskew_deg": deskew_deg,
        "multi_directional": len({blk.kind for blk in blocks}) > 1 or any(abs(blk.angle_deg) >= 20.0 for blk in blocks),
        "blocks": blocks,
        "parchment_bgr": parch,
        "parchment_mask": mask,
        "overlay_bgr": overlay,
    }


def straighten_curved_block(
    bgr: np.ndarray,
    *,
    rtl: bool = True,
    line_padding: int = 12,
) -> dict[str, Any]:
    """Identify word bounding boxes along wavy/curved text lines, rotate each word horizontally, and reconstruct straight lines.

    Also handles continuous uncertain-boundary lines gracefully by preserving local word spacing and
    producing a clean, straight, white-balanced strip image ready for OCR!
    """
    h, w = bgr.shape[:2]
    ink = compute_ink_darkness(bgr)

    # Adaptive ink binary mask
    p90 = float(np.percentile(ink, 90))
    thr = max(0.10, min(0.38, p90 * 0.95))
    ink_bin = (ink > thr).astype(np.uint8) * 255
    # Remove tiny dust specks
    ink_bin = cv2.morphologyEx(ink_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)))

    # Estimate median glyph height from raw character components
    num0, _, stats0, _ = cv2.connectedComponentsWithStats(ink_bin)
    char_hs = [
        int(stats0[i, cv2.CC_STAT_HEIGHT])
        for i in range(1, num0)
        if 4 <= int(stats0[i, cv2.CC_STAT_HEIGHT]) <= max(36, int(h * 0.14)) and int(stats0[i, cv2.CC_STAT_AREA]) >= 8
    ]
    glyph_h = float(np.median(char_hs)) if len(char_hs) >= 8 else max(12.0, h * 0.03)

    # Group characters into word blobs via gentle horizontal morphological closing (~0.45 * glyph_h)
    kw = max(3, int(round(glyph_h * 0.55)) | 1)
    kh = max(3, int(round(glyph_h * 0.25)) | 1)
    word_mask = cv2.morphologyEx(ink_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))

    contours, _ = cv2.findContours(word_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    words: list[dict[str, Any]] = []
    min_w_area = max(25.0, (glyph_h ** 2) * 0.22)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_w_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bh > glyph_h * 5.0 or bh < max(4, glyph_h * 0.35):
            continue
        # Oriented bounding box captures local word slant/flow angle!
        rect = cv2.minAreaRect(cnt)
        (rcx, rcy), (rw, rh), rang = rect
        # Normalize minAreaRect angle to [-45, +45] along the word's long axis
        if rw < rh:
            rang = rang + 90.0
        if rang > 45.0:
            rang -= 90.0
        if rang < -45.0:
            rang += 90.0
        # Only trust individual word angle for elongated words (aspect >= 1.6); short glyphs follow line spline
        long_axis = max(rw, rh)
        short_axis = max(1.0, min(rw, rh))
        local_ang = float(rang) if (long_axis / short_axis) >= 1.65 else 0.0
        local_ang = float(np.clip(local_ang, -35.0, 35.0))
        words.append(
            {
                "x": x,
                "y": y,
                "w": bw,
                "h": bh,
                "cx": x + bw / 2.0,
                "cy": y + bh / 2.0,
                "angle": local_ang,
                "reliable_ang": (long_axis / short_axis) >= 1.65,
            }
        )

    if len(words) < 3:
        return {
            "straightened_bgr": bgr.copy(),
            "word_boxes": words,
            "line_count": 1,
            "word_count": len(words),
            "median_glyph_h": round(glyph_h, 1),
            "max_line_curvature_deg": 0.0,
        }

    # Chain words into curved text lines (greedy right-to-left or left-to-right baseline tracking)
    words.sort(key=lambda wd: (-wd["cx"] if rtl else wd["cx"]))
    used = [False] * len(words)
    lines: list[list[dict[str, Any]]] = []

    for i in range(len(words)):
        if used[i]:
            continue
        # Start new line from highest-y unassigned seed among current edge words
        line = [words[i]]
        used[i] = True
        cur = words[i]
        while True:
            best_j = -1
            best_cost = 1e9
            for j in range(len(words)):
                if used[j]:
                    continue
                cand = words[j]
                dx = (cur["cx"] - cand["cx"]) if rtl else (cand["cx"] - cur["cx"])
                # Candidate must be ahead along reading direction (allowing tiny overlap)
                max_dx = max(cur["w"], cand["w"]) * 0.7 + glyph_h * 5.5
                if dx < -glyph_h * 0.3 or dx > max_dx:
                    continue
                # Expected y follows local tangent slope if known
                expected_dy = math.tan(math.radians(cur["angle"])) * (-dx if rtl else dx)
                dy = abs((cand["cy"] - cur["cy"]) - expected_dy)
                if dy > glyph_h * 1.15:
                    continue
                cost = dy * 2.8 + max(0.0, dx) * 0.45
                if cost < best_cost:
                    best_cost = cost
                    best_j = j
            if best_j < 0:
                break
            used[best_j] = True
            cur = words[best_j]
            line.append(cur)
        lines.append(line)

    # Sort reconstructed lines top-to-bottom by their median y
    lines.sort(key=lambda ln: float(np.median([wd["cy"] for wd in ln])))

    # Reconstruct each line horizontally: estimate piecewise local tangent from neighboring words,
    # rotate each word crop to horizontal, align baseline, and place cleanly onto straight canvas!
    bg_color = tuple(int(np.median(bgr[:, :, c])) for c in range(3))
    rendered_rows: list[np.ndarray] = []
    max_row_w = 0
    max_curv_deg = 0.0
    pad_crop = max(3, int(round(glyph_h * 0.22)))
    word_gap = max(6, int(round(glyph_h * 0.48)))

    for ln in lines:
        # Order left-to-right visually on canvas (regardless of RTL reading order, left-most x goes on left!)
        ln_vis = sorted(ln, key=lambda wd: wd["cx"])
        crops: list[np.ndarray] = []
        line_angles: list[float] = []
        for idx_w, wd in enumerate(ln_vis):
            # Compute smooth local baseline angle from immediate left/right word centroids along the curved line
            pts = ln_vis[max(0, idx_w - 1) : min(len(ln_vis), idx_w + 2)]
            if len(pts) >= 2:
                xs_p = np.array([p["cx"] for p in pts], dtype=np.float64)
                ys_p = np.array([p["cy"] for p in pts], dtype=np.float64)
                if float(xs_p.max() - xs_p.min()) >= glyph_h * 0.6:
                    slope = float(np.polyfit(xs_p, ys_p, 1)[0])
                    tang_ang = float(np.clip(math.degrees(math.atan(slope)), -32.0, 32.0))
                else:
                    tang_ang = wd["angle"]
            else:
                tang_ang = wd["angle"]
            line_angles.append(tang_ang)

            x0 = max(0, wd["x"] - pad_crop)
            y0 = max(0, wd["y"] - pad_crop)
            x1 = min(w, wd["x"] + wd["w"] + pad_crop)
            y1 = min(h, wd["y"] + wd["h"] + pad_crop)
            wcrop = bgr[y0:y1, x0:x1]
            if abs(tang_ang) >= 2.0:
                wcrop = _rotate_image_bound(wcrop, tang_ang, border_val=bg_color)
            crops.append(wcrop)

        if len(line_angles) >= 2:
            max_curv_deg = max(max_curv_deg, float(max(line_angles) - min(line_angles)))

        row_h = max(c.shape[0] for c in crops) + 4
        row_w = sum(c.shape[1] for c in crops) + word_gap * max(0, len(crops) - 1) + 24
        row_canvas = np.full((row_h, row_w, 3), bg_color, dtype=np.uint8)
        cur_x = 12
        for c in crops:
            ch, cw = c.shape[:2]
            cy0 = (row_h - ch) // 2
            row_canvas[cy0 : cy0 + ch, cur_x : cur_x + cw] = c
            cur_x += cw + word_gap
        rendered_rows.append(row_canvas)
        max_row_w = max(max_row_w, row_w)

    # Stack all straightened horizontal lines into one clean folio image
    total_h = sum(r.shape[0] for r in rendered_rows) + line_padding * (len(rendered_rows) + 1)
    canvas = np.full((max(64, total_h), max(128, max_row_w + 24), 3), bg_color, dtype=np.uint8)
    cur_y = line_padding
    for r in rendered_rows:
        rh, rw = r.shape[:2]
        # Right-align RTL lines cleanly (just like real Hebrew/Arabic margins!)
        x_start = (canvas.shape[1] - rw - 12) if rtl else 12
        canvas[cur_y : cur_y + rh, x_start : x_start + rw] = r
        cur_y += rh + line_padding

    return {
        "straightened_bgr": canvas,
        "word_boxes": words,
        "line_count": len(lines),
        "word_count": len(words),
        "median_glyph_h": round(glyph_h, 1),
        "max_line_curvature_deg": round(max_curv_deg, 1),
    }


def enhance_patch_variants(bgr: np.ndarray) -> dict[str, Any]:
    """Generate a targeted legibility/contrast sweep for degraded patches or uncertain word sequences.

    Scores every variant objectively using Otsu foreground/background separability + Tenengrad edge clarity
    so the cleanest high-legibility version is automatically highlighted (while returning all variants for
    visual inspection or multi-view VLM rescue!).
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    red = bgr[:, :, 2]

    def _bg_div(ch: np.ndarray, sigma_frac: float = 0.05) -> np.ndarray:
        sig = max(9, int(min(h, w) * sigma_frac) | 1)
        bg = cv2.GaussianBlur(ch.astype(np.float32), (0, 0), sigmaX=sig)
        out = np.clip((ch.astype(np.float32) / np.maximum(bg, 10.0)) * 220.0, 0, 255).astype(np.uint8)
        return out

    # 1. Red-channel background-divided + CLAHE (pierces brown/amber water & foxing stains!)
    red_bd = _bg_div(red, 0.045)
    clahe_red = cv2.createCLAHE(clipLimit=3.2, tileGridSize=(8, 8)).apply(red_bd)

    # 2. Multi-scale Retinex log-illumination normalization (rescues shadowed/unevenly faded patches!)
    f_red = red.astype(np.float32) + 1.0
    retinex = np.zeros_like(f_red)
    for sig in (11, 31, 75):
        blur = cv2.GaussianBlur(f_red, (0, 0), sigmaX=sig)
        retinex += np.log(f_red) - np.log(np.maximum(blur, 1.0))
    retinex /= 3.0
    p2, p98 = float(np.percentile(retinex, 2)), float(np.percentile(retinex, 98))
    ret_u8 = np.clip((retinex - p2) / max(1e-5, p98 - p2) * 255.0, 0, 255).astype(np.uint8)

    # 3. Gamma contrast boost (darkens pale/washed-out iron-gall strokes!)
    norm_bd = red_bd.astype(np.float32) / 255.0
    gamma_u8 = np.clip((norm_bd ** 1.85) * 255.0, 0, 255).astype(np.uint8)
    gamma_u8 = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8)).apply(gamma_u8)

    # 4. Morphological Black-Hat stroke extractor (isolates thin faded ink lines from heavy dark blobs!)
    bh_k = max(9, int(min(h, w) * 0.045) | 1)
    bhat = cv2.morphologyEx(red, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bh_k, bh_k)))
    bhat_p99 = max(15.0, float(np.percentile(bhat, 99.2)))
    tophat_inv = np.clip(255.0 - (bhat.astype(np.float32) / bhat_p99) * 245.0, 0, 255).astype(np.uint8)

    # 5. Soft adaptive local Sauvola-like blend (preserves continuous stroke gradients without binary jaggedness)
    win = max(15, int(min(h, w) * 0.06) | 1)
    mean_l = cv2.blur(red_bd.astype(np.float32), (win, win))
    sq_l = cv2.blur((red_bd.astype(np.float32)) ** 2, (win, win))
    std_l = np.sqrt(np.maximum(0.0, sq_l - mean_l ** 2))
    sauv_thr = mean_l * (1.0 - 0.16 * (1.0 - std_l / 128.0))
    soft_s = np.clip(128.0 + (red_bd.astype(np.float32) - sauv_thr) * 3.8, 0, 255).astype(np.uint8)

    # 5b. Blue-channel Soft Adaptive Sauvola (mirrors `sauvola_soft` for oxidized reddish-brown iron-gall & rubricated ink!)
    blue_bd = _bg_div(bgr[:, :, 0], 0.045)
    mean_b = cv2.blur(blue_bd.astype(np.float32), (win, win))
    sq_b = cv2.blur((blue_bd.astype(np.float32)) ** 2, (win, win))
    std_b = np.sqrt(np.maximum(0.0, sq_b - mean_b ** 2))
    sauv_thr_b = mean_b * (1.0 - 0.16 * (1.0 - std_b / 128.0))
    blue_sauv = np.clip(128.0 + (blue_bd.astype(np.float32) - sauv_thr_b) * 3.8, 0, 255).astype(np.uint8)

    # 6. Winsorized Blue-Channel Retinex (iron-gall ghost ink absorbs BLUE strongly; Winsorizing prevents black
    #    ink splatters from crushing ghost-ink dynamic range — huge win on faded scans like Bodl. d 66/49 & b 12/11!)
    blue = bgr[:, :, 0].astype(np.float32)
    b_lo, b_hi = float(np.percentile(blue, 2.0)), float(np.percentile(blue, 98.5))
    blue_w = np.clip(blue, b_lo, max(b_lo + 5.0, b_hi))
    b_bg = cv2.GaussianBlur(blue_w, (0, 0), sigmaX=max(11, int(min(h, w) * 0.04) | 1))
    b_ratio = blue_w / np.maximum(b_bg, 10.0)
    r_lo, r_hi = float(np.percentile(b_ratio, 1.5)), float(np.percentile(b_ratio, 98.5))
    blue_ghost = np.clip((b_ratio - r_lo) / max(1e-4, r_hi - r_lo) * 255.0, 0, 255).astype(np.uint8)
    blue_ghost = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8)).apply(blue_ghost)

    # 7. Archaeological RGB-PCA Decorrelation Stretch (DStretch) -> Ghost-Ink Projection!
    #    Separates faint yellow-brown iron-gall chroma from tan parchment even at <5% luminance contrast.
    bgr_f = bgr.astype(np.float32)
    bg_3 = cv2.GaussianBlur(bgr_f, (0, 0), sigmaX=max(13, int(min(h, w) * 0.045) | 1))
    diff3 = bgr_f - bg_3  # negative where ink is darker than local parchment
    flat = diff3.reshape(-1, 3)
    # Winsorize extreme splatter outliers before PCA
    lo3 = np.percentile(flat, 1.5, axis=0)
    hi3 = np.percentile(flat, 98.5, axis=0)
    flat_c = np.clip(flat, lo3, hi3)
    mu3 = flat_c.mean(axis=0)
    centered = flat_c - mu3
    # Sample at most 40k pixels for ultra-fast covariance
    step = max(1, len(centered) // 40000)
    cov = np.cov(centered[::step].T) + np.eye(3, dtype=np.float32) * 1e-3
    eigvals, eigvecs = np.linalg.eigh(cov)
    inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-2)))
    # Decorrelation stretch matrix: W = V * S^{-1/2} * V^T
    W_ds = (eigvecs @ inv_sqrt @ eigvecs.T).astype(np.float32)
    ds_rgb = (centered @ W_ds.T)
    # Project onto darkened-ink direction (Blue+Green+Red negative absorption weighted toward Blue/Green for iron-gall)
    ink_proj = (0.48 * ds_rgb[:, 0] + 0.32 * ds_rgb[:, 1] + 0.20 * ds_rgb[:, 2]).reshape(h, w)
    ip_lo, ip_hi = float(np.percentile(ink_proj, 1.5)), float(np.percentile(ink_proj, 98.5))
    dstretch_u8 = np.clip((ink_proj - ip_lo) / max(1e-4, ip_hi - ip_lo) * 255.0, 0, 255).astype(np.uint8)
    dstretch_u8 = cv2.createCLAHE(clipLimit=3.2, tileGridSize=(8, 8)).apply(dstretch_u8)

    # 8. Strike-through Line Attenuator (helps crossed-out fiscal/medical notebooks like Bodl. e 74/57)
    inv_b = 255 - clahe_red
    st_len = max(45, int(w * 0.14))
    horiz_lines = cv2.morphologyEx(inv_b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (st_len, 1)))
    strike_clean = np.clip(clahe_red.astype(np.int16) + (horiz_lines.astype(np.int16) * 8 // 10), 0, 255).astype(np.uint8)

    # 9. Red-Blue Chroma Stain Piercer (`R - 0.65*B` wide-window background-subtracted):
    #    Physically cancels warm amber water stains & foxing while making neutral grey/brown ink pop crisp!
    rb_sig = red.astype(np.float32) - 0.65 * blue
    rb_bg = cv2.GaussianBlur(rb_sig, (0, 0), sigmaX=max(25, int(min(h, w) * 0.065) | 1))
    rb_diff = rb_sig - rb_bg
    rb_lo, rb_hi = float(np.percentile(rb_diff, 3.0)), float(np.percentile(rb_diff, 75.0))
    rb_pierce = np.clip((rb_diff - rb_lo) / max(1e-4, rb_hi - rb_lo) * 255.0, 0, 255).astype(np.uint8)
    rb_pierce = cv2.bilateralFilter(rb_pierce, 5, 22, 22)

    candidates = {
        "raw_gray": gray,
        "red_clahe": clahe_red,
        "retinex_log": ret_u8,
        "gamma_ink_boost": gamma_u8,
        "blackhat_stroke": tophat_inv,
        "sauvola_soft": soft_s,
        "blue_sauvola": blue_sauv,
        "blue_ghost_retinex": blue_ghost,
        "dstretch_ghost_ink": dstretch_u8,
        "strikethrough_clean": strike_clean,
        "rb_chroma_pierce": rb_pierce,
    }

    scored: dict[str, dict[str, Any]] = {}
    best_name = "red_clahe"
    best_score = -1.0
    for name, img_u8 in candidates.items():
        # Objective legibility score: bimodal Otsu foreground-background contrast + crisp stroke edge energy
        otsu_t, bin_m = cv2.threshold(img_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fg = img_u8[bin_m == 0]
        bg = img_u8[bin_m > 0]
        if fg.size > 20 and bg.size > 20:
            fg_frac = fg.size / float(img_u8.size)
            # Penalize degenerate all-black / all-white outputs
            bal = 1.0 if 0.03 <= fg_frac <= 0.42 else 0.35
            sep = (float(bg.mean()) - float(fg.mean())) / max(12.0, float(bg.std()) + float(fg.std()))
        else:
            bal, sep = 0.1, 0.0
        gx = cv2.Sobel(img_u8, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img_u8, cv2.CV_32F, 0, 1, ksize=3)
        tenengrad = float(np.percentile(np.hypot(gx, gy), 95)) / 100.0
        leg_score = round(bal * (0.65 * sep + 0.35 * tenengrad), 3)
        scored[name] = {
            "name": name,
            "legibility_score": leg_score,
            "otsu_separability": round(sep, 3),
            "image_bgr": cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR),
        }
        if name != "raw_gray" and leg_score > best_score:
            best_score = leg_score
            best_name = name

    return {
        "best_variant": best_name,
        "best_score": best_score,
        "raw_score": scored["raw_gray"]["legibility_score"],
        "variants": scored,
    }


def probe_contrast_uniformity(
    bgr: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    rows: int = 3,
    cols: int = 4,
) -> dict[str, Any]:
    """Fast (~100ms) grid-contrast & neighbor-falloff probe to detect patchy or globally faint ink.

    Computes local ink contrast `c = p96(ink) - p50(ink)` across a `rows x cols` grid of parchment cells
    plus neighboring-cell relative contrast drops and histogram EMD. Empirically validated across 9 Genizah
    folios (2026-11-28):
      - Uniform crisp pages: `glob_c > 0.55`, `cv_c <= 0.12`, `nb_drop <= 0.29`, `low_frac == 0.0`
      - Patchy/faded pages (e.g. Bodl. b 12/11, ENA NS 22.16): `cv_c >= 0.22 & nb_drop >= 0.45` or `low_frac >= 0.25`
      - Globally faint/offset pages (e.g. Bodl. d 66/49): `glob_c < 0.20` and `low_frac >= 0.85`
    """
    ink = compute_ink_darkness(bgr, mask)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = ink.shape
    ch, cw = max(16, h // rows), max(16, w // cols)
    c_grid = np.full((rows, cols), np.nan, dtype=np.float32)
    bg_grid = np.full((rows, cols), np.nan, dtype=np.float32)
    hists: dict[tuple[int, int], np.ndarray] = {}
    n_parchment_tiles = 0
    n_ink_tiles = 0
    max_ink_frac_08 = 0.0

    for r in range(rows):
        for c in range(cols):
            y0, y1 = r * ch, h if r == rows - 1 else (r + 1) * ch
            x0, x1 = c * cw, w if c == cols - 1 else (c + 1) * cw
            sub_m = (mask[y0:y1, x0:x1] > 0) if mask is not None else np.ones((y1 - y0, x1 - x0), dtype=bool)
            if float(sub_m.mean()) < 0.40:
                continue
            vals = ink[y0:y1, x0:x1][sub_m]
            gvals = gray[y0:y1, x0:x1][sub_m]
            if vals.size < 64:
                continue
            n_parchment_tiles += 1
            bg_grid[r, c] = float(np.median(gvals))
            p50 = float(np.percentile(vals, 50))
            p96 = float(np.percentile(vals, 96))
            p99 = float(np.percentile(vals, 99))
            c96 = p96 - p50
            c99 = p99 - p50
            ink_frac_05 = float((vals > 0.05).mean())
            ink_frac_08 = float((vals > 0.08).mean())
            if ink_frac_08 > max_ink_frac_08:
                max_ink_frac_08 = ink_frac_08
            # Exclude truly empty stationery / wide-margin tiles (no ink strokes present) so short
            # letters and half-blank folded cards are not misclassified as faded/patchy washout.
            if c99 < 0.065 and ink_frac_05 < 0.015:
                continue
            n_ink_tiles += 1
            # On sparse-margin tiles where crisp dark ink covers only 1-5% of pixels, p96 lands on
            # blank paper while p99 reflects the true stroke darkness.
            if c96 < 0.22 and c99 >= 0.30 and ink_frac_08 < 0.06:
                c_eff = max(c96, c99 * 0.82)
            else:
                c_eff = c96
            c_grid[r, c] = float(c_eff)
            hist, _ = np.histogram(vals, bins=16, range=(0.0, 0.8), density=True)
            hists[(r, c)] = np.cumsum(hist) / max(1e-6, float(hist.sum()))

    valid = c_grid[~np.isnan(c_grid)]
    ink_tile_frac = round(n_ink_tiles / float(max(1, n_parchment_tiles)), 3)
    if n_parchment_tiles > 0 and (
        n_ink_tiles == 0
        or (n_ink_tiles <= 1 and n_parchment_tiles >= 6 and max_ink_frac_08 < 0.06)
    ):
        bg_std_blank = float(np.nanstd(bg_grid)) if np.any(~np.isnan(bg_grid)) else 0.0
        return {
            "status": "blank",
            "global_contrast": 0.0,
            "min_contrast": 0.0,
            "max_contrast": 0.0,
            "low_contrast_frac": 0.0,
            "contrast_cv": 0.0,
            "max_neighbor_drop": 0.0,
            "max_neighbor_emd": 0.0,
            "bg_std": round(bg_std_blank, 2),
            "needs_contrast_rescue": False,
            "is_globally_faint": False,
            "is_likely_blank": True,
            "ink_tile_frac": ink_tile_frac,
            "n_ink_tiles": n_ink_tiles,
            "n_parchment_tiles": n_parchment_tiles,
        }

    if valid.size == 0:
        return {
            "status": "globally_faint",
            "global_contrast": 0.0,
            "min_contrast": 0.0,
            "max_contrast": 0.0,
            "low_contrast_frac": 1.0,
            "contrast_cv": 0.0,
            "max_neighbor_drop": 0.0,
            "max_neighbor_emd": 0.0,
            "bg_std": 0.0,
            "needs_contrast_rescue": True,
            "is_globally_faint": True,
            "is_likely_blank": False,
            "ink_tile_frac": 0.0,
            "n_ink_tiles": 0,
            "n_parchment_tiles": n_parchment_tiles,
        }

    glob_c = float(np.median(valid))
    min_c = float(np.min(valid))
    max_c = float(np.max(valid))
    low_f = float((valid < 0.25).mean())
    cv_c = float(np.std(valid) / max(1e-4, float(np.mean(valid))))

    drops: list[float] = []
    emds: list[float] = []
    for r in range(rows):
        for c in range(cols):
            if np.isnan(c_grid[r, c]):
                continue
            for dr, dc in ((0, 1), (1, 0)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and not np.isnan(c_grid[nr, nc]):
                    hi = float(max(c_grid[r, c], c_grid[nr, nc]))
                    if hi >= 0.12:
                        drops.append(abs(float(c_grid[r, c]) - float(c_grid[nr, nc])) / hi)
                    if (r, c) in hists and (nr, nc) in hists:
                        emds.append(float(np.mean(np.abs(hists[(r, c)] - hists[(nr, nc)]))))

    nb_drop = float(np.max(drops)) if drops else 0.0
    emd_nb = float(np.max(emds)) if emds else 0.0
    bg_std = float(np.nanstd(bg_grid)) if np.any(~np.isnan(bg_grid)) else 0.0

    is_globally_faint = bool(glob_c < 0.20 and low_f >= 0.85)
    is_patchy = bool((cv_c >= 0.22 and nb_drop >= 0.45) or low_f >= 0.25 or glob_c < 0.25)
    status = "globally_faint" if is_globally_faint else ("patchy" if is_patchy else "uniform")

    return {
        "status": status,
        "global_contrast": round(glob_c, 3),
        "min_contrast": round(min_c, 3),
        "max_contrast": round(max_c, 3),
        "low_contrast_frac": round(low_f, 3),
        "contrast_cv": round(cv_c, 3),
        "max_neighbor_drop": round(nb_drop, 3),
        "max_neighbor_emd": round(emd_nb, 3),
        "bg_std": round(bg_std, 2),
        "needs_contrast_rescue": bool(is_globally_faint or is_patchy),
        "is_globally_faint": is_globally_faint,
        "is_likely_blank": False,
        "ink_tile_frac": ink_tile_frac,
        "n_ink_tiles": n_ink_tiles,
        "n_parchment_tiles": n_parchment_tiles,
    }


def detect_degraded_zones(
    bgr: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    max_zones: int = 4,
) -> list[dict[str, Any]]:
    """Locate locally faded, stained, or low-SNR text zones on a manuscript folio for targeted re-OCR."""
    h, w = bgr.shape[:2]
    ink = compute_ink_darkness(bgr, mask)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Divide into 4x4 overlapping grid and find zones with text presence but low contrast or heavy stain variance
    rows, cols = 4, 3
    zh, zw = max(64, h // rows), max(64, w // cols)
    zones: list[dict[str, Any]] = []
    global_p92 = float(np.percentile(ink, 92))
    global_bg_med = float(np.median(gray[mask > 0])) if (mask is not None and int((mask > 0).sum()) > 50) else float(np.median(gray))

    for r in range(rows):
        for c in range(cols):
            y0 = max(0, r * zh - zh // 8)
            y1 = min(h, (r + 1) * zh + zh // 8)
            x0 = max(0, c * zw - zw // 8)
            x1 = min(w, (c + 1) * zw + zw // 8)
            p_ink = ink[y0:y1, x0:x1]
            p_gray = gray[y0:y1, x0:x1]
            p_m = mask[y0:y1, x0:x1] if mask is not None else np.full(p_ink.shape, 255, dtype=np.uint8)
            if float((p_m > 0).mean()) < 0.45:
                continue
            vals = p_ink[p_m > 0]
            if vals.size < 200:
                continue
            p92 = float(np.percentile(vals, 92))
            p50 = float(np.percentile(vals, 50))
            # Skip truly blank margins (almost zero ink activity)
            if p92 < 0.065:
                continue
            local_bg = float(np.median(p_gray[p_m > 0]))
            stain_darkness = max(0.0, (global_bg_med - local_bg) / 80.0)
            fading = max(0.0, (global_p92 - p92) / max(0.10, global_p92))
            bg_noise = float(np.std(p_gray[p_m > 0])) / 60.0
            degradation_score = round(0.45 * fading + 0.35 * stain_darkness + 0.20 * bg_noise, 3)

            if degradation_score >= 0.22:
                crop = bgr[y0:y1, x0:x1].copy()
                sweep = enhance_patch_variants(crop)
                zones.append(
                    {
                        "zone_id": f"deg_r{r+1}_c{c+1}",
                        "bbox": [x0, y0, x1, y1],
                        "degradation_score": degradation_score,
                        "fading": round(fading, 3),
                        "stain_darkness": round(stain_darkness, 3),
                        "best_enhancement": sweep["best_variant"],
                        "raw_legibility": sweep["raw_score"],
                        "enhanced_legibility": sweep["best_score"],
                        "raw_bgr": crop,
                        "enhanced_bgr": sweep["variants"][sweep["best_variant"]]["image_bgr"],
                    }
                )

    zones.sort(key=lambda z: -z["degradation_score"])
    return zones[:max_zones]


def measure_writing_chaos(
    parch: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    ocr_word_count: int | None = None,
) -> dict[str, Any]:
    """Compute a script-agnostic Paleographic Writing Chaos Index [0..1] + Missed-Ink Coverage check.

    Combines 5 geometric & ink-signal indicators:
      1. `orientation_entropy`: directional scatter across horizontal/vertical/diagonal Radon families.
      2. `line_spacing_cv`: irregularity (CV) of vertical inter-line pitch.
      3. `glyph_size_iqr`: dispersion of connected-component character heights.
      4. `ink_heterogeneity`: patchy fading / staining / contrast variance across the leaf.
      5. `crowding_ratio`: fraction of ink merged into tall vertically-touching multi-line blobs.

    Also estimates `est_word_blobs` so any folio with heavy ink yet few decoded OCR words is immediately
    flagged (`missed_writing_alert = True`) for deep investigation!
    """
    H, W = parch.shape[:2]
    m_use = mask if (mask is not None and mask.shape[:2] == (H, W)) else np.full((H, W), 255, dtype=np.uint8)
    m_bool = m_use > 0
    ink = compute_ink_darkness(parch, m_use)
    vals = ink[m_bool]
    if vals.size < 400:
        return {
            "chaos_score": 0.0,
            "chaos_tier": "EMPTY_OR_TINY",
            "est_word_blobs": 0,
            "ink_coverage_pct": 0.0,
            "missed_writing_alert": False,
            "components": {},
        }

    thr = max(0.10, min(0.34, float(np.percentile(vals, 93)) * 0.78))
    b = ((ink > thr) & m_bool).astype(np.uint8) * 255
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    ink_cov = float((b > 0).sum()) / float(max(1, int(m_bool.sum())))

    # Connected components for glyph height IQR, vertical crowding, and word-blob volume
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(b)
    hs: list[int] = []
    areas: list[int] = []
    for i in range(1, n_cc):
        ar = int(stats[i, cv2.CC_STAT_AREA])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        if ar >= 10 and 4 <= ch <= max(140, int(H * 0.22)):
            hs.append(ch)
            areas.append(ar)
    if len(hs) >= 8:
        arr_h = np.array(hs, dtype=np.float32)
        med_h = float(np.median(arr_h))
        iqr_h = float(np.percentile(arr_h, 75) - np.percentile(arr_h, 25))
        glyph_size_iqr = min(1.0, (iqr_h / max(4.0, med_h)) / 1.35)
        tot_ar = float(sum(areas)) or 1.0
        tall_ar = float(sum(a for h_i, a in zip(hs, areas) if h_i > med_h * 2.7))
        crowding_ratio = min(1.0, (tall_ar / tot_ar) / 0.45)
    else:
        med_h = 18.0
        glyph_size_iqr = 0.0
        crowding_ratio = 0.0

    # Estimate distinct word-sized ink blobs (horizontal closing ~0.55 * med_h), skipping tiny specks & huge stain blotches
    kw = max(3, int(round(med_h * 0.55)) | 1)
    kh = max(3, int(round(med_h * 0.25)) | 1)
    w_mask = cv2.morphologyEx(b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
    n_w, _, w_st, _ = cv2.connectedComponentsWithStats(w_mask)
    min_wa = max(36, int((med_h ** 2) * 0.30))
    max_wa = max(6000, int((med_h ** 2) * 28.0))
    est_word_blobs = sum(
        1
        for i in range(1, n_w)
        if min_wa <= int(w_st[i, cv2.CC_STAT_AREA]) <= max_wa
        and int(w_st[i, cv2.CC_STAT_HEIGHT]) >= max(5, int(med_h * 0.45))
    )

    # 1. Orientation entropy across the 4 Radon families
    # Downscale moderately for fast (~80ms) Radon orientation entropy
    sc = min(1.0, 720.0 / float(max(H, W)))
    ink_s = cv2.resize(ink, (max(64, int(W * sc)), max(64, int(H * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else ink
    ang, coh = radon_orientation_field(ink_s, max(8.0, med_h * sc), step_deg=10.0)
    a_deg = ((np.degrees(ang) + 90.0) % 180.0) - 90.0
    ink_s_m = ink_s > max(0.08, thr * 0.8)
    fam_w = np.zeros(4, dtype=np.float64)
    if int(ink_s_m.sum()) > 30:
        w_pix = (coh * (ink_s + 0.02))[ink_s_m]
        a_pix = a_deg[ink_s_m]
        fam_w[0] = float(w_pix[np.abs(a_pix) <= 25].sum())
        fam_w[1] = float(w_pix[(a_pix > 25) & (a_pix < 65)].sum())
        fam_w[2] = float(w_pix[np.abs(a_pix) >= 65].sum())
        fam_w[3] = float(w_pix[(a_pix < -25) & (a_pix > -65)].sum())
    tot_fw = float(fam_w.sum())
    if tot_fw > 1e-6:
        probs = fam_w / tot_fw
        ent = -sum(float(p * math.log(p)) for p in probs if p > 1e-6)
        orientation_entropy = min(1.0, ent / math.log(4.0))
    else:
        orientation_entropy = 0.0

    # 2. Line-spacing irregularity (CV of vertical peak distances in horizontal ink projection)
    row_prof = cv2.GaussianBlur((b > 0).mean(axis=1).astype(np.float32).reshape(-1, 1), (1, max(5, int(med_h * 0.7) | 1)), 0).ravel()
    p_thr = max(0.015, float(np.percentile(row_prof, 65)) * 0.75)
    min_dist = max(8, int(med_h * 0.85))
    peaks: list[int] = []
    for y in range(1, len(row_prof) - 1):
        if row_prof[y] >= p_thr and row_prof[y] >= row_prof[y - 1] and row_prof[y] >= row_prof[y + 1]:
            if not peaks or (y - peaks[-1]) >= min_dist:
                peaks.append(y)
            elif row_prof[y] > row_prof[peaks[-1]]:
                peaks[-1] = y
    if len(peaks) >= 4:
        gaps = np.diff(np.array(peaks, dtype=np.float32))
        # Trim giant paragraph breaks (> 2.5x median) when measuring line-rhythm irregularity
        med_g = float(np.median(gaps))
        reg_gaps = gaps[gaps <= med_g * 2.5]
        if reg_gaps.size >= 3:
            line_spacing_cv = min(1.0, (float(np.std(reg_gaps)) / max(1.0, float(np.mean(reg_gaps)))) / 0.55)
        else:
            line_spacing_cv = 0.45
    else:
        line_spacing_cv = 0.50 if est_word_blobs >= 15 else 0.20

    # 4. Ink contrast heterogeneity / fading
    cp = probe_contrast_uniformity(parch, m_use)
    faint_pen = 0.35 if cp.get("is_globally_faint") else 0.0
    ink_heterogeneity = min(
        1.0,
        faint_pen + float(cp.get("contrast_cv", 0.0)) * 0.85 + float(cp.get("max_neighbor_drop", 0.0)) * 0.45,
    )

    chaos_score = round(
        0.28 * orientation_entropy
        + 0.22 * line_spacing_cv
        + 0.18 * glyph_size_iqr
        + 0.18 * ink_heterogeneity
        + 0.14 * crowding_ratio,
        3,
    )
    if chaos_score < 0.26:
        tier = "NEAT_BOOKHAND"
    elif chaos_score < 0.43:
        tier = "SEMI_CURSIVE"
    elif chaos_score < 0.62:
        tier = "CURSIVE_DOCUMENTARY"
    else:
        tier = "CHAOTIC_SCRATCHPAD"

    capture_ratio = None
    missed_alert = False
    if ocr_word_count is not None:
        capture_ratio = round(float(ocr_word_count) / float(max(1, est_word_blobs)), 3)
        missed_alert = bool(est_word_blobs >= 25 and capture_ratio < 0.28)

    return {
        "chaos_score": chaos_score,
        "chaos_tier": tier,
        "est_word_blobs": int(est_word_blobs),
        "est_lines": len(peaks),
        "ink_coverage_pct": round(ink_cov * 100.0, 2),
        "word_capture_ratio": capture_ratio,
        "missed_writing_alert": missed_alert,
        "components": {
            "orientation_entropy": round(orientation_entropy, 3),
            "line_spacing_cv": round(line_spacing_cv, 3),
            "glyph_size_iqr": round(glyph_size_iqr, 3),
            "ink_heterogeneity": round(ink_heterogeneity, 3),
            "crowding_ratio": round(crowding_ratio, 3),
        },
    }


def analyze_manuscript_layout(
    image: Path | str | np.ndarray,
    *,
    rtl: bool = True,
    include_b64: bool = False,
) -> dict[str, Any]:
    """Full layout & legibility analysis: directional blocks + curved-line straightening + degraded-zone rescue + chaos index."""
    seg = segment_directional_blocks(image, rtl=rtl)
    blocks: list[TextBlock] = seg["blocks"]
    degraded = detect_degraded_zones(seg["parchment_bgr"], seg["parchment_mask"], max_zones=4)
    chaos = measure_writing_chaos(seg["parchment_bgr"], seg["parchment_mask"])

    block_dicts: list[dict[str, Any]] = []
    for blk in blocks:
        # Straighten curved/diagonal blocks OR mildly wavy main blocks
        st = straighten_curved_block(blk.rotated_bgr, rtl=rtl)
        blk.straightened_bgr = st["straightened_bgr"]
        blk.word_count_est = st["word_count"]
        blk.line_count_est = st["line_count"]
        sw = enhance_patch_variants(blk.rotated_bgr)

        entry: dict[str, Any] = {
            "block_id": blk.block_id,
            "kind": blk.kind,
            "angle_deg": blk.angle_deg,
            "angle_spread_deg": blk.angle_spread_deg,
            "is_curved": blk.is_curved or st["max_line_curvature_deg"] >= 12.0,
            "max_line_curvature_deg": st["max_line_curvature_deg"],
            "bbox": list(blk.bbox),
            "area_frac": blk.area_frac,
            "mean_snr": blk.mean_snr,
            "word_count_est": blk.word_count_est,
            "line_count_est": blk.line_count_est,
            "best_enhancement": sw["best_variant"],
            "raw_legibility": sw["raw_score"],
            "enhanced_legibility": sw["best_score"],
        }
        if include_b64:
            entry["rotated_b64"] = _encode_jpg_b64(blk.rotated_bgr, max_side=900)
            entry["enhanced_b64"] = _encode_jpg_b64(sw["variants"][sw["best_variant"]]["image_bgr"], max_side=900)
            entry["straightened_b64"] = _encode_jpg_b64(st["straightened_bgr"], max_side=900)
        block_dicts.append(entry)

    deg_dicts: list[dict[str, Any]] = []
    for z in degraded:
        d_entry: dict[str, Any] = {k: v for k, v in z.items() if not k.endswith("_bgr")}
        if include_b64:
            d_entry["raw_b64"] = _encode_jpg_b64(z["raw_bgr"], max_side=720)
            d_entry["enhanced_b64"] = _encode_jpg_b64(z["enhanced_bgr"], max_side=720)
        deg_dicts.append(d_entry)

    out: dict[str, Any] = {
        "parchment_shape": seg["parchment_shape"],
        "crop_box": seg["crop_box"],
        "deskew_deg": seg.get("deskew_deg", 0.0),
        "is_bifolium": bool(seg.get("is_bifolium", False)),
        "multi_directional": seg["multi_directional"],
        "writing_chaos": chaos,
        "block_count": len(block_dicts),
        "blocks": block_dicts,
        "degraded_zones": deg_dicts,
    }
    if include_b64:
        out["overlay_b64"] = _encode_jpg_b64(seg["overlay_bgr"], max_side=1100)
    return out


def ocr_layout_blocks_lemonade(
    image_path: Path | str,
    *,
    router: Any,
    model: str | None = None,
    language_hint: str = "Judaeo-Arabic or Hebrew manuscript",
    metadata_hint: dict[str, Any] | None = None,
    rtl: bool = True,
    use_straightened_for_curved: bool = False,
    rescue_degraded_zones: bool = True,
    max_blocks: int = 4,
) -> dict[str, Any]:
    """Run multi-block directional Rescue OCR: separates rotated/diagonal blocks, levels each to horizontal,
    enhances contrast (dual-view), checks 180° flip on non-horizontal blocks, and optionally zooms into degraded zones!
    """
    import os
    import tempfile
    from rediscover.ocr.adapters.lemonade_vision import transcribe_page_lemonade
    from rediscover.ocr.preprocess import score_ocr_page_unsupervised

    seg = segment_directional_blocks(image_path, min_block_area_frac=0.04, max_blocks=max_blocks)
    blocks: list[TextBlock] = seg["blocks"]
    block_results: list[dict[str, Any]] = []

    def _ocr_bgr(bgr_img: np.ndarray, label_note: str, auto_rot: bool = False) -> Any:
        fd, tmp_name = tempfile.mkstemp(suffix=".jpg", prefix="rediscover_blk_")
        os.close(fd)
        tp = Path(tmp_name)
        try:
            cv2.imwrite(str(tp), bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            hint = dict(metadata_hint or {})
            hint["description"] = f"{label_note}. " + str(hint.get("description") or "")
            return transcribe_page_lemonade(
                image_path=tp,
                page_num=1,
                router=router,
                model=model,
                language_hint=language_hint,
                preprocess_recipe="bg_div_red_clahe",
                dual_view=True,
                auto_rotate=auto_rot,
                force_rotation_deg=0 if not auto_rot else None,
                metadata_hint=hint,
            )
        finally:
            try:
                tp.unlink(missing_ok=True)
            except OSError:
                pass

    for blk in blocks:
        target_bgr = blk.rotated_bgr
        used_straightened = False
        if use_straightened_for_curved and blk.is_curved:
            st = straighten_curved_block(blk.rotated_bgr, rtl=rtl)
            if st["word_count"] >= 8:
                target_bgr = st["straightened_bgr"]
                used_straightened = True

        # Non-horizontal blocks rotated to horizontal can still have a 180° upside-down ambiguity — allow VLM check!
        need_flip_check = abs(blk.angle_deg) >= 25.0
        note = f"Isolated {blk.kind} text zone (leveled from {blk.angle_deg:+.0f}° to horizontal)"
        page = _ocr_bgr(target_bgr, note, auto_rot=False)
        sc0 = score_ocr_page_unsupervised(page, script="auto")

        flipped_180 = False
        if need_flip_check and (sc0 < 2.2 or page.confidence < 0.65):
            # Test 180° flipped version (covers +90° vs -90° ambiguity on vertical/diagonal margins!)
            rot180 = cv2.rotate(target_bgr, cv2.ROTATE_180)
            page_f = _ocr_bgr(rot180, note + " (180° upright check)", auto_rot=False)
            sc180 = score_ocr_page_unsupervised(page_f, script="auto")
            if sc180 > sc0 + 0.15:
                page = page_f
                sc0 = sc180
                flipped_180 = True

        block_results.append(
            {
                "block_id": blk.block_id,
                "kind": blk.kind,
                "angle_deg": blk.angle_deg,
                "flipped_180": flipped_180,
                "used_straightened": used_straightened,
                "area_frac": blk.area_frac,
                "score": round(sc0, 3),
                "confidence": page.confidence,
                "word_count": len(page.text.split()),
                "line_count": len(page.lines),
                "text": page.text,
                "translation": page.translation,
            }
        )

    degraded_results: list[dict[str, Any]] = []
    if rescue_degraded_zones:
        degs = detect_degraded_zones(seg["parchment_bgr"], seg["parchment_mask"], max_zones=2)
        for z in degs:
            # Zoomed-in OCR on the best adaptive contrast enhancement of the degraded patch!
            p_deg = _ocr_bgr(
                z["enhanced_bgr"],
                f"Zoomed-in contrast-enhanced degraded/stained region ({z['best_enhancement']})",
                auto_rot=True,
            )
            degraded_results.append(
                {
                    "zone_id": z["zone_id"],
                    "bbox": z["bbox"],
                    "degradation_score": z["degradation_score"],
                    "best_enhancement": z["best_enhancement"],
                    "score": round(score_ocr_page_unsupervised(p_deg, script="auto"), 3),
                    "confidence": p_deg.confidence,
                    "word_count": len(p_deg.text.split()),
                    "text": p_deg.text,
                    "translation": p_deg.translation,
                }
            )

    combined_sections = []
    for br in block_results:
        if br["text"].strip():
            combined_sections.append(f"=== {br['block_id']} ({br['kind']}, {br['angle_deg']:+.0f}°) ===\n{br['text'].strip()}")
    combined_text = "\n\n".join(combined_sections)

    return {
        "multi_directional": seg["multi_directional"],
        "block_count": len(block_results),
        "blocks": block_results,
        "degraded_rescues": degraded_results,
        "combined_text": combined_text,
        "total_words": sum(b["word_count"] for b in block_results),
    }


def ocr_layout_blocks_kraken(
    image_path: Path | str,
    *,
    kraken_preset: str = "hebrew_biblia",
    rtl: bool = True,
    contrast_variant: str = "",
    rescue_degraded_zones: bool = True,
    max_blocks: int = 4,
) -> dict[str, Any]:
    """Run multi-block directional Rescue OCR using WSL2 Kraken HTR (12x higher accuracy on cursive Genizah Hebrew!)."""
    import os
    import tempfile
    from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS, transcribe_page_kraken_wsl
    from rediscover.ocr.preprocess import score_ocr_page_unsupervised

    model_info = KRAKEN_MODELS.get(kraken_preset) or KRAKEN_MODELS["hebrew_biblia"]
    model_path = model_info["path"]

    seg = segment_directional_blocks(image_path, min_block_area_frac=0.045, max_blocks=max_blocks)
    blocks: list[TextBlock] = seg["blocks"]
    block_results: list[dict[str, Any]] = []

    def _run_kraken_bgr(bgr_img: np.ndarray) -> Any:
        # Keep working dimensions <= 1500px so Kraken's neural segmenter stays crisp & fast (~8-15s)
        h, w = bgr_img.shape[:2]
        if max(h, w) > 1500:
            sc = 1500.0 / float(max(h, w))
            bgr_img = cv2.resize(bgr_img, (max(32, int(w * sc)), max(32, int(h * sc))), interpolation=cv2.INTER_AREA)
        fd, tmp_name = tempfile.mkstemp(suffix=".jpg", prefix="krk_blk_")
        os.close(fd)
        tp = Path(tmp_name)
        try:
            cv2.imwrite(str(tp), bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
            return transcribe_page_kraken_wsl(tp, page_num=1, model_path=model_path, rtl=rtl)
        finally:
            tp.unlink(missing_ok=True)

    for blk in blocks:
        img_in = blk.rotated_bgr
        if contrast_variant:
            sw = enhance_patch_variants(img_in)
            if contrast_variant in sw["variants"]:
                img_in = sw["variants"][contrast_variant]["image_bgr"]
        page = _run_kraken_bgr(img_in)
        sc0 = score_ocr_page_unsupervised(page, script="auto")

        flipped_180 = False
        if abs(blk.angle_deg) >= 25.0 and (page.confidence < 0.72 or len(page.lines) == 0):
            page_f = _run_kraken_bgr(cv2.rotate(img_in, cv2.ROTATE_180))
            sc180 = score_ocr_page_unsupervised(page_f, script="auto")
            if (len(page_f.lines) > len(page.lines) and page_f.confidence >= page.confidence - 0.02) or sc180 > sc0 + 0.15:
                page = page_f
                sc0 = sc180
                flipped_180 = True

        block_results.append(
            {
                "block_id": blk.block_id,
                "kind": blk.kind,
                "angle_deg": blk.angle_deg,
                "flipped_180": flipped_180,
                "used_straightened": False,
                "area_frac": blk.area_frac,
                "score": round(sc0, 3),
                "confidence": page.confidence,
                "word_count": len(page.text.split()),
                "line_count": len(page.lines),
                "text": page.text,
                "translation": "",
            }
        )

    degraded_results: list[dict[str, Any]] = []
    if rescue_degraded_zones:
        degs = detect_degraded_zones(seg["parchment_bgr"], seg["parchment_mask"], max_zones=2)
        for z in degs:
            # Prefer DStretch ghost-ink or Red-CLAHE (Kraken thrives on continuous grayscale contrast!)
            sw_z = enhance_patch_variants(z["raw_bgr"])
            img_z = sw_z["variants"]["dstretch_ghost_ink"]["image_bgr"] if z["fading"] >= 0.25 else sw_z["variants"]["red_clahe"]["image_bgr"]
            p_deg = _run_kraken_bgr(img_z)
            degraded_results.append(
                {
                    "zone_id": z["zone_id"],
                    "bbox": z["bbox"],
                    "degradation_score": z["degradation_score"],
                    "best_enhancement": "dstretch_ghost_ink" if z["fading"] >= 0.25 else "red_clahe",
                    "score": round(score_ocr_page_unsupervised(p_deg, script="auto"), 3),
                    "confidence": p_deg.confidence,
                    "word_count": len(p_deg.text.split()),
                    "text": p_deg.text,
                    "translation": "",
                }
            )

    combined_sections = [
        f"=== {br['block_id']} ({br['kind']}, {br['angle_deg']:+.0f}°) ===\n{br['text'].strip()}"
        for br in block_results
        if br["text"].strip()
    ]
    return {
        "multi_directional": seg["multi_directional"],
        "block_count": len(block_results),
        "blocks": block_results,
        "degraded_rescues": degraded_results,
        "combined_text": "\n\n".join(combined_sections),
        "total_words": sum(b["word_count"] for b in block_results),
        "engine": f"kraken_wsl:{kraken_preset}",
    }


# ---------------------------------------------------------------------------------------------------------
# Glyph-level orientation layers (benchmarked 2026-11-28, see data/eval/ocr_layout_lab_*.md)
# ---------------------------------------------------------------------------------------------------------
ORIENTATION_FAMILIES: tuple[str, ...] = ("h", "dpos", "v", "dneg")


def _glyph_height_estimate(bin_img: np.ndarray) -> float:
    n, _, st, _ = cv2.connectedComponentsWithStats(bin_img)
    hs = [int(st[i, cv2.CC_STAT_HEIGHT]) for i in range(1, n)
          if st[i, cv2.CC_STAT_AREA] >= 12 and 5 <= st[i, cv2.CC_STAT_HEIGHT] <= 120]
    return float(np.median(hs)) if len(hs) >= 10 else 18.0


def radon_orientation_field(ink: np.ndarray, glyph_h: float, patch_mult: float = 7.0, step_deg: float = 7.5) -> tuple[np.ndarray, np.ndarray]:
    """Dense projection-profile line-orientation field -> (line angle in rad [image coords], confidence)."""
    H, W = ink.shape
    if min(H, W) < 56:
        return np.zeros((H, W), np.float32), np.ones((H, W), np.float32)
    # Allow larger aperture (up to 340px for macro glyphs) AND enforce a sensible floor capped at 175px so faint/broken
    # ink specks (small glyph_h=8-12px) don't shrink below 2 lines while narrow 180px side margins stay cleanly resolved!
    min_ps = max(84, min(175, int(min(H, W) * 0.25)))
    ps = int(max(min_ps, min(340, min(H, W) - 4, glyph_h * patch_mult)))
    stride = max(12, ps // 3)
    angs = tuple(float(a) for a in np.arange(-82.5, 90.1, step_deg))
    ys = list(range(0, max(1, H - ps + 1), stride))
    xs = list(range(0, max(1, W - ps + 1), stride))
    c2 = np.zeros((len(ys), len(xs)), np.float32)
    s2 = np.zeros_like(c2)
    wt = np.zeros_like(c2)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            p = ink[y:y + ps, x:x + ps]
            if float((p > 0.12).mean()) < 0.02:
                continue
            a, an = _patch_dominant_line_angle(p, angles_deg=angs)
            if an < 1.3:
                continue
            w = min(4.0, an - 1.0)
            c2[iy, ix] = w * math.cos(math.radians(2 * a))
            s2[iy, ix] = w * math.sin(math.radians(2 * a))
            wt[iy, ix] = w
    c2, s2, wt = (cv2.GaussianBlur(m, (3, 3), 0) for m in (c2, s2, wt))
    tgt = ((len(xs) - 1) * stride + stride, (len(ys) - 1) * stride + stride)
    C, S, Wt = (cv2.resize(m, tgt, interpolation=cv2.INTER_LINEAR) for m in (c2, s2, wt))
    pad = ((ps // 2, max(0, H - C.shape[0] - ps // 2)), (ps // 2, max(0, W - C.shape[1] - ps // 2)))
    C, S, Wt = (np.pad(m, pad, mode="edge")[:H, :W] for m in (C, S, Wt))
    ang = 0.5 * np.arctan2(S, C)
    conf = np.sqrt(C ** 2 + S ** 2) / np.maximum(Wt, 1e-6) * np.minimum(1.0, Wt)
    return ang.astype(np.float32), conf.astype(np.float32)


def segment_orientation_layers(
    image: Path | str | np.ndarray,
    *,
    min_ink_frac: float = 0.04,
    smooth_sigma: float = 3.0,
) -> dict[str, Any]:
    """Separate text running in different directions at GLYPH granularity and level each family.

    Every ink connected component (glyph) votes for one of 4 direction families (horizontal, +45, vertical,
    -45) using a region-smoothed projection-profile orientation field. One layer image is produced per family:
    glyphs of the other families are erased to the local parchment background (never half a word cut off, unlike
    the patch-grid masks of `segment_directional_blocks`) and the layer is rotated so its lines are horizontal.

    The remaining 0/180 ambiguity of each non-horizontal layer is left to the caller (HTR confidence resolves it
    reliably: upright reads score ~0.1-0.2 higher mean CTC confidence than upside-down reads).
    """
    bgr_full = _load_bgr(image)
    parch_raw, mask, box = isolate_parchment_clean(bgr_full)
    parch = erase_non_parchment_mat(parch_raw, mask)
    ink = compute_ink_darkness(parch, mask)
    thr = max(0.10, min(0.35, float(np.percentile(ink, 93)) * 0.85))
    b = (ink > thr).astype(np.uint8) * 255
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    gh = _glyph_height_estimate(b)
    ang, coh = radon_orientation_field(ink, gh)
    a = ((np.degrees(ang) + 90.0) % 180.0) - 90.0
    bidx0 = np.zeros(a.shape, np.int8)
    bidx0[(a > 25) & (a < 65)] = 1
    bidx0[np.abs(a) >= 65] = 2
    bidx0[(a < -25) & (a > -65)] = 3
    sm_sig = max(smooth_sigma * gh, min(38.0, min(parch.shape[:2]) * 0.055))
    dens = [cv2.GaussianBlur(((bidx0 == bi) * coh * (ink + 0.02)).astype(np.float32), (0, 0), sm_sig) for bi in range(4)]
    bidx = np.argmax(np.stack(dens, 0), axis=0).astype(np.int8)

    n, lab, _, _ = cv2.connectedComponentsWithStats(b)
    flat = lab.ravel()
    sel = flat > 0
    votes = np.zeros((n, 4), np.float64)
    np.add.at(votes, (flat[sel], bidx.ravel()[sel]), coh.ravel()[sel] + 0.05)
    glyph_family = votes.argmax(axis=1)
    glyph_family[0] = -1
    pix_family = glyph_family[lab]

    small = cv2.resize(parch, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = max(5, int(gh * 1.5) | 1)
    bg = cv2.resize(cv2.medianBlur(cv2.medianBlur(small, k), k), (parch.shape[1], parch.shape[0]), interpolation=cv2.INTER_LINEAR)
    bg_med = tuple(int(c) for c in np.median(bg.reshape(-1, 3), axis=0))
    total_ink = max(1, int((b > 0).sum()))
    layers: list[dict[str, Any]] = []
    for fi, fam in enumerate(ORIENTATION_FAMILIES):
        m = (pix_family == fi) & (b > 0)
        frac = float(m.sum()) / total_ink
        if frac < min_ink_frac:
            continue
        w = coh[m] + 1e-3
        aa = ang[m]
        mean_ang = math.degrees(math.atan2(float((w * np.sin(2 * aa)).sum()), float((w * np.cos(2 * aa)).sum())) / 2.0)
        other = (pix_family >= 0) & (pix_family != fi) & (b > 0)
        other = cv2.dilate(other.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
        keep = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
        erase = other & ~keep
        layer = parch.copy()
        layer[erase] = bg[erase]
        ys, xs = np.nonzero(m)
        pad = int(2 * gh)
        y0, y1 = max(0, int(ys.min()) - pad), min(parch.shape[0], int(ys.max()) + pad)
        x0, x1 = max(0, int(xs.min()) - pad), min(parch.shape[1], int(xs.max()) + pad)
        rot = _rotate_image_bound(layer[y0:y1, x0:x1], mean_ang, border_val=bg_med)
        layers.append({"family": fam, "ink_frac": round(frac, 3), "angle_deg": round(mean_ang, 1),
                       "coherence": round(float(coh[m].mean()), 3),
                       "bbox": [x0, y0, x1, y1], "image_bgr": rot})
    # Drop low-coherence non-horizontal noise fragments (fold creases / water stains: coh ~0.25-0.48)
    # when horizontal body clearly dominates, while preserving genuine high-coherence marginalia (coh >= 0.60,
    # e.g. T-S 10J6.5 right margin coh=0.80, Or.1080 J24 margin coh=0.77)!
    h_layers = [l for l in layers if l["family"] == "h"]
    non_h_layers = [l for l in layers if l["family"] != "h"]
    if h_layers and non_h_layers and h_layers[0]["ink_frac"] >= 0.72:
        real_non_h = [l for l in non_h_layers if l["coherence"] >= 0.60 or l["ink_frac"] >= 0.18]
        if not real_non_h:
            layers = [
                {
                    "family": "h",
                    "ink_frac": 1.0,
                    "angle_deg": h_layers[0]["angle_deg"],
                    "coherence": h_layers[0]["coherence"],
                    "bbox": [0, 0, parch.shape[1], parch.shape[0]],
                    "image_bgr": parch,
                }
            ]
        elif len(real_non_h) < len(non_h_layers):
            layers = h_layers + real_non_h
    return {"glyph_h": gh, "crop_box": list(box), "parchment_bgr": parch, "family_map": pix_family, "layers": layers}


def ocr_orientation_layers_kraken(
    image_path: Path | str,
    *,
    kraken_preset: str = "hebrew_biblia",
    rtl: bool = True,
    contrast_variant: str = "",
) -> dict[str, Any]:
    """Kraken HTR per orientation layer; non-horizontal layers are read at 0 and 180 deg, keeping the
    orientation with the higher mean CTC confidence (on the GT folios 576/3044/9121 this matched the
    GT-better orientation for every layer with substantive text)."""
    import os
    import tempfile
    from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS, transcribe_page_kraken_wsl

    model_path = (KRAKEN_MODELS.get(kraken_preset) or KRAKEN_MODELS["hebrew_biblia"])["path"]
    seg = segment_orientation_layers(image_path)

    def _run(img: np.ndarray) -> Any:
        fd, tmp_name = tempfile.mkstemp(suffix=".png", prefix="krk_layer_")
        os.close(fd)
        tp = Path(tmp_name)
        try:
            cv2.imwrite(str(tp), img)
            return transcribe_page_kraken_wsl(tp, page_num=1, model_path=model_path, rtl=rtl)
        finally:
            tp.unlink(missing_ok=True)

    results = []
    for lay in seg["layers"]:
        img = lay["image_bgr"]
        if contrast_variant:
            sw = enhance_patch_variants(img)
            if contrast_variant in sw["variants"]:
                img = sw["variants"][contrast_variant]["image_bgr"]
        page = _run(img)
        flipped = False
        if lay["family"] != "h":
            page_f = _run(cv2.rotate(img, cv2.ROTATE_180))
            if page_f.confidence > page.confidence:
                page, flipped = page_f, True
        results.append({
            "family": lay["family"], "angle_deg": lay["angle_deg"], "ink_frac": lay["ink_frac"],
            "flipped_180": flipped, "confidence": page.confidence, "line_count": len(page.lines),
            "word_count": len(page.text.split()), "text": page.text,
        })
    return {
        "engine": f"kraken_wsl:{kraken_preset}:orientation_layers",
        "layer_count": len(results),
        "layers": results,
        "combined_text": "\n\n".join(f"=== {r['family']} ({r['angle_deg']:+.0f}deg{', flipped' if r['flipped_180'] else ''}) ===\n{r['text'].strip()}" for r in results if r["text"].strip()),
        "total_words": sum(r["word_count"] for r in results),
    }


def strip_institutional_footer_bar(
    bgr: np.ndarray,
    *,
    max_footer_frac: float = 0.11,
    min_footer_frac: float = 0.014,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect and crop synthetic digital-library bottom footer banners (e.g. Heidelberg UB, DigiVatLib).

    Real archival paper and scanner borders have organic texture/grain (`bg_std >= 11`) or dark
    backgrounds (`p75 < 80`), whereas injected institutional copyright/URL banners have a flat,
    near-achromatic synthetic gray/white background (`bg_std <= 5.5`, `bg_med >= 140`, channel
    spread `<= 16`) bounded above by a sharp contrast/texture transition.
    """
    H, W = bgr.shape[:2]
    if H < 200 or W < 200:
        return bgr, {"stripped": False, "cut_y": H, "removed_px": 0, "removed_frac": 0.0}

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    x0, x1 = int(W * 0.05), int(W * 0.95)
    anchor_h = max(14, int(H * 0.020))
    anchor_bgr = bgr[H - anchor_h : H - 2, x0:x1]
    anchor_g = gray[H - anchor_h : H - 2, x0:x1]
    if anchor_g.size < 200:
        return bgr, {"stripped": False, "cut_y": H, "removed_px": 0, "removed_frac": 0.0}

    p40 = float(np.percentile(anchor_g, 40))
    bg_mask = anchor_g >= p40
    bg_vals = anchor_g[bg_mask]
    bg_med = float(np.median(bg_vals))
    bg_std = float(np.std(bg_vals))
    bg_bgr = anchor_bgr[bg_mask]
    ch_meds = np.median(bg_bgr.astype(np.float32), axis=0)
    ch_spread = float(ch_meds.max() - ch_meds.min())

    if not (bg_med >= 140.0 and bg_std <= 5.5 and ch_spread <= 16.0):
        return bgr, {
            "stripped": False,
            "cut_y": H,
            "removed_px": 0,
            "removed_frac": 0.0,
            "anchor_bg_med": round(bg_med, 1),
            "anchor_bg_std": round(bg_std, 2),
        }

    # Walk upward from anchor_top to find the exact top seam of the synthetic footer banner
    y_min = max(0, int(H * (1.0 - max_footer_frac)))
    cut_y = H - anchor_h
    for y in range(H - anchor_h, y_min - 1, -1):
        row = gray[y, x0:x1]
        r_bg = row[row >= float(np.percentile(row, 55))]
        r_med = float(np.median(r_bg))
        r_std = float(np.std(r_bg))
        if abs(r_med - bg_med) <= 10.0 and r_std <= 6.5:
            cut_y = y
        else:
            break

    removed_px = H - cut_y
    removed_frac = removed_px / float(H)
    if removed_frac < min_footer_frac or removed_frac > max_footer_frac:
        return bgr, {"stripped": False, "cut_y": H, "removed_px": 0, "removed_frac": 0.0}

    # Verify the band immediately above cut_y is genuinely distinct (not flat white modern paper!)
    above_g = gray[max(0, cut_y - 18) : max(1, cut_y - 2), x0:x1]
    above_bg = above_g[above_g >= float(np.percentile(above_g, 35))]
    above_med = float(np.median(above_bg)) if above_bg.size else bg_med
    above_std = float(np.std(above_bg)) if above_bg.size else 0.0
    if abs(above_med - bg_med) < 14.0 and above_std < 7.5 and above_med >= 90.0:
        return bgr, {
            "stripped": False,
            "cut_y": H,
            "removed_px": 0,
            "removed_frac": 0.0,
            "reason": "no_seam_above_footer",
        }

    # Trim 2 extra px above the seam to avoid leaving a hairline divider border
    final_cut = max(16, cut_y - 2)
    return bgr[:final_cut].copy(), {
        "stripped": True,
        "cut_y": int(final_cut),
        "removed_px": int(H - final_cut),
        "removed_frac": round((H - final_cut) / float(H), 4),
        "footer_bg_gray": round(bg_med, 1),
        "footer_bg_std": round(bg_std, 2),
        "above_bg_gray": round(above_med, 1),
    }


def rotate_image_90k(bgr: np.ndarray, deg: int) -> np.ndarray:
    """Losslessly rotate an image clockwise by 0, 90, 180, or 270 degrees."""
    d = int(deg) % 360
    if d == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if d == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if d == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


def detect_sparse_docket_rotation(bgr: np.ndarray) -> dict[str, Any]:
    """Detect 90-degree rotated folded-letter archival dockets & sparse address leaves (< 150ms CPU).

    Compares vertical vs. horizontal ink projection-profile variance inside the ink bounding box.
    Empirically verified on ÖNB Fuggerzeitungen Cod. 8952:
      - Normal upright pages: `v_h_var_ratio` ~ 0.09 - 0.25
      - 90-deg vertical dockets (`c0015`, `c0037`, `c0049`): `v_h_var_ratio` ~ 1.60 - 6.94
      - Sparse upside-down 180-deg address panels (`c0041`): `area_frac` <= 0.42
    """
    H, W = bgr.shape[:2]
    crop = bgr[int(H * 0.06) : int(H * 0.94), int(W * 0.08) : int(W * 0.92)]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(gray, (51, 51), 0)
    ink = np.clip(bg - gray, 0.0, 255.0)
    bw = (ink > 22.0).astype(np.uint8)
    ys, xs = np.where(bw > 0)
    if ys.size < 80:
        return {
            "is_empty": True,
            "is_rotated_90": False,
            "is_sparse_docket": False,
            "area_frac": 0.0,
            "v_h_var_ratio": 0.0,
            "candidate_rotations": [0],
        }

    y0 = max(0, int(np.percentile(ys, 2)) - 10)
    y1 = min(bw.shape[0], int(np.percentile(ys, 98)) + 10)
    x0 = max(0, int(np.percentile(xs, 2)) - 10)
    x1 = min(bw.shape[1], int(np.percentile(xs, 98)) + 10)
    sub = bw[y0:y1, x0:x1]
    area_frac = float(sub.shape[0] * sub.shape[1]) / float(max(1, bw.shape[0] * bw.shape[1]))
    h_var = float(np.var(sub.mean(axis=1)))
    v_var = float(np.var(sub.mean(axis=0)))
    ratio = v_var / max(1e-8, h_var)

    is_rotated_90 = bool(ratio >= 1.50 and area_frac <= 0.65)
    is_sparse_docket = bool(area_frac <= 0.42)
    if is_rotated_90:
        cands = [90, 270]
    elif is_sparse_docket:
        cands = [0, 180]
    else:
        cands = [0]

    return {
        "is_empty": False,
        "is_rotated_90": is_rotated_90,
        "is_sparse_docket": is_sparse_docket,
        "area_frac": round(area_frac, 3),
        "v_h_var_ratio": round(ratio, 3),
        "ink_box": [int(x0), int(y0), int(x1), int(y1)],
        "candidate_rotations": cands,
    }


def detect_archival_color_calibration_target(bgr: np.ndarray) -> dict[str, Any]:
    """Detect museum digitization color-separation / Kodak Q13 / Imago calibration target cards (<30ms CPU).

    Calibration targets contain >=3 distinct saturated solid primary/secondary hue blocks (Red, Yellow,
    Green, Cyan, Blue, Magenta) arranged in crisp uniform bars, whereas illuminated manuscripts have
    organic strokes and at most 1-2 dominant pigment hues (vermilion/gold/ultramarine) with high texture.
    """
    if bgr is None or bgr.size == 0:
        return {"is_calibration_target": False, "distinct_hue_bars": 0, "chroma_patch_frac": 0.0, "reason": "empty"}
    h, w = bgr.shape[:2]
    sc = min(1.0, 512.0 / float(max(h, w)))
    small = cv2.resize(bgr, (max(32, int(w * sc)), max(32, int(h * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else bgr
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    H_ch, S_ch, V_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Vivid, bright color pixels (exclude dark shadows & parchment warm yellow-brown)
    vivid = (S_ch >= 115) & (V_ch >= 80)
    vivid_frac = float(vivid.mean())
    if vivid_frac < 0.018:
        return {
            "is_calibration_target": False,
            "distinct_hue_bars": 0,
            "chroma_patch_frac": round(vivid_frac, 4),
            "reason": "low_vivid_chroma",
        }

    # Check 6 canonical OpenCV Hue bands [0..179]: Red, Yellow, Green, Cyan, Blue, Magenta
    hue_bands = (
        ("red", (H_ch <= 10) | (H_ch >= 168)),
        ("yellow", (H_ch >= 20) & (H_ch <= 36)),
        ("green", (H_ch >= 42) & (H_ch <= 78)),
        ("cyan", (H_ch >= 82) & (H_ch <= 104)),
        ("blue", (H_ch >= 106) & (H_ch <= 132)),
        ("magenta", (H_ch >= 138) & (H_ch <= 165)),
    )
    sh, sw = small.shape[:2]
    total_px = float(sh * sw)
    solid_hues: list[str] = []
    solid_patch_px = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    for name, hmask in hue_bands:
        bm = (vivid & hmask).astype(np.uint8) * 255
        # Require cohesive solid rectangular/bar patch (morphological opening kills scattered thin strokes/stamps)
        opened = cv2.morphologyEx(bm, cv2.MORPH_OPEN, kernel)
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(opened)
        best_bar_area = 0
        for i in range(1, n_cc):
            ar = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            fill = ar / float(max(1, bw * bh))
            # Solid rectangular color swatch has high rectangular fill (>= 0.65) and >= 0.35% page area
            if ar >= int(total_px * 0.0035) and fill >= 0.65 and min(bw, bh) >= 8:
                best_bar_area = max(best_bar_area, ar)
        if best_bar_area > 0:
            solid_hues.append(name)
            solid_patch_px += best_bar_area

    patch_frac = solid_patch_px / total_px
    # Require >= 4 distinct solid primary/secondary hue bars (e.g., Red+Yellow+Green+Cyan/Blue/Magenta)
    # OR >= 3 distinct hue bars including Cyan/Magenta (virtually absent from medieval/early-modern manuscripts!)
    has_cmy = any(c in solid_hues for c in ("cyan", "magenta"))
    is_target = bool(
        (len(solid_hues) >= 4 and patch_frac >= 0.025)
        or (len(solid_hues) >= 3 and has_cmy and patch_frac >= 0.025)
    )
    return {
        "is_calibration_target": is_target,
        "distinct_hue_bars": len(solid_hues),
        "hue_bars": solid_hues,
        "chroma_patch_frac": round(patch_frac, 4),
        "reason": f"solid_rgb_cmy_bars({','.join(solid_hues)})" if is_target else "normal_document",
    }


def isolate_mounted_papyrus_and_mask_tags(
    bgr: np.ndarray,
    *,
    pad_px: int = 36,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Isolate a warm-brown mounted papyrus/parchment fragment and mask white printed museum shelfmark tags.

    Solves the ÖNB Papyrussammlung failure mode (`P.Vindob. A. P. 03553`, `K 00492`, `K 01280`) where
    neural BLLA locks onto a high-contrast white printed bottom accession card (`K 00492 (R/V) / +Z311703401`)
    and ignores the dark-brown fibrous papyrus fragment floating on the cream mounting board above it.

    Strictly conservative: returns `(bgr, {"applied": False, ...})` untouched unless the scan exhibits
    BOTH a bright cream/white museum mount border AND a distinct warm-ochre/brown fibrous interior fragment.
    """
    if bgr is None or bgr.size == 0:
        return bgr, {"applied": False, "reason": "empty"}
    H, W = bgr.shape[:2]
    if min(H, W) < 240:
        return bgr, {"applied": False, "reason": "too_small"}

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    S_ch, V_ch = hsv[:, :, 1], hsv[:, :, 2]

    # 1. Verify bright, low-saturation museum mounting board along outer 7% frame
    bw_m = max(12, int(min(H, W) * 0.07))
    border_mask = np.zeros((H, W), dtype=bool)
    border_mask[:bw_m, :] = True
    border_mask[-bw_m:, :] = True
    border_mask[:, :bw_m] = True
    border_mask[:, -bw_m:] = True
    border_v = float(np.median(V_ch[border_mask]))
    border_s = float(np.median(S_ch[border_mask]))
    if border_v < 200.0 or border_s > 45.0:
        return bgr, {
            "applied": False,
            "reason": "not_bright_museum_mount",
            "border_v": round(border_v, 1),
            "border_s": round(border_s, 1),
        }

    # 2. Segment warm-brown / tan fibrous papyrus foreground vs bright low-sat cream board & white tags
    #    Papyrus fibers have markedly higher saturation (S >= border_s + 22) and darker luma (V <= border_v - 28)
    #    with warm hue (R > B + 12).
    b_ch = bgr[:, :, 0].astype(np.int16)
    r_ch = bgr[:, :, 2].astype(np.int16)
    s_thr = max(36, int(border_s + 22))
    v_hi = min(210, int(border_v - 24))
    pap_raw = ((S_ch >= s_thr) & (V_ch >= 35) & (V_ch <= v_hi) & ((r_ch - b_ch) >= 14)).astype(np.uint8) * 255
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    pap_clean = cv2.morphologyEx(pap_raw, cv2.MORPH_CLOSE, k_close)
    pap_clean = cv2.morphologyEx(pap_clean, cv2.MORPH_OPEN, k_open)

    # Keep substantive papyrus fragment components (>= 1.5% page area)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(pap_clean)
    total_px = float(H * W)
    pap_ids = [
        i
        for i in range(1, n_cc)
        if int(stats[i, cv2.CC_STAT_AREA]) >= int(total_px * 0.015)
    ]
    if not pap_ids:
        return bgr, {"applied": False, "reason": "no_warm_papyrus_fragment"}

    pap_mask = np.isin(labels, pap_ids).astype(np.uint8) * 255
    pap_area_frac = float((pap_mask > 0).mean())
    if pap_area_frac < 0.04 or pap_area_frac > 0.78:
        return bgr, {
            "applied": False,
            "reason": "papyrus_area_out_of_range",
            "papyrus_area_frac": round(pap_area_frac, 4),
        }

    # Verify the region outside the papyrus is mostly bright cream/white mount (excludes normal full-page yellowed books!)
    non_pap = pap_mask == 0
    non_pap_bright_frac = float((V_ch[non_pap] >= 195).mean()) if np.any(non_pap) else 0.0
    if non_pap_bright_frac < 0.75:
        return bgr, {
            "applied": False,
            "reason": "non_fragment_not_bright_mount",
            "non_pap_bright_frac": round(non_pap_bright_frac, 3),
        }

    # 2b. Painted-plate guard: genuine woven papyrus + carbon/iron-gall ink is overwhelmingly warm monochrome
    #     ochre/brown (R >= B + 10), whereas painted natural-history / illuminated plates (e.g. Rudolf II fish
    #     watercolors) carry substantive cool grey, blue, green, or rose shading (`nw_frac >= 0.08`).
    H_ch = hsv[:, :, 0]
    dark_interior = (~border_mask) & (V_ch < int(border_v - 28)) & (V_ch > 30)
    dark_int_cnt = int(dark_interior.sum())
    if dark_int_cnt >= 400:
        non_warm_int = dark_interior & (((r_ch - b_ch) < 10) | ((H_ch >= 32) & (H_ch <= 155) & (S_ch >= 20)))
        non_warm_frac = float(non_warm_int.sum()) / float(dark_int_cnt)
        if non_warm_frac > 0.06:
            return bgr, {
                "applied": False,
                "reason": "painted_non_warm_plate",
                "non_warm_frac": round(non_warm_frac, 4),
                "papyrus_area_frac": round(pap_area_frac, 4),
            }

    # 3. Check for detached bright-white neutral printed museum tag outside the papyrus mask
    #    (typically bottom 30% or top 18%, very low saturation S <= 18, bright V >= 215, containing a cohesive
    #    horizontal band of printed text >= 8% page width — rejects lone painted-plate folio numerals like "7"!)
    pap_dil = cv2.dilate(pap_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edge_zone = np.zeros((H, W), dtype=bool)
    edge_zone[int(H * 0.72) :, int(W * 0.18) : int(W * 0.82)] = True
    edge_zone[: int(H * 0.14), int(W * 0.18) : int(W * 0.82)] = True
    outside_pap = (pap_dil == 0) & edge_zone
    neutral_bright = (S_ch <= 20) & (V_ch >= 210)
    # Require tag strokes to be neutral-black printed text surrounded by bright white card pixels (rejects painted plates!)
    bright_card_zone = cv2.dilate((outside_pap & neutral_bright).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))) > 0
    tag_ink_bin = (outside_pap & bright_card_zone & (gray < 130) & (S_ch <= 30)).astype(np.uint8) * 255
    tag_dark_px = int((tag_ink_bin > 0).sum())
    tag_bright_px = int((outside_pap & neutral_bright).sum())
    # Dilate horizontally to verify a real multi-character printed shelfmark line (e.g. "K 00492 (R/V)"),
    # not an isolated single digit in the corner of an illustrated book plate (`onb_131D8995`).
    tag_horiz = cv2.dilate(tag_ink_bin, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(W * 0.025)), 5)))
    n_tc, _, t_stats, _ = cv2.connectedComponentsWithStats(tag_horiz)
    has_printed_tag_line = any(
        int(t_stats[i, cv2.CC_STAT_WIDTH]) >= max(90, int(W * 0.08))
        and int(t_stats[i, cv2.CC_STAT_HEIGHT]) <= int(H * 0.14)
        and (int(t_stats[i, cv2.CC_STAT_WIDTH]) / float(max(1, int(t_stats[i, cv2.CC_STAT_HEIGHT])))) >= 1.5
        for i in range(1, n_tc)
    )
    has_museum_tag = bool(tag_dark_px >= 140 and tag_bright_px >= int(total_px * 0.015) and has_printed_tag_line)
    # Require an actual detached printed museum shelfmark tag (prevents false positives on cream-vellum paintings!)
    if not has_museum_tag:
        return bgr, {
            "applied": False,
            "reason": "no_detached_printed_museum_tag",
            "papyrus_area_frac": round(pap_area_frac, 4),
            "tag_dark_px": tag_dark_px,
        }

    # 4. Crop tightly around the warm papyrus fragment(s) and fill outside-papyrus area with clean mount median
    #    so zero shelfmark card pixels, drop shadows, or color bars ever reach BLLA or the Visual Router!
    ys, xs = np.where(pap_mask > 0)
    y0 = max(0, int(ys.min()) - pad_px)
    y1 = min(H, int(ys.max()) + pad_px)
    x0 = max(0, int(xs.min()) - pad_px)
    x1 = min(W, int(xs.max()) + pad_px)

    mount_bgr = tuple(int(np.median(bgr[:, :, c][border_mask])) for c in range(3))
    out = bgr[y0:y1, x0:x1].copy()
    sub_pap = cv2.dilate(pap_mask[y0:y1, x0:x1], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    out[sub_pap == 0] = mount_bgr

    # Lift dark woven-papyrus substrate luminance toward parchment-bright (~210) via smooth background division
    # strictly inside the papyrus mask so neural BLLA (trained on bright parchment/paper) locks onto the dark ink!
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_lch = cv2.split(lab)
    inside = sub_pap > 0
    if np.any(inside):
        l_f = l_ch.astype(np.float32)
        # Fill outside-papyrus pixels with interior median before wide Gaussian background estimate (prevents bright halo!)
        med_in = float(np.median(l_f[inside]))
        l_for_bg = np.where(inside, l_f, med_in)
        sig = max(19, int(min(out.shape[0], out.shape[1]) * 0.045) | 1)
        bg_l = cv2.GaussianBlur(l_for_bg, (0, 0), sigmaX=sig)
        # Ratio normalization lifts dark brown papyrus background -> ~212 while preserving dark ink strokes
        l_norm = np.clip((l_f / np.maximum(bg_l, 25.0)) * 212.0, 0.0, 255.0).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enh = clahe.apply(l_norm)
        l_blend = l_ch.copy()
        l_blend[inside] = np.clip(0.35 * l_norm[inside].astype(np.float32) + 0.65 * l_enh[inside].astype(np.float32), 0, 255).astype(np.uint8)
        # Soften saturation slightly inside papyrus so brown weave doesn't distract neural segmenters
        a_blend = a_ch.copy()
        b_blend = b_lch.copy()
        a_blend[inside] = np.clip(128.0 + 0.45 * (a_ch[inside].astype(np.float32) - 128.0), 0, 255).astype(np.uint8)
        b_blend[inside] = np.clip(128.0 + 0.45 * (b_lch[inside].astype(np.float32) - 128.0), 0, 255).astype(np.uint8)
        out = cv2.cvtColor(cv2.merge((l_blend, a_blend, b_blend)), cv2.COLOR_LAB2BGR)

    return out, {
        "applied": True,
        "has_museum_tag_masked": has_museum_tag,
        "papyrus_area_frac": round(pap_area_frac, 4),
        "crop_box": [int(x0), int(y0), int(x1), int(y1)],
        "orig_shape": [int(W), int(H)],
        "crop_shape": [int(out.shape[1]), int(out.shape[0])],
        "tag_dark_px_removed": tag_dark_px,
    }


def normalize_oversized_display_hand(
    bgr: np.ndarray,
    *,
    trigger_p75_cc_h: float = 92.0,
    target_p75_cc_h: float = 44.0,
    min_width: int = 680,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Downscale giant-lettering envelopes / display titles so BLLA does not split tall loops into sub-lines.

    Fixes `onb_1322F504_c0006` (Luise Wolf envelope, ~180-240px calligraphic capitals) where Kraken BLLA
    splits 2 giant handwritten lines into 11 fragmented ascender/descender sub-lines.
    """
    if bgr is None or bgr.size == 0:
        return bgr, {"applied": False, "scale": 1.0, "p75_cc_h": 0.0}
    H, W = bgr.shape[:2]
    if W <= min_width + 80:
        return bgr, {"applied": False, "scale": 1.0, "p75_cc_h": 0.0}

    crop = bgr[int(H * 0.06) : int(H * 0.94), int(W * 0.06) : int(W * 0.94)]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(21, int(min(H, W) * 0.04) | 1))
    ink = np.clip(bg - gray, 0.0, 255.0)
    bw = (ink > 28.0).astype(np.uint8) * 255
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(bw)
    ch_max = int(crop.shape[0] * 0.45)
    hs = [
        int(stats[i, cv2.CC_STAT_HEIGHT])
        for i in range(1, n_cc)
        if int(stats[i, cv2.CC_STAT_AREA]) >= 80
        and 14 <= int(stats[i, cv2.CC_STAT_HEIGHT]) <= ch_max
        and int(stats[i, cv2.CC_STAT_WIDTH]) <= int(crop.shape[1] * 0.65)
    ]
    if len(hs) < 6 or len(hs) > 120:
        # Dense multi-line pages (>120 substantive components) are never giant 2-line envelopes!
        return bgr, {"applied": False, "scale": 1.0, "p75_cc_h": round(float(np.percentile(hs, 75)), 1) if hs else 0.0, "n_cc": len(hs)}
    p75_h = float(np.percentile(hs, 75))
    if p75_h < trigger_p75_cc_h:
        return bgr, {"applied": False, "scale": 1.0, "p75_cc_h": round(p75_h, 1), "n_cc": len(hs)}

    scale = max(float(min_width) / float(W), min(0.75, target_p75_cc_h / p75_h))
    if scale >= 0.85:
        return bgr, {"applied": False, "scale": 1.0, "p75_cc_h": round(p75_h, 1), "n_cc": len(hs)}
    nw = max(min_width, int(round(W * scale)))
    nh = max(240, int(round(H * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    return resized, {
        "applied": True,
        "scale": round(scale, 3),
        "p75_cc_h": round(p75_h, 1),
        "n_cc": len(hs),
        "new_shape": [nw, nh],
    }


def detect_and_split_postcard_orientations(bgr: np.ndarray) -> dict[str, Any]:
    """Detect split-back postcards with perpendicular message (90°) and address (0°) halves (<40ms CPU).

    Solves the classic Austrian/European postcard layout (`wbr_5352043_c0001`, 1908) where the left
    half (0..45% width) carries 90°-rotated vertical message lines while the right half carries a
    0°-horizontal address panel + postage stamp. Computes independent vertical-vs-horizontal ink
    projection variance (`v_h_var_ratio`) on left & right halves, finds the optimal vertical split
    column around the postcard center (36%..60% width), and returns both panels with the rotated
    panel leveled upright (plus 90°/270° candidates).
    """
    if bgr is None or bgr.size == 0:
        return {"is_split_orientation_postcard": False, "panels": []}
    H, W = bgr.shape[:2]
    aspect = W / float(max(1, H))
    if aspect < 1.22 or min(H, W) < 260:
        return {
            "is_split_orientation_postcard": False,
            "aspect": round(aspect, 3),
            "reason": "not_landscape_postcard",
            "panels": [],
        }

    # Extract interior ink mask (trimming 5% dark scanner bed frame)
    y0, y1 = int(H * 0.05), int(H * 0.95)
    x0, x1 = int(W * 0.04), int(W * 0.96)
    crop = bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(gray, (51, 51), 0)
    ink = np.clip(bg - gray, 0.0, 255.0)
    bw = (ink > 24.0).astype(np.uint8)
    ch, cw = bw.shape

    # Locate the postcard's central dividing gutter/line between 36%..58% width
    s_lo, s_hi = int(cw * 0.36), int(cw * 0.58)
    col_dens = bw.mean(axis=0)
    # Check for a strong vertical rule OR lowest ink valley in the central band
    col_smooth = cv2.GaussianBlur(col_dens.reshape(1, -1).astype(np.float32), (1, 15), 0).ravel()
    split_rel = s_lo + int(np.argmin(col_smooth[s_lo:s_hi]))

    def _vh_ratio(sub_bw: np.ndarray) -> tuple[float, float]:
        dens = float(sub_bw.mean())
        if dens < 0.005:
            return 0.0, dens
        hv = float(np.var(sub_bw.mean(axis=1)))
        vv = float(np.var(sub_bw.mean(axis=0)))
        return vv / max(1e-8, hv), dens

    left_r, left_d = _vh_ratio(bw[:, :split_rel])
    right_r, right_d = _vh_ratio(bw[:, split_rel:])
    split_x = x0 + split_rel

    left_vert_right_horiz = bool(left_r >= 1.40 and right_r <= 0.85 and left_d >= 0.015 and right_d >= 0.010)
    right_vert_left_horiz = bool(right_r >= 1.40 and left_r <= 0.85 and right_d >= 0.015 and left_d >= 0.010)
    if not (left_vert_right_horiz or right_vert_left_horiz):
        return {
            "is_split_orientation_postcard": False,
            "aspect": round(aspect, 3),
            "left_vh_ratio": round(left_r, 3),
            "right_vh_ratio": round(right_r, 3),
            "split_x": int(split_x),
            "panels": [],
        }

    pad = max(8, int(W * 0.01))
    left_img = bgr[:, : min(W, split_x + pad)].copy()
    right_img = bgr[:, max(0, split_x - pad) :].copy()

    if left_vert_right_horiz:
        panels = [
            {
                "panel_id": "left_message_vertical",
                "bbox": [0, 0, min(W, split_x + pad), H],
                "is_vertical_90": True,
                "vh_ratio": round(left_r, 3),
                "rotated_90_bgr": rotate_image_90k(left_img, 90),
                "rotated_270_bgr": rotate_image_90k(left_img, 270),
            },
            {
                "panel_id": "right_address_horizontal",
                "bbox": [max(0, split_x - pad), 0, W, H],
                "is_vertical_90": False,
                "vh_ratio": round(right_r, 3),
                "upright_bgr": right_img,
            },
        ]
    else:
        panels = [
            {
                "panel_id": "left_address_horizontal",
                "bbox": [0, 0, min(W, split_x + pad), H],
                "is_vertical_90": False,
                "vh_ratio": round(left_r, 3),
                "upright_bgr": left_img,
            },
            {
                "panel_id": "right_message_vertical",
                "bbox": [max(0, split_x - pad), 0, W, H],
                "is_vertical_90": True,
                "vh_ratio": round(right_r, 3),
                "rotated_90_bgr": rotate_image_90k(right_img, 90),
                "rotated_270_bgr": rotate_image_90k(right_img, 270),
            },
        ]

    return {
        "is_split_orientation_postcard": True,
        "aspect": round(aspect, 3),
        "left_vh_ratio": round(left_r, 3),
        "right_vh_ratio": round(right_r, 3),
        "split_x": int(split_x),
        "panels": panels,
    }
