"""Tier-1 archival capture, museum mat mounts, stamps, watermarks, and microfilm/optical artifacts.

Directly emulates the capture clutter documented in our 34-folio empirical low-confidence audit:
  - CUDL bright-blue mat + white zig-zag conservation stitching + yellow/white ruler card (`pgp_18306/17456`)
  - JTS white 1x1 cm graph-paper grid + black vertical shelfmark bar (`pgp_12774/12259`)
  - Black velvet studio surround + optional facing-page / fore-edge sliver (`wellcome_gr_354`, `dent_lat_*`)
  - Off-white museum mat + upside-down/bottom metric ruler (`P.Cair.Zen.*`)
  - DigiVatLib circular & diagonal semi-transparent copyright watermarks (`vat_*`, `syriac_vatsir111`)
  - Faded red/blue/purple oval or rectangular archival library stamps (`pgp_9496`, `u_17_0686_0`, `HGB_1_024`)
  - Bitonal microfilm salt-and-pepper / threshold dropout (`vat_et_35_c0052`), grayscale photo (`29_01079`), blur & JPEG
"""

from __future__ import annotations

import cv2
import numpy as np

from rediscover.ocr.synthetic.noise import fbm2d


def _draw_ruler_card(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    rw: int,
    rh: int,
    rng: np.random.Generator,
    *,
    yellow: bool = False,
) -> None:
    """Draw a realistic museum shelfmark + cm/mm scale card onto `canvas` in-place."""
    ch, cw = canvas.shape[:2]
    x0, y0 = max(2, x0), max(2, y0)
    x1, y1 = min(cw - 2, x0 + rw), min(ch - 2, y0 + rh)
    if x1 - x0 < 40 or y1 - y0 < 14:
        return
    bg = (120, 215, 240) if yellow else (238, 238, 235)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), bg, -1)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (70, 70, 70), 1)

    # Tick marks along top edge of ruler
    n_ticks = max(6, (x1 - x0) // 12)
    step = (x1 - x0) / float(n_ticks)
    for i in range(n_ticks + 1):
        tx = int(round(x0 + i * step))
        tick_h = int((y1 - y0) * (0.45 if i % 5 == 0 else 0.25))
        cv2.line(canvas, (tx, y0), (tx, y0 + tick_h), (25, 25, 25), 1, cv2.LINE_AA)

    label = f"MS {int(rng.integers(10, 999))}.{int(rng.integers(1, 99))}"
    font_sc = max(0.32, min(0.70, (y1 - y0) / 42.0))
    cv2.putText(
        canvas,
        label,
        (x0 + 8, y1 - max(4, (y1 - y0) // 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_sc,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )


def _draw_cudl_zigzag_stitching(canvas: np.ndarray, frag_mask: np.ndarray, rng: np.random.Generator) -> None:
    """Draw CUDL-style white conservation zig-zag stitching around the fragment perimeter."""
    h, w = frag_mask.shape
    pad = max(6, int(min(h, w) * 0.015))
    dil = cv2.dilate(frag_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1)))
    contours, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return
    cnt = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(cnt) < 20:
        return
    # Tight sewing-machine CUDL zig-zag stitch pitch (~14-20 px along perimeter)
    stride = max(6, int(round(min(h, w) * rng.uniform(0.010, 0.015))))
    amp = max(4, int(round(min(h, w) * 0.0065)))
    pts: list[tuple[int, int]] = []
    for i in range(0, len(cnt), stride):
        p = cnt[i].astype(np.float32)
        p_next = cnt[(i + stride) % len(cnt)].astype(np.float32)
        v = p_next - p
        ln = float(np.hypot(v[0], v[1])) + 1e-4
        nrm = np.array([-v[1] / ln, v[0] / ln], dtype=np.float32)
        side = 1.0 if ((i // stride) % 2 == 0) else -1.0
        q = p + nrm * (side * amp)
        pts.append((int(round(q[0])), int(round(q[1]))))
    if len(pts) >= 3:
        arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [arr], isClosed=True, color=(236, 238, 240), thickness=max(1, min(h, w) // 650), lineType=cv2.LINE_AA)


def build_archival_mat_background(
    height: int,
    width: int,
    rng: np.random.Generator,
    *,
    style: str = "cudl_blue",
) -> np.ndarray:
    """Render a standalone archival mat background of exact size `(height, width, 3)`."""
    h, w = int(height), int(width)
    if style == "cudl_blue":
        # Cambridge CUDL bright archival blue board (BGR: high B, moderate G, low R)
        base = np.array(
            [rng.uniform(175, 225), rng.uniform(105, 145), rng.uniform(28, 62)],
            dtype=np.float32,
        )
        noise = (fbm2d(h, w, rng, base_grid=8, octaves=3) - 0.5) * 14.0
        bg = np.clip(base[None, None, :] + noise[:, :, None], 0, 255).astype(np.uint8)
    elif style == "jts_grid":
        # JTS / FGP white 1x1 cm archival graph paper + black shelfmark strip on right
        bg = np.full((h, w, 3), int(rng.integers(234, 248)), dtype=np.uint8)
        step = max(22, int(round(min(h, w) * rng.uniform(0.032, 0.052))))
        grid_col = (192, 198, 200)
        major_col = (158, 165, 168)
        for i, x in enumerate(range(0, w, step)):
            cv2.line(bg, (x, 0), (x, h), major_col if (i % 5 == 0) else grid_col, 1)
        for i, y in enumerate(range(0, h, step)):
            cv2.line(bg, (0, y), (w, y), major_col if (i % 5 == 0) else grid_col, 1)
        # Black vertical shelfmark strip on right edge
        bar_w = max(18, int(w * rng.uniform(0.035, 0.065)))
        bg[:, w - bar_w :] = (24, 24, 26)
        cv2.putText(
            bg,
            "JTSL ENA",
            (w - bar_w + 3, max(24, h // 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.30, bar_w / 110.0),
            (225, 225, 225),
            1,
            cv2.LINE_AA,
        )
    elif style == "white_mat_ruler":
        # Light archival cardboard/white mount (`P.Cair.Zen.*`)
        val = int(rng.integers(222, 244))
        noise = (fbm2d(h, w, rng, base_grid=6, octaves=3) - 0.5) * 10.0
        bg = np.clip(val + noise[:, :, None], 0, 255).astype(np.uint8)
        bg = np.repeat(bg, 3, axis=2) if bg.ndim == 2 else np.broadcast_to(bg, (h, w, 3)).copy()
    else:  # black_studio
        # Dark velvet studio surround (`wellcome_*`, `dent_lat_*`, `cudl_add*`)
        base = float(rng.uniform(12.0, 32.0))
        noise = (fbm2d(h, w, rng, base_grid=6, octaves=2) - 0.5) * 8.0
        bg = np.clip(base + noise, 0, 255).astype(np.uint8)
        bg = np.stack([bg, bg, bg], axis=2)
    return bg


def embed_on_archival_mat(
    bgr: np.ndarray,
    rng: np.random.Generator,
    *,
    style: str = "cudl_blue",
    pad_frac_range: tuple[float, float] = (0.06, 0.16),
    rotation_deg_range: tuple[float, float] = (-4.0, 4.0),
    add_ruler: bool = True,
    add_facing_edge: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Embed a folio/fragment onto an archival mat with optional tilt/rotation.

    Returns `(canvas_bgr, mat_only_bgr, affine_2x3, frag_mask_uint8, meta)`.
    `affine_2x3` maps source `(x, y)` coordinates directly onto the returned `canvas_bgr`!
    """
    h, w = bgr.shape[:2]
    pad_l = int(round(w * float(rng.uniform(*pad_frac_range))))
    pad_r = int(round(w * float(rng.uniform(*pad_frac_range))))
    pad_t = int(round(h * float(rng.uniform(*pad_frac_range))))
    pad_b = int(round(h * float(rng.uniform(pad_frac_range[0] * 1.15, pad_frac_range[1] * 1.35))))
    if style == "jts_grid":
        pad_r = max(pad_r, int(w * 0.10))

    angle = float(rng.uniform(*rotation_deg_range))
    # Compute rotated bounding box to avoid clipping any corners
    cx, cy = w * 0.5, h * 0.5
    m_rot = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    cos_a = abs(float(m_rot[0, 0]))
    sin_a = abs(float(m_rot[0, 1]))
    rot_w = int(np.ceil(h * sin_a + w * cos_a))
    rot_h = int(np.ceil(h * cos_a + w * sin_a))

    canvas_w = rot_w + pad_l + pad_r
    canvas_h = rot_h + pad_t + pad_b

    # Shift rotation matrix so rotated image lands at (pad_l, pad_t)
    m_rot[0, 2] += (rot_w * 0.5 - cx) + pad_l
    m_rot[1, 2] += (rot_h * 0.5 - cy) + pad_t

    mat_bg = build_archival_mat_background(canvas_h, canvas_w, rng, style=style)
    canvas = mat_bg.copy()

    # Optional stacked fore-edge leaves peeking directly flush against one page edge (never floating!)
    if add_facing_edge and style == "black_studio" and abs(angle) < 3.5:
        side = "left" if rng.random() < 0.5 else "right"
        sliver_w = max(5, min(pad_l if side == "left" else pad_r, int(w * 0.022)))
        if sliver_w >= 5:
            # Draw subtle stepped cream paper fore-edges flush with the leaf border
            x_edge = (pad_l - sliver_w) if side == "left" else (pad_l + rot_w)
            for k in range(3):
                col = int(175 - k * 24)
                inset = k * max(1, sliver_w // 4)
                if side == "left":
                    cv2.rectangle(canvas, (x_edge + inset, pad_t + 3), (pad_l, pad_t + rot_h - 3), (col - 18, col - 6, col), -1)
                else:
                    cv2.rectangle(canvas, (x_edge, pad_t + 3), (x_edge + sliver_w - inset, pad_t + rot_h - 3), (col - 18, col - 6, col), -1)

    warped_img = cv2.warpAffine(bgr, m_rot, (canvas_w, canvas_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    src_mask = np.full((h, w), 255, dtype=np.uint8)
    frag_mask = cv2.warpAffine(src_mask, m_rot, (canvas_w, canvas_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Subtle drop shadow around fragment edge on bright mats
    if style in ("cudl_blue", "jts_grid", "white_mat_ruler"):
        sh_mask = cv2.GaussianBlur(frag_mask.astype(np.float32) / 255.0, (13, 13), sigmaX=4.0)
        canvas = np.clip(canvas.astype(np.float32) * (1.0 - 0.28 * sh_mask[:, :, None]), 0, 255).astype(np.uint8)

    # Composite fragment cleanly onto mat
    alpha = cv2.GaussianBlur(frag_mask.astype(np.float32) / 255.0, (3, 3), sigmaX=0.6)[:, :, None]
    canvas = np.clip(warped_img.astype(np.float32) * alpha + canvas.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)

    if style == "cudl_blue" and rng.random() < 0.72:
        _draw_cudl_zigzag_stitching(canvas, frag_mask, rng)

    if add_ruler and pad_b >= 22:
        rw = int(canvas_w * rng.uniform(0.28, 0.52))
        rh = max(16, min(pad_b - 6, int(canvas_h * 0.045)))
        rx = int(rng.uniform(0.10, max(0.12, 0.85 - rw / float(canvas_w))) * canvas_w)
        ry = canvas_h - rh - max(4, (pad_b - rh) // 3)
        _draw_ruler_card(canvas, rx, ry, rw, rh, rng, yellow=(style == "cudl_blue" and rng.random() < 0.5))

    return canvas, mat_bg, m_rot.astype(np.float32), frag_mask, {
        "op": "archival_mat",
        "style": style,
        "rotation_deg": round(angle, 2),
        "canvas_wh": [canvas_w, canvas_h],
    }


def apply_library_watermark(
    bgr: np.ndarray,
    rng: np.random.Generator,
    *,
    style: str | None = None,
    alpha_range: tuple[float, float] = (0.10, 0.24),
) -> tuple[np.ndarray, dict]:
    """Overlay DigiVatLib-style semi-transparent circular seal or diagonal copyright watermark."""
    h, w = bgr.shape[:2]
    min_dim = min(h, w)
    wm_style = style or ("circular" if rng.random() < 0.55 else "diagonal")
    alpha = float(rng.uniform(*alpha_range))

    overlay_u8 = np.zeros((h, w), dtype=np.uint8)
    if wm_style == "circular":
        cx = int(w * rng.uniform(0.32, 0.68))
        cy = int(h * rng.uniform(0.32, 0.68))
        rad = max(45, int(min_dim * rng.uniform(0.14, 0.24)))
        thick = max(2, min_dim // 320)
        cv2.circle(overlay_u8, (cx, cy), rad, 255, thick, cv2.LINE_AA)
        cv2.circle(overlay_u8, (cx, cy), int(rad * 0.78), 215, max(1, thick - 1), cv2.LINE_AA)
        fsc = max(0.45, rad / 145.0)
        cv2.putText(overlay_u8, "BIBLIOTECA", (cx - int(rad * 0.65), cy - int(rad * 0.12)), cv2.FONT_HERSHEY_SIMPLEX, fsc, 230, thick, cv2.LINE_AA)
        cv2.putText(overlay_u8, "ARCHIVUM", (cx - int(rad * 0.58), cy + int(rad * 0.28)), cv2.FONT_HERSHEY_SIMPLEX, fsc, 230, thick, cv2.LINE_AA)
        overlay = overlay_u8.astype(np.float32) / 255.0
    else:
        # Repeated diagonal copyright text (`syriac_vatsir111_f20`)
        fsc = max(0.55, min_dim / 950.0)
        thick = max(1, min_dim // 420)
        for frac in (0.30, 0.62):
            cv2.putText(
                overlay_u8,
                "ARCHIVAL COPY ALL RIGHTS RESERVED",
                (int(w * 0.05), int(h * frac)),
                cv2.FONT_HERSHEY_SIMPLEX,
                fsc,
                255,
                thick,
                cv2.LINE_AA,
            )
        m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(rng.uniform(-38.0, -22.0)), 1.0)
        overlay = cv2.warpAffine(overlay_u8.astype(np.float32) / 255.0, m, (w, h), flags=cv2.INTER_LINEAR)

    # Blend lightly toward light grey/white (standard transparent archival watermark)
    wm_color = np.array([215.0, 215.0, 215.0], dtype=np.float32) if rng.random() < 0.7 else np.array([95.0, 95.0, 95.0], dtype=np.float32)
    a3 = np.clip(overlay * alpha, 0.0, 0.40)[:, :, None]
    out = np.clip(bgr.astype(np.float32) * (1.0 - a3) + wm_color[None, None, :] * a3, 0, 255).astype(np.uint8)
    return out, {"op": "library_watermark", "style": wm_style, "alpha": round(alpha, 3)}


def apply_archival_stamp(
    bgr: np.ndarray,
    rng: np.random.Generator,
    *,
    color_name: str | None = None,
    opacity_range: tuple[float, float] = (0.28, 0.55),
) -> tuple[np.ndarray, dict]:
    """Composite a realistic faded oval/rectangular institutional ink stamp (pgp_9496, u_17_0686_0)."""
    h, w = bgr.shape[:2]
    min_dim = min(h, w)
    cname = color_name or str(rng.choice(["red", "blue", "purple"], p=[0.45, 0.35, 0.20]))
    # Optical absorption vectors in BGR so stamp overlays text transparently (multiplicative!)
    if cname == "red":
        abs_bgr = np.array([1.25, 1.05, 0.14], dtype=np.float32)
    elif cname == "blue":
        abs_bgr = np.array([0.16, 0.70, 1.22], dtype=np.float32)
    else:  # purple
        abs_bgr = np.array([0.42, 1.18, 0.45], dtype=np.float32)

    stamp_u8 = np.zeros((h, w), dtype=np.uint8)
    cx = int(w * rng.uniform(0.20, 0.80))
    cy = int(h * rng.uniform(0.18, 0.82))
    rx = max(24, int(min_dim * rng.uniform(0.055, 0.105)))
    ry = max(14, int(rx * rng.uniform(0.45, 0.72)))
    ang = float(rng.uniform(-18.0, 18.0))
    thick = max(1, min_dim // 450)

    if rng.random() < 0.65:
        cv2.ellipse(stamp_u8, (cx, cy), (rx, ry), ang, 0, 360, 255, thick, cv2.LINE_AA)
        cv2.ellipse(stamp_u8, (cx, cy), (max(8, int(rx * 0.82)), max(6, int(ry * 0.78))), ang, 0, 360, 205, 1, cv2.LINE_AA)
    else:
        x0, y0 = max(2, cx - rx), max(2, cy - ry)
        x1, y1 = min(w - 2, cx + rx), min(h - 2, cy + ry)
        cv2.rectangle(stamp_u8, (x0, y0), (x1, y1), 255, thick, cv2.LINE_AA)

    fsc = max(0.32, rx / 115.0)
    cv2.putText(stamp_u8, "UNIV. LIB.", (max(2, cx - int(rx * 0.72)), cy + int(ry * 0.15)), cv2.FONT_HERSHEY_SIMPLEX, fsc, 240, max(1, thick), cv2.LINE_AA)
    stamp = stamp_u8.astype(np.float32) / 255.0

    # Irregular ink-pad transfer wear
    pad_noise = 0.45 + 0.75 * fbm2d(h, w, rng, base_grid=16, octaves=2)
    op = float(rng.uniform(*opacity_range))
    stamp = cv2.GaussianBlur(stamp, (3, 3), sigmaX=0.6) * pad_noise * op

    out_f = (bgr.astype(np.float32) / 255.0) * np.exp(-stamp[:, :, None] * abs_bgr[None, None, :])
    return np.clip(np.round(out_f * 255.0), 0, 255).astype(np.uint8), {
        "op": "archival_stamp",
        "color": cname,
        "opacity": round(op, 3),
    }


def apply_capture_degradation(
    bgr: np.ndarray,
    rng: np.random.Generator,
    *,
    grayscale_prob: float = 0.0,
    microfilm_prob: float = 0.0,
    blur_prob: float = 0.35,
    vignette_prob: float = 0.45,
    jpeg_prob: float = 0.60,
    jpeg_quality_range: tuple[int, int] = (42, 82),
) -> tuple[np.ndarray, dict]:
    """Optical defocus, uneven scanner vignette, grayscale photo, bitonal microfilm, and JPEG noise."""
    out = bgr.copy()
    h, w = out.shape[:2]
    applied: list[str] = []

    # 1. Uneven camera/scanner lighting vignette
    if rng.random() < vignette_prob:
        cx = float(rng.uniform(0.32, 0.68)) * w
        cy = float(rng.uniform(0.32, 0.68)) * h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((xx - cx) / max(1.0, w * 0.78)) ** 2 + ((yy - cy) / max(1.0, h * 0.78)) ** 2
        strength = float(rng.uniform(0.10, 0.28))
        vig = np.clip(1.0 - strength * r2, 0.58, 1.05).astype(np.float32)
        out = np.clip(out.astype(np.float32) * vig[:, :, None], 0, 255).astype(np.uint8)
        applied.append(f"vignette({strength:.2f})")

    # 2. Optical defocus / slight camera shake blur
    if rng.random() < blur_prob:
        sigma = float(rng.uniform(0.45, 1.25))
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma)
        applied.append(f"blur({sigma:.2f})")

    # 3. Bitonal microfilm degradation (`vat_et_35_c0052`: threshold dropout + salt-and-pepper)
    if rng.random() < microfilm_prob:
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
        block = max(21, int(min(h, w) * 0.035) | 1)
        local_mean = cv2.GaussianBlur(gray, (block, block), sigmaX=block * 0.35)
        # Spatially drifting threshold bias causes realistic localized thin-stroke dropout
        drift = (fbm2d(h, w, rng, base_grid=4, octaves=3) - 0.5) * 18.0
        bias = float(rng.uniform(6.0, 14.0)) + drift
        bw = np.where(gray < (local_mean - bias), 18, 242).astype(np.uint8)
        # Salt-and-pepper microfilm dust
        sp = rng.random((h, w), dtype=np.float32)
        bw[sp < 0.004] = 20
        bw[sp > 0.996] = 240
        out = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
        applied.append("bitonal_microfilm")
    elif rng.random() < grayscale_prob:
        # Grayscale archival photograph (`29_01079_default`)
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        applied.append("grayscale")

    # 4. JPEG archival recompression
    if rng.random() < jpeg_prob:
        q = int(rng.integers(jpeg_quality_range[0], jpeg_quality_range[1] + 1))
        ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec
                applied.append(f"jpeg(Q={q})")

    return out, {"op": "capture_degradation", "applied": applied}
