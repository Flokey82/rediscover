"""Tier-2 structural damage operators with strict Zero-Hallucination GT Guardrails.

Includes:
  - Jagged torn outer edges & interior wormholes / palm-leaf string holes (`apply_tears_and_holes`)
  - Papyrus horizontal fiber stripping / delamination (`apply_papyrus_delamination`)
  - Red/brown table rulings, light pen strikethroughs, and margin-safe distractors (`apply_rulings_and_distractors`)

CRITICAL GUARDRAIL (`OCR_ROADMAP.md` §5.3d):
  - In `mode="htr"` (Kraken line recognition), tears/holes are strictly forbidden from erasing
    any pixel inside the dilated `<TextLine>` protection mask (`intersection == 0` enforced!).
  - In `mode="partial_glyph"` (`MaskedGlyphNet` / `Hangman`), tears/holes/delamination freely
    intersect characters and return the pixel-exact binary `survival_mask` (`1`=intact, `0`=erased).
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from rediscover.ocr.synthetic.noise import fbm2d, fractal_polyline


def build_protected_text_mask(
    height: int,
    width: int,
    line_polygons: Sequence[np.ndarray],
    *,
    margin_px: int = 6,
) -> np.ndarray:
    """Rasterize union of all GT `<TextLine>` polygons dilated by `margin_px` (uint8 0/255)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in line_polygons:
        arr = np.asarray(poly, dtype=np.int32)
        if arr.ndim == 2 and len(arr) >= 3:
            cv2.fillPoly(mask, [arr], 255)
    if margin_px > 0 and int(mask.max()) > 0:
        k = margin_px * 2 + 1
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return mask


def _composite_hole_with_fibrous_bevel(
    bgr: np.ndarray,
    mat_bgr: np.ndarray,
    cutout_mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Punch `cutout_mask` (uint8 0/255, 255=removed paper) revealing `mat_bgr` with fibrous edge shadow."""
    if int(cutout_mask.max()) == 0:
        return bgr
    h, w = bgr.shape[:2]
    mat = mat_bgr if mat_bgr.shape[:2] == (h, w) else cv2.resize(mat_bgr, (w, h), interpolation=cv2.INTER_LINEAR)

    # Fibrous 2-4px darkened bevel rim immediately adjacent to the torn paper edge
    k_rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dil = cv2.dilate(cutout_mask, k_rim)
    rim = ((dil > 0) & (cutout_mask == 0)).astype(np.float32)
    rim_soft = cv2.GaussianBlur(rim, (5, 5), sigmaX=1.4)
    # Modulate rim slightly with fine fibrous noise so torn paper edges look organic
    fib = 0.65 + 0.55 * fbm2d(h, w, rng, base_grid=max(12, min(h, w) // 24), octaves=2)
    rim_dark = np.clip(1.0 - 0.42 * rim_soft * fib, 0.45, 1.0)

    paper_beveled = np.clip(bgr.astype(np.float32) * rim_dark[:, :, None], 0, 255)
    # Softly anti-alias hole alpha by 1px
    a_hole = cv2.GaussianBlur((cutout_mask > 0).astype(np.float32), (3, 3), sigmaX=0.6)[:, :, None]
    out = paper_beveled * (1.0 - a_hole) + mat.astype(np.float32) * a_hole
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _draw_protruding_fibres(
    cut_torn: np.ndarray,
    rng: np.random.Generator,
    res: float,
) -> np.ndarray:
    """Thin random-walk paper fibres sticking out of a torn edge over the hole (alpha map in [0, 1])."""
    h, w = cut_torn.shape
    alpha = np.zeros((h, w), dtype=np.float32)
    inside = (cut_torn > 0).astype(np.uint8)
    if int(inside.sum()) < 20:
        return alpha
    dist_c = cv2.distanceTransform(inside, cv2.DIST_L2, 3)
    ys, xs = np.where((dist_c > 0) & (dist_c <= 1.5))
    if ys.size < 8:
        return alpha
    gx = cv2.Sobel(dist_c, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(dist_c, cv2.CV_32F, 0, 1, ksize=3)
    n = int(np.clip(ys.size / 40.0, 6, 80) * float(rng.uniform(0.4, 1.0)))
    pick = rng.choice(ys.size, size=min(n, ys.size), replace=False)
    for i in pick:
        x, y = float(xs[i]), float(ys[i])
        dx, dy = float(gx[ys[i], xs[i]]), float(gy[ys[i], xs[i]])
        nn = float(np.hypot(dx, dy))
        if nn < 1e-4:
            continue
        ang = float(np.arctan2(dy / nn, dx / nn)) + float(rng.normal(0.0, 0.5))
        length = float(rng.uniform(4.0, 18.0)) * res
        steps = max(3, int(length))
        pts = [(x, y)]
        for _ in range(steps):
            ang += float(rng.normal(0.0, 0.18))
            x += np.cos(ang)
            y += np.sin(ang)
            pts.append((x, y))
        cv2.polylines(alpha, [np.round(np.array(pts)).astype(np.int32)], False, float(rng.uniform(0.35, 0.85)), 1, cv2.LINE_AA)
    alpha *= inside.astype(np.float32)
    return cv2.GaussianBlur(alpha, (3, 3), sigmaX=0.4)


def render_tear_edges(
    bgr: np.ndarray,
    mat_bgr: np.ndarray,
    cut_torn: np.ndarray,
    cut_knife: np.ndarray,
    rng: np.random.Generator,
    *,
    char: np.ndarray | None = None,
    protect: np.ndarray | None = None,
    glyph: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite torn / knife-cut losses over the mat with physically motivated edge appearance.

    - Charring (brown->black gradient, kills ink contrast) on surviving paper near burnt edges.
    - Two-ply "skinned" pale fibre band (1-6 px, patchy) along torn edges: the top ply peels off
      with the ink, so `ink_retention` drops there.
    - Thin variable dark rim at the very edge (lifted paper shadow).
    - Cast shadow of the raised leaf onto the exposed mat (random light direction).
    - Protruding fibres drawn ONLY over the hole (never affect text survival).
    Knife cuts get a crisp edge: no fibres / skinning.

    Returns `(out_f32_bgr, ink_retention_f32)`.
    """
    h, w = bgr.shape[:2]
    mat = mat_bgr if mat_bgr.shape[:2] == (h, w) else cv2.resize(mat_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    out = bgr.astype(np.float32)
    ret = np.ones((h, w), dtype=np.float32)
    res = 0.5 if glyph else float(max(0.5, min(h, w) / 1000.0))
    cut = np.maximum(cut_torn, cut_knife)
    paper = cut == 0
    prot = protect if (protect is not None and protect.shape == (h, w)) else None

    # 1. Charring on surviving paper
    if char is not None and char.shape == (h, w) and float(char.max()) > 0.01:
        c = np.clip(char, 0.0, 1.0).astype(np.float32)
        c[~paper] = 0.0
        if prot is not None:
            c[prot] = 0.0
        brown = np.array([45, 75, 115], dtype=np.float32)
        black = np.array([18, 20, 24], dtype=np.float32)
        col = brown[None, None, :] * (1.0 - c[:, :, None]) + black[None, None, :] * c[:, :, None]
        a = (0.92 * c)[:, :, None]
        out = out * (1.0 - a) + col * a
        ret *= np.clip(1.0 - 1.15 * c, 0.0, 1.0)

    if int(cut.max()) == 0:
        return out, ret

    # 2. Two-ply skinned band + dark rim along TORN edges
    if int(cut_torn.max()) > 0:
        dist_in = cv2.distanceTransform((cut_torn == 0).astype(np.uint8), cv2.DIST_L2, 3)
        near = dist_in < 10.0 * res + 2.0
        if not glyph:
            bw_map = (1.0 + 5.0 * fbm2d(h, w, rng, base_grid=max(6, min(h, w) // 60), octaves=2)) * res
            presence = np.clip((fbm2d(h, w, rng, base_grid=max(5, min(h, w) // 90), octaves=2) - 0.35) / 0.25, 0.0, 1.0)
            skin = np.clip(1.0 - dist_in / np.maximum(0.5, bw_map), 0.0, 1.0) * presence
            skin[~paper] = 0.0
            skin[~near] = 0.0
            if prot is not None:
                skin[prot] = 0.0
            lift = skin * float(rng.uniform(0.25, 0.60))
            med = np.median(bgr[paper & near].reshape(-1, 3), axis=0).astype(np.float32) if np.any(paper & near) else np.array([200, 215, 225], np.float32)
            pale = 0.5 * med + 0.5 * np.array([232, 238, 242], dtype=np.float32)
            out = out * (1.0 - lift[:, :, None]) + pale[None, None, :] * lift[:, :, None]
            ret *= 1.0 - lift
        rim_w = float(rng.uniform(0.8, 1.6)) * res
        rim = np.exp(-((dist_in / rim_w) ** 2)).astype(np.float32) * (dist_in > 0)
        fib = 0.65 + 0.55 * fbm2d(h, w, rng, base_grid=max(12, min(h, w) // 24), octaves=2)
        rim_op = float(rng.uniform(0.18, 0.40))
        rim_f = rim * rim_op * fib
        if prot is not None:
            rim_f[prot] = 0.0
        out = out * (1.0 - rim_f[:, :, None])

    # 3. Cast shadow of the leaf onto the exposed mat
    ang = float(rng.uniform(0.0, 2.0 * np.pi))
    off = float(rng.uniform(0.5, 1.0) if glyph else rng.uniform(1.0, 3.0) * res)
    paper_f = paper.astype(np.float32)
    m_sh = np.array([[1.0, 0.0, np.cos(ang) * off], [0.0, 1.0, np.sin(ang) * off]], dtype=np.float32)
    shifted = cv2.warpAffine(paper_f, m_sh, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sh = cv2.GaussianBlur(shifted, (0, 0), sigmaX=max(0.5, float(rng.uniform(1.0, 2.5)) * res))
    shadow = sh * (~paper)
    mat_f = mat.astype(np.float32) * (1.0 - float(rng.uniform(0.25, 0.45)) * shadow[:, :, None])

    # 4. Composite holes (torn: soft 1px AA, knife: crisp)
    a_t = cv2.GaussianBlur((cut_torn > 0).astype(np.float32), (3, 3), sigmaX=0.6)
    a_k = cv2.GaussianBlur((cut_knife > 0).astype(np.float32), (3, 3), sigmaX=0.35)
    a = np.maximum(a_t, a_k)
    if prot is not None:
        a[prot] = np.minimum(a[prot], (cut[prot] > 0).astype(np.float32))
    out = out * (1.0 - a[:, :, None]) + mat_f * a[:, :, None]

    # 5. Protruding fibres over the hole (torn only)
    if (not glyph) and int(cut_torn.max()) > 0:
        fa = _draw_protruding_fibres(cut_torn, rng, res)
        if float(fa.max()) > 0:
            pm = paper & (cv2.dilate(cut_torn, np.ones((3, 3), np.uint8)) > 0)
            fcol = np.median(bgr[pm].reshape(-1, 3), axis=0).astype(np.float32) if np.any(pm) else np.array([210, 222, 230], np.float32)
            out = out * (1.0 - fa[:, :, None]) + fcol[None, None, :] * fa[:, :, None]

    return out, ret


def _sample_irregular_blob(
    height: int,
    width: int,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    rng: np.random.Generator,
    hole_bank: Sequence[np.ndarray] | None = None,
) -> np.ndarray:
    """Create an irregular wormhole / tear polygon mask (either from real hole bank or fractal contour)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if hole_bank and len(hole_bank) > 0 and rng.random() < 0.65:
        tpl = hole_bank[int(rng.integers(0, len(hole_bank)))]
        tw = max(6, int(round(rx * 2.0)))
        th = max(6, int(round(ry * 2.0)))
        resized = cv2.resize((tpl > 0).astype(np.uint8) * 255, (tw, th), interpolation=cv2.INTER_LINEAR)
        if rng.random() < 0.5:
            resized = cv2.flip(resized, 1)
        if rng.random() < 0.5:
            resized = cv2.flip(resized, 0)
        x0 = int(round(cx - tw * 0.5))
        y0 = int(round(cy - th * 0.5))
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(width, x0 + tw), min(height, y0 + th)
        if dx1 > dx0 and dy1 > dy0:
            mask[dy0:dy1, dx0:dx1] = (resized[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)] > 127).astype(np.uint8) * 255
        return mask

    # Procedural irregular jagged wormhole polygon
    n_verts = int(rng.integers(10, 18))
    angles = np.linspace(0.0, 2.0 * np.pi, n_verts, endpoint=False)
    pts: list[list[int]] = []
    for a in angles:
        jitter = float(rng.uniform(0.55, 1.35))
        px = int(round(cx + np.cos(a) * rx * jitter))
        py = int(round(cy + np.sin(a) * ry * jitter))
        pts.append([px, py])
    cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)
    return mask


def apply_tears_and_holes(
    bgr: np.ndarray,
    rng: np.random.Generator,
    *,
    mat_bgr: np.ndarray,
    doc_mask: np.ndarray | None = None,
    protected_mask: np.ndarray | None = None,
    hole_bank: Sequence[np.ndarray] | None = None,
    mode: str = "htr",  # "htr" (zero GT overlap!) | "htr_trim" | "partial_glyph" (erasure allowed)
    outer_edge_tears: bool = True,
    n_wormholes_range: tuple[int, int] = (1, 4),
    string_holes: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Backward-compatible wrapper: partial-length jagged edge tear + interior wormholes.

    Delegates to the Phase 5.3e `operators_tears.apply_structural_tears` engine (realistic edge
    rendering, shrink-to-fit HTR guard). Returns `(out_bgr, survival_mask_uint8, meta)`.
    """
    from rediscover.ocr.synthetic.operators_tears import apply_structural_tears
    from rediscover.ocr.synthetic.presets import TearProfile

    fams = (["edge_partial"] if outer_edge_tears else []) + (["wormholes"] if n_wormholes_range[1] > 0 else [])
    if not fams and not string_holes:
        h, w = bgr.shape[:2]
        return bgr.copy(), np.full((h, w), 255, dtype=np.uint8), {"op": "tears_and_holes", "skipped": True}
    prof = TearProfile(weights=tuple((f, 1.0) for f in fams) or (("wormholes", 1.0),), events_range=(len(fams), len(fams)))
    out, survival, _ret, meta = apply_structural_tears(
        bgr,
        rng,
        mat_bgr=mat_bgr,
        doc_mask=doc_mask,
        protected_mask=protected_mask,
        mode=mode,
        profile=prof,
        hole_bank=hole_bank,
        wormholes_range=n_wormholes_range,
        string_holes=string_holes,
        families=fams or None,
    )
    meta = dict(meta)
    meta["op"] = "tears_and_holes"
    meta["edge_tear_sides"] = [e.get("side") for e in meta.get("tear_events", []) if e.get("family") == "edge_partial"]
    meta["placed_holes"] = sum(int(e.get("placed", 0)) for e in meta.get("tear_events", []) if e.get("family") == "wormholes")
    return out, survival, meta


def apply_papyrus_delamination(
    bgr: np.ndarray,
    rng: np.random.Generator,
    *,
    mat_bgr: np.ndarray,
    doc_mask: np.ndarray | None = None,
    protected_mask: np.ndarray | None = None,
    mode: str = "htr",
    n_strips_range: tuple[int, int] = (2, 5),
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Simulate horizontal papyrus fiber stripping / delamination strictly within `doc_mask`."""
    h, w = bgr.shape[:2]
    dmask = (doc_mask > 0) if (doc_mask is not None and doc_mask.shape == (h, w)) else np.ones((h, w), dtype=bool)
    ys_d, xs_d = np.where(dmask)
    if ys_d.size < 200:
        return bgr.copy(), np.full((h, w), 255, dtype=np.uint8), {"op": "papyrus_delamination", "skipped": True}
    dy0, dy1 = int(ys_d.min()), int(ys_d.max())
    dx0, dx1 = int(xs_d.min()), int(xs_d.max())
    dh, dw = max(16, dy1 - dy0 + 1), max(16, dx1 - dx0 + 1)

    prot = (protected_mask > 0) if (mode == "htr" and protected_mask is not None and protected_mask.shape == (h, w)) else None
    n_strips = int(rng.integers(n_strips_range[0], n_strips_range[1] + 1))
    cutout = np.zeros((h, w), dtype=np.uint8)
    abrade = np.zeros((h, w), dtype=np.float32)

    # Sample natural warm papyrus sub-fiber color directly from the document itself (no pale tape look!)
    med_doc = np.median(bgr[dmask].reshape(-1, 3), axis=0).astype(np.float32)
    sub_tone = np.clip(med_doc * np.array([0.82, 0.86, 0.90], dtype=np.float32), 30, 220)

    for _ in range(n_strips):
        y0 = int(rng.integers(dy0 + int(0.05 * dh), max(dy0 + int(0.06 * dh) + 1, dy1 - int(0.05 * dh))))
        strip_h = max(2, int(round(rng.uniform(0.003, 0.010) * dh)))
        x0 = dx0 + int(rng.uniform(0.0, 0.60) * dw)
        x1 = min(dx1, x0 + int(rng.uniform(0.18, 0.50) * dw))
        top = fractal_polyline((float(x0), float(y0)), (float(x1), float(y0)), rng, depth=4, roughness=0.03)
        bot = fractal_polyline((float(x1), float(y0 + strip_h)), (float(x0), float(y0 + strip_h)), rng, depth=4, roughness=0.03)
        poly = np.round(np.vstack([top, bot])).astype(np.int32)
        cand = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(cand, [poly], 255)
        cand[~dmask] = 0
        if prot is not None and bool(np.any((cand > 0) & prot)):
            abrade = np.maximum(abrade, (cand > 0).astype(np.float32) * float(rng.uniform(0.18, 0.32)))
        else:
            cutout = np.maximum(cutout, cand)

    out = bgr.copy()
    if float(abrade.max()) > 0.0:
        a3 = cv2.GaussianBlur(abrade, (3, 3), sigmaX=0.7)[:, :, None]
        out = np.clip(out.astype(np.float32) * (1.0 - a3) + sub_tone[None, None, :] * a3, 0, 255).astype(np.uint8)

    cutout[~dmask] = 0
    if prot is not None:
        cutout[prot] = 0
    out = _composite_hole_with_fibrous_bevel(out, mat_bgr, cutout, rng)
    survival_mask = np.where(cutout > 0, 0, 255).astype(np.uint8)
    return out, survival_mask, {
        "op": "papyrus_delamination",
        "mode": mode,
        "n_strips": n_strips,
        "erased_frac": round(float((cutout > 0).mean()), 4),
    }


def apply_rulings_and_distractors(
    bgr: np.ndarray,
    rng: np.random.Generator,
    *,
    line_polygons: Sequence[np.ndarray] | None = None,
    add_table_ruling: bool = False,
    add_strikethrough: bool = False,
    ruling_color: str = "red",
) -> tuple[np.ndarray, dict]:
    """Add red/brown table ruling frames (`wellcome_ms_ar_71`) or light pen strikethroughs (`wellcome_gr_354`)."""
    out = bgr.copy()
    h, w = out.shape[:2]
    applied: list[str] = []

    if add_table_ruling:
        # Thin hand-ruled red or brown frame + optional column/inter-line dividers
        abs_bgr = np.array([1.15, 0.95, 0.14], dtype=np.float32) if ruling_color == "red" else np.array([0.85, 0.72, 0.58], dtype=np.float32)
        rmap = np.zeros((h, w), dtype=np.float32)
        thick = max(1, min(h, w) // 550)
        mx = int(w * rng.uniform(0.05, 0.11))
        my = int(h * rng.uniform(0.05, 0.11))
        cv2.rectangle(rmap, (mx, my), (w - mx, h - my), 0.75, thick, cv2.LINE_AA)
        if rng.random() < 0.5:
            # Double outer border (`wellcome_eth19`, `wellcome_ms_ar_71`)
            gap = max(4, thick * 3)
            cv2.rectangle(rmap, (mx + gap, my + gap), (w - mx - gap, h - my - gap), 0.65, max(1, thick), cv2.LINE_AA)
        # Draw faint horizontal ruled lines between text lines if polygons exist
        if line_polygons and len(line_polygons) >= 3:
            ys = sorted(float(np.asarray(p)[:, 1].max()) for p in line_polygons if len(p) >= 3)
            for y_line in ys[:: int(rng.integers(1, 3))]:
                yi = int(round(min(h - 2, y_line + 2)))
                cv2.line(rmap, (mx, yi), (w - mx, yi), 0.45, 1, cv2.LINE_AA)
        rmap = cv2.GaussianBlur(rmap, (3, 3), sigmaX=0.5)
        out_f = (out.astype(np.float32) / 255.0) * np.exp(-rmap[:, :, None] * abs_bgr[None, None, :])
        out = np.clip(np.round(out_f * 255.0), 0, 255).astype(np.uint8)
        applied.append(f"table_ruling({ruling_color})")

    if add_strikethrough and line_polygons and len(line_polygons) > 0:
        # Thin, light pen cancellation stroke over 1 short span (keeps letters readable!)
        idx = int(rng.integers(0, len(line_polygons)))
        poly = np.asarray(line_polygons[idx], dtype=np.float32)
        if poly.ndim == 2 and len(poly) >= 3:
            x0, x1 = float(poly[:, 0].min()), float(poly[:, 0].max())
            y0, y1 = float(poly[:, 1].min()), float(poly[:, 1].max())
            span = max(20.0, (x1 - x0) * float(rng.uniform(0.20, 0.55)))
            sx0 = float(rng.uniform(x0, max(x0 + 1.0, x1 - span)))
            sy0 = float(rng.uniform(y0 + 0.3 * (y1 - y0), y0 + 0.7 * (y1 - y0)))
            sy1 = float(rng.uniform(y0 + 0.3 * (y1 - y0), y0 + 0.7 * (y1 - y0)))
            smap = np.zeros((h, w), dtype=np.float32)
            cv2.line(smap, (int(sx0), int(sy0)), (int(sx0 + span), int(sy1)), float(rng.uniform(0.32, 0.55)), max(1, min(h, w) // 500), cv2.LINE_AA)
            smap = cv2.GaussianBlur(smap, (3, 3), sigmaX=0.5)
            ink_abs = np.array([1.05, 0.85, 0.65], dtype=np.float32)
            out_f = (out.astype(np.float32) / 255.0) * np.exp(-smap[:, :, None] * ink_abs[None, None, :])
            out = np.clip(np.round(out_f * 255.0), 0, 255).astype(np.uint8)
            applied.append("light_strikethrough")

    return out, {"op": "rulings_and_distractors", "applied": applied}
