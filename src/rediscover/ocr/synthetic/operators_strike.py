"""Phase 5.3e varied pen strikethroughs & cancellations over GT text lines.

Styles (`STRIKE_STYLES`):
  - `single`      one horizontal stroke through the x-height (slight slope + hand wobble)
  - `double`      two parallel horizontal strokes
  - `diagonal`    one slash across 1-2 words (either direction)
  - `hatch`       3-8 parallel diagonal strokes across a span
  - `cross`       an X over 1-3 words
  - `block_cross` a large thin X cancelling a block of 2-6 lines
  - `squiggle`    sinusoidal wavy line through the core
  - `zigzag`      sharp-turn zigzag through the core
  - `scribble`    dense looped (cycloid) cancellation — renders text illegible

Every stroke varies in pen width (thin/bold), pressure (width & density along the stroke),
dry-out, slope/angle, overhang and ink (same pen as the page, a later hand, or red).

GT policy: strokes are composited optically (Beer-Lambert) and returned as an *occlusion*
`ink_retention` map. In `htr_trim` the zone-aware trimmer keeps struck-but-legible glyphs
(thin single strikes) and drops glyphs whose core is covered (scribbles, hatching, bold X).
In margin-safe `mode="htr"` (no trimming) only LIGHT thin styles are used.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from rediscover.ocr.synthetic.noise import smooth_noise_1d
from rediscover.ocr.synthetic.operators_tears import TearLine, _proportional_slots

STRIKE_STYLES: tuple[str, ...] = (
    "single",
    "double",
    "diagonal",
    "hatch",
    "cross",
    "block_cross",
    "squiggle",
    "zigzag",
    "scribble",
)
LIGHT_STRIKE_STYLES: tuple[str, ...] = ("single", "double", "diagonal", "squiggle")
DEFAULT_STRIKE_WEIGHTS: dict[str, float] = {
    "single": 1.0,
    "double": 0.5,
    "diagonal": 0.6,
    "hatch": 0.35,
    "cross": 0.45,
    "block_cross": 0.15,
    "squiggle": 0.45,
    "zigzag": 0.30,
    "scribble": 0.25,
}


def _sample_ink_colour(bgr: np.ndarray, lines: Sequence[TearLine]) -> np.ndarray:
    """Median BGR of the darkest ~4% pixels inside the GT line polygons (the scribe's own pen)."""
    h, w = bgr.shape[:2]
    m = np.zeros((h, w), dtype=np.uint8)
    for ln in lines:
        cv2.fillPoly(m, [np.round(ln.polygon).astype(np.int32)], 255)
    px = bgr[m > 0].reshape(-1, 3).astype(np.float32)
    if px.shape[0] < 50:
        return np.array([40.0, 45.0, 55.0], dtype=np.float32)
    lum = px @ np.array([0.114, 0.587, 0.299], dtype=np.float32)
    thr = float(np.percentile(lum, 4))
    return np.median(px[lum <= thr], axis=0).astype(np.float32)


def _paper_colour(bgr: np.ndarray, lines: Sequence[TearLine]) -> np.ndarray:
    h, w = bgr.shape[:2]
    m = np.zeros((h, w), dtype=np.uint8)
    for ln in lines:
        cv2.fillPoly(m, [np.round(ln.polygon).astype(np.int32)], 255)
    px = bgr[m > 0].reshape(-1, 3).astype(np.float32)
    if px.shape[0] < 50:
        px = bgr.reshape(-1, 3).astype(np.float32)
    return np.percentile(px, 75, axis=0).astype(np.float32)


def _pen_profile(n: int, rng: np.random.Generator, w0: float) -> tuple[np.ndarray, np.ndarray]:
    """Width & density along a stroke: pressure variation, entry/exit taper, ink dry-out."""
    t = np.linspace(0.0, 1.0, max(2, n), dtype=np.float32)
    press = 0.5 + 0.5 * smooth_noise_1d(len(t), rng, n_waves=(0.8, 3.0))
    widths = w0 * (0.70 + 0.55 * press)
    taper = np.clip(np.minimum(t, 1.0 - t) / 0.08, 0.0, 1.0)
    widths = widths * (0.45 + 0.55 * taper)
    dry_end = float(rng.uniform(0.45, 1.0))
    dens = float(rng.uniform(0.70, 1.0)) * (1.0 - (1.0 - dry_end) * t) * (0.85 + 0.15 * press)
    return widths.astype(np.float32), np.clip(dens, 0.15, 1.0).astype(np.float32)


def _draw_stroke(h: int, w: int, path: np.ndarray, widths: np.ndarray, dens: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Rasterize a variable-width stroke into a local float density canvas. Returns (canvas, (x0, y0, x1, y1))."""
    pad = int(np.ceil(float(widths.max()))) + 3
    x0 = max(0, int(np.floor(float(path[:, 0].min()))) - pad)
    y0 = max(0, int(np.floor(float(path[:, 1].min()))) - pad)
    x1 = min(w, int(np.ceil(float(path[:, 0].max()))) + pad + 1)
    y1 = min(h, int(np.ceil(float(path[:, 1].max()))) + pad + 1)
    if x1 <= x0 + 1 or y1 <= y0 + 1:
        return None
    canvas = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    shift = 4  # sub-pixel precision for cv2 drawing
    sc = float(1 << shift)
    pts = np.round((path - np.array([x0, y0], dtype=np.float32)) * sc).astype(np.int32)
    for i in range(len(pts) - 1):
        wd = float(widths[i])
        a = float(dens[i]) * (min(1.0, wd) if wd < 1.0 else 1.0)
        th = max(1, int(round(wd)))
        cv2.line(canvas, tuple(int(v) for v in pts[i]), tuple(int(v) for v in pts[i + 1]), a, th, cv2.LINE_AA, shift)
    canvas = cv2.GaussianBlur(canvas, (3, 3), sigmaX=0.5)
    return canvas, (x0, y0, x1, y1)


def _densify(path: np.ndarray, step: float = 1.5) -> np.ndarray:
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(float(np.hypot(*(b - a))) / step)))
        for k in range(1, n + 1):
            out.append(a + (b - a) * (k / n))
    return np.asarray(out, dtype=np.float32)


def _word_span(ln: TearLine, rng: np.random.Generator, *, max_words: int) -> tuple[float, float] | None:
    z = ln.zones
    slots = _proportional_slots(ln.text, z.rtl, z.u_ink_min, z.u_ink_max)
    if not slots:
        return None
    if rng.random() < 0.18 and max_words >= 3:
        return z.u_ink_min, z.u_ink_max
    # Visual words = runs of non-space slots
    words: list[tuple[float, float]] = []
    cur: list[tuple[float, float]] = []
    for ch, a, b in slots:
        if ch == " ":
            if cur:
                words.append((cur[0][0], cur[-1][1]))
                cur = []
        else:
            cur.append((a, b))
    if cur:
        words.append((cur[0][0], cur[-1][1]))
    if not words:
        return None
    k = int(rng.integers(1, min(max_words, len(words)) + 1))
    i0 = int(rng.integers(0, len(words) - k + 1))
    return words[i0][0], words[i0 + k - 1][1]


def _style_paths(style: str, lines: Sequence[TearLine], li: int, rng: np.random.Generator) -> list[np.ndarray]:
    """World-space polylines for one strike event of `style` anchored on line `li`."""
    ln = lines[li]
    z = ln.zones
    core = z.core_height
    dv_c = 0.5 * (z.dv_xtop + z.dv_base)
    max_words = 2 if style in ("diagonal", "cross") else 3
    span = _word_span(ln, rng, max_words=max_words)
    if span is None:
        return []
    u0, u1 = span
    over = core * float(rng.uniform(-0.2, 0.6))
    u0, u1 = u0 - over, u1 + core * float(rng.uniform(-0.2, 0.6))
    length = max(4.0, u1 - u0)
    n = max(12, int(length / 1.5))
    us = np.linspace(u0, u1, n, dtype=np.float32)
    wob = smooth_noise_1d(n, rng, n_waves=(1.0, 5.0))

    def _w(u: np.ndarray, dv: np.ndarray) -> np.ndarray:
        return z.world(u, dv)

    paths: list[np.ndarray] = []
    if style in ("single", "double"):
        slope = float(np.tan(np.deg2rad(rng.uniform(-3.5, 3.5))))
        if style == "single":
            offs = [0.0]
        else:
            # 2 or 3 parallel horizontal strokes
            offs = [-0.5, 0.5] if rng.random() < 0.70 else [-0.85, 0.0, 0.85]
        gap = core * float(rng.uniform(0.20, 0.42))
        base = dv_c + core * float(rng.uniform(-0.22, 0.22))
        for o in offs:
            wob_i = smooth_noise_1d(n, rng, n_waves=(1.0, 5.0))
            dv = base + o * gap + slope * (us - u0) + 0.06 * core * wob_i
            paths.append(_w(us, dv))
    elif style == "diagonal":
        up = rng.random() < 0.5
        a_dv, b_dv = (z.dv_base + 0.25 * core, z.dv_xtop - 0.45 * core)
        if not up:
            a_dv, b_dv = b_dv, a_dv
        dv = np.linspace(a_dv, b_dv, n, dtype=np.float32) + 0.05 * core * wob
        paths.append(_w(us, dv))
    elif style in ("hatch", "cross"):
        k = int(rng.integers(3, 9)) if style == "hatch" else 2
        ang = np.deg2rad(float(rng.uniform(30.0, 65.0)))
        top, bot = z.dv_top - 0.1 * core, z.dv_bottom + 0.1 * core
        hgt = bot - top
        du = hgt / max(0.3, float(np.tan(ang)))
        direction = 1.0 if rng.random() < 0.5 else -1.0
        if style == "cross":
            starts = [(u0, 1.0), (u0, -1.0)]
            du = length
        else:
            starts = [(u0 + (length - du) * (j / max(1, k - 1)), direction) for j in range(k)]
        for s_u, d in starts:
            m = max(8, int(np.hypot(du, hgt) / 1.5))
            uu = np.linspace(s_u, s_u + du, m, dtype=np.float32)
            dvv = np.linspace(bot, top, m, dtype=np.float32) if d > 0 else np.linspace(top, bot, m, dtype=np.float32)
            dvv = dvv + 0.04 * core * smooth_noise_1d(m, rng)
            paths.append(_w(uu, dvv))
    elif style == "block_cross":
        n_l = int(rng.integers(2, min(6, len(lines) - li) + 1)) if len(lines) - li >= 2 else 1
        l_last = lines[li + n_l - 1]
        za, zb = z, l_last.zones
        tl = za.world(np.array([za.u_ink_min]), np.array([za.dv_top]))[0]
        tr = za.world(np.array([za.u_ink_max]), np.array([za.dv_top]))[0]
        bl = zb.world(np.array([zb.u_ink_min]), np.array([zb.dv_bottom]))[0]
        br = zb.world(np.array([zb.u_ink_max]), np.array([zb.dv_bottom]))[0]
        for a, b in ((tl, br), (tr, bl)):
            seg = _densify(np.stack([a, b]), 2.0)
            nrm = np.array([-(b - a)[1], (b - a)[0]], dtype=np.float32)
            nrm /= max(1e-6, float(np.hypot(*nrm)))
            seg = seg + nrm[None, :] * (0.15 * core * smooth_noise_1d(len(seg), rng))[:, None]
            paths.append(seg)
    elif style == "squiggle":
        # Organic hand-drawn wavy cancellation: variable period (phase warp) + amplitude modulation + drift
        amp0 = core * float(rng.uniform(0.16, 0.48))
        per0 = core * float(rng.uniform(0.65, 1.85))
        t = np.linspace(0.0, 1.0, n, dtype=np.float32)
        freq_mod = 1.0 + 0.35 * smooth_noise_1d(n, rng, n_waves=(1.0, 3.5))
        phase = np.cumsum(freq_mod) * (2.0 * np.pi * (length / max(1.0, float(n))) / max(2.0, per0))
        phase += float(rng.uniform(0.0, 2.0 * np.pi))
        amp_env = amp0 * (0.65 + 0.55 * (0.5 + 0.5 * smooth_noise_1d(n, rng, n_waves=(0.8, 3.0))))
        drift = float(np.tan(np.deg2rad(rng.uniform(-4.0, 4.0)))) * (us - u0)
        dv = dv_c + drift + amp_env * np.sin(phase) + 0.08 * core * wob
        paths.append(_w(us, dv))
    elif style == "zigzag":
        # Hand-drawn irregular zigzag: unevenly spaced turning points with varying peak/trough heights
        per0 = core * float(rng.uniform(0.50, 1.25))
        n_turns = max(4, int(round(length / max(2.0, per0 * 0.55))))
        du_steps = rng.uniform(0.55, 1.55, size=n_turns).astype(np.float32)
        u_pts = u0 + length * np.concatenate([[0.0], np.cumsum(du_steps) / float(du_steps.sum())])
        sign = 1.0 if rng.random() < 0.5 else -1.0
        slope = float(np.tan(np.deg2rad(rng.uniform(-3.5, 3.5))))
        dv_pts = []
        for k, uk in enumerate(u_pts):
            amp_k = core * float(rng.uniform(0.24, 0.65))
            dv_pts.append(dv_c + slope * (uk - u0) + sign * amp_k)
            sign = -sign
        ctrl = z.world(u_pts, np.array(dv_pts, dtype=np.float32))
        seg = _densify(ctrl, 1.5)
        nrm = z.ev
        seg = seg + nrm[None, :] * (0.04 * core * smooth_noise_1d(len(seg), rng))[:, None]
        paths.append(seg)
    elif style == "scribble":
        # Organic hand-scribbled cancellation: irregular overlapping loops with varying radii, slant & advance
        passes = int(rng.integers(1, 3))
        for p_idx in range(passes):
            n_loops = max(3, int(round(length / (core * float(rng.uniform(0.45, 0.90))))))
            m = n_loops * 22
            t = np.linspace(0.0, 1.0, m, dtype=np.float32)
            # Non-uniform angular speed + slight reverse-direction option on 2nd pass
            spd = 1.0 + 0.45 * smooth_noise_1d(m, rng, n_waves=(1.5, 5.0))
            th = np.cumsum(spd) * (2.0 * np.pi * n_loops / float(m)) + float(rng.uniform(0.0, 2.0 * np.pi))
            rx = core * float(rng.uniform(0.28, 0.58)) * (0.55 + 0.85 * (0.5 + 0.5 * smooth_noise_1d(m, rng, n_waves=(1.0, 4.0))))
            ry = core * float(rng.uniform(0.32, 0.65)) * (0.55 + 0.85 * (0.5 + 0.5 * smooth_noise_1d(m, rng, n_waves=(1.0, 4.0))))
            slant = float(rng.uniform(-0.35, 0.35))
            t_adv = (1.0 - t) if (p_idx == 1 and rng.random() < 0.7) else t
            u_drift = 0.08 * core * smooth_noise_1d(m, rng, n_waves=(1.0, 3.0))
            uu = u0 + t_adv * length + rx * np.cos(th) + slant * ry * np.sin(th) + u_drift
            dvv = dv_c + ry * np.sin(th) + 0.14 * core * smooth_noise_1d(m, rng, n_waves=(0.8, 3.5))
            paths.append(_w(uu, dvv))
    return [p for p in paths if len(p) >= 2]


def apply_strikethroughs(
    bgr: np.ndarray,
    rng: np.random.Generator,
    *,
    lines: Sequence[TearLine],
    mode: str = "htr",
    styles: Sequence[str] | None = None,
    n_range: tuple[int, int] = (1, 3),
    style_weights: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Composite 1-N varied pen strikethrough events over GT lines.

    Returns `(out_bgr_u8, occlusion_ink_retention_f32, meta)`.
    """
    h, w = bgr.shape[:2]
    ret = np.ones((h, w), dtype=np.float32)
    if not lines:
        return bgr.copy(), ret, {"op": "strikethroughs", "skipped": True}
    wm = dict(style_weights or DEFAULT_STRIKE_WEIGHTS)
    if styles:
        wm = {s: 1.0 for s in styles if s in STRIKE_STYLES}
    if mode == "htr":
        wm = {s: v for s, v in wm.items() if s in LIGHT_STRIKE_STYLES}
    if len(lines) < 2:
        wm.pop("block_cross", None)
    if not wm:
        return bgr.copy(), ret, {"op": "strikethroughs", "skipped": True}
    names = sorted(wm)
    p = np.array([wm[s] for s in names], dtype=np.float64)
    p /= p.sum()

    lo, hi = n_range
    n_ev = int(np.clip(rng.choice([1, 2, 3, 4], p=[0.55, 0.28, 0.12, 0.05]), lo, max(lo, hi)))
    lines_sorted = sorted(lines, key=lambda ln: ln.y_center)
    used: set[int] = set()

    page_ink = _sample_ink_colour(bgr, lines_sorted)
    paper = _paper_colour(bgr, lines_sorted)
    density = np.zeros((h, w), dtype=np.float32)
    events: list[dict] = []
    for _ in range(n_ev):
        style = str(rng.choice(names, p=p))
        free = [i for i in range(len(lines_sorted)) if i not in used]
        if not free:
            break
        li = int(free[int(rng.integers(0, len(free)))])
        paths = _style_paths(style, lines_sorted, li, rng)
        if not paths:
            continue
        used.add(li)
        core = lines_sorted[li].zones.core_height
        heavy = style in ("hatch", "scribble", "zigzag") or (style == "cross" and rng.random() < 0.5)
        if mode == "htr":
            w0 = core * float(rng.uniform(0.04, 0.09))
        elif heavy:
            w0 = core * float(rng.uniform(0.09, 0.24))
        else:
            # Allow occasional broad-nib bold cancellations even on single/double/diagonal strikes
            w0 = core * float(rng.uniform(0.14, 0.24) if rng.random() < 0.22 else rng.uniform(0.05, 0.14))
        w0 = max(0.8, w0)
        r = rng.random()
        if r < 0.80:
            col, ink_kind = page_ink, "same_pen"
        elif r < 0.95:
            col, ink_kind = np.array([30.0, 38.0, 50.0], np.float32) * float(rng.uniform(0.8, 1.3)), "later_hand"
        else:
            col, ink_kind = np.array([55.0, 60.0, 185.0], np.float32), "red"
        absorb = -np.log(np.clip(col / np.maximum(paper, 1.0), 0.03, 1.0)).astype(np.float32)
        ev_dens = np.zeros((h, w), dtype=np.float32)
        for path in paths:
            path = _densify(path, 1.5)
            widths, dens = _pen_profile(len(path), rng, w0)
            res = _draw_stroke(h, w, path, widths, dens)
            if res is None:
                continue
            canvas, (x0, y0, x1, y1) = res
            ev_dens[y0:y1, x0:x1] += canvas
        ev_dens = np.clip(ev_dens, 0.0, 1.6)
        # Beer-Lambert optical overprint in the stroke's own pigment
        att = np.exp(-ev_dens[:, :, None] * absorb[None, None, :])
        bgr = np.clip(bgr.astype(np.float32) * att, 0, 255).astype(np.uint8)
        density = np.maximum(density, ev_dens)
        events.append({"style": style, "line_idx": li, "width_px": round(float(w0), 2), "ink": ink_kind, "n_strokes": len(paths)})

    ret = np.clip(1.0 - 0.85 * np.clip(density, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    return bgr, ret, {"op": "strikethroughs", "mode": mode, "events": events}
