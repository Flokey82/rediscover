"""Phase 5.3e text-aware, physically varied tear morphology for Tier-2 synthetic damage.

Families (see `presets.ALL_TEAR_FAMILIES`):
  Text-aware (never in `mode="htr"`; need GT line geometry):
    - `shave_top` / `shave_bottom`: tear follows the (curved, warped) baseline of the first/last
      line at a sampled glyph height, removing everything above/below. Ascender-only, x-height or
      deep core cuts; full-line or partial (only the logical **start** or **end** of the line is
      shaved and the tear turns back to the leaf edge as a tongue).
    - `split_gap`: tapered horizontal crack through a line's core (sliver lost mid-glyph).
    - `line_start_end`: mostly-vertical tear running through 1-10 consecutive lines, cutting
      mid-glyph inside the first/last few characters of each (RTL-aware logical start/end).
  Leaf-level:
    - `edge_partial`, `corner`, `diagonal`, `vertical_split` (wedge crack, optionally full split),
      `knife_trim` (binding-waste cut), `crumbled_edge` (lacy Genizah loss), `fold_split`
      (tear along a fold crease), `charred_edge`.
  Interior:
    - `wormholes` (blob holes / real hole bank / pothi string holes), `worm_gallery` (tunnels),
      `sewn_repair` (closed slit + medieval stitches; occlusion only, no substrate loss).

In `mode="htr"` every candidate event is *shrink-to-fit* rejection-sampled against the dilated
GT text mask — tears are never carved around text (no text-shaped notches).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Callable, Sequence

import cv2
import numpy as np

from rediscover.core.hangman import char_relative_width
from rediscover.ocr.synthetic.gt_trimmer import LineZones, estimate_line_zones
from rediscover.ocr.synthetic.noise import concat_paths, fbm2d, smooth_noise_1d, tear_path
from rediscover.ocr.synthetic.presets import (
    ALL_TEAR_FAMILIES,
    GLYPH_TEAR_PROFILE,
    TEXT_AWARE_TEAR_FAMILIES,
    TearProfile,
)

_SIDES = ("top", "bottom", "left", "right")


@dataclass
class TearLine:
    """A GT text line in *output* (warped / matted) coordinates with its zone model."""

    polygon: np.ndarray
    baseline: np.ndarray | None
    text: str
    zones: LineZones

    @property
    def y_center(self) -> float:
        return float(np.asarray(self.polygon)[:, 1].mean())


@dataclass
class TearEvent:
    family: str
    mask: np.ndarray  # uint8 (H, W), 255 = substrate removed
    style: str = "torn"  # "torn" (fibrous) | "knife" (crisp) | "none" (overlay only)
    char: np.ndarray | None = None  # float32 charring intensity in [0, 1]
    footprint: np.ndarray | None = None  # bool (H, W) area affected (for htr guard) when != mask
    peel: np.ndarray | None = None  # float32 [0,1]: top ply ripped off, thinned blank lower layer visible
    meta: dict = field(default_factory=dict)


@dataclass
class _Ctx:
    h: int
    w: int
    dmask: np.ndarray  # bool
    dx0: float
    dy0: float
    dx1: float
    dy1: float
    lines: list[TearLine]
    mode: str
    glyph: bool
    crease: np.ndarray | None
    hole_bank: Sequence[np.ndarray] | None
    depth_scale: float
    wormholes_range: tuple[int, int]
    prot: np.ndarray | None

    @property
    def dw(self) -> float:
        return max(8.0, self.dx1 - self.dx0)

    @property
    def dh(self) -> float:
        return max(8.0, self.dy1 - self.dy0)

    @property
    def min_dim(self) -> float:
        return float(min(self.dw, self.dh))

    @property
    def res(self) -> float:
        """Pixel scale factor (1.0 at ~1000 px leaf) for widths of gaps, fibres, rims."""
        return float(max(0.5, self.min_dim / 1000.0))

    @property
    def pad(self) -> float:
        return 6.0 + 0.03 * self.min_dim


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _fill(ctx: _Ctx, poly: np.ndarray) -> np.ndarray:
    m = np.zeros((ctx.h, ctx.w), dtype=np.uint8)
    arr = np.round(np.asarray(poly, dtype=np.float32)).astype(np.int32)
    if arr.ndim == 2 and len(arr) >= 3:
        cv2.fillPoly(m, [arr], 255)
    m[~ctx.dmask] = 0
    return m


def _edge_to_world(ctx: _Ctx, side: str, a: np.ndarray, d: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    d = np.asarray(d, dtype=np.float32)
    if side == "top":
        return np.stack([a, ctx.dy0 + d], axis=1)
    if side == "bottom":
        return np.stack([a, ctx.dy1 - d], axis=1)
    if side == "left":
        return np.stack([ctx.dx0 + d, a], axis=1)
    return np.stack([ctx.dx1 - d, a], axis=1)


def _edge_span(ctx: _Ctx, side: str) -> tuple[float, float]:
    return (ctx.dx0, ctx.dx1) if side in ("top", "bottom") else (ctx.dy0, ctx.dy1)


def _arc_t(path: np.ndarray) -> np.ndarray:
    seg = np.hypot(*np.diff(path, axis=0).T) if len(path) >= 2 else np.zeros(0)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    return (cum / max(1e-6, float(cum[-1]))).astype(np.float32)


def _crack_polygon(center: np.ndarray, gaps: np.ndarray, sep: np.ndarray) -> np.ndarray:
    """Interlocking crack: both lips are the SAME jagged path pulled apart along `sep`."""
    sep = np.asarray(sep, dtype=np.float32).reshape(-1, 2)
    if sep.shape[0] == 1:
        sep = np.repeat(sep, len(center), axis=0)
    half = (np.asarray(gaps, dtype=np.float32) * 0.5)[:, None] * sep
    return concat_paths(center - half, (center + half)[::-1])


def _proportional_slots(text: str, rtl: bool, u0: float, u1: float) -> list[tuple[str, float, float]]:
    raw = re.sub(r"\s+", " ", (text or "").strip())
    if not raw:
        return []
    vis = list(reversed(raw)) if rtl else list(raw)
    weights = [0.70 if ch == " " else char_relative_width(ch) for ch in vis]
    tot = sum(weights) or 1.0
    out: list[tuple[str, float, float]] = []
    acc = 0.0
    span = max(1.0, u1 - u0)
    for ch, wt in zip(vis, weights):
        a = u0 + span * acc / tot
        acc += wt
        out.append((ch, a, u0 + span * acc / tot))
    return out


def _leaf_u_range(ctx: _Ctx, z: LineZones) -> tuple[float, float]:
    corners = np.array(
        [[ctx.dx0, ctx.dy0], [ctx.dx1, ctx.dy0], [ctx.dx1, ctx.dy1], [ctx.dx0, ctx.dy1]], dtype=np.float32
    )
    u, _ = z.rel_uv(corners)
    return float(u.min()) - ctx.pad, float(u.max()) + ctx.pad


def _lines_sorted(ctx: _Ctx) -> list[TearLine]:
    return sorted(ctx.lines, key=lambda ln: ln.y_center)


# ---------------------------------------------------------------------------
# Leaf-level families
# ---------------------------------------------------------------------------


def _fam_edge_partial(ctx: _Ctx, rng: np.random.Generator, scale: float) -> TearEvent | None:
    side = str(rng.choice(_SIDES))
    a_lo, a_hi = _edge_span(ctx, side)
    span_len = a_hi - a_lo
    across = ctx.dh if side in ("top", "bottom") else ctx.dw
    if ctx.glyph:
        depth = float(rng.uniform(0.25, 0.60)) * across * scale
        p_full = 0.70
    else:
        depth = float(rng.uniform(0.02, 0.10)) * ctx.min_dim * scale * ctx.depth_scale
        p_full = 0.15
    full = bool(rng.random() < p_full)
    if full:
        a0, a1, taper = a_lo - ctx.pad, a_hi + ctx.pad, 0.0
    else:
        cov = float(rng.uniform(0.15, 0.85))
        a0 = a_lo + float(rng.uniform(0.0, 1.0 - cov)) * span_len
        a1 = a0 + cov * span_len
        taper = float(rng.uniform(0.15, 0.40))
    loc = tear_path(
        (a0, 0.0),
        (a1, 0.0),
        rng,
        meander_px=depth * float(rng.uniform(0.15, 0.50)),
        rough_px=depth * float(rng.uniform(0.06, 0.20)),
        teeth_px=(0.3 * ctx.res, 2.0 * ctx.res),
        pin_ends=not full,
    )
    t = np.clip((loc[:, 0] - a0) / max(1e-6, a1 - a0), 0.0, 1.0)
    if taper > 0.0:
        e = np.clip(np.minimum(t, 1.0 - t) / taper, 0.0, 1.0)
        env = e * e * (3.0 - 2.0 * e)
    else:
        env = np.ones_like(t)
    dd = env * (depth + loc[:, 1])
    pts = _edge_to_world(ctx, side, loc[:, 0], np.maximum(dd, -ctx.pad))
    closure = _edge_to_world(ctx, side, np.array([a1, a0]), np.array([-ctx.pad, -ctx.pad]))
    mask = _fill(ctx, np.vstack([pts, closure]))
    return TearEvent("edge_partial", mask, meta={"side": side, "full": full, "depth_px": round(depth, 1)})


def _fam_corner(ctx: _Ctx, rng: np.random.Generator, scale: float) -> TearEvent | None:
    ci = int(rng.integers(0, 4))
    cx = ctx.dx0 if ci in (0, 3) else ctx.dx1
    cy = ctx.dy0 if ci in (0, 1) else ctx.dy1
    sx = 1.0 if ci in (0, 3) else -1.0
    sy = 1.0 if ci in (0, 1) else -1.0
    if ctx.glyph:
        l1 = float(rng.uniform(0.30, 0.70)) * ctx.dw * scale
        l2 = float(rng.uniform(0.30, 0.70)) * ctx.dh * scale
    else:
        l1 = float(rng.uniform(0.06, 0.32)) * ctx.min_dim * scale * ctx.depth_scale
        l2 = l1 * float(rng.uniform(0.5, 1.8))
    a = np.array([cx + sx * l1, cy], dtype=np.float32)
    b = np.array([cx, cy + sy * l2], dtype=np.float32)
    chord = float(np.hypot(*(b - a)))
    path = tear_path(a, b, rng, meander_px=chord * float(rng.uniform(0.03, 0.10)), rough_px=chord * 0.02,
                     teeth_px=(0.3 * ctx.res, 1.8 * ctx.res))
    # Convex (rounded dog-ear loss) or concave bulge
    t = _arc_t(path)
    tdir = (b - a) / max(1e-6, chord)
    nrm = np.array([-tdir[1], tdir[0]], dtype=np.float32)
    # Orient normal toward the corner
    if float(np.dot(np.array([cx, cy]) - 0.5 * (a + b), nrm)) < 0:
        nrm = -nrm
    bulge = float(rng.uniform(-0.22, 0.18)) * chord
    path = path + nrm[None, :] * (bulge * np.sin(np.pi * t))[:, None]
    p = ctx.pad
    poly = np.vstack([[cx + sx * l1, cy - sy * p], path, [cx - sx * p, cy + sy * l2], [cx - sx * p, cy - sy * p]])
    return TearEvent("corner", _fill(ctx, poly), meta={"corner": ci, "legs_px": [round(l1, 1), round(l2, 1)]})


def _fam_diagonal(ctx: _Ctx, rng: np.random.Generator, scale: float) -> TearEvent | None:
    orient = "tb" if rng.random() < 0.5 else "lr"
    remove_lo = bool(rng.random() < 0.5)  # remove left (tb) / top (lr) side
    f = float(rng.uniform(0.20, 0.50) if ctx.glyph else rng.uniform(0.08, 0.38)) * min(1.0, scale)
    theta = np.deg2rad(float(rng.uniform(15.0, 60.0))) * (1.0 if rng.random() < 0.5 else -1.0)
    p = ctx.pad
    if orient == "tb":
        off = float(np.tan(theta)) * ctx.dh
        x_mid = ctx.dx0 + f * ctx.dw if remove_lo else ctx.dx1 - f * ctx.dw
        x_top = float(np.clip(x_mid - 0.5 * off, ctx.dx0 + 0.02 * ctx.dw, ctx.dx1 - 0.02 * ctx.dw))
        x_bot = float(np.clip(x_mid + 0.5 * off, ctx.dx0 + 0.02 * ctx.dw, ctx.dx1 - 0.02 * ctx.dw))
        a, b = np.array([x_top, ctx.dy0 - p]), np.array([x_bot, ctx.dy1 + p])
        xo = ctx.dx0 - p if remove_lo else ctx.dx1 + p
        closure = np.array([[xo, ctx.dy1 + p], [xo, ctx.dy0 - p]])
    else:
        off = float(np.tan(theta)) * ctx.dw
        y_mid = ctx.dy0 + f * ctx.dh if remove_lo else ctx.dy1 - f * ctx.dh
        y_l = float(np.clip(y_mid - 0.5 * off, ctx.dy0 + 0.02 * ctx.dh, ctx.dy1 - 0.02 * ctx.dh))
        y_r = float(np.clip(y_mid + 0.5 * off, ctx.dy0 + 0.02 * ctx.dh, ctx.dy1 - 0.02 * ctx.dh))
        a, b = np.array([ctx.dx0 - p, y_l]), np.array([ctx.dx1 + p, y_r])
        yo = ctx.dy0 - p if remove_lo else ctx.dy1 + p
        closure = np.array([[ctx.dx1 + p, yo], [ctx.dx0 - p, yo]])
    chord = float(np.hypot(*(b - a)))
    path = tear_path(a, b, rng, meander_px=chord * float(rng.uniform(0.01, 0.05)), rough_px=chord * 0.008,
                     teeth_px=(0.3 * ctx.res, 2.0 * ctx.res))
    return TearEvent("diagonal", _fill(ctx, np.vstack([path, closure])),
                     meta={"orient": orient, "angle_deg": round(float(np.rad2deg(theta)), 1), "frac": round(f, 3)})


def _fam_vertical_split(ctx: _Ctx, rng: np.random.Generator, scale: float) -> TearEvent | None:
    orient = "v" if rng.random() < 0.75 else "h"
    from_lo = bool(rng.random() < 0.5)  # from top (v) / left (h)
    if ctx.glyph:
        pos_f = float(rng.uniform(0.30, 0.70))
        lf = float(rng.uniform(0.5, 1.0))
        gap0 = float(rng.uniform(0.08, 0.18)) * (ctx.dw if orient == "v" else ctx.dh) * scale
    else:
        pos_f = float(rng.uniform(0.15, 0.85))
        lf = 1.0 if rng.random() < 0.25 else float(rng.uniform(0.20, 0.85))
        gap0 = float(rng.uniform(3.0, 14.0)) * ctx.res * scale
        lf = min(1.0, lf * scale) if scale < 1.0 else lf
    full = lf >= 0.999
    p = ctx.pad
    if orient == "v":
        x0 = ctx.dx0 + pos_f * ctx.dw
        length = (ctx.dh + 2 * p) if full else lf * ctx.dh
        drift = float(np.tan(np.deg2rad(rng.uniform(-12.0, 12.0)))) * length
        y_s = ctx.dy0 - p if from_lo else ctx.dy1 + p
        y_e = (ctx.dy1 + p if from_lo else ctx.dy0 - p) if full else (y_s + length if from_lo else y_s - length)
        a, b = np.array([x0, y_s]), np.array([x0 + drift, y_e])
        sep = np.array([1.0, 0.0], dtype=np.float32)
    else:
        y0 = ctx.dy0 + pos_f * ctx.dh
        length = (ctx.dw + 2 * p) if full else lf * ctx.dw
        drift = float(np.tan(np.deg2rad(rng.uniform(-12.0, 12.0)))) * length
        x_s = ctx.dx0 - p if from_lo else ctx.dx1 + p
        x_e = (ctx.dx1 + p if from_lo else ctx.dx0 - p) if full else (x_s + length if from_lo else x_s - length)
        a, b = np.array([x_s, y0]), np.array([x_e, y0 + drift])
        sep = np.array([0.0, 1.0], dtype=np.float32)
    center = tear_path(a, b, rng, meander_px=length * float(rng.uniform(0.01, 0.04)), rough_px=length * 0.006,
                       teeth_px=(0.3 * ctx.res, 1.5 * ctx.res), pin_ends=False)
    t = _arc_t(center)
    if full:
        gaps = gap0 * (0.55 + 0.45 * (0.5 + 0.5 * smooth_noise_1d(len(center), rng)))
    else:
        gaps = gap0 * np.power(np.clip(1.0 - t, 0.0, 1.0), float(rng.uniform(0.6, 1.4)))
    poly = _crack_polygon(center, gaps, sep)
    return TearEvent("vertical_split", _fill(ctx, poly),
                     meta={"orient": orient, "full": full, "len_frac": round(lf, 3), "gap_px": round(gap0, 1)})


def _text_bbox(ctx: _Ctx) -> tuple[float, float, float, float] | None:
    if not ctx.lines:
        return None
    pts = np.vstack([np.asarray(ln.polygon, dtype=np.float32) for ln in ctx.lines])
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def _fam_knife_trim(ctx: _Ctx, rng: np.random.Generator, scale: float) -> TearEvent | None:
    side = str(rng.choice(_SIDES))
    tb = _text_bbox(ctx)
    if tb is not None and ctx.mode != "htr" and rng.random() < 0.7:
        tx0, ty0, tx1, ty1 = tb
        f = float(rng.uniform(0.0, 0.12))
        depth = {
            "left": tx0 - ctx.dx0 + f * (tx1 - tx0),
            "right": ctx.dx1 - tx1 + f * (tx1 - tx0),
            "top": ty0 - ctx.dy0 + f * (ty1 - ty0),
            "bottom": ctx.dy1 - ty1 + f * (ty1 - ty0),
        }[side]
    else:
        depth = float(rng.uniform(0.03, 0.15)) * ctx.min_dim * scale * ctx.depth_scale
    depth = max(2.0, depth)
    a_lo, a_hi = _edge_span(ctx, side)
    tilt = float(np.tan(np.deg2rad(rng.uniform(-4.0, 4.0)))) * (a_hi - a_lo)
    d0 = max(1.0, depth - 0.5 * tilt)
    d1 = max(1.0, depth + 0.5 * tilt)
    p = ctx.pad
    ends = _edge_to_world(ctx, side, np.array([a_lo - p, a_hi + p]), np.array([d0, d1]))
    path = tear_path(ends[0], ends[1], rng, straightness=float(rng.uniform(0.93, 0.99)), teeth_px=(0.1, 0.4))
    closure = _edge_to_world(ctx, side, np.array([a_hi + p, a_lo - p]), np.array([-p, -p]))
    return TearEvent("knife_trim", _fill(ctx, np.vstack([path, closure])), style="knife",
                     meta={"side": side, "depth_px": round(depth, 1)})


def _edge_distance_fields(ctx: _Ctx, side: str) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0 : ctx.h, 0 : ctx.w].astype(np.float32)
    if side == "top":
        return yy - ctx.dy0, xx
    if side == "bottom":
        return ctx.dy1 - yy, xx
    if side == "left":
        return xx - ctx.dx0, yy
    return ctx.dx1 - xx, yy


def _fam_crumbled_edge(ctx: _Ctx, rng: np.random.Generator, scale: float) -> TearEvent | None:
    side = str(rng.choice(_SIDES))
    across = ctx.dh if side in ("top", "bottom") else ctx.dw
    band = (float(rng.uniform(0.25, 0.50)) * across if ctx.glyph
            else float(rng.uniform(0.04, 0.12)) * ctx.min_dim * ctx.depth_scale) * scale
    band = max(3.0, band)
    d, a = _edge_distance_fields(ctx, side)
    a_lo, a_hi = _edge_span(ctx, side)
    span_len = a_hi - a_lo
    cov = float(rng.uniform(0.3, 1.0))
    c = a_lo + float(rng.uniform(0.5 * cov, 1.0 - 0.5 * cov)) * span_len
    env = np.clip(1.0 - (np.abs(a - c) - 0.5 * cov * span_len) / max(1.0, 0.10 * span_len), 0.0, 1.0)
    grid = int(np.clip(max(ctx.h, ctx.w) / max(4.0, band * 0.45), 6, 140))
    n = fbm2d(ctx.h, ctx.w, rng, base_grid=grid, octaves=4)
    # fbm values cluster near 0.5 -> contrast-stretch so the lace / island structure actually appears
    n = np.clip((n - float(n.mean())) / max(1e-4, 3.0 * float(n.std())) + 0.5, 0.0, 1.0)
    f = np.clip(1.0 - d / band, 0.0, 1.0) * env
    score = f * 1.10 + (n - 0.5) * 1.35
    loss = ((score > 0.55) & (d < band * 1.1) & (env > 0.0)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    loss = cv2.morphologyEx(loss, cv2.MORPH_OPEN, k)
    loss[~ctx.dmask] = 0
    return TearEvent("crumbled_edge", loss, meta={"side": side, "band_px": round(band, 1), "coverage": round(cov, 2)})


def _fam_charred_edge(ctx: _Ctx, rng: np.random.Generator, scale: float) -> TearEvent | None:
    side = str(rng.choice(_SIDES))
    a_lo, a_hi = _edge_span(ctx, side)
    p = ctx.pad
    depth = float(rng.uniform(0.004, 0.02)) * ctx.min_dim * scale
    loc = tear_path((a_lo - p, 0.0), (a_hi + p, 0.0), rng, meander_px=depth * 0.8, rough_px=depth * 0.4,
                    teeth_px=(0.5 * ctx.res, 2.5 * ctx.res), pin_ends=False)
    pts = _edge_to_world(ctx, side, loc[:, 0], np.maximum(depth + loc[:, 1], -p))
    closure = _edge_to_world(ctx, side, np.array([a_hi + p, a_lo - p]), np.array([-p, -p]))
    mask = _fill(ctx, np.vstack([pts, closure]))
    band = max(3.0, float(rng.uniform(0.03, 0.09)) * ctx.min_dim * scale)
    paper = ((mask == 0) & ctx.dmask).astype(np.uint8)
    # Distance to the REAL leaf contour (irregular fragments!) + burnt cut, gated to the burnt side
    dist = cv2.distanceTransform(paper, cv2.DIST_L2, 3)
    d_edge, _ = _edge_distance_fields(ctx, side)
    side_gate = np.clip(1.0 - (d_edge - 2.0 * band) / max(1.0, 2.0 * band), 0.0, 1.0)
    nf = fbm2d(ctx.h, ctx.w, rng, base_grid=max(8, int(ctx.min_dim / 40)), octaves=4)
    nf = np.clip((nf - float(nf.mean())) / max(1e-4, 3.0 * float(nf.std())) + 0.5, 0.0, 1.0)
    front = band * (0.45 + 1.1 * nf)
    # Broad fully-carbonised zone at the edge, then a brittle brown scorch gradient
    char = np.power(np.clip((1.0 - dist / np.maximum(1.0, front)) * 1.3, 0.0, 1.0), 1.2).astype(np.float32)
    char *= side_gate.astype(np.float32)
    char *= paper.astype(np.float32)
    foot = (mask > 0) | (char > 0.05)
    return TearEvent("charred_edge", mask, char=char, footprint=foot, meta={"side": side, "band_px": round(band, 1)})


def _fam_fold_split(ctx: _Ctx, rng: np.random.Generator, scale: float) -> TearEvent | None:
    if ctx.crease is None or float(ctx.crease.max()) < 0.2:
        return None
    ridge = ((ctx.crease > 0.6 * float(ctx.crease.max())) & ctx.dmask).astype(np.uint8)
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(ridge, connectivity=8)
    cands = [i for i in range(1, n_lab) if stats[i, cv2.CC_STAT_AREA] >= max(20.0, 0.15 * ctx.min_dim)]
    if not cands:
        return None
    comp = int(cands[int(rng.integers(0, len(cands)))])
    ys, xs = np.where(lab == comp)
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    c = pts.mean(axis=0)
    cov_m = np.cov((pts - c).T)
    evals, evecs = np.linalg.eigh(cov_m)
    e = evecs[:, int(np.argmax(evals))].astype(np.float32)
    tt = (pts - c) @ e
    t_min, t_max = float(tt.min()), float(tt.max())
    span = max(4.0, t_max - t_min)
    cov = float(rng.uniform(0.2, 0.7)) * min(1.0, scale)
    from_edge = bool(rng.random() < 0.6)
    if from_edge:
        if rng.random() < 0.5:
            t0, t1 = t_min - ctx.pad, t_min + cov * span
        else:
            t0, t1 = t_max + ctx.pad, t_max - cov * span
    else:
        t0 = t_min + float(rng.uniform(0.0, 1.0 - cov)) * span
        t1 = t0 + cov * span
    a, b = c + t0 * e, c + t1 * e
    length = float(np.hypot(*(b - a)))
    center = tear_path(a, b, rng, meander_px=length * float(rng.uniform(0.003, 0.012)), rough_px=length * 0.004,
                       teeth_px=(0.3 * ctx.res, 1.2 * ctx.res))
    t = _arc_t(center)
    g0 = float(rng.uniform(2.0, 8.0)) * ctx.res * scale
    gaps = g0 * (np.power(1.0 - t, 0.8) if from_edge else np.sqrt(np.clip(np.sin(np.pi * t), 0.0, 1.0)))
    sep = np.array([-e[1], e[0]], dtype=np.float32)
    return TearEvent("fold_split", _fill(ctx, _crack_polygon(center, gaps, sep)),
                     meta={"from_edge": from_edge, "len_px": round(length, 1), "gap_px": round(g0, 1)})


# ---------------------------------------------------------------------------
# Interior families
# ---------------------------------------------------------------------------


def _fam_ply_peel(ctx: _Ctx, rng: np.random.Generator, scale: float) -> TearEvent | None:
    """Stepped / skinned tear: the ink-bearing TOP ply is ripped away, leaving the blank, thinned,
    slightly translucent lower ply visible.

    - `stepped_tear` (65%): a real tear (edge / corner / diagonal) whose hole is bordered by a
      variable-width margin (0 .. ~70 px) of peeled lower ply between the hole and intact paper.
    - `surface_peel` (35%): an irregular skinned patch (no hole), interior or edge-anchored.
    Substrate survives in the peel zone (survival_mask = 255) but its ink is gone (ink_retention ~0).
    """
    variant = "stepped_tear" if rng.random() < 0.72 else "surface_peel"
    hole = np.zeros((ctx.h, ctx.w), dtype=bool)
    if variant == "stepped_tear":
        if ctx.mode != "htr" and ctx.lines and rng.random() < 0.45:
            base_fn = [_fam_shave_top, _fam_shave_bottom, _fam_line_start_end][int(rng.integers(0, 3))]
        else:
            base_fn = [_fam_edge_partial, _fam_corner, _fam_diagonal][int(rng.choice(3, p=[0.50, 0.35, 0.15]))]
        base = base_fn(ctx, rng, scale * float(rng.uniform(0.6, 1.0)))
        if base is None or int(base.mask.max()) == 0:
            return None
        hole = base.mask > 0
        m0 = (float(rng.uniform(0.07, 0.22)) * ctx.min_dim if ctx.glyph else float(rng.uniform(6.0, 44.0)) * ctx.res) * max(0.35, scale)
        dist = cv2.distanceTransform((~hole).astype(np.uint8), cv2.DIST_L2, 3)
        grid = int(np.clip(ctx.min_dim / max(6.0, 1.6 * m0), 5, 96))
        nf = fbm2d(ctx.h, ctx.w, rng, base_grid=grid, octaves=4)
        nf = np.clip((nf - float(nf.mean())) / max(1e-4, 3.0 * float(nf.std())) + 0.5, 0.0, 1.0)
        # Fine jagged fibre teeth on the inner peel lip too
        fine = fbm2d(ctx.h, ctx.w, rng, base_grid=min(140, grid * 3), octaves=2) - 0.5
        width = m0 * (0.08 + 1.80 * nf + 0.30 * fine)  # margin pinches and widens organically along the tear
        peel = (dist > 0) & (dist < width) & ctx.dmask
        meta = {"variant": variant, "base": base.family, "margin_px": round(m0, 1)}
    else:
        r = (float(rng.uniform(0.15, 0.35)) if ctx.glyph else float(rng.uniform(0.03, 0.11))) * ctx.min_dim * scale
        r = max(3.0, r)
        if rng.random() < 0.45:  # anchored on a leaf edge (skinned where handled/glued)
            side = str(rng.choice(_SIDES))
            a_lo, a_hi = _edge_span(ctx, side)
            c = _edge_to_world(ctx, side, np.array([a_lo + float(rng.uniform(0.15, 0.85)) * (a_hi - a_lo)]), np.array([0.3 * r]))[0]
        else:
            c = np.array([float(rng.uniform(ctx.dx0 + 0.1 * ctx.dw, ctx.dx1 - 0.1 * ctx.dw)),
                          float(rng.uniform(ctx.dy0 + 0.1 * ctx.dh, ctx.dy1 - 0.1 * ctx.dh))], dtype=np.float32)
        yy, xx = np.mgrid[0 : ctx.h, 0 : ctx.w].astype(np.float32)
        ang = float(rng.uniform(0, np.pi))
        ca, sa = np.cos(ang), np.sin(ang)
        ax = r * float(rng.uniform(1.1, 2.5))
        xr = ((xx - c[0]) * ca + (yy - c[1]) * sa) / ax
        yr = (-(xx - c[0]) * sa + (yy - c[1]) * ca) / r
        nf = fbm2d(ctx.h, ctx.w, rng, base_grid=int(np.clip(ctx.min_dim / max(4.0, 0.45 * r), 5, 96)), octaves=4)
        peel = (np.sqrt(xr * xr + yr * yr) < 0.95 + 1.05 * (nf - 0.5)) & ctx.dmask
        meta = {"variant": variant, "r_px": round(r, 1)}
    if not peel.any():
        return None
    peel_f = cv2.GaussianBlur(peel.astype(np.float32), (3, 3), sigmaX=0.6)
    peel_f[hole] = 0.0
    meta["peel_frac"] = round(float(peel.mean()), 4)
    return TearEvent(
        "ply_peel",
        hole.astype(np.uint8) * 255,
        style="torn" if hole.any() else "none",
        footprint=hole | peel,
        peel=peel_f,
        meta=meta,
    )


def render_ply_peel(
    out_f: np.ndarray,
    ret: np.ndarray,
    peel: np.ndarray,
    bgr_orig: np.ndarray,
    mat_bgr: np.ndarray,
    cut: np.ndarray,
    rng: np.random.Generator,
    *,
    res: float,
    doc_mask: np.ndarray | None = None,
    protect: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render the thinned blank lower ply: warm paler fibrous inner paper, feathered translucency
    near the outer torn edge, stepped top-ply shadow & bright torn lip, ink stripped away."""
    h, w = ret.shape
    p = np.clip(peel, 0.0, 1.0).astype(np.float32)
    p[cut > 0] = 0.0
    if protect is not None:
        p[protect] = 0.0
    if float(p.max()) < 0.01:
        return out_f, ret
    mat = mat_bgr if mat_bgr.shape[:2] == (h, w) else cv2.resize(mat_bgr, (w, h), interpolation=cv2.INTER_LINEAR)

    # Sample clean interior paper tone (avoiding ink strokes AND dark scan borders/shadows!)
    if doc_mask is not None and doc_mask.shape == (h, w):
        ek = max(5, int(round(16 * res)) | 1)
        inner_doc = cv2.erode((doc_mask > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ek, ek))) > 0
        sample_mask = inner_doc & (cut == 0)
        if not np.any(sample_mask):
            sample_mask = (doc_mask > 0) & (cut == 0)
    else:
        sample_mask = cut == 0
    pix = bgr_orig[sample_mask].reshape(-1, 3).astype(np.float32) if np.any(sample_mask) else bgr_orig.reshape(-1, 3).astype(np.float32)
    paper_tone = np.percentile(pix, 76, axis=0).astype(np.float32)

    # Local ink-free substrate (replace dark border/ink pixels with paper_tone before smoothing)
    lum = bgr_orig.astype(np.float32) @ np.array([0.114, 0.587, 0.299], dtype=np.float32)
    p_lum = float(paper_tone @ np.array([0.114, 0.587, 0.299], dtype=np.float32))
    clean_src = np.where((lum < p_lum * 0.72)[:, :, None], paper_tone[None, None, :], bgr_orig.astype(np.float32))
    sc = min(1.0, 360.0 / float(max(h, w)))
    sm = cv2.resize(clean_src, (max(8, int(w * sc)), max(8, int(h * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else clean_src
    sm = cv2.GaussianBlur(sm, (0, 0), sigmaX=max(2.0, min(sm.shape[:2]) * 0.03))
    sub_local = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    sub = 0.55 * sub_local + 0.45 * paper_tone[None, None, :]

    # Exposed inner ply: slightly brighter, slightly warmer/desaturated raw rag/parchment pulp
    gray_sub = np.mean(sub, axis=2, keepdims=True)
    desat = 0.72 * sub + 0.28 * gray_sub
    lift_col = np.clip(desat + np.array([12.0, 15.0, 18.0], dtype=np.float32)[None, None, :], 0.0, 246.0)
    aniso = (1.0, 3.2) if rng.random() < 0.5 else (3.2, 1.0)
    coarse_f = fbm2d(h, w, rng, base_grid=max(8, int(min(h, w) / 28)), octaves=3, anisotropy=aniso) - 0.5
    fine_f = fbm2d(h, w, rng, base_grid=max(24, int(min(h, w) / 8)), octaves=2, anisotropy=aniso) - 0.5
    lower = np.clip(lift_col * (1.0 + 0.09 * coarse_f[:, :, None] + 0.07 * fine_f[:, :, None]), 0.0, 250.0)

    # Feathered translucency: thinned lower layer lets the mat peek through slightly, strongest right at the hole lip
    if int(cut.max()) > 0:
        d_hole = cv2.distanceTransform((cut == 0).astype(np.uint8), cv2.DIST_L2, 3)
        feather = np.exp(-d_hole / max(2.0, float(rng.uniform(4.0, 12.0)) * res)).astype(np.float32)
        t_map = float(rng.uniform(0.02, 0.06)) + float(rng.uniform(0.10, 0.24)) * feather
    else:
        t_map = np.full((h, w), float(rng.uniform(0.02, 0.05)), dtype=np.float32)
    lower = lower * (1.0 - t_map[:, :, None]) + mat.astype(np.float32) * t_map[:, :, None]

    # Rare tiny islands of intact top ply / fibrous ink flecks left behind on the peeled surface
    speck_n = fbm2d(h, w, rng, base_grid=max(20, int(min(h, w) / 10)), octaves=2)
    specks = (speck_n > 0.83).astype(np.float32) * float(rng.uniform(0.12, 0.35))
    peel_px = lower * (1.0 - specks[:, :, None]) + out_f * specks[:, :, None]
    out = out_f * (1.0 - p[:, :, None]) + peel_px * p[:, :, None]

    # Stepped edge: intact top ply casts a subtle shadow onto the recessed lower ply + fibrous torn lip
    top = ((p < 0.08) & (cut == 0)).astype(np.float32)
    ang = float(rng.uniform(0.0, 2 * np.pi))
    off = float(rng.uniform(1.0, 2.2)) * res
    m_sh = np.array([[1.0, 0.0, np.cos(ang) * off], [0.0, 1.0, np.sin(ang) * off]], dtype=np.float32)
    sh = cv2.GaussianBlur(cv2.warpAffine(top, m_sh, (w, h), borderMode=cv2.BORDER_REPLICATE), (0, 0), sigmaX=max(0.6, 0.9 * res))
    out = out * (1.0 - float(rng.uniform(0.10, 0.22)) * (sh * p)[:, :, None])
    lip = ((cv2.dilate((p > 0.45).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (top > 0)).astype(np.float32)
    lip *= 0.5 + 0.8 * (0.5 + fine_f)
    if protect is not None:
        lip[protect] = 0.0
    out = out + (248.0 - out) * np.clip(0.22 * lip, 0.0, 0.45)[:, :, None]
    ret = ret * (1.0 - p * (1.0 - specks))
    return out, ret


def _fam_wormholes(ctx: _Ctx, rng: np.random.Generator, scale: float) -> TearEvent | None:
    from rediscover.ocr.synthetic.operators_structural import _sample_irregular_blob

    lo, hi = ctx.wormholes_range
    if ctx.glyph:
        target = int(rng.integers(1, 3))
    else:
        target = int(rng.integers(max(1, lo), max(1, hi) + 1))
    cut = np.zeros((ctx.h, ctx.w), dtype=np.uint8)
    placed = 0
    for _ in range(target):
        for _attempt in range(20):
            cx = float(rng.uniform(ctx.dx0 + 0.06 * ctx.dw, ctx.dx1 - 0.06 * ctx.dw))
            cy = float(rng.uniform(ctx.dy0 + 0.06 * ctx.dh, ctx.dy1 - 0.06 * ctx.dh))
            if ctx.glyph:
                rx = max(2.0, float(rng.uniform(0.10, 0.25)) * ctx.min_dim * scale)
            else:
                rx = max(3.0, float(rng.uniform(0.006, 0.024)) * ctx.min_dim * scale)
            ry = max(2.0, rx * float(rng.uniform(0.55, 1.45)))
            cand = _sample_irregular_blob(ctx.h, ctx.w, cx, cy, rx, ry, rng, hole_bank=ctx.hole_bank)
            if bool(np.any((cand > 0) & (~ctx.dmask))):
                continue
            if ctx.prot is not None and bool(np.any((cand > 0) & ctx.prot)):
                continue
            cut = np.maximum(cut, cand)
            placed += 1
            break
    if placed == 0:
        return None
    return TearEvent("wormholes", cut, meta={"placed": placed})


def _fam_worm_gallery(ctx: _Ctx, rng: np.random.Generator, scale: float) -> TearEvent | None:
    cut = np.zeros((ctx.h, ctx.w), dtype=np.uint8)
    n_gal = int(rng.integers(1, 4))
    grooves = 0
    for _ in range(n_gal):
        r = float(rng.uniform(1.2, 3.5)) * max(0.6, ctx.res) * max(0.6, scale)
        steps = int(rng.integers(10, 46) * max(0.4, scale))
        x = float(rng.uniform(ctx.dx0 + 0.06 * ctx.dw, ctx.dx1 - 0.06 * ctx.dw))
        y = float(rng.uniform(ctx.dy0 + 0.06 * ctx.dh, ctx.dy1 - 0.06 * ctx.dh))
        ang = float(rng.uniform(0.0, 2 * np.pi))
        turn = 0.0
        pts = [(x, y)]
        for _s in range(max(3, steps)):
            turn = 0.7 * turn + float(rng.normal(0.0, 0.35))
            ang += turn
            stp = r * float(rng.uniform(1.0, 1.8))
            x += np.cos(ang) * stp
            y += np.sin(ang) * stp
            pts.append((x, y))
        arr = np.round(np.array(pts, dtype=np.float32)).astype(np.int32)
        if rng.random() < 0.3:
            # Tunnel groove: dense overlapping beads with varying radius (eaten channel, not a pen stroke)
            r_prof = r * (0.75 + 0.35 * smooth_noise_1d(len(arr), rng, n_waves=(1.0, 4.0)))
            for (px_, py_), rr in zip(arr[: max(3, int(len(arr) * 0.6))], r_prof):
                cv2.circle(cut, (int(px_), int(py_)), max(1, int(round(rr))), 255, -1)
            grooves += 1
        else:
            k = 0
            while k < len(arr):
                cv2.circle(cut, (int(arr[k][0]), int(arr[k][1])), max(1, int(round(r * rng.uniform(0.7, 1.3)))), 255, -1)
                k += int(rng.integers(1, 4))
    cut[~ctx.dmask] = 0
    if int(cut.max()) == 0:
        return None
    return TearEvent("worm_gallery", cut, meta={"galleries": n_gal, "grooves": grooves})


def _fam_sewn_repair(ctx: _Ctx, rng: np.random.Generator, scale: float) -> TearEvent | None:
    """Medieval sewn parchment repair: a closed slit crossed by thread stitches (no substrate loss)."""
    length = float(rng.uniform(0.06, 0.25)) * ctx.min_dim * scale
    side = str(rng.choice(_SIDES))
    a_lo, a_hi = _edge_span(ctx, side)
    a0 = a_lo + float(rng.uniform(0.15, 0.85)) * (a_hi - a_lo)
    ang = np.deg2rad(float(rng.uniform(-25.0, 25.0)))
    start = _edge_to_world(ctx, side, np.array([a0]), np.array([-1.0]))[0]
    inward = {"top": (0.0, 1.0), "bottom": (0.0, -1.0), "left": (1.0, 0.0), "right": (-1.0, 0.0)}[side]
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float32)
    dvec = rot @ np.array(inward, dtype=np.float32)
    end = start + dvec * length
    slit = tear_path(start, end, rng, meander_px=length * 0.03, rough_px=length * 0.01, teeth_px=(0.2, 0.8))
    t = _arc_t(slit)
    step = float(rng.uniform(6.0, 14.0)) * ctx.res
    n_st = max(2, int(length / max(2.0, step)))
    half = float(rng.uniform(3.0, 7.0)) * ctx.res
    nrm = np.array([-dvec[1], dvec[0]], dtype=np.float32)
    stitches = []
    for k in range(n_st):
        tk = (k + 0.5) / n_st
        i = int(np.clip(np.searchsorted(t, tk), 0, len(slit) - 1))
        p = slit[i]
        skew = float(rng.uniform(-0.35, 0.35))
        d = nrm + skew * dvec
        d = d / max(1e-6, float(np.hypot(*d)))
        stitches.append((p - d * half, p + d * half))
    thick = max(1, int(round(1.4 * ctx.res)))
    foot = np.zeros((ctx.h, ctx.w), dtype=np.uint8)
    cv2.polylines(foot, [np.round(slit).astype(np.int32)], False, 255, thickness=thick + 2)
    for p0, p1 in stitches:
        cv2.line(foot, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), 255, thick + 2)
    footprint = (foot > 0) & ctx.dmask
    thread = (220, 228, 232) if rng.random() < 0.6 else (70, 92, 120)
    return TearEvent(
        "sewn_repair",
        np.zeros((ctx.h, ctx.w), dtype=np.uint8),
        style="none",
        footprint=footprint,
        meta={"slit": slit, "stitches": stitches, "thick": thick, "thread_bgr": thread, "n_stitches": n_st},
    )


# ---------------------------------------------------------------------------
# Text-aware families (htr_trim / partial_glyph only)
# ---------------------------------------------------------------------------


def _visual_side(rtl: bool, logical: str) -> str:
    if logical == "start":
        return "right" if rtl else "left"
    return "left" if rtl else "right"


def _shave(ctx: _Ctx, rng: np.random.Generator, scale: float, which: str) -> TearEvent | None:
    lines = _lines_sorted(ctx)
    if not lines:
        return None
    # Only shave lines in the outer ~45% of the leaf so a single tear never wipes most of the page
    lim = 0.45 * max(1.0, min(1.0, scale)) * ctx.dh
    if which == "top":
        cands = [i for i, ln in enumerate(lines) if ln.y_center - ctx.dy0 <= lim]
        if not cands:
            return None
        idx = cands[0] if (rng.random() < 0.7 or len(cands) < 2) else cands[int(rng.integers(1, min(3, len(cands))))]
    else:
        cands = [i for i, ln in enumerate(lines) if ctx.dy1 - ln.y_center <= lim][::-1]
        if not cands:
            return None
        idx = cands[0] if (rng.random() < 0.7 or len(cands) < 2) else cands[int(rng.integers(1, min(3, len(cands))))]
    ln = lines[idx]
    z = ln.zones
    full_h = z.full_height
    if which == "top":
        qx = (z.dv_xtop - z.dv_top) / full_h
        if qx > 0.12 and rng.random() < 0.4:
            q, zone = float(rng.uniform(0.05, max(0.06, qx - 0.03))), "ascender"
        else:
            q, zone = float(rng.uniform(qx + 0.05 * (1 - qx), qx + 0.75 * (1 - qx))), "core"
        level = z.dv_top + q * full_h
        y_out = ctx.dy0 - ctx.pad
    else:
        qd = (z.dv_bottom - z.dv_base) / full_h
        if qd > 0.12 and rng.random() < 0.4:
            q, zone = float(rng.uniform(0.05, max(0.06, qd - 0.03))), "descender"
        else:
            q, zone = float(rng.uniform(qd + 0.05 * (1 - qd), qd + 0.75 * (1 - qd))), "core"
        level = z.dv_bottom - q * full_h
        y_out = ctx.dy1 + ctx.pad

    u_lo, u_hi = _leaf_u_range(ctx, z)
    ink_span = max(4.0, z.u_ink_max - z.u_ink_min)
    full = bool(rng.random() < 0.4)
    logical = str(rng.choice(["start", "end"]))
    vside = _visual_side(z.rtl, logical)
    if full:
        u_a, u_b = (u_lo, u_hi) if vside == "left" else (u_hi, u_lo)
        cov = 1.0
    else:
        cov = float(rng.uniform(0.25, 0.90))
        if vside == "left":
            u_a, u_b = u_lo, z.u_ink_min + cov * ink_span
        else:
            u_a, u_b = u_hi, z.u_ink_max - cov * ink_span
    core_h = z.core_height
    loc = tear_path(
        (u_a, level),
        (u_b, level),
        rng,
        meander_px=core_h * float(rng.uniform(0.10, 0.30)),
        rough_px=core_h * float(rng.uniform(0.04, 0.10)),
        teeth_px=(0.3 * ctx.res, 1.6 * ctx.res),
        pin_ends=False,
    )
    main = z.world(loc[:, 0], loc[:, 1])
    if full:
        poly = np.vstack([main, [[main[-1, 0], y_out], [main[0, 0], y_out]]])
    else:
        s_pt = main[-1]
        drift = float(rng.uniform(-2.5, 2.5)) * core_h
        t_pt = np.array([s_pt[0] + drift, y_out], dtype=np.float32)
        dist = float(np.hypot(*(t_pt - s_pt)))
        tongue = tear_path(s_pt, t_pt, rng, meander_px=dist * float(rng.uniform(0.03, 0.10)), rough_px=dist * 0.015,
                           teeth_px=(0.3 * ctx.res, 1.6 * ctx.res))
        poly = np.vstack([concat_paths(main, tongue), [[main[0, 0], y_out]]])
    return TearEvent(
        f"shave_{which}",
        _fill(ctx, poly),
        meta={
            "line_idx": idx,
            "zone": zone,
            "level_q": round(q, 3),
            "coverage": "full" if full else logical,
            "visual_side": vside,
            "cov_frac": round(cov, 3),
        },
    )


def _fam_shave_top(ctx: _Ctx, rng: np.random.Generator, scale: float) -> TearEvent | None:
    return _shave(ctx, rng, scale, "top")


def _fam_shave_bottom(ctx: _Ctx, rng: np.random.Generator, scale: float) -> TearEvent | None:
    return _shave(ctx, rng, scale, "bottom")


def _fam_split_gap(ctx: _Ctx, rng: np.random.Generator, scale: float) -> TearEvent | None:
    lines = _lines_sorted(ctx)
    if not lines:
        return None
    ln = lines[int(rng.integers(0, len(lines)))]
    z = ln.zones
    core_h = z.core_height
    level = z.dv_xtop + float(rng.uniform(0.2, 0.8)) * core_h
    gap0 = core_h * float(rng.uniform(0.12, 0.45))
    u_lo, u_hi = _leaf_u_range(ctx, z)
    from_left = bool(rng.random() < 0.5)
    lf = 1.0 if rng.random() < 0.3 else float(rng.uniform(0.3, 0.9))
    span = u_hi - u_lo
    u_a, u_b = (u_lo, u_lo + lf * span) if from_left else (u_hi, u_hi - lf * span)
    loc = tear_path((u_a, level), (u_b, level), rng, meander_px=core_h * float(rng.uniform(0.08, 0.25)),
                    rough_px=core_h * 0.06, teeth_px=(0.3 * ctx.res, 1.2 * ctx.res), pin_ends=False)
    center = z.world(loc[:, 0], loc[:, 1])
    t = _arc_t(center)
    if lf >= 0.999:
        gaps = gap0 * (0.6 + 0.4 * (0.5 + 0.5 * smooth_noise_1d(len(center), rng)))
    else:
        gaps = gap0 * np.power(np.clip(1.0 - t, 0.0, 1.0), float(rng.uniform(0.5, 1.2)))
    poly = _crack_polygon(center, gaps, z.ev)
    return TearEvent("split_gap", _fill(ctx, poly),
                     meta={"gap_px": round(gap0, 1), "len_frac": round(lf, 3), "from": "left" if from_left else "right"})


def _fam_line_start_end(ctx: _Ctx, rng: np.random.Generator, scale: float) -> TearEvent | None:
    lines = _lines_sorted(ctx)
    if not lines:
        return None
    n_run = int(rng.integers(1, min(10, len(lines)) + 1)) if len(lines) > 1 else 1
    if len(lines) >= 2 and n_run < 2 and rng.random() < 0.7:
        n_run = 2
    i0 = int(rng.integers(0, len(lines) - n_run + 1))
    run = lines[i0 : i0 + n_run]
    rtl = sum(1 for ln in run if ln.zones.rtl) * 2 > len(run)
    logical = str(rng.choice(["start", "end"]))
    vside = _visual_side(rtl, logical)

    anchors: list[np.ndarray] = []
    ks: list[int] = []
    k_prev = int(rng.integers(0, 4))
    for ln in run:
        z = ln.zones
        slots = [s for s in _proportional_slots(ln.text, z.rtl, z.u_ink_min, z.u_ink_max) if s[0] != " "]
        if not slots:
            continue
        if vside == "right":
            slots = slots[::-1]
        k = int(np.clip(k_prev + int(rng.integers(-1, 2)), 0, min(3, len(slots) - 1)))
        k_prev = k
        ks.append(k)
        _, s0, s1 = slots[k]
        u_cut = s0 + float(rng.uniform(0.2, 0.8)) * (s1 - s0)
        dv_mid = 0.5 * (z.dv_xtop + z.dv_base) + float(rng.uniform(-0.3, 0.3)) * z.core_height
        anchors.append(z.world(np.array([u_cut]), np.array([dv_mid]))[0])
    if not anchors:
        return None
    x_out = ctx.dx0 - ctx.pad if vside == "left" else ctx.dx1 + ctx.pad
    first_h = max(4.0, run[0].zones.full_height)
    # Entry: from top leaf edge (if run starts at the first line) or from the side edge between lines
    if i0 == 0 and rng.random() < 0.5:
        entry = np.array([anchors[0][0] + float(rng.uniform(-1.0, 1.0)) * first_h, ctx.dy0 - ctx.pad], dtype=np.float32)
    else:
        entry = np.array([x_out, anchors[0][1] - float(rng.uniform(0.3, 1.2)) * first_h], dtype=np.float32)
    last_h = max(4.0, run[-1].zones.full_height)
    if i0 + n_run == len(lines) and rng.random() < 0.5:
        exit_pt = np.array([anchors[-1][0] + float(rng.uniform(-1.0, 1.0)) * last_h, ctx.dy1 + ctx.pad], dtype=np.float32)
    else:
        exit_pt = np.array([x_out, anchors[-1][1] + float(rng.uniform(0.3, 1.2)) * last_h], dtype=np.float32)
    pts = [entry] + anchors + [exit_pt]
    segs = []
    for a, b in zip(pts[:-1], pts[1:]):
        L = float(np.hypot(*(b - a)))
        segs.append(tear_path(a, b, rng, meander_px=min(L * 0.06, 0.3 * first_h), rough_px=L * 0.015,
                              teeth_px=(0.3 * ctx.res, 1.5 * ctx.res)))
    path = concat_paths(*segs)
    poly = np.vstack([path, [[x_out, path[-1, 1]], [x_out, path[0, 1]]]])
    return TearEvent(
        "line_start_end",
        _fill(ctx, poly),
        meta={"logical": logical, "visual_side": vside, "rtl": bool(rtl), "lines": [i0, i0 + n_run], "slot_k": ks},
    )


FAMILY_FNS: dict[str, Callable[[_Ctx, np.random.Generator, float], TearEvent | None]] = {
    "edge_partial": _fam_edge_partial,
    "corner": _fam_corner,
    "diagonal": _fam_diagonal,
    "vertical_split": _fam_vertical_split,
    "knife_trim": _fam_knife_trim,
    "crumbled_edge": _fam_crumbled_edge,
    "fold_split": _fam_fold_split,
    "charred_edge": _fam_charred_edge,
    "wormholes": _fam_wormholes,
    "worm_gallery": _fam_worm_gallery,
    "sewn_repair": _fam_sewn_repair,
    "ply_peel": _fam_ply_peel,
    "shave_top": _fam_shave_top,
    "shave_bottom": _fam_shave_bottom,
    "split_gap": _fam_split_gap,
    "line_start_end": _fam_line_start_end,
}
assert set(FAMILY_FNS) == set(ALL_TEAR_FAMILIES)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_tear_lines(
    polygons: Sequence[np.ndarray],
    baselines: Sequence[np.ndarray | None],
    texts: Sequence[str],
    ink_alpha: np.ndarray,
) -> list[TearLine]:
    """Build zone-annotated `TearLine`s (output coordinates) for text-aware tear targeting."""
    out: list[TearLine] = []
    for poly, base, txt in zip(polygons, baselines, texts):
        if len(re.sub(r"\s+", "", txt or "")) < 2:
            continue
        z = estimate_line_zones(poly, base, ink_alpha, txt)
        if z is None or z.ink_total < 1.0:
            continue
        out.append(TearLine(polygon=np.asarray(poly, dtype=np.float32), baseline=base, text=txt, zones=z))
    return out


def sample_tear_families(
    profile: TearProfile,
    rng: np.random.Generator,
    *,
    mode: str,
    has_lines: bool,
    glyph: bool = False,
    has_crease: bool = False,
    override: Sequence[str] | None = None,
) -> list[str]:
    """Sample which tear families fire on this page (weighted, without replacement)."""
    if override:
        wm = {f: 1.0 for f in override if f in FAMILY_FNS}
    elif glyph:
        wm = GLYPH_TEAR_PROFILE.weight_map()
    else:
        wm = profile.weight_map()
    if mode == "htr" or not has_lines:
        wm = {k: v for k, v in wm.items() if k not in TEXT_AWARE_TEAR_FAMILIES}
    if not has_crease:
        wm.pop("fold_split", None)
    if not wm:
        return []
    lo, hi = (GLYPH_TEAR_PROFILE.events_range if (glyph and not override) else profile.events_range)
    k = int(rng.integers(lo, hi + 1))
    if override:
        k = max(k, min(len(wm), 1))
    k = min(k, len(wm))
    names = sorted(wm)
    p = np.array([wm[n] for n in names], dtype=np.float64)
    p /= float(p.sum())
    return [str(x) for x in rng.choice(names, size=k, replace=False, p=p)]


def _render_sewn(out: np.ndarray, ret: np.ndarray, ev: TearEvent) -> tuple[np.ndarray, np.ndarray]:
    h, w = ret.shape
    slit_map = np.zeros((h, w), dtype=np.float32)
    cv2.polylines(slit_map, [np.round(ev.meta["slit"]).astype(np.int32)], False, 1.0, 1, cv2.LINE_AA)
    out = out * (1.0 - 0.45 * slit_map[:, :, None])
    thr = np.zeros((h, w), dtype=np.float32)
    holes = np.zeros((h, w), dtype=np.float32)
    th = int(ev.meta["thick"])
    for p0, p1 in ev.meta["stitches"]:
        a = tuple(int(v) for v in np.round(p0))
        b = tuple(int(v) for v in np.round(p1))
        cv2.line(thr, a, b, 1.0, th, cv2.LINE_AA)
        cv2.circle(holes, a, max(1, th), 1.0, -1, cv2.LINE_AA)
        cv2.circle(holes, b, max(1, th), 1.0, -1, cv2.LINE_AA)
    out = out * (1.0 - 0.55 * holes[:, :, None])
    col = np.array(ev.meta["thread_bgr"], dtype=np.float32)
    a3 = (0.88 * thr)[:, :, None]
    out = out * (1.0 - a3) + col[None, None, :] * a3
    ret = ret * (1.0 - 0.85 * np.clip(thr + 0.6 * holes, 0.0, 1.0))
    return out, ret


def apply_tissue_repair(
    out: np.ndarray,
    ret: np.ndarray,
    cut_torn: np.ndarray,
    rng: np.random.Generator,
    *,
    protect: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict | None]:
    """Translucent Japanese-tissue conservation patch bridging a tear (text beneath stays visible)."""
    h, w = ret.shape
    ys, xs = np.where(cut_torn > 0)
    if ys.size < 10:
        return out, ret, None
    i = int(rng.integers(0, ys.size))
    cx, cy = float(xs[i]), float(ys[i])
    s = float(rng.uniform(0.06, 0.16)) * float(min(h, w))
    # Irregular hand-torn tissue shape: noisy ellipse thresholded with fbm -> feathered fibrous margin
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = np.deg2rad(float(rng.uniform(0.0, 180.0)))
    ca, sa = float(np.cos(ang)), float(np.sin(ang))
    ax_a = 0.5 * s * float(rng.uniform(0.8, 1.8))
    ax_b = 0.5 * s
    xr = ((xx - cx) * ca + (yy - cy) * sa) / ax_a
    yr = (-(xx - cx) * sa + (yy - cy) * ca) / ax_b
    rr = np.sqrt(xr * xr + yr * yr)
    nz = fbm2d(h, w, rng, base_grid=max(8, int(min(h, w) / max(8.0, s * 0.25))), octaves=3)
    shape = np.clip((1.15 - rr + 0.45 * (nz - 0.5)) / 0.18, 0.0, 1.0).astype(np.float32)
    if protect is not None and bool(np.any((shape > 0.02) & protect)):
        return out, ret, None
    fib = 0.75 + 0.5 * fbm2d(h, w, rng, base_grid=max(8, int(min(h, w) / 40)), octaves=2)
    p = np.clip(shape * fib, 0.0, 1.0)
    tissue = np.array([214, 226, 232], dtype=np.float32)
    over_hole = (cut_torn > 0).astype(np.float32) * float(rng.uniform(0.32, 0.52)) * p
    over_paper = (cut_torn == 0).astype(np.float32) * float(rng.uniform(0.08, 0.18)) * p
    a = (over_hole + over_paper)[:, :, None]
    out = out * (1.0 - a) + tissue[None, None, :] * a
    ret = ret * (1.0 - over_paper)
    return out, ret, {"op": "tissue_repair", "size_px": round(s, 1)}


def apply_structural_tears(
    bgr: np.ndarray,
    rng: np.random.Generator,
    *,
    mat_bgr: np.ndarray,
    doc_mask: np.ndarray | None = None,
    protected_mask: np.ndarray | None = None,
    mode: str = "htr",
    profile: TearProfile | None = None,
    lines: Sequence[TearLine] | None = None,
    crease: np.ndarray | None = None,
    hole_bank: Sequence[np.ndarray] | None = None,
    severity_scale: float = 1.0,
    wormholes_range: tuple[int, int] = (1, 3),
    string_holes: bool = False,
    families: Sequence[str] | None = None,
    max_leaf_loss: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Sample & render physically varied tear events.

    `max_leaf_loss` caps the cumulative fraction of the leaf removed by all events (page mode);
    events that would exceed it are skipped (recorded in `families_rejected`).

    Returns `(out_bgr, survival_mask_u8, ink_retention_f32, meta)`:
      - `survival_mask`: 255 intact substrate, 0 removed (holes / tears / cracks).
      - `ink_retention`: optical ink visibility on surviving substrate in `[0, 1]` (peeled two-ply
        tear bands, charring, repair thread/tissue) — fed to the zone-aware GT trimmer.
    """
    from rediscover.ocr.synthetic.operators_structural import render_tear_edges

    prof = profile or TearProfile()
    h, w = bgr.shape[:2]
    dmask = (doc_mask > 0) if (doc_mask is not None and doc_mask.shape == (h, w)) else np.ones((h, w), dtype=bool)
    ys_d, xs_d = np.where(dmask)
    if ys_d.size < 200:
        return (
            bgr.copy(),
            np.full((h, w), 255, dtype=np.uint8),
            np.ones((h, w), dtype=np.float32),
            {"op": "structural_tears", "skipped": True},
        )
    prot = (protected_mask > 0) if (mode == "htr" and protected_mask is not None and protected_mask.shape == (h, w)) else None
    ctx = _Ctx(
        h=h,
        w=w,
        dmask=dmask,
        dx0=float(xs_d.min()),
        dy0=float(ys_d.min()),
        dx1=float(xs_d.max()),
        dy1=float(ys_d.max()),
        lines=list(lines or []),
        mode=mode,
        glyph=False,
        crease=crease if (crease is not None and crease.shape == (h, w)) else None,
        hole_bank=hole_bank,
        depth_scale=float(prof.depth_scale),
        wormholes_range=wormholes_range,
        prot=prot,
    )
    ctx.glyph = bool(mode == "partial_glyph" and ctx.min_dim <= 384.0)

    fams = sample_tear_families(
        prof,
        rng,
        mode=mode,
        has_lines=bool(ctx.lines),
        glyph=ctx.glyph,
        has_crease=ctx.crease is not None,
        override=families,
    )
    events: list[TearEvent] = []
    rejected: list[str] = []
    leaf_area = float(max(1, int(dmask.sum())))
    max_loss = 0.75 if ctx.glyph else float(max_leaf_loss)
    union = np.zeros((h, w), dtype=bool)
    for fam in fams:
        ev: TearEvent | None = None
        for attempt in range(6 if prot is not None else 1):
            cand = FAMILY_FNS[fam](ctx, rng, float(severity_scale) * (0.72 ** attempt))
            if cand is None:
                break
            foot = cand.footprint if cand.footprint is not None else (cand.mask > 0)
            if prot is not None and bool(np.any(foot & prot)):
                continue  # shrink & resample — NEVER carve the tear around text
            if int(cand.mask.max()) == 0 and cand.style != "none":
                break
            if float((union | (cand.mask > 0)).sum()) / leaf_area > max_loss:
                break  # cumulative leaf loss cap (keeps pages plausible & trainable)
            ev = cand
            break
        if ev is None:
            rejected.append(fam)
        else:
            events.append(ev)
            union |= ev.mask > 0

    if string_holes:
        r_sh = max(4, int(round(ctx.min_dim * float(rng.uniform(0.025, 0.045)))))
        cxs = [ctx.dx0 + 0.5 * ctx.dw] if rng.random() < 0.5 else [ctx.dx0 + 0.30 * ctx.dw, ctx.dx0 + 0.70 * ctx.dw]
        sh = np.zeros((h, w), dtype=np.uint8)
        for cx in cxs:
            cand = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(cand, (int(cx), int(ctx.dy0 + 0.5 * ctx.dh)), r_sh, 255, -1)
            if bool(np.any((cand > 0) & (~dmask))) or (prot is not None and bool(np.any((cand > 0) & prot))):
                continue
            sh = np.maximum(sh, cand)
        if int(sh.max()) > 0:
            events.append(TearEvent("string_holes", sh, meta={"r_px": r_sh}))

    # Guarantee real erasure for partial-glyph generation
    if mode == "partial_glyph" and not any(int(e.mask.max()) > 0 for e in events):
        ev = _fam_edge_partial(ctx, rng, float(severity_scale))
        if ev is not None:
            events.append(ev)

    cut_torn = np.zeros((h, w), dtype=np.uint8)
    cut_knife = np.zeros((h, w), dtype=np.uint8)
    char = np.zeros((h, w), dtype=np.float32)
    for ev in events:
        if ev.style == "knife":
            cut_knife = np.maximum(cut_knife, ev.mask)
        elif ev.style == "torn":
            cut_torn = np.maximum(cut_torn, ev.mask)
        if ev.char is not None:
            char = np.maximum(char, ev.char)
    cut_torn[~dmask] = 0
    cut_knife[~dmask] = 0
    if prot is not None:
        assert not bool(np.any(((cut_torn > 0) | (cut_knife > 0)) & prot)), "Tier-2 HTR zero-hallucination guardrail violated!"

    out_f, ret = render_tear_edges(
        bgr,
        mat_bgr,
        cut_torn,
        cut_knife,
        rng,
        char=char if float(char.max()) > 0.01 else None,
        protect=prot,
        glyph=ctx.glyph,
    )
    for ev in events:
        if ev.family == "sewn_repair":
            out_f, ret = _render_sewn(out_f, ret, ev)
    peels = [ev.peel for ev in events if ev.peel is not None]
    if peels:
        peel_u = np.maximum.reduce(peels) if len(peels) > 1 else peels[0]
        out_f, ret = render_ply_peel(
            out_f,
            ret,
            peel_u,
            bgr,
            mat_bgr,
            np.maximum(cut_torn, cut_knife),
            rng,
            res=0.5 if ctx.glyph else ctx.res,
            doc_mask=dmask,
            protect=prot,
        )
    extra_ops: list[dict] = []
    if (not ctx.glyph) and float(prof.tissue_repair_prob) > 0.0 and rng.random() < float(prof.tissue_repair_prob):
        out_f, ret, tm = apply_tissue_repair(out_f, ret, cut_torn, rng, protect=prot)
        if tm:
            extra_ops.append(tm)

    cut = np.maximum(cut_torn, cut_knife)
    out = np.clip(np.round(out_f), 0, 255).astype(np.uint8)
    survival = np.where(cut > 0, 0, 255).astype(np.uint8)
    ret = np.clip(ret, 0.0, 1.0).astype(np.float32)
    ret[cut > 0] = 0.0
    if prot is not None:
        ret[prot] = 1.0

    ev_meta = []
    for ev in events:
        md = {k: v for k, v in ev.meta.items() if k not in ("slit", "stitches")}
        md["family"] = ev.family
        md["erased_frac"] = round(float((ev.mask > 0).mean()), 4)
        ev_meta.append(md)
    return out, survival, ret, {
        "op": "structural_tears",
        "mode": mode,
        "glyph_scale": ctx.glyph,
        "families_sampled": fams,
        "families_rejected": rejected,
        "tear_events": ev_meta,
        "extra": extra_ops,
        "erased_frac": round(float((cut > 0).mean()), 4),
    }
