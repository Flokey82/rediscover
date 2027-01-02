"""Multi-Topology Historical Alchemical, Planetary, Zodiac & Apothecary Stroke Library (Apache-2.0).

Clean-room procedural vector-stroke definitions for all 45 Kassel-verified alchemical, planetary,
element, reagent, apparatus, zodiac, and apothecary symbols (`ALCHEMICAL_SYMBOLS` +
`APOTHECARY_SYMBOLS`) plus key archival marks (`§ ¶ †`).

Unlike single-template raster glyphs, every symbol provides **2 to 5 historically authentic 16c-17c
scribal ductus topologies** (single continuous cursive flourishes vs. multi-stroke lifted pen,
open vs. closed loops, Kassel-specific paleographic variants such as downward-spear `♂`,
figure-8 cursive `☿`, double-barred `🜍`, diagonal-X `🜖`, flowing scythe `♄`, clover-loop `🝆`,
and slashed-leg `℞`). All topologies output `GlyphStrokes` rendered through `VirtualScribe`
calligraphic broad-edge/pointed quill physics in `stroke_engine.py`.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from rediscover.ocr.synthetic.stroke_engine import (
    GlyphStrokes,
    Stroke,
    StrokeFontBank,
    VirtualScribe,
    chaikin_subdivide,
    render_glyph_strokes,
    sample_virtual_scribe,
)

# Canonical 45 target symbols (40 Kassel Alchemica + 5 Apothecary weights) + 3 archival marks
ALCHEMICAL_CORE_SYMBOLS: tuple[str, ...] = (
    # Planetary metals & antimony / quicklime (10)
    "☉", "☽", "☾", "☿", "♀", "♂", "♃", "♄", "♁", "🝁",
    # Four elements (4)
    "🜁", "🜂", "🜃", "🜄",
    # Reagents, salts, minerals & crucible (14)
    "🜍", "🜔", "🜕", "🜖", "🜗", "🜊", "🝆", "✶", "🜿", "🜺", "🜓", "🜞", "🜸", "🜮",
    # Apparatus & operations (5)
    "🝉", "🝊", "🝤", "🝮", "🝯",
    # Zodiac / alchemical operations (7)
    "♈", "♉", "♋", "♌", "♎", "♑", "♒",
)
APOTHECARY_CORE_SYMBOLS: tuple[str, ...] = ("℞", "ʒ", "℥", "℈", "℔")
ARCHIVAL_MARK_SYMBOLS: tuple[str, ...] = ("§", "¶", "†")
ALL_STROKE_SYMBOLS: tuple[str, ...] = ALCHEMICAL_CORE_SYMBOLS + APOTHECARY_CORE_SYMBOLS + ARCHIVAL_MARK_SYMBOLS


# ---------------------------------------------------------------------------
# Geometric Stroke Helpers (Normalized Em-Square: y=0 top, y=0.76 baseline)
# ---------------------------------------------------------------------------


def _pts(coords: list[tuple[float, float]]) -> np.ndarray:
    return np.asarray(coords, dtype=np.float32)


def _curve(coords: list[tuple[float, float]], iters: int = 2, closed: bool = False) -> np.ndarray:
    return chaikin_subdivide(_pts(coords), iterations=iters, closed=closed)


def _ellipse_pts(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    *,
    n: int = 16,
    a0: float = 0.0,
    span: float = 2.0 * math.pi,
    tilt: float = 0.0,
) -> np.ndarray:
    angles = np.linspace(a0, a0 + span, n, dtype=np.float32)
    ex = rx * np.cos(angles)
    ey = ry * np.sin(angles)
    ct, st = math.cos(tilt), math.sin(tilt)
    xs = cx + ex * ct - ey * st
    ys = cy + ex * st + ey * ct
    return np.stack([xs, ys], axis=1).astype(np.float32)


def _line(x0: float, y0: float, x1: float, y1: float, bend: float = 0.0) -> np.ndarray:
    """Straight or gently bowed calligraphic stroke from (x0, y0) to (x1, y1)."""
    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    dx, dy = x1 - x0, y1 - y0
    dlen = max(1e-5, math.hypot(dx, dy))
    nx, ny = -dy / dlen, dx / dlen
    if abs(bend) < 1e-4:
        return _pts([(x0, y0), (mx, my), (x1, y1)])
    return _curve([(x0, y0), (mx + nx * bend, my + ny * bend), (x1, y1)], iters=2)


def _dot(x: float, y: float) -> Stroke:
    return Stroke(points=_pts([(x, y)]), role="dot", is_dot=True)


def _s(
    pts: np.ndarray,
    *,
    role: str = "primary",
    closed: bool = False,
    pressure: np.ndarray | None = None,
) -> Stroke:
    return Stroke(points=pts, role=role, closed=closed, pressure=pressure)


def _pick_variant(n_variants: int, rng: np.random.Generator, variant_idx: int | None) -> int:
    if variant_idx is not None:
        return int(variant_idx) % n_variants
    return int(rng.integers(0, n_variants))


# ---------------------------------------------------------------------------
# Multi-Topology Symbol Builders (Each Returns GlyphStrokes)
# ---------------------------------------------------------------------------


def _sym_sol(rng: np.random.Generator, v: int | None) -> GlyphStrokes:
    """☉ Gold / Sol: (0) closed orb+dot, (1) open spiral orb+dot, (2) orb+short central tick, (3) elongated oval+heavy dot."""
    idx = _pick_variant(4, rng, v)
    adv = float(rng.uniform(0.68, 0.82))
    cx, cy = adv * 0.50, 0.48
    rx = adv * float(rng.uniform(0.34, 0.40))
    ry = float(rng.uniform(0.24, 0.30))
    if idx == 0:
        orb = _s(_ellipse_pts(cx, cy, rx, ry, n=18, tilt=float(rng.uniform(-0.18, 0.18))), closed=True)
        return GlyphStrokes("☉", [orb, _dot(cx, cy)], advance=adv, source="alchemical_strokes", variant_id="sol_classic")
    if idx == 1:
        # Open hurried spiral circle (starts top-right, sweeps CCW, leaves slight spiral gap)
        a0 = float(rng.uniform(-0.8, 0.3))
        span = float(rng.uniform(1.82 * math.pi, 2.18 * math.pi))
        angles = np.linspace(a0, a0 + span, 20, dtype=np.float32)
        rad_ramp = np.linspace(1.04, 0.90, 20, dtype=np.float32)
        pts = np.stack([cx + rx * rad_ramp * np.cos(angles), cy + ry * rad_ramp * np.sin(angles)], axis=1)
        return GlyphStrokes("☉", [_s(pts, closed=False), _dot(cx, cy)], advance=adv, source="alchemical_strokes", variant_id="sol_spiral")
    if idx == 2:
        # Orb with short central quill dash/tick instead of round dot (very common in 16c German receipts!)
        orb = _s(_ellipse_pts(cx, cy, rx, ry, n=18), closed=True)
        tick = _s(_line(cx - 0.04, cy - 0.03, cx + 0.04, cy + 0.04), role="secondary")
        return GlyphStrokes("☉", [orb, tick], advance=adv, source="alchemical_strokes", variant_id="sol_tick")
    # Elongated narrow cursive Sol with slight top-notch
    orb = _s(_ellipse_pts(cx, cy, rx * 0.84, ry * 1.12, n=18, tilt=-0.20), closed=True)
    return GlyphStrokes("☉", [orb, _dot(cx, cy)], advance=adv * 0.92, source="alchemical_strokes", variant_id="sol_oval")


def _sym_luna(ch: str, rng: np.random.Generator, v: int | None) -> GlyphStrokes:
    """☽ / ☾ Silver / Luna: (0) double-arc open crescent, (1) bold single-stroke crescent, (2) tall sickle crescent."""
    idx = _pick_variant(3, rng, v)
    sign = 1.0 if ch == "☽" else -1.0
    adv = float(rng.uniform(0.56, 0.72))
    cx, cy = adv * 0.50, 0.48
    r = min(adv * 0.42, 0.30)
    if idx == 0:
        outer = _curve([
            (cx - sign * r * 0.30, cy - r * 1.02),
            (cx + sign * r * 0.76, cy - r * 0.58),
            (cx + sign * r * 0.90, cy),
            (cx + sign * r * 0.76, cy + r * 0.58),
            (cx - sign * r * 0.30, cy + r * 1.02),
        ])
        inner = _curve([
            (cx - sign * r * 0.30, cy - r * 0.98),
            (cx + sign * r * 0.28, cy - r * 0.44),
            (cx + sign * r * 0.34, cy),
            (cx + sign * r * 0.28, cy + r * 0.44),
            (cx - sign * r * 0.30, cy + r * 0.98),
        ])
        return GlyphStrokes(ch, [_s(outer), _s(inner, role="secondary")], advance=adv, source="alchemical_strokes", variant_id="luna_double_arc")
    if idx == 1:
        # Single sweeping broad-quill crescent (thick belly, tapered horns — super common in rapid notebooks!)
        arc = _curve([
            (cx - sign * r * 0.42, cy - r * 0.98),
            (cx + sign * r * 0.65, cy - r * 0.62),
            (cx + sign * r * 0.78, cy),
            (cx + sign * r * 0.65, cy + r * 0.62),
            (cx - sign * r * 0.42, cy + r * 0.98),
        ])
        press = np.array([0.55, 1.15, 1.45, 1.15, 0.55], dtype=np.float32)
        return GlyphStrokes(ch, [_s(arc, pressure=press)], advance=adv * 0.92, source="alchemical_strokes", variant_id="luna_single_broad")
    # Tall hooked sickle crescent
    outer = _curve([
        (cx - sign * r * 0.15, cy - r * 1.15),
        (cx + sign * r * 0.85, cy - r * 0.45),
        (cx + sign * r * 0.70, cy + r * 0.45),
        (cx - sign * r * 0.35, cy + r * 1.05),
    ])
    inner = _curve([
        (cx - sign * r * 0.15, cy - r * 1.10),
        (cx + sign * r * 0.36, cy - r * 0.25),
        (cx + sign * r * 0.22, cy + r * 0.42),
        (cx - sign * r * 0.35, cy + r * 1.02),
    ])
    return GlyphStrokes(ch, [_s(outer), _s(inner, role="secondary")], advance=adv, source="alchemical_strokes", variant_id="luna_sickle")


def _sym_mercury(rng: np.random.Generator, v: int | None) -> GlyphStrokes:
    """☿ Mercury: (0) classic 3-part, (1) single continuous figure-8 cursive flourish, (2) detached floating horns, (3) tall narrow Kassel cursive."""
    idx = _pick_variant(4, rng, v)
    adv = float(rng.uniform(0.60, 0.74))
    cx = adv * 0.50
    if idx == 0:
        cy, rx, ry = 0.44, adv * 0.28, 0.15
        orb = _s(_ellipse_pts(cx, cy, rx, ry, n=16), closed=True)
        horns = _s(_curve([
            (cx - rx * 1.15, cy - ry * 2.05),
            (cx - rx * 0.55, cy - ry * 1.02),
            (cx, cy - ry * 0.96),
            (cx + rx * 0.55, cy - ry * 1.02),
            (cx + rx * 1.15, cy - ry * 2.05),
        ]))
        stem = _s(_line(cx, cy + ry, cx, 0.88, bend=float(rng.uniform(-0.02, 0.02))))
        bar = _s(_line(cx - rx * 1.15, 0.72, cx + rx * 1.15, 0.71, bend=float(rng.uniform(-0.015, 0.015))), role="bar")
        return GlyphStrokes("☿", [horns, orb, stem, bar], advance=adv, source="alchemical_strokes", variant_id="merc_classic")
    if idx == 1:
        # Authentic hurried 16c continuous figure-8 ductus: left horn -> right loop -> top -> left -> down into stem!
        rx = adv * 0.27
        flourish = _curve([
            (cx - rx * 1.10, 0.13),
            (cx - rx * 0.35, 0.28),
            (cx + rx * 0.95, 0.35),
            (cx + rx * 0.85, 0.56),
            (cx, 0.60),
            (cx - rx * 0.92, 0.50),
            (cx - rx * 0.65, 0.32),
            (cx + rx * 0.42, 0.28),
            (cx + rx * 1.15, 0.13),
        ], iters=2)
        stem = _s(_line(cx, 0.58, cx - 0.03, 0.89, bend=0.02))
        bar = _s(_line(cx - rx * 1.15, 0.73, cx + rx * 1.15, 0.71), role="bar")
        return GlyphStrokes("☿", [_s(flourish), stem, bar], advance=adv, source="alchemical_strokes", variant_id="merc_figure8")
    if idx == 2:
        # Detached floating crescent over orb + cross (frequent in Moritz's Latin diaries)
        cy, rx, ry = 0.46, adv * 0.26, 0.14
        horns = _s(_curve([
            (cx - rx * 1.08, 0.14),
            (cx - rx * 0.48, 0.24),
            (cx, 0.25),
            (cx + rx * 0.48, 0.24),
            (cx + rx * 1.08, 0.14),
        ]), role="secondary")
        orb = _s(_ellipse_pts(cx, cy, rx, ry, n=16), closed=True)
        stem = _s(_line(cx, cy + ry * 0.95, cx, 0.88))
        bar = _s(_line(cx - rx * 1.10, 0.73, cx + rx * 1.10, 0.73), role="bar")
        return GlyphStrokes("☿", [horns, orb, stem, bar], advance=adv, source="alchemical_strokes", variant_id="merc_floating_horns")
    # Tall narrow cursive Mercury with sweeping tail and tilted cross
    cy, rx, ry = 0.42, adv * 0.22, 0.16
    horns = _s(_curve([
        (cx - rx * 1.35, 0.10),
        (cx - rx * 0.45, 0.26),
        (cx + rx * 0.45, 0.26),
        (cx + rx * 1.35, 0.10),
    ]))
    loop_stem = _s(_curve([
        (cx + rx * 0.2, cy - ry),
        (cx - rx, cy),
        (cx, cy + ry),
        (cx + rx, cy),
        (cx + rx * 0.2, cy - ry),
        (cx, cy + ry),
        (cx - 0.03, 0.91),
    ]))
    bar = _s(_line(cx - rx * 1.30, 0.73, cx + rx * 1.25, 0.69), role="bar")
    return GlyphStrokes("☿", [horns, loop_stem, bar], advance=adv * 0.90, source="alchemical_strokes", variant_id="merc_tall_cursive")


def _sym_venus(rng: np.random.Generator, v: int | None) -> GlyphStrokes:
    """♀ Venus / Copper: (0) classic orb+cross, (1) single continuous loop-into-stem, (2) open teardrop loop + slanted cross."""
    idx = _pick_variant(3, rng, v)
    adv = float(rng.uniform(0.58, 0.72))
    cx = adv * 0.50
    if idx == 0:
        cy, rx, ry = 0.36, adv * 0.30, 0.18
        orb = _s(_ellipse_pts(cx, cy, rx, ry, n=16), closed=True)
        stem = _s(_line(cx, cy + ry, cx, 0.87))
        bar = _s(_line(cx - rx * 1.05, 0.70, cx + rx * 1.05, 0.70), role="bar")
        return GlyphStrokes("♀", [orb, stem, bar], advance=adv, source="alchemical_strokes", variant_id="venus_classic")
    if idx == 1:
        # Continuous loop descending straight into the cross stem
        rx = adv * 0.28
        body = _s(_curve([
            (cx, 0.55),
            (cx - rx, 0.42),
            (cx - rx * 0.6, 0.18),
            (cx + rx * 0.6, 0.18),
            (cx + rx, 0.40),
            (cx, 0.55),
            (cx - 0.02, 0.88),
        ]))
        bar = _s(_line(cx - rx * 1.15, 0.71, cx + rx * 1.15, 0.69), role="bar")
        return GlyphStrokes("♀", [body, bar], advance=adv, source="alchemical_strokes", variant_id="venus_continuous")
    # Teardrop oval + high crossbar
    cy, rx, ry = 0.34, adv * 0.26, 0.19
    orb = _s(_curve([
        (cx, 0.53),
        (cx - rx, 0.36),
        (cx - rx * 0.4, 0.16),
        (cx + rx * 0.5, 0.17),
        (cx + rx * 0.95, 0.38),
        (cx + 0.02, 0.52),
    ]))
    stem = _s(_line(cx, 0.51, cx - 0.02, 0.87))
    bar = _s(_line(cx - rx * 1.10, 0.66, cx + rx * 1.10, 0.64), role="bar")
    return GlyphStrokes("♀", [orb, stem, bar], advance=adv, source="alchemical_strokes", variant_id="venus_teardrop")


def _sym_antimony(rng: np.random.Generator, v: int | None) -> GlyphStrokes:
    """♁ Antimony (globus cruciger): (0) classic cross-over-orb, (1) continuous loop-up-into-cross, (2) tall narrow cross + small orb."""
    idx = _pick_variant(3, rng, v)
    adv = float(rng.uniform(0.58, 0.72))
    cx = adv * 0.50
    if idx == 0:
        cy, rx, ry = 0.63, adv * 0.30, 0.18
        orb = _s(_ellipse_pts(cx, cy, rx, ry, n=16), closed=True)
        stem = _s(_line(cx, 0.12, cx, cy - ry))
        bar = _s(_line(cx - rx * 1.05, 0.27, cx + rx * 1.05, 0.27), role="bar")
        return GlyphStrokes("♁", [stem, bar, orb], advance=adv, source="alchemical_strokes", variant_id="antim_classic")
    if idx == 1:
        rx = adv * 0.28
        body = _s(_curve([
            (cx, 0.12),
            (cx, 0.46),
            (cx - rx, 0.58),
            (cx - rx * 0.5, 0.81),
            (cx + rx * 0.6, 0.81),
            (cx + rx, 0.58),
            (cx, 0.46),
        ]))
        bar = _s(_line(cx - rx * 1.10, 0.27, cx + rx * 1.10, 0.26), role="bar")
        return GlyphStrokes("♁", [body, bar], advance=adv, source="alchemical_strokes", variant_id="antim_continuous")
    cy, rx, ry = 0.68, adv * 0.25, 0.14
    orb = _s(_ellipse_pts(cx, cy, rx, ry, n=16), closed=True)
    stem = _s(_line(cx, 0.10, cx, cy - ry))
    bar = _s(_line(cx - rx * 1.25, 0.28, cx + rx * 1.25, 0.27), role="bar")
    return GlyphStrokes("♁", [stem, bar, orb], advance=adv, source="alchemical_strokes", variant_id="antim_tall_cross")


def _sym_mars(rng: np.random.Generator, v: int | None) -> GlyphStrokes:
    """♂ Mars / Iron: (0) upper-right spear, (1) Kassel 16c downward spear, (2) continuous loop-to-spear, (3) rightward horizontal spear."""
    idx = _pick_variant(4, rng, v)
    adv = float(rng.uniform(0.64, 0.78))
    if idx == 0:
        cx, cy, rx, ry = adv * 0.40, 0.60, adv * 0.27, 0.19
        orb = _s(_ellipse_pts(cx, cy, rx, ry, n=16), closed=True)
        ax0, ay0 = cx + rx * 0.68, cy - ry * 0.68
        ax1, ay1 = adv * 0.88, 0.16
        shaft = _s(_line(ax0, ay0, ax1, ay1))
        head = _s(_pts([(ax1 - adv * 0.24, ay1 + 0.03), (ax1, ay1), (ax1 - adv * 0.04, ay1 + 0.22)]), role="secondary")
        return GlyphStrokes("♂", [orb, shaft, head], advance=adv, source="alchemical_strokes", variant_id="mars_ur_arrow")
    if idx == 1:
        # Classic Kassel 16c downward spear!
        cx, cy, rx, ry = adv * 0.50, 0.34, adv * 0.28, 0.18
        orb = _s(_ellipse_pts(cx, cy, rx, ry, n=16), closed=True)
        shaft = _s(_line(cx, cy + ry, cx, 0.88))
        head = _s(_pts([(cx - rx * 0.90, 0.70), (cx, 0.88), (cx + rx * 0.90, 0.70)]), role="secondary")
        return GlyphStrokes("♂", [orb, shaft, head], advance=adv, source="alchemical_strokes", variant_id="mars_kassel_down")
    if idx == 2:
        # Continuous hurried loop sweeping straight up-right into spear + open hook
        cx, cy, rx, ry = adv * 0.40, 0.60, adv * 0.26, 0.18
        body = _s(_curve([
            (cx + rx * 0.5, cy - ry * 0.7),
            (cx - rx * 0.8, cy - ry * 0.6),
            (cx - rx, cy + ry * 0.5),
            (cx, cy + ry),
            (cx + rx, cy + ry * 0.3),
            (cx + rx * 0.6, cy - ry * 0.7),
            (adv * 0.88, 0.16),
        ]))
        head = _s(_pts([(adv * 0.64, 0.18), (adv * 0.88, 0.16), (adv * 0.82, 0.38)]), role="secondary")
        return GlyphStrokes("♂", [body, head], advance=adv, source="alchemical_strokes", variant_id="mars_continuous")
    # Horizontal-tilted spear (also appears in 17c inventories)
    cx, cy, rx, ry = adv * 0.34, 0.52, adv * 0.24, 0.19
    orb = _s(_ellipse_pts(cx, cy, rx, ry, n=16), closed=True)
    shaft = _s(_line(cx + rx, cy, adv * 0.92, 0.46))
    head = _s(_pts([(adv * 0.72, 0.32), (adv * 0.92, 0.46), (adv * 0.74, 0.62)]), role="secondary")
    return GlyphStrokes("♂", [orb, shaft, head], advance=adv, source="alchemical_strokes", variant_id="mars_right_spear")


def _sym_jupiter(rng: np.random.Generator, v: int | None) -> GlyphStrokes:
    """♃ Jupiter / Tin: (0) curved cursive 4-hook, (1) sharp angular 4, (2) rounded 2-loop crossed by long vertical."""
    idx = _pick_variant(3, rng, v)
    adv = float(rng.uniform(0.60, 0.74))
    if idx == 0:
        hook = _s(_curve([
            (adv * 0.18, 0.30), (adv * 0.36, 0.15), (adv * 0.56, 0.28),
            (adv * 0.44, 0.52), (adv * 0.18, 0.62), (adv * 0.86, 0.60),
        ]))
        stem = _s(_line(adv * 0.64, 0.24, adv * 0.60, 0.88, bend=0.015))
        return GlyphStrokes("♃", [hook, stem], advance=adv, source="alchemical_strokes", variant_id="jup_cursive4")
    if idx == 1:
        # Sharp calligraphic 4-like Jupiter
        top = _s(_curve([(adv * 0.22, 0.26), (adv * 0.44, 0.14), (adv * 0.50, 0.36), (adv * 0.18, 0.62)]))
        bar = _s(_line(adv * 0.16, 0.62, adv * 0.88, 0.60), role="bar")
        stem = _s(_line(adv * 0.64, 0.22, adv * 0.62, 0.88))
        return GlyphStrokes("♃", [top, bar, stem], advance=adv, source="alchemical_strokes", variant_id="jup_sharp4")
    # Rounded Z/2 flourish crossed by descender
    hook = _s(_curve([
        (adv * 0.16, 0.24), (adv * 0.48, 0.18), (adv * 0.56, 0.38),
        (adv * 0.26, 0.60), (adv * 0.52, 0.64), (adv * 0.88, 0.58),
    ]))
    stem = _s(_line(adv * 0.62, 0.32, adv * 0.56, 0.90))
    return GlyphStrokes("♃", [hook, stem], advance=adv, source="alchemical_strokes", variant_id="jup_loop2")


def _sym_saturn(rng: np.random.Generator, v: int | None) -> GlyphStrokes:
    """♄ Saturn / Lead: (0) classic cross-top h-hook, (1) flowing 5-like scythe curve, (2) tall narrow cross-staff + curled tail."""
    idx = _pick_variant(3, rng, v)
    adv = float(rng.uniform(0.58, 0.72))
    if idx == 0:
        stem = _s(_line(adv * 0.32, 0.13, adv * 0.28, 0.72))
        bar = _s(_line(adv * 0.12, 0.27, adv * 0.56, 0.25), role="bar")
        hook = _s(_curve([
            (adv * 0.30, 0.52), (adv * 0.58, 0.40), (adv * 0.78, 0.54),
            (adv * 0.66, 0.82), (adv * 0.84, 0.88),
        ]))
        return GlyphStrokes("♄", [stem, bar, hook], advance=adv, source="alchemical_strokes", variant_id="sat_classic_h")
    if idx == 1:
        # Flowing single-stroke scythe (classic 16c Kassel Saturn!)
        body = _s(_curve([
            (adv * 0.36, 0.12), (adv * 0.28, 0.52), (adv * 0.56, 0.42),
            (adv * 0.76, 0.56), (adv * 0.56, 0.84), (adv * 0.38, 0.88),
        ]))
        bar = _s(_line(adv * 0.14, 0.28, adv * 0.60, 0.26), role="bar")
        return GlyphStrokes("♄", [body, bar], advance=adv, source="alchemical_strokes", variant_id="sat_scythe")
    stem = _s(_line(adv * 0.30, 0.10, adv * 0.26, 0.64))
    bar = _s(_line(adv * 0.10, 0.24, adv * 0.54, 0.23), role="bar")
    tail = _s(_curve([
        (adv * 0.28, 0.48), (adv * 0.66, 0.44), (adv * 0.74, 0.66),
        (adv * 0.52, 0.86), (adv * 0.76, 0.90),
    ]))
    return GlyphStrokes("♄", [stem, bar, tail], advance=adv, source="alchemical_strokes", variant_id="sat_curled")


def _sym_element_tri(ch: str, rng: np.random.Generator, v: int | None) -> GlyphStrokes:
    """🜂 Fire, 🜁 Air, 🜄 Water, 🜃 Earth: (0) 3 crisp calligraphic strokes, (1) single continuous triangle, (2) wide/narrow + protruding bar."""
    idx = _pick_variant(3, rng, v)
    up = ch in ("🜂", "🜁")
    has_bar = ch in ("🜁", "🜃")
    adv = float(rng.uniform(0.64, 0.82))
    if up:
        p_a = (adv * 0.50, 0.16)
        p_b = (adv * 0.12, 0.82)
        p_c = (adv * 0.88, 0.82)
        bar_y = 0.45
    else:
        p_a = (adv * 0.50, 0.84)
        p_b = (adv * 0.12, 0.18)
        p_c = (adv * 0.88, 0.18)
        bar_y = 0.55

    strokes: list[Stroke] = []
    if idx == 0:
        # Three distinct quill strokes (naturally develops authentic corner overshoots!)
        strokes.append(_s(_line(p_a[0], p_a[1], p_b[0], p_b[1])))
        strokes.append(_s(_line(p_a[0], p_a[1], p_c[0], p_c[1])))
        strokes.append(_s(_line(p_b[0], p_b[1], p_c[0], p_c[1])))
        vid = "tri_3stroke"
    elif idx == 1:
        # Continuous 1-stroke triangle (rounds corners gently under VirtualScribe hurry!)
        strokes.append(_s(_pts([p_b, p_a, p_c, p_b]), closed=True))
        vid = "tri_continuous"
    else:
        # Narrow gothic apex triangle
        if up:
            p_b = (adv * 0.18, 0.83)
            p_c = (adv * 0.82, 0.83)
        else:
            p_b = (adv * 0.18, 0.17)
            p_c = (adv * 0.82, 0.17)
        strokes.append(_s(_line(p_b[0], p_b[1], p_a[0], p_a[1], bend=0.015)))
        strokes.append(_s(_line(p_a[0], p_a[1], p_c[0], p_c[1], bend=-0.015)))
        strokes.append(_s(_line(p_b[0], p_b[1], p_c[0], p_c[1])))
        vid = "tri_narrow"

    if has_bar:
        x_l = adv * (0.06 if idx != 1 else 0.16)
        x_r = adv * (0.94 if idx != 1 else 0.84)
        strokes.append(_s(_line(x_l, bar_y, x_r, bar_y), role="bar"))
    return GlyphStrokes(ch, strokes, advance=adv, source="alchemical_strokes", variant_id=vid)


def _sym_sulfur(rng: np.random.Generator, v: int | None) -> GlyphStrokes:
    """🜍 Sulfur: (0) triangle+single cross, (1) triangle+double cross (Kassel!), (2) continuous triangle-into-stem, (3) tall sharp apex."""
    idx = _pick_variant(4, rng, v)
    adv = float(rng.uniform(0.60, 0.76))
    cx = adv * 0.50
    p_top = (cx, 0.13)
    p_bl = (adv * 0.18, 0.49)
    p_br = (adv * 0.82, 0.49)
    if idx == 0:
        strokes = [
            _s(_line(*p_top, *p_bl)), _s(_line(*p_top, *p_br)), _s(_line(*p_bl, *p_br)),
            _s(_line(cx, 0.49, cx, 0.89)),
            _s(_line(adv * 0.22, 0.68, adv * 0.78, 0.67), role="bar"),
        ]
        vid = "sulf_single"
    elif idx == 1:
        # Authentic Kassel double-cross sulfur!
        strokes = [
            _s(_pts([p_bl, p_top, p_br, p_bl]), closed=True),
            _s(_line(cx, 0.49, cx, 0.90)),
            _s(_line(adv * 0.20, 0.65, adv * 0.80, 0.64), role="bar"),
            _s(_line(adv * 0.26, 0.78, adv * 0.74, 0.77), role="bar"),
        ]
        vid = "sulf_double_cross"
    elif idx == 2:
        # Hurried continuous triangle with crisp apex dropping into stem
        strokes = [
            _s(_pts([p_bl, p_top, p_br, p_bl]), closed=True),
            _s(_line(cx, 0.49, cx - 0.02, 0.90, bend=0.018)),
            _s(_line(adv * 0.18, 0.68, adv * 0.82, 0.66), role="bar"),
        ]
        vid = "sulf_continuous"
    else:
        # Narrow tall apex sulfur with wide lower cross
        strokes = [
            _s(_pts([(adv * 0.26, 0.52), (cx, 0.10), (adv * 0.74, 0.52), (adv * 0.26, 0.52)]), closed=True),
            _s(_line(cx, 0.52, cx, 0.90)),
            _s(_line(adv * 0.16, 0.70, adv * 0.84, 0.70), role="bar"),
        ]
        vid = "sulf_tall"
    return GlyphStrokes("🜍", strokes, advance=adv, source="alchemical_strokes", variant_id=vid)


def _sym_salts(ch: str, rng: np.random.Generator, v: int | None) -> GlyphStrokes:
    """🜔 Salt, 🜕 Nitre, 🜖 Vitriol: interior vs. protruding bars, oval vs. round, plus diagonal-X Vitriol."""
    idx = _pick_variant(3, rng, v)
    adv = float(rng.uniform(0.64, 0.80))
    cx, cy = adv * 0.50, 0.50
    rx = adv * (0.35 if idx != 2 else 0.30)
    ry = 0.26 if idx != 2 else 0.30
    orb = _s(_ellipse_pts(cx, cy, rx, ry, n=18), closed=True)
    strokes: list[Stroke] = [orb]
    protrude = 1.15 if idx == 1 else 0.92
    if ch == "🜖" and idx == 2:
        # Classic Kassel diagonal-X inside circle for Vitriol!
        strokes.append(_s(_line(cx - rx * 0.82, cy - ry * 0.82, cx + rx * 0.82, cy + ry * 0.82), role="bar"))
        strokes.append(_s(_line(cx - rx * 0.82, cy + ry * 0.82, cx + rx * 0.82, cy - ry * 0.82), role="bar"))
        vid = "vitriol_diag_x"
    else:
        if ch in ("🜔", "🜖"):
            strokes.append(_s(_line(cx - rx * protrude, cy, cx + rx * protrude, cy), role="bar"))
        if ch in ("🜕", "🜖"):
            strokes.append(_s(_line(cx, cy - ry * protrude, cx, cy + ry * protrude), role="bar"))
        vid = "salt_protruding" if idx == 1 else "salt_interior"
    return GlyphStrokes(ch, strokes, advance=adv, source="alchemical_strokes", variant_id=vid)


def _sym_vinegar(rng: np.random.Generator, v: int | None) -> GlyphStrokes:
    """🜊 Vinegar / Acetum: (0) upright cross + 4 dots, (1) diagonal X + 4 dots, (2) double-barred cross + dots."""
    idx = _pick_variant(3, rng, v)
    adv = float(rng.uniform(0.66, 0.80))
    cx, cy = adv * 0.50, 0.50
    r = min(adv * 0.36, 0.28)
    if idx == 0:
        strokes = [
            _s(_line(cx - r, cy, cx + r, cy)),
            _s(_line(cx, cy - r, cx, cy + r)),
            _dot(cx - r * 0.58, cy - r * 0.58),
            _dot(cx + r * 0.58, cy - r * 0.58),
            _dot(cx - r * 0.58, cy + r * 0.58),
            _dot(cx + r * 0.58, cy + r * 0.58),
        ]
        vid = "acetum_cross4"
    elif idx == 1:
        # St. Andrew's cross X with 4 dots in cardinal pockets!
        strokes = [
            _s(_line(cx - r * 0.85, cy - r * 0.85, cx + r * 0.85, cy + r * 0.85)),
            _s(_line(cx - r * 0.85, cy + r * 0.85, cx + r * 0.85, cy - r * 0.85)),
            _dot(cx, cy - r * 0.72),
            _dot(cx, cy + r * 0.72),
            _dot(cx - r * 0.75, cy),
            _dot(cx + r * 0.75, cy),
        ]
        vid = "acetum_diag4"
    else:
        # Double-stroked cross with tiny corner ticks
        strokes = [
            _s(_line(cx - r, cy, cx + r, cy)),
            _s(_line(cx, cy - r * 1.05, cx, cy + r * 1.05)),
            _s(_line(cx - r * 0.65, cy - r * 0.62, cx - r * 0.45, cy - r * 0.45), role="secondary"),
            _s(_line(cx + r * 0.45, cy - r * 0.62, cx + r * 0.65, cy - r * 0.45), role="secondary"),
            _s(_line(cx - r * 0.65, cy + r * 0.45, cx - r * 0.45, cy + r * 0.62), role="secondary"),
            _s(_line(cx + r * 0.45, cy + r * 0.45, cx + r * 0.65, cy + r * 0.62), role="secondary"),
        ]
        vid = "acetum_ticks"
    return GlyphStrokes("🜊", strokes, advance=adv, source="alchemical_strokes", variant_id=vid)


def _sym_oil(rng: np.random.Generator, v: int | None) -> GlyphStrokes:
    """🝆 Oil / Oleum: (0) 3 separate orbs inverted triangle, (1) upright 3-orb triangle, (2) continuous hurried clover loops."""
    idx = _pick_variant(3, rng, v)
    adv = float(rng.uniform(0.68, 0.82))
    r = min(adv * 0.16, 0.12)
    if idx == 0:
        strokes = [
            _s(_ellipse_pts(adv * 0.27, 0.36, r, r, n=14), closed=True),
            _s(_ellipse_pts(adv * 0.73, 0.36, r, r, n=14), closed=True),
            _s(_ellipse_pts(adv * 0.50, 0.66, r, r, n=14), closed=True),
        ]
        vid = "oil_3orb_inv"
    elif idx == 1:
        # Three tight orbs with tiny connecting hairlines
        strokes = [
            _s(_ellipse_pts(adv * 0.28, 0.38, r * 0.92, r * 0.92, n=14), closed=True),
            _s(_ellipse_pts(adv * 0.72, 0.38, r * 0.92, r * 0.92, n=14), closed=True),
            _s(_ellipse_pts(adv * 0.50, 0.65, r * 0.92, r * 0.92, n=14), closed=True),
            _s(_line(adv * 0.38, 0.42, adv * 0.62, 0.42), role="flourish"),
        ]
        vid = "oil_linked"
    else:
        # Hurried single-stroke 3-loop trefoil/clover (very fast laboratory shorthand!)
        pts = np.vstack([
            _ellipse_pts(adv * 0.28, 0.37, r * 0.95, r * 0.95, n=10, a0=0.0, span=1.9 * math.pi),
            _ellipse_pts(adv * 0.72, 0.37, r * 0.95, r * 0.95, n=10, a0=math.pi, span=1.9 * math.pi),
            _ellipse_pts(adv * 0.50, 0.66, r * 0.95, r * 0.95, n=10, a0=-0.5 * math.pi, span=1.9 * math.pi),
        ])
        strokes = [_s(pts, closed=False)]
        vid = "oil_clover"
    return GlyphStrokes("🝆", strokes, advance=adv, source="alchemical_strokes", variant_id=vid)


def _sym_sal_ammoniac(rng: np.random.Generator, v: int | None) -> GlyphStrokes:
    """✶ Sal ammoniac: (0) 6-spoke star, (1) 8-spoke star, (2) hurried asymmetric asterisk."""
    idx = _pick_variant(3, rng, v)
    adv = float(rng.uniform(0.66, 0.80))
    cx, cy = adv * 0.50, 0.50
    r = min(adv * 0.38, 0.30)
    n_spokes = 3 if idx in (0, 2) else 4
    base_ang = float(rng.uniform(-0.15, 0.15))
    strokes: list[Stroke] = []
    for k in range(n_spokes):
        ang = base_ang + k * math.pi / n_spokes + (float(rng.uniform(-0.12, 0.12)) if idx == 2 else 0.0)
        rk = r * (float(rng.uniform(0.85, 1.12)) if idx == 2 else 1.0)
        strokes.append(_s(_line(cx - rk * math.cos(ang), cy - rk * math.sin(ang), cx + rk * math.cos(ang), cy + rk * math.sin(ang)), role="secondary"))
    return GlyphStrokes("✶", strokes, advance=adv, source="alchemical_strokes", variant_id=f"star_{n_spokes*2}")


def _sym_apothecary(ch: str, rng: np.random.Generator, v: int | None) -> GlyphStrokes:
    """Multi-topology historical 16c apothecary weights & recipe marks (`℞ ʒ ℥ ℈ ℔`)."""
    if ch == "℞":
        idx = _pick_variant(3, rng, v)
        adv = float(rng.uniform(0.66, 0.82))
        if idx == 0:
            # Classic Chancery barred R
            stem = _s(_line(adv * 0.22, 0.14, adv * 0.20, 0.84))
            bowl = _s(_curve([(adv * 0.14, 0.17), (adv * 0.58, 0.15), (adv * 0.66, 0.33), (adv * 0.48, 0.49), (adv * 0.21, 0.49)]))
            leg = _s(_curve([(adv * 0.34, 0.49), (adv * 0.56, 0.68), (adv * 0.84, 0.86)]))
            slash = _s(_line(adv * 0.56, 0.84, adv * 0.86, 0.58), role="bar")
            return GlyphStrokes(ch, [stem, bowl, leg, slash], advance=adv, source="alchemical_strokes", variant_id="rx_classic")
        if idx == 1:
            # Sweeping cursive single-body R with long diagonal slash
            body = _s(_curve([
                (adv * 0.20, 0.84), (adv * 0.24, 0.14), (adv * 0.62, 0.16),
                (adv * 0.64, 0.38), (adv * 0.26, 0.48), (adv * 0.66, 0.78), (adv * 0.88, 0.82),
            ]))
            slash = _s(_line(adv * 0.52, 0.86, adv * 0.86, 0.52), role="bar")
            return GlyphStrokes(ch, [body, slash], advance=adv, source="alchemical_strokes", variant_id="rx_cursive")
        # Double-slashed formal medical Recipe R
        stem = _s(_line(adv * 0.22, 0.14, adv * 0.22, 0.82))
        bowl = _s(_curve([(adv * 0.22, 0.16), (adv * 0.62, 0.16), (adv * 0.64, 0.38), (adv * 0.22, 0.48)]))
        leg = _s(_line(adv * 0.36, 0.48, adv * 0.82, 0.84, bend=0.04))
        s1 = _s(_line(adv * 0.54, 0.82, adv * 0.78, 0.58), role="bar")
        s2 = _s(_line(adv * 0.64, 0.86, adv * 0.88, 0.62), role="bar")
        return GlyphStrokes(ch, [stem, bowl, leg, s1, s2], advance=adv, source="alchemical_strokes", variant_id="rx_double")

    if ch == "ʒ":
        idx = _pick_variant(3, rng, v)
        adv = float(rng.uniform(0.50, 0.64))
        if idx == 0:
            body = _s(_curve([
                (adv * 0.18, 0.26), (adv * 0.72, 0.22), (adv * 0.36, 0.46),
                (adv * 0.76, 0.56), (adv * 0.68, 0.76), (adv * 0.24, 0.88),
            ]))
            return GlyphStrokes(ch, [body], advance=adv, source="alchemical_strokes", variant_id="dram_cursive")
        if idx == 1:
            # Looped descender tail dram (classic 16c German medical receipts!)
            body = _s(_curve([
                (adv * 0.20, 0.24), (adv * 0.70, 0.24), (adv * 0.34, 0.44),
                (adv * 0.74, 0.54), (adv * 0.56, 0.84), (adv * 0.26, 0.90),
                (adv * 0.22, 0.78), (adv * 0.52, 0.72),
            ]))
            return GlyphStrokes(ch, [body], advance=adv, source="alchemical_strokes", variant_id="dram_loop_tail")
        # Angular Z-top dram
        top = _s(_pts([(adv * 0.16, 0.24), (adv * 0.74, 0.24), (adv * 0.34, 0.48)]))
        low = _s(_curve([(adv * 0.34, 0.48), (adv * 0.76, 0.54), (adv * 0.66, 0.78), (adv * 0.24, 0.88)]))
        return GlyphStrokes(ch, [top, low], advance=adv, source="alchemical_strokes", variant_id="dram_angular")

    if ch == "℥":
        idx = _pick_variant(3, rng, v)
        adv = float(rng.uniform(0.54, 0.68))
        if idx == 0:
            # Classic ounce: double upper wave over dram belly
            body = _s(_curve([
                (adv * 0.16, 0.26), (adv * 0.42, 0.14), (adv * 0.72, 0.26),
                (adv * 0.36, 0.46), (adv * 0.76, 0.58), (adv * 0.64, 0.80), (adv * 0.22, 0.88),
            ]))
            crest = _s(_curve([(adv * 0.14, 0.24), (adv * 0.36, 0.10), (adv * 0.60, 0.18), (adv * 0.82, 0.12)]), role="secondary")
            return GlyphStrokes(ch, [crest, body], advance=adv, source="alchemical_strokes", variant_id="ounce_crest")
        if idx == 1:
            # Single continuous tall 3-humped ounce flourish!
            body = _s(_curve([
                (adv * 0.20, 0.14), (adv * 0.74, 0.16), (adv * 0.32, 0.34),
                (adv * 0.74, 0.42), (adv * 0.34, 0.56), (adv * 0.76, 0.68),
                (adv * 0.54, 0.86), (adv * 0.20, 0.88),
            ]))
            return GlyphStrokes(ch, [body], advance=adv, source="alchemical_strokes", variant_id="ounce_triple_hump")
        body = _s(_curve([
            (adv * 0.18, 0.30), (adv * 0.70, 0.28), (adv * 0.36, 0.50),
            (adv * 0.76, 0.60), (adv * 0.62, 0.84), (adv * 0.24, 0.88),
        ]))
        cap = _s(_curve([(adv * 0.16, 0.16), (adv * 0.48, 0.22), (adv * 0.80, 0.14)]), role="bar")
        return GlyphStrokes(ch, [cap, body], advance=adv, source="alchemical_strokes", variant_id="ounce_cap")

    if ch == "℈":
        idx = _pick_variant(2, rng, v)
        adv = float(rng.uniform(0.56, 0.70))
        if idx == 0:
            # Classic scruple: barred inverted-E / C-arch
            body = _s(_curve([
                (adv * 0.78, 0.24), (adv * 0.36, 0.20), (adv * 0.18, 0.50),
                (adv * 0.36, 0.80), (adv * 0.78, 0.76),
            ]))
            bar = _s(_line(adv * 0.20, 0.50, adv * 0.72, 0.49), role="bar")
            return GlyphStrokes(ch, [body, bar], advance=adv, source="alchemical_strokes", variant_id="scruple_e")
        # Cursive hooked scruple (looks like a barred 3 reversed)
        body = _s(_curve([
            (adv * 0.76, 0.22), (adv * 0.30, 0.26), (adv * 0.24, 0.48),
            (adv * 0.66, 0.50), (adv * 0.24, 0.56), (adv * 0.32, 0.80), (adv * 0.78, 0.78),
        ]))
        return GlyphStrokes(ch, [body], advance=adv, source="alchemical_strokes", variant_id="scruple_cursive")

    # ℔ Pound / Libra
    idx = _pick_variant(3, rng, v)
    adv = float(rng.uniform(0.68, 0.84))
    if idx == 0:
        l_st = _s(_curve([(adv * 0.24, 0.14), (adv * 0.22, 0.76), (adv * 0.38, 0.82)]))
        b_st = _s(_curve([
            (adv * 0.50, 0.16), (adv * 0.48, 0.80), (adv * 0.78, 0.76),
            (adv * 0.80, 0.54), (adv * 0.50, 0.52),
        ]))
        bar = _s(_line(adv * 0.10, 0.34, adv * 0.86, 0.32), role="bar")
        return GlyphStrokes(ch, [l_st, b_st, bar], advance=adv, source="alchemical_strokes", variant_id="lb_classic")
    if idx == 1:
        # Looped continuous lb ligature with slashing top bar!
        lig = _s(_curve([
            (adv * 0.18, 0.44), (adv * 0.32, 0.12), (adv * 0.22, 0.78),
            (adv * 0.46, 0.78), (adv * 0.58, 0.14), (adv * 0.50, 0.80),
            (adv * 0.80, 0.76), (adv * 0.78, 0.54), (adv * 0.52, 0.54),
        ]))
        bar = _s(_line(adv * 0.12, 0.34, adv * 0.88, 0.30), role="bar")
        return GlyphStrokes(ch, [lig, bar], advance=adv, source="alchemical_strokes", variant_id="lb_cursive")
    # Double-crossed lb
    l_st = _s(_line(adv * 0.24, 0.14, adv * 0.22, 0.80))
    b_st = _s(_curve([(adv * 0.50, 0.14), (adv * 0.48, 0.80), (adv * 0.78, 0.74), (adv * 0.74, 0.50), (adv * 0.49, 0.50)]))
    b1 = _s(_line(adv * 0.10, 0.30, adv * 0.86, 0.28), role="bar")
    b2 = _s(_line(adv * 0.12, 0.42, adv * 0.84, 0.40), role="bar")
    return GlyphStrokes(ch, [l_st, b_st, b1, b2], advance=adv, source="alchemical_strokes", variant_id="lb_double_bar")


def _sym_remaining(ch: str, rng: np.random.Generator, v: int | None) -> GlyphStrokes:
    """Multi-topology builders for remaining reagents, apparatus, zodiac & archival marks."""
    adv = float(rng.uniform(0.62, 0.78))
    cx = adv * 0.50

    if ch == "♉":  # Taurus
        idx = _pick_variant(2, rng, v)
        cy, rx, ry = 0.60, adv * 0.28, 0.19
        orb = _s(_ellipse_pts(cx, cy, rx, ry, n=16), closed=True)
        h_y = 0.16 if idx == 0 else 0.20
        horns = _s(_curve([
            (cx - rx * 1.18, h_y), (cx - rx * 0.55, cy - ry), (cx, cy - ry * 0.96),
            (cx + rx * 0.55, cy - ry), (cx + rx * 1.18, h_y),
        ]))
        return GlyphStrokes(ch, [horns, orb], advance=adv, source="alchemical_strokes", variant_id=f"taurus_v{idx}")

    if ch == "🜗":  # Aqua fortis (V/F ligature)
        idx = _pick_variant(2, rng, v)
        if idx == 0:
            v_st = _s(_pts([(adv * 0.12, 0.22), (adv * 0.42, 0.82), (adv * 0.68, 0.22)]))
            b1 = _s(_line(adv * 0.52, 0.22, adv * 0.90, 0.20), role="bar")
            b2 = _s(_line(adv * 0.46, 0.50, adv * 0.84, 0.48), role="bar")
        else:
            v_st = _s(_curve([(adv * 0.14, 0.20), (adv * 0.40, 0.84), (adv * 0.64, 0.20), (adv * 0.90, 0.20)]))
            b1 = _s(_line(adv * 0.44, 0.50, adv * 0.82, 0.48), role="bar")
            b2 = _s(_line(adv * 0.10, 0.20, adv * 0.26, 0.20), role="flourish")
        return GlyphStrokes(ch, [v_st, b1, b2], advance=adv, source="alchemical_strokes", variant_id=f"aqfortis_v{idx}")

    if ch == "🜿":  # Tartar / Weinstein: crisp square over cross (distinct from round Venus!)
        idx = _pick_variant(2, rng, v)
        x0, x1, y0, y1 = adv * 0.18, adv * 0.82, 0.15, 0.50
        if idx == 0:
            box = _s(_pts([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]), closed=True)
            stem = _s(_line(cx, y1, cx, 0.88))
            bar = _s(_line(adv * 0.22, 0.70, adv * 0.78, 0.70), role="bar")
            return GlyphStrokes(ch, [box, stem, bar], advance=adv, source="alchemical_strokes", variant_id="tartar_box_closed")
        # 4 distinct calligraphic strokes for crisp rectangular corners!
        strokes = [
            _s(_line(x0, y0, x1, y0)),
            _s(_line(x1, y0, x1, y1)),
            _s(_line(x1, y1, x0, y1)),
            _s(_line(x0, y1, x0, y0)),
            _s(_line(cx, y1, cx, 0.89)),
            _s(_line(adv * 0.20, 0.70, adv * 0.80, 0.69), role="bar"),
        ]
        return GlyphStrokes(ch, strokes, advance=adv, source="alchemical_strokes", variant_id="tartar_box_4stroke")

    if ch == "🜮":  # Crucible / Tiegel
        idx = _pick_variant(2, rng, v)
        x0, x1, y0, y1 = adv * 0.18, adv * 0.82, 0.22, 0.76
        box = _s(_pts([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]), closed=True)
        if idx == 0:
            st1 = _s(_line(cx, y0, cx, y1), role="bar")
            st2 = _s(_line(x0, 0.49, x1, 0.49), role="bar")
            return GlyphStrokes(ch, [box, st1, st2], advance=adv, source="alchemical_strokes", variant_id="crucible_cross")
        # Open-top crucible cup with cross inside
        cup = _s(_pts([(x0, y0), (x0, y1), (x1, y1), (x1, y0)]))
        st1 = _s(_line(cx, y0, cx, y1), role="bar")
        st2 = _s(_line(x0, 0.49, x1, 0.49), role="bar")
        return GlyphStrokes(ch, [cup, st1, st2], advance=adv, source="alchemical_strokes", variant_id="crucible_open")

    if ch == "🜺":  # Arsenic: spectacles / twin connected ovals
        idx = _pick_variant(2, rng, v)
        rx, ry = adv * 0.21, 0.18
        if idx == 0:
            c1 = _s(_ellipse_pts(adv * 0.28, 0.52, rx, ry, n=14), closed=True)
            c2 = _s(_ellipse_pts(adv * 0.72, 0.52, rx, ry, n=14), closed=True)
            br = _s(_line(adv * 0.46, 0.52, adv * 0.54, 0.52))
            return GlyphStrokes(ch, [c1, c2, br], advance=adv, source="alchemical_strokes", variant_id="arsenic_twin")
        # Continuous figure-8 infinity-style arsenic!
        t = np.linspace(0.0, 2.0 * math.pi, 36, dtype=np.float32)
        px = cx + adv * 0.36 * np.sin(t)
        py = 0.52 + 0.18 * np.sin(2.0 * t)
        return GlyphStrokes(ch, [_s(np.stack([px, py], axis=1), closed=True)], advance=adv, source="alchemical_strokes", variant_id="arsenic_inf")

    if ch == "🜓":  # Cinnabar / Zinnober
        idx = _pick_variant(2, rng, v)
        body = _s(_curve([(adv * 0.20, 0.22), (adv * 0.78, 0.22), (adv * 0.34, 0.48), (adv * 0.80, 0.56), (adv * 0.22, 0.82)]))
        stem = _s(_line(cx, 0.14, cx, 0.88), role="bar")
        strokes = [body, stem]
        if idx == 1:
            strokes.append(_s(_line(adv * 0.30, 0.16, adv * 0.70, 0.16), role="flourish"))
        return GlyphStrokes(ch, strokes, advance=adv, source="alchemical_strokes", variant_id=f"cinnabar_v{idx}")

    if ch == "🜞":  # Alum / Alaun: omega-like open-bottom arch with feet
        idx = _pick_variant(2, rng, v)
        arch = _s(_curve([
            (adv * 0.10, 0.74), (adv * 0.30, 0.74), (adv * 0.22, 0.34),
            (cx, 0.18), (adv * 0.78, 0.34), (adv * 0.70, 0.74), (adv * 0.90, 0.74),
        ]))
        strokes = [arch]
        if idx == 1:
            strokes.append(_s(_line(adv * 0.18, 0.84, adv * 0.82, 0.84), role="bar"))
        return GlyphStrokes(ch, strokes, advance=adv, source="alchemical_strokes", variant_id=f"alum_v{idx}")

    if ch == "🜸":  # Verdigris / Grünspan
        idx = _pick_variant(2, rng, v)
        cy, rx, ry = 0.62, adv * 0.27, 0.19
        orb = _s(_ellipse_pts(cx, cy, rx, ry, n=16), closed=True)
        v_st = _s(_line(cx, 0.14, cx, cy + ry), role="secondary")
        h_in = _s(_line(cx - rx, cy, cx + rx, cy), role="bar")
        h_top = _s(_line(cx - rx * 0.90, 0.26, cx + rx * 0.90, 0.26), role="bar")
        strokes = [orb, v_st, h_in, h_top]
        if idx == 1:
            strokes.extend([_dot(cx - rx * 0.6, 0.38), _dot(cx + rx * 0.6, 0.38)])
        return GlyphStrokes(ch, strokes, advance=adv, source="alchemical_strokes", variant_id=f"verdigris_v{idx}")

    if ch == "🝁":  # Quicklime / Calx viva
        idx = _pick_variant(2, rng, v)
        arc = _s(_curve([(adv * 0.78, 0.22), (adv * 0.42, 0.18), (adv * 0.18, 0.50), (adv * 0.42, 0.82), (adv * 0.78, 0.76)]))
        bar = _s(_line(adv * 0.20, 0.50, adv * (0.86 if idx == 0 else 0.72), 0.50), role="bar")
        return GlyphStrokes(ch, [arc, bar], advance=adv, source="alchemical_strokes", variant_id=f"quicklime_v{idx}")

    if ch == "🝉":  # Alembic
        idx = _pick_variant(2, rng, v)
        if idx == 0:
            body = _s(_ellipse_pts(adv * 0.34, 0.62, adv * 0.22, 0.19, n=16), closed=True)
            s1 = _s(_line(adv * 0.48, 0.48, adv * 0.88, 0.20))
            s2 = _s(_line(adv * 0.34, 0.42, adv * 0.76, 0.14), role="secondary")
            return GlyphStrokes(ch, [body, s1, s2], advance=adv, source="alchemical_strokes", variant_id="alembic_double")
        # Single-spout retort alembic!
        body = _s(_curve([
            (adv * 0.50, 0.50), (adv * 0.30, 0.44), (adv * 0.14, 0.62),
            (adv * 0.32, 0.82), (adv * 0.54, 0.66), (adv * 0.50, 0.50), (adv * 0.88, 0.18),
        ]))
        return GlyphStrokes(ch, [body], advance=adv, source="alchemical_strokes", variant_id="alembic_retort")

    if ch == "🝊":  # Balneum Mariae (MB ligature)
        idx = _pick_variant(2, rng, v)
        m_st = _s(_pts([(adv * 0.10, 0.82), (adv * 0.14, 0.20), (adv * 0.36, 0.54), (adv * 0.56, 0.20), (adv * 0.54, 0.82)]))
        b_st = _s(_curve([
            (adv * 0.56, 0.22), (adv * 0.84, 0.28), (adv * 0.78, 0.48), (adv * 0.55, 0.50),
            (adv * 0.86, 0.62), (adv * 0.78, 0.82), (adv * 0.54, 0.82),
        ]), role="secondary")
        strokes = [m_st, b_st]
        if idx == 1:
            strokes.append(_s(_line(adv * 0.08, 0.82, adv * 0.22, 0.82), role="flourish"))
        return GlyphStrokes(ch, strokes, advance=adv, source="alchemical_strokes", variant_id=f"bm_v{idx}")

    if ch == "🝤":  # Day & Night
        idx = _pick_variant(2, rng, v)
        r = min(adv * 0.15, 0.12)
        c1 = _s(_ellipse_pts(adv * 0.22, 0.52, r, r, n=14), closed=True)
        c2 = _s(_ellipse_pts(adv * 0.78, 0.52, r, r, n=14), closed=True)
        br = _s(_line(adv * 0.35, 0.52, adv * 0.65, 0.52))
        strokes = [c1, c2, br]
        if idx == 1:
            strokes.append(_dot(adv * 0.22, 0.52))
        return GlyphStrokes(ch, strokes, advance=adv, source="alchemical_strokes", variant_id=f"daynight_v{idx}")

    if ch in ("🝮", "🝯"):  # Sublimate (up) / Precipitate (down)
        idx = _pick_variant(2, rng, v)
        up = ch == "🝮"
        if up:
            stem = _s(_line(cx, 0.86, cx, 0.16))
            head = _s(_pts([(adv * 0.22, 0.40), (cx, 0.16), (adv * 0.78, 0.40)]))
            bars = [_s(_line(adv * 0.22, 0.66, adv * 0.78, 0.66), role="bar")]
            if idx == 1:
                bars.append(_s(_line(adv * 0.26, 0.76, adv * 0.74, 0.76), role="bar"))
        else:
            stem = _s(_line(cx, 0.16, cx, 0.84))
            head = _s(_pts([(adv * 0.22, 0.60), (cx, 0.84), (adv * 0.78, 0.60)]))
            bars = [_s(_line(adv * 0.22, 0.36, adv * 0.78, 0.36), role="bar")]
            if idx == 1:
                bars.append(_s(_line(adv * 0.26, 0.26, adv * 0.74, 0.26), role="bar"))
        return GlyphStrokes(ch, [stem, head] + bars, advance=adv, source="alchemical_strokes", variant_id=f"subprec_v{idx}")

    if ch == "♈":  # Aries / Calcination
        idx = _pick_variant(2, rng, v)
        h1 = _s(_curve([(adv * 0.12, 0.36), (adv * 0.24, 0.16), (adv * 0.46, 0.32), (cx, 0.86)]))
        h2 = _s(_curve([(adv * 0.88, 0.36), (adv * 0.76, 0.16), (adv * 0.54, 0.32), (cx, 0.86)]))
        if idx == 1:
            return GlyphStrokes(ch, [h1, h2], advance=adv * 0.92, source="alchemical_strokes", variant_id="aries_narrow")
        return GlyphStrokes(ch, [h1, h2], advance=adv, source="alchemical_strokes", variant_id="aries_classic")

    if ch == "♋":  # Cancer / Solution
        idx = _pick_variant(2, rng, v)
        r = min(adv * 0.15, 0.11)
        if idx == 0:
            s1 = _s(_ellipse_pts(adv * 0.26, 0.36, r, r, n=14), closed=True)
            a1 = _s(_curve([(adv * 0.34, 0.24), (adv * 0.68, 0.23), (adv * 0.86, 0.36)]))
            s2 = _s(_ellipse_pts(adv * 0.74, 0.66, r, r, n=14), closed=True)
            a2 = _s(_curve([(adv * 0.66, 0.78), (adv * 0.32, 0.79), (adv * 0.14, 0.66)]))
            return GlyphStrokes(ch, [s1, a1, s2, a2], advance=adv, source="alchemical_strokes", variant_id="cancer_classic")
        # Continuous 6-and-9 opposing spiral strokes
        st1 = _s(np.vstack([_ellipse_pts(adv * 0.26, 0.38, r, r, n=12, a0=0.4, span=1.8 * math.pi), _pts([(adv * 0.54, 0.24), (adv * 0.86, 0.34)])]))
        st2 = _s(np.vstack([_ellipse_pts(adv * 0.74, 0.64, r, r, n=12, a0=3.5, span=1.8 * math.pi), _pts([(adv * 0.46, 0.78), (adv * 0.14, 0.68)])]))
        return GlyphStrokes(ch, [st1, st2], advance=adv, source="alchemical_strokes", variant_id="cancer_continuous")

    if ch == "♌":  # Leo / Digestion
        idx = _pick_variant(2, rng, v)
        r = min(adv * 0.15, 0.11)
        if idx == 0:
            orb = _s(_ellipse_pts(adv * 0.24, 0.62, r, r, n=14), closed=True)
            tail = _s(_curve([(adv * 0.32, 0.52), (adv * 0.46, 0.20), (adv * 0.74, 0.24), (adv * 0.66, 0.76), (adv * 0.86, 0.82)]))
            return GlyphStrokes(ch, [orb, tail], advance=adv, source="alchemical_strokes", variant_id="leo_classic")
        body = _s(np.vstack([
            _ellipse_pts(adv * 0.24, 0.62, r, r, n=12, a0=0.2, span=1.85 * math.pi),
            _curve([(adv * 0.34, 0.50), (adv * 0.50, 0.18), (adv * 0.76, 0.26), (adv * 0.64, 0.80), (adv * 0.88, 0.76)]),
        ]))
        return GlyphStrokes(ch, [body], advance=adv, source="alchemical_strokes", variant_id="leo_continuous")

    if ch == "♎":  # Libra / Sublimation
        idx = _pick_variant(2, rng, v)
        base = _s(_line(adv * 0.12, 0.80, adv * 0.88, 0.80))
        arch = _s(_curve([
            (adv * 0.12, 0.62), (adv * 0.34, 0.62), (adv * 0.26, 0.34),
            (cx, 0.20), (adv * 0.74, 0.34), (adv * 0.66, 0.62), (adv * 0.88, 0.62),
        ]))
        strokes = [arch, base]
        if idx == 1:
            arch2 = _s(_curve([(adv * 0.14, 0.56), (adv * 0.34, 0.56), (adv * 0.28, 0.30), (cx, 0.18), (adv * 0.72, 0.30), (adv * 0.66, 0.56), (adv * 0.86, 0.56)]))
            strokes = [arch2, base]
        return GlyphStrokes(ch, strokes, advance=adv, source="alchemical_strokes", variant_id=f"libra_v{idx}")

    if ch == "♑":  # Capricorn / Fermentation
        idx = _pick_variant(2, rng, v)
        if idx == 0:
            body = _s(_curve([
                (adv * 0.12, 0.28), (adv * 0.32, 0.74), (adv * 0.54, 0.26),
                (adv * 0.68, 0.62), (adv * 0.84, 0.52), (adv * 0.76, 0.84), (adv * 0.52, 0.86),
            ]))
            return GlyphStrokes(ch, [body], advance=adv, source="alchemical_strokes", variant_id="capricorn_loop")
        v_st = _s(_pts([(adv * 0.12, 0.24), (adv * 0.34, 0.76), (adv * 0.56, 0.26)]))
        tail = _s(_curve([(adv * 0.56, 0.26), (adv * 0.74, 0.56), (adv * 0.88, 0.48), (adv * 0.78, 0.82), (adv * 0.50, 0.88)]))
        return GlyphStrokes(ch, [v_st, tail], advance=adv, source="alchemical_strokes", variant_id="capricorn_sharp")

    if ch == "♒":  # Aquarius / Water
        idx = _pick_variant(2, rng, v)
        strokes: list[Stroke] = []
        n_peaks = 5 if idx == 0 else 4
        for y_off in (0.38, 0.64):
            xs = np.linspace(adv * 0.10, adv * 0.90, n_peaks + 1, dtype=np.float32)
            ys = np.array([y_off + (0.07 if k % 2 == 0 else -0.07) for k in range(n_peaks + 1)], dtype=np.float32)
            pts = np.stack([xs, ys], axis=1)
            strokes.append(_s(pts if idx == 0 else chaikin_subdivide(pts, iterations=1)))
        return GlyphStrokes(ch, strokes, advance=adv, source="alchemical_strokes", variant_id=f"aquarius_v{idx}")

    if ch == "§":  # Section sign
        idx = _pick_variant(2, rng, v)
        if idx == 0:
            s1 = _s(_curve([(adv * 0.68, 0.18), (adv * 0.36, 0.16), (adv * 0.30, 0.34), (adv * 0.66, 0.54), (adv * 0.58, 0.76), (adv * 0.28, 0.76)]))
            s2 = _s(_curve([(adv * 0.66, 0.30), (adv * 0.32, 0.44), (adv * 0.30, 0.64), (adv * 0.66, 0.84), (adv * 0.40, 0.90), (adv * 0.24, 0.82)]), role="secondary")
            return GlyphStrokes(ch, [s1, s2], advance=adv * 0.85, source="alchemical_strokes", variant_id="section_double")
        # Single continuous cursive Chancery §
        body = _s(_curve([
            (adv * 0.70, 0.18), (adv * 0.34, 0.16), (adv * 0.26, 0.34), (adv * 0.68, 0.52),
            (adv * 0.66, 0.66), (adv * 0.30, 0.50), (adv * 0.28, 0.68), (adv * 0.66, 0.84), (adv * 0.28, 0.88),
        ]))
        return GlyphStrokes(ch, [body], advance=adv * 0.85, source="alchemical_strokes", variant_id="section_continuous")

    if ch == "¶":  # Pilcrow
        idx = _pick_variant(2, rng, v)
        bowl = _s(_curve([(adv * 0.48, 0.16), (adv * 0.18, 0.20), (adv * 0.16, 0.42), (adv * 0.48, 0.46)]))
        st1 = _s(_line(adv * 0.48, 0.16, adv * 0.46, 0.86))
        st2 = _s(_line(adv * 0.66, 0.16, adv * 0.64, 0.86))
        if idx == 1:
            # Classic medieval rubricated C-pilcrow with vertical slash!
            c_bow = _s(_curve([(adv * 0.74, 0.20), (adv * 0.36, 0.16), (adv * 0.18, 0.46), (adv * 0.36, 0.80), (adv * 0.74, 0.76)]))
            v_bar = _s(_line(adv * 0.42, 0.14, adv * 0.38, 0.88), role="secondary")
            return GlyphStrokes(ch, [c_bow, v_bar], advance=adv * 0.85, source="alchemical_strokes", variant_id="pilcrow_medieval_c")
        return GlyphStrokes(ch, [bowl, st1, st2], advance=adv * 0.85, source="alchemical_strokes", variant_id="pilcrow_double")

    if ch == "†":  # Dagger / Obelisk
        idx = _pick_variant(2, rng, v)
        st = _s(_line(cx, 0.12, cx, 0.88))
        bar = _s(_line(adv * 0.22, 0.34, adv * 0.78, 0.34), role="bar")
        if idx == 1:
            # Double-barred / serifed cross obelisk
            b2 = _s(_line(adv * 0.32, 0.52, adv * 0.68, 0.52), role="flourish")
            return GlyphStrokes(ch, [st, bar, b2], advance=adv * 0.75, source="alchemical_strokes", variant_id="dagger_double")
        return GlyphStrokes(ch, [st, bar], advance=adv * 0.75, source="alchemical_strokes", variant_id="dagger_simple")

    raise KeyError(f"Unsupported procedural alchemical/archival symbol: {ch!r}")


_VARIANT_COUNTS: dict[str, int] = {
    "☉": 4, "☽": 3, "☾": 3, "☿": 4, "♀": 3, "♁": 3, "♂": 4, "♃": 3, "♄": 3,
    "🜂": 3, "🜁": 3, "🜄": 3, "🜃": 3, "🜍": 4, "🜔": 3, "🜕": 3, "🜖": 3,
    "🜊": 3, "🝆": 3, "✶": 3, "℞": 3, "ʒ": 3, "℥": 3, "℈": 2, "℔": 3,
    "♉": 2, "🜗": 2, "🜿": 2, "🜮": 2, "🜺": 2, "🜓": 2, "🜞": 2, "🜸": 2,
    "🝁": 2, "🝉": 2, "🝊": 2, "🝤": 2, "🝮": 2, "🝯": 2, "♈": 2, "♋": 2,
    "♌": 2, "♎": 2, "♑": 2, "♒": 2, "§": 2, "¶": 2, "†": 2,
}


def get_alchemical_variant_count(ch: str) -> int:
    """Return the number of distinct historical ductus topologies implemented for `ch`."""
    return _VARIANT_COUNTS.get(ch, 0)


def build_alchemical_stroke_glyph(
    ch: str,
    rng: np.random.Generator,
    *,
    variant_idx: int | None = None,
) -> GlyphStrokes:
    """Generate a multi-topology `GlyphStrokes` object for any supported alchemical/apothecary symbol."""
    if ch == "☉":
        return _sym_sol(rng, variant_idx)
    if ch in ("☽", "☾"):
        return _sym_luna(ch, rng, variant_idx)
    if ch == "☿":
        return _sym_mercury(rng, variant_idx)
    if ch == "♀":
        return _sym_venus(rng, variant_idx)
    if ch == "♁":
        return _sym_antimony(rng, variant_idx)
    if ch == "♂":
        return _sym_mars(rng, variant_idx)
    if ch == "♃":
        return _sym_jupiter(rng, variant_idx)
    if ch == "♄":
        return _sym_saturn(rng, variant_idx)
    if ch in ("🜂", "🜁", "🜄", "🜃"):
        return _sym_element_tri(ch, rng, variant_idx)
    if ch == "🜍":
        return _sym_sulfur(rng, variant_idx)
    if ch in ("🜔", "🜕", "🜖"):
        return _sym_salts(ch, rng, variant_idx)
    if ch == "🜊":
        return _sym_vinegar(rng, variant_idx)
    if ch == "🝆":
        return _sym_oil(rng, variant_idx)
    if ch == "✶":
        return _sym_sal_ammoniac(rng, variant_idx)
    if ch in APOTHECARY_CORE_SYMBOLS:
        return _sym_apothecary(ch, rng, variant_idx)
    return _sym_remaining(ch, rng, variant_idx)


def build_alchemical_stroke_bank(
    *,
    seed: int = 1604,
) -> StrokeFontBank:
    """Build a `StrokeFontBank` containing all distinct historical topologies for all 48 symbols."""
    rng = np.random.default_rng(seed)
    bank = StrokeFontBank(
        name="rediscover_alchemical_16c_multi_ductus",
        source_type="procedural_alchemical",
        license_str="Apache-2.0",
        default_advance=0.68,
        baseline_y=0.76,
    )
    for ch in ALL_STROKE_SYMBOLS:
        nv = max(1, get_alchemical_variant_count(ch))
        for vi in range(nv):
            bank.add_glyph(build_alchemical_stroke_glyph(ch, rng, variant_idx=vi))
    return bank


def render_alchemical_symbol_mask(
    ch: str,
    target_h: int,
    rng: np.random.Generator,
    *,
    scribe: VirtualScribe | None = None,
    variant_idx: int | None = None,
    supersample: int = 2,
) -> np.ndarray:
    """Render a multi-topology alchemical/apothecary symbol through the Virtual Scribe quill engine."""
    scr = scribe if scribe is not None else sample_virtual_scribe(rng)
    g = build_alchemical_stroke_glyph(ch, rng, variant_idx=variant_idx)
    return render_glyph_strokes(g, target_h=target_h, scribe=scr, rng=rng, perturb=True, supersample=supersample, tight_crop=True)
