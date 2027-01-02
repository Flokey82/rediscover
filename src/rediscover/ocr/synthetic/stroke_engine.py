"""Vector Stroke, Virtual Quill Nib & Universal Font-to-Stroke Handwriting Engine (Apache-2.0).

Clean-room, zero-extra-dependency (pure NumPy / OpenCV / Pillow / stdlib) stroke-level handwriting
engine for Rediscover Synth Lab. Bridges three complementary vector representations into one unified
calligraphic rendering pipeline:

  1. **Procedural & Single-Line Vector Strokes** (`Stroke`, `GlyphStrokes`):
     Ordered 1D pen trajectories with optional pressure profiles and semantic roles (`primary`,
     `secondary`, `bar`, `dot`, `flourish`), supporting both hand-crafted multi-topology historical
     symbols (`alchemical_strokes.py`) and standard W3C SVG single-line plotter fonts (e.g., Public
     Domain Hershey and SIL OFL-1.1 Evil Mad Scientist `EMS` fonts via `load_svg_stroke_font`).
  2. **Universal Outline Font -> Centerline Skeletonizer** (`extract_ttf_skeleton_glyph`,
     `StrokeFontBank.from_ttf`):
     Converts ANY `.ttf` / `.otf` font and ANY Unicode script (Latin, Fraktur/Kurrent, Greek,
     Hebrew, Arabic, Coptic, Cyrillic, Symbols) into clean, pruned, tangent-stitched 1D pen
     strokes via vectorized Zhang-Suen morphological thinning, distance-transform radius capture,
     radius-proportional serif-spur pruning, and junction tangent-continuity stitching — cacheable
     as compact JSON stroke banks.
  3. **Native TrueType Vector Outline Nudger** (`extract_ttf_outline_contours`,
     `render_nudged_ttf_glyph`, `render_nudged_ttf_line`):
     Pure-Python `.ttf` (`cmap` + `loca` + `glyf`, simple & compound glyphs) quadratic Bezier
     contour extractor with spatially correlated hand-drift perturbation (preventing double-wall
     stroke pinching) and optional letterpress/woodcut edge irregularity.

All 1D stroke sources render through the **Virtual Scribe** (`VirtualScribe` + `VIRTUAL_SCRIBES`):
  - Exact 2x-supersampled oriented broad-edge chisel-nib polygon sweeping (`broad_quill`,
    `worn_reed`) with natural thick-downstroke / hairline-upstroke shading, plus pressure-sensitive
    `pointed_quill` and `monoline_stylus` nibs.
  - Page-consistent + per-glyph-random handwriting kinematics: coherent spatial drift, per-stroke
    slip, hurried spring-damper corner rounding, pen-landing/lift overshoot & loop-gap variation,
    micro-tremor, corner ink pooling, cyclic quill ink depletion across lines, and italic slant.
"""

from __future__ import annotations

import json
import math
import re
import struct
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# 1. Core Vector Stroke & Virtual Scribe Data Model
# ---------------------------------------------------------------------------


@dataclass
class Stroke:
    """A single pen-down trajectory in normalized em-square coordinates.

    Coordinate convention:
      - `y = 0.0` at top of em-box (ascender cap), `y = baseline_y` (~0.76) at baseline,
        `y = 1.0` at bottom of em-box (descender).
      - `x` typically spans `[0.0, advance]`.
    """

    points: np.ndarray  # (N, 2) float32
    pressure: np.ndarray | None = None  # optional (N,) float32 multiplier (~0.3..1.6)
    role: str = "primary"  # "primary" | "secondary" | "bar" | "dot" | "flourish"
    closed: bool = False
    is_dot: bool = False
    source_radii: np.ndarray | None = None  # optional normalized half-width from skeleton DT

    def __post_init__(self) -> None:
        arr = np.asarray(self.points, dtype=np.float32)
        if arr.ndim == 1 and arr.size == 2:
            arr = arr.reshape(1, 2)
        elif arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Stroke points must have shape (N, 2), got {arr.shape}")
        self.points = arr
        if self.pressure is not None:
            p = np.asarray(self.pressure, dtype=np.float32).reshape(-1)
            if len(p) != len(self.points):
                p = np.interp(
                    np.linspace(0.0, 1.0, len(self.points)),
                    np.linspace(0.0, 1.0, max(1, len(p))),
                    p if len(p) > 0 else np.ones(1, dtype=np.float32),
                ).astype(np.float32)
            self.pressure = p
        if self.source_radii is not None:
            r = np.asarray(self.source_radii, dtype=np.float32).reshape(-1)
            if len(r) == len(self.points):
                self.source_radii = r
            else:
                self.source_radii = None

    def copy(self) -> Stroke:
        return Stroke(
            points=self.points.copy(),
            pressure=None if self.pressure is None else self.pressure.copy(),
            role=self.role,
            closed=self.closed,
            is_dot=self.is_dot,
            source_radii=None if self.source_radii is None else self.source_radii.copy(),
        )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "pts": [[round(float(x), 4), round(float(y), 4)] for x, y in self.points],
            "role": self.role,
            "closed": bool(self.closed),
            "is_dot": bool(self.is_dot),
        }
        if self.pressure is not None:
            d["p"] = [round(float(v), 3) for v in self.pressure]
        if self.source_radii is not None:
            d["r"] = [round(float(v), 4) for v in self.source_radii]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Stroke:
        pts = np.asarray(d["pts"], dtype=np.float32)
        p = np.asarray(d["p"], dtype=np.float32) if "p" in d else None
        r = np.asarray(d["r"], dtype=np.float32) if "r" in d else None
        return cls(
            points=pts,
            pressure=p,
            role=str(d.get("role", "primary")),
            closed=bool(d.get("closed", False)),
            is_dot=bool(d.get("is_dot", False)),
            source_radii=r,
        )


@dataclass
class GlyphStrokes:
    """Ordered strokes and horizontal metrics for a single glyph in normalized em units."""

    char: str
    strokes: list[Stroke]
    advance: float = 0.62
    baseline_y: float = 0.76
    source: str = "procedural"
    variant_id: str = "default"

    def copy(self) -> GlyphStrokes:
        return GlyphStrokes(
            char=self.char,
            strokes=[s.copy() for s in self.strokes],
            advance=self.advance,
            baseline_y=self.baseline_y,
            source=self.source,
            variant_id=self.variant_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "char": self.char,
            "advance": round(float(self.advance), 4),
            "baseline_y": round(float(self.baseline_y), 4),
            "source": self.source,
            "variant_id": self.variant_id,
            "strokes": [s.to_dict() for s in self.strokes],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GlyphStrokes:
        return cls(
            char=str(d["char"]),
            strokes=[Stroke.from_dict(s) for s in d.get("strokes", [])],
            advance=float(d.get("advance", 0.62)),
            baseline_y=float(d.get("baseline_y", 0.76)),
            source=str(d.get("source", "cached")),
            variant_id=str(d.get("variant_id", "default")),
        )


@dataclass
class ScribeIdentity:
    """Persistent fake scribal hand anatomy & per-letter habitual nudges (consistent across lines/pages).

    Separates an author's systematic, repeatable handwriting signature from per-instance micro-jitter:
      1. Global anatomical proportions (`aspect_x`, `x_height_scale`, `ascender_scale`,
         `descender_scale`, `vertical_taper`, `loop_inflation`, `crossbar_slope_deg`, `crossbar_reach`).
      2. Deterministic per-character habitual nudges (cached from `(seed, char)`) so every occurrence
         of `'e'`, `'t'`, or `'☿'` written by this scribe shares ~75-85% of the exact same habitual
         deformations and preferred multi-topology alchemical ductus.
    """

    identity_id: str = "scribe_000"
    seed: int = 1604
    # Global anatomical proportions (consistent across the entire alphabet)
    aspect_x: float = 1.0  # 0.74 tall-narrow condensed -> 1.28 wide sprawling hand
    x_height_scale: float = 1.0  # 0.80 compact tiny body -> 1.24 tall stretched x-height
    ascender_scale: float = 1.0  # 0.70 stubby -> 1.45 towering Chancery ascenders
    descender_scale: float = 1.0  # 0.70 compact -> 1.45 sweeping Baroque descenders
    vertical_taper: float = 0.0  # -0.20 bottom-heavy -> +0.20 top-heavy taper
    loop_inflation: float = 0.0  # -0.18 pinched narrow ovals -> +0.18 puffed round bowls
    crossbar_slope_deg: float = 0.0  # systematic upward (+deg) or downward (-deg) crossbar tilt
    crossbar_reach: float = 1.0  # 0.70 terse short ticks -> 1.40 exuberant wide crossbars
    loop_open_phase: float = 0.15  # habitual clock position [0, 1) for slightly open loops
    habit_strength: float = 0.78  # fraction of deformation from persistent per-char habit (vs fresh jitter)
    # Directional curvature sculpting & sharp turning-point shortening
    curve_convex_gain: float = 0.0  # [-0.45 flatten/square outer arches .. +0.55 puff outer bowls]
    curve_concave_gain: float = 0.0  # [-0.45 straighten waists .. +0.55 deepen inward concavities]
    curve_up_gain: float = 0.0  # [-0.50 flatten top arches .. +0.55 exaggerate upward bows]
    curve_down_gain: float = 0.0  # [-0.50 flatten bases .. +0.55 deepen bottom garlands]
    curve_left_gain: float = 0.0  # [-0.50 flatten left bowls .. +0.55 puff left curves (c,e,a,o)]
    curve_right_gain: float = 0.0  # [-0.50 flatten right bowls .. +0.55 puff right curves (b,p,D,o)]
    sharp_corner_shorten: float = 0.0  # [0.0 crisp peaks .. 0.45 pull back sharp >65deg turning points]
    sharp_corner_shift_x: float = 0.0  # [-0.45..+0.45] systematic x-lean on sharp turning points
    sharp_corner_shift_y: float = 0.0  # [-0.45..+0.45] systematic y-shift on sharp turning points (+y = down)
    sharp_corner_jitter: float = 0.0  # [0.0..0.55] per-corner random messy (x,y) wander on sharp turning points
    # Per-writer word spacing & thin/small-letter drop-risk physics (e.g. Hebrew yod/vav, Arabic alif, Latin i/l)
    word_space_scale: float = 1.0  # [0.22 cramped near-touching words .. 1.75 wide airy word gaps]
    word_space_jitter: float = 0.0  # [0.0 uniform .. 0.55 irregular gap variance with occasional near-collisions]
    thin_glyph_scale: float = 1.0  # [0.55 stubby/clipped tiny strokes (י/ו/i/l/ا) .. 1.08 full height]
    thin_glyph_faintness: float = 0.0  # [0.0 full ink .. 0.58 quick faint light-pressure flick on thin strokes]
    _char_habit_cache: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False, compare=False)

    def get_char_habit(
        self,
        ch: str,
        *,
        drift_amp: float,
        slip_amp: float,
        rot_amp: float,
        scale_amp: float,
        n_strokes: int = 8,
    ) -> dict[str, Any]:
        """Return deterministic persistent habitual nudges for `ch` under this scribe identity."""
        key = f"{ch}|{round(drift_amp, 4)}|{round(slip_amp, 4)}"
        cached = self._char_habit_cache.get(key)
        if cached is not None and len(cached["stroke_tx"]) >= n_strokes:
            return cached
        # Deterministic per-(scribe, char) seed independent of rendering order!
        ch_code = sum((idx + 1) * ord(c) for idx, c in enumerate(ch)) if ch else 0
        sub_seed = (int(self.seed) * 1000003 + ch_code * 9176 + 137) & 0x7FFFFFFF
        hrng = np.random.default_rng(sub_seed)
        dx_g, dy_g = _sample_smooth_warp_grid(hrng, max(0.004, drift_amp * 1.15), grid_n=4)
        k_st = max(8, int(n_strokes))
        habit = {
            "dx_grid": dx_g,
            "dy_grid": dy_g,
            "sx": float(np.clip(1.0 + hrng.normal(0.0, scale_amp * 1.15), 0.80, 1.24)),
            "sy": float(np.clip(1.0 + hrng.normal(0.0, scale_amp * 1.15), 0.80, 1.24)),
            "rot_deg": float(hrng.normal(0.0, rot_amp * 1.25)),
            "stroke_tx": hrng.normal(0.0, slip_amp * 1.15, size=k_st).astype(np.float32),
            "stroke_ty": hrng.normal(0.0, slip_amp * 1.15, size=k_st).astype(np.float32),
            "stroke_rot": hrng.normal(0.0, rot_amp * 1.15, size=k_st).astype(np.float32),
            "preferred_variant_hash": int(hrng.integers(0, 100000)),
        }
        self._char_habit_cache[key] = habit
        return habit

    def copy(self, **overrides: Any) -> ScribeIdentity:
        data = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "_char_habit_cache"}
        data.update(overrides)
        return ScribeIdentity(**data)


def sample_scribe_identity(
    rng: np.random.Generator,
    *,
    identity_id: str | None = None,
    exaggeration: float = 1.0,
) -> ScribeIdentity:
    """Mint a brand-new, internally self-consistent fake scribal hand identity."""
    ex = float(np.clip(exaggeration, 0.25, 2.0))
    sid = int(rng.integers(1, 2_000_000_000))
    return ScribeIdentity(
        identity_id=identity_id or f"fake_scribe_{sid % 100000:05d}",
        seed=sid,
        aspect_x=float(np.clip(rng.normal(1.0, 0.14 * ex), 0.72, 1.32)),
        x_height_scale=float(np.clip(rng.normal(1.0, 0.11 * ex), 0.78, 1.26)),
        ascender_scale=float(np.clip(rng.normal(1.0, 0.19 * ex), 0.68, 1.48)),
        descender_scale=float(np.clip(rng.normal(1.0, 0.19 * ex), 0.68, 1.48)),
        vertical_taper=float(np.clip(rng.normal(0.0, 0.10 * ex), -0.22, 0.22)),
        loop_inflation=float(np.clip(rng.normal(0.0, 0.10 * ex), -0.20, 0.20)),
        crossbar_slope_deg=float(np.clip(rng.normal(2.5, 5.5 * ex), -10.0, 14.0)),
        crossbar_reach=float(np.clip(rng.normal(1.02, 0.17 * ex), 0.68, 1.44)),
        loop_open_phase=float(rng.uniform(0.0, 1.0)),
        habit_strength=float(np.clip(rng.uniform(0.70, 0.86), 0.50, 0.92)),
        curve_convex_gain=float(np.clip(rng.normal(0.0, 0.18 * ex), -0.42, 0.50)),
        curve_concave_gain=float(np.clip(rng.normal(0.0, 0.16 * ex), -0.40, 0.50)),
        curve_up_gain=float(np.clip(rng.normal(0.0, 0.16 * ex), -0.42, 0.48)),
        curve_down_gain=float(np.clip(rng.normal(0.0, 0.16 * ex), -0.42, 0.48)),
        curve_left_gain=float(np.clip(rng.normal(0.0, 0.14 * ex), -0.40, 0.45)),
        curve_right_gain=float(np.clip(rng.normal(0.0, 0.14 * ex), -0.40, 0.45)),
        sharp_corner_shorten=float(np.clip(abs(rng.normal(0.08, 0.11 * ex)), 0.0, 0.42)),
        sharp_corner_shift_x=float(np.clip(rng.normal(0.0, 0.12 * ex), -0.38, 0.38)),
        sharp_corner_shift_y=float(np.clip(rng.normal(0.0, 0.10 * ex), -0.35, 0.35)),
        sharp_corner_jitter=float(np.clip(abs(rng.normal(0.10, 0.10 * ex)), 0.0, 0.42)),
        word_space_scale=float(np.clip(rng.normal(1.0, 0.28 * ex), 0.30, 1.65)),
        word_space_jitter=float(np.clip(abs(rng.normal(0.12, 0.12 * ex)), 0.0, 0.48)),
        thin_glyph_scale=float(np.clip(rng.normal(0.92, 0.12 * ex), 0.60, 1.06)),
        thin_glyph_faintness=float(np.clip(abs(rng.normal(0.14, 0.14 * ex)), 0.0, 0.52)),
    )


def derive_cousin_identity(
    parent: ScribeIdentity,
    rng: np.random.Generator,
    *,
    divergence: float = 0.28,
    identity_id: str | None = None,
) -> ScribeIdentity:
    """Create a related scriptorium/school 'cousin hand' sharing ~70% of `parent`'s anatomy with fresh letter habits."""
    d = float(np.clip(divergence, 0.05, 1.0))
    sid = int(rng.integers(1, 2_000_000_000))
    return ScribeIdentity(
        identity_id=identity_id or f"{parent.identity_id}_cousin_{sid % 1000:03d}",
        seed=sid,
        aspect_x=float(np.clip(parent.aspect_x + rng.normal(0.0, 0.10 * d), 0.72, 1.32)),
        x_height_scale=float(np.clip(parent.x_height_scale + rng.normal(0.0, 0.08 * d), 0.78, 1.26)),
        ascender_scale=float(np.clip(parent.ascender_scale + rng.normal(0.0, 0.14 * d), 0.68, 1.48)),
        descender_scale=float(np.clip(parent.descender_scale + rng.normal(0.0, 0.14 * d), 0.68, 1.48)),
        vertical_taper=float(np.clip(parent.vertical_taper + rng.normal(0.0, 0.08 * d), -0.22, 0.22)),
        loop_inflation=float(np.clip(parent.loop_inflation + rng.normal(0.0, 0.08 * d), -0.20, 0.20)),
        crossbar_slope_deg=float(np.clip(parent.crossbar_slope_deg + rng.normal(0.0, 4.0 * d), -10.0, 14.0)),
        crossbar_reach=float(np.clip(parent.crossbar_reach + rng.normal(0.0, 0.12 * d), 0.68, 1.44)),
        loop_open_phase=float((parent.loop_open_phase + rng.normal(0.0, 0.12 * d)) % 1.0),
        habit_strength=parent.habit_strength,
        curve_convex_gain=float(np.clip(parent.curve_convex_gain + rng.normal(0.0, 0.10 * d), -0.45, 0.55)),
        curve_concave_gain=float(np.clip(parent.curve_concave_gain + rng.normal(0.0, 0.10 * d), -0.45, 0.55)),
        curve_up_gain=float(np.clip(parent.curve_up_gain + rng.normal(0.0, 0.10 * d), -0.48, 0.52)),
        curve_down_gain=float(np.clip(parent.curve_down_gain + rng.normal(0.0, 0.10 * d), -0.48, 0.52)),
        curve_left_gain=float(np.clip(parent.curve_left_gain + rng.normal(0.0, 0.10 * d), -0.45, 0.50)),
        curve_right_gain=float(np.clip(parent.curve_right_gain + rng.normal(0.0, 0.10 * d), -0.45, 0.50)),
        sharp_corner_shorten=float(np.clip(parent.sharp_corner_shorten + rng.normal(0.0, 0.08 * d), 0.0, 0.45)),
        sharp_corner_shift_x=float(np.clip(parent.sharp_corner_shift_x + rng.normal(0.0, 0.08 * d), -0.45, 0.45)),
        sharp_corner_shift_y=float(np.clip(parent.sharp_corner_shift_y + rng.normal(0.0, 0.08 * d), -0.45, 0.45)),
        sharp_corner_jitter=float(np.clip(parent.sharp_corner_jitter + rng.normal(0.0, 0.06 * d), 0.0, 0.50)),
        word_space_scale=float(np.clip(parent.word_space_scale + rng.normal(0.0, 0.16 * d), 0.25, 1.75)),
        word_space_jitter=float(np.clip(parent.word_space_jitter + rng.normal(0.0, 0.08 * d), 0.0, 0.55)),
        thin_glyph_scale=float(np.clip(parent.thin_glyph_scale + rng.normal(0.0, 0.08 * d), 0.55, 1.08)),
        thin_glyph_faintness=float(np.clip(parent.thin_glyph_faintness + rng.normal(0.0, 0.08 * d), 0.0, 0.58)),
    )


_THIN_GLYPH_CHARS: frozenset[str] = frozenset("יו׳״ןזاأإآدذرزوiljrt!'.,;:ιⲓ")


def _sample_word_gap_em(
    base_gap_em: float,
    identity: ScribeIdentity | None,
    rng: np.random.Generator,
    *,
    min_gap_em: float = 0.04,
) -> float:
    """Sample a writer-specific inter-word space in em units (supporting cramped near-collisions to wide gaps)."""
    if identity is None:
        return max(min_gap_em, base_gap_em + float(rng.normal(0.0, 0.025)))
    scaled = base_gap_em * float(identity.aspect_x) * float(np.clip(identity.word_space_scale, 0.18, 2.0))
    jit = float(np.clip(identity.word_space_jitter, 0.0, 0.65))
    if jit > 1e-4:
        mult = float(np.clip(1.0 + rng.normal(0.0, jit), 0.20, 2.0))
        scaled *= mult
    else:
        scaled += float(rng.normal(0.0, 0.015))
    return max(min_gap_em, scaled)


def apply_curvature_sculpting(
    glyph: GlyphStrokes,
    identity: ScribeIdentity | None,
    *,
    corner_jitter: float = 0.0,
    rng: np.random.Generator | None = None,
) -> GlyphStrokes:
    """Sculpt 1D stroke curves based on local bend intensity, concavity/convexity, cardinal facing, and sharp corners.

    At every point along each stroke:
      - Computes multi-scale incoming/outgoing unit tangents `t_in`, `t_out` and curvature bend vector
        `b = t_out - t_in` (pointing toward center of curvature), with outward bulge apex `a_hat = -b / |b|`.
      - Distinguishes **convex outward bowls/arches** (`curve_convex_gain`) from **concave inward waists**
        (`curve_concave_gain`) relative to the glyph body centroid.
      - Independently exaggerates or dampens curves facing **up**, **down**, **left**, or **right**
        (`curve_up_gain`, `curve_down_gain`, `curve_left_gain`, `curve_right_gain`) — e.g. puffing the
        left cheek of loops more than the right, or flattening top arches while deepening bottom bowls.
      - Modifies **sharp direction-reversal turning points** (>65 deg angle change, e.g. `M W V A N z`
        and Kurrent peaks): shortens along the interior angle bisector (`sharp_corner_shorten`),
        shifts systematically in `(x, y)` (`sharp_corner_shift_x`, `sharp_corner_shift_y`), and/or
        jitters each sharp corner organically in `(x, y)` (`sharp_corner_jitter` / `corner_jitter`).
    """
    ident = identity if identity is not None else ScribeIdentity(habit_strength=0.0)
    eff_jitter = max(0.0, float(corner_jitter), float(ident.sharp_corner_jitter))
    has_curve = any(
        abs(v) > 1e-4
        for v in (
            ident.curve_convex_gain,
            ident.curve_concave_gain,
            ident.curve_up_gain,
            ident.curve_down_gain,
            ident.curve_left_gain,
            ident.curve_right_gain,
            ident.sharp_corner_shorten,
            ident.sharp_corner_shift_x,
            ident.sharp_corner_shift_y,
            eff_jitter,
        )
    )
    if (not has_curve) or (not glyph.strokes):
        return glyph
    if eff_jitter > 1e-4 and rng is None:
        rng = np.random.default_rng((int(ident.seed) * 1000003 + 7919) & 0x7FFFFFFF)

    # Compute glyph body centroid (ignoring tiny floating dots) for convex-vs-concave inward/outward test
    body_pts = [s.points for s in glyph.strokes if (not s.is_dot) and len(s.points) >= 2]
    if not body_pts:
        return glyph
    cat = np.vstack(body_pts)
    centroid = np.array([float(cat[:, 0].mean()), float(cat[:, 1].mean())], dtype=np.float32)

    out_strokes: list[Stroke] = []
    for st in glyph.strokes:
        if st.is_dot or len(st.points) < 3:
            out_strokes.append(st.copy())
            continue

        pts_in = st.points.copy()
        end_gap = float(np.hypot(*(pts_in[0] - pts_in[-1]))) if len(pts_in) >= 3 else 9.9
        # Treat both explicitly closed strokes and geometrically closed SVG loops (e.g. 'o' without Z) as loops!
        is_closed_flag = bool(st.closed)
        is_geo_loop = is_closed_flag or (len(pts_in) >= 5 and end_gap < 0.065)
        if is_geo_loop and len(pts_in) >= 3 and end_gap > 1e-3:
            pts_in = np.vstack([pts_in, pts_in[0:1]])

        # Densify moderately so chord tangents measure clean geometric curvature at consistent arc-length scale
        pts, _ = resample_polyline(pts_in, step=0.022, max_pts=160)
        n = len(pts)
        if n < 5:
            out_strokes.append(st.copy())
            continue

        # Work on ring (without duplicate last point) for closed/geometric loops so curvature wraps seamlessly!
        if is_geo_loop and float(np.hypot(*(pts[0] - pts[-1]))) < 1e-3 and n >= 6:
            work = pts[:-1].copy()
            m = len(work)
            wrap_mode = True
        else:
            work = pts.copy()
            m = len(work)
            wrap_mode = False

        # --- A. Smooth Multi-Scale Curvature Field (silky, zero-lumpiness bowls & arches) ---
        k_curve = max(2, min(4, m // 7))
        if wrap_mode:
            pad_s = min(5, m - 1)
            work_pad = np.vstack([work[-pad_s:], work, work[:pad_s]])
            work_sm = _gaussian_smooth_1d(work_pad, sigma=1.1, preserve_endpoints=False)[pad_s : pad_s + m]
            p_prev = np.roll(work_sm, k_curve, axis=0)
            p_next = np.roll(work_sm, -k_curve, axis=0)
        else:
            work_sm = _gaussian_smooth_1d(work, sigma=1.0, preserve_endpoints=True)
            idx = np.arange(m)
            p_prev = work_sm[np.maximum(0, idx - k_curve)]
            p_next = work_sm[np.minimum(m - 1, idx + k_curve)]

        v_in = work_sm - p_prev
        v_out = p_next - work_sm
        len_in = np.hypot(v_in[:, 0], v_in[:, 1])
        len_out = np.hypot(v_out[:, 0], v_out[:, 1])
        valid = (len_in > 1e-5) & (len_out > 1e-5)
        t_in = np.zeros_like(v_in)
        t_out = np.zeros_like(v_out)
        t_in[valid] = v_in[valid] / len_in[valid, None]
        t_out[valid] = v_out[valid] / len_out[valid, None]

        # Bend vector b = t_out - t_in points toward center of curvature; apex a_hat = -b / |b| points outward!
        b_vec = t_out - t_in
        kappa = np.hypot(b_vec[:, 0], b_vec[:, 1])
        a_hat = np.zeros_like(b_vec)
        has_bend = valid & (kappa > 1e-4)
        a_hat[has_bend] = -b_vec[has_bend] / kappa[has_bend, None]

        # Convex (outer bowl/arch) vs. Concave (inward waist/dent) relative to glyph body centroid
        to_c = centroid[None, :] - work
        to_c_len = np.maximum(1e-5, np.hypot(to_c[:, 0], to_c[:, 1]))
        r_hat = to_c / to_c_len[:, None]
        # Convex outer arch: center of curvature b_vec aligns WITH r_hat (toward centroid) -> -a_hat . r_hat > 0
        conv_dot = np.clip(-(a_hat[:, 0] * r_hat[:, 0] + a_hat[:, 1] * r_hat[:, 1]), -1.0, 1.0)
        w_conv = np.clip(conv_dot, 0.0, 1.0)
        w_conc = np.clip(-conv_dot, 0.0, 1.0)

        # Cardinal bulge facing weights (in screen coords +y is DOWN -> up is -a_y, down is +a_y!)
        w_up = np.clip(-a_hat[:, 1], 0.0, 1.0)
        w_down = np.clip(a_hat[:, 1], 0.0, 1.0)
        w_left = np.clip(-a_hat[:, 0], 0.0, 1.0)
        w_right = np.clip(a_hat[:, 0], 0.0, 1.0)

        gain = (
            w_conv * ident.curve_convex_gain
            + w_conc * ident.curve_concave_gain
            + w_up * ident.curve_up_gain
            + w_down * ident.curve_down_gain
            + w_left * ident.curve_left_gain
            + w_right * ident.curve_right_gain
        )
        # Scale by smooth bend intensity (gentle on near-straight lines, strong on curved arches & loops)
        bend_intensity = np.clip(kappa / 0.72, 0.0, 1.0) ** 0.75
        # Scale displacement cleanly to stroke extent so tiny loops never self-invert while curves sculpt vividly
        span_scale = float(
            np.clip(
                max(float(work[:, 0].max() - work[:, 0].min()), float(work[:, 1].max() - work[:, 1].min())) / 0.55,
                0.48,
                1.15,
            )
        )
        disp_curve = (np.clip(gain * bend_intensity, -0.95, 0.95) * (0.185 * span_scale))[:, None] * a_hat

        # --- B. Sharp Turning-Point Shortening & Messy (x, y) Corner Shifts (on unsmoothed geometry!) ---
        disp_corner = np.zeros_like(work)
        has_sharp_ops = (
            abs(ident.sharp_corner_shorten) > 1e-4
            or abs(ident.sharp_corner_shift_x) > 1e-4
            or abs(ident.sharp_corner_shift_y) > 1e-4
            or eff_jitter > 1e-4
        )
        if has_sharp_ops and m >= 5:
            k_sh = max(1, min(2, m // 12))
            if wrap_mode:
                sp_prev = np.roll(work, k_sh, axis=0)
                sp_next = np.roll(work, -k_sh, axis=0)
            else:
                idx = np.arange(m)
                sp_prev = work[np.maximum(0, idx - k_sh)]
                sp_next = work[np.minimum(m - 1, idx + k_sh)]
            sv_in = work - sp_prev
            sv_out = sp_next - work
            sl_in = np.hypot(sv_in[:, 0], sv_in[:, 1])
            sl_out = np.hypot(sv_out[:, 0], sv_out[:, 1])
            s_ok = (sl_in > 1e-5) & (sl_out > 1e-5)
            st_in = np.zeros_like(sv_in)
            st_out = np.zeros_like(sv_out)
            st_in[s_ok] = sv_in[s_ok] / sl_in[s_ok, None]
            st_out[s_ok] = sv_out[s_ok] / sl_out[s_ok, None]

            cos_th = np.clip(st_in[:, 0] * st_out[:, 0] + st_in[:, 1] * st_out[:, 1], -1.0, 1.0)
            # Sharp turning points (> 65 deg direction reversal -> cos_th < 0.42)
            sharp_raw = np.where(s_ok, np.clip((0.42 - cos_th) / 1.42, 0.0, 1.0) ** 0.9, 0.0)
            sb_vec = st_out - st_in
            sb_len = np.hypot(sb_vec[:, 0], sb_vec[:, 1])
            # Interior bisector unit vector pointing INSIDE the sharp turn (+sb_vec / |sb_vec|)
            bisect = np.zeros_like(sb_vec)
            b_ok = s_ok & (sb_len > 1e-4)
            bisect[b_ok] = sb_vec[b_ok] / sb_len[b_ok, None]

            # Propagate each sharp peak smoothly across a ~4-point tent onto its two legs so the whole tip moves cleanly!
            peak_indices = np.where(sharp_raw > 0.08)[0]
            if len(peak_indices) > 0:
                # Local non-maximum suppression within radius 3 so each turning point fires once at its true apex
                tent_r = max(3, min(6, m // 6))
                for pi in peak_indices:
                    if not wrap_mode and (pi <= 1 or pi >= m - 2):
                        continue
                    lo = max(0, pi - 3)
                    hi = min(m, pi + 4)
                    if sharp_raw[pi] < float(sharp_raw[lo:hi].max()) - 1e-6:
                        continue
                    sw = float(sharp_raw[pi])
                    # 1. Interior bisector shortening
                    vec = (sw * float(ident.sharp_corner_shorten) * (0.28 * span_scale)) * bisect[pi]
                    # 2. Systematic scribe (x, y) corner shift (e.g. leaning sharp peaks sideways or dropping them!)
                    if abs(ident.sharp_corner_shift_x) > 1e-4 or abs(ident.sharp_corner_shift_y) > 1e-4:
                        vec = vec + np.array(
                            [
                                sw * float(ident.sharp_corner_shift_x) * (0.22 * span_scale),
                                sw * float(ident.sharp_corner_shift_y) * (0.22 * span_scale),
                            ],
                            dtype=np.float32,
                        )
                    # 3. Per-corner random messy (x, y) displacement (each M/W/V/z turning point lands slightly off!)
                    if eff_jitter > 1e-4 and rng is not None:
                        sig = sw * eff_jitter * (0.16 * span_scale)
                        jxy = np.clip(rng.normal(0.0, sig, size=2), -0.14 * span_scale, 0.14 * span_scale).astype(
                            np.float32
                        )
                        vec = vec + jxy
                    for off in range(-tent_r, tent_r + 1):
                        j = (pi + off) % m if wrap_mode else (pi + off)
                        if j < 0 or j >= m:
                            continue
                        w_tent = max(0.0, 1.0 - abs(off) / float(tent_r + 1)) ** 1.35
                        disp_corner[j] += w_tent * vec

        if not wrap_mode:
            # Keep open stroke endpoints anchored cleanly while letting interior bends sculpt freely
            disp_curve[0] = 0.0
            disp_curve[-1] = 0.0
            disp_corner[0] = 0.0
            disp_corner[-1] = 0.0
            disp_total = _gaussian_smooth_1d(disp_curve, sigma=2.0, preserve_endpoints=True) + _gaussian_smooth_1d(
                disp_corner, sigma=1.1, preserve_endpoints=True
            )
            sculpted = work + disp_total
        else:
            # Circular Gaussian smoothing for seamless closed loops!
            pad_r = min(8, m - 1)
            comb = disp_curve + disp_corner
            wrapped = np.vstack([comb[-pad_r:], comb, comb[:pad_r]])
            sm = _gaussian_smooth_1d(wrapped, sigma=1.9, preserve_endpoints=False)[pad_r : pad_r + m]
            sculpted = work + sm
            sculpted = np.vstack([sculpted, sculpted[0:1]])

        # Interpolate optional pressure & source_radii onto resampled sculpted stroke
        p_out: np.ndarray | None = None
        if st.pressure is not None and len(st.pressure) >= 2:
            p_out = np.interp(np.linspace(0.0, 1.0, len(sculpted)), np.linspace(0.0, 1.0, len(st.pressure)), st.pressure).astype(np.float32)
        r_out: np.ndarray | None = None
        if st.source_radii is not None and len(st.source_radii) >= 2:
            r_out = np.interp(np.linspace(0.0, 1.0, len(sculpted)), np.linspace(0.0, 1.0, len(st.source_radii)), st.source_radii).astype(np.float32)

        out_strokes.append(
            Stroke(
                points=sculpted.astype(np.float32),
                pressure=p_out,
                role=st.role,
                closed=is_closed_flag,
                is_dot=False,
                source_radii=r_out,
            )
        )

    return GlyphStrokes(
        char=glyph.char,
        strokes=out_strokes,
        advance=glyph.advance,
        baseline_y=glyph.baseline_y,
        source=glyph.source,
        variant_id=glyph.variant_id,
    )


def apply_scribe_anatomy(
    glyph: GlyphStrokes,
    identity: ScribeIdentity,
    *,
    corner_jitter: float = 0.0,
    rng: np.random.Generator | None = None,
) -> GlyphStrokes:
    """Apply a fake scribe's global anatomical proportions & characteristic exaggerations to a glyph."""
    if not glyph.strokes:
        return glyph.copy()

    by = float(glyph.baseline_y)
    x_band = 0.42  # standard x-height band above baseline
    y_xtop = by - x_band
    cx_g = glyph.advance * 0.5
    bar_slope_rad = math.radians(-identity.crossbar_slope_deg)  # +deg tilts upward to the right (lower y!)
    cb_cos, cb_sin = math.cos(bar_slope_rad), math.sin(bar_slope_rad)

    out_strokes: list[Stroke] = []
    for st in glyph.strokes:
        pts = st.points.copy()
        if len(pts) == 0:
            out_strokes.append(st.copy())
            continue

        # 1. Loop inflation / pinching on closed ovals/loops before global zone warp
        if st.closed and not st.is_dot and abs(identity.loop_inflation) > 1e-4 and len(pts) >= 5:
            lcx = float(pts[:, 0].mean())
            lcy = float(pts[:, 1].mean())
            pts[:, 0] = lcx + (pts[:, 0] - lcx) * (1.0 + identity.loop_inflation)
            pts[:, 1] = lcy + (pts[:, 1] - lcy) * (1.0 + identity.loop_inflation * 0.55)

        # 2. Systematic crossbar slope & reach on horizontal bars (t, f, ☿, ♄, 🜍, ℞, ℔, ...)
        is_horiz_bar = (st.role == "bar")
        if (not is_horiz_bar) and (not st.is_dot) and (not st.closed) and len(pts) >= 2:
            span_x = float(pts[:, 0].max() - pts[:, 0].min())
            span_y = float(pts[:, 1].max() - pts[:, 1].min())
            if span_x >= 0.10 and span_x <= 0.72 and span_y < span_x * 0.32:
                is_horiz_bar = True
        if is_horiz_bar and (abs(identity.crossbar_slope_deg) > 0.2 or abs(identity.crossbar_reach - 1.0) > 0.01):
            bcx = float(pts[:, 0].mean())
            bcy = float(pts[:, 1].mean())
            rx = (pts[:, 0] - bcx) * identity.crossbar_reach
            ry = pts[:, 1] - bcy
            pts[:, 0] = bcx + rx * cb_cos - ry * cb_sin
            pts[:, 1] = bcy + rx * cb_sin + ry * cb_cos

        # 3. Piecewise vertical zone scaling (ascenders, x-height body, descenders!)
        ys = pts[:, 1].copy()
        y_new = np.empty_like(ys)
        in_desc = ys > by
        in_asc = ys < y_xtop
        in_body = (~in_desc) & (~in_asc)
        y_new[in_desc] = by + (ys[in_desc] - by) * identity.descender_scale
        y_new[in_body] = by - (by - ys[in_body]) * identity.x_height_scale
        y_xtop_new = by - x_band * identity.x_height_scale
        y_new[in_asc] = y_xtop_new - (y_xtop - ys[in_asc]) * identity.ascender_scale

        # 4. Global horizontal width condensation/stretch + top-heavy vs. bottom-heavy taper
        taper_u = np.clip((by - y_new) / max(0.25, x_band * 1.4), -0.6, 1.4) - 0.45
        local_ax = identity.aspect_x * (1.0 + identity.vertical_taper * taper_u)
        x_new = cx_g * identity.aspect_x + (pts[:, 0] - cx_g) * local_ax

        pts[:, 0] = x_new
        pts[:, 1] = y_new
        out_strokes.append(
            Stroke(
                points=pts.astype(np.float32),
                pressure=None if st.pressure is None else st.pressure.copy(),
                role=st.role,
                closed=st.closed,
                is_dot=st.is_dot,
                source_radii=None if st.source_radii is None else st.source_radii.copy(),
            )
        )

    # 5. Per-writer thin/small-glyph shortening & faint-flick tagging (e.g. Hebrew yod י / vav ו, Arabic alif ا, Latin i / l)
    t_scale = float(np.clip(identity.thin_glyph_scale, 0.50, 1.12))
    t_faint = float(np.clip(identity.thin_glyph_faintness, 0.0, 0.65))
    if abs(t_scale - 1.0) > 1e-3 or t_faint > 1e-3:
        is_single_char = len(glyph.char) == 1
        non_dot_indices = [idx for idx, s in enumerate(out_strokes) if (not s.is_dot) and len(s.points) >= 2]
        bboxes = []
        arc_lens = []
        for s in out_strokes:
            if len(s.points) >= 2:
                xs_s = s.points[:, 0]
                ys_s = s.points[:, 1]
                diffs_s = np.diff(s.points, axis=0)
                bboxes.append((float(xs_s.min()), float(xs_s.max()), float(ys_s.min()), float(ys_s.max())))
                arc_lens.append(float(np.hypot(diffs_s[:, 0], diffs_s[:, 1]).sum()))
            else:
                bboxes.append((0.0, 0.0, 0.0, 0.0))
                arc_lens.append(0.0)

        thin_stroke_idxs: set[int] = set()
        if is_single_char:
            if glyph.char in _THIN_GLYPH_CHARS:
                thin_stroke_idxs.update(range(len(out_strokes)))
            elif 1 <= len(non_dot_indices) <= 2:
                all_x = np.concatenate([out_strokes[i].points[:, 0] for i in non_dot_indices])
                if float(all_x.max() - all_x.min()) < 0.22 * max(0.75, identity.aspect_x):
                    thin_stroke_idxs.update(range(len(out_strokes)))
        else:
            # Multi-character shaped word: detect isolated narrow strokes (Hebrew yod י, vav ו, geresh ׳, Arabic ا/ر/dot, ι)
            max_thin_w = 0.20 * max(0.75, identity.aspect_x)
            for idx in non_dot_indices:
                x0, x1, y0, y1 = bboxes[idx]
                sw_i = x1 - x0
                sh_i = y1 - y0
                if sw_i > max_thin_w or sh_i > 0.62 or arc_lens[idx] > 0.72:
                    continue
                # Ensure this thin stroke is NOT merely a vertical leg overlapping a wider multi-stroke letter (e.g. ה/ח/ת)
                overlaps_wider = False
                for j in non_dot_indices:
                    if j == idx:
                        continue
                    ox0, ox1, _oy0, _oy1 = bboxes[j]
                    ov = min(x1, ox1) - max(x0, ox0)
                    if ov > max(0.03, 0.42 * max(0.04, sw_i)):
                        overlaps_wider = True
                        break
                if not overlaps_wider:
                    thin_stroke_idxs.add(idx)
            # Also lightly tag isolated dots (e.g. Arabic diacritics / Hebrew nikud / Latin i-dot) when faintness is active
            if t_faint > 1e-3:
                for idx, s in enumerate(out_strokes):
                    if s.is_dot or (len(s.points) >= 2 and arc_lens[idx] < 0.14):
                        thin_stroke_idxs.add(idx)

        for idx in thin_stroke_idxs:
            st_t = out_strokes[idx]
            pts_t = st_t.points.copy()
            if (not st_t.is_dot) and len(pts_t) >= 2 and abs(t_scale - 1.0) > 1e-3:
                # Anchor near upper-mid (35% down from top) so Hebrew yod stays perched high while getting stubbier!
                y0_t, y1_t = float(pts_t[:, 1].min()), float(pts_t[:, 1].max())
                x_mid = float(pts_t[:, 0].mean())
                y_anchor = y0_t + 0.35 * (y1_t - y0_t)
                pts_t[:, 1] = y_anchor + (pts_t[:, 1] - y_anchor) * t_scale
                pts_t[:, 0] = x_mid + (pts_t[:, 0] - x_mid) * (0.55 + 0.45 * t_scale)
            new_role = "thin_faint" if (t_faint > 1e-3 and not st_t.is_dot) else ("dot_faint" if (t_faint > 1e-3 and st_t.is_dot) else st_t.role)
            out_strokes[idx] = Stroke(
                points=pts_t.astype(np.float32),
                pressure=st_t.pressure,
                role=new_role,
                closed=st_t.closed,
                is_dot=st_t.is_dot,
                source_radii=st_t.source_radii,
            )

    out_g = GlyphStrokes(
        char=glyph.char,
        strokes=out_strokes,
        advance=max(0.16, glyph.advance * identity.aspect_x),
        baseline_y=glyph.baseline_y,
        source=glyph.source,
        variant_id=glyph.variant_id,
    )
    return apply_curvature_sculpting(out_g, identity, corner_jitter=corner_jitter, rng=rng)


@dataclass
class VirtualScribe:
    """Physical pen, nib geometry, and handwriting kinematics for a consistent virtual scribe."""

    name: str = "alchemist_notebook"
    # Nib geometry
    nib_type: str = "broad_quill"  # "broad_quill" | "pointed_quill" | "worn_reed" | "monoline_stylus"
    nib_width_em: float = 0.068  # broad edge width in em units
    nib_angle_deg: float = 38.0  # chisel nib angle (deg CCW from horizontal; ~35-45 Western, ~55-65 Qalam)
    nib_aspect: float = 0.28  # hairline-to-broad thickness ratio
    secondary_scale: float = 0.76  # stroke width multiplier for "secondary" / "bar" / "flourish" roles
    preserve_source_radii: float = 0.0  # 0.0 = pure virtual nib, 0.5 = blend, 1.0 = source font width
    # Hand posture & rhythm
    slant_deg: float = 11.0  # positive leans top to the right (italic cursive)
    baseline_drift_em: float = 0.030  # smooth low-frequency baseline wave amplitude
    glyph_scale_jitter: float = 0.055  # per-glyph height/width jitter
    glyph_tilt_deg: float = 2.6  # per-glyph micro-rotation jitter
    tracking_em: float = 0.025  # extra inter-glyph spacing in em units
    kerning_jitter_em: float = 0.022  # per-glyph horizontal rhythm variance
    # Kinematic messiness
    spatial_drift: float = 0.024  # coherent low-frequency glyph warp (em units)
    stroke_slip: float = 0.020  # per-stroke independent x/y offset (em units)
    stroke_rot_deg: float = 2.8  # per-stroke independent tilt jitter
    overshoot: float = 0.045  # start/end pen overshoot or undershoot along tangent (em units)
    loop_gap_prob: float = 0.35  # probability a closed loop stays slightly open or crosses over
    hurry: float = 0.35  # 0.0 formal crisp corners -> 1.0 rapid rounded momentum loops
    tremor: float = 0.004  # micro hand-shake amplitude perpendicular to stroke (em units)
    sharp_corner_jitter: float = 0.14  # per-corner messy (x, y) drift on sharp >65deg turning points
    # Ink flow physics
    ink_pooling: float = 0.16  # extra optical density at stroke starts, corners, and pauses
    ink_depletion: float = 0.24  # cyclic quill depletion drop across a dip cycle
    dip_cycle_chars: int = 18  # characters per ink dip before fresh dark stroke
    edge_roughness: float = 0.08  # micro paper-fiber modulation along ink boundary
    # Contextual trigram cursive joining
    cursive_connect: bool = False  # enable 3-glyph contextual hairline ligature connectors
    cursive_join_prob: float = 0.86  # probability of joining eligible adjacent lowercase letters
    cursive_angularity: float = 0.18  # 0.0 rounded humanist garland -> 0.8 sharp Kurrent upstroke
    # Physical pen-contact dropouts (late landing, early lift-off, mid-stroke dry-nib skip)
    pen_lift_prob: float = 0.12  # probability per eligible stroke of a partial ink-contact skip
    pen_lift_max_frac: float = 0.22  # max fraction of a stroke dropped (safe <=0.28 for legibility!)
    # Optional persistent fake scribal hand identity (global anatomy + repeatable per-char habits)
    identity: ScribeIdentity | None = None

    def copy(self, **overrides: Any) -> VirtualScribe:
        data = {k: getattr(self, k) for k in self.__dataclass_fields__}
        data.update(overrides)
        return VirtualScribe(**data)


VIRTUAL_SCRIBES: dict[str, VirtualScribe] = {
    "kanzlei_formal": VirtualScribe(
        name="kanzlei_formal",
        nib_type="broad_quill",
        nib_width_em=0.072,
        nib_angle_deg=38.0,
        nib_aspect=0.24,
        slant_deg=9.0,
        baseline_drift_em=0.018,
        glyph_scale_jitter=0.038,
        glyph_tilt_deg=1.8,
        spatial_drift=0.016,
        stroke_slip=0.014,
        stroke_rot_deg=1.8,
        overshoot=0.028,
        loop_gap_prob=0.20,
        hurry=0.18,
        tremor=0.0025,
        sharp_corner_jitter=0.06,
        ink_pooling=0.18,
        ink_depletion=0.18,
        dip_cycle_chars=24,
        edge_roughness=0.06,
    ),
    "alchemist_notebook": VirtualScribe(
        name="alchemist_notebook",
        nib_type="broad_quill",
        nib_width_em=0.066,
        nib_angle_deg=34.0,
        nib_aspect=0.30,
        slant_deg=14.5,
        baseline_drift_em=0.036,
        glyph_scale_jitter=0.068,
        glyph_tilt_deg=3.4,
        spatial_drift=0.025,
        stroke_slip=0.017,
        stroke_rot_deg=3.0,
        overshoot=0.044,
        loop_gap_prob=0.42,
        hurry=0.42,
        tremor=0.0045,
        ink_pooling=0.16,
        ink_depletion=0.28,
        dip_cycle_chars=16,
        edge_roughness=0.09,
        cursive_connect=True,
        cursive_join_prob=0.84,
        cursive_angularity=0.35,
    ),
    "pointed_cursive": VirtualScribe(
        name="pointed_cursive",
        nib_type="pointed_quill",
        nib_width_em=0.062,
        nib_angle_deg=25.0,
        nib_aspect=0.34,
        slant_deg=18.0,
        baseline_drift_em=0.032,
        glyph_scale_jitter=0.055,
        glyph_tilt_deg=3.0,
        spatial_drift=0.024,
        stroke_slip=0.020,
        stroke_rot_deg=2.8,
        overshoot=0.050,
        loop_gap_prob=0.38,
        hurry=0.42,
        tremor=0.003,
        ink_pooling=0.14,
        ink_depletion=0.22,
        dip_cycle_chars=20,
        edge_roughness=0.07,
        cursive_connect=True,
        cursive_join_prob=0.92,
        cursive_angularity=0.12,
    ),
    "monastic_bastarda": VirtualScribe(
        name="monastic_bastarda",
        nib_type="broad_quill",
        nib_width_em=0.092,
        nib_angle_deg=42.0,
        nib_aspect=0.22,
        slant_deg=3.5,
        baseline_drift_em=0.015,
        glyph_scale_jitter=0.032,
        glyph_tilt_deg=1.4,
        spatial_drift=0.014,
        stroke_slip=0.012,
        stroke_rot_deg=1.4,
        overshoot=0.022,
        loop_gap_prob=0.15,
        hurry=0.12,
        tremor=0.002,
        ink_pooling=0.22,
        ink_depletion=0.15,
        dip_cycle_chars=22,
        edge_roughness=0.07,
        pen_lift_prob=0.05,
        pen_lift_max_frac=0.16,
    ),
    "dry_hurried_hand": VirtualScribe(
        name="dry_hurried_hand",
        nib_type="worn_reed",
        nib_width_em=0.060,
        nib_angle_deg=30.0,
        nib_aspect=0.36,
        slant_deg=20.0,
        baseline_drift_em=0.044,
        glyph_scale_jitter=0.078,
        glyph_tilt_deg=4.2,
        spatial_drift=0.028,
        stroke_slip=0.020,
        stroke_rot_deg=3.4,
        overshoot=0.052,
        loop_gap_prob=0.48,
        hurry=0.58,
        tremor=0.0055,
        sharp_corner_jitter=0.32,
        ink_pooling=0.12,
        ink_depletion=0.42,
        dip_cycle_chars=12,
        edge_roughness=0.14,
        cursive_connect=True,
        cursive_join_prob=0.88,
        cursive_angularity=0.52,
        pen_lift_prob=0.34,
        pen_lift_max_frac=0.25,
    ),
    "fine_apothecary": VirtualScribe(
        name="fine_apothecary",
        nib_type="monoline_stylus",
        nib_width_em=0.048,
        nib_angle_deg=35.0,
        nib_aspect=0.58,
        slant_deg=8.0,
        baseline_drift_em=0.022,
        glyph_scale_jitter=0.045,
        glyph_tilt_deg=2.2,
        spatial_drift=0.018,
        stroke_slip=0.016,
        stroke_rot_deg=2.2,
        overshoot=0.032,
        loop_gap_prob=0.28,
        hurry=0.25,
        tremor=0.003,
        ink_pooling=0.14,
        ink_depletion=0.20,
        dip_cycle_chars=26,
        edge_roughness=0.05,
        pen_lift_prob=0.10,
        pen_lift_max_frac=0.18,
    ),
    "shaky_elder_hand": VirtualScribe(
        name="shaky_elder_hand",
        nib_type="worn_reed",
        nib_width_em=0.078,
        nib_angle_deg=36.0,
        nib_aspect=0.38,
        slant_deg=6.0,
        baseline_drift_em=0.048,
        glyph_scale_jitter=0.072,
        glyph_tilt_deg=4.0,
        spatial_drift=0.032,
        stroke_slip=0.028,
        stroke_rot_deg=3.8,
        overshoot=0.048,
        loop_gap_prob=0.48,
        hurry=0.30,
        tremor=0.012,
        sharp_corner_jitter=0.36,
        ink_pooling=0.24,
        ink_depletion=0.30,
        dip_cycle_chars=15,
        edge_roughness=0.15,
        pen_lift_prob=0.28,
        pen_lift_max_frac=0.24,
    ),
}


def sample_virtual_scribe(
    rng: np.random.Generator,
    preset: str | None = None,
    *,
    jitter_strength: float = 1.0,
    with_identity: bool = True,
    exaggeration: float = 0.85,
) -> VirtualScribe:
    """Sample a plausible historical virtual scribe with a persistent fake scribal hand identity."""
    names = list(VIRTUAL_SCRIBES.keys())
    base_name = preset if (preset and preset in VIRTUAL_SCRIBES) else str(names[int(rng.integers(0, len(names)))])
    base = VIRTUAL_SCRIBES[base_name]
    ident = sample_scribe_identity(rng, exaggeration=exaggeration) if with_identity else None
    s = float(np.clip(jitter_strength, 0.0, 2.0))
    if s <= 1e-4:
        return base.copy(identity=ident)
    return base.copy(
        nib_width_em=float(np.clip(base.nib_width_em * rng.uniform(1.0 - 0.14 * s, 1.0 + 0.16 * s), 0.034, 0.125)),
        nib_angle_deg=float(np.clip(base.nib_angle_deg + rng.normal(0.0, 5.5 * s), -65.0, 75.0)),
        nib_aspect=float(np.clip(base.nib_aspect * rng.uniform(1.0 - 0.15 * s, 1.0 + 0.15 * s), 0.16, 0.85)),
        slant_deg=float(np.clip(base.slant_deg + rng.normal(0.0, 4.5 * s), -10.0, 28.0)),
        hurry=float(np.clip(base.hurry + rng.normal(0.0, 0.12 * s), 0.02, 0.92)),
        overshoot=float(np.clip(base.overshoot * rng.uniform(0.75, 1.30), 0.005, 0.11)),
        stroke_slip=float(np.clip(base.stroke_slip * rng.uniform(0.75, 1.30), 0.004, 0.055)),
        spatial_drift=float(np.clip(base.spatial_drift * rng.uniform(0.75, 1.30), 0.005, 0.055)),
        tremor=float(np.clip(base.tremor * rng.uniform(0.7, 1.35), 0.0, 0.018)),
        ink_depletion=float(np.clip(base.ink_depletion * rng.uniform(0.75, 1.25), 0.04, 0.55)),
        pen_lift_prob=float(np.clip(base.pen_lift_prob * rng.uniform(0.7, 1.35), 0.0, 0.45)),
        identity=ident,
    )


# ---------------------------------------------------------------------------
# 2. Curve Geometry & Kinematic Perturbation Pipeline
# ---------------------------------------------------------------------------


def chaikin_subdivide(pts: np.ndarray, iterations: int = 2, closed: bool = False) -> np.ndarray:
    """Subdivide a polyline via Chaikin corner-cutting for smooth calligraphic curves."""
    arr = np.asarray(pts, dtype=np.float32)
    if len(arr) < 3 or iterations <= 0:
        return arr.copy()
    for _ in range(iterations):
        if closed:
            p0 = arr
            p1 = np.roll(arr, -1, axis=0)
            q = 0.75 * p0 + 0.25 * p1
            r = 0.25 * p0 + 0.75 * p1
            out = np.empty((len(arr) * 2, 2), dtype=np.float32)
            out[0::2] = q
            out[1::2] = r
            arr = out
        else:
            p0 = arr[:-1]
            p1 = arr[1:]
            q = 0.75 * p0 + 0.25 * p1
            r = 0.25 * p0 + 0.75 * p1
            out = np.empty((len(arr) * 2, 2), dtype=np.float32)
            out[0] = arr[0]
            out[1:-1:2] = q
            out[2:-1:2] = r
            out[-1] = arr[-1]
            arr = out
    if closed and len(arr) >= 2:
        arr = np.vstack([arr, arr[0:1]])
    return arr


def resample_polyline(pts: np.ndarray, step: float = 0.02, max_pts: int = 240) -> tuple[np.ndarray, np.ndarray]:
    """Resample polyline by uniform arc length. Returns `(resampled_pts, normalized_s)`."""
    arr = np.asarray(pts, dtype=np.float32)
    if len(arr) <= 1:
        return arr.copy(), np.zeros((len(arr),), dtype=np.float32)
    diffs = np.diff(arr, axis=0)
    seglens = np.hypot(diffs[:, 0], diffs[:, 1])
    total = float(seglens.sum())
    if total < 1e-6:
        return arr[:1].copy(), np.zeros((1,), dtype=np.float32)
    cum = np.concatenate([[0.0], np.cumsum(seglens)]).astype(np.float32)
    n_out = int(np.clip(math.ceil(total / max(1e-4, step)) + 1, 2, max_pts))
    s_new = np.linspace(0.0, total, n_out, dtype=np.float32)
    xs = np.interp(s_new, cum, arr[:, 0])
    ys = np.interp(s_new, cum, arr[:, 1])
    out = np.stack([xs, ys], axis=1).astype(np.float32)
    return out, (s_new / total).astype(np.float32)


def _gaussian_smooth_1d(vals: np.ndarray, sigma: float, preserve_endpoints: bool = True) -> np.ndarray:
    """Smooth 1D or (N, D) array with a small Gaussian kernel (pure NumPy)."""
    if sigma <= 0.15 or len(vals) < 4:
        return vals.copy()
    radius = max(1, int(math.ceil(sigma * 2.5)))
    radius = min(radius, len(vals) - 1)
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    if vals.ndim == 1:
        padded = np.pad(vals, (radius, radius), mode="edge")
        out = np.convolve(padded, k, mode="valid").astype(np.float32)
    else:
        out = np.empty_like(vals, dtype=np.float32)
        for c in range(vals.shape[1]):
            padded = np.pad(vals[:, c], (radius, radius), mode="edge")
            out[:, c] = np.convolve(padded, k, mode="valid")
    if preserve_endpoints and len(out) >= 2:
        out[0] = vals[0]
        out[-1] = vals[-1]
    return out


def _sample_smooth_warp_grid(
    rng: np.random.Generator,
    amplitude: float,
    grid_n: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a smooth 2D displacement grid over [-0.2, 1.4] x [-0.2, 1.2] for coherent hand drift."""
    dx = rng.normal(0.0, amplitude, size=(grid_n, grid_n)).astype(np.float32)
    dy = rng.normal(0.0, amplitude, size=(grid_n, grid_n)).astype(np.float32)
    return dx, dy


def _eval_warp_grid(pts: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Bilinearly evaluate smooth spatial hand-drift grid on (N, 2) normalized coordinates."""
    gh, gw = dx.shape
    u = np.clip((pts[:, 0] + 0.2) / 1.6, 0.0, 0.9999) * (gw - 1)
    v = np.clip((pts[:, 1] + 0.2) / 1.4, 0.0, 0.9999) * (gh - 1)
    x0 = np.floor(u).astype(np.int32)
    y0 = np.floor(v).astype(np.int32)
    x1 = np.minimum(x0 + 1, gw - 1)
    y1 = np.minimum(y0 + 1, gh - 1)
    wx = (u - x0).astype(np.float32)
    wy = (v - y0).astype(np.float32)

    def _bilerp(g: np.ndarray) -> np.ndarray:
        return (
            (1 - wy) * ((1 - wx) * g[y0, x0] + wx * g[y0, x1])
            + wy * ((1 - wx) * g[y1, x0] + wx * g[y1, x1])
        )

    out = pts.copy()
    out[:, 0] += _bilerp(dx)
    out[:, 1] += _bilerp(dy)
    return out


def perturb_glyph_strokes(
    glyph: GlyphStrokes,
    scribe: VirtualScribe,
    rng: np.random.Generator,
    *,
    apply_slant: bool = True,
) -> GlyphStrokes:
    """Apply persistent fake-scribe anatomy + per-letter habits + fresh handwriting kinematics."""
    if not glyph.strokes:
        return glyph.copy()

    ident = scribe.identity
    if ident is not None:
        base_glyph = apply_scribe_anatomy(glyph, ident, corner_jitter=scribe.sharp_corner_jitter, rng=rng)
    elif scribe.sharp_corner_jitter > 1e-4:
        base_glyph = apply_curvature_sculpting(glyph, None, corner_jitter=scribe.sharp_corner_jitter, rng=rng)
    else:
        base_glyph = glyph
    habit: dict[str, Any] | None = None
    h_w = 0.0
    if ident is not None:
        h_w = float(np.clip(ident.habit_strength, 0.0, 0.95))
        habit = ident.get_char_habit(
            base_glyph.char,
            drift_amp=scribe.spatial_drift,
            slip_amp=scribe.stroke_slip,
            rot_amp=scribe.stroke_rot_deg,
            scale_amp=scribe.glyph_scale_jitter,
            n_strokes=len(base_glyph.strokes),
        )

    # 1. Coherent spatial hand-drift field (blends persistent per-char scribe habit + fresh micro-jitter!)
    fresh_dx, fresh_dy = _sample_smooth_warp_grid(rng, scribe.spatial_drift)
    if habit is not None:
        warp_dx = h_w * habit["dx_grid"] + (1.0 - h_w) * fresh_dx
        warp_dy = h_w * habit["dy_grid"] + (1.0 - h_w) * fresh_dy
    else:
        warp_dx, warp_dy = fresh_dx, fresh_dy

    # 2. Glyph-level scale & micro-rotation around glyph center
    sx_f = float(np.clip(1.0 + rng.normal(0.0, scribe.glyph_scale_jitter), 0.78, 1.24))
    sy_f = float(np.clip(1.0 + rng.normal(0.0, scribe.glyph_scale_jitter), 0.80, 1.22))
    rot_f = float(rng.normal(0.0, scribe.glyph_tilt_deg))
    if habit is not None:
        sx = float(np.clip(h_w * habit["sx"] + (1.0 - h_w) * sx_f, 0.76, 1.28))
        sy = float(np.clip(h_w * habit["sy"] + (1.0 - h_w) * sy_f, 0.78, 1.26))
        glyph_rot = math.radians(h_w * habit["rot_deg"] + (1.0 - h_w) * rot_f)
    else:
        sx, sy = sx_f, sy_f
        glyph_rot = math.radians(rot_f)
    cg, sg = math.cos(glyph_rot), math.sin(glyph_rot)
    cx_g = base_glyph.advance * 0.5
    cy_g = base_glyph.baseline_y * 0.65

    slant_shear = math.tan(math.radians(scribe.slant_deg)) if apply_slant else 0.0

    new_strokes: list[Stroke] = []
    for s_idx, st in enumerate(base_glyph.strokes):
        pts = st.points.copy()
        if st.is_dot or len(pts) == 1:
            p = _eval_warp_grid(pts, warp_dx, warp_dy)
            tx_d = float(rng.normal(0.0, scribe.stroke_slip * 0.8))
            ty_d = float(rng.normal(0.0, scribe.stroke_slip * 0.8))
            if habit is not None and s_idx < len(habit["stroke_tx"]):
                tx_d = h_w * float(habit["stroke_tx"][s_idx]) * 0.8 + (1.0 - h_w) * tx_d
                ty_d = h_w * float(habit["stroke_ty"][s_idx]) * 0.8 + (1.0 - h_w) * ty_d
            p[:, 0] += tx_d
            p[:, 1] += ty_d
            rx = (p[:, 0] - cx_g) * sx
            ry = (p[:, 1] - cy_g) * sy
            px = cx_g + rx * cg - ry * sg
            py = cy_g + rx * sg + ry * cg
            if slant_shear != 0.0:
                px = px - slant_shear * (py - base_glyph.baseline_y)
            new_strokes.append(
                Stroke(
                    points=np.stack([px, py], axis=1).astype(np.float32),
                    pressure=None if st.pressure is None else st.pressure.copy(),
                    role=st.role,
                    closed=False,
                    is_dot=True,
                    source_radii=None if st.source_radii is None else st.source_radii.copy(),
                )
            )
            continue

        # Detect sharp geometric polygons (triangles/squares with <=5 vertices) so hurry doesn't melt them into blobs
        is_closed = bool(st.closed)
        is_sharp_poly = is_closed and len(pts) <= 6

        # Compute raw arc length to damp slip/overshoot on tiny sub-strokes
        if len(pts) >= 2:
            raw_d = np.diff(pts, axis=0)
            raw_len = float(np.hypot(raw_d[:, 0], raw_d[:, 1]).sum())
        else:
            raw_len = 0.0
        len_damp = float(np.clip(raw_len / 0.24, 0.22, 1.0))

        # Handle closed-loop kinematic imperfection AFTER densifying so a 4-vertex triangle never drops a whole side!
        if is_closed and len(pts) >= 3:
            if float(np.hypot(*(pts[0] - pts[-1]))) > 1e-3:
                pts = np.vstack([pts, pts[0:1]])
            pts_dense, _ = resample_polyline(pts, step=0.028, max_pts=72)
            if len(pts_dense) >= 6:
                ring = pts_dense[:-1]
                if ident is not None:
                    # Scribe consistently starts/leaves loops near their habitual clock phase!
                    phase = (ident.loop_open_phase + float(rng.normal(0.0, 0.06))) % 1.0
                    start_idx = int(round(phase * (len(ring) - 1))) % len(ring)
                else:
                    start_idx = int(rng.integers(0, len(ring)))
                ring = np.roll(ring, -start_idx, axis=0)
                pts = np.vstack([ring, ring[0:1]])
                if rng.random() < scribe.loop_gap_prob:
                    if rng.random() < 0.50:
                        cut = max(4, int(round(len(pts) * rng.uniform(0.91, 0.96))))
                        pts = pts[:cut]
                        is_closed = False
                    else:
                        extra = max(2, int(round(len(pts) * rng.uniform(0.05, 0.10))))
                        extra = min(extra, len(pts) - 2)
                        tail = pts[1 : 1 + extra].copy()
                        tail += rng.normal(0.0, scribe.stroke_slip * 0.45, size=tail.shape).astype(np.float32)
                        pts = np.vstack([pts, tail])
                        is_closed = False

        # Smooth coherent spatial warp
        pts = _eval_warp_grid(pts, warp_dx, warp_dy)

        # Per-stroke independent slip & micro-rotation (blends persistent per-stroke habit + fresh micro-jitter!)
        scx, scy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        rot_s_f = float(rng.normal(0.0, scribe.stroke_rot_deg * len_damp))
        tx_f = float(rng.normal(0.0, scribe.stroke_slip * len_damp))
        ty_f = float(rng.normal(0.0, scribe.stroke_slip * len_damp))
        if habit is not None and s_idx < len(habit["stroke_tx"]):
            st_rot = math.radians(h_w * float(habit["stroke_rot"][s_idx]) * len_damp + (1.0 - h_w) * rot_s_f)
            tx = h_w * float(habit["stroke_tx"][s_idx]) * len_damp + (1.0 - h_w) * tx_f
            ty = h_w * float(habit["stroke_ty"][s_idx]) * len_damp + (1.0 - h_w) * ty_f
        else:
            st_rot = math.radians(rot_s_f)
            tx, ty = tx_f, ty_f
        cs, ss = math.cos(st_rot), math.sin(st_rot)
        st_scale = float(np.clip(1.0 + rng.normal(0.0, scribe.glyph_scale_jitter * 0.45 * len_damp), 0.88, 1.13))
        dx0 = (pts[:, 0] - scx) * st_scale
        dy0 = (pts[:, 1] - scy) * st_scale
        pts[:, 0] = scx + dx0 * cs - dy0 * ss + tx
        pts[:, 1] = scy + dx0 * ss + dy0 * cs + ty

        # Start & end tangent overshoot / undershoot for open strokes (damped for short sub-strokes)
        eff_over = scribe.overshoot * len_damp
        if (not is_closed) and len(pts) >= 2 and eff_over > 1e-4:
            v_start = pts[0] - pts[1]
            n_start = float(np.hypot(v_start[0], v_start[1]))
            if n_start > 1e-4:
                ext0 = float(rng.normal(0.0, eff_over * 0.50))
                if ext0 > 0.005:
                    pts = np.vstack([pts[0:1] + (v_start / n_start) * ext0, pts])
                elif ext0 < -0.005 and len(pts) >= 3:
                    pts[0] = pts[0] - (v_start / n_start) * min(abs(ext0), n_start * 0.40)
            v_end = pts[-1] - pts[-2]
            n_end = float(np.hypot(v_end[0], v_end[1]))
            if n_end > 1e-4:
                ext1 = float(rng.normal(eff_over * 0.16, eff_over * 0.60))
                if ext1 > 0.005:
                    pts = np.vstack([pts, pts[-1:] + (v_end / n_end) * ext1])
                elif ext1 < -0.005 and len(pts) >= 3:
                    pts[-1] = pts[-1] - (v_end / n_end) * min(abs(ext1), n_end * 0.40)

        # Densify along arc length before hurry-rounding & tremor
        pts, s_norm = resample_polyline(pts, step=0.022, max_pts=180)

        # Interpolate pressure & source radii onto resampled curve
        p_out: np.ndarray | None = None
        if st.pressure is not None and len(st.pressure) >= 2:
            p_out = np.interp(s_norm, np.linspace(0.0, 1.0, len(st.pressure)), st.pressure).astype(np.float32)
        r_out: np.ndarray | None = None
        if st.source_radii is not None and len(st.source_radii) >= 2:
            r_out = np.interp(s_norm, np.linspace(0.0, 1.0, len(st.source_radii)), st.source_radii).astype(np.float32)

        # Hurry-driven kinematic corner rounding (gentler on sharp triangles/squares!)
        if scribe.hurry > 0.05 and len(pts) >= 5:
            hurry_scale = 0.28 if is_sharp_poly else 1.0
            sigma = (0.45 + scribe.hurry * 2.4) * hurry_scale
            pts = _gaussian_smooth_1d(pts, sigma=sigma, preserve_endpoints=not is_closed)

        # Micro-tremor perpendicular to stroke tangent
        if scribe.tremor > 1e-4 and len(pts) >= 4:
            tang = np.gradient(pts, axis=0)
            tlen = np.maximum(1e-5, np.hypot(tang[:, 0], tang[:, 1]))
            nx = -tang[:, 1] / tlen
            ny = tang[:, 0] / tlen
            raw_shake = rng.normal(0.0, scribe.tremor, size=len(pts)).astype(np.float32)
            shake = _gaussian_smooth_1d(raw_shake, sigma=1.1, preserve_endpoints=False)
            pts[:, 0] += nx * shake
            pts[:, 1] += ny * shake

        # Glyph-level scale, rotation & italic slant
        rx = (pts[:, 0] - cx_g) * sx
        ry = (pts[:, 1] - cy_g) * sy
        pts[:, 0] = cx_g + rx * cg - ry * sg
        pts[:, 1] = cy_g + rx * sg + ry * cg
        if slant_shear != 0.0:
            pts[:, 0] = pts[:, 0] - slant_shear * (pts[:, 1] - glyph.baseline_y)

        new_strokes.append(
            Stroke(
                points=pts.astype(np.float32),
                pressure=p_out,
                role=st.role,
                closed=is_closed,
                is_dot=False,
                source_radii=r_out,
            )
        )

    return GlyphStrokes(
        char=base_glyph.char,
        strokes=new_strokes,
        advance=max(0.16, base_glyph.advance * sx),
        baseline_y=base_glyph.baseline_y,
        source=base_glyph.source,
        variant_id=base_glyph.variant_id,
    )


# ---------------------------------------------------------------------------
# 3. 2x-Supersampled Calligraphic Nib Polygon Sweeper
# ---------------------------------------------------------------------------


def _draw_nib_stroke_on_canvas(
    canvas: np.ndarray,
    pts_px: np.ndarray,
    scribe: VirtualScribe,
    em_px: float,
    *,
    role: str = "primary",
    is_dot: bool = False,
    pressure: np.ndarray | None = None,
    source_radii: np.ndarray | None = None,
    ink_level: float = 1.0,
    rng: np.random.Generator | None = None,
) -> None:
    """Sweep a virtual calligraphic nib along `pts_px` directly onto a float32 optical-density canvas."""
    if len(pts_px) == 0:
        return

    thin_faint = (
        float(np.clip(scribe.identity.thin_glyph_faintness, 0.0, 0.65))
        if scribe.identity is not None
        else 0.0
    )
    if role == "thin_faint":
        role_mult = max(0.62, 1.0 - 0.30 * thin_faint)
    elif role == "dot_faint":
        role_mult = max(0.70, 1.0 - 0.22 * thin_faint)
    else:
        role_mult = 1.0 if role == "primary" else scribe.secondary_scale
    base_w = max(1.2, scribe.nib_width_em * em_px * role_mult)
    alpha_rad = math.radians(scribe.nib_angle_deg)
    # In screen coordinates (+x right, +y down), nib flat edge tilts bottom-left -> top-right:
    ux, uy = math.cos(alpha_rad), -math.sin(alpha_rad)
    vx, vy = math.sin(alpha_rad), math.cos(alpha_rad)

    faint_mult = (
        (1.0 - 0.82 * thin_faint)
        if role == "thin_faint"
        else ((1.0 - 0.52 * thin_faint) if role == "dot_faint" else 1.0)
    )
    min_dens = 0.16 if role in ("thin_faint", "dot_faint") else 0.25
    base_density = float(np.clip(0.86 * ink_level * faint_mult, min_dens, 1.0))

    # Dot / dab rendering (authentic diamond/oval quill dab!)
    if is_dot or len(pts_px) == 1:
        p = pts_px[0]
        r_a = max(1.2, base_w * 0.68)
        r_b = max(1.0, base_w * max(0.45, scribe.nib_aspect * 1.45))
        angles = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
        poly = np.stack(
            [
                p[0] + r_a * np.cos(angles) * ux + r_b * np.sin(angles) * vx,
                p[1] + r_a * np.cos(angles) * uy + r_b * np.sin(angles) * vy,
            ],
            axis=1,
        )
        tmp = np.zeros_like(canvas)
        cv2.fillPoly(tmp, [np.round(poly).astype(np.int32)], min(1.0, base_density * (1.0 + scribe.ink_pooling * 0.6)), lineType=cv2.LINE_AA)
        np.maximum(canvas, tmp, out=canvas)
        return

    # Densify pixel coordinates to ~1.5 px spacing so curves & nib transitions stay silky smooth
    diffs = np.diff(pts_px, axis=0)
    seglens = np.hypot(diffs[:, 0], diffs[:, 1])
    total_len = float(seglens.sum())
    if total_len < 0.8:
        _draw_nib_stroke_on_canvas(canvas, pts_px[:1], scribe, em_px, role=role, is_dot=True, ink_level=ink_level)
        return

    n_dense = int(np.clip(math.ceil(total_len / 1.6) + 1, max(3, len(pts_px)), 420))
    cum = np.concatenate([[0.0], np.cumsum(seglens)])
    s_dense = np.linspace(0.0, total_len, n_dense, dtype=np.float32)
    px = np.interp(s_dense, cum, pts_px[:, 0]).astype(np.float32)
    py = np.interp(s_dense, cum, pts_px[:, 1]).astype(np.float32)
    s_norm = s_dense / max(1e-5, total_len)

    # Tangent vectors & curvature (for pointed-nib downstroke swell + corner ink pooling!)
    tx = np.gradient(px)
    ty = np.gradient(py)
    tmag = np.maximum(1e-5, np.hypot(tx, ty))
    tx_u = tx / tmag
    ty_u = ty / tmag
    # Curvature estimate: turning angle between consecutive unit tangents
    dot_turn = np.ones(n_dense, dtype=np.float32)
    if n_dense >= 3:
        dot_turn[1:-1] = np.clip(tx_u[:-2] * tx_u[2:] + ty_u[:-2] * ty_u[2:], -1.0, 1.0)
    turn_sharpness = np.clip((1.0 - dot_turn) * 0.5, 0.0, 1.0)

    # Per-point pressure profile: gentle entry landing + tapered exit lift
    p_prof = np.ones(n_dense, dtype=np.float32)
    entry_fade = np.clip(s_norm / 0.10, 0.0, 1.0)
    exit_fade = np.clip((1.0 - s_norm) / 0.14, 0.0, 1.0)
    p_prof *= (0.74 + 0.26 * entry_fade) * (0.64 + 0.36 * exit_fade)
    if pressure is not None and len(pressure) >= 2:
        p_in = np.interp(s_norm, np.linspace(0.0, 1.0, len(pressure)), pressure).astype(np.float32)
        p_prof *= np.clip(p_in, 0.35, 1.75)

    # Optional blend with original font stroke width (when skeletonized from a TTF)
    if source_radii is not None and scribe.preserve_source_radii > 0.01 and len(source_radii) >= 2:
        r_in = np.interp(s_norm, np.linspace(0.0, 1.0, len(source_radii)), source_radii).astype(np.float32)
        src_w = np.clip(r_in * 2.0 * em_px, 1.2, em_px * 0.24)
        blend = float(np.clip(scribe.preserve_source_radii, 0.0, 1.0))
        w_arr = (1.0 - blend) * (base_w * p_prof) + blend * (src_w * (0.85 + 0.15 * p_prof))
    else:
        w_arr = base_w * p_prof

    # Pointed quill swells on downward motion (ty_u > 0) and thins on upstrokes!
    if scribe.nib_type == "pointed_quill":
        down_swell = 0.50 + 0.72 * np.clip(ty_u, 0.0, 1.0)
        w_arr = w_arr * down_swell
    elif scribe.nib_type == "worn_reed" and rng is not None:
        # Subtle irregular edge pressure flutter for worn reed pen
        flutter = _gaussian_smooth_1d(rng.normal(1.0, 0.08, size=n_dense).astype(np.float32), sigma=2.0, preserve_endpoints=False)
        w_arr = w_arr * np.clip(flutter, 0.76, 1.26)

    # Per-segment optical density: pooling at pen-down start & sharp corners, slight fade along stroke
    dens_arr = base_density * (
        1.0
        + scribe.ink_pooling * (0.55 * np.exp(-s_norm * 9.0) + 0.85 * turn_sharpness)
        - 0.08 * s_norm
    )
    dens_arr = np.clip(dens_arr, 0.20, 1.0).astype(np.float32)

    # Physical pen-contact dropouts: late touch-down, early lift-off, or mid-stroke dry-nib fiber skip
    contact_env = np.ones(n_dense, dtype=np.float32)
    if (
        rng is not None
        and scribe.pen_lift_prob > 1e-4
        and total_len >= em_px * 0.16
        and n_dense >= 6
    ):
        eff_prob = float(np.clip(scribe.pen_lift_prob * (1.35 if role == "flourish" else 1.0), 0.0, 0.85))
        if rng.random() < eff_prob:
            max_f = float(np.clip(scribe.pen_lift_max_frac, 0.08, 0.30))
            mode_u = float(rng.random())
            dry_whisper = float(rng.uniform(0.0, 0.08)) if rng.random() < 0.35 else 0.0
            if mode_u < 0.36:
                # Late pen touch-down: hand moves before nib catches capillary ink
                drop_f = float(rng.uniform(0.08, max_f))
                ramp = np.clip((s_norm - drop_f) / 0.075, 0.0, 1.0)
                contact_env = dry_whisper + (1.0 - dry_whisper) * (ramp * ramp * (3.0 - 2.0 * ramp))
            elif mode_u < 0.72:
                # Early pen lift-off: quill lifts moving toward next stroke
                drop_f = float(rng.uniform(0.09, max_f))
                ramp = np.clip(((1.0 - drop_f) - s_norm) / 0.085, 0.0, 1.0)
                contact_env = dry_whisper + (1.0 - dry_whisper) * (ramp * ramp * (3.0 - 2.0 * ramp))
            else:
                # Mid-stroke dry-nib skip over rough paper tooth
                gap_w = float(rng.uniform(0.06, min(0.18, max_f * 0.85)))
                gap_c = float(rng.uniform(0.28, 0.72))
                dist_c = np.abs(s_norm - gap_c)
                ramp = np.clip((dist_c - 0.5 * gap_w) / 0.055, 0.0, 1.0)
                contact_env = dry_whisper + (1.0 - dry_whisper) * (ramp * ramp * (3.0 - 2.0 * ramp))
            dens_arr = (dens_arr * contact_env).astype(np.float32)
            w_arr = (w_arr * (0.42 + 0.58 * contact_env)).astype(np.float32)

    stroke_buf = np.zeros_like(canvas)

    if scribe.nib_type in ("broad_quill", "worn_reed"):
        # Exact oriented chisel-nib polygon sweep!
        # Nib half-vectors: a = (w/2)*u (broad edge), b = (h/2)*v (hairline thickness)
        h_arr = np.maximum(0.95, w_arr * scribe.nib_aspect)
        ax_arr = 0.5 * w_arr * ux
        ay_arr = 0.5 * w_arr * uy
        bx_arr = 0.5 * h_arr * vx
        by_arr = 0.5 * h_arr * vy

        # Start & end chisel nib footprints (skip when pen is lifted off the parchment!)
        for idx_cap in (0, n_dense - 1):
            if float(dens_arr[idx_cap]) < 0.04:
                continue
            ax_c, ay_c = float(ax_arr[idx_cap]), float(ay_arr[idx_cap])
            bx_c, by_c = float(bx_arr[idx_cap]), float(by_arr[idx_cap])
            cx_c, cy_c = float(px[idx_cap]), float(py[idx_cap])
            cap = np.array(
                [
                    [cx_c + ax_c + bx_c, cy_c + ay_c + by_c],
                    [cx_c + ax_c - bx_c, cy_c + ay_c - by_c],
                    [cx_c - ax_c - bx_c, cy_c - ay_c - by_c],
                    [cx_c - ax_c + bx_c, cy_c - ay_c + by_c],
                ],
                dtype=np.float32,
            )
            cv2.fillConvexPoly(stroke_buf, np.round(cap).astype(np.int32), float(dens_arr[idx_cap]), lineType=cv2.LINE_AA)

        # Sweep each micro-segment using the extreme nib offsets perpendicular to motion
        for i in range(n_dense - 1):
            d_val = float(0.5 * (dens_arr[i] + dens_arr[i + 1]))
            if d_val < 0.04:
                continue
            dx = float(px[i + 1] - px[i])
            dy = float(py[i + 1] - py[i])
            if dx * dx + dy * dy < 1e-4:
                continue
            # Perpendicular to segment: n = (-dy, dx)
            nx_s, ny_s = -dy, dx

            def _extreme(idx: int) -> tuple[float, float]:
                ax_i, ay_i = float(ax_arr[idx]), float(ay_arr[idx])
                bx_i, by_i = float(bx_arr[idx]), float(by_arr[idx])
                su = 1.0 if (ax_i * nx_s + ay_i * ny_s) >= 0.0 else -1.0
                sv = 1.0 if (bx_i * nx_s + by_i * ny_s) >= 0.0 else -1.0
                return (su * ax_i + sv * bx_i, su * ay_i + sv * by_i)

            ex0, ey0 = _extreme(i)
            ex1, ey1 = _extreme(i + 1)
            quad = np.array(
                [
                    [px[i] + ex0, py[i] + ey0],
                    [px[i + 1] + ex1, py[i + 1] + ey1],
                    [px[i + 1] - ex1, py[i + 1] - ey1],
                    [px[i] - ex0, py[i] - ey0],
                ],
                dtype=np.float32,
            )
            cv2.fillConvexPoly(stroke_buf, np.round(quad).astype(np.int32), d_val, lineType=cv2.LINE_AA)
            # Fill nib footprint at corners so sharp bends never leave triangular notches
            if turn_sharpness[i] > 0.12 and float(dens_arr[i]) >= 0.04:
                ax_c, ay_c = float(ax_arr[i]), float(ay_arr[i])
                bx_c, by_c = float(bx_arr[i]), float(by_arr[i])
                cap = np.array(
                    [
                        [px[i] + ax_c + bx_c, py[i] + ay_c + by_c],
                        [px[i] + ax_c - bx_c, py[i] + ay_c - by_c],
                        [px[i] - ax_c - bx_c, py[i] - ay_c - by_c],
                        [px[i] - ax_c + bx_c, py[i] - ay_c + by_c],
                    ],
                    dtype=np.float32,
                )
                cv2.fillConvexPoly(stroke_buf, np.round(cap).astype(np.int32), float(dens_arr[i]), lineType=cv2.LINE_AA)
    else:
        # Pointed quill / monoline stylus: smooth variable-radius capsule ribbon!
        nx_u = -ty_u
        ny_u = tx_u
        r_arr = np.maximum(0.8, 0.5 * w_arr)
        for i in range(n_dense - 1):
            d_val = float(0.5 * (dens_arr[i] + dens_arr[i + 1]))
            if d_val < 0.04:
                continue
            r0, r1 = float(r_arr[i]), float(r_arr[i + 1])
            quad = np.array(
                [
                    [px[i] + nx_u[i] * r0, py[i] + ny_u[i] * r0],
                    [px[i + 1] + nx_u[i + 1] * r1, py[i + 1] + ny_u[i + 1] * r1],
                    [px[i + 1] - nx_u[i + 1] * r1, py[i + 1] - ny_u[i + 1] * r1],
                    [px[i] - nx_u[i] * r0, py[i] - ny_u[i] * r0],
                ],
                dtype=np.float32,
            )
            cv2.fillConvexPoly(stroke_buf, np.round(quad).astype(np.int32), d_val, lineType=cv2.LINE_AA)
            if float(dens_arr[i]) >= 0.04:
                cv2.circle(stroke_buf, (int(round(px[i])), int(round(py[i]))), max(1, int(round(r0))), float(dens_arr[i]), -1, cv2.LINE_AA)
        if float(dens_arr[-1]) >= 0.04:
            cv2.circle(stroke_buf, (int(round(px[-1])), int(round(py[-1]))), max(1, int(round(float(r_arr[-1])))), float(dens_arr[-1]), -1, cv2.LINE_AA)

    # Beer-Lambert-like wet ink accumulation when strokes cross (subtle realistic darkening at overlaps!)
    canvas[:] = np.clip(1.0 - (1.0 - canvas) * (1.0 - stroke_buf * 0.96), 0.0, 1.0)


def render_glyph_strokes(
    glyph: GlyphStrokes,
    target_h: int,
    scribe: VirtualScribe,
    rng: np.random.Generator,
    *,
    perturb: bool = True,
    supersample: int = 2,
    ink_level: float = 1.0,
    tight_crop: bool = True,
) -> np.ndarray:
    """Render a `GlyphStrokes` object into an anti-aliased `uint8` ink mask `(H, W)`."""
    ss = max(1, int(supersample))
    em_px = float(max(22, int(target_h))) * ss
    g = perturb_glyph_strokes(glyph, scribe, rng) if perturb else glyph.copy()

    # Estimate bounding box across all perturbed strokes with generous padding
    all_pts = [s.points for s in g.strokes if len(s.points) > 0]
    if not all_pts:
        h_out = max(24, int(target_h))
        w_out = max(14, int(round(h_out * max(0.3, g.advance))))
        return np.zeros((h_out, w_out), dtype=np.uint8)

    cat = np.vstack(all_pts)
    pad = max(0.16, scribe.nib_width_em * 1.8)
    x_min = min(0.0, float(cat[:, 0].min())) - pad
    x_max = max(g.advance, float(cat[:, 0].max())) + pad
    y_min = min(0.0, float(cat[:, 1].min())) - pad
    y_max = max(1.0, float(cat[:, 1].max())) + pad

    w_ss = max(24, int(math.ceil((x_max - x_min) * em_px)))
    h_ss = max(24, int(math.ceil((y_max - y_min) * em_px)))
    canvas = np.zeros((h_ss, w_ss), dtype=np.float32)

    for st in g.strokes:
        pts_px = np.empty_like(st.points, dtype=np.float32)
        pts_px[:, 0] = (st.points[:, 0] - x_min) * em_px
        pts_px[:, 1] = (st.points[:, 1] - y_min) * em_px
        _draw_nib_stroke_on_canvas(
            canvas,
            pts_px,
            scribe,
            em_px,
            role=st.role,
            is_dot=st.is_dot,
            pressure=st.pressure,
            source_radii=st.source_radii,
            ink_level=ink_level,
            rng=rng,
        )

    # Optional micro paper-fiber modulation along ink edges
    if scribe.edge_roughness > 0.01:
        grain = rng.normal(1.0, scribe.edge_roughness, size=(max(4, h_ss // 2), max(4, w_ss // 2))).astype(np.float32)
        grain = cv2.resize(grain, (w_ss, h_ss), interpolation=cv2.INTER_LINEAR)
        edge_zone = (canvas > 0.05) & (canvas < 0.82)
        canvas[edge_zone] = np.clip(canvas[edge_zone] * grain[edge_zone], 0.0, 1.0)

    if ss > 1:
        h_out = max(12, int(round(h_ss / ss)))
        w_out = max(10, int(round(w_ss / ss)))
        canvas = cv2.resize(canvas, (w_out, h_out), interpolation=cv2.INTER_AREA)

    mask = np.clip(np.round(canvas * 250.0), 0, 255).astype(np.uint8)
    if tight_crop:
        ys, xs = np.where(mask > 8)
        if len(xs) >= 4:
            x0 = max(0, int(xs.min()) - 2)
            x1 = min(mask.shape[1], int(xs.max()) + 3)
            y0 = max(0, int(ys.min()) - 2)
            y1 = min(mask.shape[0], int(ys.max()) + 3)
            mask = mask[y0:y1, x0:x1]
    return mask


# ---------------------------------------------------------------------------
# 4. Universal Outline Font -> Centerline Skeleton Extractor (Pure NumPy/CV2)
# ---------------------------------------------------------------------------


def _build_redundant_skeleton_lut() -> list[bool]:
    """Precompute 256-entry LUT identifying 8-simple redundant pixels (deg>=2, single 8-CC neighbors).

    Removing a pixel marked True sequentially preserves exact 8-connectivity and all endpoints while
    eliminating 100% of 2x2 blobs and L-corner staircase pixels that create spurious degree-3 junctions.
    """
    ring = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    adj8: list[list[int]] = []
    for i, (y1, x1) in enumerate(ring):
        adj8.append([j for j, (y2, x2) in enumerate(ring) if j != i and abs(y1 - y2) <= 1 and abs(x1 - x2) <= 1])
    lut = [False] * 256
    for m in range(256):
        present = [i for i in range(8) if (m >> i) & 1]
        if len(present) < 2:
            continue
        present_set = set(present)
        seen = {present[0]}
        stack = [present[0]]
        while stack:
            cur = stack.pop()
            for nb in adj8[cur]:
                if nb in present_set and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        if len(seen) == len(present):
            lut[m] = True
    return lut


_REDUNDANT_SKELETON_LUT: list[bool] = _build_redundant_skeleton_lut()


def _zhang_suen_thin(binary: np.ndarray, max_iters: int = 48) -> np.ndarray:
    """Exact vectorized Zhang-Suen morphological thinning + minimal-8 simple-pixel pruning."""
    img = (binary > 0).astype(np.uint8)
    img = np.pad(img, 1, mode="constant", constant_values=0)

    for _ in range(max_iters):
        changed = False
        for step in (0, 1):
            p1 = img[1:-1, 1:-1]
            if not np.any(p1):
                return img[1:-1, 1:-1]
            p2 = img[0:-2, 1:-1]
            p3 = img[0:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, 0:-2]
            p8 = img[1:-1, 0:-2]
            p9 = img[0:-2, 0:-2]

            nb = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            trans = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                m1 = (p2 * p4 * p6) == 0
                m2 = (p4 * p6 * p8) == 0
            else:
                m1 = (p2 * p4 * p8) == 0
                m2 = (p2 * p6 * p8) == 0

            remove = (p1 == 1) & (nb >= 2) & (nb <= 6) & (trans == 1) & m1 & m2
            if np.any(remove):
                img[1:-1, 1:-1][remove] = 0
                changed = True
        if not changed:
            break

    # Sequential topology-preserving simple-pixel pruning (eliminates ALL L-elbows & 2x2 blobs!)
    lut = _REDUNDANT_SKELETON_LUT
    ys, xs = np.where(img[1:-1, 1:-1] > 0)
    fg = [(int(y) + 1, int(x) + 1) for y, x in zip(ys, xs)]
    for _ in range(3):
        removed_any = False
        next_fg: list[tuple[int, int]] = []
        for y, x in fg:
            if img[y, x] == 0:
                continue
            m = (
                (int(img[y - 1, x]) << 0)
                | (int(img[y - 1, x + 1]) << 1)
                | (int(img[y, x + 1]) << 2)
                | (int(img[y + 1, x + 1]) << 3)
                | (int(img[y + 1, x]) << 4)
                | (int(img[y + 1, x - 1]) << 5)
                | (int(img[y, x - 1]) << 6)
                | (int(img[y - 1, x - 1]) << 7)
            )
            if lut[m]:
                img[y, x] = 0
                removed_any = True
            else:
                next_fg.append((y, x))
        fg = next_fg
        if not removed_any:
            break

    return img[1:-1, 1:-1]


def _rdp_simplify(pts: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Ramer-Douglas-Peucker polyline simplification returning `(pts_out, kept_indices)`."""
    n = len(pts)
    if n <= 2 or eps <= 0.0:
        return pts.copy(), np.arange(n, dtype=np.int32)

    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        a = pts[i0]
        b = pts[i1]
        ab = b - a
        ab_len2 = float(ab[0] * ab[0] + ab[1] * ab[1])
        seg = pts[i0 + 1 : i1]
        if ab_len2 < 1e-9:
            dists = np.hypot(seg[:, 0] - a[0], seg[:, 1] - a[1])
        else:
            cross = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0]))
            dists = cross / math.sqrt(ab_len2)
        idx_rel = int(np.argmax(dists))
        if float(dists[idx_rel]) > eps:
            mid = i0 + 1 + idx_rel
            keep[mid] = True
            stack.append((i0, mid))
            stack.append((mid, i1))
    idxs = np.where(keep)[0].astype(np.int32)
    return pts[idxs], idxs


def skeleton_to_strokes(
    binary_mask: np.ndarray,
    *,
    em_px: float,
    x_origin: float = 0.0,
    y_origin: float = 0.0,
    spur_radius_factor: float = 1.65,
    simplify_eps_px: float = 1.35,
) -> list[Stroke]:
    """Decompose a binary glyph mask into pruned, tangent-stitched 1D `Stroke` trajectories.

    Steps:
      1. Exact Zhang-Suen thinning + Euclidean distance transform (captures local stroke radius).
      2. Extract topological edges between endpoints (deg=1) and junction clusters (deg>=3),
         plus pure closed loops (all deg=2).
      3. Prune medial-axis corner/serif whiskers shorter than `spur_radius_factor * local_radius`.
      4. Stitch edges through crossing junctions (`X`, `t`, `k`, `+`, `☿`) by matching incoming and
         outgoing unit tangents (`dot < -0.35`).
      5. Simplify with Ramer-Douglas-Peucker and normalize into em-square coordinates.
    """
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    if int(mask_u8.sum()) < 4:
        return []

    dt = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    skel = _zhang_suen_thin(mask_u8)

    # Handle tiny isolated dots / periods that thin down to 1-4 pixels or vanish
    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    strokes: list[Stroke] = []
    covered_cc: set[int] = set()
    ys_all, xs_all = np.where(skel > 0)
    for y, x in zip(ys_all, xs_all):
        covered_cc.add(int(labels[y, x]))

    # Emit small compact blobs (dots on i/j, periods, diacritics) directly as dot strokes
    dot_ccs: set[int] = set()
    for cc_id in range(1, n_cc):
        area = int(stats[cc_id, cv2.CC_STAT_AREA])
        bw = int(stats[cc_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[cc_id, cv2.CC_STAT_HEIGHT])
        max_dim = max(bw, bh)
        aspect = min(bw, bh) / max(1.0, float(max_dim))
        if (cc_id not in covered_cc) or (max_dim <= max(8.0, em_px * 0.14) and aspect >= 0.52 and area <= (em_px * 0.15) ** 2):
            cx, cy = float(centroids[cc_id][0]), float(centroids[cc_id][1])
            rad = float(dt[labels == cc_id].max()) if np.any(labels == cc_id) else 2.0
            strokes.append(
                Stroke(
                    points=np.array([[(cx - x_origin) / em_px, (cy - y_origin) / em_px]], dtype=np.float32),
                    role="dot",
                    is_dot=True,
                    source_radii=np.array([rad / em_px], dtype=np.float32),
                )
            )
            dot_ccs.add(cc_id)

    # Mask out already-emitted dots from skeleton graph
    if dot_ccs:
        for cc_id in dot_ccs:
            skel[labels == cc_id] = 0

    pts_yx = list(zip(*np.where(skel > 0)))
    if not pts_yx:
        return strokes

    pix_set = set(pts_yx)
    nbr_offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for p in pix_set:
        y, x = p
        adj[p] = [(y + dy, x + dx) for dy, dx in nbr_offsets if (y + dy, x + dx) in pix_set]

    # Cluster adjacent junction pixels (deg >= 3) into single logical nodes
    junction_pix = {p for p, nbs in adj.items() if len(nbs) >= 3}
    junc_id_of: dict[tuple[int, int], int] = {}
    junc_centers: dict[int, tuple[float, float]] = {}
    jid = 0
    for jp in sorted(junction_pix):
        if jp in junc_id_of:
            continue
        comp: list[tuple[int, int]] = []
        q = [jp]
        junc_id_of[jp] = jid
        while q:
            cur = q.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb in junction_pix and nb not in junc_id_of:
                    junc_id_of[nb] = jid
                    q.append(nb)
        junc_centers[jid] = (
            float(np.mean([c[1] for c in comp])),  # x
            float(np.mean([c[0] for c in comp])),  # y
        )
        jid += 1

    # Helper to represent logical nodes: ("J", jid) for junction cluster, ("E", (y, x)) for endpoint
    endpoints = {p for p, nbs in adj.items() if len(nbs) == 1}
    isolated = {p for p, nbs in adj.items() if len(nbs) == 0}
    for p in isolated:
        y, x = p
        strokes.append(
            Stroke(
                points=np.array([[(x - x_origin) / em_px, (y - y_origin) / em_px]], dtype=np.float32),
                role="dot",
                is_dot=True,
                source_radii=np.array([float(dt[y, x]) / em_px], dtype=np.float32),
            )
        )

    # Trace every non-junction chain edge between critical nodes (endpoints / junctions)
    visited_edge_steps: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    # Each edge: dict(start_node, end_node, pixels_xy [(x, y)...], radii [...], closed=bool)
    edges: list[dict[str, Any]] = []

    def _node_of(p: tuple[int, int]) -> tuple[str, Any] | None:
        if p in junc_id_of:
            return ("J", junc_id_of[p])
        if p in endpoints:
            return ("E", p)
        return None

    def _trace_from(start_pix: tuple[int, int], next_pix: tuple[int, int]) -> None:
        if (start_pix, next_pix) in visited_edge_steps:
            return
        start_node = _node_of(start_pix)
        chain: list[tuple[int, int]] = [start_pix, next_pix]
        visited_edge_steps.add((start_pix, next_pix))
        visited_edge_steps.add((next_pix, start_pix))
        prev, cur = start_pix, next_pix
        while True:
            nd = _node_of(cur)
            if nd is not None:
                end_node = nd
                break
            cands = [nb for nb in adj[cur] if nb != prev]
            if not cands:
                end_node = ("E", cur)
                break
            nxt = cands[0]
            if (cur, nxt) in visited_edge_steps:
                end_node = ("E", cur)
                break
            visited_edge_steps.add((cur, nxt))
            visited_edge_steps.add((nxt, cur))
            chain.append(nxt)
            prev, cur = cur, nxt

        # Convert (y, x) chain to float (x, y) anchored cleanly at junction centers
        xy = [(float(p[1]), float(p[0])) for p in chain]
        rads = [float(dt[p[0], p[1]]) for p in chain]
        if start_node and start_node[0] == "J":
            xy[0] = junc_centers[start_node[1]]
        if end_node and end_node[0] == "J":
            xy[-1] = junc_centers[end_node[1]]
        edges.append(
            {
                "start": start_node,
                "end": end_node,
                "xy": np.asarray(xy, dtype=np.float32),
                "radii": np.asarray(rads, dtype=np.float32),
                "closed": False,
            }
        )

    # Start traces from every endpoint and every junction exit into non-junction pixels
    for ep in sorted(endpoints):
        for nb in adj[ep]:
            _trace_from(ep, nb)
    for jp in sorted(junction_pix):
        for nb in adj[jp]:
            if nb in junction_pix:
                # Direct link between two distinct junction clusters
                if junc_id_of[nb] != junc_id_of[jp]:
                    _trace_from(jp, nb)
                continue
            _trace_from(jp, nb)

    # Trace pure closed loops (e.g. 'O', '0', '☉' outer ring) where all pixels have degree 2
    visited_chain_pix = set()
    for a, b in visited_edge_steps:
        visited_chain_pix.add(a)
        visited_chain_pix.add(b)
    for p in sorted(pix_set):
        if p in visited_chain_pix or p in junction_pix or p in endpoints or p in isolated:
            continue
        if len(adj[p]) < 2:
            continue
        loop: list[tuple[int, int]] = [p]
        visited_chain_pix.add(p)
        prev, cur = p, adj[p][0]
        while cur != p:
            loop.append(cur)
            visited_chain_pix.add(cur)
            cands = [nb for nb in adj[cur] if nb != prev]
            if not cands:
                break
            nxt = cands[0]
            if nxt != p and nxt in visited_chain_pix:
                break
            prev, cur = cur, nxt
        if len(loop) >= 4:
            loop.append(loop[0])
            xy = np.asarray([(float(q[1]), float(q[0])) for q in loop], dtype=np.float32)
            rads = np.asarray([float(dt[q[0], q[1]]) for q in loop], dtype=np.float32)
            edges.append({"start": None, "end": None, "xy": xy, "radii": rads, "closed": True})

    # Step 3: Iterative radius-proportional spur pruning (eliminates serif/corner whiskers!)
    def _edge_arc_len(e: dict[str, Any]) -> float:
        pts = e["xy"]
        if len(pts) < 2:
            return 0.0
        d = np.diff(pts, axis=0)
        return float(np.hypot(d[:, 0], d[:, 1]).sum())

    for _ in range(4):
        junc_deg: dict[int, int] = {}
        for e in edges:
            for side in ("start", "end"):
                nd = e[side]
                if nd and nd[0] == "J":
                    junc_deg[nd[1]] = junc_deg.get(nd[1], 0) + 1
        kept: list[dict[str, Any]] = []
        pruned_any = False
        for e in edges:
            if e["closed"]:
                kept.append(e)
                continue
            s_nd, e_nd = e["start"], e["end"]
            is_spur_cand = (
                (s_nd and s_nd[0] == "E" and e_nd and e_nd[0] == "J" and junc_deg.get(e_nd[1], 0) >= 3)
                or (e_nd and e_nd[0] == "E" and s_nd and s_nd[0] == "J" and junc_deg.get(s_nd[1], 0) >= 3)
            )
            if is_spur_cand:
                arc_len = _edge_arc_len(e)
                local_r = float(np.percentile(e["radii"], 75)) if len(e["radii"]) > 0 else 2.5
                thresh = max(4.0, local_r * spur_radius_factor)
                if arc_len < thresh:
                    pruned_any = True
                    continue
            kept.append(e)
        edges = kept
        if not pruned_any:
            break

    # Step 3.5: Contract tiny junction-to-junction bridge edges (classic medial-axis X-crossing `>-<` split!)
    open_edges = [e for e in edges if not e["closed"]]
    closed_edges = [e for e in edges if e["closed"]]
    for _ in range(3):
        merged_bridge = False
        for bi, be in enumerate(open_edges):
            s_nd, e_nd = be["start"], be["end"]
            if s_nd and e_nd and s_nd[0] == "J" and e_nd[0] == "J" and s_nd[1] != e_nd[1]:
                arc_len = _edge_arc_len(be)
                local_r = float(np.percentile(be["radii"], 75)) if len(be["radii"]) > 0 else 2.5
                if arc_len < max(4.5, local_r * 1.75):
                    keep_j, drop_j = s_nd[1], e_nd[1]
                    mid_xy = (
                        0.5 * (junc_centers[keep_j][0] + junc_centers[drop_j][0]),
                        0.5 * (junc_centers[keep_j][1] + junc_centers[drop_j][1]),
                    )
                    junc_centers[keep_j] = mid_xy
                    open_edges.pop(bi)
                    for oe in open_edges:
                        if oe["start"] and oe["start"][0] == "J" and oe["start"][1] == drop_j:
                            oe["start"] = ("J", keep_j)
                            oe["xy"][0] = mid_xy
                        if oe["end"] and oe["end"][0] == "J" and oe["end"][1] == drop_j:
                            oe["end"] = ("J", keep_j)
                            oe["xy"][-1] = mid_xy
                    merged_bridge = True
                    break
        if not merged_bridge:
            break

    # Step 4: Tangent-continuity junction stitching!
    final_polylines: list[tuple[np.ndarray, np.ndarray, bool]] = []
    for e in closed_edges:
        final_polylines.append((e["xy"], e["radii"], True))

    def _outward_tangent(xy: np.ndarray, from_start: bool) -> np.ndarray:
        if len(xy) < 2:
            return np.array([1.0, 0.0], dtype=np.float32)
        k = min(len(xy) - 1, 7)
        vec = (xy[k] - xy[0]) if from_start else (xy[-1 - k] - xy[-1])
        nrm = float(np.hypot(vec[0], vec[1]))
        return (vec / nrm).astype(np.float32) if nrm > 1e-5 else np.array([1.0, 0.0], dtype=np.float32)

    # Build junction incidence table: jid -> list of (edge_idx, is_start_of_edge)
    junc_inc: dict[int, list[tuple[int, bool]]] = {}
    for idx, e in enumerate(open_edges):
        if e["start"] and e["start"][0] == "J":
            junc_inc.setdefault(e["start"][1], []).append((idx, True))
        if e["end"] and e["end"][0] == "J":
            junc_inc.setdefault(e["end"][1], []).append((idx, False))

    # Greedily pair incident edges at each junction whose tangents are straightest (dot closest to -1)
    # Any junction reduced to degree 2 by spur pruning merges unconditionally!
    link: dict[tuple[int, bool], tuple[int, bool]] = {}
    for _jid, inc in junc_inc.items():
        if len(inc) < 2:
            continue
        if len(inc) == 2 and inc[0][0] != inc[1][0]:
            link[inc[0]] = inc[1]
            link[inc[1]] = inc[0]
            continue
        pairs: list[tuple[float, tuple[int, bool], tuple[int, bool]]] = []
        for a_i in range(len(inc)):
            ea, sa = inc[a_i]
            ta = _outward_tangent(open_edges[ea]["xy"], sa)
            for b_i in range(a_i + 1, len(inc)):
                eb, sb = inc[b_i]
                if ea == eb:
                    continue
                tb = _outward_tangent(open_edges[eb]["xy"], sb)
                dot = float(ta[0] * tb[0] + ta[1] * tb[1])
                if dot < -0.22:
                    pairs.append((dot, (ea, sa), (eb, sb)))
        pairs.sort(key=lambda t: t[0])
        used_ends: set[tuple[int, bool]] = set()
        for _dot, end_a, end_b in pairs:
            if end_a in used_ends or end_b in used_ends:
                continue
            link[end_a] = end_b
            link[end_b] = end_a
            used_ends.add(end_a)
            used_ends.add(end_b)

    # Walk stitched chains of open_edges into continuous strokes
    visited_edge: set[int] = set()

    def _collect_chain(start_e: int, enter_at_start: bool) -> tuple[np.ndarray, np.ndarray, bool]:
        pts_list: list[np.ndarray] = []
        rad_list: list[np.ndarray] = []
        cur_e = start_e
        cur_from_start = enter_at_start
        closed_flag = False
        while True:
            visited_edge.add(cur_e)
            xy = open_edges[cur_e]["xy"]
            rd = open_edges[cur_e]["radii"]
            if not cur_from_start:
                xy = xy[::-1]
                rd = rd[::-1]
            if pts_list:
                pts_list.append(xy[1:])
                rad_list.append(rd[1:])
            else:
                pts_list.append(xy)
                rad_list.append(rd)
            exit_end = (cur_e, not cur_from_start)
            if exit_end not in link:
                break
            nxt_e, nxt_is_start = link[exit_end]
            if nxt_e == start_e:
                closed_flag = True
                break
            if nxt_e in visited_edge:
                break
            cur_e, cur_from_start = nxt_e, nxt_is_start
        return np.vstack(pts_list), np.concatenate(rad_list), closed_flag

    # First walk from unlinked endpoints
    for idx in range(len(open_edges)):
        if idx in visited_edge:
            continue
        if (idx, True) not in link:
            final_polylines.append(_collect_chain(idx, True))
        elif (idx, False) not in link:
            final_polylines.append(_collect_chain(idx, False))

    # Any remaining unvisited edges form closed stitched loops
    for idx in range(len(open_edges)):
        if idx not in visited_edge:
            final_polylines.append(_collect_chain(idx, True))

    # Step 5: Simplify, normalize to em-square, and order strokes naturally (top-to-bottom / left-to-right)
    for xy, rd, is_closed in final_polylines:
        if len(xy) < 2:
            continue
        d = np.diff(xy, axis=0)
        arc = float(np.hypot(d[:, 0], d[:, 1]).sum())
        if arc < 2.2:
            continue
        # Light pre-smoothing removes pixel-grid staircase jitter before RDP
        xy_sm = _gaussian_smooth_1d(xy, sigma=1.0, preserve_endpoints=not is_closed)
        xy_simp, kept_idx = _rdp_simplify(xy_sm, eps=simplify_eps_px)
        rd_simp = rd[kept_idx]
        norm_pts = np.empty_like(xy_simp, dtype=np.float32)
        norm_pts[:, 0] = (xy_simp[:, 0] - x_origin) / em_px
        norm_pts[:, 1] = (xy_simp[:, 1] - y_origin) / em_px
        norm_rads = (rd_simp / em_px).astype(np.float32)

        # Orient vertical-ish strokes top-to-bottom and horizontal-ish strokes left-to-right (natural ductus!)
        if not is_closed and len(norm_pts) >= 2:
            dx_net = float(norm_pts[-1, 0] - norm_pts[0, 0])
            dy_net = float(norm_pts[-1, 1] - norm_pts[0, 1])
            if (abs(dy_net) >= abs(dx_net) and dy_net < -0.02) or (abs(dx_net) > abs(dy_net) and dx_net < -0.02):
                norm_pts = norm_pts[::-1].copy()
                norm_rads = norm_rads[::-1].copy()

        # Classify secondary bars/crossbars vs primary body strokes
        role = "primary"
        if not is_closed and arc < em_px * 0.36 and abs(float(norm_pts[-1, 1] - norm_pts[0, 1])) < abs(float(norm_pts[-1, 0] - norm_pts[0, 0])) * 0.45:
            role = "bar"

        strokes.append(
            Stroke(
                points=norm_pts,
                role=role,
                closed=is_closed,
                is_dot=False,
                source_radii=norm_rads,
            )
        )

    # Order strokes: main strokes first (left/top to right/bottom), dots & bars last (just like a scribe!)
    def _stroke_sort_key(st: Stroke) -> tuple[int, float, float]:
        prio = 2 if st.is_dot else (1 if st.role == "bar" else 0)
        return (prio, float(st.points[:, 0].min()), float(st.points[:, 1].min()))

    strokes.sort(key=_stroke_sort_key)
    return strokes


def extract_ttf_skeleton_glyph(
    font_path: Path | str,
    ch: str,
    *,
    render_px: int = 128,
    spur_radius_factor: float = 1.65,
) -> GlyphStrokes | None:
    """Convert ANY character from ANY `.ttf` / `.otf` font into a clean 1D `GlyphStrokes` skeleton."""
    font = ImageFont.truetype(str(font_path), int(render_px))
    ascent, descent = font.getmetrics()
    em_px = float(max(32, ascent + descent))

    if ch.isspace():
        probe = ImageDraw.Draw(Image.new("L", (16, 16), 0))
        adv = float(probe.textlength(ch, font=font)) / em_px
        return GlyphStrokes(char=ch, strokes=[], advance=max(0.24, adv), baseline_y=ascent / em_px, source="ttf_skeleton")

    # Verify non-tofu glyph
    m_ch = np.asarray(font.getmask(ch), dtype=np.uint8)
    if m_ch.size == 0 or int(m_ch.max()) < 24:
        return None
    m_notdef = np.asarray(font.getmask("\uffff"), dtype=np.uint8)
    if m_ch.shape == m_notdef.shape and np.array_equal(m_ch, m_notdef):
        return None

    probe = ImageDraw.Draw(Image.new("L", (16, 16), 0))
    adv_px = max(12.0, float(probe.textlength(ch, font=font)))
    pad = int(round(em_px * 0.35))
    cw = max(64, int(math.ceil(adv_px + pad * 2)))
    ch_h = max(64, int(math.ceil(em_px + pad * 2)))
    im = Image.new("L", (cw, ch_h), 0)
    dr = ImageDraw.Draw(im)
    x_org = float(pad)
    y_org = float(pad)
    dr.text((x_org, y_org), ch, font=font, fill=255)
    arr = np.asarray(im, dtype=np.uint8)
    binary = (arr > 118).astype(np.uint8)
    if int(binary.sum()) < 8:
        return None

    strokes = skeleton_to_strokes(
        binary,
        em_px=em_px,
        x_origin=x_org,
        y_origin=y_org,
        spur_radius_factor=spur_radius_factor,
        simplify_eps_px=max(1.1, em_px * 0.011),
    )
    if not strokes:
        return None

    return GlyphStrokes(
        char=ch,
        strokes=strokes,
        advance=float(adv_px / em_px),
        baseline_y=float(ascent / em_px),
        source=f"ttf_skeleton:{Path(font_path).stem}",
        variant_id="skeleton_v1",
    )


# ---------------------------------------------------------------------------
# 5. Native Pure-Python TrueType (.ttf) Outline Extractor & Correlated Nudger
# ---------------------------------------------------------------------------


@dataclass
class TTFOutlineGlyph:
    """Extracted TrueType vector contours (list of closed (N, 2) polygons in normalized em units)."""

    char: str
    contours: list[np.ndarray]  # each (N, 2) float32 flattened closed contour
    advance: float
    baseline_y: float = 0.76


class _PureTTFOutlineParser:
    """Minimal pure-Python TrueType (`head`, `maxp`, `hhea`, `hmtx`, `cmap`, `loca`, `glyf`) parser.

    Supports both Format 4 (BMP) and Format 12 (full Unicode, including U+1F700 Alchemical Symbols!)
    `cmap` subtables plus both simple and compound TrueType glyphs — zero external font libraries.
    """

    def __init__(self, font_path: Path | str) -> None:
        self.path = Path(font_path)
        self.data = self.path.read_bytes()
        if len(self.data) < 12:
            raise ValueError(f"Invalid TTF file: {self.path}")
        sfnt = self.data[:4]
        if sfnt not in (b"\x00\x01\x00\x00", b"true"):
            raise ValueError(f"Not a TrueType glyf-outline font (sfnt={sfnt!r}): {self.path}")
        num_tables = struct.unpack(">H", self.data[4:6])[0]
        self.tables: dict[str, tuple[int, int]] = {}
        for i in range(num_tables):
            off = 12 + i * 16
            tag = self.data[off : off + 4].decode("ascii", errors="ignore")
            t_off, t_len = struct.unpack(">II", self.data[off + 8 : off + 16])
            self.tables[tag] = (t_off, t_len)
        for req in ("head", "maxp", "hhea", "hmtx", "cmap", "loca", "glyf"):
            if req not in self.tables:
                raise ValueError(f"Font {self.path.name} missing required TrueType table '{req}'")

        head_off, _ = self.tables["head"]
        self.units_per_em = struct.unpack(">H", self.data[head_off + 18 : head_off + 20])[0]
        self.index_to_loc_format = struct.unpack(">h", self.data[head_off + 50 : head_off + 52])[0]

        maxp_off, _ = self.tables["maxp"]
        self.num_glyphs = struct.unpack(">H", self.data[maxp_off + 4 : maxp_off + 6])[0]

        hhea_off, _ = self.tables["hhea"]
        self.ascent, self.descent = struct.unpack(">hh", self.data[hhea_off + 4 : hhea_off + 8])
        self.num_h_metrics = struct.unpack(">H", self.data[hhea_off + 34 : hhea_off + 36])[0]
        self.em_total = float(max(self.units_per_em, self.ascent - self.descent))

        self.cmap = self._parse_cmap()
        self.loca = self._parse_loca()
        self.advances = self._parse_hmtx()
        self._cache: dict[int, list[list[tuple[float, float, bool]]]] = {}

    def _parse_cmap(self) -> dict[int, int]:
        cmap_off, _ = self.tables["cmap"]
        num_sub = struct.unpack(">H", self.data[cmap_off + 2 : cmap_off + 4])[0]
        best_fmt12: int | None = None
        best_fmt4: int | None = None
        for i in range(num_sub):
            rec = cmap_off + 4 + i * 8
            plat, enc, sub_off = struct.unpack(">HHI", self.data[rec : rec + 8])
            abs_off = cmap_off + sub_off
            fmt = struct.unpack(">H", self.data[abs_off : abs_off + 2])[0]
            if fmt == 12 and plat in (0, 3):
                best_fmt12 = abs_off
            elif fmt == 4 and plat in (0, 3) and best_fmt4 is None:
                best_fmt4 = abs_off

        mapping: dict[int, int] = {}
        if best_fmt12 is not None:
            n_groups = struct.unpack(">I", self.data[best_fmt12 + 12 : best_fmt12 + 16])[0]
            pos = best_fmt12 + 16
            for _ in range(n_groups):
                start_c, end_c, start_gid = struct.unpack(">III", self.data[pos : pos + 12])
                pos += 12
                if end_c - start_c > 65536:
                    continue
                for cp in range(start_c, end_c + 1):
                    mapping[cp] = start_gid + (cp - start_c)
            if mapping:
                return mapping

        if best_fmt4 is not None:
            seg_x2 = struct.unpack(">H", self.data[best_fmt4 + 6 : best_fmt4 + 8])[0]
            seg_cnt = seg_x2 // 2
            end_off = best_fmt4 + 14
            start_off = end_off + seg_x2 + 2
            delta_off = start_off + seg_x2
            range_off = delta_off + seg_x2
            for i in range(seg_cnt):
                end_c = struct.unpack(">H", self.data[end_off + 2 * i : end_off + 2 * i + 2])[0]
                start_c = struct.unpack(">H", self.data[start_off + 2 * i : start_off + 2 * i + 2])[0]
                delta = struct.unpack(">h", self.data[delta_off + 2 * i : delta_off + 2 * i + 2])[0]
                r_off_addr = range_off + 2 * i
                r_off = struct.unpack(">H", self.data[r_off_addr : r_off_addr + 2])[0]
                if start_c == 0xFFFF and end_c == 0xFFFF:
                    break
                for cp in range(start_c, end_c + 1):
                    if r_off == 0:
                        gid = (cp + delta) & 0xFFFF
                    else:
                        idx_addr = r_off_addr + r_off + 2 * (cp - start_c)
                        if idx_addr + 2 > len(self.data):
                            gid = 0
                        else:
                            raw = struct.unpack(">H", self.data[idx_addr : idx_addr + 2])[0]
                            gid = 0 if raw == 0 else ((raw + delta) & 0xFFFF)
                    if gid > 0:
                        mapping[cp] = gid
        return mapping

    def _parse_loca(self) -> list[int]:
        loca_off, _ = self.tables["loca"]
        if self.index_to_loc_format == 0:
            vals = struct.unpack(f">{self.num_glyphs + 1}H", self.data[loca_off : loca_off + 2 * (self.num_glyphs + 1)])
            return [v * 2 for v in vals]
        vals = struct.unpack(f">{self.num_glyphs + 1}I", self.data[loca_off : loca_off + 4 * (self.num_glyphs + 1)])
        return list(vals)

    def _parse_hmtx(self) -> list[int]:
        hmtx_off, _ = self.tables["hmtx"]
        advs: list[int] = []
        for i in range(self.num_h_metrics):
            aw = struct.unpack(">H", self.data[hmtx_off + i * 4 : hmtx_off + i * 4 + 2])[0]
            advs.append(aw)
        last_aw = advs[-1] if advs else self.units_per_em // 2
        while len(advs) < self.num_glyphs:
            advs.append(last_aw)
        return advs

    def _read_glyph_contours_raw(self, gid: int, depth: int = 0) -> list[list[tuple[float, float, bool]]]:
        if depth > 6 or gid < 0 or gid >= self.num_glyphs:
            return []
        if gid in self._cache:
            return self._cache[gid]
        glyf_off, _ = self.tables["glyf"]
        g_start = self.loca[gid]
        g_end = self.loca[gid + 1]
        if g_end <= g_start:
            return []
        pos = glyf_off + g_start
        num_contours = struct.unpack(">h", self.data[pos : pos + 2])[0]
        pos += 10  # skip xMin, yMin, xMax, yMax

        contours: list[list[tuple[float, float, bool]]] = []
        if num_contours > 0:
            end_pts = list(struct.unpack(f">{num_contours}H", self.data[pos : pos + 2 * num_contours]))
            pos += 2 * num_contours
            n_pts = end_pts[-1] + 1
            instr_len = struct.unpack(">H", self.data[pos : pos + 2])[0]
            pos += 2 + instr_len

            flags: list[int] = []
            while len(flags) < n_pts:
                fl = self.data[pos]
                pos += 1
                flags.append(fl)
                if fl & 0x08:
                    rep = self.data[pos]
                    pos += 1
                    flags.extend([fl] * rep)

            xs: list[int] = []
            x = 0
            for fl in flags:
                if fl & 0x02:
                    dx = self.data[pos]
                    pos += 1
                    x += dx if (fl & 0x10) else -dx
                elif not (fl & 0x10):
                    dx = struct.unpack(">h", self.data[pos : pos + 2])[0]
                    pos += 2
                    x += dx
                xs.append(x)

            ys: list[int] = []
            y = 0
            for fl in flags:
                if fl & 0x04:
                    dy = self.data[pos]
                    pos += 1
                    y += dy if (fl & 0x20) else -dy
                elif not (fl & 0x20):
                    dy = struct.unpack(">h", self.data[pos : pos + 2])[0]
                    pos += 2
                    y += dy
                ys.append(y)

            c_start = 0
            for c_end in end_pts:
                c_pts = [(float(xs[k]), float(ys[k]), bool(flags[k] & 0x01)) for k in range(c_start, c_end + 1)]
                if len(c_pts) >= 2:
                    contours.append(c_pts)
                c_start = c_end + 1
        elif num_contours < 0:
            # Compound glyph (e.g. accented German Ä, Ö, Ü!)
            more = True
            while more and pos + 4 <= glyf_off + g_end:
                fl, sub_gid = struct.unpack(">HH", self.data[pos : pos + 4])
                pos += 4
                if fl & 0x01:
                    arg1, arg2 = struct.unpack(">hh", self.data[pos : pos + 4])
                    pos += 4
                else:
                    arg1, arg2 = struct.unpack(">bb", self.data[pos : pos + 2])
                    pos += 2
                a, b, c, d = 1.0, 0.0, 0.0, 1.0
                if fl & 0x08:
                    s = struct.unpack(">h", self.data[pos : pos + 2])[0] / 16384.0
                    pos += 2
                    a = d = s
                elif fl & 0x40:
                    sx, sy = struct.unpack(">hh", self.data[pos : pos + 4])
                    pos += 4
                    a, d = sx / 16384.0, sy / 16384.0
                elif fl & 0x80:
                    m0, m1, m2, m3 = struct.unpack(">hhhh", self.data[pos : pos + 8])
                    pos += 8
                    a, b, c, d = m0 / 16384.0, m1 / 16384.0, m2 / 16384.0, m3 / 16384.0
                dx_t, dy_t = (float(arg1), float(arg2)) if (fl & 0x02) else (0.0, 0.0)
                sub_contours = self._read_glyph_contours_raw(sub_gid, depth + 1)
                for sc in sub_contours:
                    transformed = [(a * px + c * py + dx_t, b * px + d * py + dy_t, on) for px, py, on in sc]
                    contours.append(transformed)
                more = bool(fl & 0x20)

        self._cache[gid] = contours
        return contours

    def get_glyph_outline(self, ch: str, *, curve_steps: int = 6) -> TTFOutlineGlyph | None:
        gid = self.cmap.get(ord(ch))
        if gid is None or gid == 0:
            return None
        raw = self._read_glyph_contours_raw(gid)
        if not raw:
            return None
        adv = float(self.advances[gid]) / self.em_total
        baseline_y = float(self.ascent) / self.em_total

        out_contours: list[np.ndarray] = []
        for contour in raw:
            # Expand implicit midpoints between consecutive off-curve TrueType control points
            expanded: list[tuple[float, float, bool]] = []
            n = len(contour)
            for i in range(n):
                p0 = contour[i]
                p1 = contour[(i + 1) % n]
                expanded.append(p0)
                if (not p0[2]) and (not p1[2]):
                    expanded.append((0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), True))
            # Rotate so first point is on-curve
            first_on = next((i for i, p in enumerate(expanded) if p[2]), -1)
            if first_on < 0:
                continue
            expanded = expanded[first_on:] + expanded[:first_on]

            poly: list[tuple[float, float]] = []
            m = len(expanded)
            i = 0
            while i < m:
                p0 = expanded[i]
                p1 = expanded[(i + 1) % m]
                if p1[2]:
                    poly.append((p0[0], p0[1]))
                    i += 1
                else:
                    p2 = expanded[(i + 2) % m]
                    for k in range(curve_steps):
                        t = k / float(curve_steps)
                        omt = 1.0 - t
                        qx = omt * omt * p0[0] + 2.0 * omt * t * p1[0] + t * t * p2[0]
                        qy = omt * omt * p0[1] + 2.0 * omt * t * p1[1] + t * t * p2[1]
                        poly.append((qx, qy))
                    i += 2
            if len(poly) >= 3:
                arr = np.asarray(poly, dtype=np.float32)
                # Normalize to em-square with y pointing DOWN and baseline at baseline_y
                norm = np.empty_like(arr)
                norm[:, 0] = arr[:, 0] / self.em_total
                norm[:, 1] = (float(self.ascent) - arr[:, 1]) / self.em_total
                out_contours.append(norm)

        if not out_contours:
            return None
        return TTFOutlineGlyph(char=ch, contours=out_contours, advance=adv, baseline_y=baseline_y)


_TTF_PARSER_CACHE: dict[str, _PureTTFOutlineParser] = {}


def extract_ttf_outline_contours(font_path: Path | str, ch: str) -> TTFOutlineGlyph | None:
    """Extract normalized closed vector contours for `ch` from any TrueType `.ttf` font."""
    key = str(Path(font_path).resolve())
    if key not in _TTF_PARSER_CACHE:
        _TTF_PARSER_CACHE[key] = _PureTTFOutlineParser(font_path)
    return _TTF_PARSER_CACHE[key].get_glyph_outline(ch)


def render_nudged_ttf_glyph(
    font_path: Path | str,
    ch: str,
    target_h: int,
    rng: np.random.Generator,
    *,
    drift_amplitude: float = 0.022,
    edge_jitter: float = 0.0045,
    slant_deg: float = 0.0,
    supersample: int = 2,
) -> tuple[np.ndarray, float] | None:
    """Perturb vector outline control points directly (spatially correlated + micro edge roughness) and rasterize.

    Uses a smooth shared displacement grid across all contours of the glyph so opposite walls of a
    stem move coherently (avoiding double-wall pinching/self-intersection!), plus tiny independent
    vertex micro-jitter for authentic letterpress / quill-edge irregularity.
    """
    og = extract_ttf_outline_contours(font_path, ch)
    if og is None:
        return None
    ss = max(1, int(supersample))
    em_px = float(max(22, int(target_h))) * ss

    warp_dx, warp_dy = _sample_smooth_warp_grid(rng, drift_amplitude, grid_n=4)
    shear = math.tan(math.radians(slant_deg))
    sx = float(np.clip(1.0 + rng.normal(0.0, 0.04), 0.85, 1.18))
    sy = float(np.clip(1.0 + rng.normal(0.0, 0.04), 0.85, 1.18))

    warped_contours: list[np.ndarray] = []
    for c in og.contours:
        pts = _eval_warp_grid(c, warp_dx, warp_dy)
        if edge_jitter > 1e-5 and len(pts) >= 4:
            jitter = rng.normal(0.0, edge_jitter, size=pts.shape).astype(np.float32)
            jitter = _gaussian_smooth_1d(jitter, sigma=0.9, preserve_endpoints=False)
            pts = pts + jitter
        pts[:, 0] *= sx
        pts[:, 1] = og.baseline_y + (pts[:, 1] - og.baseline_y) * sy
        if shear != 0.0:
            pts[:, 0] = pts[:, 0] - shear * (pts[:, 1] - og.baseline_y)
        warped_contours.append(pts)

    cat = np.vstack(warped_contours)
    pad = 0.14
    x_min = min(0.0, float(cat[:, 0].min())) - pad
    x_max = max(og.advance * sx, float(cat[:, 0].max())) + pad
    y_min = min(0.0, float(cat[:, 1].min())) - pad
    y_max = max(1.0, float(cat[:, 1].max())) + pad

    w_ss = max(20, int(math.ceil((x_max - x_min) * em_px)))
    h_ss = max(20, int(math.ceil((y_max - y_min) * em_px)))
    canvas = np.zeros((h_ss, w_ss), dtype=np.uint8)

    polys_px = []
    for pts in warped_contours:
        p = np.empty_like(pts, dtype=np.float32)
        p[:, 0] = (pts[:, 0] - x_min) * em_px
        p[:, 1] = (pts[:, 1] - y_min) * em_px
        polys_px.append(np.round(p).astype(np.int32))
    # OpenCV fillPoly uses even-odd fill across contours -> cleanly cuts inner holes (o, e, a, B)!
    cv2.fillPoly(canvas, polys_px, 244, lineType=cv2.LINE_AA)

    if ss > 1:
        canvas = cv2.resize(canvas, (max(8, int(round(w_ss / ss))), max(10, int(round(h_ss / ss)))), interpolation=cv2.INTER_AREA)

    baseline_px = (og.baseline_y - y_min) * (em_px / ss)
    return canvas, float(baseline_px)


# ---------------------------------------------------------------------------
# 6. Single-Line Plotter SVG Font Loader (Hershey PD & EMS SIL OFL-1.1)
# ---------------------------------------------------------------------------

_SVG_CMD_RE = re.compile(r"([MmLlHhVvCcSsQqTtAaZz])|([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")


def parse_svg_path_d(d: str, *, curve_steps: int = 8) -> list[tuple[np.ndarray, bool]]:
    """Parse an SVG `<path d="...">` string into open/closed float32 polylines.

    Supports all standard SVG path commands (`M/m L/l H/h V/v C/c S/s Q/q T/t A/a Z/z`),
    making it directly compatible with Hershey and Evil Mad Scientist (`EMS`) SVG stroke fonts.
    """
    tokens = [m.group(0) for m in _SVG_CMD_RE.finditer(d or "")]
    if not tokens:
        return []

    polylines: list[tuple[np.ndarray, bool]] = []
    cur_pts: list[tuple[float, float]] = []
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    last_ctrl: tuple[float, float] | None = None
    last_cmd = ""
    i = 0
    cmd = ""

    def _flush(closed: bool = False) -> None:
        nonlocal cur_pts
        if len(cur_pts) >= 1:
            polylines.append((np.asarray(cur_pts, dtype=np.float32), closed))
        cur_pts = []

    def _next_num() -> float:
        nonlocal i
        val = float(tokens[i])
        i += 1
        return val

    def _has_num() -> bool:
        return i < len(tokens) and not tokens[i].isalpha()

    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
        elif cmd == "":
            break

        if cmd in ("M", "m"):
            _flush(False)
            x, y = _next_num(), _next_num()
            if cmd == "m":
                cx, cy = cx + x, cy + y
            else:
                cx, cy = x, y
            sx, sy = cx, cy
            cur_pts = [(cx, cy)]
            last_ctrl = None
            last_cmd = cmd
            cmd = "l" if cmd == "m" else "L"
        elif cmd in ("L", "l"):
            while _has_num():
                x, y = _next_num(), _next_num()
                cx, cy = (cx + x, cy + y) if cmd == "l" else (x, y)
                cur_pts.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("H", "h"):
            while _has_num():
                x = _next_num()
                cx = cx + x if cmd == "h" else x
                cur_pts.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("V", "v"):
            while _has_num():
                y = _next_num()
                cy = cy + y if cmd == "v" else y
                cur_pts.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("C", "c"):
            while _has_num():
                x1, y1, x2, y2, x, y = _next_num(), _next_num(), _next_num(), _next_num(), _next_num(), _next_num()
                if cmd == "c":
                    x1, y1, x2, y2, x, y = cx + x1, cy + y1, cx + x2, cy + y2, cx + x, cy + y
                for k in range(1, curve_steps + 1):
                    t = k / float(curve_steps)
                    omt = 1.0 - t
                    px = omt**3 * cx + 3 * omt**2 * t * x1 + 3 * omt * t**2 * x2 + t**3 * x
                    py = omt**3 * cy + 3 * omt**2 * t * y1 + 3 * omt * t**2 * y2 + t**3 * y
                    cur_pts.append((px, py))
                last_ctrl = (x2, y2)
                cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("S", "s"):
            while _has_num():
                x2, y2, x, y = _next_num(), _next_num(), _next_num(), _next_num()
                if cmd == "s":
                    x2, y2, x, y = cx + x2, cy + y2, cx + x, cy + y
                if last_cmd in ("C", "c", "S", "s") and last_ctrl is not None:
                    x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
                else:
                    x1, y1 = cx, cy
                for k in range(1, curve_steps + 1):
                    t = k / float(curve_steps)
                    omt = 1.0 - t
                    px = omt**3 * cx + 3 * omt**2 * t * x1 + 3 * omt * t**2 * x2 + t**3 * x
                    py = omt**3 * cy + 3 * omt**2 * t * y1 + 3 * omt * t**2 * y2 + t**3 * y
                    cur_pts.append((px, py))
                last_ctrl = (x2, y2)
                cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("Q", "q"):
            while _has_num():
                x1, y1, x, y = _next_num(), _next_num(), _next_num(), _next_num()
                if cmd == "q":
                    x1, y1, x, y = cx + x1, cy + y1, cx + x, cy + y
                for k in range(1, curve_steps + 1):
                    t = k / float(curve_steps)
                    omt = 1.0 - t
                    px = omt * omt * cx + 2 * omt * t * x1 + t * t * x
                    py = omt * omt * cy + 2 * omt * t * y1 + t * t * y
                    cur_pts.append((px, py))
                last_ctrl = (x1, y1)
                cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("T", "t"):
            while _has_num():
                x, y = _next_num(), _next_num()
                if cmd == "t":
                    x, y = cx + x, cy + y
                if last_cmd in ("Q", "q", "T", "t") and last_ctrl is not None:
                    x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
                else:
                    x1, y1 = cx, cy
                for k in range(1, curve_steps + 1):
                    t = k / float(curve_steps)
                    omt = 1.0 - t
                    px = omt * omt * cx + 2 * omt * t * x1 + t * t * x
                    py = omt * omt * cy + 2 * omt * t * y1 + t * t * y
                    cur_pts.append((px, py))
                last_ctrl = (x1, y1)
                cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("A", "a"):
            while _has_num():
                _rx, _ry, _rot, _large, _sweep = _next_num(), _next_num(), _next_num(), _next_num(), _next_num()
                x, y = _next_num(), _next_num()
                cx, cy = (cx + x, cy + y) if cmd == "a" else (x, y)
                cur_pts.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("Z", "z"):
            if cur_pts and math.hypot(cur_pts[-1][0] - sx, cur_pts[-1][1] - sy) > 1e-4:
                cur_pts.append((sx, sy))
            cx, cy = sx, sy
            _flush(True)
            last_ctrl = None
            last_cmd = cmd
        else:
            i += 1

    _flush(False)
    return polylines


# ---------------------------------------------------------------------------
# 7. Unified StrokeFontBank (SVG Plotter Fonts + Skeletonized TTFs + JSON Cache)
# ---------------------------------------------------------------------------


class StrokeFontBank:
    """Unified single-line stroke font bank loaded from SVG plotter fonts, TTF skeletons, or JSON caches."""

    def __init__(
        self,
        name: str,
        glyphs: dict[str, list[GlyphStrokes]] | None = None,
        *,
        source_type: str = "custom",
        license_str: str = "Apache-2.0",
        source_path: str = "",
        default_advance: float = 0.55,
        baseline_y: float = 0.76,
    ) -> None:
        self.name = name
        self.glyphs: dict[str, list[GlyphStrokes]] = glyphs or {}
        self.source_type = source_type
        self.license = license_str
        self.source_path = source_path
        self.default_advance = default_advance
        self.baseline_y = baseline_y

    def __contains__(self, ch: str) -> bool:
        return ch in self.glyphs and len(self.glyphs[ch]) > 0

    def __len__(self) -> int:
        return len(self.glyphs)

    def add_glyph(self, glyph: GlyphStrokes) -> None:
        self.glyphs.setdefault(glyph.char, []).append(glyph)

    def sample_glyph(
        self,
        ch: str,
        rng: np.random.Generator,
        *,
        identity: ScribeIdentity | None = None,
    ) -> GlyphStrokes | None:
        variants = self.glyphs.get(ch)
        if not variants:
            return None
        if len(variants) == 1:
            return variants[0]
        if identity is not None and rng.random() < 0.88:
            # Scribe consistently prefers their habitual topology for multi-variant symbols/glyphs!
            ch_code = sum((idx + 1) * ord(c) for idx, c in enumerate(ch))
            pref_idx = ((int(identity.seed) * 2654435761 + ch_code * 97) >> 4) % len(variants)
            return variants[pref_idx]
        return variants[int(rng.integers(0, len(variants)))]

    @classmethod
    def from_svg_font(
        cls,
        svg_path: Path | str,
        *,
        license_str: str = "OFL-1.1 / Public Domain",
        curve_steps: int = 8,
    ) -> StrokeFontBank:
        """Load a standard W3C SVG `<font>` single-line plotter font (Hershey, EMS, etc.)."""
        p = Path(svg_path)
        tree = ET.parse(str(p))
        root = tree.getroot()

        def _strip_ns(tag: str) -> str:
            return tag.split("}", 1)[-1] if "}" in tag else tag

        font_el = None
        for el in root.iter():
            if _strip_ns(el.tag) == "font":
                font_el = el
                break
        if font_el is None:
            raise ValueError(f"No <font> element found in SVG font: {p}")

        default_adv_raw = float(font_el.attrib.get("horiz-adv-x", 600.0))
        units_per_em = 1000.0
        ascent = 800.0
        descent = -200.0
        font_family = p.stem

        for el in font_el:
            tag = _strip_ns(el.tag)
            if tag == "font-face":
                units_per_em = float(el.attrib.get("units-per-em", units_per_em))
                ascent = float(el.attrib.get("ascent", ascent))
                descent = float(el.attrib.get("descent", descent))
                font_family = el.attrib.get("font-family", font_family)

        em_total = max(units_per_em, ascent - descent, 100.0)
        baseline_y = float(np.clip(ascent / em_total, 0.55, 0.88))
        bank = cls(
            name=font_family,
            source_type="svg_stroke_font",
            license_str=license_str,
            source_path=str(p),
            default_advance=default_adv_raw / em_total,
            baseline_y=baseline_y,
        )

        for el in font_el:
            if _strip_ns(el.tag) != "glyph":
                continue
            uni = el.attrib.get("unicode", "")
            if len(uni) != 1:
                continue
            adv_raw = float(el.attrib.get("horiz-adv-x", default_adv_raw))
            adv = max(0.16, adv_raw / em_total)
            d_str = el.attrib.get("d", "").strip()
            if not d_str:
                if uni.isspace():
                    bank.add_glyph(GlyphStrokes(char=uni, strokes=[], advance=adv, baseline_y=baseline_y, source=f"svg:{p.stem}"))
                continue
            raw_polys = parse_svg_path_d(d_str, curve_steps=curve_steps)
            strokes: list[Stroke] = []
            for poly, is_closed in raw_polys:
                if len(poly) == 0:
                    continue
                norm = np.empty_like(poly, dtype=np.float32)
                # SVG font glyphs use Y-up coordinates (ascent at top, 0 at baseline)!
                norm[:, 0] = poly[:, 0] / em_total
                norm[:, 1] = (ascent - poly[:, 1]) / em_total
                is_dot = len(norm) == 1 or (
                    len(norm) >= 2 and float(np.hypot(*(norm[-1] - norm[0]))) < 0.015 and float(np.ptp(norm[:, 0]) + np.ptp(norm[:, 1])) < 0.045
                )
                strokes.append(
                    Stroke(
                        points=norm[:1] if is_dot else norm,
                        role="dot" if is_dot else "primary",
                        closed=is_closed and (not is_dot),
                        is_dot=is_dot,
                    )
                )
            if strokes:
                bank.add_glyph(
                    GlyphStrokes(
                        char=uni,
                        strokes=strokes,
                        advance=adv,
                        baseline_y=baseline_y,
                        source=f"svg:{p.stem}",
                        variant_id="svg_native",
                    )
                )
        return bank

    @classmethod
    def from_ttf(
        cls,
        font_path: Path | str,
        chars: str | Sequence[str],
        *,
        render_px: int = 128,
        spur_radius_factor: float = 1.65,
        license_str: str = "OFL-1.1",
    ) -> StrokeFontBank:
        """Build a `StrokeFontBank` by skeletonizing a character set from ANY `.ttf` / `.otf` font."""
        p = Path(font_path)
        bank = cls(
            name=p.stem,
            source_type="ttf_skeleton",
            license_str=license_str,
            source_path=str(p),
        )
        seen: set[str] = set()
        for ch in chars:
            if ch in seen:
                continue
            seen.add(ch)
            g = extract_ttf_skeleton_glyph(p, ch, render_px=render_px, spur_radius_factor=spur_radius_factor)
            if g is not None:
                bank.baseline_y = g.baseline_y
                bank.add_glyph(g)
        return bank

    def save_json(self, out_path: Path | str) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "rediscover_stroke_font_v1",
            "name": self.name,
            "source_type": self.source_type,
            "license": self.license,
            "default_advance": round(float(self.default_advance), 4),
            "baseline_y": round(float(self.baseline_y), 4),
            "glyphs": {ch: [g.to_dict() for g in g_list] for ch, g_list in self.glyphs.items()},
        }
        p.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: Path | str) -> StrokeFontBank:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        glyphs = {
            ch: [GlyphStrokes.from_dict(gd) for gd in g_list]
            for ch, g_list in data.get("glyphs", {}).items()
        }
        return cls(
            name=str(data.get("name", p.stem)),
            glyphs=glyphs,
            source_type=str(data.get("source_type", "cached")),
            license_str=str(data.get("license", "OFL-1.1")),
            source_path=str(p),
            default_advance=float(data.get("default_advance", 0.55)),
            baseline_y=float(data.get("baseline_y", 0.76)),
        )


def render_stroke_text_line(
    text: str,
    bank: StrokeFontBank,
    scribe: VirtualScribe,
    em_px: int,
    rng: np.random.Generator,
    *,
    fallback_banks: Sequence[StrokeFontBank] = (),
    fallback_ttf: Path | str | None = None,
    supersample: int = 2,
    rtl: bool = False,
    cursive_connect: bool | None = None,
) -> tuple[np.ndarray, int]:
    """Render an arbitrary Unicode text line via Virtual Scribe stroke kinematics.

    Features:
      - Smooth page-level baseline micro-wave (low-frequency random walk)
      - Cyclic iron-gall quill ink depletion & re-dipping across the line
      - Per-glyph kinematic perturbation + calligraphic chisel/pointed nib sweeping
      - Optional 3-glyph trigram contextual cursive ligature joining (`cursive_connect=True` or
        `scribe.cursive_connect=True`), adapting join trajectory & anchor height to `(prev, cur, next)`
      - Seamless fallback across multiple `StrokeFontBank`s (e.g., body stroke font + alchemical
        symbol bank!) and on-the-fly TTF skeletonization when a rare glyph isn't cached yet.

    Returns `(uint8_ink_mask, baseline_y_px)`.
    """
    ss = max(1, int(supersample))
    em_ss = float(max(24, int(em_px))) * ss
    use_cursive = scribe.cursive_connect if cursive_connect is None else bool(cursive_connect)

    # Resolve each character to a GlyphStrokes (on-the-fly TTF skeleton fallback if needed)
    resolved: list[GlyphStrokes] = []
    ttf_cache: dict[str, GlyphStrokes | None] = {}
    ordered_chars = list(reversed(text)) if rtl else list(text)
    for ch in ordered_chars:
        if ch.isspace():
            sp_adv = _sample_word_gap_em(0.36, scribe.identity, rng, min_gap_em=0.05)
            resolved.append(GlyphStrokes(char=" ", strokes=[], advance=sp_adv, baseline_y=bank.baseline_y, source="space"))
            continue
        g = bank.sample_glyph(ch, rng, identity=scribe.identity)
        if g is None:
            for fb in fallback_banks:
                g = fb.sample_glyph(ch, rng, identity=scribe.identity)
                if g is not None:
                    break
        if g is None and fallback_ttf is not None:
            if ch not in ttf_cache:
                ttf_cache[ch] = extract_ttf_skeleton_glyph(fallback_ttf, ch, render_px=112)
            g = ttf_cache[ch]
        if g is not None:
            resolved.append(perturb_glyph_strokes(g, scribe, rng, apply_slant=True))
        else:
            resolved.append(GlyphStrokes(char=ch, strokes=[], advance=0.38, baseline_y=bank.baseline_y, source="missing"))

    if not resolved:
        return np.zeros((max(36, int(em_px)), 80), dtype=np.uint8), int(round(em_px * 0.72))

    # Layout glyphs with smooth random-walk baseline drift + natural kerning rhythm
    n_g = len(resolved)
    raw_wave = rng.normal(0.0, scribe.baseline_drift_em * 0.75, size=max(4, n_g)).astype(np.float32)
    base_wave = _gaussian_smooth_1d(raw_wave, sigma=max(1.5, n_g / 10.0), preserve_endpoints=False)[:n_g]
    # Gentle linear baseline slope across the line (authentic unruled handwriting!)
    slope = float(rng.normal(0.0, 0.012))
    base_wave += np.linspace(-slope, slope, n_g, dtype=np.float32)

    # First pass: compute x positions and bounding box (tighter tracking when cursive joining is active)
    placements: list[tuple[GlyphStrokes, float, float]] = []
    cur_x = 0.25
    x_max = 0.5
    y_min = 0.0
    y_max = 1.0
    track = (scribe.tracking_em - 0.020) if use_cursive else scribe.tracking_em
    for idx, g in enumerate(resolved):
        dy_b = float(base_wave[idx])
        placements.append((g, cur_x, dy_b))
        for st in g.strokes:
            if len(st.points) > 0:
                x_max = max(x_max, cur_x + float(st.points[:, 0].max()))
                y_min = min(y_min, dy_b + float(st.points[:, 1].min()))
                y_max = max(y_max, dy_b + float(st.points[:, 1].max()))
        if g.source == "space":
            cur_x += max(0.04, g.advance)
        else:
            jitter_k = float(rng.normal(0.0, scribe.kerning_jitter_em)) if g.strokes else 0.0
            cur_x += max(0.14, g.advance + track + jitter_k)
        x_max = max(x_max, cur_x)

    # Optional trigram contextual cursive ligature joining (examines (prev, cur, next) triples!)
    connector_strokes: list[tuple[Stroke, float]] = []
    if use_cursive and len(placements) >= 2:
        connector_strokes = synthesize_trigram_cursive_connectors(placements, scribe, rng)
        for cst, _ink_idx in connector_strokes:
            if len(cst.points) > 0:
                x_max = max(x_max, float(cst.points[:, 0].max()))
                y_min = min(y_min, float(cst.points[:, 1].min()))
                y_max = max(y_max, float(cst.points[:, 1].max()))

    pad_x = 0.28
    pad_y = max(0.20, scribe.nib_width_em * 2.0)
    x_org = -pad_x
    y_org = y_min - pad_y
    w_ss = max(64, int(math.ceil((x_max + pad_x - x_org) * em_ss)))
    h_ss = max(44, int(math.ceil((y_max + pad_y - y_org) * em_ss)))
    canvas = np.zeros((h_ss, w_ss), dtype=np.float32)

    # Cyclic quill ink depletion state
    dip_phase = int(rng.integers(0, max(2, scribe.dip_cycle_chars)))
    cycle_len = max(6, int(scribe.dip_cycle_chars))
    char_counter = 0

    ink_levels_by_pos: list[float] = []
    for g, gx, dy_b in placements:
        if not g.strokes:
            ink_levels_by_pos.append(0.95)
            continue
        frac = ((char_counter + dip_phase) % cycle_len) / float(cycle_len)
        ink_level = 1.0 - scribe.ink_depletion * (frac ** 1.15)
        ink_levels_by_pos.append(ink_level)
        char_counter += 1
        for st in g.strokes:
            pts_px = np.empty_like(st.points, dtype=np.float32)
            pts_px[:, 0] = (gx + st.points[:, 0] - x_org) * em_ss
            pts_px[:, 1] = (dy_b + st.points[:, 1] - y_org) * em_ss
            _draw_nib_stroke_on_canvas(
                canvas,
                pts_px,
                scribe,
                em_ss,
                role=st.role,
                is_dot=st.is_dot,
                pressure=st.pressure,
                source_radii=st.source_radii,
                ink_level=ink_level,
                rng=rng,
            )

    # Render contextual trigram cursive hairline connectors in matching ink depletion phase
    for cst, pos_idx in connector_strokes:
        pts_px = np.empty_like(cst.points, dtype=np.float32)
        pts_px[:, 0] = (cst.points[:, 0] - x_org) * em_ss
        pts_px[:, 1] = (cst.points[:, 1] - y_org) * em_ss
        il = ink_levels_by_pos[int(np.clip(pos_idx, 0, len(ink_levels_by_pos) - 1))] if ink_levels_by_pos else 0.9
        _draw_nib_stroke_on_canvas(
            canvas,
            pts_px,
            scribe,
            em_ss,
            role=cst.role,
            is_dot=False,
            pressure=cst.pressure,
            ink_level=il * 0.94,
            rng=rng,
        )

    # Micro paper-fiber modulation along ink edges
    if scribe.edge_roughness > 0.01:
        grain = rng.normal(1.0, scribe.edge_roughness, size=(max(4, h_ss // 2), max(4, w_ss // 2))).astype(np.float32)
        grain = cv2.resize(grain, (w_ss, h_ss), interpolation=cv2.INTER_LINEAR)
        edge_zone = (canvas > 0.05) & (canvas < 0.85)
        canvas[edge_zone] = np.clip(canvas[edge_zone] * grain[edge_zone], 0.0, 1.0)

    if ss > 1:
        canvas = cv2.resize(canvas, (max(24, int(round(w_ss / ss))), max(20, int(round(h_ss / ss)))), interpolation=cv2.INTER_AREA)

    mask = np.clip(np.round(canvas * 248.0), 0, 255).astype(np.uint8)
    baseline_px = int(round((bank.baseline_y - y_org) * (em_ss / ss)))

    # Tight vertical/horizontal trim with clean margins
    ys, xs = np.where(mask > 10)
    if len(xs) < 6:
        return mask, max(8, baseline_px)
    x0 = max(0, int(xs.min()) - 14)
    x1 = min(mask.shape[1], int(xs.max()) + 16)
    y0 = max(0, int(ys.min()) - 8)
    y1 = min(mask.shape[0], int(ys.max()) + 10)
    return mask[y0:y1, x0:x1], max(8, baseline_px - y0)


def render_nudged_ttf_line(
    text: str,
    font_path: Path | str,
    em_px: int,
    rng: np.random.Generator,
    *,
    drift_amplitude: float = 0.022,
    edge_jitter: float = 0.0045,
    slant_deg: float = 0.0,
    baseline_drift_px: float = 2.0,
    fallback_banks: Sequence[StrokeFontBank] = (),
    scribe: VirtualScribe | None = None,
    supersample: int = 2,
) -> tuple[np.ndarray, int]:
    """Render a full line by nudging TrueType outline control points per character instance.

    Every occurrence of the same letter gets freshly perturbed Bézier outlines so Kraken never sees
    two pixel-identical copies of the same glyph. Characters missing from the TTF seamlessly fall
    back to `fallback_banks` rendered via `scribe` (e.g., alchemical symbols in a Fraktur/Chancery line).
    """
    ss = max(1, int(supersample))
    em_ss = float(max(24, int(em_px))) * ss
    key = str(Path(font_path).resolve())
    if key not in _TTF_PARSER_CACHE:
        _TTF_PARSER_CACHE[key] = _PureTTFOutlineParser(font_path)
    parser = _TTF_PARSER_CACHE[key]
    baseline_y_em = float(parser.ascent) / parser.em_total
    shear = math.tan(math.radians(slant_deg))
    fb_scribe = scribe if scribe is not None else VIRTUAL_SCRIBES["kanzlei_formal"].copy(slant_deg=slant_deg)

    n_c = len(text)
    if n_c == 0:
        return np.zeros((max(36, int(em_px)), 80), dtype=np.uint8), int(round(em_px * 0.72))

    raw_wave = rng.normal(0.0, baseline_drift_px / max(12.0, float(em_px)), size=max(4, n_c)).astype(np.float32)
    base_wave = _gaussian_smooth_1d(raw_wave, sigma=max(1.4, n_c / 10.0), preserve_endpoints=False)[:n_c]

    placed_polys: list[list[np.ndarray]] = []
    placed_strokes: list[tuple[GlyphStrokes, float, float]] = []
    cur_x = 0.25
    x_max = 0.5
    y_min = 0.0
    y_max = 1.0

    for idx, ch in enumerate(text):
        if ch.isspace():
            cur_x += 0.30
            continue
        dy_b = float(base_wave[idx])
        og = parser.get_glyph_outline(ch)
        if og is None:
            # Seamless fallback to stroke banks (e.g. alchemical/apothecary symbols!)
            g_fb = None
            for fb in fallback_banks:
                g_fb = fb.sample_glyph(ch, rng, identity=fb_scribe.identity)
                if g_fb is not None:
                    break
            if g_fb is not None:
                gp = perturb_glyph_strokes(g_fb, fb_scribe, rng, apply_slant=True)
                dy_align = dy_b + (baseline_y_em - gp.baseline_y)
                placed_strokes.append((gp, cur_x, dy_align))
                for st in gp.strokes:
                    if len(st.points) > 0:
                        x_max = max(x_max, cur_x + float(st.points[:, 0].max()))
                        y_min = min(y_min, dy_align + float(st.points[:, 1].min()))
                        y_max = max(y_max, dy_align + float(st.points[:, 1].max()))
                cur_x += max(0.18, gp.advance + 0.03)
                x_max = max(x_max, cur_x)
                continue
            cur_x += 0.38
            continue
        warp_dx, warp_dy = _sample_smooth_warp_grid(rng, drift_amplitude, grid_n=4)
        sx = float(np.clip(1.0 + rng.normal(0.0, 0.035), 0.88, 1.14))
        sy = float(np.clip(1.0 + rng.normal(0.0, 0.035), 0.88, 1.14))
        glyph_polys: list[np.ndarray] = []
        for c in og.contours:
            pts = _eval_warp_grid(c, warp_dx, warp_dy)
            if edge_jitter > 1e-5 and len(pts) >= 4:
                jit = rng.normal(0.0, edge_jitter, size=pts.shape).astype(np.float32)
                pts = pts + _gaussian_smooth_1d(jit, sigma=0.9, preserve_endpoints=False)
            pts[:, 0] = cur_x + pts[:, 0] * sx
            pts[:, 1] = dy_b + og.baseline_y + (pts[:, 1] - og.baseline_y) * sy
            if shear != 0.0:
                pts[:, 0] = pts[:, 0] - shear * (pts[:, 1] - (dy_b + og.baseline_y))
            x_max = max(x_max, float(pts[:, 0].max()))
            y_min = min(y_min, float(pts[:, 1].min()))
            y_max = max(y_max, float(pts[:, 1].max()))
            glyph_polys.append(pts)
        placed_polys.append(glyph_polys)
        cur_x += max(0.14, og.advance * sx + float(rng.normal(0.0, 0.015)))
        x_max = max(x_max, cur_x)

    pad = 0.22
    x_org = -pad
    y_org = y_min - pad
    w_ss = max(64, int(math.ceil((x_max + pad - x_org) * em_ss)))
    h_ss = max(44, int(math.ceil((y_max + pad - y_org) * em_ss)))
    canvas = np.zeros((h_ss, w_ss), dtype=np.uint8)

    for g_polys in placed_polys:
        polys_px = []
        for pts in g_polys:
            p = np.empty_like(pts, dtype=np.float32)
            p[:, 0] = (pts[:, 0] - x_org) * em_ss
            p[:, 1] = (pts[:, 1] - y_org) * em_ss
            polys_px.append(np.round(p).astype(np.int32))
        if polys_px:
            xs_g = np.concatenate([p[:, 0] for p in polys_px])
            ys_g = np.concatenate([p[:, 1] for p in polys_px])
            gx0 = max(0, int(xs_g.min()) - 2)
            gx1 = min(w_ss, int(xs_g.max()) + 3)
            gy0 = max(0, int(ys_g.min()) - 2)
            gy1 = min(h_ss, int(ys_g.max()) + 3)
            if gx1 > gx0 and gy1 > gy0:
                sub = np.zeros((gy1 - gy0, gx1 - gx0), dtype=np.uint8)
                shifted = [p - np.array([[gx0, gy0]], dtype=np.int32) for p in polys_px]
                cv2.fillPoly(sub, shifted, 244, lineType=cv2.LINE_AA)
                canvas[gy0:gy1, gx0:gx1] = np.maximum(canvas[gy0:gy1, gx0:gx1], sub)

    if placed_strokes:
        stroke_canvas = np.zeros((h_ss, w_ss), dtype=np.float32)
        for gp, gx, dy_align in placed_strokes:
            for st in gp.strokes:
                pts_px = np.empty_like(st.points, dtype=np.float32)
                pts_px[:, 0] = (gx + st.points[:, 0] - x_org) * em_ss
                pts_px[:, 1] = (dy_align + st.points[:, 1] - y_org) * em_ss
                _draw_nib_stroke_on_canvas(
                    stroke_canvas,
                    pts_px,
                    fb_scribe,
                    em_ss,
                    role=st.role,
                    is_dot=st.is_dot,
                    pressure=st.pressure,
                    source_radii=st.source_radii,
                    ink_level=0.95,
                    rng=rng,
                )
        canvas = np.maximum(canvas, np.clip(np.round(stroke_canvas * 248.0), 0, 255).astype(np.uint8))

    if ss > 1:
        canvas = cv2.resize(canvas, (max(24, int(round(w_ss / ss))), max(20, int(round(h_ss / ss)))), interpolation=cv2.INTER_AREA)

    baseline_px = int(round((baseline_y_em - y_org) * (em_ss / ss)))
    ys, xs = np.where(canvas > 10)
    if len(xs) < 6:
        return canvas, max(8, baseline_px)
    x0 = max(0, int(xs.min()) - 14)
    x1 = min(canvas.shape[1], int(xs.max()) + 16)
    y0 = max(0, int(ys.min()) - 8)
    y1 = min(canvas.shape[0], int(ys.max()) + 10)
    return canvas[y0:y1, x0:x1], max(8, baseline_px - y0)


# ---------------------------------------------------------------------------
# 8. Curated Clean-Room Open Single-Line SVG Plotter Fonts (Hershey PD & EMS OFL-1.1)
# ---------------------------------------------------------------------------

_DEFAULT_STROKE_FONT_DIR = Path("data/synth_stroke_fonts")

# Verified clean-room single-line SVG fonts from Windell Oskay / Evil Mad Scientist (`oskay/svg-fonts`):
#   - Classic Hershey fonts (1967, US NIST): Public Domain
#   - EMS single-line derivatives: SIL Open Font License (OFL-1.1)
CURATED_OPEN_SVG_STROKE_FONTS: tuple[tuple[str, str, str, str], ...] = (
    # (font_id, style_family, license, raw_gitlab_url)
    ("HersheyGothGerman", "gothic_fraktur", "Public-Domain", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/Hershey/HersheyGothGerman.svg"),
    ("HersheyGothEnglish", "gothic_blackletter", "Public-Domain", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/Hershey/HersheyGothEnglish.svg"),
    ("HersheyGothItalian", "gothic_rotunda", "Public-Domain", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/Hershey/HersheyGothItalian.svg"),
    ("HersheyScript1", "cursive_script", "Public-Domain", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/Hershey/HersheyScript1.svg"),
    ("HersheyScriptMed", "cursive_script", "Public-Domain", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/Hershey/HersheyScriptMed.svg"),
    ("HersheySerifMed", "book_serif", "Public-Domain", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/Hershey/HersheySerifMed.svg"),
    ("HersheySerifMedItalic", "book_italic", "Public-Domain", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/Hershey/HersheySerifMedItalic.svg"),
    ("EMSAllure", "chancery_cursive", "OFL-1.1", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/EMS/EMSAllure.svg"),
    ("EMSCasualHand", "casual_handwriting", "OFL-1.1", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/EMS/EMSCasualHand.svg"),
    ("EMSDecorousScript", "formal_script", "OFL-1.1", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/EMS/EMSDecorousScript.svg"),
    ("EMSElfin", "light_cursive", "OFL-1.1", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/EMS/EMSElfin.svg"),
    ("EMSInvite", "formal_cursive", "OFL-1.1", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/EMS/EMSInvite.svg"),
    ("EMSNixishItalic", "humanist_italic", "OFL-1.1", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/EMS/EMSNixishItalic.svg"),
    ("EMSReadability", "humanist_hand", "OFL-1.1", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/EMS/EMSReadability.svg"),
    ("EMSReadabilityItalic", "humanist_italic", "OFL-1.1", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/EMS/EMSReadabilityItalic.svg"),
    ("EMSBird", "calligraphic_script", "OFL-1.1", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/EMS/EMSBird.svg"),
    ("EMSPepita", "cursive_hand", "OFL-1.1", "https://gitlab.com/oskay/svg-fonts/-/raw/master/fonts/EMS/EMSPepita.svg"),
)


def fetch_open_stroke_fonts(
    dest_dir: Path | str = _DEFAULT_STROKE_FONT_DIR,
    *,
    timeout_s: float = 20.0,
) -> list[dict[str, Any]]:
    """Download curated Public-Domain Hershey and SIL OFL-1.1 EMS single-line SVG plotter fonts."""
    out_dir = Path(dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    for fid, family, lic, url in CURATED_OPEN_SVG_STROKE_FONTS:
        fp = out_dir / f"{fid}.svg"
        if not fp.exists() or fp.stat().st_size < 1024:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Rediscover-StrokeEngine/1.0"})
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    raw = resp.read()
                if len(raw) >= 1024 and b"<font" in raw:
                    fp.write_bytes(raw)
            except Exception:
                continue
        if fp.exists() and fp.stat().st_size >= 1024:
            try:
                bank = StrokeFontBank.from_svg_font(fp, license_str=lic)
                manifest.append(
                    {
                        "font_id": fid,
                        "style_family": family,
                        "license": lic,
                        "glyph_count": len(bank),
                        "path": str(fp),
                        "source_url": url,
                    }
                )
            except Exception:
                continue

    (out_dir / "stroke_fonts_manifest.json").write_text(
        json.dumps(
            {
                "format": "rediscover_open_stroke_fonts_v1",
                "count": len(manifest),
                "commercial_safe": True,
                "fonts": manifest,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return manifest


def load_open_stroke_banks(
    stroke_dir: Path | str = _DEFAULT_STROKE_FONT_DIR,
    *,
    families: Sequence[str] | None = None,
) -> list[StrokeFontBank]:
    """Load all cached SVG single-line stroke fonts from `stroke_dir` (filtered optionally by family)."""
    base = Path(stroke_dir)
    if not base.exists():
        return []
    manifest_path = base / "stroke_fonts_manifest.json"
    fam_set = set(families) if families else None
    banks: list[StrokeFontBank] = []
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in data.get("fonts", []):
            if fam_set and entry.get("style_family") not in fam_set:
                continue
            fp = Path(entry["path"])
            if not fp.exists():
                fp = base / f"{entry['font_id']}.svg"
            if fp.exists():
                banks.append(StrokeFontBank.from_svg_font(fp, license_str=entry.get("license", "OFL-1.1")))
        return banks

    for svg_fp in sorted(base.glob("*.svg")):
        lic = "Public-Domain" if svg_fp.stem.startswith("Hershey") else "OFL-1.1"
        banks.append(StrokeFontBank.from_svg_font(svg_fp, license_str=lic))
    return banks


# ---------------------------------------------------------------------------
# 9. Real-Document Glyph & AllographBank Vectorizer (Offline Scans -> 1D Strokes)
# ---------------------------------------------------------------------------


@dataclass
class RealGlyphVectorizationResult:
    """Result and quality telemetry from vectorizing a single real manuscript glyph crop."""

    glyph: GlyphStrokes | None
    clarity_score: float
    contrast: float
    ink_ratio: float
    component_count: int
    stroke_count: int
    reason: str = "ok"


def _extract_soft_ink_from_real_crop(
    img: np.ndarray,
    *,
    is_alpha_mask: bool | None = None,
) -> tuple[np.ndarray, float]:
    """Convert a real manuscript glyph crop (BGR/gray/RGBA) or alpha mask into a clean [0, 1] soft ink map.

    When `is_alpha_mask=None` (auto), automatically detects RGBA alpha masks and bright-ink-on-black
    grayscale masks vs. dark-ink-on-light-parchment scans.
    Returns `(soft_ink_float32, contrast_score_0_to_1)`.
    """
    arr = np.asarray(img)
    if arr.size == 0:
        return np.zeros((1, 1), dtype=np.float32), 0.0

    # Auto-detect RGBA or bright-ink-on-black grayscale alpha masks
    use_alpha = is_alpha_mask
    if use_alpha is None:
        if arr.ndim == 3 and arr.shape[2] == 4:
            a_ch = arr[:, :, 3]
            if int(a_ch.min()) < 235 and int(a_ch.max()) > 25:
                arr = a_ch
                use_alpha = True
            else:
                arr = arr[:, :, :3]
                use_alpha = False
        elif arr.ndim == 2:
            border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
            b_med = float(np.median(border))
            p98_raw = float(np.percentile(arr, 98.5))
            use_alpha = (b_med < 35.0 and p98_raw > 100.0) or (arr.dtype.kind == "f" and b_med < 0.15 and p98_raw > 0.4)
        else:
            use_alpha = False

    if use_alpha:
        if arr.ndim == 3:
            gray = arr[:, :, -1].astype(np.float32) if arr.shape[2] == 4 else arr[:, :, 0].astype(np.float32)
        else:
            gray = arr.astype(np.float32)
        max_v = float(gray.max())
        if max_v <= 1.0:
            soft = np.clip(gray, 0.0, 1.0)
            contrast = float(np.percentile(soft, 98) - np.percentile(soft, 15))
        else:
            soft = np.clip(gray / 255.0, 0.0, 1.0)
            contrast = float((np.percentile(gray, 98) - np.percentile(gray, 15)) / 255.0)
        return soft, float(np.clip(contrast, 0.0, 1.0))

    # Raw manuscript crop (dark ink on bright/parchment substrate)
    if arr.ndim == 3:
        gray_u8 = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    else:
        gray_u8 = arr.astype(np.uint8)

    h, w = gray_u8.shape[:2]
    # Estimate smooth local background via morphological closing (eliminates parchment illumination gradients!)
    k_bg = max(9, int(round(max(h, w) * 0.45)) | 1)
    k_bg = min(k_bg, 61)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg, k_bg))
    bg = cv2.morphologyEx(gray_u8, cv2.MORPH_CLOSE, kernel).astype(np.float32)
    bg = np.maximum(bg, float(np.percentile(gray_u8, 80)))
    bg = np.maximum(bg, 32.0)

    # Normalized ink darkness (Beer-Lambert-like relative absorbance)
    darkness = np.clip((bg - gray_u8.astype(np.float32)) / bg, 0.0, 1.0)
    p98 = float(np.percentile(darkness, 98.5))
    p20 = float(np.percentile(darkness, 20.0))
    contrast = float(np.clip((p98 - p20) * 1.45, 0.0, 1.0))
    if p98 < 0.08:
        return np.zeros((h, w), dtype=np.float32), contrast

    # Otsu threshold on rescaled darkness gives an adaptive ink floor
    dark_u8 = np.clip(np.round(darkness / max(1e-4, p98) * 255.0), 0, 255).astype(np.uint8)
    otsu_t, _ = cv2.threshold(dark_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    floor_v = max(0.14, (otsu_t / 255.0) * 0.62)
    soft = np.clip((darkness / max(1e-4, p98) - floor_v) / max(0.15, 1.0 - floor_v), 0.0, 1.0).astype(np.float32)
    return soft, contrast


def _prune_crop_speckles(binary_u8: np.ndarray, *, min_area: int = 8) -> tuple[np.ndarray, int, float]:
    """Remove tiny isolated noise specks and detached border-bleed fragments touching crop rims.

    Returns `(cleaned_binary, kept_cc_count, border_touch_fraction)`.
    """
    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_u8, connectivity=8)
    if n_cc <= 1:
        return binary_u8, 0, 0.0

    h, w = binary_u8.shape[:2]
    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_cc)]
    max_area = max(areas) if areas else 0
    main_cid = 1 + int(np.argmax(areas)) if areas else 1
    mcx, mcy = float(centroids[main_cid][0]), float(centroids[main_cid][1])

    cleaned = np.zeros_like(binary_u8)
    kept_cc = 0
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[cid][0]), float(centroids[cid][1])
        if area < min_area and area < max_area * 0.06:
            continue
        touches_lr = (x <= 1) or (x + bw >= w - 1)
        touches_tb = (y <= 1) or (y + bh >= h - 1)
        # Drop detached neighbor-letter / adjacent-line descender bleed glued to outer 2px crop rim
        if cid != main_cid and touches_lr and area < max_area * 0.28 and bw <= max(6, int(w * 0.24)):
            continue
        if cid != main_cid and touches_tb and area < max_area * 0.28 and bh <= max(6, int(h * 0.28)):
            if abs(cy - mcy) > h * 0.26 or abs(cx - mcx) > w * 0.28:
                continue
        cleaned[labels == cid] = 1
        kept_cc += 1

    # Measure fraction of remaining ink touching the outer 2px border (signals clipped/crowded crops)
    ink_total = max(1, int(cleaned.sum()))
    border_mask = np.zeros_like(cleaned)
    border_mask[:2, :] = 1
    border_mask[-2:, :] = 1
    border_mask[:, :2] = 1
    border_mask[:, -2:] = 1
    border_touch = float(int((cleaned & border_mask).sum()) / ink_total)
    return cleaned, kept_cc, border_touch


def vectorize_real_glyph_crop(
    img_or_mask: np.ndarray,
    char: str,
    *,
    is_alpha_mask: bool | None = None,
    baseline_y_px: float | None = None,
    em_height_px: float | None = None,
    advance_px: float | None = None,
    min_clarity: float = 0.35,
    render_px: int = 128,
    spur_radius_factor: float = 1.65,
    source_tag: str = "real_manuscript",
    variant_id: str = "real_v1",
) -> RealGlyphVectorizationResult:
    """Vectorize a clear glyph crop from real manuscript training data into 1D `GlyphStrokes`.

    Handles both raw color/grayscale manuscript crops (dark ink on parchment) and pre-isolated
    ink alpha masks (such as `AllographGlyph.alpha` from `AllographBank`). Computes a calibrated
    `clarity_score` in `[0, 1]` and rejects blurry, faint, heavily fragmented, or blob-filled crops
    below `min_clarity` so only crisp, authentic historical letterforms enter a `StrokeFontBank`.
    """
    arr = np.asarray(img_or_mask)
    if arr.ndim < 2 or arr.shape[0] < 6 or arr.shape[1] < 4:
        return RealGlyphVectorizationResult(None, 0.0, 0.0, 0.0, 0, 0, reason="crop_too_small")

    soft, contrast = _extract_soft_ink_from_real_crop(arr, is_alpha_mask=is_alpha_mask)
    h, w = soft.shape[:2]

    # Measure ink ratio, connected-component cleanliness, and border-bleed isolation at native scale
    native_bin = (soft > 0.38).astype(np.uint8)
    native_bin, n_cc, border_touch = _prune_crop_speckles(native_bin, min_area=max(4, int(round(h * w * 0.002))))
    ink_ratio = float(native_bin.mean())

    if ink_ratio < 0.015:
        return RealGlyphVectorizationResult(None, 0.0, contrast, ink_ratio, n_cc, 0, reason="too_empty")
    if ink_ratio > 0.68:
        return RealGlyphVectorizationResult(None, 0.05, contrast, ink_ratio, n_cc, 0, reason="ink_blob")

    # Sharpness & clarity score combining contrast, sharpness, isolation (zero border-bleed), centering & CC count
    ys_ink, xs_ink = np.where(native_bin > 0)
    if len(xs_ink) < 8:
        return RealGlyphVectorizationResult(None, 0.0, contrast, ink_ratio, n_cc, 0, reason="insufficient_ink")

    gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    edge_band = cv2.dilate(native_bin, np.ones((3, 3), np.uint8)) - cv2.erode(native_bin, np.ones((3, 3), np.uint8))
    edge_sharp = float(np.percentile(grad_mag[edge_band > 0], 75)) if np.any(edge_band > 0) else 0.0
    sharp_score = float(np.clip(edge_sharp / 1.85, 0.0, 1.0))

    # Ideal ink density ~0.08..0.38, centered in crop, minimal outer-border clipping
    fill_score = float(np.clip(1.0 - abs(ink_ratio - 0.18) * 1.4, 0.25, 1.0))
    cc_score = float(np.clip(1.0 - max(0, n_cc - 2) * 0.10, 0.20, 1.0))
    isolation_score = float(np.clip(1.0 - border_touch * 5.5, 0.10, 1.0))
    cx_norm = abs(float(xs_ink.mean()) / max(1.0, float(w)) - 0.5) * 2.0
    center_score = float(np.clip(1.0 - cx_norm * 0.6, 0.4, 1.0))
    res_score = float(np.clip(min(h, w) / 24.0, 0.35, 1.0))
    clarity_score = float(
        np.clip(
            0.28 * contrast
            + 0.22 * sharp_score
            + 0.22 * isolation_score
            + 0.14 * cc_score
            + 0.08 * fill_score
            + 0.06 * (0.5 * center_score + 0.5 * res_score),
            0.0,
            1.0,
        )
    )

    if clarity_score < min_clarity:
        return RealGlyphVectorizationResult(
            None, clarity_score, contrast, ink_ratio, n_cc, 0, reason=f"low_clarity({clarity_score:.2f}<{min_clarity:.2f})"
        )

    # Mask out removed speckles from soft map before super-resolved upscaling
    keep_dil = cv2.dilate(native_bin, np.ones((3, 3), np.uint8))
    soft_clean = soft * keep_dil.astype(np.float32)

    # Determine canonical em scale & baseline anchor (ignore excess blank padding around isolated crops!)
    ink_h_native = float(ys_ink.max() - ys_ink.min() + 1)
    if em_height_px is not None and em_height_px > 8.0:
        em_native = float(em_height_px)
    else:
        # Isolated symbol/glyph crops without an external line height fill ~64% of em-height
        em_native = float(np.clip(ink_h_native / 0.64, max(12.0, ink_h_native * 1.15), max(h * 1.15, ink_h_native * 1.85)))
    scale = float(render_px) / max(10.0, em_native)
    scale = float(np.clip(scale, 1.0, 6.0))

    up_w = max(24, int(round(w * scale)))
    up_h = max(24, int(round(h * scale)))
    pad = max(16, int(round(render_px * 0.22)))

    up_soft = cv2.resize(soft_clean, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
    up_soft = cv2.GaussianBlur(up_soft, (0, 0), sigmaX=max(0.7, scale * 0.42))
    padded = np.zeros((up_h + 2 * pad, up_w + 2 * pad), dtype=np.uint8)
    padded[pad : pad + up_h, pad : pad + up_w] = (up_soft > 0.42).astype(np.uint8)

    # Mild morphological close heals 1px scanner pinholes without fusing distinct strokes
    if int(padded.sum()) > 60:
        padded = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    em_up = em_native * scale
    # Align normalized em-square so y=0.76 lands exactly on the real glyph's baseline!
    canon_baseline_y = 0.76
    if baseline_y_px is not None:
        base_up = pad + float(baseline_y_px) * scale
    else:
        # Default bottom of ink sits at baseline unless explicit baseline is provided
        base_up = pad + float(ys_ink.max() + 1) * scale
    y_origin = base_up - canon_baseline_y * em_up
    x_origin = pad + float(xs_ink.min()) * scale

    strokes = skeleton_to_strokes(
        padded,
        em_px=em_up,
        x_origin=x_origin,
        y_origin=y_origin,
        spur_radius_factor=spur_radius_factor,
        simplify_eps_px=max(1.2, em_up * 0.012),
    )
    if not strokes:
        return RealGlyphVectorizationResult(None, clarity_score, contrast, ink_ratio, n_cc, 0, reason="empty_skeleton")
    if len(strokes) > 18:
        return RealGlyphVectorizationResult(
            None, clarity_score * 0.6, contrast, ink_ratio, n_cc, len(strokes), reason=f"overfragmented({len(strokes)}_strokes)"
        )

    ink_w_native = float(xs_ink.max() - xs_ink.min() + 1)
    adv_native = float(advance_px) if (advance_px is not None and advance_px > 2.0) else (ink_w_native * 1.12)
    advance_em = float(np.clip(adv_native / max(8.0, em_native), 0.20, 1.35))

    glyph = GlyphStrokes(
        char=char,
        strokes=strokes,
        advance=advance_em,
        baseline_y=canon_baseline_y,
        source=source_tag,
        variant_id=variant_id,
    )
    return RealGlyphVectorizationResult(
        glyph=glyph,
        clarity_score=clarity_score,
        contrast=contrast,
        ink_ratio=ink_ratio,
        component_count=n_cc,
        stroke_count=len(strokes),
        reason="ok",
    )


def vectorize_real_line_crop(
    line_img: np.ndarray,
    text: str = "",
    *,
    target_h: int = 96,
    max_width_px: int = 640,
    spur_radius_factor: float = 1.55,
    source_tag: str = "real_manuscript_line",
    variant_id: str = "line_v1",
) -> RealGlyphVectorizationResult:
    """Vectorize a real multi-word historical manuscript line crop (any script/style) into 1D strokes.

    Handles aged/stained/unevenly lit parchment & paper scans across all scripts (Arabic, Hebrew,
    Syriac, German Kurrent/Kanzlei, Latin Gothic, Greek, Coptic, Devanagari, Tibetan, Ethiopic,
    Armenian, Glagolitic) using line-height-scaled morphological background normalization, adaptive
    Otsu ink extraction, top/bottom neighbor-line sliver rejection, and minimal-8 skeletonization.
    """
    arr = np.asarray(line_img)
    if arr.ndim < 2 or arr.shape[0] < 12 or arr.shape[1] < 16:
        return RealGlyphVectorizationResult(None, 0.0, 0.0, 0.0, 0, 0, reason="line_too_small")

    is_color = arr.ndim == 3 and arr.shape[2] >= 3
    img_bgr = arr[:, :, :3].astype(np.uint8) if is_color else None
    gray_u8 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if is_color else arr.astype(np.uint8)
    h0, w0 = gray_u8.shape[:2]

    # Auto-detect true negative / inverted microfilm scans (near-black border + bright white ink)
    # Never trigger on dark brown medieval parchment (which has border median > 55 and mean > 80)!
    border_pix = np.concatenate([gray_u8[0, :], gray_u8[-1, :], gray_u8[:, 0], gray_u8[:, -1]])
    if (
        float(np.median(border_pix)) < 45.0
        and float(gray_u8.mean()) < 80.0
        and float(np.percentile(gray_u8, 95)) > 195.0
    ):
        gray_u8 = (255 - gray_u8).astype(np.uint8)
        if img_bgr is not None:
            img_bgr = (255 - img_bgr).astype(np.uint8)

    # Rescale so line height ~ target_h (keeps thinning speed & radius thresholds consistent from 150 to 600 DPI!)
    scale = float(target_h) / max(16.0, float(h0))
    if w0 * scale > max_width_px:
        # Take clean horizontal snippet if extremely wide so detail stays crisp
        crop_w0 = max(32, int(round(max_width_px / max(0.2, scale))))
        gray_u8 = gray_u8[:, : min(w0, crop_w0)]
        if img_bgr is not None:
            img_bgr = img_bgr[:, : min(w0, crop_w0)]
        h0, w0 = gray_u8.shape[:2]
    up_w = max(24, int(round(w0 * scale)))
    up_h = max(24, int(round(h0 * scale)))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    gray = cv2.resize(gray_u8, (up_w, up_h), interpolation=interp)

    # Local background illumination kernel (tight enough to track uneven parchment stains!)
    k_bg = max(13, int(round(up_h * 0.34)) | 1)
    k_bg = min(k_bg, 39)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg, k_bg))

    if img_bgr is not None:
        # Beer-Lambert multi-channel absorption: captures iron-gall, carbon black, AND red/blue rubricated ink!
        bgr_up = cv2.resize(img_bgr, (up_w, up_h), interpolation=interp)
        bgr_clean = cv2.bilateralFilter(bgr_up, d=5, sigmaColor=18, sigmaSpace=14)
        ch_drops: list[np.ndarray] = []
        for ci in range(3):
            ch_u8 = bgr_clean[:, :, ci]
            bg_c = cv2.morphologyEx(ch_u8, cv2.MORPH_CLOSE, kernel).astype(np.float32)
            bg_c = np.maximum(bg_c, float(np.percentile(ch_u8, 65)))
            bg_c = np.maximum(bg_c, 32.0)
            ch_drops.append(np.clip((bg_c - ch_u8.astype(np.float32)) / bg_c, 0.0, 1.0))
        darkness = np.maximum(ch_drops[0], np.maximum(ch_drops[1], ch_drops[2]))
    else:
        gray_clean = cv2.bilateralFilter(gray, d=5, sigmaColor=18, sigmaSpace=14)
        bg = cv2.morphologyEx(gray_clean, cv2.MORPH_CLOSE, kernel).astype(np.float32)
        bg = np.maximum(bg, float(np.percentile(gray_clean, 65)))
        bg = np.maximum(bg, 32.0)
        darkness = np.clip((bg - gray_clean.astype(np.float32)) / bg, 0.0, 1.0)

    p99 = float(np.percentile(darkness, 99.0))
    p96 = float(np.percentile(darkness, 96.0))
    p25 = float(np.percentile(darkness, 25.0))
    contrast = float(np.clip((p99 - p25) * 1.45, 0.0, 1.0))
    if p99 < 0.08:
        return RealGlyphVectorizationResult(None, 0.0, contrast, 0.0, 0, 0, reason="too_faint")

    # Normalize against p96-anchored scale so a single dark ink blot never suppresses delicate iron-gall hairlines!
    norm_hi = max(0.14, min(p99, max(p96 * 1.25, p99 * 0.72)))
    dark_u8 = np.clip(np.round(darkness / norm_hi * 255.0), 0, 255).astype(np.uint8)
    otsu_t, _ = cv2.threshold(dark_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Hybrid threshold: Otsu core + hairline-preserving local-contrast recovery (gated by global darkness floor)
    core_thr = max(50, int(round(otsu_t * 0.88)))
    binary_core = (dark_u8 >= core_thr).astype(np.uint8)
    hairline_floor = max(0.095, p96 * 0.30)
    local_mean = cv2.GaussianBlur(darkness, (0, 0), sigmaX=max(3.5, up_h * 0.10))
    binary_hair = ((darkness >= hairline_floor) & ((darkness - local_mean) > max(0.055, p96 * 0.19))).astype(np.uint8)
    binary = np.maximum(binary_core, binary_hair)

    # Remove tiny dust speckles, outer margin shadow bars, ruling lines, & neighbor-line slivers
    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary)
    kept_cc = 0
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        cy = float(centroids[cid][1])
        if area < 9:
            continue
        # Drop stray ascenders/descenders from adjacent lines clinging strictly to outer top/bottom rim
        if (y <= 1 and cy < up_h * 0.14 and bh < up_h * 0.24) or (
            y + bh >= up_h - 1 and cy > up_h * 0.86 and bh < up_h * 0.24
        ):
            continue
        # Drop vertical dark margin shadow bars hugging far-left or far-right crop border
        if (x <= 2 or x + bw >= up_w - 2) and bw <= max(7, int(up_h * 0.09)) and bh > up_h * 0.42:
            continue
        # Drop thin horizontal ruling / border lines hugging the extreme top or bottom 12%
        if bw > up_w * 0.42 and bh <= max(6, int(up_h * 0.10)) and (cy < up_h * 0.13 or cy > up_h * 0.87):
            continue
        cleaned[labels == cid] = 1
        kept_cc += 1

    ink_ratio = float(cleaned.mean())
    if ink_ratio < 0.012:
        return RealGlyphVectorizationResult(None, 0.0, contrast, ink_ratio, kept_cc, 0, reason="too_empty")
    if ink_ratio > 0.62:
        return RealGlyphVectorizationResult(None, 0.05, contrast, ink_ratio, kept_cc, 0, reason="too_dense")

    # Gentle close heals 1px scanner pinholes without fusing adjacent letters
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    ys, xs = np.where(cleaned > 0)
    if len(xs) < 16:
        return RealGlyphVectorizationResult(None, 0.0, contrast, ink_ratio, kept_cc, 0, reason="insufficient_ink")

    # Normalize em height to the actual vertical ink span (clamped) so wide margins never shrink re-stroked nib scale!
    ink_span_y = float(np.percentile(ys, 97) - np.percentile(ys, 3))
    em_px = float(np.clip(ink_span_y / 0.78, up_h * 0.48, up_h * 1.05))
    em_px = max(32.0, em_px)
    x_org = float(xs.min())
    y_org = float(np.percentile(ys, 3) - 0.10 * em_px)
    strokes = skeleton_to_strokes(
        cleaned,
        em_px=em_px,
        x_origin=x_org,
        y_origin=y_org,
        spur_radius_factor=spur_radius_factor,
        simplify_eps_px=max(1.15, em_px * 0.012),
    )
    if not strokes:
        return RealGlyphVectorizationResult(None, 0.0, contrast, ink_ratio, kept_cc, 0, reason="empty_skeleton")

    adv_em = float((xs.max() - xs.min() + 1) / em_px)
    clarity = float(np.clip(0.55 * contrast + 0.45 * (1.0 - abs(ink_ratio - 0.16) * 1.8), 0.1, 1.0))
    glyph = GlyphStrokes(
        char=text or "line",
        strokes=strokes,
        advance=max(0.4, adv_em),
        baseline_y=0.76,
        source=source_tag,
        variant_id=variant_id,
    )
    return RealGlyphVectorizationResult(
        glyph=glyph,
        clarity_score=clarity,
        contrast=contrast,
        ink_ratio=ink_ratio,
        component_count=kept_cc,
        stroke_count=len(strokes),
        reason="ok",
    )


def vectorize_allograph_bank(
    bank_or_dir: Any,
    *,
    min_clarity: float = 0.42,
    min_confidence: float = 0.0,
    max_variants_per_char: int = 12,
    chars: Sequence[str] | None = None,
    render_px: int = 128,
    spur_radius_factor: float = 1.65,
    commercial_safe_only: bool = False,
) -> tuple[StrokeFontBank, dict[str, Any]]:
    """Vectorize clear real manuscript glyphs from an `AllographBank` into a `StrokeFontBank`.

    Preserves zero-leakage provenance, upstream license metadata, real scribal baselines, and real
    stroke-width radii (`source_radii`) so any real historical scribe's hand can be kinematically
    perturbed and re-stroked through `VirtualScribe`.
    """
    if isinstance(bank_or_dir, (str, Path)):
        from rediscover.ocr.synth_lab.allograph_font import AllographBank

        bank = AllographBank.load(Path(bank_or_dir))
        src_path = str(Path(bank_or_dir))
    else:
        bank = bank_or_dir
        src_path = str(getattr(bank, "bank_id", "in_memory_allograph_bank"))

    if commercial_safe_only and not bool(getattr(bank, "commercial_safe", False)):
        raise PermissionError(
            f"AllographBank '{getattr(bank, 'bank_id', src_path)}' has license={getattr(bank, 'license', 'UNKNOWN')} "
            "(commercial_safe=False); refusing under commercial_safe_only=True."
        )

    med_h = float(getattr(bank, "median_line_height_px", 44.0) or 44.0)
    # Approximate em height from median line height (accounts for ascender+descender room)
    em_h_est = max(24.0, med_h * 0.92)
    target_chars = list(chars) if chars is not None else list(bank.glyphs_by_char.keys())

    stroke_bank = StrokeFontBank(
        name=f"{getattr(bank, 'bank_id', 'real_bank')}_vectorized",
        source_type="real_manuscript_vectorized",
        license_str=str(getattr(bank, "license", "UNKNOWN")),
        source_path=src_path,
        default_advance=0.55,
        baseline_y=0.76,
    )

    attempted = 0
    accepted = 0
    rejected_reasons: dict[str, int] = {}
    clarity_scores: list[float] = []
    per_char_counts: dict[str, int] = {}

    for ch in target_chars:
        raw_glyphs = list(bank.glyphs_by_char.get(ch, []))
        if not raw_glyphs:
            continue
        # Prioritize highest quality / confidence real glyphs first
        raw_glyphs.sort(
            key=lambda g: (float(getattr(g, "quality_score", 0.0)), float(getattr(g, "confidence", 0.0))),
            reverse=True,
        )
        kept_for_ch = 0
        for gi, ag in enumerate(raw_glyphs):
            if kept_for_ch >= max_variants_per_char:
                break
            conf = float(getattr(ag, "confidence", 1.0))
            if conf < min_confidence:
                rejected_reasons["low_confidence"] = rejected_reasons.get("low_confidence", 0) + 1
                continue
            attempted += 1
            res = vectorize_real_glyph_crop(
                ag.alpha,
                ch,
                is_alpha_mask=True,
                baseline_y_px=float(getattr(ag, "baseline_y", ag.alpha.shape[0] * 0.78)),
                em_height_px=em_h_est,
                advance_px=float(getattr(ag, "advance_px", ag.alpha.shape[1])),
                min_clarity=min_clarity,
                render_px=render_px,
                spur_radius_factor=spur_radius_factor,
                source_tag=f"real_bank:{getattr(bank, 'bank_id', 'bank')}",
                variant_id=f"{getattr(ag, 'source_stem', 'doc')}_{getattr(ag, 'line_id', 'l')}_{gi}",
            )
            if res.glyph is not None:
                stroke_bank.add_glyph(res.glyph)
                accepted += 1
                kept_for_ch += 1
                clarity_scores.append(res.clarity_score)
            else:
                key_r = res.reason.split("(", 1)[0]
                rejected_reasons[key_r] = rejected_reasons.get(key_r, 0) + 1
        if kept_for_ch > 0:
            per_char_counts[ch] = kept_for_ch

    stats = {
        "source_bank_id": str(getattr(bank, "bank_id", "")),
        "license": str(getattr(bank, "license", "UNKNOWN")),
        "commercial_safe": bool(getattr(bank, "commercial_safe", False)),
        "zero_leakage_verified": bool(getattr(bank, "zero_leakage_verified", False)),
        "eval_overlap_count": int(getattr(bank, "eval_overlap_count", 0)),
        "chars_vectorized": len(per_char_counts),
        "glyphs_attempted": attempted,
        "glyphs_accepted": accepted,
        "accept_rate": round(accepted / max(1, attempted), 4),
        "median_clarity": round(float(np.median(clarity_scores)), 3) if clarity_scores else 0.0,
        "rejected_reasons": rejected_reasons,
    }
    return stroke_bank, stats


def vectorize_glyph_directory(
    glyph_dir: Path | str,
    *,
    manifest_path: Path | str | None = None,
    min_clarity: float = 0.40,
    max_variants_per_char: int = 16,
    is_alpha_mask: bool | None = None,
    license_str: str = "UNKNOWN",
    render_px: int = 128,
    spur_radius_factor: float = 1.65,
) -> tuple[StrokeFontBank, dict[str, Any]]:
    """Vectorize clear real glyph image crops from a folder (via JSON manifest or `UXXXX`/`U+XXXX` subfolders).

    Automatically skips `*_ctx.*` context strips, auto-detects alpha masks vs. parchment scans
    when `is_alpha_mask=None`, and retains the highest-clarity `max_variants_per_char` variants
    per symbol.
    """
    base = Path(glyph_dir)
    bank = StrokeFontBank(
        name=f"{base.name}_vectorized",
        source_type="real_manuscript_vectorized",
        license_str=license_str,
        source_path=str(base),
    )

    entries: list[dict[str, Any]] = []
    if manifest_path is not None:
        raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        entries = raw if isinstance(raw, list) else raw.get("glyphs", raw.get("items", []))
    else:
        for sub in sorted(base.iterdir()):
            if not sub.is_dir():
                continue
            ch_name = sub.name.strip()
            m_hex = re.fullmatch(r"[Uu]\+?([0-9A-Fa-f]{4,6})", ch_name)
            if m_hex:
                try:
                    ch = chr(int(m_hex.group(1), 16))
                except ValueError:
                    continue
            elif len(ch_name) == 1:
                ch = ch_name
            else:
                continue
            for img_fp in sorted(sub.iterdir()):
                if img_fp.suffix.lower() not in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"):
                    continue
                if img_fp.stem.endswith("_ctx"):
                    continue
                entries.append({"path": str(img_fp), "char": ch})

    by_char_candidates: dict[str, list[tuple[float, GlyphStrokes]]] = {}
    attempted = 0
    accepted_raw = 0
    rejected_reasons: dict[str, int] = {}

    for idx, item in enumerate(entries):
        ch = str(item.get("char", ""))
        if not ch:
            continue
        fp = Path(item["path"])
        if not fp.exists() and not fp.is_absolute():
            fp = base / fp
        if not fp.exists():
            continue
        buf = np.fromfile(str(fp), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        attempted += 1
        res = vectorize_real_glyph_crop(
            img,
            ch,
            is_alpha_mask=item.get("is_alpha_mask", is_alpha_mask),
            baseline_y_px=item.get("baseline_y_px"),
            em_height_px=item.get("em_height_px"),
            advance_px=item.get("advance_px"),
            min_clarity=min_clarity,
            render_px=render_px,
            spur_radius_factor=spur_radius_factor,
            source_tag=f"real_dir:{base.name}",
            variant_id=f"{fp.stem}_{idx}",
        )
        if res.glyph is not None:
            by_char_candidates.setdefault(ch, []).append((res.clarity_score, res.glyph))
            accepted_raw += 1
        else:
            key_r = res.reason.split("(", 1)[0]
            rejected_reasons[key_r] = rejected_reasons.get(key_r, 0) + 1

    kept_total = 0
    clarities: list[float] = []
    for ch, cands in by_char_candidates.items():
        cands.sort(key=lambda t: t[0], reverse=True)
        for score, g in cands[:max_variants_per_char]:
            bank.add_glyph(g)
            kept_total += 1
            clarities.append(score)

    return bank, {
        "source_dir": str(base),
        "license": license_str,
        "chars_vectorized": len(by_char_candidates),
        "glyphs_attempted": attempted,
        "glyphs_passed_clarity": accepted_raw,
        "glyphs_kept": kept_total,
        "median_clarity": round(float(np.median(clarities)), 3) if clarities else 0.0,
        "rejected_reasons": rejected_reasons,
    }


# ---------------------------------------------------------------------------
# 10. Trigram Contextual Cursive Joining & Connected-Hand Boundary Extraction
# ---------------------------------------------------------------------------

_CURSIVE_HIGH_EXIT: frozenset[str] = frozenset("ovwbröóòôõø")
_CURSIVE_DESC_EXIT: frozenset[str] = frozenset("gyj")
_CURSIVE_ASC_ENTRY: frozenset[str] = frozenset("bdfhkltſ")
_CURSIVE_ROUND_ENTRY: frozenset[str] = frozenset("acdgopqäöáàâã")
_CURSIVE_NON_JOIN_RIGHT: frozenset[str] = frozenset("sßxz")


@dataclass
class CursiveAnchors:
    """Contextual left-entry and right-exit ligature anchors for a single `GlyphStrokes`."""

    char: str
    can_join_left: bool
    can_join_right: bool
    entry_pt: np.ndarray  # (2,) float32 in glyph-local em coordinates
    exit_pt: np.ndarray  # (2,) float32 in glyph-local em coordinates
    entry_style: str  # "ascender" | "round" | "low" | "none"
    exit_style: str  # "high" | "descender" | "low" | "none"
    entry_stroke_idx: int = -1
    exit_stroke_idx: int = -1


def _is_cursive_letter(ch: str) -> bool:
    """Return True for lowercase alphabetic characters eligible for contextual cursive joining."""
    if len(ch) != 1 or not ch.isalpha():
        return False
    # Exclude uppercase (handled optionally as right-exit only) and non-joining symbols
    return ch.islower() or ch in ("ß", "ſ")


def detect_cursive_anchors(glyph: GlyphStrokes) -> CursiveAnchors:
    """Automatically locate left-entry and right-exit cursive boundary anchors on any `GlyphStrokes`.

    Works uniformly on SVG plotter fonts (Hershey/EMS), skeletonized TTFs, and vectorized real
    manuscript glyphs while ignoring floating dots/diacritics and crossbars.
    """
    ch = glyph.char
    zero = np.array([0.0, glyph.baseline_y], dtype=np.float32)
    if not glyph.strokes or len(ch) != 1 or ch.isspace():
        return CursiveAnchors(ch, False, False, zero, zero, "none", "none")

    is_lower = _is_cursive_letter(ch)
    is_upper_alpha = ch.isalpha() and ch.isupper()
    can_left = is_lower
    can_right = is_lower and (ch not in _CURSIVE_NON_JOIN_RIGHT)
    # Uppercase initials occasionally sweep out into the first lowercase letter (Chancery style)
    if is_upper_alpha and ch in "ACDEGHKLMNQRUVWZ":
        can_right = True

    if not (can_left or can_right):
        return CursiveAnchors(ch, False, False, zero, zero, "none", "none")

    by = glyph.baseline_y
    # Body strokes (skip dots & floating horizontal crossbars like t-bar)
    body_indices = [
        i
        for i, st in enumerate(glyph.strokes)
        if (not st.is_dot) and st.role != "bar" and len(st.points) >= 2
    ]
    if not body_indices:
        body_indices = [i for i, st in enumerate(glyph.strokes) if len(st.points) >= 1]
    if not body_indices:
        return CursiveAnchors(ch, False, False, zero, zero, "none", "none")

    exit_style = (
        "high"
        if ch in _CURSIVE_HIGH_EXIT
        else ("descender" if ch in _CURSIVE_DESC_EXIT else "low")
    )
    entry_style = (
        "ascender"
        if ch in _CURSIVE_ASC_ENTRY
        else ("round" if ch in _CURSIVE_ROUND_ENTRY else "low")
    )

    # Target y-bands for picking natural left-entry & right-exit anchor points
    entry_y_target = by - (0.28 if entry_style == "round" else 0.14)
    if exit_style == "high":
        exit_y_target = by - 0.34
    elif exit_style == "descender":
        exit_y_target = by + 0.08
    else:
        exit_y_target = by - 0.06

    best_entry = (1e9, zero.copy(), body_indices[0])
    best_exit = (1e9, zero.copy(), body_indices[-1])

    for si in body_indices:
        pts = glyph.strokes[si].points
        # Restrict candidate points to the vertical ink body band (skip high ascender finials for entry/exit)
        y_lo = by - 0.56
        y_hi = by + (0.28 if exit_style == "descender" else 0.16)
        in_band = (pts[:, 1] >= y_lo) & (pts[:, 1] <= y_hi)
        cand = pts[in_band] if np.any(in_band) else pts

        # Left-most point near natural entry height
        score_l = cand[:, 0] + 0.45 * np.abs(cand[:, 1] - entry_y_target)
        il = int(np.argmin(score_l))
        if float(score_l[il]) < best_entry[0]:
            best_entry = (float(score_l[il]), cand[il].copy(), si)

        # Right-most point near natural exit height
        score_r = -cand[:, 0] + 0.45 * np.abs(cand[:, 1] - exit_y_target)
        ir = int(np.argmin(score_r))
        if float(score_r[ir]) < best_exit[0]:
            best_exit = (float(score_r[ir]), cand[ir].copy(), si)

    return CursiveAnchors(
        char=ch,
        can_join_left=can_left,
        can_join_right=can_right,
        entry_pt=best_entry[1],
        exit_pt=best_exit[1],
        entry_style=entry_style,
        exit_style=exit_style,
        entry_stroke_idx=best_entry[2],
        exit_stroke_idx=best_exit[2],
    )


def _cubic_bezier_pts(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    steps: int = 12,
) -> np.ndarray:
    t = np.linspace(0.0, 1.0, max(4, steps), dtype=np.float32)[:, None]
    omt = 1.0 - t
    pts = (omt**3) * p0 + 3.0 * (omt**2) * t * p1 + 3.0 * omt * (t**2) * p2 + (t**3) * p3
    return pts.astype(np.float32)


def synthesize_trigram_cursive_connectors(
    placements: list[tuple[GlyphStrokes, float, float]],
    scribe: VirtualScribe,
    rng: np.random.Generator,
) -> list[tuple[Stroke, int]]:
    """Compute contextual cursive ligature strokes by inspecting every 3-glyph window `(prev, cur, next)`.

    For each eligible pair `(prev, cur)` with lookahead `next`:
      - Determines the exact boundary anchor `(x_bnd, y_bnd)` conditioned on `prev.exit_style`
        (`high` for `o/v/w/b/r`, `descender` for `g/y/j`, `low` for baseline-exit letters),
        `cur.entry_style` (`ascender`, `round`, `low`), and `next` lookahead height.
      - Gently adapts `cur`'s incoming stroke tip when following a high-exit neighbor (e.g. `on`, `ve`, `or`).
      - Synthesizes a tangent-continuous hairline connector `Stroke` (`role="flourish"`) whose curvature
        ranges from smooth humanist garland (`cursive_angularity=0.0`) to crisp German Kurrent diagonal
        upstrokes (`cursive_angularity=0.6`).

    Returns a list of `(connector_stroke_in_line_coords, position_index)` tuples.
    """
    n = len(placements)
    if n < 2:
        return []

    anchors = [detect_cursive_anchors(g) for g, _gx, _dy in placements]
    connectors: list[tuple[Stroke, int]] = []

    for i in range(n - 1):
        g_prev, x_prev, dy_prev = placements[i]
        g_cur, x_cur, dy_cur = placements[i + 1]
        a_prev = anchors[i]
        a_cur = anchors[i + 1]
        a_next = anchors[i + 2] if (i + 2) < n else None

        if not (a_prev.can_join_right and a_cur.can_join_left):
            continue
        # Uppercase-to-lowercase joins happen occasionally (~45%), lowercase-to-lowercase at scribe.cursive_join_prob
        prob = scribe.cursive_join_prob * (0.45 if g_prev.char.isupper() else 1.0)
        if rng.random() > prob:
            continue

        # Absolute line coordinates of prev exit & cur entry
        p_ex = np.array([x_prev + float(a_prev.exit_pt[0]), dy_prev + float(a_prev.exit_pt[1])], dtype=np.float32)
        p_en = np.array([x_cur + float(a_cur.entry_pt[0]), dy_cur + float(a_cur.entry_pt[1])], dtype=np.float32)
        dx = float(p_en[0] - p_ex[0])
        dy = float(p_en[1] - p_ex[1])

        # Skip unnatural backwards leaps or wide gaps
        if dx < -0.05 or dx > 0.56 or abs(dy) > 0.62:
            continue

        # 3-glyph trigram lookahead bias: if `next` is an ascender/high-entry letter and `cur` is short, lift slightly
        lookahead_lift = 0.0
        if a_next is not None and a_next.can_join_left:
            if a_next.entry_style == "ascender":
                lookahead_lift = -0.025
            elif a_next.entry_style == "round":
                lookahead_lift = -0.012

        ang = float(np.clip(scribe.cursive_angularity, 0.0, 1.0))
        x_mid = 0.5 * (p_ex[0] + p_en[0])

        # Context-dependent ligature geometry conditioned on (prev.exit_style, cur.entry_style, next)
        if a_prev.exit_style == "high":
            # High-exit join (o/v/w/b/r -> next): horizontal/slightly dipping high bridge!
            # Gently adapt cur's entry height upward toward the high bridge for authentic `on`/`ve`/`or` flow
            y_target_en = float(0.62 * p_en[1] + 0.38 * p_ex[1] + lookahead_lift)
            p_en_adj = np.array([p_en[0], y_target_en], dtype=np.float32)
            dip = (0.045 * (1.0 - 0.5 * ang)) + float(rng.uniform(-0.012, 0.018))
            c1 = np.array([p_ex[0] + max(0.03, dx * 0.35), p_ex[1] + dip], dtype=np.float32)
            c2 = np.array([p_en_adj[0] - max(0.03, dx * 0.30), p_en_adj[1] + dip * 0.5 + lookahead_lift], dtype=np.float32)
            pts = _cubic_bezier_pts(p_ex, c1, c2, p_en_adj, steps=10)
            press = np.linspace(0.72, 0.54, len(pts), dtype=np.float32)
        elif a_prev.exit_style == "descender":
            # Descender-loop return (g/y/j -> next): upward sweeping hairline crossing baseline!
            base_mid = dy_cur + g_cur.baseline_y
            c1 = np.array([p_ex[0] + max(0.04, dx * 0.42), max(p_ex[1], base_mid + 0.04)], dtype=np.float32)
            c2 = np.array([x_mid + max(0.02, dx * 0.15), base_mid - 0.06 + lookahead_lift], dtype=np.float32)
            pts = _cubic_bezier_pts(p_ex, c1, c2, p_en, steps=12)
            press = np.linspace(0.62, 0.50, len(pts), dtype=np.float32)
        elif a_cur.entry_style == "ascender":
            # Low-exit -> tall ascender (l/h/k/b/t): crisp diagonal sweeping upstroke
            c1 = np.array([p_ex[0] + max(0.03, dx * 0.40), p_ex[1] + 0.025 * (1.0 - ang)], dtype=np.float32)
            c2 = np.array([p_en[0] - max(0.03, dx * 0.32), p_en[1] + 0.05 * (1.0 - ang) + lookahead_lift], dtype=np.float32)
            pts = _cubic_bezier_pts(p_ex, c1, c2, p_en, steps=10)
            press = np.linspace(0.64, 0.48, len(pts), dtype=np.float32)
        else:
            # Classic under-garland (humanist) to diagonal upstroke (Kurrent) baseline ligature
            sag = (0.055 * (1.0 - 0.72 * ang)) + float(rng.uniform(-0.010, 0.016))
            c1 = np.array([p_ex[0] + max(0.025, dx * 0.36), p_ex[1] + sag], dtype=np.float32)
            c2 = np.array([p_en[0] - max(0.025, dx * 0.32), p_en[1] + sag * 0.65 + lookahead_lift], dtype=np.float32)
            pts = _cubic_bezier_pts(p_ex, c1, c2, p_en, steps=10)
            press = np.linspace(0.68, 0.52, len(pts), dtype=np.float32)

        connectors.append(
            (
                Stroke(points=pts, pressure=press, role="flourish", closed=False, is_dot=False),
                i,
            )
        )

    return connectors


@dataclass
class CursiveTrigramExtraction:
    """Result of locating exact ligature boundaries & vectorizing a middle glyph from a 3-glyph connected window."""

    glyph: GlyphStrokes | None
    left_boundary_xy: tuple[float, float] | None  # exact cut point (x_px, y_px) in word crop
    right_boundary_xy: tuple[float, float] | None
    prev_char: str
    cur_char: str
    next_char: str
    clarity_score: float
    reason: str = "ok"


def segment_cursive_trigram_boundary(
    word_img_or_mask: np.ndarray,
    cur_char: str,
    *,
    prev_char: str = "",
    next_char: str = "",
    approx_x0: int | None = None,
    approx_x1: int | None = None,
    search_margin_px: int | None = None,
    baseline_y_px: float | None = None,
    is_alpha_mask: bool | None = None,
    min_clarity: float = 0.32,
) -> CursiveTrigramExtraction:
    """Find exact cursive ligature boundaries in a 3-glyph connected word crop and vectorize the middle glyph.

    Given a real connected cursive crop containing `(prev_char, cur_char, next_char)` and rough
    column estimates `[approx_x0, approx_x1]` for `cur_char` (defaulting to the middle third),
    locates the exact minimum-ink-thickness ligature valley on both the left and right boundaries,
    records the exact `(x, y)` ligature crossing heights, crops cleanly at those boundaries, and
    vectorizes `cur_char` into contextual `GlyphStrokes` tagged with `trigram:<prev>_<cur>_<next>`.
    """
    soft, _contrast = _extract_soft_ink_from_real_crop(word_img_or_mask, is_alpha_mask=is_alpha_mask)
    h, w = soft.shape[:2]
    if h < 8 or w < 12:
        return CursiveTrigramExtraction(None, None, None, prev_char, cur_char, next_char, 0.0, reason="word_too_small")

    binary = (soft > 0.36).astype(np.uint8)
    col_mass = binary.sum(axis=0).astype(np.float32)

    x0_est = int(round(w / 3.0)) if approx_x0 is None else int(np.clip(approx_x0, 2, w - 4))
    x1_est = int(round(2.0 * w / 3.0)) if approx_x1 is None else int(np.clip(approx_x1, x0_est + 3, w - 2))
    span = max(6, x1_est - x0_est)
    margin = max(3, int(round(span * 0.28))) if search_margin_px is None else max(2, int(search_margin_px))

    def _find_valley(center_x: int, lo_lim: int, hi_lim: int) -> tuple[int, float]:
        lo = max(lo_lim, center_x - margin)
        hi = min(hi_lim, center_x + margin)
        if hi <= lo:
            bx = int(np.clip(center_x, 0, w - 1))
        else:
            # Prefer minimum vertical ink mass (single-hairline ligature crossing!) with slight centrality prior
            xs = np.arange(lo, hi + 1, dtype=np.float32)
            prior = 0.08 * np.abs(xs - float(center_x)) / max(1.0, float(margin))
            scores = col_mass[lo : hi + 1] + prior
            bx = lo + int(np.argmin(scores))
        ys = np.where(binary[:, bx] > 0)[0]
        by_cut = float(np.median(ys)) if len(ys) > 0 else (float(baseline_y_px) if baseline_y_px is not None else h * 0.65)
        return bx, by_cut

    lx, ly = _find_valley(x0_est, 1, max(2, x1_est - 4))
    rx, ry = _find_valley(x1_est, min(w - 2, lx + 4), w - 2)
    if rx <= lx + 2:
        return CursiveTrigramExtraction(None, (float(lx), ly), (float(rx), ry), prev_char, cur_char, next_char, 0.0, reason="degenerate_bounds")

    sub_soft = soft[:, lx : rx + 1]
    sub_u8 = np.clip(np.round(sub_soft * 255.0), 0, 255).astype(np.uint8)
    v_res = vectorize_real_glyph_crop(
        sub_u8,
        cur_char,
        is_alpha_mask=True,
        baseline_y_px=baseline_y_px,
        em_height_px=float(h) * 0.92,
        min_clarity=min_clarity,
        source_tag="real_cursive_trigram",
        variant_id=f"trigram_{prev_char or '_'}_{cur_char}_{next_char or '_'}",
    )
    return CursiveTrigramExtraction(
        glyph=v_res.glyph,
        left_boundary_xy=(float(lx), ly),
        right_boundary_xy=(float(rx), ry),
        prev_char=prev_char,
        cur_char=cur_char,
        next_char=next_char,
        clarity_score=v_res.clarity_score,
        reason=v_res.reason,
    )


# ---------------------------------------------------------------------------
# 11. Multi-Script Contextual Shaping, Shaped-Word Skeletonizer & Script Scribes
# ---------------------------------------------------------------------------

# Pure-Python Unicode Arabic / Persian Presentation Forms-B table:
# char -> (isolated, final, initial, medial); None where letter does not join left
_ARABIC_FORMS: dict[str, tuple[str, str, str | None, str | None]] = {
    "\u0621": ("\ufe80", "\ufe80", None, None),  # hamza
    "\u0622": ("\ufe81", "\ufe82", None, None),  # alef madda
    "\u0623": ("\ufe83", "\ufe84", None, None),  # alef hamza above
    "\u0624": ("\ufe85", "\ufe86", None, None),  # waw hamza
    "\u0625": ("\ufe87", "\ufe88", None, None),  # alef hamza below
    "\u0626": ("\ufe89", "\ufe8a", "\ufe8b", "\ufe8c"),  # yeh hamza
    "\u0627": ("\ufe8d", "\ufe8e", None, None),  # alef
    "\u0628": ("\ufe8f", "\ufe90", "\ufe91", "\ufe92"),  # beh
    "\u0629": ("\ufe93", "\ufe94", None, None),  # teh marbuta
    "\u062a": ("\ufe95", "\ufe96", "\ufe97", "\ufe98"),  # teh
    "\u062b": ("\ufe99", "\ufe9a", "\ufe9b", "\ufe9c"),  # theh
    "\u062c": ("\ufe9d", "\ufe9e", "\ufe9f", "\ufea0"),  # jeem
    "\u062d": ("\ufea1", "\ufea2", "\ufea3", "\ufea4"),  # hah
    "\u062e": ("\ufea5", "\ufea6", "\ufea7", "\ufea8"),  # khah
    "\u062f": ("\ufea9", "\ufeaa", None, None),  # dal
    "\u0630": ("\ufeab", "\ufeac", None, None),  # thal
    "\u0631": ("\ufead", "\ufeae", None, None),  # reh
    "\u0632": ("\ufeaf", "\ufeb0", None, None),  # zain
    "\u0633": ("\ufeb1", "\ufeb2", "\ufeb3", "\ufeb4"),  # seen
    "\u0634": ("\ufeb5", "\ufeb6", "\ufeb7", "\ufeb8"),  # sheen
    "\u0635": ("\ufeb9", "\ufeba", "\ufebb", "\ufebc"),  # sad
    "\u0636": ("\ufebd", "\ufebe", "\ufebf", "\ufec0"),  # dad
    "\u0637": ("\ufec1", "\ufec2", "\ufec3", "\ufec4"),  # tah
    "\u0638": ("\ufec5", "\ufec6", "\ufec7", "\ufec8"),  # zah
    "\u0639": ("\ufec9", "\ufeca", "\ufecb", "\ufecc"),  # ain
    "\u063a": ("\ufecd", "\ufece", "\ufecf", "\ufed0"),  # ghain
    "\u0640": ("\u0640", "\u0640", "\u0640", "\u0640"),  # tatweel/kashida
    "\u0641": ("\ufed1", "\ufed2", "\ufed3", "\ufed4"),  # feh
    "\u0642": ("\ufed5", "\ufed6", "\ufed7", "\ufed8"),  # qaf
    "\u0643": ("\ufed9", "\ufeda", "\ufedb", "\ufedc"),  # kaf
    "\u0644": ("\ufedd", "\ufede", "\ufedf", "\ufee0"),  # lam
    "\u0645": ("\ufee1", "\ufee2", "\ufee3", "\ufee4"),  # meem
    "\u0646": ("\ufee5", "\ufee6", "\ufee7", "\ufee8"),  # noon
    "\u0647": ("\ufee9", "\ufeea", "\ufeeb", "\ufeec"),  # heh
    "\u0648": ("\ufeed", "\ufeee", None, None),  # waw
    "\u0649": ("\ufeef", "\ufef0", None, None),  # alef maksura
    "\u064a": ("\ufef1", "\ufef2", "\ufef3", "\ufef4"),  # yeh
    # Persian / Ottoman extensions
    "\u067e": ("\ufb56", "\ufb57", "\ufb58", "\ufb59"),  # peh
    "\u0686": ("\ufb7a", "\ufb7b", "\ufb7c", "\ufb7d"),  # tcheh
    "\u0698": ("\ufb8a", "\ufb8b", None, None),  # jeh
    "\u06a9": ("\ufb8e", "\ufb8f", "\ufb90", "\ufb91"),  # keheh
    "\u06af": ("\ufb92", "\ufb93", "\ufb94", "\ufb95"),  # gaf
    "\u06cc": ("\ufbfc", "\ufbfd", "\ufbfe", "\ufbff"),  # farsi yeh
}
_LAM_ALEF_LIGS: dict[str, tuple[str, str]] = {
    "\u0622": ("\ufef5", "\ufef6"),  # lam + alef madda (isolated, final)
    "\u0623": ("\ufef7", "\ufef8"),  # lam + alef hamza above
    "\u0625": ("\ufef9", "\ufefa"),  # lam + alef hamza below
    "\u0627": ("\ufefb", "\ufefc"),  # lam + alef
}


def shape_arabic_presentation_forms(text: str) -> str:
    """Pure-Python contextual Arabic/Persian shaper into Unicode Presentation Forms-B (+ Lam-Alif).

    Returns logically ordered shaped characters (reverse for visual RTL placement). Works
    cross-platform with zero HarfBuzz/raqm dependency on fonts like `amiri.ttf` or `arial.ttf`.
    """
    # Strip combining tashkil marks for base adjacency check while keeping them attached
    chars = list(text)
    out: list[str] = []
    i = 0
    n = len(chars)
    prev_joins_left = False

    def _next_base(idx: int) -> str | None:
        j = idx + 1
        while j < n and (0x064B <= ord(chars[j]) <= 0x065F or ord(chars[j]) == 0x0670):
            j += 1
        return chars[j] if j < n else None

    while i < n:
        ch = chars[i]
        # Pass through Arabic diacritics without breaking join state
        if 0x064B <= ord(ch) <= 0x065F or ord(ch) == 0x0670:
            out.append(ch)
            i += 1
            continue
        if ch not in _ARABIC_FORMS:
            out.append(ch)
            prev_joins_left = False
            i += 1
            continue

        # Check Lam-Alif mandatory ligature
        if ch == "\u0644" and i + 1 < n and chars[i + 1] in _LAM_ALEF_LIGS:
            iso_lig, fin_lig = _LAM_ALEF_LIGS[chars[i + 1]]
            out.append(fin_lig if prev_joins_left else iso_lig)
            prev_joins_left = False
            i += 2
            continue

        iso, fin, ini, med = _ARABIC_FORMS[ch]
        nxt = _next_base(i)
        next_can_join_right = (nxt is not None) and (nxt in _ARABIC_FORMS) and (nxt != "\u0621")
        can_join_left = ini is not None
        join_r = prev_joins_left
        join_l = can_join_left and next_can_join_right

        if join_r and join_l and med is not None:
            out.append(med)
        elif join_r:
            out.append(fin)
        elif join_l and ini is not None:
            out.append(ini)
        else:
            out.append(iso)

        prev_joins_left = can_join_left
        i += 1

    return "".join(out)


# Script-authentic Virtual Scribe presets matching real historical pen/reed/qalam/kulmus angles!
SCRIPT_VIRTUAL_SCRIBES: dict[str, VirtualScribe] = {
    "german_kurrent_18c": VirtualScribe(
        name="german_kurrent_18c",
        nib_type="pointed_quill",
        nib_width_em=0.056,
        nib_angle_deg=26.0,
        nib_aspect=0.28,
        slant_deg=24.0,
        baseline_drift_em=0.030,
        spatial_drift=0.020,
        stroke_slip=0.015,
        overshoot=0.042,
        hurry=0.45,
        ink_depletion=0.24,
        cursive_connect=True,
        cursive_join_prob=0.92,
        cursive_angularity=0.76,
        pen_lift_prob=0.16,
        identity=ScribeIdentity("kurrent_18c", seed=1780, aspect_x=0.88, x_height_scale=0.78, ascender_scale=1.40, descender_scale=1.40, crossbar_slope_deg=9.0, crossbar_reach=1.22),
    ),
    "german_fraktur_16c": VIRTUAL_SCRIBES["monastic_bastarda"].copy(
        name="german_fraktur_16c",
        nib_width_em=0.084,
        nib_angle_deg=42.0,
        nib_aspect=0.22,
        slant_deg=3.0,
        preserve_source_radii=0.35,
        pen_lift_prob=0.06,
    ),
    "latin_chancery_16c": VIRTUAL_SCRIBES["kanzlei_formal"].copy(
        name="latin_chancery_16c",
        preserve_source_radii=0.25,
        cursive_connect=True,
        cursive_join_prob=0.72,
    ),
    "arabic_naskh_qalam": VirtualScribe(
        name="arabic_naskh_qalam",
        nib_type="broad_quill",
        nib_width_em=0.068,
        nib_angle_deg=-56.0,  # authentic Arabic reed qalam angle (thick horizontals & curves!)
        nib_aspect=0.26,
        slant_deg=-2.0,
        baseline_drift_em=0.022,
        spatial_drift=0.016,
        stroke_slip=0.010,
        stroke_rot_deg=1.6,
        overshoot=0.018,
        loop_gap_prob=0.18,
        hurry=0.22,
        tremor=0.0025,
        preserve_source_radii=0.38,
        ink_pooling=0.20,
        ink_depletion=0.22,
        pen_lift_prob=0.10,
    ),
    "arabic_ruqaa_qalam": VirtualScribe(
        name="arabic_ruqaa_qalam",
        nib_type="broad_quill",
        nib_width_em=0.074,
        nib_angle_deg=-52.0,
        nib_aspect=0.30,
        slant_deg=-5.0,
        baseline_drift_em=0.032,
        spatial_drift=0.020,
        stroke_slip=0.012,
        stroke_rot_deg=2.2,
        overshoot=0.024,
        loop_gap_prob=0.26,
        hurry=0.38,
        tremor=0.0035,
        preserve_source_radii=0.35,
        ink_pooling=0.18,
        ink_depletion=0.28,
        pen_lift_prob=0.16,
    ),
    "persian_nastaliq_qalam": VirtualScribe(
        name="persian_nastaliq_qalam",
        nib_type="broad_quill",
        nib_width_em=0.066,
        nib_angle_deg=-60.0,
        nib_aspect=0.22,
        slant_deg=-4.0,
        baseline_drift_em=0.026,
        spatial_drift=0.016,
        stroke_slip=0.009,
        overshoot=0.018,
        hurry=0.24,
        preserve_source_radii=0.45,
        ink_pooling=0.20,
        ink_depletion=0.20,
        pen_lift_prob=0.09,
    ),
    "hebrew_genizah_kulmus": VirtualScribe(
        name="hebrew_genizah_kulmus",
        nib_type="broad_quill",
        nib_width_em=0.082,
        nib_angle_deg=68.0,  # steep Hebrew square kulmus (heavy horizontal roofs/bases, crisp verticals!)
        nib_aspect=0.26,
        slant_deg=-1.5,
        baseline_drift_em=0.026,
        spatial_drift=0.018,
        stroke_slip=0.013,
        stroke_rot_deg=1.8,
        overshoot=0.024,
        loop_gap_prob=0.22,
        hurry=0.22,
        tremor=0.003,
        preserve_source_radii=0.32,
        ink_pooling=0.22,
        ink_depletion=0.22,
        pen_lift_prob=0.12,
    ),
    "hebrew_solitreo_cursive": VirtualScribe(
        name="hebrew_solitreo_cursive",
        nib_type="pointed_quill",
        nib_width_em=0.058,
        nib_angle_deg=54.0,
        nib_aspect=0.34,
        slant_deg=-8.0,
        baseline_drift_em=0.032,
        spatial_drift=0.022,
        stroke_slip=0.015,
        overshoot=0.034,
        hurry=0.40,
        preserve_source_radii=0.25,
        ink_depletion=0.26,
        pen_lift_prob=0.18,
    ),
    "syriac_serto_reed": VirtualScribe(
        name="syriac_serto_reed",
        nib_type="broad_quill",
        nib_width_em=0.068,
        nib_angle_deg=-50.0,
        nib_aspect=0.28,
        slant_deg=-3.0,
        baseline_drift_em=0.022,
        spatial_drift=0.016,
        stroke_slip=0.010,
        overshoot=0.020,
        hurry=0.25,
        preserve_source_radii=0.38,
        ink_pooling=0.18,
        ink_depletion=0.20,
        pen_lift_prob=0.11,
    ),
    "greek_byzantine_reed": VirtualScribe(
        name="greek_byzantine_reed",
        nib_type="broad_quill",
        nib_width_em=0.062,
        nib_angle_deg=32.0,
        nib_aspect=0.30,
        slant_deg=11.0,
        baseline_drift_em=0.028,
        spatial_drift=0.020,
        stroke_slip=0.014,
        overshoot=0.032,
        hurry=0.34,
        preserve_source_radii=0.28,
        ink_depletion=0.22,
        pen_lift_prob=0.14,
    ),
    "coptic_uncial_reed": VirtualScribe(
        name="coptic_uncial_reed",
        nib_type="broad_quill",
        nib_width_em=0.076,
        nib_angle_deg=36.0,
        nib_aspect=0.26,
        slant_deg=1.5,
        baseline_drift_em=0.020,
        spatial_drift=0.016,
        stroke_slip=0.012,
        overshoot=0.022,
        hurry=0.18,
        preserve_source_radii=0.32,
        ink_pooling=0.20,
        ink_depletion=0.18,
        pen_lift_prob=0.09,
    ),
    "devanagari_sanskrit_reed": VirtualScribe(
        name="devanagari_sanskrit_reed",
        nib_type="broad_quill",
        nib_width_em=0.064,
        nib_angle_deg=38.0,
        nib_aspect=0.30,
        slant_deg=2.0,
        baseline_drift_em=0.020,
        spatial_drift=0.015,
        stroke_slip=0.009,
        overshoot=0.018,
        hurry=0.22,
        preserve_source_radii=0.40,
        ink_pooling=0.18,
        ink_depletion=0.20,
        pen_lift_prob=0.10,
    ),
    "tibetan_pecha_bamboo": VirtualScribe(
        name="tibetan_pecha_bamboo",
        nib_type="broad_quill",
        nib_width_em=0.066,
        nib_angle_deg=60.0,  # steep bamboo pen for thick Tibetan head-strokes & tapering tails!
        nib_aspect=0.25,
        slant_deg=0.5,
        baseline_drift_em=0.016,
        spatial_drift=0.014,
        stroke_slip=0.009,
        overshoot=0.016,
        hurry=0.16,
        preserve_source_radii=0.42,
        ink_pooling=0.20,
        ink_depletion=0.16,
        pen_lift_prob=0.08,
    ),
    "ethiopic_geez_reed": VirtualScribe(
        name="ethiopic_geez_reed",
        nib_type="broad_quill",
        nib_width_em=0.072,
        nib_angle_deg=34.0,
        nib_aspect=0.28,
        slant_deg=2.0,
        baseline_drift_em=0.022,
        spatial_drift=0.016,
        stroke_slip=0.012,
        overshoot=0.020,
        hurry=0.20,
        preserve_source_radii=0.36,
        ink_pooling=0.20,
        ink_depletion=0.18,
        pen_lift_prob=0.09,
    ),
    "armenian_bolorgir_quill": VirtualScribe(
        name="armenian_bolorgir_quill",
        nib_type="broad_quill",
        nib_width_em=0.064,
        nib_angle_deg=35.0,
        nib_aspect=0.28,
        slant_deg=9.0,
        baseline_drift_em=0.024,
        spatial_drift=0.018,
        stroke_slip=0.012,
        overshoot=0.024,
        hurry=0.26,
        preserve_source_radii=0.32,
        ink_depletion=0.20,
        pen_lift_prob=0.11,
    ),
    "georgian_mkhedruli_quill": VirtualScribe(
        name="georgian_mkhedruli_quill",
        nib_type="pointed_quill",
        nib_width_em=0.062,
        nib_angle_deg=30.0,
        nib_aspect=0.36,
        slant_deg=7.0,
        baseline_drift_em=0.024,
        spatial_drift=0.018,
        stroke_slip=0.012,
        overshoot=0.026,
        hurry=0.28,
        preserve_source_radii=0.30,
        ink_depletion=0.20,
        pen_lift_prob=0.12,
    ),
    "cyrillic_ustav_quill": VirtualScribe(
        name="cyrillic_ustav_quill",
        nib_type="broad_quill",
        nib_width_em=0.072,
        nib_angle_deg=38.0,
        nib_aspect=0.26,
        slant_deg=3.5,
        baseline_drift_em=0.020,
        spatial_drift=0.016,
        stroke_slip=0.012,
        overshoot=0.024,
        hurry=0.20,
        preserve_source_radii=0.32,
        ink_depletion=0.18,
        pen_lift_prob=0.10,
    ),
}

# Process-local cache of Windows in-memory GDI font handles for native OpenType GSUB/GPOS shaping
_WIN_GDI_MEM_FONTS: dict[str, tuple[int, str]] = {}


def _render_word_mask_windows_gdi(
    word: str,
    font_path: Path,
    render_px: int = 128,
    *,
    rtl: bool = False,
) -> tuple[np.ndarray, float, float] | None:
    """Render a complex OpenType GSUB/GPOS shaped word natively via Windows GDI Uniscribe (in-memory)."""
    import sys

    if sys.platform != "win32":
        return None
    try:
        import ctypes

        gdi32 = ctypes.windll.gdi32
        user32 = ctypes.windll.user32

        key = str(font_path.resolve())
        if key not in _WIN_GDI_MEM_FONTS:
            fam = ImageFont.truetype(str(font_path), 36).getname()[0]
            gdi32.AddFontMemResourceEx.restype = ctypes.c_void_p
            gdi32.AddFontMemResourceEx.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            raw = font_path.read_bytes()
            cnt = ctypes.c_uint32(0)
            h_mem = gdi32.AddFontMemResourceEx(raw, len(raw), 0, ctypes.byref(cnt))
            _WIN_GDI_MEM_FONTS[key] = (int(h_mem or 0), fam)
        _h_mem, family_name = _WIN_GDI_MEM_FONTS[key]

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", ctypes.c_uint32),
                ("biWidth", ctypes.c_int32),
                ("biHeight", ctypes.c_int32),
                ("biPlanes", ctypes.c_uint16),
                ("biBitCount", ctypes.c_uint16),
                ("biCompression", ctypes.c_uint32),
                ("biSizeImage", ctypes.c_uint32),
                ("biXPelsPerMeter", ctypes.c_int32),
                ("biYPelsPerMeter", ctypes.c_int32),
                ("biClrUsed", ctypes.c_uint32),
                ("biClrImportant", ctypes.c_uint32),
            ]

        class RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_int32),
                ("top", ctypes.c_int32),
                ("right", ctypes.c_int32),
                ("bottom", ctypes.c_int32),
            ]

        class TEXTMETRICW(ctypes.Structure):
            _fields_ = [
                ("tmHeight", ctypes.c_int32),
                ("tmAscent", ctypes.c_int32),
                ("tmDescent", ctypes.c_int32),
                ("tmInternalLeading", ctypes.c_int32),
                ("tmExternalLeading", ctypes.c_int32),
                ("tmAveCharWidth", ctypes.c_int32),
                ("tmMaxCharWidth", ctypes.c_int32),
                ("tmWeight", ctypes.c_int32),
                ("tmOverhang", ctypes.c_int32),
                ("tmDigitizedAspectX", ctypes.c_int32),
                ("tmDigitizedAspectY", ctypes.c_int32),
                ("tmFirstChar", ctypes.c_uint16),
                ("tmLastChar", ctypes.c_uint16),
                ("tmDefaultChar", ctypes.c_uint16),
                ("tmBreakChar", ctypes.c_uint16),
                ("tmItalic", ctypes.c_ubyte),
                ("tmUnderlined", ctypes.c_ubyte),
                ("tmStruckOut", ctypes.c_ubyte),
                ("tmPitchAndFamily", ctypes.c_ubyte),
                ("tmCharSet", ctypes.c_ubyte),
            ]

        hdc = gdi32.CreateCompatibleDC(0)
        if not hdc:
            return None
        # Create font with negative height = exact character height in pixels
        hfont = gdi32.CreateFontW(
            -int(render_px), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 4, 0, family_name
        )
        old_font = gdi32.SelectObject(hdc, hfont)
        tm = TEXTMETRICW()
        gdi32.GetTextMetricsW(hdc, ctypes.byref(tm))

        # Measure shaped word width using DrawTextW DT_CALCRECT | DT_SINGLELINE | DT_NOPREFIX
        flags_base = 0x00000020 | 0x00000800 | (0x00020000 if rtl else 0)
        rc = RECT(0, 0, 0, 0)
        user32.DrawTextW(hdc, word, -1, ctypes.byref(rc), flags_base | 0x00000400)
        tw = max(32, int(rc.right - rc.left))
        th = max(int(render_px), int(rc.bottom - rc.top), int(tm.tmHeight))
        pad = max(24, int(round(render_px * 0.35)))
        cw = tw + 2 * pad
        ch = th + 2 * pad

        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth = cw
        bmi.biHeight = -ch  # top-down DIB
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0

        bits = ctypes.c_void_p()
        hbmp = gdi32.CreateDIBSection(hdc, ctypes.byref(bmi), 0, ctypes.byref(bits), 0, 0)
        if not hbmp:
            gdi32.SelectObject(hdc, old_font)
            gdi32.DeleteObject(hfont)
            gdi32.DeleteDC(hdc)
            return None

        old_bmp = gdi32.SelectObject(hdc, hbmp)
        # Black background, bright white text -> exact alpha mask!
        gdi32.SetBkColor(hdc, 0x000000)
        gdi32.SetBkMode(hdc, 1)  # TRANSPARENT
        gdi32.SetTextColor(hdc, 0xFFFFFF)
        buf_size = cw * ch * 4
        ctypes.memset(bits, 0, buf_size)

        draw_rc = RECT(pad, pad, cw - pad, ch - pad)
        user32.DrawTextW(hdc, word, -1, ctypes.byref(draw_rc), flags_base)

        raw_img = np.ctypeslib.as_array((ctypes.c_ubyte * buf_size).from_address(bits.value)).reshape(ch, cw, 4)
        mask = raw_img[:, :, 0].copy()

        gdi32.SelectObject(hdc, old_bmp)
        gdi32.DeleteObject(hbmp)
        gdi32.SelectObject(hdc, old_font)
        gdi32.DeleteObject(hfont)
        gdi32.DeleteDC(hdc)

        if int(mask.max()) < 30:
            return None
        # Negative height in CreateFontW requests exact em-height = render_px (avoid shrinking
        # Arabic/Nastaliq/Tibetan fonts whose tmHeight includes huge diacritic/line-spacing leading!)
        em_px = float(max(32, render_px))
        baseline_px = float(pad + max(tm.tmAscent, int(render_px * 0.75)))
        return mask, em_px, baseline_px
    except Exception:
        return None


def extract_shaped_word_strokes(
    word: str,
    font_path: Path | str,
    *,
    render_px: int = 120,
    rtl: bool = False,
    spur_radius_factor: float = 1.50,
) -> GlyphStrokes | None:
    """Convert an entire OpenType-shaped word (Arabic, Syriac, Devanagari, Tibetan, Hebrew, etc.) into 1D strokes.

    Uses Windows in-memory GDI/Uniscribe shaping when available so OpenType `GSUB`/`GPOS` ligatures,
    contextual Arabic/Syriac joining, Devanagari conjuncts + Shirorekha, and Tibetan stacked clusters
    are shaped accurately before skeletonization; falls back cleanly to pure-Python Arabic shaping +
    Pillow FreeType on non-Windows platforms.
    """
    fp = Path(font_path)
    res = _render_word_mask_windows_gdi(word, fp, render_px=render_px, rtl=rtl)
    if res is not None:
        mask_u8, em_px, baseline_px = res
    else:
        # Cross-platform fallback via PIL (+ pure-Python Arabic Presentation Forms-B shaper!)
        font = ImageFont.truetype(str(fp), int(render_px))
        ascent, descent = font.getmetrics()
        em_px = float(max(32, ascent + descent))
        shaped = shape_arabic_presentation_forms(word) if any(0x0600 <= ord(c) <= 0x06FF for c in word) else word
        vis = shaped[::-1] if rtl else shaped
        probe = ImageDraw.Draw(Image.new("L", (16, 16), 0))
        tw = max(32, int(math.ceil(probe.textlength(vis, font=font))))
        pad = int(round(em_px * 0.35))
        im = Image.new("L", (tw + 2 * pad, int(math.ceil(em_px)) + 2 * pad), 0)
        ImageDraw.Draw(im).text((pad, pad), vis, font=font, fill=255)
        mask_u8 = np.asarray(im, dtype=np.uint8)
        baseline_px = float(pad + ascent)

    binary = (mask_u8 > 110).astype(np.uint8)
    ys, xs = np.where(binary > 0)
    if len(xs) < 8:
        return None

    canon_baseline_y = 0.76
    x_org = float(xs.min())
    y_org = baseline_px - canon_baseline_y * em_px
    ink_w = float(xs.max() - xs.min() + 1)

    strokes = skeleton_to_strokes(
        binary,
        em_px=em_px,
        x_origin=x_org,
        y_origin=y_org,
        spur_radius_factor=spur_radius_factor,
        simplify_eps_px=max(1.05, em_px * 0.010),
    )
    if not strokes:
        return None

    return GlyphStrokes(
        char=word,
        strokes=strokes,
        advance=max(0.22, ink_w / em_px + 0.06),
        baseline_y=canon_baseline_y,
        source=f"shaped_word:{fp.stem}",
        variant_id="shaped_v1",
    )


def render_multiscript_stroke_line(
    text: str,
    font_path: Path | str,
    scribe: VirtualScribe,
    em_px: int,
    rng: np.random.Generator,
    *,
    rtl: bool = False,
    render_px: int = 120,
    supersample: int = 2,
    word_cache: dict[tuple[str, str], GlyphStrokes | None] | None = None,
) -> tuple[np.ndarray, int]:
    """Render any multi-script line (Arabic, Syriac, Hebrew, Devanagari, Tibetan, Greek, Coptic, etc.) via Virtual Quill.

    Extracts OpenType-shaped word strokes, orders words RTL or LTR cleanly, applies the scribe's
    `ScribeIdentity` anatomy + per-word kinematics, sweeps the script-authentic nib (`qalam`,
    `kulmus`, `bamboo`, `broad_quill`, `pointed_quill`), and applies cyclic ink depletion & pen lifts.
    """
    ss = max(1, int(supersample))
    em_ss = float(max(24, int(em_px))) * ss
    fp = Path(font_path)
    cache = word_cache if word_cache is not None else {}

    words = [w for w in text.strip().split(" ") if w]
    if not words:
        return np.zeros((max(36, int(em_px)), 80), dtype=np.uint8), int(round(em_px * 0.72))
    ordered_words = list(reversed(words)) if rtl else words

    resolved: list[GlyphStrokes] = []
    for w in ordered_words:
        ck = (str(fp), w)
        if ck not in cache:
            cache[ck] = extract_shaped_word_strokes(w, fp, render_px=render_px, rtl=rtl)
        gw = cache[ck]
        if gw is not None:
            # Perturb each word with slightly damped stroke_slip so shaped conjuncts/PAWs stay cleanly joined!
            word_scribe = scribe.copy(
                stroke_slip=min(scribe.stroke_slip, 0.011),
                overshoot=min(scribe.overshoot, 0.022),
            )
            resolved.append(perturb_glyph_strokes(gw, word_scribe, rng, apply_slant=True))

    if not resolved:
        return np.zeros((max(36, int(em_px)), 80), dtype=np.uint8), int(round(em_px * 0.72))

    n_w = len(resolved)
    raw_wave = rng.normal(0.0, scribe.baseline_drift_em * 0.65, size=max(4, n_w)).astype(np.float32)
    base_wave = _gaussian_smooth_1d(raw_wave, sigma=max(1.2, n_w / 5.0), preserve_endpoints=False)[:n_w]
    slope = float(rng.normal(0.0, 0.010))
    base_wave += np.linspace(-slope, slope, n_w, dtype=np.float32)

    placements: list[tuple[GlyphStrokes, float, float]] = []
    cur_x = 0.25
    x_max = 0.5
    y_min = 0.0
    y_max = 1.0
    for idx, gw in enumerate(resolved):
        dy_b = float(base_wave[idx])
        placements.append((gw, cur_x, dy_b))
        for st in gw.strokes:
            if len(st.points) > 0:
                x_max = max(x_max, cur_x + float(st.points[:, 0].max()))
                y_min = min(y_min, dy_b + float(st.points[:, 1].min()))
                y_max = max(y_max, dy_b + float(st.points[:, 1].max()))
        gap_em = _sample_word_gap_em(0.34, scribe.identity, rng, min_gap_em=0.04) if idx + 1 < len(resolved) else 0.0
        cur_x += max(0.18, gw.advance + gap_em)
        x_max = max(x_max, cur_x)

    pad_x = 0.28
    pad_y = max(0.22, scribe.nib_width_em * 2.2)
    x_org = -pad_x
    y_org = y_min - pad_y
    w_ss = max(64, int(math.ceil((x_max + pad_x - x_org) * em_ss)))
    h_ss = max(44, int(math.ceil((y_max + pad_y - y_org) * em_ss)))
    canvas = np.zeros((h_ss, w_ss), dtype=np.float32)

    dip_phase = int(rng.integers(0, max(2, scribe.dip_cycle_chars)))
    cycle_len = max(6, int(scribe.dip_cycle_chars))
    step_ctr = 0
    for gw, gx, dy_b in placements:
        # Step ink depletion across words (weighted by character count in word!)
        frac = ((step_ctr + dip_phase) % cycle_len) / float(cycle_len)
        ink_level = 1.0 - scribe.ink_depletion * (frac ** 1.15)
        step_ctr += max(2, len(gw.char))
        for st in gw.strokes:
            pts_px = np.empty_like(st.points, dtype=np.float32)
            pts_px[:, 0] = (gx + st.points[:, 0] - x_org) * em_ss
            pts_px[:, 1] = (dy_b + st.points[:, 1] - y_org) * em_ss
            _draw_nib_stroke_on_canvas(
                canvas,
                pts_px,
                scribe,
                em_ss,
                role=st.role,
                is_dot=st.is_dot,
                pressure=st.pressure,
                source_radii=st.source_radii,
                ink_level=ink_level,
                rng=rng,
            )

    if scribe.edge_roughness > 0.01:
        grain = rng.normal(1.0, scribe.edge_roughness, size=(max(4, h_ss // 2), max(4, w_ss // 2))).astype(np.float32)
        grain = cv2.resize(grain, (w_ss, h_ss), interpolation=cv2.INTER_LINEAR)
        edge_zone = (canvas > 0.05) & (canvas < 0.85)
        canvas[edge_zone] = np.clip(canvas[edge_zone] * grain[edge_zone], 0.0, 1.0)

    if ss > 1:
        canvas = cv2.resize(canvas, (max(24, int(round(w_ss / ss))), max(20, int(round(h_ss / ss)))), interpolation=cv2.INTER_AREA)

    mask = np.clip(np.round(canvas * 248.0), 0, 255).astype(np.uint8)
    baseline_px = int(round((0.76 - y_org) * (em_ss / ss)))
    ys, xs = np.where(mask > 10)
    if len(xs) < 6:
        return mask, max(8, baseline_px)
    x0 = max(0, int(xs.min()) - 14)
    x1 = min(mask.shape[1], int(xs.max()) + 16)
    y0 = max(0, int(ys.min()) - 8)
    y1 = min(mask.shape[0], int(ys.max()) + 10)
    return mask[y0:y1, x0:x1], max(8, baseline_px - y0)
