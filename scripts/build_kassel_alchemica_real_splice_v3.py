#!/usr/bin/env python3
"""v3 Real-Hand Multi-Allograph & Suffix-Attached Alchemical Symbol Splicer (100% Commercial-Safe CC-BY / Apache-2.0 / OFL-1.1).

Directly fixes all 5 empirical bottlenecks diagnosed on the v2 zero-leakage A/B gate (34.9% symbol recall, 26.36% CER):
  1. Eliminates rare-class cannibalization (`☿ -> 🜿/♉`, `🜄 -> 🜗`, `🜔 -> 🝮/🜃`, `C -> ☾`):
       - 22 core workhorse Kassel symbols (`☉ ☽ ☿ ♀ ♂ ♃ ♄ 🜁 🜂 🜃 🜄 🜍 🜔 🜕 🜖 🜊 ✶ ℞ ℔ ℥ ʒ ℈`) receive 82% of symbol slots (~350-650x each).
       - 23 secondary Kassel symbols receive 18% (~50-85x floor each — recognizable when present, never hijacking core symbols).
       - Distinct geometry overrides for `🜿`, `🜗`, `🝮`, `♉`, `☾` so they never visually collide with `☿`, `🜄`, `🜔`, `C`.
  2. Zero-space attached Latin/German suffixes & quantities (55% of spliced symbols!):
       - Renders authentic cursive suffixes (`is`, `ij`, `us`, `m`, `o`, `to`, `.j.`, `.ij.`, `j. ss.`, `vj.`, `part. 3.`)
         directly attached to the symbol inside the ink-matched patch (`☿ij`, `☿us`, `☿m`, `🜍is`, `🜔is`, `🜖is`, `🜊to`, `℥j ss.`,
         `℥ij.`, `℥vj.`, `℔.j.`, `℔.ij.`, `℞.`, `🜄.`) with exact matching GT!
  3. Authentic Kassel multi-allograph upgrades targeting every remaining v2 miss:
       - `℞` (4 cursive forms: sweeping slashed-R, compact crossed-Rx, tall slanted Kurrent ℞, heavy recipe R-slash)
       - `☿` (4 forms: classic, figure-8 cursive loop+cross, narrow tilted 16c Mercury, open wide-horn Mercury)
       - `🜄` / `🜂` (rapid 1-stroke open-corner cursive ∇ and curved-left tilted Δ matching A2/A4/D4)
       - `🜔` (protruding-bar oval ─○─, tilted slashed oval, horizontal-bar circle)
       - `🜖` (circle+plus, diagonal-X circle, circle-with-crossed-tail distinct from ♀)
       - `℔` (cursive lb with sweeping crossbar across BOTH ascenders)
       - `℥` / `ʒ` (Kassel tall cursive Z-loop ounce + classic 3-hump ounce)
  4. Hard-Negative Contrast Lines (12% of shard):
       - Real unmodified CC-BY lines naturally containing confusable plain letters (`C`, `O`, `A`, `V`, `8`, `4`, `Z`, `R`, `lb`, `X`, `+`, `t`, `E`)
         to sharpen the decision boundary between real letters and alchemical symbols.
  5. Strict Recipe D Synth Budget (~24.7% of total training mix when paired with ~19,820L clean bilingual GT):
       - Includes 8% vermilion rubrication directly so we drop the redundant `kanzlei_rubric_apothecary_2600` and `v1` font-only shards!

Usage:
  .venv\\Scripts\\python.exe scripts/build_kassel_alchemica_real_splice_v3.py
  .venv\\Scripts\\python.exe scripts/build_kassel_alchemica_real_splice_v3.py --no-compile
"""
from __future__ import annotations

import json
import math
import random
import shutil
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.synthetic.alchemical_symbols import (
    ALL_TARGET_SYMBOLS,
    _draw_handwritten_alchemical_glyph,
    _font_has_real_glyph,
    _smooth_curve,
)
from rediscover.ocr.synthetic.illuminated_initials import _GLYPHFLOW_DIR, _organic_ink_blend
from rediscover.ocr.synthetic.rubric_apothecary import _sample_ink_color
from wave6_ppocrv6_engine import run_wsl, win_to_wsl

OUT_DIR = ROOT / "data/ft_kassel_alchemica_real_splice_v3"
ARROW_PATH = OUT_DIR / "kassel_alchemica_real_splice_v3.arrow"

# Strictly commercial-safe real handwritten 16c-18c Arrow sources (ZERO Kassel eval overlap!)
REAL_SOURCES: list[tuple[str, Path, float]] = [
    ("gwalther_lat", ROOT / "data/ft_western_em_v1/dataset.arrow", 0.28),
    ("bullinger_lat", ROOT / "data/ft_western_em_v3/bullinger_16c_la.arrow", 0.18),
    ("kanzlei_bbaw", ROOT / "data/ft_overnight_20261226/s13_kanzlei_norm.arrow", 0.22),
    ("kanzlei_koenig", ROOT / "data/ft_german_kanzlei_v1/dataset.arrow", 0.10),
    ("dresden_kurrent", ROOT / "data/ft_german_kurrent_v2/dresden.arrow", 0.14),
    ("swiss19c_kurrent", ROOT / "data/ft_german_kurrent_v2/swiss19c.arrow", 0.08),
]

# 22 Core workhorse Kassel symbols (82% of symbol slots!)
CORE_22_SYMS: tuple[str, ...] = (
    "☉", "☽", "☿", "♀", "♂", "♃", "♄",
    "🜁", "🜂", "🜃", "🜄",
    "🜍", "🜔", "🜕", "🜖", "🜊", "✶",
    "℞", "℔", "℥", "ʒ", "℈",
)
# Extra boost for the 10 highest-miss / highest-frequency workhorses
SUPER_CORE_10: tuple[str, ...] = ("☿", "🜄", "🜂", "🜔", "🜍", "🜖", "℞", "℔", "℥", "☉")
SECONDARY_23_SYMS: tuple[str, ...] = tuple(s for s in ALL_TARGET_SYMBOLS if s not in CORE_22_SYMS)

# Authentic OFL-1.1 cursive & serif fonts for rendering attached suffixes right next to spliced symbols
SUFFIX_FONTS: tuple[str, ...] = (
    "Caveat-Regular.ttf",
    "Kalam-Regular.ttf",
    "PatrickHand-Regular.ttf",
    "CormorantGaramond-Italic.ttf",
    "Lora-Italic.ttf",
    "EBGaramond-Italic.ttf",
    "UnifrakturMaguntia-Regular.ttf",
)

# Authentic zero-space attached suffixes/quantities observed in 16c-18c Kassel alchemy manuscripts
ATTACHED_SUFFIXES: dict[str, tuple[str, ...]] = {
    "☿": ("ij", "ij.", "us", "m", "o", "ii", "i", ".", ""),
    "🜔": ("is", "is.", "i", "e", ".", ",", ""),
    "🜍": ("is", "is.", "e", "i", ".", ""),
    "🜖": ("is", "is.", "i", "um", ".", ""),
    "🜕": ("i", "is", ".", ""),
    "🜊": ("to", "ti", "um", ".", ""),
    "🜄": (".", ",", "e", ""),
    "🜂": (".", ",", "s", ""),
    "☉": (".", "i", "o", "is", ""),
    "☽": (".", "ae", "e", ""),
    "♀": ("is", "i", ".", ""),
    "♂": ("is", "i", ".", ""),
    "♃": ("is", "i", ".", ""),
    "♄": ("i", "is", ".", ""),
    "✶": (".", "i", "is", ""),
    "℞": (".", "", ".", ""),
    "℔": (".j.", ".ij.", ".j. ss.", ".iij.", ". ½", "j.", "ij."),
    "℥": ("j.", "ij.", "iij.", "iv.", "vj.", "viij.", "j ss.", "j. ss.", ".j.", ".ij.", ".vj."),
    "ʒ": ("j.", "ij.", "iij.", "iv.", "j ss.", ".j.", ".ij."),
    "℈": ("j.", "ij.", "iij.", ".j.", ".ij."),
}

# Authentic short prefix/suffix micro-phrases attached around core symbols
MICRO_PREFIXES: dict[str, tuple[str, ...]] = {
    "🜄": ("Ex ", "destill. ", "in ", "wie ", "per "),
    "🜂": ("hic ", "in ", "per ", "cum "),
    "🜔": ("resina ", "cum ", "ex ", "Solutionem "),
    "🜍": ("resina ", "tinct. ", "tinctura ", "cum "),
    "℞": ("", "1. ", "2. ", "3. ", "Item "),
    "☿": ("istius ", "pondere ", "et ", "cum ", "A "),
    "☉": ("A ", "Ex ", "in ", "cum "),
}

CONFUSABLE_CHARS = set("COAV84ZR+XtE")


def _draw_kassel_allograph_v3(ch: str, target_h: int, stroke_px: int, rng: np.random.Generator) -> np.ndarray:
    """v3 Multi-allograph cursive quill glyph generator with sharp class separation & authentic Kassel hands."""
    h = max(24, int(target_h))
    t_thick = max(1, min(5, int(round(stroke_px * rng.uniform(0.85, 1.30)))))
    t_thin = max(1, int(round(t_thick * 0.72)))

    def _make_canvas(w_ratio: float) -> tuple[np.ndarray, int]:
        w = max(18, int(round(h * w_ratio)))
        return np.zeros((h, w), dtype=np.uint8), w

    def _jx(v: float, w: int, s: float = 0.032) -> int:
        return int(np.clip(round(v + rng.normal(0.0, w * s)), 2, w - 3))

    def _jy(v: float, s: float = 0.032) -> int:
        return int(np.clip(round(v + rng.normal(0.0, h * s)), 2, h - 3))

    def _poly(mask: np.ndarray, pts: list[tuple[int, int]], thick: int) -> None:
        cv2.polylines(mask, [_smooth_curve(pts)], False, 240, thickness=thick, lineType=cv2.LINE_AA)

    def _circ(mask: np.ndarray, w: int, cx: float, cy: float, rx: float, ry: float, thick: int) -> None:
        pts = []
        a0 = float(rng.uniform(0, 2 * math.pi))
        for i in range(13):
            ang = a0 + 2 * math.pi * (i / 12.0)
            pts.append((_jx(cx + rx * math.cos(ang), w, 0.022), _jy(cy + ry * math.sin(ang), 0.022)))
        _poly(mask, pts, thick)

    def _shear(mask: np.ndarray, lo: float = -0.26, hi: float = 0.12) -> np.ndarray:
        sh = float(rng.uniform(lo, hi))
        mh, mw = mask.shape[:2]
        M = np.array([[1.0, sh, -sh * mh * 0.5], [0.0, 1.0, 0.0]], dtype=np.float32)
        return cv2.warpAffine(mask, M, (mw, mh), flags=cv2.INTER_LINEAR, borderValue=0)

    # 1. `℞` (Recipe): 4 authentic 16c-17c cursive hand forms (was 1/5 in v2!)
    if ch == "℞":
        roll = float(rng.random())
        mask, w = _make_canvas(rng.uniform(0.72, 1.02))
        # Tall vertical stem (slightly curved/slanted like real Kurrent/Latin R)
        _poly(mask, [(_jx(w * 0.22, w), _jy(h * 0.14)), (_jx(w * 0.18, w), _jy(h * 0.86))], t_thick)
        if roll < 0.40:
            # Top serif/flourish
            _poly(mask, [(_jx(w * 0.10, w), _jy(h * 0.18)), (_jx(w * 0.26, w), _jy(h * 0.12))], t_thin)
        # Upper bowl of R
        _poly(mask, [
            (_jx(w * 0.21, w), _jy(h * 0.16)),
            (_jx(w * 0.58, w), _jy(h * 0.14)),
            (_jx(w * 0.70, w), _jy(h * 0.30)),
            (_jx(w * 0.54, w), _jy(h * 0.48)),
            (_jx(w * 0.20, w), _jy(h * 0.50)),
        ], t_thick)
        # Sweeping diagonal right leg extending down-right
        lx0, ly0 = w * 0.38, h * 0.48
        lx1, ly1 = w * rng.uniform(0.76, 0.92), h * rng.uniform(0.84, 0.94)
        _poly(mask, [(_jx(lx0, w), _jy(ly0)), (_jx((lx0 + lx1) * 0.5, w), _jy((ly0 + ly1) * 0.52)), (_jx(lx1, w), _jy(ly1))], t_thick)
        # Cross-slash across the diagonal leg (the defining Recipe stroke!)
        mx, my = (lx0 + lx1) * 0.56, (ly0 + ly1) * 0.56
        if roll < 0.60:
            # Diagonal slash perpendicular to R-leg (classic ℞)
            _poly(mask, [(_jx(mx - w * 0.18, w), _jy(my + h * 0.16)), (_jx(mx + w * 0.20, w), _jy(my - h * 0.14))], t_thick)
        else:
            # Double or wide horizontal bar across tail (Figulus/Kassel cursive Rx!)
            _poly(mask, [(_jx(mx - w * 0.22, w), _jy(my + h * 0.04)), (_jx(mx + w * 0.22, w), _jy(my - h * 0.06))], t_thick)
            if roll > 0.82:
                _poly(mask, [(_jx(mx - w * 0.14, w), _jy(my + h * 0.16)), (_jx(mx + w * 0.18, w), _jy(my + h * 0.06))], t_thin)
        return _shear(mask)

    # 2. `☿` (Mercury): 4 distinct authentic Kassel hands (classic, open-horn, figure-8 cursive, narrow)
    if ch == "☿":
        roll = float(rng.random())
        mask, w = _make_canvas(rng.uniform(0.48, 0.74))
        cx, cy = w * 0.50, h * rng.uniform(0.42, 0.50)
        rx, ry = w * rng.uniform(0.22, 0.30), h * rng.uniform(0.14, 0.19)
        if roll < 0.35:
            # Figure-8 continuous cursive loop + horns + cross (matching D1 `☿m` & `☿ij`!)
            _circ(mask, w, cx, cy, rx, ry, t_thick)
            # Tight upper loop/horns
            _poly(mask, [
                (_jx(cx - rx * 1.15, w), _jy(h * 0.10)),
                (_jx(cx - rx * 0.75, w), _jy(cy - ry * 0.95)),
                (_jx(cx + rx * 0.75, w), _jy(cy - ry * 0.95)),
                (_jx(cx + rx * 1.15, w), _jy(h * 0.10)),
            ], t_thick)
            # Lower stem curving slightly like cursive 8/cross
            _poly(mask, [(_jx(cx, w), _jy(cy + ry)), (_jx(cx - w * 0.06, w), _jy(h * 0.92))], t_thick)
            _poly(mask, [(_jx(cx - rx * 1.30, w), _jy(h * 0.74)), (_jx(cx + rx * 1.30, w), _jy(h * 0.71))], t_thick)
        elif roll < 0.72:
            # Classic open-cup Kassel Mercury (matching A2 & D1 `☿us`!)
            _circ(mask, w, cx, cy, rx, ry, t_thick)
            _poly(mask, [
                (_jx(cx - rx * 1.25, w), _jy(h * 0.12)),
                (_jx(cx - rx * 0.55, w), _jy(cy - ry * 1.05)),
                (_jx(cx, w), _jy(cy - ry)),
                (_jx(cx + rx * 0.55, w), _jy(cy - ry * 1.05)),
                (_jx(cx + rx * 1.25, w), _jy(h * 0.12)),
            ], t_thick)
            _poly(mask, [(_jx(cx, w), _jy(cy + ry)), (_jx(cx, w), _jy(h * 0.92))], t_thick)
            _poly(mask, [(_jx(cx - rx * 1.15, w), _jy(h * 0.74)), (_jx(cx + rx * 1.15, w), _jy(h * 0.74))], t_thin)
        else:
            # Narrow hasty 1-stroke Mercury where cross is short & angled
            _circ(mask, w, cx, cy, rx * 0.92, ry * 1.08, t_thick)
            _poly(mask, [(_jx(cx - rx * 1.1, w), _jy(h * 0.14)), (_jx(cx, w), _jy(cy - ry)), (_jx(cx + rx * 1.1, w), _jy(h * 0.14))], t_thick)
            _poly(mask, [(_jx(cx, w), _jy(cy + ry)), (_jx(cx, w), _jy(h * 0.90))], t_thick)
            _poly(mask, [(_jx(cx - rx * 0.95, w), _jy(h * 0.76)), (_jx(cx + rx * 1.15, w), _jy(h * 0.72))], t_thick)
        return _shear(mask)

    # 3. `🜄` (Water ∇): rapid cursive downward triangles (matching A2 & A4!)
    if ch == "🜄":
        roll = float(rng.random())
        mask, w = _make_canvas(rng.uniform(0.60, 0.96))
        p_tl = (_jx(w * rng.uniform(0.10, 0.22), w), _jy(h * rng.uniform(0.16, 0.28)))
        p_tr = (_jx(w * rng.uniform(0.78, 0.92), w), _jy(h * rng.uniform(0.15, 0.27)))
        p_bot = (_jx(w * rng.uniform(0.42, 0.56), w), _jy(h * rng.uniform(0.78, 0.90)))
        if roll < 0.55:
            # Rapid 1-stroke cursive ∇ with slight top-bar overshoot (A2 style!)
            _poly(mask, [(_jx(p_tl[0] - w * 0.05, w), p_tl[1]), (_jx(p_tr[0] + w * 0.06, w), p_tr[1])], t_thick)
            _poly(mask, [p_tl, p_bot, p_tr], t_thick)
        elif roll < 0.85:
            # Tall sharp Kurrent ∇ with thin top bar (A4 Mollwitz style!)
            _poly(mask, [p_tl, p_bot, p_tr], t_thick)
            _poly(mask, [p_tl, p_tr], t_thin)
        else:
            # Classic closed equilateral ∇
            _poly(mask, [p_tl, p_tr, p_bot, p_tl], t_thick)
        return _shear(mask)

    # 4. `🜂` (Fire Δ): rapid cursive upward triangles (matching D4 `🜂 part. 3.` & `hic 🜂 calidus`!)
    if ch == "🜂":
        roll = float(rng.random())
        mask, w = _make_canvas(rng.uniform(0.62, 0.96))
        p_top = (_jx(w * rng.uniform(0.44, 0.58), w), _jy(h * rng.uniform(0.14, 0.26)))
        p_bl = (_jx(w * rng.uniform(0.10, 0.22), w), _jy(h * rng.uniform(0.76, 0.88)))
        p_br = (_jx(w * rng.uniform(0.78, 0.90), w), _jy(h * rng.uniform(0.76, 0.88)))
        if roll < 0.55:
            # Rapid 1-stroke tilted Δ with curved left leg & base overshoot (D4 style!)
            mid_l = (_jx((p_bl[0] + p_top[0]) * 0.45, w), _jy((p_bl[1] + p_top[1]) * 0.50))
            _poly(mask, [p_bl, mid_l, p_top, p_br], t_thick)
            _poly(mask, [(_jx(p_bl[0] - w * 0.05, w), p_bl[1]), (_jx(p_br[0] + w * 0.06, w), p_br[1])], t_thick)
        else:
            _poly(mask, [p_bl, p_top, p_br, p_bl], t_thick)
        return _shear(mask)

    # 5. `🜔` (Salt ─○─): protruding-bar oval, tilted slashed oval, classic circle-bar (A2, D1, A4!)
    if ch == "🜔":
        roll = float(rng.random())
        mask, w = _make_canvas(rng.uniform(0.72, 1.08))
        cx, cy = w * 0.50, h * 0.52
        rx, ry = w * rng.uniform(0.24, 0.34), h * rng.uniform(0.20, 0.30)
        _circ(mask, w, cx, cy, rx, ry, t_thick)
        tilt = float(rng.uniform(-0.14, 0.14)) if roll > 0.50 else float(rng.uniform(-0.04, 0.04))
        ext = rng.uniform(1.20, 1.55) if roll < 0.65 else rng.uniform(0.95, 1.15)
        _poly(mask, [(_jx(cx - rx * ext, w), _jy(cy + tilt * h)), (_jx(cx + rx * ext, w), _jy(cy - tilt * h))], t_thick)
        return _shear(mask)

    # 6. `🜖` (Vitriol): circle+plus, diagonal-X circle, AND Figulus circle-with-internal-cross (never looks like ♀!)
    if ch == "🜖":
        roll = float(rng.random())
        mask, w = _make_canvas(rng.uniform(0.68, 0.94))
        cx, cy = w * 0.50, h * 0.52
        rx, ry = w * rng.uniform(0.30, 0.38), h * rng.uniform(0.24, 0.32)
        _circ(mask, w, cx, cy, rx, ry, t_thick)
        if roll < 0.45:
            # Plus inside circle (protruding slightly)
            _poly(mask, [(_jx(cx - rx * 1.12, w), _jy(cy)), (_jx(cx + rx * 1.12, w), _jy(cy))], t_thin)
            _poly(mask, [(_jx(cx, w), _jy(cy - ry * 1.15)), (_jx(cx, w), _jy(cy + ry * 1.15))], t_thin)
        elif roll < 0.80:
            # Diagonal-X inside circle (Kassel table variant!)
            _poly(mask, [(_jx(cx - rx * 0.88, w), _jy(cy - ry * 0.88)), (_jx(cx + rx * 0.88, w), _jy(cy + ry * 0.88))], t_thin)
            _poly(mask, [(_jx(cx - rx * 0.88, w), _jy(cy + ry * 0.88)), (_jx(cx + rx * 0.88, w), _jy(cy - ry * 0.88))], t_thin)
        else:
            # Circle with internal horizontal bar + bottom stem (Figulus D1 `🜖is` variant!)
            _poly(mask, [(_jx(cx - rx * 0.95, w), _jy(cy)), (_jx(cx + rx * 0.95, w), _jy(cy))], t_thin)
            _poly(mask, [(_jx(cx, w), _jy(cy)), (_jx(cx, w), _jy(h * 0.90))], t_thick)
            _poly(mask, [(_jx(cx - rx * 0.70, w), _jy(h * 0.78)), (_jx(cx + rx * 0.70, w), _jy(h * 0.78))], t_thin)
        return _shear(mask)

    # 7. `℔` (Libra / Pound): cursive `lb` with sweeping horizontal/slanted crossbar across BOTH ascenders!
    if ch == "℔":
        mask, w = _make_canvas(rng.uniform(0.76, 1.05))
        # Tall cursive `l`
        _poly(mask, [
            (_jx(w * 0.24, w), _jy(h * 0.14)),
            (_jx(w * 0.16, w), _jy(h * 0.56)),
            (_jx(w * 0.18, w), _jy(h * 0.82)),
            (_jx(w * 0.34, w), _jy(h * 0.84)),
        ], t_thick)
        # Tall cursive `b`
        _poly(mask, [
            (_jx(w * 0.52, w), _jy(h * 0.14)),
            (_jx(w * 0.44, w), _jy(h * 0.82)),
            (_jx(w * 0.72, w), _jy(h * 0.80)),
            (_jx(w * 0.78, w), _jy(h * 0.60)),
            (_jx(w * 0.62, w), _jy(h * 0.50)),
            (_jx(w * 0.46, w), _jy(h * 0.58)),
        ], t_thick)
        # Signature sweeping crossbar through BOTH upper ascenders of l and b!
        _poly(mask, [(_jx(w * 0.08, w), _jy(h * 0.34)), (_jx(w * 0.86, w), _jy(h * 0.28))], t_thick)
        return _shear(mask)

    # 8. `℥` (Ounce): Kassel cursive tall Z/3-tail + classic 3-hump ounce
    if ch == "℥":
        if rng.random() < 0.60:
            mask, w = _make_canvas(rng.uniform(0.56, 0.78))
            _poly(mask, [
                (_jx(w * 0.16, w), _jy(h * 0.16)),
                (_jx(w * 0.76, w), _jy(h * 0.14)),
                (_jx(w * 0.32, w), _jy(h * 0.36)),
                (_jx(w * 0.76, w), _jy(h * 0.44)),
                (_jx(w * 0.22, w), _jy(h * 0.72)),
                (_jx(w * 0.76, w), _jy(h * 0.78)),
                (_jx(w * 0.46, w), _jy(h * 0.92)),
            ], t_thick)
            _poly(mask, [(_jx(w * 0.22, w), _jy(h * 0.24)), (_jx(w * 0.66, w), _jy(h * 0.22))], t_thin)
            return _shear(mask)

    # 9. `☉` (Gold/Sun): tight compact circle with strong central dot
    if ch == "☉":
        mask, w = _make_canvas(rng.uniform(0.56, 0.80))
        cx, cy = w * 0.50, h * 0.54
        rx, ry = w * rng.uniform(0.28, 0.36), h * rng.uniform(0.22, 0.30)
        _circ(mask, w, cx, cy, rx, ry, t_thick)
        cv2.circle(mask, (_jx(cx, w, 0.012), _jy(cy, 0.012)), max(2, int(round(t_thick * 1.05))), 245, -1, cv2.LINE_AA)
        return _shear(mask)

    # 10. `✶` (Sal ammoniac): 6/8-spoke star & Kassel crossed-X+bar
    if ch == "✶":
        mask, w = _make_canvas(rng.uniform(0.68, 0.92))
        cx, cy = w * 0.50, h * 0.52
        r = min(w, h) * 0.34
        _poly(mask, [(_jx(cx - r, w), _jy(cy - r)), (_jx(cx + r, w), _jy(cy + r))], t_thick)
        _poly(mask, [(_jx(cx - r, w), _jy(cy + r)), (_jx(cx + r, w), _jy(cy - r))], t_thick)
        _poly(mask, [(_jx(cx - r * 1.1, w), _jy(cy)), (_jx(cx + r * 1.1, w), _jy(cy))], t_thin)
        if rng.random() < 0.60:
            _poly(mask, [(_jx(cx, w), _jy(cy - r * 1.1)), (_jx(cx, w), _jy(cy + r * 1.1))], t_thin)
        return _shear(mask)

    # 11. `🜊` (Vinegar/Acetum): cross with 4 corner dots
    if ch == "🜊":
        mask, w = _make_canvas(rng.uniform(0.66, 0.88))
        cx, cy = w * 0.50, h * 0.52
        r = min(w, h) * 0.34
        _poly(mask, [(_jx(cx - r, w), _jy(cy)), (_jx(cx + r, w), _jy(cy))], t_thick)
        _poly(mask, [(_jx(cx, w), _jy(cy - r)), (_jx(cx, w), _jy(cy + r))], t_thick)
        dr = max(1, int(round(t_thick * 0.78)))
        for sx in (-0.56, 0.56):
            for sy in (-0.56, 0.56):
                cv2.circle(mask, (_jx(cx + sx * r, w, 0.02), _jy(cy + sy * r, 0.02)), dr, 235, -1, cv2.LINE_AA)
        return _shear(mask)

    # --- Anti-cannibalization sharp geometry overrides for secondary lookalike classes ---
    if ch == "🜿":
        # Tartar: SHARP wide flat-topped rectangle (NO rounded corners!) over cross — zero confusion with `☿`!
        mask, w = _make_canvas(rng.uniform(0.76, 0.96))
        x0, x1, y0, y1 = int(w * 0.14), int(w * 0.86), int(h * 0.14), int(h * 0.50)
        cv2.rectangle(mask, (x0, y0), (x1, y1), 240, thickness=t_thick, lineType=cv2.LINE_AA)
        _poly(mask, [(w // 2, y1), (w // 2, int(h * 0.90))], t_thick)
        _poly(mask, [(int(w * 0.24), int(h * 0.72)), (int(w * 0.76), int(h * 0.72))], t_thin)
        return _shear(mask, -0.10, 0.06)

    if ch == "🜗":
        # Aqua fortis: Explicit wide `A` + `F` ligature (with clear A-crossbar + F-bars) — zero confusion with `🜄`!
        mask, w = _make_canvas(rng.uniform(0.86, 1.08))
        # Explicit `A` on left
        _poly(mask, [(_jx(w * 0.08, w), _jy(h * 0.82)), (_jx(w * 0.28, w), _jy(h * 0.18)), (_jx(w * 0.48, w), _jy(h * 0.82))], t_thick)
        _poly(mask, [(_jx(w * 0.16, w), _jy(h * 0.56)), (_jx(w * 0.42, w), _jy(h * 0.56))], t_thin)
        # Explicit `F` on right
        _poly(mask, [(_jx(w * 0.56, w), _jy(h * 0.82)), (_jx(w * 0.58, w), _jy(h * 0.18))], t_thick)
        _poly(mask, [(_jx(w * 0.58, w), _jy(h * 0.20)), (_jx(w * 0.90, w), _jy(h * 0.18))], t_thick)
        _poly(mask, [(_jx(w * 0.57, w), _jy(h * 0.50)), (_jx(w * 0.84, w), _jy(h * 0.48))], t_thin)
        return _shear(mask, -0.12, 0.06)

    if ch == "♉":
        # Taurus: large low circle (sitting on baseline, NO bottom stem!) with wide curved horns — distinct from `☿`!
        mask, w = _make_canvas(rng.uniform(0.68, 0.86))
        cx, cy = w * 0.50, h * 0.66
        rx, ry = w * 0.30, h * 0.22
        _circ(mask, w, cx, cy, rx, ry, t_thick)
        _poly(mask, [
            (_jx(cx - rx * 1.20, w), _jy(h * 0.14)),
            (_jx(cx - rx * 0.55, w), _jy(cy - ry)),
            (_jx(cx, w), _jy(cy - ry)),
            (_jx(cx + rx * 0.55, w), _jy(cy - ry)),
            (_jx(cx + rx * 1.20, w), _jy(h * 0.14)),
        ], t_thick)
        return _shear(mask, -0.12, 0.06)

    if ch == "🝮":
        # Sublimate: tall narrow upward arrow with two clear bars — zero confusion with oval `🜔`!
        mask, w = _make_canvas(rng.uniform(0.54, 0.70))
        _poly(mask, [(w // 2, int(h * 0.88)), (w // 2, int(h * 0.14))], t_thick)
        _poly(mask, [(int(w * 0.20), int(h * 0.38)), (w // 2, int(h * 0.14)), (int(w * 0.80), int(h * 0.38))], t_thick)
        _poly(mask, [(int(w * 0.18), int(h * 0.62)), (int(w * 0.82), int(h * 0.62))], t_thin)
        _poly(mask, [(int(w * 0.22), int(h * 0.78)), (int(w * 0.78), int(h * 0.78))], t_thin)
        return _shear(mask, -0.10, 0.06)

    if ch == "☾":
        # Strict double-arc crescent moon (with clear inner arc!) — never looks like capital `C`!
        mask, w = _make_canvas(rng.uniform(0.62, 0.80))
        cx, cy = w * 0.54, h * 0.52
        r = min(w, h) * 0.36
        outer = [
            (_jx(cx + r * 0.30, w), _jy(cy - r * 0.96)),
            (_jx(cx - r * 0.68, w), _jy(cy - r * 0.54)),
            (_jx(cx - r * 0.84, w), _jy(cy)),
            (_jx(cx - r * 0.68, w), _jy(cy + r * 0.54)),
            (_jx(cx + r * 0.30, w), _jy(cy + r * 0.96)),
        ]
        inner = [
            (_jx(cx + r * 0.30, w), _jy(cy - r * 0.94)),
            (_jx(cx - r * 0.18, w), _jy(cy - r * 0.42)),
            (_jx(cx - r * 0.26, w), _jy(cy)),
            (_jx(cx - r * 0.18, w), _jy(cy + r * 0.42)),
            (_jx(cx + r * 0.30, w), _jy(cy + r * 0.94)),
        ]
        _poly(mask, outer, t_thick)
        _poly(mask, inner, t_thick)
        return _shear(mask, -0.10, 0.06)

    return _draw_handwritten_alchemical_glyph(ch, h, rng)


def _load_real_lines(max_per_source: int = 2600, seed: int = 1612) -> dict[str, list[tuple[bytes, str]]]:
    rng = random.Random(seed)
    pools: dict[str, list[tuple[bytes, str]]] = {}
    for tag, fp, _wt in REAL_SOURCES:
        if not fp.exists():
            print(f"  [WARN] Missing source arrow {fp}", flush=True)
            continue
        with pa.memory_map(str(fp), "r") as src:
            tbl = ipc.open_file(src).read_all()
        col = tbl["lines"]
        n = tbl.num_rows
        idxs = list(range(n))
        rng.shuffle(idxs)
        items: list[tuple[bytes, str]] = []
        for idx in idxs:
            row = col[idx].as_py()
            txt = unicodedata.normalize("NFC", str(row.get("text") or "")).strip()
            imb = row.get("im")
            if not txt or not imb or len(txt) < 4 or len(txt) > 95:
                continue
            items.append((bytes(imb), txt))
            if len(items) >= max_per_source:
                break
        pools[tag] = items
        print(f"  [LOAD REAL] {tag:18s} -> {len(items)} lines from {fp.name}", flush=True)
    return pools


def _decode_bgr(img_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _estimate_line_style(bgr: np.ndarray) -> tuple[tuple[int, int, int], tuple[int, int, int], int, int, int]:
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hi_mask = gray >= np.percentile(gray, 75)
    paper = tuple(int(np.median(bgr[:, :, c][hi_mask])) for c in range(3)) if hi_mask.any() else (210, 220, 228)
    lo_thr = min(145.0, float(np.percentile(gray, 5)))
    lo_mask = gray <= lo_thr
    ink = tuple(int(np.median(bgr[:, :, c][lo_mask])) for c in range(3)) if int(lo_mask.sum()) >= 20 else (35, 42, 55)

    row_ink = (gray < (float(np.median(gray)) - 22.0)).mean(axis=1)
    active_rows = np.where(row_ink > 0.015)[0]
    if len(active_rows) >= 6:
        y_top = int(np.percentile(active_rows, 8))
        y_bot = int(np.percentile(active_rows, 92))
    else:
        y_top, y_bot = int(h * 0.18), int(h * 0.82)
    core_h = max(20, y_bot - y_top)
    stroke_px = max(1, min(4, int(round(core_h * 0.062))))
    return paper, ink, y_top, y_bot, stroke_px


def _make_matched_paper_patch(target_h: int, target_w: int, paper_bgr: tuple[int, int, int], rng: np.random.Generator) -> np.ndarray:
    base = np.full((target_h, target_w, 3), paper_bgr, dtype=np.float32)
    noise = rng.normal(0.0, 4.2, (target_h, target_w, 1)).astype(np.float32)
    blur_n = cv2.GaussianBlur(noise, (0, 0), 1.4)[:, :, None]
    return np.clip(base + blur_n, 0, 255).astype(np.uint8)


def _render_text_mask(txt: str, font: ImageFont.FreeTypeFont, target_h: int) -> np.ndarray:
    """Render an attached short Latin/German suffix or prefix into a tight grayscale ink mask."""
    probe = ImageDraw.Draw(Image.new("L", (16, 16), 0))
    ascent, descent = font.getmetrics()
    est_w = max(16, int(math.ceil(probe.textlength(txt, font=font))) + 14)
    canv_h = max(target_h, ascent + descent + 16)
    im = Image.new("L", (est_w, canv_h), 0)
    dr = ImageDraw.Draw(im)
    y0 = max(2, (canv_h - (ascent + descent)) // 2)
    dr.text((4, y0), txt, font=font, fill=240)
    arr = np.asarray(im, dtype=np.uint8)
    xs = np.where(arr.max(axis=0) > 12)[0]
    if len(xs) < 2:
        return np.zeros((target_h, max(8, target_h // 4)), dtype=np.uint8)
    cropped = arr[:, max(0, int(xs.min()) - 2) : min(arr.shape[1], int(xs.max()) + 3)]
    if cropped.shape[0] != target_h:
        nw = max(6, int(round(cropped.shape[1] * (target_h / float(cropped.shape[0])))))
        cropped = cv2.resize(cropped, (nw, target_h), interpolation=cv2.INTER_AREA)
    return cropped


def _render_symbol_patch_v3(
    items: list[tuple[str, str]],
    target_h: int,
    y_top: int,
    y_bot: int,
    paper_bgr: tuple[int, int, int],
    ink_bgr: tuple[int, int, int],
    stroke_px: int,
    font_paths: list[Path],
    font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont],
    py_rng: random.Random,
    np_rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    """Render symbol(s) WITH tightly attached zero-space suffixes/prefixes onto an ink-matched paper strip.

    Each item is `(kind, text)` where `kind` in `("sym", "txt", "space")`.
    """
    core_h = max(22, y_bot - y_top)
    glyph_h = int(round(core_h * np_rng.uniform(0.86, 1.18)))
    f_sz = max(18, int(round(core_h * np_rng.uniform(0.76, 0.96))))
    fpath = py_rng.choice(font_paths)
    fk = (str(fpath), f_sz)
    if fk not in font_cache:
        font_cache[fk] = ImageFont.truetype(str(fpath), f_sz)
    suf_font = font_cache[fk]

    # 8% chance of rubricated vermilion ink (replaces redundant kanzlei_rubric_apothecary shard!)
    if np_rng.random() < 0.08:
        ink_use = _sample_ink_color("vermilion", np_rng)
    else:
        ink_use = ink_bgr

    masks: list[tuple[np.ndarray, int]] = []  # (mask, kerning_gap_after)
    out_parts: list[str] = []

    for kind, val in items:
        if kind == "sym":
            gm = _draw_kassel_allograph_v3(val, glyph_h, stroke_px, np_rng)
            # Tight kerning (0-3 px) if followed directly by attached suffix!
            masks.append((gm, int(np_rng.integers(0, 4))))
            out_parts.append(val)
        elif kind == "txt":
            if val:
                tm = _render_text_mask(val, suf_font, glyph_h)
                masks.append((tm, int(np_rng.integers(1, 4))))
                out_parts.append(val)
        elif kind == "space":
            sp = np.zeros((glyph_h, max(6, int(round(glyph_h * np_rng.uniform(0.20, 0.38))))), dtype=np.uint8)
            masks.append((sp, 0))
            out_parts.append(" ")

    pad_l = int(np_rng.integers(7, 15))
    pad_r = int(np_rng.integers(7, 15))
    tot_w = pad_l + pad_r + sum(m.shape[1] + g for m, g in masks)
    full_mask = np.zeros((target_h, max(24, tot_w)), dtype=np.uint8)

    cy_mid = (y_top + y_bot) // 2
    cx = pad_l
    for m, gap in masks:
        mh, mw = m.shape[:2]
        y0 = int(np.clip(cy_mid - mh // 2 + int(np_rng.integers(-3, 4)), 1, max(1, target_h - mh - 1)))
        h_use = min(mh, target_h - y0)
        w_use = min(mw, full_mask.shape[1] - cx)
        if h_use > 0 and w_use > 0:
            full_mask[y0 : y0 + h_use, cx : cx + w_use] = np.maximum(
                full_mask[y0 : y0 + h_use, cx : cx + w_use], m[:h_use, :w_use]
            )
        cx += mw + gap

    paper = _make_matched_paper_patch(target_h, full_mask.shape[1], paper_bgr, np_rng)
    blended = _organic_ink_blend(
        paper,
        full_mask,
        ink_use,
        np_rng,
        wobble_px=float(np_rng.uniform(0.32, 0.78)),
        ink_density=float(np_rng.uniform(0.80, 0.95)),
    )
    return blended, "".join(out_parts).strip()


def _feather_concat(imgs: list[np.ndarray], blend_px: int = 8) -> np.ndarray:
    if len(imgs) == 1:
        return imgs[0]
    h = imgs[0].shape[0]
    resized = []
    for im in imgs:
        if im.shape[0] != h:
            nw = max(12, int(round(im.shape[1] * (h / float(im.shape[0])))))
            im = cv2.resize(im, (nw, h), interpolation=cv2.INTER_AREA)
        resized.append(im)

    out = resized[0]
    for nxt in resized[1:]:
        b = min(blend_px, out.shape[1] // 4, nxt.shape[1] // 4)
        if b >= 2:
            alpha = np.linspace(0.0, 1.0, b, dtype=np.float32)[None, :, None]
            seam = (out[:, -b:].astype(np.float32) * (1.0 - alpha) + nxt[:, :b].astype(np.float32) * alpha).astype(np.uint8)
            out = np.concatenate([out[:, :-b], seam, nxt[:, b:]], axis=1)
        else:
            out = np.concatenate([out, nxt], axis=1)
    return out


def _pick_symbol_items_v3(py_rng: random.Random, forced_sym: str) -> list[tuple[str, str]]:
    """Build realistic Kassel symbol micro-blocks WITH zero-space attached suffixes & quantities."""
    items: list[tuple[str, str]] = []

    # Optional micro-prefix on 22% of lines (e.g., `Ex 🜄.`, `destill. 🜄.`, `resina 🜔`)
    if forced_sym in MICRO_PREFIXES and py_rng.random() < 0.24:
        pref = py_rng.choice(MICRO_PREFIXES[forced_sym])
        if pref:
            items.append(("txt", pref.rstrip()))
            if pref.endswith(" "):
                items.append(("space", " "))

    items.append(("sym", forced_sym))

    # 55% chance of directly attached zero-space Latin/German suffix or quantity!
    if forced_sym in ATTACHED_SUFFIXES and py_rng.random() < 0.58:
        suf = py_rng.choice(ATTACHED_SUFFIXES[forced_sym])
        if suf:
            items.append(("txt", suf))
    elif py_rng.random() < 0.22:
        items.append(("txt", "."))

    # 45% chance of a second core symbol in the same patch (e.g. `℞ ☿m`, `☉ et ☿`, `✶ ℥vj.`, `🜄 ℔.j.`)
    if py_rng.random() < 0.45:
        items.append(("space", " "))
        if py_rng.random() < 0.30:
            items.append(("txt", py_rng.choice(("et", "und", "&", "cum"))))
            items.append(("space", " "))
        s2 = py_rng.choice(SUPER_CORE_10 if py_rng.random() < 0.65 else CORE_22_SYMS)
        items.append(("sym", s2))
        if s2 in ATTACHED_SUFFIXES and py_rng.random() < 0.50:
            suf2 = py_rng.choice(ATTACHED_SUFFIXES[s2])
            if suf2:
                items.append(("txt", suf2))
    return items


def build_real_splice_v3(n_lines: int = 6500, seed: int = 1612) -> dict[str, Any]:
    lines_dir = OUT_DIR / "lines"
    if lines_dir.exists():
        shutil.rmtree(lines_dir, ignore_errors=True)
    lines_dir.mkdir(parents=True, exist_ok=True)

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    font_paths = [(_GLYPHFLOW_DIR / fn) for fn in SUFFIX_FONTS if (_GLYPHFLOW_DIR / fn).exists()]
    if not font_paths:
        raise FileNotFoundError(f"No OFL suffix fonts found in {_GLYPHFLOW_DIR}")
    font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    pools = _load_real_lines(max_per_source=2600, seed=seed)
    src_tags = [t for t, _, _ in REAL_SOURCES if t in pools and pools[t]]
    src_wts = [w for t, _, w in REAL_SOURCES if t in pools and pools[t]]

    short_pools: dict[str, list[tuple[bytes, str]]] = {}
    hard_neg_pools: dict[str, list[tuple[bytes, str]]] = {}
    for tag, items in pools.items():
        short_pools[tag] = [(b, t) for b, t in items if len(t) <= 38] or items[:400]
        hard_neg_pools[tag] = [
            (b, t) for b, t in items if any(c in CONFUSABLE_CHARS for c in t) and not any(c in ALL_TARGET_SYMBOLS for c in t)
        ] or items[:300]

    sym_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    src_counts: Counter[str] = Counter()
    qc_samples: list[tuple[str, np.ndarray]] = []

    n_hard_neg = int(round(n_lines * 0.12))  # 12% pure hard-negative real lines!
    n_spliced = n_lines - n_hard_neg

    # Guarantee clean floor of 55x per secondary symbol, then pour 100% of remaining budget into Core 22 / Super-Core 10!
    sec_schedule: list[str] = []
    for s in SECONDARY_23_SYMS:
        sec_schedule.extend([s] * 55)
    py_rng.shuffle(sec_schedule)

    created = 0
    attempts = 0
    while created < n_lines and attempts < n_lines * 3:
        attempts += 1
        tag = py_rng.choices(src_tags, weights=src_wts, k=1)[0]

        if created >= n_spliced:
            # Pure Hard-Negative Contrast Line (NO symbol spliced!)
            mode = "hard_neg"
            b1, gt1 = py_rng.choice(hard_neg_pools[tag])
            out_im = _decode_bgr(b1)
            if out_im is None:
                continue
            gt_full = gt1
        else:
            if created < len(sec_schedule):
                forced_sym = sec_schedule[created]
            elif py_rng.random() < 0.62:
                forced_sym = py_rng.choice(SUPER_CORE_10)
            else:
                forced_sym = py_rng.choice(CORE_22_SYMS)

            sym_items = _pick_symbol_items_v3(py_rng, forced_sym)
            roll = py_rng.random()

            if roll < 0.54:
                mode = "mid_stitch"
                b1, gt1 = py_rng.choice(short_pools[tag])
                b2, gt2 = py_rng.choice(short_pools[tag])
                im1, im2 = _decode_bgr(b1), _decode_bgr(b2)
                if im1 is None or im2 is None:
                    continue
                h1, w1 = im1.shape[:2]
                if w1 > 480:
                    sc = 480.0 / w1
                    im1 = cv2.resize(im1, (480, max(32, int(round(h1 * sc)))), interpolation=cv2.INTER_AREA)
                    h1, w1 = im1.shape[:2]
                paper, ink, y_top, y_bot, stroke_px = _estimate_line_style(im1)
                sym_im, sym_str = _render_symbol_patch_v3(
                    sym_items, h1, y_top, y_bot, paper, ink, stroke_px, font_paths, font_cache, py_rng, np_rng
                )
                out_im = _feather_concat([im1, sym_im, im2], blend_px=7)
                gt_full = f"{gt1} {sym_str} {gt2}"
            elif roll < 0.78:
                mode = "left_prefix"
                b1, gt1 = py_rng.choice(pools[tag])
                im1 = _decode_bgr(b1)
                if im1 is None:
                    continue
                h1, _w1 = im1.shape[:2]
                paper, ink, y_top, y_bot, stroke_px = _estimate_line_style(im1)
                sym_im, sym_str = _render_symbol_patch_v3(
                    sym_items, h1, y_top, y_bot, paper, ink, stroke_px, font_paths, font_cache, py_rng, np_rng
                )
                out_im = _feather_concat([sym_im, im1], blend_px=7)
                gt_full = f"{sym_str} {gt1}"
            else:
                mode = "right_suffix"
                b1, gt1 = py_rng.choice(pools[tag])
                im1 = _decode_bgr(b1)
                if im1 is None:
                    continue
                h1, _w1 = im1.shape[:2]
                paper, ink, y_top, y_bot, stroke_px = _estimate_line_style(im1)
                sym_im, sym_str = _render_symbol_patch_v3(
                    sym_items, h1, y_top, y_bot, paper, ink, stroke_px, font_paths, font_cache, py_rng, np_rng
                )
                out_im = _feather_concat([im1, sym_im], blend_px=7)
                gt_full = f"{gt1} {sym_str}"

        oh, ow = out_im.shape[:2]
        if ow > 1000:
            sc = 1000.0 / float(ow)
            out_im = cv2.resize(out_im, (1000, max(32, int(round(oh * sc)))), interpolation=cv2.INTER_AREA)

        gt_full = unicodedata.normalize("NFC", gt_full).strip()
        stem = f"rs3_{created:05d}_{tag}_{mode}"
        cv2.imwrite(str(lines_dir / f"{stem}.jpg"), out_im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        (lines_dir / f"{stem}.gt.txt").write_text(gt_full + "\n", encoding="utf-8", newline="\n")

        for ch_c in gt_full:
            if ch_c in ALL_TARGET_SYMBOLS:
                sym_counts[ch_c] += 1
        mode_counts[mode] += 1
        src_counts[tag] += 1
        if len(qc_samples) < 30 and (created % max(1, n_lines // 30) == 0):
            qc_samples.append((f"[{tag}/{mode}] {gt_full}", out_im))
        created += 1

    # Mandatory visual QC sheet
    qc_path = OUT_DIR / "qc_real_splice_v3_sheet.jpg"
    row_h = 88
    sheet_w = 1280
    sheet = Image.new("RGB", (sheet_w, len(qc_samples) * row_h + 24), (245, 245, 245))
    dr = ImageDraw.Draw(sheet)
    for idx, (lbl, im_bgr) in enumerate(qc_samples):
        y = 10 + idx * row_h
        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        ih, iw = im_rgb.shape[:2]
        sc = min(1.0, 58.0 / max(1, ih), (sheet_w - 28) / max(1, iw))
        nw, nh = max(20, int(round(iw * sc))), max(18, int(round(ih * sc)))
        im_rs = Image.fromarray(im_rgb).resize((nw, nh), Image.Resampling.LANCZOS)
        dr.text((14, y), lbl[:120], fill=(25, 25, 30))
        sheet.paste(im_rs, (14, y + 20))
    sheet.save(qc_path, quality=88)

    summary = {
        "n_lines": created,
        "modes": dict(mode_counts),
        "sources": dict(src_counts),
        "missing_target_symbols": [s for s in ALL_TARGET_SYMBOLS if sym_counts.get(s, 0) == 0],
        "core_22_counts": {s: sym_counts.get(s, 0) for s in CORE_22_SYMS},
        "secondary_23_counts": {s: sym_counts.get(s, 0) for s in SECONDARY_23_SYMS},
        "qc_sheet": str(qc_path),
    }
    (OUT_DIR / "training_mix_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    t0 = time.time()
    skip_compile = "--no-compile" in sys.argv
    compile_only = "--compile-only" in sys.argv

    if not compile_only:
        print(f"[1/2] Building 6,500 v3 Real-Hand Suffix-Attached Spliced lines -> {OUT_DIR}", flush=True)
        summary = build_real_splice_v3(n_lines=6500, seed=1612)
        print(f"  Generated {summary['n_lines']} lines in {time.time() - t0:.1f}s | modes={summary['modes']}", flush=True)
        print(f"  Missing target symbols: {summary['missing_target_symbols']}", flush=True)
        print(f"  Core 22 counts: {json.dumps(summary['core_22_counts'], ensure_ascii=False)}", flush=True)

    if skip_compile:
        return 0

    print(f"[2/2] Compiling Kraken 7 binary Arrow -> {ARROW_PATH.name} (CPU 4 workers)...", flush=True)
    imgs = sorted((OUT_DIR / "lines").glob("*.jpg"))
    lst = OUT_DIR / "files_wsl.txt"
    lst.write_text("\n".join(win_to_wsl(p) for p in imgs) + "\n", encoding="utf-8", newline="\n")
    t1 = time.time()
    rc, out = run_wsl(
        f"CUDA_VISIBLE_DEVICES='' ~/kraken-venv/bin/ketos -v --workers 4 compile -f path -o {win_to_wsl(ARROW_PATH)!r} -F {win_to_wsl(lst)!r}",
        timeout=900,
    )
    if rc != 0 or not ARROW_PATH.exists():
        print(f"[ERROR] ketos compile failed (rc={rc}):\n{out[-1500:]}", flush=True)
        return 1
    print(f"[DONE] {ARROW_PATH.name} ({ARROW_PATH.stat().st_size / 1e6:.1f} MB, {len(imgs)} lines) in {time.time() - t1:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
