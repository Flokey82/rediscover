#!/usr/bin/env python3
"""v2 Real-Hand Multi-Allograph Alchemical Symbol Splicer (100% Commercial-Safe CC-BY / Apache-2.0, CPU-Only).

Breaks the synthetic-font vs. real-manuscript domain gap discovered in Phase 1.5 (`32.6%` zero-shot symbol recall)
by splicing ink-matched, stroke-matched, multi-allograph procedural cursive alchemical & apothecary symbols
DIRECTLY into REAL 16c-17c commercial-safe handwritten lines (`BBAW Kanzlei`, `Königsfelden`, `Gwalther 16c Latin`,
`Bullinger 16c Latin`, `Dresden Kurrent`) with 100.0% mathematically exact ground-truth alignment:

  1. Mid-line inline stitch (50%): `[real_short_line_A] + [ink-matched symbol(s)] + [real_short_line_B]`
     -> GT = `f"{gtA} {sym_str} {gtB}"` (exact inline context surrounded on both sides by real 16c-17c ink!)
  2. Left-prefix splice (25%): `[ink-matched symbol(s)] + [real_line]` -> GT = `f"{sym_str} {gt}"`
  3. Right-suffix splice (25%): `[real_line] + [ink-matched symbol(s)]` -> GT = `f"{gt} {sym_str}"`

Includes authentic Kassel cursive multi-allographs targeting every Phase 1.5 failure mode:
  - `🜔` (salt): protruding-bar oval (`─○─`), tilted cursive slashed oval, classic circle-bar
  - `🜂`/`🜄` (fire/water): rapid 1-stroke open-corner cursive triangles, curved-side & wide shallow triangles
  - `℥`/`ʒ` (ounce/dram): Kassel cursive Z/3-tail ounce + classic 3-hump ounce
  - `☿` (mercury): connected figure-8 cursive loop + open-horn Kassel mercury
  - `☉` (gold): tight small dot-circle + medium orb-dot
  - `✶` (sal ammoniac): 4-stroke crossed-X asterisk + 6-spoke star
  - `🜖` (vitriol): circle+plus + diagonal-X + tailed circle-cross
  - `🜍` (sulfur): hasty tilted triangle-on-cross + double-cross + classic
  - `🜊` (vinegar): 4-dot cross + light-dot tilted cross
  - `℞` (recipe): sweeping cursive slashed-R + classic `℞`
  - Plus ALL 45 empirically Kassel-verified symbols (`100+` examples each, with 2.2x weight on top 20 diary/recipe glyphs!).

Usage:
  .venv\\Scripts\\python.exe scripts/build_kassel_alchemica_real_splice_v2.py --no-compile
  .venv\\Scripts\\python.exe scripts/build_kassel_alchemica_real_splice_v2.py --compile-only
"""
from __future__ import annotations

import json
import math
import random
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
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.synthetic.alchemical_symbols import (
    ALL_TARGET_SYMBOLS,
    _draw_handwritten_alchemical_glyph,
    _smooth_curve,
)
from rediscover.ocr.synthetic.illuminated_initials import _organic_ink_blend
from wave6_ppocrv6_engine import run_wsl, win_to_wsl

OUT_DIR = ROOT / "data/ft_kassel_alchemica_real_splice_v2"
ARROW_PATH = OUT_DIR / "kassel_alchemica_real_splice_v2.arrow"

# Strictly commercial-safe real handwritten 16c-17c Arrow sources (ZERO eval overlap!)
REAL_SOURCES: list[tuple[str, Path, float]] = [
    ("gwalther_lat", ROOT / "data/ft_western_em_v1/dataset.arrow", 0.30),
    ("bullinger_lat", ROOT / "data/ft_western_em_v3/bullinger_16c_la.arrow", 0.20),
    ("kanzlei_bbaw", ROOT / "data/ft_overnight_20261226/s13_kanzlei_norm.arrow", 0.25),
    ("kanzlei_koenig", ROOT / "data/ft_german_kanzlei_v1/dataset.arrow", 0.13),
    ("dresden_kurrent", ROOT / "data/ft_german_kurrent_v2/dresden.arrow", 0.12),
]

# Top 20 highest-frequency Kassel diary/recipe symbols get boosted sampling weight!
PRIORITY_20_SYMS: tuple[str, ...] = (
    "☉", "☽", "☿", "♀", "♂", "♃", "♄",
    "🜂", "🜄", "🜁", "🜃",
    "🜍", "🜔", "🜕", "🜖", "🜊", "✶",
    "℞", "℔", "℥", "ʒ", "℈",
)


def _draw_kassel_allograph_v2(ch: str, target_h: int, stroke_px: int, rng: np.random.Generator) -> np.ndarray:
    """Multi-allograph cursive quill glyph generator matched to real Kassel 1604-1729 hands."""
    h = max(24, int(target_h))
    t_thick = max(1, min(5, int(round(stroke_px * rng.uniform(0.85, 1.25)))))
    t_thin = max(1, int(round(t_thick * 0.72)))

    def _make_canvas(w_ratio: float) -> tuple[np.ndarray, int]:
        w = max(18, int(round(h * w_ratio)))
        return np.zeros((h, w), dtype=np.uint8), w

    def _jx(v: float, w: int, s: float = 0.035) -> int:
        return int(np.clip(round(v + rng.normal(0.0, w * s)), 2, w - 3))

    def _jy(v: float, s: float = 0.035) -> int:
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

    def _shear(mask: np.ndarray) -> np.ndarray:
        sh = float(rng.uniform(-0.24, 0.10))
        mh, mw = mask.shape[:2]
        M = np.array([[1.0, sh, -sh * mh * 0.5], [0.0, 1.0, 0.0]], dtype=np.float32)
        return cv2.warpAffine(mask, M, (mw, mh), flags=cv2.INTER_LINEAR, borderValue=0)

    # --- High-impact Kassel multi-allograph overrides ---
    if ch == "🜔":
        # Salt: 45% protruding-bar oval (─○─), 35% tilted cursive slashed oval, 20% classic
        roll = float(rng.random())
        if roll < 0.80:
            mask, w = _make_canvas(rng.uniform(0.75, 1.05))
            cx, cy = w * 0.50, h * 0.52
            rx, ry = w * rng.uniform(0.24, 0.34), h * rng.uniform(0.20, 0.30)
            _circ(mask, w, cx, cy, rx, ry, t_thick)
            tilt = float(rng.uniform(-0.18, 0.18)) if roll >= 0.45 else float(rng.uniform(-0.06, 0.06))
            ext = rng.uniform(1.25, 1.55) if roll < 0.45 else rng.uniform(1.10, 1.35)
            _poly(mask, [(_jx(cx - rx * ext, w), _jy(cy + tilt * h)), (_jx(cx + rx * ext, w), _jy(cy - tilt * h))], t_thin)
            return _shear(mask)

    elif ch == "🜄":
        # Water (downward triangle ∇): 65% rapid cursive open/overshoot 1-stroke triangle (A2 & A4 style!)
        if rng.random() < 0.65:
            mask, w = _make_canvas(rng.uniform(0.62, 0.92))
            p_tl = (_jx(w * rng.uniform(0.10, 0.22), w), _jy(h * rng.uniform(0.18, 0.30)))
            p_tr = (_jx(w * rng.uniform(0.78, 0.92), w), _jy(h * rng.uniform(0.16, 0.28)))
            p_bot = (_jx(w * rng.uniform(0.42, 0.56), w), _jy(h * rng.uniform(0.78, 0.90)))
            # Draw top bar with slight cursive overshoot + V strokes
            _poly(mask, [p_tl, p_tr], t_thin)
            _poly(mask, [p_tl, p_bot, p_tr], t_thick)
            return _shear(mask)

    elif ch == "🜂":
        # Fire (upward triangle Δ): 65% rapid cursive Δ with slight apex/base overshoot (D4 style!)
        if rng.random() < 0.65:
            mask, w = _make_canvas(rng.uniform(0.64, 0.92))
            p_top = (_jx(w * rng.uniform(0.44, 0.58), w), _jy(h * rng.uniform(0.14, 0.26)))
            p_bl = (_jx(w * rng.uniform(0.10, 0.22), w), _jy(h * rng.uniform(0.76, 0.88)))
            p_br = (_jx(w * rng.uniform(0.78, 0.90), w), _jy(h * rng.uniform(0.76, 0.88)))
            _poly(mask, [p_bl, p_top, p_br], t_thick)
            _poly(mask, [(_jx(w * 0.08, w), p_bl[1]), (_jx(w * 0.92, w), p_br[1])], t_thin)
            return _shear(mask)

    elif ch == "℥":
        # Ounce: 55% Kassel cursive tall Z/3-tail ounce (matching A2 `℥j ss.`, `℥vj.`, `℥ij.`!)
        if rng.random() < 0.55:
            mask, w = _make_canvas(rng.uniform(0.58, 0.78))
            _poly(mask, [
                (_jx(w * 0.16, w), _jy(h * 0.18)),
                (_jx(w * 0.74, w), _jy(h * 0.14)),
                (_jx(w * 0.36, w), _jy(h * 0.36)),
                (_jx(w * 0.76, w), _jy(h * 0.44)),
                (_jx(w * 0.24, w), _jy(h * 0.74)),
                (_jx(w * 0.78, w), _jy(h * 0.78)),
                (_jx(w * 0.50, w), _jy(h * 0.92)),
            ], t_thick)
            # Small top loop / flourish distinguishing ℥ from plain Z
            _poly(mask, [(_jx(w * 0.22, w), _jy(h * 0.26)), (_jx(w * 0.64, w), _jy(h * 0.24))], t_thin)
            return _shear(mask)

    elif ch == "☿":
        # Mercury: 50% connected figure-8 cursive Kassel loop + horns (matching D1 `☿us` & A2!)
        if rng.random() < 0.50:
            mask, w = _make_canvas(rng.uniform(0.52, 0.74))
            cx, cy = w * 0.50, h * 0.46
            rx, ry = w * 0.25, h * 0.16
            _circ(mask, w, cx, cy, rx, ry, t_thick)
            # Open cup horns touching circle
            _poly(mask, [
                (_jx(cx - rx * 1.2, w), _jy(h * 0.12)),
                (_jx(cx - rx * 0.6, w), _jy(cy - ry)),
                (_jx(cx + rx * 0.6, w), _jy(cy - ry)),
                (_jx(cx + rx * 1.2, w), _jy(h * 0.12)),
            ], t_thick)
            # Vertical stem + cursive cross
            _poly(mask, [(_jx(cx, w), _jy(cy + ry)), (_jx(cx - w * 0.04, w), _jy(h * 0.92))], t_thick)
            _poly(mask, [(_jx(cx - rx * 1.25, w), _jy(h * 0.74)), (_jx(cx + rx * 1.25, w), _jy(h * 0.72))], t_thin)
            return _shear(mask)

    elif ch == "☉":
        # Gold/Sun: 55% tight compact circle-with-strong-dot (matching A2 & D4!)
        if rng.random() < 0.55:
            mask, w = _make_canvas(rng.uniform(0.56, 0.78))
            cx, cy = w * 0.50, h * 0.54
            rx, ry = w * rng.uniform(0.28, 0.36), h * rng.uniform(0.20, 0.28)
            _circ(mask, w, cx, cy, rx, ry, t_thick)
            cv2.circle(mask, (_jx(cx, w, 0.015), _jy(cy, 0.015)), max(2, t_thick), 245, -1, cv2.LINE_AA)
            return _shear(mask)

    elif ch == "✶":
        # Sal ammoniac: 55% Kassel crossed-X with vertical & horizontal bar (matching A2 `et ✶ ℥vj.`!)
        if rng.random() < 0.55:
            mask, w = _make_canvas(rng.uniform(0.68, 0.92))
            cx, cy = w * 0.50, h * 0.52
            r = min(w, h) * 0.34
            _poly(mask, [(_jx(cx - r, w), _jy(cy - r)), (_jx(cx + r, w), _jy(cy + r))], t_thick)
            _poly(mask, [(_jx(cx - r, w), _jy(cy + r)), (_jx(cx + r, w), _jy(cy - r))], t_thick)
            _poly(mask, [(_jx(cx - r * 1.1, w), _jy(cy)), (_jx(cx + r * 1.1, w), _jy(cy))], t_thin)
            if rng.random() < 0.5:
                _poly(mask, [(_jx(cx, w), _jy(cy - r * 1.1)), (_jx(cx, w), _jy(cy + r * 1.1))], t_thin)
            return _shear(mask)

    elif ch == "🜊":
        # Vinegar / Acetum: 55% Kassel hasty cross with 4 small corner dots/ticks (matching A2!)
        if rng.random() < 0.55:
            mask, w = _make_canvas(rng.uniform(0.66, 0.88))
            cx, cy = w * 0.50, h * 0.52
            r = min(w, h) * 0.34
            _poly(mask, [(_jx(cx - r, w), _jy(cy)), (_jx(cx + r, w), _jy(cy))], t_thick)
            _poly(mask, [(_jx(cx, w), _jy(cy - r)), (_jx(cx, w), _jy(cy + r))], t_thick)
            dr = max(1, int(round(t_thick * 0.7)))
            for sx in (-0.55, 0.55):
                for sy in (-0.55, 0.55):
                    cv2.circle(mask, (_jx(cx + sx * r, w, 0.02), _jy(cy + sy * r, 0.02)), dr, 230, -1, cv2.LINE_AA)
            return _shear(mask)

    # Default to our proven 45-symbol procedural quill generator (resized cleanly to match stroke/height)
    return _draw_handwritten_alchemical_glyph(ch, h, rng)


def _load_real_lines(max_per_source: int = 2500, seed: int = 1604) -> dict[str, list[tuple[bytes, str]]]:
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
        print(f"  [LOAD REAL] {tag:16s} -> {len(items)} lines from {fp.name}", flush=True)
    return pools


def _decode_bgr(img_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return im


def _estimate_line_style(bgr: np.ndarray) -> tuple[tuple[int, int, int], tuple[int, int, int], int, int, int]:
    """Estimate (paper_bgr, ink_bgr, y_top, y_bot, stroke_px) directly from a real manuscript line."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Paper color from brightest 25% of pixels
    hi_mask = gray >= np.percentile(gray, 75)
    paper = tuple(int(np.median(bgr[:, :, c][hi_mask])) for c in range(3)) if hi_mask.any() else (210, 220, 228)
    # Ink color from darkest 4% of pixels
    lo_thr = min(145.0, float(np.percentile(gray, 5)))
    lo_mask = gray <= lo_thr
    ink = tuple(int(np.median(bgr[:, :, c][lo_mask])) for c in range(3)) if int(lo_mask.sum()) >= 20 else (35, 42, 55)

    # Vertical ink band (where text core sits)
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


def _make_matched_paper_patch(src_bgr: np.ndarray, target_h: int, target_w: int, paper_bgr: tuple[int, int, int], rng: np.random.Generator) -> np.ndarray:
    """Create a realistic paper patch matching the host real line's exact color & grain."""
    base = np.full((target_h, target_w, 3), paper_bgr, dtype=np.float32)
    # Subtle low-frequency paper grain & micro-texture matching real parchment
    noise = rng.normal(0.0, 4.2, (target_h, target_w, 1)).astype(np.float32)
    blur_n = cv2.GaussianBlur(noise, (0, 0), 1.4)[:, :, None]
    out = np.clip(base + blur_n, 0, 255).astype(np.uint8)
    return out


def _render_symbol_patch(
    sym_tokens: list[str],
    target_h: int,
    y_top: int,
    y_bot: int,
    paper_bgr: tuple[int, int, int],
    ink_bgr: tuple[int, int, int],
    stroke_px: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    """Render 1-2 alchemical symbols (optionally with Latin inflection/punctuation) on a matched paper strip."""
    core_h = max(22, y_bot - y_top)
    glyph_h = int(round(core_h * rng.uniform(0.88, 1.18)))
    masks: list[np.ndarray] = []
    out_chars: list[str] = []

    for tok in sym_tokens:
        if tok in ALL_TARGET_SYMBOLS:
            gm = _draw_kassel_allograph_v2(tok, glyph_h, stroke_px, rng)
            masks.append(gm)
            out_chars.append(tok)
        elif tok == " ":
            sp = np.zeros((glyph_h, max(6, int(round(glyph_h * rng.uniform(0.22, 0.42))))), dtype=np.uint8)
            masks.append(sp)
            out_chars.append(" ")
        elif tok == ".":
            dot = np.zeros((glyph_h, max(6, stroke_px * 3)), dtype=np.uint8)
            cv2.circle(dot, (dot.shape[1] // 2, int(glyph_h * 0.78)), max(1, stroke_px), 235, -1, cv2.LINE_AA)
            masks.append(dot)
            out_chars.append(".")

    pad_l = int(rng.integers(8, 18))
    pad_r = int(rng.integers(8, 18))
    gap_w = int(rng.integers(2, 6))
    tot_w = pad_l + pad_r + sum(m.shape[1] for m in masks) + gap_w * max(0, len(masks) - 1)
    full_mask = np.zeros((target_h, max(24, tot_w)), dtype=np.uint8)

    cy_mid = (y_top + y_bot) // 2
    cx = pad_l
    for m in masks:
        mh, mw = m.shape[:2]
        y0 = int(np.clip(cy_mid - mh // 2 + int(rng.integers(-3, 4)), 1, max(1, target_h - mh - 1)))
        h_use = min(mh, target_h - y0)
        w_use = min(mw, full_mask.shape[1] - cx)
        if h_use > 0 and w_use > 0:
            full_mask[y0 : y0 + h_use, cx : cx + w_use] = np.maximum(
                full_mask[y0 : y0 + h_use, cx : cx + w_use], m[:h_use, :w_use]
            )
        cx += mw + gap_w

    paper = _make_matched_paper_patch(full_mask, target_h, full_mask.shape[1], paper_bgr, rng)
    blended = _organic_ink_blend(
        paper,
        full_mask,
        ink_bgr,
        rng,
        wobble_px=float(rng.uniform(0.35, 0.80)),
        ink_density=float(rng.uniform(0.80, 0.95)),
    )
    return blended, "".join(out_chars).strip()


def _feather_concat(imgs: list[np.ndarray], blend_px: int = 8) -> np.ndarray:
    """Horizontally concatenate matched-height images with smooth edge feathering to prevent seam edges."""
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


def _pick_symbol_tokens(py_rng: random.Random, forced_sym: str) -> list[str]:
    mode = py_rng.random()
    if mode < 0.45:
        # Single symbol (optionally with period)
        return [forced_sym, "."] if py_rng.random() < 0.30 else [forced_sym]
    elif mode < 0.80:
        # Pair of symbols separated by space (e.g. `℞ ☿`, `☉ ☽`, `🜄 ℔`, `✶ ℥`)
        s2 = py_rng.choice(PRIORITY_20_SYMS if py_rng.random() < 0.7 else ALL_TARGET_SYMBOLS)
        return [forced_sym, " ", s2]
    else:
        # Triple sequence (like diary entries `☉ ☿ 🜄` or `℞ 🜍 ☿`)
        s2 = py_rng.choice(PRIORITY_20_SYMS)
        s3 = py_rng.choice(ALL_TARGET_SYMBOLS)
        return [forced_sym, " ", s2, " ", s3]


def build_real_splice_dataset(n_lines: int = 5500, seed: int = 1609) -> dict[str, Any]:
    lines_dir = OUT_DIR / "lines"
    if lines_dir.exists():
        import shutil
        shutil.rmtree(lines_dir, ignore_errors=True)
    lines_dir.mkdir(parents=True, exist_ok=True)

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    pools = _load_real_lines(max_per_source=2600, seed=seed)
    src_tags = [t for t, _, _ in REAL_SOURCES if t in pools and pools[t]]
    src_wts = [w for t, _, w in REAL_SOURCES if t in pools and pools[t]]

    # Pre-split pools into short (for mid-stitch) and all
    short_pools: dict[str, list[tuple[bytes, str]]] = {}
    for tag, items in pools.items():
        short_pools[tag] = [(b, t) for b, t in items if len(t) <= 38] or items[:400]

    sym_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    src_counts: Counter[str] = Counter()
    qc_samples: list[tuple[str, np.ndarray]] = []

    created = 0
    attempts = 0
    while created < n_lines and attempts < n_lines * 3:
        attempts += 1
        tag = py_rng.choices(src_tags, weights=src_wts, k=1)[0]
        # Round-robin guarantee over all 45 symbols, then boost Priority 20!
        if created < len(ALL_TARGET_SYMBOLS) * 70:
            forced_sym = ALL_TARGET_SYMBOLS[created % len(ALL_TARGET_SYMBOLS)]
        elif py_rng.random() < 0.72:
            forced_sym = py_rng.choice(PRIORITY_20_SYMS)
        else:
            forced_sym = py_rng.choice(ALL_TARGET_SYMBOLS)

        sym_tokens = _pick_symbol_tokens(py_rng, forced_sym)
        roll = py_rng.random()

        if roll < 0.50:
            mode = "mid_stitch"
            b1, gt1 = py_rng.choice(short_pools[tag])
            b2, gt2 = py_rng.choice(short_pools[tag])
            im1, im2 = _decode_bgr(b1), _decode_bgr(b2)
            if im1 is None or im2 is None:
                continue
            h1, w1 = im1.shape[:2]
            if w1 > 520:
                sc = 520.0 / w1
                im1 = cv2.resize(im1, (520, max(32, int(round(h1 * sc)))), interpolation=cv2.INTER_AREA)
                h1, w1 = im1.shape[:2]
            paper, ink, y_top, y_bot, stroke_px = _estimate_line_style(im1)
            sym_im, sym_str = _render_symbol_patch(sym_tokens, h1, y_top, y_bot, paper, ink, stroke_px, np_rng)
            out_im = _feather_concat([im1, sym_im, im2], blend_px=8)
            gt_full = f"{gt1} {sym_str} {gt2}"
        elif roll < 0.75:
            mode = "left_prefix"
            b1, gt1 = py_rng.choice(pools[tag])
            im1 = _decode_bgr(b1)
            if im1 is None:
                continue
            h1, _w1 = im1.shape[:2]
            paper, ink, y_top, y_bot, stroke_px = _estimate_line_style(im1)
            sym_im, sym_str = _render_symbol_patch(sym_tokens, h1, y_top, y_bot, paper, ink, stroke_px, np_rng)
            out_im = _feather_concat([sym_im, im1], blend_px=8)
            gt_full = f"{sym_str} {gt1}"
        else:
            mode = "right_suffix"
            b1, gt1 = py_rng.choice(pools[tag])
            im1 = _decode_bgr(b1)
            if im1 is None:
                continue
            h1, _w1 = im1.shape[:2]
            paper, ink, y_top, y_bot, stroke_px = _estimate_line_style(im1)
            sym_im, sym_str = _render_symbol_patch(sym_tokens, h1, y_top, y_bot, paper, ink, stroke_px, np_rng)
            out_im = _feather_concat([im1, sym_im], blend_px=8)
            gt_full = f"{gt1} {sym_str}"

        # Enforce PP-OCRv6 width cap <= 1000 px
        oh, ow = out_im.shape[:2]
        if ow > 1000:
            sc = 1000.0 / float(ow)
            out_im = cv2.resize(out_im, (1000, max(32, int(round(oh * sc)))), interpolation=cv2.INTER_AREA)

        gt_full = unicodedata.normalize("NFC", gt_full).strip()
        stem = f"rs_{created:05d}_{tag}_{mode}"
        cv2.imwrite(str(lines_dir / f"{stem}.jpg"), out_im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        (lines_dir / f"{stem}.gt.txt").write_text(gt_full + "\n", encoding="utf-8", newline="\n")

        for ch_c in gt_full:
            if ch_c in ALL_TARGET_SYMBOLS:
                sym_counts[ch_c] += 1
        mode_counts[mode] += 1
        src_counts[tag] += 1
        if len(qc_samples) < 28 and (created % max(1, n_lines // 28) == 0):
            qc_samples.append((f"[{tag}/{mode}] {gt_full}", out_im))
        created += 1

    # Save visual QC sheet (mandatory Recipe D visual QC gate!)
    qc_path = OUT_DIR / "qc_real_splice_v2_sheet.jpg"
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
        "symbol_counts": dict(sym_counts.most_common()),
        "qc_sheet": str(qc_path),
    }
    (OUT_DIR / "training_mix_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    t0 = time.time()
    skip_compile = "--no-compile" in sys.argv
    compile_only = "--compile-only" in sys.argv

    if not compile_only:
        print(f"[1/2] Building 5,500 Real-Hand Multi-Allograph Spliced lines -> {OUT_DIR}", flush=True)
        summary = build_real_splice_dataset(n_lines=5500, seed=1609)
        print(f"  Generated {summary['n_lines']} lines in {time.time() - t0:.1f}s | modes={summary['modes']} | sources={summary['sources']}", flush=True)
        print(f"  Missing target symbols: {summary['missing_target_symbols']}", flush=True)
        print(f"  Top symbol counts: {json.dumps(dict(list(summary['symbol_counts'].items())[:25]), ensure_ascii=False)}", flush=True)

    if skip_compile:
        return 0

    print(f"[2/2] Compiling Kraken 7 binary Arrow -> {ARROW_PATH.name} (CPU 4 workers, 0% GPU)...", flush=True)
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
