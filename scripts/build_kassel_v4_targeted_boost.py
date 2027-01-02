#!/usr/bin/env python3
"""v4 Targeted Miss-Buster Shard (1,200 lines, 100% Commercial-Safe CC-BY / Apache-2.0 / OFL-1.1).

Laser-targets the exact 8 symbols that still missed in `v3_ccby` (48.8% at Epoch 3) to push pure CC-BY
recall past 55-68%+:
  - `℞` (Recipe — 1/5 in v3): adds OFL font `℞` + cursive slashed-R + `1. ℞`, `2. ℞`, `3. ℞`, `℞.`
  - `℔` (Libra/Pound — 1/3 in v3, 2/3 in v1): adds BOTH OFL font `℔` AND cursive crossed-`lb` (`℔.j.`, `℔.ij.`, `ana ℔.ij.`)
  - `℥` (Ounce — 1/3 in v3, 2/3 in v2): adds OFL font `℥` + Kassel Z-tail cursive (`℥j ss.`, `℥ij.`, `℥vj.`)
  - `🜄` (Water ∇ — 1/5 in v3): adds wider/taller open-top-bar cursive ∇ + Kurrent `destill. 🜄.` + `Ex 🜄.`
  - `🜂` (Fire Δ — 1/2 in v3): adds spiky tilted cursive Δ (`🜂 part. 3.`, `hic 🜂 calidus`)
  - `🜔` (Salt — 2/5 in v3): adds Kurrent `🜔is`, protruding-bar oval `🜔 usto`, `resina 🜔`
  - `🜖` (Vitriol — 0/1 in v3): adds Kassel crossed-orb + Figulus circle-with-X-and-tail (`🜖is`)
  - `☿` (Mercury — 5/8 in v3): adds hasty figure-8 / loop `☿m` & `☿ij` (never confused with `8` or `S`)
"""
from __future__ import annotations

import json
import random
import shutil
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_kassel_alchemica_real_splice_v3 import (
    REAL_SOURCES,
    SUFFIX_FONTS,
    _decode_bgr,
    _draw_kassel_allograph_v3,
    _estimate_line_style,
    _feather_concat,
    _load_real_lines,
    _make_matched_paper_patch,
    _render_text_mask,
)
from rediscover.ocr.synthetic.alchemical_symbols import _font_has_real_glyph
from rediscover.ocr.synthetic.illuminated_initials import _GLYPHFLOW_DIR, _organic_ink_blend
from rediscover.ocr.synthetic.rubric_apothecary import APOTHECARY_FONT_CANDIDATES
from wave6_ppocrv6_engine import run_wsl, win_to_wsl

OUT_DIR = ROOT / "data/ft_kassel_alchemica_v4_boost"
ARROW_PATH = OUT_DIR / "kassel_alchemica_v4_boost.arrow"

# Exact miss-buster symbol weights proportional to remaining v3 misses!
TARGET_BOOST_SYMS: list[tuple[str, float]] = [
    ("℞", 0.20),
    ("🜄", 0.18),
    ("℔", 0.14),
    ("℥", 0.12),
    ("🜔", 0.12),
    ("☿", 0.10),
    ("🜂", 0.08),
    ("🜖", 0.06),
]

TEMPLATES: dict[str, list[list[tuple[str, str]]]] = {
    "℞": [
        [("sym", "℞"), ("txt", ".")],
        [("txt", "1."), ("space", " "), ("sym", "℞")],
        [("txt", "2."), ("space", " "), ("sym", "℞"), ("space", " "), ("sym", "🜍")],
        [("txt", "3."), ("space", " "), ("sym", "℞")],
        [("sym", "℞"), ("space", " "), ("sym", "☿"), ("txt", "m")],
        [("sym", "℞"), ("txt", "."), ("space", " "), ("txt", "istius")],
    ],
    "℔": [
        [("sym", "℔"), ("txt", ".j.")],
        [("sym", "℔"), ("txt", ".ij.")],
        [("sym", "℔"), ("txt", ".j."), ("space", " "), ("txt", "ss.")],
        [("txt", "ana"), ("space", " "), ("sym", "℔"), ("txt", ".ij.")],
        [("sym", "℔"), ("txt", "j.")],
    ],
    "℥": [
        [("sym", "℥"), ("txt", "j"), ("space", " "), ("txt", "ss.")],
        [("sym", "℥"), ("txt", "ij.")],
        [("sym", "℥"), ("txt", "vj.")],
        [("sym", "℥"), ("txt", "iij.")],
        [("sym", "✶"), ("space", " "), ("sym", "℥"), ("txt", "vj.")],
    ],
    "🜄": [
        [("txt", "Ex"), ("space", " "), ("sym", "🜄"), ("txt", ".")],
        [("txt", "destill."), ("space", " "), ("sym", "🜄"), ("txt", ".")],
        [("sym", "☿"), ("space", " "), ("sym", "🜄")],
        [("txt", "wie"), ("space", " "), ("sym", "🜄")],
        [("sym", "🜄"), ("txt", ".")],
    ],
    "🜂": [
        [("sym", "🜂"), ("space", " "), ("txt", "part."), ("space", " "), ("txt", "3.")],
        [("txt", "hic"), ("space", " "), ("sym", "🜂")],
        [("txt", "Im"), ("space", " "), ("sym", "🜂")],
        [("sym", "🜂"), ("txt", ".")],
    ],
    "🜔": [
        [("sym", "🜔"), ("txt", "is")],
        [("sym", "🜔"), ("space", " "), ("txt", "usto")],
        [("txt", "resina"), ("space", " "), ("sym", "🜔"), ("txt", ",")],
        [("sym", "🜔"), ("txt", "is.")],
    ],
    "🜖": [
        [("sym", "🜖"), ("txt", "is,")],
        [("sym", "🜖"), ("txt", "is")],
        [("sym", "🜖"), ("txt", ".")],
    ],
    "☿": [
        [("sym", "☿"), ("txt", "m")],
        [("sym", "☿"), ("txt", "ij.")],
        [("sym", "☿"), ("txt", "us")],
        [("sym", "☉"), ("space", " "), ("txt", "et"), ("space", " "), ("sym", "☿")],
    ],
}


def _render_font_glyph_mask(ch: str, font: ImageFont.FreeTypeFont, target_h: int) -> np.ndarray | None:
    if not _font_has_real_glyph(font, ch):
        return None
    return _render_text_mask(ch, font, target_h)


def build_v4_boost(n_lines: int = 1200, seed: int = 1615) -> dict:
    lines_dir = OUT_DIR / "lines"
    if lines_dir.exists():
        shutil.rmtree(lines_dir, ignore_errors=True)
    lines_dir.mkdir(parents=True, exist_ok=True)

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    suf_fonts = [(_GLYPHFLOW_DIR / fn) for fn in SUFFIX_FONTS if (_GLYPHFLOW_DIR / fn).exists()]
    apoth_fonts = [(_GLYPHFLOW_DIR / fn) for fn in APOTHECARY_FONT_CANDIDATES if (_GLYPHFLOW_DIR / fn).exists()]
    font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def _get_f(p: Path, sz: int) -> ImageFont.FreeTypeFont:
        k = (str(p), sz)
        if k not in font_cache:
            font_cache[k] = ImageFont.truetype(str(p), sz)
        return font_cache[k]

    pools = _load_real_lines(max_per_source=1200, seed=seed)
    src_tags = [t for t, _, _ in REAL_SOURCES if t in pools and pools[t]]
    src_wts = [w for t, _, w in REAL_SOURCES if t in pools and pools[t]]
    short_pools = {t: [(b, tx) for b, tx in items if len(tx) <= 38] or items[:200] for t, items in pools.items()}

    syms = [s for s, _ in TARGET_BOOST_SYMS]
    wts = [w for _, w in TARGET_BOOST_SYMS]
    sym_c: Counter[str] = Counter()

    created = 0
    while created < n_lines:
        tag = py_rng.choices(src_tags, weights=src_wts, k=1)[0]
        sym = py_rng.choices(syms, weights=wts, k=1)[0]
        tpl = py_rng.choice(TEMPLATES[sym])

        roll = py_rng.random()
        if roll < 0.55:
            b1, gt1 = py_rng.choice(short_pools[tag])
            b2, gt2 = py_rng.choice(short_pools[tag])
            im1, im2 = _decode_bgr(b1), _decode_bgr(b2)
            if im1 is None or im2 is None:
                continue
            h1, w1 = im1.shape[:2]
            if w1 > 460:
                im1 = cv2.resize(im1, (460, max(32, int(round(h1 * 460.0 / w1)))), interpolation=cv2.INTER_AREA)
                h1, w1 = im1.shape[:2]
            mode = "mid"
        else:
            b1, gt1 = py_rng.choice(pools[tag])
            im1 = _decode_bgr(b1)
            im2, gt2 = None, ""
            if im1 is None:
                continue
            h1 = im1.shape[0]
            mode = "left" if roll < 0.80 else "right"

        paper, ink, y_top, y_bot, stroke_px = _estimate_line_style(im1)
        core_h = max(22, y_bot - y_top)
        glyph_h = int(round(core_h * np_rng.uniform(0.88, 1.20)))
        f_sz = max(18, int(round(core_h * np_rng.uniform(0.78, 0.98))))
        sf = _get_f(py_rng.choice(suf_fonts), f_sz)

        masks: list[tuple[np.ndarray, int]] = []
        parts: list[str] = []
        for kind, val in tpl:
            if kind == "sym":
                gm = None
                # For ℞, ℔, ℥: 40% OFL apothecary font (restores v1's ℔/℞ strength!) + 60% procedural cursive!
                if val in ("℞", "℔", "℥") and apoth_fonts and np_rng.random() < 0.42:
                    af = _get_f(py_rng.choice(apoth_fonts), int(round(glyph_h * 0.95)))
                    gm = _render_font_glyph_mask(val, af, glyph_h)
                if gm is None:
                    gm = _draw_kassel_allograph_v3(val, glyph_h, stroke_px, np_rng)
                masks.append((gm, int(np_rng.integers(0, 3))))
                parts.append(val)
            elif kind == "txt":
                tm = _render_text_mask(val, sf, glyph_h)
                masks.append((tm, int(np_rng.integers(1, 3))))
                parts.append(val)
            elif kind == "space":
                sp = np.zeros((glyph_h, max(6, int(round(glyph_h * np_rng.uniform(0.18, 0.36))))), dtype=np.uint8)
                masks.append((sp, 0))
                parts.append(" ")

        pad_l, pad_r = int(np_rng.integers(6, 14)), int(np_rng.integers(6, 14))
        tot_w = pad_l + pad_r + sum(m.shape[1] + g for m, g in masks)
        full_mask = np.zeros((h1, max(24, tot_w)), dtype=np.uint8)
        cy_mid = (y_top + y_bot) // 2
        cx = pad_l
        for m, gap in masks:
            mh, mw = m.shape[:2]
            y0 = int(np.clip(cy_mid - mh // 2 + int(np_rng.integers(-3, 4)), 1, max(1, h1 - mh - 1)))
            hu, wu = min(mh, h1 - y0), min(mw, full_mask.shape[1] - cx)
            if hu > 0 and wu > 0:
                full_mask[y0 : y0 + hu, cx : cx + wu] = np.maximum(full_mask[y0 : y0 + hu, cx : cx + wu], m[:hu, :wu])
            cx += mw + gap

        patch = _organic_ink_blend(
            _make_matched_paper_patch(h1, full_mask.shape[1], paper, np_rng),
            full_mask,
            ink,
            np_rng,
            wobble_px=float(np_rng.uniform(0.32, 0.72)),
            ink_density=float(np_rng.uniform(0.82, 0.96)),
        )
        sym_str = "".join(parts).strip()

        if mode == "mid":
            out_im = _feather_concat([im1, patch, im2], blend_px=7)
            gt_full = f"{gt1} {sym_str} {gt2}"
        elif mode == "left":
            out_im = _feather_concat([patch, im1], blend_px=7)
            gt_full = f"{sym_str} {gt1}"
        else:
            out_im = _feather_concat([im1, patch], blend_px=7)
            gt_full = f"{gt1} {sym_str}"

        oh, ow = out_im.shape[:2]
        if ow > 1000:
            out_im = cv2.resize(out_im, (1000, max(32, int(round(oh * 1000.0 / ow)))), interpolation=cv2.INTER_AREA)

        gt_full = unicodedata.normalize("NFC", gt_full).strip()
        stem = f"v4b_{created:04d}_{tag}_{mode}"
        cv2.imwrite(str(lines_dir / f"{stem}.jpg"), out_im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        (lines_dir / f"{stem}.gt.txt").write_text(gt_full + "\n", encoding="utf-8", newline="\n")
        for ch_c in gt_full:
            if ch_c in syms:
                sym_c[ch_c] += 1
        created += 1

    print(f"[V4 BOOST] Built {created} targeted lines | counts={dict(sym_c.most_common())}", flush=True)
    imgs = sorted(lines_dir.glob("*.jpg"))
    lst = OUT_DIR / "files_wsl.txt"
    lst.write_text("\n".join(win_to_wsl(p) for p in imgs) + "\n", encoding="utf-8", newline="\n")
    t1 = time.time()
    rc, out = run_wsl(
        f"CUDA_VISIBLE_DEVICES='' ~/kraken-venv/bin/ketos -v --workers 4 compile -f path -o {win_to_wsl(ARROW_PATH)!r} -F {win_to_wsl(lst)!r}",
        timeout=600,
    )
    if rc != 0 or not ARROW_PATH.exists():
        raise RuntimeError(f"v4 boost compile failed rc={rc}: {out[-1000:]}")
    print(f"[DONE] {ARROW_PATH.name} ({ARROW_PATH.stat().st_size / 1e6:.1f} MB) in {time.time() - t1:.1f}s", flush=True)
    return {"n_lines": created, "counts": dict(sym_c)}


if __name__ == "__main__":
    build_v4_boost()
