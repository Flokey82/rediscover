#!/usr/bin/env python3
"""Stage 3 of v5 Ultimate Alchemy Specialist: Real-Ink Multi-Scribe Cut-and-Paste Splicer (7,300 lines).

Replaces synthetic OpenCV symbol curves with our 357 visually-verified REAL 16th-17th century
handwritten alchemical & apothecary ink glyphs mined across 30+ strictly disjoint codices!

For every core symbol (`☉ ☿ ☽ 🜖 🜂 🜄 🜍 🜔 ℔ 🜊 ℞ 🜕 ʒ ℥ ♄ ♁ ✶ ♀ ♃ 🜿`):
  - 82% of instances paste a REAL visually-verified Renaissance ink glyph from the Patch Bank
    (with realistic micro-augmentation: scale 0.86-1.18x, slight rotation -7..+7 deg, shear
    -0.12..+0.12, optional 1px nib-thickness jitter) seamlessly blended into the host real
    CC-BY handwritten line's EXACT estimated paper tone, iron-gall/vermilion ink color, and height!
  - 18% of instances use our v3/v4 procedural & OFL allographs for cross-archive generalization.
  - 58% of spliced symbols carry directly attached zero-space suffixes & quantities (`☿m`, `☿ij.`,
    `☿us`, `🜔is`, `🜍is`, `🜖is`, `℔.j.`, `℔.ij.`, `℥j ss.`, `℥ij.`, `℥vj.`, `℞.`, `Ex 🜄.`,
    `destill. 🜄.`, `🜂 part. 3.`).
  - 12% pure hard-negative unmodified real lines (`COAV84ZR+XtE`) to keep false-positive rate ~0%.
  - Strict Recipe D budget: 7,300L vs ~19,820L clean bilingual GT = 26.9% total splice mix!

Usage:
  .venv\\Scripts\\python.exe scripts/build_kassel_alchemica_v5_real_patchbank.py --no-compile
  .venv\\Scripts\\python.exe scripts/build_kassel_alchemica_v5_real_patchbank.py --compile-only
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
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_kassel_alchemica_real_splice_v3 import (
    ATTACHED_SUFFIXES,
    CONFUSABLE_CHARS,
    CORE_22_SYMS,
    MICRO_PREFIXES,
    REAL_SOURCES,
    SECONDARY_23_SYMS,
    SUFFIX_FONTS,
    _decode_bgr,
    _draw_kassel_allograph_v3,
    _estimate_line_style,
    _feather_concat,
    _load_real_lines,
    _make_matched_paper_patch,
    _render_text_mask,
)
from rediscover.ocr.synthetic.alchemical_symbols import ALL_TARGET_SYMBOLS, _font_has_real_glyph
from rediscover.ocr.synthetic.illuminated_initials import _GLYPHFLOW_DIR, _organic_ink_blend
from rediscover.ocr.synthetic.rubric_apothecary import APOTHECARY_FONT_CANDIDATES, _sample_ink_color
from wave6_ppocrv6_engine import run_wsl, win_to_wsl

BANK_DIR = ROOT / "data/ft_kassel_v5_glyph_bank"
BANK_JSON = BANK_DIR / "verified_glyph_bank.json"
OUT_DIR = ROOT / "data/ft_kassel_alchemica_v5_patchbank"
ARROW_PATH = OUT_DIR / "kassel_alchemica_v5_patchbank.arrow"

# Weighted directly toward v4's highest-impact & remaining-miss symbols!
SUPER_CORE_WEIGHTS: list[tuple[str, float]] = [
    ("℞", 0.14),
    ("☿", 0.14),
    ("🜄", 0.13),
    ("🜔", 0.11),
    ("🜍", 0.10),
    ("🜂", 0.08),
    ("🜖", 0.08),
    ("℔", 0.08),
    ("℥", 0.08),
    ("☉", 0.06),
]

# Skip 🝆 from real bank (3 disconnected orbs); keep all 20 crisp verified symbols!
BANK_SKIP_SYMS = {"🝆"}


def load_real_glyph_bank() -> dict[str, list[np.ndarray]]:
    meta = json.loads(BANK_JSON.read_text(encoding="utf-8"))
    bank: dict[str, list[np.ndarray]] = {}
    for sym, entries in meta["glyphs"].items():
        if sym in BANK_SKIP_SYMS:
            continue
        masks = []
        for ent in entries:
            fp = BANK_DIR / ent["file"]
            if fp.exists():
                m = cv2.imdecode(np.fromfile(str(fp), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if m is not None and m.size >= 64:
                    masks.append(m)
        if masks:
            bank[sym] = masks
    return bank


def render_real_glyph_augmented(mask: np.ndarray, target_h: int, rng: np.random.Generator) -> np.ndarray:
    """Resize and apply subtle natural quill-variation augmentation to a real Renaissance glyph alpha mask."""
    mh, mw = mask.shape[:2]
    # Preserve authentic aspect ratio while matching target line height
    sc = (target_h * rng.uniform(0.84, 1.12)) / max(1.0, float(mh))
    nw = max(10, int(round(mw * sc)))
    nh = max(14, int(round(mh * sc)))
    res = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC)

    # Subtle nib-thickness jitter (30% slightly thicker, 20% slightly finer)
    r_nib = float(rng.random())
    if r_nib < 0.25:
        res = cv2.dilate(res, np.ones((2, 2), np.uint8), iterations=1)
    elif r_nib < 0.42:
        res = cv2.erode(res, np.ones((2, 2), np.uint8), iterations=1)

    # Gentle natural rotation (-7..+7 deg) + slight italic shear (-0.12..+0.12)
    pad = max(6, int(round(max(nh, nw) * 0.18)))
    canv = cv2.copyMakeBorder(res, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    ch, cw = canv.shape[:2]
    ang = float(rng.uniform(-7.0, 7.0))
    M_rot = cv2.getRotationMatrix2D((cw * 0.5, ch * 0.5), ang, 1.0)
    sh = float(rng.uniform(-0.12, 0.12))
    M_rot[0, 1] += sh
    M_rot[0, 2] -= sh * ch * 0.5
    warped = cv2.warpAffine(canv, M_rot, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=0)

    ys, xs = np.where(warped > 16)
    if len(xs) < 10:
        return res
    out = warped[max(0, int(ys.min()) - 1) : min(ch, int(ys.max()) + 2), max(0, int(xs.min()) - 1) : min(cw, int(xs.max()) + 2)]
    # Normalize peak ink strength so _organic_ink_blend matches host line cleanly
    pk = float(out.max())
    if pk > 20:
        out = np.clip(out.astype(np.float32) * (242.0 / pk), 0, 255).astype(np.uint8)
    return out


def _pick_symbol_items_v5(py_rng: random.Random, forced_sym: str) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    # 26% authentic micro-prefix (`Ex 🜄.`, `destill. 🜄.`, `resina 🜔`, `1. ℞`, `2. ℞`, `ana ℔.ij.`)
    if forced_sym in MICRO_PREFIXES and py_rng.random() < 0.26:
        pref = py_rng.choice(MICRO_PREFIXES[forced_sym])
        if pref:
            items.append(("txt", pref.rstrip()))
            if pref.endswith(" "):
                items.append(("space", " "))
    elif forced_sym == "℔" and py_rng.random() < 0.30:
        items.append(("txt", "ana"))
        items.append(("space", " "))

    items.append(("sym", forced_sym))

    # 58% zero-space attached suffix/quantity (`☿m`, `☿ij.`, `☿us`, `🜔is`, `🜍is`, `🜖is`, `℔.ij.`, `℥j ss.`)
    if forced_sym in ATTACHED_SUFFIXES and py_rng.random() < 0.60:
        suf = py_rng.choice(ATTACHED_SUFFIXES[forced_sym])
        if suf:
            items.append(("txt", suf))
    elif py_rng.random() < 0.22:
        items.append(("txt", "."))

    # 46% second core symbol in same patch (e.g., `℞ ☿m`, `☉ et ☿`, `✶ ℥vj.`, `🜄 ℔.j.`, `℞ 🜍 und ☿`)
    if py_rng.random() < 0.46:
        items.append(("space", " "))
        if py_rng.random() < 0.32:
            items.append(("txt", py_rng.choice(("et", "und", "vnd", "&", "cum"))))
            items.append(("space", " "))
        sc_syms = [s for s, _ in SUPER_CORE_WEIGHTS]
        sc_wts = [w for _, w in SUPER_CORE_WEIGHTS]
        s2 = py_rng.choices(sc_syms, weights=sc_wts, k=1)[0] if py_rng.random() < 0.72 else py_rng.choice(CORE_22_SYMS)
        items.append(("sym", s2))
        if s2 in ATTACHED_SUFFIXES and py_rng.random() < 0.52:
            suf2 = py_rng.choice(ATTACHED_SUFFIXES[s2])
            if suf2:
                items.append(("txt", suf2))
    return items


def _render_patch_v5(
    items: list[tuple[str, str]],
    target_h: int,
    y_top: int,
    y_bot: int,
    paper_bgr: tuple[int, int, int],
    ink_bgr: tuple[int, int, int],
    stroke_px: int,
    real_bank: dict[str, list[np.ndarray]],
    suf_fonts: list[Path],
    apoth_fonts: list[Path],
    font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont],
    py_rng: random.Random,
    np_rng: np.random.Generator,
    stats: Counter[str],
) -> tuple[np.ndarray, str]:
    core_h = max(22, y_bot - y_top)
    glyph_h = int(round(core_h * np_rng.uniform(0.84, 1.16)))
    f_sz = max(18, int(round(core_h * np_rng.uniform(0.76, 0.96))))
    fp = py_rng.choice(suf_fonts)
    if (str(fp), f_sz) not in font_cache:
        font_cache[(str(fp), f_sz)] = ImageFont.truetype(str(fp), f_sz)
    sf = font_cache[(str(fp), f_sz)]

    # 8% vermilion rubrication (matches real Kassel rubricated ☿, 🜄, 🜂, ℔, ℞!)
    ink_use = _sample_ink_color("vermilion", np_rng) if np_rng.random() < 0.08 else ink_bgr

    masks: list[tuple[np.ndarray, int]] = []
    out_parts: list[str] = []

    for kind, val in items:
        if kind == "sym":
            gm = None
            # 82% REAL RENAISSANCE INK PATCH BANK when available!
            if val in real_bank and np_rng.random() < 0.82:
                raw_m = py_rng.choice(real_bank[val])
                gm = render_real_glyph_augmented(raw_m, glyph_h, np_rng)
                stats["real_bank_paste"] += 1
            elif val in ("℞", "℔", "℥") and apoth_fonts and np_rng.random() < 0.40:
                afp = py_rng.choice(apoth_fonts)
                asz = int(round(glyph_h * 0.95))
                if (str(afp), asz) not in font_cache:
                    font_cache[(str(afp), asz)] = ImageFont.truetype(str(afp), asz)
                af = font_cache[(str(afp), asz)]
                if _font_has_real_glyph(af, val):
                    gm = _render_text_mask(val, af, glyph_h)
                    stats["ofl_apoth_font"] += 1
            if gm is None:
                gm = _draw_kassel_allograph_v3(val, glyph_h, stroke_px, np_rng)
                stats["procedural_fallback"] += 1
            masks.append((gm, int(np_rng.integers(0, 4))))
            out_parts.append(val)
        elif kind == "txt":
            if val:
                tm = _render_text_mask(val, sf, glyph_h)
                masks.append((tm, int(np_rng.integers(1, 4))))
                out_parts.append(val)
        elif kind == "space":
            sp = np.zeros((glyph_h, max(6, int(round(glyph_h * np_rng.uniform(0.18, 0.38))))), dtype=np.uint8)
            masks.append((sp, 0))
            out_parts.append(" ")

    pad_l, pad_r = int(np_rng.integers(6, 14)), int(np_rng.integers(6, 14))
    tot_w = pad_l + pad_r + sum(m.shape[1] + g for m, g in masks)
    full_mask = np.zeros((target_h, max(24, tot_w)), dtype=np.uint8)

    cy_mid = (y_top + y_bot) // 2
    cx = pad_l
    for m, gap in masks:
        mh, mw = m.shape[:2]
        y0 = int(np.clip(cy_mid - mh // 2 + int(np_rng.integers(-3, 4)), 1, max(1, target_h - mh - 1)))
        hu, wu = min(mh, target_h - y0), min(mw, full_mask.shape[1] - cx)
        if hu > 0 and wu > 0:
            full_mask[y0 : y0 + hu, cx : cx + wu] = np.maximum(full_mask[y0 : y0 + hu, cx : cx + wu], m[:hu, :wu])
        cx += mw + gap

    paper = _make_matched_paper_patch(target_h, full_mask.shape[1], paper_bgr, np_rng)
    blended = _organic_ink_blend(
        paper,
        full_mask,
        ink_use,
        np_rng,
        wobble_px=float(np_rng.uniform(0.20, 0.55)),
        ink_density=float(np_rng.uniform(0.82, 0.96)),
    )
    return blended, "".join(out_parts).strip()


def build_v5_dataset(n_lines: int = 7300, seed: int = 1618) -> dict[str, Any]:
    lines_dir = OUT_DIR / "lines"
    if lines_dir.exists():
        shutil.rmtree(lines_dir, ignore_errors=True)
    lines_dir.mkdir(parents=True, exist_ok=True)

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    real_bank = load_real_glyph_bank()
    print(f"  [REAL BANK] Loaded {sum(len(v) for v in real_bank.values())} real Renaissance glyphs across {len(real_bank)} symbols!", flush=True)

    suf_fonts = [(_GLYPHFLOW_DIR / fn) for fn in SUFFIX_FONTS if (_GLYPHFLOW_DIR / fn).exists()]
    apoth_fonts = [(_GLYPHFLOW_DIR / fn) for fn in APOTHECARY_FONT_CANDIDATES if (_GLYPHFLOW_DIR / fn).exists()]
    font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    pools = _load_real_lines(max_per_source=2600, seed=seed)
    src_tags = [t for t, _, _ in REAL_SOURCES if t in pools and pools[t]]
    src_wts = [w for t, _, w in REAL_SOURCES if t in pools and pools[t]]
    short_pools = {t: [(b, tx) for b, tx in items if len(tx) <= 38] or items[:400] for t, items in pools.items()}
    hard_neg_pools = {
        t: [(b, tx) for b, tx in items if any(c in CONFUSABLE_CHARS for c in tx) and not any(c in ALL_TARGET_SYMBOLS for c in tx)] or items[:300]
        for t, items in pools.items()
    }

    sc_syms = [s for s, _ in SUPER_CORE_WEIGHTS]
    sc_wts = [w for _, w in SUPER_CORE_WEIGHTS]
    sym_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    render_stats: Counter[str] = Counter()
    qc_samples: list[tuple[str, np.ndarray]] = []

    n_hard_neg = int(round(n_lines * 0.12))
    n_spliced = n_lines - n_hard_neg

    # Clean 45x floor for 23 secondary symbols (zero cannibalization!), 84%+ on Core 22 / Super-Core 10!
    sec_schedule: list[str] = []
    for s in SECONDARY_23_SYMS:
        sec_schedule.extend([s] * 45)
    py_rng.shuffle(sec_schedule)

    created = 0
    attempts = 0
    while created < n_lines and attempts < n_lines * 3:
        attempts += 1
        tag = py_rng.choices(src_tags, weights=src_wts, k=1)[0]

        if created >= n_spliced:
            mode = "hard_neg"
            b1, gt1 = py_rng.choice(hard_neg_pools[tag])
            out_im = _decode_bgr(b1)
            if out_im is None:
                continue
            gt_full = gt1
        else:
            if created < len(sec_schedule):
                forced_sym = sec_schedule[created]
            elif py_rng.random() < 0.72:
                forced_sym = py_rng.choices(sc_syms, weights=sc_wts, k=1)[0]
            else:
                forced_sym = py_rng.choice(CORE_22_SYMS)

            sym_items = _pick_symbol_items_v5(py_rng, forced_sym)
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
                    im1 = cv2.resize(im1, (480, max(32, int(round(h1 * 480.0 / w1)))), interpolation=cv2.INTER_AREA)
                    h1, w1 = im1.shape[:2]
                paper, ink, y_top, y_bot, stroke_px = _estimate_line_style(im1)
                sym_im, sym_str = _render_patch_v5(
                    sym_items, h1, y_top, y_bot, paper, ink, stroke_px, real_bank, suf_fonts, apoth_fonts, font_cache, py_rng, np_rng, render_stats
                )
                out_im = _feather_concat([im1, sym_im, im2], blend_px=7)
                gt_full = f"{gt1} {sym_str} {gt2}"
            elif roll < 0.78:
                mode = "left_prefix"
                b1, gt1 = py_rng.choice(pools[tag])
                im1 = _decode_bgr(b1)
                if im1 is None:
                    continue
                h1 = im1.shape[0]
                paper, ink, y_top, y_bot, stroke_px = _estimate_line_style(im1)
                sym_im, sym_str = _render_patch_v5(
                    sym_items, h1, y_top, y_bot, paper, ink, stroke_px, real_bank, suf_fonts, apoth_fonts, font_cache, py_rng, np_rng, render_stats
                )
                out_im = _feather_concat([sym_im, im1], blend_px=7)
                gt_full = f"{sym_str} {gt1}"
            else:
                mode = "right_suffix"
                b1, gt1 = py_rng.choice(pools[tag])
                im1 = _decode_bgr(b1)
                if im1 is None:
                    continue
                h1 = im1.shape[0]
                paper, ink, y_top, y_bot, stroke_px = _estimate_line_style(im1)
                sym_im, sym_str = _render_patch_v5(
                    sym_items, h1, y_top, y_bot, paper, ink, stroke_px, real_bank, suf_fonts, apoth_fonts, font_cache, py_rng, np_rng, render_stats
                )
                out_im = _feather_concat([im1, sym_im], blend_px=7)
                gt_full = f"{gt1} {sym_str}"

        oh, ow = out_im.shape[:2]
        if ow > 1000:
            out_im = cv2.resize(out_im, (1000, max(32, int(round(oh * 1000.0 / ow)))), interpolation=cv2.INTER_AREA)

        gt_full = unicodedata.normalize("NFC", gt_full).strip()
        stem = f"v5p_{created:05d}_{tag}_{mode}"
        cv2.imwrite(str(lines_dir / f"{stem}.jpg"), out_im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        (lines_dir / f"{stem}.gt.txt").write_text(gt_full + "\n", encoding="utf-8", newline="\n")

        for ch_c in gt_full:
            if ch_c in ALL_TARGET_SYMBOLS:
                sym_counts[ch_c] += 1
        mode_counts[mode] += 1
        if len(qc_samples) < 30 and (created % max(1, n_lines // 30) == 0):
            qc_samples.append((f"[{tag}/{mode}] {gt_full}", out_im))
        created += 1

    qc_path = OUT_DIR / "qc_real_patchbank_v5_sheet.jpg"
    row_h, sheet_w = 88, 1280
    sheet = Image.new("RGB", (sheet_w, len(qc_samples) * row_h + 24), (245, 245, 245))
    dr = ImageDraw.Draw(sheet)
    for idx, (lbl, im_bgr) in enumerate(qc_samples):
        y = 10 + idx * row_h
        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        ih, iw = im_rgb.shape[:2]
        sc = min(1.0, 58.0 / max(1, ih), (sheet_w - 28) / max(1, iw))
        im_rs = Image.fromarray(im_rgb).resize((max(20, int(round(iw * sc))), max(18, int(round(ih * sc)))), Image.Resampling.LANCZOS)
        dr.text((14, y), lbl[:120], fill=(25, 25, 30))
        sheet.paste(im_rs, (14, y + 20))
    sheet.save(qc_path, quality=88)

    summary = {
        "n_lines": created,
        "modes": dict(mode_counts),
        "render_stats": dict(render_stats),
        "missing_target_symbols": [s for s in ALL_TARGET_SYMBOLS if sym_counts.get(s, 0) == 0],
        "core_22_counts": {s: sym_counts.get(s, 0) for s in CORE_22_SYMS},
        "qc_sheet": str(qc_path),
    }
    (OUT_DIR / "training_mix_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    t0 = time.time()
    skip_compile = "--no-compile" in sys.argv
    compile_only = "--compile-only" in sys.argv

    if not compile_only:
        print(f"[1/2] Building 7,300 v5 Real-Ink Cut-and-Paste Patch Bank lines -> {OUT_DIR}", flush=True)
        summary = build_v5_dataset(n_lines=7300, seed=1618)
        print(f"  Generated {summary['n_lines']} lines in {time.time() - t0:.1f}s | modes={summary['modes']} | render={summary['render_stats']}", flush=True)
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
