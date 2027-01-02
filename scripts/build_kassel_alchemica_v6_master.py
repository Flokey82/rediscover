#!/usr/bin/env python3
"""Stage 3 of v6 Ultimate Alchemy Specialist: 8,200-Line Master Real-Ink Patch Bank Splicer.

Uses our ~750+ visually verified real 16th-17th c. Renaissance ink glyphs across ~80+ distinct
strictly disjoint codices, with 4 surgical upgrades targeting v5's only 12 remaining misses:
  1. 90% real Renaissance ink glyph paste rate across 23 bank symbols (3-4.7x more diversity on
     ℞, ℔, ℥, 🜄, ☿, 🜖, 🜔, 🜍, 🜂, ♀, ♂, ♃, ♄, ♁, ʒ, ✶, 🜊, 🜕!).
  2. Explicit adjacent zero-word symbol pairs (30% of spliced lines: `☿ 🜄`, `☉ ☿`, `℞ ☿m`,
     `℞ 🜍`, `🜄 ℔.j.`, `✶ ℥vj.`, `🜔 🜊`).
  3. Authentic quill-fade realism augmentation:
       - 30% of real `🜄` pastes subtly attenuate the top 22% bar (`0.42-0.74x`) matching wispy
         18c Kurrent `destill. 🜄.` hair-stroke top bars!
       - 30% of real `℔` pastes apply 1px thin-nib erosion matching light Figulus `℔.j.` / `ana ℔.ij.`!
  4. Strict Recipe D mix (`8,200`L vs `19,820`L clean bilingual GT = `29.3%`, incl. `12%` unmodified
     hard-negative real lines `COAV84ZR+XtE`).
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
from build_kassel_alchemica_v5_real_patchbank import render_real_glyph_augmented
from rediscover.ocr.synthetic.alchemical_symbols import ALL_TARGET_SYMBOLS, _font_has_real_glyph
from rediscover.ocr.synthetic.illuminated_initials import _GLYPHFLOW_DIR, _organic_ink_blend
from rediscover.ocr.synthetic.rubric_apothecary import APOTHECARY_FONT_CANDIDATES, _sample_ink_color
from wave6_ppocrv6_engine import run_wsl, win_to_wsl

BANK_DIR = ROOT / "data/ft_kassel_v6_glyph_bank"
BANK_JSON = BANK_DIR / "verified_glyph_bank_v6.json"
OUT_DIR = ROOT / "data/ft_kassel_alchemica_v6_patchbank"
ARROW_PATH = OUT_DIR / "kassel_alchemica_v6_patchbank.arrow"

# Laser-weighted toward v5's remaining misses (℞, ℔, 🜄, ☿, ℥, 🜖) while keeping 100% symbols rock solid!
SUPER_CORE_WEIGHTS_V6: list[tuple[str, float]] = [
    ("℞", 0.17),
    ("℔", 0.13),
    ("🜄", 0.13),
    ("☿", 0.12),
    ("℥", 0.11),
    ("🜖", 0.08),
    ("🜔", 0.07),
    ("🜍", 0.07),
    ("🜂", 0.06),
    ("☉", 0.06),
]

# Authentic adjacent zero-word symbol pairs seen in real Kassel lab diaries & recipes!
ADJACENT_PAIRS: list[list[tuple[str, str]]] = [
    [("sym", "☿"), ("space", " "), ("sym", "🜄")],
    [("sym", "☉"), ("space", " "), ("txt", "et"), ("space", " "), ("sym", "☿"), ("space", " "), ("sym", "🜄")],
    [("sym", "℞"), ("space", " "), ("sym", "☿"), ("txt", "m")],
    [("sym", "℞"), ("space", " "), ("sym", "🜍"), ("space", " "), ("txt", "und"), ("space", " "), ("sym", "☿")],
    [("txt", "2."), ("space", " "), ("sym", "℞"), ("space", " "), ("sym", "🜍")],
    [("txt", "3."), ("space", " "), ("sym", "℞")],
    [("sym", "🜄"), ("txt", "."), ("space", " "), ("sym", "℔"), ("txt", ".j.")],
    [("sym", "✶"), ("space", " "), ("sym", "℥"), ("txt", "vj.")],
    [("txt", "ana"), ("space", " "), ("sym", "℔"), ("txt", ".ij.")],
    [("sym", "℞"), ("txt", "."), ("space", " "), ("txt", "istius"), ("space", " "), ("sym", "☿"), ("txt", "ij.")],
    [("txt", "destill."), ("space", " "), ("sym", "🜄"), ("txt", ".")],
    [("txt", "Ex"), ("space", " "), ("sym", "🜄"), ("txt", ".")],
    [("sym", "🜔"), ("space", " "), ("txt", "usto"), ("space", " "), ("sym", "℥"), ("txt", "j ss.")],
    [("sym", "🜖"), ("txt", "is,")],
    [("sym", "♉"), ("txt", "°.")],
]


def load_v6_glyph_bank() -> dict[str, list[np.ndarray]]:
    meta = json.loads(BANK_JSON.read_text(encoding="utf-8"))
    bank: dict[str, list[np.ndarray]] = {}
    for sym, entries in meta["glyphs"].items():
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


def render_real_glyph_v6(mask: np.ndarray, sym: str, target_h: int, rng: np.random.Generator) -> np.ndarray:
    out = render_real_glyph_augmented(mask, target_h, rng)
    # Upgrade 3a: Subtle wispy top-bar Kurrent attenuation on 30% of real 🜄 (fixes `destill. 🜄.` -> `V.`!)
    if sym == "🜄" and rng.random() < 0.30 and out.shape[0] >= 16:
        top_rows = max(2, int(out.shape[0] * 0.22))
        fade = float(rng.uniform(0.45, 0.74))
        out = out.copy()
        out[:top_rows, :] = np.clip(out[:top_rows, :].astype(np.float32) * fade, 0, 255).astype(np.uint8)
    # Upgrade 3b: Thin-nib light-ink erosion on 28% of real ℔ (fixes Figulus thin `℔.j.` / `ana ℔.ij.`!)
    elif sym == "℔" and rng.random() < 0.28:
        out = cv2.erode(out, np.ones((2, 2), np.uint8), iterations=1)
    return out


def _pick_symbol_items_v6(py_rng: random.Random, forced_sym: str, use_adjacent: bool) -> list[tuple[str, str]]:
    if use_adjacent:
        return list(py_rng.choice(ADJACENT_PAIRS))

    items: list[tuple[str, str]] = []
    if forced_sym in MICRO_PREFIXES and py_rng.random() < 0.26:
        pref = py_rng.choice(MICRO_PREFIXES[forced_sym])
        if pref:
            items.append(("txt", pref.rstrip()))
            if pref.endswith(" "):
                items.append(("space", " "))
    elif forced_sym == "℔" and py_rng.random() < 0.36:
        items.append(("txt", "ana"))
        items.append(("space", " "))

    items.append(("sym", forced_sym))

    if forced_sym in ATTACHED_SUFFIXES and py_rng.random() < 0.62:
        suf = py_rng.choice(ATTACHED_SUFFIXES[forced_sym])
        if suf:
            items.append(("txt", suf))
    elif py_rng.random() < 0.22:
        items.append(("txt", "."))

    if py_rng.random() < 0.46:
        items.append(("space", " "))
        if py_rng.random() < 0.26:
            items.append(("txt", py_rng.choice(("et", "und", "vnd", "&", "cum"))))
            items.append(("space", " "))
        sc_syms = [s for s, _ in SUPER_CORE_WEIGHTS_V6]
        sc_wts = [w for _, w in SUPER_CORE_WEIGHTS_V6]
        s2 = py_rng.choices(sc_syms, weights=sc_wts, k=1)[0] if py_rng.random() < 0.74 else py_rng.choice(CORE_22_SYMS)
        items.append(("sym", s2))
        if s2 in ATTACHED_SUFFIXES and py_rng.random() < 0.52:
            suf2 = py_rng.choice(ATTACHED_SUFFIXES[s2])
            if suf2:
                items.append(("txt", suf2))
    return items


def _render_patch_v6(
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
    glyph_h = int(round(core_h * np_rng.uniform(0.84, 1.18)))
    f_sz = max(18, int(round(core_h * np_rng.uniform(0.76, 0.96))))
    fp = py_rng.choice(suf_fonts)
    if (str(fp), f_sz) not in font_cache:
        font_cache[(str(fp), f_sz)] = ImageFont.truetype(str(fp), f_sz)
    sf = font_cache[(str(fp), f_sz)]

    ink_use = _sample_ink_color("vermilion", np_rng) if np_rng.random() < 0.08 else ink_bgr

    masks: list[tuple[np.ndarray, int]] = []
    out_parts: list[str] = []

    for kind, val in items:
        if kind == "sym":
            gm = None
            # 90% REAL RENAISSANCE INK PATCH BANK when >= 4 verified real glyphs exist, 65% if 1-3!
            bank_prob = 0.90 if len(real_bank.get(val, [])) >= 4 else 0.65
            if val in real_bank and np_rng.random() < bank_prob:
                raw_m = py_rng.choice(real_bank[val])
                gm = render_real_glyph_v6(raw_m, val, glyph_h, np_rng)
                stats["real_bank_paste"] += 1
            elif val in ("℞", "℔", "℥") and apoth_fonts and np_rng.random() < 0.35:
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
            sp = np.zeros((glyph_h, max(6, int(round(glyph_h * np_rng.uniform(0.18, 0.36))))), dtype=np.uint8)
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
        wobble_px=float(np_rng.uniform(0.18, 0.50)),
        ink_density=float(np_rng.uniform(0.82, 0.96)),
    )
    return blended, "".join(out_parts).strip()


def build_v6_dataset(n_lines: int = 8200, seed: int = 1624) -> dict[str, Any]:
    lines_dir = OUT_DIR / "lines"
    if lines_dir.exists():
        shutil.rmtree(lines_dir, ignore_errors=True)
    lines_dir.mkdir(parents=True, exist_ok=True)

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    real_bank = load_v6_glyph_bank()
    print(f"  [V6 REAL BANK] Loaded {sum(len(v) for v in real_bank.values())} real Renaissance glyphs across {len(real_bank)} symbols!", flush=True)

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

    sc_syms = [s for s, _ in SUPER_CORE_WEIGHTS_V6]
    sc_wts = [w for _, w in SUPER_CORE_WEIGHTS_V6]
    sym_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    render_stats: Counter[str] = Counter()
    qc_samples: list[tuple[str, np.ndarray]] = []

    n_hard_neg = int(round(n_lines * 0.12))
    n_spliced = n_lines - n_hard_neg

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
            use_adj = (created >= len(sec_schedule)) and (py_rng.random() < 0.28)
            if created < len(sec_schedule):
                forced_sym = sec_schedule[created]
            elif py_rng.random() < 0.74:
                forced_sym = py_rng.choices(sc_syms, weights=sc_wts, k=1)[0]
            else:
                forced_sym = py_rng.choice(CORE_22_SYMS)

            sym_items = _pick_symbol_items_v6(py_rng, forced_sym, use_adj)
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
                sym_im, sym_str = _render_patch_v6(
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
                sym_im, sym_str = _render_patch_v6(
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
                sym_im, sym_str = _render_patch_v6(
                    sym_items, h1, y_top, y_bot, paper, ink, stroke_px, real_bank, suf_fonts, apoth_fonts, font_cache, py_rng, np_rng, render_stats
                )
                out_im = _feather_concat([im1, sym_im], blend_px=7)
                gt_full = f"{gt1} {sym_str}"

        oh, ow = out_im.shape[:2]
        if ow > 1000:
            out_im = cv2.resize(out_im, (1000, max(32, int(round(oh * 1000.0 / ow)))), interpolation=cv2.INTER_AREA)

        gt_full = unicodedata.normalize("NFC", gt_full).strip()
        stem = f"v6m_{created:05d}_{tag}_{mode}"
        cv2.imwrite(str(lines_dir / f"{stem}.jpg"), out_im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        (lines_dir / f"{stem}.gt.txt").write_text(gt_full + "\n", encoding="utf-8", newline="\n")

        for ch_c in gt_full:
            if ch_c in ALL_TARGET_SYMBOLS:
                sym_counts[ch_c] += 1
        mode_counts[mode] += 1
        if len(qc_samples) < 28 and (created % max(1, n_lines // 28) == 0):
            qc_samples.append((f"[{tag}/{mode}] {gt_full}", out_im))
        created += 1

    qc_path = OUT_DIR / "qc_real_patchbank_v6_sheet.jpg"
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
        print(f"[1/2] Building 8,200 v6 Master Real-Ink Patch Bank lines -> {OUT_DIR}", flush=True)
        summary = build_v6_dataset(n_lines=8200, seed=1624)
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
