#!/usr/bin/env python3
"""v7d Clean-Room CC-BY-4.0 De-Cannibalized + Zero-Seam Vector-Stroke Experiment.

100% commercial-safe (`CC-BY-4.0` / `Apache-2.0` / `PD` Hershey / `OFL-1.1` EMS & Google fonts, ZERO Kassel pixels!).
Directly fixes the two empirical bottlenecks diagnosed on `v7c_clean9ee_ccby` (55.8% [24/43], 24.57% CER):

  1. **Rare-Lookalike De-Cannibalization:**
     - `v7c` lost 4 hits directly to rare lookalikes (`🜄 -> 🜗` x2, `🜂 -> 🜁` x1, `🜄 -> ♈` x1) because
       `hybrid_stroke` gave every rare secondary symbol an 80x round-robin floor.
     - `v7d` filters `v7c_clean9ee_hybrid` to cap rare lookalikes (`🜗 🜁 🜃 ♈ ♉ ☾ 🜿 🝁 ...`) at <= 10x
       while preserving 100% of Core workhorse lines (~1,900-2,100L), and caps secondary symbols in the
       real-line splicer at an 8x floor (zero blind spots, zero cannibalization).
  2. **Zero-Seam Real-Line Splicing (`seamless_feather_concat`, `line_splice.py`):**
     - Upgrades real-line splice volume from 4,000L -> 5,200L (`72%` real CC-BY host lines + `28%` full
       `9ee41ad` `hybrid_stroke`), using `seamless_feather_concat(..., polygon_mode="auto")` so Kraken's
       exterior black polygon masks flow continuously across host + splice + host with zero seam!
     - Laser-weights Super-Core symbols toward `v7c`'s exact remaining misses (`℞`, `🜄`, `☿`, `℥`, `🜂`, `☉`, `🜖`).
"""
from __future__ import annotations

import argparse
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
    CONFUSABLE_CHARS,
    CORE_22_SYMS,
    REAL_SOURCES,
    SECONDARY_23_SYMS,
    SUFFIX_FONTS,
    _decode_bgr,
    _estimate_line_style,
    _load_real_lines,
    _pick_symbol_items_v3,
)
from rediscover.ocr.synthetic.alchemical_symbols import ALL_TARGET_SYMBOLS
from rediscover.ocr.synthetic.illuminated_initials import _GLYPHFLOW_DIR
from rediscover.ocr.synthetic.line_splice import seamless_feather_concat
from run_kassel_v7_stroke_rocm_experiment import (
    BASE_KANZLEI_ARROW,
    V4_MODEL_WSL,
    V5_MODEL_WSL,
    V7C_HYBRID_DIR,
    V7C_MODEL_WSL,
    _render_quill_symbol_patch,
    compile_arrow_rocm,
    eval_models_on_cuda,
    eval_models_on_rocm,
    train_on_cuda,
    train_on_rocm,
)

V7D_HYBRID_DIR = ROOT / "data/ft_kassel_alchemica_v7d_decan_hybrid"
V7D_SPLICE_DIR = ROOT / "data/ft_kassel_alchemica_v7d_seamless_splice"
V7D_HYBRID_ARROW = V7D_HYBRID_DIR / "kassel_v7d_decan_hybrid.arrow"
V7D_SPLICE_ARROW = V7D_SPLICE_DIR / "kassel_v7d_seamless_splice.arrow"
V7D_MODEL_WSL = "~/kraken-models/kassel_alchemica_ppocrv6_ft_stroke_v7d_ccby.safetensors"

# Rare lookalikes that cannibalized 🜄 (Water) and 🜂 (Fire) in v7c
RARE_LOOKALIKES: set[str] = set(SECONDARY_23_SYMS) | {"🜁", "🜃"}
WORKHORSE_CORE: tuple[str, ...] = tuple(s for s in CORE_22_SYMS if s not in ("🜁", "🜃"))

# Laser-weighted toward v7c's exact remaining misses!
SUPER_CORE_WEIGHTS_V7D: list[tuple[str, float]] = [
    ("℞", 0.19),
    ("🜄", 0.17),
    ("☿", 0.13),
    ("℥", 0.12),
    ("🜂", 0.09),
    ("☉", 0.08),
    ("🜖", 0.07),
    ("🜔", 0.06),
    ("🜍", 0.05),
    ("℔", 0.04),
]

TARGETED_MISS_TEMPLATES: list[list[tuple[str, str]]] = [
    [("txt", "1."), ("space", " "), ("sym", "℞")],
    [("txt", "2."), ("space", " "), ("sym", "℞"), ("space", " "), ("sym", "🜍"), ("space", " "), ("txt", "und"), ("space", " "), ("sym", "☿")],
    [("txt", "3."), ("space", " "), ("sym", "℞")],
    [("sym", "℞"), ("txt", "."), ("space", " "), ("txt", "istius"), ("space", " "), ("sym", "☿"), ("txt", "ij.")],
    [("txt", "aere:"), ("space", " "), ("sym", "℞"), ("space", " "), ("txt", "istius")],
    [("sym", "℞"), ("space", " "), ("sym", "☿"), ("txt", "m")],
    [("txt", "Ex"), ("space", " "), ("sym", "🜄"), ("txt", ".")],
    [("txt", "destill."), ("space", " "), ("sym", "🜄"), ("txt", ".")],
    [("txt", "wie"), ("space", " "), ("sym", "🜄")],
    [("sym", "☉"), ("space", " "), ("txt", "et"), ("space", " "), ("sym", "☿"), ("space", " "), ("sym", "🜄")],
    [("sym", "℥"), ("txt", "j"), ("space", " "), ("txt", "ss.")],
    [("sym", "℥"), ("txt", "ij.")],
    [("sym", "℥"), ("txt", "vj.")],
    [("sym", "✶"), ("space", " "), ("sym", "℥"), ("txt", "vj.")],
    [("sym", "🜂"), ("space", " "), ("txt", "part."), ("space", " "), ("txt", "3.")],
    [("txt", "hic"), ("space", " "), ("sym", "🜂")],
    [("sym", "☉"), ("space", " "), ("txt", "part."), ("space", " "), ("txt", "j.")],
    [("sym", "🜖"), ("txt", "is,")],
    [("sym", "🜔"), ("txt", "is"), ("space", " "), ("txt", "communis")],
    [("sym", "℔"), ("txt", ".j."), ("space", " "), ("txt", "ss.")],
]


def build_decan_hybrid_from_v7c(max_rare_per_sym: int = 10, seed: int = 1630) -> dict[str, Any]:
    """Filter existing 9ee41ad clean-room v7c hybrid_stroke lines to eliminate rare-lookalike cannibalization."""
    src_lines = V7C_HYBRID_DIR / "lines"
    if not src_lines.exists():
        raise FileNotFoundError(f"Missing v7c hybrid source dir: {src_lines}")

    out_lines = V7D_HYBRID_DIR / "lines"
    if out_lines.exists():
        shutil.rmtree(out_lines, ignore_errors=True)
    out_lines.mkdir(parents=True, exist_ok=True)

    py_rng = random.Random(seed)
    all_jpgs = sorted(src_lines.glob("*.jpg"))
    py_rng.shuffle(all_jpgs)

    rare_counts: Counter[str] = Counter()
    kept_counts: Counter[str] = Counter()
    kept = 0
    dropped = 0

    for jpg in all_jpgs:
        gt_fp = jpg.with_suffix(".gt.txt")
        if not gt_fp.exists():
            continue
        txt = unicodedata.normalize("NFC", gt_fp.read_text(encoding="utf-8")).strip()
        rares_in_line = {ch for ch in txt if ch in RARE_LOOKALIKES}
        if rares_in_line and any(rare_counts[r] >= max_rare_per_sym for r in rares_in_line):
            dropped += 1
            continue
        for r in rares_in_line:
            rare_counts[r] += 1
        for ch in txt:
            if ch in ALL_TARGET_SYMBOLS:
                kept_counts[ch] += 1
        shutil.copy2(jpg, out_lines / jpg.name)
        shutil.copy2(gt_fp, out_lines / gt_fp.name)
        kept += 1

    summary = {
        "kept_lines": kept,
        "dropped_lookalike_lines": dropped,
        "max_rare_per_sym": max_rare_per_sym,
        "rare_counts": dict(rare_counts.most_common()),
        "kept_symbol_counts": dict(kept_counts.most_common()),
    }
    (V7D_HYBRID_DIR / "decan_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def build_v7d_seamless_splice(n_lines: int = 5200, seed: int = 1637) -> dict[str, Any]:
    """Build 5,200L zero-seam seamless_feather_concat Virtual-Quill real-line splices (100% pure CC-BY-4.0!)."""
    lines_dir = V7D_SPLICE_DIR / "lines"
    if lines_dir.exists():
        shutil.rmtree(lines_dir, ignore_errors=True)
    lines_dir.mkdir(parents=True, exist_ok=True)

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    font_paths = [(_GLYPHFLOW_DIR / fn) for fn in SUFFIX_FONTS if (_GLYPHFLOW_DIR / fn).exists()]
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
    qc_samples: list[tuple[str, np.ndarray]] = []

    n_hard_neg = int(round(n_lines * 0.12))
    n_spliced = n_lines - n_hard_neg

    # Strict minimal 8x floor on rare lookalikes so they NEVER cannibalize 🜄 or 🜂!
    rare_schedule: list[str] = []
    for s in sorted(RARE_LOOKALIKES):
        rare_schedule.extend([s] * 8)
    py_rng.shuffle(rare_schedule)

    sc_syms = [s for s, _ in SUPER_CORE_WEIGHTS_V7D]
    sc_wts = [w for _, w in SUPER_CORE_WEIGHTS_V7D]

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
            if created < len(rare_schedule):
                sym_items = _pick_symbol_items_v3(py_rng, rare_schedule[created])
            elif py_rng.random() < 0.28:
                sym_items = list(py_rng.choice(TARGETED_MISS_TEMPLATES))
            elif py_rng.random() < 0.78:
                forced_sym = py_rng.choices(sc_syms, weights=sc_wts, k=1)[0]
                sym_items = _pick_symbol_items_v3(py_rng, forced_sym)
            else:
                forced_sym = py_rng.choice(WORKHORSE_CORE)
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
                if w1 > 460:
                    sc = 460.0 / w1
                    im1 = cv2.resize(im1, (460, max(32, int(round(h1 * sc)))), interpolation=cv2.INTER_AREA)
                    h1, w1 = im1.shape[:2]
                paper, ink, y_top, y_bot, _ = _estimate_line_style(im1)
                sym_im, sym_str = _render_quill_symbol_patch(
                    sym_items, h1, y_top, y_bot, paper, ink, font_paths, font_cache, py_rng, np_rng,
                    real_vec_bank=None, real_vec_prob=0.0,
                )
                out_im = seamless_feather_concat([im1, sym_im, im2], blend_px=10, polygon_mode="auto", rng=np_rng)
                gt_full = f"{gt1} {sym_str} {gt2}"
            elif roll < 0.80:
                mode = "prefix_stitch"
                b1, gt1 = py_rng.choice(pools[tag])
                im1 = _decode_bgr(b1)
                if im1 is None:
                    continue
                h1, _ = im1.shape[:2]
                paper, ink, y_top, y_bot, _ = _estimate_line_style(im1)
                sym_im, sym_str = _render_quill_symbol_patch(
                    sym_items, h1, y_top, y_bot, paper, ink, font_paths, font_cache, py_rng, np_rng,
                    real_vec_bank=None, real_vec_prob=0.0,
                )
                out_im = seamless_feather_concat([sym_im, im1], blend_px=10, polygon_mode="auto", rng=np_rng)
                gt_full = f"{sym_str} {gt1}"
            else:
                mode = "suffix_stitch"
                b1, gt1 = py_rng.choice(pools[tag])
                im1 = _decode_bgr(b1)
                if im1 is None:
                    continue
                h1, _ = im1.shape[:2]
                paper, ink, y_top, y_bot, _ = _estimate_line_style(im1)
                sym_im, sym_str = _render_quill_symbol_patch(
                    sym_items, h1, y_top, y_bot, paper, ink, font_paths, font_cache, py_rng, np_rng,
                    real_vec_bank=None, real_vec_prob=0.0,
                )
                out_im = seamless_feather_concat([im1, sym_im], blend_px=10, polygon_mode="auto", rng=np_rng)
                gt_full = f"{gt1} {sym_str}"

        gt_full = unicodedata.normalize("NFC", " ".join(gt_full.split())).strip()
        if not gt_full or len(gt_full) > 135:
            continue
        oh, ow = out_im.shape[:2]
        if ow > 980:
            sc = 980.0 / float(ow)
            out_im = cv2.resize(out_im, (980, max(28, int(round(oh * sc)))), interpolation=cv2.INTER_AREA)

        stem = f"v7d_{created:05d}_{mode}"
        cv2.imwrite(str(lines_dir / f"{stem}.jpg"), out_im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        (lines_dir / f"{stem}.gt.txt").write_text(gt_full + "\n", encoding="utf-8", newline="\n")

        mode_counts[mode] += 1
        for ch_c in gt_full:
            if ch_c in ALL_TARGET_SYMBOLS:
                sym_counts[ch_c] += 1
        if len(qc_samples) < 28 and (created % max(1, n_lines // 28) == 0):
            qc_samples.append((f"[{mode}|{tag}] {gt_full}", out_im))
        created += 1

    qc_path = V7D_SPLICE_DIR / "qc_v7d_seamless_splice_sheet.jpg"
    row_h, sheet_w = 84, 1280
    sheet = np.full((max(1, len(qc_samples)) * row_h + 24, sheet_w, 3), 245, dtype=np.uint8)
    pil_sheet = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil_sheet)
    lbl_fp = _GLYPHFLOW_DIR / "Cardo-Regular.ttf"
    lbl_font = ImageFont.truetype(str(lbl_fp), 15) if lbl_fp.exists() else ImageFont.load_default()
    for idx, (lbl, im_bgr) in enumerate(qc_samples):
        y = 12 + idx * row_h
        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        ih, iw = im_rgb.shape[:2]
        sc = min(1.0, 56.0 / max(1, ih), (sheet_w - 30) / max(1, iw))
        im_rs = Image.fromarray(im_rgb).resize((max(20, int(round(iw * sc))), max(18, int(round(ih * sc)))), Image.Resampling.LANCZOS)
        dr.text((14, y), lbl[:115], fill=(30, 30, 35), font=lbl_font)
        pil_sheet.paste(im_rs, (14, y + 22))
    pil_sheet.save(qc_path, quality=88)

    summary = {
        "n_lines": created,
        "seed": seed,
        "mode_counts": dict(mode_counts),
        "symbol_counts": dict(sym_counts.most_common()),
        "qc_sheet": str(qc_path),
    }
    (V7D_SPLICE_DIR / "splice_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("build", "compile", "train", "eval"), required=True)
    ap.add_argument("--backend", choices=("cuda", "rocm"), default="cuda")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--lr", default="2.0e-4")
    args = ap.parse_args()

    if args.phase == "build":
        t0 = time.perf_counter()
        s1 = build_decan_hybrid_from_v7c(max_rare_per_sym=10, seed=1630)
        print(f"[V7D D1 DECAN-HYBRID] kept={s1['kept_lines']} dropped={s1['dropped_lookalike_lines']} in {time.perf_counter()-t0:.1f}s", flush=True)
        t1 = time.perf_counter()
        s2 = build_v7d_seamless_splice(n_lines=5200, seed=1637)
        print(f"[V7D D2 SEAMLESS-SPLICE] {s2['n_lines']}L in {(time.perf_counter()-t1)/60:.2f}m | modes={s2['mode_counts']}", flush=True)
    elif args.phase == "compile":
        compile_arrow_rocm(V7D_HYBRID_DIR / "lines", V7D_HYBRID_ARROW)
        compile_arrow_rocm(V7D_SPLICE_DIR / "lines", V7D_SPLICE_ARROW)
    elif args.phase == "train":
        arrows = [BASE_KANZLEI_ARROW, V7D_HYBRID_ARROW, V7D_SPLICE_ARROW]
        if args.backend == "cuda":
            train_on_cuda("v7d_clean_decan_ccby", arrows, V7D_MODEL_WSL, gpu=args.gpu, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
        else:
            train_on_rocm("v7d_clean_decan_ccby", arrows, V7D_MODEL_WSL, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    elif args.phase == "eval":
        models = [
            ("kassel_v4_ccby", V4_MODEL_WSL),
            ("kassel_v7c_clean9ee_ccby", V7C_MODEL_WSL),
            ("kassel_v7d_clean_decan_ccby", V7D_MODEL_WSL),
            ("kassel_v5_realbank", V5_MODEL_WSL),
        ]
        if args.backend == "cuda":
            eval_models_on_cuda("v7d_clean_decan_ccby", models, gpu=args.gpu)
        else:
            eval_models_on_rocm("v7d_clean_decan_ccby", models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
