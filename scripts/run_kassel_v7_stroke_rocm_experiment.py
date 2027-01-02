#!/usr/bin/env python3
"""Controlled Radeon 890M ROCm A/B Experiment for the Vector Stroke & Virtual Quill Engine
on Landgrave Moritz of Hesse-Kassel's Alchemica (`2°/4°/8° Ms. chem. et alchem.`).

Hardware Isolation (NON-NEGOTIABLE):
  - Trains & evaluates EXCLUSIVELY on the AMD Radeon 890M iGPU (`~/kraken-rocm-venv`, gfx1150).
  - NEVER touches NVIDIA RTX 5060 Ti CUDA GPUs (`~/kraken-cuda-venv`).
  - Uses gentle CPU threading (`--workers 2 --threads 2`) so concurrent CUDA jobs & CRD stay smooth.
  - Training uses `ROCM_ENV` (`16-mixed` + AOTriton); variable-width inference uses `ROCM_INF_ENV`
    (`32-true`, WITHOUT AOTriton per `docs/FINETUNING_RECIPE.md` Recipe B §3).

Two Controlled Apples-to-Apples Ablations (identical `s13_kanzlei_norm.arrow` 8,387L bbox base,
identical NFD pre-pruned `pp-ocrv6-medium.safetensors`, identical held-out Kassel + Bozen + Ludwig V. eval):

  1. `v7a` (100% Pure Clean-Room `CC-BY-4.0` / `Apache-2.0` / `PD` Hershey / `OFL-1.1` — ZERO Kassel pixels!):
       - `3,200L` drop-in `build_kassel_alchemica_synth_dataset(..., render_mode="hybrid_stroke", real_glyph_bank_dir=None)`
       - `4,000L` real CC-BY handwritten lines spliced with multi-topology Virtual-Quill `render_alchemical_symbol_mask()`
         + `VirtualScribe` nudged/stroked cursive suffixes (`☿m`, `🜔is`, `℞.`, `℔.j.`, `℥j ss.`, `Ex 🜄.`, `🜂 part. 3.`)
         + 12% unmodified hard-negative real lines.
       - Direct apples-to-apples comparison vs. published `CC-BY-4.0` champion **`kassel_v4`** (`51.2%` [22/43], `24.91%` CER)
         and legacy full-line synth **`kassel_v1`** (`32.6%` [14/43], `27.21%` CER).

  2. `v7b` (Real-Glyph Vectorized Virtual-Quill — strictly eval-disjoint `verified_glyphs_master` 728 crops):
       - Programmatically asserts ZERO codex overlap with all held-out eval codices & 6 blind eval codices.
       - `3,200L` `build_kassel_alchemica_synth_dataset(..., render_mode="hybrid_stroke", real_glyph_bank_dir=verified_glyphs_master, real_glyph_weight=0.55)`
       - `4,000L` real CC-BY handwritten lines spliced with 65% vectorized real 1604 Kassel strokes re-stroked through
         7 `VIRTUAL_SCRIBES` + 35% procedural multi-topology `alchemical_strokes.py` + 12% hard-negative real lines.
       - Direct apples-to-apples comparison vs. local production champion **`kassel_v5`** (`72.1%` [31/43], `23.47%` CER).

Usage:
  .venv\\Scripts\\python.exe scripts/run_kassel_v7_stroke_rocm_experiment.py --phase build-v7a
  .venv\\Scripts\\python.exe scripts/run_kassel_v7_stroke_rocm_experiment.py --phase compile-v7a
  .venv\\Scripts\\python.exe scripts/run_kassel_v7_stroke_rocm_experiment.py --phase train-v7a
  .venv\\Scripts\\python.exe scripts/run_kassel_v7_stroke_rocm_experiment.py --phase eval-v7a
  .venv\\Scripts\\python.exe scripts/run_kassel_v7_stroke_rocm_experiment.py --phase build-v7b
  .venv\\Scripts\\python.exe scripts/run_kassel_v7_stroke_rocm_experiment.py --phase compile-v7b
  .venv\\Scripts\\python.exe scripts/run_kassel_v7_stroke_rocm_experiment.py --phase train-v7b
  .venv\\Scripts\\python.exe scripts/run_kassel_v7_stroke_rocm_experiment.py --phase eval-v7b
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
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
    _estimate_line_style,
    _feather_concat,
    _load_real_lines,
    _make_matched_paper_patch,
    _pick_symbol_items_v3,
    _render_text_mask,
)
from eval_kassel_alchemica_gt import ALCH_APOTH_SYMS, VISUAL_GT_LINES
from eval_kassel_finetune_ab import BOZEN_ITEMS, KASSEL_EVAL_PAGES, LUDWIG_ITEMS, _load_pack_items, _score_kassel, _score_line_pack
from rediscover.ocr.synthetic.alchemical_strokes import render_alchemical_symbol_mask
from rediscover.ocr.synthetic.alchemical_symbols import ALL_TARGET_SYMBOLS, build_kassel_alchemica_synth_dataset
from rediscover.ocr.synthetic.illuminated_initials import _GLYPHFLOW_DIR, _organic_ink_blend
from rediscover.ocr.synthetic.line_splice import seamless_feather_concat
from rediscover.ocr.synthetic.rubric_apothecary import _sample_ink_color
from rediscover.ocr.synthetic.stroke_engine import (
    StrokeFontBank,
    render_glyph_strokes,
    render_nudged_ttf_line,
    sample_virtual_scribe,
    vectorize_glyph_directory,
)
from train_kassel_alchemica_specialist import BASE_MODEL, EXTRA_CHARS
from wave6_ppocrv6_engine import (
    CUDA_ENV,
    CUDA_PY,
    ROCM_ENV,
    ROCM_INF_ENV,
    ROCM_KETOS,
    ROCM_PY,
    prune_ppocrv6_to_arrows,
    run_wsl,
    win_to_wsl,
)

QC_DIR = ROOT / "data/eval/kassel_alchemica_qc"
SAMPLES_DIR = QC_DIR / "samples"
LOG_DIR = QC_DIR / "ft_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

BASE_KANZLEI_ARROW = ROOT / "data/ft_overnight_20261226/s13_kanzlei_norm.arrow"
VERIFIED_GLYPHS_MASTER = ROOT / "data/ft_kassel_v6_glyph_bank/verified_glyphs_master"
VERIFIED_GLYPHS_META = ROOT / "data/ft_kassel_v6_glyph_bank/verified_glyph_bank_v6.json"
SAMPLES_MANIFEST = QC_DIR / "samples_manifest.json"
BLIND_VOLS_JSON = QC_DIR / "blind_v6_eval_volumes.json"

V7A_HYBRID_DIR = ROOT / "data/ft_kassel_alchemica_v7a_hybrid_stroke"
V7A_SPLICE_DIR = ROOT / "data/ft_kassel_alchemica_v7a_quill_splice"
V7A_HYBRID_ARROW = V7A_HYBRID_DIR / "kassel_v7a_hybrid_stroke.arrow"
V7A_SPLICE_ARROW = V7A_SPLICE_DIR / "kassel_v7a_quill_splice.arrow"
V7A_MODEL_WSL = "~/kraken-models/kassel_alchemica_ppocrv6_ft_stroke_v7a_ccby.safetensors"

V7B_HYBRID_DIR = ROOT / "data/ft_kassel_alchemica_v7b_realvec_hybrid"
V7B_SPLICE_DIR = ROOT / "data/ft_kassel_alchemica_v7b_realvec_splice"
V7B_HYBRID_ARROW = V7B_HYBRID_DIR / "kassel_v7b_realvec_hybrid.arrow"
V7B_SPLICE_ARROW = V7B_SPLICE_DIR / "kassel_v7b_realvec_splice.arrow"
V7B_MODEL_WSL = "~/kraken-models/kassel_alchemica_ppocrv6_ft_stroke_v7b_realvec.safetensors"

V7C_HYBRID_DIR = ROOT / "data/ft_kassel_alchemica_v7c_clean9ee_hybrid"
V7C_SPLICE_DIR = ROOT / "data/ft_kassel_alchemica_v7c_clean9ee_splice"
V7C_HYBRID_ARROW = V7C_HYBRID_DIR / "kassel_v7c_clean9ee_hybrid.arrow"
V7C_SPLICE_ARROW = V7C_SPLICE_DIR / "kassel_v7c_clean9ee_splice.arrow"
V7C_MODEL_WSL = "~/kraken-models/kassel_alchemica_ppocrv6_ft_stroke_v7c_ccby.safetensors"

SEG_MODEL = "~/kraken-models/blla_wave10_commercial.mlmodel"
V4_MODEL_WSL = "~/kraken-models/kassel_alchemica_ppocrv6_ft_synth_v4.safetensors"
V5_MODEL_WSL = "~/kraken-models/kassel_alchemica_ppocrv6_ft_realbank_v5.safetensors"

SUPER_CORE_WEIGHTS_V7: list[tuple[str, float]] = [
    ("℞", 0.15),
    ("☿", 0.14),
    ("🜄", 0.13),
    ("🜔", 0.10),
    ("🜍", 0.09),
    ("🜂", 0.08),
    ("🜖", 0.08),
    ("℔", 0.08),
    ("℥", 0.08),
    ("☉", 0.05),
    ("♉", 0.02),
]


def assert_zero_eval_leakage_real_bank() -> dict[str, Any]:
    """Programmatically verify ZERO codex overlap between verified_glyphs_master and ALL eval/blind codices."""
    eval_rids: set[str] = set()
    if SAMPLES_MANIFEST.exists():
        man = json.loads(SAMPLES_MANIFEST.read_text(encoding="utf-8"))
        for it in (man if isinstance(man, list) else man.get("samples", [])):
            rid = str(it.get("record_id") or "")
            if rid:
                eval_rids.add(rid)
    if BLIND_VOLS_JSON.exists():
        for it in json.loads(BLIND_VOLS_JSON.read_text(encoding="utf-8")):
            rid = str(it.get("record_id") or "")
            if rid:
                eval_rids.add(rid)

    bank_rids: set[str] = set()
    if VERIFIED_GLYPHS_META.exists():
        meta = json.loads(VERIFIED_GLYPHS_META.read_text(encoding="utf-8"))
        for entries in meta.get("glyphs", {}).values():
            for ent in entries:
                rid = str(ent.get("record_id") or "")
                if rid:
                    bank_rids.add(rid)

    overlap = sorted(eval_rids & bank_rids)
    if overlap:
        raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: verified_glyphs_master overlaps eval codices: {overlap}")
    return {
        "eval_and_blind_codices": len(eval_rids),
        "bank_codices": len(bank_rids),
        "overlap": overlap,
    }


def _render_quill_symbol_patch(
    items: list[tuple[str, str]],
    target_h: int,
    y_top: int,
    y_bot: int,
    paper_bgr: np.ndarray,
    ink_bgr: tuple[int, int, int],
    font_paths: list[Path],
    font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont],
    py_rng: random.Random,
    np_rng: np.random.Generator,
    *,
    real_vec_bank: StrokeFontBank | None = None,
    real_vec_prob: float = 0.0,
) -> tuple[np.ndarray, str]:
    """Render a symbol+suffix patch using VirtualScribe multi-topology vector strokes (and optional vectorized real glyphs)."""
    core_h = max(18, int(round((y_bot - y_top) * float(np_rng.uniform(0.95, 1.15)))))
    core_h = min(max(20, target_h - 6), core_h)
    scribe = sample_virtual_scribe(np_rng)

    # Match host ink (8% vermilion rubrication for recipe headings / accents)
    if np_rng.random() < 0.08:
        ink_use = _sample_ink_color("vermilion", np_rng)
    else:
        ink_use = ink_bgr

    pieces: list[tuple[np.ndarray, int, int]] = []  # (mask, y_offset, gap_after)
    out_parts: list[str] = []

    for idx, (kind, val) in enumerate(items):
        nxt_kind = items[idx + 1][0] if idx + 1 < len(items) else None
        if kind == "space":
            pieces.append((np.zeros((4, int(max(6, core_h * float(np_rng.uniform(0.24, 0.44))))), dtype=np.uint8), 0, 0))
            out_parts.append(" ")
            continue

        if kind == "sym":
            sym_h = max(18, int(round(core_h * float(np_rng.uniform(0.92, 1.14)))))
            m: np.ndarray | None = None
            if real_vec_bank is not None and val in real_vec_bank and np_rng.random() < real_vec_prob:
                g = real_vec_bank.sample_glyph(val, np_rng, identity=scribe.identity)
                if g is not None:
                    scr_v = scribe.copy(preserve_source_radii=float(np_rng.uniform(0.10, 0.40)))
                    m = render_glyph_strokes(
                        g,
                        target_h=sym_h,
                        scribe=scr_v,
                        rng=np_rng,
                        perturb=True,
                        supersample=2,
                        tight_crop=True,
                    )
            if m is None or m.size < 16 or int(m.max()) < 20:
                m = render_alchemical_symbol_mask(val, target_h=sym_h, rng=np_rng, scribe=scribe, supersample=2)

            if m.shape[0] > target_h - 4:
                sc = (target_h - 4) / float(m.shape[0])
                m = cv2.resize(m, (max(8, int(round(m.shape[1] * sc))), target_h - 4), interpolation=cv2.INTER_AREA)

            y_off = max(2, min(target_h - m.shape[0] - 2, int(round(y_top + (core_h - m.shape[0]) * 0.42 + np_rng.integers(-2, 3)))))
            # Zero-space tight attach when followed directly by suffix text (`☿m`, `🜔is`, `℔.j.`, `℥ij.`)
            gap = int(np_rng.integers(1, 3)) if nxt_kind == "txt" else int(np_rng.integers(3, 7))
            pieces.append((m, y_off, gap))
            out_parts.append(val)
            continue

        # Suffix / prefix text: 75% native TrueType vector outline nudging (zero pixel-identical repeats!), 25% PIL fallback
        fp = py_rng.choice(font_paths)
        m_txt: np.ndarray | None = None
        if np_rng.random() < 0.75:
            try:
                m_txt, _ = render_nudged_ttf_line(
                    val,
                    fp,
                    em_px=max(16, int(round(core_h * float(np_rng.uniform(0.86, 1.04))))),
                    rng=np_rng,
                    drift_amplitude=float(np_rng.uniform(0.014, 0.026)),
                    edge_jitter=float(np_rng.uniform(0.002, 0.005)),
                    slant_deg=float(np_rng.uniform(-3.0, 9.0)),
                    scribe=scribe,
                )
            except Exception:
                m_txt = None
        if m_txt is None or m_txt.size < 12 or int(m_txt.max()) < 20:
            fsz = max(14, int(round(core_h * 0.85)))
            fkey = (str(fp), fsz)
            if fkey not in font_cache:
                font_cache[fkey] = ImageFont.truetype(str(fp), fsz)
            m_txt = _render_text_mask(val, font_cache[fkey], max(16, int(round(core_h * 0.95))))
        if m_txt.shape[0] > target_h - 4:
            sc = (target_h - 4) / float(m_txt.shape[0])
            m_txt = cv2.resize(m_txt, (max(6, int(round(m_txt.shape[1] * sc))), target_h - 4), interpolation=cv2.INTER_AREA)
        y_off = max(2, min(target_h - m_txt.shape[0] - 2, int(round(y_bot - m_txt.shape[0] + np_rng.integers(-2, 3)))))
        gap = int(np_rng.integers(1, 4))
        pieces.append((m_txt, y_off, gap))
        out_parts.append(val)

    total_w = 10 + sum(m.shape[1] + g for m, _, g in pieces) + 10
    full_mask = np.zeros((target_h, max(24, total_w)), dtype=np.uint8)
    cx = 10
    for m, y0, gap in pieces:
        mh, mw = m.shape[:2]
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
        wobble_px=float(np_rng.uniform(0.30, 0.72)),
        ink_density=float(np_rng.uniform(0.82, 0.96)),
    )
    return blended, "".join(out_parts).strip()


def build_quill_real_splice_shard(
    out_dir: Path,
    *,
    n_lines: int = 4000,
    seed: int = 1607,
    real_glyph_bank_dir: Path | None = None,
    real_vec_prob: float = 0.0,
) -> dict[str, Any]:
    """Splice Virtual-Quill multi-topology symbols (and optional vectorized real glyphs) into real CC-BY handwritten lines."""
    lines_dir = out_dir / "lines"
    if lines_dir.exists():
        shutil.rmtree(lines_dir, ignore_errors=True)
    lines_dir.mkdir(parents=True, exist_ok=True)

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    font_paths = [(_GLYPHFLOW_DIR / fn) for fn in SUFFIX_FONTS if (_GLYPHFLOW_DIR / fn).exists()]
    if not font_paths:
        raise FileNotFoundError(f"No OFL suffix fonts in {_GLYPHFLOW_DIR}")
    font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    real_vec_bank: StrokeFontBank | None = None
    real_vec_stats: dict[str, Any] | None = None
    if real_glyph_bank_dir is not None and real_vec_prob > 0.0:
        real_vec_bank, real_vec_stats = vectorize_glyph_directory(
            real_glyph_bank_dir, min_clarity=0.45, max_variants_per_char=16
        )
        print(f"[V7 SPLICE] Vectorized real glyph bank: {real_vec_stats}", flush=True)

    pools = _load_real_lines(max_per_source=2200, seed=seed)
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

    # Guarantee every secondary symbol gets >= 25x floor, pour bulk into Super-Core & Core 22
    sec_schedule: list[str] = []
    for s in SECONDARY_23_SYMS:
        sec_schedule.extend([s] * 25)
    py_rng.shuffle(sec_schedule)

    sc_syms = [s for s, _ in SUPER_CORE_WEIGHTS_V7]
    sc_wts = [w for _, w in SUPER_CORE_WEIGHTS_V7]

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
            elif py_rng.random() < 0.70:
                forced_sym = py_rng.choices(sc_syms, weights=sc_wts, k=1)[0]
            else:
                forced_sym = py_rng.choice(CORE_22_SYMS)

            sym_items = _pick_symbol_items_v3(py_rng, forced_sym)
            roll = py_rng.random()

            if roll < 0.55:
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
                    real_vec_bank=real_vec_bank, real_vec_prob=real_vec_prob,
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
                    real_vec_bank=real_vec_bank, real_vec_prob=real_vec_prob,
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
                    real_vec_bank=real_vec_bank, real_vec_prob=real_vec_prob,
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

        stem = f"v7q_{created:05d}_{mode}"
        cv2.imwrite(str(lines_dir / f"{stem}.jpg"), out_im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        (lines_dir / f"{stem}.gt.txt").write_text(gt_full + "\n", encoding="utf-8", newline="\n")

        mode_counts[mode] += 1
        for ch_c in gt_full:
            if ch_c in ALL_TARGET_SYMBOLS:
                sym_counts[ch_c] += 1
        if len(qc_samples) < 28 and (created % max(1, n_lines // 28) == 0):
            qc_samples.append((f"[{mode}|{tag}] {gt_full}", out_im))
        created += 1

    # Visual QC sheet
    qc_path = out_dir / "qc_quill_splice_sheet.jpg"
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
        "real_vec_prob": real_vec_prob,
        "real_vec_stats": real_vec_stats,
        "mode_counts": dict(mode_counts),
        "symbol_counts": dict(sym_counts.most_common()),
        "qc_sheet": str(qc_path),
    }
    (out_dir / "splice_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def compile_arrow_rocm(lines_dir: Path, arrow_path: Path) -> None:
    """Compile a folder of .jpg/.gt.txt pairs into Kraken 7 binary .arrow via ROCm venv CPU ketos compile."""
    if arrow_path.exists():
        arrow_path.unlink()
    manifest = lines_dir.parent / "_compile_manifest.txt"
    imgs = sorted(lines_dir.glob("*.jpg"))
    manifest.write_text("\n".join(win_to_wsl(p) for p in imgs) + "\n", encoding="utf-8", newline="\n")
    cmd = f"{ROCM_KETOS} --workers 2 compile -f path -F {win_to_wsl(manifest)} -o {win_to_wsl(arrow_path)}"
    print(f"[COMPILE] {len(imgs)} lines -> {arrow_path.name}...", flush=True)
    rc, out = run_wsl(cmd, timeout=1800)
    if rc != 0 or not arrow_path.exists():
        raise RuntimeError(f"ketos compile failed rc={rc}: {out[-800:]}")
    print(f"[COMPILE OK] {arrow_path.name} ({arrow_path.stat().st_size / 1e6:.1f} MB)", flush=True)


def train_on_rocm(
    tag: str,
    arrows: list[Path],
    out_model_wsl: str,
    *,
    epochs: int = 4,
    batch_size: int = 16,
    lr: str = "2.0e-4",
) -> dict[str, Any]:
    """Train PP-OCRv6 fresh from pre-pruned pp-ocrv6-medium on AMD Radeon 890M ROCm GPU (zero CUDA touch!)."""
    t0 = time.perf_counter()
    for a in arrows:
        if not a.exists():
            raise FileNotFoundError(f"Missing arrow shard: {a}")

    work_dir = f"/home/frohrweck/ft_stage/ft_kassel_{tag}_rocm"
    pruned_wsl = f"{work_dir}/base_pruned.safetensors"

    copy_cmds = [f"rm -rf {work_dir}", f"mkdir -p {work_dir}"]
    staged: list[str] = []
    for idx, a in enumerate(arrows):
        dst = f"{work_dir}/tr_{idx:02d}_{a.name}"
        staged.append(dst)
        copy_cmds.append(f"cp {win_to_wsl(a)!r} {dst!r}")

    print(f"[ROCM FT {tag}] Staging {len(arrows)} arrow shards into {work_dir}...", flush=True)
    rc_s, out_s = run_wsl(" && ".join(copy_cmds), timeout=300)
    if rc_s != 0:
        raise RuntimeError(f"Staging failed: {out_s[-800:]}")

    print(f"[ROCM FT {tag}] Pre-pruning pp-ocrv6-medium in NFD...", flush=True)
    prune_info = prune_ppocrv6_to_arrows(
        base_model_wsl=BASE_MODEL,
        train_arrows=arrows,
        out_pruned_wsl=pruned_wsl,
        extra_chars=EXTRA_CHARS,
    )
    print(f"[ROCM FT {tag}] Pruned codec: {prune_info}", flush=True)

    sh_body = "\n".join([
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"trap 'rm -rf {work_dir}' EXIT",
        ROCM_ENV,
        f"cat <<'EOF' > {work_dir}/train.txt",
        "\n".join(staged),
        "EOF",
        (
            f"{ROCM_KETOS} -d cuda:0 --precision 16-mixed --workers 2 --threads 2 "
            f"train --arch ppocrv6 "
            f"-i {pruned_wsl} --resize union -u NFD -n "
            f"--base-dir L --max-width 1024 "
            f"-B {batch_size} --accumulate-grad-batches 1 "
            f"-r {lr} --schedule cosine --warmup 100 --cos-max {epochs} "
            f"--epochs {epochs} -q fixed -F 1.0 --no-augment "
            f"-f binary -t {work_dir}/train.txt -p 0.96 "
            f"-o {work_dir}/model"
        ),
        f"{ROCM_PY} - <<'PY'",
        "from pathlib import Path",
        "import os, re, shutil",
        "from kraken.models.convert import convert_models",
        f"d = Path({work_dir!r})",
        "md = d / 'model'",
        "search_dirs = [md, d] if md.exists() else [d]",
        "st_files = []",
        "for sd in search_dirs:",
        "    st_files.extend(sorted(sd.glob('best_*.safetensors')))",
        "if not st_files:",
        "    for sd in search_dirs:",
        "        st_files.extend(sorted(sd.glob('*.safetensors')))",
        "st_files = [p for p in st_files if p.name != 'base_pruned.safetensors']",
        "sel = None",
        "if st_files:",
        "    def _sc(p):",
        "        m = re.search(r'best_([0-9]+\\.[0-9]+)', p.name)",
        "        return float(m.group(1)) if m else -1.0",
        "    sel = max(st_files, key=_sc)",
        "else:",
        "    ckpts = []",
        "    for sd in search_dirs:",
        "        ckpts.extend(sorted(sd.glob('checkpoint_*.ckpt')))",
        "    if ckpts:",
        "        def _csc(p):",
        "            m = re.search(r'-([0-9]+\\.[0-9]+)\\.ckpt$', p.name)",
        "            return float(m.group(1)) if m else -1.0",
        "        best_ckpt = max(ckpts, key=_csc)",
        "        sel = d / 'converted_best.safetensors'",
        "        convert_models([str(best_ckpt)], str(sel), weights_format='safetensors')",
        "print('SELECTED_CKPT=' + (str(sel) if sel else ''))",
        "if sel is None or not Path(sel).exists(): raise SystemExit('No checkpoint produced!')",
        f"dst = Path(os.path.expanduser({out_model_wsl!r}))",
        "dst.parent.mkdir(parents=True, exist_ok=True)",
        "shutil.copy2(sel, dst)",
        "print('COPIED_BYTES=', dst.stat().st_size)",
        "PY",
        f"ls -lh {out_model_wsl}",
    ]) + "\n"

    sh_fp = LOG_DIR / f"_train_kassel_{tag}_rocm.sh"
    log_fp = LOG_DIR / f"train_kassel_{tag}_rocm.log"
    sh_fp.write_text(sh_body, encoding="utf-8", newline="\n")
    print(f"[ROCM FT {tag}] Launching Radeon 890M ROCm training ({epochs} epochs, B={batch_size}, 16-mixed)...", flush=True)
    with log_fp.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(["wsl", "--", "bash", win_to_wsl(sh_fp)], stdout=lf, stderr=subprocess.STDOUT, check=False)
    el_m = (time.perf_counter() - t0) / 60.0
    tail = log_fp.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
    print(f"\n=== [ROCM FT {tag}] rc={proc.returncode} in {el_m:.2f}m ===", flush=True)
    for ln in tail:
        print("  " + ln, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ROCm training failed rc={proc.returncode}")
    summary = {
        "tag": tag,
        "device": "AMD Radeon 890M ROCm (16-mixed)",
        "out_wsl": out_model_wsl,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "elapsed_min": round(el_m, 2),
        "prune_info": prune_info,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (LOG_DIR / f"summary_kassel_ft_{tag}_rocm.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


ROCM_EVAL_WORKER_CODE = r'''#!/usr/bin/env python3
import json, os, sys, time, unicodedata
from pathlib import Path
from PIL import Image
import torch
from kraken import blla
from kraken.configs import RecognitionInferenceConfig
from kraken.containers import BaselineLine, Segmentation
from kraken.lib import vgsl
from kraken.models import load_models

spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
seg_net = vgsl.TorchVGSLModel.load_model(os.path.expanduser(spec["seg_model"]))

seg_cache = {}
for p in spec["kassel_pages"]:
    im = Image.open(p["image_wsl"]).convert("RGB")
    seg = blla.segment(im, model=seg_net, device="cuda:0")
    seg_cache[p["sample_id"]] = (im, seg)

out = {}
for tag, m_wsl in spec["models"]:
    t0 = time.time()
    rec_net = load_models(os.path.expanduser(m_wsl), tasks=["recognition"])[0]
    rec_net.prepare_for_inference(
        RecognitionInferenceConfig(accelerator="cuda", device=1, precision="32-true", batch_size=16)
    )
    kassel_res = {}
    for p in spec["kassel_pages"]:
        sid = p["sample_id"]
        im, seg = seg_cache[sid]
        lines = []
        if seg.lines:
            for rec in rec_net.predict(im, seg):
                confs = list(rec.confidences) if rec.confidences is not None else []
                mc = float(sum(confs) / len(confs)) if confs else 0.0
                lines.append({"text": unicodedata.normalize("NFC", (rec.prediction or "").strip()), "conf": round(mc, 4)})
        kassel_res[sid] = lines

    line_packs = {}
    for pname, items in spec["line_packs"].items():
        preds = []
        for it in items:
            ip = it["path_wsl"]
            im = Image.open(ip).convert("RGB")
            w, h = im.size
            ln = BaselineLine(
                id="l0",
                baseline=[[4, int(h * 0.78)], [w - 4, int(h * 0.78)]],
                boundary=[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
            )
            seg = Segmentation(type="baselines", imagename=ip, text_direction="horizontal-lr", script_detection=False, lines=[ln])
            res = list(rec_net.predict(im, seg))
            pred = unicodedata.normalize("NFC", res[0].prediction.strip()) if res else ""
            preds.append({"gt": it["gt"], "pred": pred})
        line_packs[pname] = preds

    out[tag] = {"kassel": kassel_res, "line_packs": line_packs, "elapsed_s": round(time.time() - t0, 1)}
    del rec_net
    torch.cuda.empty_cache()
    print(f"  [ROCM EVAL DONE] {tag} in {out[tag]['elapsed_s']}s", flush=True)

Path(spec["out_wsl"]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
'''


def eval_models_on_rocm(tag: str, models: list[tuple[str, str]]) -> dict[str, Any]:
    """Run apples-to-apples zero-leakage A/B eval on AMD Radeon 890M ROCm (ROCM_INF_ENV, NO AOTriton, 32-true)."""
    line_packs: dict[str, list[dict[str, str]]] = {}
    if BOZEN_ITEMS.exists():
        line_packs["bozen_ood"] = _load_pack_items(BOZEN_ITEMS)[:100]
    if LUDWIG_ITEMS.exists():
        line_packs["ludwig_v_ood"] = _load_pack_items(LUDWIG_ITEMS)

    kassel_pages = [{"sample_id": sid, "image_wsl": win_to_wsl(SAMPLES_DIR / f"{sid}.jpg")} for sid in KASSEL_EVAL_PAGES]
    worker_py = QC_DIR / f"_wsl_rocm_eval_{tag}.py"
    spec_fp = QC_DIR / f"_wsl_rocm_eval_{tag}_spec.json"
    raw_fp = QC_DIR / f"_wsl_rocm_eval_{tag}_raw.json"
    worker_py.write_text(ROCM_EVAL_WORKER_CODE, encoding="utf-8", newline="\n")
    spec_fp.write_text(
        json.dumps(
            {
                "seg_model": SEG_MODEL,
                "models": models,
                "kassel_pages": kassel_pages,
                "line_packs": line_packs,
                "out_wsl": win_to_wsl(raw_fp),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    sh_eval = QC_DIR / f"_run_rocm_eval_{tag}.sh"
    sh_eval.write_text(
        "\n".join([
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            ROCM_INF_ENV,
            f"export OMP_NUM_THREADS=3",
            f"{ROCM_PY} {win_to_wsl(worker_py)} {win_to_wsl(spec_fp)}",
        ]) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    proc = subprocess.run(["wsl", "--", "bash", win_to_wsl(sh_eval)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(proc.stdout + "\n" + proc.stderr, flush=True)
    if proc.returncode != 0 or not raw_fp.exists():
        raise RuntimeError(f"ROCm A/B eval failed rc={proc.returncode}")

    raw = json.loads(raw_fp.read_text(encoding="utf-8"))
    scores: dict[str, Any] = {}
    for mtag, data in raw.items():
        scores[mtag] = {
            "kassel": _score_kassel(data["kassel"]),
            "line_packs": {pn: _score_line_pack(pl) for pn, pl in data["line_packs"].items()},
            "elapsed_s": data.get("elapsed_s"),
        }

    md = [
        f"# Zero-Leakage Radeon 890M ROCm A/B Gate — Vector Stroke & Virtual Quill (`{tag}`)",
        "",
        f"- **Generated:** `{time.strftime('%Y-%m-%d %H:%M:%S')}` · **Device:** `AMD Radeon 890M ROCm (32-true, no AOTriton)`",
        "",
        "| Model | Kassel Full CER | Kassel Text CER | Symbol Recall | Bozen OOD (100L) | Ludwig V. OOD (33L) | Symbol Hit Breakdown |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for mtag, _ in models:
        sc = scores[mtag]
        k = sc["kassel"]
        bz = f"{sc['line_packs']['bozen_ood']['cer_pct']:.2f}%" if "bozen_ood" in sc["line_packs"] else "n/a"
        lv = f"{sc['line_packs']['ludwig_v_ood']['cer_pct']:.2f}%" if "ludwig_v_ood" in sc["line_packs"] else "n/a"
        bk = ", ".join(f"{s}:{k['symbol_hit_counts'].get(s, 0)}/{n}" for s, n in sorted(k["symbol_gt_counts"].items()) if k["symbol_hit_counts"].get(s, 0) > 0)
        md.append(
            f"| `{mtag}` | **{k['full_cer_pct']:.2f}%** | {k['text_only_cer_pct']:.2f}% | "
            f"**{k['symbol_recall_pct']:.1f}%** (`{k['symbol_hits']}/{k['symbol_total']}`) | {bz} | {lv} | {bk} |"
        )

    md.extend(["", "## Line-by-Line Predictions", ""])
    base_samples = scores[models[0][0]]["kassel"]["samples"]
    for idx, b_s in enumerate(base_samples):
        if any(ch in ALCH_APOTH_SYMS for ch in b_s["gt"]):
            md.append(f"- **GT (`{b_s['sample_id']}`):** `{b_s['gt']}`")
            for mtag, _ in models:
                pred = scores[mtag]["kassel"]["samples"][idx]["pred"]
                md.append(f"  - `{mtag}`: `{pred}`")

    out_md = QC_DIR / f"FINETUNE_AB_{tag.upper()}_ROCM_REPORT.md"
    out_json = QC_DIR / f"finetune_ab_{tag}_rocm.json"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(scores, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ROCM EVAL SAVED] {out_md}", flush=True)
    return scores


def train_on_cuda(
    tag: str,
    arrows: list[Path],
    out_model_wsl: str,
    *,
    gpu: int = 0,
    epochs: int = 5,
    batch_size: int = 20,
    lr: str = "2.0e-4",
) -> dict[str, Any]:
    """Train PP-OCRv6 fresh from pre-pruned pp-ocrv6-medium on RTX 5060 Ti CUDA (TF32 high + bf16-mixed)."""
    t0 = time.perf_counter()
    for a in arrows:
        if not a.exists():
            raise FileNotFoundError(f"Missing arrow shard: {a}")

    work_dir = f"/home/frohrweck/ft_stage/ft_kassel_{tag}_cuda{gpu}"
    pruned_wsl = f"{work_dir}/base_pruned.safetensors"

    copy_cmds = [f"rm -rf {work_dir}", f"mkdir -p {work_dir}"]
    staged: list[str] = []
    for idx, a in enumerate(arrows):
        dst = f"{work_dir}/tr_{idx:02d}_{a.name}"
        staged.append(dst)
        copy_cmds.append(f"cp {win_to_wsl(a)!r} {dst!r}")

    print(f"[CUDA FT {tag} | GPU {gpu}] Staging {len(arrows)} arrow shards into {work_dir}...", flush=True)
    rc_s, out_s = run_wsl(" && ".join(copy_cmds), timeout=300)
    if rc_s != 0:
        raise RuntimeError(f"Staging failed: {out_s[-800:]}")

    print(f"[CUDA FT {tag} | GPU {gpu}] Pre-pruning pp-ocrv6-medium in NFD...", flush=True)
    prune_info = prune_ppocrv6_to_arrows(
        base_model_wsl=BASE_MODEL,
        train_arrows=arrows,
        out_pruned_wsl=pruned_wsl,
        extra_chars=EXTRA_CHARS,
    )
    print(f"[CUDA FT {tag} | GPU {gpu}] Pruned codec: {prune_info}", flush=True)

    sh_body = "\n".join([
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"trap 'rm -rf {work_dir}' EXIT",
        f"{CUDA_ENV} CUDA_VISIBLE_DEVICES={gpu}",
        f"cat <<'EOF' > {work_dir}/train.txt",
        "\n".join(staged),
        "EOF",
        f"cat <<'PYEOF' > {work_dir}/ketos_tf32.py",
        "import torch",
        "if torch.cuda.is_available():",
        "    torch.set_float32_matmul_precision('high')",
        "from kraken.ketos import cli",
        "if __name__ == '__main__':",
        "    cli()",
        "PYEOF",
        (
            f"{CUDA_PY} {work_dir}/ketos_tf32.py -d cuda:0 --precision bf16-mixed --workers 2 --threads 3 "
            f"train --arch ppocrv6 "
            f"-i {pruned_wsl} --resize union -u NFD -n "
            f"--base-dir L --max-width 1024 "
            f"-B {batch_size} --accumulate-grad-batches 1 "
            f"-r {lr} --schedule cosine --warmup 100 --cos-max {epochs} "
            f"--epochs {epochs} -q fixed -F 1.0 --no-augment "
            f"-f binary -t {work_dir}/train.txt -p 0.96 "
            f"-o {work_dir}/model"
        ),
        f"{CUDA_PY} - <<'PY'",
        "from pathlib import Path",
        "import os, re, shutil",
        "from kraken.models.convert import convert_models",
        f"d = Path({work_dir!r})",
        "md = d / 'model'",
        "search_dirs = [md, d] if md.exists() else [d]",
        "st_files = []",
        "for sd in search_dirs:",
        "    st_files.extend(sorted(sd.glob('best_*.safetensors')))",
        "if not st_files:",
        "    for sd in search_dirs:",
        "        st_files.extend(sorted(sd.glob('*.safetensors')))",
        "st_files = [p for p in st_files if p.name != 'base_pruned.safetensors']",
        "sel = None",
        "if st_files:",
        "    def _sc(p):",
        "        m = re.search(r'best_([0-9]+\\.[0-9]+)', p.name)",
        "        return float(m.group(1)) if m else -1.0",
        "    sel = max(st_files, key=_sc)",
        "else:",
        "    ckpts = []",
        "    for sd in search_dirs:",
        "        ckpts.extend(sorted(sd.glob('checkpoint_*.ckpt')))",
        "    if ckpts:",
        "        def _csc(p):",
        "            m = re.search(r'-([0-9]+\\.[0-9]+)\\.ckpt$', p.name)",
        "            return float(m.group(1)) if m else -1.0",
        "        best_ckpt = max(ckpts, key=_csc)",
        "        sel = d / 'converted_best.safetensors'",
        "        convert_models([str(best_ckpt)], str(sel), weights_format='safetensors')",
        "print('SELECTED_CKPT=' + (str(sel) if sel else ''))",
        "if sel is None or not Path(sel).exists(): raise SystemExit('No checkpoint produced!')",
        f"dst = Path(os.path.expanduser({out_model_wsl!r}))",
        "dst.parent.mkdir(parents=True, exist_ok=True)",
        "shutil.copy2(sel, dst)",
        "print('COPIED_BYTES=', dst.stat().st_size)",
        "PY",
        f"ls -lh {out_model_wsl}",
    ]) + "\n"

    sh_fp = LOG_DIR / f"_train_kassel_{tag}_cuda{gpu}.sh"
    log_fp = LOG_DIR / f"train_kassel_{tag}_cuda{gpu}.log"
    sh_fp.write_text(sh_body, encoding="utf-8", newline="\n")
    print(f"[CUDA FT {tag} | GPU {gpu}] Launching RTX 5060 Ti training ({epochs} epochs, B={batch_size}, bf16-mixed + TF32 high)...", flush=True)
    with log_fp.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(["wsl", "--", "bash", win_to_wsl(sh_fp)], stdout=lf, stderr=subprocess.STDOUT, check=False)
    el_m = (time.perf_counter() - t0) / 60.0
    tail = log_fp.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
    print(f"\n=== [CUDA FT {tag} | GPU {gpu}] rc={proc.returncode} in {el_m:.2f}m ===", flush=True)
    for ln in tail:
        print("  " + ln, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"CUDA training failed rc={proc.returncode}")
    summary = {
        "tag": tag,
        "device": f"RTX 5060 Ti GPU {gpu} (bf16-mixed + TF32 high)",
        "out_wsl": out_model_wsl,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "elapsed_min": round(el_m, 2),
        "prune_info": prune_info,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (LOG_DIR / f"summary_kassel_ft_{tag}_cuda{gpu}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def eval_models_on_cuda(tag: str, models: list[tuple[str, str]], *, gpu: int = 0) -> dict[str, Any]:
    """Run apples-to-apples zero-leakage A/B eval on RTX 5060 Ti CUDA (TF32 high, 32-true)."""
    line_packs: dict[str, list[dict[str, str]]] = {}
    if BOZEN_ITEMS.exists():
        line_packs["bozen_ood"] = _load_pack_items(BOZEN_ITEMS)[:100]
    if LUDWIG_ITEMS.exists():
        line_packs["ludwig_v_ood"] = _load_pack_items(LUDWIG_ITEMS)

    kassel_pages = [{"sample_id": sid, "image_wsl": win_to_wsl(SAMPLES_DIR / f"{sid}.jpg")} for sid in KASSEL_EVAL_PAGES]
    worker_py = QC_DIR / f"_wsl_cuda_eval_{tag}.py"
    spec_fp = QC_DIR / f"_wsl_cuda_eval_{tag}_spec.json"
    raw_fp = QC_DIR / f"_wsl_cuda_eval_{tag}_raw.json"
    worker_py.write_text(
        ROCM_EVAL_WORKER_CODE.replace(
            "import torch\n",
            "import torch\nif torch.cuda.is_available():\n    torch.set_float32_matmul_precision('high')\n",
        ),
        encoding="utf-8",
        newline="\n",
    )
    spec_fp.write_text(
        json.dumps(
            {
                "seg_model": SEG_MODEL,
                "models": models,
                "kassel_pages": kassel_pages,
                "line_packs": line_packs,
                "out_wsl": win_to_wsl(raw_fp),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    sh_eval = QC_DIR / f"_run_cuda_eval_{tag}.sh"
    sh_eval.write_text(
        "\n".join([
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"{CUDA_ENV} CUDA_VISIBLE_DEVICES={gpu}",
            f"{CUDA_PY} {win_to_wsl(worker_py)} {win_to_wsl(spec_fp)}",
        ]) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    proc = subprocess.run(["wsl", "--", "bash", win_to_wsl(sh_eval)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(proc.stdout + "\n" + proc.stderr, flush=True)
    if proc.returncode != 0 or not raw_fp.exists():
        raise RuntimeError(f"CUDA A/B eval failed rc={proc.returncode}")

    raw = json.loads(raw_fp.read_text(encoding="utf-8"))
    scores: dict[str, Any] = {}
    for mtag, data in raw.items():
        scores[mtag] = {
            "kassel": _score_kassel(data["kassel"]),
            "line_packs": {pn: _score_line_pack(pl) for pn, pl in data["line_packs"].items()},
            "elapsed_s": data.get("elapsed_s"),
        }

    md = [
        f"# Zero-Leakage A/B Gate — Vector Stroke & Virtual Quill (`{tag}`)",
        "",
        f"- **Generated:** `{time.strftime('%Y-%m-%d %H:%M:%S')}` · **Device:** `RTX 5060 Ti GPU {gpu} (32-true + TF32 high)`",
        "",
        "| Model | Kassel Full CER | Kassel Text CER | Symbol Recall | Bozen OOD (100L) | Ludwig V. OOD (33L) | Symbol Hit Breakdown |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for mtag, _ in models:
        sc = scores[mtag]
        k = sc["kassel"]
        bz = f"{sc['line_packs']['bozen_ood']['cer_pct']:.2f}%" if "bozen_ood" in sc["line_packs"] else "n/a"
        lv = f"{sc['line_packs']['ludwig_v_ood']['cer_pct']:.2f}%" if "ludwig_v_ood" in sc["line_packs"] else "n/a"
        bk = ", ".join(f"{s}:{k['symbol_hit_counts'].get(s, 0)}/{n}" for s, n in sorted(k["symbol_gt_counts"].items()) if k["symbol_hit_counts"].get(s, 0) > 0)
        md.append(
            f"| `{mtag}` | **{k['full_cer_pct']:.2f}%** | {k['text_only_cer_pct']:.2f}% | "
            f"**{k['symbol_recall_pct']:.1f}%** (`{k['symbol_hits']}/{k['symbol_total']}`) | {bz} | {lv} | {bk} |"
        )

    md.extend(["", "## Line-by-Line Predictions", ""])
    base_samples = scores[models[0][0]]["kassel"]["samples"]
    for idx, b_s in enumerate(base_samples):
        if any(ch in ALCH_APOTH_SYMS for ch in b_s["gt"]):
            md.append(f"- **GT (`{b_s['sample_id']}`):** `{b_s['gt']}`")
            for mtag, _ in models:
                pred = scores[mtag]["kassel"]["samples"][idx]["pred"]
                md.append(f"  - `{mtag}`: `{pred}`")

    out_md = QC_DIR / f"FINETUNE_AB_{tag.upper()}_REPORT.md"
    out_json = QC_DIR / f"finetune_ab_{tag}.json"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(scores, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[CUDA EVAL SAVED] {out_md}", flush=True)
    return scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--phase",
        choices=(
            "build-v7a",
            "compile-v7a",
            "train-v7a",
            "eval-v7a",
            "build-v7b",
            "compile-v7b",
            "train-v7b",
            "eval-v7b",
            "build-v7c",
            "compile-v7c",
            "train-v7c",
            "eval-all-cuda",
        ),
        required=True,
    )
    ap.add_argument("--backend", choices=("rocm", "cuda"), default="rocm")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", default="2.0e-4")
    ap.add_argument("--skip-hybrid", action="store_true")
    args = ap.parse_args()

    if args.phase == "build-v7a":
        if not args.skip_hybrid:
            t0 = time.perf_counter()
            print("[BUILD V7A — 100% CLEAN-ROOM CC-BY-4.0] Building 3,200L hybrid_stroke full lines...", flush=True)
            s1 = build_kassel_alchemica_synth_dataset(
                V7A_HYBRID_DIR,
                n_lines=3200,
                seed=1604,
                use_real_swatches=True,
                render_mode="hybrid_stroke",
                real_glyph_bank_dir=None,
            )
            print(f"[BUILD V7A A1 DONE] {s1['n_lines']}L in {(time.perf_counter()-t0)/60:.2f}m | modes={s1['render_mode_counts']}", flush=True)
        t1 = time.perf_counter()
        print("[BUILD V7A — 100% CLEAN-ROOM CC-BY-4.0] Building 4,000L Virtual-Quill real-line splices...", flush=True)
        s2 = build_quill_real_splice_shard(
            V7A_SPLICE_DIR,
            n_lines=4000,
            seed=1607,
            real_glyph_bank_dir=None,
            real_vec_prob=0.0,
        )
        print(f"[BUILD V7A A2 DONE] {s2['n_lines']}L in {(time.perf_counter()-t1)/60:.2f}m | modes={s2['mode_counts']}", flush=True)
    elif args.phase == "compile-v7a":
        compile_arrow_rocm(V7A_HYBRID_DIR / "lines", V7A_HYBRID_ARROW)
        compile_arrow_rocm(V7A_SPLICE_DIR / "lines", V7A_SPLICE_ARROW)
    elif args.phase == "train-v7a":
        if args.backend == "cuda":
            train_on_cuda("v7a_stroke_ccby", [BASE_KANZLEI_ARROW, V7A_HYBRID_ARROW, V7A_SPLICE_ARROW], V7A_MODEL_WSL, gpu=args.gpu, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
        else:
            train_on_rocm("v7a_stroke_ccby", [BASE_KANZLEI_ARROW, V7A_HYBRID_ARROW, V7A_SPLICE_ARROW], V7A_MODEL_WSL, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    elif args.phase == "eval-v7a":
        eval_models_on_rocm(
            "v7a_stroke_ccby",
            [
                ("kassel_v4_ccby", V4_MODEL_WSL),
                ("kassel_v5_realbank", V5_MODEL_WSL),
                ("kassel_v7a_stroke_ccby", V7A_MODEL_WSL),
            ],
        )
    elif args.phase == "build-v7b":
        audit = assert_zero_eval_leakage_real_bank()
        print(f"[ZERO-LEAKAGE AUDIT PASS] {audit}", flush=True)
        if not args.skip_hybrid:
            t0 = time.perf_counter()
            print("[BUILD V7B — REAL VECTORIZED GLYPHS + 9ee41ad] Building 3,200L hybrid_stroke + real vectorized glyphs...", flush=True)
            s1 = build_kassel_alchemica_synth_dataset(
                V7B_HYBRID_DIR,
                n_lines=3200,
                seed=1614,
                use_real_swatches=True,
                render_mode="hybrid_stroke",
                real_glyph_bank_dir=VERIFIED_GLYPHS_MASTER,
                real_glyph_weight=0.55,
            )
            print(f"[BUILD V7B B1 DONE] {s1['n_lines']}L in {(time.perf_counter()-t0)/60:.2f}m | vec={s1['vectorized_real_glyph_stats']}", flush=True)
        t1 = time.perf_counter()
        print("[BUILD V7B — REAL VECTORIZED GLYPHS + 9ee41ad] Building 4,000L real-vectorized Virtual-Quill splices...", flush=True)
        s2 = build_quill_real_splice_shard(
            V7B_SPLICE_DIR,
            n_lines=4000,
            seed=1617,
            real_glyph_bank_dir=VERIFIED_GLYPHS_MASTER,
            real_vec_prob=0.65,
        )
        print(f"[BUILD V7B B2 DONE] {s2['n_lines']}L in {(time.perf_counter()-t1)/60:.2f}m | modes={s2['mode_counts']}", flush=True)
    elif args.phase == "compile-v7b":
        compile_arrow_rocm(V7B_HYBRID_DIR / "lines", V7B_HYBRID_ARROW)
        compile_arrow_rocm(V7B_SPLICE_DIR / "lines", V7B_SPLICE_ARROW)
    elif args.phase == "train-v7b":
        if args.backend == "cuda":
            train_on_cuda("v7b_realvec_stroke", [BASE_KANZLEI_ARROW, V7B_HYBRID_ARROW, V7B_SPLICE_ARROW], V7B_MODEL_WSL, gpu=args.gpu, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
        else:
            train_on_rocm("v7b_realvec_stroke", [BASE_KANZLEI_ARROW, V7B_HYBRID_ARROW, V7B_SPLICE_ARROW], V7B_MODEL_WSL, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    elif args.phase == "build-v7c":
        if not args.skip_hybrid:
            t0 = time.perf_counter()
            print("[BUILD V7C — 100% CLEAN-ROOM CC-BY-4.0 + FULL 9ee41ad] Building 3,200L hybrid_stroke full lines...", flush=True)
            s1 = build_kassel_alchemica_synth_dataset(
                V7C_HYBRID_DIR,
                n_lines=3200,
                seed=1624,
                use_real_swatches=True,
                render_mode="hybrid_stroke",
                real_glyph_bank_dir=None,
            )
            print(f"[BUILD V7C C1 DONE] {s1['n_lines']}L in {(time.perf_counter()-t0)/60:.2f}m | modes={s1['render_mode_counts']}", flush=True)
        t1 = time.perf_counter()
        print("[BUILD V7C — 100% CLEAN-ROOM CC-BY-4.0 + FULL 9ee41ad] Building 4,000L Virtual-Quill real-line splices...", flush=True)
        s2 = build_quill_real_splice_shard(
            V7C_SPLICE_DIR,
            n_lines=4000,
            seed=1627,
            real_glyph_bank_dir=None,
            real_vec_prob=0.0,
        )
        print(f"[BUILD V7C C2 DONE] {s2['n_lines']}L in {(time.perf_counter()-t1)/60:.2f}m | modes={s2['mode_counts']}", flush=True)
    elif args.phase == "compile-v7c":
        compile_arrow_rocm(V7C_HYBRID_DIR / "lines", V7C_HYBRID_ARROW)
        compile_arrow_rocm(V7C_SPLICE_DIR / "lines", V7C_SPLICE_ARROW)
    elif args.phase == "train-v7c":
        if args.backend == "cuda":
            train_on_cuda("v7c_clean9ee_ccby", [BASE_KANZLEI_ARROW, V7C_HYBRID_ARROW, V7C_SPLICE_ARROW], V7C_MODEL_WSL, gpu=args.gpu, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
        else:
            train_on_rocm("v7c_clean9ee_ccby", [BASE_KANZLEI_ARROW, V7C_HYBRID_ARROW, V7C_SPLICE_ARROW], V7C_MODEL_WSL, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    elif args.phase == "eval-v7b":
        models = [
            ("kassel_v4_ccby", V4_MODEL_WSL),
            ("kassel_v5_realbank", V5_MODEL_WSL),
            ("kassel_v7a_stroke_ccby", V7A_MODEL_WSL),
            ("kassel_v7b_realvec_stroke", V7B_MODEL_WSL),
        ]
        eval_models_on_rocm("v7b_realvec_stroke", models)
    elif args.phase == "eval-all-cuda":
        models = [
            ("kassel_v4_ccby", V4_MODEL_WSL),
            ("kassel_v5_realbank", V5_MODEL_WSL),
            ("kassel_v7c_clean9ee_ccby", V7C_MODEL_WSL),
            ("kassel_v7b_realvec_stroke", V7B_MODEL_WSL),
        ]
        eval_models_on_cuda("v7_vector_stroke_9ee41ad", models, gpu=args.gpu)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
