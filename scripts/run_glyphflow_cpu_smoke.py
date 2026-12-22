"""[EXPERIMENTAL] CPU-only Smoke Test for Rediscover GlyphFlow (Tiny 64x64 Conditional Flow-Matching ONNX).

Usage (from repo root, using an environment with CPU-only `torch` + `onnx` + `onnxruntime`):
    python scripts/run_glyphflow_cpu_smoke.py --steps 360 --threads 4

Steps:
  1. Downloads curated SIL OFL-1.1 / Apache-2.0 Google Fonts (medieval blackletter, uncial,
     calligraphic, humanist, handwriting, serif) into `data/synth_glyphflow_fonts/`.
  2. Trains `TinyGlyphFlowUNet` (~1.3M params) strictly on CPU (`--threads 4`, 0% GPU!) with
     4 held-out unseen fonts (`UnifrakturMaguntia-Regular`, `Almendra-Italic`, `Caveat-Regular`,
     `IMFellEnglish-Regular`) + optional real CC-BY-4.0 `hybrid_latin_02_cc_by_4_0` manuscript hand.
  3. Exports a single ~5 MB `glyphflow_smoke.onnx` model.
  4. Runs pure `onnxruntime` CPU inference (zero PyTorch!) on:
       (a) Held-out unseen fonts (comparing Gen #1 / Gen #2 against Real GT for `B`, `G`, `H`, `k`),
       (b) Zero-shot **13th-c. Gothic Bookhand manuscript bank** (`hybrid_latin_01_cc_by_4_0`) for
           genuinely missing non-homomorphic capitals (`B`, `k`, `j`) + real-GT sanity checks (`H`, `G`, `R`).
  5. Saves side-by-side visual QC board (`glyphflow_smoke_qc.jpg`) and timing metrics (`smoke_eval.json`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from rediscover.ocr.synth_lab.allograph_font import AllographBank, describe_hand_style
from rediscover.ocr.synth_lab.glyph_flow_experimental import (
    GlyphFlowConfig,
    GlyphFlowOnnxSession,
    fetch_open_ofl_fonts,
    place_allograph_in_canon_64,
    render_font_glyph_64,
    render_glyphflow_smoke_qc_sheet,
    train_glyphflow_smoke,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="[EXPERIMENTAL] CPU-only GlyphFlow 64x64 ONNX Smoke Test")
    parser.add_argument("--steps", type=int, default=320, help="CPU training steps (default: 320)")
    parser.add_argument("--batch-size", type=int, default=24, help="Batch size (default: 24)")
    parser.add_argument("--base-ch", type=int, default=32, help="UNet base channels (32 -> ~1.3M params)")
    parser.add_argument("--threads", type=int, default=4, help="CPU thread cap (default: 4)")
    parser.add_argument("--sample-steps", type=int, default=10, help="Rectified-Flow Euler inference steps")
    parser.add_argument("--cfg", type=float, default=1.0, help="Classifier-Free Guidance scale (1.0 recommended for short CPU runs)")
    parser.add_argument("--out-dir", type=Path, default=Path("data/eval/synth_glyphflow_smoke"))
    args = parser.parse_args()

    fonts_dir = Path("data/synth_glyphflow_fonts")
    print("[1/4] Fetching curated SIL OFL-1.1 / Apache-2.0 fonts...", flush=True)
    manifest = fetch_open_ofl_fonts(fonts_dir)
    font_paths = [Path(item["path"]) for item in manifest]
    print(f"      Available open fonts: {len(font_paths)}", flush=True)
    if len(font_paths) < 8:
        raise RuntimeError(f"Expected >=8 open OFL fonts, got {len(font_paths)}")

    canon_font = next((p for p in font_paths if "NotoSerif" in p.stem), font_paths[0])
    holdout_ids = [
        "UnifrakturMaguntia-Regular",
        "Almendra-Italic",
        "Caveat-Regular",
        "IMFellEnglish-Regular",
    ]

    # Optionally include 1 real CC-BY-4.0 manuscript bank (cursiva/humanist) during training while keeping
    # Gothic Bookhand (`hybrid_latin_01_cc_by_4_0`) 100% UNSEEN for true zero-shot manuscript evaluation!
    extra_banks: list[AllographBank] = []
    dnr_path = Path("data/eval/synth_living_font_preview/scouted_hybrids/latin_catmus_benchmark/hybrid_latin_02_cc_by_4_0")
    if dnr_path.exists():
        extra_banks.append(AllographBank.load(dnr_path))

    print(f"[2/4] Training experimental TinyGlyphFlowUNet on CPU (steps={args.steps}, threads={args.threads})...", flush=True)
    summary = train_glyphflow_smoke(
        font_paths=font_paths,
        canonical_font_path=canon_font,
        output_dir=args.out_dir,
        extra_banks=extra_banks,
        holdout_font_ids=holdout_ids,
        steps=args.steps,
        batch_size=args.batch_size,
        base_ch=args.base_ch,
        num_threads=args.threads,
    )
    print(
        f"      Trained {summary['params']:,} params in {summary['train_seconds']}s | "
        f"loss {summary['initial_loss']} -> {summary['final_loss']} | "
        f"ONNX size = {summary['onnx_size_mb']} MB",
        flush=True,
    )

    print("[3/4] Running pure onnxruntime CPU inference benchmark (zero PyTorch!)...", flush=True)
    sess = GlyphFlowOnnxSession(
        Path(summary["onnx_path"]),
        canonical_font_path=canon_font,
        config=GlyphFlowConfig(steps=args.sample_steps, guidance_scale=args.cfg),
        intra_op_threads=args.threads,
    )

    fcache: dict[str, tuple[float, float]] = {}
    qc_rows: list[dict[str, object]] = []
    latencies_ms: list[float] = []

    # (a) Unseen held-out fonts (visual comparison against Real GT!)
    unseen_tests = [
        ("UnifrakturMaguntia-Regular", "B", "Unseen Blackletter"),
        ("UnifrakturMaguntia-Regular", "G", "Unseen Blackletter"),
        ("Almendra-Italic", "B", "Unseen Calligraphic"),
        ("Caveat-Regular", "H", "Unseen Handwriting"),
        ("IMFellEnglish-Regular", "R", "Unseen 17c Print"),
    ]
    style_anchor_chars = list("aemnso")
    for fid, tgt_c, tag in unseen_tests:
        fp = next((p for p in font_paths if p.stem == fid), None)
        if fp is None:
            continue
        cnt = render_font_glyph_64(tgt_c, canon_font, font_xheight_cache=fcache)
        gt = render_font_glyph_64(tgt_c, fp, font_xheight_cache=fcache)
        styles = [
            g for g in (render_font_glyph_64(sc, fp, font_xheight_cache=fcache) for sc in style_anchor_chars)
            if g is not None
        ]
        if cnt is None or not styles:
            continue
        gen1, ms1 = sess.sample_64(cnt, styles, seed=101)
        gen2, ms2 = sess.sample_64(cnt, styles, seed=202)
        latencies_ms.extend([ms1, ms2])
        qc_rows.append(
            {
                "label": f"{tag} '{tgt_c}'",
                "sublabel": f"{fid[:22]} | {ms1:.0f}ms",
                "styles": styles,
                "content": cnt,
                "gen1": gen1,
                "gen2": gen2,
                "gt": gt,
            }
        )

    # (b) Zero-shot unseen real 13th-century Gothic Bookhand manuscript (`hybrid_latin_01_cc_by_4_0`)!
    gothic_path = Path("data/eval/synth_living_font_preview/scouted_hybrids/latin_catmus_benchmark/hybrid_latin_01_cc_by_4_0")
    if gothic_path.exists():
        gbank = AllographBank.load(gothic_path)
        gst = describe_hand_style(gbank)
        gcxh = float(gst.get("core_xheight_px", 28.0))
        g_styles = [
            place_allograph_in_canon_64(gbank.glyphs_by_char[sc][0], gcxh)
            for sc in ("a", "e", "m", "n", "s", "A")
            if sc in gbank.glyphs_by_char and gbank.glyphs_by_char[sc]
        ]
        for tgt_c in ("B", "k", "j", "H", "R"):
            cnt = render_font_glyph_64(tgt_c, canon_font, font_xheight_cache=fcache)
            if cnt is None or not g_styles:
                continue
            gt_g = (
                place_allograph_in_canon_64(gbank.glyphs_by_char[tgt_c][0], gcxh)
                if (tgt_c in gbank.glyphs_by_char and gbank.glyphs_by_char[tgt_c])
                else None
            )
            gen1, ms1 = sess.sample_64(cnt, g_styles, seed=303)
            gen2, ms2 = sess.sample_64(cnt, g_styles, seed=404)
            latencies_ms.extend([ms1, ms2])
            qc_rows.append(
                {
                    "label": f"13c Gothic MS '{tgt_c}'",
                    "sublabel": f"Zero-shot MS | {ms1:.0f}ms",
                    "styles": g_styles,
                    "content": cnt,
                    "gen1": gen1,
                    "gen2": gen2,
                    "gt": gt_g,
                }
            )

    print("[4/4] Saving visual QC board and evaluation summary...", flush=True)
    qc_img = render_glyphflow_smoke_qc_sheet(
        qc_rows,
        title=f"[EXPERIMENTAL] GlyphFlow 64x64 ONNX ({summary['onnx_size_mb']} MB, {args.sample_steps} Euler steps, CPU {np.mean(latencies_ms):.0f} ms/glyph)",
    )
    qc_path = args.out_dir / "glyphflow_smoke_qc.jpg"
    Image.fromarray(cv2.cvtColor(qc_img, cv2.COLOR_BGR2RGB)).save(qc_path, format="JPEG", quality=93)

    eval_summary = {
        **summary,
        "sample_steps": args.sample_steps,
        "cfg_scale": args.cfg,
        "mean_cpu_latency_ms": round(float(np.mean(latencies_ms)), 1) if latencies_ms else 0.0,
        "median_cpu_latency_ms": round(float(np.median(latencies_ms)), 1) if latencies_ms else 0.0,
        "qc_image": str(qc_path),
    }
    (args.out_dir / "smoke_eval.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    print(
        f"DONE! Mean ONNX CPU latency = {eval_summary['mean_cpu_latency_ms']} ms/glyph | "
        f"QC board -> {qc_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
