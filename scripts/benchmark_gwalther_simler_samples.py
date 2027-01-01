#!/usr/bin/env python3
"""Phase 2 Stratified Multi-Model A/B Pilot Benchmark for Rudolf Gwalther & ZB Zürich Reformation Archive.

Runs head-to-head comparison of 8 commercial-safe Kraken 7 PP-OCRv6 specialists on the 16 stratified
Phase 0 sample pages (with `blla_wave10_commercial.mlmodel` + spine-anchored `ArchivalPageMasker v3`),
saves BLLA red-baseline QC overlays (`*_seg.jpg`) + a 4x4 `contact_sheet_blla.jpg`, and writes
`BENCHMARK_REPORT.md` + `benchmark_results.json` for visual CER inspection & user feedback BEFORE
launching bulk HTR!

Models benchmarked (100% commercial-safe):
  1. `western_humanist_16c_ppocrv6_ft.safetensors` (CC-BY-SA-4.0, 5.37% Gwalther CER)
  2. `western_humanist_16c_ppocrv6_ft_synth_v1.safetensors` (CC-BY-SA-4.0)
  3. `german_kanzlei_commercial_ppocrv6_ft.safetensors` (CC-BY-4.0)
  4. `german_kanzlei_commercial_ppocrv6_ft_synth_v1.safetensors` (CC-BY-4.0)
  5. `german_kurrent_ppocrv6_ft.safetensors` (CC-BY-SA-4.0)
  6. `german_kurrent_ppocrv6_ft_synth_v2.safetensors` (CC-BY-SA-4.0)
  7. `european_vernacular_em_ppocrv6_ft.safetensors` (CC-BY-4.0 — French/Italian/Latin bilingual)
  8. `pp-ocrv6-medium.safetensors` (Apache-2.0 — general & printed 16c Fraktur pamphlets in Wickiana!)

Usage:
  .venv\\Scripts\\python.exe scripts/benchmark_gwalther_simler_samples.py --gpu 0
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.ocr.page_masker import ArchivalPageMasker

QC_DIR = ROOT / "data/eval/gwalther_simler_zurich_qc"
SAMPLES_DIR = QC_DIR / "samples"
AUDIT_FP = QC_DIR / "phase0_visual_audit.json"
OUT_JSON = QC_DIR / "benchmark_results.json"
OUT_MD = QC_DIR / "BENCHMARK_REPORT.md"

SEG_MODEL = "~/kraken-models/blla_wave10_commercial.mlmodel"
CANDIDATE_MODELS = [
    ("humanist_16c", "~/kraken-models/western_humanist_16c_ppocrv6_ft.safetensors"),
    ("humanist_16c_synth", "~/kraken-models/western_humanist_16c_ppocrv6_ft_synth_v1.safetensors"),
    ("kanzlei_comm", "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft.safetensors"),
    ("kanzlei_comm_synth", "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_synth_v1.safetensors"),
    ("kurrent_comm", "~/kraken-models/german_kurrent_ppocrv6_ft.safetensors"),
    ("kurrent_synth_v2", "~/kraken-models/german_kurrent_ppocrv6_ft_synth_v2.safetensors"),
    ("euro_vernacular", "~/kraken-models/european_vernacular_em_ppocrv6_ft.safetensors"),
    ("ppocrv6_medium", "~/kraken-models/pp-ocrv6-medium.safetensors"),
]


def win_to_wsl(p: Path | str) -> str:
    s = str(Path(p).resolve())
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"
    return s.replace("\\", "/")


WSL_BENCH_CODE = r'''#!/usr/bin/env python3
import json, os, sys, time, unicodedata
from pathlib import Path
from PIL import Image, ImageDraw
import torch
from kraken import blla
from kraken.configs import RecognitionInferenceConfig
from kraken.lib import vgsl
from kraken.models import load_models

spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
seg_net = vgsl.TorchVGSLModel.load_model(os.path.expanduser(spec["seg_model"]))

seg_cache = {}
for item in spec["samples"]:
    sid = item["sample_id"]
    im = Image.open(item["image_wsl"]).convert("RGB")
    seg = blla.segment(im, model=seg_net, device="cuda:0")
    rot_deg = 0
    vert = 0
    for ln in seg.lines:
        bl = ln.baseline or []
        if len(bl) >= 2:
            dx = abs(bl[-1][0] - bl[0][0])
            dy = abs(bl[-1][1] - bl[0][1])
            if dy > 1.35 * max(dx, 1):
                vert += 1
    if seg.lines and vert >= max(1, len(seg.lines) // 2) and len(seg.lines) <= 20:
        im_r = im.rotate(90, expand=True)
        seg_r = blla.segment(im_r, model=seg_net, device="cuda:0")
        if len(seg_r.lines) >= 2:
            im, seg, rot_deg = im_r, seg_r, 90

    ov = im.copy()
    dr = ImageDraw.Draw(ov)
    for ln in seg.lines:
        bl = ln.baseline or []
        if len(bl) >= 2:
            dr.line([tuple(pt) for pt in bl], fill=(235, 30, 30), width=4)
    ov.save(item["seg_overlay_wsl"], quality=88)
    seg_cache[sid] = (im, seg, rot_deg)
    print(f"  [BLLA] {sid:30s} | lines={len(seg.lines):3d} rot={rot_deg}", flush=True)

results = {
    it["sample_id"]: {
        "rot_deg": seg_cache[it["sample_id"]][2],
        "n_blla_lines": len(seg_cache[it["sample_id"]][1].lines),
        "models": {},
    }
    for it in spec["samples"]
}

for m_tag, m_path in spec["models"]:
    t0 = time.time()
    rec_net = load_models(os.path.expanduser(m_path), tasks=["recognition"])[0]
    rec_net.prepare_for_inference(
        RecognitionInferenceConfig(accelerator="cuda", device=1, precision="32-true", batch_size=16)
    )
    for item in spec["samples"]:
        sid = item["sample_id"]
        im, seg, _ = seg_cache[sid]
        lines = []
        if seg.lines:
            for idx, rec in enumerate(rec_net.predict(im, seg)):
                bl = seg.lines[idx].baseline if idx < len(seg.lines) else []
                bnd = seg.lines[idx].boundary if idx < len(seg.lines) else []
                xs = [pt[0] for pt in (bnd or bl)]
                ys = [pt[1] for pt in (bnd or bl)]
                bbox = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))] if xs and ys else [0, 0, 0, 0]
                confs = list(rec.confidences) if rec.confidences is not None else []
                mc = float(sum(confs) / len(confs)) if confs else 0.0
                txt = unicodedata.normalize("NFC", (rec.prediction or "").strip())
                lines.append({"text": txt, "conf": round(mc, 4), "bbox": bbox, "baseline": [[int(x), int(y)] for x, y in bl]})
        confs = sorted(l["conf"] for l in lines if l["text"])
        mean_c = round(sum(confs) / len(confs), 4) if confs else 0.0
        med_c = round(confs[len(confs) // 2], 4) if confs else 0.0
        p10_c = round(confs[max(0, int(0.10 * len(confs)))], 4) if confs else 0.0
        results[sid]["models"][m_tag] = {
            "mean_conf": mean_c,
            "med_conf": med_c,
            "p10_conf": p10_c,
            "n_lines": len(confs),
            "lines": lines,
        }
    del rec_net
    torch.cuda.empty_cache()
    print(f"  [MODEL DONE] {m_tag:20s} in {time.time() - t0:.1f}s", flush=True)

Path(spec["out_wsl"]).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
'''


def _measure_contrast(gray: np.ndarray | None, bbox: list[int] | None) -> float | None:
    if gray is None or not bbox or len(bbox) != 4:
        return None
    h, w = gray.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in bbox]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, max(x0 + 1, x1)), min(h, max(y0 + 1, y1))
    patch = gray[y0:y1, x0:x1]
    if patch.size < 16:
        return None
    return float(np.percentile(patch, 85) - np.percentile(patch, 5))


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 2 Stratified 8-Model A/B Benchmark")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA GPU index")
    args = ap.parse_args()

    audit_rows = json.loads(AUDIT_FP.read_text(encoding="utf-8"))
    samples_spec = []
    for r in audit_rows:
        sid = r["sample_id"]
        img_fp = SAMPLES_DIR / f"{sid}.jpg"
        seg_fp = SAMPLES_DIR / f"{sid}_seg.jpg"
        samples_spec.append({
            **r,
            "image_path": str(img_fp),
            "image_wsl": win_to_wsl(img_fp),
            "seg_overlay_path": str(seg_fp),
            "seg_overlay_wsl": win_to_wsl(seg_fp),
        })

    worker_py = QC_DIR / "_wsl_bench_worker.py"
    spec_fp = QC_DIR / "_wsl_bench_spec.json"
    raw_out = QC_DIR / "_wsl_bench_raw.json"
    worker_py.write_text(WSL_BENCH_CODE, encoding="utf-8", newline="\n")
    spec_fp.write_text(
        json.dumps(
            {
                "seg_model": SEG_MODEL,
                "models": CANDIDATE_MODELS,
                "samples": samples_spec,
                "out_wsl": win_to_wsl(raw_out),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    wsl_cmd = (
        f"export TORCH_COMPILE_DISABLE=1 CUDA_VISIBLE_DEVICES={args.gpu}; "
        f"~/kraken-cuda-venv/bin/python {win_to_wsl(worker_py)} {win_to_wsl(spec_fp)}"
    )
    print(f"[BENCH] Running 8 commercial-safe PP-OCRv6 models on 16 stratified samples (GPU {args.gpu})...", flush=True)
    proc = subprocess.run(["wsl", "--", "bash", "-lc", wsl_cmd], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"WSL benchmark failed rc={proc.returncode}")

    raw = json.loads(raw_out.read_text(encoding="utf-8"))
    masker = ArchivalPageMasker()

    md = [
        "# Phase 2 Stratified 8-Model A/B Benchmark — Rudolf Gwalther & ZB Zürich",
        "",
        f"- **Generated:** `{time.strftime('%Y-%m-%d %H:%M:%S')}` · **Segmenter:** `blla_wave10_commercial.mlmodel` · **Masker:** `archival_page_masker_v3.onnx`",
        "",
        "## 1. Per-Page Median Confidence Matrix (`med_conf`)",
        "",
        "| Sample | Stratum | Lines | Rot | `hum_16c` | `hum_syn` | `kanzlei` | `kanz_syn` | `kurrent` | `kurr_v2` | `euro_em` | `pp_med` | Top Conf |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    enriched: dict[str, Any] = {}
    blla_thumbs: list[tuple[str, Image.Image]] = []
    for s in samples_spec:
        sid = s["sample_id"]
        res = raw[sid]
        bgr = cv2.imread(s["image_path"])
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        pred = masker.predict(bgr)
        m_scores = {}
        for m_tag, _ in CANDIDATE_MODELS:
            mdict = res["models"][m_tag]
            lines = mdict["lines"]
            dropped = 0
            if res["rot_deg"] == 0 and pred.safe_to_strip_bleed:
                lines, dropped_l, _ = masker.filter_lines(pred, lines)
                dropped = len(dropped_l)
            # Measure median line contrast on non-rotated pages to calibrate show-through threshold
            contrasts = []
            if res["rot_deg"] == 0:
                for l in lines:
                    cv_val = _measure_contrast(gray, l.get("bbox"))
                    if cv_val is not None:
                        contrasts.append(cv_val)
            med_contrast = round(float(np.median(contrasts)), 1) if contrasts else None
            confs = sorted(l["conf"] for l in lines if l["text"])
            med_c = round(confs[len(confs) // 2], 4) if confs else 0.0
            p10_c = round(confs[max(0, int(0.10 * len(confs)))], 4) if confs else 0.0
            m_scores[m_tag] = {
                "med_conf": med_c,
                "p10_conf": p10_c,
                "n_lines": len(confs),
                "dropped_mask": dropped,
                "med_contrast": med_contrast,
                "sample_lines": [l["text"] for l in lines if l["text"]][:6],
            }
        best_m = max(m_scores.items(), key=lambda kv: kv[1]["med_conf"])[0]
        enriched[sid] = {
            "stratum": s["stratum"],
            "shelfmark": s["shelfmark"],
            "canvas_idx": s["canvas_idx"],
            "rot_deg": res["rot_deg"],
            "n_blla_lines": res["n_blla_lines"],
            "best_model": best_m,
            "med_contrast": m_scores[best_m]["med_contrast"],
            "models": m_scores,
        }
        md.append(
            f"| `{sid}` | `{s['stratum']}` | {res['n_blla_lines']} | {res['rot_deg']}° | "
            f"{m_scores['humanist_16c']['med_conf']:.3f} | {m_scores['humanist_16c_synth']['med_conf']:.3f} | "
            f"{m_scores['kanzlei_comm']['med_conf']:.3f} | {m_scores['kanzlei_comm_synth']['med_conf']:.3f} | "
            f"{m_scores['kurrent_comm']['med_conf']:.3f} | {m_scores['kurrent_synth_v2']['med_conf']:.3f} | "
            f"{m_scores['euro_vernacular']['med_conf']:.3f} | {m_scores['ppocrv6_medium']['med_conf']:.3f} | **`{best_m}`** |"
        )
        blla_thumbs.append((f"{sid} ({res['n_blla_lines']}L, {res['rot_deg']}°)\nbest={best_m} med={m_scores[best_m]['med_conf']:.3f}", Image.open(s["seg_overlay_path"])))

    # Render 4x4 BLLA overlay contact sheet
    tw, th, pad, hdr = 420, 560, 16, 44
    W = 4 * tw + 5 * pad
    H = 4 * (th + hdr) + 5 * pad
    sheet = Image.new("RGB", (W, H), (24, 26, 30))
    draw = ImageDraw.Draw(sheet)
    for i, (cap, im) in enumerate(blla_thumbs[:16]):
        r_i, c_i = divmod(i, 4)
        x0 = pad + c_i * (tw + pad)
        y0 = pad + r_i * (th + hdr + pad)
        im_c = im.copy()
        im_c.thumbnail((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(im_c, (x0 + (tw - im_c.width) // 2, y0 + hdr + (th - im_c.height) // 2))
        draw.text((x0 + 4, y0 + 4), cap, fill=(235, 240, 245))
    sheet.save(QC_DIR / "contact_sheet_blla.jpg", quality=88)

    md.append("")
    md.append("## 2. Verbatim Sample Lines (Top-3 Models per Page)")
    md.append("")
    for s in samples_spec:
        sid = s["sample_id"]
        e = enriched[sid]
        ranked = sorted(e["models"].items(), key=lambda kv: kv[1]["med_conf"], reverse=True)
        md.append(f"### `{sid}` ({s['shelfmark']}, p{s['canvas_idx']:04d}, `{s['stratum']}`, contrast={e['med_contrast']})")
        for m_tag, info in ranked[:3]:
            md.append(f"- **`{m_tag}`** (`med={info['med_conf']:.4f}`, `p10={info['p10_conf']:.4f}`, lines={info['n_lines']}, drop_mask={info['dropped_mask']}):")
            for ln in info["sample_lines"][:5]:
                md.append(f"  > {ln}")
        md.append("")

    OUT_JSON.write_text(json.dumps(enriched, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[BENCHMARK COMPLETE] Report -> {OUT_MD} | BLLA sheet -> {QC_DIR / 'contact_sheet_blla.jpg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
