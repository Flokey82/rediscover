#!/usr/bin/env python3
"""Phase 1 Stratified Multi-Model A/B HTR Benchmark (CPU-Safe / Zero GPU Contention) for UB Kassel Alchemica.

Runs head-to-head comparison of 5 commercial-safe Kraken 7 PP-OCRv6 specialists on CPU
(`CUDA_VISIBLE_DEVICES=""`, 4 threads, zero GPU usage so concurrent dual-RTX-5060-Ti campaigns
remain 100% undisturbed!), with `blla_wave10_commercial.mlmodel` + `ArchivalPageMasker v3`.

Models benchmarked (100% commercial-safe):
  1. `kanzlei_synth_v1` — `german_kanzlei_commercial_ppocrv6_ft_synth_v1.safetensors` (CC-BY-4.0, has ℞℥ʒ℈℔)
  2. `zurich_16c_synth` — `zurich_reformation_16c_ppocrv6_ft_synth_v1.safetensors` (CC-BY-SA-4.0, bilingual 16c DE/LA)
  3. `kurrent_comm`     — `german_kurrent_ppocrv6_ft.safetensors` (CC-BY-SA-4.0, 17c-18c Kurrent)
  4. `humanist_16c`     — `western_humanist_16c_ppocrv6_ft_synth_v1.safetensors` (CC-BY-SA-4.0, 16c Humanist Latin)
  5. `ppocrv6_medium`   — `pp-ocrv6-medium.safetensors` (Apache-2.0 base — ONLY model w/ ☉☽☿♀♂♃♄🜍 in codec!)

Also tracks explicit alchemical/apothecary symbol detections per model & page, saves BLLA red-baseline
overlays (`*_seg.jpg`) + `contact_sheet_blla.jpg`, and writes `BENCHMARK_REPORT.md` + `benchmark_results.json`.

Usage:
  .venv\\Scripts\\python.exe scripts/benchmark_kassel_alchemica_samples.py --device cpu --threads 4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.ocr.page_masker import ArchivalPageMasker

QC_DIR = ROOT / "data/eval/kassel_alchemica_qc"
SAMPLES_DIR = QC_DIR / "samples"
AUDIT_FP = QC_DIR / "phase0_visual_audit.json"
OUT_JSON = QC_DIR / "benchmark_results.json"
OUT_MD = QC_DIR / "BENCHMARK_REPORT.md"

SEG_MODEL = "~/kraken-models/blla_wave10_commercial.mlmodel"
CANDIDATE_MODELS: list[tuple[str, str]] = [
    ("kanzlei_synth_v1", "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_synth_v1.safetensors"),
    ("zurich_16c_synth", "~/kraken-models/zurich_reformation_16c_ppocrv6_ft_synth_v1.safetensors"),
    ("kurrent_comm", "~/kraken-models/german_kurrent_ppocrv6_ft.safetensors"),
    ("humanist_16c", "~/kraken-models/western_humanist_16c_ppocrv6_ft_synth_v1.safetensors"),
    ("ppocrv6_medium", "~/kraken-models/pp-ocrv6-medium.safetensors"),
]

TARGET_ALCH_APOTH_CHARS = set("☉☽☾☿♀♂♃♄🜁🜂🜃🜄🜍🜔🜕🜖🜗🝁℞℥ʒ℈℔¼½¾§¶†")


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
device_mode = spec.get("device_mode", "cpu")
threads = int(spec.get("threads", 4))
if device_mode == "cpu":
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

seg_dev = "cpu" if device_mode == "cpu" else "cuda:0"
seg_net = vgsl.TorchVGSLModel.load_model(os.path.expanduser(spec["seg_model"]))

seg_cache = {}
t_seg0 = time.time()
for item in spec["samples"]:
    sid = item["sample_id"]
    im = Image.open(item["image_wsl"]).convert("RGB")
    seg = blla.segment(im, model=seg_net, device=seg_dev)

    ov = im.copy()
    dr = ImageDraw.Draw(ov)
    for ln in seg.lines:
        bl = ln.baseline or []
        if len(bl) >= 2:
            dr.line([tuple(pt) for pt in bl], fill=(235, 30, 30), width=4)
    ov.save(item["seg_overlay_wsl"], quality=86)
    seg_cache[sid] = (im, seg)
    print(f"  [BLLA {seg_dev}] {sid:26s} | lines={len(seg.lines):3d}", flush=True)
print(f"  [BLLA DONE] {len(seg_cache)} pages in {time.time() - t_seg0:.1f}s", flush=True)

results = {
    it["sample_id"]: {
        "n_blla_lines": len(seg_cache[it["sample_id"]][1].lines),
        "models": {},
    }
    for it in spec["samples"]
}

for m_tag, m_path in spec["models"]:
    t0 = time.time()
    rec_net = load_models(os.path.expanduser(m_path), tasks=["recognition"])[0]
    if device_mode == "cpu":
        cfg = RecognitionInferenceConfig(accelerator="cpu", precision="bf16-mixed", batch_size=16)
    else:
        cfg = RecognitionInferenceConfig(accelerator="cuda", device=1, precision="32-true", batch_size=16)
    rec_net.prepare_for_inference(cfg)
    for item in spec["samples"]:
        sid = item["sample_id"]
        im, seg = seg_cache[sid]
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
        print(f"    [{m_tag:16s}] {sid:26s} | n={len(confs):2d} med={med_c:.3f} p10={p10_c:.3f}", flush=True)
    del rec_net
    if device_mode != "cpu":
        torch.cuda.empty_cache()
    print(f"  [MODEL DONE] {m_tag:18s} in {time.time() - t0:.1f}s", flush=True)

Path(spec["out_wsl"]).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
'''


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 1 Stratified 5-Model A/B Benchmark for Kassel Alchemica")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", nargs="*", help="Optional subset of sample_ids to benchmark")
    args = ap.parse_args()

    audit_rows = json.loads(AUDIT_FP.read_text(encoding="utf-8"))
    if args.only:
        want = set(args.only)
        audit_rows = [r for r in audit_rows if r["sample_id"] in want]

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
                "device_mode": args.device,
                "threads": args.threads,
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

    if args.device == "cpu":
        env_prefix = (
            f"export CUDA_VISIBLE_DEVICES='' TORCH_COMPILE_DISABLE=1 "
            f"OMP_NUM_THREADS={args.threads} MKL_NUM_THREADS={args.threads} OPENBLAS_NUM_THREADS={args.threads};"
        )
        py_bin = "~/kraken-venv/bin/python"
    else:
        env_prefix = f"export TORCH_COMPILE_DISABLE=1 CUDA_VISIBLE_DEVICES={args.gpu};"
        py_bin = "~/kraken-cuda-venv/bin/python"

    wsl_cmd = f"{env_prefix} {py_bin} {win_to_wsl(worker_py)} {win_to_wsl(spec_fp)}"
    print(f"[BENCH] Running {len(CANDIDATE_MODELS)} commercial-safe PP-OCRv6 models on {len(samples_spec)} Kassel samples ({args.device})...", flush=True)
    proc = subprocess.run(["wsl", "--", "bash", "-lc", wsl_cmd], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"WSL benchmark failed rc={proc.returncode}")

    raw = json.loads(raw_out.read_text(encoding="utf-8"))
    masker = ArchivalPageMasker()

    md = [
        "# Phase 1 Stratified 5-Model A/B HTR Benchmark — UB Kassel *Alchemica*",
        "",
        f"- **Generated:** `{time.strftime('%Y-%m-%d %H:%M:%S')}` · **Compute:** `{args.device.upper()}` (`threads={args.threads}`)",
        "- **Segmenter:** `blla_wave10_commercial.mlmodel` · **Page Masker:** `archival_page_masker_v3.onnx`",
        "",
        "## 1. Per-Page Median Confidence Matrix (`med_conf`, post-Page-Masker bleed filtering)",
        "",
        "| Sample | Stratum | BLLA L | Mask Drop | `kanz_syn` | `zurich16` | `kurrent` | `hum_16c` | `pp_med` | Best Conf | Emitted Symbols |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]

    enriched: dict[str, Any] = {}
    blla_thumbs: list[tuple[str, Image.Image]] = []
    model_sym_totals: dict[str, Counter[str]] = {t: Counter() for t, _ in CANDIDATE_MODELS}
    stratum_model_confs: dict[str, dict[str, list[float]]] = {}

    for s in samples_spec:
        sid = s["sample_id"]
        stratum = s["stratum"]
        res = raw[sid]
        bgr = cv2.imdecode(np.fromfile(s["image_path"], dtype=np.uint8), cv2.IMREAD_COLOR)
        pred = masker.predict(bgr)

        m_scores: dict[str, Any] = {}
        dropped_any = 0
        page_syms: list[str] = []
        for m_tag, _ in CANDIDATE_MODELS:
            mdict = res["models"][m_tag]
            lines = mdict["lines"]
            dropped = 0
            if pred.safe_to_strip_bleed:
                lines, dropped_l, _ = masker.filter_lines(pred, lines)
                dropped = len(dropped_l)
            dropped_any = max(dropped_any, dropped)
            confs = sorted(l["conf"] for l in lines if l["text"])
            med_c = round(confs[len(confs) // 2], 4) if confs else 0.0
            mean_c = round(sum(confs) / len(confs), 4) if confs else 0.0
            p10_c = round(confs[max(0, int(0.10 * len(confs)))], 4) if confs else 0.0

            syms_found = Counter(ch for l in lines for ch in l["text"] if ch in TARGET_ALCH_APOTH_CHARS)
            model_sym_totals[m_tag].update(syms_found)
            if syms_found:
                page_syms.append(f"{m_tag}:{''.join(sorted(syms_found.keys()))}")

            m_scores[m_tag] = {
                "n_lines_kept": len(confs),
                "n_dropped_bleed": dropped,
                "med_conf": med_c,
                "mean_conf": mean_c,
                "p10_conf": p10_c,
                "symbols": dict(syms_found),
                "lines": lines,
            }
            if confs:
                stratum_model_confs.setdefault(stratum, {}).setdefault(m_tag, []).append(med_c)

        best_m = max(CANDIDATE_MODELS, key=lambda t: m_scores[t[0]]["med_conf"])[0]
        md.append(
            f"| `{sid}` | `{stratum}` | {res['n_blla_lines']} | {dropped_any} | "
            f"{m_scores['kanzlei_synth_v1']['med_conf']:.3f} | {m_scores['zurich_16c_synth']['med_conf']:.3f} | "
            f"{m_scores['kurrent_comm']['med_conf']:.3f} | {m_scores['humanist_16c']['med_conf']:.3f} | "
            f"{m_scores['ppocrv6_medium']['med_conf']:.3f} | **`{best_m}`** | {'; '.join(page_syms) or '—'} |"
        )

        enriched[sid] = {
            "meta": {k: v for k, v in s.items() if k not in ("image_wsl", "seg_overlay_wsl")},
            "masker_layout": pred.layout_type,
            "safe_to_strip_bleed": bool(pred.safe_to_strip_bleed),
            "n_blla_lines": res["n_blla_lines"],
            "best_conf_model": best_m,
            "models": m_scores,
        }

        if Path(s["seg_overlay_path"]).exists():
            im_ov = Image.open(s["seg_overlay_path"]).convert("RGB")
            im_ov.thumbnail((360, 480))
            blla_thumbs.append((f"{sid} (L={res['n_blla_lines']})", im_ov))

    # Stratum summary table
    md.extend([
        "",
        "## 2. Stratum Average `med_conf` Summary",
        "",
        "| Stratum | `kanz_syn` | `zurich16` | `kurrent` | `hum_16c` | `pp_med` |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for st, mm in sorted(stratum_model_confs.items()):
        vals = [f"{(sum(mm.get(t, [0.0])) / max(1, len(mm.get(t, [])))):.3f}" for t, _ in CANDIDATE_MODELS]
        md.append(f"| `{st}` | " + " | ".join(vals) + " |")

    # Emitted symbol inventory across all benchmarked pages
    md.extend([
        "",
        "## 3. Target Alchemical & Apothecary Symbol Detections Across All Benchmarked Pages",
        "",
        "| Model | Total Symbol Hits | Distinct Symbols Emitted |",
        "|---|---:|---|",
    ])
    for m_tag, _ in CANDIDATE_MODELS:
        cnt = model_sym_totals[m_tag]
        detail = ", ".join(f"`{ch}`×{n}" for ch, n in cnt.most_common()) or "*(none)*"
        md.append(f"| `{m_tag}` | {sum(cnt.values())} | {detail} |")

    # Sample transcript snippets (first 10 lines per page for top 3 models)
    md.extend(["", "## 4. Side-by-Side Transcript Snippets (First 8 Lines per Sample)", ""])
    for s in samples_spec:
        sid = s["sample_id"]
        md.append(f"### `{sid}` — {s['vol_short']} (p.{s['page_1based']}, `{s['stratum']}`)")
        for m_tag in ("kanzlei_synth_v1", "zurich_16c_synth", "kurrent_comm", "humanist_16c", "ppocrv6_medium"):
            ms = enriched[sid]["models"][m_tag]
            lns = [l["text"] for l in ms["lines"] if l["text"]][:8]
            md.append(f"- **`{m_tag}`** (`med={ms['med_conf']:.3f}`, `p10={ms['p10_conf']:.3f}`, `n={ms['n_lines_kept']}`):")
            for ln in lns:
                md.append(f"  > {ln}")
        md.append("")

    # Build BLLA contact sheet
    if blla_thumbs:
        cols = 4
        rows_n = (len(blla_thumbs) + cols - 1) // cols
        cw, ch = 380, 510
        sheet = Image.new("RGB", (cols * cw, rows_n * ch), (24, 24, 28))
        dr = ImageDraw.Draw(sheet)
        for idx, (lbl, im) in enumerate(blla_thumbs):
            rr, cc = divmod(idx, cols)
            sheet.paste(im, (cc * cw + 10, rr * ch + 26))
            dr.text((cc * cw + 10, rr * ch + 6), lbl[:48], fill=(245, 245, 245))
        sheet.save(QC_DIR / "contact_sheet_blla.jpg", quality=84)

    OUT_JSON.write_text(json.dumps(enriched, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON}, {OUT_MD}, and {QC_DIR / 'contact_sheet_blla.jpg'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
