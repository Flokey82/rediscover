#!/usr/bin/env python3
"""Head-to-head random-page HTR benchmark across the 5 bavarikon rural court & council books.

Samples 3 random non-blank pages per book (15 pages total, fixed seed), runs candidate
specialist checkpoints on RTX 5060 Ti CUDA, saves visual QC overlays + line-by-line
transcripts + confidence stats in data/eval/bavarikon_sample_qc/ so we can audit real
accuracy BEFORE committing to full-book transcription.

Usage:
  .venv/Scripts/python.exe scripts/benchmark_bavarikon_samples.py --wait-for-fugger
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SCAN_ROOT = ROOT / "data/scans/bavarikon_rural_courts"
FUGGER_LOCKS = ROOT / "data/exports/fuggerzeitungen_corpus/locks"
EVAL_DIR = ROOT / "data/eval/bavarikon_sample_qc"

BOOK_CANDIDATES: list[dict[str, Any]] = [
    {
        "slug": "01_wasserburg_wendelbuecher_1598_1612",
        "title": "#1 Wasserburg Wendelbücher (1598-1612, Kanzlei)",
        "models": [
            "german_kanzlei_commercial_ppocrv6_ft.safetensors",
            "german_kanzlei_ppocrv6_ft.safetensors",
            "german_kurrent_ppocrv6_ft_synth_v2.safetensors",
        ],
    },
    {
        "slug": "02_brandstetten_verhoer_1762_1799",
        "title": "#2 Hofmark Brandstetten Verhörprotokoll (1762-1799, Bavarian Kurrent)",
        "models": [
            "german_kurrent_ppocrv6_ft_synth_v2.safetensors",
            "german_kurrent_ppocrv6_ft.safetensors",
            "german_kanzlei_commercial_ppocrv6_ft.safetensors",
        ],
    },
    {
        "slug": "03_wasserburg_ratsprotokoll_1620",
        "title": "#3 Wasserburg Ratsprotokoll (1620, Kanzlei)",
        "models": [
            "german_kanzlei_commercial_ppocrv6_ft.safetensors",
            "german_kanzlei_ppocrv6_ft.safetensors",
            "german_kurrent_ppocrv6_ft_synth_v2.safetensors",
        ],
    },
    {
        "slug": "04_thum_vs_froehlich_1620",
        "title": "#4 Christoph Thum vs. Hans Fröhlich (1620, Glazier Slander Kanzlei)",
        "models": [
            "german_kanzlei_commercial_ppocrv6_ft.safetensors",
            "german_kanzlei_ppocrv6_ft.safetensors",
        ],
    },
    {
        "slug": "05_bauernaufstand_1705_1706",
        "title": "#5 Bauernaufstand 1705/06 (1914 Printed German Antiqua)",
        "models": [
            "pp-ocrv6-medium.safetensors",
            "modern_cursive_ppocrv6_ft.safetensors",
            "western_humanist_16c_ppocrv6_ft_synth_v1.safetensors",
        ],
    },
]


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def _wait_for_ready() -> None:
    waited_gpu = False
    while True:
        cuda_busy = False
        if FUGGER_LOCKS.exists():
            for lf in FUGGER_LOCKS.glob("Cod_*.lock"):
                try:
                    if json.loads(lf.read_text(encoding="utf-8")).get("backend") == "cuda":
                        cuda_busy = True
                        break
                except Exception:
                    pass
        metas_ready = all((SCAN_ROOT / b["slug"] / "pages_meta.json").exists() for b in BOOK_CANDIDATES)
        if not cuda_busy and metas_ready:
            if waited_gpu:
                print("[READY] Fuggerzeitungen CUDA finished + all 5 bavarikon books downloaded!", flush=True)
            return
        if not waited_gpu:
            print(f"[WAIT] Waiting for Fuggerzeitungen CUDA (busy={cuda_busy}) + bavarikon downloads (ready={metas_ready})...", flush=True)
            waited_gpu = True
        time.sleep(20.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-for-fugger", action="store_true")
    ap.add_argument("--per-book", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.wait_for_fugger:
        _wait_for_ready()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    plan: list[dict[str, Any]] = []
    for b in BOOK_CANDIDATES:
        meta = json.loads((SCAN_ROOT / b["slug"] / "pages_meta.json").read_text(encoding="utf-8"))
        # Pick from interior non-blank pages (skip front/back covers & very sparse pages)
        nb = [p for p in meta["pages"] if not p["is_blank"] and p["ink_frac"] >= 0.012]
        if len(nb) < args.per_book:
            nb = [p for p in meta["pages"] if not p["is_blank"]]
        # Stratified: pick 1 early, 1 mid, 1 late page so we test different scribes/years!
        n = len(nb)
        if n >= 3 and args.per_book == 3:
            thirds = [nb[n // 10 : n // 3], nb[n // 3 : (2 * n) // 3], nb[(2 * n) // 3 : (9 * n) // 10]]
            chosen = [rng.choice(t) for t in thirds if t]
        else:
            chosen = rng.sample(nb, min(args.per_book, n))
        plan.append({
            "slug": b["slug"],
            "title": b["title"],
            "models": b["models"],
            "pages": chosen,
        })

    plan_fp = EVAL_DIR / "sample_plan.json"
    plan_fp.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    worker_py = EVAL_DIR / "_bench_worker.py"
    worker_py.write_text(r'''import json, os, sys, time
from pathlib import Path
from PIL import Image, ImageDraw
import torch
from kraken import blla, rpred
from kraken.configs import RecognitionInferenceConfig
from kraken.lib import vgsl
from kraken.models import load_models

plan_fp = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
plan = json.loads(plan_fp.read_text(encoding="utf-8"))

def to_wsl(p: str) -> str:
    p = p.replace("\\", "/")
    if len(p) >= 2 and p[1] == ":":
        return f"/mnt/{p[0].lower()}{p[2:]}"
    return p

torch.set_num_threads(4)
seg_model = vgsl.TorchVGSLModel.load_model(os.path.expanduser("~/kraken-models/blla_wave10_commercial.mlmodel"))
loaded = {}

def get_model(mfile: str):
    if mfile not in loaded:
        mp = os.path.expanduser(f"~/kraken-models/{mfile}")
        m = load_models(mp, tasks=["recognition"])[0]
        m.prepare_for_inference(RecognitionInferenceConfig(
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            device=1 if torch.cuda.is_available() else "auto",
            precision="32-true",
            num_threads=4,
            num_line_workers=0,
            batch_size=32,
            bidi_reordering="L",
        ))
        loaded[mfile] = m
    return loaded[mfile]

results = []
for b in plan:
    slug = b["slug"]
    print(f"\n=== {b['title']} ===", flush=True)
    b_res = {"slug": slug, "title": b["title"], "pages": []}
    for p in b["pages"]:
        im = Image.open(to_wsl(p["local_path"])).convert("RGB")
        seg = blla.segment(im, model=seg_model, device="cuda:0")
        # Save visual segmentation overlay crop (top 55% + full scaled) for human/agent QC
        vis = im.copy()
        dr = ImageDraw.Draw(vis)
        for ln in seg.lines:
            pts = [tuple(pt) for pt in ln.baseline]
            if len(pts) >= 2:
                dr.line(pts, fill=(220, 40, 40), width=3)
        vis_fp = out_dir / f"{slug}_p{p['page_num']:04d}_seg.jpg"
        vis.thumbnail((1200, 1800))
        vis.save(vis_fp, quality=88)

        # Also save clean un-annotated copy for reading
        clean_fp = out_dir / f"{slug}_p{p['page_num']:04d}_clean.jpg"
        im_c = im.copy()
        im_c.thumbnail((1200, 1800))
        im_c.save(clean_fp, quality=90)

        p_entry = {
            "page_num": p["page_num"],
            "bavarikon_url": p["bavarikon_url"],
            "n_seg_lines": len(seg.lines),
            "clean_img": str(clean_fp),
            "seg_img": str(vis_fp),
            "models": {},
        }
        for mfile in b["models"]:
            rec = get_model(mfile)
            t0 = time.perf_counter()
            recs = list(rec.predict(im, seg))
            dt = round(time.perf_counter() - t0, 2)
            lines, lconfs = [], []
            for r in recs:
                txt = " ".join((r.prediction or "").split())
                if txt:
                    lines.append(txt)
                    if getattr(r, "confidences", None):
                        lconfs.append(sum(r.confidences) / max(1, len(r.confidences)))
            mean_c = round(sum(lconfs) / max(1, len(lconfs)), 4) if lconfs else 0.0
            p10_c = round(sorted(lconfs)[max(0, int(0.1 * len(lconfs)) - 1)], 4) if lconfs else 0.0
            p_entry["models"][mfile] = {
                "n_lines": len(lines),
                "n_words": sum(len(x.split()) for x in lines),
                "mean_conf": mean_c,
                "p10_conf": p10_c,
                "sec": dt,
                "lines": lines,
            }
            sample = " / ".join(lines[:3])[:140]
            print(f"  p{p['page_num']:04d} [{mfile:46s}] {len(lines):2d}L conf={mean_c:.3f} (p10={p10_c:.3f}) | {sample}", flush=True)
        b_res["pages"].append(p_entry)
    results.append(b_res)

(out_dir / "benchmark_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
print("\nBENCHMARK_COMPLETE", flush=True)
''', encoding="utf-8", newline="\n")

    cmd = f"export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; ~/kraken-cuda-venv/bin/python {win_to_wsl(worker_py)!r} {win_to_wsl(plan_fp)!r} {win_to_wsl(EVAL_DIR)!r}"
    proc = subprocess.Popen(
        ["wsl.exe", "--", "bash", "-lc", cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    for ln in proc.stdout:
        if "RuntimeWarning" not in ln and "As = 1.0" not in ln and "t1 = (" not in ln and "t2 = " not in ln:
            print(ln, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Benchmark failed rc={rc}")

    # Build human-readable Markdown summary
    results = json.loads((EVAL_DIR / "benchmark_results.json").read_text(encoding="utf-8"))
    md = ["# bavarikon Random-Page HTR Benchmark (15 Stratified Pages Across 5 Books)", ""]
    for b in results:
        md.append(f"## {b['title']}")
        md.append("")
        md.append("| Model | Mean Conf | P10 Conf | Total Lines | Total Words |")
        md.append("|---|---:|---:|---:|---:|")
        mnames = list(b["pages"][0]["models"].keys()) if b["pages"] else []
        for m in mnames:
            mcs = [p["models"][m]["mean_conf"] for p in b["pages"]]
            p10s = [p["models"][m]["p10_conf"] for p in b["pages"]]
            tls = sum(p["models"][m]["n_lines"] for p in b["pages"])
            tws = sum(p["models"][m]["n_words"] for p in b["pages"])
            md.append(f"| `{m}` | {sum(mcs)/len(mcs):.4f} | {sum(p10s)/len(p10s):.4f} | {tls} | {tws} |")
        md.append("")
        for p in b["pages"]:
            md.append(f"### Page {p['page_num']} (`{p['n_seg_lines']}` segmented lines) — [bavarikon]({p['bavarikon_url']})")
            for m, d in p["models"].items():
                md.append(f"- **`{m}`** (conf `{d['mean_conf']:.3f}`, p10 `{d['p10_conf']:.3f}`):")
                for ln_txt in d["lines"][:8]:
                    md.append(f"  > {ln_txt}")
            md.append("")
    (EVAL_DIR / "BENCHMARK_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Saved report -> {EVAL_DIR / 'BENCHMARK_REPORT.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
