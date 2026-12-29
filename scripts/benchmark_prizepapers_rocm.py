#!/usr/bin/env python3
"""Benchmark a diverse multi-language Prize Papers bundle (1652-1815) on AMD Radeon 890M ROCm (or CPU).

Runs Visual Script Router v5 + BLLA Wave 10 segmentation (saving red-baseline overlays `*_seg.jpg`) +
head-to-head candidate Kraken 7 PP-OCRv6 specialists (`german_kurrent`, `german_kanzlei`, `modern_cursive_v3`,
`western_humanist_16c`, `pp-ocrv6-medium` 0-shot) across German, Dutch, French, English, and Spanish
captured maritime documents so we can plan targeted fine-tunes in parallel with RTX 5060 Ti workloads!
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.script_router import load_best_router
from wave6_ppocrv6_engine import ROCM_PY, win_to_wsl

QC_DIR = ROOT / "data/eval/prizepapers_qc"
BUNDLE_JSON = QC_DIR / "bundle_manifest.json"
SEG_MODEL = "~/kraken-models/blla_wave10_commercial.mlmodel"

CANDIDATE_MODELS = [
    ("ppocrv6_0shot", "~/kraken-models/pp-ocrv6-medium.safetensors"),
    ("modern_cursive_v3", "~/kraken-models/modern_cursive_ppocrv6_ft_synth_v3.safetensors"),
    ("german_kurrent_s2", "~/kraken-models/german_kurrent_ppocrv6_ft_synth_v2.safetensors"),
    ("german_kanzlei_s1", "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_synth_v1.safetensors"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=("rocm", "cpu"), default="rocm")
    args = ap.parse_args()

    items = json.loads(BUNDLE_JSON.read_text(encoding="utf-8"))
    if not items:
        raise SystemExit("No Prize Papers samples found in bundle_manifest.json")

    # 1. Run native Windows Visual Script Router v5 first (~0.2s/page on CPU)
    print(f"[1/2] Running Visual Script Router v5 on {len(items)} Prize Papers samples...", flush=True)
    router = load_best_router(prefer_cnn=True)
    routed_items = []
    for it in items:
        p = Path(it["image_path"])
        try:
            rr = router.route_image(p)
            route_id = str(rr.get("top_route") or rr.get("route_id") or rr.get("predicted_route") or rr) if isinstance(rr, dict) else getattr(rr, "route_id", str(rr))
            route_conf = float((rr.get("top_prob") or rr.get("confidence") or 0.0) if isinstance(rr, dict) else (getattr(rr, "confidence", 0.0) or 0.0))
        except Exception as e:
            route_id, route_conf = f"err:{e}", 0.0
        routed_items.append({
            **it,
            "image_path_wsl": win_to_wsl(p),
            "router_v5_route": route_id,
            "router_v5_conf": round(route_conf, 3),
        })
        print(f"  [ROUTER] {it['id']:24s} ({it['language_bucket']:7s}) -> {route_id} ({route_conf:.2f})", flush=True)

    spec_path = QC_DIR / "_bench_spec.json"
    out_json = QC_DIR / "prizepapers_benchmark.json"
    out_md = QC_DIR / "prizepapers_benchmark.md"
    spec_path.write_text(
        json.dumps(
            {
                "device": args.device,
                "seg_model": SEG_MODEL,
                "models": CANDIDATE_MODELS,
                "items": routed_items,
                "out_dir_wsl": win_to_wsl(QC_DIR),
                "out_json_wsl": win_to_wsl(out_json),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    worker_py = QC_DIR / "_bench_worker.py"
    worker_code = r'''
import json, os, time, unicodedata
from pathlib import Path
from PIL import Image, ImageDraw
from kraken import blla
from kraken.lib import vgsl
from kraken.models import load_models
from kraken.configs import RecognitionInferenceConfig

spec = json.loads(Path(os.environ["PP_BENCH_SPEC"]).read_text(encoding="utf-8"))
out_dir = Path(spec["out_dir_wsl"])
seg_dir = out_dir / "seg_overlays"
seg_dir.mkdir(parents=True, exist_ok=True)

use_gpu = (spec["device"] == "rocm")
seg_net = vgsl.TorchVGSLModel.load_model(os.path.expanduser(spec["seg_model"]))

def _crop_prizepapers_ruler(im: Image.Image) -> Image.Image:
    """Detect and crop off the white Prize Papers studio ruler card sitting above the black-table document."""
    import numpy as np
    arr = np.array(im)
    h, w = arr.shape[:2]
    gray = arr.mean(axis=2)
    # Row-wise brightness: ruler sits in top ~22% separated from the document below by a dark black-table gap!
    row_mean = gray.mean(axis=1)
    # Find the darkest black-table separator band between y=6% and y=26% (below the bright white ruler bar)
    y_start, y_end = int(h * 0.06), int(h * 0.26)
    dark_rows = [y for y in range(y_start, y_end) if row_mean[y] < 58.0]
    if dark_rows:
        cut_y = max(dark_rows)
        # Ensure real paper exists below cut_y
        if gray[cut_y + 10:].mean() > 55.0:
            return im.crop((0, cut_y, w, h))
    return im


segs = {}
imgs = {}
for it in spec["items"]:
    im = _crop_prizepapers_ruler(Image.open(it["image_path_wsl"]).convert("RGB"))
    imgs[it["id"]] = im
    # BLLA on CPU for ROCm stability / zero contention (Lesson #4.5)
    seg = blla.segment(im, model=seg_net, device="cpu")
    segs[it["id"]] = seg
    vis = im.copy()
    dr = ImageDraw.Draw(vis)
    for idx, ln in enumerate(seg.lines):
        bl = [tuple(p) for p in (ln.baseline or [])]
        if len(bl) >= 2:
            dr.line(bl, fill=(220, 30, 30), width=3)
    vis.save(seg_dir / f"{it['id']}_seg.jpg", quality=82)
    print(f"  [SEG] {it['id']}: {len(seg.lines)} lines", flush=True)

results = {
    it["id"]: {
        **it,
        "image_size": [imgs[it["id"]].width, imgs[it["id"]].height],
        "n_lines": len(segs[it["id"]].lines),
        "models": {},
    }
    for it in spec["items"]
}

for tag, mwsl in spec["models"]:
    mp = os.path.expanduser(mwsl)
    if not Path(mp).exists():
        print(f"  [SKIP] missing model {mp}", flush=True)
        continue
    print(f"\n[MODEL] {tag} ({Path(mp).name})", flush=True)
    net = load_models(mp, tasks=["recognition"])[0]
    cfg = RecognitionInferenceConfig(accelerator="cuda" if use_gpu else "cpu", device=1, precision="32-true", batch_size=16 if use_gpu else 8)
    net.prepare_for_inference(cfg)
    for it in spec["items"]:
        iid = it["id"]
        seg = segs[iid]
        if not seg.lines:
            results[iid]["models"][tag] = {"median_conf": 0.0, "n_words": 0, "sample_lines": [], "lines_detailed": []}
            continue
        t0 = time.time()
        preds = list(net.predict(imgs[iid], seg))
        lines = []
        lines_detailed = []
        confs = []
        for idx_p, p in enumerate(preds):
            txt = unicodedata.normalize("NFC", p.prediction.strip())
            if not txt:
                continue
            lc = float(sum(p.confidences) / len(p.confidences)) if p.confidences else 0.0
            lines.append(txt)
            confs.append(lc)
            pts = []
            if idx_p < len(seg.lines):
                ln_obj = seg.lines[idx_p]
                pts = list(ln_obj.boundary or []) or list(ln_obj.baseline or [])
            if pts:
                xs = [int(pt[0]) for pt in pts]
                ys = [int(pt[1]) for pt in pts]
                bbox = [min(xs), min(ys), max(xs), max(ys)]
            else:
                bbox = None
            lines_detailed.append({"text": txt, "confidence": round(lc, 4), "bbox": bbox})
        med = sorted(confs)[len(confs) // 2] if confs else 0.0
        n_words = sum(len(x.split()) for x in lines)
        results[iid]["models"][tag] = {
            "median_conf": round(med, 4),
            "n_words": n_words,
            "elapsed_s": round(time.time() - t0, 1),
            "sample_lines": lines[:8],
            "lines_detailed": lines_detailed,
        }
        print(f"  [{tag:18s}] {iid:24s} ({it['language_bucket']:7s}) | med={med:.4f} | {n_words:3d}w | {(lines[0] if lines else '')[:42]}", flush=True)
    del net

Path(spec["out_json_wsl"]).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
'''
    worker_py.write_text(worker_code.strip() + "\n", encoding="utf-8", newline="\n")

    print(f"\n[2/2] Running Kraken 7 Prize Papers A/B benchmark on {args.device.upper()}...", flush=True)
    if args.device == "rocm":
        cmd = (
            "HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 "
            "MIOPEN_FIND_MODE=FAST TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=3 "
            f"PP_BENCH_SPEC={win_to_wsl(spec_path)!r} {ROCM_PY} {win_to_wsl(worker_py)!r}"
        )
    else:
        cmd = f"OMP_NUM_THREADS=4 PP_BENCH_SPEC={win_to_wsl(spec_path)!r} ~/kraken-venv/bin/python {win_to_wsl(worker_py)!r}"
    proc = subprocess.run(["wsl", "--", "bash", "-lc", cmd], check=False)
    if proc.returncode != 0 or not out_json.exists():
        return int(proc.returncode or 1)

    res = json.loads(out_json.read_text(encoding="utf-8"))
    md = [
        "# Prize Papers Portal (1652–1815) — Multi-Language HTR & Router v5 Diagnostic Benchmark\n",
        "| Sample ID | Lang | Date | Doc Type | Lines | Router v5 | `ppocrv6_0shot` | `modern_cursive_v3` | `german_kurrent_s2` | `german_kanzlei_s1` |",
        "|---|---|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for iid, r in res.items():
        m = r["models"]
        def f(k):
            return f"{m[k]['median_conf']:.3f} ({m[k]['n_words']}w)" if k in m else "—"
        md.append(
            f"| `{iid}` | {r['language_bucket']} | {r['date'][:14]} | {r['doc_type'][:18]} | {r['n_lines']} | "
            f"`{r['router_v5_route']}` ({r['router_v5_conf']:.2f}) | {f('ppocrv6_0shot')} | {f('modern_cursive_v3')} | {f('german_kurrent_s2')} | {f('german_kanzlei_s1')} |"
        )
    # Run 2D archival table reconstruction on every page using its highest-confidence model
    import cv2
    import numpy as np
    from PIL import Image
    from rediscover.ocr.tables import reconstruct_archival_table

    tables_out: dict[str, dict] = {}
    for iid, r in res.items():
        best_tag, best_info = None, None
        for tag, info in (r.get("models") or {}).items():
            if not info.get("lines_detailed"):
                continue
            if best_info is None or info.get("median_conf", 0.0) > best_info.get("median_conf", 0.0):
                best_tag, best_info = tag, info
        if not best_info:
            continue
        im_pil = Image.open(r["image_path"]).convert("RGB")
        arr = np.array(im_pil)
        h_orig, w_orig = arr.shape[:2]
        # Match worker ruler crop for brace/rule alignment
        gray = arr.mean(axis=2)
        row_mean = gray.mean(axis=1)
        dark_rows = [y for y in range(int(h_orig * 0.12), int(h_orig * 0.30)) if row_mean[y] < 48.0]
        if dark_rows and gray[max(dark_rows) + 10 :].mean() > 55.0:
            arr = arr[max(dark_rows) :, :]
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        t_res = reconstruct_archival_table(best_info["lines_detailed"], bgr=bgr)
        if t_res.is_table:
            tables_out[iid] = {"model_used": best_tag, **t_res.to_dict()}
            r["reconstructed_table"] = {"model_used": best_tag, "n_rows": t_res.n_rows, "n_cols": t_res.n_cols, "mode": t_res.detection_mode, "markdown": t_res.markdown, "checksum": t_res.checksum}

    if tables_out:
        (QC_DIR / "prizepapers_tables.json").write_text(
            json.dumps(tables_out, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    for iid, r in res.items():
        md.append(f"\n## `{iid}` — {r['language_bucket']} | {r['title']} ({r['date']})\n")
        if r.get("reconstructed_table"):
            rt = r["reconstructed_table"]
            md.append(f"### Reconstructed 2D Table (`{rt['model_used']}`, {rt['n_rows']}×{rt['n_cols']}, mode=`{rt['mode']}`)\n")
            md.append(rt["markdown"])
            md.append("")
        for tag, info in r["models"].items():
            md.append(f"### `{tag}` (med={info['median_conf']:.4f}, {info['n_words']}w)\n```text")
            md.extend(info.get("sample_lines") or ["<empty>"])
            md.append("```")
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nDONE! Report written to {out_md} ({len(tables_out)} structured tables reconstructed)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
