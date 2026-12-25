"""Wave 8b: Train & Zero-Leakage Evaluate `script_router_cnn_v4.onnx` (25 Routes, 12 Scripts).

Extends `data/models/script_router/cnn_train_strips_v3.pkl` (9,128 strips across 25 routes)
with the two targeted CPU-only micro-boosts discovered in Waves 2 & 3:
  1. `modern_cursive_19_20c` — disjoint Wellcome Open 19c/20c full-page ruled/lined notebooks
     (strictly excluding b19287355!) + 4 synthetic high-density ruled blue-paper bleed-through pages
     built from CATMuS/modern train parquet via `synthesize_high_density_page()`.
  2. `ethiopic_geez`         — disjoint DigiVatLib full-page B&W microfilm Ethiopic codices
     (`Vat.et.35`, `Vat.et.40`, `Vat.et.10` — strictly excluding `Vat.et.30` and `Vat.et.1`!).

Uses `strip_institutional_footer_bar` + the new 3-column `extract_page_line_strips`.
Trains MobileNetV3-Small strictly on WSL2 CPU (`~/kraken-venv`, `--threads 5`, zero GPU contention),
keeping `script_router_cnn_v3.onnx` intact!
Evaluates zero-leakage across ALL 5 suites (18-route orig, 6-route v2, Fraktur, Wave 1+2+AU N=20, Wave 3 N=7).
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.script_router import (
    REGION_CLASSES,
    ROUTE_NAMES,
    ROUTER_ROUTES,
    SCRIPT_FAMILIES,
    PaleographicCnnRouter,
    TextLanguageSorter,
    default_router_model_dir,
    read_image_unicode,
)
from rediscover.ocr.synthetic.bleedthrough_dense import synthesize_high_density_page
from scripts.train_script_router import evaluate_heldout
from scripts.train_script_router_cnn_v2 import evaluate_new_routes
from scripts.train_script_router_cnn_v3 import (
    _page_img_to_strip_records,
    evaluate_fraktur_heldout,
    evaluate_wild_suite,
)


def _synth_ruled_modern_pages(data_root: Path, n_pages: int = 4) -> list[tuple[str, np.ndarray]]:
    """Build synthetic high-density ruled-paper bleed-through notebook pages strictly from CATMuS/modern train."""
    pqs = sorted((data_root / "corpora_htr/em_catmus_modern_multilang/catmus_modern_19_20c/train").glob("*.parquet"))
    if not pqs:
        return []
    lines: list[tuple[np.ndarray, str]] = []
    for pq_p in pqs[:4]:
        try:
            tb = pq.read_table(pq_p)
            img_col = "im" if "im" in tb.column_names else ("image" if "image" in tb.column_names else None)
            if not img_col:
                continue
            for i in range(min(35, tb.num_rows)):
                im_d = tb[img_col][i].as_py()
                b = im_d["bytes"] if isinstance(im_d, dict) else im_d
                arr = np.frombuffer(b, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    bgr = cv2.cvtColor(np.array(Image.open(io.BytesIO(b)).convert("RGB")), cv2.COLOR_RGB2BGR)
                if bgr is not None and bgr.shape[0] >= 14 and bgr.shape[1] >= 48:
                    lines.append((bgr, f"line_{i}"))
        except Exception:
            continue
    if len(lines) < 20:
        return []

    out = []
    for pi in range(n_pages):
        pg = synthesize_high_density_page(
            lines[(pi * 18) % len(lines) :][:34] or lines[:34],
            verso_lines=lines[::-1][:34],
            width=1300,
            height=1750,
            columns=1,
            target_line_height=54,
            line_pitch_ratio=0.84,
            bleedthrough_opacity=(0.30, 0.46),
            sharp_core_weight=0.40,
            verso_density_multiplier=1.7,
            bleedthrough_tint="blue_grey" if pi % 2 == 0 else "warm_brown",
            ruled_paper=True,
            paper_style="blue_notebook" if pi % 2 == 0 else "cream_letter",
            seed=4000 + pi * 31,
        )
        out.append((f"v4_synth_ruled_{pi:02d}", pg.image_bgr))
    return out


def prepare_v4_dataset(data_root: Path, v3_pkl: Path, out_pkl: Path) -> Path:
    if not v3_pkl.exists():
        raise FileNotFoundError(f"Missing base v3 pickle: {v3_pkl}")
    payload = pickle.loads(v3_pkl.read_bytes())
    records: list[dict[str, Any]] = list(payload["records"])
    base_n = len(records)

    route_to_idx = {r: i for i, r in enumerate(ROUTE_NAMES)}
    script_to_idx = {s: i for i, s in enumerate(SCRIPT_FAMILIES)}
    region_to_idx = {g: i for i, g in enumerate(REGION_CLASSES)}
    kw = {"route_to_idx": route_to_idx, "script_to_idx": script_to_idx, "region_to_idx": region_to_idx}

    boost_root = data_root / "scans/router_v4_boost/train"
    added: Counter[str] = Counter()

    # 1. modern_cursive_19_20c: full-page Wellcome ruled/lined notebooks + synthetic dense ruled bleed pages
    for p in sorted((boost_root / "modern_cursive_19_20c").glob("*.jpg")):
        recs = _page_img_to_strip_records(
            read_image_unicode(p), "modern_cursive_19_20c", f"v4_{p.stem[:22]}", f"Notebook {p.stem[:18]}",
            max_strips=16, century=19.2, **kw,
        )
        records.extend(recs)
        added["modern_cursive_19_20c:wellcome_nb"] += len(recs)

    for sid, bgr in _synth_ruled_modern_pages(data_root, n_pages=4):
        recs = _page_img_to_strip_records(
            bgr, "modern_cursive_19_20c", sid, f"Synth Ruled {sid}",
            max_strips=14, century=19.3, **kw,
        )
        records.extend(recs)
        added["modern_cursive_19_20c:synth_ruled_bleed"] += len(recs)

    # 2. ethiopic_geez: full-page B&W microfilm DigiVatLib scans (Vat.et.35/40/10, disjoint from Vat.et.30!)
    for p in sorted((boost_root / "ethiopic_geez").glob("*.jpg")):
        recs = _page_img_to_strip_records(
            read_image_unicode(p), "ethiopic_geez", f"v4_{p.stem[:20]}", f"Ethiopic BW {p.stem[:18]}",
            max_strips=14, century=17.0, **kw,
        )
        records.extend(recs)
        added["ethiopic_geez:vat_bw_fullpage"] += len(recs)

    print(f"[Router v4 Prep] Base v3={base_n} | Added={len(records)-base_n} | Total={len(records)}", flush=True)
    for k, v in sorted(added.items()):
        print(f"    {k:42s}: +{v:4d} strips", flush=True)

    rc = Counter(ROUTE_NAMES[r["route_idx"]] for r in records)
    for rn in ("modern_cursive_19_20c", "ethiopic_geez", "german_kurrent", "german_fraktur_print"):
        print(f"    [total] {rn:26s}: {rc.get(rn, 0):4d} strips", flush=True)

    with out_pkl.open("wb") as fh:
        pickle.dump(
            {"routes": list(ROUTE_NAMES), "scripts": list(SCRIPT_FAMILIES), "regions": list(REGION_CLASSES), "records": records},
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"[Router v4 Prep] Saved {out_pkl} ({out_pkl.stat().st_size / 1e6:.1f} MB)", flush=True)
    return out_pkl


def evaluate_wave3_suite(cnn: PaleographicCnnRouter, data_root: Path) -> dict[str, Any]:
    mf = data_root / "scans/diverse_stress_wave3/manifest.json"
    if not mf.exists():
        return {"n": 0, "ok1": 0, "ok2": 0, "top1_acc": 0.0, "top2_acc": 0.0, "rows": []}
    items = json.loads(mf.read_text(encoding="utf-8")).get("items", [])
    rows = []
    ok1 = ok2 = ok_sc = 0
    for it in items:
        ip = Path(it["path"])
        if not ip.is_absolute():
            ip = ROOT / ip
        if not ip.exists():
            continue
        res = cnn.route_image(ip, max_strips=12)
        pred_r = res.get("recommended_route") or ""
        top2 = [(x["route"] if isinstance(x, dict) else x[0]) for x in (res.get("top_routes") or [])[:2]]
        pred_s = res.get("primary_script") or ""
        exp_r = it["expected_route"]
        exp_s = it["expected_script"]
        h1 = pred_r == exp_r
        h2 = exp_r in top2
        hs = pred_s == exp_s
        ok1 += int(h1)
        ok2 += int(h2)
        ok_sc += int(hs)
        rows.append({
            "id": it["id"],
            "expected": exp_r,
            "pred": pred_r,
            "conf": round(float(res.get("confidence", 0.0)), 3),
            "top2": top2,
            "hit1": h1,
            "hit2": h2,
            "hit_script": hs,
        })
    n = max(1, len(rows))
    return {"n": len(rows), "ok1": ok1, "ok2": ok2, "ok_script": ok_sc, "top1_acc": round(ok1 / n, 4), "top2_acc": round(ok2 / n, 4), "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--wsl-threads", type=int, default=5)
    args = ap.parse_args()
    if args.all:
        args.prep = args.train = args.eval = True

    data_root = ROOT / "data"
    model_dir = default_router_model_dir(data_root)
    v3_pkl = model_dir / "cnn_train_strips_v3.pkl"
    v4_pkl = model_dir / "cnn_train_strips_v4.pkl"
    v2_eval_mf = data_root / "eval/router_v2_new_routes_eval.json"

    if args.prep:
        prepare_v4_dataset(data_root, v3_pkl, v4_pkl)

    if args.train:
        wsl_script = windows_to_wsl_path(ROOT / "scripts/wsl_train_cnn_router.py")
        wsl_pkl = windows_to_wsl_path(v4_pkl)
        wsl_out = windows_to_wsl_path(model_dir)
        cmd = (
            f"OMP_NUM_THREADS={args.wsl_threads} ~/kraken-venv/bin/python '{wsl_script}' "
            f"--data-pkl '{wsl_pkl}' --out-dir '{wsl_out}' "
            f"--name script_router_cnn_v4 --epochs {args.epochs} --threads {args.wsl_threads}"
        )
        print(f"[Router v4 Train] Running MobileNetV3-Small on CPU ({args.epochs} epochs, {args.wsl_threads} threads)...", flush=True)
        t0 = time.perf_counter()
        subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], check=True)
        print(f"[Router v4 Train] Finished in {time.perf_counter() - t0:.1f}s", flush=True)

    if args.eval:
        cnn_v4 = PaleographicCnnRouter.load(model_dir, "script_router_cnn_v4", intra_threads=4)
        cnn_v3 = PaleographicCnnRouter.load(model_dir, "script_router_cnn_v3", intra_threads=4)
        tsorter = TextLanguageSorter.load(model_dir / "text_sorter_v1.json")

        orig_rep = evaluate_heldout(cnn_v4, tsorter, data_root, enable_tiebreaker=False)
        v2_new_rep = evaluate_new_routes(cnn_v4, v2_eval_mf)
        fraktur_rep = evaluate_fraktur_heldout(cnn_v4, data_root)
        wild12_v3 = evaluate_wild_suite(cnn_v3, data_root)
        wild12_v4 = evaluate_wild_suite(cnn_v4, data_root)
        w3_v3 = evaluate_wave3_suite(cnn_v3, data_root)
        w3_v4 = evaluate_wave3_suite(cnn_v4, data_root)

        out_fp = data_root / "eval/script_router_cnn_eval_v4.json"
        out_fp.write_text(
            json.dumps(
                {
                    "original_18_routes": orig_rep,
                    "v2_6_routes": v2_new_rep,
                    "v3_fraktur_heldout": fraktur_rep,
                    "wild_w1_w2_v3": wild12_v3,
                    "wild_w1_w2_v4": wild12_v4,
                    "wild_w3_v3": w3_v3,
                    "wild_w3_v4": w3_v4,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print("\n=== SCRIPT ROUTER CNN V4 (25 ROUTES, 12 SCRIPTS + 3-COL SLICER) SCORECARD ===", flush=True)
        print(
            f"  1. Original 18-route suite (N={orig_rep['n_eval_folios']}): "
            f"Top-1={orig_rep['overall_route_top1_acc']*100:.1f}% | Top-2={orig_rep['overall_route_top2_acc']*100:.1f}% | Script={orig_rep['overall_script_acc']*100:.1f}%",
            flush=True,
        )
        print(
            f"  2. v2 6-route suite (N={v2_new_rep['n_new_eval']}): "
            f"Top-1={v2_new_rep['new_routes_top1_acc']*100:.1f}% | Top-2={v2_new_rep['new_routes_top2_acc']*100:.1f}%",
            flush=True,
        )
        print(
            f"  3. Fraktur held-out (N={fraktur_rep['n']}): {fraktur_rep['ok1']}/{fraktur_rep['n']} ({fraktur_rep['top1_acc']*100:.1f}%)",
            flush=True,
        )
        print(
            f"  4. Wild Wave 1+2+AU (N={wild12_v4['n']}): "
            f"v3={wild12_v3['ok1']}/{wild12_v3['n']} ({wild12_v3['top1_acc']*100:.1f}%) -> "
            f"v4={wild12_v4['ok1']}/{wild12_v4['n']} ({wild12_v4['top1_acc']*100:.1f}%) | v4 Top-2={wild12_v4['ok2']}/{wild12_v4['n']}",
            flush=True,
        )
        print(
            f"  5. Wild Wave 3 (N={w3_v4['n']}): "
            f"v3={w3_v3['ok1']}/{w3_v3['n']} ({w3_v3['top1_acc']*100:.1f}%) -> "
            f"v4={w3_v4['ok1']}/{w3_v4['n']} ({w3_v4['top1_acc']*100:.1f}%) | v4 Top-2={w3_v4['ok2']}/{w3_v4['n']} | Script={w3_v4['ok_script']}/{w3_v4['n']}",
            flush=True,
        )
        print("\n  Key Target Flips (v3 -> v4):", flush=True)
        for r3, r4 in list(zip(wild12_v3["rows"], wild12_v4["rows"])) + list(zip(w3_v3["rows"], w3_v4["rows"])):
            if r3["pred"] != r4["pred"] or not r4["hit1"]:
                m3 = "OK" if r3["hit1"] else "MISS"
                m4 = "OK" if r4["hit1"] else ("TOP2" if r4["hit2"] else "MISS")
                print(
                    f"    {r4['id']:30s} exp={r4['expected']:22s} | "
                    f"v3={r3['pred']:22s} ({m3:4s}) -> v4={r4['pred']:22s} ({r4['conf']:.2f}, {m4})",
                    flush=True,
                )
        print(f"\n  Saved Router v4 scorecard -> {out_fp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
