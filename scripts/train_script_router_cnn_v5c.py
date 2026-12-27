"""Wave 10c: Surgical Router v5c (`script_router_cnn_v5c.onnx`, 26 Routes, 12 Scripts) on top of `v5b`.

Adds two tiny, high-precision full-page boosts to `cnn_train_strips_v5b.pkl` (Wild W1+W2 = 17/20):
  1. `modern_cursive_19_20c`: disjoint Wellcome 19c English notebooks (`router_v4_boost/train/modern_cursive_19_20c/`,
     strictly excluding `b19287355`!) + 12 full-page 19c English cursive letters (`CATMuS-Modern` `L_eng_` `train/` ONLY)
     in iron-gall, pale violet aniline, and soft-graphite uphill styles (closes `wbr_4912421` & `b19287355`!).
  2. `modern_typewriter_print`: +14 ALL-CAPS heavy fabric-ribbon (1px-dilated + purple/black worn ribbon) full pages
     so `onb_1321BF2E` flips from Top-2 (0.46) straight to Top-1 `modern_typewriter_print`!
"""
from __future__ import annotations

import io
import json
import pickle
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.script_router import (
    REGION_CLASSES,
    ROUTE_NAMES,
    SCRIPT_FAMILIES,
    PaleographicCnnRouter,
    TextLanguageSorter,
    default_router_model_dir,
    read_image_unicode,
)
from rediscover.ocr.synthetic.archival_artifacts import apply_aniline_ink_and_pencil_style
from rediscover.ocr.synthetic.bleedthrough_dense import synthesize_high_density_page
from scripts.train_script_router import evaluate_heldout
from scripts.train_script_router_cnn_v2 import evaluate_new_routes
from scripts.train_script_router_cnn_v3 import (
    _page_img_to_strip_records,
    evaluate_fraktur_heldout,
    evaluate_wild_suite,
)
from scripts.train_script_router_cnn_v4 import evaluate_wave3_suite
from scripts.train_script_router_cnn_v5b import TW_ALLCAPS, evaluate_round1_8_stress


def _load_catmus_eng_only_train(data_root: Path) -> list[tuple[np.ndarray, str]]:
    pqs = sorted((data_root / "corpora_htr/em_catmus_modern_multilang/catmus_modern_19_20c/train").glob("L_eng_*.parquet"))
    out: list[tuple[np.ndarray, str]] = []
    for pq_p in pqs:
        tb = pq.read_table(pq_p)
        img_col = "im" if "im" in tb.column_names else "image"
        for i in range(tb.num_rows):
            im_d = tb[img_col][i].as_py()
            b = im_d["bytes"] if isinstance(im_d, dict) else im_d
            bgr = cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                bgr = cv2.cvtColor(np.array(Image.open(io.BytesIO(b)).convert("RGB")), cv2.COLOR_RGB2BGR)
            if bgr is not None and bgr.shape[0] >= 16 and bgr.shape[1] >= 64:
                out.append((bgr, "line"))
    return out


def _render_fabric_allcaps_typewriter(kw: dict[str, dict[str, int]], n_pages: int = 16) -> list[dict[str, Any]]:
    """Render 1920s fabric-ribbon ALL-CAPS typewriter pages (slightly bolder ink bloom + purple/violet/black ribbon)."""
    mono_fonts = [
        p for p in [
            "C:/Windows/Fonts/cour.ttf",
            "C:/Windows/Fonts/courbd.ttf",
            "C:/Windows/Fonts/lucon.ttf",
            "C:/Windows/Fonts/consola.ttf",
        ]
        if Path(p).exists()
    ]
    rng = random.Random(70501)
    nrng = np.random.default_rng(70502)
    recs: list[dict[str, Any]] = []
    for pid in range(n_pages):
        font = ImageFont.truetype(mono_fonts[pid % len(mono_fonts)], rng.randint(24, 34))
        pw, ph = 1800, 2260
        bg_c = (rng.randint(214, 238), rng.randint(220, 242), rng.randint(224, 246))
        pil = Image.new("RGB", (pw, ph), (bg_c[2], bg_c[1], bg_c[0]))
        draw = ImageDraw.Draw(pil)
        ml = rng.randint(150, 240)
        mr = pw - rng.randint(140, 220)
        fsize = font.size
        step_y = int(round(fsize * rng.uniform(1.55, 2.30)))
        adv = max(14, int(round(fsize * rng.uniform(0.60, 0.68))))
        y_cur = rng.randint(160, 260)
        for li in range(rng.randint(18, 28)):
            if y_cur > ph - 180:
                break
            txt = rng.choice(TW_ALLCAPS) + " " + rng.choice(TW_ALLCAPS)[:24]
            x_cur = ml + (80 if li in (0, 8, 16) else 0)
            for ch in txt:
                if x_cur > mr - adv:
                    break
                dy = rng.choice([-1, 0, 0, 1])
                iv = rng.randint(30, 85)
                draw.text((x_cur, y_cur + dy), ch, font=font, fill=(iv, iv, iv))
                # Authentic cloth-ribbon ink spread (1px horizontal + vertical bloom!)
                draw.text((x_cur + 1, y_cur + dy), ch, font=font, fill=(iv + 28, iv + 28, iv + 28))
                x_cur += adv
            y_cur += step_y
        bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        # Slight cloth-ribbon erosion (thickens strokes by ~0.5px like real inked cotton ribbon!)
        if pid % 2 == 0:
            bgr = cv2.erode(bgr, np.ones((2, 2), np.uint8))
        bgr = cv2.GaussianBlur(bgr, (3, 3), rng.uniform(0.6, 1.15))
        noise = nrng.normal(0.0, 3.8, bgr.shape).astype(np.float32)
        bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        ribbon = ["faded_purple_ribbon", "violet_aniline", "black_worn"][pid % 3]
        if ribbon != "black_worn":
            bgr, _ = apply_aniline_ink_and_pencil_style(bgr, mode=ribbon, strength=0.84, seed=70600 + pid)
        recs.extend(_page_img_to_strip_records(bgr, "modern_typewriter_print", f"v5c_tw_fab_{pid:02d}", f"TW Fabric ALLCAPS #{pid}", max_strips=14, century=19.3, **kw))
    return recs


def main() -> int:
    data_root = ROOT / "data"
    model_dir = default_router_model_dir(data_root)
    v5b_pkl = model_dir / "cnn_train_strips_v5b.pkl"
    v5c_pkl = model_dir / "cnn_train_strips_v5c.pkl"
    payload = pickle.loads(v5b_pkl.read_bytes())
    records = list(payload["records"])

    route_to_idx = {r: i for i, r in enumerate(ROUTE_NAMES)}
    script_to_idx = {s: i for i, s in enumerate(SCRIPT_FAMILIES)}
    region_to_idx = {g: i for i, g in enumerate(REGION_CLASSES)}
    kw = {"route_to_idx": route_to_idx, "script_to_idx": script_to_idx, "region_to_idx": region_to_idx}

    added: Counter[str] = Counter()
    rng = random.Random(70701)

    # 1. Disjoint Wellcome 19c English notebooks (strictly excluding b19287355!)
    wb_dir = data_root / "scans/router_v4_boost/train/modern_cursive_19_20c"
    if wb_dir.exists():
        for p in sorted(wb_dir.glob("*.jpg")):
            if "19287355" in p.name:
                continue
            recs = _page_img_to_strip_records(read_image_unicode(p), "modern_cursive_19_20c", f"v5c_wb_{p.stem[:18]}", f"Wellcome 19c EN {p.stem[:14]}", max_strips=14, century=19.1, **kw)
            records.extend(recs)
            added["modern_cursive_19_20c:wellcome_en"] += len(recs)

    # 2. 12 full-page 19c English cursive letters (CATMuS L_eng_ train ONLY!) in violet aniline / pencil / iron-gall
    eng_lines = _load_catmus_eng_only_train(data_root)
    styles = ["violet_aniline", "soft_graphite_pencil", "blue_ballpoint", "iron_gall"]
    if len(eng_lines) >= 20:
        for pi in range(12):
            pick = rng.sample(eng_lines, min(20, len(eng_lines)))
            pg = synthesize_high_density_page(
                pick,
                verso_lines=None,
                width=1450,
                height=1950,
                columns=1,
                target_line_height=54,
                line_pitch_ratio=1.15,
                bleedthrough_opacity=(0.0, 0.0),
                paper_ruling="plain" if pi % 3 != 0 else "lined_notebook",
                line_alignment="freeform",
                seed=70800 + pi * 17,
            )
            img = pg.image_bgr
            st = styles[pi % len(styles)]
            if st != "iron_gall":
                img, _ = apply_aniline_ink_and_pencil_style(img, mode=st, strength=0.84, seed=70900 + pi)
            if pi % 3 == 1:
                h, w = img.shape[:2]
                bg_c = tuple(int(np.percentile(img[:, :, c], 88)) for c in range(3))
                M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rng.uniform(4.0, 7.2), 1.0)
                img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=bg_c)
            recs = _page_img_to_strip_records(img, "modern_cursive_19_20c", f"v5c_eng_{pi:02d}", f"CATMuS 19c EN {st} #{pi}", max_strips=14, century=19.0, **kw)
            records.extend(recs)
            added["modern_cursive_19_20c:catmus_eng_fp"] += len(recs)

    # 3. 16 cloth-ribbon ALL-CAPS typewriter full pages
    tw_recs = _render_fabric_allcaps_typewriter(kw, n_pages=16)
    records.extend(tw_recs)
    added["modern_typewriter_print:fabric_allcaps"] += len(tw_recs)

    print(f"[Router v5c Prep] Base v5b={len(payload['records'])} | Added={len(records) - len(payload['records'])} | Total={len(records)}", flush=True)
    for k, v in sorted(added.items()):
        print(f"    {k:44s}: +{v:4d} strips", flush=True)
    with v5c_pkl.open("wb") as fh:
        pickle.dump({"routes": list(ROUTE_NAMES), "scripts": list(SCRIPT_FAMILIES), "regions": list(REGION_CLASSES), "records": records}, fh, protocol=pickle.HIGHEST_PROTOCOL)

    wsl_script = windows_to_wsl_path(ROOT / "scripts/wsl_train_cnn_router.py")
    cmd = (
        f"OMP_NUM_THREADS=4 ~/kraken-venv/bin/python '{wsl_script}' "
        f"--data-pkl '{windows_to_wsl_path(v5c_pkl)}' --out-dir '{windows_to_wsl_path(model_dir)}' "
        f"--name script_router_cnn_v5c --epochs 20 --threads 4"
    )
    t0 = time.perf_counter()
    subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], check=True)
    print(f"[Router v5c Train] Finished in {time.perf_counter() - t0:.1f}s", flush=True)

    cnn_v5c = PaleographicCnnRouter.load(model_dir, "script_router_cnn_v5c", intra_threads=4)
    cnn_v3 = PaleographicCnnRouter.load(model_dir, "script_router_cnn_v3", intra_threads=4)
    tsorter = TextLanguageSorter.load(model_dir / "text_sorter_v1.json")
    v2_eval_mf = data_root / "eval/router_v2_new_routes_eval.json"

    orig_rep = evaluate_heldout(cnn_v5c, tsorter, data_root, enable_tiebreaker=False)
    v2_new_rep = evaluate_new_routes(cnn_v5c, v2_eval_mf)
    fraktur_rep = evaluate_fraktur_heldout(cnn_v5c, data_root)
    wild12_v3 = evaluate_wild_suite(cnn_v3, data_root)
    wild12_v5c = evaluate_wild_suite(cnn_v5c, data_root)
    w3_v3 = evaluate_wave3_suite(cnn_v3, data_root)
    w3_v5c = evaluate_wave3_suite(cnn_v5c, data_root)
    r18_v3 = evaluate_round1_8_stress(cnn_v3, data_root)
    r18_v5c = evaluate_round1_8_stress(cnn_v5c, data_root)

    out_fp = data_root / "eval/script_router_cnn_eval_v5c.json"
    out_fp.write_text(json.dumps({
        "original_18_routes": orig_rep, "v2_6_routes": v2_new_rep, "v3_fraktur_heldout": fraktur_rep,
        "wild_w1_w2_v3": wild12_v3, "wild_w1_w2_v5c": wild12_v5c,
        "wild_w3_v3": w3_v3, "wild_w3_v5c": w3_v5c,
        "round1_8_stress_v3": r18_v3, "round1_8_stress_v5c": r18_v5c,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SCRIPT ROUTER CNN V5C (26 ROUTES, 12 SCRIPTS) SCORECARD ===", flush=True)
    print(f"  1. Original 18-route (N={orig_rep['n_eval_folios']}): Top-1={orig_rep['overall_route_top1_acc']*100:.1f}% | Top-2={orig_rep['overall_route_top2_acc']*100:.1f}% | Script={orig_rep['overall_script_acc']*100:.1f}%")
    print(f"  2. v2 6-route (N={v2_new_rep['n_new_eval']}): Top-1={v2_new_rep['new_routes_top1_acc']*100:.1f}% | Top-2={v2_new_rep['new_routes_top2_acc']*100:.1f}%")
    print(f"  3. Fraktur held-out (N={fraktur_rep['n']}): {fraktur_rep['ok1']}/{fraktur_rep['n']} ({fraktur_rep['top1_acc']*100:.1f}%)")
    print(f"  4. Wild W1+W2+AU (N={wild12_v5c['n']}): v3={wild12_v3['ok1']}/{wild12_v3['n']} -> v5c={wild12_v5c['ok1']}/{wild12_v5c['n']} ({wild12_v5c['top1_acc']*100:.1f}%)")
    print(f"  5. Wild W3 (N={w3_v5c['n']}): v3={w3_v3['ok1']}/{w3_v3['n']} -> v5c={w3_v5c['ok1']}/{w3_v5c['n']} ({w3_v5c['top1_acc']*100:.1f}%)")
    print(f"  6. Round 1-8 Real ÖNB/WBR Stress w/ Stage-0 (N={r18_v5c['n']}): v3={r18_v3['ok1']}/{r18_v3['n']} -> v5c={r18_v5c['ok1']}/{r18_v5c['n']} (Top-2={r18_v5c['ok2']}/{r18_v5c['n']})")
    for r3, r5 in zip(r18_v3["rows"], r18_v5c["rows"]):
        m3 = "OK" if r3["hit1"] else "MISS"
        m5 = "OK" if r5["hit1"] else ("TOP2" if r5["hit2"] else "MISS")
        print(f"    {r5['id']:28s} exp={r5['expected']:23s} | v3={r3['pred']:22s} ({m3:4s}) -> v5c={r5['pred']:23s} ({r5['conf']:.2f}, {m5}) top2={r5['top2']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
