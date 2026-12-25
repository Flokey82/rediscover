"""Track 2 (§14.1 P2): Train & Zero-Leakage Evaluate `script_router_cnn_v2.onnx` (24 Routes, 12 Scripts).

Expands `script_router_cnn_v1` (18 routes, 10 scripts) with 6 newly staged routes:
  19. `persian_nastaliq`         — HPMD `dataset/train` (158 pp train; `dataset/test` 44 pp strictly held out!)
  20. `ottoman_riqah`            — Akis Ottoman (`Apache-2.0`) + MAKHZAN `train_lines` (`test_lines` held out!)
  21. `hebrew_square_rashi_print`— BiblIA medieval codices (excluding `gold19_hebrew_biblia_codex`) + HeOCR `CC0-1.0`
  22. `modern_cursive_19_20c`    — `em_catmus_modern_multilang` 19th-c. parquets (disjoint manuscripts held out!)
  23. `tibetan_uchen`            — `BDRC/tibetan-script-classification-benchmark` (`MIT`, 80/20 disjoint split!)
  24. `glagolitic`               — DigiVatLib `Borg.ill.4` Croatian Glagolitic (first 15 folios train, last 5 held out!)

Trains MobileNetV3-Small in WSL2 (`scripts/wsl_train_cnn_router.py`) -> `data/models/script_router/script_router_cnn_v2.onnx`
(keeping `script_router_cnn_v1.onnx` intact!) and runs zero-leakage held-out evaluation on BOTH the original
18-route benchmark AND all 6 new routes.
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import random
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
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
    extract_page_line_strips,
    extract_soft_ink_strip,
    read_image_unicode,
)
from scripts.train_script_router import evaluate_heldout
from scripts.train_script_router_cnn import prepare_cnn_dataset


def _line_img_to_strip_record(
    bgr: np.ndarray,
    route: str,
    hand_id: str,
    label: str,
    *,
    region: str | None = None,
    century: float | None = None,
    route_to_idx: dict[str, int],
    script_to_idx: dict[str, int],
    region_to_idx: dict[str, int],
) -> dict[str, Any] | None:
    if bgr is None or bgr.size == 0 or bgr.shape[0] < 14 or bgr.shape[1] < 32:
        return None
    su8, meta = extract_soft_ink_strip(bgr, target_h=64, max_w=512)
    if meta.get("valid", 0.0) < 0.5 or su8.shape[1] < 32:
        return None
    cfg = ROUTER_ROUTES[route]
    return {
        "strip_u8": su8,
        "route_idx": route_to_idx[route],
        "script_idx": script_to_idx[cfg["script"]],
        "region_idx": region_to_idx[region or cfg["region"]],
        "century": float(century if century is not None else cfg["default_century"]),
        "hand_id": hand_id,
        "label": label,
    }


def _page_img_to_strip_records(
    bgr: np.ndarray,
    route: str,
    hand_id: str,
    label: str,
    *,
    max_strips: int = 8,
    region: str | None = None,
    century: float | None = None,
    route_to_idx: dict[str, int],
    script_to_idx: dict[str, int],
    region_to_idx: dict[str, int],
) -> list[dict[str, Any]]:
    if bgr is None or bgr.size == 0:
        return []
    strips, _ = extract_page_line_strips(bgr, max_strips=max_strips)
    out = []
    for st in strips:
        rec = _line_img_to_strip_record(
            st["image"],
            route,
            hand_id,
            label,
            region=region,
            century=century,
            route_to_idx=route_to_idx,
            script_to_idx=script_to_idx,
            region_to_idx=region_to_idx,
        )
        if rec is not None:
            out.append(rec)
    return out


def _bytes_to_bgr(b: bytes) -> np.ndarray | None:
    if not b:
        return None
    arr = np.frombuffer(b, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is not None:
        return bgr
    try:
        im = Image.open(io.BytesIO(b)).convert("RGB")
        return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def prepare_v2_dataset(data_root: Path, out_pkl: Path, eval_manifest_out: Path) -> Path:
    """Build 24-route zero-leakage soft-ink strip dataset + strictly disjoint new-route eval manifest."""
    # First run the canonical v1 prep (automatically inherits updated 24-route indices!)
    base_pkl = out_pkl.parent / "_tmp_v1_base_strips.pkl"
    prepare_cnn_dataset(data_root, base_pkl, max_pages_per_route=36, workers=4, seed=42)
    payload = pickle.loads(base_pkl.read_bytes())
    records: list[dict[str, Any]] = payload["records"]
    base_pkl.unlink(missing_ok=True)

    route_to_idx = {r: i for i, r in enumerate(ROUTE_NAMES)}
    script_to_idx = {s: i for i, s in enumerate(SCRIPT_FAMILIES)}
    region_to_idx = {g: i for i, g in enumerate(REGION_CLASSES)}
    kw = {"route_to_idx": route_to_idx, "script_to_idx": script_to_idx, "region_to_idx": region_to_idx}

    rng = random.Random(2026072)
    new_eval_items: list[dict[str, Any]] = []
    eval_cache_dir = data_root / "eval/router_v2_new_routes_cache"
    eval_cache_dir.mkdir(parents=True, exist_ok=True)

    # --- 19. persian_nastaliq (HPMD official train vs test!) ---
    hpmd_base = data_root / "corpora_htr/persian_hpmd_nc/extracted/persian_handwritten_dataset-main/dataset"
    hpmd_tr = sorted(p for ext in ("*.jpg", "*.png") for p in (hpmd_base / "train").rglob(ext))
    hpmd_te = sorted(p for ext in ("*.jpg", "*.png") for p in (hpmd_base / "test").rglob(ext))
    rng.shuffle(hpmd_tr)
    for p in hpmd_tr[:42]:
        bgr = read_image_unicode(p)
        records.extend(_page_img_to_strip_records(bgr, "persian_nastaliq", f"hpmd_{p.stem[:18]}", f"Persian HPMD {p.stem[:18]}", max_strips=8, **kw))
    for p in hpmd_te[:16]:
        new_eval_items.append({"route": "persian_nastaliq", "script": "arabic", "path": str(p), "is_line": False})

    # --- 20. ottoman_riqah (Akis Apache-2.0 + MAKHZAN train; MAKHZAN official test held out!) ---
    akis_pq = data_root / "corpora_htr/ottoman_akis_apache/test-00000-of-00001.parquet"
    if akis_pq.exists():
        tb = pq.read_table(akis_pq, columns=["image"])
        idxs = list(range(tb.num_rows))
        rng.shuffle(idxs)
        for k, ri in enumerate(idxs[:220]):
            im_d = tb["image"][ri].as_py()
            b = im_d["bytes"] if isinstance(im_d, dict) else im_d
            bgr = _bytes_to_bgr(b)
            rec = _line_img_to_strip_record(bgr, "ottoman_riqah", f"akis_{k // 10:02d}", f"Ottoman Akis {k // 10:02d}", **kw)
            if rec is not None:
                records.append(rec)
    mk_tr = sorted((data_root / "ft_ottoman_riqah_v1/train_lines").glob("*.png"))
    rng.shuffle(mk_tr)
    for k, p in enumerate(mk_tr[:140]):
        rec = _line_img_to_strip_record(read_image_unicode(p), "ottoman_riqah", f"makhzan_{k // 10:02d}", f"Ottoman MAKHZAN {k // 10:02d}", **kw)
        if rec is not None:
            records.append(rec)
    mk_te = sorted((data_root / "ft_ottoman_riqah_v1/test_lines").glob("*.png"))
    for p in mk_te[:24]:
        new_eval_items.append({"route": "ottoman_riqah", "script": "arabic", "path": str(p), "is_line": True})

    # --- 21. hebrew_square_rashi_print (HeOCR CC0 + BiblIA non-eval codices) ---
    he_cc0_tr = sorted((data_root / "ft_hebrew_apache_cc0_v1/train_lines").glob("*.png")) if (data_root / "ft_hebrew_apache_cc0_v1/train_lines").exists() else sorted((data_root / "ft_hebrew_apache_cc0_v1").rglob("*.png"))
    rng.shuffle(he_cc0_tr)
    for k, p in enumerate(he_cc0_tr[:220]):
        rec = _line_img_to_strip_record(read_image_unicode(p), "hebrew_square_rashi_print", f"heocr_cc0_{k // 12:02d}", f"Hebrew Print CC0 {k // 12:02d}", century=18.0, **kw)
        if rec is not None:
            records.append(rec)
    bib_tr = sorted((data_root / "ft_hebrew_codex_biblia_v1/train_page").rglob("*.jpg")) + sorted((data_root / "ft_hebrew_codex_biblia_v1/train_page").rglob("*.png"))
    rng.shuffle(bib_tr)
    for p in bib_tr[:24]:
        records.extend(_page_img_to_strip_records(read_image_unicode(p), "hebrew_square_rashi_print", f"biblia_{p.stem[:18]}", f"Hebrew Codex {p.stem[:18]}", max_strips=7, century=14.0, **kw))
    bib_eval_mf = data_root / "eval/packs/gold19_hebrew_biblia_codex/manifest.json"
    if bib_eval_mf.exists():
        for it in json.loads(bib_eval_mf.read_text(encoding="utf-8")).get("items", [])[:14]:
            ip = ROOT / it["image_path"] if not Path(it["image_path"]).is_absolute() else Path(it["image_path"])
            if ip.exists():
                new_eval_items.append({"route": "hebrew_square_rashi_print", "script": "hebrew", "path": str(ip), "is_line": False})

    # --- 22. modern_cursive_19_20c (CATMuS/modern CC-BY-4.0 official train/test 19c/20c handwritten!) ---
    mod_tr_dir = data_root / "corpora_htr/em_catmus_modern_multilang/catmus_modern_19_20c/train"
    mod_te_dir = data_root / "corpora_htr/em_catmus_modern_multilang/catmus_modern_19_20c/test"
    mod_tr_pqs = sorted(mod_tr_dir.glob("*.parquet")) if mod_tr_dir.exists() else []
    mod_eval_pqs = sorted(mod_te_dir.glob("*.parquet")) if mod_te_dir.exists() else []
    rng.shuffle(mod_tr_pqs)
    for pq_p in mod_tr_pqs[:24]:
        try:
            tb = pq.read_table(pq_p)
            img_col = "im" if "im" in tb.column_names else ("image" if "image" in tb.column_names else None)
            if not img_col:
                continue
            idxs = list(range(tb.num_rows))
            rng.shuffle(idxs)
            for k in idxs[:22]:
                im_d = tb[img_col][k].as_py()
                b = im_d["bytes"] if isinstance(im_d, dict) else im_d
                bgr = _bytes_to_bgr(b)
                rec = _line_img_to_strip_record(bgr, "modern_cursive_19_20c", f"mod19_{pq_p.stem[:20]}", f"Modern 19/20c {pq_p.stem[:20]}", century=19.5, **kw)
                if rec is not None:
                    records.append(rec)
        except Exception:
            continue
    ev_mod_i = 0
    for pq_p in mod_eval_pqs[:8]:
        try:
            tb = pq.read_table(pq_p)
            img_col = "im" if "im" in tb.column_names else ("image" if "image" in tb.column_names else None)
            if not img_col:
                continue
            for k in range(min(4, tb.num_rows)):
                im_d = tb[img_col][k].as_py()
                b = im_d["bytes"] if isinstance(im_d, dict) else im_d
                bgr = _bytes_to_bgr(b)
                if bgr is not None:
                    ep = eval_cache_dir / f"mod19_ev_{ev_mod_i:03d}.png"
                    cv2.imwrite(str(ep), bgr)
                    new_eval_items.append({"route": "modern_cursive_19_20c", "script": "latin", "path": str(ep), "is_line": True})
                    ev_mod_i += 1
        except Exception:
            continue

    # --- 23. tibetan_uchen (BDRC script classification MIT: Uchen + Tibetan cursive, 80/20 disjoint!) ---
    tib_pq = data_root / "corpora_htr/tibetan_bdrc_open/bdrc_script_cls_test.parquet"
    if tib_pq.exists():
        tb = pq.read_table(tib_pq)
        valid_rows = [
            (tb["id"][i].as_py(), tb["image_bytes"][i].as_py(), tb["script"][i].as_py())
            for i in range(tb.num_rows)
            if str(tb["script"][i].as_py()) in ("Uchen", "Danyig", "Druma", "Gyuyig", "Pedri", "Tsugdri")
        ]
        # Group by work prefix before '-' so train & eval are strictly work-disjoint!
        by_work: dict[str, list[tuple[str, Any, str]]] = {}
        for rid, im_d, sc in valid_rows:
            wk = str(rid).split("-")[0]
            by_work.setdefault(wk, []).append((str(rid), im_d, str(sc)))
        wks = sorted(by_work.keys())
        rng.shuffle(wks)
        n_te_w = max(8, len(wks) // 5)
        te_wks = set(wks[:n_te_w])
        tr_tib_count = 0
        ev_tib_i = 0
        for wk in wks:
            for rid, im_d, sc in by_work[wk]:
                b = im_d["bytes"] if isinstance(im_d, dict) else im_d
                bgr = _bytes_to_bgr(b)
                if bgr is None:
                    continue
                if wk in te_wks:
                    if ev_tib_i < 20:
                        ep = eval_cache_dir / f"tib_ev_{ev_tib_i:03d}.jpg"
                        cv2.imwrite(str(ep), bgr)
                        new_eval_items.append({"route": "tibetan_uchen", "script": "tibetan", "path": str(ep), "is_line": False})
                        ev_tib_i += 1
                else:
                    if tr_tib_count < 48:
                        records.extend(_page_img_to_strip_records(bgr, "tibetan_uchen", f"tib_{wk[:14]}", f"Tibetan {sc} {wk[:12]}", max_strips=7, **kw))
                        tr_tib_count += 1

    # --- 24. glagolitic (Borg.ill.4 Croatian Glagolitic: first 15 train, last 5 strictly held out!) ---
    glag_imgs = sorted((data_root / "corpora_htr/glagolitic_open/borg_ill_4_iiif").glob("*.jpg"))
    for p in glag_imgs[:15]:
        records.extend(_page_img_to_strip_records(read_image_unicode(p), "glagolitic", f"borg_ill_4_{p.stem[-5:]}", f"Glagolitic {p.stem}", max_strips=14, **kw))
    for p in glag_imgs[15:]:
        new_eval_items.append({"route": "glagolitic", "script": "glagolitic", "path": str(p), "is_line": False})

    rc = Counter(ROUTE_NAMES[r["route_idx"]] for r in records)
    print(f"[Router v2 Prep] Total strips: {len(records)} across {len(rc)}/{len(ROUTE_NAMES)} routes!", flush=True)
    for rname in ROUTE_NAMES:
        print(f"    {rname:26s}: {rc.get(rname, 0):4d} strips", flush=True)

    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with out_pkl.open("wb") as fh:
        pickle.dump(
            {"routes": list(ROUTE_NAMES), "scripts": list(SCRIPT_FAMILIES), "regions": list(REGION_CLASSES), "records": records},
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    eval_manifest_out.write_text(json.dumps({"items": new_eval_items}, indent=2), encoding="utf-8")
    print(f"[Router v2 Prep] Saved {out_pkl} ({out_pkl.stat().st_size / 1e6:.1f} MB) + {len(new_eval_items)} new-route eval items", flush=True)
    return out_pkl


def evaluate_new_routes(cnn: PaleographicCnnRouter, eval_manifest: Path) -> dict[str, Any]:
    from rediscover.ocr.script_router import soft_ink_to_cnn_tensor

    items = json.loads(eval_manifest.read_text(encoding="utf-8")).get("items", [])
    per_route: dict[str, dict[str, int]] = {}
    tot, ok1, ok2, ok_sc = 0, 0, 0, 0
    for it in items:
        bgr = read_image_unicode(Path(it["path"]))
        if bgr is None:
            continue
        if it.get("is_line"):
            u8, meta = extract_soft_ink_strip(bgr, target_h=cnn.in_h, max_w=640)
            if meta.get("valid", 0.0) < 0.5 or u8.shape[1] < 24:
                continue
            t = soft_ink_to_cnn_tensor(u8, out_h=cnn.in_h, out_w=cnn.in_w)
            batch = np.expand_dims(t, axis=0)
            out = cnn.predict_tensors(batch)
            rp = out["route_probs"][0]
            sp = out["script_probs"][0]
            order = np.argsort(-rp)
            pred_r = cnn.routes[int(order[0])]
            top2 = [cnn.routes[int(order[0])], cnn.routes[int(order[1])]]
            pred_s = cnn.scripts[int(np.argmax(sp))]
        else:
            res = cnn.route_image(bgr, max_strips=7)
            pred_r = res.get("route") or res.get("recommended_route") or ""
            top_list = res.get("top_routes") or []
            top2 = [
                (x["route"] if isinstance(x, dict) else x[0])
                for x in top_list[:2]
            ]
            pred_s = res.get("script_family") or res.get("script") or res.get("primary_script") or ""
        true_r = it["route"]
        true_s = it["script"]
        st = per_route.setdefault(true_r, {"n": 0, "ok1": 0, "ok2": 0, "ok_sc": 0})
        st["n"] += 1
        tot += 1
        if pred_r == true_r:
            st["ok1"] += 1
            ok1 += 1
        if true_r in top2:
            st["ok2"] += 1
            ok2 += 1
        if pred_s == true_s:
            st["ok_sc"] += 1
            ok_sc += 1
    return {
        "n_new_eval": tot,
        "new_routes_top1_acc": round(ok1 / max(1, tot), 4),
        "new_routes_top2_acc": round(ok2 / max(1, tot), 4),
        "new_routes_script_acc": round(ok_sc / max(1, tot), 4),
        "per_route": {
            r: {
                "n": st["n"],
                "top1": round(st["ok1"] / max(1, st["n"]), 4),
                "top2": round(st["ok2"] / max(1, st["n"]), 4),
                "script": round(st["ok_sc"] / max(1, st["n"]), 4),
            }
            for r, st in sorted(per_route.items())
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--wsl-threads", type=int, default=6)
    args = ap.parse_args()
    if args.all:
        args.prep = args.train = args.eval = True

    data_root = ROOT / "data"
    model_dir = default_router_model_dir(data_root)
    pkl_path = model_dir / "cnn_train_strips_v2.pkl"
    new_eval_mf = data_root / "eval/router_v2_new_routes_eval.json"

    if args.prep:
        prepare_v2_dataset(data_root, pkl_path, new_eval_mf)

    if args.train:
        wsl_script = windows_to_wsl_path(ROOT / "scripts/wsl_train_cnn_router.py")
        wsl_pkl = windows_to_wsl_path(pkl_path)
        wsl_out = windows_to_wsl_path(model_dir)
        cmd = (
            f"~/kraken-venv/bin/python '{wsl_script}' "
            f"--data-pkl '{wsl_pkl}' --out-dir '{wsl_out}' "
            f"--name script_router_cnn_v2 --epochs {args.epochs} --threads {args.wsl_threads}"
        )
        print(f"[Router v2 Train] Running MobileNetV3-Small ({args.epochs} epochs, {args.wsl_threads} threads)...", flush=True)
        subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], check=True)

    if args.eval:
        cnn_v2 = PaleographicCnnRouter.load(model_dir, "script_router_cnn_v2", intra_threads=4)
        tsorter = TextLanguageSorter.load(model_dir / "text_sorter_v1.json")
        orig_rep = evaluate_heldout(cnn_v2, tsorter, data_root, enable_tiebreaker=False)
        new_rep = evaluate_new_routes(cnn_v2, new_eval_mf)
        out_fp = data_root / "eval/script_router_cnn_eval_v2.json"
        out_fp.write_text(json.dumps({"original_18_routes": orig_rep, "new_6_routes": new_rep}, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== SCRIPT ROUTER CNN V2 (24 ROUTES, 12 SCRIPTS) HELD-OUT SCORECARD ===", flush=True)
        print(
            f"  Original 18-route suite (N={orig_rep['n_eval_folios']}): "
            f"Top-1={orig_rep['overall_route_top1_acc']*100:.1f}% | "
            f"Top-2={orig_rep['overall_route_top2_acc']*100:.1f}% | "
            f"Script={orig_rep['overall_script_acc']*100:.1f}% | "
            f"Speed={orig_rep['mean_latency_ms_per_page']} ms/p",
            flush=True,
        )
        print(
            f"  New 6-route suite (N={new_rep['n_new_eval']}): "
            f"Top-1={new_rep['new_routes_top1_acc']*100:.1f}% | "
            f"Top-2={new_rep['new_routes_top2_acc']*100:.1f}% | "
            f"Script={new_rep['new_routes_script_acc']*100:.1f}%",
            flush=True,
        )
        for rname, st in new_rep["per_route"].items():
            print(f"    {rname:26s}: n={st['n']:2d} | top1={st['top1']*100:5.1f}% | top2={st['top2']*100:5.1f}% | script={st['script']*100:5.1f}%", flush=True)
        print(f"  Saved Router v2 scorecard -> {out_fp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
