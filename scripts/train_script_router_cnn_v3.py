"""Wave 8: Train & Zero-Leakage Evaluate `script_router_cnn_v3.onnx` (25 Routes, 12 Scripts).

Extends `data/models/script_router/cnn_train_strips_v2.pkl` (8,047 strips across 24 routes)
with strictly manuscript-disjoint wild archival sub-styles discovered in Wave 1 + Wave 2:
  1. `german_kurrent`       — disjoint Wienbibliothek PDM 1.0 letters + Dresden Kurrent train pages
  2. `german_fraktur_print` — NEW route #25: disjoint Wienbibliothek PDM 1.0 Fraktur playbills
  3. `german_kanzlei`       — disjoint Heidelberg PDM / Basel CC0 15c German Bastarda w/ rubrics
  4. `persian_nastaliq`     — disjoint Wellcome open dense Persian Nasta'liq medical MSS
  5. `syriac_codex`         — disjoint DigiVatLib Vat.sir.111/113 + St. Mark's MS 36 early folios (0001..0100)
  6. `ethiopic_geez`        — local HHD-Ethiopic CC-BY-4.0 B&W microfilm `lines/train` (zero overlap w/ eval or Vat.et.30)

Applies `strip_institutional_footer_bar` before strip extraction so copyright bars never enter training.
Trains MobileNetV3-Small strictly on WSL2 CPU (`~/kraken-venv`, `--threads 5`, zero GPU contention),
keeping `script_router_cnn_v2.onnx` untouched!
Evaluates zero-leakage on:
  - Original 18-route held-out suite (N=185)
  - Router v2 6-route held-out suite (N=103)
  - New `german_fraktur_print` held-out eval playbills
  - 19 completely unseen Wave 1 + Wave 2 + Austria pilot wild archival scans (v2 vs v3 side-by-side!)
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.layout import strip_institutional_footer_bar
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
from scripts.train_script_router_cnn_v2 import evaluate_new_routes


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
    max_strips: int = 10,
    region: str | None = None,
    century: float | None = None,
    route_to_idx: dict[str, int],
    script_to_idx: dict[str, int],
    region_to_idx: dict[str, int],
) -> list[dict[str, Any]]:
    if bgr is None or bgr.size == 0:
        return []
    if bgr.shape[0] >= 400 and bgr.shape[1] >= 400:
        bgr, _ = strip_institutional_footer_bar(bgr)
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


def prepare_v3_dataset(data_root: Path, v2_pkl: Path, out_pkl: Path) -> Path:
    """Extend cnn_train_strips_v2.pkl (24 routes) -> 25 routes with disjoint wild archival boosts."""
    if not v2_pkl.exists():
        raise FileNotFoundError(f"Missing base v2 pickle: {v2_pkl}")

    payload = pickle.loads(v2_pkl.read_bytes())
    old_routes: list[str] = payload["routes"]
    old_scripts: list[str] = payload["scripts"]
    old_regions: list[str] = payload["regions"]

    route_to_idx = {r: i for i, r in enumerate(ROUTE_NAMES)}
    script_to_idx = {s: i for i, s in enumerate(SCRIPT_FAMILIES)}
    region_to_idx = {g: i for i, g in enumerate(REGION_CLASSES)}
    kw = {"route_to_idx": route_to_idx, "script_to_idx": script_to_idx, "region_to_idx": region_to_idx}

    # Remap existing v2 records safely by name onto v3 taxonomy indices
    records: list[dict[str, Any]] = []
    for r in payload["records"]:
        rname = old_routes[int(r["route_idx"])]
        sname = old_scripts[int(r["script_idx"])]
        gname = old_regions[int(r["region_idx"])]
        nr = dict(r)
        nr["route_idx"] = route_to_idx[rname]
        nr["script_idx"] = script_to_idx[sname]
        nr["region_idx"] = region_to_idx[gname]
        records.append(nr)

    base_n = len(records)
    print(f"[Router v3 Prep] Loaded {base_n} base v2 strips across {len(old_routes)} routes", flush=True)

    rng = random.Random(20261225)
    boost_root = data_root / "scans/router_v3_boost/train"
    added_by_source: Counter[str] = Counter()

    # 1. german_kurrent: disjoint Wienbibliothek PDM letters + Dresden Kurrent (train only)
    for p in sorted((boost_root / "german_kurrent").glob("*.jpg")):
        recs = _page_img_to_strip_records(
            read_image_unicode(p), "german_kurrent", f"v3_{p.stem[:20]}", f"WBR Kurrent {p.stem[:18]}",
            max_strips=14, century=19.0, **kw,
        )
        records.extend(recs)
        added_by_source["german_kurrent:wbr_pdm"] += len(recs)

    # Also add strictly non-eval Dresden Kurrent pages (exclude any filename stem in s13_eval_german_dresden_kurrent!)
    dresden_eval_mf = data_root / "eval/packs/s13_eval_german_dresden_kurrent/manifest.json"
    dresden_eval_ids: set[str] = set()
    if dresden_eval_mf.exists():
        for it in json.loads(dresden_eval_mf.read_text(encoding="utf-8")).get("items", []):
            ip = str(it.get("image_path", ""))
            # e.g. ..._0105_00000111_tif_original.jpg -> grab 4-digit page token
            for tok in Path(ip).stem.split("_"):
                if tok.isdigit() and len(tok) >= 4:
                    dresden_eval_ids.add(tok)
    dresden_imgs = sorted((data_root / "corpora_htr/s13_german_dresden_kurrent").rglob("*.jpg"))
    dresden_train = [p for p in dresden_imgs if not any(tok in p.stem for tok in dresden_eval_ids)]
    rng.shuffle(dresden_train)
    for p in dresden_train[:14]:
        recs = _page_img_to_strip_records(
            read_image_unicode(p), "german_kurrent", f"v3_dres_{p.stem[:14]}", f"Dresden Kurrent {p.stem[:12]}",
            max_strips=10, century=19.0, **kw,
        )
        records.extend(recs)
        added_by_source["german_kurrent:dresden"] += len(recs)

    # 2. german_fraktur_print (NEW route #25!): disjoint Wienbibliothek PDM playbills
    for p in sorted((boost_root / "german_fraktur_print").glob("*.jpg")):
        recs = _page_img_to_strip_records(
            read_image_unicode(p), "german_fraktur_print", f"v3_{p.stem[:20]}", f"WBR Fraktur {p.stem[:18]}",
            max_strips=20, century=18.5, **kw,
        )
        records.extend(recs)
        added_by_source["german_fraktur_print:wbr_pdm"] += len(recs)

    # 3. german_kanzlei: disjoint 15c German Bastarda w/ rubrics (Heidelberg PDM & Basel CC0)
    for p in sorted((boost_root / "german_kanzlei").glob("*.jpg")):
        recs = _page_img_to_strip_records(
            read_image_unicode(p), "german_kanzlei", f"v3_{p.stem[:20]}", f"Bastarda 15c {p.stem[:18]}",
            max_strips=12, century=15.0, **kw,
        )
        records.extend(recs)
        added_by_source["german_kanzlei:bastarda_15c"] += len(recs)

    # 4. persian_nastaliq: disjoint Wellcome open Persian Nasta'liq medical MSS
    for p in sorted((boost_root / "persian_nastaliq").glob("*.jpg")):
        recs = _page_img_to_strip_records(
            read_image_unicode(p), "persian_nastaliq", f"v3_{p.stem[:22]}", f"Wellcome Persian {p.stem[:18]}",
            max_strips=14, century=17.5, **kw,
        )
        records.extend(recs)
        added_by_source["persian_nastaliq:wellcome_med"] += len(recs)

    # 5. syriac_codex: disjoint Vat.sir.111/113 + St. Mark's MS 36 early folios (0001..0100, eval is 0258..0269!)
    for p in sorted((boost_root / "syriac_codex").glob("*.jpg")):
        recs = _page_img_to_strip_records(
            read_image_unicode(p), "syriac_codex", f"v3_{p.stem[:20]}", f"Estrangelo {p.stem[:18]}",
            max_strips=12, century=6.0, **kw,
        )
        records.extend(recs)
        added_by_source["syriac_codex:vat_estrangelo"] += len(recs)

    stmarks_dir = data_root / "corpora_htr/syriac_stmarks_36_12c/extracted/images"
    if stmarks_dir.exists():
        sm_imgs = sorted(p for p in stmarks_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        # Strictly early folios (<= 0120; eval pack gold24 uses 0258..0269!)
        sm_safe = [p for p in sm_imgs if p.name[:4].isdigit() and int(p.name[:4]) <= 120]
        rng.shuffle(sm_safe)
        for p in sm_safe[:14]:
            recs = _page_img_to_strip_records(
                read_image_unicode(p), "syriac_codex", f"v3_sm36_{p.stem[:14]}", f"StMarks36 {p.stem[:12]}",
                max_strips=10, century=12.0, **kw,
            )
            records.extend(recs)
            added_by_source["syriac_codex:stmarks_36"] += len(recs)

    # 6. ethiopic_geez: local HHD-Ethiopic CC-BY-4.0 B&W microfilm lines/train (disjoint from eval & Vat.et.30!)
    hhd_train = sorted((data_root / "corpora_htr/exotic_htr_gt/ethiopic_hhd/lines/train").glob("*.png"))
    rng.shuffle(hhd_train)
    for k, p in enumerate(hhd_train[:220]):
        rec = _line_img_to_strip_record(
            read_image_unicode(p), "ethiopic_geez", f"v3_hhd_bw_{k // 12:02d}", f"HHD Microfilm {k // 12:02d}",
            century=18.0, **kw,
        )
        if rec is not None:
            records.append(rec)
            added_by_source["ethiopic_geez:hhd_bw_microfilm"] += 1

    print("[Router v3 Prep] Added strips by boost source:", flush=True)
    for src, cnt in sorted(added_by_source.items()):
        print(f"    {src:36s}: +{cnt:4d} strips", flush=True)

    rc = Counter(ROUTE_NAMES[r["route_idx"]] for r in records)
    print(f"[Router v3 Prep] Total strips: {len(records)} (+{len(records)-base_n}) across {len(rc)}/{len(ROUTE_NAMES)} routes!", flush=True)
    for rname in ROUTE_NAMES:
        print(f"    {rname:26s}: {rc.get(rname, 0):4d} strips", flush=True)

    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with out_pkl.open("wb") as fh:
        pickle.dump(
            {"routes": list(ROUTE_NAMES), "scripts": list(SCRIPT_FAMILIES), "regions": list(REGION_CLASSES), "records": records},
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"[Router v3 Prep] Saved {out_pkl} ({out_pkl.stat().st_size / 1e6:.1f} MB)", flush=True)
    return out_pkl


def _wild_unseen_eval_cases(data_root: Path) -> list[dict[str, str]]:
    """All completely unseen Wave 1 + Wave 2 + Austria pilot wild archival manuscripts."""
    cases = [
        # Wave 1 (11 wild scans)
        {"id": "w1_ecodices_csg758", "path": "scans/diverse_stress_pilot/ecodices_csg758_lat_ohg.jpg", "route": "latin_medieval", "script": "latin"},
        {"id": "w1_heidelberg_cpg226", "path": "scans/diverse_stress_pilot/heidelberg_cpg_226_15c_arzneibuch.jpg", "route": "german_kanzlei", "script": "latin"},
        {"id": "w1_onb_fugger_1580", "path": "scans/diverse_stress_pilot/onb_fugger_1580_c0025.jpg", "route": "german_kanzlei", "script": "latin"},
        {"id": "w1_vat_arm1", "path": "scans/diverse_stress_pilot/vat_armenian_arm1.jpg", "route": "armenian_bolorgir", "script": "armenian"},
        {"id": "w1_vat_copt61", "path": "scans/diverse_stress_pilot/vat_coptic_copt61.jpg", "route": "coptic_codex", "script": "coptic"},
        {"id": "w1_vat_glagolitic", "path": "scans/diverse_stress_pilot/vat_glagolitic_borg_ill_4.jpg", "route": "glagolitic", "script": "glagolitic"},
        {"id": "w1_vat_syriac_sir112", "path": "scans/diverse_stress_pilot/vat_syriac_sir112.jpg", "route": "syriac_codex", "script": "syriac"},
        {"id": "w1_wbr_3010393_dachs", "path": "scans/diverse_stress_pilot/wbr_3010393.jpg", "route": "german_kurrent", "script": "latin"},
        {"id": "w1_wbr_3590753_diveky", "path": "scans/diverse_stress_pilot/wbr_3590753.jpg", "route": "german_kurrent", "script": "latin"},
        {"id": "w1_wbr_5089481_papier", "path": "scans/diverse_stress_pilot/wbr_5089481.jpg", "route": "german_kurrent", "script": "latin"},
        {"id": "w1_wellcome_b20295339", "path": "scans/diverse_stress_pilot/wellcome_b20295339_body.jpg", "route": "persian_nastaliq", "script": "arabic"},
        # Wave 2 (6 wild scans)
        {"id": "w2_basel_catena_greek", "path": "scans/diverse_stress_wave2/ecodices_basel_an_iii_11_catena.jpg", "route": "greek_byzantine", "script": "greek"},
        {"id": "w2_basel_uncial_greek", "path": "scans/diverse_stress_wave2/ecodices_basel_a_vii_3_bilingual.jpg", "route": "greek_uncial", "script": "greek"},
        {"id": "w2_vat_ethiopic_et30", "path": "scans/diverse_stress_wave2/vat_ethiopic_et30.jpg", "route": "ethiopic_geez", "script": "ethiopic"},
        {"id": "w2_vat_slavonic_slav5", "path": "scans/diverse_stress_wave2/vat_slavonic_slav5.jpg", "route": "slavonic_cyrillic", "script": "cyrillic"},
        {"id": "w2_wbr_3965511_biedermeier", "path": "scans/diverse_stress_wave2/wbr_biedermeier_3965511.jpg", "route": "german_kurrent", "script": "latin"},
        {"id": "w2_wbr_2311366_fraktur", "path": "scans/diverse_stress_wave2/wbr_fraktur_playbill_2311366.jpg", "route": "german_fraktur_print", "script": "latin"},
    ]
    # Add Austria pilot Viennese Kurrent letters if present
    for fn, cid in [
        ("scans/austria_pilot/wienbibliothek/wbr_2043130_p01.jpg", "au_wbr_2043130_strauss"),
        ("scans/austria_pilot/wienbibliothek/wbr_1861226_p01.jpg", "au_wbr_1861226_schiele"),
        ("scans/austria_pilot/wienbibliothek/wbr_1861236_p01.jpg", "au_wbr_1861236_schiele2"),
    ]:
        if (data_root / fn).exists():
            cases.append({"id": cid, "path": fn, "route": "german_kurrent", "script": "latin"})
    return [c for c in cases if (data_root / c["path"]).exists()]


def evaluate_wild_suite(cnn: PaleographicCnnRouter, data_root: Path) -> dict[str, Any]:
    cases = _wild_unseen_eval_cases(data_root)
    rows = []
    ok1 = ok2 = ok_sc = 0
    for c in cases:
        res = cnn.route_image(data_root / c["path"], max_strips=10)
        pred_r = res.get("recommended_route") or res.get("route") or ""
        top_list = res.get("top_routes") or []
        top2 = [(x["route"] if isinstance(x, dict) else x[0]) for x in top_list[:2]]
        pred_s = res.get("primary_script") or res.get("script_family") or ""
        conf = float(res.get("confidence", 0.0))
        hit1 = pred_r == c["route"]
        hit2 = c["route"] in top2
        hit_s = pred_s == c["script"]
        ok1 += int(hit1)
        ok2 += int(hit2)
        ok_sc += int(hit_s)
        rows.append({
            "id": c["id"],
            "expected": c["route"],
            "pred": pred_r,
            "conf": round(conf, 3),
            "top2": top2,
            "hit1": hit1,
            "hit2": hit2,
            "hit_script": hit_s,
        })
    n = max(1, len(rows))
    return {
        "n": len(rows),
        "top1_acc": round(ok1 / n, 4),
        "top2_acc": round(ok2 / n, 4),
        "script_acc": round(ok_sc / n, 4),
        "ok1": ok1,
        "ok2": ok2,
        "rows": rows,
    }


def evaluate_fraktur_heldout(cnn: PaleographicCnnRouter, data_root: Path) -> dict[str, Any]:
    fe_dir = data_root / "scans/router_v3_boost/eval/german_fraktur_print"
    imgs = sorted(fe_dir.glob("*.jpg")) if fe_dir.exists() else []
    ok1 = ok2 = 0
    rows = []
    for p in imgs:
        res = cnn.route_image(p, max_strips=10)
        pred_r = res.get("recommended_route") or ""
        top2 = [(x["route"] if isinstance(x, dict) else x[0]) for x in (res.get("top_routes") or [])[:2]]
        hit1 = pred_r == "german_fraktur_print"
        hit2 = "german_fraktur_print" in top2
        ok1 += int(hit1)
        ok2 += int(hit2)
        rows.append({"file": p.name, "pred": pred_r, "conf": round(float(res.get("confidence", 0.0)), 3), "top2": top2, "hit1": hit1})
    return {"n": len(rows), "ok1": ok1, "top1_acc": round(ok1 / max(1, len(rows)), 4), "top2_acc": round(ok2 / max(1, len(rows)), 4), "rows": rows}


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
    v2_pkl = model_dir / "cnn_train_strips_v2.pkl"
    v3_pkl = model_dir / "cnn_train_strips_v3.pkl"
    v2_eval_mf = data_root / "eval/router_v2_new_routes_eval.json"

    if args.prep:
        prepare_v3_dataset(data_root, v2_pkl, v3_pkl)

    if args.train:
        wsl_script = windows_to_wsl_path(ROOT / "scripts/wsl_train_cnn_router.py")
        wsl_pkl = windows_to_wsl_path(v3_pkl)
        wsl_out = windows_to_wsl_path(model_dir)
        cmd = (
            f"OMP_NUM_THREADS={args.wsl_threads} ~/kraken-venv/bin/python '{wsl_script}' "
            f"--data-pkl '{wsl_pkl}' --out-dir '{wsl_out}' "
            f"--name script_router_cnn_v3 --epochs {args.epochs} --threads {args.wsl_threads}"
        )
        print(f"[Router v3 Train] Running MobileNetV3-Small on CPU ({args.epochs} epochs, {args.wsl_threads} threads)...", flush=True)
        t0 = time.perf_counter()
        subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], check=True)
        print(f"[Router v3 Train] Finished in {time.perf_counter() - t0:.1f}s", flush=True)

    if args.eval:
        cnn_v3 = PaleographicCnnRouter.load(model_dir, "script_router_cnn_v3", intra_threads=4)
        cnn_v2 = PaleographicCnnRouter.load(model_dir, "script_router_cnn_v2", intra_threads=4)
        tsorter = TextLanguageSorter.load(model_dir / "text_sorter_v1.json")

        orig_rep = evaluate_heldout(cnn_v3, tsorter, data_root, enable_tiebreaker=False)
        v2_new_rep = evaluate_new_routes(cnn_v3, v2_eval_mf)
        fraktur_rep = evaluate_fraktur_heldout(cnn_v3, data_root)
        wild_v2 = evaluate_wild_suite(cnn_v2, data_root)
        wild_v3 = evaluate_wild_suite(cnn_v3, data_root)

        out_fp = data_root / "eval/script_router_cnn_eval_v3.json"
        out_fp.write_text(
            json.dumps(
                {
                    "original_18_routes": orig_rep,
                    "v2_6_routes": v2_new_rep,
                    "v3_fraktur_heldout": fraktur_rep,
                    "wild_unseen_v2": wild_v2,
                    "wild_unseen_v3": wild_v3,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print("\n=== SCRIPT ROUTER CNN V3 (25 ROUTES, 12 SCRIPTS) HELD-OUT SCORECARD ===", flush=True)
        print(
            f"  1. Original 18-route suite (N={orig_rep['n_eval_folios']}): "
            f"Top-1={orig_rep['overall_route_top1_acc']*100:.1f}% | "
            f"Top-2={orig_rep['overall_route_top2_acc']*100:.1f}% | "
            f"Script={orig_rep['overall_script_acc']*100:.1f}% | "
            f"Speed={orig_rep['mean_latency_ms_per_page']} ms/p",
            flush=True,
        )
        print(
            f"  2. v2 6-route suite (N={v2_new_rep['n_new_eval']}): "
            f"Top-1={v2_new_rep['new_routes_top1_acc']*100:.1f}% | "
            f"Top-2={v2_new_rep['new_routes_top2_acc']*100:.1f}% | "
            f"Script={v2_new_rep['new_routes_script_acc']*100:.1f}%",
            flush=True,
        )
        print(
            f"  3. New Fraktur held-out (N={fraktur_rep['n']}): "
            f"Top-1={fraktur_rep['ok1']}/{fraktur_rep['n']} ({fraktur_rep['top1_acc']*100:.1f}%)",
            flush=True,
        )
        print(
            f"  4. Wild Unseen Archival Suite (N={wild_v3['n']}): "
            f"v2={wild_v2['ok1']}/{wild_v2['n']} ({wild_v2['top1_acc']*100:.1f}%) -> "
            f"v3={wild_v3['ok1']}/{wild_v3['n']} ({wild_v3['top1_acc']*100:.1f}%) | "
            f"v3 Top-2={wild_v3['ok2']}/{wild_v3['n']} ({wild_v3['top2_acc']*100:.1f}%)",
            flush=True,
        )
        print("\n  Wild Archival Breakdown (v2 -> v3):", flush=True)
        for r2, r3 in zip(wild_v2["rows"], wild_v3["rows"]):
            m2 = "OK" if r2["hit1"] else "MISS"
            m3 = "OK" if r3["hit1"] else ("TOP2" if r3["hit2"] else "MISS")
            print(
                f"    {r3['id']:28s} exp={r3['expected']:20s} | "
                f"v2={r2['pred']:20s} ({m2:4s}) -> v3={r3['pred']:20s} ({r3['conf']:.2f}, {m3})",
                flush=True,
            )
        print(f"\n  Saved Router v3 scorecard -> {out_fp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
