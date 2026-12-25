"""Wave B Orchestrator: Prepare Zero-Leakage Soft-Ink Strips -> Train MobileNetV3-Small in WSL2 -> Export ONNX -> Benchmark on 131 Held-Out Folios!

Usage:
  python scripts/train_script_router_cnn.py --all
  python scripts/train_script_router_cnn.py --prep --train --eval --epochs 18 --wsl-threads 8
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import re
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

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
from scripts.train_script_router import (
    _collect_eval_exclusions,
    _sample_images_from_dir,
    evaluate_heldout,
)


def _extract_strips_for_cnn_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    bgr = read_image_unicode(task["path"])
    if bgr is None or bgr.size == 0:
        return []
    strips, _meta = extract_page_line_strips(bgr, max_strips=int(task.get("max_strips", 7)))
    out: list[dict[str, Any]] = []
    for st in strips:
        su8, meta = extract_soft_ink_strip(st["image"], target_h=64, max_w=512)
        if meta.get("valid", 0.0) < 0.5 or su8.shape[1] < 32:
            continue
        out.append(
            {
                "strip_u8": su8,
                "route_idx": int(task["route_idx"]),
                "script_idx": int(task["script_idx"]),
                "region_idx": int(task["region_idx"]),
                "century": float(task["century"]),
                "hand_id": str(task["hand_id"]),
                "label": str(task["label"]),
            }
        )
    return out


def prepare_cnn_dataset(
    data_root: Path,
    out_pkl: Path,
    *,
    max_pages_per_route: int = 38,
    workers: int = 4,
    seed: int = 42,
) -> Path:
    rng = random.Random(seed)
    excl_pids, excl_stems = _collect_eval_exclusions(data_root)
    route_to_idx = {r: i for i, r in enumerate(ROUTE_NAMES)}
    script_to_idx = {s: i for i, s in enumerate(SCRIPT_FAMILIES)}
    region_to_idx = {g: i for i, g in enumerate(REGION_CLASSES)}

    tasks: list[dict[str, Any]] = []

    def _add(path: Path, route: str, hand_id: str, label: str, *, region: str | None = None, century: float | None = None, max_strips: int = 7) -> None:
        cfg = ROUTER_ROUTES[route]
        tasks.append(
            {
                "path": str(path),
                "route_idx": route_to_idx[route],
                "script_idx": script_to_idx[cfg["script"]],
                "region_idx": region_to_idx.get(region or cfg["region"], region_to_idx[cfg["region"]]),
                "century": float(century if century is not None else cfg["default_century"]),
                "hand_id": hand_id,
                "label": label,
                "max_strips": max_strips,
            }
        )

    scans_dir = data_root / "scans"

    # 1. hebrew_genizah
    heb_imgs = _sample_images_from_dir(data_root / "ft_genizah_v4_new" / "imgs", excluded_pids=excl_pids, excluded_stems=excl_stems, max_pages=max_pages_per_route, rng=rng)
    if len(heb_imgs) < max_pages_per_route:
        heb_imgs += _sample_images_from_dir(data_root / "ft_genizah_v3" / "imgs", excluded_pids=excl_pids, excluded_stems=excl_stems | {p.stem.lower() for p in heb_imgs}, max_pages=max_pages_per_route - len(heb_imgs), rng=rng)
    for p in heb_imgs:
        _add(p, "hebrew_genizah", f"heb_genizah_{p.stem}", f"Genizah {p.stem}")

    # 2. arabic_documentary
    ar_doc = _sample_images_from_dir(data_root / "ft_arabic_doc_v4" / "imgs", excluded_pids=excl_pids, excluded_stems=excl_stems, max_pages=max_pages_per_route, rng=rng)
    if len(ar_doc) < max_pages_per_route:
        ar_doc += _sample_images_from_dir(data_root / "ft_arabic_doc_v3" / "imgs", excluded_pids=excl_pids, excluded_stems=excl_stems | {p.stem.lower() for p in ar_doc}, max_pages=max_pages_per_route - len(ar_doc), rng=rng)
    for p in ar_doc:
        _add(p, "arabic_documentary", f"ar_doc_{p.stem}", f"Arabic Doc {p.stem}")

    # 3. arabic_maghrebi
    for p in _sample_images_from_dir(data_root / "ft_arabic_doc_v4" / "rasam_page", excluded_pids=excl_pids, excluded_stems=excl_stems, max_pages=max_pages_per_route, rng=rng):
        ms_key = "_".join(p.stem.split("_")[:3])
        _add(p, "arabic_maghrebi", f"rasam_{ms_key}", f"Maghrebi {ms_key}", region="maghreb", century=18.0)

    # 4. arabic_naskh (Muharaf + disjoint Wellcome MS 47/57/71; MS 86/127/426 held out!)
    muh_mf = data_root / "ft_arabic_muharaf" / "muharaf_manifest.json"
    if muh_mf.exists():
        muh_pages = json.loads(muh_mf.read_text(encoding="utf-8")).get("pages") or []
        rng.shuffle(muh_pages)
        for mp in muh_pages[:28]:
            ip = Path(mp["image"])
            if ip.exists() and ip.stem.lower() not in excl_stems:
                _add(ip, "arabic_naskh", f"muharaf_{ip.stem[:24]}", f"Muharaf {ip.stem[:24]}", region="egypt_levant", century=19.0)
    for d in sorted(scans_dir.glob("dent_ar_wellcome_*")):
        if d.is_dir() and any(tag in d.name for tag in ("_ar_47_", "_ar_57_", "_ar_71_")):
            for img in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")):
                ms_id = "_".join(d.name.split("_")[:5])
                _add(img, "arabic_naskh", ms_id, f"Wellcome {ms_id}", region="egypt_levant", century=16.0, max_strips=10)
                break

    # 5. greek_papyrus
    for p in _sample_images_from_dir(data_root / "ft_greek_papyrus_v1" / "train_xml", excluded_pids=excl_pids, excluded_stems=excl_stems, max_pages=30, rng=rng):
        _add(p, "greek_papyrus", f"zenon_{p.stem}", f"Zenon Papyrus {p.stem}", region="egypt_levant", century=-3.0, max_strips=9)

    # 6. greek_byzantine (Basel AN III 11 + AN IV 1)
    for d in sorted(scans_dir.glob("dent_grk_ubb_AN_*")):
        if d.is_dir() and ("AN_III_11" in d.name or "AN_IV_1" in d.name):
            for img in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")):
                ms_id = "basel_an_iii_11" if "AN_III_11" in d.name else "basel_an_iv_1"
                _add(img, "greek_byzantine", ms_id, f"Byzantine {ms_id}", region="eastern_med_byz", century=9.5, max_strips=10)
                break

    # 7. latin_medieval (Swiss e-codices + disjoint p2_medieval_latin + CATMuS single lines)
    sa_dir = data_root / "script_atlas" / "samples"
    if sa_dir.exists():
        for ms_dir in sorted(sa_dir.glob("catmus_*")):
            if not ms_dir.is_dir():
                continue
            m_c = re.search(r"_(\d+)_", ms_dir.name)
            cent = float(m_c.group(1)) if m_c else 13.0
            for png in sorted(ms_dir.glob("line_*.png"))[:6]:
                _add(png, "latin_medieval", ms_dir.name, f"CATMuS {ms_dir.name}", region="western_europe", century=cent, max_strips=1)
    for d in sorted(scans_dir.glob("dent_lat_*")):
        for img in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")):
            ms_key = "_".join(d.name.split("_")[:4])
            _add(img, "latin_medieval", ms_key, f"e-codices {ms_key}", region="western_europe", century=10.5, max_strips=7)
            break
    g20_lat_mf = data_root / "eval" / "packs" / "gold20_medieval_latin" / "manifest.json"
    p2_lat_mf = data_root / "eval" / "packs" / "p2_medieval_latin" / "manifest.json"
    if p2_lat_mf.exists():
        g20_lat_ids = {str(i.get("item_id")) for i in json.loads(g20_lat_mf.read_text(encoding="utf-8")).get("items", [])} if g20_lat_mf.exists() else set()
        for it in json.loads(p2_lat_mf.read_text(encoding="utf-8")).get("items", []):
            if str(it.get("item_id")) in g20_lat_ids:
                continue
            ip = Path(str(it.get("image_path") or ""))
            if ip.exists():
                _add(ip, "latin_medieval", f"p2lat_{ip.stem[:20]}", f"CREMMA-Lat {ip.stem[:20]}", region="western_europe", century=14.0, max_strips=8)

    # 8. european_early_modern (strictly disjoint authors from gold20_early_modern!)
    em_eval_reserved = ("lettres-de-bossuet", "pensées-sur-la-religion", "recueil-lettres")
    seen_em: set[str] = set()
    for mf_p in (data_root / "eval" / "packs" / "p2_early_modern_letters" / "manifest.json", data_root / "eval" / "packs" / "gold20_early_modern" / "manifest.json"):
        if not mf_p.exists():
            continue
        for it in json.loads(mf_p.read_text(encoding="utf-8")).get("items") or []:
            sh = str(it.get("shelfmark") or "").lower()
            ip = Path(str(it.get("image_path") or ""))
            if not ip.exists() or ip.stem.lower() in seen_em or any(sh.startswith(pref) for pref in em_eval_reserved):
                continue
            seen_em.add(ip.stem.lower())
            grp = sh.split("/")[0] or ip.stem
            _add(ip, "european_early_modern", f"em17_{re.sub(r'[^a-z0-9]+', '_', grp)[:24]}", f"EM17 {grp[:30]}", region="western_europe", century=17.0, max_strips=10)

    # 9 & 10. german_kanzlei & german_kurrent
    for p in _sample_images_from_dir(data_root / "ft_german_kanzlei_v1" / "train_page", excluded_pids=excl_pids, excluded_stems=excl_stems, max_pages=max_pages_per_route, rng=rng):
        _add(p, "german_kanzlei", f"kanzlei_{p.stem[:20]}", f"Kanzlei {p.stem[:20]}", region="german_swiss", century=16.0)
    for p in _sample_images_from_dir(data_root / "ft_german_kurrent_v1" / "train_page", excluded_pids=excl_pids, excluded_stems=excl_stems, max_pages=max_pages_per_route, rng=rng):
        _add(p, "german_kurrent", f"kurrent_{p.stem[:20]}", f"Kurrent {p.stem[:20]}", region="german_swiss", century=19.0)

    # 11. All 14 dual-use corpora from data/corpora_htr/CATALOG.json!
    htr_cat_fp = data_root / "corpora_htr" / "CATALOG.json"
    if htr_cat_fp.exists():
        cat = json.loads(htr_cat_fp.read_text(encoding="utf-8"))
        for cinfo in cat.get("corpora") or []:
            cid = str(cinfo.get("id") or "")
            route = str(cinfo.get("route_bucket") or "")
            raw_dir = Path(str(cinfo.get("extracted_dir") or ""))
            if cid in {"persian_hpmd_nc", "ottoman_makhzan_nc", "ottoman_akis_apache", "tibetan_bdrc_open", "glagolitic_open"}:
                continue  # Handled with strict official train/test splits in train_script_router_cnn_v2.py
            if route not in ROUTER_ROUTES or not raw_dir.exists():
                continue
            c_imgs = sorted(p for ext in ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff") for p in raw_dir.rglob(ext) if p.stem.lower() not in excl_stems)
            if cid == "syriac_onb_syr1" and len(c_imgs) >= 24:
                c_imgs = c_imgs[:-12]  # last 12 strictly held out!
            cap = 14 if cid in {"greek_stavronikita_14c", "greek_stavronikita_15c"} else 24
            if len(c_imgs) > cap:
                step = len(c_imgs) / float(cap)
                c_imgs = [c_imgs[min(len(c_imgs) - 1, int(i * step))] for i in range(cap)]
            reg = str(cinfo.get("region") or ROUTER_ROUTES[route]["region"])
            cent = float(cinfo.get("century") or ROUTER_ROUTES[route]["default_century"])
            for p in c_imgs:
                _add(p, route, f"{cid}_{p.stem[:18]}", f"{cid} {p.stem[:20]}", region=reg, century=cent, max_strips=7)

    # 12. Exotic & modern IIIF scripts (train split ONLY — eval split strictly held out by manuscript!)
    exotic_mf = data_root / "corpora_htr" / "exotic_scripts_iiif" / "manifest.json"
    if exotic_mf.exists():
        ex_data = json.loads(exotic_mf.read_text(encoding="utf-8"))
        for it in ex_data.get("items") or []:
            if it.get("split") != "train":
                continue
            route = str(it.get("route") or "")
            if route not in ROUTER_ROUTES:
                continue
            ip = Path(str(it.get("image_path") or ""))
            if not ip.exists():
                continue
            rcfg = ROUTER_ROUTES[route]
            ms_id = str(it.get("ms_id") or ip.stem[:18])
            _add(ip, route, f"ex_{ms_id}", f"{route} {ms_id}", region=str(rcfg["region"]), century=float(rcfg["default_century"]), max_strips=8)

    print(f"[CNN-Prep] Extracting 64xW soft-ink line strips from {len(tasks)} zero-leakage sources ({workers} threads)...", flush=True)
    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(4, workers))) as ex:
        for res in ex.map(_extract_strips_for_cnn_task, tasks):
            records.extend(res)

    rc = Counter(ROUTE_NAMES[r["route_idx"]] for r in records)
    print(f"[CNN-Prep] Packed {len(records)} clean strips in {time.perf_counter()-t0:.1f}s | counts={dict(rc)}", flush=True)

    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "routes": list(ROUTE_NAMES),
        "scripts": list(SCRIPT_FAMILIES),
        "regions": list(REGION_CLASSES),
        "records": records,
    }
    with out_pkl.open("wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[CNN-Prep] Saved {out_pkl} ({out_pkl.stat().st_size/1e6:.1f} MB)", flush=True)
    return out_pkl


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave B: MobileNetV3-Small Multi-Task CNN Router -> ONNX CPU.")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--tiebreaker", action="store_true", help="Enable Wave C Top-2 Warm Kraken 2-Line Tie-Breaker during --eval")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--wsl-threads", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.all:
        args.prep = args.train = args.eval = True

    model_dir = default_router_model_dir(args.data_root)
    pkl_path = model_dir / "cnn_train_strips.pkl"

    if args.prep:
        prepare_cnn_dataset(args.data_root, pkl_path, workers=args.workers)

    if args.train:
        assert pkl_path.exists(), f"Missing {pkl_path}; run with --prep first!"
        wsl_script = windows_to_wsl_path(Path("scripts/wsl_train_cnn_router.py").resolve())
        wsl_pkl = windows_to_wsl_path(pkl_path.resolve())
        wsl_out = windows_to_wsl_path(model_dir.resolve())
        cmd = (
            f"~/kraken-venv/bin/python '{wsl_script}' "
            f"--data-pkl '{wsl_pkl}' --out-dir '{wsl_out}' "
            f"--name script_router_cnn_v1 --epochs {args.epochs} --threads {args.wsl_threads}"
        )
        print(f"[WSL-CNN] Running MobileNetV3-Small training ({args.epochs} epochs, {args.wsl_threads} threads)...", flush=True)
        subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], check=True)

    if args.eval:
        cnn = PaleographicCnnRouter.load(model_dir, "script_router_cnn_v1", intra_threads=4)
        tsorter = TextLanguageSorter.load(model_dir / "text_sorter_v1.json")
        report = evaluate_heldout(cnn, tsorter, args.data_root, enable_tiebreaker=args.tiebreaker)
        out_name = "script_router_cnn_wave_c_eval_v1.json" if args.tiebreaker else "script_router_cnn_eval_v1.json"
        out_fp = args.data_root / "eval" / out_name
        out_fp.parent.mkdir(parents=True, exist_ok=True)
        out_fp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n=== WAVE B (MOBILENETV3-SMALL ONNX) HELD-OUT ZERO-LEAKAGE SCORECARD ===", flush=True)
        print(
            f"  Folios: {report['n_eval_folios']} | "
            f"Route Top-1: {report['overall_route_top1_acc']*100:.1f}% | "
            f"Route Top-2: {report['overall_route_top2_acc']*100:.1f}% | "
            f"Script Acc: {report['overall_script_acc']*100:.1f}% | "
            f"Region Acc: {report['overall_region_acc']*100:.1f}% | "
            f"Century MAE: {report['century_mae']} c. | "
            f"Speed: {report['mean_latency_ms_per_page']} ms/page",
            flush=True,
        )
        for rname, st in report["per_route"].items():
            print(
                f"    {rname:22s}: n={st['n']:2d} | top1={st['route_acc']*100:5.1f}% | "
                f"top2={st['top2_acc']*100:5.1f}% | script={st['script_acc']*100:5.1f}%",
                flush=True,
            )
        if report["bilingual_psalter_tests"]:
            print("  Bilingual Greek-Latin Psalter (Basel A VII 3):", flush=True)
            for bt in report["bilingual_psalter_tests"]:
                print(
                    f"    {bt['folio']}: 2col={bt['has_two_columns']} split={bt['two_column_script_split']} "
                    f"mixed={bt['is_mixed_script']} scripts={bt['scripts_detected']} probs={bt['script_probs']}",
                    flush=True,
                )
        print(f"  Saved CNN report -> {out_fp}", flush=True)


if __name__ == "__main__":
    main()
