"""End-to-end ÖNB Fuggerzeitungen CPU Pilot Runner (Zero GPU / Zero ROCm).

Fetches a consecutive range of IIIF v3 canvases from ÖNB Cod. 8952 (1579, manifest 10009FF6),
runs Stage-0 blank/damage probing + orientation check, and transcribes every non-blank page
using CPU-only Kraken (`ppocrv6_multilingual` + `blla_wave7_commercial`, capped to 6 threads).

Outputs `data/scans/austria_pilot/cod8952_pilot_ocr.json` ready for translation, dispatch
grouping, and `correspondence_v1` / CMIF / Social Graph export.
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import time
import urllib.request
from pathlib import Path
from typing import Any

os.environ["REDISCOVER_KRAKEN_BLLA_DEVICE"] = "cpu"
os.environ["REDISCOVER_KRAKEN_REC_DEVICE"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "6"

import cv2

from rediscover.ocr.adapters import kraken_daemon as kd
from rediscover.ocr.adapters.kraken_daemon import transcribe_page_kraken_warm
from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS, KRAKEN_SEG_MODELS
from rediscover.ocr.escalation import probe_stage0_damage_for_image

CTX = ssl.create_default_context()
HEADERS = {"User-Agent": "RediscoverResearchPilot/0.1 (historical-ocr-feasibility; polite-sampler)"}

DEFAULT_MANIFEST = "https://api.onb.ac.at/iiif/presentation/v3/manifest/10009FF6"
DEFAULT_OUT_DIR = Path("data/scans/austria_pilot/fuggerzeitungen")
DEFAULT_OUT_JSON = Path("data/scans/austria_pilot/cod8952_pilot_ocr.json")


def _fetch(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
        return r.read()


def _extract_v3_image_url(canvas: dict[str, Any], width: int = 1800) -> str | None:
    try:
        body = canvas["items"][0]["items"][0]["body"]
        if isinstance(body, list):
            body = body[0]
        svc = body.get("service")
        if isinstance(svc, list) and svc:
            svc_id = svc[0].get("id") or svc[0].get("@id")
            if svc_id:
                return f"{svc_id.rstrip('/')}/full/{width},/0/default.jpg"
        return body.get("id")
    except Exception:
        return None


def _is_likely_blank_or_flyleaf(img_path: Path, stage0: dict[str, Any]) -> tuple[bool, str]:
    """Conservative blank/flyleaf gate combining Stage-0 probe + interior ink density."""
    if stage0.get("is_likely_blank"):
        return True, "stage0_is_likely_blank"
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        return True, "unreadable"
    h, w = bgr.shape[:2]
    # Inspect central 76% interior to ignore dark archival table/binding borders
    crop = bgr[int(h * 0.10) : int(h * 0.90), int(w * 0.12) : int(w * 0.88)]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    med = float(cv2.mean(gray)[0])
    # Fraction of pixels significantly darker than local paper
    dark_frac = float(((med - gray.astype("float32")) > 35.0).mean())
    if dark_frac < 0.0025:
        return True, f"interior_dark_frac={dark_frac:.4f}"
    return False, f"interior_dark_frac={dark_frac:.4f}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Run ÖNB Fuggerzeitungen CPU OCR pilot on consecutive IIIF canvases.")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--volume-tag", default="Cod_8952_1579")
    ap.add_argument("--start", type=int, default=36)
    ap.add_argument("--end", type=int, default=49, help="Inclusive end canvas index.")
    ap.add_argument("--width", type=int, default=1800)
    ap.add_argument("--preset", default="ppocrv6_multilingual")
    ap.add_argument("--seg-model", default="blla_wave7_commercial")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--fetch-only", action="store_true", help="Only fetch IIIF images & manifest metadata.")
    ap.add_argument("--ocr-only", action="store_true", help="Only run CPU OCR on already-cached images.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_cache = args.out_dir / f"{args.volume_tag}_manifest_slice.json"

    if not args.ocr_only:
        print(f"Fetching IIIF manifest: {args.manifest}", flush=True)
        mf = json.loads(_fetch(args.manifest).decode("utf-8"))
        canvases = mf.get("items", [])
        slice_meta = {
            "manifest_url": args.manifest,
            "volume_tag": args.volume_tag,
            "rights": mf.get("rights"),
            "requiredStatement": mf.get("requiredStatement"),
            "total_canvases": len(canvases),
            "pages": [],
        }
        for idx in range(args.start, min(args.end + 1, len(canvases))):
            cv = canvases[idx]
            img_url = _extract_v3_image_url(cv, width=args.width)
            out_p = args.out_dir / f"{args.volume_tag}_c{idx:04d}.jpg"
            if not out_p.exists() and img_url:
                ib = _fetch(img_url)
                out_p.write_bytes(ib)
                print(f"  [DL] {out_p.name} ({len(ib):,} B) label={cv.get('label')}", flush=True)
                time.sleep(0.35)
            else:
                print(f"  [CACHED] {out_p.name} ({out_p.stat().st_size:,} B) label={cv.get('label')}", flush=True)
            lbl_obj = cv.get("label") or {}
            lbl = ""
            if isinstance(lbl_obj, dict):
                vals = next(iter(lbl_obj.values()), [])
                lbl = str(vals[0]) if vals else ""
            slice_meta["pages"].append(
                {
                    "canvas_index": idx,
                    "canvas_id": cv.get("id", ""),
                    "canvas_label": lbl,
                    "image_url": img_url or "",
                    "local_path": str(out_p).replace("\\", "/"),
                }
            )
        meta_cache.write_text(json.dumps(slice_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.fetch_only:
            print(f"Fetch-only complete -> {meta_cache}", flush=True)
            return 0
    else:
        slice_meta = json.loads(meta_cache.read_text(encoding="utf-8"))

    mpath = KRAKEN_MODELS[args.preset]["path"]
    spath = KRAKEN_SEG_MODELS[args.seg_model]["path"]
    results: dict[str, Any] = {
        "manifest_url": slice_meta["manifest_url"],
        "volume_tag": args.volume_tag,
        "image_license": "ONB-Rights-Inquiry-Required",
        "preset": args.preset,
        "seg_model": args.seg_model,
        "threads": args.threads,
        "device": "cpu_only",
        "pages": [],
    }

    t_all = time.perf_counter()
    try:
        for pinfo in slice_meta["pages"]:
            img_p = Path(pinfo["local_path"])
            stage0 = probe_stage0_damage_for_image(img_p)
            is_blank, blank_reason = _is_likely_blank_or_flyleaf(img_p, stage0)
            entry = dict(pinfo)
            entry["stage0_damage"] = stage0.get("damage_score")
            entry["stage0_level"] = stage0.get("damage_level")
            entry["is_blank"] = is_blank
            entry["blank_reason"] = blank_reason
            if is_blank:
                print(f"  [BLANK] c{pinfo['canvas_index']:04d} ({blank_reason}) — skipping OCR", flush=True)
                entry.update({"n_lines": 0, "n_words": 0, "confidence": 0.0, "sec": 0.0, "lines": [], "text": ""})
                results["pages"].append(entry)
                continue

            t0 = time.perf_counter()
            page = transcribe_page_kraken_warm(
                img_p,
                model_path=mpath,
                seg_model_path=spath,
                seg_device="cpu",
                rec_device="cpu",
                script="latin",
                rtl=False,
                decode_mode="greedy",
                threads=args.threads,
            )
            dt = round(time.perf_counter() - t0, 2)
            lines = [ln.text for ln in page.lines]
            words = sum(len(ln.split()) for ln in lines)
            conf = round(float(page.confidence or 0.0), 4)
            entry.update(
                {
                    "n_lines": len(lines),
                    "n_words": words,
                    "confidence": conf,
                    "sec": dt,
                    "lines": lines,
                    "text": page.text,
                }
            )
            head = lines[0][:75] if lines else "(empty)"
            print(
                f"  [OCR] c{pinfo['canvas_index']:04d} | {dt:5.1f}s | lines={len(lines):2d} | words={words:3d} | conf={conf:.3f} | {head}",
                flush=True,
            )
            results["pages"].append(entry)
    finally:
        for fn_name in ("shutdown_all_daemons", "stop_kraken_daemon", "close_all"):
            fn = getattr(kd, fn_name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass

    results["total_sec"] = round(time.perf_counter() - t_all, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nPilot complete in {results['total_sec']}s -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
