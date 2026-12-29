"""Kurfürst Ludwig V. von der Pfalz — Zwölfbändiges Buch der Medizin (Cod. Pal. germ. 261–272, 1526–1544).

End-to-end polite IIIF downloader + Layer 1 Diplomatic HTR pipeline (Dual-GPU: RTX 5060 Ti CUDA + AMD Radeon 890M ROCm).

Empirical UB Heidelberg (`digi.ub.uni-heidelberg.de`, 100% PDM 1.0) safeguards baked in from Phase 0 QC:
  1. Automatic IIIF width fallback: tries `/full/1600,/0/default.jpg` -> `/full/1200,/0/default.jpg` ->
     `/full/max/0/default.jpg` (cpg265 & cpg271 return HTTP 403 at 1600px and succeed cleanly at 1200px).
  2. Automatic UB Heidelberg bottom banner crop (`6.2%` of height) before BLLA segmentation.
  3. Automatic recto/verso facing-page gutter-bleed filter (`x_max < 0.175 * W` on `r`, `x_min > 0.825 * W` on `v`).
  4. Automatic giant red Gothic Textura display-heading merger in the top 26% of pages (prevents BLLA
     from fragmenting or dropping huge vermilion headings like `Bappelln.` and `Spießglaß` in cpg261-262).
  5. Strict Layer 1 provenance (`human_verified: false`, model SHA, exact IIIF canvas URI & PDM 1.0 license).

Usage:
  # Download all 12 volumes (or subset) politely first:
  .venv\\Scripts\\python.exe scripts/run_ludwig_v_medizin_htr.py --download-only --volumes 261-272

  # Run dual-GPU HTR in parallel (RTX 5060 Ti forward + Radeon 890M on smaller volumes):
  .venv\\Scripts\\python.exe scripts/run_ludwig_v_medizin_htr.py --volumes 261,262,263,264,267,268,269,271,272 --backend cuda
  .venv\\Scripts\\python.exe scripts/run_ludwig_v_medizin_htr.py --volumes 265,266,270 --backend rocm
"""
from __future__ import annotations

import argparse
import hashlib
import json
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from wave6_ppocrv6_engine import CUDA_ENV, CUDA_PY, ROCM_ENV, ROCM_PY, win_to_wsl

IMG_CACHE_ROOT = ROOT / "data/corpora_htr/ludwig_v_medizin_cpg261_272"
EXPORT_ROOT = ROOT / "data/exports/ludwig_v_medizin_cpg261_272"
CATALOG_PATH = EXPORT_ROOT / "catalog_12vol.json"

DEFAULT_SEG_MODEL = "~/kraken-models/blla_wave10_commercial.mlmodel"
DEFAULT_REC_MODEL = "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_synth_v1.safetensors"

CTX = ssl.create_default_context()
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; RediscoverResearch/1.0; +https://github.com/frohrweck)",
    "Referer": "https://digi.ub.uni-heidelberg.de/",
    "Accept": "*/*",
}


def _parse_volumes(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _fetch_bytes(url: str, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=35, context=CTX) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (403, 429, 500, 502, 503):
                time.sleep(1.2 * (attempt + 1))
                continue
            raise
        except Exception as e:
            last_err = e
            time.sleep(1.2 * (attempt + 1))
    assert last_err is not None
    raise last_err


def fetch_or_load_manifest(cod: int) -> dict[str, Any]:
    vol_dir = IMG_CACHE_ROOT / f"cpg{cod}"
    vol_dir.mkdir(parents=True, exist_ok=True)
    mf_path = vol_dir / "manifest.json"
    if mf_path.exists() and mf_path.stat().st_size > 1000:
        return json.loads(mf_path.read_text(encoding="utf-8"))
    url = f"https://digi.ub.uni-heidelberg.de/diglit/iiif/cpg{cod}/manifest.json"
    raw = _fetch_bytes(url)
    mf = json.loads(raw.decode("utf-8"))
    mf_path.write_text(json.dumps(mf, indent=2, ensure_ascii=False), encoding="utf-8")
    time.sleep(0.35)
    return mf


def download_volume(cod: int, sleep_s: float = 0.25) -> dict[str, Any]:
    mf = fetch_or_load_manifest(cod)
    vol_dir = IMG_CACHE_ROOT / f"cpg{cod}"
    img_dir = vol_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    seqs = mf.get("sequences") or []
    canvases = seqs[0].get("canvases", []) if seqs else []
    meta_rows: list[dict[str, Any]] = []
    cached = downloaded = failed = 0

    # Remember preferred width per volume (1600 vs 1200) to avoid repeated 403s on cpg265/cpg271!
    preferred_widths = ["1600,", "1200,", "max", "full"]
    t0 = time.time()

    for idx, c in enumerate(canvases):
        label = str(c.get("label") or f"p{idx + 1:04d}")
        imgs = c.get("images") or []
        res = imgs[0].get("resource") or {} if imgs else {}
        svc = res.get("service") or {}
        svc_id = svc.get("@id") or svc.get("id") or ""
        out_p = img_dir / f"c{idx:04d}.jpg"

        if out_p.exists() and out_p.stat().st_size > 8_000:
            cached += 1
            meta_rows.append({
                "canvas_idx": idx,
                "canvas_label": label,
                "canvas_id": c.get("@id") or c.get("id") or "",
                "service_id": svc_id,
                "image_path": str(out_p),
            })
            continue

        candidates = [f"{svc_id.rstrip('/')}/full/{w}/0/default.jpg" for w in preferred_widths] if svc_id else []
        if res.get("@id"):
            candidates.append(res["@id"])

        ok_url = None
        for ci, u in enumerate(candidates):
            try:
                data = _fetch_bytes(u, retries=2)
                if len(data) < 5_000:
                    continue
                out_p.write_bytes(data)
                ok_url = u
                # Promote working width to front for rest of volume
                if ci > 0 and ci < len(preferred_widths):
                    w_ok = preferred_widths.pop(ci)
                    preferred_widths.insert(0, w_ok)
                break
            except Exception:
                continue

        if ok_url:
            downloaded += 1
            meta_rows.append({
                "canvas_idx": idx,
                "canvas_label": label,
                "canvas_id": c.get("@id") or c.get("id") or "",
                "service_id": svc_id,
                "image_url": ok_url,
                "image_path": str(out_p),
            })
            time.sleep(sleep_s)
        else:
            failed += 1
            print(f"  [WARN] cpg{cod} c{idx:04d} ({label}) failed all IIIF widths", flush=True)

        if (idx + 1) % 50 == 0 or (idx + 1) == len(canvases):
            rate = (downloaded / max(0.1, time.time() - t0)) if downloaded else 0.0
            print(
                f"  [DL cpg{cod}] {idx + 1}/{len(canvases)} | cached={cached} dl={downloaded} fail={failed} ({rate:.2f} img/s)",
                flush=True,
            )

    index_path = vol_dir / "pages_index.json"
    vol_info = {
        "vol_id": f"cpg{cod}",
        "cod": cod,
        "label": mf.get("label"),
        "license": mf.get("license"),
        "attribution": mf.get("attribution"),
        "viewer_url": f"https://digi.ub.uni-heidelberg.de/diglit/cpg{cod}",
        "manifest_url": f"https://digi.ub.uni-heidelberg.de/diglit/iiif/cpg{cod}/manifest.json",
        "n_canvases": len(canvases),
        "n_downloaded": len(meta_rows),
        "n_failed": failed,
        "pages": meta_rows,
    }
    index_path.write_text(json.dumps(vol_info, indent=2, ensure_ascii=False), encoding="utf-8")
    return vol_info


def transcribe_volume(
    cod: int,
    *,
    backend: str = "cuda",
    rec_model_wsl: str = DEFAULT_REC_MODEL,
    seg_model_wsl: str = DEFAULT_SEG_MODEL,
) -> int:
    vol_dir = IMG_CACHE_ROOT / f"cpg{cod}"
    index_path = vol_dir / "pages_index.json"
    if not index_path.exists():
        download_volume(cod)
    vol_info = json.loads(index_path.read_text(encoding="utf-8"))

    out_dir = EXPORT_ROOT / f"cpg{cod}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "pages_ocr.jsonl"

    # Build WSL worker script (LF-only, no bash quoting pitfalls)
    worker_py = out_dir / f"_htr_worker_{backend}.py"
    pages_wsl = [
        {**p, "image_path_wsl": win_to_wsl(Path(p["image_path"]))}
        for p in vol_info["pages"]
    ]
    spec_path = out_dir / f"_htr_spec_{backend}.json"
    spec_path.write_text(
        json.dumps(
            {
                "vol_id": f"cpg{cod}",
                "cod": cod,
                "license": vol_info.get("license"),
                "viewer_url": vol_info.get("viewer_url"),
                "seg_model": seg_model_wsl,
                "rec_model": rec_model_wsl,
                "backend": backend,
                "out_jsonl": win_to_wsl(out_jsonl),
                "pages": pages_wsl,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    worker_code = r'''
import hashlib, json, os, re, time, unicodedata
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from kraken import blla
from kraken.containers import BaselineLine
from kraken.lib import vgsl
from kraken.models import load_models
from kraken.configs import RecognitionInferenceConfig

SPEC_PATH = Path(os.environ["LUDWIG_SPEC_PATH"])
spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
out_jsonl = Path(spec["out_jsonl"])

done_ids = set()
if out_jsonl.exists():
    for line in out_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                done_ids.add(int(json.loads(line)["canvas_idx"]))
            except Exception:
                pass

todo = [p for p in spec["pages"] if int(p["canvas_idx"]) not in done_ids]
print(f"[HTR {spec['vol_id']} | {spec['backend']}] total={len(spec['pages'])} done={len(done_ids)} todo={len(todo)}", flush=True)
if not todo:
    raise SystemExit(0)

seg_path = os.path.expanduser(spec["seg_model"])
rec_path = os.path.expanduser(spec["rec_model"])
rec_sha = hashlib.sha256(Path(rec_path).read_bytes()).hexdigest()[:12]

seg_net = vgsl.TorchVGSLModel.load_model(seg_path)
rec_net = load_models(rec_path, tasks=["recognition"])[0]
rec_net.prepare_for_inference(RecognitionInferenceConfig(accelerator="cuda", device=1, precision="32-true", batch_size=16))

def crop_ub_footer(im: Image.Image) -> Image.Image:
    w, h = im.size
    return im.crop((0, 0, w, int(h * 0.938)))

def detect_red_heading_bbox(rgb: np.ndarray):
    h, w = rgb.shape[:2]
    x_off = int(w * 0.10)
    roi = rgb[:int(h * 0.27), x_off:int(w * 0.90)]
    r, g, b = roi[:, :, 0].astype(np.int16), roi[:, :, 1].astype(np.int16), roi[:, :, 2].astype(np.int16)
    red_mask = ((r - np.maximum(g, b)) > 48) & (r > 95)
    if red_mask.sum() < 400:
        return None
    dil = ndimage.binary_dilation(red_mask, structure=np.ones((25, 65), dtype=bool))
    lbls, n_lbl = ndimage.label(dil)
    best, best_area = None, 0
    for i in range(1, n_lbl + 1):
        ys, xs = np.where(lbls == i)
        if len(xs) == 0:
            continue
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        bw, bh = x1 - x0, y1 - y0
        if bw > 140 and bh > 45 and bw > bh * 1.25 and len(xs) > best_area:
            best_area = len(xs)
            best = (x0, y0, x1, y1)
    if best is None:
        return None
    x0, y0, x1, y1 = best
    sub = red_mask[y0:y1 + 1, x0:x1 + 1]
    sy, sx = np.where(sub)
    if len(sx) == 0:
        return None
    pad = 14
    return (
        max(0, x_off + x0 + int(sx.min()) - pad),
        max(0, y0 + int(sy.min()) - pad),
        min(w, x_off + x0 + int(sx.max()) + pad),
        min(h, y0 + int(sy.max()) + pad),
    )

def clean_and_merge_lines(seg, rgb: np.ndarray, label: str):
    h, w = rgb.shape[:2]
    lbl_l = label.lower().strip()
    is_recto = lbl_l.endswith("r")
    is_verso = lbl_l.endswith("v")

    kept = []
    dropped_gutter = 0
    for ln in seg.lines:
        xs = [p[0] for p in (ln.baseline or [])]
        if not xs:
            continue
        if is_recto and max(xs) < w * 0.175:
            dropped_gutter += 1
            continue
        if is_verso and min(xs) > w * 0.825:
            dropped_gutter += 1
            continue
        kept.append(ln)

    # Merge fragmented giant vermilion display heading into 1 clean full-width BaselineLine
    red_bb = detect_red_heading_bbox(rgb)
    merged_red = False
    if red_bb is not None:
        rx0, ry0, rx1, ry1 = red_bb
        filtered = []
        for ln in kept:
            ys = [p[1] for p in (ln.baseline or [])]
            xs = [p[0] for p in (ln.baseline or [])]
            if xs and ys:
                cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
                if (rx0 - 20) <= cx <= (rx1 + 20) and (ry0 - 15) <= cy <= (ry1 + 15):
                    continue
            filtered.append(ln)
        bl_y = int(ry0 + (ry1 - ry0) * 0.78)
        red_ln = BaselineLine(
            id="l_red_heading",
            baseline=[[rx0, bl_y], [rx1, bl_y]],
            boundary=[[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1]],
        )
        kept = [red_ln] + filtered
        merged_red = True

    seg.lines = kept
    return dropped_gutter, merged_red

t0 = time.time()
with out_jsonl.open("a", encoding="utf-8") as fh:
    for i, p in enumerate(todo, 1):
        im = crop_ub_footer(Image.open(p["image_path_wsl"]).convert("RGB"))
        rgb = np.array(im)
        seg = blla.segment(im, model=seg_net, device="cuda:0")
        dropped_gutter, merged_red = clean_and_merge_lines(seg, rgb, str(p.get("canvas_label") or ""))

        lines_out = []
        confs = []
        if seg.lines:
            preds = list(rec_net.predict(im, seg))
            for idx_l, pr in enumerate(preds):
                txt = unicodedata.normalize("NFC", pr.prediction.strip())
                c_val = float(sum(pr.confidences) / len(pr.confidences)) if pr.confidences else 0.0
                if txt:
                    lines_out.append({
                        "line_idx": idx_l,
                        "text": txt,
                        "conf": round(c_val, 4),
                        "baseline": [[int(x), int(y)] for x, y in (pr.baseline or [])],
                    })
                    confs.append(c_val)

        full_text = "\n".join(x["text"] for x in lines_out)
        med_conf = sorted(confs)[len(confs) // 2] if confs else 0.0
        rec = {
            "vol_id": spec["vol_id"],
            "cod": spec["cod"],
            "canvas_idx": int(p["canvas_idx"]),
            "canvas_label": p.get("canvas_label"),
            "canvas_id": p.get("canvas_id"),
            "service_id": p.get("service_id"),
            "license": spec["license"],
            "human_verified": False,
            "model_provenance": {
                "seg_model": Path(seg_path).name,
                "rec_model": Path(rec_path).name,
                "rec_sha256_12": rec_sha,
                "backend": spec["backend"],
                "ub_footer_cropped": True,
                "gutter_dropped_lines": dropped_gutter,
                "red_heading_merged": merged_red,
            },
            "n_lines": len(lines_out),
            "n_words": len(full_text.split()),
            "median_conf": round(med_conf, 4),
            "text": full_text,
            "lines": lines_out,
        }
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()

        if i % 20 == 0 or i == len(todo):
            rate = i / max(0.01, (time.time() - t0) / 3600.0)
            eta_m = (len(todo) - i) / max(0.01, rate) * 60.0
            first_l = lines_out[0]["text"][:46] if lines_out else "<blank>"
            print(
                f"  [HTR {spec['vol_id']}] {i}/{len(todo)} ({rate:.0f} pp/hr, ETA {eta_m:.1f}m) | {p.get('canvas_label')} {len(lines_out)}L conf={med_conf:.2f} | {first_l}",
                flush=True,
            )
'''
    worker_py.write_text(worker_code.strip() + "\n", encoding="utf-8", newline="\n")

    if backend == "cuda":
        cmd = f"{CUDA_ENV}; LUDWIG_SPEC_PATH={win_to_wsl(spec_path)!r} {CUDA_PY} {win_to_wsl(worker_py)!r}"
    else:
        # Omit AOTriton for dynamic-width ROCm inference (Lesson #5: 4.19s/p vs 60s/p!)
        cmd = (
            "HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 "
            "MIOPEN_FIND_MODE=FAST TORCH_COMPILE_DISABLE=1 "
            f"LUDWIG_SPEC_PATH={win_to_wsl(spec_path)!r} {ROCM_PY} {win_to_wsl(worker_py)!r}"
        )
    print(f"[LAUNCH] {backend.upper()} HTR for cpg{cod} ...", flush=True)
    proc = subprocess.run(["wsl", "--", "bash", "-lc", cmd], check=False)
    return int(proc.returncode)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volumes", default="261-272", help="Comma list or range, e.g. 261-272 or 261,262")
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--backend", choices=("cuda", "rocm"), default="cuda")
    ap.add_argument("--rec-model", default=DEFAULT_REC_MODEL)
    ap.add_argument("--seg-model", default=DEFAULT_SEG_MODEL)
    ap.add_argument("--sleep", type=float, default=0.25)
    args = ap.parse_args()

    EXPORT_ROOT.mkdir(parents=True, exist_ok=True)
    vols = _parse_volumes(args.volumes)

    if args.download_only:
        cat = []
        for cod in vols:
            info = download_volume(cod, sleep_s=args.sleep)
            cat.append({k: v for k, v in info.items() if k != "pages"})
        CATALOG_PATH.write_text(json.dumps(cat, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nDOWNLOAD COMPLETE: {len(cat)} volumes, {sum(x['n_downloaded'] for x in cat)} pages cached.", flush=True)
        return 0

    for cod in vols:
        rc = transcribe_volume(cod, backend=args.backend, rec_model_wsl=args.rec_model, seg_model_wsl=args.seg_model)
        if rc != 0:
            print(f"[ERROR] cpg{cod} exited with rc={rc}", flush=True)
            return rc
    print(f"\nALL REQUESTED VOLUMES COMPLETE ({args.volumes})!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
