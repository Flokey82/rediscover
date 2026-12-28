#!/usr/bin/env python3
"""Dual-GPU bavarikon / MDZ Rural Court & Council Books HTR + Digest + Social Graph Pipeline.

Five verified Bavarian-Austrian border rural court, council, and peasant-revolt books:
  1. 04_thum_vs_froehlich_1620              (34 pp,  PDM 1.0 + CC0, german_kanzlei)
  2. 01_wasserburg_wendelbuecher_1598_1612  (490 pp, PDM 1.0 + CC0, german_kanzlei)
  3. 03_wasserburg_ratsprotokoll_1620       (354 pp, PDM 1.0 + CC0, german_kanzlei)
  4. 05_bauernaufstand_1705_1706            (563 pp, CC-BY-NC-SA 4.0 scans + CC0 meta, ppocrv6 print)
  5. 02_brandstetten_verhoer_1762_1799      (274 pp, PDM 1.0 + CC0, german_kurrent)

Ordered so --direction forward (RTX 5060 Ti CUDA) takes #4 -> #1 -> #3 -> #5 (~64m)
and --direction reverse (AMD Radeon 890M ROCm) takes #2 Brandstetten (~43m).

Usage:
  .venv/Scripts/python.exe scripts/run_bavarikon_rural_courts.py --download-only
  .venv/Scripts/python.exe scripts/run_bavarikon_rural_courts.py --backend cuda --direction forward --wait-for-fugger
  .venv/Scripts/python.exe scripts/run_bavarikon_rural_courts.py --backend rocm --direction reverse --wait-for-fugger
  .venv/Scripts/python.exe scripts/run_bavarikon_rural_courts.py --triage
  .venv/Scripts/python.exe scripts/run_bavarikon_rural_courts.py --search "Schwein|Straff|Glaser|Eyer"
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import ssl
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

OUT_ROOT = ROOT / "data/exports/bavarikon_rural_courts"
LOCK_DIR = OUT_ROOT / "locks"
SCAN_ROOT = ROOT / "data/scans/bavarikon_rural_courts"
STATUS_MD = OUT_ROOT / "STATUS.md"
FUGGER_DIR = ROOT / "data/exports/fuggerzeitungen_corpus"

CTX = ssl.create_default_context()
HEADERS = {"User-Agent": "RediscoverResearch/1.0 (historical-ocr-public-domain; polite-fetcher)"}

CUDA_ENV = "export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"
ROCM_INF_ENV = (
    "export HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 "
    "MIOPEN_FIND_MODE=FAST TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=3"
)

BOOKS: list[dict[str, Any]] = [
    {
        "slug": "04_thum_vs_froehlich_1620",
        "num": 4,
        "object_id": "bav:AWA-AKT-00000BAV80037129",
        "title": "Streitsache Christoph Thum gegen Hans Fröhlich wegen Injurien (Haag / Wasserburg)",
        "place": "Haag / Wasserburg am Inn",
        "years": "1620",
        "image_license": "PDM 1.0",
        "metadata_license": "CC0 1.0",
        "preset": "german_kanzlei_commercial_ppocrv6_ft",
        "model_file": "german_kanzlei_commercial_ppocrv6_ft.safetensors",
        "script_note": "1620 Early New High German Kanzleischrift (rival glazier slander lawsuit)",
    },
    {
        "slug": "01_wasserburg_wendelbuecher_1598_1612",
        "num": 1,
        "object_id": "bav:AWA-AKT-00000BAV80039005",
        "title": "Wendelbücher des Stadtgerichts Wasserburg am Inn",
        "place": "Wasserburg am Inn",
        "years": "1598-1612",
        "image_license": "PDM 1.0",
        "metadata_license": "CC0 1.0",
        "preset": "german_kanzlei_commercial_ppocrv6_ft",
        "model_file": "german_kanzlei_commercial_ppocrv6_ft.safetensors",
        "script_note": "1598-1612 Early New High German Kanzleischrift (municipal misdemeanor & fine ledgers)",
    },
    {
        "slug": "03_wasserburg_ratsprotokoll_1620",
        "num": 3,
        "object_id": "bav:AWA-AKT-00000BAV80038194",
        "title": "Ratsprotokoll der Stadt Wasserburg am Inn 1620",
        "place": "Wasserburg am Inn",
        "years": "1620",
        "image_license": "PDM 1.0",
        "metadata_license": "CC0 1.0",
        "preset": "german_kanzlei_commercial_ppocrv6_ft",
        "model_file": "german_kanzlei_commercial_ppocrv6_ft.safetensors",
        "script_note": "1620 Early New High German Kanzleischrift (town council minutes at outbreak of Thirty Years' War)",
    },
    {
        "slug": "05_bauernaufstand_1705_1706",
        "num": 5,
        "object_id": "bav:BSB-MDZ-00000BSB00125710",
        "title": "Akten zur Geschichte des bairischen Bauernaufstandes 1705/06 (Teile 2 & 3: 1706-1719 & Verhörprotokolle)",
        "place": "Upper Bavaria / Munich / Braunau",
        "years": "1705-1719 (1914-1915 ed.)",
        "image_license": "CC-BY-NC-SA-4.0",
        "metadata_license": "CC0 1.0",
        "preset": "ppocrv6_multilingual",
        "model_file": "pp-ocrv6-medium.safetensors",
        "script_note": "1914-1915 printed German Antiqua edition (Parts 2 & 3 bound together)",
    },
    {
        "slug": "06_bauernaufstand_teil1_1705",
        "num": 6,
        "object_id": "bav:BSB-MDZ-00000BSB00125711",
        "title": "Akten zur Geschichte des bairischen Bauernaufstandes 1705/06 (Teil 1: Akten des Jahres 1705)",
        "place": "Upper Bavaria / Munich / Braunau",
        "years": "1705 (1912 ed.)",
        "image_license": "CC-BY-NC-SA-4.0",
        "metadata_license": "CC0 1.0",
        "preset": "ppocrv6_multilingual",
        "model_file": "pp-ocrv6-medium.safetensors",
        "script_note": "1912 printed German Antiqua edition (Part 1 — completes the full 3-part trilogy!)",
    },
    {
        "slug": "02_brandstetten_verhoer_1762_1799",
        "num": 2,
        "object_id": "bav:AWA-AKT-00000BAV80039019",
        "title": "Brief- und Verhörprotokoll der Hofmark Brandstetten",
        "place": "Hofmark Brandstetten (near Edling / Wasserburg)",
        "years": "1762-1799",
        "image_license": "PDM 1.0",
        "metadata_license": "CC0 1.0",
        "preset": "german_kurrent_ppocrv6_ft",
        "model_file": "german_kurrent_ppocrv6_ft.safetensors",
        "script_note": "1762-1799 Bavarian rural Kurrent (manor-court hearings, farm handovers, peasant disputes)",
    },
]


def _fetch_bytes(url: str, timeout: int = 40, retries: int = 7) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
                return r.read()
        except Exception as exc:
            last_err = exc
            backoff = min(60.0, 2.0 * (2**attempt))
            if attempt >= 2:
                print(f"  [Net retry {attempt+1}/{retries}] {exc} (sleeping {backoff:.0f}s)", flush=True)
            time.sleep(backoff)
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def _is_likely_blank_or_binding(img_path: Path) -> tuple[bool, float]:
    raw = np.fromfile(str(img_path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return True, 0.0
    h, w = img.shape
    crop = img[int(h * 0.08):int(h * 0.92), int(w * 0.08):int(w * 0.92)]
    if crop.size == 0:
        return True, 0.0
    if float(np.median(crop)) < 95.0:
        return True, 0.0
    bg = cv2.GaussianBlur(crop, (0, 0), sigmaX=25)
    diff = bg.astype(np.int16) - crop.astype(np.int16)
    ink_frac = float(np.mean(diff > 22))
    return (ink_frac < 0.0040), ink_frac


def _download_book(book: dict[str, Any], width: int = 1600) -> Path:
    slug = book["slug"]
    sdir = SCAN_ROOT / slug
    sdir.mkdir(parents=True, exist_ok=True)
    meta_fp = sdir / "pages_meta.json"
    obj_fp = sdir / "bav_object.json"

    if obj_fp.exists():
        bav_obj = json.loads(obj_fp.read_text(encoding="utf-8"))
    else:
        url = f"https://www.bavarikon.de/object/{book['object_id']}"
        html = _fetch_bytes(url).decode("utf-8", "ignore")
        m = re.search(r"window\.bavObject\s*=\s*(\{.*?\});\s*\n", html)
        if not m:
            raise RuntimeError(f"Could not parse window.bavObject from {url}")
        bav_obj = json.loads(m.group(1))
        obj_fp.write_text(json.dumps(bav_obj, ensure_ascii=False), encoding="utf-8")

    raw_pages = bav_obj.get("pages") or []
    tasks: list[tuple[int, str, Path]] = []
    for idx, pg in enumerate(raw_pages):
        pid = pg["identifier"]
        img_url = f"https://api.digitale-sammlungen.de/iiif/image/v2/{pid}/full/{width},/0/default.jpg"
        out_p = sdir / f"{slug}_p{idx:04d}.jpg"
        if not out_p.exists() or out_p.stat().st_size < 5000:
            tasks.append((idx, img_url, out_p))

    if tasks:
        print(f"[DL {slug}] Downloading {len(tasks)}/{len(raw_pages)} pages politely (2 workers, 0.18s)...", flush=True)
        done = 0
        failed = 0
        t0 = time.perf_counter()

        def _dl(item: tuple[int, str, Path]) -> bool:
            idx, u, out_p = item
            try:
                data = _fetch_bytes(u)
                tmp = out_p.with_suffix(".jpg.tmp")
                tmp.write_bytes(data)
                tmp.replace(out_p)
                time.sleep(0.18)
                return True
            except Exception as exc:
                print(f"  [WARN {slug} p{idx:04d}] {exc}", flush=True)
                return False

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for ok in ex.map(_dl, tasks):
                done += 1
                if not ok:
                    failed += 1
                if done % 100 == 0 or done == len(tasks):
                    el = time.perf_counter() - t0
                    print(f"  [DL {slug}] {done}/{len(tasks)} (fail={failed}, {el:.0f}s, {done/max(0.1,el):.1f} p/s)", flush=True)
        if failed > max(10, int(0.05 * len(tasks))):
            raise RuntimeError(f"[{slug}] Too many download failures ({failed}/{len(tasks)})")

    if not meta_fp.exists():
        pages = []
        n_blank = 0
        for idx, pg in enumerate(raw_pages):
            pid = pg["identifier"]
            out_p = sdir / f"{slug}_p{idx:04d}.jpg"
            is_blank, ink_frac = _is_likely_blank_or_binding(out_p) if out_p.exists() else (True, 0.0)
            if is_blank:
                n_blank += 1
            pages.append({
                "slug": slug,
                "page_index": idx,
                "page_num": idx + 1,
                "iiif_id": pid,
                "native_number": str(pg.get("nativeNumber") or ""),
                "section_title": str(pg.get("title") or ""),
                "bavarikon_url": f"https://www.bavarikon.de/object/{book['object_id']}?p={idx+1}",
                "image_url": f"https://api.digitale-sammlungen.de/iiif/image/v2/{pid}/full/{width},/0/default.jpg",
                "local_path": str(out_p).replace("\\", "/"),
                "is_blank": is_blank,
                "ink_frac": round(ink_frac, 5),
                "routed_preset": "none" if is_blank else book["preset"],
                "model_file": "" if is_blank else book["model_file"],
            })
        meta = {
            **book,
            "bavarikon_url": f"https://www.bavarikon.de/object/{book['object_id']}",
            "rights_declarations": bav_obj.get("rightsDeclarations"),
            "holding_institution": bav_obj.get("holdingInstitution"),
            "total_pages": len(pages),
            "blank_pages": n_blank,
            "non_blank_pages": len(pages) - n_blank,
            "pages": pages,
        }
        tmp_meta = meta_fp.with_suffix(".json.tmp")
        tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_meta.replace(meta_fp)
        print(f"[META {slug}] {len(pages)-n_blank} non-blank / {n_blank} blank | preset={book['preset']}", flush=True)
    return meta_fp


def _ensure_wsl_worker_script() -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    worker_py = OUT_ROOT / "_bavarikon_htr_worker.py"
    code = r'''import json, os, sys, time
from pathlib import Path
import torch
from PIL import Image
from kraken import blla, rpred
from kraken.configs import RecognitionInferenceConfig
from kraken.lib import vgsl
from kraken.models import load_models

meta_fp = Path(sys.argv[1])
out_jsonl = Path(sys.argv[2])
backend = sys.argv[3]  # "cuda" or "rocm"
out_jsonl.parent.mkdir(parents=True, exist_ok=True)

def to_wsl(p: str) -> str:
    p = p.replace("\\", "/")
    if len(p) >= 2 and p[1] == ":":
        return f"/mnt/{p[0].lower()}{p[2:]}"
    return p

meta = json.loads(meta_fp.read_text(encoding="utf-8"))
slug = meta["slug"]
model_file = meta["model_file"]
pages = meta["pages"]

done_idx = set()
if out_jsonl.exists():
    for ln in out_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.strip():
            try:
                done_idx.add(int(json.loads(ln)["page_index"]))
            except Exception:
                pass

todo = [p for p in pages if p["page_index"] not in done_idx]
print(f"[{backend.upper()} {slug}] Total={len(pages)} | Done={len(done_idx)} | Todo={len(todo)}", flush=True)
if not todo:
    raise SystemExit(0)

t_load = time.perf_counter()
seg_dev = "cuda:0" if backend == "cuda" else "cpu"
bsize = 32 if backend == "cuda" else 16
n_thr = 4 if backend == "cuda" else 3
torch.set_num_threads(n_thr)
seg_model = vgsl.TorchVGSLModel.load_model(os.path.expanduser("~/kraken-models/blla_wave10_commercial.mlmodel"))
rec_model = load_models(os.path.expanduser(f"~/kraken-models/{model_file}"), tasks=["recognition"])[0]
rec_model.prepare_for_inference(RecognitionInferenceConfig(
    accelerator="gpu" if torch.cuda.is_available() else "cpu",
    device=1 if torch.cuda.is_available() else "auto",
    precision="32-true",
    num_threads=n_thr,
    num_line_workers=0,
    batch_size=bsize,
    bidi_reordering="L",
))
dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
print(f"[{backend.upper()} {slug}] Loaded BLLA({seg_dev}) + {model_file} ({dev_name}) in {time.perf_counter()-t_load:.1f}s", flush=True)

t0 = time.perf_counter()
n_proc = 0
with out_jsonl.open("a", encoding="utf-8") as fh:
    for p in todo:
        idx = p["page_index"]
        entry = dict(p)
        if p["is_blank"]:
            entry.update({"n_lines": 0, "n_words": 0, "confidence": 0.0, "sec": 0.0, "lines": [], "text": "", "backend": backend})
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fh.flush()
            n_proc += 1
            continue
        tp = time.perf_counter()
        try:
            im = Image.open(to_wsl(p["local_path"])).convert("RGB")
            seg = blla.segment(im, model=seg_model, device=seg_dev)
            recs = list(rec_model.predict(im, seg))
            lines, confs = [], []
            for r in recs:
                txt = " ".join((r.prediction or "").split())
                if txt:
                    lines.append(txt)
                    if getattr(r, "confidences", None):
                        confs.append(sum(r.confidences) / max(1, len(r.confidences)))
            mean_conf = round(sum(confs) / max(1, len(confs)), 4) if confs else 0.0
            full_text = "\n".join(lines)
            words = sum(len(x.split()) for x in lines)
            dt = round(time.perf_counter() - tp, 2)
            entry.update({"n_lines": len(lines), "n_words": words, "confidence": mean_conf, "sec": dt, "lines": lines, "text": full_text, "backend": backend})
        except Exception as exc:
            entry.update({"n_lines": 0, "n_words": 0, "confidence": 0.0, "sec": round(time.perf_counter() - tp, 2), "lines": [], "text": "", "backend": backend, "error": str(exc)})
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fh.flush()
        n_proc += 1
        if n_proc % 30 == 0 or n_proc == len(todo):
            el = time.perf_counter() - t0
            rate = n_proc / max(0.1, el)
            rem = (len(todo) - n_proc) / max(0.02, rate)
            head = (entry["lines"][0][:52] if entry.get("lines") else "(empty)")
            print(f"  [{backend.upper()} {slug}] p{idx+1:04d} ({n_proc}/{len(todo)}, {rate*3600:.0f} pp/hr, ETA {rem/60:.1f}m) | {entry['n_lines']:2d}L conf={entry['confidence']:.2f} | {head}", flush=True)

print(f"BOOK_HTR_DONE slug={slug} backend={backend} pages={n_proc} elapsed_min={(time.perf_counter()-t0)/60:.2f}", flush=True)
'''
    worker_py.write_text(code, encoding="utf-8", newline="\n")
    return worker_py


def _wait_for_fugger_gpu(backend: str) -> None:
    """Wait until the matching GPU (cuda or rocm) has zero active Fuggerzeitungen locks."""
    flock_dir = FUGGER_DIR / "locks"
    waited = False
    while True:
        busy = False
        if flock_dir.exists():
            for lf in flock_dir.glob("Cod_*.lock"):
                try:
                    info = json.loads(lf.read_text(encoding="utf-8"))
                    if info.get("backend") == backend:
                        busy = True
                        break
                except Exception:
                    pass
        if not busy:
            if waited:
                print(f"[{backend.upper()}] Fuggerzeitungen {backend.upper()} GPU is now FREE! Starting bavarikon HTR!", flush=True)
            return
        if not waited:
            print(f"[{backend.upper()}] Waiting politely for Fuggerzeitungen {backend.upper()} GPU to finish...", flush=True)
            waited = True
        time.sleep(20.0)


def _try_claim_book(slug: str, backend: str) -> Path | None:
    bdir = OUT_ROOT / slug
    if (bdir / "DONE.json").exists():
        return None
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    lock_fp = LOCK_DIR / f"{slug}.lock"
    try:
        fd = os.open(str(lock_fp), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"slug": slug, "backend": backend, "pid": os.getpid(), "ts": time.time()}, fh)
        return lock_fp
    except FileExistsError:
        return None


def _refresh_status() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# bavarikon / MDZ Rural Court & Council Books — HTR Status",
        "",
        f"Updated: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        "",
        "| # | Book | Years | License | Specialist | Status | Backend | Pages | Words | Conf | Time |",
        "|---:|---|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    tot_pages = 0
    tot_words = 0
    done_cnt = 0
    for b in sorted(BOOKS, key=lambda x: x["num"]):
        slug = b["slug"]
        bdir = OUT_ROOT / slug
        done_fp = bdir / "DONE.json"
        lock_fp = LOCK_DIR / f"{slug}.lock"
        if done_fp.exists():
            d = json.loads(done_fp.read_text(encoding="utf-8"))
            done_cnt += 1
            tot_pages += int(d.get("total_pages", 0))
            tot_words += int(d.get("total_words", 0))
            lines.append(
                f"| {b['num']} | `{slug}` | {b['years']} | `{b['image_license']}` | `{b['preset']}` | **DONE** | `{d.get('backend')}` | {d.get('total_pages', 0)} | {d.get('total_words', 0):,} | {d.get('mean_conf', 0):.4f} | {d.get('elapsed_min', 0):.1f}m |"
            )
        elif lock_fp.exists():
            try:
                lk = json.loads(lock_fp.read_text(encoding="utf-8"))
                bk = lk.get("backend", "?")
            except Exception:
                bk = "?"
            ocr_fp = bdir / "pages_ocr.jsonl"
            n_cur = sum(1 for _ in ocr_fp.open("r", encoding="utf-8", errors="ignore")) if ocr_fp.exists() else 0
            lines.append(
                f"| {b['num']} | `{slug}` | {b['years']} | `{b['image_license']}` | `{b['preset']}` | *running ({n_cur})* | `{bk}` | - | - | - | - |"
            )
        else:
            meta_fp = SCAN_ROOT / slug / "pages_meta.json"
            st = "downloaded (ready)" if meta_fp.exists() else "pending"
            lines.append(
                f"| {b['num']} | `{slug}` | {b['years']} | `{b['image_license']}` | `{b['preset']}` | {st} | - | - | - | - | - |"
            )
    lines.insert(3, f"**Progress:** **`{done_cnt} / {len(BOOKS)}` books** · **`{tot_pages:,}` pages** · **`{tot_words:,}` words**")
    STATUS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _process_one_book(book: dict[str, Any], backend: str, worker_py: Path) -> None:
    slug = book["slug"]
    bdir = OUT_ROOT / slug
    bdir.mkdir(parents=True, exist_ok=True)
    t_book = time.perf_counter()

    # Wait if --download-only is still writing pages_meta.json, else download directly
    meta_fp = SCAN_ROOT / slug / "pages_meta.json"
    if not meta_fp.exists():
        meta_fp = _download_book(book)

    ocr_jsonl = bdir / "pages_ocr.jsonl"
    py_bin = "~/kraken-cuda-venv/bin/python" if backend == "cuda" else "~/kraken-rocm-venv/bin/python"
    env_pre = CUDA_ENV if backend == "cuda" else ROCM_INF_ENV
    cmd = f"{env_pre}; {py_bin} {win_to_wsl(worker_py)!r} {win_to_wsl(meta_fp)!r} {win_to_wsl(ocr_jsonl)!r} {backend}"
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
        if "RuntimeWarning" not in ln and "As = 1.0" not in ln and "t1 = (" not in ln and "t2 = " not in ln and "xnack" not in ln:
            print(ln, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"[{backend} {slug}] HTR failed (rc={rc})")

    rows = [json.loads(l) for l in ocr_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    nb = [p for p in rows if not p.get("is_blank") and int(p.get("n_words") or 0) > 0]
    done_info = {
        "slug": slug,
        "num": book["num"],
        "object_id": book["object_id"],
        "title": book["title"],
        "years": book["years"],
        "image_license": book["image_license"],
        "metadata_license": book["metadata_license"],
        "preset": book["preset"],
        "backend": backend,
        "total_pages": len(rows),
        "non_blank_pages": len(nb),
        "total_lines": sum(int(p.get("n_lines") or 0) for p in nb),
        "total_words": sum(int(p.get("n_words") or 0) for p in nb),
        "mean_conf": round(sum(float(p.get("confidence") or 0.0) for p in nb) / max(1, len(nb)), 4),
        "elapsed_min": round((time.perf_counter() - t_book) / 60.0, 2),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (bdir / "DONE.json").write_text(json.dumps(done_info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE {backend.upper()} {slug}] {done_info['non_blank_pages']} pp | {done_info['total_words']:,} words | conf={done_info['mean_conf']} | {done_info['elapsed_min']}m\n", flush=True)


def run_search(query: str, max_hits: int = 30) -> int:
    pat = re.compile(query, re.IGNORECASE)
    hits = 0
    for b in sorted(BOOKS, key=lambda x: x["num"]):
        ocr_fp = OUT_ROOT / b["slug"] / "pages_ocr.jsonl"
        if not ocr_fp.exists():
            continue
        for ln in ocr_fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            p = json.loads(ln)
            for li, line_txt in enumerate(p.get("lines") or []):
                if pat.search(line_txt):
                    print(f"[{b['slug']} p{p['page_num']:04d} L{li+1:02d}] {line_txt}")
                    hits += 1
                    if hits >= max_hits:
                        print(f"... capped at {max_hits} hits")
                        return 0
    print(f"Total hits: {hits}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="bavarikon/MDZ Rural Court & Council Books Dual-GPU HTR Runner")
    ap.add_argument("--download-only", action="store_true", help="Pre-download all 5 books and build pages_meta.json (0% GPU)")
    ap.add_argument("--backend", choices=["cuda", "rocm"], default="cuda")
    ap.add_argument("--direction", choices=["forward", "reverse"], default="forward")
    ap.add_argument("--wait-for-fugger", action="store_true", help="Wait politely until this GPU finishes Fuggerzeitungen")
    ap.add_argument("--books", type=str, default=None, help="Comma-separated book numbers (e.g. 1,2,3,4,5)")
    ap.add_argument("--search", type=str, default=None, help="Regex search across transcribed books")
    args = ap.parse_args()

    if args.search:
        return run_search(args.search)

    sel = list(BOOKS)
    if args.books:
        want = {int(x.strip()) for x in args.books.split(",") if x.strip()}
        sel = [b for b in sel if b["num"] in want]

    if args.download_only:
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        for b in sel:
            _download_book(b)
            _refresh_status()
        print("=== ALL BAVARIKON BOOKS DOWNLOADED & READY ===", flush=True)
        return 0

    if args.wait_for_fugger:
        _wait_for_fugger_gpu(args.backend)

    if args.direction == "reverse":
        sel.reverse()

    worker_py = _ensure_wsl_worker_script()
    _refresh_status()

    processed = 0
    for b in sel:
        slug = b["slug"]
        lock_fp = _try_claim_book(slug, args.backend)
        if lock_fp is None:
            continue
        try:
            _refresh_status()
            _process_one_book(b, args.backend, worker_py)
            processed += 1
        except Exception as exc:
            print(f"[ERROR {args.backend.upper()} {slug}] {exc}", flush=True)
        finally:
            lock_fp.unlink(missing_ok=True)
            _refresh_status()

    print(f"=== [{args.backend.upper()}] BAVARIKON WORKER FINISHED ({processed} book(s)) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
