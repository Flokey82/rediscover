"""Heterogeneous Dual-GPU 27-Volume ÖNB Fuggerzeitungen Corpus HTR Engine (`Cod. 8949-8975`, 39,457 Canvases).

Designed to run TWO parallel workers simultaneously with ZERO GPU contention & ZERO duplicate work:
  - Worker A (RTX 5060 Ti 16GB CUDA): `--backend cuda --direction forward`  (`Cod. 8950 -> 8975`)
  - Worker B (AMD Radeon 890M ROCm):  `--backend rocm --direction reverse`  (`Cod. 8975 -> 8950`)

Both workers claim unclaimed volumes atomically via `O_CREAT|O_EXCL` lockfiles and meet in the middle!
Every volume is 100% resumable at the canvas level (`pages_ocr.jsonl`) and outputs a unified,
instantly searchable corpus under `data/exports/fuggerzeitungen_corpus/Cod_XXXX/pages_ocr.jsonl`
plus a live `CORPUS_STATUS.md` progress board.

Translation & Lemonade LLM triage run separately afterward (or asynchronously on Lemonade host
`192.168.86.208`) so HTR throughput is never blocked by LLM latency.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.script_router import load_best_router, read_image_unicode
from rediscover.social.correspondence import constrain_route_by_archive_prior
from wave6_ppocrv6_engine import CUDA_ENV, ROCM_INF_ENV, win_to_wsl

CORPUS_DIR = ROOT / "data/exports/fuggerzeitungen_corpus"
CATALOG_FP = CORPUS_DIR / "fuggerzeitungen_27vol_catalog.json"
LOCK_DIR = CORPUS_DIR / "locks"
SCAN_ROOT = ROOT / "data/scans/fuggerzeitungen_corpus"
STATUS_MD = CORPUS_DIR / "CORPUS_STATUS.md"

CTX = ssl.create_default_context()
HEADERS = {"User-Agent": "RediscoverResearch/1.0 (historical-ocr-correspondence; polite-fetcher)"}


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


def _acquire_download_mutex(backend: str, cod: int) -> Path:
    """Ensure only ONE worker downloads from api.onb.ac.at at a time (strict polite pacing)."""
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    dl_lock = LOCK_DIR / "download.lock"
    waited = False
    while True:
        try:
            fd = os.open(str(dl_lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"backend": backend, "cod": cod, "pid": os.getpid(), "ts": time.time()}, fh)
            return dl_lock
        except FileExistsError:
            # Break stale lock older than 45 min
            try:
                if (time.time() - dl_lock.stat().st_mtime) > 2700:
                    dl_lock.unlink(missing_ok=True)
                    continue
            except Exception:
                pass
            if not waited:
                print(f"[{backend.upper()} Cod.{cod}] Waiting politely for global download mutex (other GPU fetching)...", flush=True)
                waited = True
            time.sleep(5.0)


def _extract_v3_image_url(canvas: dict[str, Any], width: int = 1600) -> str | None:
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


def _is_likely_blank_or_binding(img_path: Path) -> tuple[bool, float]:
    arr = np.fromfile(str(img_path), dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return True, 0.0
    h, w = bgr.shape[:2]
    crop = bgr[int(h * 0.10) : int(h * 0.90), int(w * 0.12) : int(w * 0.88)]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if float(np.median(gray)) < 75.0:
        return True, 0.0
    bg = cv2.GaussianBlur(gray, (0, 0), 21)
    diff = bg.astype(np.float32) - gray.astype(np.float32)
    ink_frac = float((diff > 28.0).mean())
    return (ink_frac < 0.0022), ink_frac


def _ensure_cod8949_migrated() -> None:
    """Register our already-completed Cod. 8949 (1,024 canvases, 462,513 words) inside the unified corpus dir."""
    src_ocr = ROOT / "data/exports/fuggerzeitungen_cod8949_full/pages_ocr.jsonl"
    dst_dir = CORPUS_DIR / "Cod_8949"
    done_fp = dst_dir / "DONE.json"
    if done_fp.exists() or not src_ocr.exists():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_ocr = dst_dir / "pages_ocr.jsonl"
    if not dst_ocr.exists():
        shutil.copy2(src_ocr, dst_ocr)
    pages = [json.loads(l) for l in dst_ocr.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    nb = [p for p in pages if not p.get("is_blank") and int(p.get("n_words") or 0) > 0]
    done_fp.write_text(
        json.dumps(
            {
                "cod": 8949,
                "date_raw": "16. Jhdt.; 1568-1573",
                "backend": "cuda",
                "total_canvases": len(pages),
                "non_blank_pages": len(nb),
                "total_lines": sum(int(p.get("n_lines") or 0) for p in nb),
                "total_words": sum(int(p.get("n_words") or 0) for p in nb),
                "mean_conf": round(sum(float(p.get("confidence") or 0.0) for p in nb) / max(1, len(nb)), 4),
                "elapsed_min": 59.71,
                "finished_at": "2026-12-27 18:24:00",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _refresh_status_board(catalog: dict[str, Any]) -> None:
    vols = catalog.get("volumes", [])
    lines = [
        "# ÖNB *Fuggerzeitungen* Full 27-Volume Corpus HTR Status (`Cod. 8949–8975`, `1568–1605`)",
        "",
        f"Updated: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        "",
        "| Volume | Years | Canvases | Status | Backend | Words | Mean Conf | Time |",
        "|---|---|---:|---|---|---:|---:|---:|",
    ]
    done_vols = 0
    done_canv = 0
    tot_words = 0
    for v in vols:
        cod = int(v["cod"])
        vdir = CORPUS_DIR / f"Cod_{cod}"
        done_fp = vdir / "DONE.json"
        lock_fp = LOCK_DIR / f"Cod_{cod}.lock"
        if done_fp.exists():
            info = json.loads(done_fp.read_text(encoding="utf-8"))
            done_vols += 1
            done_canv += int(v.get("canvas_count") or 0)
            tot_words += int(info.get("total_words") or 0)
            lines.append(
                f"| `Cod. {cod}` | {v.get('date_raw','')} | {v.get('canvas_count',0):,} | **DONE** | `{info.get('backend','?')}` | {info.get('total_words',0):,} | {info.get('mean_conf',0):.4f} | {info.get('elapsed_min',0):.1f}m |"
            )
        elif lock_fp.exists():
            try:
                lk = json.loads(lock_fp.read_text(encoding="utf-8"))
                bk = lk.get("backend", "?")
            except Exception:
                bk = "?"
            ocr_fp = vdir / "pages_ocr.jsonl"
            n_cur = sum(1 for _ in ocr_fp.open("r", encoding="utf-8", errors="ignore")) if ocr_fp.exists() else 0
            lines.append(
                f"| `Cod. {cod}` | {v.get('date_raw','')} | {v.get('canvas_count',0):,} | *running ({n_cur}/{v.get('canvas_count',0)})* | `{bk}` | - | - | - |"
            )
        else:
            lines.append(f"| `Cod. {cod}` | {v.get('date_raw','')} | {v.get('canvas_count',0):,} | pending | - | - | - | - |")

    tot_c = int(catalog.get("total_canvases") or 1)
    lines.insert(3, f"**Progress:** **`{done_vols} / {len(vols)}` volumes** · **`{done_canv:,} / {tot_c:,}` canvases ({100*done_canv/tot_c:.1f}%)** · **`{tot_words:,}` words transcribed**")
    lines.insert(4, "")
    STATUS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _try_claim_volume(cod: int, backend: str) -> Path | None:
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    if (CORPUS_DIR / f"Cod_{cod}" / "DONE.json").exists():
        return None
    lock_fp = LOCK_DIR / f"Cod_{cod}.lock"
    try:
        fd = os.open(str(lock_fp), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"cod": cod, "backend": backend, "pid": os.getpid(), "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}, fh)
        return lock_fp
    except FileExistsError:
        return None


def _ensure_wsl_worker_script() -> Path:
    worker_py = CORPUS_DIR / "_wsl_dual_gpu_htr_worker.py"
    code = r'''
import json, os, sys, time
from pathlib import Path
from PIL import Image
import torch
from kraken import blla
from kraken.configs import RecognitionInferenceConfig
from kraken.lib import vgsl
from kraken.models import load_models

meta_path = Path(sys.argv[1])
out_jsonl = Path(sys.argv[2])
backend = sys.argv[3]  # "cuda" or "rocm"

meta = json.loads(meta_path.read_text(encoding="utf-8"))
pages = meta["pages"]
cod = meta["cod"]

done_idx = set()
if out_jsonl.exists():
    for ln in out_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.strip():
            try:
                done_idx.add(int(json.loads(ln)["canvas_index"]))
            except Exception:
                pass

todo = [p for p in pages if int(p["canvas_index"]) not in done_idx]
print(f"[{backend.upper()} Cod.{cod}] Total={len(pages)} | Done={len(done_idx)} | Todo={len(todo)}", flush=True)
if not todo:
    print("VOLUME_HTR_DONE")
    sys.exit(0)

t_load = time.perf_counter()
seg_path = os.path.expanduser("~/kraken-models/blla_wave7_commercial.mlmodel")
seg_model = vgsl.TorchVGSLModel.load_model(seg_path)
seg_dev = "cuda:0" if backend == "cuda" else "cpu"
rec_bs = 32 if backend == "cuda" else 16
n_thr = 4 if backend == "cuda" else 3
torch.set_num_threads(n_thr)

rec_paths = {
    "german_kanzlei_commercial_ppocrv6_ft": os.path.expanduser("~/kraken-models/german_kanzlei_commercial_ppocrv6_ft.safetensors"),
    "western_humanist_16c_ppocrv6_ft_synth_v1": os.path.expanduser("~/kraken-models/western_humanist_16c_ppocrv6_ft_synth_v1.safetensors"),
}
rec_models = {}
for k, mp in rec_paths.items():
    net = load_models(mp, tasks=["recognition"])[0]
    net.prepare_for_inference(RecognitionInferenceConfig(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        device=1 if torch.cuda.is_available() else "auto",
        precision="32-true",
        num_threads=n_thr,
        num_line_workers=0,
        batch_size=rec_bs,
        bidi_reordering="L",
    ))
    rec_models[k] = net

dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"[{backend.upper()} Cod.{cod}] Loaded BLLA({seg_dev}) + 2 PP-OCRv6({dev_name}) in {time.perf_counter()-t_load:.1f}s", flush=True)

t0 = time.perf_counter()
n_proc = 0
with out_jsonl.open("a", encoding="utf-8") as fh:
    for p in todo:
        idx = int(p["canvas_index"])
        entry = dict(p)
        if p.get("is_blank"):
            entry.update({"n_lines": 0, "n_words": 0, "confidence": 0.0, "sec": 0.0, "lines": [], "text": "", "backend": backend})
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fh.flush()
            continue

        lp = str(p["local_path"]).replace("\\", "/")
        if len(lp) >= 2 and lp[1] == ":":
            lp = f"/mnt/{lp[0].lower()}{lp[2:]}"
        tp = time.perf_counter()
        try:
            im = Image.open(lp).convert("RGB")
            seg = blla.segment(im, model=seg_model, device=seg_dev)
            preset = p.get("routed_preset") or "german_kanzlei_commercial_ppocrv6_ft"
            net = rec_models.get(preset) or rec_models["german_kanzlei_commercial_ppocrv6_ft"]
            recs = list(net.predict(im, seg))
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
        if n_proc % 40 == 0 or n_proc == len(todo):
            el = time.perf_counter() - t0
            rate = n_proc / max(0.1, el)
            rem = (len(todo) - n_proc) / max(0.02, rate)
            head = (entry["lines"][0][:48] if entry.get("lines") else "(empty)")
            print(f"  [{backend.upper()} Cod.{cod}] c{idx:04d} ({n_proc}/{len(todo)}, {rate*3600:.0f} pp/hr, ETA {rem/60:.1f}m) | {entry['n_lines']:2d}L conf={entry['confidence']:.2f} | {head}", flush=True)

print(f"VOLUME_HTR_DONE cod={cod} backend={backend} pages={n_proc} elapsed_min={(time.perf_counter()-t0)/60:.2f}", flush=True)
'''
    worker_py.write_text(code, encoding="utf-8", newline="\n")
    return worker_py


def _process_one_volume(vol: dict[str, Any], backend: str, router: Any, worker_py: Path, min_free_gb: float = 80.0) -> None:
    cod = int(vol["cod"])
    vdir = CORPUS_DIR / f"Cod_{cod}"
    sdir = SCAN_ROOT / f"Cod_{cod}"
    vdir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)
    t_vol = time.perf_counter()

    # 1. Fetch manifest + canvases politely (strictly serialized via global download.lock!)
    mf_fp = sdir / "manifest_raw.json"
    need_dl = not mf_fp.exists()
    canvases: list[dict[str, Any]] = []
    tasks: list[tuple[int, str, Path]] = []
    if mf_fp.exists():
        mf = json.loads(mf_fp.read_text(encoding="utf-8"))
        canvases = mf.get("items", [])
        for idx, cv in enumerate(canvases):
            url = _extract_v3_image_url(cv, width=1600)
            out_p = sdir / f"Cod_{cod}_c{idx:04d}.jpg"
            if url and (not out_p.exists() or out_p.stat().st_size < 5000):
                tasks.append((idx, url, out_p))
        need_dl = bool(tasks)

    if need_dl:
        dl_lock = _acquire_download_mutex(backend, cod)
        try:
            if not mf_fp.exists():
                mf = json.loads(_fetch_bytes(vol["manifest_url"]).decode("utf-8"))
                mf_fp.write_text(json.dumps(mf, ensure_ascii=False), encoding="utf-8")
                canvases = mf.get("items", [])
                tasks = []
                for idx, cv in enumerate(canvases):
                    url = _extract_v3_image_url(cv, width=1600)
                    out_p = sdir / f"Cod_{cod}_c{idx:04d}.jpg"
                    if url and (not out_p.exists() or out_p.stat().st_size < 5000):
                        tasks.append((idx, url, out_p))

            if tasks:
                print(f"[{backend.upper()} Cod.{cod}] Downloading {len(tasks)}/{len(canvases)} canvases (global mutex, 2 polite workers)...", flush=True)
                done = 0
                failed = 0
                t_dl = time.perf_counter()

                def _dl(item: tuple[int, str, Path]) -> tuple[int, bool]:
                    idx, url, out_p = item
                    try:
                        data = _fetch_bytes(url)
                        tmp_p = out_p.with_suffix(".jpg.tmp")
                        tmp_p.write_bytes(data)
                        tmp_p.replace(out_p)
                        time.sleep(0.22)
                        return idx, True
                    except Exception as exc:
                        print(f"  [WARN {backend.upper()} Cod.{cod} c{idx:04d}] download failed after retries: {exc}", flush=True)
                        return idx, False

                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                    for _, ok in ex.map(_dl, tasks):
                        done += 1
                        if not ok:
                            failed += 1
                        if done % 200 == 0 or done == len(tasks):
                            el = time.perf_counter() - t_dl
                            print(f"  [{backend.upper()} Cod.{cod} DL] {done}/{len(tasks)} (fail={failed}, {el:.0f}s, {done/max(0.1,el):.1f} p/s)", flush=True)
                if failed > max(20, int(0.05 * len(tasks))):
                    raise RuntimeError(f"[{backend} Cod.{cod}] Too many failed canvas downloads ({failed}/{len(tasks)})")
        finally:
            dl_lock.unlink(missing_ok=True)

    # 2. Blank detection + Visual Script Router v5
    meta_fp = sdir / "pages_meta.json"
    if meta_fp.exists():
        meta = json.loads(meta_fp.read_text(encoding="utf-8"))
    else:
        pages = []
        n_blank = 0
        rcnt: Counter[str] = Counter()
        for idx, cv in enumerate(canvases):
            lbl_obj = cv.get("label") or {}
            lbl = str(next(iter(lbl_obj.values()), [str(idx + 1)])[0]) if isinstance(lbl_obj, dict) else str(idx + 1)
            out_p = sdir / f"Cod_{cod}_c{idx:04d}.jpg"
            img_url = _extract_v3_image_url(cv, width=1600) or ""
            is_blank, ink_frac = _is_likely_blank_or_binding(out_p) if out_p.exists() else (True, 0.0)
            route_name, preset, rconf = "blank", "none", 0.0
            if not is_blank:
                try:
                    res = router.route_image(read_image_unicode(out_p))
                    constrained = constrain_route_by_archive_prior(res, archive_prior="fuggerzeitungen")
                    route_name = str(constrained.get("route") or "german_kanzlei")
                    rconf = round(float(constrained.get("route_confidence") or constrained.get("confidence") or 0.0), 3)
                except Exception:
                    route_name, rconf = "german_kanzlei", 0.5
                if route_name in ("western_humanist_16c", "european_early_modern", "latin_medieval"):
                    preset = "western_humanist_16c_ppocrv6_ft_synth_v1"
                else:
                    preset = "german_kanzlei_commercial_ppocrv6_ft"
                rcnt[preset] += 1
            else:
                n_blank += 1
            pages.append({
                "cod": cod,
                "canvas_index": idx,
                "canvas_id": cv.get("id", f"{vol['manifest_url']}/canvas/{idx+1}"),
                "canvas_label": lbl,
                "viewer_url": vol.get("viewer_url", ""),
                "image_url": img_url,
                "local_path": str(out_p).replace("\\", "/"),
                "is_blank": is_blank,
                "ink_frac": round(ink_frac, 5),
                "route": route_name,
                "route_conf": rconf,
                "routed_preset": preset,
            })
        meta = {"cod": cod, "date_raw": vol.get("date_raw", ""), "total_canvases": len(pages), "blank_pages": n_blank, "route_counts": dict(rcnt), "pages": pages}
        meta_fp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        print(f"[{backend.upper()} Cod.{cod} Route] {len(pages)-n_blank} non-blank / {n_blank} blank | {dict(rcnt)}", flush=True)

    # 3. Run warm WSL2 GPU HTR worker (CUDA or ROCm!)
    ocr_jsonl = vdir / "pages_ocr.jsonl"
    py_bin = "~/kraken-cuda-venv/bin/python" if backend == "cuda" else "~/kraken-rocm-venv/bin/python"
    env_pre = CUDA_ENV if backend == "cuda" else (ROCM_INF_ENV + " OMP_NUM_THREADS=3")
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
        raise RuntimeError(f"[{backend} Cod.{cod}] HTR failed (rc={rc})")

    # 4. Write DONE.json summary
    rows = [json.loads(l) for l in ocr_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    nb = [p for p in rows if not p.get("is_blank") and int(p.get("n_words") or 0) > 0]
    done_info = {
        "cod": cod,
        "date_raw": vol.get("date_raw", ""),
        "backend": backend,
        "total_canvases": len(rows),
        "non_blank_pages": len(nb),
        "total_lines": sum(int(p.get("n_lines") or 0) for p in nb),
        "total_words": sum(int(p.get("n_words") or 0) for p in nb),
        "mean_conf": round(sum(float(p.get("confidence") or 0.0) for p in nb) / max(1, len(nb)), 4),
        "elapsed_min": round((time.perf_counter() - t_vol) / 60.0, 2),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (vdir / "DONE.json").write_text(json.dumps(done_info, indent=2), encoding="utf-8")
    print(f"\n[DONE {backend.upper()} Cod.{cod}] {done_info['non_blank_pages']} pp | {done_info['total_words']:,} words | conf={done_info['mean_conf']} | {done_info['elapsed_min']}m\n", flush=True)

    # Disk safety guard: prune raw scans ONLY if free disk drops below min_free_gb
    free_gb = shutil.disk_usage(ROOT).free / (1024**3)
    if free_gb < min_free_gb:
        print(f"[Disk Guard] Free space {free_gb:.1f} GB < {min_free_gb} GB -> pruning JPEGs in {sdir}", flush=True)
        for jpg in sdir.glob("*.jpg"):
            jpg.unlink(missing_ok=True)


def run_search(query: str, max_hits: int = 30) -> int:
    pat = re.compile(query, re.IGNORECASE)
    hits = 0
    for vdir in sorted(CORPUS_DIR.glob("Cod_*")):
        ocr_fp = vdir / "pages_ocr.jsonl"
        if not ocr_fp.exists():
            continue
        for ln in ocr_fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            p = json.loads(ln)
            for li, line_txt in enumerate(p.get("lines") or []):
                if pat.search(line_txt):
                    print(f"[{vdir.name} c{p['canvas_index']:04d} L{li+1:02d}] {line_txt}")
                    hits += 1
                    if hits >= max_hits:
                        print(f"... capped at {max_hits} hits")
                        return 0
    print(f"Total hits: {hits}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Dual-GPU 27-Volume ÖNB Fuggerzeitungen HTR Corpus Runner.")
    ap.add_argument("--backend", choices=["cuda", "rocm"], default="cuda")
    ap.add_argument("--direction", choices=["forward", "reverse"], default="forward")
    ap.add_argument("--max-volumes", type=int, default=None)
    ap.add_argument("--search", type=str, default=None, help="Regex search across all completed volumes.")
    args = ap.parse_args()

    if args.search:
        return run_search(args.search)

    _ensure_cod8949_migrated()
    catalog = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
    _refresh_status_board(catalog)

    vols = list(catalog["volumes"])
    if args.direction == "reverse":
        vols.reverse()

    router = load_best_router(ROOT / "data/models/script_router", prefer_cnn=True)
    worker_py = _ensure_wsl_worker_script()

    processed = 0
    errors = 0
    for vol in vols:
        if args.max_volumes is not None and processed >= args.max_volumes:
            break
        cod = int(vol["cod"])
        lock_fp = _try_claim_volume(cod, args.backend)
        if lock_fp is None:
            continue
        try:
            _refresh_status_board(catalog)
            _process_one_volume(vol, args.backend, router, worker_py)
            processed += 1
        except Exception as exc:
            errors += 1
            print(f"[ERROR {args.backend.upper()} Cod.{cod}] {exc} — sleeping 30s and continuing to next volume", flush=True)
            time.sleep(30.0)
        finally:
            lock_fp.unlink(missing_ok=True)
            _refresh_status_board(catalog)

    print(f"=== [{args.backend.upper()}] WORKER FINISHED ({processed} volume(s) completed, {errors} error(s)) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
