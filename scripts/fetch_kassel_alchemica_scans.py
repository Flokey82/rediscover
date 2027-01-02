#!/usr/bin/env python3
"""Polite, Resume-Safe Staged IIIF Pre-Downloader for UB Kassel ORKA Alchemica (`handschriften.mschem`).

Download-ONLY script (0% GPU — safe to run once approved, with strict archival netiquette):
  - Global `locks/download.lock` mutex so at most ONE process talks to ORKA at a time.
  - Strict politeness: `--workers 2`, `--pace 0.22` (global thread-safe request pacing),
    `7x` exponential backoff (`2s..60s`), atomic `.jpg.tmp -> .jpg` writes.
  - Disk-space guard: `--min-free-gb 80.0` checked before every volume.
  - Extracts ORKA `structures` ranges (`Einband`, `Farbkeil`, `Graukeil`, `Leerseite`) into per-volume
    `pages_meta.json` so Layer 1 HTR cleanly skips covers/color bars and flags blank/illustrated pages.
  - Supports `--wave1` (8 core sanity volumes, ~2,319 canvases) or `--all` (all 190 codices, 52,540 canvases).

Usage:
  .venv\\Scripts\\python.exe scripts/fetch_kassel_alchemica_scans.py --wave1 --workers 2 --pace 0.22
  .venv\\Scripts\\python.exe scripts/fetch_kassel_alchemica_scans.py --all --workers 2 --pace 0.22
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import ssl
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CORPUS_ROOT = ROOT / "data/corpora_htr/kassel_alchemica"
MANIFEST_DIR = CORPUS_ROOT / "manifests"
CATALOG_FP = CORPUS_ROOT / "catalog_kassel_alchemica.json"
SCANS_ROOT = ROOT / "data/scans/kassel_alchemica"
LOCK_FILE = ROOT / "data/exports/kassel_alchemica/locks/download.lock"
STATUS_MD = SCANS_ROOT / "DOWNLOAD_STATUS.md"

CTX = ssl.create_default_context()
UA = {"User-Agent": "Mozilla/5.0 (compatible; RediscoverArchivalResearch/1.0; +https://github.com/frohrweck/Rediscover)"}

# Wave 1 Sanity Batch (8 representative core codices, ~2,319 canvases total)
WAVE1_RECORD_IDS: list[str] = [
    "1377092862760",  # Diarium operationum chymicarum in novo laboratorio Mauritiano (291 pp)
    "1381745635760",  # Chemische Korrespondenz des Landgrafen Moritz (281 pp)
    "1295522935687",  # Lux lucens in tenebris, Alchemistische Öfen, Splendor solis (288 pp)
    "1538653007088",  # Benedictus Figulus, Raphael Egli, Michael Maier, Johannes Hartmann (276 pp)
    "1562675476559",  # Benedictus Figulus: Sammlung spagyrischer Rezepte (549 pp)
    "1543393818582",  # Chemische und technische Rezepte / Goldrezept (122 pp)
    "1594279700115",  # Verzeichniß der vornembsten Chymischen Wörter (87 pp — Decknamen glossary!)
    "1383292977476",  # Probirbuch Kurfürst August zu Sachsen (425 pp — assaying & metallurgy)
]

SKIP_STRUCT_KWS = ("einband", "farbkeil", "graukeil", "leerseite", "leerseiten", "vorderdeckel", "hinterdeckel", "buchrücken")


def _extract_lang_str(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        for item in val:
            if isinstance(item, dict) and str(item.get("@language", "")).lower() == "de":
                return str(item.get("@value", "")).strip()
        for item in val:
            if isinstance(item, dict) and "@value" in item:
                return str(item.get("@value", "")).strip()
    if isinstance(val, dict) and "@value" in val:
        return str(val["@value"]).strip()
    return str(val or "").strip()


def _parse_manifest_pages(rec_id: str, mf: dict[str, Any], width: int) -> list[dict[str, Any]]:
    # Map canvas_id -> structural labels from ORKA `structures`
    struct_by_cid: dict[str, list[str]] = {}
    for st in mf.get("structures") or []:
        lbl = _extract_lang_str(st.get("label"))
        if not lbl or lbl.upper() == "CONTENT":
            continue
        for cid in st.get("canvases") or []:
            struct_by_cid.setdefault(str(cid), []).append(lbl)

    canvases = (mf.get("sequences") or [{}])[0].get("canvases") or []
    pages: list[dict[str, Any]] = []
    for idx, c in enumerate(canvases):
        cid = str(c.get("@id") or "")
        imgs = c.get("images") or []
        svc = ""
        res_id = ""
        if imgs:
            res = imgs[0].get("resource") or {}
            res_id = str(res.get("@id") or "")
            sv = res.get("service")
            if isinstance(sv, list) and sv:
                sv = sv[0]
            if isinstance(sv, dict):
                svc = str(sv.get("@id") or sv.get("id") or "")
        img_url = f"{svc.rstrip('/')}/full/{width},/0/default.jpg" if svc else res_id
        s_labels = struct_by_cid.get(cid, [])
        low_joined = " ".join(s_labels).lower()
        struct_skip = any(k in low_joined for k in SKIP_STRUCT_KWS)
        pages.append({
            "canvas_idx": idx,
            "page_1based": idx + 1,
            "canvas_id": cid,
            "canvas_label": str(c.get("label") or ""),
            "structure_labels": s_labels,
            "structure_skip_hint": struct_skip,
            "service_id": svc,
            "image_url": img_url,
            "viewer_url": f"https://orka.bibliothek.uni-kassel.de/viewer/image/{rec_id}/{idx + 1}/",
            "orig_w": int(c.get("width") or 0),
            "orig_h": int(c.get("height") or 0),
        })
    return pages


class _Pacer:
    def __init__(self, pace_sec: float) -> None:
        self._pace = max(0.0, pace_sec)
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        if self._pace <= 0:
            return
        with self._lock:
            now = time.monotonic()
            rem = self._pace - (now - self._last)
            if rem > 0:
                time.sleep(rem)
            self._last = time.monotonic()


def _http_get(url: str, pacer: _Pacer, retries: int = 7) -> bytes:
    last_err: Exception | None = None
    for att in range(1, retries + 1):
        pacer.wait()
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=35, context=CTX) as resp:
                data = resp.read()
            if len(data) < 2000 or data[:2] != b"\xff\xd8":
                raise RuntimeError(f"Non-JPEG payload ({len(data)} bytes)")
            return data
        except urllib.error.HTTPError as e:
            if e.code in (400, 404, 410):
                raise
            last_err = e
            wait_s = min(60.0, 2.0 * (2 ** (att - 1)))
            time.sleep(wait_s)
        except Exception as e:
            last_err = e
            wait_s = min(60.0, 2.0 * (2 ** (att - 1)))
            time.sleep(wait_s)
    raise RuntimeError(f"Failed after {retries} attempts ({url}): {last_err}")


def _acquire_download_lock() -> int:
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(LOCK_FILE), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"pid={os.getpid()} utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n".encode())
        return fd
    except FileExistsError:
        raise RuntimeError(f"Another ORKA downloader holds {LOCK_FILE}! Respect archival rate limits (1 downloader max).")


def _release_download_lock(fd: int) -> None:
    try:
        os.close(fd)
    finally:
        LOCK_FILE.unlink(missing_ok=True)


def _write_status(vols: list[dict[str, Any]], stats: dict[str, dict[str, Any]], t0: float) -> None:
    free_gb = shutil.disk_usage(str(SCANS_ROOT)).free / (1024 ** 3)
    tot_c = max(1, sum(int(v["n_canvases"]) for v in vols))
    done_c = sum(int(stats.get(v["record_id"], {}).get("ok", 0)) for v in vols)
    fail_c = sum(int(stats.get(v["record_id"], {}).get("fail", 0)) for v in vols)
    done_v = sum(1 for v in vols if stats.get(v["record_id"], {}).get("complete"))
    lines = [
        "# UB Kassel ORKA *Alchemica* — Staged IIIF Pre-Download Status",
        "",
        f"- **Updated:** `{time.strftime('%Y-%m-%d %H:%M:%S')}` · **Elapsed:** `{(time.time() - t0) / 60:.1f}m` · **Free Disk:** `{free_gb:.1f} GiB`",
        f"- **Volumes Complete:** **`{done_v} / {len(vols)}`** · **Canvases Cached:** **`{done_c:,} / {tot_c:,}` ({100.0 * done_c / tot_c:.1f}%)** · **Failed:** `{fail_c}`",
        "",
        "| Record ID | Canvases | Cached | Failed | Status | Title |",
        "|---|---:|---:|---:|---|---|",
    ]
    for v in vols:
        st = stats.get(v["record_id"]) or {}
        flag = "**DONE**" if st.get("complete") else ("downloading" if st.get("ok", 0) > 0 else "pending")
        lines.append(f"| `{v['record_id']}` | {v['n_canvases']} | {st.get('ok', 0)} | {st.get('fail', 0)} | {flag} | {v['title'][:72]} |")
    STATUS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Polite staged IIIF pre-downloader for UB Kassel Alchemica")
    ap.add_argument("--wave1", action="store_true", help="Download Wave 1 8-volume sanity batch (~2,319 pp)")
    ap.add_argument("--all", action="store_true", help="Download all 190 volumes (52,540 pp)")
    ap.add_argument("--records", nargs="*", help="Specific ORKA record_ids to download")
    ap.add_argument("--workers", type=int, default=2, help="Max concurrent IIIF requests (<=2)")
    ap.add_argument("--pace", type=float, default=0.22, help="Global polite sleep between requests (sec)")
    ap.add_argument("--width", type=int, default=1600, help="Target IIIF width in pixels")
    ap.add_argument("--min-free-gb", type=float, default=80.0, help="Disk space safety floor (GiB)")
    args = ap.parse_args()

    cat = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
    by_id = {v["record_id"]: v for v in cat["volumes"]}

    if args.records:
        selected = [by_id[r] for r in args.records if r in by_id]
    elif args.wave1:
        selected = [by_id[r] for r in WAVE1_RECORD_IDS if r in by_id]
    elif args.all:
        # Put Wave 1 first, then remaining volumes ordered smallest-to-largest for smooth progress
        w1 = set(WAVE1_RECORD_IDS)
        rest = sorted([v for v in cat["volumes"] if v["record_id"] not in w1], key=lambda x: x["n_canvases"])
        selected = [by_id[r] for r in WAVE1_RECORD_IDS if r in by_id] + rest
    else:
        ap.error("Specify one of --wave1, --all, or --records <id...>")

    SCANS_ROOT.mkdir(parents=True, exist_ok=True)
    lock_fd = _acquire_download_lock()
    pacer = _Pacer(args.pace)
    t0 = time.time()
    stats: dict[str, dict[str, Any]] = {}

    try:
        for v_idx, vol in enumerate(selected, 1):
            rec_id = vol["record_id"]
            free_gb = shutil.disk_usage(str(SCANS_ROOT)).free / (1024 ** 3)
            if free_gb < args.min_free_gb:
                print(f"[DISK GUARD] Free space {free_gb:.1f} GiB < {args.min_free_gb:.1f} GiB — stopping safely.", flush=True)
                break

            vol_dir = SCANS_ROOT / rec_id
            img_dir = vol_dir / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            done_fp = vol_dir / "DOWNLOAD_DONE.json"

            mf = json.loads((MANIFEST_DIR / f"{rec_id}.json").read_text(encoding="utf-8"))
            pages = _parse_manifest_pages(rec_id, mf, args.width)
            (vol_dir / "pages_meta.json").write_text(json.dumps(pages, indent=2, ensure_ascii=False), encoding="utf-8")

            if done_fp.exists():
                d = json.loads(done_fp.read_text(encoding="utf-8"))
                stats[rec_id] = {"ok": d.get("ok", len(pages)), "fail": d.get("fail", 0), "complete": True}
                print(f"[{v_idx:3d}/{len(selected)}] [SKIP DONE] {rec_id} ({len(pages)} pp)", flush=True)
                continue

            print(f"[{v_idx:3d}/{len(selected)}] Downloading {rec_id} ({len(pages)} pp) — {vol['title'][:70]}", flush=True)
            ok = 0
            fail = 0
            failed_idxs: list[int] = []

            def _dl_page(p: dict[str, Any]) -> tuple[int, bool]:
                idx = p["canvas_idx"]
                dst = img_dir / f"p{idx:04d}.jpg"
                if dst.exists() and dst.stat().st_size >= 2048:
                    return idx, True
                try:
                    data = _http_get(p["image_url"], pacer)
                    tmp = dst.with_suffix(".jpg.tmp")
                    tmp.write_bytes(data)
                    tmp.replace(dst)
                    return idx, True
                except Exception:
                    return idx, False

            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(2, args.workers))) as ex:
                for idx, success in ex.map(_dl_page, pages):
                    if success:
                        ok += 1
                    else:
                        fail += 1
                        failed_idxs.append(idx)

            fail_rate = fail / max(1, len(pages))
            complete = fail_rate <= 0.05
            stats[rec_id] = {"ok": ok, "fail": fail, "complete": complete}
            if complete:
                done_fp.write_text(
                    json.dumps(
                        {
                            "record_id": rec_id,
                            "title": vol["title"],
                            "n_canvases": len(pages),
                            "ok": ok,
                            "fail": fail,
                            "failed_idxs": failed_idxs,
                            "width": args.width,
                            "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            else:
                print(f"  [WARN] {rec_id} exceeded 5% failure threshold ({fail}/{len(pages)}) — will retry on resume.", flush=True)
            _write_status(selected, stats, t0)
    finally:
        _release_download_lock(lock_fd)

    print(f"\n[DONE] Download run finished in {(time.time() - t0) / 60:.1f}m. Status: {STATUS_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
