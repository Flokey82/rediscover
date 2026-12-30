#!/usr/bin/env python3
"""Polite, Resume-Safe IIIF Catalog Builder & Bulk Image Downloader for the Vatican Apostolic Library
(DigiVatLib) *Avvisi di Roma / Urbino* (`MSS_Urb.lat.1038` – `1113`, 1554–1648).

Download-ONLY script (does NOT run HTR!) designed to pre-fetch the entire ~75+ volume Italian/Roman
sister archive to the ÖNB *Fuggerzeitungen* cleanly while hardware is being upgraded.

Phase 0 & Phase 1 Playbook Compliance:
  - Discovers all live `MSS_Urb.lat.1038`..`1113` manifests including multi-part volumes (`.pt.A`,
    `.pt.B`, `.pt.1`, `.pt.2`, etc.) from DigiVatLib's index + manifest probe.
  - Strict Vatican server politeness: `max_workers=2` default, `0.20s` per-request pacing, atomic
    `.jpg.tmp -> .jpg` writes, `7x` exponential backoff (`2s..60s`), resume-safe skip of valid JPGs.
  - Disk-space safety guard (`--min-free-gb 80.0` checked before every volume).
  - Strictly local research cache (`cache_only_no_image_redistribution: true` — zero raw image
    redistribution in any public release unless explicitly verified PDM/CC0).
  - Writes `catalog_avvisi_urblat.json`, per-volume `manifest.json`, and live `DOWNLOAD_STATUS.md`.

Usage:
  .venv\\Scripts\\python.exe scripts/fetch_vatican_avvisi_corpus.py --discover-only
  .venv\\Scripts\\python.exe scripts/fetch_vatican_avvisi_corpus.py --workers 2 --width 1600
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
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
OUT_ROOT = ROOT / "data/corpora_htr/vatican_avvisi_urblat"
CATALOG_FP = OUT_ROOT / "catalog_avvisi_urblat.json"
STATUS_MD = OUT_ROOT / "DOWNLOAD_STATUS.md"

CTX = ssl.create_default_context()
UA = {"User-Agent": "RediscoverResearch/1.0 (historical-ocr-avvisi; polite-iiif-client)"}

SUBPART_PROBES = (".pt.A", ".pt.B", ".pt.C", ".pt.1", ".pt.2", ".pt.3", ".pt.I", ".pt.II")


def _http_get(url: str, *, timeout: int = 30, retries: int = 8) -> bytes:
    last_err: Exception | None = None
    for att in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code in (400, 404, 410):
                raise
            last_err = e
            if e.code == 429:
                ra = e.headers.get("Retry-After") if e.headers else None
                wait_s = float(ra) if (ra and ra.replace(".", "", 1).isdigit()) else min(120.0, 20.0 * att)
                print(f"    [429 BACKOFF] Cooling down {wait_s:.0f}s (attempt {att}/{retries})...", flush=True)
            else:
                wait_s = min(60.0, 2.0 * (2 ** (att - 1)))
            time.sleep(wait_s)
        except Exception as e:
            last_err = e
            wait_s = min(60.0, 2.0 * (2 ** (att - 1)))
            time.sleep(wait_s)
    assert last_err is not None
    raise last_err


def _fetch_manifest(shelf_id: str) -> dict[str, Any] | None:
    local_mf = OUT_ROOT / shelf_id / "manifest.json"
    if local_mf.exists() and local_mf.stat().st_size > 200:
        try:
            return json.loads(local_mf.read_text(encoding="utf-8"))
        except Exception:
            pass
    url = f"https://digi.vatlib.it/iiif/{shelf_id}/manifest.json"
    try:
        raw = _http_get(url, timeout=25, retries=6)
        return json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code in (400, 404, 410):
            return None
        raise


def _extract_canvases(mf: dict[str, Any]) -> list[dict[str, Any]]:
    seqs = mf.get("sequences") or []
    raw_canvases = (seqs[0].get("canvases") or []) if seqs else (mf.get("items") or [])
    out: list[dict[str, Any]] = []
    for idx, c in enumerate(raw_canvases):
        label = str(c.get("label") or f"{idx + 1}")
        cid = str(c.get("@id") or c.get("id") or "")
        svc = ""
        res_id = ""
        imgs = c.get("images") or []
        if imgs:
            res = imgs[0].get("resource") or {}
            res_id = str(res.get("@id") or "")
            sv = res.get("service")
            if isinstance(sv, list) and sv:
                sv = sv[0]
            if isinstance(sv, dict):
                svc = str(sv.get("@id") or sv.get("id") or "")
        out.append({
            "canvas_idx": idx,
            "canvas_label": label,
            "canvas_id": cid,
            "service_id": svc,
            "resource_id": res_id,
            "width": int(c.get("width") or 0),
            "height": int(c.get("height") or 0),
        })
    return out


def discover_avvisi_catalog(start_num: int = 1038, end_num: int = 1113, force: bool = False) -> dict[str, Any]:
    """Discover every live DigiVatLib Urb.lat.{start..end} manifest (including multi-part shelfmarks)."""
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if CATALOG_FP.exists() and not force:
        cat = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
        if cat.get("volumes") and cat.get("start_num") == start_num and cat.get("end_num") == end_num:
            print(f"[CATALOG] Loaded cached catalog: {len(cat['volumes'])} volumes, {cat['total_canvases']:,} canvases", flush=True)
            return cat

    # Step 1: Try scraping DigiVatLib's Urb.lat HTML directory first to catch any unusual suffixes
    scraped_ids: dict[int, list[str]] = {}
    try:
        print("[DISCOVER] Querying https://digi.vatlib.it/mss/Urb.lat index...", flush=True)
        html = _http_get("https://digi.vatlib.it/mss/Urb.lat", timeout=35, retries=3).decode("utf-8", errors="ignore")
        for m in re.finditer(r"MSS_Urb\.lat\.(\d+)(?:\.[A-Za-z0-9._-]+)?", html):
            num = int(m.group(1))
            if start_num <= num <= end_num:
                full = m.group(0).rstrip(".,;:/\"'")
                scraped_ids.setdefault(num, [])
                if full not in scraped_ids[num]:
                    scraped_ids[num].append(full)
        print(f"[DISCOVER] Directory index found {sum(len(v) for v in scraped_ids.values())} candidate IDs across {len(scraped_ids)} numbers", flush=True)
    except Exception as e:
        print(f"[DISCOVER] Directory index skipped ({e}); falling back to direct manifest probing", flush=True)

    volumes: list[dict[str, Any]] = []
    missing_nums: list[int] = []

    for num in range(start_num, end_num + 1):
        cands = list(scraped_ids.get(num) or [])
        if not cands:
            if scraped_ids:
                # Official DigiVatLib Urb.lat index already lists all digitized shelfmarks;
                # skip blind 404 probing so we never trip DigiVatLib's per-minute 429 limit!
                missing_nums.append(num)
                continue
            cands = [f"MSS_Urb.lat.{num}"]
        found_for_num: list[str] = []

        for sid in cands:
            local_mf = OUT_ROOT / sid / "manifest.json"
            if not local_mf.exists():
                time.sleep(0.75)
            mf = _fetch_manifest(sid)
            if mf is not None:
                found_for_num.append(sid)
                canvases = _extract_canvases(mf)
                vdir = OUT_ROOT / sid
                vdir.mkdir(parents=True, exist_ok=True)
                (vdir / "manifest.json").write_text(json.dumps(mf, ensure_ascii=False), encoding="utf-8")
                meta_map = {}
                for m in (mf.get("metadata") or []):
                    if isinstance(m, dict) and m.get("label"):
                        meta_map[str(m["label"])] = m.get("value")
                volumes.append({
                    "shelf_id": sid,
                    "base_num": num,
                    "label": str(mf.get("label") or sid),
                    "manifest_url": f"https://digi.vatlib.it/iiif/{sid}/manifest.json",
                    "viewer_url": f"https://digi.vatlib.it/view/{sid}",
                    "attribution": str(mf.get("attribution") or "Biblioteca Apostolica Vaticana (DigiVatLib)"),
                    "license": str(mf.get("license") or mf.get("rights") or "BAV-DigiVatLib-Institutional"),
                    "cache_only_no_image_redistribution": True,
                    "metadata": meta_map,
                    "canvas_count": len(canvases),
                })
                print(f"  [FOUND] {sid:26s} | {len(canvases):4d} canvases", flush=True)

        # If base number 404'd and wasn't in directory scrape, probe standard sub-part suffixes (.pt.A/.pt.B/.pt.1/.pt.2)
        if not found_for_num:
            for suf in SUBPART_PROBES:
                sid = f"MSS_Urb.lat.{num}{suf}"
                time.sleep(0.10)
                mf = _fetch_manifest(sid)
                if mf is not None:
                    found_for_num.append(sid)
                    canvases = _extract_canvases(mf)
                    vdir = OUT_ROOT / sid
                    vdir.mkdir(parents=True, exist_ok=True)
                    (vdir / "manifest.json").write_text(json.dumps(mf, ensure_ascii=False), encoding="utf-8")
                    meta_map = {}
                    for m in (mf.get("metadata") or []):
                        if isinstance(m, dict) and m.get("label"):
                            meta_map[str(m["label"])] = m.get("value")
                    volumes.append({
                        "shelf_id": sid,
                        "base_num": num,
                        "label": str(mf.get("label") or sid),
                        "manifest_url": f"https://digi.vatlib.it/iiif/{sid}/manifest.json",
                        "viewer_url": f"https://digi.vatlib.it/view/{sid}",
                        "attribution": str(mf.get("attribution") or "Biblioteca Apostolica Vaticana (DigiVatLib)"),
                        "license": str(mf.get("license") or mf.get("rights") or "BAV-DigiVatLib-Institutional"),
                        "cache_only_no_image_redistribution": True,
                        "metadata": meta_map,
                        "canvas_count": len(canvases),
                    })
                    print(f"  [FOUND] {sid:26s} | {len(canvases):4d} canvases", flush=True)

        if not found_for_num:
            missing_nums.append(num)
            print(f"  [NONE]  MSS_Urb.lat.{num} (not digitized / 404)", flush=True)

    cat = {
        "series": "Vatican Apostolic Library (DigiVatLib) — Avvisi di Roma / Urbino (MSS_Urb.lat.1038–1113)",
        "start_num": start_num,
        "end_num": end_num,
        "discovered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cache_only_no_image_redistribution": True,
        "total_volumes": len(volumes),
        "total_canvases": sum(v["canvas_count"] for v in volumes),
        "missing_base_numbers": missing_nums,
        "volumes": volumes,
    }
    CATALOG_FP.write_text(json.dumps(cat, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[CATALOG SAVED] {len(volumes)} live volumes · {cat['total_canvases']:,} total canvases "
        f"(missing/undigitized: {len(missing_nums)}) -> {CATALOG_FP}",
        flush=True,
    )
    return cat


def _write_status(cat: dict[str, Any], stats_by_vol: dict[str, dict[str, Any]], t_start: float) -> None:
    tot_c = max(1, int(cat.get("total_canvases") or 1))
    done_c = sum(int(s.get("ok", 0)) for s in stats_by_vol.values())
    fail_c = sum(int(s.get("fail", 0)) for s in stats_by_vol.values())
    done_v = sum(1 for v in cat["volumes"] if stats_by_vol.get(v["shelf_id"], {}).get("complete"))
    free_gb = shutil.disk_usage(str(OUT_ROOT)).free / (1024 ** 3)
    el_m = (time.time() - t_start) / 60.0

    lines = [
        "# Vatican *Avvisi di Roma / Urbino* (`Urb.lat.1038–1113`) — Pre-Download Status",
        "",
        f"- **Updated:** `{time.strftime('%Y-%m-%d %H:%M:%S')}` · **Elapsed:** `{el_m:.1f}m` · **Free Disk:** `{free_gb:.1f} GB`",
        f"- **Volumes Complete:** **`{done_v} / {len(cat['volumes'])}`** · **Canvases Cached:** **`{done_c:,} / {tot_c:,}` ({100.0 * done_c / tot_c:.1f}%)** · **Failures:** `{fail_c}`",
        "- **HTR Status:** *Download-only pre-fetch (HTR intentionally NOT started yet!)*",
        "",
        "| Volume | Canvases | Cached | Failed | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for v in cat["volumes"]:
        sid = v["shelf_id"]
        st = stats_by_vol.get(sid) or {}
        lines.append(
            f"| `{sid}` | {v['canvas_count']:,} | {st.get('ok', 0):,} | {st.get('fail', 0)} | "
            f"{'**DONE**' if st.get('complete') else ('downloading' if st.get('ok', 0) > 0 else 'pending')} |"
        )
    STATUS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def download_volume(
    vol: dict[str, Any],
    *,
    width: int = 1600,
    workers: int = 2,
    pace_s: float = 0.20,
    min_free_gb: float = 80.0,
) -> dict[str, Any]:
    sid = vol["shelf_id"]
    free_gb = shutil.disk_usage(str(OUT_ROOT)).free / (1024 ** 3)
    if free_gb < min_free_gb:
        raise RuntimeError(f"Disk space guard tripped ({free_gb:.1f} GB < {min_free_gb:.1f} GB) before {sid}!")

    vdir = OUT_ROOT / sid
    img_dir = vdir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    mf_path = vdir / "manifest.json"
    if not mf_path.exists():
        mf = _fetch_manifest(sid)
        if mf is None:
            return {"ok": 0, "fail": vol["canvas_count"], "complete": False}
        mf_path.write_text(json.dumps(mf, ensure_ascii=False), encoding="utf-8")
    else:
        mf = json.loads(mf_path.read_text(encoding="utf-8"))

    canvases = _extract_canvases(mf)
    pace_lock = threading.Lock()
    last_req = [0.0]

    def _get_one(c: dict[str, Any]) -> tuple[int, bool, str]:
        idx = c["canvas_idx"]
        dst = img_dir / f"p{idx:04d}.jpg"
        if dst.exists() and dst.stat().st_size > 2048:
            return idx, True, "cached"

        svc = c["service_id"].rstrip("/")
        if svc:
            urls = [
                f"{svc}/full/{width},/0/default.jpg",
                f"{svc}/full/full/0/default.jpg",
            ]
        elif c["resource_id"]:
            urls = [c["resource_id"]]
        else:
            return idx, False, "no_url"

        for u in urls:
            # Polite global pacing across worker threads
            with pace_lock:
                now = time.monotonic()
                wait = pace_s - (now - last_req[0])
                if wait > 0:
                    time.sleep(wait)
                last_req[0] = time.monotonic()
            try:
                blob = _http_get(u, timeout=35, retries=6)
                if len(blob) > 2048 and blob[:2] == b"\xff\xd8":
                    tmp = dst.with_suffix(".jpg.tmp")
                    tmp.write_bytes(blob)
                    tmp.replace(dst)
                    return idx, True, "downloaded"
            except Exception:
                continue
        return idx, False, "failed"

    ok = 0
    fail = 0
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for done_i, (idx, is_ok, tag) in enumerate(ex.map(_get_one, canvases), 1):
            if is_ok:
                ok += 1
            else:
                fail += 1
            if done_i % 100 == 0 or done_i == len(canvases):
                rate = done_i / max(1e-3, (time.time() - t0) / 60.0)
                print(f"  [DL {sid}] {done_i:4d}/{len(canvases):4d} | ok={ok} fail={fail} | {rate:.0f} pp/min", flush=True)

    complete = (fail == 0) or (fail / float(max(1, len(canvases))) <= 0.02)
    (vdir / "DOWNLOAD_DONE.json").write_text(
        json.dumps({"shelf_id": sid, "total": len(canvases), "ok": ok, "fail": fail, "width": width, "complete": complete}, indent=2),
        encoding="utf-8",
    )
    return {"ok": ok, "fail": fail, "complete": complete}


def main() -> int:
    ap = argparse.ArgumentParser(description="Polite IIIF pre-downloader for Vatican Avvisi (MSS_Urb.lat.1038–1113)")
    ap.add_argument("--start", type=int, default=1038)
    ap.add_argument("--end", type=int, default=1113)
    ap.add_argument("--discover-only", action="store_true")
    ap.add_argument("--force-discover", action="store_true")
    ap.add_argument("--width", type=int, default=1600, help="IIIF image width in px (default: 1600)")
    ap.add_argument("--workers", type=int, default=2, help="Polite concurrent workers (default: 2)")
    ap.add_argument("--pace", type=float, default=0.55, help="Minimum seconds between HTTP requests (default: 0.55)")
    ap.add_argument("--min-free-gb", type=float, default=80.0)
    args = ap.parse_args()

    t_all = time.time()
    cat = discover_avvisi_catalog(args.start, args.end, force=args.force_discover)
    if args.discover_only:
        return 0

    stats: dict[str, dict[str, Any]] = {}
    # Pre-seed stats from already-cached volumes on disk for instant resume
    for v in cat["volumes"]:
        sid = v["shelf_id"]
        done_fp = OUT_ROOT / sid / "DOWNLOAD_DONE.json"
        if done_fp.exists():
            try:
                stats[sid] = json.loads(done_fp.read_text(encoding="utf-8"))
            except Exception:
                pass
    _write_status(cat, stats, t_all)

    for i, v in enumerate(cat["volumes"], 1):
        sid = v["shelf_id"]
        if stats.get(sid, {}).get("complete"):
            print(f"[SKIP {i:2d}/{len(cat['volumes'])}] {sid} already complete ({stats[sid]['ok']:,} pp)", flush=True)
            continue
        print(f"\n[VOL {i:2d}/{len(cat['volumes'])}] Downloading {sid} ({v['canvas_count']:,} pp @ {args.width}px)...", flush=True)
        stats[sid] = download_volume(
            v,
            width=args.width,
            workers=args.workers,
            pace_s=args.pace,
            min_free_gb=args.min_free_gb,
        )
        _write_status(cat, stats, t_all)

    tot_ok = sum(int(s.get("ok", 0)) for s in stats.values())
    tot_fail = sum(int(s.get("fail", 0)) for s in stats.values())
    print(f"\n=== VATICAN AVVISI PRE-DOWNLOAD COMPLETE in {(time.time() - t_all)/60:.1f}m ===", flush=True)
    print(f"  Volumes: {len(cat['volumes'])} | Cached: {tot_ok:,}/{cat['total_canvases']:,} | Failures: {tot_fail}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
