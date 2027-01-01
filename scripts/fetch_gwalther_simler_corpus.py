#!/usr/bin/env python3
"""Polite, Resume-Safe IIIF Bulk Image Pre-Downloader for the Rediscover
Rudolf Gwalther Correspondence & ZB Zürich Reformation Archive (`e-manuscripta.ch`, 100% PDM 1.0).

Download-ONLY script (0% GPU — safe to run concurrently while other GPU jobs finish!).

Phase 1 Playbook Compliance:
  - Strict `e-manuscripta.ch` politeness: `--workers 2`, `--pace 0.65` (global thread-safe pacing
    between HTTP requests), `8x` exponential backoff on 429/5xx, atomic `.jpg.tmp -> .jpg` writes.
  - Resume-safe: skips valid cached JPGs (`> 2048` bytes) and completed volumes (`DOWNLOAD_DONE.json`).
  - Disk-space safety guard (`--min-free-gb 80.0` verified before every volume).
  - Caches per-volume `manifest.json` + `images/p0000.jpg ...` and live `DOWNLOAD_STATUS.md`.
  - Respects prioritized tiers in `data/corpora_htr/gwalther_simler_zurich/catalog_gwalther_simler.json`.

Usage:
  .venv\\Scripts\\python.exe scripts/fetch_gwalther_simler_corpus.py --workers 2 --pace 0.65 --width 1600
  .venv\\Scripts\\python.exe scripts/fetch_gwalther_simler_corpus.py --max-tier 2 --workers 2
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import ssl
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "data/corpora_htr/gwalther_simler_zurich"
CATALOG_FP = OUT_ROOT / "catalog_gwalther_simler.json"
STATUS_MD = OUT_ROOT / "DOWNLOAD_STATUS.md"

CTX = ssl.create_default_context()
UA = {"User-Agent": "RediscoverResearch/1.0 (historical-ocr-gwalther-zbz; polite-iiif-client)"}


def _http_get(url: str, *, timeout: int = 35, retries: int = 8) -> bytes:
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


def _write_status(vols: list[dict[str, Any]], stats_by_vol: dict[str, dict[str, Any]], t_start: float) -> None:
    tot_c = max(1, sum(int(v.get("canvas_count") or 0) for v in vols))
    done_c = sum(int(stats_by_vol.get(v["volume_id"], {}).get("ok", 0)) for v in vols)
    fail_c = sum(int(stats_by_vol.get(v["volume_id"], {}).get("fail", 0)) for v in vols)
    done_v = sum(1 for v in vols if stats_by_vol.get(v["volume_id"], {}).get("complete"))
    free_gb = shutil.disk_usage(str(OUT_ROOT)).free / (1024 ** 3)
    el_m = (time.time() - t_start) / 60.0

    lines = [
        "# Rudolf Gwalther & ZB Zürich Reformation Archive (`e-manuscripta.ch`) — Pre-Download Status",
        "",
        f"- **Updated:** `{time.strftime('%Y-%m-%d %H:%M:%S')}` · **Elapsed:** `{el_m:.1f}m` · **Free Disk:** `{free_gb:.1f} GiB`",
        f"- **Volumes Complete:** **`{done_v} / {len(vols)}`** · **Canvases Cached:** **`{done_c:,} / {tot_c:,}` ({100.0 * done_c / tot_c:.1f}%)** · **Failures:** `{fail_c}`",
        "- **Rights:** `100% PDM 1.0` (verified per volume via `e-manuscripta.ch` OAI-PMH)",
        "",
        "| Tier | Shelfmark | Volume ID | Canvases | Cached | Failed | Status |",
        "|---:|---|---|---:|---:|---:|---|",
    ]
    for v in vols:
        vid = v["volume_id"]
        st = stats_by_vol.get(vid) or {}
        status = "**DONE**" if st.get("complete") else ("downloading" if st.get("ok", 0) > 0 else "pending")
        lines.append(
            f"| T{v['priority_tier']} | `{v['shelfmark']}` | `{vid}` | {v['canvas_count']:,} | "
            f"{st.get('ok', 0):,} | {st.get('fail', 0)} | {status} |"
        )
    STATUS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def download_volume(
    vol: dict[str, Any],
    *,
    width: int = 1600,
    workers: int = 2,
    pace_s: float = 0.65,
    min_free_gb: float = 80.0,
) -> dict[str, Any]:
    vid = vol["volume_id"]
    free_gb = shutil.disk_usage(str(OUT_ROOT)).free / (1024 ** 3)
    if free_gb < min_free_gb:
        raise RuntimeError(f"Disk space guard tripped ({free_gb:.1f} GiB < {min_free_gb:.1f} GiB) before {vid}!")

    vdir = OUT_ROOT / vid
    img_dir = vdir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    mf_path = vdir / "manifest.json"
    if not mf_path.exists() or mf_path.stat().st_size < 200:
        raw = _http_get(vol["manifest_url"], timeout=30, retries=6)
        mf = json.loads(raw.decode("utf-8"))
        mf_path.write_text(json.dumps(mf, ensure_ascii=False), encoding="utf-8")
        time.sleep(pace_s)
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
        for done_i, (_idx, is_ok, _tag) in enumerate(ex.map(_get_one, canvases), 1):
            if is_ok:
                ok += 1
            else:
                fail += 1
            if done_i % 100 == 0 or done_i == len(canvases):
                rate = done_i / max(1e-3, (time.time() - t0) / 60.0)
                print(
                    f"  [DL {vol['shelfmark']} ({vid})] {done_i:4d}/{len(canvases):4d} | ok={ok} fail={fail} | {rate:.0f} pp/min",
                    flush=True,
                )

    complete = (fail == 0) or (fail / float(max(1, len(canvases))) <= 0.02)
    summary = {
        "volume_id": vid,
        "shelfmark": vol["shelfmark"],
        "vlid": vol["vlid"],
        "doi": vol.get("doi", ""),
        "license": vol.get("license", "PDM 1.0"),
        "total": len(canvases),
        "ok": ok,
        "fail": fail,
        "width": width,
        "complete": complete,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (vdir / "DOWNLOAD_DONE.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Polite IIIF pre-downloader for Gwalther & ZB Zürich Reformation Archive")
    ap.add_argument("--volumes", nargs="*", default=None, help="Specific volume_ids or shelfmarks to fetch")
    ap.add_argument("--max-tier", type=int, default=5, help="Maximum priority tier to fetch (1..5, default: 5)")
    ap.add_argument("--width", type=int, default=1600, help="IIIF image width in px (default: 1600)")
    ap.add_argument("--workers", type=int, default=2, help="Polite concurrent workers (default: 2)")
    ap.add_argument("--pace", type=float, default=0.65, help="Minimum seconds between HTTP requests (default: 0.65)")
    ap.add_argument("--min-free-gb", type=float, default=80.0)
    args = ap.parse_args()

    if not CATALOG_FP.exists():
        raise FileNotFoundError(f"Catalog not found: {CATALOG_FP}")
    cat = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
    vols = [v for v in cat["volumes"] if int(v.get("priority_tier", 9)) <= args.max_tier]
    if args.volumes:
        want = set(args.volumes)
        vols = [v for v in cat["volumes"] if v["volume_id"] in want or v["shelfmark"] in want]

    t_all = time.time()
    stats: dict[str, dict[str, Any]] = {}
    for v in vols:
        vid = v["volume_id"]
        done_fp = OUT_ROOT / vid / "DOWNLOAD_DONE.json"
        if done_fp.exists():
            try:
                stats[vid] = json.loads(done_fp.read_text(encoding="utf-8"))
            except Exception:
                pass
    _write_status(vols, stats, t_all)

    for i, v in enumerate(vols, 1):
        vid = v["volume_id"]
        if stats.get(vid, {}).get("complete"):
            print(f"[SKIP {i:2d}/{len(vols)}] {v['shelfmark']} ({vid}) already complete ({stats[vid]['ok']:,} pp)", flush=True)
            continue
        print(
            f"\n[VOL {i:2d}/{len(vols)}] T{v['priority_tier']} {v['shelfmark']} ({vid}, {v['canvas_count']:,} pp @ {args.width}px)...",
            flush=True,
        )
        stats[vid] = download_volume(
            v,
            width=args.width,
            workers=args.workers,
            pace_s=args.pace,
            min_free_gb=args.min_free_gb,
        )
        _write_status(vols, stats, t_all)

    tot_ok = sum(int(s.get("ok", 0)) for s in stats.values())
    tot_fail = sum(int(s.get("fail", 0)) for s in stats.values())
    tot_all = sum(int(v.get("canvas_count", 0)) for v in vols)
    print(f"\n=== GWALTHER & ZB ZÜRICH PRE-DOWNLOAD COMPLETE in {(time.time() - t_all)/60:.1f}m ===", flush=True)
    print(f"  Volumes: {len(vols)} | Cached: {tot_ok:,}/{tot_all:,} | Failures: {tot_fail}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
