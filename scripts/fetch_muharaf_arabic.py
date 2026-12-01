"""Resumable downloader, extractor, and PAGE-XML auditor for Muharaf Standardized PAGE-XML (Zenodo 21453896)."""

from __future__ import annotations

import json
import tarfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

MUHARAF_URL = "https://zenodo.org/api/records/21453896/files/public_data_files_corrected.tar.bz2/content"
OUT_DIR = Path("data/ft_arabic_muharaf")
ARCHIVE_PATH = OUT_DIR / "public_data_files_corrected.tar.bz2"
EXTRACT_DIR = OUT_DIR / "extracted"


def download_resumable(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    t0 = time.perf_counter()
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)) as client:
        with client.stream("GET", url, headers=headers) as resp:
            if resp.status_code == 416:
                print(f"Already fully downloaded: {dest} ({existing/1e6:.1f} MB)", flush=True)
                return
            resp.raise_for_status()
            mode = "ab" if resp.status_code == 206 else "wb"
            if mode == "wb":
                existing = 0
            total = int(resp.headers.get("content-length", "0")) + existing
            done = existing
            last_log = 0.0
            with dest.open(mode) as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    done += len(chunk)
                    now = time.perf_counter()
                    if now - last_log >= 15.0 or (total and done >= total):
                        pct = (100.0 * done / total) if total else 0.0
                        mb_s = (done - existing) / max(0.1, now - t0) / 1e6
                        print(f"  [Muharaf DL] {done/1e6:.1f} / {total/1e6:.1f} MB ({pct:.1f}%) @ {mb_s:.2f} MB/s", flush=True)
                        last_log = now


def extract_and_audit() -> dict:
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    marker = EXTRACT_DIR / ".extracted_ok"
    if not marker.exists():
        print(f"Extracting {ARCHIVE_PATH} -> {EXTRACT_DIR} ...", flush=True)
        t0 = time.perf_counter()
        with tarfile.open(ARCHIVE_PATH, "r:bz2") as tf:
            tf.extractall(EXTRACT_DIR)
        marker.write_text("ok", encoding="utf-8")
        print(f"Extracted in {time.perf_counter()-t0:.1f}s", flush=True)

    xmls = sorted(EXTRACT_DIR.rglob("*.xml"))
    imgs = {p.stem: p for p in EXTRACT_DIR.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}}
    paired = 0
    total_lines = 0
    nonempty_lines = 0
    paired_manifest = []
    for xp in xmls:
        try:
            root = ET.parse(xp).getroot()
        except Exception:
            continue
        ns = ""
        if root.tag.startswith("{"):
            ns = root.tag.split("}")[0] + "}"
        page_el = root.find(f".//{ns}Page")
        img_fn = page_el.attrib.get("imageFilename", "") if page_el is not None else ""
        img_p = (xp.parent / img_fn) if img_fn and (xp.parent / img_fn).exists() else imgs.get(xp.stem)
        if not img_p or not img_p.exists():
            continue
        lines = root.findall(f".//{ns}TextLine")
        n_nonempty = 0
        for tl in lines:
            u = tl.find(f".//{ns}TextEquiv/{ns}Unicode")
            if u is not None and (u.text or "").strip():
                n_nonempty += 1
        if n_nonempty == 0:
            continue
        paired += 1
        total_lines += len(lines)
        nonempty_lines += n_nonempty
        paired_manifest.append({"xml": str(xp), "image": str(img_p), "lines": len(lines), "nonempty": n_nonempty})

    summary = {
        "total_xmls": len(xmls),
        "total_images": len(imgs),
        "paired_pages": paired,
        "total_lines": total_lines,
        "nonempty_lines": nonempty_lines,
    }
    (OUT_DIR / "muharaf_manifest.json").write_text(
        json.dumps({"summary": summary, "pages": paired_manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Muharaf Audit Summary: {json.dumps(summary)}", flush=True)
    return summary


if __name__ == "__main__":
    print("=== Fetching Muharaf Standardized PAGE-XML (Zenodo 21453896) ===", flush=True)
    download_resumable(MUHARAF_URL, ARCHIVE_PATH)
    extract_and_audit()
