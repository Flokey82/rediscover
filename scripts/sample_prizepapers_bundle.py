#!/usr/bin/env python3
"""Politely sample a diverse multi-language Prize Papers bundle (1652-1815) from portal.prizepapers.de.

Uses Goobi Viewer REST API (`/api/v1/index/query/` + IIIF `/api/v1/records/{pi}/manifest/`) cleanly
via pure Python urllib. Strictly local research/evaluation cache under `data/eval/prizepapers_qc/`
(respecting TNA image terms: zero raw image redistribution!).
"""
from __future__ import annotations

import json
import ssl
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data/eval/prizepapers_qc"
IMG_DIR = OUT_DIR / "samples"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)

CTX = ssl.create_default_context()
UA = {"User-Agent": "RediscoverResearch/1.0 (historical-ocr-benchmark; polite-sampler)"}


def _get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
        return r.read()


def _meta_dict(mf: dict) -> dict[str, str]:
    out = {}
    for m in mf.get("metadata") or []:
        k = str(m.get("label") or "").strip()
        v = m.get("value")
        if isinstance(v, list):
            v = "; ".join(str(x) for x in v)
        out[k] = str(v or "").strip()
    return out


def main() -> int:
    t0 = time.time()
    target_per_lang = {"German": 4, "Dutch": 4, "French": 4, "English": 4, "Spanish": 2}
    picked: list[dict] = []
    lang_counts: Counter[str] = Counter()
    seen_ids: set[str] = set()

    # Walk /api/v1/records/list/ with explicit query filters per language (Goobi Solr syntax)
    for lang_name, want_n in target_per_lang.items():
        # Filter directly to digitized prizepapers_document_* items mentioning the language
        q = urllib.parse.quote(f"PI:prizepapers_document_* AND {lang_name}")
        for first in (0, 30, 60):
            if lang_counts[lang_name] >= want_n:
                break
            url = f"https://portal.prizepapers.de/api/v1/records/list/?query={q}&first={first}&rows=30"
            try:
                col = json.loads(_get(url).decode("utf-8"))
            except Exception as e:
                print(f"[WARN] {lang_name} first={first} failed: {e}", flush=True)
                break
            items = col.get("orderedItems") or []
            if not items:
                break

            for it in items:
                if lang_counts[lang_name] >= want_n:
                    break
                mf_url = str(it.get("@id") or "")
                if "prizepapers_document_" not in mf_url or mf_url in seen_ids:
                    continue
                seen_ids.add(mf_url)
                try:
                    mf = json.loads(_get(mf_url).decode("utf-8"))
                    time.sleep(0.25)
                except Exception:
                    continue
                meta = _meta_dict(mf)
                lang_raw = meta.get("Language(s)", "")
                if lang_name.lower() not in lang_raw.lower():
                    continue

                seqs = mf.get("sequences") or []
                canvases = seqs[0].get("canvases", []) if seqs else []
                if not canvases:
                    continue

                # Prefer page 2 if multi-page (avoids outer folded envelope cover!), else page 1
                cidx = 1 if len(canvases) >= 2 else 0
                c = canvases[cidx]
                imgs = c.get("images") or []
                res = imgs[0].get("resource") or {} if imgs else {}
                svc = res.get("service") or {}
                svc_id = svc.get("@id") or svc.get("id") or ""
                img_url = f"{svc_id.rstrip('/')}/full/1600,/0/default.jpg" if svc_id else str(res.get("@id") or "")
                if not img_url:
                    continue

                rec_id = mf_url.rstrip("/").split("/")[-2]
                short_id = rec_id.replace("prizepapers_document_", "")[:10]
                out_img = IMG_DIR / f"pp_{lang_name.lower()[:3]}_{short_id}_p{cidx+1:02d}.jpg"
                try:
                    data = _get(img_url, timeout=40)
                    if len(data) < 15_000:
                        continue
                    out_img.write_bytes(data)
                    time.sleep(0.35)
                except Exception as e:
                    print(f"  [WARN] img failed {out_img.name}: {e}", flush=True)
                    continue

                lang_counts[lang_name] += 1
                rec = {
                    "id": out_img.stem,
                    "record_id": rec_id,
                    "language_bucket": lang_name,
                    "languages_raw": lang_raw,
                    "doc_type": meta.get("Document type(s)", ""),
                    "date": meta.get("Date", ""),
                    "ref_number": meta.get("Reference number", ""),
                    "title": str(mf.get("label") or meta.get("Name") or "")[:120],
                    "persistent_id": meta.get("Persistent identifier", ""),
                    "manifest_url": mf_url,
                    "n_canvases": len(canvases),
                    "sampled_page": cidx + 1,
                    "image_path": str(out_img),
                    "license": str(mf.get("license") or ""),
                }
                picked.append(rec)
                print(
                    f"  [{len(picked):2d}] {lang_name:7s} | {rec['date'][:16]:16s} | {rec['doc_type'][:22]:22s} | {rec['title'][:48]} ({len(data)//1024} KB)",
                    flush=True,
                )

    (OUT_DIR / "bundle_manifest.json").write_text(json.dumps(picked, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {time.time()-t0:.1f}s: sampled {len(picked)} Prize Papers docs ({dict(lang_counts)}) -> {OUT_DIR / 'bundle_manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
