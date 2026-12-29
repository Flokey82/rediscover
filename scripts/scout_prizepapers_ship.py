#!/usr/bin/env python3
"""Scout rich, complete captured ship dossiers on portal.prizepapers.de grouped by HCA capture bundle."""
from __future__ import annotations

import json
import ssl
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

CTX = ssl.create_default_context()
UA = {"User-Agent": "RediscoverResearch/1.0 (historical-ocr-ship-scout)"}


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30, context=CTX) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    bm = json.loads(Path("data/eval/prizepapers_qc/bundle_manifest.json").read_text(encoding="utf-8"))
    by_bundle: dict[str, list[dict]] = defaultdict(list)
    for it in bm:
        ref = str(it.get("ref_number") or "").strip()
        parts = ref.split("/")
        bkey = "/".join(parts[:3]) if len(parts) >= 3 else ref
        if bkey:
            by_bundle[bkey].append(it)

    print("=== Complete Captured Ship Dossier Candidates (from Prize Papers Portal) ===")
    candidates = []
    for bkey, seeds in sorted(by_bundle.items()):
        q = urllib.parse.quote(f'PI:prizepapers_document_* AND "{bkey}"')
        try:
            col = _get_json(f"https://portal.prizepapers.de/api/v1/records/list/?query={q}&first=0&rows=100")
            items = col.get("orderedItems") or []
            n_docs = len(items)
        except Exception as e:
            n_docs = -1
        s0 = seeds[0]
        candidates.append((n_docs, bkey, s0["language_bucket"], s0["date"], s0["doc_type"], s0["title"]))
    candidates.sort(key=lambda x: x[0], reverse=True)
    for n_docs, bkey, lang, dt, dtype, title in candidates:
        print(f"  {bkey:18s} | docs={n_docs:3d} | {lang:7s} | {dt[:16]:16s} | {dtype[:18]:18s} | {title[:70]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
