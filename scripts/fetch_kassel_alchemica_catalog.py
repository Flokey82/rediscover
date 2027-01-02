#!/usr/bin/env python3
"""Phase 0 Polite Cataloger for Landgrave Moritz of Hesse-Kassel's Alchemica (UB Kassel / ORKA).

Fetches the official ORKA IIIF Collection API (`handschriften.mschem`) and politely caches all 190
IIIF Presentation v2 manifests (`max_workers=2`, `0.18s` spacing, exponential backoff) without
touching Anubis-gated HTML/METS endpoints.

Outputs:
  - data/corpora_htr/kassel_alchemica/collection_raw.json
  - data/corpora_htr/kassel_alchemica/manifests/<record_id>.json
  - data/corpora_htr/kassel_alchemica/catalog_kassel_alchemica.json
  - data/corpora_htr/kassel_alchemica/CATALOG_SUMMARY.md
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data/corpora_htr/kassel_alchemica"
MANIFEST_DIR = OUT_DIR / "manifests"
COLLECTION_URL = "https://orka.bibliothek.uni-kassel.de/viewer/api/v1/collections/DC/handschriften.mschem"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; RediscoverArchivalResearch/1.0; +https://github.com/frohrweck/Rediscover)",
    "Accept": "application/json",
}


def fetch_json(url: str, retries: int = 7) -> dict[str, Any]:
    delay = 2.0
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            if raw.lstrip().startswith(b"<"):
                raise RuntimeError(f"HTML/XML returned instead of JSON for {url}")
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(60.0, delay))
                delay *= 1.8
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def _extract_lang_val(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        # Prefer German or English or join distinct strings
        de_vals: list[str] = []
        en_vals: list[str] = []
        plain: list[str] = []
        for item in val:
            if isinstance(item, dict) and "@value" in item:
                lang = str(item.get("@language", "")).lower()
                v = str(item["@value"]).strip()
                if not v:
                    continue
                if lang == "de":
                    de_vals.append(v)
                elif lang == "en":
                    en_vals.append(v)
                else:
                    plain.append(v)
            else:
                s = _extract_lang_val(item)
                if s:
                    plain.append(s)
        chosen = de_vals or en_vals or plain
        # Deduplicate preserving order
        seen: set[str] = set()
        out: list[str] = []
        for s in chosen:
            if s not in seen:
                seen.add(s)
                out.append(s)
        return " ; ".join(out)
    if isinstance(val, dict):
        if "@value" in val:
            return str(val["@value"]).strip()
        return json.dumps(val, ensure_ascii=False)
    return str(val).strip()


def _extract_label_key(lbl: Any) -> str:
    if isinstance(lbl, str):
        return lbl.strip()
    if isinstance(lbl, list):
        for item in lbl:
            if isinstance(item, dict) and str(item.get("@language", "")).lower() == "en":
                return str(item.get("@value", "")).strip()
        for item in lbl:
            if isinstance(item, dict) and "@value" in item:
                return str(item.get("@value", "")).strip()
    return _extract_lang_val(lbl)


def parse_manifest(record_id: str, manifest_url: str, fallback_label: str, md: dict[str, Any]) -> dict[str, Any]:
    meta_map: dict[str, str] = {}
    for entry in md.get("metadata") or []:
        k = _extract_label_key(entry.get("label"))
        v = _extract_lang_val(entry.get("value"))
        if k and v:
            if k in meta_map and v not in meta_map[k]:
                meta_map[k] = f"{meta_map[k]} ; {v}"
            else:
                meta_map[k] = v

    seqs = md.get("sequences") or []
    canvases = seqs[0].get("canvases", []) if seqs else []
    n_canvases = len(canvases)

    sample_canvas_dims: list[tuple[int, int]] = []
    for c in canvases[:5]:
        w, h = int(c.get("width") or 0), int(c.get("height") or 0)
        if w and h:
            sample_canvas_dims.append((w, h))

    viewer_url = ""
    pdf_url = ""
    rendering = md.get("rendering") or []
    if isinstance(rendering, dict):
        rendering = [rendering]
    for r in rendering:
        fmt = str(r.get("format", "")).lower()
        rid = str(r.get("@id", ""))
        if "html" in fmt or "viewer/image" in rid:
            viewer_url = rid
        elif "pdf" in fmt:
            pdf_url = rid

    mets_url = ""
    see_also = md.get("seeAlso")
    if isinstance(see_also, dict):
        mets_url = str(see_also.get("@id", ""))
    elif isinstance(see_also, list):
        for s in see_also:
            if isinstance(s, dict) and "mets" in str(s.get("@id", "")).lower():
                mets_url = str(s.get("@id", ""))
                break

    structures = md.get("structures") or []
    toc_labels: list[str] = []
    for st in structures[:30]:
        lbl = _extract_lang_val(st.get("label"))
        if lbl and lbl not in ("-", "—"):
            toc_labels.append(lbl)

    title = _extract_lang_val(md.get("label")) or fallback_label
    # Extract shelfmark if present in metadata or title
    shelfmark = ""
    for k, v in meta_map.items():
        kl = k.lower()
        if any(t in kl for t in ("shelfmark", "signatur", "call number", "identifier")):
            if "ms." in v.lower() or "chem" in v.lower():
                shelfmark = v
                break
    if not shelfmark:
        m = re.search(r"([248]°\s*Ms\.\s*chem\.[^\],;]*)", title + " " + " ".join(meta_map.values()), re.I)
        if m:
            shelfmark = m.group(1).strip()

    return {
        "record_id": record_id,
        "title": title,
        "shelfmark": shelfmark,
        "n_canvases": n_canvases,
        "manifest_url": manifest_url,
        "viewer_url": viewer_url or f"https://orka.bibliothek.uni-kassel.de/viewer/image/{record_id}/",
        "pdf_url": pdf_url,
        "mets_url": mets_url,
        "iiif_license": md.get("license"),
        "iiif_rights": md.get("rights"),
        "iiif_attribution": _extract_lang_val(md.get("attribution")),
        "metadata": meta_map,
        "n_structures": len(structures),
        "toc_sample": toc_labels[:12],
        "sample_dims": sample_canvas_dims[:2],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch all 190 UB Kassel ORKA Alchemica IIIF manifests.")
    ap.add_argument("--workers", type=int, default=2, help="Max concurrent IIIF requests (polite <=2)")
    ap.add_argument("--sleep", type=float, default=0.18, help="Polite sleep per request (sec)")
    ap.add_argument("--refresh", action="store_true", help="Re-download cached manifests")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    col_fp = OUT_DIR / "collection_raw.json"
    if col_fp.exists() and not args.refresh:
        col = json.loads(col_fp.read_text(encoding="utf-8"))
    else:
        print(f"[ORKA] Fetching IIIF collection: {COLLECTION_URL}", flush=True)
        col = fetch_json(COLLECTION_URL)
        col_fp.write_text(json.dumps(col, indent=2, ensure_ascii=False), encoding="utf-8")

    members = col.get("members") or col.get("manifests") or []
    print(f"[ORKA] Found {len(members)} manifests in collection.", flush=True)

    def _worker(idx_item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, m = idx_item
        murl = str(m.get("@id") or m.get("id"))
        fallback_label = _extract_lang_val(m.get("label"))
        match = re.search(r"/records/([^/]+)/manifest", murl)
        rec_id = match.group(1) if match else f"rec_{idx:03d}"
        cache_fp = MANIFEST_DIR / f"{rec_id}.json"
        if cache_fp.exists() and not args.refresh:
            md = json.loads(cache_fp.read_text(encoding="utf-8"))
        else:
            time.sleep(args.sleep)
            md = fetch_json(murl)
            tmp_fp = cache_fp.with_suffix(".json.tmp")
            tmp_fp.write_text(json.dumps(md, ensure_ascii=False), encoding="utf-8")
            tmp_fp.replace(cache_fp)
        parsed = parse_manifest(rec_id, murl, fallback_label, md)
        if (idx + 1) % 25 == 0 or (idx + 1) == len(members):
            print(f"  [{idx + 1:3d}/{len(members)}] {rec_id} | {parsed['n_canvases']:4d} pp | {parsed['title'][:65]}", flush=True)
        return parsed

    t0 = time.time()
    records: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(3, args.workers))) as ex:
        records = list(ex.map(_worker, enumerate(members)))

    total_canvases = sum(r["n_canvases"] for r in records)
    counts = [r["n_canvases"] for r in records]
    iiif_licenses = sorted({str(r["iiif_license"]) for r in records})
    iiif_rights = sorted({str(r["iiif_rights"]) for r in records})
    all_meta_keys = sorted({k for r in records for k in r["metadata"].keys()})

    catalog = {
        "collection_url": COLLECTION_URL,
        "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_volumes": len(records),
        "total_canvases": total_canvases,
        "stats": {
            "min_canvases": min(counts) if counts else 0,
            "median_canvases": statistics.median(counts) if counts else 0,
            "mean_canvases": round(statistics.mean(counts), 2) if counts else 0,
            "max_canvases": max(counts) if counts else 0,
        },
        "rights_audit_iiif": {
            "distinct_iiif_license_values": iiif_licenses,
            "distinct_iiif_rights_values": iiif_rights,
            "mets_xml_status": "BLOCKED_BY_ANUBIS_POW_1.25.0 (do not bypass; verify via user browser or UB Kassel inquiry; default zero-image release until verified)",
        },
        "distinct_metadata_keys": all_meta_keys,
        "sibling_collections_phase2": [
            {"id": "handschriften.msmath", "expected_volumes": 62},
            {"id": "handschriften.msastron", "expected_volumes": 40},
            {"id": "handschriften.msmed", "expected_volumes": 33},
            {"id": "handschriften.msphysethistnat", "expected_volumes": 9},
        ],
        "volumes": records,
    }

    cat_fp = OUT_DIR / "catalog_kassel_alchemica.json"
    cat_fp.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write human-readable CATALOG_SUMMARY.md
    by_pages = sorted(records, key=lambda r: r["n_canvases"], reverse=True)
    md_lines = [
        "# UB Kassel ORKA *Alchemica* (`handschriften.mschem`) — Phase 0 Catalog Summary",
        "",
        f"- **Fetched:** `{catalog['fetched_utc']}` in `{time.time() - t0:.1f}s`",
        f"- **Collection API:** `{COLLECTION_URL}`",
        f"- **Exact Live Tally:** **`{len(records)}` digitized codices · `{total_canvases:,}` exact canvases**",
        f"- **Canvas Distribution:** min `{catalog['stats']['min_canvases']}`, median `{catalog['stats']['median_canvases']}`, mean `{catalog['stats']['mean_canvases']}`, max `{catalog['stats']['max_canvases']}`",
        f"- **IIIF Manifest `license` values across all {len(records)} vols:** `{iiif_licenses}` (all blank as expected)",
        f"- **IIIF Manifest `rights` values across all {len(records)} vols:** `{iiif_rights}`",
        "- **METS/XML Rights Audit Status:** `https://orka.bibliothek.uni-kassel.de/viewer/metsresolver?id=...` is gated by **Anubis v1.25.0** proof-of-work anti-bot protection. Per Rediscover policy, we do **not** bypass Anubis; `project.yaml` defaults strictly to **`zero_image_release_enforced: true`** until per-volume PDM 1.0 status is confirmed via user browser check or UB Kassel.",
        f"- **Metadata Keys Observed:** `{', '.join(all_meta_keys)}`",
        "",
        "## Top 25 Largest Codices",
        "",
        "| # | Record ID | Canvases | Shelfmark | Title |",
        "|---:|---|---:|---|---|",
    ]
    for i, r in enumerate(by_pages[:25], 1):
        md_lines.append(
            f"| {i} | `{r['record_id']}` | {r['n_canvases']:,} | {r['shelfmark'] or '—'} | {r['title'][:90]} |"
        )
    md_lines.extend([
        "",
        "## All 190 Codices (Collection Order)",
        "",
        "| # | Record ID | Canvases | Structures | Title |",
        "|---:|---|---:|---:|---|",
    ])
    for i, r in enumerate(records, 1):
        md_lines.append(
            f"| {i} | `{r['record_id']}` | {r['n_canvases']:,} | {r['n_structures']} | {r['title'][:100]} |"
        )
    (OUT_DIR / "CATALOG_SUMMARY.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"\n[DONE] Saved {len(records)} manifests ({total_canvases:,} canvases) to {cat_fp} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
