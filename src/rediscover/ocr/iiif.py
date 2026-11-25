"""Generic IIIF Presentation/Image API v2 & v3 fetcher + Wellcome Collection Catalogue searcher.

Unlocks public-domain manuscript scans across Wellcome Collection, Qatar Digital Library (QDL),
Cambridge University Digital Library (CUDL / Cairo Genizah), BnF Gallica, and Bodleian Digital.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx

WELLCOME_CATALOGUE_API = "https://api.wellcomecollection.org/catalogue/v2/works"


def search_wellcome_manuscripts(
    query: str = "medicine",
    language: str = "ara",
    limit: int = 15,
) -> list[dict[str, Any]]:
    """Search Wellcome Collection's open Catalogue API for digitized manuscripts with IIIF manifests."""
    params = {
        "query": query,
        "languages": language,
        "availabilities": "online",
        "include": "items,contributors",
        "pageSize": min(50, limit * 2),
    }
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.get(WELLCOME_CATALOGUE_API, params=params)
        resp.raise_for_status()
        data = resp.json()

    results: list[dict[str, Any]] = []
    for work in data.get("results", []):
        manifest_url = ""
        for item in work.get("items", []):
            for loc in item.get("locations", []):
                if loc.get("locationType", {}).get("id") == "iiif-presentation" and loc.get("url"):
                    manifest_url = str(loc["url"])
                    break
                if loc.get("url") and "iiif" in str(loc["url"]).lower():
                    manifest_url = str(loc["url"])
            if manifest_url:
                break
        if not manifest_url:
            continue
        contributors = [
            c.get("agent", {}).get("label", "")
            for c in work.get("contributors", [])
            if c.get("agent", {}).get("label")
        ]
        results.append(
            {
                "work_id": work.get("id", ""),
                "title": work.get("title", ""),
                "contributors": contributors,
                "manifest_url": manifest_url,
            }
        )
        if len(results) >= limit:
            break
    return results


def _extract_label(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, dict):
        for lang in ("en", "none", "ar"):
            if lang in val and val[lang]:
                v = val[lang]
                return str(v[0] if isinstance(v, list) else v).strip()
        for v in val.values():
            if v:
                return str(v[0] if isinstance(v, list) else v).strip()
    if isinstance(val, list) and val:
        return _extract_label(val[0])
    return ""


def _resize_iiif_image_url(service_or_url: str, width: int = 1600) -> str:
    """Construct a clean IIIF Image API resized JPEG URL from a service base or full image URL."""
    u = service_or_url.rstrip("/")
    # Already a full IIIF image URL with /full/.../0/default.jpg
    m = re.match(r"^(https?://.+)/full/[^/]+/[^/]+/default\.\w+$", u)
    if m:
        return f"{m.group(1)}/full/{width},/0/default.jpg"
    if u.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")):
        return u
    return f"{u}/full/{width},/0/default.jpg"


def parse_iiif_manifest(manifest: dict[str, Any], width: int = 1600) -> dict[str, Any]:
    """Parse either IIIF Presentation API v2 or v3 manifest into title, metadata, and folio URLs."""
    title = _extract_label(manifest.get("label")) or "Untitled IIIF Manuscript"
    folios: list[dict[str, str]] = []

    # IIIF Presentation v2: sequences[0].canvases
    sequences = manifest.get("sequences") or []
    if sequences and isinstance(sequences, list):
        canvases = sequences[0].get("canvases") or []
        for idx, cv in enumerate(canvases, 1):
            label = _extract_label(cv.get("label")) or f"f.{idx}"
            imgs = cv.get("images") or []
            if not imgs:
                continue
            res = imgs[0].get("resource") or {}
            svc = res.get("service")
            svc_id = ""
            if isinstance(svc, dict):
                svc_id = str(svc.get("@id") or svc.get("id") or "")
            elif isinstance(svc, list) and svc and isinstance(svc[0], dict):
                svc_id = str(svc[0].get("@id") or svc[0].get("id") or "")
            raw_id = str(res.get("@id") or res.get("id") or "")
            img_url = _resize_iiif_image_url(svc_id or raw_id, width=width) if (svc_id or raw_id) else ""
            if img_url:
                folios.append({"folio_num": str(idx), "label": label, "image_url": img_url})

    # IIIF Presentation v3: items (canvases) -> items (annotation pages) -> items (annotations) -> body
    if not folios and manifest.get("items"):
        for idx, cv in enumerate(manifest.get("items", []), 1):
            if cv.get("type") not in ("Canvas", None):
                continue
            label = _extract_label(cv.get("label")) or f"f.{idx}"
            img_url = ""
            for ap in cv.get("items", []):
                for ann in ap.get("items", []):
                    body = ann.get("body") or {}
                    if isinstance(body, list) and body:
                        body = body[0]
                    svc = body.get("service")
                    svc_id = ""
                    if isinstance(svc, dict):
                        svc_id = str(svc.get("id") or svc.get("@id") or "")
                    elif isinstance(svc, list) and svc and isinstance(svc[0], dict):
                        svc_id = str(svc[0].get("id") or svc[0].get("@id") or "")
                    raw_id = str(body.get("id") or body.get("@id") or "")
                    if svc_id or raw_id:
                        img_url = _resize_iiif_image_url(svc_id or raw_id, width=width)
                        break
                if img_url:
                    break
            if img_url:
                folios.append({"folio_num": str(idx), "label": label, "image_url": img_url})

    meta_pairs: dict[str, str] = {}
    for entry in manifest.get("metadata") or []:
        k = _extract_label(entry.get("label"))
        v = _extract_label(entry.get("value"))
        if k and v:
            meta_pairs[k] = v

    return {
        "title": title,
        "manifest_id": str(manifest.get("@id") or manifest.get("id") or ""),
        "metadata": meta_pairs,
        "folio_count": len(folios),
        "folios": folios,
    }


def resolve_iiif_manifest(
    manifest_url: str,
    width: int = 1200,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Fetch & parse any IIIF v2/v3 manifest (with optional local JSON cache for instant repeat viewing)."""
    import hashlib

    raw_data: dict[str, Any] | None = None
    cache_file: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256(manifest_url.strip().encode("utf-8")).hexdigest()[:16]
        cache_file = cache_dir / f"iiif_{h}.json"
        if cache_file.exists():
            try:
                raw_data = json.loads(cache_file.read_text(encoding="utf-8"))
            except Exception:
                raw_data = None
    if raw_data is None:
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            resp = client.get(manifest_url.strip())
            resp.raise_for_status()
            raw_data = resp.json()
        if cache_file is not None:
            try:
                cache_file.write_text(json.dumps(raw_data, ensure_ascii=False), encoding="utf-8")
            except OSError:
                pass
    parsed = parse_iiif_manifest(raw_data, width=width)
    parsed["manifest_url"] = manifest_url.strip()
    return parsed


def fetch_iiif_folios(
    manifest_url: str,
    out_dir: Path,
    start_page: int = 1,
    max_pages: int = 5,
    width: int = 1600,
) -> dict[str, Any]:
    """Download a slice of folio JPEGs from any IIIF v2/v3 manifest into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        resp = client.get(manifest_url)
        resp.raise_for_status()
        parsed = parse_iiif_manifest(resp.json(), width=width)

        selected = parsed["folios"][max(0, start_page - 1) : max(0, start_page - 1) + max_pages]
        saved_files: list[str] = []
        for idx, folio in enumerate(selected, start=start_page):
            dest = out_dir / f"folio_{idx:04d}.jpg"
            if not dest.exists() or dest.stat().st_size < 1000:
                img_resp = client.get(folio["image_url"])
                img_resp.raise_for_status()
                dest.write_bytes(img_resp.content)
            saved_files.append(str(dest))

    info = {
        "manifest_url": manifest_url,
        "title": parsed["title"],
        "metadata": parsed["metadata"],
        "total_folios_in_manifest": parsed["folio_count"],
        "downloaded_files": saved_files,
    }
    (out_dir / "iiif_manifest_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return info
