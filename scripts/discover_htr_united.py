"""Discover open HTR ground-truth corpora from the live HTR-United master catalog.

Fetches `HTR-United/htr-united` (`catalog.json` / fallback `catalog.yml`), classifies every
corpus with Rediscover's license guardrail (`rediscover.ocr.datasets.registry`), deduplicates
against corpora already tracked in `default_registry.yaml`, `data/corpora_htr/CATALOG.json`,
and `docs/CORPUS_AND_LICENSE_ATLAS.md`, and emits a structured JSON + Markdown discovery report.

Usage:
  .venv\\Scripts\\python.exe scripts/discover_htr_united.py
  .venv\\Scripts\\python.exe scripts/discover_htr_united.py --non-latin-only --commercial-safe-only --new-only
  .venv\\Scripts\\python.exe scripts/discover_htr_united.py --lang heb,ara,syr,grc,cop,fas,ota,arm,chu
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.ocr.datasets.registry import (
    combine_licenses,
    is_license_commercial_safe,
    load_dataset_registry,
)

CATALOG_CANDIDATE_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/HTR-United/htr-united/main/catalog.json",
    "https://raw.githubusercontent.com/HTR-United/htr-united/master/catalog.json",
    "https://raw.githubusercontent.com/HTR-United/htr-united/main/catalog.yml",
    "https://raw.githubusercontent.com/HTR-United/htr-united/master/catalog.yml",
)

# ISO 15924 / script codes considered Latin-script
LATIN_SCRIPTS = {"latn", "latin"}
# ISO 639-2/3 codes for high-priority non-Latin or Semitic/Eastern/Frontier scripts
NON_LATIN_LANGS = {
    "heb", "ara", "arb", "jrb", "syr", "syc", "arc", "grc", "ell", "cop",
    "fas", "per", "ota", "tur", "yid", "lad", "arm", "hye", "gez", "amh",
    "san", "hin", "bod", "tib", "chu", "rus", "ukr", "bel", "bul", "srp",
    "kat", "geo", "zho", "chi", "jpn", "kor", "tam", "mal", "khm", "akk",
}

ZENODO_ID_RE = re.compile(r"zenodo\.(?:org/records/|org/record/)?(\d+)", re.I)
GITHUB_SLUG_RE = re.compile(r"github\.com/([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+)", re.I)
HF_SLUG_RE = re.compile(r"huggingface\.co/datasets/([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+)", re.I)


def _extract_identifiers(text: str) -> set[str]:
    ids: set[str] = set()
    for m in ZENODO_ID_RE.findall(text):
        ids.add(f"zenodo:{m}")
    for m in GITHUB_SLUG_RE.findall(text):
        ids.add(f"gh:{m.rstrip('.git').rstrip('/').lower()}")
    for m in HF_SLUG_RE.findall(text):
        ids.add(f"hf:{m.rstrip('/').lower()}")
    return ids


def _collect_known_rediscover_ids(data_root: Path) -> set[str]:
    known: set[str] = set()
    # 1. Declarative registry
    for sp in load_dataset_registry(data_root=data_root).values():
        if sp.zenodo_record_id:
            known.add(f"zenodo:{sp.zenodo_record_id}")
        if sp.hf_repo:
            known.add(f"hf:{sp.hf_repo.lower()}")
        for u in sp.urls:
            known.update(_extract_identifiers(u))
    # 2. Local CATALOG.json
    cat_p = data_root / "corpora_htr" / "CATALOG.json"
    if cat_p.exists():
        known.update(_extract_identifiers(cat_p.read_text(encoding="utf-8", errors="ignore")))
    # 3. Atlas doc
    atlas_p = ROOT / "docs" / "CORPUS_AND_LICENSE_ATLAS.md"
    if atlas_p.exists():
        known.update(_extract_identifiers(atlas_p.read_text(encoding="utf-8", errors="ignore")))
    return known


def _fetch_catalog(cache_path: Path, refresh: bool = False) -> tuple[list[dict[str, Any]], str]:
    if cache_path.exists() and not refresh:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("items"), list):
            return raw["items"], str(raw.get("source_url") or str(cache_path))

    headers = {"User-Agent": "Rediscover-HTR-United-Discovery/1.0"}
    last_err = ""
    with httpx.Client(timeout=60.0, follow_redirects=True, headers=headers) as client:
        for url in CATALOG_CANDIDATE_URLS:
            try:
                r = client.get(url)
                if r.status_code != 200:
                    last_err = f"{url} -> HTTP {r.status_code}"
                    continue
                if url.endswith(".json"):
                    payload = r.json()
                else:
                    payload = yaml.safe_load(r.text)
                items = _flatten_catalog_payload(payload)
                if items:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(
                        json.dumps({"fetched_at": datetime.now(timezone.utc).isoformat(), "source_url": url, "items": items}, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    return items, url
            except Exception as exc:
                last_err = f"{url} -> {exc}"
    raise RuntimeError(f"Failed to fetch HTR-United catalog ({last_err})")


def _flatten_catalog_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        # Some HTR-United JSONs nest under `data`, `datasets`, or `{org: [entries...]}`
        for key in ("data", "datasets", "catalog", "items"):
            if isinstance(payload.get(key), list):
                return [x for x in payload[key] if isinstance(x, dict)]
        flat: list[dict[str, Any]] = []
        for v in payload.values():
            if isinstance(v, list):
                flat.extend(x for x in v if isinstance(x, dict))
            elif isinstance(v, dict) and ("title" in v or "url" in v):
                flat.append(v)
        return flat
    return []


def _license_item_to_str(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        name = str(item.get("name") or item.get("id") or "").strip()
        if not name and item.get("type"):
            ver = item.get("version")
            name = f"{item['type']}-{ver}" if ver else str(item["type"])
        url = str(item.get("url") or "").lower()
        # Catch catalog typos like "CC-BY-BC 4.0" whose URL is creativecommons.org/licenses/by-nc/4.0/
        if "/by-nc-sa/" in url and "nc" not in name.lower():
            return "CC-BY-NC-SA-4.0"
        if "/by-nc/" in url and "nc" not in name.lower():
            return "CC-BY-NC-4.0"
        return name
    return ""


def _extract_license(entry: dict[str, Any]) -> str:
    lics = entry.get("license") or entry.get("licenses")
    if isinstance(lics, (str, dict)):
        s = _license_item_to_str(lics)
        return s or "unknown"
    if isinstance(lics, list):
        names = [_license_item_to_str(item) for item in lics]
        names = [n for n in names if n]
        return combine_licenses(*names) if names else "unknown"
    return "unknown"


def _extract_volume(entry: dict[str, Any]) -> str:
    vol = entry.get("volume") or entry.get("volumes")
    if not isinstance(vol, list):
        return ""
    parts: list[str] = []
    for v in vol:
        if not isinstance(v, dict):
            continue
        metric = str(v.get("metric") or "").strip()
        count = v.get("count")
        if metric and count is not None:
            parts.append(f"{count:,} {metric}" if isinstance(count, (int, float)) else f"{count} {metric}")
    return ", ".join(parts[:3])


def _extract_scripts(entry: dict[str, Any]) -> list[str]:
    sc = entry.get("script") or entry.get("scripts") or []
    if isinstance(sc, str):
        sc = [sc]
    out: list[str] = []
    for x in sc:
        if isinstance(x, str) and x.strip():
            out.append(x.strip())
        elif isinstance(x, dict) and x.get("iso"):
            out.append(str(x["iso"]).strip())
    return out


def _extract_langs(entry: dict[str, Any]) -> list[str]:
    lg = entry.get("language") or entry.get("languages") or []
    if isinstance(lg, str):
        lg = [lg]
    return [str(x).strip().lower() for x in lg if str(x).strip()]


def _extract_time(entry: dict[str, Any]) -> str:
    tm = entry.get("time")
    if isinstance(tm, dict):
        nb = tm.get("notBefore") or tm.get("not_before") or ""
        na = tm.get("notAfter") or tm.get("not_after") or ""
        if nb or na:
            return f"{nb}–{na}"
    return str(tm or "").strip()


def _is_non_latin(scripts: list[str], langs: list[str]) -> bool:
    sc_low = {s.lower() for s in scripts if s}
    if sc_low and any(s not in LATIN_SCRIPTS for s in sc_low):
        return True
    if any(l in NON_LATIN_LANGS for l in langs):
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Discover open HTR corpora from HTR-United master catalog.")
    ap.add_argument("--data-root", type=Path, default=ROOT / "data")
    ap.add_argument("--cache", type=Path, default=ROOT / "data/eval/htr_united_raw_cache.json")
    ap.add_argument("--refresh", action="store_true", help="Force re-download of HTR-United catalog.json")
    ap.add_argument("--non-latin-only", action="store_true", help="Keep only non-Latin scripts / languages")
    ap.add_argument("--commercial-safe-only", action="store_true", help="Keep only commercial-compatible licenses")
    ap.add_argument("--new-only", action="store_true", help="Exclude corpora already referenced in Rediscover")
    ap.add_argument("--lang", type=str, default="", help="Comma-separated ISO language codes to include")
    ap.add_argument("--out-json", type=Path, default=ROOT / "data/eval/htr_united_discovery.json")
    ap.add_argument("--out-md", type=Path, default=ROOT / "data/eval/htr_united_discovery.md")
    args = ap.parse_args()

    raw_items, source_url = _fetch_catalog(args.cache, refresh=args.refresh)
    known_ids = _collect_known_rediscover_ids(args.data_root)
    lang_filter = {x.strip().lower() for x in args.lang.split(",") if x.strip()}

    parsed: list[dict[str, Any]] = []
    for entry in raw_items:
        title = str(entry.get("title") or "").strip()
        url = str(entry.get("url") or entry.get("link") or "").strip()
        if not title and not url:
            continue
        langs = _extract_langs(entry)
        scripts = _extract_scripts(entry)
        lic = _extract_license(entry)
        comm = is_license_commercial_safe(lic)
        non_lat = _is_non_latin(scripts, langs)
        entry_ids = _extract_identifiers(url + " " + json.dumps(entry, ensure_ascii=False))
        already_known = bool(entry_ids & known_ids)

        if args.non_latin_only and not non_lat:
            continue
        if args.commercial_safe_only and not comm:
            continue
        if args.new_only and already_known:
            continue
        if lang_filter and not (set(langs) & lang_filter):
            continue

        parsed.append(
            {
                "title": title,
                "url": url,
                "languages": langs,
                "scripts": scripts,
                "non_latin": non_lat,
                "script_type": str(entry.get("script-type") or entry.get("script_type") or ""),
                "time": _extract_time(entry),
                "format": str(entry.get("format") or ""),
                "volume": _extract_volume(entry),
                "declared_license": lic,
                "commercial_safe_declared": comm,
                "already_in_rediscover": already_known,
                "note": "Verify image_license separately (holding-library scans may differ from catalog XML license).",
            }
        )

    parsed.sort(key=lambda r: (not r["non_latin"], not r["commercial_safe_declared"], r["already_in_rediscover"], ",".join(r["scripts"]), r["title"].lower()))

    lang_counts = Counter(l for r in parsed for l in r["languages"])
    script_counts = Counter(s for r in parsed for s in r["scripts"])
    new_non_lat_comm = [r for r in parsed if r["non_latin"] and r["commercial_safe_declared"] and not r["already_in_rediscover"]]
    new_non_lat_nc = [r for r in parsed if r["non_latin"] and not r["commercial_safe_declared"] and not r["already_in_rediscover"]]
    new_lat_comm = [r for r in parsed if (not r["non_latin"]) and r["commercial_safe_declared"] and not r["already_in_rediscover"]]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_url": source_url,
        "total_catalog_entries": len(raw_items),
        "matched_entries": len(parsed),
        "summary": {
            "new_non_latin_commercial_safe": len(new_non_lat_comm),
            "new_non_latin_nc_or_unknown": len(new_non_lat_nc),
            "new_latin_commercial_safe": len(new_lat_comm),
            "top_scripts": dict(script_counts.most_common(15)),
            "top_languages": dict(lang_counts.most_common(20)),
        },
        "entries": parsed,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = [
        "# HTR-United Live Corpus Discovery Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Source:** `{source_url}` (`{len(raw_items)}` total entries in HTR-United)",
        f"- **Matched:** `{len(parsed)}` | **New Non-Latin Commercial-Safe:** `{len(new_non_lat_comm)}` | **New Non-Latin NC/Other:** `{len(new_non_lat_nc)}` | **New Latin Commercial-Safe:** `{len(new_lat_comm)}`",
        "- **Reminder:** HTR-United's `license` field usually reflects XML/annotation licensing — always verify `image_license` before marking `commercial_safe: true` in Rediscover!",
        "",
        "## 1. New Non-Latin Commercial-Safe Candidates (Verify Image License Before Ingest)",
        "| Title | Scripts / Langs | Era | Declared License | Format & Volume | URL |",
        "|---|---|---|---|---|---|",
    ]
    for r in new_non_lat_comm:
        sl = f"{'/'.join(r['scripts']) or '—'} ({', '.join(r['languages']) or '—'})"
        fv = f"{r['format']} · {r['volume']}".strip(" ·")
        md.append(f"| {r['title'].replace('|', '/')} | `{sl}` | {r['time'] or '—'} | `{r['declared_license']}` | {fv or '—'} | {r['url']} |")

    md.extend([
        "",
        "## 2. New Non-Latin NC / Verify Candidates",
        "| Title | Scripts / Langs | Era | Declared License | Format & Volume | URL |",
        "|---|---|---|---|---|---|",
    ])
    for r in new_non_lat_nc:
        sl = f"{'/'.join(r['scripts']) or '—'} ({', '.join(r['languages']) or '—'})"
        fv = f"{r['format']} · {r['volume']}".strip(" ·")
        md.append(f"| {r['title'].replace('|', '/')} | `{sl}` | {r['time'] or '—'} | `{r['declared_license']}` | {fv or '—'} | {r['url']} |")

    md.extend([
        "",
        f"## 3. Sample New Latin-Script Commercial-Safe Candidates (showing top 30 of {len(new_lat_comm)})",
        "| Title | Langs | Era | Declared License | Format & Volume | URL |",
        "|---|---|---|---|---|---|",
    ])
    for r in new_lat_comm[:30]:
        fv = f"{r['format']} · {r['volume']}".strip(" ·")
        md.append(f"| {r['title'].replace('|', '/')} | `{', '.join(r['languages']) or '—'}` | {r['time'] or '—'} | `{r['declared_license']}` | {fv or '—'} | {r['url']} |")

    args.out_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(
        f"[HTR-United] Total={len(raw_items)} | Matched={len(parsed)} | "
        f"New Non-Latin Commercial={len(new_non_lat_comm)} | New Non-Latin NC={len(new_non_lat_nc)} | "
        f"New Latin Commercial={len(new_lat_comm)}"
    )
    print(f"  Wrote {args.out_md} and {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
