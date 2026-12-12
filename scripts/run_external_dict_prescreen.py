"""0%-GPU Batched Online Dictionary Prescreen Runner & Scholarly Report Generator.

Probes locally-unmatched clusters (`unattested`, `unrecorded_variant`, `dozy_only`) against
free online scholarly lexicons (50-word batched Wiktionary exact headwords, Arabic Wikipedia,
Cologne CDSL Sanskrit, Sefaria Hebrew/Aramaic, accent-insensitive Greek Wiktionary, and optional
Wikidata) to classify every candidate into an actionable verification signal:

  - `exact_headword_hit`       : Exact online headword found -> verify possible local-dict false positive!
  - `fuzzy_or_proper_hit`      : Fuzzy search / Wikipedia / Wikidata hit -> possible variant or proper noun
  - `zero_external_hits`       : Checked online with 0 hits -> strong genuinely unknown word candidate!
  - `confirmed_external_manual`: Already human-verified with source + URL

Strictly preserves Zero Corpus Pollution: `data/rediscover.db` is opened read-only and external
results are persisted solely into `data/vocabs/lexicon_audit.sqlite`.

Usage:
  .venv\\Scripts\\python.exe scripts\\run_external_dict_prescreen.py
  .venv\\Scripts\\python.exe scripts\\run_external_dict_prescreen.py --all-unmatched --reexport-fair
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd() / "src"))

from rediscover.core.lexicon_audit import (
    ALL_DOMAINS,
    classify_external_hits,
    open_audit_db,
    run_fast_external_prescreen,
)

DB_PATH = Path("data/rediscover.db")
AUDIT_DB = Path("data/vocabs/lexicon_audit.sqlite")
REPORT_MD = Path("data/eval/external_dict_prescreen_report.md")
REPORT_JSON = Path("data/eval/external_dict_prescreen_report.json")


def write_prescreen_report(
    db_path: Path = DB_PATH,
    audit_db_path: Path = AUDIT_DB,
    out_md: Path = REPORT_MD,
    out_json: Path = REPORT_JSON,
) -> dict[str, Any]:
    """Generate a readable Markdown + JSON verification report separating likely FPs from true unknowns."""
    aud = open_audit_db(audit_db_path)
    src = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30.0)
    src.row_factory = sqlite3.Row

    try:
        # Load cluster romanization + dossier glosses for readable English output
        meta_map: dict[int, dict[str, Any]] = {}
        for r in src.execute(
            """
            SELECT c.cluster_id, c.domain, c.canonical_form, c.doc_count, c.total_occurrences, c.dict_status,
                   COALESCE(d.transliteration, '') AS translit,
                   COALESCE(d.english_gloss, '') AS gloss,
                   COALESCE(d.model_used, '') AS model_used,
                   COALESCE(d.is_mystery, 0) AS is_mystery
            FROM clusters c
            LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
            """
        ).fetchall():
            meta_map[int(r["cluster_id"])] = dict(r)

        rows = aud.execute(
            """
            SELECT cluster_id, domain, canonical_form, doc_count, total_occurrences,
                   old_dict_status, external_dict_signal, external_hits_json,
                   external_checked_providers_json, external_checked_at,
                   external_found_source, external_found_url, dossier_gloss
            FROM lexicon_audits
            WHERE external_dict_signal != 'unchecked'
            ORDER BY doc_count DESC, total_occurrences DESC
            """
        ).fetchall()
    finally:
        src.close()
        aud.close()

    by_dom: dict[str, Counter[str]] = {d: Counter() for d in ALL_DOMAINS}
    totals: Counter[str] = Counter()
    exact_fps: list[dict[str, Any]] = []
    true_unknowns: list[dict[str, Any]] = []
    fuzzy_hits: list[dict[str, Any]] = []

    for r in rows:
        cid = int(r["cluster_id"])
        dom = str(r["domain"])
        sig = str(r["external_dict_signal"] or "unchecked")
        hits = json.loads(r["external_hits_json"] or "[]")
        _, top_h = classify_external_hits(
            dom,
            str(r["canonical_form"]),
            hits,
            checked_providers=json.loads(r["external_checked_providers_json"] or "[]"),
            external_found_source=str(r["external_found_source"] or ""),
        )
        m = meta_map.get(cid) or {}
        rec = {
            "cluster_id": cid,
            "domain": dom,
            "canonical_form": str(r["canonical_form"]),
            "romanized": str(m.get("translit") or r["canonical_form"]),
            "doc_count": int(m.get("doc_count") or r["doc_count"] or 0),
            "total_occurrences": int(m.get("total_occurrences") or r["total_occurrences"] or 0),
            "dict_status": str(m.get("dict_status") or r["old_dict_status"] or ""),
            "gloss": str(m.get("gloss") or r["dossier_gloss"] or ""),
            "model_used": str(m.get("model_used") or ""),
            "is_mystery": bool(m.get("is_mystery")),
            "external_dict_signal": sig,
            "hit_count": len(hits),
            "top_source": str(top_h.get("source") or ""),
            "top_title": str(top_h.get("title") or ""),
            "top_url": str(top_h.get("url") or ""),
            "top_gloss": str(top_h.get("gloss") or ""),
        }
        by_dom.setdefault(dom, Counter())[sig] += 1
        totals[sig] += 1
        if sig == "exact_headword_hit":
            exact_fps.append(rec)
        elif sig == "zero_external_hits":
            true_unknowns.append(rec)
        elif sig == "fuzzy_or_proper_hit":
            fuzzy_hits.append(rec)

    total_checked = sum(totals.values())
    now_iso = datetime.now(timezone.utc).isoformat()
    payload = {
        "generated_at": now_iso,
        "total_checked": total_checked,
        "totals_by_signal": dict(totals),
        "by_domain": {d: dict(c) for d, c in by_dom.items() if sum(c.values()) > 0},
        "top_exact_headword_hits": exact_fps[:120],
        "top_zero_external_hits": true_unknowns[:120],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md: list[str] = [
        "# Online Dictionary Prescreen Report (False-Positive vs. True-Unknown Indicator)",
        "",
        f"- **Generated (UTC):** {now_iso}",
        f"- **Total Probed Clusters (0% GPU · Zero Corpus Pollution):** `{total_checked:,}`",
        f"- **Signal Breakdown:** "
        f"`exact_headword_hit` (**⚠ Verify Possible FP**): **{totals['exact_headword_hit']:,}** · "
        f"`fuzzy_or_proper_hit` (**🔍 Variant / Proper Noun**): **{totals['fuzzy_or_proper_hit']:,}** · "
        f"`zero_external_hits` (**★ True Unknown Candidate**): **{totals['zero_external_hits']:,}** · "
        f"`confirmed_external_manual` (**✓ Verified Ext.**): **{totals['confirmed_external_manual']:,}**",
        "",
        "## 1. Per-Domain Breakdown",
        "",
        "| Domain | Checked | ⚠ `exact_headword_hit` (Verify FP) | 🔍 `fuzzy_or_proper_hit` | ★ `zero_external_hits` (Unknown) | ✓ `confirmed_external_manual` | Exact-Hit FP Rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dom in ALL_DOMAINS:
        c = by_dom[dom]
        n = sum(c.values())
        if not n:
            continue
        fp_pct = 100.0 * c["exact_headword_hit"] / n
        md.append(
            f"| `{dom}` | {n:,} | **{c['exact_headword_hit']:,}** | {c['fuzzy_or_proper_hit']:,} | "
            f"**{c['zero_external_hits']:,}** | {c['confirmed_external_manual']:,} | **{fp_pct:.1f}%** |"
        )

    md.extend(
        [
            "",
            f"## 2. Top Potential Local-Dictionary False Positives (`exact_headword_hit` — showing top {min(60, len(exact_fps))} of {len(exact_fps):,})",
            "",
            "| Domain | Term | Romanized | Docs | Local Status | Online Source & Entry | Online Snippet | Our Dossier Gloss |",
            "|---|---|---|---:|---|---|---|---|",
        ]
    )
    for r in exact_fps[:60]:
        og = r["top_gloss"].replace("|", "/")[:68]
        dg = r["gloss"].replace("|", "/")[:56] or "—"
        link = f"[{r['top_source']}: {r['top_title']}]({r['top_url']})" if r["top_url"] else f"{r['top_source']}: {r['top_title']}"
        md.append(
            f"| `{r['domain']}` | {r['canonical_form']} | `{r['romanized']}` | {r['doc_count']} | "
            f"`{r['dict_status']}` | {link} | {og} | {dg} |"
        )

    md.extend(
        [
            "",
            f"## 3. Top Strong Unknown-Word Candidates (`zero_external_hits` — showing top {min(60, len(true_unknowns))} of {len(true_unknowns):,})",
            "",
            "| Domain | Term | Romanized | Docs | Occ | Local Status | Our Dossier Gloss |",
            "|---|---|---|---:|---:|---|---|",
        ]
    )
    for r in true_unknowns[:60]:
        dg = r["gloss"].replace("|", "/")[:76] or "—"
        md.append(
            f"| `{r['domain']}` | {r['canonical_form']} | `{r['romanized']}` | {r['doc_count']} | "
            f"{r['total_occurrences']} | `{r['dict_status']}` | {dg} |"
        )

    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 0%-GPU batched online dictionary prescreen.")
    parser.add_argument("--domains", nargs="+", default=list(ALL_DOMAINS), help="Domains to prescreen.")
    parser.add_argument("--all-unmatched", action="store_true", help="Include unmatched clusters even without dossiers.")
    parser.add_argument("--force", action="store_true", help="Re-check clusters even if already prescreened.")
    parser.add_argument("--limit-per-domain", type=int, default=None, help="Optional cap per domain.")
    parser.add_argument("--wikidata", action="store_true", help="Also query Wikidata fallback for remaining 0-hit terms.")
    parser.add_argument("--delay", type=float, default=0.06, help="Polite delay (seconds) between API requests.")
    parser.add_argument("--reexport-fair", action="store_true", help="Re-export FAIR Release v0.3 after finishing.")
    args = parser.parse_args()

    def _prog(frac: float, msg: str) -> None:
        print(f"  [{int(frac * 100):3d}%] {msg}", flush=True)

    # Fast connectivity preflight so blocked/offline environments never pollute cache
    import httpx

    try:
        r_chk = httpx.get(
            "https://en.wiktionary.org/w/api.php",
            params={"action": "query", "meta": "siteinfo", "format": "json"},
            headers={"User-Agent": "RediscoverPhilology/0.3 (https://github.com/Flokey82/rediscover; open scholarly philology project) python-httpx"},
            timeout=6.0,
        )
        if r_chk.status_code != 200:
            print(f"[ABORT] Wiktionary preflight returned HTTP {r_chk.status_code}", flush=True)
            return 2
    except Exception as exc:
        print(f"[ABORT] Online dictionary API unreachable: {exc}", flush=True)
        return 2

    print(
        f"=== [Online Dictionary Prescreen] domains={args.domains} only_with_dossiers={not args.all_unmatched} "
        f"wikidata={args.wikidata} ===",
        flush=True,
    )
    res = run_fast_external_prescreen(
        DB_PATH,
        AUDIT_DB,
        domains=tuple(args.domains),
        only_with_dossiers=not args.all_unmatched,
        only_unchecked=not args.force,
        limit_per_domain=args.limit_per_domain,
        include_wikidata_fallback=args.wikidata,
        delay_s=args.delay,
        progress_cb=_prog,
    )
    print(f"[Prescreen Done] {res['checked']:,} clusters in {res['elapsed_s']:.1f}s -> {res['signals']}", flush=True)
    for dom, info in res["domains"].items():
        print(f"  {dom:18s}: checked={info['checked']:4d} | {info['signals']}", flush=True)

    rep = write_prescreen_report(DB_PATH, AUDIT_DB, REPORT_MD, REPORT_JSON)
    print(f"[Report Written] {REPORT_MD} (total checked={rep['total_checked']:,}: {rep['totals_by_signal']})", flush=True)

    if args.reexport_fair:
        print("\n=== Re-exporting FAIR Release v0.3 with external_dict_signal columns ===", flush=True)
        subprocess.run([sys.executable, "scripts/export_fair_v03.py"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
