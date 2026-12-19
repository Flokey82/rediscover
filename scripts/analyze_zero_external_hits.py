"""Resumable Dense `Gemma-4-31B-it-MTP-GGUF` Analysis of Clean `zero_external_hits` Clusters.

Targets locally-unmatched, clean (`near_known_flag = 0`), unanalyzed clusters whose
read-only online dictionary prescreen returned `zero_external_hits`:
  - Tier A: Strict Double-Zero (`dict_status = 'unattested'`, absent from BOTH local
    classical dictionaries and all online dictionaries)
  - Tier B: Clean `dozy_only` + `unrecorded_variant` (absent from classical lexicons &
    online dictionaries; high-value medieval loanwords & unrecorded scribal variants)

Strictly preserves Zero Corpus Pollution (`human_verified: false`, explicit `model_used`),
writes every dossier immediately to `data/rediscover.db` + Curation Vault, logs resumable
JSONL progress to `data/eval/zero_ext_analysis_progress.jsonl`, maintains a live Markdown
report at `data/eval/zero_ext_analysis_report.md`, and refreshes FAIR Release v0.3 at the
Tier A -> Tier B milestone boundary, every 250 items, and upon completion.

Usage:
  .venv\\Scripts\\python.exe scripts\\analyze_zero_external_hits.py --build-queue
  .venv\\Scripts\\python.exe scripts\\analyze_zero_external_hits.py --run --tiers A,B --reexport-fair
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd() / "src"))

from rediscover.core.llm.client import DEFAULT_LEMONADE_URL, LLMRouter
from rediscover.core.llm.dossier import analyze_cluster
from rediscover.core.store import RediscoverStore

DB_PATH = Path("data/rediscover.db")
AUDIT_DB_PATH = Path("data/vocabs/lexicon_audit.sqlite")
QUEUE_JSON = Path("data/eval/zero_ext_analysis_queue.json")
PROGRESS_JSONL = Path("data/eval/zero_ext_analysis_progress.jsonl")
REPORT_MD = Path("data/eval/zero_ext_analysis_report.md")
DEFAULT_MODEL = "Gemma-4-31B-it-MTP-GGUF"


def build_zero_ext_queue(
    db_path: Path = DB_PATH,
    audit_db_path: Path = AUDIT_DB_PATH,
    tiers: tuple[str, ...] = ("A", "B"),
) -> dict[str, Any]:
    """Query clean (`near_known_flag=0`) unanalyzed `zero_external_hits` clusters ordered A -> B."""
    aud = sqlite3.connect(f"file:{audit_db_path}?mode=ro", uri=True, timeout=30.0)
    aud.row_factory = sqlite3.Row
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30.0)
    db.row_factory = sqlite3.Row
    try:
        zero_ids = {
            int(r["cluster_id"])
            for r in aud.execute(
                "SELECT cluster_id FROM lexicon_audits WHERE external_dict_signal = 'zero_external_hits'"
            )
        }
        rows = db.execute(
            """
            SELECT c.cluster_id, c.domain, c.variant_key, c.canonical_form,
                   c.doc_count, c.total_occurrences, c.dict_status
            FROM clusters c
            LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
            WHERE d.cluster_id IS NULL
              AND c.near_known_flag = 0
              AND c.dict_status IN ('unattested', 'dozy_only', 'unrecorded_variant')
            """
        ).fetchall()
    finally:
        aud.close()
        db.close()

    tier_a: list[dict[str, Any]] = []
    tier_b: list[dict[str, Any]] = []
    for r in rows:
        cid = int(r["cluster_id"])
        if cid not in zero_ids:
            continue
        item = {
            "cluster_id": cid,
            "domain": str(r["domain"]),
            "variant_key": str(r["variant_key"]),
            "canonical_form": str(r["canonical_form"]),
            "doc_count": int(r["doc_count"]),
            "total_occurrences": int(r["total_occurrences"]),
            "dict_status": str(r["dict_status"]),
        }
        if item["dict_status"] == "unattested":
            item["tier"] = "A"
            tier_a.append(item)
        else:
            item["tier"] = "B"
            tier_b.append(item)

    tier_a.sort(key=lambda x: (x["doc_count"], x["total_occurrences"], x["cluster_id"]), reverse=True)
    tier_b.sort(key=lambda x: (x["doc_count"], x["total_occurrences"], x["cluster_id"]), reverse=True)

    selected: list[dict[str, Any]] = []
    if "A" in tiers:
        selected.extend(tier_a)
    if "B" in tiers:
        selected.extend(tier_b)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tiers": list(tiers),
        "total_queued": len(selected),
        "tier_counts": {"A": len(tier_a) if "A" in tiers else 0, "B": len(tier_b) if "B" in tiers else 0},
        "domain_counts": dict(Counter(x["domain"] for x in selected)),
        "items": selected,
    }
    QUEUE_JSON.parent.mkdir(parents=True, exist_ok=True)
    QUEUE_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _write_report() -> None:
    if not PROGRESS_JSONL.exists():
        return
    rows: list[dict[str, Any]] = []
    for ln in PROGRESS_JSONL.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    err_rows = [r for r in rows if r.get("status") != "ok"]
    by_tier = Counter(r.get("tier", "?") for r in ok_rows)
    by_dom = Counter(r.get("domain", "?") for r in ok_rows)
    by_cat = Counter(r.get("category", "?") for r in ok_rows)
    mysteries = [r for r in ok_rows if r.get("is_mystery")]
    noise = [r for r in ok_rows if r.get("category") == "linguistic_or_ocr_noise"]

    lines = [
        "# Clean `zero_external_hits` Dense `Gemma-4-31B-MTP` Discovery Report",
        "",
        f"- **Updated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Completed:** `{len(ok_rows):,}` (`{len(err_rows)}` errors) — Tier A (Strict Double-Zero): **`{by_tier.get('A', 0)}`** · Tier B (Clean `dozy_only` / `unrecorded_variant`): **`{by_tier.get('B', 0)}`**",
        f"- **Domains:** `{json.dumps(dict(by_dom))}`",
        f"- **Categories:** `{json.dumps(dict(by_cat.most_common(12)), ensure_ascii=False)}`",
        f"- **Mysteries Flagged:** **`{len(mysteries)}`** · **Noise Caught:** **`{len(noise)}`**",
        "",
        "## Tier A — Strict Double-Zero Unknowns Analyzed (`unattested` + `0` Online Hits)",
        "",
        "| Domain | Term | Romanization | Docs | Category | Mystery | `31B-MTP` English Gloss |",
        "|---|---|---|---:|---|---|---|",
    ]
    a_rows = sorted(
        [r for r in ok_rows if r.get("tier") == "A"],
        key=lambda r: (int(r.get("doc_count", 0)), int(r.get("total_occurrences", 0))),
        reverse=True,
    )
    for r in a_rows[:120]:
        gloss = str(r.get("english_gloss", "")).replace("|", "/")[:95]
        tr = str(r.get("transliteration", "")).replace("|", "/")[:40]
        lines.append(
            f"| `{r['domain']}` | {r['canonical_form']} | `{tr}` | {r.get('doc_count', 0)} | `{r.get('category', '')}` | {'★' if r.get('is_mystery') else ''} | {gloss} |"
        )

    lines.extend(
        [
            "",
            "## Tier B — Top Clean `dozy_only` & `unrecorded_variant` Terms Analyzed",
            "",
            "| Domain | Term | Romanization | Docs | Local Status | Category | `31B-MTP` English Gloss |",
            "|---|---|---|---:|---|---|---|",
        ]
    )
    b_rows = sorted(
        [r for r in ok_rows if r.get("tier") == "B"],
        key=lambda r: (int(r.get("doc_count", 0)), int(r.get("total_occurrences", 0))),
        reverse=True,
    )
    for r in b_rows[:120]:
        gloss = str(r.get("english_gloss", "")).replace("|", "/")[:95]
        tr = str(r.get("transliteration", "")).replace("|", "/")[:40]
        lines.append(
            f"| `{r['domain']}` | {r['canonical_form']} | `{tr}` | {r.get('doc_count', 0)} | `{r.get('dict_status', '')}` | `{r.get('category', '')}` | {gloss} |"
        )

    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_analysis(
    tiers: tuple[str, ...] = ("A", "B"),
    model: str = DEFAULT_MODEL,
    limit: int | None = None,
    reexport_fair: bool = False,
) -> int:
    q = build_zero_ext_queue(DB_PATH, AUDIT_DB_PATH, tiers=tiers)
    pending = list(q["items"])
    if limit is not None and limit > 0:
        pending = pending[:limit]

    print(
        f"=== [Zero-External-Hits Analysis] tiers={','.join(tiers)} model={model} "
        f"| pending={len(pending)} (A={q['tier_counts']['A']}, B={q['tier_counts']['B']}) ===",
        flush=True,
    )
    if not pending:
        print("[Zero-External-Hits Analysis] Queue is already empty!", flush=True)
        return 0

    router = LLMRouter(lemonade_url=DEFAULT_LEMONADE_URL)
    try:
        avail = router.list_downloaded_models()
    except Exception as exc:
        print(f"[ABORT] Lemonade unreachable at {DEFAULT_LEMONADE_URL}: {exc}", flush=True)
        return 2
    if not avail:
        print(f"[ABORT] Lemonade at {DEFAULT_LEMONADE_URL} returned no models.", flush=True)
        return 2

    store = RediscoverStore(DB_PATH)
    t_start = time.perf_counter()
    consecutive_errors = 0
    try:
        for idx, it in enumerate(pending, 1):
            cid = int(it["cluster_id"])
            # Skip if already analyzed in the meantime (resumable safety)
            if store.get_dossier(cid) is not None:
                continue
            t0 = time.perf_counter()
            try:
                dos = analyze_cluster(
                    store,
                    router,
                    cid,
                    model=model,
                    include_embeddings=False,
                    judge_evolution=False,
                )
                rec = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "status": "ok",
                    "tier": it["tier"],
                    "cluster_id": cid,
                    "domain": it["domain"],
                    "canonical_form": it["canonical_form"],
                    "dict_status": it["dict_status"],
                    "doc_count": it["doc_count"],
                    "total_occurrences": it["total_occurrences"],
                    "model_used": dos.get("model_used", model),
                    "transliteration": dos.get("transliteration", ""),
                    "english_gloss": dos.get("english_gloss", ""),
                    "category": dos.get("category", ""),
                    "confidence": dos.get("confidence", ""),
                    "is_mystery": bool(dos.get("is_mystery")),
                    "sec": round(time.perf_counter() - t0, 2),
                }
                with PROGRESS_JSONL.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                consecutive_errors = 0
                mflag = "★" if rec["is_mystery"] else " "
                print(
                    f"  [{idx:4d}/{len(pending)}] [{it['tier']}] {it['domain']:17s} {it['canonical_form']:16s} "
                    f"{mflag} {rec['category']:22s} ({rec['sec']:5.1f}s) | {str(rec['english_gloss'])[:56]}",
                    flush=True,
                )
            except Exception as exc:
                consecutive_errors += 1
                err_rec = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "status": "error",
                    "tier": it["tier"],
                    "cluster_id": cid,
                    "domain": it["domain"],
                    "canonical_form": it["canonical_form"],
                    "error": str(exc),
                    "sec": round(time.perf_counter() - t0, 2),
                }
                with PROGRESS_JSONL.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(err_rec, ensure_ascii=False) + "\n")
                print(f"  [{idx:4d}/{len(pending)}] ERROR {it['canonical_form']}: {exc}", flush=True)
                if consecutive_errors >= 5:
                    print("[ABORT] 5 consecutive errors — stopping cleanly (progress saved).", flush=True)
                    _write_report()
                    return 1

            if idx % 5 == 0 or idx == len(pending):
                _write_report()

            next_tier = pending[idx]["tier"] if idx < len(pending) else None
            if reexport_fair and idx < len(pending) and ((next_tier and next_tier != it["tier"]) or idx % 250 == 0):
                _write_report()
                build_zero_ext_queue(DB_PATH, AUDIT_DB_PATH, tiers=tiers)
                print(
                    f"\n=== [Milestone Checkpoint @ {idx}/{len(pending)} ({it['tier']} -> {next_tier})] Refreshing FAIR v0.3 ===",
                    flush=True,
                )
                subprocess.run([sys.executable, "scripts/export_fair_v03.py"], check=True)
    finally:
        store.close()

    _write_report()
    build_zero_ext_queue(DB_PATH, AUDIT_DB_PATH, tiers=tiers)
    print(f"\n=== [Zero-External-Hits Analysis] Finished {len(pending)} items in {time.perf_counter() - t_start:.1f}s -> {REPORT_MD} ===", flush=True)

    if reexport_fair:
        print("\n=== Re-exporting FAIR Release v0.3 bundle ===", flush=True)
        subprocess.run([sys.executable, "scripts/export_fair_v03.py"], check=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze clean zero_external_hits clusters on dense Gemma-4-31B-MTP.")
    ap.add_argument("--build-queue", action="store_true", help="Build queue JSON only.")
    ap.add_argument("--run", action="store_true", help="Run dense-31B analysis on Lemonade.")
    ap.add_argument("--tiers", default="A,B", help="Comma-separated tiers to include: A, B, or A,B.")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Dense Lemonade MTP model ID.")
    ap.add_argument("--limit", type=int, default=None, help="Optional cap on items processed.")
    ap.add_argument("--reexport-fair", action="store_true", help="Refresh FAIR v0.3 at milestones & end.")
    args = ap.parse_args()

    tiers = tuple(t.strip().upper() for t in args.tiers.split(",") if t.strip().upper() in ("A", "B")) or ("A", "B")
    if args.build_queue or not args.run:
        q = build_zero_ext_queue(DB_PATH, AUDIT_DB_PATH, tiers=tiers)
        print(f"[Queue Built] total={q['total_queued']:,} | A={q['tier_counts']['A']} B={q['tier_counts']['B']} | domains={q['domain_counts']} -> {QUEUE_JSON}")
    if args.run:
        return run_analysis(tiers=tiers, model=args.model, limit=args.limit, reexport_fair=args.reexport_fair)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
