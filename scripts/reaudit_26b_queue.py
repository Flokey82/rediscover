"""Resumable Priority Re-Examination Queue: Lightweight MoE (Gemma-4-26B-A4B) -> Dense (Gemma-4-31B-MTP).

Builds and executes a citation-risk-ordered re-audit queue across `data/rediscover.db` so that
every high-impact cluster exported in citable FAIR releases (`data/exports/fair_v0.3/`) is
re-examined by a dense MTP model (`Gemma-4-31B-it-MTP-GGUF`, `disable_thinking=True`), while:
  - Preserving the original `26B-A4B` dossier in `dossier_revisions` (Curation Vault) whenever
    a substantive correction or nuance shift occurs.
  - Recording an exact, measurable `26B-A4B -> 31B` correction-rate report (`reaudit_26b_report.md`).
  - Supporting 100% resumable execution (`--tier P0|P1|P2|P3|ALL --limit N`) without repeating
    clusters already upgraded to a `dense_verified` model.

Priority Tiers (substantive `dict_status` in `unattested`/`dozy_only`/`unrecorded_variant`,
excluding `linguistic_or_ocr_noise`):
  - P0: `doc_count >= 5` AND (`is_mystery=1` OR `confidence != 'high'` OR `homograph_flag=1`) [Immediate Citation Risk]
  - P1: Remaining `doc_count >= 5`                                                            [High-Witness Core]
  - P2: `doc_count IN (3, 4)`                                                                 [Multi-Witness FAIR Set]
  - P3: `doc_count <= 2` (mysteries first, then non-mysteries)                                [Long-Tail]

Usage:
  .venv\\Scripts\\python.exe scripts\\reaudit_26b_queue.py --build-queue
  .venv\\Scripts\\python.exe scripts\\reaudit_26b_queue.py --run --tier P0
  .venv\\Scripts\\python.exe scripts\\reaudit_26b_queue.py --run --tier P1 --reexport-fair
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
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd() / "src"))

from rediscover.core.exporter import classify_ai_model_tier
from rediscover.core.llm.client import DEFAULT_LEMONADE_URL, LLMRouter
from rediscover.core.llm.dossier import analyze_cluster
from rediscover.core.store import RediscoverStore

DB_PATH = Path("data/rediscover.db")
QUEUE_JSON = Path("data/eval/reaudit_26b_priority_queue.json")
QUEUE_MD = Path("data/eval/reaudit_26b_priority_queue.md")
PROGRESS_JSONL = Path("data/eval/reaudit_26b_progress.jsonl")
REPORT_MD = Path("data/eval/reaudit_26b_report.md")
DEFAULT_MODEL = "Gemma-4-31B-it-MTP-GGUF"

TIER_ORDER = {"P0": 0, "P1": 1, "P2": 2, "P3": 3}


def classify_queue_tier(row: dict[str, Any]) -> tuple[str, list[str]]:
    """Assign a `26B-A4B` cluster to tier P0/P1/P2/P3 with explicit citation-risk reasons."""
    dc = int(row.get("doc_count") or 0)
    is_mys = bool(row.get("is_mystery"))
    is_hom = bool(row.get("homograph_flag"))
    conf = str(row.get("confidence") or "").strip().lower()
    reasons: list[str] = []
    if dc >= 5:
        reasons.append(f"high_witness({dc} docs)")
    elif dc >= 3:
        reasons.append(f"multi_witness({dc} docs)")
    if is_mys:
        reasons.append("is_mystery")
    if is_hom:
        reasons.append("homograph_flag")
    if conf != "high":
        reasons.append(f"conf={conf or 'empty'}")

    if dc >= 5 and (is_mys or is_hom or conf != "high"):
        return "P0", reasons
    if dc >= 5:
        return "P1", reasons
    if dc >= 3:
        return "P2", reasons
    return "P3", reasons


def classify_dossier_shift(old_dos: dict[str, Any], new_dos: dict[str, Any]) -> tuple[str, str]:
    """Deterministic diff classification between old 26B-A4B and new dense 31B dossiers."""
    old_g = str(old_dos.get("english_gloss") or "").strip()
    new_g = str(new_dos.get("english_gloss") or "").strip()
    old_cat = str(old_dos.get("category") or "").strip()
    new_cat = str(new_dos.get("category") or "").strip()
    old_mys = bool(old_dos.get("is_mystery"))
    new_mys = bool(new_dos.get("is_mystery"))
    old_conf = str(old_dos.get("confidence") or "").strip().lower()
    new_conf = str(new_dos.get("confidence") or "").strip().lower()

    sim = SequenceMatcher(None, old_g.lower(), new_g.lower()).ratio() if (old_g or new_g) else 1.0
    notes: list[str] = []
    if old_cat != new_cat:
        notes.append(f"cat: {old_cat} -> {new_cat}")
    if old_mys != new_mys:
        notes.append(f"mystery: {old_mys} -> {new_mys}")
    if old_conf != new_conf:
        notes.append(f"conf: {old_conf} -> {new_conf}")

    if new_cat == "linguistic_or_ocr_noise" and old_cat != "linguistic_or_ocr_noise":
        return "FLAGGED_AS_NOISE", f"Reclassified as OCR/linguistic noise ({'; '.join(notes)})"
    if (old_cat != new_cat and sim < 0.55) or sim < 0.35 or (old_mys != new_mys and sim < 0.60):
        return "SUBSTANTIVE_CORRECTION", f"Substantive shift (gloss_sim={sim:.2f}; {'; '.join(notes) or 'gloss revised'})"
    if sim < 0.72 or notes:
        return "NUANCE_REFINED", f"Nuance refined (gloss_sim={sim:.2f}; {'; '.join(notes) or 'gloss tightened'})"
    return "CONFIRMED", f"Confirmed by dense model (gloss_sim={sim:.2f})"


def build_priority_queue(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Build and persist the complete P0 -> P3 priority queue manifest."""
    db = sqlite3.connect(str(db_path))
    db.row_factory = sqlite3.Row
    try:
        rows = db.execute(
            """
            SELECT c.cluster_id, c.domain, c.variant_key, c.canonical_form,
                   c.doc_count, c.total_occurrences, c.idf_score, c.dict_status,
                   d.model_used, d.transliteration, d.english_gloss, d.category,
                   d.confidence, d.is_mystery, d.homograph_flag
            FROM dossiers d
            JOIN clusters c ON c.cluster_id = d.cluster_id
            WHERE c.dict_status IN ('unattested', 'dozy_only', 'unrecorded_variant')
              AND COALESCE(d.category, '') != 'linguistic_or_ocr_noise'
            """
        ).fetchall()
    finally:
        db.close()

    items: list[dict[str, Any]] = []
    for r in rows:
        m_used = str(r["model_used"] or "")
        if classify_ai_model_tier(m_used) != "lightweight_moe_triage":
            continue
        rec = dict(r)
        tier, reasons = classify_queue_tier(rec)
        rec["tier"] = tier
        rec["reasons"] = reasons
        rec["is_mystery"] = bool(rec["is_mystery"])
        rec["homograph_flag"] = bool(rec["homograph_flag"])
        items.append(rec)

    # Sort strictly by tier (P0 -> P3), then mystery/homograph, then doc_count desc, occurrences desc
    items.sort(
        key=lambda x: (
            TIER_ORDER[x["tier"]],
            0 if x["is_mystery"] else 1,
            0 if x["homograph_flag"] else 1,
            0 if str(x["confidence"] or "").lower() != "high" else 1,
            -int(x["doc_count"]),
            -int(x["total_occurrences"]),
            x["domain"],
            x["cluster_id"],
        )
    )
    for rank, it in enumerate(items, 1):
        it["queue_rank"] = rank

    tier_counts = Counter(it["tier"] for it in items)
    dom_by_tier = {
        t: dict(Counter(it["domain"] for it in items if it["tier"] == t))
        for t in ("P0", "P1", "P2", "P3")
    }
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_db": str(db_path),
        "target_upgrade_model": DEFAULT_MODEL,
        "total_queued": len(items),
        "tier_counts": dict(tier_counts),
        "cumulative_counts": {
            "P0": tier_counts["P0"],
            "P0_P1": tier_counts["P0"] + tier_counts["P1"],
            "P0_P2": tier_counts["P0"] + tier_counts["P1"] + tier_counts["P2"],
            "ALL": len(items),
        },
        "domain_by_tier": dom_by_tier,
        "items": items,
    }
    QUEUE_JSON.parent.mkdir(parents=True, exist_ok=True)
    QUEUE_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Priority Re-Examination Queue (`Gemma-4-26B-A4B` → Dense `Gemma-4-31B-it-MTP-GGUF`)",
        "",
        f"- **Generated (UTC):** {payload['generated_at']}",
        f"- **Total Substantive Lightweight-MoE Dossiers Queued:** `{len(items):,}`",
        "",
        "## Tier Summary",
        "",
        "| Tier | Criteria | Count | Cumulative | Domain Breakdown | Est. Time (`31B-MTP` ~100s/item) |",
        "|---|---|---:|---:|---|---|",
        f"| **P0** | `doc_count >= 5` & (mystery / non-high conf / homograph) | **{tier_counts['P0']}** | {payload['cumulative_counts']['P0']} | `{dom_by_tier['P0']}` | ~{tier_counts['P0'] * 100 / 3600:.1f} h |",
        f"| **P1** | Remaining `doc_count >= 5` substantive unmatched | **{tier_counts['P1']}** | {payload['cumulative_counts']['P0_P1']} | `{dom_by_tier['P1']}` | ~{payload['cumulative_counts']['P0_P1'] * 100 / 3600:.1f} h (P0+P1) |",
        f"| **P2** | `doc_count` 3–4 substantive unmatched | **{tier_counts['P2']}** | {payload['cumulative_counts']['P0_P2']} | `{dom_by_tier['P2']}` | ~{payload['cumulative_counts']['P0_P2'] * 100 / 3600:.1f} h (P0–P2) |",
        f"| **P3** | `doc_count <= 2` (mysteries prioritized) | **{tier_counts['P3']}** | {payload['cumulative_counts']['ALL']} | `{dom_by_tier['P3']}` | Multi-session |",
        "",
        f"## P0 Immediate Citation-Risk Queue ({tier_counts['P0']} Clusters)",
        "",
        "| # | Domain | Term (Script) | Romanization | Docs | Dict | Current `26B-A4B` Gloss | Risk Reasons |",
        "|---:|---|---|---|---:|---|---|---|",
    ]
    for it in items:
        if it["tier"] != "P0":
            continue
        gl = str(it.get("english_gloss") or "").replace("|", "/")[:72]
        rom = str(it.get("transliteration") or it["canonical_form"]).replace("|", "/")[:32]
        md.append(
            f"| {it['queue_rank']} | `{it['domain']}` | {it['canonical_form']} | `{rom}` | "
            f"{it['doc_count']} | `{it['dict_status']}` | {gl} | `{', '.join(it['reasons'])}` |"
        )
    QUEUE_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


def _write_progress_report() -> None:
    if not PROGRESS_JSONL.exists():
        return
    records = [
        json.loads(ln)
        for ln in PROGRESS_JSONL.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    ok_recs = [r for r in records if r.get("status") == "ok"]
    shifts = Counter(r.get("shift_kind", "CONFIRMED") for r in ok_recs)
    n_ok = max(1, len(ok_recs))
    corr_n = shifts["SUBSTANTIVE_CORRECTION"] + shifts["FLAGGED_AS_NOISE"]

    # Per-tier empirical validation breakdown
    tier_rows: list[str] = []
    for t in ("P0", "P1", "P2", "P3"):
        tr = [r for r in ok_recs if r.get("tier") == t]
        if not tr:
            continue
        tc = Counter(r.get("shift_kind", "CONFIRMED") for r in tr)
        t_corr = tc["SUBSTANTIVE_CORRECTION"] + tc["FLAGGED_AS_NOISE"]
        tier_rows.append(
            f"| `{t}` | {len(tr)} | {tc['CONFIRMED']} | {tc['NUANCE_REFINED']} | "
            f"{tc['SUBSTANTIVE_CORRECTION']} | {tc['FLAGGED_AS_NOISE']} | "
            f"**{100.0 * t_corr / len(tr):.1f}%** |"
        )

    md = [
        "# Gemma-4-26B-A4B → Dense Gemma-4-31B-MTP Re-Examination Report",
        "",
        f"- **Updated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Upgraded Dossiers:** `{len(ok_recs)}` completed (`{len(records) - len(ok_recs)}` errors)",
        f"- **Shift Breakdown:** `CONFIRMED`: **{shifts['CONFIRMED']}** · `NUANCE_REFINED`: **{shifts['NUANCE_REFINED']}** · "
        f"`SUBSTANTIVE_CORRECTION`: **{shifts['SUBSTANTIVE_CORRECTION']}** · `FLAGGED_AS_NOISE`: **{shifts['FLAGGED_AS_NOISE']}** "
        f"(substantive correction/noise catch rate: **{corr_n}/{len(ok_recs)} = {100.0 * corr_n / n_ok:.1f}%**)",
        "",
        "## Empirical Stratification by Priority Tier",
        "",
        "| Tier | Completed | `CONFIRMED` | `NUANCE_REFINED` | `SUBSTANTIVE_CORRECTION` | `FLAGGED_AS_NOISE` | Substantive Catch Rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *tier_rows,
        "",
        "## All Substantive Corrections & Noise Catches (`26B-A4B` → `31B-MTP`)",
        "",
        "| Tier | Domain | Term | Romanized | Docs | Shift | Old `26B-A4B` Gloss | New `31B-MTP` Gloss |",
        "|---|---|---|---|---:|---|---|---|",
    ]
    substantive = [r for r in ok_recs if r.get("shift_kind") in ("FLAGGED_AS_NOISE", "SUBSTANTIVE_CORRECTION")]
    for r in substantive:
        og = str(r.get("old_gloss") or "").replace("|", "/")[:64]
        ng = str(r.get("new_gloss") or "").replace("|", "/")[:64]
        md.append(
            f"| `{r['tier']}` | `{r['domain']}` | {r['canonical_form']} | `{r.get('new_translit', '')}` | "
            f"{r['doc_count']} | **{r['shift_kind']}** | {og} | {ng} |"
        )

    refined = [r for r in ok_recs if r.get("shift_kind") == "NUANCE_REFINED"]
    if refined:
        md.extend(
            [
                "",
                f"## Nuance Refinements (showing top {min(len(refined), 60)} of {len(refined)})",
                "",
                "| Tier | Domain | Term | Romanized | Docs | Old `26B-A4B` Gloss | New `31B-MTP` Gloss |",
                "|---|---|---|---|---:|---|---|",
            ]
        )
        for r in refined[:60]:
            og = str(r.get("old_gloss") or "").replace("|", "/")[:64]
            ng = str(r.get("new_gloss") or "").replace("|", "/")[:64]
            md.append(
                f"| `{r['tier']}` | `{r['domain']}` | {r['canonical_form']} | `{r.get('new_translit', '')}` | "
                f"{r['doc_count']} | {og} | {ng} |"
            )

    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")


def run_queue(
    *,
    tier: str = "P0",
    model: str = DEFAULT_MODEL,
    limit: int | None = None,
    reexport_fair: bool = False,
) -> int:
    if not QUEUE_JSON.exists():
        build_priority_queue(DB_PATH)
    qdoc = json.loads(QUEUE_JSON.read_text(encoding="utf-8"))
    max_rank = TIER_ORDER.get(tier.upper(), 3) if tier.upper() != "ALL" else 3
    selected = [it for it in qdoc["items"] if TIER_ORDER[it["tier"]] <= max_rank]

    store = RediscoverStore(DB_PATH)
    router = LLMRouter(lemonade_url=DEFAULT_LEMONADE_URL)

    # Filter out clusters already upgraded to dense_verified (100% resumable!)
    pending: list[dict[str, Any]] = []
    already_upgraded = 0
    for it in selected:
        cur = store.get_dossier(int(it["cluster_id"]))
        if cur and classify_ai_model_tier(cur.get("model_used")) == "dense_verified":
            already_upgraded += 1
            continue
        pending.append(it)

    if limit is not None and limit > 0:
        pending = pending[:limit]

    print(
        f"=== [Re-Audit Queue] tier={tier} model={model} | selected={len(selected)} "
        f"already_dense={already_upgraded} pending_now={len(pending)} ===",
        flush=True,
    )
    if pending:
        try:
            avail = router.list_downloaded_models()
        except Exception as exc:
            print(f"[ABORT] Lemonade unreachable at {DEFAULT_LEMONADE_URL}: {exc}", flush=True)
            return 2
        if not avail:
            print(f"[ABORT] Lemonade at {DEFAULT_LEMONADE_URL} returned no models (offline or blocked).", flush=True)
            return 2
    t_start = time.perf_counter()
    consecutive_errors = 0

    for idx, it in enumerate(pending, 1):
        cid = int(it["cluster_id"])
        old_dos = store.get_dossier(cid) or {}
        t0 = time.perf_counter()
        try:
            new_dos = analyze_cluster(
                store,
                router,
                cid,
                model=model,
                include_embeddings=False,
                judge_evolution=False,
            )
            shift_kind, shift_summary = classify_dossier_shift(old_dos, new_dos)
            # Archive the superseded 26B-A4B dossier into Curation Vault on any substantive/nuance shift!
            if old_dos and shift_kind != "CONFIRMED":
                ck = "factual_correction" if shift_kind in ("SUBSTANTIVE_CORRECTION", "FLAGGED_AS_NOISE") else "nuance_added"
                store.archive_dossier_revision(
                    domain=str(it["domain"]),
                    variant_key=str(it["variant_key"]),
                    old_dossier=old_dos,
                    change_kind=ck,
                    change_summary=f"[26B-A4B -> {model}] {shift_summary}",
                )
            rec = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "status": "ok",
                "tier": it["tier"],
                "cluster_id": cid,
                "domain": it["domain"],
                "canonical_form": it["canonical_form"],
                "doc_count": it["doc_count"],
                "old_model": old_dos.get("model_used", it.get("model_used", "")),
                "new_model": new_dos.get("model_used", model),
                "old_gloss": old_dos.get("english_gloss", ""),
                "new_gloss": new_dos.get("english_gloss", ""),
                "new_translit": new_dos.get("transliteration", ""),
                "old_category": old_dos.get("category", ""),
                "new_category": new_dos.get("category", ""),
                "old_mystery": bool(old_dos.get("is_mystery")),
                "new_mystery": bool(new_dos.get("is_mystery")),
                "shift_kind": shift_kind,
                "shift_summary": shift_summary,
                "sec": round(time.perf_counter() - t0, 2),
            }
            with PROGRESS_JSONL.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            consecutive_errors = 0
            print(
                f"  [{idx:4d}/{len(pending)}] [{it['tier']}] {it['domain']:17s} {it['canonical_form']:16s} "
                f"=> {shift_kind:22s} ({rec['sec']:5.1f}s) | {str(rec['new_gloss'])[:58]}",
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
                print("[ABORT] 5 consecutive errors — stopping cleanly (progress saved; re-run to resume).", flush=True)
                _write_progress_report()
                return 1

        if idx % 5 == 0 or idx == len(pending):
            _write_progress_report()

        # Milestone checkpoint: rebuild queue + refresh FAIR v0.3 at tier boundaries (e.g. P2 -> P3) or every 250 items
        next_tier = pending[idx]["tier"] if idx < len(pending) else None
        if reexport_fair and idx < len(pending) and ((next_tier and next_tier != it["tier"]) or idx % 250 == 0):
            _write_progress_report()
            build_priority_queue(DB_PATH)
            print(
                f"\n=== [Milestone Checkpoint @ {idx}/{len(pending)} ({it['tier']} -> {next_tier})] Refreshing FAIR v0.3 ===",
                flush=True,
            )
            subprocess.run([sys.executable, "scripts/export_fair_v03.py"], check=True)

    _write_progress_report()
    build_priority_queue(DB_PATH)
    print(f"\n=== [Re-Audit Queue] Finished {len(pending)} items in {time.perf_counter() - t_start:.1f}s -> {REPORT_MD} ===", flush=True)

    if reexport_fair:
        print("\n=== Re-exporting FAIR Release v0.3 bundle with upgraded model attributions ===", flush=True)
        subprocess.run([sys.executable, "scripts/export_fair_v03.py"], check=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & run Gemma-4-26B-A4B -> Dense 31B priority re-audit queue.")
    parser.add_argument("--build-queue", action="store_true", help="Generate priority queue JSON & Markdown manifest.")
    parser.add_argument("--run", action="store_true", help="Execute re-audit on Lemonade (resumable).")
    parser.add_argument("--tier", choices=["P0", "P1", "P2", "P3", "ALL"], default="P0", help="Highest tier cutoff (cumulative).")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Dense Lemonade MTP model to upgrade with.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on items processed in this invocation.")
    parser.add_argument("--reexport-fair", action="store_true", help="Re-run scripts/export_fair_v03.py after finishing.")
    args = parser.parse_args()

    if args.build_queue or not args.run:
        q = build_priority_queue(DB_PATH)
        print(
            f"[Queue Built] total={q['total_queued']:,} | P0={q['tier_counts'].get('P0', 0)} "
            f"P1={q['tier_counts'].get('P1', 0)} P2={q['tier_counts'].get('P2', 0)} P3={q['tier_counts'].get('P3', 0)} "
            f"-> {QUEUE_MD}"
        )
    if args.run:
        return run_queue(tier=args.tier, model=args.model, limit=args.limit, reexport_fair=args.reexport_fair)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
