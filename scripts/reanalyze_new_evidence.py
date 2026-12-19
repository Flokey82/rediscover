"""Re-analyze substantive unmatched dossiers that genuinely gained NEW evidence
(new witness manuscripts from Genizah / MS 426 / Hippocrates / DDbDP papyri,
new explicit multilingual synonyms, or new cross-lingual bridges) on dense
`Gemma-4-31B-it-MTP-GGUF` (`disable_thinking=True`), preserving meaningful
evolution diffs in `dossier_revisions` and refreshing FAIR Release v0.3.

Excludes pure `dict_status`-only changes (e.g. `unattested -> in_classical_dict`
or `unattested -> ocr_artifact`).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd() / "src"))
sys.path.insert(0, str(Path.cwd() / "scripts"))

from rediscover.core.llm.client import DEFAULT_LEMONADE_URL, LLMRouter
from rediscover.core.llm.dossier import analyze_cluster
from rediscover.core.memory import compute_batch_staleness
from rediscover.core.store import RediscoverStore

from reaudit_26b_queue import classify_dossier_shift

DB_PATH = Path("data/rediscover.db")
PROGRESS_JSONL = Path("data/eval/new_evidence_reanalysis_progress.jsonl")
REPORT_MD = Path("data/eval/new_evidence_reanalysis_report.md")
DEFAULT_MODEL = "Gemma-4-31B-it-MTP-GGUF"
ALL_DOMAINS = ("arabic_premodern", "greek_ancient", "latin_medieval", "sanskrit_ayurveda")


def _has_real_new_evidence(reasons: list[str]) -> bool:
    for r in reasons:
        rl = r.lower()
        if rl.startswith("dict:") or rl == "pre-snapshot dossier":
            continue
        if any(k in rl for k in ("manuscript", "genizah", "ocr scan", "ocr manuscript", "papyr", "first1k", "cookbook", "synonym", "bridge")):
            return True
    return False


def collect_targets(store: RediscoverStore) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []
    for dom in ALL_DOMAINS:
        res = compute_batch_staleness(store, domain=dom, limit=None)
        for it in res.get("items") or []:
            ds = str(it.get("dict_status") or "")
            if ds not in ("unattested", "dozy_only", "unrecorded_variant"):
                continue
            reasons = [str(r) for r in (it.get("reasons") or [])]
            if not _has_real_new_evidence(reasons):
                continue
            targets.append(
                {
                    "cluster_id": int(it["cluster_id"]),
                    "domain": dom,
                    "variant_key": str(it["variant_key"]),
                    "canonical_form": str(it["canonical_form"]),
                    "dict_status": ds,
                    "is_legacy": bool(it.get("is_legacy")),
                    "score": int(it.get("staleness_score") or it.get("score") or 0),
                    "reasons": reasons,
                }
            )
    targets.sort(key=lambda x: (not x["is_legacy"], x["score"], x["cluster_id"]), reverse=True)
    return targets


def _write_report() -> None:
    if not PROGRESS_JSONL.exists():
        return
    rows = [json.loads(ln) for ln in PROGRESS_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ok = [r for r in rows if r.get("status") == "ok"]
    err = [r for r in rows if r.get("status") != "ok"]
    shifts = Counter(r.get("shift_kind", "?") for r in ok)
    by_dom = Counter(r.get("domain", "?") for r in ok)

    lines = [
        "# New-Evidence Re-Analysis Report (`Gemma-4-31B-it-MTP-GGUF`)",
        "",
        f"- **Updated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Completed:** `{len(ok)}` (`{len(err)}` errors) — Domains: `{json.dumps(dict(by_dom))}`",
        f"- **Evolution Outcomes:** `CONFIRMED`: **{shifts.get('CONFIRMED', 0)}** · `NUANCE_REFINED`: **{shifts.get('NUANCE_REFINED', 0)}** · `SUBSTANTIVE_CORRECTION`: **{shifts.get('SUBSTANTIVE_CORRECTION', 0)}** · `FLAGGED_AS_NOISE`: **{shifts.get('FLAGGED_AS_NOISE', 0)}**",
        "",
        "## Re-Analyzed Entries With Genuine New Evidence",
        "",
        "| Domain | Term | Romanization | New Evidence Trigger | Shift | Updated `31B-MTP` English Gloss |",
        "|---|---|---|---|---|---|",
    ]
    for r in ok:
        trig = ", ".join(r.get("reasons") or [])[:70].replace("|", "/")
        gl = str(r.get("new_gloss") or "").replace("|", "/")[:85]
        tr = str(r.get("new_translit") or "").replace("|", "/")[:35]
        lines.append(
            f"| `{r['domain']}` | {r['canonical_form']} | `{tr}` | {trig} | **{r.get('shift_kind', '')}** | {gl} |"
        )
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Re-analyze substantive unmatched dossiers with genuine new evidence.")
    ap.add_argument("--dry-run", action="store_true", help="List targets without running LLM.")
    ap.add_argument("--run", action="store_true", help="Execute re-analysis on Lemonade.")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--reexport-fair", action="store_true")
    args = ap.parse_args()

    store = RediscoverStore(DB_PATH)
    try:
        targets = collect_targets(store)
        print(
            f"=== [New-Evidence Re-Analysis] targets={len(targets)} | "
            f"domains={dict(Counter(t['domain'] for t in targets))} ===",
            flush=True,
        )
        if args.dry_run or not args.run:
            for t in targets[:25]:
                print(f"  {t['domain']:17s} {t['canonical_form']:16s} [{t['dict_status']:10s}] {t['reasons']}")
            return 0

        router = LLMRouter(lemonade_url=DEFAULT_LEMONADE_URL)
        avail = router.list_downloaded_models()
        if not avail:
            print(f"[ABORT] Lemonade unreachable at {DEFAULT_LEMONADE_URL}", flush=True)
            return 2

        t_start = time.perf_counter()
        consecutive_errors = 0
        for idx, t in enumerate(targets, 1):
            cid = int(t["cluster_id"])
            old_dos = store.get_dossier(cid) or {}
            t0 = time.perf_counter()
            try:
                new_dos = analyze_cluster(
                    store,
                    router,
                    cid,
                    model=args.model,
                    include_embeddings=False,
                    judge_evolution=False,
                )
                shift_kind, shift_summary = classify_dossier_shift(old_dos, new_dos)
                if old_dos and shift_kind != "CONFIRMED":
                    ck = "factual_correction" if shift_kind in ("SUBSTANTIVE_CORRECTION", "FLAGGED_AS_NOISE") else "nuance_added"
                    store.archive_dossier_revision(
                        domain=t["domain"],
                        variant_key=t["variant_key"],
                        old_dossier=old_dos,
                        change_kind=ck,
                        change_summary=f"[New Evidence: {', '.join(t['reasons'])}] {shift_summary}",
                    )
                rec = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "status": "ok",
                    "cluster_id": cid,
                    "domain": t["domain"],
                    "canonical_form": t["canonical_form"],
                    "reasons": t["reasons"],
                    "shift_kind": shift_kind,
                    "shift_summary": shift_summary,
                    "old_gloss": old_dos.get("english_gloss", ""),
                    "new_gloss": new_dos.get("english_gloss", ""),
                    "new_translit": new_dos.get("transliteration", ""),
                    "sec": round(time.perf_counter() - t0, 2),
                }
                with PROGRESS_JSONL.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                consecutive_errors = 0
                print(
                    f"  [{idx:3d}/{len(targets)}] {t['domain']:17s} {t['canonical_form']:16s} "
                    f"=> {shift_kind:22s} ({rec['sec']:5.1f}s) | {str(rec['new_gloss'])[:52]}",
                    flush=True,
                )
            except Exception as exc:
                consecutive_errors += 1
                with PROGRESS_JSONL.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(), "status": "error", "cluster_id": cid, "canonical_form": t["canonical_form"], "error": str(exc)}, ensure_ascii=False) + "\n")
                print(f"  [{idx:3d}/{len(targets)}] ERROR {t['canonical_form']}: {exc}", flush=True)
                if consecutive_errors >= 5:
                    print("[ABORT] 5 consecutive errors — stopping cleanly.", flush=True)
                    _write_report()
                    return 1
            if idx % 5 == 0 or idx == len(targets):
                _write_report()
        print(f"\n=== [New-Evidence Re-Analysis] Finished {len(targets)} items in {time.perf_counter() - t_start:.1f}s -> {REPORT_MD} ===", flush=True)
    finally:
        store.close()

    if args.reexport_fair:
        subprocess.run([sys.executable, "scripts/export_fair_v03.py"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
