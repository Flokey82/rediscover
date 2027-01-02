#!/usr/bin/env python3
"""Batch & Watch-Mode Experimental Layer 2 Post-OCR Runner (`postcorr v1.0`) for UB Kassel Alchemica.

Strictly non-destructive: Layer 1 diplomatic transcriptions (`pages_ocr.jsonl`) are NEVER mutated.
For every completed Layer 1 codex (`data/exports/kassel_alchemica/<record_id>/DONE.json`), emits a
standoff Layer 2 overlay under `data/exports/kassel_alchemica/postcorr/<record_id>/`:
  - `postcorr_spans.jsonl`   — standoff diffs with probabilities, edit ops (`human_verified: false`)
  - `translator_hints.txt`   — compact diplomatic-safe reading hints fed to Layer 2 EN/DE translators
  - `search_aliases.json`    — dual-index alias map (Layer 2 corrected -> Layer 1 diplomatic tokens)
  - `confusion_radar.json`   — per-volume top recurring HTR error patterns
  - `POSTCORR_REPORT.md`     — human-readable per-volume summary
  - `DONE.json`              — atomic completion marker

Reuses ONE in-memory `MultiLanguagePostCorrector` (+ Greek `PostCorrector` for Greek alchemical
codices `1385651931289` / `1385652064444`) across all 190 volumes so historical lexicons load once.

Usage:
  .venv\\Scripts\\python.exe scripts/run_kassel_postcorr_batch.py --all-done --watch --target-volumes 190
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.ocr.postcorr import (
    ConfusionModel,
    HistoricalLexicon,
    MultiLanguagePostCorrector,
    PostCorrConfig,
    PostCorrector,
)
from rediscover.ocr.postcorr_bridge import (
    POSTCORR_L2_SCHEMA_VERSION,
    write_postcorr_bundle,
)

EXPORT_ROOT = ROOT / "data/exports/kassel_alchemica"
DEFAULT_OUT = EXPORT_ROOT / "postcorr"
CONF_DIR = ROOT / "data/eval/postcorr_confusions"
CATALOG_FP = ROOT / "data/corpora_htr/kassel_alchemica/catalog_kassel_alchemica.json"

GREEK_RECORDS = {"1385651931289", "1385652064444"}


def _load_catalog_titles() -> dict[str, str]:
    if not CATALOG_FP.exists():
        return {}
    try:
        raw = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
        vols = raw if isinstance(raw, list) else raw.get("volumes", raw.get("records", []))
        return {str(v.get("record_id")): str(v.get("title") or "") for v in vols if v.get("record_id")}
    except Exception:
        return {}


def _build_engines() -> tuple[MultiLanguagePostCorrector, PostCorrector | None]:
    cfg = PostCorrConfig(enable_viterbi_line=True)
    cm_map: dict[str, ConfusionModel] = {}
    default_cm_files = {
        "german": CONF_DIR / "de_kanzlei_gold12.json",
        "french": CONF_DIR / "fr_cremma18_clean.json",
        "italian": CONF_DIR / "it_episearch_18c_hard.json",
        "latin": CONF_DIR / "em_gwalther_humanist.json",
    }
    for prof, fp in default_cm_files.items():
        if fp.exists():
            try:
                cm_map[prof] = ConfusionModel.load(fp)
            except Exception:
                pass
    ml = MultiLanguagePostCorrector(
        default_profile="german",
        confusion_by_profile=cm_map,
        config=cfg,
    )

    grc_pc: PostCorrector | None = None
    try:
        grc_lex = HistoricalLexicon.for_profile("greek", "Byzantine Greek")
        grc_cm_fp = CONF_DIR / "grc_byzren_gold12.json"
        grc_cm = (
            ConfusionModel.load(grc_cm_fp)
            if grc_cm_fp.exists()
            else ConfusionModel.with_priors("greek", language="Byzantine Greek", model_id="greek_byzantine")
        )
        grc_pc = PostCorrector(grc_lex, grc_cm, cfg)
    except Exception as exc:
        print(f"[WARN] Could not initialize Greek PostCorrector: {exc}", flush=True)

    return ml, grc_pc


def _process_volume(
    rid: str,
    title: str,
    out_root: Path,
    ml: MultiLanguagePostCorrector,
    grc_pc: PostCorrector | None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    in_fp = EXPORT_ROOT / rid / "pages_ocr.jsonl"
    vol_out = out_root / rid
    vol_out.mkdir(parents=True, exist_ok=True)

    if rid in GREEK_RECORDS and grc_pc is not None:
        res = grc_pc.scan_pages_jsonl(in_fp)
        grc_lex = getattr(grc_pc, "lex", getattr(grc_pc, "lexicon", None))
        vocab_sz = (len(grc_lex.word_freq) + len(grc_lex.dict_forms)) if grc_lex is not None else 0
    else:
        res = ml.scan_pages_jsonl(in_fp)
        vocab_sz = sum(len(lx.word_freq) + len(lx.dict_forms) for lx in ml._lex_cache.values())

    elapsed = round(time.perf_counter() - t0, 2)
    summary = write_postcorr_bundle(
        res,
        vol_out,
        record_id=rid,
        title=title,
        input_path=in_fp,
        vocab_size=vocab_sz,
        elapsed_sec=elapsed,
        hints_max_items=40,
        hints_min_prob=0.82,
        public_safe=True,
    )
    summary["completed_at"] = datetime.now().isoformat(timespec="seconds")

    # Atomic DONE marker written strictly last
    tmp_done = vol_out / "DONE.json.tmp"
    tmp_done.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_done.replace(vol_out / "DONE.json")
    return summary


def _refresh_corpus_dashboard(out_root: Path, target_volumes: int) -> tuple[int, dict[str, Any]]:
    done_files = sorted(out_root.glob("*/DONE.json"))
    global_ops: Counter[str] = Counter()
    total_tokens = 0
    total_pages = 0
    total_tier_a = 0
    total_tier_b = 0
    total_hints = 0
    rows: list[dict[str, Any]] = []

    for fp in done_files:
        try:
            d = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows.append(d)
        st = d.get("stats") or {}
        total_tokens += int(st.get("total_tokens") or 0)
        total_pages += int(st.get("pages_scanned") or 0)
        total_tier_a += int(d.get("tier_a_count") or 0)
        total_tier_b += int(d.get("tier_b_count") or 0)
        total_hints += int(d.get("translator_hint_count") or 0)
        for op_row in d.get("confusion_radar") or []:
            global_ops[str(op_row["op"])] += int(op_row["count"])

    radar_payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "volumes_done": len(rows),
        "target_volumes": target_volumes,
        "total_pages": total_pages,
        "total_tokens": total_tokens,
        "total_tier_a": total_tier_a,
        "total_tier_b": total_tier_b,
        "total_translator_hints": total_hints,
        "top_confusion_ops": [{"op": k, "count": v} for k, v in global_ops.most_common(40)],
    }
    tmp_radar = out_root / "CORPUS_CONFUSION_RADAR.json.tmp"
    tmp_radar.write_text(json.dumps(radar_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_radar.replace(out_root / "CORPUS_CONFUSION_RADAR.json")

    md = [
        "# UB Kassel ORKA *Alchemica* — Layer 2 Post-OCR (`postcorr v1.0`) Status",
        "",
        f"- **Updated:** `{radar_payload['updated_at']}`",
        f"- **Volumes Scanned:** **`{len(rows)} / {target_volumes}`** · **Pages:** `{total_pages:,}` · **Tokens:** `{total_tokens:,}`",
        f"- **Tier-A Proposals:** `{total_tier_a:,}` · **Tier-B Proposals:** `{total_tier_b:,}` · **Translator Hints Emitted:** `{total_hints:,}`",
        "",
        "## Corpus-Wide HTR Failure Radar (`kassel_alchemica_v5` Top 20 Ops)",
        "",
        "| Edit Op | Count |",
        "|---|---:|",
    ]
    for op_row in radar_payload["top_confusion_ops"][:20]:
        md.append(f"| `{op_row['op']}` | {op_row['count']:,} |")
    md.extend([
        "",
        "## Recent Completed Volumes",
        "",
        "| Record ID | Pages | Tokens | Tier-A | Tier-B | Hints | Time (s) | Title |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for d in sorted(rows, key=lambda x: x.get("completed_at", ""), reverse=True)[:35]:
        st = d.get("stats") or {}
        md.append(
            f"| `{d['record_id']}` | {st.get('pages_scanned', 0)} | {st.get('total_tokens', 0):,} | "
            f"{d.get('tier_a_count', 0)} | {d.get('tier_b_count', 0)} | {d.get('translator_hint_count', 0)} | "
            f"{d.get('elapsed_sec', 0):.1f} | {(d.get('title') or '')[:65]} |"
        )
    tmp_md = out_root / "STATUS_POSTCORR.md.tmp"
    tmp_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    tmp_md.replace(out_root / "STATUS_POSTCORR.md")
    return len(rows), radar_payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch & watch-mode Layer 2 postcorr v1.0 runner for Kassel Alchemica")
    ap.add_argument("--records", nargs="*", help="Specific record_ids to process")
    ap.add_argument("--all-done", action="store_true", help="Process all volumes with Layer 1 DONE.json")
    ap.add_argument("--watch", action="store_true", help="Keep polling for newly completed Layer 1 volumes")
    ap.add_argument("--poll-sec", type=int, default=30)
    ap.add_argument("--target-volumes", type=int, default=190)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    out_root = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    titles = _load_catalog_titles()

    print("[POSTCORR] Initializing MultiLanguagePostCorrector + Greek engine...", flush=True)
    ml, grc_pc = _build_engines()
    print("[POSTCORR] Engines ready.", flush=True)

    while True:
        if args.records:
            candidates = list(args.records)
        elif args.all_done:
            candidates = sorted(p.parent.name for p in EXPORT_ROOT.glob("*/DONE.json"))
        else:
            ap.error("Specify --records or --all-done")

        pending = [
            rid
            for rid in candidates
            if (
                not (out_root / rid / "DONE.json").exists()
                or not (out_root / rid / "manifest.json").exists()
                or not (out_root / rid / "layer2_pages_patched.jsonl").exists()
            )
            and (EXPORT_ROOT / rid / "pages_ocr.jsonl").exists()
        ]

        if pending:
            print(f"[POSTCORR] Found {len(pending)} pending volumes (ready L1={len(candidates)})...", flush=True)
            for idx, rid in enumerate(pending, 1):
                try:
                    s = _process_volume(rid, titles.get(rid, ""), out_root, ml, grc_pc)
                    print(
                        f"  [{idx}/{len(pending)}] {rid} | {s['language']} | "
                        f"TierA={s['tier_a_count']} TierB={s['tier_b_count']} Hints={s['translator_hint_count']} | {s['elapsed_sec']:.1f}s",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"  [ERR] {rid}: {exc}", flush=True)
                if idx % 5 == 0 or idx == len(pending):
                    n_done, _ = _refresh_corpus_dashboard(out_root, args.target_volumes)
                    print(f"[POSTCORR] Progress: {n_done}/{args.target_volumes} volumes scanned.", flush=True)

        n_done, _ = _refresh_corpus_dashboard(out_root, args.target_volumes)
        if not args.watch:
            print(f"[POSTCORR DONE] {n_done}/{args.target_volumes} volumes complete.", flush=True)
            return 0
        if n_done >= args.target_volumes:
            print(f"[POSTCORR ALL COMPLETE] Reached target {n_done}/{args.target_volumes} volumes! Exiting cleanly.", flush=True)
            return 0
        time.sleep(max(5, args.poll_sec))


if __name__ == "__main__":
    raise SystemExit(main())
