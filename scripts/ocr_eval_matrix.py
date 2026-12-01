"""CLI runner for the Rediscover Stratified OCR Evaluation Matrix (`OCR_ROADMAP.md`).

Examples:
  # 1. Build a strictly held-out Genizah stratified pack from local scans
  .venv\\Scripts\\python.exe scripts\\ocr_eval_matrix.py build-genizah --pack genizah_heldout --max-items 15

  # 2. Run stratified evaluation comparing raw Kraken vs Stage 0->4 Escalation Ladder
  .venv\\Scripts\\python.exe scripts\\ocr_eval_matrix.py eval --pack genizah_heldout --engines raw_kraken,escalation_kraken
"""
from __future__ import annotations

import argparse
from pathlib import Path

from rediscover.ocr.eval_matrix import (
    audit_pack_and_run,
    build_custom_dir_pack,
    build_genizah_stratified_pack,
    evaluate_pack,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stratified OCR Evaluation Matrix & Low-Certainty Triage CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bg = sub.add_parser("build-genizah", help="Build leak-free held-out Cairo Genizah stratified pack")
    p_bg.add_argument("--pack", default="genizah_local_heldout")
    p_bg.add_argument("--max-items", type=int, default=20)
    p_bg.add_argument("--data-root", type=Path, default=Path("data"))

    p_bc = sub.add_parser("build-dir", help="Build custom gold pack from folder of paired <stem>.jpg + <stem>.txt")
    p_bc.add_argument("--source-dir", type=Path, required=True)
    p_bc.add_argument("--pack", required=True)
    p_bc.add_argument("--script", required=True)
    p_bc.add_argument("--language", required=True)
    p_bc.add_argument("--region", default="Unknown")
    p_bc.add_argument("--century", default="undated")
    p_bc.add_argument("--data-root", type=Path, default=Path("data"))

    p_ev = sub.add_parser("eval", help="Run stratified evaluation across one or more engines")
    p_ev.add_argument("--pack", required=True)
    p_ev.add_argument("--engines", default="raw_kraken,escalation_kraken", help="Comma-separated: raw_kraken,escalation_kraken,lemonade_vision")
    p_ev.add_argument("--kraken-preset", default="", help="Optional explicit Kraken preset override (e.g. hebrew_genizah_ft, hebrew_biblia)")
    p_ev.add_argument("--max-items", type=int, default=20)
    p_ev.add_argument("--run-id", default="")
    p_ev.add_argument("--data-root", type=Path, default=Path("data"))

    p_au = sub.add_parser("audit", help="Auto-inspect eval pack & low-certainty items for wrong script / wrong folio / join contamination")
    p_au.add_argument("--pack", required=True)
    p_au.add_argument("--run-id", default="", help="Optional saved run_id to cross-reference OCR confidence & lex3")
    p_au.add_argument("--probe-alt-script", action="store_true", help="Run opposite-script Kraken probe on low-certainty Hebrew/Arabic items")
    p_au.add_argument("--data-root", type=Path, default=Path("data"))

    args = ap.parse_args()
    if args.cmd == "build-genizah":
        m = build_genizah_stratified_pack(data_root=args.data_root, pack_id=args.pack, max_items=args.max_items)
        print(f"Built pack `{m['pack_id']}` with {m['item_count']} strictly held-out folios (excluded {m['excluded_training_pgpids']} FT training scans).", flush=True)
        for it in m["items"]:
            print(f"  - {it['item_id']:10s} | {it['script']:6s} | {it['region']:18s} | {it['century']:11s} | {it['shelfmark']}", flush=True)
    elif args.cmd == "build-dir":
        m = build_custom_dir_pack(
            source_dir=args.source_dir,
            pack_id=args.pack,
            script=args.script,
            language=args.language,
            region=args.region,
            century=args.century,
            data_root=args.data_root,
        )
        print(f"Built custom pack `{m['pack_id']}` with {m['item_count']} items.", flush=True)
    elif args.cmd == "eval":
        engs = [e.strip() for e in args.engines.split(",") if e.strip()]
        res = evaluate_pack(
            args.pack,
            engines=engs,
            kraken_preset=args.kraken_preset.strip() or None,
            max_items=args.max_items,
            data_root=args.data_root,
            run_id=args.run_id.strip() or None,
        )
        print(f"\n=== EVAL MATRIX COMPLETE: {res['run_id']} ===", flush=True)
        for e, s in res["engine_summary"].items():
            print(
                f"  {e:18s} | N={s['n']:2d} | tri_f1={s['mean_tri_f1']:.3f} | skel_cer={s['mean_skel_cer']:.3f} "
                f"| word_prec={s['mean_word_prec']*100:4.1f}% | word_rec={s['mean_word_rec']*100:4.1f}% "
                f"| GT_hits={s['total_gt_word_hits']:4d} | rho={s['lex3_gt_spearman']} | {s['mean_sec']:4.1f}s/p | {s['decision_gate']}",
                flush=True,
            )
        print(f"  Low-certainty failures logged: {len(res['low_certainty'])} -> data/eval/matrix/{res['run_id']}_low_certainty.jsonl", flush=True)
        print(f"  Markdown report saved: data/eval/matrix/{res['run_id']}_report.md", flush=True)
    elif args.cmd == "audit":
        rep = audit_pack_and_run(
            args.pack,
            run_id=args.run_id.strip() or None,
            data_root=args.data_root,
            probe_alt_script=args.probe_alt_script,
        )
        print(
            f"\n=== HYGIENE AUDIT: pack={rep['pack_id']} (run={rep['run_id'] or 'none'}) "
            f"| clean={rep['clean_items']}/{rep['total_items']} | flagged={rep['flagged_items']} ===",
            flush=True,
        )
        for f in rep["flagged"]:
            print(f"  [FLAG] {f['item_id']:24s} | {f['shelfmark']:28s} | {', '.join(f['issues'])} | {f['details']}", flush=True)


if __name__ == "__main__":
    main()
