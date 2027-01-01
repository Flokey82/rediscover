"""CLI runner for Experimental Layer 2 Semi-Deterministic Post-OCR Correction (v1.0).

Scans a Layer 1 diplomatic transcription (`.ocr.json`, `pages_ocr.jsonl`, or `.txt`)
and emits a strictly non-destructive Layer 2 standoff package:
  - `postcorr_spans.jsonl`   — standoff diffs with probabilities, ops, char_conf, bbox, tiebreaker metadata (`human_verified: false`)
  - `layer2_reading.txt`     — Tier-A (+ optional AI-verified) corrected reading view (Layer 1 diplomatic text stays untouched)
  - `layer2_choice.tei.xml`  — TEI `<choice>` (`<sic>/<corr>` + `<abbr>/<expan>`) edition
  - `translator_hints.txt`   — diplomatic-safe glossary hints for Layer 2 EN/DE translators
  - `search_aliases.json`    — dual-index alias map (Layer 2 corrected -> Layer 1 diplomatic witnesses)
  - `confusion_radar.json`   — aggregated top recurring HTR error patterns (diagnostic radar)
  - `POSTCORR_REPORT.md`     — human-readable summary with sample Tier-A, AI-verified, & Tier-B proposals

Examples:
  # Single-language .ocr.json with live char confidences
  .venv\\Scripts\\python.exe scripts/run_postcorr_layer2.py \\
      --input data/ocr/Wellcome_MS_Arabic_9_Aminiyya.ocr.json \\
      --script arabic --language "Classical Arabic" \\
      --confusion data/eval/postcorr_confusions/ar_agapet_hard.json \\
      --out data/eval/postcorr_pilots/wellcome_ms9

  # Multilingual archival campaign with automatic per-page language routing
  .venv\\Scripts\\python.exe scripts/run_postcorr_layer2.py \\
      --input data/exports/fuggerzeitungen_cod8949_full/pages_ocr.jsonl \\
      --script german --auto-route-lang --max-pages 40 \\
      --out data/eval/postcorr_pilots/fugger_cod8949_multilang
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rediscover.ocr.postcorr import (
    ConfusionModel,
    HistoricalLexicon,
    MultiLanguagePostCorrector,
    PostCorrConfig,
    PostCorrector,
)
from rediscover.ocr.postcorr_bridge import (
    build_search_alias_map,
    build_translator_glossary_hint,
)
from rediscover.ocr.postcorr_tiebreaker import resolve_tier_b_spans


def run_pilot(
    input_path: Path,
    out_dir: Path,
    script: str,
    language: str = "",
    model_id: str = "generic",
    confusion_path: Path | None = None,
    max_pages: int | None = None,
    auto_route_lang: bool = False,
    enable_viterbi: bool = True,
    tiebreak: bool = False,
    tiebreak_model: str | None = None,
    tiebreak_max: int = 15,
    tiebreak_vision: bool = True,
    include_proposed_tei: bool = False,
) -> dict:
    t0 = time.perf_counter()
    cfg = PostCorrConfig(enable_viterbi_line=enable_viterbi)
    name_low = input_path.name.lower()

    if auto_route_lang and name_low.endswith(".jsonl"):
        cm_map: dict[str, ConfusionModel] = {}
        conf_dir = Path("data/eval/postcorr_confusions")
        default_cm_files = {
            "german": conf_dir / "de_kanzlei_gold12.json",
            "french": conf_dir / "fr_cremma18_clean.json",
            "italian": conf_dir / "it_episearch_18c_hard.json",
            "latin": conf_dir / "em_gwalther_humanist.json",
        }
        for prof, fp in default_cm_files.items():
            if fp.exists():
                try:
                    cm_map[prof] = ConfusionModel.load(fp)
                except Exception:
                    pass
        ml = MultiLanguagePostCorrector(
            default_profile=script,
            confusion_by_profile=cm_map,
            config=cfg,
        )
        res = ml.scan_pages_jsonl(input_path, max_pages=max_pages)
        vocab_sz = sum(len(lx.word_freq) + len(lx.dict_forms) for lx in ml._lex_cache.values())
    else:
        lex = HistoricalLexicon.for_profile(script, language)
        if confusion_path and confusion_path.exists():
            cm = ConfusionModel.load(confusion_path)
        else:
            hv_fp = Path("data/eval/postcorr_confusions") / f"human_verified_{lex.profile}.json"
            cm = (
                ConfusionModel.load(hv_fp)
                if hv_fp.exists()
                else ConfusionModel.with_priors(script, language=language or script, model_id=model_id)
            )
        pc = PostCorrector(lex, cm, cfg)
        if name_low.endswith(".ocr.json") or name_low.endswith(".json"):
            res = pc.scan_ocr_json(input_path, max_pages=max_pages)
        elif name_low.endswith(".jsonl"):
            res = pc.scan_pages_jsonl(input_path, max_pages=max_pages)
        else:
            res = pc.scan_text(input_path.read_text(encoding="utf-8", errors="replace"))
        vocab_sz = len(lex.word_freq) + len(lex.dict_forms)

    tb_summary = None
    if tiebreak:
        tb_summary = resolve_tier_b_spans(
            res,
            model=tiebreak_model,
            use_vision_crops=tiebreak_vision,
            max_spans=tiebreak_max,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "postcorr_spans.jsonl").write_text(res.to_jsonl() + "\n", encoding="utf-8")
    (out_dir / "layer2_reading.txt").write_text(res.layer2_reading_text, encoding="utf-8")
    (out_dir / "layer2_choice.tei.xml").write_text(
        "<text><body><p>\n" + res.to_tei_choice_lines(include_proposed=include_proposed_tei) + "\n</p></body></text>\n",
        encoding="utf-8",
    )

    hints_txt = build_translator_glossary_hint(res)
    (out_dir / "translator_hints.txt").write_text(hints_txt + ("\n" if hints_txt else ""), encoding="utf-8")
    aliases = build_search_alias_map(res, include_proposed=False)
    (out_dir / "search_aliases.json").write_text(json.dumps(aliases, ensure_ascii=False, indent=2), encoding="utf-8")

    radar = res.confusion_radar(limit=25)
    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "input": str(input_path),
        "profile": res.profile,
        "language": res.language,
        "model_id": res.model_id,
        "human_verified": False,
        "elapsed_sec": elapsed,
        "lexicon_vocab": vocab_sz,
        "search_alias_terms": len(aliases),
        "stats": res.stats,
        "tiebreaker": tb_summary,
        "confusion_radar": radar,
    }
    (out_dir / "confusion_radar.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    tier_a = [sp for sp in res.spans if sp.tier in {"auto_high", "auto_high_ai_verified"}]
    tier_b = [sp for sp in res.spans if sp.tier == "proposed"]

    md = [
        f"# Experimental Layer 2 Post-OCR Report (`v1.0`) — `{input_path.name}`",
        "",
        "> **Status:** Experimental Layer 2 standoff overlay (`human_verified: false`). Layer 1 diplomatic transcription untouched.",
        "",
        f"- **Profile / Language:** `{res.profile}` / `{res.language}`",
        f"- **Lexicon Vocab (non-OCR):** `{vocab_sz:,}` forms · **Search Alias Terms:** `{len(aliases)}`",
        f"- **Pages / Lines Scanned:** `{res.stats.get('pages_scanned', '-')}` pages · `{res.stats.get('lines_scanned', '-')}` lines (`{res.stats.get('lines_with_char_conf', 0)}` with live char confidence)",
        f"- **Tokens Scanned:** `{res.stats.get('total_tokens', 0):,}`",
        f"- **Tier A (`auto_high` / `ai_verified`):** `{len(tier_a)}` · **Tier B (`proposed`):** `{len(tier_b)}` · **Runtime:** `{elapsed:.2f}s`",
    ]
    if tb_summary:
        md.append(
            f"- **Closed-Set Tie-Breaker (`{tb_summary.get('model_used', '')}`):** "
            f"evaluated=`{tb_summary['evaluated']}` · promoted=`{tb_summary['promoted_ai_verified']}` · "
            f"kept_orig=`{tb_summary['kept_original']}` · abstained=`{tb_summary['abstained']}` · "
            f"vision_crops=`{tb_summary['vision_crops_used']}`"
        )
    md.extend(["", "## HTR Failure Radar (Top Recurring Edit Ops)", "", "| Edit Op | Count |", "|---|---:|"])
    for row in radar[:15]:
        md.append(f"| `{row['op']}` | {row['count']} |")

    md.append("\n## Sample Tier-A (`auto_high` & `auto_high_ai_verified`) Proposals\n")
    md.append("| Page | Route | Tier | Action | Diplomatic (L1) | Proposed (L2) | Prob | Mean Conf | Ops / Tie-Breaker |")
    md.append("|---:|---|---|---|---|---|---:|---:|---|")
    for sp in tier_a[:30]:
        ops = ", ".join(sp.candidates[0].ops) if sp.candidates else ""
        if sp.tiebreaker_verdict:
            ops = f"{ops} [AI: {sp.tiebreaker_verdict}]".strip()
        mc = f"{sp.mean_char_conf:.2f}" if sp.mean_char_conf is not None else "—"
        md.append(
            f"| {sp.page_num if sp.page_num is not None else '—'} | `{sp.routed_profile or res.profile}` | `{sp.tier}` | "
            f"`{sp.action}` | `{sp.original}` | `{sp.best_text}` | {sp.probability:.2f} | {mc} | `{ops}` |"
        )

    md.append("\n## Sample Tier-B (`proposed` & `abbrev`) Candidates\n")
    md.append("| Page | Route | Action | Diplomatic (L1) | Top Candidates (Prob) | Mean Conf |")
    md.append("|---:|---|---|---|---|---:|")
    for sp in tier_b[:25]:
        cstr = " / ".join(f"`{c.text}` ({c.probability:.2f})" for c in sp.candidates[:3])
        mc = f"{sp.mean_char_conf:.2f}" if sp.mean_char_conf is not None else "—"
        md.append(
            f"| {sp.page_num if sp.page_num is not None else '—'} | `{sp.routed_profile or res.profile}` | "
            f"`{sp.action}` | `{sp.original}` | {cstr} | {mc} |"
        )

    (out_dir / "POSTCORR_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Experimental Layer 2 Post-OCR Correction (v1.0).")
    ap.add_argument("--input", required=True, type=Path, help="Input .ocr.json, pages_ocr.jsonl, or .txt file")
    ap.add_argument("--out", required=True, type=Path, help="Output directory for Layer 2 standoff artifacts")
    ap.add_argument("--script", required=True, help="Default script/profile (german, latin, greek, arabic, hebrew, syriac, french, italian, ...)")
    ap.add_argument("--language", default="", help="Language label")
    ap.add_argument("--model-id", default="generic", help="HTR model identifier")
    ap.add_argument("--confusion", type=Path, default=None, help="Optional saved ConfusionModel JSON path")
    ap.add_argument("--max-pages", type=int, default=None, help="Optional page limit")
    ap.add_argument("--auto-route-lang", action="store_true", help="Automatically route each page in multilingual pages_ocr.jsonl")
    ap.add_argument("--no-viterbi", action="store_true", help="Disable line-level Viterbi refinement")
    ap.add_argument("--tiebreak", action="store_true", help="Run closed-set local Lemonade VLM/LLM tie-breaker on Tier-B spans")
    ap.add_argument("--tiebreak-model", default=None, help="Optional Lemonade model override for tie-breaking")
    ap.add_argument("--tiebreak-max", type=int, default=15, help="Max Tier-B spans to send to tie-breaker")
    ap.add_argument("--no-vision", action="store_true", help="Disable bbox image crops during tie-breaking (text-only)")
    ap.add_argument("--include-proposed-tei", action="store_true", help="Include Tier-B proposals in TEI <choice>")
    args = ap.parse_args()

    summary = run_pilot(
        input_path=args.input,
        out_dir=args.out,
        script=args.script,
        language=args.language,
        model_id=args.model_id,
        confusion_path=args.confusion,
        max_pages=args.max_pages,
        auto_route_lang=args.auto_route_lang,
        enable_viterbi=not args.no_viterbi,
        tiebreak=args.tiebreak,
        tiebreak_model=args.tiebreak_model,
        tiebreak_max=args.tiebreak_max,
        tiebreak_vision=not args.no_vision,
        include_proposed_tei=args.include_proposed_tei,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "confusion_radar"}, ensure_ascii=False, indent=2))
    print("Top radar ops:", summary["confusion_radar"][:8])


if __name__ == "__main__":
    main()
