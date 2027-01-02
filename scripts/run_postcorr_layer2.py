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
    write_postcorr_bundle,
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
    public_safe: bool = False,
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

    elapsed = round(time.perf_counter() - t0, 2)
    return write_postcorr_bundle(
        res,
        out_dir,
        input_path=input_path,
        vocab_size=vocab_sz,
        elapsed_sec=elapsed,
        max_pages=max_pages,
        tiebreaker_summary=tb_summary,
        include_proposed_tei=include_proposed_tei,
        public_safe=public_safe,
    )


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
    ap.add_argument("--public-safe", action="store_true", help="Strip local filesystem paths for public Zenodo/HF Layer 2 release")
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
        public_safe=args.public_safe,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "confusion_radar"}, ensure_ascii=False, indent=2))
    print("Top radar ops:", summary["confusion_radar"][:8])


if __name__ == "__main__":
    main()
