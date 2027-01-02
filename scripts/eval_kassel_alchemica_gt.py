#!/usr/bin/env python3
"""Exact Visual Ground-Truth General-CER + Alchemical/Apothecary Symbol Recall Evaluator for Kassel Phase 1.

Matches benchmark model predictions from `data/eval/kassel_alchemica_qc/benchmark_results.json`
against manually verified diplomatic ground-truth lines read directly from the high-res Kassel
Phase 0 scans (zero LLM / zero OCR circularity!), measuring BOTH:
  1. General diplomatic text CER (%), AND
  2. Strict Unicode Alchemical & Apothecary Symbol Recall (hits / total ground-truth symbols) +
     exact per-symbol failure diagnosis (what each model hallucinated or dropped in place of `☉ ☿ ♀ 🜂 🜄 🜍 🜔 🜖 ℞ ℔ ℥ ʒ`).
"""
from __future__ import annotations

import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
QC_DIR = ROOT / "data/eval/kassel_alchemica_qc"
BENCH_JSON = QC_DIR / "benchmark_results.json"
OUT_MD = QC_DIR / "SYMBOL_RECALL_AND_CER_READOUT.md"
OUT_JSON = QC_DIR / "symbol_recall_and_cer.json"

ALCH_APOTH_SYMS = set("☉☽☾☿♀♂♃♄🜁🜂🜃🜄🜍🜔🜕🜖🜗🜊🝆🜹✶♁♉℞℥ʒ℈℔")

# Manually verified diplomatic ground-truth anchor lines read directly from our high-res Phase 0 JPEGs.
# Each entry: (sample_id, line_hint_substring_or_index_range, gt_text, category)
# Note: matched to the closest predicted line on that page by normalized character similarity so small
# BLLA line-order differences never distort CER!
VISUAL_GT_LINES: list[dict[str, Any]] = [
    # --- A2: Moritz 1604 Lab Diary (Latin + ultra-dense planetary/alchemical/apothecary symbols) ---
    {"sample_id": "A2_lab_diary_1604_p015", "cat": "alch_symbol_latin", "gt": "A ☉ et ☿ 🜄 abstraximus quarto."},
    {"sample_id": "A2_lab_diary_1604_p015", "cat": "alch_symbol_latin", "gt": "A Nepenthe Sp.+ recenter per B.M. separavimus."},
    {"sample_id": "A2_lab_diary_1604_p015", "cat": "alch_symbol_latin", "gt": "🜔 usto pulverato ℥j ss. 🜊 R. affudimus, et in lento calore"},
    {"sample_id": "A2_lab_diary_1604_p015", "cat": "alch_symbol_latin", "gt": "21. Sp. Terebinth. à nova tinct. 🜍is in B.S. separavimus."},
    {"sample_id": "A2_lab_diary_1604_p015", "cat": "alch_symbol_latin", "gt": "Sp.+ cum resina 🜍is prima, adhuc digessimus."},
    {"sample_id": "A2_lab_diary_1604_p015", "cat": "alch_symbol_latin", "gt": "Sp.+ cum resina 🜔, in lento calore detinuimus."},
    {"sample_id": "A2_lab_diary_1604_p015", "cat": "alch_symbol_latin", "gt": "A ☉ et ☿ 🜄 jam quinto separavimus."},
    {"sample_id": "A2_lab_diary_1604_p015", "cat": "alch_symbol_latin", "gt": "Ex 🜄. ℔.j. ss. et ✶ ℥vj. R. confecimus."},
    {"sample_id": "A2_lab_diary_1604_p015", "cat": "alch_symbol_latin", "gt": "A tinctura 🜍is Sp. tereb. de novo abstraximus."},
    {"sample_id": "A2_lab_diary_1604_p015", "cat": "alch_symbol_latin", "gt": "🜔 usto 🜊 R. ℥ij. affudimus et in digestione locavimus."},

    # --- D1: Benedictus Figulus Spagyric Recipes (MERCURIUS DULCIS — bilingual Latin/German + ℞ ☿ ℔ 🜔 🜖 ♉) ---
    {"sample_id": "D1_figulus_spag_p012", "cat": "general_latin", "gt": "per se, tunc erit fixus, & est SINGU"},
    {"sample_id": "D1_figulus_spag_p012", "cat": "alch_symbol_latin", "gt": "dropem vel in ariete, sive Capricorno, sive ♉°."},
    {"sample_id": "D1_figulus_spag_p012", "cat": "general_latin", "gt": "MERCURIUS DULCIS."},
    {"sample_id": "D1_figulus_spag_p012", "cat": "alch_symbol_latin", "gt": "℞ ☿m purgatum cum lixivio ex Cinerib"},
    {"sample_id": "D1_figulus_spag_p012", "cat": "alch_symbol_latin", "gt": "sublimationem. ℞. istius ☿ij. ℔.j. 🜔is lu"},
    {"sample_id": "D1_figulus_spag_p012", "cat": "alch_symbol_latin", "gt": "bificati 🜖is, Aluminis Rochi. ana ℔.ij. Misce"},
    {"sample_id": "D1_figulus_spag_p012", "cat": "alch_symbol_latin", "gt": "aequali pondere ☿, ut decet, & est Magnum"},
    {"sample_id": "D1_figulus_spag_p012", "cat": "alch_symbol_latin", "gt": "Rubicundissimi coloris ☿us. Calcinetr s"},
    {"sample_id": "D1_figulus_spag_p012", "cat": "alch_symbol_latin", "gt": "fiat fixus in Furno Philosophorum ☿us"},

    # --- D4 & D5: Chemical Recipes & Symbol Key (🜂 fire, ☉ gold, 🜍 sulfur, ☿ mercury, ℞) ---
    {"sample_id": "D4_chem_rezepte_p010", "cat": "alch_symbol_latin", "gt": "aere: ℞ istius aeris pt. j. 🜂 part. 3. ☉ part. j."},
    {"sample_id": "D4_chem_rezepte_p010", "cat": "alch_symbol_latin", "gt": "Non autem hic 🜂 calidus & siccus sed mag"},
    {"sample_id": "D5_chem_rezepte_p055", "cat": "alch_symbol_german", "gt": "2. ℞ 🜍 und ☿"},
    {"sample_id": "D5_chem_rezepte_p055", "cat": "general_latin", "gt": "3. ℞ Corpus, anima, spiritus."},
    {"sample_id": "D5_chem_rezepte_p055", "cat": "general_german", "gt": "Der 7. farben der 7. planeten."},

    # --- A4: Mollwitz 1729 18c German Kurrent Diary (with ♀, 🜄, 🜔) ---
    {"sample_id": "A4_mollwitz_1729_p016", "cat": "general_kurrent", "gt": "Octobris 1729."},
    {"sample_id": "A4_mollwitz_1729_p016", "cat": "alch_symbol_kurrent", "gt": "ist weiß wie 🜄 gewesen, diese Sal"},
    {"sample_id": "A4_mollwitz_1729_p016", "cat": "alch_symbol_kurrent", "gt": "destill. 🜄. zugegoßen,"},
    {"sample_id": "A4_mollwitz_1729_p016", "cat": "alch_symbol_kurrent", "gt": "🜔is communis mit destillirten"},

    # --- E4: Probirbuch Kurfürst August (clean 16c German Kanzlei metallurgy) ---
    {"sample_id": "E4_probirbuch_p055", "cat": "general_kanzlei", "gt": "Cappellen zwmachen."},
    {"sample_id": "E4_probirbuch_p055", "cat": "general_kanzlei", "gt": "Nim Aschen von eynem treybegerdt, oder"},
    {"sample_id": "E4_probirbuch_p055", "cat": "general_kanzlei", "gt": "laß sie trucknen, vnnd gar dürre werden,"},
    {"sample_id": "E4_probirbuch_p055", "cat": "general_kanzlei", "gt": "Ein Anders Latzarus Erckers."},
]


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


def strip_syms(s: str) -> str:
    return "".join(c for c in s if c not in ALCH_APOTH_SYMS)


def best_match_line(gt: str, pred_lines: list[dict[str, Any]]) -> tuple[str, float, int]:
    gt_n = unicodedata.normalize("NFC", gt).strip()
    gt_plain = strip_syms(gt_n).lower()
    best_txt = ""
    best_cer = 999.0
    best_ed = len(gt_n)
    for l in pred_lines:
        txt = unicodedata.normalize("NFC", l.get("text") or "").strip()
        if not txt:
            continue
        # Match by symbol-stripped similarity so missing symbols don't match the wrong line
        ed_plain = levenshtein(strip_syms(txt).lower(), gt_plain)
        score = ed_plain / max(1, len(gt_plain))
        if score < best_cer:
            best_cer = score
            best_txt = txt
            best_ed = levenshtein(txt, gt_n)
    return best_txt, best_cer, best_ed


def main() -> int:
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    model_tags = list(next(iter(bench.values()))["models"].keys())

    summary: dict[str, Any] = {}
    md = [
        "# Phase 1 Exact Visual-GT Readout — General Text CER vs. Alchemical/Apothecary Symbol Recall",
        "",
        f"- **Anchor Lines:** `{len(VISUAL_GT_LINES)}` manually read diplomatic lines across 6 Kassel pages (`A2`, `A4`, `D1`, `D4`, `D5`, `E4`)",
        f"- **Ground-Truth Alchemical/Apothecary Symbol Instances:** `{sum(1 for it in VISUAL_GT_LINES for c in it['gt'] if c in ALCH_APOTH_SYMS)}`",
        "",
        "## 1. Model-by-Model Head-to-Head Scorecard",
        "",
        "| Model | Full Diplomatic CER | Text-Only CER (no syms) | Symbol Recall (`hits / total`) | Distinct Symbols Recalled |",
        "|---|---:|---:|---:|---|",
    ]

    details_by_line: list[dict[str, Any]] = []
    for m in model_tags:
        tot_ed = tot_ch = 0
        plain_ed = plain_ch = 0
        sym_gt_total = 0
        sym_hits = 0
        sym_hit_counts: Counter[str] = Counter()
        sym_gt_counts: Counter[str] = Counter()
        cat_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"ed": 0, "ch": 0, "n": 0})

        for idx, it in enumerate(VISUAL_GT_LINES):
            sid = it["sample_id"]
            gt = unicodedata.normalize("NFC", it["gt"]).strip()
            pred_lines = bench[sid]["models"][m]["lines"]
            pred_txt, _, ed = best_match_line(gt, pred_lines)

            tot_ed += ed
            tot_ch += len(gt)
            gt_p, pr_p = strip_syms(gt), strip_syms(pred_txt)
            plain_ed += levenshtein(pr_p, gt_p)
            plain_ch += len(gt_p)

            c_gt = Counter(c for c in gt if c in ALCH_APOTH_SYMS)
            c_pr = Counter(c for c in pred_txt if c in ALCH_APOTH_SYMS)
            for sym, cnt in c_gt.items():
                sym_gt_total += cnt
                sym_gt_counts[sym] += cnt
                hit = min(cnt, c_pr.get(sym, 0))
                sym_hits += hit
                if hit:
                    sym_hit_counts[sym] += hit

            cs = cat_stats[it["cat"]]
            cs["ed"] += ed
            cs["ch"] += len(gt)
            cs["n"] += 1

            if len(details_by_line) <= idx:
                details_by_line.append({"sample_id": sid, "cat": it["cat"], "gt": gt, "preds": {}})
            details_by_line[idx]["preds"][m] = pred_txt

        cer = round(100.0 * tot_ed / max(1, tot_ch), 2)
        plain_cer = round(100.0 * plain_ed / max(1, plain_ch), 2)
        rec_pct = round(100.0 * sym_hits / max(1, sym_gt_total), 1)
        recalled_str = ", ".join(f"`{k}` {v}/{sym_gt_counts[k]}" for k, v in sym_hit_counts.most_common()) or "*(0% — NONE)*"
        md.append(f"| `{m}` | **{cer:.2f}%** | {plain_cer:.2f}% | **{rec_pct:.1f}%** (`{sym_hits}/{sym_gt_total}`) | {recalled_str} |")
        summary[m] = {
            "full_cer_pct": cer,
            "text_only_cer_pct": plain_cer,
            "symbol_hits": sym_hits,
            "symbol_total": sym_gt_total,
            "symbol_recall_pct": rec_pct,
            "symbol_hit_counts": dict(sym_hit_counts),
            "symbol_gt_counts": dict(sym_gt_counts),
            "by_category_cer": {k: round(100.0 * v["ed"] / max(1, v["ch"]), 2) for k, v in sorted(cat_stats.items())},
        }

    md.extend(["", "## 2. Real Symbol-Line Failure Examples (GT vs. Candidates)", ""])
    for d in details_by_line:
        if any(c in ALCH_APOTH_SYMS for c in d["gt"]):
            md.append(f"- **`{d['sample_id']}` GT:** `{d['gt']}`")
            for m in ("kanzlei_synth_v1", "zurich_16c_synth", "kurrent_comm", "ppocrv6_medium"):
                md.append(f"  - `{m}`: `{d['preds'].get(m, '')}`")

    OUT_JSON.write_text(json.dumps({"summary": summary, "lines": details_by_line}, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {OUT_MD} and {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
