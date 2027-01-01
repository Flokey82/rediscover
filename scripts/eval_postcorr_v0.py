"""Held-out 'Do No Harm' benchmark for Experimental Layer 2 Post-OCR Correction (v0).

Evaluates `src/rediscover/ocr/postcorr.py` across 3 CER regimes using existing
held-out eval packs and predictions on disk (zero GPU / zero WSL2 needed):
  - Medium-CER Calibration (~18%-24% CER): German Kanzlei, Waterdamaged Kanzlei,
    Dresden Kurrent, Medieval Latin
  - Low-CER 'Do No Harm' Controls (4%-8% CER): German BBAW Kanzlei, Byzantine Greek,
    Western Humanist, 18th-c. French CREMMA, East Syriac
  - High-CER Abstention Stress Tests (34%-50% CER): Palatine Greek, Arabic Agapet

Zero-Leakage Discipline:
  1. Lexicons strictly exclude the eval pack's own source corpus.
  2. Empirical confusion tables use Leave-One-Page-Out cross-validation inside each
     pack (page `i` is scored with a confusion model fit ONLY on pages `j != i`).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rediscover.ocr.postcorr import (
    ConfusionModel,
    HistoricalLexicon,
    PostCorrConfig,
    PostCorrector,
    _TOKEN_SCAN_RE,
    _WORD_ONLY_RE,
    align_token_sequences,
    normalize_surface,
)


from rapidfuzz.distance import Levenshtein as _RFLev


def _edit_dist(a: str, b: str) -> int:
    return int(_RFLev.distance(a, b))


def _word_edit_dist(a: list[str], b: list[str]) -> int:
    return int(_RFLev.distance(a, b))


def _norm_words(text: str, profile: str) -> list[str]:
    return [
        normalize_surface(t, profile)
        for t in _TOKEN_SCAN_RE.findall(text or "")
        if _WORD_ONLY_RE.match(t)
    ]


@dataclass
class BenchSpec:
    name: str
    regime: str  # medium_calib | low_control | high_stress
    script: str
    language: str
    matrix_file: str
    pack_name: str
    exclude_corpora: set[str]


BENCHMARKS: list[BenchSpec] = [
    # --- Medium-CER Calibration Set (~18%-24% CER) ---
    BenchSpec(
        name="DE_Kanzlei_Gold12",
        regime="medium_calib",
        script="german",
        language="Early New High German",
        matrix_file="w3_synth_synth_german_kanzlei_v2_gold12_german_kanzlei.json",
        pack_name="gold12_german_kanzlei",
        exclude_corpora={"gold12_german_kanzlei", "u-17"},
    ),
    BenchSpec(
        name="DE_BBAW_Waterdamaged",
        regime="medium_calib",
        script="german",
        language="Early New High German",
        matrix_file="w3_synth_synth_german_kanzlei_v2_s13_eval_german_bbaw_waterdamaged.json",
        pack_name="s13_eval_german_bbaw_waterdamaged",
        exclude_corpora={"bbaw"},
    ),
    BenchSpec(
        name="DE_Dresden_Kurrent",
        regime="medium_calib",
        script="german",
        language="Early New High German",
        matrix_file="w3_synth_synth_german_kurrent_v2_s13_eval_german_dresden_kurrent.json",
        pack_name="s13_eval_german_dresden_kurrent",
        exclude_corpora={"dresden"},
    ),
    BenchSpec(
        name="DE_Kurrent_Gold12",
        regime="medium_calib",
        script="german",
        language="19th-c. German Kurrent",
        matrix_file="w3_synth_synth_german_kurrent_v2_gold12_german_kurrent.json",
        pack_name="gold12_german_kurrent",
        exclude_corpora={"kurrent_19c_swiss", "hgb"},
    ),
    BenchSpec(
        name="DE_ICFHR2016_Kanzlei",
        regime="medium_calib",
        script="german",
        language="Early New High German",
        matrix_file="w3_synth_synth_german_kanzlei_v2_s13_eval_german_icfhr2016.json",
        pack_name="s13_eval_german_icfhr2016",
        exclude_corpora={"icfhr2016"},
    ),
    BenchSpec(
        name="EM_Vernacular_Gold20",
        regime="medium_calib",
        script="european",
        language="Early Modern European",
        matrix_file="w3_synth_synth_european_vernacular_v2_gold20_early_modern.json",
        pack_name="gold20_early_modern",
        exclude_corpora={"sloane", "early_modern"},
    ),
    # --- Low-CER 'Do No Harm' Controls (4%-9% CER) ---
    BenchSpec(
        name="SYR_Alqosh65_East",
        regime="low_control",
        script="syriac",
        language="East Syriac",
        matrix_file="w3_synth_synth_syriac_codex_v2_s13_eval_syriac_east_alqosh65.json",
        pack_name="s13_eval_syriac_east_alqosh65",
        exclude_corpora={"alqosh"},
    ),
    BenchSpec(
        name="DE_BBAW_Kanzlei_Clean",
        regime="low_control",
        script="german",
        language="Early New High German",
        matrix_file="w3_synth_synth_german_kanzlei_v2_s13_eval_german_bbaw_kanzlei.json",
        pack_name="s13_eval_german_bbaw_kanzlei",
        exclude_corpora={"bbaw"},
    ),
    BenchSpec(
        name="GRC_ByzRen_Gold12",
        regime="low_control",
        script="greek",
        language="Byzantine Greek",
        matrix_file="w3_synth_synth_greek_byz_ren_v2_gold12_greek_byz_ren.json",
        pack_name="gold12_greek_byz_ren",
        exclude_corpora={"eparchos", "stavronikita"},
    ),
    BenchSpec(
        name="EM_Gwalther_Humanist",
        regime="low_control",
        script="latin",
        language="Humanist Latin",
        matrix_file="w3_synth_synth_western_humanist_v2_gold12_western_em_gwalther.json",
        pack_name="gold12_western_em_gwalther",
        exclude_corpora={"gwalther", "bullinger"},
    ),
    BenchSpec(
        name="FR_CREMMA18_Clean",
        regime="low_control",
        script="european",
        language="18th-c. French",
        matrix_file="w3_synth_synth_european_vernacular_v2_s13_eval_french_cremma18.json",
        pack_name="s13_eval_french_cremma18",
        exclude_corpora={"cremma"},
    ),
    # --- High-CER Abstention Stress Tests (34%-50% CER) ---
    BenchSpec(
        name="GRC_Palatine_10c_Hard",
        regime="high_stress",
        script="greek",
        language="Byzantine Greek",
        matrix_file="w3_synth_synth_greek_byz_ren_v2_s13_eval_greek_palatine_10c.json",
        pack_name="s13_eval_greek_palatine_10c",
        exclude_corpora={"palatine"},
    ),
    BenchSpec(
        name="AR_Agapet_Hard",
        regime="high_stress",
        script="arabic",
        language="Classical Arabic",
        matrix_file="w3_synth_synth_arabic_doc_v3_s13_eval_arabic_agapet.json",
        pack_name="s13_eval_arabic_agapet",
        exclude_corpora={"agapet"},
    ),
    BenchSpec(
        name="HE_Genizah_Gold20_Hard",
        regime="high_stress",
        script="hebrew",
        language="Judaeo-Arabic",
        matrix_file="g20_genizah_warm_beam_v3.json",
        pack_name="gold20_genizah_hebrew",
        exclude_corpora={"genizah_eval"},
    ),
    BenchSpec(
        name="IT_Episearch_18c_Hard",
        regime="high_stress",
        script="european",
        language="Early Modern Italian",
        matrix_file="w3_synth_synth_european_vernacular_v2_s13_eval_italian_episearch_18c.json",
        pack_name="s13_eval_italian_episearch_18c",
        exclude_corpora={"episearch", "italian_catmus"},
    ),
]


def _load_pack_gt(pack_name: str) -> dict[str, str]:
    mf = Path("data/eval/packs") / pack_name / "manifest.json"
    raw = json.loads(mf.read_text(encoding="utf-8"))
    items = raw.get("items", raw) if isinstance(raw, dict) else raw
    return {str(it["item_id"]): str(it.get("gt_text", "")) for it in items}


def _evaluate_pack(
    spec: BenchSpec,
    lex_cache: dict[tuple[str, frozenset[str]], HistoricalLexicon],
    cfg: PostCorrConfig,
    use_empirical_loo: bool = True,
    save_confusion: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mpath = Path("data/eval/matrix") / spec.matrix_file
    mdata = json.loads(mpath.read_text(encoding="utf-8"))
    gt_map = _load_pack_gt(spec.pack_name)

    pages: list[tuple[str, str, str, str]] = []  # (item_id, pred, gt, model_used)
    for rec in mdata.get("records", []):
        iid = str(rec.get("item_id", ""))
        pred = str(rec.get("full_text", ""))
        gt = gt_map.get(iid, "")
        if pred.strip() and gt.strip():
            pages.append((iid, pred, gt, str(rec.get("model_used", "unknown"))))

    cache_key = (spec.script, frozenset(spec.exclude_corpora))
    if cache_key not in lex_cache:
        lex_cache[cache_key] = HistoricalLexicon.for_profile(
            spec.script,
            spec.language,
            exclude_corpora=spec.exclude_corpora,
        )
    lex = lex_cache[cache_key]

    base_char_err = 0
    post_char_err = 0
    total_gt_chars = 0

    base_word_err = 0
    post_word_err = 0
    total_gt_words = 0

    tier_a_total = 0
    tier_a_improved = 0
    tier_a_harmed = 0
    tier_a_neutral = 0

    tier_b_total = 0
    tier_b_hit1 = 0
    tier_b_hit3 = 0

    action_counts: dict[str, int] = {}
    sample_good: list[dict[str, Any]] = []
    sample_bad: list[dict[str, Any]] = []

    # Precompute per-page empirical confusion deltas ONCE (so Leave-One-Page-Out is O(1)!)
    page_deltas: list[ConfusionModel] = []
    full_delta = ConfusionModel(
        profile=lex.profile,
        language=spec.language,
        model_id=pages[0][3] if pages else "generic",
        prior_strength=0.0,
    )
    for _, pred, gt, model_used in pages:
        dm = ConfusionModel(profile=lex.profile, language=spec.language, model_id=model_used, prior_strength=0.0)
        dm.update_from_page_pairs([(pred, gt)])
        page_deltas.append(dm)
        full_delta.merge_from(dm, scale=1.0)

    # Leave-One-Page-Out cross-validation for empirical confusion table
    for idx, (iid, pred, gt, model_used) in enumerate(pages):
        cm = ConfusionModel.with_priors(spec.script, language=spec.language, model_id=model_used, prior_strength=1.0)
        if use_empirical_loo:
            cm.merge_from(full_delta, scale=1.0)
            cm.merge_from(page_deltas[idx], scale=-1.0)

        pc = PostCorrector(lex, cm, cfg)
        res = pc.scan_text(pred)

        # Page-level normalized CER & WER (strictly fair across spacing changes)
        gt_norm_str = " ".join(_norm_words(gt, lex.profile))
        base_norm_str = " ".join(_norm_words(pred, lex.profile))
        post_norm_str = " ".join(_norm_words(res.layer2_reading_text, lex.profile))

        total_gt_chars += max(1, len(gt_norm_str))
        base_char_err += _edit_dist(gt_norm_str, base_norm_str)
        post_char_err += _edit_dist(gt_norm_str, post_norm_str)

        gt_w = _norm_words(gt, lex.profile)
        base_w = _norm_words(pred, lex.profile)
        post_w = _norm_words(res.layer2_reading_text, lex.profile)

        total_gt_words += max(1, len(gt_w))
        base_word_err += _word_edit_dist(gt_w, base_w)
        post_word_err += _word_edit_dist(gt_w, post_w)

        # Span-level true-fix vs false-edit accounting against aligned GT words
        aligned = align_token_sequences(gt_w, base_w)
        # Map each observed normalized token occurrence in `base_w` to its aligned GT string
        obs_to_gt: list[str] = []
        for gsp, psp in aligned:
            g_join = " ".join(gsp)
            for _ in psp:
                obs_to_gt.append(g_join)

        # Walk spans and map to word-index in `base_w`
        # Build (line_idx, token_idx) -> word_index in `base_w`
        word_idx_map: dict[tuple[int, int], int] = {}
        wpos = 0
        for li, ln in enumerate(pred.splitlines()):
            for ti, tk in enumerate(_TOKEN_SCAN_RE.findall(ln)):
                if _WORD_ONLY_RE.match(tk):
                    word_idx_map[(li, ti)] = wpos
                    wpos += 1

        for sp in res.spans:
            if sp.tier not in {"auto_high", "proposed"}:
                continue
            action_counts[sp.action] = action_counts.get(sp.action, 0) + 1
            # Collect aligned GT span for token_start..token_end
            gt_pieces: list[str] = []
            seen_g: set[int] = set()
            for ti in range(sp.token_start, sp.token_end):
                wi = word_idx_map.get((sp.line_idx, ti))
                if wi is not None and wi < len(obs_to_gt) and wi not in seen_g:
                    seen_g.add(wi)
                    if obs_to_gt[wi]:
                        gt_pieces.append(obs_to_gt[wi])
            # Deduplicate identical adjacent aligned GT strings for merge spans
            dedup_gt: list[str] = []
            for gp in gt_pieces:
                if not dedup_gt or dedup_gt[-1] != gp:
                    dedup_gt.append(gp)
            gt_target = " ".join(dedup_gt).strip()
            orig_norm = " ".join(_norm_words(sp.original, lex.profile))
            best_norm = " ".join(_norm_words(sp.best_text, lex.profile))

            if sp.tier == "auto_high":
                tier_a_total += 1
                if not gt_target:
                    tier_a_neutral += 1
                else:
                    d_before = _edit_dist(gt_target, orig_norm)
                    d_after = _edit_dist(gt_target, best_norm)
                    if d_after < d_before:
                        tier_a_improved += 1
                        if len(sample_good) < 8:
                            sample_good.append(
                                {
                                    "item": iid,
                                    "action": sp.action,
                                    "orig": sp.original,
                                    "pred": sp.best_text,
                                    "gt": gt_target,
                                    "p": sp.probability,
                                    "ops": sp.candidates[0].ops if sp.candidates else [],
                                }
                            )
                    elif d_after > d_before:
                        tier_a_harmed += 1
                        if len(sample_bad) < 8:
                            sample_bad.append(
                                {
                                    "item": iid,
                                    "action": sp.action,
                                    "orig": sp.original,
                                    "pred": sp.best_text,
                                    "gt": gt_target,
                                    "p": sp.probability,
                                    "ops": sp.candidates[0].ops if sp.candidates else [],
                                }
                            )
                    else:
                        tier_a_neutral += 1
            else:
                tier_b_total += 1
                if gt_target:
                    d_before = _edit_dist(gt_target, orig_norm)
                    cand_norms = [" ".join(_norm_words(c.text, lex.profile)) for c in sp.candidates[:3]]
                    if cand_norms and _edit_dist(gt_target, cand_norms[0]) < d_before:
                        tier_b_hit1 += 1
                    if any(_edit_dist(gt_target, cn) < d_before for cn in cand_norms):
                        tier_b_hit3 += 1

    # Reuse precomputed `full_delta` for saving the pack confusion table
    full_cm = ConfusionModel.with_priors(
        spec.script,
        language=spec.language,
        model_id=pages[0][3] if pages else "generic",
        prior_strength=1.0,
    )
    full_cm.merge_from(full_delta, scale=1.0)
    cm_out = Path("data/eval/postcorr_confusions") / f"{spec.name.lower()}.json"
    if save_confusion:
        full_cm.save(cm_out)

    base_cer = 100.0 * base_char_err / max(1, total_gt_chars)
    post_cer = 100.0 * post_char_err / max(1, total_gt_chars)
    base_wer = 100.0 * base_word_err / max(1, total_gt_words)
    post_wer = 100.0 * post_word_err / max(1, total_gt_words)
    prec_a = (100.0 * tier_a_improved / max(1, tier_a_improved + tier_a_harmed)) if (tier_a_improved + tier_a_harmed) else 100.0
    harm_rate = 100.0 * tier_a_harmed / max(1, total_gt_words)

    return {
        "name": spec.name,
        "regime": spec.regime,
        "script": spec.script,
        "language": spec.language,
        "pages": len(pages),
        "lex_vocab": len(lex.word_freq) + len(lex.dict_forms),
        "gt_words": total_gt_words,
        "base_cer_pct": round(base_cer, 2),
        "post_cer_pct": round(post_cer, 2),
        "cer_delta_pct": round(post_cer - base_cer, 2),
        "base_wer_pct": round(base_wer, 2),
        "post_wer_pct": round(post_wer, 2),
        "wer_delta_pct": round(post_wer - base_wer, 2),
        "tier_a_total": tier_a_total,
        "tier_a_improved": tier_a_improved,
        "tier_a_harmed": tier_a_harmed,
        "tier_a_neutral": tier_a_neutral,
        "tier_a_precision_pct": round(prec_a, 1),
        "false_edit_rate_pct": round(harm_rate, 3),
        "tier_b_total": tier_b_total,
        "tier_b_hit1": tier_b_hit1,
        "tier_b_hit3": tier_b_hit3,
        "actions": action_counts,
        "top_confusions": full_cm.top_confusions(10),
        "sample_good": sample_good,
        "sample_bad": sample_bad,
        "sec": round(time.perf_counter() - t0, 2),
    }


def _run_ablation_suite(
    lex_cache: dict[tuple[str, frozenset[str]], HistoricalLexicon],
) -> list[dict[str, Any]]:
    """Compare key architectural levers across representative packs."""
    ablation_packs = [
        b for b in BENCHMARKS
        if b.name in {
            "DE_Kanzlei_Gold12",
            "DE_BBAW_Waterdamaged",
            "DE_BBAW_Kanzlei_Clean",
            "DE_Kurrent_Gold12",
            "GRC_ByzRen_Gold12",
            "EM_Gwalther_Humanist",
            "AR_Agapet_Hard",
        }
    ]
    variants: list[tuple[str, PostCorrConfig, bool]] = [
        ("Full v1.0 (SubFirst+Ortho+Compound+Viterbi+LOO+Doc)", PostCorrConfig(), True),
        ("No Line-Level Viterbi", PostCorrConfig(enable_viterbi_line=False), True),
        ("No Compound/Morph Shield", PostCorrConfig(enable_compound_shield=False), True),
        ("Allow Split Competing With Sub", PostCorrConfig(require_no_sub_for_split=False), True),
        ("No Archaic Ortho Shield", PostCorrConfig(enable_ortho_shield=False), True),
        ("Priors Only (No Empirical LOO)", PostCorrConfig(), False),
        ("No Doc-Self Lexicon", PostCorrConfig(enable_doc_self_lexicon=False), True),
    ]
    rows: list[dict[str, Any]] = []
    for label, vcfg, use_loo in variants:
        tot_a_imp = tot_a_harm = tot_a_all = tot_b_hit1 = tot_b_all = 0
        tot_gt_words = 0
        wer_deltas: list[float] = []
        for spec in ablation_packs:
            mpath = Path("data/eval/matrix") / spec.matrix_file
            ppath = Path("data/eval/packs") / spec.pack_name / "manifest.json"
            if not (mpath.exists() and ppath.exists()):
                continue
            r = _evaluate_pack(spec, lex_cache, vcfg, use_empirical_loo=use_loo, save_confusion=False)
            tot_a_imp += r["tier_a_improved"]
            tot_a_harm += r["tier_a_harmed"]
            tot_a_all += r["tier_a_total"]
            tot_b_hit1 += r["tier_b_hit1"]
            tot_b_all += r["tier_b_total"]
            tot_gt_words += r["gt_words"]
            wer_deltas.append(r["wer_delta_pct"])
        prec = 100.0 * tot_a_imp / max(1, tot_a_imp + tot_a_harm) if (tot_a_imp + tot_a_harm) else 100.0
        harm = 100.0 * tot_a_harm / max(1, tot_gt_words)
        mean_wer_d = sum(wer_deltas) / max(1, len(wer_deltas))
        row = {
            "variant": label,
            "tier_a_improved": tot_a_imp,
            "tier_a_harmed": tot_a_harm,
            "tier_a_total": tot_a_all,
            "tier_a_precision_pct": round(prec, 1),
            "false_edit_rate_pct": round(harm, 4),
            "mean_wer_delta_pct": round(mean_wer_d, 3),
            "tier_b_hit1": tot_b_hit1,
            "tier_b_total": tot_b_all,
        }
        rows.append(row)
        print(
            f"[ABLATE] {label:46s} | TierA +{tot_a_imp:2d}/-{tot_a_harm:2d} (prec={prec:5.1f}%, harm={harm:.4f}%) | "
            f"mean_dWER={mean_wer_d:+.3f}% | TierB {tot_b_hit1:2d}/{tot_b_all:3d}"
        )
    return rows


def main() -> None:
    import sys

    do_ablate = "--ablate" in sys.argv
    lex_cache: dict[tuple[str, frozenset[str]], HistoricalLexicon] = {}
    cfg = PostCorrConfig()
    results: list[dict[str, Any]] = []

    for spec in BENCHMARKS:
        mpath = Path("data/eval/matrix") / spec.matrix_file
        ppath = Path("data/eval/packs") / spec.pack_name / "manifest.json"
        if not (mpath.exists() and ppath.exists()):
            print(f"[SKIP] {spec.name}: missing {mpath} or {ppath}")
            continue
        r = _evaluate_pack(spec, lex_cache, cfg)
        results.append(r)
        print(
            f"[{r['regime']:12s}] {r['name']:24s} | "
            f"CER {r['base_cer_pct']:5.2f}% -> {r['post_cer_pct']:5.2f}% ({r['cer_delta_pct']:+5.2f}) | "
            f"WER {r['base_wer_pct']:5.2f}% -> {r['post_wer_pct']:5.2f}% ({r['wer_delta_pct']:+5.2f}) | "
            f"TierA: {r['tier_a_total']:3d} (+{r['tier_a_improved']}/-{r['tier_a_harmed']}, prec={r['tier_a_precision_pct']:5.1f}%, harm={r['false_edit_rate_pct']:.3f}%) | "
            f"TierB: {r['tier_b_total']:3d} (hit1={r['tier_b_hit1']}, hit3={r['tier_b_hit3']}) | {r['sec']:.1f}s"
        )

    ablation_rows = _run_ablation_suite(lex_cache) if do_ablate else []

    out_json = Path("data/eval/postcorr_v0_benchmark.json")
    out_json.write_text(
        json.dumps({"benchmarks": results, "ablations": ablation_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Experimental Layer 2 Post-OCR Correction (`v1.0`) — Held-Out 'Do No Harm' Benchmark",
        "",
        "> **Protocol:** Zero-leakage disjoint historical lexicons + Leave-One-Page-Out cross-validated empirical confusion tables (`human_verified: false`).",
        "",
        "| Regime | Pack | Pages | Vocab | Base CER | Tier-A CER | Δ CER | Base WER | Tier-A WER | Δ WER | Tier-A (+/−) | Tier-A Prec | False-Edit % | Tier-B (Hit@1 / Hit@3) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| `{r['regime']}` | **{r['name']}** | {r['pages']} | {r['lex_vocab']:,} | "
            f"{r['base_cer_pct']:.2f}% | {r['post_cer_pct']:.2f}% | {r['cer_delta_pct']:+.2f} | "
            f"{r['base_wer_pct']:.2f}% | {r['post_wer_pct']:.2f}% | {r['wer_delta_pct']:+.2f} | "
            f"`+{r['tier_a_improved']} / -{r['tier_a_harmed']}` ({r['tier_a_total']}) | "
            f"**{r['tier_a_precision_pct']:.1f}%** | {r['false_edit_rate_pct']:.3f}% | "
            f"{r['tier_b_hit1']} / {r['tier_b_hit3']} ({r['tier_b_total']}) |"
        )
    if ablation_rows:
        lines.extend(
            [
                "",
                "## Ablation Study (7 Representative Packs)",
                "",
                "| Variant | Tier-A (+/−) | Tier-A Prec | False-Edit % | Mean Δ WER | Tier-B Hit@1 |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for ar in ablation_rows:
            lines.append(
                f"| **{ar['variant']}** | `+{ar['tier_a_improved']} / -{ar['tier_a_harmed']}` ({ar['tier_a_total']}) | "
                f"**{ar['tier_a_precision_pct']:.1f}%** | {ar['false_edit_rate_pct']:.4f}% | "
                f"{ar['mean_wer_delta_pct']:+.3f}% | {ar['tier_b_hit1']} / {ar['tier_b_total']} |"
            )
    lines.append("")
    lines.append("## Sample Tier-A Fixes vs. False Edits")
    for r in results:
        if not r["sample_good"] and not r["sample_bad"]:
            continue
        lines.append(f"\n### {r['name']} (`{r['regime']}`)")
        if r["sample_good"]:
            lines.append("- **True Fixes:** " + " · ".join(
                f"`{x['orig']}` → `{x['pred']}` (GT `{x['gt']}`, p={x['p']:.2f}, {x['action']})"
                for x in r["sample_good"][:6]
            ))
        if r["sample_bad"]:
            lines.append("- **False Edits:** " + " · ".join(
                f"`{x['orig']}` → `{x['pred']}` (GT `{x['gt']}`, p={x['p']:.2f}, {x['action']})"
                for x in r["sample_bad"][:6]
            ))
    out_md = Path("data/eval/postcorr_v0_benchmark.md")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark report -> {out_md} & {out_json}")


if __name__ == "__main__":
    main()
