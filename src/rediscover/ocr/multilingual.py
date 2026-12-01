"""Phase 5.1: Multi-Lingual / Mixed-Script Line-Level Decomposition & Reassembly.

Handles manuscripts mixing two or more scripts on the same folio — e.g.:
  - Bilingual Cairo Genizah medical/magical sheets (`hebrew` + `arabic`, such as `ENA 3926.6`, `T-S 13J13.2`)
  - Bilingual Greek-Latin Psalters & medical glossaries (`greek` + `latin`, such as `Basel UB A VII 3`)
  - Latin + Early Modern European glossaries (`latin` + `european`, such as `St. Gallen Cod. Sang. 758 p.15`)

Strategy (zero stroke-slicing risk!):
  1. Level & clean the folio once via Stage 0 (`isolate_parchment_clean` -> `erase_non_parchment_mat`
     -> `detect_and_level_tilted_scrap` -> `_pad_parchment`).
  2. Run each candidate script's specialist Kraken model (capturing exact ALTO-XML `OcrLine` pixel bboxes).
  3. Cluster physically overlapping text lines across script passes (`y_iou >= 0.40` AND `x_overlap >= 0.25`,
     which automatically keeps side-by-side bilingual columns in separate slots!).
  4. Score each line slot per script using `(corpus_lexicon_score + CTC_confidence + script_purity)` with a
     gentle neighbor-continuity tie-breaker, pick the winning script per line, and reassemble contiguous
     same-script passages in exact reading order!
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS, default_kraken_preset_for_script
from rediscover.ocr.escalation import OcrRunnerFn, _default_kraken_runner, _pad_parchment
from rediscover.ocr.layout import (
    _load_bgr,
    detect_and_level_tilted_scrap,
    enhance_patch_variants,
    erase_non_parchment_mat,
    isolate_parchment_clean,
)
from rediscover.ocr.lexicon import lexicon_hits, normalize_ocr_tokens
from rediscover.ocr.schema import OcrLine, OcrPage

DEFAULT_SCRIPT_PAIRS: dict[str, tuple[str, str]] = {
    "hebrew+arabic": ("hebrew", "arabic"),
    "greek+latin": ("greek", "latin"),
    "latin+european": ("latin", "european"),
}


def _vertical_iou(b1: list[int] | None, b2: list[int] | None) -> float:
    if not b1 or not b2 or len(b1) < 4 or len(b2) < 4:
        return 0.0
    inter = max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
    union = max(1, max(b1[3], b2[3]) - min(b1[1], b2[1]))
    return inter / float(union)


def _horizontal_overlap_min(b1: list[int] | None, b2: list[int] | None) -> float:
    if not b1 or not b2 or len(b1) < 4 or len(b2) < 4:
        return 0.0
    inter = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
    min_w = max(1, min(b1[2] - b1[0], b2[2] - b2[0]))
    return inter / float(min_w)


def score_line_for_script(text: str, confidence: float, script: str) -> dict[str, Any]:
    """Score a single OCR line's plausibility under `script` using corpus lexicon + CTC confidence."""
    txt = (text or "").strip()
    if not txt:
        return {"score": 0.0, "lex3": 0, "lex3_ratio": 0.0, "tokens": 0}
    sc = (script or "hebrew").strip().lower()
    toks = normalize_ocr_tokens(txt, sc)
    if not toks:
        return {"score": 0.05 * max(0.0, confidence), "lex3": 0, "lex3_ratio": 0.0, "tokens": 0}
    h = lexicon_hits(txt, sc, min_len=3, min_freq=3)
    lex3 = int(h["lex3"])
    ratio = float(h["lex3_ratio"])
    # Penalize heavily fragmented 1-char gibberish lines (e.g. "ا / ل / ع / م")
    mean_tok_len = sum(len(t) for t in toks) / max(1, len(toks))
    len_bonus = min(1.0, max(0.2, (mean_tok_len - 1.2) / 2.6))
    # Lexical hits + lexical density + calibrated CTC confidence
    score = (
        (lex3 * 0.55)
        + (ratio * 1.45 * min(1.0, len(toks) / 3.0))
        + (max(0.0, float(confidence)) * 1.15 * len_bonus)
    )
    return {
        "score": round(score, 4),
        "lex3": lex3,
        "lex3_ratio": round(ratio, 3),
        "tokens": len(toks),
    }


def _best_pass_for_script(
    parch_padded: np.ndarray,
    script: str,
    preset: str,
    rtl: bool,
    run_ocr: OcrRunnerFn,
    allow_contrast: bool = True,
) -> tuple[OcrPage, str]:
    p_raw = run_ocr(parch_padded, preset, rtl)
    h_raw = lexicon_hits(p_raw.text, script)
    if not allow_contrast or (int(h_raw["lex3"]) >= 12 and p_raw.confidence >= 0.72):
        return p_raw, "raw_crop"
    sw = enhance_patch_variants(parch_padded)["variants"]
    p_sv = run_ocr(sw["sauvola_soft"]["image_bgr"], preset, rtl)
    h_sv = lexicon_hits(p_sv.text, script)
    sc_raw = int(h_raw["lex3"]) + p_raw.confidence * 2.0
    sc_sv = int(h_sv["lex3"]) + p_sv.confidence * 2.0
    return (p_sv, "sauvola_soft") if sc_sv > sc_raw + 0.35 else (p_raw, "raw_crop")


def align_and_select_multilingual_lines(
    pages_by_script: dict[str, tuple[OcrPage, str]],
) -> dict[str, Any]:
    """Align overlapping line bboxes across per-script OCR passes and choose the winning script per line."""
    # Each slot holds: {"bbox": [x0,y0,x1,y1], "candidates": {script: {...}}}
    slots: list[dict[str, Any]] = []
    synthetic_y = 0

    for sc, (page, preset) in pages_by_script.items():
        for ln in page.lines:
            txt = (ln.text or "").strip()
            if not txt:
                continue
            bb = list(ln.bbox) if (ln.bbox and len(ln.bbox) == 4) else [0, synthetic_y, 600, synthetic_y + 30]
            synthetic_y += 34
            scored = score_line_for_script(txt, ln.confidence, sc)
            cand = {
                "script": sc,
                "preset": preset,
                "bbox": bb,
                "text": txt,
                "confidence": round(float(ln.confidence), 4),
                **scored,
            }

            # Find best matching existing physical line slot (overlapping vertically & horizontally)
            best_slot = None
            best_ov = 0.0
            for sl in slots:
                yiou = _vertical_iou(sl["bbox"], bb)
                xov = _horizontal_overlap_min(sl["bbox"], bb)
                if yiou >= 0.40 and xov >= 0.25 and (yiou * xov) > best_ov:
                    best_ov = yiou * xov
                    best_slot = sl

            if best_slot is None:
                slots.append({"bbox": list(bb), "candidates": {sc: cand}})
            else:
                prev = best_slot["candidates"].get(sc)
                if prev is None:
                    best_slot["candidates"][sc] = cand
                else:
                    # Merge split same-line segments in the same script pass (preserving reading order)
                    rtl_sc = bool((KRAKEN_MODELS.get(preset) or {}).get("rtl", sc in {"hebrew", "arabic"}))
                    ordered = sorted([prev, cand], key=lambda c: (-c["bbox"][0] if rtl_sc else c["bbox"][0]))
                    merged_txt = " ".join(c["text"] for c in ordered)
                    merged_bb = [
                        min(prev["bbox"][0], bb[0]),
                        min(prev["bbox"][1], bb[1]),
                        max(prev["bbox"][2], bb[2]),
                        max(prev["bbox"][3], bb[3]),
                    ]
                    merged_conf = (prev["confidence"] + cand["confidence"]) / 2.0
                    m_sc = score_line_for_script(merged_txt, merged_conf, sc)
                    best_slot["candidates"][sc] = {
                        "script": sc,
                        "preset": preset,
                        "bbox": merged_bb,
                        "text": merged_txt,
                        "confidence": round(merged_conf, 4),
                        **m_sc,
                    }
                # Expand slot bbox gently to union
                best_slot["bbox"] = [
                    min(best_slot["bbox"][0], bb[0]),
                    min(best_slot["bbox"][1], bb[1]),
                    max(best_slot["bbox"][2], bb[2]),
                    max(best_slot["bbox"][3], bb[3]),
                ]

    # Sort physical line slots in reading order: top-to-bottom, and for side-by-side columns left-to-right
    # Detect whether page has 2 distinct side-by-side columns (e.g. bilingual Greek-Latin Psalter)
    if slots:
        xs_mid = [(s["bbox"][0] + s["bbox"][2]) / 2.0 for s in slots]
        x_min, x_max = min(s["bbox"][0] for s in slots), max(s["bbox"][2] for s in slots)
        mid_x = (x_min + x_max) / 2.0
        left_only = [s for s in slots if s["bbox"][2] <= mid_x + (x_max - x_min) * 0.08]
        right_only = [s for s in slots if s["bbox"][0] >= mid_x - (x_max - x_min) * 0.08]
        has_two_cols = len(left_only) >= 3 and len(right_only) >= 3 and (len(left_only) + len(right_only)) >= int(len(slots) * 0.7)
    else:
        has_two_cols = False
        mid_x = 0.0

    if has_two_cols:
        slots.sort(key=lambda s: (0 if (s["bbox"][0] + s["bbox"][2]) / 2.0 < mid_x else 1, s["bbox"][1], s["bbox"][0]))
    else:
        slots.sort(key=lambda s: (s["bbox"][1], s["bbox"][0]))

    # First pass: pick raw winner per slot
    prelim: list[dict[str, Any]] = []
    for sl in slots:
        ranked = sorted(sl["candidates"].values(), key=lambda c: (-c["score"], -c["lex3"], -c["confidence"]))
        prelim.append({"slot": sl, "winner": ranked[0], "ranked": ranked})

    # Optional column-level script prior for 2-column parallel bilingual codices (e.g. Basel UB A VII 3):
    # if a column is >= 70% dominated by one script, nudge ambiguous/low-lex3 lines in that column!
    col_dominant: dict[int, str] = {}
    if has_two_cols:
        col_votes: dict[int, Counter[str]] = {0: Counter(), 1: Counter()}
        for entry in prelim:
            sb = entry["slot"]["bbox"]
            col_id = 0 if (sb[0] + sb[2]) / 2.0 < mid_x else 1
            w = entry["winner"]
            if w["lex3"] >= 1 or w["score"] >= 1.1:
                col_votes[col_id][w["script"]] += max(1, w["lex3"])
        for cid, cnt in col_votes.items():
            tot = sum(cnt.values())
            if tot >= 5:
                top_sc, top_v = cnt.most_common(1)[0]
                if top_v / float(tot) >= 0.72:
                    col_dominant[cid] = top_sc

    # Second pass: neighbor continuity + 2-column script prior tie-breaker on ambiguous lines
    chosen_lines: list[dict[str, Any]] = []
    for i, entry in enumerate(prelim):
        ranked = entry["ranked"]
        win = ranked[0]
        if len(ranked) >= 2:
            gap = ranked[0]["score"] - ranked[1]["score"]
            # Check column dominance on 2-column bilingual codices when runner-up has zero/tied lex3 gap
            if has_two_cols and gap <= 0.35 and ranked[0]["lex3"] <= ranked[1]["lex3"] + 1:
                sb = entry["slot"]["bbox"]
                col_id = 0 if (sb[0] + sb[2]) / 2.0 < mid_x else 1
                if col_dominant.get(col_id) == ranked[1]["script"]:
                    win = ranked[1]
            # Neighbor continuity tie-breaker when top 2 scripts are close
            if win is ranked[0] and gap <= 0.18:
                nb_scripts: list[str] = []
                if i > 0:
                    nb_scripts.append(prelim[i - 1]["winner"]["script"])
                if i + 1 < len(prelim):
                    nb_scripts.append(prelim[i + 1]["winner"]["script"])
                if nb_scripts and all(ns == ranked[1]["script"] for ns in nb_scripts):
                    win = ranked[1]
        chosen_lines.append(
            {
                "line_idx": i + 1,
                "script": win["script"],
                "preset": win["preset"],
                "bbox": win["bbox"],
                "text": win["text"],
                "confidence": win["confidence"],
                "lex3": win["lex3"],
                "lex3_ratio": win["lex3_ratio"],
                "tokens": win["tokens"],
                "score": win["score"],
                "alt_candidates": [
                    {
                        "script": c["script"],
                        "text": c["text"],
                        "score": c["score"],
                        "lex3": c["lex3"],
                        "confidence": c["confidence"],
                    }
                    for c in ranked[1:]
                ],
            }
        )

    # Group contiguous same-script lines into clean reconstructed zones
    zones: list[dict[str, Any]] = []
    for ln in chosen_lines:
        if not zones or zones[-1]["script"] != ln["script"]:
            zones.append(
                {
                    "zone_idx": len(zones) + 1,
                    "script": ln["script"],
                    "preset": ln["preset"],
                    "line_start": ln["line_idx"],
                    "line_end": ln["line_idx"],
                    "lines": [ln],
                }
            )
        else:
            zones[-1]["line_end"] = ln["line_idx"]
            zones[-1]["lines"].append(ln)

    for z in zones:
        z["text"] = "\n".join(l["text"] for l in z["lines"])
        z["word_count"] = sum(len(l["text"].split()) for l in z["lines"])
        z["lex3"] = sum(l["lex3"] for l in z["lines"])
        z["mean_confidence"] = round(
            sum(l["confidence"] for l in z["lines"]) / max(1, len(z["lines"])), 4
        )

    script_line_counts = Counter(l["script"] for l in chosen_lines)
    substantive_scripts = [
        sc
        for sc in script_line_counts
        if sum(1 for l in chosen_lines if l["script"] == sc and l["tokens"] >= 2 and l["score"] >= 0.85) >= 1
    ]
    is_multilingual = len(substantive_scripts) >= 2

    combined_sections = [
        f"=== [{z['script'].upper()}] Zone {z['zone_idx']} (lines {z['line_start']}-{z['line_end']}, "
        f"{z['preset']}, conf {z['mean_confidence']:.2f}, lex3={z['lex3']}) ===\n{z['text']}"
        for z in zones
        if z["text"].strip()
    ]
    total_words = sum(z["word_count"] for z in zones)
    total_lex3 = sum(z["lex3"] for z in zones)
    mean_conf = round(
        sum(l["confidence"] for l in chosen_lines) / max(1, len(chosen_lines)), 4
    )

    return {
        "mode": "multilingual_line_decomposition",
        "is_multilingual": is_multilingual,
        "has_two_columns": has_two_cols,
        "scripts_detected": sorted(substantive_scripts or list(script_line_counts.keys())),
        "script_line_counts": dict(script_line_counts),
        "line_count": len(chosen_lines),
        "zone_count": len(zones),
        "total_words": total_words,
        "total_lex3": total_lex3,
        "mean_confidence": mean_conf,
        "zones": [
            {k: v for k, v in z.items() if k != "lines"}
            for z in zones
        ],
        "lines": chosen_lines,
        "combined_text": "\n\n".join(combined_sections),
    }


def transcribe_multilingual_page(
    image_path: Path | str,
    *,
    scripts: tuple[str, ...] = ("hebrew", "arabic"),
    presets: dict[str, str] | None = None,
    allow_contrast: bool = True,
    runner: OcrRunnerFn | None = None,
) -> dict[str, Any]:
    """Run multi-lingual line-level decomposition & reassembly on a mixed-script manuscript scan."""
    run_ocr = runner or _default_kraken_runner
    bgr_full = _load_bgr(image_path)
    parch_raw, mask, crop_box = isolate_parchment_clean(bgr_full)
    parch = erase_non_parchment_mat(parch_raw, mask)
    parch, mask, deskew_deg = detect_and_level_tilted_scrap(parch, mask)
    parch_padded = _pad_parchment(parch)

    pages_by_script: dict[str, tuple[OcrPage, str]] = {}
    pass_variants: dict[str, str] = {}
    preset_overrides = presets or {}

    for raw_sc in scripts:
        sc = (raw_sc or "").strip().lower()
        if not sc:
            continue
        preset = (preset_overrides.get(sc) or "").strip() or default_kraken_preset_for_script(sc)
        if sc == "arabic" and preset == "arabic_documentary_ft":
            # Prefer bookhand/general model when unspecified or keep installed preset
            preset = preset if preset in KRAKEN_MODELS else "arabic_muharaf"
        rtl = bool((KRAKEN_MODELS.get(preset) or {}).get("rtl", sc in {"hebrew", "arabic"}))
        page, vname = _best_pass_for_script(
            parch_padded, sc, preset, rtl, run_ocr, allow_contrast=allow_contrast
        )
        pages_by_script[sc] = (page, preset)
        pass_variants[sc] = vname

    merged = align_and_select_multilingual_lines(pages_by_script)
    merged["crop_box"] = list(crop_box)
    merged["deskew_deg"] = deskew_deg
    merged["scripts_tested"] = list(pages_by_script.keys())
    merged["pass_variants"] = pass_variants
    merged["model_used"] = " + ".join(f"{sc}:{pr}" for sc, (_, pr) in pages_by_script.items())
    return merged
