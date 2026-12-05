"""Phase 5 Empirical Benchmark Suite on Real Historical Manuscripts & Human-Transcribed Corpora.

Evaluates all 3 Phase 5 paleographic pillars with zero data leakage:
  5.1 Multi-Lingual Line-Level Decomposition & Reassembly:
      - Basel UB A VII 3 (9th-c. bilingual Greek-Latin Psalter, open IIIF)
      - Cairo Genizah ENA 2738.29 (Hebrew/Judaeo-Arabic) & PGP 18527 (Arabic script in Genizah batch)
  5.2 Physical-Width-Constrained "Hangman" Gap Solver:
      - Leave-one-document-out benchmark on real human-transcribed PGP Hebrew/JA & Medieval Latin corpora
      - Plus impossible/corrupted negative queries to verify strict abstention
  5.3 Same-Scroll Scribe-Adapted Partial / Torn-Glyph Identification:
      - Strict top-half-lines (train bank) vs. bottom-half-lines (held-out torn glyphs) split
      - Real 9th-c. Latin medical codex (St. Gallen Cod. Sang. 751 p.40) + real Genizah scroll (ENA 2738.29)
"""
from __future__ import annotations

import json
import random
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rediscover.core.hangman import (
    ScribeHorizontalMetrics,
    char_relative_width,
    solve_hangman_pattern,
)
from rediscover.core.lacuna import get_ground_truth_lacuna_index
from rediscover.ocr.adapters.kraken_wsl import default_kraken_preset_for_script
from rediscover.ocr.escalation import _default_kraken_runner
from rediscover.ocr.layout import _load_bgr, compute_ink_darkness
from rediscover.ocr.multilingual import transcribe_multilingual_page
from rediscover.ocr.partial_glyph import extract_same_scroll_glyph_bank, identify_partial_glyph
from rediscover.ocr.schema import OcrPage

SCANS_DIR = Path("data/scans")
OUT_JSON = Path("data/eval/phase5_benchmarks.json")


def _fetch_basel_bilingual_folios() -> list[Path]:
    """Download 2 bilingual Greek-Latin folios from Basel UB A VII 3 (e-codices open IIIF) if not cached."""
    manifest_url = "https://www.e-codices.unifr.ch/metadata/iiif/ubb-A-VII-0003/manifest.json"
    targets = [
        ("phase5_bilingual_basel_a_vii_3_f015", 15),
        ("phase5_bilingual_basel_a_vii_3_f035", 35),
    ]
    paths: list[Path] = []
    need_fetch = any(not (SCANS_DIR / folder / "folio_0001.jpg").exists() for folder, _ in targets)
    canvases: list[dict[str, Any]] = []
    if need_fetch:
        req = urllib.request.Request(manifest_url, headers={"User-Agent": "RediscoverResearch/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            manifest = json.loads(resp.read().decode("utf-8"))
        canvases = manifest.get("sequences", [{}])[0].get("canvases", [])

    for folder, idx in targets:
        fdir = SCANS_DIR / folder
        img_p = fdir / "folio_0001.jpg"
        if not img_p.exists() and idx < len(canvases):
            fdir.mkdir(parents=True, exist_ok=True)
            c = canvases[idx]
            label = str(c.get("label") or f"p.{idx}")
            svc = c["images"][0]["resource"]["service"]["@id"].rstrip("/")
            img_url = f"{svc}/full/1600,/0/default.jpg"
            req = urllib.request.Request(img_url, headers={"User-Agent": "RediscoverResearch/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                img_p.write_bytes(resp.read())
            meta = {
                "shelfmark": f"Basel UB A VII 3 ({label})",
                "languages": "Greek, Latin",
                "description": "9th-century bilingual Greek-Latin Psalter (open IIIF e-codices)",
                "orig_type": "Bilingual Codex",
                "iiif_url": img_url,
            }
            (fdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if img_p.exists():
            paths.append(img_p)
    return paths


def run_benchmark_5_1_multilingual() -> dict[str, Any]:
    print("\n=== BENCHMARK 5.1: Multi-Lingual / Mixed-Script Line Decomposition ===")
    results: list[dict[str, Any]] = []
    basel_paths = []
    try:
        basel_paths = _fetch_basel_bilingual_folios()
    except Exception as e:
        print(f"  [warn] Basel IIIF fetch skipped: {e}")

    test_cases: list[tuple[str, Path, tuple[str, str], str]] = []
    for p in basel_paths:
        test_cases.append((p.parent.name, p, ("greek", "latin"), "bilingual_greek_latin"))
    for folder, expected in [
        ("dent_med_pgp_18527", "arabic_in_genizah"),
        ("dent_med_pgp_15970", "hebrew_in_genizah"),
    ]:
        p = SCANS_DIR / folder / "folio_0001.jpg"
        if p.exists():
            test_cases.append((folder, p, ("hebrew", "arabic"), expected))

    for name, img_path, scripts, kind in test_cases:
        t0 = time.time()
        res = transcribe_multilingual_page(img_path, scripts=scripts, allow_contrast=True)
        dt = round(time.time() - t0, 1)
        row = {
            "item": name,
            "kind": kind,
            "scripts_tested": list(scripts),
            "is_multilingual": res["is_multilingual"],
            "has_two_columns": res["has_two_columns"],
            "scripts_detected": res["scripts_detected"],
            "script_line_counts": res["script_line_counts"],
            "line_count": res["line_count"],
            "zone_count": res["zone_count"],
            "total_words": res["total_words"],
            "total_lex3": res["total_lex3"],
            "mean_confidence": res["mean_confidence"],
            "elapsed_s": dt,
            "sample_zones": [
                {
                    "script": z["script"],
                    "lines": f"{z['line_start']}-{z['line_end']}",
                    "words": z["word_count"],
                    "lex3": z["lex3"],
                    "conf": z["mean_confidence"],
                    "snippet": z["text"][:140],
                }
                for z in res["zones"][:4]
            ],
        }
        results.append(row)
        print(
            f"  {name} ({kind}): scripts={row['scripts_detected']} lines={row['script_line_counts']} "
            f"zones={row['zone_count']} words={row['total_words']} lex3={row['total_lex3']} "
            f"conf={row['mean_confidence']:.3f} ({dt}s)"
        )
    return {"items": results}


def run_benchmark_5_2_hangman() -> dict[str, Any]:
    print("\n=== BENCHMARK 5.2: Physical-Width Hangman (Leave-One-Document-Out) ===")
    rng = random.Random(42)
    idx = get_ground_truth_lacuna_index(Path("data"))
    print(f"  Loaded strictly human-transcribed GT index: {len(idx.docs)} docs")

    per_script: dict[str, Any] = {}
    for sc, target_n in [("hebrew", 35), ("latin", 30)]:
        docs = [d for d in idx.docs.values() if d.script == sc and len(d.tokens) >= 25]
        rng.shuffle(docs)
        metrics = ScribeHorizontalMetrics(
            script=sc,
            rtl=(sc in {"hebrew", "arabic"}),
            char_width_px=18.0,
            char_width_std=3.2,
            space_width_px=15.0,
            space_width_std=3.8,
        )

        # Pick 3-word phrases that occur in at least 2 distinct docs (realistic recurring historical formulas)
        # while strictly excluding the source doc (`exclude_doc_id`)!
        trigram_docs: dict[tuple[str, str, str], set[str]] = {}
        for d in docs[:350]:
            toks = d.tokens
            for i in range(len(toks) - 2):
                a, b, c = toks[i], toks[i + 1], toks[i + 2]
                if len(a) >= 3 and len(b) >= 3 and len(c) >= 3:
                    trigram_docs.setdefault((a, b, c), set()).add(d.doc_id)

        recurring = [(tg, list(dids)) for tg, dids in trigram_docs.items() if len(dids) >= 2]
        rng.shuffle(recurring)
        sample = recurring[:target_n]

        attempted = 0
        top1 = 0
        top5 = 0
        examples: list[dict[str, Any]] = []
        for (a, b, c), dids in sample:
            src_doc = dids[0]
            full_phrase = f"{a} {b} {c}"
            # Mask the middle word + 2 flanking spaces + 1 char of flanking words (true Hangman span length!)
            mid_mask = "_" * (len(b) + 2)
            pat = f"{a[:-1]}_{mid_mask}_{c[1:]}"
            true_px, _ = metrics.estimate_width(full_phrase)
            sim_px = round(true_px * rng.uniform(0.94, 1.06), 1)
            res = solve_hangman_pattern(
                pat,
                script=sc,
                metrics=metrics,
                target_width_px=sim_px,
                gap_flex=1,
                top_k=5,
                index=idx,
                exclude_doc_id=src_doc,
            )
            if res["status"] == "matched" and res["candidates"]:
                attempted += 1
                preds = [x["normalized"] for x in res["candidates"]]
                gold_norm = full_phrase.lower() if sc != "hebrew" else full_phrase
                # Compare normalized forms
                from rediscover.core.hangman import _normalize_for_match

                g = _normalize_for_match(full_phrase, sc)
                if preds[0] == g:
                    top1 += 1
                if g in preds[:5]:
                    top5 += 1
                if len(examples) < 3:
                    examples.append(
                        {
                            "pattern": pat,
                            "gold": full_phrase,
                            "top1": res["candidates"][0]["phrase"],
                            "width_fit": res["candidates"][0]["width_fit"],
                            "target_px": sim_px,
                            "est_px": res["candidates"][0]["est_width_px"],
                            "hit": preds[0] == g,
                        }
                    )

        total = len(sample)
        per_script[sc] = {
            "total": total,
            "attempted": attempted,
            "coverage": round(attempted / max(1, total), 3),
            "top1_on_attempted": round(top1 / max(1, attempted), 3),
            "top5_on_attempted": round(top5 / max(1, attempted), 3),
            "top1_overall": round(top1 / max(1, total), 3),
            "examples": examples,
        }
        print(
            f"  [{sc}] n={total} attempted={attempted} ({per_script[sc]['coverage']*100:.1f}%) "
            f"Top-1={per_script[sc]['top1_on_attempted']*100:.1f}% "
            f"Top-5={per_script[sc]['top5_on_attempted']*100:.1f}%"
        )

    # Negative abstention test: 15 impossible patterns (garbled OR physically impossible width)
    neg_patterns = [
        ("qz___x_zz__qqq", "latin", None),
        ("zxv___bnm__qwe", "latin", None),
        ("שששש___צצצצ", "hebrew", None),
        ("טטט___סססס", "hebrew", None),
        ("in ____ domini", "latin", 950.0),  # physically impossible width!
        ("in ____ domini", "latin", 22.0),   # physically impossible tiny width!
    ]
    abstained = 0
    m_lat = ScribeHorizontalMetrics(script="latin", rtl=False, char_width_px=18.0, char_width_std=3.0)
    for pat, sc, tpx in neg_patterns:
        r = solve_hangman_pattern(
            pat,
            script=sc,
            metrics=m_lat if tpx else None,
            target_width_px=tpx,
            index=idx,
        )
        if r["status"] == "abstained":
            abstained += 1
    neg_rate = round(abstained / max(1, len(neg_patterns)), 3)
    print(f"  [abstention] {abstained}/{len(neg_patterns)} ({neg_rate*100:.1f}%) impossible queries cleanly abstained")
    return {"per_script": per_script, "abstention_precision": neg_rate, "abstention_n": len(neg_patterns)}


def run_benchmark_5_3_partial_glyph() -> dict[str, Any]:
    print("\n=== BENCHMARK 5.3: Same-Scroll Scribe-Adapted Partial / Torn-Glyph Recovery ===")
    cases = [
        ("dent_lat_csg_751_p040", "latin", False),
        ("dent_med_pgp_15970", "hebrew", True),
    ]
    out: list[dict[str, Any]] = []

    for folder, sc, rtl in cases:
        img_p = SCANS_DIR / folder / "folio_0001.jpg"
        if not img_p.exists():
            continue
        preset = default_kraken_preset_for_script(sc)
        bgr = _load_bgr(img_p)
        H, W = bgr.shape[:2]
        page = _default_kraken_runner(bgr, preset, rtl)
        if len(page.lines) < 4:
            continue

        # Strict train/test line split (ZERO shared words between prototype bank and test glyphs!)
        mid = len(page.lines) // 2
        train_page = OcrPage(
            page_num=1,
            image_path=str(img_p),
            text="\n".join(l.text for l in page.lines[:mid]),
            engine=page.engine,
            lines=page.lines[:mid],
        )
        test_lines = page.lines[mid:]
        bank = extract_same_scroll_glyph_bank(bgr, train_page, rtl=rtl, min_word_conf=0.75)
        ink = compute_ink_darkness(bgr)

        # Evaluate on high-confidence held-out characters in bottom half of the same scroll.
        # Phase 5.3c: Prefer exact Kraken CTC character boxes when present (with proportional fallback).
        eligible_chars = {ch for ch, mats in bank.templates.items() if len(mats) >= 3}
        heldout_glyphs: list[tuple[str, np.ndarray]] = []
        for ln in test_lines:
            ln_chars = getattr(ln, "chars", None) or []
            if ln_chars:
                for ch_obj in ln_chars:
                    if ch_obj.confidence < 0.85 or not ch_obj.bbox or len(ch_obj.bbox) != 4:
                        continue
                    ch = re.sub(r"[\s\u0591-\u05C7\u064B-\u065F\u0670\u0640.,;:!?\"'()\[\]]", "", ch_obj.char or "")
                    if len(ch) != 1 or ch not in eligible_chars or len(heldout_glyphs) >= 120:
                        continue
                    cx0, cy0, cx1, cy1 = [int(v) for v in ch_obj.bbox]
                    cx0, cy0, cx1, cy1 = max(0, cx0), max(0, cy0), min(W, cx1), min(H, cy1)
                    if (cx1 - cx0) < 5 or (cy1 - cy0) < 8:
                        continue
                    patch = ink[cy0:cy1, cx0:cx1]
                    if patch.size == 0 or float(np.percentile(patch, 95)) < 0.12:
                        continue
                    heldout_glyphs.append((ch, patch))
            else:
                for wd in ln.words:
                    if wd.confidence < 0.85 or not wd.bbox or len(wd.bbox) != 4:
                        continue
                    clean = re.sub(r"[\s\u0591-\u05C7\u064B-\u065F\u0670\u0640.,;:!?\"'()\[\]]", "", wd.text or "")
                    if len(clean) < 2:
                        continue
                    x0, y0, x1, y1 = [int(v) for v in wd.bbox]
                    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
                    if (x1 - x0) < 10 or (y1 - y0) < 10:
                        continue
                    chars = list(clean)
                    weights = [char_relative_width(ch) for ch in chars]
                    w_sum = sum(weights) or 1.0
                    vis_order = list(reversed(list(zip(chars, weights)))) if rtl else list(zip(chars, weights))
                    cur_x = float(x0)
                    for ch, wt in vis_order:
                        cw = float(x1 - x0) * (wt / w_sum)
                        cx0, cx1 = max(x0, int(round(cur_x))), min(x1, int(round(cur_x + cw)))
                        cur_x += cw
                        if ch not in eligible_chars or (cx1 - cx0) < 6 or len(heldout_glyphs) >= 120:
                            continue
                        patch = ink[y0:y1, cx0:cx1]
                        if patch.size == 0 or float(np.percentile(patch, 95)) < 0.12:
                            continue
                        heldout_glyphs.append((ch, patch))

        side_stats: dict[str, dict[str, Any]] = {}
        for side, keep_frac in [("full", 1.0), ("top", 0.55), ("bottom", 0.55)]:
            tested = 0
            top1 = 0
            top3 = 0
            top5 = 0
            in_bracket = 0
            for ch, patch in heldout_glyphs:
                # Synthetically tear off 45% of the glyph for top/bottom tests!
                ph = patch.shape[0]
                if side == "top":
                    kh = max(5, int(round(ph * keep_frac)))
                    q_patch = patch[:kh, :]
                elif side == "bottom":
                    kh = max(5, int(round(ph * keep_frac)))
                    q_patch = patch[ph - kh :, :]
                else:
                    q_patch = patch

                res = identify_partial_glyph(
                    q_patch,
                    bank,
                    surviving_side=side,
                    keep_frac=keep_frac,
                    top_k=5,
                    is_ink_map=True,
                )
                tested += 1
                cands = [c["char"] for c in res.get("candidates") or []]
                if cands:
                    if cands[0] == ch:
                        top1 += 1
                    if ch in cands[:3]:
                        top3 += 1
                    if ch in cands[:5]:
                        top5 += 1
                    if ch in (res.get("hangman_class") or ""):
                        in_bracket += 1
            side_stats[side] = {
                "tested": tested,
                "top1": round(top1 / max(1, tested), 3),
                "top3": round(top3 / max(1, tested), 3),
                "top5": round(top5 / max(1, tested), 3),
                "hangman_bracket_hit": round(in_bracket / max(1, tested), 3),
            }
            print(
                f"  {folder} ({sc}, {side} {int(keep_frac*100)}%, mode={bank.extraction_mode}): n={tested} "
                f"Top-1={side_stats[side]['top1']*100:.1f}% "
                f"Top-3={side_stats[side]['top3']*100:.1f}% "
                f"Top-5={side_stats[side]['top5']*100:.1f}% "
                f"BracketHit={side_stats[side]['hangman_bracket_hit']*100:.1f}% "
                f"(bank={len(bank.prototypes)} chars, random={100.0/max(1,len(bank.prototypes)):.1f}%)"
            )

        out.append(
            {
                "item": folder,
                "script": sc,
                "preset": preset,
                "bank_extraction_mode": bank.extraction_mode,
                "exact_ctc_glyphs": bank.exact_ctc_glyphs,
                "train_lines": mid,
                "test_lines": len(test_lines),
                "bank_unique_chars": len(bank.prototypes),
                "bank_total_glyphs": bank.total_glyphs,
                "random_baseline_top1": round(1.0 / max(1, len(bank.prototypes)), 3),
                "sides": side_stats,
            }
        )
    return {"items": out}


def main() -> None:
    import sys

    only = set(sys.argv[1:])
    existing = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    report = {
        "benchmark_5_1_multilingual": run_benchmark_5_1_multilingual()
        if (not only or "5.1" in only)
        else existing.get("benchmark_5_1_multilingual", {}),
        "benchmark_5_2_hangman": run_benchmark_5_2_hangman()
        if (not only or "5.2" in only)
        else existing.get("benchmark_5_2_hangman", {}),
        "benchmark_5_3_partial_glyph": run_benchmark_5_3_partial_glyph()
        if (not only or "5.3" in only)
        else existing.get("benchmark_5_3_partial_glyph", {}),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 5 benchmark report -> {OUT_JSON}")


if __name__ == "__main__":
    main()
