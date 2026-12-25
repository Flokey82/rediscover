"""Unit tests for Track 3 (§14.6): CTC forced-alignment bridge, Arabic/Syriac joining engine,
Devanagari shirorekha/aksara engine, European cursive bigrams, and preserve_diacritics=True."""

from __future__ import annotations

import numpy as np

from rediscover.ocr.synth_lab.allograph_font import (
    AllographBank,
    AllographGlyph,
    _parse_gt_tokens,
)
from rediscover.ocr.synth_lab.cursive_living_font import (
    classify_joining_positions,
    ctc_viterbi_forced_align,
    extract_ctc_char_boxes,
    harvest_bank_via_ctc_alignment,
    measure_join_anchors,
    render_cursive_european_line,
    render_devanagari_living_font_line,
    render_joining_living_font_line,
    segment_devanagari_aksaras,
    segment_paws,
    separate_rasm_and_dots,
    tokenize_cursive_with_ligatures,
)


def _make_dummy_glyph(ch: str, w: int = 24, h: int = 36, with_dot: bool = False) -> AllographGlyph:
    a = np.zeros((h, w), dtype=np.uint8)
    # Draw crisp stroke body near baseline y=26
    a[18:28, 3 : w - 3] = 220
    a[12:28, w // 2 - 2 : w // 2 + 2] = 230
    if with_dot:
        a[4:8, w // 2 - 2 : w // 2 + 2] = 210
    return AllographGlyph(
        char=ch,
        alpha=a,
        baseline_y=26.0,
        advance_px=float(w),
        origin_id="test_scribe",
        script="arabic",
        source_stem="test_ms",
        line_id="test_l0",
        confidence=0.95,
        is_rtl=False,
        quality_score=0.95,
    )


def test_ctc_viterbi_forced_align_and_boxes_ltr_and_rtl() -> None:
    # Build crisp synthetic CTC posteriors for "aba" (ids 1, 2, 1) with blank=0 across T=12 frames
    T, C = 12, 4
    probs = np.full((T, C), 0.02, dtype=np.float64)
    probs[:, 0] = 0.94
    probs[1:3, 1], probs[1:3, 0] = 0.92, 0.02  # 'a'
    probs[5:7, 2], probs[5:7, 0] = 0.92, 0.02  # 'b'
    probs[9:11, 1], probs[9:11, 0] = 0.92, 0.02  # 'a'
    lp = np.log(probs)
    spans = ctc_viterbi_forced_align(lp, [1, 2, 1], blank_id=0)
    assert len(spans) == 3
    assert spans[0][1] <= 2 and spans[1][1] <= 6 and spans[2][1] >= 9
    assert all(s[3] > 0.85 for s in spans)

    # LTR char boxes strictly increasing in X
    id_to_char = {0: "", 1: "a", 2: "b"}
    boxes_ltr = extract_ctc_char_boxes(probs, id_to_char, "aba", 240, 48, rtl=False)
    assert [b["char"] for b in boxes_ltr] == ["a", "b", "a"]
    assert boxes_ltr[0]["bbox"][0] < boxes_ltr[1]["bbox"][0] < boxes_ltr[2]["bbox"][0]

    # RTL char boxes strictly decreasing in X (first logical char on the right!)
    id_to_ar = {0: "", 1: "ك", 2: "ت", 3: "ب"}
    probs_ar = np.full((T, 4), 0.02, dtype=np.float64)
    probs_ar[:, 0] = 0.94
    probs_ar[1:3, 1], probs_ar[1:3, 0] = 0.92, 0.02
    probs_ar[5:7, 2], probs_ar[5:7, 0] = 0.92, 0.02
    probs_ar[9:11, 3], probs_ar[9:11, 0] = 0.92, 0.02
    boxes_rtl = extract_ctc_char_boxes(
        probs_ar, id_to_ar, "كتب", 240, 48, rtl=True, positional_joining_script="arabic", group_paws=True
    )
    keys = [b["char"] for b in boxes_rtl]
    assert "كتب" in keys  # Atomic PAW harvested!
    assert "ك@init" in keys and "ت@med" in keys and "ب@fin" in keys
    init_b = next(b for b in boxes_rtl if b["char"] == "ك@init")
    fin_b = next(b for b in boxes_rtl if b["char"] == "ب@fin")
    assert init_b["bbox"][0] > fin_b["bbox"][0]  # RTL right-to-left geometry!


def test_harvest_bank_via_ctc_alignment_zero_leakage() -> None:
    img = np.full((48, 240, 3), 235, dtype=np.uint8)
    img[14:34, 20:60] = 35
    img[14:34, 95:145] = 35
    img[14:34, 175:220] = 35
    T, C = 12, 4
    probs = np.full((T, C), 0.02, dtype=np.float64)
    probs[:, 0] = 0.94
    probs[1:3, 1], probs[1:3, 0] = 0.92, 0.02
    probs[5:7, 2], probs[5:7, 0] = 0.92, 0.02
    probs[9:11, 3], probs[9:11, 0] = 0.92, 0.02

    bank = harvest_bank_via_ctc_alignment(
        [
            {"image_bgr": img, "gt_text": "abc", "probs": probs, "id_to_char": {0: "", 1: "a", 2: "b", 3: "c"}, "source_stem": "train_001"},
            {"image_bgr": img, "gt_text": "abc", "probs": probs, "id_to_char": {0: "", 1: "a", 2: "b", 3: "c"}, "source_stem": "eval_secret"},
        ],
        bank_id="ctc_test",
        script="latin",
        exclude_stems={"eval_secret"},
    )
    assert bank.zero_leakage_verified is True
    assert bank.eval_overlap_count == 0
    assert set(bank.glyphs_by_char.keys()) >= {"a", "b", "c"}


def test_arabic_and_syriac_joining_paws_and_rendering() -> None:
    # "كتاب" (kitab): kaf(init)-ta(med)-alif(fin) | ba(iso) -> 2 PAWs!
    jinfo = classify_joining_positions("كتاب", script="arabic")
    assert [(c, p) for c, p, _, _ in jinfo] == [("ك", "init"), ("ت", "med"), ("ا", "fin"), ("ب", "iso")]
    assert segment_paws("كتاب", script="arabic") == ["كتا", "ب"]

    # Syriac: Beth (D) + Alaph (R) + Mim (D) -> Beth(init)-Alaph(fin) | Mim(iso)
    syr_word = "\u0712\u0710\u0721"
    sj = classify_joining_positions(syr_word, script="syriac")
    assert [p for _, p, _, _ in sj] == ["init", "fin", "iso"]
    assert segment_paws(syr_word, script="syriac") == ["\u0712\u0710", "\u0721"]

    # Rasm vs floating dot separation + join anchors
    g_dot = _make_dummy_glyph("ب@iso", with_dot=True)
    rasm, dots = separate_rasm_and_dots(g_dot.alpha, g_dot.baseline_y)
    assert int(np.count_nonzero(rasm)) > 0 and int(np.count_nonzero(dots)) > 0
    yl, yr = measure_join_anchors(g_dot.alpha, g_dot.baseline_y)
    assert 10.0 <= yl <= 32.0 and 10.0 <= yr <= 32.0

    bank = AllographBank(
        bank_id="ar_test",
        script="arabic",
        is_rtl=True,
        origin_ids=["test"],
        median_line_height_px=36.0,
        space_advance_px=16.0,
        glyphs_by_char={
            "ك@init": [_make_dummy_glyph("ك@init")],
            "ت@med": [_make_dummy_glyph("ت@med")],
            "ا@fin": [_make_dummy_glyph("ا@fin")],
            "ب@iso": [_make_dummy_glyph("ب@iso", with_dot=True)],
        },
    )
    line = render_joining_living_font_line(bank, "كتاب ب", seed=7, bridge_kashida=True)
    assert line.image_bgr.shape[0] >= 60 and line.image_bgr.shape[1] >= 96
    assert line.text == "كتاب ب"


def test_devanagari_aksaras_and_shirorekha_rendering() -> None:
    # "नमस्ते" -> ['न', 'म', 'स्ते'] (conjunct स् + ते grouped as 1 akṣara!)
    aks = segment_devanagari_aksaras("नमस्ते")
    assert aks == ["न", "म", "स्ते"]
    bank = AllographBank(
        bank_id="deva_test",
        script="sanskrit",
        is_rtl=False,
        origin_ids=["test"],
        median_line_height_px=38.0,
        space_advance_px=16.0,
        glyphs_by_char={k: [_make_dummy_glyph(k)] for k in ("न", "म", "स्ते", "स", "त")},
    )
    line = render_devanagari_living_font_line(bank, "नमस्ते नम", seed=11, synthesize_shirorekha=True)
    assert line.image_bgr.shape[1] >= 96
    assert line.script == "sanskrit"


def test_cursive_european_ligatures_and_preserve_diacritics() -> None:
    toks = tokenize_cursive_with_ligatures("schreiben", {"sch", "ei", "en", "r", "b"})
    assert toks == ["sch", "r", "ei", "b", "en"]

    bank = AllographBank(
        bank_id="kurrent_test",
        script="german",
        is_rtl=False,
        origin_ids=["test"],
        median_line_height_px=36.0,
        space_advance_px=15.0,
        glyphs_by_char={k: [_make_dummy_glyph(k)] for k in ("sch", "r", "ei", "b", "en")},
    )
    line = render_cursive_european_line(bank, "schreiben", seed=5, connect_upstrokes=True)
    assert line.image_bgr.shape[1] >= 96

    # preserve_diacritics=True preserves NFC precomposed Greek/Latin accents instead of stripping!
    t_strip = _parse_gt_tokens("καὶ λόγος", preserve_diacritics=False)
    t_keep = _parse_gt_tokens("καὶ λόγος", preserve_diacritics=True)
    assert t_strip is not None and t_keep is not None
    assert t_strip[0]["letters"] == "και" and t_strip[1]["letters"] == "λογος"
    assert t_keep[0]["letters"] == "καὶ" and t_keep[1]["letters"] == "λόγος"
