"""Tests for the 2026-11-28 OCR layout-lab additions (mask hole fix, glyph-level orientation layers,
flow-line word chaining, corpus lexicon scoring, mirror recipe)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from rediscover.ocr.escalation import escalate_ocr_page
from rediscover.ocr.flowlines import reconstruct_flow
from rediscover.ocr.layout import (
    fill_mask_holes,
    isolate_parchment_clean,
    probe_contrast_uniformity,
    segment_orientation_layers,
)
from rediscover.ocr.lexicon import lexical_page_score, lexicon_hits
from rediscover.ocr.preprocess import apply_preprocess_recipe
from rediscover.ocr.schema import OcrLine, OcrPage


def _two_direction_page() -> np.ndarray:
    img = np.full((720, 620, 3), (185, 200, 215), dtype=np.uint8)
    for y in range(40, 680, 28):
        for x in range(35, 340, 26):
            cv2.rectangle(img, (x, y), (x + 18, y + 9), (32, 28, 25), -1)
    for x in range(435, 590, 28):
        for y in range(40, 660, 26):
            cv2.rectangle(img, (x, y), (x + 9, y + 18), (32, 28, 25), -1)
    return img


def test_fill_mask_holes_restores_dark_ink() -> None:
    m = np.full((100, 100), 255, np.uint8)
    m[40:60, 40:60] = 0  # interior hole (e.g. bold black ink classified as 'dark mat')
    m[:, :5] = 0  # genuine background touching the border
    out = fill_mask_holes(m)
    assert out[50, 50] == 255
    assert out[50, 2] == 0


def test_isolate_parchment_keeps_black_strokes_inside_mask() -> None:
    img = np.full((400, 300, 3), (20, 20, 20), np.uint8)  # black mat
    img[40:360, 30:270] = (170, 190, 210)  # parchment
    cv2.rectangle(img, (100, 150), (200, 175), (5, 5, 5), -1)  # very dark (V<42) bold stroke
    _, mask, _ = isolate_parchment_clean(img)
    ys, xs = np.nonzero(mask)
    assert mask[150 - ys.min() + 10, 150 - xs.min()] == 255


def test_orientation_layers_separate_glyph_families() -> None:
    res = segment_orientation_layers(_two_direction_page())
    fams = {l["family"]: l for l in res["layers"]}
    assert "h" in fams and "v" in fams
    assert abs(abs(fams["v"]["angle_deg"]) - 90) <= 12
    assert abs(fams["h"]["angle_deg"]) <= 12
    # vertical layer is rotated: its long side follows the (former) column height
    vh, vw = fams["v"]["image_bgr"].shape[:2]
    assert vw > vh


def test_flow_reconstruction_chains_words_into_lines() -> None:
    img = np.full((300, 700, 3), (190, 200, 210), np.uint8)
    for row, y in enumerate((60, 140, 220)):
        for i in range(8):
            x = 40 + i * 80
            yy = y + int(14 * np.sin(i * 0.5 + row))  # wavy baseline
            for k in range(4):
                cv2.rectangle(img, (x + k * 13, yy), (x + k * 13 + 9, yy + 14), (30, 28, 25), -1)
    res = reconstruct_flow(img, crop=False)
    assert len(res["words"]) >= 16
    long_chains = [it for it in res["items"] if it["n"] >= 4]
    assert len(long_chains) >= 2


def test_lexicon_scoring_prefers_attested_words() -> None:
    lex = Counter({"דינאר": 50, "אלגמיע": 20, "מאיה": 30})
    good = lexicon_hits("אלגמיע מאיה דינאר", "hebrew", lexicon=lex)
    bad = lexicon_hits("ראניד היאמ עימגלא", "hebrew", lexicon=lex)
    assert good["lex3"] == 3 and bad["lex3"] == 0
    assert lexical_page_score("x", 0.9, "latin") == 0.0


def test_mirror_recipe_flips_horizontally(tmp_path: Path) -> None:
    img = np.full((120, 200, 3), (200, 200, 200), np.uint8)
    img[:, :40] = (0, 0, 0)
    src = tmp_path / "in.png"
    cv2.imwrite(str(src), img)
    prep = apply_preprocess_recipe(src, tmp_path / "out.png", recipe="raw", mirror=True)
    out = cv2.imread(str(prep.image_path))
    assert out[60, 190].mean() < 30 and out[60, 10].mean() > 150


def test_probe_contrast_uniformity_distinguishes_uniform_patchy_and_faint() -> None:
    # 1. Uniform dark text everywhere
    unif = np.full((360, 480, 3), (185, 195, 205), np.uint8)
    for y in range(25, 340, 24):
        cv2.line(unif, (20, y), (460, y), (35, 35, 35), 4)
    p_unif = probe_contrast_uniformity(unif)
    assert p_unif["status"] == "uniform"
    assert p_unif["needs_contrast_rescue"] is False

    # 2. Patchy: crisp left side, badly faded center/right
    patchy = np.full((360, 480, 3), (185, 195, 205), np.uint8)
    for y in range(25, 340, 24):
        cv2.line(patchy, (20, y), (140, y), (30, 30, 30), 4)
        cv2.line(patchy, (160, y), (460, y), (162, 170, 178), 4)
    p_patchy = probe_contrast_uniformity(patchy)
    assert p_patchy["status"] == "patchy"
    assert p_patchy["needs_contrast_rescue"] is True

    # 3. Globally faint
    faint = np.full((360, 480, 3), (185, 195, 205), np.uint8)
    for y in range(25, 340, 24):
        cv2.line(faint, (20, y), (460, y), (168, 176, 184), 4)
    p_faint = probe_contrast_uniformity(faint)
    assert p_faint["status"] == "globally_faint"
    assert p_faint["is_globally_faint"] is True


def test_escalation_ladder_stages_0_through_4(tmp_path: Path, monkeypatch) -> None:
    # Stub corpus lexicon so tests are self-contained and deterministic
    from rediscover.ocr import lexicon as lex_mod

    heb_lex = Counter({"אלגמיע": 50, "מאיה": 40, "דינארא": 30, "אחד": 50, "וסבעין": 30, "דינאר": 50, "מולאי": 40, "שלום": 50, "אללה": 50, "כתאב": 50})
    ar_lex = Counter({"الذي": 50, "صاحبه": 40, "الامساك": 30, "عسر": 30, "البول": 30, "درهم": 40, "ونصف": 30})
    monkeypatch.setattr(lex_mod, "load_pgp_lexicon", lambda s="hebrew", **kw: heb_lex if s == "hebrew" else ar_lex)

    def _mk_page(txt: str, conf: float = 0.85) -> OcrPage:
        lines = [OcrLine(text=l, confidence=conf) for l in txt.splitlines() if l.strip()]
        return OcrPage(page_num=1, image_path="", text=txt, engine="mock", model_used="mock", confidence=conf, lines=lines)

    # Case A: Uniform crisp page -> Stage 1 fast-path (no Stage 2/3 calls!)
    unif = np.full((360, 480, 3), (185, 195, 205), np.uint8)
    for y in range(25, 340, 24):
        cv2.line(unif, (20, y), (460, y), (35, 35, 35), 4)
    p_unif = tmp_path / "unif.png"
    cv2.imwrite(str(p_unif), unif)
    calls: list[str] = []

    def runner_stage1(bgr: np.ndarray, preset: str, rtl: bool) -> OcrPage:
        calls.append(preset)
        return _mk_page("אלגמיע מאיה דינארא אחד וסבעין דינאר מולאי שלום אללה כתאב", 0.90)

    r1 = escalate_ocr_page(p_unif, script="hebrew", kraken_preset="hebrew_genizah_ft", runner=runner_stage1)
    assert r1["highest_stage"] == "stage1_default"
    assert r1["needs_investigation"] is False
    assert len(calls) == 1  # single cheap pass!

    # Case B: Patchy page -> Stage 2 triggers sauvola and wins
    patchy = np.full((360, 480, 3), (185, 195, 205), np.uint8)
    for y in range(25, 340, 24):
        cv2.line(patchy, (20, y), (140, y), (30, 30, 30), 4)
        cv2.line(patchy, (160, y), (460, y), (162, 170, 178), 4)
    p_patchy = tmp_path / "patchy.png"
    cv2.imwrite(str(p_patchy), patchy)
    seen_b = {"n": 0}

    def runner_stage2(bgr: np.ndarray, preset: str, rtl: bool) -> OcrPage:
        seen_b["n"] += 1
        if seen_b["n"] == 1:
            return _mk_page("אלגמיע מאיה", 0.72)  # partial raw crop
        return _mk_page("אלגמיע מאיה דינארא אחד וסבעין דינאר מולאי שלום אללה כתאב", 0.82)

    r2 = escalate_ocr_page(p_patchy, script="hebrew", kraken_preset="hebrew_genizah_ft", runner=runner_stage2)
    assert r2["highest_stage"] == "stage2_contrast_rescue"
    assert r2["total_lex3"] == 10
    assert r2["needs_investigation"] is False

    # Case C: Cross-script mismatch (Arabic scan routed as Hebrew) -> Stage 3b rescues it!
    def runner_cross_script(bgr: np.ndarray, preset: str, rtl: bool) -> OcrPage:
        if "arabic" in preset:
            return _mk_page("الذي صاحبه عسر الامساك البول درهم ونصف", 0.84)
        return _mk_page("א ב", 0.45)

    r3 = escalate_ocr_page(p_unif, script="hebrew", kraken_preset="hebrew_genizah_ft", runner=runner_cross_script)
    assert r3["detected_script"] == "arabic"
    assert r3["highest_stage"] == "stage3b_cross_script"
    assert r3["needs_investigation"] is False

    # Case D: Truly unreadable -> Stage 4 yelps and appends to investigation JSONL!
    inv_log = tmp_path / "needs_investigation.jsonl"
    r4 = escalate_ocr_page(
        p_unif,
        script="hebrew",
        kraken_preset="hebrew_genizah_ft",
        investigation_log_path=inv_log,
        runner=lambda bgr, preset, rtl: _mk_page("", 0.0),
    )
    assert r4["highest_stage"] == "stage4_needs_investigation"
    assert r4["needs_investigation"] is True
    assert r4["yelp"].startswith("YELP:")
    assert inv_log.exists() and "low_lex3" in inv_log.read_text(encoding="utf-8")


def test_tilted_jts_scrap_levels_to_single_horizontal_block() -> None:
    """A rectangular parchment scrap tilted ~-40° on white graph paper must level into 1 clean horizontal block."""
    from rediscover.ocr.layout import analyze_manuscript_layout, _rotate_image_bound

    # Draw a crisp tan rectangular parchment with horizontal text lines, then tilt it by +40° onto white grid paper
    parch = np.full((420, 280, 3), (115, 148, 185), dtype=np.uint8)
    for y in range(36, 390, 34):
        for x in range(22, 255, 22):
            cv2.rectangle(parch, (x, y), (x + 14, y + 12), (65, 72, 85), -1)

    rot = _rotate_image_bound(parch, 40.0, border_val=(242, 242, 242))
    canvas = np.full((760, 720, 3), (242, 242, 242), dtype=np.uint8)
    # Faint JTS graph paper grid lines
    for gx in range(0, 720, 36):
        cv2.line(canvas, (gx, 0), (gx, 760), (218, 218, 222), 1)
    for gy in range(0, 760, 36):
        cv2.line(canvas, (0, gy), (720, gy), (218, 218, 222), 1)
    rh, rw = rot.shape[:2]
    y0, x0 = (760 - rh) // 2, (720 - rw) // 2
    mask_p = (rot[:, :, 2] - rot[:, :, 0]) > 20
    canvas[y0 : y0 + rh, x0 : x0 + rw][mask_p] = rot[mask_p]

    lay = analyze_manuscript_layout(canvas, rtl=True, include_b64=False)
    assert abs(lay["deskew_deg"]) >= 30.0
    assert lay["block_count"] == 1
    assert lay["blocks"][0]["kind"] == "main_horizontal"
    assert abs(lay["blocks"][0]["angle_deg"]) <= 12.0


def test_bifolium_gutter_splits_real_spread_and_rejects_degraded_single_page() -> None:
    """Bifolium detector must split a real 2-page spread (Right->Left in RTL) but NOT a single page with a faded center."""
    from rediscover.ocr.layout import analyze_manuscript_layout, detect_bifolium_gutter

    # 1. Real 2-page landscape bifolium (900x600) with top/bottom V-notch + center crease + two clean columns
    bif = np.full((600, 900, 3), (125, 160, 195), dtype=np.uint8)
    mask = np.full((600, 900), 255, dtype=np.uint8)
    # Top & bottom V-notches around x=450
    pts_top = np.array([[425, 0], [475, 0], [450, 38]], dtype=np.int32)
    pts_bot = np.array([[425, 600], [475, 600], [450, 562]], dtype=np.int32)
    cv2.fillPoly(mask, [pts_top, pts_bot], 0)
    cv2.fillPoly(bif, [pts_top, pts_bot], (180, 90, 20))
    # Subtle vertical center fold crease at x=450
    cv2.line(bif, (450, 40), (450, 560), (95, 125, 155), 2)
    # Left leaf lines (x: 40..405) & Right leaf lines (x: 495..860)
    for y in range(60, 540, 34):
        for x in range(45, 395, 28):
            cv2.rectangle(bif, (x, y), (x + 18, y + 11), (35, 32, 30), -1)
        for x in range(500, 850, 28):
            cv2.rectangle(bif, (x, y), (x + 18, y + 11), (35, 32, 30), -1)

    det = detect_bifolium_gutter(bif, mask)
    assert det["is_bifolium"] is True
    assert 425 <= det["split_x"] <= 475

    lay = analyze_manuscript_layout(bif, rtl=True, include_b64=False)
    assert lay["block_count"] == 2
    assert lay["blocks"][0]["block_id"] == "page_1_right"
    assert lay["blocks"][1]["block_id"] == "page_2_left"

    # 2. Single wide page (900x600) with continuous horizontal prose lines that merely fade in a central blotch
    single = np.full((600, 900, 3), (125, 160, 195), dtype=np.uint8)
    s_mask = np.full((600, 900), 255, dtype=np.uint8)
    for row_i, y in enumerate(range(60, 540, 34)):
        x_off = (row_i * 9) % 24
        for x in range(45 + x_off, 855, 28):
            # Mild fading in the center, still real horizontal text lines across the page
            col = (88, 108, 132) if 380 <= x <= 520 else (35, 32, 30)
            cv2.rectangle(single, (x, y), (x + 19, y + 11), col, -1)
    det_s = detect_bifolium_gutter(single, s_mask)
    assert det_s["is_bifolium"] is False


def test_writing_chaos_index_and_missed_ink_detector() -> None:
    """Neat ruled bookhand must score low chaos; chaotic multi-dir irregular page must score higher + missed-ink alert."""
    from rediscover.ocr.layout import measure_writing_chaos

    # 1. Neat regular horizontal bookhand (uniform spacing, uniform glyph height, single direction, crisp ink)
    neat = np.full((600, 500, 3), (185, 200, 215), dtype=np.uint8)
    for y in range(40, 560, 32):
        for x in range(30, 460, 26):
            cv2.rectangle(neat, (x, y), (x + 17, y + 12), (28, 25, 22), -1)
    r_neat = measure_writing_chaos(neat, ocr_word_count=120)
    assert r_neat["chaos_score"] < 0.35
    assert r_neat["est_word_blobs"] >= 40
    assert r_neat["missed_writing_alert"] is False

    # Same rich writing page, but OCR only returned 4 words -> MUST trigger missed_writing_alert!
    r_missed = measure_writing_chaos(neat, ocr_word_count=4)
    assert r_missed["missed_writing_alert"] is True

    # 2. Chaotic scratchpad: mixed horizontal + vertical + diagonal blobs, wildly varying glyph sizes & spacing + faded half
    rng = np.random.default_rng(7)
    chaos = np.full((600, 500, 3), (185, 200, 215), dtype=np.uint8)
    # Horizontal cramped erratic lines on top half
    for y in [35, 58, 95, 112, 165, 198, 240]:
        for x in range(25, 460, 32):
            gh = int(rng.integers(7, 34))
            gw = int(rng.integers(8, 30))
            col = (145, 155, 165) if x > 280 else (28, 25, 22)
            cv2.rectangle(chaos, (x, y), (x + gw, y + gh), col, -1)
    # Vertical columns on bottom half
    for x in [45, 95, 145, 210, 265, 325, 390]:
        for y in range(310, 560, 28):
            cv2.rectangle(chaos, (x, y), (x + 11, y + 19), (28, 25, 22), -1)
    r_chaos = measure_writing_chaos(chaos)
    assert r_chaos["chaos_score"] > r_neat["chaos_score"] + 0.15


def test_isolate_parchment_keeps_multi_piece_fragments_in_same_frame() -> None:
    """Two detached parchment pieces stacked in one JTS glass frame (e.g. ENA 2805.17) must BOTH be preserved."""
    canvas = np.full((800, 600, 3), (242, 242, 242), dtype=np.uint8)
    # Top parchment piece + bottom detached parchment piece (warm tan)
    canvas[60:340, 80:520] = (120, 152, 188)
    canvas[420:720, 90:500] = (122, 154, 190)
    # Narrow white/black shelfmark strip at far right (must NOT be kept)
    canvas[650:740, 560:585] = (20, 20, 20)
    parch, mask, box = isolate_parchment_clean(canvas)
    # Bounding box must span BOTH top and bottom pieces (height > 550px, not just 280px!)
    assert parch.shape[0] >= 580
    assert box[1] <= 70 and box[3] >= 710

    from rediscover.ocr.layout import detect_detached_fragments, enhance_patch_variants, probe_ink_chromaticity

    pieces = detect_detached_fragments(parch, mask)
    assert len(pieces) == 2
    assert pieces[0]["bbox"][1] < pieces[1]["bbox"][1]

    # Reddish/rubricated iron-gall ink (high R, low B) must be flagged by probe_ink_chromaticity
    red_img = np.full((360, 480, 3), (140, 170, 195), dtype=np.uint8)
    for y in range(40, 320, 28):
        cv2.line(red_img, (30, y), (450, y), (55, 85, 165), 4)  # reddish-brown strokes (BGR)
    cp = probe_ink_chromaticity(red_img)
    assert cp["is_reddish_ink"] is True
    assert cp["blue_contrast"] > cp["red_contrast"] * 1.5
    sw = enhance_patch_variants(red_img)["variants"]
    assert "blue_sauvola" in sw
