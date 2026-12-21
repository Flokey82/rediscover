"""Comprehensive unit tests for Wave 7/8 Per-Scribe Allograph 'Living Font' Harvester & Renderer.

Verifies:
  1. Deterministic pure-CPU monotonic Word + Character DP harvest on synthetic LTR Latin lines
  2. RTL Hebrew alignment accuracy + combining-mark stripping while preserving final forms (ך ם ן ף ץ)
  3. Per-character 24x24 medoid outlier filtering
  4. Per-character ensemble consensus mask stripping random left/right neighbor ink bleed
     while keeping true letter strokes 100% intact
  5. Hierarchical Document-First + Generalized Script-Prior (`ScriptConsensusPrior`) Empirical Bayes
     consensus masking: rare letters (n=2) cleanly trimmed via prior, common letters (n>=10)
     stay 100% document-specific
  6. Strict zero-leakage `exclude_stems` quarantine (`eval_overlap_count == 0`)
  7. Bit-exact `AllographBank.save` / `load` and `ScriptConsensusPrior.save` / `load` round-trips
  8. Anti-repeat variant sampling + RTL/LTR visual laydown in `render_living_font_line`
  9. End-to-end `IsolatedLine` -> `compose_multi_orient_page` + PAGE-XML integration
  10. `harvest_from_char_boxes` CTC forced-alignment importer (including cursive/PAW boxes)
  11. Readable ASCII/romanization labels & `render_allograph_contact_sheet` visual output
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from rediscover.ocr.synth_lab import (
    AllographBank,
    AllographGlyph,
    IsolatedLine,
    ScriptConsensusPrior,
    build_script_consensus_prior,
    compose_multi_orient_page,
    harvest_allograph_bank,
    harvest_from_char_boxes,
    readable_char_label,
    render_allograph_contact_sheet,
    render_living_font_line,
    render_living_font_lines,
    strip_combining_marks,
    trim_glyphs_via_consensus_mask,
    write_kraken_blla_pagexml,
)
from rediscover.ocr.synth_lab.allograph_font import (
    _apply_consensus_envelope_mask,
    _prune_char_outliers_medoid,
)


def _make_clean_latin_line(
    text: str,
    *,
    origin_id: str = "synth_lat",
    source_stem: str = "lat_page_01",
    line_id: str = "l0",
) -> IsolatedLine:
    """Render a crisp separated LTR Latin line using OpenCV Hershey font."""
    h, w = 84, max(420, len(text) * 28 + 60)
    img = np.full((h, w, 3), (238, 240, 242), dtype=np.uint8)
    yb = 58
    cv2.putText(img, text, (24, yb), cv2.FONT_HERSHEY_DUPLEX, 1.15, (22, 24, 28), 2, cv2.LINE_AA)
    return IsolatedLine(
        image_bgr=img,
        baseline=[(16.0, float(yb)), (float(w - 16), float(yb))],
        polygon=[(8.0, 8.0), (float(w - 8), 8.0), (float(w - 8), float(h - 8)), (8.0, float(h - 8))],
        text=text,
        origin_id=origin_id,
        script="latin",
        source_stem=source_stem,
        line_id=line_id,
    )


def _draw_distinct_hebrew_glyph(canvas: np.ndarray, ch: str, x0: int, y_top: int, w: int, h: int) -> None:
    """Draw a clean geometrically distinct synthetic Hebrew-like letter shape (font-independent)."""
    col = (24, 26, 30)
    x1 = x0 + w - 1
    y1 = y_top + h - 1
    xm = x0 + w // 2
    ym = y_top + h // 2
    if ch == "א":
        cv2.line(canvas, (x0 + 2, y_top + 2), (x1 - 2, y1 - 2), col, 3)
        cv2.line(canvas, (x1 - 2, y_top + 2), (xm, ym), col, 3)
        cv2.line(canvas, (x0 + 2, y1 - 2), (xm, ym), col, 3)
    elif ch == "ב":
        cv2.line(canvas, (x0 + 2, y_top + 3), (x1 - 3, y_top + 3), col, 3)
        cv2.line(canvas, (x1 - 4, y_top + 3), (x1 - 4, y1 - 3), col, 3)
        cv2.line(canvas, (x0 + 1, y1 - 3), (x1 - 1, y1 - 3), col, 3)
    elif ch == "י":
        cv2.line(canvas, (xm, y_top + 2), (xm, y_top + h // 2), col, 4)
    elif ch == "ש":
        cv2.line(canvas, (x0 + 2, y_top + 2), (x0 + 2, y1 - 2), col, 3)
        cv2.line(canvas, (xm, y_top + 3), (xm, y1 - 2), col, 3)
        cv2.line(canvas, (x1 - 2, y_top + 2), (x1 - 2, y1 - 2), col, 3)
        cv2.line(canvas, (x0 + 2, y1 - 2), (x1 - 2, y1 - 2), col, 3)
    elif ch == "ם":
        cv2.rectangle(canvas, (x0 + 2, y_top + 3), (x1 - 2, y1 - 3), col, 3)
    elif ch == "ל":
        cv2.line(canvas, (xm - 2, max(2, y_top - 12)), (xm - 2, y_top + 4), col, 3)
        cv2.line(canvas, (x0 + 2, y_top + 4), (x1 - 2, y_top + 4), col, 3)
        cv2.line(canvas, (x1 - 2, y_top + 4), (xm, y1 - 2), col, 3)
    else:
        cv2.line(canvas, (x0 + 2, y_top + 3), (x1 - 2, y_top + 3), col, 3)
        cv2.line(canvas, (x1 - 3, y_top + 3), (x1 - 3, y1 - 2), col, 3)


def _make_clean_hebrew_rtl_line(
    logical_text: str,
    *,
    origin_id: str = "synth_heb",
    source_stem: str = "heb_page_01",
    line_id: str = "hl0",
) -> IsolatedLine:
    """Render a deterministic RTL synthetic Hebrew line (visual left-to-right = reversed logical)."""
    clean_base = strip_combining_marks(logical_text)
    words_vis = list(reversed(clean_base.split()))
    y_top, body_h = 26, 36
    yb = y_top + body_h
    x = 24
    # Pre-measure width
    draw_ops: list[tuple[str, int, int]] = []
    for wi, word in enumerate(words_vis):
        if wi > 0:
            x += 26
        for ch in word[::-1]:
            gw = 12 if ch == "י" else (28 if ch == "ש" else 22)
            draw_ops.append((ch, x, gw))
            x += gw + 5
    w = x + 24
    h = 84
    img = np.full((h, w, 3), (236, 238, 240), dtype=np.uint8)
    for ch, gx, gw in draw_ops:
        _draw_distinct_hebrew_glyph(img, ch, gx, y_top, gw, body_h)
    return IsolatedLine(
        image_bgr=img,
        baseline=[(14.0, float(yb)), (float(w - 14), float(yb))],
        polygon=[(6.0, 6.0), (float(w - 6), 6.0), (float(w - 6), float(h - 6)), (6.0, float(h - 6))],
        text=logical_text,
        origin_id=origin_id,
        script="hebrew",
        source_stem=source_stem,
        line_id=line_id,
    )


def _make_glyph(
    ch: str,
    alpha: np.ndarray,
    *,
    baseline_y: float = 28.0,
    line_id: str = "l0",
    origin_id: str = "orig_a",
    source_stem: str = "stem_a",
    confidence: float = 0.9,
) -> AllographGlyph:
    return AllographGlyph(
        char=ch,
        alpha=alpha.astype(np.uint8),
        baseline_y=baseline_y,
        advance_px=float(alpha.shape[1]),
        origin_id=origin_id,
        script="latin",
        source_stem=source_stem,
        line_id=line_id,
        confidence=confidence,
        is_rtl=False,
    )


def _draw_synthetic_letter_a(h: int = 34, w: int = 24, jitter_x: int = 0) -> np.ndarray:
    canvas = np.zeros((h, w), dtype=np.uint8)
    cx = w // 2 + jitter_x
    cv2.ellipse(canvas, (cx, 20), (6, 8), 0, 0, 360, 235, 3)
    cv2.line(canvas, (cx + 6, 11), (cx + 6, 28), 240, 3)
    return canvas


def test_strip_combining_marks_preserves_hebrew_finals_and_strips_niqqud() -> None:
    vocalized = "שָׁלוֹם בֶּן־אָדָם ךָ םָ ןָ ףָ ץָ"
    stripped = strip_combining_marks(vocalized)
    assert "שלום" in stripped
    for fin in ("ך", "ם", "ן", "ף", "ץ"):
        assert fin in stripped, f"Final Hebrew letter {fin!r} must be preserved!"
    # No niqqud code points remain
    assert all(not (0x0591 <= ord(c) <= 0x05C7) for c in stripped)

    # Greek combining accents stripped while preserving final sigma ς
    grk = strip_combining_marks("λόγος ἀγαθός")
    assert grk == "λογος αγαθος"
    assert "ς" in grk


def test_deterministic_ltr_latin_harvest_and_save_load_roundtrip(tmp_path: Path) -> None:
    phrases = [
        "alpha beta gamma delta",
        "aqua pura mel oleum",
        "beta delta alpha mel",
        "oleum aqua gamma pura",
        "mel alpha beta oleum",
        "gamma pura delta aqua",
    ]
    lines = [
        _make_clean_latin_line(p, origin_id="lat_scribe", source_stem=f"lat_p{i}", line_id=f"l{i}")
        for i, p in enumerate(phrases)
    ]

    bank1 = harvest_allograph_bank(lines=lines, bank_id="lat_test", script="latin", exclude_stems=set(), seed=123)
    bank2 = harvest_allograph_bank(lines=lines, bank_id="lat_test", script="latin", exclude_stems=set(), seed=123)

    assert bank1.script == "latin"
    assert bank1.is_rtl is False
    assert bank1.zero_leakage_verified is True
    assert bank1.eval_overlap_count == 0
    assert bank1.char_count >= 10
    assert bank1.total_glyphs == bank2.total_glyphs
    assert bank1.sorted_chars() == bank2.sorted_chars()
    # Core characters must be harvested with multiple variants and consensus masks
    for ch in ("a", "e", "l", "m", "p", "u"):
        assert ch in bank1.glyphs_by_char
        assert len(bank1.glyphs_by_char[ch]) >= 2
        assert ch in bank1.consensus_masks
        assert bank1.consensus_masks[ch].shape == (64, 64)

    # Verify save / load round-trip is bit-exact
    save_dir = tmp_path / "lat_bank"
    bank1.save(save_dir)
    assert (save_dir / "bank_index.json").exists()
    assert (save_dir / "glyphs.npz").exists()

    reloaded = AllographBank.load(save_dir)
    assert reloaded.bank_id == bank1.bank_id
    assert reloaded.char_count == bank1.char_count
    assert reloaded.total_glyphs == bank1.total_glyphs
    assert reloaded.zero_leakage_verified is True
    assert reloaded.eval_overlap_count == 0
    for ch in bank1.sorted_chars():
        assert len(reloaded.glyphs_by_char[ch]) == len(bank1.glyphs_by_char[ch])
        assert np.array_equal(reloaded.glyphs_by_char[ch][0].alpha, bank1.glyphs_by_char[ch][0].alpha)
        assert np.allclose(reloaded.consensus_masks[ch], bank1.consensus_masks[ch])


def test_rtl_hebrew_harvest_aligns_visual_reversed_chars_accurately() -> None:
    # Include niqqud in GT text to confirm combining marks are stripped while final ם is preserved
    phrases = [
        "שָׁלוֹם אָב לֵב",
        "אָב שָׁלוֹם יָם",
        "יָם לֵב אָב",
        "שָׁלוֹם יָם בָּא",
        "בָּא אָב שָׁלוֹם",
    ]
    lines = [
        _make_clean_hebrew_rtl_line(p, origin_id="heb_scribe", source_stem=f"heb_p{i}", line_id=f"hl{i}")
        for i, p in enumerate(phrases)
    ]
    bank = harvest_allograph_bank(lines=lines, bank_id="heb_rtl_test", script="hebrew", exclude_stems=set())

    assert bank.is_rtl is True
    assert bank.zero_leakage_verified is True
    assert "ם" in bank.glyphs_by_char, "Final mem ם should be preserved and harvested"
    assert "ש" in bank.glyphs_by_char
    assert "י" in bank.glyphs_by_char
    assert "א" in bank.glyphs_by_char

    # Verify visual RTL ordering was correct: wide shin 'ש' must be significantly wider than narrow yod 'י'!
    med_w_shin = float(np.median([g.alpha.shape[1] for g in bank.glyphs_by_char["ש"]]))
    med_w_yod = float(np.median([g.alpha.shape[1] for g in bank.glyphs_by_char["י"]]))
    assert med_w_shin > med_w_yod * 1.6, f"Expected shin ({med_w_shin:.1f}) >> yod ({med_w_yod:.1f})"


def test_medoid_outlier_filtering_rejects_corrupted_glyphs() -> None:
    good = [
        _make_glyph("a", _draw_synthetic_letter_a(jitter_x=(i % 3) - 1), line_id=f"l{i}", confidence=0.88)
        for i in range(8)
    ]
    # Inject 2 wildly misaligned/corrupted outliers (solid thick bar & giant horizontal blob)
    bad1 = np.zeros((34, 48), dtype=np.uint8)
    bad1[2:8, 2:46] = 250
    bad2 = np.zeros((34, 10), dtype=np.uint8)
    bad2[2:32, 3:7] = 250
    cands = good + [
        _make_glyph("a", bad1, line_id="bad_1", confidence=0.92),
        _make_glyph("a", bad2, line_id="bad_2", confidence=0.92),
    ]

    kept, n_pruned = _prune_char_outliers_medoid(cands, outlier_prune_frac=0.20, max_variants_per_char=32)
    kept_ids = {g.line_id for g in kept}
    assert n_pruned >= 2
    assert "bad_1" not in kept_ids
    assert "bad_2" not in kept_ids
    assert len(kept) >= 6


def test_ensemble_consensus_mask_strips_random_neighbor_bleed_preserving_true_strokes() -> None:
    # Build 8 occurrences of 'a' inside wide crops where 3 occurrences have random left/right neighbor bleed
    glyphs: list[AllographGlyph] = []
    core_ref = _draw_synthetic_letter_a(h=34, w=24)

    for i in range(8):
        canvas = np.zeros((34, 44), dtype=np.uint8)
        # Place true letter 'a' centered around x=10..34
        canvas[:, 10:34] = _draw_synthetic_letter_a(h=34, w=24, jitter_x=(i % 3) - 1)
        if i == 0:
            # Disconnected left neighbor fragment on far left edge
            canvas[8:26, 0:4] = 230
        elif i == 1:
            # Disconnected right neighbor fragment on far right edge
            canvas[10:28, 40:44] = 230
        elif i == 2:
            # Touching neighbor serif protruding far to the right
            canvas[18:22, 26:43] = 220
        glyphs.append(_make_glyph("a", canvas, baseline_y=28.0, line_id=f"l{i}"))

    trimmed, n_trimmed = trim_glyphs_via_consensus_mask(glyphs, body_h=30.0)
    assert n_trimmed >= 3, f"Expected all 3 bled glyphs to be trimmed, got {n_trimmed}"
    # Bleed-contaminated glyphs must shrink cleanly back toward the true letter width (~24px, not 44px)
    for idx in (0, 1, 2):
        assert trimmed[idx].alpha.shape[1] <= 30, (
            f"Glyph {idx} still too wide after consensus bleed trimming: {trimmed[idx].alpha.shape[1]}px"
        )
        # True interior ink mass must remain intact
        assert int(np.count_nonzero(trimmed[idx].alpha > 80)) >= int(np.count_nonzero(core_ref > 80) * 0.72)


def test_hierarchical_document_first_and_script_prior_consensus_masking(tmp_path: Path) -> None:
    # 1. Build a generalized ScriptConsensusPrior from two clean origins of 'a' (narrow standard 'a')
    origin_banks: list[AllographBank] = []
    for o_idx, oid in enumerate(("ms_origin_1", "ms_origin_2")):
        g_list = [
            _make_glyph("a", _draw_synthetic_letter_a(h=34, w=24, jitter_x=(i % 3) - 1), origin_id=oid, line_id=f"{oid}_{i}")
            for i in range(8)
        ]
        bank = AllographBank(
            bank_id=oid,
            script="latin",
            is_rtl=False,
            origin_ids=[oid],
            median_line_height_px=50.0,
            space_advance_px=16.0,
            glyphs_by_char={"a": g_list},
            harvest_stats={"canonical_body_height_px": 30.0},
        )
        origin_banks.append(bank)

    prior = build_script_consensus_prior(origin_banks, script="latin")
    assert "a" in prior.masks_by_char
    assert prior.origin_counts["a"] == 2

    # Verify ScriptConsensusPrior save/load round-trip
    prior_dir = tmp_path / "latin_prior"
    prior.save(prior_dir)
    prior_loaded = ScriptConsensusPrior.load(prior_dir)
    assert np.allclose(prior_loaded.masks_by_char["a"], prior.masks_by_char["a"])

    # 2. RARE LETTER CASE (n = 2) with neighbor bleed:
    #    - Without prior: safely skipped (mode == "skipped")
    #    - With script_prior: Empirical Bayes shrinks toward prior -> mode == "prior_blended" & bleed stripped!
    rare_glyphs = []
    for i in range(2):
        c = np.zeros((34, 44), dtype=np.uint8)
        c[:, 10:34] = _draw_synthetic_letter_a(h=34, w=24)
        c[8:26, 0:4] = 230  # Left neighbor bleed on BOTH rare occurrences!
        rare_glyphs.append(_make_glyph("a", c, baseline_y=28.0, line_id=f"rare_{i}"))

    _, n_no_prior, _, mode_no_prior = _apply_consensus_envelope_mask(
        rare_glyphs, char="a", body_h=30.0, script_prior=None
    )
    assert mode_no_prior == "skipped"
    assert n_no_prior == 0

    trimmed_rare, n_with_prior, _, mode_with_prior = _apply_consensus_envelope_mask(
        rare_glyphs, char="a", body_h=30.0, script_prior=prior_loaded
    )
    assert mode_with_prior == "prior_blended"
    assert n_with_prior == 2
    for g in trimmed_rare:
        assert g.alpha.shape[1] <= 30, f"Expected rare glyph bleed stripped via script prior, got width {g.alpha.shape[1]}"

    # 3. COMMON LETTER CASE (n >= 10) with a scribe's unique WIDE flourish:
    #    Document-First rule MUST use 100% document-specific mask (mode == "doc_only")
    #    and preserve the scribe's unique wide flourish completely untouched!
    wide_scribe_glyphs = []
    for i in range(12):
        c = np.zeros((34, 42), dtype=np.uint8)
        c[:, 6:30] = _draw_synthetic_letter_a(h=34, w=24)
        # Consistent wide scribal tail on EVERY occurrence of this scribe's 'a'
        cv2.line(c, (26, 26), (39, 24), 235, 3)
        wide_scribe_glyphs.append(_make_glyph("a", c, baseline_y=28.0, line_id=f"wide_{i}"))

    kept_wide, _, _, mode_wide = _apply_consensus_envelope_mask(
        wide_scribe_glyphs, char="a", body_h=30.0, script_prior=prior_loaded, prior_blend_threshold=10
    )
    assert mode_wide == "doc_only"
    # Unique scribal tail extending out to x~39 must remain preserved (width stays wide!)
    med_w = float(np.median([g.alpha.shape[1] for g in kept_wide]))
    assert med_w >= 33.0, f"Document-first mask should preserve scribe's wide tail (got med_w={med_w:.1f})"


def test_zero_leakage_quarantine_blocks_eval_stems() -> None:
    lines = [
        _make_clean_latin_line("alpha beta gamma", source_stem="EVAL_GOLD_PAGE_001", line_id="ev1"),
        _make_clean_latin_line("delta aqua pura", source_stem="eval-gold-page-002", line_id="ev2"),
        _make_clean_latin_line("alpha beta delta", source_stem="train_clean_001", line_id="tr1"),
        _make_clean_latin_line("gamma aqua alpha", source_stem="train_clean_002", line_id="tr2"),
    ]
    exclude = {"eval_gold_page_001", "evalgoldpage002"}
    bank = harvest_allograph_bank(lines=lines, bank_id="quarantine_test", script="latin", exclude_stems=exclude)

    assert bank.zero_leakage_verified is True
    assert bank.eval_overlap_count == 0
    assert bank.harvest_stats["quarantined_lines"] == 2
    for glist in bank.glyphs_by_char.values():
        for g in glist:
            assert "eval" not in g.source_stem.lower()


def test_living_font_renderer_anti_repeat_rtl_and_composer_integration(tmp_path: Path) -> None:
    # Build a synthetic bank with 4 distinct variants per letter for both Hebrew (RTL) & Latin (LTR)
    heb_chars = ["א", "ב", "ש", "ם", "י", "ל"]
    heb_glyphs: dict[str, list[AllographGlyph]] = {}
    for ch in heb_chars:
        variants = []
        for vi in range(4):
            img = np.full((50, 32, 3), 240, dtype=np.uint8)
            _draw_distinct_hebrew_glyph(img, ch, 4 + (vi % 2), 10, 22, 32)
            a = (255 - cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).astype(np.uint8)
            variants.append(
                AllographGlyph(
                    char=ch,
                    alpha=a,
                    baseline_y=42.0,
                    advance_px=24.0,
                    origin_id="heb_o",
                    script="hebrew",
                    source_stem="tr_heb",
                    line_id=f"hl_{vi}",
                    confidence=0.92,
                    is_rtl=True,
                )
            )
        heb_glyphs[ch] = variants

    heb_bank = AllographBank(
        bank_id="heb_demo",
        script="hebrew",
        is_rtl=True,
        origin_ids=["heb_o"],
        median_line_height_px=54.0,
        space_advance_px=18.0,
        glyphs_by_char=heb_glyphs,
        zero_leakage_verified=True,
        eval_overlap_count=0,
    )

    # 1. Anti-repeat variant sampling on repeated letter string
    iso_rep, boxes_rep = render_living_font_line("אאאאאאאא", heb_bank, seed=7, return_char_boxes=True)
    v_indices = [b["variant_idx"] for b in boxes_rep]
    assert len(v_indices) == 8
    assert all(v_indices[i] != v_indices[i + 1] for i in range(len(v_indices) - 1)), (
        f"Consecutive duplicate variant detected: {v_indices}"
    )

    # 2. RTL visual laydown order while preserving logical Unicode text
    logical = "שלום אב"
    iso_rtl, boxes_rtl = render_living_font_line(logical, heb_bank, seed=11, return_char_boxes=True)
    assert iso_rtl.text == logical
    assert iso_rtl.origin_id == "living_font_heb_demo"
    assert iso_rtl.script == "hebrew"
    # Visual left-to-right boxes correspond to decreasing logical indices for RTL!
    logical_indices_ltr = [b["logical_index"] for b in boxes_rtl]
    assert logical_indices_ltr == sorted(logical_indices_ltr, reverse=True)
    xs_ltr = [b["bbox"][0] for b in boxes_rtl]
    assert xs_ltr == sorted(xs_ltr)

    # 3. Contact sheet & readable ASCII romanization labels
    assert "alef" in readable_char_label("א")
    assert "mem-fin" in readable_char_label("ם")
    assert "alpha" in readable_char_label("α")
    qc_path = tmp_path / "alphabet_qc.jpg"
    sheet = render_allograph_contact_sheet(heb_bank, out_path=qc_path)
    assert qc_path.exists()
    assert sheet.ndim == 3 and sheet.shape[0] > 200 and sheet.shape[1] > 400

    # 4. Seamless end-to-end integration with Wave 7+ `compose_multi_orient_page` + PAGE-XML
    rendered_batch = render_living_font_lines(
        ["שלום אב", "אב שלום", "לב אב שלום", "ים לב אב", "שלום ים אב", "אב לב ים"],
        heb_bank,
        seed=99,
    )
    canvas, placed, meta = compose_multi_orient_page(
        rendered_batch,
        recipe="straight_perp_margins",
        width=900,
        height=1200,
        seed=5,
        archival_defects="light",
        use_real_swatches=False,
    )
    assert canvas.shape == (1200, 900, 3)
    assert len(placed) >= 4
    assert "living_font_heb_demo" in meta["origins"]["used_origins"]
    xml_out = tmp_path / "lf_page.xml"
    n_xml = write_kraken_blla_pagexml(xml_out, "lf_page.jpg", 900, 1200, placed)
    assert n_xml == len(placed)
    assert xml_out.exists()


def test_harvest_from_char_boxes_ctc_api_with_quarantine() -> None:
    # Simulate CTC forced-alignment PAW/character boxes (e.g. Arabic/Syriac/Latin)
    img = np.full((72, 260, 3), (235, 238, 240), dtype=np.uint8)
    cv2.putText(img, "abc", (20, 52), cv2.FONT_HERSHEY_DUPLEX, 1.2, (20, 22, 24), 2, cv2.LINE_AA)

    records = [
        {
            "image_bgr": img,
            "baseline_y": 52.0,
            "origin_id": "ctc_scribe_1",
            "source_stem": "train_ctc_001",
            "line_id": "ctc_l0",
            "char_boxes": [
                {"char": "a", "bbox": [16, 18, 46, 58], "conf": 0.94},
                {"char": "b", "bbox": [48, 12, 78, 58], "conf": 0.91},
                {"char": "c", "bbox": [80, 18, 108, 58], "conf": 0.89},
                {"char": "x", "bbox": [110, 18, 130, 58], "conf": 0.10},  # Below min_conf
            ],
        },
        {
            # Held-out eval stem -> MUST be quarantined!
            "image_bgr": img,
            "baseline_y": 52.0,
            "origin_id": "ctc_scribe_1",
            "source_stem": "heldout_eval_stem_99",
            "line_id": "ctc_ev",
            "char_boxes": [{"char": "z", "bbox": [16, 18, 46, 58], "conf": 0.99}],
        },
    ]

    bank = harvest_from_char_boxes(
        records,
        bank_id="ctc_demo",
        script="latin",
        exclude_stems={"heldout_eval_stem_99"},
        min_conf=0.30,
    )
    assert bank.zero_leakage_verified is True
    assert bank.eval_overlap_count == 0
    assert bank.harvest_stats["quarantined_records"] == 1
    assert set(bank.glyphs_by_char.keys()) == {"a", "b", "c"}
    assert "x" not in bank.glyphs_by_char
    assert "z" not in bank.glyphs_by_char


def _make_styled_bank(bank_id: str, font_face: int, thickness: int, chars: str = "abcegmnorst") -> AllographBank:
    glyphs_by_char: dict[str, list[AllographGlyph]] = {}
    for ch in chars:
        glist: list[AllographGlyph] = []
        for v in range(3):
            patch = np.zeros((46, 36), dtype=np.uint8)
            cv2.putText(patch, ch, (4 + (v % 2), 34), font_face, 1.05, 240, thickness, cv2.LINE_AA)
            ys, xs = np.nonzero(patch > 20)
            if ys.size < 4:
                continue
            y0, y1 = max(0, int(ys.min()) - 1), min(46, int(ys.max()) + 2)
            x0, x1 = max(0, int(xs.min()) - 1), min(36, int(xs.max()) + 2)
            crop = patch[y0:y1, x0:x1]
            glist.append(
                AllographGlyph(
                    char=ch,
                    alpha=crop,
                    baseline_y=float(34 - y0),
                    advance_px=float(crop.shape[1]),
                    origin_id=bank_id,
                    script="latin",
                    source_stem=f"{bank_id}_s{v}",
                    line_id=f"{bank_id}_l{v}",
                    confidence=0.95,
                    is_rtl=False,
                )
            )
        if glist:
            glyphs_by_char[ch] = glist
    return AllographBank(
        bank_id=bank_id,
        script="latin",
        is_rtl=False,
        origin_ids=[bank_id],
        median_line_height_px=56.0,
        space_advance_px=16.0,
        glyphs_by_char=glyphs_by_char,
        zero_leakage_verified=True,
        eval_overlap_count=0,
    )


def test_compare_and_blend_allograph_banks_all_modes() -> None:
    from rediscover.ocr.synth_lab import (
        BLEND_MODES,
        blend_allograph_banks,
        build_bank_similarity_matrix,
        compare_allograph_banks,
        render_similarity_and_blend_sheet,
    )

    # Scribe A & B share the same font family (close); Scribe C uses script italic + extra rare letter 'z'
    bank_a = _make_styled_bank("scribe_a", cv2.FONT_HERSHEY_SIMPLEX, 2, chars="abcegmnorst")
    bank_b = _make_styled_bank("scribe_b", cv2.FONT_HERSHEY_SIMPLEX, 3, chars="abcegmnorst")
    bank_c = _make_styled_bank("scribe_c", cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 2, chars="abcegmnorstz")

    sim_ab = compare_allograph_banks(bank_a, bank_b)
    sim_ac = compare_allograph_banks(bank_a, bank_c)
    assert sim_ab["shared_char_count"] >= 8
    assert sim_ab["overall_similarity"] > sim_ac["overall_similarity"]
    assert len(sim_ac["most_divergent_chars"]) >= 1

    smat = build_bank_similarity_matrix([bank_a, bank_b, bank_c])
    assert len(smat["matrix"]) == 3
    assert smat["matrix"][0][0] == 1.0
    assert smat["matrix"][0][1] == smat["matrix"][1][0]

    samples = [("Original A", render_living_font_line("abce morst", bank_a, seed=1))]
    for mode in BLEND_MODES:
        blended = blend_allograph_banks(
            [bank_a, bank_b, bank_c],
            bank_id=f"blend_{mode}",
            mode=mode,
            min_similarity=0.60,
            seed=17,
        )
        assert blended.zero_leakage_verified is True
        assert blended.eval_overlap_count == 0
        assert blended.harvest_stats["blend_mode"] == mode
        if mode in {"diverse", "chimera_per_char"}:
            # Auto-fills rare donor-only letter 'z' from Scribe C!
            assert "z" in blended.glyphs_by_char
        if mode == "diverse":
            # Multiple distinct origins interleaved inside a single character's variant pool
            a_origins = {g.origin_id for g in blended.glyphs_by_char["a"]}
            assert len(a_origins) >= 2
        if mode == "chimera_per_char":
            # Each character assigned coherently to a single primary donor scribe
            for glist in blended.glyphs_by_char.values():
                assert len({g.origin_id for g in glist}) == 1
        iso = render_living_font_line("abce morst", blended, seed=2)
        assert iso.image_bgr.ndim == 3
        samples.append((f"Blend ({mode})", iso))

    sheet = render_similarity_and_blend_sheet([bank_a, bank_b, bank_c], smat, samples)
    assert sheet.ndim == 3 and sheet.shape[0] > 400 and sheet.shape[1] == 1440


def test_license_provenance_combination_and_commercial_safe_guard(tmp_path: Path) -> None:
    from rediscover.ocr.synth_lab import (
        blend_allograph_banks,
        build_script_consensus_prior,
        combine_licenses,
        is_license_commercial_safe,
        resolve_corpus_license,
    )

    assert is_license_commercial_safe("Apache-2.0") is True
    assert is_license_commercial_safe("CC-BY-4.0") is True
    assert is_license_commercial_safe("CC-BY-SA-4.0") is True
    assert is_license_commercial_safe("CC-BY-NC-4.0") is False
    assert is_license_commercial_safe("CC-BY-NC-SA-4.0") is False
    assert is_license_commercial_safe("UNKNOWN") is False

    # Strictest combined derivative license propagation
    assert combine_licenses(["CC-BY-4.0", "CC-BY-4.0"]) == ("CC-BY-4.0", True)
    assert combine_licenses(["CC-BY-4.0", "CC-BY-SA-4.0"]) == ("CC-BY-SA-4.0", True)
    assert combine_licenses(["CC-BY-4.0", "CC-BY-NC-SA-4.0"]) == ("CC-BY-NC-SA-4.0", False)
    assert combine_licenses(["Apache-2.0", "CC-BY-NC-4.0"]) == ("CC-BY-NC-4.0", False)

    # Real CATALOG.json lookup check (when repo CATALOG.json is present)
    cat_p = Path("data/corpora_htr/CATALOG.json")
    if cat_p.exists():
        he_lic = resolve_corpus_license("data/corpora_htr/hebrew_biblia_med", catalog_path=cat_p)
        assert he_lic["license"] == "CC-BY-NC-SA-4.0"
        la_lic = resolve_corpus_license("data/corpora_htr/latin_onb_2160_9c_carol", catalog_path=cat_p)
        assert la_lic["license"] == "CC-BY-4.0"

    # Commercial-safe guard blocks NC contamination in both priors & cross-author blends
    b_open = _make_styled_bank("open_scribe", cv2.FONT_HERSHEY_SIMPLEX, 2)
    b_open.license = "CC-BY-4.0"
    b_open.commercial_safe = True
    b_open.source_attributions = [{"corpus_id": "open_c", "title": "Open Corpus", "license": "CC-BY-4.0", "source_url": "https://example.org/open"}]

    b_nc = _make_styled_bank("nc_scribe", cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 2)
    b_nc.license = "CC-BY-NC-SA-4.0"
    b_nc.commercial_safe = False
    b_nc.source_attributions = [{"corpus_id": "nc_c", "title": "NC Corpus", "license": "CC-BY-NC-SA-4.0", "source_url": "https://example.org/nc"}]

    with pytest.raises(ValueError, match="commercial_safe_only"):
        blend_allograph_banks([b_open, b_nc], mode="diverse", commercial_safe_only=True)

    with pytest.raises(ValueError, match="commercial_safe_only"):
        build_script_consensus_prior([b_open, b_nc], script="latin", commercial_safe_only=True)

    # Unconstrained blend cleanly propagates strictest combined license + both attributions + round-trips on disk
    mixed = blend_allograph_banks([b_open, b_nc], bank_id="mixed_nc", mode="diverse", commercial_safe_only=False)
    assert mixed.license == "CC-BY-NC-SA-4.0"
    assert mixed.commercial_safe is False
    assert {a["corpus_id"] for a in mixed.source_attributions} == {"open_c", "nc_c"}
    saved = mixed.save(tmp_path / "mixed_bank")
    reloaded = AllographBank.load(saved)
    assert reloaded.license == "CC-BY-NC-SA-4.0"
    assert reloaded.commercial_safe is False
    assert {a["corpus_id"] for a in reloaded.source_attributions} == {"open_c", "nc_c"}


def test_measured_spacing_and_hv_jitter_controls(tmp_path: Path) -> None:
    # Harvest a synthetic LTR bank and confirm horizontal + vertical spacing stats are measured & persisted
    phrases = [
        "mercurius aqua et oleum",
        "oleum et mel pro dolore",
        "aqua pura cum herba",
        "mel bonum ad oculos",
        "recipe radicem et oleum",
        "contra febres et dolorem",
    ]
    lines = [
        _make_clean_latin_line(phrases[i % len(phrases)], source_stem=f"sp_s{i}", line_id=f"sp_l{i}")
        for i in range(12)
    ]
    bank = harvest_allograph_bank(
        lines=lines,
        bank_id="spacing_test",
        script="latin",
        exclude_stems=set(),
        seed=11,
    )
    sp = bank.spacing_stats
    assert sp["pair_count"] >= 20
    assert sp["dy_pair_count"] >= 10
    assert "dx_gap_median_px" in sp
    assert "dy_step_std_px" in sp
    assert 0.0 <= float(sp["touch_rate"]) <= 1.0

    # Round-trip save/load preserves spacing_stats
    saved = bank.save(tmp_path / "sp_bank")
    reloaded = AllographBank.load(saved)
    assert reloaded.spacing_stats["pair_count"] == sp["pair_count"]
    assert reloaded.spacing_stats["dy_step_std_px"] == sp["dy_step_std_px"]

    # Explicit vertical_jitter_px=0 vs high vertical_jitter_px=4.0 visibly increases character y variance!
    _, boxes_flat = render_living_font_line(
        "mercurius aqua et oleum",
        reloaded,
        seed=21,
        baseline_drift_px=0.0,
        vertical_jitter_px=0.0,
        horizontal_jitter_px=0.0,
        tilt_deg_max=0.0,
        scale_jitter=0.0,
        elastic_warp=False,
        return_char_boxes=True,
    )
    _, boxes_bouncy = render_living_font_line(
        "mercurius aqua et oleum",
        reloaded,
        seed=21,
        baseline_drift_px=0.0,
        vertical_jitter_px=4.5,
        horizontal_jitter_px=3.0,
        tilt_deg_max=0.0,
        scale_jitter=0.0,
        elastic_warp=False,
        return_char_boxes=True,
    )
    # Compare vertical bottom-edge std of non-descender letters
    y_flat = [b["bbox"][3] for b in boxes_flat if b["char"] in "aceimnorstu"]
    y_bouncy = [b["bbox"][3] for b in boxes_bouncy if b["char"] in "aceimnorstu"]
    assert len(y_flat) >= 8 and len(y_bouncy) >= 8
    assert float(np.std(y_bouncy)) > float(np.std(y_flat)) + 0.8


def test_descender_baseline_guard_prevents_submarine_p() -> None:
    from rediscover.ocr.synth_lab.allograph_font import _snap_glyph_baseline_y

    # Render a synthetic 'p' with bowl in upper half and stem descending below
    patch = np.zeros((44, 28), dtype=np.uint8)
    cv2.putText(patch, "p", (3, 26), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 240, 2, cv2.LINE_AA)
    ys = np.nonzero(patch >= 48)[0]
    y_top = float(np.percentile(ys, 5))
    y_bot = float(np.percentile(ys, 94))
    ink_h = y_bot - y_top

    # Corrupted source baseline near the very top (would sink the entire 'p' below the line!)
    fixed_bl = _snap_glyph_baseline_y("p", patch, baseline_y=1.0)
    assert y_top + 0.44 * ink_h <= fixed_bl <= y_top + 0.80 * ink_h


def test_sharpness_scoring_and_mild_alpha_harmonization() -> None:
    from rediscover.ocr.synth_lab.allograph_font import (
        _glyph_edge_sharpness,
        _harmonize_glyph_sharpness,
    )

    crisp = np.zeros((44, 34), dtype=np.uint8)
    cv2.putText(crisp, "g", (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 240, 2, cv2.LINE_AA)
    blurry = cv2.GaussianBlur(crisp, (0, 0), sigmaX=1.7, sigmaY=1.7)

    sh_crisp = _glyph_edge_sharpness(crisp)
    sh_blur = _glyph_edge_sharpness(blurry)
    assert sh_crisp > sh_blur * 1.25

    # Crisp glyph is untouched when already at target sharpness
    out_c, changed_c = _harmonize_glyph_sharpness(crisp, target_sharpness=sh_crisp)
    assert changed_c is False
    assert np.array_equal(out_c, crisp)

    # Blurry glyph gets mildly sharpened with zero exterior background ringing halos
    out_b, changed_b = _harmonize_glyph_sharpness(blurry, target_sharpness=sh_crisp)
    assert changed_b is True
    assert _glyph_edge_sharpness(out_b) > sh_blur
    assert int(np.max(out_b[blurry < 15])) == 0


def test_tonal_curve_and_lab_ink_color_harmonization(tmp_path: Path) -> None:
    from rediscover.ocr.synth_lab.allograph_font import (
        _harmonize_glyph_tonal_curve,
        _sample_harmonized_ink_bgr,
    )

    # Pale thin-midtone glyph vs rich dense glyph -> tonal curve nudge moves both closer to target p50!
    base = np.zeros((44, 34), dtype=np.uint8)
    cv2.putText(base, "m", (3, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.95, 220, 2, cv2.LINE_AA)
    base_f = base.astype(np.float32) / 255.0
    pale = np.clip(np.round(np.power(base_f, 1.9) * 255.0), 0, 255).astype(np.uint8)
    dense = np.clip(np.round(np.power(base_f, 0.45) * 255.0), 0, 255).astype(np.uint8)

    p50_pale_before = float(np.median(pale[pale > 35])) / 255.0
    p50_dense_before = float(np.median(dense[dense > 35])) / 255.0
    pale_h, _ = _harmonize_glyph_tonal_curve(pale, target_p50=0.72)
    dense_h, _ = _harmonize_glyph_tonal_curve(dense, target_p50=0.72)
    p50_pale_after = float(np.median(pale_h[pale_h > 35])) / 255.0
    p50_dense_after = float(np.median(dense_h[dense_h > 35])) / 255.0

    # Gap between pale and dense midtone optical density shrinks substantially while zero stays zero!
    assert abs(p50_pale_after - p50_dense_after) < abs(p50_pale_before - p50_dense_before) * 0.65
    assert int(np.max(pale_h[pale == 0])) == 0

    # Lab/saturation harmonized ink sampling stays tightly within the same color region
    import random
    rng = random.Random(9)
    cols = [_sample_harmonized_ink_bgr((44, 58, 78), rng, lab_jitter=3.0) for _ in range(12)]
    arr = np.asarray(cols, dtype=np.float32)
    assert float(np.max(np.abs(arr - np.array([44.0, 58.0, 78.0])))) < 22.0
    assert float(np.std(arr)) > 0.2  # subtle organic variation, not robotic identical RGB

    # Harvested bank records & persists ink_color_stats
    lines = [_make_clean_latin_line("mercurius aqua et oleum", source_stem=f"c_s{i}", line_id=f"c_l{i}") for i in range(6)]
    bank = harvest_allograph_bank(lines=lines, bank_id="color_test", script="latin", exclude_stems=set(), seed=5)
    assert "median_bgr" in bank.ink_color_stats
    assert "target_p50_density" in bank.ink_color_stats
    saved = bank.save(tmp_path / "c_bank")
    reloaded = AllographBank.load(saved)
    assert reloaded.ink_color_stats["median_bgr"] == bank.ink_color_stats["median_bgr"]


def test_template_overlay_sanity_audit_catches_broken_glyph() -> None:
    from rediscover.ocr.synth_lab import (
        audit_bank_glyph_integrity,
        build_script_consensus_prior,
    )

    # Build a clean reference prior for 'h' across 2 clean banks
    clean1 = _make_styled_bank("clean_h1", cv2.FONT_HERSHEY_SIMPLEX, 2, chars="h")
    clean2 = _make_styled_bank("clean_h2", cv2.FONT_HERSHEY_SIMPLEX, 3, chars="h")
    prior = build_script_consensus_prior([clean1, clean2], script="latin")
    prior.sample_counts["h"] = 12  # well-attested script prior

    # Create a suspect bank containing 1 genuine 'h' and 1 totally broken spiral/diagonal blot mislabeled as 'h'
    broken_patch = np.zeros((44, 34), dtype=np.uint8)
    cv2.circle(broken_patch, (17, 32), 9, 230, 2)
    cv2.line(broken_patch, (2, 4), (30, 12), 230, 3)

    suspect = _make_styled_bank("suspect_h", cv2.FONT_HERSHEY_SIMPLEX, 2, chars="h")
    suspect.glyphs_by_char["h"] = [
        suspect.glyphs_by_char["h"][0],
        AllographGlyph(
            char="h",
            alpha=broken_patch,
            baseline_y=32.0,
            advance_px=34.0,
            origin_id="suspect_h",
            script="latin",
            source_stem="bad_stem",
            line_id="bad_l0",
            confidence=0.6,
            is_rtl=False,
        ),
    ]

    rep = audit_bank_glyph_integrity(suspect, script_prior=prior, min_cosine=0.50)
    assert rep["total_glyphs_checked"] == 2
    assert rep["flagged_count"] == 1
    assert rep["flagged_glyphs"][0]["source_stem"] == "bad_stem"


def test_adjacent_line_ink_stripping_preserves_descenders_and_cleans_non_descenders() -> None:
    from rediscover.ocr.synth_lab.allograph_font import _strip_detached_adjacent_line_ink

    # 1. Non-descender 'b' with a disconnected ascender cap from the line below at the bottom edge
    b_patch = np.zeros((62, 28), dtype=np.float32)
    cv2.rectangle(b_patch, (4, 6), (8, 36), 0.92, -1)  # stem of 'b'
    cv2.circle(b_patch, (15, 29), 8, 0.90, 3)  # bowl of 'b' sitting on baseline y=36
    cv2.circle(b_patch, (18, 57), 5, 0.88, -1)  # detached line-below intrusion!
    cleaned_b = _strip_detached_adjacent_line_ink(b_patch, 18, 36, 36.0, char="b")
    assert float(np.max(cleaned_b[50:, :])) == 0.0, "Line-below blob below 'b' must be stripped"
    assert float(np.sum(cleaned_b[6:38, :])) > 0.9 * float(np.sum(b_patch[6:38, :]))

    # 2. Real descender 'p' keeps its connected tail below baseline while dropping a detached line-below blob
    p_patch = np.zeros((66, 28), dtype=np.float32)
    cv2.rectangle(p_patch, (6, 18), (10, 50), 0.92, -1)  # connected stem descending below baseline y=36
    cv2.circle(p_patch, (16, 27), 8, 0.90, 3)  # bowl of 'p'
    cv2.circle(p_patch, (20, 62), 4, 0.88, -1)  # detached line-below intrusion at bottom edge!
    cleaned_p = _strip_detached_adjacent_line_ink(p_patch, 18, 36, 36.0, char="p")
    assert float(np.max(cleaned_p[40:50, 6:10])) > 0.85, "Connected descender of 'p' must be preserved"
    assert float(np.max(cleaned_p[58:, 16:])) == 0.0, "Detached bottom-edge blob under 'p' must be stripped"


def test_rival_template_confusion_gate_prunes_cropped_m_as_n() -> None:
    from rediscover.ocr.synth_lab.allograph_font import (
        _bank_char_template,
        _prune_rival_confused_glyphs,
    )

    bank = _make_styled_bank("rival_gate_test", cv2.FONT_HERSHEY_SIMPLEX, 2, chars="mn")
    # Build canonical consensus templates for 'm' and 'n' (and ensure >= 6 variants so both are well-attested)
    for ch in ("m", "n"):
        while len(bank.glyphs_by_char[ch]) < 6:
            bank.glyphs_by_char[ch].append(bank.glyphs_by_char[ch][0])
        tmpl = _bank_char_template(bank, ch)
        assert tmpl is not None
        bank.consensus_masks[ch] = tmpl

    # Inject a genuine 'n' glyph mislabeled into the 'm' bucket (just like a 2-minim cropped 'm')
    fake_m = AllographGlyph(
        char="m",
        alpha=bank.glyphs_by_char["n"][0].alpha.copy(),
        baseline_y=bank.glyphs_by_char["n"][0].baseline_y,
        advance_px=bank.glyphs_by_char["n"][0].advance_px,
        origin_id="rival_gate_test",
        script="latin",
        source_stem="cropped_m_stem",
        line_id="bad_m",
        confidence=0.80,
        is_rtl=False,
    )
    bank.glyphs_by_char["m"].append(fake_m)
    before_n = len(bank.glyphs_by_char["m"])

    cleaned, n_pruned = _prune_rival_confused_glyphs(
        bank.glyphs_by_char,
        bank.consensus_masks,
        body_h=float(bank.median_line_height_px / 1.65),
    )
    assert n_pruned >= 1
    assert len(cleaned["m"]) == before_n - 1
    assert all(g.source_stem != "cropped_m_stem" for g in cleaned["m"])


def test_template_guided_pass2_and_bigram_fusion_gate() -> None:
    from rediscover.ocr.synth_lab.allograph_font import (
        _bank_char_template,
        _prune_fused_bigram_glyphs,
    )

    # 1. End-to-end 2-pass EM template-guided DP runs cleanly & records neighbor provenance (`left_char`/`right_char`)
    phrases = [
        "alpha beta gamma delta",
        "aqua oleum et mel",
        "radix herba et cortex",
        "mercurius et sulphur",
        "dextra manus et pes",
        "semen alba et nigra",
        "acetum et vinum",
        "pulvis subtilis et purus",
    ]
    lines = [_make_clean_latin_line(p, source_stem=f"em_s{i}", line_id=f"em_l{i}") for i, p in enumerate(phrases)]
    bank = harvest_allograph_bank(
        lines=lines,
        bank_id="em_pass2_test",
        script="latin",
        exclude_stems=set(),
        template_guided=True,
        seed=7,
    )
    assert bank.harvest_stats["template_guided_pass2"] is True
    assert "glyphs_pruned_fused_bigram" in bank.harvest_stats
    # At least some interior glyphs carry recorded left/right neighbor context
    all_g = [g for gl in bank.glyphs_by_char.values() for g in gl]
    assert any(g.left_char or g.right_char for g in all_g)

    # 2. Neighbor-context bigram fusion gate catches a synthetically fused 'ex' crop labeled as 'x'
    sbank = _make_styled_bank("bigram_gate", cv2.FONT_HERSHEY_SIMPLEX, 2, chars="ex")
    for ch in ("e", "x"):
        while len(sbank.glyphs_by_char[ch]) < 6:
            sbank.glyphs_by_char[ch].append(sbank.glyphs_by_char[ch][0])
        t = _bank_char_template(sbank, ch)
        assert t is not None
        sbank.consensus_masks[ch] = t

    # Clean 'x' variants with left_char='e'
    clean_xs = [
        AllographGlyph(
            char="x",
            alpha=g.alpha.copy(),
            baseline_y=g.baseline_y,
            advance_px=g.advance_px,
            origin_id="bigram_gate",
            script="latin",
            source_stem=f"clean_x_{i}",
            line_id=f"cx_{i}",
            confidence=0.9,
            is_rtl=False,
            left_char="e",
            right_char="t",
        )
        for i, g in enumerate(sbank.glyphs_by_char["x"][:3])
    ]
    # Build a tightly fused 'ex' bitmap mislabeled as 'x'
    ea = sbank.glyphs_by_char["e"][0].alpha
    xa = sbank.glyphs_by_char["x"][0].alpha
    fh = max(ea.shape[0], xa.shape[0])
    fused = np.zeros((fh, ea.shape[1] + xa.shape[1] - 2), dtype=np.uint8)
    fused[fh - ea.shape[0] :, : ea.shape[1]] = np.maximum(fused[fh - ea.shape[0] :, : ea.shape[1]], ea)
    fused[fh - xa.shape[0] :, ea.shape[1] - 2 :] = np.maximum(fused[fh - xa.shape[0] :, ea.shape[1] - 2 :], xa)
    fused_x = AllographGlyph(
        char="x",
        alpha=fused,
        baseline_y=float(fh - 2),
        advance_px=float(fused.shape[1]),
        origin_id="bigram_gate",
        script="latin",
        source_stem="fused_ex_stem",
        line_id="fx_0",
        confidence=0.75,
        is_rtl=False,
        left_char="e",
        right_char="t",
    )

    test_map = {"e": sbank.glyphs_by_char["e"], "x": clean_xs + [fused_x]}
    cleaned, n_fused, flagged = _prune_fused_bigram_glyphs(
        test_map,
        sbank.consensus_masks,
        body_h=float(sbank.median_line_height_px / 1.65),
    )
    assert n_fused >= 1
    assert any(f["fused_bigram"] == "ex" for f in flagged)
    assert all(g.source_stem != "fused_ex_stem" for g in cleaned["x"])
    assert len(cleaned["x"]) == len(clean_xs)


def test_quality_ranking_probabilistic_sampling_and_license_aware_scouting(tmp_path: Path) -> None:
    from rediscover.ocr.synth_lab import scout_and_build_hybrid_fonts

    # 1. Harvested bank computes composite `quality_score`, sorts best-first, and persists through save/load
    phrases = [
        "alpha beta gamma delta",
        "aqua oleum et mel",
        "radix herba et cortex",
        "mercurius et sulphur",
        "dextra manus et pes",
        "semen alba et nigra",
    ]
    lines = [_make_clean_latin_line(p, source_stem=f"q_s{i}", line_id=f"q_l{i}") for i, p in enumerate(phrases)]
    bank = harvest_allograph_bank(lines=lines, bank_id="q_rank_test", script="latin", exclude_stems=set(), seed=13)
    assert bank.harvest_stats.get("mean_quality_score", 0.0) > 0.4
    for glist in bank.glyphs_by_char.values():
        qs = [g.quality_score for g in glist]
        assert all(0.05 <= q <= 1.0 for q in qs)
        assert qs == sorted(qs, reverse=True), "Variants must be sorted best-first by quality_score"

    saved = bank.save(tmp_path / "q_bank")
    reloaded = AllographBank.load(saved)
    for ch in bank.glyphs_by_char:
        assert [round(g.quality_score, 3) for g in reloaded.glyphs_by_char[ch]] == [
            round(g.quality_score, 3) for g in bank.glyphs_by_char[ch]
        ]

    # 2. Quality-weighted probabilistic sampling favors top-ranked variants while keeping strict anti-repeat!
    sbank = _make_styled_bank("q_sample", cv2.FONT_HERSHEY_SIMPLEX, 2, chars="a")
    while len(sbank.glyphs_by_char["a"]) < 5:
        src_g = sbank.glyphs_by_char["a"][0]
        sbank.glyphs_by_char["a"].append(
            AllographGlyph(
                char=src_g.char,
                alpha=src_g.alpha.copy(),
                baseline_y=src_g.baseline_y,
                advance_px=src_g.advance_px,
                origin_id=src_g.origin_id,
                script=src_g.script,
                source_stem=f"{src_g.source_stem}_dup{len(sbank.glyphs_by_char['a'])}",
                line_id=src_g.line_id,
                confidence=src_g.confidence,
                is_rtl=src_g.is_rtl,
            )
        )
    sbank.glyphs_by_char["a"][0].quality_score = 0.98
    sbank.glyphs_by_char["a"][1].quality_score = 0.94
    for g_lo in sbank.glyphs_by_char["a"][2:]:
        g_lo.quality_score = 0.25
    _, boxes = render_living_font_line("a" * 40, sbank, seed=42, quality_power=3.5, return_char_boxes=True)
    v_ids = [b["variant_idx"] for b in boxes]
    assert all(v_ids[i] != v_ids[i + 1] for i in range(len(v_ids) - 1)), "Anti-repeat must hold under quality sampling"
    top2_hits = sum(1 for v in v_ids if v in (0, 1))
    assert top2_hits >= 28, f"Expected strong preference for high-quality variants (got {top2_hits}/40)"

    # 3. License-aware scouting: `same_license` keeps CC-BY-4.0 & CC-BY-NC-SA-4.0 cleanly separated!
    b_ccby_1 = _make_styled_bank("latin_ccby_1", cv2.FONT_HERSHEY_SIMPLEX, 2, chars="abcegmnorst")
    b_ccby_2 = _make_styled_bank("latin_ccby_2", cv2.FONT_HERSHEY_SIMPLEX, 3, chars="abcegmnorst")
    b_nc_1 = _make_styled_bank("latin_nc_1", cv2.FONT_HERSHEY_SIMPLEX, 2, chars="abcegmnorst")
    b_nc_2 = _make_styled_bank("latin_nc_2", cv2.FONT_HERSHEY_SIMPLEX, 3, chars="abcegmnorst")
    b_ccby_1.license, b_ccby_1.commercial_safe = "CC-BY-4.0", True
    b_ccby_2.license, b_ccby_2.commercial_safe = "CC-BY-4.0", True
    b_nc_1.license, b_nc_1.commercial_safe = "CC-BY-NC-SA-4.0", False
    b_nc_2.license, b_nc_2.commercial_safe = "CC-BY-NC-SA-4.0", False

    # Same-license default -> 2 clean clusters, each inheriting its exact parent license!
    scout_same = scout_and_build_hybrid_fonts(
        [b_ccby_1, b_nc_1, b_ccby_2, b_nc_2],
        min_similarity=0.60,
        license_policy="same_license",
    )
    assert scout_same["hybrid_count"] == 2
    inherited = {h.license for h in scout_same["hybrids"]}
    assert inherited == {"CC-BY-4.0", "CC-BY-NC-SA-4.0"}
    ccby_h = next(h for h in scout_same["hybrids"] if h.license == "CC-BY-4.0")
    assert ccby_h.commercial_safe is True
    assert set(ccby_h.harvest_stats["scout_cluster_members"]) == {"latin_ccby_1", "latin_ccby_2"}
    # Blended hybrid variants are quality-ranked descending!
    for glist in ccby_h.glyphs_by_char.values():
        qs = [g.quality_score for g in glist]
        assert qs == sorted(qs, reverse=True)

    # Commercial-safe policy -> excludes NC banks cleanly!
    scout_safe = scout_and_build_hybrid_fonts(
        [b_ccby_1, b_nc_1, b_ccby_2, b_nc_2],
        min_similarity=0.60,
        license_policy="commercial_safe",
    )
    assert scout_safe["hybrid_count"] == 1
    assert scout_safe["hybrids"][0].commercial_safe is True
    assert set(scout_safe["skipped_license_bank_ids"]) == {"latin_nc_1", "latin_nc_2"}

    # Explicit escape hatch `ignore_licenses=True` -> merges across all 4 similar banks & records strictest combined license!
    scout_any = scout_and_build_hybrid_fonts(
        [b_ccby_1, b_nc_1, b_ccby_2, b_nc_2],
        min_similarity=0.60,
        max_donors_per_hybrid=4,
        ignore_licenses=True,
    )
    assert scout_any["license_policy"] == "any"
    assert scout_any["ignore_licenses"] is True
    assert scout_any["hybrid_count"] == 1
    merged = scout_any["hybrids"][0]
    assert len(merged.harvest_stats["scout_cluster_members"]) == 4
    assert merged.license == "CC-BY-NC-SA-4.0"
    assert merged.commercial_safe is False


def test_script_aware_neighborhood_scale_drift_and_ascender_preservation() -> None:
    from rediscover.ocr.synth_lab.allograph_font import (
        _glyph_primary_ink_height,
        _harmonize_char_height_outliers,
        _normalize_neighborhood_scale_drift,
    )

    def _mk_box(ch: str, h: int, w: int = 16, lid: str = "l1") -> AllographGlyph:
        a = np.zeros((h + 4, w + 4), dtype=np.uint8)
        a[2 : h + 2, 2 : w + 2] = 220
        return AllographGlyph(
            char=ch,
            alpha=a,
            baseline_y=float(h + 1),
            advance_px=float(w + 4),
            origin_id="sc_test",
            script="latin",
            source_stem="s0",
            line_id=lid,
            confidence=0.9,
            is_rtl=False,
        )

    # Line 1: normal x-height = 30 px (with tall ascender 'l' = 54 px, ratio = 1.80)
    # Line 2: shrunken perspective line with x-height = 20 px (ascender 'l' = 36 px, same ratio = 1.80!)
    recs = {
        "s0::l1": [
            (10.0, "a", _mk_box("a", 30, lid="l1")),
            (30.0, "e", _mk_box("e", 30, lid="l1")),
            (50.0, "n", _mk_box("n", 30, lid="l1")),
            (70.0, "o", _mk_box("o", 30, lid="l1")),
            (90.0, "l", _mk_box("l", 54, lid="l1")),
        ],
        "s0::l2": [
            (10.0, "a", _mk_box("a", 20, lid="l2")),
            (30.0, "e", _mk_box("e", 20, lid="l2")),
            (50.0, "n", _mk_box("n", 20, lid="l2")),
            (70.0, "o", _mk_box("o", 20, lid="l2")),
            (90.0, "l", _mk_box("l", 36, lid="l2")),
        ],
    }
    norm_map, n_rescaled, _ = _normalize_neighborhood_scale_drift(recs, "latin")
    assert n_rescaled >= 4
    # Line 2's 'a' and ascender 'l' both scaled up proportionally — 'l' stays ~1.8x taller than 'a'!
    a_l2 = next(g for g in norm_map["a"] if g.line_id == "l2")
    l_l2 = next(g for g in norm_map["l"] if g.line_id == "l2")
    h_a = _glyph_primary_ink_height(a_l2.alpha)
    h_l = _glyph_primary_ink_height(l_l2.alpha)
    assert h_a >= 22.5, f"Shrunken line 'a' should be scaled up toward neighborhood canon (got {h_a:.1f})"
    assert 1.65 <= (h_l / h_a) <= 1.95, f"Ascender 'l'/'a' proportion must stay intact (got {h_l/h_a:.2f})"

    # Per-character outlier pull gently lifts a lone tiny 'o' toward the median 'o'
    o_pool = {"o": [_mk_box("o", 30), _mk_box("o", 30), _mk_box("o", 31), _mk_box("o", 30), _mk_box("o", 18)]}
    h_before = _glyph_primary_ink_height(o_pool["o"][-1].alpha)
    h_map, n_h = _harmonize_char_height_outliers(o_pool)
    assert n_h == 1
    assert _glyph_primary_ink_height(h_map["o"][-1].alpha) >= h_before + 3.0


def test_hand_style_classification_and_complete_linkage_style_guard() -> None:
    import math
    from rediscover.ocr.synth_lab import (
        compare_hand_styles,
        describe_hand_style,
        scout_and_build_hybrid_fonts,
    )

    def _shear_bank(bank: AllographBank, shear_x: float, new_id: str) -> AllographBank:
        """Apply forward italic slant (`shear_x > 0`) to every glyph in a bank."""
        out_g: dict[str, list[AllographGlyph]] = {}
        for ch, gl in bank.glyphs_by_char.items():
            sheared: list[AllographGlyph] = []
            for g in gl:
                h, w = g.alpha.shape[:2]
                pad = int(math.ceil(abs(shear_x) * h)) + 2
                M = np.array([[1.0, -shear_x, float(pad)], [0.0, 1.0, 0.0]], dtype=np.float32)
                warped = cv2.warpAffine(g.alpha, M, (w + 2 * pad, h), flags=cv2.INTER_CUBIC, borderValue=0)
                sheared.append(
                    AllographGlyph(
                        char=g.char,
                        alpha=warped,
                        baseline_y=g.baseline_y,
                        advance_px=float(warped.shape[1]),
                        origin_id=new_id,
                        script=g.script,
                        source_stem=g.source_stem,
                        line_id=g.line_id,
                        confidence=g.confidence,
                        is_rtl=g.is_rtl,
                    )
                )
            out_g[ch] = sheared
        return AllographBank(
            bank_id=new_id,
            script=bank.script,
            is_rtl=bank.is_rtl,
            origin_ids=[new_id],
            median_line_height_px=bank.median_line_height_px,
            space_advance_px=bank.space_advance_px,
            glyphs_by_char=out_g,
            license=bank.license,
            commercial_safe=bank.commercial_safe,
            zero_leakage_verified=True,
        )

    b_up1 = _make_styled_bank("upright_book1", cv2.FONT_HERSHEY_SIMPLEX, 3, chars="abceghlmnorstu")
    b_up2 = _make_styled_bank("upright_book2", cv2.FONT_HERSHEY_SIMPLEX, 3, chars="abceghlmnorstu")
    b_cur_base = _make_styled_bank("cursive_base", cv2.FONT_HERSHEY_SIMPLEX, 1, chars="abceghlmnorstu")
    b_cur = _shear_bank(b_cur_base, shear_x=0.35, new_id="slanted_cursive")
    for b in (b_up1, b_up2, b_cur):
        b.license, b.commercial_safe = "CC-BY-4.0", True

    st_up1 = describe_hand_style(b_up1)
    st_up2 = describe_hand_style(b_up2)
    st_cur = describe_hand_style(b_cur)
    assert abs(st_up1["slant_deg"]) < 6.0
    assert st_cur["slant_deg"] > 10.0, f"Sheared cursive must register strong forward slant (got {st_cur})"
    assert "slanted" in st_cur["hand_style_archetype"]
    assert compare_hand_styles(st_up1, st_up2) > 0.90
    assert compare_hand_styles(st_up1, st_cur) < 0.70

    # Style-first complete-linkage scout groups the 2 upright hands together and keeps the slanted cursive out!
    res = scout_and_build_hybrid_fonts(
        [b_up1, b_up2, b_cur],
        min_similarity=0.65,
        min_style_similarity=0.72,
        license_policy="same_license",
    )
    assert res["hybrid_count"] == 1
    assert set(res["clusters"][0]["members"]) == {"upright_book1", "upright_book2"}
    assert "slanted_cursive" in res["unclustered_bank_ids"]


def test_style_adapted_gap_backfill_and_compound_w_synthesis() -> None:
    import math
    from rediscover.ocr.synth_lab import (
        backfill_missing_glyphs,
        describe_hand_style,
    )

    # Target bank: slanted CC-BY-4.0 hand missing 'k', 'z', and 'w'
    tgt_base = _make_styled_bank("tgt_slant", cv2.FONT_HERSHEY_SIMPLEX, 2, chars="abceghmnorstuv")
    for ch, gl in tgt_base.glyphs_by_char.items():
        sheared = []
        for g in gl:
            h, w = g.alpha.shape[:2]
            pad = int(math.ceil(0.32 * h)) + 2
            M = np.array([[1.0, -0.32, float(pad)], [0.0, 1.0, 0.0]], dtype=np.float32)
            wp = cv2.warpAffine(g.alpha, M, (w + 2 * pad, h), flags=cv2.INTER_CUBIC, borderValue=0)
            sheared.append(
                AllographGlyph(
                    char=g.char, alpha=wp, baseline_y=g.baseline_y, advance_px=float(wp.shape[1]),
                    origin_id="tgt_slant", script="latin", source_stem=g.source_stem,
                    line_id=g.line_id, confidence=0.9, is_rtl=False, quality_score=0.88,
                )
            )
        tgt_base.glyphs_by_char[ch] = sheared
    tgt_base.license, tgt_base.commercial_safe = "CC-BY-4.0", True

    # Donor 1 (same CC-BY-4.0 license): upright bank carrying 'k'
    dnr_ccby = _make_styled_bank("dnr_ccby", cv2.FONT_HERSHEY_SIMPLEX, 2, chars="abceghkmnorstuv")
    dnr_ccby.license, dnr_ccby.commercial_safe = "CC-BY-4.0", True
    # Donor 2 (NC license): carries 'z' (must be skipped under same_license, allowed under ignore_licenses!)
    dnr_nc = _make_styled_bank("dnr_nc", cv2.FONT_HERSHEY_SIMPLEX, 2, chars="abceghmnorstuvz")
    dnr_nc.license, dnr_nc.commercial_safe = "CC-BY-NC-SA-4.0", False

    # 1. Default `same_license`: borrows & style-adapts 'k' from CC-BY donor, synthesizes 'w' from v+v, skips NC 'z'!
    filled, rep = backfill_missing_glyphs(
        tgt_base,
        [dnr_ccby, dnr_nc],
        target_chars="abckwz",
        min_variants=2,
        license_policy="same_license",
    )
    assert filled.license == "CC-BY-4.0"
    assert filled.commercial_safe is True
    assert "k" in filled.glyphs_by_char
    assert filled.glyphs_by_char["k"][0].origin_id.startswith("backfill_adapted::")
    assert "w" in filled.glyphs_by_char
    assert filled.glyphs_by_char["w"][0].origin_id.startswith("compound_synth::")
    assert "z" not in filled.glyphs_by_char
    assert "dnr_nc" in rep["donors_skipped_license"]
    # Adapted 'k' should preserve strong forward slant matching target hand!
    tgt_st = describe_hand_style(tgt_base)
    assert tgt_st["slant_deg"] > 10.0

    # 2. Explicit escape hatch `ignore_licenses=True`: fills 'z' too & records combined NC license!
    filled_any, rep_any = backfill_missing_glyphs(
        tgt_base,
        [dnr_ccby, dnr_nc],
        target_chars="abckwz",
        min_variants=2,
        ignore_licenses=True,
    )
    assert "z" in filled_any.glyphs_by_char
    assert filled_any.license == "CC-BY-NC-SA-4.0"
    assert filled_any.commercial_safe is False
    assert rep_any["chars_filled"] == 3


def test_tier2_diacritic_harvest_smallcaps_ligatures_and_medieval_equivalents() -> None:
    from rediscover.ocr.synth_lab import backfill_missing_glyphs

    # 1. Pure Tier-2 (zero external donors!) on a Latin bank with a real accented `ā`
    bank = _make_styled_bank("latin_tier2", cv2.FONT_HERSHEY_SIMPLEX, 2, chars="aeiouvxzI")
    bank.license, bank.commercial_safe = "CC-BY-4.0", True
    # Add genuine `ā` (base `a` + distinct detached macron bar strictly above crown)
    a_g = bank.glyphs_by_char["a"][0]
    ah, aw = a_g.alpha.shape[:2]
    a_mac = np.zeros((ah + 12, aw), dtype=np.uint8)
    a_mac[12:, :] = a_g.alpha
    cv2.line(a_mac, (3, 4), (max(5, aw - 4), 4), 235, thickness=3)
    bank.glyphs_by_char["ā"] = [
        AllographGlyph(
            char="ā",
            alpha=a_mac,
            baseline_y=a_g.baseline_y + 12.0,
            advance_px=float(aw),
            origin_id="latin_tier2",
            script="latin",
            source_stem="s0",
            line_id="l_amac",
            confidence=0.92,
            is_rtl=False,
            quality_score=0.90,
        )
    ]

    filled, rep = backfill_missing_glyphs(
        bank,
        donor_banks=(),
        target_chars="ēōéæœVXJBA",
        min_variants=2,
        license_policy="same_license",
    )
    assert filled.license == "CC-BY-4.0"
    assert filled.commercial_safe is True
    # Real macron harvested directly from `ā` -> used to build `ē` and `ō`!
    assert rep["harvested_diacritic_marks"].get("U+0304", 0) >= 1
    assert rep["details"]["ē"]["method"] == "diacritic_harvested_synthesis"
    assert filled.glyphs_by_char["ē"][0].origin_id.startswith("diacritic_synth_harvested::")
    assert filled.glyphs_by_char["ē"][0].alpha.shape[0] > bank.glyphs_by_char["e"][0].alpha.shape[0]
    # Unattested acute (`é`) falls back cleanly to quill-nib-matched stroke
    assert rep["details"]["é"]["method"] == "diacritic_nib_synthesis"
    assert filled.glyphs_by_char["é"][0].origin_id.startswith("diacritic_synth_nib::")
    # Medieval ligatures (`æ`, `œ`) built from scribe's own `a+e` / `o+e`
    assert rep["details"]["æ"]["method"] == "compound_synthesis"
    assert rep["details"]["œ"]["method"] == "compound_synthesis"
    # Homomorphic small-caps (`V`, `X`) scaled up cleanly; non-homomorphic `B`/`A` NEVER faked!
    assert rep["details"]["V"]["method"] == "smallcaps_synthesis"
    assert rep["details"]["X"]["method"] == "smallcaps_synthesis"
    assert filled.glyphs_by_char["V"][0].alpha.shape[0] > bank.glyphs_by_char["v"][0].alpha.shape[0]
    assert "B" not in filled.glyphs_by_char and "B" in rep["still_missing"]
    assert "A" not in filled.glyphs_by_char and "A" in rep["still_missing"]
    # Historically exact medieval equivalent: `J` <- `I`
    assert rep["details"]["J"]["method"] == "medieval_equiv_synthesis"
    assert filled.glyphs_by_char["J"][0].origin_id.startswith("medieval_equiv_synth::")

    # 2. Polytonic Greek multi-mark composition (`ἄ` = α+smooth+acute, `ῇ` = η+perispomeni+iota subscript)
    grk = _make_styled_bank("greek_tier2", cv2.FONT_HERSHEY_SIMPLEX, 2, chars="aoe")
    grk.script = "greek"
    grk.glyphs_by_char["α"] = [
        AllographGlyph(
            char="α", alpha=g.alpha.copy(), baseline_y=g.baseline_y, advance_px=g.advance_px,
            origin_id="greek_tier2", script="greek", source_stem=g.source_stem, line_id=g.line_id,
            confidence=0.9, is_rtl=False, quality_score=0.88,
        )
        for g in grk.glyphs_by_char["a"]
    ]
    grk.glyphs_by_char["η"] = [
        AllographGlyph(
            char="η", alpha=g.alpha.copy(), baseline_y=g.baseline_y, advance_px=g.advance_px,
            origin_id="greek_tier2", script="greek", source_stem=g.source_stem, line_id=g.line_id,
            confidence=0.9, is_rtl=False, quality_score=0.88,
        )
        for g in grk.glyphs_by_char["e"]
    ]
    grk_filled, grk_rep = backfill_missing_glyphs(grk, donor_banks=(), target_chars="ἄῇ", min_variants=2)
    assert "ἄ" in grk_filled.glyphs_by_char
    assert "ῇ" in grk_filled.glyphs_by_char
    assert grk_filled.glyphs_by_char["ἄ"][0].alpha.shape[0] > grk.glyphs_by_char["α"][0].alpha.shape[0]
    assert grk_filled.glyphs_by_char["ῇ"][0].alpha.shape[0] > grk.glyphs_by_char["η"][0].alpha.shape[0]
    assert grk_rep["chars_filled"] == 2
