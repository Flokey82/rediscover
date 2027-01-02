"""Unit and end-to-end invariant tests for Rediscover's Vector Stroke & Virtual Quill Engine."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from rediscover.ocr.synthetic.alchemical_strokes import (
    ALL_STROKE_SYMBOLS,
    build_alchemical_stroke_bank,
    build_alchemical_stroke_glyph,
    get_alchemical_variant_count,
    render_alchemical_symbol_mask,
)
from rediscover.ocr.synthetic.alchemical_symbols import (
    ALL_TARGET_SYMBOLS,
    build_kassel_alchemica_synth_dataset,
)
from rediscover.ocr.synthetic.stroke_engine import (
    VIRTUAL_SCRIBES,
    GlyphStrokes,
    Stroke,
    StrokeFontBank,
    extract_ttf_outline_contours,
    extract_ttf_skeleton_glyph,
    load_open_stroke_banks,
    parse_svg_path_d,
    perturb_glyph_strokes,
    render_glyph_strokes,
    render_nudged_ttf_glyph,
    render_nudged_ttf_line,
    render_stroke_text_line,
    sample_virtual_scribe,
    vectorize_glyph_directory,
    vectorize_real_glyph_crop,
)

FONTS_DIR = Path("data/synth_glyphflow_fonts")
STROKE_FONTS_DIR = Path("data/synth_stroke_fonts")


def test_all_48_alchemical_symbols_have_multi_topology_variants():
    rng = np.random.default_rng(1604)
    for sym in ALL_TARGET_SYMBOLS:
        assert sym in ALL_STROKE_SYMBOLS, f"Missing target symbol {sym!r} in ALL_STROKE_SYMBOLS"
    for sym in ALL_STROKE_SYMBOLS:
        nv = get_alchemical_variant_count(sym)
        assert nv >= 2, f"Expected >= 2 historical topologies for {sym!r}, got {nv}"
        vids = set()
        for vi in range(nv):
            g = build_alchemical_stroke_glyph(sym, rng, variant_idx=vi)
            assert g.char == sym
            assert len(g.strokes) >= 1
            vids.add(g.variant_id)
            mask = render_alchemical_symbol_mask(sym, target_h=44, rng=rng, variant_idx=vi)
            assert mask.ndim == 2 and mask.dtype == np.uint8
            assert int(mask.max()) >= 120
            assert int((mask > 30).sum()) >= 20
        assert len(vids) >= 2, f"Expected distinct variant_ids for {sym!r}, got {vids}"


def test_all_virtual_scribes_render_distinct_nib_styles():
    rng = np.random.default_rng(77)
    g = build_alchemical_stroke_glyph("☿", rng, variant_idx=0)
    masks = {}
    for name, scr in VIRTUAL_SCRIBES.items():
        m = render_glyph_strokes(g, target_h=52, scribe=scr, rng=np.random.default_rng(77), perturb=True)
        assert m.ndim == 2 and int(m.max()) >= 120
        masks[name] = m
    assert len(masks) == 7
    # Formal vs hurried scribe should not be identical
    assert masks["kanzlei_formal"].shape != masks["dry_hurried_hand"].shape or not np.array_equal(
        masks["kanzlei_formal"], masks["dry_hurried_hand"]
    )
    sampled = sample_virtual_scribe(rng)
    assert sampled.nib_width_em > 0.02


def test_closed_triangle_never_drops_edge_under_hurry():
    """Regression guard: closed 3-vertex triangles must stay complete even with loop_gap_prob=1.0."""
    rng = np.random.default_rng(99)
    scr = VIRTUAL_SCRIBES["dry_hurried_hand"].copy(loop_gap_prob=1.0, hurry=0.75)
    for vi in range(3):
        g = build_alchemical_stroke_glyph("🜂", rng, variant_idx=vi)
        gp = perturb_glyph_strokes(g, scr, rng)
        total_pts = sum(len(s.points) for s in gp.strokes)
        assert total_pts >= 20
        m = render_glyph_strokes(g, target_h=50, scribe=scr, rng=rng)
        # Bottom third of triangle must retain substantial ink (horizontal base intact!)
        bh = m.shape[0]
        assert int((m[int(bh * 0.68) :, :] > 40).sum()) >= 25


def test_svg_path_parser_and_open_plotter_fonts_roundtrip(tmp_path: Path):
    polys = parse_svg_path_d("M 0 0 L 10 0 Q 20 10 10 20 C 5 25 0 20 0 10 Z")
    assert len(polys) == 1
    pts, is_closed = polys[0]
    assert is_closed is True
    assert len(pts) >= 12

    if not STROKE_FONTS_DIR.exists():
        pytest.skip("data/synth_stroke_fonts not present")
    banks = load_open_stroke_banks(STROKE_FONTS_DIR)
    assert len(banks) >= 10
    bank = banks[0]
    assert len(bank) >= 90
    # JSON cache roundtrip
    cache_fp = bank.save_json(tmp_path / "test_bank.json")
    loaded = StrokeFontBank.load_json(cache_fp)
    assert len(loaded) == len(bank)
    assert "A" in loaded and "a" in loaded

    alch_bank = build_alchemical_stroke_bank(seed=42)
    mask, by = render_stroke_text_line(
        "℞ Nimb ☿ und ☉: Öl!",
        loaded,
        VIRTUAL_SCRIBES["alchemist_notebook"],
        em_px=38,
        rng=np.random.default_rng(12),
        fallback_banks=(alch_bank,),
    )
    assert mask.ndim == 2 and mask.shape[1] > 120 and int(mask.max()) >= 140
    assert 8 <= by <= mask.shape[0]


def test_ttf_skeletonization_and_pure_outline_nudging():
    fp = FONTS_DIR / "Fondamento-Italic.ttf"
    if not fp.exists():
        pytest.skip("Fondamento-Italic.ttf not present")

    # Universal TTF -> Centerline Skeletonizer (minimal-8 thinning + tangent stitching)
    g_e = extract_ttf_skeleton_glyph(fp, "e", render_px=128)
    g_o_uml = extract_ttf_skeleton_glyph(fp, "Ö", render_px=128)
    g_x = extract_ttf_skeleton_glyph(fp, "X", render_px=128)
    assert g_e is not None and 1 <= len(g_e.strokes) <= 4
    assert g_o_uml is not None and 3 <= len(g_o_uml.strokes) <= 6
    assert g_x is not None and 2 <= len(g_x.strokes) <= 5

    # Pure-Python TrueType vector outline extraction (including compound glyph Ö!)
    og_o = extract_ttf_outline_contours(fp, "Ö")
    assert og_o is not None and len(og_o.contours) >= 3

    rng = np.random.default_rng(55)
    m1, _ = render_nudged_ttf_glyph(fp, "A", target_h=48, rng=rng)
    m2, _ = render_nudged_ttf_glyph(fp, "A", target_h=48, rng=rng)
    assert m1.ndim == 2 and int(m1.max()) >= 150
    # Two nudged instances of the same letter should be distinct (breaks template memorization!)
    assert m1.shape != m2.shape or not np.array_equal(m1, m2)

    alch_bank = build_alchemical_stroke_bank(seed=42)
    line_m, by = render_nudged_ttf_line(
        "Ex ☿ et ☉: Öl",
        fp,
        em_px=38,
        rng=rng,
        fallback_banks=(alch_bank,),
        scribe=VIRTUAL_SCRIBES["kanzlei_formal"],
    )
    assert line_m.ndim == 2 and line_m.shape[1] > 80 and int(line_m.max()) >= 150
    assert by >= 8


def test_real_glyph_crop_vectorizer_auto_polarity_and_clarity(tmp_path: Path):
    rng = np.random.default_rng(2027)
    # 1. Bright-ink-on-black alpha mask (like AllographGlyph.alpha / verified_glyphs_master)
    alpha_merc = render_alchemical_symbol_mask("☿", target_h=56, rng=rng)
    res_alpha = vectorize_real_glyph_crop(alpha_merc, "☿", is_alpha_mask=None, min_clarity=0.40)
    assert res_alpha.glyph is not None
    assert res_alpha.clarity_score >= 0.55
    assert 1 <= res_alpha.stroke_count <= 8

    # 2. Dark-ink-on-parchment raw color crop (simulated real manuscript scan + stray corner speck)
    h, w = alpha_merc.shape
    pad = 12
    parch = np.full((h + 2 * pad, w + 2 * pad, 3), [190, 212, 226], dtype=np.float32)
    parch += rng.normal(0.0, 3.0, size=parch.shape).astype(np.float32)
    ink_f = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.float32)
    ink_f[pad : pad + h, pad : pad + w] = alpha_merc.astype(np.float32) / 255.0
    # Add tiny stray border speck on far-left edge (should be pruned!)
    ink_f[2:6, 0:2] = 0.9
    raw_bgr = np.clip(parch * (1.0 - 0.82 * ink_f[:, :, None]) + 28.0 * 0.82 * ink_f[:, :, None], 0, 255).astype(np.uint8)
    res_raw = vectorize_real_glyph_crop(raw_bgr, "☿", is_alpha_mask=None, min_clarity=0.35)
    assert res_raw.glyph is not None
    assert res_raw.clarity_score >= 0.45

    # 3. Blank and solid-blob crops must be cleanly rejected
    blank = np.full((48, 48, 3), 215, dtype=np.uint8)
    blob = np.full((48, 48), 255, dtype=np.uint8)
    assert vectorize_real_glyph_crop(blank, "☉").glyph is None
    assert vectorize_real_glyph_crop(blob, "☉", is_alpha_mask=True).glyph is None

    # 4. Directory vectorizer with UXXXX folders and _ctx skipping
    gdir = tmp_path / "real_crops"
    (gdir / "U263F").mkdir(parents=True)
    (gdir / "U1F70D").mkdir(parents=True)
    cv2.imwrite(str(gdir / "U263F" / "m1.png"), alpha_merc)
    cv2.imwrite(str(gdir / "U263F" / "m1_ctx.jpg"), raw_bgr)  # must be skipped
    alpha_sulf = render_alchemical_symbol_mask("🜍", target_h=56, rng=rng)
    cv2.imwrite(str(gdir / "U1F70D" / "s1.png"), alpha_sulf)

    bank, stats = vectorize_glyph_directory(gdir, min_clarity=0.35)
    assert stats["chars_vectorized"] == 2
    assert stats["glyphs_attempted"] == 2  # skipped _ctx
    assert "☿" in bank and "🜍" in bank


def test_build_kassel_alchemica_synth_dataset_hybrid_stroke(tmp_path: Path):
    if not (FONTS_DIR / "NotoSansSymbols2-Regular.ttf").exists():
        pytest.skip("OFL fonts not present in data/synth_glyphflow_fonts")
    out_dir = tmp_path / "alch_hybrid"
    summary = build_kassel_alchemica_synth_dataset(
        out_dir,
        n_lines=16,
        seed=1604,
        use_real_swatches=False,
        render_mode="hybrid_stroke",
    )
    assert summary["n_lines"] == 16
    assert summary["render_mode"] == "hybrid_stroke"
    assert sum(summary["render_mode_counts"].values()) == 16
    assert (out_dir / "qc_alchemical_symbols_sheet.jpg").exists()
    assert (out_dir / "training_mix_summary.json").exists()
    jpgs = list((out_dir / "lines").glob("*.jpg"))
    gts = list((out_dir / "lines").glob("*.gt.txt"))
    assert len(jpgs) == 16 and len(gts) == 16
    parsed = json.loads((out_dir / "training_mix_summary.json").read_text(encoding="utf-8"))
    assert parsed["n_lines"] == 16


def test_trigram_cursive_joining_and_boundary_extraction():
    from rediscover.ocr.synthetic.stroke_engine import (
        detect_cursive_anchors,
        segment_cursive_trigram_boundary,
        synthesize_trigram_cursive_connectors,
    )

    if not STROKE_FONTS_DIR.exists():
        pytest.skip("data/synth_stroke_fonts not present")
    banks = load_open_stroke_banks(STROKE_FONTS_DIR)
    bank = next((b for b in banks if "EMSReadabilityItalic" in b.source_path), banks[0])
    scr = VIRTUAL_SCRIBES["pointed_cursive"]
    alch_bank = build_alchemical_stroke_bank(seed=1604)

    # Verify high-exit vs low-exit anchor classification
    g_o = bank.sample_glyph("o", np.random.default_rng(1))
    g_n = bank.sample_glyph("n", np.random.default_rng(1))
    assert g_o is not None and g_n is not None
    a_o = detect_cursive_anchors(g_o)
    a_n = detect_cursive_anchors(g_n)
    assert a_o.can_join_right and a_o.exit_style == "high"
    assert a_n.can_join_left and a_n.exit_style == "low"

    # Connected cursive line adds ink via hairline ligatures compared to disconnected (same seed!)
    m_disc, _ = render_stroke_text_line(
        "von oleo wein ☿ij",
        bank,
        scr,
        em_px=40,
        rng=np.random.default_rng(321),
        fallback_banks=(alch_bank,),
        cursive_connect=False,
    )
    m_conn, _ = render_stroke_text_line(
        "von oleo wein ☿ij",
        bank,
        scr,
        em_px=40,
        rng=np.random.default_rng(321),
        fallback_banks=(alch_bank,),
        cursive_connect=True,
    )
    assert m_conn.ndim == 2 and int(m_conn.max()) >= 150
    assert m_conn.shape != m_disc.shape or not np.array_equal(m_conn, m_disc)

    # Test real connected cursive 3-glyph boundary extractor on rendered connected word "von"
    word_m, by = render_stroke_text_line(
        "von",
        bank,
        scr,
        em_px=48,
        rng=np.random.default_rng(42),
        cursive_connect=True,
    )
    ext = segment_cursive_trigram_boundary(
        word_m,
        "o",
        prev_char="v",
        next_char="n",
        baseline_y_px=float(by),
        is_alpha_mask=True,
    )
    assert ext.glyph is not None
    assert ext.left_boundary_xy is not None and ext.right_boundary_xy is not None
    assert ext.right_boundary_xy[0] > ext.left_boundary_xy[0]
    assert ext.glyph.variant_id == "trigram_v_o_n"


def test_scribe_identity_consistency_and_pen_lift_dropouts():
    from rediscover.ocr.synthetic.stroke_engine import (
        ScribeIdentity,
        apply_scribe_anatomy,
        derive_cousin_identity,
        sample_scribe_identity,
    )

    rng = np.random.default_rng(1234)
    ident_tall = ScribeIdentity("tall_notary", seed=42, aspect_x=0.76, ascender_scale=1.35, crossbar_slope_deg=8.0)
    ident_wide = ScribeIdentity("wide_baroque", seed=99, aspect_x=1.26, ascender_scale=0.80, crossbar_slope_deg=-6.0)

    # Deterministic per-character habit cache independent of call order
    h1 = ident_tall.get_char_habit("e", drift_amp=0.02, slip_amp=0.02, rot_amp=3.0, scale_amp=0.05)
    h2 = ident_tall.get_char_habit("e", drift_amp=0.02, slip_amp=0.02, rot_amp=3.0, scale_amp=0.05)
    assert np.array_equal(h1["dx_grid"], h2["dx_grid"])
    assert h1["preferred_variant_hash"] == h2["preferred_variant_hash"]

    # Global anatomical proportions measurably alter glyph advance & proportions
    g_base = build_alchemical_stroke_glyph("☿", rng, variant_idx=0)
    g_tall = apply_scribe_anatomy(g_base, ident_tall)
    g_wide = apply_scribe_anatomy(g_base, ident_wide)
    assert g_wide.advance > g_tall.advance * 1.4

    # Cousin identity stays near parent anatomy with a fresh seed
    cousin = derive_cousin_identity(ident_tall, rng, divergence=0.25)
    assert cousin.seed != ident_tall.seed
    assert abs(cousin.aspect_x - ident_tall.aspect_x) < 0.25

    # Preferred variant consistency for multi-topology alchemical bank
    alch_bank = build_alchemical_stroke_bank(seed=1604)
    sampled_vids = [alch_bank.sample_glyph("♂", np.random.default_rng(i), identity=ident_tall).variant_id for i in range(25)]
    top_count = max(sampled_vids.count(v) for v in set(sampled_vids))
    assert top_count >= 16, f"Expected consistent preferred variant for scribe identity, got {sampled_vids}"

    # Pen-lift / late-landing / dry-nib skip removes partial ink while keeping text legible
    if not STROKE_FONTS_DIR.exists():
        pytest.skip("data/synth_stroke_fonts not present")
    banks = load_open_stroke_banks(STROKE_FONTS_DIR)
    bank = next((b for b in banks if "EMSReadabilityItalic" in b.source_path), banks[0])
    scr_full = VIRTUAL_SCRIBES["alchemist_notebook"].copy(pen_lift_prob=0.0, identity=ident_tall)
    scr_skip = VIRTUAL_SCRIBES["alchemist_notebook"].copy(pen_lift_prob=0.75, pen_lift_max_frac=0.26, identity=ident_tall)

    m_full, _ = render_stroke_text_line("tinctura mercurii et sulphuris", bank, scr_full, em_px=38, rng=np.random.default_rng(55))
    m_skip, _ = render_stroke_text_line("tinctura mercurii et sulphuris", bank, scr_skip, em_px=38, rng=np.random.default_rng(55))
    ink_full = float((m_full > 40).sum())
    ink_skip = float((m_skip > 40).sum())
    assert ink_skip < ink_full * 0.96, f"Expected pen-lift dropouts to reduce ink pixels ({ink_skip} vs {ink_full})"
    assert ink_skip > ink_full * 0.55, f"Pen-lift dropouts should remain legible ({ink_skip} vs {ink_full})"

    # Random identity sampler smoke test
    rand_id = sample_scribe_identity(rng)
    assert 0.70 <= rand_id.aspect_x <= 1.35


def test_multiscript_arabic_hebrew_kurrent_and_complex_shaping():
    from rediscover.ocr.synthetic.stroke_engine import (
        SCRIPT_VIRTUAL_SCRIBES,
        render_multiscript_stroke_line,
        shape_arabic_presentation_forms,
    )

    # 1. Pure-Python Arabic contextual shaping (Isolated/Initial/Medial/Final + Lam-Alif)
    shaped_bism = shape_arabic_presentation_forms("بسم")
    assert shaped_bism == "\ufe91\ufeb4\ufee2"  # beh-init + seen-med + meem-fin
    shaped_la = shape_arabic_presentation_forms("لا")
    assert shaped_la == "\ufefb"  # isolated lam-alif ligature
    assert len(SCRIPT_VIRTUAL_SCRIBES) >= 16

    # 2. Multi-script rendering across available OFL fonts (Arabic, Hebrew, Coptic, Greek, Devanagari)
    cases = [
        (Path("data/fonts/wave12/amiri.ttf"), "كتاب الطب", "arabic_naskh_qalam", True),
        (Path("data/fonts/wave12/aref_ruqaa.ttf"), "بسم الله", "arabic_ruqaa_qalam", True),
        (Path("data/fonts/wave12/david_libre.ttf"), "רפואה שלמה", "hebrew_genizah_kulmus", True),
        (Path("data/fonts/wave12/noto_coptic.ttf"), "Ⲡⲉⲛⲓⲱⲧ ⲉⲧϧⲉⲛ", "coptic_uncial_reed", False),
        (FONTS_DIR / "Cardo-Italic.ttf", "Σοφία καὶ ἰατρική", "greek_byzantine_reed", False),
        (FONTS_DIR / "Kalam-Regular.ttf", "आयुर्वेद चिकित्सा", "devanagari_sanskrit_reed", False),
    ]
    tested = 0
    for fpath, txt, skey, is_rtl in cases:
        if not fpath.exists():
            continue
        m, by = render_multiscript_stroke_line(
            txt,
            fpath,
            SCRIPT_VIRTUAL_SCRIBES[skey],
            em_px=38,
            rng=np.random.default_rng(77),
            rtl=is_rtl,
        )
        assert m.ndim == 2 and m.shape[1] >= 40 and int(m.max()) >= 140
        assert int((m > 30).sum()) >= 80
        assert by >= 8
        tested += 1
    assert tested >= 2
