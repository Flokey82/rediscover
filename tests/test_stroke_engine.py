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


def test_directional_curvature_sculpting_and_sharp_corner_shortening():
    from rediscover.ocr.synthetic.stroke_engine import (
        GlyphStrokes,
        ScribeIdentity,
        Stroke,
        apply_curvature_sculpting,
    )

    # 1. Closed oval loop centered at (0.35, 0.52) with rx=0.20, ry=0.22
    ang = np.linspace(0.0, 2.0 * np.pi, 41, dtype=np.float32)
    oval_pts = np.column_stack([0.35 + 0.20 * np.cos(ang), 0.52 + 0.22 * np.sin(ang)]).astype(np.float32)
    oval_g = GlyphStrokes(char="o", strokes=[Stroke(points=oval_pts, closed=True)], advance=0.70, baseline_y=0.76)

    # Convex gain expands radius symmetrically; negative dampens it
    g_conv_p = apply_curvature_sculpting(oval_g, ScribeIdentity(curve_convex_gain=0.55))
    g_conv_m = apply_curvature_sculpting(oval_g, ScribeIdentity(curve_convex_gain=-0.45))
    p0 = oval_g.strokes[0].points
    pp = g_conv_p.strokes[0].points
    pm = g_conv_m.strokes[0].points
    w0 = float(p0[:, 0].max() - p0[:, 0].min())
    wp = float(pp[:, 0].max() - pp[:, 0].min())
    wm = float(pm[:, 0].max() - pm[:, 0].min())
    assert wp > w0 * 1.12, f"Expected convex exaggeration to expand loop width ({wp} vs {w0})"
    assert wm < w0 * 0.90, f"Expected convex dampening to shrink loop width ({wm} vs {w0})"

    # Directional LEFT vs RIGHT loop cheek asymmetry
    g_left = apply_curvature_sculpting(oval_g, ScribeIdentity(curve_left_gain=0.55, curve_right_gain=-0.30))
    g_right = apply_curvature_sculpting(oval_g, ScribeIdentity(curve_left_gain=-0.30, curve_right_gain=0.55))
    pl = g_left.strokes[0].points
    pr = g_right.strokes[0].points
    assert float(pl[:, 0].min()) < float(p0[:, 0].min()) - 0.025  # left cheek puffed further left!
    assert float(pl[:, 0].max()) < float(p0[:, 0].max()) - 0.010  # right cheek flattened inward!
    assert float(pr[:, 0].max()) > float(p0[:, 0].max()) + 0.025  # right cheek puffed further right!
    assert float(pr[:, 0].min()) > float(p0[:, 0].min()) + 0.010  # left cheek flattened inward!

    # Directional UP vs DOWN loop asymmetry (screen coords: up = smaller y, down = larger y)
    g_up = apply_curvature_sculpting(oval_g, ScribeIdentity(curve_up_gain=0.52, curve_down_gain=-0.35))
    g_down = apply_curvature_sculpting(oval_g, ScribeIdentity(curve_up_gain=-0.35, curve_down_gain=0.52))
    pu = g_up.strokes[0].points
    pd = g_down.strokes[0].points
    assert float(pu[:, 1].min()) < float(p0[:, 1].min()) - 0.022  # top arch vaulted higher!
    assert float(pd[:, 1].max()) > float(p0[:, 1].max()) + 0.022  # bottom bowl deeper!

    # 2. Concave inward waist on an S/M valley: concave gain deepens inward pull
    m_pts = np.array(
        [[0.10, 0.76], [0.16, 0.18], [0.36, 0.62], [0.56, 0.18], [0.62, 0.76]],
        dtype=np.float32,
    )
    m_g = GlyphStrokes(char="M", strokes=[Stroke(points=m_pts, closed=False)], advance=0.72, baseline_y=0.76)

    # Sharp turning-point shortening retracts BOTH sharp top peaks downward & middle V valley upward!
    m_short = apply_curvature_sculpting(m_g, ScribeIdentity(sharp_corner_shorten=0.45))
    ms = m_short.strokes[0].points
    assert float(ms[:, 1].min()) > 0.18 + 0.035, f"Expected sharp M peaks to shorten inward ({ms[:, 1].min()})"
    # Middle V valley around x~0.36 should retract upward (smaller y than 0.62)
    mid_mask = (ms[:, 0] > 0.28) & (ms[:, 0] < 0.44)
    assert float(ms[mid_mask, 1].max()) < 0.62 - 0.030

    # 3. Systematic (x, y) turning-point shift & per-corner random messy (x, y) jitter
    m_lean_r = apply_curvature_sculpting(m_g, ScribeIdentity(sharp_corner_shift_x=0.45, sharp_corner_shift_y=-0.30))
    m_lean_l = apply_curvature_sculpting(m_g, ScribeIdentity(sharp_corner_shift_x=-0.45, sharp_corner_shift_y=0.30))
    # Top peaks should lean right + higher under (+x, -y) vs left + lower under (-x, +y)
    pr_pts = m_lean_r.strokes[0].points
    pl_pts = m_lean_l.strokes[0].points
    assert float(pr_pts[:, 1].min()) < float(pl_pts[:, 1].min()) - 0.04
    top_r = pr_pts[pr_pts[:, 1] < 0.35]
    top_l = pl_pts[pl_pts[:, 1] < 0.35]
    assert float(top_r[:, 0].mean()) > float(top_l[:, 0].mean()) + 0.04

    # Random messy per-corner (x, y) jitter produces distinct vertex coordinates across seeds
    m_jit1 = apply_curvature_sculpting(m_g, None, corner_jitter=0.45, rng=np.random.default_rng(11))
    m_jit2 = apply_curvature_sculpting(m_g, None, corner_jitter=0.45, rng=np.random.default_rng(22))
    assert not np.allclose(m_jit1.strokes[0].points, m_jit2.strokes[0].points, atol=1e-3)


def test_vectorize_real_line_crop_handles_parchment_rubric_and_microfilm():
    from rediscover.ocr.synthetic.stroke_engine import render_glyph_strokes, vectorize_real_line_crop

    if not STROKE_FONTS_DIR.exists():
        pytest.skip("data/synth_stroke_fonts not present")
    banks = load_open_stroke_banks(STROKE_FONTS_DIR)
    bank = next((b for b in banks if "EMSAllure" in b.source_path), banks[0])
    scr = VIRTUAL_SCRIBES["alchemist_notebook"]
    mask, _ = render_stroke_text_line("Mercurius et Sulphur", bank, scr, em_px=46, rng=np.random.default_rng(19))
    h, w = mask.shape[:2]
    pad = 12
    ink_f = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.float32)
    ink_f[pad : pad + h, pad : pad + w] = mask.astype(np.float32) / 255.0

    # 1. Realistic uneven parchment line + dark left border bar + top ruling line (both must be stripped!)
    rng = np.random.default_rng(2027)
    H, W = ink_f.shape
    grad = np.linspace(0.86, 1.0, W, dtype=np.float32)[None, :, None]
    parch = np.full((H, W, 3), (178.0, 198.0, 214.0), dtype=np.float32) * grad
    parch += rng.normal(0.0, 3.0, size=parch.shape).astype(np.float32)
    iron_gall = np.array([34.0, 42.0, 56.0], dtype=np.float32)
    scan_bgr = np.clip(parch * (1.0 - 0.85 * ink_f[:, :, None]) + iron_gall * 0.85 * ink_f[:, :, None], 0, 255).astype(np.uint8)
    scan_bgr[:, :3] = 28  # left shadow margin bar
    scan_bgr[2:4, 8 : W - 8] = 45  # top ruling line

    res = vectorize_real_line_crop(scan_bgr, text="Mercurius et Sulphur")
    assert res.glyph is not None and res.reason == "ok"
    assert res.stroke_count >= 6
    assert res.clarity_score >= 0.60

    # 2. Red vermilion rubricated line on warm parchment (Beer-Lambert multi-channel absorption!)
    vermilion_bgr = np.array([48.0, 54.0, 188.0], dtype=np.float32)
    rubric_bgr = np.clip(parch * (1.0 - 0.88 * ink_f[:, :, None]) + vermilion_bgr * 0.88 * ink_f[:, :, None], 0, 255).astype(np.uint8)
    res_rub = vectorize_real_line_crop(rubric_bgr, text="RUBRIC")
    assert res_rub.glyph is not None and res_rub.stroke_count >= 6

    # 3. Inverted negative microfilm scan (white ink on near-black background)
    neg_gray = np.clip(18.0 + 225.0 * ink_f, 0, 255).astype(np.uint8)
    res_neg = vectorize_real_line_crop(neg_gray, text="MICROFILM")
    assert res_neg.glyph is not None and res_neg.stroke_count >= 6

    # 4. Roundtrip re-stroking works cleanly
    re_mask = render_glyph_strokes(res.glyph, 48, scr, np.random.default_rng(7), perturb=True)
    assert re_mask.ndim == 2 and int(re_mask.max()) >= 150


def test_alchemical_core_weighted_anti_cannibalization_schedule():
    import random
    from collections import Counter

    from rediscover.ocr.synthetic.alchemical_symbols import (
        ALL_TARGET_SYMBOLS,
        CORE_ALCHEMICAL_SYMBOLS,
        SECONDARY_ALCHEMICAL_SYMBOLS,
        _generate_alchemical_line_text,
    )

    py_rng = random.Random(1604)
    counts: Counter[str] = Counter()
    # Simulate 600-line schedule at core_weight_share=0.80
    sec_sched = [s for s in SECONDARY_ALCHEMICAL_SYMBOLS for _ in range(5)]
    core_sched = [CORE_ALCHEMICAL_SYMBOLS[k % len(CORE_ALCHEMICAL_SYMBOLS)] for k in range(600 - len(sec_sched))]
    sched = sec_sched + core_sched
    py_rng.shuffle(sched)
    for sym in sched:
        txt, _ = _generate_alchemical_line_text(py_rng, forced_sym=sym, core_bias=0.80)
        for ch in txt:
            if ch in ALL_TARGET_SYMBOLS:
                counts[ch] += 1

    # Every target symbol has coverage (zero blind spots), while core symbols strongly outweigh rare lookalikes!
    assert all(counts[s] >= 2 for s in ALL_TARGET_SYMBOLS)
    core_total = sum(counts[s] for s in CORE_ALCHEMICAL_SYMBOLS)
    sec_total = sum(counts[s] for s in SECONDARY_ALCHEMICAL_SYMBOLS)
    assert core_total / max(1, core_total + sec_total) >= 0.72
    assert counts["🜄"] > counts["🜗"] * 2.0
    assert counts["🜂"] > counts["🜁"] * 2.0


def test_word_gap_and_thin_glyph_per_writer_dials():
    from rediscover.ocr.synthetic.stroke_engine import (
        SCRIPT_VIRTUAL_SCRIBES,
        ScribeIdentity,
        apply_scribe_anatomy,
        render_glyph_strokes,
        render_multiscript_stroke_line,
    )

    if not STROKE_FONTS_DIR.exists():
        pytest.skip("data/synth_stroke_fonts not present")
    banks = load_open_stroke_banks(STROKE_FONTS_DIR)
    bank = next((b for b in banks if "EMSAllure" in b.source_path), banks[0])
    base_scr = SCRIPT_VIRTUAL_SCRIBES["latin_chancery_16c"].copy(
        cursive_connect=False,
        spatial_drift=0.0,
        stroke_slip=0.0,
        overshoot=0.0,
        pen_lift_prob=0.0,
        ink_depletion=0.0,
    )

    # 1. Per-writer word_space_scale measurably compresses or expands line width across multi-word text
    txt = "in illis libris vini et olei"
    m_cramp, _ = render_stroke_text_line(
        txt, bank, base_scr.copy(identity=ScribeIdentity(habit_strength=0.0, word_space_scale=0.25)), em_px=38, rng=np.random.default_rng(7)
    )
    m_norm, _ = render_stroke_text_line(
        txt, bank, base_scr.copy(identity=ScribeIdentity(habit_strength=0.0, word_space_scale=1.0)), em_px=38, rng=np.random.default_rng(7)
    )
    m_wide, _ = render_stroke_text_line(
        txt, bank, base_scr.copy(identity=ScribeIdentity(habit_strength=0.0, word_space_scale=1.65)), em_px=38, rng=np.random.default_rng(7)
    )
    assert m_cramp.shape[1] < m_norm.shape[1] - 25
    assert m_wide.shape[1] > m_norm.shape[1] + 25

    # 2. Per-writer thin_glyph_scale + thin_glyph_faintness shortens & lightens 'l'/'i' without affecting 'm'
    g_l = bank.sample_glyph("l", np.random.default_rng(1))
    g_m = bank.sample_glyph("m", np.random.default_rng(1))
    assert g_l is not None and g_m is not None
    id_thin = ScribeIdentity(habit_strength=0.0, thin_glyph_scale=0.60, thin_glyph_faintness=0.55)
    g_l_thin = apply_scribe_anatomy(g_l, id_thin)
    g_m_thin = apply_scribe_anatomy(g_m, id_thin)
    h_l0 = float(g_l.strokes[0].points[:, 1].max() - g_l.strokes[0].points[:, 1].min())
    h_l1 = float(g_l_thin.strokes[0].points[:, 1].max() - g_l_thin.strokes[0].points[:, 1].min())
    assert h_l1 < h_l0 * 0.72, f"Expected thin glyph 'l' to shorten ({h_l1} vs {h_l0})"
    assert g_l_thin.strokes[0].role == "thin_faint"
    assert g_m_thin.strokes[0].role != "thin_faint"

    # Faint thin glyph renders with lower peak optical density than full-ink neutral
    scr_full = base_scr.copy(identity=ScribeIdentity(habit_strength=0.0))
    scr_faint = base_scr.copy(identity=id_thin)
    ml_full = render_glyph_strokes(g_l, 48, scr_full, np.random.default_rng(5), perturb=True)
    ml_faint = render_glyph_strokes(g_l, 48, scr_faint, np.random.default_rng(5), perturb=True)
    assert float(ml_faint.max()) < float(ml_full.max()) * 0.75

    # 3. Hebrew RTL multi-script line word-gap & yod/vav shortening/faintness smoke check
    heb_font = Path("data/fonts/wave12/david_libre.ttf")
    if heb_font.exists():
        h_scr = SCRIPT_VIRTUAL_SCRIBES["hebrew_genizah_kulmus"].copy(
            pen_lift_prob=0.0, ink_depletion=0.0, spatial_drift=0.0, stroke_slip=0.0
        )
        mh_c, _ = render_multiscript_stroke_line(
            "יוסי ויונתן כתבו סיפור ויומן",
            heb_font,
            h_scr.copy(identity=ScribeIdentity(habit_strength=0.0, word_space_scale=0.24, thin_glyph_scale=0.62, thin_glyph_faintness=0.52)),
            em_px=38,
            rng=np.random.default_rng(9),
            rtl=True,
        )
        mh_w, _ = render_multiscript_stroke_line(
            "יוסי ויונתן כתבו סיפור ויומן",
            heb_font,
            h_scr.copy(identity=ScribeIdentity(habit_strength=0.0, word_space_scale=1.60)),
            em_px=38,
            rng=np.random.default_rng(9),
            rtl=True,
        )
        assert mh_c.shape[1] < mh_w.shape[1] - 40



