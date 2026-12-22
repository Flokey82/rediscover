"""Unit and invariant tests for Phase 5.3d Synthetic Physical-Damage Generator."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from rediscover.ocr.layout import probe_contrast_uniformity, probe_ink_chromaticity
from rediscover.ocr.synthetic import (
    DOMAIN_PRESETS,
    compose_document,
    decompose_document,
    degrade_glyph_crop,
    degrade_line,
    degrade_page,
    detect_rtl,
    load_xml_annotation,
    trim_line_for_survival_mask,
    write_trimmed_xml,
)
from rediscover.ocr.synthetic.asset_bank import collect_eval_quarantine_stems, is_quarantined_path
from rediscover.ocr.synthetic.operators_geometry import apply_warp_and_shading, build_coupled_warp_field
from rediscover.ocr.synthetic.operators_ink import apply_ink_washout, apply_rubrication
from rediscover.ocr.synthetic.operators_structural import build_protected_text_mask


def _make_clean_manuscript(h: int = 360, w: int = 480) -> tuple[np.ndarray, list[np.ndarray]]:
    """Create a deterministic mock cream parchment folio with dark ink lines & known line polygons."""
    rng = np.random.default_rng(123)
    # Warm cream parchment with subtle paper grain
    base = np.full((h, w, 3), [196, 218, 232], dtype=np.float32)
    base += rng.normal(0.0, 2.5, size=(h, w, 3)).astype(np.float32)
    img = np.clip(base, 0, 255).astype(np.uint8)

    polys: list[np.ndarray] = []
    for i, y_base in enumerate(range(70, h - 45, 52)):
        cv2.putText(
            img,
            f"Manuscrit med. line {i + 1} recipes",
            (48, y_base),
            cv2.FONT_HERSHEY_COMPLEX,
            0.72,
            (32, 38, 46),
            2,
            cv2.LINE_AA,
        )
        poly = np.array(
            [[44, y_base - 24], [w - 44, y_base - 24], [w - 44, y_base + 10], [44, y_base + 10]],
            dtype=np.float32,
        )
        polys.append(poly)
    return img, polys


def _write_pagexml(path: Path, w: int, h: int, polys: list[np.ndarray]) -> Path:
    lines_xml = []
    for idx, p in enumerate(polys):
        pts = " ".join(f"{int(x)},{int(y)}" for x, y in p)
        y_b = int(p[2, 1] - 4)
        bpts = f"{int(p[0, 0])},{y_b} {int(p[1, 0])},{y_b}"
        lines_xml.append(
            f'<TextLine id="l{idx}">'
            f'<Coords points="{pts}"/>'
            f'<Baseline points="{bpts}"/>'
            f'<TextEquiv><Unicode>Line {idx + 1} text</Unicode></TextEquiv>'
            f"</TextLine>"
        )
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15">'
        f'<Page imageFilename="clean.jpg" imageWidth="{w}" imageHeight="{h}">'
        f'<TextRegion id="r0"><Coords points="20,20 {w-20},20 {w-20},{h-20} 20,{h-20}"/>'
        + "".join(lines_xml)
        + "</TextRegion></Page></PcGts>"
    )
    path.write_text(xml, encoding="utf-8")
    return path


def _write_altoxml(path: Path, w: int, h: int, polys: list[np.ndarray]) -> Path:
    lines_xml = []
    for idx, p in enumerate(polys):
        pts = " ".join(f"{int(x)} {int(y)}" for x, y in p)
        x0, y0 = int(p[:, 0].min()), int(p[:, 1].min())
        bw, bh = int(p[:, 0].max() - x0), int(p[:, 1].max() - y0)
        y_b = int(p[2, 1] - 4)
        bpts = f"{x0} {y_b} {x0 + bw} {y_b}"
        lines_xml.append(
            f'<TextLine ID="l{idx}" HPOS="{x0}" VPOS="{y0}" WIDTH="{bw}" HEIGHT="{bh}" BASELINE="{bpts}">'
            f'<Shape><Polygon POINTS="{pts}"/></Shape>'
            f'<String CONTENT="Line {idx + 1} text" HPOS="{x0}" VPOS="{y0}" WIDTH="{bw}" HEIGHT="{bh}"/>'
            f"</TextLine>"
        )
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">'
        "<Description><sourceImageInformation><fileName>clean.jpg</fileName></sourceImageInformation></Description>"
        f'<Layout><Page WIDTH="{w}" HEIGHT="{h}" PHYSICAL_IMG_NR="0" ID="p0">'
        f'<PrintSpace HPOS="0" VPOS="0" WIDTH="{w}" HEIGHT="{h}">'
        f'<TextBlock ID="tb0" HPOS="20" VPOS="20" WIDTH="{w-40}" HEIGHT="{h-40}">'
        + "".join(lines_xml)
        + "</TextBlock></PrintSpace></Page></Layout></alto>"
    )
    path.write_text(xml, encoding="utf-8")
    return path


def test_optical_decomposition_roundtrip_exact():
    img, _ = _make_clean_manuscript()
    layers = decompose_document(img)
    rebuilt = compose_document(layers)
    mse = float(np.mean((img.astype(np.float32) - rebuilt.astype(np.float32)) ** 2))
    psnr = 99.0 if mse < 1e-6 else 10.0 * np.log10((255.0 ** 2) / mse)
    assert psnr > 48.0, f"Expected near-exact optical roundtrip PSNR > 48 dB, got {psnr:.2f} dB"
    # Ink density must be strongly localized to strokes rather than background paper
    assert float(layers.ink_density.max()) > 0.5
    assert float(np.median(layers.ink_density)) < 0.05


def test_determinism_across_all_presets():
    img, _ = _make_clean_manuscript(260, 340)
    for preset_name in DOMAIN_PRESETS:
        r1 = degrade_page(img, preset=preset_name, tier=2, severity="medium", seed=777)
        r2 = degrade_page(img, preset=preset_name, tier=2, severity="medium", seed=777)
        assert np.array_equal(r1.image_bgr, r2.image_bgr), f"Non-deterministic image on {preset_name}"
        assert np.array_equal(r1.survival_mask, r2.survival_mask), f"Non-deterministic mask on {preset_name}"


def test_warp_field_invertibility_and_xml_alignment(tmp_path: Path):
    img, polys = _make_clean_manuscript(360, 480)
    rng = np.random.default_rng(99)
    wf, _ = build_coupled_warp_field(
        360,
        480,
        rng,
        enable_cockling=True,
        cockle_amp_px=(8.0, 10.0),
        enable_gutter=True,
        enable_folds=True,
        fold_mode="grid",
    )

    # Check forward <-> inverse roundtrip error on interior grid points
    yy, xx = np.mgrid[30:330:20, 30:450:20]
    src_pts = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)
    dst_pts = wf.map_points_forward(src_pts)
    # Look up inv_map at dst_pts
    ix = cv2.remap(
        wf.inv_map_x,
        dst_pts[:, 0:1].astype(np.float32),
        dst_pts[:, 1:2].astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
    ).ravel()
    iy = cv2.remap(
        wf.inv_map_y,
        dst_pts[:, 0:1].astype(np.float32),
        dst_pts[:, 1:2].astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
    ).ravel()
    err = np.hypot(ix - src_pts[:, 0], iy - src_pts[:, 1])
    assert float(np.sqrt(np.mean(err ** 2))) < 0.35

    # Verify PageXML and ALTO warping track moved ink centroids tightly
    for fmt, writer in (("page", _write_pagexml), ("alto", _write_altoxml)):
        in_xml = writer(tmp_path / f"in_{fmt}.xml", 480, 360, polys)
        out_xml = tmp_path / f"out_{fmt}.xml"
        ann = load_xml_annotation(in_xml)
        res = degrade_page(
            img,
            preset="latin_medieval",
            tier=1,
            severity="medium",
            seed=42,
            annotation=ann,
            out_xml_path=out_xml,
            out_image_filename=f"out_{fmt}.jpg",
        )
        assert out_xml.exists()
        reloaded = load_xml_annotation(out_xml)
        assert len(reloaded.lines) == len(polys)
        assert reloaded.width == res.image_bgr.shape[1]
        assert reloaded.height == res.image_bgr.shape[0]
        # Verify UTF-8 text survived verbatim
        assert reloaded.lines[0].text == "Line 1 text"


def test_rubrication_triggers_reddish_ink_chromaticity():
    img, polys = _make_clean_manuscript(360, 480)
    layers = decompose_document(img)
    rng = np.random.default_rng(7)
    # Rubricate all lines in vivid vermilion red
    layers, meta = apply_rubrication(
        layers,
        rng,
        line_polygons=polys,
        n_lines_range=(len(polys), len(polys)),
        pigment="vermilion_red",
        partial_line_prob=0.0,
        fade_factor=(0.95, 1.0),
    )
    out = compose_document(layers)
    chroma = probe_ink_chromaticity(out)
    assert meta["pigment"] == "vermilion_red"
    assert chroma["is_reddish_ink"] is True, f"Expected vermilion rubrication to trigger is_reddish_ink: {chroma}"
    assert chroma["blue_over_red"] >= 1.5


def test_tier2_htr_zero_hallucination_guardrail(tmp_path: Path):
    """In mode='htr', Tier-2 tears and wormholes must NEVER erase pixels inside GT text polygons."""
    img, polys = _make_clean_manuscript(360, 480)
    in_xml = _write_pagexml(tmp_path / "in.xml", 480, 360, polys)
    ann = load_xml_annotation(in_xml)

    for seed in range(10, 18):
        res = degrade_page(
            img,
            preset="genizah_fragment",
            tier=2,
            severity="severe",
            mode="htr",
            seed=seed,
            annotation=ann,
        )
        h, w = res.image_bgr.shape[:2]
        # Exact text polygons (un-dilated) MUST have 0 erased pixels
        text_mask = build_protected_text_mask(h, w, res.warped_line_polygons, margin_px=0)
        erased_on_text = int(((res.survival_mask == 0) & (text_mask > 0)).sum())
        assert erased_on_text == 0, f"Seed {seed}: erased {erased_on_text} pixels inside GT text line!"


def test_partial_glyph_and_line_apis():
    img, _ = _make_clean_manuscript(160, 260)
    line_out, lmeta = degrade_line(img[:80, :], preset="arabic_codex_doc", severity="medium", seed=5)
    assert line_out.shape == (80, 260, 3)
    assert lmeta["tier"] == 1

    # Partial glyph mode allows genuine physical tear/hole erasure with exact survival mask
    any_erased = False
    for s in range(1, 8):
        g_out, smask, gmeta = degrade_glyph_crop(img, preset="genizah_fragment", severity="severe", seed=s)
        assert g_out.shape == img.shape
        assert smask.shape == img.shape[:2]
        assert gmeta["mode"] == "partial_glyph"
        if float((smask == 0).mean()) > 0.005:
            any_erased = True
            break
    assert any_erased, "Expected partial_glyph mode to generate real torn/hole lacunae in survival_mask"


def test_contrast_shift_and_eval_quarantine():
    img, _ = _make_clean_manuscript(360, 480)
    before = probe_contrast_uniformity(img)
    res = degrade_page(img, preset="genizah_fragment", tier=1, severity="severe", seed=101, allow_archival_mat=False)
    after = probe_contrast_uniformity(res.image_bgr)
    assert after["global_contrast"] < before["global_contrast"] or after["contrast_cv"] > before["contrast_cv"]

    # Check quarantine against actual repo eval directory if present
    eval_dir = Path("data/eval")
    if eval_dir.exists():
        q = collect_eval_quarantine_stems(eval_dir)
        assert len(q) > 20
        assert is_quarantined_path("data/ft_genizah_v3/imgs/pgp_12774.jpg", q)
        assert not is_quarantined_path("data/ft_genizah_v3/imgs/nonexistent_train_only_999999.jpg", q)


def test_half_page_and_blotch_ink_washout():
    img, _ = _make_clean_manuscript(360, 480)
    for wmode in ("half_page", "blotches"):
        layers = decompose_document(img)
        orig_ink = layers.ink_density.mean(axis=2).copy()
        stroke_mask = orig_ink > 0.35
        rng = np.random.default_rng(42)
        layers, meta = apply_ink_washout(
            layers,
            rng,
            local_min_retention=0.20,
            local_strength=0.90,
            washout_mode=wmode,
        )
        assert meta["washout_mode"] == wmode
        new_ink = layers.ink_density.mean(axis=2)
        ratio = new_ink[stroke_mask] / np.maximum(orig_ink[stroke_mask], 1e-4)
        # Must simultaneously have strongly faded strokes (<0.48) AND crisp preserved strokes (>0.75)
        assert float(np.percentile(ratio, 10)) < 0.48, f"{wmode}: expected faded region <0.48, got {np.percentile(ratio, 10):.3f}"
        assert float(np.percentile(ratio, 90)) > 0.75, f"{wmode}: expected crisp region >0.75, got {np.percentile(ratio, 90):.3f}"


def _make_synthetic_word_strip(
    words_visual_ltr: list[str],
    h: int = 80,
    w: int = 420,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp float32 ink_alpha map with evenly spaced ink blocks matching visual LTR words."""
    ink = np.zeros((h, w), dtype=np.float32)
    margin = 30
    total_w = w - 2 * margin
    # Draw crisp non-zero glyph strokes for every non-space character in visual order
    vis_str = " ".join(words_visual_ltr)
    n = len(vis_str)
    step = total_w / float(n)
    for i, ch in enumerate(vis_str):
        if ch == " ":
            continue
        x0 = int(round(margin + i * step + 2))
        x1 = max(x0 + 3, int(round(margin + (i + 1) * step - 2)))
        ink[22:58, x0:x1] = 0.90
    poly = np.array([[margin - 8, 16], [w - margin + 8, 16], [w - margin + 8, 64], [margin - 8, 64]], dtype=np.float32)
    base = np.array([[margin - 8, 56], [w - margin + 8, 56]], dtype=np.float32)
    return ink, poly, base


def test_htr_trim_ltr_edge_tears_and_wormhole_split():
    text = "ALPHA BETA GAMMA"
    ink, poly, base = _make_synthetic_word_strip(["ALPHA", "BETA", "GAMMA"])

    # 1. Left edge tear removing "ALPHA"
    surv_left = np.full(ink.shape, 255, dtype=np.uint8)
    surv_left[:, :150] = 0
    aud_l = trim_line_for_survival_mask("l0", text, poly, base, ink, surv_left, keep_partial_threshold=0.45)
    assert len(aud_l.segments) == 1
    assert aud_l.segments[0].text == "BETA GAMMA"
    assert float(aud_l.segments[0].polygon[:, 0].min()) >= 140.0

    # 2. Right edge tear removing "GAMMA"
    surv_right = np.full(ink.shape, 255, dtype=np.uint8)
    surv_right[:, 270:] = 0
    aud_r = trim_line_for_survival_mask("l0", text, poly, base, ink, surv_right, keep_partial_threshold=0.45)
    assert len(aud_r.segments) == 1
    assert aud_r.segments[0].text == "ALPHA BETA"
    assert float(aud_r.segments[0].polygon[:, 0].max()) <= 280.0

    # 3. Interior wormhole punching out "BETA" -> must split cleanly into 2 lines ["ALPHA", "GAMMA"]!
    surv_mid = np.full(ink.shape, 255, dtype=np.uint8)
    surv_mid[:, 155:265] = 0
    aud_m = trim_line_for_survival_mask("l0", text, poly, base, ink, surv_mid, keep_partial_threshold=0.45)
    assert len(aud_m.segments) == 2
    assert [s.text for s in aud_m.segments] == ["ALPHA", "GAMMA"]
    assert aud_m.n_chars_dropped >= 4


def test_htr_trim_rtl_hebrew_edge_tears_and_wormhole_split(tmp_path: Path):
    # Logical RTL text: word0="שלום" (visual RIGHT), word1="עולם" (MIDDLE), word2="רחמתה" (visual LEFT)
    text = "שלום עולם רחמתה"
    assert detect_rtl(text) is True
    # Visual left-to-right order of words is ["רחמתה", "עולם", "שלום"]
    ink, poly, base = _make_synthetic_word_strip(["רחמתה", "עולם", "שלום"])

    # 1. Tear off visual RIGHT (RTL start -> drops "שלום", keeps "עולם רחמתה")
    surv_r = np.full(ink.shape, 255, dtype=np.uint8)
    surv_r[:, 290:] = 0
    aud_r = trim_line_for_survival_mask("rtl0", text, poly, base, ink, surv_r, keep_partial_threshold=0.45)
    assert len(aud_r.segments) == 1
    assert aud_r.segments[0].text == "עולם רחמתה", f"Got `{aud_r.segments[0].text}`"

    # 2. Tear off visual LEFT (RTL end -> drops "רחמתה", keeps "שלום עולם")
    surv_l = np.full(ink.shape, 255, dtype=np.uint8)
    surv_l[:, :155] = 0
    aud_l = trim_line_for_survival_mask("rtl0", text, poly, base, ink, surv_l, keep_partial_threshold=0.45)
    assert len(aud_l.segments) == 1
    assert aud_l.segments[0].text == "שלום עולם", f"Got `{aud_l.segments[0].text}`"

    # 3. Interior wormhole through "עולם" -> splits into 2 RTL segments in logical order ["שלום", "רחמתה"]
    surv_m = np.full(ink.shape, 255, dtype=np.uint8)
    surv_m[:, 165:270] = 0
    aud_m = trim_line_for_survival_mask("rtl0", text, poly, base, ink, surv_m, keep_partial_threshold=0.45)
    assert len(aud_m.segments) == 2
    assert [s.text for s in aud_m.segments] == ["שלום", "רחמתה"], f"Got {[s.text for s in aud_m.segments]}"

    # 4. Verify write_trimmed_xml writes both split segments into valid ALTO v4 & PageXML
    for fmt, writer in (("page", _write_pagexml), ("alto", _write_altoxml)):
        in_x = writer(tmp_path / f"rtl_in_{fmt}.xml", 420, 80, [poly])
        out_x = tmp_path / f"rtl_out_{fmt}.xml"
        ann = load_xml_annotation(in_x)
        write_trimmed_xml(
            ann,
            out_x,
            out_image_filename="rtl.jpg",
            new_width=420,
            new_height=80,
            line_audits=[aud_m],
        )
        reloaded = load_xml_annotation(out_x)
        assert len(reloaded.lines) == 2
        assert [ln.text for ln in reloaded.lines] == ["שלום", "רחמתה"]


def test_htr_trim_tilted_line_and_partial_glyph_threshold():
    # Rotate an LTR line by 16 degrees and erase the top 35% of one letter (65% survives -> kept as partial)
    # while erasing 80% of the leftmost word (20% survives -> dropped!).
    ink, poly, base = _make_synthetic_word_strip(["ALPHA", "BETA", "GAMMA"], h=160, w=480)
    # Shift vertical ink to center
    ink_c = np.zeros((160, 480), dtype=np.float32)
    ink_c[40:120, :] = ink[:80, :]
    poly_c = poly + np.array([0.0, 40.0], dtype=np.float32)
    base_c = base + np.array([0.0, 40.0], dtype=np.float32)

    m = cv2.getRotationMatrix2D((240.0, 80.0), 16.0, 1.0).astype(np.float32)
    ink_rot = cv2.warpAffine(ink_c, m, (480, 160), flags=cv2.INTER_LINEAR)
    poly_rot = (np.hstack([poly_c, np.ones((len(poly_c), 1), np.float32)]) @ m.T).astype(np.float32)
    base_rot = (np.hstack([base_c, np.ones((len(base_c), 1), np.float32)]) @ m.T).astype(np.float32)

    # Create tear erasing left word in rotated coordinates + small top nick on middle word
    surv = np.full((160, 480), 255, dtype=np.uint8)
    surv_unrot = np.full((160, 480), 255, dtype=np.uint8)
    surv_unrot[:, :165] = 0  # erases "ALPHA"
    surv_unrot[:72, 175:260] = 0  # clips top ~30% of "BETA" (leaving ~70% surviving ink!)
    surv = (cv2.warpAffine(surv_unrot, m, (480, 160), flags=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255

    aud = trim_line_for_survival_mask("tilt0", "ALPHA BETA GAMMA", poly_rot, base_rot, ink_rot, surv, keep_partial_threshold=0.45)
    assert len(aud.segments) == 1
    assert aud.segments[0].text == "BETA GAMMA"
    assert aud.segments[0].has_partial_glyph is True
    assert aud.n_partials_kept >= 2


def test_end_to_end_htr_trim_pipeline(tmp_path: Path):
    img, polys = _make_clean_manuscript(360, 480)
    in_xml = _write_altoxml(tmp_path / "in.xml", 480, 360, polys)
    out_xml = tmp_path / "out_trim.xml"
    ann = load_xml_annotation(in_xml)

    res = degrade_page(
        img,
        preset="genizah_fragment",
        tier=2,
        severity="severe",
        mode="htr_trim",
        keep_partial_threshold=0.45,
        seed=42,
        annotation=ann,
        out_xml_path=out_xml,
        out_image_filename="out_trim.jpg",
    )
    assert out_xml.exists()
    assert "htr_trim" in res.meta
    reloaded = load_xml_annotation(out_xml)
    assert len(reloaded.lines) == res.meta["htr_trim"]["lines_after"]
    for ln in reloaded.lines:
        assert len(ln.text.replace(" ", "")) >= 2



# ---------------------------------------------------------------------------
# Phase 5.3e: realistic tear morphology, zone-aware trimming, glyph masks
# ---------------------------------------------------------------------------
import subprocess  # noqa: E402
import sys  # noqa: E402

from rediscover.ocr.synthetic.glyph_masks import GLYPH_MASK_FAMILIES, sample_glyph_tear_mask  # noqa: E402
from rediscover.ocr.synthetic.noise import tear_path  # noqa: E402
from rediscover.ocr.synthetic.operators_tears import (  # noqa: E402
    FAMILY_FNS,
    apply_structural_tears,
    build_tear_lines,
)
from rediscover.ocr.synthetic.presets import (  # noqa: E402
    ALL_TEAR_FAMILIES,
    TEXT_AWARE_TEAR_FAMILIES,
    TearProfile,
)


def _make_block_page(
    lines: list[str],
    *,
    h: int = 420,
    w: int = 560,
    rtl: bool = False,
    leaf_margin: int = 24,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Page of block 'glyphs' (thin ascender stem + wide x-height core) on a cream leaf over a dark mat.

    Returns `(bgr, ink_alpha, polygons, baselines, doc_mask)`.
    """
    ink = np.zeros((h, w), dtype=np.float32)
    polys: list[np.ndarray] = []
    bases: list[np.ndarray] = []
    x_l, x_r = leaf_margin + 30, w - leaf_margin - 30
    pitch = 50
    for li, text in enumerate(lines):
        y_base = leaf_margin + 60 + li * pitch
        vis = text[::-1] if rtl else text
        step = (x_r - x_l) / float(len(vis))
        for i, ch in enumerate(vis):
            if ch == " ":
                continue
            x0 = int(round(x_l + i * step + 1))
            x1 = max(x0 + 4, int(round(x_l + (i + 1) * step - 1)))
            ink[y_base - 14 : y_base, x0:x1] = 0.9  # x-height core
            ink[y_base - 30 : y_base - 14, x0 : x0 + 2] = 0.9  # thin ascender stem
        polys.append(np.array([[x_l - 6, y_base - 34], [x_r + 6, y_base - 34], [x_r + 6, y_base + 8], [x_l - 6, y_base + 8]], np.float32))
        bases.append(np.array([[x_l - 6, y_base], [x_r + 6, y_base]], np.float32))
    doc = np.zeros((h, w), dtype=np.uint8)
    doc[leaf_margin : h - leaf_margin, leaf_margin : w - leaf_margin] = 255
    paper = np.array([196, 218, 232], np.float32)
    bgr = np.full((h, w, 3), 30, np.float32)
    bgr[doc > 0] = paper
    bgr = bgr * (1.0 - 0.85 * ink[:, :, None])
    return np.clip(bgr, 0, 255).astype(np.uint8), ink, polys, bases, doc


_LTR_LINES = ["alpha beta gamma delta", "epsilon zeta eta theta", "iota kappa lambda mu", "nu xi omicron pi rho", "sigma tau upsilon phi", "chi psi omega finis"]
_RTL_LINES = ["שלום עולם רחמתה אלה", "בראשית ברא אלהים את", "השמים ואת הארץ והארץ", "היתה תהו ובהו וחשך", "על פני תהום ורוח", "אלהים מרחפת על פני"]


def _crease_for(h: int, w: int) -> np.ndarray:
    yy = np.arange(h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
    return np.exp(-(((yy - h * 0.52) / 2.5) ** 2)).astype(np.float32) * 0.55


def test_tear_path_pinned_and_knife_straight():
    rng = np.random.default_rng(3)
    p = tear_path((0.0, 0.0), (400.0, 0.0), rng)
    assert np.allclose(p[0], [0.0, 0.0], atol=1e-3) and np.allclose(p[-1], [400.0, 0.0], atol=1e-3)
    assert float(np.abs(p[:, 1]).max()) > 1.0  # actually jagged
    k = tear_path((0.0, 0.0), (400.0, 0.0), np.random.default_rng(3), straightness=1.0)
    assert float(np.abs(k[:, 1]).max()) < 1e-3


@pytest.mark.parametrize("fam", sorted(ALL_TEAR_FAMILIES))
def test_every_tear_family_deterministic_and_inside_leaf(fam: str):
    bgr, ink, polys, bases, doc = _make_block_page(_LTR_LINES)
    lines = build_tear_lines(polys, bases, _LTR_LINES, ink)
    mat = np.full_like(bgr, 20)

    def _run(seed: int):
        return apply_structural_tears(
            bgr, np.random.default_rng(seed), mat_bgr=mat, doc_mask=doc, mode="htr_trim",
            lines=lines, crease=_crease_for(*doc.shape), families=[fam], profile=TearProfile(events_range=(1, 1)),
        )

    o1, s1, r1, m1 = _run(11)
    o2, s2, r2, m2 = _run(11)
    assert np.array_equal(o1, o2) and np.array_equal(s1, s2) and np.array_equal(r1, r2)
    assert not bool(np.any((s1 == 0) & (doc == 0))), f"{fam}: erased pixels outside the leaf"
    fired = [e["family"] for e in m1["tear_events"]]
    assert fired == [fam], f"{fam}: expected exactly one event, got {fired} (rejected={m1['families_rejected']})"
    if fam == "sewn_repair":
        assert int((s1 == 0).sum()) == 0 and not np.array_equal(o1, bgr)
    else:
        assert int((s1 == 0).sum()) > 0, f"{fam}: no substrate removed"


def test_htr_guard_and_no_text_shaped_notches():
    bgr, ink, polys, bases, doc = _make_block_page(_LTR_LINES)
    h, w = doc.shape
    prot = build_protected_text_mask(h, w, polys, margin_px=6)
    exact = build_protected_text_mask(h, w, polys, margin_px=0)
    mat = np.full_like(bgr, 20)
    allowed = [f for f in ALL_TEAR_FAMILIES if f not in TEXT_AWARE_TEAR_FAMILIES]
    for seed in range(8):
        out, surv, ret, meta = apply_structural_tears(
            bgr, np.random.default_rng(seed), mat_bgr=mat, doc_mask=doc, protected_mask=prot, mode="htr",
            lines=build_tear_lines(polys, bases, _LTR_LINES, ink), crease=_crease_for(h, w),
            families=list(ALL_TEAR_FAMILIES), profile=TearProfile(events_range=(4, 4)),
        )
        assert int(((surv == 0) & (exact > 0)).sum()) == 0
        assert all(e["family"] in allowed + ["string_holes"] for e in meta["tear_events"])
        assert float(ret[exact > 0].min()) >= 0.999

    # Shrink-to-fit (never subtraction): corner / diagonal losses near a dense text block must stay
    # solid shapes. Carving the text mask out of them would leave deep comb-like concavities.
    def _min_solidity(cut: np.ndarray) -> float:
        n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(cut.astype(np.uint8), connectivity=8)
        vals = []
        for i in range(1, n_lab):
            if stats[i, cv2.CC_STAT_AREA] < 300:
                continue
            cnts, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            hull_area = float(cv2.contourArea(cv2.convexHull(cnts[0])))
            vals.append(float(stats[i, cv2.CC_STAT_AREA]) / max(1.0, hull_area))
        return min(vals) if vals else 1.0

    n_checked = 0
    for fam, thr in (("diagonal", 0.80),):
        for seed in range(16):
            _, surv, _, meta = apply_structural_tears(
                bgr, np.random.default_rng(100 + seed), mat_bgr=mat, doc_mask=doc, protected_mask=prot, mode="htr",
                families=[fam], profile=TearProfile(events_range=(1, 1)),
            )
            if int((surv == 0).sum()) >= 300:
                sol = _min_solidity(surv == 0)
                assert sol > thr, f"{fam} seed {seed}: solidity {sol:.2f} (text-shaped notches?)"
                n_checked += 1
            else:
                # A tear that cannot fit without touching text is rejected outright, never carved
                assert fam in meta["families_rejected"] or int((surv == 0).sum()) == 0 or meta["tear_events"]
                n_checked += 1
    assert n_checked == 16

    # Discriminative check: the legacy "subtract the text mask" approach yields comb-like shapes
    worse = 0
    for seed in range(12):
        _, surv_raw, _, _ = apply_structural_tears(
            bgr, np.random.default_rng(200 + seed), mat_bgr=mat, doc_mask=doc, mode="htr_trim",
            families=["diagonal"], profile=TearProfile(events_range=(1, 1)),
        )
        carved = (surv_raw == 0) & (prot == 0)
        if int(((surv_raw == 0) & (prot > 0)).sum()) > 500 and int(carved.sum()) >= 300:
            worse += int(_min_solidity(carved) <= 0.80)
    assert worse >= 1


def test_zone_aware_trimming_core_vs_ascender():
    text = "ALPHA BETA GAMMA"
    bgr, ink, polys, bases, doc = _make_block_page([text], h=160, w=480)
    poly, base = polys[0], bases[0]
    y_base = int(base[0, 1])

    # (a) Only ascender stems shaved off -> every glyph kept, segment flagged as top-clipped
    surv_a = np.full(ink.shape, 255, np.uint8)
    surv_a[: y_base - 22, :] = 0
    aud_a = trim_line_for_survival_mask("l0", text, poly, base, ink, surv_a)
    assert [s.text for s in aud_a.segments] == [text]
    assert aud_a.segments[0].clip_zone == "top"

    # (b) Crack band removing ~65% of the x-height core but keeping the ascenders (total ink ~0.41):
    #     legacy ink rule keeps the (now illegible) glyphs, zone-aware rule drops them.
    surv_b = np.full(ink.shape, 255, np.uint8)
    surv_b[y_base - 14 : y_base - 5, :] = 0
    aud_ink = trim_line_for_survival_mask("l0", text, poly, base, ink, surv_b, zone_policy="ink", keep_partial_threshold=0.30)
    aud_core = trim_line_for_survival_mask("l0", text, poly, base, ink, surv_b, zone_policy="core", keep_partial_threshold=0.30)
    assert "".join(s.text for s in aud_ink.segments).replace(" ", "") == text.replace(" ", "")
    assert aud_core.segments == []

    # (c) ink_retention (peeled two-ply band / charring) counts as loss too
    ret = np.ones(ink.shape, np.float32)
    ret[:, :160] = 0.0
    aud_r = trim_line_for_survival_mask("l0", text, poly, base, ink, np.full(ink.shape, 255, np.uint8), ink_retention=ret)
    assert aud_r.was_modified and aud_r.segments and "ALPHA" not in aud_r.segments[0].text


def test_line_start_end_rtl_logical_side_and_shaves():
    bgr, ink, polys, bases, doc = _make_block_page(_RTL_LINES, rtl=True)
    lines = build_tear_lines(polys, bases, _RTL_LINES, ink)
    assert all(ln.zones.rtl for ln in lines)
    mat = np.full_like(bgr, 20)
    seen = set()
    for seed in range(12):
        out, surv, ret, meta = apply_structural_tears(
            bgr, np.random.default_rng(seed), mat_bgr=mat, doc_mask=doc, mode="htr_trim", lines=lines,
            families=["line_start_end"], profile=TearProfile(events_range=(1, 1)),
        )
        ev = meta["tear_events"][0]
        assert ev["visual_side"] == ("right" if ev["logical"] == "start" else "left")
        seen.add(ev["logical"])
        for txt, poly, base in zip(_RTL_LINES, polys, bases):
            aud = trim_line_for_survival_mask("x", txt, poly, base, ink, surv, ink_retention=ret)
            if aud.was_modified and len(aud.segments) == 1:
                kept = aud.segments[0].text
                # logical start torn -> surviving text is a suffix (logical end survives), and vice versa
                if ev["logical"] == "start":
                    assert txt.endswith(kept), (txt, kept)
                else:
                    assert txt.startswith(kept), (txt, kept)
    assert seen == {"start", "end"}

    # shave_top on LTR page removes glyph tops of the first line (or lines above it)
    bgr2, ink2, polys2, bases2, doc2 = _make_block_page(_LTR_LINES)
    lines2 = build_tear_lines(polys2, bases2, _LTR_LINES, ink2)
    out, surv, ret, meta = apply_structural_tears(
        bgr2, np.random.default_rng(4), mat_bgr=np.full_like(bgr2, 20), doc_mask=doc2, mode="htr_trim", lines=lines2,
        families=["shave_top"], profile=TearProfile(events_range=(1, 1)),
    )
    ev = meta["tear_events"][0]
    li = ev["line_idx"]
    y_top_line = float(polys2[li][:, 1].min())
    ys = np.where(surv == 0)[0]
    assert ys.size > 0 and float(ys.min()) <= float(doc2.nonzero()[0].min()) + 1
    assert float(np.median(ys)) < y_top_line + 40


def test_vertical_split_and_diagonal_cut_lines():
    bgr, ink, polys, bases, doc = _make_block_page(_LTR_LINES)
    lines = build_tear_lines(polys, bases, _LTR_LINES, ink)
    mat = np.full_like(bgr, 20)
    split_seen = False
    stair_seen = False
    for seed in range(30):
        for fam in ("vertical_split", "diagonal"):
            out, surv, ret, meta = apply_structural_tears(
                bgr, np.random.default_rng(seed), mat_bgr=mat, doc_mask=doc, mode="htr_trim", lines=lines,
                families=[fam], profile=TearProfile(events_range=(1, 1)),
            )
            auds = [trim_line_for_survival_mask("x", t, p, b, ink, surv, ink_retention=ret) for t, p, b in zip(_LTR_LINES, polys, bases)]
            if fam == "vertical_split" and any(len(a.segments) >= 2 for a in auds):
                split_seen = True
            if fam == "diagonal":
                kept = [a.n_chars_kept for a in auds if a.was_modified]
                if len(set(kept)) >= 3:
                    stair_seen = True  # progressive (staircase) losses across lines
    assert split_seen, "vertical_split never split a line into two segments"
    assert stair_seen, "diagonal never produced progressive per-line losses"


def test_partial_glyph_mode_uses_glyph_scale_tears():
    rng = np.random.default_rng(0)
    g = np.full((48, 48, 3), 215, np.uint8)
    cv2.putText(g, "R", (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (30, 30, 30), 3, cv2.LINE_AA)
    fracs = []
    for s in range(20):
        _, smask, meta = degrade_glyph_crop(g, preset="genizah_fragment", severity="medium", seed=int(rng.integers(0, 10_000)))
        fracs.append(float((smask == 0).mean()))
    assert float(np.median(fracs)) >= 0.15, f"glyph tears too small: median erased {np.median(fracs):.3f}"
    assert max(fracs) < 0.95


def test_glyph_masks_families_and_semantics():
    rng = np.random.default_rng(1)
    for fam in GLYPH_MASK_FAMILIES:
        for _ in range(25):
            m, att, meta = sample_glyph_tear_mask(rng, 32, family=fam)
            assert m.shape == (32, 32) and m.dtype == np.float32 and att.shape == (32, 32)
            assert set(np.unique(m)).issubset({0.0, 1.0})
            if fam == "full":
                assert float(m.min()) == 1.0
                continue
            assert float(m[:2].max()) == 0.0 and float(m[:, -2:].max()) == 0.0  # 2px border semantics
            assert 0.25 <= meta["survival"] < 0.995
            assert float(att.min()) >= 0.35 and float(att[m == 0].min()) == 1.0
    a = sample_glyph_tear_mask(np.random.default_rng(9), 32)
    b = sample_glyph_tear_mask(np.random.default_rng(9), 32)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    reached = {sample_glyph_tear_mask(rng, 32)[2]["family"] for _ in range(600)}
    assert reached == set(GLYPH_MASK_FAMILIES)


def test_glyph_masks_module_is_numpy_only():
    """The WSL trainer loads glyph_masks.py by path inside the Kraken venv: no cv2 / rediscover imports."""
    path = Path(__file__).resolve().parents[1] / "src" / "rediscover" / "ocr" / "synthetic" / "glyph_masks.py"
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('gm', r'{path}')\n"
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        "import numpy as np\n"
        "m, a, meta = mod.sample_glyph_tear_mask(np.random.default_rng(0), 32)\n"
        "bad = [k for k in sys.modules if k == 'cv2' or k.startswith('rediscover') or k.startswith('torch')]\n"
        "assert not bad, bad\n"
        "print('ok')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0 and "ok" in res.stdout, res.stderr


def test_family_registry_complete():
    assert set(FAMILY_FNS) == set(ALL_TEAR_FAMILIES)
    for pr in DOMAIN_PRESETS.values():
        assert set(pr.tear_profile.weight_map()).issubset(set(ALL_TEAR_FAMILIES)), pr.name


from rediscover.ocr.synthetic.operators_strike import (  # noqa: E402
    LIGHT_STRIKE_STYLES,
    STRIKE_STYLES,
    apply_strikethroughs,
)


@pytest.mark.parametrize("style", STRIKE_STYLES)
def test_strikethrough_all_styles_deterministic_and_visible(style: str):
    bgr, ink, polys, bases, _ = _make_block_page(_LTR_LINES)
    lines = build_tear_lines(polys, bases, _LTR_LINES, ink)
    o1, r1, m1 = apply_strikethroughs(bgr, np.random.default_rng(17), lines=lines, mode="htr_trim", styles=[style], n_range=(1, 1))
    o2, r2, m2 = apply_strikethroughs(bgr, np.random.default_rng(17), lines=lines, mode="htr_trim", styles=[style], n_range=(1, 1))
    assert np.array_equal(o1, o2) and np.array_equal(r1, r2)
    assert len(m1["events"]) == 1 and m1["events"][0]["style"] == style
    assert float(r1.min()) < 0.70, f"{style}: stroke did not reduce optical retention"
    assert not np.array_equal(o1, bgr)


def test_strikethrough_htr_light_only_and_trim_policy():
    bgr, ink, polys, bases, _ = _make_block_page(_LTR_LINES)
    lines = build_tear_lines(polys, bases, _LTR_LINES, ink)
    # In margin-safe `mode="htr"`, only light strike styles are allowed even if heavy ones are requested
    for seed in range(6):
        _, _, m = apply_strikethroughs(bgr, np.random.default_rng(seed), lines=lines, mode="htr", n_range=(1, 2))
        assert all(ev["style"] in LIGHT_STRIKE_STYLES for ev in m["events"])

    # In `htr_trim`, a thin single strike keeps most/all characters; a heavy scribble drops occluded chars
    o_s, r_s, m_s = apply_strikethroughs(bgr, np.random.default_rng(3), lines=lines, mode="htr_trim", styles=["single"], n_range=(1, 1))
    li_s = m_s["events"][0]["line_idx"]
    aud_s = trim_line_for_survival_mask("s", _LTR_LINES[li_s], polys[li_s], bases[li_s], ink, np.full(ink.shape, 255, np.uint8), ink_retention=r_s)
    assert aud_s.n_chars_kept >= aud_s.n_chars_orig - 2

    dropped_scribble = False
    for seed in range(8):
        _, r_c, m_c = apply_strikethroughs(bgr, np.random.default_rng(seed), lines=lines, mode="htr_trim", styles=["scribble"], n_range=(1, 1))
        li_c = m_c["events"][0]["line_idx"]
        aud_c = trim_line_for_survival_mask("c", _LTR_LINES[li_c], polys[li_c], bases[li_c], ink, np.full(ink.shape, 255, np.uint8), ink_retention=r_c)
        if aud_c.n_chars_dropped >= 2:
            dropped_scribble = True
            break
    assert dropped_scribble, "Expected dense scribble cancellation to trigger GT character dropping in htr_trim"


def test_ply_peel_stepped_margin_and_surface_peel():
    bgr, ink, polys, bases, doc = _make_block_page(_LTR_LINES)
    lines = build_tear_lines(polys, bases, _LTR_LINES, ink)
    mat = np.full_like(bgr, 25)
    variants = set()
    for seed in range(25):
        out, surv, ret, meta = apply_structural_tears(
            bgr, np.random.default_rng(seed), mat_bgr=mat, doc_mask=doc, mode="htr_trim",
            lines=lines, families=["ply_peel"], profile=TearProfile(events_range=(1, 1)),
        )
        evs = meta["tear_events"]
        if not evs:
            continue
        v = evs[0]["variant"]
        variants.add(v)
        # Key invariant of ply_peel: blank lower layer survives (surv == 255) while ink is stripped (ret < 0.3)
        peel_zone = (surv > 0) & (ret < 0.30) & (doc > 0)
        assert int(peel_zone.sum()) > 50, f"seed {seed} ({v}): expected visible blank lower-ply margin"
        if v == "stepped_tear":
            assert int((surv == 0).sum()) > 20, "stepped_tear must also have a physical hole outside the peel margin"
        else:
            assert int((surv == 0).sum()) == 0, "surface_peel must leave lower ply intact (no hole)"
    assert variants == {"stepped_tear", "surface_peel"}


def test_curriculum_budget_and_build_set_cli(tmp_path: Path):
    # 1. Exact `num_defects` control
    img, polys = _make_clean_manuscript(320, 440)
    in_dir = tmp_path / "clean"
    in_dir.mkdir()
    for i in range(6):
        cv2.imwrite(str(in_dir / f"doc_{i:02d}.jpg"), img)
        xp = _write_pagexml(in_dir / f"doc_{i:02d}.xml", 440, 320, polys)
        xp.write_text(xp.read_text(encoding="utf-8").replace("clean.jpg", f"doc_{i:02d}.jpg"), encoding="utf-8")

    r1 = degrade_page(img, preset="genizah_fragment", tier=2, mode="htr_trim", damage_budget="curriculum", num_defects=1, seed=10)
    r4 = degrade_page(img, preset="genizah_fragment", tier=2, mode="htr_trim", damage_budget="curriculum", num_defects=4, seed=10)
    assert len(r1.meta["active_buckets"]) == 1
    assert len(r4.meta["active_buckets"]) == 4

    # 2. End-to-end `build-set` subcommand with curriculum mix
    out_dir = tmp_path / "synth_set"
    script = Path(__file__).resolve().parents[1] / "scripts" / "generate_synthetic_damage.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "build-set",
            "--input-dir", str(in_dir),
            "--output-dir", str(out_dir),
            "--preset", "genizah_fragment",
            "--count", "10",
            "--mix", "1:0.40,2:0.30,3:0.20,4:0.10",
            "--tier2-frac", "0.60",
            "--seed", "42",
            "--qc-sheet", "4",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    import json

    summary = json.loads((out_dir / "training_mix_summary.json").read_text(encoding="utf-8"))
    assert summary["clean_pages"] == 6
    assert summary["synthetic_pages"] >= 8
    hist = {int(k): v for k, v in summary["defect_count_histogram"].items()}
    assert hist.get(1, 0) + hist.get(2, 0) >= 6  # majority 1-2 defects
    assert hist.get(3, 0) + hist.get(4, 0) >= 2  # thinning multi-defect tail
    assert (out_dir / "combined_train_xmls_wsl.txt").exists()
    assert (out_dir / "qc_sheet_curriculum_genizah_fragment.jpg").exists()


def test_apply_substrate_fiber_texture_real_tile_eliminates_hard_seams_and_preserves_axis():
    from rediscover.ocr.synthetic.decompose import DocumentLayers
    from rediscover.ocr.synthetic.operators_substrate import apply_substrate_fiber_texture

    # Create a 128x128 tile with both horizontal fibers AND a strong linear lighting ramp
    # (which produces glaring grid seams under raw np.tile!)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    rng = np.random.default_rng(77)
    ramp = (xx / 128.0 - 0.5) * 0.45 + (yy / 128.0 - 0.5) * 0.35
    fibers = 0.08 * np.sin(2.0 * np.pi * yy / 8.0) + rng.normal(0.0, 0.02, (128, 128)).astype(np.float32)
    tile = np.repeat((ramp + fibers)[:, :, None], 3, axis=2).astype(np.float32)

    h, w = 400, 440
    layers = DocumentLayers(
        substrate_smooth=np.full((h, w, 3), 0.85, dtype=np.float32),
        substrate_micro=np.zeros((h, w, 3), dtype=np.float32),
        ink_density=np.zeros((h, w, 3), dtype=np.float32),
        ink_alpha=np.zeros((h, w), dtype=np.float32),
        parchment_mask=np.full((h, w), 255, dtype=np.uint8),
        extra_density=np.zeros((h, w, 3), dtype=np.float32),
    )
    layers, meta = apply_substrate_fiber_texture(
        layers, np.random.default_rng(99), style="papyrus", strength=0.30, tile=tile
    )
    delta = layers.substrate_micro[:, :, 0]
    assert meta["quilt_mode"] == "hann_axis_preserved"

    # Check border jump at x=128 vs interior gradient: raw np.tile has a massive jump at x=128
    seam_jump = float(np.mean(np.abs(delta[:, 128] - delta[:, 127])))
    interior_diff = float(np.mean(np.abs(delta[:, 64] - delta[:, 63])))
    assert seam_jump < max(0.015, interior_diff * 2.2), (
        f"Unexpected tile seam jump at x=128: seam={seam_jump:.5f} vs interior={interior_diff:.5f}"
    )

    # Check horizontal fiber axis preserved (vertical gradient energy > horizontal gradient energy)
    gx = cv2.Sobel(delta, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(delta, cv2.CV_32F, 0, 1, ksize=3)
    assert float(np.mean(gy * gy)) > float(np.mean(gx * gx)) * 2.0


@pytest.mark.parametrize("preset_name", ["modern_lined_notebook", "modern_grid_notebook"])
def test_modern_notebook_presets_render_ruling_and_verso_bleedthrough(preset_name: str):
    img, _ = _make_clean_manuscript(520, 420)
    res = degrade_page(
        img,
        preset=preset_name,
        tier=1,
        severity="medium",
        mode="htr",
        damage_budget="all",
        seed=123,
    )
    assert res.image_bgr.shape == img.shape
    assert res.meta["preset"] == preset_name
    ops = [m.get("op") for m in res.meta.get("ops", [])]
    assert "substrate_fiber_texture" in ops
    assert "verso_bleedthrough" in ops
    # Confirm blue-grey verso tint was used
    bleed_ops = [m for m in res.meta.get("ops", []) if m.get("op") == "verso_bleedthrough"]
    assert bleed_ops and bleed_ops[0].get("tint") == "blue_grey"

    # Also verify ruling fires even under sparse/natural defect budget (intrinsic paper structure)
    res_nat = degrade_page(
        img,
        preset=preset_name,
        tier=1,
        severity="medium",
        mode="htr",
        damage_budget="natural",
        seed=7,
    )
    assert "substrate_fiber_texture" in [m.get("op") for m in res_nat.meta.get("ops", [])]


