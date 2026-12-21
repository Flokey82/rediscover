"""Comprehensive unit tests for Wave 7 Multi-Orientation & Curved-Line Composer.

Verifies:
  1. Sub-pixel / <=2px analytic baseline accuracy under straight, arc (+/-), wave, perspective
  2. Exact rigid rotation + scale baseline tracking at 0, +90, -90, +45, -35, 180 deg
  3. Seamless ink-only parchment transfer (zero pasted crop-box rectangle seam)
  4. Bounding-polygon collision avoidance via shared occupied_mask
  5. Multi-origin distinctness (body origin != margin origin when >=2 origins provided)
     and graceful single-origin fallback
  6. All 5 archival recipes produce valid Kraken `blla_wave4_archival --resize fail`
     PAGE-XML 2019 (`text` / `default`), valid `.meta.json`, QC overlays, and pass preflight
  7. Strict zero-leakage `exclude_stems` quarantine (exact + normalized stem matching)
  8. Seed determinism
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pytest

from rediscover.ocr.datasets.preflight import run_preflight_audit
from rediscover.ocr.synth_lab import (
    MULTI_ORIENT_RECIPES,
    WARP_KINDS,
    compose_multi_orient_page,
    composite_warped_line,
    extract_ink_layer,
    generate_multi_orient_dataset,
    load_isolated_line_bank,
    make_synthetic_isolated_line,
    warp_line_with_baseline,
    write_kraken_blla_pagexml,
)


def _mean_dist_from_baseline_to_ink(img_bgr: np.ndarray, baseline: list[tuple[float, float]], bg_thresh: float = 190.0) -> tuple[float, float]:
    """Measure mean and max Euclidean distance (px) from each baseline point to nearest dark ink pixel."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    ink = (gray < bg_thresh).astype(np.uint8)
    assert np.count_nonzero(ink) > 20, "Expected dark ink pixels in image"
    # Distance transform gives distance from every background pixel to nearest ink pixel
    dist_map = cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5)
    h, w = dist_map.shape
    dists = []
    # Skip extreme 1st/last endpoint pixels where antialiasing trims 1px
    pts = baseline[1:-1] if len(baseline) > 4 else baseline
    for x, y in pts:
        xi = int(max(0, min(w - 1, round(x))))
        yi = int(max(0, min(h - 1, round(y))))
        dists.append(float(dist_map[yi, xi]))
    return float(np.mean(dists)), float(np.max(dists))


@pytest.mark.parametrize(
    "warp_kind,params",
    [
        ("straight", {"slant_deg": 2.5}),
        ("arc", {"arc_angle_deg": 42.0}),
        ("arc", {"arc_angle_deg": -48.0}),
        ("wave", {"amplitude_px": 16.0, "cycles": 1.25, "phase": 0.7, "slant_deg": 1.0}),
        ("perspective", {"left_scale": 1.0, "right_scale": 0.72, "y_skew": 0.12, "x_foreshorten": 0.06}),
    ],
)
def test_analytic_warp_baseline_tracks_warped_ink_within_2px(warp_kind: str, params: dict) -> None:
    line = make_synthetic_isolated_line(
        "centerline_probe",
        width=420,
        height=64,
        bg_bgr=(244, 244, 244),
        ink_bgr=(15, 15, 15),
        baseline_y_frac=0.55,
        draw_baseline_bar=True,
    )
    warped = warp_line_with_baseline(line, warp_kind=warp_kind, params=params)
    assert len(warped.baseline) >= 10
    mean_d, max_d = _mean_dist_from_baseline_to_ink(warped.image_bgr, warped.baseline, bg_thresh=180.0)
    assert mean_d <= 0.75, f"{warp_kind} mean baseline error too high: {mean_d:.3f}px"
    assert max_d <= 2.0, f"{warp_kind} max baseline error exceeded 2px: {max_d:.3f}px"

    # Non-straight warps should actually curve/displace vertically
    ys = [p[1] for p in warped.baseline]
    if warp_kind in {"arc", "wave"}:
        assert (max(ys) - min(ys)) >= 12.0, f"Expected noticeable vertical curve for {warp_kind}"


@pytest.mark.parametrize("angle_deg", [0.0, 90.0, -90.0, 45.0, -35.0, 180.0])
def test_composite_rotation_and_scale_preserves_curved_baseline_within_2px(angle_deg: float) -> None:
    line = make_synthetic_isolated_line(
        "rot_probe",
        width=360,
        height=56,
        bg_bgr=(245, 245, 245),
        ink_bgr=(12, 12, 12),
        baseline_y_frac=0.55,
        draw_baseline_bar=True,
    )
    warped = warp_line_with_baseline(line, warp_kind="arc", params={"arc_angle_deg": 38.0})
    canvas = np.full((700, 700, 3), (225, 232, 238), dtype=np.uint8)
    placed = composite_warped_line(
        canvas,
        warped,
        center_xy=(350.0, 350.0),
        scale=0.82,
        angle_deg=angle_deg,
        ink_style="carbon_black",
        ink_strength=0.98,
    )
    assert placed is not None
    mean_d, max_d = _mean_dist_from_baseline_to_ink(canvas, placed.baseline, bg_thresh=175.0)
    assert mean_d <= 1.0, f"angle={angle_deg} mean baseline error={mean_d:.3f}px"
    assert max_d <= 2.0, f"angle={angle_deg} max baseline error={max_d:.3f}px"


def test_seamless_ink_only_transfer_has_zero_crop_box_seam() -> None:
    # Source line on VERY bright cool-white noisy paper (starkly different from warm target parchment!)
    rng = np.random.default_rng(7)
    src_img = np.full((68, 420, 3), (246, 244, 240), dtype=np.int16)
    src_img = np.clip(src_img + rng.integers(-4, 5, size=src_img.shape), 0, 255).astype(np.uint8)
    # Draw crisp ink strictly in the middle vertical band (y=26..42)
    cv2.putText(src_img, "Seamless Ink Only", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 22, 26), 2, cv2.LINE_AA)
    line = make_synthetic_isolated_line("Seamless Ink Only", width=420, height=68)
    line.image_bgr = src_img

    alpha = extract_ink_layer(src_img)
    # Top 10 rows and bottom 10 rows contain only source paper -> alpha must be strictly 0.0!
    assert float(np.max(alpha[:10, :])) == 0.0
    assert float(np.max(alpha[-10:, :])) == 0.0
    assert float(np.max(alpha)) > 0.70

    # Composite onto a darker warm-brown parchment canvas
    target_bg = np.full((300, 600, 3), (145, 170, 195), dtype=np.uint8)
    canvas = target_bg.copy()
    warped = warp_line_with_baseline(line, warp_kind="straight", params={"slant_deg": 0.0})
    placed = composite_warped_line(
        canvas,
        warped,
        center_xy=(300.0, 150.0),
        scale=1.0,
        angle_deg=0.0,
        ink_style="iron_gall_dark",
        ink_strength=0.95,
    )
    assert placed is not None

    # Check border strips inside the pasted box (top & bottom edges of placed polygon) have ZERO seam!
    xs = [p[0] for p in placed.polygon]
    ys = [p[1] for p in placed.polygon]
    x0, x1, y0, y1 = min(xs) + 5, max(xs) - 5, min(ys), max(ys)
    top_strip_diff = np.abs(canvas[y0 : y0 + 6, x0:x1].astype(np.float32) - target_bg[y0 : y0 + 6, x0:x1].astype(np.float32))
    bot_strip_diff = np.abs(canvas[y1 - 6 : y1, x0:x1].astype(np.float32) - target_bg[y1 - 6 : y1, x0:x1].astype(np.float32))
    assert float(np.max(top_strip_diff)) <= 1.0, f"Detected pasted box top seam: {np.max(top_strip_diff)}"
    assert float(np.max(bot_strip_diff)) <= 1.0, f"Detected pasted box bottom seam: {np.max(bot_strip_diff)}"

    # Confirm actual ink strokes darkened the canvas substantially
    interior_drop = float(np.max(target_bg[y0:y1, x0:x1].astype(np.float32) - canvas[y0:y1, x0:x1].astype(np.float32)))
    assert interior_drop >= 75.0


def test_collision_mask_prevents_overlapping_zones() -> None:
    line = make_synthetic_isolated_line("Collision Test Line", width=360, height=56)
    warped = warp_line_with_baseline(line, warp_kind="straight", params={"slant_deg": 0.0})
    canvas = np.full((400, 600, 3), (185, 205, 220), dtype=np.uint8)
    occ = np.zeros((400, 600), dtype=np.uint8)

    p1 = composite_warped_line(canvas, warped, center_xy=(300.0, 200.0), occupied_mask=occ)
    assert p1 is not None
    # Second line directly on top must be rejected cleanly
    p2 = composite_warped_line(canvas, warped, center_xy=(305.0, 204.0), occupied_mask=occ)
    assert p2 is None
    # Non-overlapping line below must succeed
    p3 = composite_warped_line(canvas, warped, center_xy=(300.0, 300.0), occupied_mask=occ)
    assert p3 is not None


def _build_multi_origin_bank() -> list:
    bank = []
    specs = [
        ("origin_latin_a", "latin", ["In principio erat verbum", "Accipe cinnabaris uncias duas", "Misce cum melle leniter"]),
        ("origin_greek_b", "greek", ["Εν αρχη ην ο λογος", "Περι φυσεως και ιατρικης", "Συνθεσις φαρμακων αρχαιων"]),
        ("origin_arabic_c", "arabic", ["بسم الله الرحمن الرحيم", "صفة دواء نافع باذن الله", "يؤخذ من الصبر والزعفران"]),
    ]
    for orig, scr, texts in specs:
        for i, txt in enumerate(texts):
            # Draw legible ASCII glyphs for OpenCV putText while preserving real Unicode GT text!
            ln = make_synthetic_isolated_line(
                f"Sample line {orig} #{i}",
                origin_id=orig,
                script=scr,
                width=440,
                height=58,
                line_id=f"{orig}_l{i}",
                source_stem=f"{orig}_p{i}",
            )
            ln.text = txt
            bank.append(ln)
    return bank


def test_all_5_recipes_multi_origin_valid_blla_pagexml_and_preflight(tmp_path: Path) -> None:
    bank = _build_multi_origin_bank()
    out_dir = tmp_path / "mo_out"
    summary = generate_multi_orient_dataset(
        line_bank=bank,
        output_dir=out_dir,
        count=len(MULTI_ORIENT_RECIPES),
        recipes=list(MULTI_ORIENT_RECIPES),
        seed=123,
        width=1000,
        height=1350,
        write_qc_overlays=True,
        qc_sheet=True,
    )
    assert summary["pages_generated"] == len(MULTI_ORIENT_RECIPES)
    assert summary["lines_placed"] >= 45
    assert Path(summary["qc_sheet_path"]).exists()

    for page_rec in summary["pages"]:
        img_p = Path(page_rec["image_path"])
        xml_p = Path(page_rec["xml_path"])
        meta_p = Path(page_rec["meta_path"])
        qc_p = Path(page_rec["qc_overlay_path"])
        assert img_p.exists() and xml_p.exists() and meta_p.exists() and qc_p.exists()

        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        # Multi-origin distinctness: main body origin != margin/secondary origin!
        main_orig = meta["origins"]["main_origin_id"]
        body_lines = [l for l in meta["lines"] if l["zone_role"].startswith("main_body")]
        sec_lines = [l for l in meta["lines"] if not l["zone_role"].startswith("main_body")]
        assert len(body_lines) >= 4, f"Recipe {meta['recipe']} placed too few body lines"
        assert len(sec_lines) >= 2, f"Recipe {meta['recipe']} placed too few secondary lines"
        assert all(l["origin_id"] == main_orig for l in body_lines)
        assert all(l["origin_id"] != main_orig for l in sec_lines), f"Margin reused main origin in {meta['recipe']}"
        assert meta["origins"]["distinct_origin_count"] >= 2

        # Verify PAGE-XML 2019 structure matches blla_wave4_archival --resize fail (`text` / `default`)
        root = ET.parse(xml_p).getroot()
        regions = [el for el in root.iter() if el.tag.endswith("TextRegion")]
        lines = [el for el in root.iter() if el.tag.endswith("TextLine")]
        assert len(regions) >= 2
        assert len(lines) == len(meta["lines"])
        for reg in regions:
            assert reg.attrib.get("custom") == "structure {type:text;}"
        for tl in lines:
            assert tl.attrib.get("custom") == "structure {type:default;}"
            bl_el = next((c for c in tl if c.tag.endswith("Baseline")), None)
            co_el = next((c for c in tl if c.tag.endswith("Coords")), None)
            assert bl_el is not None and bl_el.attrib.get("points")
            assert co_el is not None and co_el.attrib.get("points")
            pts = [tuple(int(v) for v in tok.split(",")) for tok in bl_el.attrib["points"].split()]
            assert len(pts) >= 2
            for x, y in pts:
                assert 0 <= x < 1000 and 0 <= y < 1350

        # Curved recipes must include genuinely multi-point curved baselines
        if meta["recipe"] in {"wrapping_arc_margins", "wavy_multi_origin"}:
            curved = [l for l in meta["lines"] if l["warp_kind"] in {"arc", "wave"}]
            assert len(curved) >= 3
            assert all(len(l["baseline"]) >= 16 for l in curved)

    # Confirm generated pages pass Option 3 Pre-Flight Audit cleanly
    pf = run_preflight_audit(out_dir, expected_script=None, eval_root=None, max_recommended_line_width=1400)
    assert pf["verdict"] == "PASS"
    assert pf["missing_baselines"] == 0
    assert pf["pages"] == len(MULTI_ORIENT_RECIPES)


def test_single_origin_bank_graceful_fallback_and_determinism() -> None:
    single_bank = [
        make_synthetic_isolated_line(f"Solo hand line {i}", origin_id="only_one_ms", script="latin")
        for i in range(4)
    ]
    c1, p1, m1 = compose_multi_orient_page(single_bank, recipe="genizah_reuse_180", width=900, height=1200, seed=77)
    c2, p2, m2 = compose_multi_orient_page(single_bank, recipe="genizah_reuse_180", width=900, height=1200, seed=77)
    assert len(p1) >= 6
    assert m1["origins"]["distinct_origin_count"] == 1
    assert np.array_equal(c1, c2)
    assert m1 == m2


def test_zero_leakage_exclude_stems_quarantine(tmp_path: Path) -> None:
    # 1. Line-pair directory test
    lp_dir = tmp_path / "line_pairs"
    lp_dir.mkdir()
    for stem in ("MS_Allowed_001", "TS_12_345_heldout", "ENA-2738.29"):
        img = np.full((48, 300, 3), (236, 236, 236), dtype=np.uint8)
        cv2.putText(img, f"Text {stem}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
        cv2.imwrite(str(lp_dir / f"{stem}.png"), img)
        (lp_dir / f"{stem}.gt.txt").write_text(f"Text {stem}", encoding="utf-8")

    # 2. PAGE-XML directory test
    px_dir = tmp_path / "pagexml_dir"
    px_dir.mkdir()
    for stem in ("codex_safe_01", "codex_eval_quarantined"):
        page_img = np.full((240, 500, 3), (235, 235, 235), dtype=np.uint8)
        ln = make_synthetic_isolated_line(f"Page {stem}")
        warped = warp_line_with_baseline(ln, "straight", params={"slant_deg": 0.0})
        placed = composite_warped_line(page_img, warped, center_xy=(250.0, 120.0), scale=0.8)
        assert placed is not None
        cv2.imwrite(str(px_dir / f"{stem}.jpg"), page_img)
        write_kraken_blla_pagexml(px_dir / f"{stem}.xml", f"{stem}.jpg", 500, 240, [placed])

    exclude = {"ts_12_345_heldout", "ENA 2738 29", "codex_eval_quarantined"}
    bank = load_isolated_line_bank([lp_dir, px_dir], exclude_stems=exclude, seed=1)
    loaded_stems = {ln.source_stem for ln in bank}
    assert "MS_Allowed_001" in loaded_stems
    assert "codex_safe_01" in loaded_stems
    assert "TS_12_345_heldout" not in loaded_stems
    assert "ENA-2738.29" not in loaded_stems
    assert "codex_eval_quarantined" not in loaded_stems


def test_diverse_archival_substrates() -> None:
    """All 6 paper/parchment archetypes produce distinct textures and record substrate_kind."""
    from rediscover.ocr.synth_lab import SUBSTRATE_KINDS

    bank = [
        make_synthetic_isolated_line("OriginA", origin_id="orig_a", script="latin"),
        make_synthetic_isolated_line("OriginB", origin_id="orig_b", script="arabic"),
    ]
    means: dict[str, float] = {}
    lap_vars: dict[str, float] = {}
    for idx, sub in enumerate(SUBSTRATE_KINDS):
        img, placed, meta = compose_multi_orient_page(
            bank,
            recipe="straight_perp_margins",
            width=600,
            height=800,
            seed=100 + idx,
            framing_mode="full_parchment",
            substrate_kind=sub,
            use_real_swatches=False,
        )
        assert meta["substrate_kind"] == sub
        assert len(placed) >= 2
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        means[sub] = float(np.mean(gray))
        lap_vars[sub] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        # Ensure pages stay crisp (not over-blurred)
        assert lap_vars[sub] > 60.0

    # Clean laid rag should be noticeably brighter than heavily stained/damaged parchment
    assert means["clean_laid_rag"] > means["stained_damaged_parchment"] + 15.0
    # Verify bw_microfilm_scan is in SUBSTRATE_KINDS and produces neutral monochrome output
    assert "bw_microfilm_scan" in SUBSTRATE_KINDS
    bw_img, _, bw_meta = compose_multi_orient_page(
        bank,
        recipe="straight_perp_margins",
        width=400,
        height=520,
        seed=999,
        framing_mode="full_parchment",
        substrate_kind="bw_microfilm_scan",
        use_real_swatches=False,
    )
    assert bw_meta["substrate_kind"] == "bw_microfilm_scan"
    # Neutral grayscale: max channel difference <= 1
    ch_diff = np.max(np.abs(bw_img[:, :, 0].astype(np.int16) - bw_img[:, :, 2].astype(np.int16)))
    assert int(ch_diff) <= 1


def test_real_swatch_library_quilting_and_contour_integration(tmp_path: Path) -> None:
    """When a zero-leakage swatch + contour library is supplied, composer quilts real swatches cleanly."""
    lib_dir = tmp_path / "lib"
    sw_dir = lib_dir / "swatches" / "water_stained_rag"
    sw_dir.mkdir(parents=True)
    # Create a textured synthetic 256x256 swatch
    rng = np.random.default_rng(7)
    sw = np.full((256, 256, 3), (150, 178, 202), dtype=np.float32)
    sw += rng.normal(0.0, 6.0, size=(256, 256, 3)).astype(np.float32)
    sw_path = sw_dir / "sw_test.jpg"
    cv2.imwrite(str(sw_path), np.clip(sw, 0, 255).astype(np.uint8))

    (lib_dir / "library_index.json").write_text(
        json.dumps(
            {
                "zero_leakage_verified": True,
                "eval_overlap_count": 0,
                "swatches": [
                    {
                        "swatch_id": "sw_test_01",
                        "script": "latin_medieval",
                        "material": "water_stained_rag",
                        "rel_path": "swatches/water_stained_rag/sw_test.jpg",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (lib_dir / "edge_contours.json").write_text(
        json.dumps(
            {
                "zero_leakage_verified": True,
                "contours": [
                    {
                        "contour_id": "cnt_test_01",
                        "script": "latin_medieval",
                        "leaf_fill_ratio": 0.92,
                        "polygon": [
                            [0.02, 0.02],
                            [0.50, 0.01],
                            [0.98, 0.03],
                            [0.99, 0.50],
                            [0.97, 0.98],
                            [0.50, 0.99],
                            [0.01, 0.97],
                            [0.02, 0.50],
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    bank = [
        make_synthetic_isolated_line("OriginA", origin_id="orig_a", script="latin"),
        make_synthetic_isolated_line("OriginB", origin_id="orig_b", script="hebrew"),
    ]
    img, placed, meta = compose_multi_orient_page(
        bank,
        recipe="straight_perp_margins",
        width=600,
        height=800,
        seed=55,
        framing_mode="dark_cradle",
        substrate_kind="water_tidemark_rag",
        substrate_library_dir=lib_dir,
        survey_json=None,
        use_real_swatches=True,
    )
    assert img.shape == (800, 600, 3)
    assert len(placed) >= 2
    assert meta["substrate_source"] == "real_swatch_library"
    assert meta["swatch_id"] == "sw_test_01"
    assert meta["edge_contour_id"] == "cnt_test_01"


def test_prune_neighbor_line_bleed_removes_adjacent_tips_keeps_diacritics() -> None:
    """Neighbor-line ascender/descender tips near top/bottom polygon rim are pruned while tight accents stay."""
    from rediscover.ocr.synth_lab.multi_orient_composer import _crop_isolated_line_from_page

    # Build a 220x100 page patch with a crisp main line at y=36..56, a tight accent at y=28..31,
    # and stray neighbor-line leftovers at the bottom (y=78..88) and top rim (y=12..17)
    page = np.full((110, 240, 3), 215, dtype=np.uint8)
    # Main line glyphs (bold horizontal strokes + vertical stems spanning y=38..56)
    for gx in range(24, 210, 18):
        cv2.rectangle(page, (gx, 40), (gx + 10, 56), (35, 32, 30), -1)
    # Tight legitimate accent right above a letter (y=32..35, 5px gap)
    cv2.circle(page, (65, 34), 2, (35, 32, 30), -1)
    # Stray neighbor-line ascender tips floating well below baseline & near bottom rim (y=77..86)
    cv2.ellipse(page, (80, 82), (8, 3), 0, 180, 360, (40, 36, 32), 2)
    cv2.ellipse(page, (150, 84), (7, 3), 0, 180, 360, (40, 36, 32), 2)
    # Severed descender tip touching top polygon edge (y=10..16)
    cv2.line(page, (120, 10), (123, 17), (40, 36, 32), 2)

    poly = [(12.0, 10.0), (228.0, 10.0), (228.0, 88.0), (12.0, 88.0)]
    bl = [(16.0, 56.0), (224.0, 56.0)]
    res = _crop_isolated_line_from_page(page, poly, bl, pad_px=4)
    assert res is not None
    crop, _, _ = res
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # Coordinate offset in crop: x0=8, y0=6
    # Main line ink must remain dark
    assert float(gray[40 - 6 : 56 - 6, 24 - 8 : 200 - 8].min()) < 80.0
    # Tight accent right above letter must survive
    assert float(gray[31 - 6 : 37 - 6, 62 - 8 : 68 - 8].min()) < 100.0
    # Stray neighbor-line tips below baseline & touching top rim must be pruned back to paper luminance!
    assert float(gray[76 - 6 : 87 - 6, 70 - 8 : 162 - 8].min()) > 180.0
    assert float(gray[10 - 6 : 18 - 6, 117 - 8 : 126 - 8].min()) > 180.0


def test_extract_ink_layer_ignores_black_polygon_border_padding() -> None:
    """Pure-black border-connected polygon masks (e.g. CATMuS/eScriptorium PNGs) map strictly to alpha=0."""
    img = np.zeros((64, 240, 3), dtype=np.uint8)  # pure-black outer polygon border!
    # Interior warm parchment strip with crisp dark text
    img[12:52, 14:226] = (198, 212, 224)
    cv2.putText(img, "alpha beta", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (34, 40, 48), 2, cv2.LINE_AA)

    alpha = extract_ink_layer(img)
    # Outer black polygon border must stay strictly zero!
    assert float(alpha[:10, :].max()) == 0.0
    assert float(alpha[54:, :].max()) == 0.0
    assert float(alpha[:, :12].max()) == 0.0
    # Real interior ink must remain strong and clean!
    assert float(alpha[16:48, 20:210].max()) > 0.70
