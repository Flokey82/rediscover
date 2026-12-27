"""Tests for physically grounded archival_artifacts.py (torn edges, stains, droplets, wet smears, cat paw prints)."""
from __future__ import annotations

import cv2
import numpy as np

from rediscover.ocr.synthetic.archival_artifacts import (
    apply_archival_realism_pass,
    apply_cat_paw_print,
    apply_corner_ink_bleed,
    apply_ink_droplets,
    apply_irregular_folio_edges,
    apply_subtle_water_and_dirt_stains,
    apply_wet_ink_smear,
)
from rediscover.ocr.synthetic.illuminated_initials import synthesize_illuminated_block


def _sample_page() -> tuple[np.ndarray, list[dict]]:
    res = synthesize_illuminated_block(
        [
            "Österreichische Artzeney-Ordnung ¶ 4 (§ 9, † 1665)",
            "Man nehme ½ Pfund Quecksilber & ¾ Lot Ysop-Wasser,",
            "siede solches mit Äpfel-Safft über gelindem Feuer.",
        ],
        style="kadelle_kanzlei",
        width=820,
        height=340,
        seed=7,
        use_real_swatches=False,
    )
    return res["image"], res["lines"]


def test_irregular_folio_edges_preserves_shape_and_protects_gt_lines() -> None:
    img, lines = _sample_page()
    out, leaf_mask, meta = apply_irregular_folio_edges(img, lines=lines, seed=10)
    assert out.shape == img.shape
    assert leaf_mask.shape == img.shape[:2]
    # Border pixels must contain dark museum cradle background (not all 255)
    assert float(leaf_mask.mean()) < 252.0
    assert float(leaf_mask.mean()) > 160.0
    assert meta["bg_style"] in ("dark_velvet", "museum_slate", "warm_wood", "neutral_charcoal")
    # Every GT line bbox must remain 100% inside the surviving leaf mask!
    for ln in lines:
        xs = [p[0] for p in ln["polygon"]]
        ys = [p[1] for p in ln["polygon"]]
        roi = leaf_mask[min(ys) : max(ys), min(xs) : max(xs)]
        assert float(roi.min()) == 255.0


def test_subtle_water_stains_and_droplets_modify_canvas() -> None:
    img, _ = _sample_page()
    stained, s_meta = apply_subtle_water_and_dirt_stains(img, n_stains=2, strength=0.5, foxing_specks=15, seed=11)
    assert stained.shape == img.shape
    assert s_meta["water_stains"] >= 1
    assert not np.array_equal(stained, img)

    dropped, d_meta = apply_ink_droplets(img, n_droplets=15, n_blots=3, seed=12)
    assert dropped.shape == img.shape
    assert d_meta["blots"] == 3
    assert float(dropped.mean()) < float(img.mean())


def test_wet_ink_smear_ltr_and_rtl_modifies_tail_region() -> None:
    img, lines = _sample_page()
    sm_ltr, m_ltr = apply_wet_ink_smear(img, lines=lines, rtl=False, n_smears=2, smear_len_px=(40, 75), strength=0.75, seed=14)
    assert sm_ltr.shape == img.shape
    assert m_ltr["smears"] == 2
    diff = np.abs(sm_ltr.astype(np.float32) - img.astype(np.float32))
    assert float(diff.max()) > 15.0

    sm_rtl, m_rtl = apply_wet_ink_smear(img, lines=lines, rtl=True, n_smears=1, smear_len_px=(35, 65), strength=0.75, seed=15)
    assert sm_rtl.shape == img.shape
    assert m_rtl["smears"] == 1
    assert m_rtl["details"][0]["rtl"] is True


def test_cat_paw_print_all_modes_and_depletion() -> None:
    img, _ = _sample_page()
    for mode in ("inked", "muddy", "faint_dust"):
        out, meta = apply_cat_paw_print(img, n_steps=3, mode=mode, paw_size_px=72, seed=20)
        assert out.shape == img.shape
        assert meta["mode"] == mode
        assert meta["steps"] >= 1
        assert float(out.mean()) < float(img.mean())


def test_corner_ink_bleed_targets_corners_over_straight_edges() -> None:
    # Draw a crisp synthetic test canvas: left half = straight vertical bar, right half = '+' intersection
    canvas = np.full((120, 240, 3), (220, 230, 238), dtype=np.uint8)
    cv2.line(canvas, (55, 25), (55, 95), (30, 36, 44), thickness=5)
    cv2.line(canvas, (175, 25), (175, 95), (30, 36, 44), thickness=5)
    cv2.line(canvas, (140, 60), (210, 60), (30, 36, 44), thickness=5)

    out, meta = apply_corner_ink_bleed(canvas, steps=4, min_neighbors=3.8, bleed_strength=0.80, seed=42)
    assert out.shape == canvas.shape
    assert meta["steps"] == 4
    assert meta["pooled_pixels"] > 20

    # Darkness delta near the '+' intersection corners must strictly exceed the straight vertical bar!
    diff = np.mean(np.maximum(0.0, canvas.astype(np.float32) - out.astype(np.float32)), axis=2)
    straight_delta = float(diff[35:85, 35:75].sum())
    corner_delta = float(diff[42:78, 157:193].sum())
    assert corner_delta > straight_delta * 1.5


def test_full_archival_realism_pass_composes_cleanly() -> None:
    img, lines = _sample_page()
    out, meta = apply_archival_realism_pass(img, lines=lines, rtl=False, force_cat_paw=True, seed=99)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert meta["edges"]["add_edge_dirt"] is True
    assert meta["corner_bleed"]["pooled_pixels"] > 0
    assert meta["wet_smear"]["smears"] >= 1
    assert meta["droplets"]["blots"] >= 1
    assert meta["cat_paw"]["steps"] >= 1


def test_wave10_aniline_pencil_uphill_postal_and_papyrus_tag_generators() -> None:
    from rediscover.ocr.layout import isolate_mounted_papyrus_and_mask_tags
    from rediscover.ocr.synthetic.archival_artifacts import (
        apply_aniline_ink_and_pencil_style,
        apply_postal_cancellation_and_stamp,
        apply_uphill_slant_line,
        compose_mounted_papyrus_with_decoy_tag,
    )

    img, _ = _sample_page()

    # 1. Violet aniline ink shifts ink strokes toward violet-blue (B > G) while keeping paper intact
    for mode in ("violet_aniline", "blue_ballpoint", "soft_graphite_pencil", "faded_purple_ribbon"):
        out_m, meta_m = apply_aniline_ink_and_pencil_style(img, mode=mode, seed=17)
        assert out_m.shape == img.shape and meta_m["applied"] is True

    # 2. Uphill baseline slant expands height cleanly without clipping
    line_crop = img[55:115, 40:480].copy()
    rot, rmeta = apply_uphill_slant_line(line_crop, angle_deg=7.5, seed=21)
    assert rot.shape[1] == line_crop.shape[1] and rot.shape[0] >= line_crop.shape[0]
    assert abs(rmeta["angle_deg"] - 7.5) < 0.01

    # 3. Postal stamp + wavy cancellation stripes + circular postmark overlay
    post, pmeta = apply_postal_cancellation_and_stamp(img, seed=33)
    assert post.shape == img.shape and pmeta["stamp_box"] is not None

    # 4. Synthetic mounted papyrus + decoy museum tag is cleanly caught by Stage-0 papyrus isolator!
    pap_comp, pap_cmeta = compose_mounted_papyrus_with_decoy_tag(img, canvas_size=(1000, 720), seed=44)
    assert pap_comp.shape == (720, 1000, 3)
    assert len(pap_cmeta["tag_box"]) == 4
    iso, imeta = isolate_mounted_papyrus_and_mask_tags(pap_comp)
    assert imeta["applied"] is True and imeta["has_museum_tag_masked"] is True
    assert iso.shape[0] < pap_comp.shape[0]
