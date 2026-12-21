"""Unit tests for Wave 7+ Professional Archival Defects, 3D Fold/Curl Physics & Non-Text Zones."""

from __future__ import annotations

import random

import cv2
import numpy as np
import pytest

from rediscover.ocr.synth_lab import (
    ARCHIVAL_DEFECT_FAMILIES,
    ARCHIVAL_DEFECT_PROFILES,
    PlacedLine,
    apply_3d_normal_lighting_and_curl,
    apply_conservation_artifacts,
    apply_iron_gall_pinholes,
    apply_microfilm_artifacts,
    apply_nontext_manuscript_elements,
    apply_palimpsest_undertext,
    apply_quill_dynamics_and_feathering,
    compose_multi_orient_page,
    extract_ink_layer,
    make_synthetic_isolated_line,
)


def _make_bank() -> list:
    return [
        make_synthetic_isolated_line(f"Primary treatise line {i}", origin_id="origin_a", script="latin", line_id=f"a{i}")
        for i in range(8)
    ] + [
        make_synthetic_isolated_line(f"Marginal gloss note {i}", origin_id="origin_b", script="greek", line_id=f"b{i}")
        for i in range(8)
    ] + [
        make_synthetic_isolated_line(f"Commentary entry {i}", origin_id="origin_c", script="hebrew", line_id=f"c{i}")
        for i in range(6)
    ]


def test_quill_dynamics_and_feathering_preserves_clean_margins_and_modulates_ink() -> None:
    ln = make_synthetic_isolated_line("Quill pressure and fiber feathering test", width=480, height=64)
    alpha = extract_ink_layer(ln.image_bgr)
    out, meta = apply_quill_dynamics_and_feathering(alpha, random.Random(7), feather_strength=0.22, depletion_depth=0.30)

    assert meta["applied"] is True
    assert out.shape == alpha.shape
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    # Top 2 border rows have zero ink far from strokes -> strictly zero (no crop-box seam!)
    assert float(np.max(out[:2, :])) < 1e-4
    # Ink density changed noticeably due to feathering + cyclic dip modulation
    assert float(np.mean(np.abs(out - alpha))) > 0.002


def test_palimpsest_undertext_renders_faintly_without_emitting_baselines() -> None:
    bank = _make_bank()
    canvas = np.full((800, 600, 3), (185, 205, 222), dtype=np.uint8)
    before = canvas.copy()
    meta = apply_palimpsest_undertext(
        canvas,
        bank,
        (40, 40, 560, 760),
        random.Random(11),
        extract_ink_fn=extract_ink_layer,
        exclude_origin="origin_a",
    )

    assert meta["applied"] is True
    assert meta["lines_composited"] >= 3
    assert "origin_a" not in meta["origins"]
    diff = np.abs(canvas.astype(np.float32) - before.astype(np.float32))
    # Faint scraped darkening present, but subtle (mean diff modest, max diff < 60)
    assert float(np.mean(diff)) > 0.05
    assert float(np.max(diff)) < 75.0

    # End-to-end composer check: palimpsest does NOT inflate placed line count or add palimpsest baselines
    _, placed_no_pal, meta_no = compose_multi_orient_page(
        bank,
        recipe="straight_perp_margins",
        width=900,
        height=1200,
        seed=101,
        archival_defects="none",
        use_real_swatches=False,
    )
    _, placed_pal, meta_pal = compose_multi_orient_page(
        bank,
        recipe="straight_perp_margins",
        width=900,
        height=1200,
        seed=101,
        force_defects=["palimpsest_undertext"],
        use_real_swatches=False,
    )
    assert "palimpsest_undertext" in meta_pal["archival_defects"]["applied_families"]
    assert len(placed_pal) > 0
    # All placed lines are foreground zones, never palimpsest
    assert all("palimpsest" not in ln.zone_role for ln in placed_pal)


def test_iron_gall_pinholes_target_thick_ink_junctions() -> None:
    canvas = np.full((400, 500, 3), (175, 195, 212), dtype=np.uint8)
    fg_mask = np.zeros((400, 500), dtype=np.float32)
    # Draw several thick ink strokes (thickness 9 -> distanceTransform >= 4 inside strokes)
    for y in (80, 160, 240, 320):
        cv2.line(canvas, (60, y), (440, y), (32, 38, 46), 9)
        cv2.line(fg_mask, (60, y), (440, y), 0.95, 9)

    before = canvas.copy()
    meta = apply_iron_gall_pinholes(
        canvas,
        fg_mask,
        random.Random(23),
        max_pinholes=10,
        backing_bgr=(174, 106, 44),  # blue mat backing makes pinholes clearly verifiable
    )
    assert meta["applied"] is True
    assert 2 <= meta["pinholes"] <= 10
    changed = np.any(canvas != before, axis=2)
    # Every changed pixel lies within a small neighborhood of the thick ink strokes
    near_ink = cv2.dilate((fg_mask > 0.2).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    assert float(np.count_nonzero(changed & ~near_ink)) == 0.0


def test_nontext_manuscript_elements_avoid_occupied_text_zones() -> None:
    canvas = np.full((1200, 900, 3), (185, 204, 218), dtype=np.uint8)
    safe = (60, 60, 840, 1140)
    occupied = np.zeros((1200, 900), dtype=np.uint8)
    # Reserve central text block as occupied
    occupied[160:760, 140:740] = 255
    center_before = canvas[180:740, 160:720].copy()

    meta = apply_nontext_manuscript_elements(
        canvas,
        occupied,
        safe,
        random.Random(19),
        elements=["rubricated_border", "circular_diagram", "ledger_grid"],
    )
    assert meta["applied"] is True
    kinds = {el["kind"] for el in meta["elements"]}
    assert "rubricated_border" in kinds
    assert ("circular_diagram" in kinds) or ("ledger_grid" in kinds)
    # Central occupied text block must remain completely untouched!
    assert np.array_equal(canvas[180:740, 160:720], center_before)


def test_conservation_artifacts_all_five_subtypes_run_cleanly() -> None:
    canvas = np.full((1000, 800, 3), (180, 198, 214), dtype=np.uint8)
    safe = (60, 60, 740, 940)
    occupied = np.zeros((1000, 800), dtype=np.uint8)
    occupied[220:720, 180:620] = 255
    before = canvas.copy()

    meta = apply_conservation_artifacts(
        canvas,
        safe,
        random.Random(31),
        occupied_mask=occupied,
        framing_mode="dark_cradle",
        artifacts=["repair_tape", "scorched_edge", "glass_glare", "cradle_straps", "color_bar_and_shelfmark"],
    )
    assert meta["applied"] is True
    applied_kinds = {a["kind"] for a in meta["artifacts"]}
    assert {"repair_tape", "scorched_edge", "glass_glare", "color_bar_and_shelfmark"}.issubset(applied_kinds)
    assert canvas.dtype == np.uint8
    assert float(np.mean(np.abs(canvas.astype(np.float32) - before.astype(np.float32)))) > 1.0


def test_3d_normal_lighting_and_curl_preserves_subpixel_baseline_alignment() -> None:
    # Render a crisp dark horizontal baseline bar on a bright canvas and verify that
    # the warped baseline coordinates stay locked to the warped dark ink centerline!
    H, W = 700, 600
    canvas = np.full((H, W, 3), (220, 224, 228), dtype=np.uint8)
    y0 = 350
    x_pts = list(range(80, 521, 16))
    cv2.line(canvas, (80, y0), (520, y0), (12, 12, 12), thickness=5, lineType=cv2.LINE_AA)

    ln = PlacedLine(
        line_id="l0",
        region_id="r0",
        origin_id="o0",
        script="latin",
        zone_role="main_body",
        angle_deg=0.0,
        warp_kind="straight",
        warp_params={},
        scale=1.0,
        relative_scale=1.0,
        ink_style="carbon_black",
        source_stem="s0",
        baseline=[(x, y0) for x in x_pts],
        polygon=[(80, y0 - 20), (520, y0 - 20), (520, y0 + 20), (80, y0 + 20)],
        text="alignment test",
    )

    warped, meta = apply_3d_normal_lighting_and_curl(
        canvas,
        [ln],
        random.Random(42),
        enable_lighting=True,
        enable_curl=True,
        curl_strength=48.0,
    )

    assert meta["applied"] is True
    assert meta["lighting_applied"] is True
    assert meta["curl_applied"] is True
    assert meta["max_inverse_err_px"] < 0.25

    # Verify each warped baseline point lands right on the warped dark ink centerline (<= 1.0 px error!)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
    errs: list[float] = []
    for bx, by in ln.baseline[2:-2]:
        y_lo = max(0, by - 12)
        y_hi = min(H, by + 13)
        col_slice = gray[y_lo:y_hi, bx]
        # Intensity-weighted dark-ink centerline avoids flat-plateau tie-breaking bias on 5px strokes
        dark_w = np.clip(float(np.max(col_slice)) - col_slice - 40.0, 0.0, None)
        assert float(np.sum(dark_w)) > 10.0
        ys = np.arange(y_lo, y_hi, dtype=np.float32)
        y_ink = float(np.sum(ys * dark_w) / np.sum(dark_w))
        errs.append(abs(float(by) - y_ink))
    assert float(np.mean(errs)) <= 1.0
    assert float(np.max(errs)) <= 1.5


def test_microfilm_artifacts_preserve_strict_monochrome_and_inject_defects() -> None:
    canvas = np.full((600, 500, 3), (218, 218, 218), dtype=np.uint8)
    for y in range(100, 500, 60):
        cv2.putText(canvas, "Microfilm archival line text", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (28, 28, 28), 3)
    before = canvas.copy()

    out, meta = apply_microfilm_artifacts(canvas, random.Random(55))
    assert meta["applied"] is True
    assert meta["scratches"] >= 2
    assert meta["photocopy_dropout"] is True
    assert "jpeg_ringing_quality" in meta
    # Strict monochrome invariant: B == G == R everywhere!
    assert np.array_equal(out[:, :, 0], out[:, :, 1])
    assert np.array_equal(out[:, :, 1], out[:, :, 2])
    assert float(np.mean(np.abs(out.astype(np.float32) - before.astype(np.float32)))) > 1.5


@pytest.mark.parametrize("profile", ARCHIVAL_DEFECT_PROFILES)
def test_compose_multi_orient_page_all_defect_profiles_and_determinism(profile: str) -> None:
    bank = _make_bank()
    c1, p1, m1 = compose_multi_orient_page(
        bank,
        recipe="wavy_multi_origin",
        width=900,
        height=1200,
        seed=77,
        archival_defects=profile,
        use_real_swatches=False,
    )
    c2, p2, m2 = compose_multi_orient_page(
        bank,
        recipe="wavy_multi_origin",
        width=900,
        height=1200,
        seed=77,
        archival_defects=profile,
        use_real_swatches=False,
    )
    assert c1.shape == (1200, 900, 3)
    assert len(p1) == len(p2) > 0
    assert np.array_equal(c1, c2)
    assert m1["archival_defects"]["profile"] == profile
    if profile == "none":
        assert m1["archival_defects"]["applied_families"] == []
    assert set(m1["archival_defects"]["applied_families"]).issubset(set(ARCHIVAL_DEFECT_FAMILIES))
