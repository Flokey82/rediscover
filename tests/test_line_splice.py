"""Unit tests for seamless real-line splicing & Kraken polygon-mask continuity (`line_splice.py`)."""

from __future__ import annotations

import cv2
import numpy as np

from rediscover.ocr.synthetic.line_splice import (
    apply_continuous_polygon_mask,
    detect_polygon_mask_exterior,
    harmonize_strip_tones,
    inpaint_polygon_mask_to_paper,
    seamless_feather_concat,
    seamless_splice_line,
)


def _make_mock_line(
    h: int = 72,
    w: int = 240,
    paper_bgr: tuple[int, int, int] = (196, 214, 226),
    ink_bgr: tuple[int, int, int] = (24, 28, 36),
    *,
    add_kraken_mask: bool = False,
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    im = np.full((h, w, 3), paper_bgr, dtype=np.float32)
    im += rng.normal(0.0, 2.5, size=im.shape).astype(np.float32)
    ink_mask = np.zeros((h, w), dtype=bool)
    # Draw crisp dark text-like bars inside the core band (well away from polygon margins)
    for x in range(22, w - 22, 20):
        cv2.line(im, (x, int(h * 0.30)), (x + 6, int(h * 0.68)), ink_bgr, 3, cv2.LINE_AA)
        cv2.ellipse(im, (x + 4, int(h * 0.50)), (5, 7), 0, 0, 360, ink_bgr, 2, cv2.LINE_AA)
        ink_mask[int(h * 0.28) : int(h * 0.70), max(0, x - 2) : min(w, x + 10)] = True
    bgr = np.clip(np.round(im), 0, 255).astype(np.uint8)
    if add_kraken_mask:
        bgr = apply_continuous_polygon_mask(bgr, rng=np.random.default_rng(seed + 100), waviness=1.3)
    return bgr, ink_mask


def test_detect_and_inpaint_kraken_polygon_mask_preserves_ink():
    bgr_masked, ink_mask = _make_mock_line(add_kraken_mask=True, seed=42)
    ext = detect_polygon_mask_exterior(bgr_masked)
    assert ext.shape == bgr_masked.shape[:2]
    assert float(ext.mean()) > 0.05, "Expected Kraken exterior black mask to be detected"
    # Exterior mask must NEVER swallow interior dark ink strokes!
    assert float((ext & ink_mask).sum()) == 0.0

    # Paper-inpaint removes all pure-black exterior corners while keeping interior ink intact
    clean, used_mask = inpaint_polygon_mask_to_paper(bgr_masked, rng=np.random.default_rng(43))
    assert np.array_equal(ext, used_mask)
    assert float((clean.max(axis=2) <= 10).mean()) < 0.005
    # Verify interior ink center pixels remain essentially unchanged
    ink_dark_before = bgr_masked[ink_mask].min(axis=1) < 55
    ink_dark_after = clean[ink_mask].min(axis=1) < 60
    assert float(ink_dark_after[ink_dark_before].mean()) > 0.98

    # Clean unmasked rectangular strip is a fast no-op
    bgr_clean, _ = _make_mock_line(add_kraken_mask=False, seed=44)
    ext_none = detect_polygon_mask_exterior(bgr_clean)
    assert not np.any(ext_none)
    out_clean, _ = inpaint_polygon_mask_to_paper(bgr_clean)
    assert np.array_equal(out_clean, bgr_clean)


def test_continuous_polygon_mask_protects_red_rubric_ink():
    # Red vermilion rubric ink (high R, low B/G) on warm parchment must NEVER be clipped!
    bgr_rubric, _ = _make_mock_line(
        h=76, w=260, paper_bgr=(198, 214, 226), ink_bgr=(40, 46, 195), add_kraken_mask=False, seed=7
    )
    red_ink = (bgr_rubric[:, :, 2].astype(np.int16) - bgr_rubric[:, :, 0].astype(np.int16)) > 95
    assert int(red_ink.sum()) > 100

    masked = apply_continuous_polygon_mask(bgr_rubric, rng=np.random.default_rng(77), waviness=1.2)
    # Must add authentic black exterior polygon wedges along top/bottom
    assert float((masked.max(axis=2) <= 10).mean()) > 0.05
    # Zero red rubric pixels clipped to black!
    clipped_red = (masked[red_ink].max(axis=1) <= 15).mean()
    assert float(clipped_red) < 0.02


def test_seamless_splice_modes_and_tone_harmonization():
    left_host, _ = _make_mock_line(w=180, paper_bgr=(215, 222, 228), add_kraken_mask=True, seed=10)
    synth_patch, _ = _make_mock_line(w=96, paper_bgr=(170, 194, 212), add_kraken_mask=False, seed=11)
    right_host, _ = _make_mock_line(w=180, paper_bgr=(182, 202, 218), add_kraken_mask=True, seed=12)

    # 1. Mode "inpaint": eliminates all exterior black masks and harmonizes paper tone
    out_inp, meta_inp = seamless_splice_line(
        [left_host, synth_patch, right_host],
        blend_px=10,
        polygon_mode="inpaint",
        harmonize_paper=True,
        rng=np.random.default_rng(101),
    )
    assert meta_inp["applied_mode"] == "inpaint"
    assert meta_inp["input_had_mask"] is True
    assert float((out_inp.max(axis=2) <= 10).mean()) < 0.005

    # Verify tone harmonization reduced paper brightness gap between left and middle sections
    p_left = np.percentile(out_inp[:, :120].reshape(-1, 3), 78, axis=0)
    p_mid = np.percentile(out_inp[:, 180:250].reshape(-1, 3), 78, axis=0)
    assert float(np.linalg.norm(p_left - p_mid)) < 26.0

    # 2. Mode "continuous_mask": applies ONE continuous Kraken polygon mask spanning left+mid+right!
    out_uni, meta_uni = seamless_splice_line(
        [left_host, synth_patch, right_host],
        blend_px=10,
        polygon_mode="continuous_mask",
        harmonize_paper=True,
        rng=np.random.default_rng(102),
    )
    assert meta_uni["applied_mode"] == "continuous_mask"
    ext_uni = detect_polygon_mask_exterior(out_uni)
    # Exterior mask must span across left, middle (spliced!), AND right regions — zero abrupt cutout at splice!
    w_tot = out_uni.shape[1]
    assert float(ext_uni[:, : w_tot // 3].mean()) > 0.03
    assert float(ext_uni[:, w_tot // 3 : 2 * w_tot // 3].mean()) > 0.03
    assert float(ext_uni[:, 2 * w_tot // 3 :].mean()) > 0.03

    # 3. Drop-in wrapper `seamless_feather_concat` works directly with `"auto"` and unmasked strips
    unmasked_a, _ = _make_mock_line(w=140, add_kraken_mask=False, seed=20)
    unmasked_b, _ = _make_mock_line(w=100, add_kraken_mask=False, seed=21)
    auto_clean = seamless_feather_concat([unmasked_a, unmasked_b], polygon_mode="auto", rng=np.random.default_rng(22))
    assert auto_clean.shape[0] == unmasked_a.shape[0]
    assert float((auto_clean.max(axis=2) <= 10).mean()) < 0.005

    # 4. Harmonize helper preserves strip count and shapes
    harm = harmonize_strip_tones([left_host, synth_patch, right_host], anchor_idx=0, strength=0.75)
    assert len(harm) == 3 and harm[1].shape == synth_patch.shape
