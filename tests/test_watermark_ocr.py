"""Tests for OCR-only transient watermark detection & suppression (`watermark_ocr.py`)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from rediscover.ocr.preprocess import (
    OCR_ONLY_WATERMARK_NOTICE,
    PREPROCESS_RECIPES,
    detect_and_suppress_single_page_watermark_for_ocr,
    estimate_multipage_watermark_template,
    inspect_pdf_overlay_watermark,
    iter_pdf_primary_pages_for_ocr,
    render_enhanced_array,
    suppress_watermark_from_template,
    transient_ocr_watermark_view,
)


def _make_aged_manuscript_page(seed: int, h: int = 420, w: int = 320) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic warm-paper manuscript page with random dark brown handwriting strokes.

    Returns `(page_bgr, ink_mask_bool)`.
    """
    rng = np.random.default_rng(seed)
    # Warm cream/parchment base (BGR: warm yellow-tan) with gentle illumination gradient
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 8.0 * np.sin(xx / w * np.pi) + 6.0 * np.cos(yy / h * np.pi)
    paper = np.zeros((h, w, 3), dtype=np.float32)
    paper[:, :, 0] = 186.0 + grad  # B
    paper[:, :, 1] = 212.0 + grad  # G
    paper[:, :, 2] = 228.0 + grad  # R
    paper += rng.normal(0.0, 2.2, size=(h, w, 3)).astype(np.float32)
    page = np.clip(paper, 0, 255).astype(np.uint8)

    ink_mask = np.zeros((h, w), dtype=np.uint8)
    # Draw varying dark iron-gall lines at slightly randomized y offsets per page
    y_shift = int(rng.integers(-12, 13))
    for row in range(6):
        y = 55 + row * 56 + y_shift
        if 20 < y < h - 20:
            txt = f"Doc{seed}-L{row} {rng.integers(100, 999)} Traunkirchen"
            cv2.putText(ink_mask, txt, (22 + int(rng.integers(0, 15)), y), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.52, 255, 1, cv2.LINE_AA)

    ink_bool = ink_mask > 80
    # Iron-gall brown-black ink (BGR)
    page[ink_bool] = np.array([38, 48, 64], dtype=np.uint8)
    return page, ink_bool


def _apply_seal_watermark(
    page: np.ndarray,
    *,
    color_bgr: tuple[int, int, int] = (140, 140, 140),
    alpha: float = 0.28,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite a centered semi-transparent library seal overlay onto `page`."""
    h, w = page.shape[:2]
    wm_mask = np.zeros((h, w), dtype=np.uint8)
    center = (w // 2, h // 2)
    cv2.ellipse(wm_mask, center, (int(w * 0.36), int(h * 0.16)), 0, 0, 360, 255, 8)
    cv2.ellipse(wm_mask, center, (int(w * 0.28), int(h * 0.11)), 0, 0, 360, 255, 4)
    cv2.putText(wm_mask, "ARCHIVE SEAL", (w // 2 - 92, h // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.72, 255, 3, cv2.LINE_AA)

    a = (wm_mask.astype(np.float32) / 255.0) * float(alpha)
    col = np.array(color_bgr, dtype=np.float32)[None, None, :]
    comp = page.astype(np.float32) * (1.0 - a[:, :, None]) + col * a[:, :, None]
    return np.clip(comp, 0, 255).astype(np.uint8), wm_mask > 128


def test_rights_notice_is_prominent_and_wired_into_preprocess():
    assert "watermark_suppress" in PREPROCESS_RECIPES
    assert "NOT" in OCR_ONLY_WATERMARK_NOTICE.upper()
    assert "OCR" in OCR_ONLY_WATERMARK_NOTICE.upper()
    assert "RIGHTS" in OCR_ONLY_WATERMARK_NOTICE.upper()


def test_multipage_template_detects_and_suppresses_grey_seal_while_preserving_ink():
    clean_pages = []
    watermarked_pages = []
    ink_masks = []
    wm_mask = None

    for s in range(9):
        clean, ink = _make_aged_manuscript_page(seed=100 + s)
        wm, wm_mask = _apply_seal_watermark(clean, color_bgr=(135, 135, 135), alpha=0.30)
        clean_pages.append(clean)
        watermarked_pages.append(wm)
        ink_masks.append(ink)

    tmpl = estimate_multipage_watermark_template(watermarked_pages, template_max_dim=420)
    assert tmpl.report.detected is True
    assert tmpl.report.method == "multipage_median_template"
    assert tmpl.report.confidence >= 0.45
    assert 0.01 <= tmpl.report.area_ratio <= 0.40

    suppressed, prov = suppress_watermark_from_template(watermarked_pages[0], tmpl)
    assert prov["ocr_watermark_suppressed"] is True
    assert "RIGHTS" in prov["rights_notice"].upper()

    # Check watermark removal accuracy on non-ink paper pixels inside the seal
    paper_wm = wm_mask & (~ink_masks[0])
    err_before = float(np.mean(np.abs(watermarked_pages[0][paper_wm].astype(np.float32) - clean_pages[0][paper_wm].astype(np.float32))))
    err_after = float(np.mean(np.abs(suppressed[paper_wm].astype(np.float32) - clean_pages[0][paper_wm].astype(np.float32))))
    assert err_after < err_before * 0.40, f"Expected >=60% watermark error reduction (before={err_before:.2f}, after={err_after:.2f})"

    # Check dark ink preservation (ink must remain clearly dark, not washed out)
    ink_luma_clean = float(np.mean(clean_pages[0][ink_masks[0]]))
    ink_luma_after = float(np.mean(suppressed[ink_masks[0]]))
    assert ink_luma_after < ink_luma_clean + 25.0


def test_multipage_template_handles_bright_white_watermark():
    clean_pages = []
    watermarked_pages = []
    wm_mask = None
    for s in range(8):
        clean, _ink = _make_aged_manuscript_page(seed=200 + s)
        wm, wm_mask = _apply_seal_watermark(clean, color_bgr=(255, 255, 255), alpha=0.45)
        clean_pages.append(clean)
        watermarked_pages.append(wm)

    tmpl = estimate_multipage_watermark_template(watermarked_pages, template_max_dim=420)
    assert tmpl.report.detected is True

    suppressed, _prov = suppress_watermark_from_template(watermarked_pages[0], tmpl)
    err_before = float(np.mean(np.abs(watermarked_pages[0][wm_mask].astype(np.float32) - clean_pages[0][wm_mask].astype(np.float32))))
    err_after = float(np.mean(np.abs(suppressed[wm_mask].astype(np.float32) - clean_pages[0][wm_mask].astype(np.float32))))
    assert err_after < err_before * 0.50


def test_multipage_template_has_zero_false_positives_on_clean_pages():
    clean_pages = [_make_aged_manuscript_page(seed=300 + s)[0] for s in range(8)]
    tmpl = estimate_multipage_watermark_template(clean_pages, template_max_dim=420)
    assert tmpl.report.detected is False
    out, prov = suppress_watermark_from_template(clean_pages[0], tmpl)
    assert prov["ocr_watermark_suppressed"] is False
    assert np.array_equal(out, clean_pages[0])


def test_single_page_neutral_overlay_detection_and_clean_safety():
    clean, ink = _make_aged_manuscript_page(seed=401)
    # Clean page must pass through untouched
    out_clean, rep_clean = detect_and_suppress_single_page_watermark_for_ocr(clean)
    assert rep_clean.detected is False
    assert np.array_equal(out_clean, clean)

    # Neutral-grey semi-transparent seal on warm aged paper should be detected & suppressed
    wm, wm_mask = _apply_seal_watermark(clean, color_bgr=(138, 138, 138), alpha=0.35)
    out_wm, rep_wm = detect_and_suppress_single_page_watermark_for_ocr(wm)
    assert rep_wm.detected is True
    assert rep_wm.method == "single_page_neutral_overlay"
    paper_wm = wm_mask & (~ink)
    err_before = float(np.mean(np.abs(wm[paper_wm].astype(np.float32) - clean[paper_wm].astype(np.float32))))
    err_after = float(np.mean(np.abs(out_wm[paper_wm].astype(np.float32) - clean[paper_wm].astype(np.float32))))
    assert err_after < err_before * 0.65

    # Wired recipe works via render_enhanced_array too
    via_recipe = render_enhanced_array(wm, recipe="watermark_suppress")
    assert via_recipe.shape == wm.shape


def test_transient_context_manager_auto_deletes_temp_file():
    clean, _ = _make_aged_manuscript_page(seed=501)
    wm, _ = _apply_seal_watermark(clean, color_bgr=(138, 138, 138), alpha=0.35)
    seen_path: Path | None = None
    with transient_ocr_watermark_view(wm) as (tmp_png, prov):
        seen_path = tmp_png
        assert tmp_png.exists()
        assert prov["ocr_watermark_suppressed"] is True
        assert "RIGHTS" in prov["rights_notice"].upper()
    assert seen_path is not None and not seen_path.exists()


def test_tier0_pdf_overlay_inspection_on_sample_if_present():
    sample_pdf = Path("data/scans/ursula_rohrweck/118-A-1_1a-opt.pdf")
    if not sample_pdf.exists():
        pytest.skip("Local Pannonhalma sample PDF not present")
    rep = inspect_pdf_overlay_watermark(sample_pdf)
    assert rep.detected is True
    assert rep.method == "pdf_overlay_layer"
    assert rep.pages_sampled == 46
    pages = list(iter_pdf_primary_pages_for_ocr(sample_pdf, page_indices=[2]))
    assert len(pages) == 1
    pnum, bgr, _ = pages[0]
    assert pnum == 3
    assert bgr.ndim == 3 and bgr.shape[2] == 3 and bgr.shape[0] > 800
