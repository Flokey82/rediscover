"""Unit & real-scan regression tests for footer-bar stripping, 90/180-deg docket detection, and wide-spacing line merging."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from rediscover.ocr.layout import (
    detect_sparse_docket_rotation,
    rotate_image_90k,
    strip_institutional_footer_bar,
)
from rediscover.ocr.reading_order import merge_collinear_single_column_lines


def test_strip_institutional_footer_bar_synthetic_and_no_false_positives() -> None:
    rng = np.random.default_rng(7)
    # 1. Parchment page with dark scanner border + flat gray synthetic digital library footer
    h, w = 1000, 720
    img = np.clip(rng.normal(205, 14, size=(h, w, 3)), 0, 255).astype(np.uint8)
    img[910:945, :] = np.clip(rng.normal(24, 5, size=(35, w, 3)), 0, 255).astype(np.uint8)
    img[945:, :] = (168, 168, 168)
    cv2.putText(img, "UNIVERSITAETS-BIBLIOTHEK", (160, 980), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)

    cropped, info = strip_institutional_footer_bar(img)
    assert info["stripped"] is True
    assert 935 <= info["cut_y"] <= 948
    assert cropped.shape[0] == info["cut_y"]

    # 2. Clean parchment scan with organic paper + dark border at bottom (no synthetic footer!)
    clean = np.clip(rng.normal(205, 14, size=(h, w, 3)), 0, 255).astype(np.uint8)
    clean[960:, :] = np.clip(rng.normal(22, 6, size=(40, w, 3)), 0, 255).astype(np.uint8)
    cropped2, info2 = strip_institutional_footer_bar(clean)
    assert info2["stripped"] is False
    assert cropped2.shape[0] == h

    # 3. Clean uniform bright modern paper (no seam above bottom) must NOT be falsely cropped
    flat_paper = np.full((h, w, 3), (225, 225, 225), dtype=np.uint8)
    cropped3, info3 = strip_institutional_footer_bar(flat_paper)
    assert info3["stripped"] is False
    assert cropped3.shape[0] == h


def test_strip_institutional_footer_bar_on_real_wild_scans_when_present() -> None:
    pos_paths = [
        Path("data/scans/diverse_stress_pilot/heidelberg_cpg_226_15c_arzneibuch.jpg"),
        Path("data/scans/diverse_stress_pilot/vat_glagolitic_borg_ill_4.jpg"),
        Path("data/scans/diverse_stress_pilot/vat_coptic_copt61.jpg"),
    ]
    neg_paths = [
        Path("data/scans/diverse_stress_pilot/onb_fugger_1580_c0025.jpg"),
        Path("data/scans/diverse_stress_pilot/wbr_3010393.jpg"),
        Path("data/scans/diverse_stress_pilot/wellcome_b20295339_body.jpg"),
        Path("data/scans/diverse_stress_pilot/ecodices_csg758_lat_ohg.jpg"),
    ]
    for p in pos_paths:
        if p.exists():
            _, info = strip_institutional_footer_bar(cv2.imread(str(p)))
            assert info["stripped"] is True, f"Expected footer strip on {p.name}, got {info}"
    for p in neg_paths:
        if p.exists():
            _, info = strip_institutional_footer_bar(cv2.imread(str(p)))
            assert info["stripped"] is False, f"Unexpected false-positive footer strip on {p.name}: {info}"


def test_detect_sparse_docket_rotation_synthetic_and_real() -> None:
    # 1. Synthetic 90-deg vertical docket block on cream sheet
    sheet = np.full((1200, 900, 3), (218, 224, 230), dtype=np.uint8)
    for x in range(560, 740, 28):
        cv2.line(sheet, (x, 380), (x, 820), (35, 30, 28), 4)
    det_v = detect_sparse_docket_rotation(sheet)
    assert det_v["is_rotated_90"] is True
    assert det_v["candidate_rotations"] == [90, 270]
    rot = rotate_image_90k(sheet, 90)
    assert rot.shape[:2] == (900, 1200)

    # 2. Normal upright letter page
    upright = np.full((1200, 900, 3), (218, 224, 230), dtype=np.uint8)
    for y in range(160, 1020, 42):
        cv2.line(upright, (140, y), (760, y), (35, 30, 28), 4)
    det_h = detect_sparse_docket_rotation(upright)
    assert det_h["is_rotated_90"] is False
    assert det_h["candidate_rotations"] == [0]

    # 3. Live ÖNB Cod. 8952 checks when cached locally
    for name in ("Cod_8952_1579_c0015.jpg", "Cod_8952_1579_c0037.jpg", "Cod_8952_1579_c0049.jpg"):
        p = Path("data/scans/austria_pilot/fuggerzeitungen") / name
        if p.exists():
            d = detect_sparse_docket_rotation(cv2.imread(str(p)))
            assert d["is_rotated_90"] is True, f"Expected 90-deg docket on {name}, got {d}"
    p_up = Path("data/scans/austria_pilot/fuggerzeitungen/Cod_8952_1579_c0042.jpg")
    if p_up.exists():
        d_up = detect_sparse_docket_rotation(cv2.imread(str(p_up)))
        assert d_up["is_rotated_90"] is False


def test_merge_collinear_single_column_lines_repairs_shattered_letter_and_guards_multicolumn() -> None:
    # Mimics Johann Strauss II (1855) shattered top line ("Liebster" | "Freund" | "Haslinger!")
    shattered = [
        {"text": "Liebster", "bbox": [180, 210, 420, 275], "confidence": 0.90},
        {"text": "Freund", "bbox": [490, 214, 710, 278], "confidence": 0.84},
        {"text": "Haslinger!", "bbox": [780, 206, 1140, 272], "confidence": 0.88},
        {"text": "Ich sah zu meinem Erstaunen", "bbox": [150, 325, 1180, 390], "confidence": 0.92},
    ]
    res = merge_collinear_single_column_lines(shattered, page_w=1600, layout_mode="single_column", rtl=False)
    assert res["final_count"] == 2
    assert res["merged_count"] == 2
    assert res["lines"][0]["text"] == "Liebster Freund Haslinger!"
    assert res["lines"][0]["bbox"] == [180, 206, 1140, 278]
    assert res["lines"][1]["text"] == "Ich sah zu meinem Erstaunen"

    # Guard: must NEVER merge when layout_mode is multi_column or frame_catena
    mc = merge_collinear_single_column_lines(shattered, page_w=1600, layout_mode="multi_column", rtl=False)
    assert mc["merged_count"] == 0
    assert mc["final_count"] == 4
