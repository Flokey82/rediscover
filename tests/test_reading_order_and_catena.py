"""Unit tests for Frame-Catena synthetic layouts, tight region polygons, and reading-order repair."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from rediscover.ocr.preprocess import detect_line_strikethrough, detect_vertical_table_rules
from rediscover.ocr.reading_order import build_ruled_table_from_lines, repair_page_reading_order
from rediscover.ocr.schema import OcrDocument, OcrLine, OcrPage
from rediscover.ocr.synth_lab.layout_synth import (
    LAYOUT_TEMPLATES,
    LineSample,
    compute_tight_region_polygon,
    synthesize_layout_page,
)


def _make_pool(n: int = 8) -> list[LineSample]:
    pool: list[LineSample] = []
    texts = [
        "In principio erat verbum et verbum erat apud Deum",
        "Accipe cinnabaris uncias duas cum melle optimo",
        "Hec est causa capituli praesentis de cena domini",
        "Consuetudinem talem non habemus neque ecclesiae Dei",
    ]
    for i in range(n):
        txt = texts[i % len(texts)]
        img = np.full((56, 540, 3), (240, 236, 228), dtype=np.uint8)
        cv2.putText(img, txt[:42], (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (32, 30, 28), 2, cv2.LINE_AA)
        pool.append(LineSample(image_bgr=img, text=txt, source_id=f"s_{i}"))
    return pool


def test_frame_catena_inset_variants_non_overlapping_and_cover_all_lines() -> None:
    assert "frame_catena_inset" in LAYOUT_TEMPLATES
    pool = _make_pool()

    # seeds 0 (C-wrap LTR), 3 (C-wrap RTL), 1 (L-wrap LTR), 2 (Pi-wrap)
    for seed in (0, 1, 2, 3):
        canvas, regions = synthesize_layout_page(pool, "frame_catena_inset", width=1100, height=1500, seed=seed)
        assert canvas.shape == (1500, 1100, 3)
        rtypes = [r["region_type"] for r in regions]
        assert "CatenaFrameZone" in rtypes
        assert "MainZone" in rtypes

        # Verify every placed line center falls inside its parent region polygon
        for reg in regions:
            poly_arr = np.asarray(reg["polygon"], dtype=np.float32).reshape(-1, 1, 2)
            assert len(reg["polygon"]) >= 4
            for ln in reg["lines"]:
                lp = ln["polygon"]
                cx = float(sum(p[0] for p in lp)) / len(lp)
                cy = float(sum(p[1] for p in lp)) / len(lp)
                assert cv2.pointPolygonTest(poly_arr, (cx, cy), True) >= -10.0

        # Verify CatenaFrameZone and MainZone masks do NOT overlap
        h, w = canvas.shape[:2]
        frame_mask = np.zeros((h, w), dtype=np.uint8)
        main_mask = np.zeros((h, w), dtype=np.uint8)
        for reg in regions:
            pts = np.asarray(reg["polygon"], dtype=np.int32)
            if reg["region_type"] == "CatenaFrameZone":
                cv2.fillPoly(frame_mask, [pts], 255)
            elif reg["region_type"] == "MainZone":
                cv2.fillPoly(main_mask, [pts], 255)
        overlap_px = int(np.count_nonzero((frame_mask > 0) & (main_mask > 0)))
        assert overlap_px == 0, f"Seed {seed}: CatenaFrameZone and MainZone overlap by {overlap_px} px"


def test_repair_reading_order_frame_catena_ltr_with_marginal_numerals_and_speck() -> None:
    # Simulate Kraken output on a Byzantine C-wrap catena where:
    #   - marginal numerals were hoisted to lines 2-3 (splitting top lines 1 and 4!)
    #   - inset lemma was spliced between left column and bottom full-width band
    #   - a tiny low-conf supralinear speck sits above inset line 2
    lines = [
        {"text": "Top line 1 ends with a-", "conf": 0.95, "bbox": [260, 200, 1180, 245]},
        {"text": "66", "conf": 0.62, "bbox": [180, 310, 210, 350]},  # hoisted marginal numeral for top line 3!
        {"text": "67", "conf": 0.58, "bbox": [180, 480, 212, 520]},  # hoisted marginal numeral for left col line 1!
        {"text": "nankēn top line 2", "conf": 0.96, "bbox": [260, 255, 1190, 300]},
        {"text": "Top line 3 scholion", "conf": 0.94, "bbox": [260, 310, 1170, 355]},
        # Left narrow commentary column (5 tight lines)
        {"text": "Left catena 1", "conf": 0.96, "bbox": [260, 480, 560, 520]},
        {"text": "Left catena 2", "conf": 0.97, "bbox": [260, 528, 555, 568]},
        {"text": "Left catena 3", "conf": 0.97, "bbox": [260, 576, 562, 616]},
        {"text": "Left catena 4", "conf": 0.96, "bbox": [260, 624, 550, 664]},
        {"text": "Left catena 5", "conf": 0.95, "bbox": [260, 672, 558, 712]},
        # Right larger inset biblical lemma spliced in the middle!
        {"text": "Biblical lemma 1", "conf": 0.98, "bbox": [720, 500, 1200, 560]},
        {"text": "⁛⁛", "conf": 0.35, "bbox": [730, 562, 744, 590]},  # supralinear speck
        {"text": "Biblical lemma 2", "conf": 0.97, "bbox": [720, 580, 1210, 640]},
        {"text": "Biblical lemma 3", "conf": 0.98, "bbox": [720, 660, 1195, 720]},
        # Bottom full-width catena band + short final tail line
        {"text": "Bottom catena 1", "conf": 0.96, "bbox": [260, 800, 1185, 845]},
        {"text": "Bottom catena 2", "conf": 0.95, "bbox": [260, 855, 1160, 900]},
        {"text": "Bottom tail.", "conf": 0.94, "bbox": [260, 910, 540, 955]},
    ]
    ro = repair_page_reading_order(lines, page_size=(1400, 1400), rtl=False)

    assert ro["layout_mode"] == "frame_catena"
    assert ro["marginal_reattached"] == 2
    assert ro["supralinear_filtered"] == 1
    assert len(ro["streams"]) == 2

    s_frame, s_inset = ro["streams"]
    assert s_frame["zone_role"] == "catena_frame"
    assert s_inset["zone_role"] == "inset_lemma"

    frame_texts = s_frame["text"].splitlines()
    # Top line 1 MUST flow directly into Top line 2 (unbroken word!)
    assert frame_texts[0] == "Top line 1 ends with a-"
    assert frame_texts[1] == "nankēn top line 2"
    # Marginal numeral 66 is anchored right before Top line 3
    assert frame_texts[2] == "66"
    assert frame_texts[3] == "Top line 3 scholion"
    # Marginal numeral 67 is anchored right before Left catena 1
    assert frame_texts[4] == "67"
    assert frame_texts[5] == "Left catena 1"
    # Bottom full-width band + short tail stay inside the continuous catena stream!
    assert frame_texts[-3:] == ["Bottom catena 1", "Bottom catena 2", "Bottom tail."]

    # Inset biblical lemma is completely unbroken and clean of the speck
    assert s_inset["text"].splitlines() == ["Biblical lemma 1", "Biblical lemma 2", "Biblical lemma 3"]
    assert len(ro["apparatus_marks"]) == 1
    assert ro["apparatus_marks"][0]["text"] == "⁛⁛"


def test_repair_reading_order_frame_catena_rtl_talmud() -> None:
    # Mirrored C-wrap (RTL): right narrow commentary column wraps left larger inset lemma
    lines = [
        {"text": "Top commentary 1", "conf": 0.95, "bbox": [160, 180, 1120, 220]},
        {"text": "Top commentary 2", "conf": 0.95, "bbox": [160, 230, 1120, 270]},
        # Left larger inset Mishnah/Talmud
        {"text": "Inset main 1", "conf": 0.97, "bbox": [180, 380, 640, 442]},
        {"text": "Inset main 2", "conf": 0.97, "bbox": [180, 462, 640, 524]},
        {"text": "Inset main 3", "conf": 0.97, "bbox": [180, 544, 640, 606]},
        # Right narrow tight commentary column
        {"text": "Right gloss 1", "conf": 0.95, "bbox": [780, 350, 1120, 388]},
        {"text": "Right gloss 2", "conf": 0.95, "bbox": [780, 398, 1120, 436]},
        {"text": "Right gloss 3", "conf": 0.95, "bbox": [780, 446, 1120, 484]},
        {"text": "Right gloss 4", "conf": 0.95, "bbox": [780, 494, 1120, 532]},
        {"text": "Right gloss 5", "conf": 0.95, "bbox": [780, 542, 1120, 580]},
        # Bottom full-width commentary
        {"text": "Bottom commentary 1", "conf": 0.95, "bbox": [160, 680, 1120, 720]},
    ]
    ro = repair_page_reading_order(lines, page_size=(1300, 1100), rtl=True)
    assert ro["layout_mode"] == "frame_catena"
    assert [s["zone_role"] for s in ro["streams"]] == ["catena_frame", "inset_lemma"]
    assert "Right gloss 1" in ro["streams"][0]["text"]
    assert "Bottom commentary 1" in ro["streams"][0]["text"]
    assert ro["streams"][1]["text"].splitlines() == ["Inset main 1", "Inset main 2", "Inset main 3"]


def test_repair_reading_order_noop_on_normal_single_column() -> None:
    lines = [
        {"text": f"Normal line {i}", "conf": 0.96, "bbox": [120, 100 + i * 70, 980, 150 + i * 70]}
        for i in range(10)
    ]
    ro = repair_page_reading_order(lines, page_size=(1100, 900), rtl=False)
    assert ro["layout_mode"] == "single_column"
    assert ro["reordered"] is False
    assert [ln["text"] for ln in ro["lines"]] == [f"Normal line {i}" for i in range(10)]


def test_ocr_document_roundtrip_preserves_region_and_zone_role(tmp_path: Path) -> None:
    doc = OcrDocument(
        doc_id="catena_test",
        title="Catena Test",
        pages=[
            OcrPage(
                page_num=1,
                image_path="folio_0001.jpg",
                text="Line A\nLine B",
                engine="kraken_warm_daemon",
                lines=[
                    OcrLine(text="Line A", confidence=0.95, bbox=[10, 10, 200, 40], region_id="catena_frame", zone_role="catena_frame"),
                    OcrLine(text="Line B", confidence=0.97, bbox=[300, 100, 600, 150], region_id="inset_lemma", zone_role="inset_lemma"),
                ],
            )
        ],
    )
    out = doc.save(tmp_path / "catena.ocr.json")
    loaded = OcrDocument.load(out)
    assert loaded.pages[0].lines[0].region_id == "catena_frame"
    assert loaded.pages[0].lines[0].zone_role == "catena_frame"
    assert loaded.pages[0].lines[1].region_id == "inset_lemma"
    assert loaded.pages[0].lines[1].zone_role == "inset_lemma"


def test_six_new_flow_templates_generate_valid_regions_and_lines() -> None:
    pool = _make_pool(12)
    new_tmpls = (
        ("three_column_codex_and_list", (0, 1, 2)),
        ("synoptic_mixed_orient_table", (10,)),
        ("tapered_colophon_and_goblet", (0, 1)),
        ("diagram_and_cartouche_wrap", (0, 1)),
        ("asymmetric_bifolium_and_strip_ruler", (0, 1)),
        ("diagonal_hashiya_margins", (7,)),
    )
    for tmpl, seeds in new_tmpls:
        assert tmpl in LAYOUT_TEMPLATES
        for seed in seeds:
            canvas, regions = synthesize_layout_page(pool, tmpl, width=1000, height=1400, seed=seed)
            assert canvas.shape == (1400, 1000, 3)
            assert len(regions) >= 1
            total_lines = sum(len(r["lines"]) for r in regions)
            assert total_lines >= 6, f"{tmpl} seed={seed} produced only {total_lines} lines"
            for r in regions:
                assert len(r["polygon"]) >= 3
                for ln in r["lines"]:
                    assert len(ln["baseline"]) >= 2
                    assert len(ln["polygon"]) >= 3


def test_repair_reading_order_three_column_codex_rtl_and_ltr() -> None:
    # 3 narrow columns interleaved row-by-row (simulating naive top-to-bottom output)
    lines = []
    for row in range(6):
        y0, y1 = 120 + row * 70, 162 + row * 70
        lines.append({"text": f"Left {row}", "conf": 0.95, "bbox": [80, y0, 340, y1]})
        lines.append({"text": f"Mid {row}", "conf": 0.95, "bbox": [420, y0, 680, y1]})
        lines.append({"text": f"Right {row}", "conf": 0.95, "bbox": [760, y0, 1020, y1]})

    ro_ltr = repair_page_reading_order(lines, page_size=(1100, 800), rtl=False)
    assert ro_ltr["layout_mode"] == "multi_column"
    assert len(ro_ltr["streams"]) == 3
    assert ro_ltr["streams"][0]["text"].splitlines()[0] == "Left 0"
    assert ro_ltr["streams"][1]["text"].splitlines()[0] == "Mid 0"
    assert ro_ltr["streams"][2]["text"].splitlines()[0] == "Right 0"

    ro_rtl = repair_page_reading_order(lines, page_size=(1100, 800), rtl=True)
    assert ro_rtl["layout_mode"] == "multi_column"
    assert len(ro_rtl["streams"]) == 3
    assert ro_rtl["streams"][0]["text"].splitlines()[0] == "Right 0"
    assert ro_rtl["streams"][1]["text"].splitlines()[0] == "Mid 0"
    assert ro_rtl["streams"][2]["text"].splitlines()[0] == "Left 0"


def test_repair_reading_order_prose_above_three_columns() -> None:
    # St. Gallen CSG 751 style: full-width prose top -> 3 unruled glossary columns below -> wide footer
    lines = [
        {"text": f"Prose {i}", "conf": 0.96, "bbox": [100, 100 + i * 58, 1020, 142 + i * 58]}
        for i in range(4)
    ]
    for row in range(5):
        y0, y1 = 420 + row * 56, 458 + row * 56
        lines.append({"text": f"ColA {row}", "conf": 0.94, "bbox": [100, y0, 350, y1]})
        lines.append({"text": f"ColB {row}", "conf": 0.94, "bbox": [430, y0, 680, y1]})
        lines.append({"text": f"ColC {row}", "conf": 0.94, "bbox": [760, y0, 1010, y1]})
    lines.append({"text": "ALPHA BETA GAMMA FOOTER", "conf": 0.95, "bbox": [110, 760, 990, 825]})

    ro = repair_page_reading_order(lines, page_size=(1120, 900), rtl=False)
    assert ro["layout_mode"] == "prose_and_columns"
    assert [s["zone_role"] for s in ro["streams"]] == ["prose_top", "column_1", "column_2", "column_3", "prose_bottom"]
    assert ro["streams"][0]["text"].splitlines() == ["Prose 0", "Prose 1", "Prose 2", "Prose 3"]
    assert ro["streams"][1]["text"].splitlines()[0] == "ColA 0"
    assert ro["streams"][2]["text"].splitlines()[0] == "ColB 0"
    assert ro["streams"][3]["text"].splitlines()[0] == "ColC 0"
    assert ro["streams"][4]["text"].splitlines() == ["ALPHA BETA GAMMA FOOTER"]


def test_repair_reading_order_separates_outer_margin_rubrics_from_main_prose() -> None:
    # Mirrors 118-G-12 p.127: dominant main body column (x=220..1160) with left-margin rubric
    # headings (x=65..185) interleaved mid-sentence by raw Kraken topological order.
    lines = [
        {"text": "Body line 1 starts the paragraph", "conf": 0.95, "bbox": [220, 120, 1140, 165]},
        {"text": "Body line 2 continues with appo-", "conf": 0.95, "bbox": [220, 175, 1150, 220]},
        {"text": "Particula S. C.", "conf": 0.91, "bbox": [65, 225, 185, 260]},  # left margin rubric 1
        {"text": "site unde statim a fine concionis", "conf": 0.96, "bbox": [220, 230, 1130, 275]},
        {"text": "allata Roma", "conf": 0.90, "bbox": [65, 270, 180, 305]},  # left margin rubric 2
        {"text": "Body line 4 continues smoothly", "conf": 0.95, "bbox": [220, 285, 1145, 330]},
        {"text": "Body line 5 discusses missions", "conf": 0.95, "bbox": [220, 340, 1120, 385]},
        {"text": "Lues pecorum.", "conf": 0.92, "bbox": [65, 395, 182, 430]},  # left margin rubric 3
        {"text": "Body line 6 describes cattle plague", "conf": 0.96, "bbox": [220, 395, 1155, 440]},
        {"text": "Body line 7 closes the chapter.", "conf": 0.96, "bbox": [220, 450, 1110, 495]},
    ]
    ro = repair_page_reading_order(lines, page_size=(1260, 1800), rtl=False)
    assert ro["layout_mode"] == "main_with_marginalia"
    assert ro["marginalia_separated"] == 3
    assert [s["zone_role"] for s in ro["streams"]] == ["main", "marginalia_left"]
    # Main prose must be 100% unbroken by left-margin rubrics!
    main_lines = ro["streams"][0]["text"].splitlines()
    assert len(main_lines) == 7
    assert main_lines[1] == "Body line 2 continues with appo-"
    assert main_lines[2] == "site unde statim a fine concionis"
    # Left-margin rubrics stay grouped in top-to-bottom order in their own stream
    assert ro["streams"][1]["text"].splitlines() == ["Particula S. C.", "allata Roma", "Lues pecorum."]


def test_repair_reading_order_filters_facing_page_spine_stubs() -> None:
    # Mirrors 118-G-12 p.286: facing verso word endings clipped along the outer left 0..5% edge
    lines = [
        {"text": "de", "conf": 0.80, "bbox": [0, 200, 38, 240]},
        {"text": "llo", "conf": 0.78, "bbox": [2, 260, 44, 298]},
        {"text": "eche", "conf": 0.81, "bbox": [0, 320, 52, 358]},
        {"text": "deli", "conf": 0.79, "bbox": [1, 380, 46, 418]},
    ] + [
        {"text": f"Main codex line {i} in full prose", "conf": 0.96, "bbox": [110, 180 + i * 55, 1140, 222 + i * 55]}
        for i in range(8)
    ]
    ro = repair_page_reading_order(lines, page_size=(1260, 1800), rtl=False)
    assert ro["spine_stubs_filtered"] == 4
    assert len(ro["lines"]) == 8
    assert all("Main codex line" in ln["text"] for ln in ro["lines"])
    assert sum(1 for m in ro["apparatus_marks"] if m.get("zone_role") == "spine_edge_stub") == 4


def test_repair_reading_order_letter_header_and_signature_not_frame_catena() -> None:
    # Mirrors 118-A-1_1a p.3 (Jesuit letter): left-aligned salutation at top + 12 full-width
    # body lines in the middle + right-aligned signature at bottom must stay single_column!
    lines = [
        {"text": "Reverende in Christo Pater", "conf": 0.94, "bbox": [240, 110, 560, 150]},
        {"text": "1b", "conf": 0.85, "bbox": [760, 120, 840, 175]},
        {"text": "P. C.", "conf": 0.91, "bbox": [220, 170, 310, 205]},
    ] + [
        {"text": f"Letter body line {i} spanning full page width cleanly", "conf": 0.94, "bbox": [130, 230 + i * 48, 910, 268 + i * 48]}
        for i in range(12)
    ] + [
        {"text": "RVae", "conf": 0.88, "bbox": [240, 840, 340, 875]},
        {"text": "Servus in Christo", "conf": 0.93, "bbox": [700, 880, 910, 918]},
        {"text": "Ign. Querck", "conf": 0.92, "bbox": [720, 928, 900, 965]},
    ]
    ro = repair_page_reading_order(lines, page_size=(1000, 1280), rtl=False)
    assert ro["layout_mode"] == "single_column"
    assert len(ro["streams"]) == 1
    assert ro["lines"][0]["text"] == "Reverende in Christo Pater"
    assert ro["lines"][-1]["text"] == "Ign. Querck"


def test_detect_vertical_table_rules_synthetic_ledger_and_clean_prose() -> None:
    # Clean prose page without vertical lines -> returns []
    clean = np.full((600, 440, 3), (225, 222, 214), dtype=np.uint8)
    for y in range(60, 540, 36):
        cv2.putText(clean, "In hac expeditione ter aut quater", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (35, 35, 40), 1, cv2.LINE_AA)
    assert detect_vertical_table_rules(clean) == []

    # 3-column ruled roster with two strong vertical ink rules at x=0.22 and x=0.64
    ruled = clean.copy()
    cv2.line(ruled, (int(440 * 0.22), 40), (int(440 * 0.22), 560), (40, 40, 45), 3)
    cv2.line(ruled, (int(440 * 0.64), 40), (int(440 * 0.64), 560), (40, 40, 45), 3)
    rules = detect_vertical_table_rules(ruled)
    assert len(rules) == 2
    assert abs(rules[0] - 0.22) < 0.03
    assert abs(rules[1] - 0.64) < 0.03


def test_build_ruled_table_splits_merged_lines_across_vertical_rule() -> None:
    # Simulate a 2-column ruled roster (vertical rule at x=0.50 on 1000px page) where
    # Kraken merged row 1 into a single wide line spanning across x=500, while row 2 was separate.
    lines = [
        {
            "text": "P. Joannes Miller 1625 P. Franciscus Pfliegl 1729",
            "bbox": [60, 120, 920, 160],
            "words": [
                {"text": "P.", "bbox": [60, 120, 85, 160]},
                {"text": "Joannes", "bbox": [95, 120, 210, 160]},
                {"text": "Miller", "bbox": [220, 120, 310, 160]},
                {"text": "1625", "bbox": [380, 120, 460, 160]},
                {"text": "P.", "bbox": [530, 120, 555, 160]},
                {"text": "Franciscus", "bbox": [565, 120, 710, 160]},
                {"text": "Pfliegl", "bbox": [720, 120, 810, 160]},
                {"text": "1729", "bbox": [840, 120, 920, 160]},
            ],
        },
        {"text": "P. Christoph Lochner 1629", "bbox": [60, 175, 460, 215], "words": []},
        {"text": "P. Franciscus Stumph 1730", "bbox": [530, 178, 920, 218], "words": []},
    ]
    tbl = build_ruled_table_from_lines(lines, rule_xs_norm=[0.50], page_w=1000)
    assert tbl["is_table"] is True
    assert tbl["n_cols"] == 2
    assert len(tbl["rows"]) == 2
    assert tbl["rows"][0] == ["P. Joannes Miller 1625", "P. Franciscus Pfliegl 1729"]
    assert tbl["rows"][1] == ["P. Christoph Lochner 1629", "P. Franciscus Stumph 1730"]
    assert "| P. Joannes Miller 1625 | P. Franciscus Pfliegl 1729 |" in tbl["markdown"]


def test_detect_line_strikethrough_vs_underline_and_normal_text() -> None:
    canvas = np.full((240, 420, 3), (222, 218, 206), dtype=np.uint8)
    # Row 1 (y=20..65): normal handwritten text (NO strikethrough)
    cv2.putText(canvas, "Dimudis abbatissa nre", (20, 52), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.7, (42, 46, 56), 2, cv2.LINE_AA)
    r_normal = detect_line_strikethrough(canvas, [15, 20, 380, 65])
    assert r_normal["is_strikethrough"] is False

    # Row 2 (y=90..135): underlined date/name (line at bottom ~86% height -> MUST NOT trigger strikethrough!)
    cv2.putText(canvas, "10 Martii Wilburgis", (20, 120), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.7, (42, 46, 56), 2, cv2.LINE_AA)
    cv2.line(canvas, (18, 129), (340, 129), (42, 46, 56), 2)
    r_under = detect_line_strikethrough(canvas, [15, 90, 380, 135])
    assert r_under["is_strikethrough"] is False

    # Row 3 (y=160..205): crossed-out text (horizontal pen stroke right through vertical mid-band!)
    cv2.putText(canvas, "de saiten stetten", (20, 192), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.7, (42, 46, 56), 2, cv2.LINE_AA)
    cv2.line(canvas, (18, 181), (340, 183), (38, 42, 52), 2)
    r_strike = detect_line_strikethrough(canvas, [15, 160, 380, 205])
    assert r_strike["is_strikethrough"] is True


def test_repair_reading_order_splits_gutter_bridged_margin_line() -> None:
    # Mirrors 118-A-1_3 p.42: main column (x=50..620) + right margin gloss (x=760..1180)
    # where one line bridged across the 140px gutter between main column and right margin.
    lines = [
        {"text": f"Main prose entry line {i} in left block", "conf": 0.93, "bbox": [50, 100 + i * 50, 610, 140 + i * 50], "words": []}
        for i in range(6)
    ] + [
        {
            "text": "Arnoldus Haydenreick dieser scheinet * herr Hohenegg fol 186",
            "conf": 0.90,
            "bbox": [50, 400, 1170, 440],
            "words": [
                {"text": "Arnoldus", "bbox": [50, 400, 180, 440], "conf": 0.92},
                {"text": "Haydenreick", "bbox": [195, 400, 360, 440], "conf": 0.90},
                {"text": "dieser", "bbox": [375, 400, 460, 440], "conf": 0.91},
                {"text": "scheinet", "bbox": [472, 400, 585, 440], "conf": 0.90},
                {"text": "*", "bbox": [598, 400, 615, 440], "conf": 0.88},
                # 145px gutter gap!
                {"text": "herr", "bbox": [760, 400, 830, 440], "conf": 0.89},
                {"text": "Hohenegg", "bbox": [845, 400, 1010, 440], "conf": 0.88},
                {"text": "fol", "bbox": [1025, 400, 1080, 440], "conf": 0.90},
                {"text": "186", "bbox": [1095, 400, 1170, 440], "conf": 0.91},
            ],
        },
        {"text": "Erasmi Haydenreich von Bidenegh", "conf": 0.88, "bbox": [760, 450, 1160, 490], "words": []},
        {"text": "welcher Frauen Anna Zottin gemahl", "conf": 0.87, "bbox": [760, 500, 1165, 540], "words": []},
    ]
    ro = repair_page_reading_order(lines, page_size=(1260, 1800), rtl=False)
    assert ro["gutter_bridges_split"] == 1
    assert ro["layout_mode"] == "main_with_marginalia"
    assert [s["zone_role"] for s in ro["streams"]] == ["main", "marginalia_right"]
    assert "Arnoldus Haydenreick dieser scheinet *" in ro["streams"][0]["text"]
    assert "herr Hohenegg fol 186" not in ro["streams"][0]["text"]
    assert "herr Hohenegg fol 186" in ro["streams"][1]["text"]
