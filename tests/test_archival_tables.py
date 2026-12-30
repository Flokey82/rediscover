"""Unit tests for 2D Archival Table Reconstructor & Historical Currency Checksum."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from rediscover.ocr.tables import (
    detect_spanning_braces,
    parse_historical_amount,
    reconstruct_archival_table,
)


def test_parse_historical_amounts_lsd_and_bavarian():
    a1 = parse_historical_amount("67625 lt", system="lsd")
    assert a1 is not None
    assert (a1.major, a1.minor, a1.sub) == (67625, 0, 0)
    assert a1.subunits_total == 67625 * 240

    a2 = parse_historical_amount("887 ,, 16 9", system="lsd")
    assert a2 is not None
    assert (a2.major, a2.minor, a2.sub) == (887, 16, 9)
    assert a2.subunits_total == (887 * 20 + 16) * 12 + 9

    a3 = parse_historical_amount("1397..10..", system="lsd")
    assert a3 is not None
    assert (a3.major, a3.minor, a3.sub) == (1397, 10, 0)

    b1 = parse_historical_amount("14 fl 45 kr 3 pf", system="bavarian_fl")
    assert b1 is not None
    assert (b1.major, b1.minor, b1.sub) == (14, 45, 3)
    assert b1.subunits_total == (14 * 60 + 45) * 4 + 3


def test_french_cargo_ledger_with_spanning_brace_and_exact_lsd_checksum():
    """Replica of 18th-c. Prize Papers French sales statement with right-margin brace total."""
    page_w, page_h = 1200, 1200
    items = [
        ("306 bques vin Rouge", "67625 lt"),
        ("575 baril Farinne", "35515"),
        ("11 demy bariqs vin Blanc", "760"),
        ("412 btles Frontignan", "1397 ,, 10"),
        ("244 btles vin Blanc de graves", "548 ,, 5"),
        ("653 ¾ Fromage de gruyere", "887 ,, 16 9"),
        ("100 Caisses Savon", "7584 17 4"),
    ]
    # Exact sum in livres/sous/deniers (1 livre = 20 sous, 1 sou = 12 deniers):
    # livres = 67625 + 35515 + 760 + 1397 + 548 + 887 + 7584 = 114316
    # sous   = 10 + 5 + 16 + 17 = 48s (+ 1s from 13d = 49s -> +2 lt, 9s)
    # deniers= 9 + 4 = 13d -> +1s, 1d
    # Total  = 114318 lt 9s 1d
    lines = [
        {"text": "Estat De La vente que Jay Faite Jusques a ce Jour,", "bbox": [50, 20, 980, 72], "confidence": 0.96},
        {"text": "(L5A)", "bbox": [580, 82, 645, 118], "confidence": 0.90},
    ]
    for idx, (desc, amt) in enumerate(items):
        y0 = 150 + idx * 45
        lines.append({"text": desc, "bbox": [55, y0, 390, y0 + 30], "confidence": 0.95})
        lines.append({"text": amt, "bbox": [760, y0 + 2, 910, y0 + 31], "confidence": 0.94})
    # Isolated right-margin grand total next to spanning curly brace
    lines.append({"text": "114318 lt 9 / 1 d", "bbox": [985, 290, 1165, 325], "confidence": 0.92})

    res = reconstruct_archival_table(lines, page_w=page_w, page_h=page_h, currency_system="lsd")
    assert res.is_table is True
    assert res.n_cols == 2
    assert res.n_rows == len(items)
    assert len(res.header_lines) == 2
    assert "Estat De La vente" in res.header_lines[0]["text"]
    assert len(res.summary_totals) == 1
    assert res.summary_totals[0].text == "114318 lt 9 / 1 d"
    assert res.checksum is not None
    assert res.checksum["exact_match"] is True
    assert res.checksum["computed_formatted"] == "114318 lt 9s 1d"
    assert "EXACT MATCH" in res.markdown
    assert "row_idx,role," in res.csv_text


def test_ledger_checksum_catches_single_digit_htr_error():
    """Verify arithmetic self-check flags a digit typo + low-confidence cell."""
    page_w, page_h = 1000, 800
    lines = [
        {"text": "306 bques vin Rouge", "bbox": [40, 100, 360, 130], "confidence": 0.96},
        {"text": "67625", "bbox": [680, 100, 800, 130], "confidence": 0.96},
        {"text": "575 baril Farinne", "bbox": [40, 150, 360, 180], "confidence": 0.95},
        # Simulated HTR slip: 35513 instead of 35515 (low confidence)
        {"text": "35513", "bbox": [680, 150, 800, 180], "confidence": 0.72},
        {"text": "11 demy bariqs vin Blanc", "bbox": [40, 200, 360, 230], "confidence": 0.94},
        {"text": "760", "bbox": [680, 200, 800, 230], "confidence": 0.95},
        {"text": "Summa", "bbox": [40, 260, 160, 290], "confidence": 0.96},
        {"text": "103900", "bbox": [680, 260, 810, 290], "confidence": 0.97},
    ]
    res = reconstruct_archival_table(lines, page_w=page_w, page_h=page_h, currency_system="lsd")
    assert res.is_table is True
    assert res.checksum is not None
    assert res.checksum["exact_match"] is False
    assert res.checksum["delta_formatted"] == "-2 lt"
    assert any(sr["row_idx"] == 1 for sr in res.checksum["suspicious_rows"])


def test_dotted_leader_bridged_lines_split_into_columns():
    """Lines merged by BLLA across dotted leaders should split cleanly into 2 columns."""
    page_w, page_h = 1200, 800
    rows_raw = [
        "306 bques vin Rouge ...................... 67625",
        "575 baril Farinne ........................ 35515",
        "11 demy bariqs vin Blanc ................. 760",
        "412 btles Frontignan ..................... 1397 ,, 10",
        "244 btles vin Blanc de graves ............ 548 ,, 5",
    ]
    lines = [
        {"text": txt, "bbox": [45, 100 + i * 48, 960, 132 + i * 48], "confidence": 0.93}
        for i, txt in enumerate(rows_raw)
    ]
    res = reconstruct_archival_table(lines, page_w=page_w, page_h=page_h, currency_system="lsd")
    assert res.is_table is True
    assert res.detection_mode == "leader"
    assert res.n_cols == 2
    assert res.n_rows == 5
    assert res.rows[0].cells == ["306 bques vin Rouge", "67625"]
    assert res.rows[3].cells == ["412 btles Frontignan", "1397 ,, 10"]
    assert res.checksum is not None
    assert res.checksum["computed_formatted"] == "105845 lt 15s"


def test_bavarian_wendelbuch_three_col_fl_kr_pf():
    """3-column Bavarian fine ledger using base-60/4 (Gulden / Kreuzer / Pfennig)."""
    page_w, page_h = 1200, 900
    entries = [
        ("1599", "Hans Mayer wegen Raufhandel", "2 fl 30 kr 2 pf"),
        ("1599", "Georg Huber zu spät im Wirtshaus", "1 fl 45 kr 2 pf"),
        ("1599", "Caspar Schmid wegen Scheltwort", "3 fl 15 kr"),
        ("Summa", "Einnahmen", "7 fl 31 kr"),
    ]
    lines = []
    for idx, (yr, desc, amt) in enumerate(entries):
        y0 = 120 + idx * 55
        lines.append({"text": yr, "bbox": [40, y0, 140, y0 + 30], "confidence": 0.95})
        lines.append({"text": desc, "bbox": [210, y0, 740, y0 + 30], "confidence": 0.93})
        lines.append({"text": amt, "bbox": [880, y0, 1120, y0 + 30], "confidence": 0.94})

    res = reconstruct_archival_table(lines, page_w=page_w, page_h=page_h, currency_system="auto")
    assert res.is_table is True
    assert res.n_cols == 3
    assert res.checksum is not None
    assert res.checksum["currency_system"] == "bavarian_fl"
    assert res.checksum["exact_match"] is True
    assert res.checksum["computed_formatted"] == "7 fl 31kr"


def test_normal_prose_letter_not_misclassified_as_table():
    """Single-column prose letters must return is_table=False."""
    page_w, page_h = 1000, 1200
    prose = [
        "Hochgeehrter Herr und Freund,",
        "Ich habe euer Schreiben vom 14. dieses Monats wohl empfangen",
        "und daraus vernommen dass die Waren glücklich zu Wasserburg",
        "angelangt sind. Wegen der Bezahlung wollen wir auf dem",
        "nächsten Jahrmarkt ordentlich abrechnen und alles begleichen.",
        "Hiemit Gott befohlen.",
        "Euer dienstwilliger Hans",
    ]
    lines = [
        {"text": txt, "bbox": [90, 120 + i * 52, 90 + min(800, len(txt) * 14), 152 + i * 52], "confidence": 0.95}
        for i, txt in enumerate(prose)
    ]
    res = reconstruct_archival_table(lines, page_w=page_w, page_h=page_h)
    assert res.is_table is False


def test_bifolio_facing_page_prose_spread_not_misclassified_as_table():
    """Open-booklet Admiralty deposition with truncated left facing-page prose must NOT become a table."""
    page_w, page_h = 1600, 2000
    left_edge = [
        "that there were eighteen",
        "and belonged to the said",
        "the rest of the said",
        "seizure were the owners",
        "other interest in the",
        "ship at the time of",
        "voyage wherein he was",
        "goods were therein put",
    ]
    right_prose = [
        "11. To this Interrogatory he saith that all the Lading on board the ship",
        "at the Time of the said Capture was put on board at Hamburgh and Altona",
        "in the Months of August and September last but the particular quantities",
        "thereof and how much at each port he cannot set forth that part of the",
        "goods was to have been delivered at Carthagena and some part at Valencia",
        "and the residue thereof at Barcelona but who were the owners of the said",
        "cargo or for whose account the same was to have been delivered he knows",
        "not and further to this Interrogatory he cannot materially depose.",
    ]
    lines = []
    for i, (l_txt, r_txt) in enumerate(zip(left_edge, right_prose)):
        y0 = 150 + i * 65
        lines.append({"text": l_txt, "bbox": [10, y0, 290, y0 + 38], "confidence": 0.91})
        lines.append({"text": r_txt, "bbox": [430, y0, 1520, y0 + 38], "confidence": 0.95})
    # Even if a dark bifolio spine triggers rule_xs_norm=[0.22], prose spread must still be rejected!
    res = reconstruct_archival_table(lines, page_w=page_w, page_h=page_h, rule_xs_norm=[0.22])
    assert res.is_table is False
    assert res.diagnostics.get("reason") == "bifolio_prose_spread_or_letter"


def test_detect_spanning_braces_synthetic_and_real_prizepapers():
    # 1. Synthetic white page with a tall right-side curly brace
    img = np.full((800, 600, 3), 240, dtype=np.uint8)
    cv2.line(img, (470, 100), (470, 700), (30, 30, 30), 3)
    cv2.line(img, (455, 100), (470, 100), (30, 30, 30), 3)
    cv2.line(img, (455, 700), (470, 700), (30, 30, 30), 3)
    cv2.line(img, (470, 400), (488, 400), (30, 30, 30), 3)
    braces = detect_spanning_braces(img)
    assert len(braces) >= 1
    assert 0.72 <= braces[0]["x_center_norm"] <= 0.84
    assert braces[0]["height_frac"] >= 0.65

    # 2. If the real Prize Papers French cargo sales ledger is cached locally, verify brace detection on it!
    pp_path = Path("data/eval/prizepapers_qc/samples/pp_fre_a60f313f-b_p01.jpg")
    if pp_path.exists():
        real_bgr = cv2.imread(str(pp_path))
        assert real_bgr is not None
        # Crop top ruler band (same ~18% as benchmark_prizepapers_rocm)
        h = real_bgr.shape[0]
        real_doc = real_bgr[int(h * 0.18) :, :]
        real_braces = detect_spanning_braces(real_doc)
        assert any(0.60 <= b["x_center_norm"] <= 0.86 and b["height_frac"] >= 0.45 for b in real_braces)


def test_booklet_spine_bleed_stripped_and_bridged_quantities_recovered():
    """Open-booklet cargo manifest with left facing-page bleed + dark spine crease + bridged rows.

    Reproduces the exact geometry of HCA 32/108/2 CP69 p014 (De Eendraght cargo delivery list):
      - Dark book-binding crease at x=0.18 with facing-page paper & text scraps on x < 0.18
      - Must NOT mistake the left spine crease for a right-hand spanning curly brace
      - Must strip left facing-page bleed so Col 1 = Item and Col 2 = Quantity
      - Must recover wide bridged lines ("Potts of Butter 25.") into Col 2 with 0 fake spanning totals!
    """
    page_w, page_h = 1600, 2000
    # Synthetic open-booklet scan: bright paper from x=0..1480, dark spine crease at x=288 (0.18),
    # black photography mat on right border x=1480..1600
    img = np.full((page_h, page_w, 3), 215, dtype=np.uint8)
    img[:, 1480:] = 25
    cv2.line(img, (288, 120), (288, 1920), (95, 95, 95), 10)

    # Confirm left spine crease is NOT detected as a right-hand spanning curly brace
    assert detect_spanning_braces(img) == []

    lines = []
    # Left facing-page bleed scraps (x < 288)
    for i, scrap in enumerate(["80.", "40.", "C. Durbe.", "113.", "263.", "30.", "10.", "120."]):
        y0 = 260 + i * 110
        lines.append({"text": scrap, "bbox": [25, y0, 210, y0 + 42], "confidence": 0.90})

    # Main recto cargo rows: separate item + right-hand quantity fragments
    items = [
        ("Chests of Candles..", "195."),
        ("Barrils of Nail.", "14."),
        ("Barrils of Bacon..", "8."),
        ("Barrils of Butter", "20."),
        ("4. Bottle Cases ..", "25."),
        ("4. Barrils of Pitch", "3."),
        ("4. Barrils of Tar..", "3."),
        ("Hamms", "40."),
    ]
    for i, (desc, qty) in enumerate(items):
        y0 = 220 + i * 95
        lines.append({"text": desc, "bbox": [520, y0, 960, y0 + 42], "confidence": 0.96})
        lines.append({"text": qty, "bbox": [1260, y0, 1360, y0 + 42], "confidence": 0.97})

    # Plus 2 wide BLLA-bridged rows spanning across the right gutter (no word bboxes)
    lines.append({"text": "Potts of Butter 25.", "bbox": [540, 1020, 1355, 1062], "confidence": 0.95})
    lines.append({"text": "Full & large flasks           18.", "bbox": [540, 1115, 1355, 1157], "confidence": 0.95})

    res = reconstruct_archival_table(lines, page_w=page_w, page_h=page_h, bgr=img)
    assert res.is_table is True
    assert res.n_cols == 2
    assert len(res.summary_totals) == 0
    assert res.diagnostics.get("spine_bleed") is not None
    assert res.diagnostics["spine_bleed"]["side"] == "left"
    # Facing-page scraps must be completely gone!
    flat_text = " ".join(" ".join(r.cells) for r in res.rows)
    assert "C. Durbe." not in flat_text
    assert "263." not in flat_text
    # Bridged rows must be cleanly split into Col 2!
    by_item = {r.cells[0]: r.cells[1] for r in res.rows}
    assert by_item.get("Potts of Butter") == "25."
    assert by_item.get("Full & large flasks") == "18."
    assert by_item.get("Chests of Candles..") == "195."


def test_upstream_filter_facing_page_bleed_lines_recto_verso_and_folded_letter():
    """Verify upstream post-BLLA filter strips recto/verso bleed but NEVER cuts folded single sheets."""
    from rediscover.ocr.preprocess import filter_facing_page_bleed_lines

    page_w, page_h = 1600, 2000

    # 1. Verso page with RIGHT facing-page bleed (paper to x=1600, dark mat x=0..120, spine at x=1312=0.82)
    verso = np.full((page_h, page_w, 3), 215, dtype=np.uint8)
    verso[:, :120] = 25
    cv2.line(verso, (1312, 100), (1312, 1920), (90, 90, 90), 10)
    verso_lines = [
        {"text": f"Main verso line {i}", "bbox": [240, 220 + i * 90, 1180, 265 + i * 90]}
        for i in range(8)
    ] + [
        {"text": f"Bleed {i}", "bbox": [1360, 250 + i * 110, 1570, 290 + i * 110]}
        for i in range(5)
    ]
    kept, dropped, info = filter_facing_page_bleed_lines(verso, verso_lines)
    assert info is not None and info["side"] == "right"
    assert len(kept) == 8 and len(dropped) == 5

    # 2. Folded single-sheet letter with dark mat on BOTH sides + vertical fold crease at x=300 (0.1875)
    #    AND text lines running continuously across the fold -> MUST keep 100% of lines!
    folded = np.full((page_h, page_w, 3), 215, dtype=np.uint8)
    folded[:, :110] = 25
    folded[:, 1490:] = 25
    cv2.line(folded, (300, 100), (300, 1920), (95, 95, 95), 8)
    folded_lines = [
        {"text": f"Continuous folded letter line {i}", "bbox": [160, 220 + i * 95, 1400, 265 + i * 95]}
        for i in range(10)
    ]
    kept_f, dropped_f, info_f = filter_facing_page_bleed_lines(folded, folded_lines)
    assert info_f is None
    assert len(kept_f) == 10 and len(dropped_f) == 0


def test_archival_page_masker_onnx_do_no_harm_gates():
    """If archival_page_masker_v1.onnx is present, verify Do-No-Harm gating on real zero-shot OOD scans."""
    from rediscover.ocr.preprocess import get_archival_page_masker

    masker = get_archival_page_masker()
    if masker is None:
        return

    # 1. Bound booklet with left facing-page bleed -> safe_to_strip_bleed=True
    p_book = Path("data/corpora_htr/prizepapers_hca_32_108_2/images/005_623412c1-f/p014.jpg")
    if p_book.exists():
        pr = masker.predict(cv2.imread(str(p_book)))
        assert pr.layout_type == "recto_with_bleed"
        assert pr.safe_to_strip_bleed is True
        assert pr.has_artifact is True

    # 2. 36-fragment Cairo Genizah grid -> multi_fragment & safe_to_strip_bleed=False (NEVER crop!)
    p_grid = Path("data/scans/dent_med_pgp_18549/folio_0001.jpg")
    if p_grid.exists():
        pr = masker.predict(cv2.imread(str(p_grid)))
        assert pr.layout_type == "multi_fragment"
        assert pr.safe_to_strip_bleed is False
        assert len(pr.fragment_bboxes) >= 25

    # 3. Single-sheet account -> safe_to_strip_bleed=False
    p_single = Path("data/corpora_htr/prizepapers_hca_32_108_2/images/026_8bb497dd-3/p001.jpg")
    if p_single.exists():
        pr = masker.predict(cv2.imread(str(p_single)))
        assert pr.safe_to_strip_bleed is False


def test_redos_safe_long_dotted_leaders():
    """Long dotted/dashed leader runs without trailing digits must never trigger catastrophic regex backtracking."""
    import time
    from rediscover.ocr.tables import _INVOICE_TAIL_RE, _LEADER_RE, _TRAILING_NUM_RE, _strip_leader_dots

    pathological = [
        '" Pour La malle' + "." * 80,
        "Item description" + " . " * 60 + "no-digit",
        "Another entry   " + ".,-" * 50 + "!",
        "." * 120,
    ]
    t0 = time.perf_counter()
    for s in pathological:
        _INVOICE_TAIL_RE.match(s)
        _LEADER_RE.match(s)
        _TRAILING_NUM_RE.match(s)
        _strip_leader_dots(s)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.05, f"Regex backtracking regression: took {elapsed:.3f}s"
    # Verify valid invoice tail still matches cleanly
    m = _INVOICE_TAIL_RE.match("306 bques vin Rouge.................. 67625")
    assert m is not None
    assert m.group("left") == "306 bques vin Rouge"
    assert m.group("right") == "67625"
