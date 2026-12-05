"""Phase 5 tests: Multi-lingual line decomposition, physical-width Hangman gap solver, and same-scroll partial-glyph matching."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from rediscover.core.hangman import (
    calibrate_scribe_geometry,
    detect_physical_gaps,
    solve_hangman_pattern,
    solve_physical_gap_between_anchors,
)
from rediscover.ocr.multilingual import align_and_select_multilingual_lines, transcribe_multilingual_page
from rediscover.ocr.partial_glyph import extract_same_scroll_glyph_bank, identify_partial_glyph
from rediscover.ocr.schema import OcrLine, OcrPage, OcrWord


def _mk_page(lines: list[OcrLine], engine: str = "kraken") -> OcrPage:
    return OcrPage(
        page_num=1,
        image_path="synthetic.png",
        text="\n".join(ln.text for ln in lines),
        engine=engine,
        confidence=sum(ln.confidence for ln in lines) / max(1, len(lines)),
        lines=lines,
    )


# ---------------------------------------------------------------------------
# Pillar 5.1 — Multi-Lingual / Mixed-Script Line Decomposition & Reassembly
# ---------------------------------------------------------------------------
def test_multilingual_stacked_hebrew_and_arabic_zones():
    """Lines 1-2 are real Hebrew/Judaeo-Arabic; lines 3-4 are real Arabic; each pass garbles the other script."""
    heb_page = _mk_page(
        [
            OcrLine(text="שלום עליכם אחי ורעי", confidence=0.92, bbox=[100, 50, 580, 90]),
            OcrLine(text="יוכד מן אלסכר דרהם", confidence=0.89, bbox=[100, 110, 580, 150]),
            OcrLine(text="א ב ג ד ה ו", confidence=0.38, bbox=[100, 210, 580, 250]),
            OcrLine(text="ז ח ט י כ", confidence=0.34, bbox=[100, 270, 580, 310]),
        ]
    )
    ar_page = _mk_page(
        [
            OcrLine(text="ا ب ج د ه", confidence=0.35, bbox=[105, 52, 575, 88]),
            OcrLine(text="و ز ح ط ي", confidence=0.33, bbox=[102, 112, 576, 148]),
            OcrLine(text="بسم الله الرحمن الرحيم", confidence=0.93, bbox=[100, 210, 580, 250]),
            OcrLine(text="يؤخذ من الصبر والمر مثقال", confidence=0.91, bbox=[100, 270, 580, 310]),
        ]
    )

    res = align_and_select_multilingual_lines(
        {
            "hebrew": (heb_page, "hebrew_genizah_ft"),
            "arabic": (ar_page, "arabic_documentary_ft"),
        }
    )
    assert res["is_multilingual"] is True
    assert set(res["scripts_detected"]) == {"hebrew", "arabic"}
    assert res["zone_count"] == 2
    assert res["zones"][0]["script"] == "hebrew"
    assert res["zones"][1]["script"] == "arabic"
    assert "שלום עליכם" in res["combined_text"]
    assert "بسم الله الرحمن الرحيم" in res["combined_text"]


def test_multilingual_two_column_greek_latin_psalter():
    """Side-by-side bilingual codex (Greek left col, Latin right col) must keep columns separate in reading order."""
    grk_lines = [
        OcrLine(text="μακάριος ἀνὴρ ὃς οὐκ ἐπορεύθη", confidence=0.95, bbox=[40, 60 + i * 50, 420, 95 + i * 50])
        for i in range(4)
    ]
    lat_lines = [
        OcrLine(text="beatus vir qui non abiit in consilio", confidence=0.94, bbox=[520, 60 + i * 50, 920, 95 + i * 50])
        for i in range(4)
    ]
    grk_page = _mk_page(
        grk_lines
        + [OcrLine(text="α β γ δ", confidence=0.30, bbox=[525, 62 + i * 50, 915, 93 + i * 50]) for i in range(4)]
    )
    lat_page = _mk_page(
        [OcrLine(text="a b c d", confidence=0.31, bbox=[45, 62 + i * 50, 415, 93 + i * 50]) for i in range(4)]
        + lat_lines
    )

    res = align_and_select_multilingual_lines(
        {
            "greek": (grk_page, "greek_minuscule"),
            "latin": (lat_page, "latin_catmus"),
        }
    )
    assert res["has_two_columns"] is True
    assert res["is_multilingual"] is True
    assert res["zone_count"] == 2
    assert res["zones"][0]["script"] == "greek"
    assert res["zones"][1]["script"] == "latin"
    assert res["line_count"] == 8


def test_transcribe_multilingual_page_end_to_end_with_mock_runner(tmp_path):
    img = np.full((320, 480, 3), 230, dtype=np.uint8)
    cv2.putText(img, "HELLO WORLD", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 2)
    img_path = tmp_path / "bilingual.png"
    cv2.imwrite(str(img_path), img)

    def mock_runner(bgr, preset, rtl):
        if "hebrew" in preset:
            return _mk_page(
                [
                    OcrLine(text="שלום עליכם אחי", confidence=0.92, bbox=[40, 40, 360, 80]),
                    OcrLine(text="א ב ג", confidence=0.25, bbox=[40, 140, 360, 180]),
                ],
                engine="mock",
            )
        return _mk_page(
            [
                OcrLine(text="ا ب ج", confidence=0.25, bbox=[42, 42, 358, 78]),
                OcrLine(text="بسم الله الرحمن الرحيم", confidence=0.93, bbox=[40, 140, 360, 180]),
            ],
            engine="mock",
        )

    res = transcribe_multilingual_page(
        img_path,
        scripts=("hebrew", "arabic"),
        allow_contrast=False,
        runner=mock_runner,
    )
    assert res["is_multilingual"] is True
    assert res["scripts_tested"] == ["hebrew", "arabic"]
    assert res["zone_count"] == 2


# ---------------------------------------------------------------------------
# Pillar 5.2 — Physical-Width-Constrained "Hangman" Gap & Lacuna Solver
# ---------------------------------------------------------------------------
def test_hangman_exact_example_this_is_a_test():
    """The user's exact motivating example: `Th___s_a__est` -> `This is a test`!"""
    corpus = [
        "This is a test of the historical phrase matcher.",
        "That was a vest worn in winter.",
        "There is a rest period after bleeding.",
    ]
    res = solve_hangman_pattern("Th___s_a__est", script="latin", corpus_lines=corpus, gap_flex=1)
    assert res["status"] == "matched"
    assert res["candidates"][0]["phrase"].lower() == "this is a test"


def test_hangman_physical_width_calibration_gap_detection_and_filtering():
    """Calibrate char/space widths from ALTO-XML words, detect a wide gap, and reject wrong-width phrases."""
    page = _mk_page(
        [
            OcrLine(
                text="recipe folia rosarum",
                confidence=0.92,
                bbox=[20, 40, 360, 76],
                words=[
                    OcrWord(text="recipe", confidence=0.94, bbox=[20, 40, 112, 76]),
                    OcrWord(text="folia", confidence=0.91, bbox=[126, 40, 198, 76]),
                    OcrWord(text="rosarum", confidence=0.93, bbox=[212, 40, 326, 76]),
                ],
            ),
            OcrLine(
                text="in domini",
                confidence=0.90,
                bbox=[20, 100, 360, 136],
                words=[
                    OcrWord(text="in", confidence=0.92, bbox=[20, 100, 46, 136]),
                    OcrWord(text="domini", confidence=0.91, bbox=[176, 100, 266, 136]),
                ],
            ),
        ]
    )
    metrics = calibrate_scribe_geometry(page, script="latin", rtl=False)
    assert 12.0 <= metrics.char_width_px <= 22.0
    assert 10.0 <= metrics.space_width_px <= 20.0

    gaps = detect_physical_gaps(page, metrics)
    assert len(gaps) == 1
    assert gaps[0]["line_idx"] == 2
    assert gaps[0]["gap_px"] == pytest.approx(130.0, abs=1.0)

    corpus = [
        "in nomine domini nostri ihesu christi",
        "in nomine domini amen",
        "in sanctissimi domini nostri",
        "in x domini",
    ]
    res = solve_physical_gap_between_anchors(
        "in",
        "domini",
        gap_px=gaps[0]["gap_px"],
        metrics=metrics,
        corpus_lines=corpus,
    )
    assert res["status"] == "matched"
    assert res["candidates"][0]["phrase"].lower() == "in nomine domini"
    phrases = [c["phrase"].lower() for c in res["candidates"]]
    assert "in sanctissimi domini" not in phrases


def test_hangman_strict_abstention_on_unattested_garbage():
    corpus = ["This is a test.", "In nomine domini amen."]
    res = solve_hangman_pattern("qz___x_zz__qqq", script="latin", corpus_lines=corpus)
    assert res["status"] == "abstained"
    assert res["candidates"] == []


# ---------------------------------------------------------------------------
# Pillar 5.3 — Same-Scroll Scribe-Adapted Partial / Torn-Glyph Matching
#              + End-to-End Pipe into Pillar 5.2 Hangman!
# ---------------------------------------------------------------------------
def _render_synthetic_scroll_with_bboxes(words_spec: list[tuple[str, int, int]]) -> tuple[np.ndarray, OcrPage]:
    """Render clean dark glyphs on parchment background with exact ground-truth word bboxes."""
    canvas = np.full((340, 760, 3), 236, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 1.15, 2
    ocr_words: list[OcrWord] = []
    for txt, x, y in words_spec:
        (tw, th), base = cv2.getTextSize(txt, font, scale, thick)
        cv2.putText(canvas, txt, (x, y), font, scale, (22, 22, 28), thick, cv2.LINE_AA)
        ocr_words.append(
            OcrWord(text=txt, confidence=0.95, bbox=[x, y - th - 2, x + tw, y + base + 2])
        )
    page = _mk_page(
        [OcrLine(text=" ".join(w for w, _, _ in words_spec), confidence=0.95, bbox=[10, 10, 750, 330], words=ocr_words)],
        engine="synthetic",
    )
    return canvas, page


def test_partial_glyph_same_scroll_recovery_and_hangman_integration():
    """Harvest same-scroll prototypes, slice bottom 45% off a held-out letter, recover it, and solve Hangman!"""
    words_spec = [
        ("TEST", 30, 70),
        ("REST", 180, 70),
        ("BEST", 330, 70),
        ("MOST", 480, 70),
        ("HAND", 30, 150),
        ("WORD", 180, 150),
        ("KNOT", 330, 150),
        ("PLAN", 480, 150),
        ("TORN", 30, 230),
        ("BARK", 180, 230),
    ]
    scroll_bgr, page = _render_synthetic_scroll_with_bboxes(words_spec)
    bank = extract_same_scroll_glyph_bank(scroll_bgr, page, rtl=False, min_word_conf=0.80)
    assert len(bank.prototypes) >= 12
    assert "T" in bank.prototypes and "B" in bank.prototypes

    # Render a fresh held-out 'T' in the same scribe's hand and tear off its bottom 45%!
    q_img = np.full((60, 50, 3), 236, dtype=np.uint8)
    cv2.putText(q_img, "T", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (22, 22, 28), 2, cv2.LINE_AA)
    ys, xs = np.nonzero(q_img[:, :, 0] < 160)
    full_crop = q_img[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    keep_h = max(6, int(round(full_crop.shape[0] * 0.55)))
    torn_top_crop = full_crop[:keep_h, :]

    pg_res = identify_partial_glyph(torn_top_crop, bank, surviving_side="top", keep_frac=0.55, top_k=5)
    assert pg_res["status"] == "matched"
    top_chars = [c["char"] for c in pg_res["candidates"][:3]]
    assert "T" in top_chars
    assert pg_res["hangman_class"]

    # Pipe the emitted partial-glyph Hangman bracket directly into Pillar 5.2 Hangman!
    hangman_pat = f"This is a {pg_res['hangman_class']}es_"
    hm = solve_hangman_pattern(
        hangman_pat,
        script="latin",
        corpus_lines=[
            "This is a test of the scroll",
            "This is a vest of wool",
            "This is a nest of birds",
        ],
    )
    assert hm["status"] == "matched"
    assert hm["candidates"][0]["phrase"].lower() == "this is a test"

    # Verify Phase 5.3b Masked-Glyph ONNX hybrid backend + graceful pixel_ncc_sobel fallback!
    from pathlib import Path

    pg_pix = identify_partial_glyph(torn_top_crop, bank, surviving_side="top", keep_frac=0.55, top_k=5, use_neural=False)
    assert pg_pix["status"] == "matched" and pg_pix["backend"] == "pixel_ncc_sobel"
    if Path("data/models/partial_glyph/masked_glyph_cnn_v1.onnx").exists():
        assert pg_res["backend"] == "masked_glyph_onnx_hybrid"


def test_phase5_3c_kraken_ctc_char_cuts_and_word_bboxes(tmp_path):
    """Phase 5.3c: Verify exact Kraken CTC cut extraction (LTR & RTL), schema roundtrip, ALTO <Glyph>, and bank mode."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    from rediscover.ocr.adapters.kraken_wsl import parse_alto_xml
    from rediscover.ocr.schema import OcrChar, OcrDocument

    # 1. Test `_extract_char_and_word_boxes` directly without importing torch/kraken
    worker_p = Path(__file__).resolve().parents[1] / "scripts" / "kraken_daemon_worker.py"
    src = worker_p.read_text(encoding="utf-8")
    ns: dict = {"np": np, "Any": object}
    # Extract the two pure helper functions cleanly via AST
    import ast

    tree = ast.parse(src)
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"_cut_to_bbox", "_extract_char_and_word_boxes"}]
    assert len(fn_nodes) == 2
    mod_ast = ast.Module(body=fn_nodes, type_ignores=[])
    exec(compile(mod_ast, str(worker_p), "exec"), ns)
    extract_fn = ns["_extract_char_and_word_boxes"]

    # LTR record ("ab cd") with 1px spiky CTC cuts
    ltr_rec = SimpleNamespace(
        prediction="ab cd",
        cuts=[
            ([100, 20], [101, 60], [101, 60], [100, 20]),
            ([118, 20], [119, 60], [119, 60], [118, 20]),
            ([136, 20], [137, 60], [137, 60], [136, 20]),  # space
            ([154, 20], [155, 60], [155, 60], [154, 20]),
            ([172, 20], [173, 60], [173, 60], [172, 20]),
        ],
        confidences=[0.98, 0.95, 0.99, 0.92, 0.96],
    )
    c_ltr, w_ltr = extract_fn(ltr_rec, [90, 20, 185, 60], 400, 100)
    assert [c["c"] for c in c_ltr] == ["a", "b", "c", "d"]
    assert [w["text"] for w in w_ltr] == ["ab", "cd"]
    # Word 1 is strictly left of Word 2 (no whole-line bbox bug!)
    assert w_ltr[0]["bbox"][2] < w_ltr[1]["bbox"][0]
    assert c_ltr[0]["bbox"][2] == c_ltr[1]["bbox"][0]  # clean midpoint seam

    # RTL record ("אב גד") with x decreasing in logical reading order
    rtl_rec = SimpleNamespace(
        prediction="אב גד",
        cuts=[
            ([300, 20], [301, 60], [301, 60], [300, 20]),  # א (rightmost)
            ([280, 20], [281, 60], [281, 60], [280, 20]),  # ב
            ([260, 20], [261, 60], [261, 60], [260, 20]),  # space
            ([240, 20], [241, 60], [241, 60], [240, 20]),  # ג
            ([220, 20], [221, 60], [221, 60], [220, 20]),  # ד (leftmost)
        ],
        confidences=[0.95, 0.91, 0.99, 0.93, 0.94],
    )
    c_rtl, w_rtl = extract_fn(rtl_rec, [210, 20, 315, 60], 400, 100)
    assert [c["c"] for c in c_rtl] == ["א", "ב", "ג", "ד"]
    assert [w["text"] for w in w_rtl] == ["אב", "גד"]
    assert w_rtl[0]["bbox"][0] > w_rtl[1]["bbox"][2]  # word 0 ("אב") is strictly RIGHT of word 1 ("גד")

    # 2. Verify OcrDocument JSON save/load preserves `OcrLine.chars`
    doc = OcrDocument(
        doc_id="d1",
        title="t1",
        pages=[
            OcrPage(
                page_num=1,
                image_path="x.jpg",
                text="ab",
                engine="kraken_warm_daemon",
                lines=[
                    OcrLine(
                        text="ab",
                        confidence=0.96,
                        bbox=[90, 20, 130, 60],
                        words=[OcrWord(text="ab", confidence=0.96, bbox=[90, 20, 130, 60])],
                        chars=[
                            OcrChar(char="a", confidence=0.98, bbox=[91, 20, 109, 60]),
                            OcrChar(char="b", confidence=0.95, bbox=[109, 20, 127, 60]),
                        ],
                    )
                ],
            )
        ],
    )
    saved = doc.save(tmp_path / "doc.json")
    reloaded = OcrDocument.load(saved)
    assert len(reloaded.pages[0].lines[0].chars) == 2
    assert reloaded.pages[0].lines[0].chars[0].char == "a"
    assert reloaded.pages[0].lines[0].chars[1].bbox == [109, 20, 127, 60]

    # 3. Verify ALTO v4 <Glyph> parsing into OcrLine.chars
    alto_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#"><Layout><Page WIDTH="200" HEIGHT="100">'
        '<PrintSpace><TextBlock><TextLine HPOS="10" VPOS="10" WIDTH="100" HEIGHT="30">'
        '<String CONTENT="ab" WC="0.95" HPOS="10" VPOS="10" WIDTH="40" HEIGHT="30">'
        '<Glyph CONTENT="a" GC="0.96" HPOS="10" VPOS="10" WIDTH="20" HEIGHT="30"/>'
        '<Glyph CONTENT="b" GC="0.94" HPOS="30" VPOS="10" WIDTH="20" HEIGHT="30"/>'
        "</String></TextLine></TextBlock></PrintSpace></Page></Layout></alto>"
    )
    alto_page = parse_alto_xml(alto_xml, tmp_path / "x.jpg", 1, "test_model")
    assert len(alto_page.lines[0].chars) == 2
    assert [c.char for c in alto_page.lines[0].chars] == ["a", "b"]

    # 4. Verify `extract_same_scroll_glyph_bank` uses exact CTC char boxes when present
    words_spec = [("TEST", 30, 70), ("REST", 180, 70), ("BEST", 330, 70), ("HAND", 30, 150), ("TORN", 180, 150)]
    scroll_bgr, page = _render_synthetic_scroll_with_bboxes(words_spec)
    # Build exact per-character OcrChar boxes from rendered word widths
    exact_chars: list[OcrChar] = []
    for wd in page.lines[0].words:
        x0, y0, x1, y1 = wd.bbox
        step = (x1 - x0) / float(len(wd.text))
        for idx_c, ch in enumerate(wd.text):
            exact_chars.append(
                OcrChar(char=ch, confidence=0.96, bbox=[int(x0 + idx_c * step), y0, int(x0 + (idx_c + 1) * step), y1])
            )
    page.lines[0].chars = exact_chars

    bank_ctc = extract_same_scroll_glyph_bank(scroll_bgr, page, rtl=False, use_char_boxes=True)
    bank_prop = extract_same_scroll_glyph_bank(scroll_bgr, page, rtl=False, use_char_boxes=False)
    assert bank_ctc.extraction_mode == "kraken_ctc_cuts"
    assert bank_ctc.exact_ctc_glyphs == bank_ctc.total_glyphs and bank_ctc.total_glyphs >= 15
    assert bank_prop.extraction_mode == "proportional_fallback"
    assert bank_prop.exact_ctc_glyphs == 0
