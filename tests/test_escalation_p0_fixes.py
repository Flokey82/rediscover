"""Regression tests for Wave 1 wild-manuscript P0 fixes in escalation.py."""
from __future__ import annotations

from pathlib import Path

from rediscover.ocr.escalation import (
    SPECIALIST_LINE_RESCUE_POLICY,
    _cap_working_resolution,
    _score_page,
    auto_route_manuscript_image,
    detect_half_and_half_script_split,
)
from rediscover.ocr.schema import OcrPage


def test_score_page_uses_syriac_and_german_lexicons() -> None:
    """P0-1: Syriac and German must NOT fall back to counting every gibberish token as a lex3 hit."""
    gibberish_syriac = OcrPage(
        page_num=1,
        image_path="fake.jpg",
        engine="test",
        text="ܢܩܢܢܢ ܒܘܒܟܢܢܢܢ ܬܬܢܢܢ ܦܦܦܦܦ ܙܙܙܙܙ",
        confidence=0.65,
    )
    _, lex_syr_bad = _score_page(gibberish_syriac, "syriac")
    assert lex_syr_bad < 3, f"Expected gibberish Syriac to score < 3 lex3 hits, got {lex_syr_bad}"

    real_syriac = OcrPage(
        page_num=1,
        image_path="fake.jpg",
        engine="test",
        text="ܡܪܝܐ ܐܠܗܐ ܡܠܟܐ ܫܡܝܐ ܐܪܥܐ ܟܬܒܐ",
        confidence=0.85,
    )
    _, lex_syr_good = _score_page(real_syriac, "syriac")
    assert lex_syr_good >= 4, f"Expected real Classical Syriac words to score >= 4 lex3 hits, got {lex_syr_good}"

    gibberish_german = OcrPage(
        page_num=1,
        image_path="fake.jpg",
        engine="test",
        text="xqzwk plmnq zzzxx qqqvv",
        confidence=0.65,
    )
    _, lex_de_bad = _score_page(gibberish_german, "german")
    assert lex_de_bad == 0

    real_german = OcrPage(
        page_num=1,
        image_path="fake.jpg",
        engine="test",
        text="allen dien die disen brief an sehent horent lesen wir von gottes gnaden",
        confidence=0.85,
    )
    _, lex_de_good = _score_page(real_german, "german")
    assert lex_de_good >= 4


def test_german_routes_map_to_german_script_and_rescue_policy(monkeypatch) -> None:
    """P0-2: german_kanzlei & german_kurrent routes must map to esc_script='german' and have rescue policy."""
    assert "german" in SPECIALIST_LINE_RESCUE_POLICY

    class _FakeRouter:
        def __init__(self, route_id: str, preset: str) -> None:
            self._route_id = route_id
            self._preset = preset

        def route_image(self, _path: Path) -> dict:
            return {
                "valid": True,
                "recommended_route": self._route_id,
                "route_label": self._route_id,
                "backend": "mobilenetv3_onnx",
                "confidence": 0.93,
                "scripts_detected": ["latin"],
                "recommended_preset": self._preset,
            }

    for rid, preset in (("german_kanzlei", "german_kanzlei_ft"), ("german_kurrent", "german_kurrent_ft")):
        monkeypatch.setattr("rediscover.ocr.escalation._get_cached_visual_router", lambda r=rid, p=preset: _FakeRouter(r, p))
        info = auto_route_manuscript_image(Path("fake.jpg"))
        assert info["script"] == "german", f"{rid} mapped to {info['script']} instead of 'german'"
        assert info["route"] == rid


def test_cap_working_resolution_and_half_split(monkeypatch) -> None:
    """Phase B.1 & B.3: Giant scans cap cleanly, and half-and-half mixed scripts split into 2 zones."""
    import numpy as np

    big = np.zeros((4816, 6534, 3), dtype=np.uint8)
    big_m = np.full((4816, 6534), 255, dtype=np.uint8)
    capped, capped_m, scale = _cap_working_resolution(big, big_m, max_side=2800)
    assert max(capped.shape[:2]) == 2800
    assert capped_m.shape[:2] == capped.shape[:2]
    assert 0.40 < scale < 0.45

    small = np.zeros((1200, 900, 3), dtype=np.uint8)
    small_m = np.full((1200, 900), 255, dtype=np.uint8)
    same, _, s2 = _cap_working_resolution(small, small_m, max_side=2800)
    assert same.shape == small.shape and s2 == 1.0

    # Synthetic top=Arabic (mean intensity 10), bottom=Hebrew (mean intensity 200)
    sheet = np.zeros((1400, 1000, 3), dtype=np.uint8)
    sheet[:700, :] = 10
    sheet[700:, :] = 200

    class _HalfRouter:
        def route_image(self, img):
            m = float(img.mean())
            if m < 80:
                return {"recommended_route": "arabic_documentary", "confidence": 0.85, "scripts_detected": ["arabic"]}
            if m > 150:
                return {"recommended_route": "hebrew_genizah", "confidence": 0.82, "scripts_detected": ["hebrew"]}
            return {"recommended_route": "arabic_documentary", "confidence": 0.55, "scripts_detected": ["arabic"]}

    monkeypatch.setattr("rediscover.ocr.escalation._get_cached_visual_router", lambda: _HalfRouter())
    z = detect_half_and_half_script_split(sheet, {"confidence": 0.55, "is_mixed_script": True})
    assert z is not None
    assert z["axis"] == "horizontal_split"
    assert [zone["script"] for zone in z["zones"]] == ["arabic", "hebrew"]


def test_lexicon_anti_repetition_guard() -> None:
    """Wave-2 Fix #2: Repetitive short-word loops cannot outscore genuinely diverse real text."""
    from rediscover.ocr.lexicon import lexical_page_score, lexicon_hits

    loop_text = " ".join(["الذي"] * 25)
    diverse_text = "السبب فقط التقدم بالحفظ الاشيا تدل صواب الحكم كليات القانون علاج العين بارد رطب"
    st_loop = lexicon_hits(loop_text, "arabic")
    st_div = lexicon_hits(diverse_text, "arabic")
    assert st_loop["unique_lex3"] == 1
    assert st_div["unique_lex3"] >= 6
    assert lexical_page_score(diverse_text, 0.75, "arabic") > lexical_page_score(loop_text, 0.75, "arabic") * 3.0
