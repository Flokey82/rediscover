"""Unit tests for Stage 3e Specialist Line-Crop HTR Rescue routing and anti-hallucination guards."""

from __future__ import annotations

import numpy as np

from rediscover.ocr.escalation import (
    PRESET_LINE_RESCUE_OVERRIDES,
    SPECIALIST_LINE_RESCUE_POLICY,
    _accept_specialist_line_rescue,
    _is_contrast_noise_explosion,
    rescue_low_conf_lines_specialist,
)
from rediscover.ocr.schema import OcrLine, OcrPage


def test_policy_strictly_excludes_hebrew_and_arabic() -> None:
    assert "european" in SPECIALIST_LINE_RESCUE_POLICY
    assert "latin" in SPECIALIST_LINE_RESCUE_POLICY
    assert "hebrew" not in SPECIALIST_LINE_RESCUE_POLICY
    assert "arabic" not in SPECIALIST_LINE_RESCUE_POLICY
    assert SPECIALIST_LINE_RESCUE_POLICY["european"]["models"][0] == "LightOnOCR-3-4B"
    assert SPECIALIST_LINE_RESCUE_POLICY["latin"]["models"][0] == "Medusa0.1Line-9B"
    assert PRESET_LINE_RESCUE_OVERRIDES["german_kanzlei_ft"][0] == "Medusa0.1Line-9B"
    assert PRESET_LINE_RESCUE_OVERRIDES["german_kurrent_ft"][0] == "LightOnOCR-3-1B-German-Kurrent"


def test_anti_hallucination_guards() -> None:
    # Clean rescue accepted
    assert _accept_specialist_line_rescue(
        "vostre fres huintble elhe jobés fant seraiteur",
        "vostre tres humble et tres obeissant serviteur",
        "european",
    )
    # Empty or error rejected
    assert not _accept_specialist_line_rescue("vostre tres humble", "", "european")
    # Runaway length explosion (>2.4x) rejected
    assert not _accept_specialist_line_rescue("vostre tres humble", "vostre tres humble " * 5, "european")
    # Catastrophic truncation (<0.35x) rejected
    assert not _accept_specialist_line_rescue("plusieurs devoirs lune de ces causes est mon mariage", "devoirs", "european")
    # Script leakage (Hebrew/Arabic/CJK on Latin/European) rejected
    assert not _accept_specialist_line_rescue("vostre tres humble", "שלום עולם", "european")
    assert not _accept_specialist_line_rescue("psalim penitentiales", "بسم الله الرحمن", "latin")


def test_rescue_only_replaces_low_conf_lines_and_preserves_order() -> None:
    img = np.full((300, 500, 3), 235, dtype=np.uint8)
    lines = [
        {"text": "Monsieur le Marquis de longue charte", "conf": 0.92, "bbox": [20, 20, 420, 60], "uncertain_chars": [{"pos": 1}, {"pos": 2}]},
        {"text": "vostre fres huintble", "conf": 0.54, "bbox": [20, 90, 420, 130], "uncertain_chars": [{"pos": 7}]},
        {"text": "et tres obéissant", "conf": 0.88, "bbox": [20, 160, 420, 200], "uncertain_chars": [{"pos": 1}, {"pos": 2}]},
        {"text": "serviteur tres fidelle", "conf": 0.61, "bbox": [20, 220, 420, 260], "uncertain_chars": []},
    ]
    called_texts: list[str] = []

    def fake_infer(crop, ln, model_id, mode):
        called_texts.append(ln["text"])
        if "huintble" in ln["text"]:
            return "vostre tres humble"
        # Simulate a runaway hallucination on line 4 -> must be rejected and keep Kraken original!
        return "hallucination " * 20

    res = rescue_low_conf_lines_specialist(
        img,
        lines,
        script="european",
        model_id="LightOnOCR-3-4B",
        line_infer_fn=fake_infer,
    )
    assert res["applied"] is True
    assert res["candidate_count"] == 2
    assert res["rescued_count"] == 1
    assert called_texts == ["vostre fres huintble", "serviteur tres fidelle"]
    out_lines = res["text"].splitlines()
    assert out_lines == [
        "Monsieur le Marquis de longue charte",
        "vostre tres humble",
        "et tres obéissant",
        "serviteur tres fidelle",
    ]


def test_rescue_noop_for_hebrew_and_arabic() -> None:
    img = np.full((200, 400, 3), 235, dtype=np.uint8)
    lines = [{"text": "כתאבי יא סידי", "conf": 0.40, "bbox": [10, 20, 350, 60], "uncertain_chars": []}]
    called = []
    res_h = rescue_low_conf_lines_specialist(img, lines, script="hebrew", line_infer_fn=lambda *a: called.append(a) or "x")
    res_a = rescue_low_conf_lines_specialist(img, lines, script="arabic", line_infer_fn=lambda *a: called.append(a) or "x")
    assert res_h["applied"] is False
    assert res_a["applied"] is False
    assert called == []


def test_contrast_noise_explosion_guard_blocks_paper_grain_flood() -> None:
    base = OcrPage(
        page_num=1,
        image_path="test.jpg",
        engine="kraken",
        text="\n".join([f"vostre tres humble serviteur ligne {i}" for i in range(8)]),
        confidence=0.88,
        lines=[OcrLine(text=f"vostre tres humble serviteur ligne {i}", confidence=0.88) for i in range(8)],
    )
    # Sauvola/retinex paper-grain explosion: 120 1-word noise lines at low confidence
    noisy = OcrPage(
        page_num=1,
        image_path="test.jpg",
        engine="kraken",
        text="\n".join(["DES" if i % 2 == 0 else "ET" for i in range(120)]),
        confidence=0.49,
        lines=[OcrLine(text="DES", confidence=0.49) for _ in range(120)],
    )
    assert _is_contrast_noise_explosion(base, noisy) is True

    # Legitimate contrast rescue (more full sentences at healthy confidence) must NOT be blocked!
    good_rescue = OcrPage(
        page_num=1,
        image_path="test.jpg",
        engine="kraken",
        text="\n".join([f"plusieurs devoirs de mon respect sincere ligne {i}" for i in range(12)]),
        confidence=0.84,
        lines=[OcrLine(text=f"plusieurs devoirs de mon respect sincere ligne {i}", confidence=0.84) for i in range(12)],
    )
    assert _is_contrast_noise_explosion(base, good_rescue) is False

    # Empty ghost non-horizontal layer turned into 87 1-word retinex specks (f12 regression!) MUST be blocked!
    empty_ghost = OcrPage(page_num=1, image_path="test.jpg", engine="kraken", text="", confidence=0.58, lines=[])
    retinex_flood = OcrPage(
        page_num=1,
        image_path="test.jpg",
        engine="kraken",
        text="\n".join(["DES" for _ in range(87)]),
        confidence=0.46,
        lines=[OcrLine(text="DES", confidence=0.46) for _ in range(87)],
    )
    assert _is_contrast_noise_explosion(empty_ghost, retinex_flood, is_non_horizontal=True) is True

