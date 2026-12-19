"""Regression tests for OCR stop-word loop damping, over-segmentation guards, wide bifolia, and quality tiers."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from rediscover.ocr.escalation import _is_contrast_noise_explosion
from rediscover.ocr.layout import detect_bifolium_gutter, erase_non_parchment_mat, isolate_parchment_clean
from rediscover.ocr.lexicon import lexical_page_score, lexicon_hits
from rediscover.ocr.schema import OcrLine, OcrPage


def test_stopword_loop_downweighted_vs_real_medical_prose():
    fake_lex = Counter(
        {
            "الا": 5000,
            "الي": 5000,
            "انا": 5000,
            "اما": 5000,
            "اله": 5000,
            "للحمي": 50,
            "تاخذ": 400,
            "قشره": 120,
            "العنكبوت": 40,
            "وتجعلها": 30,
            "خرقه": 80,
            "مربوطه": 45,
            "المريض": 300,
        }
    )
    loop_txt = " ".join(["الا", "الي", "انا", "اما", "اله"] * 12)
    real_txt = "تاخذ قشرة العنكبوت وتجعلها خرقة مربوطة المريض للحمى"

    st_loop = lexicon_hits(loop_txt, "arabic", lexicon=fake_lex)
    st_real = lexicon_hits(real_txt, "arabic", lexicon=fake_lex)

    assert st_loop["content_lex3"] == 0
    assert st_real["content_lex3"] >= 6
    assert st_real["lex_weighted"] > st_loop["lex_weighted"] * 4.0

    # End-to-end score using real corpus lexicon if available (or low-conf penalty check)
    sc_loop = lexical_page_score(loop_txt, 0.36, "arabic")
    sc_real = lexical_page_score(real_txt, 0.78, "arabic")
    assert sc_real > sc_loop * 3.0


def test_noise_explosion_catches_oversegmented_and_severe_low_conf():
    # 1. Moss. IV,56.2 pattern: 187 lines, 195 words, conf=0.079
    moss = OcrPage(
        page_num=1,
        image_path="",
        engine="kraken",
        text="\n".join(["אל"] * 187),
        confidence=0.079,
        lines=[OcrLine(text="אל", confidence=0.079) for _ in range(187)],
    )
    assert _is_contrast_noise_explosion(None, moss) is True

    # 2. T-S AS 152.342 stitching pattern: 164 lines, 230 words (1.4 wpl), conf=0.653
    stitch = OcrPage(
        page_num=1,
        image_path="",
        engine="kraken",
        text="\n".join(["في له"] * 115 + ["ة"] * 49),
        confidence=0.653,
        lines=[OcrLine(text="في له", confidence=0.653) for _ in range(164)],
    )
    assert _is_contrast_noise_explosion(None, stitch) is True

    # 3. T-S Ar.39.338 low-conf flood: 17 lines, conf=0.364
    lowc = OcrPage(
        page_num=1,
        image_path="",
        engine="kraken",
        text="\n".join(["الا الي انا اما"] * 17),
        confidence=0.364,
        lines=[OcrLine(text="الا الي انا اما", confidence=0.364) for _ in range(17)],
    )
    assert _is_contrast_noise_explosion(None, lowc) is True

    # 4. Crisp genuine manuscript page: 18 lines, 140 words (~7.8 wpl), conf=0.86
    good = OcrPage(
        page_num=1,
        image_path="",
        engine="kraken",
        text="\n".join(["باب ينفع صاحب البرص يبرا باذن الله تعالى"] * 18),
        confidence=0.86,
        lines=[OcrLine(text="باب ينفع صاحب البرص يبرا باذن الله تعالى", confidence=0.86) for _ in range(18)],
    )
    assert _is_contrast_noise_explosion(None, good) is False


def test_quality_tier_enforces_confidence_floor():
    from run_remaining_scans_ocr import _quality_tier

    assert _quality_tier(0.079, 47, 195, False) == "NEEDS_INVESTIGATION"
    assert _quality_tier(0.364, 85, 123, False) == "NEEDS_INVESTIGATION"
    assert _quality_tier(0.54, 40, 80, False) == "NEEDS_INVESTIGATION"
    assert _quality_tier(0.72, 26, 42, False) == "USABLE_MED"
    assert _quality_tier(0.86, 90, 140, False) == "GOLD_HIGH"


def test_wide_bifolium_gutter_detected_on_ts_ar_39_338():
    p = Path("data/scans/med_pgp_8246/folio_0001.jpg")
    if not p.exists():
        return
    bgr = cv2.imread(str(p))
    pr, m, _ = isolate_parchment_clean(bgr)
    pc = erase_non_parchment_mat(pr, m)
    bif = detect_bifolium_gutter(pc, m)
    assert bif["is_bifolium"] is True
    assert 0.45 <= bif["split_frac"] <= 0.55
