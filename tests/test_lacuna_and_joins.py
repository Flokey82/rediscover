"""Regression unit tests for Milestone 2 (Lacuna Restoration) & Milestone 3 (Fragment Joins & Base-Text Matching)."""
from __future__ import annotations

import math
import numpy as np

from rediscover.core.joins import (
    BaseTextMatcher,
    cluster_fragments,
    compare_fragments,
    extract_fragment_fingerprint,
)
from rediscover.core.lacuna import GroundTruthDoc, GroundTruthLacunaIndex


def test_lacuna_ground_truth_leave_one_out_and_abstention() -> None:
    idx = GroundTruthLacunaIndex()
    for i in range(6):
        idx.add_ground_truth_doc(
            GroundTruthDoc(
                doc_id=f"doc_{i}",
                corpus="pgp_genizah",
                script="hebrew",
                region="Fustat, Egypt",
                date_ce=1080 + i * 5,
                genre="Letter",
                title=f"T-S Test {i}",
                tokens=["אסאלך", "יא", "ולדי", "ען", "חאל", "סלאמה", "אלדי", "ענדך"],
            )
        )
    # Strict leave-one-doc-out restoration of partial prefix `סל[?]`
    res = idx.restore_lacuna(
        left_context="ען חאל",
        visible_prefix="סל",
        right_context="אלדי ענדך",
        script="hebrew",
        region="Egypt",
        date_ce=1090,
        genre="Letter",
        min_missing_chars=2,
        max_missing_chars=5,
        exclude_doc_id="doc_0",
    )
    assert res["status"] == "restored"
    assert res["candidates"][0]["completed_word"] == "סלאמה"
    assert res["candidates"][0]["tier"] == "high"
    # Verify doc_0 never leaked into citations
    for c in res["candidates"][0]["citations"]:
        assert c["doc_id"] != "doc_0"

    # Impossible prefix MUST abstain (zero hallucinations)
    abstain = idx.restore_lacuna(
        left_context="ען חאל",
        visible_prefix="זקצט",
        right_context="אלדי",
        script="hebrew",
    )
    assert abstain["status"] == "unconstrained"
    assert abstain["candidates"] == []

    # Full-folio scanner detects glued prefix/suffix markers
    scan = idx.restore_text_lacunae("אסאלך יא ול[?] ען חאל [?]מה אלדי", script="hebrew")
    assert scan["lacunae_found"] == 2
    assert scan["items"][0]["candidates"][0]["completed_word"] == "ולדי"
    assert scan["items"][1]["candidates"][0]["completed_word"] == "סלאמה"


def test_joins_synthetic_rip_and_base_text_linking() -> None:
    # Build two distinct synthetic manuscript folios (different parchment color + line pitch)
    rng = np.random.default_rng(7)
    def make_folio(bg_bgr: tuple[int, int, int], line_step: int, cursive: bool) -> np.ndarray:
        img = np.full((520, 420, 3), bg_bgr, dtype=np.uint8)
        noise = rng.integers(-6, 7, size=img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        for y in range(36, 480, line_step):
            for x in range(25, 390, 16):
                if cursive:
                    for k in range(10):
                        img[y + k : y + k + 2, x + k : x + k + 3] = (75, 50, 35)
                else:
                    img[y : y + 11, x : x + 4] = (30, 28, 25)
                    img[y : y + 3, x : x + 10] = (30, 28, 25)
        return img

    folio_a = make_folio((150, 185, 220), line_step=24, cursive=False)
    folio_b = make_folio((225, 232, 238), line_step=44, cursive=True)

    # Rip folio_a along a jagged horizontal curve into top & bottom on dark backdrop
    h, w = folio_a.shape[:2]
    xs = np.linspace(0, 1, w)
    tear = h * 0.5 + 24 * np.sin(2 * math.pi * 2.1 * xs) + 12 * np.sin(2 * math.pi * 6.5 * xs)
    yy = np.arange(h)[:, None]
    def on_dark(src: np.ndarray, mask: np.ndarray) -> np.ndarray:
        pad = 30
        c = np.full((src.shape[0] + 2 * pad, src.shape[1] + 2 * pad, 3), 15, dtype=np.uint8)
        roi = c[pad : pad + src.shape[0], pad : pad + src.shape[1]]
        roi[:] = np.where((mask > 0)[:, :, None], src, 15)
        return c

    y_top_end = int(np.max(tear) + 4)
    y_bot_start = int(np.min(tear) - 4)
    a_top = on_dark(folio_a[:y_top_end], (yy[:y_top_end] < tear[None, :]).astype(np.uint8) * 255)
    a_bot = on_dark(folio_a[y_bot_start:], (yy[y_bot_start:] >= tear[None, :]).astype(np.uint8) * 255)
    b_bot = on_dark(folio_b[y_bot_start:], (yy[y_bot_start:] >= (h * 0.5)).astype(np.uint8) * 255)

    fp_at = extract_fragment_fingerprint(a_top, frag_id="A_top", auto_orient=False)
    fp_ab = extract_fragment_fingerprint(a_bot, frag_id="A_bot", auto_orient=False)
    fp_bb = extract_fragment_fingerprint(b_bot, frag_id="B_bot", auto_orient=False)

    same_cmp = compare_fragments(fp_at, fp_ab)
    diff_cmp = compare_fragments(fp_at, fp_bb)
    assert same_cmp["score"] > diff_cmp["score"] + 0.15
    assert same_cmp["tear_fit"] >= 0.70

    cl = cluster_fragments([fp_at, fp_ab, fp_bb], similarity_threshold=0.72)
    assert cl["count"] == 3
    assert cl["join_candidates"][0]["frag_a"] == "A_top" and cl["join_candidates"][0]["frag_b"] == "A_bot"

    # Base-text disconnected corner linking
    matcher = BaseTextMatcher(shingle_k=5)
    matcher.add_passage(
        doc_id="treatise_1",
        title="Kitab al-Adwiya",
        seq_idx=12,
        text="يؤخذ من المصطكي والعود الهندي والقرنفل والسنبل الطيب أجزاء متساوية وتسحق ناعما وتعجن بعسل منزوع الرغوة ويشرب منه مثقال بماء فاتر",
    )
    matcher.add_passage(
        doc_id="treatise_2",
        title="Kitab al-Hisba",
        seq_idx=4,
        text="ينبغي للمحتسب أن يتفقد الأسواق والمكاييل والموازين ويمنع الغش في الدقيق والخبز واللحوم الطرية كل صباح",
    )
    links = matcher.find_base_text_joins(
        {
            "corner_TR": "يؤخذ من المصطكي والعود الهندي والقرنفل",
            "corner_BL": "بعسل منزوع الرغوة ويشرب منه مثقال بماء فاتر",
            "unrelated": "يتفقد الأسواق والمكاييل والموازين ويمنع الغش",
        }
    )
    assert len(links) == 1
    assert {links[0]["frag_a"], links[0]["frag_b"]} == {"corner_TR", "corner_BL"}
    assert links[0]["doc_id"] == "treatise_1" and links[0]["same_passage"] is True
