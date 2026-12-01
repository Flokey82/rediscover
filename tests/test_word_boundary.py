"""Unit tests for character-preserving historical word-boundary repair."""

from __future__ import annotations

import re
from collections import Counter

from rediscover.ocr.word_boundary import repair_word_boundaries


def _hebrew_lex() -> Counter:
    return Counter({
        "השלישי": 120,
        "קטעה": 250,
        "פלא": 740,
        "אכי": 750,
        "כל": 9600,
        "זאת": 500,
        "וכתב": 450,
        "את": 2200,
        "על": 8000,
        "יד": 4000,
        "עליד": 50,
        "אלא": 5000,
        "גיד": 200,
        "שלום": 3000,
        "רב": 2000,
    })


def _arabic_lex() -> Counter:
    return Counter({
        "الكتاب": 1500,
        "الحليه": 40,
        "لمن": 1400,
        "ذلك": 33000,
        "ولا": 19000,
        "نحو": 2600,
        "مرت": 120,
        "من": 95000,
        "في": 90000,
        "و": 80000,
        "اما": 5000,
        "الر": 30,
        "ابي": 3400,
        "والا": 800,
        "سماه": 200,
        "فيما": 500,
        "ما": 40000,
    })


def test_preserves_every_character_and_repairs_hebrew_splits_and_joins() -> None:
    raw = "השלי שי ק טעה כלזאת וכתבאת על יד אלאגיד"
    res = repair_word_boundaries(raw, script="hebrew", lexicon=_hebrew_lex())
    assert res["chars_preserved"] is True
    assert re.sub(r"\s+", "", res["text"]) == re.sub(r"\s+", "", raw)
    # Disconnected words joined
    assert "השלישי" in res["text"]
    assert "קטעה" in res["text"]
    # Glued OOV words split
    assert "כל זאת" in res["text"]
    assert "וכתב את" in res["text"]
    # Valid 2-word phrase NOT falsely merged even though `עליד` exists
    assert "על יד" in res["text"]
    # Judaeo-Arabic `אל-` definite noun NOT falsely chopped into `אלא גיד`
    assert "אלאגיד" in res["text"]


def test_arabic_joins_splits_and_morphological_guards() -> None:
    raw = "ال كتاب ل من ذلكولا نحومرت في ما و اما الرابي والاسماه"
    res = repair_word_boundaries(raw, script="arabic", lexicon=_arabic_lex())
    assert res["chars_preserved"] is True
    assert re.sub(r"\s+", "", res["text"]) == re.sub(r"\s+", "", raw)
    # Bound prefix `ال` and `ل` joined
    assert "الكتاب" in res["text"]
    assert "لمن" in res["text"]
    # Glued words after non-connectors split
    assert "ذلك ولا" in res["text"]
    assert "نحو مرت" in res["text"]
    # Valid 2-word phrases & detached `و` preserved
    assert "في ما" in res["text"]
    assert "و اما" in res["text"]
    # Definite nouns NOT falsely chopped at `الر` / `والا`
    assert "الرابي" in res["text"]
    assert "والاسماه" in res["text"]


def test_viterbi_chooses_stronger_neighbor_for_dangling_fragment() -> None:
    # Dangling fragment `לי` could attach left (`שלי` freq=10) or right (`לישועה` freq=400);
    # Viterbi must attach it to the much stronger right neighbor!
    lex = Counter({
        "ש": 0,
        "לי": 2,
        "שלי": 10,
        "שועה": 1,
        "לישועה": 400,
        "שלום": 3000,
    })
    raw = "שלום לי שועה"
    res = repair_word_boundaries(raw, script="hebrew", lexicon=lex)
    assert res["text"] == "שלום לישועה"
    assert res["join_count"] == 1


def test_latin_mufi_abbreviations_and_content_threshold_not_falsely_split() -> None:
    lex = Counter({"per": 3000, "me": 500, "pes": 33, "si": 6700, "pessi": 0})
    raw = "p̾me pessi"
    res = repair_word_boundaries(raw, script="latin", lexicon=lex)
    assert res["text"] == "p̾me pessi"
    assert res["split_count"] == 0
