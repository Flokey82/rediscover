"""Unit tests for full-alphabet, case-separated, symbol, language-distribution, illuminated-initial, and sub-style balancing."""
from __future__ import annotations

from collections import Counter

from rediscover.ocr.datasets.char_balancer import (
    SCRIPT_ALPHABETS,
    audit_substyle_balance,
    balance_training_lines,
    compute_distribution_fit,
    summarize_alphabet_counts,
)


def test_case_separated_digits_and_symbols_counting() -> None:
    records = [
        {"id": "1", "text": "Österreich 1888: Äpfel & Übermaß (§ 4, ½ Pfund).", "substyle": "slanted_personal_correspondence"},
        {"id": "2", "text": "österreich äpfel übermaß ohne großbuchstaben", "substyle": "formal_straight_ledger"},
    ]
    st = summarize_alphabet_counts(records, style="german_kurrent")
    gc = st["group_counts"]
    # Uppercase and lowercase MUST be counted strictly separately!
    assert gc["special"]["Ö"] == 1
    assert gc["special"]["ö"] == 1
    assert gc["special"]["Ä"] == 1
    assert gc["special"]["ä"] == 1
    assert gc["special"]["Ü"] == 1
    assert gc["special"]["ü"] == 1
    assert gc["core_upper"]["P"] == 1
    assert gc["core_lower"]["p"] == 2  # Äpfel, äpfel
    assert gc["digits"]["8"] == 3
    assert gc["digits"]["9"] == 0
    assert gc["symbols"]["§"] == 1
    assert gc["symbols"]["½"] == 1


def test_language_distribution_fit_detects_missing_and_skewed_letters() -> None:
    # Realistic German prose snippet vs heavily skewed snippet missing 'r', 'n', 's'
    balanced_counts = Counter(
        "Der Kaiser und die Kaiserin reisten nach Wien und sprachen mit den Bürgern über neue Quellen, Ärzte und Schulen." * 20
    )
    skewed_counts = Counter("eeeeeaaaaa" * 50)
    fit_ok = compute_distribution_fit(balanced_counts, "german")
    fit_bad = compute_distribution_fit(skewed_counts, "german")
    assert fit_ok["available"] is True
    assert fit_ok["fit_score"] > fit_bad["fit_score"]
    assert fit_ok["fit_score"] > 0.85
    under_chars = {u["char"] for u in fit_bad["underrepresented"]}
    assert {"n", "r", "s", "i", "t"}.issubset(under_chars)


def test_substyle_even_spread_and_rare_glyph_and_illuminated_lift() -> None:
    # 20 straight ledger lines (no Q/X/Ö) + 4 slanted personal lines (carrying Ö, Ä, Q, and 1 illuminated initial)
    train = [
        {"id": f"st_{i}", "text": "den 12. mai 1870 zahlung an herrn meier 15 gulden", "substyle": "formal_straight_ledger"}
        for i in range(20)
    ] + [
        {
            "id": "sl_0",
            "text": "Österreichische Quellen über Ärzte und Quartiere (1895).",
            "substyle": "slanted_personal_correspondence",
            "has_illuminated_initial": True,
        },
        {
            "id": "sl_1",
            "text": "Überraschung in Österreich: Qualität und Übersicht!",
            "substyle": "slanted_personal_correspondence",
        },
        {
            "id": "sl_2",
            "text": "Ältere Briefe aus Ödenburg mit Fragezeichen?",
            "substyle": "slanted_personal_correspondence",
        },
        {
            "id": "sl_3",
            "text": "Quittung Nr. 47: § 9 und ½ Thaler.",
            "substyle": "slanted_personal_correspondence",
        },
    ]

    res = balance_training_lines(
        train,
        style="german_kurrent",
        min_char_floor=8,
        max_repeat=4,
        balance_substyles=True,
        boost_illuminated=True,
        illuminated_target_frac=0.10,
    )

    # Original input list must remain unmodified
    assert len(train) == 24
    assert "_balance_copy" not in train[20]

    # Sub-style entropy improved and slanted lines lifted up to max_repeat=4 (4 * 4 = 16 vs 20 straight)
    before_ss = res["before_stats"]["substyle_balance"]
    after_ss = res["after_stats"]["substyle_balance"]
    assert after_ss["present_counts"]["slanted_personal_correspondence"] == 16
    assert after_ss["balance_entropy"] > before_ss["balance_entropy"]
    assert after_ss["max_share"] < before_ss["max_share"]

    # Rare uppercase umlauts and capitals lifted by 4x without exceeding max_repeat
    assert res["after_stats"]["group_counts"]["special"]["Ö"] == 12  # 3 * 4
    assert res["after_stats"]["group_counts"]["special"]["Ä"] == 8   # 2 * 4
    assert res["after_stats"]["group_counts"]["core_upper"]["Q"] == 16  # 4 * 4
    assert res["after_stats"]["illuminated_initial_lines"] == 4

    # Completely absent letters ('X', 'Y') are explicitly reported in gap_manifest for Synth Lab / corpus pull
    missing_set = {(m["char"], m["group"]) for m in res["gap_manifest"]["missing_chars"]}
    assert ("X", "core_upper") in missing_set
    assert ("Y", "core_upper") in missing_set
    assert "late_suetterlin_20c" in res["gap_manifest"]["missing_substyles"]


def test_coptic_bohairic_and_persian_gaf_alphabets_registered() -> None:
    assert "ϧ" in SCRIPT_ALPHABETS["coptic_codex"]["special"]
    assert "Ⲁ" in SCRIPT_ALPHABETS["coptic_codex"]["core_upper"]
    assert "گ" in SCRIPT_ALPHABETS["persian_nastaliq"]["special"]
    assert "۰" in SCRIPT_ALPHABETS["persian_nastaliq"]["digits"]
    ss = audit_substyle_balance({"sahidic_uncial": 1445}, style="coptic_codex")
    assert "bohairic_thick_nib" in ss["missing_substyles"]
    assert ss["is_skewed"] is True
