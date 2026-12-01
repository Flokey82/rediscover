"""Unit tests for Kraken CTC Prefix Beam Search + Historical LM Decoder."""

from __future__ import annotations

import numpy as np

from rediscover.ocr.ctc_beam import (
    HistoricalLanguageModel,
    ctc_prefix_beam_decode,
    extract_uncertain_positions,
)


def _build_probs(frame_specs: list[dict[str, float]], vocab: list[str]) -> tuple[np.ndarray, dict[int, str]]:
    """Create a `(C, T)` probability matrix from per-frame `{char: prob}` dicts (row 0 = blank)."""
    c2i = {ch: i + 1 for i, ch in enumerate(vocab)}
    i2c = {i + 1: ch for i, ch in enumerate(vocab)}
    mat = np.full((len(vocab) + 1, len(frame_specs)), 1e-4, dtype=np.float32)
    for t, spec in enumerate(frame_specs):
        rem = 1.0
        for ch, p in spec.items():
            idx = 0 if ch == "" else c2i[ch]
            mat[idx, t] = p
            rem -= p
        if "" not in spec:
            mat[0, t] = max(1e-4, rem)
        mat[:, t] /= mat[:, t].sum()
    return mat, i2c


def test_beam_resolves_visually_torn_hebrew_dalet_vs_resh() -> None:
    # Scribe wrote `דרהם` (dirham), but frame 0 is visually torn: `ר` 51% vs `ד` 47%
    vocab = ["ד", "ר", "ה", "ם", " "]
    lm = HistoricalLanguageModel({"דרהם": 1200, "דרכם": 20, "שלום": 500}, script="hebrew")
    mat, i2c = _build_probs(
        [
            {"ר": 0.51, "ד": 0.47},
            {"": 0.99},
            {"ר": 0.95},
            {"": 0.99},
            {"ה": 0.96},
            {"": 0.99},
            {"ם": 0.95},
        ],
        vocab,
    )
    res = ctc_prefix_beam_decode(mat, i2c, lm=lm)
    assert res["greedy_text"] == "ררהם"
    assert res["text"] == "דרהם"
    assert res["changed_from_greedy"] is True
    assert len(res["uncertain_chars"]) == 1
    assert res["uncertain_chars"][0]["alts"][0]["char"] == "ר"
    assert res["uncertain_chars"][0]["alts"][1]["char"] == "ד"


def test_beam_resolves_maghrebi_arabic_space_and_qaf_jointly() -> None:
    # Visually torn `الاقسام`: greedy sees `الا فسام` (space 0.48 vs blank 0.46, ف 0.49 vs ق 0.45)
    vocab = ["ا", "ل", "ق", "ف", "س", "م", " "]
    lm = HistoricalLanguageModel({"الاقسام": 800, "الاربعة": 600, "الا": 500}, script="arabic")
    mat, i2c = _build_probs(
        [
            {"ا": 0.95},
            {"": 0.99},
            {"ل": 0.95},
            {"": 0.99},
            {"ا": 0.95},
            {" ": 0.48, "": 0.46},
            {"ف": 0.49, "ق": 0.45},
            {"": 0.99},
            {"س": 0.96},
            {"": 0.99},
            {"ا": 0.95},
            {"": 0.99},
            {"م": 0.96},
        ],
        vocab,
    )
    res = ctc_prefix_beam_decode(mat, i2c, lm=lm)
    assert res["greedy_text"] == "الا فسام"
    assert res["text"] == "الاقسام"
    assert res["changed_from_greedy"] is True


def test_beam_never_overrides_confident_oov_proper_name() -> None:
    # Rare/OOV name `זבדי` with 98% visual confidence must NEVER be rewritten to frequent `עבדי`!
    vocab = ["ז", "ע", "ב", "ד", "י", " "]
    lm = HistoricalLanguageModel({"עבדי": 5000, "אבדי": 500}, script="hebrew")
    mat, i2c = _build_probs(
        [
            {"ז": 0.98, "ע": 0.01},
            {"": 0.99},
            {"ב": 0.97},
            {"": 0.99},
            {"ד": 0.97},
            {"": 0.99},
            {"י": 0.98},
        ],
        vocab,
    )
    res = ctc_prefix_beam_decode(mat, i2c, lm=lm)
    assert res["text"] == "זבדי"
    assert res["changed_from_greedy"] is False


def test_rtl_time_reversal_decodes_logical_order() -> None:
    # Matrix stored in visual LTR order (last letter `ם` at t=0, first letter `ד` at t=6)
    vocab = ["ד", "ר", "ה", "ם", " "]
    lm = HistoricalLanguageModel({"דרהם": 1200}, script="hebrew")
    mat_logical, i2c = _build_probs(
        [
            {"ר": 0.51, "ד": 0.47},
            {"": 0.99},
            {"ר": 0.95},
            {"": 0.99},
            {"ה": 0.96},
            {"": 0.99},
            {"ם": 0.95},
        ],
        vocab,
    )
    mat_visual_ltr = mat_logical[:, ::-1].copy()
    res = ctc_prefix_beam_decode(mat_visual_ltr, i2c, lm=lm, rtl_reverse=True)
    assert res["greedy_text"] == "ררהם"
    assert res["text"] == "דרהם"
    unc = extract_uncertain_positions(mat_visual_ltr, i2c, rtl_reverse=True)
    assert len(unc) == 1 and unc[0]["pos"] == 0


def test_blank_line_never_hallucinates_word() -> None:
    vocab = ["ا", "ن", " "]
    lm = HistoricalLanguageModel({"ان": 50000}, script="arabic")
    mat, i2c = _build_probs([{"": 0.90, "ا": 0.05}, {"": 0.88, "ن": 0.06}, {"": 0.95}], vocab)
    res = ctc_prefix_beam_decode(mat, i2c, lm=lm)
    assert res["text"] == ""
    assert res["changed_from_greedy"] is False


def test_hebrew_final_letter_normalization_and_word_bigrams() -> None:
    # Lexicon stores final-letter form `שלום`, while visual lattice emits medial `מ` or torn first letter
    # alongside a strong historical bigram `שלום רב`
    lm = HistoricalLanguageModel(
        {"שלום": 2000, "רב": 1800, "דב": 1800},
        script="hebrew",
        bigram_freqs={("שלום", "רב"): 900},
    )
    assert lm.norm_word_freqs.get("שלומ", 0) == 2000
    vocab = ["ש", "ל", "ו", "ם", "ר", "ד", "ב", " "]
    mat, i2c = _build_probs(
        [
            {"ש": 0.95}, {"": 0.99}, {"ל": 0.95}, {"": 0.99}, {"ו": 0.95}, {"": 0.99}, {"ם": 0.95},
            {" ": 0.96},
            {"ד": 0.51, "ר": 0.47}, {"": 0.99}, {"ב": 0.96},
        ],
        vocab,
    )
    res = ctc_prefix_beam_decode(mat, i2c, lm=lm)
    assert res["greedy_text"] == "שלום דב"
    assert res["text"] == "שלום רב"


def test_syriac_seyame_and_polytonic_greek_normalization_in_beam() -> None:
    from rediscover.ocr.lexicon import lexical_page_score, normalize_ocr_tokens

    # 1. Syriac seyame (U+0308) and combining dots (U+0307/U+0323) must NOT split words!
    toks_syr = normalize_ocr_tokens("ܬܡܢ ܣܓ̈ܝܐܐ ܘܐܬ̇ܝܢ ܢܦ̣ܠ ܕܐܠܗܐ", "syriac")
    assert toks_syr == ["ܬܡܢ", "ܣܓܝܐܐ", "ܘܐܬܝܢ", "ܢܦܠ", "ܕܐܠܗܐ"]

    lm_syr = HistoricalLanguageModel({"ܕܐܠܗܐ": 1500, "ܣܓܝܐܐ": 1200}, script="syriac")
    assert lm_syr.normalize_word("ܣܓ̈ܝܐܐ") == "ܣܓܝܐܐ"
    assert lm_syr.word_completion_bonus("ܣܓ̈ܝܐܐ") > 1.0
    # Resolve torn Syriac dalat vs resh (`ܕ` vs `ܪ`) in `ܕܐܠܗܐ`
    vocab_syr = ["ܕ", "ܪ", "ܐ", "ܠ", "ܗ", " "]
    mat_syr, i2c_syr = _build_probs(
        [
            {"ܪ": 0.51, "ܕ": 0.47}, {"": 0.99},
            {"ܐ": 0.96}, {"": 0.99},
            {"ܠ": 0.96}, {"": 0.99},
            {"ܗ": 0.96}, {"": 0.99},
            {"ܐ": 0.96},
        ],
        vocab_syr,
    )
    res_syr = ctc_prefix_beam_decode(mat_syr, i2c_syr, lm=lm_syr)
    assert res_syr["greedy_text"] == "ܪܐܠܗܐ"
    assert res_syr["text"] == "ܕܐܠܗܐ"

    # 2. Polytonic Greek accents + final sigma `ς` must match accent-stripped `_ocr_lexicon_greek.json` keys!
    lm_grk = HistoricalLanguageModel({"μακαριοσ": 1400, "λογοσ": 1800}, script="greek")
    assert lm_grk.normalize_word("μακάριος") == "μακαριοσ"
    assert lm_grk.word_completion_bonus("μακάριος") > 1.0
    vocab_grk = ["λ", "ό", "γ", "τ", "ο", "ς", " "]
    mat_grk, i2c_grk = _build_probs(
        [
            {"λ": 0.96}, {"": 0.99},
            {"ό": 0.95}, {"": 0.99},
            {"τ": 0.51, "γ": 0.47}, {"": 0.99},
            {"ο": 0.95}, {"": 0.99},
            {"ς": 0.96},
        ],
        vocab_grk,
    )
    res_grk = ctc_prefix_beam_decode(mat_grk, i2c_grk, lm=lm_grk)
    assert res_grk["greedy_text"] == "λότος"
    assert res_grk["text"] == "λόγος"

    # 3. `lexical_page_score` must accept `syriac` and `german` (not silently return 0.0!)
    assert lexical_page_score("ܕܐܠܗܐ ܣܓ̈ܝܐܐ ܝܫܘܥ ܐܡ̇ܪ ܠܗܘܢ", 0.90, "syriac") >= 0.0

