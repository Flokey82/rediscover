"""Full-Alphabet, Case/Digit/Symbol, Language-Distribution, Illuminated-Initial & Sub-Style Coverage Balancer.

Implements Rediscover's **Alphabet, Distribution & Sub-Style Coverage Rule** (`docs/FINETUNING_RECIPE.md` §1.7):
  1. Count the **entire known alphabet** of each script style, keeping **lowercase and uppercase strictly
     separate** (plus positional/final forms, script-specific diacritics/ligatures, **numbers/digits**,
     and **archival symbols/punctuation**).
  2. Compare empirical character frequencies against natural-language letter-distribution priors via
     Jensen-Shannon similarity (`1 - JSD`) to flag systematically under-represented letters (`< 0.35x`).
  3. Track **within-script sub-styles** (e.g. slanted vs. straight/upright, formal charter vs. flowing
     cursive, Caroline vs. Gothic vs. Cursiva, Sahidic vs. Bohairic) and balance them toward an even
     spread via capped inverse-frequency sampling (`max_repeat`).
  4. Track and prioritize **illuminated / decorated / sweeping calligraphic initials** (`has_illuminated_initial`)
     and emit an explicit `gap_manifest` for any `0x` missing characters that require new corpus ingestion
     or Synth Lab injection.

IMPORTANT: Always run `balance_training_lines()` **strictly on the train split only** (never val/test)
to preserve zero-leakage evaluation invariants.
"""
from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Sequence

LATIN_LOWER = "abcdefghijklmnopqrstuvwxyz"
LATIN_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
WESTERN_DIGITS = "0123456789"
COMMON_LATIN_SYMBOLS = ".,;:!?-()/\"'§¶+"
HISTORICAL_GERMAN_SYMBOLS = ".,;:!?-–()/„“\"'§¶†%+¼½¾"
MEDIEVAL_LATIN_SYMBOLS = ".,;:!?-()/¶†⁊ꝑꝓꝵ"

# ---------------------------------------------------------------------------
# 1. Full Known Canonical Alphabets per Script Style (Case-Separated, NFC)
# ---------------------------------------------------------------------------

SCRIPT_ALPHABETS: dict[str, dict[str, str]] = {
    "german_kurrent": {
        "core_lower": LATIN_LOWER,
        "core_upper": LATIN_UPPER,
        "special": "äöüÄÖÜßſ",
        "digits": WESTERN_DIGITS,
        "symbols": HISTORICAL_GERMAN_SYMBOLS,
    },
    "german_kanzlei": {
        "core_lower": LATIN_LOWER,
        "core_upper": LATIN_UPPER,
        "special": "äöüÄÖÜßſʒ",
        "digits": WESTERN_DIGITS,
        "symbols": HISTORICAL_GERMAN_SYMBOLS,
    },
    "latin_medieval": {
        "core_lower": "abcdefghiklmnopqrstuvxyzjw",
        "core_upper": LATIN_UPPER,
        "special": "ſæœ",
        "digits": WESTERN_DIGITS,
        "symbols": MEDIEVAL_LATIN_SYMBOLS,
    },
    "western_humanist_16c": {
        "core_lower": LATIN_LOWER,
        "core_upper": LATIN_UPPER,
        "special": "äöüÄÖÜßſæœ",
        "digits": WESTERN_DIGITS,
        "symbols": MEDIEVAL_LATIN_SYMBOLS,
    },
    "european_early_modern": {
        "core_lower": LATIN_LOWER,
        "core_upper": LATIN_UPPER,
        "special": "àâçéèêëîïôùûüÀÉÈÇſñ",
        "digits": WESTERN_DIGITS,
        "symbols": COMMON_LATIN_SYMBOLS,
    },
    "modern_cursive_19_20c": {
        "core_lower": LATIN_LOWER,
        "core_upper": LATIN_UPPER,
        "special": "äöüÄÖÜßéèàçñ",
        "digits": WESTERN_DIGITS,
        "symbols": HISTORICAL_GERMAN_SYMBOLS,
    },
    "greek_byzantine": {
        "core_lower": "αβγδεζηθικλμνξοπρσςτυφχψω",
        "core_upper": "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ",
        "special": "άέήίόύώἀἁἐἑἠἡἰἱὀὁὐὑὠὡᾶῆῖῦῶᾳῃῳ",
        "digits": "",
        "symbols": ".,;·:†()",
    },
    "greek_papyrus": {
        "core_lower": "αβγδεζηθικλμνξοπρσςϲτυφχψω",
        "core_upper": "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ",
        "special": "",
        "digits": "",
        "symbols": "·.,/",
    },
    "hebrew_manuscript": {
        "core_lower": "אבגדהוזחטיכלמנסעפצקרשת",
        "finals": "ךםןףץ",
        "special": "",
        "digits": "",
        "symbols": "\"'.,:()-",
    },
    "arabic_manuscript": {
        "core_lower": "ابتثجحخدذرزسشصضطظعغفقكلمنهوي",
        "special": "أإآؤئةى",
        "digits": "٠١٢٣٤٥٦٧٨٩",
        "symbols": "،؛؟.()-",
    },
    "ottoman_riqah": {
        "core_lower": "ابتثجحخدذرزسشصضطظعغفقكلمنهوي",
        "special": "پچژگڭکىةأإآؤئ",
        "digits": "٠١٢٣٤٥٦٧٨٩",
        "symbols": "،؛؟.()-/",
    },
    "persian_nastaliq": {
        "core_lower": "ابتثجحخدذرزسشصضطظعغفقلمنهو",
        "special": "پچژگکیأإآؤئة",
        "digits": "۰۱۲۳۴۵۶۷۸۹",
        "symbols": "،؛؟.()-",
    },
    "syriac_codex": {
        "core_lower": "ܐܒܓܕܗܘܙܚܛܝܟܠܡܢܣܥܦܨܩܪܫܬ",
        "special": "̣̈̇",
        "digits": "",
        "symbols": ".܀܁܂׃܄",
    },
    "coptic_codex": {
        "core_lower": "ⲁⲃⲅⲇⲉⲍⲏⲑⲓⲕⲗⲙⲛⲝⲟⲡⲣⲥⲧⲩⲫⲭⲯⲱ",
        "core_upper": "ⲀⲂⲄⲆⲈⲌⲎⲐⲒⲔⲖⲘⲚⲜⲞⲠⲢⲤⲦⲨⲪⲬⲮⲰ",
        "special": "ϣϥϧϩϫϭϯⳉ",
        "digits": "",
        "symbols": "·.,:†",
    },
    "armenian_bolorgir": {
        "core_lower": "աբգդեզէըթժիլխծկհձղճմյնշոչպջռսվտրցւփքօֆ",
        "core_upper": "ԱԲԳԴԵԶԷԸԹԺԻԼԽԾԿՀՁՂՃՄՅՆՇՈՉՊՋՌՍՎՏՐՑՒՓՔՕՖ",
        "special": "և",
        "digits": "",
        "symbols": "։՝՜՞.,",
    },
    "ethiopic_geez": {
        "core_lower": "ሀለሐመሠረሰቀበተኀነአከወዐዘየደገጠጰጸፀፈፐ",
        "special": "",
        "digits": "፩፪፫፬፭፮፯፰፱፲",
        "symbols": "፡።፣፤፥፦",
    },
    "sanskrit_devanagari": {
        "core_lower": "अआइईउऊऋएऐओऔकखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह",
        "special": "ािीुूृेैोौंः्",
        "digits": "०१२३४५६७८९",
        "symbols": "।॥ऽॐ",
    },
    "tibetan_uchen": {
        "core_lower": "ཀཁགངཅཆཇཉཏཐདནཔཕབམཙཚཛཝཞཟའཡརལཤསཧཨ",
        "special": "ིེོུ",
        "digits": "༠༡༢༣༤༥༦༧༨༩",
        "symbols": "་།༎༄༅",
    },
}

# ---------------------------------------------------------------------------
# 2. Published Natural-Language Letter-Frequency Priors (for Distribution Fit)
# ---------------------------------------------------------------------------
# Approximate canonical prose frequencies (normalized internally to sum to 1.0).
# Used strictly as a diagnostic reference (never injected into training data).

LANGUAGE_LETTER_PRIORS: dict[str, dict[str, float]] = {
    "german": {
        "e": 16.4, "n": 9.8, "i": 7.5, "s": 7.3, "r": 7.0, "a": 6.5, "t": 6.1,
        "d": 5.1, "h": 4.8, "u": 4.3, "l": 3.4, "c": 3.1, "g": 3.0, "m": 2.5,
        "o": 2.5, "b": 1.9, "w": 1.9, "f": 1.7, "k": 1.2, "z": 1.1, "p": 0.8,
        "v": 0.7, "ü": 0.7, "ä": 0.6, "ö": 0.3, "ß": 0.3, "j": 0.27, "y": 0.04,
        "x": 0.03, "q": 0.02,
    },
    "latin": {
        "i": 11.4, "e": 11.2, "a": 8.9, "u": 8.5, "t": 8.0, "s": 7.6, "r": 6.7,
        "n": 6.3, "o": 5.4, "m": 5.4, "c": 4.0, "d": 3.2, "p": 3.0, "l": 2.8,
        "q": 1.5, "b": 1.4, "g": 1.3, "v": 1.0, "f": 0.9, "h": 0.7, "x": 0.6,
        "y": 0.08, "k": 0.05, "z": 0.04,
    },
    "english_french": {
        "e": 13.7, "a": 8.1, "s": 7.1, "t": 7.8, "i": 7.3, "n": 7.0, "r": 6.3,
        "o": 6.4, "u": 4.5, "l": 4.7, "d": 4.0, "c": 3.0, "m": 2.7, "p": 2.5,
        "h": 3.5, "f": 1.6, "g": 1.4, "b": 1.2, "v": 1.3, "w": 1.2, "y": 1.1,
        "q": 0.7, "k": 0.4, "x": 0.3, "j": 0.3, "z": 0.15,
    },
    "greek": {
        "α": 10.8, "ε": 9.5, "ο": 9.1, "ν": 8.7, "ι": 8.5, "τ": 7.8, "σ": 5.5,
        "ς": 3.6, "υ": 4.6, "η": 4.4, "ρ": 4.3, "π": 4.0, "κ": 3.8, "ω": 3.2,
        "μ": 3.1, "λ": 2.7, "δ": 2.4, "γ": 1.7, "θ": 1.4, "χ": 1.2, "φ": 1.0,
        "β": 0.7, "ξ": 0.4, "ζ": 0.3, "ψ": 0.3,
    },
    "hebrew": {
        "י": 10.6, "ו": 10.2, "ה": 8.6, "ל": 7.3, "א": 6.9, "מ": 5.2, "ר": 5.6,
        "ב": 5.1, "ת": 5.0, "ש": 4.5, "נ": 3.4, "ע": 3.3, "ם": 3.0, "ד": 2.9,
        "כ": 2.5, "ח": 2.4, "ק": 2.1, "פ": 1.8, "ס": 1.5, "ן": 1.5, "צ": 1.3,
        "ג": 1.3, "ט": 1.2, "ז": 0.9, "ך": 0.8, "ף": 0.3, "ץ": 0.2,
    },
    "arabic": {
        "ا": 15.2, "ل": 12.1, "ي": 7.8, "م": 6.5, "و": 6.1, "ن": 5.8, "ر": 4.4,
        "ب": 4.3, "ت": 4.2, "ع": 3.6, "ه": 3.5, "ف": 2.9, "ك": 2.6, "ق": 2.5,
        "س": 2.5, "د": 2.4, "ح": 1.9, "ة": 1.9, "ج": 1.4, "ش": 1.3, "ص": 1.1,
        "خ": 1.0, "ذ": 0.9, "ط": 0.9, "ث": 0.8, "ض": 0.7, "ز": 0.7, "غ": 0.6,
        "ظ": 0.3,
    },
    "persian": {
        "ا": 14.5, "ی": 9.8, "ن": 7.8, "ر": 7.6, "د": 7.2, "و": 6.2, "ه": 6.0,
        "م": 5.9, "ت": 5.2, "ب": 4.5, "س": 3.5, "ک": 3.1, "ش": 2.9, "ل": 2.5,
        "ز": 2.1, "گ": 1.8, "خ": 1.4, "ف": 1.3, "ج": 1.1, "پ": 1.0, "ق": 0.9,
        "ع": 0.9, "چ": 0.8, "ح": 0.7, "ص": 0.5, "ط": 0.4, "ض": 0.3, "غ": 0.3,
        "ذ": 0.2, "ث": 0.15, "ظ": 0.15, "ژ": 0.1,
    },
}

STYLE_TO_PRIOR: dict[str, str] = {
    "german_kurrent": "german",
    "german_kanzlei": "german",
    "latin_medieval": "latin",
    "western_humanist_16c": "latin",
    "european_early_modern": "english_french",
    "modern_cursive_19_20c": "german",
    "greek_byzantine": "greek",
    "greek_papyrus": "greek",
    "hebrew_manuscript": "hebrew",
    "arabic_manuscript": "arabic",
    "ottoman_riqah": "arabic",
    "persian_nastaliq": "persian",
}

# ---------------------------------------------------------------------------
# 3. Expected Sub-Styles Within Each Script (Slanted/Straight/Book/Cursive)
# ---------------------------------------------------------------------------

EXPECTED_SUBSTYLES: dict[str, list[str]] = {
    "german_kurrent": [
        "early_17c_18c_kurrent",
        "formal_straight_ledger",
        "slanted_personal_correspondence",
        "late_suetterlin_20c",
        "mixed_antiqua_letterhead",
    ],
    "german_kanzlei": [
        "formal_charter_kanzlei",
        "civic_council_protocol",
        "flowing_cursive_codex",
        "water_damaged_archival",
        "mixed_latin_german",
    ],
    "latin_medieval": [
        "caroline_precaroline",
        "gothic_textualis",
        "gothic_cursiva",
        "hybrida_bastarda",
        "humanistica",
    ],
    "european_early_modern": [
        "english_secretary_17c",
        "french_cursive_17c_18c",
        "italian_chancery_18c",
        "modern_cursive_19c",
    ],
    "greek_byzantine": [
        "early_byzantine_10c_12c",
        "late_byzantine_13c_14c",
        "renaissance_cursive_15c_16c",
    ],
    "hebrew_manuscript": [
        "square_codex_vocalized",
        "semi_cursive_sephardic_ashkenazi",
        "documentary_genizah_cursive",
    ],
    "arabic_manuscript": [
        "classical_naskh_codex",
        "maghrebi_andalusi",
        "documentary_cursive",
    ],
    "ottoman_riqah": [
        "chancery_riqah",
        "classical_ottoman_naskh_taliq",
    ],
    "coptic_codex": [
        "sahidic_uncial",
        "bohairic_thick_nib",
    ],
    "syriac_codex": [
        "estrangelo",
        "serto_west_syriac",
        "east_syriac_alqosh",
    ],
}

# Mapping local corpus folder names -> canonical within-script sub-style tag
CORPUS_TO_SUBSTYLE: dict[str, str] = {
    "s13_german_dresden_kurrent": "early_17c_18c_kurrent",
    "german_dresden_hofdiarium_1665": "early_17c_18c_kurrent",
    "german_dresden_hofdiarium_1653": "early_17c_18c_kurrent",
    "s13_german_kurrent_19c_swiss": "formal_straight_ledger",
    "german_semper_manuscripts_19c": "slanted_personal_correspondence",
    "german_semper_proofs_19c": "mixed_antiqua_letterhead",
    "german_stabs_ratsbuch_16c": "civic_council_protocol",
    "s13_german_bbaw_kanzlei": "formal_charter_kanzlei",
    "s13_german_bbaw_waterdamaged": "water_damaged_archival",
    "s13_german_icfhr2016_kanzlei": "civic_council_protocol",
    "em_bullinger_lat_deu_16c": "mixed_latin_german",
    "latin_catmus_caroline": "caroline_precaroline",
    "latin_onb_2160_9c_carol": "caroline_precaroline",
    "latin_onb_473_1239_carol": "caroline_precaroline",
    "latin_onb_3445_piccolomini_15c": "humanistica",
    "em_gwalther_16c_humanist": "swiss_humanist_16c",
    "em_bullinger_lat_deu_16c": "swiss_humanist_16c",
    "latin_catmus_textualis": "gothic_textualis",
    "latin_paris_bible_gothic": "gothic_textualis",
    "latin_onb_3891_13c": "gothic_textualis",
    "latin_catmus_cursiva": "gothic_cursiva",
    "latin_catmus_hybrida": "hybrida_bastarda",
    "latin_transcriboquest_2025": "hybrida_bastarda",
    "italian_htromance_med": "gothic_cursiva",
    "latin_catmus_humanistica": "humanistica",
    "em_english_sloane_17c": "english_secretary_17c",
    "s13_french_cremma17": "french_cursive_17c_18c",
    "s13_french_cremma18": "french_cursive_17c_18c",
    "em_italian_episearch_18c": "italian_chancery_18c",
    "em_catmus_modern_multilang": "modern_cursive_19c",
    "german_scads_handwriting_ccby": "modern_german_cursive_20c",
    "greek_palatine_anthology_10c": "early_byzantine_10c_12c",
    "greek_hpgtr_barocci": "early_byzantine_10c_12c",
    "greek_stavronikita_14c": "late_byzantine_13c_14c",
    "greek_dresden_a151": "late_byzantine_13c_14c",
    "s13_greek_bnf1360": "late_byzantine_13c_14c",
    "greek_eparchos_16c": "renaissance_cursive_15c_16c",
    "greek_stavronikita_15c": "renaissance_cursive_15c_16c",
    "greek_stavronikita_79_16c": "renaissance_cursive_15c_16c",
    "greek_vat2228_phil130": "renaissance_cursive_15c_16c",
    "greek_patrologia_graeca_ccby": "renaissance_cursive_15c_16c",
    "greek_zenon_papyri_ccby": "ptolemaic_documentary_3bce",
    "s13_greek_helldate": "hellenistic_dated_papyri",
    "w5_greek_icdar2023_papyri": "literary_homer_papyri",
    "hebrew_biblia_med": "square_codex_vocalized",
    "hebrew_heocr_historical_cc0": "semi_cursive_sephardic_ashkenazi",
    "arabic_rasam2_extra": "maghrebi_andalusi",
    "s13_arabic_agapet": "classical_naskh_codex",
    "s13_arabic_haam": "documentary_cursive",
    "ottoman_makhzan_nc": "chancery_riqah",
    "ottoman_akis_apache": "chancery_riqah",
    "persian_hpmd_nc": "classical_persian_nastaliq",
    "nastaliq_nust_uhwr": "unconstrained_handwritten_nastaliq",
    "exotic_htr_gt/coptic_scam": "sahidic_uncial",
    "syriac_stmarks_36_12c": "estrangelo",
    "syriac_onb_syr1": "serto_west_syriac",
    "s13_syriac_alqosh65": "east_syriac_alqosh",
}


# ---------------------------------------------------------------------------
# 4. Distribution Fit & Sub-Style Balance Analytics
# ---------------------------------------------------------------------------

def compute_distribution_fit(
    char_counts: Counter[str] | dict[str, int],
    prior_name: str,
    *,
    underrep_ratio: float = 0.35,
    overrep_ratio: float = 2.5,
) -> dict[str, Any]:
    """Compare empirical character counts (case-folded ONLY for the language-distribution check,
    while preserving exact case counts everywhere else) against a canonical language prior.

    Returns Jensen-Shannon similarity (`fit_score` in `[0, 1]`), `jsd`, and lists of
    under-represented (`< 0.35x` expected) and over-represented (`> 2.5x` expected) letters.
    """
    raw_prior = LANGUAGE_LETTER_PRIORS.get(prior_name)
    if not raw_prior:
        return {"prior": prior_name, "available": False}

    p_sum = sum(raw_prior.values())
    prior = {k: v / p_sum for k, v in raw_prior.items()}

    # Sum exact char + uppercase counterpart ONLY when evaluating general language prose share
    emp_raw: dict[str, float] = {}
    for ch in prior:
        # Handle scripts with case (Latin/Greek) vs unicameral (Arabic/Hebrew/Persian)
        up = ch.upper()
        c = float(char_counts.get(ch, 0))
        if up != ch and up not in prior:
            c += float(char_counts.get(up, 0))
        emp_raw[ch] = c

    tot = sum(emp_raw.values())
    if tot <= 0:
        return {
            "prior": prior_name,
            "available": True,
            "fit_score": 0.0,
            "jsd": 1.0,
            "underrepresented": [{"char": ch, "ratio": 0.0, "expected_pct": round(p * 100, 2), "actual_pct": 0.0} for ch, p in prior.items()],
            "overrepresented": [],
        }

    emp = {k: v / tot for k, v in emp_raw.items()}

    # Jensen-Shannon divergence (base 2, bounded in [0, 1])
    jsd = 0.0
    for ch, p in prior.items():
        q = emp[ch]
        m = 0.5 * (p + q)
        if p > 0 and m > 0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0 and m > 0:
            jsd += 0.5 * q * math.log2(q / m)

    underrep = []
    overrep = []
    for ch, p in sorted(prior.items(), key=lambda kv: -kv[1]):
        q = emp[ch]
        ratio = q / p if p > 0 else 1.0
        if p >= 0.002 and ratio < underrep_ratio:
            underrep.append({
                "char": ch,
                "ratio": round(ratio, 3),
                "expected_pct": round(p * 100, 2),
                "actual_pct": round(q * 100, 2),
                "count": int(emp_raw[ch]),
            })
        elif p >= 0.003 and ratio > overrep_ratio:
            overrep.append({
                "char": ch,
                "ratio": round(ratio, 2),
                "expected_pct": round(p * 100, 2),
                "actual_pct": round(q * 100, 2),
                "count": int(emp_raw[ch]),
            })

    return {
        "prior": prior_name,
        "available": True,
        "fit_score": round(max(0.0, 1.0 - jsd), 4),
        "jsd": round(jsd, 4),
        "underrepresented": underrep,
        "overrepresented": overrep,
    }


def audit_substyle_balance(
    substyle_line_counts: dict[str, int],
    *,
    style: str,
) -> dict[str, Any]:
    """Measure how evenly within-script sub-styles (e.g. slanted vs straight, formal vs cursive) are covered."""
    expected = EXPECTED_SUBSTYLES.get(style, [])
    present = {k: int(v) for k, v in substyle_line_counts.items() if int(v) > 0}
    total = sum(present.values())
    missing_substyles = [s for s in expected if present.get(s, 0) == 0]

    if total == 0 or not present:
        return {
            "expected_substyles": expected,
            "present_counts": present,
            "missing_substyles": missing_substyles,
            "balance_entropy": 0.0,
            "max_share": 1.0 if present else 0.0,
            "dominant_substyle": None,
            "is_skewed": True,
        }

    probs = [v / float(total) for v in present.values()]
    denom = math.log2(max(2, len(expected) if expected else len(present)))
    entropy = -sum(p * math.log2(p) for p in probs if p > 0) / denom
    dom_name, dom_cnt = max(present.items(), key=lambda kv: kv[1])
    max_share = dom_cnt / float(total)
    return {
        "expected_substyles": expected,
        "present_counts": present,
        "missing_substyles": missing_substyles,
        "balance_entropy": round(min(1.0, max(0.0, entropy)), 3),
        "max_share": round(max_share, 3),
        "dominant_substyle": dom_name,
        "is_skewed": bool(max_share >= 0.70 or len(missing_substyles) > 0),
    }


# ---------------------------------------------------------------------------
# 5. Train-Split-Only Sub-Style & Rare-Glyph Balancer
# ---------------------------------------------------------------------------

def summarize_alphabet_counts(
    records: Sequence[dict[str, Any]],
    *,
    style: str,
    text_key: str = "text",
) -> dict[str, Any]:
    """Count exact NFC characters separately across lower/upper/finals/special/digits/symbols."""
    groups = SCRIPT_ALPHABETS.get(style, {})
    counts: Counter[str] = Counter()
    illum_count = 0
    substyle_counts: Counter[str] = Counter()
    for rec in records:
        txt = unicodedata.normalize("NFC", str(rec.get(text_key, "")))
        counts.update(txt)
        if rec.get("has_illuminated_initial"):
            illum_count += 1
        ss = str(rec.get("substyle") or "unspecified")
        substyle_counts[ss] += 1

    group_counts: dict[str, dict[str, int]] = {}
    for gname, charset in groups.items():
        if charset:
            group_counts[gname] = {ch: int(counts.get(ch, 0)) for ch in charset}

    prior_name = STYLE_TO_PRIOR.get(style)
    dist_fit = compute_distribution_fit(counts, prior_name) if prior_name else {"available": False}
    ss_bal = audit_substyle_balance(dict(substyle_counts), style=style)
    return {
        "n_lines": len(records),
        "group_counts": group_counts,
        "illuminated_initial_lines": illum_count,
        "distribution_fit": dist_fit,
        "substyle_balance": ss_bal,
    }


def balance_training_lines(
    train_records: Sequence[dict[str, Any]],
    *,
    style: str,
    min_char_floor: int = 50,
    max_repeat: int = 4,
    balance_substyles: bool = True,
    boost_illuminated: bool = True,
    illuminated_target_frac: float = 0.05,
    text_key: str = "text",
) -> dict[str, Any]:
    """Deterministically balance a **train-split-only** list of HTR line records.

    Applies two capped, non-destructive balancing passes (never mutating input dicts):
      1. **Even Sub-Style Spread:** Upsamples under-represented within-style sub-styles
         (e.g. slanted personal letters vs. straight ledger hands) toward the median/mean
         sub-style size, capped at `max_repeat`.
      2. **Rare-Character & Illuminated-Initial Lift:** Upsamples lines carrying under-floor
         characters (`< min_char_floor` across `core_lower`, `core_upper`, `finals`, `special`,
         `digits`, and `symbols` — uppercase and lowercase counted separately!) or flagged
         `has_illuminated_initial=True`, capped so no line exceeds `max_repeat` total copies.

    Returns:
      - `balanced_records`: new list of record dicts (safe to serialize into `.arrow` train lists)
      - `before_stats` / `after_stats`: full case-separated coverage + distribution fit + sub-style entropy
      - `gap_manifest`: actionable list of `0x` missing chars, remaining `< min_char_floor` chars,
        missing sub-styles, and illuminated-initial deficits that require new corpus ingestion or Synth Lab.
    """
    if max_repeat < 1:
        raise ValueError("max_repeat must be >= 1")

    recs = [dict(r) for r in train_records]
    before = summarize_alphabet_counts(recs, style=style, text_key=text_key)
    if not recs:
        return {
            "balanced_records": [],
            "before_stats": before,
            "after_stats": before,
            "gap_manifest": {"missing_chars": [], "below_floor_chars": [], "missing_substyles": EXPECTED_SUBSTYLES.get(style, []), "illuminated_deficit": 1},
        }

    repeats = [1] * len(recs)
    groups = SCRIPT_ALPHABETS.get(style, {})
    tracked_chars = "".join(v for v in groups.values() if v)
    norm_texts = [unicodedata.normalize("NFC", str(r.get(text_key, ""))) for r in recs]

    # Pass 1: Even within-script sub-style spread (e.g., straight vs slanted, charter vs cursive)
    if balance_substyles:
        by_ss: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(recs):
            by_ss[str(r.get("substyle") or "unspecified")].append(i)
        if len(by_ss) >= 2:
            target_n = max(len(idxs) for idxs in by_ss.values())
            for ss, idxs in by_ss.items():
                cur_n = len(idxs)
                if cur_n < target_n:
                    factor = min(max_repeat, max(1, int(round(target_n / float(cur_n)))))
                    for i in idxs:
                        repeats[i] = max(repeats[i], factor)

    # Compute current effective counts after Pass 1
    eff_counts: Counter[str] = Counter()
    for i, txt in enumerate(norm_texts):
        for ch, c in Counter(txt).items():
            eff_counts[ch] += c * repeats[i]

    # Pass 2: Targeted lift for rare lowercase, uppercase, finals, special, digits, and symbols
    if tracked_chars and min_char_floor > 0:
        # Index lines containing each tracked character
        char_to_lines: dict[str, list[int]] = defaultdict(list)
        for i, txt in enumerate(norm_texts):
            for ch in set(txt):
                if ch in tracked_chars:
                    char_to_lines[ch].append(i)

        # Process rarest non-zero tracked characters first (greedy lift up to min_char_floor)
        rare_chars = sorted(
            [ch for ch in tracked_chars if 0 < eff_counts.get(ch, 0) < min_char_floor],
            key=lambda ch: eff_counts.get(ch, 0),
        )
        for ch in rare_chars:
            cand_idxs = [i for i in char_to_lines.get(ch, []) if repeats[i] < max_repeat]
            # Prefer lines with higher density of `ch` and currently lowest repeat count
            cand_idxs.sort(key=lambda i: (repeats[i], -norm_texts[i].count(ch)))
            while eff_counts[ch] < min_char_floor and cand_idxs:
                progressed = False
                for i in list(cand_idxs):
                    if eff_counts[ch] >= min_char_floor:
                        break
                    if repeats[i] >= max_repeat:
                        cand_idxs.remove(i)
                        continue
                    repeats[i] += 1
                    progressed = True
                    for c_ch, c_n in Counter(norm_texts[i]).items():
                        eff_counts[c_ch] += c_n
                if not progressed:
                    break

    # Pass 2b: Boost illuminated / decorated initial lines toward target fraction
    if boost_illuminated:
        illum_idxs = [i for i, r in enumerate(recs) if r.get("has_illuminated_initial")]
        if illum_idxs:
            total_eff = sum(repeats)
            cur_illum = sum(repeats[i] for i in illum_idxs)
            target_illum = max(1, int(math.ceil(total_eff * illuminated_target_frac)))
            while cur_illum < target_illum:
                progressed = False
                for i in illum_idxs:
                    if cur_illum >= target_illum:
                        break
                    if repeats[i] < max_repeat:
                        repeats[i] += 1
                        cur_illum += 1
                        progressed = True
                if not progressed:
                    break

    balanced: list[dict[str, Any]] = []
    for i, r in enumerate(recs):
        for copy_idx in range(repeats[i]):
            item = dict(r)
            if copy_idx > 0:
                item["_balance_copy"] = copy_idx
            balanced.append(item)

    after = summarize_alphabet_counts(balanced, style=style, text_key=text_key)

    # Build explicit gap manifest for Synth Lab / Corpus Ingestion
    missing_chars: list[dict[str, str]] = []
    below_floor: list[dict[str, Any]] = []
    for gname, gmap in after["group_counts"].items():
        for ch, cnt in gmap.items():
            if cnt == 0:
                missing_chars.append({"char": ch, "group": gname, "code": f"U+{ord(ch):04X}"})
            elif cnt < min_char_floor:
                below_floor.append({"char": ch, "group": gname, "count": cnt, "needed": min_char_floor - cnt})

    return {
        "balanced_records": balanced,
        "before_stats": before,
        "after_stats": after,
        "repeat_histogram": dict(Counter(repeats)),
        "gap_manifest": {
            "style": style,
            "missing_chars": missing_chars,
            "below_floor_chars": below_floor,
            "missing_substyles": after["substyle_balance"]["missing_substyles"],
            "illuminated_initial_lines": after["illuminated_initial_lines"],
            "needs_illuminated_initials": after["illuminated_initial_lines"] == 0,
            "underrepresented_vs_language": after["distribution_fit"].get("underrepresented", []),
        },
    }
