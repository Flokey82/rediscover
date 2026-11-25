"""Syriac normalization, Latin romanization, and Syriac <-> Arabic consonant-skeleton etymon bridge.

Premodern Arabic medicine (Hunayn ibn Ishaq, Ibn Masawayh, al-Razi, Ibn Sina, Ibn al-Baytar)
absorbed hundreds of pharmacological, botanical, and anatomical terms via Syriac intermediary
translations of Galen and Dioscorides (e.g., Syriac ܥܩܪܐ *eqara* -> Arabic عقار *aqqar*;
ܙܘܦܐ *zufa* -> زوفا; ܐܦܣܢܬܝܢ *afsantin* -> افسنتين; ܩܠܝܡܝܐ *qlimiya* -> اقليميا).
"""

from __future__ import annotations

import re

from rediscover.domains.arabic_premodern.rasm import normalize_arabic, to_rasm

# Syriac Unicode block: U+0700-U+074F
# Letters: U+0710 (Alaph) through U+072C (Taw), plus Garshuni/Persian letters U+072D-U+072F
SYRIAC_LETTER_RE = re.compile(r"[\u0710-\u072F]+")
# Diacritics, vowel points, rukkakha/qushshaya, syame (U+0308), punctuation
SYRIAC_DIACRITIC_RE = re.compile(r"[\u0700-\u070F\u0730-\u074F\u0300-\u036F\u0640]")

# Syriac consonant -> canonical Arabic base letter (before rasm collapsing)
SYRIAC_TO_ARABIC_CHAR: dict[str, str] = {
    "\u0710": "ا",  # Alaph ܐ
    "\u0712": "ب",  # Beth ܒ
    "\u0713": "ج",  # Gamal ܓ
    "\u0714": "ج",  # Gamal Garshuni
    "\u0715": "د",  # Dalath ܕ
    "\u0716": "د",  # Dotless Dalath/Rish
    "\u0717": "ه",  # He ܗ
    "\u0718": "و",  # Waw waw ܘ
    "\u0719": "ز",  # Zain ܙ
    "\u071A": "ح",  # Heth ܚ
    "\u071B": "ط",  # Teth ܛ
    "\u071C": "ط",  # Teth Garshuni
    "\u071D": "ي",  # Yudh ܝ
    "\u071E": "ي",  # Yudh He
    "\u071F": "ك",  # Kaph ܟ
    "\u0720": "ل",  # Lamadh ܠ
    "\u0721": "م",  # Mim ܡ
    "\u0722": "ن",  # Nun ܢ
    "\u0723": "س",  # Semkath ܣ
    "\u0724": "س",  # Final Semkath ܤ
    "\u0725": "ع",  # E ܥ
    "\u0726": "ف",  # Pe ܦ
    "\u0727": "ف",  # Reversed Pe
    "\u0728": "ص",  # Sadhe ܨ
    "\u0729": "ق",  # Qaph ܩ
    "\u072A": "ر",  # Rish ܪ
    "\u072B": "ش",  # Shin ܫ
    "\u072C": "ت",  # Taw ܬ
    "\u072D": "ب",  # Persian Bheth
    "\u072E": "ج",  # Persian Ghamal
    "\u072F": "د",  # Persian Dhalath
}

# Readable Latin romanization for users who do not read Syriac
SYRIAC_TO_LATIN: dict[str, str] = {
    "\u0710": "ʾ",
    "\u0712": "b",
    "\u0713": "g",
    "\u0714": "g",
    "\u0715": "d",
    "\u0716": "d",
    "\u0717": "h",
    "\u0718": "w",
    "\u0719": "z",
    "\u071A": "ḥ",
    "\u071B": "ṭ",
    "\u071C": "ṭ",
    "\u071D": "y",
    "\u071E": "y",
    "\u071F": "k",
    "\u0720": "l",
    "\u0721": "m",
    "\u0722": "n",
    "\u0723": "s",
    "\u0724": "s",
    "\u0725": "ʿ",
    "\u0726": "p",
    "\u0727": "p",
    "\u0728": "ṣ",
    "\u0729": "q",
    "\u072A": "r",
    "\u072B": "sh",
    "\u072C": "t",
    "\u072D": "v",
    "\u072E": "gh",
    "\u072F": "dh",
}

# Cross-Semitic consonant-skeleton mapping (collapses Arabic/Syriac loanword shifts
# such as Syriac p/f, g/j/gh, k/kh, s/sh/ṣ, t/ṭ/th, d/dh, q/k, while preserving root consonants).
ARABIC_TO_SEMITIC_SKEL: dict[str, str] = {
    "ا": "",  # mater lectionis alif (optional medial/final)
    "أ": "",
    "إ": "",
    "آ": "",
    "ى": "",
    "و": "",  # mater lectionis waw (dropped for core consonant skeleton)
    "ي": "",  # mater lectionis ya
    "ه": "h",
    "ة": "",  # Arabic fem ending often matches Syriac -a/-ta
    "ب": "b",
    "ت": "t",
    "ث": "t",
    "ط": "t",
    "ج": "g",
    "ح": "h",
    "خ": "k",
    "د": "d",
    "ذ": "d",
    "ر": "r",
    "ز": "z",
    "س": "s",
    "ش": "s",
    "ص": "s",
    "ض": "d",
    "ظ": "t",
    "ع": "c",
    "غ": "g",
    "ف": "p",
    "ق": "q",
    "ك": "k",
    "ل": "l",
    "م": "m",
    "ن": "n",
}

SYRIAC_TO_SEMITIC_SKEL: dict[str, str] = {
    "\u0710": "",  # Alaph
    "\u0712": "b",
    "\u0713": "g",
    "\u0714": "g",
    "\u0715": "d",
    "\u0716": "d",
    "\u0717": "h",
    "\u0718": "",  # Waw
    "\u0719": "z",
    "\u071A": "h",
    "\u071B": "t",
    "\u071C": "t",
    "\u071D": "",  # Yudh
    "\u071E": "",
    "\u071F": "k",
    "\u0720": "l",
    "\u0721": "m",
    "\u0722": "n",
    "\u0723": "s",
    "\u0724": "s",
    "\u0725": "c",
    "\u0726": "p",
    "\u0727": "p",
    "\u0728": "s",
    "\u0729": "q",
    "\u072A": "r",
    "\u072B": "s",
    "\u072C": "t",
    "\u072D": "b",
    "\u072E": "g",
    "\u072F": "d",
}

# Common Syriac one-letter proclitics: ܕ (of/that), ܘ (and), ܒ (in), ܠ (to/for)
SYRIAC_PROCLITICS = ("\u0715", "\u0718", "\u0712", "\u0720")


def normalize_syriac(text: str) -> str:
    """Strip Syriac vocalization, syame dots, and punctuation, leaving pure consonantal letters."""
    return SYRIAC_DIACRITIC_RE.sub("", text).strip()


def tokenize_syriac(text: str) -> list[str]:
    """Extract normalized Syriac consonantal word tokens from a string."""
    cleaned = normalize_syriac(text)
    return SYRIAC_LETTER_RE.findall(cleaned)


def romanize_syriac(word: str) -> str:
    """Instant scholarly Latin transliteration of a Syriac consonantal word."""
    norm = normalize_syriac(word)
    out = "".join(SYRIAC_TO_LATIN.get(ch, ch) for ch in norm)
    # Clean initial glottal / readability
    return out


def strip_syriac_proclitics(word: str) -> str:
    """Conservatively peel leading Syriac b/d/w/l proclitics if stem remains >= 3 chars."""
    w = normalize_syriac(word)
    while len(w) >= 5 and w[0] in SYRIAC_PROCLITICS:
        w = w[1:]
    return w


def syriac_to_arabic_rasm(word: str) -> str:
    """Project a Syriac word directly onto Rediscover's Arabic positional rasm space."""
    w = strip_syriac_proclitics(word)
    # Strip Syriac emphatic state suffix -ā (final Alaph) when stem is >= 4 chars,
    # except preserve if it looks like a Greek/Persian -a loan ending
    ar = "".join(SYRIAC_TO_ARABIC_CHAR.get(ch, "") for ch in w)
    return to_rasm(ar)


def _collapse_doubles(s: str) -> str:
    if not s:
        return ""
    out = [s[0]]
    for ch in s[1:]:
        if ch != out[-1]:
            out.append(ch)
    return "".join(out)


def syriac_to_semitic_skeleton(word: str, strip_prefix: bool = True) -> str:
    """Build a vowelless cross-Semitic consonant skeleton for etymon matching against Arabic."""
    w = strip_syriac_proclitics(word) if strip_prefix else normalize_syriac(word)
    # Strip common Syriac plural/abstract/emphatic endings (-wtʾ, -tʾ, -yn, -ʾ) when long enough
    if len(w) >= 5 and w.endswith("\u0710"):  # final alaph
        w = w[:-1]
    skel = "".join(SYRIAC_TO_SEMITIC_SKEL.get(ch, "") for ch in w)
    return _collapse_doubles(skel)


def arabic_to_semitic_skeleton(word: str) -> str:
    """Build the matching vowelless cross-Semitic consonant skeleton for an Arabic word."""
    w = normalize_arabic(word)
    if w.startswith("ال") and len(w) >= 5:
        w = w[2:]
    skel = "".join(ARABIC_TO_SEMITIC_SKEL.get(ch, "") for ch in w)
    return _collapse_doubles(skel)


def syriac_to_dotless_skeleton(word: str) -> str:
    """Even more tolerant skeleton collapsing Syriac dālath/rēsh (ܕ/ܪ) dot confusion."""
    return syriac_to_semitic_skeleton(word).replace("r", "d")


def arabic_to_dotless_skeleton(word: str) -> str:
    """Matching d/r-collapsed skeleton for Arabic words (catches Syriac d/r transmission slips!)."""
    return arabic_to_semitic_skeleton(word).replace("r", "d")
