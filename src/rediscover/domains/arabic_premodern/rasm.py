"""Arabic normalization, positional rasm skeletonization, and conservative clitic analysis."""

from __future__ import annotations

import re

from rediscover.domains.arabic_premodern.judeo_arabic import (
    HEBREW_WORD_RE,
    is_hebrew_script,
    judeo_arabic_to_arabic_approx,
    judeo_arabic_to_rasm,
)

# Arabic letters (excluding diacritics & tatweel) OR Hebrew-script Judaeo-Arabic words
ARABIC_WORD_RE = re.compile(
    r"(?:[\u0621-\u064a\u0671][\u0621-\u064a\u064b-\u065f\u0670\u0671\u0640]*|"
    r"[\u05d0-\u05ea][\u0591-\u05c7\u05d0-\u05ea\"']*)"
)

# Precompile official PyArabic tashkeel/tatweel + Quranic annotation marks into ONE C-speed regex
try:
    import pyarabic.araby as _araby

    _PYARABIC_MARKS = "".join(
        ch for ch in (*_araby.TASHKEEL, _araby.TATWEEL, _araby.SMALL_ALEF) if ch
    )
    DIACRITICS_AND_TATWEEL_RE = re.compile(
        "[" + re.escape(_PYARABIC_MARKS) + r"\u0640\u064b-\u065f\u0670\u06d6-\u06ed]+"
    )
except Exception:
    DIACRITICS_AND_TATWEEL_RE = re.compile(r"[\u0640\u064b-\u065f\u0670\u06d6-\u06ed]+")

# Standard orthographic normalization table (preserves dotted letter identity)
ORTHO_NORM_TABLE = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ة": "ه",
        "ؤ": "و",
        "ئ": "ي",
    }
)

# Non-final positional rasm mapping (medial/initial letters lose i'jam dots)
# Standard paleographic archigraphemes:
#   ب ت ث ن ي ى ئ -> ٮ (dotless tooth)
#   ج ح خ -> ح
#   د ذ -> د
#   ر ز -> ر
#   س ش -> س
#   ص ض -> ص
#   ط ظ -> ط
#   ع غ -> ع
#   ف ق -> ڡ (dotless feh/qaf)
RASM_NONFINAL_MAP: dict[str, str] = {
    "ا": "ا",
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ب": "ٮ",
    "ت": "ٮ",
    "ث": "ٮ",
    "ج": "ح",
    "ح": "ح",
    "خ": "ح",
    "د": "د",
    "ذ": "د",
    "ر": "ر",
    "ز": "ر",
    "س": "س",
    "ش": "س",
    "ص": "ص",
    "ض": "ص",
    "ط": "ط",
    "ظ": "ط",
    "ع": "ع",
    "غ": "ع",
    "ف": "ڡ",
    "ق": "ڡ",
    "ك": "ك",
    "ل": "ل",
    "م": "م",
    "ن": "ٮ",
    "ه": "ه",
    "ة": "ه",
    "و": "و",
    "ؤ": "و",
    "ي": "ٮ",
    "ى": "ٮ",
    "ئ": "ٮ",
    "ء": "",
}

# In final position, ن (ں) and ي/ى (ى) have distinct paleographic tails compared to ب/ت/ث (ٮ)
RASM_FINAL_OVERRIDES: dict[str, str] = {
    "ن": "ں",
    "ي": "ى",
    "ى": "ى",
    "ئ": "ى",
}

# Common classical Arabic function words & particles (always known)
ARABIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "في", "من", "الي", "علي", "عن", "مع", "عند", "بين", "بعد", "قبل", "تحت", "فوق",
        "ان", "انه", "انها", "انهم", "لان", "بان", "كان", "كانت", "كانوا", "يكون", "تكون",
        "هذا", "هذه", "ذلك", "تلك", "الذي", "التي", "الذين", "اللاتي", "هو", "هي", "هم",
        "هما", "هن", "انت", "نحن", "انا", "ما", "لا", "لم", "لن", "قد", "ثم", "او", "ام",
        "بل", "لكن", "حتي", "اذا", "اذ", "لو", "لولا", "كي", "لكي", "كل", "بعض", "غير",
        "مثل", "نحو", "اي", "ايضا", "جدا", "قليلا", "كثيرا", "فان", "وان", "فانه", "وانه",
        "وله", "ولها", "فيه", "فيها", "منه", "منها", "عليه", "عليها", "اليه", "اليها",
        "به", "بها", "له", "لها", "لهم", "بهم", "منهم", "فيهم", "عليهم", "وهو", "وهي",
        "وهم", "فهو", "فهي", "وما", "فما", "ولا", "فلا", "وقد", "فقد", "وذلك", "فذلك",
        "وهذا", "وهذه", "وكان", "وكانت", "فكان", "او", "الي", "علي", "حتي", "متي", "حيث",
        "كيف", "كم", "اين", "عندما", "كما", "بما", "لما", "مما", "عما", "فيما", "كلما",
        "قال", "يقول", "قيل", "ذكر", "يذكر", "سمي", "يسمي", "يعرف", "يقال", "اخذ", "يوخذ",
        "ينفع", "نافع", "جيد", "قوي", "حار", "بارد", "رطب", "يابس", "يطبخ", "يدق", "يسحق",
        "يخلط", "يشرب", "يطلي", "يجعل", "يوضع", "يترك", "يصفي", "يعجن", "وزن", "درهم",
        "دراهم", "مثقال", "مثاقيل", "رطل", "اوقيه", "جزء", "اجزاء", "شيء", "قليل", "كثير",
        "ماء", "دهن", "عسل", "خل", "ملح", "نار", "شمس", "يوم", "ايام", "ليله", "ساعه",
        "باب", "فصل", "كتاب", "قول", "ذكره", "غيره", "منه", "واحد", "اثنين", "ثلاثه",
        "اربعه", "خمسه", "سته", "سبعه", "ثمانيه", "تسعه", "عشره", "عشرين", "ثلاثين",
        "اربعين", "خمسين", "مائه", "الف", "نصف", "ربع", "ثلث", "اولا", "ثانيا",
    }
)

# Valid proclitic prefixes ordered longest-first
PROCLITICS_DEFINITE: tuple[str, ...] = (
    "وبال",
    "وفال",
    "ولل",
    "فبال",
    "فلل",
    "وكال",
    "فكال",
    "وال",
    "فال",
    "بال",
    "كال",
    "لل",
    "ال",
)

PROCLITICS_SINGLE: tuple[str, ...] = (
    "وب",
    "ول",
    "وك",
    "فب",
    "فل",
    "فك",
    "و",
    "ف",
    "ب",
    "ل",
    "ك",
    "س",
)

ALL_PROCLITICS: tuple[str, ...] = PROCLITICS_DEFINITE + PROCLITICS_SINGLE

# Valid enclitic / inflectional suffixes (checked conservatively only for known-vocab matching)
ENCLITICS: tuple[str, ...] = (
    "هما",
    "هم",
    "هن",
    "كم",
    "كن",
    "ها",
    "نا",
    "تم",
    "تن",
    "وا",
    "ون",
    "ين",
    "ان",
    "ات",
    "تان",
    "تين",
    "ه",
    "ك",
    "ي",
    "ت",
    "ا",
)


def strip_diacritics(text: str) -> str:
    """Strip Arabic tashkeel/harakat and tatweel using precompiled PyArabic + Unicode regex."""
    return DIACRITICS_AND_TATWEEL_RE.sub("", text) if text else ""


ROMANIZE_MAP: dict[str, str] = {
    "ا": "ā",
    "أ": "a",
    "إ": "i",
    "آ": "ā",
    "ٱ": "a",
    "ب": "b",
    "ت": "t",
    "ث": "th",
    "ج": "j",
    "ح": "ḥ",
    "خ": "kh",
    "د": "d",
    "ذ": "dh",
    "ر": "r",
    "ز": "z",
    "س": "s",
    "ش": "sh",
    "ص": "ṣ",
    "ض": "ḍ",
    "ط": "ṭ",
    "ظ": "ẓ",
    "ع": "ʿ",
    "غ": "gh",
    "ف": "f",
    "ق": "q",
    "ك": "k",
    "ل": "l",
    "م": "m",
    "ن": "n",
    "ه": "h",
    "ة": "h",
    "و": "ū",
    "ؤ": "ʾ",
    "ي": "ī",
    "ى": "ā",
    "ئ": "ʾ",
    "ء": "ʾ",
}


def romanize_arabic(text: str) -> str:
    """Instant, readable scholarly Latin transliteration for unvocalized Arabic or Judaeo-Arabic text."""
    if is_hebrew_script(text):
        text = judeo_arabic_to_arabic_approx(text)
    cleaned = strip_diacritics(text)
    if not cleaned:
        return ""
    out: list[str] = []
    for i, ch in enumerate(cleaned):
        if i == 0 and ch in ("ا", "أ", "ٱ"):
            out.append("a")
        elif i == 0 and ch == "و":
            out.append("w")
        elif i == 0 and ch == "ي":
            out.append("y")
        else:
            out.append(ROMANIZE_MAP.get(ch, ch))
    return "".join(out)


def normalize_arabic(token: str) -> str:
    """Strip diacritics/tatweel and normalize alif/ya/ta-marbuta/hamza (or Judaeo-Arabic Hebrew)."""
    if is_hebrew_script(token):
        return judeo_arabic_to_arabic_approx(token).translate(ORTHO_NORM_TABLE)
    cleaned = strip_diacritics(token)
    return cleaned.translate(ORTHO_NORM_TABLE)


def to_rasm(token: str, positional: bool = True, min_len: int = 4) -> str | None:
    """Convert an Arabic or Hebrew-script Judaeo-Arabic word to its dotless rasm skeleton.

    When positional=True, final ن (ں) and final ي/ى (ى) remain distinct from medial teeth (ٮ),
    matching manuscript paleography and significantly reducing false collisions.
    """
    if is_hebrew_script(token):
        return judeo_arabic_to_rasm(token, positional=positional, min_len=min_len)
    cleaned = strip_diacritics(token)
    if not cleaned:
        return None
    chars: list[str] = []
    last_idx = len(cleaned) - 1
    for i, ch in enumerate(cleaned):
        if positional and i == last_idx and ch in RASM_FINAL_OVERRIDES:
            mapped = RASM_FINAL_OVERRIDES[ch]
        else:
            mapped = RASM_NONFINAL_MAP.get(ch, "")
        if mapped:
            chars.append(mapped)
    skeleton = "".join(chars)
    if len(skeleton) < min_len:
        return None
    return skeleton


def strip_safe_clitics(
    normalized_token: str, known_corpus_stems: set[str] | None = None
) -> str:
    """Strip definite articles (ال/وال/بال/لل/...) and corpus-attested bare proclitics.

    For single-letter proclitics (و/ف/ب/ل/ك), strips ONLY when the resulting stem also appears
    independently in `known_corpus_stems`, preventing corruption of foreign loanwords that
    genuinely begin with ب, ف, ك, ل, or و (e.g. فرفيون, بسباس, وج).
    """
    word = normalized_token
    for pref in PROCLITICS_DEFINITE:
        if word.startswith(pref) and len(word) - len(pref) >= 3:
            # Handle لل -> stem (e.g. للكبد -> كبد)
            return word[len(pref) :]

    if known_corpus_stems is not None:
        for pref in ("و", "ف", "ب", "ل", "ك"):
            if word.startswith(pref) and len(word) - 1 >= 3:
                candidate = word[1:]
                if candidate in known_corpus_stems:
                    return candidate
    return word


def is_known_arabic(normalized_token: str, reference_vocab: set[str]) -> bool:
    """Conservatively check whether a normalized Arabic token is covered by reference_vocab."""
    if not normalized_token or len(normalized_token) <= 2:
        return True
    if normalized_token in ARABIC_STOPWORDS or normalized_token in reference_vocab:
        return True

    # Collect candidate stems after valid proclitic peeling
    prefix_stems: list[str] = [normalized_token]
    for pref in ALL_PROCLITICS:
        if normalized_token.startswith(pref) and len(normalized_token) - len(pref) >= 2:
            stem = normalized_token[len(pref) :]
            if stem in reference_vocab or stem in ARABIC_STOPWORDS:
                return True
            # Handle لل + stem where stem starts with ل (e.g. للون -> لون)
            if pref.endswith("لل") and ("ل" + stem) in reference_vocab:
                return True
            prefix_stems.append(stem)

    # Try enclitic / suffix peeling on each prefix-stripped stem
    for stem in prefix_stems:
        for suf in ENCLITICS:
            if stem.endswith(suf) and len(stem) - len(suf) >= 2:
                core = stem[: -len(suf)]
                if core in reference_vocab or core in ARABIC_STOPWORDS:
                    return True
                # Handle ta-marbuta written as ت before pronoun suffix (e.g. حرارته -> حراره)
                if core.endswith("ت") and len(core) >= 3:
                    ta_marbuta_form = core[:-1] + "ه"
                    if ta_marbuta_form in reference_vocab:
                        return True
                # Handle broken/suffixed alif/ya alternation (e.g. معني -> معناها)
                if core.endswith("ا") and len(core) >= 3:
                    ya_form = core[:-1] + "ي"
                    if ya_form in reference_vocab:
                        return True
    return False


# Frequent short Arabic particles that frequently fuse onto the next word in OCR/editions
# e.g., قديكون (قد + يكون), اوبماء (او + بماء), لايمكن (لا + يمكن), مايكون (ما + يكون)
FUSED_SHORT_PARTICLES: tuple[str, ...] = (
    "قد",
    "او",
    "لا",
    "ما",
    "ان",
    "من",
    "في",
    "عن",
    "علي",
    "الي",
    "مع",
    "بل",
    "ثم",
    "لم",
    "لن",
    "هو",
    "هي",
    "هذا",
    "هذه",
    "كان",
    "غير",
    "بعد",
    "قبل",
    "عند",
    "بين",
    "كل",
    "اما",
    "اذا",
    "فان",
    "وان",
    "ولا",
    "فلا",
    "وقد",
    "فقد",
    "وما",
    "فما",
    "بما",
    "كما",
)


def detect_fused_known_words(
    normalized_token: str,
    reference_vocab: set[str],
) -> str | None:
    """Detect missing-space OCR/edition merges of two known Arabic words.

    Checks both:
      1. Frequent short particle + known word (e.g. قديكون -> قد+يكون, اوبماء -> او+بماء),
      2. Two substantial known words (each len >= 3) concatenated without a space.
    """
    lw = len(normalized_token)
    if lw < 5:
        return None

    # 1. Known short particle fused onto a known Arabic word
    for part in FUSED_SHORT_PARTICLES:
        lp = len(part)
        if normalized_token.startswith(part) and lw - lp >= 3:
            right = normalized_token[lp:]
            if is_known_arabic(right, reference_vocab):
                return f"{part}+{right}"

    # 2. Two substantial known stems fused (each >= 3 chars)
    for split_idx in range(3, lw - 2):
        left = normalized_token[:split_idx]
        right = normalized_token[split_idx:]
        if (left in reference_vocab or left in ARABIC_STOPWORDS) and (
            right in reference_vocab or right in ARABIC_STOPWORDS
        ):
            return f"{left}+{right}"

    return None


def levenshtein_is_one(a: str, b: str) -> bool:
    """Fast O(n) exact check whether Levenshtein edit distance between a and b is <= 1."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if a == b:
        return True
    if la == lb:
        diffs = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                diffs += 1
                if diffs > 1:
                    return False
        return diffs == 1
    # Ensure a is shorter
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = 0
    found_diff = False
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            if found_diff:
                return False
            found_diff = True
            j += 1
    return True
