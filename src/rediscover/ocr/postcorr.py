"""Experimental Layer 2 Semi-Deterministic Post-OCR Correction Engine (v1.0).

Scans Layer 1 diplomatic HTR/OCR transcriptions (plain text, `OcrDocument` / `.ocr.json`
with live per-character CTC confidences, optional top-k `OcrChar.alts`, & bounding boxes,
or archival `pages_ocr.jsonl`) to detect likely mistranscriptions, fragmented/glued words,
scribal abbreviations, and `[?]` lacuna gaps using a script-, language-, and model-specific
Bayesian noisy-channel model with optional line-level Viterbi decoding:

    P(w | o, C)  ~  P_err(o | w, script, lang, model, char_conf, char_alts)
                  * P_lex(w | lang, era, doc_self)
                  * P_ctx(w | C)

Key v1.0 Capabilities:
  - 16 language/script profiles (`german`, `latin`, `greek`, `french`, `italian`,
    `english`, `dutch`, `european`, `arabic`, `hebrew`, `syriac`, `sanskrit`,
    `coptic`, `cyrillic`, `armenian`, `ethiopic`) + automatic per-page language
    routing (`MultiLanguagePostCorrector`) & bilingual code-switch shielding.
  - Updatable empirical + paleographic confusion tables (`1->1`, `1->2`, `2->1`,
    ins/del, space split/merge) with ligature-aware candidate retrieval.
  - CTC confidence gating + optional CTC top-k `OcrChar.alts` visual evidence.
  - Compound-word & morphological shield (German linking compounds, Semitic proclitics)
    and archaic-orthography equivalence shield.
  - Abbreviation-aware classification (`action="abbrev"`: Latin nasal macrons &
    suspensions, Greek nomina sacra, ENHG abbreviations) separated from OCR errors.
  - Optional line-level Viterbi pass for jointly resolving adjacent corrupted words.
  - Strictly non-destructive Layer 2 standoff JSONL, TEI `<choice>`, and HTR Failure Radar.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable
from xml.sax.saxutils import escape as xml_escape

from rediscover.ocr.lexicon import load_script_bigrams, load_script_lexicon

# ---------------------------------------------------------------------------
# Script tokenization & normalization helpers
# ---------------------------------------------------------------------------

_LACUNA_TOKEN_RE = re.compile(r"(\[\?+\]|\[\.{2,}\]|□|\uFFFD)")
_MUFI_OR_ABBREV_RE = re.compile(r"[\u0300-\u036fꝑꝐꝓꝒꝯꝰꝵ᷑⁊ł̾ͦͥͣͤ]")
_NUMERIC_OR_ROMAN_RE = re.compile(r"^(?:\d+[.,:/-]*\d*|[IVXLCDM]{2,}\.?)$")

_SCRIPT_CHARS = (
    r"A-Za-zÀ-ÖØ-öø-ÿſß"
    r"\u0370-\u03FF\u1F00-\u1FFF"  # Greek
    r"\u0531-\u058F"  # Armenian
    r"\u0590-\u05FF"  # Hebrew
    r"\u0600-\u06FF"  # Arabic / Persian / Ottoman
    r"\u0710-\u074F"  # Syriac
    r"\u0900-\u097F"  # Devanagari / Sanskrit
    r"\u0400-\u052F"  # Cyrillic
    r"\u1200-\u137F"  # Ge'ez / Ethiopic
    r"\u2C80-\u2CFF"  # Coptic
)

_TOKEN_SCAN_RE = re.compile(rf"(?:[{_SCRIPT_CHARS}]+(?:\[\?+\][{_SCRIPT_CHARS}]*)?)|\[\?+\]|\S")
_WORD_ONLY_RE = re.compile(rf"^[{_SCRIPT_CHARS}]+$")

# Closed-class short words allowed as one half of an OOV split
_VALID_SHORT_SPLITS: dict[str, set[str]] = {
    "german": {
        "in", "im", "an", "am", "zu", "so", "da", "es", "er", "ob", "um",
        "ab", "by", "bi", "uf", "ze", "dy", "di", "do", "wo", "nu", "ja", "sy",
        "se", "ir", "vn", "jn", "jm", "dz",
    },
    "latin": {
        "in", "et", "ad", "ex", "de", "ab", "ut", "si", "ne", "ac", "at", "id",
        "is", "ea", "eo", "se", "me", "te", "tu", "no", "an", "ob", "re",
    },
    "french": {
        "de", "la", "le", "et", "en", "du", "un", "au", "ou", "se", "ce", "ne",
        "je", "il", "sa", "ma", "ta", "me", "te", "si", "on", "ni", "or",
    },
    "italian": {
        "di", "da", "in", "la", "le", "il", "lo", "et", "ed", "ad", "si", "se",
        "ne", "ci", "vi", "mi", "ti", "li", "un", "al", "su", "ha", "ma", "no",
    },
    "english": {
        "in", "of", "to", "is", "it", "be", "as", "at", "by", "we", "he", "or",
        "on", "do", "if", "my", "no", "so", "up", "an", "me", "us", "ye",
    },
    "dutch": {
        "in", "en", "de", "te", "op", "of", "om", "by", "bi", "nu", "so", "al",
        "sy", "hy", "ik", "wy", "my", "uw", "na", "af", "ga",
    },
    "european": {
        "in", "of", "to", "is", "it", "be", "as", "at", "by", "we", "he", "or",
        "on", "do", "if", "my", "no", "so", "up", "an", "de", "la", "le", "et",
        "en", "du", "un", "au", "ou", "se", "ce", "ne", "je", "il", "sa", "ma",
        "te", "op", "zu", "im", "am", "es", "er", "di", "da", "al", "ha",
    },
    "greek": {
        "εν", "εκ", "εξ", "δε", "τε", "μη", "ου", "ον", "ην", "αν", "ει", "ως",
        "συ", "με", "σε", "γε", "τι", "το", "τα", "τη", "τω", "οι", "αι", "ος",
    },
    "arabic": {
        "من", "في", "عن", "ان", "لا", "ما", "او", "بل", "قد", "لم", "لن", "لو",
        "اذ", "ام", "اي", "هو", "هي", "هم", "هن", "بن", "اب", "اخ", "كل", "مع",
        "له", "به",
    },
    "hebrew": {
        "מן", "על", "אל", "לא", "את", "כל", "עם", "עד", "או", "כי", "גם", "רק",
        "אז", "זה", "זו", "בו", "לו", "לה", "בה", "הם", "הן", "בן", "בת", "אב",
    },
    "syriac": {"ܡܢ", "ܥܠ", "ܠܐ", "ܕܝܢ", "ܟܠ", "ܥܡ", "ܐܘ", "ܗܘ", "ܗܝ", "ܒܗ", "ܠܗ"},
}

_BOUND_PREFIXES: dict[str, set[str]] = {
    "arabic": {"ال", "وال", "بال", "كال", "فال", "لل", "ولل", "ول", "فل", "بل", "كل"},
    "hebrew": {"ו", "ה", "ב", "ל", "כ", "מ", "ש", "אל", "ואל", "באל", "לאל"},
    "syriac": {"ܒ", "ܕ", "ܘ", "ܠ"},
    "german": {"ge", "be", "ver", "vor", "er", "zu", "an", "ab", "auf", "auff", "vn", "un", "vnd"},
    "latin": {"in", "ad", "de", "ex", "con", "pro", "per", "pre", "sub", "dis"},
    "french": {"de", "le", "la", "l", "d", "qu", "en", "re", "un"},
    "italian": {"di", "da", "de", "in", "re", "co", "ha", "la", "le"},
    "english": {"in", "un", "re", "de", "be", "to", "of"},
    "dutch": {"ge", "be", "ver", "on", "te", "de", "en"},
    "european": {"de", "le", "la", "l", "d", "qu", "un", "en", "re", "be", "ge"},
    "greek": {"κα", "με", "πα", "πε", "συ", "αν", "απ", "επ", "υπ", "δι", "πρ"},
}

# Authentic ENHG / Early Modern historical vocabulary seeds per European vernacular
_ENHG_ORTHO_SEED: set[str] = {
    "obe", "vmb", "umb", "vnd", "vnnd", "vn", "uff", "auff", "auf", "eyn", "ein",
    "dz", "daz", "waz", "nit", "nicht", "sy", "sey", "seyn", "sein", "lebin", "leben",
    "habin", "haben", "gebin", "geben", "mogen", "mocht", "möcht", "wille", "willen",
    "darumb", "hierumb", "warumb", "hie", "do", "da", "iz", "ez", "ir", "jr", "jm",
    "jn", "jnen", "jhnen", "jhr", "jhre", "jhren", "vns", "vnser", "vnsere", "vnsern",
    "vch", "ewch", "euch", "ewer", "ewr", "dieweil", "alldieweil", "sintemal",
    "demnach", "wiewol", "obwol", "ietzt", "itzt", "ytzt", "jetzt", "jez", "itz",
    "alß", "als", "alſo", "also", "biß", "bis", "diß", "dis", "daß", "das", "waß",
    "was", "deß", "des", "auß", "aus", "groß", "gros", "weiß", "weis", "ſey", "ſeyn",
    "ſol", "ſoll", "ſollen", "ſolte", "ſolten", "wol", "wohl", "wolt", "wolte",
    "wolten", "künnen", "können", "konte", "konten", "möchte", "möchten", "würde",
    "wurde", "worden", "geweſen", "gewesen", "weyl", "weil", "teyl", "teil", "theil",
    "zeyt", "zeit", "heyl", "heil", "bey", "bei", "frey", "frei", "zwey", "zwei",
    "drey", "drei", "meyn", "mein", "deyn", "dein", "kein", "keyn", "eynem",
    "eynen", "eyner", "eynes", "vber", "uber", "über", "vnter", "unter", "vnters",
    "für", "fur", "vor", "wider", "wieder", "gegen", "neben", "zwischen", "zwüschen",
    "durch", "nach", "noch", "doch", "auch", "ouch", "aber", "ober", "oder", "ader",
    "sonder", "sondern", "ſonder", "ſondern", "dann", "denn", "wann", "wenn",
    "gulden", "kreuzer", "pfennig", "reichsthaler", "thaler", "schilling", "heller",
    "churfürst", "churfürsten", "kaiserlich", "königlich", "gnädig", "gnädigst",
    "unterthänig", "unterthänigst", "bürgermeister", "rathhaus", "amtmann", "hauptmann",
}

_FRENCH_HIST_SEED: set[str] = {
    "les", "des", "une", "pour", "dans", "avec", "sur", "par", "mais", "plus",
    "tout", "tous", "toute", "toutes", "cette", "ces", "cet", "sont", "nous", "vous",
    "leur", "leurs", "bien", "fait", "faire", "lettre", "lettres", "monsieur", "madame",
    "cher", "chere", "navire", "port", "mer", "argent", "nouvelles", "nouvelle", "sante",
    "dieu", "prie", "prier", "envoyer", "envoye", "recu", "recevoir", "marchandise",
    "que", "qui", "quoi", "dont", "lequel", "laquelle", "lesquels", "lesquelles", "pas",
    "est", "ont", "aux", "son", "ses", "mon", "mes", "ton", "tes", "vos", "nos", "lui",
    "elle", "ils", "elles", "tres", "comme", "avoir", "estre", "etre", "dire", "dit",
    "voir", "savoir", "scavoir", "pouvoir", "vouloir", "donner", "prendre", "mettre",
    "venir", "aller", "tenir", "rendre", "laisser", "passer", "trouver", "parler",
    "temps", "tems", "jour", "jours", "mois", "annee", "heure", "chose", "choses",
    "homme", "hommes", "femme", "roi", "roy", "reine", "reyne", "prince", "duc", "comte",
    "france", "paris", "rome", "hollande", "angleterre", "espagne", "allemagne", "italie",
    "eglise", "foy", "foi", "grace", "verite", "justice", "raison", "guerre", "paix",
    "armee", "flotte", "vaisseau", "ville", "pays", "royaume", "etat", "estat", "cour",
    "conseil", "ministre", "ambassadeur", "affaire", "affaires", "honneur", "service",
    "beaucoup", "encore", "toujours", "jamais", "point", "rien", "sans", "sous", "chez",
    "contre", "entre", "apres", "avant", "depuis", "pendant", "selon", "aussi", "donc",
    "car", "parce", "quand", "alors", "meme", "mesme", "autre", "autres", "grand",
    "grande", "petit", "petite", "bon", "bonne", "vrai", "vray", "plusieurs", "quelque",
    "celui", "celle", "ceux", "celles", "cela", "ceci", "icy", "ici", "peu", "trop",
    "disent", "disoit", "avoit", "avoient", "avais", "avait", "avaient", "estoit",
    "estoient", "etait", "etaient", "fut", "furent", "sera", "seront", "soit", "soient",
    "ayant", "estant", "etant", "veu", "vu", "faict", "faicts", "luy", "moy", "toy", "soy",
}

_ITALIAN_HIST_SEED: set[str] = {
    "che", "per", "con", "non", "una", "uno", "del", "della", "dello", "delle", "degli",
    "dei", "dal", "dalla", "nel", "nella", "nello", "nelle", "negli", "sul", "sulla",
    "sono", "hanno", "stato", "stata", "stati", "state", "essere", "avere", "havere",
    "fare", "fatto", "fatta", "dire", "detto", "detta", "come", "cosa", "cose", "tutto",
    "tutti", "tutta", "tutte", "questo", "questa", "questi", "queste", "quello", "quella",
    "loro", "suo", "sua", "suoi", "sue", "mio", "mia", "nostro", "nostra", "vostro",
    "signor", "signore", "signori", "papa", "roma", "venetia", "venezia", "milano",
    "napoli", "firenze", "genova", "spagna", "francia", "italia", "imperatore", "re",
    "duca", "principe", "cardinale", "vescovo", "ambasciatore", "lettere", "lettera",
    "avvisi", "avviso", "nuove", "giorno", "giorni", "mese", "anno", "anni", "tempo",
    "parte", "parti", "contra", "contro", "sopra", "sotto", "dopo", "prima", "senza",
    "molto", "molti", "molta", "poco", "altri", "altro", "altra", "altre", "anche",
    "ancora", "sempre", "mai", "cosi", "perche", "pero", "onde", "dove", "quando",
    "mentre", "guerra", "pace", "armata", "galere", "navi", "soldati", "gente", "citta",
    "terra", "mare", "denari", "scudi", "ducati", "ordine", "consiglio", "servitio",
}

_DUTCH_HIST_SEED: set[str] = {
    "van", "het", "een", "met", "voor", "niet", "maar", "zijn", "haar", "ook", "nog",
    "wel", "bij", "tot", "uit", "door", "naar", "over", "ons", "onze", "mijn", "uw",
    "brief", "brieven", "schip", "schepen", "goederen", "heer", "heeren", "mevrouw",
    "groeten", "gezondheid", "god", "dank", "handel", "koopman", "kapitein", "zee",
    "haven", "deze", "dat", "die", "wie", "wat", "waar", "wanneer", "waarom", "hoe",
    "veel", "meer", "meest", "alle", "alles", "geen", "niets", "iets", "hebben", "heeft",
    "hadden", "zal", "zullen", "kan", "kunnen", "moet", "moeten", "wil", "willen", "mag",
    "wordt", "worden", "werd", "huis", "stad", "land", "water", "wind", "reis", "ontvangen",
    "zenden", "gezonden", "schrijven", "geschreven", "tijding", "vader", "moeder",
    "broeder", "zuster", "vrouw", "man", "zoon", "dochter", "vriend", "vrienden", "liefde",
    "vrede", "oorlog", "koning", "geld", "gulden", "stuiver", "rekening", "schuld",
    "prijs", "waren", "suiker", "koffie", "thee", "tabak", "wijn", "zout", "linnen",
    "zijde", "dag", "dagen", "maand", "jaar", "jaren", "tijd", "uur", "heden", "morgen",
    "gisteren", "altijd", "nooit", "wederom", "omtrent", "tusschen", "ende", "ofte",
    "dese", "sijn", "syne", "haer", "oock", "noch", "uyt", "naer", "onse", "mijne",
}

_ENGLISH_HIST_SEED: set[str] = {
    "the", "and", "that", "for", "with", "this", "have", "from", "your", "you", "are",
    "was", "were", "his", "her", "they", "their", "them", "will", "would", "shall",
    "should", "could", "been", "being", "hath", "doth", "unto", "upon", "into", "about",
    "after", "before", "between", "under", "over", "through", "dear", "sir", "madam",
    "lord", "lady", "friend", "brother", "sister", "father", "mother", "wife", "husband",
    "son", "daughter", "captain", "ship", "vessel", "cargo", "freight", "goods", "letter",
    "letters", "received", "send", "sent", "write", "written", "writing", "news", "health",
    "god", "pray", "please", "money", "pounds", "shillings", "port", "london", "amsterdam",
    "here", "there", "where", "when", "what", "which", "whom", "whose", "while", "since",
    "until", "because", "therefore", "however", "great", "little", "much", "many", "more",
    "most", "some", "such", "same", "other", "every", "each", "both", "either", "neither",
    "none", "nothing", "time", "days", "year", "years", "month", "week", "morning", "night",
    "house", "home", "town", "city", "country", "land", "water", "fire", "wood", "iron",
    "gold", "silver", "sugar", "coffee", "tea", "tobacco", "wine", "bread", "salt", "cloth",
    "silk", "linen", "paper", "book", "books", "hand", "hands", "heart", "mind", "life",
    "death", "peace", "war", "king", "queen", "prince", "court", "council", "state",
    "army", "fleet", "sail", "master", "crew", "merchant", "account", "accounts", "bill",
    "debt", "credit", "price", "value", "order", "orders", "command", "service", "duty",
    "humble", "servant", "obedient", "kind", "favour", "favor", "honour", "honor", "grace",
    "now", "give", "born", "duly", "aid", "hat", "wee", "hee", "shee", "ye", "yt", "saith",
    "shew", "shewed", "aforesaid", "whereas", "therewith", "therein", "thereof", "thereupon",
    "thereto", "thereunto", "thereby", "hereunder", "herein", "hereof", "hereto", "wherein",
    "whereof", "whereby", "sam", "wm", "tho", "geo", "chas", "edw", "rob", "rich", "jno",
    "benj", "jas", "capt", "esq", "mr", "mrs", "messrs",
}

# Known historical abbreviations (separated into `action="abbrev"` vs `action="sub"`)
_KNOWN_ABBREVIATIONS: dict[str, dict[str, str]] = {
    "latin": {
        "quide": "quidem", "eoru": "eorum", "aute": "autem", "tame": "tamen",
        "eni": "enim", "ide": "idem", "ipsa": "ipsam", "suu": "suum", "tuu": "tuum",
        "meu": "meum", "cui": "cuius", "dns": "dominus", "dni": "domini", "dno": "domino",
        "dnm": "dominum", "eps": "episcopus", "epi": "episcopi", "scs": "sanctus",
        "sci": "sancti", "sco": "sancto", "xps": "christus", "xpi": "christi",
        "ihs": "iesus", "ihu": "iesu", "sps": "spiritus", "omi": "omni", "oms": "omnes",
        "omu": "omnium", "qdo": "quando", "qm": "quoniam", "tm": "tantum", "tn": "tamen",
        "nra": "nostra", "nro": "nostro", "nri": "nostri", "vra": "vestra", "vro": "vestro",
        "ppr": "propter", "secudu": "secundum", "cu": "cum",
    },
    "greek": {
        "θσ": "θεοσ", "θυ": "θεου", "θω": "θεω", "θν": "θεον",
        "κσ": "κυριοσ", "κυ": "κυριου", "κω": "κυριω", "κν": "κυριον",
        "ισ": "ιησουσ", "ιυ": "ιησου", "ιν": "ιησουν",
        "χσ": "χριστοσ", "χυ": "χριστου", "χω": "χριστω", "χν": "χριστον",
        "πνα": "πνευμα", "πνσ": "πνευματοσ", "ανοσ": "ανθρωποσ", "ανου": "ανθρωπου",
        "ουνοσ": "ουρανοσ", "μηρ": "μητηρ", "πηρ": "πατηρ",
    },
    "german": {
        "dz": "daz", "vn": "und", "fl": "gulden", "kr": "kreuzer", "gl": "gulden",
        "hrn": "herrn", "kays": "kaiserlich", "churf": "churfürstlich",
    },
}


def canonical_profile(script: str, language: str = "") -> str:
    """Normalize `(script, language)` into one of 16 canonical postcorr profiles."""
    lang = (language or "").strip().lower()
    sc = (script or "").strip().lower()
    if any(k in lang for k in ("german", "deutsch", "enhg", "fnhd", "kanzlei", "kurrent", "fraktur")) or sc in {
        "german", "german_enhg", "kanzlei", "kurrent", "fraktur", "de",
    }:
        return "german"
    if "greek" in lang or sc in {"greek", "grc", "byzantine_greek"}:
        return "greek"
    if "latin" in lang or sc in {"latin", "la", "medieval_latin"}:
        return "latin"
    if "hebrew" in lang or "judaeo" in lang or "judeo" in lang or "genizah" in lang or sc in {"hebrew", "he", "jrb"}:
        return "hebrew"
    if "arabic" in lang or "persian" in lang or "ottoman" in lang or sc in {"arabic", "ar", "persian", "ottoman"}:
        return "arabic"
    if "syriac" in lang or sc in {"syriac", "syr"}:
        return "syriac"
    if "sanskrit" in lang or sc in {"sanskrit", "devanagari", "sa"}:
        return "sanskrit"
    if "coptic" in lang or sc in {"coptic", "cop"}:
        return "coptic"
    if "cyrillic" in lang or "russian" in lang or "slavonic" in lang or sc in {"cyrillic", "ru", "cu"}:
        return "cyrillic"
    if "armenian" in lang or sc in {"armenian", "hy"}:
        return "armenian"
    if "ethiopic" in lang or "geez" in lang or "ge'ez" in lang or sc in {"ethiopic", "geez", "gez"}:
        return "ethiopic"
    if "french" in lang or "français" in lang or sc in {"french", "fr"}:
        return "french"
    if "italian" in lang or "italiano" in lang or sc in {"italian", "it"}:
        return "italian"
    if "english" in lang or sc in {"english", "en"}:
        return "english"
    if "dutch" in lang or "nederlands" in lang or sc in {"dutch", "nl"}:
        return "dutch"
    return "european"


def normalize_surface(token: str, profile: str) -> str:
    """Light, script-appropriate normalization for lexical matching."""
    s = unicodedata.normalize("NFC", (token or "").strip())
    if not s:
        return ""
    if profile == "greek":
        nfd = unicodedata.normalize("NFD", s.lower())
        stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
        return stripped.replace("ς", "σ")
    if profile == "arabic":
        s = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", s)
        return s.translate(str.maketrans("أإآٱىة", "اااايه"))
    if profile == "hebrew":
        s = re.sub(r"[\u0591-\u05C7]", "", s)
        return s.translate(str.maketrans("ךםןףץ", "כמנפצ"))
    if profile == "syriac":
        return re.sub(r"[\u0730-\u074A\u0640]", "", s)
    if profile == "coptic":
        nfd = unicodedata.normalize("NFD", s.lower())
        return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return s.lower()


def _split_surface_at_norm_cut(raw_tok: str, norm_cut: int, profile: str) -> tuple[str, str]:
    """Split `raw_tok` preserving polytonic Greek accents/breathings, umlauts, and casing."""
    nfc = unicodedata.normalize("NFC", raw_tok)
    if profile in {"greek", "coptic", "arabic", "hebrew", "syriac"}:
        acc = 0
        split_idx = 0
        for idx, ch in enumerate(nfc):
            nch = normalize_surface(ch, profile)
            if acc >= norm_cut and nch:
                split_idx = idx
                break
            acc += len(nch)
            split_idx = idx + 1
        if 0 < split_idx < len(nfc):
            return nfc[:split_idx], nfc[split_idx:]
    if 0 < norm_cut < len(nfc):
        return nfc[:norm_cut], nfc[norm_cut:]
    return nfc, ""


def orthography_key(token: str, profile: str) -> str:
    """Historical orthographic equivalence key (shields authentic archaic spellings)."""
    s = normalize_surface(token, profile)
    if not s:
        return ""
    if profile == "german":
        s = s.replace("ſ", "s").replace("ß", "ss")
        s = s.replace("v", "u").replace("y", "i").replace("j", "i")
        s = s.replace("dt", "t").replace("th", "t").replace("ck", "k").replace("tz", "z").replace("ph", "f")
        s = re.sub(r"([a-zäöü])\1+", r"\1", s)
        return s
    if profile == "latin":
        s = s.replace("ſ", "s").replace("v", "u").replace("j", "i")
        s = s.replace("æ", "ae").replace("œ", "oe").replace("ae", "e").replace("oe", "e")
        s = s.replace("y", "i").replace("ci", "ti").replace("ph", "f")
        s = re.sub(r"([a-z])\1+", r"\1", s)
        return s
    if profile in {"european", "french", "italian", "english", "dutch"}:
        s = s.replace("ſ", "s").replace("v", "u").replace("j", "i").replace("y", "i")
        nfd = unicodedata.normalize("NFD", s)
        s = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
        return s
    if profile == "greek":
        s = s.replace("ει", "ι").replace("οι", "ι").replace("αι", "ε")
        s = s.replace("η", "ι").replace("υ", "ι").replace("ω", "ο")
        return s
    if profile == "arabic":
        # Authentic Arabic orthographic variants (hamza/alif/ta-marbuta/ya/diacritics) are
        # already normalized in `normalize_surface()`. Do NOT collapse dots to rasm here,
        # because dot-shifts (taṣḥīf: ب/ت/ث/ن/ي, ج/ح/خ) are real Arabic HTR errors!
        return s
    if profile == "hebrew":
        if len(s) >= 4:
            return s[0] + s[1:-1].replace("ו", "").replace("י", "") + s[-1]
        return s
    return s


# ---------------------------------------------------------------------------
# Built-in paleographic confusion priors across all script families
# ---------------------------------------------------------------------------

_PALEOGRAPHIC_PRIORS: dict[str, dict[str, list[tuple[str, str, float]]]] = {
    "german": {
        "sub": [
            ("ſ", "f", 18.0), ("f", "ſ", 14.0), ("s", "f", 10.0), ("f", "s", 10.0),
            ("ſ", "s", 16.0), ("s", "ſ", 14.0), ("ſ", "h", 6.0), ("h", "ſ", 5.0),
            ("c", "e", 16.0), ("e", "c", 16.0), ("n", "u", 18.0), ("u", "n", 18.0),
            ("r", "v", 12.0), ("v", "r", 10.0), ("r", "n", 10.0), ("n", "r", 10.0),
            ("r", "e", 9.0), ("e", "r", 9.0), ("h", "b", 12.0), ("b", "h", 10.0),
            ("d", "t", 10.0), ("t", "d", 10.0), ("d", "l", 8.0), ("l", "d", 8.0),
            ("t", "l", 9.0), ("l", "t", 9.0), ("i", "e", 8.0), ("e", "i", 8.0),
            ("a", "o", 10.0), ("o", "a", 10.0), ("a", "e", 8.0), ("e", "a", 8.0),
            ("g", "q", 7.0), ("g", "p", 6.0), ("p", "g", 6.0), ("k", "b", 6.0),
            ("v", "u", 14.0), ("u", "v", 12.0), ("w", "m", 10.0), ("m", "w", 10.0),
            ("z", "g", 7.0), ("g", "z", 7.0), ("ß", "s", 9.0), ("s", "ß", 7.0),
            ("ä", "a", 10.0), ("ö", "o", 10.0), ("ü", "u", 12.0),
            ("a", "ä", 7.0), ("o", "ö", 7.0), ("u", "ü", 9.0),
        ],
        "m12": [
            ("m", "in", 12.0), ("m", "ni", 12.0), ("m", "rn", 11.0), ("m", "nn", 10.0),
            ("w", "vv", 10.0), ("w", "un", 8.0), ("w", "nu", 8.0), ("n", "ii", 8.0),
            ("u", "ii", 8.0), ("d", "cl", 7.0), ("ß", "ss", 10.0), ("ß", "sz", 9.0),
            ("ä", "ae", 8.0), ("ö", "oe", 8.0), ("ü", "ue", 8.0),
        ],
        "s21": [
            ("in", "m", 12.0), ("ni", "m", 12.0), ("rn", "m", 12.0), ("nn", "m", 10.0),
            ("ch", "d", 7.0), ("ch", "k", 6.0), ("ck", "d", 6.0), ("ss", "ß", 9.0),
            ("sz", "ß", 8.0), ("vv", "w", 10.0), ("en", "m", 7.0), ("er", "n", 7.0),
            ("cl", "d", 8.0),
        ],
    },
    "latin": {
        "sub": [
            ("c", "t", 16.0), ("t", "c", 16.0), ("e", "c", 15.0), ("c", "e", 15.0),
            ("e", "o", 12.0), ("o", "e", 12.0), ("n", "u", 18.0), ("u", "n", 18.0),
            ("ſ", "f", 18.0), ("f", "ſ", 14.0), ("ſ", "s", 16.0), ("s", "f", 10.0),
            ("f", "s", 10.0), ("r", "s", 9.0), ("s", "r", 9.0), ("r", "t", 9.0),
            ("i", "l", 12.0), ("l", "i", 12.0), ("i", "t", 8.0), ("a", "o", 10.0),
            ("o", "a", 10.0), ("d", "a", 7.0), ("b", "h", 9.0), ("h", "b", 9.0),
            ("v", "u", 12.0), ("u", "v", 12.0), ("p", "q", 8.0), ("q", "p", 8.0),
        ],
        "m12": [
            ("m", "in", 14.0), ("m", "ni", 14.0), ("m", "iu", 12.0), ("m", "ui", 12.0),
            ("m", "rn", 10.0), ("n", "ii", 12.0), ("u", "ii", 12.0), ("d", "cl", 8.0),
            ("q", "cl", 6.0), ("æ", "ae", 10.0), ("œ", "oe", 10.0),
        ],
        "s21": [
            ("in", "m", 14.0), ("ni", "m", 14.0), ("iu", "m", 12.0), ("ui", "m", 12.0),
            ("ii", "n", 10.0), ("ii", "u", 10.0), ("cl", "d", 8.0), ("ae", "æ", 9.0),
            ("ri", "n", 9.0), ("rn", "m", 10.0),
        ],
    },
    "european": {
        "sub": [
            ("ſ", "f", 18.0), ("f", "ſ", 14.0), ("s", "f", 12.0), ("f", "s", 12.0),
            ("c", "e", 16.0), ("e", "c", 16.0), ("n", "u", 18.0), ("u", "n", 18.0),
            ("r", "v", 12.0), ("v", "r", 10.0), ("r", "n", 10.0), ("n", "r", 10.0),
            ("a", "o", 10.0), ("o", "a", 10.0), ("i", "l", 10.0), ("l", "i", 10.0),
            ("t", "l", 10.0), ("l", "t", 10.0), ("h", "b", 10.0), ("b", "h", 10.0),
            ("é", "e", 14.0), ("è", "e", 14.0), ("ê", "e", 12.0), ("à", "a", 12.0),
            ("e", "é", 10.0), ("e", "è", 10.0), ("a", "à", 9.0), ("ç", "c", 10.0),
        ],
        "m12": [
            ("m", "in", 12.0), ("m", "ni", 12.0), ("m", "rn", 10.0), ("w", "vv", 10.0),
            ("d", "cl", 8.0), ("n", "ii", 8.0), ("u", "ii", 8.0),
        ],
        "s21": [
            ("in", "m", 12.0), ("ni", "m", 12.0), ("rn", "m", 10.0), ("cl", "d", 8.0),
            ("vv", "w", 10.0),
        ],
    },
    "greek": {
        "sub": [
            ("α", "ο", 14.0), ("ο", "α", 14.0), ("υ", "ν", 16.0), ("ν", "υ", 16.0),
            ("ε", "σ", 12.0), ("σ", "ε", 12.0), ("σ", "ς", 14.0), ("ς", "σ", 14.0),
            ("τ", "π", 12.0), ("π", "τ", 12.0), ("ι", "η", 10.0), ("η", "ι", 10.0),
            ("λ", "δ", 10.0), ("δ", "λ", 10.0), ("λ", "α", 10.0), ("α", "λ", 10.0),
            ("κ", "χ", 10.0), ("χ", "κ", 10.0), ("β", "κ", 8.0), ("κ", "β", 8.0),
            ("γ", "τ", 10.0), ("τ", "γ", 10.0), ("ω", "ο", 10.0), ("ο", "ω", 10.0),
            ("ρ", "φ", 8.0), ("φ", "ρ", 8.0), ("θ", "ο", 11.0), ("ο", "θ", 11.0),
            ("μ", "ν", 10.0), ("ν", "μ", 10.0), ("π", "η", 9.0), ("η", "π", 9.0),
        ],
        "m12": [("π", "τι", 9.0), ("π", "ιτ", 8.0), ("ω", "οο", 7.0), ("μ", "νι", 8.0)],
        "s21": [("ου", "υ", 9.0), ("στ", "σ", 8.0), ("αι", "α", 7.0), ("ει", "ι", 8.0)],
    },
    "arabic": {
        "sub": [
            ("ب", "ت", 18.0), ("ت", "ب", 18.0), ("ب", "ن", 18.0), ("ن", "ب", 18.0),
            ("ت", "ث", 16.0), ("ث", "ت", 16.0), ("ت", "ن", 16.0), ("ن", "ت", 16.0),
            ("ب", "ي", 16.0), ("ي", "ب", 16.0), ("ت", "ي", 16.0), ("ي", "ت", 16.0),
            ("ن", "ي", 16.0), ("ي", "ن", 16.0), ("ث", "ن", 14.0), ("ن", "ث", 14.0),
            ("ج", "ح", 18.0), ("ح", "ج", 18.0), ("ح", "خ", 18.0), ("خ", "ح", 18.0),
            ("ج", "خ", 16.0), ("خ", "ج", 16.0), ("د", "ذ", 18.0), ("ذ", "د", 18.0),
            ("ر", "ز", 18.0), ("ز", "ر", 18.0), ("د", "ر", 14.0), ("ر", "د", 14.0),
            ("س", "ش", 18.0), ("ش", "س", 18.0), ("ص", "ض", 18.0), ("ض", "ص", 18.0),
            ("ط", "ظ", 16.0), ("ظ", "ط", 16.0), ("ع", "غ", 18.0), ("غ", "ع", 18.0),
            ("ف", "ق", 18.0), ("ق", "ف", 18.0), ("ه", "ة", 16.0), ("ة", "ه", 16.0),
            ("ا", "ل", 12.0), ("ل", "ا", 12.0), ("و", "ر", 11.0), ("ر", "و", 11.0),
            ("ك", "ل", 10.0), ("ل", "ك", 10.0), ("م", "ه", 9.0), ("ه", "م", 9.0),
        ],
        "m12": [("س", "بي", 8.0), ("ش", "تي", 8.0)],
        "s21": [("لا", "ا", 9.0), ("ال", "ل", 8.0)],
    },
    "hebrew": {
        "sub": [
            ("ד", "ר", 20.0), ("ר", "ד", 20.0), ("ב", "כ", 18.0), ("כ", "ב", 18.0),
            ("ו", "י", 20.0), ("י", "ו", 20.0), ("ו", "ז", 16.0), ("ז", "ו", 16.0),
            ("ו", "ן", 14.0), ("ן", "ו", 14.0), ("ה", "ח", 18.0), ("ח", "ה", 18.0),
            ("ה", "ת", 16.0), ("ת", "ה", 16.0), ("ח", "ת", 16.0), ("ת", "ח", 16.0),
            ("ם", "ס", 16.0), ("ס", "ם", 16.0), ("ע", "צ", 11.0), ("צ", "ע", 11.0),
            ("נ", "ג", 12.0), ("ג", "נ", 12.0), ("מ", "ט", 10.0), ("ט", "מ", 10.0),
            ("פ", "כ", 10.0), ("כ", "פ", 10.0), ("א", "ל", 9.0), ("ל", "א", 9.0),
        ],
        "m12": [("ה", "רי", 8.0), ("ח", "וי", 8.0), ("ת", "ני", 7.0), ("ש", "עי", 7.0)],
        "s21": [("וי", "ח", 8.0), ("רי", "ה", 8.0), ("וו", "ט", 7.0)],
    },
    "syriac": {
        "sub": [
            ("ܕ", "ܪ", 22.0), ("ܪ", "ܕ", 22.0), ("ܒ", "ܟ", 16.0), ("ܟ", "ܒ", 16.0),
            ("ܘ", "ܙ", 14.0), ("ܙ", "ܘ", 14.0), ("ܢ", "ܝ", 16.0), ("ܝ", "ܢ", 16.0),
            ("ܥ", "ܠ", 10.0), ("ܠ", "ܥ", 10.0), ("ܚ", "ܢ", 10.0), ("ܢ", "ܚ", 10.0),
            ("ܡ", "ܣ", 10.0), ("ܣ", "ܡ", 10.0), ("ܦ", "ܩ", 11.0), ("ܩ", "ܦ", 11.0),
        ],
        "m12": [],
        "s21": [],
    },
    "sanskrit": {
        "sub": [
            ("व", "ब", 16.0), ("ब", "व", 16.0), ("ख", "र", 12.0), ("घ", "ध", 14.0),
            ("ध", "घ", 14.0), ("भ", "म", 12.0), ("म", "भ", 12.0), ("प", "य", 11.0),
            ("य", "प", 11.0), ("श", "ष", 12.0), ("ष", "श", 12.0), ("स", "म", 10.0),
        ],
        "m12": [],
        "s21": [],
    },
    "coptic": {
        "sub": [
            ("ⲁ", "ⲗ", 12.0), ("ⲗ", "ⲁ", 12.0), ("ⲉ", "ⲥ", 14.0), ("ⲥ", "ⲉ", 14.0),
            ("ⲟ", "ⲑ", 12.0), ("ⲑ", "ⲟ", 12.0), ("ⲛ", "ⲙ", 12.0), ("ⲙ", "ⲛ", 12.0),
            ("ⲡ", "ⲧ", 11.0), ("ⲧ", "ⲡ", 11.0), ("ⲩ", "ⲛ", 12.0), ("ⲛ", "ⲩ", 12.0),
        ],
        "m12": [],
        "s21": [],
    },
    "cyrillic": {
        "sub": [
            ("и", "н", 14.0), ("н", "и", 14.0), ("п", "л", 14.0), ("л", "п", 14.0),
            ("ш", "щ", 14.0), ("щ", "ш", 14.0), ("о", "а", 11.0), ("а", "о", 11.0),
            ("е", "с", 12.0), ("с", "е", 12.0), ("ъ", "ь", 14.0), ("ь", "ъ", 14.0),
            ("т", "г", 11.0), ("г", "т", 11.0), ("в", "б", 11.0), ("б", "в", 11.0),
        ],
        "m12": [],
        "s21": [],
    },
    "armenian": {
        "sub": [
            ("ա", "ս", 12.0), ("ս", "ա", 12.0), ("ն", "հ", 12.0), ("հ", "ն", 12.0),
            ("ր", "ը", 12.0), ("ը", "ր", 12.0), ("տ", "ա", 10.0), ("ո", "ռ", 11.0),
        ],
        "m12": [],
        "s21": [],
    },
    "ethiopic": {
        "sub": [
            ("ሀ", "ሁ", 10.0), ("ለ", "ሉ", 10.0), ("መ", "ሙ", 10.0), ("በ", "ቡ", 10.0),
            ("ተ", "ቱ", 10.0), ("ነ", "ኑ", 10.0),
        ],
        "m12": [],
        "s21": [],
    },
}


# ---------------------------------------------------------------------------
# Alignment & updatable confusion probability model
# ---------------------------------------------------------------------------


def align_strings(true_str: str, obs_str: str) -> list[tuple[str, str]]:
    """Needleman-Wunsch character alignment between `true_str` and `obs_str`."""
    n, m = len(true_str), len(obs_str)
    if n == 0:
        return [("", ch) for ch in obs_str]
    if m == 0:
        return [(ch, "") for ch in true_str]

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        tc = true_str[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, m + 1):
            cost_sub = prev[j - 1] + (0 if tc == obs_str[j - 1] else 1)
            cost_del = prev[j] + 1
            cost_ins = row[j - 1] + 1
            row[j] = min(cost_sub, cost_del, cost_ins)

    out: list[tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if true_str[i - 1] == obs_str[j - 1] else 1):
            out.append((true_str[i - 1], obs_str[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            out.append((true_str[i - 1], ""))
            i -= 1
        else:
            out.append(("", obs_str[j - 1]))
            j -= 1
    out.reverse()
    return out


def align_token_sequences(true_toks: list[str], obs_toks: list[str]) -> list[tuple[list[str], list[str]]]:
    """Align ground-truth and OCR token lists using banded DP + 1↔2 span matching."""
    n, m = len(true_toks), len(obs_toks)
    if n == 0 or m == 0:
        return []

    try:
        from rapidfuzz.distance import Levenshtein as _RFLev

        def _tok_dist(a: str, b: str) -> float:
            if a == b:
                return 0.0
            la, lb = len(a), len(b)
            if la == 0 or lb == 0:
                return 1.0
            if abs(la - lb) > max(3, int(0.6 * max(la, lb))):
                return 1.0
            return _RFLev.distance(a, b) / max(la, lb)
    except Exception:
        def _tok_dist(a: str, b: str) -> float:
            if a == b:
                return 0.0
            la, lb = len(a), len(b)
            if la == 0 or lb == 0:
                return 1.0
            if abs(la - lb) > max(3, int(0.6 * max(la, lb))):
                return 1.0
            prev = list(range(lb + 1))
            for i, ca in enumerate(a, 1):
                cur = [i] + [0] * lb
                for j, cb in enumerate(b, 1):
                    cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
                prev = cur
            return prev[lb] / max(la, lb)

    INF = 1e9
    band = max(40, abs(n - m) + 35)
    dp: dict[tuple[int, int], float] = {(0, 0): 0.0}
    back: dict[tuple[int, int], tuple[int, int]] = {}

    for i in range(n + 1):
        j_lo = max(0, int(i * (m / max(1, n))) - band)
        j_hi = min(m, int(i * (m / max(1, n))) + band)
        for j in range(j_lo, j_hi + 1):
            base = dp.get((i, j), INF)
            if base >= INF:
                continue
            if i < n and j < m:
                c = base + _tok_dist(true_toks[i], obs_toks[j])
                k = (i + 1, j + 1)
                if c < dp.get(k, INF):
                    dp[k] = c
                    back[k] = (1, 1)
            if i < n:
                c = base + 0.95
                k = (i + 1, j)
                if c < dp.get(k, INF):
                    dp[k] = c
                    back[k] = (1, 0)
            if j < m:
                c = base + 0.95
                k = (i, j + 1)
                if c < dp.get(k, INF):
                    dp[k] = c
                    back[k] = (0, 1)
            if i < n and j + 1 < m:
                merged = obs_toks[j] + obs_toks[j + 1]
                d = _tok_dist(true_toks[i], merged)
                if d < 0.45:
                    c = base + d + 0.15
                    k = (i + 1, j + 2)
                    if c < dp.get(k, INF):
                        dp[k] = c
                        back[k] = (1, 2)
            if i + 1 < n and j < m:
                merged = true_toks[i] + true_toks[i + 1]
                d = _tok_dist(merged, obs_toks[j])
                if d < 0.45:
                    c = base + d + 0.15
                    k = (i + 2, j + 1)
                    if c < dp.get(k, INF):
                        dp[k] = c
                        back[k] = (2, 1)

    spans: list[tuple[list[str], list[str]]] = []
    i, j = n, m
    while i > 0 or j > 0:
        step = back.get((i, j))
        if step is None:
            break
        di, dj = step
        spans.append((true_toks[i - di : i], obs_toks[j - dj : j]))
        i -= di
        j -= dj
    spans.reverse()
    return spans


@dataclass
class ConfusionModel:
    """Updatable script/language/model character & boundary confusion probability model."""

    profile: str
    language: str = ""
    model_id: str = "generic"
    n_aligned_words: int = 0
    n_aligned_chars: int = 0
    true_char_counts: dict[str, float] = field(default_factory=dict)
    sub_counts: dict[str, dict[str, float]] = field(default_factory=dict)
    del_counts: dict[str, float] = field(default_factory=dict)
    ins_counts: dict[str, float] = field(default_factory=dict)
    merge_1to2: dict[str, dict[str, float]] = field(default_factory=dict)
    split_2to1: dict[str, dict[str, float]] = field(default_factory=dict)
    space_split_count: float = 0.0
    space_merge_count: float = 0.0
    prior_strength: float = 1.0

    _total_chars_est: float = field(default=2000.0, repr=False)
    _obs_to_true_2to1: dict[str, list[str]] = field(default_factory=dict, repr=False)
    _obs2_to_true_1to2: dict[str, list[str]] = field(default_factory=dict, repr=False)

    @classmethod
    def with_priors(
        cls,
        script: str,
        language: str = "",
        model_id: str = "generic",
        prior_strength: float = 1.0,
    ) -> "ConfusionModel":
        prof = canonical_profile(script, language)
        cm = cls(profile=prof, language=language or prof, model_id=model_id, prior_strength=prior_strength)
        cm._seed_priors()
        return cm

    def _rebuild_ligature_lookups(self) -> None:
        o2t: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for true_2, mp in self.split_2to1.items():
            for obs_c, w in mp.items():
                if w >= 2.0:
                    o2t[obs_c].append((w, true_2))
        self._obs_to_true_2to1 = {
            k: [t2 for _, t2 in sorted(v, reverse=True)[:5]] for k, v in o2t.items()
        }

        o2_to_t: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for true_c, mp in self.merge_1to2.items():
            for obs_2, w in mp.items():
                if w >= 2.0:
                    o2_to_t[obs_2].append((w, true_c))
        self._obs2_to_true_1to2 = {
            k: [tc for _, tc in sorted(v, reverse=True)[:4]] for k, v in o2_to_t.items()
        }

    def _seed_priors(self) -> None:
        prior_key = "european" if self.profile in {"french", "italian", "english", "dutch"} else self.profile
        priors = _PALEOGRAPHIC_PRIORS.get(prior_key, _PALEOGRAPHIC_PRIORS["european"])
        ps = max(0.05, float(self.prior_strength))
        for tc, oc, w in priors.get("sub", []):
            self.sub_counts.setdefault(tc, {})
            self.sub_counts[tc][oc] = self.sub_counts[tc].get(oc, 0.0) + w * ps
            self.true_char_counts[tc] = max(self.true_char_counts.get(tc, 0.0), (w * 10.0) * ps)
        for tc, obs2, w in priors.get("m12", []):
            self.merge_1to2.setdefault(tc, {})
            self.merge_1to2[tc][obs2] = self.merge_1to2[tc].get(obs2, 0.0) + w * ps
            self.true_char_counts[tc] = max(self.true_char_counts.get(tc, 0.0), (w * 10.0) * ps)
        for t2, oc, w in priors.get("s21", []):
            self.split_2to1.setdefault(t2, {})
            self.split_2to1[t2][oc] = self.split_2to1[t2].get(oc, 0.0) + w * ps
            self.true_char_counts[t2[0]] = max(self.true_char_counts.get(t2[0], 0.0), (w * 10.0) * ps)
        self.space_split_count += 8.0 * ps
        self.space_merge_count += 4.0 * ps
        self._total_chars_est = max(2000.0, sum(self.true_char_counts.values()))
        self._rebuild_ligature_lookups()

    def update_from_page_pairs(
        self,
        pairs: Iterable[tuple[str, str]],
        weight: float = 1.0,
        max_word_cer: float = 0.45,
    ) -> dict[str, int]:
        """Update confusion counts from `(pred_text, gt_text)` page/line/word pairs."""
        added_words = 0
        added_edits = 0
        for pred_text, gt_text in pairs:
            gt_toks = [t for t in _TOKEN_SCAN_RE.findall(gt_text or "") if _WORD_ONLY_RE.match(t)]
            pr_toks = [t for t in _TOKEN_SCAN_RE.findall(pred_text or "") if _WORD_ONLY_RE.match(t)]
            if not gt_toks or not pr_toks:
                continue
            spans = align_token_sequences(
                [normalize_surface(t, self.profile) for t in gt_toks],
                [normalize_surface(t, self.profile) for t in pr_toks],
            )
            for gt_sp, pr_sp in spans:
                if len(gt_sp) == 1 and len(pr_sp) == 2:
                    self.space_split_count += weight
                    g, p = gt_sp[0], pr_sp[0] + pr_sp[1]
                elif len(gt_sp) == 2 and len(pr_sp) == 1:
                    self.space_merge_count += weight
                    g, p = gt_sp[0] + gt_sp[1], pr_sp[0]
                elif len(gt_sp) == 1 and len(pr_sp) == 1:
                    g, p = gt_sp[0], pr_sp[0]
                else:
                    continue

                if len(g) < 2 or len(p) < 2:
                    continue
                al = align_strings(g, p)
                errs = sum(1 for a, b in al if a != b)
                if errs / max(len(g), len(p)) > max_word_cer:
                    continue

                added_words += 1
                self.n_aligned_words += 1
                self.n_aligned_chars += len(g)

                k = 0
                while k < len(al):
                    tc, oc = al[k]
                    if tc == oc:
                        self.true_char_counts[tc] = self.true_char_counts.get(tc, 0.0) + weight
                        k += 1
                        continue

                    if k + 1 < len(al):
                        tc2, oc2 = al[k + 1]
                        if tc and oc and tc2 == "" and oc2:
                            self.merge_1to2.setdefault(tc, {})
                            self.merge_1to2[tc][oc + oc2] = self.merge_1to2[tc].get(oc + oc2, 0.0) + weight
                            self.true_char_counts[tc] = self.true_char_counts.get(tc, 0.0) + weight
                            added_edits += 1
                            k += 2
                            continue
                        if tc == "" and oc and tc2 and oc2 and tc2 != oc2:
                            self.merge_1to2.setdefault(tc2, {})
                            self.merge_1to2[tc2][oc + oc2] = self.merge_1to2[tc2].get(oc + oc2, 0.0) + weight
                            self.true_char_counts[tc2] = self.true_char_counts.get(tc2, 0.0) + weight
                            added_edits += 1
                            k += 2
                            continue
                        if tc and oc and tc2 and oc2 == "":
                            dg = tc + tc2
                            self.split_2to1.setdefault(dg, {})
                            self.split_2to1[dg][oc] = self.split_2to1[dg].get(oc, 0.0) + weight
                            self.true_char_counts[tc] = self.true_char_counts.get(tc, 0.0) + weight
                            self.true_char_counts[tc2] = self.true_char_counts.get(tc2, 0.0) + weight
                            added_edits += 1
                            k += 2
                            continue
                        if tc and oc == "" and tc2 and oc2 and tc2 != oc2:
                            dg = tc + tc2
                            self.split_2to1.setdefault(dg, {})
                            self.split_2to1[dg][oc2] = self.split_2to1[dg].get(oc2, 0.0) + weight
                            self.true_char_counts[tc] = self.true_char_counts.get(tc, 0.0) + weight
                            self.true_char_counts[tc2] = self.true_char_counts.get(tc2, 0.0) + weight
                            added_edits += 1
                            k += 2
                            continue

                    if tc and oc:
                        self.sub_counts.setdefault(tc, {})
                        self.sub_counts[tc][oc] = self.sub_counts[tc].get(oc, 0.0) + weight
                        self.true_char_counts[tc] = self.true_char_counts.get(tc, 0.0) + weight
                        added_edits += 1
                    elif tc and not oc:
                        self.del_counts[tc] = self.del_counts.get(tc, 0.0) + weight
                        self.true_char_counts[tc] = self.true_char_counts.get(tc, 0.0) + weight
                        added_edits += 1
                    elif oc and not tc:
                        self.ins_counts[oc] = self.ins_counts.get(oc, 0.0) + weight
                        added_edits += 1
                    k += 1

        self._total_chars_est = max(2000.0, sum(self.true_char_counts.values()))
        self._rebuild_ligature_lookups()
        return {"aligned_words": added_words, "logged_edits": added_edits}

    def merge_from(self, other: "ConfusionModel", scale: float = 1.0) -> None:
        self.n_aligned_words = max(0, int(self.n_aligned_words + other.n_aligned_words * scale))
        self.n_aligned_chars = max(0, int(self.n_aligned_chars + other.n_aligned_chars * scale))
        self.space_split_count = max(0.0, self.space_split_count + other.space_split_count * scale)
        self.space_merge_count = max(0.0, self.space_merge_count + other.space_merge_count * scale)
        for k, v in other.true_char_counts.items():
            nv = self.true_char_counts.get(k, 0.0) + v * scale
            if nv > 1e-9:
                self.true_char_counts[k] = nv
            else:
                self.true_char_counts.pop(k, None)
        for k, v in other.del_counts.items():
            nv = self.del_counts.get(k, 0.0) + v * scale
            if nv > 1e-9:
                self.del_counts[k] = nv
            else:
                self.del_counts.pop(k, None)
        for k, v in other.ins_counts.items():
            nv = self.ins_counts.get(k, 0.0) + v * scale
            if nv > 1e-9:
                self.ins_counts[k] = nv
            else:
                self.ins_counts.pop(k, None)
        for dst, src in (
            (self.sub_counts, other.sub_counts),
            (self.merge_1to2, other.merge_1to2),
            (self.split_2to1, other.split_2to1),
        ):
            for k1, mp in src.items():
                row = dst.setdefault(k1, {})
                for k2, v in mp.items():
                    nv = row.get(k2, 0.0) + v * scale
                    if nv > 1e-9:
                        row[k2] = nv
                    else:
                        row.pop(k2, None)
        self._total_chars_est = max(2000.0, sum(self.true_char_counts.values()))
        self._rebuild_ligature_lookups()

    def ligature_variants(self, obs_norm: str, max_variants: int = 32) -> list[str]:
        out: list[str] = []
        seen: set[str] = {obs_norm}
        for idx, ch in enumerate(obs_norm):
            expansions = self._obs_to_true_2to1.get(ch)
            if not expansions:
                continue
            for t2 in expansions:
                v = obs_norm[:idx] + t2 + obs_norm[idx + 1 :]
                if v not in seen:
                    seen.add(v)
                    out.append(v)
                    if len(out) >= max_variants:
                        return out
        for idx in range(len(obs_norm) - 1):
            dg = obs_norm[idx : idx + 2]
            contractions = self._obs2_to_true_1to2.get(dg)
            if not contractions:
                continue
            for tc in contractions:
                v = obs_norm[:idx] + tc + obs_norm[idx + 2 :]
                if v not in seen:
                    seen.add(v)
                    out.append(v)
                    if len(out) >= max_variants:
                        return out
        return out

    # --- Negative log-probability edit costs ---

    def sub_cost(self, true_c: str, obs_c: str) -> float:
        if true_c == obs_c:
            return 0.0
        cnt = self.sub_counts.get(true_c, {}).get(obs_c, 0.0)
        denom = self.true_char_counts.get(true_c, 0.0) + 120.0
        p = (cnt + 0.15) / denom
        return max(0.85, min(6.2, -math.log(max(p, 1e-5))))

    def del_cost(self, true_c: str) -> float:
        cnt = self.del_counts.get(true_c, 0.0)
        denom = self.true_char_counts.get(true_c, 0.0) + 150.0
        p = (cnt + 0.20) / denom
        return max(1.6, min(6.0, -math.log(max(p, 1e-5))))

    def ins_cost(self, obs_c: str) -> float:
        cnt = self.ins_counts.get(obs_c, 0.0)
        p = (cnt + 0.25) / (self._total_chars_est + 400.0)
        return max(1.7, min(6.2, -math.log(max(p, 1e-5))))

    def merge_1to2_cost(self, true_c: str, obs_2: str) -> float:
        cnt = self.merge_1to2.get(true_c, {}).get(obs_2, 0.0)
        if cnt <= 0.0:
            return 9.5
        denom = self.true_char_counts.get(true_c, 0.0) + 140.0
        p = (cnt + 0.1) / denom
        return max(1.1, min(6.0, -math.log(max(p, 1e-5))))

    def split_2to1_cost(self, true_2: str, obs_c: str) -> float:
        cnt = self.split_2to1.get(true_2, {}).get(obs_c, 0.0)
        if cnt <= 0.0:
            return 9.5
        denom = self.true_char_counts.get(true_2[0], 0.0) + 160.0
        p = (cnt + 0.1) / denom
        return max(1.1, min(6.0, -math.log(max(p, 1e-5))))

    def space_split_cost(self) -> float:
        denom = max(400.0, float(self.n_aligned_words) + 400.0)
        p = (self.space_split_count + 1.0) / denom
        return max(1.1, min(4.8, -math.log(max(p, 1e-4))))

    def space_merge_cost(self) -> float:
        denom = max(400.0, float(self.n_aligned_words) + 400.0)
        p = (self.space_merge_count + 0.5) / denom
        return max(1.8, min(5.5, -math.log(max(p, 1e-4))))

    def top_confusions(self, limit: int = 20) -> list[dict[str, Any]]:
        rows: list[tuple[float, str, str, str]] = []
        for tc, mp in self.sub_counts.items():
            for oc, cnt in mp.items():
                if cnt > 0:
                    rows.append((cnt, "sub", tc, oc))
        for tc, mp in self.merge_1to2.items():
            for o2, cnt in mp.items():
                if cnt > 0:
                    rows.append((cnt, "1to2", tc, o2))
        for t2, mp in self.split_2to1.items():
            for oc, cnt in mp.items():
                if cnt > 0:
                    rows.append((cnt, "2to1", t2, oc))
        rows.sort(key=lambda x: x[0], reverse=True)
        return [{"op": op, "true": a, "obs": b, "weight": round(w, 2)} for w, op, a, b in rows[:limit]]

    def weighted_edit_cost(
        self,
        cand_true: str,
        obs: str,
        char_confs: list[float] | None = None,
        char_alts: list[list[tuple[str, float]] | None] | None = None,
        max_cost: float = 9.0,
    ) -> tuple[float, list[str]]:
        """Minimum weighted edit cost transforming `cand_true -> obs` + human-readable edit trace.

        Integrates per-character CTC `char_confs` gating AND optional CTC top-k `char_alts`
        visual runner-up evidence (`[(alt_char, alt_prob), ...]`).
        """
        n, m = len(cand_true), len(obs)
        if cand_true == obs:
            return 0.0, []
        if abs(n - m) > 3:
            return max_cost + 1.0, []

        def _conf_mult(obs_idx: int) -> float:
            if not char_confs or obs_idx < 0 or obs_idx >= len(char_confs):
                return 1.0
            c = max(0.0, min(1.0, float(char_confs[obs_idx])))
            if c < 0.70:
                return 0.50 + 0.50 * (c / 0.70)
            if c >= 0.94:
                return 1.55
            return 1.0 + 0.45 * ((c - 0.70) / 0.24)

        def _alt_visual_mult(obs_idx: int, true_c: str) -> float:
            if not char_alts or obs_idx < 0 or obs_idx >= len(char_alts):
                return 1.0
            alts = char_alts[obs_idx]
            if not alts:
                return 1.0
            nt = normalize_surface(true_c, self.profile)
            for ac, ap in alts:
                if normalize_surface(ac, self.profile) == nt and ap >= 0.08:
                    # Strong visual confirmation from Kraken's own CTC top-k logits!
                    return max(0.32, 0.80 - 0.55 * min(1.0, float(ap)))
            return 1.0

        INF = max_cost + 5.0
        dp = [[INF] * (m + 1) for _ in range(n + 1)]
        back: list[list[tuple[int, int, str] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
        dp[0][0] = 0.0

        for i in range(n + 1):
            for j in range(m + 1):
                base = dp[i][j]
                if base > max_cost:
                    continue
                if i < n and j < m:
                    tc, oc = cand_true[i], obs[j]
                    if tc == oc:
                        c = base
                        op = ""
                    else:
                        am = _alt_visual_mult(j, tc)
                        c = base + self.sub_cost(tc, oc) * _conf_mult(j) * am
                        op = f"{oc}->{tc}" + ("*" if am < 0.9 else "")
                    if c < dp[i + 1][j + 1]:
                        dp[i + 1][j + 1] = c
                        back[i + 1][j + 1] = (1, 1, op)
                if i < n:
                    c = base + self.del_cost(cand_true[i])
                    if c < dp[i + 1][j]:
                        dp[i + 1][j] = c
                        back[i + 1][j] = (1, 0, f"+{cand_true[i]}")
                if j < m:
                    c = base + self.ins_cost(obs[j]) * _conf_mult(j)
                    if c < dp[i][j + 1]:
                        dp[i][j + 1] = c
                        back[i][j + 1] = (0, 1, f"-{obs[j]}")
                if i < n and j + 1 < m:
                    o2 = obs[j : j + 2]
                    ec = self.merge_1to2_cost(cand_true[i], o2)
                    if ec < 8.0:
                        cm = 0.5 * (_conf_mult(j) + _conf_mult(j + 1))
                        c = base + ec * cm
                        if c < dp[i + 1][j + 2]:
                            dp[i + 1][j + 2] = c
                            back[i + 1][j + 2] = (1, 2, f"{o2}->{cand_true[i]}")
                if i + 1 < n and j < m:
                    t2 = cand_true[i : i + 2]
                    ec = self.split_2to1_cost(t2, obs[j])
                    if ec < 8.0:
                        c = base + ec * _conf_mult(j)
                        if c < dp[i + 2][j + 1]:
                            dp[i + 2][j + 1] = c
                            back[i + 2][j + 1] = (2, 1, f"{obs[j]}->{t2}")

        final_cost = dp[n][m]
        if final_cost > max_cost:
            return final_cost, []
        ops: list[str] = []
        i, j = n, m
        while i > 0 or j > 0:
            step = back[i][j]
            if step is None:
                break
            di, dj, op = step
            if op:
                ops.append(op)
            i -= di
            j -= dj
        ops.reverse()
        return final_cost, ops

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "language": self.language,
            "model_id": self.model_id,
            "n_aligned_words": self.n_aligned_words,
            "n_aligned_chars": self.n_aligned_chars,
            "prior_strength": self.prior_strength,
            "true_char_counts": self.true_char_counts,
            "sub_counts": self.sub_counts,
            "del_counts": self.del_counts,
            "ins_counts": self.ins_counts,
            "merge_1to2": self.merge_1to2,
            "split_2to1": self.split_2to1,
            "space_split_count": self.space_split_count,
            "space_merge_count": self.space_merge_count,
        }

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "ConfusionModel":
        d = json.loads(path.read_text(encoding="utf-8"))
        cm = cls(
            profile=d["profile"],
            language=d.get("language", ""),
            model_id=d.get("model_id", "generic"),
            n_aligned_words=int(d.get("n_aligned_words", 0)),
            n_aligned_chars=int(d.get("n_aligned_chars", 0)),
            prior_strength=float(d.get("prior_strength", 1.0)),
            true_char_counts={k: float(v) for k, v in d.get("true_char_counts", {}).items()},
            sub_counts={k: {k2: float(v2) for k2, v2 in v.items()} for k, v in d.get("sub_counts", {}).items()},
            del_counts={k: float(v) for k, v in d.get("del_counts", {}).items()},
            ins_counts={k: float(v) for k, v in d.get("ins_counts", {}).items()},
            merge_1to2={k: {k2: float(v2) for k2, v2 in v.items()} for k, v in d.get("merge_1to2", {}).items()},
            split_2to1={k: {k2: float(v2) for k2, v2 in v.items()} for k, v in d.get("split_2to1", {}).items()},
            space_split_count=float(d.get("space_split_count", 0.0)),
            space_merge_count=float(d.get("space_merge_count", 0.0)),
        )
        cm._total_chars_est = max(2000.0, sum(cm.true_char_counts.values()))
        cm._rebuild_ligature_lookups()
        return cm


# ---------------------------------------------------------------------------
# Fast SymSpell historical lexicon + compound/ortho shields + keyed cache
# ---------------------------------------------------------------------------


def _ingest_lines_into_counters(lines: Iterable[str], profile: str, uni: Counter, bi: Counter) -> None:
    for ln in lines:
        toks = [
            normalize_surface(t, profile)
            for t in _TOKEN_SCAN_RE.findall(ln or "")
            if _WORD_ONLY_RE.match(t)
        ]
        toks = [t for t in toks if t]
        uni.update(toks)
        for a, b in zip(toks, toks[1:]):
            bi[(a, b)] += 1


def _load_xml_corpus_tokens(
    corpus_dirs: list[Path],
    profile: str,
    max_files_per_dir: int = 800,
) -> tuple[Counter, Counter]:
    uni: Counter = Counter()
    bi: Counter = Counter()
    for cdir in corpus_dirs:
        if not cdir.exists():
            continue
        xmls = sorted(cdir.rglob("*.xml"))[:max_files_per_dir]
        for xp in xmls:
            try:
                rt = ET.parse(xp).getroot()
                lines = [
                    (u.text or "").strip()
                    for u in rt.findall(".//{*}TextLine//{*}Unicode")
                    if u.text and u.text.strip()
                ]
                if not lines:
                    # Fallback for ALTO XML (`<TextLine><String CONTENT="..."/></TextLine>`)
                    for tl in rt.findall(".//{*}TextLine"):
                        parts = [
                            (st.attrib.get("CONTENT") or "").strip()
                            for st in tl.findall(".//{*}String")
                            if (st.attrib.get("CONTENT") or "").strip()
                        ]
                        if parts:
                            lines.append(" ".join(parts))
                _ingest_lines_into_counters(lines, profile, uni, bi)
            except Exception:
                continue
        if not xmls:
            txts = sorted(cdir.rglob("*.txt"))[:max_files_per_dir]
            for tp in txts:
                try:
                    raw = tp.read_text(encoding="utf-8", errors="replace")
                    _ingest_lines_into_counters(raw.splitlines(), profile, uni, bi)
                except Exception:
                    continue
    return uni, bi


def _load_parquet_corpus_tokens(
    corpus_dir: Path,
    profile: str,
    allowed_languages: set[str] | None = None,
    require_train_split: bool = True,
    exclude_substrings: set[str] | None = None,
    max_files: int = 26,
) -> tuple[Counter, Counter]:
    uni: Counter = Counter()
    bi: Counter = Counter()
    if not corpus_dir.exists():
        return uni, bi
    try:
        import pyarrow.parquet as pq
    except Exception:
        return uni, bi

    excl = {e.lower() for e in (exclude_substrings or set())}
    for pf in sorted(corpus_dir.rglob("*.parquet"))[:max_files]:
        if any(ex in pf.name.lower() for ex in excl):
            continue
        try:
            sch = pq.read_schema(pf)
            names = set(sch.names)
            if "text" not in names:
                continue
            cols = ["text"]
            for opt in ("language", "gen_split", "project"):
                if opt in names:
                    cols.append(opt)
            tbl = pq.read_table(pf, columns=cols)
            texts = tbl["text"].to_pylist()
            langs = tbl["language"].to_pylist() if "language" in cols else [None] * len(texts)
            splits = tbl["gen_split"].to_pylist() if "gen_split" in cols else [None] * len(texts)
            projs = tbl["project"].to_pylist() if "project" in cols else [None] * len(texts)

            kept: list[str] = []
            for txt, lg, sp, pr in zip(texts, langs, splits, projs):
                if not txt:
                    continue
                if require_train_split and sp is not None and str(sp).lower() not in {"train", ""}:
                    continue
                if allowed_languages and lg is not None:
                    if str(lg).strip().lower() not in allowed_languages:
                        continue
                if excl and pr is not None:
                    pr_l = str(pr).lower()
                    if any(ex in pr_l for ex in excl):
                        continue
                kept.append(str(txt))
            _ingest_lines_into_counters(kept, profile, uni, bi)
        except Exception:
            continue
    return uni, bi


def _load_official_dict_forms(
    profile: str,
    data_root: Path,
    max_forms: int = 220_000,
) -> set[str]:
    forms: set[str] = set()
    # 1. Read-only open-license vernacular spellcheck dictionaries (`data/vocabs/open_dicts/<profile>.txt`)
    open_fp = data_root / "vocabs" / "open_dicts" / f"{profile}.txt"
    if open_fp.exists():
        try:
            for raw_ln in open_fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                nf = normalize_surface(raw_ln.strip(), profile)
                if len(nf) >= 2:
                    forms.add(nf)
                    if len(forms) >= max_forms:
                        break
        except Exception:
            pass
    # 2. Read-only classical dictionaries (`data/vocabs/dictionaries_v2.sqlite`)
    domain_map = {
        "greek": "greek_ancient",
        "latin": "latin_medieval",
        "arabic": "arabic_premodern",
        "sanskrit": "sanskrit_ayurveda",
    }
    dom = domain_map.get(profile)
    if not dom:
        return forms
    db_path = data_root / "vocabs" / "dictionaries_v2.sqlite"
    if not db_path.exists():
        return forms
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        for (f,) in con.execute("SELECT form FROM dict_terms WHERE domain = ? LIMIT ?", (dom, max_forms)):
            nf = normalize_surface(f, profile)
            if len(nf) >= 2:
                forms.add(nf)
        if profile == "greek":
            for (f,) in con.execute("SELECT form FROM morpheus_greek LIMIT ?", (max_forms,)):
                nf = normalize_surface(f, profile)
                if len(nf) >= 2:
                    forms.add(nf)
        con.close()
    except Exception:
        pass
    return forms


class HistoricalLexicon:
    """Read-only historical vocabulary + bigrams + compound/ortho shields + SymSpell index."""

    def __init__(
        self,
        profile: str,
        word_freq: Counter[str],
        bigrams: Counter[tuple[str, str]] | None = None,
        dict_forms: set[str] | None = None,
        max_index_words: int = 85_000,
    ) -> None:
        self.profile = profile
        self.word_freq: Counter[str] = Counter(word_freq)
        self.bigrams: Counter[tuple[str, str]] = Counter(bigrams or {})
        self.dict_forms: set[str] = set(dict_forms or set())
        self.total_tokens: int = max(1, sum(self.word_freq.values()))

        self.ortho_keys: set[str] = set()
        for w, freq in self.word_freq.items():
            if freq >= 2 or w in self.dict_forms:
                ok = orthography_key(w, profile)
                if len(ok) >= 2:
                    self.ortho_keys.add(ok)
        for w in self.dict_forms:
            ok = orthography_key(w, profile)
            if len(ok) >= 2:
                self.ortho_keys.add(ok)

        self._del1_index: dict[str, list[str]] = defaultdict(list)
        self._len_buckets: dict[int, list[str]] = defaultdict(list)
        indexed_words: list[str] = [w for w, _ in self.word_freq.most_common(max_index_words)]
        seen = set(indexed_words)
        rem = max(0, max_index_words - len(indexed_words))
        if rem > 0 and self.dict_forms:
            for dw in self.dict_forms:
                if dw not in seen and 2 <= len(dw) <= 22:
                    indexed_words.append(dw)
                    seen.add(dw)
                    rem -= 1
                    if rem <= 0:
                        break

        for w in indexed_words:
            if not (2 <= len(w) <= 24):
                continue
            self._len_buckets[len(w)].append(w)
            self._del1_index[w].append(w)
            for idx in range(len(w)):
                d1 = w[:idx] + w[idx + 1 :]
                self._del1_index[d1].append(w)

    def freq(self, norm_word: str) -> int:
        return int(self.word_freq.get(norm_word, 0))

    def is_attested(self, norm_word: str, min_corpus_freq: int = 2) -> bool:
        if self.word_freq.get(norm_word, 0) >= min_corpus_freq:
            return True
        return norm_word in self.dict_forms

    def is_valid_orthographic_variant(self, norm_word: str) -> bool:
        if len(norm_word) < 3:
            return False
        ok = orthography_key(norm_word, self.profile)
        return len(ok) >= 2 and ok in self.ortho_keys

    def is_valid_compound_or_morph(self, norm_word: str) -> bool:
        """Compound-word & morphological shield (German compounds + Semitic proclitics)."""
        L = len(norm_word)
        if self.profile == "german" and L >= 8:
            # Check `stem_a + linking_el + stem_b` where both halves are strong content stems (>=4 chars)
            # (Prevents falsely splitting valid compounds like `bürgermeisteramt`, `gerichtsordnung`, `rathhausschlüssel`)
            for cut in range(4, L - 3):
                left = norm_word[:cut]
                if self.word_freq.get(left, 0) < 12:
                    continue
                for link in ("", "s", "es", "n", "en", "e", "er"):
                    rstart = cut + len(link)
                    if rstart >= L - 3:
                        continue
                    if link and not norm_word[cut:rstart] == link:
                        continue
                    right = norm_word[rstart:]
                    if len(right) >= 4 and self.word_freq.get(right, 0) >= 12:
                        return True
        elif self.profile == "arabic" and L >= 5:
            # Proclitic + attested high-freq stem (`و/ف/ب/ل/ك` + `ال` + stem)
            for pref in ("وال", "بال", "فال", "كال", "لل", "ولل", "ال", "و", "ف", "ب", "ل"):
                if norm_word.startswith(pref) and len(norm_word) - len(pref) >= 4:
                    stem = norm_word[len(pref) :]
                    if self.word_freq.get(stem, 0) >= 15 or stem in self.dict_forms:
                        return True
        elif self.profile == "hebrew" and L >= 5:
            for pref in ("ואל", "באל", "לאל", "אל", "ו", "ה", "ב", "ל", "כ", "מ", "ש"):
                if norm_word.startswith(pref) and len(norm_word) - len(pref) >= 4:
                    stem = norm_word[len(pref) :]
                    if self.word_freq.get(stem, 0) >= 12:
                        return True
        return False

    def log_unigram_prior(self, norm_word: str, doc_self: Counter[str] | None = None) -> float:
        f = float(self.word_freq.get(norm_word, 0))
        if f <= 0.0 and norm_word in self.dict_forms:
            f = 1.2
        if doc_self:
            df = float(doc_self.get(norm_word, 0))
            if df >= 2.0:
                f += df * 25.0
        return math.log((f + 0.5) / (self.total_tokens + 20_000.0))

    def log_bigram_bonus(self, prev_w: str, cand: str, next_w: str) -> float:
        bonus = 0.0
        if prev_w:
            c_l = self.bigrams.get((prev_w, cand), 0)
            if c_l > 0:
                bonus += min(2.4, 0.55 * math.log1p(c_l))
        if next_w:
            c_r = self.bigrams.get((cand, next_w), 0)
            if c_r > 0:
                bonus += min(2.4, 0.55 * math.log1p(c_r))
        return bonus

    def generate_candidates(
        self,
        obs_norm: str,
        doc_self: Counter[str] | None = None,
        confusion: ConfusionModel | None = None,
        max_candidates: int = 90,
    ) -> list[str]:
        cands: set[str] = set()
        if not obs_norm:
            return []

        keys = [obs_norm]
        for idx in range(len(obs_norm)):
            keys.append(obs_norm[:idx] + obs_norm[idx + 1 :])

        for k in keys:
            hits = self._del1_index.get(k)
            if hits:
                cands.update(hits)

        if confusion is not None:
            for lv in confusion.ligature_variants(obs_norm):
                if lv in self.word_freq or lv in self.dict_forms or (doc_self and lv in doc_self):
                    cands.add(lv)

        if doc_self:
            ds_idx = getattr(doc_self, "del1_index", None)
            if ds_idx is not None:
                for k in keys:
                    hits = ds_idx.get(k)
                    if hits:
                        cands.update(hits)
            else:
                lo = len(obs_norm)
                for dw, cnt in doc_self.items():
                    if cnt >= 2 and abs(len(dw) - lo) <= 2:
                        cands.add(dw)

        cands.discard(obs_norm)
        if len(cands) <= max_candidates:
            return list(cands)

        def _rank(w: str) -> float:
            return (
                self.word_freq.get(w, 0)
                + (doc_self.get(w, 0) * 50 if doc_self else 0)
                + (1 if w in self.dict_forms else 0)
            )

        return sorted(cands, key=_rank, reverse=True)[:max_candidates]

    def generate_gap_candidates(
        self,
        pattern: str,
        min_missing: int = 1,
        max_missing: int = 3,
        doc_self: Counter[str] | None = None,
        max_candidates: int = 60,
    ) -> list[str]:
        parts = _LACUNA_TOKEN_RE.split(pattern)
        lits = [normalize_surface(parts[i], self.profile) for i in range(0, len(parts), 2)]
        n_gaps = len(parts) // 2
        if n_gaps == 0:
            return []
        prefix = lits[0]
        suffix = lits[-1]
        min_len = sum(len(x) for x in lits) + n_gaps * min_missing
        max_len = sum(len(x) for x in lits) + n_gaps * max_missing
        regex_str = "^" + f".{{{min_missing},{max_missing}}}".join(re.escape(x) for x in lits) + "$"
        rx = re.compile(regex_str)

        pool: set[str] = set()
        for L in range(min_len, max_len + 1):
            for w in self._len_buckets.get(L, ()):
                if (not prefix or w.startswith(prefix)) and (not suffix or w.endswith(suffix)):
                    if rx.match(w):
                        pool.add(w)
        if doc_self:
            for dw, cnt in doc_self.items():
                if cnt >= 2 and min_len <= len(dw) <= max_len and rx.match(dw):
                    pool.add(dw)

        hits = sorted(
            pool,
            key=lambda w: self.word_freq.get(w, 0) + (doc_self.get(w, 0) * 50 if doc_self else 0),
            reverse=True,
        )
        return hits[:max_candidates]

    @classmethod
    def for_profile(
        cls,
        script: str,
        language: str = "",
        data_root: Path | None = None,
        exclude_corpora: set[str] | None = None,
        use_cache: bool = True,
    ) -> "HistoricalLexicon":
        """Load a zero-leakage historical lexicon + bigrams for any of the 16 profiles."""
        root = data_root or Path("data")
        prof = canonical_profile(script, language)
        excl = sorted({e.lower() for e in (exclude_corpora or set())})
        excl_set = set(excl)

        cache_dir = root / "eval" / "postcorr_confusions" / "_lex_cache"
        key_hash = hashlib.md5(f"v12|{prof}|{','.join(excl)}".encode("utf-8")).hexdigest()[:12]
        cache_fp = cache_dir / f"lex_{prof}_{key_hash}.json"

        dict_forms = _load_official_dict_forms(prof, root)
        seed_map = {
            "german": _ENHG_ORTHO_SEED,
            "french": _FRENCH_HIST_SEED,
            "italian": _ITALIAN_HIST_SEED,
            "english": _ENGLISH_HIST_SEED,
            "dutch": _DUTCH_HIST_SEED,
        }
        if prof in seed_map:
            dict_forms.update(seed_map[prof])

        cached_profiles = {"german", "european", "french", "italian", "english", "dutch"}
        if use_cache and prof in cached_profiles and cache_fp.exists():
            try:
                cached = json.loads(cache_fp.read_text(encoding="utf-8"))
                uni = Counter({k: int(v) for k, v in cached.get("uni", {}).items()})
                bi = Counter({tuple(k.split("\t", 1)): int(v) for k, v in cached.get("bi", {}).items() if "\t" in k})
                return cls(profile=prof, word_freq=uni, bigrams=bi, dict_forms=dict_forms)
            except Exception:
                pass

        uni: Counter[str] = Counter()
        bi: Counter[tuple[str, str]] = Counter()
        htr_root = root / "corpora_htr"

        if prof == "german":
            # NOTE: Intentionally skip `data/corpora/pgp/_ocr_lexicon_german.json` which contains
            # ~165k filename artifacts (`out`, `png`, `r`, `l`, `la`); rely strictly on verified
            # human-GT XML/Parquet HTR corpora (~3M clean tokens) + read-only `open_dicts/german.txt`.
            xml_sources = [
                ("german_stabs_ratsbuch_16c", 600),
                ("s13_german_icfhr2016_kanzlei", 600),
                ("german_dresden_hofdiarium_1653", 50),
                ("german_dresden_hofdiarium_1665", 50),
                ("s13_german_kurrent_19c_swiss", 2500),
                ("german_semper_manuscripts_19c", 2500),
                ("german_semper_proofs_19c", 2000),
                ("em_bullinger_lat_deu_16c", 265),
            ]
            for name, lim in xml_sources:
                if any(ex in name.lower() for ex in excl_set):
                    continue
                u, b = _load_xml_corpus_tokens([htr_root / name], "german", max_files_per_dir=lim)
                uni.update(u)
                bi.update(b)
            for pname, langs in [
                ("german_scads_handwriting_ccby", None),
                ("em_catmus_modern_multilang", {"german", "de", "deu"}),
            ]:
                if any(ex in pname.lower() for ex in excl_set):
                    continue
                u, b = _load_parquet_corpus_tokens(
                    htr_root / pname,
                    "german",
                    allowed_languages=langs,
                    require_train_split=True,
                    exclude_substrings=excl_set,
                )
                uni.update(u)
                bi.update(b)
            for sw in _ENHG_ORTHO_SEED:
                nw = normalize_surface(sw, "german")
                uni[nw] = max(uni[nw], 40)

        elif prof == "french":
            u, b = _load_parquet_corpus_tokens(
                htr_root / "em_catmus_modern_multilang",
                "french",
                allowed_languages={"french", "fr", "fra"},
                require_train_split=True,
                exclude_substrings=excl_set,
            )
            uni.update(u)
            bi.update(b)
            for xname, lim in [
                ("s13_french_cremma17", 400),
                ("s13_french_cremma18", 400),
                ("fr_lectaurep_mariages_18c", 400),
            ]:
                if any(ex in xname.lower() for ex in excl_set):
                    continue
                u, b = _load_xml_corpus_tokens([htr_root / xname], "french", max_files_per_dir=lim)
                uni.update(u)
                bi.update(b)
            for sw in _FRENCH_HIST_SEED:
                uni[sw] = max(uni[sw], 50)

        elif prof == "italian":
            for pname in ("italian_catmus_16_19c", "italian_lam_muratori_nc", "em_catmus_modern_multilang"):
                if any(ex in pname.lower() for ex in excl_set):
                    continue
                pq_excl = set(excl_set)
                if pname == "italian_lam_muratori_nc":
                    pq_excl.update({"test", "val"})
                u, b = _load_parquet_corpus_tokens(
                    htr_root / pname,
                    "italian",
                    allowed_languages={"italian", "it", "ita"},
                    require_train_split=True,
                    exclude_substrings=pq_excl,
                )
                uni.update(u)
                bi.update(b)
            for xname, lim in [
                ("italian_lidi_ligorio_16c", 500),
                ("italian_htromance_med", 200),
                ("em_italian_episearch_18c", 40),
            ]:
                if any(ex in xname.lower() for ex in excl_set):
                    continue
                u, b = _load_xml_corpus_tokens([htr_root / xname], "italian", max_files_per_dir=lim)
                uni.update(u)
                bi.update(b)
            rin_dir = htr_root / "italian_rinuccini22_17c"
            if rin_dir.exists() and not any(ex in "rinuccini" for ex in excl_set):
                rin_lines: list[str] = []
                for jp in sorted(rin_dir.rglob("*.json"))[:10_000]:
                    try:
                        txt = str(json.loads(jp.read_text(encoding="utf-8")).get("text") or "").strip()
                        if txt:
                            rin_lines.append(txt)
                    except Exception:
                        continue
                _ingest_lines_into_counters(rin_lines, "italian", uni, bi)
            for sw in _ITALIAN_HIST_SEED:
                uni[sw] = max(uni[sw], 50)

        elif prof == "english":
            if not any(ex in "sloane" for ex in excl_set):
                u, b = _load_xml_corpus_tokens([htr_root / "em_english_sloane_17c"], "english", max_files_per_dir=200)
                uni.update(u)
                bi.update(b)
            u, b = _load_parquet_corpus_tokens(
                htr_root / "em_catmus_modern_multilang",
                "english",
                allowed_languages={"english", "en", "eng"},
                require_train_split=True,
                exclude_substrings=excl_set,
            )
            uni.update(u)
            bi.update(b)
            for sw in _ENGLISH_HIST_SEED:
                uni[sw] = max(uni[sw], 50)

        elif prof == "dutch":
            u, b = _load_parquet_corpus_tokens(
                htr_root / "em_catmus_modern_multilang",
                "dutch",
                allowed_languages={"dutch", "nl", "nld"},
                require_train_split=True,
                exclude_substrings=excl_set,
            )
            uni.update(u)
            bi.update(b)
            for sw in _DUTCH_HIST_SEED:
                uni[sw] = max(uni[sw], 50)

        elif prof == "european":
            base_lex = load_script_lexicon("european", data_root=root)
            _artifact_drop = {"out", "png", "jpg", "jpeg", "tif", "tiff", "xml"}
            for w, f in base_lex.items():
                nw = normalize_surface(w, "european")
                if nw and nw not in _artifact_drop:
                    uni[nw] += f
            for name, lim in [
                ("em_english_sloane_17c", 200),
                ("em_gwalther_16c_humanist", 200),
                ("em_italian_episearch_18c", 40),
                ("em_bullinger_lat_deu_16c", 200),
            ]:
                if any(ex in name.lower() for ex in excl_set):
                    continue
                u, b = _load_xml_corpus_tokens([htr_root / name], "european", max_files_per_dir=lim)
                uni.update(u)
                bi.update(b)
            for pname in ("em_catmus_modern_multilang", "italian_catmus_16_19c"):
                if any(ex in pname.lower() for ex in excl_set):
                    continue
                u, b = _load_parquet_corpus_tokens(
                    htr_root / pname,
                    "european",
                    allowed_languages={"french", "fr", "fra", "english", "en", "eng", "italian", "it", "ita", "dutch", "nl", "spanish", "es"},
                    require_train_split=True,
                    exclude_substrings=excl_set,
                )
                uni.update(u)
                bi.update(b)
        else:
            raw_lex = load_script_lexicon(prof, data_root=root)
            for w, f in raw_lex.items():
                nw = normalize_surface(w, prof)
                if nw:
                    uni[nw] += f
            raw_bi = load_script_bigrams(prof, data_root=root)
            for k, f in raw_bi.items():
                if isinstance(k, tuple) and len(k) == 2:
                    a, b = normalize_surface(k[0], prof), normalize_surface(k[1], prof)
                    if a and b:
                        bi[(a, b)] += f
                elif isinstance(k, str) and " " in k:
                    parts = k.split(" ", 1)
                    a, b = normalize_surface(parts[0], prof), normalize_surface(parts[1], prof)
                    if a and b:
                        bi[(a, b)] += f

        if use_cache and prof in cached_profiles and uni:
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                payload = {
                    "uni": dict(uni.most_common(120_000)),
                    "bi": {f"{a}\t{b}": int(v) for (a, b), v in bi.most_common(80_000)},
                }
                cache_fp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            except OSError:
                pass

        return cls(profile=prof, word_freq=uni, bigrams=bi, dict_forms=dict_forms)


# ---------------------------------------------------------------------------
# Fast per-page language routing (multilingual codices & code-switching!)
# ---------------------------------------------------------------------------

_STOPWORD_SIGNATURES: dict[str, set[str]] = {
    "german": {"und", "vnd", "der", "die", "das", "den", "dem", "des", "von", "mit", "zu", "auf", "auff", "ist", "nicht", "nit", "auch", "aber", "sich", "haben", "sein", "werden", "durch", "nach", "bei", "bey"},
    "french": {"les", "des", "une", "pour", "dans", "avec", "sur", "par", "mais", "plus", "sont", "ont", "nous", "vous", "leur", "que", "qui", "pas", "est", "aux", "cette", "comme", "avoir", "estre", "etre", "estoit", "avoit"},
    "italian": {
        "che", "per", "con", "non", "una", "del", "della", "delle", "degli", "delli",
        "dal", "dalla", "dalle", "dalli", "nel", "nella", "nelle", "nelli", "di", "il",
        "la", "le", "li", "al", "alla", "alle", "alli", "da", "gli", "ma", "si", "sono",
        "hanno", "stato", "stata", "come", "tutto", "tutti", "questo", "questa", "questi",
        "queste", "quello", "quella", "quelli", "quelle", "quale", "quali", "loro", "suo",
        "sua", "suoi", "molto", "molti", "anche", "ancora", "dopo", "detto", "detta",
        "essere", "esser", "havere", "haver", "havendo", "signor", "papa", "roma",
    },
    "english": {"the", "and", "that", "for", "with", "this", "have", "from", "your", "you", "was", "were", "his", "her", "they", "their", "will", "would", "shall", "hath", "unto", "upon"},
    "dutch": {"van", "het", "een", "met", "voor", "niet", "maar", "zijn", "haar", "ook", "nog", "wel", "bij", "tot", "uit", "door", "naar", "over", "ende", "dese", "sijn", "heeft"},
    "latin": {"est", "sunt", "quod", "cum", "sed", "autem", "enim", "etiam", "atque", "quae", "quam", "quia", "vel", "hoc", "haec", "ille", "illa", "esse", "non", "per", "ad", "ex", "de", "in"},
}


def detect_page_profile(
    text: str,
    candidate_profiles: list[str] | None = None,
    default_profile: str = "german",
) -> tuple[str, str | None, float]:
    """Fast (<1ms) script + stopword language router for a page or dispatch.

    Returns `(primary_profile, secondary_code_switch_profile_or_None, confidence)`.
    """
    if not text or not text.strip():
        return default_profile, None, 0.0

    # 1. Script check first (non-Latin scripts are unambiguous)
    ar_n = len(re.findall(r"[\u0621-\u064A]", text))
    he_n = len(re.findall(r"[\u05D0-\u05EA]", text))
    gr_n = len(re.findall(r"[\u0370-\u03FF\u1F00-\u1FFF]", text))
    sy_n = len(re.findall(r"[\u0710-\u072F]", text))
    la_n = len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿſß]", text))
    non_latin = [("arabic", ar_n), ("hebrew", he_n), ("greek", gr_n), ("syriac", sy_n)]
    best_nl, best_nl_n = max(non_latin, key=lambda x: x[1])
    if best_nl_n > max(12, la_n * 0.8):
        return best_nl, None, round(best_nl_n / max(1, best_nl_n + la_n), 3)

    # 2. Latin-script language discrimination via historical stopword density
    toks = [t.lower().replace("ſ", "s") for t in _TOKEN_SCAN_RE.findall(text) if _WORD_ONLY_RE.match(t)]
    if len(toks) < 6:
        return default_profile, None, 0.5

    cands = candidate_profiles or ["german", "french", "italian", "latin", "english", "dutch"]
    scores: list[tuple[int, str]] = []
    for prof in cands:
        sw = _STOPWORD_SIGNATURES.get(prof)
        if not sw:
            continue
        hits = sum(1 for t in toks if t in sw)
        scores.append((hits, prof))

    if not scores:
        return default_profile, None, 0.5

    scores.sort(reverse=True)
    top_hits, top_prof = scores[0]
    if top_hits < 3:
        return default_profile, None, 0.4

    tot = sum(s for s, _ in scores) or 1
    conf = round(top_hits / tot, 3)
    secondary: str | None = None
    if len(scores) >= 2 and scores[1][0] >= max(4, int(top_hits * 0.35)):
        secondary = scores[1][1]
    return top_prof, secondary, conf


# ---------------------------------------------------------------------------
# Standoff Layer 2 schema & PostCorrector v1.0
# ---------------------------------------------------------------------------


@dataclass
class PostCorrCandidate:
    text: str
    probability: float
    edit_cost: float
    action: str = "sub"  # sub | split | merge | gap | abbrev
    ops: list[str] = field(default_factory=list)
    corpus_freq: int = 0
    in_official_dict: bool = False
    in_doc_self: bool = False
    bigram_bonus: float = 0.0


@dataclass
class PostCorrSpan:
    line_idx: int
    token_start: int
    token_end: int  # exclusive
    original: str
    action: str  # sub | merge | split | gap | abbrev | keep
    tier: str  # auto_high | auto_high_ai_verified | proposed | abstain
    best_text: str
    probability: float
    margin: float
    candidates: list[PostCorrCandidate] = field(default_factory=list)
    reason: str = ""
    page_num: int | None = None
    page_image_path: str = ""
    routed_profile: str = ""
    mean_char_conf: float | None = None
    bbox: list[int] | None = None
    tiebreaker_model: str = ""
    tiebreaker_verdict: str = ""
    tiebreaker_reason: str = ""
    human_verified: bool = False


@dataclass
class PostCorrResult:
    profile: str
    language: str
    model_id: str
    diplomatic_text: str
    layer2_reading_text: str
    spans: list[PostCorrSpan] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    human_verified: bool = False

    def to_jsonl(self, include_abstain: bool = False) -> str:
        lines = []
        for sp in self.spans:
            if not include_abstain and sp.tier == "abstain":
                continue
            row = asdict(sp)
            row["profile"] = sp.routed_profile or self.profile
            row["language"] = self.language
            row["model_id"] = self.model_id
            lines.append(json.dumps(row, ensure_ascii=False))
        return "\n".join(lines)

    def to_tei_choice_lines(self, include_proposed: bool = False) -> str:
        """Export Layer 2 standoff corrections as TEI `<choice>` (`<sic>/<corr>` or `<abbr>/<expan>`)."""
        spans_by_line: dict[int, list[PostCorrSpan]] = defaultdict(list)
        for sp in self.spans:
            if sp.tier in {"auto_high", "auto_high_ai_verified"} or (include_proposed and sp.tier == "proposed"):
                spans_by_line[sp.line_idx].append(sp)

        out_lines: list[str] = []
        for li, raw_line in enumerate(self.diplomatic_text.splitlines()):
            toks = _TOKEN_SCAN_RE.findall(raw_line)
            if li not in spans_by_line:
                out_lines.append(xml_escape(raw_line))
                continue
            sp_map = {sp.token_start: sp for sp in spans_by_line[li]}
            parts: list[str] = []
            idx = 0
            while idx < len(toks):
                sp = sp_map.get(idx)
                if sp is not None:
                    if sp.action == "abbrev":
                        parts.append(
                            f'<choice><abbr>{xml_escape(sp.original)}</abbr>'
                            f'<expan cert="{sp.probability:.2f}" resp="#rediscover_postcorr_v10">'
                            f'{xml_escape(sp.best_text)}</expan></choice>'
                        )
                    else:
                        resp = "#rediscover_postcorr_v10_ai" if sp.tier == "auto_high_ai_verified" else "#rediscover_postcorr_v10"
                        parts.append(
                            f'<choice><sic>{xml_escape(sp.original)}</sic>'
                            f'<corr cert="{sp.probability:.2f}" resp="{resp}" '
                            f'type="{xml_escape(sp.action)}">{xml_escape(sp.best_text)}</corr></choice>'
                        )
                    idx = sp.token_end
                else:
                    parts.append(xml_escape(toks[idx]))
                    idx += 1
            out_lines.append(" ".join(parts))
        return "\n".join(out_lines)

    def rebuild_reading_text(self) -> str:
        """Recompute Layer 2 reading view after Tier-B tie-breaker promotions."""
        spans_by_line: dict[int, list[PostCorrSpan]] = defaultdict(list)
        for sp in self.spans:
            if sp.tier in {"auto_high", "auto_high_ai_verified"} and sp.action != "abbrev":
                spans_by_line[sp.line_idx].append(sp)
        out_lines: list[str] = []
        for li, raw_line in enumerate(self.diplomatic_text.splitlines()):
            if li not in spans_by_line:
                out_lines.append(raw_line)
                continue
            toks = _TOKEN_SCAN_RE.findall(raw_line)
            sp_map = {sp.token_start: sp for sp in spans_by_line[li]}
            out_toks: list[str] = []
            idx = 0
            while idx < len(toks):
                sp = sp_map.get(idx)
                if sp is not None:
                    out_toks.append(sp.best_text)
                    idx = sp.token_end
                else:
                    out_toks.append(toks[idx])
                    idx += 1
            out_lines.append(_rejoin_tokens(out_toks))
        self.layer2_reading_text = "\n".join(out_lines)
        return self.layer2_reading_text

    def confusion_radar(self, limit: int = 20) -> list[dict[str, Any]]:
        counts: Counter[str] = Counter()
        for sp in self.spans:
            if sp.tier in {"auto_high", "auto_high_ai_verified", "proposed"} and sp.candidates:
                for op in sp.candidates[0].ops:
                    counts[op] += 1
        return [{"op": op, "count": cnt} for op, cnt in counts.most_common(limit)]


def _preserve_case(original: str, replacement: str, profile: str) -> str:
    if profile not in {"german", "latin", "european", "french", "italian", "english", "dutch"} or not original or not replacement:
        return replacement
    if original.isupper() and len(original) >= 2:
        return replacement.upper()
    if original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _union_bboxes(bboxes: list[list[int] | None]) -> list[int] | None:
    valid = [b for b in bboxes if b and len(b) == 4]
    if not valid:
        return None
    return [
        min(b[0] for b in valid),
        min(b[1] for b in valid),
        max(b[2] for b in valid),
        max(b[3] for b in valid),
    ]


@dataclass
class PostCorrConfig:
    high_threshold: float = 0.90
    propose_threshold: float = 0.62
    min_high_margin: float = 1.65
    max_high_edit_cost: float = 4.05
    max_propose_edit_cost: float = 4.80
    min_keep_corpus_freq: int = 2
    oov_keep_prior_log: float = -11.4
    proper_noun_keep_bonus: float = 2.4
    high_conf_keep_bonus: float = 1.8
    lex_weight: float = 0.72
    bigram_weight: float = 0.85
    allow_merges: bool = True
    allow_splits: bool = True
    allow_gaps: bool = True
    enable_ortho_shield: bool = True
    enable_compound_shield: bool = True
    enable_abbrev_detection: bool = True
    enable_viterbi_line: bool = True
    require_no_sub_for_split: bool = True
    enable_doc_self_lexicon: bool = True
    min_token_len_for_sub: int = 3


class _DocSelfLexicon(Counter):
    """Counter subclass carrying a SymSpell delete-1 index for O(L) candidate lookup on large codices."""

    del1_index: dict[str, list[str]]


def build_doc_self_lexicon(
    text: str,
    profile: str,
    min_count: int = 2,
) -> Counter[str]:
    counts: Counter[str] = Counter()
    total_toks = 0
    for tok in _TOKEN_SCAN_RE.findall(text or ""):
        if _WORD_ONLY_RE.match(tok) and len(tok) >= 4:
            nt = normalize_surface(tok, profile)
            if nt:
                counts[nt] += 1
                total_toks += 1
    eff_min = max(min_count, min(6, total_toks // 25_000))
    filtered = _DocSelfLexicon({w: c for w, c in counts.items() if c >= eff_min})
    del1: dict[str, list[str]] = defaultdict(list)
    for w in filtered:
        del1[w].append(w)
        if len(w) <= 28:
            for i in range(len(w)):
                del1[w[:i] + w[i + 1 :]].append(w)
    filtered.del1_index = dict(del1)
    return filtered


def _extract_line_char_metadata(
    line_dict: dict[str, Any],
) -> tuple[str, list[float] | None, list[list[int] | None] | None, list[list[tuple[str, float]] | None] | None]:
    """Extract `(text, per_char_confs, per_char_bboxes, per_char_alts)` from an OcrLine dict."""
    text = str(line_dict.get("text", "") or "")
    chars = line_dict.get("chars") or []
    words = line_dict.get("words") or []
    if not text:
        return "", None, None, None

    if chars:
        confs: list[float] = [float(line_dict.get("confidence", 0.85))] * len(text)
        bboxes: list[list[int] | None] = [None] * len(text)
        alts_list: list[list[tuple[str, float]] | None] = [None] * len(text)
        ci = 0
        for ti, ch in enumerate(text):
            if ch.isspace():
                confs[ti] = 0.90
                continue
            found = -1
            for look in range(ci, min(len(chars), ci + 4)):
                if str(chars[look].get("char", chars[look].get("c", ""))) == ch:
                    found = look
                    break
            idx_c = found if found >= 0 else (ci if ci < len(chars) else -1)
            if idx_c >= 0:
                cd = chars[idx_c]
                confs[ti] = float(cd.get("confidence", cd.get("conf", 0.85)))
                bboxes[ti] = cd.get("bbox")
                raw_alts = cd.get("alts")
                if raw_alts:
                    alts_list[ti] = [(str(a[0]), float(a[1])) for a in raw_alts if len(a) >= 2]
                ci = idx_c + 1
        has_any_alt = any(a is not None for a in alts_list)
        return text, confs, bboxes, (alts_list if has_any_alt else None)

    if words:
        confs = [float(line_dict.get("confidence", 0.85))] * len(text)
        bboxes = [None] * len(text)
        pos = 0
        for wd in words:
            wt = str(wd.get("text", "") or "")
            if not wt:
                continue
            idx = text.find(wt, pos)
            if idx >= 0:
                wc = float(wd.get("confidence", 0.85))
                wb = wd.get("bbox")
                for k in range(idx, idx + len(wt)):
                    confs[k] = wc
                    bboxes[k] = wb
                pos = idx + len(wt)
        return text, confs, bboxes, None

    return text, None, None, None


class PostCorrector:
    """Semi-deterministic Layer 2 post-OCR error scanner & proposal engine (v1.0)."""

    def __init__(
        self,
        lexicon: HistoricalLexicon,
        confusion: ConfusionModel,
        config: PostCorrConfig | None = None,
        secondary_lexicon: HistoricalLexicon | None = None,
    ) -> None:
        self.lex = lexicon
        self.cm = confusion
        self.cfg = config or PostCorrConfig()
        self.profile = lexicon.profile
        self.secondary_lex = secondary_lexicon

    def _is_protected_token(self, raw_tok: str) -> bool:
        if not raw_tok:
            return True
        if _NUMERIC_OR_ROMAN_RE.match(raw_tok):
            return True
        if self.profile == "latin" and _MUFI_OR_ABBREV_RE.search(raw_tok):
            return True
        return False

    def _detect_known_abbrev(self, raw_tok: str, nt: str, char_confs: list[float] | None) -> tuple[str, str] | None:
        """Detect authentic medieval/early-modern scribal abbreviations (`action='abbrev'`)."""
        if not self.cfg.enable_abbrev_detection:
            return None
        tbl = _KNOWN_ABBREVIATIONS.get(self.profile)
        if tbl and nt in tbl:
            return _preserve_case(raw_tok, tbl[nt], self.profile), f"abbrev:{nt}->{tbl[nt]}"
        # Latin nasal macron suspension pattern (high-confidence vowel ending missing final m/n)
        if self.profile == "latin" and len(nt) >= 4 and nt[-1] in "aeiuo":
            mean_c = (sum(char_confs) / len(char_confs)) if char_confs else 0.90
            if mean_c >= 0.85:
                for nasal in ("m", "n"):
                    exp = nt + nasal
                    if self.lex.freq(exp) >= 30:
                        return _preserve_case(raw_tok, exp, self.profile), f"nasal_macron:+{nasal}"
        return None

    def _score_unified_pool(
        self,
        pool: list[tuple[float, PostCorrCandidate]],
        keep_log_score: float,
    ) -> tuple[list[PostCorrCandidate], float, float]:
        if not pool:
            return [], 0.0, 0.0
        pool.sort(key=lambda x: x[0], reverse=True)
        top = pool[:5]
        max_log = max(keep_log_score, top[0][0])
        exp_keep = math.exp(keep_log_score - max_log)
        exps = [math.exp(sc - max_log) for sc, _ in top]
        z = exp_keep + sum(exps)

        out: list[PostCorrCandidate] = []
        for (_, cand), ex in zip(top, exps):
            cand.probability = round(ex / z, 4)
            out.append(cand)

        best_log = top[0][0]
        second_log = max(keep_log_score, top[1][0] if len(top) > 1 else keep_log_score)
        return out, out[0].probability, best_log - second_log

    def _evaluate_merge(
        self,
        raw_a: str,
        raw_b: str,
        prev_norm: str,
        next_norm: str,
        doc_self: Counter[str] | None,
    ) -> tuple[list[PostCorrCandidate], float, float] | None:
        if not (_WORD_ONLY_RE.match(raw_a) and _WORD_ONLY_RE.match(raw_b)):
            return None
        na = normalize_surface(raw_a, self.profile)
        nb = normalize_surface(raw_b, self.profile)
        if not na or not nb:
            return None
        joined = na + nb
        if len(joined) < 3 or len(joined) > 24:
            return None

        a_ok = self.lex.is_attested(na, min_corpus_freq=5)
        b_ok = self.lex.is_attested(nb, min_corpus_freq=5)
        bound = _BOUND_PREFIXES.get(self.profile, set())
        if a_ok and b_ok and na not in bound:
            return None

        sp_cost = self.cm.space_split_cost()
        pool: list[tuple[float, PostCorrCandidate]] = []

        if self.lex.is_attested(joined, min_corpus_freq=3) or (doc_self and doc_self.get(joined, 0) >= 2):
            lp = self.lex.log_unigram_prior(joined, doc_self=doc_self)
            bg = self.lex.log_bigram_bonus(prev_norm, joined, next_norm)
            tot = -sp_cost + self.cfg.lex_weight * lp + self.cfg.bigram_weight * bg + 0.6
            pool.append(
                (
                    tot,
                    PostCorrCandidate(
                        text=_preserve_case(raw_a, joined, self.profile),
                        probability=0.0,
                        edit_cost=round(sp_cost, 3),
                        action="merge",
                        ops=["merge_space"],
                        corpus_freq=self.lex.freq(joined),
                        in_official_dict=joined in self.lex.dict_forms,
                        in_doc_self=bool(doc_self and doc_self.get(joined, 0) >= 2),
                        bigram_bonus=round(bg, 3),
                    ),
                )
            )
        else:
            for cand in self.lex.generate_candidates(joined, doc_self=doc_self, confusion=self.cm, max_candidates=30):
                if not self.lex.is_attested(cand, min_corpus_freq=4):
                    continue
                ec, ops = self.cm.weighted_edit_cost(cand, joined, max_cost=2.3)
                if ec <= 2.3:
                    lp = self.lex.log_unigram_prior(cand, doc_self=doc_self)
                    bg = self.lex.log_bigram_bonus(prev_norm, cand, next_norm)
                    tot = -(sp_cost + ec) + self.cfg.lex_weight * lp + self.cfg.bigram_weight * bg
                    pool.append(
                        (
                            tot,
                            PostCorrCandidate(
                                text=_preserve_case(raw_a, cand, self.profile),
                                probability=0.0,
                                edit_cost=round(sp_cost + ec, 3),
                                action="merge",
                                ops=["merge_space"] + ops,
                                corpus_freq=self.lex.freq(cand),
                                in_official_dict=cand in self.lex.dict_forms,
                                in_doc_self=bool(doc_self and doc_self.get(cand, 0) >= 2),
                                bigram_bonus=round(bg, 3),
                            ),
                        )
                    )

        if not pool:
            return None

        lp_sep = (
            self.cfg.lex_weight
            * (self.lex.log_unigram_prior(na, doc_self) + self.lex.log_unigram_prior(nb, doc_self))
            + self.cfg.bigram_weight * self.lex.log_bigram_bonus(na, nb, "")
        )
        keep_log = max(self.cfg.oov_keep_prior_log, lp_sep * 0.62)
        return self._score_unified_pool(pool, keep_log)

    def _evaluate_gap(
        self,
        raw_tok: str,
        prev_norm: str,
        next_norm: str,
        doc_self: Counter[str] | None,
    ) -> tuple[list[PostCorrCandidate], float, float] | None:
        cands_raw = self.lex.generate_gap_candidates(raw_tok, doc_self=doc_self)
        if not cands_raw:
            return None
        pool: list[tuple[float, PostCorrCandidate]] = []
        raw_prefix = raw_tok.replace("[?]", "")
        for c in cands_raw[:40]:
            lp = self.lex.log_unigram_prior(c, doc_self=doc_self)
            bg = self.lex.log_bigram_bonus(prev_norm, c, next_norm)
            tot = -1.8 + self.cfg.lex_weight * lp + self.cfg.bigram_weight * bg
            pool.append(
                (
                    tot,
                    PostCorrCandidate(
                        text=_preserve_case(raw_prefix, c, self.profile),
                        probability=0.0,
                        edit_cost=1.8,
                        action="gap",
                        ops=[f"fill_gap:{raw_tok}->{c}"],
                        corpus_freq=self.lex.freq(c),
                        in_official_dict=c in self.lex.dict_forms,
                        in_doc_self=bool(doc_self and doc_self.get(c, 0) >= 2),
                        bigram_bonus=round(bg, 3),
                    ),
                )
            )
        keep_log = self.cfg.oov_keep_prior_log - 1.5
        return self._score_unified_pool(pool, keep_log)

    def _evaluate_single_token_unified(
        self,
        raw_tok: str,
        token_idx_in_line: int,
        prev_norm: str,
        next_norm: str,
        doc_self: Counter[str] | None,
        char_confs: list[float] | None = None,
        char_alts: list[list[tuple[str, float]] | None] | None = None,
    ) -> tuple[list[PostCorrCandidate], float, float, str] | None:
        if not _WORD_ONLY_RE.match(raw_tok) or self._is_protected_token(raw_tok):
            return None
        nt = normalize_surface(raw_tok, self.profile)
        if len(nt) < self.cfg.min_token_len_for_sub:
            return None

        # 1. Known-word guard (primary + optional bilingual code-switch lexicon!)
        if self.lex.is_attested(nt, min_corpus_freq=self.cfg.min_keep_corpus_freq):
            return None
        if self.secondary_lex is not None:
            nt_sec = normalize_surface(raw_tok, self.secondary_lex.profile)
            if self.secondary_lex.is_attested(nt_sec, min_corpus_freq=3):
                return None

        # 2. Historical orthography variant shield
        if self.cfg.enable_ortho_shield and self.lex.is_valid_orthographic_variant(nt):
            return None

        # 3. Compound-word & morphological shield (valid German compounds & Semitic proclitics)
        if self.cfg.enable_compound_shield and self.lex.is_valid_compound_or_morph(nt):
            return None

        # 4. Document-internal recurring clean word guard
        if doc_self and doc_self.get(nt, 0) >= 3:
            return None

        # 5. Abbreviation detection (kept strictly separate from OCR errors as `action="abbrev"`!)
        abbr = self._detect_known_abbrev(raw_tok, nt, char_confs)
        if abbr is not None:
            exp_surf, op_tag = abbr
            exp_norm = normalize_surface(exp_surf, self.profile)
            cand = PostCorrCandidate(
                text=exp_surf,
                probability=0.82,
                edit_cost=1.2,
                action="abbrev",
                ops=[op_tag],
                corpus_freq=self.lex.freq(exp_norm),
                in_official_dict=exp_norm in self.lex.dict_forms,
                bigram_bonus=round(self.lex.log_bigram_bonus(prev_norm, exp_norm, next_norm), 3),
            )
            return [cand], 0.82, 1.4, f"action=abbrev {op_tag}"

        pool: list[tuple[float, PostCorrCandidate]] = []

        # --- Candidate family A: Weighted-edit single-token substitutions ---
        raw_cands = self.lex.generate_candidates(nt, doc_self=doc_self, confusion=self.cm, max_candidates=95)
        for cand in raw_cands:
            if len(nt) <= 3 and len(cand) < len(nt):
                continue
            if not (self.lex.is_attested(cand, min_corpus_freq=3) or (doc_self and doc_self.get(cand, 0) >= 2)):
                continue
            ec, ops = self.cm.weighted_edit_cost(
                cand,
                nt,
                char_confs=char_confs,
                char_alts=char_alts,
                max_cost=self.cfg.max_propose_edit_cost,
            )
            if ec <= self.cfg.max_propose_edit_cost and ops:
                lp = self.lex.log_unigram_prior(cand, doc_self=doc_self)
                bg = self.lex.log_bigram_bonus(prev_norm, cand, next_norm)
                tot = -ec + self.cfg.lex_weight * lp + self.cfg.bigram_weight * bg
                pool.append(
                    (
                        tot,
                        PostCorrCandidate(
                            text=_preserve_case(raw_tok, cand, self.profile),
                            probability=0.0,
                            edit_cost=round(ec, 3),
                            action="sub",
                            ops=ops,
                            corpus_freq=self.lex.freq(cand),
                            in_official_dict=cand in self.lex.dict_forms,
                            in_doc_self=bool(doc_self and doc_self.get(cand, 0) >= 2),
                            bigram_bonus=round(bg, 3),
                        ),
                    )
                )

        # --- Candidate family B: Glued OOV splits ---
        allow_split_here = self.cfg.allow_splits and (not self.cfg.require_no_sub_for_split or not pool)
        if allow_split_here and 5 <= len(nt) <= 24 and not self.lex.is_attested(nt, min_corpus_freq=1):
            short_ok = _VALID_SHORT_SPLITS.get(self.profile, _VALID_SHORT_SPLITS["european"])
            sp_cost = self.cm.space_merge_cost()
            for cut in range(2, len(nt) - 1):
                left, right = nt[:cut], nt[cut:]
                if len(left) == 2 and left not in short_ok:
                    continue
                if len(right) == 2 and right not in short_ok:
                    continue
                lf = self.lex.freq(left)
                rf = self.lex.freq(right)
                if lf >= 15 and rf >= 15:
                    bg_in = self.lex.log_bigram_bonus(left, right, "")
                    lp_l = self.lex.log_unigram_prior(left, doc_self)
                    lp_r = self.lex.log_unigram_prior(right, doc_self)
                    bg_ext = self.lex.log_bigram_bonus(prev_norm, left, "") + self.lex.log_bigram_bonus(
                        "", right, next_norm
                    )
                    tot = (
                        -sp_cost
                        + self.cfg.lex_weight * min(lp_l, lp_r)
                        + self.cfg.bigram_weight * bg_ext
                        + 0.45 * bg_in
                        + 0.30 * (0.5 * (lp_l + lp_r))
                        - 0.35
                    )
                    surf_l, surf_r = _split_surface_at_norm_cut(raw_tok, cut, self.profile)
                    surf_pair = f"{surf_l} {surf_r}".strip()
                    pool.append(
                        (
                            tot,
                            PostCorrCandidate(
                                text=surf_pair,
                                probability=0.0,
                                edit_cost=round(sp_cost, 3),
                                action="split",
                                ops=[f"split@{cut}"],
                                corpus_freq=min(lf, rf),
                                bigram_bonus=round(bg_ext + bg_in, 3),
                            ),
                        )
                    )

        if not pool:
            return None

        keep_log = self.cfg.oov_keep_prior_log
        if self.profile in {"latin", "european", "french", "italian", "english", "dutch"} and token_idx_in_line > 0 and raw_tok[0].isupper():
            keep_log += self.cfg.proper_noun_keep_bonus
        elif self.profile == "german" and token_idx_in_line > 0 and raw_tok[0].isupper():
            keep_log += 0.65

        if char_confs:
            mean_c = sum(char_confs) / max(1, len(char_confs))
            if mean_c >= 0.93:
                keep_log += self.cfg.high_conf_keep_bonus

        cands, prob, margin = self._score_unified_pool(pool, keep_log)
        if not cands:
            return None
        top = cands[0]
        reason = f"action={top.action} ops={','.join(top.ops)} cost={top.edit_cost} freq={top.corpus_freq}"
        return cands, prob, margin, reason

    def _apply_line_viterbi_refinement(
        self,
        line_spans: list[PostCorrSpan],
        norm_toks: list[str],
    ) -> None:
        """Jointly refine adjacent proposed/abstain spans on a line using pairwise bigrams.

        When two adjacent tokens `(i, i+1)` BOTH had candidates, checks whether pairing
        `(cand_a, cand_b)` creates a strong attested corpus bigram — boosting both spans
        cleanly without breaking Tier-A safety margins.
        """
        if not self.cfg.enable_viterbi_line or len(line_spans) < 2:
            return
        by_pos = {sp.token_start: sp for sp in line_spans if sp.token_end == sp.token_start + 1 and sp.candidates}
        for pos, sp_l in list(by_pos.items()):
            sp_r = by_pos.get(pos + 1)
            if sp_r is None:
                continue
            best_pair: tuple[float, int, int] | None = None
            for il, cl in enumerate(sp_l.candidates[:3]):
                nl = normalize_surface(cl.text.split()[-1], self.profile)
                for ir, cr in enumerate(sp_r.candidates[:3]):
                    nr = normalize_surface(cr.text.split()[0], self.profile)
                    bg_cnt = self.lex.bigrams.get((nl, nr), 0)
                    if bg_cnt >= 3:
                        score = math.log(max(cl.probability, 1e-4)) + math.log(max(cr.probability, 1e-4)) + 0.55 * math.log1p(bg_cnt)
                        if best_pair is None or score > best_pair[0]:
                            best_pair = (score, il, ir)
            if best_pair is not None:
                _, il, ir = best_pair
                bg_cnt = self.lex.bigrams.get(
                    (
                        normalize_surface(sp_l.candidates[il].text.split()[-1], self.profile),
                        normalize_surface(sp_r.candidates[ir].text.split()[0], self.profile),
                    ),
                    0,
                )
                boost = min(0.14, 0.03 * math.log1p(bg_cnt))
                for sp_cur, idx_c in ((sp_l, il), (sp_r, ir)):
                    if idx_c != 0:
                        chosen = sp_cur.candidates.pop(idx_c)
                        sp_cur.candidates.insert(0, chosen)
                        sp_cur.best_text = chosen.text
                    sp_cur.probability = round(min(0.9999, max(sp_cur.probability, sp_cur.probability + boost)), 4)
                    sp_cur.margin = round(sp_cur.margin + boost * 4.5, 3)
                    sp_cur.candidates[0].probability = sp_cur.probability
                    sp_cur.reason = (sp_cur.reason + f" +viterbi_bi({bg_cnt})").strip()
                    if sp_cur.action != "abbrev":
                        sp_cur.tier = self._classify_tier(
                            sp_cur.probability,
                            sp_cur.margin,
                            sp_cur.candidates[0].edit_cost,
                            cand=sp_cur.candidates[0],
                        )

    def scan_text(
        self,
        text: str,
        line_char_confs: list[list[float] | None] | None = None,
        line_char_bboxes: list[list[list[int] | None] | None] | None = None,
        line_char_alts: list[list[list[tuple[str, float]] | None] | None] | None = None,
        line_page_nums: list[int | None] | None = None,
        line_image_paths: list[str] | None = None,
        doc_self_text: str | None = None,
        doc_self_lexicon: Any = None,
    ) -> PostCorrResult:
        """Scan a diplomatic transcription and produce standoff Layer 2 proposals."""
        if doc_self_lexicon is not None:
            doc_self = doc_self_lexicon
        else:
            doc_self = (
                build_doc_self_lexicon(doc_self_text if doc_self_text is not None else text, self.profile)
                if self.cfg.enable_doc_self_lexicon
                else None
            )
        spans: list[PostCorrSpan] = []
        counts: Counter[str] = Counter()

        for li, raw_line in enumerate(text.splitlines()):
            toks = _TOKEN_SCAN_RE.findall(raw_line)
            if not toks:
                continue

            pnum = line_page_nums[li] if (line_page_nums and li < len(line_page_nums)) else None
            pimg = line_image_paths[li] if (line_image_paths and li < len(line_image_paths)) else ""
            tok_confs: list[list[float] | None] = [None] * len(toks)
            tok_bboxes: list[list[int] | None] = [None] * len(toks)
            tok_alts: list[list[list[tuple[str, float]] | None] | None] = [None] * len(toks)

            lconfs = line_char_confs[li] if (line_char_confs and li < len(line_char_confs)) else None
            lbboxes = line_char_bboxes[li] if (line_char_bboxes and li < len(line_char_bboxes)) else None
            lalts = line_char_alts[li] if (line_char_alts and li < len(line_char_alts)) else None
            if lconfs and len(lconfs) == len(raw_line):
                pos = 0
                for ti, tk in enumerate(toks):
                    idx = raw_line.find(tk, pos)
                    if idx >= 0:
                        tok_confs[ti] = lconfs[idx : idx + len(tk)]
                        if lbboxes and len(lbboxes) == len(raw_line):
                            tok_bboxes[ti] = _union_bboxes(lbboxes[idx : idx + len(tk)])
                        if lalts and len(lalts) == len(raw_line):
                            tok_alts[ti] = lalts[idx : idx + len(tk)]
                        pos = idx + len(tk)

            norm_toks = [normalize_surface(t, self.profile) if _WORD_ONLY_RE.match(t) else "" for t in toks]
            line_spans: list[PostCorrSpan] = []
            i = 0
            while i < len(toks):
                raw_t = toks[i]
                prev_n = norm_toks[i - 1] if i > 0 else ""
                next_n = norm_toks[i + 1] if i + 1 < len(toks) else ""
                counts["total_tokens"] += 1

                # 1. Gap / lacuna token (`[?]`)
                if self.cfg.allow_gaps and _LACUNA_TOKEN_RE.search(raw_t):
                    res = self._evaluate_gap(raw_t, prev_n, next_n, doc_self)
                    if res:
                        cands, prob, margin = res
                        tier = self._classify_tier(prob, margin, cands[0].edit_cost, cand=cands[0])
                        mc = round(sum(tok_confs[i]) / len(tok_confs[i]), 3) if tok_confs[i] else None
                        line_spans.append(
                            PostCorrSpan(
                                line_idx=li,
                                token_start=i,
                                token_end=i + 1,
                                original=raw_t,
                                action="gap",
                                tier=tier,
                                best_text=cands[0].text,
                                probability=prob,
                                margin=round(margin, 3),
                                candidates=cands,
                                reason="lacuna_gap_match",
                                page_num=pnum,
                                page_image_path=pimg,
                                routed_profile=self.profile,
                                mean_char_conf=mc,
                                bbox=tok_bboxes[i],
                            )
                        )
                        i += 1
                        continue

                # 2. Fragmentation merge (`tok[i] + tok[i+1]`)
                if self.cfg.allow_merges and i + 1 < len(toks):
                    next2_n = norm_toks[i + 2] if i + 2 < len(toks) else ""
                    mres = self._evaluate_merge(raw_t, toks[i + 1], prev_n, next2_n, doc_self)
                    if mres:
                        cands, prob, margin = mres
                        tier = self._classify_tier(prob, margin, cands[0].edit_cost, cand=cands[0])
                        if tier in {"auto_high", "proposed"}:
                            both_c = (tok_confs[i] or []) + (tok_confs[i + 1] or [])
                            mc = round(sum(both_c) / len(both_c), 3) if both_c else None
                            line_spans.append(
                                PostCorrSpan(
                                    line_idx=li,
                                    token_start=i,
                                    token_end=i + 2,
                                    original=f"{raw_t} {toks[i + 1]}",
                                    action="merge",
                                    tier=tier,
                                    best_text=cands[0].text,
                                    probability=prob,
                                    margin=round(margin, 3),
                                    candidates=cands,
                                    reason="fragment_merge",
                                    page_num=pnum,
                                    page_image_path=pimg,
                                    routed_profile=self.profile,
                                    mean_char_conf=mc,
                                    bbox=_union_bboxes([tok_bboxes[i], tok_bboxes[i + 1]]),
                                )
                            )
                            i += 2
                            continue

                # 3. Single-token sub / split / abbrev
                ures = self._evaluate_single_token_unified(
                    raw_t,
                    i,
                    prev_n,
                    next_n,
                    doc_self,
                    char_confs=tok_confs[i],
                    char_alts=tok_alts[i],
                )
                if ures:
                    cands, prob, margin, reason = ures
                    top = cands[0]
                    tier = (
                        "proposed"
                        if top.action == "abbrev"
                        else self._classify_tier(prob, margin, top.edit_cost, cand=top)
                    )
                    if tier in {"auto_high", "proposed"}:
                        mc = round(sum(tok_confs[i]) / len(tok_confs[i]), 3) if tok_confs[i] else None
                        line_spans.append(
                            PostCorrSpan(
                                line_idx=li,
                                token_start=i,
                                token_end=i + 1,
                                original=raw_t,
                                action=top.action,
                                tier=tier,
                                best_text=top.text,
                                probability=prob,
                                margin=round(margin, 3),
                                candidates=cands,
                                reason=reason,
                                page_num=pnum,
                                page_image_path=pimg,
                                routed_profile=self.profile,
                                mean_char_conf=mc,
                                bbox=tok_bboxes[i],
                            )
                        )
                        i += 1
                        continue

                i += 1

            # Optional line-level Viterbi refinement for adjacent corrupted spans
            self._apply_line_viterbi_refinement(line_spans, norm_toks)
            for sp in line_spans:
                counts[f"tier_{sp.tier}"] += 1
                counts[f"action_{sp.action}"] += 1
                spans.append(sp)

        res = PostCorrResult(
            profile=self.profile,
            language=self.cm.language,
            model_id=self.cm.model_id,
            diplomatic_text=text,
            layer2_reading_text=text,
            spans=spans,
            stats=dict(counts),
            human_verified=False,
        )
        res.rebuild_reading_text()
        return res

    def scan_ocr_json(
        self,
        ocr_json_path: Path,
        max_pages: int | None = None,
    ) -> PostCorrResult:
        """Scan a Rediscover `.ocr.json` file using live `OcrChar.confidence`, `alts`, & `bbox`."""
        data = json.loads(ocr_json_path.read_text(encoding="utf-8"))
        pages = data.get("pages", [])
        if max_pages is not None:
            pages = pages[:max_pages]

        all_lines: list[str] = []
        all_confs: list[list[float] | None] = []
        all_bboxes: list[list[list[int] | None] | None] = []
        all_alts: list[list[list[tuple[str, float]] | None] | None] = []
        all_pnums: list[int | None] = []
        all_imgs: list[str] = []
        high_conf_self: list[str] = []

        for pg in pages:
            pnum = int(pg.get("page_num", 0))
            pimg = str(pg.get("image_path", "") or "")
            pg_lines = pg.get("lines") or []
            if pg_lines:
                for ld in pg_lines:
                    txt, confs, bboxes, alts = _extract_line_char_metadata(ld)
                    if not txt.strip():
                        continue
                    all_lines.append(txt)
                    all_confs.append(confs)
                    all_bboxes.append(bboxes)
                    all_alts.append(alts)
                    all_pnums.append(pnum)
                    all_imgs.append(pimg)
                    if float(ld.get("confidence", 0.85)) >= 0.78:
                        high_conf_self.append(txt)
            else:
                for raw_ln in str(pg.get("text", "") or "").splitlines():
                    if raw_ln.strip():
                        all_lines.append(raw_ln)
                        all_confs.append(None)
                        all_bboxes.append(None)
                        all_alts.append(None)
                        all_pnums.append(pnum)
                        all_imgs.append(pimg)
                        if float(pg.get("confidence", 0.85)) >= 0.78:
                            high_conf_self.append(raw_ln)

        full_text = "\n".join(all_lines)
        res = self.scan_text(
            full_text,
            line_char_confs=all_confs,
            line_char_bboxes=all_bboxes,
            line_char_alts=all_alts,
            line_page_nums=all_pnums,
            line_image_paths=all_imgs,
            doc_self_text="\n".join(high_conf_self) if high_conf_self else full_text,
        )
        res.stats["pages_scanned"] = len(pages)
        res.stats["lines_scanned"] = len(all_lines)
        res.stats["lines_with_char_conf"] = sum(1 for c in all_confs if c is not None)
        res.stats["lines_with_char_alts"] = sum(1 for a in all_alts if a is not None)
        return res

    def scan_pages_jsonl(
        self,
        jsonl_path: Path,
        max_pages: int | None = None,
    ) -> PostCorrResult:
        """Scan an archival campaign `pages_ocr.jsonl` file."""
        all_lines: list[str] = []
        all_confs: list[list[float] | None] = []
        all_bboxes: list[list[list[int] | None] | None] = []
        all_alts: list[list[list[tuple[str, float]] | None] | None] = []
        all_pnums: list[int | None] = []
        all_imgs: list[str] = []
        high_conf_self: list[str] = []
        pages_seen = 0

        with jsonl_path.open(encoding="utf-8") as fh:
            for raw_row in fh:
                if not raw_row.strip():
                    continue
                pg = json.loads(raw_row)
                if pg.get("is_blank"):
                    continue
                pages_seen += 1
                if max_pages is not None and pages_seen > max_pages:
                    break
                pnum = int(pg.get("page_1based", pg.get("canvas_index", pg.get("page_num", pages_seen))))
                pimg = str(pg.get("local_path", pg.get("image_path", "")) or "")
                pg_lines = pg.get("lines") or []
                if pg_lines and isinstance(pg_lines[0], dict):
                    for ld in pg_lines:
                        txt, confs, bboxes, alts = _extract_line_char_metadata(ld)
                        if txt.strip():
                            all_lines.append(txt)
                            all_confs.append(confs)
                            all_bboxes.append(bboxes)
                            all_alts.append(alts)
                            all_pnums.append(pnum)
                            all_imgs.append(pimg)
                            if float(ld.get("confidence", pg.get("confidence", 0.8))) >= 0.78:
                                high_conf_self.append(txt)
                else:
                    for raw_ln in str(pg.get("text", "") or "").splitlines():
                        if raw_ln.strip():
                            all_lines.append(raw_ln)
                            all_confs.append(None)
                            all_bboxes.append(None)
                            all_alts.append(None)
                            all_pnums.append(pnum)
                            all_imgs.append(pimg)
                            if float(pg.get("confidence", 0.8)) >= 0.78:
                                high_conf_self.append(raw_ln)

        full_text = "\n".join(all_lines)
        res = self.scan_text(
            full_text,
            line_char_confs=all_confs,
            line_char_bboxes=all_bboxes,
            line_char_alts=all_alts,
            line_page_nums=all_pnums,
            line_image_paths=all_imgs,
            doc_self_text="\n".join(high_conf_self) if high_conf_self else full_text,
        )
        res.stats["pages_scanned"] = pages_seen
        res.stats["lines_scanned"] = len(all_lines)
        res.stats["lines_with_char_conf"] = sum(1 for c in all_confs if c is not None)
        return res

    def _classify_tier(
        self,
        prob: float,
        margin: float,
        edit_cost: float,
        cand: PostCorrCandidate | None = None,
    ) -> str:
        # Guardrail: a `doc_self`-only candidate absent from both the non-OCR historical
        # lexicon and read-only official dictionaries may be proposed (Tier B) for review,
        # but must NEVER auto-patch into Tier A (prevents recurring OCR stubs from echoing).
        doc_self_only = (
            cand is not None
            and cand.action in {"sub", "merge"}
            and cand.corpus_freq < 3
            and not cand.in_official_dict
        )
        if (
            not doc_self_only
            and prob >= self.cfg.high_threshold
            and margin >= self.cfg.min_high_margin
            and edit_cost <= self.cfg.max_high_edit_cost
        ):
            return "auto_high"
        if prob >= self.cfg.propose_threshold and edit_cost <= self.cfg.max_propose_edit_cost:
            return "proposed"
        return "abstain"


# ---------------------------------------------------------------------------
# Per-page multilingual router (handles codices like Fuggerzeitungen / Bullinger!)
# ---------------------------------------------------------------------------


class MultiLanguagePostCorrector:
    """Automatically detects each page's primary (+ code-switch) language & routes cleanly."""

    def __init__(
        self,
        candidate_profiles: list[str] | None = None,
        default_profile: str = "german",
        confusion_by_profile: dict[str, ConfusionModel] | None = None,
        config: PostCorrConfig | None = None,
        data_root: Path | None = None,
    ) -> None:
        self.candidates = candidate_profiles or ["german", "french", "italian", "latin", "english", "dutch"]
        self.default_profile = canonical_profile(default_profile)
        self.confusion_by_profile = dict(confusion_by_profile or {})
        self.cfg = config or PostCorrConfig()
        self.data_root = data_root or Path("data")
        self._lex_cache: dict[str, HistoricalLexicon] = {}

    def _get_lex(self, prof: str) -> HistoricalLexicon:
        if prof not in self._lex_cache:
            self._lex_cache[prof] = HistoricalLexicon.for_profile(prof, data_root=self.data_root)
        return self._lex_cache[prof]

    def _get_cm(self, prof: str) -> ConfusionModel:
        if prof not in self.confusion_by_profile:
            self.confusion_by_profile[prof] = ConfusionModel.with_priors(prof)
        return self.confusion_by_profile[prof]

    def scan_pages_jsonl(
        self,
        jsonl_path: Path,
        max_pages: int | None = None,
    ) -> PostCorrResult:
        """Scan multilingual `pages_ocr.jsonl`, routing each page to its detected language."""
        raw_pages: list[dict[str, Any]] = []
        with jsonl_path.open(encoding="utf-8") as fh:
            for row in fh:
                if not row.strip():
                    continue
                pg = json.loads(row)
                if pg.get("is_blank"):
                    continue
                raw_pages.append(pg)
                if max_pages is not None and len(raw_pages) >= max_pages:
                    break

        # First pass: detect per-page profile and build per-language volume self-lexicon text!
        page_routes: list[tuple[str, str | None, float]] = []
        self_text_by_prof: dict[str, list[str]] = defaultdict(list)
        for pg in raw_pages:
            txt = str(pg.get("text", "") or "")
            if not txt and pg.get("lines"):
                txt = "\n".join(str(ln.get("text", "")) for ln in pg["lines"] if isinstance(ln, dict))
            prof, sec, conf = detect_page_profile(txt, self.candidates, default_profile=self.default_profile)
            page_routes.append((prof, sec, conf))
            if float(pg.get("confidence", 0.8)) >= 0.78:
                self_text_by_prof[prof].append(txt)

        # Precompute each profile's volume self-lexicon ONCE (eliminates O(N^2) per-page re-tokenization!)
        doc_self_by_prof: dict[str, Any] = {}
        if self.cfg.enable_doc_self_lexicon:
            for prof_k, chunks in self_text_by_prof.items():
                doc_self_by_prof[prof_k] = build_doc_self_lexicon("\n".join(chunks), prof_k)
        pc_cache: dict[tuple[str, str | None], PostCorrector] = {}

        all_lines: list[str] = []
        all_spans: list[PostCorrSpan] = []
        stats: Counter[str] = Counter()
        route_dist: Counter[str] = Counter()

        for pg, (prof, sec, _rconf) in zip(raw_pages, page_routes):
            route_dist[prof] += 1
            pnum = int(pg.get("page_1based", pg.get("canvas_index", pg.get("canvas_idx", pg.get("page_num", 0)))))
            pimg = str(pg.get("local_path", pg.get("image_path", "")) or "")
            pg_lines = pg.get("lines") or []
            p_lines: list[str] = []
            p_confs: list[list[float] | None] = []
            p_bboxes: list[list[list[int] | None] | None] = []
            p_alts: list[list[list[tuple[str, float]] | None] | None] = []
            if pg_lines and isinstance(pg_lines[0], dict):
                for ld in pg_lines:
                    t, c, b, a = _extract_line_char_metadata(ld)
                    if t.strip():
                        p_lines.append(t)
                        p_confs.append(c)
                        p_bboxes.append(b)
                        p_alts.append(a)
            else:
                for raw_ln in str(pg.get("text", "") or "").splitlines():
                    if raw_ln.strip():
                        p_lines.append(raw_ln)
                        p_confs.append(None)
                        p_bboxes.append(None)
                        p_alts.append(None)
            if not p_lines:
                continue

            line_offset = len(all_lines)
            all_lines.extend(p_lines)

            pc_key = (prof, sec)
            pc = pc_cache.get(pc_key)
            if pc is None:
                lex = self._get_lex(prof)
                sec_lex = self._get_lex(sec) if sec else None
                cm = self._get_cm(prof)
                pc = PostCorrector(lex, cm, self.cfg, secondary_lexicon=sec_lex)
                pc_cache[pc_key] = pc
            pres = pc.scan_text(
                "\n".join(p_lines),
                line_char_confs=p_confs,
                line_char_bboxes=p_bboxes,
                line_char_alts=p_alts,
                line_page_nums=[pnum] * len(p_lines),
                line_image_paths=[pimg] * len(p_lines),
                doc_self_lexicon=doc_self_by_prof.get(prof),
            )
            for k, v in pres.stats.items():
                if isinstance(v, (int, float)):
                    stats[k] += v
            for sp in pres.spans:
                sp.line_idx += line_offset
                sp.routed_profile = prof
                all_spans.append(sp)

        full_text = "\n".join(all_lines)
        out_stats: dict[str, Any] = dict(stats)
        out_stats["pages_scanned"] = len(raw_pages)
        out_stats["lines_scanned"] = len(all_lines)
        out_stats["language_routes"] = dict(route_dist)

        res = PostCorrResult(
            profile="multilingual",
            language=", ".join(f"{k}:{v}" for k, v in route_dist.most_common()),
            model_id="multilingual_routed",
            diplomatic_text=full_text,
            layer2_reading_text=full_text,
            spans=all_spans,
            stats=out_stats,
            human_verified=False,
        )
        res.rebuild_reading_text()
        return res


def _rejoin_tokens(toks: list[str]) -> str:
    out: list[str] = []
    no_space_before = set(".,;:!?)]}»›")
    no_space_after = set("([{«‹")
    for tk in toks:
        if not out:
            out.append(tk)
        elif tk in no_space_before or out[-1] in no_space_after:
            out[-1] = out[-1] + tk
        else:
            out.append(tk)
    return " ".join(out)
