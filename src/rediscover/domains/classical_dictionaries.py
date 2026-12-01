"""Official Classical Dictionaries for Ancient Greek (Perseus LSJ + Wiktionary) & Latin (Lewis & Short + Wiktionary).

Mirrors `OfficialDictionaryIndex` from `arabic_premodern` so `store.sync_dictionary_statuses()` works identically
across Arabic, Ancient Greek, and Classical/Medieval Latin:
  - 'in_classical_dict': exact headword or inflected form attested in LSJ / Lewis & Short / Wiktionary
  - 'unrecorded_variant': exact spelling absent, but Greek iotacism or Medieval Latin phonetic key matches a known headword
  - 'unattested': neither exact spelling nor phonetic key appears in any loaded official dictionary!

Also harvests concise English glosses directly from Wiktionary & Perseus so Greek and Latin clusters
get instant readable English meanings in the Explorer sidebar even before invoking Lemonade.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any

import httpx

from rediscover.domains.greek_ancient.normalizer import normalize_greek, to_greek_phonetic_key
from rediscover.domains.latin_medieval.normalizer import normalize_latin, to_latin_phonetic_key

PERSEUS_LSJ_URL = "https://raw.githubusercontent.com/PerseusDL/lexica/master/CTS_XML_TEI/perseus/pdllex/grc/lsj/grc.lsj.perseus-eng1.xml"
PERSEUS_LS_URL = "https://raw.githubusercontent.com/PerseusDL/lexica/master/CTS_XML_TEI/perseus/pdllex/lat/ls/lat.ls.perseus-eng1.xml"
PERSEUS_LSJ_BASE = "https://raw.githubusercontent.com/PerseusDL/lexica/master/CTS_XML_TEI/perseus/pdllex/grc/lsj/"
PERSEUS_LS_BASE = "https://raw.githubusercontent.com/PerseusDL/lexica/master/CTS_XML_TEI/perseus/pdllex/lat/ls/"
KAIKKI_GREEK_GZ_URL = "https://kaikki.org/dictionary/Ancient%20Greek/kaikki.org-dictionary-AncientGreek.jsonl.gz"
KAIKKI_MODERN_GREEK_GZ_URL = "https://kaikki.org/dictionary/Greek/kaikki.org-dictionary-Greek.jsonl.gz"
KAIKKI_LATIN_GZ_URL = "https://kaikki.org/dictionary/Latin/kaikki.org-dictionary-Latin.jsonl.gz"
PERSEUS_MORPHEUS_GREEK_URL = "https://raw.githubusercontent.com/cltk/greek_lexica_perseus/master/greek-lemmata.txt"
PERSEUS_MORPHEUS_LATIN_URL = "https://raw.githubusercontent.com/cltk/latin_pos_lemmata_cltk/master/latin-lemmata.txt"
LOGEION_SHORTDEFS_GREEK_URL = "https://raw.githubusercontent.com/helmadik/shortdefs/master/shortdefsGreekEnglishLogeion"
LOGEION_SHORTDEFS_LATIN_URL = "https://raw.githubusercontent.com/helmadik/shortdefs/master/shortdefsLatinEnglishLogeion"
WHITAKER_DICTLINE_URL = "https://raw.githubusercontent.com/mk270/whitakers-words/master/DICTLINE.GEN"
DEFAULT_MORPHEUS_GREEK_INDEX = Path("data/vocabs/morpheus_greek_lemmas.json")
DEFAULT_MORPHEUS_LATIN_INDEX = Path("data/vocabs/morpheus_latin_lemmas.json")

# Lightweight Beta Code -> Unicode lowercase Greek mapper for Perseus LSJ `key="..."` attributes
BETA_TO_GREEK: dict[str, str] = {
    "a": "α", "b": "β", "g": "γ", "d": "δ", "e": "ε", "z": "ζ", "h": "η", "q": "θ",
    "i": "ι", "k": "κ", "l": "λ", "m": "μ", "n": "ν", "c": "ξ", "o": "ο", "p": "π",
    "r": "ρ", "s": "σ", "t": "τ", "u": "υ", "f": "φ", "x": "χ", "y": "ψ", "w": "ω",
}

ENTRY_KEY_RE = re.compile(r'<entryFree[^>]*\bkey="([^"]+)"')
GLOSS_TAG_RE = re.compile(r"<(?:tr|hi|gloss)[^>]*>([^<]{2,90})</(?:tr|hi|gloss)>")

# Inflectional endings (normalized, accentless; final sigma written as σ) — longest first.
# Used for lightweight lemma-stem matching so ordinary inflected forms (θερμαίνειν, λεπτότερον,
# περιττωμάτων, θερμασίας, absinthii, quodcum) are not mistaken for words "absent from official dictionaries".
GREEK_INFLECTION_ENDINGS = sorted(
    {
        "οτεροσ", "οτερον", "οτερα", "οτεραν", "οτερασ", "οτεραι", "οτερων", "οτερου", "οτερουσ",
        "οτατοσ", "οτατον", "οτατα", "ωτεροσ", "ωτερον", "ωτερα", "ωτεραν", "ωτερασ", "ωτερω", "οτερω",
        "εστερον", "εστεροσ", "τεροσ", "τερον", "τερα", "τεραν", "τερασ", "τερου", "τατοσ", "τατον", "τατα",
        "ομενοσ", "ομενον", "ομενη", "ομενων", "ομενου", "ομενα", "ομενην", "ομενοισ", "ομενουσ",
        "ουμενοσ", "ουμενον", "ουμενα", "ουμενη", "ουμενων", "ημενοσ", "ημενον", "ημενη", "ημενα", "ημενων",
        "μενοσ", "μενον", "μενη", "μενων", "μενου", "μενα", "μενην", "μενοισ", "μενουσ",
        "ματων", "ματοσ", "ματι", "ματα", "μασιν", "μασι",
        "ουσαι", "ουσιν", "ουσι", "ουσα", "ουσησ", "ουσαν", "οντοσ", "οντα", "οντεσ", "οντων", "ουντοσ",
        "ουντα", "ουντεσ", "ουντων", "αντοσ", "αντα", "αντεσ", "αντων", "εντοσ", "εντα", "εντων",
        "οτοσ", "οτα", "οτεσ", "οτων", "οτι", "υιασ", "υιαν", "υια",
        "εσθαι", "ασθαι", "ουσθαι", "ησθαι", "εσθω", "ονται", "ουνται", "ωνται", "εται", "ειται", "αται",
        "ηται", "ουται", "ηναι", "ησαι", "ασαι", "σασθαι", "θηναι", "ειν", "αιν", "ουν", "ειαι",
        "ιασ", "ιαν", "ιαι", "ιων", "ιου", "ιον", "ιοσ", "ιοισ", "ιαισ", "ια", "εωσ", "ευσ", "εων", "εα",
        "οισ", "αισ", "ουσ", "ων", "ου", "ον", "οσ", "ασ", "ησ", "εσ", "ην", "αν", "ιν", "υν", "υσ",
        "ει", "οι", "αι", "η", "α", "ω", "ε", "ι", "υ",
    },
    key=len,
    reverse=True,
)
LATIN_INFLECTION_ENDINGS = sorted(
    {
        "issimum", "issimus", "issima", "issimis", "ationis", "ationes", "ationem", "atione",
        "itionis", "itiones", "itionem", "itione", "omatis", "omata", "omatum", "omate",
        "ibus", "orum", "arum", "untur", "antur", "entur",
        "intur", "ntur", "itur", "atur", "etur", "erunt", "issent", "isset", "isse", "abant", "ebant",
        "ibant", "abat", "ebat", "ibat", "ando", "endo", "andum", "endum",
        "antis", "entis", "antes", "entes", "antem", "entem", "antia", "entia", "ante", "ente", "ans", "ens",
        "uerit", "uerat", "uerint", "uisse", "are", "ere", "ire", "ari", "eri", "iri",
        "ent", "unt", "ant", "int",
        "ior", "ius", "ium", "ias", "ios", "iis", "iorum", "iarum", "iae", "iam", "ii", "io", "ia",
        "um", "us", "is", "es", "as", "os", "ae", "am", "em", "om",
        "im", "ur", "at", "et", "it", "ui", "a", "e", "i", "o", "u",
    },
    key=len,
    reverse=True,
)
LATIN_ENCLITICS = ("que", "ve", "ue", "ne", "cum")

# Attic Greek crasis / compound grammatical forms attested in LSJ under their split headwords
GREEK_CRASIS_AND_COMMON: dict[str, str] = {
    "ταναντια": "εναντιοσ",
    "καπειδαν": "επειδαν",
    "καπειτ": "επειτα",
    "καπειθ": "επειτα",
    "καντευθεν": "εντευθεν",
    "τουπιπαν": "επιπαν",
    "τουντευθεν": "εντευθεν",
    "τουπισω": "οπισω",
    "τουλαιον": "ελαιον",
    "τουλαχιστον": "ελαχιστοσ",
    "τουκτοσ": "εκτοσ",
    "ηντιναουν": "οστισουν",
    "οντιναουν": "οστισουν",
    "οτιουν": "οστισουν",
    "κατωτερω": "κατω",
    "ανωτερω": "ανω",
    "περαιτερω": "περαιτεροσ",
    "παμπολλα": "παμπολυσ",
    "παμπολλοι": "παμπολυσ",
    "παμπολλων": "παμπολυσ",
    "παμπολλω": "παμπολυσ",
    "προειρημενα": "προλεγω",
    "προειρημενη": "προλεγω",
    "προειρημενασ": "προλεγω",
    "προειρημενοσ": "προλεγω",
    "προειρημενον": "προλεγω",
    "προειρημενων": "προλεγω",
    "προειρηται": "προλεγω",
    "πεφυκοτα": "φυω",
    "πεφυκοτοσ": "φυω",
    "πεφυκοτεσ": "φυω",
    "επικειμενον": "επικειμαι",
    "επικειμενη": "επικειμαι",
    "επικειμενα": "επικειμαι",
    "βηχα": "βηξ",
    "βηχοσ": "βηξ",
    "βηχι": "βηξ",
    "εισιεναι": "εισειμι",
    "διενηνοχεν": "διαφερω",
    "λεανασ": "λεαινω",
    "καταμαθειν": "καταμανθανω",
    "προπετωσ": "προπετησ",
    "ενεστωτα": "ενιστημι",
    "ενεστωτοσ": "ενιστημι",
    "οιαπερ": "οιοσ",
    "ουγκια": "ογκια",
    "ουγκιασ": "ογκια",
    "ουγκιαν": "ογκια",
    "ουγκιαι": "ογκια",
    "ουγκιων": "ογκια",
    "οξυμελι": "μελι",
    "οξυμελιτοσ": "μελι",
    "οξυμελιτι": "μελι",
    "κακοχυμια": "χυμοσ",
    "κακοχυμιαν": "χυμοσ",
    "κακοχυμιασ": "χυμοσ",
}

# Known 19th-century printed-edition OCR & HTML artifacts in Perseus / Latin Library
KNOWN_LATIN_OCR_ARTIFACTS: dict[str, str] = {
    "terrain": "terram (classic 19th-c. OCR artifact: m -> in)",
    "aquain": "aquam (classic 19th-c. OCR artifact: m -> in)",
    "nbsp": "HTML non-breaking space entity (&nbsp;) artifact",
    "etia": "etiam (truncated 19th-c. OCR/edition fragment)",
    "lovis": "Iovis (19th-c. OCR confusion: I -> l)",
    "untur": "word-final -untur split by line-break hyphen",
    "ntur": "word-final -ntur split by line-break hyphen",
    "herbam": "",
}

# Classical Latin unassimilated -> assimilated prefix pairs (Lewis & Short files under assimilated form!)
_LATIN_PREFIX_ASSIMILATIONS: tuple[tuple[str, str], ...] = (
    ("inl", "ill"),
    ("inm", "imm"),
    ("inp", "imp"),
    ("inb", "imb"),
    ("inr", "irr"),
    ("conl", "coll"),
    ("conm", "comm"),
    ("conp", "comp"),
    ("conb", "comb"),
    ("conr", "corr"),
    ("adp", "app"),
    ("adt", "att"),
    ("adc", "acc"),
    ("adl", "all"),
    ("adn", "ann"),
    ("ads", "ass"),
    ("subp", "supp"),
    ("subc", "succ"),
    ("subm", "summ"),
    ("obp", "opp"),
    ("obc", "occ"),
    ("tralu", "translu"),
    ("diriu", "deriu"),
)

_LATIN_TRUNCATED_ENCLITIC_STEMS: dict[str, str] = {
    "uniuscuius": "uniuscuiusque",
    "unumquem": "unumquemque",
    "unamquam": "unamquamque",
    "unoquo": "unoquoque",
    "unaquae": "unaquaeque",
    "unaqua": "unaquaeque",
    "quacun": "quacunque",
    "quocun": "quocunque",
    "quaecun": "quaecunque",
    "ubicun": "ubicunque",
    "utrun": "utrunque",
}

# Common head nouns that form multi-word botanical/medical/mineral lemmas in Lewis & Short / LSJ
# (which XML normalization stores concatenated without spaces, e.g. 'taminia uva' -> 'taminiauva').
_LATIN_MULTIWORD_PARTNERS: frozenset[str] = frozenset(
    {
        "uva", "uua", "herba", "terra", "lapis", "aqua", "oleum", "vinum", "uinum", "sal",
        "radix", "semen", "flos", "arbor", "malum", "nux", "ficus", "rosa", "spica", "gummi",
        "morbus", "febris", "color", "avis", "auis", "piscis", "serpens", "vermis", "uermis",
        "lana", "vestis", "uestis", "vas", "uas", "via", "uia", "dies", "pars", "genus",
        "lac", "mel", "cera", "pix", "calx", "aes", "ferrum", "aurum", "argentum", "plumbum",
        "vitrum", "uitrum", "creta", "arena", "cinis", "pulvis", "puluis", "sucus", "cortex",
        "folium", "fructus", "bacca", "granum", "spina", "virga", "uirga", "caulis", "bulbus",
        "poma", "nuces", "folia", "gutta", "ignis", "ventus", "uentus", "stella", "mare",
    }
)

_GREEK_MULTIWORD_PARTNERS: frozenset[str] = frozenset(
    {
        "γη", "λιθοσ", "υδωρ", "ελαιον", "οινοσ", "αλσ", "ριζα", "σπερμα", "ανθοσ",
        "δενδρον", "μηλον", "καρυον", "συκον", "ροδον", "νοσοσ", "πυρετοσ", "χρωμα",
        "ορνισ", "ιχθυσ", "οφισ", "μελι", "γαλα", "κηροσ", "πισσα", "χαλκοσ", "σιδηροσ",
        "χρυσοσ", "αργυροσ", "μολυβδοσ", "φυλλον", "καρποσ", "σταφυλη", "βοτανη", "φαρμακον",
    }
)

_SIMPLEMMA_CLASSICAL_CACHE: dict[str, dict[str, str]] = {}
_MORPHEUS_GREEK_CACHE: dict[str, str] | None = None
_MORPHEUS_LATIN_CACHE: dict[str, str] | None = None


def parse_morpheus_latin_lemmata(path: Path) -> dict[str, str]:
    """Parse Perseus/CLTK `latin-lemmata.txt` TSV into a normalized `{inflected_form: lemma}` map."""
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or "\t" not in line:
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            lemma = normalize_latin(re.sub(r"\d+$", "", parts[0].strip()))
            if len(lemma) < 2:
                continue
            for cell in parts[2:]:
                sp = cell.find(" ")
                raw_form = cell[:sp] if sp != -1 else cell
                if not raw_form:
                    continue
                form = normalize_latin(raw_form)
                if len(form) >= 3 and form != lemma and form not in mapping:
                    mapping[form] = lemma
    return mapping


def fetch_and_build_latin_morpheus(
    cache_dir: Path,
    output_path: Path = DEFAULT_MORPHEUS_LATIN_INDEX,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Download Perseus/CLTK Latin inflection table and compile O(1) lemma JSON."""
    global _MORPHEUS_LATIN_CACHE
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_path = cache_dir / "perseus_morpheus_latin_lemmata.txt"
    headers = {"User-Agent": "Rediscover/0.2"}
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        ok = _download_if_missing(client, PERSEUS_MORPHEUS_LATIN_URL, raw_path, min_bytes=500_000)
    if not ok:
        return {"ok": False, "source_url": PERSEUS_MORPHEUS_LATIN_URL, "forms_indexed": 0}
    mapping = parse_morpheus_latin_lemmata(raw_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(mapping, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    _MORPHEUS_LATIN_CACHE = mapping
    return {
        "ok": True,
        "source_url": PERSEUS_MORPHEUS_LATIN_URL,
        "raw_path": str(raw_path),
        "output_path": str(output_path),
        "forms_indexed": len(mapping),
    }


def _get_morpheus_latin_map(index_path: Path = DEFAULT_MORPHEUS_LATIN_INDEX) -> Any:
    """Lazy-load Perseus Latin `{inflected_form: lemma}` table (prefers zero-RAM SQLite)."""
    global _MORPHEUS_LATIN_CACHE
    if _MORPHEUS_LATIN_CACHE is not None:
        return _MORPHEUS_LATIN_CACHE
    from rediscover.core.dict_sqlite import SQLiteMorpheusLatinMap, sqlite_dict_ready

    sq = sqlite_dict_ready(index_path, "morpheus_latin")
    if sq is not None:
        handle, _ = sq
        _MORPHEUS_LATIN_CACHE = SQLiteMorpheusLatinMap(handle)  # type: ignore[assignment]
        return _MORPHEUS_LATIN_CACHE
    if index_path.exists():
        try:
            _MORPHEUS_LATIN_CACHE = json.loads(index_path.read_text(encoding="utf-8"))
            return _MORPHEUS_LATIN_CACHE
        except (OSError, ValueError):
            pass
    _MORPHEUS_LATIN_CACHE = {}
    return _MORPHEUS_LATIN_CACHE


def parse_morpheus_greek_lemmata(path: Path) -> dict[str, str]:
    """Parse Perseus Morpheus `greek-lemmata.txt` TSV into a normalized `{inflected_form: lemma}` map."""
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or "\t" not in line:
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            lemma = beta_code_to_greek_norm(parts[0])
            if len(lemma) < 2:
                continue
            for cell in parts[2:]:
                sp = cell.find(" ")
                raw_form = cell[:sp] if sp != -1 else cell
                if not raw_form:
                    continue
                form = beta_code_to_greek_norm(raw_form)
                if len(form) >= 3 and form != lemma and form not in mapping:
                    mapping[form] = lemma
    return mapping


def fetch_and_build_greek_morpheus(
    cache_dir: Path,
    output_path: Path = DEFAULT_MORPHEUS_GREEK_INDEX,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Download Perseus Morpheus Ancient Greek inflection table and compile O(1) lemma JSON."""
    global _MORPHEUS_GREEK_CACHE
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_path = cache_dir / "perseus_morpheus_greek_lemmata.txt"
    headers = {"User-Agent": "Rediscover/0.2"}
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        ok = _download_if_missing(client, PERSEUS_MORPHEUS_GREEK_URL, raw_path, min_bytes=5_000_000)
    if not ok:
        raise RuntimeError(f"Failed to download Perseus Morpheus table from {PERSEUS_MORPHEUS_GREEK_URL}")
    mapping = parse_morpheus_greek_lemmata(raw_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(mapping, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    _MORPHEUS_GREEK_CACHE = mapping
    return {
        "source_url": PERSEUS_MORPHEUS_GREEK_URL,
        "raw_path": str(raw_path),
        "output_path": str(output_path),
        "forms_indexed": len(mapping),
    }


def _get_morpheus_greek_map(index_path: Path = DEFAULT_MORPHEUS_GREEK_INDEX) -> Any:
    """Lazy-load Perseus Morpheus Ancient Greek `{inflected_form: lemma}` table (prefers zero-RAM SQLite)."""
    global _MORPHEUS_GREEK_CACHE
    if _MORPHEUS_GREEK_CACHE is not None:
        return _MORPHEUS_GREEK_CACHE
    from rediscover.core.dict_sqlite import SQLiteMorpheusMap, sqlite_dict_ready

    sq = sqlite_dict_ready(index_path, "morpheus_greek")
    if sq is not None:
        handle, _ = sq
        _MORPHEUS_GREEK_CACHE = SQLiteMorpheusMap(handle)  # type: ignore[assignment]
        return _MORPHEUS_GREEK_CACHE
    if index_path.exists():
        try:
            _MORPHEUS_GREEK_CACHE = json.loads(index_path.read_text(encoding="utf-8"))
            return _MORPHEUS_GREEK_CACHE
        except (OSError, ValueError):
            pass
    _MORPHEUS_GREEK_CACHE = {}
    return _MORPHEUS_GREEK_CACHE


def _get_simplemma_classical_map(domain: str) -> dict[str, str]:
    """Load official simplemma inflection -> lemma table for Ancient Greek ('grc', 851k) or Latin ('la', 1.29M)."""
    if domain in _SIMPLEMMA_CLASSICAL_CACHE:
        return _SIMPLEMMA_CLASSICAL_CACHE[domain]
    lang = "grc" if domain == "greek_ancient" else "la"
    norm_fn = normalize_greek if domain == "greek_ancient" else normalize_latin
    mapping: dict[str, str] = {}
    try:
        from simplemma.strategies.dictionaries.dictionary_factory import DefaultDictionaryFactory

        raw = DefaultDictionaryFactory().get_dictionary(lang)
        for form, lemma in raw.items():
            nf = norm_fn(form)
            if len(nf) >= 3 and nf not in mapping:
                nl = norm_fn(lemma)
                mapping[nf] = nl or nf
    except Exception:
        pass
    _SIMPLEMMA_CLASSICAL_CACHE[domain] = mapping
    return mapping


def _classical_lemma_candidates(word_norm: str, domain: str) -> list[str]:
    """Generate official library lemmas + classical 3rd-declension stem candidates."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(x: str) -> None:
        if x and len(x) >= 3 and x not in seen:
            seen.add(x)
            out.append(x)

    if domain == "greek_ancient":
        def _add_greek_variants(cand: str) -> None:
            _add(cand)
            # Attic -ττ- <-> Koine/Ionic -σσ- (e.g., περιττωμα <-> περισσωμα, γλωττα <-> γλωσσα)
            if "ττ" in cand:
                _add(cand.replace("ττ", "σσ"))
            if "σσ" in cand:
                _add(cand.replace("σσ", "ττ"))
            # Koine -γιν- <-> Attic -γιγν- (e.g., παραγινομαι <-> παραγιγνομαι)
            if "γιν" in cand:
                _add(cand.replace("γιν", "γιγν"))
            if "γιγν" in cand:
                _add(cand.replace("γιγν", "γιν"))
            # Attic σμικρ- -> μικρ- (e.g., σμικροτησ -> μικροτησ) and ουγκι- -> ογκι-
            if cand.startswith("σμικρ"):
                _add(cand[1:])
            if cand.startswith("ουγκι"):
                _add("ογκι" + cand[5:])
            # Morpheus Koine <-> LSJ Attic/uncontracted spellings:
            # αναμιγνυμι <-> αναμειγνυμι, ευπνουσ -> ευπνοοσ, εκφλογοομαι -> εκφλογοω, πυρικαυτοσ -> πυρικαυστοσ
            if "μιγνυ" in cand:
                _add(cand.replace("μιγνυ", "μειγνυ"))
            if "μειγνυ" in cand:
                _add(cand.replace("μειγνυ", "μιγνυ"))
            if cand.endswith("ουσ") and len(cand) >= 5:
                _add(cand[:-3] + "οοσ")
            if cand.endswith("οομαι") and len(cand) >= 7:
                _add(cand[:-5] + "οω")
            if cand.endswith("ομαι") and len(cand) >= 6:
                _add(cand[:-4] + "ω")
            if cand.endswith("αυτοσ") and len(cand) >= 7:
                _add(cand[:-5] + "αυστοσ")
            if cand.endswith("οσ") and len(cand) >= 5:
                _add(cand[:-2] + "ον")
            if cand.endswith("ον") and len(cand) >= 5:
                _add(cand[:-2] + "οσ")

        if word_norm in GREEK_CRASIS_AND_COMMON:
            _add_greek_variants(GREEK_CRASIS_AND_COMMON[word_norm])
        # Direct Attic/Koine orthographic pair of the surface form itself
        if "ττ" in word_norm:
            _add(word_norm.replace("ττ", "σσ"))
        if "σσ" in word_norm:
            _add(word_norm.replace("σσ", "ττ"))
        if "γιν" in word_norm:
            _add(word_norm.replace("γιν", "γιγν"))
        if word_norm.startswith("σμικρ"):
            _add(word_norm[1:])
        if word_norm.startswith("ουγκι"):
            _add("ογκι" + word_norm[5:])
        # Attic crasis prefix του- (το + ε/ο, e.g. τουλαιον -> ελαιον, τουπισω -> οπισω)
        if word_norm.startswith("του") and len(word_norm) >= 7:
            _add_greek_variants("ε" + word_norm[3:])
            _add_greek_variants("ο" + word_norm[3:])

        # Neuter 3rd-declension -μα/-ματος (περιττωματων -> περιττωμα -> περισσωμα, συμπτωματα -> συμπτωμα)
        for suf in ("ματων", "ματοσ", "ματι", "ματα", "μασιν", "μασι"):
            if word_norm.endswith(suf) and len(word_norm) - len(suf) >= 2:
                _add_greek_variants(word_norm[: -len(suf)] + "μα")
        # Honey-compound 3rd-declension -μελι/-μελιτος (οξυμελιτοσ, υδρομελιτι -> οξυμελι, υδρομελι)
        for suf in ("μελιτοσ", "μελιτι", "μελιτα"):
            if word_norm.endswith(suf) and len(word_norm) - len(suf) >= 2:
                _add_greek_variants(word_norm[: -len(suf)] + "μελι")
        # 3rd-declension -υς/-υος (ναρδοσταχυοσ -> ναρδοσταχυσ)
        for suf in ("υοσ", "υι", "υεσ", "υων"):
            if word_norm.endswith(suf) and len(word_norm) - len(suf) >= 4:
                _add_greek_variants(word_norm[: -len(suf)] + "υσ")
        # 3rd-declension -ων/-ονος (σηπεδονοσ -> σηπεδων)
        for suf in ("ονοσ", "ονι", "ονα", "ονεσ", "ονων"):
            if word_norm.endswith(suf) and len(word_norm) - len(suf) >= 4:
                _add_greek_variants(word_norm[: -len(suf)] + "ων")
        # Neuter 2nd-declension -ιον (οθονιω -> οθονιον)
        for suf in ("ιω", "ιου", "ιοισ", "ιων"):
            if word_norm.endswith(suf) and len(word_norm) - len(suf) >= 4:
                _add_greek_variants(word_norm[: -len(suf)] + "ιον")
        # Abstract quality 3rd-declension -της/-τητος (ξηροτητα / ξηροτητοσ / κοιλοτητασ -> ξηροτησ / κοιλοτησ)
        for suf in ("τητων", "τητοσ", "τητι", "τητασ", "τητα", "τητεσ", "τησιν", "τησι"):
            if word_norm.endswith(suf) and len(word_norm) - len(suf) >= 2:
                _add_greek_variants(word_norm[: -len(suf)] + "τησ")
        # 3rd-declension action nouns -σις/-σεως (εκφυσιν / πεψεωσ -> εκφυσισ / πεψισ)
        for suf in ("σεωσ", "σεων", "σεισ", "σεσιν", "σεσι", "σει", "σιν"):
            if word_norm.endswith(suf) and len(word_norm) - len(suf) >= 3:
                _add_greek_variants(word_norm[: -len(suf)] + "σισ")
        # Abstract -ια nouns (θερμασιασ / θερμασιαν -> θερμασια)
        for suf in ("ιασ", "ιαν", "ιαι", "ιων"):
            if word_norm.endswith(suf) and len(word_norm) - len(suf) >= 3:
                _add_greek_variants(word_norm[: -len(suf)] + "ια")
        # Comparative/superlative adjectives with 3-letter stems (υγροτεραν / πρωιαιτερον -> υγροσ / πρωιοσ)
        for suf in (
            "αιτεραν", "αιτερασ", "αιτεροσ", "αιτερον", "αιτερα", "αιτερω",
            "αιτατοσ", "αιτατον", "αιτατα",
            "εστεραν", "εστερασ", "εστεροσ", "εστερον", "εστερα", "εστατοσ", "εστατον",
            "ιστεραν", "ιστερασ", "ιστεροσ", "ιστερον", "ιστερα", "ιστατοσ", "ιστατον",
            "οτεραν", "οτερασ", "οτεραι", "οτερων", "οτεροσ", "οτερον", "οτερα", "οτερου", "οτερω",
            "ωτεραν", "ωτερασ", "ωτεροσ", "ωτερον", "ωτερα", "ωτερω",
            "οτατοσ", "οτατον", "οτατα", "οτατη", "οτατην", "οτατησ",
        ):
            if word_norm.endswith(suf) and len(word_norm) - len(suf) >= 3:
                stem = word_norm[: -len(suf)]
                _add_greek_variants(stem + "οσ")
                if suf.startswith("αιτ"):
                    _add_greek_variants(stem)
                    _add_greek_variants(stem + "αιοσ")
        # Compound -κειμαι finite & participial forms (παρακειται / περικειμενον -> παρακειμαι / περικειμαι)
        for suf in (
            "κειμενοσ", "κειμενον", "κειμενη", "κειμενα", "κειμενων", "κειμενου", "κειμενοις", "κειμενουσ",
            "κειται", "κεινται", "κεισθαι",
        ):
            if word_norm.endswith(suf) and len(word_norm) - len(suf) >= 2:
                _add_greek_variants(word_norm[: -len(suf)] + "κειμαι")
        # Active verb, future (-ησει/-ησαι) & participle endings (allow 3-letter stems so ψαυειν -> ψαυω, ενεργησει -> ενεργεω)
        for suf in ("ησουσιν", "ησουσι", "ησειν", "ησει", "ησαι", "ηση"):
            if word_norm.endswith(suf) and len(word_norm) - len(suf) >= 3:
                stem = word_norm[: -len(suf)]
                _add_greek_variants(stem + "εω")
                _add_greek_variants(stem + "αω")
                _add_greek_variants(stem + "ω")
        for suf in (
            "οντοσ", "οντι", "οντα", "οντεσ", "οντων", "ουσα", "ουσησ", "ουσαν", "ουσαι", "ουσιν", "ουσι",
            "ομεν", "ετε", "ειν", "εισ", "ει",
        ):
            if word_norm.endswith(suf) and len(word_norm) - len(suf) >= 3:
                stem = word_norm[: -len(suf)]
                _add_greek_variants(stem + "ω")
                _add_greek_variants(stem + "εω")
        # Middle/passive verb & participle endings (απεργαζεται -> απεργαζομαι, παραγινεται -> παραγιγνομαι)
        for suf in (
            "ομενοσ", "ομενον", "ομενη", "ομενων", "ομενου", "ομενα", "ομενην", "ομενοισ", "ομενουσ",
            "εσθαι", "ονται", "εται", "ηται", "ωνται", "εσθω",
        ):
            if word_norm.endswith(suf) and len(word_norm) - len(suf) >= 3:
                stem = word_norm[: -len(suf)]
                _add_greek_variants(stem + "ομαι")
                _add_greek_variants(stem + "ω")
        # -ιζω aorist/perfect passive/middle (διορισασθαι / διωρισται -> διοριζω)
        for suf in ("ισασθαι", "ισθηναι", "ισθαι", "ισται", "ισμενοσ", "ισμενον", "ισμενα", "ισμενη"):
            if word_norm.endswith(suf) and len(word_norm) - len(suf) >= 2:
                stem = word_norm[: -len(suf)]
                _add_greek_variants(stem + "ιζω")
                if "ω" in stem:
                    _add_greek_variants(stem.replace("ω", "ο", 1) + "ιζω")
        # Perseus Morpheus master Ancient Greek inflection table (~1M+ forms -> LSJ lemma!)
        morph = _get_morpheus_greek_map()
        if word_norm in morph:
            _add_greek_variants(morph[word_norm])
        elif "ττ" in word_norm and word_norm.replace("ττ", "σσ") in morph:
            _add_greek_variants(morph[word_norm.replace("ττ", "σσ")])
        elif "γιν" in word_norm and word_norm.replace("γιν", "γιγν") in morph:
            _add_greek_variants(morph[word_norm.replace("γιν", "γιγν")])
        sm = _get_simplemma_classical_map(domain)
        if word_norm in sm:
            _add_greek_variants(sm[word_norm])
    else:
        sm = _get_simplemma_classical_map(domain)
        morph_la = _get_morpheus_latin_map()
        if word_norm in _LATIN_TRUNCATED_ENCLITIC_STEMS:
            _add(_LATIN_TRUNCATED_ENCLITIC_STEMS[word_norm])
        if word_norm in morph_la:
            _add(morph_la[word_norm])
        if word_norm in sm:
            _add(sm[word_norm])
        # Unassimilated Classical Latin prefixes (inlita -> illita -> illino, conmixtione -> commixtione)
        for src_p, dst_p in _LATIN_PREFIX_ASSIMILATIONS:
            if word_norm.startswith(src_p) and len(word_norm) >= len(src_p) + 2:
                assim = dst_p + word_norm[len(src_p) :]
                _add(assim)
                if assim in morph_la:
                    _add(morph_la[assim])
                if assim in sm:
                    _add(sm[assim])
        # Archaic / medieval Latin orthographic variants:
        # -om -> -um, -acia -> -acea, -gu- -> -g- (perunguere -> perungo), h-drop (olusatrum -> holusatrum), -ui -> -uis (praetenui -> praetenuis)
        if word_norm.endswith("om") and len(word_norm) >= 4:
            _add(word_norm[:-2] + "um")
        if word_norm.endswith("ui") and len(word_norm) >= 5:
            _add(word_norm + "s")
        if "ngu" in word_norm and len(word_norm) >= 6:
            _add(word_norm.replace("ngu", "ng"))
        if not word_norm.startswith("h") and word_norm[0] in "aeiou" and len(word_norm) >= 5:
            _add("h" + word_norm)
        if "acia" in word_norm:
            _add(word_norm.replace("acia", "acea"))
        if "dysinter" in word_norm:
            _add(word_norm.replace("dysinter", "dysenter"))
        # 3rd-declension -tio/-tionis and -ma/-matis
        for suf, rep in (
            ("tionis", "tio"), ("tiones", "tio"), ("tionem", "tio"), ("tione", "tio"),
            ("matis", "ma"), ("mata", "ma"), ("matum", "ma"), ("mate", "ma"),
        ):
            if word_norm.endswith(suf) and len(word_norm) - len(suf) >= 3:
                _add(word_norm[: -len(suf)] + rep)
        # Fallback to rule-based simplemma only if O(1) dictionary didn't hit
        if not out:
            try:
                import simplemma

                lem = normalize_latin(simplemma.lemmatize(word_norm, lang="la"))
                if lem and lem != word_norm:
                    _add(lem)
            except Exception:
                pass
    return out


def inflection_stem(word_norm: str, domain: str, min_stem: int = 4) -> str:
    """Strip the longest matching inflectional ending, keeping a stem of >= min_stem letters."""
    w = word_norm or ""
    if domain == "latin_medieval":
        w = w.replace("j", "i").replace("v", "u")
        endings = LATIN_INFLECTION_ENDINGS
    else:
        endings = GREEK_INFLECTION_ENDINGS
    for e in endings:
        if w.endswith(e) and len(w) - len(e) >= min_stem:
            return w[: -len(e)]
    return w


def strip_latin_enclitic(word_norm: str) -> str:
    for enc in LATIN_ENCLITICS:
        if word_norm.endswith(enc) and len(word_norm) - len(enc) >= 2:
            return word_norm[: -len(enc)]
    return word_norm


def beta_code_to_greek_norm(beta: str) -> str:
    """Convert Perseus LSJ Beta Code lemma key (e.g., 'a)gariko/n') into normalized lowercase Greek."""
    low = (beta or "").lower()
    out: list[str] = []
    for ch in low:
        if ch in BETA_TO_GREEK:
            out.append(BETA_TO_GREEK[ch])
        elif "\u0370" <= ch <= "\u1fff":
            out.append(ch)
    return normalize_greek("".join(out))


def _clean_short_gloss(raw: str, max_len: int = 95) -> str:
    s = re.sub(r"\s+", " ", (raw or "")).strip(" ;:,.-")
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    return s


def _download_if_missing(client: httpx.Client, url: str, dest: Path, min_bytes: int = 50_000) -> bool:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    with client.stream("GET", url) as resp:
        if resp.status_code != 200:
            return False
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=131072):
                fh.write(chunk)
        tmp.replace(dest)
    return dest.exists() and dest.stat().st_size >= min_bytes


def _parse_perseus_xml(path: Path, lang: str) -> tuple[set[str], dict[str, str]]:
    """Fast streaming regex extractor for Perseus LSJ (Greek) or Lewis & Short (Latin) XML."""
    terms: set[str] = set()
    glosses: dict[str, str] = {}
    text = path.read_text(encoding="utf-8", errors="replace")
    # Iterate entryFree blocks cleanly
    for match in ENTRY_KEY_RE.finditer(text):
        raw_key = match.group(1)
        norm = beta_code_to_greek_norm(raw_key) if lang == "greek_ancient" else normalize_latin(raw_key)
        if len(norm) < 3:
            continue
        terms.add(norm)
        g = ""
        if norm not in glosses:
            window = text[match.end() : match.end() + 500]
            end_pos = window.find("</entryFree>")
            if end_pos != -1:
                window = window[:end_pos]
            gm = GLOSS_TAG_RE.search(window)
            if gm:
                cand_g = _clean_short_gloss(gm.group(1))
                if len(cand_g) >= 3 and any("a" <= c <= "z" for c in cand_g.lower()):
                    g = cand_g
                    glosses[norm] = g
        # Also index constituent rare words from multi-word headwords (e.g. 'taminia uva')
        if " " in raw_key.strip():
            partners = _GREEK_MULTIWORD_PARTNERS if lang == "greek_ancient" else _LATIN_MULTIWORD_PARTNERS
            parts = [
                (beta_code_to_greek_norm(tok) if lang == "greek_ancient" else normalize_latin(tok))
                for tok in raw_key.split()
            ]
            if len(parts) == 2 and any(pt in partners for pt in parts):
                for pt in parts:
                    if len(pt) >= 5 and pt not in partners:
                        terms.add(pt)
                        if g and pt not in glosses:
                            glosses[pt] = f"({raw_key.strip()}) {g}"
    return terms, glosses


def _parse_kaikki_gz(
    path: Path,
    lang: str,
    max_gloss_forms: int = 12,
) -> tuple[set[str], dict[str, str]]:
    """Stream-parse Kaikki Wiktionary .jsonl.gz capturing all lemmas, inflected forms, and English glosses."""
    terms: set[str] = set()
    glosses: dict[str, str] = {}
    norm_fn = normalize_greek if lang == "greek_ancient" else normalize_latin

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line[0] != "{":
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            word = obj.get("word") or ""
            nw = norm_fn(word)
            if len(nw) < 3:
                continue
            terms.add(nw)

            # Extract concise primary English gloss (skip pure "inflection of ..." stubs when possible)
            best_gloss = ""
            fallback_gloss = ""
            for sense in obj.get("senses") or []:
                for gl in sense.get("glosses") or []:
                    gl_clean = _clean_short_gloss(str(gl))
                    if not gl_clean:
                        continue
                    low = gl_clean.lower()
                    if low.startswith(("inflection of", "plural of", "genitive ", "dative ", "accusative ", "nominative ", "vocative ", "ablative ", "feminine ", "masculine ", "neuter ", "alternative form of", "alternative spelling of")):
                        if not fallback_gloss:
                            fallback_gloss = gl_clean
                    else:
                        best_gloss = gl_clean
                        break
                if best_gloss:
                    break
            chosen_gloss = best_gloss or fallback_gloss
            if chosen_gloss and (nw not in glosses or glosses[nw].lower().startswith(("inflection of", "alternative"))):
                glosses[nw] = chosen_gloss

            # Index ALL inflected forms so case/verb inflections are recognized as attested!
            forms_added = 0
            for fobj in obj.get("forms") or []:
                fstr = fobj.get("form") if isinstance(fobj, dict) else None
                if not fstr or " " in fstr.strip():
                    continue
                nf = norm_fn(fstr)
                if len(nf) < 3:
                    continue
                terms.add(nf)
                if best_gloss and nf not in glosses and forms_added < max_gloss_forms:
                    glosses[nf] = best_gloss
                    forms_added += 1
    return terms, glosses


def _parse_logeion_shortdefs(path: Path, lang: str) -> tuple[set[str], dict[str, str]]:
    """Parse Helma Dik's Logeion `shortdefsGreekEnglishLogeion` / `shortdefsLatinEnglishLogeion` TSV."""
    norm_fn = normalize_greek if lang == "greek_ancient" else normalize_latin
    terms: set[str] = set()
    glosses: dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if "\t" not in line:
                continue
            head, _, rest = line.rstrip("\r\n").partition("\t")
            # Format may be head\tdef OR head\tpos\tdef
            parts = rest.split("\t")
            graw = parts[-1] if parts else ""
            head_clean = re.sub(r"\d+$", "", head.strip())
            n = norm_fn(head_clean)
            if len(n) < 3:
                continue
            terms.add(n)
            g = _clean_short_gloss(graw, max_len=160)
            if g and n not in glosses:
                glosses[n] = g
    return terms, glosses


def _parse_whitaker_dictline(path: Path) -> tuple[set[str], dict[str, str]]:
    """Parse Whitaker's Words `DICTLINE.GEN` into normalized Latin headwords, citation forms, and English glosses."""
    terms: set[str] = set()
    glosses: dict[str, str] = {}
    with path.open("r", encoding="latin-1", errors="replace") as fh:
        for line in fh:
            if len(line) < 112:
                continue
            stems_raw = [s for s in line[:76].split() if s and s.lower() != "zzz"]
            pos_cols = line[76:100].split()
            pos = pos_cols[0] if pos_cols else ""
            decl = pos_cols[1] if len(pos_cols) > 1 else ""
            var = pos_cols[2] if len(pos_cols) > 2 else ""
            gloss_raw = _clean_short_gloss(line[110:].strip(), max_len=160)
            if not stems_raw:
                continue
            cands: set[str] = set()
            for s in stems_raw[:4]:
                ns = normalize_latin(s)
                if len(ns) >= 3:
                    cands.add(ns)
            # Reconstruct standard citation nominative/1sg forms from Whitaker's stem + POS/declension
            s0 = normalize_latin(stems_raw[0])
            if len(s0) >= 3:
                if pos == "N":
                    if decl == "1":
                        cands.add(s0 + "a")
                    elif decl == "2" and var in {"1", "3"}:
                        cands.add(s0 + "us")
                    elif decl == "2" and var in {"2", "4"}:
                        cands.add(s0 + "um")
                    elif decl == "4":
                        cands.add(s0 + "us")
                    elif decl == "5":
                        cands.add(s0 + "es")
                elif pos == "ADJ":
                    if decl == "1":
                        cands.update({s0 + "us", s0 + "a", s0 + "um"})
                    elif decl == "3" and var == "2":
                        cands.update({s0 + "is", s0 + "e"})
                elif pos == "V":
                    cands.add(s0 + "o")
                    if decl == "1":
                        cands.add(s0 + "are")
                    elif decl == "2":
                        cands.add(s0 + "ere")
                    elif decl == "3":
                        cands.add(s0 + "ere")
                    elif decl == "4":
                        cands.add(s0 + "ire")
            for c in cands:
                terms.add(c)
                if gloss_raw and c not in glosses:
                    glosses[c] = gloss_raw
    return terms, glosses


def build_classical_dictionary_index(
    domain: str,
    classical_terms: set[str],
    wiktionary_terms: set[str],
    glosses: dict[str, str] | None = None,
    sources_meta: list[dict[str, Any]] | None = None,
    output_path: Path | None = None,
    medieval_terms: set[str] | None = None,
    multi_senses: dict[str, list[list[str]]] | None = None,
) -> dict[str, Any]:
    """Compile exact + phonetic-key dictionary lookup JSON for Greek or Latin."""
    key_fn = to_greek_phonetic_key if domain == "greek_ancient" else to_latin_phonetic_key
    med = medieval_terms or set()
    all_official = classical_terms | wiktionary_terms | med
    key_to_sample: dict[str, str] = {}
    for pool in (classical_terms, med, wiktionary_terms):
        for term in pool:
            pk = key_fn(term, min_len=3)
            if pk and pk not in key_to_sample:
                key_to_sample[pk] = term

    payload = {
        "domain": domain,
        "sources": sources_meta or [],
        "counts": {
            "classical_terms": len(classical_terms),
            "wiktionary_terms": len(wiktionary_terms),
            "medieval_terms": len(med),
            "total_unique_terms": len(all_official),
            "total_unique_phonetic_keys": len(key_to_sample),
            "gloss_entries": len(glosses or {}),
            "multi_sense_terms": len(multi_senses or {}),
        },
        "classical": sorted(classical_terms),
        "wiktionary": sorted(wiktionary_terms),
        "medieval": sorted(med),
        "phonetic_samples": key_to_sample,
        "glosses": glosses or {},
        "multi_senses": multi_senses or {},
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def fetch_and_build_classical_dictionary(
    domain: str,
    cache_dir: Path,
    output_path: Path,
    include_kaikki: bool = True,
    include_perseus: bool = True,
    include_extended: bool = True,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Download & compile Perseus LSJ / Lewis & Short + Logeion ShortDefs + Whitaker + Kaikki Wiktionary."""
    if domain not in {"greek_ancient", "latin_medieval"}:
        raise ValueError(f"Unsupported classical dictionary domain: {domain}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "RediscoverResearchBot/0.2 (historical philology project)"}

    classical_terms: set[str] = set()
    wiktionary_terms: set[str] = set()
    medieval_terms: set[str] = set()
    glosses: dict[str, str] = {}
    multi_senses: dict[str, list[list[str]]] = {}
    sources_meta: list[dict[str, Any]] = []

    def _add_sense(term: str, src: str, gl: str) -> None:
        if not term or not gl:
            return
        lst = multi_senses.setdefault(term, [])
        if len(lst) >= 6:
            return
        if not any(s == src for s, _ in lst):
            lst.append([src, gl[:300]])

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        if include_perseus:
            # Perseus splits LSJ into 27 XML volumes (vol 6 is ~16 KB!) and Lewis & Short into 2.
            if domain == "greek_ancient":
                parts = [(PERSEUS_LSJ_BASE + f"grc.lsj.perseus-eng{i}.xml", cache_dir / f"perseus_lsj_{i:02d}.xml") for i in range(1, 28)]
                p_name = "Perseus LSJ (Liddell-Scott-Jones Greek-English Lexicon, all 27 volumes)"
                src_lbl = "LSJ"
            else:
                parts = [(PERSEUS_LS_BASE + f"lat.ls.perseus-eng{i}.xml", cache_dir / f"perseus_lewis_short_{i:02d}.xml") for i in range(1, 3)]
                p_name = "Perseus Lewis & Short (A Latin Dictionary, both volumes)"
                src_lbl = "Lewis & Short"
            p_terms_all: set[str] = set()
            vols_ok = 0
            for p_url, p_file in parts:
                if _download_if_missing(client, p_url, p_file, min_bytes=5_000):
                    p_terms, p_gloss = _parse_perseus_xml(p_file, lang=domain)
                    p_terms_all.update(p_terms)
                    for k, v in p_gloss.items():
                        glosses.setdefault(k, v)
                        _add_sense(k, src_lbl, v)
                    vols_ok += 1
            classical_terms.update(p_terms_all)
            sources_meta.append(
                {
                    "name": p_name,
                    "tier": "classical",
                    "source_url": parts[0][0].rsplit("/", 1)[0],
                    "volumes_indexed": vols_ok,
                    "volumes_expected": len(parts),
                    "terms_indexed": len(p_terms_all),
                }
            )

        if include_extended:
            # Logeion ShortDefs (Helma Dik / Univ. of Chicago — cleaned LSJ/L&S headwords + crisp English glosses)
            sd_url = LOGEION_SHORTDEFS_GREEK_URL if domain == "greek_ancient" else LOGEION_SHORTDEFS_LATIN_URL
            sd_file = cache_dir / ("logeion_shortdefs_greek.tsv" if domain == "greek_ancient" else "logeion_shortdefs_latin.tsv")
            try:
                if _download_if_missing(client, sd_url, sd_file, min_bytes=50_000):
                    sd_terms, sd_gloss = _parse_logeion_shortdefs(sd_file, lang=domain)
                    classical_terms.update(sd_terms)
                    for k, v in sd_gloss.items():
                        glosses[k] = v  # Prefer crisp Logeion short definitions
                        _add_sense(k, "Logeion ShortDef", v)
                    sources_meta.append(
                        {
                            "name": f"Logeion ShortDefs ({'Greek' if domain == 'greek_ancient' else 'Latin'})",
                            "tier": "classical",
                            "source_url": sd_url,
                            "terms_indexed": len(sd_terms),
                        }
                    )
            except Exception:
                pass

            if domain == "latin_medieval":
                # Whitaker's Words DICTLINE.GEN (classical + late antique + medieval Latin stems & English glosses)
                wh_file = cache_dir / "whitaker_dictline.gen"
                try:
                    if _download_if_missing(client, WHITAKER_DICTLINE_URL, wh_file, min_bytes=500_000):
                        wh_terms, wh_gloss = _parse_whitaker_dictline(wh_file)
                        medieval_terms.update(wh_terms)
                        for k, v in wh_gloss.items():
                            glosses.setdefault(k, v)
                            _add_sense(k, "Whitaker's Words", v)
                        sources_meta.append(
                            {
                                "name": "Whitaker's Words (Classical & Medieval Latin Dictionary)",
                                "tier": "medieval",
                                "source_url": WHITAKER_DICTLINE_URL,
                                "terms_indexed": len(wh_terms),
                            }
                        )
                except Exception:
                    pass
            elif domain == "greek_ancient":
                # Kaikki Greek (Koine/Byzantine/Katharevousa medical & botanical forms)
                mg_file = cache_dir / "kaikki_greek_modern.jsonl.gz"
                try:
                    if _download_if_missing(client, KAIKKI_MODERN_GREEK_GZ_URL, mg_file, min_bytes=500_000):
                        mg_terms, mg_gloss = _parse_kaikki_gz(mg_file, lang="greek_ancient")
                        medieval_terms.update(mg_terms)
                        for k, v in mg_gloss.items():
                            glosses.setdefault(k, v)
                            _add_sense(k, "Greek Wiktionary (Koine/Mod)", v)
                        sources_meta.append(
                            {
                                "name": "Wiktionary Greek (Koine/Byzantine/Katharevousa — Kaikki JSONL)",
                                "tier": "medieval",
                                "source_url": KAIKKI_MODERN_GREEK_GZ_URL,
                                "terms_indexed": len(mg_terms),
                            }
                        )
                except Exception:
                    pass

        if include_kaikki:
            k_url = KAIKKI_GREEK_GZ_URL if domain == "greek_ancient" else KAIKKI_LATIN_GZ_URL
            k_file = cache_dir / ("kaikki_ancient_greek.jsonl.gz" if domain == "greek_ancient" else "kaikki_latin.jsonl.gz")
            k_name = (
                "Wiktionary Ancient Greek (Kaikki JSONL — lemmas + inflections)"
                if domain == "greek_ancient"
                else "Wiktionary Latin (Kaikki JSONL — classical & medieval forms)"
            )
            if _download_if_missing(client, k_url, k_file, min_bytes=500_000):
                k_terms, k_gloss = _parse_kaikki_gz(k_file, lang=domain)
                wiktionary_terms.update(k_terms)
                # Prefer clean Wiktionary English glosses over raw XML snippets
                for k, v in k_gloss.items():
                    if k not in glosses or not v.lower().startswith(("inflection of", "alternative")):
                        glosses[k] = v
                    _add_sense(k, "Wiktionary", v)
                sources_meta.append(
                    {
                        "name": k_name,
                        "tier": "wiktionary",
                        "source_url": k_url,
                        "terms_indexed": len(k_terms),
                    }
                )

    return build_classical_dictionary_index(
        domain=domain,
        classical_terms=classical_terms,
        wiktionary_terms=wiktionary_terms,
        medieval_terms=medieval_terms,
        glosses=glosses,
        multi_senses=multi_senses,
        sources_meta=sources_meta,
        output_path=output_path,
    )


class ClassicalDictionaryIndex:
    """Fast in-memory / SQLite official dictionary cross-checker for `greek_ancient` and `latin_medieval`."""

    def __init__(self, index_path: Path, domain: str) -> None:
        self.index_path = index_path
        self.domain = domain
        self._loaded = False
        self._mtime = 0.0
        self.sources: list[dict[str, Any]] = []
        self.counts: dict[str, int] = {}
        self.classical: set[str] = set()
        self.wiktionary: set[str] = set()
        self.medieval: set[str] = set()
        self.phonetic_samples: dict[str, str] = {}
        self.glosses: dict[str, str] = {}
        self.stem_samples: dict[str, str] = {}
        self.senses: Any = None

    def _build_stem_index(self) -> None:
        stems: dict[str, str] = {}
        # Prefer classical-lexicon headwords (LSJ / Lewis & Short) as stem exemplars
        for pool in (self.classical, self.medieval, self.wiktionary):
            for term in pool:
                st = inflection_stem(term, self.domain)
                if len(st) >= 4 and st not in stems:
                    stems[st] = term
        self.stem_samples = stems

    def _ensure_loaded(self) -> bool:
        from rediscover.core.dict_sqlite import (
            SQLiteGlossMap,
            SQLiteKeyMap,
            SQLiteSensesMap,
            SQLiteTermSet,
            sqlite_dict_ready,
        )

        sq = sqlite_dict_ready(self.index_path, self.domain)
        if sq is not None:
            handle, meta = sq
            mt = float(meta["source_mtime"])
            if self._loaded and mt == self._mtime:
                return True
            self.sources = meta["sources"]
            self.counts = meta["counts"]
            self.classical = SQLiteTermSet(handle, self.domain, "classical")  # type: ignore[assignment]
            self.wiktionary = SQLiteTermSet(handle, self.domain, "wiktionary")  # type: ignore[assignment]
            self.medieval = SQLiteTermSet(handle, self.domain, "medieval")  # type: ignore[assignment]
            self.phonetic_samples = SQLiteKeyMap(handle, self.domain, "phonetic")  # type: ignore[assignment]
            self.glosses = SQLiteGlossMap(handle, self.domain)  # type: ignore[assignment]
            self.stem_samples = SQLiteKeyMap(handle, self.domain, "stem")  # type: ignore[assignment]
            self.senses = SQLiteSensesMap(handle, self.domain)
            self._mtime = mt
            self._loaded = True
            return True

        if not self.index_path.exists():
            return False
        mt = self.index_path.stat().st_mtime
        if self._loaded and mt == self._mtime:
            return True
        data = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.sources = data.get("sources", [])
        self.counts = data.get("counts", {})
        self.classical = set(data.get("classical", []))
        self.wiktionary = set(data.get("wiktionary", []))
        self.medieval = set(data.get("medieval", []))
        self.phonetic_samples = data.get("phonetic_samples", {})
        self.glosses = data.get("glosses", {})
        self.senses = None
        self._build_stem_index()
        self._mtime = mt
        self._loaded = True
        return True

    def stats(self) -> dict[str, Any]:
        if not self._ensure_loaded():
            return {"loaded": False, "domain": self.domain, "sources": [], "counts": {}}
        return {
            "loaded": True,
            "domain": self.domain,
            "sources": self.sources,
            "counts": self.counts,
        }

    def get_senses(self, form: str) -> list[dict[str, str]]:
        """Return all multi-source dictionary senses for a normalized classical headword."""
        if not form or not self._ensure_loaded():
            return []
        if self.senses is not None:
            res = self.senses.get_all(form)
            if res:
                return res
        g = self.glosses.get(form, "") if hasattr(self.glosses, "get") else ""
        return [{"source": "Classical Lexicon", "gloss": g}] if g else []

    def check_cluster(
        self,
        canonical_form: str,
        variant_key: str,
        variant_forms: dict[str, int] | list[str] | None = None,
        raw_surface_forms: list[str] | None = None,
    ) -> dict[str, Any]:
        """Classify a Greek or Latin cluster against LSJ / Lewis & Short + Logeion + Whitaker + Wiktionary."""
        if not self._ensure_loaded():
            return {
                "dict_status": "unchecked",
                "in_dictionaries": [],
                "wiktionary_gloss": "",
                "rasm_dict_match": "",
            }

        norm_fn = normalize_greek if self.domain == "greek_ancient" else normalize_latin
        key_fn = to_greek_phonetic_key if self.domain == "greek_ancient" else to_latin_phonetic_key
        classical_label = "LSJ" if self.domain == "greek_ancient" else "Lewis & Short"

        forms: list[str] = [canonical_form]
        if isinstance(variant_forms, dict):
            forms.extend(list(variant_forms.keys())[:8])
        elif isinstance(variant_forms, list):
            forms.extend(variant_forms[:8])
        if raw_surface_forms:
            for sf in raw_surface_forms[:6]:
                if sf and sf not in forms:
                    forms.append(sf)

        cand_norms = [norm_fn(f) for f in forms]
        cand_norms = [n for n in cand_norms if n]
        if self.domain == "latin_medieval":
            # Peel enclitics (-que / -ve / -ne / -cum) so 'quodcum', 'aquaque' resolve to their host word
            extra = [strip_latin_enclitic(n) for n in cand_norms]
            cand_norms.extend(e for e in extra if e and e not in cand_norms)

        in_classical = any(n in self.classical for n in cand_norms)
        in_wikt = any(n in self.wiktionary for n in cand_norms)
        in_med = any(n in self.medieval for n in cand_norms)

        dicts_found: list[str] = []
        if in_classical:
            dicts_found.append(classical_label)
        if in_med:
            dicts_found.append("Koine/Byzantine" if self.domain == "greek_ancient" else "Medieval/Whitaker")
        if in_wikt:
            dicts_found.append("Wiktionary")

        wgloss = ""
        for n in cand_norms:
            if n in self.glosses:
                wgloss = self.glosses[n]
                break

        lemma_match = ""
        match_type = "exact" if (in_classical or in_wikt or in_med) else ""
        if not (in_classical or in_wikt or in_med):
            # 1. Known 19th-c. OCR artifact guard (e.g. Latin 'terrain' <- 'terram', 'earn' <- 'eam')
            if self.domain == "latin_medieval":
                for n in cand_norms:
                    note = KNOWN_LATIN_OCR_ARTIFACTS.get(n)
                    if note:
                        return {
                            "dict_status": "ocr_artifact",
                            "in_dictionaries": ["known_ocr_artifact"],
                            "wiktionary_gloss": note,
                            "rasm_dict_match": "",
                            "lemma_match": "",
                            "match_type": "ocr_artifact",
                        }
                    if "rn" in n and len(n) >= 4:
                        rn_fix = n.replace("rn", "m")
                        if rn_fix in self.classical or rn_fix in self.wiktionary:
                            return {
                                "dict_status": "ocr_artifact",
                                "in_dictionaries": ["known_ocr_artifact"],
                                "wiktionary_gloss": f"Likely 19th-c. OCR artifact (m -> rn) of '{rn_fix}'",
                                "rasm_dict_match": rn_fix,
                                "lemma_match": rn_fix,
                                "match_type": "ocr_artifact",
                            }
            # 2. Fast inflection-stem match (e.g. θερμαίνειν <- θερμαίνω, λεπτότερον <- λεπτός)
            for n in cand_norms:
                st = inflection_stem(n, self.domain)
                if len(st) >= 4 and st in self.stem_samples:
                    lemma_match = self.stem_samples[st]
                    match_type = "inflection_stem"
                    break
            # 3. Official Morpheus / simplemma + classical 3rd-declension / crasis lemmatization
            if not lemma_match:
                for n in cand_norms:
                    for lem in _classical_lemma_candidates(n, self.domain):
                        if lem in self.classical or lem in self.wiktionary or lem in self.medieval:
                            lemma_match = lem
                            match_type = "lemmatizer"
                            break
                        lst = inflection_stem(lem, self.domain)
                        if len(lst) >= 4 and lst in self.stem_samples:
                            lemma_match = self.stem_samples[lst]
                            match_type = "lemmatizer"
                            break
                        # If Morpheus/lemmatizer returned a real Greek/Latin lemma whose spelling differs only
                        # phonetically from LSJ/L&S (e.g. αναμιγνυμι vs αναμειγνυμι, holusatrum vs olusatrum)
                        lpk = key_fn(lem, min_len=3)
                        if lpk and lpk in self.phonetic_samples:
                            lemma_match = self.phonetic_samples[lpk]
                            match_type = "lemmatizer_phonetic"
                            break
                    if lemma_match:
                        break
            if lemma_match:
                dicts_found.append(f"{classical_label}/Wiktionary (inflected form of {lemma_match})")
                if not wgloss:
                    wgloss = self.glosses.get(lemma_match, "")

            # 4. Concatenated multi-word classical headword lookup (e.g. 'taminia' -> 'taminiauva' = 'taminia uva')
            if not lemma_match:
                partners = _GREEK_MULTIWORD_PARTNERS if self.domain == "greek_ancient" else _LATIN_MULTIWORD_PARTNERS
                cls_prefix = getattr(self.classical, "prefix_matches", None)
                wkt_prefix = getattr(self.wiktionary, "prefix_matches", None)
                for n in cand_norms:
                    if len(n) < 5 or n in partners:
                        continue
                    if callable(cls_prefix) or callable(wkt_prefix):
                        for pfn, lbl in ((cls_prefix, classical_label), (wkt_prefix, "Wiktionary")):
                            if not callable(pfn):
                                continue
                            for hit in pfn(n, limit=8):
                                suffix = hit[len(n) :]
                                if suffix in partners:
                                    lemma_match = hit
                                    match_type = "multiword_headword"
                                    dicts_found.append(f"{lbl} (multi-word lemma: {n} + {suffix})")
                                    wgloss = self.glosses.get(hit, "")
                                    break
                            if lemma_match:
                                break
                    else:
                        for pt in partners:
                            for combo, label in ((n + pt, f"{n} + {pt}"), (pt + n, f"{pt} + {n}")):
                                if combo in self.classical or combo in self.wiktionary:
                                    lemma_match = combo
                                    match_type = "multiword_headword"
                                    dicts_found.append(f"{classical_label} (multi-word lemma: {label})")
                                    wgloss = self.glosses.get(combo, "")
                                    break
                            if lemma_match:
                                break
                    if lemma_match:
                        break

        matched_senses: list[dict[str, str]] = []
        if in_classical or in_wikt or in_med or lemma_match:
            status = "in_classical_dict"
            phon_match = ""
            for probe in ([*cand_norms, lemma_match] if lemma_match else cand_norms):
                if probe and self.senses is not None:
                    matched_senses = self.senses.get_all(probe)
                    if matched_senses:
                        break
        else:
            phon_match = self.phonetic_samples.get(variant_key, "")
            if not phon_match and cand_norms:
                pk = key_fn(cand_norms[0], min_len=3)
                if pk:
                    phon_match = self.phonetic_samples.get(pk, "")
            if phon_match and not wgloss:
                wgloss = self.glosses.get(phon_match, "")
            if phon_match:
                status = "unrecorded_variant"
                match_type = "phonetic_key"
            elif self.domain == "greek_ancient" and cand_norms and len(cand_norms[0]) >= 5:
                # 5. Detect systematic missing-sigma edition/OCR artifact (e.g., εμπροθεν -> εμπροσθεν, μαλιτα -> μαλιστα)
                w0 = cand_norms[0]
                morph_gr = _get_morpheus_greek_map()
                sigma_fix = ""
                for idx in range(len(w0) + 1):
                    cand = w0[:idx] + "σ" + w0[idx:]
                    if cand in self.classical or cand in self.wiktionary or cand in morph_gr:
                        sigma_fix = cand
                        break
                if sigma_fix:
                    fix_lemma = morph_gr.get(sigma_fix, sigma_fix) if hasattr(morph_gr, "get") else sigma_fix
                    fix_gloss = self.glosses.get(sigma_fix, "") or self.glosses.get(fix_lemma, "")
                    return {
                        "dict_status": "ocr_artifact",
                        "in_dictionaries": ["missing_sigma_ocr_artifact"],
                        "wiktionary_gloss": f"Missing-sigma edition/OCR artifact of '{sigma_fix}'" + (f" ({fix_gloss})" if fix_gloss else ""),
                        "rasm_dict_match": sigma_fix,
                        "lemma_match": fix_lemma,
                        "match_type": "missing_sigma_ocr",
                    }
                status = "unattested"
                match_type = "none"
            else:
                status = "unattested"
                match_type = "none"

        out: dict[str, Any] = {
            "dict_status": status,
            "in_dictionaries": dicts_found,
            "wiktionary_gloss": wgloss,
            "rasm_dict_match": phon_match,
            "lemma_match": lemma_match,
            "match_type": match_type,
        }
        if matched_senses:
            out["dict_senses"] = matched_senses[:5]
        return out
