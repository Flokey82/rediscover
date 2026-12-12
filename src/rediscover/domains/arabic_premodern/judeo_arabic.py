"""Judaeo-Arabic (Hebrew-script medieval Arabic) -> Arabic rasm bridge & PGP Geniza loader.

Allows 10th-13th century Cairo Genizah medical prescriptions, apothecary inventories, and
India-trade merchant letters (written in Hebrew script) to map directly into the exact same
dotless Arabic rasm network as OpenITI Arabic treatises.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import httpx

PGP_METADATA_CSV_URL = "https://raw.githubusercontent.com/princetongenizalab/pgp-metadata/main/data/documents.csv"
PGP_TEXT_ZIP_URL = "https://github.com/princetongenizalab/pgp-text/archive/refs/heads/main.zip"
PGP_MEDICAL_RE = re.compile(
    r"\b(?:medicine|medical|prescription|prescriptions|pharmac|materia medica|druggist|apothecary|"
    r"recipe|recipes|remedy|remedies|herbal|botan|potion|ointment|eye salve|salve|laxative|"
    r"spice|spices|aromatics|camphor|saffron|myrobalan|scammony|aloes|incense|musk|ambergris|"
    r"ginger|cinnamon|pepper|gum arabic|lac|brazilwood|indigo|sugar|honey|physician|doctor|"
    r"cloves|nutmeg|cardamom|coriander|cumin|frankincense|myrrh|mastic|resin|perfume|"
    r"india trade|indian ocean|aden|malabar|silk|flax|coral|pearls|kohl|alum|borax|mercury|"
    r"sulfur|arsenic|vitriol|verdigris|cinnabar|wax|olive oil|sesame|rosewater|syrup|electuary)\b",
    re.I,
)

HEBREW_WORD_RE = re.compile(r"[\u05d0-\u05ea][\u0591-\u05c7\u05d0-\u05ea\"']*")
HEBREW_DIACRITICS_RE = re.compile(r"[\u0591-\u05c7\"']")

# Standard Judaeo-Arabic Hebrew -> Arabic positional dotless rasm mapping
# Captures both classical dotted Judaeo-Arabic and undotted everyday Genizah cursive:
#   א -> ا | ב -> ٮ | ג,ח,כ -> ح | ד -> د | ה -> ه | ו -> و | ז,ר -> ر
#   ט -> ط | י -> ٮ (final ى) | ל -> ل | מ,ם -> م | נ -> ٮ (final ں)
#   ס,ש -> س | ע -> ع | פ,ף,ק -> ڡ | צ,ץ -> ص | ת -> ٮ
HEBREW_TO_RASM_NONFINAL: dict[str, str] = {
    "א": "ا",
    "ב": "ٮ",
    "ג": "ح",
    "ד": "د",
    "ה": "ه",
    "ו": "و",
    "ז": "ر",
    "ח": "ح",
    "ט": "ط",
    "י": "ٮ",
    "כ": "ح",
    "ך": "ح",
    "ל": "ل",
    "מ": "م",
    "ם": "م",
    "נ": "ٮ",
    "ן": "ٮ",
    "ס": "س",
    "ע": "ع",
    "פ": "ڡ",
    "ף": "ڡ",
    "צ": "ص",
    "ץ": "ص",
    "ק": "ڡ",
    "ר": "ر",
    "ש": "س",
    "ת": "ٮ",
}

HEBREW_TO_RASM_FINAL: dict[str, str] = {
    "נ": "ں",
    "ן": "ں",
    "י": "ى",
}

# Approximate Judaeo-Arabic -> Arabic normalized letter table (for vocabulary & romanization)
HEBREW_TO_ARABIC_APPROX: dict[str, str] = {
    "א": "ا",
    "ב": "ب",
    "ג": "ج",
    "ד": "د",
    "ה": "ه",
    "ו": "و",
    "ז": "ز",
    "ח": "ح",
    "ט": "ط",
    "י": "ي",
    "כ": "ك",
    "ך": "ك",
    "ל": "ل",
    "מ": "م",
    "ם": "م",
    "נ": "ن",
    "ן": "ن",
    "ס": "س",
    "ע": "ع",
    "פ": "ف",
    "ף": "ف",
    "צ": "ص",
    "ץ": "ص",
    "ק": "ق",
    "ר": "ر",
    "ש": "ش",
    "ת": "ت",
}

HEBREW_PROCLITICS_DEFINITE: tuple[str, ...] = ("ואל", "באל", "לאל", "פאל", "כאל", "לל", "אל")

# Hebrew grammatical prefixes (for detecting pure Hebrew/Aramaic code-switching in Genizah texts)
HEBREW_GRAMMATICAL_PREFIXES: tuple[str, ...] = (
    "וה", "וב", "ול", "וכ", "ומ", "וש", "בה", "לה", "מה", "שה",
    "ה", "ו", "ב", "ל", "כ", "מ", "ש",
)

# Common Medieval Hebrew epistolary / rabbinic / community terms frequent in Cairo Genizah letters
# (code-switched Hebrew inside Judaeo-Arabic documents — NOT unattested Arabic medical vocabulary)
GENIZAH_HEBREW_COMMON: frozenset[str] = frozenset(
    {
        "ישראל", "הכהן", "כהן", "הלוי", "לוי", "רבינו", "רבי", "רבנו", "שלום", "השלום",
        "אריכות", "דרישות", "הנכבד", "הרופא", "רופא", "שטרות", "שטר", "שלומו", "שלומך",
        "שלומם", "גדולתך", "הזקן", "הנבון", "התלמידים", "תלמידים", "הבוטח", "הותיק",
        "נהוראי", "אברהם", "יצחק", "יעקב", "משה", "אהרן", "דוד", "שלמה", "יוסף", "שמואל",
        "יהודה", "חיים", "מבורך", "סעדיה", "שמריה", "ישועה", "נחמיה", "ברוך", "אפרים",
        "התמורה", "הגיעו", "עכשיו", "ביקשתי", "שלחתי", "שולח", "לעשות", "עזרתו",
        "אדוני", "אדוננו", "מרי", "מרנא", "רבנא", "ישמרהו", "ישמרם", "זכרונו", "לברכה",
        "שמחת", "חג", "פסח", "שבת", "תורה", "תלמוד", "תהלים", "קהל", "הקהל", "בית",
        "דין", "הדיין", "דיין", "פרנס", "הפרנס", "חבר", "החבר", "ישיבה", "הישיבה",
        "מכתב", "איגרת", "שאלה", "תשובה", "כתובה", "גט", "עדים", "נאמן", "שליח",
        "ממון", "דינרים", "דינר", "זהובים", "כסף", "שבועה", "נדבה", "צדקה", "הקדש",
        "בשמך", "רחמנא", "ירושלים", "מצרים", "אלכסנדריה", "דמשק", "פוסטאט",
        # Standard Cairo Genizah Aramaic & Hebrew legal deed / epistolary formulas
        "מעכשיו", "דכתיב", "מרנו", "מרינו", "דכרו", "דזכואתא", "דזכוותא", "המובהק",
        "יקצק", "יאמולאי", "קנין", "קניין", "שריר", "וקיים", "דנן", "קדם", "בידנא",
        "מילתא", "אית", "לית", "האי", "דלא", "לעלם", "בכל", "דמי", "זכותא",
    }
)

# Modern Israeli Hebrew scholarly translation cues (used by Moshe Gil / Goitein / Friedman translations in PGP)
_MODERN_HEBREW_TRANSLATION_CUES: tuple[str, ...] = (
    "אני כותב לך", "כבר פירטתי", "אקווה ש", "בבקשה", "שהשאיר", "את החשבון",
    "אדוני ורבי הנכבד", "ייתן לך אלוהים", "הגיעו אלי", "עכשיו ", "ביקשתי מ",
    "שלחתי לך", "לאחר ש", "מפני ש", "כאשר ", "אשר ", "של ה", "את ה",
)

_EDITORIAL_ASCII_WORDS: frozenset[str] = frozenset(
    {
        "recto", "verso", "margin", "right", "left", "top", "bottom", "folio", "page",
        "line", "lines", "col", "column", "end", "note", "notes", "arabic", "hebrew",
        "judaeo", "judeo", "aramaic", "ms", "ts", "pgp", "pgpid", "ena", "bodl", "cul",
        "add", "or", "per", "dk", "aiu", "moss", "halper", "verso", "recto", "address",
    }
)

_SIMPLEMMA_HE_DICT: set[str] | None = None
_HEBREW_ARABIC_APPROX_KNOWN: set[str] | None = None


def _get_hebrew_lexicon() -> tuple[set[str], set[str]]:
    """Lazy-load official Hebrew lexicon via `simplemma` (105k+ forms) + Genizah rabbinic common terms.

    Returns (hebrew_script_known, arabic_approx_transliterated_known).
    """
    global _SIMPLEMMA_HE_DICT, _HEBREW_ARABIC_APPROX_KNOWN
    if _SIMPLEMMA_HE_DICT is not None and _HEBREW_ARABIC_APPROX_KNOWN is not None:
        return _SIMPLEMMA_HE_DICT, _HEBREW_ARABIC_APPROX_KNOWN

    heb_known: set[str] = set(GENIZAH_HEBREW_COMMON)
    try:
        from simplemma.strategies.dictionaries.dictionary_factory import DefaultDictionaryFactory

        raw_dict = DefaultDictionaryFactory().get_dictionary("he")
        for form, lemma in raw_dict.items():
            nf = normalize_judeo_arabic(form)
            if len(nf) >= 2:
                heb_known.add(nf)
            nl = normalize_judeo_arabic(lemma)
            if len(nl) >= 2:
                heb_known.add(nl)
    except Exception:
        pass

    # Precompute Arabic-approx equivalents ONLY for Hebrew words that don't start with Arabic definite אל
    # (so real Judaeo-Arabic loanwords written in Hebrew never collide, while pure Hebrew code-switches match)
    approx_known: set[str] = set()
    for hw in heb_known:
        if len(hw) >= 3 and not hw.startswith("אל"):
            ap = judeo_arabic_to_arabic_approx(hw)
            if len(ap) >= 3:
                approx_known.add(ap)
                # Also add common Hebrew definite-article ה- prefixed form (e.g. כהן -> הכהן -> هكهن)
                if not hw.startswith("ה"):
                    approx_known.add("ه" + ap)

    _SIMPLEMMA_HE_DICT = heb_known
    _HEBREW_ARABIC_APPROX_KNOWN = approx_known
    return heb_known, approx_known


def is_known_hebrew_word(token: str) -> bool:
    """Return True if a Hebrew-script token is ordinary Hebrew/Aramaic (not an unattested Arabic term)."""
    if not token or not is_hebrew_script(token):
        return False
    cleaned = normalize_judeo_arabic(token)
    if len(cleaned) < 2:
        return True
    # Judaeo-Arabic definite article אל- is strongly Arabic, not Hebrew (except Hebrew words like אללה/אלכסנדריה)
    if cleaned.startswith(("ואל", "באל", "לאל", "פאל", "כאל", "אל")) and cleaned not in GENIZAH_HEBREW_COMMON:
        return False
    heb_known, _ = _get_hebrew_lexicon()
    if cleaned in heb_known:
        return True
    for pref in HEBREW_GRAMMATICAL_PREFIXES:
        if cleaned.startswith(pref) and len(cleaned) - len(pref) >= 3:
            stem = cleaned[len(pref) :]
            if stem in heb_known:
                return True
    try:
        import simplemma

        lem = normalize_judeo_arabic(simplemma.lemmatize(cleaned, lang="he"))
        if lem and lem != cleaned and lem in heb_known:
            return True
    except Exception:
        pass
    return False


def is_known_hebrew_transliterated(arabic_approx_token: str) -> bool:
    """Check whether an Arabic-approx normalized token matches an ordinary Hebrew/Genizah epistolary word."""
    if not arabic_approx_token or len(arabic_approx_token) < 3:
        return False
    _, approx_known = _get_hebrew_lexicon()
    return arabic_approx_token in approx_known


def is_likely_translation_text(text: str) -> bool:
    """Detect English, French, German, or Modern Israeli Hebrew scholarly translations inside PGP dumps.

    Prevents modern scholarly translations from being ingested as medieval primary-source witnesses.
    """
    if not text or len(text.strip()) < 20:
        return True
    sample = text[:4000]
    heb_ar_chars = len(re.findall(r"[\u0590-\u05FF\u0600-\u06FF]", sample))
    ascii_words = [
        w.lower()
        for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]{3,}", sample)
        if w.lower() not in _EDITORIAL_ASCII_WORDS
    ]
    # 1. English / French / German translation (lots of Latin words, very little Hebrew/Arabic script)
    if len(ascii_words) >= 12 and (heb_ar_chars < 40 or len(ascii_words) * 4 > heb_ar_chars):
        return True

    # 2. Modern Israeli Hebrew scholarly translation vs. genuine Medieval Judaeo-Arabic transcription:
    # Genuine Judaeo-Arabic has high density of Arabic definite article אל- and Arabic particles (פי, מן, עלי, אן, קד, הו).
    # Modern Hebrew translations have modern Hebrew syntax (של, את ה-, אני כותב לך, אדוני, כבר, אקווה) and near-zero אל-.
    heb_words = HEBREW_WORD_RE.findall(sample)
    if len(heb_words) >= 12:
        ja_article_hits = sum(
            1 for w in heb_words if normalize_judeo_arabic(w).startswith(("אל", "ואל", "באל", "לאל", "פאל"))
        )
        ja_particle_hits = sum(
            1 for w in heb_words if normalize_judeo_arabic(w) in {"פי", "מן", "עלי", "אן", "קד", "הו", "הי", "אלי", "מא", "לאן", "וקד", "פאן", "אלדי", "אלתי"}
        )
        mod_cue_hits = sum(1 for cue in _MODERN_HEBREW_TRANSLATION_CUES if cue in sample)
        # Modern Hebrew uses commas/periods heavily with modern syntax and lacks Judaeo-Arabic אל-/פי/עלי
        punct_density = (sample.count(",") + sample.count(".")) / max(1, len(heb_words))
        if mod_cue_hits >= 2 and (ja_article_hits + ja_particle_hits) <= 2:
            return True
        if mod_cue_hits >= 1 and punct_density >= 0.08 and (ja_article_hits + ja_particle_hits) == 0:
            return True
        # Check for high rate of Modern Hebrew function words (את, של, הוא, היא, זה, לא, עם, כדי, כי) with 0 Judaeo-Arabic cues
        mod_func = sum(
            1 for w in heb_words if normalize_judeo_arabic(w) in {"את", "של", "שלי", "שלך", "שלו", "שלהם", "הזה", "הזאת", "אשר", "כאשר", "אבל", "כדי", "עכשיו", "כבר", "בבקשה", "אדוני"}
        )
        if mod_func >= 4 and (mod_func / len(heb_words)) >= 0.07 and (ja_article_hits + ja_particle_hits) <= 1:
            return True

    return False


def is_hebrew_script(token: str) -> bool:
    return any("\u05d0" <= ch <= "\u05ea" for ch in token)


def normalize_judeo_arabic(token: str) -> str:
    """Strip Hebrew niqqud/cantillation/geresh and return clean Hebrew-script token."""
    return HEBREW_DIACRITICS_RE.sub("", token)


def judeo_arabic_to_arabic_approx(token: str) -> str:
    """Transliterate Hebrew-script Judaeo-Arabic into approximate normalized Arabic letters."""
    cleaned = normalize_judeo_arabic(token)
    return "".join(HEBREW_TO_ARABIC_APPROX.get(ch, ch) for ch in cleaned)


def strip_judeo_arabic_clitics(token: str) -> str:
    cleaned = normalize_judeo_arabic(token)
    for pref in HEBREW_PROCLITICS_DEFINITE:
        if cleaned.startswith(pref) and len(cleaned) - len(pref) >= 3:
            return cleaned[len(pref) :]
    return cleaned


def judeo_arabic_to_rasm(token: str, positional: bool = True, min_len: int = 4) -> str | None:
    """Map a Hebrew-script Judaeo-Arabic word directly to its positional dotless Arabic rasm."""
    cleaned = strip_judeo_arabic_clitics(token)
    if not cleaned:
        return None
    chars: list[str] = []
    last_idx = len(cleaned) - 1
    for i, ch in enumerate(cleaned):
        if positional and i == last_idx and ch in HEBREW_TO_RASM_FINAL:
            mapped = HEBREW_TO_RASM_FINAL[ch]
        else:
            mapped = HEBREW_TO_RASM_NONFINAL.get(ch, "")
        if mapped:
            chars.append(mapped)
    skeleton = "".join(chars)
    if len(skeleton) < min_len:
        return None
    return skeleton


def export_pgp_csv_to_corpus(
    pgp_csv_path: Path,
    out_dir: Path,
    keywords: tuple[str, ...] = ("medicine", "medical", "prescription", "drug", "materia medica", "recipe", "spice", "pharmac"),
    max_docs: int = 200,
) -> list[Path]:
    """Convert Princeton Geniza Project (PGP) CSV/TSV export rows matching medical/trade tags into Rediscover texts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pgp_csv_path.read_text(encoding="utf-8", errors="replace")
    delim = "\t" if "\t" in (raw.splitlines()[0] if raw else "") else ","
    reader = csv.DictReader(raw.splitlines(), delimiter=delim)

    written: list[Path] = []
    for row in reader:
        text = (row.get("transcription") or row.get("text") or "").strip()
        if len(text) < 30:
            continue
        desc = " ".join(
            str(row.get(k) or "") for k in ("description", "tags", "type", "shelfmark", "title")
        ).lower()
        if keywords and not any(kw in desc for kw in keywords):
            continue
        pgpid = str(row.get("pgpid") or row.get("id") or len(written) + 1)
        shelfmark = str(row.get("shelfmark") or f"PGP_{pgpid}").strip()
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"PGP_{pgpid}_{shelfmark}")[:80]
        dest = out_dir / f"{safe_id}.mARkdown"
        header = (
            "#OpenITI#\n"
            f"#META# Title :: {shelfmark}\n"
            f"#META# Author :: Cairo Genizah ({row.get('type') or 'prescription'})\n"
            f"#META# Region :: Misr_Fustat\n"
            f"#META# SourceType :: genizah_pgp\n"
            "#META#Header#End#\n"
        )
        dest.write_text(header + text + "\n", encoding="utf-8")
        written.append(dest)
        if len(written) >= max_docs:
            break
    return written


def _ce_year_to_ah(date_str: str) -> int | None:
    """Convert an approximate CE year (e.g. '1050' or '11th century') to approximate Hijri year AH."""
    m = re.search(r"\b(9\d{2}|1[0-5]\d{2})\b", date_str or "")
    if not m:
        return None
    ce = int(m.group(1))
    return max(1, int(round((ce - 622) * 33 / 32)))


def fetch_pgp_genizah_medical(
    cache_dir: Path,
    out_dir: Path,
    max_docs: int = 250,
    force: bool = False,
    clean_stale: bool = True,
) -> dict[str, Any]:
    """Download official Princeton Geniza Project metadata + transcriptions and extract medical/spice docs.

    Strictly filters to PRIMARY TRANSCRIPTIONS (`*transcription*.txt`), rejecting scholarly English,
    French, and Modern Hebrew translations so only authentic medieval witnesses enter the corpus.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_csv = cache_dir / "documents.csv"
    text_zip = cache_dir / "pgp-text-main.zip"

    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        if force or not meta_csv.exists():
            r = client.get(PGP_METADATA_CSV_URL)
            r.raise_for_status()
            meta_csv.write_bytes(r.content)
        if force or not text_zip.exists():
            with client.stream("GET", PGP_TEXT_ZIP_URL) as r:
                r.raise_for_status()
                with text_zip.open("wb") as fh:
                    for chunk in r.iter_bytes(chunk_size=1 << 16):
                        fh.write(chunk)

    # Filter PGP metadata for transcribed Judaeo-Arabic / Arabic medical, prescription, & spice-trade docs
    selected: dict[str, dict[str, str]] = {}
    with meta_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if (row.get("has_transcription") or "").strip().upper() != "Y":
                continue
            langs = f"{row.get('languages_primary', '')} {row.get('languages_secondary', '')}".lower()
            if "arabic" not in langs and "judaeo" not in langs:
                continue
            haystack = " ".join(
                row.get(k, "") for k in ("type", "tags", "description", "shelfmark")
            )
            if not PGP_MEDICAL_RE.search(haystack):
                continue
            pgpid = (row.get("pgpid") or "").strip()
            if pgpid:
                selected[pgpid] = row

    # Extract ONLY primary .txt transcriptions (NEVER scholarly translations!) from the zip archive
    texts_by_pgpid: dict[str, str] = {}
    skipped_translations = 0
    with zipfile.ZipFile(text_zip, "r") as zf:
        for name in zf.namelist():
            low_name = name.lower()
            if not low_name.endswith(".txt"):
                continue
            if "translation" in low_name or "transcription" not in low_name:
                continue
            # Format: pgp-text-main/00000/444/PGPID444_..._transcription.txt
            parts = name.split("/")
            if len(parts) < 4:
                continue
            pid = parts[-2]
            if pid not in selected:
                continue
            txt = zf.read(name).decode("utf-8", errors="replace").strip()
            if len(txt) < 35:
                continue
            if is_likely_translation_text(txt):
                skipped_translations += 1
                continue
            # Keep longest genuine primary transcription if multiple editions exist for the same PGPID
            if pid not in texts_by_pgpid or len(txt) > len(texts_by_pgpid[pid]):
                texts_by_pgpid[pid] = txt

    # Remove previously leaked PGP files (e.g. translations from earlier buggy runs) before writing clean set
    removed_stale = 0
    if clean_stale:
        for old_pf in out_dir.glob("PGP*.mARkdown"):
            try:
                old_pf.unlink()
                removed_stale += 1
            except OSError:
                pass

    written: list[Path] = []
    # Sort by length descending so richest prescriptions & spice-trade lists come first
    ranked_pids = sorted(texts_by_pgpid.keys(), key=lambda p: -len(texts_by_pgpid[p]))[:max_docs]
    for pid in ranked_pids:
        row = selected[pid]
        shelfmark = (row.get("shelfmark") or f"PGP_{pid}").strip()
        doc_type = (row.get("type") or "Genizah").strip()
        origin = (row.get("origin") or row.get("location") or "Misr_Fustat").strip()
        date_str = row.get("doc_date_standard") or row.get("inferred_date_standard") or row.get("description") or ""
        date_ah = _ce_year_to_ah(date_str)
        iiif_url = (row.get("iiif_urls") or "").split(";")[0].strip()

        safe_shelf = re.sub(r"[^A-Za-z0-9]+", "", shelfmark)[:24]
        doc_id = f"PGP{pid}_{safe_shelf}" if safe_shelf else f"PGP{pid}"
        dest = out_dir / f"{doc_id}__PGP{pid}.mARkdown"
        header_lines = [
            "#OpenITI#",
            f"#META# Title :: {shelfmark} (PGPID {pid})",
            f"#META# Author :: Cairo Genizah — {doc_type}",
            f"#META# Region :: {origin or 'Misr_Fustat'}",
            f"#META# Genre :: {row.get('tags') or doc_type}",
            "#META# SourceType :: genizah_pgp",
        ]
        if date_ah:
            header_lines.append(f"#META# DateAH :: {date_ah}")
        if iiif_url:
            header_lines.append(f"#META# IIIF :: {iiif_url}")
        header_lines.append("#META#Header#End#")
        dest.write_text("\n".join(header_lines) + "\n" + texts_by_pgpid[pid] + "\n", encoding="utf-8")
        written.append(dest)

    return {
        "metadata_matches": len(selected),
        "transcriptions_found": len(texts_by_pgpid),
        "skipped_translations": skipped_translations,
        "removed_stale": removed_stale,
        "exported_docs": len(written),
        "out_dir": str(out_dir),
    }
