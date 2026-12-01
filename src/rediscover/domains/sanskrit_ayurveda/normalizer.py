"""IAST Sanskrit normalizer, SLP1->IAST converter, Prakrit/manuscript phonetic keyer, and DCS CoNLL-U parser."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

from rediscover.core.models import DocumentRecord, PassageRecord

# Match IAST Sanskrit letters (ASCII + standard IAST diacritics)
SANSKRIT_WORD_RE = re.compile(r"[a-zA-ZāīūṛṝḷḹṅñṭḍṇśṣṃṁḥĀĪŪṚṜḶḸṄÑṬḌṆŚṢṂḤ]{2,}")

# High-frequency grammatical particles, pronouns, numerals, preverbs & ultra-common verbs in Classical Sanskrit
SANSKRIT_STOPWORDS: set[str] = {
    "ca", "vā", "tu", "hi", "iti", "eva", "api", "atha", "tathā", "yathā", "evaṃ", "evam",
    "na", "mā", "no", "ced", "yadi", "tatra", "yatra", "atra", "kutra", "sarvatra",
    "tad", "yad", "idam", "etad", "adas", "kim", "ka", "sa", "sā", "tat", "tasya", "tasyāḥ",
    "teṣām", "tatra", "tena", "tasmāt", "tasmin", "tān", "tāḥ", "tāni", "ya", "yo", "yā",
    "ayam", "iyam", "asya", "asmin", "anena", "eṣa", "eṣā", "etat", "sva", "svayam",
    "aham", "tvam", "vayam", "yūyam", "mad", "tvad", "asmad", "yuṣmad", "anya", "apara",
    "sarva", "viśva", "ubha", "ubhaya", "eka", "dvi", "tri", "catur", "pañca", "pañcan",
    "ṣaṣ", "sapta", "saptan", "aṣṭa", "aṣṭan", "nava", "navan", "daśa", "daśan", "śata", "sahasra",
    "prathama", "dvitīya", "tṛtīya", "caturtha", "pañcama", "ṣaṣṭha", "saptama", "aṣṭama",
    "as", "bhū", "kṛ", "dā", "gam", "i", "vac", "brū", "vad", "paś", "dṛś", "jñā", "śru",
    "sthā", "yā", "āp", "labh", "grah", "dhṛ", "nī", "hṛ", "pat", "car", "vṛt", "jan",
    "han", "bhuj", "pā", "kṣip", "muc", "yuj", "vid", "man", "cint", "smṛ", "icch", "iṣ",
    "śak", "arh", "bhavati", "bhavet", "syāt", "asti", "santi", "kuryāt", "kṛtvā", "ukta",
    "prokta", "kathita", "smṛta", "jñeya", "vidhi", "vidhāna", "nāma", "nāman", "guṇa",
    "doṣa", "roga", "vyādhi", "rasa", "vīrya", "vipāka", "prabhāva", "karma", "karman",
    "prati", "anu", "upa", "pari", "sam", "ava", "nir", "nis", "dur", "dus", "ati", "adhi",
    "abhi", "ud", "ut", "pra", "parā", "vi", "ā", "ni", "su", "saha", "vinā", "antareṇa",
    "pūrva", "paścāt", "anantara", "ūrdhva", "adhas", "madhya", "anta", "ādi", "ādiṣu",
    "ityādi", "tadvat", "punaḥ", "punar", "sadā", "nitya", "nityam", "kāla", "samaya",
    "bahu", "alpa", "mahat", "mahā", "laghu", "guru", "śīta", "uṣṇa", "tīkṣṇa", "mṛdu",
    "snigdha", "rūkṣa", "sūkṣma", "sthūla", "sama", "viṣama", "adhika", "hīna", "yukta",
    "saṃyukta", "miśra", "miśrita", "hita", "ahita", "śasta", "praśasta", "uttama", "vara",
    "nara", "puruṣa", "strī", "bāla", "vṛddha", "śarīra", "deha", "aṅga", "dina", "rātri",
    "māsa", "varṣa", "pala", "karṣa", "kuḍava", "prastha", "droṇa", "bhāga", "mātra", "mātrā",
    "jala", "toya", "vāri", "udaka", "paya", "payas", "kṣīra", "dugdha", "ghṛta", "sarpi",
    "sarpis", "taila", "madhu", "kṣaudra", "guḍa", "śarkarā", "lavaṇa", "saindhava",
    "cūrṇa", "kvātha", "kaṣāya", "kalka", "lepa", "taila", "ghṛta", "vaṭī", "guṭikā", "pāna",
}

# Exact SLP1 -> IAST mapping (used by Cologne Digital Sanskrit Dictionaries: MW, Apte, PW)
_SLP1_TO_IAST: dict[str, str] = {
    "a": "a", "A": "ā", "i": "i", "I": "ī", "u": "u", "U": "ū",
    "f": "ṛ", "F": "ṝ", "x": "ḷ", "X": "ḹ",
    "e": "e", "E": "ai", "o": "o", "O": "au",
    "M": "ṃ", "H": "ḥ", "~": "̃",
    "k": "k", "K": "kh", "g": "g", "G": "gh", "N": "ṅ",
    "c": "c", "C": "ch", "j": "j", "J": "jh", "Y": "ñ",
    "w": "ṭ", "W": "ṭh", "q": "ḍ", "Q": "ḍh", "R": "ṇ",
    "t": "t", "T": "th", "d": "d", "D": "dh", "n": "n",
    "p": "p", "P": "ph", "b": "b", "B": "bh", "m": "m",
    "y": "y", "r": "r", "l": "l", "v": "v", "L": "ḷ", "|": "ḷh",
    "S": "ś", "z": "ṣ", "s": "s", "h": "h",
    "'": "",
}


def slp1_to_iast(slp1: str) -> str:
    """Convert Cologne SLP1 ASCII transliteration (e.g., 'harItakI', 'aSvaganDA') to IAST."""
    out: list[str] = []
    for ch in slp1 or "":
        if ch in _SLP1_TO_IAST:
            out.append(_SLP1_TO_IAST[ch])
        elif ch in "-/\\^":
            continue
    return "".join(out)


def normalize_sanskrit(text: str) -> str:
    """Normalize IAST Sanskrit token: NFC, lowercase, unify anusvara (ṁ->ṃ), keep IAST letters."""
    s = unicodedata.normalize("NFC", (text or "").strip()).lower()
    s = s.replace("ṁ", "ṃ")
    return "".join(ch for ch in s if ch in "abcdefghijklmnopqrstuvwxyzāīūṛṝḷḹṅñṭḍṇśṣṃḥ")


def to_sanskrit_phonetic_key(word: str, min_len: int = 4) -> str | None:
    """Sanskrit/Prakrit manuscript orthographic phonetic key (analog of Arabic rasm & Greek iotacism).

    Unifies authentic Indian scribal & Prakrit spelling drift:
      - Labial merger: v <-> b (vibhītaka == bibhītaka, vṛhatī == bṛhatī)
      - Sibilant merger: ś, ṣ -> s (śuṇṭhī == suṇṭhī, kuṣṭha == kuśṭha)
      - Retroflex/dental & nasal unification: ṭ->t, ḍ->d, ṇ/ṅ/ñ->n, ṃ->m
      - Vowel length neutralization: ā->a, ī->i, ū->u, ṛ/ṝ->ri, ḷ/ḹ->l
      - Strip final visarga ḥ and collapse doubled consonants
    """
    norm = normalize_sanskrit(word)
    if len(norm) < min_len:
        return None
    s = norm.rstrip("ḥ")
    repl = {
        "ā": "a", "ī": "i", "ū": "u", "ṛ": "ri", "ṝ": "ri", "ḷ": "l", "ḹ": "l",
        "ś": "s", "ṣ": "s", "ṭ": "t", "ḍ": "d", "ṇ": "n", "ṅ": "n", "ñ": "n",
        "ṃ": "m", "ḥ": "", "v": "b",
    }
    mapped = "".join(repl.get(ch, ch) for ch in s)
    # Collapse doubled characters (e.g. pippalī == pipalī, kakkola == kakola)
    collapsed: list[str] = []
    for ch in mapped:
        if not collapsed or collapsed[-1] != ch:
            collapsed.append(ch)
    key = "".join(collapsed)
    return key if len(key) >= min_len else None


def is_known_sanskrit(normalized_token: str, reference_vocab: set[str]) -> bool:
    if len(normalized_token) < 4:
        return True
    if normalized_token in SANSKRIT_STOPWORDS:
        return True
    if normalized_token in reference_vocab:
        return True
    return False


def parse_sanskrit_conllu_file(
    path: Path, metadata: dict[str, Any] | None = None
) -> tuple[DocumentRecord, list[PassageRecord]]:
    """Parse Digital Corpus of Sanskrit (DCS) CoNLL-U or plain IAST Sanskrit text into passages.

    For CoNLL-U files, extracts the pre-sandhi-split, pre-lemmatized Column-3 IAST lemmas
    per sentence (skipping multi-word range rows like `4-6` and punctuation), giving
    100% sandhi-free, compound-split passages with crisp medical/botanical context.
    """
    meta = metadata or {}
    raw = path.read_text(encoding="utf-8", errors="replace")

    doc_id = meta.get("doc_id") or path.stem
    title = meta.get("title") or path.stem
    author = meta.get("author") or ""
    date_ce = meta.get("date_ah")  # Integer CE/BCE year
    region = meta.get("region") or "India"
    genre = meta.get("genre") or "ayurveda"
    source_type = meta.get("source_type") or "dcs_sanskrit"

    passages: list[PassageRecord] = []

    if path.suffix.lower() == ".conllu":
        sentences: list[str] = []
        cur_lemmas: list[str] = []
        cur_chapter = ""
        for line in raw.splitlines():
            sline = line.strip()
            if not sline:
                if len(cur_lemmas) >= 3:
                    sentences.append(" ".join(cur_lemmas))
                cur_lemmas = []
                continue
            if sline.startswith("#"):
                if sline.startswith("## chapter:"):
                    cur_chapter = sline.split(":", 1)[1].strip()
                continue
            cols = sline.split("\t")
            if len(cols) < 4:
                continue
            tok_id = cols[0]
            if "-" in tok_id or "." in tok_id:
                # Skip multi-word sandhi surface span rows (the split rows immediately follow!)
                continue
            upos = cols[3]
            if upos in {"PUNCT", "SYM", "X"}:
                continue
            lemma = cols[2].strip() if cols[2] and cols[2] != "_" else cols[1].strip()
            # Clean occasional DCS numeric disambiguators or hyphens
            lemma = lemma.strip("-_ ")
            if lemma and SANSKRIT_WORD_RE.search(lemma):
                cur_lemmas.append(lemma)
        if len(cur_lemmas) >= 3:
            sentences.append(" ".join(cur_lemmas))

        # Pack sentences into ~900-1400 char passages for rich recipe/guild co-occurrence context
        buf: list[str] = []
        buf_len = 0
        for sent in sentences:
            buf.append(sent)
            buf_len += len(sent) + 2
            if buf_len >= 1000:
                passages.append(PassageRecord(seq_idx=len(passages), raw_text=". ".join(buf) + "."))
                buf, buf_len = [], 0
        if buf:
            passages.append(PassageRecord(seq_idx=len(passages), raw_text=". ".join(buf) + "."))
    else:
        for para in re.split(r"\n\s*\n", raw):
            pt = " ".join(para.split()).strip()
            if len(SANSKRIT_WORD_RE.findall(pt)) >= 4:
                passages.append(PassageRecord(seq_idx=len(passages), raw_text=pt))

    doc = DocumentRecord(
        doc_id=doc_id,
        uri=meta.get("uri") or f"dcs:{doc_id}",
        title=title,
        author=author,
        date_ah=int(date_ce) if date_ce is not None and str(date_ce).lstrip("-").isdigit() else None,
        region=region,
        genre=genre,
        domain="sanskrit_ayurveda",
        source_type=source_type,
        metadata={k: v for k, v in meta.items() if k not in {"doc_id", "title", "author"}},
    )
    return doc, passages
