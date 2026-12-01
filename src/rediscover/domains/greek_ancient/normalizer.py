"""Polytonic Greek normalizer, Byzantine/papyrological iotacism phonetic keyer, Latin romanizer, and TEI/EpiDoc parser."""

from __future__ import annotations

import re
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from rediscover.core.models import DocumentRecord, PassageRecord

# Match Greek letters (monotonic + polytonic Extended Greek block U+1F00-U+1FFF)
GREEK_WORD_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]{2,}")

# High-frequency Ancient/Koine Greek grammatical stopwords & function words
GREEK_STOPWORDS: set[str] = {
    "και", "δε", "τε", "γαρ", "μεν", "ουν", "αλλα", "αλλ", "ου", "ουκ", "ουχ", "μη",
    "ο", "η", "το", "οι", "αι", "τα", "του", "τησ", "των", "τω", "τη", "τοισ", "ταισ",
    "τον", "την", "τουσ", "τασ", "εν", "εισ", "εσ", "εκ", "εξ", "επι", "επ", "εφ",
    "προσ", "παρα", "παρ", "μετα", "μετ", "μεθ", "δια", "δι", "κατα", "κατ", "καθ",
    "υπο", "υπ", "υφ", "υπερ", "περι", "απο", "απ", "αφ", "αντι", "συν", "αν", "εαν",
    "ει", "ωσ", "ωσπερ", "οτι", "διοτι", "ινα", "οπωσ", "οταν", "οτε", "επει", "επειδη",
    "αυτοσ", "αυτη", "αυτο", "αυτου", "αυτησ", "αυτων", "αυτω", "αυτον", "αυτην", "αυτα",
    "ουτοσ", "αυτη", "τουτο", "τουτου", "τουτων", "τουτω", "ταυτα", "ταυτησ", "ταυτην",
    "εκεινοσ", "εκεινη", "εκεινο", "οσ", "ητις", "οτι", "ον", "ην", "ων", "οισ", "αισ", "ουσ", "ασ",
    "τισ", "τι", "τινοσ", "τινι", "τινα", "τινεσ", "τινων", "τισι",
    "εστι", "εστιν", "εισι", "εισιν", "ην", "ησαν", "ειναι", "ων", "ουσα", "ον", "οντοσ", "οντων",
    "γινεται", "γιγνεται", "γινωσκειν", "εχει", "εχειν", "εχων", "εχουσα", "εχον", "εχοντα",
    "φησι", "φησιν", "λεγει", "λεγεται", "ειπεν", "πολυ", "πολλα", "πολλοι", "πολλων", "πολλω",
    "πασ", "πασα", "παν", "παντοσ", "παντων", "παντα", "πασιν", "μαλλον", "μαλιστα", "ολον", "ολη",
    "αυτουσ", "εαυτου", "εαυτων", "αλλοσ", "αλλη", "αλλο", "αλλων", "αλλα", "αλλωσ",
    "δεκα", "δυο", "τρεισ", "τρια", "τεσσαρεσ", "πεντε", "εξ", "επτα", "οκτω", "εννεα",
    "ηδη", "νυν", "ετι", "ουδε", "ουτε", "μηδε", "μητε", "ουδεν", "μηδεν", "ουδεισ",
    "μονον", "μονοσ", "μονη", "καλωσ", "ομοιωσ", "ουτω", "ουτωσ", "ωδε", "εκει", "ενθα",
    "επειτα", "μεχρι", "αχρι", "ανευ", "χωρισ", "πριν", "ητοι", "ηγουν", "καθαπερ",
}

GREEK_TO_LATIN: dict[str, str] = {
    "α": "a", "β": "b", "γ": "g", "δ": "d", "ε": "e", "ζ": "z", "η": "e",
    "θ": "th", "ι": "i", "κ": "k", "λ": "l", "μ": "m", "ν": "n", "ξ": "x",
    "ο": "o", "π": "p", "ρ": "r", "σ": "s", "ς": "s", "τ": "t", "υ": "y",
    "φ": "ph", "χ": "ch", "ψ": "ps", "ω": "o",
}


def normalize_greek(text: str) -> str:
    """Strip polytonic accents, breathings, iota subscripts; lowercase; normalize final sigma."""
    decomposed = unicodedata.normalize("NFD", text or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    low = stripped.lower().replace("ς", "σ")
    # Keep only standard Greek lowercase letters α-ω
    return "".join(ch for ch in low if "\u03b1" <= ch <= "\u03c9")


def romanize_greek(word: str) -> str:
    """Instant readable Latin transliteration of a Greek word (for users who don't read Greek)."""
    norm = normalize_greek(word)
    if not norm:
        return word
    # Standard scholarly digraphs: γγ->ng, γκ->nk, γχ->nch, ου->ou
    s = norm.replace("γγ", "ng").replace("γκ", "nk").replace("γχ", "nch").replace("ου", "ou")
    return "".join(GREEK_TO_LATIN.get(ch, ch) for ch in s)


def to_greek_phonetic_key(word: str, min_len: int = 4) -> str | None:
    """Byzantine & papyrological iotacism / phonetic variant key (Greek analog of Arabic rasm).

    Unifies real historical scribal & papyrus orthographic variants:
      - Iotacism vowel mergers: ει, οι, υι, η, υ, ι -> i
      - Diphthong / vowel mergers: αι -> e, ω -> o, ου -> u
      - Attic/Koine consonant shifts: ττ -> s, σσ -> s
      - Geminate simplification: λλ->l, μμ->m, νν->n, ρρ->r, ππ->p, κκ->k
      - Aspirate/stop variation in papyri: θ/τ, φ/π, χ/κ preserved gently via Latin key
    """
    norm = normalize_greek(word)
    if len(norm) < min_len:
        return None
    s = norm
    # Order matters: digraphs first
    for src, dst in (
        ("ει", "i"),
        ("οι", "i"),
        ("υι", "i"),
        ("αι", "e"),
        ("ου", "u"),
        ("αυ", "af"),
        ("ευ", "ef"),
        ("γγ", "ng"),
        ("γκ", "nk"),
        ("ττ", "s"),
        ("σσ", "s"),
    ):
        s = s.replace(src, dst)

    # Map remaining Greek letters with iotacism & omega->o
    charmap = {
        "α": "a", "β": "b", "γ": "g", "δ": "d", "ε": "e", "ζ": "z", "η": "i",
        "θ": "t", "ι": "i", "κ": "k", "λ": "l", "μ": "m", "ν": "n", "ξ": "ks",
        "ο": "o", "π": "p", "ρ": "r", "σ": "s", "τ": "t", "υ": "i", "φ": "f",
        "χ": "k", "ψ": "ps", "ω": "o",
    }
    mapped = "".join(charmap.get(ch, ch) for ch in s)
    # Collapse doubled characters (e.g., skammonia == skamonia, prassion == prasion)
    collapsed: list[str] = []
    for ch in mapped:
        if not collapsed or collapsed[-1] != ch:
            collapsed.append(ch)
    key = "".join(collapsed)
    return key if len(key) >= min_len else None


def is_known_greek(normalized_token: str, reference_vocab: set[str]) -> bool:
    if len(normalized_token) < 4:
        return True
    if normalized_token in GREEK_STOPWORDS:
        return True
    if normalized_token in reference_vocab:
        return True
    return False


def parse_greek_tei_file(
    path: Path, metadata: dict[str, Any] | None = None
) -> tuple[DocumentRecord, list[PassageRecord]]:
    """Parse First1KGreek TEI-XML, Papyri.info EpiDoc XML, or plain-text Greek files."""
    meta = metadata or {}
    raw = path.read_text(encoding="utf-8", errors="replace")

    doc_id = meta.get("doc_id") or path.stem
    title = meta.get("title") or path.stem
    author = meta.get("author") or ""
    date_ce = meta.get("date_ah")  # Reuses integer chronological column (CE/BCE year for Greek)
    region = meta.get("region") or ""
    genre = meta.get("genre") or "medicine"
    source_type = meta.get("source_type") or "first1kgreek"

    passages: list[PassageRecord] = []

    if path.suffix.lower() == ".xml" or "<TEI" in raw[:800]:
        try:
            root = ET.fromstring(raw)
        except ET.ParseError:
            root = None
        if root is not None:
            ns = ""
            if root.tag.startswith("{"):
                ns = root.tag.split("}")[0] + "}"

            def _clean(el: ET.Element | None) -> str:
                return " ".join("".join(el.itertext()).split()).strip() if el is not None else ""

            if not meta.get("title"):
                t_el = root.find(f".//{ns}titleStmt/{ns}title")
                if t_el is not None and _clean(t_el):
                    title = _clean(t_el)[:160]
            if not meta.get("author"):
                a_el = root.find(f".//{ns}titleStmt/{ns}author")
                if a_el is not None and _clean(a_el):
                    author = _clean(a_el)[:120]

            # Prefer <div type="edition"> blocks (prevents modern English/German/Latin
            # translation, commentary, bibliography, or apparatus from leaking into Greek text)
            body = root.find(f".//{ns}text/{ns}body")
            if body is None:
                body = root.find(f".//{ns}text")

            _SKIP_TAGS = {
                "note", "bibl", "fw", "head", "rdg", "desc",
                "gap", "del", "surplus", "orig", "sic",
            }
            _SKIP_DIV_TYPES = {"apparatus", "commentary", "bibliography", "translation", "metadata"}

            def _extract_greek_text(node: ET.Element) -> str:
                parts: list[str] = []
                if node.text:
                    parts.append(node.text)
                for child in node:
                    local_tag = child.tag.split("}")[-1]
                    if local_tag == "div" and (child.attrib.get("type") or "").lower() in _SKIP_DIV_TYPES:
                        if child.tail:
                            parts.append(child.tail)
                        continue
                    if local_tag in _SKIP_TAGS:
                        if child.tail:
                            parts.append(child.tail)
                        continue
                    if local_tag == "lb":
                        # EpiDoc: break="no" continues the exact same word across lines!
                        if (child.attrib.get("break") or "").lower() != "no":
                            parts.append(" ")
                        if child.tail:
                            parts.append(child.tail)
                        continue
                    if local_tag in {"space", "g"}:
                        parts.append(" ")
                        if child.tail:
                            parts.append(child.tail)
                        continue
                    if local_tag == "choice":
                        # Prefer scholarly regularized/corrected/expanded form without duplicating <orig>/<sic>
                        chosen = None
                        for pref in ("reg", "corr", "expan"):
                            chosen = child.find(f"{ns}{pref}")
                            if chosen is not None:
                                break
                        if chosen is None:
                            for sub in child:
                                if sub.tag.split("}")[-1] not in _SKIP_TAGS:
                                    chosen = sub
                                    break
                        if chosen is not None:
                            parts.append(_extract_greek_text(chosen))
                        if child.tail:
                            parts.append(child.tail)
                        continue
                    if local_tag == "app":
                        # Keep accepted lemma <lem> if present; skip variant <rdg>
                        lem = child.find(f"{ns}lem")
                        if lem is not None:
                            parts.append(_extract_greek_text(lem))
                        if child.tail:
                            parts.append(child.tail)
                        continue
                    if local_tag == "subst":
                        # Keep scribal correction <add>; skip deleted <del>
                        add_el = child.find(f"{ns}add")
                        if add_el is not None:
                            parts.append(_extract_greek_text(add_el))
                        if child.tail:
                            parts.append(child.tail)
                        continue
                    parts.append(_extract_greek_text(child))
                    if child.tail:
                        parts.append(child.tail)
                return "".join(parts)

            def _normalize_ws(text: str) -> str:
                # Strip papyrological underdots (\u0323) & editorial brackets while preserving Greek
                cleaned = text.replace("\u0323", "")
                return " ".join(cleaned.split())

            if body is not None:
                editions = [
                    d for d in body.findall(f".//{ns}div")
                    if (d.attrib.get("type") or "").lower() == "edition"
                ]
                search_roots = editions if editions else [body]

                # Extract paragraph/div chunks (splitting very large chunks into ~1,500-char passages)
                raw_chunks: list[str] = []
                for sr in search_roots:
                    p_els = sr.findall(f".//{ns}p")
                    if not p_els:
                        p_els = sr.findall(f".//{ns}ab")  # EpiDoc papyri use <ab> blocks!
                    if p_els:
                        for p in p_els:
                            txt = _normalize_ws(_extract_greek_text(p))
                            if len(GREEK_WORD_RE.findall(txt)) >= 4:
                                raw_chunks.append(txt)
                    else:
                        txt = _normalize_ws(_extract_greek_text(sr))
                        if len(GREEK_WORD_RE.findall(txt)) >= 4:
                            raw_chunks.append(txt)

                # Pack small paragraphs into ~800-1800 char passages for rich co-occurrence context
                buf: list[str] = []
                buf_len = 0
                for chunk in raw_chunks:
                    if len(chunk) > 2200:
                        if buf:
                            passages.append(PassageRecord(seq_idx=len(passages), raw_text=" ".join(buf)))
                            buf, buf_len = [], 0
                        for i in range(0, len(chunk), 1800):
                            sub = chunk[i : i + 1800].strip()
                            if sub:
                                passages.append(PassageRecord(seq_idx=len(passages), raw_text=sub))
                    else:
                        buf.append(chunk)
                        buf_len += len(chunk)
                        if buf_len >= 1200:
                            passages.append(PassageRecord(seq_idx=len(passages), raw_text=" ".join(buf)))
                            buf, buf_len = [], 0
                if buf:
                    passages.append(PassageRecord(seq_idx=len(passages), raw_text=" ".join(buf)))
    else:
        for para in re.split(r"\n\s*\n", raw):
            pt = " ".join(para.split()).strip()
            if pt:
                passages.append(PassageRecord(seq_idx=len(passages), raw_text=pt))

    doc = DocumentRecord(
        doc_id=doc_id,
        uri=meta.get("uri") or doc_id,
        title=title,
        author=author,
        date_ah=int(date_ce) if date_ce is not None and str(date_ce).lstrip("-").isdigit() else None,
        region=region,
        genre=genre,
        domain="greek_ancient",
        source_type=source_type,
        metadata={k: v for k, v in meta.items() if k not in {"doc_id", "title", "author"}},
    )
    return doc, passages
