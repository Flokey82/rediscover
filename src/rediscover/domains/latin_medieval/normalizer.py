"""Medieval & Late Antique Latin normalizer, orthographic phonetic keyer, and TEI/HTML/Wikisource parser."""

from __future__ import annotations

import html as html_lib
import re
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from rediscover.core.models import DocumentRecord, PassageRecord

LATIN_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿÆæŒœ]{3,}")

# High-frequency Classical & Medieval Latin grammatical stopwords / function words
LATIN_STOPWORDS: set[str] = {
    "et", "in", "de", "ad", "cum", "per", "ex", "ab", "ac", "atque", "aut", "vel", "nec", "neque",
    "ut", "uti", "sed", "si", "nisi", "quod", "quia", "quoniam", "quam", "quasi", "tamquam",
    "non", "ne", "haud", "est", "sunt", "erat", "erant", "fuit", "fuerunt", "esse", "sit", "sint",
    "esset", "essent", "erit", "erunt", "fit", "fiunt", "fieri", "factum", "facta", "habet", "habent",
    "qui", "quae", "que", "cuius", "cui", "quem", "quam", "quo", "qua", "quorum", "quarum", "quibus",
    "quos", "quas", "quis", "quid", "aliquis", "aliquid", "aliqua", "aliquo", "aliquam",
    "hic", "haec", "hec", "hoc", "huius", "huic", "hunc", "hanc", "hac", "hi", "horum", "his", "hos", "has",
    "ille", "illa", "illud", "illius", "illi", "illum", "illam", "illo", "illis", "illos", "illas",
    "is", "ea", "id", "eius", "ei", "eum", "eam", "eo", "eorum", "earum", "eis", "eos", "eas",
    "ipse", "ipsa", "ipsum", "ipsius", "ipsi", "ipso", "idem", "eadem", "eodem", "eandem",
    "suus", "sua", "suum", "suo", "suis", "sui", "sibi", "se", "sese", "me", "te", "nos", "vos",
    "omnis", "omne", "omnes", "omnia", "omnium", "omnibus", "totus", "tota", "totum", "toto",
    "alius", "alia", "aliud", "alii", "aliis", "alios", "alias", "alter", "altera", "alterum",
    "unus", "una", "unum", "duo", "duae", "duos", "duabus", "tres", "tria", "quattuor", "quinque",
    "sex", "septem", "octo", "novem", "decem", "centum", "mille", "primus", "prima", "primum",
    "secundum", "secunda", "tertium", "tertia", "quartum", "velut", "sicut", "sicuti",
    "enim", "autem", "vero", "tamen", "igitur", "ergo", "itaque", "nam", "namque", "quoque", "etiam",
    "iam", "nunc", "tunc", "tum", "post", "postea", "ante", "antea", "inter", "intra", "extra",
    "super", "supra", "sub", "subter", "pro", "prae", "pre", "sine", "contra", "circa", "circiter",
    "apud", "propter", "ob", "trans", "ultra", "secus", "usque", "donec", "dum", "ubi", "unde",
    "inde", "ibi", "hinc", "illinc", "sic", "ita", "tam", "tantum", "quantum", "magis", "maxime",
    "minus", "minime", "plus", "plurimum", "multum", "multa", "multi", "multis", "multo",
    "bene", "male", "valde", "satis", "nimis", "paulo", "parum", "modo", "solum", "tantummodo",
    "semper", "numquam", "saepe", "sepe", "raro", "mox", "statim", "iterum", "rursus", "simul",
    "potest", "possunt", "posse", "debet", "debent", "oportet", "videtur", "videntur", "dicitur",
    "dicuntur", "vocatur", "vocantur", "appellatur", "nominatur", "scribit", "ait", "inquit",
    "item", "idem", "prodest", "valet", "valent", "solet", "solent", "facit", "faciunt", "facere",
    "datur", "dantur", "dari", "sumitur", "miscetur", "ponitur", "coquitur", "bibitur",
    "lib", "cap", "liber", "caput", "pars", "parte", "modo", "genus", "generis", "genera",
    "res", "rerum", "rebus", "causa", "loco", "locis", "tempore", "diebus", "anno", "annos",
    "nbsp",
}

ROMAN_NUMERAL_RE = re.compile(r"^[ivxlcdm]+$")


def normalize_latin(text: str) -> str:
    """Fold ligatures (ae/oe), strip macrons/diacritics, lowercase ASCII letters."""
    s = (text or "").replace("Æ", "ae").replace("æ", "ae").replace("Œ", "oe").replace("œ", "oe")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    return "".join(ch for ch in s if "a" <= ch <= "z")


def to_latin_phonetic_key(word: str, min_len: int = 4) -> str | None:
    """Medieval & Late Antique Latin orthographic phonetic key (Latin analog of Arabic rasm / Greek iotacism).

    Unifies real medieval manuscript spelling drift:
      - Diphthong collapse: ae, oe -> e (foeniculum/feniculum, paeonia/peonia)
      - Greek loanword spelling drift: ph -> f, ch -> c, th -> t, rh -> r, y -> i
      - Labial/stop devoicing: bs -> ps (absinthium/apsinthium), k/q -> c
      - Glide/vowel spelling: j -> i, v -> u (iuniperus/juniperus)
      - Assibilation before vowel: ti[aeiou] -> ci
      - Silent initial/post-consonantal h dropped (herba/erba, hyssopus/isopus)
      - Geminate simplification (mm->m, ll->l, rr->r, pp->p, ss->s, cc->c)
    """
    norm = normalize_latin(word)
    if len(norm) < min_len or ROMAN_NUMERAL_RE.match(norm):
        return None
    s = norm
    for src, dst in (
        ("ae", "e"),
        ("oe", "e"),
        ("ph", "f"),
        ("ch", "c"),
        ("th", "t"),
        ("rh", "r"),
        ("bs", "ps"),
        ("bt", "pt"),
        ("mn", "n"),
        ("gn", "n"),
    ):
        s = s.replace(src, dst)
    # Medieval assibilation: ti + vowel -> ci + vowel
    s = re.sub(r"ti([aeiouy])", r"ci\1", s)
    # Remove silent h, unify y->i, j->i, v->u, k/q->c
    s = s.replace("h", "")
    s = s.translate(str.maketrans({"y": "i", "j": "i", "v": "u", "k": "c", "q": "c"}))
    # Collapse doubled letters
    collapsed: list[str] = []
    for ch in s:
        if not collapsed or collapsed[-1] != ch:
            collapsed.append(ch)
    key = "".join(collapsed)
    return key if len(key) >= min_len else None


def is_known_latin(normalized_token: str, reference_vocab: set[str]) -> bool:
    if len(normalized_token) < 4:
        return True
    if ROMAN_NUMERAL_RE.match(normalized_token):
        return True
    if normalized_token in LATIN_STOPWORDS:
        return True
    if normalized_token in reference_vocab:
        return True
    # Enclitic host words: 'ique', 'quodcum', 'aquaque', 'minusue', 'hocne' -> known host + -que/-cum/-ve/-ue/-ne
    for enc in ("que", "cum", "ve", "ue", "ne"):
        if normalized_token.endswith(enc):
            host = normalized_token[: -len(enc)]
            if len(host) <= 2 or host in LATIN_STOPWORDS or host in reference_vocab:
                return True
    return False


def _clean_wikitext(raw: str) -> list[str]:
    """Strip MediaWiki templates, links, tags, and headings into clean Latin paragraphs."""
    # Remove nested {{...}} header/metadata templates iteratively
    txt = raw
    for _ in range(4):
        new_txt = re.sub(r"\{\{[^{}]*\}\}", " ", txt, flags=re.DOTALL)
        if new_txt == txt:
            break
        txt = new_txt
    txt = re.sub(r"<ref[^>]*>.*?</ref>", " ", txt, flags=re.DOTALL | re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    # [[Target|Display]] -> Display, [[Word]] -> Word
    txt = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", txt)
    txt = re.sub(r"\[\[(?:Categoria|Category|Fasciculus|File|Image):[^\]]+\]\]", " ", txt, flags=re.I)
    txt = re.sub(r"\[\[([^\]]+)\]\]", r"\1", txt)
    txt = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", txt)
    txt = re.sub(r"\[https?://\S+\]", " ", txt)
    txt = re.sub(r"'{2,5}", "", txt)
    txt = re.sub(r"^=+\s*.*?\s*=+$", "\n\n", txt, flags=re.MULTILINE)
    paras = [
        " ".join(p.split()).strip()
        for p in re.split(r"\n\s*\n", txt)
        if len(LATIN_WORD_RE.findall(p)) >= 5
    ]
    return paras


def _clean_html_paragraphs(raw: str) -> list[str]:
    """Extract body paragraphs from The Latin Library HTML/SHTML files."""
    txt = re.sub(r"<(script|style|head)[^>]*>.*?</\1>", " ", raw, flags=re.DOTALL | re.I)
    # Remove standard Latin Library footer nav
    txt = re.sub(r"<div class=\"footer\">.*$", " ", txt, flags=re.DOTALL | re.I)
    blocks = re.findall(r"<p[^>]*>(.*?)</p>", txt, flags=re.DOTALL | re.I)
    paras: list[str] = []
    for b in blocks:
        if "thelatinlibrary.com" in b.lower() or "class=\"pagehead\"" in b.lower():
            continue
        cleaned = html_lib.unescape(re.sub(r"<[^>]+>", " ", b))
        cleaned = re.sub(r"&?nbsp;?", " ", cleaned, flags=re.I)
        cleaned = " ".join(cleaned.split()).strip()
        # Skip boilerplate footer links
        if cleaned.lower().startswith(("the latin library", "the classics page", "medieval latin")):
            continue
        # Skip English navigation / editorial headings (e.g. "Isidore of Seville: The Etymologies")
        eng_hits = len(re.findall(r"\b(?:the|and|of|page|library|classics|home|christian|book|etymologies)\b", cleaned.lower()))
        if eng_hits >= 2 and eng_hits / max(1, len(LATIN_WORD_RE.findall(cleaned))) > 0.08:
            continue
        if len(LATIN_WORD_RE.findall(cleaned)) >= 5:
            paras.append(cleaned)
    return paras


def _pack_chunks(raw_chunks: list[str]) -> list[PassageRecord]:
    passages: list[PassageRecord] = []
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
    return passages


def parse_latin_file(
    path: Path, metadata: dict[str, Any] | None = None
) -> tuple[DocumentRecord, list[PassageRecord]]:
    """Parse Perseus TEI-XML, Latin Library HTML/SHTML, or Wikisource/plain-text Latin files."""
    meta = metadata or {}
    raw = path.read_text(encoding="utf-8", errors="replace")

    doc_id = meta.get("doc_id") or path.stem
    title = meta.get("title") or path.stem
    author = meta.get("author") or ""
    date_ce = meta.get("date_ah")  # Integer BCE/CE chronological year
    region = meta.get("region") or ""
    genre = meta.get("genre") or "medicine"
    source_type = meta.get("source_type") or "latin_classical"
    book_filter: set[str] | None = None
    if meta.get("books"):
        book_filter = {str(b) for b in meta["books"]}

    raw_chunks: list[str] = []
    suffix = path.suffix.lower()

    if suffix == ".xml" or "<TEI" in raw[:800]:
        try:
            root = ET.fromstring(raw)
        except ET.ParseError:
            root = None
        if root is not None:
            ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""

            def _clean_el(el: ET.Element | None) -> str:
                return " ".join("".join(el.itertext()).split()).strip() if el is not None else ""

            if not meta.get("title"):
                t_el = root.find(f".//{ns}titleStmt/{ns}title")
                if t_el is not None and _clean_el(t_el):
                    title = _clean_el(t_el)[:160]
            if not meta.get("author"):
                a_el = root.find(f".//{ns}titleStmt/{ns}author")
                if a_el is not None and _clean_el(a_el):
                    author = _clean_el(a_el)[:120]

            body = root.find(f".//{ns}text/{ns}body")
            if body is None:
                body = root.find(f".//{ns}text")

            def _extract_latin_text(node: ET.Element) -> str:
                parts: list[str] = []
                if node.text:
                    parts.append(node.text)
                for child in node:
                    local_tag = child.tag.split("}")[-1]
                    if local_tag in {"note", "bibl", "fw", "head", "app", "rdg", "desc", "foreign"}:
                        if child.tail:
                            parts.append(child.tail)
                        continue
                    parts.append(_extract_latin_text(child))
                    if child.tail:
                        parts.append(child.tail)
                return " ".join(" ".join(parts).split())

            if body is not None:
                search_roots: list[ET.Element] = [body]
                if book_filter:
                    matched_divs = [
                        d
                        for d in body.findall(f".//{ns}div")
                        if d.attrib.get("subtype") == "book" and d.attrib.get("n") in book_filter
                    ]
                    if matched_divs:
                        search_roots = matched_divs

                for sr in search_roots:
                    p_els = sr.findall(f".//{ns}p")
                    if not p_els:
                        p_els = sr.findall(f".//{ns}ab")
                    if p_els:
                        for p in p_els:
                            txt = _extract_latin_text(p)
                            if len(LATIN_WORD_RE.findall(txt)) >= 5:
                                raw_chunks.append(txt)
                    else:
                        txt = _extract_latin_text(sr)
                        if txt:
                            raw_chunks.append(txt)
    elif suffix in {".html", ".shtml", ".htm"} or "<html" in raw[:400].lower():
        raw_chunks = _clean_html_paragraphs(raw)
    elif "{{" in raw[:400] or "==" in raw[:1200]:
        raw_chunks = _clean_wikitext(raw)
    else:
        for para in re.split(r"\n\s*\n", raw):
            pt = " ".join(para.split()).strip()
            if len(LATIN_WORD_RE.findall(pt)) >= 3:
                raw_chunks.append(pt)

    passages = _pack_chunks(raw_chunks)

    doc = DocumentRecord(
        doc_id=doc_id,
        uri=meta.get("uri") or doc_id,
        title=title,
        author=author,
        date_ah=int(date_ce) if date_ce is not None and str(date_ce).lstrip("-").isdigit() else None,
        region=region,
        genre=genre,
        domain="latin_medieval",
        source_type=source_type,
        metadata={k: v for k, v in meta.items() if k not in {"doc_id", "title", "author"}},
    )
    return doc, passages
