"""Historical orthographic & phonetic variant keyer for early modern technical/metallurgy/patent texts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from rediscover.core.models import DocumentRecord, PassageRecord

LATIN_WORD_RE = re.compile(r"[A-Za-zſÆæŒœ][A-Za-zſÆæŒœ'\-]{1,}")
DOUBLE_CONS_RE = re.compile(r"([bcdfghklmnpqrstvwxz])\1+")

# Common English function & general prose words (baseline Layer-0 reference vocabulary)
ENGLISH_BASELINE_VOCAB: frozenset[str] = frozenset(
    {
        "the", "and", "that", "have", "for", "not", "with", "you", "this", "but", "his", "from",
        "they", "say", "her", "she", "will", "one", "all", "would", "there", "their", "what",
        "out", "about", "who", "get", "which", "when", "make", "can", "like", "time", "just",
        "him", "know", "take", "into", "year", "your", "good", "some", "could", "them", "see",
        "other", "than", "then", "now", "look", "only", "come", "its", "over", "think", "also",
        "back", "after", "use", "two", "how", "our", "work", "first", "well", "way", "even",
        "new", "want", "because", "any", "these", "give", "day", "most", "may", "must", "shall",
        "should", "upon", "unto", "thereof", "wherein", "whereof", "hereby", "therein", "through",
        "without", "within", "between", "under", "above", "before", "being", "been", "were", "was",
        "are", "had", "has", "have", "does", "did", "done", "made", "such", "same", "more", "much",
        "very", "each", "both", "many", "still", "while", "where", "until", "till", "though",
        "fire", "heat", "water", "earth", "stone", "stones", "metal", "metals", "ore", "ores",
        "mine", "mines", "furnace", "furnaces", "vessel", "vessels", "iron", "lead", "copper",
        "silver", "gold", "tin", "brass", "glass", "salt", "sand", "clay", "ash", "ashes", "coal",
        "charcoal", "wood", "air", "wind", "bellows", "melt", "melted", "melting", "burn", "burnt",
        "burning", "boil", "boiled", "boiling", "pound", "pounded", "grind", "ground", "mix",
        "mixed", "mixture", "wash", "washed", "dry", "dried", "cool", "cooled", "pour", "poured",
        "cast", "casting", "smelt", "smelting", "refine", "refining", "refined", "pure", "fine",
        "white", "black", "red", "yellow", "green", "blue", "grey", "gray", "dark", "bright",
        "hard", "soft", "heavy", "light", "strong", "weak", "hot", "cold", "warm", "wet", "thick",
        "thin", "small", "great", "large", "long", "short", "high", "low", "deep", "round", "flat",
        "part", "parts", "piece", "pieces", "pound", "pounds", "ounce", "ounces", "weight",
        "measure", "quantity", "manner", "method", "process", "art", "craft", "book", "chapter",
        "section", "page", "author", "workmen", "master", "masters", "smith", "miners", "founder",
        "vein", "veins", "rock", "mountain", "mountains", "river", "stream", "ground", "earth",
        "powder", "dust", "smoke", "fume", "fumes", "vapor", "vapour", "flame", "slag", "dross",
        "crucible", "pot", "pots", "pan", "hearth", "chimney", "pipe", "mold", "mould", "hammer",
        "place", "placed", "put", "set", "take", "taken", "bring", "brought", "keep", "kept",
        "leave", "left", "find", "found", "call", "called", "name", "named", "known", "used",
        "often", "sometimes", "always", "never", "either", "neither", "hence", "thus", "therefore",
        "however", "indeed", "certain", "divers", "diverse", "sundry", "several", "various",
        "proper", "common", "usual", "chief", "best", "better", "greater", "less", "least",
        "color", "colour", "smell", "taste", "form", "shape", "nature", "quality", "virtue",
        "power", "force", "effect", "cause", "reason", "order", "degree", "hours", "hour", "days",
        "night", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "twelve",
        "twenty", "hundred", "half", "quarter", "third", "second", "fourth", "fifth", "equal",
        "together", "apart", "separately", "carefully", "gently", "slowly", "quickly", "readily",
        "easily", "yield", "yields", "yielded", "produce", "produces", "produced", "obtain",
        "obtained", "prepare", "prepared", "reduce", "reduced", "separate", "separated", "added",
        "adding", "becomes", "become", "turns", "turned", "remains", "remain", "flows", "flow",
        "runs", "run", "holds", "hold", "draws", "draw", "rises", "rise", "falls", "fall",
        "crushed", "roasted", "roasting", "calcined", "distilled", "dissolved", "heated", "cooled",
        "liquid", "solid", "fluid", "brittle", "malleable", "ductile", "fusible", "volatile",
        "patent", "invention", "apparatus", "machine", "device", "chamber", "tube", "plate",
        "sheet", "bar", "bars", "ingot", "ingots", "wire", "alloy", "alloys", "mineral", "minerals",
        "substance", "substances", "matter", "body", "bodies", "spirit", "spirits", "oil", "acid",
        "vinegar", "lime", "chalk", "flint", "quartz", "sulfur", "sulphur", "mercury", "arsenic",
    }
)

INFLECTION_SUFFIXES: tuple[str, ...] = (
    "ations", "ation", "ments", "ment", "ness", "ings", "ing", "ies", "ied", "ers", "er",
    "est", "able", "ible", "ous", "ive", "ed", "es", "ly", "s",
)


def normalize_historical_latin(token: str) -> str:
    """Clean historical typography (long-s ſ, ligatures æ/œ) and lowercase."""
    w = token.lower().strip("'-")
    w = w.replace("ſ", "s").replace("æ", "ae").replace("œ", "oe")
    return w


def to_historical_key(normalized_token: str, min_len: int = 4) -> str | None:
    """Collapse early modern orthographic/phonetic spelling variants into a canonical skeleton.

    Examples:
      calamine / calamyne / kalamine -> kalamin
      speltre / spelter / zpelter    -> spelter
      antimony / antimonie           -> antimoni
      vitriol / vitrioll / vitriole  -> uitriol
      tutty / tuty / tutia           -> tuti
      cinnabar / cinaber / zynnabar  -> sinaber
    """
    w = normalize_historical_latin(normalized_token)
    if not w or len(w) < min_len:
        return None

    # Early modern orthographic equivalences
    w = w.replace("ae", "e").replace("oe", "e")
    w = w.replace("ph", "f")
    w = w.replace("ck", "k").replace("qu", "kw").replace("q", "k")
    # Soft c (before e/i/y) -> s; hard c -> k
    w = re.sub(r"c(?=[eiy])", "s", w)
    w = w.replace("c", "k")
    w = w.replace("z", "s")
    w = w.replace("v", "u")
    w = w.replace("j", "i").replace("y", "i")
    # Common early modern metathesis / unstressed endings
    if w.endswith("re") and len(w) >= 5:
        w = w[:-2] + "er"
    if w.endswith("ar") and len(w) >= 6:
        w = w[:-2] + "er"
    if w.endswith("ie") and len(w) >= 5:
        w = w[:-2] + "i"
    if w.endswith("ia") and len(w) >= 5:
        w = w[:-1]
    if w.endswith("e") and len(w) >= 5 and not w.endswith(("ee", "er")):
        w = w[:-1]
    # Collapse doubled consonants (vitrioll -> vitriol, cupellation -> kupelation)
    w = DOUBLE_CONS_RE.sub(r"\1", w)
    w = w.replace("'", "").replace("-", "")

    if len(w) < min_len:
        return None
    return w


def is_known_historical_english(normalized_token: str, reference_vocab: set[str]) -> bool:
    if not normalized_token or len(normalized_token) <= 3:
        return True
    if normalized_token in ENGLISH_BASELINE_VOCAB or normalized_token in reference_vocab:
        return True
    for suf in INFLECTION_SUFFIXES:
        if normalized_token.endswith(suf) and len(normalized_token) - len(suf) >= 3:
            stem = normalized_token[: -len(suf)]
            if stem in ENGLISH_BASELINE_VOCAB or stem in reference_vocab:
                return True
            if (stem + "e") in ENGLISH_BASELINE_VOCAB or (stem + "e") in reference_vocab:
                return True
            if suf in ("ies", "ied") and (stem + "y") in (ENGLISH_BASELINE_VOCAB | reference_vocab):
                return True
    return False


def parse_historical_text_file(
    path: Path,
    metadata: dict[str, Any] | None = None,
    target_passage_words: int = 250,
) -> tuple[DocumentRecord, list[PassageRecord]]:
    """Parse a plain-text or markdown historical technical/metallurgy/patent document."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    header_meta: dict[str, str] = {}
    body_lines: list[str] = []

    lines = raw.splitlines()
    idx = 0
    # Optional simple key: value frontmatter block delimited by ---
    if lines and lines[0].strip() == "---":
        idx = 1
        while idx < len(lines) and lines[idx].strip() != "---":
            if ":" in lines[idx]:
                k, v = lines[idx].split(":", 1)
                header_meta[k.strip().lower()] = v.strip()
            idx += 1
        idx += 1

    body_lines = lines[idx:]
    ext = dict(metadata or {})
    doc_id = str(ext.get("doc_id") or header_meta.get("doc_id") or path.stem)
    title = str(ext.get("title") or header_meta.get("title") or doc_id)
    author = str(ext.get("author") or header_meta.get("author") or "")
    year_raw = ext.get("date_ah") or ext.get("year") or header_meta.get("year")
    year_int: int | None = None
    if year_raw is not None:
        try:
            year_int = int(year_raw)
        except (TypeError, ValueError):
            year_int = None
    region = str(ext.get("region") or header_meta.get("region") or "")
    genre = str(ext.get("genre") or header_meta.get("genre") or "metallurgy_technical")

    passages: list[PassageRecord] = []
    heading = ""
    buf: list[str] = []
    words = 0

    def flush() -> None:
        nonlocal buf, words
        text = " ".join(x.strip() for x in buf if x.strip())
        if text:
            passages.append(PassageRecord(seq_idx=len(passages), raw_text=text, heading=heading))
        buf = []
        words = 0

    for ln in body_lines:
        s = ln.strip()
        if not s:
            if words >= target_passage_words // 2:
                flush()
            continue
        if s.startswith("#"):
            flush()
            heading = s.lstrip("#").strip()[:200]
            continue
        buf.append(s)
        words += len(s.split())
        if words >= target_passage_words:
            flush()
    flush()

    doc = DocumentRecord(
        doc_id=doc_id,
        uri=doc_id,
        title=title,
        author=author,
        date_ah=year_int,  # stores historical year CE for non-Islamicate domains
        region=region,
        genre=genre,
        domain="historical_technical",
        source_type="text",
        metadata={**header_meta, **ext, "source_path": str(path)},
    )
    return doc, passages
