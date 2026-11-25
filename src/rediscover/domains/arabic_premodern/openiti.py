"""OpenITI mARkdown parser and metadata extractor."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from rediscover.core.models import DocumentRecord, PassageRecord

HEADER_END_MARKER = "#META#Header#End#"

# Structural and inline OpenITI mARkdown patterns
HEADING_RE = re.compile(r"^###\s*(\|+|\$\$\$|EDITOR)\s*(.*)$")
PAGE_MARKER_RE = re.compile(r"PageV\d+P\d+[a-zA-Z]?")
MILESTONE_RE = re.compile(r"\bms[A-Za-z]?\d+\b")
MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
TAG_NOISE_RE = re.compile(r"(?:@[\w~-]+|%\~%|#~#|#\$#|~~|\[\d+\]|\(\d+\))")
MULTISPACE_RE = re.compile(r"\s+")
URI_DATE_RE = re.compile(r"^(\d{4})([A-Za-z0-9]+)\.([A-Za-z0-9]+)")

# Editorial / modern apparatus & Persian footnote detectors
PERSIAN_SCRIPT_RE = re.compile(r"[پچژگ]")
PERSIAN_FUNC_RE = re.compile(r"(?:^|\s)(?:است|اين|این|براى|برای|شود|بوده|مى|می|كرد|کرد|باشد|نيز|نیز|هستند|كنند|کنند|دارد|گويد|گوید)(?:\s|$)")
MODERN_APPARATUS_RE = re.compile(
    r"(?:\b(?:18|19|20)\d{2}\s*(?:م|م\.|CE|AD)?\b|"
    r"(?:دكتور|الدكتور|پرفسور|بروفسور|الأستاذ|الاستاذ|مايرهوف|المطبعة|طبعة|تحقيق\s+الدكتور)|"
    r"ينظر\s*:?\s*[^،.]{0,35}\s*(?:ص\s*\d+|ف\s*\d+|\d+/\d+)|"
    r"={6,}|_{6,})"
)
LATIN_RUN_RE = re.compile(r"[A-Za-z]{4,}")


def _is_editorial_or_persian_line(line: str) -> bool:
    """Detect modern critical-edition footnotes, Persian commentary, or apparatus lines."""
    if not line:
        return True
    # Persian editorial prose (e.g., Tehran edition footnotes in al-Biruni's Saydana)
    # Single Persian loanword in an Arabic sentence has <= 1 Persian letter and 0 Persian function words
    persian_chars = len(PERSIAN_SCRIPT_RE.findall(line))
    persian_funcs = len(PERSIAN_FUNC_RE.findall(line))
    if persian_funcs >= 2 or (persian_chars >= 2 and persian_funcs >= 1) or persian_chars >= 4:
        return True

    # Modern scholarly footnotes / editorial citations / bibliography
    if MODERN_APPARATUS_RE.search(line):
        # Drop if the line is clearly editorial apparatus (citations, Latin terms, or short footnote)
        if len(LATIN_RUN_RE.findall(line)) >= 1 or len(line) < 400:
            return True

    # Heavy Latin text (critical apparatus / Western bibliographic references)
    latin_chars = sum(1 for c in line if "A" <= c <= "Z" or "a" <= c <= "z")
    arabic_chars = sum(1 for c in line if "\u0600" <= c <= "\u06ff")
    if latin_chars >= 20 and latin_chars > arabic_chars * 0.35:
        return True

    return False


def parse_openiti_uri_parts(uri_or_filename: str) -> dict[str, Any]:
    """Extract Hijri death date, author shuhra, and book title from OpenITI URI/filename."""
    stem = uri_or_filename.split("/")[-1]
    # Strip extension suffixes like .mARkdown, .completed, .inProgress, .txt
    for ext in (".mARkdown", ".completed", ".inProgress", ".txt", ".md"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
    m = URI_DATE_RE.match(stem)
    if not m:
        return {"uri": stem, "date_ah": None, "author": "", "title": stem}
    date_ah = int(m.group(1))
    author = m.group(2)
    title = m.group(3)
    return {
        "uri": stem,
        "date_ah": date_ah if date_ah > 0 else None,
        "author": author,
        "title": title,
    }


def _extract_meta_headers(header_text: str) -> dict[str, str]:
    meta: dict[str, str] = {}
    for line in header_text.splitlines():
        if line.startswith("#META#"):
            body = line[len("#META#") :].strip()
            if "::" in body:
                k, v = body.split("::", 1)
                meta[k.strip()] = v.strip()
            elif ":" in body:
                k, v = body.split(":", 1)
                meta[k.strip()] = v.strip()
    return meta


def _clean_text_block(lines: list[str]) -> tuple[str, str]:
    """Join lines, extract first PageV..P.. marker, and strip OpenITI mARkdown markup."""
    joined_parts: list[str] = []
    first_page = ""
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("# ") or line == "#":
            line = line[1:].strip()
        # Handle continuation marker ~~
        if line.startswith("~~"):
            line = line[2:].strip()
        page_m = PAGE_MARKER_RE.search(line)
        if page_m and not first_page:
            first_page = page_m.group(0)
        line = MD_IMAGE_RE.sub(" ", line)
        line = PAGE_MARKER_RE.sub(" ", line)
        line = MILESTONE_RE.sub(" ", line)
        line = TAG_NOISE_RE.sub(" ", line)
        if _is_editorial_or_persian_line(line):
            continue
        # Drop editorial Latin/brackets noise while keeping Arabic punctuation/text
        line = line.replace("|", " ")
        if line.strip():
            joined_parts.append(line.strip())
    text = MULTISPACE_RE.sub(" ", " ".join(joined_parts)).strip()
    return text, first_page


def parse_openiti_file(
    path: Path,
    metadata: dict[str, Any] | None = None,
    target_passage_words: int = 350,
) -> tuple[DocumentRecord, list[PassageRecord]]:
    """Parse an OpenITI mARkdown text file into a DocumentRecord and chunked PassageRecords."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    header_meta: dict[str, str] = {}
    if HEADER_END_MARKER in raw:
        header_part, body = raw.split(HEADER_END_MARKER, 1)
        header_meta = _extract_meta_headers(header_part)
    else:
        body = raw

    uri_info = parse_openiti_uri_parts(path.name)
    ext_meta = dict(metadata or {})

    uri = str(ext_meta.get("uri") or uri_info["uri"])
    doc_id = str(ext_meta.get("doc_id") or uri)
    author = str(
        ext_meta.get("author")
        or header_meta.get("Author")
        or header_meta.get("000#AUTH#SHUHRA")
        or uri_info["author"]
    )
    title = str(
        ext_meta.get("title")
        or header_meta.get("Title")
        or header_meta.get("000#BOOK#TITLEA")
        or uri_info["title"]
    )
    date_ah = ext_meta.get("date_ah")
    if date_ah is None:
        date_ah = uri_info["date_ah"]
    else:
        try:
            date_ah = int(date_ah)
        except (TypeError, ValueError):
            date_ah = uri_info["date_ah"]

    region = str(ext_meta.get("region") or header_meta.get("Region") or "")
    genre = str(ext_meta.get("genre") or header_meta.get("Genre") or "")
    source_type = str(ext_meta.get("source_type") or header_meta.get("SourceType") or "openiti")
    if date_ah is None and header_meta.get("DateAH"):
        try:
            date_ah = int(header_meta["DateAH"])
        except ValueError:
            pass

    passages: list[PassageRecord] = []
    current_heading = ""
    buf_lines: list[str] = []
    buf_words = 0

    def flush() -> None:
        nonlocal buf_lines, buf_words
        if not buf_lines:
            return
        text, page_ref = _clean_text_block(buf_lines)
        if text:
            passages.append(
                PassageRecord(
                    seq_idx=len(passages),
                    raw_text=text,
                    heading=current_heading,
                    page_ref=page_ref,
                )
            )
        buf_lines = []
        buf_words = 0

    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            if buf_words >= target_passage_words:
                flush()
            continue

        # Skip pure metadata/comment lines
        if stripped.startswith("#META#") or stripped.startswith("######"):
            continue

        hm = HEADING_RE.match(stripped)
        if hm:
            flush()
            heading_text = PAGE_MARKER_RE.sub("", hm.group(2))
            heading_text = MILESTONE_RE.sub("", heading_text).strip()
            current_heading = heading_text[:200]
            continue

        # New paragraph marker '#' in OpenITI mARkdown
        if stripped.startswith("#") and buf_words >= target_passage_words:
            flush()

        buf_lines.append(stripped)
        buf_words += len(stripped.split())

        if buf_words >= int(target_passage_words * 1.4):
            flush()

    flush()

    merged_meta = {**header_meta, **ext_meta, "source_path": str(path)}
    doc = DocumentRecord(
        doc_id=doc_id,
        uri=uri,
        title=title,
        author=author,
        date_ah=date_ah,
        region=region,
        genre=genre,
        domain="arabic_premodern",
        source_type=source_type,
        token_count=0,
        metadata=merged_meta,
    )
    return doc, passages
