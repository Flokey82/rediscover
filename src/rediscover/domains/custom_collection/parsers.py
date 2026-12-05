"""Multi-format document parsers for Bring-Your-Own-Source-Material ingestion.

Supports:
  - Plain text (`.txt`) & Markdown (`.md`) with optional YAML frontmatter or `Key: Value` headers
  - CSV / TSV (`.csv`, `.tsv`) tabular corpora (1 file -> 1 doc with rows as passages, OR grouped by `doc_id`)
  - JSON / JSONL (`.json`, `.jsonl`) structured records
  - TEI-XML / generic XML (`.xml`, `.tei`)
  - Rediscover OCR JSON (`.ocr.json`) — discovered alongside other formats for `run_pipeline`
"""

from __future__ import annotations

import csv
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import yaml

from rediscover.core.models import DocumentRecord, PassageRecord

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", ".xml", ".tei"}
)

_HEADER_KV_RE = re.compile(r"^(title|author|date|date_ce|year|region|genre|discipline|uri|doc_id)\s*:\s*(.+)$", re.I)
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")


def _parse_int_year(raw: Any) -> int | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)):
        return int(raw)
    s = str(raw).strip()
    m = re.search(r"(-?\d{1,4})\s*(bce|bc|ce|ad)?", s, re.I)
    if not m:
        return None
    yr = int(m.group(1))
    era = (m.group(2) or "").lower()
    if era in {"bce", "bc"} and yr > 0:
        yr = -yr
    return yr


def _chunk_paragraphs(text: str, heading: str = "", target_chars: int = 950) -> list[tuple[str, str]]:
    """Split text into paragraph-aligned chunks preserving optional section headings."""
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    if not paras:
        return []
    chunks: list[tuple[str, str]] = []
    buf: list[str] = []
    buf_len = 0
    cur_heading = heading

    for para in paras:
        m = _MD_HEADING_RE.match(para)
        if m and "\n" not in para:
            if buf:
                chunks.append((cur_heading, "\n\n".join(buf)))
                buf = []
                buf_len = 0
            cur_heading = m.group(2).strip()[:90]
            continue
        if buf and buf_len + len(para) > target_chars:
            chunks.append((cur_heading, "\n\n".join(buf)))
            buf = []
            buf_len = 0
        buf.append(para)
        buf_len += len(para) + 2

    if buf:
        chunks.append((cur_heading, "\n\n".join(buf)))
    return chunks


def _extract_frontmatter_and_body(raw_text: str) -> tuple[dict[str, Any], str]:
    text = raw_text.lstrip("\ufeff")
    meta: dict[str, Any] = {}
    if text.startswith("---\n") or text.startswith("---\r\n"):
        end_idx = text.find("\n---", 4)
        if end_idx != -1:
            fm_block = text[4:end_idx]
            try:
                parsed = yaml.safe_load(fm_block)
                if isinstance(parsed, dict):
                    meta.update({str(k).lower(): v for k, v in parsed.items()})
            except Exception:
                pass
            return meta, text[end_idx + 4 :].lstrip("\r\n")

    # Fallback: leading `Key: Value` metadata lines before first blank line
    lines = text.splitlines()
    consumed = 0
    for idx, ln in enumerate(lines[:12]):
        s = ln.strip()
        if not s:
            if consumed > 0:
                consumed = idx + 1
            break
        m = _HEADER_KV_RE.match(s)
        if m:
            meta[m.group(1).lower()] = m.group(2).strip()
            consumed = idx + 1
        else:
            break
    if consumed > 0:
        return meta, "\n".join(lines[consumed:]).lstrip()
    return meta, text


def _build_doc_record(
    path: Path,
    meta: dict[str, Any],
    domain: str,
    source_type: str,
    default_genre: str = "",
) -> DocumentRecord:
    stem_clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem).strip("_") or "doc"
    doc_id = str(meta.get("doc_id") or stem_clean)
    title = str(meta.get("title") or path.stem.replace("_", " ").replace("-", " ").title())
    author = str(meta.get("author") or "")
    yr = _parse_int_year(meta.get("date_ce") if meta.get("date_ce") is not None else (meta.get("date") or meta.get("year")))
    region = str(meta.get("region") or "")
    genre = str(meta.get("genre") or meta.get("discipline") or default_genre or "")
    uri = str(meta.get("uri") or f"{domain}:{doc_id}")
    extra_meta = {k: v for k, v in meta.items() if k not in {"doc_id", "title", "author", "date_ce", "date", "year", "region", "genre", "uri"}}
    return DocumentRecord(
        doc_id=doc_id,
        uri=uri,
        title=title,
        author=author,
        date_ah=yr,
        region=region,
        genre=genre,
        domain=domain,
        source_type=source_type,
        metadata=extra_meta,
    )


def parse_plain_or_markdown(
    path: Path,
    metadata: dict[str, Any] | None = None,
    domain: str = "custom_collection",
    source_type: str = "custom",
    default_genre: str = "",
) -> tuple[DocumentRecord, list[PassageRecord]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    fm, body = _extract_frontmatter_and_body(raw)
    merged = {**fm, **(metadata or {})}
    doc = _build_doc_record(path, merged, domain=domain, source_type=source_type, default_genre=default_genre)

    chunks = _chunk_paragraphs(body)
    if not chunks and body.strip():
        chunks = [("", body.strip())]
    passages = [
        PassageRecord(seq_idx=i, raw_text=txt, heading=hd, page_ref=f"p.{i + 1}")
        for i, (hd, txt) in enumerate(chunks)
    ]
    return doc, passages


def parse_delimited_table(
    path: Path,
    metadata: dict[str, Any] | None = None,
    domain: str = "custom_collection",
    source_type: str = "custom",
    default_genre: str = "",
) -> tuple[DocumentRecord, list[PassageRecord]]:
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh, delimiter=delim):
            rows.append({str(k).strip().lower(): str(v or "").strip() for k, v in row.items() if k})

    merged = dict(metadata or {})
    if rows:
        for key in ("title", "author", "region", "genre", "date", "date_ce", "year"):
            if key not in merged and rows[0].get(key):
                merged[key] = rows[0][key]

    doc = _build_doc_record(path, merged, domain=domain, source_type=source_type, default_genre=default_genre)
    passages: list[PassageRecord] = []
    text_keys = ("text", "raw_text", "content", "passage", "body", "transcription", "excerpt")
    for idx, r in enumerate(rows):
        txt = next((r[k] for k in text_keys if r.get(k)), "")
        if not txt:
            continue
        hd = r.get("heading") or r.get("section") or r.get("title") or ""
        pref = r.get("page_ref") or r.get("folio") or r.get("id") or f"row.{idx + 1}"
        passages.append(PassageRecord(seq_idx=len(passages), raw_text=txt, heading=hd[:90], page_ref=str(pref)))
    return doc, passages


def parse_json_or_jsonl(
    path: Path,
    metadata: dict[str, Any] | None = None,
    domain: str = "custom_collection",
    source_type: str = "custom",
    default_genre: str = "",
) -> tuple[DocumentRecord, list[PassageRecord]]:
    raw_text = path.read_text(encoding="utf-8", errors="replace").strip()
    records: list[dict[str, Any]] = []
    top_meta: dict[str, Any] = {}

    if path.suffix.lower() == ".jsonl":
        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj)
    else:
        obj = json.loads(raw_text)
        if isinstance(obj, dict):
            top_meta = {k.lower(): v for k, v in obj.items() if k.lower() not in {"passages", "records", "items", "text", "raw_text", "body"}}
            if isinstance(obj.get("passages"), list):
                records = [x if isinstance(x, dict) else {"text": str(x)} for x in obj["passages"]]
            elif isinstance(obj.get("records"), list):
                records = [x for x in obj["records"] if isinstance(x, dict)]
            else:
                txt = str(obj.get("text") or obj.get("raw_text") or obj.get("body") or "")
                records = [{"heading": hd, "text": chunk} for hd, chunk in _chunk_paragraphs(txt)]
        elif isinstance(obj, list):
            records = [x if isinstance(x, dict) else {"text": str(x)} for x in obj]

    merged = {**top_meta, **(metadata or {})}
    doc = _build_doc_record(path, merged, domain=domain, source_type=source_type, default_genre=default_genre)
    passages: list[PassageRecord] = []
    for idx, rec in enumerate(records):
        txt = str(rec.get("raw_text") or rec.get("text") or rec.get("content") or rec.get("body") or "").strip()
        if not txt:
            continue
        hd = str(rec.get("heading") or rec.get("title") or rec.get("section") or "").strip()[:90]
        pref = str(rec.get("page_ref") or rec.get("folio") or f"p.{idx + 1}")
        passages.append(PassageRecord(seq_idx=len(passages), raw_text=txt, heading=hd, page_ref=pref))
    return doc, passages


def parse_xml_or_tei(
    path: Path,
    metadata: dict[str, Any] | None = None,
    domain: str = "custom_collection",
    source_type: str = "custom",
    default_genre: str = "",
) -> tuple[DocumentRecord, list[PassageRecord]]:
    root = ET.parse(path).getroot()
    extracted_meta: dict[str, Any] = {}
    for el in root.iter():
        local = el.tag.rsplit("}", 1)[-1].lower()
        txt = " ".join("".join(el.itertext()).split()).strip()
        if not txt:
            continue
        if local == "title" and "title" not in extracted_meta:
            extracted_meta["title"] = txt[:140]
        elif local == "author" and "author" not in extracted_meta:
            extracted_meta["author"] = txt[:100]
        elif local == "date" and "date" not in extracted_meta:
            extracted_meta["date"] = el.attrib.get("when") or txt[:40]

    merged = {**extracted_meta, **(metadata or {})}
    doc = _build_doc_record(path, merged, domain=domain, source_type=source_type, default_genre=default_genre)

    # Extract body <ab>, <p>, or <seg> blocks cleanly
    body_el = None
    for el in root.iter():
        if el.tag.rsplit("}", 1)[-1].lower() == "body":
            body_el = el
            break
    scan_root = body_el if body_el is not None else root

    blocks: list[str] = []
    for el in scan_root.iter():
        local = el.tag.rsplit("}", 1)[-1].lower()
        if local in {"p", "ab", "entry", "item"}:
            txt = " ".join("".join(el.itertext()).split()).strip()
            if len(txt) >= 12:
                blocks.append(txt)
    if not blocks:
        full_txt = " ".join("".join(scan_root.itertext()).split()).strip()
        if full_txt:
            blocks = [full_txt]

    passages = [
        PassageRecord(seq_idx=i, raw_text=blk, heading="", page_ref=f"sec.{i + 1}")
        for i, blk in enumerate(blocks)
    ]
    return doc, passages


def parse_source_file(
    path: Path,
    metadata: dict[str, Any] | None = None,
    domain: str = "custom_collection",
    source_type: str = "custom",
    default_genre: str = "",
) -> tuple[DocumentRecord, list[PassageRecord]]:
    """Dispatch any supported file format into `(DocumentRecord, list[PassageRecord])`."""
    ext = path.suffix.lower()
    if ext in {".txt", ".md", ".markdown"}:
        return parse_plain_or_markdown(path, metadata=metadata, domain=domain, source_type=source_type, default_genre=default_genre)
    if ext in {".csv", ".tsv"}:
        return parse_delimited_table(path, metadata=metadata, domain=domain, source_type=source_type, default_genre=default_genre)
    if ext in {".json", ".jsonl"}:
        return parse_json_or_jsonl(path, metadata=metadata, domain=domain, source_type=source_type, default_genre=default_genre)
    if ext in {".xml", ".tei"}:
        return parse_xml_or_tei(path, metadata=metadata, domain=domain, source_type=source_type, default_genre=default_genre)
    return parse_plain_or_markdown(path, metadata=metadata, domain=domain, source_type=source_type, default_genre=default_genre)


def discover_source_files(source_dir: Path) -> list[Path]:
    """Recursively discover all ingestible source files (skipping manifests and macOS junk)."""
    if source_dir.is_file():
        return [source_dir]
    skip_names = {"collection.yaml", "collection.yml", "collection.json", "manifest.json", "readme.md"}
    files: list[Path] = []
    for p in sorted(source_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name.startswith("._") or p.name.startswith("."):
            continue
        if p.name.lower() in skip_names:
            continue
        if p.name.endswith(".ocr.json") or p.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(p)
    return files
