"""Unified page/line/word/bbox schema for OCR and HTR ingestion."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rediscover.core.models import DocumentRecord, PassageRecord


@dataclass
class OcrChar:
    char: str
    confidence: float = 1.0
    bbox: list[int] | None = None  # [x0, y0, x1, y1] in image pixels
    alts: list[tuple[str, float]] | None = None  # optional CTC top-k runner-up (char, prob) pairs


@dataclass
class OcrWord:
    text: str
    confidence: float = 1.0
    bbox: list[int] | None = None  # [x0, y0, x1, y1] in image pixels


@dataclass
class OcrLine:
    text: str
    confidence: float = 1.0
    bbox: list[int] | None = None  # [x0, y0, x1, y1] in image pixels
    words: list[OcrWord] = field(default_factory=list)
    chars: list[OcrChar] = field(default_factory=list)
    region_id: str = ""
    zone_role: str = ""


@dataclass
class OcrPage:
    page_num: int
    image_path: str
    text: str
    engine: str  # lemonade_vlm | kraken_wsl | gemini_vision
    model_used: str = ""
    confidence: float = 1.0
    illegible_ratio: float = 0.0
    damaged_flag: bool = False
    escalated_to_gemini: bool = False
    needs_gemini_escalation: bool = False
    damage_notes: str = ""
    translation: str = ""
    lines: list[OcrLine] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OcrDocument:
    doc_id: str
    title: str
    author: str = ""
    date_ah: int | None = None
    region: str = ""
    genre: str = ""
    domain: str = "arabic_premodern"
    pages: list[OcrPage] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "OcrDocument":
        data = json.loads(path.read_text(encoding="utf-8"))
        pages: list[OcrPage] = []
        for p in data.get("pages", []):
            lines = [
                OcrLine(
                    text=ln["text"],
                    confidence=float(ln.get("confidence", 1.0)),
                    bbox=ln.get("bbox"),
                    words=[
                        OcrWord(
                            text=w["text"],
                            confidence=float(w.get("confidence", 1.0)),
                            bbox=w.get("bbox"),
                        )
                        for w in ln.get("words", [])
                    ],
                    chars=[
                        OcrChar(
                            char=str(c.get("char", c.get("c", ""))),
                            confidence=float(c.get("confidence", c.get("conf", 1.0))),
                            bbox=c.get("bbox"),
                            alts=(
                                [(str(a[0]), float(a[1])) for a in c["alts"] if isinstance(a, (list, tuple)) and len(a) >= 2]
                                if c.get("alts")
                                else None
                            ),
                        )
                        for c in ln.get("chars", [])
                        if c.get("char") or c.get("c")
                    ],
                    region_id=str(ln.get("region_id") or ""),
                    zone_role=str(ln.get("zone_role") or ""),
                )
                for ln in p.get("lines", [])
            ]
            pages.append(
                OcrPage(
                    page_num=int(p["page_num"]),
                    image_path=str(p["image_path"]),
                    text=str(p["text"]),
                    engine=str(p.get("engine", "unknown")),
                    model_used=str(p.get("model_used", "")),
                    confidence=float(p.get("confidence", 1.0)),
                    illegible_ratio=float(p.get("illegible_ratio", 0.0)),
                    damaged_flag=bool(p.get("damaged_flag", False)),
                    escalated_to_gemini=bool(p.get("escalated_to_gemini", False)),
                    needs_gemini_escalation=bool(p.get("needs_gemini_escalation", False)),
                    damage_notes=str(p.get("damage_notes", "")),
                    translation=str(p.get("translation", "")),
                    lines=lines,
                    metadata=dict(p.get("metadata") or {}),
                )
            )
        return cls(
            doc_id=data["doc_id"],
            title=data.get("title", data["doc_id"]),
            author=data.get("author", ""),
            date_ah=data.get("date_ah"),
            region=data.get("region", ""),
            genre=data.get("genre", ""),
            domain=data.get("domain", "arabic_premodern"),
            pages=pages,
            metadata=data.get("metadata", {}),
        )

    def to_document_and_passages(self) -> tuple[DocumentRecord, list[PassageRecord], dict[int, OcrPage]]:
        """Convert OCR pages into standard Rediscover DocumentRecord + PassageRecords."""
        doc = DocumentRecord(
            doc_id=self.doc_id,
            uri=self.doc_id,
            title=self.title,
            author=self.author,
            date_ah=self.date_ah,
            region=self.region,
            genre=self.genre,
            domain=self.domain,
            source_type="ocr",
            metadata={
                **self.metadata,
                "ocr_page_count": len(self.pages),
                "ocr_damaged_pages": sum(1 for p in self.pages if p.damaged_flag),
                "ocr_gemini_escalated": sum(1 for p in self.pages if p.escalated_to_gemini),
            },
        )
        passages: list[PassageRecord] = []
        seq_to_page: dict[int, OcrPage] = {}
        for idx, page in enumerate(self.pages):
            text = page.text.strip()
            if not text and page.lines:
                text = "\n".join(ln.text for ln in page.lines if ln.text.strip())
            if not text:
                continue
            passages.append(
                PassageRecord(
                    seq_idx=len(passages),
                    raw_text=text,
                    heading=f"Folio {page.page_num} ({page.engine})",
                    page_ref=f"p.{page.page_num}",
                )
            )
            seq_to_page[len(passages) - 1] = page
        return doc, passages, seq_to_page
