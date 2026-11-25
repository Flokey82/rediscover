from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DocumentRecord:
    doc_id: str
    uri: str
    title: str
    author: str = ""
    date_ah: int | None = None
    region: str = ""
    genre: str = ""
    domain: str = "arabic_premodern"
    source_type: str = "openiti"
    token_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PassageRecord:
    seq_idx: int
    raw_text: str
    heading: str = ""
    page_ref: str = ""


@dataclass
class OccurrenceRecord:
    doc_id: str
    passage_seq: int
    surface_form: str
    normalized_form: str
    variant_key: str
    char_start: int
    char_end: int
    context_before: str
    context_after: str
    bbox: dict[str, Any] | None = None


@dataclass
class ClusterRecord:
    domain: str
    variant_key: str
    canonical_form: str
    variant_forms: dict[str, int]
    doc_count: int
    total_occurrences: int
    idf_score: float
    near_known_flag: bool = False
    near_known_match: str = ""
    max_context_sim: float = 0.0
    mean_context_sim: float = 0.0
    attestation_kind: str = "independent"  # independent | verbatim_reuse | mixed
    status: str = "candidate"
