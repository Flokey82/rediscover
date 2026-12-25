"""Canonical Historical Correspondence Standard (`correspondence_v1`), TEI-CMIF & Social Graph Exporter.

Bridges digitized historical correspondence & news-dispatch archives (e.g. ÖNB *Fuggerzeitungen*,
Wienbibliothek Digital *Korrespondenzen*, Cairo Genizah letters, UK *Prize Papers*) to:
  1. `correspondence.jsonl`  — Canonical Frictionless JSONL (1 logical letter/dispatch per row,
                               multi-canvas IIIF anchors, dual-layer image vs. text licensing,
                               layered diplomatic/normalized/English texts, OCR & model provenance)
  2. `cmif.xml`              — Valid TEI-XML `<correspDesc>` / CMIF interchange index
                               (compatible with BBAW *correspSearch* & Austrian ÖAW portals)
  3. `social_graph.json` &   — Directed, dated, signed, evidence-anchored social & geographic
     `social_graph.graphml`    network export (loadable in Rediscover Social `:8089`, Gephi, NetworkX)
  4. `datapackage.json` &    — Frictionless Data Package descriptor with SHA-256 checksums and
     `DATA_CARD.md`            explicit image-rights vs. text-rights provenance guardrails.

Also provides bidirectional conversion with `rediscover.social.store.SocialStore` and a lightweight
archive-metadata routing constraint helper (`constrain_route_by_archive_prior`) so correspondence
collections with known archival catalog metadata avoid cross-script visual router misfires.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.dom import minidom

SCHEMA_VERSION = "rediscover.correspondence.v1"
TEI_NS = "http://www.tei-c.org/ns/1.0"
GRAPHML_NS = "http://graphml.graphdrawing.org/xmlns"

VALID_CORRESP_KINDS: tuple[str, ...] = (
    "letter",
    "avviso_dispatch",
    "postcard",
    "docket_endorsement",
    "council_protocol",
    "diary_entry",
)

VALID_CANVAS_ROLES: tuple[str, ...] = (
    "body",
    "address_docket",
    "endorsement",
    "enclosure",
    "blank",
    "flyleaf",
)

COMMERCIAL_SAFE_IMAGE_LICENSES: frozenset[str] = frozenset(
    {
        "cc0",
        "cc0-1.0",
        "pdm",
        "pdm-1.0",
        "pdm 1.0",
        "public domain",
        "public-domain",
        "public domain mark 1.0",
        "cc-by-4.0",
        "cc-by-3.0",
        "cc-by-2.0",
        "cc-by-sa-4.0",
        "apache-2.0",
        "mit",
    }
)

# Archive-level visual routing priors for known correspondence corpora (prevents cross-script
# visual router misfires on sparse stationery, artistic ink, or 16th-c. paper Kanzleischrift).
ARCHIVE_ROUTE_PRIORS: dict[str, dict[str, Any]] = {
    "fuggerzeitungen": {
        "allowed_routes": [
            "german_kanzlei",
            "european_early_modern",
            "western_humanist_16c",
            "german_kurrent",
        ],
        "default_route": "german_kanzlei",
        "note": "1568-1605 Habsburg newsletters (primarily German Kanzleischrift & Italian/French/Latin avvisi).",
    },
    "wienbibliothek_kurrent": {
        "allowed_routes": [
            "german_kurrent",
            "modern_cursive_19_20c",
            "european_early_modern",
        ],
        "default_route": "german_kurrent",
        "note": "18th-early 20th c. Viennese correspondence (primarily Austrian German Kurrent + Latin Fremdwortschreibung).",
    },
    "prize_papers": {
        "allowed_routes": [
            "european_early_modern",
            "german_kurrent",
            "german_kanzlei",
            "western_humanist_16c",
            "modern_cursive_19_20c",
        ],
        "default_route": "european_early_modern",
        "note": "1652-1815 multilingual maritime correspondence.",
    },
}


def is_commercial_safe_image_license(image_license: str) -> bool:
    """Conservative dual-layer license check for underlying manuscript scans."""
    norm = (image_license or "").strip().lower()
    if not norm:
        return False
    if "nc" in re.split(r"[\s\-_/]+", norm) or "inquiry" in norm or "restricted" in norm:
        return False
    return norm in COMMERCIAL_SAFE_IMAGE_LICENSES


def _norm_key(text: str) -> str:
    s = unicodedata.normalize("NFKD", (text or "").strip().lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "unknown"


def _parse_year_ce(date_iso: str, fallback: int | None = None) -> int | None:
    if fallback is not None:
        return int(fallback)
    m = re.match(r"^\s*(-?\d{3,4})", str(date_iso or ""))
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None


@dataclass
class CorrespActor:
    raw: str
    canonical: str = ""
    role: str = ""
    authority_uri: str = ""
    anonymous: bool = False

    def display_name(self) -> str:
        return (self.canonical or self.raw or ("Anonymous" if self.anonymous else "")).strip()

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "CorrespActor | None":
        if not d:
            return None
        return cls(
            raw=str(d.get("raw", "") or ""),
            canonical=str(d.get("canonical", "") or ""),
            role=str(d.get("role", "") or ""),
            authority_uri=str(d.get("authority_uri", "") or ""),
            anonymous=bool(d.get("anonymous", False)),
        )


@dataclass
class CorrespPlace:
    raw: str
    modern: str = ""
    country: str = ""
    authority_uri: str = ""

    def display_name(self) -> str:
        return (self.modern or self.raw or "").strip()

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "CorrespPlace | None":
        if not d:
            return None
        return cls(
            raw=str(d.get("raw", "") or ""),
            modern=str(d.get("modern", "") or ""),
            country=str(d.get("country", "") or ""),
            authority_uri=str(d.get("authority_uri", "") or ""),
        )


@dataclass
class CanvasRef:
    canvas_uri: str
    folio_label: str = ""
    role: str = "body"
    image_url: str = ""
    local_path: str = ""
    is_blank: bool = False
    rotation_deg: int = 0

    def __post_init__(self) -> None:
        if self.role not in VALID_CANVAS_ROLES:
            self.role = "body"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CanvasRef":
        return cls(
            canvas_uri=str(d.get("canvas_uri", "") or ""),
            folio_label=str(d.get("folio_label", "") or ""),
            role=str(d.get("role", "body") or "body"),
            image_url=str(d.get("image_url", "") or ""),
            local_path=str(d.get("local_path", "") or ""),
            is_blank=bool(d.get("is_blank", False)),
            rotation_deg=int(d.get("rotation_deg", 0) or 0),
        )


@dataclass
class OcrProvenance:
    engine: str = ""
    model_id: str = ""
    model_version: str = ""
    seg_model_id: str = ""
    mean_confidence: float | None = None
    synthetic_augmented: bool = False
    transcription_method: str = "htr"
    timestamp_utc: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "OcrProvenance":
        if not d:
            return cls()
        mc = d.get("mean_confidence")
        return cls(
            engine=str(d.get("engine", "") or ""),
            model_id=str(d.get("model_id", "") or ""),
            model_version=str(d.get("model_version", "") or ""),
            seg_model_id=str(d.get("seg_model_id", "") or ""),
            mean_confidence=float(mc) if mc is not None else None,
            synthetic_augmented=bool(d.get("synthetic_augmented", False)),
            transcription_method=str(d.get("transcription_method", "htr") or "htr"),
            timestamp_utc=str(d.get("timestamp_utc", "") or ""),
        )


@dataclass
class SignedInteraction:
    src: str
    dst: str
    kind: str = "mentions"
    polarity: float = 0.0
    sign: str = "neutral"
    topic: str = "general"
    summary: str = ""
    quote: str = ""
    canvas_uri: str = ""
    confidence: str = "medium"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SignedInteraction":
        pol = float(d.get("polarity", 0.0) or 0.0)
        sign = str(d.get("sign") or ("positive" if pol > 0.15 else ("negative" if pol < -0.15 else "neutral")))
        return cls(
            src=str(d.get("src", "") or ""),
            dst=str(d.get("dst", "") or ""),
            kind=str(d.get("kind", "mentions") or "mentions"),
            polarity=max(-1.0, min(1.0, pol)),
            sign=sign,
            topic=str(d.get("topic", "general") or "general"),
            summary=str(d.get("summary", "") or ""),
            quote=str(d.get("quote", "") or ""),
            canvas_uri=str(d.get("canvas_uri", "") or ""),
            confidence=str(d.get("confidence", "medium") or "medium"),
        )


@dataclass
class CorrespondenceRecord:
    """Canonical record for one logical historical letter, postcard, or news dispatch."""

    corresp_id: str
    archive: str
    shelfmark: str = ""
    title: str = ""
    corresp_kind: str = "letter"
    iiif_manifest_url: str = ""
    source_url: str = ""
    canvases: list[CanvasRef] = field(default_factory=list)
    image_license: str = ""
    text_license: str = "CC-BY-4.0"
    redistribute_images: bool = False
    sender: CorrespActor | None = None
    recipient: CorrespActor | None = None
    origin_place: CorrespPlace | None = None
    dest_place: CorrespPlace | None = None
    date_sent_iso: str = ""
    date_not_before: str = ""
    date_not_after: str = ""
    date_received_iso: str = ""
    date_ce: int | None = None
    date_display: str = ""
    languages: list[str] = field(default_factory=list)
    scripts: list[str] = field(default_factory=list)
    hand_style: str = ""
    diplomatic_text: str = ""
    normalized_text: str = ""
    english_translation: str = ""
    english_summary: str = ""
    tone: str = ""
    topics: list[str] = field(default_factory=list)
    ocr_provenance: OcrProvenance = field(default_factory=OcrProvenance)
    translation_model: str = ""
    human_verified: bool = False
    mentioned_actors: list[CorrespActor] = field(default_factory=list)
    mentioned_places: list[CorrespPlace] = field(default_factory=list)
    interactions: list[SignedInteraction] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.corresp_kind not in VALID_CORRESP_KINDS:
            raise ValueError(f"Invalid corresp_kind {self.corresp_kind!r}; expected one of {VALID_CORRESP_KINDS}")
        if self.date_ce is None:
            self.date_ce = _parse_year_ce(self.date_sent_iso or self.date_not_before or self.date_display)
        # Never allow raw image redistribution unless the declared image license is commercial-safe/PDM.
        if self.redistribute_images and not is_commercial_safe_image_license(self.image_license):
            self.redistribute_images = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema_version"] = SCHEMA_VERSION
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CorrespondenceRecord":
        return cls(
            corresp_id=str(d["corresp_id"]),
            archive=str(d["archive"]),
            shelfmark=str(d.get("shelfmark", "") or ""),
            title=str(d.get("title", "") or ""),
            corresp_kind=str(d.get("corresp_kind", "letter") or "letter"),
            iiif_manifest_url=str(d.get("iiif_manifest_url", "") or ""),
            source_url=str(d.get("source_url", "") or ""),
            canvases=[CanvasRef.from_dict(c) for c in (d.get("canvases") or [])],
            image_license=str(d.get("image_license", "") or ""),
            text_license=str(d.get("text_license", "CC-BY-4.0") or "CC-BY-4.0"),
            redistribute_images=bool(d.get("redistribute_images", False)),
            sender=CorrespActor.from_dict(d.get("sender")),
            recipient=CorrespActor.from_dict(d.get("recipient")),
            origin_place=CorrespPlace.from_dict(d.get("origin_place")),
            dest_place=CorrespPlace.from_dict(d.get("dest_place")),
            date_sent_iso=str(d.get("date_sent_iso", "") or ""),
            date_not_before=str(d.get("date_not_before", "") or ""),
            date_not_after=str(d.get("date_not_after", "") or ""),
            date_received_iso=str(d.get("date_received_iso", "") or ""),
            date_ce=int(d["date_ce"]) if d.get("date_ce") is not None else None,
            date_display=str(d.get("date_display", "") or ""),
            languages=[str(x) for x in (d.get("languages") or [])],
            scripts=[str(x) for x in (d.get("scripts") or [])],
            hand_style=str(d.get("hand_style", "") or ""),
            diplomatic_text=str(d.get("diplomatic_text", "") or ""),
            normalized_text=str(d.get("normalized_text", "") or ""),
            english_translation=str(d.get("english_translation", "") or ""),
            english_summary=str(d.get("english_summary", "") or ""),
            tone=str(d.get("tone", "") or ""),
            topics=[str(x) for x in (d.get("topics") or [])],
            ocr_provenance=OcrProvenance.from_dict(d.get("ocr_provenance")),
            translation_model=str(d.get("translation_model", "") or ""),
            human_verified=bool(d.get("human_verified", False)),
            mentioned_actors=[
                a for a in (CorrespActor.from_dict(x) for x in (d.get("mentioned_actors") or [])) if a is not None
            ],
            mentioned_places=[
                p for p in (CorrespPlace.from_dict(x) for x in (d.get("mentioned_places") or [])) if p is not None
            ],
            interactions=[SignedInteraction.from_dict(x) for x in (d.get("interactions") or [])],
            extra=dict(d.get("extra") or {}),
        )


# ---------------------------------------------------------------------------
# Archive-Metadata Visual Routing Prior
# ---------------------------------------------------------------------------


def constrain_route_by_archive_prior(
    route_result: dict[str, Any],
    *,
    archive_prior: str | None = None,
    allowed_routes: list[str] | None = None,
    fallback_route: str | None = None,
) -> dict[str, Any]:
    """Constrain a visual `PaleographicCnnRouter` prediction using known archival catalog metadata.

    Prevents blind 24-way routing from misclassifying 19th-c. Viennese personal Kurrent as Greek
    Uncial / Arabic Naskh or 16th-c. German Kanzleischrift paper dispatches as Latin Humanist when
    catalog metadata already constrains the candidate paleographic routes.
    """
    from rediscover.ocr.script_router import ROUTER_ROUTES

    prior_cfg = ARCHIVE_ROUTE_PRIORS.get((archive_prior or "").strip().lower(), {})
    allowed = list(allowed_routes or prior_cfg.get("allowed_routes") or [])
    default_r = fallback_route or prior_cfg.get("default_route") or (allowed[0] if allowed else "")

    out = dict(route_result or {})
    if not allowed:
        return out

    allowed_set = set(allowed)
    raw_probs: dict[str, float] = {}
    if isinstance(out.get("route_probs"), dict):
        for k, v in out["route_probs"].items():
            raw_probs[str(k)] = float(v or 0.0)
    for item in out.get("top_routes") or []:
        if isinstance(item, dict) and item.get("route"):
            raw_probs[str(item["route"])] = max(raw_probs.get(str(item["route"]), 0.0), float(item.get("prob", 0.0) or 0.0))

    cand_scores = {r: raw_probs.get(r, 0.0) for r in allowed_set if r in raw_probs}
    total = sum(cand_scores.values())
    if total > 1e-6:
        norm_scores = sorted(
            ((r, p / total) for r, p in cand_scores.items()),
            key=lambda kv: kv[1],
            reverse=True,
        )
        chosen, chosen_conf = norm_scores[0]
        source = "constrained_router"
    else:
        chosen = default_r if default_r in ROUTER_ROUTES else allowed[0]
        chosen_conf = 0.0
        norm_scores = [(chosen, 1.0)]
        source = "archive_default_fallback"

    meta = ROUTER_ROUTES.get(chosen, {})
    out["unconstrained_route"] = out.get("primary_route") or out.get("route")
    out["primary_route"] = chosen
    out["route"] = chosen
    out["route_confidence"] = round(float(chosen_conf), 4)
    out["constrained_top_routes"] = [{"route": r, "prob": round(float(p), 4)} for r, p in norm_scores[:4]]
    out["archive_prior_applied"] = archive_prior or "custom_allowed_routes"
    out["archive_prior_source"] = source
    if meta:
        out["kraken_preset"] = meta.get("kraken_preset", out.get("kraken_preset"))
        out["primary_script"] = meta.get("script", out.get("primary_script"))
        out["primary_region"] = meta.get("region", out.get("primary_region"))
    return out


# ---------------------------------------------------------------------------
# JSONL Load / Save
# ---------------------------------------------------------------------------


def write_correspondence_jsonl(records: list[CorrespondenceRecord], path: Path | str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
    return out_path


def load_correspondence_jsonl(path: Path | str) -> list[CorrespondenceRecord]:
    src = Path(path)
    records: list[CorrespondenceRecord] = []
    with src.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            records.append(CorrespondenceRecord.from_dict(json.loads(s)))
    return records


# ---------------------------------------------------------------------------
# TEI-XML CMIF Interchange Exporter
# ---------------------------------------------------------------------------


def _pretty_xml(elem: ET.Element) -> str:
    raw = ET.tostring(elem, encoding="utf-8", xml_declaration=True)
    parsed = minidom.parseString(raw)
    lines = [ln for ln in parsed.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8").splitlines() if ln.strip()]
    return "\n".join(lines) + "\n"


def build_cmif_xml(
    records: list[CorrespondenceRecord],
    *,
    title: str = "Rediscover Historical Correspondence Index (CMIF)",
    publisher: str = "Rediscover Research Platform",
    bundle_url: str = "",
    text_license: str = "CC-BY-4.0",
) -> str:
    """Serialize correspondence records to valid TEI-XML `<correspDesc>` CMIF format."""
    ET.register_namespace("", TEI_NS)
    tei = ET.Element(f"{{{TEI_NS}}}TEI")
    header = ET.SubElement(tei, f"{{{TEI_NS}}}teiHeader")
    file_desc = ET.SubElement(header, f"{{{TEI_NS}}}fileDesc")

    title_stmt = ET.SubElement(file_desc, f"{{{TEI_NS}}}titleStmt")
    t_el = ET.SubElement(title_stmt, f"{{{TEI_NS}}}title")
    t_el.text = title
    editor = ET.SubElement(title_stmt, f"{{{TEI_NS}}}editor")
    editor.text = publisher

    pub_stmt = ET.SubElement(file_desc, f"{{{TEI_NS}}}publicationStmt")
    pub = ET.SubElement(pub_stmt, f"{{{TEI_NS}}}publisher")
    pub.text = publisher
    if bundle_url:
        idno = ET.SubElement(pub_stmt, f"{{{TEI_NS}}}idno", {"type": "url"})
        idno.text = bundle_url
    date_el = ET.SubElement(pub_stmt, f"{{{TEI_NS}}}date", {"when": datetime.now(timezone.utc).strftime("%Y-%m-%d")})
    date_el.text = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    avail = ET.SubElement(pub_stmt, f"{{{TEI_NS}}}availability")
    lic = ET.SubElement(avail, f"{{{TEI_NS}}}licence")
    lic.text = text_license

    source_desc = ET.SubElement(file_desc, f"{{{TEI_NS}}}sourceDesc")
    archives = sorted({r.archive for r in records if r.archive})
    for idx, arch in enumerate(archives or ["rediscover_correspondence"], start=1):
        bibl = ET.SubElement(source_desc, f"{{{TEI_NS}}}bibl", {"type": "online", "xml:id": f"src_{idx}"})
        bibl.text = arch
    archive_to_src = {arch: f"#src_{idx}" for idx, arch in enumerate(archives or ["rediscover_correspondence"], start=1)}

    profile_desc = ET.SubElement(header, f"{{{TEI_NS}}}profileDesc")
    for rec in records:
        cd_attrib: dict[str, str] = {"key": rec.corresp_id}
        if rec.archive in archive_to_src:
            cd_attrib["source"] = archive_to_src[rec.archive]
        ref_url = rec.source_url or rec.iiif_manifest_url
        if ref_url:
            cd_attrib["ref"] = ref_url
        cd = ET.SubElement(profile_desc, f"{{{TEI_NS}}}correspDesc", cd_attrib)

        sent = ET.SubElement(cd, f"{{{TEI_NS}}}correspAction", {"type": "sent"})
        if rec.sender and rec.sender.display_name():
            pa = {"ref": rec.sender.authority_uri} if rec.sender.authority_uri else {}
            p = ET.SubElement(sent, f"{{{TEI_NS}}}persName", pa)
            p.text = rec.sender.display_name()
        elif rec.sender and rec.sender.anonymous:
            p = ET.SubElement(sent, f"{{{TEI_NS}}}persName")
            p.text = "Anonymous"
        if rec.origin_place and rec.origin_place.display_name():
            pla = {"ref": rec.origin_place.authority_uri} if rec.origin_place.authority_uri else {}
            pl = ET.SubElement(sent, f"{{{TEI_NS}}}placeName", pla)
            pl.text = rec.origin_place.display_name()
        d_attrib: dict[str, str] = {}
        if rec.date_sent_iso:
            d_attrib["when"] = rec.date_sent_iso
        else:
            if rec.date_not_before:
                d_attrib["notBefore"] = rec.date_not_before
            if rec.date_not_after:
                d_attrib["notAfter"] = rec.date_not_after
            if not d_attrib and rec.date_ce is not None:
                d_attrib["when"] = f"{rec.date_ce:04d}" if rec.date_ce >= 0 else str(rec.date_ce)
        if d_attrib or rec.date_display:
            d_el = ET.SubElement(sent, f"{{{TEI_NS}}}date", d_attrib)
            d_el.text = rec.date_display or rec.date_sent_iso

        if rec.recipient or rec.dest_place or rec.date_received_iso:
            rcvd = ET.SubElement(cd, f"{{{TEI_NS}}}correspAction", {"type": "received"})
            if rec.recipient and rec.recipient.display_name():
                pa = {"ref": rec.recipient.authority_uri} if rec.recipient.authority_uri else {}
                p = ET.SubElement(rcvd, f"{{{TEI_NS}}}persName", pa)
                p.text = rec.recipient.display_name()
            if rec.dest_place and rec.dest_place.display_name():
                pla = {"ref": rec.dest_place.authority_uri} if rec.dest_place.authority_uri else {}
                pl = ET.SubElement(rcvd, f"{{{TEI_NS}}}placeName", pla)
                pl.text = rec.dest_place.display_name()
            if rec.date_received_iso:
                rd = ET.SubElement(rcvd, f"{{{TEI_NS}}}date", {"when": rec.date_received_iso})
                rd.text = rec.date_received_iso

        note_parts = [f"kind={rec.corresp_kind}"]
        if rec.shelfmark:
            note_parts.append(f"shelfmark={rec.shelfmark}")
        if rec.image_license:
            note_parts.append(f"image_license={rec.image_license}")
        note_parts.append(f"human_verified={str(rec.human_verified).lower()}")
        n_meta = ET.SubElement(cd, f"{{{TEI_NS}}}note", {"type": "rediscover_provenance"})
        n_meta.text = "; ".join(note_parts)

        if rec.iiif_manifest_url:
            n_iiif = ET.SubElement(cd, f"{{{TEI_NS}}}note", {"type": "iiif_manifest"})
            ET.SubElement(n_iiif, f"{{{TEI_NS}}}ref", {"target": rec.iiif_manifest_url}).text = rec.iiif_manifest_url

    text_el = ET.SubElement(tei, f"{{{TEI_NS}}}text")
    body = ET.SubElement(text_el, f"{{{TEI_NS}}}body")
    p_stub = ET.SubElement(body, f"{{{TEI_NS}}}p")
    p_stub.text = "CMIF metadata index generated by Rediscover; full diplomatic & translated texts are stored in correspondence.jsonl."
    return _pretty_xml(tei)


# ---------------------------------------------------------------------------
# Derived Social & Geographic Graph Builder (JSON + GraphML)
# ---------------------------------------------------------------------------


def build_social_graph_from_correspondence(records: list[CorrespondenceRecord]) -> dict[str, Any]:
    """Project `CorrespondenceRecord`s into a dated, signed, evidence-anchored social & place graph."""
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    def _ensure_node(
        *,
        kind: str,
        label: str,
        authority_uri: str = "",
        role: str = "",
        date_ce: int | None = None,
    ) -> str:
        clean_label = (label or "").strip()
        nid = f"{kind}:{_norm_key(authority_uri or clean_label)}"
        if nid not in nodes:
            nodes[nid] = {
                "id": nid,
                "kind": kind,
                "label": clean_label,
                "authority_uri": authority_uri,
                "role": role,
                "mention_count": 0,
                "date_min_ce": date_ce,
                "date_max_ce": date_ce,
            }
        n = nodes[nid]
        n["mention_count"] += 1
        if authority_uri and not n["authority_uri"]:
            n["authority_uri"] = authority_uri
        if role and not n["role"]:
            n["role"] = role
        if date_ce is not None:
            n["date_min_ce"] = date_ce if n["date_min_ce"] is None else min(n["date_min_ce"], date_ce)
            n["date_max_ce"] = date_ce if n["date_max_ce"] is None else max(n["date_max_ce"], date_ce)
        return nid

    for rec in records:
        primary_canvas = next((c.canvas_uri for c in rec.canvases if not c.is_blank and c.canvas_uri), "")
        sender_id: str | None = None
        recipient_id: str | None = None
        origin_id: str | None = None
        dest_id: str | None = None

        if rec.sender and rec.sender.display_name() and not rec.sender.anonymous:
            sender_id = _ensure_node(
                kind="actor",
                label=rec.sender.display_name(),
                authority_uri=rec.sender.authority_uri,
                role=rec.sender.role,
                date_ce=rec.date_ce,
            )
        if rec.recipient and rec.recipient.display_name() and not rec.recipient.anonymous:
            recipient_id = _ensure_node(
                kind="actor",
                label=rec.recipient.display_name(),
                authority_uri=rec.recipient.authority_uri,
                role=rec.recipient.role,
                date_ce=rec.date_ce,
            )
        if rec.origin_place and rec.origin_place.display_name():
            origin_id = _ensure_node(
                kind="place",
                label=rec.origin_place.display_name(),
                authority_uri=rec.origin_place.authority_uri,
                date_ce=rec.date_ce,
            )
        if rec.dest_place and rec.dest_place.display_name():
            dest_id = _ensure_node(
                kind="place",
                label=rec.dest_place.display_name(),
                authority_uri=rec.dest_place.authority_uri,
                date_ce=rec.date_ce,
            )

        # 1. Direct correspondence / dispatch edge
        if sender_id and recipient_id:
            edges.append(
                {
                    "id": f"e{len(edges) + 1}",
                    "source": sender_id,
                    "target": recipient_id,
                    "kind": "sent_to",
                    "polarity": 0.0,
                    "sign": "neutral",
                    "topic": rec.topics[0] if rec.topics else rec.corresp_kind,
                    "date_ce": rec.date_ce,
                    "date_iso": rec.date_sent_iso,
                    "corresp_id": rec.corresp_id,
                    "canvas_uri": primary_canvas,
                    "quote": rec.english_summary[:240],
                }
            )
        elif origin_id and recipient_id:
            # Classic anonymous Fuggerzeitungen avviso ("News from Antwerp -> Philipp Eduard Fugger")
            edges.append(
                {
                    "id": f"e{len(edges) + 1}",
                    "source": origin_id,
                    "target": recipient_id,
                    "kind": "reported_from",
                    "polarity": 0.0,
                    "sign": "neutral",
                    "topic": rec.topics[0] if rec.topics else rec.corresp_kind,
                    "date_ce": rec.date_ce,
                    "date_iso": rec.date_sent_iso,
                    "corresp_id": rec.corresp_id,
                    "canvas_uri": primary_canvas,
                    "quote": rec.english_summary[:240],
                }
            )

        if origin_id and dest_id and origin_id != dest_id:
            edges.append(
                {
                    "id": f"e{len(edges) + 1}",
                    "source": origin_id,
                    "target": dest_id,
                    "kind": "dispatched_to",
                    "polarity": 0.0,
                    "sign": "neutral",
                    "topic": rec.corresp_kind,
                    "date_ce": rec.date_ce,
                    "date_iso": rec.date_sent_iso,
                    "corresp_id": rec.corresp_id,
                    "canvas_uri": primary_canvas,
                    "quote": "",
                }
            )

        # 2. Mentioned actors (anchored from sender or origin city)
        anchor_id = sender_id or origin_id or recipient_id
        for ma in rec.mentioned_actors:
            if not ma.display_name():
                continue
            mid = _ensure_node(
                kind="actor",
                label=ma.display_name(),
                authority_uri=ma.authority_uri,
                role=ma.role,
                date_ce=rec.date_ce,
            )
            if anchor_id and anchor_id != mid:
                edges.append(
                    {
                        "id": f"e{len(edges) + 1}",
                        "source": anchor_id,
                        "target": mid,
                        "kind": "mentions_actor",
                        "polarity": 0.0,
                        "sign": "neutral",
                        "topic": rec.topics[0] if rec.topics else "mention",
                        "date_ce": rec.date_ce,
                        "date_iso": rec.date_sent_iso,
                        "corresp_id": rec.corresp_id,
                        "canvas_uri": primary_canvas,
                        "quote": "",
                    }
                )

        # 3. Mentioned places
        for mp in rec.mentioned_places:
            if mp.display_name():
                _ensure_node(
                    kind="place",
                    label=mp.display_name(),
                    authority_uri=mp.authority_uri,
                    date_ce=rec.date_ce,
                )

        # 4. Signed interpersonal / political interactions
        for inter in rec.interactions:
            if not inter.src.strip() or not inter.dst.strip():
                continue
            s_id = _ensure_node(kind="actor", label=inter.src, date_ce=rec.date_ce)
            t_id = _ensure_node(kind="actor", label=inter.dst, date_ce=rec.date_ce)
            edges.append(
                {
                    "id": f"e{len(edges) + 1}",
                    "source": s_id,
                    "target": t_id,
                    "kind": inter.kind,
                    "polarity": round(float(inter.polarity), 3),
                    "sign": inter.sign,
                    "topic": inter.topic,
                    "date_ce": rec.date_ce,
                    "date_iso": rec.date_sent_iso,
                    "corresp_id": rec.corresp_id,
                    "canvas_uri": inter.canvas_uri or primary_canvas,
                    "quote": inter.quote[:240],
                }
            )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stats": {
            "records": len(records),
            "nodes": len(nodes),
            "actor_nodes": sum(1 for n in nodes.values() if n["kind"] == "actor"),
            "place_nodes": sum(1 for n in nodes.values() if n["kind"] == "place"),
            "edges": len(edges),
        },
        "nodes": sorted(nodes.values(), key=lambda x: (-x["mention_count"], x["id"])),
        "edges": edges,
    }


def build_graphml_xml(graph: dict[str, Any]) -> str:
    """Serialize a derived social graph dict to standard GraphML XML (Gephi / NetworkX ready)."""
    ET.register_namespace("", GRAPHML_NS)
    root = ET.Element(f"{{{GRAPHML_NS}}}graphml")

    node_keys = [
        ("n_kind", "kind", "string"),
        ("n_label", "label", "string"),
        ("n_auth", "authority_uri", "string"),
        ("n_role", "role", "string"),
        ("n_mentions", "mention_count", "int"),
        ("n_dmin", "date_min_ce", "int"),
        ("n_dmax", "date_max_ce", "int"),
    ]
    edge_keys = [
        ("e_kind", "kind", "string"),
        ("e_pol", "polarity", "double"),
        ("e_sign", "sign", "string"),
        ("e_topic", "topic", "string"),
        ("e_date", "date_ce", "int"),
        ("e_iso", "date_iso", "string"),
        ("e_cid", "corresp_id", "string"),
        ("e_canvas", "canvas_uri", "string"),
        ("e_quote", "quote", "string"),
    ]
    for kid, aname, atype in node_keys:
        ET.SubElement(root, f"{{{GRAPHML_NS}}}key", {"id": kid, "for": "node", "attr.name": aname, "attr.type": atype})
    for kid, aname, atype in edge_keys:
        ET.SubElement(root, f"{{{GRAPHML_NS}}}key", {"id": kid, "for": "edge", "attr.name": aname, "attr.type": atype})

    g_el = ET.SubElement(root, f"{{{GRAPHML_NS}}}graph", {"id": "rediscover_correspondence_graph", "edgedefault": "directed"})

    for n in graph.get("nodes", []):
        ne = ET.SubElement(g_el, f"{{{GRAPHML_NS}}}node", {"id": str(n["id"])})
        for kid, aname, _ in node_keys:
            val = n.get(aname)
            if val is not None and val != "":
                de = ET.SubElement(ne, f"{{{GRAPHML_NS}}}data", {"key": kid})
                de.text = str(val)

    for e in graph.get("edges", []):
        ee = ET.SubElement(
            g_el,
            f"{{{GRAPHML_NS}}}edge",
            {"id": str(e["id"]), "source": str(e["source"]), "target": str(e["target"])},
        )
        for kid, aname, _ in edge_keys:
            val = e.get(aname)
            if val is not None and val != "":
                de = ET.SubElement(ee, f"{{{GRAPHML_NS}}}data", {"key": kid})
                de.text = str(val)

    return _pretty_xml(root)


# ---------------------------------------------------------------------------
# Full FAIR / CMIF Correspondence Bundle Exporter
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_correspondence_bundle(
    records: list[CorrespondenceRecord],
    out_dir: Path | str,
    *,
    title: str = "Rediscover Historical Correspondence Bundle",
    publisher: str = "Rediscover Research Platform",
    bundle_url: str = "",
    text_license: str = "CC-BY-4.0",
    include_graph: bool = True,
) -> dict[str, Any]:
    """Write a complete, checksummed correspondence_v1 + CMIF + Social Graph FAIR bundle."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    jsonl_path = write_correspondence_jsonl(records, out / "correspondence.jsonl")
    cmif_path = out / "cmif.xml"
    cmif_path.write_text(
        build_cmif_xml(records, title=title, publisher=publisher, bundle_url=bundle_url, text_license=text_license),
        encoding="utf-8",
        newline="\n",
    )

    written_files = [jsonl_path, cmif_path]
    graph_stats: dict[str, Any] = {}
    if include_graph:
        graph = build_social_graph_from_correspondence(records)
        graph_stats = graph["stats"]
        g_json = out / "social_graph.json"
        g_json.write_text(json.dumps(graph, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        g_ml = out / "social_graph.graphml"
        g_ml.write_text(build_graphml_xml(graph), encoding="utf-8", newline="\n")
        written_files.extend([g_json, g_ml])

    years = [r.date_ce for r in records if r.date_ce is not None]
    img_licenses = sorted({r.image_license or "unspecified" for r in records})
    txt_licenses = sorted({r.text_license or text_license for r in records})
    archives = sorted({r.archive for r in records if r.archive})
    langs = sorted({lg for r in records for lg in r.languages})
    verified_count = sum(1 for r in records if r.human_verified)
    redistrib_count = sum(1 for r in records if r.redistribute_images)

    card_lines = [
        f"# {title}",
        "",
        f"- **Schema:** `{SCHEMA_VERSION}`",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- **Records:** `{len(records)}` (`{verified_count}` `human_verified=true`, `{len(records) - verified_count}` `human_verified=false`)",
        f"- **Archives:** {', '.join(f'`{a}`' for a in archives) or 'none'}",
        f"- **Date Span:** `{min(years)}–{max(years)}`" if years else "- **Date Span:** undated",
        f"- **Languages:** {', '.join(f'`{x}`' for x in langs) or 'unspecified'}",
        f"- **Dual-Layer Licensing:**",
        f"  - **Text / Transcription / Translation / Metadata License:** {', '.join(f'`{x}`' for x in txt_licenses)}",
        f"  - **Underlying Image Licenses (Holding Institutions):** {', '.join(f'`{x}`' for x in img_licenses)}",
        f"  - **Raw Scans Redistributed in Bundle:** `0` (`{redistrib_count}` records eligible for open image reuse; bundle links strictly via IIIF URIs)",
    ]
    if graph_stats:
        card_lines.append(
            f"- **Derived Social Graph:** `{graph_stats['nodes']}` nodes "
            f"(`{graph_stats['actor_nodes']}` actors, `{graph_stats['place_nodes']}` places) · "
            f"`{graph_stats['edges']}` dated directed edges"
        )
    card_lines.extend(
        [
            "",
            "## Files",
            "- `correspondence.jsonl` — Canonical `correspondence_v1` records (diplomatic, normalized & English texts, IIIF anchors, OCR/LLM provenance).",
            "- `cmif.xml` — TEI-XML `<correspDesc>` Correspondence Metadata Interchange Format (*correspSearch* / ÖAW compatible).",
        ]
    )
    if include_graph:
        card_lines.extend(
            [
                "- `social_graph.json` — Derived dated/signed social & geographic network JSON.",
                "- `social_graph.graphml` — Standard GraphML network for Gephi / Cytoscape / NetworkX.",
            ]
        )
    card_path = out / "DATA_CARD.md"
    card_path.write_text("\n".join(card_lines) + "\n", encoding="utf-8", newline="\n")
    written_files.append(card_path)

    resources = []
    for fp in written_files:
        resources.append(
            {
                "name": fp.stem,
                "path": fp.name,
                "bytes": fp.stat().st_size,
                "sha256": _sha256_file(fp),
            }
        )
    dp = {
        "profile": "data-package",
        "name": _norm_key(title),
        "title": title,
        "schema_version": SCHEMA_VERSION,
        "created": datetime.now(timezone.utc).isoformat(),
        "licenses": [{"name": x} for x in txt_licenses],
        "image_licenses_referenced": img_licenses,
        "raw_images_included": False,
        "record_count": len(records),
        "human_verified_count": verified_count,
        "resources": resources,
    }
    dp_path = out / "datapackage.json"
    dp_path.write_text(json.dumps(dp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    return {
        "out_dir": str(out),
        "record_count": len(records),
        "human_verified_count": verified_count,
        "graph_stats": graph_stats,
        "files": [fp.name for fp in written_files] + ["datapackage.json"],
    }


# ---------------------------------------------------------------------------
# Bidirectional Rediscover SocialStore Bridge (`data/social.db`)
# ---------------------------------------------------------------------------


def import_correspondence_to_social_store(
    records: list[CorrespondenceRecord],
    store: Any,
) -> dict[str, int]:
    """Load `CorrespondenceRecord`s into a Rediscover `SocialStore` without mutating store schema."""
    imported = 0
    for rec in records:
        meta = {
            "schema_version": SCHEMA_VERSION,
            "corresp_kind": rec.corresp_kind,
            "shelfmark": rec.shelfmark,
            "iiif_manifest_url": rec.iiif_manifest_url,
            "canvases": [asdict(c) for c in rec.canvases],
            "image_license": rec.image_license,
            "text_license": rec.text_license,
            "redistribute_images": rec.redistribute_images,
            "date_sent_iso": rec.date_sent_iso,
            "date_not_before": rec.date_not_before,
            "date_not_after": rec.date_not_after,
            "normalized_text": rec.normalized_text,
            "scripts": rec.scripts,
            "hand_style": rec.hand_style,
            "ocr_provenance": asdict(rec.ocr_provenance),
            "translation_model": rec.translation_model,
            "human_verified": rec.human_verified,
            "sender_authority_uri": rec.sender.authority_uri if rec.sender else "",
            "recipient_authority_uri": rec.recipient.authority_uri if rec.recipient else "",
            "origin_authority_uri": rec.origin_place.authority_uri if rec.origin_place else "",
            "dest_authority_uri": rec.dest_place.authority_uri if rec.dest_place else "",
            "extra": rec.extra,
        }
        store.upsert_letter(
            {
                "letter_id": rec.corresp_id,
                "archive": rec.archive,
                "language": rec.languages[0] if rec.languages else "german",
                "title": rec.title,
                "sender_raw": rec.sender.display_name() if rec.sender else "",
                "recipient_raw": rec.recipient.display_name() if rec.recipient else "",
                "origin_place": rec.origin_place.display_name() if rec.origin_place else "",
                "dest_place": rec.dest_place.display_name() if rec.dest_place else "",
                "date_ce": rec.date_ce,
                "date_display": rec.date_display or rec.date_sent_iso,
                "raw_text": rec.diplomatic_text,
                "english_text": rec.english_translation,
                "english_summary": rec.english_summary,
                "tone": rec.tone,
                "topics": rec.topics,
                "source_url": rec.source_url or rec.iiif_manifest_url,
                "metadata": meta,
                "model_used": rec.translation_model or rec.ocr_provenance.model_id,
            }
        )
        imported += 1
    return {"imported": imported}


def export_social_store_to_correspondence(
    store: Any,
    *,
    archive: str | None = None,
    default_image_license: str = "",
    default_text_license: str = "CC-BY-4.0",
    limit: int = 50000,
) -> list[CorrespondenceRecord]:
    """Export letters + extracted mentions/interactions from `SocialStore` into `CorrespondenceRecord`s."""
    listing = store.list_letters(archive=archive, limit=limit, offset=0)
    rows = listing.get("items") or listing.get("letters") or []
    records: list[CorrespondenceRecord] = []
    for row in rows:
        lid = str(row["letter_id"])
        detail = store.get_letter_detail(lid) or row
        meta = detail.get("metadata") if isinstance(detail.get("metadata"), dict) else {}
        if not meta and isinstance(detail.get("metadata_json"), str):
            try:
                meta = json.loads(detail["metadata_json"])
            except Exception:
                meta = {}

        sender_raw = str(detail.get("sender_raw") or "").strip()
        recip_raw = str(detail.get("recipient_raw") or "").strip()
        orig_raw = str(detail.get("origin_place") or "").strip()
        dest_raw = str(detail.get("dest_place") or "").strip()

        topics = detail.get("topics")
        if not isinstance(topics, list):
            try:
                topics = json.loads(detail.get("topics_json") or "[]")
            except Exception:
                topics = []

        mentions_out: list[CorrespActor] = []
        for m in detail.get("mentions") or []:
            nm = str(m.get("canonical_name") or m.get("surface_name") or "").strip()
            if nm and m.get("role_in_letter") not in {"sender", "recipient"}:
                mentions_out.append(
                    CorrespActor(
                        raw=str(m.get("surface_name") or nm),
                        canonical=nm,
                        role=str(m.get("role_hint") or m.get("role_in_letter") or ""),
                    )
                )

        inters_out: list[SignedInteraction] = []
        for it in detail.get("interactions") or []:
            src_n = str(it.get("src_name") or it.get("src") or "").strip()
            dst_n = str(it.get("dst_name") or it.get("dst") or "").strip()
            if src_n and dst_n:
                inters_out.append(
                    SignedInteraction(
                        src=src_n,
                        dst=dst_n,
                        kind=str(it.get("kind") or "mentions"),
                        polarity=float(it.get("polarity", 0.0) or 0.0),
                        sign=str(it.get("sign") or "neutral"),
                        topic=str(it.get("topic") or "general"),
                        summary=str(it.get("summary") or ""),
                        quote=str(it.get("quote") or ""),
                        confidence=str(it.get("confidence") or "medium"),
                    )
                )

        corresp_kind = str(meta.get("corresp_kind") or "letter")
        if corresp_kind not in VALID_CORRESP_KINDS:
            corresp_kind = "letter"

        canvases = [CanvasRef.from_dict(c) for c in (meta.get("canvases") or []) if isinstance(c, dict)]
        lang = str(detail.get("language") or "").strip()
        records.append(
            CorrespondenceRecord(
                corresp_id=lid,
                archive=str(detail.get("archive") or archive or "unknown"),
                shelfmark=str(meta.get("shelfmark") or ""),
                title=str(detail.get("title") or ""),
                corresp_kind=corresp_kind,
                iiif_manifest_url=str(meta.get("iiif_manifest_url") or ""),
                source_url=str(detail.get("source_url") or ""),
                canvases=canvases,
                image_license=str(meta.get("image_license") or default_image_license),
                text_license=str(meta.get("text_license") or default_text_license),
                redistribute_images=bool(meta.get("redistribute_images", False)),
                sender=CorrespActor(raw=sender_raw, canonical=sender_raw, authority_uri=str(meta.get("sender_authority_uri") or "")) if sender_raw else None,
                recipient=CorrespActor(raw=recip_raw, canonical=recip_raw, authority_uri=str(meta.get("recipient_authority_uri") or "")) if recip_raw else None,
                origin_place=CorrespPlace(raw=orig_raw, modern=orig_raw, authority_uri=str(meta.get("origin_authority_uri") or "")) if orig_raw else None,
                dest_place=CorrespPlace(raw=dest_raw, modern=dest_raw, authority_uri=str(meta.get("dest_authority_uri") or "")) if dest_raw else None,
                date_sent_iso=str(meta.get("date_sent_iso") or ""),
                date_not_before=str(meta.get("date_not_before") or ""),
                date_not_after=str(meta.get("date_not_after") or ""),
                date_ce=int(detail["date_ce"]) if detail.get("date_ce") is not None else None,
                date_display=str(detail.get("date_display") or ""),
                languages=[lang] if lang else [],
                scripts=[str(x) for x in (meta.get("scripts") or [])],
                hand_style=str(meta.get("hand_style") or ""),
                diplomatic_text=str(detail.get("raw_text") or ""),
                normalized_text=str(meta.get("normalized_text") or ""),
                english_translation=str(detail.get("english_text") or ""),
                english_summary=str(detail.get("english_summary") or ""),
                tone=str(detail.get("tone") or ""),
                topics=[str(x) for x in topics],
                ocr_provenance=OcrProvenance.from_dict(meta.get("ocr_provenance")),
                translation_model=str(meta.get("translation_model") or detail.get("model_used") or ""),
                human_verified=bool(meta.get("human_verified", False)),
                mentioned_actors=mentions_out,
                interactions=inters_out,
                extra=dict(meta.get("extra") or {}),
            )
        )
    return records
