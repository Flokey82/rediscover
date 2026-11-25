"""Digital Syriac Corpus (srophe/syriac-corpus) TEI-XML fetcher, parser, and Etymon Bridge."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

from rediscover.domains.syriac.syriac_rasm import (
    arabic_to_dotless_skeleton,
    arabic_to_semitic_skeleton,
    romanize_syriac,
    strip_syriac_proclitics,
    syriac_to_dotless_skeleton,
    syriac_to_semitic_skeleton,
    tokenize_syriac,
)

TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}
SYRIAC_CORPUS_TREE_API = "https://api.github.com/repos/srophe/syriac-corpus/contents/data/tei"
SYRIAC_CORPUS_RAW_BASE = "https://raw.githubusercontent.com/srophe/syriac-corpus/main/data/tei"

# Common high-frequency Syriac grammatical particles to skip in etymon lookup
SYRIAC_STOPWORDS: set[str] = {
    "ܡܢ", "ܥܠ", "ܠܐ", "ܗܘ", "ܗܝ", "ܕܝܢ", "ܓܝܪ", "ܐܦ", "ܐܢ", "ܟܕ", "ܟܠ", "ܐܝܟ",
    "ܗܢܐ", "ܗܕܐ", "ܗܠܝܢ", "ܗܢܘܢ", "ܐܝܬ", "ܠܝܬ", "ܗܘܐ", "ܗܘܬ", "ܗܘܘ", "ܐܡܪ",
    "ܐܠܐ", "ܡܛܠ", "ܩܕܡ", "ܒܬܪ", "ܥܡ", "ܒܝܬ", "ܡܕܡ", "ܐܚܪܢܐ", "ܣܓܝ", "ܐܢܫ",
    "ܒܪ", "ܒܢܝ", "ܡܪܝܐ", "ܐܠܗܐ", "ܝܫܘܥ", "ܡܫܝܚܐ", "ܪܘܚܐ", "ܢܦܫܐ", "ܥܠܡܐ",
}

# Prioritized scientific, medical, philosophical, lexicographical, and natural-history Syriac works
# (plus classic late-antique Syriac prose for broad vocabulary coverage)
SCIENTIFIC_TITLE_RE = re.compile(
    r"(?:medic|galen|hippocrat|aristot|philosoph|hexameron|jacob of edessa|sergius|"
    r"bar hebraeus|hunayn|physic|natur|botan|herbal|animal|astron|cause of all causes|"
    r"book of treasures|epistle|treatise|dialog|isagoge|categories|logic|science|chronicle)",
    re.I,
)


def parse_syriac_tei_xml(xml_text: str, filename: str = "") -> dict[str, Any]:
    """Parse a Digital Syriac Corpus TEI-XML file into metadata + clean Syriac body text."""
    root = ET.fromstring(xml_text)

    def _clean(s: str | None) -> str:
        return " ".join((s or "").split()).strip()

    titles = [
        _clean("".join(el.itertext()))
        for el in root.findall(".//tei:titleStmt/tei:title", TEI_NS)
        if _clean("".join(el.itertext()))
    ]
    authors = [
        _clean("".join(el.itertext()))
        for el in root.findall(".//tei:titleStmt/tei:author", TEI_NS)
        if _clean("".join(el.itertext()))
    ]
    title = titles[0] if titles else filename
    if len(titles) > 1 and titles[1] not in title:
        title = f"{title} ({titles[1]})"
    author = authors[0] if authors else ""

    body = root.find(".//tei:text/tei:body", TEI_NS)
    if body is None:
        body = root.find(".//tei:text", TEI_NS)
    body_text = _clean("".join(body.itertext())) if body is not None else ""

    # Extract concise Syriac paragraphs/snippets for provenance
    paragraphs: list[str] = []
    if body is not None:
        for p in body.findall(".//tei:p", TEI_NS):
            pt = _clean("".join(p.itertext()))
            if pt:
                paragraphs.append(pt)
    if not paragraphs and body_text:
        paragraphs = [body_text]

    return {
        "filename": filename,
        "title": title[:180],
        "author": author[:120],
        "text": body_text,
        "paragraphs": paragraphs,
    }


def build_syriac_etymon_index(
    tei_files: list[Path],
    output_path: Path | None = None,
    min_skel_len: int = 3,
) -> dict[str, Any]:
    """Build a compact cross-Semitic Syriac etymon index from local TEI-XML files."""
    # skeleton -> {stem_syriac -> {count, docs, sample_snippet}}
    exact_map: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    dotless_map: dict[str, set[str]] = defaultdict(set)
    doc_summaries: list[dict[str, Any]] = []
    total_tokens = 0

    for path in sorted(tei_files):
        try:
            doc = parse_syriac_tei_xml(path.read_text(encoding="utf-8", errors="replace"), filename=path.name)
        except Exception:
            continue
        doc_label = f"{doc['author']}: {doc['title']}" if doc["author"] else doc["title"]
        doc_label = doc_label.strip(": ")[:140]
        doc_tokens = 0

        for para in doc["paragraphs"]:
            toks = tokenize_syriac(para)
            doc_tokens += len(toks)
            for idx, tok in enumerate(toks):
                stem = strip_syriac_proclitics(tok)
                if len(stem) < 3 or stem in SYRIAC_STOPWORDS:
                    continue
                skel = syriac_to_semitic_skeleton(stem, strip_prefix=False)
                if len(skel) < min_skel_len:
                    continue
                bucket = exact_map[skel]
                entry = bucket.get(stem)
                if entry is None:
                    # Capture compact Syriac window around the attestation
                    w_start = max(0, idx - 6)
                    w_end = min(len(toks), idx + 7)
                    entry = {
                        "syriac": stem,
                        "romanized": romanize_syriac(stem),
                        "count": 0,
                        "docs": [],
                        "snippet": " ".join(toks[w_start:w_end]),
                    }
                    bucket[stem] = entry
                entry["count"] += 1
                if doc_label not in entry["docs"] and len(entry["docs"]) < 5:
                    entry["docs"].append(doc_label)
                dskel = syriac_to_dotless_skeleton(stem)
                if len(dskel) >= 4:
                    dotless_map[dskel].add(skel)

        total_tokens += doc_tokens
        doc_summaries.append(
            {
                "filename": path.name,
                "title": doc["title"],
                "author": doc["author"],
                "tokens": doc_tokens,
            }
        )

    # Trim each skeleton bucket to top 4 most-attested Syriac forms to keep index fast & lean
    compact_exact: dict[str, list[dict[str, Any]]] = {}
    for skel, forms in exact_map.items():
        ranked = sorted(forms.values(), key=lambda x: (-len(x["docs"]), -x["count"], len(x["syriac"])))
        compact_exact[skel] = ranked[:4]

    compact_dotless: dict[str, list[str]] = {
        k: sorted(v)[:8] for k, v in dotless_map.items() if len(v) > 0
    }

    payload = {
        "source": "Digital Syriac Corpus (srophe/syriac-corpus)",
        "document_count": len(doc_summaries),
        "total_tokens": total_tokens,
        "skeleton_count": len(compact_exact),
        "documents": doc_summaries,
        "by_skeleton": compact_exact,
        "by_dotless_skeleton": compact_dotless,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def fetch_syriac_corpus_tei(
    out_dir: Path,
    max_files: int = 80,
    timeout: float = 30.0,
) -> list[Path]:
    """Fetch TEI-XML files from the open Digital Syriac Corpus GitHub repo (srophe/syriac-corpus)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Rediscover/0.1"}
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        r = client.get(SYRIAC_CORPUS_TREE_API)
        r.raise_for_status()
        items = [x for x in r.json() if isinstance(x, dict) and x.get("name", "").endswith(".xml")]

        # Spread across the corpus (early numbered works + mid + later philosophical/chronicle texts)
        # while preferring medium-sized rich prose texts (10 KB - 400 KB)
        items.sort(key=lambda x: (0 if 8_000 <= int(x.get("size", 0)) <= 450_000 else 1, -int(x.get("size", 0))))
        selected = items[:max_files]

        saved: list[Path] = []
        for it in selected:
            fname = it["name"]
            dest = out_dir / fname
            if dest.exists() and dest.stat().st_size > 200:
                saved.append(dest)
                continue
            raw_url = it.get("download_url") or f"{SYRIAC_CORPUS_RAW_BASE}/{fname}"
            resp = client.get(raw_url)
            if resp.status_code == 200 and "<TEI" in resp.text[:600]:
                dest.write_text(resp.text, encoding="utf-8")
                saved.append(dest)
    return saved


class SyriacEtymonIndex:
    """Fast in-memory Syriac <-> Arabic consonant-skeleton cognate/etymon resolver."""

    def __init__(self, index_path: Path) -> None:
        self.index_path = index_path
        self._data: dict[str, Any] | None = None
        self._mtime: float = 0.0

    def _ensure_loaded(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return {}
        mt = self.index_path.stat().st_mtime
        if self._data is None or mt != self._mtime:
            self._data = json.loads(self.index_path.read_text(encoding="utf-8"))
            self._mtime = mt
        return self._data

    def stats(self) -> dict[str, Any]:
        data = self._ensure_loaded()
        if not data:
            return {"loaded": False, "document_count": 0, "skeleton_count": 0, "total_tokens": 0}
        return {
            "loaded": True,
            "source": data.get("source", "Digital Syriac Corpus"),
            "document_count": data.get("document_count", 0),
            "skeleton_count": data.get("skeleton_count", 0),
            "total_tokens": data.get("total_tokens", 0),
        }

    def lookup_arabic_cognates(
        self,
        arabic_forms: list[str],
        max_results: int = 6,
    ) -> list[dict[str, Any]]:
        """Find candidate Syriac cognates/etymons matching one or more Arabic surface forms."""
        data = self._ensure_loaded()
        if not data:
            return []
        by_skel: dict[str, list[dict[str, Any]]] = data.get("by_skeleton", {})
        by_dotless: dict[str, list[str]] = data.get("by_dotless_skeleton", {})

        seen_syriac: set[str] = set()
        matches: list[dict[str, Any]] = []

        # 1. Exact Semitic consonant-skeleton matches first (highest precision)
        for form in arabic_forms:
            skel = arabic_to_semitic_skeleton(form)
            if len(skel) < 3:
                continue
            for cand in by_skel.get(skel, []):
                if cand["syriac"] in seen_syriac:
                    continue
                seen_syriac.add(cand["syriac"])
                matches.append(
                    {
                        **cand,
                        "skeleton": skel,
                        "match_type": "exact_consonant_skeleton",
                        "matched_arabic": form,
                    }
                )

        # 2. If few exact matches, check Syriac dālath/rēsh (ܕ/ܪ) dotless confusion matches (len >= 4)
        if len(matches) < max_results:
            for form in arabic_forms:
                dskel = arabic_to_dotless_skeleton(form)
                if len(dskel) < 4:
                    continue
                for alt_skel in by_dotless.get(dskel, []):
                    for cand in by_skel.get(alt_skel, []):
                        if cand["syriac"] in seen_syriac:
                            continue
                        seen_syriac.add(cand["syriac"])
                        matches.append(
                            {
                                **cand,
                                "skeleton": alt_skel,
                                "match_type": "syriac_dalath_resh_shift",
                                "matched_arabic": form,
                            }
                        )

        primary = arabic_forms[0] if arabic_forms else ""
        matches.sort(
            key=lambda m: (
                0 if m["match_type"] == "exact_consonant_skeleton" else 1,
                0 if m.get("matched_arabic") == primary else 1,
                -len(m.get("skeleton", "")),
                -len(m.get("docs") or []),
                -int(m.get("count", 0)),
            )
        )
        return matches[:max_results]
