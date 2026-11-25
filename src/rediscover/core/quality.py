"""Automatic broken-OCR / garbled-snippet detection and corpus quality auditing."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

# Classic upstream printed-book OCR failure patterns (e.g., 19th-c. bilingual editions in OpenITI)
DIGIT_RUN_RE = re.compile(r"\d{4,}")
DIGIT_CLUSTER_RE = re.compile(r"(?:\b\d+\b\s+){3,}\b\d+\b")
DIGIT_CHAR_RE = re.compile(r"\d")
LATIN_NOISE_RE = re.compile(r"[A-Za-z][:\d,.;]+[A-Za-z\d]|[A-Za-z]{2,}")
EDITORIAL_WORDS = {
    "recto", "verso", "margin", "right", "left", "top", "bottom", "folio", "page",
    "line", "lines", "column", "col", "arabic", "hebrew", "judaeo", "verso", "end",
    "note", "ms", "ts", "pgp", "add", "or", "cul", "ena", "bodl", "dk", "per",
}
ARABIC_HEBREW_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0590-\u05FF]")
SYMBOL_GARBAGE_RE = re.compile(r"[^\w\s\u0600-\u06FF\u0590-\u05FF.,;:!?()\[\]«»\"'،؛؟\-]")


def score_ocr_noise(text: str, domain: str = "arabic_premodern") -> dict[str, Any]:
    """Detect broken/mis-OCR'd passages (digit storms, Latin OCR bleed, heavy symbol garbage).

    Returns:
      {
        "is_suspect": bool,
        "noise_score": float (0.0 clean -> 1.0 severely broken),
        "reasons": list[str],
      }
    """
    if not text or not text.strip():
        return {"is_suspect": False, "noise_score": 0.0, "reasons": []}

    reasons: list[str] = []
    score = 0.0
    n_chars = max(1, len(text))

    # 1. Long digit runs or multi-number storms (e.g., "026162266106", "616622 0 1 60")
    long_digits = DIGIT_RUN_RE.findall(text)
    digit_clusters = DIGIT_CLUSTER_RE.findall(text)
    digit_ratio = len(DIGIT_CHAR_RE.findall(text)) / n_chars

    if long_digits or digit_clusters:
        reasons.append("digit_storm")
        score += 0.45 + min(0.25, 0.08 * (len(long_digits) + len(digit_clusters)))
    elif digit_ratio >= 0.08 and len(text) >= 40:
        reasons.append("high_digit_density")
        score += 0.35

    # 2. Stray Latin/OCR punctuation garbage inside Arabic/Judaeo-Arabic text
    if domain == "arabic_premodern":
        ar_chars = len(ARABIC_HEBREW_CHAR_RE.findall(text))
        latin_hits = [
            tok for tok in LATIN_NOISE_RE.findall(text)
            if tok.lower() not in EDITORIAL_WORDS
        ]
        # Require either garbled alphanumeric/punct mix (e.g., "r:e6", "6rada") or 4+ stray Latin tokens
        has_garbled_mix = any(re.search(r"[:\d,;]", tok) for tok in latin_hits)
        if ar_chars >= 15 and (has_garbled_mix or len(latin_hits) >= 4):
            reasons.append("latin_ocr_bleed")
            score += 0.35 + min(0.2, 0.05 * len(latin_hits))

    # 3. Excessive weird OCR symbols or ultra-fragmented 1-char tokens
    sym_ratio = len(SYMBOL_GARBAGE_RE.findall(text)) / n_chars
    if sym_ratio >= 0.05 and len(text) >= 40:
        reasons.append("symbol_garbage")
        score += 0.25

    toks = text.split()
    if len(toks) >= 12:
        tiny_ratio = sum(1 for t in toks if len(t) == 1 and not t.isdigit()) / len(toks)
        if tiny_ratio >= 0.22:
            reasons.append("fragmented_tokens")
            score += 0.25

    score = round(min(1.0, score), 3)
    return {
        "is_suspect": score >= 0.35,
        "noise_score": score,
        "reasons": reasons,
    }


def audit_corpus_ocr_quality(
    store: Any,
    domain: str = "arabic_premodern",
    max_sample_passages: int = 25,
) -> dict[str, Any]:
    """Audit all documents & passages in a domain for upstream broken-OCR noise + user flags."""
    conn = store.conn
    doc_meta = {
        r["doc_id"]: dict(r)
        for r in conn.execute(
            "SELECT doc_id, title, author, date_ah, region, source_type, token_count "
            "FROM documents WHERE domain = ?",
            (domain,),
        ).fetchall()
    }

    doc_total: Counter[str] = Counter()
    doc_suspect: Counter[str] = Counter()
    doc_reasons: dict[str, Counter[str]] = {}
    suspect_samples: list[dict[str, Any]] = []

    rows = conn.execute(
        """
        SELECT p.passage_id, p.doc_id, p.seq_idx, p.raw_text
        FROM passages p
        JOIN documents d ON d.doc_id = p.doc_id
        WHERE d.domain = ?
        """,
        (domain,),
    ).fetchall()

    for r in rows:
        did = r["doc_id"]
        doc_total[did] += 1
        q = score_ocr_noise(r["raw_text"], domain=domain)
        if q["is_suspect"]:
            doc_suspect[did] += 1
            rc = doc_reasons.setdefault(did, Counter())
            for rsn in q["reasons"]:
                rc[rsn] += 1
            if len(suspect_samples) < max_sample_passages:
                suspect_samples.append(
                    {
                        "passage_id": int(r["passage_id"]),
                        "doc_id": did,
                        "seq_idx": int(r["seq_idx"]),
                        "target_key": f"{did}:{r['seq_idx']}",
                        "source_type": doc_meta.get(did, {}).get("source_type", "openiti"),
                        "noise_score": q["noise_score"],
                        "reasons": q["reasons"],
                        "snippet": r["raw_text"][:220],
                    }
                )

    suspect_docs: list[dict[str, Any]] = []
    for did, cnt in doc_suspect.items():
        tot = doc_total[did]
        meta = doc_meta.get(did, {})
        suspect_docs.append(
            {
                "doc_id": did,
                "title": meta.get("title") or did,
                "source_type": meta.get("source_type") or "openiti",
                "token_count": int(meta.get("token_count") or 0),
                "suspect_passages": cnt,
                "total_passages": tot,
                "suspect_pct": round(100.0 * cnt / max(1, tot), 1),
                "top_reasons": [k for k, _ in doc_reasons.get(did, Counter()).most_common(3)],
            }
        )

    suspect_docs.sort(key=lambda x: (-x["suspect_passages"], -x["suspect_pct"]))
    suspect_samples.sort(key=lambda x: (-x["noise_score"], x["doc_id"]))

    user_flags = store.list_ocr_flags(domain=domain)
    return {
        "domain": domain,
        "total_passages_scanned": sum(doc_total.values()),
        "total_suspect_passages": sum(doc_suspect.values()),
        "suspect_document_count": len(suspect_docs),
        "suspect_documents": suspect_docs[:30],
        "sample_suspect_passages": suspect_samples,
        "user_flags": user_flags,
    }
