"""Domain-agnostic two-pass pipeline: ingest -> unknown filter -> variant cluster -> attest."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from rediscover.core.models import ClusterRecord, OccurrenceRecord
from rediscover.core.quality import score_ocr_noise
from rediscover.core.reuse import classify_cluster_attestation
from rediscover.core.store import RediscoverStore
from rediscover.domains.base import DomainPack
from rediscover.ocr.schema import OcrDocument, OcrPage


def _lookup_ocr_bbox(page: OcrPage | None, surface: str) -> dict[str, Any] | None:
    """Find best matching word or line pixel bounding box on an OCR page."""
    if page is None or not page.image_path:
        return None
    for ln in page.lines:
        for w in ln.words:
            if w.text == surface or surface in w.text:
                if w.bbox:
                    return {"image_path": page.image_path, "bbox": w.bbox, "confidence": w.confidence}
        if surface in ln.text and ln.bbox:
            return {"image_path": page.image_path, "bbox": ln.bbox, "confidence": ln.confidence}
    return None


def load_reference_vocab(
    vocab_paths: list[Path],
    high_freq_min_docs: int = 3,
) -> tuple[set[str], set[str]]:
    """Load layered reference vocabularies.

    Supports either:
      - Plain text wordlists (one normalized word per line), or
      - JSON vocab files produced by `build_reference_vocab` containing {"vocab": {word: doc_freq}}.

    Returns (all_reference_vocab, high_freq_vocab).
    """
    all_vocab: set[str] = set()
    high_freq: set[str] = set()

    for path in vocab_paths:
        if not path.exists():
            continue
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            entries = data.get("vocab", {})
            for word, df in entries.items():
                all_vocab.add(word)
                if isinstance(df, int) and df >= high_freq_min_docs:
                    high_freq.add(word)
        else:
            for line in path.read_text(encoding="utf-8").splitlines():
                w = line.strip()
                if w and not w.startswith("#"):
                    all_vocab.add(w)
                    high_freq.add(w)
    return all_vocab, high_freq


def build_reference_vocab_from_corpus(
    pack: DomainPack,
    files: list[Path],
    output_path: Path,
    min_docs: int = 2,
) -> dict[str, Any]:
    """Build an empirical Layer-0 general reference vocabulary from background texts.

    Words attested in at least `min_docs` general non-domain texts (e.g., history, adab, fiqh)
    form a clean, orthography-matched classical reference lexicon.
    """
    doc_freq: Counter[str] = Counter()
    total_tokens = 0
    processed_docs = 0

    for path in files:
        _, passages = pack.parse_file(path)
        doc_words: set[str] = set()
        for p in passages:
            for surface, _, _ in pack.tokenize(p.raw_text):
                norm = pack.normalize(surface)
                if not norm:
                    continue
                total_tokens += 1
                doc_words.add(norm)
                stripped = pack.strip_definite_clitics(norm)
                if stripped != norm:
                    doc_words.add(stripped)
        for w in doc_words:
            doc_freq[w] += 1
        processed_docs += 1

    filtered = {w: df for w, df in doc_freq.items() if df >= min_docs}
    payload = {
        "domain": pack.name,
        "source_docs": processed_docs,
        "total_tokens_scanned": total_tokens,
        "min_docs": min_docs,
        "vocab_size": len(filtered),
        "vocab": filtered,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return {
        "source_docs": processed_docs,
        "total_tokens_scanned": total_tokens,
        "vocab_size": len(filtered),
        "output_path": str(output_path),
    }


def run_pipeline(
    pack: DomainPack,
    store: RediscoverStore,
    corpus_files: list[Path],
    metadata_by_filename: dict[str, dict[str, Any]] | None,
    reference_vocab: set[str],
    high_freq_vocab: set[str],
    min_docs: int = 2,
    context_chars: int = 120,
    max_occurrences_per_cluster_doc: int = 25,
    reset_domain: bool = True,
) -> dict[str, Any]:
    """Execute the full Phase 1 ingestion, unknown-word detection, and variant clustering pipeline."""
    dossier_snapshot = store.snapshot_dossiers(pack.name)
    if reset_domain:
        store.clear_domain(pack.name)
    else:
        store.clear_clusters(pack.name)

    meta_map = metadata_by_filename or {}
    passage_id_map: dict[tuple[str, int], int] = {}

    # Pass 1: Parse, store documents/passages, collect unknown token instances and bare stems
    raw_unknowns: list[tuple[str, int, str, str, int, int, str, str, dict[str, Any] | None]] = []
    corpus_unknown_stems: set[str] = set()
    n_docs = 0

    for path in corpus_files:
        doc_meta = meta_map.get(path.name) or meta_map.get(path.stem)
        seq_to_ocr_page: dict[int, OcrPage] = {}
        if path.name.endswith(".ocr.json"):
            ocr_doc = OcrDocument.load(path)
            doc, passages, seq_to_ocr_page = ocr_doc.to_document_and_passages()
        else:
            doc, passages = pack.parse_file(path, metadata=doc_meta)
        doc.domain = pack.name

        doc_token_count = 0
        for p in passages:
            text = p.raw_text
            spans = pack.tokenize(text)
            doc_token_count += len(spans)
            ocr_page = seq_to_ocr_page.get(p.seq_idx)
            # Skip severely broken upstream OCR garbage passages (e.g., mixed-script digit storms)
            # during unknown-word extraction so garbled lines never seed fake rare-word clusters.
            if ocr_page is None and score_ocr_noise(text, domain=pack.name)["noise_score"] >= 0.68:
                continue
            for surface, start, end in spans:
                norm = pack.normalize(surface)
                if not norm:
                    continue
                if pack.is_known(norm, reference_vocab):
                    continue
                base_stem = pack.strip_definite_clitics(norm)
                corpus_unknown_stems.add(base_stem)
                ctx_before = text[max(0, start - context_chars) : start].strip()
                ctx_after = text[end : min(len(text), end + context_chars)].strip()
                bbox_info = _lookup_ocr_bbox(ocr_page, surface)
                raw_unknowns.append(
                    (
                        doc.doc_id,
                        p.seq_idx,
                        surface,
                        base_stem,
                        start,
                        end,
                        ctx_before,
                        ctx_after,
                        bbox_info,
                    )
                )

        doc.token_count = doc_token_count
        seq_to_pid = store.upsert_document(doc, passages)
        for seq_idx, pid in seq_to_pid.items():
            passage_id_map[(doc.doc_id, seq_idx)] = pid
        n_docs += 1

    # Build O(1) high-frequency rasm collision map for near-known noise guard
    high_freq_keys: dict[str, str] = {}
    for w in high_freq_vocab:
        vk = pack.variant_key(w)
        if vk and vk not in high_freq_keys:
            high_freq_keys[vk] = w

    # Pass 2: Corpus-informed proclitic resolution + variant key grouping
    grouped_occs: dict[str, list[OccurrenceRecord]] = defaultdict(list)
    grouped_docs: dict[str, set[str]] = defaultdict(set)
    grouped_forms: dict[str, Counter[str]] = defaultdict(Counter)
    grouped_ctx_sets: dict[str, list[tuple[str, set[str]]]] = defaultdict(list)
    per_doc_counts: dict[tuple[str, str], int] = Counter()

    for doc_id, seq_idx, surface, base_stem, start, end, ctx_before, ctx_after, bbox_info in raw_unknowns:
        resolved = pack.strip_definite_clitics(base_stem, known_corpus_stems=corpus_unknown_stems)
        # Re-check known vocab after corpus-informed proclitic stripping
        if pack.is_known(resolved, reference_vocab):
            continue
        vkey = pack.variant_key(resolved)
        if not vkey:
            continue

        grouped_docs[vkey].add(doc_id)
        grouped_forms[vkey][resolved] += 1

        # Store capped occurrences per (cluster, doc) to keep DB lean while preserving full counts
        if per_doc_counts[(vkey, doc_id)] < max_occurrences_per_cluster_doc:
            per_doc_counts[(vkey, doc_id)] += 1
            grouped_occs[vkey].append(
                OccurrenceRecord(
                    doc_id=doc_id,
                    passage_seq=seq_idx,
                    surface_form=surface,
                    normalized_form=resolved,
                    variant_key=vkey,
                    char_start=start,
                    char_end=end,
                    context_before=ctx_before,
                    context_after=ctx_after,
                    bbox=bbox_info,
                )
            )
            if per_doc_counts[(vkey, doc_id)] <= 5:
                ctx_toks = pack.context_tokens(f"{ctx_before} {ctx_after}")
                grouped_ctx_sets[vkey].append((doc_id, ctx_toks))

    # Filter to variant clusters attested in >= min_docs independent manuscripts
    clusters: list[ClusterRecord] = []
    kept_occs: dict[str, list[OccurrenceRecord]] = {}

    for vkey, doc_set in grouped_docs.items():
        df = len(doc_set)
        if df < min_docs:
            continue

        form_counts = grouped_forms[vkey]
        canonical_form, _ = form_counts.most_common(1)[0]
        total_occ = sum(form_counts.values())
        idf = round(math.log((n_docs + 1) / (df + 0.5)) + 1.0, 4) if n_docs > 0 else 1.0

        # Near-known neighbor guard (OCR/scribal typo of a high-frequency known word)
        near_match = pack.near_known_neighbor(
            canonical_form, vkey, high_freq_vocab, high_freq_keys
        )

        # Verbatim reuse vs independent attestation check
        max_sim, mean_sim, kind = classify_cluster_attestation(grouped_ctx_sets[vkey])

        clusters.append(
            ClusterRecord(
                domain=pack.name,
                variant_key=vkey,
                canonical_form=canonical_form,
                variant_forms=dict(form_counts.most_common()),
                doc_count=df,
                total_occurrences=total_occ,
                idf_score=idf,
                near_known_flag=near_match is not None,
                near_known_match=near_match or "",
                max_context_sim=max_sim,
                mean_context_sim=mean_sim,
                attestation_kind=kind,
                status="near_known_noise" if near_match else "candidate",
            )
        )
        kept_occs[vkey] = grouped_occs[vkey]

    clusters.sort(key=lambda c: (c.near_known_flag, -c.doc_count, -c.total_occurrences))
    store.insert_clusters_and_occurrences(clusters, kept_occs, passage_id_map)
    store.restore_dossiers(pack.name, dossier_snapshot)
    # Re-attach any rebuild-proof vault curation (dossiers/bookmarks/triage/flags) to the new cluster IDs
    if getattr(store, "vault", None) is not None:
        store.restore_curation()
        store.sync_curation()

    return store.summary_stats(domain=pack.name)
