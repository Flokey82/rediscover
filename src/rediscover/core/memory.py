"""Research Memory, Evidence-Aware Staleness, Daily 5, Cluster Comparator & Markdown Cards."""

from __future__ import annotations

import json
from typing import Any

from rediscover.core.store import RediscoverStore


def _cached_xling_cluster_counts(store: RediscoverStore) -> dict[int, int]:
    """Count cached cross-lingual bridges mentioning each cluster_id (fast JSON read, zero recompute)."""
    row = store.conn.execute(
        "SELECT payload_json FROM computed_cache WHERE cache_key LIKE 'cross_lingual_bridges%' ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    if not row:
        return {}
    try:
        data = json.loads(row["payload_json"])
    except Exception:
        return {}
    counts: dict[int, int] = {}
    for b in data.get("cognate_bridges") or []:
        for side in ("arabic", "greek", "latin"):
            obj = b.get(side)
            if isinstance(obj, dict) and obj.get("cluster_id") is not None:
                cid = int(obj["cluster_id"])
                counts[cid] = counts.get(cid, 0) + 1
    return counts


def compute_cluster_evidence(
    store: RediscoverStore,
    cluster_id: int,
    xling_counts: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Snapshot the live corpus, synonym, dictionary, and cross-lingual evidence for one cluster."""
    row = store.conn.execute(
        "SELECT cluster_id, domain, variant_key, doc_count, total_occurrences, dict_status "
        "FROM clusters WHERE cluster_id = ?",
        (cluster_id,),
    ).fetchone()
    if not row:
        return {}
    src_rows = store.conn.execute(
        """
        SELECT d.source_type, COUNT(DISTINCT d.doc_id) AS n
        FROM occurrences o
        JOIN documents d ON d.doc_id = o.doc_id
        WHERE o.cluster_id = ?
        GROUP BY d.source_type
        """,
        (cluster_id,),
    ).fetchall()
    source_types = {str(r["source_type"] or "openiti"): int(r["n"]) for r in src_rows}
    syn_row = store.conn.execute(
        "SELECT COUNT(*) AS n FROM explicit_synonyms WHERE cluster_id = ?",
        (cluster_id,),
    ).fetchone()
    syn_cnt = int(syn_row["n"]) if syn_row else 0
    if xling_counts is None:
        xling_counts = _cached_xling_cluster_counts(store)
    xling_cnt = int(xling_counts.get(int(cluster_id), 0))
    return {
        "doc_count": int(row["doc_count"]),
        "total_occurrences": int(row["total_occurrences"]),
        "source_types": source_types,
        "explicit_synonym_count": syn_cnt,
        "xling_bridge_count": xling_cnt,
        "dict_status": str(row["dict_status"] or "unchecked"),
    }


def _diff_evidence(old_ev: dict[str, Any], cur_ev: dict[str, Any]) -> tuple[int, list[str], bool]:
    """Compare stored evidence snapshot vs current live evidence -> (score, human reasons, is_legacy)."""
    if not old_ev:
        # Legacy dossier created before evidence snapshots existed: surface any rich new signals!
        reasons: list[str] = []
        score = 0
        if cur_ev.get("explicit_synonym_count", 0) > 0:
            n = cur_ev["explicit_synonym_count"]
            reasons.append(f"{n} explicit synonym{'s' if n != 1 else ''} now mined")
            score += 4 + min(6, n)
        if cur_ev.get("xling_bridge_count", 0) > 0:
            n = cur_ev["xling_bridge_count"]
            reasons.append(f"{n} cross-lingual bridge{'s' if n != 1 else ''}")
            score += 5
        st = cur_ev.get("source_types") or {}
        if st.get("genizah_pgp", 0) > 0:
            reasons.append(f"{st['genizah_pgp']} Genizah witness{'es' if st['genizah_pgp'] != 1 else ''}")
            score += 3
        if st.get("ocr", 0) > 0:
            reasons.append(f"{st['ocr']} OCR manuscript witness{'es' if st['ocr'] != 1 else ''}")
            score += 3
        if cur_ev.get("dict_status") in {"unattested", "unrecorded_variant"}:
            reasons.append(f"dict: {cur_ev['dict_status']}")
            score += 1
        if reasons:
            reasons.insert(0, "pre-snapshot dossier")
        return score, reasons, True

    reasons = []
    score = 0
    old_docs = int(old_ev.get("doc_count", 0))
    cur_docs = int(cur_ev.get("doc_count", 0))
    if cur_docs > old_docs:
        delta = cur_docs - old_docs
        reasons.append(f"+{delta} manuscript{'s' if delta != 1 else ''}")
        score += delta * 3

    old_st = old_ev.get("source_types") or {}
    cur_st = cur_ev.get("source_types") or {}
    for st_name, cur_n in cur_st.items():
        prev_n = int(old_st.get(st_name, 0))
        if cur_n > prev_n:
            d_n = cur_n - prev_n
            label = {
                "genizah_pgp": "Genizah",
                "ocr": "OCR scan",
                "cookbook_dietetics": "cookbook",
                "greek_papyrus": "papyrus",
                "medieval_herbal": "herbal",
            }.get(st_name, st_name)
            reasons.append(f"+{d_n} {label}")
            score += d_n * 4

    old_syn = int(old_ev.get("explicit_synonym_count", 0))
    cur_syn = int(cur_ev.get("explicit_synonym_count", 0))
    if cur_syn > old_syn:
        delta = cur_syn - old_syn
        reasons.append(f"+{delta} explicit synonym{'s' if delta != 1 else ''}")
        score += 4 + min(6, delta)

    old_xl = int(old_ev.get("xling_bridge_count", 0))
    cur_xl = int(cur_ev.get("xling_bridge_count", 0))
    if cur_xl > old_xl:
        delta = cur_xl - old_xl
        reasons.append(f"+{delta} cross-lingual bridge{'s' if delta != 1 else ''}")
        score += 6

    old_dict = str(old_ev.get("dict_status") or "unchecked")
    cur_dict = str(cur_ev.get("dict_status") or "unchecked")
    if old_dict != cur_dict and cur_dict != "unchecked":
        reasons.append(f"dict: {old_dict} → {cur_dict}")
        score += 2

    return score, reasons, False


def compute_cluster_staleness(
    store: RediscoverStore,
    cluster_id: int,
    xling_counts: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Compute staleness status for a single cluster's dossier."""
    dos = store.get_dossier(cluster_id)
    if not dos or not dos.get("english_gloss"):
        return {"is_stale": False, "score": 0, "reasons": [], "is_legacy": False}
    cur_ev = compute_cluster_evidence(store, cluster_id, xling_counts=xling_counts)
    old_ev = dos.get("evidence_snapshot") or {}
    score, reasons, is_legacy = _diff_evidence(old_ev, cur_ev)
    return {
        "is_stale": score > 0,
        "score": score,
        "reasons": reasons,
        "is_legacy": is_legacy,
        "current_evidence": cur_ev,
        "analyzed_evidence": old_ev,
    }


def compute_batch_staleness(
    store: RediscoverStore,
    domain: str | None = None,
    limit: int | None = 100,
) -> dict[str, Any]:
    """Fast batch staleness report across all analyzed dossiers."""
    where = ["d.english_gloss IS NOT NULL AND d.english_gloss != ''"]
    params: list[Any] = []
    if domain and domain not in ("all", "__all__"):
        where.append("c.domain = ?")
        params.append(domain)

    rows = store.conn.execute(
        f"""
        SELECT
            c.cluster_id, c.domain, c.variant_key, c.canonical_form,
            c.doc_count, c.total_occurrences, c.dict_status, c.attestation_kind,
            d.english_gloss, d.transliteration, d.category, d.confidence,
            d.is_mystery, d.homograph_flag, d.model_used, d.human_verified,
            d.created_at, d.updated_at, d.evidence_json
        FROM dossiers d
        JOIN clusters c ON c.cluster_id = d.cluster_id
        WHERE {' AND '.join(where)}
        """,
        params,
    ).fetchall()
    if not rows:
        return {"total_dossiers": 0, "stale_count": 0, "items": []}

    cids = [int(r["cluster_id"]) for r in rows]
    ph = ",".join("?" for _ in cids)

    # Batch source_types per cluster
    src_map: dict[int, dict[str, int]] = {}
    for sr in store.conn.execute(
        f"""
        SELECT o.cluster_id, d.source_type, COUNT(DISTINCT d.doc_id) AS n
        FROM occurrences o
        JOIN documents d ON d.doc_id = o.doc_id
        WHERE o.cluster_id IN ({ph})
        GROUP BY o.cluster_id, d.source_type
        """,
        cids,
    ).fetchall():
        src_map.setdefault(int(sr["cluster_id"]), {})[str(sr["source_type"] or "openiti")] = int(sr["n"])

    # Batch explicit synonym counts
    syn_map: dict[int, int] = {
        int(sr["cluster_id"]): int(sr["n"])
        for sr in store.conn.execute(
            f"SELECT cluster_id, COUNT(*) AS n FROM explicit_synonyms WHERE cluster_id IN ({ph}) GROUP BY cluster_id",
            cids,
        ).fetchall()
    }

    xling_counts = _cached_xling_cluster_counts(store)

    # Revision counts per (domain, variant_key)
    rev_map: dict[tuple[str, str], int] = {
        (str(r["domain"]), str(r["variant_key"])): int(r["n"])
        for r in store.conn.execute(
            "SELECT domain, variant_key, COUNT(*) AS n FROM dossier_revisions GROUP BY domain, variant_key"
        ).fetchall()
    }

    items: list[dict[str, Any]] = []
    for r in rows:
        cid = int(r["cluster_id"])
        dom = str(r["domain"])
        cur_ev = {
            "doc_count": int(r["doc_count"]),
            "total_occurrences": int(r["total_occurrences"]),
            "source_types": src_map.get(cid, {}),
            "explicit_synonym_count": syn_map.get(cid, 0),
            "xling_bridge_count": xling_counts.get(cid, 0),
            "dict_status": str(r["dict_status"] or "unchecked"),
        }
        try:
            old_ev = json.loads(r["evidence_json"] or "{}")
        except Exception:
            old_ev = {}
        score, reasons, is_legacy = _diff_evidence(old_ev, cur_ev)
        if score <= 0:
            continue
        rom = r["transliteration"] or store._romanize_for_domain(dom, r["canonical_form"])
        items.append(
            {
                "cluster_id": cid,
                "domain": dom,
                "variant_key": r["variant_key"],
                "canonical_form": r["canonical_form"],
                "romanized": rom,
                "english_gloss": r["english_gloss"],
                "category": r["category"],
                "confidence": r["confidence"],
                "is_mystery": bool(r["is_mystery"]),
                "homograph_flag": bool(r["homograph_flag"]),
                "human_verified": bool(r["human_verified"]),
                "dict_status": str(r["dict_status"] or "unchecked"),
                "attestation_kind": str(r["attestation_kind"] or ""),
                "model_used": r["model_used"],
                "analyzed_at": r["updated_at"] or r["created_at"],
                "staleness_score": score,
                "is_legacy": is_legacy,
                "reasons": reasons,
                "revision_count": rev_map.get((dom, str(r["variant_key"])), 0),
                "current_evidence": cur_ev,
            }
        )

    items.sort(key=lambda x: (-x["staleness_score"], -x["current_evidence"]["doc_count"]))
    sliced = items if (limit is None or int(limit) <= 0) else items[: int(limit)]
    store._enrich_with_curation_tags(sliced)
    return {
        "total_dossiers": len(rows),
        "stale_count": len(items),
        "items": sliced,
    }


def build_daily_five(store: RediscoverStore, domain: str = "arabic_premodern") -> list[dict[str, Any]]:
    """Return a balanced 5-card guided warm-up queue for effortless session re-entry."""
    seen_map = store.get_seen_map(domain)
    cards: list[dict[str, Any]] = []
    used_cids: set[int] = set()

    # 1. Top Stale Dossier with fresh cross-references
    stale = compute_batch_staleness(store, domain=domain, limit=8)
    for s in stale.get("items", []):
        if s["cluster_id"] not in used_cids:
            cards.append(
                {
                    "slot": "stale_dossier",
                    "badge": "↻ New Evidence",
                    "color": "#f0883e",
                    "cluster_id": s["cluster_id"],
                    "domain": s["domain"],
                    "title": s["romanized"],
                    "subtitle": s["english_gloss"],
                    "why": " · ".join(s["reasons"][:3]),
                }
            )
            used_cids.add(s["cluster_id"])
            break

    # 2. Unvisited ★ Not in Official Dictionaries mystery
    unatt = store.top_clusters(domain=domain, limit=40, exclude_near_known=True, dict_status="unattested", min_variants=1)
    for c in unatt:
        cid = int(c["cluster_id"])
        if cid in used_cids or c["variant_key"] in seen_map:
            continue
        cards.append(
            {
                "slot": "unvisited_unattested",
                "badge": "★ Fresh Unattested",
                "color": "#ffd866",
                "cluster_id": cid,
                "domain": domain,
                "title": c["romanized"],
                "subtitle": c["canonical_form"],
                "why": f"{c['doc_count']} docs · {len(c['variant_forms'])} variants · never viewed yet",
            }
        )
        used_cids.add(cid)
        break

    # 3. Rich Explicit Multilingual Synonym (Berber / Persian / Syriac / Punic / Greek)
    syn_rows = store.conn.execute(
        """
        SELECT es.cluster_id, es.language, es.foreign_form,
               c.canonical_form, c.variant_key, c.doc_count
        FROM explicit_synonyms es
        JOIN clusters c ON c.cluster_id = es.cluster_id
        WHERE es.domain = ? AND es.cluster_id IS NOT NULL
        ORDER BY CASE WHEN es.language IN ('Amazigh (Berber)','Persian','Syriac','Indian (Sanskrit/Prakrit)','Coptic','Punic (Africans)') THEN 0 ELSE 1 END,
                 c.doc_count DESC
        LIMIT 25
        """,
        (domain,),
    ).fetchall()
    for sr in syn_rows:
        cid = int(sr["cluster_id"])
        if cid in used_cids:
            continue
        rom = store._romanize_for_domain(domain, sr["canonical_form"])
        cards.append(
            {
                "slot": "explicit_synonym",
                "badge": f"🗣️ {sr['language']} Synonym",
                "color": "#bc8cff",
                "cluster_id": cid,
                "domain": domain,
                "title": rom,
                "subtitle": f"{sr['language']}: {sr['foreign_form']}",
                "why": f"Explicitly named in source · {sr['doc_count']} docs",
            }
        )
        used_cids.add(cid)
        break

    # 4. Unverified AI Dossier ready for quick human sign-off
    unver = store.conn.execute(
        """
        SELECT c.cluster_id, c.canonical_form, c.variant_key, c.doc_count,
               d.english_gloss, d.transliteration, d.category
        FROM dossiers d
        JOIN clusters c ON c.cluster_id = d.cluster_id
        WHERE c.domain = ? AND d.human_verified = 0 AND d.english_gloss != ''
        ORDER BY c.doc_count DESC
        LIMIT 25
        """,
        (domain,),
    ).fetchall()
    for ur in unver:
        cid = int(ur["cluster_id"])
        if cid in used_cids:
            continue
        cards.append(
            {
                "slot": "verify_candidate",
                "badge": "✓ Quick Verify",
                "color": "#3fb950",
                "cluster_id": cid,
                "domain": domain,
                "title": ur["transliteration"] or store._romanize_for_domain(domain, ur["canonical_form"]),
                "subtitle": ur["english_gloss"],
                "why": f"{ur['category']} · {ur['doc_count']} docs · AI hypothesis awaiting human check",
            }
        )
        used_cids.add(cid)
        break

    # 5. Unreviewed Cross-Lingual English Pivot or Unrecorded Orthographic Variant
    uvar = store.top_clusters(domain=domain, limit=25, exclude_near_known=True, dict_status="unrecorded_variant")
    for c in uvar:
        cid = int(c["cluster_id"])
        if cid in used_cids or c["variant_key"] in seen_map:
            continue
        head = (c.get("dict_meta") or {}).get("rasm_dict_match") or ""
        cards.append(
            {
                "slot": "unrecorded_variant",
                "badge": "★ Unrecorded Variant",
                "color": "#58a6ff",
                "cluster_id": cid,
                "domain": domain,
                "title": c["romanized"],
                "subtitle": f"matches {head}" if head else c["canonical_form"],
                "why": f"{c['doc_count']} docs · {len(c['variant_forms'])} spelling variants",
            }
        )
        used_cids.add(cid)
        break

    return cards


def compare_two_clusters(store: RediscoverStore, cid_a: int, cid_b: int) -> dict[str, Any]:
    """Side-by-side 'Are these two the same word?' comparator (works within or across domains)."""
    da = store.cluster_detail(cid_a)
    db = store.cluster_detail(cid_b)
    if not da or not db:
        raise ValueError("One or both clusters were not found")

    docs_a = {d["doc_id"]: d for d in da.get("documents", [])}
    docs_b = {d["doc_id"]: d for d in db.get("documents", [])}
    shared_docs = sorted(set(docs_a) & set(docs_b))

    # Guild neighbor overlap (same-domain exact neighbor IDs, cross-domain gloss/romanized overlap)
    na = {int(n["neighbor_id"]): n for n in da.get("guild_neighbors", [])}
    nb = {int(n["neighbor_id"]): n for n in db.get("guild_neighbors", [])}
    shared_neighbor_ids = sorted(set(na) & set(nb))
    shared_neighbors = [
        {
            "cluster_id": nid,
            "romanized": na[nid]["romanized"],
            "canonical_form": na[nid]["canonical_form"],
            "english_gloss": na[nid].get("english_gloss") or "",
        }
        for nid in shared_neighbor_ids
    ]
    union_n = len(set(na) | set(nb))
    guild_jaccard = round(len(shared_neighbor_ids) / union_n, 3) if union_n else 0.0

    # Check direct guild co-occurrence edge between A and B
    direct_edge = None
    if da["domain"] == db["domain"]:
        lo, hi = (min(cid_a, cid_b), max(cid_a, cid_b))
        erow = store.conn.execute(
            "SELECT weight, co_passage_count, co_doc_count FROM cluster_edges WHERE src_cluster_id = ? AND dst_cluster_id = ?",
            (lo, hi),
        ).fetchone()
        if erow:
            direct_edge = dict(erow)

    # Explicit synonyms for both
    def _syns(cid: int) -> list[dict[str, Any]]:
        rows = store.conn.execute(
            "SELECT language, foreign_form, doc_id FROM explicit_synonyms WHERE cluster_id = ? LIMIT 12",
            (cid,),
        ).fetchall()
        return [dict(r) for r in rows]

    def _date_span(cid: int) -> dict[str, Any]:
        row = store.conn.execute(
            """
            SELECT MIN(d.date_ce) AS min_ce, MAX(d.date_ce) AS max_ce
            FROM occurrences o JOIN documents d ON d.doc_id = o.doc_id
            WHERE o.cluster_id = ? AND d.date_ce IS NOT NULL
            """,
            (cid,),
        ).fetchone()
        return {"min_ce": row["min_ce"] if row else None, "max_ce": row["max_ce"] if row else None}

    def _pack(d: dict[str, Any]) -> dict[str, Any]:
        dos = d.get("dossier") or {}
        return {
            "cluster_id": d["cluster_id"],
            "domain": d["domain"],
            "canonical_form": d["canonical_form"],
            "romanized": d["romanized"],
            "variant_key": d["variant_key"],
            "doc_count": d["doc_count"],
            "total_occurrences": d["total_occurrences"],
            "dict_status": d.get("dict_status", "unchecked"),
            "wiktionary_gloss": (d.get("dict_meta") or {}).get("wiktionary_gloss") or "",
            "english_gloss": dos.get("english_gloss") or "",
            "category": dos.get("category") or "",
            "summary": dos.get("summary") or "",
            "date_span_ce": _date_span(d["cluster_id"]),
            "explicit_synonyms": _syns(d["cluster_id"]),
            "top_neighbors": [
                {"cluster_id": n["neighbor_id"], "romanized": n["romanized"], "english_gloss": n.get("english_gloss") or ""}
                for n in d.get("guild_neighbors", [])[:8]
            ],
        }

    # Verdict hint
    signals: list[str] = []
    if direct_edge:
        signals.append(f"Co-occur directly in {direct_edge['co_passage_count']} passage(s) across {direct_edge['co_doc_count']} doc(s) (often paired ingredients rather than synonyms)")
    elif shared_neighbors:
        signals.append(f"Share {len(shared_neighbors)} Ingredient Guild neighbors (Jaccard {guild_jaccard}) without co-occurring — classic distributional synonym / substitute signal!")
    if shared_docs:
        signals.append(f"Appear in {len(shared_docs)} shared manuscript(s)")
    if da["domain"] != db["domain"]:
        signals.append(f"Cross-domain comparison ({da['domain']} vs {db['domain']})")

    return {
        "a": _pack(da),
        "b": _pack(db),
        "shared_docs": shared_docs[:15],
        "shared_doc_count": len(shared_docs),
        "shared_neighbors": shared_neighbors,
        "guild_jaccard": guild_jaccard,
        "direct_cooccurrence": direct_edge,
        "signals": signals or ["Little direct overlap detected in manuscripts or ingredient guilds."],
    }


def compute_session_digest(store: RediscoverStore) -> dict[str, Any]:
    """Compute 'What changed since your last session?' compared against the saved snapshot."""
    domains_info = store.list_loaded_domains()
    doc_counts = {d["domain"]: int(d["documents"]) for d in domains_info}
    total_docs = sum(doc_counts.values())
    genizah_row = store.conn.execute(
        "SELECT COUNT(*) AS n FROM documents WHERE source_type = 'genizah_pgp'"
    ).fetchone()
    genizah_docs = int(genizah_row["n"]) if genizah_row else 0
    syn_row = store.conn.execute("SELECT COUNT(*) AS n FROM explicit_synonyms").fetchone()
    total_syns = int(syn_row["n"]) if syn_row else 0
    dos_row = store.conn.execute("SELECT COUNT(*) AS n FROM dossiers WHERE english_gloss != ''").fetchone()
    total_dossiers = int(dos_row["n"]) if dos_row else 0
    rev_row = store.conn.execute("SELECT COUNT(*) AS n FROM dossier_revisions").fetchone()
    total_revs = int(rev_row["n"]) if rev_row else 0

    # Cached 3-way bridges count
    three_way = 0
    crow = store.conn.execute(
        "SELECT payload_json FROM computed_cache WHERE cache_key LIKE 'cross_lingual_bridges%' ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    if crow:
        try:
            payload = json.loads(crow["payload_json"])
            three_way = int(payload.get("trilingual_bridge_count") or 0)
        except Exception:
            pass

    stale_summary = compute_batch_staleness(store, domain=None, limit=50)
    current = {
        "total_docs": total_docs,
        "doc_counts": doc_counts,
        "genizah_docs": genizah_docs,
        "explicit_synonyms": total_syns,
        "dossiers": total_dossiers,
        "revisions": total_revs,
        "three_way_bridges": three_way,
        "stale_dossiers": stale_summary["stale_count"],
    }

    prev_snap = store.get_last_session_snapshot()
    if not prev_snap:
        highlights = [
            f"{total_docs:,} manuscripts loaded across {len(doc_counts)} domain(s) ({genizah_docs} Genizah)",
            f"{total_syns:,} explicit multilingual synonyms mined",
            f"{three_way} live 3-way Greek↔Arabic↔Latin bridges",
        ]
        if stale_summary["stale_count"] > 0:
            highlights.append(f"{stale_summary['stale_count']} existing dossiers have fresh cross-references worth re-analyzing")
        return {
            "has_changes": True,
            "is_first_visit": True,
            "last_visit_at": None,
            "current": current,
            "deltas": {},
            "highlights": highlights,
        }

    prev = prev_snap["payload"]
    deltas: dict[str, int] = {}
    highlights: list[str] = []
    for key, label in (
        ("total_docs", "manuscripts"),
        ("genizah_docs", "Genizah slips"),
        ("explicit_synonyms", "explicit synonyms"),
        ("three_way_bridges", "3-way bridges"),
        ("dossiers", "dossiers"),
        ("revisions", "evolved interpretations"),
    ):
        diff = int(current.get(key, 0)) - int(prev.get(key, 0))
        if diff != 0:
            deltas[key] = diff
            sign = "+" if diff > 0 else ""
            highlights.append(f"{sign}{diff:,} {label}")
    if stale_summary["stale_count"] > 0:
        highlights.append(f"{stale_summary['stale_count']} dossier(s) with new evidence ready to re-analyze")

    return {
        "has_changes": bool(deltas) or stale_summary["stale_count"] > 0,
        "is_first_visit": False,
        "last_visit_at": prev_snap["created_at"],
        "current": current,
        "deltas": deltas,
        "highlights": highlights,
    }


def render_markdown_card(store: RediscoverStore, cluster_id: int) -> str:
    """Render a clean, citation-ready Markdown / Obsidian research note for a cluster."""
    d = store.cluster_detail(cluster_id)
    if not d:
        raise ValueError(f"Cluster {cluster_id} not found")
    dos = d.get("dossier") or {}
    note = store.get_cluster_note(d["domain"], d["variant_key"])
    revs = store.list_dossier_revisions(domain=d["domain"], variant_key=d["variant_key"], limit=10)
    syns = store.conn.execute(
        "SELECT language, foreign_form, doc_id, context FROM explicit_synonyms WHERE cluster_id = ? LIMIT 8",
        (cluster_id,),
    ).fetchall()

    lines = [
        f"# {d['romanized']} ({d['canonical_form']})",
        "",
        f"- **Domain:** `{d['domain']}` | **Variant Key:** `{d['variant_key']}`",
        f"- **Corpus Spread:** {d['doc_count']} manuscripts, {d['total_occurrences']} occurrences (`{d['attestation_kind']}`, IDF `{d['idf_score']}`)",
        f"- **Dictionary Status:** `{d.get('dict_status', 'unchecked')}`"
        + (f" — *{(d.get('dict_meta') or {}).get('wiktionary_gloss')}*" if (d.get("dict_meta") or {}).get("wiktionary_gloss") else ""),
    ]
    if dos.get("english_gloss"):
        status_tag = "Human Verified" if dos.get("human_verified") else f"AI Hypothesis ({dos.get('model_used', 'LLM')})"
        lines += [
            f"- **Interpretation [{status_tag}]:** **{dos['english_gloss']}** (`{dos.get('category', 'other')}`, confidence: `{dos.get('confidence', 'medium')}`)",
            "",
            "## Summary",
            dos.get("summary") or "",
            "",
            f"**Etymology & Variants:** {dos.get('etymology_and_variants') or '—'}",
        ]
    if note and note.get("note"):
        lines += ["", "## My Research Note", note["note"]]
    if revs:
        lines += ["", "## Interpretation Evolution"]
        for rv in revs:
            lines.append(
                f"- **v{rv['version_num']}** ({rv['created_at']}): **{rv['english_gloss']}** (`{rv['category']}`) — *{rv['change_summary']}*"
            )
    if syns:
        lines += ["", "## Explicit Synonyms in Primary Sources"]
        for s in syns:
            lines.append(f"- **{s['language']}:** {s['foreign_form']} ({s['doc_id']}) — _{s['context']}_")

    variants_str = ", ".join(f"{k} ({v})" for k, v in list((d.get("variant_forms") or {}).items())[:10])
    lines += ["", f"## Observed Variants", variants_str or "—", "", "## Primary Witness Attestations"]
    for o in (d.get("occurrences") or [])[:5]:
        yr = o.get("date_ah")
        yr_str = f"{yr} AH" if (yr and d["domain"] == "arabic_premodern") else (f"{abs(yr)} BCE" if (yr and yr < 0) else (f"{yr} CE" if yr else "undated"))
        lines.append(f"- **{o['doc_id']}** ({yr_str}, {o.get('region') or '—'}): …{o['context_before']} **{o['surface_form']}** {o['context_after']}…")
        if o.get("english_translation"):
            lines.append(f"  - *EN:* {o['english_translation']}")
    return "\n".join(lines) + "\n"
