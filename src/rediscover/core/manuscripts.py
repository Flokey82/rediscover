"""Per-Manuscript Solve & Complete Workbench + Co-Occurring Unknown Hotspot Discovery."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from rediscover.core.store import RediscoverStore


def _effective_scope(store: RediscoverStore, domain: str, scope: str) -> str:
    """Use 'not_in_dicts' when dictionaries are synced for this domain; fallback to 'all_rare' otherwise."""
    if scope != "not_in_dicts":
        return "all_rare"
    row = store.conn.execute(
        "SELECT COUNT(*) FROM clusters WHERE domain = ? AND near_known_flag = 0 AND dict_status IN ('unattested', 'unrecorded_variant')",
        (domain,),
    ).fetchone()
    return "not_in_dicts" if (row and int(row[0]) > 0) else "all_rare"


def _scope_sql(eff_scope: str, alias: str = "c") -> str:
    if eff_scope == "not_in_dicts":
        return f"{alias}.near_known_flag = 0 AND {alias}.dict_status IN ('unattested', 'unrecorded_variant')"
    return f"{alias}.near_known_flag = 0"


def list_manuscript_progress(
    store: RediscoverStore,
    domain: str = "arabic_premodern",
    scope: str = "not_in_dicts",
    sort: str = "closest",
    source_type: str | None = None,
    discipline: str | None = None,
    search: str | None = None,
    limit: int = 80,
) -> dict[str, Any]:
    """List manuscripts in a domain with completion progress bars and mystery hotspot counts."""
    eff_scope = _effective_scope(store, domain, scope)
    sc_cond = _scope_sql(eff_scope, "c")

    doc_where = ["doc.domain = ?"]
    params: list[Any] = [domain]
    if source_type:
        doc_where.append("doc.source_type = ?")
        params.append(source_type)
    if discipline:
        doc_where.append("doc.discipline = ?")
        params.append(discipline)
    if search:
        doc_where.append("(doc.doc_id LIKE ? OR doc.title LIKE ? OR doc.author LIKE ? OR doc.region LIKE ?)")
        like = f"%{search.strip()}%"
        params.extend([like, like, like, like])

    # Aggregate distinct scoped clusters per document (verified / analyzed / open)
    rows = store.conn.execute(
        f"""
        WITH scoped AS (
            SELECT
                o.doc_id,
                c.cluster_id,
                CASE WHEN COALESCE(dos.human_verified, 0) = 1 THEN 1 ELSE 0 END AS is_verified,
                CASE WHEN COALESCE(dos.human_verified, 0) = 0
                      AND dos.english_gloss IS NOT NULL AND dos.english_gloss != '' THEN 1 ELSE 0 END AS is_analyzed
            FROM occurrences o
            JOIN clusters c ON c.cluster_id = o.cluster_id
            LEFT JOIN dossiers dos ON dos.cluster_id = c.cluster_id
            WHERE c.domain = ? AND {sc_cond}
            GROUP BY o.doc_id, c.cluster_id
        ),
        doc_agg AS (
            SELECT
                doc_id,
                COUNT(*) AS total_terms,
                SUM(is_verified) AS verified_terms,
                SUM(is_analyzed) AS analyzed_terms
            FROM scoped
            GROUP BY doc_id
        ),
        hotspots AS (
            SELECT doc_id, COUNT(*) AS hotspot_passages, MAX(n_open) AS max_passage_open
            FROM (
                SELECT o.doc_id, o.passage_id, COUNT(DISTINCT c.cluster_id) AS n_open
                FROM occurrences o
                JOIN clusters c ON c.cluster_id = o.cluster_id
                LEFT JOIN dossiers dos ON dos.cluster_id = c.cluster_id
                WHERE c.domain = ? AND {sc_cond}
                  AND (dos.english_gloss IS NULL OR dos.english_gloss = '')
                GROUP BY o.doc_id, o.passage_id
                HAVING COUNT(DISTINCT c.cluster_id) >= 2
            )
            GROUP BY doc_id
        )
        SELECT
            doc.doc_id, doc.title, doc.author, doc.date_ah, doc.date_ce,
            doc.region, doc.source_type, doc.discipline, doc.token_count,
            COALESCE(da.total_terms, 0) AS total_terms,
            COALESCE(da.verified_terms, 0) AS verified_terms,
            COALESCE(da.analyzed_terms, 0) AS analyzed_terms,
            COALESCE(hs.hotspot_passages, 0) AS hotspot_passages,
            COALESCE(hs.max_passage_open, 0) AS max_passage_open
        FROM documents doc
        LEFT JOIN doc_agg da ON da.doc_id = doc.doc_id
        LEFT JOIN hotspots hs ON hs.doc_id = doc.doc_id
        WHERE {' AND '.join(doc_where)} AND COALESCE(da.total_terms, 0) > 0
        """,
        [domain, domain, *params],
    ).fetchall()

    items: list[dict[str, Any]] = []
    total_completed = 0
    for r in rows:
        total = int(r["total_terms"])
        verified = int(r["verified_terms"])
        analyzed = int(r["analyzed_terms"])
        solved = verified + analyzed
        open_n = max(0, total - solved)
        pct = round(100.0 * solved / max(1, total), 1)
        if open_n == 0:
            total_completed += 1
        items.append(
            {
                "doc_id": r["doc_id"],
                "title": r["title"] or r["doc_id"],
                "author": r["author"] or "",
                "date_ah": r["date_ah"],
                "date_ce": r["date_ce"],
                "region": r["region"] or "",
                "source_type": r["source_type"] or "openiti",
                "discipline": r["discipline"] or "medicine",
                "token_count": int(r["token_count"] or 0),
                "total_terms": total,
                "verified_terms": verified,
                "analyzed_terms": analyzed,
                "solved_terms": solved,
                "open_terms": open_n,
                "pct_complete": pct,
                "hotspot_passages": int(r["hotspot_passages"] or 0),
                "max_passage_open": int(r["max_passage_open"] or 0),
            }
        )

    if sort == "most_open":
        items.sort(key=lambda x: (-x["open_terms"], -x["total_terms"], x["doc_id"]))
    elif sort == "hotspots":
        items.sort(key=lambda x: (-x["hotspot_passages"], -x["max_passage_open"], -x["open_terms"]))
    elif sort == "completed":
        items.sort(key=lambda x: (-x["pct_complete"], -x["solved_terms"], x["open_terms"]))
    elif sort == "chronological":
        items.sort(key=lambda x: (x["date_ce"] if x["date_ce"] is not None else 9999, x["doc_id"]))
    else:
        # "closest": unfinished manuscripts closest to 100% (or small finishable open count) first!
        items.sort(
            key=lambda x: (
                1 if x["open_terms"] == 0 else 0,
                -x["pct_complete"],
                x["open_terms"],
                -x["total_terms"],
            )
        )

    return {
        "domain": domain,
        "scope": eff_scope,
        "sort": sort,
        "total_manuscripts": len(items),
        "completed_manuscripts": total_completed,
        "items": items[:limit],
    }


def list_manuscript_catalog(
    store: RediscoverStore,
    domain: str = "arabic_premodern",
    discipline: str | None = None,
    source_type: str | None = None,
    region: str | None = None,
    author_id: str | None = None,
    has_iiif: bool = False,
    has_translations: bool = False,
    search: str | None = None,
    sort: str = "date_asc",
    page: int = 1,
    page_size: int = 40,
) -> dict[str, Any]:
    """Full searchable, sortable, paginated Master Index of ALL manuscripts & metadata."""
    from rediscover.core.authors import canonical_author_for_doc

    where = ["1=1"]
    params: list[Any] = []
    if domain and domain != "all":
        where.append("d.domain = ?")
        params.append(domain)
    if discipline:
        where.append("d.discipline = ?")
        params.append(discipline)
    if source_type:
        where.append("d.source_type = ?")
        params.append(source_type)
    if region:
        where.append("d.region LIKE ?")
        params.append(f"%{region.strip()}%")
    if search:
        like = f"%{search.strip()}%"
        where.append(
            "(d.doc_id LIKE ? OR d.title LIKE ? OR d.author LIKE ? OR d.region LIKE ? "
            "OR d.genre LIKE ? OR d.discipline LIKE ? OR d.source_type LIKE ?)"
        )
        params.extend([like, like, like, like, like, like, like])

    rows = store.conn.execute(
        f"""
        SELECT
            d.doc_id, d.title, d.author, d.date_ah, d.date_ce, d.region, d.genre,
            d.domain, d.source_type, d.discipline, d.token_count, d.metadata_json,
            (SELECT COUNT(*) FROM passages p WHERE p.doc_id = d.doc_id) AS passage_count,
            (SELECT COUNT(*) FROM passage_translations pt
              WHERE pt.domain = d.domain AND pt.doc_id = d.doc_id AND pt.english != '') AS translated_passages,
            (SELECT COUNT(DISTINCT o.cluster_id) FROM occurrences o
              JOIN clusters c ON c.cluster_id = o.cluster_id
              WHERE o.doc_id = d.doc_id AND c.near_known_flag = 0) AS rare_clusters
        FROM documents d
        WHERE {' AND '.join(where)}
        """,
        params,
    ).fetchall()

    items: list[dict[str, Any]] = []
    reg_counts: dict[str, int] = defaultdict(int)
    disc_counts: dict[str, int] = defaultdict(int)
    src_counts: dict[str, int] = defaultdict(int)
    total_tokens = 0

    for r in rows:
        meta = json.loads(r["metadata_json"] or "{}")
        iiif_url = str(meta.get("IIIF") or meta.get("iiif_url") or "").strip()
        if has_iiif and not iiif_url:
            continue
        tr_p = int(r["translated_passages"] or 0)
        if has_translations and tr_p <= 0:
            continue
        rd = dict(r)
        aid, aname = canonical_author_for_doc(rd)
        if author_id and aid != author_id:
            continue
        item = {
            "doc_id": r["doc_id"],
            "title": r["title"] or r["doc_id"],
            "author": r["author"] or "",
            "author_id": aid,
            "author_display": aname,
            "date_ah": r["date_ah"],
            "date_ce": r["date_ce"],
            "region": r["region"] or "",
            "genre": r["genre"] or "",
            "domain": r["domain"],
            "source_type": r["source_type"] or "openiti",
            "discipline": r["discipline"] or "medicine",
            "token_count": int(r["token_count"] or 0),
            "passage_count": int(r["passage_count"] or 0),
            "translated_passages": tr_p,
            "rare_clusters": int(r["rare_clusters"] or 0),
            "has_iiif": bool(iiif_url),
            "iiif_url": iiif_url,
        }
        items.append(item)
        total_tokens += item["token_count"]
        if item["region"]:
            reg_counts[item["region"]] += 1
        disc_counts[item["discipline"]] += 1
        src_counts[item["source_type"]] += 1

    if sort == "date_desc":
        items.sort(key=lambda x: (x["date_ce"] is None, -(x["date_ce"] or -9999), x["doc_id"]))
    elif sort == "tokens_desc":
        items.sort(key=lambda x: (-x["token_count"], x["doc_id"]))
    elif sort == "rare_desc":
        items.sort(key=lambda x: (-x["rare_clusters"], -x["token_count"]))
    elif sort == "translated_desc":
        items.sort(key=lambda x: (-x["translated_passages"], -x["passage_count"]))
    elif sort == "author":
        items.sort(key=lambda x: (x["author_display"].lower(), x["date_ce"] or 9999, x["doc_id"]))
    elif sort == "title":
        items.sort(key=lambda x: (x["title"].lower(), x["doc_id"]))
    else:  # date_asc
        items.sort(key=lambda x: (x["date_ce"] is None, x["date_ce"] or 9999, x["doc_id"]))

    total = len(items)
    total_pages = max(1, (total + page_size - 1) // page_size)
    cur_page = max(1, min(page, total_pages))
    start = (cur_page - 1) * page_size

    return {
        "domain": domain,
        "total": total,
        "total_tokens": total_tokens,
        "page": cur_page,
        "page_size": page_size,
        "total_pages": total_pages,
        "facets": {
            "regions": sorted(reg_counts.items(), key=lambda kv: -kv[1])[:30],
            "disciplines": dict(disc_counts),
            "source_types": dict(src_counts),
        },
        "items": items[start : start + page_size],
    }


def get_manuscript_workbench(
    store: RediscoverStore,
    doc_id: str,
    scope: str = "not_in_dicts",
    limit_words: int = 80,
    limit_hotspots: int = 15,
) -> dict[str, Any]:
    """Detailed Solve-a-Manuscript workspace: open/solved words, mystery hotspot passages, and cross-linked manuscripts."""
    doc_row = store.conn.execute(
        "SELECT doc_id, uri, title, author, date_ah, date_ce, region, genre, domain, source_type, token_count, metadata_json "
        "FROM documents WHERE doc_id = ?",
        (doc_id,),
    ).fetchone()
    if not doc_row:
        raise ValueError(f"Manuscript '{doc_id}' not found")
    doc = dict(doc_row)
    meta = json.loads(doc.pop("metadata_json", "{}") or "{}")
    doc["iiif_url"] = str(meta.get("IIIF") or meta.get("iiif_url") or "").strip()
    domain = doc["domain"]
    eff_scope = _effective_scope(store, domain, scope)
    sc_cond = _scope_sql(eff_scope, "c")

    # 1. All scoped clusters appearing in this manuscript
    crows = store.conn.execute(
        f"""
        SELECT
            c.cluster_id, c.variant_key, c.canonical_form, c.variant_forms_json,
            c.doc_count, c.total_occurrences, c.idf_score, c.attestation_kind,
            c.dict_status, c.dict_meta_json,
            COUNT(o.occ_id) AS in_doc_occs,
            dos.english_gloss, dos.transliteration, dos.category, dos.is_mystery,
            dos.human_verified, dos.confidence
        FROM occurrences o
        JOIN clusters c ON c.cluster_id = o.cluster_id
        LEFT JOIN dossiers dos ON dos.cluster_id = c.cluster_id
        WHERE o.doc_id = ? AND c.domain = ? AND {sc_cond}
        GROUP BY c.cluster_id
        ORDER BY
            CASE WHEN dos.english_gloss IS NULL OR dos.english_gloss = '' THEN 0 ELSE 1 END,
            CASE WHEN c.dict_status = 'unattested' THEN 0 WHEN c.dict_status = 'unrecorded_variant' THEN 1 ELSE 2 END,
            in_doc_occs DESC, c.doc_count DESC
        """,
        (doc_id, domain),
    ).fetchall()

    all_cids = [int(r["cluster_id"]) for r in crows]
    other_docs_by_cid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    linked_doc_open: dict[str, list[dict[str, Any]]] = defaultdict(list)
    linked_doc_total: dict[str, int] = defaultdict(int)
    linked_doc_meta: dict[str, dict[str, Any]] = {}

    open_cids_set = {
        int(r["cluster_id"])
        for r in crows
        if not (r["english_gloss"] and str(r["english_gloss"]).strip())
    }

    if all_cids:
        ph = ",".join("?" for _ in all_cids)
        # Fetch all other manuscripts sharing these scoped clusters
        orows = store.conn.execute(
            f"""
            SELECT DISTINCT
                o.cluster_id, d.doc_id, d.title, d.date_ah, d.date_ce, d.region, d.source_type
            FROM occurrences o
            JOIN documents d ON d.doc_id = o.doc_id
            WHERE o.cluster_id IN ({ph}) AND o.doc_id != ?
            ORDER BY d.date_ce ASC NULLS LAST, d.doc_id
            """,
            [*all_cids, doc_id],
        ).fetchall()
        cid_info_map: dict[int, dict[str, Any]] = {}
        for r in crows:
            cid = int(r["cluster_id"])
            rom = r["transliteration"] or store._romanize_for_domain(domain, r["canonical_form"])
            cid_info_map[cid] = {
                "cluster_id": cid,
                "canonical_form": r["canonical_form"],
                "romanized": rom,
                "dict_status": r["dict_status"] or "unchecked",
            }
        for r in orows:
            cid = int(r["cluster_id"])
            odid = str(r["doc_id"])
            if len(other_docs_by_cid[cid]) < 6:
                other_docs_by_cid[cid].append(
                    {
                        "doc_id": odid,
                        "title": r["title"] or odid,
                        "date_ah": r["date_ah"],
                        "source_type": r["source_type"] or "openiti",
                    }
                )
            linked_doc_total[odid] += 1
            if odid not in linked_doc_meta:
                linked_doc_meta[odid] = {
                    "doc_id": odid,
                    "title": r["title"] or odid,
                    "date_ah": r["date_ah"],
                    "date_ce": r["date_ce"],
                    "region": r["region"] or "",
                    "source_type": r["source_type"] or "openiti",
                }
            if cid in open_cids_set:
                linked_doc_open[odid].append(cid_info_map[cid])

    open_words: list[dict[str, Any]] = []
    solved_words: list[dict[str, Any]] = []
    verified_n = 0
    analyzed_n = 0
    for r in crows:
        cid = int(r["cluster_id"])
        dm = json.loads(r["dict_meta_json"] or "{}")
        rom = r["transliteration"] or store._romanize_for_domain(domain, r["canonical_form"])
        is_verified = bool(r["human_verified"])
        has_gloss = bool(r["english_gloss"] and str(r["english_gloss"]).strip())
        if is_verified:
            verified_n += 1
        elif has_gloss:
            analyzed_n += 1
        entry = {
            "cluster_id": cid,
            "variant_key": r["variant_key"],
            "canonical_form": r["canonical_form"],
            "romanized": rom,
            "variant_count": len(json.loads(r["variant_forms_json"] or "{}")),
            "doc_count": int(r["doc_count"]),
            "in_doc_occs": int(r["in_doc_occs"]),
            "dict_status": r["dict_status"] or "unchecked",
            "wiktionary_gloss": dm.get("wiktionary_gloss") or "",
            "english_gloss": r["english_gloss"] or "",
            "category": r["category"] or "",
            "is_mystery": bool(r["is_mystery"]),
            "human_verified": is_verified,
            "other_docs": other_docs_by_cid.get(cid, []),
        }
        if has_gloss or is_verified:
            solved_words.append(entry)
        else:
            open_words.append(entry)

    # 2. Dense "Mystery Hotspot" Passages inside this manuscript (>= 2 distinct open clusters in same passage!)
    hs_rows = store.conn.execute(
        f"""
        SELECT o.passage_id, p.seq_idx, p.heading, p.page_ref, p.raw_text,
               COUNT(DISTINCT c.cluster_id) AS open_cluster_count
        FROM occurrences o
        JOIN passages p ON p.passage_id = o.passage_id
        JOIN clusters c ON c.cluster_id = o.cluster_id
        LEFT JOIN dossiers dos ON dos.cluster_id = c.cluster_id
        WHERE o.doc_id = ? AND c.domain = ? AND {sc_cond}
          AND (dos.english_gloss IS NULL OR dos.english_gloss = '')
        GROUP BY o.passage_id
        HAVING COUNT(DISTINCT c.cluster_id) >= 2
        ORDER BY open_cluster_count DESC, p.seq_idx ASC
        LIMIT ?
        """,
        (doc_id, domain, limit_hotspots),
    ).fetchall()

    hotspots: list[dict[str, Any]] = []
    for hr in hs_rows:
        pid = int(hr["passage_id"])
        trows = store.conn.execute(
            f"""
            SELECT DISTINCT c.cluster_id, o.surface_form, c.canonical_form, c.dict_status,
                   dos.english_gloss, dos.transliteration
            FROM occurrences o
            JOIN clusters c ON c.cluster_id = o.cluster_id
            LEFT JOIN dossiers dos ON dos.cluster_id = c.cluster_id
            WHERE o.passage_id = ? AND c.domain = ? AND {sc_cond}
            """,
            (pid, domain),
        ).fetchall()
        terms = []
        for tr in trows:
            is_open = not bool(tr["english_gloss"] and str(tr["english_gloss"]).strip())
            terms.append(
                {
                    "cluster_id": int(tr["cluster_id"]),
                    "surface_form": tr["surface_form"],
                    "canonical_form": tr["canonical_form"],
                    "romanized": tr["transliteration"] or store._romanize_for_domain(domain, tr["canonical_form"]),
                    "dict_status": tr["dict_status"] or "unchecked",
                    "english_gloss": tr["english_gloss"] or "",
                    "is_open": is_open,
                }
            )
        raw = str(hr["raw_text"] or "").strip()
        if len(raw) > 520:
            raw = raw[:517] + "…"
        hotspots.append(
            {
                "passage_id": pid,
                "seq_idx": int(hr["seq_idx"]),
                "heading": hr["heading"] or "",
                "page_ref": hr["page_ref"] or "",
                "open_cluster_count": int(hr["open_cluster_count"]),
                "raw_text": raw,
                "terms": terms,
            }
        )

    # 3. Cross-linked manuscripts ranked by shared OPEN words first, then total scoped shared words
    crosslinked: list[dict[str, Any]] = []
    for odid, meta in linked_doc_meta.items():
        open_shared = linked_doc_open.get(odid, [])
        crosslinked.append(
            {
                **meta,
                "shared_open_count": len(open_shared),
                "shared_total_count": linked_doc_total.get(odid, 0),
                "shared_open_terms": open_shared[:8],
            }
        )
    crosslinked.sort(key=lambda x: (-x["shared_open_count"], -x["shared_total_count"], x["doc_id"]))

    total_n = len(crows)
    solved_n = verified_n + analyzed_n
    total_passages = int(
        store.conn.execute("SELECT COUNT(*) FROM passages WHERE doc_id = ?", (doc_id,)).fetchone()[0]
    )
    translated_passages = int(
        store.conn.execute(
            "SELECT COUNT(*) FROM passage_translations WHERE domain = ? AND doc_id = ? AND english != ''",
            (domain, doc_id),
        ).fetchone()[0]
    )
    return {
        "document": doc,
        "scope": eff_scope,
        "progress": {
            "total_terms": total_n,
            "verified_terms": verified_n,
            "analyzed_terms": analyzed_n,
            "solved_terms": solved_n,
            "open_terms": max(0, total_n - solved_n),
            "pct_complete": round(100.0 * solved_n / max(1, total_n), 1) if total_n else 100.0,
            "total_passages": total_passages,
            "translated_passages": translated_passages,
        },
        "open_words": open_words[:limit_words],
        "solved_words": solved_words[:limit_words],
        "hotspot_passages": hotspots,
        "crosslinked_manuscripts": crosslinked[:18],
    }


def get_manuscript_reader_page(
    store: RediscoverStore,
    doc_id: str,
    page: int = 1,
    page_size: int = 10,
    only_untranslated: bool = False,
) -> dict[str, Any]:
    """Return a paginated, cross-linked bilingual reader view of a manuscript's passages."""
    doc_row = store.conn.execute(
        "SELECT doc_id, title, author, date_ah, date_ce, region, domain, source_type, token_count, metadata_json "
        "FROM documents WHERE doc_id = ?",
        (doc_id,),
    ).fetchone()
    if not doc_row:
        raise ValueError(f"Manuscript '{doc_id}' not found")
    doc = dict(doc_row)
    meta = json.loads(doc.pop("metadata_json", "{}") or "{}")
    doc["iiif_url"] = str(meta.get("IIIF") or meta.get("iiif_url") or "").strip()
    domain = doc["domain"]

    trans_map = store.get_doc_passage_translations(domain, doc_id)
    all_rows = store.conn.execute(
        "SELECT passage_id, seq_idx, heading, page_ref, raw_text FROM passages WHERE doc_id = ? ORDER BY seq_idx ASC",
        (doc_id,),
    ).fetchall()
    total_passages = len(all_rows)
    translated_count = sum(1 for r in all_rows if int(r["seq_idx"]) in trans_map and trans_map[int(r["seq_idx"])].get("english"))

    filtered = (
        [r for r in all_rows if not (int(r["seq_idx"]) in trans_map and trans_map[int(r["seq_idx"])].get("english"))]
        if only_untranslated
        else all_rows
    )
    total_filtered = len(filtered)
    total_pages = max(1, (total_filtered + page_size - 1) // page_size)
    cur_page = max(1, min(page, total_pages))
    start = (cur_page - 1) * page_size
    slice_rows = filtered[start : start + page_size]

    # Attach rare/unknown cluster terms appearing in each visible passage for clickable inline highlights
    pids = [int(r["passage_id"]) for r in slice_rows]
    terms_by_pid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    if pids:
        ph = ",".join("?" for _ in pids)
        trows = store.conn.execute(
            f"""
            SELECT DISTINCT o.passage_id, c.cluster_id, o.surface_form, c.canonical_form, c.dict_status,
                   dos.english_gloss, dos.transliteration
            FROM occurrences o
            JOIN clusters c ON c.cluster_id = o.cluster_id
            LEFT JOIN dossiers dos ON dos.cluster_id = c.cluster_id
            WHERE o.passage_id IN ({ph}) AND c.near_known_flag = 0
            """,
            pids,
        ).fetchall()
        for tr in trows:
            is_open = not bool(tr["english_gloss"] and str(tr["english_gloss"]).strip())
            terms_by_pid[int(tr["passage_id"])].append(
                {
                    "cluster_id": int(tr["cluster_id"]),
                    "surface_form": tr["surface_form"],
                    "canonical_form": tr["canonical_form"],
                    "romanized": tr["transliteration"] or store._romanize_for_domain(domain, tr["canonical_form"]),
                    "dict_status": tr["dict_status"] or "unchecked",
                    "english_gloss": tr["english_gloss"] or "",
                    "is_open": is_open,
                }
            )

    passages_out: list[dict[str, Any]] = []
    all_xlink_terms: dict[str, Any] = {}
    for r in slice_rows:
        pid = int(r["passage_id"])
        seq = int(r["seq_idx"])
        tr_info = trans_map.get(seq) or {}
        en = str(tr_info.get("english") or "")
        notes = tr_info.get("notes") if isinstance(tr_info.get("notes"), dict) else {}
        en_links: list[dict[str, Any]] = []
        if en:
            try:
                en_links, xterms = store.resolve_english_crosslinks_for_passage(
                    english_text=en, domain=domain, passage_id=pid
                )
                all_xlink_terms.update(xterms)
            except Exception:
                pass
        passages_out.append(
            {
                "passage_id": pid,
                "seq_idx": seq,
                "heading": r["heading"] or "",
                "page_ref": r["page_ref"] or "",
                "raw_text": r["raw_text"] or "",
                "english": en,
                "model_used": tr_info.get("model_used") or "",
                "updated_at": tr_info.get("updated_at") or "",
                "hints_used": notes.get("hints_used") or [],
                "disagreements": notes.get("disagreements") or [],
                "terms": terms_by_pid.get(pid, []),
                "english_links": en_links,
            }
        )

    return {
        "document": doc,
        "page": cur_page,
        "page_size": page_size,
        "total_pages": total_pages,
        "total_passages": total_passages,
        "total_filtered": total_filtered,
        "translated_count": translated_count,
        "only_untranslated": only_untranslated,
        "passages": passages_out,
        "crosslink_terms": all_xlink_terms,
    }


def render_bilingual_manuscript_markdown(store: RediscoverStore, doc_id: str) -> str:
    """Export a clean Markdown bilingual edition (original + saved English translations) of a manuscript."""
    doc_row = store.conn.execute(
        "SELECT doc_id, title, author, date_ah, region, domain, source_type FROM documents WHERE doc_id = ?",
        (doc_id,),
    ).fetchone()
    if not doc_row:
        raise ValueError(f"Manuscript '{doc_id}' not found")
    doc = dict(doc_row)
    domain = doc["domain"]
    trans_map = store.get_doc_passage_translations(domain, doc_id)
    rows = store.conn.execute(
        "SELECT seq_idx, heading, page_ref, raw_text FROM passages WHERE doc_id = ? ORDER BY seq_idx ASC",
        (doc_id,),
    ).fetchall()

    lines = [
        f"# {doc['title']} (`{doc['doc_id']}`)",
        "",
        f"- **Domain:** `{domain}` | **Author:** {doc['author'] or '—'} | **Region:** {doc['region'] or '—'} | **Source:** `{doc['source_type']}`",
        f"- **Translated Passages:** {len(trans_map)} / {len(rows)}",
        "",
    ]
    for r in rows:
        seq = int(r["seq_idx"])
        hdr = f"## Passage #{seq + 1}" + (f" — {r['heading']}" if r["heading"] else "") + (f" (p.{r['page_ref']})" if r["page_ref"] else "")
        lines.append(hdr)
        lines.append("")
        lines.append("> " + str(r["raw_text"] or "").replace("\n", "\n> "))
        lines.append("")
        tr = trans_map.get(seq)
        if tr and tr.get("english"):
            lines.append(f"**English ({tr.get('model_used') or 'Lemonade'}):**")
            lines.append("")
            lines.append(tr["english"])
            dis = (tr.get("notes") or {}).get("disagreements") or []
            if dis:
                lines.append("")
                lines.append("**Contextual Glossary Disagreements:**")
                for dg in dis:
                    lines.append(
                        f"- **{dg.get('term', '')}**: glossary `{dg.get('existing_gloss', '')}` → context suggests `{dg.get('suggested_reading', '')}` — _{dg.get('reason', '')}_"
                    )
        else:
            lines.append("*(Not yet translated)*")
        lines.append("")
    return "\n".join(lines)


def find_cooccurring_unknown_hotspots(
    store: RediscoverStore,
    domain: str = "arabic_premodern",
    max_targets: int = 8,
    scope: str = "not_in_dicts",
) -> dict[str, Any]:
    """Find a tightly knit neighborhood of unsolved unknown words that appear CLOSE TOGETHER
    in the same passages/recipes or 1-hop Ingredient Guild edges."""
    eff_scope = _effective_scope(store, domain, scope)
    sc_cond = _scope_sql(eff_scope, "c")

    # Find passages packing the most distinct OPEN scoped clusters
    p_rows = store.conn.execute(
        f"""
        SELECT o.passage_id, o.doc_id, d.title, d.date_ah, d.region, d.source_type,
               p.raw_text, COUNT(DISTINCT c.cluster_id) AS n_open
        FROM occurrences o
        JOIN passages p ON p.passage_id = o.passage_id
        JOIN documents d ON d.doc_id = o.doc_id
        JOIN clusters c ON c.cluster_id = o.cluster_id
        LEFT JOIN dossiers dos ON dos.cluster_id = c.cluster_id
        WHERE c.domain = ? AND {sc_cond}
          AND (dos.english_gloss IS NULL OR dos.english_gloss = '')
        GROUP BY o.passage_id
        HAVING COUNT(DISTINCT c.cluster_id) >= 2
        ORDER BY n_open DESC, d.date_ce ASC NULLS LAST
        LIMIT 20
        """,
        (domain,),
    ).fetchall()

    picked_cids: list[int] = []
    picked_set: set[int] = set()
    hotspot_passages: list[dict[str, Any]] = []
    rationale_by_cid: dict[int, str] = {}

    # Seed from the densest passage(s), preferring words that connect to one another
    for pr in p_rows:
        pid = int(pr["passage_id"])
        trows = store.conn.execute(
            f"""
            SELECT DISTINCT c.cluster_id, c.canonical_form, c.variant_key, c.doc_count,
                   c.dict_status, o.surface_form
            FROM occurrences o
            JOIN clusters c ON c.cluster_id = o.cluster_id
            LEFT JOIN dossiers dos ON dos.cluster_id = c.cluster_id
            WHERE o.passage_id = ? AND c.domain = ? AND {sc_cond}
              AND (dos.english_gloss IS NULL OR dos.english_gloss = '')
            ORDER BY c.doc_count DESC
            """,
            (pid, domain),
        ).fetchall()
        if not trows:
            continue
        p_cids = [int(t["cluster_id"]) for t in trows]
        # After picking the first seed passage, prefer passages that overlap with already-picked words OR add fresh tight pairs
        if picked_set and not (picked_set & set(p_cids)) and len(picked_cids) >= max(3, max_targets // 2):
            continue
        raw = str(pr["raw_text"] or "").strip()
        if len(raw) > 420:
            raw = raw[:417] + "…"
        hotspot_passages.append(
            {
                "passage_id": pid,
                "doc_id": pr["doc_id"],
                "title": pr["title"] or pr["doc_id"],
                "date_ah": pr["date_ah"],
                "source_type": pr["source_type"] or "openiti",
                "open_count": int(pr["n_open"]),
                "raw_text": raw,
                "terms": [
                    {
                        "cluster_id": int(t["cluster_id"]),
                        "surface_form": t["surface_form"],
                        "romanized": store._romanize_for_domain(domain, t["canonical_form"]),
                    }
                    for t in trows
                ],
            }
        )
        co_names = [store._romanize_for_domain(domain, t["canonical_form"]) for t in trows]
        for t in trows:
            cid = int(t["cluster_id"])
            if cid not in picked_set and len(picked_cids) < max_targets:
                picked_set.add(cid)
                picked_cids.append(cid)
                others = [nm for nm in co_names if nm != store._romanize_for_domain(domain, t["canonical_form"])][:3]
                rationale_by_cid[cid] = (
                    f"Co-occurs directly in {pr['doc_id']} with unsolved {', '.join(others)} "
                    f"({t['doc_count']} docs total, {t['dict_status']})."
                )
        if len(picked_cids) >= max_targets:
            break

    # If still under max_targets, expand via 1-hop Ingredient Guild edges to other OPEN scoped clusters!
    if picked_cids and len(picked_cids) < max_targets:
        ph = ",".join("?" for _ in picked_cids)
        erows = store.conn.execute(
            f"""
            SELECT
                CASE WHEN ce.src_cluster_id IN ({ph}) THEN ce.dst_cluster_id ELSE ce.src_cluster_id END AS nb_id,
                ce.co_doc_count, ce.weight,
                c.canonical_form, c.doc_count, c.dict_status
            FROM cluster_edges ce
            JOIN clusters c
              ON c.cluster_id = CASE WHEN ce.src_cluster_id IN ({ph}) THEN ce.dst_cluster_id ELSE ce.src_cluster_id END
            LEFT JOIN dossiers dos ON dos.cluster_id = c.cluster_id
            WHERE ce.domain = ?
              AND (ce.src_cluster_id IN ({ph}) OR ce.dst_cluster_id IN ({ph}))
              AND {sc_cond}
              AND (dos.english_gloss IS NULL OR dos.english_gloss = '')
            ORDER BY ce.weight DESC
            LIMIT 30
            """,
            [*picked_cids, *picked_cids, domain, *picked_cids, *picked_cids],
        ).fetchall()
        for er in erows:
            nb = int(er["nb_id"])
            if nb not in picked_set and len(picked_cids) < max_targets:
                picked_set.add(nb)
                picked_cids.append(nb)
                rationale_by_cid[nb] = (
                    f"1-hop Ingredient Guild neighbor of this hotspot cluster "
                    f"(co-occurs across {er['co_doc_count']} docs; {er['dict_status']})."
                )

    return {
        "domain": domain,
        "scope": eff_scope,
        "cluster_ids": picked_cids,
        "rationales": rationale_by_cid,
        "hotspot_passages": hotspot_passages[:6],
    }
