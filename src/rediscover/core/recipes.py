"""Recipe/Preparation Diffing, Distributional Synonym/Substitute Discovery, and Cross-Dataset Bridges."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

from rediscover.core.llm.client import LLMRouter
from rediscover.core.store import RediscoverStore

# Classical Arabic explicit synonymy, multilingual gloss, and drug-substitution (badal) markers
SYNONYM_CUE_RE = re.compile(
    r"(?:ويسمى|تسمى|يسمونه|تسميه|ويقال\s+له|يقال\s+لها|وهو\s+بلسان|بلسان\s+الأندلس|"
    r"بالأندلسية|بالبربرية|بالفارسية|باليونانية|بالرومية|بالسريانية|بالهندية|بالعجمية|"
    r"بدله|بدلها|عوضا\s+من|عوضا\s+عن|يقوم\s+مقامه|يقوم\s+مقامها|مرادفا)"
)

RECIPE_DIFF_SYSTEM_PROMPT = """You are a historian of premodern science, pharmacology, cookery, alchemy, and craft technology assisting a researcher.

You are given multiple passages from different historical manuscripts (potentially spanning medicine, cooking, alchemy, pigments/dyes, metallurgy, or trade manuals) that all mention the same substance, formula, dish, or technique.
Compare how the recipe, preparation, or technical usage differs across manuscripts and disciplines, and return ONLY a valid JSON object:
{
  "preparation_summary": "1-2 sentence plain-English overview of what this substance, formula, or process is and what it achieves.",
  "core_shared_ingredients": ["list of English ingredient/material names shared across multiple versions"],
  "key_differences": [
    {"manuscript": "doc_id (date)", "distinctive_elements": "What materials, proportions, apparatus, or steps are unique or modified in this version"}
  ],
  "substitutions_and_synonyms": [
    "Any observed material substitutions, regional names, cross-discipline uses, or multilingual synonyms"
  ]
}"""


def extract_recipe_diff(
    store: RediscoverStore,
    cluster_id: int,
    max_versions: int = 8,
) -> dict[str, Any]:
    """Isolate multi-ingredient formulations for a cluster and diff ingredients across manuscripts."""
    detail = store.cluster_detail(cluster_id)
    if not detail:
        raise ValueError(f"Cluster {cluster_id} not found")
    domain = detail["domain"]

    # Fetch up to 35 occurrences with their passage_ids across distinct docs
    rows = store.conn.execute(
        """
        SELECT
            o.occ_id, o.doc_id, o.passage_id, o.surface_form,
            o.context_before, o.context_after,
            d.title, d.author, d.date_ah, d.region, d.source_type
        FROM occurrences o
        JOIN documents d ON d.doc_id = o.doc_id
        WHERE o.cluster_id = ?
        ORDER BY d.date_ah ASC NULLS LAST, o.doc_id, o.occ_id
        LIMIT 120
        """,
        (cluster_id,),
    ).fetchall()

    passage_ids = sorted({int(r["passage_id"]) for r in rows})
    terms_map, by_passage = store.get_passage_crosslinks(
        passage_ids=passage_ids,
        domain=domain,
        exclude_cluster_id=cluster_id,
    )

    # For each manuscript, pick the occurrence passage with the richest ingredient co-occurrence
    best_per_doc: dict[str, dict[str, Any]] = {}
    for r in rows:
        did = r["doc_id"]
        pid = int(r["passage_id"])
        co_cids = sorted({int(e["cluster_id"]) for e in by_passage.get(pid, [])})
        prev = best_per_doc.get(did)
        if prev is None or len(co_cids) > len(prev["co_cids"]):
            best_per_doc[did] = {
                "occ_id": int(r["occ_id"]),
                "doc_id": did,
                "date_ah": r["date_ah"],
                "region": r["region"] or "",
                "source_type": r["source_type"] or "openiti",
                "surface_form": r["surface_form"],
                "snippet": f"{r['context_before']} 【{r['surface_form']}】 {r['context_after']}",
                "co_cids": co_cids,
            }

    # Prefer versions with at least 2 co-occurring rare ingredients; sort chronologically
    versions = sorted(
        best_per_doc.values(),
        key=lambda v: (len(v["co_cids"]) < 2, v["date_ah"] or 9999, -len(v["co_cids"])),
    )[:max_versions]

    # Count how many compared manuscript versions each co-occurring ingredient appears in
    ing_doc_counts: Counter[int] = Counter()
    for v in versions:
        for cid in v["co_cids"]:
            ing_doc_counts[cid] += 1

    core_threshold = 2 if len(versions) >= 2 else 1
    core_cids = [cid for cid, cnt in ing_doc_counts.most_common(25) if cnt >= core_threshold]
    core_set = set(core_cids)

    def _fmt_term(cid: int) -> dict[str, Any]:
        t = terms_map.get(cid, {})
        return {
            "cluster_id": cid,
            "canonical_form": t.get("canonical_form", ""),
            "romanized": t.get("romanized", ""),
            "english_gloss": t.get("english_gloss", ""),
            "category": t.get("category", ""),
            "shared_in_versions": ing_doc_counts[cid],
        }

    formatted_versions = []
    for v in versions:
        shared_here = [_fmt_term(cid) for cid in v["co_cids"] if cid in core_set]
        unique_here = [_fmt_term(cid) for cid in v["co_cids"] if cid not in core_set][:12]
        formatted_versions.append(
            {
                "doc_id": v["doc_id"],
                "date_ah": v["date_ah"],
                "region": v["region"],
                "source_type": v["source_type"],
                "surface_form": v["surface_form"],
                "snippet": v["snippet"],
                "shared_ingredients": shared_here,
                "unique_ingredients": unique_here,
            }
        )

    return {
        "cluster_id": cluster_id,
        "canonical_form": detail["canonical_form"],
        "romanized": detail["romanized"],
        "english_gloss": (detail.get("dossier") or {}).get("english_gloss", ""),
        "versions_compared": len(formatted_versions),
        "core_ingredients": [_fmt_term(cid) for cid in core_cids],
        "versions": formatted_versions,
    }


def compare_recipes_with_llm(
    store: RediscoverStore,
    router: LLMRouter,
    cluster_id: int,
    model: str | None = None,
) -> dict[str, Any]:
    """Use Lemonade LLM to produce a plain-English comparative diff of formulations across manuscripts."""
    diff = extract_recipe_diff(store, cluster_id, max_versions=4)
    if diff["versions_compared"] < 2:
        return {**diff, "llm_comparison": None}

    blocks = []
    for v in diff["versions"]:
        date_s = f"{v['date_ah']} AH" if v["date_ah"] else "undated"
        reg_s = v["region"] or "unknown region"
        blocks.append(
            f"- {v['doc_id']} ({date_s}, {reg_s}, source={v['source_type']}):\n  {v['snippet']}"
        )

    user_prompt = (
        f"Target term/remedy: {diff['romanized']} ({diff['canonical_form']})\n"
        f"Known gloss (if any): {diff['english_gloss'] or 'unknown'}\n\n"
        f"Compare the recipe/preparation across these {len(blocks)} manuscripts:\n"
        + "\n".join(blocks)
    )
    parsed, model_used = router.chat_json(
        system_prompt=RECIPE_DIFF_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        model=model,
        role="dossier",
    )
    return {
        **diff,
        "llm_comparison": {**parsed, "model_used": model_used},
    }


def discover_synonyms_and_substitutes(
    store: RediscoverStore,
    cluster_id: int,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Find candidate regional synonyms and pharmacological substitutes for a cluster.

    Combines:
      1. 2nd-order Ingredient-Guild distributional cosine similarity (terms appearing in the same
         recipe neighborhoods, especially when they do NOT directly co-occur in the same passage),
      2. Explicit classical Arabic synonymy / drug-substitution cues (ويسمى, وهو بلسان, بدله, etc.).
    """
    row = store.conn.execute(
        "SELECT domain, canonical_form FROM clusters WHERE cluster_id = ?", (cluster_id,)
    ).fetchone()
    if not row:
        return []
    domain = row["domain"]

    # 1. Load target cluster's 1st-order neighborhood from cluster_edges
    neighbors_a: dict[int, float] = {}
    for r in store.conn.execute(
        """
        SELECT
            CASE WHEN src_cluster_id = ? THEN dst_cluster_id ELSE src_cluster_id END AS nb,
            weight
        FROM cluster_edges
        WHERE domain = ? AND (src_cluster_id = ? OR dst_cluster_id = ?)
        """,
        (cluster_id, domain, cluster_id, cluster_id),
    ).fetchall():
        neighbors_a[int(r["nb"])] = float(r["weight"])

    norm_a = math.sqrt(sum(w * w for w in neighbors_a.values())) or 1.0

    # 2. Scan explicit synonym/substitute context windows for this cluster
    explicit_hits: Counter[int] = Counter()
    occ_rows = store.conn.execute(
        """
        SELECT passage_id, context_before, context_after
        FROM occurrences
        WHERE cluster_id = ?
        LIMIT 80
        """,
        (cluster_id,),
    ).fetchall()
    cue_pids = [
        int(r["passage_id"])
        for r in occ_rows
        if SYNONYM_CUE_RE.search(f"{r['context_before']} {r['context_after']}")
    ]
    if cue_pids:
        _, by_p = store.get_passage_crosslinks(
            list(set(cue_pids)), domain=domain, exclude_cluster_id=cluster_id
        )
        for pid in cue_pids:
            for ent in by_p.get(pid, []):
                explicit_hits[int(ent["cluster_id"])] += 1

    # 3. Gather 2nd-order candidates (other clusters sharing >= 2 guild neighbors with target)
    scores: dict[int, dict[str, Any]] = {}
    if neighbors_a:
        nb_ids = list(neighbors_a.keys())[:60]
        placeholders = ",".join("?" for _ in nb_ids)
        cand_edges: dict[int, dict[int, float]] = defaultdict(dict)
        for r in store.conn.execute(
            f"""
            SELECT src_cluster_id, dst_cluster_id, weight
            FROM cluster_edges
            WHERE domain = ?
              AND (src_cluster_id IN ({placeholders}) OR dst_cluster_id IN ({placeholders}))
            """,
            [domain, *nb_ids, *nb_ids],
        ).fetchall():
            u, v, w = int(r["src_cluster_id"]), int(r["dst_cluster_id"]), float(r["weight"])
            if u in neighbors_a and v != cluster_id:
                cand_edges[v][u] = w
            if v in neighbors_a and u != cluster_id:
                cand_edges[u][v] = w

        # Compute cosine similarity against A's ingredient profile
        for cand_id, shared_map in cand_edges.items():
            if len(shared_map) < 2 and cand_id not in explicit_hits:
                continue
            dot = sum(neighbors_a[nb] * w for nb, w in shared_map.items())
            norm_b = math.sqrt(sum(w * w for w in shared_map.values())) or 1.0
            # Penalize candidates with tiny shared count slightly
            cos = dot / (norm_a * norm_b)
            # Bonus if they share a rich ingredient neighborhood WITHOUT frequently co-occurring directly
            direct_w = neighbors_a.get(cand_id, 0.0)
            distributional_role = "distributional_synonym" if direct_w == 0.0 else "related_or_substitute"
            if cand_id in explicit_hits:
                distributional_role = "explicit_synonym_or_substitute"
            combined = round(cos * math.log1p(len(shared_map)) + explicit_hits.get(cand_id, 0) * 0.45, 4)
            scores[cand_id] = {
                "cluster_id": cand_id,
                "score": combined,
                "profile_similarity": round(cos, 3),
                "shared_neighbors": len(shared_map),
                "direct_co_occ": direct_w > 0.0,
                "explicit_cue_hits": explicit_hits.get(cand_id, 0),
                "relation_type": distributional_role,
            }

    # Include any explicit synonym hits even if they had sparse guild edges
    for cand_id, hits in explicit_hits.items():
        if cand_id not in scores:
            scores[cand_id] = {
                "cluster_id": cand_id,
                "score": round(hits * 0.45, 4),
                "profile_similarity": 0.0,
                "shared_neighbors": 0,
                "direct_co_occ": cand_id in neighbors_a,
                "explicit_cue_hits": hits,
                "relation_type": "explicit_synonym_or_substitute",
            }

    ranked = sorted(scores.values(), key=lambda x: -x["score"])[:limit]
    if not ranked:
        return []

    cids = [x["cluster_id"] for x in ranked]
    ph = ",".join("?" for _ in cids)
    meta_rows = store.conn.execute(
        f"""
        SELECT
            c.cluster_id, c.canonical_form, c.variant_key, c.doc_count,
            d.english_gloss, d.transliteration, d.category, d.summary
        FROM clusters c
        LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
        WHERE c.cluster_id IN ({ph})
        """,
        cids,
    ).fetchall()
    meta_map = {int(r["cluster_id"]): dict(r) for r in meta_rows}

    out: list[dict[str, Any]] = []
    for item in ranked:
        m = meta_map.get(item["cluster_id"])
        if not m:
            continue
        rom = m.get("transliteration") or store._romanize_for_domain(domain, m["canonical_form"])
        out.append(
            {
                **item,
                "canonical_form": m["canonical_form"],
                "variant_key": m["variant_key"],
                "romanized": rom,
                "doc_count": int(m["doc_count"]),
                "english_gloss": m.get("english_gloss") or "",
                "category": m.get("category") or "",
                "summary": m.get("summary") or "",
            }
        )
    return out


def get_cross_dataset_bridges(
    store: RediscoverStore,
    domain: str = "arabic_premodern",
    limit: int = 60,
) -> dict[str, Any]:
    """Identify rare clusters & document counts bridging distinct datasets (e.g., OpenITI <-> Genizah <-> OCR)."""
    sources = [
        dict(r)
        for r in store.conn.execute(
            """
            SELECT source_type, COUNT(*) AS documents, COALESCE(SUM(token_count), 0) AS tokens
            FROM documents
            WHERE domain = ?
            GROUP BY source_type
            ORDER BY documents DESC
            """,
            (domain,),
        ).fetchall()
    ]

    bridge_rows = store.conn.execute(
        """
        SELECT
            c.cluster_id, c.canonical_form, c.variant_key, c.doc_count, c.total_occurrences,
            c.attestation_kind, d.english_gloss, d.transliteration, d.category, d.is_mystery,
            GROUP_CONCAT(DISTINCT doc.source_type) AS source_types,
            COUNT(DISTINCT doc.source_type) AS n_sources
        FROM clusters c
        JOIN occurrences o ON o.cluster_id = c.cluster_id
        JOIN documents doc ON doc.doc_id = o.doc_id
        LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
        WHERE c.domain = ? AND c.near_known_flag = 0
        GROUP BY c.cluster_id
        HAVING COUNT(DISTINCT doc.source_type) >= 2
        ORDER BY n_sources DESC, c.doc_count DESC, c.total_occurrences DESC
        LIMIT ?
        """,
        (domain, limit),
    ).fetchall()

    bridges = []
    for r in bridge_rows:
        item = dict(r)
        item["source_types"] = sorted((item["source_types"] or "").split(","))
        item["romanized"] = item.get("transliteration") or store._romanize_for_domain(
            domain, item["canonical_form"]
        )
        bridges.append(item)

    return {
        "domain": domain,
        "datasets": sources,
        "bridge_count": len(bridges),
        "bridges": bridges,
    }
