"""Weighted bipartite projections (Text<->Text, Cluster<->Cluster) and Leiden community detection."""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations
from typing import Any

import igraph as ig
import leidenalg

from rediscover.core.store import RediscoverStore


def _run_leiden(
    node_ids: list[Any],
    edges: list[tuple[Any, Any, float]],
    resolution: float = 1.0,
) -> dict[Any, int]:
    """Run Leiden community detection (RBConfigurationVertexPartition) on a weighted graph."""
    if not node_ids:
        return {}
    if not edges:
        return {nid: idx for idx, nid in enumerate(node_ids)}

    idx_map = {nid: i for i, nid in enumerate(node_ids)}
    ig_edges = []
    weights = []
    for u, v, w in edges:
        if u in idx_map and v in idx_map and u != v and w > 0:
            ig_edges.append((idx_map[u], idx_map[v]))
            weights.append(float(w))

    g = ig.Graph(n=len(node_ids), edges=ig_edges, directed=False)
    if not ig_edges:
        return {nid: idx for idx, nid in enumerate(node_ids)}

    partition = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights=weights,
        resolution_parameter=resolution,
        seed=42,
    )
    return {node_ids[v_idx]: int(comm_id) for v_idx, comm_id in enumerate(partition.membership)}


def build_networks(
    store: RediscoverStore,
    domain: str = "arabic_premodern",
    min_shared_clusters: int = 2,
    min_co_docs: int = 2,
    max_clusters_per_passage: int = 40,
    max_doc_df_ratio: float = 0.45,
    max_edges_per_cluster: int = 40,
    doc_resolution: float = 1.05,
    guild_resolution: float = 1.1,
) -> dict[str, Any]:
    """Build weighted Text<->Text and Cluster<->Cluster networks + Leiden communities."""
    conn = store.conn

    # 1. Load clean clusters and document IDs
    doc_ids = [
        r["doc_id"]
        for r in conn.execute(
            "SELECT doc_id FROM documents WHERE domain = ? ORDER BY doc_id", (domain,)
        ).fetchall()
    ]
    clean_clusters = {
        int(r["cluster_id"]): {
            "canonical_form": r["canonical_form"],
            "variant_key": r["variant_key"],
            "idf_score": float(r["idf_score"]),
            "doc_count": int(r["doc_count"]),
            "attestation_kind": r["attestation_kind"],
        }
        for r in conn.execute(
            """
            SELECT cluster_id, canonical_form, variant_key, idf_score, doc_count, attestation_kind
            FROM clusters
            WHERE domain = ? AND near_known_flag = 0
            """,
            (domain,),
        ).fetchall()
    }

    # 2. Text <-> Text projection weighted by shared rare-cluster IDF
    cluster_to_docs: dict[int, list[str]] = defaultdict(list)
    for r in conn.execute(
        """
        SELECT DISTINCT o.cluster_id, o.doc_id
        FROM occurrences o
        JOIN clusters c ON c.cluster_id = o.cluster_id
        WHERE c.domain = ? AND c.near_known_flag = 0
        ORDER BY o.cluster_id, o.doc_id
        """,
        (domain,),
    ).fetchall():
        cluster_to_docs[int(r["cluster_id"])].append(r["doc_id"])

    pair_weight: dict[tuple[str, str], float] = defaultdict(float)
    pair_shared: dict[tuple[str, str], int] = defaultdict(int)
    pair_indep: dict[tuple[str, str], int] = defaultdict(int)
    pair_reuse: dict[tuple[str, str], int] = defaultdict(int)
    pair_terms: dict[tuple[str, str], list[tuple[float, str]]] = defaultdict(list)

    max_docs_for_projection = max(25, int(len(doc_ids) * max_doc_df_ratio)) if len(doc_ids) >= 30 else len(doc_ids)
    for cid, dlist in cluster_to_docs.items():
        meta = clean_clusters.get(cid)
        if not meta or len(dlist) < 2:
            continue
        # Guard against O(D^2) blowup from ubiquitous terms appearing in >45% of a large corpus
        if len(dlist) > max_docs_for_projection:
            continue
        idf = meta["idf_score"]
        term = meta["canonical_form"]
        kind = meta["attestation_kind"]
        # Down-weight ultra-common corpus-wide terms gently using squared IDF boost for rare links
        edge_contrib = idf * idf
        for a, b in combinations(sorted(dlist), 2):
            key = (a, b)
            pair_weight[key] += edge_contrib
            pair_shared[key] += 1
            if kind == "verbatim_reuse":
                pair_reuse[key] += 1
            else:
                pair_indep[key] += 1
            pair_terms[key].append((idf, term))

    doc_edges: list[dict[str, Any]] = []
    doc_leiden_edges: list[tuple[str, str, float]] = []
    for (a, b), count in pair_shared.items():
        if count < min_shared_clusters:
            continue
        w = round(pair_weight[(a, b)], 3)
        indep = pair_indep[(a, b)]
        reuse = pair_reuse[(a, b)]
        if reuse > 0 and reuse >= indep:
            etype = "verbatim_reuse"
        elif reuse > 0 and reuse / count >= 0.15:
            etype = "mixed"
        else:
            etype = "independent"

        top_terms = [t for _, t in sorted(pair_terms[(a, b)], key=lambda x: -x[0])[:10]]
        doc_edges.append(
            {
                "src_doc_id": a,
                "dst_doc_id": b,
                "weight": w,
                "shared_cluster_count": count,
                "independent_shared": indep,
                "reuse_shared": reuse,
                "edge_type": etype,
                "top_terms": top_terms,
            }
        )
        doc_leiden_edges.append((a, b, w))

    doc_communities = _run_leiden(doc_ids, doc_leiden_edges, resolution=doc_resolution)

    # 3. Cluster <-> Cluster co-occurrence projection ("Ingredient Guilds")
    passage_clusters: dict[int, tuple[str, list[int]]] = {}
    raw_pc: dict[int, set[int]] = defaultdict(set)
    passage_doc: dict[int, str] = {}
    for r in conn.execute(
        """
        SELECT DISTINCT o.passage_id, o.doc_id, o.cluster_id
        FROM occurrences o
        JOIN clusters c ON c.cluster_id = o.cluster_id
        WHERE c.domain = ? AND c.near_known_flag = 0
        """,
        (domain,),
    ).fetchall():
        pid = int(r["passage_id"])
        passage_doc[pid] = r["doc_id"]
        raw_pc[pid].add(int(r["cluster_id"]))

    co_passages: dict[tuple[int, int], int] = defaultdict(int)
    co_docs: dict[tuple[int, int], set[str]] = defaultdict(set)
    cluster_passage_freq: dict[int, int] = defaultdict(int)
    total_active_passages = 0

    for pid, cset in raw_pc.items():
        if len(cset) < 2:
            continue
        total_active_passages += 1
        did = passage_doc[pid]
        clist = sorted(cset)
        # Skip huge glossary index passages that list 100 drugs in one block
        if len(clist) > max_clusters_per_passage:
            # Keep the rarest clusters in the passage
            clist = sorted(clist, key=lambda c: -clean_clusters[c]["idf_score"])[:max_clusters_per_passage]
            clist.sort()
        for c in clist:
            cluster_passage_freq[c] += 1
        for c1, c2 in combinations(clist, 2):
            key = (c1, c2)
            co_passages[key] += 1
            co_docs[key].add(did)

    cluster_edges: list[dict[str, Any]] = []
    guild_leiden_edges: list[tuple[int, int, float]] = []
    active_cids: set[int] = set()

    for (c1, c2), docs in co_docs.items():
        n_co_docs = len(docs)
        if n_co_docs < min_co_docs:
            continue
        n_co_pass = co_passages[(c1, c2)]
        # Positive PMI * log(1 + co_docs) rewards genuine substance pairings over ubiquitous terms
        p_xy = n_co_pass / max(1, total_active_passages)
        p_x = cluster_passage_freq[c1] / max(1, total_active_passages)
        p_y = cluster_passage_freq[c2] / max(1, total_active_passages)
        pmi = max(0.0, math.log2(p_xy / max(1e-12, p_x * p_y)))
        weight = round((pmi + 0.5) * math.log1p(n_co_docs) * math.log1p(n_co_pass), 3)
        if weight <= 0:
            continue
        cluster_edges.append(
            {
                "src_cluster_id": c1,
                "dst_cluster_id": c2,
                "weight": weight,
                "co_passage_count": n_co_pass,
                "co_doc_count": n_co_docs,
            }
        )
        guild_leiden_edges.append((c1, c2, weight))
        active_cids.add(c1)
        active_cids.add(c2)

    # Prune dense guild graphs to top-K strongest neighbors per cluster (prevents quadratic DB bloat!)
    if max_edges_per_cluster > 0 and len(cluster_edges) > 25000:
        cluster_edges.sort(key=lambda e: -e["weight"])
        deg: dict[int, int] = defaultdict(int)
        pruned_edges: list[dict[str, Any]] = []
        pruned_leiden: list[tuple[int, int, float]] = []
        pruned_cids: set[int] = set()
        for e in cluster_edges:
            u, v = e["src_cluster_id"], e["dst_cluster_id"]
            if deg[u] < max_edges_per_cluster or deg[v] < max_edges_per_cluster:
                deg[u] += 1
                deg[v] += 1
                pruned_edges.append(e)
                pruned_leiden.append((u, v, e["weight"]))
                pruned_cids.add(u)
                pruned_cids.add(v)
        cluster_edges = pruned_edges
        guild_leiden_edges = pruned_leiden
        active_cids = pruned_cids

    cluster_communities = _run_leiden(
        sorted(active_cids), guild_leiden_edges, resolution=guild_resolution
    )

    store.save_network(
        domain=domain,
        doc_edges=doc_edges,
        cluster_edges=cluster_edges,
        doc_communities=doc_communities,
        cluster_communities=cluster_communities,
    )

    return {
        "doc_nodes": len(doc_ids),
        "doc_edges": len(doc_edges),
        "doc_communities": len(set(doc_communities.values())),
        "guild_nodes": len(active_cids),
        "guild_edges": len(cluster_edges),
        "guild_communities": len(set(cluster_communities.values())),
    }
