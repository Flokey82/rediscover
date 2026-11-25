"""Context-window overlap analysis to distinguish verbatim reuse from independent attestation."""

from __future__ import annotations

from collections import defaultdict


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    union = len(a | b)
    return inter / union


def classify_cluster_attestation(
    doc_context_sets: list[tuple[str, set[str]]],
    reuse_threshold: float = 0.42,
    independent_threshold: float = 0.22,
    max_samples_per_doc: int = 5,
) -> tuple[float, float, str]:
    """Compare context windows across distinct documents for a variant cluster.

    Returns (max_cross_doc_sim, mean_best_pair_sim, attestation_kind):
      - 'verbatim_reuse': all cross-document pairs show high local word overlap (copied passage)
      - 'independent': at least one cross-document pair has low overlap (independent usage!)
      - 'mixed': intermediate overlap (e.g., paraphrase or formulaic recipe structure)
    """
    by_doc: dict[str, list[set[str]]] = defaultdict(list)
    for doc_id, tok_set in doc_context_sets:
        if len(by_doc[doc_id]) < max_samples_per_doc:
            by_doc[doc_id].append(tok_set)

    doc_ids = list(by_doc.keys())
    if len(doc_ids) < 2:
        return 0.0, 0.0, "independent"

    pair_max_sims: list[float] = []
    # Cap pairwise comparisons for very frequent clusters
    doc_ids = doc_ids[:25]
    for i in range(len(doc_ids)):
        for j in range(i + 1, len(doc_ids)):
            best_sim = 0.0
            for s1 in by_doc[doc_ids[i]]:
                for s2 in by_doc[doc_ids[j]]:
                    sim = jaccard_similarity(s1, s2)
                    if sim > best_sim:
                        best_sim = sim
            pair_max_sims.append(best_sim)

    if not pair_max_sims:
        return 0.0, 0.0, "independent"

    max_sim = max(pair_max_sims)
    min_sim = min(pair_max_sims)
    mean_sim = sum(pair_max_sims) / len(pair_max_sims)

    if min_sim >= reuse_threshold:
        kind = "verbatim_reuse"
    elif min_sim < independent_threshold:
        kind = "independent"
    else:
        kind = "mixed"

    return round(max_sim, 4), round(mean_sim, 4), kind
