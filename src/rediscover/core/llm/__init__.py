"""Phase 3 LLM routing (LemonadeSDK local + Gemini escalation), embeddings, and English dossiers."""

from rediscover.core.llm.client import DEFAULT_LEMONADE_URL, LLMRouter
from rediscover.core.llm.dossier import (
    analyze_cluster,
    analyze_clusters_batch,
    score_cluster_coherence,
    translate_passage,
)

__all__ = [
    "DEFAULT_LEMONADE_URL",
    "LLMRouter",
    "analyze_cluster",
    "analyze_clusters_batch",
    "score_cluster_coherence",
    "translate_passage",
]
