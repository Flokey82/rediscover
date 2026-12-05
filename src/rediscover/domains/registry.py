"""Central DomainPack registry keeping core/, ui/, and cli.py 100% domain-agnostic."""

from __future__ import annotations

from typing import Any

from rediscover.domains.arabic_premodern.pack import ArabicPremodernPack
from rediscover.domains.base import DomainPack
from rediscover.domains.custom_collection.config import load_collection_config
from rediscover.domains.custom_collection.pack import CustomCollectionPack
from rediscover.domains.greek_ancient.pack import GreekAncientPack
from rediscover.domains.historical_technical.pack import HistoricalTechnicalPack
from rediscover.domains.latin_medieval.pack import LatinMedievalPack
from rediscover.domains.sanskrit_ayurveda.pack import SanskritAyurvedaPack

DOMAIN_REGISTRY: dict[str, type] = {
    "arabic_premodern": ArabicPremodernPack,
    "custom_collection": CustomCollectionPack,
    "greek_ancient": GreekAncientPack,
    "historical_technical": HistoricalTechnicalPack,
    "latin_medieval": LatinMedievalPack,
    "sanskrit_ayurveda": SanskritAyurvedaPack,
}


def list_domains() -> list[str]:
    return sorted(DOMAIN_REGISTRY.keys())


def get_domain_pack(name: str, **kwargs: Any) -> DomainPack:
    cls = DOMAIN_REGISTRY.get(name)
    if cls is not None:
        return cls(**kwargs)
    if name.startswith("custom_"):
        cfg = load_collection_config(name)
        if cfg is not None:
            return CustomCollectionPack(
                domain=cfg.domain,
                language_profile=cfg.language_profile,
                source_type=cfg.source_type,
                default_genre=cfg.default_discipline,
                min_key_len=cfg.min_key_len,
                extra_stopwords=cfg.extra_stopwords,
            )
        return CustomCollectionPack(domain=name, **kwargs)
    raise ValueError(f"Unknown domain pack '{name}'. Available: {', '.join(list_domains())} (or any 'custom_*' collection)")
