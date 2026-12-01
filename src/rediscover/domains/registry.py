"""Central DomainPack registry keeping core/, ui/, and cli.py 100% domain-agnostic."""

from __future__ import annotations

from typing import Any

from rediscover.domains.arabic_premodern.pack import ArabicPremodernPack
from rediscover.domains.base import DomainPack
from rediscover.domains.greek_ancient.pack import GreekAncientPack
from rediscover.domains.historical_technical.pack import HistoricalTechnicalPack
from rediscover.domains.latin_medieval.pack import LatinMedievalPack
from rediscover.domains.sanskrit_ayurveda.pack import SanskritAyurvedaPack

DOMAIN_REGISTRY: dict[str, type] = {
    "arabic_premodern": ArabicPremodernPack,
    "greek_ancient": GreekAncientPack,
    "historical_technical": HistoricalTechnicalPack,
    "latin_medieval": LatinMedievalPack,
    "sanskrit_ayurveda": SanskritAyurvedaPack,
}


def list_domains() -> list[str]:
    return sorted(DOMAIN_REGISTRY.keys())


def get_domain_pack(name: str, **kwargs: Any) -> DomainPack:
    cls = DOMAIN_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"Unknown domain pack '{name}'. Available: {', '.join(list_domains())}")
    return cls(**kwargs)
