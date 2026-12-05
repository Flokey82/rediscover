"""Configuration model and persistence for user-supplied Custom Source Collections."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LANGUAGE_PROFILES: tuple[str, ...] = (
    "multilingual_unicode",
    "english_historical",
    "latin",
    "greek",
    "arabic",
    "sanskrit",
)


def sanitize_domain_slug(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", (raw or "").strip().lower()).strip("_")
    if not slug:
        return "custom_collection"
    if not slug.startswith("custom_"):
        slug = f"custom_{slug}"
    return slug[:48]


@dataclass
class CollectionConfig:
    domain: str = "custom_collection"
    title: str = "Custom Source Collection"
    description: str = ""
    language_profile: str = "multilingual_unicode"
    default_lens: str = "general_research"
    default_discipline: str = ""
    min_docs: int = 2
    min_key_len: int = 4
    source_type: str = "custom"
    reference_vocabs: list[str] = field(default_factory=list)
    extra_stopwords: list[str] = field(default_factory=list)
    documents: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.domain = sanitize_domain_slug(self.domain)
        lp = (self.language_profile or "multilingual_unicode").strip().lower()
        if lp not in LANGUAGE_PROFILES:
            lp = "multilingual_unicode"
        self.language_profile = lp
        self.min_docs = max(1, int(self.min_docs or 2))
        self.min_key_len = max(3, int(self.min_key_len or 4))

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "title": self.title,
            "description": self.description,
            "language_profile": self.language_profile,
            "default_lens": self.default_lens,
            "default_discipline": self.default_discipline,
            "min_docs": self.min_docs,
            "min_key_len": self.min_key_len,
            "source_type": self.source_type,
            "reference_vocabs": list(self.reference_vocabs),
            "extra_stopwords": list(self.extra_stopwords),
            "documents": dict(self.documents),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CollectionConfig:
        return cls(
            domain=str(data.get("domain") or "custom_collection"),
            title=str(data.get("title") or data.get("domain") or "Custom Source Collection"),
            description=str(data.get("description") or ""),
            language_profile=str(data.get("language_profile") or "multilingual_unicode"),
            default_lens=str(data.get("default_lens") or "general_research"),
            default_discipline=str(data.get("default_discipline") or ""),
            min_docs=int(data.get("min_docs", 2)),
            min_key_len=int(data.get("min_key_len", 4)),
            source_type=str(data.get("source_type") or "custom"),
            reference_vocabs=[str(x) for x in (data.get("reference_vocabs") or [])],
            extra_stopwords=[str(x) for x in (data.get("extra_stopwords") or [])],
            documents=dict(data.get("documents") or {}),
        )


def load_collection_config(
    source_dir_or_domain: Path | str,
    data_root: Path = Path("data"),
) -> CollectionConfig | None:
    """Load `collection.yaml` or `collection.json` from a folder or from `data/collections/<domain>/`."""
    candidates: list[Path] = []
    if isinstance(source_dir_or_domain, Path):
        if source_dir_or_domain.is_file():
            candidates.append(source_dir_or_domain)
        else:
            candidates.extend(
                [
                    source_dir_or_domain / "collection.yaml",
                    source_dir_or_domain / "collection.yml",
                    source_dir_or_domain / "collection.json",
                ]
            )
    else:
        slug = sanitize_domain_slug(source_dir_or_domain)
        col_dir = data_root / "collections" / slug
        candidates.extend(
            [
                col_dir / "collection.yaml",
                col_dir / "collection.yml",
                col_dir / "collection.json",
            ]
        )

    for p in candidates:
        if p.exists() and p.is_file():
            raw = (
                json.loads(p.read_text(encoding="utf-8"))
                if p.suffix.lower() == ".json"
                else yaml.safe_load(p.read_text(encoding="utf-8"))
            )
            if isinstance(raw, dict):
                return CollectionConfig.from_dict(raw)
    return None


def save_collection_config(config: CollectionConfig, data_root: Path = Path("data")) -> Path:
    """Persist a custom collection's configuration under `data/collections/<domain>/collection.yaml`."""
    out_dir = data_root / "collections" / config.domain
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "collection.yaml"
    out_path.write_text(
        yaml.safe_dump(config.to_dict(), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return out_path


def list_custom_collections(data_root: Path = Path("data")) -> list[dict[str, Any]]:
    """Return metadata dicts for all saved custom collections in `data/collections/`."""
    col_root = data_root / "collections"
    if not col_root.exists():
        return []
    out: list[dict[str, Any]] = []
    for sub in sorted(col_root.iterdir()):
        if not sub.is_dir():
            continue
        cfg = load_collection_config(sub, data_root=data_root)
        if cfg is not None:
            out.append(cfg.to_dict())
    return out
