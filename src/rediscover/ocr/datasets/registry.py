"""Declarative HTR Corpus Registry loader and filter helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parent / "default_registry.yaml"


@dataclass(frozen=True)
class HtrDatasetSpec:
    id: str
    title: str
    source_kind: str  # zenodo | huggingface | url | local
    format: str  # page_xml | alto_xml | cvat_xml | parquet_lines | parquet_nomikos | line_pairs
    script: str
    route_bucket: str
    language: str = ""
    region: str = ""
    century: float | None = None
    license: str = "unknown"
    commercial_safe: bool = False
    unicode_norm: str = "NFC"
    max_line_width: int = 1800
    zenodo_record_id: int | None = None
    hf_repo: str = ""
    hf_prefixes: tuple[str, ...] = field(default_factory=tuple)
    urls: tuple[str, ...] = field(default_factory=tuple)
    local_dir: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "source_kind": self.source_kind,
            "format": self.format,
            "script": self.script,
            "route_bucket": self.route_bucket,
            "language": self.language,
            "region": self.region,
            "century": self.century,
            "license": self.license,
            "commercial_safe": self.commercial_safe,
            "unicode_norm": self.unicode_norm,
            "max_line_width": self.max_line_width,
            "zenodo_record_id": self.zenodo_record_id,
            "hf_repo": self.hf_repo,
            "hf_prefixes": list(self.hf_prefixes),
            "urls": list(self.urls),
            "local_dir": self.local_dir,
            "notes": self.notes,
        }


def _parse_spec(raw: dict[str, Any]) -> HtrDatasetSpec:
    did = str(raw.get("id") or "").strip()
    if not did:
        raise ValueError("Dataset registry entry is missing required `id`.")
    cent = raw.get("century")
    zrec = raw.get("zenodo_record_id")
    return HtrDatasetSpec(
        id=did,
        title=str(raw.get("title") or did),
        source_kind=str(raw.get("source_kind") or "local").strip().lower(),
        format=str(raw.get("format") or "page_xml").strip().lower(),
        script=str(raw.get("script") or "latin").strip().lower(),
        route_bucket=str(raw.get("route_bucket") or "latin_medieval").strip(),
        language=str(raw.get("language") or ""),
        region=str(raw.get("region") or ""),
        century=float(cent) if cent is not None else None,
        license=str(raw.get("license") or "unknown"),
        commercial_safe=bool(raw.get("commercial_safe", False)),
        unicode_norm=str(raw.get("unicode_norm") or "NFC").upper(),
        max_line_width=int(raw.get("max_line_width") or 1800),
        zenodo_record_id=int(zrec) if zrec is not None else None,
        hf_repo=str(raw.get("hf_repo") or ""),
        hf_prefixes=tuple(str(x) for x in (raw.get("hf_prefixes") or [])),
        urls=tuple(str(x) for x in (raw.get("urls") or [])),
        local_dir=str(raw.get("local_dir") or ""),
        notes=str(raw.get("notes") or ""),
    )


def _load_yaml_entries(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("datasets"), list):
        return [x for x in raw["datasets"] if isinstance(x, dict)]
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    return []


def load_dataset_registry(
    extra_registry_path: Path | None = None,
    data_root: Path = Path("data"),
) -> dict[str, HtrDatasetSpec]:
    """Load built-in HTR dataset registry merged with optional local YAML overrides."""
    specs: dict[str, HtrDatasetSpec] = {}
    for entry in _load_yaml_entries(DEFAULT_REGISTRY_PATH):
        sp = _parse_spec(entry)
        specs[sp.id] = sp

    local_override = data_root / "corpora_htr" / "registry_local.yaml"
    for candidate in (local_override, extra_registry_path):
        if candidate is not None and candidate.exists():
            for entry in _load_yaml_entries(candidate):
                sp = _parse_spec(entry)
                specs[sp.id] = sp
    return specs


def get_dataset_spec(
    dataset_id: str,
    extra_registry_path: Path | None = None,
    data_root: Path = Path("data"),
) -> HtrDatasetSpec:
    reg = load_dataset_registry(extra_registry_path=extra_registry_path, data_root=data_root)
    if dataset_id not in reg:
        avail = ", ".join(sorted(reg.keys())[:10])
        raise KeyError(f"Unknown HTR dataset '{dataset_id}'. Available: {avail}...")
    return reg[dataset_id]


def filter_datasets(
    *,
    script: str | None = None,
    route_bucket: str | None = None,
    commercial_safe_only: bool = False,
    source_kind: str | None = None,
    data_root: Path = Path("data"),
) -> list[HtrDatasetSpec]:
    reg = load_dataset_registry(data_root=data_root)
    out: list[HtrDatasetSpec] = []
    for sp in reg.values():
        if script and sp.script != script.strip().lower():
            continue
        if route_bucket and sp.route_bucket != route_bucket.strip():
            continue
        if commercial_safe_only and not sp.commercial_safe:
            continue
        if source_kind and sp.source_kind != source_kind.strip().lower():
            continue
        out.append(sp)
    return sorted(out, key=lambda s: (s.script, s.route_bucket, s.id))
