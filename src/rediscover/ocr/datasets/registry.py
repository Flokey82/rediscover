"""Declarative HTR Corpus Registry loader, filter helpers, and dual-layer license guardrails.

Enforces explicit separation between `annotation_license` (transcriptions / XML / baselines)
and `image_license` (holding-library scans / IIIF reproductions) so non-commercial image
restrictions or ShareAlike base weights can never silently slip into commercial-safe model repos.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parent / "default_registry.yaml"

COMMERCIAL_SAFE_HF_REPO = "frohrweck/rediscover-models"
NC_HF_REPO = "frohrweck/rediscover-models-nc"
HEBREW_NC_HF_REPO = "frohrweck/rediscover-hebrew-genizah-nc"

_COMMERCIAL_SAFE_EXACT = {
    "cc0",
    "cc0-1.0",
    "pdm",
    "pdm-1.0",
    "public domain",
    "public-domain",
    "mit",
    "bsd",
    "bsd-2-clause",
    "bsd-3-clause",
    "apache-2.0",
    "apache 2.0",
    "etalab-2.0",
    "etalab-ol-2.0",
    "odc-by",
    "odc-by-1.0",
    "cc-by",
    "cc-by-2.0",
    "cc-by-3.0",
    "cc-by-4.0",
    "cc-by-sa",
    "cc-by-sa-2.0",
    "cc-by-sa-3.0",
    "cc-by-sa-4.0",
}


def _norm_license_token(lic: str | None) -> str:
    s = (lic or "").strip().lower().replace("_", "-")
    while "  " in s:
        s = s.replace("  ", " ")
    if s.endswith(" license"):
        s = s[: -len(" license")].strip()
    if s.startswith(("cc ", "cc-", "etalab ")):
        s = s.replace(" ", "-")
    return s


def is_license_commercial_safe(lic: str | None) -> bool:
    """Return True iff `lic` is an unambiguously commercial-compatible open license."""
    norm = _norm_license_token(lic)
    if not norm:
        return False
    # Explicit reject tokens (NC, institutional restrictions, unknown/other)
    if (
        "-nc" in norm
        or "nc-" in norm
        or "non-commercial" in norm
        or "noncommercial" in norm
        or "institutional" in norm
        or "gallica" in norm
        or "digivatlib" in norm
        or "holding" in norm
        or "research" in norm
        or norm in {"unknown", "other", "mixed", "restricted"}
    ):
        return False
    return norm in _COMMERCIAL_SAFE_EXACT


def is_license_share_alike(lic: str | None) -> bool:
    """Return True iff `lic` carries a ShareAlike (`SA`) obligation."""
    norm = _norm_license_token(lic)
    return "-sa" in norm or norm.endswith("sa")


def combine_licenses(*licenses: str | None) -> str:
    """Compute the strictest combined derivative license across all input licenses.

    Applies standard open-science compatibility rules:
    - Any unknown/other/unverified license -> `NC-or-Verify` (never treated as commercial-safe)
    - Any NC + any SA -> `CC-BY-NC-SA-4.0`
    - Any NC (without SA) -> `CC-BY-NC-4.0`
    - Any SA (commercial-safe) -> `CC-BY-SA-4.0`
    - Any CC-BY -> `CC-BY-4.0`
    - Any Apache-2.0 -> `Apache-2.0`
    - Any MIT / BSD -> `MIT`
    - Otherwise CC0 / Public Domain -> `CC0-1.0`
    """
    tokens = [_norm_license_token(x) for x in licenses if (x or "").strip()]
    if not tokens:
        return "unknown"

    has_nc = False
    has_sa = False
    has_by = False
    has_apache = False
    has_mit = False
    has_unknown = False

    for t in tokens:
        if is_license_share_alike(t):
            has_sa = True
        if not is_license_commercial_safe(t):
            if (
                "-nc" in t
                or "nc-" in t
                or "non-commercial" in t
                or "noncommercial" in t
                or "institutional" in t
                or "gallica" in t
                or "digivatlib" in t
                or "holding" in t
                or "research" in t
            ):
                has_nc = True
            else:
                has_unknown = True
            continue
        if t.startswith(("cc-by", "etalab", "odc-by")):
            has_by = True
        elif t.startswith("apache"):
            has_apache = True
        elif t.startswith(("mit", "bsd")):
            has_mit = True
        # cc0 / pdm add no extra restrictions

    if has_unknown and not has_nc:
        return "NC-or-Verify"
    if has_nc and has_sa:
        return "CC-BY-NC-SA-4.0"
    if has_nc:
        return "CC-BY-NC-4.0"
    if has_sa:
        return "CC-BY-SA-4.0"
    if has_by:
        return "CC-BY-4.0"
    if has_apache:
        return "Apache-2.0"
    if has_mit:
        return "MIT"
    return "CC0-1.0"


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
    annotation_license: str = ""
    image_license: str = ""
    commercial_safe: bool = False
    unicode_norm: str = "NFC"
    max_line_width: int = 1800
    zenodo_record_id: int | None = None
    hf_repo: str = ""
    hf_prefixes: tuple[str, ...] = field(default_factory=tuple)
    urls: tuple[str, ...] = field(default_factory=tuple)
    local_dir: str = ""
    notes: str = ""

    @property
    def effective_license(self) -> str:
        ann = self.annotation_license or self.license
        img = self.image_license or self.license
        return combine_licenses(ann, img)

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
            "annotation_license": self.annotation_license or self.license,
            "image_license": self.image_license or self.license,
            "effective_license": self.effective_license,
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

    raw_lic = str(raw.get("license") or "").strip()
    ann_lic = str(raw.get("annotation_license") or raw_lic or "unknown").strip()
    img_lic = str(raw.get("image_license") or raw_lic or ann_lic or "unknown").strip()
    eff_lic = raw_lic or combine_licenses(ann_lic, img_lic)

    # Strict guardrail: commercial_safe can NEVER be True if annotation OR image license is NC/unknown.
    declared_comm = raw.get("commercial_safe")
    inferred_comm = is_license_commercial_safe(ann_lic) and is_license_commercial_safe(img_lic)
    if declared_comm is None:
        comm_safe = inferred_comm
    else:
        comm_safe = bool(declared_comm) and inferred_comm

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
        license=eff_lic,
        annotation_license=ann_lic,
        image_license=img_lic,
        commercial_safe=comm_safe,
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


def compute_effective_model_license(
    base_model_license: str,
    datasets: Iterable[str | HtrDatasetSpec] = (),
    *,
    extra_licenses: Iterable[str] = (),
    data_root: Path = Path("data"),
) -> dict[str, Any]:
    """Compute the strictest combined model license across base weights + all dataset layers.

    Inspects BOTH `annotation_license` and `image_license` for every dataset so an NC holding-library
    image layer or SA base checkpoint is always reflected in `effective_license`, `commercial_safe`,
    and `recommended_hf_repo`.
    """
    reg: dict[str, HtrDatasetSpec] | None = None
    catalog_map: dict[str, dict[str, Any]] | None = None
    all_lics: list[str] = [base_model_license]
    blocking_nc: list[str] = []
    sa_sources: list[str] = []

    if not is_license_commercial_safe(base_model_license):
        blocking_nc.append(f"base_model ({base_model_license})")
    if is_license_share_alike(base_model_license):
        sa_sources.append(f"base_model ({base_model_license})")

    for item in datasets:
        ann = ""
        img = ""
        item_id = ""
        if isinstance(item, HtrDatasetSpec):
            item_id = item.id
            ann = item.annotation_license or item.license
            img = item.image_license or item.license
        else:
            item_id = str(item)
            if reg is None:
                reg = load_dataset_registry(data_root=data_root)
            if item_id in reg:
                sp = reg[item_id]
                ann = sp.annotation_license or sp.license
                img = sp.image_license or sp.license
            else:
                if catalog_map is None:
                    import json

                    catalog_map = {}
                    cat_p = data_root / "corpora_htr" / "CATALOG.json"
                    if cat_p.exists():
                        try:
                            raw_cat = json.loads(cat_p.read_text(encoding="utf-8"))
                            entries = raw_cat.get("corpora", raw_cat) if isinstance(raw_cat, dict) else raw_cat
                            if isinstance(entries, dict):
                                for cid, val in entries.items():
                                    if isinstance(val, dict):
                                        catalog_map[str(cid)] = val
                            elif isinstance(entries, list):
                                for val in entries:
                                    if isinstance(val, dict) and (val.get("id") or val.get("corpus_id")):
                                        catalog_map[str(val.get("id") or val.get("corpus_id"))] = val
                        except Exception:
                            pass
                if item_id not in catalog_map:
                    all_lics.append("unknown")
                    blocking_nc.append(f"{item_id} (unknown_dataset)")
                    continue
                ce = catalog_map[item_id]
                ann = str(ce.get("annotation_license") or ce.get("license") or "unknown")
                img = str(ce.get("image_license") or ce.get("license") or "unknown")

        all_lics.extend([ann, img])

        if not is_license_commercial_safe(ann):
            blocking_nc.append(f"{item_id}:annotation ({ann})")
        if not is_license_commercial_safe(img):
            blocking_nc.append(f"{item_id}:image ({img})")
        if is_license_share_alike(ann):
            sa_sources.append(f"{item_id}:annotation ({ann})")
        if is_license_share_alike(img):
            sa_sources.append(f"{item_id}:image ({img})")

    for idx, ex in enumerate(extra_licenses):
        ex_s = (ex or "").strip()
        if not ex_s:
            continue
        all_lics.append(ex_s)
        if not is_license_commercial_safe(ex_s):
            blocking_nc.append(f"extra[{idx}] ({ex_s})")
        if is_license_share_alike(ex_s):
            sa_sources.append(f"extra[{idx}] ({ex_s})")

    effective = combine_licenses(*all_lics)
    comm_safe = is_license_commercial_safe(effective) and not blocking_nc
    req_sa = is_license_share_alike(effective)
    rec_repo = COMMERCIAL_SAFE_HF_REPO if comm_safe else NC_HF_REPO

    return {
        "effective_license": effective,
        "commercial_safe": comm_safe,
        "requires_share_alike": req_sa,
        "recommended_hf_repo": rec_repo,
        "blocking_nc_inputs": blocking_nc,
        "share_alike_inputs": sa_sources,
    }


def validate_hf_release_target(
    target_repo: str,
    model_license_audit: dict[str, Any],
) -> tuple[bool, str]:
    """Guardrail blocking NC or unverified derivatives from uploading to the commercial-safe HF repo."""
    repo = (target_repo or "").strip().lower()
    comm_safe = bool(model_license_audit.get("commercial_safe", False))
    eff = str(model_license_audit.get("effective_license") or "unknown")
    blockers = model_license_audit.get("blocking_nc_inputs") or []

    if repo == COMMERCIAL_SAFE_HF_REPO.lower() and not comm_safe:
        return (
            False,
            f"Refusing upload to commercial-safe repo `{target_repo}`: effective license is "
            f"`{eff}` (blocked by: {', '.join(blockers) or 'non-commercial/unverified input'}).",
        )
    return True, f"OK: `{eff}` is compatible with `{target_repo}`."
