"""Unified, Declarative HTR Dataset Ingestion, Format Conversion & Pre-Flight Audit Package.

Replaces scattered one-off fetch/convert/stage scripts with a single declarative registry,
canonical PAGE-XML 2019 converters (ALTO, CVAT, HF Parquet, line-pair TXT/IMG),
zero-leakage eval quarantine checks, and pre-flight resolution/charset/epoch-time audits.
"""

from rediscover.ocr.datasets.converters import (
    convert_alto_to_page,
    convert_cvat_to_page,
    convert_line_pairs_to_page,
    convert_parquet_lines_to_page,
    normalize_gt_text,
    scrub_macos_junk,
)
from rediscover.ocr.datasets.ingest import ingest_dataset
from rediscover.ocr.datasets.preflight import (
    collect_eval_quarantine_index,
    render_preflight_markdown,
    run_preflight_audit,
)
from rediscover.ocr.datasets.registry import (
    COMMERCIAL_SAFE_HF_REPO,
    HEBREW_NC_HF_REPO,
    NC_HF_REPO,
    HtrDatasetSpec,
    combine_licenses,
    compute_effective_model_license,
    filter_datasets,
    get_dataset_spec,
    is_license_commercial_safe,
    is_license_share_alike,
    load_dataset_registry,
    validate_hf_release_target,
)

__all__ = [
    "COMMERCIAL_SAFE_HF_REPO",
    "HEBREW_NC_HF_REPO",
    "NC_HF_REPO",
    "HtrDatasetSpec",
    "collect_eval_quarantine_index",
    "combine_licenses",
    "compute_effective_model_license",
    "convert_alto_to_page",
    "convert_cvat_to_page",
    "convert_line_pairs_to_page",
    "convert_parquet_lines_to_page",
    "filter_datasets",
    "get_dataset_spec",
    "ingest_dataset",
    "is_license_commercial_safe",
    "is_license_share_alike",
    "load_dataset_registry",
    "normalize_gt_text",
    "render_preflight_markdown",
    "run_preflight_audit",
    "scrub_macos_junk",
    "validate_hf_release_target",
]
