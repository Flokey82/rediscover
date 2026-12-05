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
    HtrDatasetSpec,
    filter_datasets,
    get_dataset_spec,
    load_dataset_registry,
)

__all__ = [
    "HtrDatasetSpec",
    "collect_eval_quarantine_index",
    "convert_alto_to_page",
    "convert_cvat_to_page",
    "convert_line_pairs_to_page",
    "convert_parquet_lines_to_page",
    "filter_datasets",
    "get_dataset_spec",
    "ingest_dataset",
    "load_dataset_registry",
    "normalize_gt_text",
    "render_preflight_markdown",
    "run_preflight_audit",
    "scrub_macos_junk",
]
