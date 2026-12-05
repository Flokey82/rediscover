"""Unified Resumable HTR Dataset Fetcher, Extractor, Converter & Pre-Flight Runner."""

from __future__ import annotations

import json
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from rediscover.ocr.datasets.converters import (
    convert_alto_to_page,
    convert_cvat_to_page,
    convert_line_pairs_to_page,
    convert_parquet_lines_to_page,
    scrub_macos_junk,
)
from rediscover.ocr.datasets.preflight import run_preflight_audit
from rediscover.ocr.datasets.registry import HtrDatasetSpec, get_dataset_spec

USER_AGENT = "Rediscover-HTR-Ingest/1.0"


def _download_resumable(client: httpx.Client, url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1 << 20):
                fh.write(chunk)
    tmp.replace(dest)
    return dest


def _extract_archive_safe(archive_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    low = archive_path.name.lower()
    if low.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as zf:
            for info in zf.infolist():
                if "__MACOSX" in info.filename or Path(info.filename).name.startswith("._"):
                    continue
                zf.extract(info, out_dir)
    elif low.endswith((".tar.gz", ".tgz", ".tar", ".tar.bz2", ".tar.xz")):
        with tarfile.open(archive_path) as tf:
            for m in tf.getmembers():
                if "__MACOSX" in m.name or Path(m.name).name.startswith("._"):
                    continue
                tf.extract(m, out_dir)


def _fetch_zenodo(spec: HtrDatasetSpec, archives_dir: Path, extracted_dir: Path) -> list[str]:
    if not spec.zenodo_record_id:
        raise ValueError(f"Dataset '{spec.id}' has source_kind='zenodo' without zenodo_record_id.")
    downloaded: list[str] = []
    with httpx.Client(timeout=600.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        r = client.get(f"https://zenodo.org/api/records/{spec.zenodo_record_id}")
        r.raise_for_status()
        rec = r.json()
        for fobj in rec.get("files") or []:
            fname = str(fobj.get("key") or "").strip()
            link = (fobj.get("links") or {}).get("self") or ""
            if not fname or not link:
                continue
            dest = archives_dir / fname
            _download_resumable(client, link, dest)
            downloaded.append(str(dest))
            if fname.lower().endswith((".zip", ".tar.gz", ".tgz", ".tar", ".tar.bz2", ".tar.xz")):
                _extract_archive_safe(dest, extracted_dir)
    return downloaded


def _fetch_huggingface(spec: HtrDatasetSpec, extracted_dir: Path) -> list[str]:
    if not spec.hf_repo:
        raise ValueError(f"Dataset '{spec.id}' has source_kind='huggingface' without hf_repo.")
    downloaded: list[str] = []
    with httpx.Client(timeout=600.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        r = client.get(f"https://huggingface.co/api/datasets/{spec.hf_repo}")
        r.raise_for_status()
        meta = r.json()
        siblings = [str(s.get("rfilename") or "") for s in (meta.get("siblings") or []) if s.get("rfilename")]
        for rel in siblings:
            if spec.hf_prefixes and not any(rel.startswith(pref) for pref in spec.hf_prefixes):
                continue
            dest = extracted_dir / rel
            url = f"https://huggingface.co/datasets/{spec.hf_repo}/resolve/main/{rel}"
            _download_resumable(client, url, dest)
            downloaded.append(str(dest))
    return downloaded


def _fetch_urls(spec: HtrDatasetSpec, archives_dir: Path, extracted_dir: Path) -> list[str]:
    downloaded: list[str] = []
    with httpx.Client(timeout=600.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        for idx, url in enumerate(spec.urls):
            fname = Path(url.split("?")[0]).name or f"{spec.id}_{idx}.zip"
            dest = archives_dir / fname
            _download_resumable(client, url, dest)
            downloaded.append(str(dest))
            if fname.lower().endswith((".zip", ".tar.gz", ".tgz", ".tar", ".tar.bz2", ".tar.xz")):
                _extract_archive_safe(dest, extracted_dir)
    return downloaded


def ingest_dataset(
    dataset_id: str,
    *,
    data_root: Path = Path("data"),
    skip_fetch: bool = False,
    skip_convert: bool = False,
    run_preflight: bool = True,
    max_width: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run resumable Fetch -> Scrub -> Canonical PAGE-XML Convert -> Pre-Flight Audit."""
    spec = get_dataset_spec(dataset_id, data_root=data_root)
    base_dir = data_root / "corpora_htr" / spec.id
    archives_dir = base_dir / "archives"
    extracted_dir = Path(spec.local_dir) if spec.local_dir else (base_dir / "extracted")
    staged_page_dir = base_dir / "staged_pagexml"

    downloaded: list[str] = []
    if not skip_fetch and spec.source_kind != "local":
        if spec.source_kind == "zenodo":
            downloaded = _fetch_zenodo(spec, archives_dir, extracted_dir)
        elif spec.source_kind == "huggingface":
            downloaded = _fetch_huggingface(spec, extracted_dir)
        elif spec.source_kind == "url":
            downloaded = _fetch_urls(spec, archives_dir, extracted_dir)
        else:
            raise ValueError(f"Unsupported source_kind: {spec.source_kind}")

    removed_junk = scrub_macos_junk(extracted_dir)
    eff_max_w = max_width if max_width is not None else spec.max_line_width

    convert_summary: dict[str, Any] = {"skipped": True, "format": spec.format}
    audit_target = extracted_dir
    if not skip_convert and extracted_dir.exists():
        if spec.format == "alto_xml":
            convert_summary = convert_alto_to_page(
                extracted_dir,
                staged_page_dir,
                unicode_norm=spec.unicode_norm,
                max_width=eff_max_w,
                limit=limit,
            )
            audit_target = staged_page_dir
        elif spec.format in {"parquet_lines", "parquet_nomikos"}:
            convert_summary = convert_parquet_lines_to_page(
                extracted_dir,
                staged_page_dir,
                unicode_norm=spec.unicode_norm,
                max_width=eff_max_w,
                limit=limit,
            )
            audit_target = staged_page_dir
        elif spec.format == "line_pairs":
            convert_summary = convert_line_pairs_to_page(
                extracted_dir,
                staged_page_dir,
                unicode_norm=spec.unicode_norm,
                max_width=eff_max_w,
                limit=limit,
            )
            audit_target = staged_page_dir
        elif spec.format == "cvat_xml":
            cvat_xmls = sorted(p for p in extracted_dir.rglob("*.xml") if not p.name.startswith("._"))
            if cvat_xmls:
                convert_summary = convert_cvat_to_page(
                    cvat_xmls[0],
                    extracted_dir,
                    staged_page_dir,
                    unicode_norm=spec.unicode_norm,
                    max_width=eff_max_w,
                    limit=limit,
                )
                audit_target = staged_page_dir
        else:
            convert_summary = {"skipped": True, "format": spec.format, "note": "Already canonical PAGE-XML"}

    preflight: dict[str, Any] | None = None
    if run_preflight and audit_target.exists():
        preflight = run_preflight_audit(
            audit_target,
            expected_script=spec.script,
            eval_root=data_root / "eval",
            max_recommended_line_width=eff_max_w,
        )

    manifest = {
        "dataset": spec.to_dict(),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "downloaded_files": downloaded,
        "macos_junk_removed": removed_junk,
        "convert_summary": convert_summary,
        "preflight": preflight,
    }
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "ingest_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest
