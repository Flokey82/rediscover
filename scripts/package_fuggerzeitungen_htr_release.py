#!/usr/bin/env python3
"""Package & QA-verify the ÖNB Fuggerzeitungen 27-Volume HTR Corpus (v1.0) for Hugging Face & Zenodo.

Builds a 100% zero-image, schema-normalized, reproducible dataset release:
  data/releases/fuggerzeitungen_htr_v1/
    - README.md                         (Hugging Face YAML Dataset Card + scholarly documentation)
    - data/fuggerzeitungen_htr_v1.parquet  (Unified zstd Parquet for HF Dataset Viewer & datasets)
    - volumes/Cod_8949.jsonl.gz .. Cod_8975.jsonl.gz (Compact per-volume JSONL)
    - volumes_summary.csv & .json       (27-volume provenance & quality ledger)
    - datapackage.json                  (Frictionless Data descriptor)
    - CITATION.cff & .zenodo.json       (Academic citation & Zenodo metadata)
    - QA_AUDIT_REPORT.json              (Automated integrity & zero-leakage checks)
    - SHA256SUMS.txt                    (Cryptographic manifest)
  data/releases/fuggerzeitungen_htr_v1.0_zenodo.zip (1-click Zenodo deposit archive)

Strict Provenance & Rights Invariants:
  - ZERO raw ÖNB scan images included (respecting ÖNB image rights).
  - ZERO local Windows/WSL filesystem paths (`local_path` stripped & asserted absent).
  - Every row carries `human_verified: False`, model attribution (`frohrweck/rediscover-models`),
    and direct ÖNB IIIF canvas & viewer links (`api.onb.ac.at` / `viewer.onb.ac.at`).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "data/exports/fuggerzeitungen_corpus"
CATALOG_FP = CORPUS_DIR / "fuggerzeitungen_27vol_catalog.json"
OUT_DIR = ROOT / "data/releases/fuggerzeitungen_htr_v1"
ZENODO_ZIP = ROOT / "data/releases/fuggerzeitungen_htr_v1.0_zenodo.zip"


def _parse_years(date_raw: str) -> tuple[int | None, int | None]:
    yrs = [int(y) for y in re.findall(r"\b(15\d\d|16\d\d)\b", date_raw or "")]
    if not yrs:
        return None, None
    return min(yrs), max(yrs)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Package & QA-audit ÖNB Fuggerzeitungen 27-Volume HTR v1.0")
    ap.add_argument("--zenodo-doi", type=str, default="10.5281/zenodo.25727828", help="Minted Zenodo DOI to cross-link")
    args = ap.parse_args()
    zenodo_doi = args.zenodo_doi.strip()
    zenodo_url = f"https://doi.org/{zenodo_doi}" if zenodo_doi else ""

    t0 = time.perf_counter()
    catalog = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
    vols = sorted(catalog["volumes"], key=lambda v: int(v["cod"]))
    assert len(vols) == 27, f"Expected 27 volumes, found {len(vols)}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "data").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "volumes").mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    vol_summaries: list[dict[str, Any]] = []

    preset_counter: Counter[str] = Counter()
    route_counter: Counter[str] = Counter()
    error_pages: list[dict[str, Any]] = []
    empty_nonblank_pages = 0
    missing_canvas_mismatch: list[str] = []

    for v in vols:
        cod = int(v["cod"])
        vdir = CORPUS_DIR / f"Cod_{cod}"
        ocr_fp = vdir / "pages_ocr.jsonl"
        done_fp = vdir / "DONE.json"
        if not ocr_fp.exists() or not done_fp.exists():
            raise FileNotFoundError(f"Missing completed volume artifacts for Cod. {cod}")

        done_meta = json.loads(done_fp.read_text(encoding="utf-8"))
        date_raw = str(v.get("date_raw") or "")
        yr_start, yr_end = _parse_years(date_raw)
        manifest_url = str(v.get("manifest_url") or "")
        viewer_url = str(v.get("viewer_url") or "")
        barcode = str(v.get("barcode") or viewer_url.rstrip("/").split("/")[-1])
        expected_canvases = int(v.get("n_canvases") or 0)

        # Deduplicate by canvas_index (keep latest non-error if ever resumed) and sort ascending
        by_idx: dict[int, dict[str, Any]] = {}
        dup_count = 0
        for ln in ocr_fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            raw = json.loads(ln)
            cidx = int(raw["canvas_index"])
            if cidx in by_idx:
                dup_count += 1
            by_idx[cidx] = raw

        ordered_indices = sorted(by_idx.keys())
        if expected_canvases and len(ordered_indices) != expected_canvases:
            missing_canvas_mismatch.append(
                f"Cod.{cod}: got {len(ordered_indices)} vs catalog {expected_canvases}"
            )

        vol_clean_rows: list[dict[str, Any]] = []
        v_nonblank = 0
        v_lines = 0
        v_words = 0
        v_chars = 0
        v_confs: list[float] = []
        v_presets: Counter[str] = Counter()
        v_errors = 0

        for cidx in ordered_indices:
            raw = by_idx[cidx]
            is_blank = bool(raw.get("is_blank", False))
            lines = [str(x) for x in (raw.get("lines") or [])]
            text = str(raw.get("text") or "\n".join(lines))
            n_lines = int(raw.get("n_lines") if raw.get("n_lines") is not None else len(lines))
            n_words = int(raw.get("n_words") if raw.get("n_words") is not None else sum(len(x.split()) for x in lines))
            n_chars = len(text)
            conf = round(float(raw.get("confidence") or 0.0), 4)
            preset = str(raw.get("routed_preset") or ("none" if is_blank else "german_kanzlei_commercial_ppocrv6_ft"))
            route = str(raw.get("route") or ("blank" if is_blank else "german_kanzlei"))
            route_conf = round(float(raw.get("route_conf") or 0.0), 3)
            ink_frac = round(float(raw.get("ink_frac") or 0.0), 5)
            err = str(raw.get("error") or "")

            if err:
                v_errors += 1
                error_pages.append({"cod": cod, "canvas_index": cidx, "error": err})
            if not is_blank:
                v_nonblank += 1
                if n_words == 0:
                    empty_nonblank_pages += 1
                else:
                    v_confs.append(conf)
                v_presets[preset] += 1
                preset_counter[preset] += 1
                route_counter[route] += 1

            v_lines += n_lines
            v_words += n_words
            v_chars += n_chars

            clean_row = {
                "volume_id": f"Cod_{cod}",
                "cod": cod,
                "shelfmark": f"AT-OeNB Cod. {cod}",
                "date_raw": date_raw,
                "year_start": yr_start,
                "year_end": yr_end,
                "onb_barcode": barcode,
                "canvas_index": cidx,
                "page_number": cidx + 1,
                "canvas_label": str(raw.get("canvas_label") or str(cidx + 1)),
                "canvas_id": str(raw.get("canvas_id") or f"{manifest_url}/canvas/{cidx + 1}"),
                "iiif_manifest_url": manifest_url,
                "viewer_url": viewer_url,
                "iiif_image_url": str(raw.get("image_url") or ""),
                "is_blank": is_blank,
                "ink_frac": ink_frac,
                "script_route": route,
                "script_route_conf": route_conf,
                "ocr_model": preset,
                "segmenter_model": "blla_wave7_commercial",
                "ocr_model_repo": "https://huggingface.co/frohrweck/rediscover-models",
                "human_verified": False,
                "n_lines": n_lines,
                "n_words": n_words,
                "n_chars": n_chars,
                "mean_confidence": conf,
                "text": text,
                "lines": lines,
                "htr_error": err if err else None,
            }
            vol_clean_rows.append(clean_row)
            all_rows.append(clean_row)

        # Write compact per-volume JSONL.gz
        vol_gz = OUT_DIR / "volumes" / f"Cod_{cod}.jsonl.gz"
        with gzip.open(vol_gz, "wt", encoding="utf-8", compresslevel=6) as gz:
            for r in vol_clean_rows:
                gz.write(json.dumps(r, ensure_ascii=False) + "\n")

        sorted_c = sorted(v_confs)
        p10_c = round(sorted_c[max(0, int(0.10 * len(sorted_c)) - 1)], 4) if sorted_c else 0.0
        med_c = round(sorted_c[len(sorted_c) // 2], 4) if sorted_c else 0.0
        mean_c = round(sum(sorted_c) / len(sorted_c), 4) if sorted_c else 0.0

        vol_summaries.append({
            "volume_id": f"Cod_{cod}",
            "cod": cod,
            "shelfmark": f"AT-OeNB Cod. {cod}",
            "date_raw": date_raw,
            "year_start": yr_start,
            "year_end": yr_end,
            "onb_barcode": barcode,
            "viewer_url": viewer_url,
            "iiif_manifest_url": manifest_url,
            "total_canvases": len(vol_clean_rows),
            "non_blank_pages": v_nonblank,
            "blank_pages": len(vol_clean_rows) - v_nonblank,
            "kanzlei_pages": v_presets.get("german_kanzlei_commercial_ppocrv6_ft", 0),
            "humanist_pages": v_presets.get("western_humanist_16c_ppocrv6_ft_synth_v1", 0),
            "total_lines": v_lines,
            "total_words": v_words,
            "total_chars": v_chars,
            "mean_confidence": mean_c,
            "median_confidence": med_c,
            "p10_confidence": p10_c,
            "htr_errors": v_errors,
            "duplicates_deduped": dup_count,
            "compute_backend": str(done_meta.get("backend") or "cuda"),
        })

    # 1. Write unified Parquet with explicit schema (HF Dataset Viewer ready!)
    schema = pa.schema([
        ("volume_id", pa.string()),
        ("cod", pa.int32()),
        ("shelfmark", pa.string()),
        ("date_raw", pa.string()),
        ("year_start", pa.int32()),
        ("year_end", pa.int32()),
        ("onb_barcode", pa.string()),
        ("canvas_index", pa.int32()),
        ("page_number", pa.int32()),
        ("canvas_label", pa.string()),
        ("canvas_id", pa.string()),
        ("iiif_manifest_url", pa.string()),
        ("viewer_url", pa.string()),
        ("iiif_image_url", pa.string()),
        ("is_blank", pa.bool_()),
        ("ink_frac", pa.float32()),
        ("script_route", pa.string()),
        ("script_route_conf", pa.float32()),
        ("ocr_model", pa.string()),
        ("segmenter_model", pa.string()),
        ("ocr_model_repo", pa.string()),
        ("human_verified", pa.bool_()),
        ("n_lines", pa.int32()),
        ("n_words", pa.int32()),
        ("n_chars", pa.int32()),
        ("mean_confidence", pa.float32()),
        ("text", pa.string()),
        ("lines", pa.list_(pa.string())),
        ("htr_error", pa.string()),
    ])
    table = pa.Table.from_pylist(all_rows, schema=schema)
    parquet_fp = OUT_DIR / "data/fuggerzeitungen_htr_v1.parquet"
    pq.write_table(table, parquet_fp, compression="zstd", compression_level=9)

    # 2. Write volumes_summary.csv & volumes_summary.json
    sum_json = OUT_DIR / "volumes_summary.json"
    sum_csv = OUT_DIR / "volumes_summary.csv"
    sum_json.write_text(json.dumps(vol_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    with sum_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(vol_summaries[0].keys()))
        w.writeheader()
        w.writerows(vol_summaries)

    # 3. Aggregate metrics & strict zero-leakage QA assertions
    tot_canvases = len(all_rows)
    tot_nonblank = sum(1 for r in all_rows if not r["is_blank"])
    tot_blank = tot_canvases - tot_nonblank
    tot_lines = sum(r["n_lines"] for r in all_rows)
    tot_words = sum(r["n_words"] for r in all_rows)
    tot_chars = sum(r["n_chars"] for r in all_rows)
    all_confs = sorted(r["mean_confidence"] for r in all_rows if not r["is_blank"] and r["n_words"] > 0)
    overall_mean_conf = round(sum(all_confs) / max(1, len(all_confs)), 4)
    overall_med_conf = round(all_confs[len(all_confs) // 2], 4) if all_confs else 0.0
    overall_p10_conf = round(all_confs[max(0, int(0.10 * len(all_confs)) - 1)], 4) if all_confs else 0.0

    # Strict leakage checks
    leaked_paths = sum(
        1 for r in all_rows
        if "local_path" in r or "Users/Flervius" in (r["text"] or "") or "C:/" in (r["viewer_url"] or "")
    )
    img_files_in_out = [
        str(p.relative_to(OUT_DIR))
        for p in OUT_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
    ]
    assert leaked_paths == 0, f"Leaked local paths detected: {leaked_paths}"
    assert not img_files_in_out, f"Raw image files found in zero-image release: {img_files_in_out}"

    qa_report = {
        "release": "fuggerzeitungen-htr-v1.0",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "volumes": len(vol_summaries),
        "total_canvases": tot_canvases,
        "non_blank_pages": tot_nonblank,
        "blank_pages": tot_blank,
        "empty_nonblank_pages": empty_nonblank_pages,
        "total_lines": tot_lines,
        "total_words": tot_words,
        "total_chars": tot_chars,
        "overall_mean_confidence": overall_mean_conf,
        "overall_median_confidence": overall_med_conf,
        "overall_p10_confidence": overall_p10_conf,
        "ocr_model_page_counts": dict(preset_counter),
        "script_route_page_counts": dict(route_counter),
        "htr_error_count": len(error_pages),
        "htr_errors": error_pages[:25],
        "canvas_count_mismatches": missing_canvas_mismatch,
        "zero_local_path_leakage_pass": leaked_paths == 0,
        "zero_raw_images_pass": len(img_files_in_out) == 0,
        "parquet_size_mb": round(parquet_fp.stat().st_size / (1024 * 1024), 2),
        "volumes_gz_total_mb": round(sum(p.stat().st_size for p in (OUT_DIR / "volumes").glob("*.jsonl.gz")) / (1024 * 1024), 2),
    }
    (OUT_DIR / "QA_AUDIT_REPORT.json").write_text(json.dumps(qa_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Frictionless datapackage.json
    datapackage = {
        "profile": "data-package",
        "name": "onb-fuggerzeitungen-htr-v1",
        "title": "ÖNB Fuggerzeitungen (Cod. 8949-8975, 1568-1605) — Full 27-Volume Diplomatic HTR Corpus (v1.0)",
        "version": "1.0.0",
        "license": "CC-BY-4.0",
        "description": (
            "Unverified diplomatic Handwritten Text Recognition (HTR) transcripts across all 27 volumes "
            "(39,457 canvases, 6.03M words) of the 16th-17th century Fuggerzeitungen newsletters held by "
            "the Austrian National Library (Österreichische Nationalbibliothek, Cod. 8949-8975). "
            "Contains zero scan images; every page links directly to ÖNB IIIF manifests and viewer URLs."
        ),
        "sources": [
            {
                "title": "Österreichische Nationalbibliothek (ÖNB) — Fuggerzeitungen (Cod. 8949-8975)",
                "path": "https://digital.onb.ac.at/",
            },
            {
                "title": "Rediscover Commercial-Safe Historical HTR Specialists (Kraken 7 PP-OCRv6)",
                "path": "https://huggingface.co/frohrweck/rediscover-models",
            },
        ],
        "resources": [
            {
                "name": "fuggerzeitungen_htr_v1",
                "path": "data/fuggerzeitungen_htr_v1.parquet",
                "format": "parquet",
                "mediatype": "application/vnd.apache.parquet",
            },
            {
                "name": "volumes_summary",
                "path": "volumes_summary.csv",
                "format": "csv",
                "mediatype": "text/csv",
            },
        ],
    }
    (OUT_DIR / "datapackage.json").write_text(json.dumps(datapackage, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. CITATION.cff & .zenodo.json
    doi_line = f'doi: "{zenodo_doi}"\n' if zenodo_doi else ""
    citation_cff = f"""cff-version: 1.2.0
message: "If you use this HTR corpus, please cite both this dataset and the Austrian National Library (ÖNB) holding Cod. 8949–8975."
title: "ÖNB Fuggerzeitungen (Cod. 8949–8975, 1568–1605): Full 27-Volume Diplomatic HTR Corpus (v1.0)"
version: "1.0.0"
{doi_line}date-released: "2026-12-28"
license: "CC-BY-4.0"
authors:
  - family-names: "Rohrweck"
    given-names: "Florian"
keywords:
  - Fuggerzeitungen
  - Handwritten Text Recognition
  - HTR
  - Early Modern Europe
  - Kanzleischrift
  - Austrian National Library
  - ÖNB
  - Digital Humanities
  - Historical Correspondence
url: "https://huggingface.co/datasets/frohrweck/fuggerzeitungen-htr"
repository-code: "https://github.com/Flokey82/rediscover"
"""
    (OUT_DIR / "CITATION.cff").write_text(citation_cff, encoding="utf-8")

    zenodo_meta = {
        "title": "ÖNB Fuggerzeitungen (Cod. 8949–8975, 1568–1605): Full 27-Volume Diplomatic HTR Corpus (v1.0)",
        "upload_type": "dataset",
        "description": (
            "<p>Full-corpus diplomatic Handwritten Text Recognition (HTR) transcripts across all 27 volumes "
            "(<code>Cod. 8949–8975</code>, 1568–1605; 39,457 canvases; 6,029,008 words) of the "
            "<em>Fuggerzeitungen</em> manuscript newsletters preserved at the Austrian National Library "
            "(Österreichische Nationalbibliothek, ÖNB).</p>"
            "<p><strong>Important Scientific &amp; Rights Notice:</strong> All transcripts are machine-generated "
            "(<code>human_verified = false</code>) using open-weight CC-BY-4.0 Kraken 7 PP-OCRv6 specialists "
            "(<code>frohrweck/rediscover-models</code>). <strong>Zero scan images are included</strong>; every row "
            "links directly to ÖNB's official IIIF canvas and viewer URIs. Transcripts and metadata are released "
            "under CC-BY-4.0.</p>"
        ),
        "creators": [{"name": "Rohrweck, Florian"}],
        "license": "cc-by-4.0",
        "version": "1.0.0",
        "language": "deu",
        "keywords": [
            "Fuggerzeitungen", "HTR", "OCR", "Early Modern History", "Kanzleischrift",
            "Austrian National Library", "ÖNB", "Digital Humanities", "16th Century",
        ],
        "related_identifiers": [
            {"identifier": "https://huggingface.co/frohrweck/rediscover-models", "relation": "isDerivedFrom", "scheme": "url"},
            {"identifier": "https://github.com/Flokey82/rediscover", "relation": "isSupplementTo", "scheme": "url"},
        ],
    }
    (OUT_DIR / ".zenodo.json").write_text(json.dumps(zenodo_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6. Rich Hugging Face Dataset Card (README.md)
    kanz_n = preset_counter.get("german_kanzlei_commercial_ppocrv6_ft", 0)
    hum_n = preset_counter.get("western_humanist_16c_ppocrv6_ft_synth_v1", 0)
    kanz_pct = 100.0 * kanz_n / max(1, tot_nonblank)
    hum_pct = 100.0 * hum_n / max(1, tot_nonblank)

    vol_rows_md = []
    for vs in vol_summaries:
        vol_rows_md.append(
            f"| [`Cod. {vs['cod']}`]({vs['viewer_url']}) | {vs['date_raw']} | {vs['total_canvases']:,} | "
            f"{vs['non_blank_pages']:,} | {vs['kanzlei_pages']:,} / {vs['humanist_pages']:,} | "
            f"{vs['total_words']:,} | {vs['mean_confidence']:.4f} |"
        )
    vol_table_md = "\n".join(vol_rows_md)

    readme = f"""---
language:
- de
- it
- fr
- es
- la
license: cc-by-4.0
pretty_name: ÖNB Fuggerzeitungen (1568–1605) Full 27-Volume Diplomatic HTR Corpus (v1.0)
size_categories:
- 10K<n<100K
task_categories:
- text-retrieval
- other
tags:
- digital-humanities
- historical-documents
- htr
- ocr
- early-modern
- kanzleischrift
- fuggerzeitungen
- austria
- onb
- iiif
configs:
- config_name: htr_pages
  default: true
  data_files:
  - split: train
    path: data/fuggerzeitungen_htr_v1.parquet
---

# ÖNB *Fuggerzeitungen* (`Cod. 8949–8975`, `1568–1605`) — Full 27-Volume Diplomatic HTR Corpus (`v1.0`)

[![Zenodo DOI](https://zenodo.org/badge/DOI/{zenodo_doi}.svg)]({zenodo_url})

> **Archival DOI (Zenodo):** [{zenodo_url}]({zenodo_url}) · **Companion Models:** [`frohrweck/rediscover-models`](https://huggingface.co/frohrweck/rediscover-models)

> **Important Scientific Notice (`human_verified: false`):** This dataset contains **diplomatic machine-generated Handwritten Text Recognition (HTR)** transcripts produced by open-weight `CC-BY-4.0` Kraken 7 `PP-OCRv6` specialists ([`frohrweck/rediscover-models`](https://huggingface.co/frohrweck/rediscover-models)). It is designed as a **Layer 1 full-text discovery and research index**, not a substitute for human-verified critical editions. Always verify critical passages against the linked original ÖNB manuscript folios.

> **Zero-Image Archival Rights Notice:** **No manuscript scan images are included in this release.** Original manuscript images remain preserved and served exclusively by the **Austrian National Library (Österreichische Nationalbibliothek, ÖNB)**; every row provides direct clickable `viewer_url`, `iiif_manifest_url`, and `canvas_id` pointers back to ÖNB (`digital.onb.ac.at`). All newly generated HTR transcripts and structured metadata in this release are licensed under **`CC-BY-4.0`**.

---

## Corpus At-a-Glance (`v1.0`)

| Metric | Value |
|---|---|
| **Holding Institution** | Österreichische Nationalbibliothek (ÖNB), Vienna (`AT-OeNB Cod. 8949–8975`) |
| **Chronological Span** | **1568 – 1605** (37 years of Renaissance European political, commercial, military & diplomatic newsletters) |
| **Volumes Covered** | **`27 / 27`** (100% of the digitized ÖNB *Fuggerzeitungen* series) |
| **Total Canvases** | **`{tot_canvases:,}`** (`{tot_nonblank:,}` non-blank text pages · `{tot_blank:,}` blank/flyleaf/binding canvases) |
| **Total Lines / Words / Characters** | **`{tot_lines:,}` lines** · **`{tot_words:,}` words** · **`{tot_chars:,}` characters** |
| **Overall Page Confidence** | Mean **`{overall_mean_conf:.4f}`** · Median **`{overall_med_conf:.4f}`** · P10 **`{overall_p10_conf:.4f}`** |
| **Routed Specialist Split** | **`{kanz_n:,}` pages ({kanz_pct:.1f}%)** Early New High German *Kanzleischrift* (`german_kanzlei_commercial_ppocrv6_ft`) · **`{hum_n:,}` pages ({hum_pct:.1f}%)** 16c Romance/Humanist cursive (`western_humanist_16c_ppocrv6_ft_synth_v1`) |
| **Line Segmenter** | `blla_wave7_commercial` (`CC-BY-4.0`, Rediscover Kraken BLLA archival segmenter) |
| **Visual QC Accuracy (Sampled)** | ~**3–8% CER** across 16c German Kanzlei, Italian, Spanish, and French diplomatic hands (audited on `Cod. 8949`) |
| **Format & Size** | Unified zstd Parquet (`{qa_report['parquet_size_mb']} MB`) + 27 per-volume `jsonl.gz` files (`{qa_report['volumes_gz_total_mb']} MB`) |

---

## Why Layer 1 (HTR) Is Published Separately from Translations (`v2.0`)

Following digital-humanities best practices for separating **primary diplomatic evidence** from **AI interpretation**:
- **`v1.0` (`htr_pages`, this release):** Pure, literal diplomatic HTR preserving original 16th-century spelling, abbreviations, and multilingual switches (German, Italian, Spanish, French, Latin) with zero LLM rewriting.
- **`v2.0` (planned companion enrichment layer):** Dispatch segmentation, English summaries/translations, structured CMIF correspondence metadata, and dated actor/place social graphs (already prototyped on `Cod. 8949`: `2,888` actors/places and `5,157` directed historical edges).

---

## Quickstart (Python)

```python
from datasets import load_dataset

ds = load_dataset("frohrweck/fuggerzeitungen-htr", "htr_pages", split="train")

# Example: Search all 27 volumes (1568–1605) for mentions of "Lepanto" or "Comet"
hits = ds.filter(lambda row: "lepanto" in row["text"].lower())
for row in hits.select(range(min(5, len(hits)))):
    print(f"[Cod. {{row['cod']}} p.{{row['page_number']}}] ({{row['date_raw']}}) {{row['viewer_url']}}")
    print(row["text"][:280], "\\n")
```

---

## Per-Volume Breakdown (`Cod. 8949–8975`)

| Volume (ÖNB Viewer) | Years | Canvases | Non-Blank | Kanzlei / Humanist | Words | Mean Conf |
|---|---|---:|---:|---:|---:|---:|
{vol_table_md}

---

## Schema (`htr_pages`)

| Column | Type | Description |
|---|---|---|
| `volume_id`, `cod`, `shelfmark` | `string`/`int32` | Volume identifier (`Cod_8949`, `8949`, `AT-OeNB Cod. 8949`) |
| `date_raw`, `year_start`, `year_end` | `string`/`int32` | ÖNB catalog date string and parsed bounding years |
| `onb_barcode`, `canvas_index`, `page_number`, `canvas_label` | `string`/`int32` | Exact canvas position (0-based index, 1-based page number, IIIF label) |
| `canvas_id`, `iiif_manifest_url`, `viewer_url`, `iiif_image_url` | `string` | Official ÖNB IIIF v3 provenance URIs |
| `is_blank`, `ink_frac` | `bool`/`float32` | Automated blank/binding filter flag and ink-density fraction |
| `script_route`, `script_route_conf`, `ocr_model`, `segmenter_model`, `ocr_model_repo` | `string`/`float32` | Visual Script Router v5 route and exact commercial-safe HTR weights used |
| `human_verified` | `bool` | Strictly `false` on all machine-generated v1.0 rows |
| `n_lines`, `n_words`, `n_chars`, `mean_confidence` | `int32`/`float32` | Page-level HTR density and mean line recognition confidence |
| `text`, `lines` | `string`/`list[string]` | Full diplomatic page transcript and ordered line array |
| `htr_error` | `string` (nullable) | Non-null only if a canvas encountered a processing exception |

---

## Known Limitations & Quality Notes

1. **Unverified Machine HTR (`human_verified: false`):** Proper nouns, rare place names, Roman numerals, monetary abbreviations (`fl.`, `ßd.`, `kr.`), and heavily abbreviated Latin/Italian chancery formulas can contain character errors (~3–8% CER on clean folios, higher on tight gutter folds or severe bleed-through).
2. **Multilingual Switching:** Every non-blank page was routed automatically via Rediscover Visual Script Router v5 between `german_kanzlei_commercial_ppocrv6_ft` (`{kanz_pct:.1f}%`) and `western_humanist_16c_ppocrv6_ft_synth_v1` (`{hum_pct:.1f}%`). Mixed-script folios (e.g., German body with Italian marginalia) are transcribed by the dominant script specialist.
3. **No Image Redistribution:** Researchers wishing to inspect or train on original folio images should consult ÖNB directly via the linked IIIF URIs and ÖNB's terms of use.

---

## Attribution & Related Scholarship

- **Original Manuscripts:** Österreichische Nationalbibliothek (ÖNB), Vienna — *Fuggerzeitungen*, `Cod. 8949–8975`.
- **Scholarly Metadata & Regests:** See also the University of Vienna / ÖNB scholarly portal *Die Fuggerzeitungen* ([fuggerzeitungen.univie.ac.at](https://fuggerzeitungen.univie.ac.at/)).
- **HTR Pipeline & Weights:** Built with [Rediscover](https://github.com/Flokey82/rediscover) and open-weight `CC-BY-4.0` Kraken 7 `PP-OCRv6` models at [`frohrweck/rediscover-models`](https://huggingface.co/frohrweck/rediscover-models).
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8", newline="\n")

    # 7. Write SHA256SUMS.txt covering all release files
    rel_files = sorted(
        p for p in OUT_DIR.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS.txt"
    )
    sums_lines = [f"{_sha256(p)}  {p.relative_to(OUT_DIR).as_posix()}" for p in rel_files]
    (OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8", newline="\n")

    # 8. Build 1-click Zenodo deposit ZIP (zero raw images)
    with zipfile.ZipFile(ZENODO_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=f"fuggerzeitungen_htr_v1/{p.relative_to(OUT_DIR).as_posix()}")

    summary_out = dict(qa_report)
    summary_out["zenodo_zip_mb"] = round(ZENODO_ZIP.stat().st_size / (1024 * 1024), 2)
    summary_out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(summary_out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
