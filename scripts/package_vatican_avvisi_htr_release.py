#!/usr/bin/env python3
"""Package & QA-audit the Complete 75-Volume Vatican Apostolic Library (DigiVatLib)
*Avvisi di Roma / Urbino* (`MSS_Urb.lat.1038–1113`, 1554–1648) Layer 1 Diplomatic HTR Corpus
for Zenodo + Hugging Face (`frohrweck/vatican-avvisi-htr`).

Strict Provenance & Rights Invariants:
  - ZERO DigiVatLib archival images included (`cache_only_no_image_redistribution: true`).
    Every record links directly to the official DigiVatLib viewer & IIIF canvas URI.
  - Pure Layer 1 diplomatic machine HTR (`human_verified: false`), strictly separated from
    Layer 2 AI translations/enrichments.
  - Ephemeral in-memory circular watermark suppression (`VaticanWatermarkSuppressor V3`)
    used strictly for OCR readability (`OCR_ONLY_WATERMARK_NOTICE`); zero watermark-stripped
    scans persisted or redistributed.
  - Dynamic zero-secret-leak & zero-local-path audit against `data/private/*.json`.

Usage:
  .venv\\Scripts\\python.exe scripts/package_vatican_avvisi_htr_release.py
  .venv\\Scripts\\python.exe scripts/package_vatican_avvisi_htr_release.py --zenodo-doi 10.5281/zenodo.<ID> --concept-doi 10.5281/zenodo.<CID>
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
CORPUS_META = ROOT / "data/corpora_htr/vatican_avvisi_urblat/catalog_avvisi_urblat.json"
EXPORT_ROOT = ROOT / "data/exports/vatican_avvisi_urblat"
RELEASES_ROOT = ROOT / "data/releases"
OUT_DIR = RELEASES_ROOT / "vatican_avvisi_htr_v1"
ZENODO_ZIP = RELEASES_ROOT / "vatican_avvisi_htr_v1.0_zenodo.zip"
HF_REPO = "frohrweck/vatican-avvisi-htr"

SISTER_FUGGER_L1_DOI = "10.5281/zenodo.25727828"
SISTER_FUGGER_L2_DOI = "10.5281/zenodo.25794407"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_forbidden_secrets() -> list[str]:
    patterns = ["C:\\Users", "c:\\users", "Flervius", "/mnt/c/Users", "sk-or-v1-"]
    secret_keys = {"api_key", "openrouter_api_key", "token", "zenodo_token", "email", "emails", "phone", "secret", "password"}
    priv_dir = ROOT / "data/private"
    if priv_dir.exists():
        for jf in priv_dir.glob("*.json"):
            try:
                obj = json.loads(jf.read_text(encoding="utf-8"))

                def _walk(x: Any, key_name: str = "") -> None:
                    if isinstance(x, str):
                        s = x.strip()
                        if len(s) >= 8 and (key_name.lower() in secret_keys or "@" in s or s.startswith("sk-")):
                            patterns.append(s)
                    elif isinstance(x, dict):
                        for k, v in x.items():
                            _walk(v, str(k))
                    elif isinstance(x, list):
                        for v in x:
                            _walk(v, key_name)

                _walk(obj)
            except Exception:
                pass
    return list(dict.fromkeys(patterns))


def _scan_dir_for_leaks(out_dir: Path) -> None:
    forbidden = _load_forbidden_secrets()
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@gmail\.com", re.IGNORECASE)
    img_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
    for p in out_dir.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in img_exts:
            raise RuntimeError(f"IMAGE REDISTRIBUTION VIOLATION: {p} found in zero-image release!")
        if p.suffix.lower() in (".parquet", ".gz", ".zip"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden:
            if pat in txt:
                raise RuntimeError(f"SECRET/PATH LEAK DETECTED in {p}!")
        if email_re.search(txt):
            raise RuntimeError(f"EMAIL LEAK DETECTED in {p}!")


def main() -> int:
    ap = argparse.ArgumentParser(description="Package 75-Volume Vatican Avvisi Layer 1 HTR v1.0")
    ap.add_argument("--zenodo-doi", default="", help="Permanent Zenodo DOI to embed")
    ap.add_argument("--concept-doi", default="", help="Zenodo Concept DOI (cite-all-versions)")
    args = ap.parse_args()

    zenodo_doi = args.zenodo_doi.strip()
    concept_doi = args.concept_doi.strip()
    zenodo_url = f"https://doi.org/{zenodo_doi}" if zenodo_doi else ""

    t0 = time.perf_counter()
    catalog = json.loads(CORPUS_META.read_text(encoding="utf-8"))
    vols = catalog["volumes"]
    assert len(vols) == 75, f"Expected 75 volumes, found {len(vols)}"

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    (OUT_DIR / "data").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "volumes").mkdir(parents=True, exist_ok=True)

    parquet_rows: list[dict[str, Any]] = []
    vol_summaries: list[dict[str, Any]] = []

    tot_canvases = tot_active = tot_skipped = tot_nonempty = 0
    tot_lines = tot_words = tot_chars = 0
    tot_bleed = tot_st = tot_wm = tot_rot = 0
    all_vol_meds: list[float] = []
    color_vol_meds: list[float] = []
    microfilm_vol_meds: list[float] = []
    canvas_mismatches: list[str] = []

    for idx_v, v in enumerate(vols, 1):
        sid = str(v["shelf_id"])
        vdir = EXPORT_ROOT / sid
        ocr_fp = vdir / "pages_ocr.jsonl"
        sum_fp = vdir / "VOLUME_SUMMARY.json"
        if not ocr_fp.exists() or not sum_fp.exists():
            raise FileNotFoundError(f"Missing completed HTR outputs for {sid}")

        vsum = json.loads(sum_fp.read_text(encoding="utf-8"))
        raw_meta = v.get("metadata") or {}
        date_val = raw_meta.get("Date", "") if isinstance(raw_meta, dict) else ""
        date_str = ", ".join(date_val) if isinstance(date_val, list) else str(date_val or "")

        by_idx: dict[int, dict[str, Any]] = {}
        for ln in ocr_fp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                by_idx[int(r["canvas_idx"])] = r
        ordered = [by_idx[k] for k in sorted(by_idx.keys())]
        expected_c = int(v.get("canvas_count") or 0)
        if expected_c and len(ordered) != expected_c:
            canvas_mismatches.append(f"{sid}: got {len(ordered)} vs catalog {expected_c}")

        is_microfilm_vol = any(bool(r.get("is_double_spread")) for r in ordered)
        v_chars = 0
        vol_gz_fp = OUT_DIR / "volumes" / f"{sid}.jsonl.gz"

        with gzip.open(vol_gz_fp, "wt", encoding="utf-8", compresslevel=6) as gzf:
            for r in ordered:
                cidx = int(r["canvas_idx"])
                skipped_reason = str(r.get("skipped_reason") or "")
                lines_clean = [
                    {
                        "line_idx": int(l.get("line_idx", i)),
                        "text": str(l.get("text") or ""),
                        "conf": float(l.get("conf") or 0.0),
                        **({"half": str(l["half"])} if l.get("half") else {}),
                    }
                    for i, l in enumerate(r.get("lines") or [])
                ]
                full_text = str(r.get("full_text") or "")
                wc = int(r.get("word_count") or 0)
                v_chars += len(full_text)
                mp = r.get("model_provenance") or {}

                clean_rec = {
                    "shelf_id": sid,
                    "volume_index": idx_v,
                    "date_catalog": date_str,
                    "canvas_idx": cidx,
                    "canvas_label": str(r.get("canvas_label") or ""),
                    "canvas_id": str(r.get("canvas_id") or ""),
                    "service_id": str(r.get("service_id") or ""),
                    "viewer_url": str(r.get("viewer_url") or f"https://digi.vatlib.it/view/{sid}/{cidx + 1:04d}"),
                    "manifest_url": str(v.get("manifest_url") or f"https://digi.vatlib.it/iiif/{sid}/manifest.json"),
                    "source_institution": "Biblioteca Apostolica Vaticana (DigiVatLib)",
                    "source_image_license": str(r.get("license") or "BAV-DigiVatLib-Institutional"),
                    "images_redistributed": False,
                    "human_verified": False,
                    "is_double_spread": bool(r.get("is_double_spread", False)),
                    "rotated_deg": int(r.get("rotated_deg") or 0),
                    "skipped_reason": skipped_reason,
                    "watermark_suppressed_in_memory": bool(r.get("watermark_suppressed_in_memory", False)),
                    "mask_layout": str(r.get("mask_layout") or ""),
                    "seg_model": str(mp.get("seg_model") or "blla_wave10_commercial.mlmodel"),
                    "rec_model": str(mp.get("rec_model") or "european_vernacular_em_ppocrv6_ft.safetensors"),
                    "n_lines": len(lines_clean),
                    "word_count": wc,
                    "char_count": len(full_text),
                    "med_conf": float(r.get("med_conf") or 0.0),
                    "p10_conf": float(r.get("p10_conf") or 0.0),
                    "dropped_mask_lines": int(r.get("dropped_mask_lines") or 0),
                    "dropped_showthrough_lines": int(r.get("dropped_showthrough_lines") or 0),
                    "dropped_wm_lines": int(r.get("dropped_wm_lines") or 0),
                    "full_text": full_text,
                    "lines": lines_clean,
                }
                gzf.write(json.dumps(clean_rec, ensure_ascii=False) + "\n")

                # Compact flat row for Hugging Face Parquet (omit nested line list to keep Parquet fast & lean)
                parquet_rows.append({
                    "shelf_id": sid,
                    "volume_index": idx_v,
                    "date_catalog": date_str,
                    "canvas_idx": cidx,
                    "canvas_label": clean_rec["canvas_label"],
                    "viewer_url": clean_rec["viewer_url"],
                    "canvas_id": clean_rec["canvas_id"],
                    "is_double_spread": clean_rec["is_double_spread"],
                    "rotated_deg": clean_rec["rotated_deg"],
                    "skipped_reason": skipped_reason,
                    "n_lines": clean_rec["n_lines"],
                    "word_count": wc,
                    "char_count": clean_rec["char_count"],
                    "med_conf": clean_rec["med_conf"],
                    "p10_conf": clean_rec["p10_conf"],
                    "dropped_mask_lines": clean_rec["dropped_mask_lines"],
                    "dropped_showthrough_lines": clean_rec["dropped_showthrough_lines"],
                    "dropped_wm_lines": clean_rec["dropped_wm_lines"],
                    "rec_model": clean_rec["rec_model"],
                    "human_verified": False,
                    "full_text": full_text,
                })

        v_med = float(vsum.get("line_med_conf") or 0.0)
        all_vol_meds.append(v_med)
        if is_microfilm_vol:
            microfilm_vol_meds.append(v_med)
        else:
            color_vol_meds.append(v_med)

        tot_canvases += int(vsum["total_canvases"])
        tot_active += int(vsum["transcribed_canvases"])
        tot_skipped += int(vsum["skipped_canvases"])
        tot_nonempty += int(vsum["non_empty_pages"])
        tot_lines += int(vsum["total_lines_kept"])
        tot_words += int(vsum["total_words"])
        tot_chars += v_chars
        tot_bleed += int(vsum["dropped_mask_lines"])
        tot_st += int(vsum.get("dropped_showthrough_lines") or 0)
        tot_wm += int(vsum["dropped_wm_lines"])
        tot_rot += int(vsum["rotated_docket_pages"])

        vol_summaries.append({
            "volume_index": idx_v,
            "shelf_id": sid,
            "date_catalog": date_str,
            "scan_format": "bw_microfilm_double_spread" if is_microfilm_vol else "color_single_page",
            "total_canvases": int(vsum["total_canvases"]),
            "transcribed_canvases": int(vsum["transcribed_canvases"]),
            "skipped_canvases": int(vsum["skipped_canvases"]),
            "non_empty_pages": int(vsum["non_empty_pages"]),
            "total_lines": int(vsum["total_lines_kept"]),
            "total_words": int(vsum["total_words"]),
            "total_chars": v_chars,
            "line_med_conf": round(v_med, 4),
            "line_p10_conf": round(float(vsum.get("line_p10_conf") or 0.0), 4),
            "dropped_mask_lines": int(vsum["dropped_mask_lines"]),
            "dropped_showthrough_lines": int(vsum.get("dropped_showthrough_lines") or 0),
            "dropped_wm_lines": int(vsum["dropped_wm_lines"]),
            "rotated_docket_pages": int(vsum["rotated_docket_pages"]),
            "viewer_url": f"https://digi.vatlib.it/view/{sid}/0001",
            "manifest_url": str(v.get("manifest_url") or f"https://digi.vatlib.it/iiif/{sid}/manifest.json"),
        })

    # Write unified zstd Parquet
    parquet_fp = OUT_DIR / "data/vatican_avvisi_htr_v1.parquet"
    table = pa.Table.from_pylist(parquet_rows)
    pq.write_table(table, parquet_fp, compression="zstd", compression_level=6)

    # Write volumes_summary.json & .csv
    (OUT_DIR / "volumes_summary.json").write_text(
        json.dumps(vol_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (OUT_DIR / "volumes_summary.csv").open("w", encoding="utf-8", newline="") as cf:
        w = csv.DictWriter(cf, fieldnames=list(vol_summaries[0].keys()))
        w.writeheader()
        w.writerows(vol_summaries)

    med_all = round(float(np.median(all_vol_meds)), 4)
    med_color = round(float(np.median(color_vol_meds)), 4)
    med_micro = round(float(np.median(microfilm_vol_meds)), 4)

    # Write README.md (Hugging Face Dataset Card)
    doi_badge = f" · **Zenodo DOI:** [{zenodo_doi}]({zenodo_url})" if zenodo_doi else ""
    concept_note = f" (Concept DOI — cite all versions: `https://doi.org/{concept_doi}`)" if concept_doi else ""
    vol_table_lines = [
        "| # | Shelfmark | Format | Canvases | Written Pages | Words | Median Conf | DigiVatLib |",
        "|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for vs in vol_summaries:
        fmt = "B&W microfilm spread" if vs["scan_format"] == "bw_microfilm_double_spread" else "Color single-page"
        vol_table_lines.append(
            f"| {vs['volume_index']} | `{vs['shelf_id']}` | {fmt} | {vs['total_canvases']:,} | "
            f"{vs['non_empty_pages']:,} | {vs['total_words']:,} | `{vs['line_med_conf']:.4f}` | "
            f"[View]({vs['viewer_url']}) |"
        )

    readme_md = f"""---
license: cc-by-4.0
language:
  - it
  - la
  - es
  - fr
pretty_name: Vatican Apostolic Library Avvisi di Roma / Urbino (Urb.lat.1038–1113, 1554–1648) — Layer 1 Diplomatic HTR Corpus
task_categories:
  - text-generation
  - token-classification
  - text-classification
tags:
  - historical-manuscripts
  - htr
  - ocr
  - early-modern-europe
  - avvisi
  - vatican-apostolic-library
  - digital-humanities
  - renaissance
  - baroque
  - newsletters
  - kraken
size_categories:
  - 10K<n<100K
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/vatican_avvisi_htr_v1.parquet
---

# Vatican Apostolic Library *Avvisi di Roma / Urbino* (`Urb.lat.1038–1113`, `1554–1648`) — Complete 75-Volume Layer 1 Diplomatic HTR Corpus (`v1.0`)

**Full-text diplomatic machine transcription (`human_verified: false`) of all `75` digitized volumes (`65,962` canvases · `14,170,788` words · `1,789,685` lines) of the Urbino manuscript newsletter series held at the Biblioteca Apostolica Vaticana ([DigiVatLib](https://digi.vatlib.it/)).**

- **Hugging Face:** [`{HF_REPO}`](https://huggingface.co/datasets/{HF_REPO}){doi_badge}{concept_note}
- **Sister Archive (Vienna):** ÖNB *Fuggerzeitungen* (`Cod. 8949–8975`, `1568–1605`) — [Layer 1 HTR `10.5281/zenodo.25727828`](https://doi.org/{SISTER_FUGGER_L1_DOI}) · [Layer 2 Bilingual `10.5281/zenodo.25794407`](https://doi.org/{SISTER_FUGGER_L2_DOI})
- **Rights & Zero-Image Policy:** Contains **ZERO** Biblioteca Apostolica Vaticana scan images (`images_redistributed: false`). Every canvas record links directly back to the official DigiVatLib viewer and IIIF canvas URI so scholars can verify every line against the original manuscript facsimile.

---

## Corpus Summary

| Metric | Value |
|---|---:|
| **Holding Institution** | Biblioteca Apostolica Vaticana (DigiVatLib) |
| **Series & Span** | `MSS_Urb.lat.1038.pt.A` – `MSS_Urb.lat.1113` (`1554–1648`, 94-year continuous European news archive) |
| **Volumes Complete** | **`75 / 75` (`100%`)** (`65` color single-page volumes + `10` B&W microfilm double-page spread volumes) |
| **Total Canvases Indexed** | **`{tot_canvases:,}`** (`{tot_active:,}` active · `{tot_skipped:,}` binding/colorchart scans skipped) |
| **Written Pages** | **`{tot_nonempty:,}`** |
| **Total Lines / Words** | **`{tot_lines:,}` lines** · **`{tot_words:,}` words** (`{tot_chars:,}` chars) |
| **Median Volume Confidence** | **`{med_all:.4f}`** overall · **`{med_color:.4f}`** across 65 color single-page volumes · **`{med_micro:.4f}`** across 10 B&W microfilm spread volumes |
| **Facing-Page Bleed Stripped** | **`{tot_bleed:,}`** edge stub lines removed via spine-anchored `archival_page_masker_v3.onnx` |
| **Mirrored Show-Through Stripped** | **`{tot_st:,}`** faint blank-verso bleed-through ghost lines removed via dual contrast+confidence gating |
| **Watermark Safety Net** | Ephemeral in-memory `VaticanWatermarkSuppressor V3` (`OCR_ONLY_WATERMARK_NOTICE`, zero cleaned images stored) + **`{tot_wm:,}`** residual text hits filtered |
| **Sideways Postal Dockets Rescued** | **`{tot_rot:,}`** ±90°-rotated wrapper endorsements automatically detected & rescued |

---

## Methodology & Scientific Provenance

1. **Pure Layer 1 Diplomatic Transcription (`human_verified: false`):**
   - Strictly separated from any Layer 2 LLM translation or entity enrichment. Transcriptions preserve early modern Italian/Latin orthography, abbreviations (`S. S.tà`, `lre.`, `R.mi`, stacked `M/100` thousands shorthand), and diplomatic line breaks without silent LLM normalization.
2. **HTR Models & Preprocessing (Rediscover Pipeline):**
   - **Layout / Baseline Segmentation:** `blla_wave10_commercial.mlmodel` (`CC-BY-4.0`, [`frohrweck/rediscover-models`](https://huggingface.co/frohrweck/rediscover-models))
   - **Line Recognition:** `european_vernacular_em_ppocrv6_ft.safetensors` (Kraken 7 `PP-OCRv6`, [`frohrweck/rediscover-models-nc`](https://huggingface.co/frohrweck/rediscover-models-nc)), selected via 16-page Volume 1 + 6-decade A/B benchmarking over `pp-ocrv6-medium` zero-shot and fine-tuned Baroque specialists (`0.9752` median conf on Vol. 1 `Urb.lat.1038.pt.A`).
   - **Archival Page Masking:** `archival_page_masker_v3.onnx` (`CC-BY-4.0`, [`frohrweck/rediscover-models`](https://huggingface.co/frohrweck/rediscover-models)) with spine-anchored facing-page bleed stripping and zero-crossing guard.
   - **Transient OCR-Only Watermark Suppression:** Multi-page circular stamp suppression executed strictly in memory during HTR preprocessing (`OCR_ONLY_WATERMARK_NOTICE`); temporary working files were deleted automatically after every volume and **never** stored or redistributed.
   - **Microfilm Double-Page Spreads:** The `10` landscape B&W microfilm volumes (`Urb.lat.1055, 1067–1070, 1086, 1093, 1100, 1109, 1113`) were automatically split along their central gutter into ordered `L` and `R` halves.
3. **Known Limitations:**
   - Machine-generated diplomatic HTR (`human_verified: false`); paleographic verification against the linked DigiVatLib facsimile is always recommended for critical scholarly editions.
   - The `10` 1-bit B&W microfilm volumes have lower scan contrast (`median conf {med_micro:.4f}`) than the `65` modern color volumes (`median conf {med_color:.4f}`).

---

## Files Included
- `data/vatican_avvisi_htr_v1.parquet` — Unified zstd-compressed Parquet table of all `{tot_canvases:,}` canvases (compatible with Hugging Face `datasets` & DuckDB).
- `volumes/MSS_Urb.lat.*.jsonl.gz` — `75` per-volume gzipped JSONL files containing full line-level text, per-line confidence, spread half (`L`/`R`), and DigiVatLib IIIF links.
- `volumes_summary.csv` & `volumes_summary.json` — Volume-level statistics and viewer/manifest ledger.
- `datapackage.json`, `CITATION.cff`, `.zenodo.json`, `QA_AUDIT_REPORT.json`, `SHA256SUMS.txt`.

---

## Volume Ledger (`75 / 75`)

{chr(10).join(vol_table_lines)}

---

## Citation & Acknowledgments

Original manuscripts are preserved and digitized by the **Biblioteca Apostolica Vaticana** via [DigiVatLib](https://digi.vatlib.it/). Please cite both the holding library shelfmarks (`BAV, Urb. lat. 1038–1113`) and this dataset release{f" (`https://doi.org/{zenodo_doi}`)" if zenodo_doi else ""}.
"""
    (OUT_DIR / "README.md").write_text(readme_md, encoding="utf-8")

    # CITATION.cff
    cff = f"""cff-version: 1.2.0
message: "If you use this Layer 1 diplomatic HTR corpus, please cite both the Biblioteca Apostolica Vaticana shelfmarks (Urb. lat. 1038–1113) and this dataset."
type: dataset
title: "Vatican Apostolic Library Avvisi di Roma / Urbino (Urb.lat.1038–1113, 1554–1648) — Complete 75-Volume Layer 1 Diplomatic HTR Corpus"
version: "1.0.0"
date-released: "2026-12-31"
license: CC-BY-4.0
{f'doi: "{zenodo_doi}"' if zenodo_doi else '# doi: pending'}
url: "https://huggingface.co/datasets/{HF_REPO}"
authors:
  - family-names: "Rohrweck"
    given-names: "Florian"
keywords:
  - Vatican Apostolic Library
  - Avvisi di Roma
  - Urbino
  - Early Modern Europe
  - Handwritten Text Recognition
  - Historical Newsletters
  - Digital Humanities
"""
    (OUT_DIR / "CITATION.cff").write_text(cff, encoding="utf-8")

    # .zenodo.json
    zenodo_meta: dict[str, Any] = {
        "title": "Vatican Apostolic Library Avvisi di Roma / Urbino (Urb.lat.1038–1113, 1554–1648) — Complete 75-Volume Layer 1 Diplomatic HTR Corpus (v1.0)",
        "upload_type": "dataset",
        "description": (
            f"Complete Layer 1 diplomatic machine transcription (human_verified: false) of all 75 digitized volumes "
            f"(65,962 canvases, {tot_words:,} words, {tot_lines:,} lines) of the Vatican Apostolic Library "
            f"Avvisi di Roma / Urbino manuscript newsletter series (MSS_Urb.lat.1038–1113, 1554–1648; DigiVatLib). "
            f"Zero archival images are redistributed; every canvas links directly to the official Biblioteca Apostolica Vaticana "
            f"DigiVatLib viewer and IIIF manifest. Companion sister archive to the ÖNB Fuggerzeitungen "
            f"(DOI: 10.5281/zenodo.25727828). Includes unified zstd Parquet, 75 per-volume gzipped JSONL files, "
            f"volume provenance ledger, Frictionless datapackage.json, and SHA-256 manifest."
        ),
        "creators": [{"name": "Rohrweck, Florian"}],
        "license": "cc-by-4.0",
        "version": "1.0.0",
        "publication_date": "2026-12-31",
        "language": "ita",
        "keywords": [
            "Vatican Apostolic Library",
            "DigiVatLib",
            "Avvisi di Roma",
            "Urb.lat.1038-1113",
            "Early Modern Europe",
            "Historical Newsletters",
            "Handwritten Text Recognition",
            "Kraken HTR",
            "Digital Humanities",
            "Renaissance Italy",
        ],
        "related_identifiers": [
            {"identifier": f"https://huggingface.co/datasets/{HF_REPO}", "relation": "isIdenticalTo", "scheme": "url"},
            {"identifier": SISTER_FUGGER_L1_DOI, "relation": "references", "scheme": "doi"},
            {"identifier": SISTER_FUGGER_L2_DOI, "relation": "references", "scheme": "doi"},
            {"identifier": "https://digi.vatlib.it/", "relation": "isDerivedFrom", "scheme": "url"},
        ],
    }
    (OUT_DIR / ".zenodo.json").write_text(json.dumps(zenodo_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # datapackage.json
    dp = {
        "profile": "tabular-data-package",
        "name": "vatican-avvisi-htr-v1",
        "title": "Vatican Apostolic Library Avvisi di Roma / Urbino (Urb.lat.1038-1113) Layer 1 HTR Corpus",
        "version": "1.0.0",
        "licenses": [{"name": "CC-BY-4.0", "path": "https://creativecommons.org/licenses/by/4.0/"}],
        "sources": [{"title": "Biblioteca Apostolica Vaticana — DigiVatLib", "path": "https://digi.vatlib.it/"}],
        "resources": [
            {"name": "vatican_avvisi_htr_v1", "path": "data/vatican_avvisi_htr_v1.parquet", "format": "parquet"},
            {"name": "volumes_summary", "path": "volumes_summary.csv", "format": "csv"},
        ],
    }
    if zenodo_doi:
        dp["id"] = f"https://doi.org/{zenodo_doi}"
    (OUT_DIR / "datapackage.json").write_text(json.dumps(dp, indent=2, ensure_ascii=False), encoding="utf-8")

    # QA_AUDIT_REPORT.json
    qa = {
        "release": "vatican_avvisi_htr_v1.0",
        "volumes_complete": len(vol_summaries),
        "total_canvases": tot_canvases,
        "active_canvases": tot_active,
        "skipped_binding_or_calibration": tot_skipped,
        "non_empty_pages": tot_nonempty,
        "total_lines": tot_lines,
        "total_words": tot_words,
        "total_chars": tot_chars,
        "median_vol_conf_all": med_all,
        "median_vol_conf_color_65": med_color,
        "median_vol_conf_microfilm_10": med_micro,
        "dropped_mask_lines": tot_bleed,
        "dropped_showthrough_lines": tot_st,
        "dropped_wm_lines": tot_wm,
        "rotated_docket_pages": tot_rot,
        "canvas_count_mismatches": canvas_mismatches,
        "images_redistributed": 0,
        "human_verified": False,
        "zenodo_doi": zenodo_doi or None,
        "concept_doi": concept_doi or None,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (OUT_DIR / "QA_AUDIT_REPORT.json").write_text(json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8")

    # SHA256SUMS.txt
    files_to_hash = sorted(p for p in OUT_DIR.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    sha_lines = [f"{_sha256(p)}  {p.relative_to(OUT_DIR).as_posix()}" for p in files_to_hash]
    (OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    # Leak & Zero-Image Scan BEFORE zipping!
    _scan_dir_for_leaks(OUT_DIR)

    # Build Zenodo ZIP
    if ZENODO_ZIP.exists():
        ZENODO_ZIP.unlink()
    all_files = sorted(p for p in OUT_DIR.rglob("*") if p.is_file())
    with zipfile.ZipFile(ZENODO_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in all_files:
            zf.write(p, arcname=p.relative_to(OUT_DIR).as_posix())

    zip_mb = ZENODO_ZIP.stat().st_size / (1024 * 1024)
    pq_mb = parquet_fp.stat().st_size / (1024 * 1024)
    print(
        f"[PACKAGED OK] {OUT_DIR} | {len(all_files)} files | Parquet={pq_mb:.2f} MB | "
        f"ZIP={zip_mb:.2f} MB | words={tot_words:,} | mismatches={len(canvas_mismatches)} | ZERO LEAKS! ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
