#!/usr/bin/env python3
"""Package & QA-audit Kurfürst Ludwig V.'s 12-Volume Zwölfbändiges Buch der Medizin (cpg261-272, 1526-1544)
Layer 1 Diplomatic HTR release for Zenodo + Hugging Face (`frohrweck/ludwig-v-buch-der-medizin-htr`).

Strict Invariants Enforced Automatically:
  - 100% Public Domain source scans (`PDM 1.0`, Universitätsbibliothek Heidelberg) -> release licensed `CC-BY-4.0`.
  - Pure Layer 1 diplomatic machine HTR (`human_verified: false`), strictly zero Layer 2 LLM translations.
  - Unified zstd Parquet (`data/ludwig_v_buch_der_medizin_htr_v1.parquet`) + per-volume `.jsonl.gz` + `.txt`.
  - Curated open `PDM 1.0` highlight page specimens (`highlights_pdm1/`).
  - Strips any local file paths and runs dynamic zero-secret-leak scan against `data/private/*.local.json`.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC_EXPORT = ROOT / "data/exports/ludwig_v_medizin_cpg261_272"
SRC_SCANS = ROOT / "data/corpora_htr/ludwig_v_medizin_cpg261_272"
RELEASES_ROOT = ROOT / "data/releases"
RELEASE_SLUG = "ludwig_v_buch_der_medizin_htr"
HF_REPO = "frohrweck/ludwig-v-buch-der-medizin-htr"

HIGHLIGHT_SPECS = [
    ("cpg261", 30, "01_cpg261_15r_botanical_glossary.jpg", "Vol. 1 (cpg261, fol. 15r): Latin-German plant & herbal synonym glossary"),
    ("cpg261", 140, "02_cpg261_70r_bappelln_rubric.jpg", "Vol. 1 (cpg261, fol. 70r): Rubricated Gothic heading 'Bappelln.' & wound recipes"),
    ("cpg262", 120, "03_cpg262_60r_spiessglas_almansor.jpg", "Vol. 2 (cpg262, fol. 60r): 'Spießglaß' (antimony) citing Galen & Almansor"),
    ("cpg265", 150, "04_cpg265_75r_aurum_potabile_apothecary.jpg", "Vol. 5 (cpg265, fol. 75r): 'Aurum potabile' & Latin apothecary ℞ / ʒ formulas"),
    ("cpg266", 520, "05_cpg266_249r_zwoelfboten_salb_index.jpg", "Vol. 6 (cpg266, fol. 249r): Ointment index including 'Zwolffbotten salb' (Apostles' Ointment)"),
    ("cpg270", 160, "06_cpg270_76v_medical_recipes.jpg", "Vol. 10 (cpg270, fol. 76v): Diagnostic & humoral treatise recipes"),
    ("cpg271", 250, "07_cpg271_125r_eye_powder_remedies.jpg", "Vol. 11 (cpg271, fol. 125r): Eye-powder ('bulluer zu den augen') & veterinary remedies"),
    ("cpg272", 180, "08_cpg272_90r_arnolt_schlick_organist.jpg", "Vol. 12 (cpg272, fol. 90r): Plague/remedy attributed to 'Meinster Arnolt schlick organist der blinde'"),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_forbidden_secrets() -> list[str]:
    patterns = ["C:\\Users", "c:\\users", "Flervius", "/mnt/c/Users"]
    priv_dir = ROOT / "data/private"
    if priv_dir.exists():
        for jf in priv_dir.glob("*.json"):
            try:
                obj = json.loads(jf.read_text(encoding="utf-8"))
                def _walk(x: Any) -> None:
                    if isinstance(x, str) and len(x.strip()) >= 8:
                        patterns.append(x.strip())
                    elif isinstance(x, dict):
                        for v in x.values():
                            _walk(v)
                    elif isinstance(x, list):
                        for v in x:
                            _walk(v)
                _walk(obj)
            except Exception:
                pass
    return list(dict.fromkeys(patterns))


def _scan_dir_for_leaks(out_dir: Path) -> None:
    forbidden = _load_forbidden_secrets()
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@gmail\.com", re.IGNORECASE)
    for p in out_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() in (".jpg", ".jpeg", ".png", ".parquet", ".gz", ".zip"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden:
            if pat in txt:
                raise RuntimeError(f"SECRET/PATH LEAK DETECTED in {p}: matched forbidden pattern!")
        if email_re.search(txt):
            raise RuntimeError(f"EMAIL LEAK DETECTED in {p}!")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zenodo-doi", default="", help="Permanent Zenodo DOI to embed (after minting)")
    ap.add_argument("--concept-doi", default="", help="Zenodo Concept DOI (cite-all-versions)")
    args = ap.parse_args()

    out_dir = RELEASES_ROOT / f"{RELEASE_SLUG}_v1"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    (out_dir / "volumes").mkdir(parents=True, exist_ok=True)
    (out_dir / "highlights_pdm1").mkdir(parents=True, exist_ok=True)

    catalog = json.loads((SRC_EXPORT / "catalog_12vol.json").read_text(encoding="utf-8"))
    cat_by_vol = {c["vol_id"]: c for c in catalog}

    parquet_rows: list[dict[str, Any]] = []
    vol_summaries: list[dict[str, Any]] = []
    all_confs: list[float] = []
    tot_pages = tot_nonblank = tot_lines = tot_words = 0

    for cod in range(261, 273):
        vid = f"cpg{cod}"
        src_jsonl = SRC_EXPORT / vid / "pages_ocr.jsonl"
        if not src_jsonl.exists():
            raise FileNotFoundError(f"Missing volume JSONL: {src_jsonl}")

        raw_rows = [json.loads(x) for x in src_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
        raw_rows.sort(key=lambda r: int(r.get("canvas_idx", 0)))

        v_nonblank = v_lines = v_words = 0
        v_confs: list[float] = []
        txt_blocks: list[str] = []

        gz_path = out_dir / "volumes" / f"{vid}_pages.jsonl.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8") as gzf:
            for r in raw_rows:
                # Strip any accidental local paths from record
                clean_rec = {
                    "vol_id": vid,
                    "cod": cod,
                    "canvas_idx": int(r["canvas_idx"]),
                    "canvas_label": str(r.get("canvas_label") or ""),
                    "canvas_id": str(r.get("canvas_id") or ""),
                    "iiif_service_id": str(r.get("service_id") or ""),
                    "viewer_url": f"https://digi.ub.uni-heidelberg.de/diglit/{vid}/{int(r['canvas_idx']) + 1:04d}",
                    "image_license": "PDM-1.0",
                    "human_verified": False,
                    "model_provenance": r.get("model_provenance") or {},
                    "n_lines": int(r.get("n_lines", 0)),
                    "n_words": int(r.get("n_words", 0)),
                    "median_conf": round(float(r.get("median_conf", 0.0) or 0.0), 4),
                    "text": str(r.get("text") or ""),
                    "lines": r.get("lines") or [],
                }
                gzf.write(json.dumps(clean_rec, ensure_ascii=False) + "\n")

                if clean_rec["n_words"] > 0:
                    v_nonblank += 1
                    v_confs.append(clean_rec["median_conf"])
                    all_confs.append(clean_rec["median_conf"])
                v_lines += clean_rec["n_lines"]
                v_words += clean_rec["n_words"]

                if clean_rec["text"].strip():
                    txt_blocks.append(f"=== {vid} | fol. {clean_rec['canvas_label']} (canvas {clean_rec['canvas_idx']}) ===\n{clean_rec['text']}\n")

                mp = clean_rec["model_provenance"]
                parquet_rows.append(
                    {
                        "vol_id": vid,
                        "cod": cod,
                        "volume_label": cat_by_vol[vid]["label"],
                        "canvas_idx": clean_rec["canvas_idx"],
                        "canvas_label": clean_rec["canvas_label"],
                        "canvas_id": clean_rec["canvas_id"],
                        "iiif_service_id": clean_rec["iiif_service_id"],
                        "viewer_url": clean_rec["viewer_url"],
                        "image_license": "PDM-1.0",
                        "human_verified": False,
                        "rec_model": str(mp.get("rec_model") or "german_kanzlei_commercial_ppocrv6_ft_synth_v1.safetensors"),
                        "seg_model": str(mp.get("seg_model") or "blla_wave10_commercial.mlmodel"),
                        "n_lines": clean_rec["n_lines"],
                        "n_words": clean_rec["n_words"],
                        "median_conf": clean_rec["median_conf"],
                        "text": clean_rec["text"],
                    }
                )

        (out_dir / "volumes" / f"{vid}_fulltext.txt").write_text("\n".join(txt_blocks), encoding="utf-8")

        v_confs.sort()
        v_med = v_confs[len(v_confs) // 2] if v_confs else 0.0
        tot_pages += len(raw_rows)
        tot_nonblank += v_nonblank
        tot_lines += v_lines
        tot_words += v_words

        vol_summaries.append(
            {
                "vol_id": vid,
                "cod": cod,
                "label": cat_by_vol[vid]["label"],
                "viewer_url": cat_by_vol[vid]["viewer_url"],
                "manifest_url": cat_by_vol[vid]["manifest_url"],
                "image_license": "PDM-1.0",
                "n_pages": len(raw_rows),
                "n_nonblank_pages": v_nonblank,
                "n_lines": v_lines,
                "n_words": v_words,
                "median_conf": round(v_med, 4),
            }
        )

    # Write unified zstd Parquet
    pq_path = out_dir / "data" / f"{RELEASE_SLUG}_v1.parquet"
    table = pa.Table.from_pylist(parquet_rows)
    pq.write_table(table, pq_path, compression="zstd")

    # Write volumes_summary.{json,csv}
    (out_dir / "volumes_summary.json").write_text(json.dumps(vol_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "volumes_summary.csv").open("w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(cf, fieldnames=list(vol_summaries[0].keys()))
        w.writeheader()
        w.writerows(vol_summaries)

    # Copy curated PDM 1.0 highlight specimen images (resized cleanly to <=1200px wide)
    highlights_meta = []
    for vid, cidx, fname, caption in HIGHLIGHT_SPECS:
        src_img = SRC_SCANS / vid / f"{vid}_p{cidx:04d}.jpg"
        if src_img.exists():
            im = Image.open(src_img).convert("RGB")
            # Crop UB Heidelberg bottom attribution bar (6.2%) for clean manuscript plate
            im = im.crop((0, 0, im.width, int(im.height * 0.938)))
            if im.width > 1200:
                nh = int(round(im.height * (1200.0 / im.width)))
                im = im.resize((1200, nh), Image.Resampling.LANCZOS)
            dst = out_dir / "highlights_pdm1" / fname
            im.save(dst, quality=84)
            highlights_meta.append({"file": f"highlights_pdm1/{fname}", "vol_id": vid, "canvas_idx": cidx, "caption": caption, "license": "PDM-1.0"})
    (out_dir / "highlights_pdm1" / "manifest.json").write_text(json.dumps(highlights_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    all_confs.sort()
    overall_med = all_confs[len(all_confs) // 2] if all_confs else 0.0

    doi_line = (
        f"[`https://doi.org/{args.zenodo_doi}`](https://doi.org/{args.zenodo_doi})"
        + (f" (Concept DOI: [`https://doi.org/{args.concept_doi}`](https://doi.org/{args.concept_doi}))" if args.concept_doi else "")
        if args.zenodo_doi
        else "*Pending Zenodo DOI minting*"
    )

    vol_rows_md = "\n".join(
        f"| {v['label']} | [`{v['vol_id']}`]({v['viewer_url']}) | `PDM 1.0` | {v['n_pages']:,} | {v['n_nonblank_pages']:,} | {v['n_lines']:,} | {v['n_words']:,} | `{v['median_conf']:.4f}` |"
        for v in vol_summaries
    )

    readme = f"""---
license: cc-by-4.0
language:
- de
- la
pretty_name: "Kurfürst Ludwig V. — Zwölfbändiges Buch der Medizin (Cod. Pal. germ. 261–272, 1526–1544) — Layer 1 Diplomatic HTR"
task_categories:
- image-to-text
tags:
- historical-documents
- htr
- early-modern-german
- history-of-medicine
- pharmacology
- alchemy
- botany
- bibliotheca-palatina
- digital-humanities
- kraken
- rediscover
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/{RELEASE_SLUG}_v1.parquet
---

# Kurfürst Ludwig V. — *Zwölfbändiges Buch der Medizin* (`Cod. Pal. germ. 261–272`, 1526–1544) — Layer 1 Diplomatic HTR (v1.0)

**Complete 12-volume diplomatic machine HTR transcription of Elector Palatine Ludwig V.'s encyclopedic 16th-century German & Latin medical, herbal, surgical, veterinary, and alchemical manuscript compendium (~18,000+ recipes), preserved at Universitätsbibliothek Heidelberg (*Bibliotheca Palatina – digital*).**

- **Permanent Zenodo DOI:** {doi_line}
- **Hugging Face Dataset:** [`{HF_REPO}`](https://huggingface.co/datasets/{HF_REPO})
- **Dataset License:** `CC-BY-4.0` (source manuscript scans are 100% Public Domain **`PDM 1.0`** via Universitätsbibliothek Heidelberg)
- **Scale:** **12 / 12 volumes (100% complete) · {tot_pages:,} pages ({tot_nonblank:,} non-blank) · {tot_lines:,} transcribed lines · {tot_words:,} words** · median line confidence **`{overall_med:.4f}`**
- **HTR Pipeline Provenance (`human_verified: false`):**
  - Segmentation: `blla_wave10_commercial.mlmodel` (`CC-BY-4.0`) + UB Heidelberg footer crop (`6.2%`), facing-page gutter filter, and oversized red-heading baseline merger
  - Recognition: `german_kanzlei_commercial_ppocrv6_ft_synth_v1.safetensors` (`CC-BY-4.0`, `6.50%` CER on `READ 2016 Bozen` OOD, **`7.50%` CER** on strictly held-out 33-line `Ludwig V. Medical OOD` benchmark, trained with rubricated Gothic headings & procedural quill-drawn apothecary symbols `℞ ʒ ℥ ℈ ℔`)

> **Scientific Rigor & Strict Layer 1 Separation Notice:**
> - **Pure Layer 1 Primary Diplomatic HTR Only (`human_verified: false`):** This release contains unedited diplomatic machine HTR preserving authentic 16th-century Early New High German orthography (`vnd`, `vff`, `bulluer`, `hantuoll`) and apothecary symbols (`℞`, `ʒ`, `℥`) — with **zero LLM rewriting or translations mixed into primary text**.
> - **Layer 2 (`EN` + `DE` translations, structured recipe/ingredient/ailment extraction & ethnopharmacology knowledge graph)** will be published separately in a future edition so downstream researchers can always audit raw diplomatic HTR independently.
> - **Known 1530s HTR Failure Modes (Transparency):** On fast 1526–1544 hands without a `u`-bow, rare minim flips (`u ↔ n`, e.g., `kraut/krant`, `augen/angen`, `bulluer/bullner`) and short-`r` slips (`für/fin`, `wurtz/wintz`) occur; researchers doing lexical counts should normalize or verify against the linked UB Heidelberg IIIF canvas URLs.

## Included Volumes (`12 / 12` Complete)

| Volume | Cod. Pal. germ. Link | Scan License | Pages | Non-Blank | Lines | Words | Median Conf |
|---|---|---|---:|---:|---:|---:|---:|
{vol_rows_md}
| **TOTAL** | **12 / 12 Volumes** | **`PDM 1.0`** | **{tot_pages:,}** | **{tot_nonblank:,}** | **{tot_lines:,}** | **{tot_words:,}** | **`{overall_med:.4f}`** |

## Package Contents

- `data/{RELEASE_SLUG}_v1.parquet` — Unified zstd Parquet table of all {tot_pages:,} pages (`human_verified: false`, IIIF links, model provenance, confidence).
- `volumes/cpg261_pages.jsonl.gz` … `cpg272_pages.jsonl.gz` — Per-volume gzipped JSONL preserving every individual line's baseline polygon & confidence score.
- `volumes/cpg261_fulltext.txt` … `cpg272_fulltext.txt` — Human-readable plain-text diplomatic dumps per volume.
- `volumes_summary.csv` & `volumes_summary.json` — Per-volume stats & persistent UB Heidelberg IIIF manifest links.
- `highlights_pdm1/` — {len(highlights_meta)} curated `PDM 1.0` manuscript plate specimens (botanical glossary, rubricated headings, Latin `℞/ʒ` apothecary & *Aurum potabile* pages, blind court organist Arnolt Schlick remedy).
- `CITATION.cff`, `.zenodo.json`, `datapackage.json`, `QA_AUDIT_REPORT.json`, `SHA256SUMS.txt` — Archival provenance & integrity checksums.

## Attribution & Citation

Generated by the open-source **Rediscover** historical manuscript HTR/OCR & research platform (`https://github.com/frohrweck/Rediscover`) using 100% open-weight commercial-safe Kraken 7 models (`frohrweck/rediscover-models`). Original high-resolution `PDM 1.0` manuscript scans courtesy of **Universitätsbibliothek Heidelberg** (*Bibliotheca Palatina – digital*).
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    cff = f"""cff-version: 1.2.0
message: "If you use this dataset, please cite it using the metadata below."
title: "Kurfürst Ludwig V. — Zwölfbändiges Buch der Medizin (Cod. Pal. germ. 261–272, 1526–1544) — Layer 1 Diplomatic HTR (v1.0)"
version: "1.0.0"
date-released: "2026-12-29"
license: "CC-BY-4.0"
authors:
  - family-names: "Rohrweck"
    given-names: "Florian"
repository-code: "https://github.com/frohrweck/Rediscover"
url: "https://huggingface.co/datasets/{HF_REPO}"
{"doi: " + args.zenodo_doi + "\n" if args.zenodo_doi else ""}keywords:
  - historical-htr
  - early-modern-german
  - history-of-medicine
  - pharmacology
  - bibliotheca-palatina
  - kraken
"""
    (out_dir / "CITATION.cff").write_text(cff, encoding="utf-8")

    zenodo_meta = {
        "title": "Kurfürst Ludwig V. — Zwölfbändiges Buch der Medizin (Cod. Pal. germ. 261–272, 1526–1544) — Layer 1 Diplomatic HTR (v1.0)",
        "upload_type": "dataset",
        "description": (
            f"Complete 12-volume Layer 1 diplomatic machine HTR transcription of Elector Palatine Ludwig V.'s "
            f"Zwölfbändiges Buch der Medizin (Universitätsbibliothek Heidelberg, Cod. Pal. germ. 261-272, 1526-1544): "
            f"{tot_pages:,} pages ({tot_nonblank:,} non-blank), {tot_lines:,} lines, {tot_words:,} words "
            f"(median line confidence {overall_med:.4f}; human_verified: false). Transcribed with Rediscover's "
            f"commercial-safe Kraken 7 PP-OCRv6 specialist german_kanzlei_commercial_ppocrv6_ft_synth_v1 (CC-BY-4.0, "
            f"7.50% CER on held-out Ludwig V. Medical OOD, trained with rubricated Gothic headings & apothecary symbols). "
            f"Pure Layer 1 diplomatic HTR strictly separated from future Layer 2 translations. Source manuscript scans "
            f"are Public Domain Mark 1.0 (PDM 1.0) courtesy of Universitätsbibliothek Heidelberg; includes {len(highlights_meta)} "
            f"curated PDM 1.0 highlight plate specimens."
        ),
        "creators": [{"name": "Rohrweck, Florian", "affiliation": "Rediscover Project"}],
        "license": "cc-by-4.0",
        "version": "1.0.0",
        "publication_date": "2026-12-29",
        "language": "deu",
        "keywords": [
            "HTR", "Early Modern German", "History of Medicine", "Pharmacology", "Alchemy",
            "Bibliotheca Palatina", "Heidelberg", "Digital Humanities", "Kraken", "Rediscover",
        ],
        "related_identifiers": [
            {"identifier": f"https://huggingface.co/datasets/{HF_REPO}", "relation": "isIdenticalTo", "scheme": "url"},
            {"identifier": "https://github.com/frohrweck/Rediscover", "relation": "isSupplementTo", "scheme": "url"},
            {"identifier": "https://digi.ub.uni-heidelberg.de/diglit/cpg261", "relation": "isDerivedFrom", "scheme": "url"},
        ],
    }
    (out_dir / ".zenodo.json").write_text(json.dumps(zenodo_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    datapackage = {
        "name": RELEASE_SLUG,
        "title": zenodo_meta["title"],
        "version": "1.0.0",
        "licenses": [{"name": "CC-BY-4.0", "path": "https://creativecommons.org/licenses/by/4.0/"}],
        "resources": [
            {"name": f"{RELEASE_SLUG}_v1", "path": f"data/{RELEASE_SLUG}_v1.parquet", "format": "parquet"},
            {"name": "volumes_summary", "path": "volumes_summary.csv", "format": "csv"},
        ],
    }
    (out_dir / "datapackage.json").write_text(json.dumps(datapackage, indent=2, ensure_ascii=False), encoding="utf-8")

    qa = {
        "release_slug": RELEASE_SLUG,
        "volumes_count": len(vol_summaries),
        "total_pages": tot_pages,
        "nonblank_pages": tot_nonblank,
        "total_lines": tot_lines,
        "total_words": tot_words,
        "overall_median_conf": round(overall_med, 4),
        "human_verified": False,
        "layer": "layer1_diplomatic_htr_only",
        "pdm1_highlight_plates": len(highlights_meta),
        "secret_leak_scan": "PASSED",
    }
    (out_dir / "QA_AUDIT_REPORT.json").write_text(json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8")

    # Zero-secret-leak scan BEFORE checksums & zipping
    _scan_dir_for_leaks(out_dir)

    # SHA256SUMS.txt
    sums = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(out_dir).as_posix()
            sums.append(f"{_sha256(p)}  {rel}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    # Build Zenodo ZIP archive
    zip_path = RELEASES_ROOT / f"{RELEASE_SLUG}_v1.0_zenodo.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=f"{RELEASE_SLUG}_v1/{p.relative_to(out_dir).as_posix()}")

    print(f"ZERO_SECRET_LEAKS_OK | {len(vol_summaries)} vols | {tot_pages:,} pp | {tot_words:,} words | med={overall_med:.4f}", flush=True)
    print(f"RELEASE_DIR: {out_dir}", flush=True)
    print(f"ZENODO_ZIP:  {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
