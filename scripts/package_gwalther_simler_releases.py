#!/usr/bin/env python3
"""Stage & QA-audit the Rudolf Gwalther Correspondence & ZB Zürich Reformation Archive
(`e-manuscripta.ch`, 100% PDM 1.0) Layer 1 Diplomatic HTR + Layer 2 Bilingual Enrichment
packages for Zenodo + Hugging Face (LOCAL STAGING ONLY — never auto-uploads!).

Also builds unified corpus-wide Layer 2 outputs:
  - `data/exports/gwalther_simler_zurich/DISCOVERY_DIGEST_EN.md`
  - `data/exports/gwalther_simler_zurich/DISCOVERY_DIGEST_DE.md`
  - `data/exports/gwalther_simler_zurich/social_graph.json` & `.graphml`
  - `data/exports/gwalther_simler_zurich/cmif_correspondence.xml`
  - `data/exports/gwalther_simler_zurich/CORPUS_REPORT.json`

Strict Provenance & Rights Invariants:
  - ZERO archival images redistributed (`images_redistributed: false`). Every record links
    directly to persistent `e-manuscripta.ch` DOI & IIIF canvas URIs (`PDM 1.0`).
  - Layer 1 diplomatic HTR (`human_verified: false`) strictly separated from Layer 2 LLM
    translations & metadata (`human_verified: false`, model-attributed).
  - Dynamic zero-secret-leak & zero-local-path audit against `data/private/*.json`.

Usage:
  .venv\\Scripts\\python.exe scripts/package_gwalther_simler_releases.py --allow-partial
  .venv\\Scripts\\python.exe scripts/package_gwalther_simler_releases.py --zenodo-l1-doi ... --zenodo-l2-doi ...
"""
from __future__ import annotations

import argparse
import collections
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
from xml.sax.saxutils import escape as xml_esc

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
CATALOG_FP = ROOT / "data/corpora_htr/gwalther_simler_zurich/catalog_gwalther_simler.json"
EXPORT_ROOT = ROOT / "data/exports/gwalther_simler_zurich"
RELEASES_ROOT = ROOT / "data/releases"

L1_OUT_DIR = RELEASES_ROOT / "gwalther_simler_zurich_htr_v1"
L1_ZENODO_ZIP = RELEASES_ROOT / "gwalther_simler_zurich_htr_v1.0_zenodo.zip"
L2_OUT_DIR = RELEASES_ROOT / "gwalther_simler_zurich_enrichment_v1"
L2_ZENODO_ZIP = RELEASES_ROOT / "gwalther_simler_zurich_enrichment_v1.0_zenodo.zip"

HF_L1_REPO = "frohrweck/gwalther-simler-zurich-htr"
HF_L2_REPO = "frohrweck/gwalther-simler-zurich-enrichment"

SISTER_FUGGER_L1_DOI = "10.5281/zenodo.25727828"
SISTER_FUGGER_L2_DOI = "10.5281/zenodo.25794407"
SISTER_VATICAN_L1_DOI = "10.5281/zenodo.25843715"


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
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@(gmail|yahoo|outlook|hotmail|proton|gmx|web)\.[a-z]+", re.IGNORECASE)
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


def _write_sha256sums(out_dir: Path) -> None:
    lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(out_dir).as_posix()
            lines.append(f"{_sha256(p)}  {rel}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_zip(out_dir: Path, zip_fp: Path) -> None:
    zip_fp.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_fp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(out_dir).as_posix())


def _write_graphml(nodes: list[dict[str, Any]], edges: list[dict[str, Any]], out_fp: Path) -> None:
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="d0" for="node" attr.name="label" attr.type="string"/>',
        '  <key id="d1" for="node" attr.name="type" attr.type="string"/>',
        '  <key id="d2" for="node" attr.name="mentions" attr.type="int"/>',
        '  <key id="d3" for="edge" attr.name="relation" attr.type="string"/>',
        '  <key id="d4" for="edge" attr.name="weight" attr.type="int"/>',
        '  <graph id="G" edgedefault="directed">',
    ]
    id_by_label: dict[str, str] = {}
    for nd in nodes:
        nid = str(nd["id"])
        id_by_label[str(nd["label"]).lower()] = nid
        parts.append(
            f'    <node id="{xml_esc(nid)}">'
            f'<data key="d0">{xml_esc(str(nd["label"]))}</data>'
            f'<data key="d1">{xml_esc(str(nd["type"]))}</data>'
            f'<data key="d2">{int(nd["mentions"])}</data></node>'
        )
    eidx = 0
    for ed in edges:
        sid = id_by_label.get(str(ed["source"]).lower())
        tid = id_by_label.get(str(ed["target"]).lower())
        if not sid or not tid or sid == tid:
            continue
        eidx += 1
        parts.append(
            f'    <edge id="e{eidx}" source="{xml_esc(sid)}" target="{xml_esc(tid)}">'
            f'<data key="d3">{xml_esc(str(ed["type"]))}</data>'
            f'<data key="d4">{int(ed["weight"])}</data></edge>'
        )
    parts.append("  </graph>")
    parts.append("</graphml>")
    out_fp.write_text("\n".join(parts) + "\n", encoding="utf-8")


def package_layer1(vols: list[dict[str, Any]], *, allow_partial: bool, zenodo_doi: str) -> dict[str, Any]:
    if L1_OUT_DIR.exists():
        shutil.rmtree(L1_OUT_DIR)
    (L1_OUT_DIR / "data").mkdir(parents=True, exist_ok=True)
    (L1_OUT_DIR / "volumes").mkdir(parents=True, exist_ok=True)

    parquet_rows: list[dict[str, Any]] = []
    vol_summaries: list[dict[str, Any]] = []
    all_page_meds: list[float] = []
    tot_canvases = tot_active = tot_skipped = tot_nonempty = 0
    tot_lines = tot_words = tot_chars = 0
    tot_bleed = tot_st = tot_rot = 0

    for idx_v, v in enumerate(vols, 1):
        vid = v["volume_id"]
        vdir = EXPORT_ROOT / vid
        ocr_fp = vdir / "pages_ocr.jsonl"
        sum_fp = vdir / "VOLUME_SUMMARY.json"
        if not ocr_fp.exists() or not sum_fp.exists():
            if allow_partial:
                continue
            raise FileNotFoundError(f"Missing Layer 1 HTR outputs for {vid}")

        vsum = json.loads(sum_fp.read_text(encoding="utf-8"))
        by_idx: dict[int, dict[str, Any]] = {}
        for ln in ocr_fp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                by_idx[int(r["canvas_idx"])] = r
        ordered = [by_idx[k] for k in sorted(by_idx.keys())]

        v_chars = 0
        vol_gz_fp = L1_OUT_DIR / "volumes" / f"{vid}.jsonl.gz"
        with gzip.open(vol_gz_fp, "wt", encoding="utf-8", compresslevel=6) as gzf:
            for r in ordered:
                cidx = int(r["canvas_idx"])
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
                med_c = float(r.get("med_conf") or 0.0)
                if med_c > 0:
                    all_page_meds.append(med_c)

                clean_rec = {
                    "volume_id": vid,
                    "shelfmark": v["shelfmark"],
                    "tier": int(v.get("priority_tier") or v.get("tier") or 0),
                    "stratum": str(v.get("stratum") or ""),
                    "title": str(v.get("title") or ""),
                    "date_catalog": str(v.get("date") or ""),
                    "doi_url": str(v.get("doi_url") or ""),
                    "manifest_url": str(v.get("manifest_url") or ""),
                    "canvas_idx": cidx,
                    "canvas_label": str(r.get("canvas_label") or ""),
                    "canvas_id": str(r.get("canvas_id") or ""),
                    "service_id": str(r.get("service_id") or ""),
                    "viewer_url": str(r.get("viewer_url") or v.get("doi_url") or ""),
                    "source_institution": str(v.get("institution") or "Zentralbibliothek Zürich (e-manuscripta.ch)"),
                    "source_image_license": "PDM 1.0",
                    "images_redistributed": False,
                    "human_verified": False,
                    "is_double_spread": bool(r.get("is_double_spread", False)),
                    "rotated_deg": int(r.get("rotated_deg") or 0),
                    "skipped_reason": str(r.get("skipped_reason") or ""),
                    "mask_layout": str(r.get("mask_layout") or ""),
                    "seg_model": str(mp.get("seg_model") or "blla_wave10_commercial.mlmodel"),
                    "rec_model": str(mp.get("rec_model") or ""),
                    "rec_model_sha256": str(mp.get("rec_model_sha256") or ""),
                    "n_lines": len(lines_clean),
                    "word_count": wc,
                    "char_count": len(full_text),
                    "med_conf": med_c,
                    "p10_conf": float(r.get("p10_conf") or 0.0),
                    "dropped_mask_lines": int(r.get("dropped_mask_lines") or 0),
                    "dropped_showthrough_lines": int(r.get("dropped_showthrough_lines") or 0),
                    "full_text": full_text,
                    "lines": lines_clean,
                }
                gzf.write(json.dumps(clean_rec, ensure_ascii=False) + "\n")
                parquet_rows.append({k: val for k, val in clean_rec.items() if k != "lines"})

        tot_canvases += int(vsum.get("total_canvases") or 0)
        tot_active += int(vsum.get("transcribed_canvases") or 0)
        tot_skipped += int(vsum.get("skipped_canvases") or 0)
        tot_nonempty += int(vsum.get("non_empty_pages") or 0)
        tot_lines += int(vsum.get("total_lines_kept") or 0)
        tot_words += int(vsum.get("total_words") or 0)
        tot_chars += v_chars
        tot_bleed += int(vsum.get("dropped_mask_lines") or 0)
        tot_st += int(vsum.get("dropped_showthrough_lines") or 0)
        tot_rot += int(vsum.get("rotated_docket_pages") or 0)

        vol_summaries.append({
            "volume_index": len(vol_summaries) + 1,
            "volume_id": vid,
            "shelfmark": v["shelfmark"],
            "tier": int(v.get("tier") or 0),
            "stratum": str(v.get("stratum") or ""),
            "date_catalog": str(v.get("date") or ""),
            "total_canvases": int(vsum.get("total_canvases") or 0),
            "non_empty_pages": int(vsum.get("non_empty_pages") or 0),
            "total_lines": int(vsum.get("total_lines_kept") or 0),
            "total_words": int(vsum.get("total_words") or 0),
            "line_med_conf": round(float(vsum.get("line_med_conf") or 0.0), 4),
            "line_p10_conf": round(float(vsum.get("line_p10_conf") or 0.0), 4),
            "dropped_mask_lines": int(vsum.get("dropped_mask_lines") or 0),
            "dropped_showthrough_lines": int(vsum.get("dropped_showthrough_lines") or 0),
            "rotated_docket_pages": int(vsum.get("rotated_docket_pages") or 0),
            "doi_url": str(v.get("doi_url") or ""),
            "manifest_url": str(v.get("manifest_url") or ""),
            "license": "PDM 1.0",
        })

    if parquet_rows:
        pq.write_table(
            pa.Table.from_pylist(parquet_rows),
            L1_OUT_DIR / "data/gwalther_simler_zurich_htr_v1.parquet",
            compression="zstd",
            compression_level=6,
        )
    (L1_OUT_DIR / "volumes_summary.json").write_text(json.dumps(vol_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    if vol_summaries:
        with (L1_OUT_DIR / "volumes_summary.csv").open("w", encoding="utf-8", newline="") as cf:
            w = csv.DictWriter(cf, fieldnames=list(vol_summaries[0].keys()))
            w.writeheader()
            w.writerows(vol_summaries)

    med_conf = round(float(np.median(all_page_meds)), 4) if all_page_meds else 0.0
    p10_conf = round(float(np.percentile(all_page_meds, 10)), 4) if all_page_meds else 0.0

    # Metadata files
    citation_cff = (
        'cff-version: 1.2.0\n'
        'message: "If you use this Layer 1 diplomatic HTR dataset, please cite it as below."\n'
        'title: "Rudolf Gwalther Correspondence & ZB Zürich Reformation Archive (1535–1587+) — Layer 1 Diplomatic HTR Corpus"\n'
        'version: "1.0.0"\n'
        f'date-released: "{time.strftime("%Y-%m-%d")}"\n'
        'license: "CC-BY-4.0"\n'
        'authors:\n'
        '  - family-names: "Rohrweck"\n'
        '    given-names: "Florian"\n'
        'repository-code: "https://github.com/Flokey82/rediscover"\n'
        + (f'doi: "{zenodo_doi}"\n' if zenodo_doi else "")
    )
    (L1_OUT_DIR / "CITATION.cff").write_text(citation_cff, encoding="utf-8")

    zenodo_json = {
        "title": "Rudolf Gwalther Correspondence & ZB Zürich Reformation Archive (1535–1587+) — Layer 1 Diplomatic HTR Corpus (v1.0)",
        "upload_type": "dataset",
        "description": (
            f"Layer 1 diplomatic handwritten text recognition (HTR) corpus (`human_verified: false`) covering "
            f"{len(vol_summaries)} Public Domain (`PDM 1.0`) volumes ({tot_canvases:,} canvases, {tot_words:,} words, "
            f"median page confidence {med_conf:.4f}) from Zentralbibliothek Zürich (`e-manuscripta.ch`): "
            f"Rudolf Gwalther correspondence, Thesaurus Hottingerianus (Ms F 37–57), Wickiana (Ms F 18–35), and "
            f"19th-century Simler/Hottinger Indexes (Ms E 128–131, Ms St 287). Zero images redistributed; every page "
            f"links directly to its persistent e-manuscripta.ch DOI and IIIF canvas URI. Protestant Zurich counterpart "
            f"to ÖNB Fuggerzeitungen (DOI: {SISTER_FUGGER_L1_DOI}) and Vatican Avvisi (DOI: {SISTER_VATICAN_L1_DOI})."
        ),
        "creators": [{"name": "Rohrweck, Florian"}],
        "license": "cc-by-4.0",
        "keywords": [
            "Rudolf Gwalther", "Zentralbibliothek Zürich", "e-manuscripta.ch", "Thesaurus Hottingerianus",
            "Wickiana", "Simler Collection", "Reformation", "HTR", "Kraken", "Early Modern Europe", "Digital Humanities",
        ],
        "publication_date": time.strftime("%Y-%m-%d"),
        "version": "1.0.0",
    }
    (L1_OUT_DIR / ".zenodo.json").write_text(json.dumps(zenodo_json, indent=2, ensure_ascii=False), encoding="utf-8")

    datapkg = {
        "name": "gwalther-simler-zurich-htr-v1",
        "title": zenodo_json["title"],
        "version": "1.0.0",
        "licenses": [{"name": "CC-BY-4.0", "title": "Creative Commons Attribution 4.0 International"}],
        "resources": [
            {"name": "pages_parquet", "path": "data/gwalther_simler_zurich_htr_v1.parquet", "format": "parquet"},
            {"name": "volumes_summary_csv", "path": "volumes_summary.csv", "format": "csv"},
            {"name": "volumes_summary_json", "path": "volumes_summary.json", "format": "json"},
        ],
    }
    (L1_OUT_DIR / "datapackage.json").write_text(json.dumps(datapkg, indent=2, ensure_ascii=False), encoding="utf-8")

    readme = f"""---
license: cc-by-4.0
language:
  - la
  - de
pretty_name: Rudolf Gwalther Correspondence & ZB Zürich Reformation Archive (1535–1587+) — Layer 1 Diplomatic HTR
task_categories:
  - text-generation
  - token-classification
  - text-classification
tags:
  - historical-manuscripts
  - htr
  - ocr
  - kraken
  - reformation
  - zurich
  - rudolf-gwalther
  - wickiana
  - digital-humanities
size_categories:
  - 10K<n<100K
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/gwalther_simler_zurich_htr_v1.parquet
---

# Rudolf Gwalther Correspondence & ZB Zürich Reformation Archive — Layer 1 Diplomatic HTR (`v1.0`)

- **Zenodo Archival DOI:** {f'[{zenodo_doi}](https://doi.org/{zenodo_doi})' if zenodo_doi else 'pending'} · **Sister Layer 2 Bilingual Enrichment:** [`frohrweck/gwalther-simler-zurich-enrichment`](https://huggingface.co/datasets/frohrweck/gwalther-simler-zurich-enrichment)
- **Volumes:** `{len(vol_summaries)}` · **Canvases:** `{tot_canvases:,}` · **Written Pages:** `{tot_nonempty:,}` · **Words:** `{tot_words:,}` · **Median Page Confidence:** `{med_conf:.4f}` (`p10`: `{p10_conf:.4f}`)
- **Source Scans:** 100% `PDM 1.0` (`Public Domain Mark 1.0`) at Zentralbibliothek Zürich via [e-manuscripta.ch](https://www.e-manuscripta.ch) (zero images redistributed; persistent DOI + IIIF URIs on every row).
- **Zero-Leakage Guarantee:** `Ms D 152` (*Lateinische Gedichte*, Zenodo `4780947`) was strictly excluded from this inference corpus.
- **Provenance:** Pure Layer 1 diplomatic HTR (`human_verified: false`), generated with 100% commercial-safe Kraken 7 `PP-OCRv6` specialists (`zurich_reformation_16c_ppocrv6_ft_synth_v1`, `german_kanzlei_commercial_ppocrv6_ft_synth_v2`, `swiss_19c_kurrent_simler`) + `blla_wave10_commercial.mlmodel` + `ArchivalPageMasker v3`.
- **Trifecta Sister Corpora:** ÖNB *Fuggerzeitungen* ([Zenodo `{SISTER_FUGGER_L1_DOI}`](https://doi.org/{SISTER_FUGGER_L1_DOI})) & Vatican *Avvisi* ([Zenodo `{SISTER_VATICAN_L1_DOI}`](https://doi.org/{SISTER_VATICAN_L1_DOI})).
"""
    (L1_OUT_DIR / "README.md").write_text(readme, encoding="utf-8")

    _scan_dir_for_leaks(L1_OUT_DIR)
    _write_sha256sums(L1_OUT_DIR)
    _write_zip(L1_OUT_DIR, L1_ZENODO_ZIP)

    return {
        "volumes": len(vol_summaries),
        "canvases": tot_canvases,
        "non_empty_pages": tot_nonempty,
        "lines": tot_lines,
        "words": tot_words,
        "chars": tot_chars,
        "med_conf": med_conf,
        "p10_conf": p10_conf,
        "dropped_mask_lines": tot_bleed,
        "dropped_showthrough_lines": tot_st,
        "rotated_docket_pages": tot_rot,
        "out_dir": str(L1_OUT_DIR),
        "zip_path": str(L1_ZENODO_ZIP),
    }


def package_layer2(vols: list[dict[str, Any]], *, allow_partial: bool, zenodo_doi: str) -> dict[str, Any]:
    if L2_OUT_DIR.exists():
        shutil.rmtree(L2_OUT_DIR)
    (L2_OUT_DIR / "data").mkdir(parents=True, exist_ok=True)
    (L2_OUT_DIR / "editions_de").mkdir(parents=True, exist_ok=True)

    nodes: dict[str, dict[str, Any]] = {}
    edge_weights: collections.Counter = collections.Counter()
    cmif_items: list[str] = []
    origin_counts: collections.Counter = collections.Counter()
    topic_counts: collections.Counter = collections.Counter()
    all_highlights: list[tuple[int, dict[str, Any], dict[str, Any], str]] = []
    parquet_rows: list[dict[str, Any]] = []
    n_vols = 0
    tot_cost = 0.0
    tot_en = 0
    tot_de = 0

    for v in vols:
        vid = v["volume_id"]
        enr_dir = EXPORT_ROOT / vid / "enrichment_v1"
        sum_fp = enr_dir / "ENRICHMENT_SUMMARY.json"
        en_fp = enr_dir / "blocks_en.jsonl"
        de_fp = enr_dir / "blocks_de.jsonl"
        if not sum_fp.exists() or not en_fp.exists():
            if allow_partial:
                continue
            raise FileNotFoundError(f"Missing Layer 2 enrichment outputs for {vid}")

        n_vols += 1
        esum = json.loads(sum_fp.read_text(encoding="utf-8"))
        tot_cost += float(esum.get("usage_cost_usd") or 0.0)
        de_map: dict[str, dict[str, Any]] = {}
        if de_fp.exists():
            for ln in de_fp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    d = json.loads(ln)
                    de_map[str(d["block_id"])] = d

        de_md_src = enr_dir / f"{vid}_uebersetzung_de.md"
        if de_md_src.exists():
            shutil.copy2(de_md_src, L2_OUT_DIR / "editions_de" / de_md_src.name)

        for ln in en_fp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            er = json.loads(ln)
            tot_en += 1
            bid = str(er["block_id"])
            en = er.get("en") or {}
            dr = de_map.get(bid) or {}
            if dr.get("translation_de"):
                tot_de += 1

            sc = int(en.get("discovery_score") or 0)
            origin = str(en.get("primary_origin_place") or "").strip()
            dt = str(en.get("primary_date_iso") or "").strip()
            if origin:
                origin_counts[origin] += 1
            for tp in en.get("topics") or []:
                if isinstance(tp, str) and tp.strip():
                    topic_counts[tp.strip().lower()] += 1
            for act in en.get("actors") or []:
                if isinstance(act, dict) and act.get("name"):
                    an = str(act["name"]).strip()
                    nd = nodes.setdefault(f"actor::{an.lower()}", {"id": f"actor::{an.lower()}", "label": an, "type": str(act.get("type") or "person"), "mentions": 0})
                    nd["mentions"] += 1
            for pl in en.get("places") or []:
                if isinstance(pl, str) and pl.strip():
                    pn = pl.strip()
                    nd = nodes.setdefault(f"place::{pn.lower()}", {"id": f"place::{pn.lower()}", "label": pn, "type": "place", "mentions": 0})
                    nd["mentions"] += 1
            for rel in en.get("relations") or []:
                if isinstance(rel, dict):
                    s = str(rel.get("source") or "").strip()
                    t = str(rel.get("target") or "").strip()
                    rt = str(rel.get("type") or "related").strip()
                    if s and t and s.lower() != t.lower():
                        edge_weights[(s, t, rt)] += 1

            for dl in en.get("datelines") or []:
                if not isinstance(dl, dict):
                    continue
                pl_s = str(dl.get("origin_place") or origin or "Unknown")
                dt_s = str(dl.get("date_iso") or dt or "")
                snd = str(dl.get("sender") or "")
                rcp = str(dl.get("recipient") or "")
                when_attr = f' when="{xml_esc(dt_s)}"' if dt_s else ""
                cmif_items.append(
                    f'  <correspDesc ref="{xml_esc(str(er.get("viewer_url") or v.get("doi_url") or ""))}">'
                    f'<correspAction type="sent">'
                    + (f'<persName>{xml_esc(snd)}</persName>' if snd else '')
                    + f'<placeName>{xml_esc(pl_s)}</placeName><date{when_attr}>{xml_esc(dt_s)}</date></correspAction>'
                    + (f'<correspAction type="received"><persName>{xml_esc(rcp)}</persName></correspAction>' if rcp else '')
                    + '</correspDesc>'
                )

            if sc >= 6:
                all_highlights.append((sc, v, er, str(dr.get("translation_de") or "")))

            parquet_rows.append({
                "volume_id": vid,
                "shelfmark": v["shelfmark"],
                "tier": int(v.get("tier") or 0),
                "stratum": str(v.get("stratum") or ""),
                "block_id": bid,
                "folio_start": str(er.get("folio_start") or ""),
                "folio_end": str(er.get("folio_end") or ""),
                "viewer_url": str(er.get("viewer_url") or v.get("doi_url") or ""),
                "primary_origin_place": origin,
                "primary_date_iso": dt,
                "discovery_score": sc,
                "headline_en": str(en.get("headline_en") or ""),
                "translation_en": str(en.get("translation_en") or ""),
                "translation_de": str(dr.get("translation_de") or ""),
                "topics_json": json.dumps(en.get("topics") or [], ensure_ascii=False),
                "actors_json": json.dumps(en.get("actors") or [], ensure_ascii=False),
                "places_json": json.dumps(en.get("places") or [], ensure_ascii=False),
                "datelines_json": json.dumps(en.get("datelines") or [], ensure_ascii=False),
                "model": str(esum.get("model") or "google/gemma-4-31b-it"),
                "human_verified": False,
            })

    if parquet_rows:
        pq.write_table(
            pa.Table.from_pylist(parquet_rows),
            L2_OUT_DIR / "data/gwalther_simler_zurich_enrichment_v1.parquet",
            compression="zstd",
            compression_level=6,
        )

    sorted_nodes = sorted(nodes.values(), key=lambda x: x["mentions"], reverse=True)
    sorted_edges = [{"source": s, "target": t, "type": rt, "weight": w} for (s, t, rt), w in edge_weights.most_common()]
    graph_obj = {
        "corpus": "gwalther_simler_zurich",
        "human_verified": False,
        "volumes_enriched": n_vols,
        "n_nodes": len(sorted_nodes),
        "n_edges": len(sorted_edges),
        "nodes": sorted_nodes,
        "edges": sorted_edges,
    }
    for target in (EXPORT_ROOT, L2_OUT_DIR):
        (target / "social_graph.json").write_text(json.dumps(graph_obj, indent=2, ensure_ascii=False), encoding="utf-8")
        _write_graphml(sorted_nodes, sorted_edges, target / "social_graph.graphml")

    cmif_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><fileDesc><titleStmt>'
        '<title>Rudolf Gwalther &amp; ZB Zürich Reformation Archive — Layer 2 Correspondence Index (AI, human_verified=false)</title>'
        '</titleStmt><publicationStmt><p>Rediscover Project</p></publicationStmt><sourceDesc>'
        '<bibl>Zentralbibliothek Zürich / e-manuscripta.ch (PDM 1.0)</bibl></sourceDesc></fileDesc>'
        '<profileDesc>\n' + "\n".join(cmif_items) + "\n</profileDesc></teiHeader><text><body><p/></body></text></TEI>\n"
    )
    for target in (EXPORT_ROOT, L2_OUT_DIR):
        (target / "cmif_correspondence.xml").write_text(cmif_xml, encoding="utf-8")

    # Corpus-wide EN & DE Discovery Digests
    all_highlights.sort(key=lambda x: (x[0], len(str((x[2].get("en") or {}).get("translation_en") or ""))), reverse=True)
    dig_en = [
        "# Corpus-Wide Discovery Digest (EN) — Rudolf Gwalther & ZB Zürich Reformation Archive",
        "",
        f"- **Volumes Enriched:** `{n_vols}` · **Blocks:** `{tot_en:,}` (`DE`: `{tot_de:,}`) · **Graph:** `{len(sorted_nodes):,}` actors/places, `{len(sorted_edges):,}` edges · **CMIF Dispatches:** `{len(cmif_items):,}`",
        f"- **Top Origin Places:** " + ", ".join(f"{k} ({c})" for k, c in origin_counts.most_common(15)),
        f"- **Top Topics:** " + ", ".join(f"{k} ({c})" for k, c in topic_counts.most_common(15)),
        "",
    ]
    dig_de = [
        "# Gesamt-Entdeckungsbericht (DE) — Rudolf Gwalther & Reformationsarchiv ZB Zürich",
        "",
        f"- **Ausgewertete Bände:** `{n_vols}` · **Übersetzte Abschnitte:** `{tot_de:,}` · **Akteure & Orte:** `{len(sorted_nodes):,}` · **Beziehungen:** `{len(sorted_edges):,}`",
        "",
    ]
    top10_structured = []
    for rank, (sc, v, er, de_txt) in enumerate(all_highlights[:75], 1):
        en = er.get("en") or {}
        url = str(er.get("viewer_url") or v.get("doi_url") or "")
        head = str(en.get("headline_en") or "")
        place = str(en.get("primary_origin_place") or "")
        dt = str(en.get("primary_date_iso") or "")
        dig_en.append(f"### {rank}. [{sc}/10] `{v['shelfmark']}` Fol. {er.get('folio_start','?')}–{er.get('folio_end','?')} — {head}")
        dig_en.append(f"*{place} · {dt}* · [e-manuscripta.ch]({url})")
        dig_en.append(f"> {str(en.get('translation_en') or '')[:600]}")
        dig_en.append("")
        if de_txt:
            dig_de.append(f"### {rank}. [{sc}/10] `{v['shelfmark']}` Fol. {er.get('folio_start','?')}–{er.get('folio_end','?')} ({place}, {dt})")
            dig_de.append(f"[Original auf e-manuscripta.ch]({url})")
            dig_de.append(de_txt[:800])
            dig_de.append("")
        if rank <= 15:
            top10_structured.append({
                "rank": rank,
                "score": sc,
                "shelfmark": v["shelfmark"],
                "folio": f"{er.get('folio_start','?')}–{er.get('folio_end','?')}",
                "origin_place": place,
                "date_iso": dt,
                "headline_en": head,
                "summary_en": str(en.get("translation_en") or "")[:360],
                "viewer_url": url,
            })

    for target in (EXPORT_ROOT, L2_OUT_DIR):
        (target / "DISCOVERY_DIGEST_EN.md").write_text("\n".join(dig_en), encoding="utf-8")
        (target / "DISCOVERY_DIGEST_DE.md").write_text("\n".join(dig_de), encoding="utf-8")

    # Metadata files for L2
    citation_cff = (
        'cff-version: 1.2.0\n'
        'message: "If you use this Layer 2 bilingual enrichment dataset, please cite it as below."\n'
        'title: "Rudolf Gwalther Correspondence & ZB Zürich Reformation Archive (1535–1587+) — Layer 2 Bilingual (EN+DE) Enrichment, TEI-CMIF & Social Graph"\n'
        'version: "1.0.0"\n'
        f'date-released: "{time.strftime("%Y-%m-%d")}"\n'
        'license: "CC-BY-4.0"\n'
        'authors:\n'
        '  - family-names: "Rohrweck"\n'
        '    given-names: "Florian"\n'
        'repository-code: "https://github.com/Flokey82/rediscover"\n'
        + (f'doi: "{zenodo_doi}"\n' if zenodo_doi else "")
    )
    (L2_OUT_DIR / "CITATION.cff").write_text(citation_cff, encoding="utf-8")
    zenodo_json = {
        "title": "Rudolf Gwalther Correspondence & ZB Zürich Reformation Archive — Layer 2 Bilingual (EN+DE) Translations, TEI-CMIF & Social Graph (v1.0)",
        "upload_type": "dataset",
        "description": (
            f"Layer 2 AI-generated (`human_verified: false`, `google/gemma-4-31b-it`) bilingual English & Modern Standard German "
            f"translations, Trifecta-compatible structured metadata, TEI-CMIF correspondence index ({len(cmif_items):,} entries), "
            f"and historical social graph ({len(sorted_nodes):,} nodes, {len(sorted_edges):,} edges) for {n_vols} ZB Zürich volumes."
        ),
        "creators": [{"name": "Rohrweck, Florian"}],
        "license": "cc-by-4.0",
        "keywords": ["Rudolf Gwalther", "Zentralbibliothek Zürich", "Reformation", "TEI-CMIF", "Social Graph", "Bilingual Translation", "Digital Humanities"],
        "version": "1.0.0",
    }
    (L2_OUT_DIR / ".zenodo.json").write_text(json.dumps(zenodo_json, indent=2, ensure_ascii=False), encoding="utf-8")
    (L2_OUT_DIR / "datapackage.json").write_text(json.dumps({
        "name": "gwalther-simler-zurich-enrichment-v1",
        "title": zenodo_json["title"],
        "version": "1.0.0",
        "licenses": [{"name": "CC-BY-4.0"}],
        "resources": [
            {"name": "enrichment_parquet", "path": "data/gwalther_simler_zurich_enrichment_v1.parquet", "format": "parquet"},
            {"name": "social_graph_json", "path": "social_graph.json", "format": "json"},
            {"name": "social_graph_graphml", "path": "social_graph.graphml", "format": "xml"},
            {"name": "cmif_xml", "path": "cmif_correspondence.xml", "format": "xml"},
        ],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    (L2_OUT_DIR / "README.md").write_text(
        f"---\nlicense: cc-by-4.0\nlanguage:\n  - en\n  - de\n  - la\n"
        f"pretty_name: Rudolf Gwalther Correspondence & ZB Zürich Reformation Archive (1535–1587+) — Layer 2 Bilingual Enrichment (EN + DE)\n"
        f"task_categories:\n  - translation\n  - text-classification\n  - token-classification\n"
        f"tags:\n  - historical-manuscripts\n  - reformation\n  - zurich\n  - rudolf-gwalther\n  - wickiana\n  - translation\n  - social-graph\n  - tei-cmif\n  - digital-humanities\n"
        f"size_categories:\n  - 10K<n<100K\n"
        f"configs:\n  - config_name: default\n    data_files:\n      - split: train\n        path: data/gwalther_simler_zurich_enrichment_v1.parquet\n---\n\n"
        f"# Rudolf Gwalther & ZB Zürich Reformation Archive — Layer 2 Bilingual Enrichment (`v1.0`)\n\n"
        f"- **Zenodo Archival DOI:** {f'[{zenodo_doi}](https://doi.org/{zenodo_doi})' if zenodo_doi else 'pending'} · **Sister Layer 1 Diplomatic HTR:** [`frohrweck/gwalther-simler-zurich-htr`](https://huggingface.co/datasets/frohrweck/gwalther-simler-zurich-htr)\n"
        f"- **Volumes:** `{n_vols}` · **EN Blocks:** `{tot_en:,}` · **DE Blocks:** `{tot_de:,}` · **Graph:** `{len(sorted_nodes):,}` nodes / `{len(sorted_edges):,}` edges · **CMIF:** `{len(cmif_items):,}`\n"
        f"- **Strict Separation:** Layer 2 AI translations & entity extraction (`google/gemma-4-31b-it`, `human_verified: false`), cleanly separated from Layer 1 diplomatic HTR.\n",
        encoding="utf-8",
    )

    _scan_dir_for_leaks(L2_OUT_DIR)
    _write_sha256sums(L2_OUT_DIR)
    _write_zip(L2_OUT_DIR, L2_ZENODO_ZIP)

    return {
        "volumes_enriched": n_vols,
        "en_blocks": tot_en,
        "de_blocks": tot_de,
        "n_nodes": len(sorted_nodes),
        "n_edges": len(sorted_edges),
        "n_cmif": len(cmif_items),
        "est_cost_usd": round(tot_cost, 4),
        "top_origins": origin_counts.most_common(12),
        "top_topics": topic_counts.most_common(12),
        "top_discoveries": top10_structured,
        "out_dir": str(L2_OUT_DIR),
        "zip_path": str(L2_ZENODO_ZIP),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage Layer 1 & Layer 2 Zenodo/HF packages for Gwalther & ZB Zürich")
    ap.add_argument("--allow-partial", action="store_true", help="Package currently completed volumes without requiring all 71")
    ap.add_argument("--zenodo-l1-doi", default="")
    ap.add_argument("--zenodo-l2-doi", default="")
    args = ap.parse_args()

    cat = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
    vols = cat["volumes"]
    t0 = time.perf_counter()

    l1 = package_layer1(vols, allow_partial=args.allow_partial, zenodo_doi=args.zenodo_l1_doi.strip())
    l2 = package_layer2(vols, allow_partial=args.allow_partial, zenodo_doi=args.zenodo_l2_doi.strip())
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "layer1": l1,
        "layer2": l2,
    }
    (EXPORT_ROOT / "CORPUS_REPORT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
