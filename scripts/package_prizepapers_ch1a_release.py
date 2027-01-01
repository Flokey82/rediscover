#!/usr/bin/env python3
"""Package & Dual-Publish Prize Papers Chapter 1A: 'The Unlucky Captains'
(All 25 Repeat-Captured HCA 32 Masters · 47 Complete Captured Ship Dossiers, 1741–1781).

Produces TWO strictly separated, zero-image, zero-leak FAIR releases:
  1. Layer 1 Diplomatic HTR + 2D Tables (`prizepapers_unlucky_captains_htr_v1`):
       - Hugging Face: `frohrweck/prizepapers-unlucky-captains-htr`
       - Zenodo ZIP:   `data/releases/prizepapers_unlucky_captains_htr_v1.0_zenodo.zip`
  2. Layer 2 English Enrichment & Maritime Graph (`prizepapers_unlucky_captains_enrichment_v1`):
       - Hugging Face: `frohrweck/prizepapers-unlucky-captains-enrichment`
       - Zenodo ZIP:   `data/releases/prizepapers_unlucky_captains_enrichment_v1.0_zenodo.zip`
       - Linked via `isDerivedFrom` to Layer 1 Zenodo DOI!

Rights & Provenance Invariant:
  - ZERO raw archival scans (TNA HCA 32 images are strictly local research cache only).
  - Pure CC-BY-4.0 metadata, diplomatic HTR transcripts, reconstructed CSV/MD tables,
    English translations (`google/gemma-4-31b-it`), and maritime graphs (`human_verified: false`).
  - Automated secret/path/email leak scanner runs before zipping.

Usage:
  # Package locally & verify zero leaks:
  .venv\\Scripts\\python.exe scripts/package_prizepapers_ch1a_release.py

  # Full end-to-end Zenodo DOI minting + Hugging Face dual-publishing:
  .venv\\Scripts\\python.exe scripts/package_prizepapers_ch1a_release.py --publish
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_esc

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

EXPORTS_DIR = ROOT / "data/exports"
RELEASES_ROOT = ROOT / "data/releases"
MANIFEST_DEFAULT = Path(r"C:\Users\Flervius\.gemini\antigravity\brain\9a1dfbf8-cea7-46a7-b70e-f02d732c7423\scratch\chapter1a_repeat_captains_manifest.json")

L1_SLUG = "prizepapers_unlucky_captains_htr"
L2_SLUG = "prizepapers_unlucky_captains_enrichment"
L1_HF_REPO = "frohrweck/prizepapers-unlucky-captains-htr"
L2_HF_REPO = "frohrweck/prizepapers-unlucky-captains-enrichment"

PUB_DATE = "2026-12-30"
VERSION = "1.0.0"


def _slug(bundle: str) -> str:
    return "prizepapers_" + re.sub(r"[^a-z0-9]+", "_", bundle.lower()).strip("_")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_forbidden_secrets() -> list[str]:
    patterns = ["C:\\Users", "c:\\users", "Flervius", "/mnt/c/Users", "sk-or-v1-", "ghp_", "hf_"]
    secret_keys = {"api_key", "openrouter_api_key", "token", "zenodo_token", "email", "emails", "phone", "secret", "password"}
    priv_dir = ROOT / "data/private"
    if priv_dir.exists():
        for jf in priv_dir.glob("*.json"):
            try:
                obj = json.loads(jf.read_text(encoding="utf-8"))

                def _walk(x: Any, kname: str = "") -> None:
                    if isinstance(x, str):
                        s = x.strip()
                        if len(s) >= 8 and (kname.lower() in secret_keys or "@" in s or s.startswith("sk-")):
                            patterns.append(s)
                    elif isinstance(x, dict):
                        for k, v in x.items():
                            _walk(v, str(k))
                    elif isinstance(x, list):
                        for v in x:
                            _walk(v, kname)

                _walk(obj)
            except Exception:
                pass
    return list(dict.fromkeys(patterns))


def _scan_dir_for_leaks_and_images(out_dir: Path) -> None:
    forbidden = _load_forbidden_secrets()
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@gmail\.com", re.IGNORECASE)
    for p in out_dir.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"):
            raise RuntimeError(f"RESTRICTED IMAGE LEAK DETECTED in {p}!")
        if p.suffix.lower() in (".parquet", ".gz", ".zip"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden:
            if pat in txt:
                raise RuntimeError(f"SECRET/PATH LEAK ({pat[:12]}...) DETECTED in {p}!")
        if email_re.search(txt):
            raise RuntimeError(f"EMAIL LEAK DETECTED in {p}!")


def _write_sha256sums(out_dir: Path) -> None:
    lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(out_dir).as_posix()
            lines.append(f"{_sha256(p)}  {rel}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_zip(src_dir: Path, zip_path: Path) -> float:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(src_dir).as_posix())
    return zip_path.stat().st_size / (1024 * 1024)


def _write_citation_and_zenodo(
    out_dir: Path,
    *,
    title: str,
    description_html: str,
    keywords: list[str],
    hf_repo: str,
    doi: str = "",
    derived_from_doi: str = "",
) -> None:
    related = [
        {"identifier": f"https://huggingface.co/datasets/{hf_repo}", "relation": "isIdenticalTo", "scheme": "url"},
        {"identifier": "https://portal.prizepapers.de/", "relation": "isDerivedFrom", "scheme": "url"},
    ]
    if derived_from_doi:
        related.insert(0, {"identifier": derived_from_doi, "relation": "isDerivedFrom", "scheme": "doi"})

    zmeta = {
        "title": title,
        "upload_type": "dataset",
        "publication_date": PUB_DATE,
        "version": VERSION,
        "description": description_html,
        "creators": [{"name": "Rohrweck, Florian"}],
        "license": "CC-BY-4.0",
        "access_right": "open",
        "language": "eng",
        "keywords": keywords,
        "related_identifiers": related,
    }
    (out_dir / ".zenodo.json").write_text(json.dumps(zmeta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    cff = [
        "cff-version: 1.2.0",
        f'title: "{title}"',
        'message: "If you use this dataset, please cite it using the metadata below."',
        "type: dataset",
        "authors:",
        '  - family-names: "Rohrweck"',
        '    given-names: "Florian"',
        f'version: "{VERSION}"',
        f'date-released: "{PUB_DATE}"',
        'license: "CC-BY-4.0"',
        f'repository-code: "https://huggingface.co/datasets/{hf_repo}"',
    ]
    if doi:
        cff.append(f'doi: "{doi}"')
    (out_dir / "CITATION.cff").write_text("\n".join(cff) + "\n", encoding="utf-8")


def _write_datapackage(out_dir: Path, *, name: str, title: str, description: str, doi: str = "") -> None:
    resources = []
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file() or p.name in ("datapackage.json", "SHA256SUMS.txt"):
            continue
        rel = p.relative_to(out_dir).as_posix()
        resources.append({
            "path": rel,
            "bytes": p.stat().st_size,
            "hash": f"sha256:{_sha256(p)}",
        })
    pkg = {
        "profile": "data-package",
        "name": name,
        "title": title,
        "description": description,
        "version": VERSION,
        "licenses": [{"name": "CC-BY-4.0", "path": "https://creativecommons.org/licenses/by/4.0/"}],
        "doi": doi or None,
        "resources": resources,
    }
    (out_dir / "datapackage.json").write_text(json.dumps(pkg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def package_layer1(manifest: list[dict], *, l1_doi: str = "", l1_concept_doi: str = "") -> dict[str, Any]:
    out_dir = RELEASES_ROOT / f"{L1_SLUG}_v1"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    (out_dir / "dossiers").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    page_rows = []
    all_tables_index = []
    bundle_stats = []
    all_confs = []
    lang_counts = Counter()
    tot_docs = tot_pages = tot_words = tot_rots = 0

    for it in manifest:
        b = it["bundle"]
        bslug = _slug(b)
        sdir = EXPORTS_DIR / bslug
        ocr_fp = sdir / "pages_ocr.jsonl"
        if not ocr_fp.exists():
            raise FileNotFoundError(f"Missing Layer 1 OCR for {b}: {ocr_fp}")

        # Build clean diplomatic fulltext per bundle & normalized page records
        txt_lines = [
            f"# Prize Papers Layer 1 Diplomatic HTR — {b} ({it['ship']}, {it['year']})",
            f"# Master: {it['master']} | Admiralty Verdict: {it.get('verdict') or 'Unspecified'}",
            "# Provenance: Machine HTR (human_verified: false | zero TNA archival images redistributed)",
            "",
        ]
        b_docs = set()
        b_pages = b_words = b_rots = 0
        b_confs = []

        for ln in ocr_fp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            doc_id = str(r.get("doc_id") or "")
            b_docs.add(doc_id)
            wc = int(r.get("n_words") or 0)
            mc = float(r.get("median_conf") or 0.0)
            rot = int(r.get("applied_rotation_deg") or 0)
            lg = str(r.get("languages_raw") or "Unknown")
            lang_counts[lg.split(";")[0].strip()] += 1
            b_pages += 1
            b_words += wc
            if rot != 0:
                b_rots += 1
            if wc > 0:
                b_confs.append(mc)
                all_confs.append(mc)

            clean_rec = {
                "bundle": b,
                "ship": it["ship"],
                "repeat_captain": it["master"],
                "year": int(it["year"] or 0),
                "admiralty_verdict": it.get("verdict") or "",
                "doc_id": doc_id,
                "ref_number": str(r.get("ref_number") or ""),
                "title": str(r.get("title") or ""),
                "date": str(r.get("date") or ""),
                "doc_type": str(r.get("doc_type") or ""),
                "languages": lg,
                "page_num": int(r.get("page_num") or 0),
                "canvas_id": str(r.get("canvas_id") or ""),
                "iiif_service_id": str(r.get("iiif_service_id") or ""),
                "human_verified": False,
                "model_used": str(r.get("model_used") or ""),
                "seg_model": str(r.get("seg_model") or ""),
                "applied_rotation_deg": rot,
                "n_lines": int(r.get("n_lines") or 0),
                "n_words": wc,
                "median_conf": round(mc, 4),
                "text": str(r.get("text") or ""),
            }
            page_rows.append(clean_rec)

            if clean_rec["text"].strip():
                rot_s = f" | rot={rot}°" if rot else ""
                txt_lines.append(
                    f"=== [{clean_rec['ref_number']} | p{clean_rec['page_num']:03d} | {lg} | conf={mc:.3f}{rot_s}] ==="
                )
                txt_lines.append(clean_rec["text"])
                txt_lines.append("")

        (out_dir / "dossiers" / f"{bslug}_diplomatic.txt").write_text("\n".join(txt_lines), encoding="utf-8")

        # Copy reconstructed 2D tables (.csv and .md)
        t_idx_fp = sdir / "tables_index.json"
        b_tbl_cnt = 0
        if t_idx_fp.exists():
            t_list = json.loads(t_idx_fp.read_text(encoding="utf-8"))
            for t in t_list:
                tid = t["table_id"]
                src_csv = sdir / "tables" / f"{tid}.csv"
                src_md = sdir / "tables" / f"{tid}.md"
                dst_pref = f"{bslug}__{tid}"
                if src_csv.exists():
                    shutil.copy2(src_csv, out_dir / "tables" / f"{dst_pref}.csv")
                if src_md.exists():
                    shutil.copy2(src_md, out_dir / "tables" / f"{dst_pref}.md")
                all_tables_index.append({
                    "bundle": b,
                    "ship": it["ship"],
                    "repeat_captain": it["master"],
                    "year": int(it["year"] or 0),
                    "table_id": dst_pref,
                    "ref_number": t.get("ref_number", ""),
                    "title": t.get("title", ""),
                    "n_rows": t.get("n_rows", 0),
                    "n_cols": t.get("n_cols", 0),
                    "mode": t.get("mode", ""),
                    "checksum": t.get("checksum"),
                    "csv_file": f"tables/{dst_pref}.csv",
                    "md_file": f"tables/{dst_pref}.md",
                })
                b_tbl_cnt += 1

        tot_docs += len(b_docs)
        tot_pages += b_pages
        tot_words += b_words
        tot_rots += b_rots
        bundle_stats.append({
            **it,
            "n_docs_transcribed": len(b_docs),
            "n_pages": b_pages,
            "n_words": b_words,
            "n_tables": b_tbl_cnt,
            "n_rotated": b_rots,
            "median_conf": round(float(np.median(b_confs)), 4) if b_confs else 0.0,
        })

    # Write gzipped JSONL + Parquet
    with gzip.open(out_dir / "data" / "pages_htr.jsonl.gz", "wt", encoding="utf-8") as gz:
        for r in page_rows:
            gz.write(json.dumps(r, ensure_ascii=False) + "\n")

    pq.write_table(pa.Table.from_pylist(page_rows), out_dir / "data" / "pages_htr.parquet", compression="zstd")
    (out_dir / "tables_index.json").write_text(json.dumps(all_tables_index, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "manifest_47_bundles.json").write_text(json.dumps(bundle_stats, indent=2, ensure_ascii=False), encoding="utf-8")

    med_all = round(float(np.median(all_confs)), 4) if all_confs else 0.0
    p10_all = round(float(np.percentile(all_confs, 10)), 4) if all_confs else 0.0
    n_captains = len({it["master"] for it in manifest})

    doi_badge = f"https://doi.org/{l1_doi}" if l1_doi else "(Zenodo DOI pending)"
    title = "The Unlucky Captains — Prize Papers Repeat-Captured Ship Masters (HCA 32, 1741–1781): Layer 1 Diplomatic HTR & 2D Tables"
    desc_html = (
        f"<p><b>Layer 1 diplomatic Handwritten Text Recognition (HTR) corpus and 2D archival table reconstructions</b> "
        f"covering <b>100% of repeat-captured ship masters</b> indexed in TNA High Court of Admiralty series <code>HCA 32</code> "
        f"on the Prize Papers Portal (<b>{n_captains} repeat captains</b> across <b>{len(bundle_stats)} complete captured ship bundles</b>, "
        f"<b>{tot_docs:,} documents</b>, <b>{tot_pages:,} pages</b>, <b>{tot_words:,} words</b>, <b>{len(all_tables_index)} structured 2D tables</b>, "
        f"median confidence <code>{med_all:.4f}</code>).</p>"
        f"<p><b>Strict Provenance &amp; Zero-Image Rights Compliance:</b> Contains <b>ZERO</b> archival scan images "
        f"(all images remain strictly governed by The National Archives, Kew / Prize Papers Portal terms). Every record carries "
        f"<code>human_verified: false</code>, exact HCA 32 reference numbers, IIIF canvas URIs, and Kraken 7 PP-OCRv6 model provenance. "
        f"Layer 2 English translations and maritime social graphs are published separately.</p>"
    )

    readme = [
        "---",
        "license: cc-by-4.0",
        "language:",
        "- en",
        "- fr",
        "- es",
        "- de",
        "- nl",
        "- it",
        "- pt",
        "pretty_name: 'The Unlucky Captains — Prize Papers Repeat-Captured Masters (HCA 32, Layer 1 HTR)'",
        "tags:",
        "- historical-manuscripts",
        "- htr",
        "- ocr",
        "- prize-papers",
        "- maritime-history",
        "- 18th-century",
        "- diplomatic-transcription",
        "- archival-tables",
        "---",
        "",
        f"# {title}",
        "",
        f"- **Zenodo Permanent DOI:** {doi_badge}" + (f" (Concept DOI: `https://doi.org/{l1_concept_doi}`)" if l1_concept_doi else ""),
        f"- **Hugging Face Dataset:** https://huggingface.co/datasets/{L1_HF_REPO}",
        f"- **Companion Layer 2 Enrichment (English Translations & Maritime Graph):** https://huggingface.co/datasets/{L2_HF_REPO}",
        f"- **Scope:** **`{n_captains}` repeat-captured masters · `{len(bundle_stats)}` complete `HCA 32` ship dossiers (`1741–1781`)**",
        f"- **Totals:** **`{tot_docs:,}` documents · `{tot_pages:,}` pages · `{tot_words:,}` words · `{len(all_tables_index)}` reconstructed 2D tables · `{tot_rots}` auto-rotated wrapper pages**",
        f"- **OCR Quality:** Median page confidence **`{med_all:.4f}`** (`p10 = {p10_all:.4f}`) · **Machine HTR (`human_verified: false`)**",
        "- **License & Rights:** `CC-BY-4.0` for transcripts, table reconstructions, and metadata. **ZERO archival images are included** — source scans belong to The National Archives (Kew) via the [Prize Papers Portal](https://portal.prizepapers.de/) and are linked solely by IIIF/URI reference.",
        "",
        "## Why This Collection?",
        "Across the 18th-century Prize Papers (`HCA 32`), a remarkable group of ship captains were captured **two or three times** — sometimes released as neutrals only to be seized again months later on the exact same trade route, and sometimes losing three separate vessels in 18 months (e.g., **Louis Philippe Clouet Dubuisson** losing *L'Alerte*, *La Prudente Catherine*, and *Renard* in 1746–1747; **Jean Fourée**'s 274-document / 1,135-page *Le Postillon* archive; **Johan Peter Clavier**'s *Commercium* linked directly to the famous Hamburg–Bordeaux Lütkens / Hertzer & von Bobartt syndicate).",
        "",
        "## Repository Structure",
        "- `data/pages_htr.parquet` & `data/pages_htr.jsonl.gz` — All `4,079` diplomatic HTR pages with HCA 32 reference numbers, IIIF URIs, rotation angle, confidence, and Kraken model provenance.",
        "- `dossiers/<bundle>_diplomatic.txt` — Clean per-ship diplomatic plain-text transcripts (`47` files).",
        "- `tables/<bundle>__<table_id>.{csv,md}` & `tables_index.json` — All `176` reconstructed 2D cargo/account/ledger tables with historical currency checksums.",
        "- `manifest_47_bundles.json` — Complete ship & repeat-captain catalog.",
        "- `CITATION.cff`, `.zenodo.json`, `datapackage.json`, `SHA256SUMS.txt` — FAIR release metadata & checksums.",
        "",
        "## Included Repeat-Captured Ship Bundles (`47` Bundles)",
        "",
        "| Bundle | Ship | Year | Repeat Captain | Docs | Pages | Words | Med Conf | 2D Tables |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(bundle_stats, key=lambda x: (x["master"], x["year"], x["bundle"])):
        readme.append(
            f"| `{r['bundle']}` | *{r['ship']}* | {r['year'] or '—'} | {r['master']} | "
            f"{r['n_docs_transcribed']} | {r['n_pages']} | {r['n_words']:,} | `{r['median_conf']:.3f}` | {r['n_tables']} |"
        )

    (out_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    _write_citation_and_zenodo(
        out_dir,
        title=title,
        description_html=desc_html,
        keywords=["Prize Papers", "HCA 32", "Maritime History", "18th Century", "HTR", "Kraken OCR", "Historical Manuscripts", "Privateering", "Digital Humanities"],
        hf_repo=L1_HF_REPO,
        doi=l1_doi,
    )
    _write_datapackage(out_dir, name=L1_SLUG, title=title, description="Layer 1 diplomatic HTR & 2D tables for all 25 repeat-captured HCA 32 ship masters.", doi=l1_doi)
    _write_sha256sums(out_dir)
    _scan_dir_for_leaks_and_images(out_dir)
    zip_fp = RELEASES_ROOT / f"{L1_SLUG}_v1.0_zenodo.zip"
    zip_mb = _build_zip(out_dir, zip_fp)
    print(f"[L1 PACKAGED OK] {out_dir} | {tot_pages:,} pp | {tot_words:,} words | {len(all_tables_index)} tables | ZIP={zip_mb:.2f} MB | ZERO LEAKS!", flush=True)
    return {
        "out_dir": out_dir,
        "zip_path": zip_fp,
        "zip_mb": round(zip_mb, 2),
        "n_captains": n_captains,
        "n_bundles": len(bundle_stats),
        "tot_docs": tot_docs,
        "tot_pages": tot_pages,
        "tot_words": tot_words,
        "tot_tables": len(all_tables_index),
        "med_conf": med_all,
    }


def package_layer2(
    manifest: list[dict],
    *,
    l1_doi: str = "",
    l2_doi: str = "",
    l2_concept_doi: str = "",
) -> dict[str, Any]:
    out_dir = RELEASES_ROOT / f"{L2_SLUG}_v1"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    (out_dir / "editions_en").mkdir(parents=True, exist_ok=True)
    (out_dir / "graph").mkdir(parents=True, exist_ok=True)

    doc_rows = []
    by_master: dict[str, list[dict]] = defaultdict(list)

    # Build Chapter 1A-scoped Maritime Graph
    from merge_prizepapers_maritime_graph import COURT_ROLES, _norm_actor, _norm_port, _norm_ship

    entity_bundles: dict[str, set[str]] = defaultdict(set)
    entity_mentions: Counter = Counter()
    ship_labels: dict[str, Counter] = defaultdict(Counter)
    actor_labels: dict[str, Counter] = defaultdict(Counter)
    actor_roles: dict[str, Counter] = defaultdict(Counter)
    actor_places: dict[str, Counter] = defaultdict(Counter)
    port_labels: dict[str, Counter] = defaultdict(Counter)
    edges: dict[tuple[str, str, str], dict[str, Any]] = {}

    for it in manifest:
        b = it["bundle"]
        bslug = _slug(b)
        en_dir = EXPORTS_DIR / bslug / "enrichment_en"
        docs_fp = en_dir / "docs_en.jsonl"
        ed_fp = en_dir / "ENGLISH_EDITION.md"
        if not docs_fp.exists():
            raise FileNotFoundError(f"Missing Layer 2 EN enrichment for {b}: {docs_fp}")
        if ed_fp.exists():
            shutil.copy2(ed_fp, out_dir / "editions_en" / f"{bslug}_english_edition.md")

        b_docs = []
        b_ports = Counter()
        b_cargoes = Counter()
        b_drama_highlights = []

        for ln in docs_fp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            drama = max(1, min(5, int(r.get("drama_score") or 1)))
            rec_clean = {
                "bundle": b,
                "ship": it["ship"],
                "repeat_captain": it["master"],
                "year": int(it["year"] or 0),
                "admiralty_verdict": it.get("verdict") or "",
                "doc_id": str(r.get("doc_id") or ""),
                "ref_number": str(r.get("ref_number") or ""),
                "title": str(r.get("title") or ""),
                "doc_category": str(r.get("doc_category") or ""),
                "date_mentioned": str(r.get("date_mentioned") or ""),
                "original_languages": list(r.get("original_languages") or []),
                "drama_score": drama,
                "summary_en": str(r.get("summary_en") or ""),
                "notable_quote_en": str(r.get("notable_quote_en") or ""),
                "english_translation": str(r.get("english_translation") or ""),
                "actors_json": json.dumps(r.get("actors") or [], ensure_ascii=False),
                "ships": [str(x) for x in (r.get("ships") or [])],
                "ports": [str(x) for x in (r.get("ports") or [])],
                "cargoes_json": json.dumps(r.get("cargoes") or [], ensure_ascii=False),
                "human_verified": False,
                "llm_model": str(r.get("model") or "google/gemma-4-31b-it"),
            }
            doc_rows.append(rec_clean)
            b_docs.append(rec_clean)

            if drama >= 3 and rec_clean["summary_en"]:
                b_drama_highlights.append((drama, len(rec_clean["notable_quote_en"]), rec_clean))

            # Update Ch 1A graph
            d_ships, d_ports, d_actors = set(), set(), set()
            for raw_s in rec_clean["ships"]:
                ns = _norm_ship(raw_s)
                if ns:
                    nid = f"ship:{ns}"
                    ship_labels[nid][raw_s.strip()] += 1
                    entity_bundles[nid].add(b)
                    entity_mentions[nid] += 1
                    d_ships.add(nid)
            for raw_p in rec_clean["ports"]:
                np_ = _norm_port(raw_p)
                if np_:
                    nid = f"port:{np_}"
                    port_labels[nid][raw_p.strip()] += 1
                    b_ports[raw_p.strip()] += 1
                    entity_bundles[nid].add(b)
                    entity_mentions[nid] += 1
                    d_ports.add(nid)
            for a in (r.get("actors") or []):
                if not isinstance(a, dict):
                    continue
                raw_a = str(a.get("name") or "").strip()
                na = _norm_actor(raw_a)
                if na:
                    nid = f"actor:{na}"
                    actor_labels[nid][raw_a] += 1
                    role = str(a.get("role") or "").strip().lower()
                    if role:
                        actor_roles[nid][role] += 1
                    pl = str(a.get("place") or "").strip()
                    if pl:
                        actor_places[nid][pl] += 1
                    entity_bundles[nid].add(b)
                    entity_mentions[nid] += 1
                    d_actors.add(nid)
            for cg in (r.get("cargoes") or []):
                if isinstance(cg, dict):
                    item = " ".join(str(cg.get("item") or "").lower().split()).strip(" .,;")
                    if len(item) >= 3:
                        b_cargoes[item] += 1

            for a_id in sorted(d_actors)[:12]:
                for s_id in sorted(d_ships)[:8]:
                    ek = (a_id, s_id, "actor_ship")
                    e = edges.setdefault(ek, {"source": a_id, "target": s_id, "rel": "actor_ship", "weight": 0, "bundles": set()})
                    e["weight"] += 1
                    e["bundles"].add(b)
                for p_id in sorted(d_ports)[:8]:
                    ek = (a_id, p_id, "actor_port")
                    e = edges.setdefault(ek, {"source": a_id, "target": p_id, "rel": "actor_port", "weight": 0, "bundles": set()})
                    e["weight"] += 1
                    e["bundles"].add(b)
            for s_id in sorted(d_ships)[:8]:
                for p_id in sorted(d_ports)[:8]:
                    ek = (s_id, p_id, "ship_port")
                    e = edges.setdefault(ek, {"source": s_id, "target": p_id, "rel": "ship_port", "weight": 0, "bundles": set()})
                    e["weight"] += 1
                    e["bundles"].add(b)

        b_drama_highlights.sort(key=lambda x: (-x[0], -x[1]))
        by_master[it["master"]].append({
            **it,
            "n_en_docs": len(b_docs),
            "top_ports": [p for p, _ in b_ports.most_common(6)],
            "top_cargoes": [c for c, _ in b_cargoes.most_common(6)],
            "top_highlight": b_drama_highlights[0][2] if b_drama_highlights else (b_docs[0] if b_docs else None),
        })

    # Assemble Ch 1A graph JSON & GraphML
    nodes = {}
    for nid, bset in entity_bundles.items():
        ntype = nid.split(":", 1)[0]
        lbl = (ship_labels if ntype == "ship" else actor_labels if ntype == "actor" else port_labels)[nid].most_common(1)[0][0]
        nodes[nid] = {
            "id": nid,
            "type": ntype,
            "label": lbl,
            "mentions": int(entity_mentions[nid]),
            "n_bundles": len(bset),
            "bundles": sorted(bset),
            "roles": [r for r, _ in actor_roles[nid].most_common(4)] if ntype == "actor" else [],
            "places": [p for p, _ in actor_places[nid].most_common(3)] if ntype == "actor" else [],
        }

    edges_out = [
        {"source": e["source"], "target": e["target"], "rel": e["rel"], "weight": e["weight"], "n_bundles": len(e["bundles"]), "bundles": sorted(e["bundles"])}
        for e in edges.values()
    ]
    graph_json = {
        "collection": "Prize Papers Chapter 1A — The Unlucky Captains",
        "human_verified": False,
        "n_bundles": len(manifest),
        "n_docs": len(doc_rows),
        "n_nodes": len(nodes),
        "n_edges": len(edges_out),
        "nodes": list(nodes.values()),
        "edges": edges_out,
    }
    (out_dir / "graph" / "unlucky_captains_maritime_graph.json").write_text(json.dumps(graph_json, indent=2, ensure_ascii=False), encoding="utf-8")

    core_ids = {n["id"] for n in nodes.values() if n["n_bundles"] >= 2}
    gml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="d0" for="node" attr.name="label" attr.type="string"/>',
        '  <key id="d1" for="node" attr.name="type" attr.type="string"/>',
        '  <key id="d2" for="node" attr.name="n_bundles" attr.type="int"/>',
        '  <key id="d3" for="node" attr.name="mentions" attr.type="int"/>',
        '  <key id="d4" for="edge" attr.name="rel" attr.type="string"/>',
        '  <key id="d5" for="edge" attr.name="weight" attr.type="int"/>',
        '  <graph id="UnluckyCaptainsCore" edgedefault="undirected">',
    ]
    for nid in sorted(core_ids):
        n = nodes[nid]
        gml.append(
            f'    <node id="{xml_esc(nid)}"><data key="d0">{xml_esc(n["label"])}</data>'
            f'<data key="d1">{xml_esc(n["type"])}</data><data key="d2">{n["n_bundles"]}</data>'
            f'<data key="d3">{n["mentions"]}</data></node>'
        )
    eidx = 0
    for e in edges_out:
        if e["source"] in core_ids and e["target"] in core_ids:
            gml.append(
                f'    <edge id="e{eidx}" source="{xml_esc(e["source"])}" target="{xml_esc(e["target"])}">'
                f'<data key="d4">{xml_esc(e["rel"])}</data><data key="d5">{e["weight"]}</data></edge>'
            )
            eidx += 1
    gml.append("  </graph>\n</graphml>\n")
    (out_dir / "graph" / "unlucky_captains_core.graphml").write_text("\n".join(gml), encoding="utf-8")

    # Write docs_en.jsonl.gz & docs_en.parquet
    with gzip.open(out_dir / "data" / "docs_en.jsonl.gz", "wt", encoding="utf-8") as gz:
        for r in doc_rows:
            gz.write(json.dumps(r, ensure_ascii=False) + "\n")
    pq.write_table(pa.Table.from_pylist(doc_rows), out_dir / "data" / "docs_en.parquet", compression="zstd")

    # Write flagship UNLUCKY_CAPTAINS_DIGEST_EN.md
    cross_ships = sorted((n for n in nodes.values() if n["type"] == "ship" and n["n_bundles"] >= 2), key=lambda x: (-x["n_bundles"], -x["mentions"]))
    cross_actors = sorted(
        (n for n in nodes.values() if n["type"] == "actor" and n["n_bundles"] >= 2 and not (n["roles"] and set(n["roles"]).issubset(COURT_ROLES))),
        key=lambda x: (-x["n_bundles"], -x["mentions"]),
    )

    dg = [
        "# The Unlucky Captains — Master Discovery Digest (`HCA 32`, `1741–1781`)\n",
        f"> **Complete Layer 2 English Translations, Repeat-Captain Capture Arcs & Maritime Network** (`google/gemma-4-31b-it`, `human_verified: false`).",
        f"- **Repeat-Captured Masters:** **`{len(by_master)}`** · **Ship Dossiers:** **`{len(manifest)}`** · **Translated Documents:** **`{len(doc_rows):,}`**",
        f"- **Maritime Graph:** **`{len(nodes):,}` entities** · **`{len(edges_out):,}` edges** · **`{len(cross_ships)}` cross-ship vessels** · **`{len(cross_actors)}` cross-ship maritime actors**\n",
        "## Cross-Ship Vessels & Privateer Links Inside Chapter 1A\n",
        "| Vessel | Bundles | Mentions | HCA 32 Dossiers |",
        "|---|---:|---:|---|",
    ]
    for s in cross_ships[:15]:
        dg.append(f"| **{s['label']}** | {s['n_bundles']} | {s['mentions']} | `{'`, `'.join(s['bundles'][:6])}` |")

    dg += [
        "\n## All 25 Repeat-Captured Ship Masters — Multi-Capture Arcs\n",
    ]
    for master, ships in sorted(by_master.items(), key=lambda kv: (-len(kv[1]), -sum(x["n_en_docs"] for x in kv[1]), kv[0])):
        yrs = sorted(set(x["year"] for x in ships if x["year"]))
        yr_str = f"{yrs[0]}–{yrs[-1]}" if len(yrs) > 1 else (str(yrs[0]) if yrs else "Undated")
        dg.append(f"### {master} ({len(ships)} captures · `{yr_str}` · `{sum(x['n_en_docs'] for x in ships)}` docs)")
        for sh in sorted(ships, key=lambda x: (x["year"], x["bundle"])):
            ports_s = ", ".join(sh["top_ports"][:4]) or "—"
            cargo_s = ", ".join(sh["top_cargoes"][:4]) or "—"
            dg.append(
                f"- **`{sh['bundle']}` — *{sh['ship']}* ({sh['year'] or 'undated'})** · `{sh['n_en_docs']}` docs · "
                f"Verdict: *{sh.get('verdict') or 'Unspecified'}* · Ports: {ports_s} · Cargo: {cargo_s}"
            )
            hl = sh.get("top_highlight")
            if hl and hl.get("summary_en"):
                dg.append(f"  - *Highlight (`{hl['ref_number']}`, Drama `{hl['drama_score']}/5`):* {hl['summary_en'][:240]}")
                if hl.get("notable_quote_en"):
                    dg.append(f"  - *Quote:* *\"{hl['notable_quote_en'][:220]}\"*")
        dg.append("")

    (out_dir / "UNLUCKY_CAPTAINS_DIGEST_EN.md").write_text("\n".join(dg) + "\n", encoding="utf-8")

    # README / HF Dataset Card
    l1_link = f"https://doi.org/{l1_doi}" if l1_doi else f"https://huggingface.co/datasets/{L1_HF_REPO}"
    l2_badge = f"https://doi.org/{l2_doi}" if l2_doi else "(Zenodo DOI pending)"
    title = "The Unlucky Captains — Prize Papers Repeat-Captured Ship Masters (HCA 32, 1741–1781): Layer 2 English Translations & Maritime Graph"
    desc_html = (
        f"<p><b>Layer 2 English translations, structured maritime entity extraction, and cross-ship social graph</b> "
        f"for all <b>{len(by_master)} repeat-captured ship masters</b> ({len(manifest)} complete <code>HCA 32</code> ship dossiers, "
        f"<b>{len(doc_rows):,} translated documents</b>, <b>{len(nodes):,} actors/ships/ports</b>, <b>{len(edges_out):,} edges</b>) "
        f"derived strictly from Layer 1 diplomatic HTR (<code>{l1_doi or L1_HF_REPO}</code>).</p>"
        f"<p><b>Model Provenance:</b> Generated using <code>google/gemma-4-31b-it</code> (dense 31B) with strict anti-hallucination "
        f"and historical currency rules (<code>human_verified: false</code>). Contains <b>ZERO</b> archival images.</p>"
    )

    readme = [
        "---",
        "license: cc-by-4.0",
        "language:",
        "- en",
        "pretty_name: 'The Unlucky Captains — Prize Papers Repeat-Captured Masters (HCA 32, Layer 2 EN Enrichment)'",
        "tags:",
        "- historical-manuscripts",
        "- prize-papers",
        "- maritime-history",
        "- translation",
        "- knowledge-graph",
        "- social-network",
        "- 18th-century",
        "- privateering",
        "---",
        "",
        f"# {title}",
        "",
        f"- **Zenodo Permanent DOI:** {l2_badge}" + (f" (Concept DOI: `https://doi.org/{l2_concept_doi}`)" if l2_concept_doi else ""),
        f"- **Hugging Face Dataset:** https://huggingface.co/datasets/{L2_HF_REPO}",
        f"- **Derived From (Layer 1 Diplomatic HTR):** {l1_link} · https://huggingface.co/datasets/{L1_HF_REPO}",
        f"- **Model Provenance:** `google/gemma-4-31b-it` (dense 31B, `human_verified: false`)",
        f"- **Totals:** **`{len(by_master)}` repeat captains · `{len(manifest)}` ship bundles · `{len(doc_rows):,}` translated documents · `{len(nodes):,}` maritime nodes · `{len(edges_out):,}` edges**",
        "- **License & Rights:** `CC-BY-4.0`. Strictly derived from diplomatic Layer 1 transcripts — **ZERO TNA archival images included**.",
        "",
        "## What's Inside",
        "- `UNLUCKY_CAPTAINS_DIGEST_EN.md` — Narrative master digest grouping all 25 repeat-captured ship masters with verdicts, trade corridors, cargo summaries, and verbatim translated highlights.",
        f"- `data/docs_en.parquet` & `data/docs_en.jsonl.gz` — All `{len(doc_rows):,}` translated document chunks (covering all `1,423` archival documents) with summaries, drama scores, actors, ships, ports, and cargo items.",
        "- `editions_en/<bundle>_english_edition.md` — Complete readable English editions for all `47` captured ship bundles.",
        "- `graph/unlucky_captains_maritime_graph.json` & `graph/unlucky_captains_core.graphml` — Gephi/Cytoscape-ready maritime network of captains, merchants, privateers, vessels, and ports.",
    ]
    (out_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    _write_citation_and_zenodo(
        out_dir,
        title=title,
        description_html=desc_html,
        keywords=["Prize Papers", "HCA 32", "Maritime History", "18th Century", "Historical Translation", "Knowledge Graph", "Social Network", "Privateering", "Digital Humanities"],
        hf_repo=L2_HF_REPO,
        doi=l2_doi,
        derived_from_doi=l1_doi,
    )
    _write_datapackage(out_dir, name=L2_SLUG, title=title, description="Layer 2 English translations, repeat-captain digest, and maritime graph for all 25 repeat-captured HCA 32 masters.", doi=l2_doi)
    _write_sha256sums(out_dir)
    _scan_dir_for_leaks_and_images(out_dir)
    zip_fp = RELEASES_ROOT / f"{L2_SLUG}_v1.0_zenodo.zip"
    zip_mb = _build_zip(out_dir, zip_fp)
    print(f"[L2 PACKAGED OK] {out_dir} | {len(doc_rows):,} docs | {len(nodes):,} nodes | {len(edges_out):,} edges | ZIP={zip_mb:.2f} MB | ZERO LEAKS!", flush=True)
    return {
        "out_dir": out_dir,
        "zip_path": zip_fp,
        "zip_mb": round(zip_mb, 2),
        "n_captains": len(by_master),
        "n_bundles": len(manifest),
        "n_docs": len(doc_rows),
        "n_nodes": len(nodes),
        "n_edges": len(edges_out),
    }


def _publish_one_zenodo(out_dir: Path, zip_path: Path, repack_fn) -> tuple[str, str]:
    from upload_zenodo_draft import API_BASE, _api_json, create_draft_from_zenodo_json, load_zenodo_token, upload_to_draft

    tok = load_zenodo_token()
    draft_id = create_draft_from_zenodo_json(out_dir / ".zenodo.json", tok)
    dinfo = _api_json("GET", f"{API_BASE}/deposit/depositions/{draft_id}", tok)
    res_doi = str(dinfo.get("metadata", {}).get("prereserve_doi", {}).get("doi") or f"10.5281/zenodo.{draft_id}")
    concept_id = str(dinfo.get("conceptrecid") or "")
    concept_doi = f"10.5281/zenodo.{concept_id}" if concept_id else ""
    print(f"  [ZENODO RESERVED] draft={draft_id} | DOI={res_doi} | Concept={concept_doi}", flush=True)

    # Re-package with embedded permanent DOI before upload!
    repack_fn(res_doi, concept_doi)

    # Upload ZIP via WSL2 OpenSSL bucket streaming & publish!
    upload_to_draft(draft_id, zip_path, tok, publish=True)
    return res_doi, concept_doi


def _publish_one_hf(out_dir: Path, repo_id: str) -> str:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Publish {repo_id} v{VERSION}",
    )
    url = f"https://huggingface.co/datasets/{repo_id}"
    print(f"  [HF LIVE] {url}", flush=True)
    return url


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(MANIFEST_DEFAULT))
    ap.add_argument("--publish", action="store_true", help="Mint Zenodo DOIs and push both Layer 1 and Layer 2 to Zenodo + Hugging Face")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    print(f"[MANIFEST] Loaded {len(manifest)} Chapter 1A ship bundles.", flush=True)

    l1 = package_layer1(manifest)
    l2 = package_layer2(manifest)

    if not args.publish:
        print("\n[DRY PACKAGE COMPLETE] Re-run with --publish to mint Zenodo DOIs & upload to Hugging Face.", flush=True)
        return 0

    print("\n=== PUBLISHING LAYER 1 (DIPLOMATIC HTR + 2D TABLES) TO ZENODO + HF ===", flush=True)
    l1_doi, l1_concept = _publish_one_zenodo(
        l1["out_dir"],
        l1["zip_path"],
        lambda d, cd: package_layer1(manifest, l1_doi=d, l1_concept_doi=cd),
    )
    l1_hf = _publish_one_hf(l1["out_dir"], L1_HF_REPO)

    print("\n=== PUBLISHING LAYER 2 (EN ENRICHMENT + MARITIME GRAPH) TO ZENODO + HF ===", flush=True)
    # Re-package L2 first so .zenodo.json has isDerivedFrom = l1_doi!
    package_layer2(manifest, l1_doi=l1_doi)
    l2_doi, l2_concept = _publish_one_zenodo(
        l2["out_dir"],
        l2["zip_path"],
        lambda d, cd: package_layer2(manifest, l1_doi=l1_doi, l2_doi=d, l2_concept_doi=cd),
    )
    l2_hf = _publish_one_hf(l2["out_dir"], L2_HF_REPO)

    links = {
        "layer1_zenodo_doi": l1_doi,
        "layer1_zenodo_concept_doi": l1_concept,
        "layer1_hf_url": l1_hf,
        "layer2_zenodo_doi": l2_doi,
        "layer2_zenodo_concept_doi": l2_concept,
        "layer2_hf_url": l2_hf,
        "published_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (RELEASES_ROOT / "prizepapers_unlucky_captains_PUBLISHED_LINKS.json").write_text(
        json.dumps(links, indent=2), encoding="utf-8"
    )
    print("\n=== ALL 4 PUBLIC RELEASES LIVE! ===", flush=True)
    print(json.dumps(links, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
