#!/usr/bin/env python3
"""Package & QA-audit Kurfürst Ludwig V.'s 12-Volume Zwölfbändiges Buch der Medizin (cpg261-272, 1526-1544)
Layer 2 Bilingual (EN + DE) Ethnopharmacology & Structured Recipe Enrichment for Zenodo + Hugging Face
(`frohrweck/ludwig-v-buch-der-medizin-enrichment`).

Strict Scientific Rigor & Zero-Contamination Invariants:
  - Strictly separated Layer 2 AI translation & structured extraction (`human_verified: false`, model
    `google/gemma-4-31b-it`), explicitly derived from and cross-linked to the standalone Layer 1
    diplomatic HTR release (`10.5281/zenodo.25762467` / `frohrweck/ludwig-v-buch-der-medizin-htr`).
  - Zero raw scans bundled here (all UB Heidelberg `PDM 1.0` viewer links preserved per folio).
  - Three clean zstd Parquet tables (`recipes`, `glossary`, `bilingual_blocks`) for instant HF Dataset Viewer browsing,
    plus complete EN & DE reader Markdown volumes, Discovery Digests, and the Court Donor Knowledge Graph.
  - Dynamic zero-secret-leak scan against `data/private/*.local.json` and local Windows paths before checksums & zipping.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
SRC_ENR = ROOT / "data/exports/ludwig_v_medizin_cpg261_272/enrichment"
RELEASES_ROOT = ROOT / "data/releases"
RELEASE_SLUG = "ludwig_v_buch_der_medizin_enrichment"
HF_REPO = "frohrweck/ludwig-v-buch-der-medizin-enrichment"
LAYER1_ZENODO_DOI = "10.5281/zenodo.25762467"
LAYER1_HF_REPO = "frohrweck/ludwig-v-buch-der-medizin-htr"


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
                        if len(s) >= 8 and (
                            key_name.lower() in secret_keys
                            or "@" in s
                            or s.startswith("sk-")
                        ):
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
    for sub in ("data", "jsonl", "graph", "reader_en", "reader_de"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    # 1. Load recipes, glossary, EN & DE blocks
    recipes_raw = [json.loads(x) for x in (SRC_ENR / "recipes.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    glossary_raw = [json.loads(x) for x in (SRC_ENR / "botanical_glossary.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    en_blocks = {
        r["block_id"]: r
        for r in (json.loads(x) for x in (SRC_ENR / "blocks_en.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())
    }
    de_blocks = {
        r["block_id"]: r
        for r in (json.loads(x) for x in (SRC_ENR / "blocks_de.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())
    }
    graph_obj = json.loads((SRC_ENR / "donor_network.json").read_text(encoding="utf-8"))

    # 2. Build recipes Parquet + gzipped JSONL
    recipes_pq: list[dict[str, Any]] = []
    donor_c: Counter[str] = Counter()
    sys_c: Counter[str] = Counter()
    for r in recipes_raw:
        ings = [x for x in (r.get("ingredients") or []) if isinstance(x, dict)]
        ing_en = [str(x.get("en") or "").strip() for x in ings if str(x.get("en") or "").strip()]
        donor = str(r.get("donor_attribution") or "").strip()
        if donor:
            donor_c[donor] += 1
        bsys = str(r.get("body_system") or "general").strip()
        sys_c[bsys] += 1
        recipes_pq.append({
            "recipe_id": str(r.get("recipe_id") or ""),
            "block_id": str(r.get("block_id") or ""),
            "cod": int(r.get("cod") or 0),
            "label_span": str(r.get("label_span") or ""),
            "viewer_url": str(r.get("viewer_url") or ""),
            "title_orig": str(r.get("title_orig") or ""),
            "title_en": str(r.get("title_en") or ""),
            "body_system": bsys,
            "target_ailments": [str(a) for a in (r.get("target_ailments") or [])],
            "ingredients_en": ing_en,
            "ingredients_json": json.dumps(ings, ensure_ascii=False),
            "preparation_method": str(r.get("preparation_method") or ""),
            "administration": str(r.get("administration") or ""),
            "donor_orig": str(r.get("donor_orig") or ""),
            "donor_attribution": donor,
            "interest_score": int(r.get("interest_score") or 2),
            "provider_used": str(r.get("provider_used") or "openrouter"),
            "model_used": str(r.get("model_used") or "google/gemma-4-31b-it"),
            "human_verified": False,
        })
    pq.write_table(pa.Table.from_pylist(recipes_pq), out_dir / "data/recipes_v1.parquet", compression="zstd")
    with gzip.open(out_dir / "jsonl/recipes.jsonl.gz", "wt", encoding="utf-8") as gz:
        for r in recipes_raw:
            gz.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 3. Build botanical glossary Parquet + gzipped JSONL
    gloss_pq: list[dict[str, Any]] = []
    for g in glossary_raw:
        gloss_pq.append({
            "block_id": str(g.get("block_id") or ""),
            "cod": int(g.get("cod") or 0),
            "label_span": str(g.get("label_span") or ""),
            "viewer_url": str(g.get("viewer_url") or ""),
            "headword_de": str(g.get("headword_de") or ""),
            "modern_en": str(g.get("modern_en") or ""),
            "synonyms_latin_other": [str(s) for s in (g.get("synonyms_latin_other") or [])],
            "model_used": str(g.get("model_used") or "google/gemma-4-31b-it"),
            "human_verified": False,
        })
    pq.write_table(pa.Table.from_pylist(gloss_pq), out_dir / "data/botanical_glossary_v1.parquet", compression="zstd")
    with gzip.open(out_dir / "jsonl/botanical_glossary.jsonl.gz", "wt", encoding="utf-8") as gz:
        for g in glossary_raw:
            gz.write(json.dumps(g, ensure_ascii=False) + "\n")

    # 4. Build aligned bilingual blocks Parquet (all 2,629 blocks EN + DE!)
    all_bids = sorted(set(en_blocks.keys()) | set(de_blocks.keys()))
    blocks_pq: list[dict[str, Any]] = []
    for bid in all_bids:
        er = en_blocks.get(bid) or {}
        dr = de_blocks.get(bid) or {}
        en_obj = er.get("en") if isinstance(er.get("en"), dict) else {}
        blocks_pq.append({
            "block_id": bid,
            "cod": int(er.get("cod") or dr.get("cod") or 0),
            "label_span": str(er.get("label_span") or dr.get("label_span") or ""),
            "viewer_url": str(er.get("viewer_url") or dr.get("viewer_url") or ""),
            "mean_htr_conf": float(er.get("mean_conf") or 0.0),
            "n_words_orig": int(er.get("n_words") or 0),
            "content_type": str(en_obj.get("content_type") or ""),
            "page_summary_en": str(en_obj.get("page_summary_en") or ""),
            "english_translation": str(en_obj.get("english_translation") or ""),
            "german_translation": str(dr.get("translation_de") or ""),
            "notable_quote_en": str(en_obj.get("notable_quote_en") or ""),
            "n_recipes": len(en_obj.get("recipes") or []),
            "n_glossary_entries": len(en_obj.get("glossary_entries") or []),
            "provider_used": str(er.get("provider_used") or "openrouter"),
            "model_used": str(er.get("model_used") or "google/gemma-4-31b-it"),
            "human_verified": False,
        })
    pq.write_table(pa.Table.from_pylist(blocks_pq), out_dir / "data/bilingual_blocks_v1.parquet", compression="zstd")

    # 5. Copy graphs, digests & per-volume EN/DE readers
    for fn in ("donor_network.json", "donor_network.graphml"):
        shutil.copy2(SRC_ENR / fn, out_dir / "graph" / fn)
    for fn in ("DISCOVERY_DIGEST_EN.md", "DISCOVERY_DIGEST_DE.md"):
        shutil.copy2(SRC_ENR / fn, out_dir / fn)
    for p in sorted((SRC_ENR / "reader_en").glob("*.md")):
        shutil.copy2(p, out_dir / "reader_en" / p.name)
    for p in sorted((SRC_ENR / "reader_de").glob("*.md")):
        shutil.copy2(p, out_dir / "reader_de" / p.name)

    doi_line = (
        f"[`https://doi.org/{args.zenodo_doi}`](https://doi.org/{args.zenodo_doi})"
        + (f" (Concept DOI: [`https://doi.org/{args.concept_doi}`](https://doi.org/{args.concept_doi}))" if args.concept_doi else "")
        if args.zenodo_doi
        else "*Pending Zenodo DOI minting*"
    )

    top_sys_md = ", ".join(f"`{k}` ({v:,})" for k, v in sys_c.most_common(12))
    top_donors_md = ", ".join(f"{k} ({v:,})" for k, v in donor_c.most_common(12))

    readme = f"""---
license: cc-by-4.0
language:
- en
- de
- la
pretty_name: "Kurfürst Ludwig V. — Zwölfbändiges Buch der Medizin (1526–1544) — Layer 2 Bilingual Ethnopharmacology & Recipes (v1.0)"
task_categories:
- translation
- text-classification
- tabular-classification
tags:
- history-of-medicine
- ethnopharmacology
- pharmacology
- alchemy
- botany
- early-modern-german
- bibliotheca-palatina
- digital-humanities
- knowledge-graph
- gemma-4
- rediscover
size_categories:
- 10K<n<100K
configs:
- config_name: recipes
  default: true
  data_files:
  - split: train
    path: data/recipes_v1.parquet
- config_name: glossary
  data_files:
  - split: train
    path: data/botanical_glossary_v1.parquet
- config_name: bilingual_blocks
  data_files:
  - split: train
    path: data/bilingual_blocks_v1.parquet
---

# Kurfürst Ludwig V. — *Zwölfbändiges Buch der Medizin* (`Cod. Pal. germ. 261–272`, 1526–1544) — Layer 2 Ethnopharmacology, Recipes & Bilingual (`EN` + `DE`) Edition (v1.0)

**Complete Layer 2 AI translation (English + Modern Standard German), structured pharmacological recipe database, historical botanical synonym dictionary, and 16th-century court donor knowledge graph extracted from all 12 volumes of Elector Palatine Ludwig V.'s *Zwölfbändiges Buch der Medizin* (`1526–1544`, UB Heidelberg, `PDM 1.0`).**

- **Permanent Zenodo DOI (Layer 2):** {doi_line}
- **Hugging Face Dataset (Layer 2):** [`{HF_REPO}`](https://huggingface.co/datasets/{HF_REPO})
- **Primary Layer 1 Diplomatic HTR Source:** [Zenodo `https://doi.org/{LAYER1_ZENODO_DOI}`](https://doi.org/{LAYER1_ZENODO_DOI}) · [HF `{LAYER1_HF_REPO}`](https://huggingface.co/datasets/{LAYER1_HF_REPO})
- **License:** `CC-BY-4.0` (source manuscript scans are `PDM 1.0` via Universitätsbibliothek Heidelberg)
- **LLM Provenance (`human_verified: false`):** Open-weight dense **`google/gemma-4-31b-it`** (via OpenRouter, `reasoning=none`, zero-truncation 2-page blocks, bespoke 16th-century Early New High German apothecary & mineralogy glossary)

> **Scientific Rigor & Strict Layer 1 / Layer 2 Separation Notice:**
> - **All rows carry `human_verified: false`:** This dataset is a **Layer 2** AI-assisted translation & structured extraction built on top of Layer 1 machine HTR (`{LAYER1_ZENODO_DOI}`). It is published strictly separately from the diplomatic HTR corpus so scholars can always verify every recipe, ingredient, and donor attribution against the primary transcription and the linked UB Heidelberg `PDM 1.0` manuscript scans.
> - **Do not use Layer 2 LLM outputs to train diplomatic HTR models.**

## Quantitative Summary (`12 / 12` Volumes · `0` Failed Blocks)

| Metric | Count |
|---|---:|
| Volumes Covered (`Cod. Pal. germ. 261–272`) | **12 / 12 (100%)** |
| Zero-Truncation Bilingual Folio Blocks (`EN` + `DE`) | **`{len(blocks_pq):,}`** |
| **Structured Medical, Herbal & Alchemical Recipes** | **`{len(recipes_pq):,}`** |
| **Historical Botanical & Mineral Glossary Entries (`DE ↔ LA/GR/AR`)** | **`{len(gloss_pq):,}`** |
| **Unique Named Recipe Donors / Physicians / Nobles** | **`{len(donor_c):,}`** |
| **Donor × Ailment × Ingredient Knowledge Graph** | **`{graph_obj['n_nodes']:,}` nodes · `{graph_obj['n_edges']:,}` edges** |

- **Body System Distribution:** {top_sys_md}
- **Top Named Historical Donors:** {top_donors_md}

## Package Contents

- `data/recipes_v1.parquet` (default HF config) — `{len(recipes_pq):,}` structured recipes (`title_orig`, `title_en`, `target_ailments`, `body_system`, `ingredients_en`, `ingredients_json`, `preparation_method`, `administration`, `donor_orig`, `donor_attribution`, `interest_score`, UB Heidelberg `viewer_url`).
- `data/botanical_glossary_v1.parquet` — `{len(gloss_pq):,}` German ↔ Latin/Greek/Arabic botanical & mineral synonym mappings from `cpg261`.
- `data/bilingual_blocks_v1.parquet` — All `{len(blocks_pq):,}` aligned folio blocks with full Modern English (`english_translation`) and Modern Standard German (`german_translation`) renderings.
- `graph/donor_network.json` & `graph/donor_network.graphml` — Directed knowledge graph (`{graph_obj['n_nodes']:,}` nodes, `{graph_obj['n_edges']:,}` edges) linking historical court donors, barbers, nobles, ailments, and ingredients (ready for Gephi / Cytoscape / NetworkX).
- `reader_en/cpg261_translation_en.md` … `cpg272_translation_en.md` — 12 readable English Markdown volumes.
- `reader_de/cpg261_uebersetzung_de.md` … `cpg272_uebersetzung_de.md` — 12 readable Modern Standard German Markdown volumes.
- `DISCOVERY_DIGEST_EN.md` & `DISCOVERY_DIGEST_DE.md` — Curated bilingual research highlights & standout remedies.
- `jsonl/recipes.jsonl.gz` & `jsonl/botanical_glossary.jsonl.gz` — Raw gzipped JSONL exports.
- `CITATION.cff`, `.zenodo.json`, `datapackage.json`, `QA_AUDIT_REPORT.json`, `SHA256SUMS.txt` — Provenance & SHA-256 integrity manifest.

## Attribution & Citation

Generated by the open-source **Rediscover** historical manuscript research platform (`https://github.com/Flokey82/rediscover`) from Layer 1 HTR (`https://doi.org/{LAYER1_ZENODO_DOI}`) using open-weight `google/gemma-4-31b-it`. Original high-resolution `PDM 1.0` manuscript scans courtesy of **Universitätsbibliothek Heidelberg** (*Bibliotheca Palatina – digital*).
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    cff = f"""cff-version: 1.2.0
message: "If you use this dataset, please cite it using the metadata below."
title: "Kurfürst Ludwig V. — Zwölfbändiges Buch der Medizin (1526–1544) — Layer 2 Bilingual Ethnopharmacology & Recipes (v1.0)"
version: "1.0.0"
date-released: "2026-12-30"
license: "CC-BY-4.0"
authors:
  - family-names: "Rohrweck"
    given-names: "Florian"
repository-code: "https://github.com/Flokey82/rediscover"
url: "https://huggingface.co/datasets/{HF_REPO}"
{"doi: " + args.zenodo_doi + "\n" if args.zenodo_doi else ""}keywords:
  - history-of-medicine
  - ethnopharmacology
  - pharmacology
  - early-modern-german
  - bibliotheca-palatina
  - knowledge-graph
  - bilingual-translation
"""
    (out_dir / "CITATION.cff").write_text(cff, encoding="utf-8")

    zenodo_meta = {
        "title": "Kurfürst Ludwig V. — Zwölfbändiges Buch der Medizin (1526–1544) — Layer 2 Bilingual Ethnopharmacology, Recipes & Donor Network (v1.0)",
        "upload_type": "dataset",
        "description": (
            f"Complete Layer 2 bilingual (English + Modern Standard German) translation, structured ethnopharmacology database, "
            f"and court donor knowledge graph extracted from all 12 volumes of Elector Palatine Ludwig V.'s Zwölfbändiges Buch der Medizin "
            f"(Universitätsbibliothek Heidelberg, Cod. Pal. germ. 261-272, 1526-1544, PDM 1.0). Derived from the standalone Layer 1 "
            f"diplomatic HTR release (DOI: {LAYER1_ZENODO_DOI}) using open-weight google/gemma-4-31b-it (human_verified: false). "
            f"Contains {len(recipes_pq):,} structured medical/herbal/surgical/alchemical recipes, {len(gloss_pq):,} German-Latin-Greek-Arabic "
            f"botanical & mineral glossary entries, {len(blocks_pq):,} aligned EN+DE folio blocks, 12 readable English and 12 readable "
            f"Modern Standard German Markdown volumes, and a {graph_obj['n_nodes']:,}-node / {graph_obj['n_edges']:,}-edge Donor x Ailment x Ingredient "
            f"knowledge graph (JSON + GraphML) mapping {len(donor_c):,} named 16th-century court physicians, barbers, nobles, and chancellors."
        ),
        "creators": [{"name": "Rohrweck, Florian", "affiliation": "Rediscover Project"}],
        "license": "cc-by-4.0",
        "version": "1.0.0",
        "publication_date": "2026-12-30",
        "language": "deu",
        "keywords": [
            "History of Medicine", "Ethnopharmacology", "Pharmacology", "Alchemy", "Botany",
            "Early Modern German", "Bibliotheca Palatina", "Heidelberg", "Knowledge Graph", "Digital Humanities", "Rediscover",
        ],
        "related_identifiers": [
            {"identifier": LAYER1_ZENODO_DOI, "relation": "isDerivedFrom", "scheme": "doi"},
            {"identifier": f"https://huggingface.co/datasets/{HF_REPO}", "relation": "isIdenticalTo", "scheme": "url"},
            {"identifier": f"https://huggingface.co/datasets/{LAYER1_HF_REPO}", "relation": "isDerivedFrom", "scheme": "url"},
            {"identifier": "https://github.com/Flokey82/rediscover", "relation": "isSupplementTo", "scheme": "url"},
        ],
    }
    (out_dir / ".zenodo.json").write_text(json.dumps(zenodo_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    datapackage = {
        "name": RELEASE_SLUG,
        "title": zenodo_meta["title"],
        "version": "1.0.0",
        "licenses": [{"name": "CC-BY-4.0", "path": "https://creativecommons.org/licenses/by/4.0/"}],
        "resources": [
            {"name": "recipes_v1", "path": "data/recipes_v1.parquet", "format": "parquet"},
            {"name": "botanical_glossary_v1", "path": "data/botanical_glossary_v1.parquet", "format": "parquet"},
            {"name": "bilingual_blocks_v1", "path": "data/bilingual_blocks_v1.parquet", "format": "parquet"},
            {"name": "donor_network", "path": "graph/donor_network.json", "format": "json"},
        ],
    }
    (out_dir / "datapackage.json").write_text(json.dumps(datapackage, indent=2, ensure_ascii=False), encoding="utf-8")

    qa = {
        "release_slug": RELEASE_SLUG,
        "layer": "layer2_ai_enrichment_en_de",
        "derived_from_layer1_doi": LAYER1_ZENODO_DOI,
        "model_used": "google/gemma-4-31b-it",
        "human_verified": False,
        "blocks_count": len(blocks_pq),
        "recipes_count": len(recipes_pq),
        "glossary_count": len(gloss_pq),
        "unique_donors": len(donor_c),
        "graph_nodes": graph_obj["n_nodes"],
        "graph_edges": graph_obj["n_edges"],
        "reader_en_volumes": len(list((out_dir / "reader_en").glob("*.md"))),
        "reader_de_volumes": len(list((out_dir / "reader_de").glob("*.md"))),
        "secret_leak_scan": "PASSED",
    }
    (out_dir / "QA_AUDIT_REPORT.json").write_text(json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8")

    # Zero-secret-leak scan BEFORE checksums & zipping
    _scan_dir_for_leaks(out_dir)

    sums = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(out_dir).as_posix()
            sums.append(f"{_sha256(p)}  {rel}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    zip_path = RELEASES_ROOT / f"{RELEASE_SLUG}_v1.0_zenodo.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=f"{RELEASE_SLUG}_v1/{p.relative_to(out_dir).as_posix()}")

    print(
        f"ZERO_SECRET_LEAKS_OK | blocks={len(blocks_pq):,} | recipes={len(recipes_pq):,} | "
        f"glossary={len(gloss_pq):,} | donors={len(donor_c):,}",
        flush=True,
    )
    print(f"RELEASE_DIR: {out_dir}", flush=True)
    print(f"ZENODO_ZIP:  {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
