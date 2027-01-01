#!/usr/bin/env python3
"""Package & QA-audit FOUR strictly layer-separated & license-segregated bavarikon releases
for Zenodo + Hugging Face:

  GROUP A — Bavarian Rural Courts (`CC-BY-4.0`, source scans `PDM 1.0` + `CC0` metadata):
    1. Layer 1 (`v2.0` — Diplomatic HTR ONLY, superseding `10.5281/zenodo.25756311` under Concept `25756310`):
       `data/releases/bavarian_rural_courts_htr_v2/` + `bavarian_rural_courts_htr_v2.0_zenodo.zip`
       -> HF `frohrweck/bavarian-rural-courts-htr`
    2. Layer 2 (`v1.0` — Dense `google/gemma-4-31b-it` EN+DE Enrichment & Village Social Graph):
       `data/releases/bavarian_rural_courts_enrichment_v1/` + `bavarian_rural_courts_enrichment_v1.0_zenodo.zip`
       -> HF `frohrweck/bavarian-rural-courts-enrichment`

  GROUP B — Bavarian Peasant Revolt 1705/06 (`CC-BY-NC-SA-4.0`, ZERO raw images!):
    3. Layer 1 (`v2.0` — Diplomatic OCR ONLY, superseding `10.5281/zenodo.25756368` under Concept `25756367`):
       `data/releases/bavarian_peasant_revolt_1705_ocr_v2/` + `bavarian_peasant_revolt_1705_ocr_v2.0_zenodo.zip`
       -> HF `frohrweck/bavarian-peasant-revolt-1705-ocr`
    4. Layer 2 (`v1.0` — Dense `google/gemma-4-31b-it` EN+DE Enrichment & Peasant Revolt Social Graph):
       `data/releases/bavarian_peasant_revolt_1705_enrichment_v1/` + `bavarian_peasant_revolt_1705_enrichment_v1.0_zenodo.zip`
       -> HF `frohrweck/bavarian-peasant-revolt-1705-enrichment`

Strict Scientific Rigor & Zero-Leakage Invariants Enforced Automatically:
  - Strict two-layer epistemic separation: Layer 1 releases contain ZERO LLM outputs; Layer 2 releases
    contain ZERO raw scans and link back via `isDerivedFrom` to Layer 1 Concept & Version DOIs.
  - Dynamic secret & path scanner against `data/private/*.json`, Windows/WSL paths, and email addresses.
  - Explicit `human_verified: false` on 100% of machine HTR/OCR and Layer 2 LLM rows.
  - Generates zstd Parquet tables (instant HF Dataset Viewer for BOTH Layer 1 & Layer 2!),
    `README.md`, `CITATION.cff`, `.zenodo.json`, `datapackage.json`, `QA_AUDIT_REPORT.json`,
    `SHA256SUMS.txt`, and 1-click Zenodo `.zip` archives.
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
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xesc

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = ROOT / "data/exports/bavarikon_rural_courts"
RELEASES_ROOT = ROOT / "data/releases"
TODAY_ISO = date.today().isoformat()

RURAL_CONCEPT_DOI = "10.5281/zenodo.25756310"
RURAL_V1_DOI = "10.5281/zenodo.25756311"
RURAL_L2_CONCEPT_DOI = "10.5281/zenodo.25871621"
REVOLT_CONCEPT_DOI = "10.5281/zenodo.25756367"
REVOLT_V1_DOI = "10.5281/zenodo.25756368"
REVOLT_L2_CONCEPT_DOI = "10.5281/zenodo.25871624"

BOOK_META: dict[int, dict[str, Any]] = {
    1: {
        "slug": "01_wasserburg_wendelbuecher_1598_1612",
        "title_de": "Wendelbücher des Stadtgerichts Wasserburg am Inn (1598–1612)",
        "title_en": "Wasserburg am Inn Municipal Court Fine & Misdemeanor Ledgers (1598–1612)",
        "archive": "Stadtarchiv Wasserburg am Inn (via bavarikon)",
        "bavarikon_id": "bav:AWA-AKT-00000BAV80039005",
        "bavarikon_url": "https://www.bavarikon.de/object/bav:AWA-AKT-00000BAV80039005",
        "years": "1598–1612",
        "year_start": 1598,
        "year_end": 1612,
        "script": "German Kanzleischrift (handwritten)",
        "image_license": "PDM 1.0",
        "metadata_license": "CC0-1.0",
        "de_file": "01_Wasserburg_Wendelbuecher_1598_1612_uebersetzung_de.md",
        "en_file": "01_Wasserburg_Wendelbuecher_1598_1612_translation_en.md",
    },
    2: {
        "slug": "02_brandstetten_verhoer_1762_1799",
        "title_de": "Brief- und Verhörprotokoll der Hofmark Brandstetten (1762–1799)",
        "title_en": "Hofmark Brandstetten Manor Court Interrogation & Deed Protocols (1762–1799)",
        "archive": "Stadtarchiv Wasserburg am Inn (via bavarikon)",
        "bavarikon_id": "bav:AWA-AKT-00000BAV80039019",
        "bavarikon_url": "https://www.bavarikon.de/object/bav:AWA-AKT-00000BAV80039019",
        "years": "1762–1799",
        "year_start": 1762,
        "year_end": 1799,
        "script": "German Kurrent (handwritten)",
        "image_license": "PDM 1.0",
        "metadata_license": "CC0-1.0",
        "de_file": "02_Brandstetten_Verhoerprotokoll_1762_1799_uebersetzung_de.md",
        "en_file": "02_Brandstetten_Verhoerprotokoll_1762_1799_translation_en.md",
    },
    3: {
        "slug": "03_wasserburg_ratsprotokoll_1620",
        "title_de": "Ratsprotokoll der Stadt Wasserburg am Inn (1620)",
        "title_en": "Wasserburg am Inn Town Council Minutes (1620)",
        "archive": "Stadtarchiv Wasserburg am Inn (via bavarikon)",
        "bavarikon_id": "bav:AWA-AKT-00000BAV80038194",
        "bavarikon_url": "https://www.bavarikon.de/object/bav:AWA-AKT-00000BAV80038194",
        "years": "1620",
        "year_start": 1620,
        "year_end": 1620,
        "script": "German Kanzleischrift (handwritten)",
        "image_license": "PDM 1.0",
        "metadata_license": "CC0-1.0",
        "de_file": "03_Wasserburg_Ratsprotokoll_1620_uebersetzung_de.md",
        "en_file": "03_Wasserburg_Ratsprotokoll_1620_translation_en.md",
    },
    4: {
        "slug": "04_thum_vs_froehlich_1620",
        "title_de": "Streitsache Christoph Thum gegen Hans Fröhlich wegen Injurien (1620)",
        "title_en": "Slander Lawsuit: Christoph Thum vs. Hans Fröhlich (1620)",
        "archive": "Stadtarchiv Wasserburg am Inn (via bavarikon)",
        "bavarikon_id": "bav:AWA-AKT-00000BAV80037129",
        "bavarikon_url": "https://www.bavarikon.de/object/bav:AWA-AKT-00000BAV80037129",
        "years": "1620",
        "year_start": 1620,
        "year_end": 1620,
        "script": "German Kanzleischrift (handwritten)",
        "image_license": "PDM 1.0",
        "metadata_license": "CC0-1.0",
        "de_file": "04_Thum_gegen_Froehlich_1620_uebersetzung_de.md",
        "en_file": "04_Thum_vs_Froehlich_1620_translation_en.md",
    },
    6: {
        "slug": "06_bauernaufstand_teil1_1705",
        "title_de": "Akten zur Geschichte des bairischen Bauernaufstandes 1705/06 — Teil 1: Das Jahr 1705 (ed. Riezler & Wallmenich, 1912)",
        "title_en": "Acts on the History of the Bavarian Peasant Revolt 1705/06 — Part 1: Year 1705 (1912 ed.)",
        "archive": "Bayerische Staatsbibliothek / MDZ (via bavarikon)",
        "bavarikon_id": "bav:BSB-MDZ-00000BSB00125711",
        "bavarikon_url": "https://www.bavarikon.de/object/bav:BSB-MDZ-00000BSB00125711",
        "years": "1705 (1912 ed.)",
        "year_start": 1705,
        "year_end": 1705,
        "script": "German Fraktur / Antiqua (printed source edition)",
        "image_license": "CC-BY-NC-SA-4.0",
        "metadata_license": "CC0-1.0",
        "de_file": "06_Bauernaufstand_Teil1_1705_uebersetzung_de.md",
        "en_file": "06_Bauernaufstand_Part1_1705_translation_en.md",
    },
    5: {
        "slug": "05_bauernaufstand_1705_1706",
        "title_de": "Akten zur Geschichte des bairischen Bauernaufstandes 1705/06 — Teile 2 & 3 (ed. Riezler & Wallmenich, 1914–1915)",
        "title_en": "Acts on the History of the Bavarian Peasant Revolt 1705/06 — Parts 2 & 3 (1914–1915 ed.)",
        "archive": "Bayerische Staatsbibliothek / MDZ (via bavarikon)",
        "bavarikon_id": "bav:BSB-MDZ-00000BSB00125710",
        "bavarikon_url": "https://www.bavarikon.de/object/bav:BSB-MDZ-00000BSB00125710",
        "years": "1705–1719 (1914–1915 ed.)",
        "year_start": 1705,
        "year_end": 1719,
        "script": "German Fraktur / Antiqua (printed source edition)",
        "image_license": "CC-BY-NC-SA-4.0",
        "metadata_license": "CC0-1.0",
        "de_file": "05_Bauernaufstand_Teile2_3_1705_1719_uebersetzung_de.md",
        "en_file": "05_Bauernaufstand_Parts2_3_1705_1719_translation_en.md",
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_forbidden_patterns() -> list[str]:
    pats = [
        r"C:\\Users\\",
        r"c:/Users/",
        r"Flervius",
        r"/mnt/c/",
        r"192\.168\.",
        r"sk-or-v1-",
        r"[A-Za-z0-9._%+-]+@gmail\.com",
    ]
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
                            pats.append(re.escape(s))
                            if "@" in s:
                                pats.append(re.escape(s.split("@")[0]))
                    elif isinstance(x, dict):
                        for k, v in x.items():
                            _walk(v, str(k))
                    elif isinstance(x, list):
                        for v in x:
                            _walk(v, kname)

                _walk(obj)
            except Exception:
                pass
    return list(dict.fromkeys(pats))


FORBIDDEN_PATTERNS = _load_forbidden_patterns()


def _scan_zero_leaks(out_dir: Path, release_slug: str) -> None:
    leaks: list[str] = []
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() in (".jpg", ".jpeg", ".png", ".parquet", ".gz", ".zip"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in FORBIDDEN_PATTERNS:
            if re.search(pat, txt, flags=re.IGNORECASE):
                leaks.append(f"{p.relative_to(out_dir)} matched forbidden pattern")
                break
    for gp in sorted(out_dir.rglob("*.jsonl.gz")):
        with gzip.open(gp, "rt", encoding="utf-8") as fh:
            sample_txt = fh.read()
        for pat in FORBIDDEN_PATTERNS:
            if re.search(pat, sample_txt, flags=re.IGNORECASE):
                leaks.append(f"{gp.relative_to(out_dir)} matched forbidden pattern")
                break
    if leaks:
        raise RuntimeError(f"ZERO-LEAKAGE QA FAILED for {release_slug}:\n" + "\n".join(leaks[:20]))


def _finalize_package(out_dir: Path, zip_path: Path, release_slug: str, title_en: str, version: str, license_spdx: str) -> int:
    files_for_dp = [p for p in sorted(out_dir.rglob("*")) if p.is_file() and p.name not in ("SHA256SUMS.txt", "datapackage.json")]
    dp = {
        "profile": "data-package",
        "name": release_slug.replace("_", "-"),
        "title": title_en,
        "version": version,
        "licenses": [{"name": license_spdx}],
        "resources": [
            {"path": str(p.relative_to(out_dir)).replace("\\", "/"), "bytes": p.stat().st_size, "hash": f"sha256:{_sha256(p)}"}
            for p in files_for_dp
        ],
    }
    (out_dir / "datapackage.json").write_text(json.dumps(dp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    all_files = [p for p in sorted(out_dir.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.txt"]
    sums = [f"{_sha256(p)}  {str(p.relative_to(out_dir)).replace(chr(92), '/')}" for p in all_files]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(out_dir)).replace("\\", "/"))
    return len(all_files) + 1


def _norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\säöüßÄÖÜ-]", "", s or "").strip().lower())


def _build_subset_social_graph(cases: list[dict[str, Any]], title: str, llm_attr: str) -> tuple[dict[str, Any], str]:
    """Build a dedicated historical actor-place social graph strictly for one release group."""
    actors: dict[str, dict[str, Any]] = {}
    places: dict[str, dict[str, Any]] = {}
    edges: dict[tuple[str, str, str], dict[str, Any]] = {}

    for rec in cases:
        en = rec.get("en") if isinstance(rec.get("en"), dict) else {}
        bid = rec["block_id"]
        loc_list = [str(p).strip() for p in (en.get("places") or []) if str(p).strip()]
        for pl in loc_list:
            pk = _norm_key(pl)
            if not pk or len(pk) < 2:
                continue
            if pk not in places:
                places[pk] = {"id": f"place:{pk}", "kind": "place", "label": pl, "mentions": 0, "blocks": []}
            places[pk]["mentions"] += 1
            if len(places[pk]["blocks"]) < 25:
                places[pk]["blocks"].append(bid)

        block_actor_ids: list[str] = []
        for p in (en.get("actors") or en.get("people") or []):
            if not isinstance(p, dict):
                continue
            name = str(p.get("name") or "").strip()
            ak = _norm_key(name)
            if not ak or len(ak) < 2:
                continue
            if ak not in actors:
                actors[ak] = {
                    "id": f"actor:{ak}",
                    "kind": "actor",
                    "label": name,
                    "mentions": 0,
                    "roles": set(),
                    "occupations": set(),
                    "places": set(),
                    "blocks": [],
                }
            a = actors[ak]
            a["mentions"] += 1
            if p.get("role"):
                a["roles"].add(str(p["role"]).strip())
            if p.get("occupation"):
                a["occupations"].add(str(p["occupation"]).strip())
            if p.get("place"):
                a["places"].add(str(p["place"]).strip())
            for pl in loc_list:
                a["places"].add(pl)
            if len(a["blocks"]) < 25:
                a["blocks"].append(bid)
            block_actor_ids.append(a["id"])

        for rel in (en.get("relations") or []):
            if not isinstance(rel, dict):
                continue
            s_k = _norm_key(str(rel.get("source") or ""))
            t_k = _norm_key(str(rel.get("target") or ""))
            r_t = str(rel.get("type") or rel.get("relation") or "co_mentioned").strip().lower()[:40]
            if s_k and t_k and s_k != t_k and s_k in actors and t_k in actors:
                ek = (f"actor:{s_k}", f"actor:{t_k}", r_t)
                if ek not in edges:
                    edges[ek] = {"source": ek[0], "target": ek[1], "relation": r_t, "weight": 0, "blocks": []}
                edges[ek]["weight"] += 1
                if len(edges[ek]["blocks"]) < 15:
                    edges[ek]["blocks"].append(bid)

        uniq_a = sorted(set(block_actor_ids))[:12]
        for i in range(len(uniq_a)):
            for j in range(i + 1, len(uniq_a)):
                ek = (uniq_a[i], uniq_a[j], "co_mentioned")
                if ek not in edges:
                    edges[ek] = {"source": ek[0], "target": ek[1], "relation": "co_mentioned", "weight": 0, "blocks": []}
                edges[ek]["weight"] += 1
                if len(edges[ek]["blocks"]) < 10:
                    edges[ek]["blocks"].append(bid)

    nodes_out = []
    for a in sorted(actors.values(), key=lambda x: -x["mentions"]):
        nodes_out.append({
            "id": a["id"],
            "kind": "actor",
            "label": a["label"],
            "mentions": a["mentions"],
            "roles": sorted(a["roles"]),
            "occupations": sorted(a["occupations"]),
            "places": sorted(a["places"]),
            "blocks": a["blocks"],
        })
    for pl in sorted(places.values(), key=lambda x: -x["mentions"]):
        nodes_out.append(pl)

    edges_out = sorted(edges.values(), key=lambda x: -x["weight"])
    sg = {
        "title": title,
        "llm_model": llm_attr,
        "human_verified": False,
        "n_nodes": len(nodes_out),
        "n_actors": len(actors),
        "n_places": len(places),
        "n_edges": len(edges_out),
        "nodes": nodes_out,
        "edges": edges_out,
    }

    gml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="kind" for="node" attr.name="kind" attr.type="string"/>',
        '  <key id="label" for="node" attr.name="label" attr.type="string"/>',
        '  <key id="mentions" for="node" attr.name="mentions" attr.type="int"/>',
        '  <key id="relation" for="edge" attr.name="relation" attr.type="string"/>',
        '  <key id="weight" for="edge" attr.name="weight" attr.type="int"/>',
        '  <graph id="G" edgedefault="undirected">',
    ]
    for n in nodes_out:
        gml.append(f'    <node id="{xesc(n["id"])}">')
        gml.append(f'      <data key="kind">{xesc(n["kind"])}</data>')
        gml.append(f'      <data key="label">{xesc(n["label"])}</data>')
        gml.append(f'      <data key="mentions">{int(n["mentions"])}</data>')
        gml.append("    </node>")
    for idx, e in enumerate(edges_out):
        gml.append(f'    <edge id="e{idx}" source="{xesc(e["source"])}" target="{xesc(e["target"])}">')
        gml.append(f'      <data key="relation">{xesc(e["relation"])}</data>')
        gml.append(f'      <data key="weight">{int(e["weight"])}</data>')
        gml.append("    </edge>")
    gml.extend(["  </graph>", "</graphml>"])
    return sg, "\n".join(gml) + "\n"


def _package_layer1(
    *,
    release_slug: str,
    hf_repo: str,
    l2_hf_repo: str,
    title_en: str,
    subtitle_en: str,
    license_spdx: str,
    hf_license: str,
    zenodo_license: str,
    book_nums: list[int],
    include_pdm_highlights: bool,
    enr_root: Path,
    zenodo_doi: str = "",
    concept_doi: str = "",
    v1_doi: str = "",
    l2_zenodo_doi: str = "",
) -> dict[str, Any]:
    out_dir = RELEASES_ROOT / f"{release_slug}_v2"
    zip_path = RELEASES_ROOT / f"{release_slug}_v2.0_zenodo.zip"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    (out_dir / "volumes").mkdir(parents=True, exist_ok=True)

    all_pages: list[dict[str, Any]] = []
    vol_summaries: list[dict[str, Any]] = []
    model_files: Counter[str] = Counter()

    for bnum in book_nums:
        bm = BOOK_META[bnum]
        src_jsonl = SRC_ROOT / bm["slug"] / "pages_ocr.jsonl"
        raw_rows = [json.loads(l) for l in src_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        raw_rows.sort(key=lambda r: int(r.get("page_index", 0)))

        vol_clean: list[dict[str, Any]] = []
        confs: list[float] = []
        tot_words = tot_lines = nonblank = 0

        for r in raw_rows:
            pidx = int(r.get("page_index", 0))
            pnum = int(r.get("page_num", pidx + 1))
            text = str(r.get("text") or "").strip()
            lines = r.get("lines") or []
            n_words = int(r.get("n_words", len(text.split())))
            n_lines = int(r.get("n_lines", len(lines)))
            conf = float(r.get("confidence", 0.0) or 0.0)
            is_blank = bool(r.get("is_blank", n_words == 0))
            mfile = str(r.get("model_file") or "")
            if mfile:
                model_files[mfile] += 1
            if not is_blank and conf > 0:
                confs.append(conf)
                nonblank += 1
            tot_words += n_words
            tot_lines += n_lines

            clean_row = {
                "book_num": bnum,
                "volume_slug": bm["slug"],
                "volume_title_de": bm["title_de"],
                "volume_title_en": bm["title_en"],
                "bavarikon_id": bm["bavarikon_id"],
                "archive": bm["archive"],
                "years": bm["years"],
                "image_license": bm["image_license"],
                "page_index": pidx,
                "page_num": pnum,
                "native_number": str(r.get("native_number") or ""),
                "section_title": str(r.get("section_title") or ""),
                "iiif_id": str(r.get("iiif_id") or ""),
                "bavarikon_url": str(r.get("bavarikon_url") or f"{bm['bavarikon_url']}?p={pnum}"),
                "image_url": str(r.get("image_url") or ""),
                "is_blank": is_blank,
                "routed_preset": str(r.get("routed_preset") or ""),
                "model_file": mfile,
                "n_lines": n_lines,
                "n_words": n_words,
                "confidence": round(conf, 4),
                "human_verified": False,
                "text": text,
                "lines_json": json.dumps(lines, ensure_ascii=False),
            }
            vol_clean.append(clean_row)
            all_pages.append(clean_row)

        gz_p = out_dir / "volumes" / f"{bm['slug']}.jsonl.gz"
        with gzip.open(gz_p, "wt", encoding="utf-8", compresslevel=9) as fh:
            for row in vol_clean:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        med_c = sorted(confs)[len(confs) // 2] if confs else 0.0
        vol_summaries.append({
            "book_num": bnum,
            "volume_slug": bm["slug"],
            "title_de": bm["title_de"],
            "title_en": bm["title_en"],
            "archive": bm["archive"],
            "bavarikon_id": bm["bavarikon_id"],
            "bavarikon_url": bm["bavarikon_url"],
            "years": bm["years"],
            "script": bm["script"],
            "image_license": bm["image_license"],
            "n_pages": len(vol_clean),
            "n_nonblank_pages": nonblank,
            "n_lines": tot_lines,
            "n_words": tot_words,
            "median_confidence": round(med_c, 4),
        })

    pq_path = out_dir / "data" / f"{release_slug}_v2.parquet"
    pq.write_table(pa.Table.from_pylist(all_pages), pq_path, compression="zstd", compression_level=9)

    (out_dir / "volumes_summary.json").write_text(json.dumps(vol_summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out_dir / "volumes_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(vol_summaries[0].keys()))
        w.writeheader()
        w.writerows(vol_summaries)

    # Optional PDM 1.0 highlight images ONLY for Group A (ZERO images for Group B!)
    n_images = 0
    if include_pdm_highlights:
        h_src = enr_root / "highlights"
        if not h_src.exists() or not list(h_src.glob("*.jpg")):
            h_src = SRC_ROOT / "enrichment/highlights"
        if h_src.exists():
            h_dst = out_dir / "highlights_pdm1"
            h_dst.mkdir(parents=True, exist_ok=True)
            allowed_prefixes = tuple(BOOK_META[b]["slug"] for b in book_nums)
            for jp in sorted(h_src.glob("*.jpg")):
                if jp.name.startswith(allowed_prefixes):
                    shutil.copy2(jp, h_dst / jp.name)
                    n_images += 1
    else:
        assert n_images == 0

    tot_pages = sum(v["n_pages"] for v in vol_summaries)
    tot_nonblank = sum(v["n_nonblank_pages"] for v in vol_summaries)
    tot_lines = sum(v["n_lines"] for v in vol_summaries)
    tot_words = sum(v["n_words"] for v in vol_summaries)
    med_conf = sorted(r["confidence"] for r in all_pages if not r["is_blank"] and r["confidence"] > 0)
    overall_med = med_conf[len(med_conf) // 2] if med_conf else 0.0

    doi_line = f"https://doi.org/{zenodo_doi}" if zenodo_doi else "(Zenodo v2.0 DOI pending upload)"
    cdoi_line = f"https://doi.org/{concept_doi}" if concept_doi else ""
    l2_doi_md = f"[Zenodo `{l2_zenodo_doi}`](https://doi.org/{l2_zenodo_doi}) · " if l2_zenodo_doi else ""

    vol_rows_md = "\n".join(
        f"| {v['book_num']} | [{v['title_de']}]({v['bavarikon_url']}) | {v['years']} | {v['script']} | `{v['image_license']}` | {v['n_pages']:,} | {v['n_words']:,} | {v['median_confidence']:.4f} |"
        for v in vol_summaries
    )
    img_policy = (
        f"Includes **{n_images} verified `PDM 1.0` open highlight page crops** in `highlights_pdm1/`; full scan stacks are linked directly via bavarikon/MDZ IIIF URLs (`PDM 1.0`)."
        if include_pdm_highlights
        else "**Contains ZERO raw scan images.** All 876 BSB/MDZ scans (`CC-BY-NC-SA-4.0`) remain hosted at bavarikon/MDZ and are referenced strictly by persistent IIIF & viewer URLs."
    )

    readme = f"""---
language:
- de
license: {hf_license}
pretty_name: "{title_en} (Layer 1 Diplomatic HTR/OCR)"
task_categories:
- image-to-text
tags:
- historical-documents
- htr
- ocr
- early-modern-german
- bavaria
- digital-humanities
- kraken
- rediscover
- layer1-diplomatic-htr
size_categories:
- {("1K<n<10K" if tot_pages >= 1000 else "n<1K")}
configs:
- config_name: default
  data_files:
  - split: train
    path: data/{release_slug}_v2.parquet
---

# {title_en} — Layer 1 Diplomatic HTR/OCR (`v2.0`)

**{subtitle_en}**

- **Permanent Zenodo DOI (`v2.0`):** {doi_line}{f" (Concept DOI — cite all versions: `{cdoi_line}`)" if cdoi_line else ""}
- **Hugging Face Dataset (Layer 1):** [`{hf_repo}`](https://huggingface.co/datasets/{hf_repo})
- **Companion Layer 2 Bilingual Enrichment (`EN` + `DE` + Social Graph, dense `google/gemma-4-31b-it`):** {l2_doi_md}[`{l2_hf_repo}`](https://huggingface.co/datasets/{l2_hf_repo})
- **Dataset License:** `{license_spdx}`
- **Scale:** **{len(vol_summaries)} volumes · {tot_pages:,} pages ({tot_nonblank:,} non-blank) · {tot_lines:,} lines · {tot_words:,} words** · median HTR/OCR confidence **`{overall_med:.4f}`**
- **Image Rights Policy:** {img_policy}

> **Strict Two-Layer Epistemic Separation (`v2.0` Update):**
> - **This repository contains ONLY Layer 1 unedited diplomatic machine HTR/OCR** produced with open-weight Rediscover Kraken 7 `PP-OCRv6` models (`human_verified: false`, zero LLM rewriting).
> - **What changed in `v2.0` (superseding `v1.0` `{v1_doi}`):** To match Rediscover's strict two-layer publishing standard across all flagship archival campaigns (*Fuggerzeitungen*, *Ludwig V.*, *Prize Papers*, *Vatican Avvisi*), the legacy lightweight `v1.0` Layer 2 folder was upgraded to dense `google/gemma-4-31b-it` and split into its own dedicated companion dataset: [`{l2_hf_repo}`](https://huggingface.co/datasets/{l2_hf_repo}){f" (`https://doi.org/{l2_zenodo_doi}`)" if l2_zenodo_doi else ""}. Layer 1 diplomatic text rows are unchanged from `v1.0`.

## Included Volumes

| # | Volume & Persistent bavarikon Link | Years | Script | Source Scan License | Pages | Words | Median Conf |
|---:|---|---|---|---|---:|---:|---:|
{vol_rows_md}

## Package Structure

- `data/{release_slug}_v2.parquet` — Unified zstd Parquet table of Layer 1 diplomatic page transcriptions (`human_verified: false`).
- `volumes/*.jsonl.gz` — Per-volume gzipped JSONL transcripts with line-level baselines and confidences.
- `volumes_summary.csv` & `volumes_summary.json` — Volume-level provenance & quality ledger.
{"- `highlights_pdm1/` — " + str(n_images) + " open `PDM 1.0` highlight page crops.\n" if include_pdm_highlights else ""}- `CITATION.cff`, `.zenodo.json`, `datapackage.json`, `QA_AUDIT_REPORT.json`, `SHA256SUMS.txt` — Reproducible archival metadata & checksums.

## Attribution & Citation

Generated by the open-source **Rediscover** historical manuscript HTR/OCR & research platform (`https://github.com/frohrweck/Rediscover`) using local open-weight Kraken 7 models (`frohrweck/rediscover-models`). Original archival scans courtesy of **{vol_summaries[0]['archive']}**.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    cff = f"""cff-version: 1.2.0
message: "If you use this Layer 1 diplomatic HTR/OCR dataset, please cite it using the metadata below."
title: "{title_en} — Layer 1 Diplomatic HTR/OCR (v2.0)"
version: "2.0.0"
date-released: "{TODAY_ISO}"
license: "{license_spdx}"
authors:
  - family-names: "Rohrweck"
    given-names: "Florian"
repository-code: "https://github.com/frohrweck/Rediscover"
url: "https://huggingface.co/datasets/{hf_repo}"
{"doi: " + zenodo_doi + "\n" if zenodo_doi else ""}keywords:
  - historical-htr
  - ocr
  - early-modern-german
  - bavaria
  - bavarikon
  - digital-humanities
  - kraken
"""
    (out_dir / "CITATION.cff").write_text(cff, encoding="utf-8")

    rel_ids = [
        {"identifier": f"https://huggingface.co/datasets/{hf_repo}", "relation": "isIdenticalTo", "scheme": "url"},
        {"identifier": "https://github.com/frohrweck/Rediscover", "relation": "isSupplementTo", "scheme": "url"},
        {"identifier": f"https://huggingface.co/datasets/{l2_hf_repo}", "relation": "isSourceOf", "scheme": "url"},
    ]
    if l2_zenodo_doi:
        rel_ids.append({"identifier": l2_zenodo_doi, "relation": "isSourceOf", "scheme": "doi"})

    zenodo_meta = {
        "title": f"{title_en} — Layer 1 Diplomatic HTR/OCR (v2.0)",
        "upload_type": "dataset",
        "description": (
            f"{subtitle_en}. Version 2.0 provides strictly isolated Layer 1 diplomatic HTR/OCR ONLY "
            f"({tot_pages:,} pages, {tot_words:,} words, median confidence {overall_med:.4f}, human_verified: false, zero LLM rewriting). "
            f"In v2.0, Layer 2 bilingual EN+DE translations and the extracted actor-place social graph were upgraded to dense "
            f"google/gemma-4-31b-it and separated into a dedicated companion dataset "
            f"(https://huggingface.co/datasets/{l2_hf_repo}"
            + (f" / https://doi.org/{l2_zenodo_doi}" if l2_zenodo_doi else "")
            + f"). {img_policy}"
        ),
        "creators": [{"name": "Rohrweck, Florian", "affiliation": "Rediscover Project"}],
        "license": zenodo_license,
        "version": "2.0.0",
        "publication_date": TODAY_ISO,
        "language": "deu",
        "keywords": ["HTR", "OCR", "Early Modern German", "Bavaria", "bavarikon", "Digital Humanities", "Kraken", "Diplomatic Transcription"],
        "related_identifiers": rel_ids,
    }
    (out_dir / ".zenodo.json").write_text(json.dumps(zenodo_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Hard Layer-1-Only assertion
    assert not (out_dir / "layer2_enrichment").exists(), "Layer 1 release must NOT contain layer2_enrichment!"
    if not include_pdm_highlights:
        assert not list(out_dir.rglob("*.jpg")) and not list(out_dir.rglob("*.png")), "NC release must contain ZERO raw images!"
    _scan_zero_leaks(out_dir, release_slug)

    qa_report = {
        "release_slug": release_slug,
        "layer": "layer1_diplomatic_htr_only",
        "version": "2.0.0",
        "license": license_spdx,
        "n_volumes": len(vol_summaries),
        "n_pages": tot_pages,
        "n_nonblank_pages": tot_nonblank,
        "n_lines": tot_lines,
        "n_words": tot_words,
        "median_confidence": round(overall_med, 4),
        "n_raw_images_bundled": n_images,
        "layer2_bundled": False,
        "htr_models_used": dict(model_files),
        "zero_path_or_pii_leaks_verified": True,
        "human_verified": False,
    }
    (out_dir / "QA_AUDIT_REPORT.json").write_text(json.dumps(qa_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    n_files = _finalize_package(out_dir, zip_path, release_slug, f"{title_en} — Layer 1 Diplomatic HTR/OCR", "2.0.0", license_spdx)
    qa_report["release_dir"] = str(out_dir)
    qa_report["zenodo_zip"] = str(zip_path)
    qa_report["zenodo_zip_mb"] = round(zip_path.stat().st_size / (1024 * 1024), 2)
    qa_report["n_files_verified"] = n_files
    return qa_report


def _package_layer2(
    *,
    release_slug: str,
    hf_repo: str,
    l1_hf_repo: str,
    l1_concept_doi: str,
    l1_version_doi: str,
    title_en: str,
    subtitle_en: str,
    license_spdx: str,
    hf_license: str,
    zenodo_license: str,
    book_nums: list[int],
    enr_root: Path,
    all_cases: list[dict[str, Any]],
    en_model_map: dict[str, str],
    de_model_map: dict[str, str],
    zenodo_doi: str = "",
    concept_doi: str = "",
    l2_version: str = "2.0.0",
    postcorr_root: Path | None = None,
) -> dict[str, Any]:
    ver_short = f"v{l2_version.split('.')[0]}.0"
    ver_dir_tag = f"v{l2_version.split('.')[0]}"
    out_dir = RELEASES_ROOT / f"{release_slug}_{ver_dir_tag}"
    zip_path = RELEASES_ROOT / f"{release_slug}_{ver_short}_zenodo.zip"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sub in ("data", "jsonl", "graph", "reader_en", "reader_de"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    sub_cases = [c for c in all_cases if int(c["book_num"]) in book_nums]
    if not sub_cases:
        raise RuntimeError(f"No Layer 2 cases found for {release_slug} (books {book_nums})")

    clean_cases: list[dict[str, Any]] = []
    pq_rows: list[dict[str, Any]] = []
    llm_models_en: Counter[str] = Counter()
    llm_models_de: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    n_parse_err = 0
    n_empty_de = 0

    for c in sub_cases:
        cc = {k: v for k, v in c.items() if k not in ("local_path", "local_paths", "llm_model")}
        bid = cc["block_id"]
        m_en = en_model_map.get(bid) or str(c.get("llm_model") or "google/gemma-4-31b-it")
        m_de = de_model_map.get(bid) or str(c.get("llm_model") or "google/gemma-4-31b-it")
        cc["llm_provider"] = "openrouter"
        cc["llm_model_en"] = m_en
        cc["llm_model_de"] = m_de
        cc["human_verified"] = False
        clean_cases.append(cc)

        llm_models_en[m_en] += 1
        llm_models_de[m_de] += 1

        en = cc.get("en") if isinstance(cc.get("en"), dict) else {}
        if not en or en.get("parse_error"):
            n_parse_err += 1
        de_txt = str(cc.get("translation_de") or "").strip()
        if not de_txt:
            n_empty_de += 1

        tags = [str(t) for t in (en.get("tags") or []) if str(t).strip()]
        for t in tags:
            tag_counts[t] += 1
        fines = [str(f) for f in (en.get("fines_amounts") or []) if str(f).strip()]
        places = [str(p) for p in (en.get("places") or []) if str(p).strip()]
        try:
            dscore = int(en.get("drama_score") or 0)
        except Exception:
            dscore = 0

        pq_rows.append({
            "block_id": str(bid),
            "book_num": int(cc["book_num"]),
            "volume_slug": str(cc["slug"]),
            "book_title_en": str(cc.get("book_title_en") or ""),
            "book_title_de": str(cc.get("book_title_de") or ""),
            "image_license": str(cc.get("image_license") or ""),
            "page_start": int(cc["page_start"]),
            "page_end": int(cc["page_end"]),
            "bavarikon_url": str(cc.get("bavarikon_url") or ""),
            "mean_conf": float(cc.get("mean_conf") or 0.0),
            "n_words": int(cc.get("n_words") or 0),
            "date_str": str(en.get("date_str") or ""),
            "headline_en": str(en.get("headline_en") or ""),
            "summary_en": str(en.get("summary_en") or ""),
            "translation_en": str(en.get("translation_en") or ""),
            "translation_de": de_txt,
            "tags": tags,
            "fines_amounts": fines,
            "places": places,
            "drama_score": dscore,
            "highlight_quote_orig": str(en.get("highlight_quote_orig") or ""),
            "actors_json": json.dumps(en.get("actors") or [], ensure_ascii=False),
            "relations_json": json.dumps(en.get("relations") or [], ensure_ascii=False),
            "llm_provider": "openrouter",
            "llm_model_en": m_en,
            "llm_model_de": m_de,
            "human_verified": False,
        })

    if n_parse_err > 0 or n_empty_de > 0:
        raise RuntimeError(f"QA FAILED for {release_slug}: n_parse_err={n_parse_err}, n_empty_de={n_empty_de}")

    pq.write_table(pa.Table.from_pylist(pq_rows), out_dir / "data/cases_en_de_v1.parquet", compression="zstd", compression_level=9)
    with gzip.open(out_dir / "jsonl/cases_en_de.jsonl.gz", "wt", encoding="utf-8", compresslevel=9) as fh:
        for cc in clean_cases:
            fh.write(json.dumps(cc, ensure_ascii=False) + "\n")

    model_set = sorted(set(llm_models_en.keys()) | set(llm_models_de.keys()))
    llm_attr = ", ".join(model_set) if model_set else "google/gemma-4-31b-it"

    sg, gml = _build_subset_social_graph(clean_cases, f"{title_en} — Historical Social Graph", llm_attr)
    (out_dir / "graph/social_graph.json").write_text(json.dumps(sg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "graph/social_graph.graphml").write_text(gml, encoding="utf-8")

    # Copy complete per-book EN & DE reader editions
    for bnum in book_nums:
        bm = BOOK_META[bnum]
        src_de = enr_root / "google_drive_de" / bm["de_file"]
        if src_de.exists():
            shutil.copy2(src_de, out_dir / "reader_de" / bm["de_file"])
        src_en = enr_root / bm["en_file"]
        if src_en.exists():
            shutil.copy2(src_en, out_dir / "reader_en" / bm["en_file"])

    # Build group-specific EN & DE Discovery Digests
    highlights = sorted(
        clean_cases,
        key=lambda r: (
            int((r.get("en") or {}).get("drama_score") or 0) if isinstance(r.get("en"), dict) else 0,
            len(str((r.get("en") or {}).get("highlight_quote_orig") or "")) if isinstance(r.get("en"), dict) else 0,
        ),
        reverse=True,
    )[:30]

    en_dig = [
        f"# {title_en} — Discovery Digest (Layer 2 Dense 31B Enrichment)",
        "",
        f"> **Provenance & Epistemic Notice (`v1.0`):** Strictly separated Layer 2 AI translation, structured extraction & historical network analysis produced with dense **`{llm_attr}`** (`human_verified: false`). Primary Layer 1 diplomatic transcripts live independently at [`{l1_hf_repo}`](https://huggingface.co/datasets/{l1_hf_repo}) (`https://doi.org/{l1_version_doi or l1_concept_doi}`).",
        "",
        f"- **Blocks:** `{len(clean_cases):,}` · **Actors:** `{sg['n_actors']:,}` · **Places:** `{sg['n_places']:,}` · **Relations:** `{sg['n_edges']:,}`",
        "- **Top Themes:** " + ", ".join(f"`{k}` ({v})" for k, v in tag_counts.most_common(15)),
        "",
        "## Most Mentioned Figures in the Social Graph",
        "",
        "| Name | Mentions | Roles / Occupations | Places |",
        "|---|---:|---|---|",
    ]
    for n in [x for x in sg["nodes"] if x["kind"] == "actor"][:20]:
        ro = ", ".join(sorted(set(n.get("roles", []) + n.get("occupations", []))))[:65]
        pl = ", ".join(n.get("places", []))[:50]
        en_dig.append(f"| **{n['label']}** | {n['mentions']} | {ro} | {pl} |")
    en_dig.extend(["", "---", "", "## Top 30 Highlights", ""])

    de_dig = [
        f"# {title_en} — Highlights auf Deutsch (Layer 2 KI-Übertragung, Dense 31B)",
        "",
        f"> **Hinweis (`v1.0` — Dense `31B`-Übertragung):** Streng getrennte Layer-2-KI-Übertragung in modernes Hochdeutsch und strukturiertes Personen-/Ortsnetzwerk (erstellt mit **`{llm_attr}`**, `human_verified: false`). Die unveränderten diplomatischen Originaltranskriptionen (Layer 1) befinden sich separat unter [`{l1_hf_repo}`](https://huggingface.co/datasets/{l1_hf_repo}).",
        "",
        f"- **Abschnitte:** `{len(clean_cases):,}` · **Personen:** `{sg['n_actors']:,}` · **Orte:** `{sg['n_places']:,}` · **Beziehungen:** `{sg['n_edges']:,}`",
        "",
        "---",
        "",
        "## Top 30 Highlights",
        "",
    ]
    for i, r in enumerate(highlights, 1):
        en = r.get("en") if isinstance(r.get("en"), dict) else {}
        bm = BOOK_META[int(r["book_num"])]
        hl = en.get("headline_en") or f"{bm['title_en']} (p. {r['page_start']})"
        en_dig.append(f"### {i}. {hl}")
        en_dig.append(f"- **Source:** {bm['title_en']} · pp. `{r['page_start']}–{r['page_end']}` · [Original on bavarikon]({r['bavarikon_url']}) (`{bm['image_license']}`) · **Drama:** `{en.get('drama_score', '-')}/10`")
        if en.get("summary_en"):
            en_dig.append(f"\n{str(en['summary_en']).strip()}")
        if en.get("highlight_quote_orig"):
            en_dig.append(f"\n> *Diplomatic HTR/OCR:* {str(en['highlight_quote_orig']).strip()}")
        en_dig.append("")

        de_txt = str(r.get("translation_de") or "").strip()
        de_hl = de_txt.splitlines()[0].lstrip("#* ").rstrip("* ") if de_txt else hl
        de_dig.append(f"### {i}. {de_hl}")
        de_dig.append(f"- **Quelle:** {bm['title_de']} · S. `{r['page_start']}–{r['page_end']}` · [Original bei bavarikon]({r['bavarikon_url']})")
        de_dig.append(f"\n{de_txt[:1800]}\n")

    (out_dir / "DISCOVERY_DIGEST_EN.md").write_text("\n".join(en_dig), encoding="utf-8")
    (out_dir / "DISCOVERY_DIGEST_DE.md").write_text("\n".join(de_dig), encoding="utf-8")

    # Optional canonical postcorr_l2_v1 overlay (strictly matching POST_OCR_CORRECTION_ROADMAP §6 & Gwalther HF layout)
    pc_manifest: dict[str, Any] | None = None
    pc_configs_yaml = ""
    pc_bullet_md = ""
    pc_struct_md = ""
    if postcorr_root is not None and (postcorr_root / "manifest.json").exists():
        pc_dst = out_dir / "layer2_postcorr"
        shutil.copytree(postcorr_root, pc_dst)
        pc_manifest = json.loads((pc_dst / "manifest.json").read_text(encoding="utf-8"))
        assert pc_manifest.get("schema_version") == "postcorr_l2_v1", "Invalid postcorr schema_version!"
        assert pc_manifest.get("public_safe") is True, "postcorr bundle must be public_safe=True!"
        assert pc_manifest.get("human_verified") is False, "postcorr bundle must have human_verified=False!"
        pc_slug = str(pc_manifest.get("corpus") or release_slug.removesuffix("_enrichment"))
        pages_pq_rel = f"layer2_postcorr/data/{pc_slug}_pages_patched.parquet"
        spans_pq_rel = f"layer2_postcorr/data/{pc_slug}_postcorr_spans.parquet"
        assert (out_dir / pages_pq_rel).exists(), f"Missing {pages_pq_rel}"
        assert (out_dir / spans_pq_rel).exists(), f"Missing {spans_pq_rel}"
        pc_configs_yaml = (
            f"- config_name: layer2_postcorr_pages\n"
            f"  data_files:\n"
            f"  - split: train\n"
            f"    path: {pages_pq_rel}\n"
            f"- config_name: layer2_postcorr_spans\n"
            f"  data_files:\n"
            f"  - split: train\n"
            f"    path: {spans_pq_rel}\n"
        )
        pc_pages = int(pc_manifest.get("pages_patched_rows") or 0)
        pc_tok = int(pc_manifest.get("total_tokens") or 0)
        pc_a = int(pc_manifest.get("tier_a_total") or 0)
        pc_b = int(pc_manifest.get("tier_b_total") or 0)
        pc_abbr = int(pc_manifest.get("abbrev_total") or 0)
        pc_vols = int(pc_manifest.get("volumes_count") or len(book_nums))
        pc_rate = 100.0 * pc_a / max(1, pc_tok)
        pc_bullet_md = (
            f"- **Canonical Layer 2 Post-OCR Overlay (`layer2_postcorr/`, `postcorr_l2_v1` · `postcorr v1.0`):** "
            f"`{pc_pages:,}` aligned diplomatic↔patched pages (`layer2_postcorr_pages` config), "
            f"`{pc_a:,}` Tier-A (`{pc_rate:.3f}%`) + `{pc_b:,}` Tier-B + `{pc_abbr:,}` scribal-abbreviation standoff spans "
            f"(`layer2_postcorr_spans` config), plus all `{pc_vols}` canonical 9-file bundles "
            f"(`manifest.json`, `postcorr_spans.jsonl`, `layer2_reading.txt`, `layer2_pages_patched.jsonl`, "
            f"`layer2_choice.tei.xml`, `translator_hints.txt`, `search_aliases.json`, `confusion_radar.json`, `POSTCORR_REPORT.md`) "
            f"and `CORPUS_CONFUSION_RADAR.json` (`human_verified: false`, zero local paths).\n"
        )
        pc_struct_md = (
            f"- `layer2_postcorr/` — Canonical `postcorr_l2_v1` (`postcorr v1.0`) standoff post-OCR overlay: "
            f"`manifest.json`, `CORPUS_CONFUSION_RADAR.json`, multi-volume zstd Parquets (`{pages_pq_rel}`, `{spans_pq_rel}`), "
            f"and `volumes/<record_id>/` (9-file public-safe bundle per volume).\n"
        )

    doi_line = f"https://doi.org/{zenodo_doi}" if zenodo_doi else f"(Zenodo {ver_short} DOI pending upload)"
    cdoi_suffix = f" (Concept DOI — cite all versions: `https://doi.org/{concept_doi}`)" if concept_doi else ""
    l1_doi_str = l1_version_doi or l1_concept_doi
    tot_words = sum(int(c.get("n_words") or 0) for c in clean_cases)

    vol_lines = []
    for bnum in book_nums:
        bm = BOOK_META[bnum]
        b_cnt = sum(1 for c in clean_cases if int(c["book_num"]) == bnum)
        vol_lines.append(f"| {bnum} | [{bm['title_de']}]({bm['bavarikon_url']}) | {bm['years']} | `{bm['image_license']}` | {b_cnt:,} |")
    vol_rows_md = "\n".join(vol_lines)

    readme = f"""---
language:
- en
- de
license: {hf_license}
pretty_name: "{title_en} — Layer 2 Bilingual Enrichment (EN + DE + Social Graph)"
task_categories:
- translation
- text-generation
- summarization
tags:
- historical-documents
- early-modern-german
- bavaria
- digital-humanities
- social-network-analysis
- translation
- rediscover
- layer2-enrichment
- post-ocr-correction
size_categories:
- {("1K<n<10K" if len(clean_cases) >= 1000 else "n<1K")}
configs:
- config_name: default
  data_files:
  - split: train
    path: data/cases_en_de_v1.parquet
{pc_configs_yaml}---

# {title_en} — Layer 2 Bilingual Enrichment (`{ver_short}`)

**{subtitle_en}**

- **Permanent Zenodo DOI (`{ver_short}`):** {doi_line}{cdoi_suffix}
- **Hugging Face Dataset (Layer 2):** [`{hf_repo}`](https://huggingface.co/datasets/{hf_repo})
- **Derived From (Layer 1 Diplomatic HTR/OCR):** [Zenodo `{l1_doi_str}`](https://doi.org/{l1_doi_str}) (Concept: [`{l1_concept_doi}`](https://doi.org/{l1_concept_doi})) · [`{l1_hf_repo}`](https://huggingface.co/datasets/{l1_hf_repo})
- **Model Provenance:** Dense **`{llm_attr}`** (`disable_thinking=True`, two-pass EN structured JSON + DE Modern Standard German prose, `human_verified: false`)
- **Dataset License:** `{license_spdx}` · **ZERO raw archival scan images included** (every block links directly to its persistent bavarikon viewer URL).
- **Totals:** **`{len(clean_cases):,}` zero-truncation blocks · `{tot_words:,}` source words · `{sg['n_actors']:,}` historical actors · `{sg['n_places']:,}` places · `{sg['n_edges']:,}` relations**
{pc_bullet_md}
> **Strict Two-Layer Epistemic Separation:**
> This dataset contains **only Layer 2 AI translations, structured entity/event extractions, reading editions, historical social graphs, and semi-deterministic post-OCR standoff overlays** (`human_verified: false`). Primary diplomatic transcriptions remain strictly separated in [`{l1_hf_repo}`](https://huggingface.co/datasets/{l1_hf_repo}). Never mix Layer 2 hypotheses back into primary corpus witness counts or HTR training loops.

## Covered Volumes

| # | Volume & Persistent bavarikon Link | Years | Source Scan License | Layer 2 Blocks |
|---:|---|---|---|---:|
{vol_rows_md}

## Package Structure

- `data/cases_en_de_v1.parquet` — Unified zstd Parquet table of all bilingual blocks (`EN` headline, summary, full translation, `DE` Modern Standard German translation, tags, actors, places, relations, drama score, original diplomatic quote) for instant Hugging Face Dataset Viewer browsing.
{pc_struct_md}- `jsonl/cases_en_de.jsonl.gz` — Full nested gzipped JSONL records.
- `graph/social_graph.json` & `graph/social_graph.graphml` — Gephi/Cytoscape-ready historical Actor–Place Social Graph (**{sg['n_actors']:,} actors · {sg['n_places']:,} places · {sg['n_edges']:,} relations**).
- `DISCOVERY_DIGEST_EN.md` & `DISCOVERY_DIGEST_DE.md` — Top 30 ranked historical highlights in English and Modern Standard German.
- `reader_en/*.md` & `reader_de/*.md` — Complete volume-by-volume reading editions in English and Modern Standard German.
- `CITATION.cff`, `.zenodo.json`, `datapackage.json`, `QA_AUDIT_REPORT.json`, `SHA256SUMS.txt` — Reproducible archival metadata & checksums.

## Attribution & Citation

Generated by the open-source **Rediscover** historical manuscript HTR/OCR & research platform (`https://github.com/frohrweck/Rediscover`) using dense `{llm_attr}` and `postcorr v1.0` on Layer 1 diplomatic transcripts derived from **{BOOK_META[book_nums[0]]['archive']}**.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    cff = f"""cff-version: 1.2.0
message: "If you use this Layer 2 bilingual enrichment dataset, please cite it alongside its Layer 1 HTR/OCR source."
title: "{title_en} — Layer 2 Bilingual Enrichment ({ver_short})"
version: "{l2_version}"
date-released: "{TODAY_ISO}"
license: "{license_spdx}"
authors:
  - family-names: "Rohrweck"
    given-names: "Florian"
repository-code: "https://github.com/frohrweck/Rediscover"
url: "https://huggingface.co/datasets/{hf_repo}"
{"doi: " + zenodo_doi + "\n" if zenodo_doi else ""}keywords:
  - historical-translation
  - early-modern-german
  - bavaria
  - bavarikon
  - digital-humanities
  - social-network-analysis
  - knowledge-graph
  - post-ocr-correction
"""
    (out_dir / "CITATION.cff").write_text(cff, encoding="utf-8")

    rel_ids = [
        {"identifier": f"https://huggingface.co/datasets/{hf_repo}", "relation": "isIdenticalTo", "scheme": "url"},
        {"identifier": l1_concept_doi, "relation": "isDerivedFrom", "scheme": "doi"},
        {"identifier": f"https://huggingface.co/datasets/{l1_hf_repo}", "relation": "isDerivedFrom", "scheme": "url"},
        {"identifier": "https://github.com/frohrweck/Rediscover", "relation": "isSupplementTo", "scheme": "url"},
    ]
    if l1_version_doi and l1_version_doi != l1_concept_doi:
        rel_ids.append({"identifier": l1_version_doi, "relation": "isDerivedFrom", "scheme": "doi"})

    pc_desc = (
        f" Version {ver_short} adds the canonical postcorr_l2_v1 (postcorr v1.0) Layer 2 standoff post-OCR overlay "
        f"under layer2_postcorr/ ({int(pc_manifest.get('pages_patched_rows') or 0):,} aligned diplomatic<->patched pages, "
        f"{int(pc_manifest.get('tier_a_total') or 0):,} Tier-A + {int(pc_manifest.get('tier_b_total') or 0):,} Tier-B spans, "
        f"multi-volume zstd Parquets, TEI-P5 <choice>, search aliases, and confusion radar; zero local paths, Layer 1 untouched)."
        if pc_manifest
        else ""
    )

    zenodo_meta = {
        "title": f"{title_en} — Layer 2 Bilingual Enrichment ({ver_short})",
        "upload_type": "dataset",
        "description": (
            f"{subtitle_en}. Strictly separated Layer 2 bilingual English + Modern Standard German translations, "
            f"structured case/event triage, reading editions, and extracted historical Actor-Place Social Graph "
            f"({len(clean_cases):,} zero-truncation blocks, {sg['n_actors']:,} actors, {sg['n_places']:,} places, {sg['n_edges']:,} relations) "
            f"generated with dense {llm_attr} (human_verified: false).{pc_desc} Derived from Layer 1 diplomatic HTR/OCR "
            f"(https://doi.org/{l1_doi_str} / https://huggingface.co/datasets/{l1_hf_repo}). Contains ZERO raw archival images."
        ),
        "creators": [{"name": "Rohrweck, Florian", "affiliation": "Rediscover Project"}],
        "license": zenodo_license,
        "version": l2_version,
        "publication_date": TODAY_ISO,
        "language": "eng",
        "keywords": ["Digital Humanities", "Early Modern German", "Bavaria", "bavarikon", "Translation", "Social Network Analysis", "Knowledge Graph", "Layer 2 Enrichment", "Post-OCR Correction"],
        "related_identifiers": rel_ids,
    }
    (out_dir / ".zenodo.json").write_text(json.dumps(zenodo_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Hard Layer-2-Only & Zero-Image assertions
    assert not list(out_dir.rglob("*.jpg")) and not list(out_dir.rglob("*.png")), "Layer 2 release must contain ZERO raw images!"
    _scan_zero_leaks(out_dir, release_slug)

    qa_report = {
        "release_slug": release_slug,
        "layer": "layer2_bilingual_enrichment_only",
        "version": l2_version,
        "license": license_spdx,
        "derived_from_layer1_doi": l1_doi_str,
        "derived_from_layer1_concept_doi": l1_concept_doi,
        "n_volumes": len(book_nums),
        "n_blocks": len(clean_cases),
        "n_source_words": tot_words,
        "n_parse_errors": n_parse_err,
        "n_empty_de_blocks": n_empty_de,
        "social_graph": {"actors": sg["n_actors"], "places": sg["n_places"], "edges": sg["n_edges"]},
        "n_raw_images_bundled": 0,
        "llm_models_en": dict(llm_models_en),
        "llm_models_de": dict(llm_models_de),
        "postcorr_l2_v1": (
            {
                "schema_version": pc_manifest["schema_version"],
                "postcorr_engine": pc_manifest["postcorr_engine"],
                "public_safe": pc_manifest["public_safe"],
                "pages_patched_rows": pc_manifest["pages_patched_rows"],
                "spans_rows": pc_manifest["spans_rows"],
                "tier_a_total": pc_manifest["tier_a_total"],
                "tier_b_total": pc_manifest["tier_b_total"],
                "abbrev_total": pc_manifest["abbrev_total"],
            }
            if pc_manifest
            else None
        ),
        "zero_path_or_pii_leaks_verified": True,
        "human_verified": False,
    }
    (out_dir / "QA_AUDIT_REPORT.json").write_text(json.dumps(qa_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    n_files = _finalize_package(out_dir, zip_path, release_slug, f"{title_en} — Layer 2 Bilingual Enrichment", l2_version, license_spdx)
    qa_report["release_dir"] = str(out_dir)
    qa_report["zenodo_zip"] = str(zip_path)
    qa_report["zenodo_zip_mb"] = round(zip_path.stat().st_size / (1024 * 1024), 2)
    qa_report["n_files_verified"] = n_files
    return qa_report


def main() -> int:
    ap = argparse.ArgumentParser(description="Package 4 strictly split Layer 1 (v2.0) + Layer 2 (v2.0, dense 31B + postcorr_l2_v1) bavarikon releases")
    ap.add_argument("--enr-dir", default="data/exports/bavarikon_rural_courts/enrichment_v2_31b", help="Source dense 31B enrichment directory")
    ap.add_argument("--doi-rural-l1", default="", help="Zenodo v2.0 DOI for bavarian-rural-courts-htr")
    ap.add_argument("--doi-rural-l2", default="", help="Zenodo DOI for bavarian-rural-courts-enrichment")
    ap.add_argument("--doi-revolt-l1", default="", help="Zenodo v2.0 DOI for bavarian-peasant-revolt-1705-ocr")
    ap.add_argument("--doi-revolt-l2", default="", help="Zenodo DOI for bavarian-peasant-revolt-1705-enrichment")
    ap.add_argument("--l2-version", default="2.0.0", help="Semver version for Layer 2 enrichment releases (default: 2.0.0)")
    ap.add_argument("--l2-only", action="store_true", help="Package only the two Layer 2 enrichment releases (leaving Layer 1 untouched)")
    args = ap.parse_args()

    t0 = time.time()
    enr_root = Path(args.enr_dir)
    if not enr_root.is_absolute():
        enr_root = ROOT / enr_root

    all_cases = [json.loads(l) for l in (enr_root / "cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    en_model_map: dict[str, str] = {}
    for l in (enr_root / "blocks_en.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r0 = json.loads(l)
            en_model_map[r0["block_id"]] = str(r0.get("llm_model") or "google/gemma-4-31b-it")
    de_model_map: dict[str, str] = {}
    for l in (enr_root / "blocks_de.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r0 = json.loads(l)
            de_model_map[r0["block_id"]] = str(r0.get("llm_model") or "google/gemma-4-31b-it")

    if not args.l2_only:
        r1 = _package_layer1(
            release_slug="bavarian_rural_courts_htr",
            hf_repo="frohrweck/bavarian-rural-courts-htr",
            l2_hf_repo="frohrweck/bavarian-rural-courts-enrichment",
            title_en="Bavarian Rural Courts & Council Manuscripts HTR Corpus (Wasserburg am Inn & Hofmark Brandstetten, 1598–1799)",
            subtitle_en="First machine-readable Layer 1 diplomatic HTR of 4 previously untranscribed Public Domain (PDM 1.0) Early Modern Bavarian archival court & council books",
            license_spdx="CC-BY-4.0",
            hf_license="cc-by-4.0",
            zenodo_license="cc-by-4.0",
            book_nums=[1, 2, 3, 4],
            include_pdm_highlights=True,
            enr_root=enr_root,
            zenodo_doi=args.doi_rural_l1.strip(),
            concept_doi=RURAL_CONCEPT_DOI,
            v1_doi=RURAL_V1_DOI,
            l2_zenodo_doi=args.doi_rural_l2.strip(),
        )
        print(f"[OK 1/4] RURAL COURTS L1 v2.0 (CC-BY-4.0): {r1['n_pages']} pp, {r1['n_words']:,} words, {r1['n_raw_images_bundled']} PDM1 imgs -> {r1['zenodo_zip']} ({r1['zenodo_zip_mb']} MB)", flush=True)

    r2 = _package_layer2(
        release_slug="bavarian_rural_courts_enrichment",
        hf_repo="frohrweck/bavarian-rural-courts-enrichment",
        l1_hf_repo="frohrweck/bavarian-rural-courts-htr",
        l1_concept_doi=RURAL_CONCEPT_DOI,
        l1_version_doi=args.doi_rural_l1.strip() or RURAL_V1_DOI,
        title_en="Bavarian Rural Courts & Council Manuscripts (Wasserburg am Inn & Hofmark Brandstetten, 1598–1799)",
        subtitle_en="Dense google/gemma-4-31b-it bilingual EN+DE translations, small-town drama digests, canonical postcorr_l2_v1 standoff overlay, and village Actor-Place Social Graph derived from 4 Early Modern Bavarian court & council books",
        license_spdx="CC-BY-4.0",
        hf_license="cc-by-4.0",
        zenodo_license="cc-by-4.0",
        book_nums=[1, 2, 3, 4],
        enr_root=enr_root,
        all_cases=all_cases,
        en_model_map=en_model_map,
        de_model_map=de_model_map,
        zenodo_doi=args.doi_rural_l2.strip(),
        concept_doi=RURAL_L2_CONCEPT_DOI,
        l2_version=args.l2_version,
        postcorr_root=SRC_ROOT / "layer2_postcorr_rural_courts",
    )
    print(f"[OK L2-A] RURAL COURTS L2 v{args.l2_version} (CC-BY-4.0): {r2['n_blocks']} blocks, {r2['social_graph']['actors']:,} actors, {r2['social_graph']['edges']:,} edges -> {r2['zenodo_zip']} ({r2['zenodo_zip_mb']} MB)", flush=True)

    if not args.l2_only:
        r3 = _package_layer1(
            release_slug="bavarian_peasant_revolt_1705_ocr",
            hf_repo="frohrweck/bavarian-peasant-revolt-1705-ocr",
            l2_hf_repo="frohrweck/bavarian-peasant-revolt-1705-enrichment",
            title_en="Bavarian Peasant Revolt 1705/06 Complete 3-Part Acts OCR Corpus (Riezler & Wallmenich, 1912–1915)",
            subtitle_en="Complete 3-part historical source edition Layer 1 diplomatic OCR of the 1705/06 Bavarian Peasant Revolt against Habsburg occupation (zero raw images)",
            license_spdx="CC-BY-NC-SA-4.0",
            hf_license="cc-by-nc-sa-4.0",
            zenodo_license="cc-by-nc-sa-4.0",
            book_nums=[6, 5],
            include_pdm_highlights=False,
            enr_root=enr_root,
            zenodo_doi=args.doi_revolt_l1.strip(),
            concept_doi=REVOLT_CONCEPT_DOI,
            v1_doi=REVOLT_V1_DOI,
            l2_zenodo_doi=args.doi_revolt_l2.strip(),
        )
        print(f"[OK 3/4] PEASANT REVOLT L1 v2.0 (CC-BY-NC-SA-4.0): {r3['n_pages']} pp, {r3['n_words']:,} words, {r3['n_raw_images_bundled']} imgs -> {r3['zenodo_zip']} ({r3['zenodo_zip_mb']} MB)", flush=True)

    r4 = _package_layer2(
        release_slug="bavarian_peasant_revolt_1705_enrichment",
        hf_repo="frohrweck/bavarian-peasant-revolt-1705-enrichment",
        l1_hf_repo="frohrweck/bavarian-peasant-revolt-1705-ocr",
        l1_concept_doi=REVOLT_CONCEPT_DOI,
        l1_version_doi=args.doi_revolt_l1.strip() or REVOLT_V1_DOI,
        title_en="Bavarian Peasant Revolt 1705/06 Complete 3-Part Acts (Riezler & Wallmenich, 1912–1915)",
        subtitle_en="Dense google/gemma-4-31b-it bilingual EN+DE translations, uprising highlights digests, canonical postcorr_l2_v1 standoff overlay, and historical Actor-Place Social Graph of the 1705/06 Bavarian Peasant Revolt (zero raw images)",
        license_spdx="CC-BY-NC-SA-4.0",
        hf_license="cc-by-nc-sa-4.0",
        zenodo_license="cc-by-nc-sa-4.0",
        book_nums=[6, 5],
        enr_root=enr_root,
        all_cases=all_cases,
        en_model_map=en_model_map,
        de_model_map=de_model_map,
        zenodo_doi=args.doi_revolt_l2.strip(),
        concept_doi=REVOLT_L2_CONCEPT_DOI,
        l2_version=args.l2_version,
        postcorr_root=SRC_ROOT / "layer2_postcorr_peasant_revolt",
    )
    print(f"[OK L2-B] PEASANT REVOLT L2 v{args.l2_version} (CC-BY-NC-SA-4.0): {r4['n_blocks']} blocks, {r4['social_graph']['actors']:,} actors, {r4['social_graph']['edges']:,} edges -> {r4['zenodo_zip']} ({r4['zenodo_zip_mb']} MB)", flush=True)

    print(f"\nPACKAGED & ZERO-LEAKAGE AUDITED in {time.time() - t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
