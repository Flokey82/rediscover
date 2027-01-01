#!/usr/bin/env python3
"""Merge Batches 1-4 of the 27-Volume ÖNB Fuggerzeitungen (Cod. 8949-8975, 1568-1605)
Layer 2 Bilingual (EN + DE) Enrichment (`google/gemma-4-31b-it` dense) into:
  1. Unified Zenodo + Hugging Face release bundle (`data/releases/fuggerzeitungen_enrichment_v1/`)
     linked via `isDerivedFrom` to Layer 1 DOI `10.5281/zenodo.25727828`.
  2. Clean Google Drive German Reading Edition (`data/exports/fuggerzeitungen_corpus/google_drive_de_all27/`)
     led by `00_INHALTSVERZEICHNIS_DE.md` + `00_DISCOVERY_DIGEST_DE.md` + all 27 volumes
     + `Original_Transkriptionen_Diplomatisch/` (27 raw Layer 1 diplomatic `*_fulltext.txt` files).

Usage:
  .venv\\Scripts\\python.exe scripts/package_fuggerzeitungen_enrichment_release.py
  .venv\\Scripts\\python.exe scripts/package_fuggerzeitungen_enrichment_release.py --zenodo-doi 10.5281/zenodo.<ID> --concept-doi 10.5281/zenodo.<CID>
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
ENR_V2 = ROOT / "data/exports/fuggerzeitungen_corpus/enrichment_v2"
L1_VOLS = ROOT / "data/releases/fuggerzeitungen_htr_v1/volumes"
GDRIVE_STAGE = ROOT / "data/exports/fuggerzeitungen_corpus/google_drive_de_all27"
RELEASES_ROOT = ROOT / "data/releases"
RELEASE_SLUG = "fuggerzeitungen_enrichment"
HF_REPO = "frohrweck/fuggerzeitungen-enrichment"
LAYER1_ZENODO_DOI = "10.5281/zenodo.25727828"
LAYER1_HF_REPO = "frohrweck/fuggerzeitungen-htr"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _de_num(n: int) -> str:
    return f"{n:,}".replace(",", ".")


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
    for p in out_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() in (".jpg", ".jpeg", ".png", ".parquet", ".gz", ".zip"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden:
            if pat in txt:
                raise RuntimeError(f"SECRET/PATH LEAK DETECTED in {p}!")
        if email_re.search(txt):
            raise RuntimeError(f"EMAIL LEAK DETECTED in {p}!")


def _extract_de_heading_and_snippet(text: str, max_snippet: int = 165) -> tuple[str, str]:
    if not text:
        return ("", "")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    heading = ""
    body_lines = []
    for i, ln in enumerate(lines):
        if i == 0 and (ln.startswith("**") or ln.startswith("#")):
            heading = ln.strip("#* ").strip()
        elif not heading and len(ln) <= 110 and not ln.endswith("."):
            heading = ln.strip("#* ").strip()
        else:
            body_lines.append(ln)
    body = re.sub(r"\*\*([^*]+)\*\*", r"\1", re.sub(r"\s+", " ", " ".join(body_lines)).strip())
    if len(body) > max_snippet:
        cut = body[:max_snippet]
        m = re.search(r"^(.{75,}?[.!?])\s", cut)
        body = m.group(1) if m else cut.rsplit(" ", 1)[0].rstrip(",;:-") + " …"
    return heading.replace("*", "∗"), body


def _export_l1_fulltexts(orig_dir: Path) -> int:
    orig_dir.mkdir(parents=True, exist_ok=True)
    n_written = 0
    for cod in range(8949, 8976):
        src = L1_VOLS / f"Cod_{cod}.jsonl.gz"
        if not src.exists():
            continue
        dst = orig_dir / f"Fuggerzeitungen_Cod_{cod}_fulltext.txt"
        if dst.exists() and dst.stat().st_size > 1000:
            n_written += 1
            continue
        parts = [
            f"# ÖNB Fuggerzeitungen — Cod. {cod} (Diplomatische Layer-1-Originaltranskription)",
            f"# Quelle: Österreichische Nationalbibliothek (Wien) · Maschinelle HTR (human_verified: false)",
            f"# Layer-1-DOI: https://doi.org/{LAYER1_ZENODO_DOI}",
            "",
        ]
        with gzip.open(src, "rt", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                txt = (row.get("text") or "").strip()
                if not txt:
                    continue
                cidx = row.get("canvas_index", "")
                lbl = row.get("canvas_label", "")
                url = row.get("viewer_url", "")
                parts.append(f"=== Canvas {cidx} ({lbl}) | {url} ===")
                parts.append(txt)
                parts.append("")
        dst.write_text("\n".join(parts), encoding="utf-8")
        n_written += 1
    return n_written


def _build_cmif_xml(merged_blocks: list[dict[str, Any]], dst: Path, zenodo_doi: str) -> int:
    """Export TEI-CMIF (Correspondence Metadata Interchange Format) for correspSearch compatibility."""
    NS = "http://www.tei-c.org/ns/1.0"
    ET.register_namespace("", NS)
    tei = ET.Element(f"{{{NS}}}TEI")
    hdr = ET.SubElement(tei, f"{{{NS}}}teiHeader")
    fdesc = ET.SubElement(hdr, f"{{{NS}}}fileDesc")
    tstmt = ET.SubElement(fdesc, f"{{{NS}}}titleStmt")
    ET.SubElement(tstmt, f"{{{NS}}}title").text = "ÖNB Fuggerzeitungen (Cod. 8949-8975, 1568-1605) — Machine-Extracted Dispatch Metadata (CMIF, human_verified=false)"
    pstmt = ET.SubElement(fdesc, f"{{{NS}}}publicationStmt")
    ET.SubElement(pstmt, f"{{{NS}}}publisher").text = "Rediscover Historical HTR Platform (Florian Rohrweck)"
    idno = ET.SubElement(pstmt, f"{{{NS}}}idno", type="url")
    idno.text = f"https://doi.org/{zenodo_doi}" if zenodo_doi else f"https://huggingface.co/datasets/{HF_REPO}"
    sdesc = ET.SubElement(fdesc, f"{{{NS}}}sourceDesc")
    ET.SubElement(sdesc, f"{{{NS}}}bibl").text = "Österreichische Nationalbibliothek (ÖNB), Wien: Cod. 8949–8975 (Fuggerzeitungen, 1568–1605)"

    pdesc = ET.SubElement(hdr, f"{{{NS}}}profileDesc")
    n_entries = 0
    for r in merged_blocks:
        en = r.get("en") or {}
        place = str(en.get("primary_origin_place") or "").strip()
        date_iso = str(en.get("primary_date_iso") or "").strip()
        if not place and not date_iso:
            continue
        if place.lower() in ("unknown", "none", "n/a", "unbekannt", ""):
            place = ""
        if not place and not re.match(r"^\d{4}", date_iso):
            continue
        cd = ET.SubElement(pdesc, f"{{{NS}}}correspDesc", key=r["block_id"], ref=r.get("viewer_url") or "")
        sent = ET.SubElement(cd, f"{{{NS}}}correspAction", type="sent")
        if place:
            ET.SubElement(sent, f"{{{NS}}}placeName").text = place
        if re.match(r"^\d{4}(-\d{2}(-\d{2})?)?$", date_iso):
            ET.SubElement(sent, f"{{{NS}}}date", when=date_iso).text = date_iso
        rec = ET.SubElement(cd, f"{{{NS}}}correspAction", type="received")
        ET.SubElement(rec, f"{{{NS}}}persName").text = "Fugger House (Augsburg)"
        ET.SubElement(rec, f"{{{NS}}}placeName").text = "Augsburg"
        n_entries += 1

    txt_el = ET.SubElement(tei, f"{{{NS}}}text")
    body = ET.SubElement(txt_el, f"{{{NS}}}body")
    ET.SubElement(body, f"{{{NS}}}p").text = f"{n_entries} dated/localized Fuggerzeitungen dispatches extracted via Rediscover Layer 2 (google/gemma-4-31b-it, human_verified=false)."

    tree = ET.ElementTree(tei)
    ET.indent(tree, space="  ")
    tree.write(dst, encoding="utf-8", xml_declaration=True)
    return n_entries


def _build_unified_graph(merged_blocks: list[dict[str, Any]], graph_dir: Path) -> tuple[list[dict], list[dict]]:
    node_counts: dict[tuple[str, str], int] = collections.Counter()
    node_vols: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    edge_map: dict[tuple[str, str, str], dict[str, Any]] = {}

    for r in merged_blocks:
        cod = str(r.get("cod") or "")
        en = r.get("en") or {}
        date_iso = str(en.get("primary_date_iso") or "").strip()
        for a in (en.get("actors") or []):
            name = str(a.get("name") if isinstance(a, dict) else a).strip()
            if name and len(name) > 1 and name.lower() not in ("unknown", "none", "n/a"):
                node_counts[("actor", name)] += 1
                node_vols[("actor", name)].add(cod)
        for p in (en.get("places") or []):
            name = str(p.get("name") if isinstance(p, dict) else p).strip()
            if name and len(name) > 1 and name.lower() not in ("unknown", "none", "n/a"):
                node_counts[("place", name)] += 1
                node_vols[("place", name)].add(cod)
        for rel in (en.get("relations") or []):
            if not isinstance(rel, dict):
                continue
            src = str(rel.get("source") or rel.get("from") or "").strip()
            dst = str(rel.get("target") or rel.get("to") or "").strip()
            rtype = str(rel.get("relation") or rel.get("type") or "related_to").strip()
            if not src or not dst or src == dst:
                continue
            k = (src, dst, rtype)
            if k not in edge_map:
                edge_map[k] = {
                    "source": src,
                    "target": dst,
                    "relation": rtype,
                    "weight": 0,
                    "first_date": date_iso,
                    "sample_block_id": r["block_id"],
                    "sample_viewer_url": r.get("viewer_url") or "",
                }
            edge_map[k]["weight"] += 1
            if date_iso and (not edge_map[k]["first_date"] or date_iso < edge_map[k]["first_date"]):
                edge_map[k]["first_date"] = date_iso

    nodes = [
        {"node_type": nt, "label": lbl, "mentions": cnt, "volumes_count": len(node_vols[(nt, lbl)])}
        for (nt, lbl), cnt in sorted(node_counts.items(), key=lambda kv: -kv[1])
    ]
    edges = sorted(edge_map.values(), key=lambda e: -e["weight"])

    (graph_dir / "social_graph.json").write_text(
        json.dumps({"stats": {"nodes": len(nodes), "edges": len(edges)}, "nodes": nodes, "edges": edges}, ensure_ascii=False),
        encoding="utf-8",
    )

    # Compact GraphML (top 4,000 nodes & 8,000 edges for instant Gephi/Cytoscape loading)
    gml_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="d0" for="node" attr.name="node_type" attr.type="string"/>',
        '  <key id="d1" for="node" attr.name="mentions" attr.type="int"/>',
        '  <key id="d2" for="edge" attr.name="relation" attr.type="string"/>',
        '  <key id="d3" for="edge" attr.name="weight" attr.type="int"/>',
        '  <graph id="Fuggerzeitungen_1568_1605" edgedefault="directed">',
    ]
    from xml.sax.saxutils import escape
    top_nodes = nodes[:4000]
    node_ids = {}
    for idx, n in enumerate(top_nodes):
        nid = f"n{idx}"
        node_ids[n["label"]] = nid
        gml_lines.append(
            f'    <node id="{nid}"><data key="d0">{escape(n["node_type"])}</data><data key="d1">{n["mentions"]}</data></node>'
        )
    eidx = 0
    for e in edges:
        if e["source"] in node_ids and e["target"] in node_ids:
            gml_lines.append(
                f'    <edge id="e{eidx}" source="{node_ids[e["source"]]}" target="{node_ids[e["target"]]}">'
                f'<data key="d2">{escape(e["relation"])}</data><data key="d3">{e["weight"]}</data></edge>'
            )
            eidx += 1
            if eidx >= 12000:
                break
    gml_lines.extend(["  </graph>", "</graphml>"])
    (graph_dir / "social_graph.graphml").write_text("\n".join(gml_lines), encoding="utf-8")
    return nodes, edges


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zenodo-doi", default="", help="Permanent Zenodo DOI to embed")
    ap.add_argument("--concept-doi", default="", help="Zenodo Concept DOI")
    args = ap.parse_args()

    out_dir = RELEASES_ROOT / f"{RELEASE_SLUG}_v1"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sub in ("data", "jsonl", "graph", "reader_de"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    GDRIVE_STAGE.mkdir(parents=True, exist_ok=True)

    # 1. Load & merge all 4 batches (Cod. 8949-8975)
    en_by_id: dict[str, dict] = {}
    de_by_id: dict[str, dict] = {}
    vol_files_de: dict[int, Path] = {}
    for b in range(1, 5):
        bdir = ENR_V2 / f"batch_{b}"
        for ln in (bdir / "blocks_en.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                en_by_id[r["block_id"]] = r
        for ln in (bdir / "blocks_de.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                de_by_id[r["block_id"]] = r
        gd = bdir / "google_drive_de"
        if gd.exists():
            for fp in gd.glob("Fuggerzeitungen_Cod_*_uebersetzung_de.md"):
                m = re.search(r"Cod_(\d+)", fp.name)
                if m:
                    vol_files_de[int(m.group(1))] = fp

    merged_blocks: list[dict[str, Any]] = []
    by_cod: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    place_by_cod: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    topic_counts: collections.Counter = collections.Counter()
    lang_counts: collections.Counter = collections.Counter()

    for bid in sorted(en_by_id.keys()):
        er = en_by_id[bid]
        dr = de_by_id.get(bid) or {}
        en = er.get("en") or {}
        cod_str = str(er.get("cod") or "")
        m_c = re.search(r"(\d{4})", cod_str)
        cod_num = int(m_c.group(1)) if m_c else 0
        row = {
            "block_id": bid,
            "cod": f"Cod. {cod_num}" if cod_num else cod_str,
            "cod_num": cod_num,
            "date_raw": str(er.get("date_raw") or ""),
            "page_start": int(er.get("page_start") or 0),
            "page_end": int(er.get("page_end") or 0),
            "viewer_url": str(er.get("viewer_url") or ""),
            "mean_conf": float(er.get("mean_conf") or 0.0),
            "n_words": int(er.get("n_words") or 0),
            "llm_model": str(er.get("llm_model") or "google/gemma-4-31b-it"),
            "human_verified": False,
            "en": en,
            "translation_de": str(dr.get("translation_de") or ""),
        }
        merged_blocks.append(row)
        by_cod[cod_num].append(row)
        op = str(en.get("primary_origin_place") or "").strip()
        if op and op.lower() not in ("unknown", "none", "n/a", "unbekannt"):
            place_by_cod[op][cod_num] += 1
        for tp in (en.get("topics") or []):
            t = str(tp).strip().lower()
            if t:
                topic_counts[t] += 1
        for lg in (en.get("languages") or []):
            l = str(lg).strip().lower()
            if l:
                lang_counts[l] += 1

    print(f"[MERGE] Loaded {len(merged_blocks):,} bilingual blocks across {len(by_cod)} volumes | DE files={len(vol_files_de)}", flush=True)
    assert len(by_cod) == 27, f"Expected 27 volumes, got {len(by_cod)}"
    assert len(vol_files_de) == 27, f"Expected 27 German markdown volumes, got {len(vol_files_de)}"

    # 2. Build unified 27-volume social graph + TEI-CMIF
    nodes, edges = _build_unified_graph(merged_blocks, out_dir / "graph")
    cmif_n = _build_cmif_xml(merged_blocks, out_dir / "graph/cmif.xml", args.zenodo_doi)
    print(f"[GRAPH+CMIF] nodes={len(nodes):,} | edges={len(edges):,} | cmif_dispatches={cmif_n:,}", flush=True)

    # 3. Write zstd Parquet tables + gzipped JSONL
    pq_rows = []
    with gzip.open(out_dir / "jsonl/bilingual_blocks.jsonl.gz", "wt", encoding="utf-8") as jgz:
        for r in merged_blocks:
            jgz.write(json.dumps(r, ensure_ascii=False) + "\n")
            en = r["en"]
            pq_rows.append({
                "block_id": r["block_id"],
                "cod": r["cod"],
                "date_raw": r["date_raw"],
                "page_start": r["page_start"],
                "page_end": r["page_end"],
                "viewer_url": r["viewer_url"],
                "mean_conf": r["mean_conf"],
                "n_words": r["n_words"],
                "llm_model": r["llm_model"],
                "human_verified": False,
                "primary_date_iso": str(en.get("primary_date_iso") or ""),
                "primary_origin_place": str(en.get("primary_origin_place") or ""),
                "headline_en": str(en.get("headline_en") or ""),
                "translation_en": str(en.get("translation_en") or ""),
                "translation_de": r["translation_de"],
                "discovery_score": int(en.get("discovery_score") or 0),
                "languages": ", ".join(str(x) for x in (en.get("languages") or [])),
                "topics": ", ".join(str(x) for x in (en.get("topics") or [])),
                "key_quote_orig": str(en.get("key_quote_orig") or ""),
            })

    pq.write_table(pa.Table.from_pylist(pq_rows), out_dir / "data/bilingual_blocks.parquet", compression="zstd", compression_level=9)
    pq.write_table(pa.Table.from_pylist(edges), out_dir / "data/correspondence_edges.parquet", compression="zstd", compression_level=9)
    pq.write_table(pa.Table.from_pylist(nodes), out_dir / "data/actors_places_nodes.parquet", compression="zstd", compression_level=9)

    # 4. Copy all 27 DE reader volumes into release + Google Drive staging
    for cod in range(8949, 8976):
        src_md = vol_files_de[cod]
        shutil.copy2(src_md, out_dir / "reader_de" / src_md.name)
        shutil.copy2(src_md, GDRIVE_STAGE / src_md.name)

    # 5. Export 27 raw Layer 1 diplomatic fulltexts for Google Drive subfolder
    n_orig = _export_l1_fulltexts(GDRIVE_STAGE / "Original_Transkriptionen_Diplomatisch")
    print(f"[GDRIVE ORIGINALS] Staged {n_orig}/27 raw Layer 1 diplomatic fulltexts", flush=True)

    # 6. Build Unified DISCOVERY_DIGEST_EN.md & DISCOVERY_DIGEST_DE.md (top 40 across all 27 volumes!)
    ranked_all = sorted(
        merged_blocks,
        key=lambda r: (int((r["en"] or {}).get("discovery_score") or 0), r["mean_conf"], r["n_words"]),
        reverse=True,
    )
    en_dig = [
        "# ÖNB *Fuggerzeitungen* (Cod. 8949–8975, 1568–1605) — Complete 27-Volume Discovery Digest (EN)",
        "",
        f"- **Scope:** **27 complete volumes** · **`{len(merged_blocks):,}` bilingual dispatch blocks** · **`{len(nodes):,}` historical actors & places** · **`{len(edges):,}` directed correspondence & event edges** · **`{cmif_n:,}` CMIF entries**",
        f"- **Model & Provenance:** `google/gemma-4-31b-it` (`human_verified: false`, zero-truncation pass) derived from Layer 1 HTR DOI `https://doi.org/{LAYER1_ZENODO_DOI}`.",
        "",
        "---",
        "",
        "## Top 40 Highest-Impact Dispatches Across Europe (1568–1605)",
        "",
    ]
    de_dig = [
        "# ÖNB *Fuggerzeitungen* (1568–1605) — Die spannendsten Nachrichten aus allen 27 Bänden (DE)",
        "",
        f"- **Umfang:** **Alle 27 Bände** (`Cod. 8949–8975`) · **{_de_num(len(merged_blocks))} übersetzte Nachrichten-Abschnitte** · **{_de_num(len(nodes))} genannte Personen & Orte**",
        "- **Hinweis:** Maschinelle Handschriftenerkennung + moderne deutsche Übertragung mit `google/gemma-4-31b-it` (`human_verified: false`). Jeder Eintrag verlinkt direkt zur farbigen Originalseite bei der Österreichischen Nationalbibliothek (Wien).",
        "",
        "---",
        "",
        "## Top 40 Highlights aus 37 Jahren europäischer Weltgeschichte",
        "",
    ]
    picked_en = 0
    seen_vol_cap: collections.Counter = collections.Counter()
    for r in ranked_all:
        if seen_vol_cap[r["cod_num"]] >= 3:
            continue
        en = r["en"]
        hl = str(en.get("headline_en") or "").strip()
        tr_en = str(en.get("translation_en") or "").strip()
        tr_de = r["translation_de"].strip()
        if len(tr_en) < 120 or len(tr_de) < 120 or "insufficient" in hl.lower():
            continue
        seen_vol_cap[r["cod_num"]] += 1
        picked_en += 1
        dt = str(en.get("primary_date_iso") or r["date_raw"] or "")
        pl = str(en.get("primary_origin_place") or "")
        sc = int(en.get("discovery_score") or 0)
        q_orig = str(en.get("key_quote_orig") or "").strip()
        en_dig.extend([
            f"### {picked_en}. {hl}",
            f"- **Source:** `{r['cod']}` (pp. `{r['page_start']}–{r['page_end']}`) · **{pl}** ({dt}) · Discovery `{sc}/10` · [View ÖNB Original]({r['viewer_url']})",
            "",
            tr_en[:1100] + (" …" if len(tr_en) > 1100 else ""),
            "",
        ])
        if q_orig:
            en_dig.append(f"> *Original HTR excerpt:* {q_orig}")
            en_dig.append("")
        en_dig.append("---")
        en_dig.append("")

        h_de, _ = _extract_de_heading_and_snippet(tr_de, max_snippet=900)
        de_dig.extend([
            f"### {picked_en}. {h_de or hl} ({r['cod']}, S. {r['page_start']}–{r['page_end']})",
            f"- **Herkunft:** `{r['cod']}` ({r['date_raw']}) · [Original-Scan bei der ÖNB ansehen]({r['viewer_url']})",
            "",
            tr_de[:1200] + (" …" if len(tr_de) > 1200 else ""),
            "",
            "---",
            "",
        ])
        if picked_en >= 40:
            break

    (out_dir / "DISCOVERY_DIGEST_EN.md").write_text("\n".join(en_dig), encoding="utf-8")
    (out_dir / "DISCOVERY_DIGEST_DE.md").write_text("\n".join(de_dig), encoding="utf-8")
    shutil.copy2(out_dir / "DISCOVERY_DIGEST_DE.md", GDRIVE_STAGE / "00_DISCOVERY_DIGEST_DE.md")

    # 7. Build top-sorted Master Index `00_INHALTSVERZEICHNIS_DE.md` across all 27 volumes!
    toc = [
        "# Inhaltsverzeichnis & Lese-Wegweiser durch alle 27 Bände",
        "## Die *Fuggerzeitungen* der Österreichischen Nationalbibliothek (1568–1605)",
        "",
        f"Willkommen! Hier liegen **alle 27 Bände** der berühmten handgeschriebenen *Fuggerzeitungen* (`Cod. 8949` bis `Cod. 8975`, knapp **40.000 Seiten** mit **{_de_num(len(merged_blocks))} übersetzten Nachrichten-Blöcken**) komplett auf modernem Hochdeutsch — das erste große Nachrichtennetzwerk der Renaissance, gesammelt von den Augsburger Bankiers Octavian Secundus und Philipp Eduard Fugger aus ganz Europa, dem Mittelmeerraum und Übersee!",
        "",
        "> **Tipp für den Einstieg:** Starte am besten mit **`00_DISCOVERY_DIGEST_DE.md`** — dort sind die **40 spektakulärsten Meldungen** aus 37 Jahren Weltgeschichte (Bartholomäusnacht, Spanische Armada, Türkenkriege, Hexenprozesse, Silberflotten aus Amerika, Papstwahlen) schon gesammelt.",
        "> **Original-Handschriften:** Im Unterordner **`Original_Transkriptionen_Diplomatisch/`** findest du zu jedem der 27 Bände die ungekürzte Original-Transkription (`Fuggerzeitungen_Cod_8949_fulltext.txt` bis `Cod_8975_fulltext.txt`), und jeder Eintrag verlinkt direkt zur farbigen Originalseite der ÖNB Wien.",
        "",
        "---",
        "",
        "## Schnellübersicht aller 27 Bände nach Jahren",
        "",
        "| Band | Zeitraum | Datei (Modernes Deutsch) | Abschnitte | Häufigste Korrespondenz-Orte | Original-Transkription |",
        "|---|---|---|---:|---|---|",
    ]

    PLACE_DE = {
        "rome": "Rom", "roma": "Rom", "venice": "Venedig", "venetia": "Venedig", "venezia": "Venedig",
        "antwerp": "Antwerpen", "cologne": "Köln", "prague": "Prag", "constantinople": "Konstantinopel",
        "vienna": "Wien", "brussels": "Brüssel", "strasbourg": "Straßburg", "france": "Frankreich",
        "genoa": "Genua", "low countries": "Niederlande", "netherlands": "Niederlande", "milan": "Mailand",
        "florence": "Florenz", "naples": "Neapel", "lisbon": "Lissabon", "london": "London",
        "munich": "München", "nuremberg": "Nürnberg", "augsburg": "Augsburg", "spain": "Spanien",
        "hungary": "Ungarn", "poland": "Polen", "transylvania": "Siebenbürgen", "turin": "Turin",
    }
    BAD_PLACES = {"unknown", "none", "n/a", "unbekannt", "unspecified", "not specified", "various", ""}

    def _norm_place_de(p: str) -> str:
        s = str(p or "").strip()
        if s.lower() in BAD_PLACES or len(s) < 2:
            return ""
        return PLACE_DE.get(s.lower(), s)

    vol_summaries_lines: list[str] = []
    for idx, cod in enumerate(range(8949, 8976), 1):
        vrows = by_cod[cod]
        date_raw = vrows[0]["date_raw"] if vrows else ""
        # Extract official year label from ÖNB date_raw (e.g. '16. Jhdt.; 1583' -> '1583'), fallback to median ISO year
        m_dr = re.findall(r"15\d\d|160\d", date_raw)
        if m_dr:
            yr_span = f"{m_dr[0]}–{m_dr[-1]}" if len(m_dr) >= 2 and m_dr[0] != m_dr[-1] else m_dr[0]
        else:
            yr_c = collections.Counter(m.group(0) for r in vrows for m in [re.search(r"15[6-9]\d|160[0-5]", str((r["en"] or {}).get("primary_date_iso") or ""))] if m)
            top_yrs = sorted(y for y, cnt in yr_c.items() if cnt >= 5)
            yr_span = f"{top_yrs[0]}–{top_yrs[-1]}" if len(top_yrs) >= 2 else (top_yrs[0] if top_yrs else date_raw)
        pl_c = collections.Counter()
        for r in vrows:
            op = _norm_place_de((r["en"] or {}).get("primary_origin_place") or "")
            if op:
                pl_c[op] += 1
        top_pl = ", ".join(p for p, _ in pl_c.most_common(4))
        fn_de = f"Fuggerzeitungen_Cod_{cod}_uebersetzung_de.md"
        fn_orig = f"Original_Transkriptionen_Diplomatisch/Fuggerzeitungen_Cod_{cod}_fulltext.txt"
        toc.append(f"| **Band {idx}** (`Cod. {cod}`) | {yr_span} | `{fn_de}` | {_de_num(len(vrows))} | {top_pl} | `{fn_orig}` |")

        # Detailed section per volume with top 3 highlights!
        vol_summaries_lines.append(f"### Band {idx}: `Cod. {cod}` ({yr_span}) — `{fn_de}`")
        vol_summaries_lines.append(f"- **Umfang:** {_de_num(len(vrows))} übersetzte Nachrichten-Abschnitte · **Schwerpunkt-Orte:** {top_pl or 'Europaweit'}")
        vol_summaries_lines.append("- **Ausgewählte Highlights aus diesem Band:**")
        v_ranked = sorted(vrows, key=lambda r: (int((r["en"] or {}).get("discovery_score") or 0), r["mean_conf"]), reverse=True)
        picked = 0
        seen_h = set()
        for r in v_ranked:
            h_de, snip = _extract_de_heading_and_snippet(r["translation_de"], max_snippet=155)
            if not h_de or h_de.lower() in seen_h or len(snip) < 45 or "unbekannt" in h_de.lower():
                continue
            seen_h.add(h_de.lower())
            vol_summaries_lines.append(f"  - **S. {r['page_start']} — {h_de}:** {snip} ([ÖNB-Scan]({r['viewer_url']}))")
            picked += 1
            if picked >= 3:
                break
        vol_summaries_lines.append("")

    # Geographic / Topic guide across all 27 volumes (clean German city names, merged Venetia+Venice, no 'unspecified')
    place_de_by_cod: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for op_raw, cmap in place_by_cod.items():
        op_de = _norm_place_de(op_raw)
        if op_de:
            place_de_by_cod[op_de].update(cmap)

    toc.extend([
        "",
        "---",
        "",
        "## Städte- & Nachrichten-Wegweiser (Woher kommen die meisten Berichte?)",
        "",
        "| Korrespondenz-Ort | Berichte gesamt | Besonders ergiebige Bände |",
        "|---|---:|---|",
    ])
    for place, cmap in sorted(place_de_by_cod.items(), key=lambda kv: -sum(kv[1].values()))[:14]:
        tot = sum(cmap.values())
        top_v = ", ".join(f"**Cod. {c}** ({n})" for c, n in cmap.most_common(4))
        toc.append(f"| **{place}** | {_de_num(tot)} | {top_v} |")

    toc.extend([
        "",
        "---",
        "",
        "## Alle 27 Bände im Detail (mit je 3 Lese-Highlights)",
        "",
        *vol_summaries_lines,
        "---",
        f"*Erstellt mit Rediscover (maschinelle Handschriftenerkennung + moderne deutsche Übertragung mit `google/gemma-4-31b-it`, `human_verified: false`). Layer-1-DOI: `https://doi.org/{LAYER1_ZENODO_DOI}`.*",
    ])
    toc_text = "\n".join(toc) + "\n"
    (out_dir / "00_INHALTSVERZEICHNIS_DE.md").write_text(toc_text, encoding="utf-8")
    (GDRIVE_STAGE / "00_INHALTSVERZEICHNIS_DE.md").write_text(toc_text, encoding="utf-8")

    # 8. Write HF Dataset Card README.md, CITATION.cff, .zenodo.json, datapackage.json, QA_AUDIT_REPORT.json
    doi_str = args.zenodo_doi or "PENDING_ZENODO_DOI"
    cdoi_str = args.concept_doi or doi_str
    readme = f"""---
license: cc-by-4.0
task_categories:
  - translation
  - text-generation
  - token-classification
language:
  - de
  - en
  - it
  - fr
  - es
  - nl
  - la
tags:
  - digital-humanities
  - historical-newspapers
  - fuggerzeitungen
  - early-modern-history
  - renaissance
  - correspondence-network
  - social-graph
  - tei-cmif
  - rediscover
configs:
  - config_name: bilingual_blocks
    data_files:
      - split: train
        path: data/bilingual_blocks.parquet
  - config_name: correspondence_edges
    data_files:
      - split: train
        path: data/correspondence_edges.parquet
  - config_name: actors_places_nodes
    data_files:
      - split: train
        path: data/actors_places_nodes.parquet
---

# ÖNB *Fuggerzeitungen* (`Cod. 8949–8975`, 1568–1605) — Layer 2 Bilingual Enrichment & Pan-European Correspondence Graph (`v1.0`)

Complete **27-volume** AI-translated (Modern English + Modern Standard German) and structured correspondence/social-network enrichment derived strictly from our standalone Layer 1 diplomatic HTR release ([`10.5281/zenodo.25727828`](https://doi.org/10.5281/zenodo.25727828) / [`frohrweck/fuggerzeitungen-htr`](https://huggingface.co/datasets/frohrweck/fuggerzeitungen-htr)).

- **Zenodo DOI:** `{doi_str}` (Concept DOI: `{cdoi_str}`)
- **Derived From (Layer 1 Diplomatic HTR):** `https://doi.org/{LAYER1_ZENODO_DOI}`
- **Coverage:** **27 complete volumes** (`Cod. 8949–8975`, 1568–1605) · **`{len(merged_blocks):,}` zero-truncation bilingual blocks** · **`{len(nodes):,}` historical actors & places** · **`{len(edges):,}` directed edges** · **`{cmif_n:,}` TEI-CMIF dispatches**
- **Translation & Extraction Model:** `google/gemma-4-31b-it` (dense 31B, zero retries, `human_verified: false`)
- **Zero Restricted Images:** Contains **zero** ÖNB scan images; every record preserves its direct clickable ÖNB Digital viewer URI.

## Scientific Rigor & Attribution
- All translations, summaries, headlines, and graph edges are **machine-generated Layer 2 hypotheses (`human_verified: false`)** kept strictly separate from Layer 1 diplomatic HTR.
- Original manuscripts preserved at the **Österreichische Nationalbibliothek (ÖNB), Vienna** (`Cod. 8949–8975`).

## Contents
- `data/bilingual_blocks.parquet` — `{len(merged_blocks):,}` rows (`block_id`, `cod`, `date_raw`, `viewer_url`, `primary_date_iso`, `primary_origin_place`, `headline_en`, `translation_en`, `translation_de`, `discovery_score`, `topics`, `languages`, `key_quote_orig`)
- `data/correspondence_edges.parquet` — `{len(edges):,}` directed historical actor/place relations
- `data/actors_places_nodes.parquet` — `{len(nodes):,}` historical actors & places with mention & volume counts
- `graph/cmif.xml` — TEI-CMIF correspondence metadata (`{cmif_n:,}` dated/localized dispatches)
- `graph/social_graph.json` & `graph/social_graph.graphml` — pan-European Renaissance news network
- `DISCOVERY_DIGEST_EN.md`, `DISCOVERY_DIGEST_DE.md`, `00_INHALTSVERZEICHNIS_DE.md`, and `reader_de/Fuggerzeitungen_Cod_8949..8975_uebersetzung_de.md` (all 27 German reading editions)
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    cff = f"""cff-version: 1.2.0
message: "If you use this Layer 2 bilingual enrichment or correspondence graph, please cite both this dataset and the underlying Layer 1 HTR corpus (10.5281/zenodo.25727828)."
title: "ÖNB Fuggerzeitungen (Cod. 8949-8975, 1568-1605): Complete 27-Volume Layer 2 Bilingual (EN+DE) Translations, TEI-CMIF & Pan-European Social Graph"
version: "1.0.0"
date-released: "2026-12-30"
doi: "{doi_str}"
license: CC-BY-4.0
authors:
  - family-names: Rohrweck
    given-names: Florian
"""
    (out_dir / "CITATION.cff").write_text(cff, encoding="utf-8")

    zmeta = {
        "title": "ÖNB Fuggerzeitungen (Cod. 8949–8975, 1568–1605): Complete 27-Volume Layer 2 Bilingual (EN+DE) Translations, TEI-CMIF & Pan-European Social Graph (v1.0)",
        "upload_type": "dataset",
        "description": (
            f"Complete 27-volume Layer 2 bilingual (English + Modern Standard German) translation, TEI-CMIF correspondence index "
            f"({cmif_n:,} dated/localized dispatches), and pan-European social network graph ({len(nodes):,} actors & places, "
            f"{len(edges):,} directed edges) across {len(merged_blocks):,} zero-truncation newsletter blocks from the "
            f"Österreichische Nationalbibliothek Fuggerzeitungen (Cod. 8949-8975, 1568-1605). Generated with google/gemma-4-31b-it "
            f"(human_verified=false) strictly derived from Layer 1 diplomatic HTR DOI 10.5281/zenodo.25727828. Contains zero raw ÖNB images."
        ),
        "creators": [{"name": "Rohrweck, Florian"}],
        "license": "cc-by-4.0",
        "version": "1.0.0",
        "keywords": ["Fuggerzeitungen", "Early Modern Europe", "Digital Humanities", "Historical Newspapers", "Correspondence Network", "TEI-CMIF", "Translation", "ÖNB", "Rediscover"],
        "related_identifiers": [
            {"identifier": LAYER1_ZENODO_DOI, "relation": "isDerivedFrom", "scheme": "doi"},
            {"identifier": f"https://huggingface.co/datasets/{HF_REPO}", "relation": "isIdenticalTo", "scheme": "url"},
        ],
    }
    (out_dir / ".zenodo.json").write_text(json.dumps(zmeta, indent=2, ensure_ascii=False), encoding="utf-8")

    dp = {
        "profile": "data-package",
        "name": RELEASE_SLUG,
        "title": zmeta["title"],
        "version": "1.0.0",
        "licenses": [{"name": "CC-BY-4.0", "path": "https://creativecommons.org/licenses/by/4.0/"}],
        "resources": [
            {"name": "bilingual_blocks", "path": "data/bilingual_blocks.parquet", "format": "parquet"},
            {"name": "correspondence_edges", "path": "data/correspondence_edges.parquet", "format": "parquet"},
            {"name": "actors_places_nodes", "path": "data/actors_places_nodes.parquet", "format": "parquet"},
            {"name": "cmif", "path": "graph/cmif.xml", "format": "xml"},
            {"name": "social_graph", "path": "graph/social_graph.json", "format": "json"},
        ],
    }
    (out_dir / "datapackage.json").write_text(json.dumps(dp, indent=2, ensure_ascii=False), encoding="utf-8")

    qa = {
        "volumes": len(by_cod),
        "blocks_total": len(merged_blocks),
        "de_reader_files": len(vol_files_de),
        "nodes_total": len(nodes),
        "edges_total": len(edges),
        "cmif_entries": cmif_n,
        "raw_images_bundled": 0,
        "all_human_verified_false": all(not r["human_verified"] for r in merged_blocks),
        "zenodo_doi": doi_str,
        "layer1_zenodo_doi": LAYER1_ZENODO_DOI,
        "top_languages": lang_counts.most_common(10),
        "top_topics": topic_counts.most_common(15),
    }
    (out_dir / "QA_AUDIT_REPORT.json").write_text(json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8")

    # 9. Hard Zero-Leak Scan!
    _scan_dir_for_leaks(out_dir)
    _scan_dir_for_leaks(GDRIVE_STAGE)

    # 10. SHA256SUMS.txt + Zenodo ZIP
    sha_lines = []
    all_files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    for p in all_files:
        sha_lines.append(f"{_sha256(p)}  {p.relative_to(out_dir).as_posix()}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    zip_path = RELEASES_ROOT / f"{RELEASE_SLUG}_v1.0_zenodo.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(out_dir).as_posix())
    print(f"[PACKAGED OK] {out_dir} | {len(all_files)+1} files | ZIP={zip_path.stat().st_size/1048576:.2f} MB | ZERO LEAKS!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
