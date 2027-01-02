#!/usr/bin/env python3
"""Two-Pass Bilingual (EN + DE) Alchemy Protocol, Decknamen Bridge & Court Laboratory Social Graph
Enrichment Pipeline for Landgrave Moritz of Hesse-Kassel's Alchemica (`research_path: medicine_alchemy_science`).

Strictly enforces Rediscover Layer 1 vs. Layer 2 invariants:
  - `human_verified: false` on every row, full provider/model attribution (`google/gemma-4-31b-it`,
    OpenRouter `provider: {"sort": "price"}`, `disable_thinking=True`).
  - Zero-truncation chunking (`<= 2` pages, `<= 3,200` chars per block).
  - **Hints-Augmented Mode (`postcorr v1.0`):** Never mutates Layer 1 diplomatic input! Instead,
    loads each codex's optional `postcorr/<record_id>/translator_hints.txt` and appends it to the
    EN/DE system prompt with an alchemical safeguard (accept paleographic fixes when context fits,
    ignore statistical splits/subs on authentic alchemical terms like `sieden` [boil], `annoch`,
    Decknamen, symbols, or proper names).
  - Two distinct translation passes per volume:
      1. Pass 1 (`EN`): Plain-English translation, structured laboratory recipes/protocols (`substances`,
         `alchemical_decknamen_and_symbols`, `apparatus_and_furnaces`, `processes`, `medical_metallurgical_aims`),
         Decknamen / Synonym Bridge (`decknamen_glossary.jsonl`), and Kassel Court Laboratory Social Graph
         (`patrons x alchemists x apothecaries x correspondents x places` -> `social_graph.json` & `.graphml`).
      2. Pass 2 (`DE`): Readable Modern Standard German reading edition (`reader_de/*_uebersetzung_de.md`,
         `DISCOVERY_DIGEST_DE.md`) ready for Google Drive packaging with `00_INHALTSVERZEICHNIS_DE.md`
         (`scripts/build_drive_inhaltsverzeichnis_de.py`), `00_MAGIE_HEXEN_VOLKSGLAUBE_DE.md`
         (`scripts/build_magic_folklore_guides_de.py`), and `Original_Transkriptionen_Diplomatisch/*_fulltext.txt`.
         NEVER auto-share on Google Drive — always ask the user explicitly first!

Usage:
  .venv\\Scripts\\python.exe scripts/run_kassel_alchemica_enrichment.py --all-done --watch --require-postcorr --provider openrouter --workers 6
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_esc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.core.llm_provider import (
    DEFAULT_OPENROUTER_MODEL,
    UsageTracker,
    chat_completion_json,
    chat_completion_text,
    default_model_for_provider,
)

EXPORT_ROOT = ROOT / "data/exports/kassel_alchemica"
DEFAULT_OUT = EXPORT_ROOT / "enrichment"
POSTCORR_ROOT = EXPORT_ROOT / "postcorr"
CATALOG_FP = ROOT / "data/corpora_htr/kassel_alchemica/catalog_kassel_alchemica.json"

_ALCH_GLOSSARY_EN = (
    "EARLY MODERN CHYMISTRY, ALCHEMY & COURT LABORATORY GLOSSARY (16th-17th c. Hesse-Kassel, ENHG + Latin):\n"
    "- Planetary metals & Unicode symbols: ☉ / Sol = gold; ☽ / Luna = silver; ☿ / Mercurius = mercury/quicksilver; "
    "♀ / Venus = copper; ♂ / Mars = iron; ♃ / Jupiter = tin; ♄ / Saturnus = lead; ♁ = antimony.\n"
    "- Elements & reagents: 🜁 = air; 🜂 / Δ = fire; 🜃 = earth; 🜄 / ∇ = water; 🜍 = sulfur; 🜔 = salt; 🜕 = nitre/saltpeter; "
    "🜖 = vitriol (sulfate); 🜗 = aqua fortis (nitric acid); 🜊 / acetum = vinegar; 🝆 / oo = oil (oleum); ✶ / 🜹 = sal ammoniac.\n"
    "- Apothecary weights: ℞ = Recipe (Take); ℔ = pound; ℥ / uncia = ounce (~30g); ʒ / drachma / Quentlin = dram (~3.7g); "
    "℈ = scruple (~1.25g); Lot = half-ounce (~15g); ss / β = semis (half); āā / ana = of each.\n"
    "- Common Decknamen (alchemical cover names): Spießglas/Antimonium = stibnite/antimony; Grüner Löwe = green vitriol/copper acetate/antimony ore; "
    "B.M. / Balneum Mariae = water bath; B.S. / Balneum siccum = sand/ash bath; Piger Henricus / Fauler Heinz = Athanor slow-burning furnace; "
    "Capelle / Kupelle = cupel; Retorte / Kolben / Helm / Alembic = distillation glassware; Lapis philosophorum = Philosophers' Stone; "
    "Aurum potabile = potable gold; Mercurius dulcis = calomel (mercurous chloride); Spiritus vini = distilled alcohol.\n"
    "- Key Kassel Court Laboratory figures: Landgraf Moritz von Hessen-Kassel (1572-1632), Landgraf Wilhelm IV., "
    "Johannes Hartmann (first European professor of chymistry, Marburg 1609), Raphael Egli, Jacobus Mosanus, "
    "Benedictus Figulus, Michael Maier, Oswald Croll, Johann Thölde / Basilius Valentinus, Heinrich Nolle, "
    "Joseph Du Chesne (Quercetanus), David Beuther, Conrad Schüler."
)

SYS_KASSEL_EN = (
    "You are an expert historian of early modern chymistry, alchemy, metallurgy, and Paracelsian medicine "
    "analyzing Landgrave Moritz of Hesse-Kassel's court laboratory archive (UB Kassel / ORKA, Ms. chem. et alchem.). "
    "You are reading Layer 1 machine HTR transcriptions (`human_verified: false`) in Early New High German, Latin, "
    "and occasional French/Dutch/English/Greek.\n\n"
    + _ALCH_GLOSSARY_EN
    + "\n\nSTRICT SCIENTIFIC RIGOR RULES:\n"
    "1. FAITHFUL TRANSLATION: Translate all readable text on these pages into clear Modern English. Resolve unambiguous "
    "alchemical symbols/abbreviations in brackets (e.g. `☿ [mercury]`, `B.M. [water bath]`), fix obvious single-char "
    "HTR slips only when certain from context, and write `[illegible]` when garbled. NEVER invent substances, doses, or people.\n"
    "2. EXTRACT PROTOCOLS, DECKNAMEN & SOCIAL GRAPH:\n"
    "   - Populate `protocols[]` for laboratory recipes, assaying procedures, distillations, or spagyric remedies.\n"
    "   - Populate `decknamen[]` whenever the text explicitly equates an alchemical cover-name, symbol, or cipher with a substance.\n"
    "   - Populate `actors[]` and `relations[]` for patrons, alchemists, physicians, apothecaries, correspondents, and places.\n"
    "3. Rate `interest_score` 1-5 (5 = vivid laboratory experiment/accident, named court alchemist/correspondence with Moritz, "
    "explicit Decknamen key, furnace blueprint, or rare metallurgical/spagyric protocol; 1 = routine index/fragment).\n"
    "4. Return ONLY ONE valid JSON object (no markdown fences):\n"
    "{\n"
    '  "content_type": "lab_diary|alchemical_recipe|metallurgy_assay|spagyric_medicine|correspondence|treatise_allegory|decknamen_glossary|apparatus_furnace|index_paratext",\n'
    '  "date_mentioned": "YYYY-MM-DD or YYYY or empty string",\n'
    '  "page_summary_en": "1-3 sentence factual summary",\n'
    '  "english_translation": "Complete faithful Modern English translation",\n'
    '  "protocols": [\n'
    '    {\n'
    '      "title_orig": "string",\n'
    '      "title_en": "string",\n'
    '      "aim": "transmutation|spagyric_medicine|metallurgy_assay|pigment_glass|acid_distillation|furnace_design|other",\n'
    '      "substances": [{"orig": "string", "en": "string", "symbol_or_deckname": "string", "modern_chemical_hint": "string", "qty": "string"}],\n'
    '      "apparatus": ["string"],\n'
    '      "processes": ["calcination|sublimation|distillation|digestion|cupellation|amalgamation|solution|coagulation|putrefaction|other"],\n'
    '      "steps_en": "concise protocol summary",\n'
    '      "interest_score": 3\n'
    '    }\n'
    '  ],\n'
    '  "decknamen": [{"term_or_symbol": "string", "decoded_meaning_en": "string", "modern_chemical_hint": "string"}],\n'
    '  "actors": [{"name": "string", "role": "patron|alchemist|physician|apothecary|correspondent|assayer|authority|other", "place": "string"}],\n'
    '  "relations": [{"source": "string", "target": "string", "relation": "corresponded_with|worked_for|sent_recipe_to|cited|collaborated_with|other", "place": "string"}],\n'
    '  "notable_quote_en": "Single most vivid or historically revealing sentence in English",\n'
    '  "interest_score": 3\n'
    "}"
)

SYS_KASSEL_DE = (
    "Du bist ein erfahrener Wissenschaftshistoriker und Übersetzer für frühneuzeitliche Alchemie, Chymiatrie, "
    "Metallurgie und Hofkorrespondenz (Alchemica-Sammlung des Landgrafen Moritz von Hessen-Kassel, UB Kassel / ORKA, "
    "16.–18. Jh.). Du liest maschinelle diplomatische HTR-Transkriptionen (Layer 1, `human_verified: false`) auf "
    "Frühneuhochdeutsch und Latein (gelegentlich Französisch, Niederländisch, Englisch oder Griechisch).\n"
    "WICHTIGES ALCHEMIE-GLOSSAR:\n"
    "- ☉/Sol = Gold, ☽/Luna = Silber, ☿/Mercurius = Quecksilber, ♀/Venus = Kupfer, ♂/Mars = Eisen, ♃/Jupiter = Zinn, ♄/Saturnus = Blei, ♁ = Antimon;\n"
    "- 🜍 = Schwefel, 🜔 = Salz, 🜕 = Salpeter, 🜖 = Vitriol, 🜗 = Scheidewasser (Salpetersäure), 🜊 = Essig, 🜂 = Feuer, 🜄 = Wasser, 🝆 = Öl, ✶/🜹 = Salmiak;\n"
    "- ℞ = Nimm (Recipe), ℔ = Pfund, ℥ = Unze, ʒ = Drachme/Quentchen, ℈ = Skrupel, Lot = halbe Unze;\n"
    "- B.M. = Wasserbad (Balneum Mariae), Piger Henricus / Fauler Heinz = Athanor-Dauerbrennofen, Spießglas = Antimon.\n"
    "STRENGE REGELN:\n"
    "1. REINES, FLÜSSIGES MODERNES HOCHDEUTSCH: Übertrage den gesamten lesbaren Text (auch lateinische, französische, "
    "englische, niederländische oder griechische Passagen!) vollständig in klares, anschauliches modernes Hochdeutsch. "
    "Erkläre alchemistische Symbole und Decknamen kurz in eckigen Klammern (z. B. `☿ [Quecksilber]`, `Piger Henricus [Athanor-Ofen]`).\n"
    "2. KEINE ERFINDUNGEN: Korrigiere eindeutige HTR-Verlesungen nur aus sicherem Kontext; wirklich unleserliche "
    "Stellen knapp mit `[unleserlich]` markieren.\n"
    "3. FORMATIERUNG: Beginne jeden neuen Eintrag / Brief / jedes Rezept mit einer **fetten Überschrift** samt "
    "Seitenangabe. Gib NUR die saubere deutsche Übertragung aus — ohne Vorwort, ohne Meta-Kommentar, ohne Code-Blöcke."
)


def _load_catalog() -> dict[str, dict[str, Any]]:
    if not CATALOG_FP.exists():
        return {}
    try:
        raw = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
        vols = raw if isinstance(raw, list) else raw.get("volumes", raw.get("records", []))
        return {str(v.get("record_id")): v for v in vols if v.get("record_id")}
    except Exception:
        return {}


def _load_postcorr_hints(rid: str) -> str:
    fp = POSTCORR_ROOT / rid / "translator_hints.txt"
    if not fp.exists():
        return ""
    txt = fp.read_text(encoding="utf-8", errors="ignore").strip()
    if not txt or "- `" not in txt:
        return ""
    return txt


def _build_sys_prompt(base_prompt: str, hints_txt: str, lang: str) -> str:
    if not hints_txt:
        return base_prompt
    if lang == "en":
        guard = (
            "\n\nOPTIONAL VOLUME-SPECIFIC POST-OCR READING HINTS (from statistical postcorr v1.0; "
            "accept when sentence context confirms a paleographic slip such as `oqua -> aqua`, `olcum -> oleum`, "
            "`sliessen -> fliessen`, or Latin nasal abbreviations; IGNORE any hint if the diplomatic token is an "
            "authentic alchemical/historical word such as `sieden` [boil], `annoch` [still], a Deckname, symbol, or proper name):\n"
        )
    else:
        guard = (
            "\n\nOPTIONALE BANDSPEZIFISCHE POST-OCR-LESEHINWEISE (statistisches postcorr v1.0; "
            "nutze sie, wenn der Satzkontext eine paläographische Verlesung bestätigt — z. B. `oqua -> aqua`, "
            "`sliessen -> fliessen`, lateinische Kürzel; IGNORIERE Hinweise, wenn das Originalwort ein echtes "
            "alchemistisches/historisches Wort wie `sieden`, `annoch`, ein Deckname, Symbol oder Eigenname ist):\n"
        )
    return base_prompt + guard + hints_txt


def _chunk_volume_pages(pages: list[dict[str, Any]], max_pages: int = 2, max_chars: int = 3200) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []
    buf_chars = 0

    def _flush() -> None:
        nonlocal buf, buf_chars
        if not buf:
            return
        p_nums = [int(p["page_1based"]) for p in buf]
        joined = "\n\n".join(
            f"[Seite {p['page_1based']} | {p.get('viewer_url', '')}]\n{p['text']}" for p in buf
        )
        blocks.append({
            "block_id": f"{buf[0]['record_id']}__p{p_nums[0]:04d}_{p_nums[-1]:04d}",
            "record_id": buf[0]["record_id"],
            "pages": p_nums,
            "viewer_url": buf[0].get("viewer_url", ""),
            "text": joined,
        })
        buf = []
        buf_chars = 0

    for p in pages:
        txt = (p.get("text") or "").strip()
        if p.get("skipped") or len(txt) < 35:
            continue
        if buf and (len(buf) >= max_pages or buf_chars + len(txt) > max_chars):
            _flush()
        buf.append(p)
        buf_chars += len(txt)
    _flush()
    return blocks


def _export_social_graph(blocks_en: list[dict[str, Any]], out_dir: Path) -> tuple[int, int]:
    nodes: dict[str, dict[str, Any]] = {}
    edges: Counter[tuple[str, str, str]] = Counter()
    for b in blocks_en:
        data = b.get("en") or {}
        for a in data.get("actors") or []:
            if not isinstance(a, dict):
                continue
            nm = str(a.get("name") or "").strip()
            if not nm or len(nm) < 2:
                continue
            nd = nodes.setdefault(nm, {"id": nm, "role": a.get("role", "other"), "places": set(), "mentions": 0})
            nd["mentions"] += 1
            if a.get("place"):
                nd["places"].add(str(a["place"]).strip())
        for r in data.get("relations") or []:
            if not isinstance(r, dict):
                continue
            s = str(r.get("source") or "").strip()
            t = str(r.get("target") or "").strip()
            rel = str(r.get("relation") or "other").strip()
            if s and t and s != t:
                edges[(s, t, rel)] += 1
                nodes.setdefault(s, {"id": s, "role": "other", "places": set(), "mentions": 0})
                nodes.setdefault(t, {"id": t, "role": "other", "places": set(), "mentions": 0})

    node_list = [
        {"id": k, "role": v["role"], "places": sorted(v["places"]), "mentions": v["mentions"]}
        for k, v in sorted(nodes.items(), key=lambda kv: -kv[1]["mentions"])
    ]
    edge_list = [
        {"source": s, "target": t, "relation": rel, "weight": w}
        for (s, t, rel), w in edges.most_common()
    ]
    (out_dir / "social_graph.json").write_text(
        json.dumps({"nodes": node_list, "edges": edge_list}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    gml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="role" for="node" attr.name="role" attr.type="string"/>',
        '  <key id="mentions" for="node" attr.name="mentions" attr.type="int"/>',
        '  <key id="rel" for="edge" attr.name="relation" attr.type="string"/>',
        '  <key id="w" for="edge" attr.name="weight" attr.type="int"/>',
        '  <graph id="kassel_alchemica_court_lab" edgedefault="directed">',
    ]
    id_map = {n["id"]: f"n{i}" for i, n in enumerate(node_list)}
    for n in node_list:
        nid = id_map[n["id"]]
        gml.append(
            f'    <node id="{nid}" label="{xml_esc(n["id"])}"><data key="role">{xml_esc(str(n["role"]))}</data>'
            f'<data key="mentions">{n["mentions"]}</data></node>'
        )
    for i, e in enumerate(edge_list):
        gml.append(
            f'    <edge id="e{i}" source="{id_map[e["source"]]}" target="{id_map[e["target"]]}">'
            f'<data key="rel">{xml_esc(e["relation"])}</data><data key="w">{e["weight"]}</data></edge>'
        )
    gml.extend(["  </graph>", "</graphml>"])
    (out_dir / "social_graph.graphml").write_text("\n".join(gml) + "\n", encoding="utf-8")
    return len(node_list), len(edge_list)


def _write_volume_readers(
    rid: str,
    meta: dict[str, Any],
    vol_blocks: list[dict[str, Any]],
    done_en: dict[str, dict[str, Any]],
    done_de: dict[str, dict[str, Any]],
    out_dir: Path,
    model: str,
    used_hints: bool,
) -> tuple[int, int]:
    title = str(meta.get("title") or rid)
    viewer = str(meta.get("viewer_url") or f"https://orka.bibliothek.uni-kassel.de/viewer/image/{rid}/")
    en_recs = [done_en[b["block_id"]] for b in vol_blocks if b["block_id"] in done_en]
    de_recs = [done_de[b["block_id"]] for b in vol_blocks if b["block_id"] in done_de]

    if en_recs:
        md_en = [
            f"# {title}",
            "",
            f"- **ORKA Record ID:** `{rid}` · [View Original on ORKA]({viewer})",
            f"- **Layer 2 AI Translation (`EN`):** `human_verified: false` · Model: `{model}` · Post-OCR Hints: `{'yes (postcorr v1.0)' if used_hints else 'none'}`",
            "",
        ]
        for r in en_recs:
            en = r.get("en") or {}
            p0, p1 = r["pages"][0], r["pages"][-1]
            ct = en.get("content_type") or "alchemical_text"
            score = en.get("interest_score", "")
            md_en.append(f"---\n### Pages {p0}–{p1} · `{ct}` (Interest: {score}/5) · [ORKA]({r['viewer_url']})\n")
            if en.get("page_summary_en"):
                md_en.append(f"> **Summary:** {en['page_summary_en']}\n")
            if en.get("english_translation"):
                md_en.append(str(en["english_translation"]).strip())
                md_en.append("")
        (out_dir / "reader_en" / f"{rid}_translation_en.md").write_text("\n".join(md_en), encoding="utf-8")

    if de_recs:
        md_de = [
            f"# {title}",
            "",
            f"> **Hinweis:** Moderne hochdeutsche Übertragung (Layer 2, `human_verified: false`, Modell `{model}`, "
            f"Post-OCR-Lesehinweise: `{'aktiv (postcorr v1.0)' if used_hints else 'keine'}`) aus maschineller diplomatischer HTR (Layer 1). "
            f"[Original-Digitalisat auf ORKA]({viewer}).",
            "",
        ]
        for r in de_recs:
            p0, p1 = r["pages"][0], r["pages"][-1]
            md_de.append(f"---\n*Seiten {p0}–{p1} · [ORKA-Digitalisat]({r['viewer_url']})*\n")
            md_de.append(str(r.get("translation_de") or "").strip())
            md_de.append("")
        (out_dir / "reader_de" / f"{rid}_uebersetzung_de.md").write_text("\n".join(md_de), encoding="utf-8")

    return len(en_recs), len(de_recs)


def _export_global_aggregates(
    out_dir: Path,
    done_en: dict[str, dict[str, Any]],
    done_de: dict[str, dict[str, Any]],
    catalog: dict[str, dict[str, Any]],
    tracker: UsageTracker,
    target_volumes: int,
    model: str,
) -> tuple[int, int, int, int]:
    ordered_en = sorted(done_en.values(), key=lambda r: (str(r.get("record_id", "")), int((r.get("pages") or [0])[0])))

    n_proto = 0
    n_deck = 0
    top_blocks: list[dict[str, Any]] = []
    with (out_dir / "protocols.jsonl").open("w", encoding="utf-8") as pf, (out_dir / "decknamen_glossary.jsonl").open("w", encoding="utf-8") as df:
        for rec in ordered_en:
            en = rec.get("en") or {}
            score = int(en.get("interest_score") or 0) if str(en.get("interest_score") or "").isdigit() else 0
            if score >= 4:
                top_blocks.append(rec)
            for pr in en.get("protocols") or []:
                if isinstance(pr, dict):
                    pf.write(json.dumps({"record_id": rec["record_id"], "pages": rec["pages"], "viewer_url": rec["viewer_url"], "human_verified": False, **pr}, ensure_ascii=False) + "\n")
                    n_proto += 1
            for dk in en.get("decknamen") or []:
                if isinstance(dk, dict):
                    df.write(json.dumps({"record_id": rec["record_id"], "pages": rec["pages"], "viewer_url": rec["viewer_url"], "human_verified": False, **dk}, ensure_ascii=False) + "\n")
                    n_deck += 1

    n_nodes, n_edges = _export_social_graph(ordered_en, out_dir)

    vol_done_files = sorted((out_dir / "vol_done").glob("*.json"))
    vols_done = len(vol_done_files)

    # Refresh DISCOVERY_DIGEST_EN.md and DISCOVERY_DIGEST_DE.md
    top_sorted = sorted(
        top_blocks,
        key=lambda r: (
            -int((r.get("en") or {}).get("interest_score") or 0),
            -len((r.get("en") or {}).get("protocols") or []),
            str(r.get("record_id", "")),
        ),
    )

    dig_en = [
        "# Landgrave Moritz of Hesse-Kassel's *Alchemica* — Layer 2 Discovery Digest (EN)",
        "",
        f"- **Updated:** `{datetime.now().isoformat(timespec='seconds')}` · **Volumes Enriched:** `{vols_done} / {target_volumes}`",
        f"- **Blocks (`EN` / `DE`):** `{len(done_en):,}` / `{len(done_de):,}` · **Model:** `{model}` (`human_verified: false`)",
        f"- **Extracted Lab Protocols:** `{n_proto:,}` · **Decknamen Entries:** `{n_deck:,}` · **Court Lab Social Graph:** `{n_nodes:,}` actors, `{n_edges:,}` edges",
        "",
        "## Top High-Interest Discoveries (Score 4–5)",
        "",
    ]
    for r in top_sorted[:80]:
        en = r.get("en") or {}
        rid = str(r["record_id"])
        title = str((catalog.get(rid) or {}).get("title") or rid)
        p0, p1 = r["pages"][0], r["pages"][-1]
        dig_en.append(f"### `{rid}` pp. {p0}–{p1} ({en.get('content_type', '')}, {en.get('interest_score', '')}/5) — {title[:80]}")
        if en.get("page_summary_en"):
            dig_en.append(f"- **Summary:** {en['page_summary_en']}")
        if en.get("notable_quote_en"):
            dig_en.append(f"- **Notable Quote:** *\"{en['notable_quote_en']}\"*")
        dig_en.append(f"- **ORKA:** {r['viewer_url']}\n")
    (out_dir / "DISCOVERY_DIGEST_EN.md").write_text("\n".join(dig_en), encoding="utf-8")

    dig_de = [
        "# Alchemica des Landgrafen Moritz von Hessen-Kassel — Entdeckungs-Übersicht (DE)",
        "",
        f"- **Aktualisiert:** `{datetime.now().isoformat(timespec='seconds')}` · **Aufbereitete Bände:** `{vols_done} / {target_volumes}`",
        f"- **Textblöcke (`EN` / `DE`):** `{len(done_en):,}` / `{len(done_de):,}` · **Modell:** `{model}` (`human_verified: false`)",
        f"- **Extrahierte Laborrezepte/-protokolle:** `{n_proto:,}` · **Decknamen-Schlüssel:** `{n_deck:,}` · **Soziales Netzwerk:** `{n_nodes:,}` Akteure, `{n_edges:,}` Verbindungen",
        "",
        "## Herausragende Fundstellen (Wertung 4–5)",
        "",
    ]
    for r in top_sorted[:80]:
        en = r.get("en") or {}
        rid = str(r["record_id"])
        title = str((catalog.get(rid) or {}).get("title") or rid)
        p0, p1 = r["pages"][0], r["pages"][-1]
        de_rec = done_de.get(r["block_id"])
        snippet = ""
        if de_rec and de_rec.get("translation_de"):
            first_lines = [ln.strip() for ln in str(de_rec["translation_de"]).splitlines() if ln.strip()]
            snippet = " ".join(first_lines[:2])[:260]
        dig_de.append(f"### `{rid}` S. {p0}–{p1} ({en.get('content_type', '')}, {en.get('interest_score', '')}/5) — {title[:80]}")
        if snippet:
            dig_de.append(f"- **Auszug (DE):** {snippet}…")
        elif en.get("page_summary_en"):
            dig_de.append(f"- **Kurzinhalt:** {en['page_summary_en']}")
        dig_de.append(f"- **ORKA-Digitalisat:** {r['viewer_url']}\n")
    (out_dir / "DISCOVERY_DIGEST_DE.md").write_text("\n".join(dig_de), encoding="utf-8")

    # Live STATUS_L2.md dashboard
    st_lines = [
        "# UB Kassel ORKA *Alchemica* — Layer 2 Bilingual Enrichment (`EN` + `DE`) Status",
        "",
        f"- **Updated:** `{datetime.now().isoformat(timespec='seconds')}`",
        f"- **Volumes Enriched:** **`{vols_done} / {target_volumes}`**",
        f"- **Blocks Complete:** **`{len(done_en):,}` EN** · **`{len(done_de):,}` DE**",
        f"- **Protocols Extracted:** `{n_proto:,}` · **Decknamen:** `{n_deck:,}` · **Social Graph:** `{n_nodes:,}` nodes / `{n_edges:,}` edges",
        f"- **Session Usage:** `{tracker.summary()}`",
        "",
        "| Record ID | Blocks EN | Blocks DE | Post-OCR Hints | Completed | Title |",
        "|---|---:|---:|---|---|---|",
    ]
    vol_rows = []
    for vf in vol_done_files:
        try:
            vol_rows.append(json.loads(vf.read_text(encoding="utf-8")))
        except Exception:
            pass
    for vr in sorted(vol_rows, key=lambda x: x.get("completed_at", ""), reverse=True)[:40]:
        st_lines.append(
            f"| `{vr['record_id']}` | {vr.get('blocks_en', 0)} | {vr.get('blocks_de', 0)} | "
            f"{'yes' if vr.get('used_postcorr_hints') else 'no'} | {vr.get('completed_at', '')} | {(vr.get('title') or '')[:65]} |"
        )
    tmp_st = out_dir / "STATUS_L2.md.tmp"
    tmp_st.write_text("\n".join(st_lines) + "\n", encoding="utf-8")
    tmp_st.replace(out_dir / "STATUS_L2.md")
    return n_proto, n_deck, n_nodes, n_edges


def main() -> int:
    ap = argparse.ArgumentParser(description="Layer 2 Bilingual (EN+DE) Alchemy Protocol & Social Graph Enrichment")
    ap.add_argument("--records", nargs="*", help="Specific ORKA record_ids with completed Layer 1 pages_ocr.jsonl")
    ap.add_argument("--all-done", action="store_true", help="Process all volumes with DONE.json under exports")
    ap.add_argument("--watch", action="store_true", help="Continuously watch for newly completed Layer 1 (+ postcorr) volumes")
    ap.add_argument("--poll-sec", type=int, default=30)
    ap.add_argument("--target-volumes", type=int, default=190)
    ap.add_argument("--provider", choices=("openrouter", "lemonade"), default="openrouter")
    ap.add_argument("--model", default=None)
    ap.add_argument("--provider-sort", default="price", help="OpenRouter provider routing sort (default: price)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--skip-de", action="store_true")
    ap.add_argument("--no-postcorr-hints", action="store_true", help="Disable postcorr v1.0 translator_hints.txt injection")
    ap.add_argument("--require-postcorr", action="store_true", help="Wait for postcorr/<rid>/DONE.json before enriching a volume")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reader_en").mkdir(exist_ok=True)
    (out_dir / "reader_de").mkdir(exist_ok=True)
    (out_dir / "vol_done").mkdir(exist_ok=True)

    catalog = _load_catalog()
    model = args.model or (DEFAULT_OPENROUTER_MODEL if args.provider == "openrouter" else default_model_for_provider(args.provider))

    en_fp = out_dir / "blocks_en.jsonl"
    de_fp = out_dir / "blocks_de.jsonl"
    err_fp = out_dir / "errors.jsonl"

    done_en: dict[str, dict[str, Any]] = {}
    if en_fp.exists():
        for ln in en_fp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    obj = json.loads(ln)
                    done_en[obj["block_id"]] = obj
                except Exception:
                    pass
    done_de: dict[str, dict[str, Any]] = {}
    if de_fp.exists():
        for ln in de_fp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    obj = json.loads(ln)
                    done_de[obj["block_id"]] = obj
                except Exception:
                    pass

    tracker = UsageTracker()
    write_lock = threading.Lock()
    vols_since_agg = 0

    print(
        f"[L2 INIT] provider={args.provider} model={model} sort={args.provider_sort} workers={args.workers} "
        f"hints={not args.no_postcorr_hints} require_postcorr={args.require_postcorr} "
        f"cached_en={len(done_en)} cached_de={len(done_de)}",
        flush=True,
    )

    while True:
        if args.records:
            candidates = list(args.records)
        elif args.all_done:
            candidates = sorted(p.parent.name for p in EXPORT_ROOT.glob("*/DONE.json"))
        else:
            ap.error("Specify --records <id...> or --all-done")

        ready_vols: list[str] = []
        for rid in candidates:
            if (out_dir / "vol_done" / f"{rid}.json").exists():
                continue
            if not (EXPORT_ROOT / rid / "pages_ocr.jsonl").exists():
                continue
            if args.require_postcorr and not (POSTCORR_ROOT / rid / "DONE.json").exists():
                continue
            ready_vols.append(rid)

        if ready_vols:
            print(f"[L2 QUEUE] {len(ready_vols)} volumes ready to enrich...", flush=True)
            for rid in ready_vols:
                jsonl_fp = EXPORT_ROOT / rid / "pages_ocr.jsonl"
                pages = [json.loads(line) for line in jsonl_fp.read_text(encoding="utf-8").splitlines() if line.strip()]
                pages.sort(key=lambda r: int(r.get("canvas_idx", 0)))
                vol_blocks = _chunk_volume_pages(pages)
                meta = catalog.get(rid) or {}
                title = str(meta.get("title") or rid)

                hints_txt = "" if args.no_postcorr_hints else _load_postcorr_hints(rid)
                sys_en = _build_sys_prompt(SYS_KASSEL_EN, hints_txt, "en")
                sys_de = _build_sys_prompt(SYS_KASSEL_DE, hints_txt, "de")

                todo_en = [b for b in vol_blocks if b["block_id"] not in done_en]
                todo_de = [] if args.skip_de else [b for b in vol_blocks if b["block_id"] not in done_de]
                vol_errors = 0

                print(
                    f"[VOL {rid}] {len(vol_blocks)} blocks (todo_en={len(todo_en)}, todo_de={len(todo_de)}) | "
                    f"hints={'yes' if hints_txt else 'no'} | {title[:65]}",
                    flush=True,
                )

                def _run_en(b: dict[str, Any]) -> None:
                    nonlocal vol_errors
                    try:
                        parsed = chat_completion_json(
                            provider=args.provider,
                            model=model,
                            system_prompt=sys_en,
                            user_prompt=b["text"],
                            required_any_keys=("english_translation", "page_summary_en"),
                            max_tokens=4096,
                            temperature=0.15,
                            disable_thinking=True,
                            tracker=tracker,
                            provider_sort=args.provider_sort if args.provider == "openrouter" else None,
                        )
                        rec = {
                            "block_id": b["block_id"],
                            "record_id": b["record_id"],
                            "pages": b["pages"],
                            "viewer_url": b["viewer_url"],
                            "human_verified": False,
                            "llm_provider": args.provider,
                            "llm_model": model,
                            "used_postcorr_hints": bool(hints_txt),
                            "en": parsed,
                        }
                        with write_lock:
                            with en_fp.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                fh.flush()
                            done_en[b["block_id"]] = rec
                    except Exception as exc:
                        with write_lock:
                            vol_errors += 1
                            with err_fp.open("a", encoding="utf-8") as ef:
                                ef.write(json.dumps({
                                    "ts": datetime.now().isoformat(timespec="seconds"),
                                    "pass": "en",
                                    "record_id": rid,
                                    "block_id": b["block_id"],
                                    "error": str(exc)[:400],
                                }, ensure_ascii=False) + "\n")
                        print(f"  [ERR EN] {b['block_id']}: {exc}", flush=True)

                def _run_de(b: dict[str, Any]) -> None:
                    nonlocal vol_errors
                    try:
                        txt_de, _raw = chat_completion_text(
                            provider=args.provider,
                            model=model,
                            system_prompt=sys_de,
                            user_prompt=b["text"],
                            max_tokens=4096,
                            temperature=0.20,
                            disable_thinking=True,
                            tracker=tracker,
                            provider_sort=args.provider_sort if args.provider == "openrouter" else None,
                        )
                        rec = {
                            "block_id": b["block_id"],
                            "record_id": b["record_id"],
                            "pages": b["pages"],
                            "viewer_url": b["viewer_url"],
                            "human_verified": False,
                            "llm_provider": args.provider,
                            "llm_model": model,
                            "used_postcorr_hints": bool(hints_txt),
                            "translation_de": txt_de,
                        }
                        with write_lock:
                            with de_fp.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                fh.flush()
                            done_de[b["block_id"]] = rec
                    except Exception as exc:
                        with write_lock:
                            vol_errors += 1
                            with err_fp.open("a", encoding="utf-8") as ef:
                                ef.write(json.dumps({
                                    "ts": datetime.now().isoformat(timespec="seconds"),
                                    "pass": "de",
                                    "record_id": rid,
                                    "block_id": b["block_id"],
                                    "error": str(exc)[:400],
                                }, ensure_ascii=False) + "\n")
                        print(f"  [ERR DE] {b['block_id']}: {exc}", flush=True)

                jobs = [("en", b) for b in todo_en] + [("de", b) for b in todo_de]
                if jobs:
                    def _dispatch(item: tuple[str, dict[str, Any]]) -> None:
                        kind, blk = item
                        if kind == "en":
                            _run_en(blk)
                        else:
                            _run_de(blk)

                    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                        list(ex.map(_dispatch, jobs))

                n_en, n_de = _write_volume_readers(rid, meta, vol_blocks, done_en, done_de, out_dir, model, bool(hints_txt))
                all_ok = (n_en == len(vol_blocks)) and (args.skip_de or n_de == len(vol_blocks)) and vol_errors == 0
                if all_ok:
                    vd = {
                        "record_id": rid,
                        "title": title,
                        "blocks_total": len(vol_blocks),
                        "blocks_en": n_en,
                        "blocks_de": n_de,
                        "used_postcorr_hints": bool(hints_txt),
                        "llm_provider": args.provider,
                        "llm_model": model,
                        "human_verified": False,
                        "completed_at": datetime.now().isoformat(timespec="seconds"),
                    }
                    tmp_vd = out_dir / "vol_done" / f"{rid}.json.tmp"
                    tmp_vd.write_text(json.dumps(vd, ensure_ascii=False, indent=2), encoding="utf-8")
                    tmp_vd.replace(out_dir / "vol_done" / f"{rid}.json")
                    print(f"  [VOL DONE] {rid} ({n_en} EN / {n_de} DE) | {tracker.summary()}", flush=True)
                else:
                    print(f"  [VOL PARTIAL] {rid} ({n_en}/{len(vol_blocks)} EN, {n_de}/{len(vol_blocks)} DE, errs={vol_errors}) — will retry on next pass.", flush=True)

                vols_since_agg += 1
                if vols_since_agg >= 10:
                    _export_global_aggregates(out_dir, done_en, done_de, catalog, tracker, args.target_volumes, model)
                    vols_since_agg = 0

        n_proto, n_deck, n_nodes, n_edges = _export_global_aggregates(
            out_dir, done_en, done_de, catalog, tracker, args.target_volumes, model
        )
        vols_done = len(list((out_dir / "vol_done").glob("*.json")))

        if not args.watch:
            print(
                f"[DONE] Layer 2 exports ready in {out_dir} | vols={vols_done} | "
                f"protocols={n_proto} decknamen={n_deck} graph={n_nodes}n/{n_edges}e | {tracker.summary()}",
                flush=True,
            )
            return 0
        if vols_done >= args.target_volumes:
            print(
                f"[L2 ALL COMPLETE] Reached target {vols_done}/{args.target_volumes} volumes! "
                f"protocols={n_proto} decknamen={n_deck} graph={n_nodes}n/{n_edges}e | {tracker.summary()}",
                flush=True,
            )
            return 0
        time.sleep(max(10, args.poll_sec))


if __name__ == "__main__":
    raise SystemExit(main())
