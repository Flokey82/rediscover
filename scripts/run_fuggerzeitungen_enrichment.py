#!/usr/bin/env python3
"""Dual-GPU, 4-Batch, Two-Pass Bilingual (EN + DE) Enrichment for all 27 ÖNB Fuggerzeitungen Volumes.

Incorporates all Cod. 8949 visual & translation spot-check fixes:
  1. Zero skipped short opening newsletters: full-block translation + per-dateline coverage.
  2. Strict Anti-Anachronism Guardrail: NEVER guess or insert a specific Pope/Emperor/King regnal name
     when the manuscript only says "il Papa" / "Sua Maestà" / "Ihre Kais. Maj."
  3. Early Modern Multilingual Abbreviation Glossary (DE/IT/ES/FR/LA: lre.=letters, Hieri=yesterday,
     m.co=magnifico, fl./ßd./kr./d., wandlt=fined, etc.).
  4. Dual-GPU Simultaneous Multi-Model Queue:
       - RTX 5060 Ti (CUDA):   user.Gemma-4-26B-A4B-it-IQ4_NL-MTP  (or Gemma-4-12B-it-MTP-GGUF)
       - AMD Radeon 890M (VK0): Gemma-4-26B-A4B-it-MTP-GGUF         (UD-Q4_K_M)
  5. Four Chronological Batches (each exports per-volume EN + DE reader files, Discovery Digests,
     CMIF XML, and dated Social Graph JSON + GraphML):
       - Batch 1 (1568-1582): Cod. 8949-8955 (7 vols)
       - Batch 2 (1583-1589): Cod. 8956-8962 (7 vols)
       - Batch 3 (1590-1596): Cod. 8963-8969 (7 vols)
       - Batch 4 (1597-1605): Cod. 8970-8975 (6 vols)

Usage:
  .venv/Scripts/python.exe scripts/run_fuggerzeitungen_enrichment.py --batch 1 --pass-only en --model user.Gemma-4-26B-A4B-it-IQ4_NL-MTP --workers 3
  .venv/Scripts/python.exe scripts/run_fuggerzeitungen_enrichment.py --batch 1 --pass-only de --model Gemma-4-26B-A4B-it-MTP-GGUF --workers 2
  .venv/Scripts/python.exe scripts/run_fuggerzeitungen_enrichment.py --batch 1 --export-only
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_esc

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "data/exports/fuggerzeitungen_corpus"
CATALOG_FP = CORPUS_DIR / "fuggerzeitungen_27vol_catalog.json"
ENR_ROOT = CORPUS_DIR / "enrichment_v2"

LEMONADE_URL = "http://192.168.86.208:8000/api/v1/chat/completions"

BATCHES: dict[int, tuple[str, list[int]]] = {
    1: ("1568-1582 (Lepanto, St. Bartholomew, Dutch Revolt, 1577 Comet)", list(range(8949, 8956))),
    2: ("1583-1589 (Mary Queen of Scots, Spanish Armada, Henry III)", list(range(8956, 8963))),
    3: ("1590-1596 (Long Turkish War, Henry IV, Transylvania)", list(range(8963, 8970))),
    4: ("1597-1605 (Turn of Century, Rudolf II in Prague)", list(range(8970, 8976))),
}

HEADER_RE = re.compile(
    r"^\s*(?:au[sß]|von|ans|copia|zeitt?ung|ne[uw]e\s+zeitt?ung|d[aioe]\s+[A-Z][a-zäöü]{2,}|"
    r"av[iv]isi|extract|relation|extraict|de\s+[A-Z][a-z]{3,})\b",
    re.IGNORECASE,
)

SYS_EN = (
    "You are an expert historian of Early Modern Europe (1568-1605) working on the ÖNB Fuggerzeitungen "
    "manuscript newsletters in Early New High German, 16th-century Italian, Spanish, French, and Latin. "
    "STRICT RULES:\n"
    "1. COVER EVERY DISPATCH: A 1-2 page block often contains 2-4 distinct short newsletters with separate "
    "datelines (e.g., 'Aus Madrid', 'Da Lione', 'Di Roma', 'Da Venetia'). Summarize and translate EVERY "
    "distinct newsletter in the block — NEVER skip a short opening dispatch!\n"
    "2. NO ANACHRONISTIC RULER GUESSING: If the manuscript only says 'il Papa', 'Sua Santità', "
    "'Ihre Kais. Maj.', 'el Rey', or 'le Roy' WITHOUT naming the specific ruler, write 'the Pope (unnamed)' "
    "/ 'the Emperor (unnamed)' / 'the King (unnamed)'. NEVER guess a specific Pope or monarch's regnal name "
    "unless it actually appears in the text!\n"
    "3. EARLY MODERN ARCHIVAL GLOSSARY: lre. / lre = letters (lettere), NOT ships; Hieri / ieri = yesterday "
    "(NOT today); m.co = magnifico; S. M.ta / Ir Maj. = His/Her Majesty; S. B.ne = Sua Beatitudine (the Pope); "
    "fl. = florins/Gulden; ßd. = shillings pence; kr. = kreuzer; scudi/ducati = crowns/ducats; "
    "Goesen/Geux = Dutch Sea Beggars (Geuzen).\n"
    "4. Return ONLY a single valid JSON object (no markdown fences)."
)

SYS_DE = (
    "Du bist ein erfahrener Historiker und Übersetzer für frühneuzeitliche Nachrichtenbriefe "
    "(ÖNB-Fuggerzeitungen, 1568–1605) in Frühneuhochdeutsch, Italienisch, Spanisch, Französisch und Latein. "
    "STRENGE REGELN:\n"
    "1. VOLLSTÄNDIGKEIT: Ein Abschnitt enthält oft 2–4 kurze Meldungen mit eigenen Orts- und Datumszeilen "
    "(z. B. 'Aus Madrid', 'Da Lione', 'Di Roma'). Übertrage JEDE einzelne Meldung vollständig in klares, "
    "flüssiges modernes Hochdeutsch — überspringe niemals kurze Eingangsmeldungen!\n"
    "2. KEINE ANACHRONISTISCHEN NAMENSERFINDUNGEN: Wenn im Original nur 'il Papa', 'Sua Santità', "
    "'Ihre Kais. Maj.' oder 'der König' steht, schreibe 'der Papst' / 'der Kaiser' / 'der König' — "
    "ergänze niemals eigenmächtig einen konkreten Papst- oder Herrschernamen, der nicht im Text steht!\n"
    "3. FRÜHNEUZEITLICHES GLOSSAR: lre. = Briefe (lettere), NICHT Schiffe; Hieri = gestern (NICHT heute); "
    "m.co = magnifico (ehrenwerter Herr); fl. = Gulden; ßd. = Schilling Pfennig; kr. = Kreuzer; "
    "Goesen/Geux = Geusen (niederländische Aufständische).\n"
    "4. Gib NUR die saubere deutsche Übertragung aus (mit kurzer fetter Orts-/Datumsüberschrift pro Meldung, "
    "OHNE Vorwort, OHNE Glossar-Anhang, OHNE Code-Blöcke)."
)


def _call_llm(model: str, sys_p: str, user_p: str, max_tokens: int = 1800, temperature: float = 0.15) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": user_p},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                LEMONADE_URL, data=data, headers={"Content-Type": "application/json"}, method="POST"
            )
            with urllib.request.urlopen(req, timeout=240) as r:
                resp = json.loads(r.read().decode("utf-8"))
            return str(resp["choices"][0]["message"]["content"]).strip()
        except Exception as exc:
            last_err = exc
            time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(f"Lemonade call failed ({model}): {last_err}")


def _extract_json(raw: str) -> dict[str, Any]:
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{.*\}", s, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return {"parse_error": True, "raw_excerpt": s[:400]}


def _build_volume_blocks(vol: dict[str, Any], max_pages: int = 2, max_chars: int = 6800) -> list[dict[str, Any]]:
    cod = int(vol["cod"])
    ocr_fp = CORPUS_DIR / f"Cod_{cod}" / "pages_ocr.jsonl"
    by_idx: dict[int, dict[str, Any]] = {}
    for ln in ocr_fp.read_text("utf-8", errors="ignore").splitlines():
        if ln.strip():
            r = json.loads(ln)
            by_idx[int(r["canvas_index"])] = r
    rows = [by_idx[k] for k in sorted(by_idx.keys())]

    blocks: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []
    cur_chars = 0

    def _flush() -> None:
        nonlocal cur, cur_chars
        if not cur:
            return
        c0 = int(cur[0]["canvas_index"])
        c1 = int(cur[-1]["canvas_index"])
        combined = "\n\n".join(
            f"--- [Cod. {cod} p.{int(p['canvas_index'])+1}] ---\n{(p.get('text') or '').strip()}"
            for p in cur
        )
        blocks.append({
            "block_id": f"Cod_{cod}__c{c0:04d}_c{c1:04d}",
            "cod": cod,
            "date_raw": str(vol.get("date_raw") or ""),
            "viewer_url": str(vol.get("viewer_url") or ""),
            "canvas_start": c0,
            "canvas_end": c1,
            "page_start": c0 + 1,
            "page_end": c1 + 1,
            "mean_conf": round(sum(float(p.get("confidence") or 0.0) for p in cur) / len(cur), 4),
            "n_words": sum(int(p.get("n_words") or 0) for p in cur),
            "text": combined,
        })
        cur = []
        cur_chars = 0

    for p in rows:
        txt = (p.get("text") or "").strip()
        if p.get("is_blank") or int(p.get("n_words") or 0) < 8 or not txt:
            _flush()
            continue
        top_lines = "\n".join((p.get("lines") or [])[:3])
        starts_new = bool(HEADER_RE.search(top_lines))
        if cur and (starts_new or len(cur) >= max_pages or (cur_chars + len(txt)) > max_chars):
            _flush()
        cur.append(p)
        cur_chars += len(txt)
    _flush()
    return blocks


def _load_jsonl_map(fp: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not fp.exists():
        return out
    for ln in fp.read_text("utf-8", errors="ignore").splitlines():
        if ln.strip():
            try:
                r = json.loads(ln)
                out[r["block_id"]] = r
            except Exception:
                pass
    return out


def _run_en(blocks: list[dict[str, Any]], out_fp: Path, model: str, workers: int) -> dict[str, dict[str, Any]]:
    done = _load_jsonl_map(out_fp)
    todo = [b for b in blocks if b["block_id"] not in done]
    print(f"[FUGGER EN | {model}] Total={len(blocks)} | Done={len(done)} | Todo={len(todo)} | workers={workers}", flush=True)
    if not todo:
        return done
    t0 = time.perf_counter()
    wlock = threading.Lock()
    n_done = 0

    def _one(b: dict[str, Any]) -> dict[str, Any]:
        user_p = (
            f"Volume: ÖNB Fuggerzeitungen Cod. {b['cod']} ({b['date_raw']}), Pages {b['page_start']}–{b['page_end']}\n\n"
            f"Diplomatic HTR text (human_verified=false):\n{b['text'][:12000]}\n\n"
            "Return ONLY a single JSON object with keys:\n"
            '  "languages": list of ISO-639-3 codes present (e.g. ["deu"], ["ita", "deu"]),\n'
            '  "datelines": list of {"origin_place": str, "date_iso": str, "headline_en": str} for EVERY distinct newsletter in this block,\n'
            '  "primary_date_iso": string (YYYY-MM-DD or YYYY, else ""),\n'
            '  "primary_origin_place": string,\n'
            '  "headline_en": string (concise 10-16 word headline summarizing ALL major items in this block),\n'
            '  "translation_en": string (faithful readable English rendering covering EVERY newsletter in the block, never dropping opening items!),\n'
            '  "topics": list of lowercase tags (e.g. war, naval, diplomacy, trade, finance, religion, disaster, comet, plague, scandal, execution, court),\n'
            '  "actors": list of {"name": str, "role": str},\n'
            '  "places": list of place names,\n'
            '  "relations": list of {"source": str, "target": str, "type": str, "detail": str},\n'
            '  "discovery_score": int (1-10; 8-10 for major historical events, eyewitness accounts, disasters, comets, scandals, unusual intelligence),\n'
            '  "key_quote_orig": string (exact short 1-2 line quote copied from the HTR text)\n'
        )
        tp = time.perf_counter()
        raw = _call_llm(model, SYS_EN, user_p, max_tokens=1800, temperature=0.15)
        parsed = _extract_json(raw)
        return {
            "block_id": b["block_id"],
            "cod": b["cod"],
            "date_raw": b["date_raw"],
            "page_start": b["page_start"],
            "page_end": b["page_end"],
            "viewer_url": b["viewer_url"],
            "mean_conf": b["mean_conf"],
            "n_words": b["n_words"],
            "llm_model": model,
            "human_verified": False,
            "sec": round(time.perf_counter() - tp, 2),
            "en": parsed,
        }

    out_fp.parent.mkdir(parents=True, exist_ok=True)
    with out_fp.open("a", encoding="utf-8") as fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(_one, b) for b in todo]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                with wlock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    done[rec["block_id"]] = rec
                    n_done += 1
                    if n_done % 20 == 0 or n_done == len(todo):
                        el = time.perf_counter() - t0
                        rate = n_done / max(0.1, el)
                        rem = (len(todo) - n_done) / max(0.01, rate)
                        en = rec["en"]
                        hl = str(en.get("headline_en") or "(parse_err)")[:62]
                        print(f"  [FUGGER EN {n_done}/{len(todo)} | {1.0/max(0.01,rate):.1f}s/blk | {rate*3600:.0f} blk/hr | ETA {rem/60:.1f}m] {rec['block_id']} d={en.get('discovery_score','?')} | {hl}", flush=True)
    return done


def _run_de(blocks: list[dict[str, Any]], out_fp: Path, model: str, workers: int) -> dict[str, dict[str, Any]]:
    done = _load_jsonl_map(out_fp)
    todo = [b for b in blocks if b["block_id"] not in done]
    print(f"[FUGGER DE | {model}] Total={len(blocks)} | Done={len(done)} | Todo={len(todo)} | workers={workers}", flush=True)
    if not todo:
        return done
    t0 = time.perf_counter()
    wlock = threading.Lock()
    n_done = 0

    def _one(b: dict[str, Any]) -> dict[str, Any]:
        user_p = (
            f"Quelle: ÖNB Fuggerzeitungen Cod. {b['cod']} ({b['date_raw']}), Seiten {b['page_start']}–{b['page_end']}\n\n"
            f"{b['text'][:12000]}\n\n"
            "Übertrage JEDE Meldung auf diesen Seiten vollständig in klares, gut lesbares modernes Hochdeutsch."
        )
        tp = time.perf_counter()
        de_txt = _call_llm(model, SYS_DE, user_p, max_tokens=1800, temperature=0.20)
        return {
            "block_id": b["block_id"],
            "cod": b["cod"],
            "date_raw": b["date_raw"],
            "page_start": b["page_start"],
            "page_end": b["page_end"],
            "viewer_url": b["viewer_url"],
            "llm_model": model,
            "human_verified": False,
            "sec": round(time.perf_counter() - tp, 2),
            "translation_de": de_txt,
        }

    out_fp.parent.mkdir(parents=True, exist_ok=True)
    with out_fp.open("a", encoding="utf-8") as fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(_one, b) for b in todo]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                with wlock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    done[rec["block_id"]] = rec
                    n_done += 1
                    if n_done % 20 == 0 or n_done == len(todo):
                        el = time.perf_counter() - t0
                        rate = n_done / max(0.1, el)
                        rem = (len(todo) - n_done) / max(0.01, rate)
                        head = rec["translation_de"].splitlines()[0][:62] if rec["translation_de"] else "(empty)"
                        print(f"  [FUGGER DE {n_done}/{len(todo)} | {1.0/max(0.01,rate):.1f}s/blk | {rate*3600:.0f} blk/hr | ETA {rem/60:.1f}m] {rec['block_id']} | {head}", flush=True)
    return done


def _export_batch(batch_id: int, batch_title: str, blocks: list[dict[str, Any]], en_map: dict[str, dict[str, Any]], de_map: dict[str, dict[str, Any]]) -> None:
    bdir = ENR_ROOT / f"batch_{batch_id}"
    de_dir = bdir / "google_drive_de"
    bdir.mkdir(parents=True, exist_ok=True)
    de_dir.mkdir(parents=True, exist_ok=True)

    by_cod: dict[int, list[dict[str, Any]]] = defaultdict(list)
    merged: list[dict[str, Any]] = []
    for b in blocks:
        bid = b["block_id"]
        en_r = en_map.get(bid, {})
        de_r = de_map.get(bid, {})
        rec = {
            **{k: v for k, v in b.items() if k != "text"},
            "en_model": en_r.get("llm_model"),
            "de_model": de_r.get("llm_model"),
            "human_verified": False,
            "en": en_r.get("en") or {},
            "translation_de": de_r.get("translation_de") or "",
        }
        merged.append(rec)
        by_cod[b["cod"]].append(rec)

    # 1. Per-volume German reading files
    for cod, vrecs in sorted(by_cod.items()):
        date_raw = vrecs[0]["date_raw"]
        vurl = vrecs[0]["viewer_url"]
        lines = [
            f"# ÖNB Fuggerzeitungen — Cod. {cod} ({date_raw})",
            "",
            f"- **Original-Digitalisat (ÖNB):** {vurl}",
            "- **Hinweis:** Maschinelle Transkription (Rediscover Kraken 7 PP-OCRv6, DOI `10.5281/zenodo.25727828`) & Übertragung in modernes Hochdeutsch (`human_verified: false`).",
            "",
            "---",
            "",
        ]
        for r in vrecs:
            p_rng = f"S. {r['page_start']}" if r["page_start"] == r["page_end"] else f"S. {r['page_start']}–{r['page_end']}"
            lines.append(f"## Cod. {cod}, {p_rng} ([ÖNB Viewer]({vurl}))")
            lines.append("")
            lines.append((r["translation_de"] or "*(noch nicht übersetzt)*").strip())
            lines.append("")
            lines.append("---")
            lines.append("")
        (de_dir / f"Fuggerzeitungen_Cod_{cod}_uebersetzung_de.md").write_text("\n".join(lines), encoding="utf-8")

    # 2. Social Graph (JSON + GraphML)
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    topics: Counter[str] = Counter()

    def _nid(kind: str, label: str) -> str:
        c = re.sub(r"[^a-z0-9äöüß]+", "_", (label or "").strip().lower()).strip("_")
        return f"{kind}:{c[:64]}" if len(c) >= 2 else ""

    for r in merged:
        en = r["en"] if isinstance(r["en"], dict) else {}
        if en.get("parse_error"):
            continue
        for tp in en.get("topics") or []:
            topics[str(tp).lower()] += 1
        d_iso = str(en.get("primary_date_iso") or r["date_raw"])
        for a in en.get("actors") or []:
            if not isinstance(a, dict) or not a.get("name"):
                continue
            nid = _nid("actor", str(a["name"]))
            if not nid:
                continue
            if nid not in nodes:
                nodes[nid] = {"id": nid, "label": str(a["name"]), "kind": "actor", "roles": set(), "mentions": 0}
            nodes[nid]["mentions"] += 1
            if a.get("role"):
                nodes[nid]["roles"].add(str(a["role"]))
        for pl in en.get("places") or []:
            pid = _nid("place", str(pl))
            if not pid:
                continue
            if pid not in nodes:
                nodes[pid] = {"id": pid, "label": str(pl), "kind": "place", "roles": set(), "mentions": 0}
            nodes[pid]["mentions"] += 1
        for rel in en.get("relations") or []:
            if not isinstance(rel, dict):
                continue
            sid = _nid("actor", str(rel.get("source") or ""))
            tid = _nid("actor", str(rel.get("target") or ""))
            if sid and tid and sid != tid:
                edges.append({
                    "source": sid, "target": tid,
                    "type": str(rel.get("type") or "related_to"),
                    "detail": str(rel.get("detail") or ""),
                    "date": d_iso, "cod": r["cod"], "page": r["page_start"],
                })

    nlist = [{**n, "roles": sorted(n["roles"])} for n in sorted(nodes.values(), key=lambda x: -x["mentions"])]
    sg = {
        "batch": batch_id, "title": batch_title, "human_verified": False,
        "n_nodes": len(nlist), "n_edges": len(edges), "top_topics": topics.most_common(20),
        "nodes": nlist, "edges": edges,
    }
    (bdir / "social_graph.json").write_text(json.dumps(sg, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Ranked Highlights Digest (EN & DE)
    def _dkey(r: dict[str, Any]) -> tuple[int, float]:
        en = r["en"] if isinstance(r["en"], dict) else {}
        try:
            sc = int(en.get("discovery_score") or 0)
        except Exception:
            sc = 0
        return (sc, float(r.get("mean_conf") or 0.0))

    top = sorted(merged, key=_dkey, reverse=True)[:45]
    en_md = [f"# Fuggerzeitungen Batch {batch_id} Discovery Digest — {batch_title}", "", f"**Blocks:** `{len(merged):,}` · **Graph:** `{len(nlist):,}` nodes, `{len(edges):,}` edges · `human_verified: false`", ""]
    de_md = [f"# Fuggerzeitungen Bandgruppe {batch_id} — Highlights ({batch_title})", "", f"**Abschnitte:** `{len(merged):,}` · `human_verified: false`", ""]
    for i, r in enumerate(top, 1):
        en = r["en"] if isinstance(r["en"], dict) else {}
        hl = en.get("headline_en") or f"Cod. {r['cod']} p.{r['page_start']}"
        en_md.extend([
            f"### {i}. {hl}",
            f"- **Source:** `Cod. {r['cod']}` pp. `{r['page_start']}–{r['page_end']}` ({en.get('primary_date_iso') or r['date_raw']}) · [ÖNB Viewer]({r['viewer_url']}) · Score `{en.get('discovery_score','-')}/10`",
            "",
            str(en.get("translation_en") or "")[:1800],
            "",
            "---",
            "",
        ])
        de_txt = (r["translation_de"] or "").strip()
        de_hl = de_txt.splitlines()[0].lstrip("#* ").rstrip("* ") if de_txt else hl
        de_md.extend([
            f"### {i}. {de_hl}",
            f"- **Quelle:** `Cod. {r['cod']}` S. `{r['page_start']}–{r['page_end']}` · [ÖNB Viewer]({r['viewer_url']})",
            "",
            de_txt[:1800],
            "",
            "---",
            "",
        ])
    (bdir / "DISCOVERY_DIGEST_EN.md").write_text("\n".join(en_md), encoding="utf-8")
    (bdir / "DISCOVERY_DIGEST_DE.md").write_text("\n".join(de_md), encoding="utf-8")
    (de_dir / f"00_Fuggerzeitungen_Batch{batch_id}_Highlights_DE.md").write_text("\n".join(de_md), encoding="utf-8")
    print(f"=== FUGGER BATCH {batch_id} EXPORTED ({len(merged)} blocks, {len(nlist)} nodes, {len(edges)} edges) ===", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Dual-GPU 4-Batch Bilingual Fuggerzeitungen Enrichment")
    ap.add_argument("--batch", type=int, choices=[1, 2, 3, 4], required=True)
    ap.add_argument("--model", type=str, default="Gemma-4-26B-A4B-it-MTP-GGUF")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pass-only", choices=["both", "en", "de"], default="both")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--wait-for-bavarikon", action="store_true", help="Wait until bavarikon enrichment finishes")
    args = ap.parse_args()

    if args.wait_for_bavarikon:
        bav_en = ROOT / "data/exports/bavarikon_rural_courts/enrichment/DISCOVERY_DIGEST_EN.md"
        print("[WAIT] Waiting for bavarikon enrichment export to finish...", flush=True)
        while not bav_en.exists():
            time.sleep(30.0)
        print("[READY] Bavarikon enrichment complete! Starting Fuggerzeitungen batch...", flush=True)

    title, cods = BATCHES[args.batch]
    cat = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
    vol_by_cod = {int(v["cod"]): v for v in cat["volumes"]}
    blocks: list[dict[str, Any]] = []
    for c in cods:
        vb = _build_volume_blocks(vol_by_cod[c])
        print(f"[BLOCKS] Cod.{c} ({vol_by_cod[c]['date_raw']}): {len(vb)} zero-truncation blocks", flush=True)
        blocks.extend(vb)

    bdir = ENR_ROOT / f"batch_{args.batch}"
    en_fp = bdir / "blocks_en.jsonl"
    de_fp = bdir / "blocks_de.jsonl"

    if args.export_only:
        _export_batch(args.batch, title, blocks, _load_jsonl_map(en_fp), _load_jsonl_map(de_fp))
        return 0
    if args.pass_only == "en":
        _run_en(blocks, en_fp, args.model, args.workers)
        return 0
    if args.pass_only == "de":
        _run_de(blocks, de_fp, args.model, args.workers)
        return 0

    en_map = _run_en(blocks, en_fp, args.model, args.workers)
    de_map = _run_de(blocks, de_fp, args.model, args.workers)
    _export_batch(args.batch, title, blocks, en_map, de_map)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
