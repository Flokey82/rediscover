#!/usr/bin/env python3
"""Layer 2 Bilingual (EN + DE) Enrichment Pipeline for the Vatican Apostolic Library
*Avvisi di Roma / Urbino* (`MSS_Urb.lat.1038–1113`, 1554–1648).

Engineered specifically for high-density 16th–17th c. Italian/Latin manuscript newsletters
(~300–400 words/folio on color single pages, ~600–800 words/canvas on B&W microfilm spreads):
  1. Strict Word-Budgeted Chunking (`max_words=380`, `max_chars=2800`, `max_pages=2`):
     - Automatically splits dense single folios (>450 words) or landscape microfilm spreads
       along `L`/`R` halves or clean line boundaries so every LLM request stays compact and
       NEVER risks JSON truncation (`max_tokens=8192` EN JSON / `4096` DE prose).
     - Skips blank versos and residual low-confidence mirrored show-through pages
       (`word_count < 8`, or `med_conf < 0.72` with low alphabetic density) to avoid
       burning API tokens on empty versos.
  2. Two-Pass Bilingual Architecture (`EN` + `DE`) compatible with *Fuggerzeitungen* Layer 2:
     - Pass 1 (`EN` structured JSON): faithful Modern English translation covering EVERY
       dateline/newsletter in the block, extracted actors, places, relations, topics,
       correspondence datelines (TEI-CMIF), and 1–10 discovery score.
     - Pass 2 (`DE` prose): clean, fluent Modern Standard German reading edition
       (`<shelf_id>_uebersetzung_de.md`) + `DISCOVERY_DIGEST_DE.md`.
  3. OpenRouter Price-Optimized Routing (`--provider-sort price`):
     - Pins OpenRouter's `provider: {"sort": "price"}` for dense `google/gemma-4-31b-it`
       (cuts 75-volume bilingual cost ~50%, from ~$30 down to ~$13–$16!).
  4. Watch Mode (`--all-completed --watch`):
     - Runs completely in parallel with GPU 0 + GPU 1 HTR (0% GPU usage), translating
       every finished volume (`VOLUME_SUMMARY.json`) and automatically picking up new
       volumes as HTR completes them!

Usage:
  # 5-block smoke test on Volume 1 first:
  .venv\\Scripts\\python.exe scripts/run_vatican_avvisi_enrichment.py --volumes MSS_Urb.lat.1038.pt.A --limit-blocks 5 --provider-sort price --workers 4

  # Continuous background enrichment of all completed & incoming volumes:
  .venv\\Scripts\\python.exe scripts/run_vatican_avvisi_enrichment.py --all-completed --watch --provider-sort price --workers 8
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_esc

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rediscover.core.llm_provider import (
    UsageTracker,
    chat_completion_json,
    chat_completion_text,
    default_model_for_provider,
)

CORPUS_ROOT = ROOT / "data/corpora_htr/vatican_avvisi_urblat"
EXPORT_ROOT = ROOT / "data/exports/vatican_avvisi_urblat"
CATALOG_FP = CORPUS_ROOT / "catalog_avvisi_urblat.json"

HEADER_RE = re.compile(
    r"^\s*(?:d[aioe]\s+[A-Z][a-zàèéìòù]{2,}|av[iv]is[oi]|copia\b|per\s+l[r̃t]|"
    r"relation[e]|di\s+roma|da\s+roma|di\s+venetia|da\s+venetia|di\s+milano|da\s+milano|"
    r"di\s+napoli|di\s+fiorenza|di\s+genova|di\s+lione|di\s+parigi|di\s+anversa|"
    r"di\s+costantinopoli|da\s+const|di\s+vienna|di\s+praga|di\s+madrid|di\s+toledo)\b",
    re.IGNORECASE,
)

SYS_EN = (
    "You are an expert historian of Early Modern Italy and Europe (1554-1648) working on the "
    "Vatican Apostolic Library *Avvisi di Roma / Urbino* (`Urb.lat.1038-1113`) manuscript newsletters "
    "in 16th-17th century Italian (and occasional Latin, Spanish, or French).\n"
    "STRICT RULES:\n"
    "1. COVER EVERY DISPATCH: A block often contains 2-4 distinct short newsletters with separate "
    "datelines (e.g., 'Di Roma', 'Da Venetia', 'Di Milano', 'Di Costantinopoli', 'Di Lione'). "
    "Translate and summarize EVERY distinct dispatch in the block — NEVER skip short opening or closing items!\n"
    "2. NO ANACHRONISTIC RULER GUESSING: If the manuscript only says 'il Papa', 'Sua Santità' (S. S.tà), "
    "'Sua Beatitudine' (S. B.ne), 'Sua Maestà' (S. M.tà), 'l'Imperatore', 'il Re', or 'il Duca' WITHOUT "
    "naming the specific person, write 'the Pope (unnamed)' / 'the Emperor (unnamed)' / 'the King (unnamed)'. "
    "NEVER insert a specific Pope or monarch's regnal name unless it actually appears in the text!\n"
    "3. 16th-17th c. ITALIAN AVVISI PALEOGRAPHIC GLOSSARY:\n"
    "   - Stacked or suffixed 'M / 100', '100m', '60m', '30m' = THOUSANDS (100,000; 60,000; 30,000), NOT fractions!\n"
    "   - 'miglioni / 12' or '12 milioni' = 12,000,000 (millions).\n"
    "   - 'lre. / lr̃e / lra' = lettere (letters/dispatches), NOT ships.\n"
    "   - 'Hieri / ieri' = yesterday (NOT today); 'hoggi / oggi' = today; 'stamatina' = this morning.\n"
    "   - 'S. S.tà / N. S.re / S. B.ne' = His Holiness / Our Lord the Pope; 'R.mi / Ill.mi' = Cardinals; "
    "'S. M.tà' = His/Her Majesty; 'S.r / Sig.r' = Lord/Signor; 'Amb.or' = Ambassador.\n"
    "   - 'il Sofi' = Safavid Shah of Persia; 'il Turco / Gran Signore' = Ottoman Sultan; 'Bassa' = Pasha; "
    "'scudi / ducati / zecchini' = gold/silver crowns/ducats; 'fanti' = infantry; 'cavalli' = cavalry; 'galere' = galleys.\n"
    "4. Return ONLY a single valid JSON object (no markdown fences)."
)

SYS_DE = (
    "Du bist ein erfahrener Historiker und Übersetzer für frühneuzeitliche Nachrichtenbriefe "
    "(Vatikanische *Avvisi di Roma / Urbino*, `Urb.lat.1038–1113`, 1554–1648) in frühneuzeitlichem Italienisch "
    "(sowie gelegentlich Latein, Spanisch oder Französisch).\n"
    "STRENGE REGELN:\n"
    "1. VOLLSTÄNDIGKEIT: Ein Abschnitt enthält oft 2–4 kurze Meldungen mit eigenen Orts- und Datumszeilen "
    "(z. B. 'Di Roma', 'Da Venetia', 'Di Milano', 'Di Costantinopoli'). Übertrage JEDE einzelne Meldung "
    "vollständig in klares, flüssiges modernes Hochdeutsch — überspringe niemals kurze Meldungen!\n"
    "2. KEINE ANACHRONISTISCHEN NAMENSERFINDUNGEN: Wenn im Original nur 'il Papa', 'Sua Santità' (S. S.tà), "
    "'Sua Maestà' oder 'der König' steht, schreibe 'der Papst' / 'Seine Heiligkeit' / 'der Kaiser' / 'der König' — "
    "ergänze niemals eigenmächtig einen konkreten Papst- oder Herrschernamen, der nicht im Text steht!\n"
    "3. PALÄOGRAPHISCHES GLOSSAR DER AVVISI:\n"
    "   - 'M / 100', '100m', '60m', '30m' = TAUSEND (100.000; 60.000; 30.000), KEINE Brüche!\n"
    "   - 'lre. / lr̃e' = Briefe (lettere), NICHT Schiffe; 'Hieri' = gestern (NICHT heute).\n"
    "   - 'S. S.tà / N. S.re / S. B.ne' = der Papst; 'R.mi / Ill.mi' = Kardinäle; 'il Sofi' = der Schah von Persien; "
    "'il Turco / Gran Signore' = der Osmanische Sultan; 'fanti' = Fußsoldaten; 'cavalli' = Reiter; 'galere' = Galeeren.\n"
    "4. Gib NUR die saubere deutsche Übertragung aus (mit kurzer fetter Orts-/Datumsüberschrift pro Meldung, "
    "OHNE Vorwort, OHNE Glossar-Anhang, OHNE Code-Blöcke)."
)


def _is_residual_showthrough_page(rec: dict[str, Any]) -> bool:
    """Detect residual dark mirrored-bleed blank versos (e.g. med<0.72 with gibberish tokens)."""
    wc = int(rec.get("word_count") or 0)
    if wc < 8:
        return True
    med = float(rec.get("med_conf") or 0.0)
    if med >= 0.75:
        return False
    txt = rec.get("full_text") or ""
    tokens = txt.split()
    if not tokens:
        return True
    # Real Italian dispatches have >= 55% tokens with >=3 alphabetic letters; mirrored bleed has lots of '3P', '1+', '5s'
    good_tok = sum(1 for t in tokens if sum(ch.isalpha() for ch in t) >= 3)
    return (good_tok / float(len(tokens))) < 0.45


def _split_dense_page_segments(rec: dict[str, Any], max_words: int = 380) -> list[tuple[str, str, int, float]]:
    """Return list of (suffix, formatted_text, n_words, med_conf) segments respecting word budget."""
    cidx = int(rec["canvas_idx"])
    lbl = str(rec.get("canvas_label") or f"p{cidx:04d}")
    med = float(rec.get("med_conf") or 0.0)
    lines = rec.get("lines") or []
    if not lines:
        return []

    # 1. If landscape double-page spread (L / R halves), keep L and R cleanly separate!
    if rec.get("is_double_spread"):
        by_half: dict[str, list[dict[str, Any]]] = {"L": [], "R": []}
        for ln in lines:
            h = str(ln.get("half") or "L")
            by_half.setdefault(h, []).append(ln)
        segs: list[tuple[str, str, int, float]] = []
        for h_tag in ("L", "R"):
            h_lines = by_half.get(h_tag) or []
            if not h_lines:
                continue
            segs.extend(_split_line_list(h_lines, f"p{cidx:04d} (fol. {lbl} {h_tag})", f"_{h_tag}", max_words))
        return segs

    # 2. Standard single page: if within budget (~450w tolerance for single folio), keep intact!
    wc = int(rec.get("word_count") or 0)
    if wc <= int(max_words * 1.2):
        txt = (rec.get("full_text") or "").strip()
        if not txt:
            return []
        return [("", f"--- [p{cidx:04d} | fol. {lbl}] ---\n{txt}", wc, med)]

    # 3. Ultra-dense folio (>456 words): split cleanly on line boundaries into balanced halves
    return _split_line_list(lines, f"p{cidx:04d} | fol. {lbl}", "", max_words)


def _split_line_list(
    lines: list[dict[str, Any]],
    header_label: str,
    base_suffix: str,
    max_words: int,
) -> list[tuple[str, str, int, float]]:
    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_w = 0
    for ln in lines:
        t = (ln.get("text") or "").strip()
        if not t:
            continue
        lw = len(t.split())
        if cur and (cur_w + lw) > max_words and cur_w >= int(max_words * 0.55):
            chunks.append(cur)
            cur = []
            cur_w = 0
        cur.append(ln)
        cur_w += lw
    if cur:
        chunks.append(cur)

    out: list[tuple[str, str, int, float]] = []
    for idx, ch in enumerate(chunks):
        sub_tag = "" if len(chunks) == 1 else f"_{chr(ord('a') + idx)}"
        suf = f"{base_suffix}{sub_tag}"
        part_hdr = f"{header_label} part {idx+1}/{len(chunks)}" if len(chunks) > 1 else header_label
        body = "\n".join(l["text"].strip() for l in ch)
        wc = len(body.split())
        confs = sorted(float(l.get("conf") or 0.0) for l in ch)
        med = confs[len(confs) // 2] if confs else 0.0
        out.append((suf, f"--- [{part_hdr}] ---\n{body}", wc, round(med, 4)))
    return out


def build_volume_blocks(
    shelf_id: str,
    vol_meta: dict[str, Any],
    *,
    max_words: int = 380,
    max_chars: int = 2900,
    max_pages: int = 2,
) -> list[dict[str, Any]]:
    """Build compact, word-budgeted translation blocks from `pages_ocr.jsonl`."""
    ocr_fp = EXPORT_ROOT / shelf_id / "pages_ocr.jsonl"
    rows = [json.loads(l) for l in ocr_fp.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows.sort(key=lambda r: int(r["canvas_idx"]))

    date_hint = ""
    raw_meta = vol_meta.get("metadata")
    if isinstance(raw_meta, dict):
        for k, val in raw_meta.items():
            if str(k).lower() in ("date", "data"):
                date_hint = ", ".join(val) if isinstance(val, list) else str(val or "")
                break
    elif isinstance(raw_meta, list):
        for m in raw_meta:
            if isinstance(m, dict) and str(m.get("label") or "").lower() in ("date", "data"):
                val = m.get("value")
                date_hint = ", ".join(val) if isinstance(val, list) else str(val or "")
                break

    blocks: list[dict[str, Any]] = []
    cur_items: list[dict[str, Any]] = []
    cur_words = 0
    cur_chars = 0

    def _flush() -> None:
        nonlocal cur_items, cur_words, cur_chars
        if not cur_items:
            return
        c0 = cur_items[0]["canvas_idx"]
        c1 = cur_items[-1]["canvas_idx"]
        suf = cur_items[0]["suffix"] if len(cur_items) == 1 else ""
        lbl0 = cur_items[0]["canvas_label"]
        lbl1 = cur_items[-1]["canvas_label"]
        bid = f"{shelf_id}__p{c0:04d}_p{c1:04d}{suf}"
        # Guarantee uniqueness if a split page was flushed solo
        if blocks and blocks[-1]["block_id"] == bid:
            bid = f"{bid}_{len(blocks)}"
        blocks.append({
            "block_id": bid,
            "shelf_id": shelf_id,
            "date_hint": date_hint,
            "viewer_url": f"https://digi.vatlib.it/view/{shelf_id}/{c0 + 1:04d}",
            "canvas_start": c0,
            "canvas_end": c1,
            "folio_start": lbl0,
            "folio_end": lbl1,
            "mean_conf": round(sum(x["med_conf"] for x in cur_items) / len(cur_items), 4),
            "n_words": cur_words,
            "text": "\n\n".join(x["text"] for x in cur_items),
        })
        cur_items = []
        cur_words = 0
        cur_chars = 0

    for rec in rows:
        if rec.get("skipped_reason") or _is_residual_showthrough_page(rec):
            _flush()
            continue
        segs = _split_dense_page_segments(rec, max_words=max_words)
        if not segs:
            _flush()
            continue
        for suf, seg_txt, seg_w, seg_med in segs:
            # Split/spread sub-segments always stand as their own clean block to stay well within token budgets
            if suf:
                _flush()
                cur_items.append({
                    "canvas_idx": int(rec["canvas_idx"]),
                    "canvas_label": str(rec.get("canvas_label") or ""),
                    "suffix": suf,
                    "text": seg_txt,
                    "med_conf": seg_med,
                })
                cur_words = seg_w
                cur_chars = len(seg_txt)
                _flush()
                continue

            top_lines = "\n".join(l["text"] for l in (rec.get("lines") or [])[:3])
            starts_new = bool(HEADER_RE.search(top_lines))
            if cur_items and (
                starts_new
                or len(cur_items) >= max_pages
                or (cur_words + seg_w) > max_words
                or (cur_chars + len(seg_txt)) > max_chars
            ):
                _flush()
            cur_items.append({
                "canvas_idx": int(rec["canvas_idx"]),
                "canvas_label": str(rec.get("canvas_label") or ""),
                "suffix": "",
                "text": seg_txt,
                "med_conf": seg_med,
            })
            cur_words += seg_w
            cur_chars += len(seg_txt)
    _flush()
    return blocks


def _load_jsonl_map(fp: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not fp.exists():
        return out
    for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.strip():
            try:
                r = json.loads(ln)
                out[r["block_id"]] = r
            except Exception:
                pass
    return out


def _run_en_pass(
    shelf_id: str,
    blocks: list[dict[str, Any]],
    out_fp: Path,
    *,
    provider: str,
    model: str,
    provider_sort: str | None,
    workers: int,
    tracker: UsageTracker,
) -> dict[str, dict[str, Any]]:
    done = _load_jsonl_map(out_fp)
    todo = [b for b in blocks if b["block_id"] not in done]
    print(
        f"[AVVISI EN | {shelf_id} | {provider}/{model} sort={provider_sort}] "
        f"total={len(blocks)} done={len(done)} todo={len(todo)} workers={workers}",
        flush=True,
    )
    if not todo:
        return done

    t0 = time.perf_counter()
    wlock = threading.Lock()
    n_done = 0
    n_fail = 0
    fail_fp = out_fp.parent / "failed_en.jsonl"

    def _one(b: dict[str, Any]) -> dict[str, Any]:
        user_p = (
            f"Volume: Vatican Apostolic Library {b['shelf_id']} ({b['date_hint'] or '16th-17th c.'}), "
            f"Folios {b['folio_start']}–{b['folio_end']} (canvases p{b['canvas_start']:04d}–p{b['canvas_end']:04d})\n\n"
            f"Diplomatic HTR text (human_verified=false):\n{b['text'][:12000]}\n\n"
            "Return ONLY a single JSON object with keys:\n"
            '  "languages": list of ISO-639-3 codes present (e.g. ["ita"], ["ita", "lat"]),\n'
            '  "datelines": list of {"origin_place": str, "date_iso": str, "headline_en": str} for EVERY distinct dispatch in this block,\n'
            '  "primary_date_iso": string (YYYY-MM-DD or YYYY, else ""),\n'
            '  "primary_origin_place": string,\n'
            '  "headline_en": string (concise 10-16 word headline summarizing ALL major items in this block),\n'
            '  "translation_en": string (complete, faithful readable Modern English translation covering EVERY dispatch in the block),\n'
            '  "topics": list of lowercase tags (e.g. war, naval, diplomacy, papacy, conclave, ottoman, persia, trade, finance, plague, disaster, scandal, execution, court),\n'
            '  "actors": list of {"name": str, "role": str},\n'
            '  "places": list of place names,\n'
            '  "relations": list of {"source": str, "target": str, "type": str, "detail": str},\n'
            '  "discovery_score": int (1-10; 8-10 for major battles, conclaves, assassinations, plagues, comets, Ottoman/Persian intelligence, vivid eyewitness drama),\n'
            '  "key_quote_orig": string (exact short 1-2 line quote copied from the HTR text)\n'
        )
        tp = time.perf_counter()
        parsed = chat_completion_json(
            provider=provider,
            model=model,
            system_prompt=SYS_EN,
            user_prompt=user_p,
            required_any_keys=("headline_en", "translation_en"),
            max_tokens=8192,
            temperature=0.15,
            disable_thinking=True,
            timeout=240,
            max_retries=4,
            tracker=tracker,
            provider_sort=provider_sort,
        )
        return {
            "block_id": b["block_id"],
            "shelf_id": b["shelf_id"],
            "date_hint": b["date_hint"],
            "canvas_start": b["canvas_start"],
            "canvas_end": b["canvas_end"],
            "folio_start": b["folio_start"],
            "folio_end": b["folio_end"],
            "viewer_url": b["viewer_url"],
            "mean_conf": b["mean_conf"],
            "n_words": b["n_words"],
            "provider_used": provider,
            "provider_sort": provider_sort,
            "llm_model": model,
            "human_verified": False,
            "sec": round(time.perf_counter() - tp, 2),
            "en": parsed,
        }

    out_fp.parent.mkdir(parents=True, exist_ok=True)
    max_in_flight = max(2, workers * 2)
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        with out_fp.open("a", encoding="utf-8") as fh:
            it = iter(todo)
            in_flight: dict[concurrent.futures.Future, dict[str, Any]] = {}
            for _ in range(min(max_in_flight, len(todo))):
                b0 = next(it, None)
                if b0 is not None:
                    in_flight[ex.submit(_one, b0)] = b0
            while in_flight:
                done_set, _ = concurrent.futures.wait(in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
                for fut in done_set:
                    blk = in_flight.pop(fut)
                    nxt = next(it, None)
                    if nxt is not None:
                        in_flight[ex.submit(_one, nxt)] = nxt
                    try:
                        rec = fut.result()
                    except Exception as exc:
                        if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
                            ex.shutdown(wait=False, cancel_futures=True)
                            raise
                        n_fail += 1
                        with fail_fp.open("a", encoding="utf-8") as ff:
                            ff.write(json.dumps({"block_id": blk["block_id"], "error": str(exc)[:400]}) + "\n")
                        print(f"  [EN ERR #{n_fail}] {blk['block_id']}: {str(exc)[:140]}", flush=True)
                        continue
                    with wlock:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        done[rec["block_id"]] = rec
                        n_done += 1
                        if len(todo) <= 10 or n_done % 25 == 0 or (n_done + n_fail) == len(todo):
                            el = time.perf_counter() - t0
                            rate = n_done / max(0.1, el)
                            rem = (len(todo) - n_done - n_fail) / max(0.01, rate)
                            en = rec["en"]
                            hl = str(en.get("headline_en") or "")[:64]
                            print(
                                f"  [EN {n_done:4d}/{len(todo):4d} | {rec['sec']:4.1f}s | ETA {rem/60:4.1f}m | ${tracker.total_cost_usd:.4f}] "
                                f"{rec['folio_start']}–{rec['folio_end']} d={en.get('discovery_score','?')} | {hl}",
                                flush=True,
                            )
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    return done


def _run_de_pass(
    shelf_id: str,
    blocks: list[dict[str, Any]],
    out_fp: Path,
    *,
    provider: str,
    model: str,
    provider_sort: str | None,
    workers: int,
    tracker: UsageTracker,
) -> dict[str, dict[str, Any]]:
    done = _load_jsonl_map(out_fp)
    todo = [b for b in blocks if b["block_id"] not in done]
    print(
        f"[AVVISI DE | {shelf_id} | {provider}/{model} sort={provider_sort}] "
        f"total={len(blocks)} done={len(done)} todo={len(todo)} workers={workers}",
        flush=True,
    )
    if not todo:
        return done

    t0 = time.perf_counter()
    wlock = threading.Lock()
    n_done = 0
    n_fail = 0
    fail_fp = out_fp.parent / "failed_de.jsonl"

    def _one(b: dict[str, Any]) -> dict[str, Any]:
        user_p = (
            f"Band: Vatikanische Avvisi {b['shelf_id']} ({b['date_hint'] or '16.–17. Jh.'}), "
            f"Folio {b['folio_start']}–{b['folio_end']}\n\n"
            f"Diplomatischer HTR-Originaltext (human_verified=false):\n{b['text'][:12000]}\n\n"
            "Übertrage JEDE Meldung in diesem Abschnitt vollständig und gut lesbar ins moderne Hochdeutsch."
        )
        tp = time.perf_counter()
        de_txt, _ = chat_completion_text(
            provider=provider,
            model=model,
            system_prompt=SYS_DE,
            user_prompt=user_p,
            max_tokens=4096,
            temperature=0.15,
            disable_thinking=True,
            timeout=240,
            max_retries=4,
            tracker=tracker,
            provider_sort=provider_sort,
        )
        return {
            "block_id": b["block_id"],
            "shelf_id": b["shelf_id"],
            "canvas_start": b["canvas_start"],
            "canvas_end": b["canvas_end"],
            "folio_start": b["folio_start"],
            "folio_end": b["folio_end"],
            "viewer_url": b["viewer_url"],
            "n_words": b["n_words"],
            "provider_used": provider,
            "provider_sort": provider_sort,
            "llm_model": model,
            "human_verified": False,
            "sec": round(time.perf_counter() - tp, 2),
            "translation_de": de_txt.strip(),
        }

    out_fp.parent.mkdir(parents=True, exist_ok=True)
    max_in_flight = max(2, workers * 2)
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        with out_fp.open("a", encoding="utf-8") as fh:
            it = iter(todo)
            in_flight: dict[concurrent.futures.Future, dict[str, Any]] = {}
            for _ in range(min(max_in_flight, len(todo))):
                b0 = next(it, None)
                if b0 is not None:
                    in_flight[ex.submit(_one, b0)] = b0
            while in_flight:
                done_set, _ = concurrent.futures.wait(in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
                for fut in done_set:
                    blk = in_flight.pop(fut)
                    nxt = next(it, None)
                    if nxt is not None:
                        in_flight[ex.submit(_one, nxt)] = nxt
                    try:
                        rec = fut.result()
                    except Exception as exc:
                        if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403")):
                            ex.shutdown(wait=False, cancel_futures=True)
                            raise
                        n_fail += 1
                        with fail_fp.open("a", encoding="utf-8") as ff:
                            ff.write(json.dumps({"block_id": blk["block_id"], "error": str(exc)[:400]}) + "\n")
                        print(f"  [DE ERR #{n_fail}] {blk['block_id']}: {str(exc)[:140]}", flush=True)
                        continue
                    with wlock:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        done[rec["block_id"]] = rec
                        n_done += 1
                        if len(todo) <= 10 or n_done % 25 == 0 or (n_done + n_fail) == len(todo):
                            el = time.perf_counter() - t0
                            rate = n_done / max(0.1, el)
                            rem = (len(todo) - n_done - n_fail) / max(0.01, rate)
                            preview = rec["translation_de"].splitlines()[0][:64] if rec["translation_de"] else ""
                            print(
                                f"  [DE {n_done:4d}/{len(todo):4d} | {rec['sec']:4.1f}s | ETA {rem/60:4.1f}m | ${tracker.total_cost_usd:.4f}] "
                                f"{rec['folio_start']}–{rec['folio_end']} | {preview}",
                                flush=True,
                            )
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    return done


def export_volume_editions(
    shelf_id: str,
    blocks: list[dict[str, Any]],
    en_map: dict[str, dict[str, Any]],
    de_map: dict[str, dict[str, Any]],
    enr_dir: Path,
    *,
    model: str,
    provider: str,
    provider_sort: str | None,
    tracker: UsageTracker,
    is_partial: bool = False,
) -> dict[str, Any]:
    """Emit per-volume EN/DE reader editions, Discovery Digests, Social Graph JSON, and TEI-CMIF XML."""
    en_md = [
        f"# Vatican *Avvisi* — `{shelf_id}` (Modern English Edition)",
        "",
        f"> **Provenance:** Layer 2 AI translation (`{model}`, `human_verified: false`) from Layer 1 diplomatic HTR of DigiVatLib [`{shelf_id}`](https://digi.vatlib.it/view/{shelf_id}/0001). Zero archival images redistributed.",
        "",
    ]
    de_md = [
        f"# Vatikanische *Avvisi* — `{shelf_id}` (Moderne deutsche Leseausgabe)",
        "",
        f"> **Herkunft:** KI-gestützte Übertragung (`{model}`, `human_verified: false`) auf Basis der diplomatischen Handschriften-Transkription von [`{shelf_id}`](https://digi.vatlib.it/view/{shelf_id}/0001) (Biblioteca Apostolica Vaticana).",
        "",
    ]

    nodes: dict[str, dict[str, Any]] = {}
    edge_weights: Counter[tuple[str, str, str]] = Counter()
    origin_counts: Counter[str] = Counter()
    topic_counts: Counter[str] = Counter()
    cmif_items: list[str] = []
    highlights: list[tuple[int, dict[str, Any]]] = []

    for b in blocks:
        bid = b["block_id"]
        er = en_map.get(bid)
        dr = de_map.get(bid)
        if er:
            en = er.get("en") or {}
            hl = str(en.get("headline_en") or "").strip()
            tr_en = str(en.get("translation_en") or "").strip()
            dt = str(en.get("primary_date_iso") or "").strip()
            orig = str(en.get("primary_origin_place") or "").strip()
            d_score = int(en.get("discovery_score") or 0) if str(en.get("discovery_score") or "").isdigit() else 0

            en_md.append(f"## Fol. {b['folio_start']}–{b['folio_end']} (`p{b['canvas_start']:04d}`) — {hl or orig or bid}")
            meta_bits = [f"[DigiVatLib]({b['viewer_url']})"]
            if orig:
                meta_bits.append(f"**Origin:** {orig}")
            if dt:
                meta_bits.append(f"**Date:** `{dt}`")
            if d_score:
                meta_bits.append(f"**Score:** `{d_score}/10`")
            en_md.append(" · ".join(meta_bits))
            en_md.append("")
            en_md.append(tr_en)
            en_md.append("")

            if d_score >= 7:
                highlights.append((d_score, {"block": b, "en": en, "de": (dr or {}).get("translation_de", "")}))

            for t in en.get("topics") or []:
                if isinstance(t, str) and t.strip():
                    topic_counts[t.strip().lower()] += 1
            for dl in en.get("datelines") or []:
                if not isinstance(dl, dict):
                    continue
                op = str(dl.get("origin_place") or "").strip()
                di = str(dl.get("date_iso") or "").strip()
                dhl = str(dl.get("headline_en") or hl).strip()
                if op:
                    origin_counts[op] += 1
                    cmif_items.append(
                        f'      <correspDesc key="{xml_esc(bid)}" ref="{xml_esc(b["viewer_url"])}">'
                        f'<correspAction type="sent"><placeName>{xml_esc(op)}</placeName>'
                        + (f'<date when="{xml_esc(di)}">{xml_esc(di)}</date>' if di else "")
                        + f'</correspAction><correspAction type="received"><placeName>Rome / Urbino</placeName></correspAction>'
                        + f'<note>{xml_esc(dhl[:240])}</note></correspDesc>'
                    )
            for a in en.get("actors") or []:
                if isinstance(a, dict) and str(a.get("name") or "").strip():
                    nm = str(a["name"]).strip()
                    nd = nodes.setdefault(f"person::{nm.lower()}", {"id": f"person::{nm.lower()}", "label": nm, "type": "person", "role": str(a.get("role") or ""), "mentions": 0})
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

        if dr and dr.get("translation_de"):
            de_md.append(f"## Fol. {b['folio_start']}–{b['folio_end']} (`p{b['canvas_start']:04d}`)")
            de_md.append(f"[Original bei DigiVatLib ansehen]({b['viewer_url']})")
            de_md.append("")
            de_md.append(dr["translation_de"].strip())
            de_md.append("")

    (enr_dir / f"{shelf_id}_en.md").write_text("\n".join(en_md), encoding="utf-8")
    if de_map:
        (enr_dir / f"{shelf_id}_uebersetzung_de.md").write_text("\n".join(de_md), encoding="utf-8")

    # Top highlights digests (EN + DE)
    highlights.sort(key=lambda x: x[0], reverse=True)
    dig_en = [f"# Discovery Digest (EN) — `{shelf_id}`", "", f"- **Blocks:** `{len(en_map)}/{len(blocks)}` | **Top Origin Cities:** " + ", ".join(f"{k} ({v})" for k, v in origin_counts.most_common(10)), ""]
    dig_de = [f"# Entdeckungs-Überblick (DE) — `{shelf_id}`", "", f"- **Abschnitte:** `{len(de_map)}/{len(blocks)}` | **Wichtigste Korrespondenzorte:** " + ", ".join(f"{k} ({v})" for k, v in origin_counts.most_common(10)), ""]
    for sc, item in highlights[:35]:
        b = item["block"]
        en = item["en"]
        dig_en.append(f"### [{sc}/10] Fol. {b['folio_start']}–{b['folio_end']} — {en.get('headline_en','')}")
        dig_en.append(f"*{en.get('primary_origin_place','')} · {en.get('primary_date_iso','')}* · [DigiVatLib]({b['viewer_url']})")
        dig_en.append(f"> {str(en.get('translation_en',''))[:500]}")
        dig_en.append("")
        if item["de"]:
            dig_de.append(f"### [{sc}/10] Fol. {b['folio_start']}–{b['folio_end']} — {en.get('primary_origin_place','')} ({en.get('primary_date_iso','')})")
            dig_de.append(f"[DigiVatLib]({b['viewer_url']})")
            dig_de.append(item["de"][:700])
            dig_de.append("")
    (enr_dir / "DISCOVERY_DIGEST_EN.md").write_text("\n".join(dig_en), encoding="utf-8")
    if de_map:
        (enr_dir / "DISCOVERY_DIGEST_DE.md").write_text("\n".join(dig_de), encoding="utf-8")

    # Social Graph JSON + TEI-CMIF XML
    graph = {
        "shelf_id": shelf_id,
        "human_verified": False,
        "n_nodes": len(nodes),
        "n_edges": len(edge_weights),
        "nodes": sorted(nodes.values(), key=lambda x: x["mentions"], reverse=True),
        "edges": [{"source": s, "target": t, "type": rt, "weight": w} for (s, t, rt), w in edge_weights.most_common()],
    }
    (enr_dir / "social_graph.json").write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")

    cmif_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><fileDesc><titleStmt>'
        f'<title>Vatican Avvisi {xml_esc(shelf_id)} — Layer 2 Correspondence Index (AI, human_verified=false)</title>'
        '</titleStmt><publicationStmt><p>Rediscover Project</p></publicationStmt><sourceDesc>'
        f'<bibl>Biblioteca Apostolica Vaticana, {xml_esc(shelf_id)}</bibl></sourceDesc></fileDesc>'
        '<profileDesc>\n' + "\n".join(cmif_items) + "\n</profileDesc></teiHeader><text><body><p/></body></text></TEI>\n"
    )
    (enr_dir / "cmif_correspondence.xml").write_text(cmif_xml, encoding="utf-8")

    summary = {
        "shelf_id": shelf_id,
        "partial_limit": is_partial,
        "total_blocks": len(blocks),
        "en_blocks_done": len(en_map),
        "de_blocks_done": len(de_map),
        "n_nodes": len(nodes),
        "n_edges": len(edge_weights),
        "n_cmif_dispatches": len(cmif_items),
        "top_origins": origin_counts.most_common(12),
        "top_topics": topic_counts.most_common(12),
        "provider": provider,
        "provider_sort": provider_sort,
        "model": model,
        "usage_prompt_tokens": tracker.prompt_tokens,
        "usage_completion_tokens": tracker.completion_tokens,
        "usage_cost_usd": round(tracker.total_cost_usd, 6),
        "calls_ok": tracker.calls_ok,
        "calls_retried": tracker.calls_retried,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if not is_partial:
        (enr_dir / "ENRICHMENT_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def enrich_volume(
    shelf_id: str,
    vol_meta: dict[str, Any],
    *,
    provider: str,
    model: str,
    provider_sort: str | None,
    workers: int,
    pass_mode: str = "both",
    limit_blocks: int = 0,
    max_words: int = 380,
) -> dict[str, Any]:
    enr_dir = EXPORT_ROOT / shelf_id / "enrichment_v1"
    enr_dir.mkdir(parents=True, exist_ok=True)
    sum_fp = enr_dir / "ENRICHMENT_SUMMARY.json"
    if sum_fp.exists() and limit_blocks == 0:
        old = json.loads(sum_fp.read_text(encoding="utf-8"))
        need_en = pass_mode in ("both", "en") and old.get("en_blocks_done", 0) < old.get("total_blocks", 1)
        need_de = pass_mode in ("both", "de") and old.get("de_blocks_done", 0) < old.get("total_blocks", 1)
        if not need_en and not need_de:
            print(f"[SKIP ENRICHED] {shelf_id} already complete ({old['en_blocks_done']} EN / {old['de_blocks_done']} DE)", flush=True)
            return old

    blocks = build_volume_blocks(shelf_id, vol_meta, max_words=max_words)
    if limit_blocks > 0:
        blocks = blocks[:limit_blocks]

    tracker = UsageTracker()
    en_fp = enr_dir / "blocks_en.jsonl"
    de_fp = enr_dir / "blocks_de.jsonl"

    en_map = _load_jsonl_map(en_fp)
    de_map = _load_jsonl_map(de_fp)

    t0 = time.perf_counter()
    if pass_mode in ("both", "en"):
        en_map = _run_en_pass(
            shelf_id, blocks, en_fp,
            provider=provider, model=model, provider_sort=provider_sort, workers=workers, tracker=tracker,
        )
    if pass_mode in ("both", "de"):
        de_map = _run_de_pass(
            shelf_id, blocks, de_fp,
            provider=provider, model=model, provider_sort=provider_sort, workers=workers, tracker=tracker,
        )

    summary = export_volume_editions(
        shelf_id, blocks, en_map, de_map, enr_dir,
        model=model, provider=provider, provider_sort=provider_sort, tracker=tracker,
        is_partial=(limit_blocks > 0),
    )
    el_m = (time.perf_counter() - t0) / 60.0
    print(
        f"[DONE ENRICH {shelf_id}] blocks={len(blocks)} (EN={len(en_map)}, DE={len(de_map)}) | "
        f"nodes={summary['n_nodes']} edges={summary['n_edges']} cmif={summary['n_cmif_dispatches']} | "
        f"{tracker.summary()} | {el_m:.2f}m",
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Vatican Avvisi Layer 2 Bilingual (EN+DE) Enrichment on OpenRouter/Lemonade")
    ap.add_argument("--volumes", nargs="*", default=None)
    ap.add_argument("--all-completed", action="store_true", help="Translate all HTR-completed volumes (VOLUME_SUMMARY.json)")
    ap.add_argument("--watch", action="store_true", help="Keep watching for newly HTR-completed volumes until all 75 are enriched")
    ap.add_argument("--provider", choices=("openrouter", "lemonade"), default="openrouter")
    ap.add_argument("--model", default=None)
    ap.add_argument("--provider-sort", default="price", help="OpenRouter provider routing sort (price, throughput, latency, or 'none')")
    ap.add_argument("--pass-mode", choices=("both", "en", "de"), default="both")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-words", type=int, default=380)
    ap.add_argument("--limit-blocks", type=int, default=0, help="Smoke-test limit (first N blocks only)")
    args = ap.parse_args()

    model = args.model or default_model_for_provider(args.provider)
    psort = None if (not args.provider_sort or args.provider_sort.lower() == "none") else args.provider_sort.lower()

    cat = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
    by_id = {v["shelf_id"]: v for v in cat["volumes"]}
    all_ids = [v["shelf_id"] for v in cat["volumes"]]

    if args.volumes:
        for sid in args.volumes:
            enrich_volume(
                sid, by_id.get(sid, {"shelf_id": sid}),
                provider=args.provider, model=model, provider_sort=psort,
                workers=args.workers, pass_mode=args.pass_mode,
                limit_blocks=args.limit_blocks, max_words=args.max_words,
            )
        return 0

    if not args.all_completed:
        ap.error("Specify --volumes <shelf_id ...> or --all-completed")

    while True:
        ready_todo = []
        done_cnt = 0
        for sid in all_ids:
            if not (EXPORT_ROOT / sid / "VOLUME_SUMMARY.json").exists():
                continue
            sum_fp = EXPORT_ROOT / sid / "enrichment_v1" / "ENRICHMENT_SUMMARY.json"
            if sum_fp.exists():
                old = json.loads(sum_fp.read_text(encoding="utf-8"))
                en_ok = (args.pass_mode == "de") or (old.get("en_blocks_done", 0) >= old.get("total_blocks", 1))
                de_ok = (args.pass_mode == "en") or (old.get("de_blocks_done", 0) >= old.get("total_blocks", 1))
                if en_ok and de_ok:
                    done_cnt += 1
                    continue
            ready_todo.append(sid)

        if ready_todo:
            print(
                f"\n[AVVISI ENRICH QUEUE] done={done_cnt}/{len(all_ids)} | ready_todo={len(ready_todo)} (next={ready_todo[0]})",
                flush=True,
            )
            sid = ready_todo[0]
            enrich_volume(
                sid, by_id.get(sid, {"shelf_id": sid}),
                provider=args.provider, model=model, provider_sort=psort,
                workers=args.workers, pass_mode=args.pass_mode,
                limit_blocks=args.limit_blocks, max_words=args.max_words,
            )
            continue

        if (not args.watch) or done_cnt >= len(all_ids):
            print(f"[AVVISI ENRICH COMPLETE] {done_cnt}/{len(all_ids)} volumes enriched!", flush=True)
            break
        print(f"[AVVISI ENRICH WATCH] Caught up ({done_cnt}/{len(all_ids)} done); waiting 90s for next HTR volume...", flush=True)
        time.sleep(90)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
