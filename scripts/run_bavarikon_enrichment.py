#!/usr/bin/env python3
"""Two-Pass Bilingual (EN + DE) Local LLM Enrichment, Digests & Village Social Graph for bavarikon Rural Courts.

Follows Rediscover's E2E Archival Transcription Playbook (Phase 5):
  - Pass 1 (EN): Structured JSON extraction + plain-English translation + actors/places/relations/drama_score
  - Pass 2 (DE): Dedicated readable Modern Standard German translation pass (*_uebersetzung_de.md + DISCOVERY_DIGEST_DE.md)
  - Exports: DISCOVERY_DIGEST_EN.md, DISCOVERY_DIGEST_DE.md, per-book *_uebersetzung_de.md & *_translation_en.md,
             cases.jsonl, social_graph.json, social_graph.graphml, and PDM 1.0 highlight scan crops.
  - Strictly solo Gemma-4-12B-it-MTP-GGUF on local Lemonade with enable_thinking=False & zero-truncation chunking.
  - All outputs explicitly attributed (model + human_verified=false).

Usage:
  .venv/Scripts/python.exe scripts/run_bavarikon_enrichment.py --books 4,1,2,3
  .venv/Scripts/python.exe scripts/run_bavarikon_enrichment.py --books 4,1,2,3 --export-only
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

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rediscover.core.llm_provider import (
    UsageTracker,
    chat_completion_json,
    chat_completion_text,
    default_model_for_provider,
)

OUT_ROOT = ROOT / "data/exports/bavarikon_rural_courts"
SCAN_ROOT = ROOT / "data/scans/bavarikon_rural_courts"
ENR_DIR = OUT_ROOT / "enrichment"
HL_DIR = ENR_DIR / "highlights"

LLM_PROVIDER = "openrouter"
MODEL_NAME = "google/gemma-4-31b-it"
PROVIDER_SORT: str | None = "price"
USAGE_TRACKER = UsageTracker()

BOOK_META: dict[int, dict[str, Any]] = {
    4: {
        "slug": "04_thum_vs_froehlich_1620",
        "short_en": "Christoph Thum vs. Hans Fröhlich (1620 Glazier Slander Lawsuit)",
        "short_de": "Streitsache Christoph Thum gegen Hans Fröhlich wegen Beleidigung (1620)",
        "de_filename": "04_Thum_gegen_Froehlich_1620_uebersetzung_de.md",
        "en_filename": "04_Thum_vs_Froehlich_1620_translation_en.md",
        "years": "1620",
        "place": "Haag / Wasserburg am Inn",
        "image_license": "PDM 1.0",
        "object_id": "bav:AWA-AKT-00000BAV80037129",
    },
    1: {
        "slug": "01_wasserburg_wendelbuecher_1598_1612",
        "short_en": "Wasserburg Town Court Fine Ledgers — Wendelbücher (1598–1612)",
        "short_de": "Wendelbücher des Stadtgerichts Wasserburg am Inn (1598–1612)",
        "de_filename": "01_Wasserburg_Wendelbuecher_1598_1612_uebersetzung_de.md",
        "en_filename": "01_Wasserburg_Wendelbuecher_1598_1612_translation_en.md",
        "years": "1598–1612",
        "place": "Wasserburg am Inn",
        "image_license": "PDM 1.0",
        "object_id": "bav:AWA-AKT-00000BAV80039005",
    },
    2: {
        "slug": "02_brandstetten_verhoer_1762_1799",
        "short_en": "Hofmark Brandstetten Manor-Court Interrogations & Deeds (1762–1799)",
        "short_de": "Brief- und Verhörprotokoll der Hofmark Brandstetten (1762–1799)",
        "de_filename": "02_Brandstetten_Verhoerprotokoll_1762_1799_uebersetzung_de.md",
        "en_filename": "02_Brandstetten_Verhoerprotokoll_1762_1799_translation_en.md",
        "years": "1762–1799",
        "place": "Hofmark Brandstetten (bei Edling / Wasserburg)",
        "image_license": "PDM 1.0",
        "object_id": "bav:AWA-AKT-00000BAV80039019",
    },
    3: {
        "slug": "03_wasserburg_ratsprotokoll_1620",
        "short_en": "Wasserburg Town Council Minutes — Ratsprotokoll (1620)",
        "short_de": "Ratsprotokoll der Stadt Wasserburg am Inn (1620)",
        "de_filename": "03_Wasserburg_Ratsprotokoll_1620_uebersetzung_de.md",
        "en_filename": "03_Wasserburg_Ratsprotokoll_1620_translation_en.md",
        "years": "1620",
        "place": "Wasserburg am Inn",
        "image_license": "PDM 1.0",
        "object_id": "bav:AWA-AKT-00000BAV80038194",
    },
    5: {
        "slug": "05_bauernaufstand_1705_1706",
        "short_en": "Bavarian Peasant Revolt Acts & Interrogations — Parts 2 & 3 (1705–1719, 1914–15 ed.)",
        "short_de": "Akten zum bairischen Bauernaufstand 1705/06 — Teile 2 & 3: Akten 1706–1719 & Verhörprotokolle",
        "de_filename": "05_Bauernaufstand_Teile2_3_1705_1719_uebersetzung_de.md",
        "en_filename": "05_Bauernaufstand_Parts2_3_1705_1719_translation_en.md",
        "years": "1705–1719",
        "place": "Oberbayern / München / Braunau",
        "image_license": "CC-BY-NC-SA-4.0",
        "object_id": "bav:BSB-MDZ-00000BSB00125710",
    },
    6: {
        "slug": "06_bauernaufstand_teil1_1705",
        "short_en": "Bavarian Peasant Revolt Acts — Part 1: Year 1705 (1912 ed.)",
        "short_de": "Akten zum bairischen Bauernaufstand 1705/06 — Teil 1: Akten des Jahres 1705",
        "de_filename": "06_Bauernaufstand_Teil1_1705_uebersetzung_de.md",
        "en_filename": "06_Bauernaufstand_Part1_1705_translation_en.md",
        "years": "1705",
        "place": "Oberbayern / München / Braunau",
        "image_license": "CC-BY-NC-SA-4.0",
        "object_id": "bav:BSB-MDZ-00000BSB00125711",
    },
}


def _call_llm(system_prompt: str, user_prompt: str, max_tokens: int = 4096, temperature: float = 0.15) -> str:
    txt, _ = chat_completion_text(
        provider=LLM_PROVIDER,
        model=MODEL_NAME,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        disable_thinking=True,
        timeout=240,
        max_retries=5,
        tracker=USAGE_TRACKER,
        provider_sort=PROVIDER_SORT if LLM_PROVIDER == "openrouter" else None,
    )
    return txt


def _call_llm_json(
    system_prompt: str,
    user_prompt: str,
    *,
    required_any_keys: tuple[str, ...] = ("headline_en", "summary_en", "translation_en"),
    max_tokens: int = 6144,
    temperature: float = 0.15,
) -> dict[str, Any]:
    return chat_completion_json(
        provider=LLM_PROVIDER,
        model=MODEL_NAME,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        required_any_keys=required_any_keys,
        max_tokens=max_tokens,
        temperature=temperature,
        disable_thinking=True,
        timeout=240,
        max_retries=4,
        tracker=USAGE_TRACKER,
        provider_sort=PROVIDER_SORT if LLM_PROVIDER == "openrouter" else None,
    )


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


def _build_blocks(book_num: int, max_pages: int = 2, max_chars: int = 4200) -> list[dict[str, Any]]:
    bm = BOOK_META[book_num]
    slug = bm["slug"]
    ocr_fp = OUT_ROOT / slug / "pages_ocr.jsonl"
    rows = [json.loads(ln) for ln in ocr_fp.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    rows.sort(key=lambda r: int(r["page_index"]))

    blocks: list[dict[str, Any]] = []
    cur_pages: list[dict[str, Any]] = []
    cur_chars = 0

    def _flush() -> None:
        nonlocal cur_pages, cur_chars
        if not cur_pages:
            return
        p_start = int(cur_pages[0]["page_num"])
        p_end = int(cur_pages[-1]["page_num"])
        combined = "\n\n".join(
            f"--- [Page {p['page_num']}] ---\n{p.get('text', '').strip()}"
            for p in cur_pages
        )
        blocks.append({
            "block_id": f"{slug}__p{p_start:04d}_p{p_end:04d}",
            "book_num": book_num,
            "slug": slug,
            "page_start": p_start,
            "page_end": p_end,
            "page_nums": [int(p["page_num"]) for p in cur_pages],
            "bavarikon_url": cur_pages[0].get("bavarikon_url", ""),
            "local_paths": [p.get("local_path", "") for p in cur_pages],
            "mean_conf": round(sum(float(p.get("confidence") or 0.0) for p in cur_pages) / len(cur_pages), 4),
            "n_words": sum(int(p.get("n_words") or 0) for p in cur_pages),
            "text": combined,
        })
        cur_pages = []
        cur_chars = 0

    for p in rows:
        txt = (p.get("text") or "").strip()
        if p.get("is_blank") or int(p.get("n_words") or 0) < 6 or not txt:
            continue
        if cur_pages and (len(cur_pages) >= max_pages or (cur_chars + len(txt)) > max_chars):
            _flush()
        cur_pages.append(p)
        cur_chars += len(txt)
    _flush()
    return blocks


SYS_EN = (
    "You are an expert historian of Early Modern Bavaria and Austria (16th-18th century). "
    "You read noisy diplomatic HTR transcriptions of Early New High German court ledgers, council minutes, "
    "slander lawsuits, and rural manor-court hearings. "
    "Key archival glossary: wandlt = fined/penalized; Fragner = grocer/provisions dealer; "
    "fl. = florins/Gulden; ßd. = shillings pence; kr. = kreuzer; d. = pfennigs; "
    "Goschen geben = slap/punch in the mouth; zu ring / zu gering = underweight; "
    "Lehrbrief = guild apprenticeship certificate; Bschaidt = court decree/ruling; Hofmark = manorial estate. "
    "Never invent facts, ruler names, or people absent from the text; clearly note OCR uncertainty where unreadable. "
    "Return ONLY valid JSON (no markdown fences)."
)

SYS_DE = (
    "Du bist ein erfahrener Historiker und Übersetzer für frühneuhochdeutsche Gerichts-, Rats- und "
    "Hofmarksprotokolle aus Bayern und Österreich (16.–18. Jahrhundert). "
    "Wichtiges Glossar: wandlt = mit Geldbuße/Wandel belegt; Fragner = Krämer/Lebensmittelhändler; "
    "fl. = Gulden; ßd. = Schilling Pfennig; kr. = Kreuzer; d. = Pfennig; "
    "Goschen geben = Ohrfeige/Schlag ins Gesicht; zu ring / zu gering = zu leicht/untergewichtig; "
    "Bschaidt = Bescheid/Gerichtsbeschluss; Lehrbrief = Gesellen-/Lehrbrief. "
    "Übertrage die vorliegenden diplomatischen HTR-Transkriptionen vollständig in klares, gut lesbares, flüssiges "
    "modernes Hochdeutsch, das den historischen Charme, alle Personennamen, Ortsnamen, Berufe und Geldbeträge bewahrt. "
    "Erfinde niemals Details; markiere unleserliche Stellen knapp mit [unleserlich]. "
    "Gib NUR die saubere deutsche Übertragung aus (mit kurzer fetter Überschrift je Fall/Eintrag, "
    "OHNE Vorwort, OHNE Glossar-Anhang, OHNE Meta-Kommentar oder Code-Blöcke)."
)

SYS_EN_REVOLT = (
    "You are an expert historian of the 1705/06 Bavarian Peasant Revolt (Bairischer Bauernaufstand / "
    "Oberländer Aufstand / Sendlinger Mordweihnacht / Battle of Aidenbach / Braunau Parliament) during the "
    "War of the Spanish Succession and Habsburg imperial occupation of Electorate Bavaria. "
    "You read diplomatic OCR of Riezler & Wallmenich's scholarly 1912–1915 edition of primary archival acts, "
    "rebel manifestos, military dispatches, interrogation transcripts, and Habsburg administrative decrees. "
    "Key glossary: Landesdefension = territorial defense / peasant militia; Kontribution = war levy/occupation tax; "
    "Rekrutierung = forced conscription; Kaiserliche Administration = Imperial Habsburg Administration in Munich; "
    "Kurbayern / Churbayern = Electorate of Bavaria; fl. = florins/Gulden; kr. = kreuzer; Verhör = interrogation. "
    "Cover ALL documents, dispatches, interrogations, and editorial notes on these pages without skipping or inventing facts. "
    "Return ONLY valid JSON (no markdown fences)."
)

SYS_DE_REVOLT = (
    "Du bist ein erfahrener Historiker und Übersetzer für den Bairischen Bauernaufstand 1705/06 "
    "(Oberländer Aufstand, Braunauer Parlament, Sendlinger Mordweihnacht, Schlacht bei Aidenbach, "
    "kaiserliche Besatzung Kurbayerns im Spanischen Erbfolgekrieg). "
    "Übertrage die diplomatische OCR-Transkription der Aktenedition (Riezler & Wallmenich, 1912–1915) "
    "vollständig, präzise und sehr gut lesbar in flüssiges modernes Hochdeutsch — einschließlich aller "
    "Aktenstücke, Briefe, Verhörprotokolle, Personennamen, Ortsnamen, Daten, militärischen Ränge und Geldbeträge. "
    "Bei bereits relativ modernem Herausgebertext (1912–1915) glätte vorsichtig Rechtschreibung, OCR-Rauschen und "
    "Kanzleisprache zu klarer heutiger Sprache, ohne Fakten auszulassen oder zu erfinden. "
    "Gib NUR die saubere deutsche Übertragung aus (mit kurzer fetter Überschrift je Aktenstück/Abschnitt, "
    "OHNE Vorwort, OHNE Meta-Kommentar oder Code-Blöcke)."
)

TAGS_RURAL = (
    "[brawl, slander, cheating_weights, tavern, livestock_pig, farm_handover, debt, inheritance, "
    "guild, council_order, marriage, curfew, theft, war_rumor, fine_summary, administration]"
)
TAGS_REVOLT = (
    "[uprising, military_action, diplomacy, interrogation, occupation_tax, conscription, "
    "proclamation, siege, atrocities, amnesty_trial, braunau_parliament, sendling, aidenbach, "
    "administration, correspondence, editorial_note]"
)


def _run_pass_en(blocks: list[dict[str, Any]], out_fp: Path, workers: int = 4) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if out_fp.exists():
        for ln in out_fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                try:
                    rec = json.loads(ln)
                    if isinstance(rec.get("en"), dict) and not rec["en"].get("parse_error"):
                        done[rec["block_id"]] = rec
                except Exception:
                    pass

    todo = [b for b in blocks if b["block_id"] not in done]
    print(f"[PASS 1 EN] Total={len(blocks)} | Done={len(done)} | Todo={len(todo)} | workers={workers} | model={MODEL_NAME} | sort={PROVIDER_SORT}", flush=True)
    if not todo:
        return done
    t0 = time.perf_counter()
    wlock = threading.Lock()
    n_done = 0

    def _one_en(b: dict[str, Any]) -> dict[str, Any]:
        bm = BOOK_META[b["book_num"]]
        is_revolt = b["book_num"] in (5, 6)
        sys_p = SYS_EN_REVOLT if is_revolt else SYS_EN
        tag_list = TAGS_REVOLT if is_revolt else TAGS_RURAL
        drama_hint = (
            "8-10 for dramatic uprising battles, Sendling/Aidenbach eyewitness accounts, rebel interrogations, manifestos, executions; 1-3 for title pages, indices, or routine headers"
            if is_revolt
            else "8-10 for vivid brawls, slander, cheating merchants, quirky village drama; 1-3 for routine headers/totals"
        )
        user_prompt = (
            f"Book: {bm['short_en']} ({bm['place']}, {bm['years']})\n"
            f"Pages: {b['page_start']}–{b['page_end']}\n\n"
            f"Diplomatic HTR/OCR text (human_verified=false):\n{b['text'][:12000]}\n\n"
            "Return ONLY a single JSON object with keys:\n"
            '  "date_str": string (year or exact date if mentioned, else ""),\n'
            '  "headline_en": string (vivid 8-14 word English headline of the main case/document/event),\n'
            '  "summary_en": string (2-4 sentence plain-English summary covering ALL cases/documents on these pages),\n'
            '  "translation_en": string (complete, faithful, readable Modern English rendering of ALL entries/documents on these pages),\n'
            f'  "tags": list of short lowercase tags from {tag_list},\n'
            '  "fines_amounts": list of strings (monetary amounts, taxes, troop counts, or goods mentioned),\n'
            '  "actors": list of {"name": str, "role": str, "occupation": str, "place": str},\n'
            '  "places": list of place/tavern/village/town names,\n'
            '  "relations": list of {"source": str, "target": str, "type": str, "detail": str},\n'
            f'  "drama_score": int (1-10; {drama_hint}),\n'
            '  "highlight_quote_orig": string (exact short 1-2 line quote copied from the diplomatic text above)\n'
        )
        tp = time.perf_counter()
        parsed = _call_llm_json(sys_p, user_prompt, max_tokens=6144, temperature=0.15)
        return {
            "block_id": b["block_id"],
            "book_num": b["book_num"],
            "slug": b["slug"],
            "page_start": b["page_start"],
            "page_end": b["page_end"],
            "bavarikon_url": b["bavarikon_url"],
            "local_paths": b["local_paths"],
            "mean_conf": b["mean_conf"],
            "n_words": b["n_words"],
            "llm_provider": LLM_PROVIDER,
            "llm_model": MODEL_NAME,
            "human_verified": False,
            "sec": round(time.perf_counter() - tp, 2),
            "en": parsed,
        }

    with out_fp.open("a", encoding="utf-8") as fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(_one_en, b) for b in todo]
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
                        parsed = rec["en"]
                        hl = str(parsed.get("headline_en") or "(parse_err)")[:64]
                        ds = parsed.get("drama_score", "?")
                        print(f"  [EN {n_done}/{len(todo)} | {1.0/max(0.01,rate):.1f}s/blk | {rate*3600:.0f} blk/hr | ETA {rem/60:.1f}m] {rec['block_id']} d={ds} | {hl}", flush=True)
    return done


def _run_pass_de(blocks: list[dict[str, Any]], out_fp: Path, workers: int = 4, reverse: bool = False) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if out_fp.exists():
        for ln in out_fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                try:
                    rec = json.loads(ln)
                    if str(rec.get("translation_de") or "").strip():
                        done[rec["block_id"]] = rec
                except Exception:
                    pass

    todo = [b for b in blocks if b["block_id"] not in done]
    if reverse:
        todo.reverse()
    print(f"[PASS 2 DE] Total={len(blocks)} | Done={len(done)} | Todo={len(todo)} | workers={workers} | reverse={reverse} | model={MODEL_NAME}", flush=True)
    if not todo:
        return done
    t0 = time.perf_counter()
    wlock = threading.Lock()
    n_done = 0

    def _one_de(b: dict[str, Any]) -> dict[str, Any]:
        bm = BOOK_META[b["book_num"]]
        is_revolt = b["book_num"] in (5, 6)
        sys_p = SYS_DE_REVOLT if is_revolt else SYS_DE
        user_prompt = (
            f"Quelle: {bm['short_de']} ({bm['place']}, {bm['years']})\n"
            f"Seiten {b['page_start']}–{b['page_end']} (diplomatische HTR/OCR-Transkription, ungeprüft):\n\n"
            f"{b['text'][:12000]}\n\n"
            "Übertrage den gesamten Inhalt dieser Seiten klar, verständlich und vollständig in modernes Hochdeutsch "
            "(mit einer prägnanten fetten Überschrift je Fall/Aktenstück, Bewahrung aller Namen, Orte, Daten und Beträge)."
        )
        tp = time.perf_counter()
        de_text = _call_llm(sys_p, user_prompt, max_tokens=4096, temperature=0.20)
        return {
            "block_id": b["block_id"],
            "book_num": b["book_num"],
            "slug": b["slug"],
            "page_start": b["page_start"],
            "page_end": b["page_end"],
            "bavarikon_url": b["bavarikon_url"],
            "llm_provider": LLM_PROVIDER,
            "llm_model": MODEL_NAME,
            "human_verified": False,
            "sec": round(time.perf_counter() - tp, 2),
            "translation_de": de_text,
        }

    with out_fp.open("a", encoding="utf-8") as fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(_one_de, b) for b in todo]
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
                        de_text = rec["translation_de"]
                        head = de_text.splitlines()[0][:64] if de_text else "(empty)"
                        print(f"  [DE {n_done}/{len(todo)} | {1.0/max(0.01,rate):.1f}s/blk | {rate*3600:.0f} blk/hr | ETA {rem/60:.1f}m] {rec['block_id']} | {head}", flush=True)
    return done


def _save_pdm_highlight_crop(local_path: str, out_name: str, license_str: str) -> str | None:
    """Save a crisp web-sized highlight JPEG ONLY for verified PDM 1.0 books."""
    if license_str != "PDM 1.0" or not local_path:
        return None
    src = Path(local_path)
    if not src.exists():
        return None
    HL_DIR.mkdir(parents=True, exist_ok=True)
    dst = HL_DIR / out_name
    if not dst.exists():
        im = Image.open(src).convert("RGB")
        im.thumbnail((1100, 1600))
        im.save(dst, quality=88)
    return str(dst)


def _export_all(
    book_nums: list[int],
    blocks: list[dict[str, Any]],
    en_map: dict[str, dict[str, Any]],
    de_map: dict[str, dict[str, Any]],
) -> None:
    ENR_DIR.mkdir(parents=True, exist_ok=True)
    de_drive_dir = ENR_DIR / "google_drive_de"
    de_drive_dir.mkdir(parents=True, exist_ok=True)

    # 1. Unified cases.jsonl
    cases_fp = ENR_DIR / "cases.jsonl"
    merged_records: list[dict[str, Any]] = []
    with cases_fp.open("w", encoding="utf-8") as fh:
        for b in blocks:
            bid = b["block_id"]
            en_rec = en_map.get(bid, {}).get("en") or {}
            de_txt = de_map.get(bid, {}).get("translation_de") or ""
            m = {
                "block_id": bid,
                "book_num": b["book_num"],
                "slug": b["slug"],
                "book_title_en": BOOK_META[b["book_num"]]["short_en"],
                "book_title_de": BOOK_META[b["book_num"]]["short_de"],
                "image_license": BOOK_META[b["book_num"]]["image_license"],
                "page_start": b["page_start"],
                "page_end": b["page_end"],
                "bavarikon_url": b["bavarikon_url"],
                "mean_conf": b["mean_conf"],
                "n_words": b["n_words"],
                "llm_model": MODEL_NAME,
                "human_verified": False,
                "en": en_rec,
                "translation_de": de_txt,
                "local_paths": b["local_paths"],
            }
            merged_records.append(m)
            # Strip local_paths from exported JSONL
            pub_m = {k: v for k, v in m.items() if k != "local_paths"}
            fh.write(json.dumps(pub_m, ensure_ascii=False) + "\n")

    # 2. Per-book complete German & English reader files
    by_book: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for m in merged_records:
        by_book[m["book_num"]].append(m)

    for bnum in book_nums:
        bm = BOOK_META[bnum]
        brecs = by_book.get(bnum, [])
        if not brecs:
            continue
        # German edition (for Google Drive!)
        de_lines = [
            f"# {bm['short_de']}",
            "",
            f"- **Ort / Zeit:** {bm['place']} · {bm['years']}",
            f"- **Quelle (bavarikon):** https://www.bavarikon.de/object/{bm['object_id']} (Bildlizenz: `{bm['image_license']}`)",
            f"- **Hinweis:** Maschinelle Transkription (Rediscover Kraken 7 PP-OCRv6) & Übertragung in modernes Hochdeutsch (`{MODEL_NAME}`, `human_verified: false`). Einzelne Namen oder Geldbeträge können Leseabweichungen enthalten — jede Passage verlinkt direkt auf das Original-Digitalisat.",
            "",
            "---",
            "",
        ]
        en_lines = [
            f"# {bm['short_en']}",
            "",
            f"- **Place / Years:** {bm['place']} · {bm['years']}",
            f"- **Source (bavarikon):** https://www.bavarikon.de/object/{bm['object_id']} (Image license: `{bm['image_license']}`)",
            f"- **Notice:** Machine HTR (Rediscover Kraken 7 PP-OCRv6) & English translation (`{MODEL_NAME}`, `human_verified: false`). Every section links directly to the original scan.",
            "",
            "---",
            "",
        ]
        for r in brecs:
            p_rng = f"S. {r['page_start']}" if r["page_start"] == r["page_end"] else f"S. {r['page_start']}–{r['page_end']}"
            p_rng_en = f"p. {r['page_start']}" if r["page_start"] == r["page_end"] else f"pp. {r['page_start']}–{r['page_end']}"
            de_lines.append(f"## {p_rng} ([Original bei bavarikon]({r['bavarikon_url']}))")
            de_lines.append("")
            de_lines.append((r["translation_de"] or "*(keine Übertragung)*").strip())
            de_lines.append("")
            de_lines.append("---")
            de_lines.append("")

            en = r["en"]
            hl = en.get("headline_en") or p_rng_en
            en_lines.append(f"## {p_rng_en} — {hl} ([bavarikon]({r['bavarikon_url']}))")
            if en.get("date_str"):
                en_lines.append(f"*Date:* `{en['date_str']}` · *Drama:* `{en.get('drama_score', '-')}/10` · *Tags:* `{', '.join(en.get('tags') or [])}`")
            en_lines.append("")
            if en.get("summary_en"):
                en_lines.append(f"**Summary:** {en['summary_en']}")
                en_lines.append("")
            if en.get("translation_en"):
                en_lines.append(str(en["translation_en"]).strip())
                en_lines.append("")
            if en.get("highlight_quote_orig"):
                en_lines.append(f"> *Original HTR:* {en['highlight_quote_orig']}")
                en_lines.append("")
            en_lines.append("---")
            en_lines.append("")

        (de_drive_dir / bm["de_filename"]).write_text("\n".join(de_lines), encoding="utf-8")
        (ENR_DIR / bm["en_filename"]).write_text("\n".join(en_lines), encoding="utf-8")

    # 3. Village Social Graph (JSON + GraphML)
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    tag_counts: Counter[str] = Counter()

    def _norm_id(kind: str, label: str) -> str:
        clean = re.sub(r"\s+", " ", (label or "").strip())
        slug_k = re.sub(r"[^a-z0-9äöüß]+", "_", clean.lower()).strip("_")
        return f"{kind}:{slug_k[:64]}" if slug_k else ""

    for r in merged_records:
        en = r["en"]
        if not isinstance(en, dict) or en.get("parse_error"):
            continue
        for tg in en.get("tags") or []:
            tag_counts[str(tg).lower()] += 1
        bnum = r["book_num"]
        date_s = str(en.get("date_str") or BOOK_META[bnum]["years"])

        actor_name_to_id: dict[str, str] = {}
        for act in en.get("actors") or []:
            if not isinstance(act, dict):
                continue
            name = str(act.get("name") or "").strip()
            if len(name) < 3:
                continue
            nid = _norm_id("actor", name)
            if not nid:
                continue
            actor_name_to_id[name.lower()] = nid
            if nid not in nodes:
                nodes[nid] = {
                    "id": nid,
                    "label": name,
                    "kind": "actor",
                    "roles": set(),
                    "occupations": set(),
                    "places": set(),
                    "books": set(),
                    "mentions": 0,
                }
            nodes[nid]["mentions"] += 1
            nodes[nid]["books"].add(r["slug"])
            if act.get("role"):
                nodes[nid]["roles"].add(str(act["role"]))
            if act.get("occupation"):
                nodes[nid]["occupations"].add(str(act["occupation"]))
            if act.get("place"):
                nodes[nid]["places"].add(str(act["place"]))

        for pl in en.get("places") or []:
            pl_s = str(pl or "").strip()
            if len(pl_s) < 2:
                continue
            pid = _norm_id("place", pl_s)
            if not pid:
                continue
            if pid not in nodes:
                nodes[pid] = {
                    "id": pid,
                    "label": pl_s,
                    "kind": "place",
                    "roles": set(),
                    "occupations": set(),
                    "places": set(),
                    "books": set(),
                    "mentions": 0,
                }
            nodes[pid]["mentions"] += 1
            nodes[pid]["books"].add(r["slug"])

        for rel in en.get("relations") or []:
            if not isinstance(rel, dict):
                continue
            src_n = str(rel.get("source") or "").strip()
            tgt_n = str(rel.get("target") or "").strip()
            if len(src_n) < 3 or len(tgt_n) < 3:
                continue
            sid = actor_name_to_id.get(src_n.lower()) or _norm_id("actor", src_n)
            tid = actor_name_to_id.get(tgt_n.lower()) or _norm_id("actor", tgt_n)
            if not sid or not tid or sid == tid:
                continue
            for nid, nm in ((sid, src_n), (tid, tgt_n)):
                if nid not in nodes:
                    nodes[nid] = {
                        "id": nid, "label": nm, "kind": "actor",
                        "roles": set(), "occupations": set(), "places": set(),
                        "books": {r["slug"]}, "mentions": 1,
                    }
            edges.append({
                "source": sid,
                "target": tid,
                "type": str(rel.get("type") or "related_to"),
                "detail": str(rel.get("detail") or ""),
                "date": date_s,
                "book": r["slug"],
                "page": r["page_start"],
                "bavarikon_url": r["bavarikon_url"],
            })

    nodes_list = []
    for n in sorted(nodes.values(), key=lambda x: (-x["mentions"], x["label"])):
        nodes_list.append({
            "id": n["id"],
            "label": n["label"],
            "kind": n["kind"],
            "roles": sorted(n["roles"]),
            "occupations": sorted(n["occupations"]),
            "places": sorted(n["places"]),
            "books": sorted(n["books"]),
            "mentions": n["mentions"],
        })

    sg = {
        "title": "Bavarian-Austrian Border Rural Courts Village Social Graph (Wasserburg am Inn & Hofmark Brandstetten, 1598-1799)",
        "llm_model": MODEL_NAME,
        "human_verified": False,
        "n_nodes": len(nodes_list),
        "n_actors": sum(1 for n in nodes_list if n["kind"] == "actor"),
        "n_places": sum(1 for n in nodes_list if n["kind"] == "place"),
        "n_edges": len(edges),
        "top_tags": tag_counts.most_common(20),
        "nodes": nodes_list,
        "edges": edges,
    }
    (ENR_DIR / "social_graph.json").write_text(json.dumps(sg, indent=2, ensure_ascii=False), encoding="utf-8")

    # GraphML export
    gml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="label" for="node" attr.name="label" attr.type="string"/>',
        '  <key id="kind" for="node" attr.name="kind" attr.type="string"/>',
        '  <key id="mentions" for="node" attr.name="mentions" attr.type="int"/>',
        '  <key id="etype" for="edge" attr.name="type" attr.type="string"/>',
        '  <key id="date" for="edge" attr.name="date" attr.type="string"/>',
        '  <key id="book" for="edge" attr.name="book" attr.type="string"/>',
        '  <graph id="bavarikon_rural_courts" edgedefault="directed">',
    ]
    for n in nodes_list:
        gml.append(
            f'    <node id="{xml_esc(n["id"])}">'
            f'<data key="label">{xml_esc(n["label"])}</data>'
            f'<data key="kind">{xml_esc(n["kind"])}</data>'
            f'<data key="mentions">{n["mentions"]}</data></node>'
        )
    for ei, e in enumerate(edges):
        gml.append(
            f'    <edge id="e{ei}" source="{xml_esc(e["source"])}" target="{xml_esc(e["target"])}">'
            f'<data key="etype">{xml_esc(e["type"])}</data>'
            f'<data key="date">{xml_esc(e["date"])}</data>'
            f'<data key="book">{xml_esc(e["book"])}</data></edge>'
        )
    gml.append("  </graph>")
    gml.append("</graphml>")
    (ENR_DIR / "social_graph.graphml").write_text("\n".join(gml), encoding="utf-8")

    # 4. Ranked Small-Town Chaos Discovery Digests (BOTH EN & DE!)
    def _drama_key(r: dict[str, Any]) -> tuple[int, float]:
        en = r["en"] if isinstance(r["en"], dict) else {}
        try:
            d = int(en.get("drama_score") or 0)
        except Exception:
            d = 0
        return (d, float(r.get("mean_conf") or 0.0))

    top_all = sorted(merged_records, key=_drama_key, reverse=True)
    # Pick top highlights balanced across all processed books (top 10 per book + top 35 overall)
    selected_ids: list[str] = []
    seen_ids: set[str] = set()
    for bnum in book_nums:
        b_top = sorted(by_book.get(bnum, []), key=_drama_key, reverse=True)[:8]
        for r in b_top:
            if r["block_id"] not in seen_ids:
                seen_ids.add(r["block_id"])
                selected_ids.append(r["block_id"])
    for r in top_all[:40]:
        if r["block_id"] not in seen_ids and len(selected_ids) < 40:
            seen_ids.add(r["block_id"])
            selected_ids.append(r["block_id"])

    by_bid = {r["block_id"]: r for r in merged_records}
    highlights = sorted([by_bid[bid] for bid in selected_ids], key=_drama_key, reverse=True)

    # Save PDM 1.0 highlight scan JPEGs for top 12 PDM cases!
    saved_crops: dict[str, str] = {}
    for r in highlights:
        if len(saved_crops) >= 12:
            break
        if r["image_license"] == "PDM 1.0" and r.get("local_paths"):
            crop_p = _save_pdm_highlight_crop(
                r["local_paths"][0],
                f"{r['slug']}_p{r['page_start']:04d}.jpg",
                r["image_license"],
            )
            if crop_p:
                saved_crops[r["block_id"]] = crop_p

    # Write DISCOVERY_DIGEST_EN.md
    en_models = sorted({str(v.get("llm_model") or v.get("model") or "") for v in en_map.values() if v.get("llm_model") or v.get("model")})
    de_models = sorted({str(v.get("llm_model") or v.get("model") or "") for v in de_map.values() if v.get("llm_model") or v.get("model")})
    en_attr = ", ".join(en_models) if en_models else MODEL_NAME
    de_attr = ", ".join(de_models) if de_models else MODEL_NAME

    en_dig = [
        "# Small-Town Chaos & Rural Drama Digest (1598–1799)",
        "",
        f"**Corpus:** Bavarian–Austrian Border Rural Courts & Council Books (Wasserburg am Inn, Haag & Hofmark Brandstetten)  ",
        f"**Coverage:** `{len(merged_records)}` zero-truncation blocks across `{len(book_nums)}` books · **`{sg['n_actors']:,}` actors** · **`{sg['n_places']:,}` places** · **`{sg['n_edges']:,}` historical relations**  ",
        f"**Model Attribution:** HTR via Rediscover Kraken 7 `PP-OCRv6` · Translation & Triage via `{en_attr}` (`human_verified: false`)",
        "",
        "## Most Frequent Themes & Offenses",
        "",
        ", ".join(f"`{k}` ({v})" for k, v in tag_counts.most_common(15)),
        "",
        "## Most Active Local Figures in the Village Social Graph",
        "",
        "| Name | Mentions | Roles / Occupations | Places |",
        "|---|---:|---|---|",
    ]
    for n in [x for x in nodes_list if x["kind"] == "actor"][:20]:
        ro = ", ".join(sorted(set(n["roles"] + n["occupations"])))[:60]
        pl = ", ".join(n["places"])[:45]
        en_dig.append(f"| **{n['label']}** | {n['mentions']} | {ro} | {pl} |")
    en_dig.extend(["", "---", "", "## Top Highlights & Small-Town Drama", ""])

    de_dig = [
        "# Kleinstadt-Chaos & Dorfgerichts-Highlights (1598–1799)",
        "",
        "**Kuriositäten, Raufereien, Beleidigungsprozesse & Bauernverhöre aus Wasserburg am Inn, Haag und der Hofmark Brandstetten**  ",
        f"**Umfang:** `{len(merged_records)}` Abschnitte aus `{len(book_nums)}` historischen Büchern · **`{sg['n_actors']:,}` genannte Personen** · **`{sg['n_places']:,}` Orte** · **`{sg['n_edges']:,}` dokumentierte Beziehungen**  ",
        f"**Hinweis:** Maschinelle Handschriftenerkennung (Rediscover Kraken 7 `PP-OCRv6`) & moderne deutsche Übertragung (`{de_attr}`, `human_verified: false`). Jede Geschichte verlinkt direkt auf das kostenfreie Public-Domain-Original bei bavarikon.",
        "",
        "---",
        "",
        "## Die spannendsten & kuriosesten Fälle",
        "",
    ]

    for idx, r in enumerate(highlights, 1):
        en = r["en"] if isinstance(r["en"], dict) else {}
        bm = BOOK_META[r["book_num"]]
        dscore = en.get("drama_score", "-")
        hl_en = en.get("headline_en") or f"{bm['short_en']} (p. {r['page_start']})"
        tags_s = ", ".join(f"`{t}`" for t in (en.get("tags") or []))
        fines_s = ", ".join(str(x) for x in (en.get("fines_amounts") or []))
        quote = str(en.get("highlight_quote_orig") or "").strip()

        en_dig.append(f"### {idx}. {hl_en}")
        en_dig.append(
            f"- **Source:** {bm['short_en']} · pp. `{r['page_start']}–{r['page_end']}` · "
            f"[View Original on bavarikon]({r['bavarikon_url']}) (`{r['image_license']}`) · **Drama:** `{dscore}/10`"
        )
        if tags_s or fines_s:
            en_dig.append(f"- **Tags:** {tags_s}" + (f" · **Fines/Amounts:** {fines_s}" if fines_s else ""))
        en_dig.append("")
        if en.get("summary_en"):
            en_dig.append(str(en["summary_en"]).strip())
            en_dig.append("")
        if quote:
            en_dig.append(f"> *Diplomatic HTR:* {quote}")
            en_dig.append("")
        if r["block_id"] in saved_crops:
            en_dig.append(f"*(Public Domain `PDM 1.0` highlight image saved: `highlights/{Path(saved_crops[r['block_id']]).name}`)*")
            en_dig.append("")

        # German digest entry
        de_block_txt = (r["translation_de"] or "").strip()
        first_de_hl = de_block_txt.splitlines()[0].lstrip("#* ").rstrip("* ") if de_block_txt else hl_en
        de_dig.append(f"### {idx}. {first_de_hl}")
        de_dig.append(
            f"- **Quelle:** {bm['short_de']} · S. `{r['page_start']}–{r['page_end']}` · "
            f"[Original-Digitalisat bei bavarikon ansehen]({r['bavarikon_url']})"
        )
        de_dig.append("")
        de_dig.append(de_block_txt[:1500])
        if quote:
            de_dig.append("")
            de_dig.append(f"> *Original-HTR-Auszug:* {quote}")
        de_dig.append("")
        de_dig.append("---")
        de_dig.append("")

    (ENR_DIR / "DISCOVERY_DIGEST_EN.md").write_text("\n".join(en_dig), encoding="utf-8")
    (ENR_DIR / "DISCOVERY_DIGEST_DE.md").write_text("\n".join(de_dig), encoding="utf-8")
    (de_drive_dir / "00_Kleinstadt_Chaos_Highlights_DE.md").write_text("\n".join(de_dig), encoding="utf-8")
    print(
        f"\n=== ENRICHMENT EXPORTS COMPLETE ===\n"
        f"  Blocks: {len(merged_records)} | Actors: {sg['n_actors']:,} | Places: {sg['n_places']:,} | Edges: {sg['n_edges']:,}\n"
        f"  PDM 1.0 highlight crops: {len(saved_crops)}\n"
        f"  EN Digest: {ENR_DIR / 'DISCOVERY_DIGEST_EN.md'}\n"
        f"  DE Digest: {ENR_DIR / 'DISCOVERY_DIGEST_DE.md'}\n"
        f"  DE Drive Folder Ready: {de_drive_dir}",
        flush=True,
    )


def main() -> int:
    global LLM_PROVIDER, MODEL_NAME, PROVIDER_SORT, ENR_DIR, HL_DIR
    ap = argparse.ArgumentParser(description="Two-Pass Bilingual (EN+DE) bavarikon Rural Courts & Peasant Revolt Enrichment")
    ap.add_argument("--books", type=str, default="4,1,2,3,6,5", help="Comma-separated book numbers")
    ap.add_argument("--provider", choices=("lemonade", "openrouter"), default="openrouter")
    ap.add_argument("--provider-sort", type=str, default="price", help="OpenRouter provider routing sort (price, throughput, latency, or empty)")
    ap.add_argument("--workers", type=int, default=0, help="Parallel HTTP workers (default: 12 openrouter, 4 lemonade)")
    ap.add_argument("--model", type=str, default="", help="Override model ID")
    ap.add_argument("--out-dir", type=str, default="", help="Override output enrichment directory (default: data/exports/bavarikon_rural_courts/enrichment)")
    ap.add_argument("--pass-only", choices=["both", "en", "de"], default="both", help="Run only EN, only DE, or both passes")
    ap.add_argument("--reverse", action="store_true", help="Process Pass 2 DE in reverse order (for dual-GPU meet-in-the-middle)")
    ap.add_argument("--export-only", action="store_true")
    args = ap.parse_args()
    LLM_PROVIDER = args.provider
    MODEL_NAME = args.model or default_model_for_provider(args.provider)
    PROVIDER_SORT = args.provider_sort.strip() or None
    workers = args.workers or (12 if args.provider == "openrouter" else 4)
    if args.out_dir.strip():
        ENR_DIR = Path(args.out_dir.strip())
        if not ENR_DIR.is_absolute():
            ENR_DIR = ROOT / ENR_DIR
        HL_DIR = ENR_DIR / "highlights"

    book_nums = [int(x.strip()) for x in args.books.split(",") if x.strip()]
    ENR_DIR.mkdir(parents=True, exist_ok=True)

    all_blocks: list[dict[str, Any]] = []
    for bnum in book_nums:
        bks = _build_blocks(bnum)
        print(f"[BLOCKS] Book #{bnum} ({BOOK_META[bnum]['slug']}): {len(bks)} zero-truncation blocks", flush=True)
        all_blocks.extend(bks)

    en_fp = ENR_DIR / "blocks_en.jsonl"
    de_fp = ENR_DIR / "blocks_de.jsonl"

    def _load_map(fp: Path) -> dict[str, dict[str, Any]]:
        if not fp.exists():
            return {}
        out: dict[str, dict[str, Any]] = {}
        for l in fp.read_text("utf-8", errors="ignore").splitlines():
            if l.strip():
                try:
                    r = json.loads(l)
                    out[r["block_id"]] = r
                except Exception:
                    pass
        return out

    if args.export_only:
        en_map = _load_map(en_fp)
        de_map = _load_map(de_fp)
        _export_all(book_nums, all_blocks, en_map, de_map)
        return 0

    if args.pass_only == "en":
        _run_pass_en(all_blocks, en_fp, workers=workers)
        print(f"[USAGE] {USAGE_TRACKER.summary()}", flush=True)
        return 0
    if args.pass_only == "de":
        _run_pass_de(all_blocks, de_fp, workers=workers, reverse=args.reverse)
        print(f"[USAGE] {USAGE_TRACKER.summary()}", flush=True)
        return 0

    en_map = _run_pass_en(all_blocks, en_fp, workers=workers)
    de_map = _run_pass_de(all_blocks, de_fp, workers=workers)
    _export_all(book_nums, all_blocks, en_map, de_map)
    print(f"[USAGE] {USAGE_TRACKER.summary()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
