#!/usr/bin/env python3
"""Two-Pass Bilingual (EN + DE) Ethnopharmacology & Recipe Extraction for Kurfürst Ludwig V.'s
Zwölfbändiges Buch der Medizin (UB Heidelberg, Cod. Pal. germ. 261–272, 1526–1544, PDM 1.0).

Strictly adheres to Rediscover Layer 1 vs. Layer 2 invariants (`human_verified: false`, full
provider/model attribution, zero-invention guardrails, two separate EN + DE passes).

Handles all four textual genres present in the 12-volume corpus:
  1. `medical_recipe`     — discrete remedies with target ailments, ingredients, prep, administration & court donor credits
  2. `botanical_glossary` — German ↔ Latin/Greek/Arabic plant & substance synonym dictionaries (cpg261 front matter)
  3. `herbal_monograph`   — single-herb therapeutic treatises (Kräuterbuch sections)
  4. `index_toc` / `paratext` — folio registers, title pages, shelfmarks

Outputs under `data/exports/ludwig_v_medizin_cpg261_272/enrichment/` (or `--out-dir`):
  - `blocks_en.jsonl`          (resume-safe Layer 2 EN structured JSON + full English translation)
  - `blocks_de.jsonl`          (resume-safe Layer 2 DE Modern Standard German translation)
  - `recipes.jsonl`            (flattened structured Ingredient -> Prep -> Ailment -> Donor table!)
  - `botanical_glossary.jsonl` (flattened historical German <-> Latin/other plant synonym bridge!)
  - `donor_network.json` / `.graphml` (Court physicians, barbers, nobles & chancellors who contributed recipes!)
  - `DISCOVERY_DIGEST_EN.md` & `DISCOVERY_DIGEST_DE.md`
  - `reader_en/cpg261_translation_en.md` ... `cpg272_translation_en.md`
  - `reader_de/cpg261_uebersetzung_de.md` ... `cpg272_uebersetzung_de.md` (Google-Drive-ready for German readers!)

Usage:
  # Sequential stratified smoke/quality sample (recommended first!):
  .venv\\Scripts\\python.exe scripts/run_ludwig_v_enrichment.py --sample-stratified --workers 1

  # Full 12-volume run on OpenRouter Gemma 4 31B dense:
  .venv\\Scripts\\python.exe scripts/run_ludwig_v_enrichment.py --vols 261-272 --provider openrouter --workers 6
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.core.llm_provider import (
    DEFAULT_OPENROUTER_MODEL,
    UsageTracker,
    chat_completion_json,
    chat_completion_text,
    default_model_for_provider,
)

CORPUS_ROOT = ROOT / "data/exports/ludwig_v_medizin_cpg261_272"
DEFAULT_OUT = CORPUS_ROOT / "enrichment"

# Shared Early New High German (1526-1544) medical/apothecary glossary for both EN and DE passes
_GLOSSARY_EN = (
    "16TH-CENTURY PALATINE / ENHG MEDICAL & APOTHECARY GLOSSARY (beware HTR character slips like u/v/n, rn->m, r/t):\n"
    "- Units: lot/loth = half-ounce (~15g); quentlin/quentlein/qtl = dram (~3.7g); pfund/℔ = pound; "
    "handvoll/hantvoll/hantuoll = handful; maß/moß/echtmos = measure (~1–1.5L); seidlein = pint; aier/eier schale = eggshell-full.\n"
    "- Common medical terms: fell in (den) augen = cataract/corneal film; wurm (am finger) / paneritium = whitlow/paronychia; "
    "geschwer/geschwulst = abscess/swelling; wundtranck/wnndt drenck = wound-healing potion; pflaster/blaster = plaster/poultice; "
    "salbe = ointment; puluer/bulluer = powder; cristir = enema; aderlassen = bloodletting; haupt/hanptt = head; "
    "gederm = intestines; mutter = womb/uterus; milcz = spleen; siech = sick person; gebresten = affliction; "
    "frawen milch = woman's breast milk (NEVER 'spurge'!); menschen harn (HTR: hamn) = human urine (NEVER 'human skin'!).\n"
    "- Common herbs, spices & minerals (WATCH THESE FALSE FRIENDS!):\n"
    "  * negelen/nägelin = cloves (Syzygium aromaticum, NEVER fingernails!)\n"
    "  * zitwer = zedoary root (Curcuma zedoaria, NOT lemon balm!)\n"
    "  * galgan = galangal; zucker candit (HTR: zinker Candit) = rock sugar / candied sugar (NOT zinc candy!)\n"
    "  * calmaj/galmei = calamine (zinc ore, NOT sweet flag/calamus!)\n"
    "  * tutia = tutty (zinc oxide); spitglas/spießglas = antimony/stibnite (NOT ordinary glass!)\n"
    "  * silberglet & goltglet = silver & gold litharge (lead oxide, NOT silver/gold leaf!)\n"
    "  * saphir (HTR: sophi/sophn/dophu) = sapphire (NOT soap!)\n"
    "  * bolai/poley = pennyroyal (Mentha pulegium); holwurz (HTR: holwuntz) = birthwort (Aristolochia, NOT houseleek!)\n"
    "  * hauswurz/hanswuncz = houseleek (Sempervivum); schwarzwurz = comfrey (Symphytum); garbe (HTR: gaibe) = yarrow (Achillea, NOT galbanum!)\n"
    "  * raute/ranten = rue (Ruta graveolens); wacholder/weckolter = juniper; schellwurz/schelwunz = celandine (Chelidonium);\n"
    "  * baumöl/bamnöle = olive oil; maienbutter = May butter; weihrauch/wenrach = frankincense; bolus armenus = Armenian bole;\n"
    "  * eierklar/aierklore = egg white; holder/holunder = elder; betonie = wood betony; lattich/kletten = burdock/dock; nectuarium = electuary.\n"
    "- Donor tags at end of recipes (CRITICAL TO PRESERVE): Elector Ludwig V. recorded who gave him each remedy "
    "(e.g. 'barbier Erpach/Arpach/Eipach/Trpach' -> Barbier von Erbach; 'Canczler' -> Kanzler; 'G. v. Schwartzberg' -> Graf von Schwarzburg; "
    "'vanstolberr/Stolberg' -> Graf von Stolberg; 'hansen von schawenberg' -> Hans von Schaumberg; 'hensell' -> Hensell; 'Doctor'/'Ertcze' -> Arzt/Doctor). "
    "Record BOTH the exact diplomatic tag (`donor_orig`) AND clean canonical name (`donor_attribution`)!"
)

SYS_LUDWIG_EN = (
    "You are an expert historian of 16th-century German medicine, pharmacy, and botany working on "
    "Elector Palatine Ludwig V.'s 12-volume 'Buch der Medizin' (Heidelberg, Cod. Pal. germ. 261–272, 1526–1544). "
    "You are reading Layer 1 machine HTR transcriptions (`human_verified: false`) in Early New High German (and Latin in glossaries).\n\n"
    + _GLOSSARY_EN
    + "\n\nSTRICT SCIENTIFIC RIGOR RULES:\n"
    "1. FAITHFUL COMPLETE TRANSLATION: Translate EVERY recipe, herbal note, or glossary entry on these pages into clear, "
    "readable Modern English. Fix obvious single-letter HTR slips ONLY when unambiguous from 16th-c. German apothecary context "
    "(e.g. `hantuoll`->handful, `bulluer`->powder, `menschen hamn`->human urine, `zinker Candit`->rock sugar), and write `[illegible]` when genuinely garbled. "
    "NEVER invent ingredients, doses, or donor names absent from the text.\n"
    "2. IDENTIFY GENRE: Classify the block as `medical_recipe`, `botanical_glossary`, `herbal_monograph`, `index_toc`, or `paratext`.\n"
    "3. EXTRACT STRUCTURED DATA:\n"
    "   - For `medical_recipe` or `herbal_monograph`, extract each discrete recipe/use into `recipes[]` (leave `glossary_entries` empty).\n"
    "   - For `botanical_glossary`, extract each German headword + its Latin/Greek/Arabic synonyms into `glossary_entries[]` (leave `recipes` empty).\n"
    "   - Only fill `latin_hint` for botanical/mineral species when confident; otherwise leave `\"\"`.\n"
    "   - Rate `interest_score` strictly from 1 to 5 (5 = extraordinary/rare ingredients, dramatic surgery, famous noble donor, or remarkable early pharmacology; 1 = routine index/fragment).\n"
    "4. Return ONLY ONE valid JSON object (no markdown fences) matching this exact schema:\n"
    "{\n"
    '  "content_type": "medical_recipe|botanical_glossary|herbal_monograph|index_toc|paratext",\n'
    '  "page_summary_en": "1-3 sentence factual summary",\n'
    '  "english_translation": "Complete faithful Modern English translation of all entries on these pages",\n'
    '  "recipes": [\n'
    '    {\n'
    '      "title_orig": "Original heading or opening words",\n'
    '      "title_en": "Clear English recipe title",\n'
    '      "target_ailments": ["string"],\n'
    '      "body_system": "ophthalmology|dermatology_wounds|gynecology|internal_gi|respiratory|neurology|musculoskeletal|fever_plague|veterinary|alchemy_craft|general",\n'
    '      "ingredients": [{"orig": "string", "en": "string", "latin_hint": "string", "qty": "string"}],\n'
    '      "preparation_method": "concise preparation steps",\n'
    '      "administration": "topical_poultice|oral_drink|eye_treatment|enema|bath|ointment|fumigation|other",\n'
    '      "donor_orig": "exact diplomatic donor string from MS if any, else empty string",\n'
    '      "donor_attribution": "clean canonical historical donor name (e.g. Barbier von Erbach, Graf von Schwarzburg, Kanzler, Doctor), else empty string",\n'
    '      "interest_score": 3\n'
    '    }\n'
    '  ],\n'
    '  "glossary_entries": [\n'
    '    {"headword_de": "string", "synonyms_latin_other": ["string"], "modern_en": "string"}\n'
    '  ],\n'
    '  "notable_quote_en": "Single most vivid or historically revealing sentence in English"\n'
    "}"
)

SYS_LUDWIG_DE = (
    "Du bist ein erfahrener Medizinhistoriker und Übersetzer für frühneuhochdeutsche Arznei- und Kräuterbücher "
    "(Kurfürst Ludwig V. von der Pfalz, 'Zwölfbändiges Buch der Medizin', Heidelberg 1526–1544, Cod. Pal. germ. 261–272). "
    "Du liest maschinelle diplomatische HTR-Transkriptionen (Layer 1, `human_verified: false`).\n"
    "WICHTIGES FRÜHNEUZEITLICHES APOTHEKER-GLOSSAR (Achtung vor falschen Freunden & HTR-Lesefehlern!):\n"
    "- negelen/nägelin = Gewürznelken (NICHT Fingernägel!); zitwer = Zitwerwurzel (NICHT Zitronenmelisse!);\n"
    "- zucker candit (HTR: zinker Candit) = Zuckerkandit/Kandiszucker (NICHT Zink-Kandis!);\n"
    "- calmaj = Galmei/Zinkerz (NICHT Kalmus!); tutia = Tutia (Zinkoxid); spitglas = Spießglas/Antimon (NICHT gewöhnliches Glas!);\n"
    "- silberglet & goltglet = Silber- und Goldglätte/Bleiglätte (NICHT Blattgold/-silber!);\n"
    "- saphir (HTR: sophi/sophn) = Saphir (NICHT Seife!); menschen harn (HTR: hamn) = Menschenharn (NICHT Menschenhaut!);\n"
    "- frawen milch = Frauenmilch/Muttermilch; holwurz (HTR: holwuntz) = Hohlwurz (NICHT Hauswurz!); garbe (HTR: gaibe) = Schafgarbe;\n"
    "- bulluer=Pulver, hantuoll=Handvoll, blaster=Pflaster, ranten=Raute, weckolter=Wacholder, schelwunz=Schöllkraut, "
    "aierklore=Eierklar, wenrach=Weihrauch, bolai=Polei-Minze, fell in augen=Augenfell/Star, wurm=Nagelgeschwür/Umlauf.\n"
    "STRENGE REGELN:\n"
    "1. REINES, FLÜSSIGES MODERNES HOCHDEUTSCH: Übertrage JEDES Rezept bzw. jeden Eintrag vollständig in klares, "
    "gut lesbares modernes Hochdeutsch (NIEMALS englische Wörter wie 'Squirting-Gurke' — schreibe 'Spritzgurke / Koloquinte'!). "
    "Behalte den historischen Ton, alle Zutaten, Mengenangaben (Lot, Quentchen, Handvoll, Maß) und alle am Ende genannten "
    "Gewährsleute/Spender (z. B. Barbier von Erbach, Kanzler, Graf von Schwarzburg, Hans von Schaumberg) sauber bei!\n"
    "2. KEINE ERFINDUNGEN: Korrigiere offensichtliche HTR-Tippfehler nur, wenn sie aus dem Kontext eindeutig sind; "
    "markiere wirklich unleserliche Wörter knapp mit `[unleserlich]`.\n"
    "3. FORMATIERUNG: Setze eine kurze **fette Überschrift** vor jedes einzelne Rezept bzw. jeden Eintrag (mit Folio-Angabe). "
    "Gib NUR die saubere deutsche Übertragung aus — OHNE Vorwort, OHNE Meta-Kommentar, OHNE Glossar-Anhang, OHNE Code-Blöcke."
)


def _clamp_score(val: Any) -> int:
    try:
        return max(1, min(5, int(round(float(val)))))
    except Exception:
        return 2


def _parse_vols(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        p = part.strip().lower().replace("cpg", "")
        if not p:
            continue
        if "-" in p:
            a, b = p.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(p))
    return sorted(set(out))


def build_volume_blocks(cod: int, max_pages: int = 2, max_chars: int = 4800) -> list[dict[str, Any]]:
    """Group consecutive non-blank folios of a Ludwig V. volume into zero-truncation blocks."""
    fp = CORPUS_ROOT / f"cpg{cod}" / "pages_ocr.jsonl"
    rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows.sort(key=lambda r: int(r.get("canvas_idx", 0)))

    blocks: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []
    cur_chars = 0

    def _flush() -> None:
        nonlocal cur, cur_chars
        if not cur:
            return
        c_start = int(cur[0].get("canvas_idx", 0))
        c_end = int(cur[-1].get("canvas_idx", 0))
        labels = [str(p.get("canvas_label") or f"c{p.get('canvas_idx', 0)}") for p in cur]
        text_blob = "\n\n".join(
            f"--- [Cod. Pal. germ. {cod} | fol. {p.get('canvas_label') or p.get('canvas_idx')} | conf={float(p.get('median_conf') or 0):.3f}] ---\n"
            f"{(p.get('text') or '').strip()}"
            for p in cur
        )
        blocks.append({
            "block_id": f"cpg{cod}__c{c_start:04d}_c{c_end:04d}",
            "cod": cod,
            "vol_id": f"cpg{cod}",
            "canvas_start": c_start,
            "canvas_end": c_end,
            "labels": labels,
            "label_span": labels[0] if len(labels) == 1 else f"{labels[0]}–{labels[-1]}",
            "viewer_url": f"https://digi.ub.uni-heidelberg.de/diglit/cpg{cod}/{c_start + 1:04d}",
            "mean_conf": round(sum(float(p.get("median_conf") or 0.0) for p in cur) / len(cur), 4),
            "n_words": sum(int(p.get("n_words") or 0) for p in cur),
            "text": text_blob,
        })
        cur = []
        cur_chars = 0

    for p in rows:
        txt = (p.get("text") or "").strip()
        if int(p.get("n_words") or 0) < 15 or not txt:
            continue
        if cur and (len(cur) >= max_pages or (cur_chars + len(txt)) > max_chars):
            _flush()
        cur.append(p)
        cur_chars += len(txt)
    _flush()
    return blocks


def build_stratified_sample_blocks() -> list[dict[str, Any]]:
    """Pick 6 representative 2-page blocks covering all genres across the 12-volume corpus."""
    # Exact canvas indices verified to span glossary, herbal monograph, wound/donor recipes, internal medicine & eye remedies
    targets = [
        (261, 24),   # Botanical Latin/German synonym dictionary (fol. 12v)
        (261, 119),  # Herbal monograph (Bolai / pennyroyal, fol. 39r)
        (264, 179),  # Swollen wounds + named donors (Barbier Arpach, Canczler, fol. 88r)
        (267, 150),  # Mid-series medical remedies
        (270, 120),  # Late-series surgery / plasters / internal medicine
        (271, 249),  # Eye cataracts + Graf von Schwarzburg donor (fol. 122r)
    ]
    out: list[dict[str, Any]] = []
    cache: dict[int, list[dict[str, Any]]] = {}
    for cod, cidx in targets:
        if cod not in cache:
            cache[cod] = build_volume_blocks(cod)
        match = next((b for b in cache[cod] if b["canvas_start"] <= cidx <= b["canvas_end"]), None)
        if match is None and cache[cod]:
            match = min(cache[cod], key=lambda b: abs(b["canvas_start"] - cidx))
        if match is not None and all(x["block_id"] != match["block_id"] for x in out):
            out.append(match)
    return out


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


def run_pass_en(
    blocks: list[dict[str, Any]],
    out_fp: Path,
    *,
    provider: str,
    model: str,
    workers: int,
    tracker: UsageTracker,
) -> dict[str, dict[str, Any]]:
    done = _load_jsonl_map(out_fp)
    todo = [b for b in blocks if b["block_id"] not in done]
    print(f"[LUDWIG EN | {provider} | {model}] Total={len(blocks)} | Done={len(done)} | Todo={len(todo)} | workers={workers}", flush=True)
    if not todo:
        return done

    t0 = time.perf_counter()
    wlock = threading.Lock()
    n_done = 0

    def _one(b: dict[str, Any]) -> dict[str, Any]:
        user_p = (
            f"Manuscript: UB Heidelberg Cod. Pal. germ. {b['cod']} (Elector Ludwig V., 1526–1544)\n"
            f"Folios: {b['label_span']} | Words: {b['n_words']} | Mean HTR Conf: {b['mean_conf']}\n\n"
            f"RAW LAYER-1 DIPLOMATIC HTR TEXT:\n{b['text']}"
        )
        tp = time.perf_counter()
        parsed = chat_completion_json(
            provider=provider,
            model=model,
            system_prompt=SYS_LUDWIG_EN,
            user_prompt=user_p,
            required_any_keys=("page_summary_en", "english_translation"),
            max_tokens=8192,
            temperature=0.15,
            disable_thinking=True,
            timeout=200,
            max_retries=4,
            tracker=tracker,
        )
        return {
            "block_id": b["block_id"],
            "cod": b["cod"],
            "label_span": b["label_span"],
            "viewer_url": b["viewer_url"],
            "mean_conf": b["mean_conf"],
            "n_words": b["n_words"],
            "provider_used": provider,
            "model_used": model,
            "human_verified": False,
            "sec": round(time.perf_counter() - tp, 2),
            "en": parsed,
        }

    out_fp.parent.mkdir(parents=True, exist_ok=True)
    fail_fp = out_fp.parent / "failed_en.jsonl"
    n_fail = 0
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
                done_set, _ = concurrent.futures.wait(
                    in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                )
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
                        print(f"  [EN ERR #{n_fail}] {blk['block_id']} ({blk['label_span']}): {str(exc)[:140]}", flush=True)
                        continue
                    with wlock:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        done[rec["block_id"]] = rec
                        n_done += 1
                        en = rec["en"]
                        ctype = en.get("content_type", "?")
                        n_rec = len(en.get("recipes") or [])
                        n_glo = len(en.get("glossary_entries") or [])
                        el = time.perf_counter() - t0
                        rate = n_done / max(0.01, el)
                        rem_m = (len(todo) - n_done - n_fail) / max(0.001, rate) / 60.0
                        if workers <= 2 or n_done % 10 == 0 or (n_done + n_fail) == len(todo):
                            print(
                                f"  [EN {n_done:4d}/{len(todo):4d} | {rec['sec']:4.1f}s | ETA {rem_m:4.1f}m | ${tracker.total_cost_usd:.2f}] "
                                f"{rec['block_id']} ({rec['label_span']}) | {ctype:18s} | recipes={n_rec:2d} gloss={n_glo:2d} | "
                                f"{str(en.get('page_summary_en') or '')[:58]}",
                                flush=True,
                            )
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    return done


def run_pass_de(
    blocks: list[dict[str, Any]],
    out_fp: Path,
    *,
    provider: str,
    model: str,
    workers: int,
    tracker: UsageTracker,
) -> dict[str, dict[str, Any]]:
    done = _load_jsonl_map(out_fp)
    todo = [b for b in blocks if b["block_id"] not in done]
    print(f"[LUDWIG DE | {provider} | {model}] Total={len(blocks)} | Done={len(done)} | Todo={len(todo)} | workers={workers}", flush=True)
    if not todo:
        return done

    t0 = time.perf_counter()
    wlock = threading.Lock()
    n_done = 0

    def _one(b: dict[str, Any]) -> dict[str, Any]:
        user_p = (
            f"Quelle: UB Heidelberg Cod. Pal. germ. {b['cod']} (Kurfürst Ludwig V., Buch der Medizin, 1526–1544), "
            f"Folios {b['label_span']}\n\n"
            f"{b['text']}\n\n"
            "Übertrage JEDES Rezept bzw. jeden Eintrag vollständig in klares, gut lesbares modernes Hochdeutsch."
        )
        tp = time.perf_counter()
        de_txt, _ = chat_completion_text(
            provider=provider,
            model=model,
            system_prompt=SYS_LUDWIG_DE,
            user_prompt=user_p,
            max_tokens=6144,
            temperature=0.20,
            disable_thinking=True,
            timeout=200,
            max_retries=5,
            tracker=tracker,
        )
        return {
            "block_id": b["block_id"],
            "cod": b["cod"],
            "label_span": b["label_span"],
            "viewer_url": b["viewer_url"],
            "provider_used": provider,
            "model_used": model,
            "human_verified": False,
            "sec": round(time.perf_counter() - tp, 2),
            "translation_de": de_txt,
        }

    out_fp.parent.mkdir(parents=True, exist_ok=True)
    fail_fp = out_fp.parent / "failed_de.jsonl"
    n_fail = 0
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
                done_set, _ = concurrent.futures.wait(
                    in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                )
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
                        print(f"  [DE ERR #{n_fail}] {blk['block_id']} ({blk['label_span']}): {str(exc)[:140]}", flush=True)
                        continue
                    with wlock:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        done[rec["block_id"]] = rec
                        n_done += 1
                        el = time.perf_counter() - t0
                        rate = n_done / max(0.01, el)
                        rem_m = (len(todo) - n_done - n_fail) / max(0.001, rate) / 60.0
                        first_ln = (rec["translation_de"].splitlines()[0] if rec["translation_de"] else "")[:60]
                        if workers <= 2 or n_done % 10 == 0 or (n_done + n_fail) == len(todo):
                            print(
                                f"  [DE {n_done:4d}/{len(todo):4d} | {rec['sec']:4.1f}s | ETA {rem_m:4.1f}m | ${tracker.total_cost_usd:.2f}] "
                                f"{rec['block_id']} ({rec['label_span']}) | {first_ln}",
                                flush=True,
                            )
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    return done


def export_all(
    blocks: list[dict[str, Any]],
    en_map: dict[str, dict[str, Any]],
    de_map: dict[str, dict[str, Any]],
    out_dir: Path,
    *,
    provider: str,
    model: str,
) -> dict[str, int]:
    """Export flattened recipes.jsonl, botanical_glossary.jsonl, donor graph, EN/DE readers & Digests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    en_dir = out_dir / "reader_en"
    de_dir = out_dir / "reader_de"
    en_dir.mkdir(exist_ok=True)
    de_dir.mkdir(exist_ok=True)

    recipes: list[dict[str, Any]] = []
    glossary: list[dict[str, Any]] = []
    by_cod: dict[int, list[dict[str, Any]]] = defaultdict(list)

    donor_counts: Counter[str] = Counter()
    ailment_counts: Counter[str] = Counter()
    ing_counts: Counter[str] = Counter()
    sys_counts: Counter[str] = Counter()
    donor_edges: Counter[tuple[str, str, str]] = Counter()

    for b in blocks:
        by_cod[b["cod"]].append(b)
        en_rec = en_map.get(b["block_id"])
        if not en_rec:
            continue
        en = en_rec.get("en") or {}
        for r_idx, r in enumerate(en.get("recipes") or [], 1):
            if not isinstance(r, dict):
                continue
            rid = f"{b['block_id']}__r{r_idx:02d}"
            donor = " ".join(str(r.get("donor_attribution") or "").split()).strip()
            score = _clamp_score(r.get("interest_score", 2))
            bsys = str(r.get("body_system") or "general").strip()
            sys_counts[bsys] += 1
            if donor:
                donor_counts[donor] += 1
            ailments = [str(a).strip() for a in (r.get("target_ailments") or []) if str(a).strip()]
            for a in ailments:
                ailment_counts[a.lower()] += 1
                if donor:
                    donor_edges[(f"donor:{donor.lower()}", f"ailment:{a.lower()}", "contributed_remedy_for")] += 1
            ings = r.get("ingredients") or []
            for ig in ings:
                if isinstance(ig, dict) and ig.get("en"):
                    iname = str(ig["en"]).strip().lower()
                    ing_counts[iname] += 1
                    if donor:
                        donor_edges[(f"donor:{donor.lower()}", f"ingredient:{iname}", "used_ingredient")] += 1
            recipes.append({
                "recipe_id": rid,
                "block_id": b["block_id"],
                "cod": b["cod"],
                "label_span": b["label_span"],
                "viewer_url": b["viewer_url"],
                "provider_used": provider,
                "model_used": model,
                "human_verified": False,
                "interest_score": score,
                "body_system": bsys,
                "donor_orig": str(r.get("donor_orig") or "").strip(),
                "donor_attribution": donor,
                "title_orig": r.get("title_orig", ""),
                "title_en": r.get("title_en", ""),
                "target_ailments": ailments,
                "ingredients": ings,
                "preparation_method": r.get("preparation_method", ""),
                "administration": r.get("administration", ""),
            })
        for g in (en.get("glossary_entries") or []):
            if isinstance(g, dict) and g.get("headword_de"):
                glossary.append({
                    "block_id": b["block_id"],
                    "cod": b["cod"],
                    "label_span": b["label_span"],
                    "viewer_url": b["viewer_url"],
                    "model_used": model,
                    "human_verified": False,
                    **g,
                })

    (out_dir / "recipes.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in recipes) + ("\n" if recipes else ""),
        encoding="utf-8",
    )
    (out_dir / "botanical_glossary.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in glossary) + ("\n" if glossary else ""),
        encoding="utf-8",
    )

    # Donor x Ailment x Ingredient Knowledge Graph
    nodes: dict[str, dict[str, Any]] = {}
    for (u, v, _), w in donor_edges.items():
        for nid in (u, v):
            ntype, lbl = nid.split(":", 1)
            if nid not in nodes:
                nodes[nid] = {"id": nid, "type": ntype, "label": lbl, "weight": 0}
            nodes[nid]["weight"] += w
    graph = {
        "corpus": "Ludwig V. Zwölfbändiges Buch der Medizin (Cod. Pal. germ. 261-272)",
        "human_verified": False,
        "provider_used": provider,
        "model_used": model,
        "n_nodes": len(nodes),
        "n_edges": len(donor_edges),
        "nodes": list(nodes.values()),
        "edges": [{"source": u, "target": v, "relation": rel, "weight": w} for (u, v, rel), w in donor_edges.items()],
    }
    (out_dir / "donor_network.json").write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")

    # GraphML export
    gml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="label" for="node" attr.name="label" attr.type="string"/>',
        '  <key id="type" for="node" attr.name="type" attr.type="string"/>',
        '  <key id="relation" for="edge" attr.name="relation" attr.type="string"/>',
        '  <key id="weight" for="edge" attr.name="weight" attr.type="int"/>',
        '  <graph id="ludwig_v_donors" edgedefault="directed">',
    ]
    for nid, nd in nodes.items():
        gml.append(f'    <node id="{xml_esc(nid)}"><data key="label">{xml_esc(nd["label"])}</data><data key="type">{xml_esc(nd["type"])}</data></node>')
    for idx_e, ((u, v, rel), w) in enumerate(donor_edges.items()):
        gml.append(f'    <edge id="e{idx_e}" source="{xml_esc(u)}" target="{xml_esc(v)}"><data key="relation">{xml_esc(rel)}</data><data key="weight">{w}</data></edge>')
    gml.append("  </graph>\n</graphml>")
    (out_dir / "donor_network.graphml").write_text("\n".join(gml) + "\n", encoding="utf-8")

    # Per-volume EN & DE reader Markdown files
    for cod, cblocks in sorted(by_cod.items()):
        en_lines = [
            f"# Kurfürst Ludwig V. — *Buch der Medizin* (`Cod. Pal. germ. {cod}`) — English Edition (Layer 2)\n",
            f"- **Source:** UB Heidelberg (`PDM 1.0`) · **Provider/Model:** `{provider}` / `{model}` · `human_verified: false`\n",
        ]
        de_lines = [
            f"# Kurfürst Ludwig V. — *Buch der Medizin* (`Cod. Pal. germ. {cod}`) — Moderne deutsche Übertragung\n",
            f"- **Quelle:** UB Heidelberg (`PDM 1.0`, 1526–1544) · **Modell:** `{model}` (`human_verified: false`)\n",
        ]
        for b in cblocks:
            er = en_map.get(b["block_id"])
            if er:
                en = er.get("en") or {}
                en_lines.append(f"## Fol. {b['label_span']} ([UB Heidelberg]({b['viewer_url']})) — `{en.get('content_type', '')}`\n")
                if en.get("page_summary_en"):
                    en_lines.append(f"> **Summary:** {en['page_summary_en']}\n")
                en_lines.append(str(en.get("english_translation") or "").strip())
                en_lines.append("\n---\n")
            dr = de_map.get(b["block_id"])
            if dr:
                de_lines.append(f"## Fol. {b['label_span']} ([UB Heidelberg]({b['viewer_url']}))\n")
                de_lines.append(str(dr.get("translation_de") or "").strip())
                de_lines.append("\n---\n")
        (en_dir / f"cpg{cod}_translation_en.md").write_text("\n".join(en_lines) + "\n", encoding="utf-8")
        (de_dir / f"cpg{cod}_uebersetzung_de.md").write_text("\n".join(de_lines) + "\n", encoding="utf-8")

    # Bilingual Discovery Digests (EN + DE)
    top_recipes = sorted(recipes, key=lambda r: (r["interest_score"], bool(r["donor_attribution"]), len(r["ingredients"])), reverse=True)
    dg_en = [
        "# Kurfürst Ludwig V. *Zwölfbändiges Buch der Medizin* — Ethnopharmacology Discovery Digest (EN)\n",
        f"- **Blocks processed:** `{len(blocks):,}` · **Structured Recipes Extracted:** `{len(recipes):,}` · **Botanical Glossary Terms:** `{len(glossary):,}`",
        f"- **Provider / Model:** `{provider}` / `{model}` (`human_verified: false`, Layer 2 strictly separated from Layer 1 HTR)",
        f"- **Top Named Recipe Donors:** {', '.join(f'{k} ({v})' for k, v in donor_counts.most_common(15)) or '(none in subset)'}",
        f"- **Top Ingredients:** {', '.join(f'`{k}` ({v})' for k, v in ing_counts.most_common(20))}",
        f"- **Top Target Ailments:** {', '.join(f'`{k}` ({v})' for k, v in ailment_counts.most_common(15))}",
        f"- **Body Systems:** {', '.join(f'`{k}` ({v})' for k, v in sys_counts.most_common(12))}\n",
        "## Standout Recipes & Historical Pharmacology Highlights\n",
    ]
    for r in top_recipes[:30]:
        donor_tag = f" · **Donor:** `{r['donor_attribution']}`" if r["donor_attribution"] else ""
        ing_str = ", ".join(str(i.get("en") or i.get("orig") or "") for i in (r["ingredients"] or []) if isinstance(i, dict))
        dg_en.append(f"### `{r['cod']}` fol. {r['label_span']} — {r['title_en']} (Score `{r['interest_score']}/5`{donor_tag})")
        dg_en.append(f"- **Ailments:** {', '.join(r['target_ailments']) or '—'} | **Admin:** `{r['administration']}` | [Scan]({r['viewer_url']})")
        dg_en.append(f"- **Ingredients:** {ing_str or '—'}")
        dg_en.append(f"- **Method:** {r['preparation_method']}\n")
    (out_dir / "DISCOVERY_DIGEST_EN.md").write_text("\n".join(dg_en) + "\n", encoding="utf-8")

    dg_de = [
        "# Kurfürst Ludwig V. *Zwölfbändiges Buch der Medizin* (1526–1544) — Entdeckungs-Übersicht (DE)\n",
        f"- **Ausgewertete Abschnitte:** `{len(blocks):,}` · **Erfasste Einzelrezepte:** `{len(recipes):,}` · **Pflanzen-Glossareinträge:** `{len(glossary):,}`",
        f"- **KI-Modell:** `{model}` (`human_verified: false`, reine Lese-Übertragung; Original-Scans `PDM 1.0` UB Heidelberg)",
        f"- **Häufigste Gewährsleute / Rezeptspender:** {', '.join(f'{k} ({v})' for k, v in donor_counts.most_common(15)) or '(keine im Ausschnitt)'}\n",
        "## Ausgewählte Leseproben (Modernes Hochdeutsch)\n",
    ]
    for b in blocks[:25]:
        dr = de_map.get(b["block_id"])
        if dr:
            de_full = str(dr.get("translation_de") or "").strip()
            if len(de_full) > 2200:
                cut = de_full.rfind("\n\n", 0, 2200)
                if cut < 800:
                    cut = de_full.rfind("\n", 0, 2200)
                de_preview = (de_full[:cut].rstrip() + "\n\n*(… Fortsetzung im vollständigen Band-Reader)*") if cut > 400 else de_full[:2200]
            else:
                de_preview = de_full
            dg_de.append(f"### `Cod. Pal. germ. {b['cod']}` — Fol. {b['label_span']} ([UB Heidelberg]({b['viewer_url']}))\n")
            dg_de.append(de_preview)
            dg_de.append("\n---\n")
    (out_dir / "DISCOVERY_DIGEST_DE.md").write_text("\n".join(dg_de) + "\n", encoding="utf-8")

    return {
        "blocks": len(blocks),
        "recipes": len(recipes),
        "glossary": len(glossary),
        "donors": len(donor_counts),
        "graph_nodes": len(nodes),
        "graph_edges": len(donor_edges),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Two-Pass Bilingual (EN+DE) Extraction for Ludwig V. Buch der Medizin")
    ap.add_argument("--vols", type=str, default="261-272", help="Volume range/list, e.g. '261-272' or '261,264'")
    ap.add_argument("--sample-stratified", action="store_true", help="Run stratified 6-block (12-page) multi-genre quality sample")
    ap.add_argument("--out-dir", type=str, default="", help="Override output directory")
    ap.add_argument("--provider", choices=("openrouter", "lemonade"), default="openrouter")
    ap.add_argument("--model", type=str, default="")
    ap.add_argument("--workers", type=int, default=1, help="Parallel API workers (1=sequential, 4-8=gentle concurrency)")
    ap.add_argument("--pass-only", choices=("both", "en", "de"), default="both")
    ap.add_argument("--export-only", action="store_true")
    args = ap.parse_args()

    model = args.model or default_model_for_provider(args.provider)
    if args.sample_stratified:
        blocks = build_stratified_sample_blocks()
        out_dir = Path(args.out_dir) if args.out_dir else (CORPUS_ROOT / "enrichment_sample")
    else:
        vols = _parse_vols(args.vols)
        blocks = []
        for cod in vols:
            vb = build_volume_blocks(cod)
            print(f"[BLOCKS] cpg{cod}: {len(vb)} zero-truncation blocks", flush=True)
            blocks.extend(vb)
        out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUT

    en_fp = out_dir / "blocks_en.jsonl"
    de_fp = out_dir / "blocks_de.jsonl"
    tracker = UsageTracker()

    if args.export_only:
        stats = export_all(blocks, _load_jsonl_map(en_fp), _load_jsonl_map(de_fp), out_dir, provider=args.provider, model=model)
        print(f"[EXPORTED] {stats} -> {out_dir}", flush=True)
        return 0

    t0 = time.perf_counter()
    en_map = _load_jsonl_map(en_fp)
    de_map = _load_jsonl_map(de_fp)
    if args.pass_only in ("both", "en"):
        en_map = run_pass_en(blocks, en_fp, provider=args.provider, model=model, workers=args.workers, tracker=tracker)
    if args.pass_only in ("both", "de"):
        de_map = run_pass_de(blocks, de_fp, provider=args.provider, model=model, workers=args.workers, tracker=tracker)

    stats = export_all(blocks, en_map, de_map, out_dir, provider=args.provider, model=model)
    dt_m = (time.perf_counter() - t0) / 60.0
    print(f"\n=== LUDWIG V. ENRICHMENT COMPLETE in {dt_m:.2f}m ===\n  Stats: {stats}\n  Usage: {tracker.summary()}\n  Output: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
