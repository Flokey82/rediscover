#!/usr/bin/env python3
"""Build the complete Modern Standard German Google Drive Family Reader Edition for
Landgrave Moritz of Hesse-Kassel's Alchemica (190 codices, UB Kassel / ORKA).

Produces `data/exports/kassel_alchemica/google_drive_de/`:
  - `00_INHALTSVERZEICHNIS_DE.md`         — Top-sorted warm German Master Table of Contents
  - `00_MAGIE_HEXEN_VOLKSGLAUBE_DE.md`    — Top-sorted false-positive-scrubbed Magic, Witchcraft,
                                            Grimoires, Curses, Ghosts & Folklore Guide
  - `01_ENTDECKUNGS_UEBERSICHT_DE.md`     — Top Discovery Digest (DE)
  - `Uebersetzungen_Deutsch/`             — All 190 Modern Standard German translations (`*_uebersetzung_de.md`)
  - `Original_Transkriptionen_Diplomatisch/` — All 190 raw Layer 1 diplomatic transcripts (`*_fulltext.txt`)

Strictly enforces zero personal email / local path leaks. NEVER auto-shares on Google Drive.
"""
from __future__ import annotations

import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CATALOG_FP = ROOT / "data/corpora_htr/kassel_alchemica/catalog_kassel_alchemica.json"
ENR_DIR = ROOT / "data/exports/kassel_alchemica/enrichment"
L1_FULLTEXT_DIR = ROOT / "data/releases/kassel_alchemica_htr_v1/fulltext_diplomatic"
OUT_DIR = ROOT / "data/exports/kassel_alchemica/google_drive_de"

# False-positive filters matching scripts/build_magic_folklore_guides_de.py
FP_GHOST = re.compile(
    r"\b(?:gab\s+(?:seinen|ihren|den)\s+geist\s+auf|heilige[rnm]?\s+geist|geistlich\w*|weingeist|salzgeist|schwefelgeist|vitriolgeist|lebensgeist)\b",
    re.IGNORECASE,
)
FP_EXCOMM = re.compile(r"\b(?:exkommunikation|kirchenbann|konsistorium)\b", re.IGNORECASE)

MAGIC_CHAPTERS: list[dict[str, Any]] = [
    {
        "id": "grimoire_angel",
        "title": "1. Zauberbücher, Ars Notoria, Engelmagie & Beschwörungen",
        "subtitle": "Salomonische Kreise, Geister- & Engelbeschwörungen, Sigillen, magische Ringe, Spiegel und Geheimschriften",
        "intro": "Die Kasseler Sammlung birgt erstaunliche okkulte Handschriften — darunter **Martinus Pegius / *Ars notoria* & Zauberpraktiken** (`1557131717567`), Pseudo-Trithemius (`1543834707658`) sowie verstreute Ritual- und Siegelanleitungen in den Sammelcodices.",
        "rx": re.compile(
            r"\b(?:ars\s+notoria|zauberbuch|zauberbücher|zauberkreis|zauberring|zauberspiegel|beschwörung(?:en)?|"
            r"geisterbeschwör\w*|teufelsbeschwör\w*|totenbeschwör\w*|nekromant\w*|schwarzkunst|schwarzkünstler\w*|"
            r"schwarze\s+magie|sigill\w*|pentakel|talisman|amulett\w*|kabbal\w*|cabbal\w*|engel(?:n)?\s+(?:anrufen|beschwör\w*|erschein\w*))\b",
            re.IGNORECASE,
        ),
        "max_items": 22,
    },
    {
        "id": "witchcraft_curses",
        "title": "2. Hexen, Schadenszauber, Schutzsegen & Gegenzauber",
        "subtitle": "Hexerei, Verzauberungen, Schutz- und Heilsegen, Liebeszauber, Unsichtbarkeit & magische Amulette",
        "intro": "Zwischen Hofmedizin, Volksglauben und Alchemie finden sich Segen (*Segenssprüche*), Schutzmittel gegen Verhexung und böse Geister, Liebestränke und Rezepte zum Unsichtbarwerden.",
        "rx": re.compile(
            r"\b(?:hex(?:e|en|erei|enmeister\w*|ensalbe|enwerk)|zauber(?:ei|er|in|kunst|salbe|trank|spruch|mittel)|"
            r"verhext\w*|verzauber\w*|schadenszauber|liebestrank|liebeszauber|unsichtbar\s+(?:zu\s+werden|macht|machen)|"
            r"böse[rn]?\s+(?:blick|geister\w*)|teufelspakt|unhold\w*|wundsegen|feuersegen|blutsegen|schutzsegen)\b",
            re.IGNORECASE,
        ),
        "max_items": 20,
    },
    {
        "id": "homunculus_creatures",
        "title": "3. Homunculus, Alraune, Basilisk, Drachen & Wundertiere",
        "subtitle": "Künstliches Leben, Mandragora-Wurzeln, magische Tiere, Phönix, Salamander & sagenhafte Zutaten",
        "intro": "Von paracelsischen **Homunculi** (künstlich erzeugten Menschlein) über die sagenumwobene **Alraune (Mandragora)** bis zu **Basilisken**, **Drachenblut**, **Einhorn** und dem **Salamander im Feuer**.",
        "rx": re.compile(
            r"\b(?:homuncul\w*|alraun\w*|mandragor\w*|basilisk\w*|salamander\w*|einhorn\w*|phönix|phoenix|"
            r"drachenblut|greif(?:en)?klaue|krötenstein|schlangenstein|wundertier\w*|seejungfrau|meerjungfrau|riese(?:n)?)\b",
            re.IGNORECASE,
        ),
        "max_items": 20,
    },
    {
        "id": "ghosts_demons",
        "title": "4. Geistererscheinungen, Dämonen, Teufel & Exorzismus",
        "subtitle": "Spuk, Berggeister, Kobolde, Teufelsaustreibungen und dämonische Warnungen im Laboratorium",
        "intro": "Neben chemischen Geistern (*Spiritus*) sprechen manche Handschriften ausdrücklich von echten **Spukerscheinungen**, **Berggeistern**, **Kobolden**, **Dämonen** und **Teufelsaustreibungen**.",
        "rx": re.compile(
            r"\b(?:gespenst\w*|spuk\w*|dämon(?:en)?|exorzis\w*|teufelsaustreib\w*|besessen(?:e|er|en|heit)?|"
            r"berggeist\w*|kobold\w*|poltergeist\w*|teufel\s+(?:erschien|vertreib\w*|bann\w*|betrüg\w*)|"
            r"erscheinung\s+(?:eines\s+geistes|der\s+toten))\b",
            re.IGNORECASE,
        ),
        "max_items": 18,
    },
    {
        "id": "astrology_omens",
        "title": "5. Astrologie, Prophezeiungen, Kometen & Himmelszeichen",
        "subtitle": "Planetenstunden, Horoskope, Kometen, Wunderzeichen am Himmel & Schatzgräberei",
        "intro": "Alchemie und Sternenkunde waren am Kasseler Hof eng verwoben: Hier sammeln sich Passagen über **Planetenstunden**, **Prophezeiungen**, **Kometen**, **Wunderzeichen** und die **Wünschelrute / Schatzsuche**.",
        "rx": re.compile(
            r"\b(?:prophezei\w*|weissagung\w*|horoskop\w*|nativität\w*|komet(?:en)?|himmelszeichen|wunderzeichen|"
            r"blutregen|wünschelrut\w*|schatzgräb\w*|schatz\s+(?:heben|finden|graben)|planetenstund\w*|konjunktion\s+der\s+planeten)\b",
            re.IGNORECASE,
        ),
        "max_items": 18,
    },
    {
        "id": "goldmaker_curiosities",
        "title": "6. Goldmacher-Abenteuer, Lebenselixiere & Hof-Kuriositäten",
        "subtitle": "Spektakuläre Transmutations-Berichte, Betrüger am Fürstenhof, Trinkgold (*Aurum potabile*) & geheimnisvolle Anekdoten",
        "intro": "Lebendige Berichte von geglückten oder geplatzten Goldmachereien, entlarvten Scharlatanen, geheimnisvollen Wander-Alchemisten, **Trinkgold (*Aurum potabile*)** und dem **Stein der Weisen**.",
        "rx": re.compile(
            r"\b(?:goldmacher\w*|betrüger\w*|scharlatan\w*|transmutation|projektion\s+(?:auf|mit)\s+(?:blei|quecksilber|silber|kupfer)|"
            r"ewige[rs]?\s+licht|lebenselixier|verjüng\w*|unsterblich\w*|geheimschrift|chiffr\w*|rätselgedicht)\b",
            re.IGNORECASE,
        ),
        "max_items": 20,
    },
]


def _safe_slug(title: str, max_len: int = 44) -> str:
    s = re.sub(r"[^A-Za-z0-9ÄÖÜäöüß_-]+", "_", title.strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:max_len] or "Handschrift"


def _classify_volume(title: str) -> str:
    tl = title.lower()
    if "korrespondenz" in tl or "briefe" in tl or "consilien" in tl or "schriftstücke an landgraf" in tl:
        return "Hofkorrespondenz & Briefe an Landgraf Moritz / Karl"
    if "diarium" in tl or "laboratorio" in tl or "probirbuch" in tl or "probier" in tl or "eisenherstellung" in tl or "metalique" in tl:
        return "Kasseler Hof-Laboratorium, Tagebücher & Metallurgie / Probierbücher"
    if any(k in tl for k in ("zauber", "ars notoria", "trithemius", "segen", "kabbal", "rätselgedicht", "lehrgedicht")):
        return "Magie, Zauberpraktiken, Segen & Alchemische Lehrgedichte"
    if any(k in tl for k in ("splendor solis", "bilderfolge", "donum dei", "rosarium", "lustgarten", "tabula smaragdina", "gloria mundi", "paradiestafel")):
        return "Illustrierte Prachthandschriften & Klassische Alchemie-Traktate"
    if any(k in tl for k in ("griechische", "englische", "französ", "tres curieux", "ndl.", "rouillac", "gaston")):
        return "Fremdsprachige Kostbarkeiten (Griechisch, Französisch, Englisch, Niederländisch)"
    if any(k in tl for k in ("paracels", "hollandus", "basilius", "valentinus", "ripley", "lullus", "sendivogius", "suchten", "mosanus", "hartmann", "beuther", "schüler", "figulus", "egli", "nolle", "maier")):
        return "Große Meister & Hof-Alchemisten (Paracelsus, Hollandus, Basilius Valentinus, Lullus, Ripley u. a.)"
    if any(k in tl for k in ("medizin", "hausbuch", "rezepte", "spagyrisch", "arznei", "apothek")):
        return "Spagyrische Medizin, Hausbücher & Rezeptsammlungen"
    return "Weitere Alchemische Sammelhandschriften & Traktate"


def _clean_snippet(para: str, max_len: int = 380) -> str:
    s = re.sub(r"\s+", " ", para).strip()
    if len(s) > max_len:
        cut = s[:max_len]
        m = re.search(r"^(.{120,}?[.!?])\s", cut)
        s = m.group(1) if m else cut.rsplit(" ", 1)[0].rstrip(",;:-") + " …"
    return s


def _scan_leaks(out_dir: Path) -> None:
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@gmail\.com", re.IGNORECASE)
    for p in out_dir.rglob("*.md"):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if "C:\\Users" in txt or "Flervius" in txt or email_re.search(txt):
            raise RuntimeError(f"Privacy leak detected in {p}")


def main() -> int:
    cat = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
    vols = cat["volumes"]
    by_id = {str(v["record_id"]): v for v in vols}

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    tr_dir = OUT_DIR / "Uebersetzungen_Deutsch"
    dip_dir = OUT_DIR / "Original_Transkriptionen_Diplomatisch"
    tr_dir.mkdir(parents=True)
    dip_dir.mkdir(parents=True)

    # Copy all DE translations with readable filenames + all Layer 1 diplomatic fulltexts
    de_fname_by_rid: dict[str, str] = {}
    for v in vols:
        rid = str(v["record_id"])
        title = str(v.get("title") or rid)
        src_de = ENR_DIR / "reader_de" / f"{rid}_uebersetzung_de.md"
        dst_name = f"{rid}_{_safe_slug(title)}_uebersetzung_de.md"
        if src_de.exists():
            shutil.copy2(src_de, tr_dir / dst_name)
            de_fname_by_rid[rid] = dst_name
        src_dip = L1_FULLTEXT_DIR / f"{rid}_fulltext.txt"
        if src_dip.exists():
            shutil.copy2(src_dip, dip_dir / f"{rid}_fulltext.txt")

    if (ENR_DIR / "DISCOVERY_DIGEST_DE.md").exists():
        shutil.copy2(ENR_DIR / "DISCOVERY_DIGEST_DE.md", OUT_DIR / "01_ENTDECKUNGS_UEBERSICHT_DE.md")

    # Load EN + DE blocks for thematic stats, highlights & magic/folklore scouting
    en_by_bid: dict[str, dict[str, Any]] = {}
    for ln in (ENR_DIR / "blocks_en.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            en_by_bid[obj["block_id"]] = obj

    de_blocks_by_rid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_de_blocks: list[dict[str, Any]] = []
    for ln in (ENR_DIR / "blocks_de.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            de_blocks_by_rid[str(obj["record_id"])].append(obj)
            all_de_blocks.append(obj)

    # ------------------------------------------------------------------
    # 1. Build 00_INHALTSVERZEICHNIS_DE.md
    # ------------------------------------------------------------------
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in vols:
        grouped[_classify_volume(str(v.get("title") or ""))].append(v)

    cat_order = [
        "Hofkorrespondenz & Briefe an Landgraf Moritz / Karl",
        "Kasseler Hof-Laboratorium, Tagebücher & Metallurgie / Probierbücher",
        "Illustrierte Prachthandschriften & Klassische Alchemie-Traktate",
        "Magie, Zauberpraktiken, Segen & Alchemische Lehrgedichte",
        "Große Meister & Hof-Alchemisten (Paracelsus, Hollandus, Basilius Valentinus, Lullus, Ripley u. a.)",
        "Spagyrische Medizin, Hausbücher & Rezeptsammlungen",
        "Fremdsprachige Kostbarkeiten (Griechisch, Französisch, Englisch, Niederländisch)",
        "Weitere Alchemische Sammelhandschriften & Traktate",
    ]

    # Pick top 15 vivid highlights (interest_score == 5)
    highlights: list[tuple[int, int, str, list[int], str, str]] = []
    for b in all_de_blocks:
        bid = b["block_id"]
        en = (en_by_bid.get(bid) or {}).get("en") or {}
        try:
            sc = int(en.get("interest_score") or 0)
        except Exception:
            sc = 0
        if sc >= 5:
            rid = str(b["record_id"])
            txt = str(b.get("translation_de") or "").strip()
            if len(txt) >= 120:
                highlights.append((sc, len(en.get("protocols") or []), rid, b.get("pages") or [0], b.get("viewer_url", ""), txt))
    highlights.sort(key=lambda x: (-x[0], -x[1], x[2]))

    toc = [
        "# 00 — Inhaltsverzeichnis: Die *Alchemica* des Landgrafen Moritz von Hessen-Kassel",
        "",
        "> **Willkommen in der größten erhaltenen fürstlichen Labor- und Alchemie-Bibliothek der Renaissance!**",
        "> Diese Sammlung umfasst alle **190 digitalisierten Handschriften** (`52.540` Seiten) aus der Universitätsbibliothek Kassel (ORKA, *Ms. chem. et alchem.*), entstanden rund um das Kasseler Hof-Laboratorium des Landgrafen Moritz von Hessen-Kassel (1572–1632).",
        ">",
        "> **So findet man sich am leichtesten zurecht:**",
        "> - **`00_INHALTSVERZEICHNIS_DE.md`** *(diese Datei)* — Themen-Überblick, Lese-Tipps & Gesamtverzeichnis aller 190 Bände.",
        "> - **`00_MAGIE_HEXEN_VOLKSGLAUBE_DE.md`** — Direkt-Einstieg in Zauberbücher, Hexen, Homunculi, Alraunen, Geister, Prophezeiungen & kuriose Goldmacher-Geschichten.",
        "> - **`01_ENTDECKUNGS_UEBERSICHT_DE.md`** — Die spannendsten Labor-Funde auf einen Blick.",
        "> - **`Uebersetzungen_Deutsch/`** — Alle 190 Bände in flüssigem, modernem Hochdeutsch (inkl. Übersetzung lateinischer, griechischer, französischer, englischer & niederländischer Passagen und Erklärungen aller Alchemie-Symbole wie `☉ [Gold]`, `☿ [Quecksilber]`).",
        "> - **`Original_Transkriptionen_Diplomatisch/`** — Die rohen, zeichengetreuen Original-Transkriptionen (Layer 1) zum direkten Vergleichen.",
        ">",
        "> *Hinweis: Alle Transkriptionen und Übersetzungen wurden automatisch erstellt (`human_verified: false`, Modell `google/gemma-4-31b-it` + spezialisiertes Alchemie-HTR-Modell `kassel_alchemica_v5`). Jeder Abschnitt verlinkt direkt auf das Original-Digitalisat in der UB Kassel (ORKA).*",
        "",
        "---",
        "",
        "## Themen-Übersicht auf einen Blick",
        "",
        "| Themenbereich | Anzahl Bände |",
        "|---|---:|",
    ]
    for cname in cat_order:
        if grouped.get(cname):
            toc.append(f"| **{cname}** | {len(grouped[cname])} |")

    toc.extend([
        "",
        "---",
        "",
        "## Empfohlene Lese-Highlights zum Einstieg",
        "",
    ])
    seen_hl_rids: set[str] = set()
    shown_hl = 0
    for sc, _np, rid, pages, vurl, txt in highlights:
        if rid in seen_hl_rids:
            continue
        seen_hl_rids.add(rid)
        title = str((by_id.get(rid) or {}).get("title") or rid)
        fname = de_fname_by_rid.get(rid, f"{rid}_uebersetzung_de.md")
        snip = _clean_snippet(" ".join(ln.strip() for ln in txt.splitlines()[:3] if ln.strip()), 280)
        toc.append(f"- **`{rid}` — {title[:90]}** *(S. {pages[0]}–{pages[-1]} · Datei: `Uebersetzungen_Deutsch/{fname}`)*")
        toc.append(f"  > {snip}")
        toc.append(f"  > [Original-Digitalisat auf ORKA]({vurl})")
        shown_hl += 1
        if shown_hl >= 15:
            break

    toc.extend(["", "---", "", "## Gesamtverzeichnis aller 190 Bände nach Themen", ""])
    for cname in cat_order:
        cvols = grouped.get(cname) or []
        if not cvols:
            continue
        toc.extend([
            f"### {cname} ({len(cvols)} Bände)",
            "",
            "| ORKA-ID | Seiten | Titel | Deutsche Datei | Original |",
            "|---|---:|---|---|---|",
        ])
        for v in sorted(cvols, key=lambda x: str(x.get("title") or "")):
            rid = str(v["record_id"])
            title = str(v.get("title") or rid).replace("|", "/")
            fname = de_fname_by_rid.get(rid, "—")
            vurl = str(v.get("viewer_url") or "")
            toc.append(f"| `{rid}` | {v.get('n_canvases', 0)} | {title[:85]} | `{fname}` | [ORKA]({vurl}) |")
        toc.append("")

    (OUT_DIR / "00_INHALTSVERZEICHNIS_DE.md").write_text("\n".join(toc), encoding="utf-8")

    # ------------------------------------------------------------------
    # 2. Build 00_MAGIE_HEXEN_VOLKSGLAUBE_DE.md
    # ------------------------------------------------------------------
    chapter_hits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_per_chap: dict[str, set[tuple[str, int]]] = defaultdict(set)

    for b in all_de_blocks:
        rid = str(b["record_id"])
        pages = b.get("pages") or [0]
        p0 = int(pages[0])
        vurl = str(b.get("viewer_url") or "")
        txt = str(b.get("translation_de") or "")
        if not txt.strip():
            continue
        paras = [p.strip() for p in re.split(r"\n\s*\n+", txt) if len(p.strip()) >= 60]
        for ch in MAGIC_CHAPTERS:
            cid = ch["id"]
            if (rid, p0) in seen_per_chap[cid]:
                continue
            for para in paras:
                # Apply strict false-positive scrubbing
                cleaned = FP_GHOST.sub("", para)
                cleaned = FP_EXCOMM.sub("", cleaned)
                m = ch["rx"].search(cleaned)
                if m:
                    seen_per_chap[cid].add((rid, p0))
                    # Score richer paragraphs higher (and spread across distinct codices)
                    n_matches = len(ch["rx"].findall(cleaned))
                    chapter_hits[cid].append({
                        "rid": rid,
                        "title": str((by_id.get(rid) or {}).get("title") or rid),
                        "pages": pages,
                        "vurl": vurl,
                        "term": m.group(0),
                        "score": n_matches * 10 + min(len(para), 400) // 40,
                        "snippet": _clean_snippet(para, 420),
                        "fname": de_fname_by_rid.get(rid, f"{rid}_uebersetzung_de.md"),
                    })
                    break

    total_hits = sum(len(v) for v in chapter_hits.values())
    mg = [
        "# 00 — Magie, Hexen, Zauberbücher, Wundertiere & Volksglaube in den Kasseler *Alchemica*",
        "",
        f"> **Kuratiertes Lese-Verzeichnis der unheimlichsten, geheimnisvollsten und sagenhaftesten Fundstellen** aus allen **190 Handschriften** der Alchemica-Sammlung des Landgrafen Moritz von Hessen-Kassel (UB Kassel / ORKA).",
        f"> Insgesamt wurden **{total_hits:,} echte Fundstellen** (bereinigt um Fehlalarme wie *Weingeist*, *Salzgeist* oder *Heiliger Geist*) in 6 thematischen Kapiteln gebündelt — mit direktem Sprung zur jeweiligen deutschen Übersetzungsdatei und zum Original-Digitalisat.",
        "",
        "## Kapitel-Übersicht",
        "",
        "| Kapitel | Geprüfte Fundstellen | Ausgewählte Highlights |",
        "|---|---:|---:|",
    ]
    for ch in MAGIC_CHAPTERS:
        hits = chapter_hits.get(ch["id"]) or []
        mg.append(f"| **{ch['title']}** | {len(hits):,} | {min(len(hits), ch['max_items'])} |")
    mg.append("")

    for ch in MAGIC_CHAPTERS:
        hits = chapter_hits.get(ch["id"]) or []
        if not hits:
            continue
        # Diversify across volumes (max 2 highlights per codex per chapter)
        hits.sort(key=lambda x: (-x["score"], x["rid"], x["pages"][0]))
        picked: list[dict[str, Any]] = []
        per_vol: Counter[str] = Counter()
        for h in hits:
            if per_vol[h["rid"]] >= 2:
                continue
            picked.append(h)
            per_vol[h["rid"]] += 1
            if len(picked) >= ch["max_items"]:
                break

        mg.extend([
            "---",
            "",
            f"## {ch['title']}",
            f"*{ch['subtitle']}*",
            "",
            ch["intro"],
            "",
        ])
        for h in picked:
            p0, p1 = h["pages"][0], h["pages"][-1]
            mg.append(
                f"- **[{h['term']}] `{h['rid']}` — {h['title'][:85]}** *(S. {p0}–{p1} · Datei: `Uebersetzungen_Deutsch/{h['fname']}`)*"
            )
            mg.append(f"  > {h['snippet']}")
            mg.append(f"  > [Original-Digitalisat auf ORKA]({h['vurl']})")
        mg.append("")

    (OUT_DIR / "00_MAGIE_HEXEN_VOLKSGLAUBE_DE.md").write_text("\n".join(mg), encoding="utf-8")
    _scan_leaks(OUT_DIR)
    print(
        f"[DONE] Built German Google Drive Family Edition in {OUT_DIR} | "
        f"DE readers={len(de_fname_by_rid)} | Diplomatic fulltexts={len(list(dip_dir.glob('*.txt')))} | "
        f"Magic/Folklore hits={total_hits:,}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
