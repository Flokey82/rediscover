#!/usr/bin/env python3
"""Generate warm, reader-friendly German Master Table of Contents (`00_INHALTSVERZEICHNIS_DE.md`)
for Rediscover Google Drive family/reader folders so readers never have to hunt across
multiple volume files to find what interests them.

Prefix `00_` guarantees the master index always sorts right at the top of every Google Drive folder.

Usage:
  .venv\\Scripts\\python.exe scripts/build_drive_inhaltsverzeichnis_de.py --collection bavarikon
  .venv\\Scripts\\python.exe scripts/build_drive_inhaltsverzeichnis_de.py --collection ludwig
  .venv\\Scripts\\python.exe scripts/build_drive_inhaltsverzeichnis_de.py --collection all
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BODY_SYSTEM_DE = {
    "dermatology_wounds": "Wunden, Salben & Haut",
    "internal_gi": "Magen, Darm & Innere Leiden",
    "gastrointestinal": "Magen, Darm & Innere Leiden",
    "general": "Allgemeine Hausmittel & Heilwässer",
    "musculoskeletal": "Gelenke, Glieder & Knochen",
    "neurology": "Kopf, Nerven & Schwindel",
    "ophthalmology": "Augenheilkunde",
    "respiratory": "Brust, Lunge & Husten",
    "fever_plague": "Fieber & Pestmittel",
    "gynecology": "Frauenheilkunde & Geburtshilfe",
    "alchemy_craft": "Alchemie, Destillation & Handwerk",
    "veterinary": "Tierheilkunde (Pferde & Vieh)",
    "endocrinology": "Stoffwechsel & Drüsen",
}

BAV_TAG_DE = {
    "rebellion": "Bauernaufstand & Rebellion",
    "military": "Militär & Besatzung",
    "violence": "Raufereien & Gewalt",
    "brawl": "Wirtshaus- & Raufhändel",
    "insult": "Beleidigungen & Ehrenhändel",
    "defamation": "Verleumdung & Injurien",
    "debt": "Schulden & Geldstreit",
    "property": "Hof, Grund & Eigentum",
    "inheritance": "Erbschaft & Hofübergabe",
    "tax": "Steuern & Abgaben",
    "food_fraud": "Bäcker, Brauer & Marktbetrug",
    "tavern": "Wirtshaus & Nachtruhe",
    "theft": "Diebstahl & Plünderung",
    "trial": "Verhör & Gerichtsprozess",
    "council": "Stadtrat & Gemeindeordnung",
    "marriage": "Ehe, Familie & Sitte",
    "religion": "Kirche & Religion",
}


def _extract_de_heading_and_snippet(text: str, max_snippet: int = 190) -> tuple[str, str]:
    """Pull the clean German bold heading (first line) and a crisp 1-sentence preview."""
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
    body = " ".join(body_lines)
    body = re.sub(r"\s+", " ", body).strip()
    body = re.sub(r"\*\*([^*]+)\*\*", r"\1", body)
    if len(body) > max_snippet:
        cut = body[:max_snippet]
        # Prefer ending cleanly at sentence or word boundary
        m = re.search(r"^(.{80,}?[.!?])\s", cut)
        if m:
            body = m.group(1)
        else:
            body = cut.rsplit(" ", 1)[0].rstrip(",;:-") + " …"
    return heading, body


def build_bavarikon_index(enr_subdir: str = "enrichment_v2_31b") -> Path:
    base = ROOT / "data/exports/bavarikon_rural_courts" / enr_subdir
    if not base.exists():
        base = ROOT / "data/exports/bavarikon_rural_courts/enrichment"
    gd_dir = base / "google_drive_de"
    cases_fp = base / "cases.jsonl"
    rows = [json.loads(ln) for ln in cases_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_rows_de = f"{len(rows):,}".replace(",", ".")

    BOOK_META = {
        1: (
            "01_Wasserburg_Wendelbuecher_1598_1612_uebersetzung_de.md",
            "01_wasserburg_wendelbuecher_1598_1612_fulltext.txt",
            "Wasserburg am Inn — Wendelbücher des Stadtgerichts (1598–1612)",
            "Straf- und Bußgeldregister voller lebendigem Kleinstadt-Alltag: Wirtshausraufereien, derbe Beleidigungen, Nachtruhe-Verstöße, unredliche Bäcker und Brauer sowie handfeste Nachbarschaftsstreite.",
        ),
        2: (
            "02_Brandstetten_Verhoerprotokoll_1762_1799_uebersetzung_de.md",
            "02_brandstetten_verhoer_1762_1799_fulltext.txt",
            "Hofmark Brandstetten — Brief- und Verhörprotokoll (1762–1799)",
            "37 Jahre Dorfgericht in einer kleinen Hofmark nahe Wasserburg/Edling: Hofübergaben, Heiratsverträge, Schuldenklagen, Erbstreitigkeiten und Nachbarschaftsverhöre.",
        ),
        3: (
            "03_Wasserburg_Ratsprotokoll_1620_uebersetzung_de.md",
            "03_wasserburg_ratsprotokoll_1620_fulltext.txt",
            "Wasserburg am Inn — Ratsprotokoll des Jahres 1620",
            "Ein komplettes Sitzungsjahr des Wasserburger Stadtrats genau zu Beginn des Dreißigjährigen Krieges — wo bürgerliche Alltagssorgen und Handwerksstreite auf nervöse Kriegsmeldungen und Truppendurchzüge treffen.",
        ),
        4: (
            "04_Thum_gegen_Froehlich_1620_uebersetzung_de.md",
            "04_thum_vs_froehlich_1620_fulltext.txt",
            "Christoph Thum gegen Hans Fröhlich wegen Beleidigung (1620)",
            "Eine herrliche, in sich geschlossene 34-seitige Einzelakte rund um einen hartnäckigen ländlichen Ehren- und Beleidigungsprozess zweier Nachbarn.",
        ),
        5: (
            "05_Bauernaufstand_Teile2_3_1705_1719_uebersetzung_de.md",
            "05_bauernaufstand_1705_1706_fulltext.txt",
            "Bairischer Bauernaufstand 1705/06 — Teile 2 & 3 (Akten 1706–1719 & Verhöre)",
            "Die dramatischen Augenzeugenberichte, Verhörprotokolle und Todesurteile nach der Sendlinger Mordweihnacht und dem Kampf um Braunau, Burghausen und Aidenbach.",
        ),
        6: (
            "06_Bauernaufstand_Teil1_1705_uebersetzung_de.md",
            "06_bauernaufstand_teil1_1705_fulltext.txt",
            "Bairischer Bauernaufstand 1705/06 — Teil 1 (Akten des Jahres 1705)",
            "Der Beginn des Aufstands im Herbst und Winter 1705: Hilferufe erschrockener Beamter, Plünderungen, Aufrufe der Bauern, Belagerungen und das Braunauer Parlament.",
        ),
    }

    by_book: dict[int, list[dict]] = collections.defaultdict(list)
    tag_books: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in rows:
        b = int(r.get("book_num") or 0)
        by_book[b].append(r)
        en = r.get("en") or {}
        for tg in (en.get("tags") or []):
            t = str(tg).strip().lower()
            if t:
                tag_books[t][b] += 1

    out: list[str] = [
        "# Inhaltsverzeichnis & Lese-Wegweiser",
        "## Bayerische Dorfgerichte, Ratsprotokolle & Bauernaufstand (1598–1799)",
        "",
        f"Willkommen! Dieses Inhaltsverzeichnis gibt dir einen schnellen Überblick über **alle 6 Bände** in diesem Ordner (insgesamt **{n_rows_de} übersetzte Abschnitte** aus über **2.000 historischen Seiten**, neu übertragen mit dem großen dichten Sprachmodell `google/gemma-4-31b-it`), damit du direkt dort einsteigen kannst, was dich am meisten interessiert — ohne alle Dateien einzeln durchsuchen zu müssen.",
        "",
        "> **Tipp für den Einstieg:** Wenn du erst einmal gemütlich schmökern willst, öffne zuerst **`00_Kleinstadt_Chaos_Highlights_DE.md`** — dort sind die spannendsten und kuriosesten Geschichten aus allen 6 Bänden schon handverlesen gesammelt.",
        "> **Original-Handschriften:** Im Unterordner **`Original_Transkriptionen_Diplomatisch/`** findest du zu jedem Band auch die ungekürzte diplomatische Original-Transkription (genau wie es in der Handschrift steht), und jeder Eintrag enthält einen direkten Link zum kostenlosen Scan bei *bavarikon*.",
        "",
        "---",
        "",
        "## Alle Dateien in diesem Ordner auf einen Blick",
        "",
        "| Datei im Ordner | Inhalt & Zeitraum | Abschnitte | Original-Transkription (Unterordner) |",
        "|---|---|---:|---|",
        "| **`00_INHALTSVERZEICHNIS_DE.md`** | *Diese Übersichtsdatei* — Wegweiser & Zusammenfassungen aller 6 Bände | — | — |",
        "| **`00_Kleinstadt_Chaos_Highlights_DE.md`** | Best-of: die spannendsten, kuriosesten & dramatischsten Fälle aus allen Bänden | Auswahl | — |",
    ]

    for b in range(1, 7):
        fn_de, fn_orig, title, _ = BOOK_META[b]
        n_blk = len(by_book.get(b, []))
        out.append(f"| **`{fn_de}`** | {title} | {n_blk} | `Original_Transkriptionen_Diplomatisch/{fn_orig}` |")

    out.extend([
        "",
        "---",
        "",
        "## Themen-Wegweiser: Wo finde ich was?",
        "",
        "| Thema | Am meisten zu finden in … |",
        "|---|---|",
        "| **Wirtshausraufereien, Beleidigungen & Kleinstadt-Klatsch** | **Band 1** (`01_Wasserburg_Wendelbuecher…`) & **Band 4** (`04_Thum_gegen_Froehlich…`) |",
        "| **Dorf-Alltag, Hofübergaben, Hochzeiten & Schulden** | **Band 2** (`02_Brandstetten_Verhoerprotokoll…`) |",
        "| **Stadtrat, Handwerker & Ausbruch des Dreißigjährigen Krieges (1620)** | **Band 3** (`03_Wasserburg_Ratsprotokoll_1620…`) |",
        "| **Einzelner Nachbarschafts-Beleidigungsprozess (kompakt zum Durchlesen)** | **Band 4** (`04_Thum_gegen_Froehlich_1620…`, nur 13 Abschnitte!) |",
        "| **Ausbruch des Bauernaufstands 1705, Überfälle & Braunauer Parlament** | **Band 6** (`06_Bauernaufstand_Teil1_1705…`) |",
        "| **Sendlinger Mordweihnacht, Kämpfe, Verhöre & Urteile (1706–1719)** | **Band 5** (`05_Bauernaufstand_Teile2_3_1705_1719…`) |",
        "",
        "---",
        "",
        "## Die 6 Bände im Detail (mit Kurz-Zusammenfassungen & Lese-Tipps)",
        "",
    ])

    for b in range(1, 7):
        fn_de, fn_orig, title, summary = BOOK_META[b]
        brows = by_book.get(b, [])
        pages = [int(r.get("page_start") or 0) for r in brows if r.get("page_start")]
        p_end = [int(r.get("page_end") or 0) for r in brows if r.get("page_end")]
        span = f"S. {min(pages)}–{max(p_end)}" if pages and p_end else ""
        # Top places in book (normalize English "Munich" -> "München")
        pl_cnt = collections.Counter()
        for r in brows:
            for pl in ((r.get("en") or {}).get("places") or []):
                p_s = str(pl).strip()
                if p_s.lower() == "munich":
                    p_s = "München"
                if p_s and len(p_s) > 2:
                    pl_cnt[p_s] += 1
        top_places = ", ".join(p for p, _ in pl_cnt.most_common(6))

        out.append(f"### Band {b}: {title}")
        out.append(f"- **Datei:** `{fn_de}` ({len(brows)} Abschnitte, {span})")
        out.append(f"- **Worum es geht:** {summary}")
        if top_places:
            out.append(f"- **Häufig genannte Orte:** {top_places}")
        out.append("- **Ausgewählte Highlights zum direkten Nachschlagen:**")

        # Pick top 5-6 highest drama_score entries with clean German headings
        ranked = sorted(
            brows,
            key=lambda r: (int((r.get("en") or {}).get("drama_score") or 0), len(r.get("translation_de") or "")),
            reverse=True,
        )
        picked = 0
        seen_h = set()
        for r in ranked:
            h, snip = _extract_de_heading_and_snippet(r.get("translation_de") or "", max_snippet=160)
            if not h or h.lower() in seen_h or len(snip) < 40:
                continue
            seen_h.add(h.lower())
            ps = r.get("page_start")
            url = r.get("bavarikon_url") or ""
            link = f" ([Original-Scan]({url}))" if url else ""
            out.append(f"  - **S. {ps} — {h}:** {snip}{link}")
            picked += 1
            if picked >= 6:
                break
        out.append("")

    out.extend([
        "---",
        "*Erstellt mit Rediscover (maschinelle Handschriftenerkennung + moderne deutsche KI-Übertragung, `human_verified: false`). Die historischen Original-Scans sind Public Domain bei bavarikon.*",
    ])

    dst = gd_dir / "00_INHALTSVERZEICHNIS_DE.md"
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"[BAVARIKON] Wrote {dst} ({dst.stat().st_size/1024:.1f} KB)")
    return dst


def build_ludwig_index() -> Path:
    base = ROOT / "data/exports/ludwig_v_medizin_cpg261_272/enrichment"
    reader_de = base / "reader_de"
    blocks = [json.loads(ln) for ln in (base / "blocks_de.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    recipes = [json.loads(ln) for ln in (base / "recipes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    blocks_by_cod: dict[int, list[dict]] = collections.defaultdict(list)
    for b in blocks:
        blocks_by_cod[int(b["cod"])].append(b)

    rec_by_cod: dict[int, list[dict]] = collections.defaultdict(list)
    sys_by_cod: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in recipes:
        c = int(r["cod"])
        rec_by_cod[c].append(r)
        bs = str(r.get("body_system") or "general")
        bs_de = BODY_SYSTEM_DE.get(bs, "Allgemeine Hausmittel & Heilwässer")
        sys_by_cod[bs_de][c] += 1

    # Data-verified volume summaries matching actual per-volume chapters & body-system counts
    VOL_BLURBS = {
        261: "Auftaktband mit dem historischen Besitzvermerk (1554), einem großen **deutsch-lateinischen Kräuter-, Mineral- und Synonym-Glossar** (Perlen, Gold, Kräuter, Öle) sowie ausführlichen Heilpflanzen-Kapiteln (z. B. Petersilie, Wasserlinsen, Salbei, Polei-Minze).",
        262: "Vielseitige Sammlung zu **Heilwässern, Kräutern (z. B. Maulbeeren, Klapperrosenwasser), inneren Leiden, Wunden sowie Alchemie & Destillation** (56 Rezepte — die meisten alchemistischen Rezepte aller Bände, samt Tipps zur Wein-Konservierung mit Hopfen).",
        263: "Schwerpunkt auf **Wunden, Salben, Zähnen & Mundpflege, Steinen/Mineralien sowie Destillation & gebranntem Wein** (*„fünftes Wesen“ / Quintessenz* für Arme ohne große Kosten, 44 alchemistische Einträge).",
        264: "Das **größte Wundarzneibuch der gesamten Sammlung** (898 Wund- & Hautrezepte!): Blutstiller, Salben, Pflaster, Geschwür-Mittel und Knochenbrüche — voller namentlich genannter Barbiere und Wundärzte.",
        265: "Praxisnahe **Wund- und Hausmittel-Sammlung** (508 Wund- & Salbenrezepte) samt stärkender Mittel für Leber, Lunge und Milz sowie ausführlicher Kapitel über den berühmten **Theriak**.",
        266: "Zweitgrößter **Salben- und Hautband** (834 Rezepte): grüne Heilsalben, Zwiebel- und Lilienpflaster gegen Schwellungen, Geschwüre, Brandwunden und Entzündungen.",
        267: "Der **Gelenk-, Glieder- und Knochenband Nr. 1** (522 Rezepte!) — Mittel gegen Gicht, Zehen- und Gliederschmerzen, Zittern des Hauptes, Abszesse sowie **118 Fieber- und Pestmittel** und Heilbäder.",
        268: "Der **Lungen-, Brust- und Hustenband Nr. 1** (316 Atemwegs-Rezepte!) kombiniert mit **412 Magen- und Verdauungsmitteln** (z. B. Gewürznelken-Honigtrank, Lungenkraut, Alantwurzel gegen Appetitlosigkeit).",
        269: "Der **Magen-, Darm- und Frauenheilkunde-Band Nr. 1** (884 innere Leiden, 74 Frauenheilkunde!): Abführmittel, Harnstein-, Blasen- und Gallenstein-Rezepte sowie über 230 allgemeine Hausmittel.",
        270: "Spannende Mischung aus **Magen- und Steinmitteln (320), Frauenheilkunde (69), Aderlass- und Blutschau-Lehre**, Rezepten gegen Haarausfall sowie einem **astrologisch-medizinischen Kapitel über die zwölf Himmelszeichen**.",
        271: "Berühmt als **Augen- und Kopfband Nr. 1** (**612 Augenrezepte** und **500 Kopf- & Nervenrezepte!**) — von Edelstein- und Perlenpulvern über Rautensamen-Honig gegen Augenleiden bis zu Kopfverletzungen.",
        272: "Abschlussband mit **allgemeinen Heilwässern (265), Pest-Tränken & Schutzregeln gegen Seuchen (117)**, gebranntem Wein, Aderlass-Vorschriften, Ernährungsregeln und kühlenden Latwergen.",
    }

    def _de_num(n: int) -> str:
        return f"{n:,}".replace(",", ".")

    out: list[str] = [
        "# Inhaltsverzeichnis & Wegweiser durch alle 12 Bände",
        "## Kurfürst Ludwig V. von der Pfalz — *Zwölfbändiges Buch der Medizin* (Heidelberg, 1526–1544)",
        "",
        "Willkommen! Dieses gewaltige Renaissance-Arzneibuch umfasst **12 Bände** mit über **6.200 Handschriftenseiten**, **2.629 übersetzten Textabschnitten**, **13.004 einzelnen Rezepten** und **937 historischen Pflanzen- und Stoffnamen**. Damit du nicht blind in 12 dicken Dateien suchen musst, findest du hier einen klaren Wegweiser nach **Bänden** und nach **Themen**.",
        "",
        "> **Tipp für den Einstieg:** Starte am besten mit **`DISCOVERY_DIGEST_DE.md`** für ausgewählte Leseproben oder nutze direkt den **Themen-Wegweiser** unten, um zu deinem Wunschthema (z. B. *Augen*, *Kräuter-Glossar*, *Wundsalben*, *Pest-Tränke*) zu springen.",
        "> **Original-Handschriften:** Im Unterordner **`Original_Transkriptionen_Diplomatisch/`** liegen zu allen 12 Bänden die ungekürzten frühneuhochdeutschen Original-Transkriptionen (`cpg261_fulltext.txt` bis `cpg272_fulltext.txt`), und jede Abschnitts-Überschrift verlinkt direkt zur farbigen Originalseite bei der Universitätsbibliothek Heidelberg.",
        "",
        "---",
        "",
        "## Schnellübersicht aller 12 Bände im Ordner",
        "",
        "| Band | Datei (Modernes Deutsch) | Abschnitte | Rezepte | Wichtigste Schwerpunkte | Original-Transkription |",
        "|---|---|---:|---:|---|---|",
    ]

    for idx, cod in enumerate(range(261, 273), 1):
        bks = blocks_by_cod.get(cod, [])
        rcs = rec_by_cod.get(cod, [])
        sc = collections.Counter(BODY_SYSTEM_DE.get(str(r.get("body_system") or "general"), "Allgemeine Hausmittel") for r in rcs)
        top_sys = ", ".join(k for k, _ in sc.most_common(3))
        out.append(
            f"| **Band {idx}** (`cpg {cod}`) | `cpg{cod}_uebersetzung_de.md` | {len(bks)} | {_de_num(len(rcs))} | {top_sys} | `Original_Transkriptionen_Diplomatisch/cpg{cod}_fulltext.txt` |"
        )

    out.extend([
        "",
        "---",
        "",
        "## Themen- & Beschwerde-Wegweiser (Wo finde ich was?)",
        "",
        "| Thema / Körperbereich | Rezepte gesamt | Besonders ergiebige Bände (mit Rezeptzahl) |",
        "|---|---:|---|",
    ])
    for topic, cnt_map in sorted(sys_by_cod.items(), key=lambda kv: -sum(kv[1].values())):
        tot = sum(cnt_map.values())
        if tot < 10:
            continue
        top_vols = ", ".join(f"**Band {c-260}** (`cpg{c}`: {n})" for c, n in cnt_map.most_common(4))
        out.append(f"| **{topic}** | {_de_num(tot)} | {top_vols} |")

    out.extend([
        "",
        "---",
        "",
        "## Die 12 Bände im Detail (mit Kurz-Zusammenfassungen & Rezept-Beispielen)",
        "",
    ])

    for idx, cod in enumerate(range(261, 273), 1):
        bks = blocks_by_cod.get(cod, [])
        rcs = rec_by_cod.get(cod, [])
        sc = collections.Counter(BODY_SYSTEM_DE.get(str(r.get("body_system") or "general"), "Allgemeine Hausmittel") for r in rcs)
        top_sys_str = " · ".join(f"{k} ({n})" for k, n in sc.most_common(4))

        # Top named donors in this volume
        donors = collections.Counter()
        for r in rcs:
            d = str(r.get("donor_attribution") or r.get("donor_orig") or "").strip()
            if d and d.lower() not in ("none", "unknown", "null", "n/a", "anonymous", "unbekannt") and len(d) > 2:
                donors[d] += 1
        top_donors = ", ".join(f"{d} ({n})" for d, n in donors.most_common(5))

        out.append(f"### Band {idx} — `Cod. Pal. germ. {cod}` (`cpg{cod}_uebersetzung_de.md`)")
        out.append(f"- **Umfang:** {len(bks)} übersetzte Abschnitte · **{_de_num(len(rcs))} Einzelrezepte**")
        out.append(f"- **Überblick:** {VOL_BLURBS[cod]}")
        if top_sys_str:
            out.append(f"- **Themen-Verteilung:** {top_sys_str}")
        if top_donors:
            out.append(f"- **Häufigste Gewährsleute / Rezeptspender:** {top_donors}")
        out.append("- **Beispiel-Kapitel quer durch den Band (zum direkten Nachschlagen):**")

        # Sample 5 evenly-spaced readable blocks across the volume so mum sees the full arc!
        good_bks = []
        for b in bks:
            h, snip = _extract_de_heading_and_snippet(b.get("translation_de") or "", max_snippet=150)
            if h and len(h) >= 8 and len(snip) >= 40 and not h.lower().startswith("unleserlich"):
                good_bks.append((b, h, snip))
        if good_bks:
            step = max(1, len(good_bks) // 5)
            picks = [good_bks[i] for i in range(0, len(good_bks), step)][:5]
            for b, h, snip in picks:
                span = str(b.get("label_span") or "").replace("*", "∗")
                h_clean = h.replace("*", "∗")
                url = b.get("viewer_url") or ""
                link = f" ([UB Heidelberg]({url}))" if url else ""
                out.append(f"  - **Fol. {span} — {h_clean}:** {snip}{link}")
        out.append("")

    out.extend([
        "---",
        "*Erstellt mit Rediscover (maschinelle Handschriftenerkennung + moderne deutsche Übertragung mit `google/gemma-4-31b-it`, `human_verified: false`). Die historischen Original-Scans sind Public Domain (PDM 1.0) bei der Universitätsbibliothek Heidelberg.*",
    ])

    dst = reader_de / "00_INHALTSVERZEICHNIS_DE.md"
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"[LUDWIG V.] Wrote {dst} ({dst.stat().st_size/1024:.1f} KB)")
    return dst


GWALTHER_TOPIC_DE = {
    "diplomacy": "Diplomatie & Außenpolitik",
    "religion": "Kirche, Reformation & Theologie",
    "theology": "Kirche, Reformation & Theologie",
    "war": "Krieg, Militär & Religionskriege",
    "military": "Krieg, Militär & Religionskriege",
    "france": "Frankreich & Hugenottenkriege",
    "england": "England & Elisabethanische Kirche",
    "poland": "Polen & Osteuropa",
    "empire": "Heiliges Römisches Reich & Reichstag",
    "switzerland": "Eidgenossenschaft & Schweizer Städte",
    "plague": "Pest, Seuchen & Krankheit",
    "medicine": "Pest, Seuchen & Krankheit",
    "books": "Buchdruck, Gelehrte & Schriften",
    "publishing": "Buchdruck, Gelehrte & Schriften",
    "news": "Zeitungen, Gerüchte & Nachrichten",
    "politics": "Politik, Fürsten & Rat",
    "weather": "Wetter, Naturereignisse & Wunderzeichen",
    "prodigies": "Wetter, Naturereignisse & Wunderzeichen",
}


def build_gwalther_index() -> Path:
    """Stage the complete German Google Drive reading bundle for Gwalther & ZB Zürich
    (00_INHALTSVERZEICHNIS_DE.md + 00_Entdeckungen_Highlights_DE.md + grouped Gwalther
    single letters + per-volume bound codices + Original_Transkriptionen_Diplomatisch/)."""
    import shutil

    base = ROOT / "data/exports/gwalther_simler_zurich"
    cat_fp = ROOT / "data/corpora_htr/gwalther_simler_zurich/catalog_gwalther_simler.json"
    cat = json.loads(cat_fp.read_text(encoding="utf-8"))
    gd_dir = base / "google_drive_de"
    orig_dir = gd_dir / "Original_Transkriptionen_Diplomatisch"
    gd_dir.mkdir(parents=True, exist_ok=True)
    orig_dir.mkdir(parents=True, exist_ok=True)

    def _de_num(n: int) -> str:
        return f"{n:,}".replace(",", ".")

    def _safe_slug(s: str) -> str:
        return re.sub(r"[^A-Za-z0-9_]+", "_", s).strip("_")[:60]

    tier_titles = {
        1: "Rudolf Gwalther Einzelbriefe & Auftaktband Thesaurus Hottingerianus (`Ms F 38`)",
        2: "Thesaurus Hottingerianus (`Ms F 37–57`) & Zürcher Diplomatie / Simler-Auszüge",
        3: "Wickiana — Das Gwalther-Antistes-Jahrzehnt (`Ms F 25–35`, 1576–1587)",
        4: "Wickiana — Überschneidung mit den Fuggerzeitungen (`Ms F 18–23`, 1568–1574)",
        5: "Simler- & Hottinger-Gesamtregister (`Ms E 128–131`, `Ms St 287`)",
    }

    # Gather completed volumes
    direct_letters = []
    bound_vols = []
    all_highlights: list[tuple[int, str, str, dict, dict]] = []
    topic_vols: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    tot_pages = 0
    tot_blocks = 0
    tot_words = 0

    for v in cat["volumes"]:
        vid = v["volume_id"]
        vdir = base / vid
        vsum_fp = vdir / "VOLUME_SUMMARY.json"
        esum_fp = vdir / "enrichment_v1" / "ENRICHMENT_SUMMARY.json"
        if not vsum_fp.exists() or not esum_fp.exists():
            continue
        vsum = json.loads(vsum_fp.read_text(encoding="utf-8"))
        esum = json.loads(esum_fp.read_text(encoding="utf-8"))
        en_fp = vdir / "enrichment_v1" / "blocks_en.jsonl"
        de_fp = vdir / "enrichment_v1" / "blocks_de.jsonl"
        en_rows = [json.loads(ln) for ln in en_fp.read_text(encoding="utf-8").splitlines() if ln.strip()] if en_fp.exists() else []
        de_rows = {json.loads(ln)["block_id"]: json.loads(ln) for ln in de_fp.read_text(encoding="utf-8").splitlines() if ln.strip()} if de_fp.exists() else {}

        tot_pages += int(vsum.get("total_canvases") or 0)
        tot_words += int(vsum.get("total_words") or 0)
        tot_blocks += len(en_rows)

        rec = {
            "meta": v,
            "vsum": vsum,
            "esum": esum,
            "en_rows": en_rows,
            "de_rows": de_rows,
            "vdir": vdir,
        }
        if v.get("stratum") == "gwalther_direct_16c" and int(v.get("canvas_count") or 0) <= 20:
            direct_letters.append(rec)
        else:
            bound_vols.append(rec)

        vol_label = "Rudolf Gwalther Einzelbriefe" if rec in direct_letters else v["shelfmark"]
        for er in en_rows:
            en = er.get("en") or {}
            sc = int(en.get("discovery_score") or 0)
            bid = er.get("block_id")
            dr = de_rows.get(bid, {})
            if sc >= 6 and dr.get("translation_de"):
                all_highlights.append((sc, vol_label, v["shelfmark"], er, dr))
            for tp in en.get("topics") or []:
                tl = str(tp).strip().lower()
                for k, de_t in GWALTHER_TOPIC_DE.items():
                    if k in tl:
                        topic_vols[de_t][vol_label] += 1

    # 1. Stage grouped direct Gwalther letters into one clean reader file + one diplomatic original file
    file_entries: list[dict] = []
    if direct_letters:
        de_fn = "01_Rudolf_Gwalther_Einzelbriefe_1540_1582_uebersetzung_de.md"
        orig_fn = "01_Rudolf_Gwalther_Einzelbriefe_1540_1582_fulltext.txt"
        de_parts = [
            "# Rudolf Gwalther — Einzelbriefe (1540–1582, Moderne deutsche Übersetzung)",
            "",
            f"> Gesammelte moderne deutsche Übertragungen von **{len(direct_letters)} eigenhändigen Einzelbriefen** aus der Korrespondenz Rudolf Gwalthers (Zentralbibliothek Zürich / `e-manuscripta.ch`, `PDM 1.0`). Maschinelle Transkription + KI-Übersetzung (`human_verified: false`).",
            "",
        ]
        orig_parts = [
            f"# Rudolf Gwalther — Einzelbriefe ({len(direct_letters)} Briefe, Diplomatische Original-Transkription, human_verified=false)\n"
        ]
        n_b = 0
        n_p = 0
        for rec in direct_letters:
            v = rec["meta"]
            n_b += len(rec["en_rows"])
            n_p += int(rec["vsum"].get("total_canvases") or 0)
            de_src = rec["vdir"] / "enrichment_v1" / f"{v['volume_id']}_uebersetzung_de.md"
            ft_src = rec["vdir"] / f"{v['volume_id']}_fulltext.txt"
            de_parts.append(f"\n---\n\n## {v['shelfmark']} — {v.get('title','')}\n")
            if v.get("doi_url"):
                de_parts.append(f"- **Original-Digitalisat:** [{v['doi_url']}]({v['doi_url']})\n")
            if de_src.exists():
                body = de_src.read_text(encoding="utf-8")
                # Drop top H1 header to avoid redundant headers
                body_lines = [ln for ln in body.splitlines() if not ln.startswith("# ") and not ln.startswith("> ")]
                de_parts.append("\n".join(body_lines).strip() + "\n")
            if ft_src.exists():
                orig_parts.append(f"\n{'='*72}\n{v['shelfmark']} — {v.get('title','')} ({v.get('doi_url','')})\n{'='*72}\n")
                orig_parts.append(ft_src.read_text(encoding="utf-8").strip() + "\n")

        (gd_dir / de_fn).write_text("\n".join(de_parts), encoding="utf-8")
        (orig_dir / orig_fn).write_text("\n".join(orig_parts), encoding="utf-8")
        file_entries.append({
            "num": 1,
            "tier": 1,
            "de_fn": de_fn,
            "orig_fn": orig_fn,
            "label": f"Rudolf Gwalther — {len(direct_letters)} Einzelbriefe (1540–1582)",
            "pages": n_p,
            "blocks": n_b,
            "recs": direct_letters,
        })

    # 2. Stage each bound volume cleanly
    for idx, rec in enumerate(bound_vols, start=2 if direct_letters else 1):
        v = rec["meta"]
        vid = v["volume_id"]
        slug = _safe_slug(v["shelfmark"])
        de_fn = f"{idx:02d}_{slug}_uebersetzung_de.md"
        orig_fn = f"{idx:02d}_{slug}_fulltext.txt"
        de_src = rec["vdir"] / "enrichment_v1" / f"{vid}_uebersetzung_de.md"
        ft_src = rec["vdir"] / f"{vid}_fulltext.txt"
        if de_src.exists():
            shutil.copy2(de_src, gd_dir / de_fn)
        if ft_src.exists():
            shutil.copy2(ft_src, orig_dir / orig_fn)
        file_entries.append({
            "num": idx,
            "tier": int(v.get("priority_tier") or v.get("tier") or 2),
            "de_fn": de_fn,
            "orig_fn": orig_fn,
            "label": f"{v['shelfmark']} — {v.get('title','')[:90]}",
            "pages": int(rec["vsum"].get("total_canvases") or 0),
            "blocks": len(rec["en_rows"]),
            "recs": [rec],
        })

    # 3. Build 00_Entdeckungen_Highlights_DE.md (top 50 highest-scoring discoveries across all completed volumes)
    all_highlights.sort(key=lambda x: (x[0], len(x[4].get("translation_de") or "")), reverse=True)
    hi_md = [
        "# Best-of Entdeckungen & Spannendste Briefe (DE)",
        "## Rudolf Gwalther & Reformationsarchiv der Zentralbibliothek Zürich (1535–1587)",
        "",
        f"Hier sind die **50 historisch spannendsten und lebhaftesten Briefe und Berichte** aus den bisher ausgewerteten **{_de_num(tot_pages)} Handschriftenseiten** ({_de_num(tot_blocks)} Abschnitte) handverlesen nach Relevanz sortiert — perfekt zum Schmökern!",
        "",
    ]
    for rank, (sc, vol_label, shelf, er, dr) in enumerate(all_highlights[:50], 1):
        en = er.get("en") or {}
        h, _ = _extract_de_heading_and_snippet(dr.get("translation_de") or "", max_snippet=240)
        place = en.get("primary_origin_place") or "Ort unbekannt"
        dt = en.get("primary_date_iso") or "Datum unbekannt"
        url = er.get("viewer_url") or ""
        hi_md.append(f"### {rank}. [{sc}/10] {shelf} ({place}, {dt})")
        if url:
            hi_md.append(f"*Quelle: {vol_label} · Fol. {er.get('folio_start','?')}–{er.get('folio_end','?')} · [Original auf e-manuscripta.ch]({url})*")
        hi_md.append("")
        hi_md.append((dr.get("translation_de") or "").strip()[:1400])
        hi_md.append("")
    (gd_dir / "00_Entdeckungen_Highlights_DE.md").write_text("\n".join(hi_md), encoding="utf-8")

    # 4. Build 00_INHALTSVERZEICHNIS_DE.md
    out: list[str] = [
        "# Inhaltsverzeichnis & Lese-Wegweiser",
        "## Rudolf Gwalther Korrespondenz, Thesaurus Hottingerianus, Wickiana & Simler-Register (ZB Zürich, 1535–1587)",
        "",
        f"Willkommen! Dieses Inhaltsverzeichnis führt dich durch **{len(file_entries)} übersetzte Lesebände** (**{len(direct_letters) + len(bound_vols)} digitalisierte Handschriften**, **{_de_num(tot_pages)} Seiten**, **{_de_num(tot_words)} erkannte Wörter**, **{_de_num(tot_blocks)} übersetzte Abschnitte**) aus dem bisher weitgehend untranskribierten Zürcher Reformationsarchiv bei der Zentralbibliothek Zürich (`e-manuscripta.ch`, `PDM 1.0`).",
        "",
        "> **Tipp für den Einstieg:** Starte am besten mit **`00_Entdeckungen_Highlights_DE.md`** (die 50 spannendsten Briefe & Zeitungsberichte) oder **`00_MAGIE_HEXEN_VOLKSGLAUBE_DE.md`** (die große Wunderkammer mit Hexenprozessen, Himmelszeichen, Kometen, Gespenstern und *Wickiana*-Kuriositäten)!",
        "> **Original-Handschriften zum Vergleichen:** Im Unterordner **`Original_Transkriptionen_Diplomatisch/`** liegt zu jedem Band die ungekürzte diplomatische Original-Transkription (Latein & Frühneuhochdeutsch, genau wie in der Handschrift), und jeder Abschnitt verlinkt direkt zur farbigen Originalseite bei *e-manuscripta.ch*.",
        "",
        "---",
        "",
        "## Alle Dateien in diesem Ordner auf einen Blick",
        "",
        "| Nr. | Datei (Modernes Deutsch) | Inhalt | Seiten | Abschnitte | Original-Transkription |",
        "|---:|---|---|---:|---:|---|",
        "| — | **`00_INHALTSVERZEICHNIS_DE.md`** | *Diese Übersichtsdatei* — Wegweiser & Zusammenfassungen | — | — | — |",
        "| — | **`00_Entdeckungen_Highlights_DE.md`** | Best-of: die 50 spannendsten Briefe & Zeitungsberichte | Auswahl | 50 | — |",
        "| — | **`00_MAGIE_HEXEN_VOLKSGLAUBE_DE.md`** | Sagen- & Wunderkammer: Hexenprozesse, Kometen, Wunderzeichen, Gespenster & *Wickiana*-Kuriositäten | Auswahl | 7 Kapitel | — |",
    ]
    for fe in file_entries:
        out.append(
            f"| **{fe['num']:02d}** | **`{fe['de_fn']}`** | {fe['label']} | {_de_num(fe['pages'])} | {_de_num(fe['blocks'])} | `Original_Transkriptionen_Diplomatisch/{fe['orig_fn']}` |"
        )

    if topic_vols:
        out.extend([
            "",
            "---",
            "",
            "## Themen-Wegweiser: Wo finde ich was?",
            "",
            "| Thema | Einträge | Besonders ergiebige Bände |",
            "|---|---:|---|",
        ])
        for tp, cmap in sorted(topic_vols.items(), key=lambda kv: -sum(kv[1].values())):
            tot_t = sum(cmap.values())
            if tot_t < 2:
                continue
            top_v = ", ".join(f"**{k}** ({n})" for k, n in cmap.most_common(4))
            out.append(f"| **{tp}** | {_de_num(tot_t)} | {top_v} |")

    out.extend([
        "",
        "---",
        "",
        "## Die Bände im Detail (mit Beispiel-Highlights)",
        "",
    ])
    for fe in file_entries:
        out.append(f"### {fe['num']:02d}. {fe['label']}")
        out.append(f"- **Datei:** `{fe['de_fn']}` ({_de_num(fe['pages'])} Seiten · {_de_num(fe['blocks'])} Abschnitte)")
        # Pick top 4 highlights inside this file entry
        local_hi = []
        for rec in fe["recs"]:
            for er in rec["en_rows"]:
                en = er.get("en") or {}
                dr = rec["de_rows"].get(er.get("block_id"), {})
                h, snip = _extract_de_heading_and_snippet(dr.get("translation_de") or "", max_snippet=170)
                if h and len(snip) >= 35:
                    local_hi.append((int(en.get("discovery_score") or 0), rec["meta"]["shelfmark"], er, h, snip))
        local_hi.sort(key=lambda x: x[0], reverse=True)
        if local_hi:
            out.append("- **Ausgewählte Highlights zum Nachschlagen:**")
            seen_h = set()
            picked = 0
            for sc, shelf, er, h, snip in local_hi:
                if h.lower() in seen_h:
                    continue
                seen_h.add(h.lower())
                url = er.get("viewer_url") or ""
                link = f" ([e-manuscripta.ch]({url}))" if url else ""
                out.append(f"  - **[{sc}/10] {shelf} Fol. {er.get('folio_start','?')} — {h}:** {snip}{link}")
                picked += 1
                if picked >= 4:
                    break
        out.append("")

    out.extend([
        "---",
        "*Erstellt mit Rediscover (maschinelle Handschriftenerkennung + moderne deutsche KI-Übertragung mit `google/gemma-4-31b-it`, `human_verified: false`). Alle historischen Scans sind Public Domain (`PDM 1.0`) bei der Zentralbibliothek Zürich (`e-manuscripta.ch`).*",
    ])

    dst = gd_dir / "00_INHALTSVERZEICHNIS_DE.md"
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"[GWALTHER] Wrote {dst} ({dst.stat().st_size/1024:.1f} KB, {len(file_entries)} reader files)")
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", choices=["bavarikon", "ludwig", "gwalther", "all"], default="all")
    args = ap.parse_args()
    if args.collection in ("bavarikon", "all"):
        build_bavarikon_index()
    if args.collection in ("ludwig", "all"):
        build_ludwig_index()
    if args.collection in ("gwalther", "all"):
        build_gwalther_index()


if __name__ == "__main__":
    main()
