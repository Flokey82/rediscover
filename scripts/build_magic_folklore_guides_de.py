#!/usr/bin/env python3
"""Build rich, warm, false-positive-scrubbed German Magic, Witchcraft & Folklore Guides
(`00_MAGIE_HEXEN_VOLKSGLAUBE_DE.md`) for:
  1. ÖNB Fuggerzeitungen (27 vols, 1568–1605)
  2. Vatican Apostolic Library Avvisi di Roma / Urbino (75 vols, 1554–1648)

Features:
  - Precision paragraph-level matching directly on `translation_de` so every entry shows
    the actual eerie/magical/folkloric/curious German passage (not unrelated diplomatic
    news from the same folio!).
  - Strict false-positive exclusions:
      * No Sir Francis Drake ("il Drago" / "der Drache") or Mondragón
      * No "gave up the ghost" / "Heiliger Geist" / "geistlich"
      * No 16th-c. artillery "Basilisk" cannons
      * No mundane Lutheran baptismal-exorcism administrative disputes
  - Direct pointers to both the German reading-edition filename and the original
    ÖNB / DigiVatLib manuscript scan URL.
  - Zero-secret-leak check before writing final outputs.
"""
from __future__ import annotations

import collections
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent

FUGGER_PQ = ROOT / "data/releases/fuggerzeitungen_enrichment_v1/data/bilingual_blocks.parquet"
FUGGER_OUT = ROOT / "data/exports/fuggerzeitungen_corpus/google_drive_de_all27/00_MAGIE_HEXEN_VOLKSGLAUBE_DE.md"

VATICAN_PQ = ROOT / "data/releases/vatican_avvisi_enrichment_v1/data/bilingual_blocks.parquet"
VATICAN_OUT = ROOT / "data/exports/vatican_avvisi_urblat/google_drive_de_all75/00_MAGIE_HEXEN_VOLKSGLAUBE_DE.md"

GWALTHER_PQ = ROOT / "data/releases/gwalther_simler_zurich_enrichment_v1/data/gwalther_simler_zurich_enrichment_v1.parquet"
GWALTHER_OUT = ROOT / "data/exports/gwalther_simler_zurich/google_drive_de/00_MAGIE_HEXEN_VOLKSGLAUBE_DE.md"

# False-positive phrases to strip/reject when testing a single German paragraph
FP_GHOST = re.compile(
    r"\b(?:gab\s+(?:seinen|ihren|den)\s+geist\s+auf|heilige[rnm]?\s+geist|geistlich\w*|todesgeist|lebensgeist)\b",
    re.IGNORECASE,
)
FP_BASILISK_CANNON = re.compile(
    r"\b(?:kanon\w*|geschütz\w*|artillerie|pulver|kugeln|belager\w*|festung|schanze|bombard\w*|kartaun\w*|feldschlang\w*)\b",
    re.IGNORECASE,
)
FP_LUTHERAN_BAPTISM = re.compile(
    r"\b(?:tauf\w*|augsburg\w*\s+konfession|calvinist\w*|krypto-?calvin\w*|luther\w*|prediger|pfarrer|kirchenordnung|konsistorium)\b",
    re.IGNORECASE,
)
FP_EXCOMM_CURSE = re.compile(
    r"\b(?:exkommunikation|kirchenbann|päpstliche[rn]?\s+bann|ketzer|lutheraner|hugenotten)\b",
    re.IGNORECASE,
)

CHAPTERS: list[dict[str, Any]] = [
    {
        "id": "witchcraft",
        "title": "1. Hexenprozesse, Schadenszauber & Wetterhexerei",
        "subtitle": "Gerichtsverhöre, Geständnisse, Teufelspakte, Vieh- & Kinderzauber, Hexenverbrennungen",
        "intro_fugger": "Die *Fuggerzeitungen* überliefern außergewöhnlich ausführliche, oft seitenlange Original-Protokolle und Bekenntnisse aus den großen süddeutschen Hexenprozessen um 1587–1591 (u. a. **Walburga Hausmann**, **Bobingen** und **Schwabmünchen**).",
        "intro_vatican": "Aus römischer Perspektive berichten die *Avvisi* sowohl über Prozesse der Römischen Inquisition gegen *streghe* (Hexen) und *maleficio* als auch staunend über die großen Hexenverfolgungen nördlich der Alpen (Trier, Frankfurt, Deutschland).",
        "rx": re.compile(
            r"\b(?:hex(?:e|en|erei|enprozess\w*|enverbrennung\w*|enmeister\w*|ensabbat\w*|entanz\w*)|"
            r"zauber(?:ei|er|in|kunst|salbe|trank|mittel|spruch)|unhold(?:e|en|in)?|"
            r"verhext\w*|verzauber\w*|schadenszauber|wetterzauber|wettermach\w*|malefici\w*|streg\w*)\b",
            re.IGNORECASE,
        ),
        "max_items": 22,
    },
    {
        "id": "magic_occult",
        "title": "2. Alraunen, Schwarze Magie, Nekromanten & Flüche",
        "subtitle": "Unsichtbarkeits-Wurzeln, Totenbeschwörer, Zauberbücher, Liebestränke & magische Flüche",
        "intro_fugger": "Von der sagenumwobenen **Alraune (Mandragora)** zum Unsichtbarwerden über Totenbeschwörer (*Nekromanten*) bis zu verbotenen Zaubermitteln und magischen Salben.",
        "intro_vatican": "Die römischen *Avvisi* stecken voller Meldungen über Nekromanten (Totenbeschwörer), beschlagnahmte Zauberbücher, okkulte Kreise in Rom, Mantua und Bergamo sowie kuriose Fälle von Liebeszauber und Flüchen.",
        "rx": re.compile(
            r"\b(?:alraun\w*|mandragor\w*|nekromant\w*|negromant\w*|totenbeschwör\w*|geisterbeschwör\w*|teufelsbeschwör\w*|"
            r"schwarze\s+magie|schwarzkunst|schwarzkünstler\w*|zauberbuch|zauberbücher|zauberring|zauberspiegel|zauberkreis|"
            r"liebestrank|liebeszauber|beschwörung(?:en)?|talisman|amulett\w*|magisch\w*\s+(?:ring|buch|kreis|pulver|trank|spiegel|wurzel)|"
            r"böser?\s+blick|verflucht\w*\s+(?:durch|mit|von\s+einer?\s+hexe))\b",
            re.IGNORECASE,
        ),
        "max_items": 18,
    },
    {
        "id": "alchemy",
        "title": "3. Goldmacher, Alchemisten & der Stein der Weisen",
        "subtitle": "Wundersame Tinkturen, geheimnisvolle Schatzkammern und der berühmte Betrüger Marco Bragadino",
        "intro_fugger": "Ein echtes Renaissance-Krimi-Highlight der *Fuggerzeitungen* ist die unglaubliche Geschichte des venezianischen Star-Alchemisten **Marco Bragadino („Marco Pragadino“)** — samt seinen eigenen alchemistischen Versen über den Stein der Weisen und seiner dramatischen Hinrichtung in München 1591!",
        "intro_vatican": "Auch an den italienischen Fürstenhöfen (Rom, Mantua, Venedig) sorgten geheimnisvolle Goldmacher, entdeckte Alchemisten-Verstecke und angebliche Wundertinkturen immer wieder für Aufsehen und Skandale.",
        "rx": re.compile(
            r"\b(?:alchem\w*|alchim\w*|goldmacher\w*|stein\s+der\s+weisen|gold\s+zu\s+machen|"
            r"pragadin\w*|wundertinktur\w*|lebenselixier\w*|transmutation)\b",
            re.IGNORECASE,
        ),
        "max_items": 16,
    },
    {
        "id": "ghosts_demons",
        "title": "4. Gespenster, Geisterprozessionen, Dämonen & Exorzismen",
        "subtitle": "Spuk am Königshof, nächtliche Geisterzüge, dämonische Stürme & Teufelsaustreibungen",
        "intro_fugger": "Von spukhaften Erscheinungen nach Hinrichtungen in München über einen venezianischen Exorzisten-Skandal bis zu Berichten über Besessene und Teufelserscheinungen.",
        "intro_vatican": "Besonders packend in den *Avvisi*: **nächtliche Geisterprozessionen und Spukerscheinungen in Rom**, ein herrlicher **Gespenster-Streich am spanischen Königshof (1620)**, dämonische Erscheinungen in einem Unwetter über Katalonien und echte römische Exorzismen!",
        "rx": re.compile(
            r"\b(?:gespenst\w*|spuk\w*|poltergeist\w*|phantom\w*|geisterhaft\w*|geistererscheinung\w*|geisterzug|geisterprozession|"
            r"totenerscheinung\w*|erscheinung\s+eines?\s+(?:geistes|toten|teufels|dämons)|"
            r"dämon(?:en|isch\w*)?|teufelsaustreibung\w*|teufelspakt\w*|vom\s+teufel\s+besessen|besessene[rn]?\s+(?:frau|mann|mädchen|nonne|person)|"
            r"teufel\s+in\s+gestalt|exorzis\w*|wiedergänger|von\s+den\s+toten\s+(?:auferstanden|zurückgekehrt)|"
            r"geist(?:er)?\s+(?:erschien\w*|gesehen|spukt\w*|umgeh\w*|stimme|gestalt|streich|prozession))\b",
            re.IGNORECASE,
        ),
        "max_items": 20,
    },
    {
        "id": "astrology_prophecy",
        "title": "5. Astrologen, Wahrsager & Unheils-Prophezeiungen",
        "subtitle": "Verbotene Horoskope, Prophezeiungen über Päpste und Fürsten, alte Weltuntergangs-Weissagungen",
        "intro_fugger": "Von einer wiederentdeckten lateinischen Weissagung aus dem Jahr 1300 über den Untergang Straßburgs bis zu düsteren Weltuntergangs-Prophezeiungen aus der *Città di Luna* und päpstlichen Astrologie-Verboten.",
        "intro_vatican": "Die absolute Spezialität Roms: Immer wenn ein Papst erkrankte, überschlugen sich die Astrologen mit Todes- und Konklave-Vorhersagen — bis die Päpste (darunter Sixtus V. und Urban VIII. 1630) mit der Inquisition hart durchgriffen und Wahrsager öffentlich Buße tun ließen!",
        "rx": re.compile(
            r"\b(?:astrolog\w*|horoskop\w*|wahrsager\w*|sterndeuter\w*|prophezeiung\w*|weissagung\w*|"
            r"seher(?:in)?|nostradamus|zukunft\s+vorherzusagen|tod\s+des\s+papstes\s+vorher)\b",
            re.IGNORECASE,
        ),
        "max_items": 18,
    },
    {
        "id": "sky_omens",
        "title": "6. Kometen, Drei Sonnen, Blut- & Steinregen",
        "subtitle": "Schaurige Himmelszeichen, feurige Schwerter am Firmament und seltsame Wetterwunder",
        "intro_fugger": "Kaum ein Ereignis versetzte die Menschen des 16. Jahrhunderts so in Staunen wie **Blutregen in Wien (1597)**, **drei Sonnen zugleich über Ravenna, Mailand und Kaschau** und leuchtende Kometen als Vorboten großer Kriege.",
        "intro_vatican": "Die Korrespondenten in ganz Europa notierten jedes unheimliche Himmelszeichen genau: **bärtige Kometen**, **Steinregen in Wien (1593)**, **drei Sonnen**, feurige Erscheinungen am Nachthimmel und merkwürdige Wunderzeichen.",
        "rx": re.compile(
            r"\b(?:komet(?:en)?|blutregen|regnete\s+(?:blut|steine|frösche|fische|milch|schwefel|feuer|asche)|steinregen|"
            r"drei\s+sonnen|nebensonnen|wunderzeichen|himmelszeichen|"
            r"feurige[rs]?\s+(?:zeichen|schwert|kreuz|balken|kugel|heer|erscheinung)|"
            r"armee\w*\s+am\s+himmel|heere\s+am\s+himmel|luftschlacht|blutende[rs]?\s+(?:kreuz|hostie|bild|marienbild|statue|brot)|"
            r"weinende[rs]?\s+(?:madonna|marienbild|statue|bild))\b",
            re.IGNORECASE,
        ),
        "max_items": 18,
    },
    {
        "id": "creatures_curiosities",
        "title": "7. Seeungeheuer, Einhörner, Schatzgräber, Missgeburten & Kuriose Hofgeschichten",
        "subtitle": "Sagenhafte Wesen, wundersame Quellen, verborgene Schätze und herrlich skurrile Renaissance-Anekdoten",
        "intro_fugger": "Hier sammeln sich die schönsten *Sagen*- und Kuriositäten-Meldungen: ein **schottisches Seeungeheuer (1583)**, sagenhafte **Einhörner**, ein **„Wilder Mann“**, rätselhafte **Missgeburten** in Florenz und Prag sowie spektakuläre Schatzfunde.",
        "intro_vatican": "Eine bunte Wunderkammer aus 94 Jahren: **Schatzgräber vor der Inquisition**, eine **Wunderquelle in Konstantinopel**, **zweiköpfige Missgeburten** in Prag, Bologna und Savoyen, **Einhorn-Geschenke** — und köstlich skurrile Hof-Anekdoten wie die **satirische Schein-Doktorpromotion eines Hofzwergs in Rom** und die Streiche des **polnischen Zwergs am Papsthof**!",
        "rx": re.compile(
            r"\b(?:seeungeheuer|wunderfisch|meerjungfrau\w*|sirene(?:n)?|einhorn\w*|werwolf|werwölfe|vampir\w*|kobold\w*|"
            r"missgeburt\w*|zweiköpfig\w*|monströs\w*\s+(?:geburt|kind|wesen|tier)|ungeheuer\w*|"
            r"wunderquelle|wunderbrunnen|heilquelle|schatzgräber\w*|schatzsuch\w*|vergrabene[rn]?\s+schatz|"
            r"wilder?\s+mann|hermaphrodit\w*|bärtige\s+frau|zwerg(?:e|en|in)?)\b",
            re.IGNORECASE,
        ),
        "max_items": 20,
    },
]


def _split_german_paragraphs(text: str) -> list[tuple[str, str]]:
    """Split German translation into (heading, body_paragraph) pairs."""
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    out: list[tuple[str, str]] = []
    pending_heading = ""
    for p in raw_paras:
        lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
        if len(lines) == 1 and (lines[0].startswith("**") or lines[0].startswith("#")) and len(lines[0]) < 130:
            pending_heading = lines[0].strip("#* ").strip()
            continue
        first = lines[0]
        if (first.startswith("**") and first.endswith("**")) or first.startswith("#"):
            h = first.strip("#* ").strip()
            body = "\n".join(lines[1:]).strip()
            if body:
                out.append((h, body))
            else:
                pending_heading = h
        else:
            out.append((pending_heading, p))
            pending_heading = ""
    return out


def _is_false_positive_para(cat_id: str, para: str, heading: str) -> bool:
    full = f"{heading} {para}"
    if cat_id == "ghosts_demons":
        # Reject if the ONLY ghost/exorcism cue is 'gab den Geist auf' / 'Heiliger Geist' / Lutheran baptism debate
        if FP_LUTHERAN_BAPTISM.search(full) and not re.search(r"\b(?:gespenst|spuk|dämon|besessen|teufelspakt)\b", full, re.I):
            return True
        # Remove benign 'gab den Geist auf' / 'Heiliger Geist' before checking if real supernatural word remains
        cleaned = FP_GHOST.sub("", full)
        if not re.search(r"\b(?:gespenst\w*|spuk\w*|poltergeist|phantom\w*|geister\w*|dämon\w*|exorzis\w*|teufelsaustreibung|teufelspakt|besessen|teufel\s+in\s+gestalt|auferstanden)\b", cleaned, re.I):
            return True
    if cat_id == "magic_occult":
        if FP_EXCOMM_CURSE.search(full) and not re.search(r"\b(?:alraun|nekromant|negromant|zauber|liebestrank|talisman|amulett|schwarzkunst|magisch)\b", full, re.I):
            return True
    if cat_id == "creatures_curiosities":
        # Reject military basilisk cannons or metaphorical 'ungeheuer groß/viel'
        if re.search(r"\bungeheuer\w*\b", full, re.I) and not re.search(r"\b(?:seeungeheuer|missgeburt|zweiköpfig|einhorn|zwerg|schatz|wunderquelle|wilder?\s+mann|hermaphrodit|meerjungfrau|sirene|monströs|tier|fisch|wesen|geboren)\b", full, re.I):
            return True
        # Reject metaphorical 'Zwerg' if super brief mention without story context
        if re.search(r"\bzwerg", full, re.I) and len(para) < 110:
            return True
    return False


def _de_num(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def build_guide(
    *,
    corpus_key: str,
    title: str,
    subtitle: str,
    archive_name: str,
    parquet_path: Path,
    out_path: Path,
    vol_col: str,
    page_mode: str,
) -> dict[str, Any]:
    cols = [
        "block_id", vol_col, "viewer_url", "primary_date_iso", "primary_origin_place",
        "headline_en", "translation_de", "discovery_score",
    ]
    if page_mode == "fugger":
        cols.extend(["page_start", "page_end"])
    else:
        cols.extend(["folio_start", "folio_end"])

    rows = pq.read_table(parquet_path, columns=cols).to_pylist()

    chapter_hits: dict[str, list[tuple[float, str, dict[str, Any], str, str, list[str]]]] = {
        c["id"]: [] for c in CHAPTERS
    }
    all_matched_blocks: set[str] = set()
    vol_counts: collections.Counter[str] = collections.Counter()

    for r in rows:
        tr_de = str(r.get("translation_de") or "").strip()
        if len(tr_de) < 80:
            continue
        paras = _split_german_paragraphs(tr_de)
        if not paras:
            paras = [("", tr_de)]

        vol_id = str(r[vol_col])
        dsc = int(r.get("discovery_score") or 0)

        for ch in CHAPTERS:
            cid = ch["id"]
            rx = ch["rx"]
            matched_paras: list[tuple[int, str, str, list[str]]] = []
            for h, body in paras:
                # Skip tiny stub paragraphs
                if len(body) < 70:
                    continue
                ms = rx.findall(f"{h}\n{body}")
                if not ms:
                    continue
                if _is_false_positive_para(cid, body, h):
                    continue
                uniq_terms = sorted(set(m.lower() for m in ms))
                matched_paras.append((len(ms), h, body, uniq_terms))

            if not matched_paras:
                continue

            # Keep up to 2 best matching paragraphs from this block (clean focused excerpt!)
            matched_paras.sort(key=lambda x: (x[0], len(x[2])), reverse=True)
            best_cnt = sum(x[0] for x in matched_paras[:2])
            all_terms = sorted(set(t for x in matched_paras[:2] for t in x[3]))
            best_h = matched_paras[0][1]
            # Combine up to 2 matching paragraphs cleanly
            excerpt_parts = []
            for _, ph, pb, _ in matched_paras[:2]:
                if ph and ph != best_h:
                    excerpt_parts.append(f"**{ph}**\n{pb}")
                else:
                    excerpt_parts.append(pb)
            excerpt = "\n\n".join(excerpt_parts).strip()

            # Prefer rich, focused stories over one-word passing mentions!
            score = (
                min(best_cnt, 8) * 3.0
                + min(len(all_terms), 4) * 2.5
                + (dsc * 0.45)
                + (1.5 if 200 <= len(excerpt) <= 1800 else 0.0)
            )
            # Bonus for iconic headline match in English too
            hl_en = str(r.get("headline_en") or "")
            if re.search(r"witch|sorcer|alchem|necroman|ghost|phantom|exorcis|astrolog|prophec|comet|blood rain|monster|monstrous|dwarf|mandrake|sea monster|miraculous|treasure|three suns|rained stones", hl_en, re.I):
                score += 4.5

            chapter_hits[cid].append((score, vol_id, r, best_h, excerpt, all_terms))
            all_matched_blocks.add(r["block_id"])
            vol_counts[vol_id] += 1

    # Assemble warm German Markdown guide
    top_vols_str = ", ".join(f"**`{v.replace('MSS_', '')}`** ({c})" for v, c in vol_counts.most_common(8))
    md: list[str] = [
        f"# {title}",
        f"## {subtitle}",
        "",
        f"Willkommen in der **Sagen-, Magie- und Wunderkammer**! Aus allen **{_de_num(len(rows))} übersetzten Abschnitten** ({archive_name}) wurden gezielt die faszinierendsten, unheimlichsten, märchenhaftesten und herrlich kuriosesten Originalmeldungen herausgefiltert — insgesamt **{_de_num(len(all_matched_blocks))} echte Fundstellen** rund um **Hexenprozesse, Zaubermittel, Alraunen, Goldmacher, Gespenster, Dämonen, Astrologen, Himmelszeichen, Seeungeheuer, Schatzgräber und skurrile Hofgeschichten**!",
        "",
        f"> **Wie dieser Wegweiser funktioniert:** In historischen Nachrichtenbriefen steht eine Geister- oder Hexenmeldung oft mitten zwischen drei Seiten Politik und Truppenbewegungen. Deshalb zeigt dir jeder Eintrag hier **direkt den passenden deutschen Textabschnitt** — zusammen mit dem genauen Band, der Seite/Folio-Nummer und einem direkten Klick-Link zur Originalseite im Archiv, falls du weiterlesen möchtest!",
        f"> **Besonders ergiebige Bände:** {top_vols_str}",
        "",
        "---",
        "",
        "## Übersicht der 7 Kapitel",
        "",
        "| Kapitel | Thema | Gefundene Abschnitte | Ausgewählte Highlights hier |",
        "|---|---|---:|---:|",
    ]

    selected_by_ch: dict[str, list[tuple[float, str, dict[str, Any], str, str, list[str]]]] = {}
    used_blocks_global: set[str] = set()

    for ch in CHAPTERS:
        cid = ch["id"]
        cands = sorted(chapter_hits[cid], key=lambda x: x[0], reverse=True)
        picked = []
        vol_cap: collections.Counter[str] = collections.Counter()
        seen_snip: set[str] = set()
        max_per_vol = 4 if cid == "witchcraft" and corpus_key == "fugger" else 3
        for item in cands:
            _, vid, r, bh, ex, terms = item
            bid = r["block_id"]
            if bid in used_blocks_global:
                continue
            if vol_cap[vid] >= max_per_vol:
                continue
            sig = re.sub(r"\W+", "", ex[:90].lower())
            if sig in seen_snip:
                continue
            seen_snip.add(sig)
            vol_cap[vid] += 1
            used_blocks_global.add(bid)
            picked.append(item)
            if len(picked) >= ch["max_items"]:
                break
        selected_by_ch[cid] = picked
        md.append(f"| **{ch['title']}** | {ch['subtitle']} | {_de_num(len(cands))} | {len(picked)} |")

    md.extend(["", "---", ""])

    total_picked = 0
    for ch in CHAPTERS:
        cid = ch["id"]
        picked = selected_by_ch[cid]
        if not picked:
            continue
        intro = ch.get(f"intro_{corpus_key}") or ch["intro_fugger"]
        md.extend([
            f"## {ch['title']}",
            f"*{intro}*",
            "",
        ])
        for idx, (sc, vid, r, bh, ex, terms) in enumerate(picked, 1):
            total_picked += 1
            dt = str(r.get("primary_date_iso") or "").strip()
            pl = str(r.get("primary_origin_place") or "").strip()
            if pl.lower() in ("unknown", "none", "n/a", "unspecified", "unbekannt"):
                pl = ""
            url = str(r.get("viewer_url") or "")
            if page_mode == "fugger":
                cod_num = re.search(r"(\d{4})", vid)
                fn_de = f"Fuggerzeitungen_Cod_{cod_num.group(1)}_uebersetzung_de.md" if cod_num else vid
                loc = f"`{vid}`, S. {r['page_start']}–{r['page_end']}" if r["page_start"] != r["page_end"] else f"`{vid}`, S. {r['page_start']}"
                scan_lbl = "ÖNB-Originalscan"
            elif page_mode == "gwalther":
                shelf = str(r.get("shelfmark") or vid)
                fn_de = f"{shelf} (siehe `00_INHALTSVERZEICHNIS_DE.md`)"
                fs, fe = str(r.get("folio_start") or "?"), str(r.get("folio_end") or "?")
                loc = f"`{shelf}`, Fol. {fs}–{fe}" if fs != fe else f"`{shelf}`, Fol. {fs}"
                scan_lbl = "e-manuscripta.ch-Originalscan"
            else:
                fn_de = f"{vid}_uebersetzung_de.md"
                fs, fe = str(r.get("folio_start") or "?"), str(r.get("folio_end") or "?")
                loc = f"`{vid}`, Fol. {fs}–{fe}" if fs != fe else f"`{vid}`, Fol. {fs}"
                scan_lbl = "DigiVatLib-Originalscan"

            head_disp = bh if bh else (f"{pl}, {dt}" if (pl and dt) else (pl or dt or vid))
            head_disp = head_disp.replace("*", "∗")
            tags_disp = ", ".join(f"`{t}`" for t in terms[:4])
            # Trim extremely long multi-page blocks gracefully while keeping complete sentences
            ex_clean = ex
            if len(ex_clean) > 1600:
                cut = ex_clean[:1600]
                m_end = re.search(r"^(.{900,}?[.!?])(?:\s|$)", cut, re.S)
                ex_clean = (m_end.group(1) if m_end else cut.rsplit(" ", 1)[0]) + " *(… weiterzulesen in `" + fn_de + "`)*"

            md.append(f"### {idx}. {head_disp}")
            meta_line = f"- **Fundstelle:** {loc} · Datei: `{fn_de}`"
            if dt and dt not in head_disp:
                meta_line += f" · Datum: `{dt}`"
            if url:
                meta_line += f" · [{scan_lbl}]({url})"
            meta_line += f" · Stichworte: {tags_disp}"
            md.append(meta_line)
            md.append("")
            md.append(ex_clean)
            md.append("")
            md.append("---")
            md.append("")

    md.extend([
        "*Zusammengestellt aus den Rediscover-Layer-2-Übersetzungen (`google/gemma-4-31b-it`, `human_verified: false`). Alle historischen Original-Scans sind direkt über die jeweiligen Bibliothekslinks abrufbar.*",
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_text = "\n".join(md) + "\n"
    # Quick zero-leak check
    for bad in ("C:\\Users", "Flervius", "sk-or-v1-", "@gmail.com"):
        if bad.lower() in out_text.lower():
            raise RuntimeError(f"Leak detected ({bad}) in {out_path}")
    out_path.write_text(out_text, encoding="utf-8")
    stats = {
        "file": str(out_path),
        "kb": round(out_path.stat().st_size / 1024.0, 1),
        "matched_blocks": len(all_matched_blocks),
        "curated_stories": total_picked,
        "by_chapter": {ch["id"]: (len(chapter_hits[ch["id"]]), len(selected_by_ch[ch["id"]])) for ch in CHAPTERS},
    }
    print(f"[{corpus_key.upper()}] Wrote {out_path.name} ({stats['kb']} KB) | matched={stats['matched_blocks']} | curated={stats['curated_stories']} | {stats['by_chapter']}", flush=True)
    return stats


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Build German Magic, Witchcraft & Folklore Guides (00_MAGIE_HEXEN_VOLKSGLAUBE_DE.md)")
    ap.add_argument("--corpus", choices=("fugger", "vatican", "gwalther", "all"), default="all")
    args = ap.parse_args()

    if args.corpus in ("fugger", "all"):
        build_guide(
            corpus_key="fugger",
            title="Magie, Hexen, Gespenster & Wunderzeichen (DE)",
            subtitle="Ein Sagen- und Kuriositäten-Wegweiser durch alle 27 Bände der ÖNB *Fuggerzeitungen* (`1568–1605`)",
            archive_name="27 Bände der ÖNB Fuggerzeitungen, 1568–1605",
            parquet_path=FUGGER_PQ,
            out_path=FUGGER_OUT,
            vol_col="cod",
            page_mode="fugger",
        )
    if args.corpus in ("vatican", "all"):
        build_guide(
            corpus_key="vatican",
            title="Magie, Hexen, Gespenster & Wunderzeichen (DE)",
            subtitle="Ein Sagen- und Kuriositäten-Wegweiser durch alle 75 Bände der Vatikanischen *Avvisi di Roma / Urbino* (`1554–1648`)",
            archive_name="75 Bände der Vatikanischen Avvisi, 1554–1648",
            parquet_path=VATICAN_PQ,
            out_path=VATICAN_OUT,
            vol_col="shelf_id",
            page_mode="vatican",
        )
    if args.corpus in ("gwalther", "all"):
        build_guide(
            corpus_key="gwalther",
            title="Magie, Hexen, Gespenster & Wunderzeichen (DE)",
            subtitle="Ein Sagen-, Kometen- und Kuriositäten-Wegweiser durch alle 71 Bände der *Wickiana*, des *Thesaurus Hottingerianus* & der Rudolf-Gwalther-Korrespondenz (`1535–1587+`)",
            archive_name="71 Bände der ZB Zürich (Wickiana, Thesaurus Hottingerianus, Gwalther & Simler-Register), 1535–1587+",
            parquet_path=GWALTHER_PQ,
            out_path=GWALTHER_OUT,
            vol_col="shelfmark",
            page_mode="gwalther",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
