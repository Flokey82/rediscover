"""Explicit Multilingual Synonym Miner.

Premodern authors frequently STATE cross-language equivalents outright:
  * Arabic  — Ibn al-Bayṭār, al-Rāzī, Ibn Sīnā:  «… ويسمى بالفارسية X»,  «وباليونانية X»,  «بالبربرية X»
  * Greek   — Dioscorides' synonym lists:          «Ῥωμαῖοι X, Αἰγύπτιοι Y, Γάλλοι Z …»
  * Latin   — Pliny, Isidore, Celsus:              «quam Graeci X vocant»,  «Graeci X appellant»,  «Graece X»

These are *primary-witness* cross-cultural links (not algorithmic guesses), so they double as
gold-standard evidence for evaluating the phonetic / recipe-guild cross-lingual matcher.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from collections import Counter, defaultdict
from typing import Any

from rediscover.core.store import RediscoverStore
from rediscover.domains.greek_ancient.normalizer import GREEK_STOPWORDS, GREEK_WORD_RE, normalize_greek
from rediscover.domains.latin_medieval.normalizer import LATIN_STOPWORDS, LATIN_WORD_RE, normalize_latin

# ------------------------------------------------------------------ Arabic
ARABIC_LANG_MARKERS: dict[str, str] = {
    "فارسية": "Persian",
    "سريانية": "Syriac",
    "يونانية": "Greek",
    "رومية": "Greek (Rūmī/Byzantine)",
    "بربرية": "Amazigh (Berber)",
    "عجمية": "Romance (ʿAjamiyya/Andalusi)",
    "لطينية": "Latin",
    "لاتينية": "Latin",
    "قبطية": "Coptic",
    "هندية": "Indian (Sanskrit/Prakrit)",
    "نبطية": "Nabataean (Aramaic)",
    "عبرانية": "Hebrew",
    "عبرية": "Hebrew",
    "تركية": "Turkish",
    "اندلسية": "Andalusi",
    "افرنجية": "Frankish",
}
ARABIC_MARKER_RE = re.compile(
    r"(?<![\u0621-\u064A])(?:و?ب)?ال(" + "|".join(ARABIC_LANG_MARKERS) + r")(?![\u0621-\u064A])"
)
ARABIC_WORD_RE = re.compile(r"[\u0621-\u064A]{2,}")
ARABIC_SKIP_WORDS = {
    "هو", "هي", "وهو", "وهي", "في", "من", "عن", "الى", "إلى", "على", "اسمه", "اسمها", "يسمى", "تسمى",
    "ويسمى", "وتسمى", "يقال", "ويقال", "له", "لها", "ايضا", "أيضا", "وقد", "قد", "ما", "انه", "أنه",
    "التي", "الذي", "وهذا", "هذا", "هذه", "ذلك", "كان", "وكان", "معناه", "ومعناه", "تفسيره", "وتفسيره",
}

# ------------------------------------------------------------------ Greek (Dioscorides-style lists)
GREEK_PEOPLE_MARKERS: dict[str, str] = {
    "ρωμαιοι": "Latin (Romans)",
    "αιγυπτιοι": "Egyptian",
    "γαλλοι": "Gaulish",
    "δακοι": "Dacian",
    "συροι": "Syriac",
    "αφροι": "Punic (Africans)",
    "ισπανοι": "Hispanic",
    "αρμενιοι": "Armenian",
    "περσαι": "Persian",
    "θουσκοι": "Etruscan",
    "βησσοι": "Thracian (Bessi)",
    "καππαδοκεσ": "Cappadocian",
    "αραβεσ": "Arabic",
    "προφηται": "Egyptian (priestly)",
    "μαγοι": "Persian (Magi)",
}
GREEK_SKIP = GREEK_STOPWORDS | {"καλουσι", "καλουσιν", "λεγουσι", "λεγουσιν", "ονομαζουσι"}

# ------------------------------------------------------------------ Latin
LATIN_PEOPLE_MARKERS: dict[str, str] = {
    "graeci": "Greek",
    "galli": "Gaulish",
    "hispani": "Hispanic",
    "aegyptii": "Egyptian",
    "afri": "Punic (Africans)",
    "syri": "Syriac",
    "arabes": "Arabic",
    "persae": "Persian",
    "barbari": "Barbarian (vernacular)",
    "nostri": "Latin (vernacular)",
}
LATIN_ADVERB_MARKERS: dict[str, str] = {
    "graece": "Greek",
    "gallice": "Gaulish",
    "punice": "Punic",
    "syriace": "Syriac",
    "aegyptiace": "Egyptian",
}
LATIN_NAMING_VERBS = {
    "vocant", "uocant", "appellant", "dicunt", "nominant", "vocaverunt", "appellaverunt",
    "vocant", "vocabant", "appellabant", "dixere", "vocavere", "appellavere",
}
LATIN_SKIP = LATIN_STOPWORDS | LATIN_NAMING_VERBS | set(LATIN_PEOPLE_MARKERS)


def _passage_occurrence_index(store: RediscoverStore, passage_ids: list[int]) -> dict[int, list[tuple[int, int, str]]]:
    idx: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    if not passage_ids:
        return idx
    for chunk_start in range(0, len(passage_ids), 800):
        chunk = passage_ids[chunk_start : chunk_start + 800]
        ph = ",".join("?" for _ in chunk)
        for r in store.conn.execute(
            f"SELECT passage_id, char_end, cluster_id, surface_form FROM occurrences WHERE passage_id IN ({ph})",
            chunk,
        ).fetchall():
            idx[int(r[0])].append((int(r[1]), int(r[2]), r[3]))
    for v in idx.values():
        v.sort()
    return idx


def _nearest_anchor(occs: list[tuple[int, int, str]], pos: int, max_gap: int = 160) -> tuple[int | None, str]:
    if not occs:
        return None, ""
    ends = [o[0] for o in occs]
    i = bisect_right(ends, pos) - 1
    if i >= 0 and pos - occs[i][0] <= max_gap:
        return occs[i][1], occs[i][2]
    return None, ""


def _extract_arabic(text: str) -> list[tuple[int, str, str]]:
    out: list[tuple[int, str, str]] = []
    for m in ARABIC_MARKER_RE.finditer(text):
        lang = ARABIC_LANG_MARKERS[m.group(1)]
        tail = text[m.end() : m.end() + 60]
        for w in ARABIC_WORD_RE.findall(tail)[:3]:
            if w not in ARABIC_SKIP_WORDS and not w.startswith("ال" + m.group(1)[:3]):
                out.append((m.start(), lang, w))
                break
    return out


def _tokens(text: str, word_re: re.Pattern[str], norm_fn) -> list[tuple[int, str, str]]:
    return [(m.start(), m.group(0), norm_fn(m.group(0))) for m in word_re.finditer(text)]


def _extract_greek(text: str) -> list[tuple[int, str, str]]:
    out: list[tuple[int, str, str]] = []
    toks = _tokens(text, GREEK_WORD_RE, normalize_greek)
    for i, (pos, _raw, norm) in enumerate(toks):
        lang = GREEK_PEOPLE_MARKERS.get(norm)
        if not lang:
            continue
        for j in range(i + 1, min(i + 3, len(toks))):
            cand_raw, cand_norm = toks[j][1], toks[j][2]
            if cand_norm in GREEK_PEOPLE_MARKERS:
                break
            if len(cand_norm) >= 3 and cand_norm not in GREEK_SKIP:
                out.append((pos, lang, cand_raw))
                break
    return out


def _extract_latin(text: str) -> list[tuple[int, str, str]]:
    out: list[tuple[int, str, str]] = []
    toks = _tokens(text, LATIN_WORD_RE, normalize_latin)
    n = len(toks)
    for i, (pos, _raw, norm) in enumerate(toks):
        if norm in LATIN_ADVERB_MARKERS and i + 1 < n:
            cand = toks[i + 1]
            if len(cand[2]) >= 3 and cand[2] not in LATIN_SKIP:
                out.append((pos, LATIN_ADVERB_MARKERS[norm], cand[1]))
            continue
        lang = LATIN_PEOPLE_MARKERS.get(norm)
        if not lang:
            continue
        nxt = [t for t in toks[i + 1 : i + 4]]
        if len(nxt) >= 2 and nxt[0][2] in LATIN_NAMING_VERBS and nxt[1][2] not in LATIN_SKIP and len(nxt[1][2]) >= 3:
            out.append((pos, lang, nxt[1][1]))
        elif len(nxt) >= 2 and nxt[1][2] in LATIN_NAMING_VERBS and nxt[0][2] not in LATIN_SKIP and len(nxt[0][2]) >= 3:
            out.append((pos, lang, nxt[0][1]))
    return out


EXTRACTORS = {
    "arabic_premodern": _extract_arabic,
    "greek_ancient": _extract_greek,
    "latin_medieval": _extract_latin,
}


def mine_explicit_synonyms(store: RediscoverStore, domain: str, max_passages: int | None = None) -> dict[str, Any]:
    """Scan all passages of a domain for explicit 'called in language X' statements and persist them."""
    extractor = EXTRACTORS.get(domain)
    if extractor is None:
        return {"domain": domain, "mined": 0, "by_language": {}}
    sql = (
        "SELECT p.passage_id, p.doc_id, p.raw_text FROM passages p "
        "JOIN documents d ON d.doc_id = p.doc_id WHERE d.domain = ?"
    )
    rows = store.conn.execute(sql + (f" LIMIT {int(max_passages)}" if max_passages else ""), (domain,)).fetchall()
    found: list[tuple[int, str, int, str, str, str]] = []
    for r in rows:
        for pos, lang, foreign in extractor(r["raw_text"]):
            found.append((int(r["passage_id"]), r["doc_id"], pos, lang, foreign, r["raw_text"]))

    occ_idx = _passage_occurrence_index(store, sorted({f[0] for f in found}))
    records: list[tuple[Any, ...]] = []
    by_lang: Counter[str] = Counter()
    for pid, doc_id, pos, lang, foreign, text in found:
        cid, anchor = _nearest_anchor(occ_idx.get(pid, []), pos)
        ctx = " ".join(text[max(0, pos - 90) : pos + 80].split())
        records.append((domain, cid, anchor, lang, foreign, doc_id, pid, ctx))
        by_lang[lang] += 1
    with store.conn:
        store.conn.execute("DELETE FROM explicit_synonyms WHERE domain = ?", (domain,))
        store.conn.executemany(
            "INSERT INTO explicit_synonyms (domain, cluster_id, anchor_form, language, foreign_form, doc_id, passage_id, context) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            records,
        )
    return {
        "domain": domain,
        "passages_scanned": len(rows),
        "mined": len(records),
        "anchored_to_clusters": sum(1 for r in records if r[1] is not None),
        "by_language": dict(by_lang.most_common()),
    }


def list_explicit_synonyms(
    store: RediscoverStore,
    domain: str | None = None,
    cluster_id: int | None = None,
    language: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    where, params = ["1=1"], []
    if domain:
        where.append("s.domain = ?")
        params.append(domain)
    if cluster_id is not None:
        where.append("s.cluster_id = ?")
        params.append(cluster_id)
    if language:
        where.append("s.language = ?")
        params.append(language)
    rows = store.conn.execute(
        f"""
        SELECT s.*, p.heading AS passage_heading, ddoc.date_ah, ddoc.date_ce, ddoc.title AS doc_title,
               c.canonical_form AS anchor_canonical, c.doc_count AS anchor_doc_count, d.english_gloss
        FROM explicit_synonyms s
        LEFT JOIN passages p ON p.passage_id = s.passage_id
        LEFT JOIN documents ddoc ON ddoc.doc_id = s.doc_id
        LEFT JOIN clusters c ON c.cluster_id = s.cluster_id
        LEFT JOIN dossiers d ON d.cluster_id = s.cluster_id
        WHERE {' AND '.join(where)}
        ORDER BY (s.cluster_id IS NULL), c.doc_count DESC, s.syn_id
        LIMIT ?
        """,
        [*params, limit],
    ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        dom = item["domain"]
        item["foreign_romanized"] = store._romanize_for_domain(dom, item["foreign_form"])
        item["anchor_romanized"] = store._romanize_for_domain(dom, item.get("anchor_canonical") or item.get("anchor_form") or "")
        out.append(item)
    return out


def explicit_synonym_summary(store: RediscoverStore) -> dict[str, Any]:
    rows = store.conn.execute(
        "SELECT domain, language, COUNT(*) AS n, SUM(CASE WHEN cluster_id IS NOT NULL THEN 1 ELSE 0 END) AS anchored "
        "FROM explicit_synonyms GROUP BY domain, language ORDER BY n DESC"
    ).fetchall()
    summary: dict[str, dict[str, Any]] = defaultdict(lambda: {"total": 0, "anchored": 0, "languages": {}})
    for r in rows:
        s = summary[r["domain"]]
        s["total"] += int(r["n"])
        s["anchored"] += int(r["anchored"] or 0)
        s["languages"][r["language"]] = int(r["n"])
    return dict(summary)


def _strip_accents(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if not unicodedata.combining(ch))
