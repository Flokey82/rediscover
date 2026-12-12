"""Multi-Tier Resumable Lexicon Audit & Sense-Shift Detection Engine.

Non-disruptively audits all 'unattested' / 'unrecorded_variant' clusters in `rediscover.db`
(opened read-only) and persists results into a standalone resumable SQLite store
(`data/vocabs/lexicon_audit.sqlite`):

  - Tier 0 (Local, $0, seconds): Upgraded multi-sense `dictionaries_v2.sqlite` + raw surface forms
    + Greek/Latin Morpheus + missing-sigma/rn-OCR + Sanskrit compound-hint lookup.
  - Tier 1 (Local Embeddings, $0): Cosine similarity via Lemonade `Qwen3-Embedding-8B` between
    existing dossier meaning (`english_gloss + summary`) and matched dictionary senses.
    Auto-tags high-similarity hits (`>= 0.74`) as `known_same_meaning`.
  - Tier 2 (Batched LLM Adjudication, $0 local Lemonade / optional Gemini): Packs 15-20 words per
    prompt to classify each candidate into:
      * `known_same_meaning`   — attested in dictionaries and contextual meaning agrees
      * `known_novel_sense`    — word IS in dictionaries, but passages show a different/specialized meaning!
      * `known_dossier_error`  — word IS in dictionaries, and our contextual dossier misguessed it
      * `ocr_or_proper_name`   — OCR artifact, stripped proclitic, or classical proper noun/place
      * `genuinely_unattested` — absent from all checked dictionaries & web lexicons
  - Tier 3 (Batched Free Web APIs, $0): Batched Wiktionary MediaWiki API (50 words/request across
    English + native/French Wiktionaries) + Wikidata proper-noun lookup, cached in SQLite.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from urllib.parse import quote

import httpx

from rediscover.core.llm.client import LLMRouter, cosine_similarity, extract_json_object
from rediscover.domains.arabic_premodern.dictionaries import OfficialDictionaryIndex
from rediscover.domains.classical_dictionaries import ClassicalDictionaryIndex
from rediscover.domains.sanskrit_ayurveda.dictionaries import SanskritDictionaryIndex

AUDIT_SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS lexicon_audits (
    cluster_id INTEGER PRIMARY KEY,
    domain TEXT NOT NULL,
    canonical_form TEXT NOT NULL,
    variant_key TEXT NOT NULL,
    doc_count INTEGER NOT NULL DEFAULT 0,
    total_occurrences INTEGER NOT NULL DEFAULT 0,
    old_dict_status TEXT NOT NULL DEFAULT '',
    new_dict_status TEXT NOT NULL DEFAULT '',
    match_type TEXT NOT NULL DEFAULT '',
    matched_lemma TEXT NOT NULL DEFAULT '',
    matched_sources_json TEXT NOT NULL DEFAULT '[]',
    dict_gloss TEXT NOT NULL DEFAULT '',
    dict_senses_json TEXT NOT NULL DEFAULT '[]',
    compound_parts_json TEXT NOT NULL DEFAULT '[]',
    dossier_gloss TEXT NOT NULL DEFAULT '',
    dossier_summary TEXT NOT NULL DEFAULT '',
    dossier_category TEXT NOT NULL DEFAULT '',
    dossier_is_mystery INTEGER NOT NULL DEFAULT 0,
    sense_similarity REAL,
    semantic_verdict TEXT NOT NULL DEFAULT 'pending',
    audit_tier TEXT NOT NULL DEFAULT 'tier0',
    audit_reason TEXT NOT NULL DEFAULT '',
    external_hits_json TEXT NOT NULL DEFAULT '[]',
    external_checked_providers_json TEXT NOT NULL DEFAULT '[]',
    external_checked_at TEXT NOT NULL DEFAULT '',
    external_dict_signal TEXT NOT NULL DEFAULT 'unchecked',
    external_found_source TEXT NOT NULL DEFAULT '',
    external_found_url TEXT NOT NULL DEFAULT '',
    external_found_note TEXT NOT NULL DEFAULT '',
    llm_model_checked TEXT NOT NULL DEFAULT '',
    llm_knows_word INTEGER,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_audit_dom_verdict ON lexicon_audits(domain, semantic_verdict);
CREATE INDEX IF NOT EXISTS idx_audit_dom_newstat ON lexicon_audits(domain, new_dict_status);

CREATE TABLE IF NOT EXISTS external_lookup_cache (
    domain TEXT NOT NULL,
    query_term TEXT NOT NULL,
    provider TEXT NOT NULL,
    result_json TEXT NOT NULL,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (domain, query_term, provider)
) WITHOUT ROWID;
"""

ALL_DOMAINS = ("arabic_premodern", "greek_ancient", "latin_medieval", "sanskrit_ayurveda")


_AUDIT_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("external_checked_providers_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("external_checked_at", "TEXT NOT NULL DEFAULT ''"),
    ("external_dict_signal", "TEXT NOT NULL DEFAULT 'unchecked'"),
    ("external_found_source", "TEXT NOT NULL DEFAULT ''"),
    ("external_found_url", "TEXT NOT NULL DEFAULT ''"),
    ("external_found_note", "TEXT NOT NULL DEFAULT ''"),
    ("llm_model_checked", "TEXT NOT NULL DEFAULT ''"),
    ("llm_knows_word", "INTEGER"),
)


def open_audit_db(audit_db_path: Path) -> sqlite3.Connection:
    audit_db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(audit_db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.executescript(AUDIT_SCHEMA)
    existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(lexicon_audits)").fetchall()}
    migrated = False
    for col, spec in _AUDIT_MIGRATIONS:
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE lexicon_audits ADD COLUMN {col} {spec}")
            migrated = True
    conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_dom_extsig ON lexicon_audits(domain, external_dict_signal)")
    if migrated:
        # Backfill llm_model_checked & llm_knows_word from existing tier2_llm:* rows
        conn.execute(
            """
            UPDATE lexicon_audits
            SET llm_model_checked = substr(audit_tier, 11),
                llm_knows_word = CASE WHEN semantic_verdict = 'genuinely_unattested' THEN 0 ELSE 1 END
            WHERE audit_tier LIKE 'tier2_llm:%' AND llm_model_checked = ''
            """
        )
        # Backfill external_dict_signal from existing manual marks or checked rows
        conn.execute(
            """
            UPDATE lexicon_audits
            SET external_dict_signal = CASE
                WHEN external_found_source != '' THEN 'confirmed_external_manual'
                WHEN external_checked_at != '' AND (external_hits_json = '[]' OR external_hits_json = '') THEN 'zero_external_hits'
                WHEN external_checked_at != '' THEN 'fuzzy_or_proper_hit'
                ELSE 'unchecked'
            END
            WHERE external_dict_signal = 'unchecked'
              AND (external_found_source != '' OR external_checked_at != '')
            """
        )
        conn.commit()
    return conn


def _load_domain_index(domain: str, vocabs_dir: Path) -> Any:
    if domain == "arabic_premodern":
        return OfficialDictionaryIndex(vocabs_dir / "official_dictionaries.json")
    if domain == "greek_ancient":
        return ClassicalDictionaryIndex(vocabs_dir / "official_dict_greek.json", domain="greek_ancient")
    if domain == "latin_medieval":
        return ClassicalDictionaryIndex(vocabs_dir / "official_dict_latin.json", domain="latin_medieval")
    if domain == "sanskrit_ayurveda":
        return SanskritDictionaryIndex(vocabs_dir / "official_dict_sanskrit.json")
    raise ValueError(f"Unsupported domain: {domain}")


def _clean_html_snippet(raw: str, max_len: int = 240) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw or "")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt[:max_len]


# ---------------------------------------------------------------------------
# TIER 0: Upgraded Local Multi-Sense Dictionary & Bug-Fix Recheck ($0, fast)
# ---------------------------------------------------------------------------

def run_tier0_local_recheck(
    rediscover_db_path: Path,
    audit_db_path: Path,
    vocabs_dir: Path = Path("data/vocabs"),
    domains: tuple[str, ...] = ALL_DOMAINS,
    only_not_in_dicts: bool = True,
) -> dict[str, Any]:
    """Re-evaluate target clusters against upgraded local dictionaries (read-only on rediscover.db)."""
    src = sqlite3.connect(f"file:{rediscover_db_path}?mode=ro", uri=True, timeout=30.0)
    src.row_factory = sqlite3.Row
    aud = open_audit_db(audit_db_path)

    t0 = time.perf_counter()
    summary: dict[str, Any] = {}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    try:
        for dom in domains:
            didx = _load_domain_index(dom, vocabs_dir)
            if not didx.stats().get("loaded"):
                summary[dom] = {"error": "dictionary index not loaded"}
                continue

            where_status = "AND cl.dict_status IN ('unattested', 'unrecorded_variant')" if only_not_in_dicts else ""
            rows = src.execute(
                f"""
                SELECT cl.cluster_id, cl.canonical_form, cl.variant_key, cl.variant_forms_json,
                       cl.doc_count, cl.total_occurrences, cl.dict_status,
                       COALESCE(d.english_gloss, '') AS dossier_gloss,
                       COALESCE(d.summary, '') AS dossier_summary,
                       COALESCE(d.category, '') AS dossier_category,
                       COALESCE(d.is_mystery, 0) AS dossier_is_mystery
                FROM clusters cl
                LEFT JOIN dossiers d ON d.cluster_id = cl.cluster_id
                WHERE cl.domain = ? {where_status}
                ORDER BY cl.doc_count DESC, cl.total_occurrences DESC
                """,
                (dom,),
            ).fetchall()

            status_counts: dict[str, int] = {}
            verdict_counts: dict[str, int] = {}
            batch_rows: list[tuple[Any, ...]] = []

            for r in rows:
                cid = int(r["cluster_id"])
                vforms = json.loads(r["variant_forms_json"] or "{}")
                res = didx.check_cluster(r["canonical_form"], r["variant_key"], vforms)
                new_stat = res["dict_status"]

                # Recover stripped proclitic / surface variants from raw occurrences when initial check misses
                if new_stat in {"unattested", "unrecorded_variant"}:
                    surf_rows = src.execute(
                        "SELECT surface_form FROM occurrences WHERE cluster_id = ? GROUP BY surface_form ORDER BY COUNT(*) DESC LIMIT 10",
                        (cid,),
                    ).fetchall()
                    raw_surfs = [str(sr["surface_form"]) for sr in surf_rows if sr["surface_form"]]
                    if raw_surfs:
                        res2 = didx.check_cluster(
                            r["canonical_form"],
                            r["variant_key"],
                            vforms,
                            raw_surface_forms=raw_surfs,
                        )
                        if res2.get("dict_status") not in {new_stat, "unchecked"}:
                            res = res2
                            new_stat = res["dict_status"]

                d_gloss = str(r["dossier_gloss"] or "").strip()
                match_type = str(res.get("match_type") or "")
                senses = res.get("dict_senses") or []
                wgloss = str(res.get("wiktionary_gloss") or "")
                comp_parts = res.get("compound_parts") or []

                # Determine initial Tier-0 verdict
                if new_stat == "ocr_artifact" or match_type == "proper_name":
                    verdict = "ocr_or_proper_name"
                    tier = "tier0_local"
                    reason = wgloss or f"Detected via {match_type}"
                elif new_stat in {"in_classical_dict", "dozy_only", "hebrew_known"}:
                    if d_gloss:
                        # Has contextual dossier! Route to Tier 1/2 to verify meaning match vs. shift/error
                        verdict = "pending"
                        tier = "tier0_matched_needs_sense_check"
                        reason = ""
                    else:
                        verdict = "known_same_meaning"
                        tier = "tier0_local"
                        reason = f"Attested in {', '.join(res.get('in_dictionaries') or [new_stat])}"
                else:
                    verdict = "pending"
                    tier = "tier0_unmatched"
                    reason = ""

                status_counts[new_stat] = status_counts.get(new_stat, 0) + 1
                verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1

                batch_rows.append(
                    (
                        cid,
                        dom,
                        r["canonical_form"],
                        r["variant_key"],
                        int(r["doc_count"]),
                        int(r["total_occurrences"]),
                        r["dict_status"],
                        new_stat,
                        match_type,
                        str(res.get("lemma_match") or res.get("rasm_dict_match") or ""),
                        json.dumps(res.get("in_dictionaries") or [], ensure_ascii=False),
                        wgloss,
                        json.dumps(senses, ensure_ascii=False),
                        json.dumps(comp_parts, ensure_ascii=False),
                        d_gloss,
                        str(r["dossier_summary"] or ""),
                        str(r["dossier_category"] or ""),
                        int(r["dossier_is_mystery"] or 0),
                        verdict,
                        tier,
                        reason,
                        now,
                    )
                )

            with aud:
                aud.executemany(
                    """
                    INSERT INTO lexicon_audits (
                        cluster_id, domain, canonical_form, variant_key, doc_count, total_occurrences,
                        old_dict_status, new_dict_status, match_type, matched_lemma, matched_sources_json,
                        dict_gloss, dict_senses_json, compound_parts_json,
                        dossier_gloss, dossier_summary, dossier_category, dossier_is_mystery,
                        semantic_verdict, audit_tier, audit_reason, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cluster_id) DO UPDATE SET
                        old_dict_status = excluded.old_dict_status,
                        new_dict_status = excluded.new_dict_status,
                        match_type = excluded.match_type,
                        matched_lemma = excluded.matched_lemma,
                        matched_sources_json = excluded.matched_sources_json,
                        dict_gloss = excluded.dict_gloss,
                        dict_senses_json = excluded.dict_senses_json,
                        compound_parts_json = excluded.compound_parts_json,
                        dossier_gloss = excluded.dossier_gloss,
                        dossier_summary = excluded.dossier_summary,
                        dossier_category = excluded.dossier_category,
                        dossier_is_mystery = excluded.dossier_is_mystery,
                        semantic_verdict = CASE
                            WHEN lexicon_audits.audit_tier IN ('tier2_llm', 'tier3_llm') THEN lexicon_audits.semantic_verdict
                            ELSE excluded.semantic_verdict
                        END,
                        audit_tier = CASE
                            WHEN lexicon_audits.audit_tier IN ('tier2_llm', 'tier3_llm') THEN lexicon_audits.audit_tier
                            ELSE excluded.audit_tier
                        END,
                        audit_reason = CASE
                            WHEN lexicon_audits.audit_tier IN ('tier2_llm', 'tier3_llm') THEN lexicon_audits.audit_reason
                            ELSE excluded.audit_reason
                        END,
                        updated_at = excluded.updated_at
                    """,
                    batch_rows,
                )

            summary[dom] = {
                "checked": len(rows),
                "new_dict_status": status_counts,
                "verdicts": verdict_counts,
            }
    finally:
        src.close()
        aud.close()

    return {"elapsed_s": round(time.perf_counter() - t0, 2), "domains": summary}


# ---------------------------------------------------------------------------
# TIER 3 (can run before or after Tier 2): Batched Free Wiktionary / Wikidata
# ---------------------------------------------------------------------------

_WIKT_LANGS_BY_DOMAIN: dict[str, tuple[str, ...]] = {
    "arabic_premodern": ("en", "ar"),
    "greek_ancient": ("en", "el", "fr"),
    "latin_medieval": ("en", "la", "fr"),
    "sanskrit_ayurveda": ("en",),
}


def _wiktionary_batch_fetch(
    client: httpx.Client,
    wiki_lang: str,
    titles: list[str],
) -> dict[str, dict[str, Any]]:
    """Query up to 50 titles in ONE MediaWiki API call (`action=query&prop=extracts`)."""
    if not titles:
        return {}
    url = f"https://{wiki_lang}.wiktionary.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "titles": "|".join(titles[:50]),
        "prop": "extracts",
        "explaintext": "1",
        "exchars": "420",
        "redirects": "1",
    }
    resp = client.get(url, params=params)
    if resp.status_code != 200:
        return {}
    data = resp.json()
    query = data.get("query") or {}
    norm_map = {n["to"]: n["from"] for n in (query.get("normalized") or [])}
    redir_map = {r["to"]: r["from"] for r in (query.get("redirects") or [])}
    pages = (query.get("pages") or {}).values()
    found: dict[str, dict[str, Any]] = {}
    for pg in pages:
        if "missing" in pg or int(pg.get("pageid", -1)) < 0:
            continue
        title = str(pg.get("title") or "")
        extract = _clean_html_snippet(str(pg.get("extract") or ""), max_len=360)
        orig = redir_map.get(title, title)
        orig = norm_map.get(orig, orig)
        entry = {
            "source": f"{wiki_lang}.wiktionary.org",
            "title": title,
            "gloss": extract,
            "url": f"https://{wiki_lang}.wiktionary.org/wiki/{title}",
        }
        found[orig] = entry
        found[title] = entry
    return found


def run_tier3_web_lookup(
    audit_db_path: Path,
    domains: tuple[str, ...] = ALL_DOMAINS,
    limit_per_domain: int = 300,
    delay_s: float = 0.25,
) -> dict[str, Any]:
    """Batched (50 words/req), SQLite-cached Wiktionary lookup for remaining locally unmatched words."""
    aud = open_audit_db(audit_db_path)
    t0 = time.perf_counter()
    stats: dict[str, Any] = {}
    headers = {"User-Agent": "RediscoverPhilologyBot/0.2 (open scholarly dictionary verification)"}

    try:
        with httpx.Client(timeout=25.0, follow_redirects=True, headers=headers) as client:
            for dom in domains:
                rows = aud.execute(
                    """
                    SELECT cluster_id, canonical_form, dict_senses_json, external_hits_json
                    FROM lexicon_audits
                    WHERE domain = ? AND new_dict_status IN ('unattested', 'unrecorded_variant')
                      AND semantic_verdict = 'pending'
                    ORDER BY doc_count DESC, total_occurrences DESC
                    LIMIT ?
                    """,
                    (dom, limit_per_domain),
                ).fetchall()
                if not rows:
                    stats[dom] = {"queried": 0, "hits": 0}
                    continue

                wiki_langs = _WIKT_LANGS_BY_DOMAIN.get(dom, ("en",))
                hits_total = 0
                now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

                # Collect unique query forms not yet cached per wiki_lang
                for wlang in wiki_langs:
                    provider = f"wiktionary_{wlang}"
                    uncached: list[str] = []
                    for r in rows:
                        q = str(r["canonical_form"])
                        # For Greek, Wiktionary expects final sigma ς instead of σ!
                        if dom == "greek_ancient" and q.endswith("σ"):
                            q_api = q[:-1] + "ς"
                        else:
                            q_api = q
                        c_row = aud.execute(
                            "SELECT 1 FROM external_lookup_cache WHERE domain=? AND query_term=? AND provider=?",
                            (dom, q_api, provider),
                        ).fetchone()
                        if c_row is None and q_api not in uncached:
                            uncached.append(q_api)

                    for i in range(0, len(uncached), 50):
                        chunk = uncached[i : i + 50]
                        try:
                            res_map = _wiktionary_batch_fetch(client, wlang, chunk)
                        except Exception:
                            res_map = {}
                        cache_rows = []
                        for term in chunk:
                            hit = res_map.get(term)
                            cache_rows.append((dom, term, provider, json.dumps(hit or {}, ensure_ascii=False), now))
                        with aud:
                            aud.executemany(
                                "INSERT OR REPLACE INTO external_lookup_cache (domain, query_term, provider, result_json, fetched_at) VALUES (?, ?, ?, ?, ?)",
                                cache_rows,
                            )
                        if delay_s > 0:
                            time.sleep(delay_s)

                # Attach cached web hits to lexicon_audits rows
                updates = []
                for r in rows:
                    cid = int(r["cluster_id"])
                    q = str(r["canonical_form"])
                    q_api = (q[:-1] + "ς") if (dom == "greek_ancient" and q.endswith("σ")) else q
                    ext_hits: list[dict[str, Any]] = []
                    for wlang in wiki_langs:
                        provider = f"wiktionary_{wlang}"
                        c_row = aud.execute(
                            "SELECT result_json FROM external_lookup_cache WHERE domain=? AND query_term=? AND provider=?",
                            (dom, q_api, provider),
                        ).fetchone()
                        if c_row:
                            obj = json.loads(c_row["result_json"] or "{}")
                            if obj.get("title"):
                                ext_hits.append(obj)
                    if ext_hits:
                        hits_total += 1
                        senses = json.loads(r["dict_senses_json"] or "[]")
                        for eh in ext_hits:
                            if eh.get("gloss"):
                                senses.append({"source": eh["source"], "gloss": eh["gloss"][:260]})
                        updates.append(
                            (
                                json.dumps(ext_hits, ensure_ascii=False),
                                json.dumps(senses[:6], ensure_ascii=False),
                                ext_hits[0].get("gloss", "")[:160],
                                now,
                                cid,
                            )
                        )
                if updates:
                    with aud:
                        aud.executemany(
                            """
                            UPDATE lexicon_audits
                            SET external_hits_json = ?,
                                dict_senses_json = ?,
                                dict_gloss = CASE WHEN dict_gloss = '' THEN ? ELSE dict_gloss END,
                                updated_at = ?
                            WHERE cluster_id = ?
                            """,
                            updates,
                        )
                stats[dom] = {"queried": len(rows), "hits": hits_total}
    finally:
        aud.close()
    return {"elapsed_s": round(time.perf_counter() - t0, 2), "domains": stats}


# ---------------------------------------------------------------------------
# TIER 1: Local Embedding Pre-Filter ($0 via Lemonade Qwen3-Embedding-8B)
# ---------------------------------------------------------------------------

def run_tier1_embedding_prefilter(
    audit_db_path: Path,
    router: LLMRouter | None = None,
    domains: tuple[str, ...] = ALL_DOMAINS,
    high_sim_threshold: float = 0.74,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Compare dossier glosses against matched English dictionary senses via local embeddings."""
    aud = open_audit_db(audit_db_path)
    llm = router or LLMRouter()
    t0 = time.perf_counter()
    stats: dict[str, Any] = {}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    try:
        emb_model = llm.pick_best_model(role="embeddings")
        for dom in domains:
            rows = aud.execute(
                """
                SELECT cluster_id, dossier_gloss, dossier_summary, dict_gloss, dict_senses_json
                FROM lexicon_audits
                WHERE domain = ? AND semantic_verdict = 'pending'
                  AND dossier_gloss != ''
                  AND (dict_gloss != '' OR dict_senses_json != '[]')
                  AND sense_similarity IS NULL
                ORDER BY doc_count DESC
                """,
                (dom,),
            ).fetchall()

            candidates: list[tuple[int, str, str]] = []
            for r in rows:
                senses = json.loads(r["dict_senses_json"] or "[]")
                sense_texts = [s.get("gloss", "") for s in senses if isinstance(s, dict) and s.get("gloss")]
                if not sense_texts and r["dict_gloss"]:
                    sense_texts = [str(r["dict_gloss"])]
                dict_blob = " ; ".join(sense_texts)[:350]
                if not dict_blob or not any("a" <= c <= "z" for c in dict_blob.lower()):
                    continue
                doss_blob = f"{r['dossier_gloss']}. {str(r['dossier_summary'] or '')[:220]}"
                candidates.append((int(r["cluster_id"]), doss_blob, dict_blob))

            auto_same = 0
            scored = 0
            for i in range(0, len(candidates), batch_size):
                chunk = candidates[i : i + batch_size]
                texts: list[str] = []
                for _, d_txt, l_txt in chunk:
                    texts.append(d_txt)
                    texts.append(l_txt)
                vecs, _ = llm.embed(texts, model=emb_model)
                updates = []
                for idx, (cid, _, _) in enumerate(chunk):
                    sim = round(float(cosine_similarity(vecs[2 * idx], vecs[2 * idx + 1])), 4)
                    scored += 1
                    if sim >= high_sim_threshold:
                        auto_same += 1
                        updates.append(
                            (
                                sim,
                                "known_same_meaning",
                                "tier1_embed",
                                f"Embedding similarity {sim:.2f} >= {high_sim_threshold:.2f} with official lexicon gloss",
                                now,
                                cid,
                            )
                        )
                    else:
                        updates.append((sim, "pending", "tier1_embed_needs_llm", "", now, cid))
                with aud:
                    aud.executemany(
                        """
                        UPDATE lexicon_audits
                        SET sense_similarity = ?, semantic_verdict = ?, audit_tier = ?, audit_reason = ?, updated_at = ?
                        WHERE cluster_id = ?
                        """,
                        updates,
                    )
            stats[dom] = {"scored": scored, "auto_same_meaning": auto_same, "routed_to_llm": scored - auto_same}
    finally:
        aud.close()
    return {"elapsed_s": round(time.perf_counter() - t0, 2), "domains": stats}


# ---------------------------------------------------------------------------
# TIER 2: Batched LLM Semantic Comparison (15-20 words per prompt!)
# ---------------------------------------------------------------------------

BATCH_AUDIT_SYSTEM_PROMPT = """You are an expert historical philologist and lexicographer auditing words from premodern Arabic, Ancient Greek, Classical/Medieval Latin, and Sanskrit/Ayurveda technical manuscripts.

For EACH numbered item in the batch, compare:
  - The word's official dictionary attestation(s) / senses (or compound parts, or web hits, or absence from local dictionaries), AND
  - The contextual meaning (`dossier_gloss` + `dossier_summary`) inferred from our manuscript passages.

Classify EACH item into EXACTLY ONE `verdict`:
  1. "known_same_meaning": The word IS an attested dictionary word (or transparent inflection/spelling variant/compositional compound) AND our contextual meaning agrees with its known historical meaning.
  2. "known_novel_sense": IMPORTANT DISCOVERY — The word IS attested in dictionaries, BUT our manuscript context strongly points to a genuinely different, specialized, metaphorical, or unrecorded technical sense (semantic shift / guild jargon) NOT covered by standard dictionary definitions.
  3. "known_dossier_error": The word IS attested in dictionaries (or is a well-known historical term/drug/botanical/inflection), and our contextual `dossier_gloss` misguessed or hallucinated the wrong meaning (e.g. guessing "scammony" for scolopendrion fern, or "warmed" for Greek leaino "grind smooth").
  4. "ocr_or_proper_name": The token is a proper name (author, physician, city, demonym, cultivar named after a place), an OCR/scribal truncation/typo (e.g. dropped letter, truncated -que, rn/m confusion), or a Hebrew/Aramaic grammatical/formulaic phrase.
  5. "genuinely_unattested": After checking both local dictionaries and your philological knowledge, the word genuinely appears unattested or obscure/unexplained in standard lexica and merits deeper scholarly research.

BE STRICT AND CONSERVATIVE:
- NEVER return "genuinely_unattested" if `local_dict` is already `in_classical_dict`, `dozy_only`, or `hebrew_known` — the word IS attested in an official dictionary! Choose `known_same_meaning`, `known_novel_sense`, `known_dossier_error`, or `ocr_or_proper_name`.
- Do NOT mark "known_novel_sense" if the contextual LLM simply made a bad guess (use "known_dossier_error" instead!).
- Watch for cross-lingual homographs (e.g. Arabic *qalqand* = green vitriol / Greek *chalkanthos* vs. Persian *gulqand* = rose jam; verify the Arabic pharmacological sense!).
- Reserve "known_novel_sense" ONLY when a real attested word is clearly used in a distinct technical/craft/pharmacological sense beyond its dictionary gloss.
- If a word has NO local dictionary match, STILL use your philological knowledge: if it is a well-known standard word/loanword (e.g., Greek phrenitis -> Arabic قرانيطس, diabetes -> ديابيطس, litharge -> مرادسنج, scolopendrion -> سقولوقندريون, Rasaśāstra vāritara = floatation test), classify it as "known_same_meaning" or "known_dossier_error" and supply the standard meaning in `standard_meaning`!

Return ONLY a single valid JSON object:
{
  "results": [
    {
      "item_num": 1,
      "form": "exact form string copied from item",
      "verdict": "known_same_meaning | known_novel_sense | known_dossier_error | ocr_or_proper_name | genuinely_unattested",
      "standard_meaning": "Short 2-8 word known meaning (or '' if genuinely unattested)",
      "reason": "Max 15 words comparing dict vs contextual meaning"
    }
  ]
}"""


def run_tier2_batched_llm_audit(
    audit_db_path: Path,
    router: LLMRouter | None = None,
    domains: tuple[str, ...] = ALL_DOMAINS,
    batch_size: int = 8,
    max_items_per_domain: int = 500,
    only_with_dossiers: bool = True,
    provider: str = "lemonade",
    model: str | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Run batched (6-8 words/call) semantic adjudication over pending audited clusters."""
    aud = open_audit_db(audit_db_path)
    llm = router or LLMRouter()
    t0 = time.perf_counter()
    summary: dict[str, Any] = {}
    valid_verdicts = {
        "known_same_meaning",
        "known_novel_sense",
        "known_dossier_error",
        "ocr_or_proper_name",
        "genuinely_unattested",
    }

    try:
        # Pre-count total items across requested domains for smooth SSE progress
        dom_rows: list[tuple[str, list[Any]]] = []
        total_items = 0
        for dom in domains:
            doss_clause = "AND dossier_gloss != ''" if only_with_dossiers else ""
            rows = aud.execute(
                f"""
                SELECT cluster_id, canonical_form, new_dict_status, match_type, matched_lemma,
                       matched_sources_json, dict_gloss, dict_senses_json, compound_parts_json,
                       dossier_gloss, dossier_summary, dossier_category, sense_similarity,
                       external_hits_json, doc_count
                FROM lexicon_audits
                WHERE domain = ? AND semantic_verdict = 'pending' {doss_clause}
                ORDER BY (new_dict_status IN ('in_classical_dict', 'dozy_only', 'hebrew_known')) DESC,
                         doc_count DESC, total_occurrences DESC
                LIMIT ?
                """,
                (dom, max_items_per_domain),
            ).fetchall()
            dom_rows.append((dom, rows))
            total_items += len(rows)

        done_items = 0
        for dom, rows in dom_rows:
            verdict_counts: dict[str, int] = {}
            batches_done = 0
            errors = 0

            for i in range(0, len(rows), batch_size):
                chunk = rows[i : i + batch_size]
                if progress_cb is not None:
                    sample_forms = ", ".join(str(r["canonical_form"]) for r in chunk[:3])
                    progress_cb(
                        done_items / max(1, total_items),
                        f"[{done_items}/{total_items}] Auditing {dom} batch ({sample_forms}…) on {model or 'default'}...",
                    )
                lines: list[str] = [f"Domain: {dom}\nAudit these {len(chunk)} items (copy `item_num` and `form` verbatim):\n"]
                num_to_row: dict[int, Any] = {}
                form_to_row: dict[str, Any] = {}
                for idx, r in enumerate(chunk, 1):
                    num_to_row[idx] = r
                    form_to_row[str(r["canonical_form"]).strip()] = r
                    senses = json.loads(r["dict_senses_json"] or "[]")
                    sense_str = " | ".join(
                        f"[{s.get('source','')}] {s.get('gloss','')}" for s in senses[:3] if isinstance(s, dict)
                    )
                    if not sense_str and r["dict_gloss"]:
                        sense_str = str(r["dict_gloss"])
                    cparts = json.loads(r["compound_parts_json"] or "[]")
                    cpart_str = " + ".join(
                        f"{p['part']} ({p.get('gloss','')[:50]})" for p in cparts if isinstance(p, dict)
                    )
                    sim_str = f"{r['sense_similarity']:.2f}" if r["sense_similarity"] is not None else "n/a"
                    lines.append(
                        f"item_num={idx} | form={r['canonical_form']} (docs={r['doc_count']})\n"
                        f"   local_dict={r['new_dict_status']} (lemma={r['matched_lemma'] or 'none'}, sim={sim_str})\n"
                        f"   dict_senses={sense_str or 'NONE'}\n"
                        + (f"   compound_hint={cpart_str}\n" if cpart_str else "")
                        + f"   our_dossier=[{r['dossier_category']}] {r['dossier_gloss']}\n"
                        + (f"   dossier_summary={str(r['dossier_summary'] or '')[:180]}\n" if r["dossier_summary"] else "")
                    )

                prompt = "\n".join(lines)
                bt0 = time.perf_counter()
                try:
                    raw, chosen_model = llm.chat_messages(
                        messages=[
                            {"role": "system", "content": BATCH_AUDIT_SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                        model=model,
                        role="triage",
                        provider=provider,
                        temperature=0.1,
                        max_tokens=2000,
                        json_mode=False,
                        disable_thinking=True,
                        stream=True,
                    )
                    parsed = extract_json_object(raw, allow_truncated_salvage=True)
                    items = parsed.get("results") if isinstance(parsed, dict) else []
                    if not isinstance(items, list):
                        items = []
                except InterruptedError:
                    raise
                except Exception as exc:
                    errors += 1
                    done_items += len(chunk)
                    print(f"  [{dom}] batch {i // batch_size + 1} ERROR ({time.perf_counter() - bt0:.1f}s): {exc}", flush=True)
                    continue

                now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                updates = []
                seen_cids: set[int] = set()
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    f_str = str(it.get("form") or "").strip()
                    matched_row = form_to_row.get(f_str)
                    if matched_row is None:
                        try:
                            inum = int(it.get("item_num", -1))
                        except (TypeError, ValueError):
                            inum = -1
                        cand_row = num_to_row.get(inum)
                        if cand_row is not None and (not f_str or f_str == str(cand_row["canonical_form"]).strip()):
                            matched_row = cand_row
                    if matched_row is None:
                        continue
                    cid = int(matched_row["cluster_id"])
                    if cid in seen_cids:
                        continue
                    v = str(it.get("verdict") or "").strip().lower()
                    if v not in valid_verdicts:
                        continue
                    seen_cids.add(cid)
                    std_m = str(it.get("standard_meaning") or "").strip()[:240]
                    rsn = str(it.get("reason") or "").strip()[:320]
                    full_reason = f"{rsn} [Std: {std_m}]" if std_m and std_m.lower() not in rsn.lower() else rsn
                    verdict_counts[v] = verdict_counts.get(v, 0) + 1
                    llm_knows = 0 if v == "genuinely_unattested" else 1
                    updates.append((v, f"tier2_llm:{chosen_model}", full_reason, chosen_model, llm_knows, now, cid))

                if updates:
                    with aud:
                        aud.executemany(
                            """
                            UPDATE lexicon_audits
                            SET semantic_verdict = CASE WHEN external_found_source != '' THEN semantic_verdict ELSE ? END,
                                audit_tier = ?,
                                audit_reason = ?,
                                llm_model_checked = ?,
                                llm_knows_word = ?,
                                updated_at = ?
                            WHERE cluster_id = ?
                            """,
                            updates,
                        )
                    batches_done += 1
                    print(
                        f"  [{dom}] batch {batches_done} ({len(updates)}/{len(chunk)} items in {time.perf_counter() - bt0:.1f}s) -> {verdict_counts}",
                        flush=True,
                    )
                done_items += len(chunk)

            summary[dom] = {
                "candidates": len(rows),
                "batches_done": batches_done,
                "errors": errors,
                "verdicts": verdict_counts,
            }
    finally:
        aud.close()
    return {"elapsed_s": round(time.perf_counter() - t0, 2), "domains": summary}


# ---------------------------------------------------------------------------
# ONLINE DICTIONARY LOOKUP (SINGLE WORD + BATCH) & EXTERNAL ATTESTATION MARKS
# ---------------------------------------------------------------------------

_IAST_TO_SLP1_DIGRAPHS: tuple[tuple[str, str], ...] = (
    ("ai", "E"), ("au", "O"), ("kh", "K"), ("gh", "G"), ("ch", "C"), ("jh", "J"),
    ("ṭh", "W"), ("ḍh", "Q"), ("th", "T"), ("dh", "D"), ("ph", "P"), ("bh", "B"),
    ("ḷh", "|"),
)
_IAST_TO_SLP1_CHARS: dict[str, str] = {
    "ā": "A", "ī": "I", "ū": "U", "ṛ": "f", "ṝ": "F", "ḷ": "x", "ḹ": "X",
    "ṃ": "M", "ṁ": "M", "ḥ": "H", "ṅ": "N", "ñ": "Y", "ṭ": "w", "ḍ": "q",
    "ṇ": "R", "ś": "S", "ṣ": "z",
}


def iast_to_slp1(iast: str) -> str:
    """Convert IAST Sanskrit (e.g. 'harītakī', 'vajramūṣā') into Cologne CDSL SLP1 ASCII."""
    s = (iast or "").strip().lower()
    for src_d, dst_d in _IAST_TO_SLP1_DIGRAPHS:
        s = s.replace(src_d, dst_d)
    return "".join(_IAST_TO_SLP1_CHARS.get(ch, ch) for ch in s if ch.isascii() or ch in _IAST_TO_SLP1_CHARS)


def build_external_portal_links(domain: str, canonical_form: str, romanized: str = "") -> list[dict[str, str]]:
    """Return 1-click human-browsable online dictionary portal links for a term."""
    term = (canonical_form or "").strip()
    if not term:
        return []
    rom = (romanized or term).strip()
    if domain == "greek_ancient":
        g_disp = (term[:-1] + "ς") if term.endswith("σ") else term
        gq = quote(g_disp)
        return [
            {"name": "Logeion (LSJ/DGE/Bailly)", "url": f"https://logeion.uchicago.edu/{gq}"},
            {"name": "Perseus Word Study", "url": f"https://www.perseus.tufts.edu/hopper/morph?l={gq}&la=greek"},
            {"name": "Greek Wiktionary", "url": f"https://el.wiktionary.org/wiki/Special:Search?search={gq}"},
            {"name": "EN Wiktionary", "url": f"https://en.wiktionary.org/wiki/Special:Search?search={gq}"},
        ]
    if domain == "latin_medieval":
        lq = quote(term)
        return [
            {"name": "Logeion (L&S/Du Cange/DMLBS)", "url": f"https://logeion.uchicago.edu/{lq}"},
            {"name": "Perseus Word Study", "url": f"https://www.perseus.tufts.edu/hopper/morph?l={lq}&la=la"},
            {"name": "FR Wiktionary", "url": f"https://fr.wiktionary.org/wiki/Special:Search?search={lq}"},
            {"name": "EN Wiktionary", "url": f"https://en.wiktionary.org/wiki/Special:Search?search={lq}"},
        ]
    if domain == "sanskrit_ayurveda":
        slp = quote(iast_to_slp1(term))
        tq = quote(term)
        return [
            {"name": "Cologne CDSL (MW)", "url": f"https://www.sanskrit-lexicon.uni-koeln.de/scans/MWScan/2020/web/webtc/indexcaller.php?key={slp}&input=slp1&output=utf8"},
            {"name": "Wisdom Library", "url": f"https://www.wisdomlib.org/index.php?type=search&keyword={tq}"},
            {"name": "EN Wiktionary", "url": f"https://en.wiktionary.org/wiki/Special:Search?search={tq}"},
        ]
    # Default: arabic_premodern / Judaeo-Arabic
    aq = quote(term)
    rq = quote(rom)
    return [
        {"name": "Almaany", "url": f"https://www.almaany.com/en/dict/ar-en/{aq}/"},
        {"name": "Lane / Ejtaal", "url": f"https://ejtaal.net/aa/#hw4=1,ll=1,ls=1,la=1,sg=1,ha=1,br=1,pr=1,aan=1,mgf=1,vi=1,kz=1,mr=1,mn=1,uqw=1,umr=1,ums=1,umj=1,ulq=1,uqa=1,uqq=1,bdw=1,amr=1,asb=1,auh=1,dhq=1,mht=1,msb=1,tla=1,amj=1,ens=1,mis=1,mis2=1"},
        {"name": "GlossGA (Greek↔Arabic)", "url": f"https://glossga.bbaw.de/"},
        {"name": "Sefaria (Heb/Aram)", "url": f"https://www.sefaria.org/search?q={aq}&tab=text"},
        {"name": "AR Wiktionary", "url": f"https://ar.wiktionary.org/wiki/Special:Search?search={aq}"},
        {"name": "EN Wiktionary", "url": f"https://en.wiktionary.org/wiki/Special:Search?search={aq}"},
        {"name": "AR Wikipedia", "url": f"https://ar.wikipedia.org/w/index.php?search={aq}"},
    ]


_DICT_SOURCE_HINTS = ("wiktionary", "cologne cdsl", "wisdom library", "sefaria", "logeion", "lsj", "du cange", "perseus", "almaany", "lane")


def _norm_headword_for_match(domain: str, text: str) -> str:
    """Normalize a headword across scripts so accent/diacritic variants match cleanly."""
    s = unicodedata.normalize("NFD", (text or "").strip().lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    if domain == "greek_ancient":
        s = s.replace("ς", "σ")
    elif domain == "arabic_premodern":
        s = s.replace("ـ", "").replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا").replace("ى", "ي").replace("ة", "ه")
    elif domain == "latin_medieval":
        s = s.replace("v", "u").replace("j", "i").replace("æ", "ae").replace("œ", "oe")
    s = re.sub(r"[\s\-_'’`\"()\[\],.;:]+", "", s)
    return s


def _is_dictionary_source(source_label: str) -> bool:
    sl = (source_label or "").strip().lower()
    return any(tok in sl for tok in _DICT_SOURCE_HINTS)


def classify_external_hits(
    domain: str,
    canonical_form: str,
    hits: list[dict[str, Any]],
    *,
    checked_providers: list[str] | None = None,
    external_found_source: str = "",
) -> tuple[str, dict[str, Any]]:
    """Classify online dictionary hits into a clear, actionable researcher indicator.

    Returns `(signal, top_hit)` where `signal` is one of:
      - `confirmed_external_manual`: human-verified external attestation already recorded
      - `exact_headword_hit`: exact headword exists in an online dictionary (verify possible FP!)
      - `fuzzy_or_proper_hit`: fuzzy search / Wikipedia / Wikidata match (possible variant or proper noun)
      - `zero_external_hits`: checked online across domain providers with 0 hits (strong unknown candidate!)
      - `unchecked`: not yet probed online
    """
    norm_q = _norm_headword_for_match(domain, canonical_form)
    best_exact: dict[str, Any] | None = None
    best_dict_fuzzy: dict[str, Any] | None = None
    best_other: dict[str, Any] | None = None

    for h in hits or []:
        if not isinstance(h, dict) or not h.get("title"):
            continue
        src = str(h.get("source") or "")
        title = str(h.get("title") or "")
        strength = str(h.get("match_strength") or "")
        is_dict = _is_dictionary_source(src)
        norm_t = _norm_headword_for_match(domain, title)
        is_exact = (
            (strength == "exact_headword" and is_dict)
            or (is_dict and bool(norm_q) and norm_t == norm_q)
        )
        if is_exact:
            if h.get("match_strength") != "exact_headword":
                h = {**h, "match_strength": "exact_headword"}
            if best_exact is None:
                best_exact = h
        elif is_dict:
            if best_dict_fuzzy is None:
                best_dict_fuzzy = h
        else:
            if best_other is None:
                best_other = h

    top_hit = best_exact or best_dict_fuzzy or best_other or {}
    if (external_found_source or "").strip():
        return "confirmed_external_manual", top_hit
    if best_exact is not None:
        return "exact_headword_hit", best_exact
    if top_hit:
        return "fuzzy_or_proper_hit", top_hit
    if checked_providers:
        return "zero_external_hits", {}
    return "unchecked", {}


_DOMAIN_WIKT_LANG_HINTS: dict[str, tuple[str, ...]] = {
    "arabic_premodern": ("arabic", "arabe", "persian", "persan", "ottoman", "syriac", "aramaic", "hebrew", "عرب", "فارس"),
    "greek_ancient": ("ancient greek", "greek", "grec", "ελληνικ", "αρχαία"),
    "latin_medieval": ("latin", "latine", "latina"),
    "sanskrit_ayurveda": ("sanskrit", "pali", "prakrit", "संस्कृत"),
}


def _query_mediawiki_exact_titles(
    client: httpx.Client,
    host: str,
    source_label: str,
    titles: list[str],
    *,
    is_encyclopedia: bool = False,
    target_lang_hints: tuple[str, ...] = (),
) -> dict[str, list[dict[str, str]]]:
    """Batched exact-title check (up to 50 titles per HTTP call) on MediaWiki with 429 backoff & lang filtering."""
    clean_titles = [t.strip() for t in titles if (t or "").strip()]
    out: dict[str, list[dict[str, str]]] = {}
    if not clean_titles:
        return out

    strength = "encyclopedic" if is_encyclopedia else "exact_headword"
    url = f"https://{host}/w/api.php"
    for i in range(0, len(clean_titles), 50):
        chunk = clean_titles[i : i + 50]
        q: dict[str, Any] | None = None
        for attempt in range(3):
            try:
                resp = client.get(
                    url,
                    params={
                        "action": "query",
                        "format": "json",
                        "titles": "|".join(chunk),
                        "redirects": "1",
                        "prop": "info|categories",
                        "inprop": "url",
                        "cllimit": "500",
                    },
                )
                if resp.status_code == 429:
                    retry_after = min(10.0, float(resp.headers.get("Retry-After") or (2.0 * (attempt + 1))))
                    time.sleep(retry_after)
                    continue
                if resp.status_code != 200:
                    break
                q = resp.json().get("query") or {}
                break
            except Exception:
                time.sleep(1.0 * (attempt + 1))
        if q is None:
            continue

        for raw_t in chunk:
            out.setdefault(raw_t, [])

        norm_map = {str(n.get("from") or ""): str(n.get("to") or "") for n in (q.get("normalized") or [])}
        redir_map = {str(r.get("from") or ""): str(r.get("to") or "") for r in (q.get("redirects") or [])}
        pages_by_title: dict[str, dict[str, Any]] = {}
        for page in (q.get("pages") or {}).values():
            if not isinstance(page, dict) or "missing" in page or int(page.get("pageid") or 0) <= 0:
                continue
            pt = str(page.get("title") or "").strip()
            if pt:
                pages_by_title[pt] = page

        for raw_t in chunk:
            cur = norm_map.get(raw_t, raw_t)
            for _ in range(2):
                nxt = redir_map.get(cur)
                if not nxt or nxt == cur:
                    break
                cur = nxt
            page = pages_by_title.get(cur)
            if not page:
                continue
            raw_cats = [str(c.get("title") or "").split(":", 1)[-1] for c in (page.get("categories") or []) if isinstance(c, dict)]
            # Target-language filter on multi-language Wiktionaries (prevents e.g. English 'aunt' matching Latin
            # via etymology categories like 'English terms derived from Latin')
            if target_lang_hints and not is_encyclopedia and raw_cats:
                _etym_noise = ("derived from", "borrowed from", "translations", "descendants", "calques from")
                matched_cats = [
                    c
                    for c in raw_cats
                    if any(h in c.lower() for h in target_lang_hints)
                    and not any(en in c.lower() for en in _etym_noise)
                ]
                if not matched_cats:
                    continue
                cat_summary = "; ".join(matched_cats[:3])
            else:
                cat_summary = "; ".join(raw_cats[:3])
            pt = str(page.get("title") or cur)
            extract = _clean_html_snippet(str(page.get("extract") or ""), max_len=240)
            gloss_txt = extract or (f"[{cat_summary}]" if cat_summary else "")
            fullurl = str(page.get("fullurl") or f"https://{host}/wiki/{quote(pt.replace(' ', '_'))}")
            out[raw_t].append(
                {
                    "source": source_label,
                    "title": pt,
                    "gloss": gloss_txt,
                    "url": fullurl,
                    "match_strength": strength,
                }
            )
    return out


def _query_mediawiki_search(
    client: httpx.Client,
    host: str,
    source_label: str,
    query_term: str,
    limit: int = 2,
    domain: str = "",
) -> list[dict[str, str]]:
    """Accent-insensitive MediaWiki search (Wiktionary / Wikipedia) returning clean title, snippet & URL."""
    url = f"https://{host}/w/api.php"
    resp = client.get(
        url,
        params={
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": query_term,
            "srlimit": str(limit),
        },
    )
    if resp.status_code != 200:
        return []
    hits = []
    norm_q = _norm_headword_for_match(domain, query_term) if domain else ""
    is_dict = _is_dictionary_source(source_label)
    for item in ((resp.json().get("query") or {}).get("search") or [])[:limit]:
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        snippet = _clean_html_snippet(str(item.get("snippet") or ""), max_len=240)
        if is_dict and norm_q and _norm_headword_for_match(domain, title) == norm_q:
            strength = "exact_headword"
        elif is_dict:
            strength = "fuzzy_search"
        else:
            strength = "encyclopedic"
        hits.append(
            {
                "source": source_label,
                "title": title,
                "gloss": snippet,
                "url": f"https://{host}/wiki/{quote(title.replace(' ', '_'))}",
                "match_strength": strength,
            }
        )
    return hits


def _query_wikidata(client: httpx.Client, query_term: str, lang: str = "en", limit: int = 2) -> list[dict[str, str]]:
    resp = client.get(
        "https://www.wikidata.org/w/api.php",
        params={
            "action": "wbsearchentities",
            "format": "json",
            "language": lang,
            "search": query_term,
            "limit": str(limit),
        },
    )
    if resp.status_code != 200:
        return []
    hits = []
    for item in (resp.json().get("search") or [])[:limit]:
        qid = str(item.get("id") or "")
        lbl = str(item.get("label") or qid)
        desc = str(item.get("description") or "").strip()
        if not qid:
            continue
        hits.append(
            {
                "source": "Wikidata",
                "title": f"{lbl} ({qid})",
                "gloss": desc[:220],
                "url": f"https://www.wikidata.org/wiki/{qid}",
                "match_strength": "encyclopedic",
            }
        )
    return hits


def _query_sefaria_lexicon(client: httpx.Client, word: str, limit: int = 2) -> list[dict[str, str]]:
    """Query Sefaria's open JSON lexicon API (Jastrow Aramaic, Klein Hebrew, BDB Hebrew)."""
    resp = client.get(f"https://www.sefaria.org/api/words/{quote(word)}")
    if resp.status_code != 200:
        return []
    data = resp.json()
    if not isinstance(data, list):
        return []
    hits = []
    for entry in data[:limit]:
        if not isinstance(entry, dict):
            continue
        lex = str(entry.get("parent_lexicon") or "Sefaria Lexicon")
        hw = str(entry.get("headword") or word)
        senses = (entry.get("content") or {}).get("senses") or []
        defs: list[str] = []
        for sn in senses[:2]:
            if isinstance(sn, dict) and sn.get("definition"):
                defs.append(_clean_html_snippet(str(sn["definition"]), max_len=140))
        hits.append(
            {
                "source": f"Sefaria ({lex})",
                "title": hw,
                "gloss": "; ".join(d for d in defs if d)[:240],
                "url": f"https://www.sefaria.org/search?q={quote(hw)}&tab=text",
                "match_strength": "exact_headword",
            }
        )
    return hits


def _query_cologne_cdsl(client: httpx.Client, iast_word: str, dicts: tuple[str, ...] = ("mw", "ap90", "pwg", "skd")) -> list[dict[str, str]]:
    """Query Cologne Digital Sanskrit Lexicon live API using SLP1 transliteration."""
    slp = iast_to_slp1(iast_word)
    if len(slp) < 2:
        return []
    hits = []
    for dcode in dicts:
        resp = client.get(
            "https://www.sanskrit-lexicon.uni-koeln.de/scans/csl-apidev/getword.php",
            params={"dict": dcode, "key": slp, "input": "slp1", "output": "utf8"},
        )
        if resp.status_code != 200:
            continue
        txt = resp.text or ""
        if "not found:" in txt.lower():
            continue
        cleaned = _clean_html_snippet(txt, max_len=240)
        if cleaned:
            hits.append(
                {
                    "source": f"Cologne CDSL ({dcode.upper()})",
                    "title": iast_word,
                    "gloss": cleaned,
                    "url": f"https://www.sanskrit-lexicon.uni-koeln.de/scans/csl-apidev/getword.php?dict={dcode}&key={quote(slp)}&input=slp1&output=utf8",
                    "match_strength": "exact_headword",
                }
            )
            if len(hits) >= 2:
                break
    return hits


def iast_to_wisdomlib_slug(iast_word: str, *, c_as_ch: bool = False) -> str:
    """Convert IAST Sanskrit (e.g. 'vajramūṣā', 'chāyāśuṣka') to a Wisdom Library definition slug."""
    s = (iast_word or "").strip().lower()
    if c_as_ch:
        s = re.sub(r"c(?!h)", "ch", s)
    repl = (
        ("ś", "sh"), ("ṣ", "sh"), ("ṛ", "ri"), ("ṝ", "ri"), ("ḷ", "li"),
        ("ā", "a"), ("ī", "i"), ("ū", "u"), ("ṃ", "m"), ("ṁ", "m"),
        ("ḥ", "h"), ("ṅ", "n"), ("ñ", "n"), ("ṭ", "t"), ("ḍ", "d"), ("ṇ", "n"),
    )
    for a, b in repl:
        s = s.replace(a, b)
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def _query_wisdom_library(client: httpx.Client, iast_word: str) -> list[dict[str, str]]:
    """Probe Wisdom Library's dedicated `/definition/<slug>` encyclopedia/lexicon page (HTTP 200 vs 404)."""
    slugs = [iast_to_wisdomlib_slug(iast_word, c_as_ch=False)]
    alt = iast_to_wisdomlib_slug(iast_word, c_as_ch=True)
    if alt and alt != slugs[0]:
        slugs.append(alt)

    for slug in slugs:
        if len(slug) < 3:
            continue
        url = f"https://www.wisdomlib.org/definition/{slug}"
        resp = client.get(url)
        if resp.status_code == 429:
            time.sleep(2.0)
            resp = client.get(url)
        if resp.status_code != 200 or "/definition/" not in str(resp.url):
            continue
        html_txt = resp.text or ""
        t_m = re.search(r"<title>(.*?)</title>", html_txt, re.S | re.I)
        d_m = re.search(r'<meta[^>]+name=["\']description["\'][^>]+content=["\']([^"\']+)', html_txt, re.I)
        title = _clean_html_snippet(t_m.group(1), max_len=140) if t_m else iast_word
        desc = _clean_html_snippet(d_m.group(1), max_len=240) if d_m else ""
        if "page not found" in title.lower() or "welcome to wisdom library" in desc.lower():
            continue
        return [
            {
                "source": "Wisdom Library",
                "title": iast_word,
                "gloss": desc or title,
                "url": str(resp.url),
                "match_strength": "exact_headword",
            }
        ]
    return []


def lookup_word_online(
    audit_db_path: Path,
    domain: str,
    canonical_form: str,
    cluster_id: int | None = None,
    romanized: str = "",
    raw_surface_forms: list[str] | None = None,
    force_refresh: bool = False,
    rediscover_db_path: Path | None = None,
) -> dict[str, Any]:
    """Query live free online dictionaries for one word, cache in SQLite, and persist to `lexicon_audits`."""
    term = (canonical_form or "").strip()
    if not term:
        return {"hits": [], "checked_providers": [], "checked_at": "", "portal_links": []}

    q_term = (term[:-1] + "ς") if (domain == "greek_ancient" and term.endswith("σ")) else term
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    headers = {"User-Agent": "RediscoverPhilology/0.2 (https://github.com/rediscover; open scholarly lexicon lookup)"}

    # Choose domain-appropriate free online providers
    provider_specs: list[tuple[str, str]] = []
    if domain == "greek_ancient":
        provider_specs = [
            ("wikt_el", "Greek Wiktionary"),
            ("wikt_en", "EN Wiktionary"),
            ("wikt_fr", "FR Wiktionary"),
            ("wikidata", "Wikidata"),
        ]
    elif domain == "latin_medieval":
        provider_specs = [
            ("wikt_en", "EN Wiktionary"),
            ("wikt_fr", "FR Wiktionary"),
            ("wikt_la", "LA Wiktionary"),
            ("wikidata", "Wikidata"),
        ]
    elif domain == "sanskrit_ayurveda":
        provider_specs = [
            ("cdsl", "Cologne CDSL Live"),
            ("wisdomlib", "Wisdom Library"),
            ("wikt_en", "EN Wiktionary"),
            ("wikidata", "Wikidata"),
        ]
    else:
        provider_specs = [
            ("wikt_ar", "AR Wiktionary"),
            ("wikt_en", "EN Wiktionary"),
            ("wiki_ar", "AR Wikipedia"),
            ("wikidata_ar", "Wikidata"),
        ]
        # Check Sefaria Lexicon if any surface form is Hebrew-script (Cairo Genizah)
        heb_form = next((sf for sf in [term, *(raw_surface_forms or [])] if any("\u05d0" <= ch <= "\u05ea" for ch in sf)), "")
        if heb_form:
            provider_specs.insert(0, ("sefaria", "Sefaria (Jastrow/Klein/BDB)"))
        else:
            heb_form = ""

    aud = open_audit_db(audit_db_path)
    all_hits: list[dict[str, str]] = []
    checked_labels: list[str] = []
    seen_urls: set[str] = set()

    try:
        with httpx.Client(timeout=15.0, follow_redirects=True, headers=headers) as client:
            for pkey, plabel in provider_specs:
                checked_labels.append(plabel)
                cached_row = None if force_refresh else aud.execute(
                    "SELECT result_json FROM external_lookup_cache WHERE domain=? AND query_term=? AND provider=?",
                    (domain, q_term, pkey),
                ).fetchone()
                if cached_row is not None:
                    p_hits = json.loads(cached_row["result_json"] or "[]")
                    if isinstance(p_hits, dict):
                        p_hits = [p_hits] if p_hits.get("title") else []
                else:
                    p_hits = []
                    try:
                        _mw_map = {
                            "wikt_el": ("el.wiktionary.org", "Greek Wiktionary", False),
                            "wikt_en": ("en.wiktionary.org", "EN Wiktionary", False),
                            "wikt_fr": ("fr.wiktionary.org", "FR Wiktionary", False),
                            "wikt_la": ("la.wiktionary.org", "LA Wiktionary", False),
                            "wikt_ar": ("ar.wiktionary.org", "AR Wiktionary", False),
                            "wiki_ar": ("ar.wikipedia.org", "AR Wikipedia", True),
                        }
                        if pkey in _mw_map:
                            mw_host, mw_label, is_enc = _mw_map[pkey]
                            lang_hints = _DOMAIN_WIKT_LANG_HINTS.get(domain, ())
                            exact_hits = _query_mediawiki_exact_titles(
                                client,
                                mw_host,
                                mw_label,
                                [q_term],
                                is_encyclopedia=is_enc,
                                target_lang_hints=lang_hints,
                            ).get(q_term, [])
                            p_hits = exact_hits or _query_mediawiki_search(
                                client, mw_host, mw_label, q_term, limit=2, domain=domain
                            )
                        elif pkey == "wikidata":
                            p_hits = _query_wikidata(client, romanized or q_term, lang="en", limit=2)
                        elif pkey == "wikidata_ar":
                            p_hits = _query_wikidata(client, q_term, lang="ar", limit=2)
                        elif pkey == "sefaria" and heb_form:
                            p_hits = _query_sefaria_lexicon(client, heb_form, limit=2)
                        elif pkey == "cdsl":
                            p_hits = _query_cologne_cdsl(client, q_term)
                        elif pkey == "wisdomlib":
                            p_hits = _query_wisdom_library(client, q_term)
                    except Exception:
                        p_hits = []
                    with aud:
                        aud.execute(
                            "INSERT OR REPLACE INTO external_lookup_cache (domain, query_term, provider, result_json, fetched_at) VALUES (?, ?, ?, ?, ?)",
                            (domain, q_term, pkey, json.dumps(p_hits, ensure_ascii=False), now),
                        )

                for h in p_hits:
                    if isinstance(h, dict) and h.get("title"):
                        u = str(h.get("url") or "")
                        if u not in seen_urls:
                            seen_urls.add(u)
                            all_hits.append(h)

        # Sort exact headwords first and classify external dictionary indicator signal
        _strength_rank = {"exact_headword": 0, "fuzzy_search": 1, "encyclopedic": 2}
        all_hits.sort(key=lambda h: _strength_rank.get(str(h.get("match_strength") or ""), 3))
        ext_found_src = ""
        if cluster_id is not None:
            er = aud.execute(
                "SELECT external_found_source FROM lexicon_audits WHERE cluster_id = ?", (int(cluster_id),)
            ).fetchone()
            if er:
                ext_found_src = str(er["external_found_source"] or "")
        ext_signal, top_hit = classify_external_hits(
            domain,
            term,
            all_hits,
            checked_providers=checked_labels,
            external_found_source=ext_found_src,
        )

        # Persist online check provenance onto lexicon_audits when cluster_id is given
        if cluster_id is not None:
            cid = int(cluster_id)
            exists = aud.execute("SELECT 1 FROM lexicon_audits WHERE cluster_id = ?", (cid,)).fetchone()
            with aud:
                if exists:
                    aud.execute(
                        """
                        UPDATE lexicon_audits
                        SET external_hits_json = ?,
                            external_checked_providers_json = ?,
                            external_checked_at = ?,
                            external_dict_signal = ?,
                            updated_at = ?
                        WHERE cluster_id = ?
                        """,
                        (
                            json.dumps(all_hits[:10], ensure_ascii=False),
                            json.dumps(checked_labels, ensure_ascii=False),
                            now,
                            ext_signal,
                            now,
                            cid,
                        ),
                    )
                else:
                    # Insert lightweight audit record so provenance & external hits persist for any cluster
                    vk = term
                    dc, occ, old_ds, d_gloss, d_sum, d_cat, d_mys = 0, 0, "unchecked", "", "", "", 0
                    if rediscover_db_path and rediscover_db_path.exists():
                        try:
                            src = sqlite3.connect(f"file:{rediscover_db_path}?mode=ro", uri=True, timeout=10.0)
                            src.row_factory = sqlite3.Row
                            cr = src.execute(
                                """
                                SELECT c.variant_key, c.doc_count, c.total_occurrences, c.dict_status,
                                       COALESCE(d.english_gloss,'') AS dg, COALESCE(d.summary,'') AS ds,
                                       COALESCE(d.category,'') AS dc, COALESCE(d.is_mystery,0) AS dm
                                FROM clusters c LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
                                WHERE c.cluster_id = ?
                                """,
                                (cid,),
                            ).fetchone()
                            if cr:
                                vk, dc, occ, old_ds = cr["variant_key"], int(cr["doc_count"]), int(cr["total_occurrences"]), str(cr["dict_status"])
                                d_gloss, d_sum, d_cat, d_mys = str(cr["dg"]), str(cr["ds"]), str(cr["dc"]), int(cr["dm"])
                            src.close()
                        except sqlite3.Error:
                            pass
                    aud.execute(
                        """
                        INSERT INTO lexicon_audits (
                            cluster_id, domain, canonical_form, variant_key, doc_count, total_occurrences,
                            old_dict_status, new_dict_status, dossier_gloss, dossier_summary, dossier_category, dossier_is_mystery,
                            external_hits_json, external_checked_providers_json, external_checked_at, external_dict_signal,
                            semantic_verdict, audit_tier, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 'online_lookup', ?)
                        """,
                        (
                            cid, domain, term, vk, dc, occ, old_ds, old_ds,
                            d_gloss, d_sum, d_cat, d_mys,
                            json.dumps(all_hits[:10], ensure_ascii=False),
                            json.dumps(checked_labels, ensure_ascii=False),
                            now, ext_signal, now,
                        ),
                    )
    finally:
        aud.close()

    return {
        "cluster_id": cluster_id,
        "domain": domain,
        "query_term": q_term,
        "hits": all_hits[:10],
        "hit_count": len(all_hits),
        "external_dict_signal": ext_signal,
        "top_hit": top_hit,
        "checked_providers": checked_labels,
        "checked_at": now,
        "portal_links": build_external_portal_links(domain, term, romanized=romanized),
    }


def run_batch_online_lookup(
    rediscover_db_path: Path,
    audit_db_path: Path,
    domains: tuple[str, ...] = ALL_DOMAINS,
    limit_per_domain: int = 50,
    only_unchecked: bool = True,
    delay_s: float = 0.15,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Batch-check locally unmatched clusters against live online dictionaries (cached, zero GPU)."""
    src = sqlite3.connect(f"file:{rediscover_db_path}?mode=ro", uri=True, timeout=30.0)
    src.row_factory = sqlite3.Row
    aud = open_audit_db(audit_db_path)
    t0 = time.perf_counter()

    targets: list[tuple[str, int, str]] = []
    try:
        checked_set: set[int] = set()
        if only_unchecked:
            checked_set = {
                int(r[0]) for r in aud.execute("SELECT cluster_id FROM lexicon_audits WHERE external_checked_at != ''").fetchall()
            }
        for dom in domains:
            rows = src.execute(
                """
                SELECT cluster_id, canonical_form
                FROM clusters
                WHERE domain = ? AND dict_status IN ('unattested', 'unrecorded_variant')
                ORDER BY doc_count DESC, total_occurrences DESC
                LIMIT ?
                """,
                (dom, limit_per_domain * 3),
            ).fetchall()
            added = 0
            for r in rows:
                cid = int(r["cluster_id"])
                if only_unchecked and cid in checked_set:
                    continue
                targets.append((dom, cid, str(r["canonical_form"])))
                added += 1
                if added >= limit_per_domain:
                    break
    finally:
        src.close()
        aud.close()

    stats: dict[str, dict[str, int]] = {d: {"checked": 0, "with_hits": 0} for d in domains}
    total = len(targets)
    for idx, (dom, cid, cf) in enumerate(targets, 1):
        if progress_cb is not None:
            progress_cb((idx - 1) / max(1, total), f"[{idx}/{total}] Online dictionary check: {cf} ({dom})...")
        res = lookup_word_online(
            audit_db_path=audit_db_path,
            domain=dom,
            canonical_form=cf,
            cluster_id=cid,
            force_refresh=False,
            rediscover_db_path=rediscover_db_path,
        )
        stats.setdefault(dom, {"checked": 0, "with_hits": 0})
        stats[dom]["checked"] += 1
        if res.get("hit_count", 0) > 0:
            stats[dom]["with_hits"] += 1
        if delay_s > 0:
            time.sleep(delay_s)

    total_hits = sum(v["with_hits"] for v in stats.values())
    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checked": total,
        "with_hits": total_hits,
        "domains": stats,
        "summary": f"Online dictionary check complete: {total_hits}/{total} clusters returned external hits across {len(domains)} domain(s)",
    }


def _candidate_exact_titles(domain: str, canonical_form: str) -> list[str]:
    """Generate clean exact-headword candidates for a domain (e.g. final-sigma Greek, Arabic ة/ه)."""
    term = (canonical_form or "").strip()
    if not term:
        return []
    out: list[str] = []
    if domain == "greek_ancient":
        q = (term[:-1] + "ς") if term.endswith("σ") else term
        out.append(q)
    elif domain == "arabic_premodern":
        out.append(term)
        if term.endswith("ه") and len(term) >= 3:
            out.append(term[:-1] + "ة")
    elif domain == "latin_medieval":
        low = term.lower()
        out.append(low)
        cap = low.capitalize()
        if cap != low:
            out.append(cap)
    elif domain == "sanskrit_ayurveda":
        out.append(term)
        cap = term.capitalize()
        if cap != term:
            out.append(cap)
    else:
        out.append(term)
    return list(dict.fromkeys(out))


def run_fast_external_prescreen(
    rediscover_db_path: Path,
    audit_db_path: Path,
    *,
    domains: tuple[str, ...] = ALL_DOMAINS,
    only_with_dossiers: bool = True,
    only_unchecked: bool = True,
    limit_per_domain: int | None = None,
    include_cdsl: bool = True,
    include_wisdomlib: bool = True,
    include_greek_accent_search: bool = True,
    include_sefaria: bool = True,
    include_wikidata_fallback: bool = False,
    delay_s: float = 0.12,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Fast 50x-batched 0%-GPU online dictionary prescreen separating likely FPs from true unknowns.

    Strict Zero-Corpus-Pollution invariant: reads `rediscover.db` strictly read-only and persists
    external dictionary hits + `external_dict_signal` ONLY into `lexicon_audit.sqlite`.
    """
    t0 = time.perf_counter()
    src = sqlite3.connect(f"file:{rediscover_db_path}?mode=ro", uri=True, timeout=30.0)
    src.row_factory = sqlite3.Row
    aud = open_audit_db(audit_db_path)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    headers = {"User-Agent": "RediscoverPhilology/0.3 (https://github.com/Flokey82/rediscover; open scholarly philology project) python-httpx"}

    domain_mw_providers: dict[str, list[tuple[str, str, str, bool]]] = {
        "arabic_premodern": [
            ("wikt_ar_exact", "ar.wiktionary.org", "AR Wiktionary", False),
            ("wikt_en_exact", "en.wiktionary.org", "EN Wiktionary", False),
            ("wiki_ar_exact", "ar.wikipedia.org", "AR Wikipedia", True),
        ],
        "greek_ancient": [
            ("wikt_el_exact", "el.wiktionary.org", "Greek Wiktionary", False),
            ("wikt_en_exact", "en.wiktionary.org", "EN Wiktionary", False),
            ("wikt_fr_exact", "fr.wiktionary.org", "FR Wiktionary", False),
        ],
        "latin_medieval": [
            ("wikt_en_exact", "en.wiktionary.org", "EN Wiktionary", False),
            ("wikt_fr_exact", "fr.wiktionary.org", "FR Wiktionary", False),
            ("wikt_la_exact", "la.wiktionary.org", "LA Wiktionary", False),
            ("wiki_en_exact", "en.wikipedia.org", "EN Wikipedia", True),
        ],
        "sanskrit_ayurveda": [
            ("wikt_en_exact", "en.wiktionary.org", "EN Wiktionary", False),
            ("wiki_en_exact", "en.wikipedia.org", "EN Wikipedia", True),
        ],
    }

    summary_by_dom: dict[str, dict[str, Any]] = {}
    try:
        already_checked: set[int] = set()
        ext_found_map: dict[int, str] = {}
        for r in aud.execute(
            "SELECT cluster_id, external_dict_signal, external_found_source FROM lexicon_audits"
        ).fetchall():
            cid = int(r["cluster_id"])
            if r["external_found_source"]:
                ext_found_map[cid] = str(r["external_found_source"])
            if only_unchecked and str(r["external_dict_signal"] or "unchecked") != "unchecked":
                already_checked.add(cid)

        with httpx.Client(timeout=18.0, follow_redirects=True, headers=headers) as client:
            for d_idx, dom in enumerate(domains):
                doss_join = "JOIN dossiers d ON d.cluster_id = c.cluster_id" if only_with_dossiers else "LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id"
                rows = src.execute(
                    f"""
                    SELECT c.cluster_id, c.canonical_form, c.variant_key, c.variant_forms_json,
                           c.doc_count, c.total_occurrences, c.dict_status,
                           COALESCE(d.english_gloss, '') AS dg,
                           COALESCE(d.summary, '') AS ds,
                           COALESCE(d.category, '') AS dc,
                           COALESCE(d.is_mystery, 0) AS dm,
                           COALESCE(d.transliteration, '') AS dtr
                    FROM clusters c
                    {doss_join}
                    WHERE c.domain = ?
                      AND c.dict_status IN ('unattested', 'unrecorded_variant', 'dozy_only')
                    ORDER BY c.doc_count DESC, c.total_occurrences DESC
                    """,
                    (dom,),
                ).fetchall()

                targets = [dict(r) for r in rows if int(r["cluster_id"]) not in already_checked]
                if limit_per_domain is not None and limit_per_domain > 0:
                    targets = targets[:limit_per_domain]

                if not targets:
                    summary_by_dom[dom] = {"checked": 0, "signals": {}}
                    continue

                if progress_cb:
                    progress_cb(d_idx / max(1, len(domains)), f"[{dom}] Prescreening {len(targets):,} clusters (batched 50/req)...")

                # Gather hits + checked provider labels per cluster
                hits_by_cid: dict[int, list[dict[str, Any]]] = {int(t["cluster_id"]): [] for t in targets}
                seen_urls_by_cid: dict[int, set[str]] = {int(t["cluster_id"]): set() for t in targets}
                checked_labels_by_cid: dict[int, list[str]] = {int(t["cluster_id"]): [] for t in targets}

                def _add_hits(cid: int, new_hits: list[dict[str, Any]]) -> None:
                    su = seen_urls_by_cid[cid]
                    for h in new_hits:
                        if not isinstance(h, dict) or not h.get("title"):
                            continue
                        u = str(h.get("url") or h.get("title"))
                        if u not in su:
                            su.add(u)
                            hits_by_cid[cid].append(h)

                # --- STAGE A: 50-word batched exact-title MediaWiki probing ---
                cand_titles_by_cid = {
                    int(t["cluster_id"]): _candidate_exact_titles(dom, str(t["canonical_form"])) for t in targets
                }
                all_unique_titles = list(dict.fromkeys(ct for cts in cand_titles_by_cid.values() for ct in cts))

                for pkey, host, plabel, is_enc in domain_mw_providers.get(dom, []):
                    for cid in hits_by_cid:
                        checked_labels_by_cid[cid].append(plabel)
                    # Check cache first
                    cached_map: dict[str, list[dict[str, Any]]] = {}
                    for i in range(0, len(all_unique_titles), 250):
                        chunk = all_unique_titles[i : i + 250]
                        qsql = (
                            "SELECT query_term, result_json FROM external_lookup_cache "
                            "WHERE domain=? AND provider=? AND query_term IN (" + ",".join("?" * len(chunk)) + ")"
                        )
                        for cr in aud.execute(qsql, [dom, pkey, *chunk]).fetchall():
                            cached_map[str(cr["query_term"])] = json.loads(cr["result_json"] or "[]")

                    missing_titles = [t for t in all_unique_titles if t not in cached_map]
                    if missing_titles:
                        fetched = _query_mediawiki_exact_titles(
                            client,
                            host,
                            plabel,
                            missing_titles,
                            is_encyclopedia=is_enc,
                            target_lang_hints=_DOMAIN_WIKT_LANG_HINTS.get(dom, ()),
                        )
                        with aud:
                            aud.executemany(
                                "INSERT OR REPLACE INTO external_lookup_cache (domain, query_term, provider, result_json, fetched_at) VALUES (?, ?, ?, ?, ?)",
                                [
                                    (dom, mt, pkey, json.dumps(fetched[mt], ensure_ascii=False), now)
                                    for mt in missing_titles
                                    if mt in fetched
                                ],
                            )
                        cached_map.update(fetched)
                        if delay_s > 0:
                            time.sleep(delay_s)

                    for cid, cts in cand_titles_by_cid.items():
                        for ct in cts:
                            _add_hits(cid, cached_map.get(ct, []))

                # --- STAGE B: Domain-specific exact scholarly APIs ---
                if dom == "sanskrit_ayurveda" and include_cdsl:
                    for t in targets:
                        cid = int(t["cluster_id"])
                        if any(h.get("match_strength") == "exact_headword" for h in hits_by_cid[cid]):
                            continue
                        checked_labels_by_cid[cid].append("Cologne CDSL Live")
                        cf = str(t["canonical_form"]).strip()
                        crow = aud.execute(
                            "SELECT result_json FROM external_lookup_cache WHERE domain=? AND query_term=? AND provider='cdsl'",
                            (dom, cf),
                        ).fetchone()
                        if crow is not None:
                            p_hits = json.loads(crow["result_json"] or "[]")
                        else:
                            try:
                                p_hits = _query_cologne_cdsl(client, cf)
                            except Exception:
                                p_hits = []
                            with aud:
                                aud.execute(
                                    "INSERT OR REPLACE INTO external_lookup_cache (domain, query_term, provider, result_json, fetched_at) VALUES (?, ?, 'cdsl', ?, ?)",
                                    (dom, cf, json.dumps(p_hits, ensure_ascii=False), now),
                                )
                            if delay_s > 0:
                                time.sleep(delay_s)
                        _add_hits(cid, p_hits)

                if dom == "sanskrit_ayurveda" and include_wisdomlib:
                    for t in targets:
                        cid = int(t["cluster_id"])
                        if any(h.get("match_strength") == "exact_headword" for h in hits_by_cid[cid]):
                            continue
                        checked_labels_by_cid[cid].append("Wisdom Library")
                        cf = str(t["canonical_form"]).strip()
                        crow = aud.execute(
                            "SELECT result_json FROM external_lookup_cache WHERE domain=? AND query_term=? AND provider='wisdomlib'",
                            (dom, cf),
                        ).fetchone()
                        if crow is not None:
                            p_hits = json.loads(crow["result_json"] or "[]")
                        else:
                            try:
                                p_hits = _query_wisdom_library(client, cf)
                            except Exception:
                                p_hits = []
                            with aud:
                                aud.execute(
                                    "INSERT OR REPLACE INTO external_lookup_cache (domain, query_term, provider, result_json, fetched_at) VALUES (?, ?, 'wisdomlib', ?, ?)",
                                    (dom, cf, json.dumps(p_hits, ensure_ascii=False), now),
                                )
                            if delay_s > 0:
                                time.sleep(delay_s)
                        _add_hits(cid, p_hits)

                if dom == "arabic_premodern" and include_sefaria:
                    for t in targets:
                        cid = int(t["cluster_id"])
                        vforms = list((json.loads(t["variant_forms_json"] or "{}") or {}).keys())
                        heb_form = next(
                            (sf for sf in [str(t["canonical_form"]), *vforms] if any("\u05d0" <= ch <= "\u05ea" for ch in sf)),
                            "",
                        )
                        if not heb_form:
                            continue
                        checked_labels_by_cid[cid].append("Sefaria (Jastrow/Klein/BDB)")
                        crow = aud.execute(
                            "SELECT result_json FROM external_lookup_cache WHERE domain=? AND query_term=? AND provider='sefaria'",
                            (dom, heb_form),
                        ).fetchone()
                        if crow is not None:
                            p_hits = json.loads(crow["result_json"] or "[]")
                        else:
                            try:
                                p_hits = _query_sefaria_lexicon(client, heb_form, limit=2)
                            except Exception:
                                p_hits = []
                            with aud:
                                aud.execute(
                                    "INSERT OR REPLACE INTO external_lookup_cache (domain, query_term, provider, result_json, fetched_at) VALUES (?, ?, 'sefaria', ?, ?)",
                                    (dom, heb_form, json.dumps(p_hits, ensure_ascii=False), now),
                                )
                            if delay_s > 0:
                                time.sleep(delay_s)
                        _add_hits(cid, p_hits)

                if dom == "greek_ancient" and include_greek_accent_search:
                    # Greek corpus canonical forms are polytonic-stripped; search el/en Wiktionary to catch accented headwords!
                    for t in targets:
                        cid = int(t["cluster_id"])
                        if any(h.get("match_strength") == "exact_headword" for h in hits_by_cid[cid]):
                            continue
                        q_term = _candidate_exact_titles(dom, str(t["canonical_form"]))[0]
                        for pkey, host, plabel in (
                            ("wikt_el", "el.wiktionary.org", "Greek Wiktionary"),
                            ("wikt_en", "en.wiktionary.org", "EN Wiktionary"),
                        ):
                            crow = aud.execute(
                                "SELECT result_json FROM external_lookup_cache WHERE domain=? AND query_term=? AND provider=?",
                                (dom, q_term, pkey),
                            ).fetchone()
                            if crow is not None:
                                p_hits = json.loads(crow["result_json"] or "[]")
                            else:
                                try:
                                    p_hits = _query_mediawiki_search(client, host, plabel, q_term, limit=2, domain=dom)
                                except Exception:
                                    p_hits = []
                                with aud:
                                    aud.execute(
                                        "INSERT OR REPLACE INTO external_lookup_cache (domain, query_term, provider, result_json, fetched_at) VALUES (?, ?, ?, ?, ?)",
                                        (dom, q_term, pkey, json.dumps(p_hits, ensure_ascii=False), now),
                                    )
                                if delay_s > 0:
                                    time.sleep(delay_s)
                            _add_hits(cid, p_hits)
                            if any(h.get("match_strength") == "exact_headword" for h in hits_by_cid[cid]):
                                break

                # --- STAGE C: Optional Wikidata fallback for remaining 0-hit clusters ---
                if include_wikidata_fallback:
                    wd_lang = "ar" if dom == "arabic_premodern" else "en"
                    wd_pkey = "wikidata_ar" if dom == "arabic_premodern" else "wikidata"
                    for t in targets:
                        cid = int(t["cluster_id"])
                        if hits_by_cid[cid]:
                            continue
                        checked_labels_by_cid[cid].append("Wikidata")
                        q_wd = str(t["canonical_form"]).strip() if dom == "arabic_premodern" else (str(t["dtr"] or "").strip() or str(t["canonical_form"]).strip())
                        crow = aud.execute(
                            "SELECT result_json FROM external_lookup_cache WHERE domain=? AND query_term=? AND provider=?",
                            (dom, q_wd, wd_pkey),
                        ).fetchone()
                        if crow is not None:
                            p_hits = json.loads(crow["result_json"] or "[]")
                        else:
                            try:
                                p_hits = _query_wikidata(client, q_wd, lang=wd_lang, limit=2)
                            except Exception:
                                p_hits = []
                            with aud:
                                aud.execute(
                                    "INSERT OR REPLACE INTO external_lookup_cache (domain, query_term, provider, result_json, fetched_at) VALUES (?, ?, ?, ?, ?)",
                                    (dom, q_wd, wd_pkey, json.dumps(p_hits, ensure_ascii=False), now),
                                )
                            if delay_s > 0:
                                time.sleep(delay_s)
                        _add_hits(cid, p_hits)

                # Persist all classified results into lexicon_audits
                _strength_rank = {"exact_headword": 0, "fuzzy_search": 1, "encyclopedic": 2}
                sig_counts: dict[str, int] = {}
                existing_cids = {
                    int(r[0])
                    for r in aud.execute("SELECT cluster_id FROM lexicon_audits WHERE domain=?", (dom,)).fetchall()
                }
                upd_rows = []
                ins_rows = []
                for t in targets:
                    cid = int(t["cluster_id"])
                    chits = hits_by_cid[cid]
                    chits.sort(key=lambda h: _strength_rank.get(str(h.get("match_strength") or ""), 3))
                    provs = list(dict.fromkeys(checked_labels_by_cid[cid]))
                    sig, _ = classify_external_hits(
                        dom,
                        str(t["canonical_form"]),
                        chits,
                        checked_providers=provs,
                        external_found_source=ext_found_map.get(cid, ""),
                    )
                    sig_counts[sig] = sig_counts.get(sig, 0) + 1
                    hits_js = json.dumps(chits[:10], ensure_ascii=False)
                    provs_js = json.dumps(provs, ensure_ascii=False)
                    if cid in existing_cids:
                        upd_rows.append((hits_js, provs_js, now, sig, now, cid))
                    else:
                        ins_rows.append(
                            (
                                cid, dom, str(t["canonical_form"]), str(t["variant_key"]),
                                int(t["doc_count"]), int(t["total_occurrences"]),
                                str(t["dict_status"]), str(t["dict_status"]),
                                str(t["dg"]), str(t["ds"]), str(t["dc"]), int(t["dm"]),
                                hits_js, provs_js, now, sig, now,
                            )
                        )
                with aud:
                    if upd_rows:
                        aud.executemany(
                            """
                            UPDATE lexicon_audits
                            SET external_hits_json = ?,
                                external_checked_providers_json = ?,
                                external_checked_at = ?,
                                external_dict_signal = ?,
                                updated_at = ?
                            WHERE cluster_id = ?
                            """,
                            upd_rows,
                        )
                    if ins_rows:
                        aud.executemany(
                            """
                            INSERT INTO lexicon_audits (
                                cluster_id, domain, canonical_form, variant_key, doc_count, total_occurrences,
                                old_dict_status, new_dict_status, dossier_gloss, dossier_summary, dossier_category, dossier_is_mystery,
                                external_hits_json, external_checked_providers_json, external_checked_at, external_dict_signal,
                                semantic_verdict, audit_tier, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 'online_prescreen', ?)
                            """,
                            ins_rows,
                        )
                summary_by_dom[dom] = {"checked": len(targets), "signals": sig_counts}
    finally:
        src.close()
        aud.close()

    total_checked = sum(v["checked"] for v in summary_by_dom.values())
    agg_signals: dict[str, int] = {}
    for v in summary_by_dom.values():
        for k, n in (v.get("signals") or {}).items():
            agg_signals[k] = agg_signals.get(k, 0) + int(n)
    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checked": total_checked,
        "signals": agg_signals,
        "domains": summary_by_dom,
    }


def mark_cluster_found_externally(
    audit_db_path: Path,
    rediscover_db_path: Path,
    cluster_id: int,
    source_name: str,
    url: str = "",
    note: str = "",
    meaning_relation: str = "same_meaning",
    sync_cluster_status: bool = True,
) -> dict[str, Any]:
    """Human-mark a cluster as attested in an external dictionary (with source name, URL, and sense relation)."""
    src_name = (source_name or "").strip()
    if not src_name:
        raise ValueError("source_name is required (e.g., 'Logeion (LSJ)', 'Du Cange', 'Wiktionary')")
    clean_url = (url or "").strip()
    clean_note = (note or "").strip()
    rel = (meaning_relation or "same_meaning").strip().lower()
    if rel == "novel_sense":
        verdict = "known_novel_sense"
    elif rel == "dossier_error":
        verdict = "known_dossier_error"
    else:
        verdict = "found_externally"

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    cid = int(cluster_id)

    # Read cluster metadata from rediscover.db (and optionally record external attestation in dict_meta_json)
    rdb = sqlite3.connect(str(rediscover_db_path), timeout=30.0)
    rdb.row_factory = sqlite3.Row
    try:
        crow = rdb.execute(
            """
            SELECT c.domain, c.canonical_form, c.variant_key, c.doc_count, c.total_occurrences,
                   c.dict_status, c.dict_meta_json,
                   COALESCE(d.english_gloss,'') AS dg, COALESCE(d.summary,'') AS ds,
                   COALESCE(d.category,'') AS dc, COALESCE(d.is_mystery,0) AS dm
            FROM clusters c LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
            WHERE c.cluster_id = ?
            """,
            (cid,),
        ).fetchone()
        if not crow:
            raise ValueError(f"Cluster {cid} not found")
        dom = str(crow["domain"])
        cf = str(crow["canonical_form"])
        vk = str(crow["variant_key"])
        old_ds = str(crow["dict_status"])
        dmeta = json.loads(crow["dict_meta_json"] or "{}")

        if sync_cluster_status:
            dmeta["external_found"] = {
                "source": src_name,
                "url": clean_url,
                "note": clean_note,
                "meaning_relation": rel,
                "marked_at": now,
            }
            if clean_note and not dmeta.get("wiktionary_gloss"):
                dmeta["wiktionary_gloss"] = clean_note[:160]
            in_d = list(dmeta.get("in_dictionaries") or [])
            if src_name not in in_d:
                in_d.append(src_name)
            dmeta["in_dictionaries"] = in_d
            new_cluster_status = "found_externally" if old_ds in {"unattested", "unrecorded_variant", "unchecked"} else old_ds
            with rdb:
                rdb.execute(
                    "UPDATE clusters SET dict_status = ?, dict_meta_json = ? WHERE cluster_id = ?",
                    (new_cluster_status, json.dumps(dmeta, ensure_ascii=False), cid),
                )
        else:
            new_cluster_status = old_ds
    finally:
        rdb.close()

    reason_text = f"Found externally in {src_name}" + (f": {clean_note}" if clean_note else "")
    aud = open_audit_db(audit_db_path)
    try:
        exists = aud.execute("SELECT 1 FROM lexicon_audits WHERE cluster_id = ?", (cid,)).fetchone()
        with aud:
            if exists:
                aud.execute(
                    """
                    UPDATE lexicon_audits
                    SET external_found_source = ?,
                        external_found_url = ?,
                        external_found_note = ?,
                        external_dict_signal = 'confirmed_external_manual',
                        semantic_verdict = ?,
                        audit_tier = 'human_external',
                        audit_reason = ?,
                        updated_at = ?
                    WHERE cluster_id = ?
                    """,
                    (src_name, clean_url, clean_note, verdict, reason_text[:320], now, cid),
                )
            else:
                aud.execute(
                    """
                    INSERT INTO lexicon_audits (
                        cluster_id, domain, canonical_form, variant_key, doc_count, total_occurrences,
                        old_dict_status, new_dict_status, dossier_gloss, dossier_summary, dossier_category, dossier_is_mystery,
                        external_found_source, external_found_url, external_found_note, external_dict_signal,
                        semantic_verdict, audit_tier, audit_reason, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'confirmed_external_manual', ?, 'human_external', ?, ?)
                    """,
                    (
                        cid, dom, cf, vk, int(crow["doc_count"]), int(crow["total_occurrences"]),
                        old_ds, new_cluster_status, str(crow["dg"]), str(crow["ds"]), str(crow["dc"]), int(crow["dm"]),
                        src_name, clean_url, clean_note, verdict, reason_text[:320], now,
                    ),
                )
    finally:
        aud.close()

    return {
        "ok": True,
        "cluster_id": cid,
        "dict_status": new_cluster_status,
        "semantic_verdict": verdict,
        "external_dict_signal": "confirmed_external_manual",
        "external_found_source": src_name,
        "external_found_url": clean_url,
        "external_found_note": clean_note,
        "updated_at": now,
    }


def unmark_cluster_found_externally(
    audit_db_path: Path,
    rediscover_db_path: Path,
    cluster_id: int,
) -> dict[str, Any]:
    """Remove a manual 'found externally' mark and restore prior dict_status if applicable."""
    cid = int(cluster_id)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    prior_status = "unattested"
    aud = open_audit_db(audit_db_path)
    try:
        r = aud.execute(
            "SELECT domain, canonical_form, old_dict_status, new_dict_status, external_hits_json, external_checked_providers_json FROM lexicon_audits WHERE cluster_id = ?",
            (cid,),
        ).fetchone()
        if r:
            prior_status = str(r["old_dict_status"] or "unattested")
            recomputed_sig, _ = classify_external_hits(
                str(r["domain"]),
                str(r["canonical_form"]),
                json.loads(r["external_hits_json"] or "[]"),
                checked_providers=json.loads(r["external_checked_providers_json"] or "[]"),
                external_found_source="",
            )
            with aud:
                aud.execute(
                    """
                    UPDATE lexicon_audits
                    SET external_found_source = '',
                        external_found_url = '',
                        external_found_note = '',
                        external_dict_signal = ?,
                        semantic_verdict = 'pending',
                        audit_tier = 'unmarked',
                        audit_reason = '',
                        updated_at = ?
                    WHERE cluster_id = ?
                    """,
                    (recomputed_sig, now, cid),
                )
    finally:
        aud.close()

    rdb = sqlite3.connect(str(rediscover_db_path), timeout=30.0)
    rdb.row_factory = sqlite3.Row
    try:
        crow = rdb.execute("SELECT dict_status, dict_meta_json FROM clusters WHERE cluster_id = ?", (cid,)).fetchone()
        if crow:
            dmeta = json.loads(crow["dict_meta_json"] or "{}")
            dmeta.pop("external_found", None)
            restored = prior_status if crow["dict_status"] == "found_externally" else crow["dict_status"]
            with rdb:
                rdb.execute(
                    "UPDATE clusters SET dict_status = ?, dict_meta_json = ? WHERE cluster_id = ?",
                    (restored, json.dumps(dmeta, ensure_ascii=False), cid),
                )
    finally:
        rdb.close()
    return {"ok": True, "cluster_id": cid, "restored_status": prior_status}


# ---------------------------------------------------------------------------
# READ-ONLY QUERY HELPERS FOR EXPLORER UI
# ---------------------------------------------------------------------------

def _open_audit_ro(audit_db_path: Path) -> sqlite3.Connection | None:
    if not audit_db_path.exists():
        return None
    try:
        conn = sqlite3.connect(f"file:{audit_db_path}?mode=ro", uri=True, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn
    except sqlite3.Error:
        return None


def get_audit_summary(audit_db_path: Path, domain: str | None = None) -> dict[str, Any]:
    """Return compact audit verdict counts (for Mission Control chips & previews)."""
    conn = _open_audit_ro(audit_db_path)
    empty = {
        "exists": False,
        "domain": domain or "all",
        "total": 0,
        "verdicts": {
            "known_same_meaning": 0,
            "known_novel_sense": 0,
            "known_dossier_error": 0,
            "found_externally": 0,
            "ocr_or_proper_name": 0,
            "genuinely_unattested": 0,
            "pending": 0,
        },
        "external_signals": {
            "exact_headword_hit": 0,
            "fuzzy_or_proper_hit": 0,
            "zero_external_hits": 0,
            "confirmed_external_manual": 0,
            "unchecked": 0,
        },
        "pending_with_dossier": 0,
        "matched_needs_sense_check": 0,
        "found_externally": 0,
        "online_checked": 0,
        "online_with_hits": 0,
        "last_updated": "",
    }
    if conn is None:
        return empty
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(lexicon_audits)").fetchall()}
        where = "WHERE domain = ?" if (domain and domain != "all") else ""
        params = (domain,) if (domain and domain != "all") else ()
        vmap = dict(empty["verdicts"])
        smap = dict(empty["external_signals"])
        total = 0
        for r in conn.execute(f"SELECT semantic_verdict, COUNT(*) AS n FROM lexicon_audits {where} GROUP BY semantic_verdict", params):
            vmap[str(r["semantic_verdict"])] = int(r["n"])
            total += int(r["n"])
        if "external_dict_signal" in cols:
            for r in conn.execute(f"SELECT external_dict_signal, COUNT(*) AS n FROM lexicon_audits {where} GROUP BY external_dict_signal", params):
                smap[str(r["external_dict_signal"] or "unchecked")] = int(r["n"])
        ext_expr = (
            "SUM(CASE WHEN external_checked_at != '' THEN 1 ELSE 0 END) AS on_chk, "
            "SUM(CASE WHEN external_hits_json != '[]' AND external_hits_json != '' THEN 1 ELSE 0 END) AS on_hit, "
            "SUM(CASE WHEN external_found_source != '' THEN 1 ELSE 0 END) AS ext_found, "
            if "external_checked_at" in cols
            else "0 AS on_chk, 0 AS on_hit, 0 AS ext_found, "
        )
        row2 = conn.execute(
            f"""
            SELECT
                SUM(CASE WHEN semantic_verdict = 'pending' AND dossier_gloss != '' THEN 1 ELSE 0 END) AS p_doss,
                SUM(CASE WHEN semantic_verdict = 'pending' AND dossier_gloss != '' AND new_dict_status IN ('in_classical_dict', 'dozy_only', 'hebrew_known') THEN 1 ELSE 0 END) AS m_check,
                {ext_expr}
                MAX(updated_at) AS last_up
            FROM lexicon_audits {where}
            """,
            params,
        ).fetchone()
        return {
            "exists": True,
            "domain": domain or "all",
            "total": total,
            "verdicts": vmap,
            "external_signals": smap,
            "pending_with_dossier": int((row2["p_doss"] if row2 else 0) or 0),
            "matched_needs_sense_check": int((row2["m_check"] if row2 else 0) or 0),
            "found_externally": int((row2["ext_found"] if row2 else 0) or 0),
            "online_checked": int((row2["on_chk"] if row2 else 0) or 0),
            "online_with_hits": int((row2["on_hit"] if row2 else 0) or 0),
            "last_updated": str((row2["last_up"] if row2 else "") or ""),
        }
    except sqlite3.Error:
        return empty
    finally:
        conn.close()


def get_cluster_audit(audit_db_path: Path, cluster_id: int) -> dict[str, Any] | None:
    """Return a single cluster's lexicon audit & online-lookup provenance record (or None if unaudited)."""
    conn = _open_audit_ro(audit_db_path)
    if conn is None:
        return None
    try:
        r = conn.execute("SELECT * FROM lexicon_audits WHERE cluster_id = ?", (int(cluster_id),)).fetchone()
        if not r:
            return None
        keys = set(r.keys())
        tier = str(r["audit_tier"] or "")
        llm_model = str(r["llm_model_checked"] or "") if "llm_model_checked" in keys else ""
        if not llm_model and tier.startswith("tier2_llm:"):
            llm_model = tier[10:]
        llm_knows = r["llm_knows_word"] if "llm_knows_word" in keys else None
        if llm_knows is None and llm_model:
            llm_knows = 0 if str(r["semantic_verdict"]) == "genuinely_unattested" else 1
        ext_hits = json.loads(r["external_hits_json"] or "[]")
        ext_provs = json.loads(r["external_checked_providers_json"] or "[]") if "external_checked_providers_json" in keys else []
        ext_found_src = str(r["external_found_source"] or "") if "external_found_source" in keys else ""
        stored_sig = str(r["external_dict_signal"] or "") if "external_dict_signal" in keys else ""
        calc_sig, top_hit = classify_external_hits(
            str(r["domain"]),
            str(r["canonical_form"]),
            ext_hits,
            checked_providers=ext_provs,
            external_found_source=ext_found_src,
        )
        eff_sig = stored_sig if stored_sig and stored_sig != "unchecked" else calc_sig
        return {
            "cluster_id": int(r["cluster_id"]),
            "domain": str(r["domain"]),
            "old_dict_status": str(r["old_dict_status"]),
            "new_dict_status": str(r["new_dict_status"]),
            "matched_lemma": str(r["matched_lemma"] or ""),
            "matched_sources": json.loads(r["matched_sources_json"] or "[]"),
            "dict_gloss": str(r["dict_gloss"] or ""),
            "dict_senses": json.loads(r["dict_senses_json"] or "[]"),
            "compound_parts": json.loads(r["compound_parts_json"] or "[]"),
            "sense_similarity": r["sense_similarity"],
            "semantic_verdict": str(r["semantic_verdict"]),
            "audit_tier": tier,
            "audit_reason": str(r["audit_reason"] or ""),
            "llm_model_checked": llm_model,
            "llm_knows_word": None if llm_knows is None else bool(llm_knows),
            "external_hits": ext_hits,
            "external_hit_count": len(ext_hits),
            "external_dict_signal": eff_sig,
            "external_top_source": str(top_hit.get("source") or ""),
            "external_top_title": str(top_hit.get("title") or ""),
            "external_top_url": str(top_hit.get("url") or ""),
            "external_top_gloss": str(top_hit.get("gloss") or ""),
            "external_checked_providers": ext_provs,
            "external_checked_at": str(r["external_checked_at"] or "") if "external_checked_at" in keys else "",
            "external_found_source": ext_found_src,
            "external_found_url": str(r["external_found_url"] or "") if "external_found_url" in keys else "",
            "external_found_note": str(r["external_found_note"] or "") if "external_found_note" in keys else "",
            "updated_at": str(r["updated_at"] or ""),
        }
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def get_audit_map_for_clusters(audit_db_path: Path, cluster_ids: list[int]) -> dict[int, dict[str, Any]]:
    """Bulk-fetch compact audit verdicts & online dictionary indicators for a set of cluster IDs."""
    if not cluster_ids:
        return {}
    conn = _open_audit_ro(audit_db_path)
    if conn is None:
        return {}
    out: dict[int, dict[str, Any]] = {}
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(lexicon_audits)").fetchall()}
        extra_cols = []
        for col in (
            "external_found_source",
            "external_found_url",
            "llm_model_checked",
            "llm_knows_word",
            "external_dict_signal",
            "external_hits_json",
            "external_checked_providers_json",
        ):
            if col in cols:
                extra_cols.append(col)
        extra_sel = (", " + ", ".join(extra_cols)) if extra_cols else ""
        for i in range(0, len(cluster_ids), 250):
            chunk = [int(c) for c in cluster_ids[i : i + 250]]
            q = (
                f"SELECT cluster_id, domain, canonical_form, semantic_verdict, audit_tier, audit_reason{extra_sel} "
                "FROM lexicon_audits WHERE cluster_id IN (" + ",".join("?" * len(chunk)) + ")"
            )
            for r in conn.execute(q, chunk):
                keys = set(r.keys())
                ext_hits = json.loads(r["external_hits_json"] or "[]") if "external_hits_json" in keys else []
                ext_provs = json.loads(r["external_checked_providers_json"] or "[]") if "external_checked_providers_json" in keys else []
                ext_found_src = str(r["external_found_source"] or "") if "external_found_source" in keys else ""
                stored_sig = str(r["external_dict_signal"] or "") if "external_dict_signal" in keys else ""
                calc_sig, top_hit = classify_external_hits(
                    str(r["domain"]),
                    str(r["canonical_form"]),
                    ext_hits,
                    checked_providers=ext_provs,
                    external_found_source=ext_found_src,
                )
                eff_sig = stored_sig if stored_sig and stored_sig != "unchecked" else calc_sig
                out[int(r["cluster_id"])] = {
                    "semantic_verdict": str(r["semantic_verdict"]),
                    "audit_tier": str(r["audit_tier"]),
                    "audit_reason": str(r["audit_reason"] or ""),
                    "external_dict_signal": eff_sig,
                    "external_hit_count": len(ext_hits),
                    "external_top_source": str(top_hit.get("source") or ""),
                    "external_top_url": str(top_hit.get("url") or ""),
                    "external_top_gloss": str(top_hit.get("gloss") or ""),
                    "external_found_source": ext_found_src,
                    "external_found_url": str(r["external_found_url"] or "") if "external_found_url" in keys else "",
                    "llm_model_checked": str(r["llm_model_checked"] or "") if "llm_model_checked" in keys else "",
                    "llm_knows_word": None if ("llm_knows_word" not in keys or r["llm_knows_word"] is None) else bool(r["llm_knows_word"]),
                }
    except sqlite3.Error:
        return {}
    finally:
        conn.close()
    return out


def list_cluster_ids_by_external_signal(
    audit_db_path: Path,
    signal: str,
    domain: str | None = None,
    limit: int = 500,
) -> list[int]:
    """Return cluster IDs matching an `external_dict_signal` (ordered by doc_count DESC)."""
    conn = _open_audit_ro(audit_db_path)
    if conn is None:
        return []
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(lexicon_audits)").fetchall()}
        if "external_dict_signal" not in cols:
            return []
        if domain and domain != "all":
            rows = conn.execute(
                "SELECT cluster_id FROM lexicon_audits WHERE domain = ? AND external_dict_signal = ? ORDER BY doc_count DESC, total_occurrences DESC LIMIT ?",
                (domain, signal, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT cluster_id FROM lexicon_audits WHERE external_dict_signal = ? ORDER BY doc_count DESC, total_occurrences DESC LIMIT ?",
                (signal, limit),
            ).fetchall()
        return [int(r["cluster_id"]) for r in rows]
    except sqlite3.Error:
        return []
    finally:
        conn.close()


def list_cluster_ids_by_audit_verdict(
    audit_db_path: Path,
    verdict: str,
    domain: str | None = None,
    limit: int = 500,
) -> list[int]:
    """Return cluster IDs matching a semantic_verdict (ordered by doc_count DESC)."""
    conn = _open_audit_ro(audit_db_path)
    if conn is None:
        return []
    try:
        if domain and domain != "all":
            rows = conn.execute(
                "SELECT cluster_id FROM lexicon_audits WHERE domain = ? AND semantic_verdict = ? ORDER BY doc_count DESC, total_occurrences DESC LIMIT ?",
                (domain, verdict, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT cluster_id FROM lexicon_audits WHERE semantic_verdict = ? ORDER BY doc_count DESC, total_occurrences DESC LIMIT ?",
                (verdict, limit),
            ).fetchall()
        return [int(r["cluster_id"]) for r in rows]
    except sqlite3.Error:
        return []
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# REPORT GENERATOR & OPTIONAL WAL-SAFE DB SYNC
# ---------------------------------------------------------------------------

def generate_lexicon_audit_report(
    audit_db_path: Path,
    output_md_path: Path = Path("data/research_reports/lexicon_audit_report.md"),
) -> dict[str, Any]:
    """Generate a scholarly Markdown summary of the multi-tier lexicon audit."""
    aud = open_audit_db(audit_db_path)
    lines: list[str] = [
        "# Rediscover Multi-Tier Lexicon Audit & Sense-Shift Report",
        "",
        f"Generated: `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`",
        "",
        "## 1. Domain Summary (Before vs. After Upgraded Dictionaries + Audit)",
        "",
        "| Domain | Audited | Newly Attested (Local) | OCR / Proper Name | Known (Same Meaning) | ★ Novel Sense / Shift | ⚠ Dossier Error | Genuinely Unattested | Pending |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    totals: dict[str, int] = {}
    try:
        for dom in ALL_DOMAINS:
            total = aud.execute("SELECT COUNT(*) FROM lexicon_audits WHERE domain=?", (dom,)).fetchone()[0]
            if not total:
                continue
            newly_att = aud.execute(
                "SELECT COUNT(*) FROM lexicon_audits WHERE domain=? AND new_dict_status IN ('in_classical_dict', 'dozy_only', 'hebrew_known')",
                (dom,),
            ).fetchone()[0]
            vmap = {
                r["semantic_verdict"]: int(r["n"])
                for r in aud.execute(
                    "SELECT semantic_verdict, COUNT(*) AS n FROM lexicon_audits WHERE domain=? GROUP BY semantic_verdict",
                    (dom,),
                )
            }
            lines.append(
                f"| `{dom}` | {total:,} | {newly_att:,} | {vmap.get('ocr_or_proper_name', 0):,} | "
                f"{vmap.get('known_same_meaning', 0):,} | **{vmap.get('known_novel_sense', 0):,}** | "
                f"**{vmap.get('known_dossier_error', 0):,}** | {vmap.get('genuinely_unattested', 0):,} | "
                f"{vmap.get('pending', 0):,} |"
            )
            totals[dom] = total

        # Section 2: Novel Senses / Semantic Shifts
        lines.extend(["", "## 2. ★ Potential Novel Senses / Semantic Shifts (`known_novel_sense`)", ""])
        novel = aud.execute(
            """
            SELECT domain, canonical_form, doc_count, matched_lemma, dict_gloss, dossier_gloss, audit_reason
            FROM lexicon_audits
            WHERE semantic_verdict = 'known_novel_sense'
            ORDER BY doc_count DESC, total_occurrences DESC
            LIMIT 40
            """
        ).fetchall()
        if novel:
            lines.append("| Domain | Form | Docs | Dict Lemma | Dictionary Gloss | Our Contextual Dossier | Audit Note |")
            lines.append("|---|---|---:|---|---|---|---|")
            for r in novel:
                lines.append(
                    f"| `{r['domain']}` | **{r['canonical_form']}** | {r['doc_count']} | {r['matched_lemma'] or '—'} | "
                    f"{str(r['dict_gloss'] or '—').replace('|','/')[:70]} | "
                    f"{str(r['dossier_gloss'] or '').replace('|','/')[:70]} | "
                    f"{str(r['audit_reason'] or '').replace('|','/')[:120]} |"
                )
        else:
            lines.append("_None flagged yet (run Tier 2 batched LLM audit to populate)._")

        # Section 3: Dossier Corrections
        lines.extend(["", "## 3. ⚠ Contextual Dossier Errors Caught by Lexicons (`known_dossier_error`)", ""])
        derrs = aud.execute(
            """
            SELECT domain, canonical_form, doc_count, matched_lemma, dict_gloss, dossier_gloss, audit_reason
            FROM lexicon_audits
            WHERE semantic_verdict = 'known_dossier_error'
            ORDER BY doc_count DESC, total_occurrences DESC
            LIMIT 40
            """
        ).fetchall()
        if derrs:
            lines.append("| Domain | Form | Docs | Dict Lemma | Dictionary Gloss | Dossier Guessed | Correction Note |")
            lines.append("|---|---|---:|---|---|---|---|")
            for r in derrs:
                lines.append(
                    f"| `{r['domain']}` | **{r['canonical_form']}** | {r['doc_count']} | {r['matched_lemma'] or '—'} | "
                    f"{str(r['dict_gloss'] or '—').replace('|','/')[:70]} | "
                    f"{str(r['dossier_gloss'] or '').replace('|','/')[:70]} | "
                    f"{str(r['audit_reason'] or '').replace('|','/')[:120]} |"
                )
        else:
            lines.append("_None flagged yet._")

        # Section 4: Top Genuinely Unattested Mysteries
        lines.extend(["", "## 4. ★ Top Genuinely Unattested Mysteries (`genuinely_unattested`)", ""])
        gen = aud.execute(
            """
            SELECT domain, canonical_form, doc_count, total_occurrences, dossier_gloss, audit_reason
            FROM lexicon_audits
            WHERE semantic_verdict = 'genuinely_unattested'
            ORDER BY doc_count DESC, total_occurrences DESC
            LIMIT 40
            """
        ).fetchall()
        if gen:
            lines.append("| Domain | Form | Docs | Occ | Contextual Dossier | Audit Note |")
            lines.append("|---|---|---:|---:|---|---|")
            for r in gen:
                lines.append(
                    f"| `{r['domain']}` | **{r['canonical_form']}** | {r['doc_count']} | {r['total_occurrences']} | "
                    f"{str(r['dossier_gloss'] or '—').replace('|','/')[:70]} | "
                    f"{str(r['audit_reason'] or '').replace('|','/')[:120]} |"
                )
        else:
            lines.append("_None flagged yet._")
    finally:
        aud.close()

    output_md_path.parent.mkdir(parents=True, exist_ok=True)
    output_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report_path": str(output_md_path), "domains_audited": totals}
