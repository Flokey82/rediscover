"""LLM-Powered Ancient Correspondence, Signed Interaction & Gossip Extractor + Prosopography Skeptic.

Shares Rediscover's `LLMRouter` (LemonadeSDK SSE + JSON salvage) and Leiden community detection,
operating exclusively on `SocialStore` (`data/social.db`).
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from typing import Any

from rediscover.social.store import SocialStore, build_date_filter_sql


LETTER_EXTRACTION_SYSTEM_PROMPT = """You are an expert social historian, papyrologist, and philologist analyzing ancient and medieval personal letters, merchant correspondence, and everyday documents.

Read the provided historical letter (original text, any existing scholarly translation or description, and metadata) and extract:
1. A clean, readable English translation (or polished translation if an English translation/summary is already supplied) and a crisp 1-2 sentence summary.
2. All named people (sender, recipient, letter carriers/messengers, family members, business partners, officials, rivals, or third parties talked about). NEVER invent names not present in the text/metadata; if a sender or recipient is unnamed/fragmentary, use descriptive labels like "Unnamed Sender (Fustat)" only if clearly an actor in an interaction, otherwise omit.
3. Directed social interactions between pairs of people (`src -> dst`) with signed polarity (`-1.0` hostile/angry/accusing to `+1.0` warm/trusting/praising).
4. Third-party opinions & gossip (`speaker` writing to `audience` expressing an opinion, complaint, praise, warning, suspicion, or rumor about `target`). Mark `is_gossip: true` whenever `speaker` is talking about a third party `target` who is not the `audience`!

CRITICAL RIGOR RULES:
- Ground EVERY interaction and opinion in the actual text or scholarly description provided. Never fabricate drama!
- Keep `quote` short (<= 160 chars) in English reflecting the exact basis from the letter.
- Normalize each person's name consistently within this letter (e.g. always use "Nahray b. Nissim", not half "Nahray" and half "Abu Yahya").

Return ONLY a valid JSON object matching this exact schema:
{
  "english_translation": "Faithful, readable English translation of the letter (or best-effort summary translation if fragmentary).",
  "english_summary": "1-2 sentence plain-English summary of what happens in this letter.",
  "tone": "warm | anxious | angry | deferential | gossipy | businesslike | pleading | threatening | neutral",
  "topics": ["debt", "trade", "family_drama", "gossip", "fraud", "health", "politics", "favor", "travel", "marriage_divorce", "religion", "military"],
  "sender": {"name": "Name or ''", "patronymic_or_role": "e.g. 'son of Herakleides, strategos' or ''"},
  "recipient": {"name": "Name or ''", "patronymic_or_role": "e.g. 'mother' or 'merchant in Fustat' or ''"},
  "mentioned_people": [
    {"name": "Person name", "patronymic_or_role": "title, family relation, or patronymic", "role_in_letter": "carrier | subject | family | official | rival | witness | mentioned"}
  ],
  "interactions": [
    {
      "src": "Actor A name",
      "dst": "Actor B name",
      "kind": "trusts | asks_favor | owes_debt | complains_about | accuses | praises | warns | commands | sends_goods | kinship | business_partner | threatens | vouches_for | invites | apologizes",
      "sign": "positive | negative | neutral",
      "polarity": 0.5,
      "topic": "debt | trade | family_drama | gossip | fraud | health | politics | favor | travel | marriage_divorce | religion | military | general",
      "summary": "1-sentence description of the relationship/interaction",
      "quote": "Short grounded English quote/excerpt from the letter",
      "confidence": "high | medium | low"
    }
  ],
  "opinions": [
    {
      "speaker": "Who expresses the opinion (usually sender)",
      "audience": "Who they are telling (usually recipient, or '')",
      "target": "Who the opinion/gossip is about",
      "polarity": -0.7,
      "stance": "praise | trust | sympathy | neutral | suspicion | complaint | accusation | gossip_scandal | anger",
      "topic": "debt | trade | family_drama | gossip | fraud | health | politics | favor | travel | marriage_divorce | religion | military | general",
      "claim": "1-sentence summary of what speaker says/claims about target",
      "quote": "Short grounded English quote/excerpt",
      "is_gossip": true,
      "confidence": "high | medium | low"
    }
  ]
}"""


PROSOPOGRAPHY_SKEPTIC_PROMPT = """You are an adversarial Prosopography Skeptic (expert in ancient & medieval identity disambiguation).

Ancient archives are plagued by homonymous names (dozens of people named Apollonios, Ptolemaios, Yusuf, Ibrahim, Flavius, etc.).
Given ONE candidate actor node and all letters, dates, places, patronymics, and roles currently linked to them, audit whether these mentions genuinely belong to ONE historical person or if 2+ distinct people were accidentally conflated.

Check for:
1. IMPOSSIBLE LIFESPAN: Letters spanning > 65–70 years without clear generational continuity.
2. CONFLICTING PATRONYMICS OR ROLES: e.g. "son of Herakleides" vs "son of Ammonios", or "military prefect" vs "estate carpenter".
3. DISJOINT GEOGRAPHIES / SOCIAL CIRCLES with no overlapping correspondents.

Return ONLY a valid JSON object:
{
  "verdict": "coherent | uncertain | likely_conflated",
  "risk_score": 0.0,
  "summary": "2-3 sentence blunt prosopographical assessment.",
  "suspected_identities": [
    {
      "label": "Distinct person label (e.g. 'Apollonios the dioiketes, 250s BCE')",
      "date_span": "e.g. 258-246 BCE",
      "place": "e.g. Alexandria / Philadelphia",
      "letter_ids": ["exact letter_id"],
      "rationale": "Why these belong together and differ from the others"
    }
  ]
}"""


def _clamp_polarity(val: Any, sign_hint: str = "neutral") -> float:
    try:
        x = float(val)
        return round(max(-1.0, min(1.0, x)), 2)
    except Exception:
        if sign_hint == "positive":
            return 0.5
        if sign_hint == "negative":
            return -0.5
        return 0.0


def extract_letter_social_graph(
    store: SocialStore,
    router: Any,
    letter_id: str,
    model: str | None = None,
) -> dict[str, Any]:
    """Run Lemonade LLM extraction on one letter, resolve actors, and persist signed edges + opinions."""
    detail = store.get_letter_detail(letter_id)
    if not detail:
        raise ValueError(f"Letter '{letter_id}' not found")

    archive = str(detail["archive"])
    date_ce = detail.get("date_ce")
    origin = str(detail.get("origin_place") or "")
    dest = str(detail.get("dest_place") or "")
    meta = detail.get("metadata") or {}
    pgp_desc = str(meta.get("description") or "").strip()

    # On-demand scholarly English translation hydration for Oracc SAAo / Amarna letters!
    if not (detail.get("english_text") or "").strip() and meta.get("oracc_project") and meta.get("oracc_id"):
        try:
            from rediscover.social.fetchers import fetch_oracc_english_translation

            hydrated = fetch_oracc_english_translation(str(meta["oracc_project"]), str(meta["oracc_id"]))
            if hydrated:
                detail["english_text"] = hydrated[:8000]
                with store._lock, store.conn:
                    store.conn.execute(
                        "UPDATE letters SET english_text = ? WHERE letter_id = ?",
                        (detail["english_text"], letter_id),
                    )
                    store._sync_letter_fts(letter_id)
        except Exception:
            pass

    prompt_parts = [
        f"Archive: {archive} | Language: {detail.get('language') or 'unknown'}",
        f"Letter ID: {letter_id} | Title: {detail.get('title') or letter_id}",
        f"Date: {detail.get('date_display') or (f'{date_ce} CE' if date_ce is not None else 'undated')}",
        f"Sender (metadata): {detail.get('sender_raw') or 'unknown'} | Recipient (metadata): {detail.get('recipient_raw') or 'unknown'}",
        f"Origin: {origin or 'unknown'} -> Destination: {dest or 'unknown'}",
    ]
    if pgp_desc:
        prompt_parts.append(f"\nScholarly Catalog Description:\n{pgp_desc[:1800]}")
    if detail.get("english_text"):
        prompt_parts.append(f"\nExisting English Translation:\n{str(detail['english_text'])[:3200]}")
    if detail.get("raw_text"):
        prompt_parts.append(f"\nOriginal Text:\n{str(detail['raw_text'])[:3500]}")

    parsed, model_used = router.chat_json(
        system_prompt=LETTER_EXTRACTION_SYSTEM_PROMPT,
        user_prompt="\n".join(prompt_parts),
        model=model,
        role="dossier",
        temperature=0.15,
    )

    eng_trans = str(parsed.get("english_translation") or detail.get("english_text") or "").strip()
    eng_sum = str(parsed.get("english_summary") or "").strip()
    tone = str(parsed.get("tone") or "neutral").strip().lower()
    topics = [str(t).strip().lower() for t in (parsed.get("topics") or []) if str(t).strip()][:8]

    # Collect & resolve all actors mentioned in this letter
    actor_map: dict[str, int] = {}

    def _register_person(name: str, role_hint: str, role_in_letter: str, place: str = "") -> int | None:
        clean = (name or "").strip()
        if not clean or clean.lower() in {"unknown", "none", "n/a", "unnamed", "anonymous"}:
            return None
        key = clean.lower()
        aid = actor_map.get(key)
        if aid is None:
            aid = store.upsert_actor(
                archive=archive,
                name=clean,
                patronymic_or_role=role_hint,
                place=place,
                date_ce=date_ce,
            )
            actor_map[key] = aid
        with store._lock, store.conn:
            store.conn.execute(
                """
                INSERT OR IGNORE INTO actor_mentions (letter_id, actor_id, surface_name, role_in_letter, role_hint)
                VALUES (?, ?, ?, ?, ?)
                """,
                (letter_id, aid, clean, role_in_letter, (role_hint or "")[:160]),
            )
        return aid

    # Clear prior extraction records for this letter cleanly before writing fresh ones
    with store._lock, store.conn:
        store.conn.execute("DELETE FROM actor_mentions WHERE letter_id = ?", (letter_id,))
        store.conn.execute("DELETE FROM interactions WHERE letter_id = ?", (letter_id,))
        store.conn.execute("DELETE FROM opinions WHERE letter_id = ?", (letter_id,))

    sender_obj = parsed.get("sender") if isinstance(parsed.get("sender"), dict) else {}
    recip_obj = parsed.get("recipient") if isinstance(parsed.get("recipient"), dict) else {}
    sender_name = str(sender_obj.get("name") or detail.get("sender_raw") or "").strip()
    recip_name = str(recip_obj.get("name") or detail.get("recipient_raw") or "").strip()

    sender_aid = _register_person(sender_name, str(sender_obj.get("patronymic_or_role") or ""), "sender", origin)
    recip_aid = _register_person(recip_name, str(recip_obj.get("patronymic_or_role") or ""), "recipient", dest)

    for mp in (parsed.get("mentioned_people") if isinstance(parsed.get("mentioned_people"), list) else []):
        if not isinstance(mp, dict):
            continue
        _register_person(
            str(mp.get("name") or ""),
            str(mp.get("patronymic_or_role") or ""),
            str(mp.get("role_in_letter") or "mentioned").strip().lower(),
        )

    inter_saved = 0
    for it in (parsed.get("interactions") if isinstance(parsed.get("interactions"), list) else []):
        if not isinstance(it, dict):
            continue
        src_n = str(it.get("src") or "").strip()
        dst_n = str(it.get("dst") or "").strip()
        if not src_n or not dst_n or src_n.lower() == dst_n.lower():
            continue
        src_id = _register_person(src_n, "", "mentioned")
        dst_id = _register_person(dst_n, "", "mentioned")
        if src_id is None or dst_id is None or src_id == dst_id:
            continue
        sign = str(it.get("sign") or "neutral").strip().lower()
        if sign not in {"positive", "negative", "neutral"}:
            sign = "neutral"
        pol = _clamp_polarity(it.get("polarity"), sign)
        if pol > 0.15:
            sign = "positive"
        elif pol < -0.15:
            sign = "negative"
        with store._lock, store.conn:
            store.conn.execute(
                """
                INSERT INTO interactions (
                    letter_id, archive, src_actor_id, dst_actor_id, kind, sign, polarity,
                    topic, summary, quote, confidence, date_ce, model_used
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    letter_id,
                    archive,
                    src_id,
                    dst_id,
                    str(it.get("kind") or "interacts").strip().lower(),
                    sign,
                    pol,
                    str(it.get("topic") or "general").strip().lower(),
                    str(it.get("summary") or "").strip()[:300],
                    str(it.get("quote") or "").strip()[:240],
                    str(it.get("confidence") or "medium").strip().lower(),
                    date_ce,
                    model_used,
                ),
            )
            inter_saved += 1

    op_saved = 0
    for op in (parsed.get("opinions") if isinstance(parsed.get("opinions"), list) else []):
        if not isinstance(op, dict):
            continue
        sp_n = str(op.get("speaker") or sender_name or "").strip()
        au_n = str(op.get("audience") or recip_name or "").strip()
        tg_n = str(op.get("target") or "").strip()
        if not sp_n or not tg_n or sp_n.lower() == tg_n.lower():
            continue
        sp_id = _register_person(sp_n, "", "mentioned")
        tg_id = _register_person(tg_n, "", "subject")
        au_id = _register_person(au_n, "", "mentioned") if (au_n and au_n.lower() != sp_n.lower()) else None
        if sp_id is None or tg_id is None or sp_id == tg_id:
            continue
        stance = str(op.get("stance") or "neutral").strip().lower()
        pol = _clamp_polarity(
            op.get("polarity"),
            "negative" if stance in {"suspicion", "complaint", "accusation", "gossip_scandal", "anger"} else ("positive" if stance in {"praise", "trust", "sympathy"} else "neutral"),
        )
        is_gossip = bool(op.get("is_gossip", au_id is not None and au_id != tg_id))
        with store._lock, store.conn:
            store.conn.execute(
                """
                INSERT INTO opinions (
                    letter_id, archive, speaker_actor_id, audience_actor_id, target_actor_id,
                    polarity, stance, topic, claim, quote, is_gossip, confidence, date_ce, model_used
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    letter_id,
                    archive,
                    sp_id,
                    au_id,
                    tg_id,
                    pol,
                    stance,
                    str(op.get("topic") or "gossip").strip().lower(),
                    str(op.get("claim") or "").strip()[:320],
                    str(op.get("quote") or "").strip()[:240],
                    1 if is_gossip else 0,
                    str(op.get("confidence") or "medium").strip().lower(),
                    date_ce,
                    model_used,
                ),
            )
            op_saved += 1

    # Always ensure at least a correspondent edge between sender & recipient if both exist and no interaction was listed
    if sender_aid and recip_aid and sender_aid != recip_aid and inter_saved == 0:
        with store._lock, store.conn:
            store.conn.execute(
                """
                INSERT INTO interactions (
                    letter_id, archive, src_actor_id, dst_actor_id, kind, sign, polarity,
                    topic, summary, quote, confidence, date_ce, model_used
                ) VALUES (?, ?, ?, ?, 'corresponds_with', 'neutral', 0.1, 'general', ?, '', 'high', ?, ?)
                """,
                (letter_id, archive, sender_aid, recip_aid, eng_sum[:240] or "Exchanged correspondence", date_ce, model_used),
            )
            inter_saved += 1

    with store._lock, store.conn:
        store.conn.execute(
            """
            UPDATE letters
            SET sender_raw = CASE WHEN ? != '' THEN ? ELSE sender_raw END,
                recipient_raw = CASE WHEN ? != '' THEN ? ELSE recipient_raw END,
                english_text = CASE WHEN ? != '' THEN ? ELSE english_text END,
                english_summary = ?,
                tone = ?,
                topics_json = ?,
                extracted = 1,
                model_used = ?,
                extracted_at = datetime('now')
            WHERE letter_id = ?
            """,
            (
                sender_name, sender_name,
                recip_name, recip_name,
                eng_trans, eng_trans,
                eng_sum,
                tone,
                json.dumps(topics, ensure_ascii=False),
                model_used,
                letter_id,
            ),
        )
        store._sync_letter_fts(letter_id)

    store.refresh_actor_metrics(archive)
    return {
        "letter_id": letter_id,
        "archive": archive,
        "model_used": model_used,
        "actors_resolved": len(actor_map),
        "interactions_extracted": inter_saved,
        "opinions_extracted": op_saved,
        "letter": store.get_letter_detail(letter_id),
    }


def build_signed_social_graph(
    store: SocialStore,
    archive: str | None = None,
    sign_filter: str = "",
    min_mentions: int = 1,
    limit_nodes: int = 110,
    date_from: int | None = None,
    date_to: int | None = None,
    include_undated: bool = False,
) -> dict[str, Any]:
    """Build Cytoscape-ready signed social network (trust/grudge/gossip edges + Leiden factions)."""
    has_date_filter = date_from is not None or date_to is not None
    l_where = ["1=1"]
    l_params: list[Any] = []
    if archive and archive != "all":
        l_where.append("l.archive = ?")
        l_params.append(archive)
    date_sql, date_params = build_date_filter_sql("l.date_ce", date_from, date_to, include_undated)
    if date_sql:
        l_where.append(date_sql)
        l_params.extend(date_params)
    l_where_sql = " AND ".join(l_where)

    with store._lock:
        p_tot, p_ext = store.conn.execute(
            f"SELECT COUNT(*), COALESCE(SUM(CASE WHEN l.extracted=1 THEN 1 ELSE 0 END), 0) FROM letters l WHERE {l_where_sql}",
            l_params,
        ).fetchone()
    period_letters = int(p_tot or 0)
    period_extracted = int(p_ext or 0)

    if has_date_filter:
        with store._lock:
            actor_rows = store.conn.execute(
                f"""
                SELECT a.*,
                       COUNT(am.mention_id) AS period_mentions,
                       COUNT(DISTINCT am.letter_id) AS period_letters
                FROM actor_mentions am
                JOIN letters l ON l.letter_id = am.letter_id
                JOIN actors a ON a.actor_id = am.actor_id
                WHERE {l_where_sql}
                GROUP BY a.actor_id
                HAVING COUNT(am.mention_id) >= ?
                ORDER BY period_mentions DESC, period_letters DESC
                LIMIT ?
                """,
                [*l_params, min_mentions, limit_nodes],
            ).fetchall()
        actors = [dict(r) for r in actor_rows]
    else:
        actors = store.list_actors(archive=archive, sort="mentions", limit=limit_nodes)
        actors = [a for a in actors if int(a.get("mention_count", 0)) >= min_mentions]

    actor_ids = {int(a["actor_id"]) for a in actors}
    if not actor_ids:
        return {
            "nodes": [],
            "edges": [],
            "community_count": 0,
            "period_letters": period_letters,
            "period_extracted_letters": period_extracted,
        }

    ph = ",".join("?" for _ in actor_ids)
    a_params = list(actor_ids)

    with store._lock:
        if has_date_filter:
            i_rows = store.conn.execute(
                f"""
                SELECT i.*, l.date_display
                FROM interactions i
                JOIN letters l ON l.letter_id = i.letter_id
                WHERE i.src_actor_id IN ({ph}) AND i.dst_actor_id IN ({ph}) AND {l_where_sql}
                """,
                [*a_params, *a_params, *l_params],
            ).fetchall()
            o_rows = store.conn.execute(
                f"""
                SELECT o.*, l.date_display
                FROM opinions o
                JOIN letters l ON l.letter_id = o.letter_id
                WHERE o.speaker_actor_id IN ({ph}) AND o.target_actor_id IN ({ph}) AND {l_where_sql}
                """,
                [*a_params, *a_params, *l_params],
            ).fetchall()
        else:
            i_rows = store.conn.execute(
                f"""
                SELECT i.*, l.date_display
                FROM interactions i
                LEFT JOIN letters l ON l.letter_id = i.letter_id
                WHERE i.src_actor_id IN ({ph}) AND i.dst_actor_id IN ({ph})
                """,
                [*a_params, *a_params],
            ).fetchall()
            o_rows = store.conn.execute(
                f"""
                SELECT o.*, l.date_display
                FROM opinions o
                LEFT JOIN letters l ON l.letter_id = o.letter_id
                WHERE o.speaker_actor_id IN ({ph}) AND o.target_actor_id IN ({ph})
                """,
                [*a_params, *a_params],
            ).fetchall()

    # Aggregate directed edges by (src, dst, edge_channel) where channel is 'direct' or 'gossip'
    agg: dict[tuple[int, int, str], dict[str, Any]] = {}
    for r in i_rows:
        u, v = int(r["src_actor_id"]), int(r["dst_actor_id"])
        if u == v:
            continue
        key = (u, v, "direct")
        e = agg.setdefault(
            key,
            {"src": u, "dst": v, "channel": "direct", "count": 0, "pol_sum": 0.0, "pos": 0, "neg": 0, "kinds": [], "samples": [], "letters": set()},
        )
        pol = float(r["polarity"] or 0.0)
        e["count"] += 1
        e["pol_sum"] += pol
        if pol > 0.15:
            e["pos"] += 1
        elif pol < -0.15:
            e["neg"] += 1
        if r["kind"] not in e["kinds"]:
            e["kinds"].append(str(r["kind"]))
        if len(e["samples"]) < 4:
            e["samples"].append(
                {
                    "letter_id": r["letter_id"],
                    "kind": r["kind"],
                    "summary": r["summary"],
                    "quote": r["quote"],
                    "polarity": pol,
                    "date_ce": r["date_ce"],
                    "date_display": r["date_display"] or "",
                }
            )
        e["letters"].add(str(r["letter_id"]))

    for r in o_rows:
        u, v = int(r["speaker_actor_id"]), int(r["target_actor_id"])
        if u == v:
            continue
        chan = "gossip" if int(r["is_gossip"]) else "opinion"
        key = (u, v, chan)
        e = agg.setdefault(
            key,
            {"src": u, "dst": v, "channel": chan, "count": 0, "pol_sum": 0.0, "pos": 0, "neg": 0, "kinds": [], "samples": [], "letters": set()},
        )
        pol = float(r["polarity"] or 0.0)
        e["count"] += 1
        e["pol_sum"] += pol
        if pol > 0.15:
            e["pos"] += 1
        elif pol < -0.15:
            e["neg"] += 1
        st = str(r["stance"] or "gossip")
        if st not in e["kinds"]:
            e["kinds"].append(st)
        if len(e["samples"]) < 4:
            e["samples"].append(
                {
                    "letter_id": r["letter_id"],
                    "kind": st,
                    "summary": r["claim"],
                    "quote": r["quote"],
                    "polarity": pol,
                    "date_ce": r["date_ce"],
                    "date_display": r["date_display"] or "",
                }
            )
        e["letters"].add(str(r["letter_id"]))

    edges_out: list[dict[str, Any]] = []
    leiden_edges: list[tuple[int, int, float]] = []
    connected_ids: set[int] = set()
    for (u, v, chan), e in agg.items():
        avg_pol = round(e["pol_sum"] / max(1, e["count"]), 2)
        if e["pos"] > 0 and e["neg"] > 0:
            sign = "mixed"
        elif avg_pol > 0.15:
            sign = "positive"
        elif avg_pol < -0.15:
            sign = "negative"
        else:
            sign = "neutral"
        if sign_filter:
            if sign_filter == "gossip" and chan != "gossip":
                continue
            elif sign_filter in {"positive", "negative", "mixed", "neutral"} and sign != sign_filter:
                continue
        connected_ids.add(u)
        connected_ids.add(v)
        leiden_edges.append((u, v, float(e["count"])))
        edges_out.append(
            {
                "id": f"e_{u}_{v}_{chan}",
                "source": str(u),
                "target": str(v),
                "channel": chan,
                "sign": sign,
                "avg_polarity": avg_pol,
                "count": e["count"],
                "kinds": e["kinds"][:4],
                "letter_count": len(e["letters"]),
                "samples": e["samples"],
            }
        )

    # Leiden factions (graceful fallback if igraph/leidenalg not installed)
    comm_map: dict[int, int] = {}
    if len(actor_ids) >= 2 and leiden_edges:
        try:
            from rediscover.core.network import _run_leiden

            comm_map = _run_leiden(sorted(actor_ids), leiden_edges, resolution=1.05)
        except Exception:
            comm_map = {}

    nodes_out: list[dict[str, Any]] = []
    for a in actors:
        aid = int(a["actor_id"])
        # Keep nodes that have edges (or all if graph has no edges yet)
        if edges_out and aid not in connected_ids and len(actors) > 25:
            continue
        if has_date_filter and not edges_out and sign_filter:
            continue
        m_cnt = int(a.get("period_mentions") if has_date_filter else (a.get("mention_count") or 0))
        l_cnt = int(a.get("period_letters") if has_date_filter else (a.get("letter_count") or 0))
        nodes_out.append(
            {
                "id": str(aid),
                "actor_id": aid,
                "label": a["canonical_name"],
                "archive": a["archive"],
                "role": a.get("patronymic_or_role") or "",
                "mentions": m_cnt,
                "letters": l_cnt,
                "total_mentions": int(a.get("mention_count") or 0),
                "reputation": float(a.get("reputation_score") or 0.0),
                "gossip_about": int(a.get("gossip_about_count") or 0),
                "community_id": comm_map.get(aid, 0),
                "skeptic_flag": a.get("skeptic_flag") or "",
                "date_min_ce": a.get("date_min_ce"),
                "date_max_ce": a.get("date_max_ce"),
            }
        )

    return {
        "nodes": nodes_out,
        "edges": edges_out,
        "community_count": len(set(comm_map.values())) if comm_map else 0,
        "period_letters": period_letters,
        "period_extracted_letters": period_extracted,
    }


def audit_actor_prosopography(
    store: SocialStore,
    router: Any,
    actor_id: int,
    model: str | None = None,
) -> dict[str, Any]:
    """Run adversarial Prosopography Skeptic audit on an actor node to detect conflated homonyms."""
    detail = store.get_actor_detail(actor_id)
    if not detail:
        raise ValueError(f"Actor #{actor_id} not found")

    letter_lines = []
    for l in (detail.get("letters") or [])[:15]:
        yr = l.get("date_display") or (f"{l['date_ce']} CE" if l.get("date_ce") is not None else "undated")
        letter_lines.append(
            f"- [{l['letter_id']}] ({yr}) role={l['role_in_letter']} as '{l['surface_name']}' | "
            f"{l['sender_raw']} -> {l['recipient_raw']} | {l.get('english_summary') or l.get('title')}"
        )
    user_prompt = (
        f"Archive: {detail['archive']}\n"
        f"Actor #{actor_id}: {detail['canonical_name']} (aliases: {', '.join(detail.get('aliases') or []) or 'none'})\n"
        f"Patronymic/Role: {detail.get('patronymic_or_role') or 'unspecified'}\n"
        f"Places: {', '.join(detail.get('places') or []) or 'unspecified'}\n"
        f"Date span: {detail.get('date_min_ce')} to {detail.get('date_max_ce')} CE\n"
        f"Attested letters ({len(detail.get('letters') or [])}):\n"
        + ("\n".join(letter_lines) or "No letters attached.")
    )
    parsed, model_used = router.chat_json(
        system_prompt=PROSOPOGRAPHY_SKEPTIC_PROMPT,
        user_prompt=user_prompt,
        model=model,
        role="dossier",
        temperature=0.15,
    )
    verdict = str(parsed.get("verdict") or "coherent").strip().lower()
    if verdict not in {"coherent", "uncertain", "likely_conflated"}:
        verdict = "uncertain"
    try:
        risk = round(max(0.0, min(1.0, float(parsed.get("risk_score", 0.2)))), 2)
    except Exception:
        risk = 0.2
    audit = {
        "actor_id": actor_id,
        "verdict": verdict,
        "risk_score": risk,
        "summary": str(parsed.get("summary") or "").strip(),
        "suspected_identities": parsed.get("suspected_identities") if isinstance(parsed.get("suspected_identities"), list) else [],
        "model_used": model_used,
    }
    store.save_skeptic_audit(actor_id, audit)
    return audit


# ------------------------------------------------------------------ Doppelgänger Finder (Same-Person Detective)

DOPPELGANGER_INVESTIGATOR_PROMPT = """You are an expert historical prosopographer and identity-resolution detective specializing in ancient and medieval personal correspondence (Cairo Genizah Judaeo-Arabic/Hebrew/Arabic, Roman Latin, Ptolemaic/Roman Greek).

You are given TWO separate actor records (Actor A and Actor B) from the same historical archive, along with their names, aliases, roles/patronymics, places, dates, attested letters, and social circles.
Your job is to determine whether Actor A and Actor B are ACTUALLY ONE AND THE SAME HISTORICAL PERSON (a duplicate / doppelgänger node that should be merged), OR two distinct individuals (such as father/son, cousins, brothers, or homonyms).

Key prosopographical principles:
1. KUNYA & GIVEN-NAME MATCHING: In medieval Arabic/Judaeo-Arabic letters, one person is frequently called by full name in one letter and by their kunya or shortened name in another (e.g. "Abu Ishaq Barhun b. Ishaq" = "Barhun b. Yishaq"; "Abu al-Khayr" = "Abu l-Khayr Musa b. Barhun"; "Abu Sa'd" = "Abu Sa'd Ibn Ghana'im"; "Abu Yahya" = "Nahray b. Nissim").
2. TRANSLITERATION EQUIVALENCE: Hebrew vs Arabic forms are the SAME name: Yishaq/Ishaq, Yosef/Yusuf, Avraham/Ibrahim, Moshe/Musa, Shelomo/Sulayman, Yehuda/Yahuda, Yisrael/Israel, Zakari/Zikri, al-/l-/el-/ha-, b./ibn/ben.
3. COUSIN / FATHER-SON / HOMONYM TRAPS: Watch carefully for DIFFERENT patronymics! E.g. "Barhun b. Salih" vs "Barhun b. Ishaq" vs "Barhun b. Isma'il" are DISTINCT relatives (cousins/uncles in the Taharti clan), NOT the same person! Similarly, "R. Israel b. Natan" vs "Yisra'el b. Yosef" are distinct people.
4. CO-OCCURRENCE IN THE SAME LETTER: If A and B appear in the same letter interacting with each other, they are almost certainly distinct — UNLESS the letter alternates between a person's full name and their kunya/short name.
5. SOCIAL NETWORK OVERLAP: Sharing the same correspondents, towns, trade goods, and dates strongly supports merging when one name is a plausible shortening/variant of the other.

Return ONLY a valid JSON object matching this exact schema:
{
  "verdict": "same_person | likely_same | distinct_relatives | distinct_people | uncertain",
  "confidence": 0.0,
  "recommended_keep": "A | B | none",
  "recommended_name": "Fullest accurate canonical name if merged, or ''",
  "summary": "2-3 sentence crisp prosopographical verdict explaining why they are or aren't the same person.",
  "evidence_for": ["concrete clue supporting same person"],
  "evidence_against": ["concrete clue or caution against merging"]
}"""


_NAME_CANON_MAP: dict[str, str] = {
    "yishaq": "ishaq",
    "isaac": "ishaq",
    "yosef": "yusuf",
    "yusef": "yusuf",
    "joseph": "yusuf",
    "avraham": "ibrahim",
    "abraham": "ibrahim",
    "moshe": "musa",
    "moses": "musa",
    "shelomo": "sulayman",
    "shlomo": "sulayman",
    "solomon": "sulayman",
    "yehuda": "yahuda",
    "judah": "yahuda",
    "yisrael": "israel",
    "zakari": "zikri",
    "zekharya": "zikri",
    "zakariya": "zikri",
    "sedaqa": "sadaqa",
    "tsedaqa": "sadaqa",
    "tahirti": "taharti",
    "tahrati": "taharti",
    "nahrai": "nahray",
    "ismail": "ismail",
    "ismael": "ismail",
    "shmuel": "samuil",
    "shemuel": "samuil",
    "samuel": "samuil",
    "yaaqub": "yaqub",
    "yaaqov": "yaqub",
    "jacob": "yaqub",
    "davud": "dawud",
    "david": "dawud",
    "harun": "aharon",
    "aaron": "aharon",
    "eli": "ali",
    "allun": "allan",
    "khalaf": "khalfa",
}

_STOP_NAME_TOKENS: frozenset[str] = frozenset(
    {
        "b", "bn", "ibn", "ben", "bar", "bint", "bat",
        "al", "el", "ul", "l", "ha", "he",
        "r", "rabbi", "rav", "rabbenu", "mar", "shaykh", "sheikh", "siddi", "sayyid", "master", "lord", "sir",
        "the", "of", "son", "daughter", "father", "mother", "brother", "sister", "uncle", "aunt", "cousin",
    }
)

_GENERIC_ACTOR_RE = re.compile(
    r"^(unnamed|unknown|anonymous|sender|recipient|carrier|messenger|merchant|judge|governor|amir|sultan|caliph|nagid|president|court|woman|man|boy|girl|slave|servant|family|community|people)\b",
    re.IGNORECASE,
)

_POSSESSIVE_REL_RE = re.compile(
    r"(?:'s|’s)\s+(?:mother|father|sister|brother|wife|husband|son|daughter|uncle|aunt|cousin|nephew|niece|child|children|family|household|servant|slave|widow|heirs?)\b|"
    r"^(?:mother|father|sister|brother|wife|husband|son|daughter|uncle|aunt|cousin|widow|heirs?)\s+of\b",
    re.IGNORECASE,
)


def _strip_accents_and_quotes(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", (s or "").lower())
    out = "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")
    out = re.sub(r"[ʿʾ'`’‘\"ʼ]", "", out)
    return out


def _canon_token(tok: str) -> str:
    t = _strip_accents_and_quotes(tok)
    t = re.sub(r"[^a-z0-9\u0370-\u03ff\u0590-\u05ff\u0600-\u06ff]+", "", t)
    if not t:
        return ""
    # Strip attached Arabic/Hebrew definite article prefixes (al-, l-, ha-)
    for pref in ("al", "el", "ha"):
        if len(t) > len(pref) + 2 and t.startswith(pref):
            cand = t[len(pref):]
            if cand in _NAME_CANON_MAP:
                return _NAME_CANON_MAP[cand]
    return _NAME_CANON_MAP.get(t, t)


def _parse_name_features(name: str, aliases: list[str] | None = None) -> dict[str, Any]:
    all_forms = [name, *(aliases or [])]
    tokens_all: set[str] = set()
    core_tokens: list[str] = []
    patronymics: set[str] = set()
    kunyas: set[str] = set()
    first_given = ""

    for form in all_forms:
        clean = _strip_accents_and_quotes(form)
        raw_parts = [p for p in re.split(r"[\s\-_/.,;:()]+", clean) if p]
        skip_next_kunya = False
        for idx, p in enumerate(raw_parts):
            ct = _canon_token(p)
            if not ct:
                continue
            # Detect kunya ("abu <x>")
            if ct in {"abu", "abi", "umm"} and idx + 1 < len(raw_parts):
                nxt_idx = idx + 1
                while nxt_idx < len(raw_parts) and raw_parts[nxt_idx] in {"al", "el", "l", "ul"}:
                    nxt_idx += 1
                if nxt_idx < len(raw_parts):
                    kt = _canon_token(raw_parts[nxt_idx])
                    if kt and kt not in _STOP_NAME_TOKENS:
                        kunyas.add(kt)
                skip_next_kunya = True
                continue
            # Detect patronymic ("b. <father>" / "ibn <father>" / "ben <father>")
            if p in {"b", "bn", "ibn", "ben", "bar"} and idx + 1 < len(raw_parts):
                nxt_idx = idx + 1
                if raw_parts[nxt_idx] in {"abi", "abu"} and nxt_idx + 1 < len(raw_parts):
                    nxt_idx += 1
                while nxt_idx < len(raw_parts) and raw_parts[nxt_idx] in {"al", "el", "l", "ul"}:
                    nxt_idx += 1
                if nxt_idx < len(raw_parts):
                    pt = _canon_token(raw_parts[nxt_idx])
                    if pt and pt not in _STOP_NAME_TOKENS:
                        patronymics.add(pt)
                continue
            if ct not in _STOP_NAME_TOKENS and ct not in {"abu", "abi", "umm"}:
                tokens_all.add(ct)
                if form == name and ct not in core_tokens:
                    core_tokens.append(ct)
                    if not first_given and not skip_next_kunya and ct not in kunyas:
                        first_given = ct
            if skip_next_kunya and p not in {"al", "el", "l", "ul"}:
                skip_next_kunya = False

    norm_str = " ".join(core_tokens)
    is_kunya_only = bool(kunyas) and set(core_tokens).issubset(kunyas)
    return {
        "core_tokens": set(core_tokens) or tokens_all,
        "all_tokens": tokens_all,
        "patronymics": patronymics,
        "kunyas": kunyas,
        "first_given": first_given,
        "is_kunya_only": is_kunya_only,
        "is_possessive_rel": bool(_POSSESSIVE_REL_RE.search((name or "").strip())),
        "norm_str": norm_str,
        "is_generic": bool(_GENERIC_ACTOR_RE.search((name or "").strip())),
    }


def _tokens_fuzzy_match(a: str, b: str) -> bool:
    if a == b:
        return True
    if min(len(a), len(b)) < 4:
        return False
    return SequenceMatcher(None, a, b).ratio() >= 0.82


def find_doppelganger_candidates(
    store: SocialStore,
    archive: str | None = None,
    min_score: float = 0.36,
    limit: int = 50,
    include_dismissed: bool = False,
) -> dict[str, Any]:
    """Algorithmically scan actors in an archive to find suspected same-person duplicates (doppelgängers)."""
    actors = store.list_actors(archive=archive, sort="mentions", limit=400)
    if len(actors) < 2:
        return {"count": 0, "candidates": [], "scanned_actors": len(actors)}

    actor_by_id = {int(a["actor_id"]): a for a in actors}
    aids = list(actor_by_id.keys())
    ph = ",".join("?" for _ in aids)

    letters_by_actor: dict[int, set[str]] = defaultdict(set)
    neighbors_by_actor: dict[int, set[int]] = defaultdict(set)
    with store._lock:
        for r in store.conn.execute(
            f"SELECT actor_id, letter_id FROM actor_mentions WHERE actor_id IN ({ph})", aids
        ).fetchall():
            letters_by_actor[int(r["actor_id"])].add(str(r["letter_id"]))
        for r in store.conn.execute(
            f"SELECT src_actor_id, dst_actor_id FROM interactions WHERE src_actor_id IN ({ph}) OR dst_actor_id IN ({ph})",
            [*aids, *aids],
        ).fetchall():
            u, v = int(r["src_actor_id"]), int(r["dst_actor_id"])
            if u != v:
                neighbors_by_actor[u].add(v)
                neighbors_by_actor[v].add(u)
        for r in store.conn.execute(
            f"SELECT speaker_actor_id, audience_actor_id, target_actor_id FROM opinions WHERE speaker_actor_id IN ({ph}) OR target_actor_id IN ({ph})",
            [*aids, *aids],
        ).fetchall():
            sp = int(r["speaker_actor_id"])
            tg = int(r["target_actor_id"])
            au = int(r["audience_actor_id"]) if r["audience_actor_id"] is not None else None
            if sp != tg:
                neighbors_by_actor[sp].add(tg)
                neighbors_by_actor[tg].add(sp)
            if au and au != sp:
                neighbors_by_actor[sp].add(au)
                neighbors_by_actor[au].add(sp)

    audits = store.list_doppelganger_audits(archive=archive)
    feats = {aid: _parse_name_features(a["canonical_name"], a.get("aliases")) for aid, a in actor_by_id.items()}

    candidates: list[dict[str, Any]] = []
    n = len(aids)
    for i in range(n):
        aid = aids[i]
        fa = feats[aid]
        if fa["is_generic"] or not fa["all_tokens"]:
            continue
        aa = actor_by_id[aid]
        for j in range(i + 1, n):
            bid = aids[j]
            ab = actor_by_id[bid]
            if aa["archive"] != ab["archive"]:
                continue
            fb = feats[bid]
            if fb["is_generic"] or not fb["all_tokens"]:
                continue

            # Date compatibility guard (> 80 years apart -> not the same person)
            if aa.get("date_max_ce") is not None and ab.get("date_min_ce") is not None:
                if abs(int(aa["date_max_ce"]) - int(ab["date_min_ce"])) > 85 and abs(int(ab["date_max_ce"]) - int(aa["date_min_ce"])) > 85:
                    continue

            pair_key = (min(aid, bid), max(aid, bid))
            audit = audits.get(pair_key)
            if audit and audit.get("dismissed") and not include_dismissed:
                continue

            ta = fa["all_tokens"]
            tb = fb["all_tokens"]
            exact_shared = ta & tb
            fuzzy_pairs: list[tuple[str, str]] = []
            matched_a: set[str] = set(exact_shared)
            matched_b: set[str] = set(exact_shared)
            for xa in ta - exact_shared:
                for xb in tb - exact_shared:
                    if _tokens_fuzzy_match(xa, xb):
                        fuzzy_pairs.append((xa, xb))
                        matched_a.add(xa)
                        matched_b.add(xb)

            shared_kunya = fa["kunyas"] & fb["kunyas"]
            # Check kunya fuzzy match too (e.g. Abu Zakari vs Abu Zikri)
            if not shared_kunya and fa["kunyas"] and fb["kunyas"]:
                for ka in fa["kunyas"]:
                    for kb in fb["kunyas"]:
                        if _tokens_fuzzy_match(ka, kb):
                            shared_kunya.add(ka)

            shared_neighbors = (neighbors_by_actor[aid] & neighbors_by_actor[bid]) - {aid, bid}
            shared_letters = letters_by_actor[aid] & letters_by_actor[bid]
            shared_places = {p.lower() for p in (aa.get("places") or [])} & {p.lower() for p in (ab.get("places") or [])}

            # Quick prune if no lexical signal AND < 2 shared contacts
            if not matched_a and not shared_kunya and len(shared_neighbors) < 2:
                if not audit:
                    continue

            score = 0.0
            signals: list[str] = []

            min_tok_len = max(1, min(len(ta), len(tb)))
            max_tok_len = max(1, max(len(ta), len(tb)))
            overlap_small = len(matched_a) / min_tok_len
            jaccard = len(matched_a) / max(1, len(ta | tb))

            if fa["norm_str"] and fa["norm_str"] == fb["norm_str"]:
                score += 0.72
                signals.append("identical_canonical_name")
            elif overlap_small >= 1.0 and min_tok_len >= 1:
                # One name is a strict subset/shortening of the other (e.g. "Abu Sa'd" in "Abu Sa'd Ibn Ghana'im")
                score += 0.56 if min_tok_len >= 2 else 0.44
                signals.append("shortened_or_subset_name")
            elif len(matched_a) >= 2:
                score += min(0.55, 0.32 + jaccard * 0.35)
                signals.append(f"{len(matched_a)}_matching_name_tokens")
            elif len(matched_a) == 1:
                only_tok = next(iter(matched_a))
                # Single shared token is much stronger if it's a kunya or rare/long token
                if shared_kunya:
                    score += 0.42
                    signals.append(f"matching_kunya:abu_{only_tok}")
                elif len(only_tok) >= 5:
                    score += 0.24
                    signals.append(f"shared_name:{only_tok}")
                else:
                    score += 0.14

            if fuzzy_pairs:
                score += 0.10
                signals.append("spelling_variant:" + ",".join(f"{x}~{y}" for x, y in fuzzy_pairs[:2]))

            if shared_kunya and not any(s.startswith("matching_kunya") for s in signals):
                score += 0.14
                signals.append("shared_kunya:" + ",".join(sorted(shared_kunya)[:2]))

            # Guard 1: Possessive relative ("X's mother" / "X's sister") vs X -> distinct people!
            if fa["is_possessive_rel"] != fb["is_possessive_rel"]:
                if not audit:
                    continue

            # Guard 2: Kunya-only ("Abu Avraham" / "Abu al-Faraj") vs bare given name ("Avraham" / "Faraj")
            kunya_vs_bare = (
                (fa["is_kunya_only"] and not fb["kunyas"] and bool(fa["kunyas"] & fb["core_tokens"]))
                or (fb["is_kunya_only"] and not fa["kunyas"] and bool(fb["kunyas"] & fa["core_tokens"]))
            )
            if kunya_vs_bare and not audit:
                continue

            # Guard 3: Parent-child trap ("Perahya b. Yosef Ibn Yiju" vs "Yosef Ibn Yiju")
            parent_child = (
                (fa["first_given"] and fb["first_given"] and fa["first_given"] != fb["first_given"] and (fb["first_given"] in fa["patronymics"] or fa["first_given"] in fb["patronymics"]))
            )
            if parent_child and not audit:
                continue

            # Patronymic agreement vs conflict check!
            pa, pb = fa["patronymics"], fb["patronymics"]
            patronymic_conflict = False
            if pa and pb:
                pat_match = any(_tokens_fuzzy_match(x, y) for x in pa for y in pb)
                if pat_match:
                    score += 0.20
                    signals.append("same_patronymic")
                else:
                    patronymic_conflict = True
                    score -= 0.30
                    signals.append(f"⚠_different_father:{next(iter(pa))}_vs_{next(iter(pb))}")

            # Social graph signals
            if shared_neighbors:
                nb_boost = min(0.26, 0.11 * len(shared_neighbors))
                score += nb_boost
                nb_names = [actor_by_id[x]["canonical_name"] for x in sorted(shared_neighbors) if x in actor_by_id][:3]
                signals.append(f"{len(shared_neighbors)}_shared_contacts" + (f": {', '.join(nb_names)}" if nb_names else ""))

            if shared_places:
                score += 0.08
                signals.append("shared_places:" + ",".join(sorted(shared_places)[:2]))

            if shared_letters:
                # Co-occurring in same letter is informative: slight boost if subset name, mild caution otherwise
                signals.append(f"same_letter ({len(shared_letters)})")
                if overlap_small >= 1.0 and not patronymic_conflict:
                    score += 0.05

            score = round(max(0.0, min(0.99, score)), 2)
            if score < min_score and not audit:
                continue

            # Order pair consistently by (min_id, max_id)
            lo_id, hi_id = pair_key
            lo_a, hi_a = actor_by_id[lo_id], actor_by_id[hi_id]
            candidates.append(
                {
                    "actor_a": {
                        "actor_id": lo_id,
                        "canonical_name": lo_a["canonical_name"],
                        "patronymic_or_role": lo_a.get("patronymic_or_role") or "",
                        "letter_count": lo_a.get("letter_count") or 0,
                        "mention_count": lo_a.get("mention_count") or 0,
                        "places": lo_a.get("places") or [],
                        "aliases": lo_a.get("aliases") or [],
                        "reputation_score": lo_a.get("reputation_score") or 0.0,
                        "date_min_ce": lo_a.get("date_min_ce"),
                        "date_max_ce": lo_a.get("date_max_ce"),
                    },
                    "actor_b": {
                        "actor_id": hi_id,
                        "canonical_name": hi_a["canonical_name"],
                        "patronymic_or_role": hi_a.get("patronymic_or_role") or "",
                        "letter_count": hi_a.get("letter_count") or 0,
                        "mention_count": hi_a.get("mention_count") or 0,
                        "places": hi_a.get("places") or [],
                        "aliases": hi_a.get("aliases") or [],
                        "reputation_score": hi_a.get("reputation_score") or 0.0,
                        "date_min_ce": hi_a.get("date_min_ce"),
                        "date_max_ce": hi_a.get("date_max_ce"),
                    },
                    "archive": lo_a["archive"],
                    "score": score,
                    "signals": signals,
                    "patronymic_conflict": patronymic_conflict,
                    "shared_neighbor_count": len(shared_neighbors),
                    "shared_letter_count": len(shared_letters),
                    "audit": audit,
                }
            )

    verdict_rank = {
        "same_person": 0,
        "likely_same": 1,
        None: 2,
        "uncertain": 3,
        "distinct_relatives": 4,
        "distinct_people": 5,
    }
    candidates.sort(
        key=lambda c: (
            1 if (c["audit"] and c["audit"].get("dismissed")) else 0,
            verdict_rank.get(c["audit"]["verdict"] if c["audit"] else None, 2),
            -c["score"],
            -(c["actor_a"]["mention_count"] + c["actor_b"]["mention_count"]),
        )
    )
    return {
        "count": len(candidates[:limit]),
        "total_detected": len(candidates),
        "scanned_actors": len(actors),
        "candidates": candidates[:limit],
    }


def investigate_doppelganger_pair(
    store: SocialStore,
    router: Any,
    actor_a_id: int,
    actor_b_id: int,
    model: str | None = None,
) -> dict[str, Any]:
    """Run deep Lemonade prosopographical investigation on whether two actor nodes are the same person."""
    a_id, b_id = (min(int(actor_a_id), int(actor_b_id)), max(int(actor_a_id), int(actor_b_id)))
    if a_id == b_id:
        raise ValueError("Cannot investigate an actor against itself")
    da = store.get_actor_detail(a_id)
    db = store.get_actor_detail(b_id)
    if not da or not db:
        raise ValueError(f"Actor(s) not found: #{a_id}, #{b_id}")

    def _fmt_dossier(label: str, d: dict[str, Any]) -> str:
        lines = [
            f"=== ACTOR {label} (#{d['actor_id']}) ===",
            f"Canonical Name: {d['canonical_name']}",
            f"Archive: {d['archive']} | Date span: {d.get('date_min_ce')} to {d.get('date_max_ce')} CE",
            f"Role/Patronymic: {d.get('patronymic_or_role') or 'unspecified'}",
            f"Aliases: {', '.join(d.get('aliases') or []) or 'none'}",
            f"Places: {', '.join(d.get('places') or []) or 'unspecified'}",
            f"Letters ({len(d.get('letters') or [])}):",
        ]
        seen_l: set[str] = set()
        for l in (d.get("letters") or []):
            lid = str(l["letter_id"])
            if lid in seen_l:
                continue
            seen_l.add(lid)
            yr = l.get("date_display") or (f"{l['date_ce']} CE" if l.get("date_ce") is not None else "undated")
            lines.append(
                f"  - [{lid}] ({yr}) role={l['role_in_letter']} surface='{l['surface_name']}' | "
                f"{l.get('sender_raw') or '?'} -> {l.get('recipient_raw') or '?'} | {(l.get('english_summary') or l.get('title') or '')[:220]}"
            )
            if len(seen_l) >= 10:
                break
        inters = d.get("interactions") or []
        if inters:
            lines.append(f"Direct Interactions ({len(inters)}):")
            for it in inters[:8]:
                lines.append(
                    f"  - [{it['letter_id']}] {it['src_name']} -> {it['dst_name']} ({it['kind']}, {it['polarity']}): "
                    f"{(it.get('summary') or '')[:140]} | quote: \"{(it.get('quote') or '')[:120]}\""
                )
        ops = (d.get("opinions_about") or []) + (d.get("opinions_spoken") or [])
        if ops:
            lines.append(f"Opinions/Gossip ({len(ops)}):")
            for op in ops[:6]:
                sp = op.get("speaker_name") or d["canonical_name"]
                tg = op.get("target_name") or d["canonical_name"]
                lines.append(f"  - [{op['letter_id']}] {sp} about {tg} ({op['stance']}): {(op.get('claim') or '')[:140]}")
        return "\n".join(lines)

    letters_a = {str(l["letter_id"]) for l in (da.get("letters") or [])}
    letters_b = {str(l["letter_id"]) for l in (db.get("letters") or [])}
    shared_l = sorted(letters_a & letters_b)

    def _contacts(d: dict[str, Any]) -> set[str]:
        c: set[str] = set()
        me = d["canonical_name"]
        for it in (d.get("interactions") or []):
            if it["src_name"] != me:
                c.add(it["src_name"])
            if it["dst_name"] != me:
                c.add(it["dst_name"])
        for op in (d.get("opinions_about") or []):
            if op.get("speaker_name"):
                c.add(op["speaker_name"])
        for op in (d.get("opinions_spoken") or []):
            if op.get("target_name"):
                c.add(op["target_name"])
        return c

    shared_c = sorted(_contacts(da) & _contacts(db))

    user_prompt = (
        f"{_fmt_dossier('A', da)}\n\n"
        f"{_fmt_dossier('B', db)}\n\n"
        f"=== OVERLAP SUMMARY ===\n"
        f"Shared Letters ({len(shared_l)}): {', '.join(shared_l) or 'none'}\n"
        f"Shared Contacts ({len(shared_c)}): {', '.join(shared_c) or 'none'}\n"
    )

    parsed, model_used = router.chat_json(
        system_prompt=DOPPELGANGER_INVESTIGATOR_PROMPT,
        user_prompt=user_prompt,
        model=model,
        role="dossier",
        temperature=0.15,
    )

    verdict = str(parsed.get("verdict") or "uncertain").strip().lower()
    if verdict not in {"same_person", "likely_same", "distinct_relatives", "distinct_people", "uncertain"}:
        verdict = "uncertain"
    try:
        conf = round(max(0.0, min(1.0, float(parsed.get("confidence", 0.5)))), 2)
    except Exception:
        conf = 0.5
    rec_keep_raw = str(parsed.get("recommended_keep") or "none").strip().upper()
    rec_keep_id = a_id if rec_keep_raw == "A" else (b_id if rec_keep_raw == "B" else None)
    if rec_keep_id is None and verdict in {"same_person", "likely_same"}:
        # Prefer the longer/fuller canonical name, tie-break by mention count
        rec_keep_id = a_id if (len(da["canonical_name"]), da["mention_count"]) >= (len(db["canonical_name"]), db["mention_count"]) else b_id

    audit = {
        "actor_a_id": a_id,
        "actor_b_id": b_id,
        "verdict": verdict,
        "confidence": conf,
        "recommended_keep_id": rec_keep_id,
        "recommended_name": str(parsed.get("recommended_name") or "").strip(),
        "summary": str(parsed.get("summary") or "").strip(),
        "evidence_for": [str(x).strip() for x in (parsed.get("evidence_for") or []) if str(x).strip()][:6],
        "evidence_against": [str(x).strip() for x in (parsed.get("evidence_against") or []) if str(x).strip()][:6],
        "dismissed": False,
        "model_used": model_used,
    }
    saved = store.save_doppelganger_audit(a_id, b_id, audit)
    return {
        **saved,
        "actor_a_name": da["canonical_name"],
        "actor_b_name": db["canonical_name"],
    }
